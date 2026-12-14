const std = @import("std");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const model = @import("../model/mod.zig");
const generation = @import("../generation/mod.zig");
const qwen38 = @import("../qwen38/mod.zig");
const qwen4 = @import("../qwen4/mod.zig");
const q38p_backend = @import("q38p_backend.zig");
const json_mask = @import("json_mask.zig");

const Device = metal.Device;
const KvPrecision = metal.KvPrecision;
const speculative = generation.speculative;
const suffix_draft = generation.suffix_draft;
const DraftMode = qwen38.DraftMode;
const Q38pStatsSnapshot = q38p_backend.Q38pStatsSnapshot;
const Q38pRunRequest = q38p_backend.Q38pRunRequest;
const Q38pRunOutcome = q38p_backend.Q38pRunOutcome;
const AdaptiveSpecController = q38p_backend.AdaptiveSpecController;

pub const DEFAULT_QWEN4_MAX_CONTEXT: usize = 32768;
pub const DEFAULT_QWEN4_PREFILL_CHUNK: usize = 8192;
pub const MAX_QWEN4_CONTEXT: usize = 1_048_576;
pub const MAX_PREFIX_SLOTS: usize = qwen4.session.MAX_PREFIX_CHECKPOINTS;
pub const MAX_BATCH_SLOTS: usize = qwen4.session.MAX_BATCH_SLOTS;
pub const BATCH_INTERLEAVE_PREFILL_CHUNK: usize = 2048;
pub const DEFAULT_KV_CACHE_TTL_DAYS: u32 = 7;
pub const DEFAULT_KV_CACHE_MAX_GIB: u64 = 50;
pub const DEFAULT_KV_CACHE_MIN_TOKENS: usize = 4096;
pub const DISK_CACHE_SAVE_GROWTH_TOKENS: usize = 2048;

/// Handover state emitted when a single-stream request yields mid-decode so it can seamlessly
/// continue in Batch Slot 0 alongside newly arrived concurrent requests.
pub const BatchHandoverState = struct {
    slot_idx: usize,
    req: Q38pRunRequest,
    sampler: generation.Sampler,
    penalty_state: generation.TokenPenaltyState,
    cached_tokens: usize,
    emitted: usize,
    next_tok: u32,
    think_forced_close: bool,
    in_think: bool,
    think_tokens_emitted: usize,
    used_guest_scope: bool,

    pub fn deinit(self: *BatchHandoverState, allocator: std.mem.Allocator) void {
        self.penalty_state.deinit(allocator);
    }
};

pub const RunOrHandover = union(enum) {
    completed: Q38pRunOutcome,
    handed_over: BatchHandoverState,
};

pub const BatchStepFinished = struct {
    slot_idx: usize,
    user_ctx: *anyopaque,
    outcome: Q38pRunOutcome,
};

/// Continuous batched MoE decode + interleaved chunked prefill coordinator for `Qwen4ServeEngine`.
/// Operates exclusively on `Qwen4MetalSession`'s lazy `BatchSlotPool` (`0..MAX_BATCH_SLOTS-1`),
/// preserving the main session's prefix cache & DFlash-2 state completely untouched.
pub const Qwen4ContinuousBatch = struct {
    const Phase = enum {
        empty,
        prefilling,
        decoding,
    };

    const Slot = struct {
        phase: Phase = .empty,
        user_ctx: ?*anyopaque = null,
        req: Q38pRunRequest = undefined,
        sampler: generation.Sampler = undefined,
        penalty_state: generation.TokenPenaltyState = .{},
        cached_tokens: usize = 0,
        prefill_off: usize = 0,
        emitted: usize = 0,
        next_tok: u32 = 0,
        think_forced_close: bool = false,
        in_think: bool = false,
        think_tokens_emitted: usize = 0,
        used_guest_scope: bool = false,
    };

    engine: *Qwen4ServeEngine,
    slots: [MAX_BATCH_SLOTS]Slot = @splat(.{}),
    active_count: usize = 0,

    pub fn init(engine: *Qwen4ServeEngine) Qwen4ContinuousBatch {
        return .{ .engine = engine };
    }

    pub fn deinit(self: *Qwen4ContinuousBatch) void {
        for (0..MAX_BATCH_SLOTS) |si| {
            if (self.slots[si].phase != .empty) {
                self.releaseSlot(si);
            }
        }
    }

    pub fn hasFreeSlot(self: *const Qwen4ContinuousBatch) bool {
        return self.active_count < MAX_BATCH_SLOTS;
    }

    pub fn hasDecodingSlots(self: *const Qwen4ContinuousBatch) bool {
        for (self.slots) |sl| {
            if (sl.phase == .decoding) return true;
        }
        return false;
    }

    pub fn nextPrefillingSlot(self: *const Qwen4ContinuousBatch) ?usize {
        for (self.slots, 0..) |sl, si| {
            if (sl.phase == .prefilling) return si;
        }
        return null;
    }

    fn releaseSlot(self: *Qwen4ContinuousBatch, slot_idx: usize) void {
        const sl = &self.slots[slot_idx];
        if (sl.phase == .empty) return;
        sl.penalty_state.deinit(self.engine.allocator);
        sl.penalty_state = .{};
        sl.phase = .empty;
        sl.user_ctx = null;
        self.engine.session.releaseBatchSlot(slot_idx);
        self.active_count -= 1;
    }

    pub fn failSlot(self: *Qwen4ContinuousBatch, slot_idx: usize) ?*anyopaque {
        if (slot_idx >= MAX_BATCH_SLOTS or self.slots[slot_idx].phase == .empty) return null;
        const ctx = self.slots[slot_idx].user_ctx;
        self.releaseSlot(slot_idx);
        return ctx;
    }

    pub fn failAllActive(self: *Qwen4ContinuousBatch, out_ctxs: *[MAX_BATCH_SLOTS]*anyopaque) usize {
        var n: usize = 0;
        for (0..MAX_BATCH_SLOTS) |si| {
            if (self.failSlot(si)) |ctx| {
                out_ctxs[n] = ctx;
                n += 1;
            }
        }
        return n;
    }

    /// Adopts a single-stream request handed over mid-decode into `handover.slot_idx`.
    /// Transfers ownership of `handover.penalty_state` into the batch slot.
    pub fn adoptHandover(self: *Qwen4ContinuousBatch, handover: *BatchHandoverState, user_ctx: *anyopaque) !usize {
        const si = handover.slot_idx;
        if (si >= MAX_BATCH_SLOTS or self.slots[si].phase != .empty) return error.InvalidConfig;
        self.slots[si] = .{
            .phase = .decoding,
            .user_ctx = user_ctx,
            .req = handover.req,
            .sampler = handover.sampler,
            .penalty_state = handover.penalty_state,
            .cached_tokens = handover.cached_tokens,
            .prefill_off = handover.req.prompt.len,
            .emitted = handover.emitted,
            .next_tok = handover.next_tok,
            .think_forced_close = handover.think_forced_close,
            .in_think = handover.in_think,
            .think_tokens_emitted = handover.think_tokens_emitted,
            .used_guest_scope = handover.used_guest_scope,
        };
        handover.penalty_state = .{};
        self.active_count += 1;
        return si;
    }

    /// Validates and admits a text-only request into the first free batch slot (phase = `.prefilling`).
    pub fn admitRequest(self: *Qwen4ContinuousBatch, req: Q38pRunRequest, user_ctx: *anyopaque) !usize {
        if (req.prompt.len == 0) return error.EmptyPrompt;
        if (req.preprocessed_images.len > 0) return error.InvalidConfig;
        const vocab_size = self.engine.weights.config.vocab_size;
        for (req.prompt) |tok| {
            if (tok >= vocab_size) return error.InvalidTokenId;
        }
        if (req.prompt.len >= self.engine.config.max_context_tokens) return error.ContextLengthExceeded;

        var free_si: ?usize = null;
        for (self.slots, 0..) |sl, si| {
            if (sl.phase == .empty) {
                free_si = si;
                break;
            }
        }
        const si = free_si orelse return error.InvalidConfig;

        const sampler = try generation.Sampler.init(req.sampling);
        var pen_state = generation.TokenPenaltyState{};
        errdefer pen_state.deinit(self.engine.allocator);
        if (req.sampling.hasPenalties()) {
            try pen_state.recordPromptTokens(self.engine.allocator, req.prompt);
        }

        try self.engine.session.resetBatchSlot(si);
        errdefer self.engine.session.releaseBatchSlot(si);

        self.slots[si] = .{
            .phase = .prefilling,
            .user_ctx = user_ctx,
            .req = req,
            .sampler = sampler,
            .penalty_state = pen_state,
            .cached_tokens = 0,
            .prefill_off = 0,
            .emitted = 0,
            .next_tok = 0,
            .think_forced_close = false,
            .in_think = if (req.think_budget) |tb| tb.prompt_opened_think else false,
            .think_tokens_emitted = 0,
            .used_guest_scope = false,
        };
        self.active_count += 1;
        return si;
    }

    fn sampleSlotFromLogits(
        self: *Qwen4ContinuousBatch,
        sl: *Slot,
        logits: []const f32,
    ) !struct { tok: u32, lp: ?generation.TokenLogprob } {
        const proc_opt: ?generation.LogitProcessor = if (sl.req.mask) |m| m.logitProcessor() else null;
        const tok = try sl.sampler.sampleFull(self.engine.allocator, logits, &sl.penalty_state, proc_opt);
        const lp: ?generation.TokenLogprob = if (sl.req.return_logprobs)
            try generation.computeTokenLogprobs(logits, tok, sl.req.top_logprobs)
        else
            null;
        return .{ .tok = tok, .lp = lp };
    }

    fn finishSlot(self: *Qwen4ContinuousBatch, slot_idx: usize, stop_reason: generation.StopReason) BatchStepFinished {
        const sl = self.slots[slot_idx];
        const ctx = sl.user_ctx.?;
        const out = Q38pRunOutcome{
            .stop_reason = stop_reason,
            .cached_prompt_tokens = sl.cached_tokens,
            .tokens_emitted = sl.emitted,
            .used_guest_scope = sl.used_guest_scope,
            .think_budget_forced_close = sl.think_forced_close,
        };
        self.releaseSlot(slot_idx);
        return .{
            .slot_idx = slot_idx,
            .user_ctx = ctx,
            .outcome = out,
        };
    }

    fn recordEmittedToken(self: *Qwen4ContinuousBatch, sl: *Slot, tok: u32, lp: ?generation.TokenLogprob) !void {
        try sl.req.emitter.push(tok, lp);
        if (sl.req.sampling.hasPenalties()) {
            try sl.penalty_state.recordGeneratedToken(self.engine.allocator, tok);
        }
        if (sl.req.mask) |m| m.advanceToken(tok);
        sl.emitted += 1;
        self.engine.total_tokens_emitted += 1;
        sl.next_tok = tok;
        if (sl.req.think_budget) |tb| {
            if (tb.think_open_token_id) |oid| {
                if (tok == oid) sl.in_think = true;
            }
            if (tb.think_close_token_id) |cid| {
                if (tok == cid) sl.in_think = false;
            }
            if (sl.in_think) sl.think_tokens_emitted += 1;
        }
    }

    /// Advances one chunk of prefill for `slot_idx`. On the final chunk, samples and immediately
    /// emits token 0 so TTFT is minimized, then promotes the slot to `.decoding` (or finishes it).
    pub fn stepPrefillChunk(self: *Qwen4ContinuousBatch, slot_idx: usize, chunk_limit: usize) !?BatchStepFinished {
        const sl = &self.slots[slot_idx];
        if (sl.phase != .prefilling) return null;
        if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
            return self.finishSlot(slot_idx, .cancelled);
        }

        const sess = &self.engine.session;
        const cap = @max(@as(usize, 1), @min(chunk_limit, sess.scfg.max_prefill_chunk));
        const remaining = sl.req.prompt.len - sl.prefill_off;
        const take = nextBalancedChunkLen(remaining, cap);
        const next_off = sl.prefill_off + take;
        const is_last = (next_off == sl.req.prompt.len);

        const lg_opt = try sess.prefillSlotChunk(slot_idx, sl.req.prompt[sl.prefill_off..next_off], is_last);
        sl.prefill_off = next_off;
        if (!is_last) return null;

        if (sl.req.max_new_tokens == 0) {
            return self.finishSlot(slot_idx, .max_tokens);
        }
        if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
            return self.finishSlot(slot_idx, .cancelled);
        }

        const first = try self.sampleSlotFromLogits(sl, lg_opt.?);
        if (self.engine.isStopToken(first.tok, sl.req)) {
            return self.finishSlot(slot_idx, .eos);
        }
        try self.recordEmittedToken(sl, first.tok, first.lp);
        if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(slot_idx) + 1 >= sess.scfg.max_seq) {
            return self.finishSlot(slot_idx, .max_tokens);
        }
        sl.phase = .decoding;
        return null;
    }

    /// Packed multi-slot prefill step: when `>= 2` slots are `.prefilling`, concatenates their
    /// chunks into ONE `prefillBatchSlots` forward pass so all 35 GiB of MoE/dense weights and
    /// `lm_head` are read ONCE across all concurrent prompts! Immediately emits token 0 for every
    /// prompt that finishes in this step.
    pub fn stepPrefillBatch(
        self: *Qwen4ContinuousBatch,
        total_budget: usize,
        finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished,
    ) !usize {
        var fin_count: usize = 0;
        var slot_ids: [MAX_BATCH_SLOTS]usize = undefined;
        var n_pref: usize = 0;
        var sum_rem: usize = 0;

        for (0..MAX_BATCH_SLOTS) |si| {
            const sl = &self.slots[si];
            if (sl.phase != .prefilling) continue;
            if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
                finished_out[fin_count] = self.finishSlot(si, .cancelled);
                fin_count += 1;
                continue;
            }
            slot_ids[n_pref] = si;
            sum_rem += (sl.req.prompt.len - sl.prefill_off);
            n_pref += 1;
        }
        if (n_pref == 0) return fin_count;
        if (n_pref == 1) {
            if (try self.stepPrefillChunk(slot_ids[0], total_budget)) |fin| {
                finished_out[fin_count] = fin;
                fin_count += 1;
            }
            return fin_count;
        }

        const sess = &self.engine.session;
        const vocab_size = self.engine.weights.config.vocab_size;
        const budget = @max(n_pref, @min(total_budget, sess.max_batch));

        var tok_slices: [MAX_BATCH_SLOTS][]const u32 = undefined;
        var comp_lg: [MAX_BATCH_SLOTS]bool = undefined;
        var used_m: usize = 0;

        // When total remaining prompt tokens exceed `budget`, sort shortest-remaining-first
        // and pack greedily (leaving >= 1 token per remaining slot) so short prompts finish
        // and emit token 0 on pass 1 while utilizing 100% of the budget.
        if (sum_rem > budget) {
            for (1..n_pref) |i| {
                const key_si = slot_ids[i];
                const key_rem = self.slots[key_si].req.prompt.len - self.slots[key_si].prefill_off;
                var j = i;
                while (j > 0) : (j -= 1) {
                    const prev_si = slot_ids[j - 1];
                    const prev_rem = self.slots[prev_si].req.prompt.len - self.slots[prev_si].prefill_off;
                    if (prev_rem <= key_rem) break;
                    slot_ids[j] = prev_si;
                }
                slot_ids[j] = key_si;
            }
        }

        for (0..n_pref) |bi| {
            const si = slot_ids[bi];
            const sl = &self.slots[si];
            const rem = sl.req.prompt.len - sl.prefill_off;
            const take: usize = if (sum_rem <= budget)
                rem
            else blk: {
                const slots_left = n_pref - bi - 1;
                const max_here = budget - used_m - slots_left;
                break :blk @min(rem, max_here);
            };
            tok_slices[bi] = sl.req.prompt[sl.prefill_off .. sl.prefill_off + take];
            comp_lg[bi] = (sl.prefill_off + take == sl.req.prompt.len);
            used_m += take;
        }

        const all_logits = try sess.prefillBatchSlots(slot_ids[0..n_pref], tok_slices[0..n_pref], comp_lg[0..n_pref]);
        var lg_idx: usize = 0;
        for (0..n_pref) |bi| {
            const si = slot_ids[bi];
            const sl = &self.slots[si];
            sl.prefill_off += tok_slices[bi].len;
            if (!comp_lg[bi]) continue;

            const row_lg = all_logits[lg_idx * vocab_size ..][0..vocab_size];
            lg_idx += 1;

            if (sl.req.max_new_tokens == 0) {
                finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                fin_count += 1;
                continue;
            }
            if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
                finished_out[fin_count] = self.finishSlot(si, .cancelled);
                fin_count += 1;
                continue;
            }
            const first = try self.sampleSlotFromLogits(sl, row_lg);
            if (self.engine.isStopToken(first.tok, sl.req)) {
                finished_out[fin_count] = self.finishSlot(si, .eos);
                fin_count += 1;
                continue;
            }
            try self.recordEmittedToken(sl, first.tok, first.lp);
            if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
                finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                fin_count += 1;
                continue;
            }
            sl.phase = .decoding;
        }
        return fin_count;
    }

    /// Executes one true continuous batched MoE decode step across all active `.decoding` slots (`B in 1..8`).
    /// Returns the number of slots that finished during this step, written into `finished_out[0..count]`.
    pub fn stepDecode(self: *Qwen4ContinuousBatch, finished_out: *[MAX_BATCH_SLOTS]BatchStepFinished) !usize {
        const sess = &self.engine.session;
        const vocab_size = self.engine.weights.config.vocab_size;

        var fin_count: usize = 0;
        var slot_ids: [MAX_BATCH_SLOTS]usize = undefined;
        var cur_toks: [MAX_BATCH_SLOTS]u32 = undefined;
        var b_len: usize = 0;
        var all_fast_greedy = true;

        for (0..MAX_BATCH_SLOTS) |si| {
            const sl = &self.slots[si];
            if (sl.phase != .decoding) continue;

            if (sl.req.cancel_requested.load(.acquire) or sl.req.server_stopping.load(.acquire)) {
                finished_out[fin_count] = self.finishSlot(si, .cancelled);
                fin_count += 1;
                continue;
            }
            if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
                finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                fin_count += 1;
                continue;
            }

            // Handle opt-in think-budget force-close cleanly on this slot before packing the batch
            if (sl.req.think_budget) |tb| {
                if (sl.in_think and sl.think_tokens_emitted >= tb.max_thinking_tokens and tb.close_tokens.len > 0) {
                    sl.in_think = false;
                    sl.think_forced_close = true;
                    _ = try sess.prefillSlotChunk(si, &.{sl.next_tok}, false);
                    var hit_limit = false;
                    for (tb.close_tokens, 0..) |ct, ci| {
                        if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
                            hit_limit = true;
                            break;
                        }
                        try sl.req.emitter.push(ct, null);
                        sl.emitted += 1;
                        self.engine.total_tokens_emitted += 1;
                        sl.next_tok = ct;
                        const is_last_close = (ci + 1 == tb.close_tokens.len);
                        const lg_opt = try sess.prefillSlotChunk(si, &.{ct}, is_last_close);
                        if (is_last_close) {
                            @memcpy(self.engine.logits_scratch, lg_opt.?);
                        }
                    }
                    if (hit_limit or sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
                        finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                        fin_count += 1;
                        continue;
                    }
                    const post = try self.sampleSlotFromLogits(sl, self.engine.logits_scratch);
                    if (self.engine.isStopToken(post.tok, sl.req)) {
                        finished_out[fin_count] = self.finishSlot(si, .eos);
                        fin_count += 1;
                        continue;
                    }
                    try self.recordEmittedToken(sl, post.tok, post.lp);
                    if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
                        finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                        fin_count += 1;
                    }
                    continue;
                }
            }

            if (sl.req.sampling.mode != .greedy or sl.req.sampling.hasPenalties() or sl.req.return_logprobs or sl.req.mask != null) {
                all_fast_greedy = false;
            }
            slot_ids[b_len] = si;
            cur_toks[b_len] = sl.next_tok;
            b_len += 1;
        }

        if (b_len == 0) return fin_count;

        if (all_fast_greedy) {
            const argmax_toks = try sess.decodeBatchStepGreedy(slot_ids[0..b_len], cur_toks[0..b_len]);
            for (0..b_len) |bi| {
                const si = slot_ids[bi];
                const sl = &self.slots[si];
                const tok = argmax_toks[bi];
                if (self.engine.isStopToken(tok, sl.req)) {
                    finished_out[fin_count] = self.finishSlot(si, .eos);
                    fin_count += 1;
                    continue;
                }
                try self.recordEmittedToken(sl, tok, null);
                if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
                    finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                    fin_count += 1;
                }
            }
        } else {
            const all_logits = try sess.decodeBatchStep(slot_ids[0..b_len], cur_toks[0..b_len]);
            for (0..b_len) |bi| {
                const si = slot_ids[bi];
                const sl = &self.slots[si];
                const row_lg = all_logits[bi * vocab_size ..][0..vocab_size];
                const sampled = try self.sampleSlotFromLogits(sl, row_lg);
                if (self.engine.isStopToken(sampled.tok, sl.req)) {
                    finished_out[fin_count] = self.finishSlot(si, .eos);
                    fin_count += 1;
                    continue;
                }
                try self.recordEmittedToken(sl, sampled.tok, sampled.lp);
                if (sl.emitted >= sl.req.max_new_tokens or sess.batchSlotPos(si) + 1 >= sess.scfg.max_seq) {
                    finished_out[fin_count] = self.finishSlot(si, .max_tokens);
                    fin_count += 1;
                }
            }
        }

        return fin_count;
    }
};

pub const Qwen4ServeConfig = struct {
    max_context_tokens: usize = DEFAULT_QWEN4_MAX_CONTEXT,
    prefill_chunk: usize = DEFAULT_QWEN4_PREFILL_CHUNK,
    kv_precision: KvPrecision = .i8,
    draft_mode: DraftMode = .cascade,
    draft_k: usize = 7,
    dflash2_dir: ?[]const u8 = null,
    use_wy64_prefill: bool = true,
    load_vision: bool = true,
    vision_on_demand: bool = false,
    cpu_embed: bool = false,
    expert_slots: ?usize = null,
    initial_kv_cap: ?usize = null,
    kv_hot_tokens: usize = 0,
    kv_cache_dir: ?[]const u8 = null,
    kv_cache_ttl_days: u32 = DEFAULT_KV_CACHE_TTL_DAYS,
    kv_cache_max_gib: u64 = DEFAULT_KV_CACHE_MAX_GIB,
    kv_cache_min_tokens: usize = DEFAULT_KV_CACHE_MIN_TOKENS,
};

/// Measured Apple M5 Max pure-8-bit (`HINT8-PC` + indirect MoE) Qwen4-35B-A3B short-context
/// verify step latencies (ms) indexed by `M - 1` (`M = 1 + k` for `k in 0..7`).
pub const VERIFY_STEP_TIME_MS = [8]f64{ 5.85, 8.05, 10.40, 12.10, 13.50, 14.80, 16.00, 17.10 };

/// Sunk post-Wave-3A fused DFlash-2 draft step overhead (ms) already paid before
/// `selectOptimalVerifyK` runs (`ingestAndDraft` ~2.02 ms + ~0.03 ms selector).
/// Must be included in the denominator `(1 + E[A(k)]) / (DRAFT_STEP_OVERHEAD_MS + T_verify(1 + k))`
/// so `k = 0` early-exit (`M = 1`) does not look artificially cheap and over-truncate `K*`.
pub const DRAFT_STEP_OVERHEAD_MS: f64 = 2.05;

/// Effective maximum verify batch size for Qwen4 (automatically scales 8 -> 16 once
/// `qwen4.session.MAX_VERIFY_TOKENS` is raised to 16).
pub const QWEN4_MAX_VERIFY: usize = if (@hasDecl(qwen4.session, "MAX_VERIFY_TOKENS"))
    qwen4.session.MAX_VERIFY_TOKENS
else
    8;

/// Measured linear QSA KV-scan verify latency slope per 1024 context tokens on M5 Max
/// (`+0.85 ms` across `M = 1..8` from `ctx = 64` to `ctx = 16384`), capped at `+4.0 ms`.
pub const VERIFY_CTX_COST_MS_PER_1K: f64 = 0.052;

/// Ex-ante confidence- and MoE-cost-aware optimal verify width `K* in 0..min(slot_probs.len, 7)`
/// adjusted for live context length `ctx_len`.
pub fn selectOptimalVerifyKForContext(slot_probs: []const f32, ctx_len: usize) usize {
    const max_k = @min(slot_probs.len, VERIFY_STEP_TIME_MS.len - 1);
    const ctx_extra_ms: f64 = @min(4.0, (@as(f64, @floatFromInt(ctx_len)) / 1024.0) * VERIFY_CTX_COST_MS_PER_1K);
    const base_overhead = DRAFT_STEP_OVERHEAD_MS + ctx_extra_ms;
    var best_k: usize = 0;
    var best_rate: f64 = 1.0 / (base_overhead + VERIFY_STEP_TIME_MS[0]);

    var cum_accept: f64 = 0.0;
    var prefix_prob: f64 = 1.0;
    for (0..max_k) |i| {
        const raw_p = slot_probs[i];
        const p: f64 = if (std.math.isFinite(raw_p)) std.math.clamp(@as(f64, raw_p), 0.0, 1.0) else 0.0;
        prefix_prob *= p;
        cum_accept += prefix_prob;
        const k = i + 1;
        const rate = (1.0 + cum_accept) / (base_overhead + VERIFY_STEP_TIME_MS[k]);
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

/// Ex-ante confidence- and MoE-cost-aware optimal verify width `K* in 0..min(slot_probs.len, 7)`.
/// Maximizes expected token throughput `(1.0 + E[A(k)]) / (DRAFT_STEP_OVERHEAD_MS + T_hat(1 + k))`
/// where `E[A(k)] = sum_{i=0..k-1} prod_{t=0..i} slot_probs[t]`, returning `0` for fast `M=1`
/// early-exit when verifying even 1 draft token has lower expected throughput than `decodeStep`.
pub fn selectOptimalVerifyK(slot_probs: []const f32) usize {
    return selectOptimalVerifyKForContext(slot_probs, 0);
}

/// Computes the next chunk size to split `remaining` tokens into `ceil(remaining / max_chunk)`
/// balanced 64-token-aligned chunks (matching WY-64 GDN, QSA-64, and NAX tile alignment),
/// avoiding tiny fragmented tail chunks that waste full MoE weight sweeps.
pub fn nextBalancedChunkLen(remaining: usize, max_chunk: usize) usize {
    if (remaining == 0) return 0;
    const cap = @max(@as(usize, 1), max_chunk);
    if (remaining <= cap) return remaining;
    const n_chunks = (remaining + cap - 1) / cap;
    const raw = (remaining + n_chunks - 1) / n_chunks;
    if (cap >= 64) {
        const aligned = std.mem.alignForward(usize, raw, 64);
        return @min(cap, @min(remaining, aligned));
    }
    return raw;
}

/// Returns true when splitting `[0..seg_len)` at `df_win_start` adds zero extra chunks
/// (`ceil(df_win_start / max_chunk) + ceil((seg_len - df_win_start) / max_chunk) == ceil(seg_len / max_chunk)`),
/// keeping all pre-window chunks 100% async (taps OFF) and confining DFlash-2 tap writes/ingest
/// to the minimal final chunk(s) with zero tiny-chunk fragmentation.
pub fn shouldSplitAtDfWindow(seg_len: usize, df_win_start: usize, max_chunk: usize) bool {
    if (df_win_start == 0 or df_win_start >= seg_len) return false;
    const cap = @max(@as(usize, 1), max_chunk);
    const n_total = (seg_len + cap - 1) / cap;
    const n_pre = (df_win_start + cap - 1) / cap;
    const n_win = ((seg_len - df_win_start) + cap - 1) / cap;
    return (n_pre + n_win) == n_total;
}

/// Chooses an optional tail prefix-cache checkpoint offset inside `uncached` (`< uncached.len`)
///
/// Priority:
/// 1. Semantic chat-turn boundary: scans backwards inside `[10..min(256, max_margin_cap)]` tokens
///    from the end for the penultimate stop/turn-end token (e.g. Qwen4 `<|im_end|>`), checkpointing
///    right after the system/document message even when the user question exceeds 64 tokens.
/// 2. Tight fallback tail margin (`40` tokens, clamped to `ring_cap / 2`), snapping down by up to
///    `24` tokens (total margin `<= 64`) when `split` barely overflows a `max_prefill_chunk` boundary.
pub fn computeTailSplitOffset(
    uncached: []const u32,
    stop_tokens: []const u32,
    df_ring_cap: ?usize,
    max_prefill_chunk: usize,
) ?usize {
    if (uncached.len < 256) return null;

    const max_margin_cap: usize = if (df_ring_cap) |rc|
        @max(@as(usize, 1), rc / 2)
    else
        256;

    const min_sem_margin: usize = 10;
    const max_sem_margin: usize = @min(@as(usize, 256), max_margin_cap);
    if (stop_tokens.len > 0 and max_sem_margin >= min_sem_margin and uncached.len > min_sem_margin) {
        const hi_split = uncached.len - min_sem_margin;
        const lo_split = if (uncached.len > max_sem_margin) uncached.len - max_sem_margin else 1;
        var split: usize = hi_split;
        while (split >= lo_split) : (split -= 1) {
            const tok = uncached[split - 1];
            for (stop_tokens) |st| {
                if (tok == st) return split;
            }
            if (split == lo_split) break;
        }
    }

    const raw_margin: usize = 40;
    const margin: usize = @min(raw_margin, max_margin_cap);
    if (margin == 0 or uncached.len <= margin) return null;
    var split = uncached.len - margin;
    if (max_prefill_chunk >= 256 and split > max_prefill_chunk) {
        const rem = split % max_prefill_chunk;
        const snap_cap = @min(@as(usize, 64), max_margin_cap);
        if (rem > 0 and rem <= 24 and margin + rem <= snap_cap) {
            split -= rem;
        }
    }
    return split;
}

/// Trap-free MoE-aware adaptive verify truncation controller for Qwen4 DFlash-2 (`K in 1..7`).
/// Controls DFlash-2's active `lm_head`/`TopK` draft limit (`eff_dl`) with a floor of `4`
/// (matching the pre-rotated HINT8 GEMV sweet spot so novel text skips padded-16 W8A8 NAX `lm_head`)
/// and fast `+3` ramping (`4 -> 7` in 1 step), paired with ex-ante confidence truncation and
/// optional MTP-N hybrid fallback on sustained novel-text streaks.
pub const DFlash2VerifyKController = struct {
    pub const EARLY_EXIT_PROBE_INTERVAL: usize = 4;
    pub const DRAFT_LIMIT_FLOOR: usize = 4;
    pub const NOVEL_SKIP_STREAK_THRESHOLD: usize = 2;
    pub const NOVEL_SKIP_STEPS: usize = 2;
    pub const MTP_PROBE_INTERVAL: usize = 6;

    cur_k: usize = 4,
    ema_df_accepted: f32 = 3.0,
    consecutive_zeros: usize = 0,
    early_exit_streak: usize = 0,
    novel_miss_streak: usize = 0,
    skip_draft_remaining: usize = 0,
    mtp_active: bool = false,
    mtp_steps_since_probe: usize = 0,
    mtp_zero_streak: usize = 0,

    /// Routes novel streaks to lightweight native Qwen4 MTP-N when available, probing DFlash-2
    /// periodically so predictable/code bursts switch back immediately.
    pub fn shouldUseMtp(self: *DFlash2VerifyKController, has_mtp: bool) bool {
        if (!has_mtp) return false;
        if (!self.mtp_active) {
            if (self.ema_df_accepted < 1.8 or self.novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD) {
                self.mtp_active = true;
                self.mtp_steps_since_probe = 0;
                self.mtp_zero_streak = 0;
                return true;
            }
            return false;
        }
        if (self.mtp_steps_since_probe >= MTP_PROBE_INTERVAL) {
            self.mtp_steps_since_probe = 0;
            return false;
        }
        return true;
    }

    pub fn recordMtpStep(self: *DFlash2VerifyKController, accepted: usize) void {
        self.mtp_steps_since_probe += 1;
        if (accepted == 0) {
            self.mtp_zero_streak += 1;
            if (self.mtp_zero_streak >= 3) {
                self.mtp_active = false;
                self.mtp_zero_streak = 0;
            }
        } else {
            self.mtp_zero_streak = 0;
        }
    }

    /// Consumes one deferred `M=1` skip slot during sustained hard-novel streaks so we pay only
    /// `~5.85 ms` (`171+ tok/s`) instead of `~10.1 ms` (`99 tok/s`), keeping DFlash-2 synced via async tap stash.
    /// Respects `EARLY_EXIT_PROBE_INTERVAL` so periodic `K=1` calibration probes are never starved.
    pub fn shouldSkipDraft(self: *DFlash2VerifyKController) bool {
        if (self.skip_draft_remaining > 0 and self.early_exit_streak < EARLY_EXIT_PROBE_INTERVAL) {
            self.skip_draft_remaining -= 1;
            self.early_exit_streak += 1;
            return true;
        }
        self.skip_draft_remaining = 0;
        return false;
    }

    pub fn currentK(self: DFlash2VerifyKController, max_k: usize) usize {
        if (max_k == 0) return 0;
        return @min(max_k, @max(@as(usize, 1), self.cur_k));
    }

    /// Active `lm_head` + `TopK` draft row limit (`eff_dl`) for DFlash-2, keeping a floor of
    /// `min(max_k, DRAFT_LIMIT_FLOOR)` (`4`) so novel text uses fast pre-rotated HINT8 GEMV while
    /// predictable/code bursts ramp immediately to `max_k` (`7`).
    pub fn draftLimit(self: DFlash2VerifyKController, max_k: usize) usize {
        if (max_k == 0) return 0;
        const floor = @min(max_k, DRAFT_LIMIT_FLOOR);
        return @min(max_k, @max(floor, self.cur_k));
    }

    /// Combines ex-ante confidence `K* = selectOptimalVerifyKForContext(slot_probs, ctx_len)` with a
    /// bounded periodic `K = 1` (`M = 2` ping-pong) probe after `EARLY_EXIT_PROBE_INTERVAL`
    /// consecutive `K* == 0` early-exits so miscalibrated/high-temperature regimes never stall at `K = 0`.
    pub fn resolveVerifyKForContext(self: *DFlash2VerifyKController, slot_probs: []const f32, max_k: usize, ctx_len: usize) usize {
        const avail = @min(slot_probs.len, max_k);
        if (avail == 0) return 0;
        const k_star = @min(avail, selectOptimalVerifyKForContext(slot_probs[0..avail], ctx_len));
        if (k_star > 0) {
            self.early_exit_streak = 0;
            return k_star;
        }
        if (self.early_exit_streak >= EARLY_EXIT_PROBE_INTERVAL) {
            self.early_exit_streak = 0;
            return 1;
        }
        self.early_exit_streak += 1;
        return 0;
    }

    pub fn resolveVerifyK(self: *DFlash2VerifyKController, slot_probs: []const f32, max_k: usize) usize {
        return self.resolveVerifyKForContext(slot_probs, max_k, 0);
    }

    pub fn recordEarlyExit(self: *DFlash2VerifyKController, max_k: usize) void {
        if (max_k == 0) return;
        self.ema_df_accepted = 0.70 * self.ema_df_accepted;
        self.consecutive_zeros += 1;
        self.novel_miss_streak += 1;
        if (self.novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD) {
            self.skip_draft_remaining = NOVEL_SKIP_STEPS;
            self.novel_miss_streak = NOVEL_SKIP_STREAK_THRESHOLD - 1;
        }
        const floor = @min(max_k, DRAFT_LIMIT_FLOOR);
        const clamped_k = @min(max_k, @max(floor, self.cur_k));
        self.cur_k = @min(max_k, @max(floor, clamped_k -| 1));
    }

    pub fn recordVerifiedStep(
        self: *DFlash2VerifyKController,
        eff_dl: usize,
        draft_len: usize,
        accepted: usize,
        max_k: usize,
    ) void {
        if (max_k == 0) return;
        if (draft_len == 0) {
            self.recordEarlyExit(max_k);
            return;
        }
        self.ema_df_accepted = 0.70 * self.ema_df_accepted + 0.30 * @as(f32, @floatFromInt(accepted));
        if (accepted >= 3) {
            self.mtp_active = false;
            self.mtp_steps_since_probe = 0;
        }
        const floor = @min(max_k, DRAFT_LIMIT_FLOOR);
        const clamped_k = @min(max_k, @max(floor, self.cur_k));
        if ((accepted >= eff_dl and eff_dl > 0) or (accepted >= draft_len and accepted >= 2)) {
            self.consecutive_zeros = 0;
            self.novel_miss_streak = 0;
            self.skip_draft_remaining = 0;
            self.cur_k = @min(max_k, clamped_k + 3);
        } else if (accepted >= draft_len) {
            self.consecutive_zeros = 0;
            self.novel_miss_streak = 0;
            self.skip_draft_remaining = 0;
            const headroom = @max(floor, accepted + 2);
            const blended = (clamped_k + accepted + 2) / 2;
            self.cur_k = @min(max_k, @max(headroom, blended));
        } else if (accepted == 0) {
            self.consecutive_zeros += 1;
            self.novel_miss_streak += 1;
            if (self.novel_miss_streak >= NOVEL_SKIP_STREAK_THRESHOLD) {
                self.skip_draft_remaining = NOVEL_SKIP_STEPS;
                self.novel_miss_streak = NOVEL_SKIP_STREAK_THRESHOLD - 1;
            }
            self.cur_k = @min(max_k, @max(floor, clamped_k -| 1));
        } else {
            self.consecutive_zeros = 0;
            self.novel_miss_streak = 0;
            self.skip_draft_remaining = 0;
            const headroom = @max(floor, accepted + 2);
            const blended = (clamped_k + accepted + 2) / 2;
            self.cur_k = @min(max_k, @max(headroom, blended));
        }
    }

    pub fn recordStep(self: *DFlash2VerifyKController, draft_len: usize, accepted: usize, max_k: usize) void {
        if (max_k == 0 or draft_len == 0) return;
        const clamped_k = @min(max_k, @max(@as(usize, 1), self.cur_k));
        if (accepted >= draft_len) {
            self.consecutive_zeros = 0;
            self.cur_k = @min(max_k, clamped_k + 2);
        } else if (accepted == 0) {
            self.consecutive_zeros += 1;
            const floor: usize = if (self.consecutive_zeros >= 2) 1 else 2;
            self.cur_k = @min(max_k, @max(floor, clamped_k -| 1));
        } else {
            self.consecutive_zeros = 0;
            const headroom = @max(@as(usize, 2), accepted + 1);
            const blended = (clamped_k + accepted + 1) / 2;
            self.cur_k = @min(max_k, @max(headroom, blended));
        }
    }
};

const DiskSaveRecord = struct {
    prefix_hash: u64 = 0,
    seq_len: usize = 0,
    use_tick: u64 = 0,
    file_hex: [32]u8 = @splat(0),
};

const PrefixSlot = struct {
    tokens: std.ArrayList(u32) = .empty,
    prefill_logits: []f32 = &.{},
    has_prefill_logits: bool = false,
    valid: bool = false,
    last_used_seq: u64 = 0,
};

/// Single-GPU serving engine for `qwen4-moe` `.rfrt` checkpoints (Qwen4-35B-A3B).
/// Heap-allocated so session pointers into owned weights/kernels remain stable.
pub const Qwen4ServeEngine = struct {
    allocator: std.mem.Allocator,
    device: *Device,
    io: Io,
    rfrt_path_owned: ?[]u8 = null,
    kv_cache_dir_owned: ?[]u8 = null,
    config: Qwen4ServeConfig,

    qwen4_kernels: qwen4.Qwen4KernelLib,
    qwen38_kernels: qwen38.Qwen38KernelLib,
    photon_kernels: ?metal.PhotonKernelLib = null,
    int8_kernels: ?metal.int8_kernels.Int8KernelLib = null,
    vision_kernels: ?qwen38.Qwen38VisionKernelLib = null,
    dflash2_kernels: ?qwen38.dflash2.DFlash2KernelLib = null,
    dflash2_weights: ?qwen38.dflash2.DFlash2MetalWeights = null,
    dflash2_session: ?qwen38.dflash2.DFlash2MetalSession = null,
    dflash2_synced: bool = false,
    weights: qwen4.Qwen4MetalWeights,
    session: qwen4.Qwen4MetalSession,
    guest_session: ?qwen4.Qwen4MetalSession = null,
    guest_dflash2_session: ?qwen38.dflash2.DFlash2MetalSession = null,
    guest_suffix_drafter: ?suffix_draft.AdaptiveSuffixDrafter = null,

    // 4-slot branch-preserving prefix cache
    prefix_slots: [MAX_PREFIX_SLOTS]PrefixSlot = @splat(.{}),
    active_slot_idx: ?usize = null,
    active_tokens: std.ArrayList(u32) = .empty,
    prefix_use_counter: u64 = 0,

    // SSD KV disk cache save throttling history
    recent_disk_saves: [16]DiskSaveRecord = @splat(.{}),
    disk_save_tick: u64 = 0,

    // Reusable buffers
    logits_scratch: []f32,
    suffix_drafter: suffix_draft.AdaptiveSuffixDrafter,
    spec_ctrl: AdaptiveSpecController,

    // Telemetry
    prefix_reuse_hits: u64 = 0,
    prefix_reuse_misses: u64 = 0,
    total_cached_prompt_tokens: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_tokens_emitted: u64 = 0,
    guest_requests_served: u64 = 0,

    pub fn create(
        allocator: std.mem.Allocator,
        device: *Device,
        dir: Io.Dir,
        io: Io,
        rfrt_path: []const u8,
        cfg: Qwen4ServeConfig,
    ) !*Qwen4ServeEngine {
        if (cfg.draft_mode != .cascade and cfg.draft_mode != .none) {
            return error.InvalidConfig;
        }

        const self = try allocator.create(Qwen4ServeEngine);
        errdefer allocator.destroy(self);

        var q4_kernels = try qwen4.Qwen4KernelLib.init(device);
        errdefer q4_kernels.deinit();
        var q38_kernels = try qwen38.Qwen38KernelLib.init(device);
        errdefer q38_kernels.deinit();

        var weights = try qwen4.Qwen4MetalWeights.loadFromRfrtWithOptions(
            allocator,
            device,
            dir,
            io,
            rfrt_path,
            .{ .load_vision = cfg.load_vision and !cfg.vision_on_demand, .cpu_embed = cfg.cpu_embed, .expert_slots = cfg.expert_slots },
        );
        errdefer weights.deinit();

        const rfrt_path_owned: ?[]u8 = if (cfg.vision_on_demand and weights.config.has_vision)
            try allocator.dupe(u8, rfrt_path)
        else
            null;
        errdefer if (rfrt_path_owned) |p| allocator.free(p);

        const kv_cache_dir_owned: ?[]u8 = if (cfg.kv_cache_dir) |dpath|
            try allocator.dupe(u8, dpath)
        else
            null;
        errdefer if (kv_cache_dir_owned) |p| allocator.free(p);
        if (kv_cache_dir_owned) |cache_dir| {
            try Io.Dir.cwd().createDirPath(io, cache_dir);
            const max_bytes = cfg.kv_cache_max_gib *| (1024 * 1024 * 1024);
            _ = qwen4.kv_disk_cache.prune(allocator, io, cache_dir, cfg.kv_cache_ttl_days, max_bytes) catch {};
        }

        const has_mtp_weights: bool = if (@hasField(qwen4.Qwen4Config, "has_mtp"))
            weights.config.has_mtp
        else
            false;
        const want_dflash2 = (cfg.draft_mode == .cascade) and (cfg.dflash2_dir != null or weights.config.has_dflash2);
        if (cfg.draft_mode == .cascade and !want_dflash2 and !has_mtp_weights) {
            return error.InvalidConfig;
        }

        var photon_kernels: ?metal.PhotonKernelLib = null;
        errdefer if (photon_kernels) |*pk| pk.deinit();
        var int8_kernels: ?metal.int8_kernels.Int8KernelLib = null;
        errdefer if (int8_kernels) |*ik| ik.deinit();
        var vision_kernels: ?qwen38.Qwen38VisionKernelLib = null;
        errdefer if (vision_kernels) |*vk| vk.deinit();
        var dflash2_kernels: ?qwen38.dflash2.DFlash2KernelLib = null;
        errdefer if (dflash2_kernels) |*dk| dk.deinit();
        var dflash2_weights: ?qwen38.dflash2.DFlash2MetalWeights = null;
        errdefer if (dflash2_weights) |*dw| dw.deinit();

        const want_vision_kernels = weights.vision != null or (cfg.vision_on_demand and weights.config.has_vision);
        if (want_vision_kernels or want_dflash2) {
            photon_kernels = try metal.PhotonKernelLib.init(device);
        }
        if (want_vision_kernels) {
            vision_kernels = try qwen38.Qwen38VisionKernelLib.init(device);
        }
        if (want_dflash2) {
            int8_kernels = try metal.int8_kernels.Int8KernelLib.init(device);
            dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(device);
            var dw = if (cfg.dflash2_dir) |df_dir|
                try qwen38.dflash2.DFlash2MetalWeights.loadFromSafetensorsDir(
                    allocator,
                    io,
                    device,
                    df_dir,
                    .i8,
                    .private,
                )
            else if (weights.engram_rfrt) |*rf|
                try qwen38.dflash2.DFlash2MetalWeights.loadFromQ4Rfrt(allocator, device, rf, .private)
            else blk: {
                var rf = try qwen4.Q4RfrtFile.open(allocator, dir, io, rfrt_path);
                defer rf.deinit();
                break :blk try qwen38.dflash2.DFlash2MetalWeights.loadFromQ4Rfrt(allocator, device, &rf, .private);
            };
            errdefer dw.deinit();
            if (dw.config.hidden_size != weights.config.hidden_size or
                dw.config.vocab_size != weights.config.vocab_size)
            {
                return error.InvalidConfig;
            }
            for (dw.config.targetLayers()) |tid| {
                if (tid >= weights.config.num_hidden_layers) return error.InvalidConfig;
            }
            dflash2_weights = dw;
        }

        const max_verify: usize = QWEN4_MAX_VERIFY;
        const vocab_size = weights.config.vocab_size;

        const logits_scratch = try allocator.alloc(f32, vocab_size);
        errdefer allocator.free(logits_scratch);

        var suffix_drafter = try suffix_draft.AdaptiveSuffixDrafter.init(allocator, .{
            .max_draft = QWEN4_MAX_VERIFY - 1,
        });
        errdefer suffix_drafter.deinit();

        var spec_ctrl = AdaptiveSpecController.init(@max(@as(usize, 1), @min(cfg.draft_k, max_verify - 1)));
        spec_ctrl.min_suffix_bypass_len = 3;

        self.* = .{
            .allocator = allocator,
            .device = device,
            .io = io,
            .rfrt_path_owned = rfrt_path_owned,
            .kv_cache_dir_owned = kv_cache_dir_owned,
            .config = cfg,
            .qwen4_kernels = q4_kernels,
            .qwen38_kernels = q38_kernels,
            .photon_kernels = photon_kernels,
            .int8_kernels = int8_kernels,
            .vision_kernels = vision_kernels,
            .dflash2_kernels = dflash2_kernels,
            .dflash2_weights = dflash2_weights,
            .dflash2_session = null,
            .dflash2_synced = false,
            .weights = weights,
            .session = undefined,
            .guest_session = null,
            .logits_scratch = logits_scratch,
            .suffix_drafter = suffix_drafter,
            .spec_ctrl = spec_ctrl,
        };

        self.session = try qwen4.Qwen4MetalSession.init(
            allocator,
            device,
            &self.qwen4_kernels,
            &self.qwen38_kernels,
            &self.weights,
            .{
                .max_seq = cfg.max_context_tokens,
                .initial_kv_cap = cfg.initial_kv_cap,
                .kv_hot_tokens = cfg.kv_hot_tokens,
                .max_prefill_chunk = cfg.prefill_chunk,
                .max_verify_tokens = max_verify,
                .kv_precision = cfg.kv_precision,
                .use_wy64_prefill = cfg.use_wy64_prefill,
            },
        );
        errdefer self.session.deinit();

        if (want_dflash2) {
            self.dflash2_session = try qwen38.dflash2.DFlash2MetalSession.init(
                allocator,
                device,
                &self.photon_kernels.?,
                &self.qwen38_kernels,
                &self.int8_kernels.?,
                &self.dflash2_kernels.?,
                &self.dflash2_weights.?,
                .{
                    .max_ctx_chunk = 256,
                    .allocate_logits_buffer = true,
                },
            );
        }

        if (self.weights.engram_mmap) |*mm| {
            mm.startBackgroundWarmup();
        }

        return self;
    }

    /// Attaches pre-loaded/synthetic DFlash-2 Metal weights to an initialized engine (transfers ownership of `dw`).
    pub fn attachDFlash2Weights(
        self: *Qwen4ServeEngine,
        dw: qwen38.dflash2.DFlash2MetalWeights,
        draft_mode: DraftMode,
    ) !void {
        if (draft_mode != .cascade) return error.InvalidConfig;
        if (dw.config.hidden_size != self.weights.config.hidden_size or
            dw.config.vocab_size != self.weights.config.vocab_size)
        {
            return error.InvalidConfig;
        }
        if (self.photon_kernels == null) {
            self.photon_kernels = try metal.PhotonKernelLib.init(self.device);
        }
        if (self.int8_kernels == null) {
            self.int8_kernels = try metal.int8_kernels.Int8KernelLib.init(self.device);
        }
        if (self.dflash2_kernels == null) {
            self.dflash2_kernels = try qwen38.dflash2.DFlash2KernelLib.init(self.device);
        }
        if (self.guest_dflash2_session) |*gds| {
            gds.deinit();
            self.guest_dflash2_session = null;
        }
        if (self.dflash2_session) |*ds| {
            ds.deinit();
            self.dflash2_session = null;
        }
        if (self.dflash2_weights) |*old_w| {
            old_w.deinit();
            self.dflash2_weights = null;
        }
        self.dflash2_weights = dw;
        self.dflash2_session = try qwen38.dflash2.DFlash2MetalSession.init(
            self.allocator,
            self.device,
            &self.photon_kernels.?,
            &self.qwen38_kernels,
            &self.int8_kernels.?,
            &self.dflash2_kernels.?,
            &self.dflash2_weights.?,
            .{
                .max_ctx_chunk = 256,
                .allocate_logits_buffer = true,
            },
        );
        self.config.draft_mode = draft_mode;
        self.dflash2_synced = (self.session.pos == 0);
    }

    pub fn destroy(self: *Qwen4ServeEngine) void {
        if (self.guest_dflash2_session) |*gds| gds.deinit();
        if (self.guest_suffix_drafter) |*gsd| gsd.deinit();
        if (self.dflash2_session) |*ds| ds.deinit();
        if (self.guest_session) |*gs| gs.deinit();
        self.session.deinit();
        for (&self.prefix_slots) |*sl| {
            sl.tokens.deinit(self.allocator);
            if (sl.prefill_logits.len > 0) self.allocator.free(sl.prefill_logits);
        }
        self.active_tokens.deinit(self.allocator);
        self.suffix_drafter.deinit();
        self.allocator.free(self.logits_scratch);
        if (self.dflash2_weights) |*dw| dw.deinit();
        if (self.dflash2_kernels) |*dk| dk.deinit();
        self.weights.deinit();
        if (self.kv_cache_dir_owned) |p| self.allocator.free(p);
        if (self.rfrt_path_owned) |p| self.allocator.free(p);
        if (self.vision_kernels) |*vk| vk.deinit();
        if (self.int8_kernels) |*ik| ik.deinit();
        if (self.photon_kernels) |*pk| pk.deinit();
        self.qwen38_kernels.deinit();
        self.qwen4_kernels.deinit();
        self.allocator.destroy(self);
    }

    pub fn quantName(self: *const Qwen4ServeEngine) []const u8 {
        _ = self;
        return "hint8";
    }

    pub fn kvQuantName(self: *const Qwen4ServeEngine) []const u8 {
        return self.config.kv_precision.name();
    }

    pub fn maxContextTokens(self: *const Qwen4ServeEngine) usize {
        return self.config.max_context_tokens;
    }

    pub fn vocabSize(self: *const Qwen4ServeEngine) usize {
        return self.weights.config.vocab_size;
    }

    pub fn weightsGpuBytes(self: *const Qwen4ServeEngine) u64 {
        var total = self.weights.gpuBytes();
        if (self.dflash2_weights) |*dw| total += dw.gpuByteLen();
        return total;
    }

    pub fn hasDFlash2(self: *const Qwen4ServeEngine) bool {
        return self.dflash2_session != null;
    }

    pub fn hasPle(self: *const Qwen4ServeEngine) bool {
        return self.weights.ple != null;
    }

    pub fn hasVision(self: *const Qwen4ServeEngine) bool {
        return (self.weights.vision != null or (self.config.vision_on_demand and self.weights.config.has_vision)) and
            self.photon_kernels != null and self.vision_kernels != null;
    }

    pub fn visionConfig(self: *const Qwen4ServeEngine) ?qwen38.VisionMetadata {
        if (self.weights.vision) |*vw| return vw.config;
        if (self.config.vision_on_demand and self.weights.config.has_vision) return self.weights.config.vision_config;
        return null;
    }

    pub fn modelConfig(self: *const Qwen4ServeEngine) *const qwen4.Qwen4Config {
        return &self.weights.config;
    }

    pub fn smartResizeOptions(self: *const Qwen4ServeEngine) qwen38.SmartResizeOptions {
        if (self.visionConfig()) |vm| {
            if (vm.num_position_embeddings > 0 and vm.num_position_embeddings < 256) {
                const factor = vm.spatialFactor();
                const grid_side = std.math.sqrt(vm.num_position_embeddings);
                const max_side = @max(factor, grid_side * vm.patch_size);
                return .{
                    .min_pixels = factor * factor,
                    .max_pixels = @min(qwen38.vision.DEFAULT_MAX_PIXELS, max_side * max_side),
                };
            }
        }
        return .{};
    }

    pub fn statsSnapshot(self: *const Qwen4ServeEngine) Q38pStatsSnapshot {
        var valid_slots: usize = 0;
        var max_toks: usize = self.active_tokens.items.len;
        for (self.prefix_slots) |sl| {
            if (sl.valid) {
                valid_slots += 1;
                if (sl.tokens.items.len > max_toks) max_toks = sl.tokens.items.len;
            }
        }
        return .{
            .has_cached_prefix = valid_slots > 0 or self.active_tokens.items.len > 0,
            .cached_prefix_tokens = max_toks,
            .cached_prefix_slots = valid_slots,
            .prefix_reuse_hits = self.prefix_reuse_hits,
            .prefix_reuse_misses = self.prefix_reuse_misses,
            .total_cached_prompt_tokens = self.total_cached_prompt_tokens,
            .total_spec_proposed = self.total_spec_proposed,
            .total_spec_accepted = self.total_spec_accepted,
            .total_tokens_emitted = self.total_tokens_emitted,
            .guest_requests_served = self.guest_requests_served,
        };
    }

    fn recordDiskSave(self: *Qwen4ServeEngine, tokens: []const u32, file_hex: [32]u8) void {
        if (tokens.len == 0) return;
        const p_hash = qwen4.kv_disk_cache.computePrefixHash64(tokens);
        self.disk_save_tick +%= 1;
        const tick = self.disk_save_tick;

        var empty_idx: ?usize = null;
        var oldest_idx: usize = 0;
        var oldest_tick: u64 = std.math.maxInt(u64);
        for (self.recent_disk_saves, 0..) |rec, idx| {
            if (rec.seq_len == tokens.len and rec.prefix_hash == p_hash) {
                self.recent_disk_saves[idx] = .{
                    .prefix_hash = p_hash,
                    .seq_len = tokens.len,
                    .use_tick = tick,
                    .file_hex = file_hex,
                };
                return;
            }
            if (rec.seq_len == 0 and empty_idx == null) {
                empty_idx = idx;
            } else if (rec.use_tick < oldest_tick) {
                oldest_tick = rec.use_tick;
                oldest_idx = idx;
            }
        }
        const target = empty_idx orelse oldest_idx;
        self.recent_disk_saves[target] = .{
            .prefix_hash = p_hash,
            .seq_len = tokens.len,
            .use_tick = tick,
            .file_hex = file_hex,
        };
    }

    fn cacheFileExists(self: *const Qwen4ServeEngine, cache_dir: []const u8, file_hex: *const [32]u8) bool {
        var dir = Io.Dir.cwd().openDir(self.io, cache_dir, .{}) catch return false;
        defer dir.close(self.io);
        const fname = qwen4.kv_disk_cache.formatCacheFileName(file_hex);
        return qwen4.kv_disk_cache.isCurrentCacheFile(dir, self.io, &fname);
    }

    fn maybeSaveDiskCache(
        self: *Qwen4ServeEngine,
        sess: *qwen4.Qwen4MetalSession,
        logits_opt: ?[]const f32,
    ) void {
        const cache_dir = self.kv_cache_dir_owned orelse return;
        if (!self.shouldSaveDiskCache(self.active_tokens.items, cache_dir)) return;
        std.debug.assert(sess.pos == self.active_tokens.items.len);
        const max_bytes = self.config.kv_cache_max_gib *| (1024 * 1024 * 1024);
        const df_save: ?*qwen38.dflash2.DFlash2MetalSession = if (self.dflash2_session) |*df|
            (if (self.dflash2_synced and df.ctx_len == self.active_tokens.items.len) df else null)
        else
            null;
        const t_save0 = metal.profiler.hostTimeNs();
        if (qwen4.kv_disk_cache.save(
            self.allocator,
            self.io,
            cache_dir,
            self.weights.model_fingerprint,
            sess,
            self.active_tokens.items,
            .{
                .ttl_days = self.config.kv_cache_ttl_days,
                .max_bytes = max_bytes,
                .logits = logits_opt,
                .dflash2_session = df_save,
            },
        )) |save_res| {
            self.recordDiskSave(self.active_tokens.items, save_res.file_hex);
            const elapsed_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t_save0)) / 1_000_000.0;
            std.debug.print(
                "[kv-disk-cache] SAVED seq_len={d} bytes={d} dflash2={} file={s} ({d:.1} ms)\n",
                .{ save_res.seq_len, save_res.bytes_written, save_res.saved_dflash2, save_res.file_name, elapsed_ms },
            );
        } else |err| {
            std.debug.print("[kv-disk-cache] WARN save failed: {s}\n", .{@errorName(err)});
        }
    }

    fn shouldSaveDiskCache(self: *Qwen4ServeEngine, tokens: []const u32, cache_dir: []const u8) bool {
        if (tokens.len < self.config.kv_cache_min_tokens or tokens.len == 0) return false;

        const exact_hex = qwen4.kv_disk_cache.computePrefixHashHex(
            self.weights.model_fingerprint,
            self.config.kv_precision,
            tokens,
        );
        if (self.cacheFileExists(cache_dir, &exact_hex)) {
            self.recordDiskSave(tokens, exact_hex);
            return false;
        }

        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (self.recent_disk_saves, 0..) |rec, idx| {
            if (rec.seq_len == 0 or rec.seq_len > tokens.len) continue;
            if (rec.seq_len <= best_len) continue;
            if (qwen4.kv_disk_cache.computePrefixHash64(tokens[0..rec.seq_len]) == rec.prefix_hash) {
                best_len = rec.seq_len;
                best_idx = idx;
            }
        }
        if (best_idx) |bi| {
            const growth = tokens.len - best_len;
            if (growth < DISK_CACHE_SAVE_GROWTH_TOKENS and
                self.cacheFileExists(cache_dir, &self.recent_disk_saves[bi].file_hex))
            {
                return false;
            }
        }
        return true;
    }

    fn longestCommonPrefix(a: []const u32, b: []const u32) usize {
        const lim = @min(a.len, b.len);
        var i: usize = 0;
        while (i < lim and a[i] == b[i]) : (i += 1) {}
        return i;
    }

    fn selectSlotForSave(self: *const Qwen4ServeEngine, protected_a: ?usize, protected_b: ?usize) usize {
        for (self.prefix_slots, 0..) |sl, i| {
            if (!sl.valid) return i;
        }
        var oldest_idx: usize = 0;
        var oldest_seq: u64 = std.math.maxInt(u64);
        var found_non_protected = false;
        for (self.prefix_slots, 0..) |sl, i| {
            if ((protected_a != null and i == protected_a.?) or (protected_b != null and i == protected_b.?)) continue;
            if (!found_non_protected or sl.last_used_seq < oldest_seq) {
                oldest_seq = sl.last_used_seq;
                oldest_idx = i;
                found_non_protected = true;
            }
        }
        if (found_non_protected) return oldest_idx;
        return 0;
    }

    fn invalidateAllPrefixSlots(self: *Qwen4ServeEngine) void {
        for (&self.prefix_slots) |*sl| {
            sl.tokens.clearRetainingCapacity();
            sl.has_prefill_logits = false;
            sl.valid = false;
            sl.last_used_seq = 0;
        }
        self.active_slot_idx = null;
    }

    fn invalidateDeeperPrefixSlots(self: *Qwen4ServeEngine, max_keep_pos: usize) void {
        for (&self.prefix_slots) |*sl| {
            if (sl.valid and sl.tokens.items.len > max_keep_pos) {
                sl.tokens.clearRetainingCapacity();
                sl.has_prefill_logits = false;
                sl.valid = false;
                sl.last_used_seq = 0;
            }
        }
    }

    pub fn hasExactPrefixCacheHit(self: *const Qwen4ServeEngine, prompt: []const u32) bool {
        if (prompt.len == 0) return false;
        for (&self.prefix_slots) |*sl| {
            if (sl.valid and sl.has_prefill_logits and sl.tokens.items.len == prompt.len and std.mem.eql(u32, sl.tokens.items, prompt)) {
                return true;
            }
        }
        return false;
    }

    fn findExactPrefixSlot(self: *const Qwen4ServeEngine, tokens: []const u32) ?usize {
        for (&self.prefix_slots, 0..) |*sl, idx| {
            if (sl.valid and sl.tokens.items.len == tokens.len and std.mem.eql(u32, sl.tokens.items, tokens)) {
                return idx;
            }
        }
        return null;
    }

    fn longestValidMainPrefixLen(self: *const Qwen4ServeEngine) usize {
        var best: usize = self.active_tokens.items.len;
        for (&self.prefix_slots) |*sl| {
            if (sl.valid and sl.tokens.items.len > best) {
                best = sl.tokens.items.len;
            }
        }
        return best;
    }

    fn bestMainPrefixMatchLen(self: *const Qwen4ServeEngine, prompt: []const u32) usize {
        var best: usize = if (self.active_tokens.items.len > 0)
            longestCommonPrefix(self.active_tokens.items, prompt)
        else
            0;
        for (&self.prefix_slots) |*sl| {
            if (sl.valid and sl.tokens.items.len > 0) {
                const m = longestCommonPrefix(sl.tokens.items, prompt);
                if (m > best) best = m;
            }
        }
        return best;
    }

    fn findDeepestStrictAncestorSlot(self: *const Qwen4ServeEngine, max_len: usize) ?usize {
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (self.prefix_slots, 0..) |sl, i| {
            if (sl.valid and sl.tokens.items.len < max_len and sl.tokens.items.len > best_len) {
                best_len = sl.tokens.items.len;
                best_idx = i;
            }
        }
        return best_idx;
    }

    fn saveActiveCheckpoint(
        self: *Qwen4ServeEngine,
        protected_a: ?usize,
        protected_b: ?usize,
        logits_opt: ?[]const f32,
    ) !?usize {
        if (self.active_tokens.items.len == 0) return null;
        std.debug.assert(self.session.pos == self.active_tokens.items.len);
        if (self.findExactPrefixSlot(self.active_tokens.items)) |existing_idx| {
            const sl = &self.prefix_slots[existing_idx];
            if (logits_opt) |lg| {
                if (sl.prefill_logits.len != lg.len) {
                    if (sl.prefill_logits.len > 0) self.allocator.free(sl.prefill_logits);
                    sl.prefill_logits = try self.allocator.alloc(f32, lg.len);
                }
                @memcpy(sl.prefill_logits, lg);
                sl.has_prefill_logits = true;
            }
            self.prefix_use_counter += 1;
            sl.last_used_seq = self.prefix_use_counter;
            self.active_slot_idx = existing_idx;
            return existing_idx;
        }
        const slot_idx = self.selectSlotForSave(protected_a, protected_b);
        try self.session.savePrefixCheckpoint(slot_idx);
        if (self.dflash2_session) |*df| {
            if (self.dflash2_synced and df.ctx_len == self.active_tokens.items.len) {
                _ = try df.savePrefixCheckpointAt(slot_idx);
            }
        }
        const sl = &self.prefix_slots[slot_idx];
        sl.tokens.clearRetainingCapacity();
        try sl.tokens.appendSlice(self.allocator, self.active_tokens.items);
        if (logits_opt) |lg| {
            if (sl.prefill_logits.len != lg.len) {
                if (sl.prefill_logits.len > 0) self.allocator.free(sl.prefill_logits);
                sl.prefill_logits = try self.allocator.alloc(f32, lg.len);
            }
            @memcpy(sl.prefill_logits, lg);
            sl.has_prefill_logits = true;
        } else {
            sl.has_prefill_logits = false;
        }
        sl.valid = true;
        self.prefix_use_counter += 1;
        sl.last_used_seq = self.prefix_use_counter;
        self.active_slot_idx = slot_idx;
        return slot_idx;
    }

    fn shouldUseGuestScope(self: *const Qwen4ServeEngine, req: Q38pRunRequest) bool {
        if (req.preprocessed_images.len > 0) return false;
        const main_len = self.longestValidMainPrefixLen();
        if (main_len < q38p_backend.GUEST_MIN_MAIN_PREFIX) return false;
        const guest_cap = @min(q38p_backend.GUEST_SESSION_MAX_SEQ, self.config.max_context_tokens);
        if (req.prompt.len +| req.max_new_tokens >= guest_cap) return false;
        if (req.prompt.len > q38p_backend.GUEST_MAX_PROMPT_TOKENS) return false;
        if (req.prompt.len * 2 > main_len) return false;
        const match_len = self.bestMainPrefixMatchLen(req.prompt);
        return match_len < q38p_backend.GUEST_MAX_SHARED_PREFIX and match_len * 4 < main_len;
    }

    /// Keeps the lazy GuestScope session strictly bounded to `GUEST_SESSION_MAX_SEQ` (4K tokens)
    /// so its KV footprint never grows like the main session; retaining this compact 4K cache
    /// avoids re-allocating ~100 Metal buffers and kernel libs on frequent short background calls.
    fn ensureGuestSession(self: *Qwen4ServeEngine) !*qwen4.Qwen4MetalSession {
        if (self.guest_session == null) {
            const guest_max_seq: usize = @max(
                @as(usize, 32),
                @min(q38p_backend.GUEST_SESSION_MAX_SEQ, self.config.max_context_tokens),
            );
            self.guest_session = try qwen4.Qwen4MetalSession.init(
                self.allocator,
                self.device,
                &self.qwen4_kernels,
                &self.qwen38_kernels,
                &self.weights,
                .{
                    .max_seq = guest_max_seq,
                    .kv_hot_tokens = self.config.kv_hot_tokens,
                    .max_prefill_chunk = @min(self.config.prefill_chunk, @as(usize, 1024)),
                    .max_verify_tokens = QWEN4_MAX_VERIFY,
                    .kv_precision = self.config.kv_precision,
                    .use_wy64_prefill = self.config.use_wy64_prefill,
                },
            );
        }
        if (self.config.draft_mode == .cascade and self.dflash2_weights != null) {
            if (self.guest_dflash2_session == null) {
                self.guest_dflash2_session = try qwen38.dflash2.DFlash2MetalSession.init(
                    self.allocator,
                    self.device,
                    &self.photon_kernels.?,
                    &self.qwen38_kernels,
                    &self.int8_kernels.?,
                    &self.dflash2_kernels.?,
                    &self.dflash2_weights.?,
                    .{
                        .max_ctx_chunk = 256,
                        .allocate_logits_buffer = true,
                    },
                );
            }
            if (self.guest_suffix_drafter == null) {
                self.guest_suffix_drafter = try suffix_draft.AdaptiveSuffixDrafter.init(self.allocator, .{
                    .max_draft = QWEN4_MAX_VERIFY - 1,
                    .enable_cross_turn = false,
                });
            }
        }
        return &self.guest_session.?;
    }

    fn isStopToken(self: *const Qwen4ServeEngine, tok: u32, req: Q38pRunRequest) bool {
        if (req.ignore_eos) return false;
        if (req.eos_token_id) |eos| {
            if (tok == eos) return true;
        }
        const cfg = &self.weights.config;
        for (cfg.stop_token_ids[0..cfg.stop_token_count]) |st| {
            if (tok == st) return true;
        }
        return false;
    }

    pub fn runRequest(self: *Qwen4ServeEngine, req: Q38pRunRequest) !Q38pRunOutcome {
        return self.runRequestWithShadow(req, null, "");
    }

    pub fn runRequestWithShadow(
        self: *Qwen4ServeEngine,
        req: Q38pRunRequest,
        shadow_tok: ?*const model.Tokenizer,
        shadow_text: []const u8,
    ) !Q38pRunOutcome {
        return switch (try self.runRequestWithPeerWatch(req, shadow_tok, shadow_text, null)) {
            .completed => |o| o,
            .handed_over => unreachable,
        };
    }

    /// Runs a single-stream request on our full-speed `SAM + DFlash-2-Agent` + prefix cache +
    /// `GuestScope` path. When `waiting_peers` becomes `> 0` mid-decode, cleanly hands the live
    /// stream off into Batch Slot 0 (leaving main prefix cache & DFlash-2 intact) so newly
    /// arrived concurrent requests immediately enter true continuous batching (`B = 2..8`)!
    pub fn runRequestWithPeerWatch(
        self: *Qwen4ServeEngine,
        req: Q38pRunRequest,
        shadow_tok: ?*const model.Tokenizer,
        shadow_text: []const u8,
        waiting_peers: ?*const std.atomic.Value(usize),
    ) !RunOrHandover {
        if (req.prompt.len == 0) return error.EmptyPrompt;
        const vocab_size = self.weights.config.vocab_size;
        for (req.prompt) |tok| {
            if (tok >= vocab_size) return error.InvalidTokenId;
        }
        const has_images = req.preprocessed_images.len > 0;
        if (!has_images and req.prompt.len >= self.config.max_context_tokens) return error.ContextLengthExceeded;

        // 1. Check GuestScope for disjoint short background requests (e.g. title/summary/smol calls)
        if (self.shouldUseGuestScope(req)) {
            const gs = try self.ensureGuestSession();
            try gs.reset();
            if (self.guest_dflash2_session) |*gdf| gdf.reset();
            if (self.guest_suffix_drafter) |*gsd| gsd.resetAll();
            self.guest_requests_served += 1;
            var handover: BatchHandoverState = undefined;
            var did_handover = false;
            const out = try self.runGenerationOnSession(gs, req, 0, true, null, "", waiting_peers, &handover, &did_handover);
            if (did_handover) return .{ .handed_over = handover };
            return .{ .completed = out };
        }

        // 2. Find best matching prefix across active session and 4 saved checkpoints (text-only requests)
        const live_valid = !has_images and
            self.active_tokens.items.len > 0 and
            self.session.pos == self.active_tokens.items.len;
        const live_lcp = if (live_valid) longestCommonPrefix(self.active_tokens.items, req.prompt) else 0;
        var best_len: usize = if (live_valid and live_lcp == self.active_tokens.items.len and live_lcp < req.prompt.len) live_lcp else 0;
        var best_slot: ?usize = null; // null = live active session if best_len > 0

        if (!has_images) {
            for (self.prefix_slots, 0..) |sl, si| {
                if (!sl.valid or sl.tokens.items.len == 0) continue;
                const lcp = longestCommonPrefix(sl.tokens.items, req.prompt);
                const strict_prefix = (lcp == sl.tokens.items.len and lcp < req.prompt.len);
                const exact_repeat = (lcp == sl.tokens.items.len and lcp == req.prompt.len and sl.has_prefill_logits);
                if ((strict_prefix or exact_repeat) and lcp > best_len) {
                    best_len = lcp;
                    best_slot = si;
                }
            }
        }

        // 3. Check persistent SSD KV cache if RAM has no full exact match
        var cached_tokens: usize = 0;
        var disk_loaded = false;
        if (!has_images and best_len < req.prompt.len) {
            if (self.kv_cache_dir_owned) |cache_dir| {
                const t_disk0 = metal.profiler.hostTimeNs();
                if (qwen4.kv_disk_cache.findBestMatch(
                    self.allocator,
                    self.io,
                    cache_dir,
                    self.weights.model_fingerprint,
                    self.config.kv_precision,
                    req.prompt,
                    .{ .require_logits_on_exact = true },
                ) catch |err| blk: {
                    std.debug.print("[kv-disk-cache] WARN findBestMatch failed: {s}\n", .{@errorName(err)});
                    break :blk null;
                }) |disk_match_val| {
                    var disk_match = disk_match_val;
                    defer disk_match.deinit(self.allocator);
                    if (disk_match.match_len > best_len) {
                        const logits_dst: ?[]f32 = if (disk_match.match_len == req.prompt.len)
                            self.logits_scratch
                        else
                            null;
                        const df_load: ?*qwen38.dflash2.DFlash2MetalSession = if (self.dflash2_session) |*df| df else null;
                        if (qwen4.kv_disk_cache.load(
                            self.allocator,
                            self.io,
                            disk_match.file_path,
                            &self.session,
                            .{
                                .expected_fingerprint = self.weights.model_fingerprint,
                                .logits_out = logits_dst,
                                .dflash2_session = df_load,
                            },
                        )) |load_res| {
                            self.invalidateAllPrefixSlots();
                            self.active_tokens.clearRetainingCapacity();
                            try self.active_tokens.appendSlice(self.allocator, req.prompt[0..load_res.seq_len]);
                            self.suffix_drafter.resetAll();
                            if (self.dflash2_session) |*df| {
                                if (load_res.dflash2_loaded) {
                                    self.dflash2_synced = true;
                                } else {
                                    df.reset();
                                    self.dflash2_synced = false;
                                }
                            }
                            cached_tokens = load_res.seq_len;
                            self.prefix_reuse_hits += 1;
                            self.total_cached_prompt_tokens += cached_tokens;
                            self.recordDiskSave(req.prompt[0..load_res.seq_len], disk_match.file_hex);
                            disk_loaded = true;
                            const elapsed_ms = @as(f64, @floatFromInt(metal.profiler.hostTimeNs() -| t_disk0)) / 1_000_000.0;
                            std.debug.print(
                                "[kv-disk-cache] HIT seq_len={d}/{d} dflash2={} file={s} ({d:.1} ms)\n",
                                .{ load_res.seq_len, req.prompt.len, load_res.dflash2_loaded, disk_match.file_name, elapsed_ms },
                            );
                        } else |err| {
                            std.debug.print("[kv-disk-cache] WARN load failed ({s}): {s}\n", .{ disk_match.file_name, @errorName(err) });
                            best_len = 0;
                            best_slot = null;
                        }
                    }
                }
            }
        }

        // 4. Prepare main session (RAM prefix cache hit or fresh reset when disk did not load)
        if (!disk_loaded) {
            if (best_len > 0) {
                if (best_slot) |si| {
                    try self.session.restorePrefixCheckpoint(si);
                    self.invalidateDeeperPrefixSlots(best_len);
                    self.active_tokens.clearRetainingCapacity();
                    try self.active_tokens.appendSlice(self.allocator, self.prefix_slots[si].tokens.items);
                    self.prefix_use_counter += 1;
                    self.prefix_slots[si].last_used_seq = self.prefix_use_counter;
                    self.active_slot_idx = si;
                    if (best_len == req.prompt.len) {
                        std.debug.assert(self.prefix_slots[si].has_prefill_logits);
                        @memcpy(self.logits_scratch, self.prefix_slots[si].prefill_logits);
                    }
                    if (self.dflash2_session) |*df| {
                        if (df.prefixCheckpointPosAt(si) == self.prefix_slots[si].tokens.items.len) {
                            try df.restorePrefixCheckpointAt(si);
                            self.dflash2_synced = true;
                        } else {
                            df.reset();
                            self.dflash2_synced = false;
                        }
                    }
                } else {
                    if (self.dflash2_session) |*df| {
                        if (!self.dflash2_synced or df.ctx_len != self.active_tokens.items.len) {
                            df.reset();
                            self.dflash2_synced = false;
                        }
                    }
                }
                cached_tokens = best_len;
                self.prefix_reuse_hits += 1;
                self.total_cached_prompt_tokens += cached_tokens;
            } else {
                try self.session.reset();
                self.active_tokens.clearRetainingCapacity();
                self.invalidateAllPrefixSlots();
                self.suffix_drafter.resetAll();
                if (self.dflash2_session) |*df| df.reset();
                self.dflash2_synced = (!has_images and self.dflash2_session != null);
                self.prefix_reuse_misses += 1;
            }
        }

        var handover: BatchHandoverState = undefined;
        var did_handover = false;
        const out = try self.runGenerationOnSession(&self.session, req, cached_tokens, false, shadow_tok, shadow_text, waiting_peers, &handover, &did_handover);
        if (did_handover) return .{ .handed_over = handover };
        return .{ .completed = out };
    }

    fn runGenerationOnSession(
        self: *Qwen4ServeEngine,
        sess: *qwen4.Qwen4MetalSession,
        req: Q38pRunRequest,
        cached_tokens: usize,
        is_guest: bool,
        shadow_tok: ?*const model.Tokenizer,
        shadow_text: []const u8,
        waiting_peers: ?*const std.atomic.Value(usize),
        handover_out: ?*BatchHandoverState,
        did_handover: *bool,
    ) !Q38pRunOutcome {
        const vocab_size = self.weights.config.vocab_size;
        const uncached = req.prompt[cached_tokens..];

        var guest_spec_ctrl = AdaptiveSpecController.init(@max(@as(usize, 1), @min(self.config.draft_k, sess.scfg.max_verify_tokens - 1)));
        guest_spec_ctrl.min_suffix_bypass_len = 3;
        const spec_ctrl: *AdaptiveSpecController = if (is_guest) &guest_spec_ctrl else blk: {
            self.spec_ctrl.reset();
            break :blk &self.spec_ctrl;
        };

        const has_penalties = req.sampling.hasPenalties();
        const has_images = req.preprocessed_images.len > 0;
        const df_opt: ?*qwen38.dflash2.DFlash2MetalSession = if (is_guest)
            (if (self.config.draft_mode == .cascade and self.guest_dflash2_session != null) &self.guest_dflash2_session.? else null)
        else
            (if (self.config.draft_mode == .cascade and self.dflash2_session != null) &self.dflash2_session.? else null);
        const suf_drafter_opt: ?*suffix_draft.AdaptiveSuffixDrafter = if (is_guest)
            (if (self.guest_suffix_drafter != null) &self.guest_suffix_drafter.? else null)
        else
            &self.suffix_drafter;
        if (has_images) {
            if (df_opt) |df| {
                df.reset();
                if (!is_guest) self.dflash2_synced = true;
            }
        }
        const has_mtp_decl = comptime @hasDecl(qwen4.Qwen4MetalSession, "hasMtp");
        const has_mtp = if (has_mtp_decl) sess.hasMtp() else false;
        if (has_mtp_decl and has_mtp) {
            sess.setMtpEnabled(true);
        }
        defer if (has_mtp_decl and has_mtp) {
            sess.setMtpEnabled(false);
        };

        const keep_dflash2_synced = df_opt != null and (is_guest or self.dflash2_synced);
        const use_spec = (keep_dflash2_synced or (self.config.draft_mode == .cascade and has_mtp)) and
            req.mask == null and
            !req.return_logprobs and
            req.think_budget == null;
        const can_use_dflash2 = use_spec and keep_dflash2_synced;
        const can_use_suffix = use_spec and suf_drafter_opt != null;

        var tap_u16: [qwen4.session.MAX_TAP_LAYERS]u16 = undefined;
        var tap_count: usize = 0;
        var taps_enabled = false;
        if (keep_dflash2_synced) {
            const df = df_opt.?;
            const tids = df.weights.config.targetLayers();
            if (tids.len == 0 or tids.len > qwen4.session.MAX_TAP_LAYERS) {
                return error.InvalidConfig;
            }
            tap_count = tids.len;
            for (tids, 0..) |tid, ti| tap_u16[ti] = @intCast(tid);
        }
        defer if (keep_dflash2_synced) {
            sess.setHiddenTapLayers(&.{}) catch {};
        };

        var encoded_imgs: std.ArrayList(qwen38.EncodedImageResult) = .empty;
        defer {
            for (encoded_imgs.items) |*ei| ei.deinit();
            encoded_imgs.deinit(self.allocator);
        }
        var img_spans: std.ArrayList(qwen38.gdn_cpu.MultimodalImageSpan) = .empty;
        defer img_spans.deinit(self.allocator);

        if (has_images) {
            if (!self.hasVision()) return error.InvalidConfig;
            var temp_vis: ?qwen38.vision.Qwen38VisionMetalWeights = null;
            defer if (temp_vis) |*tv| tv.deinit();
            const vis_weights: *const qwen38.vision.Qwen38VisionMetalWeights = if (self.weights.vision) |*vw|
                vw
            else blk: {
                temp_vis = try qwen4.Qwen4MetalWeights.loadVisionFromRfrt(
                    self.allocator,
                    self.device,
                    Io.Dir.cwd(),
                    self.io,
                    self.rfrt_path_owned orelse return error.InvalidConfig,
                );
                if (temp_vis) |*tv| break :blk tv else return error.InvalidConfig;
            };
            try encoded_imgs.ensureTotalCapacity(self.allocator, req.preprocessed_images.len);
            try img_spans.ensureTotalCapacity(self.allocator, req.preprocessed_images.len);
            for (req.preprocessed_images) |*pre| {
                if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                    return .{
                        .stop_reason = .cancelled,
                        .cached_prompt_tokens = 0,
                        .tokens_emitted = 0,
                        .used_guest_scope = is_guest,
                    };
                }
                var enc = try qwen38.encodePatchesMetal(
                    self.allocator,
                    self.device,
                    &self.photon_kernels.?,
                    &self.vision_kernels.?,
                    vis_weights,
                    pre,
                );
                errdefer enc.deinit();
                encoded_imgs.appendAssumeCapacity(enc);
                const stored = &encoded_imgs.items[encoded_imgs.items.len - 1];
                img_spans.appendAssumeCapacity(.{
                    .embeddings = stored.embeddings,
                    .grid_t = stored.grid_t,
                    .grid_h_merged = stored.grid_h_merged,
                    .grid_w_merged = stored.grid_w_merged,
                });
            }
        }

        // For long uncached prompts, save a semantic chat-boundary or tight tail checkpoint
        // so follow-up questions against the same document reuse ~99.6% of KV/GDN state.
        const stop_slice = self.weights.config.stop_token_ids[0..self.weights.config.stop_token_count];
        const tail_split_opt: ?usize = if (!is_guest and !has_images)
            computeTailSplitOffset(
                uncached,
                stop_slice,
                if (keep_dflash2_synced) df_opt.?.ring_cap else null,
                sess.scfg.max_prefill_chunk,
            )
        else
            null;
        var tail_slot_idx: ?usize = if (!is_guest and !has_images) self.findDeepestStrictAncestorSlot(cached_tokens) else null;
        var appended_uncached_off: usize = 0;

        // Prefill uncached prompt suffix (or multimodal prompt with 3D M-RoPE + ViT embeddings).
        // Exact repeat hits (`uncached.len == 0`) already restored `logits_scratch` and skip prefill completely.
        if (has_images) {
            if (keep_dflash2_synced and !taps_enabled) {
                try sess.setHiddenTapLayers(tap_u16[0..tap_count]);
                taps_enabled = true;
            }
            const prefill_logits = try sess.prefillMultimodalWithDFlash2(
                req.prompt,
                img_spans.items,
                if (keep_dflash2_synced) df_opt else null,
            );
            @memcpy(self.logits_scratch, prefill_logits);
        } else if (uncached.len == 0) {
            if (keep_dflash2_synced and !taps_enabled) {
                try sess.setHiddenTapLayers(tap_u16[0..tap_count]);
                taps_enabled = true;
            }
        } else {
            try sess.ensureQsaCapacity(sess.pos + uncached.len);
            errdefer sess.waitInFlightPrefill() catch {};
            const df_win_start: usize = if (keep_dflash2_synced) blk: {
                const df = df_opt.?;
                const win_anchor = tail_split_opt orelse uncached.len;
                break :blk if (win_anchor > df.ring_cap) win_anchor - df.ring_cap else 0;
            } else uncached.len;
            const win_anchor = tail_split_opt orelse uncached.len;
            const split_at_df_win = keep_dflash2_synced and shouldSplitAtDfWindow(
                win_anchor,
                df_win_start,
                sess.scfg.max_prefill_chunk,
            );
            var off: usize = 0;
            var ple_preloaded = false;
            // Split each segment into balanced chunks (`ceil(len / max_prefill_chunk)`) to eliminate
            // tiny fragmented pre-window chunks. When splitting at `df_win_start` adds zero extra
            // chunks, keep pre-window chunks strictly before `df_win_start` (100% async, taps OFF);
            // otherwise balance across the full segment and ingest only the in-window tail.
            while (off < uncached.len) {
                var seg_limit = if (tail_split_opt) |ts|
                    (if (off < ts) ts else uncached.len)
                else
                    uncached.len;
                if (split_at_df_win and off < df_win_start and df_win_start < seg_limit) {
                    seg_limit = df_win_start;
                }
                const take = nextBalancedChunkLen(seg_limit - off, sess.scfg.max_prefill_chunk);
                const next_off = off + take;
                const is_last = (next_off == uncached.len);
                const is_tail_split = (tail_split_opt != null and next_off == tail_split_opt.?);
                const overlaps_window = keep_dflash2_synced and (next_off > df_win_start);
                if (keep_dflash2_synced) {
                    if (!overlaps_window and taps_enabled) {
                        try sess.setHiddenTapLayers(&.{});
                        taps_enabled = false;
                    } else if (overlaps_window and !taps_enabled) {
                        try sess.setHiddenTapLayers(tap_u16[0..tap_count]);
                        taps_enabled = true;
                    }
                }
                const next_tokens: ?[]const u32 = if (!is_last and !is_tail_split) blk: {
                    var next_lim = if (tail_split_opt) |ts|
                        (if (next_off < ts) ts else uncached.len)
                    else
                        uncached.len;
                    if (split_at_df_win and next_off < df_win_start and df_win_start < next_lim) {
                        next_lim = df_win_start;
                    }
                    const next_take = nextBalancedChunkLen(next_lim - next_off, sess.scfg.max_prefill_chunk);
                    break :blk uncached[next_off .. next_off + next_take];
                } else null;

                if (!overlaps_window and !is_last and !is_tail_split) {
                    try sess.prefillChunkAsync(
                        uncached[off..next_off],
                        ple_preloaded,
                        next_tokens,
                    );
                    ple_preloaded = (next_tokens != null);
                    if (keep_dflash2_synced) df_opt.?.advanceContextLen(take);
                } else {
                    const lg_opt = try sess.prefillChunkOverlapped(
                        uncached[off..next_off],
                        is_last,
                        ple_preloaded,
                        next_tokens,
                    );
                    ple_preloaded = (next_tokens != null);

                    if (keep_dflash2_synced) {
                        const df = df_opt.?;
                        if (overlaps_window) {
                            if (off < df_win_start) {
                                const skip_n = df_win_start - off;
                                const ingest_n = next_off - df_win_start;
                                df.advanceContextLen(skip_n);
                                const tap_range = sess.tappedHiddenTailRange(ingest_n) orelse return error.InvalidConfig;
                                try df.ingestTargetContextGpu(tap_range, ingest_n, false);
                            } else {
                                const tap_range = sess.tappedHiddenRange(take) orelse return error.InvalidConfig;
                                try df.ingestTargetContextGpu(tap_range, take, false);
                            }
                        } else {
                            df.advanceContextLen(take);
                        }
                    }
                    if (is_tail_split) {
                        try self.active_tokens.appendSlice(self.allocator, uncached[appended_uncached_off..next_off]);
                        appended_uncached_off = next_off;
                        std.debug.assert(sess.pos == self.active_tokens.items.len);
                        tail_slot_idx = try self.saveActiveCheckpoint(self.active_slot_idx, null, null);
                    }
                    if (is_last) {
                        @memcpy(self.logits_scratch, lg_opt.?);
                    }
                }
                off = next_off;
            }
        }
        var prefill_slot_idx: ?usize = null;
        if (!is_guest and !has_images) {
            if (appended_uncached_off < uncached.len) {
                try self.active_tokens.appendSlice(self.allocator, uncached[appended_uncached_off..]);
            }
            std.debug.assert(sess.pos == self.active_tokens.items.len);
            // Save prefill boundary checkpoint + logits so exact repeats hit 100% (`0` prefill tokens)
            // and multi-turn re-renders still get an exact prefix-cache hit on the full prior prompt!
            prefill_slot_idx = try self.saveActiveCheckpoint(tail_slot_idx, self.active_slot_idx, self.logits_scratch);
        }

        var sampler = try generation.Sampler.init(req.sampling);
        var penalty_state = generation.TokenPenaltyState{};
        defer penalty_state.deinit(self.allocator);
        if (has_penalties) {
            try penalty_state.recordPromptTokens(self.allocator, req.prompt);
        }
        var pen_cache = if (use_spec and has_penalties)
            try IncrementalVerifyPenaltyCache.init(self.allocator, &penalty_state, req.sampling)
        else
            IncrementalVerifyPenaltyCache{};
        defer pen_cache.deinit(self.allocator);
        const proc_opt: ?generation.LogitProcessor = if (req.mask) |m| m.logitProcessor() else null;
        var generated: std.ArrayList(u32) = .empty;
        defer generated.deinit(self.allocator);

        var emitted: usize = 0;
        var stop_reason: generation.StopReason = .max_tokens;
        var think_forced_close = false;
        var in_think = if (req.think_budget) |tb| tb.prompt_opened_think else false;
        var think_tokens_emitted: usize = 0;

        // Helper to apply mask + penalties + sample from `logits_buf`
        const sampleFrom = struct {
            fn call(
                allocator: std.mem.Allocator,
                samp: *generation.Sampler,
                logits: []const f32,
                pen: *const generation.TokenPenaltyState,
                proc: ?generation.LogitProcessor,
                ret_lp: bool,
                top_lp: u8,
            ) !struct { tok: u32, lp: ?generation.TokenLogprob } {
                const tok = try samp.sampleFull(allocator, logits, pen, proc);
                const lp: ?generation.TokenLogprob = if (ret_lp)
                    try generation.computeTokenLogprobs(logits, tok, top_lp)
                else
                    null;
                return .{ .tok = tok, .lp = lp };
            }
        }.call;

        var next_tok: u32 = 0;
        var have_next = false;
        const LogitsSource = enum {
            scratch,
            sess_logits_buf,
            verify_row,
            unavailable,
        };
        var logits_src: LogitsSource = if (!has_images) .scratch else .unavailable;
        var logits_verify_row: usize = 0;

        // Emit token 0 immediately BEFORE running the 3 shadow BPE re-tokenizations + SAM
        // prompt indexing so warm/exact-cache TTFT never waits on suffix indexing!
        if (req.max_new_tokens > 0) {
            if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                return .{
                    .stop_reason = .cancelled,
                    .cached_prompt_tokens = cached_tokens,
                    .tokens_emitted = 0,
                    .used_guest_scope = is_guest,
                };
            }
            const first = try sampleFrom(self.allocator, &sampler, self.logits_scratch, &penalty_state, proc_opt, req.return_logprobs, req.top_logprobs);
            if (self.isStopToken(first.tok, req)) {
                if (!is_guest and !has_images) {
                    self.maybeSaveDiskCache(sess, self.logits_scratch);
                }
                return .{
                    .stop_reason = .eos,
                    .cached_prompt_tokens = cached_tokens,
                    .tokens_emitted = 0,
                    .used_guest_scope = is_guest,
                };
            }
            try req.emitter.push(first.tok, first.lp);
            try generated.append(self.allocator, first.tok);
            if (has_penalties) {
                try penalty_state.recordGeneratedToken(self.allocator, first.tok);
                if (use_spec) try pen_cache.recordGenerated(self.allocator, first.tok);
            }
            if (req.mask) |m| m.advanceToken(first.tok);
            emitted += 1;
            self.total_tokens_emitted += 1;
            next_tok = first.tok;
            have_next = true;

            if (req.think_budget) |tb| {
                if (tb.think_open_token_id) |oid| {
                    if (first.tok == oid) in_think = true;
                }
                if (tb.think_close_token_id) |cid| {
                    if (first.tok == cid) in_think = false;
                }
                if (in_think) think_tokens_emitted += 1;
            }
        }

        // Maintain cross-turn suffix history & optional diff/JSON shadow views AFTER emitting token 0.
        if (can_use_suffix and have_next and emitted < req.max_new_tokens) {
            const sd = suf_drafter_opt.?;
            try sd.startNewTurn();
            if (shadow_tok) |tok| {
                if (shadow_text.len > 0) {
                    try sd.indexShadowDiffLines(tok, shadow_text);
                    try sd.indexShadowJsonEscaped(tok, shadow_text);
                }
            }
            try sd.appendTokens(req.prompt);
            try sd.appendToken(next_tok);
        }

        const pen_row: []f32 = if (use_spec and has_penalties)
            try self.allocator.alloc(f32, vocab_size)
        else
            &.{};
        defer if (pen_row.len > 0) self.allocator.free(pen_row);

        var lm_head_view: qwen38.gdn_metal.MetalLinearWeight = undefined;
        const target_shared: ?qwen38.dflash2.TargetSharedRef = if (can_use_dflash2)
            try sess.sharedDFlash2Ref(&lm_head_view)
        else
            null;
        var df_k_ctrl = DFlash2VerifyKController{};
        var df_vocab_specials: [7]u32 = undefined;
        var df_vocab_special_n: usize = 0;
        {
            const cfg_v = self.weights.config;
            df_vocab_specials[df_vocab_special_n] = cfg_v.eos_token_id;
            df_vocab_special_n += 1;
            for (cfg_v.stop_token_ids[0..cfg_v.stop_token_count]) |st| {
                if (df_vocab_special_n < df_vocab_specials.len) {
                    df_vocab_specials[df_vocab_special_n] = st;
                    df_vocab_special_n += 1;
                }
            }
            if (req.eos_token_id) |eos| {
                if (df_vocab_special_n < df_vocab_specials.len) {
                    df_vocab_specials[df_vocab_special_n] = eos;
                    df_vocab_special_n += 1;
                }
            }
            if (df_opt) |df| {
                if (df_vocab_special_n < df_vocab_specials.len) {
                    df_vocab_specials[df_vocab_special_n] = df.weights.config.mask_token_id;
                    df_vocab_special_n += 1;
                }
            }
        }
        var df_vocab_ctrl = qwen38.dflash2.AdaptiveDraftVocabController.init(vocab_size, df_vocab_specials[0..df_vocab_special_n]);
        df_vocab_ctrl.observePromptTail(req.prompt);
        if (have_next) df_vocab_ctrl.observeToken(next_tok);
        defer if (df_opt) |df| df.setDraftVocabWindow(.full);
        var pending_df_ingest_n: usize = 0;
        var pending_mtp_accepted: [16]u32 = undefined;
        var pending_mtp_accepted_len: usize = 0;
        const mtp_synced: bool = if (has_mtp_decl and has_mtp and !has_images)
            (sess.pos > 0 and sess.mtp_pos + 1 == sess.pos)
        else
            false;
        var m1_sparse_scratch: std.ArrayList(speculative.SparseProb) = .empty;
        defer m1_sparse_scratch.deinit(self.allocator);
        // Declared after `defer sess.setHiddenTapLayers(&.{})` so LIFO flushes pending/stashed taps
        // into DFlash-2 before disabling taps — keeping `df.ctx_len == active_tokens.items.len`!
        defer if (keep_dflash2_synced) {
            if (df_opt) |df| {
                if (df.stashed_tap_count > 0) {
                    df.flushStashedTargetContextGpu() catch {
                        if (!is_guest) self.dflash2_synced = false;
                    };
                }
                if (pending_df_ingest_n > 0) {
                    if (sess.tappedHiddenRange(pending_df_ingest_n)) |tap_range| {
                        df.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false) catch {
                            if (!is_guest) self.dflash2_synced = false;
                        };
                    } else {
                        if (!is_guest) self.dflash2_synced = false;
                    }
                }
            }
            pending_df_ingest_n = 0;
        };

        while (have_next and emitted < req.max_new_tokens) {
            if (req.cancel_requested.load(.acquire) or req.server_stopping.load(.acquire)) {
                stop_reason = .cancelled;
                break;
            }
            if (sess.pos + 1 >= sess.scfg.max_seq) {
                stop_reason = .max_tokens;
                break;
            }

            // Seamless Mid-Flight Handover: if a 2nd concurrent request just arrived in the server
            // queue, flush DFlash-2 taps + copy live state into Batch Slot 0 (~0.1 ms GPU blit) so
            // both streams immediately run together in true continuous batching (`B = 2..8`)!
            if (!has_images) {
                if (waiting_peers) |wp| {
                    if (wp.load(.acquire) > 0) {
                        if (handover_out) |ho| {
                            if (keep_dflash2_synced) {
                                if (df_opt.?.stashed_tap_count > 0) {
                                    try df_opt.?.flushStashedTargetContextGpu();
                                }
                                if (pending_df_ingest_n > 0) {
                                    const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                                    try df_opt.?.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                                    pending_df_ingest_n = 0;
                                }
                            }
                            try self.session.copyFromSessionToBatchSlot(0, sess);
                            ho.* = .{
                                .slot_idx = 0,
                                .req = req,
                                .sampler = sampler,
                                .penalty_state = penalty_state,
                                .cached_tokens = cached_tokens,
                                .emitted = emitted,
                                .next_tok = next_tok,
                                .think_forced_close = think_forced_close,
                                .in_think = in_think,
                                .think_tokens_emitted = think_tokens_emitted,
                                .used_guest_scope = is_guest,
                            };
                            penalty_state = .{};
                            did_handover.* = true;
                            return .{
                                .stop_reason = .max_tokens,
                                .cached_prompt_tokens = cached_tokens,
                                .tokens_emitted = emitted,
                                .used_guest_scope = is_guest,
                                .think_budget_forced_close = think_forced_close,
                            };
                        }
                    }
                }
            }

            // Think budget close injection
            if (req.think_budget) |tb| {
                if (in_think and think_tokens_emitted >= tb.max_thinking_tokens and tb.close_tokens.len > 0) {
                    in_think = false;
                    think_forced_close = true;
                    if (keep_dflash2_synced) {
                        if (df_opt.?.stashed_tap_count > 0) try df_opt.?.flushStashedTargetContextGpu();
                        if (pending_df_ingest_n > 0) {
                            const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            try df_opt.?.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                            pending_df_ingest_n = 0;
                        }
                    }
                    _ = try sess.decodeStep(next_tok);
                    logits_src = .unavailable;
                    if (keep_dflash2_synced) {
                        const tap_range = sess.tappedHiddenRange(1) orelse return error.InvalidConfig;
                        try df_opt.?.ingestTargetContextGpu(tap_range, 1, false);
                    }
                    if (!is_guest and !has_images) {
                        try self.active_tokens.append(self.allocator, next_tok);
                        std.debug.assert(sess.pos == self.active_tokens.items.len);
                    }
                    for (tb.close_tokens) |ct| {
                        if (emitted >= req.max_new_tokens or sess.pos + 1 >= sess.scfg.max_seq) break;
                        try req.emitter.push(ct, null);
                        try generated.append(self.allocator, ct);
                        df_vocab_ctrl.observeToken(ct);
                        emitted += 1;
                        self.total_tokens_emitted += 1;
                        next_tok = ct;
                        const lg = try sess.decodeStep(ct);
                        if (keep_dflash2_synced) {
                            const tap_range = sess.tappedHiddenRange(1) orelse return error.InvalidConfig;
                            try df_opt.?.ingestTargetContextGpu(tap_range, 1, false);
                        }
                        if (!is_guest and !has_images) {
                            try self.active_tokens.append(self.allocator, ct);
                            std.debug.assert(sess.pos == self.active_tokens.items.len);
                        }
                        @memcpy(self.logits_scratch, lg);
                        logits_src = .scratch;
                    }
                    const post = try sampleFrom(self.allocator, &sampler, self.logits_scratch, &penalty_state, proc_opt, req.return_logprobs, req.top_logprobs);
                    if (self.isStopToken(post.tok, req)) {
                        stop_reason = .eos;
                        break;
                    }
                    try req.emitter.push(post.tok, post.lp);
                    try generated.append(self.allocator, post.tok);
                    df_vocab_ctrl.observeToken(post.tok);
                    if (has_penalties) try penalty_state.recordGeneratedToken(self.allocator, post.tok);
                    emitted += 1;
                    self.total_tokens_emitted += 1;
                    next_tok = post.tok;
                    continue;
                }
            }

            // Speculative decoding path: SAM (Suffix Automaton, up to K=15) -> optional MTP-N -> DFlash-2-Agent cascade
            const avail_ctx = sess.scfg.max_seq - sess.pos - 1;
            const avail_out = req.max_new_tokens - emitted;
            const max_k = @min(@min(avail_ctx, avail_out), sess.scfg.max_verify_tokens - 1);

            var mtp_step_ingested = false;
            if (use_spec and max_k >= 1) {
                var draft_buf: [16]u32 = undefined;
                var df_sparse_dists: [qwen38.dflash2.MAX_DFLASH2_BLOCK]speculative.SparseDraftDist = undefined;
                var step_df_res: qwen38.dflash2.DFlash2DraftResult = .{};
                var draft_len: usize = 0;
                var df_eff_dl: usize = 0;
                var used_suffix = false;
                var used_dflash2 = false;
                var used_mtp = false;

                // 1. Try fast zero-cost SAM suffix match first (up to `max_verify_tokens - 1`, 15 once merged!)
                if (can_use_suffix) {
                    const max_suf_k: usize = @min(max_k, sess.scfg.max_verify_tokens - 1);
                    const prop = suf_drafter_opt.?.propose(max_suf_k);
                    if (prop.shouldUse() and prop.len >= 2 and spec_ctrl.allowSuffixProposal(prop.len)) {
                        const sl = prop.slice();
                        @memcpy(draft_buf[0..sl.len], sl);
                        draft_len = sl.len;
                        used_suffix = true;
                        // Async GPU tap stash (~2 us blit, zero CPU wait!) instead of sync DFlash-2 KV ingest!
                        if (keep_dflash2_synced and pending_df_ingest_n > 0) {
                            const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            try df_opt.?.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                            pending_df_ingest_n = 0;
                        }
                    }
                }

                // 2. Optional Tier-2a Native Qwen4 MTP-N on greedy novel streaks (or MTP-only checkpoints)
                if (has_mtp_decl) {
                    const want_mtp = draft_len == 0 and has_mtp and mtp_synced and
                        req.sampling.mode == .greedy and !has_penalties and
                        (!can_use_dflash2 or df_k_ctrl.shouldUseMtp(true));
                    if (want_mtp) {
                        const mtp_cap: usize = @min(max_k, @as(usize, 4));
                        var mtp_probs: [4]f32 = undefined;
                        const n_mtp = try sess.mtpDraftMultiStepGreedy(
                            pending_mtp_accepted[0..pending_mtp_accepted_len],
                            next_tok,
                            mtp_cap,
                            0.25,
                            0.15,
                            draft_buf[0..mtp_cap],
                            mtp_probs[0..mtp_cap],
                        );
                        pending_mtp_accepted_len = 0;
                        mtp_step_ingested = true;
                        if (n_mtp > 0) {
                            draft_len = n_mtp;
                            used_mtp = true;
                            if (keep_dflash2_synced and pending_df_ingest_n > 0) {
                                const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                                try df_opt.?.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                                pending_df_ingest_n = 0;
                            }
                        }
                    }
                }

                // 3. Tier-2b DFlash-2-Agent (fused post-verify tap ingest + dynamic `eff_dl` lm_head + ex-ante K* truncation!)
                if (draft_len == 0 and can_use_dflash2) {
                    const df = df_opt.?;
                    if (df_k_ctrl.shouldSkipDraft()) {
                        // Sustained hard-novel streak: async stash pending tap (40 KB GPU blit) and run pure M=1 (~5.85 ms)!
                        if (pending_df_ingest_n > 0) {
                            const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                            try df.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                            pending_df_ingest_n = 0;
                        }
                    } else {
                        const greedy = req.sampling.mode == .greedy;
                        const k_cap = @min(max_k, @min(df.draftLen(), @max(@as(usize, 1), self.config.draft_k)));
                        const eff_dl = df_k_ctrl.draftLimit(k_cap);
                        df_eff_dl = eff_dl;
                        df.setDraftVocabWindow(df_vocab_ctrl.currentWindow());
                        if (pending_df_ingest_n > 0 or df.stashed_tap_count > 0) {
                            const tap_range = if (pending_df_ingest_n > 0)
                                (sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig)
                            else
                                metal.BufferSlice.whole(&df.ctx_taps_buf);
                            const df_ctx_before = df.ctx_len;
                            errdefer if (df.ctx_len != df_ctx_before) {
                                pending_df_ingest_n = 0;
                            };
                            step_df_res = try df.ingestAndDraftStepWithLimit(
                                tap_range,
                                pending_df_ingest_n,
                                next_tok,
                                target_shared.?,
                                if (greedy) null else req.sampling,
                                if (greedy) null else &sampler.rng,
                                eff_dl,
                            );
                            pending_df_ingest_n = 0;
                        } else {
                            step_df_res = try df.draftStepWithLimit(
                                next_tok,
                                target_shared.?,
                                if (greedy) null else req.sampling,
                                if (greedy) null else &sampler.rng,
                                eff_dl,
                            );
                        }
                        const avail_df = @min(step_df_res.len, eff_dl);
                        draft_len = df_k_ctrl.resolveVerifyKForContext(step_df_res.slot_probs[0..avail_df], avail_df, sess.pos);
                        if (draft_len > 0) {
                            @memcpy(draft_buf[0..draft_len], step_df_res.slice()[0..draft_len]);
                            used_dflash2 = true;
                            if (!greedy and step_df_res.top_k > 0) {
                                for (0..draft_len) |j| {
                                    df_sparse_dists[j] = .{
                                        .ids = step_df_res.topk_ids[j][0..step_df_res.top_k],
                                        .probs = step_df_res.topk_probs[j][0..step_df_res.top_k],
                                    };
                                }
                            }
                        } else {
                            df_k_ctrl.recordEarlyExit(k_cap);
                        }
                    }
                }

                if (draft_len > 0) {
                    // Keep MTP KV aligned across Suffix / DFlash-2 steps (`mtp_pos == pos` before verify).
                    if (has_mtp_decl) {
                        if (has_mtp and mtp_synced and !mtp_step_ingested) {
                            var mtp_batch: [17]u32 = undefined;
                            if (pending_mtp_accepted_len > 0) {
                                @memcpy(mtp_batch[0..pending_mtp_accepted_len], pending_mtp_accepted[0..pending_mtp_accepted_len]);
                            }
                            mtp_batch[pending_mtp_accepted_len] = next_tok;
                            try sess.mtpIngestBatch(0, mtp_batch[0 .. pending_mtp_accepted_len + 1], true);
                            pending_mtp_accepted_len = 0;
                            mtp_step_ingested = true;
                        }
                    }

                    var verify_in: [17]u32 = undefined;
                    verify_in[0] = next_tok;
                    @memcpy(verify_in[1 .. 1 + draft_len], draft_buf[0..draft_len]);
                    const m = 1 + draft_len;

                    try sess.snapshotState();

                    // Exact lossless verification (GPU argmax / GPU Split-V Top-K + full-vocab `sum_exp`
                    // with incremental O(K) penalty packing, eliminating CPU logit scans!)
                    const sparse_dists_opt: ?[]const speculative.SparseDraftDist = if (used_dflash2 and req.sampling.mode == .stochastic and step_df_res.top_k > 0)
                        df_sparse_dists[0..draft_len]
                    else
                        null;

                    const can_gpu_greedy = (req.sampling.mode == .greedy and !has_penalties);
                    const has_sum_exp_verify = comptime @hasDecl(qwen4.Qwen4MetalSession, "verifyDraftTokensTopKWithSumExp");
                    const explicit_top_k: usize = if (req.sampling.mode == .stochastic)
                        (req.sampling.top_k orelse 0)
                    else
                        0;
                    const want_sum_exp_topk = has_sum_exp_verify and
                        req.sampling.mode == .stochastic and
                        req.sampling.top_k == null and
                        (req.sampling.top_p < 1.0 or req.sampling.min_p > 0.0);
                    const gpu_topk_k: usize = if (explicit_top_k >= 2 and explicit_top_k <= qwen4.metal_kernels.TOPK_SPLITV_MAX_K)
                        explicit_top_k
                    else if (want_sum_exp_topk)
                        qwen4.metal_kernels.TOPK_SPLITV_MAX_K
                    else
                        0;
                    const pen_fits_base = !has_penalties or pen_cache.entries.items.len <= qwen4.session.MAX_GPU_PENALTY_BASE;
                    var can_gpu_topk = (gpu_topk_k >= 2 and pen_fits_base);
                    var used_gpu_penalties_inplace = false;

                    const ver_out: speculative.VerifyOutcome = if (can_gpu_greedy) blk: {
                        const argmax_toks = try sess.verifyDraftTokensGreedy(verify_in[0..m]);
                        var out_v = speculative.VerifyOutcome{
                            .accepted_count = draft_len,
                            .next_token = argmax_toks[draft_len],
                            .all_accepted = true,
                        };
                        for (0..draft_len) |di| {
                            if (draft_buf[di] != argmax_toks[di]) {
                                out_v = .{
                                    .accepted_count = di,
                                    .next_token = argmax_toks[di],
                                    .all_accepted = false,
                                };
                                break;
                            }
                        }
                        break :blk out_v;
                    } else blk: {
                        var draft_pen_buf: [qwen4.session.MAX_GPU_PENALTY_DRAFT]qwen4.metal_kernels.DraftPenEntry = undefined;
                        var draft_pen_len: usize = 0;
                        var mask_save = IncrementalVerifyPenaltyCache.MaskSave{};
                        var pen_spec_opt: ?qwen4.session.VerifyPenaltySpec = null;

                        if (can_gpu_topk and has_penalties) {
                            if (pen_cache.prepareDraftEntries(draft_buf[0..draft_len], m, &draft_pen_buf, &draft_pen_len, &mask_save)) {
                                pen_spec_opt = .{
                                    .base_entries = pen_cache.entries.items,
                                    .draft_entries = draft_pen_buf[0..draft_pen_len],
                                    .rep_penalty = req.sampling.repetition_penalty,
                                    .pres_penalty = req.sampling.presence_penalty,
                                    .freq_penalty = req.sampling.frequency_penalty,
                                };
                            } else {
                                can_gpu_topk = false;
                            }
                        }
                        defer pen_cache.restoreMasked(&mask_save);

                        if (can_gpu_topk) {
                            used_gpu_penalties_inplace = (pen_spec_opt != null);
                            const out_v: speculative.VerifyOutcome = if (want_sum_exp_topk) sblk: {
                                if (comptime !has_sum_exp_verify) unreachable;
                                const tk_res = try sess.verifyDraftTokensTopKWithSumExp(
                                    verify_in[0..m],
                                    gpu_topk_k,
                                    req.sampling.temperature,
                                    pen_spec_opt,
                                );
                                break :sblk try speculative.verifySparseStochasticFromTopKWithSumExp(
                                    self.allocator,
                                    draft_buf[0..draft_len],
                                    sparse_dists_opt,
                                    tk_res.ids,
                                    tk_res.vals,
                                    tk_res.flags,
                                    tk_res.sum_exp,
                                    tk_res.top_k,
                                    tk_res.logits,
                                    vocab_size,
                                    req.sampling,
                                    &sampler.rng,
                                );
                            } else tblk: {
                                const tk_res = try sess.verifyDraftTokensTopK(verify_in[0..m], gpu_topk_k, pen_spec_opt);
                                break :tblk try speculative.verifySparseStochasticFromTopK(
                                    self.allocator,
                                    draft_buf[0..draft_len],
                                    sparse_dists_opt,
                                    tk_res.ids,
                                    tk_res.vals,
                                    tk_res.flags,
                                    tk_res.top_k,
                                    tk_res.logits,
                                    vocab_size,
                                    req.sampling,
                                    &sampler.rng,
                                );
                            };
                            if (has_penalties) {
                                for (0..out_v.accepted_count) |ai| {
                                    try penalty_state.recordGeneratedToken(self.allocator, draft_buf[ai]);
                                    try pen_cache.recordGenerated(self.allocator, draft_buf[ai]);
                                }
                            }
                            break :blk out_v;
                        }

                        const ver_lg = try sess.verifyDraftTokens(verify_in[0..m]);
                        if (has_penalties) {
                            const out_v = if (req.sampling.mode == .greedy)
                                try verifyGreedyWithPenalties(
                                    self.allocator,
                                    draft_buf[0..draft_len],
                                    ver_lg,
                                    vocab_size,
                                    req.sampling,
                                    &penalty_state,
                                    pen_row,
                                )
                            else
                                try verifySparseStochasticWithPenalties(
                                    self.allocator,
                                    draft_buf[0..draft_len],
                                    sparse_dists_opt,
                                    ver_lg,
                                    vocab_size,
                                    req.sampling,
                                    &penalty_state,
                                    pen_row,
                                    &sampler.rng,
                                );
                            for (0..out_v.accepted_count) |ai| {
                                try pen_cache.recordGenerated(self.allocator, draft_buf[ai]);
                            }
                            break :blk out_v;
                        } else if (req.sampling.mode == .greedy) {
                            break :blk try speculative.verifyGreedy(draft_buf[0..draft_len], ver_lg, vocab_size);
                        } else {
                            break :blk try speculative.verifySparseStochastic(
                                self.allocator,
                                draft_buf[0..draft_len],
                                sparse_dists_opt,
                                ver_lg,
                                vocab_size,
                                req.sampling,
                                &sampler.rng,
                            );
                        }
                    };
                    const accepted = ver_out.accepted_count;
                    const final_tok = ver_out.next_token;
                    var stop_idx: ?usize = null;
                    var emitted_drafts: usize = 0;
                    var burst_toks: [17]u32 = undefined;
                    var burst_len: usize = 0;

                    for (0..accepted) |di| {
                        const tok = draft_buf[di];
                        if (self.isStopToken(tok, req)) {
                            stop_idx = di;
                            break;
                        }
                        burst_toks[burst_len] = tok;
                        burst_len += 1;
                        try generated.append(self.allocator, tok);
                        df_vocab_ctrl.observeToken(tok);
                        if (can_use_suffix) try suf_drafter_opt.?.appendToken(tok);
                        emitted_drafts += 1;
                        if (emitted + burst_len >= req.max_new_tokens) break;
                    }

                    self.total_spec_proposed += draft_len;
                    self.total_spec_accepted += accepted;
                    // Only feed Suffix outcomes into `spec_ctrl` so DFlash-2 novel misses never block Suffix hits!
                    if (used_suffix) {
                        spec_ctrl.recordStep(draft_len, accepted, true);
                        suf_drafter_opt.?.recordOutcome(draft_len, accepted);
                    }
                    if (used_dflash2) {
                        const k_cap = @min(max_k, @min(df_opt.?.draftLen(), @max(@as(usize, 1), self.config.draft_k)));
                        df_k_ctrl.recordVerifiedStep(df_eff_dl, draft_len, accepted, k_cap);
                    }
                    if (used_mtp) {
                        df_k_ctrl.recordMtpStep(accepted);
                    }

                    // Restore trunk to exact committed count:
                    // - If `draft_buf[stop_idx]` hit a stop token (`<|im_end|>`), commit ONLY up through
                    //   that stop token (`1 + stop_idx + 1`), never any post-stop draft tokens!
                    // - Otherwise commit `1 + emitted_drafts` (`next_tok` + emitted accepted drafts).
                    const consumed = if (stop_idx) |si| (1 + si + 1) else (1 + emitted_drafts);
                    try sess.restoreStateTo(consumed);
                    if (used_gpu_penalties_inplace or consumed == 0) {
                        logits_src = .unavailable;
                    } else {
                        logits_src = .verify_row;
                        logits_verify_row = consumed - 1;
                    }
                    if (!is_guest and !has_images) {
                        try self.active_tokens.appendSlice(self.allocator, verify_in[0..consumed]);
                        std.debug.assert(sess.pos == self.active_tokens.items.len);
                    }
                    if (keep_dflash2_synced) {
                        pending_df_ingest_n = consumed;
                    }
                    if (has_mtp_decl) {
                        if (has_mtp and mtp_synced) {
                            const acc_keep = if (consumed > 0) consumed - 1 else 0;
                            if (acc_keep > 0) {
                                @memcpy(pending_mtp_accepted[0..acc_keep], verify_in[1..consumed]);
                            }
                            pending_mtp_accepted_len = acc_keep;
                        }
                    }

                    const will_emit_bonus = (stop_idx == null) and
                        (emitted + burst_len < req.max_new_tokens) and
                        !self.isStopToken(final_tok, req);
                    if (will_emit_bonus) {
                        burst_toks[burst_len] = final_tok;
                        burst_len += 1;
                        try generated.append(self.allocator, final_tok);
                        df_vocab_ctrl.observeToken(final_tok);
                        if (has_penalties) {
                            try penalty_state.recordGeneratedToken(self.allocator, final_tok);
                            try pen_cache.recordGenerated(self.allocator, final_tok);
                        }
                        if (can_use_suffix) try suf_drafter_opt.?.appendToken(final_tok);
                        next_tok = final_tok;
                    }

                    if (burst_len > 0) {
                        try req.emitter.pushBatch(burst_toks[0..burst_len], null);
                        emitted += burst_len;
                        self.total_tokens_emitted += burst_len;
                    }

                    if (stop_idx != null) {
                        stop_reason = .eos;
                        break;
                    }
                    if (emitted >= req.max_new_tokens) break;
                    if (!will_emit_bonus) {
                        stop_reason = .eos;
                        break;
                    }
                    continue;
                }
            }

            // Async tap stash before non-speculative M=1 fallback (no sync ingest on skipped/early-exit steps!)
            if (keep_dflash2_synced and pending_df_ingest_n > 0) {
                const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                try df_opt.?.stashTargetContextGpu(tap_range, pending_df_ingest_n);
                pending_df_ingest_n = 0;
            }
            if (has_mtp_decl) {
                if (has_mtp and mtp_synced and !mtp_step_ingested) {
                    var mtp_batch: [17]u32 = undefined;
                    if (pending_mtp_accepted_len > 0) {
                        @memcpy(mtp_batch[0..pending_mtp_accepted_len], pending_mtp_accepted[0..pending_mtp_accepted_len]);
                    }
                    mtp_batch[pending_mtp_accepted_len] = next_tok;
                    try sess.mtpIngestBatch(0, mtp_batch[0 .. pending_mtp_accepted_len + 1], true);
                    pending_mtp_accepted_len = 0;
                    mtp_step_ingested = true;
                }
            }

            // Standard M=1 decode step (GPU argmax fast path when greedy, GPU Split-V Top-K/Top-P
            // when stochastic without logprobs/mask; defer 1-token DFlash-2 tap ingest to next step).
            const can_fast_m1_greedy = (req.sampling.mode == .greedy and !has_penalties and !req.return_logprobs and req.mask == null);
            const has_m1_topk_decl = comptime @hasDecl(qwen4.Qwen4MetalSession, "decodeStepTopKWithSumExp");
            const m1_topk_valid: bool = if (req.sampling.top_k) |tk|
                (tk >= 2 and tk <= qwen4.metal_kernels.TOPK_SPLITV_MAX_K)
            else
                (req.sampling.top_p < 1.0 or req.sampling.min_p > 0.0);
            const can_fast_m1_topk = has_m1_topk_decl and
                req.sampling.mode == .stochastic and
                !req.return_logprobs and
                req.mask == null and
                m1_topk_valid and
                (!has_penalties or (use_spec and pen_cache.entries.items.len <= qwen4.session.MAX_GPU_PENALTY_BASE));

            const step: struct { tok: u32, lp: ?generation.TokenLogprob } = if (can_fast_m1_greedy) blk: {
                const tok = try sess.decodeStepGreedy(next_tok);
                logits_src = .sess_logits_buf;
                if (keep_dflash2_synced) {
                    pending_df_ingest_n = 1;
                }
                if (!is_guest and !has_images) {
                    try self.active_tokens.append(self.allocator, next_tok);
                    std.debug.assert(sess.pos == self.active_tokens.items.len);
                }
                break :blk .{ .tok = tok, .lp = null };
            } else if (can_fast_m1_topk) blk: {
                if (comptime !has_m1_topk_decl) unreachable;
                const req_k: usize = if (req.sampling.top_k) |tk|
                    @min(tk, qwen4.metal_kernels.TOPK_SPLITV_MAX_K)
                else
                    qwen4.metal_kernels.TOPK_SPLITV_MAX_K;
                const pen_spec_opt: ?qwen4.session.VerifyPenaltySpec = if (has_penalties) .{
                    .base_entries = pen_cache.entries.items,
                    .draft_entries = &.{},
                    .rep_penalty = req.sampling.repetition_penalty,
                    .pres_penalty = req.sampling.presence_penalty,
                    .freq_penalty = req.sampling.frequency_penalty,
                } else null;
                const tk_res = try sess.decodeStepTopKWithSumExp(next_tok, @max(@as(usize, 2), req_k), req.sampling.temperature, pen_spec_opt);
                if (pen_spec_opt != null) {
                    logits_src = .unavailable;
                } else {
                    logits_src = .verify_row;
                    logits_verify_row = 0;
                }
                if (keep_dflash2_synced) {
                    pending_df_ingest_n = 1;
                }
                if (!is_guest and !has_images) {
                    try self.active_tokens.append(self.allocator, next_tok);
                    std.debug.assert(sess.pos == self.active_tokens.items.len);
                }
                const ok = try speculative.tryBuildSparseSupportFromTopKWithSumExp(
                    self.allocator,
                    tk_res.ids[0..tk_res.top_k],
                    tk_res.vals[0..tk_res.top_k],
                    tk_res.flags[0],
                    tk_res.sum_exp[0],
                    req.sampling,
                    &m1_sparse_scratch,
                );
                const tok: u32 = if (ok)
                    speculative.sampleFromSparse(m1_sparse_scratch.items, sampler.rng.nextUnitF64())
                else sblk: {
                    try speculative.extractFilteredSupport(self.allocator, tk_res.logits[0..vocab_size], req.sampling, &m1_sparse_scratch);
                    break :sblk speculative.sampleFromSparse(m1_sparse_scratch.items, sampler.rng.nextUnitF64());
                };
                break :blk .{ .tok = tok, .lp = null };
            } else blk: {
                const lg = try sess.decodeStep(next_tok);
                if (keep_dflash2_synced) {
                    pending_df_ingest_n = 1;
                }
                if (!is_guest and !has_images) {
                    try self.active_tokens.append(self.allocator, next_tok);
                    std.debug.assert(sess.pos == self.active_tokens.items.len);
                }
                @memcpy(self.logits_scratch, lg);
                logits_src = .scratch;
                const s = try sampleFrom(self.allocator, &sampler, self.logits_scratch, &penalty_state, proc_opt, req.return_logprobs, req.top_logprobs);
                break :blk .{ .tok = s.tok, .lp = s.lp };
            };
            if (self.isStopToken(step.tok, req)) {
                stop_reason = .eos;
                break;
            }
            try req.emitter.push(step.tok, step.lp);
            try generated.append(self.allocator, step.tok);
            df_vocab_ctrl.observeToken(step.tok);
            if (has_penalties) {
                try penalty_state.recordGeneratedToken(self.allocator, step.tok);
                if (use_spec) try pen_cache.recordGenerated(self.allocator, step.tok);
            }
            if (req.mask) |m| m.advanceToken(step.tok);
            if (can_use_suffix) try suf_drafter_opt.?.appendToken(step.tok);
            emitted += 1;
            self.total_tokens_emitted += 1;
            next_tok = step.tok;

            if (req.think_budget) |tb| {
                if (tb.think_open_token_id) |oid| {
                    if (step.tok == oid) in_think = true;
                }
                if (tb.think_close_token_id) |cid| {
                    if (step.tok == cid) in_think = false;
                }
                if (in_think) think_tokens_emitted += 1;
            }
        }

        if (has_mtp_decl) {
            if (has_mtp and mtp_synced and pending_mtp_accepted_len > 0) {
                try sess.mtpIngestBatch(0, pending_mtp_accepted[0..pending_mtp_accepted_len], false);
                pending_mtp_accepted_len = 0;
            }
        }
        // Explicitly flush any stashed + deferred DFlash-2 taps BEFORE saving the decode-end checkpoint
        // (keeping the `defer` above as an error-only fallback!).
        if (keep_dflash2_synced) {
            if (df_opt.?.stashed_tap_count > 0) {
                try df_opt.?.flushStashedTargetContextGpu();
            }
            if (pending_df_ingest_n > 0) {
                const tap_range = sess.tappedHiddenRange(pending_df_ingest_n) orelse return error.InvalidConfig;
                try df_opt.?.ingestTargetContextGpu(tap_range, pending_df_ingest_n, false);
                pending_df_ingest_n = 0;
            }
        }
        if (!is_guest and !has_images and stop_reason != .cancelled and self.active_tokens.items.len > cached_tokens + uncached.len) {
            std.debug.assert(sess.pos == self.active_tokens.items.len);
            // Save decode-end checkpoint without evicting the current turn's prefill-end or tail fallback slots!
            _ = try self.saveActiveCheckpoint(prefill_slot_idx, tail_slot_idx, null);
        }
        if (!is_guest and !has_images and stop_reason != .cancelled) {
            const disk_logits: ?[]const f32 = switch (logits_src) {
                .scratch => self.logits_scratch,
                .sess_logits_buf => (sess.logits_buf.asSliceConst(f32) catch null),
                .verify_row => if (sess.verify_logits_buf) |*vb| blk: {
                    const sl = vb.asSliceConst(f32) catch break :blk null;
                    const off = logits_verify_row * vocab_size;
                    if (off + vocab_size <= sl.len) break :blk sl[off .. off + vocab_size];
                    break :blk null;
                } else null,
                .unavailable => null,
            };
            self.maybeSaveDiskCache(sess, disk_logits);
        }

        return .{
            .stop_reason = stop_reason,
            .cached_prompt_tokens = cached_tokens,
            .tokens_emitted = emitted,
            .used_guest_scope = is_guest,
            .think_budget_forced_close = think_forced_close,
        };
    }
};

fn hasActivePenaltyEntries(
    penalty_state: *const generation.TokenPenaltyState,
    cfg: generation.SamplingConfig,
) bool {
    if (cfg.repetition_penalty != 1.0 and
        (penalty_state.prompt_seen.count() > 0 or penalty_state.generated_counts.count() > 0))
    {
        return true;
    }
    if ((cfg.presence_penalty != 0.0 or cfg.frequency_penalty != 0.0) and
        penalty_state.generated_counts.count() > 0)
    {
        return true;
    }
    return false;
}

fn verifyGreedyWithPenalties(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: generation.SamplingConfig,
    penalty_state: *generation.TokenPenaltyState,
    pen_row: []f32,
) speculative.SpeculativeError!speculative.VerifyOutcome {
    const k = draft_tokens.len;
    if (vocab_size == 0) return error.EmptyLogits;
    if (target_logits.len != (k + 1) * vocab_size or pen_row.len != vocab_size) {
        return error.LogitsShapeMismatch;
    }

    for (0..k) |i| {
        const row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
        const eff_row: []const f32 = if (hasActivePenaltyEntries(penalty_state, sampling_cfg)) blk: {
            @memcpy(pen_row, row);
            penalty_state.applyInPlace(sampling_cfg, pen_row);
            break :blk pen_row;
        } else row;
        const target_tok = try generation.sampleGreedy(eff_row);
        if (draft_tokens[i] != target_tok) {
            return .{
                .accepted_count = i,
                .next_token = target_tok,
                .all_accepted = false,
            };
        }
        try penalty_state.recordGeneratedToken(allocator, draft_tokens[i]);
    }

    const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
    const eff_bonus: []const f32 = if (hasActivePenaltyEntries(penalty_state, sampling_cfg)) blk: {
        @memcpy(pen_row, bonus_row);
        penalty_state.applyInPlace(sampling_cfg, pen_row);
        break :blk pen_row;
    } else bonus_row;
    const bonus_tok = try generation.sampleGreedy(eff_bonus);
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

fn verifySparseStochasticWithPenalties(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    sparse_dists: ?[]const speculative.SparseDraftDist,
    target_logits: []const f32,
    vocab_size: usize,
    sampling_cfg: generation.SamplingConfig,
    penalty_state: *generation.TokenPenaltyState,
    pen_row: []f32,
    rng: *generation.SplitMix64,
) speculative.SpeculativeError!speculative.VerifyOutcome {
    const k = draft_tokens.len;
    if (vocab_size == 0) return error.EmptyLogits;
    if (target_logits.len != (k + 1) * vocab_size or pen_row.len != vocab_size) {
        return error.LogitsShapeMismatch;
    }
    if (sparse_dists) |sd| {
        if (sd.len != k) return error.LogitsShapeMismatch;
    }
    try sampling_cfg.validate();

    const needs_filter = sampling_cfg.top_k != null or sampling_cfg.top_p < 1.0 or sampling_cfg.min_p > 0.0;

    if (needs_filter) {
        var active: std.ArrayList(speculative.SparseProb) = .empty;
        defer active.deinit(allocator);
        try active.ensureTotalCapacity(allocator, 256);

        for (0..k) |i| {
            const x = draft_tokens[i];
            if (x >= vocab_size) return error.TokenOutOfRange;
            if (sparse_dists) |sd| {
                if (sd[i].ids.len != sd[i].probs.len) return error.LogitsShapeMismatch;
            }

            const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
            const eff_row: []const f32 = if (hasActivePenaltyEntries(penalty_state, sampling_cfg)) blk: {
                @memcpy(pen_row, t_row);
                penalty_state.applyInPlace(sampling_cfg, pen_row);
                break :blk pen_row;
            } else t_row;

            try speculative.extractFilteredSupport(allocator, eff_row, sampling_cfg, &active);

            const pd = speculative.draftProbAt(sparse_dists, i, x, x);
            const pt = speculative.lookupSparseProb(active.items, x);
            const accept_p: f64 = if (pd <= 0.0)
                (if (pt > 0.0) 1.0 else 0.0)
            else
                @min(1.0, pt / pd);

            if (rng.nextUnitF64() < accept_p) {
                try penalty_state.recordGeneratedToken(allocator, x);
                continue;
            }

            const next_tok = speculative.sampleSparseResidual(active.items, sparse_dists, i, x, rng.nextUnitF64());
            return .{
                .accepted_count = i,
                .next_token = next_tok,
                .all_accepted = false,
            };
        }

        const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
        const eff_bonus: []const f32 = if (hasActivePenaltyEntries(penalty_state, sampling_cfg)) blk: {
            @memcpy(pen_row, bonus_row);
            penalty_state.applyInPlace(sampling_cfg, pen_row);
            break :blk pen_row;
        } else bonus_row;
        try speculative.extractFilteredSupport(allocator, eff_bonus, sampling_cfg, &active);
        const bonus_tok = speculative.sampleFromSparse(active.items, rng.nextUnitF64());
        return .{
            .accepted_count = k,
            .next_token = bonus_tok,
            .all_accepted = true,
        };
    }

    const inv_temp: f64 = 1.0 / @as(f64, @floatCast(sampling_cfg.temperature));
    for (0..k) |i| {
        const x = draft_tokens[i];
        if (x >= vocab_size) return error.TokenOutOfRange;
        if (sparse_dists) |sd| {
            if (sd[i].ids.len != sd[i].probs.len) return error.LogitsShapeMismatch;
        }

        const t_row = target_logits[i * vocab_size .. (i + 1) * vocab_size];
        const eff_row: []const f32 = if (hasActivePenaltyEntries(penalty_state, sampling_cfg)) blk: {
            @memcpy(pen_row, t_row);
            penalty_state.applyInPlace(sampling_cfg, pen_row);
            break :blk pen_row;
        } else t_row;

        var max_logit: f32 = -std.math.inf(f32);
        for (eff_row) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteLogits;
            if (v > max_logit) max_logit = v;
        }
        const max_f64: f64 = @floatCast(max_logit);
        var sum_exp: f64 = 0.0;
        for (eff_row) |v| {
            sum_exp += @exp((@as(f64, @floatCast(v)) - max_f64) * inv_temp);
        }
        if (sum_exp <= 0.0 or !std.math.isFinite(sum_exp)) return error.NonFiniteLogits;

        const pt = @exp((@as(f64, @floatCast(eff_row[x])) - max_f64) * inv_temp) / sum_exp;
        const pd = speculative.draftProbAt(sparse_dists, i, x, x);
        const accept_p: f64 = if (pd <= 0.0)
            (if (pt > 0.0) 1.0 else 0.0)
        else
            @min(1.0, pt / pd);

        if (rng.nextUnitF64() < accept_p) {
            try penalty_state.recordGeneratedToken(allocator, x);
            continue;
        }

        const next_tok = try speculative.sampleDenseResidual(
            allocator,
            eff_row,
            max_f64,
            inv_temp,
            sum_exp,
            sparse_dists,
            i,
            x,
            rng.nextUnitF64(),
        );
        return .{
            .accepted_count = i,
            .next_token = next_tok,
            .all_accepted = false,
        };
    }

    const bonus_row = target_logits[k * vocab_size .. (k + 1) * vocab_size];
    const eff_bonus: []const f32 = if (hasActivePenaltyEntries(penalty_state, sampling_cfg)) blk: {
        @memcpy(pen_row, bonus_row);
        penalty_state.applyInPlace(sampling_cfg, pen_row);
        break :blk pen_row;
    } else bonus_row;
    const bonus_tok = try speculative.sampleDenseSoftmax(eff_bonus, inv_temp, rng.nextUnitF64());
    return .{
        .accepted_count = k,
        .next_token = bonus_tok,
        .all_accepted = true,
    };
}

/// Incrementally maintained GPU penalty table (`PenEntry` array + O(1) token->index map).
/// Eliminates re-walking the full prompt/generated hashmaps and heap allocation on every verify step;
/// draft tokens (`<= 15`) are temporarily masked in O(K) via `token_id = maxInt(u32)`.
const IncrementalVerifyPenaltyCache = struct {
    entries: std.ArrayList(qwen4.metal_kernels.PenEntry) = .empty,
    tok_to_idx: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    do_rep: bool = false,
    do_pres: bool = false,
    do_freq: bool = false,

    const MaskSave = struct {
        indices: [16]u32 = undefined,
        saved_toks: [16]u32 = undefined,
        len: usize = 0,
    };

    fn init(
        allocator: std.mem.Allocator,
        penalty_state: *const generation.TokenPenaltyState,
        cfg: generation.SamplingConfig,
    ) !IncrementalVerifyPenaltyCache {
        var self = IncrementalVerifyPenaltyCache{
            .do_rep = cfg.repetition_penalty != 1.0,
            .do_pres = cfg.presence_penalty != 0.0,
            .do_freq = cfg.frequency_penalty != 0.0,
        };
        errdefer self.deinit(allocator);
        if (!self.do_rep and !self.do_pres and !self.do_freq) return self;

        const est_cap = (if (self.do_rep) penalty_state.prompt_seen.count() else 0) + penalty_state.generated_counts.count();
        try self.entries.ensureTotalCapacity(allocator, est_cap + 64);
        try self.tok_to_idx.ensureTotalCapacity(allocator, @intCast(@min(est_cap + 64, std.math.maxInt(u32))));

        if (self.do_rep) {
            var pit = penalty_state.prompt_seen.keyIterator();
            while (pit.next()) |tok_ptr| {
                const tok = tok_ptr.*;
                const idx: u32 = @intCast(self.entries.items.len);
                try self.entries.append(allocator, .{ .token_id = tok, .count_and_prompt = 0x8000_0000 });
                try self.tok_to_idx.put(allocator, tok, idx);
            }
        }
        var git = penalty_state.generated_counts.iterator();
        while (git.next()) |entry| {
            const tok = entry.key_ptr.*;
            const cnt = entry.value_ptr.*;
            if (cnt == 0) continue;
            if (self.tok_to_idx.get(tok)) |idx| {
                self.entries.items[idx].count_and_prompt |= @min(cnt, 0x7fff_ffff);
            } else {
                const idx: u32 = @intCast(self.entries.items.len);
                try self.entries.append(allocator, .{ .token_id = tok, .count_and_prompt = @min(cnt, 0x7fff_ffff) });
                try self.tok_to_idx.put(allocator, tok, idx);
            }
        }
        return self;
    }

    fn deinit(self: *IncrementalVerifyPenaltyCache, allocator: std.mem.Allocator) void {
        self.tok_to_idx.deinit(allocator);
        self.entries.deinit(allocator);
    }

    fn recordGenerated(self: *IncrementalVerifyPenaltyCache, allocator: std.mem.Allocator, tok: u32) !void {
        if (!self.do_rep and !self.do_pres and !self.do_freq) return;
        if (self.tok_to_idx.get(tok)) |idx| {
            const cur = self.entries.items[idx].count_and_prompt;
            const flag = cur & 0x8000_0000;
            const cnt = @min((cur & 0x7fff_ffff) +| 1, 0x7fff_ffff);
            self.entries.items[idx].count_and_prompt = flag | cnt;
        } else {
            const idx: u32 = @intCast(self.entries.items.len);
            try self.entries.append(allocator, .{ .token_id = tok, .count_and_prompt = 1 });
            try self.tok_to_idx.put(allocator, tok, idx);
        }
    }

    fn prepareDraftEntries(
        self: *IncrementalVerifyPenaltyCache,
        draft_tokens: []const u32,
        m: usize,
        draft_out: []qwen4.metal_kernels.DraftPenEntry,
        draft_len_out: *usize,
        mask_out: *MaskSave,
    ) bool {
        draft_len_out.* = 0;
        mask_out.len = 0;
        if (!self.do_rep and !self.do_pres and !self.do_freq) return true;

        var uniq_draft: [16]u32 = undefined;
        var n_ud: usize = 0;
        for (draft_tokens) |dt| {
            var exists = false;
            for (uniq_draft[0..n_ud]) |u| {
                if (u == dt) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                uniq_draft[n_ud] = dt;
                n_ud += 1;
            }
        }

        for (uniq_draft[0..n_ud]) |dtok| {
            var cnt: u32 = 0;
            var in_p: u32 = 0;
            if (self.tok_to_idx.get(dtok)) |idx| {
                const cp = self.entries.items[idx].count_and_prompt;
                cnt = cp & 0x7fff_ffff;
                in_p = cp & 0x8000_0000;
                mask_out.indices[mask_out.len] = idx;
                mask_out.saved_toks[mask_out.len] = dtok;
                mask_out.len += 1;
                self.entries.items[idx].token_id = std.math.maxInt(u32);
            }
            for (0..m) |row| {
                if (row > 0 and draft_tokens[row - 1] == dtok) {
                    cnt = @min(cnt +| 1, 0x7fff_ffff);
                }
                if (cnt > 0 or in_p != 0) {
                    if (draft_len_out.* >= draft_out.len) {
                        self.restoreMasked(mask_out);
                        return false;
                    }
                    draft_out[draft_len_out.*] = .{
                        .row = @intCast(row),
                        .token_id = dtok,
                        .count_and_prompt = in_p | cnt,
                    };
                    draft_len_out.* += 1;
                }
            }
        }
        return true;
    }

    fn restoreMasked(self: *IncrementalVerifyPenaltyCache, mask: *const MaskSave) void {
        for (0..mask.len) |i| {
            self.entries.items[mask.indices[i]].token_id = mask.saved_toks[i];
        }
    }
};
