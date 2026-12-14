const std = @import("std");
const testing = std.testing;
const refract = @import("refract");

const metal = refract.metal;
const model = refract.model;
const qwen38 = refract.qwen38;
const qwen4 = refract.qwen4;

fn cosineSimilarity(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const dx: f64 = x;
        const dy: f64 = y;
        dot += dx * dy;
        na += dx * dx;
        nb += dy * dy;
    }
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn maxAbsDiff(a: []const f32, b: []const f32) f64 {
    var worst: f64 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(@as(f64, x) - @as(f64, y));
        if (d > worst) worst = d;
    }
    return worst;
}

fn argmaxF32(xs: []const f32) u32 {
    var best_i: usize = 0;
    var best_v: f32 = xs[0];
    for (xs[1..], 1..) |v, i| {
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return @intCast(best_i);
}

fn expectArgmaxOrCloseMargin(cpu_logits: []const f32, gpu_logits: []const f32, max_margin: f32) !void {
    const ca = argmaxF32(cpu_logits);
    const ga = argmaxF32(gpu_logits);
    if (ca == ga) return;
    // With W8A8 activation quantization vs f64 CPU oracle on synthetic Gaussian weights,
    // two competing random tokens can sit within ~0.05 logit margin while cos > 0.999.
    try testing.expect((cpu_logits[ca] - cpu_logits[ga]) <= max_margin);
    try testing.expect((gpu_logits[ga] - gpu_logits[ca]) <= max_margin);
}

fn makeTinyQwen4Config(allocator: std.mem.Allocator) !qwen4.Qwen4Config {
    // 4 layers: [GDN, GDN (with PLE!), GDN, Full-Attn QSA]
    // All linear/MoE/HC/PLE input dimensions are multiples of 256 (HINT8-B256).
    // Tiny indexer_budget=16 (4 blocks of 4) so even a 24-token prompt exercises BOTH exact dense AND QSA sparse!
    const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 4, 4);
    return .{
        .allocator = allocator,
        .vocab_size = 128,
        .hidden_size = 256,
        .num_hidden_layers = 4,
        .rms_norm_eps = 1e-6,
        .tie_word_embeddings = false,
        .max_position_embeddings = 512,
        .bos_token_id = 126,
        .eos_token_id = 126,
        .stop_token_ids = .{ 127, 126, 0, 0 },
        .stop_token_count = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .rope_theta = 10_000_000.0,
        .partial_rotary_factor = 0.25,
        .mrope_interleaved = true,
        .mrope_section = .{ 4, 2, 2 },
        .indexer_n_heads = 2,
        .indexer_kv_heads = 1,
        .indexer_head_dim = 64,
        .indexer_compress_ratio = 4,
        .indexer_budget = 16,
        .linear_num_key_heads = 2,
        .linear_num_value_heads = 4,
        .linear_key_head_dim = 64,
        .linear_value_head_dim = 64,
        .linear_conv_kernel_dim = 4,
        .output_gate_type = .sigmoid,
        .full_attention_interval = 4,
        .layer_types = lts,
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 256,
        .shared_expert_intermediate_size = 256,
        .hc_count = 4,
        .hc_lowrank = 256,
        .has_ple = true,
        .ple_layer_idx = 1,
        .ple_embed_dim = 256,
        .ple_conv_kernel_size = 4,
        .ngram_size = 3,
        .heads_per_ngram = 2,
        .ngram_vocab_size_base = 64,
        .ple_seed = 1234,
        .has_vision = true,
        .vision_config = .{
            .depth = 2,
            .hidden_size = 64,
            .intermediate_size = 128,
            .num_heads = 4,
            .in_channels = 3,
            .patch_size = 8,
            .spatial_merge_size = 2,
            .temporal_patch_size = 2,
            .out_hidden_size = 256,
            .num_position_embeddings = 16,
        },
        .image_token_id = 120,
        .video_token_id = 123,
        .vision_start_token_id = 121,
        .vision_end_token_id = 122,
    };
}

fn makeTinyDFlash2Config(q4_cfg: *const qwen4.Qwen4Config) qwen38.dflash2.DFlash2Config {
    return .{
        .hidden_size = q4_cfg.hidden_size,
        .intermediate_size = 512,
        .num_hidden_layers = 2,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 64,
        .vocab_size = q4_cfg.vocab_size,
        .rms_norm_eps = 1e-6,
        .rope_theta = 10_000_000.0,
        .sliding_window = 64,
        .block_size = 8,
        .conv_kernel_size = 2,
        .conv_group_size = 16,
        .selector_rank = 32,
        .selector_top_k = 8,
        .mask_token_id = 125,
        .target_layer_ids = .{ 0, 2, 0, 0, 0, 0, 0, 0 },
        .num_target_taps = 2,
        .num_target_layers = q4_cfg.num_hidden_layers,
    };
}

test "QWEN4-1: Engram prime table sizes & RFRT arch_tag match Qwen4-35B-A3B spec" {
    const allocator = testing.allocator;

    const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 40, 4);
    var real_cfg = qwen4.Qwen4Config{
        .allocator = allocator,
        .vocab_size = 248320,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .layer_types = lts,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .hc_count = 4,
        .hc_lowrank = 256,
        .has_ple = true,
        .ple_layer_idx = 1,
        .ple_embed_dim = 2048,
        .ngram_size = 3,
        .heads_per_ngram = 8,
        .ngram_vocab_size_base = 10_000_000,
        .ple_seed = 1234,
    };
    defer real_cfg.deinit();
    try real_cfg.validate();

    const spec = qwen4.EngramHashSpec.init(&real_cfg, 0);
    try testing.expectEqual(@as(usize, 16), spec.ngram_heads);
    try testing.expectEqual(@as(u64, 10_000_019), spec.head_vocab_sizes[0]);
    try testing.expectEqual(@as(u64, 10_000_261), spec.head_vocab_sizes[12]);
    try testing.expectEqual(@as(u64, 10_000_271), spec.head_vocab_sizes[13]);
    try testing.expectEqual(@as(u64, 10_000_303), spec.head_vocab_sizes[14]);
    try testing.expectEqual(@as(u64, 10_000_339), spec.head_vocab_sizes[15]);
    for (0..3) |i| {
        try testing.expect((spec.multipliers[i] & 1) == 1);
    }

    // Verify RFRT v1 arch_tag detection for `qwen4-moe`
    var hdr: [128]u8 = @splat(0);
    @memcpy(hdr[0..4], &model.MAGIC);
    std.mem.writeInt(u32, hdr[4..8], model.FORMAT_VERSION, .little);
    @memcpy(hdr[16 .. 16 + model.ARCH_TAG_QWEN4_MOE.len], model.ARCH_TAG_QWEN4_MOE);
    try testing.expectEqual(model.RfrtArchKind.qwen4_moe, try model.peekRfrtArchKind(&hdr));
}

test "QWEN4-2: Full HINT8-B256 CPU-vs-Metal parity (GDN + QSA dense/sparse + 4-stream HC + MoE + PLE + Verify/Rollback + RFRT mmap, 0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const cwd = std.Io.Dir.cwd();

    var device = try metal.Device.initDefault();
    defer device.deinit();
    var q4_kernels = try qwen4.Qwen4KernelLib.init(&device);
    defer q4_kernels.deinit();
    var q38_kernels = try qwen38.Qwen38KernelLib.init(&device);
    defer q38_kernels.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x4004_2026);
        defer host.deinit();

        // Round-trip through `.rfrt` v1 (Zone 0 GPU HINT8 + Vision + Zone 1 CPU-mmap Engram!)
        const tmp_path = "zig-out/test_qwen4_roundtrip.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, cwd, io, tmp_path, &host);
        defer cwd.deleteFile(io, tmp_path) catch {};

        var mw = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, cwd, io, tmp_path);
        defer mw.deinit();

        try testing.expect(mw.engram_mmap != null);
        try testing.expect(mw.vision != null);

        var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host, 128);
        defer cpu.deinit();

        var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_kernels, &q38_kernels, &mw, .{
            .max_seq = 128,
            .max_prefill_chunk = 16,
            .max_verify_tokens = 4,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer gpu.deinit();

        // 0. Pure FP32-activation HINT8 M=1 decode (4 steps) + M=4 verify sanity check: MUST be >= 0.9999 exact!
        {
            var t0: u32 = 5;
            for (0..4) |_| {
                const cl0 = try cpu.decodeStep(t0);
                const gl0 = try gpu.decodeStep(t0);
                const cos0 = cosineSimilarity(cl0, gl0);
                if (cos0 < 0.9999) {
                    std.debug.print("\n[QWEN4-2 DEBUG] pure-m1 cos={d:.6} diff={d:.6}\n", .{ cos0, maxAbsDiff(cl0, gl0) });
                }
                try testing.expect(cos0 >= 0.9999);
                try testing.expectEqual(argmaxF32(cl0), argmaxF32(gl0));
                t0 = argmaxF32(cl0);
            }
            const d4 = [_]u32{ t0, 11, 22, 33 };
            try gpu.snapshotState();
            const vl4 = try gpu.verifyDraftTokens(&d4);
            for (d4, 0..) |dt, ri| {
                const cr = try cpu.decodeStep(dt);
                const gr = vl4[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                const cosr = cosineSimilarity(cr, gr);
                if (cosr < 0.9999) {
                    std.debug.print("\n[QWEN4-2 DEBUG] pure-m4[{d}] cos={d:.6} diff={d:.6}\n", .{ ri, cosr, maxAbsDiff(cr, gr) });
                }
                try testing.expect(cosr >= 0.9999);
                try testing.expectEqual(argmaxF32(cr), argmaxF32(gr));
            }
            cpu.reset();
            try gpu.reset();
        }

        // 1. Prompt length = 24 tokens (> indexer_budget=16!), split across 2 prefill chunks (16 + 8):
        //    Chunk 0 (M=16): exercises W8A8 NAX GEMM + W8A8 NAX grouped MoE + exact dense SDPA!
        //    Chunk 1 (M=8):  exercises W8A8 NAX Narrow + W8A8 NAX grouped MoE + QSA SPARSE SDPA beyond budget=16!
        var prompt: [24]u32 = undefined;
        for (&prompt, 0..) |*p, i| p.* = @intCast((i * 13 + 5) % 115);

        const cpu_p = try cpu.prefill(&prompt);
        const gpu_p = try gpu.prefill(&prompt);
        const cos_p = cosineSimilarity(cpu_p, gpu_p);
        if (cos_p < 0.995) {
            std.debug.print("\n[QWEN4-2 DEBUG] prefill24 cos={d:.6} diff={d:.6} cpu[0..4]={any} gpu[0..4]={any}\n", .{ cos_p, maxAbsDiff(cpu_p, gpu_p), cpu_p[0..4], gpu_p[0..4] });
        }
        try testing.expect(cos_p >= 0.995);
        try testing.expectEqual(argmaxF32(cpu_p), argmaxF32(gpu_p));

        // 2. Save prefix checkpoint at pos=24 before decoding
        try gpu.savePrefixCheckpoint(0);

        // 3. 4 decode steps (pre-rotated HINT8 + QSA sparse Split-K + PLE dilated conv + GDN sigmoid + MoE decode)
        var tok = argmaxF32(cpu_p);
        for (0..4) |_| {
            const cl = try cpu.decodeStep(tok);
            const gl = try gpu.decodeStep(tok);
            try testing.expect(cosineSimilarity(cl, gl) >= 0.99);
            try expectArgmaxOrCloseMargin(cl, gl, 0.15);
            tok = argmaxF32(cl);
        }

        // 4. Speculative `snapshotState` + `verifyDraftTokens(M=4)` + `restoreStateTo(2)` + decode parity!
        const draft = [_]u32{ tok, 7, 19, 31 };
        try gpu.snapshotState();
        const ver_logits = try gpu.verifyDraftTokens(&draft);
        try testing.expectEqual(draft.len * cfg.vocab_size, ver_logits.len);

        const cpu_row0 = try cpu.decodeStep(draft[0]);
        try testing.expect(cosineSimilarity(cpu_row0, ver_logits[0..cfg.vocab_size]) >= 0.99);
        try expectArgmaxOrCloseMargin(cpu_row0, ver_logits[0..cfg.vocab_size], 0.15);

        const cpu_row1 = try cpu.decodeStep(draft[1]);
        try testing.expect(cosineSimilarity(cpu_row1, ver_logits[cfg.vocab_size .. 2 * cfg.vocab_size]) >= 0.99);
        try expectArgmaxOrCloseMargin(cpu_row1, ver_logits[cfg.vocab_size .. 2 * cfg.vocab_size], 0.15);

        // Rollback GPU to accepted=2 (matching CPU's exact state after draft[0], draft[1]!) and verify next step!
        try gpu.restoreStateTo(2);
        try testing.expectEqual(@as(usize, 30), gpu.pos);
        const next_tok: u32 = 42;
        const cpu_post = try cpu.decodeStep(next_tok);
        const gpu_post = try gpu.decodeStep(next_tok);
        try testing.expect(cosineSimilarity(cpu_post, gpu_post) >= 0.99);
        try expectArgmaxOrCloseMargin(cpu_post, gpu_post, 0.15);

        // 6. Prefix checkpoint restore at pos=24 matches fresh decode from pos=24!
        try gpu.restorePrefixCheckpoint(0);
        try testing.expectEqual(@as(usize, 24), gpu.pos);
        cpu.reset();
        _ = try cpu.prefill(&prompt);
        const cpu_branch = try cpu.decodeStep(99);
        const gpu_branch = try gpu.decodeStep(99);
        try testing.expect(cosineSimilarity(cpu_branch, gpu_branch) >= 0.99);
        try expectArgmaxOrCloseMargin(cpu_branch, gpu_branch, 0.15);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-3: W8A8 NAX Layout-S (M=128) + i8 KV + WY-64 GDN (dk=dv=128) prefill parity vs CPU oracle" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 4, 4);
        var cfg = qwen4.Qwen4Config{
            .allocator = allocator,
            .vocab_size = 128,
            .hidden_size = 256,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 512,
            .bos_token_id = 126,
            .eos_token_id = 126,
            .stop_token_ids = .{ 127, 126, 0, 0 },
            .stop_token_count = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .mrope_interleaved = true,
            .mrope_section = .{ 4, 2, 2 },
            .indexer_n_heads = 2,
            .indexer_kv_heads = 1,
            .indexer_head_dim = 64,
            .indexer_compress_ratio = 4,
            .indexer_budget = 16,
            .linear_num_key_heads = 1,
            .linear_num_value_heads = 2,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .output_gate_type = .sigmoid,
            .full_attention_interval = 4,
            .layer_types = lts,
            .num_experts = 8,
            .num_experts_per_tok = 2,
            .moe_intermediate_size = 256,
            .shared_expert_intermediate_size = 256,
            .hc_count = 4,
            .hc_lowrank = 256,
            .has_ple = true,
            .ple_layer_idx = 1,
            .ple_embed_dim = 256,
            .ple_conv_kernel_size = 4,
            .ngram_size = 3,
            .heads_per_ngram = 2,
            .ngram_vocab_size_base = 64,
            .ple_seed = 1234,
        };
        defer cfg.deinit();

        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x2026_1211);
        defer host_w.deinit();

        const tmp_path = "zig-out/test-qwen4-wy64-i8.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host_w);
        defer dir.deleteFile(io, tmp_path) catch {};

        var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host_w, 256);
        defer cpu.deinit();

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var metal_w = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, tmp_path);
        defer metal_w.deinit();

        var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &metal_w, .{
            .max_seq = 256,
            .max_prefill_chunk = 128,
            .max_verify_tokens = 4,
            .kv_precision = .i8,
            .use_wy64_prefill = true,
        });
        defer gpu.deinit();

        // 128 tokens exercises W8A8 Layout-S NAX, grouped W8A8 NAX MoE,
        // parallel Engram gather (>=64), WY-64 GDN prefill, and i8 QSA sparse!
        var prompt: [128]u32 = undefined;
        for (&prompt, 0..) |*p, i| p.* = @intCast((i * 11 + 5) % 115);

        const cpu_pre = try cpu.prefill(&prompt);
        const gpu_pre = try gpu.prefill(&prompt);
        const cos_pre = cosineSimilarity(cpu_pre, gpu_pre);
        try testing.expect(cos_pre >= 0.998);
        try expectArgmaxOrCloseMargin(cpu_pre, gpu_pre, 0.10);

        var tok = argmaxF32(cpu_pre);
        for (0..4) |_| {
            const cl = try cpu.decodeStep(tok);
            const gl = try gpu.decodeStep(tok);
            try testing.expect(cosineSimilarity(cl, gl) >= 0.98);
            tok = argmaxF32(cl);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-4: Vision ViT + 3D Interleaved M-RoPE multimodal CPU-vs-Metal parity (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x5151_2026);
        defer host.deinit();

        const tmp_path = "zig-out/test-qwen4-vision.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host);
        defer dir.deleteFile(io, tmp_path) catch {};

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var photon_k = try metal.PhotonKernelLib.init(&device);
        defer photon_k.deinit();
        var vis_k = try qwen38.Qwen38VisionKernelLib.init(&device);
        defer vis_k.deinit();

        var mw = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, tmp_path);
        defer mw.deinit();
        try testing.expect(mw.vision != null);

        // Synthesize a 32x32 RGBA gradient image (patch_size=8, merge=2 -> 4x4 patches -> 2x2 = 4 visual tokens!)
        const w: usize = 32;
        const h: usize = 32;
        const rgba = try allocator.alloc(u8, w * h * 4);
        defer allocator.free(rgba);
        for (0..h) |y| {
            for (0..w) |x| {
                const idx = (y * w + x) * 4;
                rgba[idx + 0] = @intCast((x * 8) & 0xFF);
                rgba[idx + 1] = @intCast((y * 8) & 0xFF);
                rgba[idx + 2] = @intCast(((x + y) * 4) & 0xFF);
                rgba[idx + 3] = 255;
            }
        }
        const img_view = refract.vision.RgbaImageView{ .rgba_pixels = rgba, .width = @intCast(w), .height = @intCast(h) };
        var pre = try qwen38.vision.preprocessImageForQwen38(allocator, img_view, cfg.vision_config, .{
            .min_pixels = 16 * 16,
            .max_pixels = 32 * 32,
        });
        defer pre.deinit();
        try testing.expectEqual(@as(usize, 4), pre.num_tokens);

        // Encode patches on Metal ViT tower
        var enc = try qwen38.vision.encodePatchesMetal(allocator, &device, &photon_k, &vis_k, &mw.vision.?, &pre);
        defer enc.deinit();
        try testing.expectEqual(@as(usize, 4), enc.num_tokens);
        try testing.expectEqual(@as(usize, 4 * cfg.hidden_size), enc.embeddings.len);

        const img_spans = [_]qwen38.gdn_cpu.MultimodalImageSpan{.{
            .embeddings = enc.embeddings,
            .grid_t = enc.grid_t,
            .grid_h_merged = enc.grid_h_merged,
            .grid_w_merged = enc.grid_w_merged,
        }};

        // Prompt with <|vision_start|> <|image_pad|> <|vision_end|> surrounded by text
        const mm_prompt = [_]u32{ 5, 11, cfg.vision_start_token_id, cfg.image_token_id, cfg.vision_end_token_id, 17, 23, 29 };

        var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host, 128);
        defer cpu.deinit();

        var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 128,
            .max_prefill_chunk = 8, // Split across 2 chunks (8 + 3) to test chunked multimodal M-RoPE!
            .max_verify_tokens = 4,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer gpu.deinit();

        const cpu_mm = try cpu.prefillMultimodal(&mm_prompt, &img_spans);
        const gpu_mm = try gpu.prefillMultimodal(&mm_prompt, &img_spans);
        const cos_mm = cosineSimilarity(cpu_mm, gpu_mm);
        if (cos_mm < 0.995) {
            std.debug.print("\n[QWEN4-4 DEBUG] multimodal prefill cos={d:.6} diff={d:.6}\n", .{ cos_mm, maxAbsDiff(cpu_mm, gpu_mm) });
        }
        try testing.expect(cos_mm >= 0.995);
        try testing.expectEqual(argmaxF32(cpu_mm), argmaxF32(gpu_mm));
        try testing.expectEqual(cpu.mrope_pos_offset, gpu.mrope_pos_offset);
        try testing.expect(gpu.mrope_pos_offset != 0);

        // Subsequent text decode steps MUST apply the exact `mrope_pos_offset` delta!
        var tok = argmaxF32(cpu_mm);
        for (0..3) |_| {
            const cl = try cpu.decodeStep(tok);
            const gl = try gpu.decodeStep(tok);
            try testing.expect(cosineSimilarity(cl, gl) >= 0.999);
            try expectArgmaxOrCloseMargin(cl, gl, 0.10);
            tok = argmaxF32(cl);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-5: Qwen4ServeEngine multi-turn prefix cache reuse, bundled SAM+DFlash-2 cascade, & multimodal vision E2E" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0xCAFE_4444);
        defer host_w.deinit();
        var df_host = try qwen38.dflash2.DFlash2HostWeights.initSynthetic(allocator, makeTinyDFlash2Config(&cfg), 0xCAFE_DF02);
        defer df_host.deinit();

        const tmp_path = "zig-out/test-qwen4-serve.rfrt";
        try qwen4.rfrt_io.writeHostWeightsWithDFlash2ToRfrt(allocator, dir, io, tmp_path, &host_w, &df_host);
        defer dir.deleteFile(io, tmp_path) catch {};

        var engine = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 128,
            .prefill_chunk = 32,
            .kv_precision = .i8,
            .draft_mode = .cascade,
            .draft_k = 7,
        });
        defer engine.destroy();
        try testing.expect(engine.hasDFlash2());
        try testing.expect(engine.hasVision());
        try testing.expectEqualStrings("hint8", engine.quantName());

        const Sink = struct {
            alloc: std.mem.Allocator,
            toks: std.ArrayList(u32) = .empty,
            fn push(ctx: *anyopaque, tok: u32, _: ?refract.generation.TokenLogprob) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                try self.toks.append(self.alloc, tok);
            }
        };

        var cancel = std.atomic.Value(bool).init(false);
        var stop_srv = std.atomic.Value(bool).init(false);

        // Turn 1: fresh prefill + cascade decode
        var sink1 = Sink{ .alloc = allocator };
        defer sink1.toks.deinit(allocator);
        const prompt1 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        const out1 = try engine.runRequest(.{
            .prompt = &prompt1,
            .max_new_tokens = 6,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink1), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(@as(usize, 0), out1.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 6), out1.tokens_emitted);
        try testing.expectEqual(@as(usize, 6), sink1.toks.items.len);

        // Turn 2: extends Turn 1 prompt + generated tokens -> MUST hit prefix cache!
        var prompt2: std.ArrayList(u32) = .empty;
        defer prompt2.deinit(allocator);
        try prompt2.appendSlice(allocator, &prompt1);
        try prompt2.appendSlice(allocator, sink1.toks.items);
        try prompt2.appendSlice(allocator, &.{ 20, 21, 22 });

        var sink2 = Sink{ .alloc = allocator };
        defer sink2.toks.deinit(allocator);
        const out2 = try engine.runRequest(.{
            .prompt = prompt2.items,
            .max_new_tokens = 4,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink2), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expect(out2.cached_prompt_tokens >= prompt1.len);
        try testing.expectEqual(@as(usize, 4), out2.tokens_emitted);

        // Turn 3: Multimodal request with preprocessed image -> ViT + 3D M-RoPE + cascade!
        const w: usize = 32;
        const h: usize = 32;
        const rgba = try allocator.alloc(u8, w * h * 4);
        defer allocator.free(rgba);
        @memset(rgba, 128);
        var pre = try qwen38.vision.preprocessImageForQwen38(
            allocator,
            .{ .rgba_pixels = rgba, .width = @intCast(w), .height = @intCast(h) },
            engine.visionConfig().?,
            engine.smartResizeOptions(),
        );
        defer pre.deinit();

        var sink3 = Sink{ .alloc = allocator };
        defer sink3.toks.deinit(allocator);
        const mm_prompt = [_]u32{ 5, cfg.vision_start_token_id, cfg.image_token_id, cfg.vision_end_token_id, 17, 23 };
        const pre_arr = [_]qwen38.PreprocessedImage{pre};
        const out3 = try engine.runRequest(.{
            .prompt = &mm_prompt,
            .preprocessed_images = &pre_arr,
            .max_new_tokens = 4,
            .sampling = .{ .mode = .greedy },
            .ignore_eos = true,
            .cancel_requested = &cancel,
            .server_stopping = &stop_srv,
            .emitter = .{ .ctx = @ptrCast(&sink3), .push_fn = Sink.push },
            .io = io,
        });
        try testing.expectEqual(@as(usize, 0), out3.cached_prompt_tokens);
        try testing.expectEqual(@as(usize, 4), out3.tokens_emitted);

        const st = engine.statsSnapshot();
        try testing.expect(st.prefix_reuse_hits >= 1);
        try testing.expect(st.total_spec_proposed > 0);
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-6: 1M context & 128K output limits + dynamic QSA KV/indexer growth preserves state & checkpoints (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    try testing.expectEqual(@as(usize, 1_048_576), refract.serve.q4_backend.MAX_QWEN4_CONTEXT);
    try testing.expectEqual(@as(usize, 131_072), refract.serve.server.MAX_ALLOWED_MAX_TOKENS);

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x1048_5760);
        defer host_w.deinit();

        const tmp_path = "zig-out/test-qwen4-grow-kv.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host_w);
        defer dir.deleteFile(io, tmp_path) catch {};

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var mw = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, tmp_path);
        defer mw.deinit();

        // Session A starts tiny (`initial_kv_cap = 32`) and grows 32 -> 64 -> 128 -> 256 dynamically.
        var grow_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .initial_kv_cap = 32,
            .max_prefill_chunk = 16,
            .max_verify_tokens = 4,
            .kv_precision = .i8,
            .use_wy64_prefill = false,
        });
        defer grow_sess.deinit();
        try testing.expectEqual(@as(usize, 32), grow_sess.kv_cap);

        // Session B preallocates full `128` as exact GPU reference.
        var ref_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 128,
            .initial_kv_cap = 128,
            .max_prefill_chunk = 16,
            .max_verify_tokens = 4,
            .kv_precision = .i8,
            .use_wy64_prefill = false,
        });
        defer ref_sess.deinit();

        var p0: [24]u32 = undefined;
        for (&p0, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % 115);

        const g0 = try grow_sess.prefill(&p0);
        const r0 = try ref_sess.prefill(&p0);
        try testing.expect(cosineSimilarity(g0, r0) >= 0.999999);
        try testing.expectEqual(@as(usize, 32), grow_sess.kv_cap);

        // Save prefix checkpoint BEFORE growth
        try grow_sess.savePrefixCheckpoint(0);
        try ref_sess.savePrefixCheckpoint(0);

        // Decode 12 tokens: crosses 32 -> grows to 64 mid-decode!
        var tok = argmaxF32(r0);
        for (0..12) |_| {
            const gl = try grow_sess.decodeStep(tok);
            const rl = try ref_sess.decodeStep(tok);
            try testing.expect(cosineSimilarity(gl, rl) >= 0.999999);
            try testing.expectEqual(argmaxF32(rl), argmaxF32(gl));
            tok = argmaxF32(rl);
        }
        try testing.expectEqual(@as(usize, 64), grow_sess.kv_cap);

        // Prefill 40 more tokens (`pos = 36 -> 76`): crosses 64 -> grows to 128!
        var p1: [40]u32 = undefined;
        for (&p1, 0..) |*t, i| t.* = @intCast((i * 11 + 19) % 115);
        const g1 = try grow_sess.prefill(&p1);
        const r1 = try ref_sess.prefill(&p1);
        try testing.expect(cosineSimilarity(g1, r1) >= 0.999999);
        try testing.expectEqual(argmaxF32(r1), argmaxF32(g1));
        try testing.expectEqual(@as(usize, 128), grow_sess.kv_cap);

        // Restore prefix checkpoint saved at pos=24 (before growths) -> must remain bit-exact!
        try grow_sess.restorePrefixCheckpoint(0);
        try ref_sess.restorePrefixCheckpoint(0);
        const gb = try grow_sess.decodeStep(55);
        const rb = try ref_sess.decodeStep(55);
        try testing.expect(cosineSimilarity(gb, rb) >= 0.999999);
        try testing.expectEqual(argmaxF32(rb), argmaxF32(gb));

        // Grow beyond 4 * initial_kv_cap (256 > 32 * 4), then reset() -> must shrink back to 32 and remain bit-exact!
        try grow_sess.ensureQsaCapacity(160);
        try testing.expectEqual(@as(usize, 256), grow_sess.kv_cap);
        try grow_sess.reset();
        try testing.expectEqual(@as(usize, 32), grow_sess.kv_cap);
        try ref_sess.reset();
        const gs_post = try grow_sess.prefill(&p0);
        const rs_post = try ref_sess.prefill(&p0);
        try testing.expect(cosineSimilarity(gs_post, rs_post) >= 0.999999);
        try testing.expectEqual(argmaxF32(rs_post), argmaxF32(gs_post));
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-7: Bundled SAM+DFlash-2 Cascade Stochastic/Penalties, Cross-Turn Suffix, GuestScope 128K, Obsolete Mode Rejection, & Prefix Slot Invalidation (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        cfg.max_position_embeddings = 1024;
        defer cfg.deinit();
        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x7777_4004);
        defer host_w.deinit();
        var df_host = try qwen38.dflash2.DFlash2HostWeights.initSynthetic(allocator, makeTinyDFlash2Config(&cfg), 0x7777_DF02);
        defer df_host.deinit();

        const base_path = "zig-out/test-qwen4-serve-base-nodf.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, base_path, &host_w);
        defer dir.deleteFile(io, base_path) catch {};

        // Base checkpoint without embedded DFlash-2 MUST reject `.cascade` without `--dflash2-dir`
        try testing.expectError(
            error.InvalidConfig,
            refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, base_path, .{
                .max_context_tokens = 256,
                .draft_mode = .cascade,
            }),
        );

        const tmp_path = "zig-out/test-qwen4-serve-spec.rfrt";
        try qwen4.rfrt_io.writeHostWeightsWithDFlash2ToRfrt(allocator, dir, io, tmp_path, &host_w, &df_host);
        defer dir.deleteFile(io, tmp_path) catch {};

        // Obsolete / losing draft modes (`mtp`, `suffix`, `dflash2`) MUST be rejected cleanly!
        try testing.expectError(
            error.InvalidConfig,
            refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 256,
                .draft_mode = .mtp,
            }),
        );
        try testing.expectError(
            error.InvalidConfig,
            refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 256,
                .draft_mode = .suffix,
            }),
        );
        try testing.expectError(
            error.InvalidConfig,
            refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 256,
                .draft_mode = .dflash2,
            }),
        );

        // Bundled `.rfrt` loads embedded DFlash-2 automatically with ZERO `--dflash2-dir`!
        var engine = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
            .max_context_tokens = 1024,
            .prefill_chunk = 64,
            .kv_precision = .i8,
            .draft_mode = .cascade,
            .draft_k = 7,
            .use_wy64_prefill = false,
        });
        defer engine.destroy();
        try testing.expect(engine.hasDFlash2());

        const Sink = struct {
            alloc: std.mem.Allocator,
            toks: std.ArrayList(u32) = .empty,
            cancel_after: ?usize = null,
            cancel_flag: ?*std.atomic.Value(bool) = null,
            fn push(ctx: *anyopaque, tok: u32, _: ?refract.generation.TokenLogprob) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                try self.toks.append(self.alloc, tok);
                if (self.cancel_after) |lim| {
                    if (self.toks.items.len >= lim) {
                        if (self.cancel_flag) |cf| cf.store(true, .release);
                    }
                }
            }
        };

        var cancel = std.atomic.Value(bool).init(false);
        var stop_srv = std.atomic.Value(bool).init(false);

        // (a) Stochastic SAM+DFlash-2 E2E (temp=1.0, top_p=0.95, top_k=20) + penalties turn: zero `ctx_len` drift!
        {
            const prompt_s = [_]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47 };
            var sink_s = Sink{ .alloc = allocator };
            defer sink_s.toks.deinit(allocator);
            const out_s = try engine.runRequest(.{
                .prompt = &prompt_s,
                .max_new_tokens = 16,
                .sampling = .{
                    .mode = .stochastic,
                    .temperature = 1.0,
                    .top_p = 0.95,
                    .top_k = 20,
                    .seed = 12345,
                },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_s), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 16), out_s.tokens_emitted);
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);
            try testing.expect(engine.statsSnapshot().total_spec_proposed > 0);

            // Non-thinking turn with `presence_penalty = 1.5`: speculation stays active and DFlash-2 stays synced!
            const prop_before_pen = engine.statsSnapshot().total_spec_proposed;
            var prompt_pen: std.ArrayList(u32) = .empty;
            defer prompt_pen.deinit(allocator);
            try prompt_pen.appendSlice(allocator, &prompt_s);
            try prompt_pen.appendSlice(allocator, &.{ 51, 55, 59 });

            var sink_pen = Sink{ .alloc = allocator };
            defer sink_pen.toks.deinit(allocator);
            const out_pen = try engine.runRequest(.{
                .prompt = prompt_pen.items,
                .max_new_tokens = 10,
                .sampling = .{
                    .mode = .stochastic,
                    .temperature = 1.0,
                    .top_p = 0.95,
                    .top_k = 20,
                    .presence_penalty = 1.5,
                    .seed = 67890,
                },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_pen), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 10), out_pen.tokens_emitted);
            try testing.expect(out_pen.cached_prompt_tokens >= prompt_s.len);
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);
            try testing.expect(engine.statsSnapshot().total_spec_proposed > prop_before_pen);
        }

        // (b) `.cascade` cross-turn SAM suffix hit (same conversation) + disjoint-conversation SAM isolation!
        {
            const prompt_a = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 };
            var sink_a1 = Sink{ .alloc = allocator };
            defer sink_a1.toks.deinit(allocator);
            _ = try engine.runRequest(.{
                .prompt = &prompt_a,
                .max_new_tokens = 8,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_a1), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

            // Re-run `prompt_a` for 14 tokens: exact-repeat prefix cache hit + cross-turn SAM matches first 8 tokens,
            // then defers to DFlash-2 for the remaining novel tokens!
            const suf_hits_before = engine.suffix_drafter.stats.hits;
            const suf_acc_before = engine.suffix_drafter.stats.tokens_accepted;
            var sink_a2 = Sink{ .alloc = allocator };
            defer sink_a2.toks.deinit(allocator);
            const out_a2 = try engine.runRequest(.{
                .prompt = &prompt_a,
                .max_new_tokens = 14,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_a2), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(prompt_a.len, out_a2.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 14), out_a2.tokens_emitted);
            try testing.expectEqualSlices(u32, sink_a1.toks.items, sink_a2.toks.items[0..sink_a1.toks.items.len]);
            try testing.expect(engine.suffix_drafter.stats.hits > suf_hits_before);
            try testing.expect(engine.suffix_drafter.stats.tokens_accepted >= suf_acc_before + 2);
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

            // Disjoint new conversation (`best_len == 0`) MUST reset SAM archive so prior requests never leak.
            const prompt_flush = [_]u32{ 90, 91, 92, 93, 94, 95 };
            var sink_flush = Sink{ .alloc = allocator };
            defer sink_flush.toks.deinit(allocator);
            const out_flush = try engine.runRequest(.{
                .prompt = &prompt_flush,
                .max_new_tokens = 2,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_flush), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 0), out_flush.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 0), engine.suffix_drafter.stats.hits);
        }

        // (c) GuestScope triggers for `max_new_tokens = 131_072` without disturbing main prefix cache or DFlash-2,
        // plus prefix slot invalidation on deeper restore & reset!
        {
            var main_prompt: [520]u32 = undefined;
            for (&main_prompt, 0..) |*p, i| p.* = @intCast((i * 5 + 1) % 60);

            var sink_m1 = Sink{ .alloc = allocator };
            defer sink_m1.toks.deinit(allocator);
            const out_m1 = try engine.runRequest(.{
                .prompt = &main_prompt,
                .max_new_tokens = 4,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_m1), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expect(!out_m1.used_guest_scope);
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

            const main_pos_before = engine.session.pos;
            const main_df_before = engine.dflash2_session.?.ctx_len;
            const main_active_len = engine.active_tokens.items.len;

            // Disjoint short background call with OMP's `max_new_tokens = 131_072`: MUST use GuestScope!
            var guest_prompt: [16]u32 = undefined;
            for (&guest_prompt, 0..) |*p, i| p.* = @intCast(80 + (i % 30));
            var guest_cancel = std.atomic.Value(bool).init(false);
            var sink_guest = Sink{
                .alloc = allocator,
                .cancel_after = 3,
                .cancel_flag = &guest_cancel,
            };
            defer sink_guest.toks.deinit(allocator);
            const out_guest = try engine.runRequest(.{
                .prompt = &guest_prompt,
                .max_new_tokens = 131_072,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &guest_cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_guest), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expect(out_guest.used_guest_scope);
            try testing.expectEqual(@as(u64, 1), engine.statsSnapshot().guest_requests_served);
            try testing.expectEqual(main_pos_before, engine.session.pos);
            try testing.expectEqual(main_df_before, engine.dflash2_session.?.ctx_len);
            try testing.expectEqual(main_active_len, engine.active_tokens.items.len);

            // Follow-up main turn extends `main_prompt` -> MUST still hit main prefix cache!
            var main_prompt2: [528]u32 = undefined;
            @memcpy(main_prompt2[0..520], &main_prompt);
            for (main_prompt2[520..], 0..) |*p, i| p.* = @intCast(61 + i);

            var sink_m2 = Sink{ .alloc = allocator };
            defer sink_m2.toks.deinit(allocator);
            const out_m2 = try engine.runRequest(.{
                .prompt = &main_prompt2,
                .max_new_tokens = 3,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_m2), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expect(!out_m2.used_guest_scope);
            try testing.expectEqual(@as(usize, 520), out_m2.cached_prompt_tokens);
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

            // Restore to `520` on a divergent branch -> deeper checkpoint at `528` MUST be invalidated!
            var main_prompt3: [524]u32 = undefined;
            @memcpy(main_prompt3[0..520], &main_prompt);
            for (main_prompt3[520..], 0..) |*p, i| p.* = @intCast(70 + i);

            var sink_m3 = Sink{ .alloc = allocator };
            defer sink_m3.toks.deinit(allocator);
            const out_m3 = try engine.runRequest(.{
                .prompt = &main_prompt3,
                .max_new_tokens = 2,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_m3), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 520), out_m3.cached_prompt_tokens);
            for (engine.prefix_slots) |sl| {
                if (sl.valid) {
                    try testing.expect(sl.tokens.items.len <= engine.active_tokens.items.len);
                    try testing.expect(sl.tokens.items.len < 528);
                }
            }

            // Full reset on large disjoint prompt (`300 * 2 > 524` -> bypasses GuestScope, resets main):
            // all prior checkpoints (`520`, `524`) MUST be invalidated!
            var reset_prompt: [300]u32 = undefined;
            for (&reset_prompt, 0..) |*p, i| p.* = @intCast(90 + (i % 20));
            var sink_rst = Sink{ .alloc = allocator };
            defer sink_rst.toks.deinit(allocator);
            const out_rst = try engine.runRequest(.{
                .prompt = &reset_prompt,
                .max_new_tokens = 2,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_rst), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expect(!out_rst.used_guest_scope);
            try testing.expectEqual(@as(usize, 0), out_rst.cached_prompt_tokens);
            for (engine.prefix_slots) |sl| {
                if (sl.valid) {
                    try testing.expect(sl.tokens.items.len <= engine.active_tokens.items.len);
                    try testing.expectEqualSlices(u32, engine.active_tokens.items[0..sl.tokens.items.len], sl.tokens.items);
                }
            }
        }
    }
    // (d) 0 GPU buffer leaks across all sessions, guest sessions, checkpoints, and resets!
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-8: Canonical Pure 8-Bit HINT8-B256 MoE converter parity, obsolete HINT4L rejection, M=1/2/4/8 dedup, & M=128 W8A8 NAX (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();

        // Part A: GPU converter `qwen4_a8g64_to_hint8_b256` & `qwen4_bf16_to_hint8_b256` vs CPU `Hint8HostMatrix.quantizeFromF32`
        {
            const n_exp: usize = 4;
            const rows_e: usize = 512;
            const cols: usize = 1024;
            const total_rows = n_exp * rows_e;

            var prng = std.Random.DefaultPrng.init(0x414E_7404);
            const rand = prng.random();
            const raw_f32 = try allocator.alloc(f32, total_rows * cols);
            defer allocator.free(raw_f32);
            for (raw_f32) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.25;

            // A1. Affine-U8-G64 -> HINT8-PC GPU vs CPU
            var aff = try qwen4.AffineG64HostMatrix.quantizeFromF32(allocator, raw_f32, total_rows, cols);
            defer aff.deinit(allocator);
            const deq_f32 = try allocator.alloc(f32, total_rows * cols);
            defer allocator.free(deq_f32);
            for (0..total_rows) |r| aff.dequantizeRow(r, deq_f32[r * cols ..][0..cols]);

            var cpu_h8 = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, deq_f32, n_exp, rows_e, cols);
            defer cpu_h8.deinit(allocator);

            var sw_buf = try device.allocShared(aff.weight.len);
            defer sw_buf.deinit();
            @memcpy(try sw_buf.asBytesMut(), aff.weight);
            var ss_buf = try device.allocShared(aff.scales.len * 2);
            defer ss_buf.deinit();
            @memcpy(try ss_buf.asBytesMut(), std.mem.sliceAsBytes(aff.scales));
            var sb_buf = try device.allocShared(aff.biases.len * 2);
            defer sb_buf.deinit();
            @memcpy(try sb_buf.asBytesMut(), std.mem.sliceAsBytes(aff.biases));
            var dw_buf = try device.allocShared(total_rows * cols);
            defer dw_buf.deinit();
            var ds_buf = try device.allocShared(total_rows * @sizeOf(f32));
            defer ds_buf.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeConvertA8G64ToHint8(
                    &enc,
                    metal.BufferSlice.whole(&sw_buf),
                    metal.BufferSlice.whole(&ss_buf),
                    metal.BufferSlice.whole(&sb_buf),
                    metal.BufferSlice.whole(&dw_buf),
                    metal.BufferSlice.whole(&ds_buf),
                    n_exp,
                    rows_e,
                    cols,
                );
            }
            _ = try cmd.commitAndWait(null, "qwen4_8_conv_a8g64_h8");

            const gpu_w_i8: []i8 = @ptrCast(try dw_buf.asBytesMut());
            const gpu_h8 = qwen4.Hint8HostMatrix{
                .num_experts = n_exp,
                .rows_per_expert = rows_e,
                .cols = cols,
                .weight = gpu_w_i8,
                .scales = try ds_buf.asSliceMut(f32),
            };
            const x_probe = try allocator.alloc(f32, cols);
            defer allocator.free(x_probe);
            for (x_probe) |*v| v.* = (rand.float(f32) * 2.0 - 1.0);
            const y_cpu = try allocator.alloc(f32, rows_e);
            defer allocator.free(y_cpu);
            const y_gpu = try allocator.alloc(f32, rows_e);
            defer allocator.free(y_gpu);
            for (0..n_exp) |e| {
                cpu_h8.matvecExpertF64(e, x_probe, y_cpu);
                gpu_h8.matvecExpertF64(e, x_probe, y_gpu);
                try testing.expect(cosineSimilarity(y_cpu, y_gpu) >= 0.99999);
            }

            // A2. BF16 -> HINT8-B256 GPU vs CPU
            const bf16_vals = try allocator.alloc(u16, total_rows * cols);
            defer allocator.free(bf16_vals);
            for (raw_f32, 0..) |v, i| {
                bf16_vals[i] = qwen4.config.f32ToBf16(v);
                deq_f32[i] = qwen4.config.bf16ToF32(bf16_vals[i]);
            }
            var cpu_bf_h8 = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, deq_f32, n_exp, rows_e, cols);
            defer cpu_bf_h8.deinit(allocator);

            var bf_buf = try device.allocShared(bf16_vals.len * 2);
            defer bf_buf.deinit();
            @memcpy(try bf_buf.asBytesMut(), std.mem.sliceAsBytes(bf16_vals));

            var cmd2 = try device.beginCommandBuffer();
            defer cmd2.deinit();
            {
                var enc = try cmd2.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeConvertBf16ToHint8(
                    &enc,
                    metal.BufferSlice.whole(&bf_buf),
                    metal.BufferSlice.whole(&dw_buf),
                    metal.BufferSlice.whole(&ds_buf),
                    n_exp,
                    rows_e,
                    cols,
                );
            }
            _ = try cmd2.commitAndWait(null, "qwen4_8_conv_bf16_h8");

            for (0..n_exp) |e| {
                cpu_bf_h8.matvecExpertF64(e, x_probe, y_cpu);
                gpu_h8.matvecExpertF64(e, x_probe, y_gpu);
                try testing.expect(cosineSimilarity(y_cpu, y_gpu) >= 0.99999);
            }
        }

        // Part B: RFRT manifest dtype check (`i8` for ALL linear + routed MoE weights) + obsolete HINT4L rejection
        {
            var cfg = try makeTinyQwen4Config(allocator);
            defer cfg.deinit();
            var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x4F4E_4444);
            defer host.deinit();

            const tmp_path = "zig-out/test-qwen4-hint8-flags.rfrt";
            try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host);
            defer dir.deleteFile(io, tmp_path) catch {};

            {
                var rf = try qwen4.Q4RfrtFile.open(allocator, dir, io, tmp_path);
                defer rf.deinit();
                try testing.expect((rf.header.flags & qwen4.rfrt_io.FLAG_Q4_HINT8_PC) != 0);
                try testing.expect((rf.header.flags & (@as(u32, 1) << 4)) == 0);
                try testing.expect((rf.header.flags & (@as(u32, 1) << 5)) == 0);
                // Routed MoE MUST be pure 8-bit `i8` with full byte size!
                const eg = try rf.require("L0.moe.exp_gate.weight");
                try testing.expectEqual(qwen4.rfrt_io.Q4DType.i8, eg.dtype);
                try testing.expectEqual(@as(u64, cfg.num_experts * cfg.moe_intermediate_size * cfg.hidden_size), eg.byte_len);
                // Shared expert & dense weights MUST remain i8!
                try testing.expectEqual(qwen4.rfrt_io.Q4DType.i8, (try rf.require("L0.moe.sh_gate.weight")).dtype);
                try testing.expectEqual(qwen4.rfrt_io.Q4DType.i8, (try rf.require("L0.gdn.qkv.weight")).dtype);
                // Obsolete MTP tensors MUST NOT exist!
                try testing.expect(rf.find("mtp.L0.moe.exp_down.weight") == null);
            }

            // Restored dtype tag 5 (`u4_nf4`) MUST decode cleanly for 24 GB HINT4L MoE checkpoints!
            try testing.expectEqual(
                qwen4.rfrt_io.Q4DType.u4_nf4,
                try qwen4.rfrt_io.Q4DType.fromTag(5),
            );

            // Set obsolete HINT8-B256 (1<<4) or clear FLAG_Q4_HINT8_PC -> MUST fail cleanly!
            const raw = try dir.readFileAlloc(io, tmp_path, allocator, .limited(64 * 1024 * 1024));
            defer allocator.free(raw);
            const orig_flags = std.mem.readInt(u32, raw[8..12], .little);
            const t_count = std.mem.readInt(u64, raw[64..72], .little);
            const table_end: usize = qwen4.rfrt_io.Q4_HEADER_BYTES + @as(usize, @intCast(t_count)) * qwen4.rfrt_io.Q4_ENTRY_BYTES;

            const bad_path = "zig-out/test-qwen4-obsolete-h4l.rfrt";
            defer dir.deleteFile(io, bad_path) catch {};

            for ([_]u32{
                orig_flags | (@as(u32, 1) << 4),
                orig_flags & ~qwen4.rfrt_io.FLAG_Q4_HINT8_PC,
            }) |bad_flags| {
                std.mem.writeInt(u32, raw[8..12], bad_flags, .little);
                var hasher = std.crypto.hash.sha2.Sha256.init(.{});
                hasher.update(raw[0..table_end]);
                var digest: [32]u8 = undefined;
                hasher.final(&digest);
                @memcpy(raw[raw.len - 32 ..], &digest);

                {
                    var f = try dir.createFile(io, bad_path, .{ .truncate = true });
                    defer f.close(io);
                    try qwen4.rfrt_io.writeExactAt(&f, io, 0, raw);
                }

                try testing.expectError(
                    error.ObsoleteCheckpointRequiresReconvert,
                    qwen4.Q4RfrtFile.open(allocator, dir, io, bad_path),
                );
            }
        }

        // Part C: Standalone Pure 8-Bit HINT8-B256 MoE Kernel Parity (D=1024, moe_ff=512, shared_ff=512, E=16, top_k=8)
        // Exercises `d_blocks=4`, `ff_blocks=2` paired-expert fast paths, 64-bit `unique_masks` indirect dedup at M=2/4/8,
        // W8A8 NAX at M=128, AND non-NAX fallback at M=128!
        {
            const d: usize = 1024;
            const moe_ff: usize = 512;
            const sh_ff: usize = 512;
            const n_exp: usize = 16;
            const top_k: usize = 8;
            const hc_count: usize = 4;
            const max_m: usize = 128;

            var prng = std.Random.DefaultPrng.init(0x4444_8888);
            const rand = prng.random();

            const randF = struct {
                fn fill(r: std.Random, buf: []f32, sc: f32) void {
                    for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * sc;
                }
            }.fill;

            const router_w = try allocator.alloc(f32, n_exp * d);
            defer allocator.free(router_w);
            for (router_w) |*v| v.* = qwen4.config.bf16ToF32(qwen4.config.f32ToBf16((rand.float(f32) * 2.0 - 1.0) * 0.2));

            const sh_egate_w = try allocator.alloc(f32, d);
            defer allocator.free(sh_egate_w);
            for (sh_egate_w) |*v| v.* = qwen4.config.bf16ToF32(qwen4.config.f32ToBf16((rand.float(f32) * 2.0 - 1.0) * 0.15));

            const tmp_g = try allocator.alloc(f32, n_exp * moe_ff * d);
            defer allocator.free(tmp_g);
            randF(rand, tmp_g, 0.08);
            var h_eg = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, tmp_g, n_exp, moe_ff, d);
            defer h_eg.deinit(allocator);
            randF(rand, tmp_g, 0.08);
            var h_eu = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, tmp_g, n_exp, moe_ff, d);
            defer h_eu.deinit(allocator);
            randF(rand, tmp_g, 0.08);
            var h_ed = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, tmp_g, n_exp, d, moe_ff);
            defer h_ed.deinit(allocator);

            const tmp_sh = try allocator.alloc(f32, sh_ff * d);
            defer allocator.free(tmp_sh);
            randF(rand, tmp_sh, 0.08);
            var h_sg = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, tmp_sh, 1, sh_ff, d);
            defer h_sg.deinit(allocator);
            randF(rand, tmp_sh, 0.08);
            var h_su = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, tmp_sh, 1, sh_ff, d);
            defer h_su.deinit(allocator);
            randF(rand, tmp_sh, 0.08);
            var h_sd = try qwen4.Hint8HostMatrix.quantizeFromF32(allocator, tmp_sh, 1, d, sh_ff);
            defer h_sd.deinit(allocator);

            // Upload weights to GPU
            var m_eg = try qwen4.MetalHint8Weight.uploadFromHost(&device, &h_eg);
            defer m_eg.deinit();
            var m_eu = try qwen4.MetalHint8Weight.uploadFromHost(&device, &h_eu);
            defer m_eu.deinit();
            var m_ed = try qwen4.MetalHint8Weight.uploadFromHost(&device, &h_ed);
            defer m_ed.deinit();
            var m_sgu = try qwen4.metal_weights.StackedHint8Bank.uploadFromHost(&device, &.{ &h_sg, &h_su });
            defer m_sgu.deinit();
            var m_sd = try qwen4.MetalHint8Weight.uploadFromHost(&device, &h_sd);
            defer m_sd.deinit();

            var b_router_w = try device.allocShared(router_w.len * 2);
            defer b_router_w.deinit();
            for (router_w, 0..) |v, i| (try b_router_w.asSliceMut(u16))[i] = qwen4.config.f32ToBf16(v);
            var b_sh_egate = try device.allocShared(sh_egate_w.len * 2);
            defer b_sh_egate.deinit();
            for (sh_egate_w, 0..) |v, i| (try b_sh_egate.asSliceMut(u16))[i] = qwen4.config.f32ToBf16(v);

            // Allocate GPU scratch buffers for up to M=128
            const max_pairs = max_m * top_k;
            var b_x = try device.allocShared(max_m * d * @sizeOf(f32));
            defer b_x.deinit();
            var b_x_rot = try device.allocPrivate(max_m * d * @sizeOf(f32));
            defer b_x_rot.deinit();
            var b_x_i8 = try device.allocPrivate(std.mem.alignForward(usize, max_m, 16) * d);
            defer b_x_i8.deinit();
            var b_x_sc = try device.allocPrivate(max_m * @sizeOf(f32));
            defer b_x_sc.deinit();
            var b_hc_inj = try device.allocShared(max_m * hc_count * @sizeOf(f32));
            defer b_hc_inj.deinit();
            var b_hyper = try device.allocShared(max_m * hc_count * d * @sizeOf(f32));
            defer b_hyper.deinit();
            var b_rlogits = try device.allocPrivate(max_m * n_exp * @sizeOf(f32));
            defer b_rlogits.deinit();
            var b_topk_i = try device.allocPrivate(max_pairs * @sizeOf(u32));
            defer b_topk_i.deinit();
            var b_topk_w = try device.allocPrivate(max_pairs * @sizeOf(f32));
            defer b_topk_w.deinit();
            var b_sh_gate = try device.allocPrivate(max_m * @sizeOf(f32));
            defer b_sh_gate.deinit();
            var b_exp_off = try device.allocPrivate(@as(usize, @max(n_exp + 2, @max(@as(usize, 160), 1 + 8 * top_k))) * @sizeOf(u32));
            defer b_exp_off.deinit();
            var b_worklist = try device.allocPrivate(((max_pairs / 32) + n_exp + 1) * 2 * @sizeOf(u32));
            defer b_worklist.deinit();
            var b_slots = try device.allocPrivate(@max(max_pairs * @sizeOf(u32), 8 * top_k * @sizeOf(u64)));
            defer b_slots.deinit();
            var b_s2s = try device.allocPrivate(max_pairs * @sizeOf(u32));
            defer b_s2s.deinit();
            var b_sx_i8 = try device.allocPrivate((max_pairs + 32) * d);
            defer b_sx_i8.deinit();
            var b_sx_sc = try device.allocPrivate((max_pairs + 32) * @sizeOf(f32));
            defer b_sx_sc.deinit();
            var b_act = try device.allocPrivate(max_pairs * moe_ff * @sizeOf(f32));
            defer b_act.deinit();
            var b_act_rot = try device.allocPrivate(max_pairs * moe_ff * @sizeOf(f32));
            defer b_act_rot.deinit();
            var b_sact_i8 = try device.allocPrivate((max_pairs + 32) * moe_ff);
            defer b_sact_i8.deinit();
            var b_sact_sc = try device.allocPrivate((max_pairs + 32) * @sizeOf(f32));
            defer b_sact_sc.deinit();
            var b_sdown = try device.allocPrivate(max_pairs * d * @sizeOf(f16));
            defer b_sdown.deinit();
            var b_sh_act = try device.allocPrivate(max_m * sh_ff * @sizeOf(f32));
            defer b_sh_act.deinit();
            var b_sh_up = try device.allocPrivate(max_m * sh_ff * @sizeOf(f32));
            defer b_sh_up.deinit();
            var b_sh_rot = try device.allocPrivate(max_m * sh_ff * @sizeOf(f32));
            defer b_sh_rot.deinit();
            var b_sh_i8 = try device.allocPrivate(std.mem.alignForward(usize, max_m, 16) * sh_ff);
            defer b_sh_i8.deinit();
            var b_sh_sc = try device.allocPrivate(max_m * @sizeOf(f32));
            defer b_sh_sc.deinit();
            var b_sh_down = try device.allocPrivate(max_m * d * @sizeOf(f32));
            defer b_sh_down.deinit();

            const x_host = try b_x.asSliceMut(f32);
            randF(rand, x_host, 0.5);
            const hc_inj_host = try b_hc_inj.asSliceMut(f32);
            for (hc_inj_host) |*v| v.* = 0.7 + rand.float(f32) * 0.6;

            // Compute FP64 CPU reference for all 128 tokens once
            const cpu_hyper_ref = try allocator.alloc(f32, max_m * hc_count * d);
            defer allocator.free(cpu_hyper_ref);
            const g_buf = try allocator.alloc(f32, moe_ff);
            defer allocator.free(g_buf);
            const u_buf = try allocator.alloc(f32, moe_ff);
            defer allocator.free(u_buf);
            const d_buf = try allocator.alloc(f32, d);
            defer allocator.free(d_buf);
            const sg_buf = try allocator.alloc(f32, sh_ff);
            defer allocator.free(sg_buf);
            const su_buf = try allocator.alloc(f32, sh_ff);
            defer allocator.free(su_buf);

            for (0..max_m) |mi| {
                const xm = x_host[mi * d ..][0..d];
                const RItem = struct { idx: usize, val: f64 };
                var r_arr: [n_exp]RItem = undefined;
                for (0..n_exp) |e| {
                    var dot: f64 = 0.0;
                    for (0..d) |j| dot += @as(f64, router_w[e * d + j]) * @as(f64, xm[j]);
                    r_arr[e] = .{ .idx = e, .val = dot };
                }
                std.mem.sort(RItem, &r_arr, {}, struct {
                    fn gt(_: void, a: RItem, b: RItem) bool {
                        if (a.val != b.val) return a.val > b.val;
                        return a.idx < b.idx;
                    }
                }.gt);
                var sum_e: f64 = 0.0;
                var tw: [top_k]f64 = undefined;
                for (0..top_k) |k| {
                    tw[k] = @exp(r_arr[k].val - r_arr[0].val);
                    sum_e += tw[k];
                }
                for (0..top_k) |k| tw[k] /= sum_e;

                var acc: [d]f64 = @splat(0.0);
                for (0..top_k) |k| {
                    const e = r_arr[k].idx;
                    h_eg.matvecExpertF64(e, xm, g_buf);
                    h_eu.matvecExpertF64(e, xm, u_buf);
                    for (0..moe_ff) |j| {
                        const gv: f64 = g_buf[j];
                        g_buf[j] = @floatCast((gv / (1.0 + @exp(-gv))) * @as(f64, u_buf[j]));
                    }
                    h_ed.matvecExpertF64(e, g_buf, d_buf);
                    for (0..d) |j| acc[j] += tw[k] * @as(f64, d_buf[j]);
                }

                h_sg.matvecF64(xm, sg_buf);
                h_su.matvecF64(xm, su_buf);
                for (0..sh_ff) |j| {
                    const gv: f64 = sg_buf[j];
                    sg_buf[j] = @floatCast((gv / (1.0 + @exp(-gv))) * @as(f64, su_buf[j]));
                }
                h_sd.matvecF64(sg_buf, d_buf);
                var sg_dot: f64 = 0.0;
                for (0..d) |j| sg_dot += @as(f64, sh_egate_w[j]) * @as(f64, xm[j]);
                const sh_sig = 1.0 / (1.0 + @exp(-sg_dot));
                for (0..hc_count) |c| {
                    const iv: f64 = hc_inj_host[mi * hc_count + c];
                    const dst = cpu_hyper_ref[(mi * hc_count + c) * d ..][0..d];
                    for (0..d) |j| dst[j] = @floatCast(iv * (acc[j] + sh_sig * @as(f64, d_buf[j])));
                }
            }

            const bs = metal.BufferSlice.whole;
            // Test M = 1, 2, 4, 8 (dedup!) -> cos >= 0.9999
            for ([_]usize{ 1, 2, 4, 8 }) |m| {
                const hyp_slice = try b_hyper.asSliceMut(f32);
                @memset(hyp_slice[0 .. m * hc_count * d], 0.0);

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try int8_k.encodeRotateHint8B256(&enc, bs(&b_x), bs(&b_x_rot), m, d, qwen4.config.HINT8_SEED);
                    try q4_k.encodeMoeRouterProjOnly(&enc, bs(&b_x), bs(&b_router_w), bs(&b_sh_egate), bs(&b_rlogits), bs(&b_sh_gate), m, d, n_exp, top_k);
                    enc.memoryBarrier();
                    if (m == 1) {
                        try q4_k.encodeMoeRouterTopkOnly(&enc, bs(&b_rlogits), bs(&b_topk_i), bs(&b_topk_w), 1, d, n_exp, top_k);
                    } else {
                        try q4_k.encodeMoeRouterTopkDedupSmallMOnly(&enc, bs(&b_rlogits), bs(&b_topk_i), bs(&b_topk_w), bs(&b_exp_off), bs(&b_slots), m, moe_ff, n_exp, top_k);
                    }
                    try q4_k.encodeSharedSwiGluSmallMH8(&enc, bs(&b_x_rot), m_sgu.sliceWeightSlice(0), m_sgu.sliceScaleSlice(0), m_sgu.sliceWeightSlice(1), m_sgu.sliceScaleSlice(1), bs(&b_sh_act), m, sh_ff, d);
                    enc.memoryBarrier();
                    if (m == 1) {
                        try q4_k.encodeMoeGateUpSiluH8(&enc, bs(&b_x_rot), bs(&b_topk_i), m_eg.weightsSlice(), m_eg.scalesSlice(), m_eu.weightsSlice(), m_eu.scalesSlice(), bs(&b_act), 1, d, moe_ff, top_k, n_exp);
                    } else {
                        try q4_k.encodeMoeGateUpSiluDedupH8(&enc, bs(&b_x_rot), bs(&b_exp_off), bs(&b_slots), m_eg.weightsSlice(), m_eg.scalesSlice(), m_eu.weightsSlice(), m_eu.scalesSlice(), bs(&b_act), m, d, moe_ff, top_k, n_exp);
                    }
                    try int8_k.encodeRotateHint8B256(&enc, bs(&b_sh_act), bs(&b_sh_rot), m, sh_ff, qwen4.config.HINT8_SEED);
                    enc.memoryBarrier();
                    try int8_k.encodeRotateHint8B256(&enc, bs(&b_act), bs(&b_act_rot), m * top_k, moe_ff, qwen4.config.HINT8_SEED);
                    enc.memoryBarrier();
                    if (m == 1) {
                        try q4_k.encodeMoeDownInjectH8(&enc, bs(&b_act_rot), bs(&b_topk_i), bs(&b_topk_w), m_ed.weightsSlice(), m_ed.scalesSlice(), bs(&b_sh_rot), bs(&b_sh_gate), m_sd.weightsSlice(), m_sd.scalesSlice(), bs(&b_hc_inj), bs(&b_hyper), d, moe_ff, sh_ff, top_k, n_exp, hc_count);
                    } else {
                        try q4_k.encodeMoeDownInjectDedupH8(&enc, bs(&b_act_rot), bs(&b_exp_off), bs(&b_slots), bs(&b_topk_w), m_ed.weightsSlice(), m_ed.scalesSlice(), bs(&b_sh_rot), bs(&b_sh_gate), m_sd.weightsSlice(), m_sd.scalesSlice(), bs(&b_hc_inj), bs(&b_hyper), m, d, moe_ff, sh_ff, top_k, n_exp, hc_count);
                    }
                }
                _ = try cmd.commitAndWait(null, "qwen4_8_moe_smallm");

                const cos_m = cosineSimilarity(cpu_hyper_ref[0 .. m * hc_count * d], hyp_slice[0 .. m * hc_count * d]);
                if (cos_m < 0.9999) {
                    std.debug.print("\n[QWEN4-8 DEBUG] standalone M={d} cos={d:.6} diff={d:.6}\n", .{
                        m, cos_m, maxAbsDiff(cpu_hyper_ref[0 .. m * hc_count * d], hyp_slice[0 .. m * hc_count * d]),
                    });
                }
                try testing.expect(cos_m >= 0.9999);
            }

            // Test M = 128 W8A8 NAX grouped MoE (HINT8-PC) -> cos >= 0.995
            if (q4_k.has_nax and int8_k.hasW8A8Nax()) {
                const hyp_slice = try b_hyper.asSliceMut(f32);
                @memset(hyp_slice, 0.0);
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try int8_k.encodeFwhtQuantizeI8Pc(&enc, bs(&b_x), bs(&b_x_i8), bs(&b_x_sc), max_m, d, qwen4.config.HINT8_SEED);
                    try q4_k.encodeMoeRouter(&enc, bs(&b_x), bs(&b_router_w), bs(&b_sh_egate), bs(&b_rlogits), bs(&b_topk_i), bs(&b_topk_w), bs(&b_sh_gate), max_m, d, n_exp, top_k);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeBucketSort(&enc, bs(&b_topk_i), bs(&b_exp_off), bs(&b_slots), bs(&b_s2s), bs(&b_worklist), max_m, n_exp, top_k);
                    try int8_k.encodeMatmulI8W8A8PcStacked4(&enc, bs(&b_x_i8), bs(&b_x_sc), m_sgu.weightsSlice(), m_sgu.scalesSlice(), bs(&b_sh_act), bs(&b_sh_up), null, null, max_m, d, m_sgu.num_slices, m_sgu.slice_rows, m_sgu.scale_elem_offsets, false);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGatherXI8(&enc, bs(&b_x_i8), bs(&b_x_sc), bs(&b_slots), bs(&b_sx_i8), bs(&b_sx_sc), max_m, d, top_k, n_exp);
                    try int8_k.encodeSiluMulFwhtI8Pc(&enc, bs(&b_sh_act), bs(&b_sh_up), bs(&b_sh_i8), bs(&b_sh_sc), max_m, sh_ff, qwen4.config.HINT8_SEED);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedGateUpSiluW8A8Nax(&enc, bs(&b_sx_i8), bs(&b_sx_sc), bs(&b_exp_off), bs(&b_worklist), m_eg.weightsSlice(), m_eg.scalesSlice(), m_eu.weightsSlice(), m_eu.scalesSlice(), bs(&b_act), max_m, d, moe_ff, top_k, n_exp);
                    try int8_k.encodeMatmulI8W8A8Pc(&enc, bs(&b_sh_i8), bs(&b_sh_sc), m_sd.weightsSlice(), m_sd.scalesSlice(), null, bs(&b_sh_down), max_m, d, sh_ff);
                    enc.memoryBarrier();
                    try int8_k.encodeFwhtQuantizeI8Pc(&enc, bs(&b_act), bs(&b_sact_i8), bs(&b_sact_sc), max_m * top_k, moe_ff, qwen4.config.HINT8_SEED);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedDownW8A8Nax(&enc, bs(&b_sact_i8), bs(&b_sact_sc), bs(&b_exp_off), bs(&b_worklist), m_ed.weightsSlice(), m_ed.scalesSlice(), bs(&b_sdown), max_m, d, moe_ff, top_k, n_exp);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGatherReduceHcInjectF16(&enc, bs(&b_sdown), bs(&b_s2s), bs(&b_topk_w), bs(&b_sh_down), bs(&b_sh_gate), bs(&b_hc_inj), bs(&b_hyper), max_m, d, top_k, hc_count);
                }
                _ = try cmd.commitAndWait(null, "qwen4_8_moe_w8a8_nax");

                const cos_nax = cosineSimilarity(cpu_hyper_ref, hyp_slice);
                if (cos_nax < 0.995) {
                    std.debug.print("\n[QWEN4-8 DEBUG] W8A8 NAX M=128 cos={d:.6} diff={d:.6}\n", .{ cos_nax, maxAbsDiff(cpu_hyper_ref, hyp_slice) });
                }
                try testing.expect(cos_nax >= 0.995);
            }

            // Test M = 128 non-NAX HINT8-PC grouped fallback -> cos >= 0.9999
            {
                const hyp_slice = try b_hyper.asSliceMut(f32);
                @memset(hyp_slice, 0.0);
                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try int8_k.encodeRotateHint8B256(&enc, bs(&b_x), bs(&b_x_rot), max_m, d, qwen4.config.HINT8_SEED);
                    try q4_k.encodeMoeRouter(&enc, bs(&b_x), bs(&b_router_w), bs(&b_sh_egate), bs(&b_rlogits), bs(&b_topk_i), bs(&b_topk_w), bs(&b_sh_gate), max_m, d, n_exp, top_k);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeBucketSort(&enc, bs(&b_topk_i), bs(&b_exp_off), bs(&b_slots), bs(&b_s2s), bs(&b_worklist), max_m, n_exp, top_k);
                    var sh_off: usize = 0;
                    while (sh_off < max_m) : (sh_off += 8) {
                        const chunk = @min(@as(usize, 8), max_m - sh_off);
                        try q4_k.encodeSharedSwiGluSmallMH8(&enc, metal.BufferSlice.at(&b_x_rot, @intCast(sh_off * d * 4)), m_sgu.sliceWeightSlice(0), m_sgu.sliceScaleSlice(0), m_sgu.sliceWeightSlice(1), m_sgu.sliceScaleSlice(1), metal.BufferSlice.at(&b_sh_act, @intCast(sh_off * sh_ff * 4)), chunk, sh_ff, d);
                    }
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedGateUpSiluH8Fallback(&enc, bs(&b_x_rot), bs(&b_exp_off), bs(&b_slots), m_eg.weightsSlice(), m_eg.scalesSlice(), m_eu.weightsSlice(), m_eu.scalesSlice(), bs(&b_act), max_m, d, moe_ff, top_k, n_exp);
                    try int8_k.encodeRotateHint8B256(&enc, bs(&b_sh_act), bs(&b_sh_rot), max_m, sh_ff, qwen4.config.HINT8_SEED);
                    enc.memoryBarrier();
                    try int8_k.encodeRotateHint8B256(&enc, bs(&b_act), bs(&b_act_rot), max_m * top_k, moe_ff, qwen4.config.HINT8_SEED);
                    try int8_k.encodeGemvHint8PcPreRotated(&enc, bs(&b_sh_rot), m_sd.weightsSlice(), m_sd.scalesSlice(), null, bs(&b_sh_down), max_m, d, sh_ff);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGroupedDownH8Fallback(&enc, bs(&b_act_rot), bs(&b_exp_off), m_ed.weightsSlice(), m_ed.scalesSlice(), bs(&b_sdown), max_m, d, moe_ff, top_k, n_exp);
                    enc.memoryBarrier();
                    try q4_k.encodeMoeGatherReduceHcInjectF16(&enc, bs(&b_sdown), bs(&b_s2s), bs(&b_topk_w), bs(&b_sh_down), bs(&b_sh_gate), bs(&b_hc_inj), bs(&b_hyper), max_m, d, top_k, hc_count);
                }
                _ = try cmd.commitAndWait(null, "qwen4_8_moe_h8_fallback");

                const cos_fb = cosineSimilarity(cpu_hyper_ref, hyp_slice);
                if (cos_fb < 0.9999) {
                    std.debug.print("\n[QWEN4-8 DEBUG] fallback M=128 cos={d:.6} diff={d:.6}\n", .{ cos_fb, maxAbsDiff(cpu_hyper_ref, hyp_slice) });
                }
                try testing.expect(cos_fb >= 0.9999);
            }
        }

        // Part D: Full-Session End-to-End Parity for M=1, M=2, M=4, and M=8 verifyDraftTokens
        {
            var cfg = try makeTinyQwen4Config(allocator);
            defer cfg.deinit();
            var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x8888_414E);
            defer host.deinit();
            var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
            defer mw.deinit();

            var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host, 128);
            defer cpu.deinit();
            var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 128,
                .max_prefill_chunk = 32,
                .max_verify_tokens = 8,
                .kv_precision = .f32,
                .use_wy64_prefill = false,
            });
            defer gpu.deinit();

            // M=1 decode
            const cl1 = try cpu.decodeStep(5);
            const gl1 = try gpu.decodeStep(5);
            try testing.expect(cosineSimilarity(cl1, gl1) >= 0.9999);
            try testing.expectEqual(argmaxF32(cl1), argmaxF32(gl1));

            // M=2 verify (specialized dedup_m2_h8)
            const d2 = [_]u32{ 11, 22 };
            try gpu.snapshotState();
            const vl2 = try gpu.verifyDraftTokens(&d2);
            for (d2, 0..) |dt, ri| {
                const cr = try cpu.decodeStep(dt);
                const gr = vl2[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                try testing.expect(cosineSimilarity(cr, gr) >= 0.9999);
                try testing.expectEqual(argmaxF32(cr), argmaxF32(gr));
            }
            try gpu.restoreStateTo(d2.len);

            // M=4 verify (general dedup_h8)
            const d4 = [_]u32{ 33, 44, 55, 66 };
            try gpu.snapshotState();
            const vl4 = try gpu.verifyDraftTokens(&d4);
            for (d4, 0..) |dt, ri| {
                const cr = try cpu.decodeStep(dt);
                const gr = vl4[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                try testing.expect(cosineSimilarity(cr, gr) >= 0.9999);
                try testing.expectEqual(argmaxF32(cr), argmaxF32(gr));
            }
            try gpu.restoreStateTo(d4.len);

            // M=8 verify (general dedup_h8 + W8A8 NAX narrow dense layers)
            const d8 = [_]u32{ 7, 14, 21, 28, 35, 42, 49, 56 };
            try gpu.snapshotState();
            const vl8 = try gpu.verifyDraftTokens(&d8);
            for (d8, 0..) |dt, ri| {
                const cr = try cpu.decodeStep(dt);
                const gr = vl8[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                const cos8 = cosineSimilarity(cr, gr);
                if (cos8 < 0.998) {
                    std.debug.print("\n[QWEN4-8 DEBUG] full-session M=8[{d}] cos={d:.6} diff={d:.6}\n", .{ ri, cos8, maxAbsDiff(cr, gr) });
                }
                try testing.expect(cos8 >= 0.998);
                try expectArgmaxOrCloseMargin(cr, gr, 0.15);
            }
            try gpu.restoreStateTo(d8.len);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-9: M=2..8 linear-chain verify & ping-pong rollback parity vs sequential M=1 (hd128 + dk64, acc=1,3,5,8, 0 leaks)" {
    const allocator = testing.allocator;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        // Test BOTH `hd128` (production fused `qwen4_gdn_conv_step_multi_pingpong_hd128_f32` + `qwen4_gdn_commit_replay_hd128_f32`)
        // AND generic `dk=dv=64` (`qwen4_gdn_step_multi_pingpong_f32` + `qwen4_gdn_commit_replay_f32`).
        for ([_]bool{ true, false }) |use_hd128| {
            var cfg = try makeTinyQwen4Config(allocator);
            defer cfg.deinit();
            if (use_hd128) {
                cfg.linear_key_head_dim = 128;
                cfg.linear_value_head_dim = 128;
                cfg.linear_num_key_heads = 2;
                cfg.linear_num_value_heads = 4;
                cfg.head_dim = 64;
            }
            var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, if (use_hd128) 0x9999_1280 else 0x9999_0064);
            defer host.deinit();
            var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
            defer mw.deinit();

            const prompt = [_]u32{ 3, 9, 17, 25, 33, 41, 49, 57, 65, 73 };
            const verify_toks = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 88 };
            const follow_toks = [_]u32{ 19, 38, 57 };

            // Exact rollback tests across `acc in {1, 3, 5, 8}` (covering partial replay AND O(1) full-accept swap!)
            for ([_]usize{ 1, 3, 5, 8 }) |acc| {
                var spec = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 128,
                    .max_prefill_chunk = 32,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                });
                defer spec.deinit();

                var ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 128,
                    .max_prefill_chunk = 32,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                });
                defer ref.deinit();

                _ = try spec.prefill(&prompt);
                _ = try ref.prefill(&prompt);

                // Verify all M=8 tokens in one linear-chain pass
                try spec.snapshotState();
                const ver_logits = try spec.verifyDraftTokens(&verify_toks);

                // Compare every row 0..7 against sequential M=1 reference (running ref only up to `acc` after checking)
                var ref_all = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 128,
                    .max_prefill_chunk = 32,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                });
                defer ref_all.deinit();
                _ = try ref_all.prefill(&prompt);
                for (verify_toks, 0..) |vt, ri| {
                    const rlg = try ref_all.decodeStep(vt);
                    const vlg = ver_logits[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                    const cos = cosineSimilarity(rlg, vlg);
                    const diff = maxAbsDiff(rlg, vlg);
                    if (cos < 0.99995 or diff > 5e-3) {
                        std.debug.print("\n[QWEN4-9 VERIFY] hd128={} acc={d} row={d} cos={d:.6} diff={d:.6}\n", .{ use_hd128, acc, ri, cos, diff });
                    }
                    try testing.expect(cos >= 0.99995);
                    try testing.expect(diff <= 5e-3);
                    try testing.expectEqual(argmaxF32(rlg), argmaxF32(vlg));
                }

                // Roll back spec to `acc`, advance ref by `verify_toks[0..acc]` sequentially
                try spec.restoreStateTo(acc);
                for (verify_toks[0..acc]) |vt| {
                    _ = try ref.decodeStep(vt);
                }
                try testing.expectEqual(ref.pos, spec.pos);

                // Run 3 follow-up M=1 decode steps on BOTH and assert bit-tight parity!
                for (follow_toks, 0..) |ft, fi| {
                    const rlg = try ref.decodeStep(ft);
                    const slg = try spec.decodeStep(ft);
                    const cos = cosineSimilarity(rlg, slg);
                    const diff = maxAbsDiff(rlg, slg);
                    if (cos < 0.99995 or diff > 5e-3) {
                        std.debug.print("\n[QWEN4-9 FOLLOW] hd128={} acc={d} step={d} cos={d:.6} diff={d:.6}\n", .{ use_hd128, acc, fi, cos, diff });
                    }
                    try testing.expect(cos >= 0.99995);
                    try testing.expect(diff <= 5e-3);
                    try testing.expectEqual(argmaxF32(rlg), argmaxF32(slg));
                }
            }

            // Also verify M=5 partial rollback (acc=2) followed immediately by M=3 full accept (acc=3)
            // to confirm ping-pong slot alternation stays exact across consecutive multi-token cycles!
            {
                var spec = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 128,
                    .max_prefill_chunk = 32,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                });
                defer spec.deinit();
                var ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 128,
                    .max_prefill_chunk = 32,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                });
                defer ref.deinit();

                _ = try spec.prefill(&prompt);
                _ = try ref.prefill(&prompt);

                const b1 = [_]u32{ 5, 10, 15, 20, 25 };
                try spec.snapshotState();
                _ = try spec.verifyDraftTokens(&b1);
                try spec.restoreStateTo(2);
                for (b1[0..2]) |t| _ = try ref.decodeStep(t);

                const b2 = [_]u32{ 30, 35, 40 };
                try spec.snapshotState();
                const vl2 = try spec.verifyDraftTokens(&b2);
                try spec.restoreStateTo(3);
                for (b2, 0..) |t, ri| {
                    const rlg = try ref.decodeStep(t);
                    const vlg = vl2[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                    try testing.expect(cosineSimilarity(rlg, vlg) >= 0.99995);
                    try testing.expectEqual(argmaxF32(rlg), argmaxF32(vlg));
                }

                const tail_r = try ref.decodeStep(45);
                const tail_s = try spec.decodeStep(45);
                try testing.expect(cosineSimilarity(tail_r, tail_s) >= 0.99995);
                try testing.expectEqual(argmaxF32(tail_r), argmaxF32(tail_s));
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-10: Synthetic Qwen4 DFlash-2 load, HC tap capture, shared embed/lm_head, adaptive K, & serve multi-turn sync (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    // Unit-check trap-free MoE-aware DFlash-2 verify K controller (`K in 1..7`)
    {
        var ctrl = refract.serve.q4_backend.DFlash2VerifyKController{};
        try testing.expectEqual(@as(usize, 0), ctrl.currentK(0));
        try testing.expectEqual(@as(usize, 4), ctrl.currentK(7));
        // All-accepted ramps aggressively: 4 -> 6 -> 7
        ctrl.recordStep(4, 4, 7);
        try testing.expectEqual(@as(usize, 6), ctrl.currentK(7));
        ctrl.recordStep(6, 6, 7);
        try testing.expectEqual(@as(usize, 7), ctrl.currentK(7));
        try testing.expectEqual(@as(usize, 3), ctrl.currentK(3));
        // Consecutive zero-accepts cool down to K=1, then all-accepted recovers 1 -> 3 -> 5 -> 7 (zero trap!)
        ctrl.cur_k = 2;
        ctrl.recordStep(2, 0, 7);
        try testing.expectEqual(@as(usize, 2), ctrl.currentK(7));
        ctrl.recordStep(2, 0, 7);
        try testing.expectEqual(@as(usize, 1), ctrl.currentK(7));
        ctrl.recordStep(1, 1, 7);
        try testing.expectEqual(@as(usize, 3), ctrl.currentK(7));
        ctrl.recordStep(3, 3, 7);
        try testing.expectEqual(@as(usize, 5), ctrl.currentK(7));
        ctrl.recordStep(5, 5, 7);
        try testing.expectEqual(@as(usize, 7), ctrl.currentK(7));
    }

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var photon_k = try metal.PhotonKernelLib.init(&device);
        defer photon_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();
        var df_k = try qwen38.dflash2.DFlash2KernelLib.init(&device);
        defer df_k.deinit();

        var q4_cfg = try makeTinyQwen4Config(allocator);
        q4_cfg.max_position_embeddings = 512;
        defer q4_cfg.deinit();

        var q4_host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, q4_cfg, 0xDF10_4004);
        defer q4_host.deinit();

        const df_cfg = qwen38.dflash2.DFlash2Config{
            .hidden_size = q4_cfg.hidden_size,
            .intermediate_size = 512,
            .num_hidden_layers = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .vocab_size = q4_cfg.vocab_size,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .sliding_window = 64,
            .block_size = 8,
            .conv_kernel_size = 2,
            .conv_group_size = 16,
            .selector_rank = 32,
            .selector_top_k = 8,
            .mask_token_id = 125,
            .target_layer_ids = .{ 0, 2, 0, 0, 0, 0, 0, 0 },
            .num_target_taps = 2,
            .num_target_layers = q4_cfg.num_hidden_layers,
        };
        var df_host = try qwen38.dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, 0xDF10_2026);
        defer df_host.deinit();

        // Part A: Direct `Qwen4MetalSession` tap capture + shared Affine-U8-G64 embed / HINT8 lm_head + `DFlash2MetalSession`
        {
            var q4_mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &q4_host);
            defer q4_mw.deinit();
            var df_mw = try qwen38.dflash2.DFlash2MetalWeights.uploadFromHost(allocator, &device, &df_host, .i8, .private);
            defer df_mw.deinit();

            var sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &q4_mw, .{
                .max_seq = 256,
                .max_prefill_chunk = 32,
                .max_verify_tokens = 8,
                .kv_precision = .i8,
                .use_wy64_prefill = false,
            });
            defer sess.deinit();

            var df_sess = try qwen38.dflash2.DFlash2MetalSession.init(
                allocator,
                &device,
                &photon_k,
                &q38_k,
                &int8_k,
                &df_k,
                &df_mw,
                .{
                    .max_ctx_chunk = 64,
                    .allocate_logits_buffer = true,
                },
            );
            defer df_sess.deinit();

            try sess.setHiddenTapLayers(&.{ 0, 2 });
            const prompt = [_]u32{ 4, 8, 12, 16, 20, 24, 28, 32 };
            const lg_opt = try sess.prefillChunk(&prompt, true);
            try testing.expect(lg_opt != null);
            try testing.expectEqual(prompt.len, sess.tap_last_rows);

            const tap_range = sess.tappedHiddenRange(prompt.len) orelse return error.InvalidConfig;
            try df_sess.ingestTargetContextGpu(tap_range, prompt.len, false);
            try testing.expectEqual(prompt.len, df_sess.ctx_len);

            var lm_view: qwen38.gdn_metal.MetalLinearWeight = undefined;
            const target_ref = try sess.sharedDFlash2Ref(&lm_view);
            try testing.expect(target_ref.embed_tokens == .affine_u8_g64);

            const cur_tok = argmaxF32(lg_opt.?);
            const d1 = try df_sess.draftStep(cur_tok, target_ref, null, null);
            try testing.expectEqual(@as(usize, 7), d1.len);
            for (d1.slice()) |dt| try testing.expect(dt < q4_cfg.vocab_size);

            // Verify + partial rollback + fused `ingestAndDraftStep` + GPU Argmax & Split-V Top-K bit-exact parity!
            var vin: [8]u32 = undefined;
            vin[0] = cur_tok;
            @memcpy(vin[1..8], d1.slice()[0..7]);
            try sess.snapshotState();
            const vlg = try sess.verifyDraftTokens(&vin);
            const vlg_copy = try allocator.dupe(f32, vlg);
            defer allocator.free(vlg_copy);
            const ver = try refract.generation.speculative.verifyGreedy(d1.slice()[0..7], vlg_copy, q4_cfg.vocab_size);
            try sess.restoreStateTo(0);

            // GPU multi-row argmax MUST match CPU `verifyGreedy` bit-for-bit!
            try sess.snapshotState();
            const gpu_argmax = try sess.verifyDraftTokensGreedy(&vin);
            for (0..8) |r| {
                const row = vlg_copy[r * q4_cfg.vocab_size ..][0..q4_cfg.vocab_size];
                try testing.expectEqual(argmaxF32(row), gpu_argmax[r]);
            }
            try sess.restoreStateTo(0);

            // GPU Split-V Top-K + `verifySparseStochasticFromTopK` MUST match CPU `verifySparseStochastic` bit-for-bit!
            try sess.snapshotState();
            const topk_res = try sess.verifyDraftTokensTopK(&vin, 16, null);
            const sc = refract.generation.SamplingConfig{
                .mode = .stochastic,
                .temperature = 0.85,
                .top_p = 0.95,
                .top_k = 16,
                .min_p = 0.05,
                .seed = 9001,
            };
            var d_ids: [7][2]u32 = undefined;
            var d_probs: [7][2]f64 = undefined;
            var s_dists: [7]refract.generation.speculative.SparseDraftDist = undefined;
            for (0..7) |j| {
                d_ids[j] = .{ d1.slice()[j], (d1.slice()[j] + 1) % @as(u32, @intCast(q4_cfg.vocab_size)) };
                d_probs[j] = .{ 0.7, 0.3 };
                s_dists[j] = .{ .ids = &d_ids[j], .probs = &d_probs[j] };
            }
            var rng_cpu = refract.generation.SplitMix64.init(7777);
            var rng_gpu = refract.generation.SplitMix64.init(7777);
            const st_cpu = try refract.generation.speculative.verifySparseStochastic(
                allocator,
                d1.slice()[0..7],
                &s_dists,
                vlg_copy,
                q4_cfg.vocab_size,
                sc,
                &rng_cpu,
            );
            const st_gpu = try refract.generation.speculative.verifySparseStochasticFromTopK(
                allocator,
                d1.slice()[0..7],
                &s_dists,
                topk_res.ids,
                topk_res.vals,
                topk_res.flags,
                topk_res.top_k,
                topk_res.logits,
                q4_cfg.vocab_size,
                sc,
                &rng_gpu,
            );
            try testing.expectEqual(st_cpu.accepted_count, st_gpu.accepted_count);
            try testing.expectEqual(st_cpu.next_token, st_gpu.next_token);

            const consumed = 1 + ver.accepted_count;
            try sess.restoreStateTo(consumed);

            const tr_acc = sess.tappedHiddenRange(consumed) orelse return error.InvalidConfig;
            const d2 = try df_sess.ingestAndDraftStep(tr_acc, consumed, ver.next_token, target_ref, null, null);
            try testing.expectEqual(@as(usize, 7), d2.len);
            try testing.expectEqual(prompt.len + consumed, df_sess.ctx_len);
        }

        // Part B: Bundled Qwen4 `.rfrt` with embedded `DFlash-2` (`FLAG_Q4_HAS_DFLASH2`) round-trip,
        // direct load with ZERO `--dflash2-dir`, greedy bit-exact parity, stochastic + penalties, multi-turn prefix cache, & CLI parser checks!
        {
            const tmp_path = "zig-out/test-qwen4-serve-dflash2.rfrt";
            try qwen4.rfrt_io.writeHostWeightsWithDFlash2ToRfrt(allocator, dir, io, tmp_path, &q4_host, &df_host);
            defer dir.deleteFile(io, tmp_path) catch {};

            // Verify `.rfrt` header flag, embedded `dflash2.config.json`, tensor count, & direct `loadFromQ4Rfrt`
            {
                var rf = try qwen4.Q4RfrtFile.open(allocator, dir, io, tmp_path);
                defer rf.deinit();
                try testing.expect(rf.header.hasDFlash2());
                try testing.expect(rf.header.config.has_dflash2);
                try testing.expect(rf.find("dflash2.config.json") != null);
                var df_loaded = try qwen38.dflash2.DFlash2MetalWeights.loadFromQ4Rfrt(allocator, &device, &rf, .private);
                defer df_loaded.deinit();
                try testing.expectEqual(df_cfg.expectedQ4RfrtTensorCount(), df_loaded.loaded_tensor_count);
                try testing.expectEqual(df_cfg.hidden_size, df_loaded.config.hidden_size);
                try testing.expectEqualSlices(usize, df_cfg.targetLayers(), df_loaded.config.targetLayers());
            }

            // `Qwen4ServeEngine` runs `SAM + DFlash-2` cascade directly from bundled `.rfrt` with ZERO `dflash2_dir`!
            var engine = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 256,
                .prefill_chunk = 32,
                .kv_precision = .i8,
                .draft_mode = .cascade,
                .draft_k = 7,
                .dflash2_dir = null,
                .use_wy64_prefill = false,
            });
            defer engine.destroy();
            try testing.expect(engine.hasDFlash2());

            // Reference M=1 engine on the exact same bundled checkpoint (`draft_mode = .none` does NOT load DFlash-2!)
            var ref_engine = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, tmp_path, .{
                .max_context_tokens = 256,
                .prefill_chunk = 32,
                .kv_precision = .i8,
                .draft_mode = .none,
                .use_wy64_prefill = false,
            });
            defer ref_engine.destroy();
            try testing.expect(!ref_engine.hasDFlash2());

            // CLI argument validation: convert-qwen4 accepts `--dflash2-dir`, generate-qwen4 accepts ONLY `cascade|none` and rejects `--mtp` / `mtp` / `suffix` / `dflash2`!
            {
                const conv_args = [_][]const u8{ "convert-qwen4", "--source", "src_dir", "--output", "out.rfrt", "--dflash2-dir", "df_dir" };
                const conv_cmd = try refract.cli.parseArgs(&conv_args);
                try testing.expectEqualStrings("df_dir", conv_cmd.convert_qwen4.dflash2_dir.?);

                const ok_cas = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--draft-mode", "cascade" };
                const cmd_cas = try refract.cli.parseArgs(&ok_cas);
                try testing.expectEqual(qwen38.DraftMode.cascade, cmd_cas.generate_qwen4.draft_mode);

                const ok_none = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--draft-mode", "none" };
                const cmd_none = try refract.cli.parseArgs(&ok_none);
                try testing.expectEqual(qwen38.DraftMode.none, cmd_none.generate_qwen4.draft_mode);

                const bad_mtp_flag = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--mtp" };
                try testing.expectError(error.InvalidArgument, refract.cli.parseArgs(&bad_mtp_flag));

                const bad_mtp_mode = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--draft-mode", "mtp" };
                try testing.expectError(error.InvalidArgument, refract.cli.parseArgs(&bad_mtp_mode));

                const bad_suf_mode = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--draft-mode", "suffix" };
                try testing.expectError(error.InvalidArgument, refract.cli.parseArgs(&bad_suf_mode));

                const bad_df_mode = [_][]const u8{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--draft-mode", "dflash2" };
                try testing.expectError(error.InvalidArgument, refract.cli.parseArgs(&bad_df_mode));
            }

            const Sink = struct {
                alloc: std.mem.Allocator,
                toks: std.ArrayList(u32) = .empty,
                fn push(ctx: *anyopaque, tok: u32, _: ?refract.generation.TokenLogprob) anyerror!void {
                    const self: *@This() = @ptrCast(@alignCast(ctx));
                    try self.toks.append(self.alloc, tok);
                }
            };
            var cancel = std.atomic.Value(bool).init(false);
            var stop_srv = std.atomic.Value(bool).init(false);

            // Turn 1: Greedy parity (`cascade` with DFlash-2 MUST match M=1 token-for-token!)
            const p1 = [_]u32{ 5, 11, 17, 23, 29, 35, 41, 47, 53, 59 };
            var sink_df1 = Sink{ .alloc = allocator };
            defer sink_df1.toks.deinit(allocator);
            var sink_ref1 = Sink{ .alloc = allocator };
            defer sink_ref1.toks.deinit(allocator);

            const out_df1 = try engine.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_df1), .push_fn = Sink.push },
                .io = io,
            });
            _ = try ref_engine.runRequest(.{
                .prompt = &p1,
                .max_new_tokens = 12,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_ref1), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 12), out_df1.tokens_emitted);
            try testing.expectEqualSlices(u32, sink_ref1.toks.items, sink_df1.toks.items);
            try testing.expect(engine.statsSnapshot().total_spec_proposed > 0);
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

            // Turn 2: Prefix-cache hit + stochastic Leviathan verify with penalties!
            var p2: [16]u32 = undefined;
            @memcpy(p2[0..10], &p1);
            for (p2[10..], 0..) |*dst, i| dst.* = @intCast(70 + i);
            var sink_df2 = Sink{ .alloc = allocator };
            defer sink_df2.toks.deinit(allocator);
            const out_df2 = try engine.runRequest(.{
                .prompt = &p2,
                .max_new_tokens = 12,
                .sampling = .{
                    .mode = .stochastic,
                    .temperature = 0.9,
                    .top_p = 0.95,
                    .top_k = 16,
                    .presence_penalty = 1.5,
                    .seed = 4242,
                },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_df2), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 10), out_df2.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 12), out_df2.tokens_emitted);
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);

            // Turn 3: Disjoint prompt resets both main session and DFlash-2 KV ring cleanly
            const p3 = [_]u32{ 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105 };
            var sink_df3 = Sink{ .alloc = allocator };
            defer sink_df3.toks.deinit(allocator);
            const out_df3 = try engine.runRequest(.{
                .prompt = &p3,
                .max_new_tokens = 8,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&sink_df3), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 0), out_df3.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 8), out_df3.tokens_emitted);
            try testing.expectEqual(engine.session.pos, engine.dflash2_session.?.ctx_len);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-11: Prefill Acceleration Parity (BQ=4 QSA Block-Union NAX, Group-64 kv=i8 RoPE/NoPE isolation, FP16 HC, Fused MoE FWHT-i8, Overlapped PLE, 0 leaks)" {
    const allocator = testing.allocator;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();

        // Part A: Group-64 kv=i8 RoPE [0..63] vs NoPE [64..255] dynamic-range isolation (head_dim=256, GQA=8, BQ=4)
        {
            const seq_len: usize = 32;
            const padded_seq: usize = 32;
            const n_heads: usize = 16;
            const n_kv: usize = 2;
            const hd: usize = 256;
            const n_groups: usize = hd / 64;

            var prng = std.Random.DefaultPrng.init(0x6464_0256);
            const rand = prng.random();

            var b_q = try device.allocShared(seq_len * n_heads * hd * @sizeOf(f32));
            defer b_q.deinit();
            var b_k = try device.allocShared(seq_len * n_kv * hd * @sizeOf(f32));
            defer b_k.deinit();
            var b_v = try device.allocShared(seq_len * n_kv * hd * @sizeOf(f32));
            defer b_v.deinit();
            var b_kc = try device.allocPrivate(n_kv * padded_seq * hd);
            defer b_kc.deinit();
            var b_vc = try device.allocPrivate(n_kv * padded_seq * hd);
            defer b_vc.deinit();
            var b_ks = try device.allocPrivate(n_kv * padded_seq * n_groups * @sizeOf(f16));
            defer b_ks.deinit();
            var b_vs = try device.allocPrivate(n_kv * padded_seq * n_groups * @sizeOf(f16));
            defer b_vs.deinit();
            var b_out_prefill = try device.allocShared(seq_len * n_heads * hd * @sizeOf(f32));
            defer b_out_prefill.deinit();
            var b_out_splitk = try device.allocShared(seq_len * n_heads * hd * @sizeOf(f32));
            defer b_out_splitk.deinit();
            var b_pout = try device.allocPrivate(seq_len * 4 * n_heads * hd * @sizeOf(f32));
            defer b_pout.deinit();
            var b_pml = try device.allocPrivate(seq_len * 4 * n_heads * 2 * @sizeOf(f32));
            defer b_pml.deinit();

            const q_h = try b_q.asSliceMut(f32);
            const k_h = try b_k.asSliceMut(f32);
            const v_h = try b_v.asSliceMut(f32);
            for (0..seq_len) |t| {
                for (0..n_heads) |h| {
                    for (0..hd) |d| {
                        // Weight RoPE [0..63] heavily in Q and make NoPE [64..255] tiny in Q while huge in K/V!
                        const amp: f32 = if (d < 64) 1.5 else 0.01;
                        q_h[(t * n_heads + h) * hd + d] = (rand.float(f32) * 2.0 - 1.0) * amp;
                    }
                }
                for (0..n_kv) |h| {
                    for (0..hd) |d| {
                        // 100x larger amplitude in NoPE [64..255] than RoPE [0..63]!
                        // A single 256-dim scale would destroy RoPE [0..63]; Group-64 isolates it cleanly!
                        const amp: f32 = if (d < 64) 0.1 else 25.0;
                        k_h[(t * n_kv + h) * hd + d] = (rand.float(f32) * 2.0 - 1.0) * amp;
                        v_h[(t * n_kv + h) * hd + d] = (rand.float(f32) * 2.0 - 1.0) * amp;
                    }
                }
            }

            // FP64 CPU reference causal SDPA
            const ref_out = try allocator.alloc(f32, seq_len * n_heads * hd);
            defer allocator.free(ref_out);
            const scale: f64 = 1.0 / @sqrt(@as(f64, hd));
            const gqa = n_heads / n_kv;
            for (0..seq_len) |qi| {
                for (0..n_heads) |h| {
                    const kvh = h / gqa;
                    var scores: [seq_len]f64 = undefined;
                    var max_s: f64 = -std.math.inf(f64);
                    for (0..qi + 1) |ki| {
                        var dot: f64 = 0.0;
                        for (0..hd) |d| {
                            dot += @as(f64, q_h[(qi * n_heads + h) * hd + d]) * @as(f64, k_h[(ki * n_kv + kvh) * hd + d]);
                        }
                        scores[ki] = dot * scale;
                        if (scores[ki] > max_s) max_s = scores[ki];
                    }
                    var sum_e: f64 = 0.0;
                    for (0..qi + 1) |ki| {
                        scores[ki] = @exp(scores[ki] - max_s);
                        sum_e += scores[ki];
                    }
                    for (0..hd) |d| {
                        var acc: f64 = 0.0;
                        for (0..qi + 1) |ki| {
                            acc += (scores[ki] / sum_e) * @as(f64, v_h[(ki * n_kv + kvh) * hd + d]);
                        }
                        ref_out[(qi * n_heads + h) * hd + d] = @floatCast(acc);
                    }
                }
            }

            const bs = metal.BufferSlice.whole;
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeQsaKvWriteI8G64(&enc, bs(&b_k), bs(&b_v), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), seq_len, n_kv, hd, 0, padded_seq);
                enc.memoryBarrier();
                const bq = qwen4.Qwen4KernelLib.qsaBatchedQFactor(n_heads, n_kv);
                try testing.expectEqual(@as(usize, 4), bq);
                if (q4_k.canUseQsaSdpaDensePrefillGqaNax(n_heads, n_kv, hd, true)) {
                    try q4_k.encodeQsaSdpaDensePrefillGqaNax(&enc, bs(&b_q), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_out_prefill), seq_len, seq_len, n_heads, n_kv, hd, 0, padded_seq, bq);
                }
                try q4_k.encodeQsaSdpaDenseSplitKI8(&enc, bs(&b_q), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_pout), bs(&b_pml), bs(&b_out_splitk), seq_len, seq_len, n_heads, n_kv, hd, 0, padded_seq, 4);
            }
            _ = try cmd.commitAndWait(null, "qwen4_11_g64_kv_iso");

            const splitk_out = try b_out_splitk.asSliceConst(f32);
            const cos_sk = cosineSimilarity(ref_out, splitk_out);
            try testing.expect(cos_sk >= 0.999);
            // Verify specifically RoPE [0..63] dims were NOT crushed by 250x larger NoPE [64..255]!
            var rope_ref: [seq_len * n_heads * 64]f32 = undefined;
            var rope_got: [seq_len * n_heads * 64]f32 = undefined;
            var ri: usize = 0;
            for (0..seq_len * n_heads) |row| {
                for (0..64) |d| {
                    rope_ref[ri] = ref_out[row * hd + d];
                    rope_got[ri] = splitk_out[row * hd + d];
                    ri += 1;
                }
            }
            try testing.expect(cosineSimilarity(&rope_ref, &rope_got) >= 0.999);
            if (q4_k.canUseQsaSdpaDensePrefillGqaNax(n_heads, n_kv, hd, true)) {
                const pre_out = try b_out_prefill.asSliceConst(f32);
                try testing.expect(cosineSimilarity(ref_out, pre_out) >= 0.999);
            }
        }

        // Part B: Full-Session Prefill Parity with Production QSA Geometry (head_dim=256, GQA=8 -> BQ=4,
        // hd128 GDN, moe_ff=512 -> 2x256 fused FWHT-i8, FP16 4-stream HC on chunk 0 M=64, sparse BQ=4 on chunk 1 M=32,
        // AND prefillChunkOverlapped async PLE parity!)
        {
            const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 4, 4);
            var cfg = qwen4.Qwen4Config{
                .allocator = allocator,
                .vocab_size = 128,
                .hidden_size = 512,
                .num_hidden_layers = 4,
                .rms_norm_eps = 1e-6,
                .tie_word_embeddings = false,
                .max_position_embeddings = 512,
                .bos_token_id = 126,
                .eos_token_id = 126,
                .stop_token_ids = .{ 127, 126, 0, 0 },
                .stop_token_count = 2,
                .num_attention_heads = 16,
                .num_key_value_heads = 2,
                .head_dim = 256,
                .rope_theta = 10_000_000.0,
                .partial_rotary_factor = 0.25,
                .mrope_interleaved = true,
                .mrope_section = .{ 11, 11, 10 },
                .indexer_n_heads = 4,
                .indexer_kv_heads = 1,
                .indexer_head_dim = 64,
                .indexer_compress_ratio = 4,
                .indexer_budget = 16,
                .linear_num_key_heads = 2,
                .linear_num_value_heads = 4,
                .linear_key_head_dim = 128,
                .linear_value_head_dim = 128,
                .linear_conv_kernel_dim = 4,
                .output_gate_type = .sigmoid,
                .full_attention_interval = 4,
                .layer_types = lts,
                .num_experts = 16,
                .num_experts_per_tok = 4,
                .moe_intermediate_size = 512,
                .shared_expert_intermediate_size = 512,
                .hc_count = 4,
                .hc_lowrank = 256,
                .has_ple = true,
                .ple_layer_idx = 1,
                .ple_embed_dim = 512,
                .ple_conv_kernel_size = 4,
                .ngram_size = 3,
                .heads_per_ngram = 2,
                .ngram_vocab_size_base = 64,
                .ple_seed = 1234,
            };
            defer cfg.deinit();

            var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x1111_0256);
            defer host.deinit();
            var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
            defer mw.deinit();

            var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host, 256);
            defer cpu.deinit();

            var prompt: [96]u32 = undefined;
            for (&prompt, 0..) |*p, i| p.* = @intCast((i * 17 + 3) % 115);
            const cpu_logits = try cpu.prefill(&prompt);

            for ([_]metal.KvPrecision{ .i8, .f32 }) |kv_prec| {
                var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 256,
                    .max_prefill_chunk = 64, // chunk 0 = 64 (FP16 HC + dense/sparse BQ=4), chunk 1 = 32 (sparse BQ=4!)
                    .max_verify_tokens = 8,
                    .kv_precision = kv_prec,
                    .use_wy64_prefill = true,
                });
                defer gpu.deinit();

                const gpu_logits = try gpu.prefill(&prompt);
                const cos_p = cosineSimilarity(cpu_logits, gpu_logits);
                if (cos_p < 0.995) {
                    std.debug.print("\n[QWEN4-11 DEBUG] kv={s} prefill96 cos={d:.6} diff={d:.6}\n", .{ @tagName(kv_prec), cos_p, maxAbsDiff(cpu_logits, gpu_logits) });
                }
                try testing.expect(cos_p >= 0.995);
                try expectArgmaxOrCloseMargin(cpu_logits, gpu_logits, 0.15);

                // Verify `prefillChunkOverlapped` matches `prefill` bit-for-bit!
                if (kv_prec == .i8) {
                    const gpu_copy = try allocator.dupe(f32, gpu_logits);
                    defer allocator.free(gpu_copy);

                    try gpu.reset();
                    _ = try gpu.prefillChunkOverlapped(prompt[0..64], false, false, prompt[64..96]);
                    const ov_logits = (try gpu.prefillChunkOverlapped(prompt[64..96], true, true, null)).?;
                    try testing.expect(cosineSimilarity(gpu_copy, ov_logits) >= 0.999999);
                    try testing.expectEqual(argmaxF32(gpu_copy), argmaxF32(ov_logits));
                }
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-12: Part B M=1,2,3,4,5,8 Verify Cliff Fix Parity & Ping-Pong Rollback (hd128 GDN + 32-lane Parallel Dedup + Small-M SwiGLU, 0 leaks)" {
    const allocator = testing.allocator;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        // Use hd128 GDN + 16 experts / top_k=8 (up to 64 pairs at M=8!) + moe_ff=512 + d=512
        const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 4, 4);
        var cfg = qwen4.Qwen4Config{
            .allocator = allocator,
            .vocab_size = 128,
            .hidden_size = 512,
            .num_hidden_layers = 4,
            .rms_norm_eps = 1e-6,
            .tie_word_embeddings = false,
            .max_position_embeddings = 256,
            .bos_token_id = 126,
            .eos_token_id = 126,
            .stop_token_ids = .{ 127, 126, 0, 0 },
            .stop_token_count = 2,
            .num_attention_heads = 8,
            .num_key_value_heads = 2,
            .head_dim = 128,
            .rope_theta = 10_000_000.0,
            .partial_rotary_factor = 0.25,
            .mrope_interleaved = true,
            .mrope_section = .{ 6, 5, 5 },
            .indexer_n_heads = 2,
            .indexer_kv_heads = 1,
            .indexer_head_dim = 64,
            .indexer_compress_ratio = 4,
            .indexer_budget = 16,
            .linear_num_key_heads = 2,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .output_gate_type = .sigmoid,
            .full_attention_interval = 4,
            .layer_types = lts,
            .num_experts = 16,
            .num_experts_per_tok = 8,
            .moe_intermediate_size = 512,
            .shared_expert_intermediate_size = 512,
            .hc_count = 4,
            .hc_lowrank = 256,
            .has_ple = true,
            .ple_layer_idx = 1,
            .ple_embed_dim = 512,
            .ple_conv_kernel_size = 4,
            .ngram_size = 3,
            .heads_per_ngram = 2,
            .ngram_vocab_size_base = 64,
            .ple_seed = 1234,
        };
        defer cfg.deinit();

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x1212_3458);
        defer host.deinit();
        var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
        defer mw.deinit();

        var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host, 256);
        defer cpu.deinit();
        var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .max_prefill_chunk = 32,
            .max_verify_tokens = 8,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer gpu.deinit();

        // Dedicated per-M exact parity vs CPU oracle for M = 1, 2, 3, 4, 5, 8 (fresh warmup per M so zero drift!)
        const all_toks = [_]u32{ 7, 14, 21, 28, 35, 42, 49, 56 };
        for ([_]usize{ 1, 2, 3, 4, 5, 8 }) |m| {
            cpu.reset();
            try gpu.reset();
            for ([_]u32{ 4, 9, 15, 22 }) |t| {
                _ = try cpu.decodeStep(t);
                _ = try gpu.decodeStep(t);
            }
            const batch = all_toks[0..m];
            const small_m_limit = metal.int8_kernels.Int8KernelLib.hint8_small_m_route_max;
            const min_cos: f64 = if (m <= small_m_limit) 0.9999 else 0.995;

            try gpu.snapshotState();
            const vl = try gpu.verifyDraftTokens(batch);
            for (batch, 0..) |bt, ri| {
                const cr = try cpu.decodeStep(bt);
                const gr = vl[ri * cfg.vocab_size ..][0..cfg.vocab_size];
                const cos = cosineSimilarity(cr, gr);
                if (cos < min_cos) {
                    std.debug.print("\n[QWEN4-12 DEBUG] M={d} row={d} cos={d:.6} diff={d:.6}\n", .{ m, ri, cos, maxAbsDiff(cr, gr) });
                }
                try testing.expect(cos >= min_cos);
                if (m <= small_m_limit) {
                    try testing.expectEqual(argmaxF32(cr), argmaxF32(gr));
                } else {
                    try expectArgmaxOrCloseMargin(cr, gr, 0.15);
                }
            }
            // Partial rollback to `acc = @max(1, m - 1)` and verify follow-up decode!
            const acc = @max(@as(usize, 1), m - 1);
            try gpu.restoreStateTo(acc);
            cpu.reset();
            for ([_]u32{ 4, 9, 15, 22 }) |t| _ = try cpu.decodeStep(t);
            for (batch[0..acc]) |t| _ = try cpu.decodeStep(t);
            const cl_post = try cpu.decodeStep(63);
            const gl_post = try gpu.decodeStep(63);
            const cos_post = cosineSimilarity(cl_post, gl_post);
            try testing.expect(cos_post >= min_cos);
            if (m <= small_m_limit) try testing.expectEqual(argmaxF32(cl_post), argmaxF32(gl_post));
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-13: 2-deep async pipelined multi-chunk prefill parity vs single-chunk (0 leaks)" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0xA51C_0013);
        defer host.deinit();
        var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
        defer mw.deinit();

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        var single = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 128,
            .max_prefill_chunk = 64,
            .max_verify_tokens = 8,
            .kv_precision = .i8,
            .use_wy64_prefill = false,
        });
        defer single.deinit();

        var chunked = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 128,
            .max_prefill_chunk = 8,
            .max_verify_tokens = 8,
            .kv_precision = .i8,
            .use_wy64_prefill = false,
        });
        defer chunked.deinit();

        var sync_chunked = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 128,
            .max_prefill_chunk = 8,
            .max_verify_tokens = 8,
            .kv_precision = .i8,
            .use_wy64_prefill = false,
        });
        defer sync_chunked.deinit();

        // 36 tokens = 5 chunks (4 async + 1 final sync of len 4 <= 8!) exercising double-buffered tok_bufs + ple_emb_bufs!
        var prompt: [36]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = @intCast((i * 13 + 5) % cfg.vocab_size);

        const lg_single = try single.prefill(&prompt);
        const lg_chunked = try chunked.prefill(&prompt);

        // Synchronous chunk-by-chunk reference with identical chunk boundaries (8,8,8,8,4): must be bit-exact!
        var lg_sync: []const f32 = &.{};
        var off: usize = 0;
        while (off < prompt.len) {
            const take = @min(@as(usize, 8), prompt.len - off);
            const is_last = (off + take == prompt.len);
            if (try sync_chunked.prefillChunk(prompt[off .. off + take], is_last)) |lg| {
                lg_sync = lg;
            }
            off += take;
        }

        try testing.expectEqual(sync_chunked.pos, chunked.pos);
        try testing.expect(cosineSimilarity(lg_sync, lg_chunked) >= 0.999999);
        try testing.expect(maxAbsDiff(lg_sync, lg_chunked) <= 1e-5);
        try testing.expectEqual(argmaxF32(lg_sync), argmaxF32(lg_chunked));

        // Single-chunk W8A8 NAX (36) vs chunked FP32 (8) parity
        try testing.expectEqual(single.pos, chunked.pos);
        try testing.expect(cosineSimilarity(lg_single, lg_chunked) >= 0.995);

        // Follow-up decode step must match sync chunked bit-tightly (verifying PLE & GDN state across async chunk boundaries)
        const d_sync = try sync_chunked.decodeStep(42);
        const d_chunked = try chunked.decodeStep(42);
        try testing.expect(cosineSimilarity(d_sync, d_chunked) >= 0.999999);
        try testing.expect(maxAbsDiff(d_sync, d_chunked) <= 1e-5);
        try testing.expectEqual(argmaxF32(d_sync), argmaxF32(d_chunked));
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-14: Single-encoder BlitEncoder batching, DEFAULT_PREFILL_CHUNK=4096, and 3-CB PLE overlap parity (ple_layer_idx=1 & 0, 0 leaks)" {
    const allocator = testing.allocator;
    try testing.expectEqual(@as(usize, 4096), qwen4.session.DEFAULT_PREFILL_CHUNK);

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    // 1. Single-encoder BlitEncoder batching across 61 buffers (matches 30 GDN conv + 30 SSM + 1 PLE conv)
    {
        const n_bufs: usize = 61;
        const elem_count: usize = 256;
        const byte_len: usize = elem_count * @sizeOf(u32);
        var srcs: [n_bufs]metal.Buffer = undefined;
        var dsts: [n_bufs]metal.Buffer = undefined;
        var built: usize = 0;
        defer {
            for (0..built) |i| {
                dsts[i].deinit();
                srcs[i].deinit();
            }
        }
        for (0..n_bufs) |i| {
            srcs[i] = try device.allocShared(byte_len);
            errdefer srcs[i].deinit();
            dsts[i] = try device.allocShared(byte_len);
            built += 1;
            const s = try srcs[i].asSliceMut(u32);
            const d = try dsts[i].asSliceMut(u32);
            for (0..elem_count) |j| {
                s[j] = @intCast((i + 1) * 1009 + j * 17);
                d[j] = 0;
            }
        }

        var cmd = try device.beginCommandBuffer();
        defer cmd.deinit();
        {
            var blit = try cmd.beginBlitEncoder();
            errdefer blit.end();
            for (0..n_bufs) |i| {
                try blit.copy(&srcs[i], 0, &dsts[i], 0, byte_len);
            }
            blit.end();
        }
        _ = try cmd.commitAndWait(null, "test_single_encoder_blit_61");

        for (0..n_bufs) |i| {
            const s = try srcs[i].asSliceConst(u32);
            const d = try dsts[i].asSliceConst(u32);
            try testing.expectEqualSlices(u32, s, d);
        }
    }

    // 2. 8-layer Qwen4 (`num_hidden_layers > 6`) verifying 3-CB decode/greedy/verify + CB1 PLE overlap
    //    for `ple_layer_idx = 1` AND non-overlapped fallback for `ple_layer_idx = 0`, plus `max_prefill_chunk = 4096`.
    const ple_indices = [_]usize{ 1, 0 };
    for (ple_indices) |ple_idx| {
        const lts = try qwen4.config.buildPeriodicLayerTypes(allocator, 8, 4);
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        allocator.free(cfg.layer_types);
        cfg.num_hidden_layers = 8;
        cfg.layer_types = lts;
        cfg.ple_layer_idx = ple_idx;
        cfg.has_vision = false;
        defer cfg.deinit();

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0xCB14_0001 + @as(u64, ple_idx));
        defer host.deinit();
        var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
        defer mw.deinit();

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        var cpu_sess = try qwen4.Qwen4CpuSession.init(allocator, &host, 64);
        defer cpu_sess.deinit();

        // Exercise default `max_prefill_chunk = DEFAULT_PREFILL_CHUNK (4096)` + tap buffer allocation on ple_idx=1.
        var gpu_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 64,
            .max_prefill_chunk = if (ple_idx == 1) qwen4.session.DEFAULT_PREFILL_CHUNK else 64,
            .max_verify_tokens = 8,
            .kv_precision = .f32,
            .use_wy64_prefill = false,
        });
        defer gpu_sess.deinit();
        if (ple_idx == 1) {
            try gpu_sess.setHiddenTapLayers(&.{ 1, 3, 5, 7 });
        }

        const prompt = [_]u32{ 5, 19, 42, 7, 101, 33, 64, 12 };
        const cpu_p = try cpu_sess.prefill(&prompt);
        const gpu_p = try gpu_sess.prefill(&prompt);
        try testing.expect(cosineSimilarity(cpu_p, gpu_p) >= 0.9999);
        try testing.expectEqual(argmaxF32(cpu_p), argmaxF32(gpu_p));

        // M=1 `decodeStep` (3-CB with overlapped PLE when `ple_idx == 1`)
        const cpu_d1 = try cpu_sess.decodeStep(23);
        const gpu_d1 = try gpu_sess.decodeStep(23);
        try testing.expect(cosineSimilarity(cpu_d1, gpu_d1) >= 0.9999);
        try testing.expectEqual(argmaxF32(cpu_d1), argmaxF32(gpu_d1));

        // M=1 `decodeStepGreedy` (3-CB greedy path with overlapped PLE when `ple_idx == 1`)
        const cpu_d2 = try cpu_sess.decodeStep(77);
        const gpu_g2 = try gpu_sess.decodeStepGreedy(77);
        try testing.expectEqual(argmaxF32(cpu_d2), gpu_g2);

        // M=4 `verifyDraftTokens` -> partial accept `restoreStateTo(2)` -> follow-up `decodeStep`
        // (exercises deferred GDN/PLE pending replay inside CB1 + overlapped PLE lookup!)
        const verify_toks = [_]u32{ 11, 29, 88, 3 };
        try gpu_sess.snapshotState();
        const gpu_v = try gpu_sess.verifyDraftTokens(&verify_toks);
        const v_size = cfg.vocab_size;
        for (verify_toks[0..2], 0..) |vt, vi| {
            const cpu_vi = try cpu_sess.decodeStep(vt);
            const gpu_vi = gpu_v[vi * v_size ..][0..v_size];
            try testing.expect(cosineSimilarity(cpu_vi, gpu_vi) >= 0.9999);
            try testing.expectEqual(argmaxF32(cpu_vi), argmaxF32(gpu_vi));
        }
        try gpu_sess.restoreStateTo(2);

        const cpu_after = try cpu_sess.decodeStep(51);
        const gpu_after = try gpu_sess.decodeStep(51);
        try testing.expect(cosineSimilarity(cpu_after, gpu_after) >= 0.9999);
        try testing.expectEqual(argmaxF32(cpu_after), argmaxF32(gpu_after));

        // Prefix checkpoint save/restore via single-encoder BlitEncoder
        try gpu_sess.savePrefixCheckpoint(0);
        _ = try gpu_sess.decodeStep(90);
        try gpu_sess.restorePrefixCheckpoint(0);
        const cpu_post_ckpt = try cpu_sess.decodeStep(63);
        const gpu_post_ckpt = try gpu_sess.decodeStep(63);
        try testing.expect(cosineSimilarity(cpu_post_ckpt, gpu_post_ckpt) >= 0.9999);
        try testing.expectEqual(argmaxF32(cpu_post_ckpt), argmaxF32(gpu_post_ckpt));
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-15: W8A8 NAX canonical dequant & MoE sA staging exact kernel parity (0 leaks)" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;
    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        const bs = metal.BufferSlice.whole;
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();
        if (!int8_k.hasW8A8LayoutS() or !int8_k.hasW8A8Narrow()) return;

        // 1. Exact kernel-level parity for Layout-S (interior + boundary) and Narrow (16x32 & 16x64)
        // against exact W8A8 CPU integer dot-product oracle (<= 1e-4).
        const parity_shapes = [_]struct { m: usize, n: usize, k: usize, bias: bool }{
            .{ .m = 64, .n = 128, .k = 512, .bias = true },
            .{ .m = 77, .n = 141, .k = 768, .bias = true },
            .{ .m = 3, .n = 259, .k = 2048, .bias = true },
            .{ .m = 4, .n = 259, .k = 2048, .bias = true },
            .{ .m = 7, .n = 128, .k = 512, .bias = false },
        };
        for (parity_shapes, 0..) |sh, si| {
            const xi = try allocator.alloc(i8, sh.m * sh.k);
            defer allocator.free(xi);
            const xs = try allocator.alloc(f32, (sh.k / 256) * sh.m);
            defer allocator.free(xs);
            const wi = try allocator.alloc(i8, sh.n * sh.k);
            defer allocator.free(wi);
            const ws = try allocator.alloc(f32, (sh.k / 256) * sh.n);
            defer allocator.free(ws);
            const bias = try allocator.alloc(f32, sh.n);
            defer allocator.free(bias);
            const ref = try allocator.alloc(f32, sh.m * sh.n);
            defer allocator.free(ref);
            const got = try allocator.alloc(f32, sh.m * sh.n);
            defer allocator.free(got);

            var rng = std.Random.DefaultPrng.init(0x9415_0001 + si);
            const rand = rng.random();
            for (xi) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (wi) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (xs) |*v| v.* = rand.float(f32) * 0.05 + 0.001;
            for (ws) |*v| v.* = rand.float(f32) * 0.05 + 0.001;
            for (bias) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;

            const nblk = sh.k / 256;
            for (0..sh.m) |r| {
                for (0..sh.n) |c| {
                    var sum: f64 = if (sh.bias) bias[c] else 0.0;
                    for (0..nblk) |g| {
                        var dot: i64 = 0;
                        for (0..256) |kk| {
                            dot += @as(i64, xi[r * sh.k + g * 256 + kk]) * @as(i64, wi[c * sh.k + g * 256 + kk]);
                        }
                        sum += @as(f64, @floatFromInt(dot)) * @as(f64, xs[g * sh.m + r]) * @as(f64, ws[g * sh.n + c]);
                    }
                    ref[r * sh.n + c] = @floatCast(sum);
                }
            }

            var b_xi = try device.allocShared(xi.len);
            defer b_xi.deinit();
            try b_xi.writeSlice(i8, xi);
            var b_xs = try device.allocShared(xs.len * 4);
            defer b_xs.deinit();
            try b_xs.writeSlice(f32, xs);
            var b_wi = try device.allocShared(wi.len);
            defer b_wi.deinit();
            try b_wi.writeSlice(i8, wi);
            var b_ws = try device.allocShared(ws.len * 4);
            defer b_ws.deinit();
            try b_ws.writeSlice(f32, ws);
            var b_bias = try device.allocShared(bias.len * 4);
            defer b_bias.deinit();
            try b_bias.writeSlice(f32, bias);
            var b_out = try device.allocShared(sh.m * sh.n * 4);
            defer b_out.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                const b_opt: ?metal.BufferSlice = if (sh.bias) bs(&b_bias) else null;
                try int8_k.encodeMatmulI8W8A8HadamardB256(&enc, bs(&b_xi), bs(&b_xs), bs(&b_wi), bs(&b_ws), b_opt, bs(&b_out), sh.m, sh.n, sh.k);
            }
            _ = try cmd.commitAndWait(null, "qwen4_15_dense_parity");
            try b_out.readSlice(f32, got);

            try testing.expect(maxAbsDiff(ref, got) <= 1e-4);

            // 1b. Exact kernel-level parity for HINT8-PC (`encodeMatmulI8W8A8Pc`: Layout-S & Narrow 16x32)
            const xs_pc = xs[0..sh.m];
            const ws_pc = ws[0..sh.n];
            for (0..sh.m) |r| {
                for (0..sh.n) |c| {
                    var dot: i64 = 0;
                    for (0..sh.k) |kk| {
                        dot += @as(i64, xi[r * sh.k + kk]) * @as(i64, wi[c * sh.k + kk]);
                    }
                    const base: f64 = if (sh.bias) bias[c] else 0.0;
                    ref[r * sh.n + c] = @floatCast(base + @as(f64, @floatFromInt(dot)) * @as(f64, xs_pc[r]) * @as(f64, ws_pc[c]));
                }
            }
            var cmd_pc = try device.beginCommandBuffer();
            defer cmd_pc.deinit();
            {
                var enc = try cmd_pc.beginComputeEncoder();
                defer enc.end();
                const b_opt: ?metal.BufferSlice = if (sh.bias) bs(&b_bias) else null;
                try int8_k.encodeMatmulI8W8A8Pc(&enc, bs(&b_xi), bs(&b_xs), bs(&b_wi), bs(&b_ws), b_opt, bs(&b_out), sh.m, sh.n, sh.k);
            }
            _ = try cmd_pc.commitAndWait(null, "qwen4_15_dense_pc_parity");
            try b_out.readSlice(f32, got);
            try testing.expect(maxAbsDiff(ref, got) <= 1e-4);
        }

        // 1c. Exact kernel-level parity for HINT8-PC Stacked4 (`encodeMatmulI8W8A8PcStacked4`)
        // including Narrow Split-K (`m = 58`, non-multiple-of-32 `total_n`, `k = 256` & `k = 512`) and Layout-S (`m = 70`).
        for ([_]struct { m: usize, k: usize }{
            .{ .m = 11, .k = 256 },
            .{ .m = 58, .k = 256 },
            .{ .m = 58, .k = 512 },
            .{ .m = 70, .k = 256 },
        }) |st| {
            const slice_rows = [4]usize{ 128, 64, 4, 4 };
            const total_n: usize = 128 + 64 + 4 + 4;
            const scale_offs = [4]usize{ 0, 128, 192, 256 };
            const xi = try allocator.alloc(i8, (st.m + 16) * st.k);
            defer allocator.free(xi);
            @memset(xi, 0);
            const xs = try allocator.alloc(f32, st.m);
            defer allocator.free(xs);
            const ws_mat = try allocator.alloc(i8, total_n * st.k);
            defer allocator.free(ws_mat);
            const ss = try allocator.alloc(f32, 320);
            defer allocator.free(ss);
            @memset(ss, 0);

            var rng = std.Random.DefaultPrng.init(0x9415_574C + st.m + st.k);
            const rand = rng.random();
            for (xi[0 .. st.m * st.k]) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (ws_mat) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (xs) |*v| v.* = rand.float(f32) * 0.05 + 0.001;
            for (ss) |*v| v.* = rand.float(f32) * 0.05 + 0.001;

            var b_xi = try device.allocShared(xi.len);
            defer b_xi.deinit();
            try b_xi.writeSlice(i8, xi);
            var b_xs = try device.allocShared(xs.len * 4);
            defer b_xs.deinit();
            try b_xs.writeSlice(f32, xs);
            var b_w = try device.allocShared(ws_mat.len);
            defer b_w.deinit();
            try b_w.writeSlice(i8, ws_mat);
            var b_s = try device.allocShared(ss.len * 4);
            defer b_s.deinit();
            try b_s.writeSlice(f32, ss);
            var b_o0 = try device.allocShared(st.m * slice_rows[0] * 4);
            defer b_o0.deinit();
            var b_o1 = try device.allocShared(st.m * slice_rows[1] * 4);
            defer b_o1.deinit();
            var b_o2 = try device.allocShared(st.m * slice_rows[2] * 4);
            defer b_o2.deinit();
            var b_o3 = try device.allocShared(st.m * slice_rows[3] * 4);
            defer b_o3.deinit();

            var cmd_st = try device.beginCommandBuffer();
            defer cmd_st.deinit();
            {
                var enc = try cmd_st.beginComputeEncoder();
                defer enc.end();
                try int8_k.encodeMatmulI8W8A8PcStacked4(
                    &enc,
                    bs(&b_xi),
                    bs(&b_xs),
                    bs(&b_w),
                    bs(&b_s),
                    bs(&b_o0),
                    bs(&b_o1),
                    bs(&b_o2),
                    bs(&b_o3),
                    st.m,
                    st.k,
                    4,
                    slice_rows,
                    scale_offs,
                    false,
                );
            }
            _ = try cmd_st.commitAndWait(null, "qwen4_15_stacked4_pc");

            const outs = [4][]const f32{
                try b_o0.asSliceConst(f32),
                try b_o1.asSliceConst(f32),
                try b_o2.asSliceConst(f32),
                try b_o3.asSliceConst(f32),
            };
            var row_base: usize = 0;
            for (0..4) |si| {
                const sn = slice_rows[si];
                const ref_s = try allocator.alloc(f32, st.m * sn);
                defer allocator.free(ref_s);
                for (0..st.m) |r| {
                    for (0..sn) |c| {
                        var dot: i64 = 0;
                        for (0..st.k) |kk| {
                            dot += @as(i64, xi[r * st.k + kk]) * @as(i64, ws_mat[(row_base + c) * st.k + kk]);
                        }
                        ref_s[r * sn + c] = @floatCast(@as(f64, @floatFromInt(dot)) * @as(f64, xs[r]) * @as(f64, ss[scale_offs[si] + c]));
                    }
                }
                const diff = maxAbsDiff(ref_s, outs[si]);
                if (diff > 1e-4) {
                    std.debug.print("QWEN4-15 stacked4 mismatch m={} k={} si={} maxAbsDiff={e:.3}\n", .{ st.m, st.k, si, diff });
                }
                try testing.expect(diff <= 1e-4);
                row_base += sn;
            }
        }

        // 2. Exact kernel-level parity for MoE grouped Down W8A8 NAX HINT8-PC (double-buffered TG sA staging +
        // canonical dequant + half4 epilogue), covering both full 32-row interior and partial tail tiles!
        {
            const m_tok: usize = 17;
            const top_k: usize = 4;
            const total_pairs: usize = m_tok * top_k; // 68 pairs across 3 experts: [37, 0, 31] -> full + partial tiles!
            const n_exp: usize = 3;
            const d: usize = 256;
            const moe_ff: usize = 512;

            const ai = try allocator.alloc(i8, (total_pairs + 32) * moe_ff);
            defer allocator.free(ai);
            @memset(ai, 0);
            const as = try allocator.alloc(f32, total_pairs);
            defer allocator.free(as);
            const dw = try allocator.alloc(i8, n_exp * d * moe_ff);
            defer allocator.free(dw);
            const ds = try allocator.alloc(f32, n_exp * d);
            defer allocator.free(ds);
            const ref_f16 = try allocator.alloc(f32, total_pairs * d);
            defer allocator.free(ref_f16);
            const got_f16 = try allocator.alloc(f16, total_pairs * d);
            defer allocator.free(got_f16);
            const got_f32 = try allocator.alloc(f32, total_pairs * d);
            defer allocator.free(got_f32);

            var rng = std.Random.DefaultPrng.init(0x9415_D001);
            const rand = rng.random();
            for (ai[0 .. total_pairs * moe_ff]) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (dw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (as) |*v| v.* = rand.float(f32) * 0.02 + 0.001;
            for (ds) |*v| v.* = rand.float(f32) * 0.02 + 0.001;

            const offs_arr = [_]u32{ 0, 37, 37, 68, 3 };
            const wl_arr = [_]u32{ 0, 0, 0, 32, 2, 37 };

            for (0..n_exp) |e| {
                const start = offs_arr[e];
                const end = offs_arr[e + 1];
                for (start..end) |row| {
                    for (0..d) |col| {
                        var dot: i64 = 0;
                        for (0..moe_ff) |kk| {
                            dot += @as(i64, ai[row * moe_ff + kk]) *
                                @as(i64, dw[(e * d + col) * moe_ff + kk]);
                        }
                        const sum = @as(f64, @floatFromInt(dot)) *
                            @as(f64, as[row]) *
                            @as(f64, ds[e * d + col]);
                        ref_f16[row * d + col] = @floatCast(@as(f16, @floatCast(sum)));
                    }
                }
            }

            var b_ai = try device.allocShared(ai.len);
            defer b_ai.deinit();
            try b_ai.writeSlice(i8, ai);
            var b_as = try device.allocShared(as.len * 4);
            defer b_as.deinit();
            try b_as.writeSlice(f32, as);
            var b_off = try device.allocShared(offs_arr.len * 4);
            defer b_off.deinit();
            try b_off.writeSlice(u32, &offs_arr);
            var b_wl = try device.allocShared((total_pairs / 32 + n_exp) * 8);
            defer b_wl.deinit();
            const wl_s = try b_wl.asSliceMut(u32);
            @memset(wl_s, 0);
            @memcpy(wl_s[0..wl_arr.len], &wl_arr);
            var b_dw = try device.allocShared(dw.len);
            defer b_dw.deinit();
            try b_dw.writeSlice(i8, dw);
            var b_ds = try device.allocShared(ds.len * 4);
            defer b_ds.deinit();
            try b_ds.writeSlice(f32, ds);
            var b_out = try device.allocShared(total_pairs * d * 2);
            defer b_out.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeGroupedDownW8A8Nax(
                    &enc,
                    bs(&b_ai),
                    bs(&b_as),
                    bs(&b_off),
                    bs(&b_wl),
                    bs(&b_dw),
                    bs(&b_ds),
                    bs(&b_out),
                    m_tok,
                    d,
                    moe_ff,
                    top_k,
                    n_exp,
                );
            }
            _ = try cmd.commitAndWait(null, "qwen4_15_moe_down_parity");
            try b_out.readSlice(f16, got_f16);
            for (got_f16, 0..) |v, idx| got_f32[idx] = @floatCast(v);

            // FP16-rounded exact oracle comparison (1 ULP FP16 tolerance for FMA rounding)
            try testing.expect(maxAbsDiff(ref_f16, got_f32) <= 1e-3);
        }

        // 3. Exact parity check for `qwen4_moe_router_proj_bf16_nax` (`m = 58`) vs FP32 `qwen4_moe_router_proj_bf16`
        {
            const m_r: usize = 58;
            const d_r: usize = 256;
            const n_exp: usize = 8;
            const xr = try allocator.alloc(f32, m_r * d_r);
            defer allocator.free(xr);
            const gw = try allocator.alloc(u16, n_exp * d_r);
            defer allocator.free(gw);
            const shw = try allocator.alloc(u16, d_r);
            defer allocator.free(shw);
            var rng = std.Random.DefaultPrng.init(0x9415_8007);
            const rand = rng.random();
            for (xr) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (gw) |*v| v.* = @truncate(@as(u32, @bitCast((rand.float(f32) - 0.5) * 0.5)) >> 16);
            for (shw) |*v| v.* = @truncate(@as(u32, @bitCast((rand.float(f32) - 0.5) * 0.5)) >> 16);

            const ref_lg = try allocator.alloc(f32, m_r * n_exp);
            defer allocator.free(ref_lg);
            const ref_sh = try allocator.alloc(f32, m_r);
            defer allocator.free(ref_sh);
            for (0..m_r) |mi| {
                for (0..n_exp) |ei| {
                    var sum: f64 = 0.0;
                    for (0..d_r) |ki| {
                        const w_f32: f32 = @bitCast(@as(u32, gw[ei * d_r + ki]) << 16);
                        sum += @as(f64, xr[mi * d_r + ki]) * @as(f64, w_f32);
                    }
                    ref_lg[mi * n_exp + ei] = @floatCast(sum);
                }
                var ssum: f64 = 0.0;
                for (0..d_r) |ki| {
                    const w_f32: f32 = @bitCast(@as(u32, shw[ki]) << 16);
                    ssum += @as(f64, xr[mi * d_r + ki]) * @as(f64, w_f32);
                }
                ref_sh[mi] = @floatCast(1.0 / (1.0 + @exp(-ssum)));
            }

            var b_x = try device.allocShared(xr.len * 4);
            defer b_x.deinit();
            try b_x.writeSlice(f32, xr);
            var b_gw = try device.allocShared(gw.len * 2);
            defer b_gw.deinit();
            try b_gw.writeSlice(u16, gw);
            var b_shw = try device.allocShared(shw.len * 2);
            defer b_shw.deinit();
            try b_shw.writeSlice(u16, shw);
            var b_lg = try device.allocShared(m_r * n_exp * 4);
            defer b_lg.deinit();
            var b_tk = try device.allocShared(m_r * 2 * 4);
            defer b_tk.deinit();
            var b_tw = try device.allocShared(m_r * 2 * 4);
            defer b_tw.deinit();
            var b_sh = try device.allocShared(m_r * 4);
            defer b_sh.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeRouter(&enc, bs(&b_x), bs(&b_gw), bs(&b_shw), bs(&b_lg), bs(&b_tk), bs(&b_tw), bs(&b_sh), m_r, d_r, n_exp, 2);
            }
            _ = try cmd.commitAndWait(null, "qwen4_15_router_nax");
            const got_lg = try b_lg.asSliceConst(f32);
            const got_sh = try b_sh.asSliceConst(f32);
            try testing.expect(maxAbsDiff(ref_lg, got_lg) <= 1e-5);
            try testing.expect(maxAbsDiff(ref_sh, got_sh) <= 1e-5);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-16: Fused FWHT-256 (MoE, Shared SwiGLU, GDN, QSA) & FP16 MoE Down Parity" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch return;
    defer device.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var int8_k = try metal.int8_kernels.Int8KernelLib.init(&device);
        defer int8_k.deinit();

        const bs = metal.BufferSlice.whole;
        const seed = qwen4.config.HINT8_SEED;
        var rng = std.Random.DefaultPrng.init(0x9416_F001);
        const rand = rng.random();

        // 1. Fused Routed MoE gate+up+SiLU+FWHT-256 (`M = 1`) vs unfused `gate_up_silu_h8` + `rotate_hint8_b256`
        {
            const d: usize = 512;
            const moe_ff: usize = 512;
            const top_k: usize = 8;
            const n_exp: usize = 16;
            const d_blocks = d / 256;

            const x_rot = try allocator.alloc(f32, d);
            defer allocator.free(x_rot);
            const gw = try allocator.alloc(i8, n_exp * moe_ff * d);
            defer allocator.free(gw);
            const gs = try allocator.alloc(f32, n_exp * d_blocks * moe_ff);
            defer allocator.free(gs);
            const uw = try allocator.alloc(i8, n_exp * moe_ff * d);
            defer allocator.free(uw);
            const us = try allocator.alloc(f32, n_exp * d_blocks * moe_ff);
            defer allocator.free(us);
            const topk_idx = [_]u32{ 0, 3, 5, 7, 9, 11, 13, 15 };

            for (x_rot) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (gw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (uw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (gs) |*v| v.* = rand.float(f32) * 0.01 + 0.001;
            for (us) |*v| v.* = rand.float(f32) * 0.01 + 0.001;

            var b_x = try device.allocShared(d * 4);
            defer b_x.deinit();
            try b_x.writeSlice(f32, x_rot);
            var b_idx = try device.allocShared(top_k * 4);
            defer b_idx.deinit();
            try b_idx.writeSlice(u32, &topk_idx);
            var b_gw = try device.allocShared(gw.len);
            defer b_gw.deinit();
            try b_gw.writeSlice(i8, gw);
            var b_gs = try device.allocShared(gs.len * 4);
            defer b_gs.deinit();
            try b_gs.writeSlice(f32, gs);
            var b_uw = try device.allocShared(uw.len);
            defer b_uw.deinit();
            try b_uw.writeSlice(i8, uw);
            var b_us = try device.allocShared(us.len * 4);
            defer b_us.deinit();
            try b_us.writeSlice(f32, us);
            var b_act = try device.allocShared(top_k * moe_ff * 4);
            defer b_act.deinit();
            var b_ref = try device.allocShared(top_k * moe_ff * 4);
            defer b_ref.deinit();
            var b_got = try device.allocShared(top_k * moe_ff * 4);
            defer b_got.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeGateUpSiluH8(&enc, bs(&b_x), bs(&b_idx), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_act), 1, d, moe_ff, top_k, n_exp);
                enc.memoryBarrier();
                try int8_k.encodeRotateHint8B256(&enc, bs(&b_act), bs(&b_ref), top_k, moe_ff, seed);
                try q4_k.encodeMoeGateUpSiluFwhtH8(&enc, bs(&b_x), bs(&b_idx), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_got), 1, d, moe_ff, top_k, n_exp);
            }
            _ = try cmd.commitAndWait(null, "qwen4_16_moe_fwht");

            const ref = try allocator.alloc(f32, top_k * moe_ff);
            defer allocator.free(ref);
            const got = try allocator.alloc(f32, top_k * moe_ff);
            defer allocator.free(got);
            try b_ref.readSlice(f32, ref);
            try b_got.readSlice(f32, got);
            try testing.expect(maxAbsDiff(ref, got) <= 1e-4);
        }

        // 2. Fused Shared-Expert SwiGLU+FWHT-256 (`M = 1..4`) vs unfused `shared_swiglu_smallm` + `rotate_hint8_b256`
        for ([_]usize{ 1, 2, 3, 4 }) |m| {
            const d: usize = 512;
            const sh_ff: usize = 512;
            const d_blocks = d / 256;

            const x_rot = try allocator.alloc(f32, m * d);
            defer allocator.free(x_rot);
            const gw = try allocator.alloc(i8, sh_ff * d);
            defer allocator.free(gw);
            const gs = try allocator.alloc(f32, d_blocks * sh_ff);
            defer allocator.free(gs);
            const uw = try allocator.alloc(i8, sh_ff * d);
            defer allocator.free(uw);
            const us = try allocator.alloc(f32, d_blocks * sh_ff);
            defer allocator.free(us);

            for (x_rot) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (gw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (uw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (gs) |*v| v.* = rand.float(f32) * 0.01 + 0.001;
            for (us) |*v| v.* = rand.float(f32) * 0.01 + 0.001;

            var b_x = try device.allocShared(m * d * 4);
            defer b_x.deinit();
            try b_x.writeSlice(f32, x_rot);
            var b_gw = try device.allocShared(gw.len);
            defer b_gw.deinit();
            try b_gw.writeSlice(i8, gw);
            var b_gs = try device.allocShared(gs.len * 4);
            defer b_gs.deinit();
            try b_gs.writeSlice(f32, gs);
            var b_uw = try device.allocShared(uw.len);
            defer b_uw.deinit();
            try b_uw.writeSlice(i8, uw);
            var b_us = try device.allocShared(us.len * 4);
            defer b_us.deinit();
            try b_us.writeSlice(f32, us);
            var b_act = try device.allocShared(m * sh_ff * 4);
            defer b_act.deinit();
            var b_ref = try device.allocShared(m * sh_ff * 4);
            defer b_ref.deinit();
            var b_got = try device.allocShared(m * sh_ff * 4);
            defer b_got.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeSharedSwiGluSmallMH8(&enc, bs(&b_x), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_act), m, sh_ff, d);
                enc.memoryBarrier();
                try int8_k.encodeRotateHint8B256(&enc, bs(&b_act), bs(&b_ref), m, sh_ff, seed);
                try q4_k.encodeSharedSwiGluFwhtH8(&enc, bs(&b_x), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_got), m, sh_ff, d);
            }
            _ = try cmd.commitAndWait(null, "qwen4_16_shared_fwht");

            const ref = try allocator.alloc(f32, m * sh_ff);
            defer allocator.free(ref);
            const got = try allocator.alloc(f32, m * sh_ff);
            defer allocator.free(got);
            try b_ref.readSlice(f32, ref);
            try b_got.readSlice(f32, got);
            try testing.expect(maxAbsDiff(ref, got) <= 1e-4);
        }

        // 3. Paired-Head M=1 GDN Conv1d+Step+FWHT-256 vs unfused `gdn_conv_step_m1_hd128` + `rotate_hint8_b256`
        for ([_]u32{ 0, 1 }) |gate_mode| {
            const nk: usize = 4;
            const nv: usize = 8;
            const hd: usize = 128;
            const key_dim = nk * hd;
            const val_dim = nv * hd;
            const conv_dim = 2 * key_dim + val_dim;

            const qkv = try allocator.alloc(f32, conv_dim);
            defer allocator.free(qkv);
            const conv_w = try allocator.alloc(f32, conv_dim * 4);
            defer allocator.free(conv_w);
            const conv_in = try allocator.alloc(f32, conv_dim * 4);
            defer allocator.free(conv_in);
            const z_in = try allocator.alloc(f32, val_dim);
            defer allocator.free(z_in);
            const a_in = try allocator.alloc(f32, nv);
            defer allocator.free(a_in);
            const b_in = try allocator.alloc(f32, nv);
            defer allocator.free(b_in);
            const a_log = try allocator.alloc(f32, nv);
            defer allocator.free(a_log);
            const dt_bias = try allocator.alloc(f32, nv);
            defer allocator.free(dt_bias);
            const norm_w = try allocator.alloc(f32, hd);
            defer allocator.free(norm_w);
            const state_init = try allocator.alloc(f32, nv * hd * hd);
            defer allocator.free(state_init);

            for (qkv) |*v| v.* = (rand.float(f32) - 0.5) * 0.8;
            for (conv_w) |*v| v.* = (rand.float(f32) - 0.5) * 0.4;
            for (conv_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (z_in) |*v| v.* = (rand.float(f32) - 0.5) * 1.2;
            for (a_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.6;
            for (b_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.6;
            for (a_log) |*v| v.* = -0.5 + rand.float(f32) * 0.4;
            for (dt_bias) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
            for (norm_w) |*v| v.* = 0.8 + rand.float(f32) * 0.4;
            for (state_init) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;

            var d_qkv = try device.allocShared(qkv.len * 4);
            defer d_qkv.deinit();
            try d_qkv.writeSlice(f32, qkv);
            var d_cw = try device.allocShared(conv_w.len * 4);
            defer d_cw.deinit();
            try d_cw.writeSlice(f32, conv_w);
            var d_cin = try device.allocShared(conv_in.len * 4);
            defer d_cin.deinit();
            try d_cin.writeSlice(f32, conv_in);
            var d_cout_ref = try device.allocShared(conv_in.len * 4);
            defer d_cout_ref.deinit();
            try d_cout_ref.writeSlice(f32, conv_in);
            var d_cout_got = try device.allocShared(conv_in.len * 4);
            defer d_cout_got.deinit();
            try d_cout_got.writeSlice(f32, conv_in);
            var d_z = try device.allocShared(z_in.len * 4);
            defer d_z.deinit();
            try d_z.writeSlice(f32, z_in);
            var d_a = try device.allocShared(a_in.len * 4);
            defer d_a.deinit();
            try d_a.writeSlice(f32, a_in);
            var d_b = try device.allocShared(b_in.len * 4);
            defer d_b.deinit();
            try d_b.writeSlice(f32, b_in);
            var d_alog = try device.allocShared(a_log.len * 4);
            defer d_alog.deinit();
            try d_alog.writeSlice(f32, a_log);
            var d_dtb = try device.allocShared(dt_bias.len * 4);
            defer d_dtb.deinit();
            try d_dtb.writeSlice(f32, dt_bias);
            var d_nw = try device.allocShared(norm_w.len * 4);
            defer d_nw.deinit();
            try d_nw.writeSlice(f32, norm_w);
            var d_s_ref = try device.allocShared(state_init.len * 4);
            defer d_s_ref.deinit();
            try d_s_ref.writeSlice(f32, state_init);
            var d_s_got = try device.allocShared(state_init.len * 4);
            defer d_s_got.deinit();
            try d_s_got.writeSlice(f32, state_init);
            var d_gdn_out = try device.allocShared(val_dim * 4);
            defer d_gdn_out.deinit();
            var d_rot_ref = try device.allocShared(val_dim * 4);
            defer d_rot_ref.deinit();
            var d_rot_got = try device.allocShared(val_dim * 4);
            defer d_rot_got.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeGdnConvStepM1Hd128(&enc, bs(&d_qkv), bs(&d_cw), bs(&d_cin), bs(&d_cout_ref), bs(&d_z), bs(&d_a), bs(&d_b), bs(&d_alog), bs(&d_dtb), bs(&d_nw), bs(&d_s_ref), bs(&d_gdn_out), nk, nv, 1e-6, gate_mode);
                enc.memoryBarrier();
                try int8_k.encodeRotateHint8B256(&enc, bs(&d_gdn_out), bs(&d_rot_ref), 1, val_dim, seed);
                try q4_k.encodeGdnConvStepM1Hd128Fwht(&enc, bs(&d_qkv), bs(&d_cw), bs(&d_cin), bs(&d_cout_got), bs(&d_z), bs(&d_a), bs(&d_b), bs(&d_alog), bs(&d_dtb), bs(&d_nw), bs(&d_s_got), bs(&d_rot_got), nk, nv, 1e-6, gate_mode);
            }
            _ = try cmd.commitAndWait(null, "qwen4_16_gdn_m1_fwht");

            const ref_o = try allocator.alloc(f32, val_dim);
            defer allocator.free(ref_o);
            const got_o = try allocator.alloc(f32, val_dim);
            defer allocator.free(got_o);
            try d_rot_ref.readSlice(f32, ref_o);
            try d_rot_got.readSlice(f32, got_o);
            try testing.expect(maxAbsDiff(ref_o, got_o) <= 1e-4);

            const ref_c = try allocator.alloc(f32, conv_in.len);
            defer allocator.free(ref_c);
            const got_c = try allocator.alloc(f32, conv_in.len);
            defer allocator.free(got_c);
            try d_cout_ref.readSlice(f32, ref_c);
            try d_cout_got.readSlice(f32, got_c);
            try testing.expect(maxAbsDiff(ref_c, got_c) <= 1e-6);

            const ref_s = try allocator.alloc(f32, state_init.len);
            defer allocator.free(ref_s);
            const got_s = try allocator.alloc(f32, state_init.len);
            defer allocator.free(got_s);
            try d_s_ref.readSlice(f32, ref_s);
            try d_s_got.readSlice(f32, got_s);
            try testing.expect(maxAbsDiff(ref_s, got_s) <= 1e-4);
        }

        // 4. Fused QSA `attn_sigmoid_gate_fwht_i8` vs unfused `attn_sigmoid_gate` + `fwht_quantize_i8_pc`
        {
            const m: usize = 5;
            const q_dim: usize = 512;

            const attn_in = try allocator.alloc(f32, m * q_dim);
            defer allocator.free(attn_in);
            const gate_in = try allocator.alloc(f32, m * q_dim);
            defer allocator.free(gate_in);
            for (attn_in) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
            for (gate_in) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;

            var b_attn_ref = try device.allocShared(m * q_dim * 4);
            defer b_attn_ref.deinit();
            try b_attn_ref.writeSlice(f32, attn_in);
            var b_attn_got = try device.allocShared(m * q_dim * 4);
            defer b_attn_got.deinit();
            try b_attn_got.writeSlice(f32, attn_in);
            var b_gate = try device.allocShared(m * q_dim * 4);
            defer b_gate.deinit();
            try b_gate.writeSlice(f32, gate_in);
            var b_i8_ref = try device.allocShared(m * q_dim);
            defer b_i8_ref.deinit();
            var b_sc_ref = try device.allocShared(m * 4);
            defer b_sc_ref.deinit();
            var b_i8_got = try device.allocShared(m * q_dim);
            defer b_i8_got.deinit();
            var b_sc_got = try device.allocShared(m * 4);
            defer b_sc_got.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeAttnSigmoidGate(&enc, bs(&b_attn_ref), bs(&b_gate), m * q_dim);
                enc.memoryBarrier();
                try int8_k.encodeFwhtQuantizeI8Pc(&enc, bs(&b_attn_ref), bs(&b_i8_ref), bs(&b_sc_ref), m, q_dim, seed);
                try q4_k.encodeAttnSigmoidGateFwhtI8(&enc, bs(&b_attn_got), bs(&b_gate), bs(&b_i8_got), bs(&b_sc_got), m, q_dim);
            }
            _ = try cmd.commitAndWait(null, "qwen4_16_attn_gate_fwht_i8");

            const i8_ref = try allocator.alloc(i8, m * q_dim);
            defer allocator.free(i8_ref);
            const i8_got = try allocator.alloc(i8, m * q_dim);
            defer allocator.free(i8_got);
            const sc_ref = try allocator.alloc(f32, m);
            defer allocator.free(sc_ref);
            const sc_got = try allocator.alloc(f32, m);
            defer allocator.free(sc_got);
            try b_i8_ref.readSlice(i8, i8_ref);
            try b_i8_got.readSlice(i8, i8_got);
            try b_sc_ref.readSlice(f32, sc_ref);
            try b_sc_got.readSlice(f32, sc_got);

            try testing.expect(maxAbsDiff(sc_ref, sc_got) <= 1e-6);
            for (i8_ref, i8_got) |a, b| {
                const diff: i32 = @as(i32, a) - @as(i32, b);
                try testing.expect(@abs(diff) <= 1);
            }
        }

        // 5. FP16 `rotate_hint8_b256_f16` + `moe_down_inject_dedup_{m2,m3to4,}_h8_f16` (`M = 2, 3, 4, 5, 8`)
        //    vs FP32 `rotate_hint8_b256` + `moe_down_inject_dedup_h8`
        for ([_]usize{ 2, 3, 4, 5, 8 }) |m| {
            const d: usize = 256;
            const moe_ff: usize = 512;
            const sh_ff: usize = 512;
            const top_k: usize = 8;
            const n_exp: usize = 16;
            const hc: usize = 4;
            const ff_blocks = moe_ff / 256;
            const sh_blocks = sh_ff / 256;

            const rlogits = try allocator.alloc(f32, m * n_exp);
            defer allocator.free(rlogits);
            const moe_act = try allocator.alloc(f32, m * top_k * moe_ff);
            defer allocator.free(moe_act);
            const sh_act = try allocator.alloc(f32, m * sh_ff);
            defer allocator.free(sh_act);
            const sh_gate = try allocator.alloc(f32, m);
            defer allocator.free(sh_gate);
            const down_w = try allocator.alloc(i8, n_exp * d * moe_ff);
            defer allocator.free(down_w);
            const down_s = try allocator.alloc(f32, n_exp * ff_blocks * d);
            defer allocator.free(down_s);
            const sh_dw = try allocator.alloc(i8, d * sh_ff);
            defer allocator.free(sh_dw);
            const sh_ds = try allocator.alloc(f32, sh_blocks * d);
            defer allocator.free(sh_ds);
            const hc_inj = try allocator.alloc(f32, m * hc);
            defer allocator.free(hc_inj);
            const hyper_init = try allocator.alloc(f32, m * hc * d);
            defer allocator.free(hyper_init);

            for (rlogits) |*v| v.* = (rand.float(f32) - 0.5) * 4.0;
            for (moe_act) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
            for (sh_act) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
            for (sh_gate) |*v| v.* = 0.2 + rand.float(f32) * 0.6;
            for (down_w) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (down_s) |*v| v.* = rand.float(f32) * 0.002 + 0.0005;
            for (sh_dw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (sh_ds) |*v| v.* = rand.float(f32) * 0.002 + 0.0005;
            for (hc_inj) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (hyper_init) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;

            var b_rl = try device.allocShared(rlogits.len * 4);
            defer b_rl.deinit();
            try b_rl.writeSlice(f32, rlogits);
            var b_ti = try device.allocShared(m * top_k * 4);
            defer b_ti.deinit();
            var b_tw = try device.allocShared(m * top_k * 4);
            defer b_tw.deinit();
            var b_umeta = try device.allocShared(160 * 4);
            defer b_umeta.deinit();
            var b_umask = try device.allocShared(64 * 8);
            defer b_umask.deinit();
            var b_mact = try device.allocShared(moe_act.len * 4);
            defer b_mact.deinit();
            try b_mact.writeSlice(f32, moe_act);
            var b_sact = try device.allocShared(sh_act.len * 4);
            defer b_sact.deinit();
            try b_sact.writeSlice(f32, sh_act);
            var b_mrot32 = try device.allocShared(moe_act.len * 4);
            defer b_mrot32.deinit();
            var b_srot32 = try device.allocShared(sh_act.len * 4);
            defer b_srot32.deinit();
            var b_mrot16 = try device.allocShared(moe_act.len * 2);
            defer b_mrot16.deinit();
            var b_srot16 = try device.allocShared(sh_act.len * 2);
            defer b_srot16.deinit();
            var b_sg = try device.allocShared(sh_gate.len * 4);
            defer b_sg.deinit();
            try b_sg.writeSlice(f32, sh_gate);
            var b_dw = try device.allocShared(down_w.len);
            defer b_dw.deinit();
            try b_dw.writeSlice(i8, down_w);
            var b_ds = try device.allocShared(down_s.len * 4);
            defer b_ds.deinit();
            try b_ds.writeSlice(f32, down_s);
            var b_sdw = try device.allocShared(sh_dw.len);
            defer b_sdw.deinit();
            try b_sdw.writeSlice(i8, sh_dw);
            var b_sds = try device.allocShared(sh_ds.len * 4);
            defer b_sds.deinit();
            try b_sds.writeSlice(f32, sh_ds);
            var b_hci = try device.allocShared(hc_inj.len * 4);
            defer b_hci.deinit();
            try b_hci.writeSlice(f32, hc_inj);
            var b_href = try device.allocShared(hyper_init.len * 4);
            defer b_href.deinit();
            try b_href.writeSlice(f32, hyper_init);
            var b_hgot = try device.allocShared(hyper_init.len * 4);
            defer b_hgot.deinit();
            try b_hgot.writeSlice(f32, hyper_init);

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeRouterTopkDedupSmallMOnly(&enc, bs(&b_rl), bs(&b_ti), bs(&b_tw), bs(&b_umeta), bs(&b_umask), m, moe_ff, n_exp, top_k);
                try int8_k.encodeRotateHint8B256(&enc, bs(&b_mact), bs(&b_mrot32), m * top_k, moe_ff, seed);
                try int8_k.encodeRotateHint8B256(&enc, bs(&b_sact), bs(&b_srot32), m, sh_ff, seed);
                try q4_k.encodeRotateHint8B256F16(&enc, bs(&b_mact), bs(&b_mrot16), m * top_k, moe_ff, seed);
                try q4_k.encodeRotateHint8B256F16(&enc, bs(&b_sact), bs(&b_srot16), m, sh_ff, seed);
                enc.memoryBarrier();
                try q4_k.encodeMoeDownInjectDedupH8(&enc, bs(&b_mrot32), bs(&b_umeta), bs(&b_umask), bs(&b_tw), bs(&b_dw), bs(&b_ds), bs(&b_srot32), bs(&b_sg), bs(&b_sdw), bs(&b_sds), bs(&b_hci), bs(&b_href), m, d, moe_ff, sh_ff, top_k, n_exp, hc);
                try q4_k.encodeMoeDownInjectDedupH8F16(&enc, bs(&b_mrot16), bs(&b_umeta), bs(&b_umask), bs(&b_tw), bs(&b_dw), bs(&b_ds), bs(&b_srot16), bs(&b_sg), bs(&b_sdw), bs(&b_sds), bs(&b_hci), bs(&b_hgot), m, d, moe_ff, sh_ff, top_k, n_exp, hc);
            }
            _ = try cmd.commitAndWait(null, "qwen4_16_moe_down_f16");

            const ref_h = try allocator.alloc(f32, hyper_init.len);
            defer allocator.free(ref_h);
            const got_h = try allocator.alloc(f32, hyper_init.len);
            defer allocator.free(got_h);
            try b_href.readSlice(f32, ref_h);
            try b_hgot.readSlice(f32, got_h);
            try testing.expect(maxAbsDiff(ref_h, got_h) <= 1e-4);
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-17: Wave-3A Indirect MoE Grid, In-Place GDN Commit Replay, Batched QSA Score & GQA-2/GQA-4 Split-K Parity (<= 1e-4, 0 leaks)" {
    const allocator = testing.allocator;
    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();

    const live_before = device.accounting.live_buffer_count;
    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();

        const bs = metal.BufferSlice.whole;
        var rng = std.Random.DefaultPrng.init(0x9417_3A01);
        const rand = rng.random();

        // 1. Prefill MoE Indirect Grid Dispatch (`encodeMoeBucketSortWithIndirect` +
        //    `encodeMoeGroupedGateUpSiluFwhtI8W8A8NaxIndirect` + double-buffered `encodeMoeGroupedDownW8A8NaxIndirect`)
        //    vs Direct Dispatch (`encodeMoeBucketSort` + direct NAX encoders): exact bit-parity!
        if (q4_k.has_nax and q4_k.moe_grouped_gate_up_silu_fwht_i8_w8a8_nax_pc != null and q4_k.moe_grouped_down_w8a8_nax_pc != null) {
            const m_tok: usize = 19;
            const top_k: usize = 8;
            const total_pairs: usize = m_tok * top_k; // 152 pairs across 16 experts (full + partial + empty experts)
            const n_exp: usize = 16;
            const d: usize = 512;
            const moe_ff: usize = 512;
            const max_tiles = (total_pairs / 32) + n_exp + 1;
            const exp_off_u32s = qwen4.Qwen4KernelLib.moeExpOffsetsMinU32s(n_exp);

            const topk_idx = try allocator.alloc(u32, total_pairs);
            defer allocator.free(topk_idx);
            // Skewed routing: expert 0 gets >32 pairs (multi-tile), experts 12..15 stay empty (0 tiles)
            for (0..m_tok) |t| {
                topk_idx[t * top_k + 0] = 0;
                topk_idx[t * top_k + 1] = 0;
                for (2..top_k) |k| {
                    topk_idx[t * top_k + k] = @intCast((t * 3 + k * 5) % 12);
                }
            }

            const x_i8 = try allocator.alloc(i8, m_tok * d);
            defer allocator.free(x_i8);
            const x_s = try allocator.alloc(f32, m_tok);
            defer allocator.free(x_s);
            const gw = try allocator.alloc(i8, n_exp * moe_ff * d);
            defer allocator.free(gw);
            const gs = try allocator.alloc(f32, n_exp * moe_ff);
            defer allocator.free(gs);
            const uw = try allocator.alloc(i8, n_exp * moe_ff * d);
            defer allocator.free(uw);
            const us = try allocator.alloc(f32, n_exp * moe_ff);
            defer allocator.free(us);
            const dw = try allocator.alloc(i8, n_exp * d * moe_ff);
            defer allocator.free(dw);
            const ds = try allocator.alloc(f32, n_exp * d);
            defer allocator.free(ds);

            for (x_i8) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (x_s) |*v| v.* = rand.float(f32) * 0.02 + 0.001;
            for (gw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (uw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (dw) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i32, -127, 127)));
            for (gs) |*v| v.* = rand.float(f32) * 0.01 + 0.001;
            for (us) |*v| v.* = rand.float(f32) * 0.01 + 0.001;
            for (ds) |*v| v.* = rand.float(f32) * 0.01 + 0.001;

            var b_tidx = try device.allocShared(topk_idx.len * 4);
            defer b_tidx.deinit();
            try b_tidx.writeSlice(u32, topk_idx);
            var b_off_dir = try device.allocShared(exp_off_u32s * 4);
            defer b_off_dir.deinit();
            var b_off_ind = try device.allocShared(exp_off_u32s * 4);
            defer b_off_ind.deinit();
            var b_slots_dir = try device.allocShared(total_pairs * 4);
            defer b_slots_dir.deinit();
            var b_slots_ind = try device.allocShared(total_pairs * 4);
            defer b_slots_ind.deinit();
            var b_s2s_dir = try device.allocShared(total_pairs * 4);
            defer b_s2s_dir.deinit();
            var b_s2s_ind = try device.allocShared(total_pairs * 4);
            defer b_s2s_ind.deinit();
            var b_wl_dir = try device.allocShared(max_tiles * 8);
            defer b_wl_dir.deinit();
            var b_wl_ind = try device.allocShared(max_tiles * 8);
            defer b_wl_ind.deinit();
            var b_xi = try device.allocShared(x_i8.len);
            defer b_xi.deinit();
            try b_xi.writeSlice(i8, x_i8);
            var b_xs = try device.allocShared(x_s.len * 4);
            defer b_xs.deinit();
            try b_xs.writeSlice(f32, x_s);
            var b_sxi = try device.allocShared((total_pairs + 32) * d);
            defer b_sxi.deinit();
            @memset(try b_sxi.asSliceMut(u8), 0);
            var b_sxs = try device.allocShared(total_pairs * 4);
            defer b_sxs.deinit();
            var b_gw = try device.allocShared(gw.len);
            defer b_gw.deinit();
            try b_gw.writeSlice(i8, gw);
            var b_gs = try device.allocShared(gs.len * 4);
            defer b_gs.deinit();
            try b_gs.writeSlice(f32, gs);
            var b_uw = try device.allocShared(uw.len);
            defer b_uw.deinit();
            try b_uw.writeSlice(i8, uw);
            var b_us = try device.allocShared(us.len * 4);
            defer b_us.deinit();
            try b_us.writeSlice(f32, us);
            var b_dw = try device.allocShared(dw.len);
            defer b_dw.deinit();
            try b_dw.writeSlice(i8, dw);
            var b_ds = try device.allocShared(ds.len * 4);
            defer b_ds.deinit();
            try b_ds.writeSlice(f32, ds);
            var b_ai_dir = try device.allocShared((total_pairs + 32) * moe_ff);
            defer b_ai_dir.deinit();
            @memset(try b_ai_dir.asSliceMut(u8), 0);
            var b_as_dir = try device.allocShared(total_pairs * 4);
            defer b_as_dir.deinit();
            var b_ai_ind = try device.allocShared((total_pairs + 32) * moe_ff);
            defer b_ai_ind.deinit();
            @memset(try b_ai_ind.asSliceMut(u8), 0);
            var b_as_ind = try device.allocShared(total_pairs * 4);
            defer b_as_ind.deinit();
            var b_dn_dir = try device.allocShared(total_pairs * d * 2);
            defer b_dn_dir.deinit();
            var b_dn_ind = try device.allocShared(total_pairs * d * 2);
            defer b_dn_ind.deinit();

            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeMoeBucketSort(&enc, bs(&b_tidx), bs(&b_off_dir), bs(&b_slots_dir), bs(&b_s2s_dir), bs(&b_wl_dir), m_tok, n_exp, top_k);
                try q4_k.encodeMoeBucketSortWithIndirect(&enc, bs(&b_tidx), bs(&b_off_ind), bs(&b_slots_ind), bs(&b_s2s_ind), bs(&b_wl_ind), m_tok, d, moe_ff, n_exp, top_k);
                enc.memoryBarrier();
                try q4_k.encodeMoeGatherXI8(&enc, bs(&b_xi), bs(&b_xs), bs(&b_slots_ind), bs(&b_sxi), bs(&b_sxs), m_tok, d, top_k, n_exp);
                enc.memoryBarrier();
                try q4_k.encodeMoeGroupedGateUpSiluFwhtI8W8A8Nax(&enc, bs(&b_sxi), bs(&b_sxs), bs(&b_off_dir), bs(&b_wl_dir), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_ai_dir), bs(&b_as_dir), m_tok, d, moe_ff, top_k, n_exp);
                try q4_k.encodeMoeGroupedGateUpSiluFwhtI8W8A8NaxIndirect(&enc, bs(&b_sxi), bs(&b_sxs), bs(&b_off_ind), bs(&b_wl_ind), bs(&b_gw), bs(&b_gs), bs(&b_uw), bs(&b_us), bs(&b_ai_ind), bs(&b_as_ind), m_tok, d, moe_ff, top_k, n_exp);
                enc.memoryBarrier();
                try q4_k.encodeMoeGroupedDownW8A8Nax(&enc, bs(&b_ai_dir), bs(&b_as_dir), bs(&b_off_dir), bs(&b_wl_dir), bs(&b_dw), bs(&b_ds), bs(&b_dn_dir), m_tok, d, moe_ff, top_k, n_exp);
                try q4_k.encodeMoeGroupedDownW8A8NaxIndirect(&enc, bs(&b_ai_ind), bs(&b_as_ind), bs(&b_off_ind), bs(&b_wl_ind), bs(&b_dw), bs(&b_ds), bs(&b_dn_ind), m_tok, d, moe_ff, top_k, n_exp);
            }
            _ = try cmd.commitAndWait(null, "qwen4_17_moe_indirect");

            // Check indirect dispatch grid arguments match exact `num_tiles`
            const off_ind_s = try b_off_ind.asSliceConst(u32);
            const num_tiles = off_ind_s[n_exp + 1];
            try testing.expect(num_tiles > 0 and num_tiles < max_tiles);
            const ind0 = qwen4.Qwen4KernelLib.moeBucketSortIndirectOffset(n_exp, 0) / 4;
            const ind1 = qwen4.Qwen4KernelLib.moeBucketSortIndirectOffset(n_exp, 1) / 4;
            const ind2 = qwen4.Qwen4KernelLib.moeBucketSortIndirectOffset(n_exp, 2) / 4;
            try testing.expectEqual(@as(u32, 1), off_ind_s[ind0 + 0]);
            try testing.expectEqual(num_tiles, off_ind_s[ind0 + 1]);
            try testing.expectEqual(@as(u32, 1), off_ind_s[ind0 + 2]);
            try testing.expectEqual(@as(u32, (moe_ff + 127) / 128), off_ind_s[ind1 + 0]);
            try testing.expectEqual(num_tiles, off_ind_s[ind1 + 1]);
            try testing.expectEqual(@as(u32, 1), off_ind_s[ind1 + 2]);
            try testing.expectEqual(@as(u32, (d + 255) / 256), off_ind_s[ind2 + 0]);
            try testing.expectEqual(num_tiles, off_ind_s[ind2 + 1]);
            try testing.expectEqual(@as(u32, 1), off_ind_s[ind2 + 2]);

            // Indirect vs Direct output must be bit-identical
            const ai_dir = try b_ai_dir.asSliceConst(i8);
            const ai_ind = try b_ai_ind.asSliceConst(i8);
            try testing.expectEqualSlices(i8, ai_dir[0 .. total_pairs * moe_ff], ai_ind[0 .. total_pairs * moe_ff]);
            const as_dir = try b_as_dir.asSliceConst(f32);
            const as_ind = try b_as_ind.asSliceConst(f32);
            try testing.expect(maxAbsDiff(as_dir, as_ind) <= 1e-6);
            const dn_dir = try b_dn_dir.asSliceConst(u16);
            const dn_ind = try b_dn_ind.asSliceConst(u16);
            try testing.expectEqualSlices(u16, dn_dir, dn_ind);
        }

        // 2. In-Place `encodeGdnCommitReplay` (`curSsm -> curSsm`, halves replay SLC footprint 120 -> 60 MB)
        //    vs Out-of-Place `encodeGdnCommitReplay` across `acc = 1, 3, 7` (from `M = 8` multi-step capture)
        {
            const nk: usize = 4;
            const nv: usize = 8;
            const hd: usize = 128;
            const m_cap: usize = 8;
            const key_dim = nk * hd;
            const val_dim = nv * hd;
            const conv_dim = 2 * key_dim + val_dim;

            const qkv = try allocator.alloc(f32, m_cap * conv_dim);
            defer allocator.free(qkv);
            const conv_w = try allocator.alloc(f32, conv_dim * 4);
            defer allocator.free(conv_w);
            const conv_in = try allocator.alloc(f32, conv_dim * 4);
            defer allocator.free(conv_in);
            const z_in = try allocator.alloc(f32, m_cap * val_dim);
            defer allocator.free(z_in);
            const a_in = try allocator.alloc(f32, m_cap * nv);
            defer allocator.free(a_in);
            const b_in = try allocator.alloc(f32, m_cap * nv);
            defer allocator.free(b_in);
            const a_log = try allocator.alloc(f32, nv);
            defer allocator.free(a_log);
            const dt_bias = try allocator.alloc(f32, nv);
            defer allocator.free(dt_bias);
            const norm_w = try allocator.alloc(f32, hd);
            defer allocator.free(norm_w);
            const state_init = try allocator.alloc(f32, nv * hd * hd);
            defer allocator.free(state_init);

            for (qkv) |*v| v.* = (rand.float(f32) - 0.5) * 0.8;
            for (conv_w) |*v| v.* = (rand.float(f32) - 0.5) * 0.4;
            for (conv_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.5;
            for (z_in) |*v| v.* = (rand.float(f32) - 0.5) * 1.2;
            for (a_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.6;
            for (b_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.6;
            for (a_log) |*v| v.* = -0.5 + rand.float(f32) * 0.4;
            for (dt_bias) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;
            for (norm_w) |*v| v.* = 0.8 + rand.float(f32) * 0.4;
            for (state_init) |*v| v.* = (rand.float(f32) - 0.5) * 0.2;

            var d_qkv = try device.allocShared(qkv.len * 4);
            defer d_qkv.deinit();
            try d_qkv.writeSlice(f32, qkv);
            var d_cw = try device.allocShared(conv_w.len * 4);
            defer d_cw.deinit();
            try d_cw.writeSlice(f32, conv_w);
            var d_cin = try device.allocShared(conv_in.len * 4);
            defer d_cin.deinit();
            try d_cin.writeSlice(f32, conv_in);
            var d_cout = try device.allocShared(conv_in.len * 4);
            defer d_cout.deinit();
            var d_z = try device.allocShared(z_in.len * 4);
            defer d_z.deinit();
            try d_z.writeSlice(f32, z_in);
            var d_a = try device.allocShared(a_in.len * 4);
            defer d_a.deinit();
            try d_a.writeSlice(f32, a_in);
            var d_b = try device.allocShared(b_in.len * 4);
            defer d_b.deinit();
            try d_b.writeSlice(f32, b_in);
            var d_alog = try device.allocShared(a_log.len * 4);
            defer d_alog.deinit();
            try d_alog.writeSlice(f32, a_log);
            var d_dtb = try device.allocShared(dt_bias.len * 4);
            defer d_dtb.deinit();
            try d_dtb.writeSlice(f32, dt_bias);
            var d_nw = try device.allocShared(norm_w.len * 4);
            defer d_nw.deinit();
            try d_nw.writeSlice(f32, norm_w);
            var d_sbase = try device.allocShared(state_init.len * 4);
            defer d_sbase.deinit();
            try d_sbase.writeSlice(f32, state_init);
            var d_salt = try device.allocShared(state_init.len * 4);
            defer d_salt.deinit();
            var d_out = try device.allocShared(m_cap * val_dim * 4);
            defer d_out.deinit();
            var d_cq = try device.allocShared(m_cap * conv_dim * 4);
            defer d_cq.deinit();
            var d_csk = try device.allocShared(m_cap * key_dim * 4);
            defer d_csk.deinit();
            var d_cdel = try device.allocShared(m_cap * val_dim * 4);
            defer d_cdel.deinit();
            var d_cdec = try device.allocShared(m_cap * nv * 4);
            defer d_cdec.deinit();

            var cmd_cap = try device.beginCommandBuffer();
            defer cmd_cap.deinit();
            {
                var enc = try cmd_cap.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeGdnConvStepMultiPingPongHd128(&enc, bs(&d_qkv), bs(&d_cw), bs(&d_cin), bs(&d_cout), bs(&d_z), bs(&d_a), bs(&d_b), bs(&d_alog), bs(&d_dtb), bs(&d_nw), bs(&d_sbase), bs(&d_salt), bs(&d_out), bs(&d_cq), bs(&d_csk), bs(&d_cdel), bs(&d_cdec), m_cap, nk, nv, 1e-6, 1);
            }
            _ = try cmd_cap.commitAndWait(null, "qwen4_17_gdn_capture");

            for ([_]usize{ 1, 3, 7 }) |acc| {
                var d_oop = try device.allocShared(state_init.len * 4);
                defer d_oop.deinit();
                var d_inp = try device.allocShared(state_init.len * 4);
                defer d_inp.deinit();
                try d_inp.writeSlice(f32, state_init);

                var cmd_rep = try device.beginCommandBuffer();
                defer cmd_rep.deinit();
                {
                    var enc = try cmd_rep.beginComputeEncoder();
                    defer enc.end();
                    try q4_k.encodeGdnCommitReplay(&enc, bs(&d_sbase), bs(&d_oop), bs(&d_csk), bs(&d_cdel), bs(&d_cdec), acc, nk, nv, hd, hd);
                    try q4_k.encodeGdnCommitReplay(&enc, bs(&d_inp), bs(&d_inp), bs(&d_csk), bs(&d_cdel), bs(&d_cdec), acc, nk, nv, hd, hd);
                }
                _ = try cmd_rep.commitAndWait(null, "qwen4_17_gdn_inplace_replay");

                try testing.expect(maxAbsDiff(try d_oop.asSliceConst(f32), try d_inp.asSliceConst(f32)) <= 1e-6);
            }
        }

        // 3. Vectorized (`M=1`) & Batched (`M=2, 4, 7`) QSA Block Scoring (`idx_n_heads=4, idx_head_dim=128`) vs Exact CPU Oracle
        {
            const idx_nh: usize = 4;
            const idx_hd: usize = 128;
            const compress_r: usize = 32;
            const num_blks: usize = 25;
            const kv_len: usize = num_blks * compress_r + 11; // 811 tokens -> 25 complete blocks

            const bk_f16 = try allocator.alloc(f16, num_blks * idx_hd);
            defer allocator.free(bk_f16);
            for (bk_f16) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 1.5);
            var b_bk = try device.allocShared(bk_f16.len * 2);
            defer b_bk.deinit();
            try b_bk.writeSlice(f16, bk_f16);

            for ([_]usize{ 1, 2, 4, 7 }) |q_len| {
                const pos_off: usize = kv_len - q_len;
                const iq = try allocator.alloc(f32, q_len * idx_nh * idx_hd);
                defer allocator.free(iq);
                for (iq) |*v| v.* = (rand.float(f32) - 0.5) * 1.5;

                const ref_scores = try allocator.alloc(f32, q_len * num_blks);
                defer allocator.free(ref_scores);
                for (0..q_len) |qi| {
                    const q_pos = pos_off + qi;
                    for (0..num_blks) |bi| {
                        const blk_end = (bi + 1) * compress_r - 1;
                        if (blk_end > q_pos) {
                            ref_scores[qi * num_blks + bi] = -std.math.inf(f32);
                        } else {
                            var s_sum: f64 = 0.0;
                            for (0..idx_nh) |h| {
                                var dot: f64 = 0.0;
                                for (0..idx_hd) |d| {
                                    dot += @as(f64, iq[(qi * idx_nh + h) * idx_hd + d]) * @as(f64, @floatCast(bk_f16[bi * idx_hd + d]));
                                }
                                if (dot > 0.0) s_sum += dot;
                            }
                            ref_scores[qi * num_blks + bi] = @floatCast(s_sum / @sqrt(@as(f64, @floatFromInt(idx_hd))));
                        }
                    }
                }

                var b_iq = try device.allocShared(iq.len * 4);
                defer b_iq.deinit();
                try b_iq.writeSlice(f32, iq);
                var b_scores = try device.allocShared(q_len * num_blks * 4);
                defer b_scores.deinit();
                var b_sel = try device.allocShared(q_len * num_blks * 4);
                defer b_sel.deinit();
                var b_nsel = try device.allocShared(q_len * 4);
                defer b_nsel.deinit();

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try q4_k.encodeQsaScoreAndSelect(&enc, bs(&b_iq), bs(&b_bk), bs(&b_scores), bs(&b_sel), bs(&b_nsel), q_len, idx_nh, idx_hd, compress_r, 8, pos_off, kv_len);
                }
                _ = try cmd.commitAndWait(null, "qwen4_17_qsa_score");

                const got_scores = try b_scores.asSliceConst(f32);
                for (ref_scores, got_scores) |r, g| {
                    if (std.math.isInf(r)) {
                        try testing.expect(g < -1e30);
                    } else {
                        try testing.expect(@abs(r - g) <= 1e-4);
                    }
                }
            }
        }

        // 4. Zero-Barrier QSA Split-K GQA-2 (`M=1,2`) & GQA-4 (`M=2..8`) Sparse & Dense + 5-Barrier Prefill NAX BQ4 Parity (`<= 1e-4`)
        {
            const n_heads: usize = 16;
            const n_kv: usize = 2;
            const hd: usize = 256;
            const compress_r: usize = 32;
            const kv_len: usize = 540; // 16 complete blocks + 28 tail tokens (exercises causal mask + tail block!)
            const max_seq: usize = 576;
            const n_groups: usize = hd / 64;

            const k_in = try allocator.alloc(f32, kv_len * n_kv * hd);
            defer allocator.free(k_in);
            const v_in = try allocator.alloc(f32, kv_len * n_kv * hd);
            defer allocator.free(v_in);
            for (k_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.8;
            for (v_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.8;

            var b_kin = try device.allocShared(k_in.len * 4);
            defer b_kin.deinit();
            try b_kin.writeSlice(f32, k_in);
            var b_vin = try device.allocShared(v_in.len * 4);
            defer b_vin.deinit();
            try b_vin.writeSlice(f32, v_in);
            var b_kc = try device.allocShared(n_kv * max_seq * hd);
            defer b_kc.deinit();
            var b_vc = try device.allocShared(n_kv * max_seq * hd);
            defer b_vc.deinit();
            var b_ks = try device.allocShared(n_kv * max_seq * n_groups * 2);
            defer b_ks.deinit();
            var b_vs = try device.allocShared(n_kv * max_seq * n_groups * 2);
            defer b_vs.deinit();

            var cmd_kv = try device.beginCommandBuffer();
            defer cmd_kv.deinit();
            {
                var enc = try cmd_kv.beginComputeEncoder();
                defer enc.end();
                try q4_k.encodeQsaKvWriteI8G64(&enc, bs(&b_kin), bs(&b_vin), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), kv_len, n_kv, hd, 0, max_seq);
            }
            _ = try cmd_kv.commitAndWait(null, "qwen4_17_qsa_kv");

            // Check both Sparse and Dense across M = 1, 2, 4, 8 and splits = 1, 8, 16 (covers GQA-2 and GQA-4!)
            const cases = [_]struct { q_len: usize, splits: usize }{
                .{ .q_len = 1, .splits = 1 },
                .{ .q_len = 1, .splits = 16 },
                .{ .q_len = 2, .splits = 8 },
                .{ .q_len = 2, .splits = 16 },
                .{ .q_len = 4, .splits = 8 },
                .{ .q_len = 4, .splits = 16 },
                .{ .q_len = 8, .splits = 8 },
            };
            for (cases) |c| {
                const pos_off: usize = kv_len - c.q_len;
                const max_sel: usize = 12;

                const q_in = try allocator.alloc(f32, c.q_len * n_heads * hd);
                defer allocator.free(q_in);
                for (q_in) |*v| v.* = (rand.float(f32) - 0.5) * 0.8;

                const sel_blocks = try allocator.alloc(u32, c.q_len * max_sel);
                defer allocator.free(sel_blocks);
                const num_sel = try allocator.alloc(u32, c.q_len);
                defer allocator.free(num_sel);
                for (0..c.q_len) |qi| {
                    num_sel[qi] = 10;
                    const chosen = [_]u32{ 0, 2, 3, 5, 7, 9, 11, 13, 15, 16 };
                    for (chosen, 0..) |blk, bi| sel_blocks[qi * max_sel + bi] = blk;
                }

                var b_q = try device.allocShared(q_in.len * 4);
                defer b_q.deinit();
                try b_q.writeSlice(f32, q_in);
                var b_sel = try device.allocShared(sel_blocks.len * 4);
                defer b_sel.deinit();
                try b_sel.writeSlice(u32, sel_blocks);
                var b_nsel = try device.allocShared(num_sel.len * 4);
                defer b_nsel.deinit();
                try b_nsel.writeSlice(u32, num_sel);
                const part_slots = c.q_len * n_heads * c.splits;
                var b_pout = try device.allocShared(part_slots * hd * 4);
                defer b_pout.deinit();
                var b_pml = try device.allocShared(part_slots * 2 * 4);
                defer b_pml.deinit();
                var b_sp_ref = try device.allocShared(c.q_len * n_heads * hd * 4);
                defer b_sp_ref.deinit();
                var b_sp_got = try device.allocShared(c.q_len * n_heads * hd * 4);
                defer b_sp_got.deinit();
                var b_dn_ref = try device.allocShared(c.q_len * n_heads * hd * 4);
                defer b_dn_ref.deinit();
                var b_dn_got = try device.allocShared(c.q_len * n_heads * hd * 4);
                defer b_dn_got.deinit();

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try q4_k.encodeQsaSdpaSplitK(&enc, bs(&b_q), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_sel), bs(&b_nsel), bs(&b_pout), bs(&b_pml), bs(&b_sp_ref), c.q_len, kv_len, n_heads, n_kv, hd, pos_off, compress_r, max_seq, max_sel, c.splits);
                    enc.memoryBarrier();
                    try q4_k.encodeQsaSdpaSplitKGqa2I8(&enc, bs(&b_q), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_sel), bs(&b_nsel), bs(&b_pout), bs(&b_pml), bs(&b_sp_got), c.q_len, kv_len, n_heads, n_kv, hd, pos_off, compress_r, max_seq, max_sel, c.splits);
                    enc.memoryBarrier();
                    try q4_k.encodeQsaSdpaDenseSplitKI8(&enc, bs(&b_q), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_pout), bs(&b_pml), bs(&b_dn_ref), c.q_len, kv_len, n_heads, n_kv, hd, pos_off, max_seq, c.splits);
                    enc.memoryBarrier();
                    try q4_k.encodeQsaSdpaDenseSplitKGqa2I8(&enc, bs(&b_q), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_pout), bs(&b_pml), bs(&b_dn_got), c.q_len, kv_len, n_heads, n_kv, hd, pos_off, max_seq, c.splits);
                }
                _ = try cmd.commitAndWait(null, "qwen4_17_qsa_gqa2_gqa4");

                try testing.expect(maxAbsDiff(try b_sp_ref.asSliceConst(f32), try b_sp_got.asSliceConst(f32)) <= 1e-4);
                try testing.expect(maxAbsDiff(try b_dn_ref.asSliceConst(f32), try b_dn_got.asSliceConst(f32)) <= 1e-4);
            }

            // 5. 5-Barrier QSA Prefill NAX BQ4 (including `tile_needs_rescale == 0` fast-path) vs Dense Split-K
            if (q4_k.canUseQsaSdpaDensePrefillGqaNax(n_heads, n_kv, hd, true)) {
                const pq_len: usize = 32;
                const pos_off: usize = kv_len - pq_len;
                const q_pre = try allocator.alloc(f32, pq_len * n_heads * hd);
                defer allocator.free(q_pre);
                // First block matches strongly so subsequent tiles trigger `tile_needs_rescale == 0` skip!
                for (0..pq_len) |qi| {
                    for (0..n_heads) |h| {
                        const kvh = h / (n_heads / n_kv);
                        for (0..hd) |d| {
                            q_pre[(qi * n_heads + h) * hd + d] = if (qi < 16) k_in[(0 * n_kv + kvh) * hd + d] * 4.0 else (rand.float(f32) - 0.5) * 0.8;
                        }
                    }
                }
                var b_qp = try device.allocShared(q_pre.len * 4);
                defer b_qp.deinit();
                try b_qp.writeSlice(f32, q_pre);
                var b_po = try device.allocShared(pq_len * n_heads * hd * 4);
                defer b_po.deinit();
                var b_pm = try device.allocShared(pq_len * n_heads * 2 * 4);
                defer b_pm.deinit();
                var b_ref_pre = try device.allocShared(pq_len * n_heads * hd * 4);
                defer b_ref_pre.deinit();
                var b_got_pre = try device.allocShared(pq_len * n_heads * hd * 4);
                defer b_got_pre.deinit();

                var cmd = try device.beginCommandBuffer();
                defer cmd.deinit();
                {
                    var enc = try cmd.beginComputeEncoder();
                    defer enc.end();
                    try q4_k.encodeQsaSdpaDenseSplitKI8(&enc, bs(&b_qp), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_po), bs(&b_pm), bs(&b_ref_pre), pq_len, kv_len, n_heads, n_kv, hd, pos_off, max_seq, 1);
                    try q4_k.encodeQsaSdpaDensePrefillGqaNax(&enc, bs(&b_qp), bs(&b_kc), bs(&b_vc), bs(&b_ks), bs(&b_vs), bs(&b_got_pre), pq_len, kv_len, n_heads, n_kv, hd, pos_off, max_seq, 4);
                }
                _ = try cmd.commitAndWait(null, "qwen4_17_qsa_prefill_bq4");

                const ref_p = try b_ref_pre.asSliceConst(f32);
                const got_p = try b_got_pre.asSliceConst(f32);
                try testing.expect(cosineSimilarity(ref_p, got_p) >= 0.99999);
                try testing.expect(maxAbsDiff(ref_p, got_p) <= 1e-3);
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-18: True continuous batched MoE decode (B=2,4,8 heterogeneous dense+sparse prompts, hd128+dk64, handover) exact parity (0 leaks)" {
    const allocator = testing.allocator;

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        // Exercise BOTH production `dk=dv=128` (fused M=1 Conv+GDN+FWHT) AND generic `dk=dv=64`.
        for ([_]bool{ true, false }) |use_hd128| {
            var cfg = try makeTinyQwen4Config(allocator);
            defer cfg.deinit();
            if (use_hd128) {
                cfg.linear_key_head_dim = 128;
                cfg.linear_value_head_dim = 128;
                cfg.linear_num_key_heads = 2;
                cfg.linear_num_value_heads = 4;
                cfg.head_dim = 64;
            }

            var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, if (use_hd128) 0xB47C_0128 else 0xB47C_0064);
            defer host.deinit();
            var mw = try qwen4.Qwen4MetalWeights.uploadFromHost(allocator, &device, &host);
            defer mw.deinit();

            var batch_sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                .max_seq = 128,
                .initial_kv_cap = 32,
                .max_prefill_chunk = 160,
                .max_verify_tokens = 8,
                .kv_precision = .i8,
                .use_wy64_prefill = false,
            });
            defer batch_sess.deinit();

            // 8 heterogeneous prompts straddling `indexer_budget = 16` so dense & sparse QSA slots
            // execute concurrently in the SAME `decodeBatchStep` call!
            const prompt_lens = [8]usize{ 5, 19, 11, 23, 7, 17, 14, 25 };
            var prompts: [8][25]u32 = undefined;
            for (0..8) |si| {
                for (0..prompt_lens[si]) |ti| {
                    prompts[si][ti] = @intCast(((si + 1) * 13 + ti * 7 + 3) % 110);
                }
            }

            // Compute independent single-stream greedy reference sequences (6 generated tokens each)
            const gen_steps: usize = 6;
            var ref_toks: [8][gen_steps]u32 = undefined;
            for (0..8) |si| {
                var ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
                    .max_seq = 128,
                    .initial_kv_cap = 32,
                    .max_prefill_chunk = 32,
                    .max_verify_tokens = 8,
                    .kv_precision = .i8,
                    .use_wy64_prefill = false,
                });
                defer ref.deinit();
                const lg0 = try ref.prefill(prompts[si][0..prompt_lens[si]]);
                ref_toks[si][0] = argmaxF32(lg0);
                for (1..gen_steps) |step| {
                    ref_toks[si][step] = try ref.decodeStepGreedy(ref_toks[si][step - 1]);
                }
            }

            // Verify B = 2, 4, 8 continuous batched decode against single-stream references!
            for ([_]usize{ 2, 4, 8 }) |batch_b| {
                var slot_ids: [8]usize = undefined;
                var cur_toks: [8]u32 = undefined;
                var got_toks: [8][gen_steps]u32 = undefined;

                for (0..batch_b) |bi| {
                    slot_ids[bi] = bi;
                    try batch_sess.resetBatchSlot(bi);
                    const lg0 = try batch_sess.prefillSlot(bi, prompts[bi][0..prompt_lens[bi]]);
                    const t0 = argmaxF32(lg0);
                    try testing.expectEqual(ref_toks[bi][0], t0);
                    got_toks[bi][0] = t0;
                    cur_toks[bi] = t0;
                }

                // Alternate between full-logits `decodeBatchStep` and GPU-argmax `decodeBatchStepGreedy`!
                for (1..gen_steps) |step| {
                    if ((step & 1) == 1) {
                        const lg_all = try batch_sess.decodeBatchStep(slot_ids[0..batch_b], cur_toks[0..batch_b]);
                        for (0..batch_b) |bi| {
                            const row = lg_all[bi * cfg.vocab_size ..][0..cfg.vocab_size];
                            const tok = argmaxF32(row);
                            got_toks[bi][step] = tok;
                            cur_toks[bi] = tok;
                        }
                    } else {
                        const g_toks = try batch_sess.decodeBatchStepGreedy(slot_ids[0..batch_b], cur_toks[0..batch_b]);
                        for (0..batch_b) |bi| {
                            got_toks[bi][step] = g_toks[bi];
                            cur_toks[bi] = g_toks[bi];
                        }
                    }
                }

                for (0..batch_b) |bi| {
                    try testing.expectEqualSlices(u32, &ref_toks[bi], &got_toks[bi]);
                    try testing.expectEqual(prompt_lens[bi] + (gen_steps - 1), batch_sess.batchSlotPos(bi));
                    batch_sess.releaseBatchSlot(bi);
                }
            }

            // Verify seamless mid-flight handover (`copyFromSessionToBatchSlot`) leaves main session untouched!
            {
                try batch_sess.reset();
                const lg_m0 = try batch_sess.prefill(prompts[0][0..prompt_lens[0]]);
                const m0 = argmaxF32(lg_m0);
                try testing.expectEqual(ref_toks[0][0], m0);
                const m1 = try batch_sess.decodeStepGreedy(m0);
                try testing.expectEqual(ref_toks[0][1], m1);
                const main_pos_before = batch_sess.pos;

                // Hand over main session into slot 0, prefill slot 1, and batch-decode both!
                try batch_sess.copyFromSessionToBatchSlot(0, &batch_sess);
                try batch_sess.resetBatchSlot(1);
                const s1_lg0 = try batch_sess.prefillSlot(1, prompts[1][0..prompt_lens[1]]);
                var cur = [2]u32{ m1, argmaxF32(s1_lg0) };
                try testing.expectEqual(ref_toks[1][0], cur[1]);

                const ids = [2]usize{ 0, 1 };
                for (2..gen_steps) |step| {
                    const out_toks = try batch_sess.decodeBatchStepGreedy(&ids, &cur);
                    try testing.expectEqual(ref_toks[0][step], out_toks[0]);
                    try testing.expectEqual(ref_toks[1][step - 1], out_toks[1]);
                    cur[0] = out_toks[0];
                    cur[1] = out_toks[1];
                }
                batch_sess.releaseBatchSlot(0);
                batch_sess.releaseBatchSlot(1);

                // Main session state MUST remain completely untouched after batching!
                try testing.expectEqual(main_pos_before, batch_sess.pos);
                const main_next = try batch_sess.decodeStepGreedy(m1);
                try testing.expectEqual(ref_toks[0][2], main_next);
            }

            // Verify packed multi-slot prefill (`prefillBatchSlots`) + batched decode across 4 heterogeneous prompts!
            {
                const p_ids = [4]usize{ 0, 1, 2, 3 };
                var p_slices: [4][]const u32 = undefined;
                const comp_flags = [4]bool{ true, true, true, true };
                for (0..4) |bi| {
                    try batch_sess.resetBatchSlot(bi);
                    p_slices[bi] = prompts[bi][0..prompt_lens[bi]];
                }
                const packed_lg = try batch_sess.prefillBatchSlots(&p_ids, &p_slices, &comp_flags);
                try testing.expectEqual(4 * cfg.vocab_size, packed_lg.len);

                var cur_p: [4]u32 = undefined;
                for (0..4) |bi| {
                    const row = packed_lg[bi * cfg.vocab_size ..][0..cfg.vocab_size];
                    cur_p[bi] = argmaxF32(row);
                    try testing.expectEqual(ref_toks[bi][0], cur_p[bi]);
                    try testing.expectEqual(prompt_lens[bi], batch_sess.batchSlotPos(bi));
                }
                for (1..gen_steps) |step| {
                    const g_toks = try batch_sess.decodeBatchStepGreedy(&p_ids, &cur_p);
                    for (0..4) |bi| {
                        try testing.expectEqual(ref_toks[bi][step], g_toks[bi]);
                        cur_p[bi] = g_toks[bi];
                    }
                }
                for (0..4) |bi| batch_sess.releaseBatchSlot(bi);
                try testing.expect(batch_sess.batch_slots[0] != null);
                for (1..4) |bi| try testing.expect(batch_sess.batch_slots[bi] == null);
            }
        }
    }
    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

const SyntheticSafetensorSpec = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    bytes: []u8,
};

fn writeSyntheticHfSafetensorsDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    config_json: []const u8,
    tensors: []const SyntheticSafetensorSpec,
) !void {
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);

    {
        var cf = try dir.createFile(io, "config.json", .{ .truncate = true });
        defer cf.close(io);
        try cf.writeStreamingAll(io, config_json);
    }

    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(allocator);
    var idx_json: std.ArrayList(u8) = .empty;
    defer idx_json.deinit(allocator);

    try hdr.append(allocator, '{');
    try idx_json.appendSlice(allocator, "{\"metadata\":{},\"weight_map\":{");

    var offset: u64 = 0;
    for (tensors, 0..) |t, ti| {
        if (ti > 0) {
            try hdr.append(allocator, ',');
            try idx_json.append(allocator, ',');
        }
        const end = offset + t.bytes.len;
        const idx_entry = try std.fmt.allocPrint(allocator, "\"{s}\":\"model-00001-of-00001.safetensors\"", .{t.name});
        defer allocator.free(idx_entry);
        try idx_json.appendSlice(allocator, idx_entry);

        const prefix = try std.fmt.allocPrint(allocator, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, t.dtype });
        defer allocator.free(prefix);
        try hdr.appendSlice(allocator, prefix);
        for (t.shape, 0..) |dim, di| {
            if (di > 0) try hdr.append(allocator, ',');
            const ds = try std.fmt.allocPrint(allocator, "{d}", .{dim});
            defer allocator.free(ds);
            try hdr.appendSlice(allocator, ds);
        }
        const suffix = try std.fmt.allocPrint(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
        defer allocator.free(suffix);
        try hdr.appendSlice(allocator, suffix);
        offset = end;
    }
    try hdr.append(allocator, '}');
    try idx_json.appendSlice(allocator, "}}");

    {
        var ixf = try dir.createFile(io, "model.safetensors.index.json", .{ .truncate = true });
        defer ixf.close(io);
        try ixf.writeStreamingAll(io, idx_json.items);
    }

    {
        var sf = try dir.createFile(io, "model-00001-of-00001.safetensors", .{ .truncate = true });
        defer sf.close(io);
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, @intCast(hdr.items.len), .little);
        try sf.writeStreamingAll(io, &len_buf);
        try sf.writeStreamingAll(io, hdr.items);
        for (tensors) |t| {
            try sf.writeStreamingAll(io, t.bytes);
        }
    }
}

test "QWEN4-19: Native official HF BF16 conversion with HINT4L MoE + HINT8-PC trunk (sharded Engram, fused+transposed experts, norm fold, stop tokens, 0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    const vocab: usize = 512;
    const d: usize = 256;
    const hc: usize = 2;
    const hc_dim: usize = hc * d; // 512
    const lr: usize = 256;
    const n_exp: usize = 4;
    const moe_ff: usize = 256;
    const sh_ff: usize = 256;
    const gdn_nk: usize = 2;
    const gdn_nv: usize = 4;
    const gdn_dk: usize = 64;
    const gdn_dv: usize = 64;
    const gdn_ck: usize = 4;
    const gdn_conv_dim: usize = 2 * (gdn_nk * gdn_dk) + (gdn_nv * gdn_dv); // 512
    const gdn_val_dim: usize = gdn_nv * gdn_dv; // 256
    const n_h: usize = 4;
    const n_kv: usize = 2;
    const hd: usize = 64;
    const q_dim: usize = n_h * hd; // 256
    const q_proj_out: usize = 2 * q_dim; // 512
    const kv_dim: usize = n_kv * hd; // 128
    const idx_nh: usize = 2;
    const idx_hd: usize = 64;
    const idx_out: usize = (idx_nh + 1) * idx_hd; // 192
    const ple_dim: usize = 256;
    const ple_ck: usize = 4;
    const ngram_heads: usize = 4;
    const ngram_hdim: usize = ple_dim / ngram_heads; // 64
    const vis_d: usize = 64;
    const vis_ff: usize = 128;
    const vis_merge_dim: usize = vis_d * 4;

    const cfg_json =
        \\{
        \\  "model_type": "qwen4_moe",
        \\  "tie_word_embeddings": false,
        \\  "image_token_id": 500,
        \\  "video_token_id": 501,
        \\  "vision_start_token_id": 502,
        \\  "vision_end_token_id": 503,
        \\  "text_config": {
        \\    "model_type": "qwen4_moe_text",
        \\    "dtype": "bfloat16",
        \\    "vocab_size": 512,
        \\    "hidden_size": 256,
        \\    "num_hidden_layers": 2,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 64,
        \\    "linear_num_key_heads": 2,
        \\    "linear_num_value_heads": 4,
        \\    "linear_key_head_dim": 64,
        \\    "linear_value_head_dim": 64,
        \\    "linear_conv_kernel_dim": 4,
        \\    "layer_types": ["linear_attention", "full_attention"],
        \\    "output_gate_type": "sigmoid",
        \\    "hc_count": 2,
        \\    "hc_lowrank": 256,
        \\    "num_experts": 4,
        \\    "num_experts_per_tok": 2,
        \\    "moe_intermediate_size": 256,
        \\    "shared_expert_intermediate_size": 256,
        \\    "indexer_n_heads": 2,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_head_dim": 64,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_budget": 128,
        \\    "ple_layer_ids": [2],
        \\    "ple_embed_dim": 256,
        \\    "ple_conv_kernel_size": 4,
        \\    "ngram_size": 3,
        \\    "heads_per_ngram": 2,
        \\    "ngram_vocab_size_base": 64,
        \\    "mtp_num_hidden_layers": 1,
        \\    "bos_token_id": 1,
        \\    "eos_token_id": 2,
        \\    "rms_norm_eps": 1e-6,
        \\    "partial_rotary_factor": 0.25,
        \\    "rope_theta": 1000000.0
        \\  },
        \\  "vision_config": {
        \\    "depth": 1,
        \\    "hidden_size": 64,
        \\    "intermediate_size": 128,
        \\    "num_heads": 4,
        \\    "in_channels": 3,
        \\    "patch_size": 8,
        \\    "spatial_merge_size": 2,
        \\    "temporal_patch_size": 2,
        \\    "out_hidden_size": 256,
        \\    "num_position_embeddings": 16
        \\  }
        \\}
    ;

    var parsed_cfg = try qwen4.Qwen4Config.parseFromJson(allocator, cfg_json);
    defer parsed_cfg.deinit();
    const hash_spec = qwen4.EngramHashSpec.init(&parsed_cfg, 0);

    var prng = std.Random.DefaultPrng.init(0xBF16_4019);
    const rng = prng.random();

    var specs: std.ArrayList(SyntheticSafetensorSpec) = .empty;
    var owned_names: std.ArrayList([]u8) = .empty;
    var owned_shapes: std.ArrayList([]usize) = .empty;
    defer {
        for (specs.items) |sp| allocator.free(sp.bytes);
        specs.deinit(allocator);
        for (owned_names.items) |n| allocator.free(n);
        owned_names.deinit(allocator);
        for (owned_shapes.items) |sh| allocator.free(sh);
        owned_shapes.deinit(allocator);
    }

    const Builder = struct {
        alloc: std.mem.Allocator,
        rng: std.Random,
        specs: *std.ArrayList(SyntheticSafetensorSpec),
        names: *std.ArrayList([]u8),
        shapes: *std.ArrayList([]usize),

        fn addRaw(self: *@This(), name: []const u8, dtype: []const u8, shape: []const usize, raw: []u8) !void {
            errdefer self.alloc.free(raw);
            const ncopy = try self.alloc.dupe(u8, name);
            errdefer self.alloc.free(ncopy);
            const shcopy = try self.alloc.dupe(usize, shape);
            errdefer self.alloc.free(shcopy);
            try self.names.append(self.alloc, ncopy);
            try self.shapes.append(self.alloc, shcopy);
            try self.specs.append(self.alloc, .{ .name = ncopy, .dtype = dtype, .shape = shcopy, .bytes = raw });
        }

        fn addBf16Const(self: *@This(), name: []const u8, shape: []const usize, val: f32) !void {
            var numel: usize = 1;
            for (shape) |x| numel *= x;
            const raw = try self.alloc.alloc(u8, numel * 2);
            const bv = qwen4.config.f32ToBf16(val);
            for (0..numel) |i| std.mem.writeInt(u16, raw[i * 2 ..][0..2], bv, .little);
            try self.addRaw(name, "BF16", shape, raw);
        }

        fn addF32Const(self: *@This(), name: []const u8, shape: []const usize, val: f32) !void {
            var numel: usize = 1;
            for (shape) |x| numel *= x;
            const raw = try self.alloc.alloc(u8, numel * 4);
            const bits: u32 = @bitCast(val);
            for (0..numel) |i| std.mem.writeInt(u32, raw[i * 4 ..][0..4], bits, .little);
            try self.addRaw(name, "F32", shape, raw);
        }

        fn addI64Slice(self: *@This(), name: []const u8, vals: []const i64) !void {
            const raw = try self.alloc.alloc(u8, vals.len * 8);
            for (vals, 0..) |v, i| std.mem.writeInt(i64, raw[i * 8 ..][0..8], v, .little);
            try self.addRaw(name, "I64", &.{vals.len}, raw);
        }

        fn addBf16Rand(self: *@This(), name: []const u8, shape: []const usize, scale: f32) !void {
            var numel: usize = 1;
            for (shape) |x| numel *= x;
            const raw = try self.alloc.alloc(u8, numel * 2);
            for (0..numel) |i| {
                const v = (self.rng.float(f32) * 2.0 - 1.0) * scale;
                const bv = qwen4.config.f32ToBf16(v);
                std.mem.writeInt(u16, raw[i * 2 ..][0..2], bv, .little);
            }
            try self.addRaw(name, "BF16", shape, raw);
        }
    };

    var b = Builder{
        .alloc = allocator,
        .rng = rng,
        .specs = &specs,
        .names = &owned_names,
        .shapes = &owned_shapes,
    };

    try b.addBf16Rand("model.language_model.embed_tokens.weight", &.{ vocab, d }, 0.15);

    for (0..2) |li| {
        var pfx_buf: [64]u8 = undefined;
        const pfx = std.fmt.bufPrint(&pfx_buf, "model.language_model.layers.{d}", .{li}) catch unreachable;
        var nb: [192]u8 = undefined;

        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.hc_norm.weight", .{pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_down.weight", .{pfx}) catch unreachable, &.{ lr, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.block_inject_weight.weight", .{pfx}) catch unreachable, &.{ hc, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_up.weight", .{pfx}) catch unreachable, &.{ hc_dim, lr }, 0.08);

        if (li == 0) {
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_qkv.weight", .{pfx}) catch unreachable, &.{ gdn_conv_dim, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_z.weight", .{pfx}) catch unreachable, &.{ gdn_val_dim, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_b.weight", .{pfx}) catch unreachable, &.{ gdn_nv, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.in_proj_a.weight", .{pfx}) catch unreachable, &.{ gdn_nv, d }, 0.08);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.conv1d.weight", .{pfx}) catch unreachable, &.{ gdn_conv_dim, 1, gdn_ck }, 0.1);
            try b.addF32Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.dt_bias", .{pfx}) catch unreachable, &.{gdn_nv}, 0.0);
            try b.addF32Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.A_log", .{pfx}) catch unreachable, &.{gdn_nv}, -1.0);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.linear_attn.norm.weight", .{pfx}) catch unreachable, &.{gdn_dv}, 1.0);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.linear_attn.out_proj.weight", .{pfx}) catch unreachable, &.{ d, gdn_val_dim }, 0.08);
        } else {
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.q_proj.weight", .{pfx}) catch unreachable, &.{ q_proj_out, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.k_proj.weight", .{pfx}) catch unreachable, &.{ kv_dim, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.v_proj.weight", .{pfx}) catch unreachable, &.{ kv_dim, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.o_proj.weight", .{pfx}) catch unreachable, &.{ d, q_dim }, 0.08);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.q_norm.weight", .{pfx}) catch unreachable, &.{hd}, 0.05);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.k_norm.weight", .{pfx}) catch unreachable, &.{hd}, 0.05);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.index_qk_proj.weight", .{pfx}) catch unreachable, &.{ idx_out, d }, 0.08);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.q_layernorm.weight", .{pfx}) catch unreachable, &.{idx_hd}, 0.05);
            try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.k_layernorm.weight", .{pfx}) catch unreachable, &.{idx_hd}, 0.05);
        }

        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.hc_norm.weight", .{pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_down.weight", .{pfx}) catch unreachable, &.{ lr, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.block_inject_weight.weight", .{pfx}) catch unreachable, &.{ hc, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_up.weight", .{pfx}) catch unreachable, &.{ hc_dim, lr }, 0.08);

        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.gate.weight", .{pfx}) catch unreachable, &.{ n_exp, d }, 0.1);
        if (li == 0) {
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj", .{pfx}) catch unreachable, &.{ n_exp, 2 * moe_ff, d }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj", .{pfx}) catch unreachable, &.{ n_exp, d, moe_ff }, 0.08);
        } else {
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj", .{pfx}) catch unreachable, &.{ n_exp, d, 2 * moe_ff }, 0.08);
            try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj", .{pfx}) catch unreachable, &.{ n_exp, moe_ff, d }, 0.08);
        }
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.gate_proj.weight", .{pfx}) catch unreachable, &.{ sh_ff, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.up_proj.weight", .{pfx}) catch unreachable, &.{ sh_ff, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.down_proj.weight", .{pfx}) catch unreachable, &.{ d, sh_ff }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert_gate.weight", .{pfx}) catch unreachable, &.{ 1, d }, 0.1);
    }

    {
        const ple_pfx = "model.language_model.layers.1.ple";
        var nb: [192]u8 = undefined;
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.key_proj.weight", .{ple_pfx}) catch unreachable, &.{ hc_dim, ple_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.value_proj.weight", .{ple_pfx}) catch unreachable, &.{ d, ple_dim }, 0.08);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.norm_key.weight", .{ple_pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.norm_query.weight", .{ple_pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.norm_conv.weight", .{ple_pfx}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.conv1d.weight", .{ple_pfx}) catch unreachable, &.{ hc_dim, 1, ple_ck }, 0.1);

        var head_offs: [ngram_heads]i64 = undefined;
        var head_vszs: [ngram_heads]i64 = undefined;
        var total_ng_rows: usize = 0;
        for (0..ngram_heads) |h| {
            head_offs[h] = @intCast(total_ng_rows);
            head_vszs[h] = @intCast(hash_spec.head_vocab_sizes[h]);
            total_ng_rows += @intCast(hash_spec.head_vocab_sizes[h]);
        }
        var muls: [3]i64 = undefined;
        for (0..3) |i| muls[i] = @intCast(hash_spec.multipliers[i]);

        try b.addI64Slice(std.fmt.bufPrint(&nb, "{s}.ple_embedding.layer_multipliers", .{ple_pfx}) catch unreachable, &muls);
        try b.addI64Slice(std.fmt.bufPrint(&nb, "{s}.ple_embedding.ngram_heads_offsets", .{ple_pfx}) catch unreachable, &head_offs);
        try b.addI64Slice(std.fmt.bufPrint(&nb, "{s}.ple_embedding.ngram_heads_vocab_sizes", .{ple_pfx}) catch unreachable, &head_vszs);

        const num_shards: usize = 4;
        const rows_per_shard = (total_ng_rows + num_shards - 1) / num_shards;
        for (0..num_shards) |si| {
            try b.addBf16Rand(
                std.fmt.bufPrint(&nb, "{s}.ple_embedding.ngram_embedding.shard_{d}.weight", .{ ple_pfx, si }) catch unreachable,
                &.{ rows_per_shard, ngram_hdim },
                0.2,
            );
        }
    }

    try b.addBf16Const("model.language_model.hyper_connection_mixer.hc_norm.weight", &.{hc_dim}, 0.05);
    try b.addBf16Rand("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", &.{ lr, hc_dim }, 0.08);
    try b.addBf16Rand("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", &.{ hc_dim, lr }, 0.08);
    try b.addBf16Rand("lm_head.weight", &.{ vocab, d }, 0.08);

    {
        var nb: [192]u8 = undefined;
        try b.addBf16Const("mtp.pre_fc_norm_embedding.weight", &.{d}, 0.05);
        try b.addBf16Const("mtp.pre_fc_norm_hidden.weight", &.{hc_dim}, 0.05);
        try b.addBf16Rand("mtp.fc_embedding.weight", &.{ d, d }, 0.08);
        try b.addBf16Rand("mtp.fc_hidden.weight", &.{ d, d }, 0.08);
        const mp = "mtp.layers.0";
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.hc_norm.weight", .{mp}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_down.weight", .{mp}) catch unreachable, &.{ lr, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.block_inject_weight.weight", .{mp}) catch unreachable, &.{ hc, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.attn_hyper_connection.input_mix_weight_up.weight", .{mp}) catch unreachable, &.{ hc_dim, lr }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.q_proj.weight", .{mp}) catch unreachable, &.{ q_proj_out, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.k_proj.weight", .{mp}) catch unreachable, &.{ kv_dim, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.v_proj.weight", .{mp}) catch unreachable, &.{ kv_dim, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.o_proj.weight", .{mp}) catch unreachable, &.{ d, q_dim }, 0.08);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.q_norm.weight", .{mp}) catch unreachable, &.{hd}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.k_norm.weight", .{mp}) catch unreachable, &.{hd}, 0.05);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.index_qk_proj.weight", .{mp}) catch unreachable, &.{ idx_out, d }, 0.08);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.q_layernorm.weight", .{mp}) catch unreachable, &.{idx_hd}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.self_attn.indexer.k_layernorm.weight", .{mp}) catch unreachable, &.{idx_hd}, 0.05);
        try b.addBf16Const(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.hc_norm.weight", .{mp}) catch unreachable, &.{hc_dim}, 0.05);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_down.weight", .{mp}) catch unreachable, &.{ lr, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.block_inject_weight.weight", .{mp}) catch unreachable, &.{ hc, hc_dim }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp_hyper_connection.input_mix_weight_up.weight", .{mp}) catch unreachable, &.{ hc_dim, lr }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.gate.weight", .{mp}) catch unreachable, &.{ n_exp, d }, 0.1);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.gate_up_proj", .{mp}) catch unreachable, &.{ n_exp, 2 * moe_ff, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.experts.down_proj", .{mp}) catch unreachable, &.{ n_exp, d, moe_ff }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.gate_proj.weight", .{mp}) catch unreachable, &.{ sh_ff, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.up_proj.weight", .{mp}) catch unreachable, &.{ sh_ff, d }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert.down_proj.weight", .{mp}) catch unreachable, &.{ d, sh_ff }, 0.08);
        try b.addBf16Rand(std.fmt.bufPrint(&nb, "{s}.mlp.shared_expert_gate.weight", .{mp}) catch unreachable, &.{ 1, d }, 0.1);
        try b.addBf16Const("mtp.hyper_connection_mixer.hc_norm.weight", &.{hc_dim}, 0.05);
        try b.addBf16Rand("mtp.hyper_connection_mixer.input_mix_weight_down.weight", &.{ lr, hc_dim }, 0.08);
        try b.addBf16Rand("mtp.hyper_connection_mixer.input_mix_weight_up.weight", &.{ hc_dim, lr }, 0.08);
    }

    {
        try b.addBf16Rand("model.visual.patch_embed.proj.weight", &.{ vis_d, 3, 2, 8, 8 }, 0.05);
        try b.addBf16Const("model.visual.patch_embed.proj.bias", &.{vis_d}, 0.0);
        try b.addBf16Rand("model.visual.pos_embed.weight", &.{ 16, vis_d }, 0.05);
        try b.addBf16Const("model.visual.blocks.0.norm1.weight", &.{vis_d}, 1.0);
        try b.addBf16Const("model.visual.blocks.0.norm1.bias", &.{vis_d}, 0.0);
        try b.addBf16Rand("model.visual.blocks.0.attn.qkv.weight", &.{ 3 * vis_d, vis_d }, 0.05);
        try b.addBf16Const("model.visual.blocks.0.attn.qkv.bias", &.{3 * vis_d}, 0.0);
        try b.addBf16Rand("model.visual.blocks.0.attn.proj.weight", &.{ vis_d, vis_d }, 0.05);
        try b.addBf16Const("model.visual.blocks.0.attn.proj.bias", &.{vis_d}, 0.0);
        try b.addBf16Const("model.visual.blocks.0.norm2.weight", &.{vis_d}, 1.0);
        try b.addBf16Const("model.visual.blocks.0.norm2.bias", &.{vis_d}, 0.0);
        try b.addBf16Rand("model.visual.blocks.0.mlp.linear_fc1.weight", &.{ vis_ff, vis_d }, 0.05);
        try b.addBf16Const("model.visual.blocks.0.mlp.linear_fc1.bias", &.{vis_ff}, 0.0);
        try b.addBf16Rand("model.visual.blocks.0.mlp.linear_fc2.weight", &.{ vis_d, vis_ff }, 0.05);
        try b.addBf16Const("model.visual.blocks.0.mlp.linear_fc2.bias", &.{vis_d}, 0.0);
        try b.addBf16Const("model.visual.merger.norm.weight", &.{vis_d}, 1.0);
        try b.addBf16Const("model.visual.merger.norm.bias", &.{vis_d}, 0.0);
        try b.addBf16Rand("model.visual.merger.linear_fc1.weight", &.{ vis_merge_dim, vis_merge_dim }, 0.05);
        try b.addBf16Const("model.visual.merger.linear_fc1.bias", &.{vis_merge_dim}, 0.0);
        try b.addBf16Rand("model.visual.merger.linear_fc2.weight", &.{ d, vis_merge_dim }, 0.05);
        try b.addBf16Const("model.visual.merger.linear_fc2.bias", &.{d}, 0.0);
    }

    const src_dir = "zig-out/test_q4_bf16_hf_hint4l_src";
    const h4l_path = "zig-out/test_q4_bf16_hf_hint4l.rfrt";
    const nomtp_path = "zig-out/test_q4_bf16_hf_nomtp.rfrt";
    defer {
        dir.deleteTree(io, src_dir) catch {};
        dir.deleteFile(io, h4l_path) catch {};
        dir.deleteFile(io, nomtp_path) catch {};
    }

    try writeSyntheticHfSafetensorsDir(allocator, io, src_dir, cfg_json, specs.items);
    {
        var sdir = try dir.openDir(io, src_dir, .{});
        defer sdir.close(io);
        var gf = try sdir.createFile(io, "generation_config.json", .{ .truncate = true });
        defer gf.close(io);
        try gf.writeStreamingAll(io, "{\"eos_token_id\": [510, 2]}");
    }

    // 1. Convert BF16 HF dir with `--moe-hint4l` (routed experts = HINT4L u4_nf4, trunk = HINT8-PC i8)
    const rep_h4l = try qwen4.convert.convertMlxDirToRfrtWithOptions(
        allocator,
        &device,
        dir,
        io,
        src_dir,
        h4l_path,
        null,
        .{ .moe_hint4l = true, .include_vision = true },
    );
    try testing.expect(rep_h4l.has_ple);
    try testing.expect(rep_h4l.has_mtp);
    try testing.expect(rep_h4l.has_vision);
    try testing.expect(rep_h4l.mtp_norms_folded);
    try testing.expectEqual(@as(usize, ngram_heads * 3), rep_h4l.host_mmap_tensors);

    {
        var rfrt = try qwen4.Q4RfrtFile.open(allocator, dir, io, h4l_path);
        defer rfrt.deinit();
        try testing.expect((rfrt.header.flags & qwen4.rfrt_io.FLAG_Q4_HINT8_PC) != 0);
        try testing.expect((rfrt.header.flags & qwen4.rfrt_io.FLAG_Q4_MOE_HINT4L) != 0);
        try testing.expectEqual(@as(usize, 2), rfrt.header.config.stop_token_count);
        try testing.expectEqual(@as(u32, 510), rfrt.header.config.stop_token_ids[0]);
        try testing.expectEqual(@as(u32, 2), rfrt.header.config.stop_token_ids[1]);

        // Verify routed MoE experts (both direct L0 and transposed L1) are 4-bit HINT4L (`u4_nf4`)
        for ([_][]const u8{ "L0", "L1", "mtp.L0" }) |lp| {
            var nb: [64]u8 = undefined;
            const eg = try rfrt.require(std.fmt.bufPrint(&nb, "{s}.moe.exp_gate.weight", .{lp}) catch unreachable);
            const eu = try rfrt.require(std.fmt.bufPrint(&nb, "{s}.moe.exp_up.weight", .{lp}) catch unreachable);
            const ed = try rfrt.require(std.fmt.bufPrint(&nb, "{s}.moe.exp_down.weight", .{lp}) catch unreachable);
            try testing.expectEqual(qwen4.rfrt_io.Q4DType.u4_nf4, eg.dtype);
            try testing.expectEqual(qwen4.rfrt_io.Q4DType.u4_nf4, eu.dtype);
            try testing.expectEqual(qwen4.rfrt_io.Q4DType.u4_nf4, ed.dtype);
            try testing.expectEqual(@as(u64, n_exp * moe_ff * (d / 2)), eg.byte_len);
            try testing.expectEqual(@as(u64, n_exp * moe_ff * (d / 2)), eu.byte_len);
            try testing.expectEqual(@as(u64, n_exp * d * (moe_ff / 2)), ed.byte_len);

            const sg = try rfrt.require(std.fmt.bufPrint(&nb, "{s}.moe.exp_gate.scales", .{lp}) catch unreachable);
            try testing.expectEqual(qwen4.rfrt_io.Q4DType.f32, sg.dtype);
            try testing.expectEqual(@as(u64, n_exp * (d / 256) * moe_ff * 4), sg.byte_len);

            // Shared experts stay HINT8-PC (`i8`)
            const shg = try rfrt.require(std.fmt.bufPrint(&nb, "{s}.moe.sh_gate.weight", .{lp}) catch unreachable);
            try testing.expectEqual(qwen4.rfrt_io.Q4DType.i8, shg.dtype);
        }
        try testing.expectEqual(qwen4.rfrt_io.Q4DType.i8, (try rfrt.require("L0.gdn.qkv.weight")).dtype);
        try testing.expectEqual(qwen4.rfrt_io.Q4DType.i8, (try rfrt.require("L1.attn.q.weight")).dtype);

        // Auto-folded zero-centered norm (`0.05 -> 1.05`)
        const norm_ent = try rfrt.require("L0.attn_hc.hc_norm");
        const norm_raw = try allocator.alloc(u8, @intCast(norm_ent.byte_len));
        defer allocator.free(norm_raw);
        try rfrt.readEntryInto(norm_ent, norm_raw);
        const norm_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, norm_raw));
        try testing.expectApproxEqAbs(@as(f32, 1.05), qwen4.config.bf16ToF32(norm_u16[0]), 0.02);
    }

    // 2. Load into Metal weights + run prefill & decode (with sharded Engram mmap, HINT4L MoE, vision)
    {
        var q4_kernels = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_kernels.deinit();
        var q38_kernels = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_kernels.deinit();
        var weights = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, h4l_path);
        defer weights.deinit();
        try testing.expect(weights.layers[0].moe.is_hint4l);
        try testing.expect(weights.layers[1].moe.is_hint4l);
        try testing.expect(weights.engram_mmap != null);
        try testing.expect(weights.vision != null);

        var sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_kernels, &q38_kernels, &weights, .{
            .max_seq = 64,
            .kv_precision = .i8,
        });
        defer sess.deinit();

        const prompt = [_]u32{ 1, 17, 42, 99, 123 };
        const logits0 = try sess.prefill(&prompt);
        try testing.expectEqual(vocab, logits0.len);
        for (logits0) |v| try testing.expect(std.math.isFinite(v));
        const next_tok = try sess.decodeStepGreedy(42);
        try testing.expect(next_tok < vocab);
    }

    // 3. Verify `--no-mtp` (`include_mtp = false`) & `--no-vision` (`include_vision = false`)
    {
        const rep_nomtp = try qwen4.convert.convertMlxDirToRfrtWithOptions(
            allocator,
            &device,
            dir,
            io,
            src_dir,
            nomtp_path,
            null,
            .{ .moe_hint4l = true, .include_vision = false, .include_mtp = false },
        );
        try testing.expect(!rep_nomtp.has_mtp);
        try testing.expect(!rep_nomtp.has_vision);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-20: QSA Fix A (idx_raw_k tail + rollback/checkpoint) & Fix B (idx_scores_buf 256-tile) 0-ULP parity" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    {
        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();

        // 1. Kernel-level 0-ULP check for QSA score+select tiling (M=259 -> 224 + 35 vs untiled M=259)
        const m_total: usize = 259;
        const pos_off: usize = 17;
        const kv_len: usize = pos_off + m_total;
        const idx_nh: usize = 4;
        const idx_hd: usize = 128;
        const r: usize = 4;
        const block_topk: usize = 16;
        const max_complete: usize = kv_len / r;
        const max_sel: usize = block_topk + 1;

        var iq_buf = try device.allocShared(m_total * idx_nh * idx_hd * @sizeOf(f32));
        defer iq_buf.deinit();
        var bk_buf = try device.allocShared(max_complete * idx_hd * @sizeOf(f16));
        defer bk_buf.deinit();
        var scores_ref = try device.allocPrivate(m_total * max_complete * @sizeOf(f32));
        defer scores_ref.deinit();
        var scores_tile = try device.allocPrivate(256 * max_complete * @sizeOf(f32));
        defer scores_tile.deinit();
        var sel_ref = try device.allocShared(m_total * max_sel * @sizeOf(u32));
        defer sel_ref.deinit();
        var nsel_ref = try device.allocShared(m_total * @sizeOf(u32));
        defer nsel_ref.deinit();
        var sel_tile = try device.allocShared(m_total * max_sel * @sizeOf(u32));
        defer sel_tile.deinit();
        var nsel_tile = try device.allocShared(m_total * @sizeOf(u32));
        defer nsel_tile.deinit();

        var rng = std.Random.DefaultPrng.init(0x2026_1214);
        const rnd = rng.random();
        const iq_s = try iq_buf.asSliceMut(f32);
        for (iq_s) |*v| v.* = rnd.floatNorm(f32);
        const bk_s = try bk_buf.asSliceMut(u16);
        for (bk_s) |*v| v.* = @bitCast(@as(f16, @floatCast(rnd.floatNorm(f32))));

        {
            var cmd = try device.beginCommandBuffer();
            defer cmd.deinit();
            {
                var enc = try cmd.beginComputeEncoderConcurrent();
                errdefer enc.end();
                try q4_k.encodeQsaScoreBlocksOnly(
                    &enc,
                    metal.BufferSlice.whole(&iq_buf),
                    metal.BufferSlice.whole(&bk_buf),
                    metal.BufferSlice.whole(&scores_ref),
                    m_total,
                    idx_nh,
                    idx_hd,
                    r,
                    block_topk,
                    pos_off,
                    kv_len,
                );
                enc.memoryBarrier();
                try q4_k.encodeQsaSelectTopkOnly(
                    &enc,
                    metal.BufferSlice.whole(&scores_ref),
                    metal.BufferSlice.whole(&sel_ref),
                    metal.BufferSlice.whole(&nsel_ref),
                    m_total,
                    idx_nh,
                    idx_hd,
                    r,
                    block_topk,
                    pos_off,
                    kv_len,
                );
                enc.memoryBarrier();

                const iq_row_bytes: u64 = idx_nh * idx_hd * @sizeOf(f32);
                const sel_row_bytes: u64 = max_sel * @sizeOf(u32);
                const splits = [_]usize{ 224, 35 };
                var q_off: usize = 0;
                for (splits) |q_len| {
                    const q_off64: u64 = @intCast(q_off);
                    try q4_k.encodeQsaScoreBlocksOnly(
                        &enc,
                        metal.BufferSlice.at(&iq_buf, q_off64 * iq_row_bytes),
                        metal.BufferSlice.whole(&bk_buf),
                        metal.BufferSlice.whole(&scores_tile),
                        q_len,
                        idx_nh,
                        idx_hd,
                        r,
                        block_topk,
                        pos_off + q_off,
                        kv_len,
                    );
                    enc.memoryBarrier();
                    try q4_k.encodeQsaSelectTopkOnly(
                        &enc,
                        metal.BufferSlice.whole(&scores_tile),
                        metal.BufferSlice.at(&sel_tile, q_off64 * sel_row_bytes),
                        metal.BufferSlice.at(&nsel_tile, q_off64 * @sizeOf(u32)),
                        q_len,
                        idx_nh,
                        idx_hd,
                        r,
                        block_topk,
                        pos_off + q_off,
                        kv_len,
                    );
                    enc.memoryBarrier();
                    q_off += q_len;
                }
                enc.end();
            }
            _ = try cmd.commitAndWait(null, "test_qsa_tile_0ulp");
        }

        const n_ref = try nsel_ref.asSliceConst(u32);
        const n_til = try nsel_tile.asSliceConst(u32);
        try testing.expectEqualSlices(u32, n_ref, n_til);
        const s_ref = try sel_ref.asSliceConst(u32);
        const s_til = try sel_tile.asSliceConst(u32);
        for (0..m_total) |row| {
            const cnt = n_ref[row];
            try testing.expectEqualSlices(
                u32,
                s_ref[row * max_sel ..][0..cnt],
                s_til[row * max_sel ..][0..cnt],
            );
        }

        // 2. End-to-end session test: >256 prefill + partial-block checkpoint + verify rollback across block boundary
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        cfg.max_position_embeddings = 512;

        var host_w = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x2026_1215);
        defer host_w.deinit();

        const tmp_path = "zig-out/test-qwen4-fixab.rfrt";
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, tmp_path, &host_w);
        defer dir.deleteFile(io, tmp_path) catch {};

        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();
        var metal_w = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, tmp_path);
        defer metal_w.deinit();

        var cpu = try qwen4.Qwen4CpuSession.init(allocator, &host_w, 512);
        defer cpu.deinit();
        var gpu = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &metal_w, .{
            .max_seq = 512,
            .max_prefill_chunk = 512,
            .max_verify_tokens = 8,
            .kv_precision = .i8,
        });
        defer gpu.deinit();

        // 261 tokens (pos % 4 == 1) -> tests 256-tile AND leaves 1-token tail
        var prompt: [261]u32 = undefined;
        for (&prompt, 0..) |*p, i| p.* = @intCast((i * 7 + 3) % 100);

        const cpu_p = try cpu.prefill(&prompt);
        const gpu_p = try gpu.prefill(&prompt);
        try testing.expect(cosineSimilarity(cpu_p, gpu_p) >= 0.99);

        // Save checkpoint at pos=261 (tail=1), advance past block boundary (261 -> 266), then restore to 261
        try gpu.savePrefixCheckpoint(0);
        for (0..5) |step| {
            _ = try gpu.decodeStep(@intCast(10 + step));
        }
        try gpu.restorePrefixCheckpoint(0);

        // Verify M=6 crossing block boundary (261..266), rollback to acc=2 (pos=263, tail=3), then cross block at 264!
        try gpu.snapshotState();
        const draft = [_]u32{ 21, 22, 23, 24, 25, 26 };
        _ = try gpu.verifyDraftTokens(&draft);
        try gpu.restoreStateTo(2);

        _ = try cpu.decodeStep(21);
        _ = try cpu.decodeStep(22);
        const cpu_next3 = try cpu.decodeStep(23);
        const gpu_next3 = try gpu.decodeStep(23);
        try testing.expect(cosineSimilarity(cpu_next3, gpu_next3) >= 0.985);
        const cpu_next4 = try cpu.decodeStep(24);
        const gpu_next4 = try gpu.decodeStep(24);
        try testing.expect(cosineSimilarity(cpu_next4, gpu_next4) >= 0.985);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-21: SSD KV disk cache save/reset/load 0-ULP parity, model_fingerprint isolation, prune TTL/LRU, & Qwen4ServeEngine persistence (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    const cache_dir = "zig-out/test-kv-disk-cache";
    const srv_cache_dir = "zig-out/test-kv-disk-cache-srv";
    const rfrt_a_path = "zig-out/test-kv-disk-a.rfrt";
    const rfrt_b_path = "zig-out/test-kv-disk-b.rfrt";
    dir.deleteTree(io, cache_dir) catch {};
    dir.deleteTree(io, srv_cache_dir) catch {};
    defer dir.deleteTree(io, cache_dir) catch {};
    defer dir.deleteTree(io, srv_cache_dir) catch {};
    defer dir.deleteFile(io, rfrt_a_path) catch {};
    defer dir.deleteFile(io, rfrt_b_path) catch {};

    {
        var cfg_a = try makeTinyQwen4Config(allocator);
        defer cfg_a.deinit();
        cfg_a.has_mtp = true;
        cfg_a.max_position_embeddings = 4096;

        var host_a = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg_a, 0xCAFE_2101);
        defer host_a.deinit();
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, rfrt_a_path, &host_a);

        // Distinct model config B -> distinct model_fingerprint
        var cfg_b = try makeTinyQwen4Config(allocator);
        defer cfg_b.deinit();
        cfg_b.has_mtp = false;
        cfg_b.max_position_embeddings = 256;
        var host_b = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg_b, 0xCAFE_2102);
        defer host_b.deinit();
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, rfrt_b_path, &host_b);

        var q4_k = try qwen4.Qwen4KernelLib.init(&device);
        defer q4_k.deinit();
        var q38_k = try qwen38.Qwen38KernelLib.init(&device);
        defer q38_k.deinit();

        var weights_a = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, rfrt_a_path);
        defer weights_a.deinit();
        var weights_b = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, rfrt_b_path);
        defer weights_b.deinit();

        try testing.expect(weights_a.model_fingerprint != 0);
        try testing.expect(weights_a.model_fingerprint != weights_b.model_fingerprint);

        // 0. Verify CLI flags & defaults for `refract serve --kv-cache-*`
        {
            const cmd_def = try refract.cli.parseArgs(&.{ "serve", "--model", "m.rfrt" });
            try testing.expect(cmd_def.serve.kv_cache_dir == null);
            try testing.expectEqual(@as(u32, 7), cmd_def.serve.kv_cache_ttl_days);
            try testing.expectEqual(@as(u64, 50), cmd_def.serve.kv_cache_max_gib);
            try testing.expectEqual(@as(usize, 4096), cmd_def.serve.kv_cache_min_tokens);

            const cmd_kv = try refract.cli.parseArgs(&.{
                "serve",
                "--model",
                "m.rfrt",
                "--kv-cache-dir",
                cache_dir,
                "--kv-cache-ttl-days",
                "14",
                "--kv-cache-max-gib",
                "120",
                "--kv-cache-min-tokens",
                "8192",
            });
            try testing.expectEqualStrings(cache_dir, cmd_kv.serve.kv_cache_dir.?);
            try testing.expectEqual(@as(u32, 14), cmd_kv.serve.kv_cache_ttl_days);
            try testing.expectEqual(@as(u64, 120), cmd_kv.serve.kv_cache_max_gib);
            try testing.expectEqual(@as(usize, 8192), cmd_kv.serve.kv_cache_min_tokens);

            try testing.expectError(error.InvalidArgument, refract.cli.parseArgs(&.{ "serve", "--model", "m.rfrt", "--kv-cache-dir", "" }));
            try testing.expectError(error.InvalidArgument, refract.cli.parseArgs(&.{ "serve", "--model", "m.rfrt", "--kv-cache-max-gib", "0" }));
        }

        // 1. 0-ULP save -> reset -> load parity across QSA (block + non-4-aligned tail + capacity growth), GDN, PLE, and MTP
        var sess_ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &weights_a, .{
            .max_seq = 256,
            .initial_kv_cap = 32,
            .max_prefill_chunk = 32,
            .kv_precision = .i8,
        });
        defer sess_ref.deinit();
        sess_ref.setMtpEnabled(true);

        var sess = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &weights_a, .{
            .max_seq = 256,
            .initial_kv_cap = 32,
            .max_prefill_chunk = 32,
            .kv_precision = .i8,
        });
        defer sess.deinit();
        sess.setMtpEnabled(true);

        var full_seq: [48]u32 = undefined;
        for (&full_seq, 0..) |*p, i| p.* = @intCast((i * 11 + 5) % 110);

        const prefix_len: usize = 37; // 37 > initial_kv_cap (32) AND 37 % 4 == 1 (tests tail + sparse QSA > 16)
        const ref_prefill_lg = try allocator.dupe(f32, try sess_ref.prefill(full_seq[0..prefix_len]));
        defer allocator.free(ref_prefill_lg);

        const saved_prefill_lg = try allocator.dupe(f32, try sess.prefill(full_seq[0..prefix_len]));
        defer allocator.free(saved_prefill_lg);
        try testing.expectEqualSlices(u32, @ptrCast(ref_prefill_lg), @ptrCast(saved_prefill_lg));

        const save_37 = try qwen4.kv_disk_cache.save(
            allocator,
            io,
            cache_dir,
            weights_a.model_fingerprint,
            &sess,
            full_seq[0..prefix_len],
            .{ .logits = saved_prefill_lg },
        );
        try testing.expectEqual(prefix_len, save_37.seq_len);

        // Verify no `.tmp.` files remain in cache_dir
        {
            var cdir = try dir.openDir(io, cache_dir, .{ .iterate = true });
            defer cdir.close(io);
            var it = cdir.iterate();
            while (try it.next(io)) |entry| {
                try testing.expect(!std.mem.startsWith(u8, entry.name, ".tmp."));
            }
        }

        // Poison session with reset() + different tokens before restoring from disk
        try sess.reset();
        const noise_prompt = [_]u32{ 91, 92, 93, 94, 95 };
        _ = try sess.prefill(&noise_prompt);
        try sess.reset();

        var match_37 = (try qwen4.kv_disk_cache.findBestMatch(
            allocator,
            io,
            cache_dir,
            weights_a.model_fingerprint,
            .i8,
            full_seq[0..44],
            .{},
        )) orelse return error.TestUnexpectedResult;
        defer match_37.deinit(allocator);
        try testing.expectEqual(prefix_len, match_37.match_len);
        try testing.expect(match_37.has_logits);

        const loaded_logits = try allocator.alloc(f32, weights_a.config.vocab_size);
        defer allocator.free(loaded_logits);
        const load_res = try qwen4.kv_disk_cache.load(allocator, io, match_37.file_path, &sess, .{
            .expected_fingerprint = weights_a.model_fingerprint,
            .logits_out = loaded_logits,
        });
        try testing.expectEqual(prefix_len, load_res.seq_len);
        try testing.expectEqual(prefix_len, sess.pos);
        try testing.expect(sess.kv_cap >= prefix_len);
        try testing.expect(load_res.loaded_logits);
        // 0-ULP bit-exact restored prefill logits
        try testing.expectEqualSlices(u32, @ptrCast(ref_prefill_lg), @ptrCast(loaded_logits));

        // Continue with chunked tail prefill + decodeStep + decodeStepGreedy + MTP draft -> 0-ULP!
        const tail_ref = try allocator.dupe(f32, try sess_ref.prefill(full_seq[prefix_len..42]));
        defer allocator.free(tail_ref);
        const tail_got = try allocator.dupe(f32, try sess.prefill(full_seq[prefix_len..42]));
        defer allocator.free(tail_got);
        try testing.expectEqualSlices(u32, @ptrCast(tail_ref), @ptrCast(tail_got));

        for (42..46) |ti| {
            const dec_ref = try allocator.dupe(f32, try sess_ref.decodeStep(full_seq[ti]));
            defer allocator.free(dec_ref);
            const dec_got = try allocator.dupe(f32, try sess.decodeStep(full_seq[ti]));
            defer allocator.free(dec_got);
            try testing.expectEqualSlices(u32, @ptrCast(dec_ref), @ptrCast(dec_got));
        }

        const g_ref = try sess_ref.decodeStepGreedy(full_seq[46]);
        const g_got = try sess.decodeStepGreedy(full_seq[46]);
        try testing.expectEqual(g_ref, g_got);

        const mtp_ref = try sess_ref.mtpDraftStepGreedy(&.{}, g_ref, false);
        const mtp_got = try sess.mtpDraftStepGreedy(&.{}, g_got, false);
        try testing.expectEqual(mtp_ref.token_id, mtp_got.token_id);
        try testing.expectEqual(@as(u32, @bitCast(mtp_ref.prob)), @as(u32, @bitCast(mtp_got.prob)));

        // 2. Longest exact prefix match + model_fingerprint isolation
        try sess.reset();
        _ = try sess.prefill(full_seq[0..17]);
        const save_17 = try qwen4.kv_disk_cache.save(
            allocator,
            io,
            cache_dir,
            weights_a.model_fingerprint,
            &sess,
            full_seq[0..17],
            .{},
        );
        try sess.reset();
        _ = try sess.prefill(full_seq[0..29]);
        const save_29 = try qwen4.kv_disk_cache.save(
            allocator,
            io,
            cache_dir,
            weights_a.model_fingerprint,
            &sess,
            full_seq[0..29],
            .{},
        );

        // Divergent 39-token prefix (mutates token 20) must NOT match `full_seq`!
        var alt_seq = full_seq;
        alt_seq[20] ^= 1;
        try sess.reset();
        _ = try sess.prefill(alt_seq[0..39]);
        _ = try qwen4.kv_disk_cache.save(
            allocator,
            io,
            cache_dir,
            weights_a.model_fingerprint,
            &sess,
            alt_seq[0..39],
            .{},
        );

        // Querying 44 tokens picks 37 (ignoring 17, 29, and divergent 39)
        var m_best44 = (try qwen4.kv_disk_cache.findBestMatch(
            allocator,
            io,
            cache_dir,
            weights_a.model_fingerprint,
            .i8,
            full_seq[0..44],
            .{},
        )) orelse return error.TestUnexpectedResult;
        defer m_best44.deinit(allocator);
        try testing.expectEqual(@as(usize, 37), m_best44.match_len);

        // Querying 25 tokens picks 17 (cannot rewind 29 or 37!)
        var m_best25 = (try qwen4.kv_disk_cache.findBestMatch(
            allocator,
            io,
            cache_dir,
            weights_a.model_fingerprint,
            .i8,
            full_seq[0..25],
            .{},
        )) orelse return error.TestUnexpectedResult;
        defer m_best25.deinit(allocator);
        try testing.expectEqual(@as(usize, 17), m_best25.match_len);

        // Fingerprint isolation: model B must NOT see model A's files, and load rejects mismatch
        try testing.expect((try qwen4.kv_disk_cache.findBestMatch(
            allocator,
            io,
            cache_dir,
            weights_b.model_fingerprint,
            .i8,
            full_seq[0..44],
            .{},
        )) == null);
        try testing.expectError(
            error.ModelMismatch,
            qwen4.kv_disk_cache.load(allocator, io, m_best44.file_path, &sess, .{
                .expected_fingerprint = weights_b.model_fingerprint,
            }),
        );

        // 3. Prune (TTL expiration + LRU max_bytes eviction + load updating mtime)
        const now_sec: i64 = std.Io.Clock.real.now(io).toSeconds();
        const tsFromSec = struct {
            fn call(sec: i64) std.Io.Timestamp {
                return std.Io.Timestamp.fromNanoseconds(@as(i96, sec) * std.time.ns_per_s);
            }
        }.call;
        {
            var cdir = try dir.openDir(io, cache_dir, .{});
            defer cdir.close(io);
            // Make 17 older than 37, then verify load() touches mtime of 17 back to ~now
            var f17 = try cdir.openFile(io, &save_17.file_name, .{ .mode = .read_only });
            try f17.setTimestamps(io, .{
                .access_timestamp = .{ .new = tsFromSec(now_sec - 500) },
                .modify_timestamp = .{ .new = tsFromSec(now_sec - 500) },
            });
            f17.close(io);

            const load17 = try qwen4.kv_disk_cache.load(allocator, io, m_best25.file_path, &sess, .{});
            try testing.expectEqual(@as(usize, 17), load17.seq_len);

            var f17_after = try cdir.openFile(io, &save_17.file_name, .{ .mode = .read_only });
            defer f17_after.close(io);
            const st17 = try f17_after.stat(io);
            try testing.expect(st17.mtime.toSeconds() >= now_sec - 5);

            // Expire 29 via TTL (8 days old) and mark divergent 39 slightly older than 37
            var f29 = try cdir.openFile(io, &save_29.file_name, .{ .mode = .read_only });
            try f29.setTimestamps(io, .{
                .access_timestamp = .{ .new = tsFromSec(now_sec - 8 * 86400) },
                .modify_timestamp = .{ .new = tsFromSec(now_sec - 8 * 86400) },
            });
            f29.close(io);

            const div_hex = qwen4.kv_disk_cache.computePrefixHashHex(weights_a.model_fingerprint, .i8, alt_seq[0..39]);
            const div_name = qwen4.kv_disk_cache.formatCacheFileName(&div_hex);
            var fdiv = try cdir.openFile(io, &div_name, .{ .mode = .read_only });
            try fdiv.setTimestamps(io, .{
                .access_timestamp = .{ .new = tsFromSec(now_sec - 600) },
                .modify_timestamp = .{ .new = tsFromSec(now_sec - 600) },
            });
            fdiv.close(io);

            // Keep 17 older than 37 for LRU quota test
            var f17_lru = try cdir.openFile(io, &save_17.file_name, .{ .mode = .read_only });
            try f17_lru.setTimestamps(io, .{
                .access_timestamp = .{ .new = tsFromSec(now_sec - 300) },
                .modify_timestamp = .{ .new = tsFromSec(now_sec - 300) },
            });
            f17_lru.close(io);

            var f37_lru = try cdir.openFile(io, &save_37.file_name, .{ .mode = .read_only });
            try f37_lru.setTimestamps(io, .{
                .access_timestamp = .{ .new = tsFromSec(now_sec - 5) },
                .modify_timestamp = .{ .new = tsFromSec(now_sec - 5) },
            });
            f37_lru.close(io);
        }

        const ttl_res = try qwen4.kv_disk_cache.prune(allocator, io, cache_dir, 7, std.math.maxInt(u64));
        try testing.expectEqual(@as(usize, 1), ttl_res.deleted_ttl);
        try testing.expectEqual(@as(usize, 3), ttl_res.files_remaining);

        // Enforce quota equal to size of `save_37` -> evicts oldest (`alt_39` and `17`), retains newest `37`!
        const quota_res = try qwen4.kv_disk_cache.prune(allocator, io, cache_dir, 7, save_37.bytes_written);
        try testing.expectEqual(@as(usize, 2), quota_res.deleted_quota);
        try testing.expectEqual(@as(usize, 1), quota_res.files_remaining);
        try testing.expect(quota_res.bytes_remaining <= save_37.bytes_written);

        var m_surv = (try qwen4.kv_disk_cache.findBestMatch(
            allocator,
            io,
            cache_dir,
            weights_a.model_fingerprint,
            .i8,
            full_seq[0..44],
            .{},
        )) orelse return error.TestUnexpectedResult;
        defer m_surv.deinit(allocator);
        try testing.expectEqual(@as(usize, 37), m_surv.match_len);

        // 4. Qwen4ServeEngine end-to-end persistence across restart + throttling + 0-ULP parity
        const Sink = struct {
            alloc: std.mem.Allocator,
            toks: std.ArrayList(u32) = .empty,
            fn push(ctx: *anyopaque, tok: u32, _: ?refract.generation.TokenLogprob) anyerror!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                try self.toks.append(self.alloc, tok);
            }
        };
        var cancel = std.atomic.Value(bool).init(false);
        var stop_srv = std.atomic.Value(bool).init(false);

        var turn2_prompt: std.ArrayList(u32) = .empty;
        defer turn2_prompt.deinit(allocator);
        var turn3_prompt: std.ArrayList(u32) = .empty;
        defer turn3_prompt.deinit(allocator);
        var turn4_prompt: std.ArrayList(u32) = .empty;
        defer turn4_prompt.deinit(allocator);

        const countRfkvFiles = struct {
            fn call(d: std.Io.Dir, io_arg: std.Io, path: []const u8) !usize {
                var sdir = try d.openDir(io_arg, path, .{ .iterate = true });
                defer sdir.close(io_arg);
                var n: usize = 0;
                var it = sdir.iterate();
                while (try it.next(io_arg)) |entry| {
                    if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".rfkv")) n += 1;
                }
                return n;
            }
        }.call;

        {
            var eng1 = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, rfrt_a_path, .{
                .max_context_tokens = 4096,
                .prefill_chunk = 512,
                .kv_precision = .i8,
                .draft_mode = .none,
                .kv_cache_dir = srv_cache_dir,
                .kv_cache_ttl_days = 7,
                .kv_cache_max_gib = 1,
                .kv_cache_min_tokens = 24,
            });
            defer eng1.destroy();

            var s1 = Sink{ .alloc = allocator };
            defer s1.toks.deinit(allocator);
            const out1 = try eng1.runRequest(.{
                .prompt = full_seq[0..29],
                .max_new_tokens = 4,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s1), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 0), out1.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 4), out1.tokens_emitted);

            // Turn 2 grows by only 5 tokens (< 2048) -> MUST throttle (no extra `.rfkv` written!)
            // Note: s1.toks[0..3] were fed into sess to produce s1.toks[3], so active_tokens == full_seq[0..29] ++ s1.toks[0..3] (32 tokens)
            try turn2_prompt.appendSlice(allocator, full_seq[0..29]);
            try turn2_prompt.appendSlice(allocator, s1.toks.items[0..3]);
            try turn2_prompt.appendSlice(allocator, &.{ 51, 52, 53, 54, 55 });

            var s2 = Sink{ .alloc = allocator };
            defer s2.toks.deinit(allocator);
            const out2 = try eng1.runRequest(.{
                .prompt = turn2_prompt.items,
                .max_new_tokens = 2,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s2), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 32), out2.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 1), try countRfkvFiles(dir, io, srv_cache_dir));

            // Turn 3 grows by >= 2048 tokens -> MUST trigger a new disk save (2 `.rfkv` files)!
            try turn3_prompt.appendSlice(allocator, turn2_prompt.items);
            try turn3_prompt.appendSlice(allocator, s2.toks.items[0..1]);
            for (0..2060) |k| {
                try turn3_prompt.append(allocator, @intCast((k * 13 + 7) % 105));
            }
            var s2b = Sink{ .alloc = allocator };
            defer s2b.toks.deinit(allocator);
            const out2b = try eng1.runRequest(.{
                .prompt = turn3_prompt.items,
                .max_new_tokens = 2,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s2b), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 38), out2b.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 2), try countRfkvFiles(dir, io, srv_cache_dir));

            try turn4_prompt.appendSlice(allocator, turn3_prompt.items);
            try turn4_prompt.appendSlice(allocator, s2b.toks.items[0..1]);
            try turn4_prompt.appendSlice(allocator, &.{ 61, 62, 63 });
        }

        // Restart into brand-new engine2 pointing to `srv_cache_dir`:
        // - `turn2_prompt` hits Turn 1's 32-token SSD file
        // - `turn4_prompt` hits Turn 3's 2099-token SSD file
        var s3 = Sink{ .alloc = allocator };
        defer s3.toks.deinit(allocator);
        var s4 = Sink{ .alloc = allocator };
        defer s4.toks.deinit(allocator);
        {
            var eng2 = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, rfrt_a_path, .{
                .max_context_tokens = 4096,
                .prefill_chunk = 512,
                .kv_precision = .i8,
                .draft_mode = .none,
                .kv_cache_dir = srv_cache_dir,
                .kv_cache_ttl_days = 7,
                .kv_cache_max_gib = 1,
                .kv_cache_min_tokens = 24,
            });
            defer eng2.destroy();

            const out3 = try eng2.runRequest(.{
                .prompt = turn2_prompt.items,
                .max_new_tokens = 6,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s3), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 32), out3.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 6), out3.tokens_emitted);

            const out4 = try eng2.runRequest(.{
                .prompt = turn4_prompt.items,
                .max_new_tokens = 6,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s4), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(turn3_prompt.items.len + 1, out4.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 6), out4.tokens_emitted);
        }

        // Compare against uncached fresh reference engine -> bit-exact same generated tokens!
        var s_ref = Sink{ .alloc = allocator };
        defer s_ref.toks.deinit(allocator);
        var s_ref4 = Sink{ .alloc = allocator };
        defer s_ref4.toks.deinit(allocator);
        {
            var ref_eng = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, rfrt_a_path, .{
                .max_context_tokens = 4096,
                .prefill_chunk = 512,
                .kv_precision = .i8,
                .draft_mode = .none,
            });
            defer ref_eng.destroy();

            const out_ref = try ref_eng.runRequest(.{
                .prompt = turn2_prompt.items,
                .max_new_tokens = 6,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s_ref), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 0), out_ref.cached_prompt_tokens);
            try testing.expectEqualSlices(u32, s_ref.toks.items, s3.toks.items);

            // Replay Turn 3 on `ref_eng` (pure RAM, no SSD cache) then Turn 4 -> exact 0-ULP match with `eng2` SSD load!
            var s_ref3 = Sink{ .alloc = allocator };
            defer s_ref3.toks.deinit(allocator);
            _ = try ref_eng.runRequest(.{
                .prompt = turn3_prompt.items,
                .max_new_tokens = 2,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s_ref3), .push_fn = Sink.push },
                .io = io,
            });

            const out_ref4 = try ref_eng.runRequest(.{
                .prompt = turn4_prompt.items,
                .max_new_tokens = 6,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s_ref4), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(turn3_prompt.items.len + 1, out_ref4.cached_prompt_tokens);
            try testing.expectEqualSlices(u32, s_ref4.toks.items, s4.toks.items);
        }

        // 5. DFlash-2 SSD KV persistence across restart (wraparound `seq_len > sliding_window`,
        //    `dflash2_synced = true` after disk HIT, speculative drafting active, 0-ULP parity,
        //    cross-compatibility with `draft_mode = .none`, and mismatch fallback)
        const df_cache_dir = "zig-out/test-kv-disk-cache-df";
        const rfrt_df_path = "zig-out/test-kv-disk-df.rfrt";
        dir.deleteTree(io, df_cache_dir) catch {};
        defer dir.deleteTree(io, df_cache_dir) catch {};
        defer dir.deleteFile(io, rfrt_df_path) catch {};

        const df_cfg = qwen38.dflash2.DFlash2Config{
            .hidden_size = cfg_a.hidden_size,
            .intermediate_size = 512,
            .num_hidden_layers = 2,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 64,
            .vocab_size = cfg_a.vocab_size,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .sliding_window = 32,
            .block_size = 8,
            .conv_kernel_size = 2,
            .conv_group_size = 16,
            .selector_rank = 32,
            .selector_top_k = 8,
            .mask_token_id = 125,
            .target_layer_ids = .{ 0, 2, 0, 0, 0, 0, 0, 0 },
            .num_target_taps = 2,
            .num_target_layers = cfg_a.num_hidden_layers,
        };
        var df_host = try qwen38.dflash2.DFlash2HostWeights.initSynthetic(allocator, df_cfg, 0xDF1A_5421);
        defer df_host.deinit();
        try qwen4.rfrt_io.writeHostWeightsWithDFlash2ToRfrt(allocator, dir, io, rfrt_df_path, &host_a, &df_host);

        var df_turn2_prompt: std.ArrayList(u32) = .empty;
        defer df_turn2_prompt.deinit(allocator);
        var df_turn1_len: usize = 0;

        {
            var eng_df1 = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, rfrt_df_path, .{
                .max_context_tokens = 4096,
                .prefill_chunk = 32,
                .kv_precision = .i8,
                .draft_mode = .cascade,
                .draft_k = 7,
                .dflash2_dir = null,
                .use_wy64_prefill = false,
                .kv_cache_dir = df_cache_dir,
                .kv_cache_ttl_days = 7,
                .kv_cache_max_gib = 1,
                .kv_cache_min_tokens = 24,
            });
            defer eng_df1.destroy();

            var s_df1 = Sink{ .alloc = allocator };
            defer s_df1.toks.deinit(allocator);
            const out_df1 = try eng_df1.runRequest(.{
                .prompt = &full_seq, // 48 > sliding_window (32) -> tests ring wraparound!
                .max_new_tokens = 8,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s_df1), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(@as(usize, 0), out_df1.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 8), out_df1.tokens_emitted);
            try testing.expect(eng_df1.dflash2_synced);
            try testing.expectEqual(eng_df1.session.pos, eng_df1.active_tokens.items.len);
            try testing.expectEqual(eng_df1.session.pos, eng_df1.dflash2_session.?.ctx_len);

            df_turn1_len = eng_df1.active_tokens.items.len;
            try df_turn2_prompt.appendSlice(allocator, eng_df1.active_tokens.items);
            try df_turn2_prompt.appendSlice(allocator, &.{ 71, 72, 73 });

            // Verify `isCurrentCacheFile` accepts saved RFKV0002 file and rejects legacy RFKV0001
            const saved_hex = qwen4.kv_disk_cache.computePrefixHashHex(
                eng_df1.weights.model_fingerprint,
                .i8,
                eng_df1.active_tokens.items,
            );
            const saved_name = qwen4.kv_disk_cache.formatCacheFileName(&saved_hex);
            var cdir = try dir.openDir(io, df_cache_dir, .{});
            defer cdir.close(io);
            try testing.expect(qwen4.kv_disk_cache.isCurrentCacheFile(cdir, io, &saved_name));

            var legacy_f = try cdir.createFile(io, "legacy_v1.rfkv", .{ .truncate = true });
            try legacy_f.writePositionalAll(io, "RFKV0001\x01\x00\x00\x00", 0);
            legacy_f.close(io);
            try testing.expect(!qwen4.kv_disk_cache.isCurrentCacheFile(cdir, io, "legacy_v1.rfkv"));
            cdir.deleteFile(io, "legacy_v1.rfkv") catch {};
        }

        // Restart into brand-new DFlash-2 engine pointing to `df_cache_dir`:
        // HIT must restore BOTH main KV and DFlash-2 KV (`dflash2_synced = true`)!
        var s_df2 = Sink{ .alloc = allocator };
        defer s_df2.toks.deinit(allocator);
        {
            var eng_df2 = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, rfrt_df_path, .{
                .max_context_tokens = 4096,
                .prefill_chunk = 32,
                .kv_precision = .i8,
                .draft_mode = .cascade,
                .draft_k = 7,
                .dflash2_dir = null,
                .use_wy64_prefill = false,
                .kv_cache_dir = df_cache_dir,
                .kv_cache_ttl_days = 7,
                .kv_cache_max_gib = 1,
                .kv_cache_min_tokens = 24,
            });
            defer eng_df2.destroy();

            const out_df2 = try eng_df2.runRequest(.{
                .prompt = df_turn2_prompt.items,
                .max_new_tokens = 10,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s_df2), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(df_turn1_len, out_df2.cached_prompt_tokens);
            try testing.expectEqual(@as(usize, 10), out_df2.tokens_emitted);
            try testing.expect(eng_df2.dflash2_synced);
            try testing.expectEqual(eng_df2.session.pos, eng_df2.active_tokens.items.len);
            try testing.expectEqual(eng_df2.session.pos, eng_df2.dflash2_session.?.ctx_len);
            try testing.expect(eng_df2.total_spec_proposed > 0);

            // Direct 0-ULP DFlash-2 draft parity across save -> reset -> load
            {
                var lm_head_view: qwen38.gdn_metal.MetalLinearWeight = undefined;
                const t_ref = try eng_df2.session.sharedDFlash2Ref(&lm_head_view);
                const df_ref_res = try eng_df2.dflash2_session.?.draftStepWithLimit(
                    s_df2.toks.items[s_df2.toks.items.len - 1],
                    t_ref,
                    null,
                    null,
                    7,
                );
                const df_saved = try qwen4.kv_disk_cache.save(
                    allocator,
                    io,
                    df_cache_dir,
                    eng_df2.weights.model_fingerprint,
                    &eng_df2.session,
                    eng_df2.active_tokens.items,
                    .{ .dflash2_session = &eng_df2.dflash2_session.? },
                );
                try testing.expect(df_saved.saved_dflash2);
                const saved_ctx = eng_df2.dflash2_session.?.ctx_len;
                eng_df2.dflash2_session.?.reset();
                try testing.expectEqual(@as(usize, 0), eng_df2.dflash2_session.?.ctx_len);

                const df_file_path = try std.fs.path.join(allocator, &.{ df_cache_dir, &df_saved.file_name });
                defer allocator.free(df_file_path);
                const df_loaded = try qwen4.kv_disk_cache.load(
                    allocator,
                    io,
                    df_file_path,
                    &eng_df2.session,
                    .{
                        .expected_fingerprint = eng_df2.weights.model_fingerprint,
                        .dflash2_session = &eng_df2.dflash2_session.?,
                    },
                );
                try testing.expect(df_loaded.dflash2_loaded);
                try testing.expectEqual(saved_ctx, eng_df2.dflash2_session.?.ctx_len);

                const df_got_res = try eng_df2.dflash2_session.?.draftStepWithLimit(
                    s_df2.toks.items[s_df2.toks.items.len - 1],
                    t_ref,
                    null,
                    null,
                    7,
                );
                try testing.expectEqual(df_ref_res.len, df_got_res.len);
                try testing.expectEqualSlices(u32, df_ref_res.slice(), df_got_res.slice());
                for (0..df_ref_res.len) |di| {
                    try testing.expectEqual(
                        @as(u32, @bitCast(df_ref_res.slot_probs[di])),
                        @as(u32, @bitCast(df_got_res.slot_probs[di])),
                    );
                }
            }

            // Also verify direct `kv_disk_cache.load` gracefully skips DFlash-2 when ring_cap mismatches
            var df_mismatch = try qwen38.dflash2.DFlash2MetalSession.init(
                allocator,
                &device,
                &eng_df2.photon_kernels.?,
                &q38_k,
                if (eng_df2.int8_kernels) |*ik| ik else null,
                &eng_df2.dflash2_kernels.?,
                &eng_df2.dflash2_weights.?,
                .{ .ring_cap_override = 16 },
            );
            defer df_mismatch.deinit();
            var m_df = (try qwen4.kv_disk_cache.findBestMatch(
                allocator,
                io,
                df_cache_dir,
                eng_df2.weights.model_fingerprint,
                .i8,
                df_turn2_prompt.items,
                .{},
            )) orelse return error.TestUnexpectedResult;
            defer m_df.deinit(allocator);
            const lr_mismatch = try qwen4.kv_disk_cache.load(allocator, io, m_df.file_path, &eng_df2.session, .{
                .expected_fingerprint = eng_df2.weights.model_fingerprint,
                .dflash2_session = &df_mismatch,
            });
            try testing.expectEqual(df_turn1_len, lr_mismatch.seq_len);
            try testing.expect(!lr_mismatch.dflash2_loaded);
        }

        // Cross-compatibility: engine with `draft_mode = .none` loads the same `.rfkv` and matches 0-ULP!
        var s_df_none = Sink{ .alloc = allocator };
        defer s_df_none.toks.deinit(allocator);
        {
            var eng_none = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, rfrt_df_path, .{
                .max_context_tokens = 4096,
                .prefill_chunk = 32,
                .kv_precision = .i8,
                .draft_mode = .none,
                .use_wy64_prefill = false,
                .kv_cache_dir = df_cache_dir,
                .kv_cache_ttl_days = 7,
                .kv_cache_max_gib = 1,
                .kv_cache_min_tokens = 24,
            });
            defer eng_none.destroy();

            const out_none = try eng_none.runRequest(.{
                .prompt = df_turn2_prompt.items,
                .max_new_tokens = 10,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s_df_none), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(df_turn1_len, out_none.cached_prompt_tokens);
            try testing.expectEqualSlices(u32, s_df_none.toks.items, s_df2.toks.items);
        }

        // Uncached fresh reference engine (pure RAM Turn 1 -> Turn 2, no disk cache, no drafter) -> exact 0-ULP match with `eng_df2`!
        var s_df_ref = Sink{ .alloc = allocator };
        defer s_df_ref.toks.deinit(allocator);
        {
            var ref_df_eng = try refract.serve.Qwen4ServeEngine.create(allocator, &device, dir, io, rfrt_df_path, .{
                .max_context_tokens = 4096,
                .prefill_chunk = 32,
                .kv_precision = .i8,
                .draft_mode = .none,
                .use_wy64_prefill = false,
            });
            defer ref_df_eng.destroy();

            var s_df_ref1 = Sink{ .alloc = allocator };
            defer s_df_ref1.toks.deinit(allocator);
            _ = try ref_df_eng.runRequest(.{
                .prompt = &full_seq,
                .max_new_tokens = 8,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s_df_ref1), .push_fn = Sink.push },
                .io = io,
            });

            const out_df_ref = try ref_df_eng.runRequest(.{
                .prompt = df_turn2_prompt.items,
                .max_new_tokens = 10,
                .sampling = .{ .mode = .greedy },
                .ignore_eos = true,
                .cancel_requested = &cancel,
                .server_stopping = &stop_srv,
                .emitter = .{ .ctx = @ptrCast(&s_df_ref), .push_fn = Sink.push },
                .io = io,
            });
            try testing.expectEqual(df_turn1_len, out_df_ref.cached_prompt_tokens);
            try testing.expectEqualSlices(u32, s_df_ref.toks.items, s_df2.toks.items);
        }
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}

test "QWEN4-22: MFlash-Metal (--kv-hot-tokens) O(1) LRU + F_NOCACHE spill/reload, 0-ULP parity (>256 tok), growth/batch/disk-cache, CLI (0 leaks)" {
    const allocator = testing.allocator;
    const io = testing.io;
    const dir = std.Io.Dir.cwd();

    var device = metal.Device.initDefault() catch return error.SkipZigTest;
    defer device.deinit();
    const live_before = device.accounting.live_buffer_count;

    const mf_cache_dir = "zig-out/test-mflash-rfkv";
    const rfrt_path_hd256 = "zig-out/test-mflash-hd256.rfrt";
    const rfrt_path_hd64 = "zig-out/test-mflash-hd64.rfrt";
    dir.deleteTree(io, mf_cache_dir) catch {};
    defer dir.deleteTree(io, mf_cache_dir) catch {};
    defer dir.deleteFile(io, rfrt_path_hd256) catch {};
    defer dir.deleteFile(io, rfrt_path_hd64) catch {};

    // 0. CLI flag parsing for `--kv-hot-tokens` on both `serve` and `generate-qwen4`
    {
        const s_def = try refract.cli.parseArgs(&.{ "serve", "--model", "m.rfrt" });
        try testing.expectEqual(@as(usize, 0), s_def.serve.kv_hot_tokens);

        const s_on = try refract.cli.parseArgs(&.{ "serve", "--model", "m.rfrt", "--kv-hot-tokens", "16384" });
        try testing.expectEqual(@as(usize, 16384), s_on.serve.kv_hot_tokens);

        const s_zero = try refract.cli.parseArgs(&.{ "serve", "--model", "m.rfrt", "--kv-hot-tokens", "0" });
        try testing.expectEqual(@as(usize, 0), s_zero.serve.kv_hot_tokens);

        const g_def = try refract.cli.parseArgs(&.{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi" });
        try testing.expectEqual(@as(usize, 0), g_def.generate_qwen4.kv_hot_tokens);

        const g_on = try refract.cli.parseArgs(&.{ "generate-qwen4", "--model", "m.rfrt", "--tokenizer", "t.json", "--prompt", "hi", "--kv-hot-tokens", "64" });
        try testing.expectEqual(@as(usize, 64), g_on.generate_qwen4.kv_hot_tokens);

        try testing.expectError(error.InvalidArgument, refract.cli.parseArgs(&.{ "serve", "--model", "m.rfrt", "--kv-hot-tokens", "abc" }));
    }

    var q4_k = try qwen4.Qwen4KernelLib.init(&device);
    defer q4_k.deinit();
    var q38_k = try qwen38.Qwen38KernelLib.init(&device);
    defer q38_k.deinit();

    // 1. Realistic QSA shape (`head_dim = 256, n_heads = 8, n_kv = 1, r = 16, budget = 64, MTP + PLE`)
    //    `kv_hot_tokens = 64` (4 blocks/layer) forced across >280 tokens vs `kv_hot_tokens = 0` reference!
    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        cfg.num_attention_heads = 8;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 256;
        cfg.partial_rotary_factor = 0.25;
        cfg.mrope_section = .{ 16, 8, 8 };
        cfg.indexer_compress_ratio = 16;
        cfg.indexer_budget = 64;
        cfg.has_mtp = true;
        cfg.has_vision = false;
        cfg.max_position_embeddings = 512;

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x2026_F2B1);
        defer host.deinit();
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, rfrt_path_hd256, &host);

        var mw = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, rfrt_path_hd256);
        defer mw.deinit();

        var sess_ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 512,
            .initial_kv_cap = 128,
            .max_prefill_chunk = 256,
            .max_verify_tokens = 8,
            .kv_precision = .i8,
        });
        defer sess_ref.deinit();
        sess_ref.setMtpEnabled(true);

        var sess_mf = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 512,
            .initial_kv_cap = 128,
            .kv_hot_tokens = 64,
            .max_prefill_chunk = 256,
            .max_verify_tokens = 8,
            .kv_precision = .i8,
        });
        defer sess_mf.deinit();
        sess_mf.setMtpEnabled(true);

        var seq_buf: [300]u32 = undefined;
        for (&seq_buf, 0..) |*p, i| p.* = @intCast((i * 19 + 7) % 110);

        // 1a. Resident fast path (`seq_len = 48 <= 64`): ZERO spills, ZERO reloads, NO spill file, 0-ULP!
        const ref_48 = try allocator.dupe(f32, try sess_ref.prefill(seq_buf[0..48]));
        defer allocator.free(ref_48);
        const mf_48 = try allocator.dupe(f32, try sess_mf.prefill(seq_buf[0..48]));
        defer allocator.free(mf_48);
        try testing.expectEqualSlices(u32, @ptrCast(ref_48), @ptrCast(mf_48));
        try testing.expectEqual(@as(u64, 0), sess_mf.mflash_kv.?.spills);
        try testing.expectEqual(@as(u64, 0), sess_mf.mflash_kv.?.reloads);
        try testing.expect(!sess_mf.mflash_kv.?.hasSpillFile());

        try sess_ref.savePrefixCheckpoint(0);
        try sess_mf.savePrefixCheckpoint(0);

        // 1b. Chunked prefill forcing multiple evictions & SSD reloads (`48 -> 144 -> 268` tokens > 256!)
        const ref_144 = try allocator.dupe(f32, try sess_ref.prefill(seq_buf[48..144]));
        defer allocator.free(ref_144);
        const mf_144 = try allocator.dupe(f32, try sess_mf.prefill(seq_buf[48..144]));
        defer allocator.free(mf_144);
        try testing.expectEqualSlices(u32, @ptrCast(ref_144), @ptrCast(mf_144));

        const ref_268 = try allocator.dupe(f32, try sess_ref.prefill(seq_buf[144..268]));
        defer allocator.free(ref_268);
        const mf_268 = try allocator.dupe(f32, try sess_mf.prefill(seq_buf[144..268]));
        defer allocator.free(mf_268);
        try testing.expectEqualSlices(u32, @ptrCast(ref_268), @ptrCast(mf_268));

        try testing.expect(sess_mf.mflash_kv.?.spills > 0);
        try testing.expect(sess_mf.mflash_kv.?.reloads > 0);
        try testing.expect(sess_mf.mflash_kv.?.hasSpillFile());
        try testing.expect(sess_mf.mtp_mflash_kv.?.spills > 0);

        // 1c. Sequential `decodeStep` + `decodeStepGreedy` (`268 -> 282` tokens) + `mtpDraftStepGreedy` -> 0-ULP!
        for (268..278) |ti| {
            const d_ref = try allocator.dupe(f32, try sess_ref.decodeStep(seq_buf[ti]));
            defer allocator.free(d_ref);
            const d_mf = try allocator.dupe(f32, try sess_mf.decodeStep(seq_buf[ti]));
            defer allocator.free(d_mf);
            try testing.expectEqualSlices(u32, @ptrCast(d_ref), @ptrCast(d_mf));
        }

        for (278..282) |ti| {
            const g_ref = try sess_ref.decodeStepGreedy(seq_buf[ti]);
            const g_mf = try sess_mf.decodeStepGreedy(seq_buf[ti]);
            try testing.expectEqual(g_ref, g_mf);

            const m_ref = try sess_ref.mtpDraftStepGreedy(&.{}, g_ref, false);
            const m_mf = try sess_mf.mtpDraftStepGreedy(&.{}, g_mf, false);
            try testing.expectEqual(m_ref.token_id, m_mf.token_id);
            try testing.expectEqual(@as(u32, @bitCast(m_ref.prob)), @as(u32, @bitCast(m_mf.prob)));
        }

        // 1d. Speculative `snapshotState` + `verifyDraftTokens` + `restoreStateTo(1)` at >280 tokens -> 0-ULP!
        try sess_ref.snapshotState();
        try sess_mf.snapshotState();
        const draft = [_]u32{ 11, 22, 33, 44 };
        const v_ref = try allocator.dupe(f32, try sess_ref.verifyDraftTokens(&draft));
        defer allocator.free(v_ref);
        const v_mf = try allocator.dupe(f32, try sess_mf.verifyDraftTokens(&draft));
        defer allocator.free(v_mf);
        try testing.expectEqualSlices(u32, @ptrCast(v_ref), @ptrCast(v_mf));
        try sess_ref.restoreStateTo(1);
        try sess_mf.restoreStateTo(1);
        const post_rb_ref = try allocator.dupe(f32, try sess_ref.decodeStep(seq_buf[283]));
        defer allocator.free(post_rb_ref);
        const post_rb_mf = try allocator.dupe(f32, try sess_mf.decodeStep(seq_buf[283]));
        defer allocator.free(post_rb_mf);
        try testing.expectEqualSlices(u32, @ptrCast(post_rb_ref), @ptrCast(post_rb_mf));

        // 1e. Phase 2A `kv_disk_cache.save()` -> `reset()` -> `kv_disk_cache.load()` on MFlash (`seq_len = 268`)
        var sess_ref_268 = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 512,
            .initial_kv_cap = 128,
            .max_prefill_chunk = 256,
            .kv_precision = .i8,
        });
        defer sess_ref_268.deinit();
        sess_ref_268.setMtpEnabled(true);
        const ref_disk_lg = try allocator.dupe(f32, try sess_ref_268.prefill(seq_buf[0..268]));
        defer allocator.free(ref_disk_lg);

        var sess_disk_src = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 512,
            .initial_kv_cap = 128,
            .kv_hot_tokens = 64,
            .max_prefill_chunk = 256,
            .kv_precision = .i8,
        });
        defer sess_disk_src.deinit();
        sess_disk_src.setMtpEnabled(true);
        const disk_lg = try allocator.dupe(f32, try sess_disk_src.prefill(seq_buf[0..268]));
        defer allocator.free(disk_lg);
        try testing.expectEqualSlices(u32, @ptrCast(ref_disk_lg), @ptrCast(disk_lg));

        const saved = try qwen4.kv_disk_cache.save(allocator, io, mf_cache_dir, mw.model_fingerprint, &sess_disk_src, seq_buf[0..268], .{
            .logits = disk_lg,
        });
        try testing.expectEqual(@as(usize, 268), saved.seq_len);

        try sess_disk_src.reset();
        var best_disk = (try qwen4.kv_disk_cache.findBestMatch(allocator, io, mf_cache_dir, mw.model_fingerprint, .i8, seq_buf[0..275], .{})) orelse
            return error.TestUnexpectedResult;
        defer best_disk.deinit(allocator);

        const loaded_lg = try allocator.alloc(f32, cfg.vocab_size);
        defer allocator.free(loaded_lg);
        const lres = try qwen4.kv_disk_cache.load(allocator, io, best_disk.file_path, &sess_disk_src, .{
            .expected_fingerprint = mw.model_fingerprint,
            .logits_out = loaded_lg,
        });
        try testing.expectEqual(@as(usize, 268), lres.seq_len);
        try testing.expectEqualSlices(u32, @ptrCast(ref_disk_lg), @ptrCast(loaded_lg));

        // Compare reloaded MFlash session decode directly against `sess_ref_268`!
        var step_268_ref: ?[]f32 = null;
        defer if (step_268_ref) |s| allocator.free(s);
        for (268..273) |ti| {
            const rl = try allocator.dupe(f32, try sess_ref_268.decodeStep(seq_buf[ti]));
            defer allocator.free(rl);
            const ml = try allocator.dupe(f32, try sess_disk_src.decodeStep(seq_buf[ti]));
            defer allocator.free(ml);
            try testing.expectEqualSlices(u32, @ptrCast(rl), @ptrCast(ml));
            if (ti == 268) step_268_ref = try allocator.dupe(f32, rl);
        }

        // Cross-compatibility: load the MFlash `.rfkv` file into pure-RAM `sess_ref_268` and verify decode 0-ULP!
        try sess_ref_268.reset();
        const rl2 = try qwen4.kv_disk_cache.load(allocator, io, best_disk.file_path, &sess_ref_268, .{
            .expected_fingerprint = mw.model_fingerprint,
        });
        try testing.expectEqual(@as(usize, 268), rl2.seq_len);
        const cross_268 = try allocator.dupe(f32, try sess_ref_268.decodeStep(seq_buf[268]));
        defer allocator.free(cross_268);
        try testing.expectEqualSlices(u32, @ptrCast(step_268_ref.?), @ptrCast(cross_268));

        // 1f. Checkpoint restore AFTER eviction (`pos = 285 -> 48`), then decode -> 0-ULP!
        try sess_ref.restorePrefixCheckpoint(0);
        try sess_mf.restorePrefixCheckpoint(0);
        for (48..54) |ti| {
            const rl = try allocator.dupe(f32, try sess_ref.decodeStep(seq_buf[ti]));
            defer allocator.free(rl);
            const ml = try allocator.dupe(f32, try sess_mf.decodeStep(seq_buf[ti]));
            defer allocator.free(ml);
            try testing.expectEqualSlices(u32, @ptrCast(rl), @ptrCast(ml));
        }
    }

    // 2. Dynamic `idx_block_k` / `blk_to_slot` growth (`64 -> 128 -> 256 -> 512`), `reset()` shrink,
    //    `.f32` MFlash parity, and batched slots (`prefillBatchSlots` + `decodeBatchStep` + `copyFromSessionToBatchSlot`)
    {
        var cfg = try makeTinyQwen4Config(allocator);
        defer cfg.deinit();
        cfg.indexer_compress_ratio = 16;
        cfg.indexer_budget = 64;
        cfg.has_vision = false;
        cfg.max_position_embeddings = 512;

        var host = try qwen4.Qwen4HostWeights.initSynthetic(allocator, cfg, 0x2026_F2B2);
        defer host.deinit();
        try qwen4.rfrt_io.writeHostWeightsToRfrt(allocator, dir, io, rfrt_path_hd64, &host);

        var mw = try qwen4.Qwen4MetalWeights.loadFromRfrt(allocator, &device, dir, io, rfrt_path_hd64);
        defer mw.deinit();

        var seq_buf: [280]u32 = undefined;
        for (&seq_buf, 0..) |*p, i| p.* = @intCast((i * 13 + 3) % 105);

        // 2a. Tiny `initial_kv_cap = 64` dynamic growth across 280 tokens + shrink on `reset()`
        var sess_ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 512,
            .initial_kv_cap = 64,
            .max_prefill_chunk = 128,
            .kv_precision = .i8,
        });
        defer sess_ref.deinit();

        var sess_mf = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 512,
            .initial_kv_cap = 64,
            .kv_hot_tokens = 64,
            .max_prefill_chunk = 128,
            .kv_precision = .i8,
        });
        defer sess_mf.deinit();

        const r272 = try allocator.dupe(f32, try sess_ref.prefill(seq_buf[0..272]));
        defer allocator.free(r272);
        const m272 = try allocator.dupe(f32, try sess_mf.prefill(seq_buf[0..272]));
        defer allocator.free(m272);
        try testing.expectEqualSlices(u32, @ptrCast(r272), @ptrCast(m272));
        try testing.expect(sess_mf.kv_cap >= 272);
        try testing.expect(sess_mf.mflash_kv.?.spills > 0);
        try testing.expect(sess_mf.mflash_kv.?.reloads > 0);

        for (272..276) |ti| {
            const rl = try allocator.dupe(f32, try sess_ref.decodeStep(seq_buf[ti]));
            defer allocator.free(rl);
            const ml = try allocator.dupe(f32, try sess_mf.decodeStep(seq_buf[ti]));
            defer allocator.free(ml);
            try testing.expectEqualSlices(u32, @ptrCast(rl), @ptrCast(ml));
        }

        // `kv_cap = 512 > 4 * 64` -> reset() must shrink back to `64` cleanly and remain 0-ULP!
        try sess_ref.reset();
        try sess_mf.reset();
        try testing.expectEqual(@as(usize, 64), sess_mf.kv_cap);
        const r_post_reset = try allocator.dupe(f32, try sess_ref.prefill(seq_buf[0..80]));
        defer allocator.free(r_post_reset);
        const m_post_reset = try allocator.dupe(f32, try sess_mf.prefill(seq_buf[0..80]));
        defer allocator.free(m_post_reset);
        try testing.expectEqualSlices(u32, @ptrCast(r_post_reset), @ptrCast(m_post_reset));

        // 2b. `.f32` MFlash `kv_hot_tokens = 64` vs `0` (`seq_len = 80 > 64` + decode)
        var sess_f32_ref = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .initial_kv_cap = 64,
            .max_prefill_chunk = 128,
            .kv_precision = .f32,
        });
        defer sess_f32_ref.deinit();
        var sess_f32_mf = try qwen4.Qwen4MetalSession.init(allocator, &device, &q4_k, &q38_k, &mw, .{
            .max_seq = 256,
            .initial_kv_cap = 64,
            .kv_hot_tokens = 64,
            .max_prefill_chunk = 128,
            .kv_precision = .f32,
        });
        defer sess_f32_mf.deinit();

        const r_f32 = try allocator.dupe(f32, try sess_f32_ref.prefill(seq_buf[0..80]));
        defer allocator.free(r_f32);
        const m_f32 = try allocator.dupe(f32, try sess_f32_mf.prefill(seq_buf[0..80]));
        defer allocator.free(m_f32);
        try testing.expectEqualSlices(u32, @ptrCast(r_f32), @ptrCast(m_f32));
        for (80..84) |ti| {
            const rl = try allocator.dupe(f32, try sess_f32_ref.decodeStep(seq_buf[ti]));
            defer allocator.free(rl);
            const ml = try allocator.dupe(f32, try sess_f32_mf.decodeStep(seq_buf[ti]));
            defer allocator.free(ml);
            try testing.expectEqualSlices(u32, @ptrCast(rl), @ptrCast(ml));
        }

        // 2c. Continuous Batching (`prefillBatchSlots` + `decodeBatchStep` + `decodeBatchStepGreedy` + handover)
        try sess_ref.reset();
        try sess_mf.reset();
        const p0 = seq_buf[0..76];
        const p1 = seq_buf[10..102];

        try sess_ref.resetBatchSlot(0);
        try sess_ref.resetBatchSlot(1);
        try sess_mf.resetBatchSlot(0);
        try sess_mf.resetBatchSlot(1);

        _ = try sess_ref.prefillBatchSlots(&.{ 0, 1 }, &.{ p0[0..48], p1[0..48] }, &.{ false, false });
        _ = try sess_mf.prefillBatchSlots(&.{ 0, 1 }, &.{ p0[0..48], p1[0..48] }, &.{ false, false });
        const pb_ref = try allocator.dupe(f32, try sess_ref.prefillBatchSlots(&.{ 0, 1 }, &.{ p0[48..], p1[48..] }, &.{ true, true }));
        defer allocator.free(pb_ref);
        const pb_mf = try allocator.dupe(f32, try sess_mf.prefillBatchSlots(&.{ 0, 1 }, &.{ p0[48..], p1[48..] }, &.{ true, true }));
        defer allocator.free(pb_mf);
        try testing.expectEqualSlices(u32, @ptrCast(pb_ref), @ptrCast(pb_mf));

        var cur = [2]u32{
            argmaxF32(pb_ref[0..cfg.vocab_size]),
            argmaxF32(pb_ref[cfg.vocab_size .. 2 * cfg.vocab_size]),
        };
        for (0..4) |step| {
            if ((step & 1) == 0) {
                const db_ref = try allocator.dupe(f32, try sess_ref.decodeBatchStep(&.{ 0, 1 }, &cur));
                defer allocator.free(db_ref);
                const db_mf = try allocator.dupe(f32, try sess_mf.decodeBatchStep(&.{ 0, 1 }, &cur));
                defer allocator.free(db_mf);
                try testing.expectEqualSlices(u32, @ptrCast(db_ref), @ptrCast(db_mf));
                cur[0] = argmaxF32(db_ref[0..cfg.vocab_size]);
                cur[1] = argmaxF32(db_ref[cfg.vocab_size .. 2 * cfg.vocab_size]);
            } else {
                const dg_ref = try sess_ref.decodeBatchStepGreedy(&.{ 0, 1 }, &cur);
                const g0 = dg_ref[0];
                const g1 = dg_ref[1];
                const dg_mf = try sess_mf.decodeBatchStepGreedy(&.{ 0, 1 }, &cur);
                try testing.expectEqual(g0, dg_mf[0]);
                try testing.expectEqual(g1, dg_mf[1]);
                cur[0] = g0;
                cur[1] = g1;
            }
        }
        sess_ref.releaseBatchSlot(0);
        sess_ref.releaseBatchSlot(1);
        sess_mf.releaseBatchSlot(0);
        sess_mf.releaseBatchSlot(1);

        // Handover from spilled main session (`pos = 80 > 64`) to batch slot 0 -> 0-ULP!
        _ = try sess_ref.prefill(seq_buf[0..80]);
        _ = try sess_mf.prefill(seq_buf[0..80]);
        try sess_ref.copyFromSessionToBatchSlot(0, &sess_ref);
        try sess_mf.copyFromSessionToBatchSlot(0, &sess_mf);
        const h_ref = try sess_ref.decodeBatchStepGreedy(&.{0}, &.{seq_buf[80]});
        const h_ref_tok = h_ref[0];
        const h_mf = try sess_mf.decodeBatchStepGreedy(&.{0}, &.{seq_buf[80]});
        try testing.expectEqual(h_ref_tok, h_mf[0]);
        sess_ref.releaseBatchSlot(0);
        sess_mf.releaseBatchSlot(0);
    }

    try testing.expectEqual(live_before, device.accounting.live_buffer_count);
}
