const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const metal = @import("../metal/mod.zig");
const config_mod = @import("config.zig");
const rfrt_io = @import("rfrt_io.zig");
const session_mod = @import("session.zig");
const mflash_kv_mod = @import("mflash_kv.zig");
const dflash2_mod = @import("../qwen38/dflash2.zig");
const gdn_metal = @import("../qwen38/gdn_metal.zig");

const Sha256 = std.crypto.hash.sha2.Sha256;
const Buffer = metal.Buffer;
const CommandBuffer = metal.CommandBuffer;
const BlitEncoder = metal.BlitEncoder;
const KvPrecision = metal.KvPrecision;
const Qwen4Config = config_mod.Qwen4Config;
const Qwen4MetalSession = session_mod.Qwen4MetalSession;
const QsaLayerState = session_mod.QsaLayerState;
const DFlash2Config = dflash2_mod.DFlash2Config;
const DFlash2MetalSession = dflash2_mod.DFlash2MetalSession;
const WeightPrecision = gdn_metal.WeightPrecision;

pub const RFKV_MAGIC: [8]u8 = "RFKV0002".*;
pub const RFKV_VERSION: u32 = 2;
pub const RFKV_HEADER_BYTES: usize = 128;
pub const STAGING_CAP_BYTES: usize = 64 * 1024 * 1024;
pub const FILE_EXTENSION: []const u8 = ".rfkv";

pub const FLAG_HAS_PLE: u32 = 1 << 0;
pub const FLAG_HAS_MTP_STATE: u32 = 1 << 1;
pub const FLAG_HAS_LOGITS: u32 = 1 << 2;
pub const FLAG_HAS_DFLASH2: u32 = 1 << 3;
pub const KNOWN_FLAGS_MASK: u32 = FLAG_HAS_PLE | FLAG_HAS_MTP_STATE | FLAG_HAS_LOGITS | FLAG_HAS_DFLASH2;

pub const KvDiskCacheError = error{
    InvalidMagic,
    UnsupportedVersion,
    UnsupportedFlags,
    CorruptHeader,
    TruncatedFile,
    ModelMismatch,
    KvPrecisionMismatch,
    ShapeMismatch,
    ByteSizeOverflow,
};

pub const Header = struct {
    version: u32 = RFKV_VERSION,
    flags: u32 = 0,
    model_fingerprint: u64 = 0,
    kv_quant: KvPrecision = .i8,
    dflash2_kv_f16: bool = false,
    mtp_pos: u32 = 0,
    seq_len: u32 = 0,
    num_layers: u32 = 0,
    num_qsa_layers: u32 = 0,
    num_gdn_layers: u32 = 0,
    token_count: u32 = 0,
    vocab_size: u32 = 0,
    created_unix: i64 = 0,
    last_used_unix: i64 = 0,
    mrope_pos_offset: i64 = 0,
    ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0),
    expected_file_size: u64 = 0,
    dflash2_num_layers: u32 = 0,
    dflash2_kv_dim: u32 = 0,
    dflash2_ring_cap: u32 = 0,
    dflash2_ctx_len: u32 = 0,
    dflash2_fingerprint: u64 = 0,

    pub fn hasPle(self: Header) bool {
        return (self.flags & FLAG_HAS_PLE) != 0;
    }

    pub fn hasMtpState(self: Header) bool {
        return (self.flags & FLAG_HAS_MTP_STATE) != 0;
    }

    pub fn hasLogits(self: Header) bool {
        return (self.flags & FLAG_HAS_LOGITS) != 0;
    }

    pub fn hasDflash2(self: Header) bool {
        return (self.flags & FLAG_HAS_DFLASH2) != 0;
    }

    pub fn encode(self: Header, out: *[RFKV_HEADER_BYTES]u8) void {
        @memset(out, 0);
        @memcpy(out[0..8], &RFKV_MAGIC);
        std.mem.writeInt(u32, out[8..12], self.version, .little);
        std.mem.writeInt(u32, out[12..16], self.flags, .little);
        std.mem.writeInt(u64, out[16..24], self.model_fingerprint, .little);
        out[24] = @backingInt(self.kv_quant);
        out[25] = if (self.dflash2_kv_f16) 1 else 0;
        std.mem.writeInt(u32, out[28..32], self.mtp_pos, .little);
        std.mem.writeInt(u32, out[32..36], self.seq_len, .little);
        std.mem.writeInt(u32, out[36..40], self.num_layers, .little);
        std.mem.writeInt(u32, out[40..44], self.num_qsa_layers, .little);
        std.mem.writeInt(u32, out[44..48], self.num_gdn_layers, .little);
        std.mem.writeInt(u32, out[48..52], self.token_count, .little);
        std.mem.writeInt(u32, out[52..56], self.vocab_size, .little);
        std.mem.writeInt(i64, out[56..64], self.created_unix, .little);
        std.mem.writeInt(i64, out[64..72], self.last_used_unix, .little);
        std.mem.writeInt(i64, out[72..80], self.mrope_pos_offset, .little);
        for (0..config_mod.MAX_NGRAM_SIZE) |i| {
            std.mem.writeInt(u32, out[80 + i * 4 ..][0..4], self.ple_prev[i], .little);
        }
        std.mem.writeInt(u64, out[96..104], self.expected_file_size, .little);
        std.mem.writeInt(u32, out[104..108], self.dflash2_num_layers, .little);
        std.mem.writeInt(u32, out[108..112], self.dflash2_kv_dim, .little);
        std.mem.writeInt(u32, out[112..116], self.dflash2_ring_cap, .little);
        std.mem.writeInt(u32, out[116..120], self.dflash2_ctx_len, .little);
        std.mem.writeInt(u64, out[120..128], self.dflash2_fingerprint, .little);
    }

    pub fn decode(raw: *const [RFKV_HEADER_BYTES]u8) KvDiskCacheError!Header {
        if (!std.mem.eql(u8, raw[0..8], &RFKV_MAGIC)) return error.InvalidMagic;
        const version = std.mem.readInt(u32, raw[8..12], .little);
        if (version != RFKV_VERSION) return error.UnsupportedVersion;
        const flags = std.mem.readInt(u32, raw[12..16], .little);
        if ((flags & ~KNOWN_FLAGS_MASK) != 0) return error.UnsupportedFlags;

        const kv_quant: KvPrecision = switch (raw[24]) {
            @backingInt(KvPrecision.f32) => .f32,
            @backingInt(KvPrecision.i8) => .i8,
            else => return error.CorruptHeader,
        };
        const dflash2_kv_f16: bool = switch (raw[25]) {
            0 => false,
            1 => true,
            else => return error.CorruptHeader,
        };

        const seq_len = std.mem.readInt(u32, raw[32..36], .little);
        const num_layers = std.mem.readInt(u32, raw[36..40], .little);
        const num_qsa_layers = std.mem.readInt(u32, raw[40..44], .little);
        const num_gdn_layers = std.mem.readInt(u32, raw[44..48], .little);
        const token_count = std.mem.readInt(u32, raw[48..52], .little);
        const mtp_pos = std.mem.readInt(u32, raw[28..32], .little);
        const dflash2_num_layers = std.mem.readInt(u32, raw[104..108], .little);
        const dflash2_kv_dim = std.mem.readInt(u32, raw[108..112], .little);
        const dflash2_ring_cap = std.mem.readInt(u32, raw[112..116], .little);
        const dflash2_ctx_len = std.mem.readInt(u32, raw[116..120], .little);
        const dflash2_fingerprint = std.mem.readInt(u64, raw[120..128], .little);

        if (seq_len == 0 or token_count != seq_len) return error.CorruptHeader;
        if (num_layers == 0 or num_qsa_layers +| num_gdn_layers != num_layers) return error.CorruptHeader;
        if ((flags & FLAG_HAS_MTP_STATE) != 0 and mtp_pos == 0) return error.CorruptHeader;
        if ((flags & FLAG_HAS_DFLASH2) != 0) {
            if (dflash2_num_layers == 0 or dflash2_kv_dim == 0 or dflash2_ring_cap == 0 or dflash2_ctx_len != seq_len) {
                return error.CorruptHeader;
            }
        } else {
            if (dflash2_kv_f16 or dflash2_num_layers != 0 or dflash2_kv_dim != 0 or dflash2_ring_cap != 0 or dflash2_ctx_len != 0 or dflash2_fingerprint != 0) {
                return error.CorruptHeader;
            }
        }

        var ple_prev: [config_mod.MAX_NGRAM_SIZE]u32 = @splat(0);
        for (0..config_mod.MAX_NGRAM_SIZE) |i| {
            ple_prev[i] = std.mem.readInt(u32, raw[80 + i * 4 ..][0..4], .little);
        }

        const expected_file_size = std.mem.readInt(u64, raw[96..104], .little);
        if (expected_file_size < RFKV_HEADER_BYTES + @as(u64, token_count) * @sizeOf(u32)) {
            return error.CorruptHeader;
        }

        return .{
            .version = version,
            .flags = flags,
            .model_fingerprint = std.mem.readInt(u64, raw[16..24], .little),
            .kv_quant = kv_quant,
            .dflash2_kv_f16 = dflash2_kv_f16,
            .mtp_pos = mtp_pos,
            .seq_len = seq_len,
            .num_layers = num_layers,
            .num_qsa_layers = num_qsa_layers,
            .num_gdn_layers = num_gdn_layers,
            .token_count = token_count,
            .vocab_size = std.mem.readInt(u32, raw[52..56], .little),
            .created_unix = std.mem.readInt(i64, raw[56..64], .little),
            .last_used_unix = std.mem.readInt(i64, raw[64..72], .little),
            .mrope_pos_offset = std.mem.readInt(i64, raw[72..80], .little),
            .ple_prev = ple_prev,
            .expected_file_size = expected_file_size,
            .dflash2_num_layers = dflash2_num_layers,
            .dflash2_kv_dim = dflash2_kv_dim,
            .dflash2_ring_cap = dflash2_ring_cap,
            .dflash2_ctx_len = dflash2_ctx_len,
            .dflash2_fingerprint = dflash2_fingerprint,
        };
    }
};

pub const SaveOptions = struct {
    ttl_days: u32 = 7,
    max_bytes: u64 = 50 * 1024 * 1024 * 1024,
    logits: ?[]const f32 = null,
    dflash2_session: ?*DFlash2MetalSession = null,
};

pub const PruneStats = struct {
    files_remaining: usize = 0,
    bytes_remaining: u64 = 0,
    deleted_ttl: usize = 0,
    deleted_quota: usize = 0,
    bytes_freed: u64 = 0,
};

pub const SaveResult = struct {
    file_hex: [32]u8,
    file_name: [37]u8,
    seq_len: usize,
    bytes_written: u64,
    saved_dflash2: bool = false,
    prune_stats: PruneStats,
};

pub const FindOptions = struct {
    require_logits_on_exact: bool = false,
};

pub const DiskMatch = struct {
    file_path: []u8,
    file_name: []u8,
    file_hex: [32]u8,
    match_len: usize,
    has_logits: bool,
    created_unix: i64,
    last_used_unix: i64,
    file_size: u64,

    pub fn deinit(self: *DiskMatch, allocator: std.mem.Allocator) void {
        allocator.free(self.file_name);
        allocator.free(self.file_path);
    }
};

pub const LoadOptions = struct {
    expected_fingerprint: ?u64 = null,
    logits_out: ?[]f32 = null,
    dflash2_session: ?*DFlash2MetalSession = null,
};

pub const LoadResult = struct {
    seq_len: usize,
    mtp_pos: usize,
    model_fingerprint: u64,
    has_logits: bool,
    loaded_logits: bool,
    dflash2_loaded: bool = false,
    bytes_read: u64,
};

var tmp_counter = std.atomic.Value(u64).init(1);

pub fn computePrefixHash64(tokens: []const u32) u64 {
    var h = std.hash.Wyhash.init(0x5246_4B56_5052_4546);
    const len_le = std.mem.nativeToLittle(u64, @intCast(tokens.len));
    h.update(std.mem.asBytes(&len_le));
    if (comptime builtin.cpu.arch.endian() == .little) {
        h.update(std.mem.sliceAsBytes(tokens));
    } else {
        for (tokens) |tok| {
            const tle = std.mem.nativeToLittle(u32, tok);
            h.update(std.mem.asBytes(&tle));
        }
    }
    return h.final();
}

pub fn computePrefixHashHex(
    model_fingerprint: u64,
    kv_precision: KvPrecision,
    tokens: []const u32,
) [32]u8 {
    var h = Sha256.init(.{});
    const fp_le = std.mem.nativeToLittle(u64, model_fingerprint);
    const kv_tag = [1]u8{@backingInt(kv_precision)};
    const len_le = std.mem.nativeToLittle(u64, @intCast(tokens.len));
    h.update(std.mem.asBytes(&fp_le));
    h.update(&kv_tag);
    h.update(std.mem.asBytes(&len_le));
    if (comptime builtin.cpu.arch.endian() == .little) {
        h.update(std.mem.sliceAsBytes(tokens));
    } else {
        for (tokens) |tok| {
            const tle = std.mem.nativeToLittle(u32, tok);
            h.update(std.mem.asBytes(&tle));
        }
    }
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest[0..16], .lower);
}

pub fn formatCacheFileName(file_hex: *const [32]u8) [37]u8 {
    var out: [37]u8 = undefined;
    @memcpy(out[0..32], file_hex);
    @memcpy(out[32..37], FILE_EXTENSION);
    return out;
}

fn setNoCache(file: Io.File) void {
    if (comptime builtin.os.tag == .macos) {
        _ = std.c.fcntl(file.handle, std.c.F.NOCACHE, @as(c_int, 1));
    }
}

fn isKvCacheFileName(name: []const u8) bool {
    return name.len > FILE_EXTENSION.len and
        !std.mem.startsWith(u8, name, ".tmp.") and
        std.mem.endsWith(u8, name, FILE_EXTENSION);
}

fn kvPrecisionBytes(kv_precision: KvPrecision) u64 {
    return switch (kv_precision) {
        .i8 => 1,
        .f32 => @sizeOf(f32),
    };
}

fn qsaLayerPayloadBytes(cfg: *const Qwen4Config, kv_precision: KvPrecision, seq_len: u32) KvDiskCacheError!u64 {
    const elem_bytes = kvPrecisionBytes(kv_precision);
    const seq_u64: u64 = seq_len;
    const n_kv: u64 = @intCast(cfg.num_key_value_heads);
    const hd: u64 = @intCast(cfg.head_dim);
    const kv_head_bytes = std.math.mul(u64, seq_u64, hd * elem_bytes) catch return error.ByteSizeOverflow;
    const kv_total = std.math.mul(u64, n_kv * 2, kv_head_bytes) catch return error.ByteSizeOverflow;

    var scales_total: u64 = 0;
    if (kv_precision == .i8) {
        const n_groups: u64 = @intCast((cfg.head_dim + 63) / 64);
        const sc_head_bytes = std.math.mul(u64, seq_u64, n_groups * @sizeOf(f16)) catch return error.ByteSizeOverflow;
        scales_total = std.math.mul(u64, n_kv * 2, sc_head_bytes) catch return error.ByteSizeOverflow;
    }

    const r: u64 = @intCast(cfg.indexer_compress_ratio);
    const num_complete_blks: u64 = seq_u64 / r;
    const idx_hd: u64 = @intCast(cfg.indexer_head_dim);
    const blk_bytes = std.math.mul(u64, num_complete_blks, idx_hd * @sizeOf(f16)) catch return error.ByteSizeOverflow;
    const tail_rows: u64 = @max(@as(u64, 1), cfg.indexer_compress_ratio -| 1);
    const tail_bytes = std.math.mul(u64, tail_rows, idx_hd * @sizeOf(f16)) catch return error.ByteSizeOverflow;

    const a = std.math.add(u64, kv_total, scales_total) catch return error.ByteSizeOverflow;
    const b = std.math.add(u64, blk_bytes, tail_bytes) catch return error.ByteSizeOverflow;
    return std.math.add(u64, a, b) catch return error.ByteSizeOverflow;
}

fn gdnConvBytes(cfg: *const Qwen4Config) u64 {
    return @as(u64, cfg.linear_conv_kernel_dim) * @as(u64, cfg.gdnConvDim()) * @sizeOf(f32);
}

fn gdnSsmBytes(cfg: *const Qwen4Config) u64 {
    return @as(u64, cfg.linear_num_value_heads) * @as(u64, cfg.linear_key_head_dim) * @as(u64, cfg.linear_value_head_dim) * @sizeOf(f32);
}

fn pleConvBytes(cfg: *const Qwen4Config) u64 {
    return @as(u64, cfg.pleConvStateLen()) * @as(u64, cfg.hcDim()) * @sizeOf(f32);
}

const DFlash2Layout = struct {
    num_layers: u32 = 0,
    kv_dim: u32 = 0,
    ring_cap: u32 = 0,
    ctx_len: u32 = 0,
    kv_f16: bool = false,
};

fn computeDflash2Fingerprint(cfg: *const DFlash2Config, precision: WeightPrecision, total_params: usize) u64 {
    var h = std.hash.Wyhash.init(0x4446_4C32_4B56_4348);
    const vals = [_]u64{
        @intCast(total_params),
        @backingInt(precision),
        @intCast(cfg.vocab_size),
        @intCast(cfg.hidden_size),
        @intCast(cfg.intermediate_size),
        @intCast(cfg.num_hidden_layers),
        @intCast(cfg.num_attention_heads),
        @intCast(cfg.num_key_value_heads),
        @intCast(cfg.head_dim),
        @as(u32, @bitCast(cfg.rms_norm_eps)),
        @as(u32, @bitCast(cfg.rope_theta)),
        @intCast(cfg.sliding_window),
        @intCast(cfg.num_target_layers),
        @intCast(cfg.num_target_taps),
    };
    for (vals) |v| {
        const le = std.mem.nativeToLittle(u64, v);
        h.update(std.mem.asBytes(&le));
    }
    for (cfg.targetLayers()) |tid| {
        const le = std.mem.nativeToLittle(u64, @intCast(tid));
        h.update(std.mem.asBytes(&le));
    }
    return h.final();
}

fn dflash2PerRingBytes(layout: DFlash2Layout) KvDiskCacheError!u64 {
    const slots: u64 = @min(@as(u64, layout.ctx_len), @as(u64, layout.ring_cap));
    const elem_bytes: u64 = if (layout.kv_f16) @sizeOf(u16) else @sizeOf(f32);
    const row_bytes = std.math.mul(u64, @as(u64, layout.kv_dim), elem_bytes) catch return error.ByteSizeOverflow;
    return std.math.mul(u64, slots, row_bytes) catch return error.ByteSizeOverflow;
}

fn dflash2PayloadBytes(layout: DFlash2Layout) KvDiskCacheError!u64 {
    const per_ring = try dflash2PerRingBytes(layout);
    const per_layer = std.math.mul(u64, 2, per_ring) catch return error.ByteSizeOverflow;
    return std.math.mul(u64, @as(u64, layout.num_layers), per_layer) catch return error.ByteSizeOverflow;
}

fn dflash2SessionMatchesHeader(df: *const DFlash2MetalSession, hdr: *const Header) bool {
    if (!hdr.hasDflash2()) return false;
    const cfg = &df.weights.config;
    if (hdr.dflash2_num_layers != cfg.num_hidden_layers) return false;
    if (hdr.dflash2_num_layers != df.kv_rings.len) return false;
    if (hdr.dflash2_kv_dim != cfg.kvDim()) return false;
    if (hdr.dflash2_ring_cap != df.ring_cap) return false;
    if (hdr.dflash2_kv_f16 != df.kv_f16) return false;
    if (hdr.dflash2_ctx_len != hdr.seq_len) return false;
    const fp = computeDflash2Fingerprint(cfg, df.weights.precision, df.weights.total_params);
    return hdr.dflash2_fingerprint == fp;
}

/// Checks whether `sub_path` exists and starts with the current `RFKV0002` magic + version,
/// so stale `RFKV0001` entries are transparently superseded instead of blocking a fresh save.
pub fn isCurrentCacheFile(dir: Io.Dir, io: Io, sub_path: []const u8) bool {
    var f = dir.openFile(io, sub_path, .{ .mode = .read_only }) catch return false;
    defer f.close(io);
    var head: [12]u8 = undefined;
    rfrt_io.readExactAt(&f, io, 0, &head) catch return false;
    if (!std.mem.eql(u8, head[0..8], &RFKV_MAGIC)) return false;
    return std.mem.readInt(u32, head[8..12], .little) == RFKV_VERSION;
}

fn computeExpectedFileSize(
    cfg: *const Qwen4Config,
    kv_precision: KvPrecision,
    seq_len: u32,
    flags: u32,
    mtp_pos: u32,
    vocab_size: u32,
    df_layout: DFlash2Layout,
) KvDiskCacheError!u64 {
    var total: u64 = RFKV_HEADER_BYTES;
    const tok_bytes = std.math.mul(u64, seq_len, @sizeOf(u32)) catch return error.ByteSizeOverflow;
    total = std.math.add(u64, total, tok_bytes) catch return error.ByteSizeOverflow;

    const num_qsa: u64 = @intCast(cfg.numFullAttnLayers());
    const num_gdn: u64 = @intCast(cfg.numLinearAttnLayers());

    const qsa_one = try qsaLayerPayloadBytes(cfg, kv_precision, seq_len);
    const qsa_all = std.math.mul(u64, num_qsa, qsa_one) catch return error.ByteSizeOverflow;
    total = std.math.add(u64, total, qsa_all) catch return error.ByteSizeOverflow;

    const gdn_one = gdnConvBytes(cfg) + gdnSsmBytes(cfg);
    const gdn_all = std.math.mul(u64, num_gdn, gdn_one) catch return error.ByteSizeOverflow;
    total = std.math.add(u64, total, gdn_all) catch return error.ByteSizeOverflow;

    if ((flags & FLAG_HAS_PLE) != 0) {
        total = std.math.add(u64, total, pleConvBytes(cfg)) catch return error.ByteSizeOverflow;
    }
    if ((flags & FLAG_HAS_MTP_STATE) != 0) {
        const hyper_bytes: u64 = @as(u64, cfg.hcDim()) * @sizeOf(f32);
        const mtp_qsa = try qsaLayerPayloadBytes(cfg, kv_precision, mtp_pos);
        total = std.math.add(u64, total, hyper_bytes + mtp_qsa) catch return error.ByteSizeOverflow;
    }
    if ((flags & FLAG_HAS_DFLASH2) != 0) {
        const df_bytes = try dflash2PayloadBytes(df_layout);
        total = std.math.add(u64, total, df_bytes) catch return error.ByteSizeOverflow;
    }
    if ((flags & FLAG_HAS_LOGITS) != 0) {
        const lg_bytes = std.math.mul(u64, vocab_size, @sizeOf(f32)) catch return error.ByteSizeOverflow;
        total = std.math.add(u64, total, lg_bytes) catch return error.ByteSizeOverflow;
    }
    return total;
}

const StagingBlitWriter = struct {
    device: *metal.Device,
    file: *Io.File,
    io: Io,
    file_offset: *u64,
    staging_buf: Buffer,
    staging_bytes: []u8,
    used: usize = 0,
    cmd: ?CommandBuffer = null,
    blit: ?BlitEncoder = null,

    fn init(device: *metal.Device, file: *Io.File, io: Io, file_offset: *u64, max_needed_bytes: u64) !StagingBlitWriter {
        const cap: usize = @intCast(@max(@as(u64, 4096), @min(max_needed_bytes, STAGING_CAP_BYTES)));
        var buf = try device.allocShared(cap);
        errdefer buf.deinit();
        const bytes = try buf.asBytesMut();
        return .{
            .device = device,
            .file = file,
            .io = io,
            .file_offset = file_offset,
            .staging_buf = buf,
            .staging_bytes = bytes,
        };
    }

    fn deinit(self: *StagingBlitWriter) void {
        if (self.blit) |*b| {
            b.end();
            self.blit = null;
        }
        if (self.cmd) |*c| {
            c.deinit();
            self.cmd = null;
        }
        self.staging_buf.deinit();
    }

    fn flush(self: *StagingBlitWriter) !void {
        if (self.used == 0) return;
        if (self.blit) |*b| {
            b.end();
            self.blit = null;
        }
        if (self.cmd) |*c| {
            _ = try c.commitAndWait(null, "kv_disk_save_blit");
            c.deinit();
            self.cmd = null;
        }
        try rfrt_io.writeExactAt(self.file, self.io, self.file_offset.*, self.staging_bytes[0..self.used]);
        self.file_offset.* += self.used;
        self.used = 0;
    }

    fn writePrivateSpan(self: *StagingBlitWriter, src: *const Buffer, src_offset: u64, byte_len: u64) !void {
        var rem = byte_len;
        var cur_off = src_offset;
        while (rem > 0) {
            if (self.used == self.staging_bytes.len) {
                try self.flush();
            }
            if (self.cmd == null) {
                var c = try self.device.beginCommandBuffer();
                errdefer c.deinit();
                const b = try c.beginBlitEncoder();
                self.cmd = c;
                self.blit = b;
            }
            const avail: u64 = @intCast(self.staging_bytes.len - self.used);
            const take = @min(rem, avail);
            try self.blit.?.copy(src, cur_off, &self.staging_buf, @intCast(self.used), take);
            self.used += @intCast(take);
            cur_off += take;
            rem -= take;
        }
    }

    fn streamMFlashField(
        file: *Io.File,
        io: Io,
        file_offset: *u64,
        mf: *mflash_kv_mod.MFlashKvStore,
        layer_idx: usize,
        field: mflash_kv_mod.FieldKind,
        n_kv: usize,
        seq_len: u32,
        row_bytes: usize,
        scratch: []u8,
    ) !void {
        const max_toks: usize = @max(@as(usize, 1), scratch.len / @max(@as(usize, 1), row_bytes));
        for (0..n_kv) |h| {
            var cur: usize = 0;
            while (cur < seq_len) {
                const end = @min(@as(usize, seq_len), cur + max_toks);
                const nbytes = (end - cur) * row_bytes;
                try mf.readLogicalFieldRange(layer_idx, field, h, cur, end, scratch[0..nbytes]);
                try rfrt_io.writeExactAt(file, io, file_offset.*, scratch[0..nbytes]);
                file_offset.* += nbytes;
                cur = end;
            }
        }
    }

    fn writeQsaLayer(
        self: *StagingBlitWriter,
        cfg: *const Qwen4Config,
        qs: *const QsaLayerState,
        seq_len: u32,
        mf_opt: ?*mflash_kv_mod.MFlashKvStore,
        mf_layer_idx: usize,
        mflash_scratch: []u8,
    ) !void {
        const elem_bytes = kvPrecisionBytes(qs.kv_precision);
        const seq_u64: u64 = seq_len;
        const n_kv = cfg.num_key_value_heads;

        if (mf_opt) |mf| {
            try self.flush();
            const kv_row_bytes: usize = cfg.head_dim * @as(usize, @intCast(elem_bytes));
            try streamMFlashField(self.file, self.io, self.file_offset, mf, mf_layer_idx, .k_cache, n_kv, seq_len, kv_row_bytes, mflash_scratch);
            try streamMFlashField(self.file, self.io, self.file_offset, mf, mf_layer_idx, .v_cache, n_kv, seq_len, kv_row_bytes, mflash_scratch);
            if (qs.kv_precision == .i8) {
                const n_groups: usize = (cfg.head_dim + 63) / 64;
                const sc_row_bytes: usize = n_groups * @sizeOf(f16);
                try streamMFlashField(self.file, self.io, self.file_offset, mf, mf_layer_idx, .k_scales, n_kv, seq_len, sc_row_bytes, mflash_scratch);
                try streamMFlashField(self.file, self.io, self.file_offset, mf, mf_layer_idx, .v_scales, n_kv, seq_len, sc_row_bytes, mflash_scratch);
            }
        } else {
            const row_bytes: u64 = seq_u64 * @as(u64, cfg.head_dim) * elem_bytes;
            const head_stride: u64 = @as(u64, qs.padded_seq) * @as(u64, cfg.head_dim) * elem_bytes;

            for (0..n_kv) |h| {
                try self.writePrivateSpan(&qs.k_cache, @as(u64, h) * head_stride, row_bytes);
            }
            for (0..n_kv) |h| {
                try self.writePrivateSpan(&qs.v_cache, @as(u64, h) * head_stride, row_bytes);
            }
            if (qs.kv_precision == .i8) {
                const n_groups: u64 = @intCast((cfg.head_dim + 63) / 64);
                const sc_bytes: u64 = seq_u64 * n_groups * @sizeOf(f16);
                const sc_stride: u64 = @as(u64, qs.padded_seq) * n_groups * @sizeOf(f16);
                const ks = &(qs.k_scales orelse return error.ShapeMismatch);
                const vs = &(qs.v_scales orelse return error.ShapeMismatch);
                for (0..n_kv) |h| {
                    try self.writePrivateSpan(ks, @as(u64, h) * sc_stride, sc_bytes);
                }
                for (0..n_kv) |h| {
                    try self.writePrivateSpan(vs, @as(u64, h) * sc_stride, sc_bytes);
                }
            }
        }
        const used_blks = seq_u64 / @as(u64, cfg.indexer_compress_ratio);
        if (used_blks > 0) {
            const blk_bytes = used_blks * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16);
            try self.writePrivateSpan(&qs.idx_block_k, 0, blk_bytes);
        }
        const tail_buf = qs.curTailConst();
        try self.writePrivateSpan(tail_buf, 0, tail_buf.logical_bytes);
    }
};

const StagingBlitReader = struct {
    device: *metal.Device,
    file: *Io.File,
    io: Io,
    file_offset: *u64,
    rem_section_bytes: u64 = 0,
    staging_buf: Buffer,
    staging_bytes: []u8,
    used: usize = 0,
    valid: usize = 0,
    cmd: ?CommandBuffer = null,
    blit: ?BlitEncoder = null,

    fn init(device: *metal.Device, file: *Io.File, io: Io, file_offset: *u64, max_needed_bytes: u64) !StagingBlitReader {
        const cap: usize = @intCast(@max(@as(u64, 4096), @min(max_needed_bytes, STAGING_CAP_BYTES)));
        var buf = try device.allocShared(cap);
        errdefer buf.deinit();
        const bytes = try buf.asBytesMut();
        return .{
            .device = device,
            .file = file,
            .io = io,
            .file_offset = file_offset,
            .staging_buf = buf,
            .staging_bytes = bytes,
        };
    }

    fn deinit(self: *StagingBlitReader) void {
        if (self.blit) |*b| {
            b.end();
            self.blit = null;
        }
        if (self.cmd) |*c| {
            c.deinit();
            self.cmd = null;
        }
        self.staging_buf.deinit();
    }

    fn beginSection(self: *StagingBlitReader, section_bytes: u64) void {
        self.rem_section_bytes = section_bytes;
        self.used = 0;
        self.valid = 0;
    }

    fn flush(self: *StagingBlitReader) !void {
        if (self.blit) |*b| {
            b.end();
            self.blit = null;
        }
        if (self.cmd) |*c| {
            _ = try c.commitAndWait(null, "kv_disk_load_blit");
            c.deinit();
            self.cmd = null;
        }
    }

    fn readToPrivateSpan(self: *StagingBlitReader, dst: *Buffer, dst_offset: u64, byte_len: u64) !void {
        var rem = byte_len;
        var cur_off = dst_offset;
        while (rem > 0) {
            if (self.used == self.valid) {
                try self.flush();
                if (self.rem_section_bytes == 0) return error.TruncatedFile;
                const want: usize = @intCast(@min(self.rem_section_bytes, @as(u64, self.staging_bytes.len)));
                try rfrt_io.readExactAt(self.file, self.io, self.file_offset.*, self.staging_bytes[0..want]);
                self.file_offset.* += want;
                self.rem_section_bytes -= want;
                self.used = 0;
                self.valid = want;
            }
            if (self.cmd == null) {
                var c = try self.device.beginCommandBuffer();
                errdefer c.deinit();
                const b = try c.beginBlitEncoder();
                self.cmd = c;
                self.blit = b;
            }
            const avail: u64 = @intCast(self.valid - self.used);
            const take = @min(rem, avail);
            try self.blit.?.copy(&self.staging_buf, @intCast(self.used), dst, cur_off, take);
            self.used += @intCast(take);
            cur_off += take;
            rem -= take;
        }
    }

    fn streamMFlashField(
        file: *Io.File,
        io: Io,
        file_offset: *u64,
        mf: *mflash_kv_mod.MFlashKvStore,
        layer_idx: usize,
        field: mflash_kv_mod.FieldKind,
        n_kv: usize,
        seq_len: u32,
        row_bytes: usize,
        scratch: []u8,
    ) !void {
        const max_toks: usize = @max(@as(usize, 1), scratch.len / @max(@as(usize, 1), row_bytes));
        for (0..n_kv) |h| {
            var cur: usize = 0;
            while (cur < seq_len) {
                const end = @min(@as(usize, seq_len), cur + max_toks);
                const nbytes = (end - cur) * row_bytes;
                try rfrt_io.readExactAt(file, io, file_offset.*, scratch[0..nbytes]);
                file_offset.* += nbytes;
                try mf.writeLoadedFieldRange(layer_idx, field, h, cur, end, scratch[0..nbytes]);
                cur = end;
            }
        }
    }

    fn readQsaLayer(
        self: *StagingBlitReader,
        cfg: *const Qwen4Config,
        qs: *QsaLayerState,
        seq_len: u32,
        mf_opt: ?*mflash_kv_mod.MFlashKvStore,
        mf_layer_idx: usize,
        mflash_scratch: []u8,
    ) !void {
        const elem_bytes = kvPrecisionBytes(qs.kv_precision);
        const seq_u64: u64 = seq_len;
        const n_kv = cfg.num_key_value_heads;
        const used_blks = seq_u64 / @as(u64, cfg.indexer_compress_ratio);
        const blk_bytes: u64 = if (used_blks > 0) used_blks * @as(u64, cfg.indexer_head_dim) * @sizeOf(f16) else 0;
        const tail_buf = qs.curTail();

        if (mf_opt) |mf| {
            std.debug.assert(self.used == self.valid and self.rem_section_bytes == 0);
            mf.prepareDiskLoadLayerPlan(mf_layer_idx, seq_len);
            const kv_row_bytes: usize = cfg.head_dim * @as(usize, @intCast(elem_bytes));
            try streamMFlashField(self.file, self.io, self.file_offset, mf, mf_layer_idx, .k_cache, n_kv, seq_len, kv_row_bytes, mflash_scratch);
            try streamMFlashField(self.file, self.io, self.file_offset, mf, mf_layer_idx, .v_cache, n_kv, seq_len, kv_row_bytes, mflash_scratch);
            if (qs.kv_precision == .i8) {
                const n_groups: usize = (cfg.head_dim + 63) / 64;
                const sc_row_bytes: usize = n_groups * @sizeOf(f16);
                try streamMFlashField(self.file, self.io, self.file_offset, mf, mf_layer_idx, .k_scales, n_kv, seq_len, sc_row_bytes, mflash_scratch);
                try streamMFlashField(self.file, self.io, self.file_offset, mf, mf_layer_idx, .v_scales, n_kv, seq_len, sc_row_bytes, mflash_scratch);
            }
            self.beginSection(blk_bytes + tail_buf.logical_bytes);
            if (blk_bytes > 0) {
                try self.readToPrivateSpan(&qs.idx_block_k, 0, blk_bytes);
            }
            try self.readToPrivateSpan(tail_buf, 0, tail_buf.logical_bytes);
            try self.flush();
            return;
        }

        const row_bytes: u64 = seq_u64 * @as(u64, cfg.head_dim) * elem_bytes;
        const head_stride: u64 = @as(u64, qs.padded_seq) * @as(u64, cfg.head_dim) * elem_bytes;

        for (0..n_kv) |h| {
            try self.readToPrivateSpan(&qs.k_cache, @as(u64, h) * head_stride, row_bytes);
        }
        for (0..n_kv) |h| {
            try self.readToPrivateSpan(&qs.v_cache, @as(u64, h) * head_stride, row_bytes);
        }
        if (qs.kv_precision == .i8) {
            const n_groups: u64 = @intCast((cfg.head_dim + 63) / 64);
            const sc_bytes: u64 = seq_u64 * n_groups * @sizeOf(f16);
            const sc_stride: u64 = @as(u64, qs.padded_seq) * n_groups * @sizeOf(f16);
            const ks = &(qs.k_scales orelse return error.ShapeMismatch);
            const vs = &(qs.v_scales orelse return error.ShapeMismatch);
            for (0..n_kv) |h| {
                try self.readToPrivateSpan(ks, @as(u64, h) * sc_stride, sc_bytes);
            }
            for (0..n_kv) |h| {
                try self.readToPrivateSpan(vs, @as(u64, h) * sc_stride, sc_bytes);
            }
        }
        if (blk_bytes > 0) {
            try self.readToPrivateSpan(&qs.idx_block_k, 0, blk_bytes);
        }
        try self.readToPrivateSpan(tail_buf, 0, tail_buf.logical_bytes);
    }
};

fn writeU32Slice(file: *Io.File, io: Io, offset: *u64, values: []const u32, allocator: std.mem.Allocator) !void {
    if (values.len == 0) return;
    if (comptime builtin.cpu.arch.endian() == .little) {
        const bytes = std.mem.sliceAsBytes(values);
        try rfrt_io.writeExactAt(file, io, offset.*, bytes);
        offset.* += bytes.len;
    } else {
        const tmp = try allocator.alloc(u8, values.len * @sizeOf(u32));
        defer allocator.free(tmp);
        for (values, 0..) |v, i| {
            std.mem.writeInt(u32, tmp[i * 4 ..][0..4], v, .little);
        }
        try rfrt_io.writeExactAt(file, io, offset.*, tmp);
        offset.* += tmp.len;
    }
}

fn writeF32Slice(file: *Io.File, io: Io, offset: *u64, values: []const f32, allocator: std.mem.Allocator) !void {
    if (values.len == 0) return;
    if (comptime builtin.cpu.arch.endian() == .little) {
        const bytes = std.mem.sliceAsBytes(values);
        try rfrt_io.writeExactAt(file, io, offset.*, bytes);
        offset.* += bytes.len;
    } else {
        const tmp = try allocator.alloc(u8, values.len * @sizeOf(f32));
        defer allocator.free(tmp);
        for (values, 0..) |v, i| {
            std.mem.writeInt(u32, tmp[i * 4 ..][0..4], @bitCast(v), .little);
        }
        try rfrt_io.writeExactAt(file, io, offset.*, tmp);
        offset.* += tmp.len;
    }
}

fn readU32SliceAt(file: *Io.File, io: Io, offset: u64, dst: []u32) !void {
    if (dst.len == 0) return;
    const raw = std.mem.sliceAsBytes(dst);
    try rfrt_io.readExactAt(file, io, offset, raw);
    if (comptime builtin.cpu.arch.endian() != .little) {
        for (dst) |*v| v.* = std.mem.littleToNative(u32, v.*);
    }
}

fn readF32SliceAt(file: *Io.File, io: Io, offset: u64, dst: []f32) !void {
    if (dst.len == 0) return;
    const raw = std.mem.sliceAsBytes(dst);
    try rfrt_io.readExactAt(file, io, offset, raw);
    if (comptime builtin.cpu.arch.endian() != .little) {
        for (dst) |*v| v.* = @bitCast(std.mem.littleToNative(u32, @as(u32, @bitCast(v.*))));
    }
}

fn tryReadExistingCreatedUnix(dir: Io.Dir, io: Io, sub_path: []const u8) ?i64 {
    var f = dir.openFile(io, sub_path, .{ .mode = .read_only }) catch return null;
    defer f.close(io);
    setNoCache(f);
    var hdr_raw: [RFKV_HEADER_BYTES]u8 = undefined;
    rfrt_io.readExactAt(&f, io, 0, &hdr_raw) catch return null;
    const hdr = Header.decode(&hdr_raw) catch return null;
    return hdr.created_unix;
}

/// Atomically persists the full `Qwen4MetalSession` state (QSA KV/scales/indexer, GDN conv/SSM,
/// PLE conv/ngram window, optional MTP KV+hyper, and optional prefill logits) to
/// `<dir_path>/<prefix_hash_hex>.rfkv` using `F_NOCACHE`, then runs `prune`.
pub fn save(
    allocator: std.mem.Allocator,
    io: Io,
    dir_path: []const u8,
    model_fingerprint: u64,
    session: *Qwen4MetalSession,
    tokens: []const u32,
    opts: SaveOptions,
) !SaveResult {
    try session.waitInFlightPrefill();
    try session.flushPendingReplay();

    if (tokens.len == 0 or tokens.len != session.pos) return error.ShapeMismatch;
    const seq_len = std.math.cast(u32, tokens.len) orelse return error.ByteSizeOverflow;

    const cfg = &session.weights.config;
    const kv_prec = session.scfg.kv_precision;

    var flags: u32 = 0;
    if (cfg.has_ple) {
        if (session.curPleConv() == null) return error.ShapeMismatch;
        flags |= FLAG_HAS_PLE;
    }
    const save_mtp = (session.mtp_qsa_state != null and session.last_pre_mixer_hyper != null and session.mtp_pos > 0);
    const mtp_pos_u32: u32 = if (save_mtp)
        (std.math.cast(u32, session.mtp_pos) orelse return error.ByteSizeOverflow)
    else
        0;
    if (save_mtp) flags |= FLAG_HAS_MTP_STATE;

    if (opts.logits) |lg| {
        if (lg.len != cfg.vocab_size) return error.ShapeMismatch;
        flags |= FLAG_HAS_LOGITS;
    }

    var df_layout = DFlash2Layout{};
    var df_fingerprint: u64 = 0;
    if (opts.dflash2_session) |df| {
        if (df.stashed_tap_count > 0 or df.in_flight_stash_cmd != null) {
            try df.flushStashedTargetContextGpu();
        }
        if (df.ctx_len != tokens.len) return error.ShapeMismatch;
        if (df.kv_rings.len != df.weights.config.num_hidden_layers) return error.ShapeMismatch;
        flags |= FLAG_HAS_DFLASH2;
        df_layout = .{
            .num_layers = std.math.cast(u32, df.weights.config.num_hidden_layers) orelse return error.ByteSizeOverflow,
            .kv_dim = std.math.cast(u32, df.weights.config.kvDim()) orelse return error.ByteSizeOverflow,
            .ring_cap = std.math.cast(u32, df.ring_cap) orelse return error.ByteSizeOverflow,
            .ctx_len = std.math.cast(u32, df.ctx_len) orelse return error.ByteSizeOverflow,
            .kv_f16 = df.kv_f16,
        };
        df_fingerprint = computeDflash2Fingerprint(&df.weights.config, df.weights.precision, df.weights.total_params);
    }

    const vocab_u32: u32 = std.math.cast(u32, cfg.vocab_size) orelse return error.ByteSizeOverflow;
    const expected_file_size = try computeExpectedFileSize(cfg, kv_prec, seq_len, flags, mtp_pos_u32, vocab_u32, df_layout);

    const file_hex = computePrefixHashHex(model_fingerprint, kv_prec, tokens);
    const file_name = formatCacheFileName(&file_hex);

    const cwd = Io.Dir.cwd();
    try cwd.createDirPath(io, dir_path);
    var cache_dir = try cwd.openDir(io, dir_path, .{});
    defer cache_dir.close(io);

    const now_unix: i64 = Io.Clock.real.now(io).toSeconds();
    const created_unix: i64 = tryReadExistingCreatedUnix(cache_dir, io, &file_name) orelse now_unix;

    const hdr = Header{
        .flags = flags,
        .model_fingerprint = model_fingerprint,
        .kv_quant = kv_prec,
        .dflash2_kv_f16 = df_layout.kv_f16,
        .mtp_pos = mtp_pos_u32,
        .seq_len = seq_len,
        .num_layers = @intCast(cfg.num_hidden_layers),
        .num_qsa_layers = @intCast(cfg.numFullAttnLayers()),
        .num_gdn_layers = @intCast(cfg.numLinearAttnLayers()),
        .token_count = seq_len,
        .vocab_size = vocab_u32,
        .created_unix = created_unix,
        .last_used_unix = now_unix,
        .mrope_pos_offset = session.mrope_pos_offset,
        .ple_prev = session.ple_prev,
        .expected_file_size = expected_file_size,
        .dflash2_num_layers = df_layout.num_layers,
        .dflash2_kv_dim = df_layout.kv_dim,
        .dflash2_ring_cap = df_layout.ring_cap,
        .dflash2_ctx_len = df_layout.ctx_len,
        .dflash2_fingerprint = df_fingerprint,
    };
    var hdr_raw: [RFKV_HEADER_BYTES]u8 = undefined;
    hdr.encode(&hdr_raw);

    const tmp_seq = tmp_counter.fetchAdd(1, .monotonic);
    var tmp_buf: [96]u8 = undefined;
    const tmp_name = std.fmt.bufPrint(&tmp_buf, ".tmp.{s}.{d}.rfkv", .{ file_hex, tmp_seq }) catch unreachable;

    var tmp_file = try cache_dir.createFile(io, tmp_name, .{ .read = true, .truncate = true });
    var tmp_closed = false;
    errdefer {
        if (!tmp_closed) tmp_file.close(io);
        cache_dir.deleteFile(io, tmp_name) catch {};
    }
    setNoCache(tmp_file);

    var file_offset: u64 = 0;
    try rfrt_io.writeExactAt(&tmp_file, io, 0, &hdr_raw);
    file_offset += RFKV_HEADER_BYTES;

    try writeU32Slice(&tmp_file, io, &file_offset, tokens, allocator);

    const qsa_total_bytes = @as(u64, cfg.numFullAttnLayers()) * try qsaLayerPayloadBytes(cfg, kv_prec, seq_len);
    const mtp_total_bytes: u64 = if (save_mtp)
        @as(u64, cfg.hcDim()) * @sizeOf(f32) + try qsaLayerPayloadBytes(cfg, kv_prec, mtp_pos_u32)
    else
        0;
    const df_total_bytes: u64 = if (opts.dflash2_session != null)
        try dflash2PayloadBytes(df_layout)
    else
        0;
    const max_private_bytes = @max(@max(qsa_total_bytes, mtp_total_bytes), df_total_bytes);

    if (max_private_bytes > 0) {
        const elem_bytes: usize = @intCast(kvPrecisionBytes(kv_prec));
        const need_mflash_scratch = (session.mflash_kv != null or (save_mtp and session.mtp_mflash_kv != null));
        const max_tok_chunk: usize = @max(@as(usize, 16), @min(@as(usize, @max(seq_len, mtp_pos_u32)), 16384));
        const mflash_scratch: []u8 = if (need_mflash_scratch)
            try allocator.alloc(u8, max_tok_chunk * cfg.head_dim * elem_bytes)
        else
            &.{};
        defer if (mflash_scratch.len > 0) allocator.free(mflash_scratch);

        var writer = try StagingBlitWriter.init(session.device, &tmp_file, io, &file_offset, max_private_bytes);
        defer writer.deinit();

        const main_mf: ?*mflash_kv_mod.MFlashKvStore = if (session.mflash_kv) |*mf| mf else null;
        var qsa_i: usize = 0;
        for (session.layer_states) |*st| {
            if (st.* == .full_attention) {
                try writer.writeQsaLayer(cfg, &st.full_attention, seq_len, main_mf, qsa_i, mflash_scratch);
                qsa_i += 1;
            }
        }
        try writer.flush();

        // GDN / DeltaNet states sit directly in `storageModeShared` unified memory.
        for (session.layer_states) |*st| {
            if (st.* == .linear_attention) {
                const g = &st.linear_attention;
                const conv_bytes = try g.curConv().asBytesConst();
                try rfrt_io.writeExactAt(&tmp_file, io, file_offset, conv_bytes);
                file_offset += conv_bytes.len;

                const ssm_bytes = try g.curSsm().asBytesConst();
                try rfrt_io.writeExactAt(&tmp_file, io, file_offset, ssm_bytes);
                file_offset += ssm_bytes.len;
            }
        }

        if (cfg.has_ple) {
            const pconv = session.curPleConv().?;
            const pbytes = try pconv.asBytesConst();
            try rfrt_io.writeExactAt(&tmp_file, io, file_offset, pbytes);
            file_offset += pbytes.len;
        }

        if (save_mtp) {
            const last_h = session.activeLastHyper();
            const hyper_bytes: u64 = @as(u64, cfg.hcDim()) * @sizeOf(f32);
            try writer.writePrivateSpan(last_h, 0, hyper_bytes);
            const mtp_mf: ?*mflash_kv_mod.MFlashKvStore = if (session.mtp_mflash_kv) |*mf| mf else null;
            try writer.writeQsaLayer(cfg, &session.mtp_qsa_state.?, mtp_pos_u32, mtp_mf, 0, mflash_scratch);
            try writer.flush();
        }

        if (opts.dflash2_session) |df| {
            const per_ring_bytes = try dflash2PerRingBytes(df_layout);
            for (df.kv_rings) |*ring| {
                try writer.writePrivateSpan(&ring.k_ring, 0, per_ring_bytes);
                try writer.writePrivateSpan(&ring.v_ring, 0, per_ring_bytes);
            }
            try writer.flush();
        }
    } else {
        for (session.layer_states) |*st| {
            if (st.* == .linear_attention) {
                const g = &st.linear_attention;
                const conv_bytes = try g.curConv().asBytesConst();
                try rfrt_io.writeExactAt(&tmp_file, io, file_offset, conv_bytes);
                file_offset += conv_bytes.len;

                const ssm_bytes = try g.curSsm().asBytesConst();
                try rfrt_io.writeExactAt(&tmp_file, io, file_offset, ssm_bytes);
                file_offset += ssm_bytes.len;
            }
        }
        if (cfg.has_ple) {
            const pconv = session.curPleConv().?;
            const pbytes = try pconv.asBytesConst();
            try rfrt_io.writeExactAt(&tmp_file, io, file_offset, pbytes);
            file_offset += pbytes.len;
        }
    }

    if (opts.logits) |lg| {
        try writeF32Slice(&tmp_file, io, &file_offset, lg, allocator);
    }

    if (file_offset != expected_file_size) return error.ShapeMismatch;

    try tmp_file.sync(io);
    tmp_file.close(io);
    tmp_closed = true;

    try cache_dir.rename(tmp_name, cache_dir, &file_name, io);

    const prune_stats = try prune(allocator, io, dir_path, opts.ttl_days, opts.max_bytes);

    return .{
        .file_hex = file_hex,
        .file_name = file_name,
        .seq_len = tokens.len,
        .bytes_written = expected_file_size,
        .saved_dflash2 = (opts.dflash2_session != null),
        .prune_stats = prune_stats,
    };
}

/// Scans `.rfkv` entries in `dir_path` (reading only header + tokens with `F_NOCACHE`)
/// and returns the longest exact prefix match `saved_tokens == req_tokens[0..saved_tokens.len]`.
pub fn findBestMatch(
    allocator: std.mem.Allocator,
    io: Io,
    dir_path: []const u8,
    model_fingerprint: u64,
    kv_precision: KvPrecision,
    req_tokens: []const u32,
    opts: FindOptions,
) !?DiskMatch {
    if (req_tokens.len == 0) return null;

    var dir = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer dir.close(io);

    var tokens_scratch: std.ArrayList(u32) = .empty;
    defer tokens_scratch.deinit(allocator);

    var best_name: ?[]u8 = null;
    errdefer if (best_name) |bn| allocator.free(bn);
    var best_len: usize = 0;
    var best_mtime_ns: i96 = std.math.minInt(i96);
    var best_has_logits = false;
    var best_created_unix: i64 = 0;
    var best_last_used_unix: i64 = 0;
    var best_file_size: u64 = 0;

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!isKvCacheFileName(entry.name)) continue;

        var file = dir.openFile(io, entry.name, .{ .mode = .read_only }) catch continue;
        defer file.close(io);
        setNoCache(file);

        const st = file.stat(io) catch continue;
        if (st.size < RFKV_HEADER_BYTES) continue;

        var hdr_raw: [RFKV_HEADER_BYTES]u8 = undefined;
        rfrt_io.readExactAt(&file, io, 0, &hdr_raw) catch continue;
        const hdr = Header.decode(&hdr_raw) catch continue;

        if (hdr.model_fingerprint != model_fingerprint) continue;
        if (hdr.kv_quant != kv_precision) continue;
        if (hdr.expected_file_size != st.size) continue;

        const saved_len: usize = @intCast(hdr.token_count);
        if (saved_len == 0 or saved_len > req_tokens.len) continue;
        if (opts.require_logits_on_exact and saved_len == req_tokens.len and !hdr.hasLogits()) continue;

        const mtime_ns = st.mtime.toNanoseconds();
        if (saved_len < best_len) continue;
        if (saved_len == best_len and mtime_ns <= best_mtime_ns) continue;

        // O(1) first/last token boundary rejection before reading the full token list.
        var first_tok_arr: [1]u32 = undefined;
        readU32SliceAt(&file, io, RFKV_HEADER_BYTES, &first_tok_arr) catch continue;
        if (first_tok_arr[0] != req_tokens[0]) continue;
        if (saved_len > 1) {
            var last_tok_arr: [1]u32 = undefined;
            const last_off: u64 = RFKV_HEADER_BYTES + @as(u64, saved_len - 1) * @sizeOf(u32);
            readU32SliceAt(&file, io, last_off, &last_tok_arr) catch continue;
            if (last_tok_arr[0] != req_tokens[saved_len - 1]) continue;
        }

        try tokens_scratch.resize(allocator, saved_len);
        readU32SliceAt(&file, io, RFKV_HEADER_BYTES, tokens_scratch.items) catch continue;
        if (!std.mem.eql(u32, tokens_scratch.items, req_tokens[0..saved_len])) continue;

        const dup_name = try allocator.dupe(u8, entry.name);
        if (best_name) |old| allocator.free(old);
        best_name = dup_name;
        best_len = saved_len;
        best_mtime_ns = mtime_ns;
        best_has_logits = hdr.hasLogits();
        best_created_unix = hdr.created_unix;
        best_last_used_unix = hdr.last_used_unix;
        best_file_size = st.size;
    }

    const chosen_name = best_name orelse return null;
    errdefer allocator.free(chosen_name);
    const full_path = try std.fs.path.join(allocator, &.{ dir_path, chosen_name });

    var hex: [32]u8 = @splat(0);
    const copy_hex = @min(@as(usize, 32), chosen_name.len -| FILE_EXTENSION.len);
    @memcpy(hex[0..copy_hex], chosen_name[0..copy_hex]);

    return .{
        .file_path = full_path,
        .file_name = chosen_name,
        .file_hex = hex,
        .match_len = best_len,
        .has_logits = best_has_logits,
        .created_unix = best_created_unix,
        .last_used_unix = best_last_used_unix,
        .file_size = best_file_size,
    };
}

/// Restores a persisted `.rfkv` snapshot directly into `session` (`ensureQsaCapacity`, GPU QSA
/// private buffers via staging+blit, GDN `storageModeShared`, PLE, optional MTP, and optional
/// logits) and updates the file's `mtime` for LRU eviction.
pub fn load(
    allocator: std.mem.Allocator,
    io: Io,
    file_path: []const u8,
    session: *Qwen4MetalSession,
    opts: LoadOptions,
) !LoadResult {
    var file = try Io.Dir.cwd().openFile(io, file_path, .{ .mode = .read_only });
    defer file.close(io);
    setNoCache(file);

    const st = try file.stat(io);
    if (st.size < RFKV_HEADER_BYTES) return error.TruncatedFile;

    var hdr_raw: [RFKV_HEADER_BYTES]u8 = undefined;
    try rfrt_io.readExactAt(&file, io, 0, &hdr_raw);
    const hdr = try Header.decode(&hdr_raw);

    if (opts.expected_fingerprint) |fp| {
        if (hdr.model_fingerprint != fp) return error.ModelMismatch;
    }

    const cfg = &session.weights.config;
    if (hdr.kv_quant != session.scfg.kv_precision) return error.KvPrecisionMismatch;
    if (hdr.num_layers != cfg.num_hidden_layers or
        hdr.num_qsa_layers != cfg.numFullAttnLayers() or
        hdr.num_gdn_layers != cfg.numLinearAttnLayers())
    {
        return error.ModelMismatch;
    }
    if (hdr.hasPle() != cfg.has_ple) return error.ModelMismatch;
    if (hdr.hasMtpState() and (session.mtp_qsa_state == null or session.last_pre_mixer_hyper == null)) {
        return error.ModelMismatch;
    }
    if (hdr.vocab_size != cfg.vocab_size) return error.ModelMismatch;

    const df_layout = DFlash2Layout{
        .num_layers = hdr.dflash2_num_layers,
        .kv_dim = hdr.dflash2_kv_dim,
        .ring_cap = hdr.dflash2_ring_cap,
        .ctx_len = hdr.dflash2_ctx_len,
        .kv_f16 = hdr.dflash2_kv_f16,
    };
    const computed_size = try computeExpectedFileSize(cfg, hdr.kv_quant, hdr.seq_len, hdr.flags, hdr.mtp_pos, hdr.vocab_size, df_layout);
    if (computed_size != hdr.expected_file_size or st.size != hdr.expected_file_size) {
        return error.TruncatedFile;
    }

    const needed_seq = @max(@as(usize, hdr.seq_len), @as(usize, hdr.mtp_pos));
    try session.prepareForDiskLoad(needed_seq);

    var file_offset: u64 = RFKV_HEADER_BYTES + @as(u64, hdr.token_count) * @sizeOf(u32);

    const qsa_total_bytes = @as(u64, hdr.num_qsa_layers) * try qsaLayerPayloadBytes(cfg, hdr.kv_quant, hdr.seq_len);
    const mtp_total_bytes: u64 = if (hdr.hasMtpState())
        @as(u64, cfg.hcDim()) * @sizeOf(f32) + try qsaLayerPayloadBytes(cfg, hdr.kv_quant, hdr.mtp_pos)
    else
        0;
    const df_total_bytes: u64 = if (hdr.hasDflash2())
        try dflash2PayloadBytes(df_layout)
    else
        0;
    const max_private_bytes = @max(@max(qsa_total_bytes, mtp_total_bytes), df_total_bytes);

    var dflash2_loaded = false;
    if (max_private_bytes > 0) {
        const elem_bytes: usize = @intCast(kvPrecisionBytes(hdr.kv_quant));
        const need_mflash_scratch = (session.mflash_kv != null or (hdr.hasMtpState() and session.mtp_mflash_kv != null));
        const max_tok_chunk: usize = @max(@as(usize, 16), @min(needed_seq, 16384));
        const mflash_scratch: []u8 = if (need_mflash_scratch)
            try allocator.alloc(u8, max_tok_chunk * cfg.head_dim * elem_bytes)
        else
            &.{};
        defer if (mflash_scratch.len > 0) allocator.free(mflash_scratch);

        var reader = try StagingBlitReader.init(session.device, &file, io, &file_offset, max_private_bytes);
        defer reader.deinit();

        const main_mf: ?*mflash_kv_mod.MFlashKvStore = if (session.mflash_kv) |*mf| mf else null;
        if (main_mf == null) reader.beginSection(qsa_total_bytes);
        var qsa_i: usize = 0;
        for (session.layer_states) |*st_layer| {
            if (st_layer.* == .full_attention) {
                try reader.readQsaLayer(cfg, &st_layer.full_attention, hdr.seq_len, main_mf, qsa_i, mflash_scratch);
                qsa_i += 1;
            }
        }
        try reader.flush();

        for (session.layer_states) |*st_layer| {
            if (st_layer.* == .linear_attention) {
                const g = &st_layer.linear_attention;
                const conv_bytes = try g.conv_state[0].asBytesMut();
                try rfrt_io.readExactAt(&file, io, file_offset, conv_bytes);
                file_offset += conv_bytes.len;

                const ssm_bytes = try g.ssm_state[0].asBytesMut();
                try rfrt_io.readExactAt(&file, io, file_offset, ssm_bytes);
                file_offset += ssm_bytes.len;
            }
        }

        if (hdr.hasPle()) {
            const pconv = session.curPleConv().?;
            const pbytes = try pconv.asBytesMut();
            try rfrt_io.readExactAt(&file, io, file_offset, pbytes);
            file_offset += pbytes.len;
        }

        if (hdr.hasMtpState()) {
            const last_h = &session.last_pre_mixer_hyper.?;
            const mtp_mf: ?*mflash_kv_mod.MFlashKvStore = if (session.mtp_mflash_kv) |*mf| mf else null;
            if (mtp_mf == null) {
                reader.beginSection(mtp_total_bytes);
                try reader.readToPrivateSpan(last_h, 0, last_h.logical_bytes);
                try reader.readQsaLayer(cfg, &session.mtp_qsa_state.?, hdr.mtp_pos, null, 0, mflash_scratch);
                try reader.flush();
            } else {
                reader.beginSection(last_h.logical_bytes);
                try reader.readToPrivateSpan(last_h, 0, last_h.logical_bytes);
                try reader.flush();
                try reader.readQsaLayer(cfg, &session.mtp_qsa_state.?, hdr.mtp_pos, mtp_mf, 0, mflash_scratch);
            }
        }

        if (hdr.hasDflash2()) {
            if (opts.dflash2_session) |df| {
                if (dflash2SessionMatchesHeader(df, &hdr)) {
                    df.reset();
                    const per_ring_bytes = try dflash2PerRingBytes(df_layout);
                    reader.beginSection(df_total_bytes);
                    for (df.kv_rings) |*ring| {
                        try reader.readToPrivateSpan(&ring.k_ring, 0, per_ring_bytes);
                        try reader.readToPrivateSpan(&ring.v_ring, 0, per_ring_bytes);
                    }
                    try reader.flush();
                    df.ctx_len = hdr.dflash2_ctx_len;
                    dflash2_loaded = true;
                } else {
                    file_offset += df_total_bytes;
                }
            } else {
                file_offset += df_total_bytes;
            }
        }
    } else {
        for (session.layer_states) |*st_layer| {
            if (st_layer.* == .linear_attention) {
                const g = &st_layer.linear_attention;
                const conv_bytes = try g.conv_state[0].asBytesMut();
                try rfrt_io.readExactAt(&file, io, file_offset, conv_bytes);
                file_offset += conv_bytes.len;

                const ssm_bytes = try g.ssm_state[0].asBytesMut();
                try rfrt_io.readExactAt(&file, io, file_offset, ssm_bytes);
                file_offset += ssm_bytes.len;
            }
        }
        if (hdr.hasPle()) {
            const pconv = session.curPleConv().?;
            const pbytes = try pconv.asBytesMut();
            try rfrt_io.readExactAt(&file, io, file_offset, pbytes);
            file_offset += pbytes.len;
        }
    }

    var loaded_logits = false;
    if (hdr.hasLogits()) {
        const lg_bytes: u64 = @as(u64, hdr.vocab_size) * @sizeOf(f32);
        if (opts.logits_out) |dst| {
            if (dst.len < hdr.vocab_size) return error.ShapeMismatch;
            try readF32SliceAt(&file, io, file_offset, dst[0..hdr.vocab_size]);
            loaded_logits = true;
        }
        file_offset += lg_bytes;
    }

    if (file_offset != hdr.expected_file_size) return error.TruncatedFile;

    session.pos = hdr.seq_len;
    session.mtp_pos = hdr.mtp_pos;
    session.mrope_pos_offset = hdr.mrope_pos_offset;
    session.ple_prev = hdr.ple_prev;

    // Touch mtime for LRU eviction ordering without modifying file bytes.
    file.setTimestampsNow(io) catch {};

    return .{
        .seq_len = hdr.seq_len,
        .mtp_pos = hdr.mtp_pos,
        .model_fingerprint = hdr.model_fingerprint,
        .has_logits = hdr.hasLogits(),
        .loaded_logits = loaded_logits,
        .dflash2_loaded = dflash2_loaded,
        .bytes_read = file_offset,
    };
}

/// Removes `.rfkv` entries older than `ttl_days` (when `ttl_days > 0`) and then evicts
/// oldest entries by `mtime` (LRU) until total size in `dir_path` is `<= max_bytes`.
pub fn prune(
    allocator: std.mem.Allocator,
    io: Io,
    dir_path: []const u8,
    ttl_days: u32,
    max_bytes: u64,
) !PruneStats {
    var dir = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return .{},
        else => return err,
    };
    defer dir.close(io);

    const PruneEntry = struct {
        name: []u8,
        size: u64,
        mtime_ns: i96,
    };

    var survivors: std.ArrayList(PruneEntry) = .empty;
    defer {
        for (survivors.items) |it| allocator.free(it.name);
        survivors.deinit(allocator);
    }

    const now_sec: i64 = Io.Clock.real.now(io).toSeconds();
    const ttl_sec: i64 = @as(i64, ttl_days) * 86400;

    var stats = PruneStats{};
    var total_bytes: u64 = 0;

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!isKvCacheFileName(entry.name)) continue;

        const st = dir.statFile(io, entry.name, .{}) catch continue;
        const mtime_sec = st.mtime.toSeconds();
        const age_sec = now_sec - mtime_sec;
        if (ttl_days > 0 and age_sec > ttl_sec) {
            dir.deleteFile(io, entry.name) catch continue;
            stats.deleted_ttl += 1;
            stats.bytes_freed += st.size;
            continue;
        }

        try survivors.append(allocator, .{
            .name = try allocator.dupe(u8, entry.name),
            .size = st.size,
            .mtime_ns = st.mtime.toNanoseconds(),
        });
        total_bytes += st.size;
    }

    if (total_bytes > max_bytes and survivors.items.len > 0) {
        const lessThan = struct {
            fn call(_: void, a: PruneEntry, b: PruneEntry) bool {
                if (a.mtime_ns != b.mtime_ns) return a.mtime_ns < b.mtime_ns;
                return std.mem.order(u8, a.name, b.name) == .lt;
            }
        }.call;
        std.mem.sort(PruneEntry, survivors.items, {}, lessThan);

        var idx: usize = 0;
        while (total_bytes > max_bytes and idx < survivors.items.len) : (idx += 1) {
            const victim = survivors.items[idx];
            dir.deleteFile(io, victim.name) catch continue;
            total_bytes -|= victim.size;
            stats.deleted_quota += 1;
            stats.bytes_freed += victim.size;
        }
        stats.files_remaining = survivors.items.len - stats.deleted_quota;
    } else {
        stats.files_remaining = survivors.items.len;
    }
    stats.bytes_remaining = total_bytes;
    return stats;
}
