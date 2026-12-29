//! DFlash2's draft kernels on CUDA: norms, block_attention, Inkling's top-16, qwen4_dflash2's conv/RoPE/gather.
const std = @import("std");
const hk = @import("dflash2_host_kernels.zig");

const Conv = extern struct { rows: u32, width: u32, group: u32, block: u32, branch: u32, residual: u32 };
const Rope = extern struct { rows: u32, heads: u32, dim: u32 };
const Heads = extern struct { n: u32, heads: u32, dim: u32, cap: u32, begin: u64 };
const Topk = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };

/// Small per-call words: positions [128] i32, the attention table and length, and top-k values and ids.
const at_pos = 0;
const at_table = 512;
const at_lens = 528;
const at_vals = 2048;
const at_ids = 3072;
const small_bytes = 4096;
const max_topk_pairs: usize = (small_bytes - at_vals) / 8;
comptime {
    std.debug.assert(at_lens == at_table + 16);
    std.debug.assert(at_vals + max_topk_pairs * 8 <= small_bytes);
}
/// Optional workspace reserved only when `TF_QWEN4_DFLASH_CUBLAS=1`.
pub const lt_workspace_bytes: usize = 32 << 20;
/// Qwen4's stock vocabulary/hidden pair is the only large head this prototype charges explicitly.
pub const fp8_head_rows: usize = 248320;
pub const fp8_head_hidden: usize = 2048;
/// Persistent qmmf split-K workspace reserved only when `TF_QWEN4_DFLASH_FP8=1`.
pub const fp8_workspace_bytes: usize = 16 << 20;
fn fp8Padded(n: usize) usize {
    return (n + 127) / 128 * 128;
}
/// Packed FP8G weight bytes: one e4m3 code per input plus one fp32 scale per output row and 64-input group.
pub fn fp8PackedBytes(n: usize, k: usize) usize {
    return fp8Padded(n) * k + fp8Padded(n) * (k / 64) * 4;
}
/// Temporary unpadded quantization input bytes held beside one packed output during startup conversion.
pub fn fp8QuantTmpBytes(n: usize, k: usize) usize {
    return n * k + n * (k / 64) * 4;
}
/// Upper bound charged beside the engine, including the largest per-call RoPE table.
pub const device_bytes = small_bytes + hk.rope_table.max_bytes;
/// Admission charge for the kernel buffers, plus optional workspaces. FP8 layer weights replace their BF16 copies;
/// the quantized target-head copy is additive, so the stock head and the split-K workspace are charged here.
pub fn deviceBytesForOptions(lt_enabled: bool, fp8_enabled: bool) usize {
    return device_bytes + (if (lt_enabled) lt_workspace_bytes else 0) +
        (if (fp8_enabled) fp8PackedBytes(fp8_head_rows, fp8_head_hidden) + fp8QuantTmpBytes(fp8_head_rows, fp8_head_hidden) + fp8_workspace_bytes else 0);
}
/// Admission charge for the kernel buffers, plus the cuBLASLt workspace when `lt_enabled` is true.
pub fn deviceBytesFor(lt_enabled: bool) usize {
    return deviceBytesForOptions(lt_enabled, false);
}
/// Admission charge read from the DFlash2 environment (defaults off; malformed values fail in `load`).
pub fn deviceBytes() usize {
    const sys_env = @import("sys").environment;
    return deviceBytesForOptions(
        sys_env.read(bool, "TF_QWEN4_DFLASH_CUBLAS", false) catch false,
        sys_env.read(bool, "TF_QWEN4_DFLASH_FP8", false) catch false,
    );
}

pub fn Kernels(comptime C: type) type {
    const B = @import("cuda_storage.zig").Backend(C);
    const Scratch = @import("arena.zig").Arena(B);
    const T = Scratch.Tensor;
    return struct {
        const Self = @This();
        const qmmf_supported = @hasDecl(C, "qmmf") and @hasDecl(C, "modelopt") and @hasDecl(C, "fp8");
        const QWeight = if (qmmf_supported) C.qmmf.Weight else struct {};
        const QMat = struct { codes: B.Buffer, scales: B.Buffer, weight: QWeight, n: u32, k: u32 };
        const quant_head_key: usize = std.math.maxInt(usize) - 11;
        pub const Attend_ = hk.Attend(T, B.Buffer);
        /// qwen4_dflash2's image, inkling2_dflash2's (top-16), and inkling2_rows's (tiled bf16 multi-row dots).
        pub const Images = struct { draft: []const u8, topk: []const u8, rows: []const u8 };
        a: std.mem.Allocator,
        b: *B,
        draft: C.Module,
        topk_module: C.Module,
        rows_module: C.Module,
        conv_fn: C.Function,
        rope_fn: C.Function,
        heads_fn: C.Function,
        topk_fn: C.Function,
        rows_fn: C.Function,
        fp8_scales_fn: C.Function = undefined,
        fp8_encode_fn: C.Function = undefined,
        fp8_pack_scales_fn: C.Function = undefined,
        norms: C.norms.Norms,
        attention: C.block_attention.BlockAttention,
        small: B.Buffer,
        rope_table: hk.rope_table.DeviceTable(B) = .{},
        last_pos: [128]i32 = undefined,
        last_pos_len: usize = 0,
        last_dim: u32 = 0,
        last_theta: f64 = 0,
        lt_on: bool = false,
        lt_lib: if (@hasDecl(C, "cublaslt")) ?C.cublaslt.Library else void = if (@hasDecl(C, "cublaslt")) null else {},
        lt_ws: if (@hasDecl(C, "cublaslt")) ?B.Buffer else void = if (@hasDecl(C, "cublaslt")) null else {},
        lt_keys: if (@hasDecl(C, "cublaslt")) [32][3]u64 else void = if (@hasDecl(C, "cublaslt")) undefined else {},
        lt_plans: if (@hasDecl(C, "cublaslt")) [32]?C.cublaslt.Linear else void = if (@hasDecl(C, "cublaslt")) @splat(null) else {},
        lt_count: usize = 0,
        fp8_on: bool = false,
        q_lane: if (qmmf_supported) ?C.qmmf.Lane else void = if (qmmf_supported) null else {},
        q_packer: if (qmmf_supported) ?C.modelopt.Packer else void = if (qmmf_supported) null else {},
        q_part: ?B.Buffer = null,
        q_tmp_codes: ?B.Buffer = null,
        q_tmp_scales: ?B.Buffer = null,
        q_mats: std.AutoHashMapUnmanaged(usize, QMat) = .empty,
        q_allocs: std.ArrayList(B.Buffer) = .empty,
        q_part_need: usize = 0,
        q_head: bool = false,
        pub fn load(a: std.mem.Allocator, b: *B, images: Images) !*Self {
            try b.enter();
            const lt_enabled = if (comptime @hasDecl(C, "cublaslt"))
                try @import("sys").environment.read(bool, "TF_QWEN4_DFLASH_CUBLAS", false)
            else
                false;
            const fp8_enabled = if (comptime qmmf_supported)
                try @import("sys").environment.read(bool, "TF_QWEN4_DFLASH_FP8", false)
            else
                false;
            const k = try a.create(Self);
            errdefer a.destroy(k);
            var draft = try C.Module.load(b.driver, images.draft);
            errdefer draft.unload();
            var topk_module = try C.Module.load(b.driver, images.topk);
            errdefer topk_module.unload();
            var rows_module = try C.Module.load(b.driver, images.rows);
            errdefer rows_module.unload();
            var norms = try C.norms.Norms.load(b.driver);
            errdefer norms.unload();
            var attention = try C.block_attention.BlockAttention.load(b.driver);
            errdefer attention.unload();
            const small = try b.allocate(small_bytes);
            errdefer b.release(small);
            k.* = .{
                .a = a,
                .b = b,
                .draft = draft,
                .topk_module = topk_module,
                .rows_module = rows_module,
                .conv_fn = try draft.function("tf_q4d2_conv"),
                .rope_fn = try draft.function("tf_q4d2_rope"),
                .heads_fn = try draft.function("tf_q4d2_heads"),
                .topk_fn = try topk_module.function("tf_ink2_df2_topk16"),
                .rows_fn = try rows_module.function("tf_ink2_rowdot_tiles_bf16_staged"),
                .fp8_scales_fn = if (comptime qmmf_supported) try draft.function("tf_q4d2_fp8_scales") else undefined,
                .fp8_encode_fn = if (comptime qmmf_supported) try draft.function("tf_q4d2_fp8_encode") else undefined,
                .fp8_pack_scales_fn = if (comptime qmmf_supported) try draft.function("tf_q4d2_fp8_pack_scales") else undefined,
                .norms = norms,
                .attention = attention,
                .small = small,
            };
            if (comptime qmmf_supported) if (fp8_enabled) {
                var lane = try C.qmmf.Lane.load(b.driver, @intCast((try b.driver.currentCapability()) / 10));
                errdefer lane.unload();
                var packer = try C.modelopt.Packer.load(b.driver);
                errdefer packer.unload();
                k.q_lane = lane;
                k.q_packer = packer;
                k.fp8_on = true;
                std.log.info("Qwen4 CUDA DFlash2: weight-only FP8G draft projection enabled (qmmf)", .{});
            };
            if (comptime @hasDecl(C, "cublaslt")) if (lt_enabled) {
                if (C.cublaslt.Library.open()) |lib| {
                    var opened = lib;
                    if (b.allocate(lt_workspace_bytes)) |ws| {
                        k.lt_lib = opened;
                        k.lt_ws = ws;
                        k.lt_on = true;
                        std.log.info("Qwen4 CUDA DFlash2: cublasLt BF16 projection enabled ({d} MiB workspace)", .{lt_workspace_bytes >> 20});
                    } else |_| opened.close();
                } else |_| {}
            };
            return k;
        }
        pub fn deinit(k: *Self) void {
            k.b.drain() catch {};
            if (comptime qmmf_supported) {
                k.clearQuant();
                k.q_mats.deinit(k.a);
                k.q_allocs.deinit(k.a);
                if (k.q_packer) |*p| p.unload();
                k.q_packer = null;
                if (k.q_lane) |*l| l.unload();
                k.q_lane = null;
            }
            if (comptime @hasDecl(C, "cublaslt")) {
                for (0..k.lt_count) |i| {
                    if (k.lt_plans[i]) |*plan| plan.deinit();
                    k.lt_plans[i] = null;
                }
                k.lt_count = 0;
                if (k.lt_ws) |ws| k.b.release(ws);
                k.lt_ws = null;
                if (k.lt_lib) |*l| l.close();
                k.lt_lib = null;
            }
            k.rope_table.deinit(k.b);
            k.b.release(k.small);
            k.attention.unload();
            k.norms.unload();
            k.rows_module.unload();
            k.topk_module.unload();
            k.draft.unload();
            k.a.destroy(k);
        }
        fn addr(t: T) u64 {
            return t.buffer.ptr + t.offset;
        }
        fn launch(k: *Self, f: C.Function, x: u32, y: u32, threads: u32, args: *C.Args) !void {
            try C.launch.launch(f, .{ .grid = .{ .x = x, .y = y }, .block = .{ .x = threads } }, k.b.stream, args);
        }
        pub fn rms(k: *Self, x: T, w: T, heads: u32, dim: u32, eps: f32, y: T) !void {
            if (x.width != @as(usize, heads) * dim or w.width != dim or w.kind != .f32 or x.rows != y.rows or x.width != y.width) return error.DraftOperatorShape;
            try k.norms.rms(k.b.stream, addr(x), .bf16, addr(w), addr(y), .bf16, x.rows * heads, dim, eps);
        }
        /// Multi-row BF16 projection reading `w` once per 32x16 tile; null falls back to the target projection.
        pub fn project(k: *Self, w: anytype, x: T, scratch: *Scratch) !?T {
            if (w.params.format != .bf16 or x.kind != .bf16 or x.rows <= 1) return null;
            const n: usize = @intCast(w.params.n);
            const cols: usize = @intCast(w.params.k);
            if (n == 0 or cols == 0 or cols % 128 != 0 or x.width != cols) return null;
            if (w.weight.len < try std.math.mul(usize, try std.math.mul(usize, n, cols), 2)) return null;
            if (addr(x) % 16 != 0 or w.weight.ptr % 16 != 0) return null;
            const rows_i = std.math.cast(i32, x.rows) orelse return null;
            const n_i = std.math.cast(i32, n) orelse return null;
            const cols_i = std.math.cast(i32, cols) orelse return null;
            const y = try scratch.take(x.rows, n, .bf16);
            if (comptime @hasDecl(C, "cublaslt")) if (k.lt_on) {
                const ws = k.lt_ws.?;
                const key: [3]u64 = .{ @intCast(x.rows), @intCast(n), @intCast(cols) };
                var found: ?usize = null;
                for (0..k.lt_count) |i| {
                    if (k.lt_keys[i][0] == key[0] and k.lt_keys[i][1] == key[1] and k.lt_keys[i][2] == key[2]) {
                        found = i;
                        break;
                    }
                }
                if (found == null and k.lt_count < k.lt_keys.len) {
                    const idx = k.lt_count;
                    k.lt_keys[idx] = key;
                    k.lt_plans[idx] = C.cublaslt.Linear.init(&k.lt_lib.?, key[0], key[1], key[2], .bf16, ws.len) catch |err| switch (err) {
                        error.Invalid, error.NoAlgorithm => null,
                        else => return err,
                    };
                    k.lt_count += 1;
                    found = idx;
                }
                if (found) |idx| if (k.lt_plans[idx]) |*plan| {
                    if (plan.run(addr(x), w.weight.ptr, addr(y), ws.ptr, ws.len, k.b.stream.handle)) |_| {
                        return y;
                    } else |err| switch (err) {
                        error.Invalid, error.NoAlgorithm => {
                            plan.deinit();
                            k.lt_plans[idx] = null;
                        },
                        else => return err,
                    }
                };
            };
            var args: C.Args = .{};
            args.add(addr(x));
            args.add(w.weight.ptr);
            args.add(addr(y));
            args.add(rows_i);
            args.add(n_i);
            args.add(cols_i);
            args.add(@as(i32, 0));
            try k.launch(k.rows_fn, @intCast((x.rows + 31) / 32), @intCast((n + 15) / 16), 256, &args);
            return y;
        }

        pub fn quantActive(k: *const Self) bool {
            return k.fp8_on;
        }
        /// CUDA kernels are stream-ordered, so quantization needs no explicit frame begin.
        pub fn beginQuant(_: *Self) !void {}
        /// CUDA work cannot be cancelled once queued; drain before any quantization buffer is released.
        pub fn abortQuant(k: *Self) void {
            k.b.drain() catch {};
        }
        fn ownQuant(k: *Self, buf: B.Buffer) !B.Buffer {
            errdefer k.b.release(buf);
            try k.q_allocs.append(k.a, buf);
            return buf;
        }
        fn freeQuantTmp(k: *Self) void {
            if (k.q_tmp_codes) |buf| k.b.release(buf);
            k.q_tmp_codes = null;
            if (k.q_tmp_scales) |buf| k.b.release(buf);
            k.q_tmp_scales = null;
        }
        /// Quantization reuses one raw-code/scale workspace. Grow it only after prior stream work has finished.
        fn ensureQuantTmp(k: *Self, code_bytes: usize, scale_bytes: usize) !void {
            const have_codes = if (k.q_tmp_codes) |buf| buf.len else 0;
            const have_scales = if (k.q_tmp_scales) |buf| buf.len else 0;
            if (have_codes >= code_bytes and have_scales >= scale_bytes) return;
            try k.b.drain();
            if (have_codes < code_bytes) {
                if (k.q_tmp_codes) |buf| k.b.release(buf);
                k.q_tmp_codes = try k.b.allocate(code_bytes);
            }
            if (have_scales < scale_bytes) {
                if (k.q_tmp_scales) |buf| k.b.release(buf);
                k.q_tmp_scales = try k.b.allocate(scale_bytes);
            }
        }
        pub fn finishQuant(k: *Self) !void {
            if (comptime qmmf_supported) {
                if (k.fp8_on and k.q_part_need > 0 and k.q_part == null) {
                    if (k.q_part_need > fp8_workspace_bytes) return error.DraftOperatorShape;
                    k.q_part = try k.b.allocate(fp8_workspace_bytes);
                }
                try k.b.drain();
                freeQuantTmp(k);
            }
        }
        pub fn clearQuant(k: *Self) void {
            k.b.drain() catch {};
            for (k.q_allocs.items) |buf| k.b.release(buf);
            k.q_allocs.clearRetainingCapacity();
            k.q_mats.clearRetainingCapacity();
            if (k.q_part) |buf| k.b.release(buf);
            k.q_part = null;
            freeQuantTmp(k);
            k.q_part_need = 0;
            k.q_head = false;
        }

        /// Quantize one BF16 matrix into qmmf's per-row group-scaled FP8G lane layout on the serving stream.
        pub fn quantizeMatrix(k: *Self, key: usize, src: B.Buffer, n: u32, cols: u32) !bool {
            if (comptime !qmmf_supported) return false;
            if (!k.fp8_on or k.q_lane == null or k.q_packer == null) return false;
            if (n == 0 or cols == 0 or cols % 64 != 0 or n > std.math.maxInt(u32) - 127) return false;
            const rows: usize = n;
            const width: usize = cols;
            const elements = std.math.mul(usize, rows, width) catch return false;
            const weight_bytes = std.math.mul(usize, elements, 2) catch return false;
            if (src.len < weight_bytes) return error.DraftOperatorShape;
            const scale_count = std.math.mul(usize, rows, width / 64) catch return false;
            const padded_rows = fp8Padded(rows);
            const packed_code_bytes = std.math.mul(usize, padded_rows, width) catch return false;
            const packed_scale_count = std.math.mul(usize, padded_rows, width / 64) catch return false;
            const packed_scale_bytes = std.math.mul(usize, packed_scale_count, 4) catch return false;
            if (packed_code_bytes == 0 or packed_scale_bytes == 0) return false;
            if ((scale_count + 255) / 256 > std.math.maxInt(u32) or (elements + 255) / 256 > std.math.maxInt(u32) or (packed_scale_count + 255) / 256 > std.math.maxInt(u32)) return false;
            const lane = k.q_lane.?;
            const shape_view = C.fp8.weight(0, 0, rows, width);
            if (lane.partBytes(128, shape_view) > fp8_workspace_bytes) return false;
            try k.ensureQuantTmp(elements, scale_count * 4);
            const codes = try k.ownQuant(try k.b.allocate(packed_code_bytes));
            const scales = try k.ownQuant(try k.b.allocate(packed_scale_bytes));
            const tmp_codes = k.q_tmp_codes.?;
            const tmp_scales = k.q_tmp_scales.?;

            var scale_args: C.Args = .{};
            scale_args.add(src.ptr);
            scale_args.add(@as(i32, @intCast(rows)));
            scale_args.add(@as(i32, @intCast(width)));
            scale_args.add(tmp_scales.ptr);
            try k.launch(k.fp8_scales_fn, @intCast((scale_count + 255) / 256), 1, 256, &scale_args);

            var encode_args: C.Args = .{};
            encode_args.add(src.ptr);
            encode_args.add(tmp_scales.ptr);
            encode_args.add(tmp_codes.ptr);
            encode_args.add(@as(i32, @intCast(rows)));
            encode_args.add(@as(i32, @intCast(width)));
            try k.launch(k.fp8_encode_fn, @intCast((elements + 255) / 256), 1, 256, &encode_args);

            try k.q_packer.?.fp8Lane(k.b.stream, tmp_codes.ptr, codes.ptr, rows, width);

            var pack_args: C.Args = .{};
            pack_args.add(tmp_scales.ptr);
            pack_args.add(scales.ptr);
            pack_args.add(@as(i32, @intCast(rows)));
            pack_args.add(@as(i32, @intCast(width)));
            pack_args.add(@as(i64, @intCast(packed_scale_count)));
            try k.launch(k.fp8_pack_scales_fn, @intCast((packed_scale_count + 255) / 256), 1, 256, &pack_args);

            const weight = C.fp8.weight(codes.ptr, scales.ptr, rows, width);
            try k.q_mats.put(k.a, key, .{ .codes = codes, .scales = scales, .weight = weight, .n = n, .k = cols });
            k.q_part_need = @max(k.q_part_need, lane.partBytes(128, weight));
            return true;
        }

        /// Quantize the target head for a plain FP8 projection. Unlike Metal's fused path, selection still uses
        /// the existing top-k kernel after `projectHead`; `headTopk` below deliberately stays false.
        pub fn quantizeHead(k: *Self, src: B.Buffer, n: u32, cols: u32, max_rows: u32, max_topk: u32) !bool {
            if (comptime !qmmf_supported) return false;
            if (max_rows == 0 or max_rows > 128 or max_topk == 0 or max_topk > 16) return false;
            const ok = try k.quantizeMatrix(quant_head_key, src, n, cols);
            if (ok) k.q_head = true;
            return ok;
        }

        fn projectQMat(k: *Self, mat: QMat, x: T, scratch: *Scratch) !T {
            if (comptime !qmmf_supported) return error.DraftOperatorShape;
            if (x.kind != .bf16 or x.rows == 0 or x.rows > 128 or x.width != mat.k) return error.DraftOperatorShape;
            if (addr(x) % 16 != 0 or mat.codes.ptr % 16 != 0) return error.DraftOperatorShape;
            const y = try scratch.take(x.rows, mat.n, .bf16);
            const lane = k.q_lane orelse return error.DraftOperatorShape;
            const need = lane.partBytes(x.rows, mat.weight);
            if (need > fp8_workspace_bytes) return error.DraftOperatorShape;
            const part = if (need == 0) 0 else (k.q_part orelse return error.DraftOperatorShape).ptr;
            try lane.matmul(k.b.stream, addr(x), x.width, x.rows, mat.weight, addr(y), part);
            return y;
        }
        pub fn projectQuant(k: *Self, key: usize, x: T, scratch: *Scratch) !?T {
            if (comptime !qmmf_supported) return null;
            const mat = k.q_mats.get(key) orelse return null;
            return try k.projectQMat(mat, x, scratch);
        }
        pub fn projectHead(k: *Self, x: T, scratch: *Scratch) !?T {
            if (comptime !qmmf_supported) return null;
            if (!k.q_head) return null;
            const mat = k.q_mats.get(quant_head_key) orelse return null;
            return try k.projectQMat(mat, x, scratch);
        }
        /// The first CUDA FP8 prototype intentionally does not fuse head selection into projection.
        pub fn headTopk(_: *Self, _: T, _: u32) !bool {
            return false;
        }
        pub fn readHeadTopk(_: *Self, _: usize, _: u32, _: []u32, _: []f32) !void {
            return error.DraftOperatorShape;
        }

        pub fn rope(k: *Self, x: T, positions: []const u64, heads: u32, dim: u32, theta: f64, y: T) !void {
            if (heads == 0 or dim == 0 or x.rows == 0 or x.width != @as(usize, heads) * dim or positions.len != x.rows or x.rows > 128 or dim % 2 != 0 or dim > 512 or x.kind != .bf16 or y.kind != .bf16 or y.rows != x.rows or y.width != x.width) return error.DraftOperatorShape;
            var pos: [128]i32 = undefined;
            for (pos[0..positions.len], positions) |*p, q| p.* = std.math.cast(i32, q) orelse return error.DraftOperatorShape;
            const same_pos = positions.len == k.last_pos_len and std.mem.eql(i32, pos[0..positions.len], k.last_pos[0..k.last_pos_len]);
            const table = if (same_pos and k.last_dim == dim and k.last_theta == theta and k.rope_table.buffer != null)
                k.rope_table.buffer.?
            else blk: {
                k.last_pos_len = 0;
                if (!same_pos) try k.b.write(k.small, at_pos, std.mem.sliceAsBytes(pos[0..positions.len]));
                const words = try hk.rope_table.build(k.a, positions, dim, theta);
                defer k.a.free(words);
                const buf = try k.rope_table.write(k.b, words);
                @memcpy(k.last_pos[0..positions.len], pos[0..positions.len]);
                k.last_pos_len = positions.len;
                k.last_dim = dim;
                k.last_theta = theta;
                break :blk buf;
            };
            var args: C.Args = .{};
            for ([_]u64{ addr(x), k.small.ptr + at_pos, table.ptr }) |p| args.add(p);
            args.add(Rope{ .rows = @intCast(x.rows), .heads = heads, .dim = dim });
            args.add(addr(y));
            try k.launch(k.rope_fn, @intCast(x.rows), heads, 64, &args);
        }
        pub fn conv(k: *Self, x: T, dynamic: T, base: T, residual: ?T, branch: u32, group: u32, block: u32, y: T) !void {
            const width = x.width;
            if (group == 0 or width % group != 0 or block == 0 or branch > 1 or base.width != 4 * width or dynamic.width != 4 * (width / group) or dynamic.rows != x.rows or y.rows != x.rows) return error.DraftOperatorShape;
            var args: C.Args = .{};
            for ([_]u64{ addr(x), addr(dynamic), addr(base), if (residual) |r| addr(r) else 0 }) |p| args.add(p);
            args.add(Conv{ .rows = @intCast(x.rows), .width = @intCast(width), .group = group, .block = block, .branch = branch, .residual = @intFromBool(residual != null) });
            args.add(addr(y));
            try k.launch(k.conv_fn, @intCast((width + 255) / 256), @intCast(x.rows), 256, &args);
        }
        fn gather(k: *Self, src: u64, n: usize, heads: u32, dim: u32, cap: usize, begin: u64, dst: u64) !void {
            var args: C.Args = .{};
            args.add(src);
            args.add(Heads{ .n = @intCast(n), .heads = heads, .dim = dim, .cap = @intCast(cap), .begin = begin });
            args.add(dst);
            try k.launch(k.heads_fn, @intCast(n), heads, 128, &args);
        }
        /// block_attention reads head-major rows: the query, the block's keys and values, the ring's kept rows.
        pub fn attend(k: *Self, s: Attend_, scratch: *Scratch, y: T) !void {
            const rows = s.q.rows;
            if (s.dim != 128 or rows == 0 or rows > 16 or s.k.rows != rows or s.v.rows != rows or s.end - s.begin >= s.cap or y.width != @as(usize, s.heads) * s.dim) return error.DraftOperatorShape;
            const kept: usize = @intCast(s.end - s.begin);
            const qh = try scratch.take(rows * s.heads, s.dim, .bf16);
            const kh = try scratch.take(rows * s.kv_heads, s.dim, .bf16);
            const vh = try scratch.take(rows * s.kv_heads, s.dim, .bf16);
            try k.gather(addr(s.q), rows, s.heads, s.dim, rows, 0, addr(qh));
            try k.gather(addr(s.k), rows, s.kv_heads, s.dim, rows, 0, addr(kh));
            try k.gather(addr(s.v), rows, s.kv_heads, s.dim, rows, 0, addr(vh));
            const ck = try scratch.take(@max(kept, 1) * s.kv_heads, s.dim, .bf16);
            const cv = try scratch.take(@max(kept, 1) * s.kv_heads, s.dim, .bf16);
            if (kept > 0) {
                try k.gather(s.keys.ptr, kept, s.kv_heads, s.dim, s.cap, s.begin, addr(ck));
                try k.gather(s.values.ptr, kept, s.kv_heads, s.dim, s.cap, s.begin, addr(cv));
            }
            const table = [2]u64{ addr(ck), addr(cv) };
            const lens = [1]i32{@intCast(kept)};
            var meta: [20]u8 = undefined;
            @memcpy(meta[0..16], std.mem.sliceAsBytes(&table));
            @memcpy(meta[16..20], std.mem.sliceAsBytes(&lens));
            try k.b.write(k.small, at_table, &meta);
            try k.attention.run(k.b.stream, addr(qh), addr(kh), addr(vh), k.small.ptr + at_table, k.small.ptr + at_lens, addr(y), .{ .h = s.heads, .hk = s.kv_heads, .rows = rows, .block = rows, .window = s.window, .scale = s.scale, .causal = s.causal });
        }
        /// Inkling's top-16 (sorted, ties to the lower id), read back; a row it marks non-finite refuses.
        pub fn topk(k: *Self, logits: T, kk: u32, ids: []u32, values: []f32) !void {
            return k.topkBatch(&.{logits}, kk, &.{ids}, &.{values});
        }
        /// Batched top-16 across multiple streams: enqueue every launch per 256-pair chunk, then one read.
        pub fn topkBatch(k: *Self, logits_list: []const T, kk: u32, ids_list: []const []u32, vals_list: []const []f32) !void {
            if (logits_list.len == 0 or logits_list.len != ids_list.len or logits_list.len != vals_list.len) return error.DraftOperatorShape;
            if (kk == 0 or kk > 16) return error.DraftOperatorShape;
            for (logits_list, ids_list, vals_list) |logits, ids, values| {
                const rows = logits.rows;
                if (rows == 0 or logits.width == 0 or logits.width > std.math.maxInt(u32) or logits.kind != .bf16) return error.DraftOperatorShape;
                const pairs = std.math.mul(usize, rows, kk) catch return error.DraftOperatorShape;
                if (pairs > max_topk_pairs or ids.len != pairs or values.len != pairs) return error.DraftOperatorShape;
            }
            var staging: [max_topk_pairs * 2]u32 = undefined;
            var start: usize = 0;
            while (start < logits_list.len) {
                var end: usize = start;
                var total: usize = 0;
                while (end < logits_list.len) {
                    const pairs = logits_list[end].rows * kk;
                    if (total > 0 and total + pairs > max_topk_pairs) break;
                    total += pairs;
                    end += 1;
                }
                const vals_off: usize = at_vals;
                const ids_off: usize = at_vals + total * 4;
                var off: usize = 0;
                for (logits_list[start..end]) |logits| {
                    var args: C.Args = .{};
                    args.add(addr(logits));
                    args.add(Topk{ .rows = @intCast(logits.rows), .vocab = @intCast(logits.width), .k = kk, .stride = @intCast(logits.width) });
                    args.add(k.small.ptr + vals_off + off * 4);
                    args.add(k.small.ptr + ids_off + off * 4);
                    try k.launch(k.topk_fn, @intCast(logits.rows), 1, 256, &args);
                    off += logits.rows * kk;
                }
                try k.b.read(k.small, vals_off, std.mem.sliceAsBytes(staging[0 .. total * 2]));
                const all_vals = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(staging[0..total]));
                const all_ids = staging[total .. total * 2];
                off = 0;
                for (logits_list[start..end], ids_list[start..end], vals_list[start..end]) |logits, ids, values| {
                    const pairs = logits.rows * kk;
                    @memcpy(values, all_vals[off..][0..pairs]);
                    @memcpy(ids, all_ids[off..][0..pairs]);
                    for (ids, values) |id, v| if (id >= logits.width or !std.math.isFinite(v)) return error.DraftLatticeFinite;
                    off += pairs;
                }
                start = end;
            }
        }
    };
}

test "DFlash2 CUDA argument words match qwen4_dflash2.cu's and inkling2's by-value structs" {
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(Conv));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(Rope));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(Heads));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(Heads, "begin") / 2);
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(Topk));
    try std.testing.expect(at_ids + 256 * 4 <= small_bytes and at_vals + 256 * 4 <= at_ids);
}
