//! qwen4_dflash2.cu compiled for the CPU against the host kernels: conv, gather and RoPE bit for bit.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const core = @import("core");
const hk = @import("dflash2_host_kernels.zig");
const K = hk.Kernels(n.B);
const T = @import("arena.zig").Arena(n.B).Tensor;
extern fn tf_q4d2_cpu_conv(x: [*]const u16, dyn: [*]const u16, base: [*]const u16, res: ?[*]const u16, rows: u32, width: u32, group: u32, block: u32, branch: u32, y: [*]u16) void;
extern fn tf_q4d2_cpu_rope(x: [*]const u16, pos: [*]const i32, inv: [*]const f32, rows: u32, heads: u32, dim: u32, y: [*]u16) void;
extern fn tf_q4d2_cpu_heads(src: [*]const u16, rows: u32, heads: u32, dim: u32, cap: u32, begin: u64, dst: [*]u16) void;
extern fn tf_q4d2_cpu_fp8_quantize(w: [*]const u16, codes: [*]u8, scales: [*]f32, rows: u32, width: u32) void;
extern fn tf_q4d2_cpu_fp8_pack_scales(scales: [*]const f32, out: [*]f32, rows: u32, width: u32, total: i64) void;

fn random(words: []u16, seed: u64, scale: f32) void {
    var rng: std.Random.DefaultPrng = .init(seed);
    for (words) |*w| w.* = hk.bf((rng.random().float(f32) - 0.5) * scale);
}
fn tensor(b: *n.B, words: []const u16, rows: usize, width: usize) !T {
    return .{ .buffer = try b.upload(std.mem.sliceAsBytes(words)), .offset = 0, .rows = rows, .width = width, .kind = .bf16 };
}

test "Qwen4 DFlash2 CUDA conv on CPU equals the host conv bit for bit: both branches, residual, block edges, NaN" {
    var b: n.B = .{};
    var k: K = .{ .a = a, .b = &b };
    const rows = 8;
    const width = 2048;
    var x: [rows * width]u16 = undefined;
    random(&x, 21, 6);
    x[3 * width + 17] = 0x7fc1; // a NaN carries through both kernels alike
    var dyn: [rows * 512]u16 = undefined;
    random(&dyn, 22, 2);
    var base: [4 * width]u16 = undefined;
    random(&base, 23, 2);
    var res: [rows * width]u16 = undefined;
    random(&res, 24, 8);
    const xt = try tensor(&b, &x, rows, width);
    defer b.release(xt.buffer);
    const dt = try tensor(&b, &dyn, rows, 512);
    defer b.release(dt.buffer);
    const bt = try tensor(&b, &base, 1, 4 * width);
    defer b.release(bt.buffer);
    const rt = try tensor(&b, &res, rows, width);
    defer b.release(rt.buffer);
    var want: [rows * width]u16 = undefined;
    var got: [rows * width]u16 = undefined;
    const yt = try tensor(&b, &want, rows, width);
    defer b.release(yt.buffer);
    for ([_]u32{ 8, 4 }) |block| for ([_]u32{ 0, 1 }) |branch| for ([_]bool{ false, true }) |with| {
        try k.conv(xt, dt, bt, if (with) rt else null, branch, 16, block, yt);
        try b.read(yt.buffer, 0, std.mem.sliceAsBytes(&want));
        @memset(&got, 0xffff);
        tf_q4d2_cpu_conv(&x, &dyn, &base, if (with) &res else null, rows, width, 16, block, branch, &got);
        try t.expectEqualSlices(u16, &want, &got);
    };
}

test "Qwen4 DFlash2 CUDA gather on CPU: a wrapped ring's rows land head-major for block_attention" {
    const cap = 2175;
    const kw = 2 * 128;
    const ring = try a.alloc(u16, cap * kw);
    defer a.free(ring);
    for (ring, 0..) |*w, i| w.* = @truncate(i *% 2654435761);
    const rows = 2047;
    const out = try a.alloc(u16, rows * kw);
    defer a.free(out);
    const begin: u64 = 5 * cap - 900; // wraps after 900 rows
    tf_q4d2_cpu_heads(ring.ptr, rows, 2, 128, cap, begin, out.ptr);
    for (0..2) |h| for (0..rows) |i| for (0..128) |d| {
        try t.expectEqual(ring[((begin + i) % cap) * kw + h * 128 + d], out[(h * rows + i) * 128 + d]);
    };
}

test "Qwen4 DFlash2 CUDA FP8 quantization on CPU: per-row group scales, RNE e4m3 codes, packed scale tiles" {
    const rows = 130;
    const cols = 192;
    const kg = cols / 64;
    const words = try a.alloc(u16, rows * cols);
    defer a.free(words);
    random(words, 91, 3);
    // The first group's maximum is exactly 448 in BF16, making its scale one and its codes direct encoder checks.
    const edge = [_]f32{ 0, -0.0, 1.0 / 512.0, 3.0 / 1024.0, 1.0 / 256.0, 1.0 / 64.0, 0.1, -1.25, 3.5, -17.0, 64.0, -223.0, 447.0, -448.0, 448.0, -500.0 };
    for (edge, 0..) |v, i| words[i] = hk.bf(v);
    words[64] = hk.bf(-448.0); // row 0/group 1: signed scale path
    const codes = try a.alloc(u8, rows * cols);
    defer a.free(codes);
    const scales = try a.alloc(f32, rows * kg);
    defer a.free(scales);
    @memset(codes, 0xaa);
    @memset(scales, -99);
    tf_q4d2_cpu_fp8_quantize(words.ptr, codes.ptr, scales.ptr, rows, cols);
    var bad: usize = 0;
    for (0..rows) |r| for (0..kg) |g| {
        var maxabs: f32 = 0;
        for (0..64) |c| {
            const bits: u32 = @as(u32, words[r * cols + g * 64 + c]) << 16;
            maxabs = @max(maxabs, @abs(@as(f32, @bitCast(bits))));
        }
        const want_scale = if (maxabs > 0) maxabs / 448.0 else 1.0;
        try t.expectEqual(want_scale, scales[r * kg + g]);
        for (0..64) |c| {
            const at = r * cols + g * 64 + c;
            const bits: u32 = @as(u32, words[at]) << 16;
            const x: f32 = @bitCast(bits);
            const scaled: f32 = x / scales[r * kg + g];
            const want = core.quant.fp8.toE4m3(scaled);
            const got = core.quant.fp8.e4m3(codes[at]);
            if (want != got) {
                if (bad < 20) std.debug.print("fp8 mismatch r={} g={} c={} x={x} scale={x} scaled={x} code={x:0>2} want={} got={}\n", .{ r, g, c, x, scales[r * kg + g], scaled, codes[at], want, got });
                bad += 1;
            }
        }
    };
    try t.expectEqual(@as(usize, 0), bad);

    const padded = (rows + 127) / 128 * 128;
    const total = padded * kg;
    const packed_scales = try a.alloc(f32, total);
    defer a.free(packed_scales);
    @memset(packed_scales, -77);
    tf_q4d2_cpu_fp8_pack_scales(scales.ptr, packed_scales.ptr, rows, cols, @intCast(total));
    for (0..total) |i| {
        const c = i % 64;
        const g = (i / 64) % kg;
        const row = (i / (64 * kg)) * 64 + c;
        const want = if (row < rows) scales[row * kg + g] else 1.0;
        try t.expectEqual(want, packed_scales[i]);
    }
}

test "Qwen4 DFlash2 CUDA RoPE on CPU equals the host RoPE bits with uploaded trig words" {
    var b: n.B = .{};
    var k: K = .{ .a = a, .b = &b };
    const rows = 8;
    const heads = 16;
    var x: [rows * heads * 128]u16 = undefined;
    random(&x, 25, 4);
    const positions = [_]u64{ 0, 1, 7, 100, 2047, 4000, 70000, 1 << 20 };
    var pos: [rows]i32 = undefined;
    for (&pos, positions) |*p, q| p.* = @intCast(q);
    const table = try hk.rope_table.build(a, &positions, 128, 1e7);
    defer a.free(table);
    var want: [x.len]u16 = undefined;
    var got: [x.len]u16 = undefined;
    const xt = try tensor(&b, &x, rows, heads * 128);
    defer b.release(xt.buffer);
    const yt = try tensor(&b, &want, rows, heads * 128);
    defer b.release(yt.buffer);
    try k.rope(xt, &positions, heads, 128, 1e7, yt);
    try b.read(yt.buffer, 0, std.mem.sliceAsBytes(&want));
    tf_q4d2_cpu_rope(&x, &pos, table.ptr, rows, heads, 128, &got);
    try t.expectEqualSlices(u16, &want, &got);
    try t.expectEqualSlices(u16, x[0 .. heads * 128], got[0 .. heads * 128]); // position 0 turns nothing
}
