// Qwen4's DFlash2 draft (ours): two-lag conv, RoPE, head-major gather; dflash2_host_kernels.zig is the reference.
#include <stdint.h>
#define Q4D2 __device__ __forceinline__

Q4D2 float q4d2_f(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }
// round to nearest even; a NaN stays a quiet NaN
Q4D2 uint16_t q4d2_b(float x) {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct Q4d2Conv { uint32_t rows, width, group, block, branch, residual; };
struct Q4d2Rope { uint32_t rows, heads, dim; };
struct Q4d2Heads { uint32_t n, heads, dim, cap; uint64_t begin; };

// y = conv(x) (+ residual): lag 0, then lag 1 (none on a block's first row); base then dynamic tap, each sum rounded.
extern "C" __global__ void tf_q4d2_conv(const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn,
                                        const uint16_t* __restrict__ base, const uint16_t* __restrict__ res, Q4d2Conv a,
                                        uint16_t* __restrict__ y) {
  const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (ch >= a.width || r >= a.rows) return;
  const uint32_t groups = a.width / a.group, g = ch / a.group;
  float total = 0.f;
  for (uint32_t lag = 0; lag < 2; ++lag) {
    const float xv = (lag == 1 && r % a.block == 0) ? 0.f : q4d2_f(x[(size_t)(r - lag) * a.width + ch]);
    const float b = q4d2_f(base[(size_t)(a.branch * 2 + lag) * a.width + ch]);
    const float d = q4d2_f(dyn[(size_t)r * 4 * groups + (a.branch * 2 + lag) * groups + g]);
    total = q4d2_f(q4d2_b(total + q4d2_f(q4d2_b(b * xv))));
    total = q4d2_f(q4d2_b(total + q4d2_f(q4d2_b(d * xv))));
  }
  y[(size_t)r * a.width + ch] = q4d2_b(a.residual ? q4d2_f(res[(size_t)r * a.width + ch]) + total : total);
}

// Each head reads the host's per-call table: inverse[dim/2], then interleaved cosine/sine per row and pair.
extern "C" __global__ void tf_q4d2_rope(const uint16_t* __restrict__ x, const int32_t* __restrict__ pos,
                                        const float* __restrict__ table, Q4d2Rope a, uint16_t* __restrict__ y) {
  const uint32_t r = blockIdx.x, h = blockIdx.y, half = a.dim / 2;
  if (r >= a.rows || h >= a.heads) return;
  const size_t at = ((size_t)r * a.heads + h) * a.dim;
  for (uint32_t i = threadIdx.x; i < half; i += blockDim.x) {
    const size_t trig = half + 2 * ((size_t)r * half + i);
    const float c = table[trig], s = table[trig + 1];
    const float lo = q4d2_f(x[at + i]), hi = q4d2_f(x[at + half + i]);
    y[at + i] = q4d2_b(lo * c - hi * s);
    y[at + half + i] = q4d2_b(hi * c + lo * s);
  }
}

// Rows begin .. begin + n of a row-major ring of `cap` rows ([cap, heads * dim]) into [heads, n, dim].
extern "C" __global__ void tf_q4d2_heads(const uint16_t* __restrict__ src, Q4d2Heads a, uint16_t* __restrict__ dst) {
  const uint32_t i = blockIdx.x, h = blockIdx.y;
  if (i >= a.n || h >= a.heads) return;
  const uint64_t row = (a.begin + i) % a.cap;
  for (uint32_t d = threadIdx.x; d < a.dim; d += blockDim.x)
    dst[((size_t)h * a.n + i) * a.dim + d] = src[((size_t)row * a.heads + h) * a.dim + d];
}

// FP8 e4m3 quantization for the DFlash2 draft's weight-only FP8G prototype. One thread owns one
// per-row 64-input scale tile or one code, so the kernels need no block cooperation and also run in the CPU harness.

// Round a float to finite e4m3 with round-to-nearest-even mantissa rounding and saturation at +/-448.
Q4D2 uint8_t q4d2_e4m3(float x) {
  const uint32_t u = __float_as_uint(x);
  const uint32_t sign = (u >> 31) << 7;
  const uint32_t bits = u & 0x7fffffffu;
  if (bits >= 0x7f800000u) return static_cast<uint8_t>(sign | 0x7f);  // NaN and infinities stay invalid
  const float ax = __uint_as_float(bits);
  if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7e);
  if (ax < 0.015625f) {  // below the minimum normal, quantum 2^-9
    const int q = static_cast<int>(rintf(ax * 512.0f));
    if (q >= 8) return static_cast<uint8_t>(sign | 0x08);
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(q));
  }
  int exponent = static_cast<int>(bits >> 23) - 127;
  const uint32_t mantissa = bits & 0x7fffffu;
  uint32_t kept = mantissa >> 20;
  const uint32_t round_bit = (mantissa >> 19) & 1u;
  const uint32_t sticky = mantissa & 0x7ffffu;
  if (round_bit != 0u && (sticky != 0u || (kept & 1u) != 0u)) kept += 1u;
  if (kept == 8u) {
    kept = 0;
    exponent += 1;
  }
  // Inputs below 448 have exponent at most 8, whose finite encodings reach 448; the exponent-8
  // values are valid, not saturation. Inputs at or above 448 returned before this point.
  return static_cast<uint8_t>(sign | static_cast<uint32_t>((exponent + 7) << 3) | kept);
}

// Per-row 64-input scales for BF16 rows [n,k]: scales[n,k/64], the multiplicative dequant scale.
extern "C" __global__ void tf_q4d2_fp8_scales(const uint16_t* __restrict__ w, int n, int k, float* __restrict__ scales) {
  const int groups = k / 64;
  const int tiles = n * groups;
  const int tile = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (tile >= tiles) return;
  const int row = tile / groups;
  const int c0 = (tile - row * groups) * 64;
  const uint16_t* at = w + static_cast<size_t>(row) * k + c0;
  float maxabs = 0.0f;
  bool bad = false;
  for (int c = 0; c < 64; ++c) {
    const float x = q4d2_f(at[c]);
    const float ax = fabsf(x);
    if (!(ax <= 3.4028234663852886e38f)) bad = true;
    if (ax > maxabs) maxabs = ax;
  }
  scales[tile] = bad ? -1.0f : (maxabs > 0.0f ? maxabs / 448.0f : 1.0f);
}

// Raw e4m3 codes [n,k] from BF16 rows and the scales above.
extern "C" __global__ void tf_q4d2_fp8_encode(const uint16_t* __restrict__ w, const float* __restrict__ scales,
                                              uint8_t* __restrict__ codes, int n, int k) {
  const long long total = static_cast<long long>(n) * k;
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int row = static_cast<int>(i / k);
  const int col = static_cast<int>(i - static_cast<long long>(row) * k);
  const float scale = scales[row * (k / 64) + col / 64];
  codes[i] = q4d2_e4m3(q4d2_f(w[i]) / scale);
}

// fp32 scales into qmmf's [npad/64][k/64][64] tile order, rows past n one.
extern "C" __global__ void tf_q4d2_fp8_pack_scales(const float* __restrict__ scales, float* __restrict__ out,
                                                   int n, int k, long long total) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int c = static_cast<int>(i % 64);
  const int kg = k / 64;
  const int g = static_cast<int>((i / 64) % kg);
  const long long t = i / (64 * static_cast<long long>(kg));
  const long long row = t * 64 + c;
  out[i] = row < n ? scales[row * kg + g] : 1.0f;
}
