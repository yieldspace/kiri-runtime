#include <metal_stdlib>
using namespace metal;

// ============================================================================
// KIRI v2 Native Apple Silicon Metal Fused Zero-Materialization Kernels
// ============================================================================
// Key Apple M4 optimizations:
//   - Small-M (M == 1, FP16/FP16-scale pow2 fast path):
//       * W4/W8: 4 output rows per simdgroup (4x x reuse, 4x MLP), vectorized
//         uint2 / char4 + half4 loads, zero integer division (bit shifts).
//       * E8 (k=3,4): global procedural int8 LUT (32 KB / 512 KB, 0 B on disk),
//         specialized unpackers (no dynamic k branch), 2 rows per simdgroup.
//       * E8 (k=5,6): pure register-scalar branchless Conway-Sloane (ZERO
//         thread-local array spills!), sparse SNF B_tilde / B_E8.
//   - Small-M general (all dtypes, asym, odd K/N/group_size, 2 <= M <= 8):
//       * 4 simdgroups/TG cooperative GEMV along K with simd_sum().
//   - Large-M (M > 8):
//       * Hardware simdgroup_matrix (8x8) tiled GEMM (BM=16, BN=64, BK=32),
//         mixed half->float MMA for FP16 (5 KB TG mem), float->float MMA for
//         FP32/BF16 (10 KB TG mem), zero-copy output staging in TG memory.
//
// dtype_code convention:
//   0 = float16 (half)
//   1 = float32 (float)
//   2 = bfloat16 (bfloat, Metal 3.1+ / Apple9+)
//   3 = int8    (char)
// ============================================================================

inline float load_scalar_typed(device const uchar* ptr, uint idx, uint dtype_code) {
    if (dtype_code == 0u) return float(((device const half*)ptr)[idx]);
    if (dtype_code == 1u) return ((device const float*)ptr)[idx];
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    if (dtype_code == 2u) return float(((device const bfloat*)ptr)[idx]);
#endif
    return float(((device const char*)ptr)[idx]);
}

inline float load_scale_clamped(device const uchar* ptr, uint idx, uint dtype_code) {
    float s = load_scalar_typed(ptr, idx, dtype_code);
    // Match kiri.quant._min_scale: FP16 subnormal min = 2^-24, FP32 min = 1e-12
    float min_s = (dtype_code == 0u) ? 5.960464477539063e-8f : 1e-12f;
    return max(s, min_s);
}

inline float load_bias_opt(device const uchar* ptr, uint idx, uint dtype_code, uint has_bias) {
    return has_bias ? load_scalar_typed(ptr, idx, dtype_code) : 0.0f;
}

// ============================================================================
// Pure Register-Scalar Branchless E8 Conway-Sloane Decode (Zero Local Memory!)
// ============================================================================

// a_tie = 2^-19 * [1, 3, 9, 27, 81, 243, 729, 2187]
constant float E8_A0 = 1.0f    * (1.0f / 524288.0f);
constant float E8_A1 = 3.0f    * (1.0f / 524288.0f);
constant float E8_A2 = 9.0f    * (1.0f / 524288.0f);
constant float E8_A3 = 27.0f   * (1.0f / 524288.0f);
constant float E8_A4 = 81.0f   * (1.0f / 524288.0f);
constant float E8_A5 = 243.0f  * (1.0f / 524288.0f);
constant float E8_A6 = 729.0f  * (1.0f / 524288.0f);
constant float E8_A7 = 2187.0f * (1.0f / 524288.0f);

// Exact integer SNF basis B_tilde for k=5 (20-bit, radices [4,4,4,4,8,8,8,8])
constant float E8_B_TILDE_K5[8][8] = {
    { 0.0f,  2.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f},
    {-1.0f,  1.0f,  1.0f, -1.0f,  0.0f,  0.0f,  0.0f,  0.0f},
    { 0.0f, -2.0f,  1.0f,  1.0f, -1.0f,  1.0f,  0.0f,  0.0f},
    { 0.0f, -1.0f,  1.0f, -2.0f,  2.0f, -1.0f,  1.0f,  0.0f},
    { 0.0f,  0.0f,  0.0f,  4.0f, -5.0f,  3.0f, -2.0f,  0.0f},
    { 0.0f,  0.0f,  0.0f, -3.0f,  3.0f, -1.0f,  1.0f,  0.0f},
    { 0.5f,  0.5f,  0.5f, -1.5f,  2.5f,  0.5f,  0.5f,  0.5f},
    { 0.0f,  0.0f,  0.0f, -1.0f,  1.0f,  0.0f,  0.0f,  0.0f},
};

inline void e8_cvp_d8_reg(
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7,
    thread float& o0, thread float& o1, thread float& o2, thread float& o3,
    thread float& o4, thread float& o5, thread float& o6, thread float& o7)
{
    float r0 = rint(x0), r1 = rint(x1), r2 = rint(x2), r3 = rint(x3);
    float r4 = rint(x4), r5 = rint(x5), r6 = rint(x6), r7 = rint(x7);
    float d0 = x0 - r0, d1 = x1 - r1, d2 = x2 - r2, d3 = x3 - r3;
    float d4 = x4 - r4, d5 = x5 - r5, d6 = x6 - r6, d7 = x7 - r7;

    float mx = fabs(d0); uint bi = 0u; float bs = (d0 >= 0.0f) ? 1.0f : -1.0f;
    float a;
    a = fabs(d1); if (a > mx) { mx = a; bi = 1u; bs = (d1 >= 0.0f) ? 1.0f : -1.0f; }
    a = fabs(d2); if (a > mx) { mx = a; bi = 2u; bs = (d2 >= 0.0f) ? 1.0f : -1.0f; }
    a = fabs(d3); if (a > mx) { mx = a; bi = 3u; bs = (d3 >= 0.0f) ? 1.0f : -1.0f; }
    a = fabs(d4); if (a > mx) { mx = a; bi = 4u; bs = (d4 >= 0.0f) ? 1.0f : -1.0f; }
    a = fabs(d5); if (a > mx) { mx = a; bi = 5u; bs = (d5 >= 0.0f) ? 1.0f : -1.0f; }
    a = fabs(d6); if (a > mx) { mx = a; bi = 6u; bs = (d6 >= 0.0f) ? 1.0f : -1.0f; }
    a = fabs(d7); if (a > mx) { mx = a; bi = 7u; bs = (d7 >= 0.0f) ? 1.0f : -1.0f; }

    float del = ((int((r0 + r1 + r2 + r3) + (r4 + r5 + r6 + r7)) & 1) != 0) ? bs : 0.0f;
    o0 = r0 + ((bi == 0u) ? del : 0.0f);
    o1 = r1 + ((bi == 1u) ? del : 0.0f);
    o2 = r2 + ((bi == 2u) ? del : 0.0f);
    o3 = r3 + ((bi == 3u) ? del : 0.0f);
    o4 = r4 + ((bi == 4u) ? del : 0.0f);
    o5 = r5 + ((bi == 5u) ? del : 0.0f);
    o6 = r6 + ((bi == 6u) ? del : 0.0f);
    o7 = r7 + ((bi == 7u) ? del : 0.0f);
}

inline void e8_cvp_e8_reg(
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7,
    thread float& o0, thread float& o1, thread float& o2, thread float& o3,
    thread float& o4, thread float& o5, thread float& o6, thread float& o7)
{
    float a0, a1, a2, a3, a4, a5, a6, a7;
    float b0, b1, b2, b3, b4, b5, b6, b7;
    e8_cvp_d8_reg(x0, x1, x2, x3, x4, x5, x6, x7, a0, a1, a2, a3, a4, a5, a6, a7);
    e8_cvp_d8_reg(x0 - 0.5f, x1 - 0.5f, x2 - 0.5f, x3 - 0.5f,
                  x4 - 0.5f, x5 - 0.5f, x6 - 0.5f, x7 - 0.5f,
                  b0, b1, b2, b3, b4, b5, b6, b7);
    b0 += 0.5f; b1 += 0.5f; b2 += 0.5f; b3 += 0.5f;
    b4 += 0.5f; b5 += 0.5f; b6 += 0.5f; b7 += 0.5f;
    float e0 = fma(x0-a0, x0-a0, fma(x1-a1, x1-a1, fma(x2-a2, x2-a2, fma(x3-a3, x3-a3,
               fma(x4-a4, x4-a4, fma(x5-a5, x5-a5, fma(x6-a6, x6-a6, (x7-a7)*(x7-a7))))))));
    float e1 = fma(x0-b0, x0-b0, fma(x1-b1, x1-b1, fma(x2-b2, x2-b2, fma(x3-b3, x3-b3,
               fma(x4-b4, x4-b4, fma(x5-b5, x5-b5, fma(x6-b6, x6-b6, (x7-b7)*(x7-b7))))))));
    bool p = (e0 <= e1);
    o0 = p ? a0 : b0; o1 = p ? a1 : b1; o2 = p ? a2 : b2; o3 = p ? a3 : b3;
    o4 = p ? a4 : b4; o5 = p ? a5 : b5; o6 = p ? a6 : b6; o7 = p ? a7 : b7;
}

inline void decode_e8_k5_reg(uint code, thread float4& lo, thread float4& hi) {
    float d0 = float(code & 3u);
    float d1 = float((code >> 2u) & 3u);
    float d2 = float((code >> 4u) & 3u);
    float d3 = float((code >> 6u) & 3u);
    float d4 = float((code >> 8u) & 7u);
    float d5 = float((code >> 11u) & 7u);
    float d6 = float((code >> 14u) & 7u);
    float d7 = float((code >> 17u) & 7u);

    // Sparse unrolled x = digits @ E8_B_TILDE_K5 + 0.25f (exact in FP32)
    float h6 = 0.5f * d6 + 0.25f;
    float x0 = -d1 + h6;
    float x1 = 2.0f * d0 + d1 - 2.0f * d2 - d3 + h6;
    float x2 = d1 + d2 + d3 + h6;
    float x3 = -d1 + d2 - 2.0f * d3 + 4.0f * d4 - 3.0f * d5 - 1.5f * d6 - d7 + 0.25f;
    float x4 = -d2 + 2.0f * d3 - 5.0f * d4 + 3.0f * d5 + 2.5f * d6 + d7 + 0.25f;
    float x5 = d2 - d3 + 3.0f * d4 - d5 + h6;
    float x6 = d3 - 2.0f * d4 + d5 + h6;
    float x7 = h6;

    float v0 = x0 - E8_A0, v1 = x1 - E8_A1, v2 = x2 - E8_A2, v3 = x3 - E8_A3;
    float v4 = x4 - E8_A4, v5 = x5 - E8_A5, v6 = x6 - E8_A6, v7 = x7 - E8_A7;
    float q0, q1, q2, q3, q4, q5, q6, q7;
    e8_cvp_e8_reg((-v0 + v1) * 0.125f, (-v0 - v1) * 0.125f,
                  (-v2 + v3) * 0.125f, (-v2 - v3) * 0.125f,
                  (-v4 + v5) * 0.125f, (-v4 - v5) * 0.125f,
                  (-v6 + v7) * 0.125f, (-v6 - v7) * 0.125f,
                  q0, q1, q2, q3, q4, q5, q6, q7);
    lo = float4(x0 + 4.0f * (q0 + q1), x1 - 4.0f * (q0 - q1),
                x2 + 4.0f * (q2 + q3), x3 - 4.0f * (q2 - q3));
    hi = float4(x4 + 4.0f * (q4 + q5), x5 - 4.0f * (q4 - q5),
                x6 + 4.0f * (q6 + q7), x7 - 4.0f * (q6 - q7));
}

inline void decode_e8_k6_reg(uint code, thread float4& lo, thread float4& hi) {
    float d0 = float(code & 7u);
    float d1 = float((code >> 3u) & 7u);
    float d2 = float((code >> 6u) & 7u);
    float d3 = float((code >> 9u) & 7u);
    float d4 = float((code >> 12u) & 7u);
    float d5 = float((code >> 15u) & 7u);
    float d6 = float((code >> 18u) & 7u);
    float h7 = 0.5f * float((code >> 21u) & 7u) + 0.25f;

    float x0 = 2.0f * d0 - d1 + h7;
    float x1 = d1 - d2 + h7;
    float x2 = d2 - d3 + h7;
    float x3 = d3 - d4 + h7;
    float x4 = d4 - d5 + h7;
    float x5 = d5 - d6 + h7;
    float x6 = d6 + h7;
    float x7 = h7;

    float q0, q1, q2, q3, q4, q5, q6, q7;
    e8_cvp_e8_reg((x1 - E8_A1) * 0.125f, (E8_A0 - x0) * 0.125f,
                  (x3 - E8_A3) * 0.125f, (E8_A2 - x2) * 0.125f,
                  (x5 - E8_A5) * 0.125f, (E8_A4 - x4) * 0.125f,
                  (x7 - E8_A7) * 0.125f, (E8_A6 - x6) * 0.125f,
                  q0, q1, q2, q3, q4, q5, q6, q7);
    lo = float4(x0 + 8.0f * q1, x1 - 8.0f * q0,
                x2 + 8.0f * q3, x3 - 8.0f * q2);
    hi = float4(x4 + 8.0f * q5, x5 - 8.0f * q4,
                x6 + 8.0f * q7, x7 - 8.0f * q6);
}

template <uint K_LEVEL>
inline uint unpack_e8_code_t(device const uchar* row_ptr, uint b) {
    if (K_LEVEL == 4u) {
        return uint(((device const ushort*)row_ptr)[b]);
    } else if (K_LEVEL == 3u) {
        uint off = (b >> 1u) * 3u;
        if ((b & 1u) == 0u) {
            return uint(row_ptr[off]) | (uint(row_ptr[off + 1u] & 0x0Fu) << 8u);
        }
        return (uint(row_ptr[off + 1u]) >> 4u) | (uint(row_ptr[off + 2u]) << 4u);
    } else if (K_LEVEL == 5u) {
        uint off = (b >> 1u) * 5u;
        if ((b & 1u) == 0u) {
            return uint(row_ptr[off]) | (uint(row_ptr[off + 1u]) << 8u) |
                   (uint(row_ptr[off + 2u] & 0x0Fu) << 16u);
        }
        return (uint(row_ptr[off + 2u]) >> 4u) | (uint(row_ptr[off + 3u]) << 4u) |
               (uint(row_ptr[off + 4u]) << 12u);
    } else {
        uint off = b * 3u;
        return uint(row_ptr[off]) | (uint(row_ptr[off + 1u]) << 8u) |
               (uint(row_ptr[off + 2u]) << 16u);
    }
}

template <uint K_LEVEL>
inline void decode_e8_block_t(
    device const uchar* row_ptr,
    device const char4* lut_c4,
    uint b,
    thread float4& lo,
    thread float4& hi,
    thread float& scale_mult)
{
    uint code = unpack_e8_code_t<K_LEVEL>(row_ptr, b);
    if (K_LEVEL == 3u || K_LEVEL == 4u) {
        lo = float4(lut_c4[code * 2u]);
        hi = float4(lut_c4[code * 2u + 1u]);
        scale_mult = 0.25f;
    } else if (K_LEVEL == 5u) {
        decode_e8_k5_reg(code, lo, hi);
        scale_mult = 1.0f;
    } else {
        decode_e8_k6_reg(code, lo, hi);
        scale_mult = 1.0f;
    }
}

// ============================================================================
// 1. Ultra-Fast Apple M4 FP16 M==1 QMV Fast Paths (pow2 group_size, FP16 scale)
// ============================================================================

// W4 sym FP16 M==1: 4 rows per simdgroup, 16 weights/lane (uint2), half4 x loads, bit-shift group
kernel void w4_qmv_m1_sym_f16_fast(
    device const half* x [[buffer(0)]],
    device const uint2* qw [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const uchar* bias [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& g_shift [[buffer(7)]],
    constant uint& bias_dt [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint ROWS_PER_SG = 4u;
    const uint n0 = (tg_id * 4u + sg_id) * ROWS_PER_SG;
    if (n0 >= N) return;

    const uint n_ch = K >> 4u;
    const uint n_g = K >> g_shift;
    const uint n_rows = min(ROWS_PER_SG, N - n0);
    device const half4* x4 = (device const half4*)x;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (uint ch = lane; ch < n_ch; ch += 32u) {
        uint j4 = ch << 2u;
        float4 xa = float4(x4[j4 + 0u]);
        float4 xb = float4(x4[j4 + 1u]);
        float4 xc = float4(x4[j4 + 2u]);
        float4 xd = float4(x4[j4 + 3u]);
        float x_sum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w) +
                      (xc.x + xc.y + xc.z + xc.w) + (xd.x + xd.y + xd.z + xd.w);
        uint gi = (ch << 4u) >> g_shift;
        for (uint r = 0u; r < n_rows; ++r) {
            uint n = n0 + r;
            uint2 pk = qw[size_t(n) * size_t(n_ch) + ch];
            uint p0 = pk.x, p1 = pk.y;
            float s = max(float(scales[size_t(n) * size_t(n_g) + gi]), 5.960464477539063e-8f);
            float d = fma(float(p0 & 0x0Fu), xa.x, 0.0f);
            d = fma(float((p0 >> 4u) & 0x0Fu), xa.y, d);
            d = fma(float((p0 >> 8u) & 0x0Fu), xa.z, d);
            d = fma(float((p0 >> 12u) & 0x0Fu), xa.w, d);
            d = fma(float((p0 >> 16u) & 0x0Fu), xb.x, d);
            d = fma(float((p0 >> 20u) & 0x0Fu), xb.y, d);
            d = fma(float((p0 >> 24u) & 0x0Fu), xb.z, d);
            d = fma(float((p0 >> 28u) & 0x0Fu), xb.w, d);
            d = fma(float(p1 & 0x0Fu), xc.x, d);
            d = fma(float((p1 >> 4u) & 0x0Fu), xc.y, d);
            d = fma(float((p1 >> 8u) & 0x0Fu), xc.z, d);
            d = fma(float((p1 >> 12u) & 0x0Fu), xc.w, d);
            d = fma(float((p1 >> 16u) & 0x0Fu), xd.x, d);
            d = fma(float((p1 >> 20u) & 0x0Fu), xd.y, d);
            d = fma(float((p1 >> 24u) & 0x0Fu), xd.z, d);
            d = fma(float((p1 >> 28u) & 0x0Fu), xd.w, d);
            acc[r] = fma(s, fma(-8.0f, x_sum, d), acc[r]);
        }
    }

    for (uint r = 0u; r < n_rows; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            y[n0 + r] = half(sum + load_bias_opt(bias, n0 + r, bias_dt, has_bias));
        }
    }
}

// W8 sym FP16 M==1: 4 rows per simdgroup, uint2 (8B/lane) -> as_type<char4>, half4x2 x loads
kernel void w8_qmv_m1_sym_f16_fast(
    device const half* x [[buffer(0)]],
    device const uint2* qw [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const uchar* bias [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    constant uint& g_shift [[buffer(7)]],
    constant uint& bias_dt [[buffer(8)]],
    constant uint& has_bias [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint ROWS_PER_SG = 4u;
    const uint n0 = (tg_id * 4u + sg_id) * ROWS_PER_SG;
    if (n0 >= N) return;

    const uint n_ch = K >> 3u;
    const uint n_g = K >> g_shift;
    const uint n_rows = min(ROWS_PER_SG, N - n0);
    device const half4* x4 = (device const half4*)x;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (uint ch = lane; ch < n_ch; ch += 32u) {
        uint j4 = ch << 1u;
        float4 xa = float4(x4[j4 + 0u]);
        float4 xb = float4(x4[j4 + 1u]);
        uint gi = (ch << 3u) >> g_shift;
        for (uint r = 0u; r < n_rows; ++r) {
            uint n = n0 + r;
            uint2 pk = qw[size_t(n) * size_t(n_ch) + ch];
            float s = max(float(scales[size_t(n) * size_t(n_g) + gi]), 5.960464477539063e-8f);
            float d = dot(float4(as_type<char4>(pk.x)), xa) +
                      dot(float4(as_type<char4>(pk.y)), xb);
            acc[r] = fma(s, d, acc[r]);
        }
    }

    for (uint r = 0u; r < n_rows; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            y[n0 + r] = half(sum + load_bias_opt(bias, n0 + r, bias_dt, has_bias));
        }
    }
}

// E8 FP16 M==1 fast path (specialized by K_LEVEL, pow2 group_blocks, FP16 scales)
// ROWS_PER_SG=4 for LUT-backed k=3,4 (4x x reuse + MLP); ROWS_PER_SG=2 for ALU k=5,6
template <uint K_LEVEL, uint ROWS_PER_SG>
kernel void e8_qmv_m1_f16_fast(
    device const half* x [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const uchar* bias [[buffer(3)]],
    device const char4* lut_c4 [[buffer(4)]],
    device half* y [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& n_blocks [[buffer(7)]],
    constant uint& row_bytes [[buffer(8)]],
    constant uint& gb_shift [[buffer(9)]],
    constant uint& bias_dt [[buffer(10)]],
    constant uint& has_bias [[buffer(11)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tg_id * 4u + sg_id) * ROWS_PER_SG;
    if (n0 >= N) return;

    const uint n_g = n_blocks >> gb_shift;
    const uint n_rows = min(ROWS_PER_SG, N - n0);
    device const half4* x4 = (device const half4*)x;
    float acc[ROWS_PER_SG];
    for (uint r = 0u; r < ROWS_PER_SG; ++r) acc[r] = 0.0f;

    for (uint b = lane; b < n_blocks; b += 32u) {
        float4 xa = float4(x4[b * 2u]);
        float4 xb = float4(x4[b * 2u + 1u]);
        uint gi = b >> gb_shift;
        for (uint r = 0u; r < n_rows; ++r) {
            uint n = n0 + r;
            device const uchar* row_ptr = codes + size_t(n) * size_t(row_bytes);
            float4 u0, u1;
            float mult;
            decode_e8_block_t<K_LEVEL>(row_ptr, lut_c4, b, u0, u1, mult);
            float s = float(scales[size_t(n) * size_t(n_g) + gi]) * mult;
            acc[r] = fma(s, dot(u0, xa) + dot(u1, xb), acc[r]);
        }
    }

    for (uint r = 0u; r < n_rows; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            y[n0 + r] = half(sum + load_bias_opt(bias, n0 + r, bias_dt, has_bias));
        }
    }
}

// ============================================================================
// 2. General W4 GEMV (M == 1 & 2 <= M <= 8) — ALL dtypes/shapes/group_sizes
// ============================================================================

template <typename TX, bool SYM>
kernel void w4_gemv_m1(
    device const TX* x [[buffer(0)]],
    device const uchar* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device TX* y [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& n_g [[buffer(9)]],
    constant uint& packed_stride [[buffer(10)]],
    constant uint& scale_dt [[buffer(11)]],
    constant uint& zp_dt [[buffer(12)]],
    constant uint& bias_dt [[buffer(13)]],
    constant uint& has_bias [[buffer(14)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 4u + sg_id;
    if (n >= N) return;

    device const uchar* row_ptr = qw + size_t(n) * size_t(packed_stride);
    float acc = 0.0f;

    const bool aligned_g = ((K & 7u) == 0u) && ((group_size & 7u) == 0u) && ((packed_stride & 3u) == 0u);
    if (aligned_g) {
        const uint n_chunks = K >> 3u;
        device const uint* row_u32 = (device const uint*)row_ptr;
        for (uint ch = lane; ch < n_chunks; ch += 32u) {
            uint j = ch << 3u;
            uint gi = j / group_size;
            uint pk = row_u32[ch];
            float s = load_scale_clamped(scales, n * n_g + gi, scale_dt);
            float z = SYM ? 8.0f : load_scalar_typed(zeros, n * n_g + gi, zp_dt);

            device const TX* xp = x + j;
            float x0 = float(xp[0]); float x1 = float(xp[1]);
            float x2 = float(xp[2]); float x3 = float(xp[3]);
            float x4 = float(xp[4]); float x5 = float(xp[5]);
            float x6 = float(xp[6]); float x7 = float(xp[7]);

            float dot_q = fma(float(pk & 0x0Fu), x0, 0.0f);
            dot_q = fma(float((pk >> 4u) & 0x0Fu), x1, dot_q);
            dot_q = fma(float((pk >> 8u) & 0x0Fu), x2, dot_q);
            dot_q = fma(float((pk >> 12u) & 0x0Fu), x3, dot_q);
            dot_q = fma(float((pk >> 16u) & 0x0Fu), x4, dot_q);
            dot_q = fma(float((pk >> 20u) & 0x0Fu), x5, dot_q);
            dot_q = fma(float((pk >> 24u) & 0x0Fu), x6, dot_q);
            dot_q = fma(float((pk >> 28u) & 0x0Fu), x7, dot_q);
            float x_sum = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
            acc = fma(s, fma(-z, x_sum, dot_q), acc);
        }
    } else {
        for (uint gi = 0u; gi < n_g; ++gi) {
            uint c0 = gi * group_size;
            uint c1 = min(K, c0 + group_size);
            float s = load_scale_clamped(scales, n * n_g + gi, scale_dt);
            float z = SYM ? 8.0f : load_scalar_typed(zeros, n * n_g + gi, zp_dt);
            float grp_dot = 0.0f;
            float grp_x = 0.0f;
            for (uint j = c0 + lane; j < c1; j += 32u) {
                uchar b = row_ptr[j >> 1u];
                uint nib = ((j & 1u) == 0u) ? (b & 0x0Fu) : (b >> 4u);
                float xv = float(x[j]);
                grp_dot = fma(float(nib), xv, grp_dot);
                grp_x += xv;
            }
            acc = fma(s, fma(-z, grp_x, grp_dot), acc);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        y[n] = TX(acc + load_bias_opt(bias, n, bias_dt, has_bias));
    }
}

template <typename TX, bool SYM>
kernel void w4_gemv_mn(
    device const TX* x [[buffer(0)]],
    device const uchar* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device TX* y [[buffer(5)]],
    constant uint& M [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& n_g [[buffer(10)]],
    constant uint& packed_stride [[buffer(11)]],
    constant uint& scale_dt [[buffer(12)]],
    constant uint& zp_dt [[buffer(13)]],
    constant uint& bias_dt [[buffer(14)]],
    constant uint& has_bias [[buffer(15)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 4u + sg_id;
    if (n >= N) return;

    device const uchar* row_ptr = qw + size_t(n) * size_t(packed_stride);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const bool aligned_g = ((K & 7u) == 0u) && ((group_size & 7u) == 0u) && ((packed_stride & 3u) == 0u);
    if (aligned_g) {
        const uint n_chunks = K >> 3u;
        device const uint* row_u32 = (device const uint*)row_ptr;
        for (uint ch = lane; ch < n_chunks; ch += 32u) {
            uint j = ch << 3u;
            uint gi = j / group_size;
            uint pk = row_u32[ch];
            float s = load_scale_clamped(scales, n * n_g + gi, scale_dt);
            float z = SYM ? 8.0f : load_scalar_typed(zeros, n * n_g + gi, zp_dt);
            float w0 = (float(pk & 0x0Fu) - z) * s;
            float w1 = (float((pk >> 4u) & 0x0Fu) - z) * s;
            float w2 = (float((pk >> 8u) & 0x0Fu) - z) * s;
            float w3 = (float((pk >> 12u) & 0x0Fu) - z) * s;
            float w4 = (float((pk >> 16u) & 0x0Fu) - z) * s;
            float w5 = (float((pk >> 20u) & 0x0Fu) - z) * s;
            float w6 = (float((pk >> 24u) & 0x0Fu) - z) * s;
            float w7 = (float((pk >> 28u) & 0x0Fu) - z) * s;
            for (uint m = 0u; m < M; ++m) {
                device const TX* xp = x + size_t(m) * size_t(K) + j;
                float a = acc[m];
                a = fma(w0, float(xp[0]), a); a = fma(w1, float(xp[1]), a);
                a = fma(w2, float(xp[2]), a); a = fma(w3, float(xp[3]), a);
                a = fma(w4, float(xp[4]), a); a = fma(w5, float(xp[5]), a);
                a = fma(w6, float(xp[6]), a); a = fma(w7, float(xp[7]), a);
                acc[m] = a;
            }
        }
    } else {
        for (uint gi = 0u; gi < n_g; ++gi) {
            uint c0 = gi * group_size;
            uint c1 = min(K, c0 + group_size);
            float s = load_scale_clamped(scales, n * n_g + gi, scale_dt);
            float z = SYM ? 8.0f : load_scalar_typed(zeros, n * n_g + gi, zp_dt);
            for (uint j = c0 + lane; j < c1; j += 32u) {
                uchar b = row_ptr[j >> 1u];
                uint nib = ((j & 1u) == 0u) ? (b & 0x0Fu) : (b >> 4u);
                float wv = (float(nib) - z) * s;
                for (uint m = 0u; m < M; ++m) {
                    acc[m] = fma(wv, float(x[size_t(m) * size_t(K) + j]), acc[m]);
                }
            }
        }
    }

    float bval = (lane == 0u) ? load_bias_opt(bias, n, bias_dt, has_bias) : 0.0f;
    for (uint m = 0u; m < M; ++m) {
        float sum = simd_sum(acc[m]);
        if (lane == 0u) y[size_t(m) * size_t(N) + n] = TX(sum + bval);
    }
}

// ============================================================================
// 3. Hardware simdgroup_matrix (8x8) Tiled GEMM for W4 (M > 8)
// ============================================================================
// BM=16, BN=64, BK=32, 128 threads (4 simdgroups, each computes 16x16 = 2x2 tiles)
// TS_TG = half for FP16 (5 KB TG mem), float for FP32/BF16 (10 KB TG mem)

template <typename TX, typename TS_TG, bool SYM>
kernel void w4_sgmm_tiled(
    device const TX* x [[buffer(0)]],
    device const uchar* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device TX* y [[buffer(5)]],
    constant uint& M [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& n_g [[buffer(10)]],
    constant uint& packed_stride [[buffer(11)]],
    constant uint& scale_dt [[buffer(12)]],
    constant uint& zp_dt [[buffer(13)]],
    constant uint& bias_dt [[buffer(14)]],
    constant uint& has_bias [[buffer(15)]],
    constant uint& g_shift [[buffer(16)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr uint BM = 16u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    threadgroup TS_TG xs[BM * BK];
    threadgroup TS_TG ws[BN * BK];

    const uint n_base = tg_id.x * BN;
    const uint m_base = tg_id.y * BM;
    const bool fast_w = ((K & 15u) == 0u) && ((group_size & 15u) == 0u) && ((packed_stride & 3u) == 0u);
    const bool use_shift = (g_shift < 32u);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint xm = tid >> 3u;
    const uint xk = (tid & 7u) * 4u;
    const uint wn = tid >> 1u;
    const uint wk = (tid & 1u) * 16u;
    const uint gn = n_base + wn;
    const uint gm = m_base + xm;
    const uint sg_n = sg_id * 16u;

    for (uint kb = 0u; kb < K; kb += BK) {
        // Load xs[16][32]: 4 elems/thread
        if (gm < M) {
            device const TX* xp = x + size_t(gm) * size_t(K) + kb + xk;
            if (kb + xk + 3u < K) {
                xs[xm * BK + xk + 0u] = TS_TG(xp[0]);
                xs[xm * BK + xk + 1u] = TS_TG(xp[1]);
                xs[xm * BK + xk + 2u] = TS_TG(xp[2]);
                xs[xm * BK + xk + 3u] = TS_TG(xp[3]);
            } else {
                for (uint e = 0u; e < 4u; ++e) {
                    xs[xm * BK + xk + e] = (kb + xk + e < K) ? TS_TG(xp[e]) : TS_TG(0);
                }
            }
        } else {
            for (uint e = 0u; e < 4u; ++e) xs[xm * BK + xk + e] = TS_TG(0);
        }

        // Load & dequant ws[64][32]: 16 elems/thread
        threadgroup TS_TG* wdst = ws + wn * BK + wk;
        if (gn < N) {
            device const uchar* row_ptr = qw + size_t(gn) * size_t(packed_stride);
            uint gk0 = kb + wk;
            if (fast_w && gk0 + 15u < K) {
                uint gi = use_shift ? (gk0 >> g_shift) : (gk0 / group_size);
                float s = load_scale_clamped(scales, gn * n_g + gi, scale_dt);
                float z = SYM ? 8.0f : load_scalar_typed(zeros, gn * n_g + gi, zp_dt);
                device const uint* wp = (device const uint*)(row_ptr + (gk0 >> 1u));
                uint p0 = wp[0], p1 = wp[1];
                wdst[0]  = TS_TG((float(p0 & 0x0Fu) - z) * s);
                wdst[1]  = TS_TG((float((p0 >> 4u) & 0x0Fu) - z) * s);
                wdst[2]  = TS_TG((float((p0 >> 8u) & 0x0Fu) - z) * s);
                wdst[3]  = TS_TG((float((p0 >> 12u) & 0x0Fu) - z) * s);
                wdst[4]  = TS_TG((float((p0 >> 16u) & 0x0Fu) - z) * s);
                wdst[5]  = TS_TG((float((p0 >> 20u) & 0x0Fu) - z) * s);
                wdst[6]  = TS_TG((float((p0 >> 24u) & 0x0Fu) - z) * s);
                wdst[7]  = TS_TG((float((p0 >> 28u) & 0x0Fu) - z) * s);
                wdst[8]  = TS_TG((float(p1 & 0x0Fu) - z) * s);
                wdst[9]  = TS_TG((float((p1 >> 4u) & 0x0Fu) - z) * s);
                wdst[10] = TS_TG((float((p1 >> 8u) & 0x0Fu) - z) * s);
                wdst[11] = TS_TG((float((p1 >> 12u) & 0x0Fu) - z) * s);
                wdst[12] = TS_TG((float((p1 >> 16u) & 0x0Fu) - z) * s);
                wdst[13] = TS_TG((float((p1 >> 20u) & 0x0Fu) - z) * s);
                wdst[14] = TS_TG((float((p1 >> 24u) & 0x0Fu) - z) * s);
                wdst[15] = TS_TG((float((p1 >> 28u) & 0x0Fu) - z) * s);
            } else {
                for (uint e = 0u; e < 16u; ++e) {
                    uint gk = gk0 + e;
                    if (gk < K) {
                        uint gi = gk / group_size;
                        float s = load_scale_clamped(scales, gn * n_g + gi, scale_dt);
                        float z = SYM ? 8.0f : load_scalar_typed(zeros, gn * n_g + gi, zp_dt);
                        uchar b = row_ptr[gk >> 1u];
                        uint nib = ((gk & 1u) == 0u) ? (b & 0x0Fu) : (b >> 4u);
                        wdst[e] = TS_TG((float(nib) - z) * s);
                    } else {
                        wdst[e] = TS_TG(0);
                    }
                }
            }
        } else {
            for (uint e = 0u; e < 16u; ++e) wdst[e] = TS_TG(0);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_matrix<TS_TG, 8, 8> A0, A1, B0, B1;
            simdgroup_load(A0, xs + kk, BK);
            simdgroup_load(A1, xs + 8u * BK + kk, BK);
            simdgroup_load(B0, ws + sg_n * BK + kk, BK, ulong2(0, 0), true);
            simdgroup_load(B1, ws + (sg_n + 8u) * BK + kk, BK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, A0, B0, acc00);
            simdgroup_multiply_accumulate(acc01, A0, B1, acc01);
            simdgroup_multiply_accumulate(acc10, A1, B0, acc10);
            simdgroup_multiply_accumulate(acc11, A1, B1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse ws (>= 4096 bytes = 1024 floats) as output staging buffer
    threadgroup float* cs = (threadgroup float*)ws;
    threadgroup float* sgc = cs + sg_id * 256u;
    simdgroup_store(acc00, sgc, 16u);
    simdgroup_store(acc01, sgc + 8u, 16u);
    simdgroup_store(acc10, sgc + 128u, 16u);
    simdgroup_store(acc11, sgc + 136u, 16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane; i < 256u; i += 32u) {
        uint lm = i >> 4u;
        uint ln = i & 15u;
        uint om = m_base + lm;
        uint on = n_base + sg_n + ln;
        if (om < M && on < N) {
            y[size_t(om) * size_t(N) + on] = TX(sgc[i] + load_bias_opt(bias, on, bias_dt, has_bias));
        }
    }
}

// ============================================================================
// 4. General W8 GEMV (M == 1 & 2 <= M <= 8)
// ============================================================================

template <typename TX, bool SYM>
kernel void w8_gemv_m1(
    device const TX* x [[buffer(0)]],
    device const char* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device TX* y [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    constant uint& n_g [[buffer(9)]],
    constant uint& scale_dt [[buffer(10)]],
    constant uint& zp_dt [[buffer(11)]],
    constant uint& bias_dt [[buffer(12)]],
    constant uint& has_bias [[buffer(13)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 4u + sg_id;
    if (n >= N) return;

    device const char* row_ptr = qw + size_t(n) * size_t(K);
    float acc = 0.0f;

    const bool aligned_g = ((K & 7u) == 0u) && ((group_size & 7u) == 0u);
    if (aligned_g) {
        const uint n_chunks = K >> 3u;
        device const char4* row_c4 = (device const char4*)row_ptr;
        for (uint ch = lane; ch < n_chunks; ch += 32u) {
            uint j = ch << 3u;
            uint gi = j / group_size;
            float s = load_scale_clamped(scales, n * n_g + gi, scale_dt);
            char4 lo = row_c4[ch * 2u];
            char4 hi = row_c4[ch * 2u + 1u];
            device const TX* xp = x + j;
            float x0 = float(xp[0]); float x1 = float(xp[1]);
            float x2 = float(xp[2]); float x3 = float(xp[3]);
            float x4 = float(xp[4]); float x5 = float(xp[5]);
            float x6 = float(xp[6]); float x7 = float(xp[7]);
            float dot_q = dot(float4(lo), float4(x0, x1, x2, x3)) +
                          dot(float4(hi), float4(x4, x5, x6, x7));
            if (SYM) {
                acc = fma(s, dot_q, acc);
            } else {
                float z = load_scalar_typed(zeros, n * n_g + gi, zp_dt);
                float x_sum = (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
                acc = fma(s, fma(-z, x_sum, dot_q), acc);
            }
        }
    } else {
        for (uint gi = 0u; gi < n_g; ++gi) {
            uint c0 = gi * group_size;
            uint c1 = min(K, c0 + group_size);
            float s = load_scale_clamped(scales, n * n_g + gi, scale_dt);
            float z = SYM ? 0.0f : load_scalar_typed(zeros, n * n_g + gi, zp_dt);
            float grp_dot = 0.0f;
            float grp_x = 0.0f;
            for (uint j = c0 + lane; j < c1; j += 32u) {
                float xv = float(x[j]);
                grp_dot = fma(float(row_ptr[j]), xv, grp_dot);
                if (!SYM) grp_x += xv;
            }
            if (SYM) acc = fma(s, grp_dot, acc);
            else     acc = fma(s, fma(-z, grp_x, grp_dot), acc);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        y[n] = TX(acc + load_bias_opt(bias, n, bias_dt, has_bias));
    }
}

template <typename TX, bool SYM>
kernel void w8_gemv_mn(
    device const TX* x [[buffer(0)]],
    device const char* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device TX* y [[buffer(5)]],
    constant uint& M [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& n_g [[buffer(10)]],
    constant uint& scale_dt [[buffer(11)]],
    constant uint& zp_dt [[buffer(12)]],
    constant uint& bias_dt [[buffer(13)]],
    constant uint& has_bias [[buffer(14)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 4u + sg_id;
    if (n >= N) return;

    device const char* row_ptr = qw + size_t(n) * size_t(K);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const bool aligned_g = ((K & 7u) == 0u) && ((group_size & 7u) == 0u);
    if (aligned_g) {
        const uint n_chunks = K >> 3u;
        device const char4* row_c4 = (device const char4*)row_ptr;
        for (uint ch = lane; ch < n_chunks; ch += 32u) {
            uint j = ch << 3u;
            uint gi = j / group_size;
            float s = load_scale_clamped(scales, n * n_g + gi, scale_dt);
            float z = SYM ? 0.0f : load_scalar_typed(zeros, n * n_g + gi, zp_dt);
            float4 w0 = (float4(row_c4[ch * 2u]) - z) * s;
            float4 w1 = (float4(row_c4[ch * 2u + 1u]) - z) * s;
            for (uint m = 0u; m < M; ++m) {
                device const TX* xp = x + size_t(m) * size_t(K) + j;
                float4 x0 = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
                float4 x1 = float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
                acc[m] += dot(w0, x0) + dot(w1, x1);
            }
        }
    } else {
        for (uint gi = 0u; gi < n_g; ++gi) {
            uint c0 = gi * group_size;
            uint c1 = min(K, c0 + group_size);
            float s = load_scale_clamped(scales, n * n_g + gi, scale_dt);
            float z = SYM ? 0.0f : load_scalar_typed(zeros, n * n_g + gi, zp_dt);
            for (uint j = c0 + lane; j < c1; j += 32u) {
                float wv = (float(row_ptr[j]) - z) * s;
                for (uint m = 0u; m < M; ++m) {
                    acc[m] = fma(wv, float(x[size_t(m) * size_t(K) + j]), acc[m]);
                }
            }
        }
    }

    float bval = (lane == 0u) ? load_bias_opt(bias, n, bias_dt, has_bias) : 0.0f;
    for (uint m = 0u; m < M; ++m) {
        float sum = simd_sum(acc[m]);
        if (lane == 0u) y[size_t(m) * size_t(N) + n] = TX(sum + bval);
    }
}

// ============================================================================
// 5. Hardware simdgroup_matrix (8x8) Tiled GEMM for W8 (M > 8)
// ============================================================================

template <typename TX, typename TS_TG, bool SYM>
kernel void w8_sgmm_tiled(
    device const TX* x [[buffer(0)]],
    device const char* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device TX* y [[buffer(5)]],
    constant uint& M [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& group_size [[buffer(9)]],
    constant uint& n_g [[buffer(10)]],
    constant uint& scale_dt [[buffer(11)]],
    constant uint& zp_dt [[buffer(12)]],
    constant uint& bias_dt [[buffer(13)]],
    constant uint& has_bias [[buffer(14)]],
    constant uint& g_shift [[buffer(15)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr uint BM = 16u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    threadgroup TS_TG xs[BM * BK];
    threadgroup TS_TG ws[BN * BK];

    const uint n_base = tg_id.x * BN;
    const uint m_base = tg_id.y * BM;
    const bool fast_w = ((K & 15u) == 0u) && ((group_size & 15u) == 0u);
    const bool use_shift = (g_shift < 32u);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint xm = tid >> 3u;
    const uint xk = (tid & 7u) * 4u;
    const uint wn = tid >> 1u;
    const uint wk = (tid & 1u) * 16u;
    const uint gn = n_base + wn;
    const uint gm = m_base + xm;
    const uint sg_n = sg_id * 16u;

    for (uint kb = 0u; kb < K; kb += BK) {
        if (gm < M) {
            device const TX* xp = x + size_t(gm) * size_t(K) + kb + xk;
            if (kb + xk + 3u < K) {
                xs[xm * BK + xk + 0u] = TS_TG(xp[0]);
                xs[xm * BK + xk + 1u] = TS_TG(xp[1]);
                xs[xm * BK + xk + 2u] = TS_TG(xp[2]);
                xs[xm * BK + xk + 3u] = TS_TG(xp[3]);
            } else {
                for (uint e = 0u; e < 4u; ++e) {
                    xs[xm * BK + xk + e] = (kb + xk + e < K) ? TS_TG(xp[e]) : TS_TG(0);
                }
            }
        } else {
            for (uint e = 0u; e < 4u; ++e) xs[xm * BK + xk + e] = TS_TG(0);
        }

        threadgroup TS_TG* wdst = ws + wn * BK + wk;
        if (gn < N) {
            device const char* row_ptr = qw + size_t(gn) * size_t(K);
            uint gk0 = kb + wk;
            if (fast_w && gk0 + 15u < K) {
                uint gi = use_shift ? (gk0 >> g_shift) : (gk0 / group_size);
                float s = load_scale_clamped(scales, gn * n_g + gi, scale_dt);
                float z = SYM ? 0.0f : load_scalar_typed(zeros, gn * n_g + gi, zp_dt);
                device const char4* wp = (device const char4*)(row_ptr + gk0);
                for (uint q = 0u; q < 4u; ++q) {
                    char4 w = wp[q];
                    wdst[q * 4u + 0u] = TS_TG((float(w.x) - z) * s);
                    wdst[q * 4u + 1u] = TS_TG((float(w.y) - z) * s);
                    wdst[q * 4u + 2u] = TS_TG((float(w.z) - z) * s);
                    wdst[q * 4u + 3u] = TS_TG((float(w.w) - z) * s);
                }
            } else {
                for (uint e = 0u; e < 16u; ++e) {
                    uint gk = gk0 + e;
                    if (gk < K) {
                        uint gi = gk / group_size;
                        float s = load_scale_clamped(scales, gn * n_g + gi, scale_dt);
                        float z = SYM ? 0.0f : load_scalar_typed(zeros, gn * n_g + gi, zp_dt);
                        wdst[e] = TS_TG((float(row_ptr[gk]) - z) * s);
                    } else {
                        wdst[e] = TS_TG(0);
                    }
                }
            }
        } else {
            for (uint e = 0u; e < 16u; ++e) wdst[e] = TS_TG(0);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_matrix<TS_TG, 8, 8> A0, A1, B0, B1;
            simdgroup_load(A0, xs + kk, BK);
            simdgroup_load(A1, xs + 8u * BK + kk, BK);
            simdgroup_load(B0, ws + sg_n * BK + kk, BK, ulong2(0, 0), true);
            simdgroup_load(B1, ws + (sg_n + 8u) * BK + kk, BK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, A0, B0, acc00);
            simdgroup_multiply_accumulate(acc01, A0, B1, acc01);
            simdgroup_multiply_accumulate(acc10, A1, B0, acc10);
            simdgroup_multiply_accumulate(acc11, A1, B1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* cs = (threadgroup float*)ws;
    threadgroup float* sgc = cs + sg_id * 256u;
    simdgroup_store(acc00, sgc, 16u);
    simdgroup_store(acc01, sgc + 8u, 16u);
    simdgroup_store(acc10, sgc + 128u, 16u);
    simdgroup_store(acc11, sgc + 136u, 16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane; i < 256u; i += 32u) {
        uint lm = i >> 4u;
        uint ln = i & 15u;
        uint om = m_base + lm;
        uint on = n_base + sg_n + ln;
        if (om < M && on < N) {
            y[size_t(om) * size_t(N) + on] = TX(sgc[i] + load_bias_opt(bias, on, bias_dt, has_bias));
        }
    }
}

// ============================================================================
// 6. General E8 GEMV (M == 1 & 2 <= M <= 8) — Template-Specialized by K_LEVEL
// ============================================================================

template <typename TX, uint K_LEVEL>
kernel void e8_gemv_m1(
    device const TX* x [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* bias [[buffer(3)]],
    device const char4* lut_c4 [[buffer(4)]],
    device TX* y [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& K [[buffer(7)]],
    constant uint& n_blocks [[buffer(8)]],
    constant uint& row_bytes [[buffer(9)]],
    constant uint& group_blocks [[buffer(10)]],
    constant uint& n_g [[buffer(11)]],
    constant uint& scale_dt [[buffer(12)]],
    constant uint& bias_dt [[buffer(13)]],
    constant uint& has_bias [[buffer(14)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 4u + sg_id;
    if (n >= N) return;

    device const uchar* row_ptr = codes + size_t(n) * size_t(row_bytes);
    const uint full_blocks = K >> 3u;
    float acc = 0.0f;

    for (uint b = lane; b < full_blocks; b += 32u) {
        uint gi = b / group_blocks;
        float s = load_scalar_typed(scales, n * n_g + gi, scale_dt);
        float4 u0, u1;
        float mult;
        decode_e8_block_t<K_LEVEL>(row_ptr, lut_c4, b, u0, u1, mult);
        device const TX* xp = x + (b << 3u);
        float4 x0 = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
        float4 x1 = float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
        acc = fma(s * mult, dot(u0, x0) + dot(u1, x1), acc);
    }

    if (full_blocks < n_blocks && lane == 0u) {
        uint b = full_blocks;
        uint j0 = b << 3u;
        uint rem = K - j0;
        uint gi = b / group_blocks;
        float s = load_scalar_typed(scales, n * n_g + gi, scale_dt);
        float4 u0, u1;
        float mult;
        decode_e8_block_t<K_LEVEL>(row_ptr, lut_c4, b, u0, u1, mult);
        float u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        float blk_dot = 0.0f;
        for (uint e = 0u; e < rem; ++e) blk_dot = fma(u[e], float(x[j0 + e]), blk_dot);
        acc = fma(s * mult, blk_dot, acc);
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        y[n] = TX(acc + load_bias_opt(bias, n, bias_dt, has_bias));
    }
}

template <typename TX, uint K_LEVEL>
kernel void e8_gemv_mn(
    device const TX* x [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* bias [[buffer(3)]],
    device const char4* lut_c4 [[buffer(4)]],
    device TX* y [[buffer(5)]],
    constant uint& M [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& n_blocks [[buffer(9)]],
    constant uint& row_bytes [[buffer(10)]],
    constant uint& group_blocks [[buffer(11)]],
    constant uint& n_g [[buffer(12)]],
    constant uint& scale_dt [[buffer(13)]],
    constant uint& bias_dt [[buffer(14)]],
    constant uint& has_bias [[buffer(15)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 4u + sg_id;
    if (n >= N) return;

    device const uchar* row_ptr = codes + size_t(n) * size_t(row_bytes);
    const uint full_blocks = K >> 3u;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint b = lane; b < full_blocks; b += 32u) {
        uint gi = b / group_blocks;
        float sm = load_scalar_typed(scales, n * n_g + gi, scale_dt);
        float4 u0, u1;
        float mult;
        decode_e8_block_t<K_LEVEL>(row_ptr, lut_c4, b, u0, u1, mult);
        sm *= mult;
        float4 w0 = u0 * sm;
        float4 w1 = u1 * sm;
        uint j0 = b << 3u;
        for (uint m = 0u; m < M; ++m) {
            device const TX* xp = x + size_t(m) * size_t(K) + j0;
            float4 x0 = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
            float4 x1 = float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
            acc[m] += dot(w0, x0) + dot(w1, x1);
        }
    }

    if (full_blocks < n_blocks && lane == 0u) {
        uint b = full_blocks;
        uint j0 = b << 3u;
        uint rem = K - j0;
        uint gi = b / group_blocks;
        float sm = load_scalar_typed(scales, n * n_g + gi, scale_dt);
        float4 u0, u1;
        float mult;
        decode_e8_block_t<K_LEVEL>(row_ptr, lut_c4, b, u0, u1, mult);
        sm *= mult;
        float u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
        for (uint m = 0u; m < M; ++m) {
            device const TX* xp = x + size_t(m) * size_t(K) + j0;
            float a = acc[m];
            for (uint e = 0u; e < rem; ++e) a = fma(u[e] * sm, float(xp[e]), a);
            acc[m] = a;
        }
    }

    float bval = (lane == 0u) ? load_bias_opt(bias, n, bias_dt, has_bias) : 0.0f;
    for (uint m = 0u; m < M; ++m) {
        float sum = simd_sum(acc[m]);
        if (lane == 0u) y[size_t(m) * size_t(N) + n] = TX(sum + bval);
    }
}

// ============================================================================
// 7. Hardware simdgroup_matrix (8x8) Tiled GEMM for E8 (M > 8)
// ============================================================================

template <typename TX, typename TS_TG, uint K_LEVEL>
kernel void e8_sgmm_tiled(
    device const TX* x [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* bias [[buffer(3)]],
    device const char4* lut_c4 [[buffer(4)]],
    device TX* y [[buffer(5)]],
    constant uint& M [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& n_blocks [[buffer(9)]],
    constant uint& row_bytes [[buffer(10)]],
    constant uint& group_blocks [[buffer(11)]],
    constant uint& n_g [[buffer(12)]],
    constant uint& scale_dt [[buffer(13)]],
    constant uint& bias_dt [[buffer(14)]],
    constant uint& has_bias [[buffer(15)]],
    constant uint& gb_shift [[buffer(16)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr uint BM = 16u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u; // 4 E8 blocks per row

    threadgroup TS_TG xs[BM * BK];
    threadgroup TS_TG ws[BN * BK];

    const uint n_base = tg_id.x * BN;
    const uint m_base = tg_id.y * BM;
    const bool use_shift = (gb_shift < 32u);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint xm = tid >> 3u;
    const uint xk = (tid & 7u) * 4u;
    const uint gm = m_base + xm;
    const uint sg_n = sg_id * 16u;

    for (uint kb = 0u; kb < K; kb += BK) {
        if (gm < M) {
            device const TX* xp = x + size_t(gm) * size_t(K) + kb + xk;
            if (kb + xk + 3u < K) {
                xs[xm * BK + xk + 0u] = TS_TG(xp[0]);
                xs[xm * BK + xk + 1u] = TS_TG(xp[1]);
                xs[xm * BK + xk + 2u] = TS_TG(xp[2]);
                xs[xm * BK + xk + 3u] = TS_TG(xp[3]);
            } else {
                for (uint e = 0u; e < 4u; ++e) {
                    xs[xm * BK + xk + e] = (kb + xk + e < K) ? TS_TG(xp[e]) : TS_TG(0);
                }
            }
        } else {
            for (uint e = 0u; e < 4u; ++e) xs[xm * BK + xk + e] = TS_TG(0);
        }

        // Decode ws[64][32]: 64 * 4 = 256 blocks / 128 threads = EXACTLY 2 E8 blocks/thread
        uint b_base = kb >> 3u;
        for (uint p = 0u; p < 2u; ++p) {
            uint blk_idx = tid + p * 128u;
            uint wn = blk_idx >> 2u;     // 0..63
            uint lb = blk_idx & 3u;      // 0..3
            uint gn = n_base + wn;
            uint gb = b_base + lb;
            threadgroup TS_TG* wdst = ws + wn * BK + (lb << 3u);
            if (gn < N && gb < n_blocks) {
                device const uchar* row_ptr = codes + size_t(gn) * size_t(row_bytes);
                uint gi = use_shift ? (gb >> gb_shift) : (gb / group_blocks);
                float s = load_scalar_typed(scales, gn * n_g + gi, scale_dt);
                float4 u0, u1;
                float mult;
                decode_e8_block_t<K_LEVEL>(row_ptr, lut_c4, gb, u0, u1, mult);
                float sm = s * mult;
                uint j0 = gb << 3u;
                if (j0 + 7u < K) {
                    wdst[0] = TS_TG(u0.x * sm); wdst[1] = TS_TG(u0.y * sm);
                    wdst[2] = TS_TG(u0.z * sm); wdst[3] = TS_TG(u0.w * sm);
                    wdst[4] = TS_TG(u1.x * sm); wdst[5] = TS_TG(u1.y * sm);
                    wdst[6] = TS_TG(u1.z * sm); wdst[7] = TS_TG(u1.w * sm);
                } else {
                    float u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
                    for (uint e = 0u; e < 8u; ++e) {
                        wdst[e] = (j0 + e < K) ? TS_TG(u[e] * sm) : TS_TG(0);
                    }
                }
            } else {
                for (uint e = 0u; e < 8u; ++e) wdst[e] = TS_TG(0);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_matrix<TS_TG, 8, 8> A0, A1, B0, B1;
            simdgroup_load(A0, xs + kk, BK);
            simdgroup_load(A1, xs + 8u * BK + kk, BK);
            simdgroup_load(B0, ws + sg_n * BK + kk, BK, ulong2(0, 0), true);
            simdgroup_load(B1, ws + (sg_n + 8u) * BK + kk, BK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, A0, B0, acc00);
            simdgroup_multiply_accumulate(acc01, A0, B1, acc01);
            simdgroup_multiply_accumulate(acc10, A1, B0, acc10);
            simdgroup_multiply_accumulate(acc11, A1, B1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* cs = (threadgroup float*)ws;
    threadgroup float* sgc = cs + sg_id * 256u;
    simdgroup_store(acc00, sgc, 16u);
    simdgroup_store(acc01, sgc + 8u, 16u);
    simdgroup_store(acc10, sgc + 128u, 16u);
    simdgroup_store(acc11, sgc + 136u, 16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane; i < 256u; i += 32u) {
        uint lm = i >> 4u;
        uint ln = i & 15u;
        uint om = m_base + lm;
        uint on = n_base + sg_n + ln;
        if (om < M && on < N) {
            y[size_t(om) * size_t(N) + on] = TX(sgc[i] + load_bias_opt(bias, on, bias_dt, has_bias));
        }
    }
}

// ============================================================================
// 8. Fused Zero-Smem Block-FWHT + LRQ In-Place Epilogue + Single-Pass E8+LRQ
// ============================================================================

inline float load_u_elem_rt_metal(
    device const uchar* u_w,
    device const uchar* u_s,
    device const uchar* u_z,
    uint n, uint j, uint R, uint u_row_bytes,
    uint u_g, uint u_g_shift, uint u_n_g,
    uint u_mode, uint u_sym, uint u_s_dt, uint u_z_dt)
{
    if (u_mode == 2u) {
        return load_scalar_typed(u_w, uint(size_t(n) * size_t(R) + j), u_s_dt);
    }
    uint gi = (u_g_shift < 32u) ? (j >> u_g_shift) : (j / u_g);
    uint sg_idx = n * u_n_g + gi;
    float s = load_scale_clamped(u_s, sg_idx, u_s_dt);
    if (u_mode == 0u) {
        uchar byte = u_w[size_t(n) * size_t(u_row_bytes) + (j >> 1u)];
        uint nib = (j & 1u) ? (uint(byte) >> 4u) : (uint(byte) & 0x0Fu);
        float z = u_sym ? 8.0f : load_scalar_typed(u_z, sg_idx, u_z_dt);
        return (float(nib) - z) * s;
    }
    float q = float(((device const char*)u_w)[size_t(n) * size_t(R) + j]);
    float z = u_sym ? 0.0f : load_scalar_typed(u_z, sg_idx, u_z_dt);
    return (q - z) * s;
}

template <uint U_MODE>
inline float load_u_elem_t_metal(
    device const uchar* u_w,
    device const uchar* u_s,
    device const uchar* u_z,
    uint n, uint j, uint R, uint u_row_bytes,
    uint u_g, uint u_g_shift, uint u_n_g,
    uint u_sym, uint u_s_dt, uint u_z_dt)
{
    if (U_MODE == 2u) {
        return load_scalar_typed(u_w, uint(size_t(n) * size_t(R) + j), u_s_dt);
    }
    uint gi = (u_g_shift < 32u) ? (j >> u_g_shift) : (j / u_g);
    uint sg_idx = n * u_n_g + gi;
    float s = load_scale_clamped(u_s, sg_idx, u_s_dt);
    if (U_MODE == 0u) {
        uchar byte = u_w[size_t(n) * size_t(u_row_bytes) + (j >> 1u)];
        uint nib = (j & 1u) ? (uint(byte) >> 4u) : (uint(byte) & 0x0Fu);
        float z = u_sym ? 8.0f : load_scalar_typed(u_z, sg_idx, u_z_dt);
        return (float(nib) - z) * s;
    }
    float q = float(((device const char*)u_w)[size_t(n) * size_t(R) + j]);
    float z = u_sym ? 0.0f : load_scalar_typed(u_z, sg_idx, u_z_dt);
    return (q - z) * s;
}

template <typename TX>
inline void load_x4_fwht(device const TX* xr, uint j0, thread float v[4]) {
    v[0] = float(xr[j0 + 0u]);
    v[1] = float(xr[j0 + 1u]);
    v[2] = float(xr[j0 + 2u]);
    v[3] = float(xr[j0 + 3u]);
}

template <typename TX>
inline void store_y4_fwht(device TX* yr, uint j0, thread const float v[4]) {
    yr[j0 + 0u] = TX(v[0]);
    yr[j0 + 1u] = TX(v[1]);
    yr[j0 + 2u] = TX(v[2]);
    yr[j0 + 3u] = TX(v[3]);
}

template <typename TX, uint BS>
kernel void fwht_block_warp(
    device const TX* x [[buffer(0)]],
    device const char* signs [[buffer(1)]],
    device TX* y [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& stride_in [[buffer(4)]],
    constant uint& stride_out [[buffer(5)]],
    constant uint& n_full [[buffer(6)]],
    constant uint& inverse [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const bool inv = (inverse != 0u);

    if (BS == 16u) {
        // 2 blocks/simdgroup -> 8 blocks/TG; simdgroup-uniform early exit keeps all 32 lanes active.
        const uint sg_b0 = (tg_id.x * 4u + sg_id) * 2u;
        if (sg_b0 >= n_full) return;
        const uint sub_block = lane >> 4u;
        const uint sub_lane  = lane & 15u;
        const uint b         = sg_b0 + sub_block;
        const bool active    = (b < n_full);
        const uint j         = b * 16u + sub_lane;
        const float sgn      = active ? float(signs[j]) : 0.0f;
        const float inv_sq   = 0.25f;

        for (uint m = tg_id.y; m < M; m += n_tg.y) {
            device const TX* xr = x + size_t(m) * size_t(stride_in);
            device TX* yr       = y + size_t(m) * size_t(stride_out);
            float v = active ? float(xr[j]) : 0.0f;
            if (!inv) v *= sgn;
            for (uint d = 1u; d < 16u; d <<= 1u) {
                float peer = simd_shuffle_xor(v, ushort(d));
                v = (sub_lane & d) ? (peer - v) : (v + peer);
            }
            v *= inv_sq;
            if (inv) v *= sgn;
            if (active) yr[j] = TX(v);
        }
    } else if (BS == 32u) {
        const uint b = tg_id.x * 4u + sg_id;
        if (b >= n_full) return;
        const uint j = b * 32u + lane;
        const float sgn = float(signs[j]);
        const float inv_sq = 0.1767766952966369f;

        for (uint m = tg_id.y; m < M; m += n_tg.y) {
            device const TX* xr = x + size_t(m) * size_t(stride_in);
            device TX* yr       = y + size_t(m) * size_t(stride_out);
            float v = float(xr[j]);
            if (!inv) v *= sgn;
            for (uint d = 1u; d < 32u; d <<= 1u) {
                float peer = simd_shuffle_xor(v, ushort(d));
                v = (lane & d) ? (peer - v) : (v + peer);
            }
            v *= inv_sq;
            if (inv) v *= sgn;
            yr[j] = TX(v);
        }
    } else if (BS == 64u) {
        const uint b = tg_id.x * 4u + sg_id;
        if (b >= n_full) return;
        const uint j0 = b * 64u + lane * 2u;
        const float s0 = float(signs[j0]);
        const float s1 = float(signs[j0 + 1u]);
        const float inv_sq = 0.125f;

        for (uint m = tg_id.y; m < M; m += n_tg.y) {
            device const TX* xr = x + size_t(m) * size_t(stride_in);
            device TX* yr       = y + size_t(m) * size_t(stride_out);
            float v0 = float(xr[j0]);
            float v1 = float(xr[j0 + 1u]);
            if (!inv) { v0 *= s0; v1 *= s1; }
            float a0 = v0 + v1;
            float a1 = v0 - v1;
            for (uint d = 1u; d < 32u; d <<= 1u) {
                float p0 = simd_shuffle_xor(a0, ushort(d));
                float p1 = simd_shuffle_xor(a1, ushort(d));
                bool hi = (lane & d) != 0u;
                a0 = hi ? (p0 - a0) : (a0 + p0);
                a1 = hi ? (p1 - a1) : (a1 + p1);
            }
            a0 *= inv_sq; a1 *= inv_sq;
            if (inv) { a0 *= s0; a1 *= s1; }
            yr[j0] = TX(a0);
            yr[j0 + 1u] = TX(a1);
        }
    } else if (BS == 128u) {
        // Hot path: 4 blocks/TG, 4 elems/lane, 0 threadgroup mem, 0 barrier!
        const uint b = tg_id.x * 4u + sg_id;
        if (b >= n_full) return;
        const uint j0 = b * 128u + lane * 4u;
        float sgn[4] = {
            float(signs[j0 + 0u]), float(signs[j0 + 1u]),
            float(signs[j0 + 2u]), float(signs[j0 + 3u])
        };
        const float inv_sq = 0.08838834764831845f;

        for (uint m = tg_id.y; m < M; m += n_tg.y) {
            device const TX* xr = x + size_t(m) * size_t(stride_in);
            device TX* yr       = y + size_t(m) * size_t(stride_out);
            float v[4];
            load_x4_fwht(xr, j0, v);
            if (!inv) { v[0] *= sgn[0]; v[1] *= sgn[1]; v[2] *= sgn[2]; v[3] *= sgn[3]; }
            float a0 = v[0] + v[1], a1 = v[0] - v[1];
            float a2 = v[2] + v[3], a3 = v[2] - v[3];
            v[0] = a0 + a2; v[1] = a1 + a3;
            v[2] = a0 - a2; v[3] = a1 - a3;
            for (uint d = 1u; d < 32u; d <<= 1u) {
                bool hi = (lane & d) != 0u;
                for (uint r = 0u; r < 4u; ++r) {
                    float peer = simd_shuffle_xor(v[r], ushort(d));
                    v[r] = hi ? (peer - v[r]) : (v[r] + peer);
                }
            }
            v[0] *= inv_sq; v[1] *= inv_sq; v[2] *= inv_sq; v[3] *= inv_sq;
            if (inv) { v[0] *= sgn[0]; v[1] *= sgn[1]; v[2] *= sgn[2]; v[3] *= sgn[3]; }
            store_y4_fwht(yr, j0, v);
        }
    } else {
        // BS == 256: 4 blocks/TG, 8 elems/lane, 0 threadgroup mem, 0 barrier!
        const uint b = tg_id.x * 4u + sg_id;
        if (b >= n_full) return;
        const uint j0 = b * 256u + lane * 8u;
        float sgn[8];
        for (uint r = 0u; r < 8u; ++r) sgn[r] = float(signs[j0 + r]);
        const float inv_sq = 0.0625f;

        for (uint m = tg_id.y; m < M; m += n_tg.y) {
            device const TX* xr = x + size_t(m) * size_t(stride_in);
            device TX* yr       = y + size_t(m) * size_t(stride_out);
            float v[8];
            for (uint r = 0u; r < 8u; ++r) v[r] = float(xr[j0 + r]);
            if (!inv) { for (uint r = 0u; r < 8u; ++r) v[r] *= sgn[r]; }
            float t0 = v[0] + v[1], t1 = v[0] - v[1];
            float t2 = v[2] + v[3], t3 = v[2] - v[3];
            float t4 = v[4] + v[5], t5 = v[4] - v[5];
            float t6 = v[6] + v[7], t7 = v[6] - v[7];
            float u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
            float u4 = t4 + t6, u5 = t5 + t7, u6 = t4 - t6, u7 = t5 - t7;
            v[0] = u0 + u4; v[1] = u1 + u5; v[2] = u2 + u6; v[3] = u3 + u7;
            v[4] = u0 - u4; v[5] = u1 - u5; v[6] = u2 - u6; v[7] = u3 - u7;
            for (uint d = 1u; d < 32u; d <<= 1u) {
                bool hi = (lane & d) != 0u;
                for (uint r = 0u; r < 8u; ++r) {
                    float peer = simd_shuffle_xor(v[r], ushort(d));
                    v[r] = hi ? (peer - v[r]) : (v[r] + peer);
                }
            }
            for (uint r = 0u; r < 8u; ++r) v[r] *= inv_sq;
            if (inv) { for (uint r = 0u; r < 8u; ++r) v[r] *= sgn[r]; }
            for (uint r = 0u; r < 8u; ++r) yr[j0 + r] = TX(v[r]);
        }
    }
}

template <typename TX, uint BS>
kernel void fwht_block_tg(
    device const TX* x [[buffer(0)]],
    device const char* signs [[buffer(1)]],
    device TX* y [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& stride_in [[buffer(4)]],
    constant uint& stride_out [[buffer(5)]],
    constant uint& n_full [[buffer(6)]],
    constant uint& inverse [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 n_tg [[threadgroups_per_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr uint E = BS / 128u;
    threadgroup float sm[4][E][32];
    const uint b = tg_id.x;
    if (b >= n_full) return;
    const uint j0 = b * BS + tid * E;
    const bool inv = (inverse != 0u);
    const float inv_sq = (BS == 512u) ? 0.04419417382415922f : 0.03125f;

    float sgn[E];
    for (uint r = 0u; r < E; ++r) sgn[r] = float(signs[j0 + r]);

    for (uint m = tg_id.y; m < M; m += n_tg.y) {
        device const TX* xr = x + size_t(m) * size_t(stride_in);
        device TX* yr       = y + size_t(m) * size_t(stride_out);
        float v[E];
        for (uint r = 0u; r < E; ++r) v[r] = float(xr[j0 + r]);
        if (!inv) { for (uint r = 0u; r < E; ++r) v[r] *= sgn[r]; }

        if (E == 4u) {
            float a0 = v[0] + v[1], a1 = v[0] - v[1];
            float a2 = v[2] + v[3], a3 = v[2] - v[3];
            v[0] = a0 + a2; v[1] = a1 + a3;
            v[2] = a0 - a2; v[3] = a1 - a3;
        } else {
            float t0 = v[0] + v[1], t1 = v[0] - v[1];
            float t2 = v[2] + v[3], t3 = v[2] - v[3];
            float t4 = v[4] + v[5], t5 = v[4] - v[5];
            float t6 = v[6] + v[7], t7 = v[6] - v[7];
            float u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
            float u4 = t4 + t6, u5 = t5 + t7, u6 = t4 - t6, u7 = t5 - t7;
            v[0] = u0 + u4; v[1] = u1 + u5; v[2] = u2 + u6; v[3] = u3 + u7;
            v[4] = u0 - u4; v[5] = u1 - u5; v[6] = u2 - u6; v[7] = u3 - u7;
        }
        for (uint d = 1u; d < 32u; d <<= 1u) {
            bool hi = (lane & d) != 0u;
            for (uint r = 0u; r < E; ++r) {
                float peer = simd_shuffle_xor(v[r], ushort(d));
                v[r] = hi ? (peer - v[r]) : (v[r] + peer);
            }
        }
        for (uint r = 0u; r < E; ++r) sm[sg_id][r][lane] = v[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < E; ++r) {
            float s0 = sm[0][r][lane];
            float s1 = sm[1][r][lane];
            float s2 = sm[2][r][lane];
            float s3 = sm[3][r][lane];
            float a0 = s0 + s1, a1 = s0 - s1;
            float a2 = s2 + s3, a3 = s2 - s3;
            float out_r;
            if (sg_id == 0u)      out_r = a0 + a2;
            else if (sg_id == 1u) out_r = a1 + a3;
            else if (sg_id == 2u) out_r = a0 - a2;
            else                  out_r = a1 - a3;
            out_r *= inv_sq;
            if (inv) out_r *= sgn[r];
            yr[j0 + r] = TX(out_r);
        }
        if (m + n_tg.y < M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename TX, uint U_MODE>
kernel void lrq_u_add_small_m(
    device const TX* h [[buffer(0)]],
    device const uchar* u_w [[buffer(1)]],
    device const uchar* u_s [[buffer(2)]],
    device const uchar* u_z [[buffer(3)]],
    device TX* y [[buffer(4)]],
    constant uint& M [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& R [[buffer(7)]],
    constant uint& u_row_bytes [[buffer(8)]],
    constant uint& u_g [[buffer(9)]],
    constant uint& u_g_shift [[buffer(10)]],
    constant uint& u_n_g [[buffer(11)]],
    constant uint& u_sym [[buffer(12)]],
    constant uint& u_s_dt [[buffer(13)]],
    constant uint& u_z_dt [[buffer(14)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sh_h[8][64];
    const uint n = tg_id * 128u + tid;
    const bool active = (n < N);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint r0 = 0u; r0 < R; r0 += 64u) {
        uint r_lim = min(64u, R - r0);
        uint total = M * r_lim;
        for (uint idx = tid; idx < total; idx += 128u) {
            uint ml = idx / r_lim;
            uint rl = idx - ml * r_lim;
            sh_h[ml][rl] = float(h[size_t(ml) * size_t(R) + r0 + rl]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint rl = 0u; rl < r_lim; ++rl) {
                float uv = load_u_elem_t_metal<U_MODE>(
                    u_w, u_s, u_z, n, r0 + rl, R, u_row_bytes, u_g, u_g_shift, u_n_g, u_sym, u_s_dt, u_z_dt
                );
                for (uint m = 0u; m < M; ++m) {
                    acc[m] = fma(uv, sh_h[m][rl], acc[m]);
                }
            }
        }
        if (r0 + 64u < R) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        for (uint m = 0u; m < M; ++m) {
            size_t yi = size_t(m) * size_t(N) + n;
            y[yi] = TX(float(y[yi]) + acc[m]);
        }
    }
}

template <typename TX, uint U_MODE>
kernel void lrq_u_add_tiled(
    device const TX* h [[buffer(0)]],
    device const uchar* u_w [[buffer(1)]],
    device const uchar* u_s [[buffer(2)]],
    device const uchar* u_z [[buffer(3)]],
    device TX* y [[buffer(4)]],
    constant uint& M [[buffer(5)]],
    constant uint& N [[buffer(6)]],
    constant uint& R [[buffer(7)]],
    constant uint& u_row_bytes [[buffer(8)]],
    constant uint& u_g [[buffer(9)]],
    constant uint& u_g_shift [[buffer(10)]],
    constant uint& u_n_g [[buffer(11)]],
    constant uint& u_sym [[buffer(12)]],
    constant uint& u_s_dt [[buffer(13)]],
    constant uint& u_z_dt [[buffer(14)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    // BM = 32, BN = 32; 128 threads/TG: lane -> n (coalesced y RMW!), sg_id -> 8 rows of M.
    threadgroup float sh_h[32][33];
    const uint m0 = tg_id.y * 32u;
    const uint n  = tg_id.x * 32u + lane;
    const bool active_n = (n < N);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint r0 = 0u; r0 < R; r0 += 32u) {
        uint r_lim = min(32u, R - r0);
        for (uint i = 0u; i < 8u; ++i) {
            uint ml = sg_id * 8u + i;
            uint mg = m0 + ml;
            sh_h[ml][lane] = (lane < r_lim && mg < M)
                ? float(h[size_t(mg) * size_t(R) + r0 + lane])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_n) {
            uint m_base = sg_id * 8u;
            for (uint rl = 0u; rl < r_lim; rl += 8u) {
                uint sub = min(8u, r_lim - rl);
                float ur[8];
                for (uint k = 0u; k < 8u; ++k) {
                    ur[k] = (k < sub) ? load_u_elem_t_metal<U_MODE>(
                        u_w, u_s, u_z, n, r0 + rl + k, R, u_row_bytes, u_g, u_g_shift, u_n_g, u_sym, u_s_dt, u_z_dt
                    ) : 0.0f;
                }
                for (uint i = 0u; i < 8u; ++i) {
                    uint ml = m_base + i;
                    float a = acc[i];
                    for (uint k = 0u; k < sub; ++k) {
                        a = fma(ur[k], sh_h[ml][rl + k], a);
                    }
                    acc[i] = a;
                }
            }
        }
        if (r0 + 32u < R) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_n) {
        uint m_base = m0 + sg_id * 8u;
        for (uint i = 0u; i < 8u; ++i) {
            uint mg = m_base + i;
            if (mg < M) {
                size_t yi = size_t(mg) * size_t(N) + n;
                y[yi] = TX(float(y[yi]) + acc[i]);
            }
        }
    }
}

// True single-pass M == 1 fused E8 + LRQ-U + Bias fast kernel (FP16)
template <uint K_LEVEL, uint ROWS_PER_SG>
kernel void e8_lrq_qmv_m1_f16_fast(
    device const half* x [[buffer(0)]],
    device const half* h [[buffer(1)]],
    device const uchar* codes [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device const char4* lut_c4 [[buffer(5)]],
    device const uchar* u_w [[buffer(6)]],
    device const uchar* u_s [[buffer(7)]],
    device const uchar* u_z [[buffer(8)]],
    device half* y [[buffer(9)]],
    constant uint& N [[buffer(10)]],
    constant uint& n_blocks [[buffer(11)]],
    constant uint& row_bytes [[buffer(12)]],
    constant uint& gb_shift [[buffer(13)]],
    constant uint& bias_dt [[buffer(14)]],
    constant uint& has_bias [[buffer(15)]],
    constant uint& R [[buffer(16)]],
    constant uint& u_row_bytes [[buffer(17)]],
    constant uint& u_g [[buffer(18)]],
    constant uint& u_g_shift [[buffer(19)]],
    constant uint& u_n_g [[buffer(20)]],
    constant uint& u_mode [[buffer(21)]],
    constant uint& u_sym [[buffer(22)]],
    constant uint& u_s_dt [[buffer(23)]],
    constant uint& u_z_dt [[buffer(24)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = (tg_id * 4u + sg_id) * ROWS_PER_SG;
    if (n0 >= N) return;

    const uint n_g = n_blocks >> gb_shift;
    const uint n_rows = min(ROWS_PER_SG, N - n0);
    device const half4* x4 = (device const half4*)x;
    float acc[ROWS_PER_SG];
    for (uint r = 0u; r < ROWS_PER_SG; ++r) acc[r] = 0.0f;

    for (uint b = lane; b < n_blocks; b += 32u) {
        float4 xa = float4(x4[b * 2u]);
        float4 xb = float4(x4[b * 2u + 1u]);
        uint gi = b >> gb_shift;
        for (uint r = 0u; r < n_rows; ++r) {
            uint n = n0 + r;
            device const uchar* row_ptr = codes + size_t(n) * size_t(row_bytes);
            float4 u0, u1;
            float mult;
            decode_e8_block_t<K_LEVEL>(row_ptr, lut_c4, b, u0, u1, mult);
            float s = float(scales[size_t(n) * size_t(n_g) + gi]) * mult;
            acc[r] = fma(s, dot(u0, xa) + dot(u1, xb), acc[r]);
        }
    }

    // Fuse LRQ-U dot product into the exact same simd_sum reduction!
    for (uint j = lane; j < R; j += 32u) {
        float hj = float(h[j]);
        for (uint r = 0u; r < n_rows; ++r) {
            float uv = load_u_elem_rt_metal(
                u_w, u_s, u_z, n0 + r, j, R, u_row_bytes, u_g, u_g_shift, u_n_g, u_mode, u_sym, u_s_dt, u_z_dt
            );
            acc[r] = fma(uv, hj, acc[r]);
        }
    }

    for (uint r = 0u; r < n_rows; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            y[n0 + r] = half(sum + load_bias_opt(bias, n0 + r, bias_dt, has_bias));
        }
    }
}

// True single-pass M == 1 fused FWHT -> E8 (+ Bias) fast kernel (FP16, K <= 4096)
inline void fwht_load_to_tg(
    device const half* x,
    device const char* signs,
    threadgroup float* sx,
    uint K,
    uint block_size,
    uint sg_id,
    uint lane)
{
    const uint n_fb = K >> ctz(block_size);
    if (block_size == 32u) {
        const float inv_sq = 0.1767766952966369f;
        for (uint fb = sg_id; fb < n_fb; fb += 4u) {
            uint j = fb * 32u + lane;
            float v = float(x[j]) * float(signs[j]);
            for (uint d = 1u; d < 32u; d <<= 1u) {
                float peer = simd_shuffle_xor(v, ushort(d));
                v = (lane & d) ? (peer - v) : (v + peer);
            }
            sx[j] = v * inv_sq;
        }
    } else if (block_size == 64u) {
        const float inv_sq = 0.125f;
        for (uint fb = sg_id; fb < n_fb; fb += 4u) {
            uint j0 = fb * 64u + lane * 2u;
            float v0 = float(x[j0]) * float(signs[j0]);
            float v1 = float(x[j0 + 1u]) * float(signs[j0 + 1u]);
            float a0 = v0 + v1;
            float a1 = v0 - v1;
            for (uint d = 1u; d < 32u; d <<= 1u) {
                float p0 = simd_shuffle_xor(a0, ushort(d));
                float p1 = simd_shuffle_xor(a1, ushort(d));
                bool hi = (lane & d) != 0u;
                a0 = hi ? (p0 - a0) : (a0 + p0);
                a1 = hi ? (p1 - a1) : (a1 + p1);
            }
            sx[j0] = a0 * inv_sq;
            sx[j0 + 1u] = a1 * inv_sq;
        }
    } else if (block_size == 128u) {
        const float inv_sq = 0.08838834764831845f;
        for (uint fb = sg_id; fb < n_fb; fb += 4u) {
            uint j0 = fb * 128u + lane * 4u;
            float v0 = float(x[j0 + 0u]) * float(signs[j0 + 0u]);
            float v1 = float(x[j0 + 1u]) * float(signs[j0 + 1u]);
            float v2 = float(x[j0 + 2u]) * float(signs[j0 + 2u]);
            float v3 = float(x[j0 + 3u]) * float(signs[j0 + 3u]);
            float a0 = v0 + v1, a1 = v0 - v1;
            float a2 = v2 + v3, a3 = v2 - v3;
            v0 = a0 + a2; v1 = a1 + a3;
            v2 = a0 - a2; v3 = a1 - a3;
            for (uint d = 1u; d < 32u; d <<= 1u) {
                bool hi = (lane & d) != 0u;
                float p0 = simd_shuffle_xor(v0, ushort(d));
                float p1 = simd_shuffle_xor(v1, ushort(d));
                float p2 = simd_shuffle_xor(v2, ushort(d));
                float p3 = simd_shuffle_xor(v3, ushort(d));
                v0 = hi ? (p0 - v0) : (v0 + p0);
                v1 = hi ? (p1 - v1) : (v1 + p1);
                v2 = hi ? (p2 - v2) : (v2 + p2);
                v3 = hi ? (p3 - v3) : (v3 + p3);
            }
            sx[j0 + 0u] = v0 * inv_sq;
            sx[j0 + 1u] = v1 * inv_sq;
            sx[j0 + 2u] = v2 * inv_sq;
            sx[j0 + 3u] = v3 * inv_sq;
        }
    } else {
        // block_size == 256u
        const float inv_sq = 0.0625f;
        for (uint fb = sg_id; fb < n_fb; fb += 4u) {
            uint j0 = fb * 256u + lane * 8u;
            float v[8];
            for (uint r = 0u; r < 8u; ++r) v[r] = float(x[j0 + r]) * float(signs[j0 + r]);
            float t0 = v[0] + v[1], t1 = v[0] - v[1];
            float t2 = v[2] + v[3], t3 = v[2] - v[3];
            float t4 = v[4] + v[5], t5 = v[4] - v[5];
            float t6 = v[6] + v[7], t7 = v[6] - v[7];
            float u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
            float u4 = t4 + t6, u5 = t5 + t7, u6 = t4 - t6, u7 = t5 - t7;
            v[0] = u0 + u4; v[1] = u1 + u5; v[2] = u2 + u6; v[3] = u3 + u7;
            v[4] = u0 - u4; v[5] = u1 - u5; v[6] = u2 - u6; v[7] = u3 - u7;
            for (uint d = 1u; d < 32u; d <<= 1u) {
                bool hi = (lane & d) != 0u;
                for (uint r = 0u; r < 8u; ++r) {
                    float peer = simd_shuffle_xor(v[r], ushort(d));
                    v[r] = hi ? (peer - v[r]) : (v[r] + peer);
                }
            }
            for (uint r = 0u; r < 8u; ++r) sx[j0 + r] = v[r] * inv_sq;
        }
    }
}

template <uint K_LEVEL, uint ROWS_PER_SG>
kernel void fwht_e8_qmv_m1_f16_fast(
    device const half* x [[buffer(0)]],
    device const char* signs [[buffer(1)]],
    device const uchar* codes [[buffer(2)]],
    device const half* scales [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device const char4* lut_c4 [[buffer(5)]],
    device half* y [[buffer(6)]],
    constant uint& N [[buffer(7)]],
    constant uint& K [[buffer(8)]],
    constant uint& n_blocks [[buffer(9)]],
    constant uint& row_bytes [[buffer(10)]],
    constant uint& gb_shift [[buffer(11)]],
    constant uint& block_size [[buffer(12)]],
    constant uint& bias_dt [[buffer(13)]],
    constant uint& has_bias [[buffer(14)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sx[4096];
    fwht_load_to_tg(x, signs, sx, K, block_size, sg_id, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n0 = (tg_id * 4u + sg_id) * ROWS_PER_SG;
    if (n0 >= N) return;

    const uint n_g = n_blocks >> gb_shift;
    const uint n_rows = min(ROWS_PER_SG, N - n0);
    threadgroup const float4* sx4 = (threadgroup const float4*)sx;
    float acc[ROWS_PER_SG];
    for (uint r = 0u; r < ROWS_PER_SG; ++r) acc[r] = 0.0f;

    for (uint b = lane; b < n_blocks; b += 32u) {
        float4 xa = sx4[b * 2u];
        float4 xb = sx4[b * 2u + 1u];
        uint gi = b >> gb_shift;
        for (uint r = 0u; r < n_rows; ++r) {
            uint n = n0 + r;
            device const uchar* row_ptr = codes + size_t(n) * size_t(row_bytes);
            float4 u0, u1;
            float mult;
            decode_e8_block_t<K_LEVEL>(row_ptr, lut_c4, b, u0, u1, mult);
            float s = float(scales[size_t(n) * size_t(n_g) + gi]) * mult;
            acc[r] = fma(s, dot(u0, xa) + dot(u1, xb), acc[r]);
        }
    }

    for (uint r = 0u; r < n_rows; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            y[n0 + r] = half(sum + load_bias_opt(bias, n0 + r, bias_dt, has_bias));
        }
    }
}

// True single-pass M == 1 fused FWHT -> E8 + LRQ-U + Bias fast kernel (FP16, K <= 4096, R <= 256)
template <uint K_LEVEL, uint ROWS_PER_SG>
kernel void fwht_e8_lrq_qmv_m1_f16_fast(
    device const half* x [[buffer(0)]],
    device const char* signs [[buffer(1)]],
    device const half* h [[buffer(2)]],
    device const uchar* codes [[buffer(3)]],
    device const half* scales [[buffer(4)]],
    device const uchar* bias [[buffer(5)]],
    device const char4* lut_c4 [[buffer(6)]],
    device const uchar* u_w [[buffer(7)]],
    device const uchar* u_s [[buffer(8)]],
    device const uchar* u_z [[buffer(9)]],
    device half* y [[buffer(10)]],
    constant uint& N [[buffer(11)]],
    constant uint& K [[buffer(12)]],
    constant uint& n_blocks [[buffer(13)]],
    constant uint& row_bytes [[buffer(14)]],
    constant uint& gb_shift [[buffer(15)]],
    constant uint& block_size [[buffer(16)]],
    constant uint& bias_dt [[buffer(17)]],
    constant uint& has_bias [[buffer(18)]],
    constant uint& R [[buffer(19)]],
    constant uint& u_row_bytes [[buffer(20)]],
    constant uint& u_g [[buffer(21)]],
    constant uint& u_g_shift [[buffer(22)]],
    constant uint& u_n_g [[buffer(23)]],
    constant uint& u_mode [[buffer(24)]],
    constant uint& u_sym [[buffer(25)]],
    constant uint& u_s_dt [[buffer(26)]],
    constant uint& u_z_dt [[buffer(27)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sx[4096];
    threadgroup float sz[256];
    fwht_load_to_tg(x, signs, sx, K, block_size, sg_id, lane);
    for (uint j = tid; j < R; j += 128u) {
        sz[j] = float(h[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n0 = (tg_id * 4u + sg_id) * ROWS_PER_SG;
    if (n0 >= N) return;

    const uint n_g = n_blocks >> gb_shift;
    const uint n_rows = min(ROWS_PER_SG, N - n0);
    threadgroup const float4* sx4 = (threadgroup const float4*)sx;
    float acc[ROWS_PER_SG];
    for (uint r = 0u; r < ROWS_PER_SG; ++r) acc[r] = 0.0f;

    for (uint b = lane; b < n_blocks; b += 32u) {
        float4 xa = sx4[b * 2u];
        float4 xb = sx4[b * 2u + 1u];
        uint gi = b >> gb_shift;
        for (uint r = 0u; r < n_rows; ++r) {
            uint n = n0 + r;
            device const uchar* row_ptr = codes + size_t(n) * size_t(row_bytes);
            float4 u0, u1;
            float mult;
            decode_e8_block_t<K_LEVEL>(row_ptr, lut_c4, b, u0, u1, mult);
            float s = float(scales[size_t(n) * size_t(n_g) + gi]) * mult;
            acc[r] = fma(s, dot(u0, xa) + dot(u1, xb), acc[r]);
        }
    }

    for (uint j = lane; j < R; j += 32u) {
        float hj = sz[j];
        for (uint r = 0u; r < n_rows; ++r) {
            float uv = load_u_elem_rt_metal(
                u_w, u_s, u_z, n0 + r, j, R, u_row_bytes, u_g, u_g_shift, u_n_g, u_mode, u_sym, u_s_dt, u_z_dt
            );
            acc[r] = fma(uv, hj, acc[r]);
        }
    }

    for (uint r = 0u; r < n_rows; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            y[n0 + r] = half(sum + load_bias_opt(bias, n0 + r, bias_dt, has_bias));
        }
    }
}

// ============================================================================
// Explicit Template Instantiations
// ============================================================================

template [[host_name("fwht_e8_qmv_m1_k3_f16_fast")]] kernel void fwht_e8_qmv_m1_f16_fast<3u, 4u>(device const half*, device const char*, device const uchar*, device const half*, device const uchar*, device const char4*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("fwht_e8_qmv_m1_k4_f16_fast")]] kernel void fwht_e8_qmv_m1_f16_fast<4u, 4u>(device const half*, device const char*, device const uchar*, device const half*, device const uchar*, device const char4*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("fwht_e8_qmv_m1_k5_f16_fast")]] kernel void fwht_e8_qmv_m1_f16_fast<5u, 2u>(device const half*, device const char*, device const uchar*, device const half*, device const uchar*, device const char4*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("fwht_e8_qmv_m1_k6_f16_fast")]] kernel void fwht_e8_qmv_m1_f16_fast<6u, 2u>(device const half*, device const char*, device const uchar*, device const half*, device const uchar*, device const char4*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);

template [[host_name("fwht_e8_lrq_qmv_m1_k3_f16_fast")]] kernel void fwht_e8_lrq_qmv_m1_f16_fast<3u, 4u>(device const half*, device const char*, device const half*, device const uchar*, device const half*, device const uchar*, device const char4*, device const uchar*, device const uchar*, device const uchar*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint, uint);
template [[host_name("fwht_e8_lrq_qmv_m1_k4_f16_fast")]] kernel void fwht_e8_lrq_qmv_m1_f16_fast<4u, 4u>(device const half*, device const char*, device const half*, device const uchar*, device const half*, device const uchar*, device const char4*, device const uchar*, device const uchar*, device const uchar*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint, uint);
template [[host_name("fwht_e8_lrq_qmv_m1_k5_f16_fast")]] kernel void fwht_e8_lrq_qmv_m1_f16_fast<5u, 2u>(device const half*, device const char*, device const half*, device const uchar*, device const half*, device const uchar*, device const char4*, device const uchar*, device const uchar*, device const uchar*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint, uint);
template [[host_name("fwht_e8_lrq_qmv_m1_k6_f16_fast")]] kernel void fwht_e8_lrq_qmv_m1_f16_fast<6u, 2u>(device const half*, device const char*, device const half*, device const uchar*, device const half*, device const uchar*, device const char4*, device const uchar*, device const uchar*, device const uchar*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint, uint);

template [[host_name("e8_lrq_qmv_m1_k3_f16_fast")]] kernel void e8_lrq_qmv_m1_f16_fast<3u, 4u>(device const half*, device const half*, device const uchar*, device const half*, device const uchar*, device const char4*, device const uchar*, device const uchar*, device const uchar*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("e8_lrq_qmv_m1_k4_f16_fast")]] kernel void e8_lrq_qmv_m1_f16_fast<4u, 4u>(device const half*, device const half*, device const uchar*, device const half*, device const uchar*, device const char4*, device const uchar*, device const uchar*, device const uchar*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("e8_lrq_qmv_m1_k5_f16_fast")]] kernel void e8_lrq_qmv_m1_f16_fast<5u, 2u>(device const half*, device const half*, device const uchar*, device const half*, device const uchar*, device const char4*, device const uchar*, device const uchar*, device const uchar*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("e8_lrq_qmv_m1_k6_f16_fast")]] kernel void e8_lrq_qmv_m1_f16_fast<6u, 2u>(device const half*, device const half*, device const uchar*, device const half*, device const uchar*, device const char4*, device const uchar*, device const uchar*, device const uchar*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);

#define INST_FWHT_AND_LRQ_FOR_TYPE(T, SUFFIX) \
    template [[host_name("fwht_block16_" SUFFIX)]]   kernel void fwht_block_warp<T, 16u>(device const T*, device const char*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint2, uint, uint); \
    template [[host_name("fwht_block32_" SUFFIX)]]   kernel void fwht_block_warp<T, 32u>(device const T*, device const char*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint2, uint, uint); \
    template [[host_name("fwht_block64_" SUFFIX)]]   kernel void fwht_block_warp<T, 64u>(device const T*, device const char*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint2, uint, uint); \
    template [[host_name("fwht_block128_" SUFFIX)]]  kernel void fwht_block_warp<T, 128u>(device const T*, device const char*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint2, uint, uint); \
    template [[host_name("fwht_block256_" SUFFIX)]]  kernel void fwht_block_warp<T, 256u>(device const T*, device const char*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint2, uint, uint); \
    template [[host_name("fwht_block512_" SUFFIX)]]  kernel void fwht_block_tg<T, 512u>(device const T*, device const char*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint2, uint, uint, uint); \
    template [[host_name("fwht_block1024_" SUFFIX)]] kernel void fwht_block_tg<T, 1024u>(device const T*, device const char*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint2, uint, uint, uint); \
    template [[host_name("lrq_u_add_small_w4_" SUFFIX)]] kernel void lrq_u_add_small_m<T, 0u>(device const T*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint); \
    template [[host_name("lrq_u_add_small_w8_" SUFFIX)]] kernel void lrq_u_add_small_m<T, 1u>(device const T*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint); \
    template [[host_name("lrq_u_add_small_fp_" SUFFIX)]] kernel void lrq_u_add_small_m<T, 2u>(device const T*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint); \
    template [[host_name("lrq_u_add_tiled_w4_" SUFFIX)]] kernel void lrq_u_add_tiled<T, 0u>(device const T*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint, uint); \
    template [[host_name("lrq_u_add_tiled_w8_" SUFFIX)]] kernel void lrq_u_add_tiled<T, 1u>(device const T*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint, uint); \
    template [[host_name("lrq_u_add_tiled_fp_" SUFFIX)]] kernel void lrq_u_add_tiled<T, 2u>(device const T*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint, uint);

INST_FWHT_AND_LRQ_FOR_TYPE(float, "f32")
INST_FWHT_AND_LRQ_FOR_TYPE(half,  "f16")
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
INST_FWHT_AND_LRQ_FOR_TYPE(bfloat, "bf16")
#endif

// ============================================================================
// Explicit Template Instantiations (W4 / W8 / E8)
// ============================================================================

template [[host_name("e8_qmv_m1_k3_f16_fast")]] kernel void e8_qmv_m1_f16_fast<3u, 4u>(device const half*, device const uchar*, device const half*, device const uchar*, device const char4*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("e8_qmv_m1_k4_f16_fast")]] kernel void e8_qmv_m1_f16_fast<4u, 4u>(device const half*, device const uchar*, device const half*, device const uchar*, device const char4*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("e8_qmv_m1_k5_f16_fast")]] kernel void e8_qmv_m1_f16_fast<5u, 2u>(device const half*, device const uchar*, device const half*, device const uchar*, device const char4*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);
template [[host_name("e8_qmv_m1_k6_f16_fast")]] kernel void e8_qmv_m1_f16_fast<6u, 2u>(device const half*, device const uchar*, device const half*, device const uchar*, device const char4*, device half*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint);

#define INST_E8_FOR_TYPE(T, TG_T, SUFFIX, KVAL, KSTR) \
    template [[host_name("e8_gemv_m1_k" KSTR "_" SUFFIX)]]    kernel void e8_gemv_m1<T, KVAL>(device const T*, device const uchar*, device const uchar*, device const uchar*, device const char4*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint); \
    template [[host_name("e8_gemv_mn_k" KSTR "_" SUFFIX)]]    kernel void e8_gemv_mn<T, KVAL>(device const T*, device const uchar*, device const uchar*, device const uchar*, device const char4*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint); \
    template [[host_name("e8_sgmm_tiled_k" KSTR "_" SUFFIX)]] kernel void e8_sgmm_tiled<T, TG_T, KVAL>(device const T*, device const uchar*, device const uchar*, device const uchar*, device const char4*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint, uint, uint);

#define INST_ALL_FOR_TYPE(T, TG_T, SUFFIX) \
    template [[host_name("w4_gemv_m1_sym_" SUFFIX)]]  kernel void w4_gemv_m1<T, true>(device const T*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint); \
    template [[host_name("w4_gemv_m1_asym_" SUFFIX)]] kernel void w4_gemv_m1<T, false>(device const T*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint); \
    template [[host_name("w4_gemv_mn_sym_" SUFFIX)]]  kernel void w4_gemv_mn<T, true>(device const T*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint); \
    template [[host_name("w4_gemv_mn_asym_" SUFFIX)]] kernel void w4_gemv_mn<T, false>(device const T*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint); \
    template [[host_name("w4_sgmm_tiled_sym_" SUFFIX)]]  kernel void w4_sgmm_tiled<T, TG_T, true>(device const T*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint, uint, uint); \
    template [[host_name("w4_sgmm_tiled_asym_" SUFFIX)]] kernel void w4_sgmm_tiled<T, TG_T, false>(device const T*, device const uchar*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint, uint, uint); \
    template [[host_name("w8_gemv_m1_sym_" SUFFIX)]]  kernel void w8_gemv_m1<T, true>(device const T*, device const char*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint); \
    template [[host_name("w8_gemv_m1_asym_" SUFFIX)]] kernel void w8_gemv_m1<T, false>(device const T*, device const char*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint); \
    template [[host_name("w8_gemv_mn_sym_" SUFFIX)]]  kernel void w8_gemv_mn<T, true>(device const T*, device const char*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint); \
    template [[host_name("w8_gemv_mn_asym_" SUFFIX)]] kernel void w8_gemv_mn<T, false>(device const T*, device const char*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint, uint, uint); \
    template [[host_name("w8_sgmm_tiled_sym_" SUFFIX)]]  kernel void w8_sgmm_tiled<T, TG_T, true>(device const T*, device const char*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint, uint, uint); \
    template [[host_name("w8_sgmm_tiled_asym_" SUFFIX)]] kernel void w8_sgmm_tiled<T, TG_T, false>(device const T*, device const char*, device const uchar*, device const uchar*, device const uchar*, device T*, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, constant uint&, uint2, uint, uint, uint); \
    INST_E8_FOR_TYPE(T, TG_T, SUFFIX, 3u, "3") \
    INST_E8_FOR_TYPE(T, TG_T, SUFFIX, 4u, "4") \
    INST_E8_FOR_TYPE(T, TG_T, SUFFIX, 5u, "5") \
    INST_E8_FOR_TYPE(T, TG_T, SUFFIX, 6u, "6")

INST_ALL_FOR_TYPE(float, float, "f32")
INST_ALL_FOR_TYPE(half,  half,  "f16")
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
INST_ALL_FOR_TYPE(bfloat, float, "bf16")
#endif
