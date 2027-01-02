/*
 * kiri_metal_kernels_src.hpp — Embedded MSL compute kernels for Apple Silicon Metal Graph Executor.
 *
 * Compiled once per process at runtime via `[MTLDevice newLibraryWithSource:options:error:]`
 * (works even when the `xcrun metal` CLI toolchain is not installed).
 *
 * DType encoding matches KiriDType:
 *   0 = F32, 1 = F16, 2 = BF16, 3 = I8, 4 = U8, 5 = I32, 6 = I64
 */

#pragma once

namespace kiri::metal {

static constexpr const char* kMetalKernelsSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Common helpers (matching KiriDType: 0=F32, 1=F16, 2=BF16, 3=I8, 4=U8, 5=I32, 6=I64)
// ============================================================================

inline float load_f32(device const uchar* ptr, uint64_t idx, uint dt) {
    if (dt == 0u) return ((device const float*)ptr)[idx];
    if (dt == 1u) return float(((device const half*)ptr)[idx]);
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    if (dt == 2u) return float(((device const bfloat*)ptr)[idx]);
#else
    if (dt == 2u) return as_type<float>(uint(((device const ushort*)ptr)[idx]) << 16u);
#endif
    if (dt == 3u) return float(((device const char*)ptr)[idx]);
    if (dt == 4u) return float(((device const uchar*)ptr)[idx]);
    if (dt == 5u) return float(((device const int*)ptr)[idx]);
    return float(((device const long*)ptr)[idx]);
}

inline void store_f32(device uchar* ptr, uint64_t idx, uint dt, float v) {
    if (dt == 0u) {
        ((device float*)ptr)[idx] = v;
    } else if (dt == 1u) {
        ((device half*)ptr)[idx] = half(v);
    } else if (dt == 2u) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
        ((device bfloat*)ptr)[idx] = bfloat(v);
#else
        const uint bits = as_type<uint>(v);
        const uint hi = bits >> 16u;
        const uint rounded = (bits + 0x7fffu + (hi & 1u)) >> 16u;
        ((device ushort*)ptr)[idx] = ushort((bits & 0x7fffffffu) > 0x7f800000u ? (hi | 0x40u) : rounded);
#endif
    } else if (dt == 5u) {
        ((device int*)ptr)[idx] = int(v);
    } else if (dt == 6u) {
        ((device long*)ptr)[idx] = long(v);
    }
}

inline float load_scale_clamped(device const uchar* ptr, uint64_t idx, uint dt) {
    float s = (dt == 1u) ? float(((device const half*)ptr)[idx]) : load_f32(ptr, idx, dt);
    float min_s = (dt == 1u) ? 5.960464477539063e-8f : 1e-12f;
    return max(s, min_s);
}

inline float fast_erf(float x) {
    // Abramowitz & Stegun 7.1.26 (max abs error < 1.5e-7)
    float s = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return s * y;
}

inline float apply_act(float v, uint act) {
    if (act == 1u) return v / (1.0f + exp(-v)); // SiLU
    if (act == 2u) return 0.5f * v * (1.0f + fast_erf(v * 0.7071067811865475244f)); // GELU
    if (act == 3u) return 0.5f * v * (1.0f + tanh(0.7978845608028654f * (v + 0.044715f * v * v * v))); // GELU-tanh
    if (act == 4u) return max(v, 0.0f); // ReLU
    return v;
}

inline void write_linear_out(
    device uchar* y0, device uchar* y1, device uchar* y2,
    device const uchar* res_ptr,
    uint m, uint n, uint N0, uint N1, uint N_tot,
    uint out_dt, uint res_dt,
    uint fused_act, uint fused_res, float res_alpha,
    float v
) {
    if (fused_act != 0u) {
        v = apply_act(v, fused_act);
    }
    if (fused_res != 0u) {
        uint64_t ridx = uint64_t(m) * uint64_t(N_tot) + uint64_t(n);
        v = fma(res_alpha, v, load_f32(res_ptr, ridx, res_dt));
    }
    if (n < N0) {
        store_f32(y0, uint64_t(m) * uint64_t(N0) + uint64_t(n), out_dt, v);
    } else if (n < N0 + N1) {
        uint N1_sz = N1;
        store_f32(y1, uint64_t(m) * uint64_t(N1_sz) + uint64_t(n - N0), out_dt, v);
    } else {
        uint N2_sz = N_tot - N0 - N1;
        store_f32(y2, uint64_t(m) * uint64_t(N2_sz) + uint64_t(n - N0 - N1), out_dt, v);
    }
}

struct LinearParams {
    uint M;
    uint N;
    uint K;
    uint group_size;
    uint n_g;
    uint packed_stride;
    uint g_shift;
    uint sym;
    uint x_dt;
    uint s_dt;
    uint z_dt;
    uint b_dt;
    uint out_dt;
    uint res_dt;
    uint has_bias;
    uint fused_act;
    uint fused_res;
    float res_alpha;
    uint N0;
    uint N1;
};

// ============================================================================
// 1. Copy Bytes (non-zero-copy reshape)
// ============================================================================

kernel void kiri_copy_bytes(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant uint64_t& n_bytes [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t off4 = uint64_t(gid) * 4ul;
    if (off4 + 4ul <= n_bytes) {
        *(device uint*)(dst + off4) = *(device const uint*)(src + off4);
    } else {
        for (uint64_t i = off4; i < n_bytes; ++i) dst[i] = src[i];
    }
}

// ============================================================================
// 2. W4 Linear: M==1 Fast (4 rows/sg, uint2, shared x), MN (2..8), Tiled MMA (M>8)
// ============================================================================

kernel void kiri_w4_gemv_m1_sym_f32(
    device const float* x [[buffer(0)]],
    device const uchar* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device uchar* y0 [[buffer(5)]],
    device uchar* y1 [[buffer(6)]],
    device uchar* y2 [[buffer(7)]],
    device const uchar* res_ptr [[buffer(8)]],
    constant LinearParams& p [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)zeros;
    const uint base_n = (tg_id * 4u + sg_id) * 4u;
    if (base_n >= p.N) return;

    const bool full4 = (base_n + 4u <= p.N);
    const bool fast_pow2 = ((p.K & 15u) == 0u) && ((p.packed_stride & 7u) == 0u) && (p.g_shift > 0u) && (p.group_size >= 16u);

    if (full4 && fast_pow2) {
        const uint stride_u2 = p.packed_stride >> 3u;
        const uint n_chunks = p.K >> 4u;
        const uint g_shift = p.g_shift;
        const uint n_g = p.n_g;
        device const uint2* r0 = (device const uint2*)(qw + uint64_t(base_n + 0u) * p.packed_stride);
        device const uint2* r1 = (device const uint2*)(qw + uint64_t(base_n + 1u) * p.packed_stride);
        device const uint2* r2 = (device const uint2*)(qw + uint64_t(base_n + 2u) * p.packed_stride);
        device const uint2* r3 = (device const uint2*)(qw + uint64_t(base_n + 3u) * p.packed_stride);
        device const float4* x4 = (device const float4*)x;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        device const uint2* rows[4] = {r0, r1, r2, r3};
        for (uint ch = lane; ch < n_chunks; ch += 32u) {
            uint gi = (ch << 4u) >> g_shift;
            float4 xv0 = x4[ch * 4u + 0u];
            float4 xv1 = x4[ch * 4u + 1u];
            float4 xv2 = x4[ch * 4u + 2u];
            float4 xv3 = x4[ch * 4u + 3u];
            float x_sum = (xv0.x + xv0.y + xv0.z + xv0.w) + (xv1.x + xv1.y + xv1.z + xv1.w)
                        + (xv2.x + xv2.y + xv2.z + xv2.w) + (xv3.x + xv3.y + xv3.z + xv3.w);

            // Process 1 row's uint2 at a time to halve register pressure for higher M4 occupancy.
            for (uint r = 0u; r < 4u; ++r) {
                uint2 pk = rows[r][ch];
                float sc = load_scale_clamped(scales, (base_n + r) * n_g + gi, p.s_dt);
                float d = fma(float(pk.x & 0xFu), xv0.x, 0.0f);
                d = fma(float((pk.x >> 4u) & 0xFu), xv0.y, d);
                d = fma(float((pk.x >> 8u) & 0xFu), xv0.z, d);
                d = fma(float((pk.x >> 12u) & 0xFu), xv0.w, d);
                d = fma(float((pk.x >> 16u) & 0xFu), xv1.x, d);
                d = fma(float((pk.x >> 20u) & 0xFu), xv1.y, d);
                d = fma(float((pk.x >> 24u) & 0xFu), xv1.z, d);
                d = fma(float((pk.x >> 28u) & 0xFu), xv1.w, d);
                d = fma(float(pk.y & 0xFu), xv2.x, d);
                d = fma(float((pk.y >> 4u) & 0xFu), xv2.y, d);
                d = fma(float((pk.y >> 8u) & 0xFu), xv2.z, d);
                d = fma(float((pk.y >> 12u) & 0xFu), xv2.w, d);
                d = fma(float((pk.y >> 16u) & 0xFu), xv3.x, d);
                d = fma(float((pk.y >> 20u) & 0xFu), xv3.y, d);
                d = fma(float((pk.y >> 24u) & 0xFu), xv3.z, d);
                d = fma(float((pk.y >> 28u) & 0xFu), xv3.w, d);
                acc[r] = fma(sc, fma(-8.0f, x_sum, d), acc[r]);
            }
        }
        (void)stride_u2;
        float a0 = simd_sum(acc[0]);
        float a1 = simd_sum(acc[1]);
        float a2 = simd_sum(acc[2]);
        float a3 = simd_sum(acc[3]);
        if (lane == 0u) {
            float b0 = p.has_bias ? load_f32(bias, base_n + 0u, p.b_dt) : 0.0f;
            float b1 = p.has_bias ? load_f32(bias, base_n + 1u, p.b_dt) : 0.0f;
            float b2 = p.has_bias ? load_f32(bias, base_n + 2u, p.b_dt) : 0.0f;
            float b3 = p.has_bias ? load_f32(bias, base_n + 3u, p.b_dt) : 0.0f;
            write_linear_out(y0, y1, y2, res_ptr, 0u, base_n + 0u, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, a0 + b0);
            write_linear_out(y0, y1, y2, res_ptr, 0u, base_n + 1u, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, a1 + b1);
            write_linear_out(y0, y1, y2, res_ptr, 0u, base_n + 2u, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, a2 + b2);
            write_linear_out(y0, y1, y2, res_ptr, 0u, base_n + 3u, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, a3 + b3);
        }
        return;
    }

    // Tail rows (1..3) or non-pow2 group_size
    for (uint r = 0u; r < 4u; ++r) {
        uint n = base_n + r;
        if (n >= p.N) break;
        device const uchar* row_ptr = qw + uint64_t(n) * p.packed_stride;
        float acc = 0.0f;
        for (uint gi = 0u; gi < p.n_g; ++gi) {
            uint c0 = gi * p.group_size;
            uint c1 = min(p.K, c0 + p.group_size);
            float s = load_scale_clamped(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
            float gd = 0.0f, gx = 0.0f;
            for (uint j = c0 + lane; j < c1; j += 32u) {
                uchar b = row_ptr[j >> 1u];
                uint nib = ((j & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
                float xv = x[j];
                gd = fma(float(nib), xv, gd);
                gx += xv;
            }
            acc = fma(s, fma(-8.0f, gx, gd), acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            float bv = p.has_bias ? load_f32(bias, n, p.b_dt) : 0.0f;
            write_linear_out(y0, y1, y2, res_ptr, 0u, n, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, acc + bv);
        }
    }
}

kernel void kiri_w4_gemv_mn(
    device const uchar* x [[buffer(0)]],
    device const uchar* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device uchar* y0 [[buffer(5)]],
    device uchar* y1 [[buffer(6)]],
    device uchar* y2 [[buffer(7)]],
    device const uchar* res_ptr [[buffer(8)]],
    constant LinearParams& p [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 4u + sg_id;
    if (n >= p.N) return;
    const uint M = p.M;

    // Fast coalesced uint2 + streaming float4 path for symmetric W4 with F32 inputs (M <= 8, K % 16 == 0, pow2 group_size):
    // 100% coalesced 256-byte weight loads across 32 lanes, zero float4 w0..w3 register bloat (~17 regs, 0 stack spills!).
    if (p.sym != 0u && p.x_dt == 0u && M <= 8u && (p.K & 15u) == 0u && (p.packed_stride & 7u) == 0u && p.g_shift > 0u) {
        const uint n_chunks = p.K >> 4u;
        const uint k_f4 = p.K >> 2u;
        const uint g_shift = p.g_shift;
        const uint n_g = p.n_g;
        device const uint2* row_u2 = (device const uint2*)(qw + uint64_t(n) * p.packed_stride);
        device const float4* x4 = (device const float4*)x;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        #define KIRI_W4_MN_ACC(IDX, ACC) \
            if (M > IDX##u) { \
                uint base = IDX##u * k_f4 + c4; \
                float4 xv = x4[base + 0u]; \
                float xs = (xv.x + xv.y) + (xv.z + xv.w); \
                float d = fma(float(pk.x & 0xFu), xv.x, fma(float((pk.x >> 4u) & 0xFu), xv.y, fma(float((pk.x >> 8u) & 0xFu), xv.z, float((pk.x >> 12u) & 0xFu) * xv.w))); \
                xv = x4[base + 1u]; \
                xs += (xv.x + xv.y) + (xv.z + xv.w); \
                d = fma(float((pk.x >> 16u) & 0xFu), xv.x, fma(float((pk.x >> 20u) & 0xFu), xv.y, fma(float((pk.x >> 24u) & 0xFu), xv.z, fma(float((pk.x >> 28u) & 0xFu), xv.w, d)))); \
                xv = x4[base + 2u]; \
                xs += (xv.x + xv.y) + (xv.z + xv.w); \
                d = fma(float(pk.y & 0xFu), xv.x, fma(float((pk.y >> 4u) & 0xFu), xv.y, fma(float((pk.y >> 8u) & 0xFu), xv.z, fma(float((pk.y >> 12u) & 0xFu), xv.w, d)))); \
                xv = x4[base + 3u]; \
                xs += (xv.x + xv.y) + (xv.z + xv.w); \
                d = fma(float((pk.y >> 16u) & 0xFu), xv.x, fma(float((pk.y >> 20u) & 0xFu), xv.y, fma(float((pk.y >> 24u) & 0xFu), xv.z, fma(float((pk.y >> 28u) & 0xFu), xv.w, d)))); \
                ACC = fma(sc, fma(-8.0f, xs, d), ACC); \
            }

        for (uint ch = lane; ch < n_chunks; ch += 32u) {
            uint gi = (ch << 4u) >> g_shift;
            float sc = load_scale_clamped(scales, uint64_t(n) * n_g + gi, p.s_dt);
            uint2 pk = row_u2[ch];
            uint c4 = ch * 4u;
            KIRI_W4_MN_ACC(0, a0);
            KIRI_W4_MN_ACC(1, a1);
            KIRI_W4_MN_ACC(2, a2);
            KIRI_W4_MN_ACC(3, a3);
            KIRI_W4_MN_ACC(4, a4);
            KIRI_W4_MN_ACC(5, a5);
            KIRI_W4_MN_ACC(6, a6);
            KIRI_W4_MN_ACC(7, a7);
        }
        #undef KIRI_W4_MN_ACC
        float bv = p.has_bias ? load_f32(bias, n, p.b_dt) : 0.0f;
        #define KIRI_W4_MN_OUT(IDX, ACC) \
            if (M > IDX##u) { \
                float v = simd_sum(ACC); \
                if (lane == 0u) write_linear_out(y0, y1, y2, res_ptr, IDX##u, n, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v + bv); \
            }
        KIRI_W4_MN_OUT(0, a0);
        KIRI_W4_MN_OUT(1, a1);
        KIRI_W4_MN_OUT(2, a2);
        KIRI_W4_MN_OUT(3, a3);
        KIRI_W4_MN_OUT(4, a4);
        KIRI_W4_MN_OUT(5, a5);
        KIRI_W4_MN_OUT(6, a6);
        KIRI_W4_MN_OUT(7, a7);
        #undef KIRI_W4_MN_OUT
        return;
    }

    device const uchar* row_ptr = qw + uint64_t(n) * p.packed_stride;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint gi = 0u; gi < p.n_g; ++gi) {
        uint c0 = gi * p.group_size;
        uint c1 = min(p.K, c0 + p.group_size);
        float s = load_scale_clamped(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
        float z = (p.sym != 0u) ? 8.0f : load_f32(zeros, uint64_t(n) * p.n_g + gi, p.z_dt);
        for (uint j = c0 + lane; j < c1; j += 32u) {
            uchar b = row_ptr[j >> 1u];
            uint nib = ((j & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            float w = (float(nib) - z) * s;
            for (uint m = 0u; m < M; ++m) {
                acc[m] = fma(w, load_f32(x, uint64_t(m) * p.K + j, p.x_dt), acc[m]);
            }
        }
    }
    float bv = p.has_bias ? load_f32(bias, n, p.b_dt) : 0.0f;
    for (uint m = 0u; m < M; ++m) {
        float v = simd_sum(acc[m]);
        if (lane == 0u) {
            write_linear_out(y0, y1, y2, res_ptr, m, n, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v + bv);
        }
    }
}

// Hardware simdgroup_float8x8 MMA GEMM specialized for M in 2..8 (speculative verify / short chunks):
// BM=8, BN=16, BK=128, 4 simdgroups/TG (128 threads: 2 along N x 2 split-K).
// 8 consecutive threads read 64 contiguous bytes (128 weights) per row = 100% coalesced 64B sectors, 4x fewer barriers!
kernel void kiri_w4_gemm_m8(
    device const uchar* x [[buffer(0)]],
    device const uchar* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device uchar* y0 [[buffer(5)]],
    device uchar* y1 [[buffer(6)]],
    device uchar* y2 [[buffer(7)]],
    device const uchar* res_ptr [[buffer(8)]],
    constant LinearParams& p [[buffer(9)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float As[8 * 128];
    threadgroup float Bs[16 * 128];

    const uint n0 = tgid_x * 16u;
    const uint sg_k = (sg_id >> 1u) * 64u;
    const uint sg_n = (sg_id & 1u) * 8u;

    simdgroup_float8x8 c_mat = simdgroup_float8x8(0.0f);

    device const float4* x4 = (device const float4*)x;
    threadgroup float4* as4 = (threadgroup float4*)As;
    const uint k_f4 = p.K >> 2u;
    const uint g_shift = p.g_shift;
    const uint n_g = p.n_g;
    const uint ln = tid >> 3u;           // 0..15 (row within BN=16)
    const uint lk = (tid & 7u) << 4u;    // 0, 16, ..., 112 (8 contiguous uint2 = 64B/row!)
    const uint gn = n0 + ln;

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        // Load As[8, 128] = 256 float4s (128 threads x 2 float4 each)
        uint k0_4 = k0 >> 2u;
        {
            uint lm0 = tid >> 5u;         // 0..3
            uint c4_0 = tid & 31u;        // 0..31
            uint gk4 = k0_4 + c4_0;
            as4[tid] = (lm0 < p.M && gk4 < k_f4) ? x4[lm0 * k_f4 + gk4] : float4(0.0f);
            uint lm1 = lm0 + 4u;          // 4..7
            as4[tid + 128u] = (lm1 < p.M && gk4 < k_f4) ? x4[lm1 * k_f4 + gk4] : float4(0.0f);
        }
        // Dequant Bs[16, 128]: 128 threads x 1 uint2 (16 nibbles) = 2048 floats!
        uint gk = k0 + lk;
        threadgroup float* bdst = Bs + ln * 128u + lk;
        if (gn < p.N && gk < p.K) {
            uint2 pk = *(device const uint2*)(qw + uint64_t(gn) * p.packed_stride + (gk >> 1u));
            uint gi = gk >> g_shift;
            float s = load_scale_clamped(scales, uint64_t(gn) * n_g + gi, p.s_dt);
            float z = (p.sym != 0u) ? 8.0f : load_f32(zeros, uint64_t(gn) * n_g + gi, p.z_dt);
            float zs = -z * s;
            bdst[0]  = fma(float( pk.x        & 0xFu), s, zs);
            bdst[1]  = fma(float((pk.x >>  4u) & 0xFu), s, zs);
            bdst[2]  = fma(float((pk.x >>  8u) & 0xFu), s, zs);
            bdst[3]  = fma(float((pk.x >> 12u) & 0xFu), s, zs);
            bdst[4]  = fma(float((pk.x >> 16u) & 0xFu), s, zs);
            bdst[5]  = fma(float((pk.x >> 20u) & 0xFu), s, zs);
            bdst[6]  = fma(float((pk.x >> 24u) & 0xFu), s, zs);
            bdst[7]  = fma(float((pk.x >> 28u) & 0xFu), s, zs);
            bdst[8]  = fma(float( pk.y        & 0xFu), s, zs);
            bdst[9]  = fma(float((pk.y >>  4u) & 0xFu), s, zs);
            bdst[10] = fma(float((pk.y >>  8u) & 0xFu), s, zs);
            bdst[11] = fma(float((pk.y >> 12u) & 0xFu), s, zs);
            bdst[12] = fma(float((pk.y >> 16u) & 0xFu), s, zs);
            bdst[13] = fma(float((pk.y >> 20u) & 0xFu), s, zs);
            bdst[14] = fma(float((pk.y >> 24u) & 0xFu), s, zs);
            bdst[15] = fma(float((pk.y >> 28u) & 0xFu), s, zs);
        } else {
            for (uint j = 0u; j < 16u; ++j) bdst[j] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = sg_k; kk < sg_k + 64u; kk += 8u) {
            simdgroup_float8x8 a_mat, b_mat;
            simdgroup_load(a_mat, As + kk, 128u, ulong2(0, 0), false);
            simdgroup_load(b_mat, Bs + sg_n * 128u + kk, 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c_mat, a_mat, b_mat, c_mat);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce the 2 split-K halves (sg_id 0/1 -> Bs[0..127], sg_id 2/3 -> Bs[128..255])
    const uint half_off = (sg_id >> 1u) * 128u;
    simdgroup_store(c_mat, Bs + half_off + sg_n, 16u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads cover all 8 * 16 = 128 output elements directly!
    uint lm = tid >> 4u;
    uint ln_out = tid & 15u;
    uint gn_out = n0 + ln_out;
    if (lm < p.M && gn_out < p.N) {
        float v = Bs[tid] + Bs[tid + 128u] + (p.has_bias ? load_f32(bias, gn_out, p.b_dt) : 0.0f);
        write_linear_out(y0, y1, y2, res_ptr, lm, gn_out, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v);
    }
}

// Hardware simdgroup_float8x8 MMA tiled GEMM: BM=16, BN=32, BK=32, 4 simdgroups/TG (128 threads)
kernel void kiri_w4_gemm_tiled(
    device const uchar* x [[buffer(0)]],
    device const uchar* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device uchar* y0 [[buffer(5)]],
    device uchar* y1 [[buffer(6)]],
    device uchar* y2 [[buffer(7)]],
    device const uchar* res_ptr [[buffer(8)]],
    constant LinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float As[16 * 32];
    threadgroup float Bs[32 * 32]; // [bn_local][bk_local], transposed on load

    const uint m0 = tgid.y * 16u;
    const uint n0 = tgid.x * 32u;
    const uint sg_m = (sg_id >> 1u) * 8u;
    const uint sg_n = (sg_id & 1u) * 16u;

    simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);

    const uint gs = (p.group_size > 0u) ? p.group_size : p.K;
    const bool fast_b = ((p.K & 7u) == 0u) && ((p.packed_stride & 3u) == 0u) && (p.g_shift > 0u) && (gs >= 8u);
    const bool fast_a = (p.x_dt == 0u) && ((p.K & 3u) == 0u);
    device const float4* x4 = (device const float4*)x;
    const uint k_f4 = p.K >> 2u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        // Load A [16, 32] (512 floats = 128 float4, 1 float4 per thread)
        if (fast_a) {
            uint lm = tid >> 3u;
            uint c4 = tid & 7u;
            uint gm = m0 + lm;
            uint gk4 = (k0 >> 2u) + c4;
            threadgroup float4* as4 = (threadgroup float4*)As;
            as4[tid] = (gm < p.M && gk4 < k_f4) ? x4[uint64_t(gm) * k_f4 + gk4] : float4(0.0f);
        } else {
            for (uint idx = tid; idx < 512u; idx += 128u) {
                uint lm = idx >> 5u;
                uint lk = idx & 31u;
                uint gm = m0 + lm;
                uint gk = k0 + lk;
                As[idx] = (gm < p.M && gk < p.K) ? load_f32(x, uint64_t(gm) * p.K + gk, p.x_dt) : 0.0f;
            }
        }
        // Dequant B [32, 32] (1024 floats = 128 uint32, 1 coalesced uint32 per thread!)
        if (fast_b) {
            uint ln = tid >> 2u;
            uint lk = (tid & 3u) << 3u;
            uint gn = n0 + ln;
            uint gk = k0 + lk;
            threadgroup float* bdst = Bs + ln * 32u + lk;
            if (gn < p.N && gk < p.K) {
                uint pk = *(device const uint*)(qw + uint64_t(gn) * p.packed_stride + (gk >> 1u));
                uint gi = gk >> p.g_shift;
                float s = load_scale_clamped(scales, uint64_t(gn) * p.n_g + gi, p.s_dt);
                float z = (p.sym != 0u) ? 8.0f : load_f32(zeros, uint64_t(gn) * p.n_g + gi, p.z_dt);
                float zs = -z * s;
                bdst[0] = fma(float( pk        & 0xFu), s, zs);
                bdst[1] = fma(float((pk >>  4u) & 0xFu), s, zs);
                bdst[2] = fma(float((pk >>  8u) & 0xFu), s, zs);
                bdst[3] = fma(float((pk >> 12u) & 0xFu), s, zs);
                bdst[4] = fma(float((pk >> 16u) & 0xFu), s, zs);
                bdst[5] = fma(float((pk >> 20u) & 0xFu), s, zs);
                bdst[6] = fma(float((pk >> 24u) & 0xFu), s, zs);
                bdst[7] = fma(float((pk >> 28u) & 0xFu), s, zs);
            } else {
                for (uint j = 0u; j < 8u; ++j) bdst[j] = 0.0f;
            }
        } else {
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                uint ln = idx >> 5u;
                uint lk = idx & 31u;
                uint gn = n0 + ln;
                uint gk = k0 + lk;
                float w = 0.0f;
                if (gn < p.N && gk < p.K) {
                    uchar b = qw[uint64_t(gn) * p.packed_stride + (gk >> 1u)];
                    uint nib = ((gk & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
                    uint gi = gk / gs;
                    float s = load_scale_clamped(scales, uint64_t(gn) * p.n_g + gi, p.s_dt);
                    float z = (p.sym != 0u) ? 8.0f : load_f32(zeros, uint64_t(gn) * p.n_g + gi, p.z_dt);
                    w = (float(nib) - z) * s;
                }
                Bs[idx] = w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a_mat, b0, b1;
            simdgroup_load(a_mat, As + sg_m * 32u + kk, 32u, ulong2(0, 0), false);
            simdgroup_load(b0, Bs + sg_n * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_load(b1, Bs + (sg_n + 8u) * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0, a_mat, b0, c0);
            simdgroup_multiply_accumulate(c1, a_mat, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse As as staging buffer for Cs[16 * 32]
    simdgroup_store(c0, As + sg_m * 32u + sg_n, 32u, ulong2(0, 0), false);
    simdgroup_store(c1, As + sg_m * 32u + sg_n + 8u, 32u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint lm = idx >> 5u;
        uint ln = idx & 31u;
        uint gm = m0 + lm;
        uint gn = n0 + ln;
        if (gm < p.M && gn < p.N) {
            float v = As[idx] + (p.has_bias ? load_f32(bias, gn, p.b_dt) : 0.0f);
            write_linear_out(y0, y1, y2, res_ptr, gm, gn, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v);
        }
    }
}

// ============================================================================
// 3. W8 Linear: M==1 (4 rows/sg), MN (2..8), Tiled MMA (M>8)
// ============================================================================

kernel void kiri_w8_gemv_m1(
    device const uchar* x [[buffer(0)]],
    device const char* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device uchar* y0 [[buffer(5)]],
    device uchar* y1 [[buffer(6)]],
    device uchar* y2 [[buffer(7)]],
    device const uchar* res_ptr [[buffer(8)]],
    constant LinearParams& p [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint base_n = (tg_id * 4u + sg_id) * 4u;
    if (base_n >= p.N) return;
    const bool full4 = (base_n + 4u <= p.N);
    const bool fast_f32 = full4 && (p.x_dt == 0u) && (p.sym != 0u) && ((p.K & 7u) == 0u) && (p.g_shift > 0u) && (p.group_size >= 8u);

    if (fast_f32) {
        const uint n_chunks = p.K >> 3u;
        const uint g_shift = p.g_shift;
        const uint n_g = p.n_g;
        device const float4* x4 = (device const float4*)x;
        device const char4* r0 = (device const char4*)(qw + uint64_t(base_n + 0u) * p.K);
        device const char4* r1 = (device const char4*)(qw + uint64_t(base_n + 1u) * p.K);
        device const char4* r2 = (device const char4*)(qw + uint64_t(base_n + 2u) * p.K);
        device const char4* r3 = (device const char4*)(qw + uint64_t(base_n + 3u) * p.K);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint ch = lane; ch < n_chunks; ch += 32u) {
            uint gi = (ch << 3u) >> g_shift;
            float4 xv0 = x4[ch * 2u + 0u];
            float4 xv1 = x4[ch * 2u + 1u];
            float s0 = load_scale_clamped(scales, (base_n + 0u) * n_g + gi, p.s_dt);
            float s1 = load_scale_clamped(scales, (base_n + 1u) * n_g + gi, p.s_dt);
            float s2 = load_scale_clamped(scales, (base_n + 2u) * n_g + gi, p.s_dt);
            float s3 = load_scale_clamped(scales, (base_n + 3u) * n_g + gi, p.s_dt);
            a0 = fma(s0, dot(float4(r0[ch * 2u]), xv0) + dot(float4(r0[ch * 2u + 1u]), xv1), a0);
            a1 = fma(s1, dot(float4(r1[ch * 2u]), xv0) + dot(float4(r1[ch * 2u + 1u]), xv1), a1);
            a2 = fma(s2, dot(float4(r2[ch * 2u]), xv0) + dot(float4(r2[ch * 2u + 1u]), xv1), a2);
            a3 = fma(s3, dot(float4(r3[ch * 2u]), xv0) + dot(float4(r3[ch * 2u + 1u]), xv1), a3);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0u) {
            float b0 = p.has_bias ? load_f32(bias, base_n + 0u, p.b_dt) : 0.0f;
            float b1 = p.has_bias ? load_f32(bias, base_n + 1u, p.b_dt) : 0.0f;
            float b2 = p.has_bias ? load_f32(bias, base_n + 2u, p.b_dt) : 0.0f;
            float b3 = p.has_bias ? load_f32(bias, base_n + 3u, p.b_dt) : 0.0f;
            write_linear_out(y0, y1, y2, res_ptr, 0u, base_n + 0u, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, a0 + b0);
            write_linear_out(y0, y1, y2, res_ptr, 0u, base_n + 1u, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, a1 + b1);
            write_linear_out(y0, y1, y2, res_ptr, 0u, base_n + 2u, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, a2 + b2);
            write_linear_out(y0, y1, y2, res_ptr, 0u, base_n + 3u, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, a3 + b3);
        }
        return;
    }

    const uint gs = (p.group_size > 0u) ? p.group_size : p.K;
    for (uint r = 0u; r < 4u; ++r) {
        uint n = base_n + r;
        if (n >= p.N) break;
        device const char* row = qw + uint64_t(n) * p.K;
        float acc = 0.0f;
        for (uint gi = 0u; gi < p.n_g; ++gi) {
            uint c0 = gi * gs;
            uint c1 = min(p.K, c0 + gs);
            float s = load_scale_clamped(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
            float z = (p.sym != 0u) ? 0.0f : load_f32(zeros, uint64_t(n) * p.n_g + gi, p.z_dt);
            float gd = 0.0f, gx = 0.0f;
            for (uint j = c0 + lane; j < c1; j += 32u) {
                float xv = load_f32(x, j, p.x_dt);
                gd = fma(float(row[j]), xv, gd);
                if (p.sym == 0u) gx += xv;
            }
            acc = fma(s, (p.sym != 0u) ? gd : fma(-z, gx, gd), acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            float bv = p.has_bias ? load_f32(bias, n, p.b_dt) : 0.0f;
            write_linear_out(y0, y1, y2, res_ptr, 0u, n, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, acc + bv);
        }
    }
}

kernel void kiri_w8_gemv_mn(
    device const uchar* x [[buffer(0)]],
    device const char* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device uchar* y0 [[buffer(5)]],
    device uchar* y1 [[buffer(6)]],
    device uchar* y2 [[buffer(7)]],
    device const uchar* res_ptr [[buffer(8)]],
    constant LinearParams& p [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 4u + sg_id;
    if (n >= p.N) return;
    device const char* row = qw + uint64_t(n) * p.K;
    const uint gs = (p.group_size > 0u) ? p.group_size : p.K;
    const uint M = p.M;
    // For short symmetric projections a quad can consume a row. Keep the
    // four FP32 partial sums independent, as in the NEON panel kernel, and
    // apply the common scale once after the pairwise reduction.
    if (p.sym && p.n_g == 1u && p.x_dt == 0u && M >= 4u && p.K <= 128u && (p.K & 3u) == 0u) {
        const uint m = lane >> 2u;
        const uint col = lane & 3u;
        float v = 0.0f;
        if (m < M) {
            device const float* input = (device const float*)x + m * p.K;
            for (uint k = col; k < p.K; k += 4u) v = fma(float(row[k]), input[k], v);
        }
        v += simd_shuffle_xor(v, ushort(1));
        v += simd_shuffle_xor(v, ushort(2));
        if (col == 0u && m < M) {
            float scale = load_scale_clamped(scales, n, p.s_dt);
            float bv = p.has_bias ? load_f32(bias, n, p.b_dt) : 0.0f;
            write_linear_out(y0, y1, y2, res_ptr, m, n, p.N0, p.N1, p.N, p.out_dt, p.res_dt,
                             p.fused_act, p.fused_res, p.res_alpha, fma(v, scale, bv));
        }
        return;
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint gi = 0u; gi < p.n_g; ++gi) {
        uint c0 = gi * gs;
        uint c1 = min(p.K, c0 + gs);
        float s = load_scale_clamped(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
        float z = (p.sym != 0u) ? 0.0f : load_f32(zeros, uint64_t(n) * p.n_g + gi, p.z_dt);
        for (uint j = c0 + lane; j < c1; j += 32u) {
            float w = (float(row[j]) - z) * s;
            for (uint m = 0u; m < M; ++m) {
                acc[m] = fma(w, load_f32(x, uint64_t(m) * p.K + j, p.x_dt), acc[m]);
            }
        }
    }
    float bv = p.has_bias ? load_f32(bias, n, p.b_dt) : 0.0f;
    for (uint m = 0u; m < M; ++m) {
        float v = simd_sum(acc[m]);
        if (lane == 0u) {
            write_linear_out(y0, y1, y2, res_ptr, m, n, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v + bv);
        }
    }
}

kernel void kiri_w8_gemm_tiled(
    device const uchar* x [[buffer(0)]],
    device const char* qw [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeros [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device uchar* y0 [[buffer(5)]],
    device uchar* y1 [[buffer(6)]],
    device uchar* y2 [[buffer(7)]],
    device const uchar* res_ptr [[buffer(8)]],
    constant LinearParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float As[16 * 32];
    threadgroup float Bs[32 * 32];
    const uint m0 = tgid.y * 16u;
    const uint n0 = tgid.x * 32u;
    const uint sg_m = (sg_id >> 1u) * 8u;
    const uint sg_n = (sg_id & 1u) * 16u;
    simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);
    const uint gs = (p.group_size > 0u) ? p.group_size : p.K;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint lm = idx >> 5u, lk = idx & 31u;
            uint gm = m0 + lm, gk = k0 + lk;
            As[idx] = (gm < p.M && gk < p.K) ? load_f32(x, uint64_t(gm) * p.K + gk, p.x_dt) : 0.0f;
        }
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint ln = idx >> 5u, lk = idx & 31u;
            uint gn = n0 + ln, gk = k0 + lk;
            float w = 0.0f;
            if (gn < p.N && gk < p.K) {
                uint gi = gk / gs;
                float s = load_scale_clamped(scales, uint64_t(gn) * p.n_g + gi, p.s_dt);
                float z = (p.sym != 0u) ? 0.0f : load_f32(zeros, uint64_t(gn) * p.n_g + gi, p.z_dt);
                w = (float(qw[uint64_t(gn) * p.K + gk]) - z) * s;
            }
            Bs[idx] = w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a_mat, b0, b1;
            simdgroup_load(a_mat, As + sg_m * 32u + kk, 32u, ulong2(0, 0), false);
            simdgroup_load(b0, Bs + sg_n * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_load(b1, Bs + (sg_n + 8u) * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0, a_mat, b0, c0);
            simdgroup_multiply_accumulate(c1, a_mat, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c0, As + sg_m * 32u + sg_n, 32u, ulong2(0, 0), false);
    simdgroup_store(c1, As + sg_m * 32u + sg_n + 8u, 32u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint lm = idx >> 5u, ln = idx & 31u;
        uint gm = m0 + lm, gn = n0 + ln;
        if (gm < p.M && gn < p.N) {
            float v = As[idx] + (p.has_bias ? load_f32(bias, gn, p.b_dt) : 0.0f);
            write_linear_out(y0, y1, y2, res_ptr, gm, gn, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v);
        }
    }
}

// ============================================================================
// 4. Dense Linear (F32 / F16 / BF16 weights)
// ============================================================================

kernel void kiri_dense_gemv_m1(
    device const uchar* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* bias [[buffer(2)]],
    device uchar* y [[buffer(3)]],
    device const uchar* res_ptr [[buffer(4)]],
    constant LinearParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 4u + sg_id;
    if (n >= p.N) return;
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc = fma(load_f32(x, k, p.x_dt), load_f32(w, uint64_t(n) * p.K + k, p.s_dt), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        float v = acc + (p.has_bias ? load_f32(bias, n, p.b_dt) : 0.0f);
        if (p.fused_act != 0u) v = apply_act(v, p.fused_act);
        if (p.fused_res != 0u) v = fma(p.res_alpha, v, load_f32(res_ptr, n, p.res_dt));
        store_f32(y, n, p.out_dt, v);
    }
}

kernel void kiri_dense_gemm_tiled(
    device const uchar* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* bias [[buffer(2)]],
    device uchar* y [[buffer(3)]],
    device const uchar* res_ptr [[buffer(4)]],
    constant LinearParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float As[16 * 32];
    threadgroup float Bs[32 * 32];
    const uint m0 = tgid.y * 16u;
    const uint n0 = tgid.x * 32u;
    const uint sg_m = (sg_id >> 1u) * 8u;
    const uint sg_n = (sg_id & 1u) * 16u;
    simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint lm = idx >> 5u, lk = idx & 31u;
            uint gm = m0 + lm, gk = k0 + lk;
            As[idx] = (gm < p.M && gk < p.K) ? load_f32(x, uint64_t(gm) * p.K + gk, p.x_dt) : 0.0f;
        }
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint ln = idx >> 5u, lk = idx & 31u;
            uint gn = n0 + ln, gk = k0 + lk;
            Bs[idx] = (gn < p.N && gk < p.K) ? load_f32(w, uint64_t(gn) * p.K + gk, p.s_dt) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a_mat, b0, b1;
            simdgroup_load(a_mat, As + sg_m * 32u + kk, 32u, ulong2(0, 0), false);
            simdgroup_load(b0, Bs + sg_n * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_load(b1, Bs + (sg_n + 8u) * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0, a_mat, b0, c0);
            simdgroup_multiply_accumulate(c1, a_mat, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c0, As + sg_m * 32u + sg_n, 32u, ulong2(0, 0), false);
    simdgroup_store(c1, As + sg_m * 32u + sg_n + 8u, 32u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint lm = idx >> 5u, ln = idx & 31u;
        uint gm = m0 + lm, gn = n0 + ln;
        if (gm < p.M && gn < p.N) {
            float v = As[idx] + (p.has_bias ? load_f32(bias, gn, p.b_dt) : 0.0f);
            uint64_t oidx = uint64_t(gm) * p.N + gn;
            if (p.fused_act != 0u) v = apply_act(v, p.fused_act);
            if (p.fused_res != 0u) v = fma(p.res_alpha, v, load_f32(res_ptr, oidx, p.res_dt));
            store_f32(y, oidx, p.out_dt, v);
        }
    }
}

// ============================================================================
// 5. E8 Lattice Linear (k=2..4 LUT, k=5..6 zero-LUT ALU) & Shared FWHT
// ============================================================================

constant float KIRI_E8_A_TIE_ROT_K5[8] = {
       2.0f / 4194304.0f,    -4.0f / 4194304.0f,
      18.0f / 4194304.0f,   -36.0f / 4194304.0f,
     162.0f / 4194304.0f,  -324.0f / 4194304.0f,
    1458.0f / 4194304.0f, -2916.0f / 4194304.0f
};

constant float KIRI_E8_A_TIE_ROT_K6[8] = {
       3.0f / 4194304.0f,    -1.0f / 4194304.0f,
      27.0f / 4194304.0f,    -9.0f / 4194304.0f,
     243.0f / 4194304.0f,   -81.0f / 4194304.0f,
    2187.0f / 4194304.0f,  -729.0f / 4194304.0f
};

inline int floor_div32_m(int num, thread int& rem_out) {
    int rem = num & 31;
    rem_out = rem;
    return (num - rem) / 32;
}

inline void cvp_d8_split_m(const thread int iy[8], const thread float fy[8], thread int z[8]) {
    int r[8];
    int parity = 0;
    for (int i = 0; i < 8; ++i) {
        r[i] = int(rint(fy[i]));
        parity ^= ((iy[i] + r[i]) & 1);
    }
    float best_a = -1.0f;
    int best_i = 0;
    int best_step = 1;
    for (int i = 0; i < 8; ++i) {
        float diff = fy[i] - float(r[i]);
        float ad = fabs(diff);
        if (ad > best_a) {
            best_a = ad;
            best_i = i;
            best_step = (diff >= 0.0f) ? 1 : -1;
        }
    }
    if (parity != 0) r[best_i] += best_step;
    for (int i = 0; i < 8; ++i) z[i] = r[i];
}

inline void decode_e8_k5_u4_m(uint code, thread float4& lo, thread float4& hi) {
    const int d0 = int( code        & 3u);
    const int d1 = int((code >>  2) & 3u);
    const int d2 = int((code >>  4) & 3u);
    const int d3 = int((code >>  6) & 3u);
    const int d4 = int((code >>  8) & 7u);
    const int d5 = int((code >> 11) & 7u);
    const int d6 = int((code >> 14) & 7u);
    const int d7 = int((code >> 17) & 7u);

    const int x4[8] = {
        2 * (-2*d1 + d6) + 1,
        2 * ( 4*d0 + 2*d1 - 4*d2 - 2*d3 + d6) + 1,
        2 * ( 2*d1 + 2*d2 + 2*d3 + d6) + 1,
        2 * (-2*d1 + 2*d2 - 4*d3 + 8*d4 - 6*d5 - 3*d6 - 2*d7) + 1,
        2 * (-2*d2 + 4*d3 - 10*d4 + 6*d5 + 5*d6 + 2*d7) + 1,
        2 * ( 2*d2 - 2*d3 + 6*d4 - 2*d5 + d6) + 1,
        2 * ( 2*d3 - 4*d4 + 2*d5 + d6) + 1,
        2 * ( d6) + 1
    };

    int iy[8];
    float fy[8], fyh[8];
    for (int p = 0; p < 4; ++p) {
        int a = x4[2 * p], b = x4[2 * p + 1];
        int rem0, rem1;
        iy[2 * p]     = floor_div32_m(-a + b, rem0);
        iy[2 * p + 1] = floor_div32_m(-a - b, rem1);
        fy[2 * p]     = float(rem0) * (1.0f / 32.0f) - KIRI_E8_A_TIE_ROT_K5[2 * p];
        fy[2 * p + 1] = float(rem1) * (1.0f / 32.0f) - KIRI_E8_A_TIE_ROT_K5[2 * p + 1];
        fyh[2 * p]     = fy[2 * p] - 0.5f;
        fyh[2 * p + 1] = fy[2 * p + 1] - 0.5f;
    }

    int z0[8], z1r[8];
    cvp_d8_split_m(iy, fy, z0);
    cvp_d8_split_m(iy, fyh, z1r);

    float d_diff = 0.0f;
    for (int i = 0; i < 8; ++i) {
        float e0 = fy[i] - float(z0[i]);
        float e1 = fy[i] - (float(z1r[i]) + 0.5f);
        d_diff = fma(e0 - e1, e0 + e1, d_diff);
    }
    bool pick0 = (d_diff <= 0.0f);

    int q2[8];
    for (int i = 0; i < 8; ++i) q2[i] = pick0 ? (2 * (iy[i] + z0[i])) : (2 * (iy[i] + z1r[i]) + 1);

    float u[8];
    for (int p = 0; p < 4; ++p) {
        int q0 = q2[2 * p], q1 = q2[2 * p + 1];
        u[2 * p]     = float(x4[2 * p]     + 8 * (q0 + q1)) * 0.25f;
        u[2 * p + 1] = float(x4[2 * p + 1] - 8 * (q0 - q1)) * 0.25f;
    }
    lo = float4(u[0], u[1], u[2], u[3]);
    hi = float4(u[4], u[5], u[6], u[7]);
}

inline void decode_e8_k6_u4_m(uint code, thread float4& lo, thread float4& hi) {
    const int d0 = int( code        & 7u);
    const int d1 = int((code >>  3) & 7u);
    const int d2 = int((code >>  6) & 7u);
    const int d3 = int((code >>  9) & 7u);
    const int d4 = int((code >> 12) & 7u);
    const int d5 = int((code >> 15) & 7u);
    const int d6 = int((code >> 18) & 7u);
    const int d7 = int((code >> 21) & 7u);

    const int x4[8] = {
        2 * ( 4*d0 - 2*d1 + d7) + 1,
        2 * ( 2*d1 - 2*d2 + d7) + 1,
        2 * ( 2*d2 - 2*d3 + d7) + 1,
        2 * ( 2*d3 - 2*d4 + d7) + 1,
        2 * ( 2*d4 - 2*d5 + d7) + 1,
        2 * ( 2*d5 - 2*d6 + d7) + 1,
        2 * ( 2*d6 + d7) + 1,
        2 * ( d7) + 1
    };

    int iy[8];
    float fy[8], fyh[8];
    for (int p = 0; p < 4; ++p) {
        int a = x4[2 * p], b = x4[2 * p + 1];
        int rem0, rem1;
        iy[2 * p]     = floor_div32_m( b, rem0);
        iy[2 * p + 1] = floor_div32_m(-a, rem1);
        fy[2 * p]     = float(rem0) * (1.0f / 32.0f) - KIRI_E8_A_TIE_ROT_K6[2 * p];
        fy[2 * p + 1] = float(rem1) * (1.0f / 32.0f) - KIRI_E8_A_TIE_ROT_K6[2 * p + 1];
        fyh[2 * p]     = fy[2 * p] - 0.5f;
        fyh[2 * p + 1] = fy[2 * p + 1] - 0.5f;
    }

    int z0[8], z1r[8];
    cvp_d8_split_m(iy, fy, z0);
    cvp_d8_split_m(iy, fyh, z1r);

    float d_diff = 0.0f;
    for (int i = 0; i < 8; ++i) {
        float e0 = fy[i] - float(z0[i]);
        float e1 = fy[i] - (float(z1r[i]) + 0.5f);
        d_diff = fma(e0 - e1, e0 + e1, d_diff);
    }
    bool pick0 = (d_diff <= 0.0f);

    int q2[8];
    for (int i = 0; i < 8; ++i) q2[i] = pick0 ? (2 * (iy[i] + z0[i])) : (2 * (iy[i] + z1r[i]) + 1);

    float u[8];
    for (int p = 0; p < 4; ++p) {
        int q0 = q2[2 * p], q1 = q2[2 * p + 1];
        u[2 * p]     = float(x4[2 * p]     + 16 * q1) * 0.25f;
        u[2 * p + 1] = float(x4[2 * p + 1] - 16 * q0) * 0.25f;
    }
    lo = float4(u[0], u[1], u[2], u[3]);
    hi = float4(u[4], u[5], u[6], u[7]);
}

inline uint unpack_e8_code(device const uchar* row_ptr, uint b, uint k_level) {
    if (k_level == 4u) {
        return uint(((device const ushort*)row_ptr)[b]);
    } else if (k_level == 2u) {
        return uint(row_ptr[b]);
    } else if (k_level == 3u) {
        uint off = (b >> 1u) * 3u;
        if ((b & 1u) == 0u) {
            return uint(row_ptr[off]) | (uint(row_ptr[off + 1u] & 0x0Fu) << 8u);
        }
        return (uint(row_ptr[off + 1u]) >> 4u) | (uint(row_ptr[off + 2u]) << 4u);
    } else if (k_level == 5u) {
        uint off = (b >> 1u) * 5u;
        if ((b & 1u) == 0u) {
            return uint(row_ptr[off]) | (uint(row_ptr[off + 1u]) << 8u) | (uint(row_ptr[off + 2u] & 0x0Fu) << 16u);
        }
        return (uint(row_ptr[off + 2u]) >> 4u) | (uint(row_ptr[off + 3u]) << 4u) | (uint(row_ptr[off + 4u]) << 12u);
    } else { // k_level == 6u
        uint off = b * 3u;
        return uint(row_ptr[off]) | (uint(row_ptr[off + 1u]) << 8u) | (uint(row_ptr[off + 2u]) << 16u);
    }
}

inline void decode_e8_vec(uint code, uint k_level, device const float4* lut_f4, thread float4& lo, thread float4& hi) {
    if (k_level <= 4u) {
        lo = lut_f4[code * 2u];
        hi = lut_f4[code * 2u + 1u];
    } else if (k_level == 5u) {
        decode_e8_k5_u4_m(code, lo, hi);
    } else {
        decode_e8_k6_u4_m(code, lo, hi);
    }
}

inline float load_e8_scale(
    device const uchar* scales, uint64_t idx, uint s_dt,
    device const uchar* scale_row, uint64_t row, uint sr_dt, uint has_scale_row
) {
    if (has_scale_row != 0u && s_dt == 4u) {
        float rmax = load_scale_clamped(scale_row, row, sr_dt);
        return rmax * (float(scales[idx]) * (1.0f / 255.0f));
    }
    return load_scale_clamped(scales, idx, s_dt);
}

struct E8Params {
    uint M;
    uint N;
    uint K;
    uint B_blk;
    uint k_level;
    uint g_blk;
    uint n_g;
    uint row_bytes;
    uint x_dt;
    uint s_dt;
    uint b_dt;
    uint out_dt;
    uint res_dt;
    uint has_bias;
    uint fused_act;
    uint fused_res;
    float res_alpha;
    uint sr_dt;
    uint has_scale_row;
};

kernel void kiri_e8_gemv_m1(
    device const uchar* x [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* bias [[buffer(3)]],
    device const float4* lut_f4 [[buffer(4)]],
    device uchar* y [[buffer(5)]],
    device const uchar* res_ptr [[buffer(6)]],
    device const uchar* scale_row [[buffer(7)]],
    constant E8Params& p [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 4u + sg_id;
    if (n >= p.N) return;
    device const uchar* row_ptr = codes + uint64_t(n) * p.row_bytes;
    float acc = 0.0f;
    for (uint b = lane; b < p.B_blk; b += 32u) {
        uint code = unpack_e8_code(row_ptr, b, p.k_level);
        uint gi = b / p.g_blk;
        float s = load_e8_scale(scales, uint64_t(n) * p.n_g + gi, p.s_dt, scale_row, n, p.sr_dt, p.has_scale_row);
        float4 lo, hi;
        decode_e8_vec(code, p.k_level, lut_f4, lo, hi);
        uint k = b * 8u;
        float4 x0 = float4(load_f32(x, k + 0u, p.x_dt), load_f32(x, k + 1u, p.x_dt), load_f32(x, k + 2u, p.x_dt), load_f32(x, k + 3u, p.x_dt));
        float4 x1 = float4(load_f32(x, k + 4u, p.x_dt), load_f32(x, k + 5u, p.x_dt), load_f32(x, k + 6u, p.x_dt), load_f32(x, k + 7u, p.x_dt));
        acc = fma(s, dot(lo, x0) + dot(hi, x1), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        float v = acc + (p.has_bias ? load_f32(bias, n, p.b_dt) : 0.0f);
        if (p.fused_act != 0u) v = apply_act(v, p.fused_act);
        if (p.fused_res != 0u) v = fma(p.res_alpha, v, load_f32(res_ptr, n, p.res_dt));
        store_f32(y, n, p.out_dt, v);
    }
}

kernel void kiri_e8_gemm_tiled(
    device const uchar* x [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* bias [[buffer(3)]],
    device const float4* lut_f4 [[buffer(4)]],
    device uchar* y [[buffer(5)]],
    device const uchar* res_ptr [[buffer(6)]],
    device const uchar* scale_row [[buffer(7)]],
    constant E8Params& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float As[16 * 32];
    threadgroup float Bs[32 * 32];
    const uint m0 = tgid.y * 16u;
    const uint n0 = tgid.x * 32u;
    const uint sg_m = (sg_id >> 1u) * 8u;
    const uint sg_n = (sg_id & 1u) * 16u;
    simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint lm = idx >> 5u, lk = idx & 31u;
            uint gm = m0 + lm, gk = k0 + lk;
            As[idx] = (gm < p.M && gk < p.K) ? load_f32(x, uint64_t(gm) * p.K + gk, p.x_dt) : 0.0f;
        }
        // 32 rows * 4 blocks = 128 E8 blocks -> 1 block per thread!
        {
            uint ln = tid >> 2u;
            uint lb = tid & 3u;
            uint gn = n0 + ln;
            uint gb = (k0 >> 3u) + lb;
            float4 lo = float4(0.0f), hi = float4(0.0f);
            if (gn < p.N && gb < p.B_blk) {
                device const uchar* row_ptr = codes + uint64_t(gn) * p.row_bytes;
                uint code = unpack_e8_code(row_ptr, gb, p.k_level);
                uint gi = gb / p.g_blk;
                float s = load_e8_scale(scales, uint64_t(gn) * p.n_g + gi, p.s_dt, scale_row, gn, p.sr_dt, p.has_scale_row);
                decode_e8_vec(code, p.k_level, lut_f4, lo, hi);
                lo *= s;
                hi *= s;
            }
            uint off = ln * 32u + lb * 8u;
            Bs[off + 0u] = lo.x; Bs[off + 1u] = lo.y; Bs[off + 2u] = lo.z; Bs[off + 3u] = lo.w;
            Bs[off + 4u] = hi.x; Bs[off + 5u] = hi.y; Bs[off + 6u] = hi.z; Bs[off + 7u] = hi.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a_mat, b0, b1;
            simdgroup_load(a_mat, As + sg_m * 32u + kk, 32u, ulong2(0, 0), false);
            simdgroup_load(b0, Bs + sg_n * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_load(b1, Bs + (sg_n + 8u) * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0, a_mat, b0, c0);
            simdgroup_multiply_accumulate(c1, a_mat, b1, c1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c0, As + sg_m * 32u + sg_n, 32u, ulong2(0, 0), false);
    simdgroup_store(c1, As + sg_m * 32u + sg_n + 8u, 32u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint lm = idx >> 5u, ln = idx & 31u;
        uint gm = m0 + lm, gn = n0 + ln;
        if (gm < p.M && gn < p.N) {
            float v = As[idx] + (p.has_bias ? load_f32(bias, gn, p.b_dt) : 0.0f);
            uint64_t oidx = uint64_t(gm) * p.N + gn;
            if (p.fused_act != 0u) v = apply_act(v, p.fused_act);
            if (p.fused_res != 0u) v = fma(p.res_alpha, v, load_f32(res_ptr, oidx, p.res_dt));
            store_f32(y, oidx, p.out_dt, v);
        }
    }
}

struct FwhtParams {
    uint M, K, blk, x_dt, y_dt, has_signs, inverse;
};

kernel void kiri_shared_fwht(
    device const uchar* x [[buffer(0)]],
    device const char* signs [[buffer(1)]],
    device uchar* y [[buffer(2)]],
    constant FwhtParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]],
    uint simd_sz [[threads_per_simdgroup]])
{
    threadgroup float buf[1024];
    const uint blk = p.blk;
    const uint n_blks_per_row = p.K / blk;
    const uint total_blks = p.M * n_blks_per_row;
    if (tgid >= total_blks) return;
    const uint row = tgid / n_blks_per_row;
    const uint b_col = (tgid % n_blks_per_row) * blk;
    const uint64_t base = uint64_t(row) * p.K + b_col;
    const float inv_sqrt = rsqrt(float(blk));

    for (uint i = tid; i < blk; i += tg_sz) {
        float v = load_f32(x, base + i, p.x_dt);
        if (p.has_signs != 0u && p.inverse == 0u) {
            v *= float(signs[b_col + i]);
        }
        // All blocks are powers of two. The first butterflies stay in
        // registers and never cross the active lanes of a simdgroup.
        for (uint h = 1u; h < min(blk, simd_sz); h <<= 1u) {
            float peer = simd_shuffle_xor(v, ushort(h));
            v = (i & h) ? peer - v : v + peer;
        }
        buf[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint h = simd_sz; h < blk; h <<= 1u) {
        for (uint pair = tid; pair < (blk >> 1u); pair += tg_sz) {
            uint j = pair + (pair & ~(h - 1u));
            float a = buf[j];
            float b = buf[j + h];
            buf[j] = a + b;
            buf[j + h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = tid; i < blk; i += tg_sz) {
        float v = buf[i] * inv_sqrt;
        if (p.has_signs != 0u && p.inverse != 0u) {
            v *= float(signs[b_col + i]);
        }
        store_f32(y, base + i, p.y_dt, v);
    }
}

// ============================================================================
// 6. Embedding (F32/F16/BF16/I8+scales/U8(W4)+scales)
// ============================================================================

struct EmbedParams {
    uint M;
    uint V;
    uint D;
    uint idx_dt;
    uint w_dt;
    uint s_dt;
    uint out_dt;
    uint group_size;
    uint n_g;
    uint has_scales;
    uint map_size, zipf_cold, zipf_scatter;
};

// A Zipf map stores the hot row or the complement of the cold row. When
// scattering into a shared output, leave the other partition's rows intact.
inline long embedding_row(device const uchar* indices, device const int* row_map,
                          uint m, uint idx_dt, uint map_size, uint zipf_cold) {
    long token = idx_dt == 6u ? ((device const long*)indices)[m] : long(((device const int*)indices)[m]);
    if (map_size == 0u) return token;
    uint i = token < 0 ? 0u : (token >= long(map_size) ? map_size - 1u : uint(token));
    int row = row_map[i];
    return zipf_cold ? long(~row) : long(row);
}

kernel void kiri_embedding(
    device const uchar* indices [[buffer(0)]],
    device const uchar* weight [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device uchar* out [[buffer(3)]],
    constant EmbedParams& p [[buffer(4)]],
    device const int* row_map [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint m = gid.y;
    if (d >= p.D || m >= p.M) return;
    long idx = embedding_row(indices, row_map, m, p.idx_dt, p.map_size, p.zipf_cold);
    if (idx < 0 || uint64_t(idx) >= uint64_t(p.V)) {
        if (p.zipf_scatter) return;
        store_f32(out, uint64_t(m) * p.D + d, p.out_dt, 0.0f);
        return;
    }
    uint64_t urow = uint64_t(idx);
    float val = 0.0f;
    if (p.w_dt == 4u && p.has_scales != 0u) {
        uint64_t k_packed = (uint64_t(p.D) + 1ul) >> 1u;
        uchar byte = weight[urow * k_packed + (d >> 1u)];
        int q = int(((d & 1u) == 0u) ? (byte & 0xFu) : ((byte >> 4u) & 0xFu)) - 8;
        uint gs = (p.group_size > 0u) ? p.group_size : p.D;
        uint gi = min(p.n_g - 1u, d / gs);
        float sc = load_f32(scales, urow * p.n_g + gi, p.s_dt);
        val = float(q) * sc;
    } else if (p.w_dt == 3u && p.has_scales != 0u) {
        int q = int(((device const char*)weight)[urow * p.D + d]);
        uint gs = (p.group_size > 0u) ? p.group_size : p.D;
        uint gi = min(p.n_g - 1u, d / gs);
        float sc = load_f32(scales, urow * p.n_g + gi, p.s_dt);
        val = float(q) * sc;
    } else {
        val = load_f32(weight, urow * p.D + d, p.w_dt);
    }
    store_f32(out, uint64_t(m) * p.D + d, p.out_dt, val);
}

// ============================================================================
// 7. RMSNorm, Fused Residual+RMSNorm, LayerNorm, Softmax
// ============================================================================

struct NormParams {
    uint M;
    uint D;
    float eps;
    uint x_dt;
    uint w_dt;
    uint b_dt;
    uint y_dt;
    uint has_w;
    uint has_b;
};

kernel void kiri_rms_norm(
    device const uchar* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device uchar* y [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_sz [[threads_per_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float smem[8];
    uint64_t base = uint64_t(m) * p.D;
    float sq = 0.0f;
    for (uint i = tid; i < p.D; i += tg_sz) {
        float v = load_f32(x, base + i, p.x_dt);
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_sz + 31u) >> 5u;
    float tot = (lane < n_sg) ? smem[lane] : 0.0f;
    tot = simd_sum(tot);
    if (sg_id == 0u && lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = smem[0];
    for (uint i = tid; i < p.D; i += tg_sz) {
        float v = load_f32(x, base + i, p.x_dt) * inv_rms;
        if (p.has_w != 0u) v *= load_f32(w, i, p.w_dt);
        store_f32(y, base + i, p.y_dt, v);
    }
}

kernel void kiri_fused_residual_rms_norm(
    device const uchar* a [[buffer(0)]],
    device const uchar* b [[buffer(1)]],
    device const uchar* w [[buffer(2)]],
    device uchar* sum_out [[buffer(3)]],
    device uchar* y [[buffer(4)]],
    constant NormParams& p [[buffer(5)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_sz [[threads_per_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float smem[8];
    uint64_t base = uint64_t(m) * p.D;
    float sq = 0.0f;
    for (uint i = tid; i < p.D; i += tg_sz) {
        float s = load_f32(a, base + i, p.x_dt) + load_f32(b, base + i, p.x_dt);
        store_f32(sum_out, base + i, p.y_dt, s);
        sq = fma(s, s, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_sz + 31u) >> 5u;
    float tot = (lane < n_sg) ? smem[lane] : 0.0f;
    tot = simd_sum(tot);
    if (sg_id == 0u && lane == 0u) smem[0] = rsqrt(tot / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = smem[0];
    for (uint i = tid; i < p.D; i += tg_sz) {
        float v = load_f32(sum_out, base + i, p.y_dt) * inv_rms;
        if (p.has_w != 0u) v *= load_f32(w, i, p.w_dt);
        store_f32(y, base + i, p.y_dt, v);
    }
}

kernel void kiri_layer_norm(
    device const uchar* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* b [[buffer(2)]],
    device uchar* y [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg_sz [[threads_per_threadgroup]])
{
    if (m >= p.M) return;
    threadgroup float smem[8];
    uint64_t base = uint64_t(m) * p.D;
    uint n_sg = (tg_sz + 31u) >> 5u;
    float s = 0.0f;
    for (uint i = tid; i < p.D; i += tg_sz) s += load_f32(x, base + i, p.x_dt);
    s = simd_sum(s);
    if (lane == 0u) smem[sg_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = simd_sum((lane < n_sg) ? smem[lane] : 0.0f) / float(p.D);
    if (sg_id == 0u && lane == 0u) smem[0] = mean;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mean = smem[0];

    float sq = 0.0f;
    for (uint i = tid; i < p.D; i += tg_sz) {
        float d = load_f32(x, base + i, p.x_dt) - mean;
        sq = fma(d, d, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) smem[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = rsqrt(simd_sum((lane < n_sg) ? smem[lane] : 0.0f) / float(p.D) + p.eps);
    if (sg_id == 0u && lane == 0u) smem[0] = inv_std;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    inv_std = smem[0];

    for (uint i = tid; i < p.D; i += tg_sz) {
        float v = (load_f32(x, base + i, p.x_dt) - mean) * inv_std;
        if (p.has_w != 0u) v *= load_f32(w, i, p.w_dt);
        if (p.has_b != 0u) v += load_f32(b, i, p.b_dt);
        store_f32(y, base + i, p.y_dt, v);
    }
}

// ============================================================================
// 8. Elementwise: Fused SwiGLU, Unary/Cast, Binary (contiguous + broadcast)
// ============================================================================

kernel void kiri_fused_swiglu(
    device const uchar* g [[buffer(0)]],
    device const uchar* u [[buffer(1)]],
    device uchar* y [[buffer(2)]],
    constant uint64_t& n [[buffer(3)]],
    constant uint& dt [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t i = uint64_t(gid);
    if (i >= n) return;
    if (dt == 0u) {
        float gv = ((device const float*)g)[i];
        float uv = ((device const float*)u)[i];
        ((device float*)y)[i] = (gv / (1.0f + exp(-gv))) * uv;
    } else {
        float gv = load_f32(g, i, dt);
        float uv = load_f32(u, i, dt);
        store_f32(y, i, dt, (gv / (1.0f + exp(-gv))) * uv);
    }
}

struct UnaryParams {
    uint64_t n;
    uint opcode; // 0=Cast,1=Silu,2=Gelu,3=GeluTanh,4=Relu,5=Sigmoid,6=Tanh,7=Neg,8=Exp,9=Log,10=Sqrt,11=Sin,12=Cos,13=Scale
    uint x_dt;
    uint y_dt;
    float alpha;
    float beta;
};

kernel void kiri_unary_op(
    device const uchar* x [[buffer(0)]],
    device uchar* y [[buffer(1)]],
    constant UnaryParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t i = uint64_t(gid);
    if (i >= p.n) return;
    float v = load_f32(x, i, p.x_dt);
    float o = v;
    switch (p.opcode) {
        case 0u:  o = v; break;
        case 1u:  o = v / (1.0f + exp(-v)); break;
        case 2u:  o = 0.5f * v * (1.0f + fast_erf(v * 0.7071067811865475244f)); break;
        case 3u:  o = 0.5f * v * (1.0f + tanh(0.7978845608028654f * (v + 0.044715f * v * v * v))); break;
        case 4u:  o = max(v, 0.0f); break;
        case 5u:  o = 1.0f / (1.0f + exp(-v)); break;
        case 6u:  o = tanh(v); break;
        case 7u:  o = -v; break;
        case 8u:  o = exp(v); break;
        case 9u:  o = log(v); break;
        case 10u: o = sqrt(v); break;
        case 11u: o = sin(v); break;
        case 12u: o = cos(v); break;
        case 13u: o = fma(v, p.alpha, p.beta); break;
        default: break;
    }
    store_f32(y, i, p.y_dt, o);
}

struct BinaryParams {
    uint64_t n;
    uint opcode; // 0=Add,1=Sub,2=Mul,3=Div,4=ResAdd
    uint a_dt;
    uint b_dt;
    uint y_dt;
    float alpha;
    uint ndim; // 0 = non-broadcast contiguous
    uint pad0;
    long strides_a[8];
    long strides_b[8];
    long out_strides[8];
};

kernel void kiri_binary_op(
    device const uchar* a [[buffer(0)]],
    device const uchar* b [[buffer(1)]],
    device uchar* y [[buffer(2)]],
    constant BinaryParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t i = uint64_t(gid);
    if (i >= p.n) return;
    float av, bv;
    if (p.ndim == 0u) {
        av = load_f32(a, i, p.a_dt);
        bv = load_f32(b, i, p.b_dt);
    } else {
        long rem = long(i);
        long oa = 0, ob = 0;
        for (uint d = 0u; d < p.ndim; ++d) {
            long c = rem / p.out_strides[d];
            rem %= p.out_strides[d];
            oa += c * p.strides_a[d];
            ob += c * p.strides_b[d];
        }
        av = load_f32(a, uint64_t(oa), p.a_dt);
        bv = load_f32(b, uint64_t(ob), p.b_dt);
    }
    float o = av + bv;
    if (p.opcode == 1u) o = av - bv;
    else if (p.opcode == 2u) o = av * bv;
    else if (p.opcode == 3u) o = av / bv;
    else if (p.opcode == 4u) o = fma(p.alpha, bv, av);
    store_f32(y, i, p.y_dt, o);
}

// ============================================================================
// 9. Transpose, Slice, Concat, GLU, Softmax
// ============================================================================

struct TransposeParams {
    uint64_t n;
    uint elem_sz;
    uint ndim;
    uint pad0;
    long strides_a[8];
    long out_strides[8];
};

kernel void kiri_transpose(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant TransposeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t idx = uint64_t(gid);
    if (idx >= p.n) return;
    long rem = long(idx);
    long src_idx = 0;
    for (uint d = 0u; d < p.ndim; ++d) {
        long c = rem / p.out_strides[d];
        rem %= p.out_strides[d];
        src_idx += c * p.strides_a[d];
    }
    if (p.elem_sz == 4u) {
        ((device uint*)dst)[idx] = ((device const uint*)src)[src_idx];
    } else if (p.elem_sz == 2u) {
        ((device ushort*)dst)[idx] = ((device const ushort*)src)[src_idx];
    } else if (p.elem_sz == 8u) {
        ((device ulong*)dst)[idx] = ((device const ulong*)src)[src_idx];
    } else {
        dst[idx] = src[src_idx];
    }
}

struct SliceParams {
    uint64_t outer;
    uint64_t out_axis;
    uint64_t in_axis;
    uint64_t inner;
    uint64_t start;
    uint elem_sz;
    uint pad0;
};

kernel void kiri_slice(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant SliceParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t total = p.outer * p.out_axis * p.inner;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t i = idx % p.inner;
    uint64_t t = idx / p.inner;
    uint64_t a = t % p.out_axis;
    uint64_t o = t / p.out_axis;
    uint64_t sidx = (o * p.in_axis + (p.start + a)) * p.inner + i;
    if (p.elem_sz == 4u) ((device uint*)dst)[idx] = ((device const uint*)src)[sidx];
    else if (p.elem_sz == 2u) ((device ushort*)dst)[idx] = ((device const ushort*)src)[sidx];
    else if (p.elem_sz == 8u) ((device ulong*)dst)[idx] = ((device const ulong*)src)[sidx];
    else dst[idx] = src[sidx];
}

struct GluParams {
    uint64_t outer;
    uint64_t half_dim;
    uint64_t inner;
    uint x_dt;
    uint y_dt;
    uint pad0;
};

kernel void kiri_glu(
    device const uchar* x [[buffer(0)]],
    device uchar* y [[buffer(1)]],
    constant GluParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t total = p.outer * p.half_dim * p.inner;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t i = idx % p.inner;
    uint64_t t = idx / p.inner;
    uint64_t h = t % p.half_dim;
    uint64_t o = t / p.half_dim;
    uint64_t base = o * (2ul * p.half_dim) * p.inner;
    float a = load_f32(x, base + h * p.inner + i, p.x_dt);
    float b = load_f32(x, base + (h + p.half_dim) * p.inner + i, p.x_dt);
    store_f32(y, idx, p.y_dt, a / (1.0f + exp(-b)));
}

struct SoftmaxParams {
    uint64_t outer;
    uint axis_dim;
    uint64_t inner;
    uint x_dt;
    uint y_dt;
    uint is_log;
};

kernel void kiri_softmax(
    device const uchar* x [[buffer(0)]],
    device uchar* y [[buffer(1)]],
    constant SoftmaxParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t total = p.outer * p.inner;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t o = idx / p.inner;
    uint64_t i = idx % p.inner;
    uint64_t base = o * uint64_t(p.axis_dim) * p.inner + i;
    float mx = -INFINITY;
    for (uint a = 0u; a < p.axis_dim; ++a) {
        mx = max(mx, load_f32(x, base + uint64_t(a) * p.inner, p.x_dt));
    }
    float sm = 0.0f;
    for (uint a = 0u; a < p.axis_dim; ++a) {
        sm += exp(load_f32(x, base + uint64_t(a) * p.inner, p.x_dt) - mx);
    }
    float lsm = log(sm);
    float inv = 1.0f / sm;
    for (uint a = 0u; a < p.axis_dim; ++a) {
        float v = load_f32(x, base + uint64_t(a) * p.inner, p.x_dt) - mx;
        store_f32(y, base + uint64_t(a) * p.inner, p.y_dt, (p.is_log != 0u) ? (v - lsm) : (exp(v) * inv));
    }
}

// ============================================================================
// 10. RoPE (bhtd / bthd, interleaved / half-split, optional GPU dynamic pos_offset)
// ============================================================================

struct RopeParams {
    uint B;
    uint H;
    uint T;
    uint D;
    uint half_dim;
    uint rotary_dim;
    long rope_offset;
    uint is_bthd;
    uint interleaved;
    uint has_dyn_pos;
    uint x_dt;
    uint pos_dt;
    uint y_dt;
    float attention_factor;
};

kernel void kiri_rope(
    device const uchar* x [[buffer(0)]],
    device const float* inv_freq [[buffer(1)]],
    device const uchar* pos_buf [[buffer(2)]],
    device uchar* y [[buffer(3)]],
    constant RopeParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.x;
    uint v = gid.y;
    uint total_v = p.B * p.H * p.T;
    if (v >= total_v || i >= p.half_dim) return;

    uint t = (p.is_bthd != 0u) ? ((v / p.H) % p.T) : (v % p.T);
    long eff_off = p.rope_offset;
    if (p.has_dyn_pos != 0u) {
        if (p.pos_dt == 6u) eff_off += ((device const long*)pos_buf)[0];
        else if (p.pos_dt == 5u) eff_off += long(((device const int*)pos_buf)[0]);
        else eff_off += long(load_f32(pos_buf, 0ul, p.pos_dt));
    }
    float angle = float(eff_off + long(t)) * inv_freq[i];
    float c = cos(angle) * p.attention_factor;
    float s = sin(angle) * p.attention_factor;

    uint64_t base = uint64_t(v) * uint64_t(p.D);
    if (p.interleaved == 0u) {
        float x0 = load_f32(x, base + i, p.x_dt);
        float x1 = load_f32(x, base + i + p.half_dim, p.x_dt);
        store_f32(y, base + i, p.y_dt, x0 * c - x1 * s);
        store_f32(y, base + i + p.half_dim, p.y_dt, x1 * c + x0 * s);
    } else {
        float x0 = load_f32(x, base + 2u * i, p.x_dt);
        float x1 = load_f32(x, base + 2u * i + 1u, p.x_dt);
        store_f32(y, base + 2u * i, p.y_dt, x0 * c - x1 * s);
        store_f32(y, base + 2u * i + 1u, p.y_dt, x1 * c + x0 * s);
    }
    // Pass through non-rotary tail if rotary_dim < D
    if (i == 0u && p.rotary_dim < p.D) {
        for (uint d = p.rotary_dim; d < p.D; ++d) {
            store_f32(y, base + d, p.y_dt, load_f32(x, base + d, p.x_dt));
        }
    }
}

// ============================================================================
// 11. KV-Cache Update & Materialize (ring buffer, zero CPU stall)
// ============================================================================

struct KvUpdateParams {
    uint64_t outer;
    uint64_t count;
    uint64_t t_new;
    uint64_t max_len;
    uint64_t pos;
    uint64_t skip;
    uint64_t inner;
    uint elem_sz;
    uint pad0;
};

kernel void kiri_kv_cache_update(
    device const uchar* src [[buffer(0)]],
    device uchar* cache [[buffer(1)]],
    constant KvUpdateParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t total = p.outer * p.count * p.inner;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t i = idx % p.inner;
    uint64_t tmp = idx / p.inner;
    uint64_t c = tmp % p.count;
    uint64_t o = tmp / p.count;
    uint64_t dst_t = (p.pos + c) % p.max_len;
    uint64_t src_idx = (o * p.t_new + (p.skip + c)) * p.inner + i;
    uint64_t dst_idx = (o * p.max_len + dst_t) * p.inner + i;
    if (p.elem_sz == 8u) ((device ulong*)cache)[dst_idx] = ((device const ulong*)src)[src_idx];
    else if (p.elem_sz == 4u) ((device uint*)cache)[dst_idx] = ((device const uint*)src)[src_idx];
    else if (p.elem_sz == 2u) ((device ushort*)cache)[dst_idx] = ((device const ushort*)src)[src_idx];
    else cache[dst_idx] = src[src_idx];
}

struct KvMatParams {
    uint64_t outer;
    uint64_t cur_len;
    uint64_t max_len;
    uint64_t start;
    uint64_t inner;
    uint elem_sz;
};

kernel void kiri_kv_cache_materialize(
    device const uchar* cache [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant KvMatParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t total = p.outer * p.cur_len * p.inner;
    uint64_t idx = uint64_t(gid);
    if (idx >= total) return;
    uint64_t i = idx % p.inner;
    uint64_t tmp = idx / p.inner;
    uint64_t t = tmp % p.cur_len;
    uint64_t o = tmp / p.cur_len;
    uint64_t src_t = (p.start + t) % p.max_len;
    uint64_t sidx = (o * p.max_len + src_t) * p.inner + i;
    if (p.elem_sz == 8u) ((device ulong*)dst)[idx] = ((device const ulong*)cache)[sidx];
    else if (p.elem_sz == 4u) ((device uint*)dst)[idx] = ((device const uint*)cache)[sidx];
    else if (p.elem_sz == 2u) ((device ushort*)dst)[idx] = ((device const ushort*)cache)[sidx];
    else dst[idx] = cache[sidx];
}

// ============================================================================
// 12. Flash-Decoding Online-Softmax GQA SDPA (single-SG & 4-SG Split-KV)
// ============================================================================

struct SdpaParams {
    uint B;
    uint H;
    uint H_kv;
    uint T_q;
    uint T_kv;
    uint D;
    uint D_v;
    uint k_stride;
    uint v_stride;
    uint k_start;
    uint v_start;
    float scale;
    uint causal;
    uint upper_left;
    uint has_mask;
    uint q_dt;
    uint k_dt;
    uint v_dt;
    uint m_dt;
    uint o_dt;
    long m_stride[4];
};

// 1 simdgroup (32 threads) per (b, h, q_pos). Handles D <= 256, Dv <= 256.
kernel void kiri_sdpa_sg(
    device const uchar* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device const uchar* mask [[buffer(3)]],
    device uchar* O [[buffer(4)]],
    constant SdpaParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint q_pos = tg_id % p.T_q;
    uint bh = tg_id / p.T_q;
    uint h = bh % p.H;
    uint b = bh / p.H;
    uint gqa = p.H / p.H_kv;
    uint kv_h = b * p.H_kv + (h / gqa);

    uint64_t q_base = (uint64_t(bh) * p.T_q + q_pos) * p.D;
    uint64_t k_head = uint64_t(kv_h) * p.k_stride * p.D;
    uint64_t v_head = uint64_t(kv_h) * p.v_stride * p.D_v;
    long mask_base = long(b) * p.m_stride[0] + long(h) * p.m_stride[1] + long(q_pos) * p.m_stride[2];

    float q_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint n_d = (p.D + 31u) >> 5u;
    uint n_dv = (p.D_v + 31u) >> 5u;
    for (uint j = 0u; j < n_d; ++j) {
        uint d = lane + j * 32u;
        if (d < p.D) q_reg[j] = load_f32(Q, q_base + d, p.q_dt);
    }

    int causal_lim = (p.upper_left != 0u) ? int(q_pos) : (int(p.T_kv) - int(p.T_q) + int(q_pos));
    uint tk_end = (p.causal != 0u) ? uint(min(int(p.T_kv), max(0, causal_lim + 1))) : p.T_kv;

    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (uint tk = 0u; tk < tk_end; ++tk) {
        uint pk = (p.k_start + tk) % p.k_stride;
        uint64_t k_row = k_head + uint64_t(pk) * p.D;
        float dot_qk = 0.0f;
        for (uint j = 0u; j < n_d; ++j) {
            uint d = lane + j * 32u;
            if (d < p.D) dot_qk = fma(q_reg[j], load_f32(K, k_row + d, p.k_dt), dot_qk);
        }
        float score = simd_sum(dot_qk) * p.scale;
        if (p.has_mask != 0u) {
            float bias = load_f32(mask, uint64_t(mask_base + long(tk) * p.m_stride[3]), p.m_dt);
            if (p.m_dt <= 2u) score += bias;
            else if (bias == 0.f) continue;
        }
        if (score == -INFINITY) continue;
        float m_new = max(m_run, score);
        float alpha = exp(m_run - m_new);
        float w = exp(score - m_new);
        l_run = l_run * alpha + w;
        m_run = m_new;

        uint pv = (p.v_start + tk) % p.v_stride;
        uint64_t v_row = v_head + uint64_t(pv) * p.D_v;
        for (uint j = 0u; j < n_dv; ++j) {
            uint d = lane + j * 32u;
            if (d < p.D_v) o_reg[j] = fma(w, load_f32(V, v_row + d, p.v_dt), o_reg[j] * alpha);
        }
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    uint64_t o_base = (uint64_t(bh) * p.T_q + q_pos) * p.D_v;
    for (uint j = 0u; j < n_dv; ++j) {
        uint d = lane + j * 32u;
        if (d < p.D_v) store_f32(O, o_base + d, p.o_dt, o_reg[j] * inv_l);
    }
}

// 4 simdgroups (128 threads) Split-KV Flash-Decoding per (b, h, q_pos). D <= 128, Dv == D.
kernel void kiri_sdpa_splitkv(
    device const uchar* Q [[buffer(0)]],
    device const uchar* K [[buffer(1)]],
    device const uchar* V [[buffer(2)]],
    device const uchar* mask [[buffer(3)]],
    device uchar* O [[buffer(4)]],
    constant SdpaParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm_m[4];
    threadgroup float sm_l[4];
    threadgroup float sm_o[4 * 128];

    uint q_pos = tg_id % p.T_q;
    uint bh = tg_id / p.T_q;
    uint h = bh % p.H;
    uint b = bh / p.H;
    uint gqa = p.H / p.H_kv;
    uint kv_h = b * p.H_kv + (h / gqa);

    uint64_t q_base = (uint64_t(bh) * p.T_q + q_pos) * p.D;
    uint64_t k_head = uint64_t(kv_h) * p.k_stride * p.D;
    uint64_t v_head = uint64_t(kv_h) * p.v_stride * p.D_v;
    long mask_base = long(b) * p.m_stride[0] + long(h) * p.m_stride[1] + long(q_pos) * p.m_stride[2];

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint n_d = (p.D + 31u) >> 5u;
    for (uint j = 0u; j < n_d; ++j) {
        uint d = lane + j * 32u;
        if (d < p.D) q_reg[j] = load_f32(Q, q_base + d, p.q_dt);
    }

    int causal_lim = (p.upper_left != 0u) ? int(q_pos) : (int(p.T_kv) - int(p.T_q) + int(q_pos));
    uint tk_end = (p.causal != 0u) ? uint(min(int(p.T_kv), max(0, causal_lim + 1))) : p.T_kv;

    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (uint tk = sg_id; tk < tk_end; tk += 4u) {
        uint pk = (p.k_start + tk) % p.k_stride;
        uint64_t k_row = k_head + uint64_t(pk) * p.D;
        float dot_qk = 0.0f;
        for (uint j = 0u; j < n_d; ++j) {
            uint d = lane + j * 32u;
            if (d < p.D) dot_qk = fma(q_reg[j], load_f32(K, k_row + d, p.k_dt), dot_qk);
        }
        float score = simd_sum(dot_qk) * p.scale;
        if (p.has_mask != 0u) {
            float bias = load_f32(mask, uint64_t(mask_base + long(tk) * p.m_stride[3]), p.m_dt);
            if (p.m_dt <= 2u) score += bias;
            else if (bias == 0.f) continue;
        }
        if (score == -INFINITY) continue;
        float m_new = max(m_run, score);
        float alpha = exp(m_run - m_new);
        float w = exp(score - m_new);
        l_run = l_run * alpha + w;
        m_run = m_new;

        uint pv = (p.v_start + tk) % p.v_stride;
        uint64_t v_row = v_head + uint64_t(pv) * p.D;
        for (uint j = 0u; j < n_d; ++j) {
            uint d = lane + j * 32u;
            if (d < p.D) o_reg[j] = fma(w, load_f32(V, v_row + d, p.v_dt), o_reg[j] * alpha);
        }
    }

    if (lane == 0u) {
        sm_m[sg_id] = m_run;
        sm_l[sg_id] = l_run;
    }
    for (uint j = 0u; j < n_d; ++j) {
        uint d = lane + j * 32u;
        if (d < p.D) sm_o[sg_id * 128u + d] = o_reg[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_tot = max(max(sm_m[0], sm_m[1]), max(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.0f) ? exp(sm_m[0] - m_tot) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? exp(sm_m[1] - m_tot) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? exp(sm_m[2] - m_tot) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? exp(sm_m[3] - m_tot) : 0.0f;
        float l_tot = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        uint64_t o_base = (uint64_t(bh) * p.T_q + q_pos) * p.D;
        for (uint j = 0u; j < n_d; ++j) {
            uint d = lane + j * 32u;
            if (d < p.D) {
                float ov = (w0 * sm_o[0u + d] + w1 * sm_o[128u + d] + w2 * sm_o[256u + d] + w3 * sm_o[384u + d]) * inv_l;
                store_f32(O, o_base + d, p.o_dt, ov);
            }
        }
    }
}

// ============================================================================
// 13. Conv1d & Batched Matmul
// ============================================================================

struct Conv1dParams {
    uint B;
    uint C_in;
    uint C_out;
    uint L_in;
    uint L_out;
    uint K_w;
    uint stride;
    uint pad;
    uint dil;
    uint groups;
    uint pad_mode; // 0=Zero,1=Reflect,2=Replicate,3=Circular
    uint x_dt;
    uint w_dt;
    uint b_dt;
    uint y_dt;
    uint has_bias;
};

inline int conv_pad_idx(int idx, int len, uint mode) {
    if (uint(idx) < uint(len)) return idx;
    if (mode == 0u) return -1;
    if (mode == 1u) return (idx < 0) ? -idx : ((len - 2) - (idx - len));
    if (mode == 2u) return (idx < 0) ? 0 : (len - 1);
    return (idx < 0) ? (idx + len) : (idx - len);
}

kernel void kiri_conv1d(
    device const uchar* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* b [[buffer(2)]],
    device uchar* y [[buffer(3)]],
    constant Conv1dParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint lo = gid.x;
    uint co = gid.y;
    uint bi = gid.z;
    if (lo >= p.L_out || co >= p.C_out || bi >= p.B) return;
    uint cin_per_g = p.C_in / p.groups;
    uint cout_per_g = p.C_out / p.groups;
    uint g = co / cout_per_g;
    uint c0 = g * cin_per_g;
    float acc = p.has_bias ? load_f32(b, co, p.b_dt) : 0.0f;
    uint64_t w_base = uint64_t(co) * cin_per_g * p.K_w;
    for (uint ci = 0u; ci < cin_per_g; ++ci) {
        uint64_t x_base = (uint64_t(bi) * p.C_in + (c0 + ci)) * p.L_in;
        uint64_t wc_base = w_base + uint64_t(ci) * p.K_w;
        for (uint k = 0u; k < p.K_w; ++k) {
            int li = int(lo * p.stride + k * p.dil) - int(p.pad);
            int pi = conv_pad_idx(li, int(p.L_in), p.pad_mode);
            if (pi >= 0) {
                acc = fma(load_f32(x, x_base + uint(pi), p.x_dt), load_f32(w, wc_base + k, p.w_dt), acc);
            }
        }
    }
    store_f32(y, (uint64_t(bi) * p.C_out + co) * p.L_out + lo, p.y_dt, acc);
}

struct MatmulParams {
    uint batch_count;
    uint M;
    uint N;
    uint K;
    uint trans_a;
    uint trans_b;
    float scale;
    uint a_dt;
    uint b_dt;
    uint o_dt;
    uint batch_ndim;
    uint pad0;
    long batch_out_strides[8];
    long batch_strides_a[8];
    long batch_strides_b[8];
};

kernel void kiri_matmul(
    device const uchar* A [[buffer(0)]],
    device const uchar* B [[buffer(1)]],
    device uchar* O [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint m = gid.y;
    uint bc = gid.z;
    if (n >= p.N || m >= p.M || bc >= p.batch_count) return;
    long oa = 0, ob = 0;
    long rem = long(bc);
    for (uint d = 0u; d < p.batch_ndim; ++d) {
        long c = rem / p.batch_out_strides[d];
        rem %= p.batch_out_strides[d];
        oa += c * p.batch_strides_a[d];
        ob += c * p.batch_strides_b[d];
    }
    float acc = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        long ai = (p.trans_a != 0u) ? (long(k) * p.M + m) : (long(m) * p.K + k);
        long bi = (p.trans_b != 0u) ? (long(n) * p.K + k) : (long(k) * p.N + n);
        acc = fma(load_f32(A, uint64_t(oa + ai), p.a_dt), load_f32(B, uint64_t(ob + bi), p.b_dt), acc);
    }
    store_f32(O, (uint64_t(bc) * p.M + m) * p.N + n, p.o_dt, acc * p.scale);
}

// ============================================================================
// 13. E8Embedding, Snake1d, ConcatChunk, Pad, CopyCast
// ============================================================================

struct E8EmbedParams {
    uint M, V, D, B_blk;
    uint k_level, g_blk, n_g, row_bytes;
    uint idx_dt, s_dt, sr_dt, out_dt;
    uint has_scale_row, fwht_block, map_size, zipf_cold, zipf_scatter;
};

inline float4 fwht4(float4 v) {
    float4 a = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    return float4(a.xy + a.zw, a.xy - a.zw);
}

kernel void kiri_e8_embedding(
    device const uchar* indices [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* scale_row [[buffer(3)]],
    device const float4* lut_f4 [[buffer(4)]],
    device uchar* out [[buffer(5)]],
    constant E8EmbedParams& p [[buffer(6)]],
    device const int* row_map [[buffer(7)]],
    device const char4* signs [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_sz [[threads_per_simdgroup]])
{
    uint b = gid.x;
    uint m = gid.y;
    if (b >= p.B_blk || m >= p.M) return;
    long idx = embedding_row(indices, row_map, m, p.idx_dt, p.map_size, p.zipf_cold);
    uint d0 = b * 8u;
    uint64_t y_base = uint64_t(m) * p.D + d0;
    if (idx < 0 || uint64_t(idx) >= uint64_t(p.V)) {
        if (p.zipf_scatter) return;
        for (uint i = 0u; i < 8u && (d0 + i) < p.D; ++i) store_f32(out, y_base + i, p.out_dt, 0.0f);
        return;
    }
    uint64_t urow = uint64_t(idx);
    device const uchar* row_ptr = codes + urow * p.row_bytes;
    uint code = unpack_e8_code(row_ptr, b, p.k_level);
    uint gi = b / p.g_blk;
    uint64_t si = urow * p.n_g + gi;
    float s;
    if (p.has_scale_row) {
        // Zipf's uint8_row export rounds the reconstructed scales to FP16.
        float rs = load_f32(scale_row, urow, p.sr_dt);
        float q = float(scales[si]);
        s = p.map_size ? float(half(rs * (q / 255.0f))) : rs * (q * (1.0f / 255.0f));
    } else {
        s = load_f32(scales, si, p.s_dt);
    }
    float4 lo, hi;
    decode_e8_vec(code, p.k_level, lut_f4, lo, hi);
    lo *= s;
    hi *= s;

    // With signs, the host dispatches exactly one FWHT block per group.
    // The row selection above is therefore uniform across all its threads.
    threadgroup float4 exchange[2 * 128];
    if (p.fwht_block) {
        float4 a = fwht4(lo), c = fwht4(hi);
        lo = a + c;
        hi = a - c;
        for (uint h = 1u; h < p.fwht_block / 8u; h <<= 1u) {
            float4 l, r;
            if (h < simd_sz) {
                l = simd_shuffle_xor(lo, ushort(h));
                r = simd_shuffle_xor(hi, ushort(h));
            } else {
                exchange[2u * tid] = lo;
                exchange[2u * tid + 1u] = hi;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                l = exchange[2u * (tid ^ h)];
                r = exchange[2u * (tid ^ h) + 1u];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            lo = (tid & h) ? l - lo : lo + l;
            hi = (tid & h) ? r - hi : hi + r;
        }
        float norm = rsqrt(float(p.fwht_block));
        lo *= norm * float4(signs[b * 2u]);
        hi *= norm * float4(signs[b * 2u + 1u]);
    }
    if (d0 + 0u < p.D) store_f32(out, y_base + 0u, p.out_dt, lo.x);
    if (d0 + 1u < p.D) store_f32(out, y_base + 1u, p.out_dt, lo.y);
    if (d0 + 2u < p.D) store_f32(out, y_base + 2u, p.out_dt, lo.z);
    if (d0 + 3u < p.D) store_f32(out, y_base + 3u, p.out_dt, lo.w);
    if (d0 + 4u < p.D) store_f32(out, y_base + 4u, p.out_dt, hi.x);
    if (d0 + 5u < p.D) store_f32(out, y_base + 5u, p.out_dt, hi.y);
    if (d0 + 6u < p.D) store_f32(out, y_base + 6u, p.out_dt, hi.z);
    if (d0 + 7u < p.D) store_f32(out, y_base + 7u, p.out_dt, hi.w);
}

struct Snake1dParams {
    uint B, C, L;
    uint x_dt, a_dt, y_dt;
};

kernel void kiri_snake1d(
    device const uchar* x [[buffer(0)]],
    device const uchar* alpha [[buffer(1)]],
    device uchar* y [[buffer(2)]],
    constant Snake1dParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint l = gid.x;
    uint bc = gid.y;
    if (l >= p.L || bc >= (p.B * p.C)) return;
    uint c = bc % p.C;
    float a = load_f32(alpha, c, p.a_dt);
    float inv_a = 1.0f / (a + 1e-9f);
    uint64_t idx = uint64_t(bc) * p.L + l;
    float v = load_f32(x, idx, p.x_dt);
    float s = sin(a * v);
    store_f32(y, idx, p.y_dt, v + (s * s) * inv_a);
}

struct ConcatChunkParams {
    uint64_t outer;
    uint64_t chunk_bytes;
    uint64_t out_outer_stride;
    uint64_t dst_col_off;
};

kernel void kiri_concat_chunk(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ConcatChunkParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t total = p.outer * p.chunk_bytes;
    if ((p.chunk_bytes & 3ul) == 0ul && (p.out_outer_stride & 3ul) == 0ul && (p.dst_col_off & 3ul) == 0ul) {
        uint64_t cb4 = p.chunk_bytes >> 2u;
        uint64_t total4 = p.outer * cb4;
        if (uint64_t(gid) >= total4) return;
        uint64_t o = uint64_t(gid) / cb4;
        uint64_t col = uint64_t(gid) % cb4;
        uint64_t dst_idx = o * (p.out_outer_stride >> 2u) + (p.dst_col_off >> 2u) + col;
        ((device uint*)dst)[dst_idx] = ((device const uint*)src)[gid];
    } else {
        if (uint64_t(gid) >= total) return;
        uint64_t o = uint64_t(gid) / p.chunk_bytes;
        uint64_t col = uint64_t(gid) % p.chunk_bytes;
        dst[o * p.out_outer_stride + p.dst_col_off + col] = src[gid];
    }
}

struct PadParams {
    uint64_t n;
    uint ndim, pad_mode, elem_sz, out_dt;
    float pad_fval;
    uint pad0;
    long pad_ival;
    long in_shape[8];
    long in_strides[8];
    long out_strides[8];
    long pad_before[8];
};

inline void store_pad_const(device uchar* ptr, uint64_t idx, uint dt, float fval, long ival) {
    if (dt == 0u) ((device float*)ptr)[idx] = fval;
    else if (dt == 1u) ((device half*)ptr)[idx] = half(fval);
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    else if (dt == 2u) ((device bfloat*)ptr)[idx] = bfloat(fval);
#endif
    else if (dt == 3u) ((device char*)ptr)[idx] = char(ival);
    else if (dt == 4u) ptr[idx] = uchar(ival);
    else if (dt == 5u) ((device int*)ptr)[idx] = int(ival);
    else ((device long*)ptr)[idx] = ival;
}

kernel void kiri_pad(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant PadParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t idx = uint64_t(gid);
    if (idx >= p.n) return;
    long rem = long(idx);
    long src_off = 0;
    bool fill_const = false;
    for (uint d = 0u; d < p.ndim; ++d) {
        long ost = p.out_strides[d];
        long c = rem / ost;
        rem %= ost;
        long sc = c - p.pad_before[d];
        long ind = p.in_shape[d];
        if (sc >= 0 && sc < ind) {
            src_off += sc * p.in_strides[d];
        } else if (p.pad_mode == 0u) {
            fill_const = true;
            break;
        } else {
            int mapped = conv_pad_idx(int(sc), int(ind), p.pad_mode);
            src_off += long(mapped) * p.in_strides[d];
        }
    }
    if (fill_const) {
        store_pad_const(dst, idx, p.out_dt, p.pad_fval, p.pad_ival);
    } else if (p.elem_sz == 4u) {
        ((device uint*)dst)[idx] = ((device const uint*)src)[uint64_t(src_off)];
    } else if (p.elem_sz == 2u) {
        ((device ushort*)dst)[idx] = ((device const ushort*)src)[uint64_t(src_off)];
    } else if (p.elem_sz == 8u) {
        ((device ulong*)dst)[idx] = ((device const ulong*)src)[uint64_t(src_off)];
    } else {
        dst[idx] = src[uint64_t(src_off)];
    }
}

kernel void kiri_copy_cast(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant uint64_t& n [[buffer(2)]],
    constant uint& s_dt [[buffer(3)]],
    constant uint& d_dt [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint64_t idx = uint64_t(gid);
    if (idx >= n) return;
    if (d_dt == 5u || d_dt == 6u) {
        long iv = (s_dt == 6u) ? ((device const long*)src)[idx]
                : (s_dt == 5u) ? long(((device const int*)src)[idx])
                : long(load_f32(src, idx, s_dt));
        if (d_dt == 5u) ((device int*)dst)[idx] = int(iv);
        else ((device long*)dst)[idx] = iv;
    } else {
        store_f32(dst, idx, d_dt, load_f32(src, idx, s_dt));
    }
}

// ============================================================================
// KIRI-Trellis (Output-Axis Bitshift-Trellis, V=2, zero-LUT ih4 or LUT)
// ============================================================================

struct TrellisParams {
    uint M, N, K;
    uint L, k_bits, tile_n, group_size, n_groups;
    uint n_full, tb_full, tb_last;
    uint codebook_mode, seed;
    uint x_dt, s_dt, sr_dt, b_dt, out_dt, res_dt;
    uint has_scale_row, has_bias, fused_act, fused_res;
    float res_alpha;
    uint has_sparse, col_u16, sp_dt, raw_dt;
};

inline uint trellis_hash32(uint x, uint seed) {
    uint h = (x ^ (seed * 0x9E3779B9u)) * 0x9E3779B1u + 0x85EBCA6Bu;
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    h = (h ^ (h >> 15u)) * 0x846CA68Bu;
    return h ^ (h >> 16u);
}

// The GEMV and matrix kernels are specialized once per loaded format. The
// generic K-parallel kernel below is independent of function constants.
constant uint trellis_bits [[function_constant(0)]];
constant bool trellis_ih4 [[function_constant(1)]];

struct TrellisTile {
    uint64_t base;
    uint stride, first, end;
};

// The first pair of any 32/64-row subtile is byte aligned, even for odd
// tile_n. A partial final tile has its own column stride.
inline TrellisTile trellis_tile(constant TrellisParams& p, uint group, uint bn, uint bits) {
    uint per_tile = (p.tile_n + bn - 1u) / bn;
    uint tile = group / per_tile;
    uint offset = (group - tile * per_tile) * bn;
    uint row = tile * p.tile_n;
    uint64_t base = uint64_t(tile) * p.K * p.tb_full + uint64_t(offset / 16u) * bits;
    return {base, tile < p.n_full ? p.tb_full : p.tb_last, row + offset, min(row + p.tile_n, p.N)};
}

// Codes are bound at an aligned buffer offset, columns need not be aligned.
// Only fetch the next word when it contains actual bits. The final word may
// consume up to three bytes of the four-byte v1 suffix.
inline uint trellis_window(device const uint* codes, uint64_t col, uint bit, uint width) {
    uint64_t pos = col + (bit >> 3u);
    uint shift = (uint(pos) & 3u) * 8u + (bit & 7u);
    uint word = codes[pos >> 2u] >> shift;
    if (shift + width > 32u) word |= codes[(pos >> 2u) + 1u] << (32u - shift);
    return word;
}

inline float2 trellis_decode(uint w, bool ih4, uint seed, device const float2* lut) {
    if (!ih4) return lut[w];
    uint h = trellis_hash32(w, seed);
    // Sum pairs of nibbles in parallel. Four nibbles fit in six bits, so
    // neither byte additions nor the two 16-bit sums can carry across lanes.
    uint pairs = (h & 0x0f0f0f0fu) + ((h >> 4u) & 0x0f0f0f0fu);
    uint sums = (pairs + (pairs >> 8u)) & 0x003f003fu;
    return float2(float(sums & 63u), float(sums >> 16u)) - 30.0f;
}

inline float trellis_scale(device const uchar* scales, device const uchar* scale_row,
                           constant TrellisParams& p, uint row, uint g, bool ih4) {
    uint64_t idx = uint64_t(row) * p.n_groups + g;
    float s;
    if (p.has_scale_row) {
        float rs = load_f32(scale_row, row, p.sr_dt);
        // Match unpack_row_uint8_scales, including the half round trip.
        s = float(half(rs * (float(scales[idx]) / 255.0f)));
    } else {
        s = load_f32(scales, idx, p.s_dt);
    }
    return ih4 ? s * 0.10846522890932808f : s;
}

inline float trellis_output_precision(float v, uint dt) {
    if (dt == 1u) return float(half(v));
    if (dt != 2u) return v;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
    return float(bfloat(v));
#else
    uint bits = as_type<uint>(v);
    return as_type<float>((bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u);
#endif
}

inline void trellis_write(device uchar* out, device const uchar* bias, device const uchar* res,
                           device const uchar* raw, device const uint* rp, device const uchar* ci,
                           device const uchar* sv, constant TrellisParams& p, uint m, uint n, float v) {
    if (p.has_bias) v += load_f32(bias, n, p.b_dt);
    if (p.has_sparse) {
        // The CPU adds CSR to the rounded linear result, using the input
        // before FWHT. Keep both conversions in registers in this epilogue.
        v = trellis_output_precision(v, p.out_dt);
        uint64_t x0 = uint64_t(m) * p.K;
        for (uint j = rp[n], end = rp[n + 1u]; j < end; ++j) {
            uint col = p.col_u16 ? uint(((device const ushort*)ci)[j]) : ((device const uint*)ci)[j];
            v = fma(load_f32(sv, j, p.sp_dt), load_f32(raw, x0 + col, p.raw_dt), v);
        }
    }
    if (p.fused_act || p.fused_res) v = trellis_output_precision(v, p.out_dt);
    write_linear_out(out, out, out, res, m, n, p.N, 0u, p.N, p.out_dt, p.res_dt,
                     p.fused_act, p.fused_res, p.res_alpha, v);
}

kernel void kiri_trellis_gemv_kpar(
    device const uchar* x [[buffer(0)]],
    device const uint* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* scale_row [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device const float2* lut [[buffer(5)]],
    device uchar* out [[buffer(6)]],
    device const uchar* res [[buffer(7)]],
    device const uchar* raw [[buffer(8)]],
    device const uint* rp [[buffer(9)]],
    device const uchar* ci [[buffer(10)]],
    device const uchar* sv [[buffer(11)]],
    constant TrellisParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    TrellisTile tile = trellis_tile(p, tgid.x, 64u, trellis_bits);
    uint tx = tid.x, ty = tid.y, m = tgid.y;
    uint n = tile.first + 2u * tx;
    uint mask = (1u << p.L) - 1u;
    uint steps = min(32u, (tile.end - tile.first + 1u) / 2u);
    uint last_bit = (steps - 1u) * trellis_bits + p.L - 1u;
    uint64_t x_row = uint64_t(m) * p.K;

    // Each simdgroup covers one column at a time. All 32 overlapping
    // windows fit into at most seven aligned words, including misalignment.
    bool by_group = p.n_groups >= 8u;
    float2 acc = float2(0.0f);
    for (uint g = by_group ? ty : 0u; g < p.n_groups; g += by_group ? 8u : 1u) {
        uint k0 = g * p.group_size;
        uint k1 = min(p.K, k0 + p.group_size);
        float2 sum = float2(0.0f);
        for (uint k = k0 + (by_group ? 0u : ty); k < k1; k += by_group ? 1u : 8u) {
            uint64_t col = tile.base + uint64_t(k) * tile.stride;
            uint prefix = (uint(col) & 3u) * 8u;
            uint packet = codes[(col >> 2u) + min(tx, (prefix + last_bit) >> 5u)];
            uint bit = prefix + tx * trellis_bits;
            uint lo = simd_shuffle(packet, ushort(bit >> 5u));
            uint hi = simd_shuffle(packet, ushort((bit + p.L - 1u) >> 5u));
            // For a window inside one word lo == hi, including shift zero.
            uint w = ((lo >> (bit & 31u)) | (hi << ((0u - bit) & 31u))) & mask;
            float2 u = trellis_decode(w, trellis_ih4, p.seed, lut);
            sum = fma(float2(load_f32(x, x_row + k, p.x_dt)), u, sum);
        }
        if (n < tile.end) {
            float s0 = trellis_scale(scales, scale_row, p, n, g, trellis_ih4);
            float s1 = n + 1u < tile.end ? trellis_scale(scales, scale_row, p, n + 1u, g, trellis_ih4) : 0.0f;
            acc = fma(sum, float2(s0, s1), acc);
        }
    }

    threadgroup float2 partial[8][32];
    partial[ty][tx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && n < tile.end) {
        float2 sum = partial[0][tx];
        for (uint i = 1u; i < 8u; ++i) sum += partial[i][tx];
        trellis_write(out, bias, res, raw, rp, ci, sv, p, m, n, sum.x);
        if (n + 1u < tile.end) trellis_write(out, bias, res, raw, rp, ci, sv, p, m, n + 1u, sum.y);
    }
}

// 32x32 output tile. Each simdgroup expands eight output rows and computes
// one 16x16 quadrant. Every decoded weight is reused across up to 32 inputs.
kernel void kiri_trellis_gemm_tiled(
    device const uchar* x [[buffer(0)]],
    device const uint* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* scale_row [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device const float2* lut [[buffer(5)]],
    device uchar* out [[buffer(6)]],
    device const uchar* res [[buffer(7)]],
    device const uchar* raw [[buffer(8)]],
    device const uint* rp [[buffer(9)]],
    device const uchar* ci [[buffer(10)]],
    device const uchar* sv [[buffer(11)]],
    constant TrellisParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float As[32 * 32], Bs[32 * 32];
    TrellisTile tile = trellis_tile(p, tgid.x, 32u, trellis_bits);
    uint m0 = tgid.y * 32u;
    uint sm = (sg >> 1u) * 16u, sn = (sg & 1u) * 16u;
    uint mask = (1u << p.L) - 1u;
    uint steps = (tile.end - tile.first + 1u) / 2u;
    uint step0 = 4u * sg;
    // Four successive windows occupy L + 3*k_bits <= 32 bits.
    uint span = step0 < steps ? p.L + min(3u, steps - 1u - step0) * trellis_bits : 0u;
    bool active = m0 + sm < p.M && tile.first + sn < tile.end;
    simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f), c01 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f), c11 = simdgroup_float8x8(0.0f);

    for (uint g = 0u; g < p.n_groups; ++g) {
        uint k0 = g * p.group_size;
        uint k1 = min(p.K, k0 + p.group_size);
        // The first eight lanes load one scale per expanded row, once per group.
        uint n = tile.first + sg * 8u + lane;
        float s = (lane < 8u && n < tile.end) ? trellis_scale(scales, scale_row, p, n, g, trellis_ih4) : 0.0f;
        float2 sc[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            sc[i] = float2(simd_shuffle(s, ushort(2u * i)), simd_shuffle(s, ushort(2u * i + 1u)));
        }
        for (uint kb = k0; kb < k1; kb += 32u) {
            uint k = kb + lane;
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                uint m = m0 + (idx >> 5u);
                As[idx] = (m < p.M && k < k1) ? load_f32(x, uint64_t(m) * p.K + k, p.x_dt) : 0.0f;
            }
            bool valid = step0 < steps && k < k1;
            uint word = valid ? trellis_window(codes, tile.base + uint64_t(k) * tile.stride,
                                                step0 * trellis_bits, span) : 0u;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                uint w = (word >> (i * trellis_bits)) & mask;
                float2 u = valid ? trellis_decode(w, trellis_ih4, p.seed, lut) * sc[i] : float2(0.0f);
                uint idx = (sg * 8u + i * 2u) * 32u + lane;
                Bs[idx] = u.x;
                Bs[idx + 32u] = u.y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint k_len = active ? min(32u, k1 - kb) : 0u;
            for (uint kk = 0u; kk < k_len; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, As + sm * 32u + kk, 32u, ulong2(0, 0), false);
                simdgroup_load(a1, As + (sm + 8u) * 32u + kk, 32u, ulong2(0, 0), false);
                simdgroup_load(b0, Bs + sn * 32u + kk, 32u, ulong2(0, 0), true);
                simdgroup_load(b1, Bs + (sn + 8u) * 32u + kk, 32u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(c00, As + sm * 32u + sn, 32u, ulong2(0, 0), false);
    simdgroup_store(c01, As + sm * 32u + sn + 8u, 32u, ulong2(0, 0), false);
    simdgroup_store(c10, As + (sm + 8u) * 32u + sn, 32u, ulong2(0, 0), false);
    simdgroup_store(c11, As + (sm + 8u) * 32u + sn + 8u, 32u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint m = m0 + (idx >> 5u), n = tile.first + (idx & 31u);
        if (m < p.M && n < tile.end) trellis_write(out, bias, res, raw, rp, ci, sv, p, m, n, As[idx]);
    }
}

kernel void kiri_trellis_gemm_kpar(
    device const uchar* x [[buffer(0)]],
    device const uint* codes [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* scale_row [[buffer(3)]],
    device const uchar* bias [[buffer(4)]],
    device const float2* lut [[buffer(5)]],
    device uchar* out [[buffer(6)]],
    device const uchar* res [[buffer(7)]],
    device const uchar* raw [[buffer(8)]],
    device const uint* rp [[buffer(9)]],
    device const uchar* ci [[buffer(10)]],
    device const uchar* sv [[buffer(11)]],
    constant TrellisParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]])
{
    TrellisTile tile = trellis_tile(p, tgid.x, 64u, p.k_bits);
    uint m0 = tgid.y * 8u;
    uint m_cnt = min(8u, p.M - m0);
    uint tx = tid.x, ty = tid.y, lin = ty * 32u + tx;
    uint n = tile.first + 2u * tx;
    uint mask = (1u << p.L) - 1u;
    bool ih4 = p.codebook_mode == 1u;
    threadgroup float sx[8][64];
    threadgroup float2 partial[4][32];
    float2 acc[8] = {};

    for (uint g = 0u; g < p.n_groups; ++g) {
        uint k0 = g * p.group_size;
        uint k1 = min(p.K, k0 + p.group_size);
        float2 sum[8] = {};
        for (uint kb = k0; kb < k1; kb += 64u) {
            uint k_len = min(64u, k1 - kb);
            for (uint idx = lin; idx < m_cnt * k_len; idx += 128u) {
                uint mi = idx / k_len;
                uint kk = idx - mi * k_len;
                sx[mi][kk] = load_f32(x, uint64_t(m0 + mi) * p.K + kb + kk, p.x_dt);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (n < tile.end) {
                for (uint kk = ty; kk < k_len; kk += 4u) {
                    uint64_t col = tile.base + uint64_t(kb + kk) * tile.stride;
                    uint w = trellis_window(codes, col, tx * p.k_bits, p.L) & mask;
                    float2 u = trellis_decode(w, ih4, p.seed, lut);
                    #pragma unroll
                    for (uint mi = 0u; mi < 8u; ++mi) {
                        if (mi < m_cnt) sum[mi] = fma(float2(sx[mi][kk]), u, sum[mi]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (n < tile.end) {
            float s0 = trellis_scale(scales, scale_row, p, n, g, ih4);
            float s1 = n + 1u < tile.end ? trellis_scale(scales, scale_row, p, n + 1u, g, ih4) : 0.0f;
            for (uint mi = 0u; mi < m_cnt; ++mi) acc[mi] = fma(sum[mi], float2(s0, s1), acc[mi]);
        }
    }
    for (uint mi = 0u; mi < m_cnt; ++mi) {
        partial[ty][tx] = acc[mi];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u && n < tile.end) {
            float2 sum = partial[0][tx] + partial[1][tx] + partial[2][tx] + partial[3][tx];
            trellis_write(out, bias, res, raw, rp, ci, sv, p, m0 + mi, n, sum.x);
            if (n + 1u < tile.end) trellis_write(out, bias, res, raw, rp, ci, sv, p, m0 + mi, n + 1u, sum.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
)METAL";

} // namespace kiri::metal
