/*
 * kiri_cuda_kernels_graph.cuh — Native CUDA C++17 Graph Executor Kernels (SM 7.5+ / 8.x / 9.x / 12.0 Blackwell).
 *
 * Pure CUDA Runtime API (`<cuda_runtime.h>`, `<cuda_fp16.h>`, `<mma.h>`), zero PyTorch dependency.
 * DType encoding matches KiriDType:
 *   0 = F32, 1 = F16, 2 = BF16, 3 = I8, 4 = U8, 5 = I32, 6 = I64
 */

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>
#include <cstdint>

namespace kiri::cuda::kernels {

// Shared device-side step state so cudaGraph_t captures ONCE and replays across
// growing KV-cache steps 0 .. max_len without ever re-capturing.
struct CudaStepState {
    int64_t kv_len;    // total live tokens after KvCacheUpdate (read by SDPA)
    int64_t kv_pos;    // write start index in ring buffer (read by KvCacheUpdate)
    int64_t kv_start;  // logical ring start index (read by SDPA & Materialize)
    int64_t cur_pos;   // current decode position for GPU-only generate()
    int32_t stop_hit;  // set to 1 by GPU argmax when stop token is hit
    int32_t pad0;
};

struct LinearParams {
    uint32_t M, N, K;
    uint32_t group_size, n_g, packed_stride, g_shift, sym;
    uint32_t x_dt, s_dt, z_dt, b_dt, out_dt, res_dt;
    uint32_t has_bias, fused_act, fused_res;
    float res_alpha;
    uint32_t N0, N1;
    uint32_t split_k;
};

struct E8Params {
    uint32_t M, N, K;
    uint32_t B_blk, k_level, g_blk, n_g, row_bytes;
    uint32_t x_dt, s_dt, b_dt, out_dt, res_dt;
    uint32_t has_bias, fused_act, fused_res;
    float res_alpha;
};

struct EmbedParams {
    uint32_t M, V, D;
    uint32_t idx_dt, w_dt, s_dt, out_dt;
    uint32_t group_size, n_g, has_scales;
};

struct NormParams {
    uint32_t M, D;
    float eps;
    uint32_t x_dt, w_dt, b_dt, y_dt;
    uint32_t has_w, has_b;
};

struct UnaryParams {
    uint64_t n;
    uint32_t opcode, x_dt, y_dt;
    float alpha, beta;
};

struct BinaryParams {
    uint64_t n;
    uint32_t opcode, a_dt, b_dt, y_dt;
    float alpha;
    uint32_t ndim, pad0;
    int64_t strides_a[8];
    int64_t strides_b[8];
    int64_t out_strides[8];
};

struct TransposeParams {
    uint64_t n;
    uint32_t elem_sz, ndim, pad0;
    int64_t strides_a[8];
    int64_t out_strides[8];
};

struct SliceParams {
    uint64_t outer, out_axis, in_axis, inner, start;
    uint32_t elem_sz, pad0;
};

struct GluParams {
    uint64_t outer, half_dim, inner;
    uint32_t x_dt, y_dt, pad0;
};

struct SoftmaxParams {
    uint64_t outer;
    uint32_t axis_dim;
    uint64_t inner;
    uint32_t x_dt, y_dt, is_log;
};

struct RopeParams {
    uint32_t B, H, T, D;
    uint32_t half_dim, rotary_dim;
    int64_t rope_offset;
    uint32_t is_bthd, interleaved, has_dyn_pos;
    uint32_t x_dt, pos_dt, y_dt;
};

struct KvUpdateParams {
    uint64_t outer, count, t_new, max_len, pos, skip, inner;
    uint32_t elem_sz, use_dev_state;
};

struct KvMatParams {
    uint64_t outer, cur_len, max_len, start, inner;
    uint32_t elem_sz, use_dev_state;
};

struct SdpaParams {
    uint32_t B, H, H_kv, T_q, T_kv, D, D_v;
    uint32_t k_stride, v_stride, k_start, v_start;
    float scale;
    uint32_t causal, upper_left, has_mask, use_dev_state;
    uint32_t q_dt, k_dt, v_dt, m_dt, o_dt;
    int64_t m_stride[4];
};

struct Conv1dParams {
    uint32_t B, C_in, C_out, L_in, L_out, K_w;
    uint32_t stride, pad, dil, groups, pad_mode;
    uint32_t x_dt, w_dt, b_dt, y_dt, has_bias;
};

struct MatmulParams {
    uint32_t batch_count, M, N, K;
    uint32_t trans_a, trans_b;
    float scale;
    uint32_t a_dt, b_dt, o_dt, batch_ndim, pad0;
    int64_t batch_out_strides[8];
    int64_t batch_strides_a[8];
    int64_t batch_strides_b[8];
};

// ============================================================================
// Device Helpers
// ============================================================================

__device__ __forceinline__ float bf16_to_f32_d(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_d(float v) {
    uint32_t x = __float_as_uint(v);
    if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    }
    uint32_t bias = 0x00007FFFu + ((x >> 16) & 1u);
    return static_cast<uint16_t>((x + bias) >> 16);
}

__device__ __forceinline__ float load_f32_d(const uint8_t* ptr, uint64_t idx, uint32_t dt) {
    if (dt == 0u) return __ldg(reinterpret_cast<const float*>(ptr) + idx);
    if (dt == 1u) return __half2float(__ldg(reinterpret_cast<const __half*>(ptr) + idx));
    if (dt == 2u) return bf16_to_f32_d(__ldg(reinterpret_cast<const uint16_t*>(ptr) + idx));
    if (dt == 3u) return static_cast<float>(__ldg(reinterpret_cast<const int8_t*>(ptr) + idx));
    if (dt == 4u) return static_cast<float>(__ldg(ptr + idx));
    if (dt == 5u) return static_cast<float>(__ldg(reinterpret_cast<const int32_t*>(ptr) + idx));
    return static_cast<float>(__ldg(reinterpret_cast<const int64_t*>(ptr) + idx));
}

__device__ __forceinline__ void store_f32_d(uint8_t* ptr, uint64_t idx, uint32_t dt, float v) {
    if (dt == 0u) {
        reinterpret_cast<float*>(ptr)[idx] = v;
    } else if (dt == 1u) {
        reinterpret_cast<__half*>(ptr)[idx] = __float2half_rn(v);
    } else if (dt == 2u) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_d(v);
    } else if (dt == 5u) {
        reinterpret_cast<int32_t*>(ptr)[idx] = static_cast<int32_t>(v);
    } else if (dt == 6u) {
        reinterpret_cast<int64_t*>(ptr)[idx] = static_cast<int64_t>(v);
    }
}

__device__ __forceinline__ float load_scale_clamped_d(const uint8_t* ptr, uint64_t idx, uint32_t dt) {
    float s = (dt == 1u) ? __half2float(__ldg(reinterpret_cast<const __half*>(ptr) + idx))
                         : load_f32_d(ptr, idx, dt);
    float min_s = (dt == 1u) ? 5.960464477539063e-8f : 1e-12f;
    return fmaxf(s, min_s);
}

__device__ __forceinline__ float apply_act_d(float v, uint32_t act) {
    if (act == 1u) return v / (1.0f + __expf(-v));
    if (act == 2u) return 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    if (act == 3u) {
        float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        return 0.5f * v * (1.0f + tanhf(c));
    }
    if (act == 4u) return fmaxf(v, 0.0f);
    return v;
}

__device__ __forceinline__ float warp_sum_d(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ void write_linear_out_d(
    uint8_t* y0, uint8_t* y1, uint8_t* y2,
    const uint8_t* res_ptr,
    uint32_t m, uint32_t n, uint32_t N0, uint32_t N1, uint32_t N_tot,
    uint32_t out_dt, uint32_t res_dt,
    uint32_t fused_act, uint32_t fused_res, float res_alpha,
    float v
) {
    if (fused_res != 0u) {
        uint64_t ridx = uint64_t(m) * uint64_t(N_tot) + uint64_t(n);
        v = fmaf(res_alpha, load_f32_d(res_ptr, ridx, res_dt), v);
    }
    if (fused_act != 0u) v = apply_act_d(v, fused_act);
    if (n < N0) {
        store_f32_d(y0, uint64_t(m) * uint64_t(N0) + uint64_t(n), out_dt, v);
    } else if (n < N0 + N1) {
        store_f32_d(y1, uint64_t(m) * uint64_t(N1) + uint64_t(n - N0), out_dt, v);
    } else {
        uint32_t N2 = N_tot - N0 - N1;
        store_f32_d(y2, uint64_t(m) * uint64_t(N2) + uint64_t(n - N0 - N1), out_dt, v);
    }
}

// ============================================================================
// 1. Copy Bytes
// ============================================================================

__global__ void kiri_cuda_copy_bytes(const uint8_t* src, uint8_t* dst, uint64_t n_bytes) {
    uint64_t off4 = uint64_t(blockIdx.x * blockDim.x + threadIdx.x) * 4ul;
    if (off4 + 4ul <= n_bytes) {
        *reinterpret_cast<uint32_t*>(dst + off4) = *reinterpret_cast<const uint32_t*>(src + off4);
    } else {
        for (uint64_t i = off4; i < n_bytes; ++i) dst[i] = src[i];
    }
}

// ============================================================================
// 2. Split-K Reduction (writes bias + epilogue + direct horizontal scatter)
// ============================================================================

__global__ void kiri_cuda_splitk_reduce(
    const float* __restrict__ partial,
    const uint8_t* __restrict__ bias,
    uint8_t* y0, uint8_t* y1, uint8_t* y2,
    const uint8_t* __restrict__ res_ptr,
    LinearParams p
) {
    uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= p.N) return;
    float sum = p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.0f;
    for (uint32_t s = 0u; s < p.split_k; ++s) {
        sum += partial[uint64_t(s) * uint64_t(p.N) + n];
    }
    write_linear_out_d(y0, y1, y2, res_ptr, 0u, n, p.N0, p.N1, p.N,
                       p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, sum);
}

// ============================================================================
// 3. W4 Linear: Split-K M==1 GEMV (2 rows/warp, 8 rows/block), MN (2..8), WMMA (M>8)
// ============================================================================

// When split_k == 1, writes directly to y0/y1/y2. When split_k > 1, writes partials[s * N + n].
// Uses uint4 (32 nibbles/lane) when K >= 4096 || split_k == 1, or uint32 (8 nibbles/lane)
// when split_k > 1 so smaller K (e.g. K=1024 on Qwen3-0.6B) saturates all 32 warp lanes.
__global__ void kiri_cuda_w4_gemv_m1_splitk(
    const float* __restrict__ x,
    const uint8_t* __restrict__ qw,
    const uint8_t* __restrict__ scales,
    const uint8_t* __restrict__ bias,
    uint8_t* y0, uint8_t* y1, uint8_t* y2,
    const uint8_t* __restrict__ res_ptr,
    float* __restrict__ partials,
    LinearParams p
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t base_n = (blockIdx.x * 4u + warp_id) * 2u;
    const uint32_t s_idx = blockIdx.y;
    if (base_n >= p.N) return;

    const bool full2 = (base_n + 2u <= p.N);
    const bool fast_pow2 = full2 && ((p.K & 31u) == 0u) && ((p.packed_stride & 15u) == 0u) &&
                           (p.g_shift > 0u) && (p.group_size >= 32u);

    if (fast_pow2 && p.split_k == 1u) {
        const uint32_t n_chunks = p.K >> 5u; // 32 nibbles per uint4
        const uint4* r0 = reinterpret_cast<const uint4*>(qw + uint64_t(base_n + 0u) * p.packed_stride);
        const uint4* r1 = reinterpret_cast<const uint4*>(qw + uint64_t(base_n + 1u) * p.packed_stride);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const __half* s_h = reinterpret_cast<const __half*>(scales);
        const float* s_f = reinterpret_cast<const float*>(scales);
        const bool s_is_f16 = (p.s_dt == 1u);

        float a0 = 0.0f, a1 = 0.0f;
        for (uint32_t ch = lane; ch < n_chunks; ch += 32u) {
            uint32_t gi = (ch << 5u) >> p.g_shift;
            uint4 pk0 = __ldg(r0 + ch);
            uint4 pk1 = __ldg(r1 + ch);

            float d0 = 0.0f, d1 = 0.0f, xs = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t v0 = (w == 0u) ? pk0.x : (w == 1u ? pk0.y : (w == 2u ? pk0.z : pk0.w));
                uint32_t v1 = (w == 0u) ? pk1.x : (w == 1u ? pk1.y : (w == 2u ? pk1.z : pk1.w));
                float4 xa = __ldg(x4 + ch * 8u + w * 2u);
                float4 xb = __ldg(x4 + ch * 8u + w * 2u + 1u);
                xs += (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
                d0 = fmaf(float(v0 & 0xFu), xa.x, d0);
                d0 = fmaf(float((v0 >> 4u) & 0xFu), xa.y, d0);
                d0 = fmaf(float((v0 >> 8u) & 0xFu), xa.z, d0);
                d0 = fmaf(float((v0 >> 12u) & 0xFu), xa.w, d0);
                d0 = fmaf(float((v0 >> 16u) & 0xFu), xb.x, d0);
                d0 = fmaf(float((v0 >> 20u) & 0xFu), xb.y, d0);
                d0 = fmaf(float((v0 >> 24u) & 0xFu), xb.z, d0);
                d0 = fmaf(float((v0 >> 28u) & 0xFu), xb.w, d0);

                d1 = fmaf(float(v1 & 0xFu), xa.x, d1);
                d1 = fmaf(float((v1 >> 4u) & 0xFu), xa.y, d1);
                d1 = fmaf(float((v1 >> 8u) & 0xFu), xa.z, d1);
                d1 = fmaf(float((v1 >> 12u) & 0xFu), xa.w, d1);
                d1 = fmaf(float((v1 >> 16u) & 0xFu), xb.x, d1);
                d1 = fmaf(float((v1 >> 20u) & 0xFu), xb.y, d1);
                d1 = fmaf(float((v1 >> 24u) & 0xFu), xb.z, d1);
                d1 = fmaf(float((v1 >> 28u) & 0xFu), xb.w, d1);
            }
            float sc0 = s_is_f16 ? fmaxf(__half2float(__ldg(s_h + uint64_t(base_n + 0u) * p.n_g + gi)), 5.960464477539063e-8f)
                                 : fmaxf(__ldg(s_f + uint64_t(base_n + 0u) * p.n_g + gi), 1e-12f);
            float sc1 = s_is_f16 ? fmaxf(__half2float(__ldg(s_h + uint64_t(base_n + 1u) * p.n_g + gi)), 5.960464477539063e-8f)
                                 : fmaxf(__ldg(s_f + uint64_t(base_n + 1u) * p.n_g + gi), 1e-12f);
            a0 = fmaf(sc0, fmaf(-8.0f, xs, d0), a0);
            a1 = fmaf(sc1, fmaf(-8.0f, xs, d1), a1);
        }
        a0 = warp_sum_d(a0);
        a1 = warp_sum_d(a1);
        if (lane == 0u) {
            float b0 = p.has_bias ? load_f32_d(bias, base_n + 0u, p.b_dt) : 0.0f;
            float b1 = p.has_bias ? load_f32_d(bias, base_n + 1u, p.b_dt) : 0.0f;
            write_linear_out_d(y0, y1, y2, res_ptr, 0u, base_n + 0u, p.N0, p.N1, p.N,
                               p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, a0 + b0);
            write_linear_out_d(y0, y1, y2, res_ptr, 0u, base_n + 1u, p.N0, p.N1, p.N,
                               p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, a1 + b1);
        }
        return;
    }

    // Split-K path using uint32 (8 nibbles/lane) for 100% lane utilization even at K=1024
    const bool u32_ok = ((p.K & 7u) == 0u) && ((p.packed_stride & 3u) == 0u) && (p.g_shift > 0u) && (p.group_size >= 8u);
    const uint32_t n_rows = full2 ? 2u : 1u;
    if (u32_ok) {
        const uint32_t n_ch = p.K >> 3u;
        const uint32_t ch_per = (n_ch + p.split_k - 1u) / p.split_k;
        const uint32_t ch0 = s_idx * ch_per;
        const uint32_t ch1 = (ch0 + ch_per < n_ch) ? (ch0 + ch_per) : n_ch;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float acc[2] = {0.0f, 0.0f};
        for (uint32_t ch = ch0 + lane; ch < ch1; ch += 32u) {
            uint32_t gi = (ch << 3u) >> p.g_shift;
            float4 xa = __ldg(x4 + ch * 2u);
            float4 xb = __ldg(x4 + ch * 2u + 1u);
            float xs = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
            for (uint32_t r = 0u; r < n_rows; ++r) {
                uint32_t n = base_n + r;
                const uint32_t* rw = reinterpret_cast<const uint32_t*>(qw + uint64_t(n) * p.packed_stride);
                uint32_t v = __ldg(rw + ch);
                float d = fmaf(float(v & 0xFu), xa.x, 0.0f);
                d = fmaf(float((v >> 4u) & 0xFu), xa.y, d);
                d = fmaf(float((v >> 8u) & 0xFu), xa.z, d);
                d = fmaf(float((v >> 12u) & 0xFu), xa.w, d);
                d = fmaf(float((v >> 16u) & 0xFu), xb.x, d);
                d = fmaf(float((v >> 20u) & 0xFu), xb.y, d);
                d = fmaf(float((v >> 24u) & 0xFu), xb.z, d);
                d = fmaf(float((v >> 28u) & 0xFu), xb.w, d);
                float sc = load_scale_clamped_d(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
                acc[r] = fmaf(sc, fmaf(-8.0f, xs, d), acc[r]);
            }
        }
        for (uint32_t r = 0u; r < n_rows; ++r) {
            float v = warp_sum_d(acc[r]);
            if (lane == 0u) {
                uint32_t n = base_n + r;
                if (p.split_k > 1u) {
                    partials[uint64_t(s_idx) * uint64_t(p.N) + n] = v;
                } else {
                    float bv = p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.0f;
                    write_linear_out_d(y0, y1, y2, res_ptr, 0u, n, p.N0, p.N1, p.N,
                                       p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v + bv);
                }
            }
        }
        return;
    }

    // Scalar tail fallback (odd K or non-pow2 group_size)
    const uint32_t gs = (p.group_size > 0u) ? p.group_size : p.K;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        uint32_t n = base_n + r;
        const uint8_t* row = qw + uint64_t(n) * p.packed_stride;
        float acc = 0.0f;
        for (uint32_t gi = s_idx; gi < p.n_g; gi += p.split_k) {
            uint32_t c0 = gi * gs;
            uint32_t c1 = (c0 + gs < p.K) ? (c0 + gs) : p.K;
            float sc = load_scale_clamped_d(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
            float gd = 0.0f, gx = 0.0f;
            for (uint32_t j = c0 + lane; j < c1; j += 32u) {
                uint8_t b = __ldg(row + (j >> 1u));
                uint32_t nib = ((j & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
                float xv = __ldg(x + j);
                gd = fmaf(float(nib), xv, gd);
                gx += xv;
            }
            acc = fmaf(sc, fmaf(-8.0f, gx, gd), acc);
        }
        acc = warp_sum_d(acc);
        if (lane == 0u) {
            if (p.split_k > 1u) {
                partials[uint64_t(s_idx) * uint64_t(p.N) + n] = acc;
            } else {
                float bv = p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.0f;
                write_linear_out_d(y0, y1, y2, res_ptr, 0u, n, p.N0, p.N1, p.N,
                                   p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, acc + bv);
            }
        }
    }
}

__global__ void kiri_cuda_w4_gemv_mn(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ qw,
    const uint8_t* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    const uint8_t* __restrict__ bias,
    uint8_t* y0, uint8_t* y1, uint8_t* y2,
    const uint8_t* __restrict__ res_ptr,
    LinearParams p
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp_id;
    if (n >= p.N) return;
    const uint8_t* row = qw + uint64_t(n) * p.packed_stride;
    const uint32_t gs = (p.group_size > 0u) ? p.group_size : p.K;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t gi = 0u; gi < p.n_g; ++gi) {
        uint32_t c0 = gi * gs;
        uint32_t c1 = (c0 + gs < p.K) ? (c0 + gs) : p.K;
        float sc = load_scale_clamped_d(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
        float z = (p.sym != 0u) ? 8.0f : load_f32_d(zeros, uint64_t(n) * p.n_g + gi, p.z_dt);
        for (uint32_t j = c0 + lane; j < c1; j += 32u) {
            uint8_t b = __ldg(row + (j >> 1u));
            uint32_t nib = ((j & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            float w = (float(nib) - z) * sc;
            for (uint32_t m = 0u; m < p.M; ++m) {
                acc[m] = fmaf(w, load_f32_d(x, uint64_t(m) * p.K + j, p.x_dt), acc[m]);
            }
        }
    }
    float bv = p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.0f;
    for (uint32_t m = 0u; m < p.M; ++m) {
        float v = warp_sum_d(acc[m]);
        if (lane == 0u) {
            write_linear_out_d(y0, y1, y2, res_ptr, m, n, p.N0, p.N1, p.N,
                               p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v + bv);
        }
    }
}

// W4A16 TensorCore WMMA GEMM: BM=32, BN=32, BK=32, 4 warps (128 threads)
__global__ void kiri_cuda_w4_wmma_gemm(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ qw,
    const uint8_t* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    const uint8_t* __restrict__ bias,
    uint8_t* y0, uint8_t* y1, uint8_t* y2,
    const uint8_t* __restrict__ res_ptr,
    LinearParams p
) {
    const uint32_t m0 = blockIdx.y * 32u;
    const uint32_t n0 = blockIdx.x * 32u;
    const uint32_t tid = threadIdx.x;
    const uint32_t gs = (p.group_size > 0u) ? p.group_size : p.K;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __shared__ __half As[32 * 32];
    __shared__ __half Bs[32 * 32]; // [bn][bk], col_major load
    __shared__ float Cs[32 * 32];

    const uint32_t warp_id = tid >> 5;
    const uint32_t wm = (warp_id >> 1u) * 16u;
    const uint32_t wn = (warp_id & 1u) * 16u;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
    nvcuda::wmma::fill_fragment(c_frag, 0.0f);

    for (uint32_t k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            uint32_t lm = idx >> 5u, lk = idx & 31u;
            uint32_t gm = m0 + lm, gk = k0 + lk;
            float xv = (gm < p.M && gk < p.K) ? load_f32_d(x, uint64_t(gm) * p.K + gk, p.x_dt) : 0.0f;
            As[idx] = __float2half_rn(xv);
        }
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            uint32_t ln = idx >> 5u, lk = idx & 31u;
            uint32_t gn = n0 + ln, gk = k0 + lk;
            float w = 0.0f;
            if (gn < p.N && gk < p.K) {
                uint8_t b = __ldg(qw + uint64_t(gn) * p.packed_stride + (gk >> 1u));
                uint32_t nib = ((gk & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
                uint32_t gi = gk / gs;
                float sc = load_scale_clamped_d(scales, uint64_t(gn) * p.n_g + gi, p.s_dt);
                float z = (p.sym != 0u) ? 8.0f : load_f32_d(zeros, uint64_t(gn) * p.n_g + gi, p.z_dt);
                w = (float(nib) - z) * sc;
            }
            Bs[idx] = __float2half_rn(w);
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::load_matrix_sync(a_frag, As + wm * 32u + kk, 32);
            nvcuda::wmma::load_matrix_sync(b_frag, Bs + wn * 32u + kk, 32);
            nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }
    nvcuda::wmma::store_matrix_sync(Cs + wm * 32u + wn, c_frag, 32, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        uint32_t lm = idx >> 5u, ln = idx & 31u;
        uint32_t gm = m0 + lm, gn = n0 + ln;
        if (gm < p.M && gn < p.N) {
            float v = Cs[idx] + (p.has_bias ? load_f32_d(bias, gn, p.b_dt) : 0.0f);
            write_linear_out_d(y0, y1, y2, res_ptr, gm, gn, p.N0, p.N1, p.N,
                               p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v);
        }
    }
#else
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        uint32_t gm = m0 + (idx >> 5u), gn = n0 + (idx & 31u);
        if (gm < p.M && gn < p.N) {
            float acc = p.has_bias ? load_f32_d(bias, gn, p.b_dt) : 0.0f;
            for (uint32_t k = 0u; k < p.K; ++k) {
                uint8_t b = __ldg(qw + uint64_t(gn) * p.packed_stride + (k >> 1u));
                uint32_t nib = ((k & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
                uint32_t gi = k / gs;
                float sc = load_scale_clamped_d(scales, uint64_t(gn) * p.n_g + gi, p.s_dt);
                float z = (p.sym != 0u) ? 8.0f : load_f32_d(zeros, uint64_t(gn) * p.n_g + gi, p.z_dt);
                acc = fmaf(load_f32_d(x, uint64_t(gm) * p.K + k, p.x_dt), (float(nib) - z) * sc, acc);
            }
            write_linear_out_d(y0, y1, y2, res_ptr, gm, gn, p.N0, p.N1, p.N,
                               p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, acc);
        }
    }
#endif
}

// ============================================================================
// 4. W8 Linear: Split-K M==1 GEMV, MN (2..8), WMMA (M>8)
// ============================================================================

__global__ void kiri_cuda_w8_gemv_m1_splitk(
    const uint8_t* __restrict__ x,
    const int8_t* __restrict__ qw,
    const uint8_t* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    const uint8_t* __restrict__ bias,
    uint8_t* y0, uint8_t* y1, uint8_t* y2,
    const uint8_t* __restrict__ res_ptr,
    float* __restrict__ partials,
    LinearParams p
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t base_n = (blockIdx.x * 4u + warp_id) * 2u;
    const uint32_t s_idx = blockIdx.y;
    if (base_n >= p.N) return;
    const uint32_t n_rows = (base_n + 2u <= p.N) ? 2u : 1u;

    const bool fast_i4 = (p.x_dt == 0u) && (p.sym != 0u) && ((p.K & 15u) == 0u) && (p.g_shift > 0u) && (p.group_size >= 16u);
    if (fast_i4) {
        const uint32_t n_ch = p.K >> 4u;
        const uint32_t ch_per = (n_ch + p.split_k - 1u) / p.split_k;
        const uint32_t ch0 = s_idx * ch_per;
        const uint32_t ch1 = (ch0 + ch_per < n_ch) ? (ch0 + ch_per) : n_ch;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float acc[2] = {0.0f, 0.0f};
        for (uint32_t ch = ch0 + lane; ch < ch1; ch += 32u) {
            uint32_t gi = (ch << 4u) >> p.g_shift;
            float4 xa = __ldg(x4 + ch * 4u + 0u);
            float4 xb = __ldg(x4 + ch * 4u + 1u);
            float4 xc = __ldg(x4 + ch * 4u + 2u);
            float4 xd = __ldg(x4 + ch * 4u + 3u);
            for (uint32_t r = 0u; r < n_rows; ++r) {
                uint32_t n = base_n + r;
                const int4* rw = reinterpret_cast<const int4*>(qw + uint64_t(n) * p.K);
                int4 pk = __ldg(rw + ch);
                const int8_t* bytes = reinterpret_cast<const int8_t*>(&pk);
                float d = float(bytes[0]) * xa.x + float(bytes[1]) * xa.y + float(bytes[2]) * xa.z + float(bytes[3]) * xa.w
                        + float(bytes[4]) * xb.x + float(bytes[5]) * xb.y + float(bytes[6]) * xb.z + float(bytes[7]) * xb.w
                        + float(bytes[8]) * xc.x + float(bytes[9]) * xc.y + float(bytes[10]) * xc.z + float(bytes[11]) * xc.w
                        + float(bytes[12]) * xd.x + float(bytes[13]) * xd.y + float(bytes[14]) * xd.z + float(bytes[15]) * xd.w;
                float sc = load_scale_clamped_d(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
                acc[r] = fmaf(sc, d, acc[r]);
            }
        }
        for (uint32_t r = 0u; r < n_rows; ++r) {
            float v = warp_sum_d(acc[r]);
            if (lane == 0u) {
                uint32_t n = base_n + r;
                if (p.split_k > 1u) {
                    partials[uint64_t(s_idx) * uint64_t(p.N) + n] = v;
                } else {
                    float bv = p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.0f;
                    write_linear_out_d(y0, y1, y2, res_ptr, 0u, n, p.N0, p.N1, p.N,
                                       p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v + bv);
                }
            }
        }
        return;
    }

    const uint32_t gs = (p.group_size > 0u) ? p.group_size : p.K;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        uint32_t n = base_n + r;
        const int8_t* row = qw + uint64_t(n) * p.K;
        float acc = 0.0f;
        for (uint32_t gi = s_idx; gi < p.n_g; gi += p.split_k) {
            uint32_t c0 = gi * gs;
            uint32_t c1 = (c0 + gs < p.K) ? (c0 + gs) : p.K;
            float sc = load_scale_clamped_d(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
            float z = (p.sym != 0u) ? 0.0f : load_f32_d(zeros, uint64_t(n) * p.n_g + gi, p.z_dt);
            float gd = 0.0f, gx = 0.0f;
            for (uint32_t j = c0 + lane; j < c1; j += 32u) {
                float xv = load_f32_d(x, j, p.x_dt);
                gd = fmaf(float(__ldg(row + j)), xv, gd);
                if (p.sym == 0u) gx += xv;
            }
            acc = fmaf(sc, (p.sym != 0u) ? gd : fmaf(-z, gx, gd), acc);
        }
        acc = warp_sum_d(acc);
        if (lane == 0u) {
            if (p.split_k > 1u) {
                partials[uint64_t(s_idx) * uint64_t(p.N) + n] = acc;
            } else {
                float bv = p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.0f;
                write_linear_out_d(y0, y1, y2, res_ptr, 0u, n, p.N0, p.N1, p.N,
                                   p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, acc + bv);
            }
        }
    }
}

__global__ void kiri_cuda_w8_gemv_mn(
    const uint8_t* __restrict__ x,
    const int8_t* __restrict__ qw,
    const uint8_t* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    const uint8_t* __restrict__ bias,
    uint8_t* y0, uint8_t* y1, uint8_t* y2,
    const uint8_t* __restrict__ res_ptr,
    LinearParams p
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp_id;
    if (n >= p.N) return;
    const int8_t* row = qw + uint64_t(n) * p.K;
    const uint32_t gs = (p.group_size > 0u) ? p.group_size : p.K;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t gi = 0u; gi < p.n_g; ++gi) {
        uint32_t c0 = gi * gs;
        uint32_t c1 = (c0 + gs < p.K) ? (c0 + gs) : p.K;
        float sc = load_scale_clamped_d(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
        float z = (p.sym != 0u) ? 0.0f : load_f32_d(zeros, uint64_t(n) * p.n_g + gi, p.z_dt);
        for (uint32_t j = c0 + lane; j < c1; j += 32u) {
            float w = (float(__ldg(row + j)) - z) * sc;
            for (uint32_t m = 0u; m < p.M; ++m) {
                acc[m] = fmaf(w, load_f32_d(x, uint64_t(m) * p.K + j, p.x_dt), acc[m]);
            }
        }
    }
    float bv = p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.0f;
    for (uint32_t m = 0u; m < p.M; ++m) {
        float v = warp_sum_d(acc[m]);
        if (lane == 0u) {
            write_linear_out_d(y0, y1, y2, res_ptr, m, n, p.N0, p.N1, p.N,
                               p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v + bv);
        }
    }
}

__global__ void kiri_cuda_w8_wmma_gemm(
    const uint8_t* __restrict__ x,
    const int8_t* __restrict__ qw,
    const uint8_t* __restrict__ scales,
    const uint8_t* __restrict__ zeros,
    const uint8_t* __restrict__ bias,
    uint8_t* y0, uint8_t* y1, uint8_t* y2,
    const uint8_t* __restrict__ res_ptr,
    LinearParams p
) {
    const uint32_t m0 = blockIdx.y * 32u;
    const uint32_t n0 = blockIdx.x * 32u;
    const uint32_t tid = threadIdx.x;
    const uint32_t gs = (p.group_size > 0u) ? p.group_size : p.K;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __shared__ __half As[32 * 32];
    __shared__ __half Bs[32 * 32];
    __shared__ float Cs[32 * 32];
    const uint32_t warp_id = tid >> 5;
    const uint32_t wm = (warp_id >> 1u) * 16u;
    const uint32_t wn = (warp_id & 1u) * 16u;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
    nvcuda::wmma::fill_fragment(c_frag, 0.0f);

    for (uint32_t k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            uint32_t gm = m0 + (idx >> 5u), gk = k0 + (idx & 31u);
            As[idx] = __float2half_rn((gm < p.M && gk < p.K) ? load_f32_d(x, uint64_t(gm) * p.K + gk, p.x_dt) : 0.0f);
        }
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            uint32_t gn = n0 + (idx >> 5u), gk = k0 + (idx & 31u);
            float w = 0.0f;
            if (gn < p.N && gk < p.K) {
                uint32_t gi = gk / gs;
                float sc = load_scale_clamped_d(scales, uint64_t(gn) * p.n_g + gi, p.s_dt);
                float z = (p.sym != 0u) ? 0.0f : load_f32_d(zeros, uint64_t(gn) * p.n_g + gi, p.z_dt);
                w = (float(__ldg(qw + uint64_t(gn) * p.K + gk)) - z) * sc;
            }
            Bs[idx] = __float2half_rn(w);
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::load_matrix_sync(a_frag, As + wm * 32u + kk, 32);
            nvcuda::wmma::load_matrix_sync(b_frag, Bs + wn * 32u + kk, 32);
            nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }
    nvcuda::wmma::store_matrix_sync(Cs + wm * 32u + wn, c_frag, 32, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        uint32_t gm = m0 + (idx >> 5u), gn = n0 + (idx & 31u);
        if (gm < p.M && gn < p.N) {
            float v = Cs[idx] + (p.has_bias ? load_f32_d(bias, gn, p.b_dt) : 0.0f);
            write_linear_out_d(y0, y1, y2, res_ptr, gm, gn, p.N0, p.N1, p.N,
                               p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v);
        }
    }
#else
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        uint32_t gm = m0 + (idx >> 5u), gn = n0 + (idx & 31u);
        if (gm < p.M && gn < p.N) {
            float acc = p.has_bias ? load_f32_d(bias, gn, p.b_dt) : 0.0f;
            for (uint32_t k = 0u; k < p.K; ++k) {
                uint32_t gi = k / gs;
                float sc = load_scale_clamped_d(scales, uint64_t(gn) * p.n_g + gi, p.s_dt);
                float z = (p.sym != 0u) ? 0.0f : load_f32_d(zeros, uint64_t(gn) * p.n_g + gi, p.z_dt);
                acc = fmaf(load_f32_d(x, uint64_t(gm) * p.K + k, p.x_dt), (float(__ldg(qw + uint64_t(gn) * p.K + k)) - z) * sc, acc);
            }
            write_linear_out_d(y0, y1, y2, res_ptr, gm, gn, p.N0, p.N1, p.N,
                               p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, acc);
        }
    }
#endif
}

// ============================================================================
// 5. Dense Linear, E8 Linear (k=2,3,4 LUT) & Shared FWHT
// ============================================================================

__global__ void kiri_cuda_dense_gemv_m1(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ bias,
    uint8_t* y,
    const uint8_t* __restrict__ res_ptr,
    LinearParams p
) {
    const uint32_t n = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (n >= p.N) return;
    float acc = 0.0f;
    for (uint32_t k = lane; k < p.K; k += 32u) {
        acc = fmaf(load_f32_d(x, k, p.x_dt), load_f32_d(w, uint64_t(n) * p.K + k, p.s_dt), acc);
    }
    acc = warp_sum_d(acc);
    if (lane == 0u) {
        float v = acc + (p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.0f);
        if (p.fused_res != 0u) v = fmaf(p.res_alpha, load_f32_d(res_ptr, n, p.res_dt), v);
        if (p.fused_act != 0u) v = apply_act_d(v, p.fused_act);
        store_f32_d(y, n, p.out_dt, v);
    }
}

__global__ void kiri_cuda_dense_wmma_gemm(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ bias,
    uint8_t* y,
    const uint8_t* __restrict__ res_ptr,
    LinearParams p
) {
    const uint32_t m0 = blockIdx.y * 32u;
    const uint32_t n0 = blockIdx.x * 32u;
    const uint32_t tid = threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __shared__ __half As[32 * 32];
    __shared__ __half Bs[32 * 32];
    __shared__ float Cs[32 * 32];
    const uint32_t warp_id = tid >> 5;
    const uint32_t wm = (warp_id >> 1u) * 16u;
    const uint32_t wn = (warp_id & 1u) * 16u;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
    nvcuda::wmma::fill_fragment(c_frag, 0.0f);
    for (uint32_t k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            uint32_t gm = m0 + (idx >> 5u), gk = k0 + (idx & 31u);
            As[idx] = __float2half_rn((gm < p.M && gk < p.K) ? load_f32_d(x, uint64_t(gm) * p.K + gk, p.x_dt) : 0.0f);
        }
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            uint32_t gn = n0 + (idx >> 5u), gk = k0 + (idx & 31u);
            Bs[idx] = __float2half_rn((gn < p.N && gk < p.K) ? load_f32_d(w, uint64_t(gn) * p.K + gk, p.s_dt) : 0.0f);
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::load_matrix_sync(a_frag, As + wm * 32u + kk, 32);
            nvcuda::wmma::load_matrix_sync(b_frag, Bs + wn * 32u + kk, 32);
            nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }
    nvcuda::wmma::store_matrix_sync(Cs + wm * 32u + wn, c_frag, 32, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        uint32_t gm = m0 + (idx >> 5u), gn = n0 + (idx & 31u);
        if (gm < p.M && gn < p.N) {
            float v = Cs[idx] + (p.has_bias ? load_f32_d(bias, gn, p.b_dt) : 0.0f);
            uint64_t oidx = uint64_t(gm) * p.N + gn;
            if (p.fused_res != 0u) v = fmaf(p.res_alpha, load_f32_d(res_ptr, oidx, p.res_dt), v);
            if (p.fused_act != 0u) v = apply_act_d(v, p.fused_act);
            store_f32_d(y, oidx, p.out_dt, v);
        }
    }
#else
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        uint32_t gm = m0 + (idx >> 5u), gn = n0 + (idx & 31u);
        if (gm < p.M && gn < p.N) {
            float acc = p.has_bias ? load_f32_d(bias, gn, p.b_dt) : 0.0f;
            for (uint32_t k = 0u; k < p.K; ++k) {
                acc = fmaf(load_f32_d(x, uint64_t(gm) * p.K + k, p.x_dt), load_f32_d(w, uint64_t(gn) * p.K + k, p.s_dt), acc);
            }
            uint64_t oidx = uint64_t(gm) * p.N + gn;
            if (p.fused_res != 0u) acc = fmaf(p.res_alpha, load_f32_d(res_ptr, oidx, p.res_dt), acc);
            if (p.fused_act != 0u) acc = apply_act_d(acc, p.fused_act);
            store_f32_d(y, oidx, p.out_dt, acc);
        }
    }
#endif
}

__device__ __forceinline__ uint32_t unpack_e8_code_d(const uint8_t* row_ptr, uint32_t b, uint32_t k_level) {
    if (k_level == 4u) return uint32_t(reinterpret_cast<const uint16_t*>(row_ptr)[b]);
    if (k_level == 2u) return uint32_t(row_ptr[b]);
    uint32_t off = (b >> 1u) * 3u;
    if ((b & 1u) == 0u) return uint32_t(row_ptr[off]) | (uint32_t(row_ptr[off + 1u] & 0x0Fu) << 8u);
    return (uint32_t(row_ptr[off + 1u]) >> 4u) | (uint32_t(row_ptr[off + 2u]) << 4u);
}

__global__ void kiri_cuda_e8_gemv_m1(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const uint8_t* __restrict__ bias,
    const float4* __restrict__ lut_f4,
    uint8_t* y,
    const uint8_t* __restrict__ res_ptr,
    E8Params p
) {
    const uint32_t n = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (n >= p.N) return;
    const uint8_t* row_ptr = codes + uint64_t(n) * p.row_bytes;
    float acc = 0.0f;
    for (uint32_t b = lane; b < p.B_blk; b += 32u) {
        uint32_t code = unpack_e8_code_d(row_ptr, b, p.k_level);
        uint32_t gi = b / p.g_blk;
        float sc = load_scale_clamped_d(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
        float4 lo = __ldg(lut_f4 + code * 2u);
        float4 hi = __ldg(lut_f4 + code * 2u + 1u);
        uint32_t k = b * 8u;
        float d = lo.x * load_f32_d(x, k + 0u, p.x_dt) + lo.y * load_f32_d(x, k + 1u, p.x_dt)
                + lo.z * load_f32_d(x, k + 2u, p.x_dt) + lo.w * load_f32_d(x, k + 3u, p.x_dt)
                + hi.x * load_f32_d(x, k + 4u, p.x_dt) + hi.y * load_f32_d(x, k + 5u, p.x_dt)
                + hi.z * load_f32_d(x, k + 6u, p.x_dt) + hi.w * load_f32_d(x, k + 7u, p.x_dt);
        acc = fmaf(sc, d, acc);
    }
    acc = warp_sum_d(acc);
    if (lane == 0u) {
        float v = acc + (p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.0f);
        if (p.fused_res != 0u) v = fmaf(p.res_alpha, load_f32_d(res_ptr, n, p.res_dt), v);
        if (p.fused_act != 0u) v = apply_act_d(v, p.fused_act);
        store_f32_d(y, n, p.out_dt, v);
    }
}

__global__ void kiri_cuda_e8_wmma_gemm(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const uint8_t* __restrict__ bias,
    const float4* __restrict__ lut_f4,
    uint8_t* y,
    const uint8_t* __restrict__ res_ptr,
    E8Params p
) {
    const uint32_t m0 = blockIdx.y * 32u;
    const uint32_t n0 = blockIdx.x * 32u;
    const uint32_t tid = threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __shared__ __half As[32 * 32];
    __shared__ __half Bs[32 * 32];
    __shared__ float Cs[32 * 32];
    const uint32_t warp_id = tid >> 5;
    const uint32_t wm = (warp_id >> 1u) * 16u;
    const uint32_t wn = (warp_id & 1u) * 16u;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
    nvcuda::wmma::fill_fragment(c_frag, 0.0f);
    for (uint32_t k0 = 0u; k0 < p.K; k0 += 32u) {
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            uint32_t gm = m0 + (idx >> 5u), gk = k0 + (idx & 31u);
            As[idx] = __float2half_rn((gm < p.M && gk < p.K) ? load_f32_d(x, uint64_t(gm) * p.K + gk, p.x_dt) : 0.0f);
        }
        // 32 rows * 4 blocks = 128 E8 blocks -> 1 block per thread
        {
            uint32_t ln = tid >> 2u;
            uint32_t lb = tid & 3u;
            uint32_t gn = n0 + ln;
            uint32_t gb = (k0 >> 3u) + lb;
            float4 lo = {0.f, 0.f, 0.f, 0.f}, hi = {0.f, 0.f, 0.f, 0.f};
            if (gn < p.N && gb < p.B_blk) {
                const uint8_t* rp = codes + uint64_t(gn) * p.row_bytes;
                uint32_t code = unpack_e8_code_d(rp, gb, p.k_level);
                uint32_t gi = gb / p.g_blk;
                float sc = load_scale_clamped_d(scales, uint64_t(gn) * p.n_g + gi, p.s_dt);
                float4 l0 = __ldg(lut_f4 + code * 2u);
                float4 l1 = __ldg(lut_f4 + code * 2u + 1u);
                lo = {l0.x * sc, l0.y * sc, l0.z * sc, l0.w * sc};
                hi = {l1.x * sc, l1.y * sc, l1.z * sc, l1.w * sc};
            }
            uint32_t off = ln * 32u + lb * 8u;
            Bs[off + 0u] = __float2half_rn(lo.x); Bs[off + 1u] = __float2half_rn(lo.y);
            Bs[off + 2u] = __float2half_rn(lo.z); Bs[off + 3u] = __float2half_rn(lo.w);
            Bs[off + 4u] = __float2half_rn(hi.x); Bs[off + 5u] = __float2half_rn(hi.y);
            Bs[off + 6u] = __float2half_rn(hi.z); Bs[off + 7u] = __float2half_rn(hi.w);
        }
        __syncthreads();
        for (uint32_t kk = 0u; kk < 32u; kk += 16u) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> a_frag;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> b_frag;
            nvcuda::wmma::load_matrix_sync(a_frag, As + wm * 32u + kk, 32);
            nvcuda::wmma::load_matrix_sync(b_frag, Bs + wn * 32u + kk, 32);
            nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }
    nvcuda::wmma::store_matrix_sync(Cs + wm * 32u + wn, c_frag, 32, nvcuda::wmma::mem_row_major);
    __syncthreads();
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        uint32_t gm = m0 + (idx >> 5u), gn = n0 + (idx & 31u);
        if (gm < p.M && gn < p.N) {
            float v = Cs[idx] + (p.has_bias ? load_f32_d(bias, gn, p.b_dt) : 0.0f);
            uint64_t oidx = uint64_t(gm) * p.N + gn;
            if (p.fused_res != 0u) v = fmaf(p.res_alpha, load_f32_d(res_ptr, oidx, p.res_dt), v);
            if (p.fused_act != 0u) v = apply_act_d(v, p.fused_act);
            store_f32_d(y, oidx, p.out_dt, v);
        }
    }
#else
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        uint32_t gm = m0 + (idx >> 5u), gn = n0 + (idx & 31u);
        if (gm < p.M && gn < p.N) {
            float acc = p.has_bias ? load_f32_d(bias, gn, p.b_dt) : 0.0f;
            const uint8_t* rp = codes + uint64_t(gn) * p.row_bytes;
            for (uint32_t b = 0u; b < p.B_blk; ++b) {
                uint32_t code = unpack_e8_code_d(rp, b, p.k_level);
                float sc = load_scale_clamped_d(scales, uint64_t(gn) * p.n_g + b / p.g_blk, p.s_dt);
                float4 l0 = __ldg(lut_f4 + code * 2u);
                float4 l1 = __ldg(lut_f4 + code * 2u + 1u);
                uint32_t k = b * 8u;
                float d = l0.x * load_f32_d(x, uint64_t(gm) * p.K + k + 0u, p.x_dt)
                        + l0.y * load_f32_d(x, uint64_t(gm) * p.K + k + 1u, p.x_dt)
                        + l0.z * load_f32_d(x, uint64_t(gm) * p.K + k + 2u, p.x_dt)
                        + l0.w * load_f32_d(x, uint64_t(gm) * p.K + k + 3u, p.x_dt)
                        + l1.x * load_f32_d(x, uint64_t(gm) * p.K + k + 4u, p.x_dt)
                        + l1.y * load_f32_d(x, uint64_t(gm) * p.K + k + 5u, p.x_dt)
                        + l1.z * load_f32_d(x, uint64_t(gm) * p.K + k + 6u, p.x_dt)
                        + l1.w * load_f32_d(x, uint64_t(gm) * p.K + k + 7u, p.x_dt);
                acc = fmaf(sc, d, acc);
            }
            uint64_t oidx = uint64_t(gm) * p.N + gn;
            if (p.fused_res != 0u) acc = fmaf(p.res_alpha, load_f32_d(res_ptr, oidx, p.res_dt), acc);
            if (p.fused_act != 0u) acc = apply_act_d(acc, p.fused_act);
            store_f32_d(y, oidx, p.out_dt, acc);
        }
    }
#endif
}

__global__ void kiri_cuda_dense_gemm_f32(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ bias,
    uint8_t* y,
    const uint8_t* __restrict__ res_ptr,
    LinearParams p
) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t m0 = blockIdx.y * 16u;
    const uint32_t n0 = blockIdx.x * 16u;
    const uint32_t gm = m0 + ty;
    const uint32_t gn = n0 + tx;
    float acc = 0.0f;
    for (uint32_t k0 = 0u; k0 < p.K; k0 += 16u) {
        const uint32_t gka = k0 + tx;
        As[ty][tx] = (gm < p.M && gka < p.K) ? load_f32_d(x, uint64_t(gm) * p.K + gka, p.x_dt) : 0.0f;
        const uint32_t wrow = n0 + ty;
        Bs[ty][tx] = (wrow < p.N && gka < p.K) ? load_f32_d(w, uint64_t(wrow) * p.K + gka, p.s_dt) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            acc = fmaf(As[ty][kk], Bs[tx][kk], acc);
        }
        __syncthreads();
    }
    if (gm < p.M && gn < p.N) {
        float v = acc + (p.has_bias ? load_f32_d(bias, gn, p.b_dt) : 0.0f);
        uint64_t oidx = uint64_t(gm) * p.N + gn;
        if (p.fused_res != 0u) v = fmaf(p.res_alpha, load_f32_d(res_ptr, oidx, p.res_dt), v);
        if (p.fused_act != 0u) v = apply_act_d(v, p.fused_act);
        store_f32_d(y, oidx, p.out_dt, v);
    }
}

__global__ void kiri_cuda_e8_gemm_f32(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const uint8_t* __restrict__ bias,
    const float4* __restrict__ lut_f4,
    uint8_t* y,
    const uint8_t* __restrict__ res_ptr,
    E8Params p
) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * 16u + tx;
    const uint32_t m0 = blockIdx.y * 16u;
    const uint32_t n0 = blockIdx.x * 16u;
    const uint32_t gm = m0 + ty;
    const uint32_t gn = n0 + tx;
    float acc = 0.0f;
    for (uint32_t k0 = 0u; k0 < p.K; k0 += 16u) {
        const uint32_t gka = k0 + tx;
        As[ty][tx] = (gm < p.M && gka < p.K) ? load_f32_d(x, uint64_t(gm) * p.K + gka, p.x_dt) : 0.0f;
        if (tid < 32u) {
            const uint32_t ln = tid >> 1u;
            const uint32_t lb = tid & 1u;
            const uint32_t rgn = n0 + ln;
            const uint32_t gb = (k0 >> 3u) + lb;
            float4 lo = {0.f, 0.f, 0.f, 0.f};
            float4 hi = {0.f, 0.f, 0.f, 0.f};
            if (rgn < p.N && gb < p.B_blk) {
                const uint8_t* rp = codes + uint64_t(rgn) * p.row_bytes;
                uint32_t code = unpack_e8_code_d(rp, gb, p.k_level);
                uint32_t gi = gb / p.g_blk;
                float sc = load_scale_clamped_d(scales, uint64_t(rgn) * p.n_g + gi, p.s_dt);
                float4 l0 = __ldg(lut_f4 + code * 2u);
                float4 l1 = __ldg(lut_f4 + code * 2u + 1u);
                lo = {l0.x * sc, l0.y * sc, l0.z * sc, l0.w * sc};
                hi = {l1.x * sc, l1.y * sc, l1.z * sc, l1.w * sc};
            }
            const uint32_t off = lb * 8u;
            Bs[ln][off + 0u] = lo.x; Bs[ln][off + 1u] = lo.y;
            Bs[ln][off + 2u] = lo.z; Bs[ln][off + 3u] = lo.w;
            Bs[ln][off + 4u] = hi.x; Bs[ln][off + 5u] = hi.y;
            Bs[ln][off + 6u] = hi.z; Bs[ln][off + 7u] = hi.w;
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t kk = 0u; kk < 16u; ++kk) {
            acc = fmaf(As[ty][kk], Bs[tx][kk], acc);
        }
        __syncthreads();
    }
    if (gm < p.M && gn < p.N) {
        float v = acc + (p.has_bias ? load_f32_d(bias, gn, p.b_dt) : 0.0f);
        uint64_t oidx = uint64_t(gm) * p.N + gn;
        if (p.fused_res != 0u) v = fmaf(p.res_alpha, load_f32_d(res_ptr, oidx, p.res_dt), v);
        if (p.fused_act != 0u) v = apply_act_d(v, p.fused_act);
        store_f32_d(y, oidx, p.out_dt, v);
    }
}

__global__ void kiri_cuda_shared_fwht(
    const uint8_t* __restrict__ x,
    const int8_t* __restrict__ signs,
    uint8_t* y,
    uint32_t M, uint32_t K, uint32_t blk,
    uint32_t x_dt, uint32_t y_dt, uint32_t has_signs, uint32_t inverse
) {
    __shared__ float buf[1024];
    const uint32_t n_b = K / blk;
    const uint32_t bid = blockIdx.x;
    if (bid >= M * n_b) return;
    const uint32_t row = bid / n_b;
    const uint32_t b_col = (bid % n_b) * blk;
    const uint64_t base = uint64_t(row) * K + b_col;
    const float inv_sqrt = rsqrtf(float(blk));
    for (uint32_t i = threadIdx.x; i < blk; i += blockDim.x) {
        float v = load_f32_d(x, base + i, x_dt);
        if (has_signs != 0u && inverse == 0u) v *= float(__ldg(signs + b_col + i));
        buf[i] = v;
    }
    __syncthreads();
    for (uint32_t h = 1u; h < blk; h <<= 1u) {
        for (uint32_t p = threadIdx.x; p < (blk >> 1u); p += blockDim.x) {
            uint32_t j = ((p / h) * (h << 1u)) + (p % h);
            float a = buf[j], b = buf[j + h];
            buf[j] = a + b;
            buf[j + h] = a - b;
        }
        __syncthreads();
    }
    for (uint32_t i = threadIdx.x; i < blk; i += blockDim.x) {
        float v = buf[i] * inv_sqrt;
        if (has_signs != 0u && inverse != 0u) v *= float(__ldg(signs + b_col + i));
        store_f32_d(y, base + i, y_dt, v);
    }
}

// ============================================================================
// 6. Embedding, Norms, Elementwise, Transpose, Slice, GLU, Softmax
// ============================================================================

__global__ void kiri_cuda_embedding(
    const uint8_t* __restrict__ indices,
    const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    uint8_t* out,
    EmbedParams p
) {
    uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m = blockIdx.y;
    if (d >= p.D || m >= p.M) return;
    int64_t idx = (p.idx_dt == 6u) ? reinterpret_cast<const int64_t*>(indices)[m]
                                   : static_cast<int64_t>(reinterpret_cast<const int32_t*>(indices)[m]);
    if (idx < 0 || uint64_t(idx) >= uint64_t(p.V)) {
        store_f32_d(out, uint64_t(m) * p.D + d, p.out_dt, 0.0f);
        return;
    }
    uint64_t urow = uint64_t(idx);
    float val = 0.0f;
    if (p.w_dt == 4u && p.has_scales != 0u) {
        uint64_t kp = (uint64_t(p.D) + 1ul) >> 1u;
        uint8_t byte = __ldg(weight + urow * kp + (d >> 1u));
        int q = int(((d & 1u) == 0u) ? (byte & 0xFu) : ((byte >> 4u) & 0xFu)) - 8;
        uint32_t gs = (p.group_size > 0u) ? p.group_size : p.D;
        uint32_t gi = (d / gs < p.n_g) ? (d / gs) : (p.n_g - 1u);
        val = float(q) * load_f32_d(scales, urow * p.n_g + gi, p.s_dt);
    } else if (p.w_dt == 3u && p.has_scales != 0u) {
        int q = int(__ldg(reinterpret_cast<const int8_t*>(weight) + urow * p.D + d));
        uint32_t gs = (p.group_size > 0u) ? p.group_size : p.D;
        uint32_t gi = (d / gs < p.n_g) ? (d / gs) : (p.n_g - 1u);
        val = float(q) * load_f32_d(scales, urow * p.n_g + gi, p.s_dt);
    } else {
        val = load_f32_d(weight, urow * p.D + d, p.w_dt);
    }
    store_f32_d(out, uint64_t(m) * p.D + d, p.out_dt, val);
}

__global__ void kiri_cuda_rms_norm(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    uint8_t* y,
    NormParams p
) {
    uint32_t m = blockIdx.x;
    if (m >= p.M) return;
    __shared__ float smem[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5, lane = tid & 31u;
    uint64_t base = uint64_t(m) * p.D;
    float sq = 0.0f;
    for (uint32_t i = tid; i < p.D; i += blockDim.x) {
        float v = load_f32_d(x, base + i, p.x_dt);
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum_d(sq);
    if (lane == 0u) smem[warp_id] = sq;
    __syncthreads();
    uint32_t n_w = (blockDim.x + 31u) >> 5u;
    float tot = warp_sum_d((lane < n_w) ? smem[lane] : 0.0f);
    if (warp_id == 0u && lane == 0u) smem[0] = rsqrtf(tot / float(p.D) + p.eps);
    __syncthreads();
    float inv_rms = smem[0];
    for (uint32_t i = tid; i < p.D; i += blockDim.x) {
        float v = load_f32_d(x, base + i, p.x_dt) * inv_rms;
        if (p.has_w != 0u) v *= load_f32_d(w, i, p.w_dt);
        store_f32_d(y, base + i, p.y_dt, v);
    }
}

__global__ void kiri_cuda_fused_residual_rms_norm(
    const uint8_t* __restrict__ a,
    const uint8_t* __restrict__ b,
    const uint8_t* __restrict__ w,
    uint8_t* sum_out,
    uint8_t* y,
    NormParams p
) {
    uint32_t m = blockIdx.x;
    if (m >= p.M) return;
    __shared__ float smem[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5, lane = tid & 31u;
    uint64_t base = uint64_t(m) * p.D;
    float sq = 0.0f;
    for (uint32_t i = tid; i < p.D; i += blockDim.x) {
        float s = load_f32_d(a, base + i, p.x_dt) + load_f32_d(b, base + i, p.x_dt);
        store_f32_d(sum_out, base + i, p.y_dt, s);
        sq = fmaf(s, s, sq);
    }
    sq = warp_sum_d(sq);
    if (lane == 0u) smem[warp_id] = sq;
    __syncthreads();
    uint32_t n_w = (blockDim.x + 31u) >> 5u;
    float tot = warp_sum_d((lane < n_w) ? smem[lane] : 0.0f);
    if (warp_id == 0u && lane == 0u) smem[0] = rsqrtf(tot / float(p.D) + p.eps);
    __syncthreads();
    float inv_rms = smem[0];
    for (uint32_t i = tid; i < p.D; i += blockDim.x) {
        float v = load_f32_d(sum_out, base + i, p.y_dt) * inv_rms;
        if (p.has_w != 0u) v *= load_f32_d(w, i, p.w_dt);
        store_f32_d(y, base + i, p.y_dt, v);
    }
}

__global__ void kiri_cuda_layer_norm(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ b,
    uint8_t* y,
    NormParams p
) {
    uint32_t m = blockIdx.x;
    if (m >= p.M) return;
    __shared__ float smem[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5, lane = tid & 31u;
    uint32_t n_w = (blockDim.x + 31u) >> 5u;
    uint64_t base = uint64_t(m) * p.D;
    float s = 0.0f;
    for (uint32_t i = tid; i < p.D; i += blockDim.x) s += load_f32_d(x, base + i, p.x_dt);
    s = warp_sum_d(s);
    if (lane == 0u) smem[warp_id] = s;
    __syncthreads();
    float mean = warp_sum_d((lane < n_w) ? smem[lane] : 0.0f) / float(p.D);
    if (warp_id == 0u && lane == 0u) smem[0] = mean;
    __syncthreads();
    mean = smem[0];

    float sq = 0.0f;
    for (uint32_t i = tid; i < p.D; i += blockDim.x) {
        float d = load_f32_d(x, base + i, p.x_dt) - mean;
        sq = fmaf(d, d, sq);
    }
    sq = warp_sum_d(sq);
    if (lane == 0u) smem[warp_id] = sq;
    __syncthreads();
    float inv_std = rsqrtf(warp_sum_d((lane < n_w) ? smem[lane] : 0.0f) / float(p.D) + p.eps);
    if (warp_id == 0u && lane == 0u) smem[0] = inv_std;
    __syncthreads();
    inv_std = smem[0];
    for (uint32_t i = tid; i < p.D; i += blockDim.x) {
        float v = (load_f32_d(x, base + i, p.x_dt) - mean) * inv_std;
        if (p.has_w != 0u) v *= load_f32_d(w, i, p.w_dt);
        if (p.has_b != 0u) v += load_f32_d(b, i, p.b_dt);
        store_f32_d(y, base + i, p.y_dt, v);
    }
}

__global__ void kiri_cuda_fused_swiglu(
    const uint8_t* __restrict__ g,
    const uint8_t* __restrict__ u,
    uint8_t* y,
    uint64_t n, uint32_t dt
) {
    uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (dt == 0u) {
        float gv = reinterpret_cast<const float*>(g)[i];
        float uv = reinterpret_cast<const float*>(u)[i];
        reinterpret_cast<float*>(y)[i] = (gv / (1.0f + __expf(-gv))) * uv;
    } else {
        float gv = load_f32_d(g, i, dt);
        float uv = load_f32_d(u, i, dt);
        store_f32_d(y, i, dt, (gv / (1.0f + __expf(-gv))) * uv);
    }
}

__global__ void kiri_cuda_unary_op(const uint8_t* __restrict__ x, uint8_t* y, UnaryParams p) {
    uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    float v = load_f32_d(x, i, p.x_dt);
    float o = v;
    switch (p.opcode) {
        case 0u:  o = v; break;
        case 1u:  o = v / (1.0f + __expf(-v)); break;
        case 2u:  o = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f)); break;
        case 3u:  o = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v))); break;
        case 4u:  o = fmaxf(v, 0.0f); break;
        case 5u:  o = 1.0f / (1.0f + __expf(-v)); break;
        case 6u:  o = tanhf(v); break;
        case 7u:  o = -v; break;
        case 8u:  o = expf(v); break;
        case 9u:  o = logf(v); break;
        case 10u: o = sqrtf(v); break;
        case 11u: o = sinf(v); break;
        case 12u: o = cosf(v); break;
        case 13u: o = fmaf(v, p.alpha, p.beta); break;
        default: break;
    }
    store_f32_d(y, i, p.y_dt, o);
}

__global__ void kiri_cuda_binary_op(
    const uint8_t* __restrict__ a,
    const uint8_t* __restrict__ b,
    uint8_t* y,
    BinaryParams p
) {
    uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    float av, bv;
    if (p.ndim == 0u) {
        av = load_f32_d(a, i, p.a_dt);
        bv = load_f32_d(b, i, p.b_dt);
    } else {
        int64_t rem = int64_t(i), oa = 0, ob = 0;
        for (uint32_t d = 0u; d < p.ndim; ++d) {
            int64_t c = rem / p.out_strides[d];
            rem %= p.out_strides[d];
            oa += c * p.strides_a[d];
            ob += c * p.strides_b[d];
        }
        av = load_f32_d(a, uint64_t(oa), p.a_dt);
        bv = load_f32_d(b, uint64_t(ob), p.b_dt);
    }
    float o = av + bv;
    if (p.opcode == 1u) o = av - bv;
    else if (p.opcode == 2u) o = av * bv;
    else if (p.opcode == 3u) o = av / bv;
    else if (p.opcode == 4u) o = fmaf(p.alpha, bv, av);
    store_f32_d(y, i, p.y_dt, o);
}

__global__ void kiri_cuda_transpose(const uint8_t* __restrict__ src, uint8_t* dst, TransposeParams p) {
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= p.n) return;
    int64_t rem = int64_t(idx), sidx = 0;
    for (uint32_t d = 0u; d < p.ndim; ++d) {
        int64_t c = rem / p.out_strides[d];
        rem %= p.out_strides[d];
        sidx += c * p.strides_a[d];
    }
    if (p.elem_sz == 4u) reinterpret_cast<uint32_t*>(dst)[idx] = reinterpret_cast<const uint32_t*>(src)[sidx];
    else if (p.elem_sz == 2u) reinterpret_cast<uint16_t*>(dst)[idx] = reinterpret_cast<const uint16_t*>(src)[sidx];
    else if (p.elem_sz == 8u) reinterpret_cast<uint64_t*>(dst)[idx] = reinterpret_cast<const uint64_t*>(src)[sidx];
    else dst[idx] = src[sidx];
}

__global__ void kiri_cuda_slice(const uint8_t* __restrict__ src, uint8_t* dst, SliceParams p) {
    uint64_t total = p.outer * p.out_axis * p.inner;
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t i = idx % p.inner;
    uint64_t t = idx / p.inner;
    uint64_t a = t % p.out_axis;
    uint64_t o = t / p.out_axis;
    uint64_t sidx = (o * p.in_axis + (p.start + a)) * p.inner + i;
    if (p.elem_sz == 4u) reinterpret_cast<uint32_t*>(dst)[idx] = reinterpret_cast<const uint32_t*>(src)[sidx];
    else if (p.elem_sz == 2u) reinterpret_cast<uint16_t*>(dst)[idx] = reinterpret_cast<const uint16_t*>(src)[sidx];
    else if (p.elem_sz == 8u) reinterpret_cast<uint64_t*>(dst)[idx] = reinterpret_cast<const uint64_t*>(src)[sidx];
    else dst[idx] = src[sidx];
}

__global__ void kiri_cuda_glu(const uint8_t* __restrict__ x, uint8_t* y, GluParams p) {
    uint64_t total = p.outer * p.half_dim * p.inner;
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t i = idx % p.inner;
    uint64_t t = idx / p.inner;
    uint64_t h = t % p.half_dim;
    uint64_t o = t / p.half_dim;
    uint64_t base = o * (2ul * p.half_dim) * p.inner;
    float a = load_f32_d(x, base + h * p.inner + i, p.x_dt);
    float b = load_f32_d(x, base + (h + p.half_dim) * p.inner + i, p.x_dt);
    store_f32_d(y, idx, p.y_dt, a / (1.0f + __expf(-b)));
}

__global__ void kiri_cuda_softmax(const uint8_t* __restrict__ x, uint8_t* y, SoftmaxParams p) {
    uint64_t total = p.outer * p.inner;
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t o = idx / p.inner;
    uint64_t i = idx % p.inner;
    uint64_t base = o * uint64_t(p.axis_dim) * p.inner + i;
    float mx = -INFINITY;
    for (uint32_t a = 0u; a < p.axis_dim; ++a) mx = fmaxf(mx, load_f32_d(x, base + uint64_t(a) * p.inner, p.x_dt));
    float sm = 0.0f;
    for (uint32_t a = 0u; a < p.axis_dim; ++a) sm += expf(load_f32_d(x, base + uint64_t(a) * p.inner, p.x_dt) - mx);
    float lsm = logf(sm), inv = 1.0f / sm;
    for (uint32_t a = 0u; a < p.axis_dim; ++a) {
        float v = load_f32_d(x, base + uint64_t(a) * p.inner, p.x_dt) - mx;
        store_f32_d(y, base + uint64_t(a) * p.inner, p.y_dt, (p.is_log != 0u) ? (v - lsm) : (expf(v) * inv));
    }
}

// ============================================================================
// 7. RoPE, KV-Cache Update/Materialize (graph-capture-safe via CudaStepState)
// ============================================================================

__global__ void kiri_cuda_rope(
    const uint8_t* __restrict__ x,
    const float* __restrict__ inv_freq,
    const uint8_t* __restrict__ pos_buf,
    uint8_t* y,
    RopeParams p
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t v = blockIdx.y;
    if (v >= p.B * p.H * p.T || i >= p.half_dim) return;
    uint32_t t = (p.is_bthd != 0u) ? ((v / p.H) % p.T) : (v % p.T);
    int64_t eff = p.rope_offset;
    if (p.has_dyn_pos != 0u) {
        if (p.pos_dt == 6u) eff += reinterpret_cast<const int64_t*>(pos_buf)[0];
        else if (p.pos_dt == 5u) eff += int64_t(reinterpret_cast<const int32_t*>(pos_buf)[0]);
        else eff += int64_t(load_f32_d(pos_buf, 0ul, p.pos_dt));
    }
    float ang = float(eff + int64_t(t)) * __ldg(inv_freq + i);
    float s, c;
    __sincosf(ang, &s, &c);
    uint64_t base = uint64_t(v) * uint64_t(p.D);
    if (p.interleaved == 0u) {
        float x0 = load_f32_d(x, base + i, p.x_dt);
        float x1 = load_f32_d(x, base + i + p.half_dim, p.x_dt);
        store_f32_d(y, base + i, p.y_dt, x0 * c - x1 * s);
        store_f32_d(y, base + i + p.half_dim, p.y_dt, x1 * c + x0 * s);
    } else {
        float x0 = load_f32_d(x, base + 2u * i, p.x_dt);
        float x1 = load_f32_d(x, base + 2u * i + 1u, p.x_dt);
        store_f32_d(y, base + 2u * i, p.y_dt, x0 * c - x1 * s);
        store_f32_d(y, base + 2u * i + 1u, p.y_dt, x1 * c + x0 * s);
    }
    if (i == 0u && p.rotary_dim < p.D) {
        for (uint32_t d = p.rotary_dim; d < p.D; ++d) {
            store_f32_d(y, base + d, p.y_dt, load_f32_d(x, base + d, p.x_dt));
        }
    }
}

__global__ void kiri_cuda_kv_cache_update(
    const uint8_t* __restrict__ src,
    uint8_t* cache,
    const CudaStepState* __restrict__ state,
    KvUpdateParams p
) {
    uint64_t total = p.outer * p.count * p.inner;
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t i = idx % p.inner;
    uint64_t tmp = idx / p.inner;
    uint64_t c = tmp % p.count;
    uint64_t o = tmp / p.count;
    uint64_t write_pos = (p.use_dev_state != 0u) ? uint64_t(state->kv_pos) : p.pos;
    uint64_t dst_t = (write_pos + c) % p.max_len;
    uint64_t sidx = (o * p.t_new + (p.skip + c)) * p.inner + i;
    uint64_t didx = (o * p.max_len + dst_t) * p.inner + i;
    if (p.elem_sz == 4u) reinterpret_cast<uint32_t*>(cache)[didx] = reinterpret_cast<const uint32_t*>(src)[sidx];
    else if (p.elem_sz == 2u) reinterpret_cast<uint16_t*>(cache)[didx] = reinterpret_cast<const uint16_t*>(src)[sidx];
    else cache[didx] = src[sidx];
}

__global__ void kiri_cuda_kv_cache_materialize(
    const uint8_t* __restrict__ cache,
    uint8_t* dst,
    const CudaStepState* __restrict__ state,
    KvMatParams p
) {
    uint64_t cur_len = (p.use_dev_state != 0u) ? uint64_t(state->kv_len) : p.cur_len;
    uint64_t start = (p.use_dev_state != 0u) ? uint64_t(state->kv_start) : p.start;
    uint64_t total = p.outer * cur_len * p.inner;
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t i = idx % p.inner;
    uint64_t tmp = idx / p.inner;
    uint64_t t = tmp % cur_len;
    uint64_t o = tmp / cur_len;
    uint64_t src_t = (start + t) % p.max_len;
    uint64_t sidx = (o * p.max_len + src_t) * p.inner + i;
    if (p.elem_sz == 4u) reinterpret_cast<uint32_t*>(dst)[idx] = reinterpret_cast<const uint32_t*>(cache)[sidx];
    else if (p.elem_sz == 2u) reinterpret_cast<uint16_t*>(dst)[idx] = reinterpret_cast<const uint16_t*>(cache)[sidx];
    else dst[idx] = cache[sidx];
}

// ============================================================================
// 8. Flash-Decoding Online-Softmax GQA SDPA (1-warp & 4-warp Split-KV)
// ============================================================================

__global__ void kiri_cuda_sdpa_warp(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ K,
    const uint8_t* __restrict__ V,
    const uint8_t* __restrict__ mask,
    uint8_t* O,
    const CudaStepState* __restrict__ state,
    SdpaParams p
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = blockIdx.x;
    const uint32_t q_pos = gid % p.T_q;
    const uint32_t bh = gid / p.T_q;
    const uint32_t h = bh % p.H;
    const uint32_t b = bh / p.H;
    const uint32_t kv_h = b * p.H_kv + (h / (p.H / p.H_kv));

    const uint32_t t_kv = (p.use_dev_state != 0u) ? uint32_t(state->kv_len) : p.T_kv;
    const uint32_t k_start = (p.use_dev_state != 0u) ? uint32_t(state->kv_start) : p.k_start;
    const uint32_t v_start = (p.use_dev_state != 0u) ? uint32_t(state->kv_start) : p.v_start;

    uint64_t q_base = (uint64_t(bh) * p.T_q + q_pos) * p.D;
    uint64_t k_head = uint64_t(kv_h) * p.k_stride * p.D;
    uint64_t v_head = uint64_t(kv_h) * p.v_stride * p.D_v;
    int64_t mask_base = int64_t(b) * p.m_stride[0] + int64_t(h) * p.m_stride[1] + int64_t(q_pos) * p.m_stride[2];

    float q_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t n_d = (p.D + 31u) >> 5u;
    uint32_t n_dv = (p.D_v + 31u) >> 5u;
    for (uint32_t j = 0u; j < n_d; ++j) {
        uint32_t d = lane + j * 32u;
        if (d < p.D) q_reg[j] = load_f32_d(Q, q_base + d, p.q_dt);
    }

    int causal_lim = (p.upper_left != 0u) ? int(q_pos) : (int(t_kv) - int(p.T_q) + int(q_pos));
    uint32_t tk_end = (p.causal != 0u) ? uint32_t((causal_lim + 1 < int(t_kv)) ? ((causal_lim + 1 > 0) ? (causal_lim + 1) : 0) : int(t_kv)) : t_kv;

    float m_run = -INFINITY, l_run = 0.0f;
    for (uint32_t tk = 0u; tk < tk_end; ++tk) {
        uint32_t pk = (k_start + tk) % p.k_stride;
        uint64_t k_row = k_head + uint64_t(pk) * p.D;
        float dot_qk = 0.0f;
        for (uint32_t j = 0u; j < n_d; ++j) {
            uint32_t d = lane + j * 32u;
            if (d < p.D) dot_qk = fmaf(q_reg[j], load_f32_d(K, k_row + d, p.k_dt), dot_qk);
        }
        float score = __shfl_sync(0xFFFFFFFFu, warp_sum_d(dot_qk), 0) * p.scale;
        if (p.has_mask != 0u) score += load_f32_d(mask, uint64_t(mask_base + int64_t(tk) * p.m_stride[3]), p.m_dt);
        if (score == -INFINITY) continue;
        float m_new = fmaxf(m_run, score);
        float alpha = __expf(m_run - m_new);
        float w = __expf(score - m_new);
        l_run = l_run * alpha + w;
        m_run = m_new;
        uint32_t pv = (v_start + tk) % p.v_stride;
        uint64_t v_row = v_head + uint64_t(pv) * p.D_v;
        for (uint32_t j = 0u; j < n_dv; ++j) {
            uint32_t d = lane + j * 32u;
            if (d < p.D_v) o_reg[j] = fmaf(w, load_f32_d(V, v_row + d, p.v_dt), o_reg[j] * alpha);
        }
    }
    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    uint64_t o_base = (uint64_t(bh) * p.T_q + q_pos) * p.D_v;
    for (uint32_t j = 0u; j < n_dv; ++j) {
        uint32_t d = lane + j * 32u;
        if (d < p.D_v) store_f32_d(O, o_base + d, p.o_dt, o_reg[j] * inv_l);
    }
}

__global__ void kiri_cuda_sdpa_splitkv(
    const uint8_t* __restrict__ Q,
    const uint8_t* __restrict__ K,
    const uint8_t* __restrict__ V,
    const uint8_t* __restrict__ mask,
    uint8_t* O,
    const CudaStepState* __restrict__ state,
    SdpaParams p
) {
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o[4 * 128];

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t gid = blockIdx.x;
    const uint32_t q_pos = gid % p.T_q;
    const uint32_t bh = gid / p.T_q;
    const uint32_t h = bh % p.H;
    const uint32_t b = bh / p.H;
    const uint32_t kv_h = b * p.H_kv + (h / (p.H / p.H_kv));

    const uint32_t t_kv = (p.use_dev_state != 0u) ? uint32_t(state->kv_len) : p.T_kv;
    const uint32_t k_start = (p.use_dev_state != 0u) ? uint32_t(state->kv_start) : p.k_start;
    const uint32_t v_start = (p.use_dev_state != 0u) ? uint32_t(state->kv_start) : p.v_start;

    uint64_t q_base = (uint64_t(bh) * p.T_q + q_pos) * p.D;
    uint64_t k_head = uint64_t(kv_h) * p.k_stride * p.D;
    uint64_t v_head = uint64_t(kv_h) * p.v_stride * p.D;
    int64_t mask_base = int64_t(b) * p.m_stride[0] + int64_t(h) * p.m_stride[1] + int64_t(q_pos) * p.m_stride[2];

    float q_reg[4] = {0.f, 0.f, 0.f, 0.f};
    float o_reg[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t n_d = (p.D + 31u) >> 5u;
    for (uint32_t j = 0u; j < n_d; ++j) {
        uint32_t d = lane + j * 32u;
        if (d < p.D) q_reg[j] = load_f32_d(Q, q_base + d, p.q_dt);
    }

    int causal_lim = (p.upper_left != 0u) ? int(q_pos) : (int(t_kv) - int(p.T_q) + int(q_pos));
    uint32_t tk_end = (p.causal != 0u) ? uint32_t((causal_lim + 1 < int(t_kv)) ? ((causal_lim + 1 > 0) ? (causal_lim + 1) : 0) : int(t_kv)) : t_kv;

    float m_run = -INFINITY, l_run = 0.0f;
    for (uint32_t tk = warp_id; tk < tk_end; tk += 4u) {
        uint32_t pk = (k_start + tk) % p.k_stride;
        uint64_t k_row = k_head + uint64_t(pk) * p.D;
        float dot_qk = 0.0f;
        for (uint32_t j = 0u; j < n_d; ++j) {
            uint32_t d = lane + j * 32u;
            if (d < p.D) dot_qk = fmaf(q_reg[j], load_f32_d(K, k_row + d, p.k_dt), dot_qk);
        }
        float score = __shfl_sync(0xFFFFFFFFu, warp_sum_d(dot_qk), 0) * p.scale;
        if (p.has_mask != 0u) score += load_f32_d(mask, uint64_t(mask_base + int64_t(tk) * p.m_stride[3]), p.m_dt);
        if (score == -INFINITY) continue;
        float m_new = fmaxf(m_run, score);
        float alpha = __expf(m_run - m_new);
        float w = __expf(score - m_new);
        l_run = l_run * alpha + w;
        m_run = m_new;
        uint32_t pv = (v_start + tk) % p.v_stride;
        uint64_t v_row = v_head + uint64_t(pv) * p.D;
        for (uint32_t j = 0u; j < n_d; ++j) {
            uint32_t d = lane + j * 32u;
            if (d < p.D) o_reg[j] = fmaf(w, load_f32_d(V, v_row + d, p.v_dt), o_reg[j] * alpha);
        }
    }
    if (lane == 0u) { sm_m[warp_id] = m_run; sm_l[warp_id] = l_run; }
    for (uint32_t j = 0u; j < n_d; ++j) {
        uint32_t d = lane + j * 32u;
        if (d < p.D) sm_o[warp_id * 128u + d] = o_reg[j];
    }
    __syncthreads();
    if (warp_id == 0u) {
        float m_tot = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.f) ? __expf(sm_m[0] - m_tot) : 0.f;
        float w1 = (sm_l[1] > 0.f) ? __expf(sm_m[1] - m_tot) : 0.f;
        float w2 = (sm_l[2] > 0.f) ? __expf(sm_m[2] - m_tot) : 0.f;
        float w3 = (sm_l[3] > 0.f) ? __expf(sm_m[3] - m_tot) : 0.f;
        float l_tot = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv_l = (l_tot > 0.f) ? (1.0f / l_tot) : 0.0f;
        uint64_t o_base = (uint64_t(bh) * p.T_q + q_pos) * p.D;
        for (uint32_t j = 0u; j < n_d; ++j) {
            uint32_t d = lane + j * 32u;
            if (d < p.D) {
                float ov = (w0 * sm_o[d] + w1 * sm_o[128u + d] + w2 * sm_o[256u + d] + w3 * sm_o[384u + d]) * inv_l;
                store_f32_d(O, o_base + d, p.o_dt, ov);
            }
        }
    }
}

// ============================================================================
// 9. Conv1d & Batched Matmul
// ============================================================================

__device__ __forceinline__ int conv_pad_idx_d(int idx, int len, uint32_t mode) {
    if (uint32_t(idx) < uint32_t(len)) return idx;
    if (mode == 0u) return -1;
    if (mode == 1u) return (idx < 0) ? -idx : ((len - 2) - (idx - len));
    if (mode == 2u) return (idx < 0) ? 0 : (len - 1);
    return (idx < 0) ? (idx + len) : (idx - len);
}

__global__ void kiri_cuda_conv1d(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ b,
    uint8_t* y,
    Conv1dParams p
) {
    uint32_t lo = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t co = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t bi = blockIdx.z;
    if (lo >= p.L_out || co >= p.C_out || bi >= p.B) return;
    uint32_t cin_g = p.C_in / p.groups;
    uint32_t cout_g = p.C_out / p.groups;
    uint32_t c0 = (co / cout_g) * cin_g;
    float acc = p.has_bias ? load_f32_d(b, co, p.b_dt) : 0.0f;
    uint64_t wb = uint64_t(co) * cin_g * p.K_w;
    for (uint32_t ci = 0u; ci < cin_g; ++ci) {
        uint64_t xb = (uint64_t(bi) * p.C_in + (c0 + ci)) * p.L_in;
        uint64_t wc = wb + uint64_t(ci) * p.K_w;
        for (uint32_t k = 0u; k < p.K_w; ++k) {
            int li = int(lo * p.stride + k * p.dil) - int(p.pad);
            int pi = conv_pad_idx_d(li, int(p.L_in), p.pad_mode);
            if (pi >= 0) acc = fmaf(load_f32_d(x, xb + uint32_t(pi), p.x_dt), load_f32_d(w, wc + k, p.w_dt), acc);
        }
    }
    store_f32_d(y, (uint64_t(bi) * p.C_out + co) * p.L_out + lo, p.y_dt, acc);
}

__global__ void kiri_cuda_matmul(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    uint8_t* O,
    MatmulParams p
) {
    uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t bc = blockIdx.z;
    if (n >= p.N || m >= p.M || bc >= p.batch_count) return;
    int64_t oa = 0, ob = 0, rem = int64_t(bc);
    for (uint32_t d = 0u; d < p.batch_ndim; ++d) {
        int64_t c = rem / p.batch_out_strides[d];
        rem %= p.batch_out_strides[d];
        oa += c * p.batch_strides_a[d];
        ob += c * p.batch_strides_b[d];
    }
    float acc = 0.0f;
    for (uint32_t k = 0u; k < p.K; ++k) {
        int64_t ai = (p.trans_a != 0u) ? (int64_t(k) * p.M + m) : (int64_t(m) * p.K + k);
        int64_t bi = (p.trans_b != 0u) ? (int64_t(n) * p.K + k) : (int64_t(k) * p.N + n);
        acc = fmaf(load_f32_d(A, uint64_t(oa + ai), p.a_dt), load_f32_d(B, uint64_t(ob + bi), p.b_dt), acc);
    }
    store_f32_d(O, (uint64_t(bc) * p.M + m) * p.N + n, p.o_dt, acc * p.scale);
}

// ============================================================================
// 10. GPU-Only Decode Loop Helpers (zero per-token host sync!)
// ============================================================================

__global__ void kiri_cuda_set_step_token(
    uint8_t* tok_slot, uint32_t tok_dt,
    uint8_t* pos_slot, uint32_t pos_dt,
    CudaStepState* state,
    const int64_t* __restrict__ prompt_ids,
    int32_t prompt_idx,
    int64_t max_len
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int64_t tok = prompt_ids[prompt_idx];
    if (tok_dt == 6u) *reinterpret_cast<int64_t*>(tok_slot) = tok;
    else *reinterpret_cast<int32_t*>(tok_slot) = static_cast<int32_t>(tok);
    int64_t p = int64_t(prompt_idx);
    if (pos_slot) {
        if (pos_dt == 6u) *reinterpret_cast<int64_t*>(pos_slot) = p;
        else if (pos_dt == 5u) *reinterpret_cast<int32_t*>(pos_slot) = static_cast<int32_t>(p);
        else store_f32_d(pos_slot, 0ul, pos_dt, float(p));
    }
    state->cur_pos = p;
    state->kv_pos = p % max_len;
    state->kv_len = ((p + 1) < max_len) ? (p + 1) : max_len;
    state->kv_start = ((p + 1) >= max_len) ? ((p + 1) % max_len) : 0;
    state->stop_hit = 0;
}

__global__ void kiri_cuda_argmax_and_advance(
    const uint8_t* __restrict__ logits,
    uint32_t logits_dt,
    uint64_t vocab,
    uint8_t* tok_slot, uint32_t tok_dt,
    uint8_t* pos_slot, uint32_t pos_dt,
    CudaStepState* state,
    int64_t* out_tokens,
    int32_t step_idx,
    int32_t advance_next,
    int64_t max_len,
    const int64_t* __restrict__ stop_ids,
    int32_t num_stop_ids
) {
    __shared__ float sm_val[8];
    __shared__ int64_t sm_idx[8];
    uint32_t tid = threadIdx.x;
    uint32_t warp_id = tid >> 5, lane = tid & 31u;

    float best_v = -INFINITY;
    int64_t best_i = 0;
    for (uint64_t i = tid; i < vocab; i += blockDim.x) {
        float v = load_f32_d(logits, i, logits_dt);
        if (v > best_v || (v == best_v && int64_t(i) < best_i)) {
            best_v = v;
            best_i = int64_t(i);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int64_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sm_val[warp_id] = best_v;
        sm_idx[warp_id] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t n_w = (blockDim.x + 31u) >> 5u;
        float fv = sm_val[0];
        int64_t fi = sm_idx[0];
        for (uint32_t w = 1u; w < n_w; ++w) {
            if (sm_val[w] > fv || (sm_val[w] == fv && sm_idx[w] < fi)) {
                fv = sm_val[w];
                fi = sm_idx[w];
            }
        }
        if (state->stop_hit == 0) {
            out_tokens[step_idx] = fi;
            for (int32_t s = 0; s < num_stop_ids; ++s) {
                if (stop_ids[s] == fi) {
                    state->stop_hit = 1;
                    break;
                }
            }
        }
        if (advance_next != 0 && state->stop_hit == 0) {
            if (tok_dt == 6u) *reinterpret_cast<int64_t*>(tok_slot) = fi;
            else *reinterpret_cast<int32_t*>(tok_slot) = static_cast<int32_t>(fi);
            int64_t np = state->cur_pos + 1;
            state->cur_pos = np;
            state->kv_pos = np % max_len;
            state->kv_len = ((np + 1) < max_len) ? (np + 1) : max_len;
            state->kv_start = ((np + 1) >= max_len) ? ((np + 1) % max_len) : 0;
            if (pos_slot) {
                if (pos_dt == 6u) *reinterpret_cast<int64_t*>(pos_slot) = np;
                else if (pos_dt == 5u) *reinterpret_cast<int32_t*>(pos_slot) = static_cast<int32_t>(np);
                else store_f32_d(pos_slot, 0ul, pos_dt, float(np));
            }
        }
    }
}

} // namespace kiri::cuda::kernels
