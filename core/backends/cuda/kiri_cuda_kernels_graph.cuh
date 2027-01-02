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
#include <cmath>
#include <cstdint>
#include <type_traits>
#include "../../kiri_e8_decode.hpp"

namespace kiri::cuda::kernels {

// Each context tier can replay a single graph as the device-side cursor advances.
struct CudaStepState {
    int64_t kv_len;    // total live tokens after KvCacheUpdate (read by SDPA)
    int64_t kv_pos;    // write start index in ring buffer (read by KvCacheUpdate)
    int64_t kv_start;  // logical ring start index (read by SDPA & Materialize)
    int64_t cur_pos;   // current decode position for GPU-only generate()
    int64_t first_sample;
    int32_t stop_hit;  // 1-based stop index within the current token chunk
    int32_t max_samples;
    int32_t num_stop_ids;
};

constexpr int kTokenChunk = 4096;

struct LinearParams {
    uint32_t M, N, K;
    uint32_t group_size, n_g, packed_stride, g_shift, sym;
    uint32_t x_dt, s_dt, z_dt, b_dt, out_dt, res_dt;
    uint32_t has_bias, fused_act, fused_res;
    float res_alpha;
    uint32_t N0, N1;
    uint32_t split_k, packed_w4;
};

struct E8Params {
    uint32_t M, N, K;
    uint32_t B_blk, k_level, g_blk, n_g, row_bytes;
    uint32_t x_dt, s_dt, b_dt, out_dt, res_dt;
    uint32_t has_bias, fused_act, fused_res;
    float res_alpha;
    uint32_t sr_dt, has_scale_row;
};

struct EmbedParams {
    uint32_t M, V, D;
    uint32_t idx_dt, w_dt, s_dt, out_dt;
    uint32_t group_size, n_g, has_scales, packed_w4;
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
    float attention_factor;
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

struct Conv2dParams {
    int B, C_in, C_out, H_in, W_in, H_out, W_out, K_h, K_w;
    int stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups;
    uint32_t pad_mode, x_dt, w_dt, b_dt, y_dt;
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

// A programmatic graph edge permits starting a grid before its producer
// completes. Only immutable data may be read until this acquire, which is
// a no-op on ordinary edges and when targeting an older architecture.
// Avoid const __restrict__ on producer outputs here: nvcc can move loads
// through the read-only cache ahead of griddepcontrol.wait.
__device__ __forceinline__ void wait_for_input() {
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 13000
    cudaGridDependencySynchronize();
#endif
}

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

// A butterfly reduction gives every lane the result in the same
// order as lane zero of the corresponding shuffle-down tree.
template<int Width = 32>
__device__ __forceinline__ float warp_total_d(float v) {
    #pragma unroll
    for (int offset = Width / 2; offset; offset >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, offset, Width);
    return v;
}

// Match the graph executor: activate the projection, scale it, then
// add the unscaled residual. All dense and quantized paths use this order.
__device__ __forceinline__ float linear_epilogue_d(
    float v, const uint8_t* residual, uint64_t idx, uint32_t dt, uint32_t act, uint32_t add, float alpha
) {
    if (act) v = apply_act_d(v, act);
    return add ? fmaf(alpha, v, load_f32_d(residual, idx, dt)) : v;
}

__device__ __forceinline__ void write_linear_out_d(
    uint8_t* y0, uint8_t* y1, uint8_t* y2,
    const uint8_t* res_ptr,
    uint32_t m, uint32_t n, uint32_t N0, uint32_t N1, uint32_t N_tot,
    uint32_t out_dt, uint32_t res_dt,
    uint32_t fused_act, uint32_t fused_res, float res_alpha,
    float v
) {
    v = linear_epilogue_d(v, res_ptr, uint64_t(m) * N_tot + n, res_dt, fused_act, fused_res, res_alpha);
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
    uint64_t off4 = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4ul;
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
// 3. W4 Linear: Split-K M==1 GEMV (2 rows/warp, 8 rows/block), MN (2..8), tiled GEMM
// ============================================================================

// In each group of 128, lane L (0..3) handles columns 8*L+[0:8]
// in all four 32-column slices. Interleave even/odd nibbles across the
// halves of each word so lop3 can form two biased FP16 values at once.
// The permutation is local to a group, including for a tied embedding.
__device__ __forceinline__ uint32_t w4_col_d(uint32_t k) {
    return (k & ~127u) | ((k & 24u) << 2) | ((k & 96u) >> 2) | ((k & 4u) >> 1)
         | ((k & 2u) >> 1) | ((k & 1u) << 2);
}

__global__ void kiri_cuda_pack_w4(uint4* data, size_t count) {
    __shared__ uint4 tile[128];
    const unsigned t = threadIdx.x;
    const size_t idx = size_t(blockIdx.x) * 128 + t;
    if (idx < count) tile[t] = data[idx];
    __syncthreads();
    if (idx >= count) return;
    const auto* src = reinterpret_cast<const uint16_t*>(tile + (t & ~3u)) + (t & 3u) * 2;
    uint32_t word[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t v = src[j * 8] | (uint32_t(src[j * 8 + 1]) << 16);
        word[j] = (v & 0x0000000fu) | ((v & 0x00000f00u) >> 4)
                | ((v & 0x000f0000u) >> 8) | ((v & 0x0f000000u) >> 12)
                | ((v & 0x000000f0u) << 12) | ((v & 0x0000f000u) << 8)
                | ((v & 0x00f00000u) << 4) | (v & 0xf0000000u);
    }
    data[idx] = make_uint4(word[0], word[1], word[2], word[3]);
}

// (v & mask) | 0x64006400. Low nibbles give 1024+q, high ones give
// 1024+16*q. Both transforms to q-8 are exact, including on SM 7.5.
// Accumulate products and apply the original group scale in FP32.
__device__ __forceinline__ __half2 nibble_pair(uint32_t v, uint32_t mask) {
    uint32_t out;
    asm("lop3.b32 %0,%1,%2,%3,0xea;" : "=r"(out) : "r"(v), "r"(mask), "r"(0x64006400u));
    return *reinterpret_cast<__half2*>(&out);
}

__device__ __forceinline__ float dot8(uint32_t v, float4 x, float4 y) {
    const __half2 off = __float2half2_rn(1032.f);
    const __half2 m = __float2half2_rn(1.f / 16.f);
    const __half2 b = __float2half2_rn(-72.f);
    float2 a0 = __half22float2(__hsub2(nibble_pair(v, 0x000f000fu), off));
    float2 a1 = __half22float2(__hfma2(nibble_pair(v, 0x00f000f0u), m, b));
    float2 a2 = __half22float2(__hsub2(nibble_pair(v >> 8, 0x000f000fu), off));
    float2 a3 = __half22float2(__hfma2(nibble_pair(v >> 8, 0x00f000f0u), m, b));
    float s = a0.x * x.x + a0.y * x.y;
    s = fmaf(a1.x, x.z, s);
    s = fmaf(a1.y, x.w, s);
    s = fmaf(a2.x, y.x, s);
    s = fmaf(a2.y, y.y, s);
    s = fmaf(a3.x, y.z, s);
    return fmaf(a3.y, y.w, s);
}

// One 128-bit packed vector represents 32 weights. A warp consumes a
// contiguous row tile and four lanes share the 128-column permutation.
constexpr int kW4Vec = 2 * sizeof(uint4);
constexpr int kW4WarpCols = 32 * kW4Vec;
constexpr int kW4PackCols = 4 * kW4Vec;

template<int DT, int Width>
__device__ __forceinline__ float4 load_vec_d(const uint8_t* ptr, uint64_t i) {
    static_assert(Width == 2 || Width == 4);
    if constexpr (DT == 0) {
        if constexpr (Width == 4) return reinterpret_cast<const float4*>(ptr)[i];
        const float2 v = reinterpret_cast<const float2*>(ptr)[i];
        return make_float4(v.x, v.y, 0, 0);
    } else {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(ptr);
        uint2 v;
        if constexpr (Width == 4) v = reinterpret_cast<const uint2*>(src)[i];
        else v = make_uint2(src[i], 0);
        if constexpr (DT == 1) {
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            return make_float4(a.x, a.y, b.x, b.y);
        }
        return make_float4(bf16_to_f32_d(v.x), bf16_to_f32_d(v.x >> 16),
                           bf16_to_f32_d(v.y), bf16_to_f32_d(v.y >> 16));
    }
}

// General packed projection. Each thread processes full vectors only. The
// last warp may be partial and long rows are traversed in block-size steps.
// Each word covers two sets of four columns within the same 32-wide slice.
template<int DT>
__global__ void kiri_cuda_w4_vector_gemv(
    const uint8_t* __restrict__ x, const uint4* __restrict__ w,
    const uint8_t* __restrict__ scales, const uint8_t* __restrict__ bias,
    uint8_t* y0, uint8_t* y1, uint8_t* y2, const uint8_t* res, LinearParams p
) {
    // Narrow rows are independent warps. Multi-warp rows use one CTA.
    const unsigned row = blockIdx.x * blockDim.y + threadIdx.y, tid = threadIdx.x;
    if (row >= p.N) return;
    const unsigned cols = p.K / kW4Vec;
    float dot = 0.f;
    for (unsigned i = tid; i < cols; i += blockDim.x) {
        const uint4 q = w[size_t(row) * cols + i];
        const unsigned base = i / 4 * 32 + (i % 4) * 2;
        const size_t s = size_t(row) * p.n_g + ((i / 4 * kW4PackCols) >> p.g_shift);
        const float sc = load_scale_clamped_d(scales, s, p.s_dt);
        float4 a[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = load_vec_d<DT,4>(x, base + j / 2 * 8 + j % 2);
        const float d0 = dot8(q.x, a[0], a[1]);
        const float d1 = dot8(q.y, a[2], a[3]);
        const float d2 = dot8(q.z, a[4], a[5]);
        const float d3 = dot8(q.w, a[6], a[7]);
        if (p.group_size >= kW4PackCols) {
            dot = fmaf(sc, (d0 + d1) + (d2 + d3), dot);
        } else {
            const float s1 = load_scale_clamped_d(scales, s + 1, p.s_dt);
            if (p.group_size == 64)
                dot += sc * (d0 + d1) + s1 * (d2 + d3);
            else
                dot += (sc * d0 + s1 * d1) + (load_scale_clamped_d(scales, s + 2, p.s_dt) * d2 +
                                                load_scale_clamped_d(scales, s + 3, p.s_dt) * d3);
        }
    }
    dot = warp_sum_d(dot);
    __shared__ float partial[32];
    if (blockDim.x > 32) {
        if (tid % 32 == 0) partial[tid / 32] = dot;
        __syncthreads();
        if (tid < 32) dot = warp_sum_d(tid < blockDim.x / 32 ? partial[tid] : 0.f);
    }
    if (tid == 0) {
        if (p.has_bias) dot += load_f32_d(bias, row, p.b_dt);
        write_linear_out_d(y0, y1, y2, res, 0, row, p.N0, p.N1, p.N,
                           p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, dot);
    }
}

// Batched packed W4 GEMV for M in 2..8 (speculative verify / short chunks):
// Reads each 16-byte uint4 weight chunk and group scale ONCE across all M <= 8 rows!
template<int DT>
__global__ void kiri_cuda_w4_vector_gemv_mn(
    const uint8_t* __restrict__ x, const uint4* __restrict__ w,
    const uint8_t* __restrict__ scales, const uint8_t* __restrict__ bias,
    uint8_t* y0, uint8_t* y1, uint8_t* y2, const uint8_t* res, LinearParams p
) {
    const unsigned row = blockIdx.x * blockDim.y + threadIdx.y, tid = threadIdx.x;
    if (row >= p.N) return;
    const unsigned M = p.M;
    const unsigned cols = p.K / kW4Vec;
    const unsigned k_f4 = p.K >> 2u;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (unsigned i = tid; i < cols; i += blockDim.x) {
        const uint4 q = w[size_t(row) * cols + i];
        const unsigned base = i / 4 * 32 + (i % 4) * 2;
        const size_t s = size_t(row) * p.n_g + ((i / 4 * kW4PackCols) >> p.g_shift);
        const float sc0 = load_scale_clamped_d(scales, s, p.s_dt);
        const float sc1 = (p.group_size < kW4PackCols) ? load_scale_clamped_d(scales, s + 1, p.s_dt) : sc0;
        const float sc2 = (p.group_size < 64u) ? load_scale_clamped_d(scales, s + 2, p.s_dt) : sc1;
        const float sc3 = (p.group_size < 64u) ? load_scale_clamped_d(scales, s + 3, p.s_dt) : sc1;

        #pragma unroll
        for (unsigned m = 0u; m < 8u; ++m) {
            if (m < M) {
                const unsigned mbase = m * k_f4 + base;
                const float d0 = dot8(q.x, load_vec_d<DT,4>(x, mbase +  0u), load_vec_d<DT,4>(x, mbase +  1u));
                const float d1 = dot8(q.y, load_vec_d<DT,4>(x, mbase +  8u), load_vec_d<DT,4>(x, mbase +  9u));
                const float d2 = dot8(q.z, load_vec_d<DT,4>(x, mbase + 16u), load_vec_d<DT,4>(x, mbase + 17u));
                const float d3 = dot8(q.w, load_vec_d<DT,4>(x, mbase + 24u), load_vec_d<DT,4>(x, mbase + 25u));
                if (p.group_size >= kW4PackCols) {
                    acc[m] = fmaf(sc0, (d0 + d1) + (d2 + d3), acc[m]);
                } else if (p.group_size == 64u) {
                    acc[m] += sc0 * (d0 + d1) + sc1 * (d2 + d3);
                } else {
                    acc[m] += (sc0 * d0 + sc1 * d1) + (sc2 * d2 + sc3 * d3);
                }
            }
        }
    }

    __shared__ float partial[8][32];
    const float bv = p.has_bias ? load_f32_d(bias, row, p.b_dt) : 0.f;
    #pragma unroll
    for (unsigned m = 0u; m < 8u; ++m) {
        if (m < M) {
            float dot = warp_sum_d(acc[m]);
            if (blockDim.x > 32) {
                if (tid % 32 == 0) partial[m][tid / 32] = dot;
                __syncthreads();
                if (tid < 32) dot = warp_sum_d(tid < blockDim.x / 32 ? partial[m][tid] : 0.f);
            }
            if (tid == 0) {
                write_linear_out_d(y0, y1, y2, res, m, row, p.N0, p.N1, p.N,
                                   p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, dot + bv);
            }
        }
    }
}

// Low-rank correction: x V^T is small enough for one CTA per output.
// Keep it contiguous in the stream's existing split-K scratch, independent
// of the arena lifetimes chosen for the three logical output projections.
template<int Pack>
__global__ void kiri_cuda_w8_narrow(
    const float4* x, const char4* __restrict__ w,
    const __half* __restrict__ scale, float* y, float* y1 = nullptr, float* y2 = nullptr,
    unsigned n0 = 0, unsigned n1 = 0
) {
    __shared__ float sums[32];
    const unsigned col = threadIdx.x, row = blockIdx.x;
    const unsigned i = row * blockDim.x + col;
    static_assert(Pack == 1 || Pack == 2);
    char4 q[Pack];
    if constexpr (Pack == 1) q[0] = __ldcg(w + i);
    else {
        const uint2 vec = __ldcg(reinterpret_cast<const uint2*>(w) + i);
        memcpy(q, &vec, sizeof(vec));
    }
    const float sc = fmaxf(__half2float(__ldcg(scale + i * Pack / 32)), 0x1p-24f);
    wait_for_input();
    float dot = 0.f;
    #pragma unroll
    for (int j = 0; j < Pack; ++j) {
        const float4 a = x[(size_t(blockIdx.y) * blockDim.x + col) * Pack + j];
        dot += (q[j].x * a.x + q[j].y * a.y) + (q[j].z * a.z + q[j].w * a.w);
    }
    float v = warp_sum_d(sc * dot);
    if (col % 32 == 0) sums[col / 32] = v;
    __syncthreads();
    if (col < 32) {
        v = warp_sum_d(col < blockDim.x / 32 ? sums[col] : 0.f);
        if (col == 0) {
            const size_t m = blockIdx.y;
            if (!n0) n0 = gridDim.x;
            if (row < n0) y[m * n0 + row] = v;
            else if (row < n0 + n1) y1[m * n1 + row - n0] = v;
            else y2[m * (gridDim.x - n0 - n1) + row - n0 - n1] = v;
        }
    }
}

// In the other direction, a whole row of the input fits in a warp.
// One thread computes an output element without padding a narrow K or
// rounding its weights and activations through an FP16 matrix tile.
__global__ void kiri_cuda_w8_expand(
    const float* x, const int8_t* w, const uint8_t* scales, const uint8_t* bias,
    uint8_t* y0, uint8_t* y1, uint8_t* y2, const uint8_t* res, LinearParams p
) {
    const unsigned n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
    if (n >= p.N) return;
    const float sc = load_scale_clamped_d(scales, n, p.s_dt);
    const float* input = x + m * p.K;
    const int8_t* weight = w + size_t(n) * p.K;
    float dot = 0.f;
    #pragma unroll 4
    for (unsigned i = 0; i < p.K; ++i)
        dot = fmaf(float(weight[i]), input[i], dot);
    const float v = fmaf(sc, dot, p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.f);
    write_linear_out_d(y0, y1, y2, res, m, n, p.N0, p.N1, p.N,
                       p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v);
}

struct LowRankParams {
    unsigned rank;
    const float* x;
    const int8_t* weight[3];
    const __half* scale[3];
};

// Join the independent W4 and narrow W8 projections. Expansion rows
// have at most 32 entries. Read weights before waiting for both parents.
template<int Groups>
__global__ void kiri_cuda_rank_add(float* y0, float* y1, float* y2, LowRankParams rank,
                                    unsigned n, unsigned n0, unsigned n1) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    const unsigned part = row < n0 ? 0 : row < n0 + n1 ? 1 : 2;
    const unsigned r = row < n0 ? row : row < n0 + n1 ? row - n0 : row - n0 - n1;
    const char4* w = reinterpret_cast<const char4*>(rank.weight[part]) + r * Groups;
    const float sc = fmaxf(__half2float(__ldcg(rank.scale[part] + r)), 0x1p-24f);
    char4 q[Groups];
    #pragma unroll
    for (int i = 0; i < Groups; ++i) q[i] = __ldcg(w + i);
    wait_for_input();
    float* dst = (part == 0 ? y0 : part == 1 ? y1 : y2) + r;
    const float v = *dst;
    const float4* x = reinterpret_cast<const float4*>(rank.x) + part * Groups;
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < Groups; ++i) {
        const float4 a = x[i];
        s += (q[i].x * a.x + q[i].y * a.y) + (q[i].z * a.z + q[i].w * a.w);
    }
    *dst = v + s * sc;
}

__device__ __forceinline__ float low_rank_update(LowRankParams rank, unsigned row,
                                              unsigned n0, unsigned n1, unsigned lane) {
    const unsigned part = row < n0 ? 0 : row < n0 + n1 ? 1 : 2;
    const unsigned n = row < n0 ? row : row < n0 + n1 ? row - n0 : row - n0 - n1;
    float value = 0.f;
    if (lane < rank.rank)
        value = rank.weight[part][n * rank.rank + lane] * rank.x[part * rank.rank + lane];
    value = warp_sum_d(value);
    return value * fmaxf(__half2float(rank.scale[part][n]), 0x1p-24f);
}

template<int Rows, int Warps, bool DirectOutput, bool LowRank = false, bool GateUp = false>
__global__ void kiri_cuda_w4_packed_gemv(
    const float4* x, const uint4* __restrict__ weight,
    const uint8_t* __restrict__ scales, float* y0, float* y1, float* y2,
    unsigned n, unsigned n0, unsigned n1, unsigned half_scale, LowRankParams rank = {}
) {
    // Each warp reads 512 consecutive bytes per row with 128-bit loads.
    // Multiple warps per row reduce locally, avoiding a global Split-K pass.
    static_assert(!GateUp || (Rows == 2 && Warps == 1 && !LowRank && !DirectOutput));
    // A multi-warp row occupies exactly one CTA. Do not divide the
    // global thread index by a possibly non-power-of-two tile size.
    const unsigned tile = Warps == 1 ? blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32 : blockIdx.x;
    const unsigned row = tile * (GateUp ? 1 : Rows);
    const unsigned col = Warps == 1 ? threadIdx.x % 32 : threadIdx.x;
    if (row >= (GateUp ? n0 : n)) return;
    const unsigned lane = col % 32;
    uint4 packed[Rows];
    float sc[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const size_t wi = size_t(row + r * (GateUp ? n0 : 1)) * (32 * Warps) + col;
        packed[r] = weight[wi];
        sc[r] = half_scale
            ? fmaxf(__half2float(reinterpret_cast<const __half*>(scales)[wi / 4]), 0x1p-24f)
            : fmaxf(reinterpret_cast<const float*>(scales)[wi / 4], 1.e-12f);
    }
    wait_for_input();
    const float4* input = x + col / 4 * 32 + (col % 4) * 2;
    float4 a[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
#if __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
        float4& u = a[2 * j];
        float4& v = a[2 * j + 1];
        asm("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
            : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w),
              "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
            : "l"(input + 8 * j) : "memory");
#else
        a[2 * j] = input[8 * j];
        a[2 * j + 1] = input[8 * j + 1];
#endif
    }

    static_assert(!DirectOutput || (Rows == 4 && Warps == 1));
    __shared__ float sums[DirectOutput ? 32 : Rows * (Warps + LowRank)];
    auto store_row = [&](unsigned out, float value) {
        if (out < n0) y0[out] = value;
        else if (out < n0 + n1) y1[out - n0] = value;
        else y2[out - n0 - n1] = value;
    };
    float gate = 0.f;
    float result[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        uint4 q = packed[r];
        float correction = 0.f;
        if constexpr (LowRank) {
            if (col < 32) correction = low_rank_update(rank, row + r, n0, n1, lane);
        }
        float d0 = dot8(q.x, a[0], a[1]);
        float d1 = dot8(q.y, a[2], a[3]);
        float d2 = dot8(q.z, a[4], a[5]);
        float d3 = dot8(q.w, a[6], a[7]);
        float v = warp_sum_d(sc[r] * ((d0 + d1) + (d2 + d3)));
        if constexpr (Warps > 1) {
            if (lane == 0) sums[(col / 32) * Rows + r] = v;
            if constexpr (LowRank) {
                if (col == 0) sums[Warps * Rows + r] = correction;
            }
        } else if constexpr (GateUp) {
            if (r == 0) gate = v / (1.f + __expf(-v));
            else if (lane == 0) y0[row] = gate * v;
        } else if constexpr (DirectOutput) {
            if (lane == 0) sums[threadIdx.x / 32 * Rows + r] = v;
        } else {
            if constexpr (LowRank) v += correction;
            result[r] = v;
        }
    }
    if constexpr (Warps == 1 && !GateUp && !DirectOutput) {
        if (col) return;
        // Adjacent outputs in one projection can share a store transaction.
        if constexpr (Rows > 1) {
            if (((n0 | n1) % Rows) == 0) {
                auto* out = row < n0 ? y0 + row : row < n0 + n1 ? y1 + (row - n0) : y2 + (row - n0 - n1);
                if constexpr (Rows == 4)
                    *reinterpret_cast<float4*>(out) = make_float4(result[0], result[1], result[2], result[3]);
                else *reinterpret_cast<float2*>(out) = make_float2(result[0], result[1]);
                return;
            }
        }
        #pragma unroll
        for (int i = 0; i < Rows; ++i) store_row(row + i, result[i]);
    }
    if constexpr (Warps > 1) {
        // Synchronize only once per tile, even for multiple rows.
        __syncthreads();
        if (col < Rows) {
            float v = sums[col];
            #pragma unroll
            for (int j = 1; j < Warps; ++j) v += sums[j * Rows + col];
            if constexpr (LowRank) v += sums[Warps * Rows + col];
            store_row(row + col, v);
        }
    }
    if constexpr (DirectOutput) {
        // Aggregate the block into one 128-byte PCIe write while other blocks
        // are still computing. Only used for a terminal, host-visible output.
        __syncthreads();
        if (threadIdx.x < 32) y0[blockIdx.x * 32 + threadIdx.x] = sums[threadIdx.x];
    }
}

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
            const float sc0 = load_scale_clamped_d(scales, uint64_t(base_n) * p.n_g + gi, p.s_dt);
            const float sc1 = load_scale_clamped_d(scales, uint64_t(base_n + 1u) * p.n_g + gi, p.s_dt);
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
    const uint32_t M = p.M;
    const uint8_t* row = qw + uint64_t(n) * p.packed_stride;
    const uint32_t gs = (p.group_size > 0u) ? p.group_size : p.K;

    // Coalesced uint2 + streaming float4 fast path for symmetric unpacked W4 with F32 activations (M <= 8).
    if (!p.packed_w4 && p.sym != 0u && p.x_dt == 0u && M <= 8u &&
        (p.K & 15u) == 0u && (p.packed_stride & 7u) == 0u && p.g_shift > 0u) {
        const uint32_t n_chunks = p.K >> 4u;
        const uint32_t k_f4 = p.K >> 2u;
        const uint2* row_u2 = reinterpret_cast<const uint2*>(row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

        #define KIRI_CU_W4_MN_ACC(IDX, ACC) \
            if (M > IDX##u) { \
                uint32_t base = IDX##u * k_f4 + c4; \
                float4 xv = __ldg(x4 + base + 0u); \
                float xs = (xv.x + xv.y) + (xv.z + xv.w); \
                float d = fmaf(float(pk.x & 0xFu), xv.x, fmaf(float((pk.x >> 4u) & 0xFu), xv.y, fmaf(float((pk.x >> 8u) & 0xFu), xv.z, float((pk.x >> 12u) & 0xFu) * xv.w))); \
                xv = __ldg(x4 + base + 1u); \
                xs += (xv.x + xv.y) + (xv.z + xv.w); \
                d = fmaf(float((pk.x >> 16u) & 0xFu), xv.x, fmaf(float((pk.x >> 20u) & 0xFu), xv.y, fmaf(float((pk.x >> 24u) & 0xFu), xv.z, fmaf(float((pk.x >> 28u) & 0xFu), xv.w, d)))); \
                xv = __ldg(x4 + base + 2u); \
                xs += (xv.x + xv.y) + (xv.z + xv.w); \
                d = fmaf(float(pk.y & 0xFu), xv.x, fmaf(float((pk.y >> 4u) & 0xFu), xv.y, fmaf(float((pk.y >> 8u) & 0xFu), xv.z, fmaf(float((pk.y >> 12u) & 0xFu), xv.w, d)))); \
                xv = __ldg(x4 + base + 3u); \
                xs += (xv.x + xv.y) + (xv.z + xv.w); \
                d = fmaf(float((pk.y >> 16u) & 0xFu), xv.x, fmaf(float((pk.y >> 20u) & 0xFu), xv.y, fmaf(float((pk.y >> 24u) & 0xFu), xv.z, fmaf(float((pk.y >> 28u) & 0xFu), xv.w, d)))); \
                ACC = fmaf(sc, fmaf(-8.0f, xs, d), ACC); \
            }

        for (uint32_t ch = lane; ch < n_chunks; ch += 32u) {
            uint32_t gi = (ch << 4u) >> p.g_shift;
            float sc = load_scale_clamped_d(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
            uint2 pk = __ldg(row_u2 + ch);
            uint32_t c4 = ch * 4u;
            KIRI_CU_W4_MN_ACC(0, a0);
            KIRI_CU_W4_MN_ACC(1, a1);
            KIRI_CU_W4_MN_ACC(2, a2);
            KIRI_CU_W4_MN_ACC(3, a3);
            KIRI_CU_W4_MN_ACC(4, a4);
            KIRI_CU_W4_MN_ACC(5, a5);
            KIRI_CU_W4_MN_ACC(6, a6);
            KIRI_CU_W4_MN_ACC(7, a7);
        }
        #undef KIRI_CU_W4_MN_ACC

        float bv = p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.0f;
        #define KIRI_CU_W4_MN_OUT(IDX, ACC) \
            if (M > IDX##u) { \
                float v = warp_sum_d(ACC); \
                if (lane == 0u) write_linear_out_d(y0, y1, y2, res_ptr, IDX##u, n, p.N0, p.N1, p.N, p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v + bv); \
            }
        KIRI_CU_W4_MN_OUT(0, a0);
        KIRI_CU_W4_MN_OUT(1, a1);
        KIRI_CU_W4_MN_OUT(2, a2);
        KIRI_CU_W4_MN_OUT(3, a3);
        KIRI_CU_W4_MN_OUT(4, a4);
        KIRI_CU_W4_MN_OUT(5, a5);
        KIRI_CU_W4_MN_OUT(6, a6);
        KIRI_CU_W4_MN_OUT(7, a7);
        #undef KIRI_CU_W4_MN_OUT
        return;
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t gi = 0u; gi < p.n_g; ++gi) {
        uint32_t c0 = gi * gs;
        uint32_t c1 = (c0 + gs < p.K) ? (c0 + gs) : p.K;
        float sc = load_scale_clamped_d(scales, uint64_t(n) * p.n_g + gi, p.s_dt);
        float z = (p.sym != 0u) ? 8.0f : load_f32_d(zeros, uint64_t(n) * p.n_g + gi, p.z_dt);
        for (uint32_t j = c0 + lane; j < c1; j += 32u) {
            uint32_t col = p.packed_w4 ? w4_col_d(j) : j;
            uint8_t b = __ldg(row + (col >> 1u));
            uint32_t nib = ((col & 1u) == 0u) ? (b & 0xFu) : (b >> 4u);
            float w = (float(nib) - z) * sc;
            for (uint32_t m = 0u; m < M; ++m) {
                acc[m] = fmaf(w, load_f32_d(x, uint64_t(m) * p.K + j, p.x_dt), acc[m]);
            }
        }
    }
    float bv = p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.0f;
    for (uint32_t m = 0u; m < M; ++m) {
        float v = warp_sum_d(acc[m]);
        if (lane == 0u) {
            write_linear_out_d(y0, y1, y2, res_ptr, m, n, p.N0, p.N1, p.N,
                               p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v + bv);
        }
    }
}

// Quantized coordinates are exactly representable in TF32. Split FP32
// activations into a leading part and a rounded residual to preserve
// their exponent range and the low-order signal on tensor cores.
__device__ __forceinline__ uint32_t tf32_residual(float value, uint32_t leading) {
    uint32_t rest = 0;
#if __CUDA_ARCH__ >= 800
    asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(rest) : "f"(value - __uint_as_float(leading)));
#endif
    return rest;
}

__device__ __forceinline__ void mma_tf32(float4& d, uint4 a, uint2 b) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
#endif
}

struct Tf32Pair {
    uint4 hi, lo;

    __device__ __forceinline__ void split(float2 a, float2 b) {
        hi = make_uint4(__float_as_uint(a.x) & 0xffffe000u, __float_as_uint(b.x) & 0xffffe000u,
                        __float_as_uint(a.y) & 0xffffe000u, __float_as_uint(b.y) & 0xffffe000u);
        lo = make_uint4(tf32_residual(a.x, hi.x), tf32_residual(b.x, hi.y),
                        tf32_residual(a.y, hi.z), tf32_residual(b.y, hi.w));
    }

    __device__ __forceinline__ void accumulate(float4& dot, float4& correction, uint2 w) const {
        mma_tf32(dot, hi, w);
        mma_tf32(correction, lo, w);
    }
};

__device__ __forceinline__ uint2 expand_int_pair(uint32_t values) {
    const float2 w = __half22float2(*reinterpret_cast<const __half2*>(&values));
    return make_uint2(__float_as_uint(w.x), __float_as_uint(w.y));
}

// Warp-local W4/W8 GEMM. Each lane owns four adjacent K values for
// each 16-wide reduction. Permute the same four columns in A and B so
// they form the two half2 registers expected by mma.sync. W4 consumes
// exactly the layout used for GEMV. Scale the FP32 partial after the
// entire group, preserving small FP32 scales without rounding W to FP16.
__device__ __forceinline__ uint32_t half_bits(__half2 v) {
    return *reinterpret_cast<uint32_t*>(&v);
}

template<bool Bfloat = false>
__device__ __forceinline__ void mma_16x8x16(
    float4& d, uint2 a, uint2 b, uint2 w
) {
#if __CUDA_ARCH__ >= 800
    if constexpr (Bfloat) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
            : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(w.x), "r"(w.y));
        return;
    }
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(w.x), "r"(w.y));
#elif __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(b.x), "r"(w.x));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.y), "r"(b.y), "r"(w.y));
#endif
}

template<bool F16>
__device__ __forceinline__ uint2 load_mma_row(const uint8_t* x, size_t idx) {
    if constexpr (F16) return reinterpret_cast<const uint2*>(x)[idx];
    const float4 v = reinterpret_cast<const float4*>(x)[idx];
    return make_uint2(half_bits(__floats2half2_rn(v.x, v.y)), half_bits(__floats2half2_rn(v.z, v.w)));
}

// Signed byte weights are exactly representable in both FP16 and BF16.
__device__ __forceinline__ unsigned int_pair_bf16(unsigned bits) {
    const auto f = expand_int_pair(bits);
    return __byte_perm(f.x, f.y, 0x7632);
}

// Four logically adjacent nibbles as two interleaved half2 inputs.
// The repacked variant addresses the same byte permutation as GEMV.
__device__ __forceinline__ unsigned load_nibbles4(const uint8_t* w, size_t index, bool packed) {
    if (packed) {
        const size_t word = (index / 32) * 16 + ((index / 2) % 4) * 4 + (index / 8) % 4;
        return reinterpret_cast<const uint32_t*>(w)[word] >> ((index & 1) * 8);
    }
    const unsigned q = reinterpret_cast<const uint16_t*>(w)[index];
    return (q & 15) | ((q & 240) << 12) | ((q & 0x0f00u) >> 4) | ((q & 0xf000u) << 8);
}

// Scalar fragments cover an unaligned K or group boundary. Inactive
// lanes supply zero so every thread can still participate in the MMA.
template<bool W4, int DT, int Tiles, bool FullGroup, bool Scalar = false>
__global__ void kiri_cuda_quant_mma(
    const uint8_t* __restrict__ x, const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ scales, const uint8_t* __restrict__ zeros, const uint8_t* __restrict__ bias,
    uint8_t* y0, uint8_t* y1, uint8_t* y2, const uint8_t* res, LinearParams p
) {
    const unsigned warp = threadIdx.x / 32;
    const unsigned lane = threadIdx.x & 31, row = lane / 4, col = lane % 4;
    const unsigned m = blockIdx.y * 16 + row;
    const bool split = p.split_k > 1;
    const unsigned n = (split ? blockIdx.x : blockIdx.x * 4 + warp) * (8 * Tiles);
    if (n >= p.N) return;
    // Lanes beyond the final column reuse a valid row during collective
    // operations. Their results are discarded before the epilogue.
    unsigned source[Tiles];
    #pragma unroll
    for (int j = 0; j < Tiles; ++j) source[j] = min(n + 8 * j + row, p.N - 1);
    float4 result[Tiles]{};
    for (unsigned group = split ? warp : 0; group < p.n_g; group += p.split_k) {
        uint4 packed[Tiles];
        float scale[Tiles];
        #pragma unroll
        for (int j = 0; j < Tiles; ++j) {
            const size_t gi = size_t(source[j]) * p.n_g + group;
            scale[j] = load_scale_clamped_d(scales, gi, p.s_dt);
            if constexpr (W4 && FullGroup) packed[j] = reinterpret_cast<const uint4*>(weight)[gi * 4 + col];
        }
#if __CUDA_ARCH__ >= 800
        constexpr bool precise = DT == 0;
#else
        constexpr bool precise = false;
#endif
        float4 dot[Tiles]{}, correction[Tiles]{};
        const unsigned last = FullGroup ? p.K : min(p.K, (group + 1) * p.group_size);
        const unsigned count = FullGroup ? kW4PackCols / 16 : (last - group * p.group_size + 15) / 16;
        // With asymmetric weights each output differs from a centered
        // integer dot product by a multiple of the same activation sum.
        // Compute it once per group with the same matrix fragments.
        float4 sum{}, low{};
        #pragma unroll 8
        for (unsigned t = 0; t < count; ++t) {
            const unsigned begin = group * p.group_size + t * 16 + col * 4;
            const unsigned k4 = W4 && FullGroup
                ? group * 32 + (t / 2) * 8 + 2 * col + (t & 1)
                : min(group * (p.group_size / 4) + t * 4 + col, last / 4 - 1);
            const bool valid = FullGroup || group * (p.group_size / 4) + t * 4 + col < last / 4;
            const size_t ia = size_t(m) * (p.K / 4) + k4, ib = ia + size_t(2) * p.K;
            Tf32Pair first, second;
            uint2 a, b;
            if constexpr (precise) {
                auto read = [&](unsigned r, size_t idx) {
                    if (r >= p.M) return float4{};
                    if constexpr (Scalar) {
                        const size_t base = size_t(r) * p.K + begin;
                        auto get = [&](unsigned i) {
                            return begin + i < last ? load_f32_d(x, base + i, p.x_dt) : 0.f;
                        };
                        return make_float4(get(0), get(1), get(2), get(3));
                    }
                    return valid ? reinterpret_cast<const float4*>(x)[idx] : float4{};
                };
                const float4 x0 = read(m, ia), x1 = read(m + 8, ib);
                first.split(make_float2(x0.x, x0.y), make_float2(x1.x, x1.y));
                second.split(make_float2(x0.z, x0.w), make_float2(x1.z, x1.w));
            } else {
                a = valid && m < p.M ? load_mma_row<DT != 0>(x, ia) : uint2{};
                b = valid && m + 8 < p.M ? load_mma_row<DT != 0>(x, ib) : uint2{};
            }
            if (!FullGroup && !p.sym) {
                if constexpr (precise) {
                    const uint2 ones = make_uint2(0x3f800000u, 0x3f800000u);
                    first.accumulate(sum, low, ones);
                    second.accumulate(sum, low, ones);
                } else {
                    const unsigned pair = DT == 2 ? 0x3f803f80u : 0x3c003c00u;
                    mma_16x8x16<DT == 2>(sum, a, b, make_uint2(pair, pair));
                }
            }
            #pragma unroll
            for (int j = 0; j < Tiles; ++j) {
                uint2 w;
                if constexpr (Scalar) {
                    auto get = [&](unsigned i) {
                        unsigned c = begin + i;
                        if (c >= last) return 0.f;
                        if constexpr (W4) {
                            if (p.packed_w4) c = w4_col_d(c);
                            const auto q = weight[size_t(source[j]) * p.packed_stride + c / 2];
                            return float((q >> (4 * (c & 1))) & 15) - 8.f;
                        } else return float(reinterpret_cast<const int8_t*>(weight)[size_t(source[j]) * p.K + c]);
                    };
                    w.x = half_bits(__floats2half2_rn(get(0), get(1)));
                    w.y = half_bits(__floats2half2_rn(get(2), get(3)));
                } else if constexpr (W4) {
                    unsigned v;
                    if constexpr (FullGroup) {
                        const uint4 words = packed[j];
                        v = t < 2 ? words.x : t < 4 ? words.y : t < 6 ? words.z : words.w;
                        v >>= (t & 1) * 8;
                    } else {
                        const size_t idx = size_t(source[j]) * (p.K / 4) + k4;
                        v = load_nibbles4(weight, idx, p.packed_w4);
                    }
                    w.x = half_bits(__hsub2(nibble_pair(v, 0x000f000fu), __float2half2_rn(1032.f)));
                    w.y = half_bits(__hfma2(nibble_pair(v, 0x00f000f0u),
                                            __float2half2_rn(1.f / 16.f), __float2half2_rn(-72.f)));
                } else {
                    const size_t idx = size_t(source[j]) * (p.K / 4) + k4;
                    const uint32_t v = reinterpret_cast<const uint32_t*>(weight)[idx] ^ 0x80808080u;
                    const uint32_t lo = __byte_perm(v, 0x64646464u, 0x4140);
                    const uint32_t hi = __byte_perm(v, 0x64646464u, 0x4342);
                    const __half2 off = __float2half2_rn(1152.f);
                    w.x = half_bits(__hsub2(*reinterpret_cast<const __half2*>(&lo), off));
                    w.y = half_bits(__hsub2(*reinterpret_cast<const __half2*>(&hi), off));
                }
                if constexpr (precise) {
                    first.accumulate(dot[j], correction[j], expand_int_pair(w.x));
                    second.accumulate(dot[j], correction[j], expand_int_pair(w.y));
                } else {
                    if constexpr (DT == 2) w = make_uint2(int_pair_bf16(w.x), int_pair_bf16(w.y));
                    mma_16x8x16<DT == 2>(dot[j], a, b, w);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < Tiles; ++j) {
            const float s0 = __shfl_sync(0xffffffff, scale[j], col * 8);
            const float s1 = __shfl_sync(0xffffffff, scale[j], col * 8 + 4);
            if (!FullGroup && !p.sym) {
                const float z = (W4 ? 8.f : 0.f) - load_f32_d(zeros, size_t(source[j]) * p.n_g + group, p.z_dt);
                const float z0 = __shfl_sync(0xffffffff, z, col * 8);
                const float z1 = __shfl_sync(0xffffffff, z, col * 8 + 4);
                dot[j].x = fmaf(sum.x + low.x, z0, dot[j].x);
                dot[j].y = fmaf(sum.y + low.y, z1, dot[j].y);
                dot[j].z = fmaf(sum.z + low.z, z0, dot[j].z);
                dot[j].w = fmaf(sum.w + low.w, z1, dot[j].w);
            }
            result[j].x = fmaf(dot[j].x + correction[j].x, s0, result[j].x);
            result[j].y = fmaf(dot[j].y + correction[j].y, s1, result[j].y);
            result[j].z = fmaf(dot[j].z + correction[j].z, s0, result[j].z);
            result[j].w = fmaf(dot[j].w + correction[j].w, s1, result[j].w);
        }
    }
    // When M*N is small, use all four warps for a single tile. Reduction
    // stays inside the CTA, so no global partials or extra launch are needed.
    if (split) {
        __shared__ float4 partial[3][Tiles][32];
        if (warp != 0) {
            #pragma unroll
            for (int j = 0; j < Tiles; ++j) partial[warp - 1][j][lane] = result[j];
        }
        __syncthreads();
        if (warp != 0) return;
        #pragma unroll
        for (int w = 0; w < 3; ++w) {
            #pragma unroll
            for (int j = 0; j < Tiles; ++j) {
                float4 u = partial[w][j][lane];
                result[j].x += u.x; result[j].y += u.y;
                result[j].z += u.z; result[j].w += u.w;
            }
        }
    }
    // The common unpartitioned output is already in adjacent pairs.
    if (!Scalar && n + Tiles * 8 <= p.N && !(p.N & 1) && p.N0 == p.N && p.out_dt == p.x_dt && !p.has_bias && !p.fused_act && !p.fused_res) {
        #pragma unroll
        for (int j = 0; j < Tiles; ++j) {
            const float4 v = result[j];
            const unsigned gn = n + j * 8 + col * 2;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned gm = m + i * 8;
                if (gm >= p.M) continue;
                const float2 u = i ? make_float2(v.z, v.w) : make_float2(v.x, v.y);
                const size_t idx = (size_t(gm) * p.N + gn) / 2;
                if constexpr (DT == 1) reinterpret_cast<__half2*>(y0)[idx] = __float22half2_rn(u);
                else if constexpr (DT == 2) {
                    reinterpret_cast<uint32_t*>(y0)[idx] =
                        f32_to_bf16_d(u.x) | (uint32_t(f32_to_bf16_d(u.y)) << 16);
                } else reinterpret_cast<float2*>(y0)[idx] = u;
            }
        }
        return;
    }
    #pragma unroll
    for (int j = 0; j < Tiles; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned gm = m + i / 2 * 8, gn = n + j * 8 + col * 2 + i % 2;
            if (gm >= p.M || gn >= p.N) continue;
            const float4 r = result[j];
            float v = i == 0 ? r.x : i == 1 ? r.y : i == 2 ? r.z : r.w;
            if (p.has_bias) v += load_f32_d(bias, gn, p.b_dt);
            write_linear_out_d(y0, y1, y2, res, gm, gn, p.N0, p.N1, p.N, p.out_dt, p.res_dt,
                               p.fused_act, p.fused_res, p.res_alpha, v);
        }
    }
}

// ============================================================================
// 4. W8 Linear: Split-K M==1 GEMV, MN (2..8), tiled GEMM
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
        v = linear_epilogue_d(v, res_ptr, n, p.res_dt, p.fused_act, p.fused_res, p.res_alpha);
        store_f32_d(y, n, p.out_dt, v);
    }
}

__device__ __forceinline__ void dense_write_d(
    const uint8_t* bias, uint8_t* y, const uint8_t* res,
    unsigned m, unsigned n, float acc, LinearParams p
) {
    if (m >= p.M || n >= p.N) return;
    const size_t off = size_t(m) * p.N + n;
    if (p.has_bias) acc += load_f32_d(bias, n, p.b_dt);
    store_f32_d(y, off, p.out_dt, linear_epilogue_d(
        acc, res, off, p.res_dt, p.fused_act, p.fused_res, p.res_alpha));
}

template<int DT>
__global__ void kiri_cuda_dense_vec(
    const uint8_t* x, const uint8_t* w, const uint8_t* bias,
    uint8_t* y, const uint8_t* res, LinearParams p
) {
    const unsigned n = blockIdx.x * 4 + threadIdx.x / 32;
    if (n >= p.N) return;
    const unsigned lane = threadIdx.x % 32;
    float4 sum{};
    #pragma unroll 4
    for (unsigned k = lane; k < p.K / 4; k += 32) {
        const float4 a = load_vec_d<DT,4>(x, k);
        const float4 b = load_vec_d<DT,4>(w, size_t(n) * (p.K / 4) + k);
        sum.x = fmaf(a.x,b.x,sum.x); sum.y = fmaf(a.y,b.y,sum.y);
        sum.z = fmaf(a.z,b.z,sum.z); sum.w = fmaf(a.w,b.w,sum.w);
    }
    const float v = warp_sum_d((sum.x + sum.y) + (sum.z + sum.w));
    if (!lane) dense_write_d(bias, y, res, 0, n, v, p);
}

// One warp computes two 16x8 fragments. Match the native type on both
// sides, especially for BF16 whose exponent can exceed the FP16 range.
template<bool Bfloat>
__global__ void kiri_cuda_dense_mma(
    const uint2* x, const uint2* w, const uint8_t* bias,
    uint8_t* y, const uint8_t* res, LinearParams p
) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned row = lane / 4, col = lane % 4, stride = p.K / 4;
    const unsigned m = blockIdx.y * 16 + row;
    const bool split = p.split_k == 4;
    const unsigned n = (split ? blockIdx.x : blockIdx.x * 4 + warp) * 16;
    if (n >= p.N) return;
    float4 acc[2]{};
    #pragma unroll 4
    for (unsigned k = (split ? warp * 4 : 0) + col; k < stride; k += 4 * p.split_k) {
        const uint2 a = m < p.M ? x[size_t(m) * stride + k] : uint2{};
        const uint2 b = m + 8 < p.M ? x[size_t(m + 8) * stride + k] : uint2{};
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned r = n + 8 * j + row;
            const uint2 q = r < p.N ? w[size_t(r) * stride + k] : uint2{};
            mma_16x8x16<Bfloat>(acc[j], a, b, q);
        }
    }
    if (split) {
        __shared__ float4 partial[3][2][32];
        if (warp) {
            partial[warp-1][0][lane] = acc[0];
            partial[warp-1][1][lane] = acc[1];
        }
        __syncthreads();
        if (warp) return;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                const float4 v = partial[i][j][lane];
                acc[j].x += v.x; acc[j].y += v.y;
                acc[j].z += v.z; acc[j].w += v.w;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const unsigned c = n + j * 8 + 2 * col;
        dense_write_d(bias, y, res, m, c, acc[j].x, p);
        dense_write_d(bias, y, res, m, c+1, acc[j].y, p);
        dense_write_d(bias, y, res, m+8, c, acc[j].z, p);
        dense_write_d(bias, y, res, m+8, c+1, acc[j].w, p);
    }
}

// Four-by-four register tiles keep the scalar FP32 accumulation order.
// Pad shared rows so each warp can read a column without bank conflicts.
// For partial or asymmetric quantization groups, keep both activations
// and dequantized weights in FP32, including the full exponent of BF16.
template<int Bits>
__global__ void kiri_cuda_linear_tile(
    const uint8_t* x, const uint8_t* w, const uint8_t* scales,
    const uint8_t* zeros, const uint8_t* bias,
    uint8_t* y, uint8_t* y1, uint8_t* y2, const uint8_t* res, LinearParams p
) {
    __shared__ float a[32][17], b[64][17];
    const unsigned tid = threadIdx.x, row = tid / 4, col = (tid % 4) * 4;
    const unsigned m0 = blockIdx.y * 32, n0 = blockIdx.x * 64;
    float acc[4][4]{};
    for (unsigned k = 0; k < p.K; k += 16) {
        if constexpr (!Bits) {
            const size_t pos = (k + col) / 4, stride = p.K / 4;
            const float4 v = m0 + row < p.M
                ? reinterpret_cast<const float4*>(x)[(m0 + row) * stride + pos] : float4{};
            a[row][col] = v.x; a[row][col+1] = v.y; a[row][col+2] = v.z; a[row][col+3] = v.w;
            #pragma unroll
            for (int i = 0; i < 64; i += 32) {
                const unsigned n = n0 + row + i;
                const float4 u = n < p.N
                    ? reinterpret_cast<const float4*>(w)[n * stride + pos] : float4{};
                b[row+i][col] = u.x; b[row+i][col+1] = u.y; b[row+i][col+2] = u.z; b[row+i][col+3] = u.w;
            }
        } else {
            const unsigned t = tid % 16, gk = k + t;
            const unsigned gi = gk / p.group_size;
            #pragma unroll
            for (int i = 0; i < 32; i += 8) {
                const unsigned r = tid / 16 + i, m = m0 + r;
                a[r][t] = m < p.M && gk < p.K ? load_f32_d(x, size_t(m) * p.K + gk, p.x_dt) : 0.f;
            }
            const unsigned c = Bits == 4 && p.packed_w4 ? w4_col_d(gk) : gk;
            #pragma unroll
            for (int i = 0; i < 64; i += 8) {
                const unsigned r = tid / 16 + i, n = n0 + r;
                float v = 0.f;
                if (n < p.N && gk < p.K) {
                    const size_t index = size_t(n) * p.n_g + gi;
                    const float sc = load_scale_clamped_d(scales, index, p.s_dt);
                    const float z = p.sym ? (Bits == 4 ? 8.f : 0.f) : load_f32_d(zeros, index, p.z_dt);
                    if constexpr (Bits == 4) {
                        const unsigned q = w[size_t(n) * p.packed_stride + c / 2];
                        v = (float((q >> (4 * (c & 1))) & 15) - z) * sc;
                    } else {
                        v = (float(reinterpret_cast<const int8_t*>(w)[size_t(n) * p.K + c]) - z) * sc;
                    }
                }
                b[r][t] = v;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(a[tid / 16 + 8 * i][t], b[tid % 16 + 16 * j][t], acc[i][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned m = m0 + tid / 16 + 8*i, n = n0 + tid % 16 + 16*j;
            if constexpr (!Bits) dense_write_d(bias, y, res, m, n, acc[i][j], p);
            else if (m < p.M && n < p.N) {
                float v = acc[i][j];
                if (p.has_bias) v += load_f32_d(bias, n, p.b_dt);
                write_linear_out_d(y, y1, y2, res, m, n, p.N0, p.N1, p.N,
                                   p.out_dt, p.res_dt, p.fused_act, p.fused_res, p.res_alpha, v);
            }
        }
    }
}

__device__ __forceinline__ uint32_t unpack_e8_code_d(const uint8_t* row_ptr, uint32_t b, uint32_t k_level) {
    if (k_level == 4u) return uint32_t(reinterpret_cast<const uint16_t*>(row_ptr)[b]);
    if (k_level == 2u) return uint32_t(row_ptr[b]);
    if (k_level >= 5u) {
        const uint32_t off = k_level == 6u ? 3u * b : (b / 2) * 5u + 2 * (b & 1u);
        const uint32_t raw = row_ptr[off] | (uint32_t(row_ptr[off + 1]) << 8) |
                             (uint32_t(row_ptr[off + 2]) << 16);
        return k_level == 6u ? raw : ((raw >> ((b & 1u) * 4)) & 0xfffffu);
    }
    uint32_t off = (b >> 1u) * 3u;
    if ((b & 1u) == 0u) return uint32_t(row_ptr[off]) | (uint32_t(row_ptr[off + 1u] & 0x0Fu) << 8u);
    return (uint32_t(row_ptr[off + 1u]) >> 4u) | (uint32_t(row_ptr[off + 2u]) << 4u);
}

__device__ __forceinline__ float e8_component(unsigned word, unsigned level) {
    const int q = int(word & 15u);
    return float(level == 3 ? q - 8 : 2 * q - 15) * 0.25f;
}

// A full K6 lookup table would require 128 MiB of device memory.
// Decode these wider formats in registers using the same integer rules
// as CPU and WebAssembly. Keep the common LUT paths small.
__device__ __noinline__ void decode_wide_e8(unsigned code, unsigned level, float4& lo, float4& hi) {
    int32_t q[8];
    if (level == 5) kiri::quant::decode_e8_k5_i8(int(code), q);
    else kiri::quant::decode_e8_k6_i8(int(code), q);
    lo = make_float4(0.25f * q[0], 0.25f * q[1], 0.25f * q[2], 0.25f * q[3]);
    hi = make_float4(0.25f * q[4], 0.25f * q[5], 0.25f * q[6], 0.25f * q[7]);
}

__device__ __forceinline__ void load_e8_code(const uint32_t* lut, unsigned code, unsigned level,
                                               float4& lo, float4& hi) {
    if (level == 2) {
        lo = reinterpret_cast<const float4*>(lut)[2 * code];
        hi = reinterpret_cast<const float4*>(lut)[2 * code + 1];
    } else if (level > 4) {
        decode_wide_e8(code, level, lo, hi);
    } else {
        const unsigned word = lut[code];
        lo = make_float4(e8_component(word, level), e8_component(word >> 4, level),
                         e8_component(word >> 8, level), e8_component(word >> 12, level));
        hi = make_float4(e8_component(word >> 16, level), e8_component(word >> 20, level),
                         e8_component(word >> 24, level), e8_component(word >> 28, level));
    }
}

__device__ __forceinline__ float e8_dot(const uint8_t* x, uint64_t base, unsigned k,
                                        float4 lo, float4 hi, E8Params p) {
    float4 a{}, b{};
    if (k + 8 <= p.K && p.x_dt == 0 && p.K % 4 == 0) {
        const auto* src = reinterpret_cast<const float4*>(x) + (base + k) / 4;
        a = src[0];
        b = src[1];
    } else {
        // A code always contains eight coordinates. An activation row
        // can end inside the last code, including in a shared arena.
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (k + j < p.K) reinterpret_cast<float*>(&a)[j] = load_f32_d(x, base + k + j, p.x_dt);
            if (k + j + 4 < p.K) reinterpret_cast<float*>(&b)[j] = load_f32_d(x, base + k + j + 4, p.x_dt);
        }
    }
    return lo.x * a.x + lo.y * a.y + lo.z * a.z + lo.w * a.w
         + hi.x * b.x + hi.y * b.y + hi.z * b.z + hi.w * b.w;
}

__device__ __forceinline__ float load_e8_scale_d(
    const uint8_t* scales, uint64_t idx, uint32_t s_dt,
    const uint8_t* scale_row, uint64_t row, uint32_t sr_dt, uint32_t has_scale_row
) {
    if (has_scale_row != 0u && s_dt == 4u) {
        return load_scale_clamped_d(scale_row, row, sr_dt) * (float(scales[idx]) * (1.0f / 255.0f));
    }
    return load_scale_clamped_d(scales, idx, s_dt);
}

__global__ void kiri_cuda_e8_gemv_m1(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const uint8_t* __restrict__ bias,
    const uint32_t* __restrict__ lut,
    uint8_t* y,
    const uint8_t* __restrict__ res_ptr,
    const uint8_t* __restrict__ scale_row,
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
        float sc = load_e8_scale_d(scales, uint64_t(n) * p.n_g + gi, p.s_dt, scale_row, n, p.sr_dt, p.has_scale_row);
        float4 lo, hi;
        load_e8_code(lut, code, p.k_level, lo, hi);
        uint32_t k = b * 8u;
        const float d = e8_dot(x, 0, k, lo, hi, p);
        acc = fmaf(sc, d, acc);
    }
    acc = warp_sum_d(acc);
    if (lane == 0u) {
        float v = acc + (p.has_bias ? load_f32_d(bias, n, p.b_dt) : 0.0f);
        v = linear_epilogue_d(v, res_ptr, n, p.res_dt, p.fused_act, p.fused_res, p.res_alpha);
        store_f32_d(y, n, p.out_dt, v);
    }
}

// Projections of an invariant tensor share one bitwise comparison. The
// flag is on-device so a captured graph can reuse its cache without any
// host round-trip, including when input shape changes between replays.
struct alignas(16) LicmState {
    size_t count;
    int changed;
};

// Compare independent stripes in parallel. A changed length invalidates
// every projection of this input, even if a shorter prefix is identical.
__global__ void kiri_cuda_compare_licm(const uint32_t* x, LicmState* state, size_t count) {
    auto* previous = reinterpret_cast<uint32_t*>(state + 1);
    bool changed = false;
    if (!threadIdx.x && !blockIdx.x) {
        changed = count != state->count;
        state->count = count;
    }
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += size_t(blockDim.x) * gridDim.x) {
        const uint32_t value = x[i];
        if (value != previous[i]) {
            changed = true;
            previous[i] = value;
        }
    }
    if (__syncthreads_or(changed) && !threadIdx.x) atomicExch(&state->changed, 1);
}

__global__ void kiri_cuda_dense_gemm_f32(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ bias,
    uint8_t* y,
    const uint8_t* __restrict__ res_ptr,
    LinearParams p, const LicmState* state = nullptr, float* cached = nullptr
) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t m0 = blockIdx.y * 16u;
    const uint32_t n0 = blockIdx.x * 16u;
    const uint32_t gm = m0 + ty;
    const uint32_t gn = n0 + tx;
    if (state && !state->changed) {
        if (gm < p.M && gn < p.N) {
            const size_t i = size_t(gm) * p.N + gn;
            reinterpret_cast<float*>(y)[i] = cached[i];
        }
        return;
    }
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
        v = linear_epilogue_d(v, res_ptr, oidx, p.res_dt, p.fused_act, p.fused_res, p.res_alpha);
        store_f32_d(y, oidx, p.out_dt, v);
        if (cached) cached[oidx] = v;
    }
}

template<int Level, int Warps, bool Half>
__global__ void kiri_cuda_e8_mma(
    const uint8_t* x, const uint8_t* codes, const uint8_t* scales, const uint8_t* bias,
    const uint32_t* lut, uint8_t* y, const uint8_t* res, const uint8_t* scale_row, E8Params p
) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned row = lane / 4, col = lane % 4;
    const unsigned m = blockIdx.y * 16 + row, n = blockIdx.x * 8;
    const unsigned source = min(n + row, p.N - 1);
    const uint8_t* rp = codes + size_t(source) * p.row_bytes;
    float4 result{};
    for (unsigned group = warp; group < p.n_g; group += Warps) {
        const float sc = load_e8_scale_d(scales, size_t(source) * p.n_g + group, p.s_dt, scale_row, source, p.sr_dt, p.has_scale_row);
        // Four adjacent lanes cover one 16-code quantization group.
        // Read each code and look it up once, then share its coordinates.
        const auto* words = reinterpret_cast<const uint16_t*>(rp) + (group * 4 + col) * Level;
        const unsigned a0 = words[0], a1 = words[1], a2 = words[2];
        unsigned entries[4];
        if constexpr (Level == 4) {
            entries[0] = lut[a0]; entries[1] = lut[a1]; entries[2] = lut[a2]; entries[3] = lut[words[3]];
        } else {
            entries[0] = lut[a0 & 4095];
            entries[1] = lut[((a0 >> 12) | (a1 << 4)) & 4095];
            entries[2] = lut[((a1 >> 8) | (a2 << 8)) & 4095];
            entries[3] = lut[a2 >> 4];
        }
        // Coordinates are immutable. Decode the first tile while an
        // earlier operator is still producing the activation.
        if (group == warp) wait_for_input();
        float4 dot{}, correction{};
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const size_t i = size_t(m) * (p.K / 4) + group * 32 + t * 4 + col;
            const size_t j = i + size_t(2) * p.K;
            // Each input load spans half a code. The coordinates are
            // multiples of 1/4, exactly representable in all three formats.
            const unsigned left = __shfl_sync(0xffffffffu, entries[(t % 2) * 2], t / 2, 4);
            const unsigned right = __shfl_sync(0xffffffffu, entries[(t % 2) * 2 + 1], t / 2, 4);
            const unsigned word = col < 2 ? left : right;
            const unsigned pair = word >> ((col & 1) * 16);
            if constexpr (Half) {
                const auto* input = reinterpret_cast<const uint2*>(x);
                const uint2 a = m < p.M ? input[i] : uint2{};
                const uint2 b = m + 8 < p.M ? input[j] : uint2{};
                uint2 w = make_uint2(
                    half_bits(__floats2half2_rn(e8_component(pair, Level), e8_component(pair >> 4, Level))),
                    half_bits(__floats2half2_rn(e8_component(pair >> 8, Level), e8_component(pair >> 12, Level))));
                if (p.x_dt == 2) {
                    w = make_uint2(int_pair_bf16(w.x), int_pair_bf16(w.y));
                    mma_16x8x16<true>(dot, a, b, w);
                } else mma_16x8x16(dot, a, b, w);
            } else {
                const auto* input = reinterpret_cast<const float4*>(x);
                const float4 a = m < p.M ? input[i] : float4{};
                const float4 b = m + 8 < p.M ? input[j] : float4{};
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const unsigned bits = pair >> (r * 8);
                    const uint2 w = make_uint2(__float_as_uint(e8_component(bits, Level)),
                                               __float_as_uint(e8_component(bits >> 4, Level)));
                    Tf32Pair pair_input;
                    pair_input.split(r ? make_float2(a.z, a.w) : make_float2(a.x, a.y),
                                     r ? make_float2(b.z, b.w) : make_float2(b.x, b.y));
                    pair_input.accumulate(dot, correction, w);
                }
            }
        }
        const float s0 = __shfl_sync(0xffffffffu, sc, col * 8);
        const float s1 = __shfl_sync(0xffffffffu, sc, col * 8 + 4);
        result.x = fmaf(dot.x + correction.x, s0, result.x);
        result.y = fmaf(dot.y + correction.y, s1, result.y);
        result.z = fmaf(dot.z + correction.z, s0, result.z);
        result.w = fmaf(dot.w + correction.w, s1, result.w);
    }
    __shared__ float4 tile[Warps - 1][32];
    if (warp) tile[warp - 1][lane] = result;
    __syncthreads();
    if (warp) return;
    #pragma unroll
    for (int i = 0; i < Warps - 1; ++i) {
        const float4 other = tile[i][lane];
        result.x += other.x; result.y += other.y;
        result.z += other.z; result.w += other.w;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned gm = m + (i / 2) * 8, gn = n + col * 2 + i % 2;
        if (gm >= p.M || gn >= p.N) continue;
        const size_t idx = size_t(gm) * p.N + gn;
        float v = i == 0 ? result.x : i == 1 ? result.y : i == 2 ? result.z : result.w;
        if (p.has_bias) v += load_f32_d(bias, gn, p.b_dt);
        v = linear_epilogue_d(v, res, idx, p.res_dt, p.fused_act, p.fused_res, p.res_alpha);
        store_f32_d(y, idx, p.out_dt, v);
    }
}

template<int Block>
__global__ void kiri_cuda_e8_gemm_f32(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    const uint8_t* __restrict__ bias,
    const uint32_t* __restrict__ lut,
    uint8_t* y,
    const uint8_t* __restrict__ res_ptr,
    const uint8_t* __restrict__ scale_row,
    E8Params p
) {
    // One code and eight input values per lane. Pad rows so the
    // transposed reads for a dot product hit distinct shared banks.
    constexpr int T = 1024 / Block, Lanes = T / 8;
    __shared__ float a[Block][T + 1], b[Block][T + 1];
    const unsigned tid = threadIdx.x, row = tid / Lanes, col = tid % Lanes;
    const unsigned m0 = blockIdx.y * Block, n0 = blockIdx.x * Block;
    const unsigned m = m0 + tid / 16, n = n0 + tid % 16;
    float acc[Block / 8][Block / 16]{};
    for (unsigned base = 0; base < p.K; base += T) {
        const unsigned offset = base + col * 8, block = offset / 8;
        float4 x0{}, x1{}, w0{}, w1{};
        if (m0 + row < p.M && offset < p.K) {
            const size_t id = size_t(m0 + row) * p.K + offset;
            if (p.K % 8 == 0) {
                auto read = [&](auto dtype) {
                    x0 = load_vec_d<decltype(dtype)::value,4>(x, id / 4);
                    x1 = load_vec_d<decltype(dtype)::value,4>(x, id / 4 + 1);
                };
                if (!p.x_dt) read(std::integral_constant<int,0>{});
                else if (p.x_dt == 1) read(std::integral_constant<int,1>{});
                else read(std::integral_constant<int,2>{});
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (offset + j < p.K) reinterpret_cast<float*>(&x0)[j] = load_f32_d(x, id + j, p.x_dt);
                    if (offset + 4 + j < p.K) reinterpret_cast<float*>(&x1)[j] = load_f32_d(x, id + 4 + j, p.x_dt);
                }
            }
        }
        float sc = 0.f;
        if (n0 + row < p.N && block < p.B_blk) {
            const auto* rp = codes + size_t(n0 + row) * p.row_bytes;
            const unsigned code = unpack_e8_code_d(rp, block, p.k_level);
            load_e8_code(lut, code, p.k_level, w0, w1);
            sc = load_e8_scale_d(scales, size_t(n0 + row) * p.n_g + block / p.g_blk, p.s_dt, scale_row, n0 + row, p.sr_dt, p.has_scale_row);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[row][col * 8 + j] = reinterpret_cast<float*>(&x0)[j];
            a[row][col * 8 + 4 + j] = reinterpret_cast<float*>(&x1)[j];
            b[row][col * 8 + j] = sc * reinterpret_cast<float*>(&w0)[j];
            b[row][col * 8 + 4 + j] = sc * reinterpret_cast<float*>(&w1)[j];
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < T; ++i) {
            #pragma unroll
            for (int j = 0; j < Block / 16; ++j) {
                const float v = b[tid % 16 + j * 16][i];
                #pragma unroll
                for (int r = 0; r < Block / 8; ++r)
                    acc[r][j] = fmaf(v, a[tid / 16 + r * 8][i], acc[r][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < Block / 16; ++j) {
        const unsigned gn = n + j * 16;
        if (gn >= p.N) continue;
        const float z = p.has_bias ? load_f32_d(bias, gn, p.b_dt) : 0.f;
        #pragma unroll
        for (int r = 0; r < Block / 8; ++r) {
            if (m + r * 8 < p.M) {
                const size_t i = size_t(m + r * 8) * p.N + gn;
                const float v = linear_epilogue_d(acc[r][j] + z, res_ptr, i, p.res_dt,
                                                  p.fused_act, p.fused_res, p.res_alpha);
                store_f32_d(y, i, p.out_dt, v);
            }
        }
    }
}

// One independent Walsh-Hadamard block per warp. Hold each lane's
// columns in registers, communicating only for the first five stages.
template<int Block>
__global__ void kiri_cuda_warp_fwht(const uint8_t* x, const int8_t* signs, uint8_t* y,
                                   size_t blocks, unsigned k, unsigned x_dt, unsigned y_dt, bool inverse) {
    constexpr int Count = Block / 32;
    const unsigned lane = threadIdx.x & 31;
    const size_t block = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (block >= blocks) return;
    const size_t base = block * Block + lane;
    const unsigned col = base % k;
    const float inv_sqrt = rsqrtf(float(Block));
    float v[Count];
    #pragma unroll
    for (int j = 0; j < Count; ++j) {
        v[j] = load_f32_d(x, base + j * 32, x_dt);
        if (!inverse) v[j] *= float(__ldg(signs + col + j * 32));
    }
    #pragma unroll
    for (unsigned h = 1; h < 32; h <<= 1) {
        #pragma unroll
        for (int j = 0; j < Count; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, v[j], h);
            v[j] = (lane & h) ? other - v[j] : v[j] + other;
        }
    }
    #pragma unroll
    for (int h = 1; h < Count; h <<= 1) {
        #pragma unroll
        for (int j = 0; j < Count; ++j) {
            if (!(j & h)) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < Count; ++j) {
        float r = v[j] * inv_sqrt;
        if (inverse) r *= float(__ldg(signs + col + j * 32));
        store_f32_d(y, base + j * 32, y_dt, r);
    }
}

__device__ __forceinline__ void fwht_butterflies(float* buf, unsigned blk) {
    __syncthreads();
    for (unsigned h = 1; h < blk; h <<= 1) {
        for (unsigned p = threadIdx.x; p < blk / 2; p += blockDim.x) {
            const unsigned j = 2 * p - (p & (h - 1));
            const float a = buf[j], b = buf[j + h];
            buf[j] = a + b;
            buf[j + h] = a - b;
        }
        __syncthreads();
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
    fwht_butterflies(buf, blk);
    for (uint32_t i = threadIdx.x; i < blk; i += blockDim.x) {
        float v = buf[i] * inv_sqrt;
        if (has_signs != 0u && inverse != 0u) v *= float(__ldg(signs + b_col + i));
        store_f32_d(y, base + i, y_dt, v);
    }
}

// ============================================================================
// 6. Embedding, Norms, Elementwise, Transpose, Slice, GLU, Softmax
// ============================================================================

struct EmbeddingRows {
    const int32_t* map;
    unsigned size;
    bool cold, scatter;

    __device__ __forceinline__ int64_t lookup(const uint8_t* ids, size_t m, unsigned dt) const {
        const int64_t id = dt == 6 ? reinterpret_cast<const int64_t*>(ids)[m]
                                   : reinterpret_cast<const int32_t*>(ids)[m];
        if (!map) return id;
        const int32_t row = map[id < 0 ? 0 : (id >= size ? size - 1 : unsigned(id))];
        return cold ? ~row : row;
    }
};

// One thread per eight-coordinate code. When inverse FWHT is requested
// keep the temporary row in FP32 even for a low precision output.
__global__ void kiri_cuda_e8_embedding(
    const uint8_t* ids, const uint8_t* codes, const uint8_t* scales, const uint8_t* row_scale,
    const uint32_t* lut, uint8_t* out, E8Params p, unsigned row_dt, EmbeddingRows rows,
    const int8_t* signs
) {
    const unsigned block = blockIdx.x * blockDim.x + threadIdx.x;
    if (block >= p.B_blk) return;
    const size_t m = blockIdx.y + blockIdx.z * gridDim.y;
    if (m >= p.M) return;
    const int64_t row = rows.lookup(ids, m, p.x_dt);
    if (row < 0 || row >= p.N) {
        if (rows.scatter) return;
        for (unsigned j = 0; j < 8 && block * 8 + j < p.K; ++j)
            store_f32_d(out, m * p.K + block * 8 + j, p.out_dt, 0.f);
        return;
    }
    const unsigned code = unpack_e8_code_d(codes + size_t(row) * p.row_bytes, block, p.k_level);
    float4 lo, hi;
    load_e8_code(lut, code, p.k_level, lo, hi);
    const size_t gi = size_t(row) * p.n_g + block / p.g_blk;
    float scale;
    if (p.s_dt == 4) {
        const float r = load_f32_d(row_scale, row, row_dt);
        scale = rows.map ? __half2float(__float2half_rn(r * (scales[gi] / 255.f)))
                         : r * (scales[gi] * (1.f / 255.f));
    } else {
        scale = load_f32_d(scales, gi, p.s_dt);
    }
    const size_t dst = m * p.K + block * 8;
    if (signs) {
        // One complete transform per CTA. All lanes saw the same mapped
        // token, so a skipped row exits before the first barrier.
        extern __shared__ float rotated[];
        const unsigned width = blockDim.x * 8;
        reinterpret_cast<float4*>(rotated)[2 * threadIdx.x] =
            make_float4(lo.x * scale, lo.y * scale, lo.z * scale, lo.w * scale);
        reinterpret_cast<float4*>(rotated)[2 * threadIdx.x + 1] =
            make_float4(hi.x * scale, hi.y * scale, hi.z * scale, hi.w * scale);
        fwht_butterflies(rotated, width);
        const unsigned base = blockIdx.x * width;
        const float norm = __fdiv_rn(1.f, __fsqrt_rn(float(width)));
        for (unsigned j = threadIdx.x; j < width; j += blockDim.x)
            store_f32_d(out, m * p.K + base + j, p.out_dt, rotated[j] * norm * float(signs[base + j]));
        return;
    }
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        if (block * 8 + j < p.K) store_f32_d(out, dst + j, p.out_dt, reinterpret_cast<float*>(&lo)[j] * scale);
        if (block * 8 + j + 4 < p.K) store_f32_d(out, dst + j + 4, p.out_dt, reinterpret_cast<float*>(&hi)[j] * scale);
    }
}

// Share an index and a scale between four adjacent outputs. Bound
// grid.y and stride the token dimension for very long input sequences.
template<int Width>
__global__ void kiri_cuda_embedding(
    const uint8_t* __restrict__ indices,
    const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    uint8_t* out,
    EmbedParams p, EmbeddingRows rows
) {
    const unsigned d = (blockIdx.x * blockDim.x + threadIdx.x) * Width;
    if (d >= p.D) return;
    for (unsigned m = blockIdx.y; m < p.M; m += gridDim.y) {
        const int64_t idx = rows.lookup(indices, m, p.idx_dt);
        if (idx < 0 || uint64_t(idx) >= uint64_t(p.V)) {
            if (rows.scatter) continue;
            #pragma unroll
            for (int j = 0; j < Width; ++j)
                store_f32_d(out, uint64_t(m) * p.D + d + j, p.out_dt, 0.0f);
            continue;
        }
        uint64_t urow = uint64_t(idx);
        if constexpr (Width == 4) {
            const size_t offset = (size_t(urow) * p.D + d) / 4;
            const unsigned gi = min(d / p.group_size, p.n_g - 1);
            const float sc = load_f32_d(scales, size_t(urow) * p.n_g + gi, p.s_dt);
            float4 v;
            if (p.w_dt == 4) {
                const auto q = load_nibbles4(weight, offset, p.packed_w4);
                v = make_float4(float(q & 15) - 8.f, float((q >> 16) & 15) - 8.f,
                                float((q >> 4) & 15) - 8.f, float((q >> 20) & 15) - 8.f);
            } else {
                const auto q = reinterpret_cast<const char4*>(weight)[offset];
                v = make_float4(q.x, q.y, q.z, q.w);
            }
            reinterpret_cast<float4*>(out)[(size_t(m) * p.D + d) / 4] =
                make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
        } else {
            float val = 0.0f;
            if (p.w_dt == 4u && p.has_scales != 0u) {
                uint64_t kp = (uint64_t(p.D) + 1ul) >> 1u;
                uint32_t col = p.packed_w4 ? w4_col_d(d) : d;
                uint8_t byte = __ldg(weight + urow * kp + (col >> 1u));
                int q = int(((col & 1u) == 0u) ? (byte & 0xFu) : ((byte >> 4u) & 0xFu)) - 8;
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
    }
}

// All warps reduce the same partials and broadcast lane zero. Separate
// slots keep the mean alive while a faster warp starts the variance.
template<int Slot, int Warps = 0>
__device__ __forceinline__ float norm_sum_d(float x) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float partial[32];
    float sum = warp_sum_d(x);
    if (!lane) partial[warp] = sum;
    __syncthreads();
    if constexpr (Warps > 0) return warp_total_d<Warps>(partial[lane % Warps]);
    return warp_total_d(lane < blockDim.x / 32 ? partial[lane] : 0.f);
}

// Keep the residual in registers across the reduction, avoiding a global
// store -> read dependency on sum_out. One vector per thread for common widths.
template<int D, bool Residual, bool Center = false>
__global__ void kiri_cuda_rms4(
    const float4* a, const float4* b, const float4* weight,
    float4* sum_out, float4* out, float eps, const float4* bias = nullptr
) {
    const unsigned tid = threadIdx.x;
    const size_t i = size_t(blockIdx.x) * blockDim.x + tid;
    const float4 w = __ldcg(weight + tid);
    float4 z{};
    if constexpr (Center) if (bias) z = __ldcg(bias + tid);
    wait_for_input();
    float4 s = a[i];
    if constexpr (Residual) {
        const float4 v = b[i];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        sum_out[i] = s;
    }
    const float count_inv = D ? 1.f / D : 1.f / (blockDim.x * 4);
    if constexpr (Center) {
        const float mean = norm_sum_d<0>((s.x + s.y) + (s.z + s.w)) * count_inv;
        s.x -= mean; s.y -= mean; s.z -= mean; s.w -= mean;
    }
    float sq = (s.x * s.x + s.y * s.y) + (s.z * s.z + s.w * s.w);
    if constexpr (D == 128) sq = warp_total_d(sq);
    else sq = norm_sum_d<1,D / 128>(sq);
    const float inv = rsqrtf(sq * count_inv + eps);
    float4 v = make_float4(s.x * inv * w.x, s.y * inv * w.y, s.z * inv * w.z, s.w * inv * w.w);
    if constexpr (Center) {
        v.x += z.x; v.y += z.y; v.z += z.z; v.w += z.w;
    }
    out[i] = v;
}

__global__ void kiri_cuda_rms_norm(
    const uint8_t* __restrict__ x,
    const uint8_t* __restrict__ w,
    uint8_t* y,
    NormParams p
) {
    uint32_t m = blockIdx.x;
    if (m >= p.M) return;
    uint32_t tid = threadIdx.x;
    uint64_t base = uint64_t(m) * p.D;
    float sq = 0.0f;
    for (uint32_t i = tid; i < p.D; i += blockDim.x) {
        float v = load_f32_d(x, base + i, p.x_dt);
        sq = fmaf(v, v, sq);
    }
    const float inv_rms = rsqrtf(norm_sum_d<1>(sq) / float(p.D) + p.eps);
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
    uint32_t tid = threadIdx.x;
    uint64_t base = uint64_t(m) * p.D;
    float sq = 0.0f;
    for (uint32_t i = tid; i < p.D; i += blockDim.x) {
        float s = load_f32_d(a, base + i, p.x_dt) + load_f32_d(b, base + i, p.x_dt);
        store_f32_d(sum_out, base + i, p.y_dt, s);
        sq = fmaf(s, s, sq);
    }
    const float inv_rms = rsqrtf(norm_sum_d<1>(sq) / float(p.D) + p.eps);
    for (uint32_t i = tid; i < p.D; i += blockDim.x) {
        // This thread just wrote the rounded sum. It is not read-only
        // memory for the duration of this kernel, so avoid the LDG path.
        const float sum = p.y_dt == 0u ? reinterpret_cast<float*>(sum_out)[base + i]
                        : p.y_dt == 1u ? __half2float(reinterpret_cast<__half*>(sum_out)[base + i])
                                       : bf16_to_f32_d(reinterpret_cast<uint16_t*>(sum_out)[base + i]);
        float v = sum * inv_rms;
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
    uint32_t tid = threadIdx.x;
    uint64_t base = uint64_t(m) * p.D;
    float s = 0.0f;
    for (uint32_t i = tid; i < p.D; i += blockDim.x) s += load_f32_d(x, base + i, p.x_dt);
    const float mean = norm_sum_d<0>(s) / float(p.D);
    float sq = 0.0f;
    for (uint32_t i = tid; i < p.D; i += blockDim.x) {
        float d = load_f32_d(x, base + i, p.x_dt) - mean;
        sq = fmaf(d, d, sq);
    }
    const float inv_std = rsqrtf(norm_sum_d<1>(sq) / float(p.D) + p.eps);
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

// Coalesced loads and stores for a batch of matrix transposes. The extra
// shared column separates consecutive rows in the same warp.
template<class T>
__global__ void kiri_cuda_transpose_matrix(const T* src, T* dst, unsigned rows, unsigned cols) {
    __shared__ T tile[32][33];
    const unsigned x = threadIdx.x, y = threadIdx.y;
    const size_t base = size_t(blockIdx.z) * rows * cols;
    const unsigned r = blockIdx.y * 32, c = blockIdx.x * 32;
    #pragma unroll
    for (unsigned j = y; j < 32; j += 8)
        if (r+j < rows && c+x < cols) tile[j][x] = src[base + size_t(r+j) * cols + c+x];
    __syncthreads();
    #pragma unroll
    for (unsigned j = y; j < 32; j += 8)
        if (c+j < cols && r+x < rows) dst[base + size_t(c+j) * rows + r+x] = tile[x][j];
}

// For an untouched contiguous suffix, one warp moves a complete vector
// and the axis permutation is evaluated only once per vector.
__global__ void kiri_cuda_transpose_vectors(const uint4* src, uint4* dst, unsigned rows,
                                             unsigned cols, unsigned tail, unsigned count) {
    const unsigned i = blockIdx.x * 4 + threadIdx.x / 32;
    if (i >= count) return;
    const unsigned plane = rows * cols;
    const unsigned j = i / plane * plane + i % cols * rows + (i % plane) / cols;
    for (unsigned c = threadIdx.x % 32; c < tail; c += 32)
        dst[size_t(j) * tail + c] = src[size_t(i) * tail + c];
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

// Reduce contiguous long axes in one warp. A thread per slice keeps
// strided accesses coalesced across lanes. Match the CPU's FP64 accumulator.
template<int Width>
__global__ void kiri_cuda_reduce_axis(const uint8_t* x, uint8_t* y, size_t n, size_t count,
                                      size_t inner, double scale, unsigned x_dt, unsigned y_dt) {
    const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / Width;
    if (i >= n) return;
    const unsigned lane = threadIdx.x % Width;
    const size_t base = i / inner * count * inner + i % inner;
    double sum = 0.;
    for (size_t d = lane; d < count; d += Width)
        sum += load_f32_d(x, base + d * inner, x_dt);
    #pragma unroll
    for (int step = Width / 2; step; step >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, step);
    if (lane == 0) store_f32_d(y, i, y_dt, float(sum * scale));
}

// The shifted view drops the first T entries of a left-padded [T,P]
// matrix. Map directly to the original allocation, including the zero column.
__global__ void kiri_cuda_rel_shift(const uint8_t* x, uint8_t* y, size_t n, size_t t,
                                    size_t p, size_t out_len, unsigned x_dt, unsigned y_dt) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t row = i / out_len;
    const size_t offset = t + row % t * p + i % out_len;
    const size_t col = offset % (p + 1);
    const size_t base = (row / t * t + offset / (p + 1)) * p;
    store_f32_d(y, i, y_dt, col ? load_f32_d(x, base + col - 1, x_dt) : 0.f);
}

__global__ void kiri_cuda_slice(const uint8_t* src, uint8_t* dst, SliceParams p) {
    uint64_t total = p.outer * p.out_axis * p.inner;
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint64_t i = idx % p.inner;
    uint64_t t = idx / p.inner;
    uint64_t a = t % p.out_axis;
    uint64_t o = t / p.out_axis;
    uint64_t sidx = (o * p.in_axis + (p.start + a)) * p.inner + i;
    wait_for_input();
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

// Reduce a contiguous axis in registers. No inter-warp exchange and no
// second load of the input for the normalization step.
template<unsigned Items>
__global__ void kiri_cuda_softmax_rows(const uint8_t* x, uint8_t* y, SoftmaxParams p) {
    const size_t row = size_t(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= p.outer) return;
    const unsigned lane = threadIdx.x;
    const size_t base = row * p.axis_dim + lane;
    float values[Items], mx = -INFINITY;
    #pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
        values[j] = lane + 32 * j < p.axis_dim ? load_f32_d(x, base + 32 * j, p.x_dt) : -INFINITY;
        mx = fmaxf(mx, values[j]);
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    float norm = 0.f;
    #pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
        const float centered = values[j] - mx;
        const float prob = expf(centered);
        norm += prob;
        values[j] = p.is_log ? centered : prob;
    }
    norm = __shfl_sync(0xffffffffu, warp_sum_d(norm), 0);
    const float factor = p.is_log ? logf(norm) : 1.f / norm;
    #pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
        if (lane + 32 * j < p.axis_dim)
            store_f32_d(y, base + 32 * j, p.y_dt, p.is_log ? values[j] - factor : values[j] * factor);
    }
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
    const uint32_t v = blockIdx.y + blockIdx.z * gridDim.y;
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
    // Accurate argument reduction matters at large rotary positions.
    sincosf(ang, &s, &c);
    s *= p.attention_factor;
    c *= p.attention_factor;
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
    for (uint32_t d = p.rotary_dim + i; d < p.D; d += p.half_dim) {
        store_f32_d(y, base + d, p.y_dt, load_f32_d(x, base + d, p.x_dt));
    }
}

__global__ void kiri_cuda_append_kv(
    const uint4* k, const uint4* v, uint4* cache_k, uint4* cache_v,
    const CudaStepState* state, size_t capacity
) {
    const size_t src = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t dst = (blockIdx.x * capacity + state->kv_pos) * blockDim.x + threadIdx.x;
    cache_k[dst] = k[src];
    cache_v[dst] = v[src];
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
    if (p.elem_sz == 8u) reinterpret_cast<uint64_t*>(cache)[didx] = reinterpret_cast<const uint64_t*>(src)[sidx];
    else if (p.elem_sz == 4u) reinterpret_cast<uint32_t*>(cache)[didx] = reinterpret_cast<const uint32_t*>(src)[sidx];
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
    if (p.elem_sz == 8u) reinterpret_cast<uint64_t*>(dst)[idx] = reinterpret_cast<const uint64_t*>(cache)[sidx];
    else if (p.elem_sz == 4u) reinterpret_cast<uint32_t*>(dst)[idx] = reinterpret_cast<const uint32_t*>(cache)[sidx];
    else if (p.elem_sz == 2u) reinterpret_cast<uint16_t*>(dst)[idx] = reinterpret_cast<const uint16_t*>(cache)[sidx];
    else dst[idx] = cache[sidx];
}

// ============================================================================
// 8. Flash-Decoding Online-Softmax GQA SDPA (1-warp & 4-warp Split-KV)
// ============================================================================

template<int D, bool Norm>
struct HeadTransform {
    float gamma[D / 32], sine[D / 64], cosine[D / 64];

    __device__ __forceinline__ void prepare(const float* w, const float* freq, float p, unsigned lane, float gain) {
        if constexpr (Norm) {
            #pragma unroll
            for (unsigned j = 0; j < D / 32; ++j) gamma[j] = w[lane + j * 32];
        }
        #pragma unroll
        for (unsigned j = 0; j < D / 64; ++j) {
            sincosf(p * freq[lane + j * 32], &sine[j], &cosine[j]);
            sine[j] *= gain;
            cosine[j] *= gain;
        }
    }

    __device__ __forceinline__ void apply(const float* x, float eps, unsigned lane, float* y) const {
        float a[D / 32];
        float sq = 0.f;
        #pragma unroll
        for (unsigned j = 0; j < D / 32; ++j) {
            a[j] = x[lane + j * 32];
            if constexpr (Norm) sq = fmaf(a[j], a[j], sq);
        }
        if constexpr (Norm) {
            const float sum = warp_total_d(sq);
            const float inv = rsqrtf(sum * (1.f / D) + eps);
            #pragma unroll
            for (unsigned j = 0; j < D / 32; ++j) a[j] *= inv * gamma[j];
        }
        #pragma unroll
        for (unsigned j = 0; j < D / 64; ++j) {
            const unsigned i = lane + j * 32;
            const float u = a[j], z = a[j + D / 64];
            y[i] = u * cosine[j] - z * sine[j];
            y[i + D / 2] = z * cosine[j] + u * sine[j];
        }
    }
};

// Single-token Q/K/V preparation. The [B,T,H,D] <-> [B,H,T,D]
// transposes are identities at T=1. Each warp owns a complete head.
template<int D, bool Norm>
__global__ void kiri_cuda_decode_qkv(
    const float* q, const float* k, const float* v, const float* qw, const float* kw,
    const float* q_freq, const float* k_freq, const int64_t* pos,
    float* query, float* cache_k, float* cache_v, const CudaStepState* state,
    unsigned heads, unsigned kv_heads, unsigned stride, int64_t offset, float2 gain, float eps_q, float eps_k
) {
    const unsigned lane = threadIdx.x;
    const bool is_q = blockIdx.x < heads;
    const unsigned h = is_q ? blockIdx.x : blockIdx.x - heads;
    if (h >= kv_heads && !is_q) {
        wait_for_input();
        const unsigned vh = h - kv_heads;
        const size_t dst = (size_t(vh) * stride + state->kv_pos) * D;
        #pragma unroll
        for (unsigned j = lane; j < D; j += 32) cache_v[dst + j] = v[vh * D + j];
        return;
    }
    const float* x = (is_q ? q : k) + h * D;
    const float* freq = is_q ? q_freq : k_freq;
    const float* w = is_q ? qw : kw;
    const float p = float(offset + (pos ? *pos : 0));
    float* y = is_q ? query + h * D : cache_k + (size_t(h) * stride + state->kv_pos) * D;
    HeadTransform<D,Norm> transform;
    transform.prepare(w, freq, p, lane, is_q ? gain.x : gain.y);
    wait_for_input();
    transform.apply(x, is_q ? eps_q : eps_k, lane, y);
}

// For short contexts a single CTA can prepare all three heads, append
// K/V, and finish attention. Each GQA group writes the newest pair once.
// Other CTAs use their own shared copy, so they never read an in-flight
// update, including at ring-buffer wraparound.
constexpr unsigned kShortKv = 128;

template<class Vec, bool Norm, unsigned Tile, bool Split>
__global__ void kiri_cuda_tiled_decode(
    const float* q, const float* k, const float* v, const float* qw, const float* kw,
    const float* q_freq, const float* k_freq, const int64_t* pos,
    float* output, float* cache_k, float* cache_v, const CudaStepState* state,
    unsigned group, unsigned stride, int64_t offset, float2 gain, float eps_q, float eps_k, float scale
) {
    constexpr unsigned D = 32 * sizeof(Vec) / sizeof(float);
    constexpr unsigned W = Tile == kShortKv ? 16 : 8, T = Tile / W;
    static_assert(Tile == 32 || Tile == 64 || Tile == kShortKv);
    __shared__ Vec current[3][32];
    __shared__ Vec weighted[W][32];
    __shared__ float maxima[W], sums[W];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned h = blockIdx.x, kh = h / group;
    const unsigned len = unsigned(state->kv_len);
    const unsigned base = Split ? blockIdx.y * kShortKv : 0;
    if constexpr (Split) if (base >= len) return;
    const unsigned first = unsigned(state->kv_start);
    const size_t dst = (size_t(kh) * stride + state->kv_pos) * 32 + lane;

    // Keep slot zero for the new token. Issue independent reads of older
    // records while the leading warps prepare Q/K/V. Excluding the newest
    // ring position also avoids racing the writer of a shared GQA head.
    Vec keys[T]{}, vals[T]{};
    #pragma unroll
    for (unsigned j = 0; j < T; ++j) {
        const unsigned t = base + j * W + warp;
        unsigned r = first + t - 1;
        if (r >= stride) r -= stride;
        if (t != 0 && t < len) {
            const size_t src = (size_t(kh) * stride + r) * 32 + lane;
            keys[j] = reinterpret_cast<const Vec*>(cache_k)[src];
            vals[j] = reinterpret_cast<const Vec*>(cache_v)[src];
        }
    }
    // The position is an external input on programmatic edges. Prepare
    // the rotation while waiting for the current projection to finish.
    const bool query = warp == 0, prepare = query || (!base && warp == 1);
    HeadTransform<D,Norm> transform;
    if (prepare) transform.prepare(query ? qw : kw, query ? q_freq : k_freq,
                                   float(offset + (pos ? *pos : 0)), lane, query ? gain.x : gain.y);
    wait_for_input();
    if (prepare) {
        transform.apply(query ? q + h * D : k + kh * D, query ? eps_q : eps_k,
                        lane, reinterpret_cast<float*>(current[warp]));
    } else if (!base && warp == 2) {
        current[2][lane] = reinterpret_cast<const Vec*>(v)[kh * 32 + lane];
    }
    __syncthreads();
    if (!base && h % group == 0) {
        if (warp == 1) reinterpret_cast<Vec*>(cache_k)[dst] = current[1][lane];
        if (warp == 2) reinterpret_cast<Vec*>(cache_v)[dst] = current[2][lane];
    }
    const Vec a = current[0][lane];
    if (!base && warp == 0) {
        keys[0] = current[1][lane];
        vals[0] = current[2][lane];
    }
    float score[T];
    float top = -INFINITY;
    #pragma unroll
    for (unsigned j = 0; j < T; ++j) {
        const unsigned t = base + j * W + warp;
        const Vec b = keys[j];
        float d = a.x * b.x + a.y * b.y;
        if constexpr (D == 128) d += a.z * b.z + a.w * b.w;
        const float dot = warp_total_d(d);
        score[j] = t < len ? dot * scale : -INFINITY;
        top = fmaxf(top, score[j]);
    }
    Vec acc{};
    float den = 0.f;
    if (base + warp < len) {
        #pragma unroll
        for (unsigned j = 0; j < T; ++j) {
            const float b = __expf(score[j] - top);
            den += b;
            acc.x = fmaf(b, vals[j].x, acc.x);
            acc.y = fmaf(b, vals[j].y, acc.y);
            if constexpr (D == 128) {
                acc.z = fmaf(b, vals[j].z, acc.z);
                acc.w = fmaf(b, vals[j].w, acc.w);
            }
        }
    }
    if (lane == 0) { maxima[warp] = top; sums[warp] = den; }
    weighted[warp][lane] = acc;
    __syncthreads();
    if (threadIdx.x < D) {
        const float m = maxima[lane % W];
        top = m;
        #pragma unroll
        for (int i = W / 2; i; i >>= 1)
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, i, W));
        const float factor = __expf(m - top);
        den = warp_total_d<W>(sums[lane % W] * factor);
        float value = 0.f;
        #pragma unroll
        for (unsigned i = 0; i < W; ++i) {
            value = fmaf(__shfl_sync(0xffffffffu, factor, i),
                         reinterpret_cast<float*>(weighted[i])[threadIdx.x], value);
        }
        if constexpr (Split) {
            const unsigned idx = h * gridDim.y + blockIdx.y;
            output[idx * D + threadIdx.x] = value;
            if (threadIdx.x == 0) {
                auto* ml = reinterpret_cast<float2*>(output + gridDim.x * gridDim.y * D);
                ml[idx] = make_float2(top, den);
            }
        } else {
            output[h * D + threadIdx.x] = value / den;
        }
    }
}

// Single-query flash decoding. Each block reads a tile of 32 cache positions
// in parallel. Only a bounded number of unnormalised (O, max, sum) tuples
// survives the first kernel; neither logits nor probabilities spill to DRAM.
constexpr uint32_t kKvTile = 32;
constexpr uint32_t kMaxKvSplits = 32;

// Fold the four warp-local online softmax states. Partial rows are padded
// to a warp so the (max, sum) pairs stay aligned even for an odd value width.
template<int Span>
__device__ __forceinline__ void finish_kv_d(
    const float* sm_m, const float* sm_l, const float sm_o[][Span],
    uint8_t* dst, unsigned width, unsigned dt
) {
    const unsigned bh = blockIdx.x, split = blockIdx.y;
    const float top = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
    float sum = 0.f, w[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        w[i] = sm_l[i] > 0.f ? __expf(sm_m[i] - top) : 0.f;
        sum += w[i] * sm_l[i];
    }
    const unsigned idx = bh * gridDim.y + split;
    const unsigned stride = (width + 31u) & ~31u;
    float* partial = reinterpret_cast<float*>(dst);
    #pragma unroll
    for (unsigned j = 0; j < Span; j += 128) {
        const unsigned c = threadIdx.x + j;
        if (c >= width) continue;
        float value = 0.f;
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) value += w[i] * sm_o[i][c];
        if (gridDim.y == 1) store_f32_d(dst, size_t(bh) * width + c, dt, sum > 0.f ? value / sum : 0.f);
        else partial[idx * stride + c] = value;
    }
    if (gridDim.y != 1 && threadIdx.x == 0) {
        auto* ml = reinterpret_cast<float2*>(partial + gridDim.x * gridDim.y * stride);
        ml[idx] = make_float2(top, sum);
    }
}

template<int DT, int D>
__global__ void kiri_cuda_decode_kv(
    const uint8_t* Q, const uint8_t* K, const uint8_t* V,
    uint8_t* dst, const CudaStepState* __restrict__ state, SdpaParams p
) {
    const unsigned bh = blockIdx.x;
    const unsigned split = blockIdx.y;
    unsigned len = p.use_dev_state ? unsigned(state->kv_len) : p.T_kv;
    const unsigned head = bh / p.T_q;
    if (p.causal) {
        const unsigned remaining = p.T_q - 1 - bh % p.T_q;
        len = len > remaining ? len - remaining : 0;
    }
    if (gridDim.y != 1 && split * kKvTile >= len) return;
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned kh = head / (p.H / p.H_kv);
    const unsigned first = p.use_dev_state ? unsigned(state->kv_start) : p.k_start;
    wait_for_input();
    const float4 q = load_vec_d<DT,D / 32>(Q, uint64_t(bh) * 32 + lane);
    float4 acc = {};
    float m = -INFINITY, l = 0.f;
    constexpr unsigned W = 4, T = kKvTile / W;
    for (unsigned base = split * kKvTile; base < len; base += gridDim.y * kKvTile) {
        float score[T];
        float4 v[T];
        #pragma unroll
        for (unsigned j = 0; j < T; ++j) {
            const unsigned t = base + j * W + warp;
            unsigned pos = first + t;
            if (pos >= p.k_stride) pos -= p.k_stride;
            const uint64_t row = uint64_t(kh) * p.k_stride + pos;
            float4 k = {};
            v[j] = {};
            if (t < len) {
                k = load_vec_d<DT,D / 32>(K, uint64_t(row) * 32 + lane);
                v[j] = load_vec_d<DT,D / 32>(V, uint64_t(row) * 32 + lane);
            }
            float dot = q.x * k.x + q.y * k.y;
            if constexpr (D == 128) dot += q.z * k.z + q.w * k.w;
            dot = __shfl_sync(0xffffffffu, warp_sum_d(dot), 0);
            score[j] = t < len ? dot * p.scale : -INFINITY;
        }
        float new_m = m;
        #pragma unroll
        for (unsigned j = 0; j < T; ++j) new_m = fmaxf(new_m, score[j]);
        if (new_m == -INFINITY) continue;
        const float alpha = __expf(m - new_m);
        m = new_m;
        l *= alpha;
        acc.x *= alpha; acc.y *= alpha; acc.z *= alpha; acc.w *= alpha;
        #pragma unroll
        for (unsigned j = 0; j < T; ++j) {
            const float w = __expf(score[j] - m);
            l += w;
            acc.x = fmaf(w, v[j].x, acc.x);
            acc.y = fmaf(w, v[j].y, acc.y);
            if constexpr (D == 128) {
                acc.z = fmaf(w, v[j].z, acc.z);
                acc.w = fmaf(w, v[j].w, acc.w);
            }
        }
    }

    __shared__ float sm_m[W], sm_l[W], sm_o[W][D];
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
    if constexpr (D == 128) reinterpret_cast<float4*>(sm_o[warp])[lane] = acc;
    else reinterpret_cast<float2*>(sm_o[warp])[lane] = make_float2(acc.x, acc.y);
    __syncthreads();

    finish_kv_d<D>(sm_m, sm_l, sm_o, dst, D, p.o_dt);
}

template<int D, unsigned Tile = kKvTile, bool Padded = false>
__global__ void kiri_cuda_merge_kv(
    const float* partial, uint8_t* out,
    const CudaStepState* __restrict__ state, unsigned splits, SdpaParams p
) {
    const unsigned bh = blockIdx.x, lane = threadIdx.x % 32;
    const unsigned len = p.use_dev_state ? unsigned(state->kv_len) : p.T_kv;
    const unsigned count = min(splits, (len + Tile - 1) / Tile);
    const unsigned stride = Padded ? (p.D_v + 31u) & ~31u : D;
    const float2* ml = reinterpret_cast<const float2*>(partial + gridDim.x * splits * stride);
    float2 stats = make_float2(-INFINITY, 0.f);
    wait_for_input();
    if (lane < count) stats = ml[bh * splits + lane];
    float top = stats.x;
    #pragma unroll
    for (int off = 16; off; off >>= 1)
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, off));
    float w = stats.y > 0.f ? __expf(stats.x - top) : 0.f;
    float sum = __shfl_sync(0xffffffffu, warp_sum_d(w * stats.y), 0);
    float val = 0.f;
    const float* src = partial + bh * splits * stride + threadIdx.x;
    #pragma unroll 4
    for (unsigned i = 0; i < count; ++i) {
        const float factor = __shfl_sync(0xffffffffu, w, i);
        if (!Padded || threadIdx.x < p.D_v) val += factor * src[i * stride];
    }
    if (!Padded || threadIdx.x < p.D_v)
        store_f32_d(out, size_t(bh) * (Padded ? p.D_v : D) + threadIdx.x,
                    p.o_dt, sum > 0.f ? val / sum : 0.f);
}

// Mixed dtypes, arbitrary widths, additive or boolean masks and independently
// wrapped K/V use the same split layout as the vectorized attention path.
template<int Span>
__global__ void kiri_cuda_sdpa_tiled(
    const uint8_t* Q, const uint8_t* K, const uint8_t* V,
    const uint8_t* mask, uint8_t* dst, const CudaStepState* state, SdpaParams p
) {
    constexpr unsigned W = 4, C = Span / 32;
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned row = blockIdx.x, head = row / p.T_q, tq = row % p.T_q;
    const unsigned kh = head / (p.H / p.H_kv);
    const unsigned k0 = p.use_dev_state ? unsigned(state->kv_start) : p.k_start;
    const unsigned v0 = p.use_dev_state ? unsigned(state->kv_start) : p.v_start;
    unsigned len = p.use_dev_state ? unsigned(state->kv_len) : p.T_kv;
    if (p.causal) {
        const unsigned rem = p.T_q - 1 - tq;
        len = p.upper_left ? min(len, tq + 1) : (len > rem ? len - rem : 0);
    }
    const unsigned first = blockIdx.y * kKvTile;
    if (gridDim.y != 1 && first >= len) return;
    const uint64_t mask_base = uint64_t(head / p.H) * p.m_stride[0] +
        uint64_t(head % p.H) * p.m_stride[1] + uint64_t(tq) * p.m_stride[2];
    float q[C] = {}, acc[C] = {};
    #pragma unroll
    for (unsigned j = 0; j < C; ++j) {
        const unsigned c = j * 32 + lane;
        if (c < p.D) q[j] = load_f32_d(Q, uint64_t(row) * p.D + c, p.q_dt);
    }
    float m = -INFINITY, l = 0.f;
    for (unsigned base = first; base < len; base += gridDim.y * kKvTile) {
        const unsigned end = min(base + kKvTile, len);
        #pragma unroll 2
        for (unsigned t = base + warp; t < end; t += W) {
            float bias = 0.f;
            if (p.has_mask) {
                const float b = load_f32_d(mask, mask_base + uint64_t(t) * p.m_stride[3], p.m_dt);
                if (p.m_dt <= 2u) bias = b;
                else if (b == 0.f) continue;
                if (bias == -INFINITY) continue;
            }
            unsigned pk = k0 + t, pv = v0 + t;
            if (pk >= p.k_stride) pk -= p.k_stride;
            if (pv >= p.v_stride) pv -= p.v_stride;
            const uint64_t k = (uint64_t(kh) * p.k_stride + pk) * p.D;
            const uint64_t v = (uint64_t(kh) * p.v_stride + pv) * p.D_v;
            float dot = 0.f, value[C] = {};
            #pragma unroll
            for (unsigned j = 0; j < C; ++j) {
                const unsigned c = j * 32 + lane;
                if (c < p.D) dot = fmaf(q[j], load_f32_d(K, k + c, p.k_dt), dot);
                if (c < p.D_v) value[j] = load_f32_d(V, v + c, p.v_dt);
            }
            const float score = warp_total_d(dot) * p.scale + bias;
            const float next = fmaxf(m, score);
            if (next == -INFINITY) continue;
            const float alpha = __expf(m - next), w = __expf(score - next);
            m = next;
            l = l * alpha + w;
            #pragma unroll
            for (unsigned j = 0; j < C; ++j) acc[j] = fmaf(w, value[j], acc[j] * alpha);
        }
    }
    __shared__ float sm_m[W], sm_l[W], sm_o[W][Span];
    if (!lane) { sm_m[warp] = m; sm_l[warp] = l; }
    #pragma unroll
    for (unsigned j = 0; j < C; ++j) sm_o[warp][lane + j * 32] = acc[j];
    __syncthreads();
    finish_kv_d<Span>(sm_m, sm_l, sm_o, dst, p.D_v, p.o_dt);
}

// ============================================================================
// 9. Convolution & Batched Matmul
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

// NCHW 1x1 is a matrix product [out,in] by [in,spatial]. Each CTA
// reuses both tiles and retains eight output channels per lane.
__global__ void kiri_cuda_pointwise_f32(
    const float* x, const float* w, const float* bias, float* y,
    size_t spatial, unsigned in, unsigned out
) {
    __shared__ float a[16][32], b[32][16];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned channel = blockIdx.y * 32, group = blockIdx.z;
    const size_t pos = size_t(blockIdx.x) * 32 + lane;
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned co = channel + j * 4 + warp;
        acc[j] = bias && co < out ? bias[co] : 0.f;
    }
    for (unsigned base = 0; base < in; base += 16) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned i = warp + 4 * j;
            const unsigned row = 2 * i + lane / 16, col = lane % 16;
            a[i][lane] = pos < spatial && base + i < in ?
                x[(size_t(group) * in + base + i) * spatial + pos] : 0.f;
            b[row][col] = channel + row < out && base + col < in ?
                w[size_t(channel + row) * in + base + col] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float v = a[i][lane];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[j] = fmaf(b[4 * j + warp][i], v, acc[j]);
        }
        __syncthreads();
    }
    if (pos >= spatial) return;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned co = channel + j * 4 + warp;
        if (co < out) y[(size_t(group) * out + co) * spatial + pos] = acc[j];
    }
}

template<bool Plane3x3>
__global__ void kiri_cuda_conv2d(const uint8_t* x, const uint8_t* w, const uint8_t* bias,
                                 uint8_t* y, size_t total, Conv2dParams p) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int ow = int(i % p.W_out);
    const size_t row = i / p.W_out;
    const int oh = int(row % p.H_out);
    const size_t plane = row / p.H_out;
    const int co = int(plane % p.C_out), batch = int(plane / p.C_out);
    const int channels = Plane3x3 ? 1 : p.C_in / p.groups;
    const int start = (co / (p.C_out / p.groups)) * channels;
    const int kh = Plane3x3 ? 3 : p.K_h, kw = Plane3x3 ? 3 : p.K_w;
    const size_t stride = size_t(p.H_in) * p.W_in;
    const int h0 = oh * p.stride_h - p.pad_h, w0 = ow * p.stride_w - p.pad_w;
    float acc = bias ? load_f32_d(bias, co, p.b_dt) : 0.f;
    for (int ci = 0; ci < channels; ++ci) {
        const size_t src = (size_t(batch) * p.C_in + start + ci) * stride;
        const size_t kernel = (size_t(co) * channels + ci) * kh * kw;
        for (int r = 0; r < kh; ++r) {
            const int h = Plane3x3 ? h0 + r : conv_pad_idx_d(h0 + r * p.dil_h, p.H_in, p.pad_mode);
            if (unsigned(h) >= unsigned(p.H_in)) continue;
            for (int c = 0; c < kw; ++c) {
                const int col = Plane3x3 ? w0 + c : conv_pad_idx_d(w0 + c * p.dil_w, p.W_in, p.pad_mode);
                if (unsigned(col) >= unsigned(p.W_in)) continue;
                acc = fmaf(load_f32_d(x, src + size_t(h) * p.W_in + col, p.x_dt),
                           load_f32_d(w, kernel + size_t(r) * kw + c, p.w_dt), acc);
            }
        }
    }
    store_f32_d(y, i, p.y_dt, acc);
}

__device__ __forceinline__ void matmul_offsets(const MatmulParams& p, unsigned batch,
                                                size_t& oa, size_t& ob) {
    oa = ob = 0;
    for (unsigned d = 0; d < p.batch_ndim; ++d) {
        const auto stride = unsigned(p.batch_out_strides[d]);
        const unsigned c = batch / stride;
        batch %= stride;
        oa += c * p.batch_strides_a[d];
        ob += c * p.batch_strides_b[d];
    }
}

// A warp produces eight adjacent columns of a narrow batched product.
// Split K between four 8-lane groups. Each B transaction then consumes
// an entire 32-byte sector without staging a tile in shared memory.
__global__ void kiri_cuda_matmul_warp(const float* A, const float* B, float* O, MatmulParams p) {
    const unsigned lane = threadIdx.x, batch = blockIdx.z;
    const unsigned m = blockIdx.y * blockDim.y + threadIdx.y;
    const unsigned n = blockIdx.x * 8 + lane % 8;
    if (m >= p.M) return;
    size_t oa, ob;
    matmul_offsets(p, batch, oa, ob);
    const float* a = A + oa + size_t(m) * p.K;
    const float* b = B + ob;
    float v = 0.f;
    if (n < p.N) {
        #pragma unroll 4
        for (unsigned k = lane / 8; k < p.K; k += 4)
            v = fmaf(a[k], b[size_t(k) * p.N + n], v);
    }
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    if (lane < 8 && n < p.N) O[(size_t(batch) * p.M + m) * p.N + n] = v * p.scale;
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
    size_t oa, ob;
    matmul_offsets(p, bc, oa, ob);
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

// Advance a single-token update independently of the RoPE position. The
// prompt starts at position zero, but the session can already own a live KV.
__device__ __forceinline__ void advance_kv_d(CudaStepState* state, int64_t max_len) {
    int64_t pos = state->kv_start + state->kv_len;
    if (pos >= max_len) pos -= max_len;
    state->kv_pos = pos;
    if (state->kv_len < max_len) ++state->kv_len;
    else state->kv_start = pos + 1 == max_len ? 0 : pos + 1;
}

__device__ __forceinline__ void set_token_d(
    uint8_t* tok_slot, uint32_t tok_dt, uint8_t* pos_slot, uint32_t pos_dt,
    int64_t tok, int64_t pos, CudaStepState* state, int64_t max_len
) {
    if (tok_dt == 6u) *reinterpret_cast<int64_t*>(tok_slot) = tok;
    else *reinterpret_cast<int32_t*>(tok_slot) = static_cast<int32_t>(tok);
    if (pos_slot) {
        if (pos_dt == 6u) *reinterpret_cast<int64_t*>(pos_slot) = pos;
        else *reinterpret_cast<int32_t*>(pos_slot) = static_cast<int32_t>(pos);
    }
    state->cur_pos = pos;
    advance_kv_d(state, max_len);
}

__global__ void kiri_cuda_set_step_token(
    uint8_t* tok_slot, uint32_t tok_dt, uint8_t* pos_slot, uint32_t pos_dt,
    CudaStepState* state, int64_t tok, int64_t prompt_idx, int64_t max_len
) {
    set_token_d(tok_slot, tok_dt, pos_slot, pos_dt, tok, prompt_idx, state, max_len);
}

struct BestToken {
    float score;
    uint32_t index;
};

__device__ __forceinline__ BestToken better_d(BestToken a, BestToken b) {
    return b.score > a.score || (b.score == a.score && b.index < a.index) ? b : a;
}

// Local candidates exclude NaNs. Preserve the first index on ties,
// including opposite signs of zero, with two warp reductions.
__device__ __forceinline__ BestToken warp_best_d(BestToken best) {
#if __CUDA_ARCH__ >= 800
    const int bits = best.score == 0.f ? 0 : __float_as_int(best.score);
    const int ordered = bits < 0 ? bits ^ 0x7fffffff : bits;
    const int high = __reduce_max_sync(0xffffffffu, ordered);
    const unsigned i = __reduce_min_sync(0xffffffffu, ordered == high ? best.index : 0xffffffffu);
    return {__int_as_float(high < 0 ? high ^ 0x7fffffff : high), i};
#else
    #pragma unroll
    for (int i = 16; i; i >>= 1) {
        const float v = __shfl_down_sync(0xffffffffu, best.score, i);
        const unsigned j = __shfl_down_sync(0xffffffffu, best.index, i);
        best = better_d(best, {v, j});
    }
    return best;
#endif
}

__device__ __forceinline__ BestToken reduce_token_d(BestToken best) {
    __shared__ BestToken sm[8];
    const unsigned lane = threadIdx.x % 32;
    best = warp_best_d(best);
    if (!lane) sm[threadIdx.x / 32] = best;
    __syncthreads();
    if (threadIdx.x < 32) best = warp_best_d(sm[lane % 8]);
    return best;
}

__global__ void kiri_cuda_argmax_tiles(
    const uint8_t* __restrict__ logits, uint32_t dt, uint32_t vocab, BestToken* partials,
    const CudaStepState* state
) {
    if (state->stop_hit || state->cur_pos < state->first_sample) return;
    BestToken best = {-INFINITY, 0};
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += gridDim.x * blockDim.x)
        best = better_d(best, {load_f32_d(logits, i, dt), i});
    best = reduce_token_d(best);
    if (!threadIdx.x) partials[blockIdx.x] = best;
}

__global__ void kiri_cuda_argmax_and_advance(
    const uint8_t* __restrict__ logits, uint32_t logits_dt, uint32_t vocab,
    const BestToken* __restrict__ partials, uint32_t num_tiles,
    uint8_t* tok_slot, uint32_t tok_dt, uint8_t* pos_slot, uint32_t pos_dt,
    CudaStepState* state, int64_t* out_tokens, int64_t max_len, const int64_t* __restrict__ stop_ids
) {
    const int64_t sample = state->cur_pos - state->first_sample;
    if (sample < 0 || state->stop_hit) return;
    const float first = load_f32_d(logits, 0, logits_dt);
    BestToken best = {-INFINITY, 0};
    if (num_tiles) {
        for (uint32_t i = threadIdx.x; i < num_tiles; i += blockDim.x)
            best = better_d(best, partials[i]);
    } else {
        for (uint32_t i = threadIdx.x; i < vocab; i += blockDim.x)
            best = better_d(best, {load_f32_d(logits, i, logits_dt), i});
    }
    best = reduce_token_d(best);
    if (threadIdx.x == 0) {
        const int64_t tok = isnan(first) ? 0 : best.index;
        const int step_idx = int(sample % kTokenChunk);
        out_tokens[step_idx] = tok;
        for (int32_t i = 0; i < state->num_stop_ids; ++i) {
            if (stop_ids[i] == tok) {
                state->stop_hit = step_idx + 1;
                return;
            }
        }
        if (sample + 1 < state->max_samples) {
            set_token_d(tok_slot, tok_dt, pos_slot, pos_dt, tok,
                        state->cur_pos + 1, state, max_len);
        }
    }
}

} // namespace kiri::cuda::kernels
