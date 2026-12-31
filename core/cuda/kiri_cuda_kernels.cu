// KIRI Phase-2 Turbo Pure CUDA C++17 Zero-Materialization Fused Linear Kernels
// Targets NVIDIA SM 7.5 (Tesla T4) and newer (SM 8.x / 9.x).
// Zero PyTorch C++ extension ABI dependency (pure <cuda_runtime.h> + ctypes).
//
// Key Phase-2 Optimizations:
//   1. Dedicated M==1 ultra-fast GEMV kernels (ROWS_PER_WARP=4 reusing x in regs):
//      - W4: uint4 (16B = 32 nibbles/lane), all 32 lanes active, xsum-folded sym/asym
//      - W8: uint4 (16B = 16 int8s/lane), all 32 lanes active, xsum-folded sym/asym
//      - E8: ALL k in {3,4,5,6} ZERO-LUT register-ALU (0 VRAM, 0 L1/L2 thrashing!)
//            k=3 & k=4 are 100% pure int32 (0 floats, 0 rintf, 0 LUT, bit-exact to FP64!)
//            k=5 & k=6 use exact int32 + FP32 residual (0 FP64 ops, bit-exact to FP64!)
//   2. M=2..4 & M=5..8 register-blocked warp kernels (M_CAP=4 and M_CAP=8):
//      - Zero register spilling (eliminates Phase-1 M_CAP=16 spill slowdown!)
//      - All 32 lanes active across K chunks/blocks (no half-idle warps at g=128!)
//   3. M>8 tiled GEMM with TM=4/TN=4 (M>=32: BM=64,BN=32,BK=32) and TM=2/TN=4
//      (9<=M<32: BM=32,BN=32,BK=32), 16B-aligned transposed smem + LDS.128 float4
//      loads (8.0 FMAs/LDS, 128 threads = 1 E8 block/thread, zero redundant decode!).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "../kiri_common.hpp"

namespace {

// ============================================================================
// 1. Dtype tags (ABI contract in core/kiri_common.hpp)
// ============================================================================

static inline int pow2_shift(int v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int s = 0;
    while ((v >> s) > 1) ++s;
    return s;
}

__device__ __forceinline__ int fast_div(int a, int b, int shift) {
    return (shift >= 0) ? (a >> shift) : (a / b);
}

// ============================================================================
// 2. Portable SM-7.5-safe scalar/vector conversions (NO <cuda_bf16.h> required!)
// ============================================================================
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    uint32_t x = __float_as_uint(v);
    if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    }
    uint32_t bias = 0x00007FFFu + ((x >> 16) & 1u);
    return static_cast<uint16_t>((x + bias) >> 16);
}

template <int DT>
__device__ __forceinline__ float ld_x(const void* ptr, int64_t idx) {
    if constexpr (DT == KIRI_DT_F32) {
        return __ldg(static_cast<const float*>(ptr) + idx);
    } else if constexpr (DT == KIRI_DT_F16) {
        return __half2float(__ldg(static_cast<const __half*>(ptr) + idx));
    } else {
        return bf16_bits_to_f32(__ldg(static_cast<const uint16_t*>(ptr) + idx));
    }
}

template <int DT>
__device__ __forceinline__ void st_y(void* ptr, int64_t idx, float v) {
    if constexpr (DT == KIRI_DT_F32) {
        static_cast<float*>(ptr)[idx] = v;
    } else if constexpr (DT == KIRI_DT_F16) {
        static_cast<__half*>(ptr)[idx] = __float2half_rn(v);
    } else {
        static_cast<uint16_t*>(ptr)[idx] = f32_to_bf16_bits(v);
    }
}

template <int SDT>
__device__ __forceinline__ float ld_scale(const void* ptr, int64_t idx) {
    if constexpr (SDT == KIRI_DT_F32) {
        return __ldg(static_cast<const float*>(ptr) + idx);
    } else {
        return __half2float(__ldg(static_cast<const __half*>(ptr) + idx));
    }
}

__device__ __forceinline__ float ld_zero_rt(const void* ptr, int64_t idx, int z_dtype) {
    if (ptr == nullptr) return 0.0f;
    if (z_dtype == KIRI_DT_F16) {
        return __half2float(static_cast<const __half*>(ptr)[idx]);
    } else if (z_dtype == KIRI_DT_F32) {
        return static_cast<const float*>(ptr)[idx];
    } else {
        return static_cast<float>(static_cast<const int8_t*>(ptr)[idx]);
    }
}

__device__ __forceinline__ float ld_bias_rt(const void* ptr, int idx, int b_dtype) {
    if (ptr == nullptr) return 0.0f;
    if (b_dtype == KIRI_DT_F16) {
        return __half2float(static_cast<const __half*>(ptr)[idx]);
    } else if (b_dtype == KIRI_DT_BF16) {
        return bf16_bits_to_f32(static_cast<const uint16_t*>(ptr)[idx]);
    } else {
        return static_cast<const float*>(ptr)[idx];
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ bool is_aligned(const void* p, uintptr_t align) {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u;
}

// Fast vectorized 8-element load (caller ensures alignment when ALIGNED=true)
template <int X_DT, bool ALIGNED = false>
__device__ __forceinline__ void ld_x8(const void* row_ptr, int j0, float out[8]) {
    if constexpr (X_DT == KIRI_DT_F32) {
        const float* p = static_cast<const float*>(row_ptr) + j0;
        if (ALIGNED || is_aligned(p, 16)) {
            float4 a = __ldg(reinterpret_cast<const float4*>(p));
            float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
            out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
            out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
            return;
        }
    } else if constexpr (X_DT == KIRI_DT_F16) {
        const __half* p = static_cast<const __half*>(row_ptr) + j0;
        if (ALIGNED || is_aligned(p, 16)) {
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(p));
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
            out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
            out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
            return;
        }
    } else {
        const uint16_t* p = static_cast<const uint16_t*>(row_ptr) + j0;
        if (ALIGNED || is_aligned(p, 16)) {
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(p));
            out[0] = bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
            out[1] = bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16));
            out[2] = bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
            out[3] = bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16));
            out[4] = bf16_bits_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
            out[5] = bf16_bits_to_f32(static_cast<uint16_t>(raw.z >> 16));
            out[6] = bf16_bits_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
            out[7] = bf16_bits_to_f32(static_cast<uint16_t>(raw.w >> 16));
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = ld_x<X_DT>(row_ptr, j0 + i);
}

template <int X_DT, bool ALIGNED = false>
__device__ __forceinline__ void ld_x4(const void* row_ptr, int j0, float out[4]) {
    if constexpr (X_DT == KIRI_DT_F32) {
        const float* p = static_cast<const float*>(row_ptr) + j0;
        if (ALIGNED || is_aligned(p, 16)) {
            float4 a = __ldg(reinterpret_cast<const float4*>(p));
            out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
            return;
        }
    } else if constexpr (X_DT == KIRI_DT_F16) {
        const __half* p = static_cast<const __half*>(row_ptr) + j0;
        if (ALIGNED || is_aligned(p, 8)) {
            uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
            return;
        }
    } else {
        const uint16_t* p = static_cast<const uint16_t*>(row_ptr) + j0;
        if (ALIGNED || is_aligned(p, 8)) {
            uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
            out[0] = bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
            out[1] = bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16));
            out[2] = bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
            out[3] = bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16));
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = ld_x<X_DT>(row_ptr, j0 + i);
}

template <int X_DT, bool ALIGNED = false>
__device__ __forceinline__ void st_y4(void* row_ptr, int j0, const float in[4]) {
    if constexpr (X_DT == KIRI_DT_F32) {
        float* p = static_cast<float*>(row_ptr) + j0;
        if (ALIGNED || is_aligned(p, 16)) {
            float4 v = make_float4(in[0], in[1], in[2], in[3]);
            *reinterpret_cast<float4*>(p) = v;
            return;
        }
    } else if constexpr (X_DT == KIRI_DT_F16) {
        __half* p = static_cast<__half*>(row_ptr) + j0;
        if (ALIGNED || is_aligned(p, 8)) {
            uint2 v;
            __half2 h0 = __floats2half2_rn(in[0], in[1]);
            __half2 h1 = __floats2half2_rn(in[2], in[3]);
            v.x = *reinterpret_cast<const uint32_t*>(&h0);
            v.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(p) = v;
            return;
        }
    } else {
        uint16_t* p = static_cast<uint16_t*>(row_ptr) + j0;
        if (ALIGNED || is_aligned(p, 8)) {
            uint2 v;
            v.x = static_cast<uint32_t>(f32_to_bf16_bits(in[0])) |
                  (static_cast<uint32_t>(f32_to_bf16_bits(in[1])) << 16);
            v.y = static_cast<uint32_t>(f32_to_bf16_bits(in[2])) |
                  (static_cast<uint32_t>(f32_to_bf16_bits(in[3])) << 16);
            *reinterpret_cast<uint2*>(p) = v;
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) st_y<X_DT>(row_ptr, j0 + i, in[i]);
}

template <int X_DT, bool ALIGNED = false>
__device__ __forceinline__ void st_y8(void* row_ptr, int j0, const float in[8]) {
    if constexpr (X_DT == KIRI_DT_F32) {
        float* p = static_cast<float*>(row_ptr) + j0;
        if (ALIGNED || is_aligned(p, 16)) {
            *reinterpret_cast<float4*>(p)     = make_float4(in[0], in[1], in[2], in[3]);
            *reinterpret_cast<float4*>(p + 4) = make_float4(in[4], in[5], in[6], in[7]);
            return;
        }
    } else if constexpr (X_DT == KIRI_DT_F16) {
        __half* p = static_cast<__half*>(row_ptr) + j0;
        if (ALIGNED || is_aligned(p, 16)) {
            uint4 v;
            __half2 h0 = __floats2half2_rn(in[0], in[1]);
            __half2 h1 = __floats2half2_rn(in[2], in[3]);
            __half2 h2 = __floats2half2_rn(in[4], in[5]);
            __half2 h3 = __floats2half2_rn(in[6], in[7]);
            v.x = *reinterpret_cast<const uint32_t*>(&h0);
            v.y = *reinterpret_cast<const uint32_t*>(&h1);
            v.z = *reinterpret_cast<const uint32_t*>(&h2);
            v.w = *reinterpret_cast<const uint32_t*>(&h3);
            *reinterpret_cast<uint4*>(p) = v;
            return;
        }
    } else {
        uint16_t* p = static_cast<uint16_t*>(row_ptr) + j0;
        if (ALIGNED || is_aligned(p, 16)) {
            uint4 v;
            v.x = static_cast<uint32_t>(f32_to_bf16_bits(in[0])) |
                  (static_cast<uint32_t>(f32_to_bf16_bits(in[1])) << 16);
            v.y = static_cast<uint32_t>(f32_to_bf16_bits(in[2])) |
                  (static_cast<uint32_t>(f32_to_bf16_bits(in[3])) << 16);
            v.z = static_cast<uint32_t>(f32_to_bf16_bits(in[4])) |
                  (static_cast<uint32_t>(f32_to_bf16_bits(in[5])) << 16);
            v.w = static_cast<uint32_t>(f32_to_bf16_bits(in[6])) |
                  (static_cast<uint32_t>(f32_to_bf16_bits(in[7])) << 16);
            *reinterpret_cast<uint4*>(p) = v;
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) st_y<X_DT>(row_ptr, j0 + i, in[i]);
}

__device__ __forceinline__ float ld_x_rt(const void* ptr, int64_t idx, int dtype) {
    if (dtype == KIRI_DT_F16)  return __half2float(__ldg(static_cast<const __half*>(ptr) + idx));
    if (dtype == KIRI_DT_BF16) return bf16_bits_to_f32(__ldg(static_cast<const uint16_t*>(ptr) + idx));
    return __ldg(static_cast<const float*>(ptr) + idx);
}

__device__ __forceinline__ float ld_scale_rt(const void* ptr, int64_t idx, int s_dtype) {
    if (s_dtype == KIRI_DT_F16) return __half2float(__ldg(static_cast<const __half*>(ptr) + idx));
    return __ldg(static_cast<const float*>(ptr) + idx);
}

__device__ __forceinline__ void ld_signs4(const int8_t* signs, int j0, float out[4]) {
    if (is_aligned(signs + j0, 4)) {
        char4 s = __ldg(reinterpret_cast<const char4*>(signs + j0));
        out[0] = static_cast<float>(s.x);
        out[1] = static_cast<float>(s.y);
        out[2] = static_cast<float>(s.z);
        out[3] = static_cast<float>(s.w);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[i] = static_cast<float>(__ldg(signs + j0 + i));
    }
}

__device__ __forceinline__ void ld_signs8(const int8_t* signs, int j0, float out[8]) {
    if (is_aligned(signs + j0, 4)) {
        char4 s0 = __ldg(reinterpret_cast<const char4*>(signs + j0));
        char4 s1 = __ldg(reinterpret_cast<const char4*>(signs + j0 + 4));
        out[0] = static_cast<float>(s0.x); out[1] = static_cast<float>(s0.y);
        out[2] = static_cast<float>(s0.z); out[3] = static_cast<float>(s0.w);
        out[4] = static_cast<float>(s1.x); out[5] = static_cast<float>(s1.y);
        out[6] = static_cast<float>(s1.z); out[7] = static_cast<float>(s1.w);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = static_cast<float>(__ldg(signs + j0 + i));
    }
}

// Fast dot product of 8 floats with 8 packed 4-bit nibbles (unsigned 0..15)
__device__ __forceinline__ float dot_x8_u4(const float xv[8], uint32_t pk) {
    float acc = 0.0f;
    acc = fmaf(xv[0], static_cast<float>( pk        & 0x0Fu), acc);
    acc = fmaf(xv[1], static_cast<float>((pk >>  4) & 0x0Fu), acc);
    acc = fmaf(xv[2], static_cast<float>((pk >>  8) & 0x0Fu), acc);
    acc = fmaf(xv[3], static_cast<float>((pk >> 12) & 0x0Fu), acc);
    acc = fmaf(xv[4], static_cast<float>((pk >> 16) & 0x0Fu), acc);
    acc = fmaf(xv[5], static_cast<float>((pk >> 20) & 0x0Fu), acc);
    acc = fmaf(xv[6], static_cast<float>((pk >> 24) & 0x0Fu), acc);
    acc = fmaf(xv[7], static_cast<float>((pk >> 28) & 0x0Fu), acc);
    return acc;
}

// Fast dot product of 4 floats with 4 signed int8 packed in a uint32_t
__device__ __forceinline__ float dot_x4_i8(const float xv[4], uint32_t pk) {
    char4 q = *reinterpret_cast<const char4*>(&pk);
    float acc = xv[0] * static_cast<float>(q.x);
    acc = fmaf(xv[1], static_cast<float>(q.y), acc);
    acc = fmaf(xv[2], static_cast<float>(q.z), acc);
    acc = fmaf(xv[3], static_cast<float>(q.w), acc);
    return acc;
}

// ============================================================================
// 3. Exact E8 Voronoi Ladder Constants in __constant__ memory (k = 3, 4, 5, 6)
//    Verified bit-exact against kiri.seed_vq.get_e8_ladder_info(3/4/5/6)
// ============================================================================
__constant__ double KIRI_E8_A_TIE[8] = {
    1.0 / 524288.0,
    3.0 / 524288.0,
    9.0 / 524288.0,
    27.0 / 524288.0,
    81.0 / 524288.0,
    243.0 / 524288.0,
    729.0 / 524288.0,
    2187.0 / 524288.0
};

__constant__ double KIRI_E8_SHIFT = 0.25;

// Index 0 -> k=3, 1 -> k=4, 2 -> k=5, 3 -> k=6
__constant__ int KIRI_E8_RADICES[4][8] = {
    {2, 2, 2, 2, 4, 4, 4, 4}, // k=3
    {4, 4, 4, 4, 4, 4, 4, 4}, // k=4
    {4, 4, 4, 4, 8, 8, 8, 8}, // k=5
    {8, 8, 8, 8, 8, 8, 8, 8}  // k=6
};

__constant__ int KIRI_E8_BIT_SHIFTS[4][8] = {
    {0, 1, 2, 3, 4, 6, 8, 10},    // k=3
    {0, 2, 4, 6, 8, 10, 12, 14},  // k=4
    {0, 2, 4, 6, 8, 11, 14, 17},  // k=5
    {0, 3, 6, 9, 12, 15, 18, 21}  // k=6
};

__constant__ double KIRI_E8_B_TILDE[4][8][8] = {
    // k=3 (exact integer SNF basis V^{-1} @ B_E8)
    {
        { 2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        {-1.0, -1.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0, -2.0,  1.0,  3.0, -1.0, -1.0,  0.0,  0.0},
        { 1.0,  0.0,  2.0,  1.0,  1.0,  2.0,  0.0,  1.0},
        { 0.0,  0.0,  0.0, -2.0,  1.0,  1.0,  0.0,  0.0},
        { 1.0,  1.0,  1.0,  0.0,  2.0,  2.0,  0.0,  1.0},
        {-1.0, -1.0, -1.0, -1.0, -1.0, -2.0,  0.0, -1.0},
        { 0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5}
    },
    // k=4 (B_E8)
    {
        { 2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        {-1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0},
        { 0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5}
    },
    // k=5 (exact integer SNF basis V^{-1} @ B_E8)
    {
        { 0.0,  2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        {-1.0,  1.0,  1.0, -1.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0, -2.0,  1.0,  1.0, -1.0,  1.0,  0.0,  0.0},
        { 0.0, -1.0,  1.0, -2.0,  2.0, -1.0,  1.0,  0.0},
        { 0.0,  0.0,  0.0,  4.0, -5.0,  3.0, -2.0,  0.0},
        { 0.0,  0.0,  0.0, -3.0,  3.0, -1.0,  1.0,  0.0},
        { 0.5,  0.5,  0.5, -1.5,  2.5,  0.5,  0.5,  0.5},
        { 0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0}
    },
    // k=6 (B_E8)
    {
        { 2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        {-1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0},
        { 0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5}
    }
};

__constant__ double KIRI_E8_PHI_K[4][8][8] = {
    // k=3: I_4 kron [[-2, -2], [2, -2]]
    {
        {-2.0, -2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 2.0, -2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0, -2.0, -2.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  2.0, -2.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0, -2.0, -2.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0,  2.0, -2.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -2.0, -2.0},
        { 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  2.0, -2.0}
    },
    // k=4: -4 * I_8
    {
        {-4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -4.0}
    },
    // k=5: I_4 kron [[-4, 4], [-4, -4]]
    {
        {-4.0,  4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        {-4.0, -4.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0, -4.0,  4.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0, -4.0, -4.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0, -4.0,  4.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0, -4.0, -4.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -4.0,  4.0},
        { 0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -4.0, -4.0}
    },
    // k=6: I_4 kron [[0, 8], [-8, 0]]
    {
        { 0.0,  8.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        {-8.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  8.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0, -8.0,  0.0,  0.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0,  0.0,  8.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0, -8.0,  0.0,  0.0,  0.0},
        { 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  8.0},
        { 0.0,  0.0,  0.0,  0.0,  0.0,  0.0, -8.0,  0.0}
    }
};

__constant__ double KIRI_E8_PHI_INV_K[4][8][8] = {
    // k=3: I_4 kron [[-0.25, 0.25], [-0.25, -0.25]]
    {
        {-0.25,  0.25,  0.0,   0.0,   0.0,   0.0,   0.0,   0.0},
        {-0.25, -0.25,  0.0,   0.0,   0.0,   0.0,   0.0,   0.0},
        { 0.0,   0.0,  -0.25,  0.25,  0.0,   0.0,   0.0,   0.0},
        { 0.0,   0.0,  -0.25, -0.25,  0.0,   0.0,   0.0,   0.0},
        { 0.0,   0.0,   0.0,   0.0,  -0.25,  0.25,  0.0,   0.0},
        { 0.0,   0.0,   0.0,   0.0,  -0.25, -0.25,  0.0,   0.0},
        { 0.0,   0.0,   0.0,   0.0,   0.0,   0.0,  -0.25,  0.25},
        { 0.0,   0.0,   0.0,   0.0,   0.0,   0.0,  -0.25, -0.25}
    },
    // k=4: -0.25 * I_8
    {
        {-0.25,  0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0},
        { 0.0,  -0.25,  0.0,   0.0,   0.0,   0.0,   0.0,   0.0},
        { 0.0,   0.0,  -0.25,  0.0,   0.0,   0.0,   0.0,   0.0},
        { 0.0,   0.0,   0.0,  -0.25,  0.0,   0.0,   0.0,   0.0},
        { 0.0,   0.0,   0.0,   0.0,  -0.25,  0.0,   0.0,   0.0},
        { 0.0,   0.0,   0.0,   0.0,   0.0,  -0.25,  0.0,   0.0},
        { 0.0,   0.0,   0.0,   0.0,   0.0,   0.0,  -0.25,  0.0},
        { 0.0,   0.0,   0.0,   0.0,   0.0,   0.0,   0.0,  -0.25}
    },
    // k=5: I_4 kron [[-0.125, -0.125], [0.125, -0.125]]
    {
        {-0.125, -0.125,  0.0,    0.0,    0.0,    0.0,    0.0,    0.0},
        { 0.125, -0.125,  0.0,    0.0,    0.0,    0.0,    0.0,    0.0},
        { 0.0,    0.0,   -0.125, -0.125,  0.0,    0.0,    0.0,    0.0},
        { 0.0,    0.0,    0.125, -0.125,  0.0,    0.0,    0.0,    0.0},
        { 0.0,    0.0,    0.0,    0.0,   -0.125, -0.125,  0.0,    0.0},
        { 0.0,    0.0,    0.0,    0.0,    0.125, -0.125,  0.0,    0.0},
        { 0.0,    0.0,    0.0,    0.0,    0.0,    0.0,   -0.125, -0.125},
        { 0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.125, -0.125}
    },
    // k=6: I_4 kron [[0, -0.125], [0.125, 0]]
    {
        { 0.0,   -0.125,  0.0,    0.0,    0.0,    0.0,    0.0,    0.0},
        { 0.125,  0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0},
        { 0.0,    0.0,    0.0,   -0.125,  0.0,    0.0,    0.0,    0.0},
        { 0.0,    0.0,    0.125,  0.0,    0.0,    0.0,    0.0,    0.0},
        { 0.0,    0.0,    0.0,    0.0,    0.0,   -0.125,  0.0,    0.0},
        { 0.0,    0.0,    0.0,    0.0,    0.125,  0.0,    0.0,    0.0},
        { 0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.0,   -0.125},
        { 0.0,    0.0,    0.0,    0.0,    0.0,    0.0,    0.125,  0.0}
    }
};

// Exact float32 rotated tie-breaker vectors: a_tie @ phi_inv_k
__constant__ float KIRI_E8_A_TIE_ROT_K5[8] = {
       2.0f / 4194304.0f,    -4.0f / 4194304.0f,
      18.0f / 4194304.0f,   -36.0f / 4194304.0f,
     162.0f / 4194304.0f,  -324.0f / 4194304.0f,
    1458.0f / 4194304.0f, -2916.0f / 4194304.0f
};

__constant__ float KIRI_E8_A_TIE_ROT_K6[8] = {
       3.0f / 4194304.0f,    -1.0f / 4194304.0f,
      27.0f / 4194304.0f,    -9.0f / 4194304.0f,
     243.0f / 4194304.0f,   -81.0f / 4194304.0f,
    2187.0f / 4194304.0f,  -729.0f / 4194304.0f
};

// ============================================================================
// 4. Zero-LUT Exact E8 Conway-Sloane Register-ALU Decoders (k = 3, 4, 5, 6)
//    - k=3: 100% pure int32 (0 floats, 0 LUT, 0/4096 mismatches vs FP64)
//    - k=4: 100% pure int32 (0 floats, 0 LUT, 0/65536 mismatches vs FP64)
//    - k=5: exact int32 + FP32 residual (0 FP64 ops, 0 mismatches vs FP64)
//    - k=6: exact int32 + FP32 residual (0 FP64 ops, 0 mismatches vs FP64)
// ============================================================================
__device__ __forceinline__ int floor_div16(int num, int& rem_out) {
    int rem = num & 15;
    rem_out = rem;
    return (num - rem) / 16;
}

__device__ __forceinline__ int floor_div32(int num, int& rem_out) {
    int rem = num & 31;
    rem_out = rem;
    return (num - rem) / 32;
}

// 100% PURE INT32 k=3 decoder -> exact integer 4 * u in [-7, 7]
__device__ __forceinline__ void decode_e8_k3_u4(uint32_t code, float u4_out[8]) {
    const int d0 = static_cast<int>( code        & 1u);
    const int d1 = static_cast<int>((code >>  1) & 1u);
    const int d2 = static_cast<int>((code >>  2) & 1u);
    const int d3 = static_cast<int>((code >>  3) & 1u);
    const int d4 = static_cast<int>((code >>  4) & 3u);
    const int d5 = static_cast<int>((code >>  6) & 3u);
    const int d6 = static_cast<int>((code >>  8) & 3u);
    const int d7 = static_cast<int>((code >> 10) & 3u);

    const int x4[8] = {
        2 * ( 4*d0 - 2*d1        + 2*d3        + 2*d5 - 2*d6 + d7) + 1,
        2 * (      - 2*d1 - 4*d2               + 2*d5 - 2*d6 + d7) + 1,
        2 * (        2*d1 + 2*d2 + 4*d3        + 2*d5 - 2*d6 + d7) + 1,
        2 * (        2*d1 + 6*d2 + 2*d3 - 4*d4        - 2*d6 + d7) + 1,
        2 * (             - 2*d2 + 2*d3 + 2*d4 + 4*d5 - 2*d6 + d7) + 1,
        2 * (             - 2*d2 + 4*d3 + 2*d4 + 4*d5 - 4*d6 + d7) + 1,
        2 * (                                                  d7) + 1,
        2 * (                      2*d3        + 2*d5 - 2*d6 + d7) + 1
    };

    const int num16[8] = {
        -x4[0] - x4[1],  x4[0] - x4[1],
        -x4[2] - x4[3],  x4[2] - x4[3],
        -x4[4] - x4[5],  x4[4] - x4[5],
        -x4[6] - x4[7],  x4[6] - x4[7]
    };

    // -a_tie_rot_k3 * 2^21 (> 0 for all i; rank order is i ^ 1)
    constexpr int K3_TIE[8] = {4, 2, 36, 18, 324, 162, 2916, 1458};

    int iy[8], rem[8], r0[8];
    int p0 = 0, p1 = 0;
    int bi0 = 0, bs0 = 1, bsc0 = -1;
    int bi1 = 0, bs1 = 1, bsc1 = -1;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int rm;
        int iy_i = floor_div16(num16[i], rm);
        int r0_i = rm >> 3;
        iy[i] = iy_i;
        rem[i] = rm;
        r0[i] = r0_i;
        p0 ^= (iy_i + r0_i);
        p1 ^= iy_i;
        int rk = i ^ 1;
        int ad0 = r0_i ? (16 - rm) : rm;
        int sc0 = (ad0 << 4) | (r0_i ? (7 - rk) : (8 + rk));
        if (sc0 > bsc0) { bsc0 = sc0; bi0 = i; bs0 = r0_i ? -1 : 1; }
        int ad1 = r0_i ? (rm - 8) : (8 - rm);
        int sc1 = (ad1 << 4) | (r0_i ? (8 + rk) : (7 - rk));
        if (sc1 > bsc1) { bsc1 = sc1; bi1 = i; bs1 = r0_i ? 1 : -1; }
    }
    p0 &= 1;
    p1 &= 1;

    int z0[8], z1r[8];
    int base_diff = 0, tie_diff = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int z0_i = r0[i] + ((p0 && i == bi0) ? bs0 : 0);
        int z1_i = (p1 && i == bi1) ? bs1 : 0;
        z0[i] = z0_i;
        z1r[i] = z1_i;
        int si = 1 + 2 * (z1_i - z0_i);
        int ti = 2 * rem[i] - 8 - 16 * (z0_i + z1_i);
        base_diff += si * ti;
        tie_diff  += si * K3_TIE[i];
    }

    bool pick0 = (base_diff < 0) || (base_diff == 0 && tie_diff <= 0);
    int q2[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q2[i] = pick0 ? (2 * (iy[i] + z0[i])) : (2 * (iy[i] + z1r[i]) + 1);
    }

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int q0 = q2[2 * p];
        int q1 = q2[2 * p + 1];
        u4_out[2 * p]     = static_cast<float>(x4[2 * p]     + 4 * (q0 - q1));
        u4_out[2 * p + 1] = static_cast<float>(x4[2 * p + 1] + 4 * (q0 + q1));
    }
}

// 100% PURE INT32 k=4 decoder -> exact integer 4 * u in [-15, 15]
__device__ __forceinline__ void decode_e8_k4_u4(uint32_t code, float u4_out[8]) {
    const int d0 = static_cast<int>( code        & 3u);
    const int d1 = static_cast<int>((code >>  2) & 3u);
    const int d2 = static_cast<int>((code >>  4) & 3u);
    const int d3 = static_cast<int>((code >>  6) & 3u);
    const int d4 = static_cast<int>((code >>  8) & 3u);
    const int d5 = static_cast<int>((code >> 10) & 3u);
    const int d6 = static_cast<int>((code >> 12) & 3u);
    const int d7 = static_cast<int>((code >> 14) & 3u);

    const int x4[8] = {
        2 * (4*d0 - 2*d1 + d7) + 1,
        2 * (2*d1 - 2*d2 + d7) + 1,
        2 * (2*d2 - 2*d3 + d7) + 1,
        2 * (2*d3 - 2*d4 + d7) + 1,
        2 * (2*d4 - 2*d5 + d7) + 1,
        2 * (2*d5 - 2*d6 + d7) + 1,
        2 * (2*d6 + d7) + 1,
        2 * d7 + 1
    };

    // -a_tie_rot_k4 * 2^21 = 3^i (> 0 for all i; rank order is i)
    constexpr int POW3[8] = {1, 3, 9, 27, 81, 243, 729, 2187};

    int iy[8], rem[8], r0[8];
    int p0 = 0, p1 = 0;
    int bi0 = 0, bs0 = 1, bsc0 = -1;
    int bi1 = 0, bs1 = 1, bsc1 = -1;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int rm;
        int iy_i = floor_div16(-x4[i], rm);
        int r0_i = rm >> 3;
        iy[i] = iy_i;
        rem[i] = rm;
        r0[i] = r0_i;
        p0 ^= (iy_i + r0_i);
        p1 ^= iy_i;
        int ad0 = r0_i ? (16 - rm) : rm;
        int sc0 = (ad0 << 4) | (r0_i ? (7 - i) : (8 + i));
        if (sc0 > bsc0) { bsc0 = sc0; bi0 = i; bs0 = r0_i ? -1 : 1; }
        int ad1 = r0_i ? (rm - 8) : (8 - rm);
        int sc1 = (ad1 << 4) | (r0_i ? (8 + i) : (7 - i));
        if (sc1 > bsc1) { bsc1 = sc1; bi1 = i; bs1 = r0_i ? 1 : -1; }
    }
    p0 &= 1;
    p1 &= 1;

    int z0[8], z1r[8];
    int base_diff = 0, tie_diff = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int z0_i = r0[i] + ((p0 && i == bi0) ? bs0 : 0);
        int z1_i = (p1 && i == bi1) ? bs1 : 0;
        z0[i] = z0_i;
        z1r[i] = z1_i;
        int si = 1 + 2 * (z1_i - z0_i);
        int ti = 2 * rem[i] - 8 - 16 * (z0_i + z1_i);
        base_diff += si * ti;
        tie_diff  += si * POW3[i];
    }

    bool pick0 = (base_diff < 0) || (base_diff == 0 && tie_diff <= 0);
    if (pick0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) u4_out[i] = static_cast<float>(x4[i] + 16 * (iy[i] + z0[i]));
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) u4_out[i] = static_cast<float>(x4[i] + 8 * (2 * (iy[i] + z1r[i]) + 1));
    }
}

__device__ __forceinline__ void cvp_d8_split(const int iy[8], const float fy[8], int z[8]) {
    int r[8];
    int parity = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[i] = static_cast<int>(rintf(fy[i]));
        parity ^= ((iy[i] + r[i]) & 1);
    }
    float best_a = -1.0f;
    int best_i = 0;
    int best_step = 1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float d = fy[i] - static_cast<float>(r[i]);
        float a = fabsf(d);
        if (a > best_a) { best_a = a; best_i = i; best_step = (d >= 0.0f) ? 1 : -1; }
    }
    int flip = (parity != 0) ? best_step : 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) z[i] = r[i] + ((i == best_i) ? flip : 0);
}

__device__ __forceinline__ void decode_e8_k5_u4(uint32_t code, float u4_out[8]) {
    const int d0 = static_cast<int>( code        & 3u);
    const int d1 = static_cast<int>((code >>  2) & 3u);
    const int d2 = static_cast<int>((code >>  4) & 3u);
    const int d3 = static_cast<int>((code >>  6) & 3u);
    const int d4 = static_cast<int>((code >>  8) & 7u);
    const int d5 = static_cast<int>((code >> 11) & 7u);
    const int d6 = static_cast<int>((code >> 14) & 7u);
    const int d7 = static_cast<int>((code >> 17) & 7u);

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
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int a = x4[2 * p], b = x4[2 * p + 1];
        int rem0, rem1;
        iy[2 * p]     = floor_div32(-a + b, rem0);
        iy[2 * p + 1] = floor_div32(-a - b, rem1);
        fy[2 * p]     = static_cast<float>(rem0) * (1.0f / 32.0f) - KIRI_E8_A_TIE_ROT_K5[2 * p];
        fy[2 * p + 1] = static_cast<float>(rem1) * (1.0f / 32.0f) - KIRI_E8_A_TIE_ROT_K5[2 * p + 1];
        fyh[2 * p]     = fy[2 * p] - 0.5f;
        fyh[2 * p + 1] = fy[2 * p + 1] - 0.5f;
    }

    int z0[8], z1r[8];
    cvp_d8_split(iy, fy, z0);
    cvp_d8_split(iy, fyh, z1r);

    float d_diff = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float e0 = fy[i] - static_cast<float>(z0[i]);
        float e1 = fy[i] - (static_cast<float>(z1r[i]) + 0.5f);
        d_diff = fmaf(e0 - e1, e0 + e1, d_diff);
    }
    bool pick0 = (d_diff <= 0.0f);

    int q2[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) q2[i] = pick0 ? (2 * (iy[i] + z0[i])) : (2 * (iy[i] + z1r[i]) + 1);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int q0 = q2[2 * p], q1 = q2[2 * p + 1];
        u4_out[2 * p]     = static_cast<float>(x4[2 * p]     + 8 * (q0 + q1));
        u4_out[2 * p + 1] = static_cast<float>(x4[2 * p + 1] - 8 * (q0 - q1));
    }
}

__device__ __forceinline__ void decode_e8_k6_u4(uint32_t code, float u4_out[8]) {
    const int d0 = static_cast<int>( code        & 7u);
    const int d1 = static_cast<int>((code >>  3) & 7u);
    const int d2 = static_cast<int>((code >>  6) & 7u);
    const int d3 = static_cast<int>((code >>  9) & 7u);
    const int d4 = static_cast<int>((code >> 12) & 7u);
    const int d5 = static_cast<int>((code >> 15) & 7u);
    const int d6 = static_cast<int>((code >> 18) & 7u);
    const int d7 = static_cast<int>((code >> 21) & 7u);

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
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int a = x4[2 * p], b = x4[2 * p + 1];
        int rem0, rem1;
        iy[2 * p]     = floor_div32( b, rem0);
        iy[2 * p + 1] = floor_div32(-a, rem1);
        fy[2 * p]     = static_cast<float>(rem0) * (1.0f / 32.0f) - KIRI_E8_A_TIE_ROT_K6[2 * p];
        fy[2 * p + 1] = static_cast<float>(rem1) * (1.0f / 32.0f) - KIRI_E8_A_TIE_ROT_K6[2 * p + 1];
        fyh[2 * p]     = fy[2 * p] - 0.5f;
        fyh[2 * p + 1] = fy[2 * p + 1] - 0.5f;
    }

    int z0[8], z1r[8];
    cvp_d8_split(iy, fy, z0);
    cvp_d8_split(iy, fyh, z1r);

    float d_diff = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float e0 = fy[i] - static_cast<float>(z0[i]);
        float e1 = fy[i] - (static_cast<float>(z1r[i]) + 0.5f);
        d_diff = fmaf(e0 - e1, e0 + e1, d_diff);
    }
    bool pick0 = (d_diff <= 0.0f);

    int q2[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) q2[i] = pick0 ? (2 * (iy[i] + z0[i])) : (2 * (iy[i] + z1r[i]) + 1);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int q0 = q2[2 * p], q1 = q2[2 * p + 1];
        u4_out[2 * p]     = static_cast<float>(x4[2 * p]     + 16 * q1);
        u4_out[2 * p + 1] = static_cast<float>(x4[2 * p + 1] - 16 * q0);
    }
}

// Exact k=2 (e8_1p0: 240 E8 minimal roots + 16 inner-shell axes) 8 KB L1-resident
// read-only global LUT stored pre-multiplied by 4.0 * INV_RMS (since every CUDA E8
// kernel multiplies group scales by 0.25f). Using __device__ + __ldg instead of
// __constant__ avoids 32-way constant-cache serialization on divergent warp codes
// while keeping 0 bytes of shared-memory pressure and 100% L1 residency.
__device__ alignas(16) float g_e8_k2_u4[256 * 8];

static std::atomic<uint64_t> g_e8_k2_dev_mask{0};
static std::mutex g_e8_k2_init_mu;

static int ensure_e8_k2_cuda_table() {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (dev >= 0 && dev < 64) {
        const uint64_t bit = uint64_t(1) << static_cast<unsigned>(dev);
        if ((g_e8_k2_dev_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
            return 0;
        }
    }
    std::lock_guard<std::mutex> lock(g_e8_k2_init_mu);
    if (dev >= 0 && dev < 64) {
        const uint64_t bit = uint64_t(1) << static_cast<unsigned>(dev);
        if ((g_e8_k2_dev_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
            return 0;
        }
    }
    // Exact RMS = sqrt((240 * 2.0 + 16 * 0.64) / 2048.0) = sqrt(490.24 / 2048.0)
    // Multiply by 4.0 to match the 0.25f factor applied in all CUDA E8 kernels.
    const double scale = 4.0 / std::sqrt(490.24 / 2048.0);
    float host_lut[256 * 8];
    int idx = 0;
    // 1. 112 integer minimal roots: 2 non-zero entries in {-1, +1}
    for (int i = 0; i < 8; ++i) {
        for (int j = i + 1; j < 8; ++j) {
            const double signs[2] = {-1.0, 1.0};
            for (int si = 0; si < 2; ++si) {
                for (int sj = 0; sj < 2; ++sj) {
                    float* row = host_lut + idx * 8;
                    for (int d = 0; d < 8; ++d) row[d] = 0.0f;
                    row[i] = static_cast<float>(signs[si] * scale);
                    row[j] = static_cast<float>(signs[sj] * scale);
                    ++idx;
                }
            }
        }
    }
    // 2. 128 half-integer minimal roots: all +-0.5 with even number of negatives
    for (int mask = 0; mask < 256; ++mask) {
        int pop = 0;
        for (int b = 0; b < 8; ++b) pop += (mask >> b) & 1;
        if ((pop & 1) == 0) {
            float* row = host_lut + idx * 8;
            for (int d = 0; d < 8; ++d) {
                double val = ((mask >> d) & 1) ? -0.5 : 0.5;
                row[d] = static_cast<float>(val * scale);
            }
            ++idx;
        }
    }
    // 3. 16 inner-shell axes: single non-zero +-0.8
    for (int i = 0; i < 8; ++i) {
        const double signs[2] = {1.0, -1.0};
        for (int s = 0; s < 2; ++s) {
            float* row = host_lut + idx * 8;
            for (int d = 0; d < 8; ++d) row[d] = 0.0f;
            row[i] = static_cast<float>(0.8 * signs[s] * scale);
            ++idx;
        }
    }
    err = cudaMemcpyToSymbol(g_e8_k2_u4, host_lut, sizeof(host_lut), 0, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return static_cast<int>(err);
    if (dev >= 0 && dev < 64) {
        const uint64_t bit = uint64_t(1) << static_cast<unsigned>(dev);
        g_e8_k2_dev_mask.fetch_or(bit, std::memory_order_release);
    }
    return 0;
}

__device__ __forceinline__ void decode_e8_k2_u4(uint32_t code, float u4_out[8]) {
    const float4* p = reinterpret_cast<const float4*>(g_e8_k2_u4 + ((code & 0xFFu) << 3));
    const float4 a = __ldg(p);
    const float4 b = __ldg(p + 1);
    u4_out[0] = a.x; u4_out[1] = a.y; u4_out[2] = a.z; u4_out[3] = a.w;
    u4_out[4] = b.x; u4_out[5] = b.y; u4_out[6] = b.z; u4_out[7] = b.w;
}

template <int K_LEVEL>
__device__ __forceinline__ void decode_e8_u4(uint32_t code, float u4_out[8]) {
    if constexpr (K_LEVEL == 2)      decode_e8_k2_u4(code, u4_out);
    else if constexpr (K_LEVEL == 3) decode_e8_k3_u4(code, u4_out);
    else if constexpr (K_LEVEL == 4) decode_e8_k4_u4(code, u4_out);
    else if constexpr (K_LEVEL == 5) decode_e8_k5_u4(code, u4_out);
    else                             decode_e8_k6_u4(code, u4_out);
}

template <int K_LEVEL>
__device__ __forceinline__ uint32_t unpack_e8_code(const uint8_t* __restrict__ row_codes, int b) {
    if constexpr (K_LEVEL == 2) {
        return static_cast<uint32_t>(__ldg(row_codes + b));
    } else if constexpr (K_LEVEL == 4) {
        const uint8_t* p = row_codes + (b << 1);
        if (is_aligned(p, 2)) {
            return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
        }
        return static_cast<uint32_t>(__ldg(p)) | (static_cast<uint32_t>(__ldg(p + 1)) << 8);
    } else if constexpr (K_LEVEL == 6) {
        const uint8_t* p = row_codes + b * 3;
        return static_cast<uint32_t>(__ldg(p))
             | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
             | (static_cast<uint32_t>(__ldg(p + 2)) << 16);
    } else if constexpr (K_LEVEL == 3) {
        int q = b >> 1;
        const uint8_t* p = row_codes + q * 3;
        if ((b & 1) == 0) {
            return static_cast<uint32_t>(__ldg(p))
                 | ((static_cast<uint32_t>(__ldg(p + 1)) & 0x0Fu) << 8);
        } else {
            return (static_cast<uint32_t>(__ldg(p + 1)) >> 4)
                 | (static_cast<uint32_t>(__ldg(p + 2)) << 4);
        }
    } else {
        int q = b >> 1;
        const uint8_t* p = row_codes + q * 5;
        if ((b & 1) == 0) {
            return static_cast<uint32_t>(__ldg(p))
                 | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                 | ((static_cast<uint32_t>(__ldg(p + 2)) & 0x0Fu) << 16);
        } else {
            return (static_cast<uint32_t>(__ldg(p + 2)) >> 4)
                 | (static_cast<uint32_t>(__ldg(p + 3)) << 4)
                 | (static_cast<uint32_t>(__ldg(p + 4)) << 12);
        }
    }
}

// ============================================================================
// 5. W4 Kernels:
//    - w4_m1_fast_kernel: ROWS_PER_WARP=4, uint4 (16B = 32 nibbles/lane),
//      all 32 lanes active, x loaded ONCE & reused across 4 rows!
//    - w4_small_m_kernel: M_CAP=4 or M_CAP=8, zero register spilling!
//    - w4_large_m_gemm:   TM=4,TN=4 (BM=64,BN=32,BK=32) & TM=2,TN=4 (BM=32,BN=32,BK=32)
// ============================================================================
template <int X_DT, int S_DT, bool SYM>
__global__ void w4_m1_fast_kernel(
    const void* __restrict__ x,
    const uint8_t* __restrict__ qweight_packed,
    const void* __restrict__ scales,
    const void* __restrict__ zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int N, int K,
    int g, int g_shift, int n_g,
    int z_dtype, int b_dtype
) {
    // 4 warps/block * 4 rows/warp = 16 output rows/block
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n0      = (blockIdx.x * 4 + warp_id) * 4;
    if (n0 >= N) return;

    const int row_bytes = (K + 1) >> 1;
    const int n_chunks  = K >> 5; // 32 weights (16 bytes) per chunk
    const bool full4    = (n0 + 4 <= N);
    const bool x_aln    = is_aligned(x, 16);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (full4) {
        const uint4* w0 = reinterpret_cast<const uint4*>(qweight_packed + static_cast<int64_t>(n0 + 0) * row_bytes);
        const uint4* w1 = reinterpret_cast<const uint4*>(qweight_packed + static_cast<int64_t>(n0 + 1) * row_bytes);
        const uint4* w2 = reinterpret_cast<const uint4*>(qweight_packed + static_cast<int64_t>(n0 + 2) * row_bytes);
        const uint4* w3 = reinterpret_cast<const uint4*>(qweight_packed + static_cast<int64_t>(n0 + 3) * row_bytes);
        const int64_t s0 = static_cast<int64_t>(n0 + 0) * n_g;
        const int64_t s1 = static_cast<int64_t>(n0 + 1) * n_g;
        const int64_t s2 = static_cast<int64_t>(n0 + 2) * n_g;
        const int64_t s3 = static_cast<int64_t>(n0 + 3) * n_g;

        for (int ch = lane; ch < n_chunks; ch += 32) {
            const int j = ch << 5;
            const int gi = fast_div(j, g, g_shift);

            // Coalesced 128-bit weight loads across all 32 lanes (512B/warp/row!)
            uint4 p0 = __ldg(w0 + ch);
            uint4 p1 = __ldg(w1 + ch);
            uint4 p2 = __ldg(w2 + ch);
            uint4 p3 = __ldg(w3 + ch);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float xsum = 0.0f;

            // Process 4x8 weights; load x ONCE & reuse across all 4 rows!
            uint32_t w0a[4] = {p0.x, p0.y, p0.z, p0.w};
            uint32_t w1a[4] = {p1.x, p1.y, p1.z, p1.w};
            uint32_t w2a[4] = {p2.x, p2.y, p2.z, p2.w};
            uint32_t w3a[4] = {p3.x, p3.y, p3.z, p3.w};

            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float xv[8];
                if (x_aln) ld_x8<X_DT, true>(x, j + (w << 3), xv);
                else       ld_x8<X_DT, false>(x, j + (w << 3), xv);
                xsum += (xv[0] + xv[1]) + (xv[2] + xv[3]) + (xv[4] + xv[5]) + (xv[6] + xv[7]);
                d0 += dot_x8_u4(xv, w0a[w]);
                d1 += dot_x8_u4(xv, w1a[w]);
                d2 += dot_x8_u4(xv, w2a[w]);
                d3 += dot_x8_u4(xv, w3a[w]);
            }

            float sc0 = ld_scale<S_DT>(scales, s0 + gi);
            float sc1 = ld_scale<S_DT>(scales, s1 + gi);
            float sc2 = ld_scale<S_DT>(scales, s2 + gi);
            float sc3 = ld_scale<S_DT>(scales, s3 + gi);
            if constexpr (SYM) {
                float off = -8.0f * xsum;
                acc0 = fmaf(d0 + off, sc0, acc0);
                acc1 = fmaf(d1 + off, sc1, acc1);
                acc2 = fmaf(d2 + off, sc2, acc2);
                acc3 = fmaf(d3 + off, sc3, acc3);
            } else {
                float z0 = ld_zero_rt(zeros, s0 + gi, z_dtype);
                float z1 = ld_zero_rt(zeros, s1 + gi, z_dtype);
                float z2 = ld_zero_rt(zeros, s2 + gi, z_dtype);
                float z3 = ld_zero_rt(zeros, s3 + gi, z_dtype);
                acc0 = fmaf(fmaf(-z0, xsum, d0), sc0, acc0);
                acc1 = fmaf(fmaf(-z1, xsum, d1), sc1, acc1);
                acc2 = fmaf(fmaf(-z2, xsum, d2), sc2, acc2);
                acc3 = fmaf(fmaf(-z3, xsum, d3), sc3, acc3);
            }
        }

        // Tail elements K & 31 (0..31 elems)
        const int j_tail = n_chunks << 5;
        if (j_tail + lane < K) {
            int j = j_tail + lane;
            int gi = fast_div(j, g, g_shift);
            float xv = ld_x<X_DT>(x, j);
            int bi = j >> 1;
            int sh = (j & 1) << 2;
            uint8_t b0 = __ldg(qweight_packed + static_cast<int64_t>(n0 + 0) * row_bytes + bi);
            uint8_t b1 = __ldg(qweight_packed + static_cast<int64_t>(n0 + 1) * row_bytes + bi);
            uint8_t b2 = __ldg(qweight_packed + static_cast<int64_t>(n0 + 2) * row_bytes + bi);
            uint8_t b3 = __ldg(qweight_packed + static_cast<int64_t>(n0 + 3) * row_bytes + bi);
            float q0 = static_cast<float>((b0 >> sh) & 0x0F);
            float q1 = static_cast<float>((b1 >> sh) & 0x0F);
            float q2 = static_cast<float>((b2 >> sh) & 0x0F);
            float q3 = static_cast<float>((b3 >> sh) & 0x0F);
            float z0 = SYM ? 8.0f : ld_zero_rt(zeros, s0 + gi, z_dtype);
            float z1 = SYM ? 8.0f : ld_zero_rt(zeros, s1 + gi, z_dtype);
            float z2 = SYM ? 8.0f : ld_zero_rt(zeros, s2 + gi, z_dtype);
            float z3 = SYM ? 8.0f : ld_zero_rt(zeros, s3 + gi, z_dtype);
            acc0 = fmaf(xv, (q0 - z0) * ld_scale<S_DT>(scales, s0 + gi), acc0);
            acc1 = fmaf(xv, (q1 - z1) * ld_scale<S_DT>(scales, s1 + gi), acc1);
            acc2 = fmaf(xv, (q2 - z2) * ld_scale<S_DT>(scales, s2 + gi), acc2);
            acc3 = fmaf(xv, (q3 - z3) * ld_scale<S_DT>(scales, s3 + gi), acc3);
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) {
            st_y<X_DT>(y, n0 + 0, acc0 + ld_bias_rt(bias, n0 + 0, b_dtype));
            st_y<X_DT>(y, n0 + 1, acc1 + ld_bias_rt(bias, n0 + 1, b_dtype));
            st_y<X_DT>(y, n0 + 2, acc2 + ld_bias_rt(bias, n0 + 2, b_dtype));
            st_y<X_DT>(y, n0 + 3, acc3 + ld_bias_rt(bias, n0 + 3, b_dtype));
        }
    } else {
        const int nrows = N - n0;
        for (int r = 0; r < nrows; ++r) {
            const int n = n0 + r;
            const uint8_t* w_row = qweight_packed + static_cast<int64_t>(n) * row_bytes;
            const int64_t sr = static_cast<int64_t>(n) * n_g;
            float acc = 0.0f;
            for (int j = lane; j < K; j += 32) {
                int gi = fast_div(j, g, g_shift);
                uint8_t byte = __ldg(w_row + (j >> 1));
                float q = static_cast<float>((byte >> ((j & 1) << 2)) & 0x0F);
                float z = SYM ? 8.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                acc = fmaf(ld_x<X_DT>(x, j), (q - z) * ld_scale<S_DT>(scales, sr + gi), acc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) st_y<X_DT>(y, n, acc + ld_bias_rt(bias, n, b_dtype));
        }
    }
}

// Generic / Small-M W4 warp-cooperative kernel (M_CAP = 1, 4, or 8 -> ZERO register spilling!)
// All 32 lanes active across K chunks (never idles lanes 16..31 at group_size=128!)
template <int X_DT, int S_DT, bool SYM, int M_CAP>
__global__ void w4_small_m_kernel(
    const void* __restrict__ x,
    const uint8_t* __restrict__ qweight_packed,
    const void* __restrict__ scales,
    const void* __restrict__ zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int M, int N, int K,
    int g, int g_shift, int n_g,
    int z_dtype, int b_dtype
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n       = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    const int row_bytes = (K + 1) >> 1;
    const uint8_t* w_row = qweight_packed + static_cast<int64_t>(n) * row_bytes;
    const int64_t sr = static_cast<int64_t>(n) * n_g;

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    if (g >= 8 && (g & 7) == 0 && is_aligned(w_row, 4)) {
        // Every 8-weight chunk (4 bytes = uint32_t) lies inside a single group!
        const int n_ch = K >> 3;
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row);
        for (int ch = lane; ch < n_ch; ch += 32) {
            const int j = ch << 3;
            const int gi = fast_div(j, g, g_shift);
            const float sc = ld_scale<S_DT>(scales, sr + gi);
            const float zp = SYM ? 8.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
            const uint32_t pk = __ldg(w32 + ch);
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_CAP == 1 || m < M) {
                    const int64_t row_off = static_cast<int64_t>(m) * K;
                    float xv[8];
                    if constexpr (X_DT == KIRI_DT_F32)      ld_x8<X_DT>(static_cast<const float*>(x) + row_off, j, xv);
                    else if constexpr (X_DT == KIRI_DT_F16) ld_x8<X_DT>(static_cast<const __half*>(x) + row_off, j, xv);
                    else                                    ld_x8<X_DT>(static_cast<const uint16_t*>(x) + row_off, j, xv);
                    float d = dot_x8_u4(xv, pk);
                    float xs = (xv[0] + xv[1]) + (xv[2] + xv[3]) + (xv[4] + xv[5]) + (xv[6] + xv[7]);
                    acc[m] = fmaf(fmaf(-zp, xs, d), sc, acc[m]);
                }
            }
        }
        const int j_tail = n_ch << 3;
        for (int j = j_tail + lane; j < K; j += 32) {
            const int gi = fast_div(j, g, g_shift);
            const float sc = ld_scale<S_DT>(scales, sr + gi);
            const float zp = SYM ? 8.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
            const uint8_t byte = __ldg(w_row + (j >> 1));
            const float q = static_cast<float>((byte >> ((j & 1) << 2)) & 0x0F);
            const float w_val = (q - zp) * sc;
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_CAP == 1 || m < M) acc[m] = fmaf(ld_x<X_DT>(x, static_cast<int64_t>(m) * K + j), w_val, acc[m]);
            }
        }
    } else {
        for (int j = lane; j < K; j += 32) {
            const int gi = fast_div(j, g, g_shift);
            const float sc = ld_scale<S_DT>(scales, sr + gi);
            const float zp = SYM ? 8.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
            const uint8_t byte = __ldg(w_row + (j >> 1));
            const float q = static_cast<float>((byte >> ((j & 1) << 2)) & 0x0F);
            const float w_val = (q - zp) * sc;
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_CAP == 1 || m < M) acc[m] = fmaf(ld_x<X_DT>(x, static_cast<int64_t>(m) * K + j), w_val, acc[m]);
            }
        }
    }

    const float b_val = ld_bias_rt(bias, n, b_dtype);
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_CAP == 1 || m < M) {
            float total = warp_reduce_sum(acc[m]);
            if (lane == 0) st_y<X_DT>(y, static_cast<int64_t>(m) * N + n, total + b_val);
        }
    }
}

// Large-M Tiled GEMM: BN=32, BK=32, 128 threads (16x8), LDS.128 float4!
// TM=4 (BM=64) when M>=32; TM=2 (BM=32) when 9<=M<32.
template <int X_DT, int S_DT, bool SYM, int TM>
__global__ void w4_large_m_kernel(
    const void* __restrict__ x,
    const uint8_t* __restrict__ qweight_packed,
    const void* __restrict__ scales,
    const void* __restrict__ zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int M, int N, int K,
    int g, int g_shift, int n_g,
    int z_dtype, int b_dtype
) {
    constexpr int BM = 16 * TM;
    constexpr int BN = 32;
    constexpr int BK = 32;
    constexpr int SM_M_STRIDE = BM + 4; // 16B aligned for float4 LDS.128
    constexpr int SM_N_STRIDE = BN + 4;

    alignas(16) __shared__ float sx[BK][SM_M_STRIDE];
    alignas(16) __shared__ float sw[BK][SM_N_STRIDE];

    const int tid = threadIdx.x;   // 0..127
    const int tx  = tid & 15;      // 0..15 -> m block
    const int ty  = tid >> 4;      // 0..7  -> n block
    const int m0  = blockIdx.y * BM;
    const int n0  = blockIdx.x * BN;
    const int row_bytes = (K + 1) >> 1;

    float acc[TM][4];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int wn_local = tid >> 2;       // 0..31
    const int wk_local = (tid & 3) << 3; // 0, 8, 16, 24
    const int wn_glob  = n0 + wn_local;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load x[m0..m0+BM-1, k0..k0+31] -> sx[kl][ml]
        constexpr int X_ELEMS = BM * BK;
        #pragma unroll
        for (int idx = tid; idx < X_ELEMS; idx += 128) {
            int ml = idx >> 5;
            int kl = idx & 31;
            int mg = m0 + ml;
            int kg = k0 + kl;
            sx[kl][ml] = (mg < M && kg < K) ? ld_x<X_DT>(x, static_cast<int64_t>(mg) * K + kg) : 0.0f;
        }

        // Load & dequant W4[n0..n0+31, k0..k0+31] -> sw[kl][nl] (8 elems/thread)
        const int kg_base = k0 + wk_local;
        if (wn_glob < N && kg_base < K) {
            const uint8_t* w_row = qweight_packed + static_cast<int64_t>(wn_glob) * row_bytes;
            const int64_t sr = static_cast<int64_t>(wn_glob) * n_g;
            if (kg_base + 8 <= K && (kg_base & 1) == 0 && (fast_div(kg_base, g, g_shift) == fast_div(kg_base + 7, g, g_shift))) {
                const int gi = fast_div(kg_base, g, g_shift);
                const float sc = ld_scale<S_DT>(scales, sr + gi);
                const float zp = SYM ? 8.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                const uint8_t* bp = w_row + (kg_base >> 1);
                uint32_t pk = is_aligned(bp, 4)
                    ? __ldg(reinterpret_cast<const uint32_t*>(bp))
                    : (static_cast<uint32_t>(__ldg(bp)) | (static_cast<uint32_t>(__ldg(bp + 1)) << 8)
                       | (static_cast<uint32_t>(__ldg(bp + 2)) << 16) | (static_cast<uint32_t>(__ldg(bp + 3)) << 24));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float q = static_cast<float>((pk >> (i << 2)) & 0x0Fu);
                    sw[wk_local + i][wn_local] = (q - zp) * sc;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kg = kg_base + i;
                    float wv = 0.0f;
                    if (kg < K) {
                        int gi = fast_div(kg, g, g_shift);
                        float sc = ld_scale<S_DT>(scales, sr + gi);
                        float zp = SYM ? 8.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                        uint8_t byte = __ldg(w_row + (kg >> 1));
                        float q = static_cast<float>((byte >> ((kg & 1) << 2)) & 0x0F);
                        wv = (q - zp) * sc;
                    }
                    sw[wk_local + i][wn_local] = wv;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sw[wk_local + i][wn_local] = 0.0f;
        }

        __syncthreads();

        const int tm_base = tx * TM;
        const int tn_base = ty * 4;
        const int k_lim = (k0 + BK <= K) ? BK : (K - k0);
        if (k_lim == BK) {
            #pragma unroll
            for (int kl = 0; kl < BK; ++kl) {
                float4 wv = *reinterpret_cast<const float4*>(&sw[kl][tn_base]);
                if constexpr (TM == 4) {
                    float4 xv = *reinterpret_cast<const float4*>(&sx[kl][tm_base]);
                    acc[0][0] = fmaf(xv.x, wv.x, acc[0][0]); acc[0][1] = fmaf(xv.x, wv.y, acc[0][1]);
                    acc[0][2] = fmaf(xv.x, wv.z, acc[0][2]); acc[0][3] = fmaf(xv.x, wv.w, acc[0][3]);
                    acc[1][0] = fmaf(xv.y, wv.x, acc[1][0]); acc[1][1] = fmaf(xv.y, wv.y, acc[1][1]);
                    acc[1][2] = fmaf(xv.y, wv.z, acc[1][2]); acc[1][3] = fmaf(xv.y, wv.w, acc[1][3]);
                    acc[2][0] = fmaf(xv.z, wv.x, acc[2][0]); acc[2][1] = fmaf(xv.z, wv.y, acc[2][1]);
                    acc[2][2] = fmaf(xv.z, wv.z, acc[2][2]); acc[2][3] = fmaf(xv.z, wv.w, acc[2][3]);
                    acc[3][0] = fmaf(xv.w, wv.x, acc[3][0]); acc[3][1] = fmaf(xv.w, wv.y, acc[3][1]);
                    acc[3][2] = fmaf(xv.w, wv.z, acc[3][2]); acc[3][3] = fmaf(xv.w, wv.w, acc[3][3]);
                } else {
                    float2 xv = *reinterpret_cast<const float2*>(&sx[kl][tm_base]);
                    acc[0][0] = fmaf(xv.x, wv.x, acc[0][0]); acc[0][1] = fmaf(xv.x, wv.y, acc[0][1]);
                    acc[0][2] = fmaf(xv.x, wv.z, acc[0][2]); acc[0][3] = fmaf(xv.x, wv.w, acc[0][3]);
                    acc[1][0] = fmaf(xv.y, wv.x, acc[1][0]); acc[1][1] = fmaf(xv.y, wv.y, acc[1][1]);
                    acc[1][2] = fmaf(xv.y, wv.z, acc[1][2]); acc[1][3] = fmaf(xv.y, wv.w, acc[1][3]);
                }
            }
        } else {
            for (int kl = 0; kl < k_lim; ++kl) {
                float4 wv = *reinterpret_cast<const float4*>(&sw[kl][tn_base]);
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    float xv = sx[kl][tm_base + i];
                    acc[i][0] = fmaf(xv, wv.x, acc[i][0]);
                    acc[i][1] = fmaf(xv, wv.y, acc[i][1]);
                    acc[i][2] = fmaf(xv, wv.z, acc[i][2]);
                    acc[i][3] = fmaf(xv, wv.w, acc[i][3]);
                }
            }
        }

        __syncthreads();
    }

    const int n_base = n0 + ty * 4;
    float b[4] = {
        (n_base + 0 < N) ? ld_bias_rt(bias, n_base + 0, b_dtype) : 0.0f,
        (n_base + 1 < N) ? ld_bias_rt(bias, n_base + 1, b_dtype) : 0.0f,
        (n_base + 2 < N) ? ld_bias_rt(bias, n_base + 2, b_dtype) : 0.0f,
        (n_base + 3 < N) ? ld_bias_rt(bias, n_base + 3, b_dtype) : 0.0f
    };
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int mg = m0 + tx * TM + i;
        if (mg < M) {
            int64_t yb = static_cast<int64_t>(mg) * N + n_base;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (n_base + j < N) st_y<X_DT>(y, yb + j, acc[i][j] + b[j]);
            }
        }
    }
}

// ============================================================================
// 6. W8 Kernels (M==1 fast 4-row uint4, M_CAP=4/8, TM=4/2 TN=4 LDS.128 GEMM)
// ============================================================================
template <int X_DT, int S_DT, bool SYM>
__global__ void w8_m1_fast_kernel(
    const void* __restrict__ x,
    const int8_t* __restrict__ qweight,
    const void* __restrict__ scales,
    const void* __restrict__ zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int N, int K,
    int g, int g_shift, int n_g,
    int z_dtype, int b_dtype
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n0      = (blockIdx.x * 4 + warp_id) * 4;
    if (n0 >= N) return;

    const int n_chunks = K >> 4; // 16 int8s (16 bytes = uint4) per chunk
    const bool full4   = (n0 + 4 <= N);
    const bool x_aln   = is_aligned(x, 16);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (full4) {
        const uint4* w0 = reinterpret_cast<const uint4*>(qweight + static_cast<int64_t>(n0 + 0) * K);
        const uint4* w1 = reinterpret_cast<const uint4*>(qweight + static_cast<int64_t>(n0 + 1) * K);
        const uint4* w2 = reinterpret_cast<const uint4*>(qweight + static_cast<int64_t>(n0 + 2) * K);
        const uint4* w3 = reinterpret_cast<const uint4*>(qweight + static_cast<int64_t>(n0 + 3) * K);
        const int64_t s0 = static_cast<int64_t>(n0 + 0) * n_g;
        const int64_t s1 = static_cast<int64_t>(n0 + 1) * n_g;
        const int64_t s2 = static_cast<int64_t>(n0 + 2) * n_g;
        const int64_t s3 = static_cast<int64_t>(n0 + 3) * n_g;

        for (int ch = lane; ch < n_chunks; ch += 32) {
            const int j = ch << 4;
            const int gi = fast_div(j, g, g_shift);

            uint4 p0 = __ldg(w0 + ch);
            uint4 p1 = __ldg(w1 + ch);
            uint4 p2 = __ldg(w2 + ch);
            uint4 p3 = __ldg(w3 + ch);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float xsum = 0.0f;

            uint32_t w0a[4] = {p0.x, p0.y, p0.z, p0.w};
            uint32_t w1a[4] = {p1.x, p1.y, p1.z, p1.w};
            uint32_t w2a[4] = {p2.x, p2.y, p2.z, p2.w};
            uint32_t w3a[4] = {p3.x, p3.y, p3.z, p3.w};

            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float xv[4];
                if (x_aln) ld_x4<X_DT, true>(x, j + (w << 2), xv);
                else       ld_x4<X_DT, false>(x, j + (w << 2), xv);
                if constexpr (!SYM) xsum += (xv[0] + xv[1]) + (xv[2] + xv[3]);
                d0 += dot_x4_i8(xv, w0a[w]);
                d1 += dot_x4_i8(xv, w1a[w]);
                d2 += dot_x4_i8(xv, w2a[w]);
                d3 += dot_x4_i8(xv, w3a[w]);
            }

            float sc0 = ld_scale<S_DT>(scales, s0 + gi);
            float sc1 = ld_scale<S_DT>(scales, s1 + gi);
            float sc2 = ld_scale<S_DT>(scales, s2 + gi);
            float sc3 = ld_scale<S_DT>(scales, s3 + gi);
            if constexpr (SYM) {
                acc0 = fmaf(d0, sc0, acc0);
                acc1 = fmaf(d1, sc1, acc1);
                acc2 = fmaf(d2, sc2, acc2);
                acc3 = fmaf(d3, sc3, acc3);
            } else {
                float z0 = ld_zero_rt(zeros, s0 + gi, z_dtype);
                float z1 = ld_zero_rt(zeros, s1 + gi, z_dtype);
                float z2 = ld_zero_rt(zeros, s2 + gi, z_dtype);
                float z3 = ld_zero_rt(zeros, s3 + gi, z_dtype);
                acc0 = fmaf(fmaf(-z0, xsum, d0), sc0, acc0);
                acc1 = fmaf(fmaf(-z1, xsum, d1), sc1, acc1);
                acc2 = fmaf(fmaf(-z2, xsum, d2), sc2, acc2);
                acc3 = fmaf(fmaf(-z3, xsum, d3), sc3, acc3);
            }
        }

        const int j_tail = n_chunks << 4;
        if (j_tail + lane < K) {
            int j = j_tail + lane;
            int gi = fast_div(j, g, g_shift);
            float xv = ld_x<X_DT>(x, j);
            float q0 = static_cast<float>(__ldg(qweight + static_cast<int64_t>(n0 + 0) * K + j));
            float q1 = static_cast<float>(__ldg(qweight + static_cast<int64_t>(n0 + 1) * K + j));
            float q2 = static_cast<float>(__ldg(qweight + static_cast<int64_t>(n0 + 2) * K + j));
            float q3 = static_cast<float>(__ldg(qweight + static_cast<int64_t>(n0 + 3) * K + j));
            float z0 = SYM ? 0.0f : ld_zero_rt(zeros, s0 + gi, z_dtype);
            float z1 = SYM ? 0.0f : ld_zero_rt(zeros, s1 + gi, z_dtype);
            float z2 = SYM ? 0.0f : ld_zero_rt(zeros, s2 + gi, z_dtype);
            float z3 = SYM ? 0.0f : ld_zero_rt(zeros, s3 + gi, z_dtype);
            acc0 = fmaf(xv, (q0 - z0) * ld_scale<S_DT>(scales, s0 + gi), acc0);
            acc1 = fmaf(xv, (q1 - z1) * ld_scale<S_DT>(scales, s1 + gi), acc1);
            acc2 = fmaf(xv, (q2 - z2) * ld_scale<S_DT>(scales, s2 + gi), acc2);
            acc3 = fmaf(xv, (q3 - z3) * ld_scale<S_DT>(scales, s3 + gi), acc3);
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) {
            st_y<X_DT>(y, n0 + 0, acc0 + ld_bias_rt(bias, n0 + 0, b_dtype));
            st_y<X_DT>(y, n0 + 1, acc1 + ld_bias_rt(bias, n0 + 1, b_dtype));
            st_y<X_DT>(y, n0 + 2, acc2 + ld_bias_rt(bias, n0 + 2, b_dtype));
            st_y<X_DT>(y, n0 + 3, acc3 + ld_bias_rt(bias, n0 + 3, b_dtype));
        }
    } else {
        const int nrows = N - n0;
        for (int r = 0; r < nrows; ++r) {
            const int n = n0 + r;
            const int8_t* w_row = qweight + static_cast<int64_t>(n) * K;
            const int64_t sr = static_cast<int64_t>(n) * n_g;
            float acc = 0.0f;
            for (int j = lane; j < K; j += 32) {
                int gi = fast_div(j, g, g_shift);
                float q = static_cast<float>(__ldg(w_row + j));
                float z = SYM ? 0.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                acc = fmaf(ld_x<X_DT>(x, j), (q - z) * ld_scale<S_DT>(scales, sr + gi), acc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) st_y<X_DT>(y, n, acc + ld_bias_rt(bias, n, b_dtype));
        }
    }
}

template <int X_DT, int S_DT, bool SYM, int M_CAP>
__global__ void w8_small_m_kernel(
    const void* __restrict__ x,
    const int8_t* __restrict__ qweight,
    const void* __restrict__ scales,
    const void* __restrict__ zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int M, int N, int K,
    int g, int g_shift, int n_g,
    int z_dtype, int b_dtype
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n       = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    const int8_t* w_row = qweight + static_cast<int64_t>(n) * K;
    const int64_t sr = static_cast<int64_t>(n) * n_g;

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    if (g >= 4 && (g & 3) == 0 && is_aligned(w_row, 4)) {
        const int n_ch = K >> 2;
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row);
        for (int ch = lane; ch < n_ch; ch += 32) {
            const int j = ch << 2;
            const int gi = fast_div(j, g, g_shift);
            const float sc = ld_scale<S_DT>(scales, sr + gi);
            const float zp = SYM ? 0.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
            const uint32_t pk = __ldg(w32 + ch);
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_CAP == 1 || m < M) {
                    const int64_t row_off = static_cast<int64_t>(m) * K;
                    float xv[4];
                    if constexpr (X_DT == KIRI_DT_F32)      ld_x4<X_DT>(static_cast<const float*>(x) + row_off, j, xv);
                    else if constexpr (X_DT == KIRI_DT_F16) ld_x4<X_DT>(static_cast<const __half*>(x) + row_off, j, xv);
                    else                                    ld_x4<X_DT>(static_cast<const uint16_t*>(x) + row_off, j, xv);
                    float d = dot_x4_i8(xv, pk);
                    if constexpr (SYM) {
                        acc[m] = fmaf(d, sc, acc[m]);
                    } else {
                        float xs = (xv[0] + xv[1]) + (xv[2] + xv[3]);
                        acc[m] = fmaf(fmaf(-zp, xs, d), sc, acc[m]);
                    }
                }
            }
        }
        const int j_tail = n_ch << 2;
        for (int j = j_tail + lane; j < K; j += 32) {
            const int gi = fast_div(j, g, g_shift);
            const float sc = ld_scale<S_DT>(scales, sr + gi);
            const float q = static_cast<float>(__ldg(w_row + j));
            const float w_val = SYM ? (q * sc) : ((q - ld_zero_rt(zeros, sr + gi, z_dtype)) * sc);
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_CAP == 1 || m < M) acc[m] = fmaf(ld_x<X_DT>(x, static_cast<int64_t>(m) * K + j), w_val, acc[m]);
            }
        }
    } else {
        for (int j = lane; j < K; j += 32) {
            const int gi = fast_div(j, g, g_shift);
            const float sc = ld_scale<S_DT>(scales, sr + gi);
            const float q = static_cast<float>(__ldg(w_row + j));
            const float w_val = SYM ? (q * sc) : ((q - ld_zero_rt(zeros, sr + gi, z_dtype)) * sc);
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_CAP == 1 || m < M) acc[m] = fmaf(ld_x<X_DT>(x, static_cast<int64_t>(m) * K + j), w_val, acc[m]);
            }
        }
    }

    const float b_val = ld_bias_rt(bias, n, b_dtype);
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_CAP == 1 || m < M) {
            float total = warp_reduce_sum(acc[m]);
            if (lane == 0) st_y<X_DT>(y, static_cast<int64_t>(m) * N + n, total + b_val);
        }
    }
}

template <int X_DT, int S_DT, bool SYM, int TM>
__global__ void w8_large_m_kernel(
    const void* __restrict__ x,
    const int8_t* __restrict__ qweight,
    const void* __restrict__ scales,
    const void* __restrict__ zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int M, int N, int K,
    int g, int g_shift, int n_g,
    int z_dtype, int b_dtype
) {
    constexpr int BM = 16 * TM;
    constexpr int BN = 32;
    constexpr int BK = 32;
    constexpr int SM_M_STRIDE = BM + 4;
    constexpr int SM_N_STRIDE = BN + 4;

    alignas(16) __shared__ float sx[BK][SM_M_STRIDE];
    alignas(16) __shared__ float sw[BK][SM_N_STRIDE];

    const int tid = threadIdx.x;
    const int tx  = tid & 15;
    const int ty  = tid >> 4;
    const int m0  = blockIdx.y * BM;
    const int n0  = blockIdx.x * BN;

    float acc[TM][4];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int wn_local = tid >> 2;
    const int wk_local = (tid & 3) << 3;
    const int wn_glob  = n0 + wn_local;

    for (int k0 = 0; k0 < K; k0 += BK) {
        constexpr int X_ELEMS = BM * BK;
        #pragma unroll
        for (int idx = tid; idx < X_ELEMS; idx += 128) {
            int ml = idx >> 5;
            int kl = idx & 31;
            int mg = m0 + ml;
            int kg = k0 + kl;
            sx[kl][ml] = (mg < M && kg < K) ? ld_x<X_DT>(x, static_cast<int64_t>(mg) * K + kg) : 0.0f;
        }

        const int kg_base = k0 + wk_local;
        if (wn_glob < N && kg_base < K) {
            const int8_t* w_row = qweight + static_cast<int64_t>(wn_glob) * K;
            const int64_t sr = static_cast<int64_t>(wn_glob) * n_g;
            if (kg_base + 8 <= K && (fast_div(kg_base, g, g_shift) == fast_div(kg_base + 7, g, g_shift))) {
                const int gi = fast_div(kg_base, g, g_shift);
                const float sc = ld_scale<S_DT>(scales, sr + gi);
                const float zp = SYM ? 0.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                const int8_t* wp = w_row + kg_base;
                if (is_aligned(wp, 8)) {
                    int2 raw = __ldg(reinterpret_cast<const int2*>(wp));
                    const int8_t* q8 = reinterpret_cast<const int8_t*>(&raw);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sw[wk_local + i][wn_local] = (static_cast<float>(q8[i]) - zp) * sc;
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sw[wk_local + i][wn_local] = (static_cast<float>(__ldg(wp + i)) - zp) * sc;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kg = kg_base + i;
                    float wv = 0.0f;
                    if (kg < K) {
                        int gi = fast_div(kg, g, g_shift);
                        float sc = ld_scale<S_DT>(scales, sr + gi);
                        float zp = SYM ? 0.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                        wv = (static_cast<float>(__ldg(w_row + kg)) - zp) * sc;
                    }
                    sw[wk_local + i][wn_local] = wv;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sw[wk_local + i][wn_local] = 0.0f;
        }

        __syncthreads();

        const int tm_base = tx * TM;
        const int tn_base = ty * 4;
        const int k_lim = (k0 + BK <= K) ? BK : (K - k0);
        if (k_lim == BK) {
            #pragma unroll
            for (int kl = 0; kl < BK; ++kl) {
                float4 wv = *reinterpret_cast<const float4*>(&sw[kl][tn_base]);
                if constexpr (TM == 4) {
                    float4 xv = *reinterpret_cast<const float4*>(&sx[kl][tm_base]);
                    acc[0][0] = fmaf(xv.x, wv.x, acc[0][0]); acc[0][1] = fmaf(xv.x, wv.y, acc[0][1]);
                    acc[0][2] = fmaf(xv.x, wv.z, acc[0][2]); acc[0][3] = fmaf(xv.x, wv.w, acc[0][3]);
                    acc[1][0] = fmaf(xv.y, wv.x, acc[1][0]); acc[1][1] = fmaf(xv.y, wv.y, acc[1][1]);
                    acc[1][2] = fmaf(xv.y, wv.z, acc[1][2]); acc[1][3] = fmaf(xv.y, wv.w, acc[1][3]);
                    acc[2][0] = fmaf(xv.z, wv.x, acc[2][0]); acc[2][1] = fmaf(xv.z, wv.y, acc[2][1]);
                    acc[2][2] = fmaf(xv.z, wv.z, acc[2][2]); acc[2][3] = fmaf(xv.z, wv.w, acc[2][3]);
                    acc[3][0] = fmaf(xv.w, wv.x, acc[3][0]); acc[3][1] = fmaf(xv.w, wv.y, acc[3][1]);
                    acc[3][2] = fmaf(xv.w, wv.z, acc[3][2]); acc[3][3] = fmaf(xv.w, wv.w, acc[3][3]);
                } else {
                    float2 xv = *reinterpret_cast<const float2*>(&sx[kl][tm_base]);
                    acc[0][0] = fmaf(xv.x, wv.x, acc[0][0]); acc[0][1] = fmaf(xv.x, wv.y, acc[0][1]);
                    acc[0][2] = fmaf(xv.x, wv.z, acc[0][2]); acc[0][3] = fmaf(xv.x, wv.w, acc[0][3]);
                    acc[1][0] = fmaf(xv.y, wv.x, acc[1][0]); acc[1][1] = fmaf(xv.y, wv.y, acc[1][1]);
                    acc[1][2] = fmaf(xv.y, wv.z, acc[1][2]); acc[1][3] = fmaf(xv.y, wv.w, acc[1][3]);
                }
            }
        } else {
            for (int kl = 0; kl < k_lim; ++kl) {
                float4 wv = *reinterpret_cast<const float4*>(&sw[kl][tn_base]);
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    float xv = sx[kl][tm_base + i];
                    acc[i][0] = fmaf(xv, wv.x, acc[i][0]);
                    acc[i][1] = fmaf(xv, wv.y, acc[i][1]);
                    acc[i][2] = fmaf(xv, wv.z, acc[i][2]);
                    acc[i][3] = fmaf(xv, wv.w, acc[i][3]);
                }
            }
        }

        __syncthreads();
    }

    const int n_base = n0 + ty * 4;
    float b[4] = {
        (n_base + 0 < N) ? ld_bias_rt(bias, n_base + 0, b_dtype) : 0.0f,
        (n_base + 1 < N) ? ld_bias_rt(bias, n_base + 1, b_dtype) : 0.0f,
        (n_base + 2 < N) ? ld_bias_rt(bias, n_base + 2, b_dtype) : 0.0f,
        (n_base + 3 < N) ? ld_bias_rt(bias, n_base + 3, b_dtype) : 0.0f
    };
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int mg = m0 + tx * TM + i;
        if (mg < M) {
            int64_t yb = static_cast<int64_t>(mg) * N + n_base;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (n_base + j < N) st_y<X_DT>(y, yb + j, acc[i][j] + b[j]);
            }
        }
    }
}

// ============================================================================
// 7. E8 Kernels (ZERO-LUT ALU for ALL k in {3,4,5,6}!)
//    - e8_m1_fast_kernel: ROWS_PER_WARP=4, all 32 lanes active, 4x x reuse!
//    - e8_small_m_kernel: M_CAP=4 or M_CAP=8, zero register spilling!
//    - e8_large_m_kernel: TM=4/2, TN=4, BK=32 (128 threads = EXACTLY 1 block/thread!)
// ============================================================================
template <int K_LEVEL, int X_DT, int S_DT>
__global__ void e8_m1_fast_kernel(
    const void* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scales,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int N, int K,
    int B, int row_bytes,
    int gb, int gb_shift, int n_g,
    int b_dtype
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n0      = (blockIdx.x * 4 + warp_id) * 4;
    if (n0 >= N) return;

    const bool full4 = (n0 + 4 <= N);
    const bool x_aln = is_aligned(x, 16);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (full4) {
        const uint8_t* r0 = codes + static_cast<int64_t>(n0 + 0) * row_bytes;
        const uint8_t* r1 = codes + static_cast<int64_t>(n0 + 1) * row_bytes;
        const uint8_t* r2 = codes + static_cast<int64_t>(n0 + 2) * row_bytes;
        const uint8_t* r3 = codes + static_cast<int64_t>(n0 + 3) * row_bytes;
        const int64_t s0 = static_cast<int64_t>(n0 + 0) * n_g;
        const int64_t s1 = static_cast<int64_t>(n0 + 1) * n_g;
        const int64_t s2 = static_cast<int64_t>(n0 + 2) * n_g;
        const int64_t s3 = static_cast<int64_t>(n0 + 3) * n_g;

        for (int b = lane; b < B; b += 32) {
            const int j0 = b << 3;
            const int gi = fast_div(b, gb, gb_shift);

            float xv[8];
            if (j0 + 8 <= K) {
                if (x_aln) ld_x8<X_DT, true>(x, j0, xv);
                else       ld_x8<X_DT, false>(x, j0, xv);
            } else {
                int rem = K - j0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) xv[i] = (i < rem) ? ld_x<X_DT>(x, j0 + i) : 0.0f;
            }

            float u4[8];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* rp = (r == 0) ? r0 : (r == 1) ? r1 : (r == 2) ? r2 : r3;
                const int64_t sr  = (r == 0) ? s0 : (r == 1) ? s1 : (r == 2) ? s2 : s3;
                uint32_t code = unpack_e8_code<K_LEVEL>(rp, b);
                decode_e8_u4<K_LEVEL>(code, u4);
                float d = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) d = fmaf(xv[i], u4[i], d);
                float s_eff = 0.25f * ld_scale<S_DT>(scales, sr + gi);
                if (r == 0)      acc0 = fmaf(d, s_eff, acc0);
                else if (r == 1) acc1 = fmaf(d, s_eff, acc1);
                else if (r == 2) acc2 = fmaf(d, s_eff, acc2);
                else             acc3 = fmaf(d, s_eff, acc3);
            }
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) {
            st_y<X_DT>(y, n0 + 0, acc0 + ld_bias_rt(bias, n0 + 0, b_dtype));
            st_y<X_DT>(y, n0 + 1, acc1 + ld_bias_rt(bias, n0 + 1, b_dtype));
            st_y<X_DT>(y, n0 + 2, acc2 + ld_bias_rt(bias, n0 + 2, b_dtype));
            st_y<X_DT>(y, n0 + 3, acc3 + ld_bias_rt(bias, n0 + 3, b_dtype));
        }
    } else {
        const int nrows = N - n0;
        for (int r = 0; r < nrows; ++r) {
            const int n = n0 + r;
            const uint8_t* rp = codes + static_cast<int64_t>(n) * row_bytes;
            const int64_t sr = static_cast<int64_t>(n) * n_g;
            float acc = 0.0f;
            for (int b = lane; b < B; b += 32) {
                const int j0 = b << 3;
                const int gi = fast_div(b, gb, gb_shift);
                uint32_t code = unpack_e8_code<K_LEVEL>(rp, b);
                float u4[8];
                decode_e8_u4<K_LEVEL>(code, u4);
                float d = 0.0f;
                if (j0 + 8 <= K) {
                    float xv[8];
                    ld_x8<X_DT>(x, j0, xv);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d = fmaf(xv[i], u4[i], d);
                } else {
                    int rem = K - j0;
                    for (int i = 0; i < rem; ++i) d = fmaf(ld_x<X_DT>(x, j0 + i), u4[i], d);
                }
                acc = fmaf(d, 0.25f * ld_scale<S_DT>(scales, sr + gi), acc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) st_y<X_DT>(y, n, acc + ld_bias_rt(bias, n, b_dtype));
        }
    }
}

template <int K_LEVEL, int X_DT, int S_DT, int M_CAP>
__global__ void e8_small_m_kernel(
    const void* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scales,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int M, int N, int K,
    int B, int row_bytes,
    int gb, int gb_shift, int n_g,
    int b_dtype
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n       = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    const uint8_t* row_codes = codes + static_cast<int64_t>(n) * row_bytes;
    const int64_t sr = static_cast<int64_t>(n) * n_g;

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    // All 32 lanes active across blocks (no half-idle warps at group_blocks=16!)
    for (int b = lane; b < B; b += 32) {
        const float s_eff = 0.25f * ld_scale<S_DT>(scales, sr + fast_div(b, gb, gb_shift));
        uint32_t code = unpack_e8_code<K_LEVEL>(row_codes, b);
        float u4[8];
        decode_e8_u4<K_LEVEL>(code, u4);
        const int j0 = b << 3;

        if (j0 + 8 <= K) {
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_CAP == 1 || m < M) {
                    const int64_t row_off = static_cast<int64_t>(m) * K;
                    float xv[8];
                    if constexpr (X_DT == KIRI_DT_F32)      ld_x8<X_DT>(static_cast<const float*>(x) + row_off, j0, xv);
                    else if constexpr (X_DT == KIRI_DT_F16) ld_x8<X_DT>(static_cast<const __half*>(x) + row_off, j0, xv);
                    else                                    ld_x8<X_DT>(static_cast<const uint16_t*>(x) + row_off, j0, xv);
                    float bd = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) bd = fmaf(xv[i], u4[i], bd);
                    acc[m] = fmaf(bd, s_eff, acc[m]);
                }
            }
        } else {
            const int rem = K - j0;
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (M_CAP == 1 || m < M) {
                    const int64_t row_off = static_cast<int64_t>(m) * K + j0;
                    float bd = 0.0f;
                    for (int i = 0; i < rem; ++i) bd = fmaf(ld_x<X_DT>(x, row_off + i), u4[i], bd);
                    acc[m] = fmaf(bd, s_eff, acc[m]);
                }
            }
        }
    }

    const float b_val = ld_bias_rt(bias, n, b_dtype);
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (M_CAP == 1 || m < M) {
            float total = warp_reduce_sum(acc[m]);
            if (lane == 0) st_y<X_DT>(y, static_cast<int64_t>(m) * N + n, total + b_val);
        }
    }
}

// Large-M E8 GEMM: BN=32, BK=32 (4 E8 blocks), 128 threads = EXACTLY 1 E8 block/thread!
// TM=4 (BM=64) for M>=32; TM=2 (BM=32) for 9<=M<32.
template <int K_LEVEL, int X_DT, int S_DT, int TM>
__global__ void e8_large_m_kernel(
    const void* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scales,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int M, int N, int K,
    int B, int row_bytes,
    int gb, int gb_shift, int n_g,
    int b_dtype
) {
    constexpr int BM = 16 * TM;
    constexpr int BN = 32;
    constexpr int BK = 32;
    constexpr int SM_M_STRIDE = BM + 4;
    constexpr int SM_N_STRIDE = BN + 4;

    alignas(16) __shared__ float sx[BK][SM_M_STRIDE];
    alignas(16) __shared__ float sw[BK][SM_N_STRIDE];

    const int tid = threadIdx.x;   // 0..127
    const int tx  = tid & 15;
    const int ty  = tid >> 4;
    const int m0  = blockIdx.y * BM;
    const int n0  = blockIdx.x * BN;

    float acc[TM][4];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const int wn_local = tid >> 2;       // 0..31
    const int b_local  = tid & 3;        // 0..3
    const int wk_local = b_local << 3;   // 0, 8, 16, 24
    const int wn_glob  = n0 + wn_local;

    for (int k0 = 0; k0 < K; k0 += BK) {
        constexpr int X_ELEMS = BM * BK;
        #pragma unroll
        for (int idx = tid; idx < X_ELEMS; idx += 128) {
            int ml = idx >> 5;
            int kl = idx & 31;
            int mg = m0 + ml;
            int kg = k0 + kl;
            sx[kl][ml] = (mg < M && kg < K) ? ld_x<X_DT>(x, static_cast<int64_t>(mg) * K + kg) : 0.0f;
        }

        // 128 threads decode EXACTLY 128 E8 blocks (32 rows x 4 blocks) -> 0 redundant decode!
        const int b_glob = (k0 >> 3) + b_local;
        if (wn_glob < N && b_glob < B) {
            const uint8_t* row_codes = codes + static_cast<int64_t>(wn_glob) * row_bytes;
            const float s_eff = 0.25f * ld_scale<S_DT>(
                scales, static_cast<int64_t>(wn_glob) * n_g + fast_div(b_glob, gb, gb_shift)
            );
            uint32_t code = unpack_e8_code<K_LEVEL>(row_codes, b_glob);
            float u4[8];
            decode_e8_u4<K_LEVEL>(code, u4);
            const int j0 = b_glob << 3;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sw[wk_local + i][wn_local] = (j0 + i < K) ? (u4[i] * s_eff) : 0.0f;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sw[wk_local + i][wn_local] = 0.0f;
        }

        __syncthreads();

        const int tm_base = tx * TM;
        const int tn_base = ty * 4;
        const int k_lim = (k0 + BK <= K) ? BK : (K - k0);
        if (k_lim == BK) {
            #pragma unroll
            for (int kl = 0; kl < BK; ++kl) {
                float4 wv = *reinterpret_cast<const float4*>(&sw[kl][tn_base]);
                if constexpr (TM == 4) {
                    float4 xv = *reinterpret_cast<const float4*>(&sx[kl][tm_base]);
                    acc[0][0] = fmaf(xv.x, wv.x, acc[0][0]); acc[0][1] = fmaf(xv.x, wv.y, acc[0][1]);
                    acc[0][2] = fmaf(xv.x, wv.z, acc[0][2]); acc[0][3] = fmaf(xv.x, wv.w, acc[0][3]);
                    acc[1][0] = fmaf(xv.y, wv.x, acc[1][0]); acc[1][1] = fmaf(xv.y, wv.y, acc[1][1]);
                    acc[1][2] = fmaf(xv.y, wv.z, acc[1][2]); acc[1][3] = fmaf(xv.y, wv.w, acc[1][3]);
                    acc[2][0] = fmaf(xv.z, wv.x, acc[2][0]); acc[2][1] = fmaf(xv.z, wv.y, acc[2][1]);
                    acc[2][2] = fmaf(xv.z, wv.z, acc[2][2]); acc[2][3] = fmaf(xv.z, wv.w, acc[2][3]);
                    acc[3][0] = fmaf(xv.w, wv.x, acc[3][0]); acc[3][1] = fmaf(xv.w, wv.y, acc[3][1]);
                    acc[3][2] = fmaf(xv.w, wv.z, acc[3][2]); acc[3][3] = fmaf(xv.w, wv.w, acc[3][3]);
                } else {
                    float2 xv = *reinterpret_cast<const float2*>(&sx[kl][tm_base]);
                    acc[0][0] = fmaf(xv.x, wv.x, acc[0][0]); acc[0][1] = fmaf(xv.x, wv.y, acc[0][1]);
                    acc[0][2] = fmaf(xv.x, wv.z, acc[0][2]); acc[0][3] = fmaf(xv.x, wv.w, acc[0][3]);
                    acc[1][0] = fmaf(xv.y, wv.x, acc[1][0]); acc[1][1] = fmaf(xv.y, wv.y, acc[1][1]);
                    acc[1][2] = fmaf(xv.y, wv.z, acc[1][2]); acc[1][3] = fmaf(xv.y, wv.w, acc[1][3]);
                }
            }
        } else {
            for (int kl = 0; kl < k_lim; ++kl) {
                float4 wv = *reinterpret_cast<const float4*>(&sw[kl][tn_base]);
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    float xv = sx[kl][tm_base + i];
                    acc[i][0] = fmaf(xv, wv.x, acc[i][0]);
                    acc[i][1] = fmaf(xv, wv.y, acc[i][1]);
                    acc[i][2] = fmaf(xv, wv.z, acc[i][2]);
                    acc[i][3] = fmaf(xv, wv.w, acc[i][3]);
                }
            }
        }

        __syncthreads();
    }

    const int n_base = n0 + ty * 4;
    float b[4] = {
        (n_base + 0 < N) ? ld_bias_rt(bias, n_base + 0, b_dtype) : 0.0f,
        (n_base + 1 < N) ? ld_bias_rt(bias, n_base + 1, b_dtype) : 0.0f,
        (n_base + 2 < N) ? ld_bias_rt(bias, n_base + 2, b_dtype) : 0.0f,
        (n_base + 3 < N) ? ld_bias_rt(bias, n_base + 3, b_dtype) : 0.0f
    };
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int mg = m0 + tx * TM + i;
        if (mg < M) {
            int64_t yb = static_cast<int64_t>(mg) * N + n_base;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (n_base + j < N) st_y<X_DT>(y, yb + j, acc[i][j] + b[j]);
            }
        }
    }
}

template <int X_DT>
__global__ void zero_or_bias_kernel(
    const void* __restrict__ bias, void* __restrict__ y,
    int M, int N, int b_dtype
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(M) * N;
    if (idx >= total) return;
    st_y<X_DT>(y, idx, ld_bias_rt(bias, static_cast<int>(idx % N), b_dtype));
}

// ============================================================================
// 7b. SM 7.5+ FP16 WMMA Tensor Core Fused GEMM Kernels (16x16x16, BM=32, BN=32, BK=16)
//     Uses __CUDA_ARCH__ guard INSIDE each kernel body so host & SM<75 compile cleanly.
// ============================================================================
template <int X_DT, int S_DT, bool SYM>
__global__ void w4_wmma_kernel(
    const void* __restrict__ x,
    const uint8_t* __restrict__ qweight_packed,
    const void* __restrict__ scales,
    const void* __restrict__ zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int M, int N, int K,
    int g, int g_shift, int n_g,
    int z_dtype, int b_dtype
) {
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int m0  = blockIdx.y * 32;
    const int n0  = blockIdx.x * 32;
    const int row_bytes = (K + 1) >> 1;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    namespace wmma = nvcuda::wmma;
    alignas(16) __shared__ __half sx[32][24]; // [ml][kl], ldm = 24
    alignas(16) __shared__ __half sw[32][24]; // [nl][kl], ldm = 24 (loaded col_major as matrix_b)
    alignas(16) __shared__ float  sc[32][36]; // [ml][nl], ldm = 36

    const int wid = tid >> 5;
    const int wr  = wid >> 1; // 0..1
    const int wc  = wid & 1;  // 0..1

    const int wn_local = tid >> 2;       // 0..31
    const int wk_local = (tid & 3) << 2; // 0, 4, 8, 12
    const int wn_glob  = n0 + wn_local;
    const __half hzero = __float2half_rn(0.0f);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k0 = 0; k0 < K; k0 += 16) {
        // Load X[m0..m0+31, k0..k0+15] -> sx[ml][kl]
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int ml = idx >> 4;
            const int kl = idx & 15;
            const int mg = m0 + ml;
            const int kg = k0 + kl;
            if (mg < M && kg < K) {
                if constexpr (X_DT == KIRI_DT_F16) {
                    sx[ml][kl] = __ldg(static_cast<const __half*>(x) + static_cast<int64_t>(mg) * K + kg);
                } else {
                    sx[ml][kl] = __float2half_rn(ld_x<X_DT>(x, static_cast<int64_t>(mg) * K + kg));
                }
            } else {
                sx[ml][kl] = hzero;
            }
        }

        // Load & dequant W4[n0..n0+31, k0..k0+15] -> sw[nl][kl] (4 elems/thread)
        const int kg_base = k0 + wk_local;
        if (wn_glob < N && kg_base < K) {
            const uint8_t* w_row = qweight_packed + static_cast<int64_t>(wn_glob) * row_bytes;
            const int64_t sr = static_cast<int64_t>(wn_glob) * n_g;
            if (kg_base + 4 <= K && (kg_base & 1) == 0 && (fast_div(kg_base, g, g_shift) == fast_div(kg_base + 3, g, g_shift))) {
                const int gi = fast_div(kg_base, g, g_shift);
                const float sc_v = ld_scale<S_DT>(scales, sr + gi);
                const float zp_v = SYM ? 8.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                const uint8_t* bp = w_row + (kg_base >> 1);
                uint32_t pk = is_aligned(bp, 2)
                    ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(bp)))
                    : (static_cast<uint32_t>(__ldg(bp)) | (static_cast<uint32_t>(__ldg(bp + 1)) << 8));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float q = static_cast<float>((pk >> (i << 2)) & 0x0Fu);
                    sw[wn_local][wk_local + i] = __float2half_rn((q - zp_v) * sc_v);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kg = kg_base + i;
                    __half hv = hzero;
                    if (kg < K) {
                        const int gi = fast_div(kg, g, g_shift);
                        const float sc_v = ld_scale<S_DT>(scales, sr + gi);
                        const float zp_v = SYM ? 8.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                        const uint8_t byte = __ldg(w_row + (kg >> 1));
                        const float q = static_cast<float>((byte >> ((kg & 1) << 2)) & 0x0F);
                        hv = __float2half_rn((q - zp_v) * sc_v);
                    }
                    sw[wn_local][wk_local + i] = hv;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sw[wn_local][wk_local + i] = hzero;
        }

        __syncthreads();

        wmma::load_matrix_sync(a_frag, &sx[wr * 16][0], 24);
        wmma::load_matrix_sync(b_frag, &sw[wc * 16][0], 24);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(&sc[wr * 16][wc * 16], c_frag, 36, wmma::mem_row_major);
    __syncthreads();

    const int nl = tid & 31;
    const int ng = n0 + nl;
    float bv = 0.0f;
    if (bias != nullptr && ng < N) {
        bv = ld_bias_rt(bias, ng, b_dtype);
    }
    #pragma unroll
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int ml = idx >> 5;
        const int mg = m0 + ml;
        if (mg < M && ng < N) {
            st_y<X_DT>(y, static_cast<int64_t>(mg) * N + ng, sc[ml][nl] + bv);
        }
    }
#else
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int mg = m0 + (idx >> 5);
        const int ng = n0 + (idx & 31);
        if (mg < M && ng < N) {
            const uint8_t* w_row = qweight_packed + static_cast<int64_t>(ng) * row_bytes;
            const int64_t sr = static_cast<int64_t>(ng) * n_g;
            const int64_t x_off = static_cast<int64_t>(mg) * K;
            float acc = 0.0f;
            for (int kg = 0; kg < K; ++kg) {
                const int gi = fast_div(kg, g, g_shift);
                const float sc_v = ld_scale<S_DT>(scales, sr + gi);
                const float zp_v = SYM ? 8.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                const uint8_t byte = __ldg(w_row + (kg >> 1));
                const float q = static_cast<float>((byte >> ((kg & 1) << 2)) & 0x0F);
                acc = fmaf(ld_x<X_DT>(x, x_off + kg), (q - zp_v) * sc_v, acc);
            }
            st_y<X_DT>(y, static_cast<int64_t>(mg) * N + ng, acc + ld_bias_rt(bias, ng, b_dtype));
        }
    }
#endif
}

template <int X_DT, int S_DT, bool SYM>
__global__ void w8_wmma_kernel(
    const void* __restrict__ x,
    const int8_t* __restrict__ qweight,
    const void* __restrict__ scales,
    const void* __restrict__ zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int M, int N, int K,
    int g, int g_shift, int n_g,
    int z_dtype, int b_dtype
) {
    const int tid = threadIdx.x;
    const int m0  = blockIdx.y * 32;
    const int n0  = blockIdx.x * 32;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    namespace wmma = nvcuda::wmma;
    alignas(16) __shared__ __half sx[32][24];
    alignas(16) __shared__ __half sw[32][24];
    alignas(16) __shared__ float  sc[32][36];

    const int wid = tid >> 5;
    const int wr  = wid >> 1;
    const int wc  = wid & 1;

    const int wn_local = tid >> 2;
    const int wk_local = (tid & 3) << 2;
    const int wn_glob  = n0 + wn_local;
    const __half hzero = __float2half_rn(0.0f);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int ml = idx >> 4;
            const int kl = idx & 15;
            const int mg = m0 + ml;
            const int kg = k0 + kl;
            if (mg < M && kg < K) {
                if constexpr (X_DT == KIRI_DT_F16) {
                    sx[ml][kl] = __ldg(static_cast<const __half*>(x) + static_cast<int64_t>(mg) * K + kg);
                } else {
                    sx[ml][kl] = __float2half_rn(ld_x<X_DT>(x, static_cast<int64_t>(mg) * K + kg));
                }
            } else {
                sx[ml][kl] = hzero;
            }
        }

        const int kg_base = k0 + wk_local;
        if (wn_glob < N && kg_base < K) {
            const int8_t* w_row = qweight + static_cast<int64_t>(wn_glob) * K;
            const int64_t sr = static_cast<int64_t>(wn_glob) * n_g;
            if (kg_base + 4 <= K && (fast_div(kg_base, g, g_shift) == fast_div(kg_base + 3, g, g_shift))) {
                const int gi = fast_div(kg_base, g, g_shift);
                const float sc_v = ld_scale<S_DT>(scales, sr + gi);
                const float zp_v = SYM ? 0.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                const int8_t* wp = w_row + kg_base;
                if (is_aligned(wp, 4)) {
                    uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(wp));
                    char4 q4 = *reinterpret_cast<const char4*>(&raw);
                    sw[wn_local][wk_local + 0] = __float2half_rn((static_cast<float>(q4.x) - zp_v) * sc_v);
                    sw[wn_local][wk_local + 1] = __float2half_rn((static_cast<float>(q4.y) - zp_v) * sc_v);
                    sw[wn_local][wk_local + 2] = __float2half_rn((static_cast<float>(q4.z) - zp_v) * sc_v);
                    sw[wn_local][wk_local + 3] = __float2half_rn((static_cast<float>(q4.w) - zp_v) * sc_v);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sw[wn_local][wk_local + i] = __float2half_rn((static_cast<float>(__ldg(wp + i)) - zp_v) * sc_v);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int kg = kg_base + i;
                    __half hv = hzero;
                    if (kg < K) {
                        const int gi = fast_div(kg, g, g_shift);
                        const float sc_v = ld_scale<S_DT>(scales, sr + gi);
                        const float zp_v = SYM ? 0.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                        hv = __float2half_rn((static_cast<float>(__ldg(w_row + kg)) - zp_v) * sc_v);
                    }
                    sw[wn_local][wk_local + i] = hv;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) sw[wn_local][wk_local + i] = hzero;
        }

        __syncthreads();

        wmma::load_matrix_sync(a_frag, &sx[wr * 16][0], 24);
        wmma::load_matrix_sync(b_frag, &sw[wc * 16][0], 24);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(&sc[wr * 16][wc * 16], c_frag, 36, wmma::mem_row_major);
    __syncthreads();

    const int nl = tid & 31;
    const int ng = n0 + nl;
    float bv = 0.0f;
    if (bias != nullptr && ng < N) {
        bv = ld_bias_rt(bias, ng, b_dtype);
    }
    #pragma unroll
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int ml = idx >> 5;
        const int mg = m0 + ml;
        if (mg < M && ng < N) {
            st_y<X_DT>(y, static_cast<int64_t>(mg) * N + ng, sc[ml][nl] + bv);
        }
    }
#else
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int mg = m0 + (idx >> 5);
        const int ng = n0 + (idx & 31);
        if (mg < M && ng < N) {
            const int8_t* w_row = qweight + static_cast<int64_t>(ng) * K;
            const int64_t sr = static_cast<int64_t>(ng) * n_g;
            const int64_t x_off = static_cast<int64_t>(mg) * K;
            float acc = 0.0f;
            for (int kg = 0; kg < K; ++kg) {
                const int gi = fast_div(kg, g, g_shift);
                const float sc_v = ld_scale<S_DT>(scales, sr + gi);
                const float zp_v = SYM ? 0.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                acc = fmaf(ld_x<X_DT>(x, x_off + kg), (static_cast<float>(__ldg(w_row + kg)) - zp_v) * sc_v, acc);
            }
            st_y<X_DT>(y, static_cast<int64_t>(mg) * N + ng, acc + ld_bias_rt(bias, ng, b_dtype));
        }
    }
#endif
}

template <int K_LEVEL, int X_DT, int S_DT>
__global__ void e8_wmma_kernel(
    const void* __restrict__ x,
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scales,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int M, int N, int K,
    int B, int row_bytes,
    int gb, int gb_shift, int n_g,
    int b_dtype
) {
    const int tid = threadIdx.x;
    const int m0  = blockIdx.y * 32;
    const int n0  = blockIdx.x * 32;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    namespace wmma = nvcuda::wmma;
    alignas(16) __shared__ __half sx[32][24];
    alignas(16) __shared__ __half sw[32][24];
    alignas(16) __shared__ float  sc[32][36];

    const int wid = tid >> 5;
    const int wr  = wid >> 1;
    const int wc  = wid & 1;

    const int wn_local = tid >> 1;     // 0..31 for tid < 64
    const int b_local  = tid & 1;      // 0..1
    const int wk_local = b_local << 3; // 0 or 8
    const int wn_glob  = n0 + wn_local;
    const __half hzero = __float2half_rn(0.0f);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k0 = 0; k0 < K; k0 += 16) {
        #pragma unroll
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int ml = idx >> 4;
            const int kl = idx & 15;
            const int mg = m0 + ml;
            const int kg = k0 + kl;
            if (mg < M && kg < K) {
                if constexpr (X_DT == KIRI_DT_F16) {
                    sx[ml][kl] = __ldg(static_cast<const __half*>(x) + static_cast<int64_t>(mg) * K + kg);
                } else {
                    sx[ml][kl] = __float2half_rn(ld_x<X_DT>(x, static_cast<int64_t>(mg) * K + kg));
                }
            } else {
                sx[ml][kl] = hzero;
            }
        }

        // 64 threads decode EXACTLY 64 E8 blocks (32 rows x 2 blocks) -> 0 redundant decode!
        if (tid < 64) {
            const int b_glob = (k0 >> 3) + b_local;
            if (wn_glob < N && b_glob < B) {
                const uint8_t* row_codes = codes + static_cast<int64_t>(wn_glob) * row_bytes;
                const float s_eff = 0.25f * ld_scale<S_DT>(
                    scales, static_cast<int64_t>(wn_glob) * n_g + fast_div(b_glob, gb, gb_shift)
                );
                uint32_t code = unpack_e8_code<K_LEVEL>(row_codes, b_glob);
                float u4[8];
                decode_e8_u4<K_LEVEL>(code, u4);
                const int j0 = b_glob << 3;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sw[wn_local][wk_local + i] = (j0 + i < K) ? __float2half_rn(u4[i] * s_eff) : hzero;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sw[wn_local][wk_local + i] = hzero;
            }
        }

        __syncthreads();

        wmma::load_matrix_sync(a_frag, &sx[wr * 16][0], 24);
        wmma::load_matrix_sync(b_frag, &sw[wc * 16][0], 24);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(&sc[wr * 16][wc * 16], c_frag, 36, wmma::mem_row_major);
    __syncthreads();

    const int nl = tid & 31;
    const int ng = n0 + nl;
    float bv = 0.0f;
    if (bias != nullptr && ng < N) {
        bv = ld_bias_rt(bias, ng, b_dtype);
    }
    #pragma unroll
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int ml = idx >> 5;
        const int mg = m0 + ml;
        if (mg < M && ng < N) {
            st_y<X_DT>(y, static_cast<int64_t>(mg) * N + ng, sc[ml][nl] + bv);
        }
    }
#else
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int mg = m0 + (idx >> 5);
        const int ng = n0 + (idx & 31);
        if (mg < M && ng < N) {
            const uint8_t* row_codes = codes + static_cast<int64_t>(ng) * row_bytes;
            const int64_t sr = static_cast<int64_t>(ng) * n_g;
            const int64_t x_off = static_cast<int64_t>(mg) * K;
            float acc = 0.0f;
            for (int b = 0; b < B; ++b) {
                const float s_eff = 0.25f * ld_scale<S_DT>(scales, sr + fast_div(b, gb, gb_shift));
                uint32_t code = unpack_e8_code<K_LEVEL>(row_codes, b);
                float u4[8];
                decode_e8_u4<K_LEVEL>(code, u4);
                const int j0 = b << 3;
                const int lim = (j0 + 8 <= K) ? 8 : (K - j0);
                float bd = 0.0f;
                for (int i = 0; i < lim; ++i) {
                    bd = fmaf(ld_x<X_DT>(x, x_off + j0 + i), u4[i], bd);
                }
                acc = fmaf(bd, s_eff, acc);
            }
            st_y<X_DT>(y, static_cast<int64_t>(mg) * N + ng, acc + ld_bias_rt(bias, ng, b_dtype));
        }
    }
#endif
}

// ============================================================================
// 7c. Streaming Row-Slice Fused Dequant Kernels (for bounded-scratch Large-M GEMM)
//     Output layout: contiguous [chunk_n, K] in dst_dtype (FP16 / BF16 / FP32).
// ============================================================================
template <int X_DT, int S_DT, bool SYM>
__global__ void w4_dequant_rows_kernel(
    const uint8_t* __restrict__ qweight_packed,
    const void* __restrict__ scales,
    const void* __restrict__ zeros,
    void* __restrict__ dst,
    int n_start, int chunk_n, int N, int K,
    int g, int g_shift, int n_g,
    int z_dtype
) {
    const int row_bytes = (K + 1) >> 1;
    for (int row = blockIdx.y; row < chunk_n; row += gridDim.y) {
        const int n = n_start + row;
        if (n >= N) break;
        const uint8_t* w_row = qweight_packed + static_cast<int64_t>(n) * row_bytes;
        const int64_t sr = static_cast<int64_t>(n) * n_g;
        const int64_t dst_row = static_cast<int64_t>(row) * K;
        for (int bi = blockIdx.x * blockDim.x + threadIdx.x; bi < row_bytes; bi += blockDim.x * gridDim.x) {
            const uint8_t byte = __ldg(w_row + bi);
            const int j0 = bi << 1;
            const int gi0 = fast_div(j0, g, g_shift);
            const float sc0 = ld_scale<S_DT>(scales, sr + gi0);
            const float zp0 = SYM ? 8.0f : ld_zero_rt(zeros, sr + gi0, z_dtype);
            const float v0 = (static_cast<float>(byte & 0x0F) - zp0) * sc0;
            const int j1 = j0 + 1;
            if (j1 < K) {
                const int gi1 = fast_div(j1, g, g_shift);
                const float sc1 = (gi1 == gi0) ? sc0 : ld_scale<S_DT>(scales, sr + gi1);
                const float zp1 = (gi1 == gi0) ? zp0 : (SYM ? 8.0f : ld_zero_rt(zeros, sr + gi1, z_dtype));
                const float v1 = (static_cast<float>((byte >> 4) & 0x0F) - zp1) * sc1;
                if constexpr (X_DT == KIRI_DT_F16) {
                    __half* dp = static_cast<__half*>(dst) + dst_row + j0;
                    if (is_aligned(dp, 4)) {
                        *reinterpret_cast<__half2*>(dp) = __halves2half2(__float2half_rn(v0), __float2half_rn(v1));
                    } else {
                        dp[0] = __float2half_rn(v0);
                        dp[1] = __float2half_rn(v1);
                    }
                } else if constexpr (X_DT == KIRI_DT_F32) {
                    float* dp = static_cast<float*>(dst) + dst_row + j0;
                    if (is_aligned(dp, 8)) {
                        *reinterpret_cast<float2*>(dp) = make_float2(v0, v1);
                    } else {
                        dp[0] = v0;
                        dp[1] = v1;
                    }
                } else {
                    uint16_t* dp = static_cast<uint16_t*>(dst) + dst_row + j0;
                    uint16_t b0 = f32_to_bf16_bits(v0);
                    uint16_t b1 = f32_to_bf16_bits(v1);
                    if (is_aligned(dp, 4)) {
                        *reinterpret_cast<uint32_t*>(dp) = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                    } else {
                        dp[0] = b0;
                        dp[1] = b1;
                    }
                }
            } else {
                st_y<X_DT>(dst, dst_row + j0, v0);
            }
        }
    }
}

template <int X_DT, int S_DT, bool SYM>
__global__ void w8_dequant_rows_kernel(
    const int8_t* __restrict__ qweight,
    const void* __restrict__ scales,
    const void* __restrict__ zeros,
    void* __restrict__ dst,
    int n_start, int chunk_n, int N, int K,
    int g, int g_shift, int n_g,
    int z_dtype
) {
    const int n_vec = (K + 3) >> 2;
    for (int row = blockIdx.y; row < chunk_n; row += gridDim.y) {
        const int n = n_start + row;
        if (n >= N) break;
        const int8_t* w_row = qweight + static_cast<int64_t>(n) * K;
        const int64_t sr = static_cast<int64_t>(n) * n_g;
        const int64_t dst_row = static_cast<int64_t>(row) * K;
        for (int vi = blockIdx.x * blockDim.x + threadIdx.x; vi < n_vec; vi += blockDim.x * gridDim.x) {
            const int j0 = vi << 2;
            if (j0 + 4 <= K && (fast_div(j0, g, g_shift) == fast_div(j0 + 3, g, g_shift))) {
                const int gi = fast_div(j0, g, g_shift);
                const float sc = ld_scale<S_DT>(scales, sr + gi);
                const float zp = SYM ? 0.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                const int8_t* wp = w_row + j0;
                float v[4];
                if (is_aligned(wp, 4)) {
                    uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(wp));
                    char4 q4 = *reinterpret_cast<const char4*>(&raw);
                    v[0] = (static_cast<float>(q4.x) - zp) * sc;
                    v[1] = (static_cast<float>(q4.y) - zp) * sc;
                    v[2] = (static_cast<float>(q4.z) - zp) * sc;
                    v[3] = (static_cast<float>(q4.w) - zp) * sc;
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] = (static_cast<float>(__ldg(wp + i)) - zp) * sc;
                }
                if constexpr (X_DT == KIRI_DT_F16) {
                    __half* dp = static_cast<__half*>(dst) + dst_row + j0;
                    if (is_aligned(dp, 8)) {
                        uint2 outv;
                        __half2 h0 = __halves2half2(__float2half_rn(v[0]), __float2half_rn(v[1]));
                        __half2 h1 = __halves2half2(__float2half_rn(v[2]), __float2half_rn(v[3]));
                        outv.x = *reinterpret_cast<const uint32_t*>(&h0);
                        outv.y = *reinterpret_cast<const uint32_t*>(&h1);
                        *reinterpret_cast<uint2*>(dp) = outv;
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) dp[i] = __float2half_rn(v[i]);
                    }
                } else if constexpr (X_DT == KIRI_DT_F32) {
                    float* dp = static_cast<float*>(dst) + dst_row + j0;
                    if (is_aligned(dp, 16)) {
                        *reinterpret_cast<float4*>(dp) = make_float4(v[0], v[1], v[2], v[3]);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) dp[i] = v[i];
                    }
                } else {
                    uint16_t* dp = static_cast<uint16_t*>(dst) + dst_row + j0;
                    if (is_aligned(dp, 8)) {
                        uint2 outv;
                        outv.x = static_cast<uint32_t>(f32_to_bf16_bits(v[0])) | (static_cast<uint32_t>(f32_to_bf16_bits(v[1])) << 16);
                        outv.y = static_cast<uint32_t>(f32_to_bf16_bits(v[2])) | (static_cast<uint32_t>(f32_to_bf16_bits(v[3])) << 16);
                        *reinterpret_cast<uint2*>(dp) = outv;
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) dp[i] = f32_to_bf16_bits(v[i]);
                    }
                }
            } else {
                const int lim = (j0 + 4 <= K) ? 4 : (K - j0);
                for (int i = 0; i < lim; ++i) {
                    const int j = j0 + i;
                    const int gi = fast_div(j, g, g_shift);
                    const float sc = ld_scale<S_DT>(scales, sr + gi);
                    const float zp = SYM ? 0.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
                    st_y<X_DT>(dst, dst_row + j, (static_cast<float>(__ldg(w_row + j)) - zp) * sc);
                }
            }
        }
    }
}

template <int K_LEVEL, int X_DT, int S_DT>
__global__ void e8_dequant_rows_kernel(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scales,
    void* __restrict__ dst,
    int n_start, int chunk_n, int N, int K,
    int B, int row_bytes,
    int gb, int gb_shift, int n_g
) {
    for (int row = blockIdx.y; row < chunk_n; row += gridDim.y) {
        const int n = n_start + row;
        if (n >= N) break;
        const uint8_t* row_codes = codes + static_cast<int64_t>(n) * row_bytes;
        const int64_t sr = static_cast<int64_t>(n) * n_g;
        const int64_t dst_row = static_cast<int64_t>(row) * K;
        for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < B; b += blockDim.x * gridDim.x) {
            const float s_eff = 0.25f * ld_scale<S_DT>(scales, sr + fast_div(b, gb, gb_shift));
            const uint32_t code = unpack_e8_code<K_LEVEL>(row_codes, b);
            float u4[8];
            decode_e8_u4<K_LEVEL>(code, u4);
            const int j0 = b << 3;
            if (j0 + 8 <= K) {
                if constexpr (X_DT == KIRI_DT_F16) {
                    __half* dp = static_cast<__half*>(dst) + dst_row + j0;
                    if (is_aligned(dp, 16)) {
                        uint4 outv;
                        __half2 h0 = __halves2half2(__float2half_rn(u4[0] * s_eff), __float2half_rn(u4[1] * s_eff));
                        __half2 h1 = __halves2half2(__float2half_rn(u4[2] * s_eff), __float2half_rn(u4[3] * s_eff));
                        __half2 h2 = __halves2half2(__float2half_rn(u4[4] * s_eff), __float2half_rn(u4[5] * s_eff));
                        __half2 h3 = __halves2half2(__float2half_rn(u4[6] * s_eff), __float2half_rn(u4[7] * s_eff));
                        outv.x = *reinterpret_cast<const uint32_t*>(&h0);
                        outv.y = *reinterpret_cast<const uint32_t*>(&h1);
                        outv.z = *reinterpret_cast<const uint32_t*>(&h2);
                        outv.w = *reinterpret_cast<const uint32_t*>(&h3);
                        *reinterpret_cast<uint4*>(dp) = outv;
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) dp[i] = __float2half_rn(u4[i] * s_eff);
                    }
                } else if constexpr (X_DT == KIRI_DT_F32) {
                    float* dp = static_cast<float*>(dst) + dst_row + j0;
                    if (is_aligned(dp, 16)) {
                        *reinterpret_cast<float4*>(dp)     = make_float4(u4[0] * s_eff, u4[1] * s_eff, u4[2] * s_eff, u4[3] * s_eff);
                        *reinterpret_cast<float4*>(dp + 4) = make_float4(u4[4] * s_eff, u4[5] * s_eff, u4[6] * s_eff, u4[7] * s_eff);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) dp[i] = u4[i] * s_eff;
                    }
                } else {
                    uint16_t* dp = static_cast<uint16_t*>(dst) + dst_row + j0;
                    if (is_aligned(dp, 16)) {
                        uint4 outv;
                        outv.x = static_cast<uint32_t>(f32_to_bf16_bits(u4[0] * s_eff)) | (static_cast<uint32_t>(f32_to_bf16_bits(u4[1] * s_eff)) << 16);
                        outv.y = static_cast<uint32_t>(f32_to_bf16_bits(u4[2] * s_eff)) | (static_cast<uint32_t>(f32_to_bf16_bits(u4[3] * s_eff)) << 16);
                        outv.z = static_cast<uint32_t>(f32_to_bf16_bits(u4[4] * s_eff)) | (static_cast<uint32_t>(f32_to_bf16_bits(u4[5] * s_eff)) << 16);
                        outv.w = static_cast<uint32_t>(f32_to_bf16_bits(u4[6] * s_eff)) | (static_cast<uint32_t>(f32_to_bf16_bits(u4[7] * s_eff)) << 16);
                        *reinterpret_cast<uint4*>(dp) = outv;
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) dp[i] = f32_to_bf16_bits(u4[i] * s_eff);
                    }
                }
            } else {
                const int rem = K - j0;
                for (int i = 0; i < rem; ++i) st_y<X_DT>(dst, dst_row + j0 + i, u4[i] * s_eff);
            }
        }
    }
}

// ============================================================================
// 8. Dispatch Helpers
// ============================================================================
template <int X_DT, int S_DT, bool SYM>
void launch_w4(
    const void* x, const uint8_t* w, const void* s, const void* z, const void* b, void* y,
    int M, int N, int K, int g, int g_sh, int n_g, int z_dt, int b_dt, cudaStream_t stream
) {
    if (M == 1) {
        const int row_bytes = (K + 1) >> 1;
        const bool fast_aln = ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) && ((row_bytes & 15) == 0);
        if (g >= 32 && (g & 31) == 0 && fast_aln) {
            int grid = (N + 15) / 16;
            w4_m1_fast_kernel<X_DT, S_DT, SYM><<<grid, 128, 0, stream>>>(
                x, w, s, z, b, y, N, K, g, g_sh, n_g, z_dt, b_dt);
        } else {
            int grid = (N + 3) / 4;
            w4_small_m_kernel<X_DT, S_DT, SYM, 1><<<grid, 128, 0, stream>>>(
                x, w, s, z, b, y, M, N, K, g, g_sh, n_g, z_dt, b_dt);
        }
    } else if (M <= 4) {
        int grid = (N + 3) / 4;
        w4_small_m_kernel<X_DT, S_DT, SYM, 4><<<grid, 128, 0, stream>>>(
            x, w, s, z, b, y, M, N, K, g, g_sh, n_g, z_dt, b_dt);
    } else if (M <= 8) {
        int grid = (N + 3) / 4;
        w4_small_m_kernel<X_DT, S_DT, SYM, 8><<<grid, 128, 0, stream>>>(
            x, w, s, z, b, y, M, N, K, g, g_sh, n_g, z_dt, b_dt);
    } else {
        if constexpr (X_DT == KIRI_DT_F16) {
            if (M >= 16) {
                dim3 grid((N + 31) / 32, (M + 31) / 32);
                w4_wmma_kernel<X_DT, S_DT, SYM><<<grid, 128, 0, stream>>>(
                    x, w, s, z, b, y, M, N, K, g, g_sh, n_g, z_dt, b_dt);
                return;
            }
        }
        if (M < 32) {
            dim3 grid((N + 31) / 32, (M + 31) / 32);
            w4_large_m_kernel<X_DT, S_DT, SYM, 2><<<grid, 128, 0, stream>>>(
                x, w, s, z, b, y, M, N, K, g, g_sh, n_g, z_dt, b_dt);
        } else {
            dim3 grid((N + 31) / 32, (M + 63) / 64);
            w4_large_m_kernel<X_DT, S_DT, SYM, 4><<<grid, 128, 0, stream>>>(
                x, w, s, z, b, y, M, N, K, g, g_sh, n_g, z_dt, b_dt);
        }
    }
}

template <int X_DT, int S_DT, bool SYM>
void launch_w8(
    const void* x, const int8_t* w, const void* s, const void* z, const void* b, void* y,
    int M, int N, int K, int g, int g_sh, int n_g, int z_dt, int b_dt, cudaStream_t stream
) {
    if (M == 1) {
        const bool fast_aln = ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) && ((K & 15) == 0);
        if (g >= 16 && (g & 15) == 0 && fast_aln) {
            int grid = (N + 15) / 16;
            w8_m1_fast_kernel<X_DT, S_DT, SYM><<<grid, 128, 0, stream>>>(
                x, w, s, z, b, y, N, K, g, g_sh, n_g, z_dt, b_dt);
        } else {
            int grid = (N + 3) / 4;
            w8_small_m_kernel<X_DT, S_DT, SYM, 1><<<grid, 128, 0, stream>>>(
                x, w, s, z, b, y, M, N, K, g, g_sh, n_g, z_dt, b_dt);
        }
    } else if (M <= 4) {
        int grid = (N + 3) / 4;
        w8_small_m_kernel<X_DT, S_DT, SYM, 4><<<grid, 128, 0, stream>>>(
            x, w, s, z, b, y, M, N, K, g, g_sh, n_g, z_dt, b_dt);
    } else if (M <= 8) {
        int grid = (N + 3) / 4;
        w8_small_m_kernel<X_DT, S_DT, SYM, 8><<<grid, 128, 0, stream>>>(
            x, w, s, z, b, y, M, N, K, g, g_sh, n_g, z_dt, b_dt);
    } else {
        if constexpr (X_DT == KIRI_DT_F16) {
            if (M >= 16) {
                dim3 grid((N + 31) / 32, (M + 31) / 32);
                w8_wmma_kernel<X_DT, S_DT, SYM><<<grid, 128, 0, stream>>>(
                    x, w, s, z, b, y, M, N, K, g, g_sh, n_g, z_dt, b_dt);
                return;
            }
        }
        if (M < 32) {
            dim3 grid((N + 31) / 32, (M + 31) / 32);
            w8_large_m_kernel<X_DT, S_DT, SYM, 2><<<grid, 128, 0, stream>>>(
                x, w, s, z, b, y, M, N, K, g, g_sh, n_g, z_dt, b_dt);
        } else {
            dim3 grid((N + 31) / 32, (M + 63) / 64);
            w8_large_m_kernel<X_DT, S_DT, SYM, 4><<<grid, 128, 0, stream>>>(
                x, w, s, z, b, y, M, N, K, g, g_sh, n_g, z_dt, b_dt);
        }
    }
}

template <int K_LEVEL, int X_DT, int S_DT>
void launch_e8(
    const void* x, const uint8_t* c, const void* s, const void* b, void* y,
    int M, int N, int K, int B, int row_bytes, int gb, int gb_sh, int n_g, int b_dt, cudaStream_t stream
) {
    if (M == 1) {
        int grid = (N + 15) / 16;
        e8_m1_fast_kernel<K_LEVEL, X_DT, S_DT><<<grid, 128, 0, stream>>>(
            x, c, s, b, y, N, K, B, row_bytes, gb, gb_sh, n_g, b_dt);
    } else if (M <= 4) {
        int grid = (N + 3) / 4;
        e8_small_m_kernel<K_LEVEL, X_DT, S_DT, 4><<<grid, 128, 0, stream>>>(
            x, c, s, b, y, M, N, K, B, row_bytes, gb, gb_sh, n_g, b_dt);
    } else if (M <= 8) {
        int grid = (N + 3) / 4;
        e8_small_m_kernel<K_LEVEL, X_DT, S_DT, 8><<<grid, 128, 0, stream>>>(
            x, c, s, b, y, M, N, K, B, row_bytes, gb, gb_sh, n_g, b_dt);
    } else {
        if constexpr (X_DT == KIRI_DT_F16) {
            if (M >= 16) {
                dim3 grid((N + 31) / 32, (M + 31) / 32);
                e8_wmma_kernel<K_LEVEL, X_DT, S_DT><<<grid, 128, 0, stream>>>(
                    x, c, s, b, y, M, N, K, B, row_bytes, gb, gb_sh, n_g, b_dt);
                return;
            }
        }
        if (M < 32) {
            dim3 grid((N + 31) / 32, (M + 31) / 32);
            e8_large_m_kernel<K_LEVEL, X_DT, S_DT, 2><<<grid, 128, 0, stream>>>(
                x, c, s, b, y, M, N, K, B, row_bytes, gb, gb_sh, n_g, b_dt);
        } else {
            dim3 grid((N + 31) / 32, (M + 63) / 64);
            e8_large_m_kernel<K_LEVEL, X_DT, S_DT, 4><<<grid, 128, 0, stream>>>(
                x, c, s, b, y, M, N, K, B, row_bytes, gb, gb_sh, n_g, b_dt);
        }
    }
}

template <int X_DT, int S_DT, bool SYM>
void launch_w4_dequant_rows(
    const uint8_t* w, const void* s, const void* z, void* dst,
    int n_start, int chunk_n, int N, int K,
    int g, int g_sh, int n_g, int z_dt, cudaStream_t stream
) {
    const int row_bytes = (K + 1) >> 1;
    const int valid_n = (N - n_start < chunk_n) ? (N - n_start) : chunk_n;
    if (valid_n <= 0 || row_bytes <= 0) return;
    const int grid_x = (row_bytes + 255) / 256;
    const int grid_y = (valid_n < 65535) ? valid_n : 65535;
    dim3 grid(grid_x, grid_y);
    w4_dequant_rows_kernel<X_DT, S_DT, SYM><<<grid, 256, 0, stream>>>(
        w, s, z, dst, n_start, valid_n, N, K, g, g_sh, n_g, z_dt);
}

template <int X_DT, int S_DT, bool SYM>
void launch_w8_dequant_rows(
    const int8_t* w, const void* s, const void* z, void* dst,
    int n_start, int chunk_n, int N, int K,
    int g, int g_sh, int n_g, int z_dt, cudaStream_t stream
) {
    const int n_vec = (K + 3) >> 2;
    const int valid_n = (N - n_start < chunk_n) ? (N - n_start) : chunk_n;
    if (valid_n <= 0 || n_vec <= 0) return;
    const int grid_x = (n_vec + 255) / 256;
    const int grid_y = (valid_n < 65535) ? valid_n : 65535;
    dim3 grid(grid_x, grid_y);
    w8_dequant_rows_kernel<X_DT, S_DT, SYM><<<grid, 256, 0, stream>>>(
        w, s, z, dst, n_start, valid_n, N, K, g, g_sh, n_g, z_dt);
}

template <int K_LEVEL, int X_DT, int S_DT>
void launch_e8_dequant_rows(
    const uint8_t* c, const void* s, void* dst,
    int n_start, int chunk_n, int N, int K,
    int B, int row_bytes, int gb, int gb_sh, int n_g, cudaStream_t stream
) {
    const int valid_n = (N - n_start < chunk_n) ? (N - n_start) : chunk_n;
    if (valid_n <= 0 || B <= 0) return;
    const int grid_x = (B + 255) / 256;
    const int grid_y = (valid_n < 65535) ? valid_n : 65535;
    dim3 grid(grid_x, grid_y);
    e8_dequant_rows_kernel<K_LEVEL, X_DT, S_DT><<<grid, 256, 0, stream>>>(
        c, s, dst, n_start, valid_n, N, K, B, row_bytes, gb, gb_sh, n_g);
}

template <int X_DT>
void launch_zero_or_bias(const void* bias, void* y, int M, int N, int b_dt, cudaStream_t stream) {
    int64_t total = static_cast<int64_t>(M) * N;
    int grid = static_cast<int>((total + 255) / 256);
    zero_or_bias_kernel<X_DT><<<grid, 256, 0, stream>>>(bias, y, M, N, b_dt);
}

// ============================================================================
// 8. Fused Zero-Smem Block-FWHT + LRQ In-Place Epilogue + Single-Pass E8+LRQ
// ============================================================================

template <int X_DT>
__device__ __forceinline__ const void* row_ptr_const(const void* base, int64_t off) {
    if constexpr (X_DT == KIRI_DT_F32) return static_cast<const float*>(base) + off;
    else if constexpr (X_DT == KIRI_DT_F16) return static_cast<const __half*>(base) + off;
    else return static_cast<const uint16_t*>(base) + off;
}

template <int X_DT>
__device__ __forceinline__ void* row_ptr_mut(void* base, int64_t off) {
    if constexpr (X_DT == KIRI_DT_F32) return static_cast<float*>(base) + off;
    else if constexpr (X_DT == KIRI_DT_F16) return static_cast<__half*>(base) + off;
    else return static_cast<uint16_t*>(base) + off;
}

template <int X_DT, int BS, bool INVERSE>
__global__ void fwht_warp_kernel(
    const void* __restrict__ x,
    const int8_t* __restrict__ signs,
    void* __restrict__ y,
    int M, int stride_in, int stride_out, int n_full
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    if constexpr (BS == 16) {
        // 2 blocks per warp -> 8 blocks per CTA; warp-uniform early exit keeps all 32 lanes active.
        const int warp_b0   = (blockIdx.x * 4 + warp_id) * 2;
        if (warp_b0 >= n_full) return;
        const int sub_block = lane >> 4;
        const int sub_lane  = lane & 15;
        const int b         = warp_b0 + sub_block;
        const bool active   = (b < n_full);
        const int j         = b * 16 + sub_lane;
        const float sgn     = active ? static_cast<float>(__ldg(signs + j)) : 0.0f;
        const float inv_sq  = 0.25f;

        for (int m = blockIdx.y; m < M; m += gridDim.y) {
            const void* xr = row_ptr_const<X_DT>(x, static_cast<int64_t>(m) * stride_in);
            void* yr       = row_ptr_mut<X_DT>(y, static_cast<int64_t>(m) * stride_out);
            float v = active ? ld_x<X_DT>(xr, j) : 0.0f;
            if constexpr (!INVERSE) v *= sgn;
            #pragma unroll
            for (int d = 1; d < 16; d <<= 1) {
                float peer = __shfl_xor_sync(0xFFFFFFFFu, v, d);
                v = (sub_lane & d) ? (peer - v) : (v + peer);
            }
            v *= inv_sq;
            if constexpr (INVERSE) v *= sgn;
            if (active) st_y<X_DT>(yr, j, v);
        }
    } else if constexpr (BS == 32) {
        const int b = blockIdx.x * 4 + warp_id;
        if (b >= n_full) return;
        const int j      = b * 32 + lane;
        const float sgn  = static_cast<float>(__ldg(signs + j));
        const float inv_sq = 0.1767766952966369f; // 1 / sqrt(32)

        for (int m = blockIdx.y; m < M; m += gridDim.y) {
            const void* xr = row_ptr_const<X_DT>(x, static_cast<int64_t>(m) * stride_in);
            void* yr       = row_ptr_mut<X_DT>(y, static_cast<int64_t>(m) * stride_out);
            float v = ld_x<X_DT>(xr, j);
            if constexpr (!INVERSE) v *= sgn;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float peer = __shfl_xor_sync(0xFFFFFFFFu, v, d);
                v = (lane & d) ? (peer - v) : (v + peer);
            }
            v *= inv_sq;
            if constexpr (INVERSE) v *= sgn;
            st_y<X_DT>(yr, j, v);
        }
    } else if constexpr (BS == 64) {
        const int b = blockIdx.x * 4 + warp_id;
        if (b >= n_full) return;
        const int j0     = b * 64 + lane * 2;
        const float s0   = static_cast<float>(__ldg(signs + j0));
        const float s1   = static_cast<float>(__ldg(signs + j0 + 1));
        const float inv_sq = 0.125f; // 1 / sqrt(64)

        for (int m = blockIdx.y; m < M; m += gridDim.y) {
            const void* xr = row_ptr_const<X_DT>(x, static_cast<int64_t>(m) * stride_in);
            void* yr       = row_ptr_mut<X_DT>(y, static_cast<int64_t>(m) * stride_out);
            float v0 = ld_x<X_DT>(xr, j0);
            float v1 = ld_x<X_DT>(xr, j0 + 1);
            if constexpr (!INVERSE) { v0 *= s0; v1 *= s1; }
            float a0 = v0 + v1;
            float a1 = v0 - v1;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float p0 = __shfl_xor_sync(0xFFFFFFFFu, a0, d);
                float p1 = __shfl_xor_sync(0xFFFFFFFFu, a1, d);
                const bool hi = (lane & d) != 0;
                a0 = hi ? (p0 - a0) : (a0 + p0);
                a1 = hi ? (p1 - a1) : (a1 + p1);
            }
            a0 *= inv_sq;
            a1 *= inv_sq;
            if constexpr (INVERSE) { a0 *= s0; a1 *= s1; }
            st_y<X_DT>(yr, j0, a0);
            st_y<X_DT>(yr, j0 + 1, a1);
        }
    } else if constexpr (BS == 128) {
        // Hot path: 4 blocks/CTA, 4 contiguous elems/lane, 0 smem, 0 __syncthreads()!
        const int b = blockIdx.x * 4 + warp_id;
        if (b >= n_full) return;
        const int j0 = b * 128 + lane * 4;
        float sgn[4];
        ld_signs4(signs, j0, sgn);
        const float inv_sq = 0.08838834764831845f; // 1 / sqrt(128)

        for (int m = blockIdx.y; m < M; m += gridDim.y) {
            const void* xr = row_ptr_const<X_DT>(x, static_cast<int64_t>(m) * stride_in);
            void* yr       = row_ptr_mut<X_DT>(y, static_cast<int64_t>(m) * stride_out);
            float v[4];
            ld_x4<X_DT>(xr, j0, v);
            if constexpr (!INVERSE) {
                v[0] *= sgn[0]; v[1] *= sgn[1]; v[2] *= sgn[2]; v[3] *= sgn[3];
            }
            // Local stage 1 (stride 1) and stage 2 (stride 2)
            float a0 = v[0] + v[1], a1 = v[0] - v[1];
            float a2 = v[2] + v[3], a3 = v[2] - v[3];
            v[0] = a0 + a2; v[1] = a1 + a3;
            v[2] = a0 - a2; v[3] = a1 - a3;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const bool hi = (lane & d) != 0;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float peer = __shfl_xor_sync(0xFFFFFFFFu, v[r], d);
                    v[r] = hi ? (peer - v[r]) : (v[r] + peer);
                }
            }
            v[0] *= inv_sq; v[1] *= inv_sq; v[2] *= inv_sq; v[3] *= inv_sq;
            if constexpr (INVERSE) {
                v[0] *= sgn[0]; v[1] *= sgn[1]; v[2] *= sgn[2]; v[3] *= sgn[3];
            }
            st_y4<X_DT>(yr, j0, v);
        }
    } else {
        // BS == 256: 4 blocks/CTA, 8 contiguous elems/lane, 0 smem, 0 __syncthreads()!
        const int b = blockIdx.x * 4 + warp_id;
        if (b >= n_full) return;
        const int j0 = b * 256 + lane * 8;
        float sgn[8];
        ld_signs8(signs, j0, sgn);
        const float inv_sq = 0.0625f; // 1 / sqrt(256)

        for (int m = blockIdx.y; m < M; m += gridDim.y) {
            const void* xr = row_ptr_const<X_DT>(x, static_cast<int64_t>(m) * stride_in);
            void* yr       = row_ptr_mut<X_DT>(y, static_cast<int64_t>(m) * stride_out);
            float v[8];
            ld_x8<X_DT>(xr, j0, v);
            if constexpr (!INVERSE) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) v[r] *= sgn[r];
            }
            // Local stages 1, 2, 4
            float t0 = v[0] + v[1], t1 = v[0] - v[1];
            float t2 = v[2] + v[3], t3 = v[2] - v[3];
            float t4 = v[4] + v[5], t5 = v[4] - v[5];
            float t6 = v[6] + v[7], t7 = v[6] - v[7];
            float u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
            float u4 = t4 + t6, u5 = t5 + t7, u6 = t4 - t6, u7 = t5 - t7;
            v[0] = u0 + u4; v[1] = u1 + u5; v[2] = u2 + u6; v[3] = u3 + u7;
            v[4] = u0 - u4; v[5] = u1 - u5; v[6] = u2 - u6; v[7] = u3 - u7;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const bool hi = (lane & d) != 0;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float peer = __shfl_xor_sync(0xFFFFFFFFu, v[r], d);
                    v[r] = hi ? (peer - v[r]) : (v[r] + peer);
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) v[r] *= inv_sq;
            if constexpr (INVERSE) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) v[r] *= sgn[r];
            }
            st_y8<X_DT>(yr, j0, v);
        }
    }
}

template <int X_DT, int BS, bool INVERSE>
__global__ void fwht_cta_kernel(
    const void* __restrict__ x,
    const int8_t* __restrict__ signs,
    void* __restrict__ y,
    int M, int stride_in, int stride_out
) {
    // 128 threads/CTA = 1 block/CTA; BS in {512, 1024} -> E in {4, 8}.
    constexpr int E = BS / 128;
    __shared__ float sm[4][E][32]; // bank-conflict-free: lane maps 1:1 to bank!

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b       = blockIdx.x;
    const int j0      = b * BS + threadIdx.x * E;
    const float inv_sq = (BS == 512) ? 0.04419417382415922f : 0.03125f;

    float sgn[E];
    if constexpr (E == 4) ld_signs4(signs, j0, sgn);
    else                  ld_signs8(signs, j0, sgn);

    for (int m = blockIdx.y; m < M; m += gridDim.y) {
        const void* xr = row_ptr_const<X_DT>(x, static_cast<int64_t>(m) * stride_in);
        void* yr       = row_ptr_mut<X_DT>(y, static_cast<int64_t>(m) * stride_out);
        float v[E];
        if constexpr (E == 4) ld_x4<X_DT>(xr, j0, v);
        else                  ld_x8<X_DT>(xr, j0, v);

        if constexpr (!INVERSE) {
            #pragma unroll
            for (int r = 0; r < E; ++r) v[r] *= sgn[r];
        }
        if constexpr (E == 4) {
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
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const bool hi = (lane & d) != 0;
            #pragma unroll
            for (int r = 0; r < E; ++r) {
                float peer = __shfl_xor_sync(0xFFFFFFFFu, v[r], d);
                v[r] = hi ? (peer - v[r]) : (v[r] + peer);
            }
        }
        #pragma unroll
        for (int r = 0; r < E; ++r) sm[warp_id][r][lane] = v[r];
        __syncthreads();

        // 4-point inter-warp butterfly across warps 0..3
        #pragma unroll
        for (int r = 0; r < E; ++r) {
            float s0 = sm[0][r][lane];
            float s1 = sm[1][r][lane];
            float s2 = sm[2][r][lane];
            float s3 = sm[3][r][lane];
            float a0 = s0 + s1, a1 = s0 - s1;
            float a2 = s2 + s3, a3 = s2 - s3;
            float out_r;
            if (warp_id == 0)      out_r = a0 + a2;
            else if (warp_id == 1) out_r = a1 + a3;
            else if (warp_id == 2) out_r = a0 - a2;
            else                   out_r = a1 - a3;
            out_r *= inv_sq;
            if constexpr (INVERSE) out_r *= sgn[r];
            v[r] = out_r;
        }
        if constexpr (E == 4) st_y4<X_DT>(yr, j0, v);
        else                  st_y8<X_DT>(yr, j0, v);

        if (m + gridDim.y < M) __syncthreads();
    }
}

// Runtime low-rank U element loader (u_mode: 0=W4, 1=W8, 2=FP)
template <int U_MODE, int U_S_DT, bool U_SYM>
__device__ __forceinline__ float ld_u_elem(
    const void* u_weight, const void* u_scales, const void* u_zeros,
    int n, int j, int R, int row_bytes, int g, int g_sh, int n_g, int u_z_dtype
) {
    if constexpr (U_MODE == 2) {
        return ld_x_rt(u_weight, static_cast<int64_t>(n) * R + j, U_S_DT);
    } else {
        constexpr float min_s = (U_S_DT == KIRI_DT_F16) ? 5.960464477539063e-8f : 1e-12f;
        const int gi = fast_div(j, g, g_sh);
        const int64_t sg_idx = static_cast<int64_t>(n) * n_g + gi;
        const float s = fmaxf(ld_scale<U_S_DT>(u_scales, sg_idx), min_s);
        if constexpr (U_MODE == 0) {
            const uint8_t* qw = static_cast<const uint8_t*>(u_weight);
            uint8_t byte = __ldg(qw + static_cast<int64_t>(n) * row_bytes + (j >> 1));
            int nib = (j & 1) ? (byte >> 4) : (byte & 0x0F);
            const float z = U_SYM ? 8.0f : ld_zero_rt(u_zeros, sg_idx, u_z_dtype);
            return (static_cast<float>(nib) - z) * s;
        } else {
            const int8_t* qw = static_cast<const int8_t*>(u_weight);
            int q = static_cast<int>(__ldg(qw + static_cast<int64_t>(n) * R + j));
            const float z = U_SYM ? 0.0f : ld_zero_rt(u_zeros, sg_idx, u_z_dtype);
            return (static_cast<float>(q) - z) * s;
        }
    }
}

__device__ __forceinline__ float ld_u_elem_rt(
    const void* u_weight, const void* u_scales, const void* u_zeros,
    int n, int j, int R, int row_bytes, int g, int g_sh, int n_g,
    int u_mode, int u_sym, int u_s_dtype, int u_z_dtype
) {
    if (u_mode == 2) {
        return ld_x_rt(u_weight, static_cast<int64_t>(n) * R + j, u_s_dtype);
    }
    const float min_s = (u_s_dtype == KIRI_DT_F16) ? 5.960464477539063e-8f : 1e-12f;
    const int gi = fast_div(j, g, g_sh);
    const int64_t sg_idx = static_cast<int64_t>(n) * n_g + gi;
    const float s = fmaxf(ld_scale_rt(u_scales, sg_idx, u_s_dtype), min_s);
    if (u_mode == 0) {
        const uint8_t* qw = static_cast<const uint8_t*>(u_weight);
        uint8_t byte = __ldg(qw + static_cast<int64_t>(n) * row_bytes + (j >> 1));
        int nib = (j & 1) ? (byte >> 4) : (byte & 0x0F);
        const float z = (u_sym != 0) ? 8.0f : ld_zero_rt(u_zeros, sg_idx, u_z_dtype);
        return (static_cast<float>(nib) - z) * s;
    }
    const int8_t* qw = static_cast<const int8_t*>(u_weight);
    int q = static_cast<int>(__ldg(qw + static_cast<int64_t>(n) * R + j));
    const float z = (u_sym != 0) ? 0.0f : ld_zero_rt(u_zeros, sg_idx, u_z_dtype);
    return (static_cast<float>(q) - z) * s;
}

template <int X_DT, int U_MODE, int U_S_DT, bool U_SYM, int M_CAP>
__global__ void lrq_u_add_small_m_kernel(
    const void* __restrict__ h,
    const void* __restrict__ u_weight,
    const void* __restrict__ u_scales,
    const void* __restrict__ u_zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int M, int n_start, int chunk_n, int y_stride, int R,
    int u_row_bytes, int u_g, int u_g_sh, int u_n_g,
    int u_z_dtype, int b_dtype
) {
    __shared__ float sh_h[M_CAP][64];

    const int tid = threadIdx.x;
    const int nl  = blockIdx.x * 128 + tid;
    const bool active = (nl < chunk_n);
    const int n = n_start + nl;

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    for (int r0 = 0; r0 < R; r0 += 64) {
        const int r_lim = (r0 + 64 <= R) ? 64 : (R - r0);
        const int total = M * r_lim;
        for (int idx = tid; idx < total; idx += 128) {
            int ml = idx / r_lim;
            int rl = idx - ml * r_lim;
            sh_h[ml][rl] = ld_x<X_DT>(h, static_cast<int64_t>(ml) * R + r0 + rl);
        }
        __syncthreads();

        if (active) {
            for (int rl = 0; rl < r_lim; ++rl) {
                float uv = ld_u_elem<U_MODE, U_S_DT, U_SYM>(
                    u_weight, u_scales, u_zeros, n, r0 + rl, R, u_row_bytes, u_g, u_g_sh, u_n_g, u_z_dtype
                );
                #pragma unroll
                for (int m = 0; m < M_CAP; ++m) {
                    if (M_CAP == 1 || m < M) {
                        acc[m] = fmaf(uv, sh_h[m][rl], acc[m]);
                    }
                }
            }
        }
        if (r0 + 64 < R) __syncthreads();
    }

    if (active) {
        const float bv = (bias != nullptr) ? ld_bias_rt(bias, n, b_dtype) : 0.0f;
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (M_CAP == 1 || m < M) {
                int64_t yi = static_cast<int64_t>(m) * y_stride + n;
                st_y<X_DT>(y, yi, ld_x<X_DT>(y, yi) + acc[m] + bv);
            }
        }
    }
}

template <int X_DT, int U_MODE, int U_S_DT, bool U_SYM>
__global__ void lrq_u_add_tiled_kernel(
    const void* __restrict__ h,
    const void* __restrict__ u_weight,
    const void* __restrict__ u_scales,
    const void* __restrict__ u_zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int M, int n_start, int chunk_n, int y_stride, int R,
    int u_row_bytes, int u_g, int u_g_sh, int u_n_g,
    int u_z_dtype, int b_dtype
) {
    // BM = 32, BN = 32; 128 threads/CTA: tx=tid&31 -> n (coalesced y RMW!), ty=tid>>5 -> 8 rows of M.
    __shared__ float sh_h[32][33];

    const int tid = threadIdx.x;
    const int tx  = tid & 31;
    const int ty  = tid >> 5;
    const int m0  = blockIdx.y * 32;
    const int nl  = blockIdx.x * 32 + tx;
    const bool active_n = (nl < chunk_n);
    const int n   = n_start + nl;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int r0 = 0; r0 < R; r0 += 32) {
        const int r_lim = (r0 + 32 <= R) ? 32 : (R - r0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int ml = ty * 8 + i;
            int mg = m0 + ml;
            if (tx < r_lim && mg < M) {
                sh_h[ml][tx] = ld_x<X_DT>(h, static_cast<int64_t>(mg) * R + r0 + tx);
            } else {
                sh_h[ml][tx] = 0.0f;
            }
        }
        __syncthreads();

        if (active_n) {
            const int m_base = ty * 8;
            for (int rl = 0; rl < r_lim; rl += 8) {
                float u_reg[8];
                const int sub = (rl + 8 <= r_lim) ? 8 : (r_lim - rl);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    u_reg[k] = (k < sub) ? ld_u_elem<U_MODE, U_S_DT, U_SYM>(
                        u_weight, u_scales, u_zeros, n, r0 + rl + k, R, u_row_bytes, u_g, u_g_sh, u_n_g, u_z_dtype
                    ) : 0.0f;
                }
                if (sub == 8) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int ml = m_base + i;
                        float a = acc[i];
                        a = fmaf(u_reg[0], sh_h[ml][rl + 0], a);
                        a = fmaf(u_reg[1], sh_h[ml][rl + 1], a);
                        a = fmaf(u_reg[2], sh_h[ml][rl + 2], a);
                        a = fmaf(u_reg[3], sh_h[ml][rl + 3], a);
                        a = fmaf(u_reg[4], sh_h[ml][rl + 4], a);
                        a = fmaf(u_reg[5], sh_h[ml][rl + 5], a);
                        a = fmaf(u_reg[6], sh_h[ml][rl + 6], a);
                        a = fmaf(u_reg[7], sh_h[ml][rl + 7], a);
                        acc[i] = a;
                    }
                } else {
                    for (int k = 0; k < sub; ++k) {
                        float uv = u_reg[k];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[i] = fmaf(uv, sh_h[m_base + i][rl + k], acc[i]);
                        }
                    }
                }
            }
        }
        if (r0 + 32 < R) __syncthreads();
    }

    if (active_n) {
        const float bv = (bias != nullptr) ? ld_bias_rt(bias, n, b_dtype) : 0.0f;
        const int m_base = m0 + ty * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int mg = m_base + i;
            if (mg < M) {
                int64_t yi = static_cast<int64_t>(mg) * y_stride + n;
                st_y<X_DT>(y, yi, ld_x<X_DT>(y, yi) + acc[i] + bv);
            }
        }
    }
}

// True single-pass M == 1 fused E8 + LRQ-U + Bias kernel (ROWS_PER_WARP = 4)
template <int K_LEVEL, int X_DT, int S_DT>
__global__ void e8_lrq_m1_kernel(
    const void* __restrict__ x,
    const void* __restrict__ h,
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scales,
    const void* __restrict__ bias,
    const void* __restrict__ u_weight,
    const void* __restrict__ u_scales,
    const void* __restrict__ u_zeros,
    void* __restrict__ y,
    int N, int K, int B, int row_bytes, int gb, int gb_shift, int n_g,
    int R, int u_row_bytes, int u_g, int u_g_sh, int u_n_g,
    int u_mode, int u_sym, int u_s_dtype, int u_z_dtype, int b_dtype
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n0      = (blockIdx.x * 4 + warp_id) * 4;
    if (n0 >= N) return;

    const bool full4 = (n0 + 4 <= N);
    const bool x_aln = is_aligned(x, 16);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (full4) {
        const uint8_t* r0 = codes + static_cast<int64_t>(n0 + 0) * row_bytes;
        const uint8_t* r1 = codes + static_cast<int64_t>(n0 + 1) * row_bytes;
        const uint8_t* r2 = codes + static_cast<int64_t>(n0 + 2) * row_bytes;
        const uint8_t* r3 = codes + static_cast<int64_t>(n0 + 3) * row_bytes;
        const int64_t s0 = static_cast<int64_t>(n0 + 0) * n_g;
        const int64_t s1 = static_cast<int64_t>(n0 + 1) * n_g;
        const int64_t s2 = static_cast<int64_t>(n0 + 2) * n_g;
        const int64_t s3 = static_cast<int64_t>(n0 + 3) * n_g;

        for (int b = lane; b < B; b += 32) {
            const int j0 = b << 3;
            const int gi = fast_div(b, gb, gb_shift);

            float xv[8];
            if (j0 + 8 <= K) {
                if (x_aln) ld_x8<X_DT, true>(x, j0, xv);
                else       ld_x8<X_DT, false>(x, j0, xv);
            } else {
                int rem = K - j0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) xv[i] = (i < rem) ? ld_x<X_DT>(x, j0 + i) : 0.0f;
            }

            float u4[8];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint8_t* rp = (r == 0) ? r0 : (r == 1) ? r1 : (r == 2) ? r2 : r3;
                const int64_t sr  = (r == 0) ? s0 : (r == 1) ? s1 : (r == 2) ? s2 : s3;
                uint32_t code = unpack_e8_code<K_LEVEL>(rp, b);
                decode_e8_u4<K_LEVEL>(code, u4);
                float d = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) d = fmaf(xv[i], u4[i], d);
                float s_eff = 0.25f * ld_scale<S_DT>(scales, sr + gi);
                if (r == 0)      acc0 = fmaf(d, s_eff, acc0);
                else if (r == 1) acc1 = fmaf(d, s_eff, acc1);
                else if (r == 2) acc2 = fmaf(d, s_eff, acc2);
                else             acc3 = fmaf(d, s_eff, acc3);
            }
        }

        // Fuse LRQ-U dot product into the exact same warp reduction!
        for (int j = lane; j < R; j += 32) {
            float hj = ld_x<X_DT>(h, j);
            acc0 = fmaf(ld_u_elem_rt(u_weight, u_scales, u_zeros, n0 + 0, j, R, u_row_bytes, u_g, u_g_sh, u_n_g, u_mode, u_sym, u_s_dtype, u_z_dtype), hj, acc0);
            acc1 = fmaf(ld_u_elem_rt(u_weight, u_scales, u_zeros, n0 + 1, j, R, u_row_bytes, u_g, u_g_sh, u_n_g, u_mode, u_sym, u_s_dtype, u_z_dtype), hj, acc1);
            acc2 = fmaf(ld_u_elem_rt(u_weight, u_scales, u_zeros, n0 + 2, j, R, u_row_bytes, u_g, u_g_sh, u_n_g, u_mode, u_sym, u_s_dtype, u_z_dtype), hj, acc2);
            acc3 = fmaf(ld_u_elem_rt(u_weight, u_scales, u_zeros, n0 + 3, j, R, u_row_bytes, u_g, u_g_sh, u_n_g, u_mode, u_sym, u_s_dtype, u_z_dtype), hj, acc3);
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) {
            st_y<X_DT>(y, n0 + 0, acc0 + ld_bias_rt(bias, n0 + 0, b_dtype));
            st_y<X_DT>(y, n0 + 1, acc1 + ld_bias_rt(bias, n0 + 1, b_dtype));
            st_y<X_DT>(y, n0 + 2, acc2 + ld_bias_rt(bias, n0 + 2, b_dtype));
            st_y<X_DT>(y, n0 + 3, acc3 + ld_bias_rt(bias, n0 + 3, b_dtype));
        }
    } else {
        const int nrows = N - n0;
        for (int r = 0; r < nrows; ++r) {
            const int n = n0 + r;
            const uint8_t* rp = codes + static_cast<int64_t>(n) * row_bytes;
            const int64_t sr = static_cast<int64_t>(n) * n_g;
            float acc = 0.0f;
            for (int b = lane; b < B; b += 32) {
                const int j0 = b << 3;
                const int gi = fast_div(b, gb, gb_shift);
                uint32_t code = unpack_e8_code<K_LEVEL>(rp, b);
                float u4[8];
                decode_e8_u4<K_LEVEL>(code, u4);
                float d = 0.0f;
                if (j0 + 8 <= K) {
                    float xv[8];
                    ld_x8<X_DT>(x, j0, xv);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d = fmaf(xv[i], u4[i], d);
                } else {
                    int rem = K - j0;
                    for (int i = 0; i < rem; ++i) d = fmaf(ld_x<X_DT>(x, j0 + i), u4[i], d);
                }
                acc = fmaf(d, 0.25f * ld_scale<S_DT>(scales, sr + gi), acc);
            }
            for (int j = lane; j < R; j += 32) {
                float hj = ld_x<X_DT>(h, j);
                acc = fmaf(ld_u_elem_rt(u_weight, u_scales, u_zeros, n, j, R, u_row_bytes, u_g, u_g_sh, u_n_g, u_mode, u_sym, u_s_dtype, u_z_dtype), hj, acc);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) st_y<X_DT>(y, n, acc + ld_bias_rt(bias, n, b_dtype));
        }
    }
}

template <int X_DT, bool INVERSE>
void launch_fwht_bs(
    const void* x, const int8_t* signs, void* y,
    int M, int stride_in, int stride_out, int n_full, int block_size, cudaStream_t stream
) {
    const int grid_y = (M < 65535) ? M : 65535;
    if (block_size == 16) {
        dim3 grid((n_full + 7) / 8, grid_y);
        fwht_warp_kernel<X_DT, 16, INVERSE><<<grid, 128, 0, stream>>>(x, signs, y, M, stride_in, stride_out, n_full);
    } else if (block_size == 32) {
        dim3 grid((n_full + 3) / 4, grid_y);
        fwht_warp_kernel<X_DT, 32, INVERSE><<<grid, 128, 0, stream>>>(x, signs, y, M, stride_in, stride_out, n_full);
    } else if (block_size == 64) {
        dim3 grid((n_full + 3) / 4, grid_y);
        fwht_warp_kernel<X_DT, 64, INVERSE><<<grid, 128, 0, stream>>>(x, signs, y, M, stride_in, stride_out, n_full);
    } else if (block_size == 128) {
        dim3 grid((n_full + 3) / 4, grid_y);
        fwht_warp_kernel<X_DT, 128, INVERSE><<<grid, 128, 0, stream>>>(x, signs, y, M, stride_in, stride_out, n_full);
    } else if (block_size == 256) {
        dim3 grid((n_full + 3) / 4, grid_y);
        fwht_warp_kernel<X_DT, 256, INVERSE><<<grid, 128, 0, stream>>>(x, signs, y, M, stride_in, stride_out, n_full);
    } else if (block_size == 512) {
        dim3 grid(n_full, grid_y);
        fwht_cta_kernel<X_DT, 512, INVERSE><<<grid, 128, 0, stream>>>(x, signs, y, M, stride_in, stride_out);
    } else {
        dim3 grid(n_full, grid_y);
        fwht_cta_kernel<X_DT, 1024, INVERSE><<<grid, 128, 0, stream>>>(x, signs, y, M, stride_in, stride_out);
    }
}

template <int X_DT, int U_MODE, int U_S_DT, bool U_SYM>
void launch_lrq_u_add(
    const void* h, const void* u_weight, const void* u_scales, const void* u_zeros,
    const void* bias, void* y,
    int M, int n_start, int chunk_n, int y_stride, int R,
    int u_row_bytes, int u_g, int u_g_sh, int u_n_g, int u_z_dtype, int b_dtype,
    cudaStream_t stream
) {
    if (M == 1) {
        int grid = (chunk_n + 127) / 128;
        lrq_u_add_small_m_kernel<X_DT, U_MODE, U_S_DT, U_SYM, 1><<<grid, 128, 0, stream>>>(
            h, u_weight, u_scales, u_zeros, bias, y, M, n_start, chunk_n, y_stride, R,
            u_row_bytes, u_g, u_g_sh, u_n_g, u_z_dtype, b_dtype);
    } else if (M <= 4) {
        int grid = (chunk_n + 127) / 128;
        lrq_u_add_small_m_kernel<X_DT, U_MODE, U_S_DT, U_SYM, 4><<<grid, 128, 0, stream>>>(
            h, u_weight, u_scales, u_zeros, bias, y, M, n_start, chunk_n, y_stride, R,
            u_row_bytes, u_g, u_g_sh, u_n_g, u_z_dtype, b_dtype);
    } else if (M <= 8) {
        int grid = (chunk_n + 127) / 128;
        lrq_u_add_small_m_kernel<X_DT, U_MODE, U_S_DT, U_SYM, 8><<<grid, 128, 0, stream>>>(
            h, u_weight, u_scales, u_zeros, bias, y, M, n_start, chunk_n, y_stride, R,
            u_row_bytes, u_g, u_g_sh, u_n_g, u_z_dtype, b_dtype);
    } else {
        dim3 grid((chunk_n + 31) / 32, (M + 31) / 32);
        lrq_u_add_tiled_kernel<X_DT, U_MODE, U_S_DT, U_SYM><<<grid, 128, 0, stream>>>(
            h, u_weight, u_scales, u_zeros, bias, y, M, n_start, chunk_n, y_stride, R,
            u_row_bytes, u_g, u_g_sh, u_n_g, u_z_dtype, b_dtype);
    }
}

// ============================================================================
// 8b. Single-Kernel Fused FWHT -> E8 / W4 / W8 (+ LRQ-U + Bias) Kernels
//     Eliminates intermediate x_rot HBM alloc/write/read (and LRQ launch!).
//     Supports M in [1..4], K <= 8192, K % block_size == 0,
//     block_size in {32, 64, 128, 256}, and (for LRQ) R in [1..512].
// ============================================================================

template <int X_DT, int BS>
__device__ __forceinline__ void fwht_smem_bs(
    const void* __restrict__ x_row,
    const int8_t* __restrict__ signs,
    float* __restrict__ sx,
    int K, int warp_id, int lane
) {
    const int n_blocks = K / BS;
    if constexpr (BS == 32) {
        constexpr float inv_sq = 0.1767766952966369f; // 1 / sqrt(32)
        for (int b = warp_id; b < n_blocks; b += 4) {
            const int j = (b << 5) + lane;
            float v = ld_x<X_DT>(x_row, j) * static_cast<float>(__ldg(signs + j));
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float peer = __shfl_xor_sync(0xFFFFFFFFu, v, d);
                v = (lane & d) ? (peer - v) : (v + peer);
            }
            sx[j] = v * inv_sq;
        }
    } else if constexpr (BS == 64) {
        constexpr float inv_sq = 0.125f; // 1 / sqrt(64)
        for (int b = warp_id; b < n_blocks; b += 4) {
            const int j0 = (b << 6) + (lane << 1);
            float v0 = ld_x<X_DT>(x_row, j0)     * static_cast<float>(__ldg(signs + j0));
            float v1 = ld_x<X_DT>(x_row, j0 + 1) * static_cast<float>(__ldg(signs + j0 + 1));
            float a0 = v0 + v1;
            float a1 = v0 - v1;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float p0 = __shfl_xor_sync(0xFFFFFFFFu, a0, d);
                float p1 = __shfl_xor_sync(0xFFFFFFFFu, a1, d);
                const bool hi = (lane & d) != 0;
                a0 = hi ? (p0 - a0) : (a0 + p0);
                a1 = hi ? (p1 - a1) : (a1 + p1);
            }
            sx[j0]     = a0 * inv_sq;
            sx[j0 + 1] = a1 * inv_sq;
        }
    } else if constexpr (BS == 128) {
        constexpr float inv_sq = 0.08838834764831845f; // 1 / sqrt(128)
        for (int b = warp_id; b < n_blocks; b += 4) {
            const int j0 = (b << 7) + (lane << 2);
            float sgn[4];
            ld_signs4(signs, j0, sgn);
            float v[4];
            ld_x4<X_DT>(x_row, j0, v);
            v[0] *= sgn[0]; v[1] *= sgn[1]; v[2] *= sgn[2]; v[3] *= sgn[3];
            float a0 = v[0] + v[1], a1 = v[0] - v[1];
            float a2 = v[2] + v[3], a3 = v[2] - v[3];
            v[0] = a0 + a2; v[1] = a1 + a3;
            v[2] = a0 - a2; v[3] = a1 - a3;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const bool hi = (lane & d) != 0;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float peer = __shfl_xor_sync(0xFFFFFFFFu, v[r], d);
                    v[r] = hi ? (peer - v[r]) : (v[r] + peer);
                }
            }
            *reinterpret_cast<float4*>(sx + j0) = make_float4(
                v[0] * inv_sq, v[1] * inv_sq, v[2] * inv_sq, v[3] * inv_sq
            );
        }
    } else {
        // BS == 256
        constexpr float inv_sq = 0.0625f; // 1 / sqrt(256)
        for (int b = warp_id; b < n_blocks; b += 4) {
            const int j0 = (b << 8) + (lane << 3);
            float sgn[8];
            ld_signs8(signs, j0, sgn);
            float v[8];
            ld_x8<X_DT>(x_row, j0, v);
            #pragma unroll
            for (int r = 0; r < 8; ++r) v[r] *= sgn[r];
            float t0 = v[0] + v[1], t1 = v[0] - v[1];
            float t2 = v[2] + v[3], t3 = v[2] - v[3];
            float t4 = v[4] + v[5], t5 = v[4] - v[5];
            float t6 = v[6] + v[7], t7 = v[6] - v[7];
            float u0 = t0 + t2, u1 = t1 + t3, u2 = t0 - t2, u3 = t1 - t3;
            float u4 = t4 + t6, u5 = t5 + t7, u6 = t4 - t6, u7 = t5 - t7;
            v[0] = u0 + u4; v[1] = u1 + u5; v[2] = u2 + u6; v[3] = u3 + u7;
            v[4] = u0 - u4; v[5] = u1 - u5; v[6] = u2 - u6; v[7] = u3 - u7;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const bool hi = (lane & d) != 0;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float peer = __shfl_xor_sync(0xFFFFFFFFu, v[r], d);
                    v[r] = hi ? (peer - v[r]) : (v[r] + peer);
                }
            }
            *reinterpret_cast<float4*>(sx + j0) = make_float4(
                v[0] * inv_sq, v[1] * inv_sq, v[2] * inv_sq, v[3] * inv_sq
            );
            *reinterpret_cast<float4*>(sx + j0 + 4) = make_float4(
                v[4] * inv_sq, v[5] * inv_sq, v[6] * inv_sq, v[7] * inv_sq
            );
        }
    }
}

template <int X_DT>
__device__ __forceinline__ void fwht_load_and_transform_smem(
    const void* __restrict__ x_row,
    const int8_t* __restrict__ signs,
    float* __restrict__ sx,
    int K, int block_size, int warp_id, int lane
) {
    if (block_size == 128) {
        fwht_smem_bs<X_DT, 128>(x_row, signs, sx, K, warp_id, lane);
    } else if (block_size == 64) {
        fwht_smem_bs<X_DT, 64>(x_row, signs, sx, K, warp_id, lane);
    } else if (block_size == 256) {
        fwht_smem_bs<X_DT, 256>(x_row, signs, sx, K, warp_id, lane);
    } else {
        fwht_smem_bs<X_DT, 32>(x_row, signs, sx, K, warp_id, lane);
    }
}

template <int K_LEVEL, int X_DT, int S_DT>
__global__ void fwht_e8_linear_kernel(
    const void* __restrict__ x,
    const int8_t* __restrict__ signs,
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scales,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int N, int K, int B, int row_bytes,
    int gb, int gb_shift, int n_g,
    int block_size, int b_dtype
) {
    extern __shared__ float4 smem_f4[];
    float* sx = reinterpret_cast<float*>(smem_f4);

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int m       = blockIdx.y;
    const int n       = blockIdx.x * 4 + warp_id;

    const void* x_row = row_ptr_const<X_DT>(x, static_cast<int64_t>(m) * K);
    fwht_load_and_transform_smem<X_DT>(x_row, signs, sx, K, block_size, warp_id, lane);
    __syncthreads();

    if (n >= N) return;

    const uint8_t* row_codes = codes + static_cast<int64_t>(n) * row_bytes;
    const int64_t sr = static_cast<int64_t>(n) * n_g;

    float acc = 0.0f;
    for (int b = lane; b < B; b += 32) {
        const int j0 = b << 3;
        const float4 xa = *reinterpret_cast<const float4*>(sx + j0);
        const float4 xb = *reinterpret_cast<const float4*>(sx + j0 + 4);
        const uint32_t code = unpack_e8_code<K_LEVEL>(row_codes, b);
        float u4[8];
        decode_e8_u4<K_LEVEL>(code, u4);
        float d = 0.0f;
        d = fmaf(xa.x, u4[0], d);
        d = fmaf(xa.y, u4[1], d);
        d = fmaf(xa.z, u4[2], d);
        d = fmaf(xa.w, u4[3], d);
        d = fmaf(xb.x, u4[4], d);
        d = fmaf(xb.y, u4[5], d);
        d = fmaf(xb.z, u4[6], d);
        d = fmaf(xb.w, u4[7], d);
        const float s_eff = 0.25f * ld_scale<S_DT>(scales, sr + fast_div(b, gb, gb_shift));
        acc = fmaf(d, s_eff, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        st_y<X_DT>(y, static_cast<int64_t>(m) * N + n, acc + ld_bias_rt(bias, n, b_dtype));
    }
}

template <int K_LEVEL, int X_DT, int S_DT>
__global__ void fwht_e8_lrq_linear_kernel(
    const void* __restrict__ x,
    const int8_t* __restrict__ signs,
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scales,
    const void* __restrict__ h,
    const void* __restrict__ u_weight,
    const void* __restrict__ u_scales,
    const void* __restrict__ u_zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int N, int K, int B, int row_bytes,
    int gb, int gb_shift, int n_g,
    int R, int u_row_bytes, int u_g, int u_g_sh, int u_n_g,
    int block_size, int u_mode, int u_sym,
    int u_s_dtype, int u_z_dtype, int b_dtype
) {
    extern __shared__ float4 smem_f4[];
    float* sx = reinterpret_cast<float*>(smem_f4);
    float* sh = sx + K;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int m       = blockIdx.y;
    const int n       = blockIdx.x * 4 + warp_id;

    const void* x_row = row_ptr_const<X_DT>(x, static_cast<int64_t>(m) * K);
    const void* h_row = row_ptr_const<X_DT>(h, static_cast<int64_t>(m) * R);

    fwht_load_and_transform_smem<X_DT>(x_row, signs, sx, K, block_size, warp_id, lane);
    for (int j = threadIdx.x; j < R; j += 128) {
        sh[j] = ld_x<X_DT>(h_row, j);
    }
    __syncthreads();

    if (n >= N) return;

    const uint8_t* row_codes = codes + static_cast<int64_t>(n) * row_bytes;
    const int64_t sr = static_cast<int64_t>(n) * n_g;

    float acc = 0.0f;
    for (int b = lane; b < B; b += 32) {
        const int j0 = b << 3;
        const float4 xa = *reinterpret_cast<const float4*>(sx + j0);
        const float4 xb = *reinterpret_cast<const float4*>(sx + j0 + 4);
        const uint32_t code = unpack_e8_code<K_LEVEL>(row_codes, b);
        float u4[8];
        decode_e8_u4<K_LEVEL>(code, u4);
        float d = 0.0f;
        d = fmaf(xa.x, u4[0], d);
        d = fmaf(xa.y, u4[1], d);
        d = fmaf(xa.z, u4[2], d);
        d = fmaf(xa.w, u4[3], d);
        d = fmaf(xb.x, u4[4], d);
        d = fmaf(xb.y, u4[5], d);
        d = fmaf(xb.z, u4[6], d);
        d = fmaf(xb.w, u4[7], d);
        const float s_eff = 0.25f * ld_scale<S_DT>(scales, sr + fast_div(b, gb, gb_shift));
        acc = fmaf(d, s_eff, acc);
    }

    for (int j = lane; j < R; j += 32) {
        acc = fmaf(
            ld_u_elem_rt(
                u_weight, u_scales, u_zeros, n, j, R, u_row_bytes,
                u_g, u_g_sh, u_n_g, u_mode, u_sym, u_s_dtype, u_z_dtype
            ),
            sh[j], acc
        );
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        st_y<X_DT>(y, static_cast<int64_t>(m) * N + n, acc + ld_bias_rt(bias, n, b_dtype));
    }
}

template <int X_DT, int S_DT, bool SYM>
__global__ void fwht_w4_linear_kernel(
    const void* __restrict__ x,
    const int8_t* __restrict__ signs,
    const uint8_t* __restrict__ qweight_packed,
    const void* __restrict__ scales,
    const void* __restrict__ zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int N, int K,
    int g, int g_shift, int n_g,
    int block_size, int z_dtype, int b_dtype
) {
    extern __shared__ float4 smem_f4[];
    float* sx = reinterpret_cast<float*>(smem_f4);

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int m       = blockIdx.y;
    const int n       = blockIdx.x * 4 + warp_id;

    const void* x_row = row_ptr_const<X_DT>(x, static_cast<int64_t>(m) * K);
    fwht_load_and_transform_smem<X_DT>(x_row, signs, sx, K, block_size, warp_id, lane);
    __syncthreads();

    if (n >= N) return;

    const int row_bytes = (K + 1) >> 1;
    const uint8_t* w_row = qweight_packed + static_cast<int64_t>(n) * row_bytes;
    const int64_t sr = static_cast<int64_t>(n) * n_g;

    float acc = 0.0f;
    if (g >= 8 && (g & 7) == 0 && is_aligned(w_row, 4)) {
        const int n_ch = K >> 3;
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row);
        for (int ch = lane; ch < n_ch; ch += 32) {
            const int j = ch << 3;
            const int gi = fast_div(j, g, g_shift);
            const float sc = ld_scale<S_DT>(scales, sr + gi);
            const float zp = SYM ? 8.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
            const uint32_t pk = __ldg(w32 + ch);
            const float4 xa = *reinterpret_cast<const float4*>(sx + j);
            const float4 xb = *reinterpret_cast<const float4*>(sx + j + 4);
            const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const float d = dot_x8_u4(xv, pk);
            const float xs = (xa.x + xa.y) + (xa.z + xa.w) + (xb.x + xb.y) + (xb.z + xb.w);
            acc = fmaf(fmaf(-zp, xs, d), sc, acc);
        }
    } else {
        for (int j = lane; j < K; j += 32) {
            const int gi = fast_div(j, g, g_shift);
            const float sc = ld_scale<S_DT>(scales, sr + gi);
            const float zp = SYM ? 8.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
            const uint8_t byte = __ldg(w_row + (j >> 1));
            const float q = static_cast<float>((byte >> ((j & 1) << 2)) & 0x0F);
            acc = fmaf(sx[j], (q - zp) * sc, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        st_y<X_DT>(y, static_cast<int64_t>(m) * N + n, acc + ld_bias_rt(bias, n, b_dtype));
    }
}

template <int X_DT, int S_DT, bool SYM>
__global__ void fwht_w8_linear_kernel(
    const void* __restrict__ x,
    const int8_t* __restrict__ signs,
    const int8_t* __restrict__ qweight,
    const void* __restrict__ scales,
    const void* __restrict__ zeros,
    const void* __restrict__ bias,
    void* __restrict__ y,
    int N, int K,
    int g, int g_shift, int n_g,
    int block_size, int z_dtype, int b_dtype
) {
    extern __shared__ float4 smem_f4[];
    float* sx = reinterpret_cast<float*>(smem_f4);

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int m       = blockIdx.y;
    const int n       = blockIdx.x * 4 + warp_id;

    const void* x_row = row_ptr_const<X_DT>(x, static_cast<int64_t>(m) * K);
    fwht_load_and_transform_smem<X_DT>(x_row, signs, sx, K, block_size, warp_id, lane);
    __syncthreads();

    if (n >= N) return;

    const int8_t* w_row = qweight + static_cast<int64_t>(n) * K;
    const int64_t sr = static_cast<int64_t>(n) * n_g;

    float acc = 0.0f;
    if (g >= 4 && (g & 3) == 0 && is_aligned(w_row, 4)) {
        const int n_ch = K >> 2;
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row);
        for (int ch = lane; ch < n_ch; ch += 32) {
            const int j = ch << 2;
            const int gi = fast_div(j, g, g_shift);
            const float sc = ld_scale<S_DT>(scales, sr + gi);
            const float zp = SYM ? 0.0f : ld_zero_rt(zeros, sr + gi, z_dtype);
            const uint32_t pk = __ldg(w32 + ch);
            const float4 xa = *reinterpret_cast<const float4*>(sx + j);
            const float xv[4] = {xa.x, xa.y, xa.z, xa.w};
            const float d = dot_x4_i8(xv, pk);
            if constexpr (SYM) {
                acc = fmaf(d, sc, acc);
            } else {
                const float xs = (xa.x + xa.y) + (xa.z + xa.w);
                acc = fmaf(fmaf(-zp, xs, d), sc, acc);
            }
        }
    } else {
        for (int j = lane; j < K; j += 32) {
            const int gi = fast_div(j, g, g_shift);
            const float sc = ld_scale<S_DT>(scales, sr + gi);
            const float q = static_cast<float>(__ldg(w_row + j));
            const float w_val = SYM ? (q * sc) : ((q - ld_zero_rt(zeros, sr + gi, z_dtype)) * sc);
            acc = fmaf(sx[j], w_val, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        st_y<X_DT>(y, static_cast<int64_t>(m) * N + n, acc + ld_bias_rt(bias, n, b_dtype));
    }
}

} // namespace

// ============================================================================
// 9. Public C ABI
// ============================================================================
extern "C" {

// Initialize constant/L1 LUT for k=2 (e8_1p0); k in {3..6} are zero-LUT register-ALU.
int kiri_e8_init_tables(cudaStream_t /*stream*/) {
    return ensure_e8_k2_cuda_table();
}

int kiri_w4_linear(
    const void* x,
    const uint8_t* qweight_packed,
    const void* scales,
    const void* zeros,
    const void* bias,
    void* y,
    int M, int N, int K,
    int group_size,
    int symmetric,
    int x_dtype,
    int s_dtype,
    int z_dtype,
    int b_dtype,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (K <= 0) {
        if (x_dtype == KIRI_DT_F32)       launch_zero_or_bias<KIRI_DT_F32>(bias, y, M, N, b_dtype, stream);
        else if (x_dtype == KIRI_DT_F16)  launch_zero_or_bias<KIRI_DT_F16>(bias, y, M, N, b_dtype, stream);
        else if (x_dtype == KIRI_DT_BF16) launch_zero_or_bias<KIRI_DT_BF16>(bias, y, M, N, b_dtype, stream);
        else return -1;
        return static_cast<int>(cudaGetLastError());
    }

    const int g = (group_size <= 0 || group_size >= K) ? K : group_size;
    const int g_sh = pow2_shift(g);
    const int n_g = (K + g - 1) / g;
    const bool sym = (symmetric != 0) || (zeros == nullptr);

    #define DISPATCH_W4(XD, SD)                                                             \
        do {                                                                                \
            if (sym) launch_w4<XD, SD, true>(x, qweight_packed, scales, zeros, bias, y,     \
                                             M, N, K, g, g_sh, n_g, z_dtype, b_dtype, stream); \
            else     launch_w4<XD, SD, false>(x, qweight_packed, scales, zeros, bias, y,    \
                                              M, N, K, g, g_sh, n_g, z_dtype, b_dtype, stream); \
        } while (0)

    if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F16)       DISPATCH_W4(KIRI_DT_F16, KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F32)  DISPATCH_W4(KIRI_DT_F16, KIRI_DT_F32);
    else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F16) DISPATCH_W4(KIRI_DT_BF16, KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F32) DISPATCH_W4(KIRI_DT_BF16, KIRI_DT_F32);
    else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F16)  DISPATCH_W4(KIRI_DT_F32, KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F32)  DISPATCH_W4(KIRI_DT_F32, KIRI_DT_F32);
    else return -1;

    #undef DISPATCH_W4
    return static_cast<int>(cudaGetLastError());
}

int kiri_w8_linear(
    const void* x,
    const int8_t* qweight,
    const void* scales,
    const void* zeros,
    const void* bias,
    void* y,
    int M, int N, int K,
    int group_size,
    int symmetric,
    int x_dtype,
    int s_dtype,
    int z_dtype,
    int b_dtype,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (K <= 0) {
        if (x_dtype == KIRI_DT_F32)       launch_zero_or_bias<KIRI_DT_F32>(bias, y, M, N, b_dtype, stream);
        else if (x_dtype == KIRI_DT_F16)  launch_zero_or_bias<KIRI_DT_F16>(bias, y, M, N, b_dtype, stream);
        else if (x_dtype == KIRI_DT_BF16) launch_zero_or_bias<KIRI_DT_BF16>(bias, y, M, N, b_dtype, stream);
        else return -1;
        return static_cast<int>(cudaGetLastError());
    }

    const int g = (group_size <= 0 || group_size >= K) ? K : group_size;
    const int g_sh = pow2_shift(g);
    const int n_g = (K + g - 1) / g;
    const bool sym = (symmetric != 0) || (zeros == nullptr);

    #define DISPATCH_W8(XD, SD)                                                             \
        do {                                                                                \
            if (sym) launch_w8<XD, SD, true>(x, qweight, scales, zeros, bias, y,            \
                                             M, N, K, g, g_sh, n_g, z_dtype, b_dtype, stream); \
            else     launch_w8<XD, SD, false>(x, qweight, scales, zeros, bias, y,           \
                                              M, N, K, g, g_sh, n_g, z_dtype, b_dtype, stream); \
        } while (0)

    if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F16)       DISPATCH_W8(KIRI_DT_F16, KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F32)  DISPATCH_W8(KIRI_DT_F16, KIRI_DT_F32);
    else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F16) DISPATCH_W8(KIRI_DT_BF16, KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F32) DISPATCH_W8(KIRI_DT_BF16, KIRI_DT_F32);
    else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F16)  DISPATCH_W8(KIRI_DT_F32, KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F32)  DISPATCH_W8(KIRI_DT_F32, KIRI_DT_F32);
    else return -1;

    #undef DISPATCH_W8
    return static_cast<int>(cudaGetLastError());
}

int kiri_e8_linear(
    const void* x,
    const uint8_t* codes,
    const void* scales,
    const void* bias,
    void* y,
    int M, int N, int K,
    int k_level,
    int group_blocks,
    int x_dtype,
    int s_dtype,
    int b_dtype,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (K <= 0) {
        if (x_dtype == KIRI_DT_F32)       launch_zero_or_bias<KIRI_DT_F32>(bias, y, M, N, b_dtype, stream);
        else if (x_dtype == KIRI_DT_F16)  launch_zero_or_bias<KIRI_DT_F16>(bias, y, M, N, b_dtype, stream);
        else if (x_dtype == KIRI_DT_BF16) launch_zero_or_bias<KIRI_DT_BF16>(bias, y, M, N, b_dtype, stream);
        else return -1;
        return static_cast<int>(cudaGetLastError());
    }
    if (k_level < 2 || k_level > 6) return -2;
    if (k_level == 2) {
        int rc_tbl = ensure_e8_k2_cuda_table();
        if (rc_tbl != 0) return rc_tbl;
    }

    const int B = (K + 7) / 8;
    const int gb = (group_blocks <= 0 || group_blocks >= B) ? B : group_blocks;
    const int gb_sh = pow2_shift(gb);
    const int n_g = (B + gb - 1) / gb;
    const int row_bytes = (B * (4 * k_level) + 7) / 8;

    #define DISPATCH_E8_K(KL)                                                                  \
        do {                                                                                   \
            if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F16)                              \
                launch_e8<KL, KIRI_DT_F16, KIRI_DT_F16>(x, codes, scales, bias, y, M, N, K, B, row_bytes, gb, gb_sh, n_g, b_dtype, stream); \
            else if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F32)                         \
                launch_e8<KL, KIRI_DT_F16, KIRI_DT_F32>(x, codes, scales, bias, y, M, N, K, B, row_bytes, gb, gb_sh, n_g, b_dtype, stream); \
            else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F16)                        \
                launch_e8<KL, KIRI_DT_BF16, KIRI_DT_F16>(x, codes, scales, bias, y, M, N, K, B, row_bytes, gb, gb_sh, n_g, b_dtype, stream); \
            else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F32)                        \
                launch_e8<KL, KIRI_DT_BF16, KIRI_DT_F32>(x, codes, scales, bias, y, M, N, K, B, row_bytes, gb, gb_sh, n_g, b_dtype, stream); \
            else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F16)                         \
                launch_e8<KL, KIRI_DT_F32, KIRI_DT_F16>(x, codes, scales, bias, y, M, N, K, B, row_bytes, gb, gb_sh, n_g, b_dtype, stream); \
            else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F32)                         \
                launch_e8<KL, KIRI_DT_F32, KIRI_DT_F32>(x, codes, scales, bias, y, M, N, K, B, row_bytes, gb, gb_sh, n_g, b_dtype, stream); \
            else return -1;                                                                    \
        } while (0)

    if (k_level == 2)      DISPATCH_E8_K(2);
    else if (k_level == 3) DISPATCH_E8_K(3);
    else if (k_level == 4) DISPATCH_E8_K(4);
    else if (k_level == 5) DISPATCH_E8_K(5);
    else                   DISPATCH_E8_K(6);

    #undef DISPATCH_E8_K
    return static_cast<int>(cudaGetLastError());
}

int kiri_w4_dequant_rows(
    const uint8_t* qweight_packed,
    const void* scales,
    const void* zeros,
    void* dst,
    int n_start, int chunk_n, int N, int K,
    int group_size,
    int symmetric,
    int dst_dtype,
    int s_dtype,
    int z_dtype,
    cudaStream_t stream
) {
    if (n_start < 0 || N < 0) return -2;
    if (chunk_n <= 0 || K <= 0 || n_start >= N) return 0;
    if (qweight_packed == nullptr || scales == nullptr || dst == nullptr) return -2;

    const int g = (group_size <= 0 || group_size >= K) ? K : group_size;
    const int g_sh = pow2_shift(g);
    const int n_g = (K + g - 1) / g;
    const bool sym = (symmetric != 0) || (zeros == nullptr);
    if (!sym && z_dtype != KIRI_DT_F16 && z_dtype != KIRI_DT_F32 && z_dtype != KIRI_DT_I8) return -1;

    #define DISPATCH_W4_DEQ(XD, SD)                                                                       \
        do {                                                                                              \
            if (sym) launch_w4_dequant_rows<XD, SD, true>(qweight_packed, scales, zeros, dst,             \
                                                          n_start, chunk_n, N, K, g, g_sh, n_g, z_dtype, stream); \
            else     launch_w4_dequant_rows<XD, SD, false>(qweight_packed, scales, zeros, dst,            \
                                                           n_start, chunk_n, N, K, g, g_sh, n_g, z_dtype, stream); \
        } while (0)

    if (dst_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F16)       DISPATCH_W4_DEQ(KIRI_DT_F16, KIRI_DT_F16);
    else if (dst_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F32)  DISPATCH_W4_DEQ(KIRI_DT_F16, KIRI_DT_F32);
    else if (dst_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F16) DISPATCH_W4_DEQ(KIRI_DT_BF16, KIRI_DT_F16);
    else if (dst_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F32) DISPATCH_W4_DEQ(KIRI_DT_BF16, KIRI_DT_F32);
    else if (dst_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F16)  DISPATCH_W4_DEQ(KIRI_DT_F32, KIRI_DT_F16);
    else if (dst_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F32)  DISPATCH_W4_DEQ(KIRI_DT_F32, KIRI_DT_F32);
    else return -1;

    #undef DISPATCH_W4_DEQ
    return static_cast<int>(cudaGetLastError());
}

int kiri_w8_dequant_rows(
    const int8_t* qweight,
    const void* scales,
    const void* zeros,
    void* dst,
    int n_start, int chunk_n, int N, int K,
    int group_size,
    int symmetric,
    int dst_dtype,
    int s_dtype,
    int z_dtype,
    cudaStream_t stream
) {
    if (n_start < 0 || N < 0) return -2;
    if (chunk_n <= 0 || K <= 0 || n_start >= N) return 0;
    if (qweight == nullptr || scales == nullptr || dst == nullptr) return -2;

    const int g = (group_size <= 0 || group_size >= K) ? K : group_size;
    const int g_sh = pow2_shift(g);
    const int n_g = (K + g - 1) / g;
    const bool sym = (symmetric != 0) || (zeros == nullptr);
    if (!sym && z_dtype != KIRI_DT_F16 && z_dtype != KIRI_DT_F32 && z_dtype != KIRI_DT_I8) return -1;

    #define DISPATCH_W8_DEQ(XD, SD)                                                                       \
        do {                                                                                              \
            if (sym) launch_w8_dequant_rows<XD, SD, true>(qweight, scales, zeros, dst,                    \
                                                          n_start, chunk_n, N, K, g, g_sh, n_g, z_dtype, stream); \
            else     launch_w8_dequant_rows<XD, SD, false>(qweight, scales, zeros, dst,                   \
                                                           n_start, chunk_n, N, K, g, g_sh, n_g, z_dtype, stream); \
        } while (0)

    if (dst_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F16)       DISPATCH_W8_DEQ(KIRI_DT_F16, KIRI_DT_F16);
    else if (dst_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F32)  DISPATCH_W8_DEQ(KIRI_DT_F16, KIRI_DT_F32);
    else if (dst_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F16) DISPATCH_W8_DEQ(KIRI_DT_BF16, KIRI_DT_F16);
    else if (dst_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F32) DISPATCH_W8_DEQ(KIRI_DT_BF16, KIRI_DT_F32);
    else if (dst_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F16)  DISPATCH_W8_DEQ(KIRI_DT_F32, KIRI_DT_F16);
    else if (dst_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F32)  DISPATCH_W8_DEQ(KIRI_DT_F32, KIRI_DT_F32);
    else return -1;

    #undef DISPATCH_W8_DEQ
    return static_cast<int>(cudaGetLastError());
}

int kiri_e8_dequant_rows(
    const uint8_t* codes,
    const void* scales,
    void* dst,
    int n_start, int chunk_n, int N, int K,
    int k_level,
    int group_blocks,
    int dst_dtype,
    int s_dtype,
    cudaStream_t stream
) {
    if (n_start < 0 || N < 0) return -2;
    if (k_level < 2 || k_level > 6) return -2;
    if (chunk_n <= 0 || K <= 0 || n_start >= N) return 0;
    if (codes == nullptr || scales == nullptr || dst == nullptr) return -2;
    if (k_level == 2) {
        int rc_tbl = ensure_e8_k2_cuda_table();
        if (rc_tbl != 0) return rc_tbl;
    }

    const int B = (K + 7) / 8;
    const int gb = (group_blocks <= 0 || group_blocks >= B) ? B : group_blocks;
    const int gb_sh = pow2_shift(gb);
    const int n_g = (B + gb - 1) / gb;
    const int row_bytes = (B * (4 * k_level) + 7) / 8;

    #define DISPATCH_E8_DEQ_K(KL)                                                                              \
        do {                                                                                                   \
            if (dst_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F16)                                            \
                launch_e8_dequant_rows<KL, KIRI_DT_F16, KIRI_DT_F16>(codes, scales, dst, n_start, chunk_n, N, K, B, row_bytes, gb, gb_sh, n_g, stream); \
            else if (dst_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F32)                                       \
                launch_e8_dequant_rows<KL, KIRI_DT_F16, KIRI_DT_F32>(codes, scales, dst, n_start, chunk_n, N, K, B, row_bytes, gb, gb_sh, n_g, stream); \
            else if (dst_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F16)                                      \
                launch_e8_dequant_rows<KL, KIRI_DT_BF16, KIRI_DT_F16>(codes, scales, dst, n_start, chunk_n, N, K, B, row_bytes, gb, gb_sh, n_g, stream); \
            else if (dst_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F32)                                      \
                launch_e8_dequant_rows<KL, KIRI_DT_BF16, KIRI_DT_F32>(codes, scales, dst, n_start, chunk_n, N, K, B, row_bytes, gb, gb_sh, n_g, stream); \
            else if (dst_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F16)                                       \
                launch_e8_dequant_rows<KL, KIRI_DT_F32, KIRI_DT_F16>(codes, scales, dst, n_start, chunk_n, N, K, B, row_bytes, gb, gb_sh, n_g, stream); \
            else if (dst_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F32)                                       \
                launch_e8_dequant_rows<KL, KIRI_DT_F32, KIRI_DT_F32>(codes, scales, dst, n_start, chunk_n, N, K, B, row_bytes, gb, gb_sh, n_g, stream); \
            else return -1;                                                                                    \
        } while (0)

    if (k_level == 2)      DISPATCH_E8_DEQ_K(2);
    else if (k_level == 3) DISPATCH_E8_DEQ_K(3);
    else if (k_level == 4) DISPATCH_E8_DEQ_K(4);
    else if (k_level == 5) DISPATCH_E8_DEQ_K(5);
    else                   DISPATCH_E8_DEQ_K(6);

    #undef DISPATCH_E8_DEQ_K
    return static_cast<int>(cudaGetLastError());
}

int kiri_fwht_block(
    const void* x,
    const int8_t* signs,
    void* y,
    int M, int stride_in, int stride_out, int n_head,
    int block_size,
    int inverse,
    int x_dtype,
    cudaStream_t stream
) {
    if (M <= 0 || n_head <= 0) return 0;
    if (x == nullptr || signs == nullptr || y == nullptr) return -2;
    if (block_size != 16 && block_size != 32 && block_size != 64 &&
        block_size != 128 && block_size != 256 && block_size != 512 && block_size != 1024) {
        return -2;
    }
    if ((n_head % block_size) != 0 || stride_in < n_head || stride_out < n_head) return -2;
    const int n_full = n_head / block_size;
    const bool inv = (inverse != 0);

    #define DISPATCH_FWHT(XD)                                                                     \
        do {                                                                                      \
            if (inv) launch_fwht_bs<XD, true>(x, signs, y, M, stride_in, stride_out, n_full, block_size, stream); \
            else     launch_fwht_bs<XD, false>(x, signs, y, M, stride_in, stride_out, n_full, block_size, stream); \
        } while (0)

    if (x_dtype == KIRI_DT_F16)       DISPATCH_FWHT(KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_BF16) DISPATCH_FWHT(KIRI_DT_BF16);
    else if (x_dtype == KIRI_DT_F32)  DISPATCH_FWHT(KIRI_DT_F32);
    else return -1;

    #undef DISPATCH_FWHT
    return static_cast<int>(cudaGetLastError());
}

int kiri_lrq_u_add(
    const void* h,
    const void* u_weight,
    const void* u_scales,
    const void* u_zeros,
    const void* bias,
    void* y,
    int M, int n_start, int chunk_n, int N, int y_stride, int R,
    int u_mode, int u_group_size, int u_symmetric,
    int x_dtype, int u_s_dtype, int u_z_dtype, int b_dtype,
    cudaStream_t stream
) {
    if (M <= 0 || chunk_n <= 0 || N <= 0 || n_start >= N) return 0;
    if (n_start < 0 || R <= 0 || y == nullptr || u_weight == nullptr || h == nullptr) return -2;
    if (u_mode < 0 || u_mode > 2) return -2;
    const int valid_n = (N - n_start < chunk_n) ? (N - n_start) : chunk_n;
    if (valid_n <= 0) return 0;
    if (u_mode != 2 && u_scales == nullptr) return -2;

    const int u_g = (u_group_size <= 0 || u_group_size >= R) ? R : u_group_size;
    const int u_g_sh = pow2_shift(u_g);
    const int u_n_g = (R + u_g - 1) / u_g;
    const int u_row_bytes = (u_mode == 0) ? ((R + 1) >> 1) : R;
    const bool sym = (u_mode == 2) || (u_symmetric != 0) || (u_zeros == nullptr);

    #define DISPATCH_LRQ_U(XD, UM, USD, SYM)                                                      \
        launch_lrq_u_add<XD, UM, USD, SYM>(                                                       \
            h, u_weight, u_scales, u_zeros, bias, y, M, n_start, valid_n, y_stride, R,            \
            u_row_bytes, u_g, u_g_sh, u_n_g, u_z_dtype, b_dtype, stream)

    #define DISPATCH_LRQ_U_XD(XD)                                                                 \
        do {                                                                                      \
            if (u_mode == 2) {                                                                    \
                if (u_s_dtype == KIRI_DT_F16)       DISPATCH_LRQ_U(XD, 2, KIRI_DT_F16, true);     \
                else if (u_s_dtype == KIRI_DT_BF16) DISPATCH_LRQ_U(XD, 2, KIRI_DT_BF16, true);    \
                else if (u_s_dtype == KIRI_DT_F32)  DISPATCH_LRQ_U(XD, 2, KIRI_DT_F32, true);     \
                else return -1;                                                                   \
            } else if (u_mode == 0) {                                                             \
                if (u_s_dtype == KIRI_DT_F16 && sym)       DISPATCH_LRQ_U(XD, 0, KIRI_DT_F16, true);  \
                else if (u_s_dtype == KIRI_DT_F16 && !sym) DISPATCH_LRQ_U(XD, 0, KIRI_DT_F16, false); \
                else if (u_s_dtype == KIRI_DT_F32 && sym)  DISPATCH_LRQ_U(XD, 0, KIRI_DT_F32, true);  \
                else if (u_s_dtype == KIRI_DT_F32 && !sym) DISPATCH_LRQ_U(XD, 0, KIRI_DT_F32, false); \
                else return -1;                                                                   \
            } else {                                                                              \
                if (u_s_dtype == KIRI_DT_F16 && sym)       DISPATCH_LRQ_U(XD, 1, KIRI_DT_F16, true);  \
                else if (u_s_dtype == KIRI_DT_F16 && !sym) DISPATCH_LRQ_U(XD, 1, KIRI_DT_F16, false); \
                else if (u_s_dtype == KIRI_DT_F32 && sym)  DISPATCH_LRQ_U(XD, 1, KIRI_DT_F32, true);  \
                else if (u_s_dtype == KIRI_DT_F32 && !sym) DISPATCH_LRQ_U(XD, 1, KIRI_DT_F32, false); \
                else return -1;                                                                   \
            }                                                                                     \
        } while (0)

    if (x_dtype == KIRI_DT_F16)       DISPATCH_LRQ_U_XD(KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_BF16) DISPATCH_LRQ_U_XD(KIRI_DT_BF16);
    else if (x_dtype == KIRI_DT_F32)  DISPATCH_LRQ_U_XD(KIRI_DT_F32);
    else return -1;

    #undef DISPATCH_LRQ_U_XD
    #undef DISPATCH_LRQ_U
    return static_cast<int>(cudaGetLastError());
}

int kiri_e8_lrq_m1(
    const void* x,
    const void* h,
    const uint8_t* codes,
    const void* scales,
    const void* bias,
    const void* u_weight,
    const void* u_scales,
    const void* u_zeros,
    void* y,
    int N, int K,
    int k_level, int group_blocks,
    int R, int u_mode, int u_group_size, int u_symmetric,
    int x_dtype, int s_dtype, int u_s_dtype, int u_z_dtype, int b_dtype,
    cudaStream_t stream
) {
    if (N <= 0) return 0;
    if (K <= 0) {
        return kiri_lrq_u_add(
            h, u_weight, u_scales, u_zeros, bias, y,
            1, 0, N, N, N, R, u_mode, u_group_size, u_symmetric,
            x_dtype, u_s_dtype, u_z_dtype, b_dtype, stream);
    }
    if (k_level < 2 || k_level > 6 || u_mode < 0 || u_mode > 2 || R <= 0) return -2;
    if (k_level == 2) {
        int rc_tbl = ensure_e8_k2_cuda_table();
        if (rc_tbl != 0) return rc_tbl;
    }

    const int B = (K + 7) / 8;
    const int gb = (group_blocks <= 0 || group_blocks >= B) ? B : group_blocks;
    const int gb_sh = pow2_shift(gb);
    const int n_g = (B + gb - 1) / gb;
    const int row_bytes = (B * (4 * k_level) + 7) / 8;

    const int u_g = (u_group_size <= 0 || u_group_size >= R) ? R : u_group_size;
    const int u_g_sh = pow2_shift(u_g);
    const int u_n_g = (R + u_g - 1) / u_g;
    const int u_row_bytes = (u_mode == 0) ? ((R + 1) >> 1) : R;
    const int sym_i = (u_mode == 2 || u_symmetric != 0 || u_zeros == nullptr) ? 1 : 0;
    const int grid = (N + 15) / 16;

    #define DISPATCH_E8_LRQ_K(KL)                                                                  \
        do {                                                                                       \
            if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F16)                                  \
                e8_lrq_m1_kernel<KL, KIRI_DT_F16, KIRI_DT_F16><<<grid, 128, 0, stream>>>(          \
                    x, h, codes, scales, bias, u_weight, u_scales, u_zeros, y,                     \
                    N, K, B, row_bytes, gb, gb_sh, n_g, R, u_row_bytes, u_g, u_g_sh, u_n_g,        \
                    u_mode, sym_i, u_s_dtype, u_z_dtype, b_dtype);                                 \
            else if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F32)                             \
                e8_lrq_m1_kernel<KL, KIRI_DT_F16, KIRI_DT_F32><<<grid, 128, 0, stream>>>(          \
                    x, h, codes, scales, bias, u_weight, u_scales, u_zeros, y,                     \
                    N, K, B, row_bytes, gb, gb_sh, n_g, R, u_row_bytes, u_g, u_g_sh, u_n_g,        \
                    u_mode, sym_i, u_s_dtype, u_z_dtype, b_dtype);                                 \
            else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F16)                            \
                e8_lrq_m1_kernel<KL, KIRI_DT_BF16, KIRI_DT_F16><<<grid, 128, 0, stream>>>(         \
                    x, h, codes, scales, bias, u_weight, u_scales, u_zeros, y,                     \
                    N, K, B, row_bytes, gb, gb_sh, n_g, R, u_row_bytes, u_g, u_g_sh, u_n_g,        \
                    u_mode, sym_i, u_s_dtype, u_z_dtype, b_dtype);                                 \
            else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F32)                            \
                e8_lrq_m1_kernel<KL, KIRI_DT_BF16, KIRI_DT_F32><<<grid, 128, 0, stream>>>(         \
                    x, h, codes, scales, bias, u_weight, u_scales, u_zeros, y,                     \
                    N, K, B, row_bytes, gb, gb_sh, n_g, R, u_row_bytes, u_g, u_g_sh, u_n_g,        \
                    u_mode, sym_i, u_s_dtype, u_z_dtype, b_dtype);                                 \
            else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F16)                             \
                e8_lrq_m1_kernel<KL, KIRI_DT_F32, KIRI_DT_F16><<<grid, 128, 0, stream>>>(          \
                    x, h, codes, scales, bias, u_weight, u_scales, u_zeros, y,                     \
                    N, K, B, row_bytes, gb, gb_sh, n_g, R, u_row_bytes, u_g, u_g_sh, u_n_g,        \
                    u_mode, sym_i, u_s_dtype, u_z_dtype, b_dtype);                                 \
            else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F32)                             \
                e8_lrq_m1_kernel<KL, KIRI_DT_F32, KIRI_DT_F32><<<grid, 128, 0, stream>>>(          \
                    x, h, codes, scales, bias, u_weight, u_scales, u_zeros, y,                     \
                    N, K, B, row_bytes, gb, gb_sh, n_g, R, u_row_bytes, u_g, u_g_sh, u_n_g,        \
                    u_mode, sym_i, u_s_dtype, u_z_dtype, b_dtype);                                 \
            else return -1;                                                                        \
        } while (0)

    if (k_level == 2)      DISPATCH_E8_LRQ_K(2);
    else if (k_level == 3) DISPATCH_E8_LRQ_K(3);
    else if (k_level == 4) DISPATCH_E8_LRQ_K(4);
    else if (k_level == 5) DISPATCH_E8_LRQ_K(5);
    else                   DISPATCH_E8_LRQ_K(6);

    #undef DISPATCH_E8_LRQ_K
    return static_cast<int>(cudaGetLastError());
}

int kiri_fwht_e8_linear(
    const void* x,
    const int8_t* signs,
    const uint8_t* codes,
    const void* scales,
    const void* bias,
    void* y,
    int M, int N, int K,
    int k_level,
    int group_blocks,
    int block_size,
    int x_dtype,
    int s_dtype,
    int b_dtype,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 4 || K <= 0 || K > 8192) return -3;
    if (block_size != 32 && block_size != 64 && block_size != 128 && block_size != 256) return -3;
    if ((K % block_size) != 0) return -3;
    if (x == nullptr || signs == nullptr || codes == nullptr || scales == nullptr || y == nullptr) return -2;
    if (k_level < 2 || k_level > 6) return -2;
    if (bias != nullptr && b_dtype != KIRI_DT_F16 && b_dtype != KIRI_DT_BF16 && b_dtype != KIRI_DT_F32) return -1;
    if (k_level == 2) {
        int rc_tbl = ensure_e8_k2_cuda_table();
        if (rc_tbl != 0) return rc_tbl;
    }

    const int B = K >> 3;
    const int gb = (group_blocks <= 0 || group_blocks >= B) ? B : group_blocks;
    const int gb_sh = pow2_shift(gb);
    const int n_g = (B + gb - 1) / gb;
    const int row_bytes = (B * (4 * k_level) + 7) / 8;
    const dim3 grid((N + 3) / 4, M);
    const size_t smem = static_cast<size_t>(K) * sizeof(float);

    #define DISPATCH_FWHT_E8_K(KL)                                                                  \
        do {                                                                                        \
            if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F16)                                   \
                fwht_e8_linear_kernel<KL, KIRI_DT_F16, KIRI_DT_F16><<<grid, 128, smem, stream>>>(   \
                    x, signs, codes, scales, bias, y, N, K, B, row_bytes, gb, gb_sh, n_g, block_size, b_dtype); \
            else if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F32)                              \
                fwht_e8_linear_kernel<KL, KIRI_DT_F16, KIRI_DT_F32><<<grid, 128, smem, stream>>>(   \
                    x, signs, codes, scales, bias, y, N, K, B, row_bytes, gb, gb_sh, n_g, block_size, b_dtype); \
            else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F16)                             \
                fwht_e8_linear_kernel<KL, KIRI_DT_BF16, KIRI_DT_F16><<<grid, 128, smem, stream>>>(  \
                    x, signs, codes, scales, bias, y, N, K, B, row_bytes, gb, gb_sh, n_g, block_size, b_dtype); \
            else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F32)                             \
                fwht_e8_linear_kernel<KL, KIRI_DT_BF16, KIRI_DT_F32><<<grid, 128, smem, stream>>>(  \
                    x, signs, codes, scales, bias, y, N, K, B, row_bytes, gb, gb_sh, n_g, block_size, b_dtype); \
            else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F16)                              \
                fwht_e8_linear_kernel<KL, KIRI_DT_F32, KIRI_DT_F16><<<grid, 128, smem, stream>>>(   \
                    x, signs, codes, scales, bias, y, N, K, B, row_bytes, gb, gb_sh, n_g, block_size, b_dtype); \
            else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F32)                              \
                fwht_e8_linear_kernel<KL, KIRI_DT_F32, KIRI_DT_F32><<<grid, 128, smem, stream>>>(   \
                    x, signs, codes, scales, bias, y, N, K, B, row_bytes, gb, gb_sh, n_g, block_size, b_dtype); \
            else return -1;                                                                         \
        } while (0)

    if (k_level == 2)      DISPATCH_FWHT_E8_K(2);
    else if (k_level == 3) DISPATCH_FWHT_E8_K(3);
    else if (k_level == 4) DISPATCH_FWHT_E8_K(4);
    else if (k_level == 5) DISPATCH_FWHT_E8_K(5);
    else                   DISPATCH_FWHT_E8_K(6);

    #undef DISPATCH_FWHT_E8_K
    return static_cast<int>(cudaGetLastError());
}

int kiri_fwht_e8_lrq_linear(
    const void* x,
    const int8_t* signs,
    const uint8_t* codes,
    const void* scales,
    const void* h,
    const void* u_weight,
    const void* u_scales,
    const void* u_zeros,
    const void* bias,
    void* y,
    int M, int N, int K, int R,
    int k_level, int group_blocks, int block_size,
    int u_mode, int u_group_size, int u_symmetric,
    int x_dtype, int s_dtype, int u_s_dtype, int u_z_dtype, int b_dtype,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 4 || K <= 0 || K > 8192 || R <= 0 || R > 512) return -3;
    if (block_size != 32 && block_size != 64 && block_size != 128 && block_size != 256) return -3;
    if ((K % block_size) != 0) return -3;
    if (x == nullptr || signs == nullptr || codes == nullptr || scales == nullptr ||
        h == nullptr || u_weight == nullptr || y == nullptr) return -2;
    if (k_level < 2 || k_level > 6 || u_mode < 0 || u_mode > 2) return -2;
    if (k_level == 2) {
        int rc_tbl = ensure_e8_k2_cuda_table();
        if (rc_tbl != 0) return rc_tbl;
    }
    if (u_mode == 2) {
        if (u_s_dtype != KIRI_DT_F16 && u_s_dtype != KIRI_DT_BF16 && u_s_dtype != KIRI_DT_F32) return -1;
    } else {
        if (u_scales == nullptr) return -2;
        if (u_s_dtype != KIRI_DT_F16 && u_s_dtype != KIRI_DT_F32) return -1;
        if (u_symmetric == 0 && u_zeros != nullptr &&
            u_z_dtype != KIRI_DT_F16 && u_z_dtype != KIRI_DT_F32 && u_z_dtype != KIRI_DT_I8) return -1;
    }
    if (bias != nullptr && b_dtype != KIRI_DT_F16 && b_dtype != KIRI_DT_BF16 && b_dtype != KIRI_DT_F32) return -1;

    const int B = K >> 3;
    const int gb = (group_blocks <= 0 || group_blocks >= B) ? B : group_blocks;
    const int gb_sh = pow2_shift(gb);
    const int n_g = (B + gb - 1) / gb;
    const int row_bytes = (B * (4 * k_level) + 7) / 8;

    const int u_g = (u_group_size <= 0 || u_group_size >= R) ? R : u_group_size;
    const int u_g_sh = pow2_shift(u_g);
    const int u_n_g = (R + u_g - 1) / u_g;
    const int u_row_bytes = (u_mode == 0) ? ((R + 1) >> 1) : R;
    const int sym_i = (u_mode == 2 || u_symmetric != 0 || u_zeros == nullptr) ? 1 : 0;

    const dim3 grid((N + 3) / 4, M);
    const size_t smem = static_cast<size_t>(K + R) * sizeof(float);

    #define DISPATCH_FWHT_E8_LRQ_K(KL)                                                                  \
        do {                                                                                            \
            if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F16)                                       \
                fwht_e8_lrq_linear_kernel<KL, KIRI_DT_F16, KIRI_DT_F16><<<grid, 128, smem, stream>>>(   \
                    x, signs, codes, scales, h, u_weight, u_scales, u_zeros, bias, y,                   \
                    N, K, B, row_bytes, gb, gb_sh, n_g, R, u_row_bytes, u_g, u_g_sh, u_n_g,             \
                    block_size, u_mode, sym_i, u_s_dtype, u_z_dtype, b_dtype);                          \
            else if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F32)                                  \
                fwht_e8_lrq_linear_kernel<KL, KIRI_DT_F16, KIRI_DT_F32><<<grid, 128, smem, stream>>>(   \
                    x, signs, codes, scales, h, u_weight, u_scales, u_zeros, bias, y,                   \
                    N, K, B, row_bytes, gb, gb_sh, n_g, R, u_row_bytes, u_g, u_g_sh, u_n_g,             \
                    block_size, u_mode, sym_i, u_s_dtype, u_z_dtype, b_dtype);                          \
            else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F16)                                 \
                fwht_e8_lrq_linear_kernel<KL, KIRI_DT_BF16, KIRI_DT_F16><<<grid, 128, smem, stream>>>(  \
                    x, signs, codes, scales, h, u_weight, u_scales, u_zeros, bias, y,                   \
                    N, K, B, row_bytes, gb, gb_sh, n_g, R, u_row_bytes, u_g, u_g_sh, u_n_g,             \
                    block_size, u_mode, sym_i, u_s_dtype, u_z_dtype, b_dtype);                          \
            else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F32)                                 \
                fwht_e8_lrq_linear_kernel<KL, KIRI_DT_BF16, KIRI_DT_F32><<<grid, 128, smem, stream>>>(  \
                    x, signs, codes, scales, h, u_weight, u_scales, u_zeros, bias, y,                   \
                    N, K, B, row_bytes, gb, gb_sh, n_g, R, u_row_bytes, u_g, u_g_sh, u_n_g,             \
                    block_size, u_mode, sym_i, u_s_dtype, u_z_dtype, b_dtype);                          \
            else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F16)                                  \
                fwht_e8_lrq_linear_kernel<KL, KIRI_DT_F32, KIRI_DT_F16><<<grid, 128, smem, stream>>>(   \
                    x, signs, codes, scales, h, u_weight, u_scales, u_zeros, bias, y,                   \
                    N, K, B, row_bytes, gb, gb_sh, n_g, R, u_row_bytes, u_g, u_g_sh, u_n_g,             \
                    block_size, u_mode, sym_i, u_s_dtype, u_z_dtype, b_dtype);                          \
            else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F32)                                  \
                fwht_e8_lrq_linear_kernel<KL, KIRI_DT_F32, KIRI_DT_F32><<<grid, 128, smem, stream>>>(   \
                    x, signs, codes, scales, h, u_weight, u_scales, u_zeros, bias, y,                   \
                    N, K, B, row_bytes, gb, gb_sh, n_g, R, u_row_bytes, u_g, u_g_sh, u_n_g,             \
                    block_size, u_mode, sym_i, u_s_dtype, u_z_dtype, b_dtype);                          \
            else return -1;                                                                             \
        } while (0)

    if (k_level == 2)      DISPATCH_FWHT_E8_LRQ_K(2);
    else if (k_level == 3) DISPATCH_FWHT_E8_LRQ_K(3);
    else if (k_level == 4) DISPATCH_FWHT_E8_LRQ_K(4);
    else if (k_level == 5) DISPATCH_FWHT_E8_LRQ_K(5);
    else                   DISPATCH_FWHT_E8_LRQ_K(6);

    #undef DISPATCH_FWHT_E8_LRQ_K
    return static_cast<int>(cudaGetLastError());
}

int kiri_fwht_w4_linear(
    const void* x,
    const int8_t* signs,
    const uint8_t* qweight_packed,
    const void* scales,
    const void* zeros,
    const void* bias,
    void* y,
    int M, int N, int K,
    int group_size,
    int symmetric,
    int block_size,
    int x_dtype,
    int s_dtype,
    int z_dtype,
    int b_dtype,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 4 || K <= 0 || K > 8192) return -3;
    if (block_size != 32 && block_size != 64 && block_size != 128 && block_size != 256) return -3;
    if ((K % block_size) != 0) return -3;
    if (x == nullptr || signs == nullptr || qweight_packed == nullptr || scales == nullptr || y == nullptr) return -2;

    const int g = (group_size <= 0 || group_size >= K) ? K : group_size;
    const int g_sh = pow2_shift(g);
    const int n_g = (K + g - 1) / g;
    const bool sym = (symmetric != 0) || (zeros == nullptr);
    if (!sym && z_dtype != KIRI_DT_F16 && z_dtype != KIRI_DT_F32 && z_dtype != KIRI_DT_I8) return -1;
    if (bias != nullptr && b_dtype != KIRI_DT_F16 && b_dtype != KIRI_DT_BF16 && b_dtype != KIRI_DT_F32) return -1;

    const dim3 grid((N + 3) / 4, M);
    const size_t smem = static_cast<size_t>(K) * sizeof(float);

    #define DISPATCH_FWHT_W4(XD, SD)                                                                    \
        do {                                                                                            \
            if (sym) fwht_w4_linear_kernel<XD, SD, true><<<grid, 128, smem, stream>>>(                  \
                x, signs, qweight_packed, scales, zeros, bias, y, N, K, g, g_sh, n_g, block_size, z_dtype, b_dtype); \
            else     fwht_w4_linear_kernel<XD, SD, false><<<grid, 128, smem, stream>>>(                 \
                x, signs, qweight_packed, scales, zeros, bias, y, N, K, g, g_sh, n_g, block_size, z_dtype, b_dtype); \
        } while (0)

    if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F16)       DISPATCH_FWHT_W4(KIRI_DT_F16, KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F32)  DISPATCH_FWHT_W4(KIRI_DT_F16, KIRI_DT_F32);
    else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F16) DISPATCH_FWHT_W4(KIRI_DT_BF16, KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F32) DISPATCH_FWHT_W4(KIRI_DT_BF16, KIRI_DT_F32);
    else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F16)  DISPATCH_FWHT_W4(KIRI_DT_F32, KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F32)  DISPATCH_FWHT_W4(KIRI_DT_F32, KIRI_DT_F32);
    else return -1;

    #undef DISPATCH_FWHT_W4
    return static_cast<int>(cudaGetLastError());
}

int kiri_fwht_w8_linear(
    const void* x,
    const int8_t* signs,
    const int8_t* qweight,
    const void* scales,
    const void* zeros,
    const void* bias,
    void* y,
    int M, int N, int K,
    int group_size,
    int symmetric,
    int block_size,
    int x_dtype,
    int s_dtype,
    int z_dtype,
    int b_dtype,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0) return 0;
    if (M > 4 || K <= 0 || K > 8192) return -3;
    if (block_size != 32 && block_size != 64 && block_size != 128 && block_size != 256) return -3;
    if ((K % block_size) != 0) return -3;
    if (x == nullptr || signs == nullptr || qweight == nullptr || scales == nullptr || y == nullptr) return -2;

    const int g = (group_size <= 0 || group_size >= K) ? K : group_size;
    const int g_sh = pow2_shift(g);
    const int n_g = (K + g - 1) / g;
    const bool sym = (symmetric != 0) || (zeros == nullptr);
    if (!sym && z_dtype != KIRI_DT_F16 && z_dtype != KIRI_DT_F32 && z_dtype != KIRI_DT_I8) return -1;
    if (bias != nullptr && b_dtype != KIRI_DT_F16 && b_dtype != KIRI_DT_BF16 && b_dtype != KIRI_DT_F32) return -1;

    const dim3 grid((N + 3) / 4, M);
    const size_t smem = static_cast<size_t>(K) * sizeof(float);

    #define DISPATCH_FWHT_W8(XD, SD)                                                                    \
        do {                                                                                            \
            if (sym) fwht_w8_linear_kernel<XD, SD, true><<<grid, 128, smem, stream>>>(                  \
                x, signs, qweight, scales, zeros, bias, y, N, K, g, g_sh, n_g, block_size, z_dtype, b_dtype); \
            else     fwht_w8_linear_kernel<XD, SD, false><<<grid, 128, smem, stream>>>(                 \
                x, signs, qweight, scales, zeros, bias, y, N, K, g, g_sh, n_g, block_size, z_dtype, b_dtype); \
        } while (0)

    if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F16)       DISPATCH_FWHT_W8(KIRI_DT_F16, KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_F16 && s_dtype == KIRI_DT_F32)  DISPATCH_FWHT_W8(KIRI_DT_F16, KIRI_DT_F32);
    else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F16) DISPATCH_FWHT_W8(KIRI_DT_BF16, KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_BF16 && s_dtype == KIRI_DT_F32) DISPATCH_FWHT_W8(KIRI_DT_BF16, KIRI_DT_F32);
    else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F16)  DISPATCH_FWHT_W8(KIRI_DT_F32, KIRI_DT_F16);
    else if (x_dtype == KIRI_DT_F32 && s_dtype == KIRI_DT_F32)  DISPATCH_FWHT_W8(KIRI_DT_F32, KIRI_DT_F32);
    else return -1;

    #undef DISPATCH_FWHT_W8
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
