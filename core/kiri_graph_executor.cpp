/*
 * kiri_graph_executor.cpp — Static-Arena Graph IR Execution Engine
 *
 * Implements the full public C ABI declared in `include/kiri_runtime.h`:
 *   - Single 64-byte aligned static activation arena allocated at load time
 *     (supports native FP32 and FP16 activation tensors with 2x RAM savings)
 *   - Single 64-byte aligned scratch & weight-conversion chunk buffer allocated at load time
 *   - Pre-compiled flat op table with pre-resolved weight pointers & strides
 *   - Symbolic dynamic dimensions (e.g. sequence length `T`) with zero-realloc shape propagation
 *   - No run allocations by default. Opt-in paged KV grows at page boundaries.
 *   - BLAS-3 acceleration (Apple Accelerate / OpenBLAS CBLAS) + ThreadPool parallelism
 *   - 57 universal ops: linear, e8_linear, w4_linear, w8_linear, shared_fwht,
 *     shared_basis_linear, affine_bypass_ffn, licm_linear, matmul, sdpa,
 *     conv1d, conv2d, conv_transpose1d, rope, cast, layer_norm, rms_norm,
 *     batch_norm, group_norm, silu, gelu, relu, glu, softmax, log_softmax,
 *     add, sub, mul, div, neg, exp, log, sqrt, tanh, sigmoid, pow, scale,
 *     residual_add, where, gather, avg_pool1d, max_pool1d, avg_pool2d,
 *     max_pool2d, reduce_sum, reduce_mean, argmax, embedding, transpose,
 *     reshape, concat, slice, rel_shift, stft, istft, length_regulate,
 *     kv_cache_update.
 */

#include "kiri_common.hpp"
#include "kiri_graph_ir.hpp"
#include "kiri_runtime.h"
#include "kiri_safetensors.hpp"
#include "hal/kiri_device.hpp"
#include "kiri_session_internal.hpp"
#include "kiri_trellis_decode.hpp"

#include "kiri_wasm_compat.hpp"

#if !defined(__wasm__)
#include <cstdio>
#include <fstream>
#endif

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#define KIRI_EXEC_NEON 1
#include <arm_neon.h>
#else
#define KIRI_EXEC_NEON 0
#endif

#if defined(__AVX2__) && defined(__FMA__)
#define KIRI_EXEC_AVX2 1
#include <immintrin.h>
#else
#define KIRI_EXEC_AVX2 0
#endif

#if defined(__wasm__) && defined(__wasm_simd128__)
#include "kiri_wasm_simd.hpp"
#define KIRI_EXEC_WASM_SIMD128 1
#else
#define KIRI_EXEC_WASM_SIMD128 0
#endif

#if !defined(__wasm__)
#if defined(KIRI_USE_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#define KIRI_EXEC_CBLAS 1
#elif defined(KIRI_USE_CBLAS)
#if defined(KIRI_CBLAS_OPENBLAS_HEADER)
#include <openblas/cblas.h>
#else
#include <cblas.h>
#endif
#define KIRI_EXEC_CBLAS 1
#else
#define KIRI_EXEC_CBLAS 0
#endif
#else
#define KIRI_EXEC_CBLAS 0
#endif

namespace kiri {

namespace {

// 64-Byte Aligned Buffer Helpers live in kiri_session_internal.hpp (kiri::alloc_aligned64 / free_aligned64)

// =========================================================================
// Hardware-Accelerated F16 / BF16 <-> F32 Conversion Helpers
// =========================================================================

inline float f16_to_f32(uint16_t h) {
#if KIRI_EXEC_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 f;
    kiri::mem_copy(&f, &h, sizeof(f));
    return static_cast<float>(f);
#elif KIRI_EXEC_AVX2 && defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    kiri::mem_copy(&f, &out, sizeof(f));
    return f;
#endif
}

inline uint16_t f32_to_f16(float f) {
#if KIRI_EXEC_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits;
    kiri::mem_copy(&bits, &h, sizeof(bits));
    return bits;
#elif KIRI_EXEC_AVX2 && defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT));
#else
    uint32_t x;
    kiri::mem_copy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp  = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 255) {
        if (mant != 0) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t sticky = (mant & (round_bit - 1)) != 0 ? 1u : 0u;
        uint32_t h_mant = mant >> shift;
        if ((mant & round_bit) && (sticky || (h_mant & 1u))) h_mant++;
        return static_cast<uint16_t>(sign | h_mant);
    }
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        h_mant++;
        if (h_mant == 0x0400u) {
            h_mant = 0;
            new_exp++;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | h_mant);
#endif
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    kiri::mem_copy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    kiri::mem_copy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void f16_to_f32_buf(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0;
#if KIRI_EXEC_NEON
    for (; i + 8 <= n; i += 8) {
        uint16x8_t h = vld1q_u16(src + i);
        vst1q_f32(dst + i,     vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h))));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i))));
    }
#elif KIRI_EXEC_AVX2 && defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
#elif KIRI_EXEC_WASM_SIMD128
    i = wasm_simd::unpack_f16(src, dst, n);
#endif
    for (; i < n; ++i) dst[i] = f16_to_f32(src[i]);
}

void f32_to_f16_buf(const float* src, uint16_t* dst, size_t n) {
    size_t i = 0;
#if KIRI_EXEC_NEON
    for (; i + 8 <= n; i += 8) {
        uint16x4_t lo = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i)));
        uint16x4_t hi = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i + 4)));
        vst1q_u16(dst + i, vcombine_u16(lo, hi));
    }
    for (; i + 4 <= n; i += 4) {
        vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
    }
#elif KIRI_EXEC_AVX2 && defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
#elif KIRI_EXEC_WASM_SIMD128
    for (; i + 8 <= n; i += 8) wasm_simd::store_float16x8<false>(dst + i, src + i);
#endif
    for (; i < n; ++i) dst[i] = f32_to_f16(src[i]);
}

void bf16_to_f32_buf(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0;
#if KIRI_EXEC_NEON
    for (; i + 4 <= n; i += 4) {
        uint32x4_t u = vshlq_n_u32(vmovl_u16(vld1_u16(src + i)), 16);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(u));
    }
#elif KIRI_EXEC_AVX2
    for (; i + 8 <= n; i += 8) {
        __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u));
    }
#elif KIRI_EXEC_WASM_SIMD128
    for (; i + 4 <= n; i += 4) wasm_v128_store(dst + i, wasm_simd::load_bf16x4(src + i));
#endif
    for (; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

inline void unpack_float16(KiriDType dtype, const uint16_t* src, float* dst, size_t n) {
    if (dtype == KIRI_DTYPE_BF16) bf16_to_f32_buf(src, dst, n);
    else f16_to_f32_buf(src, dst, n);
}

inline void pack_float16(KiriDType dtype, const float* src, uint16_t* dst, size_t n) {
    if (dtype == KIRI_DTYPE_BF16) {
        size_t i = 0;
#if KIRI_EXEC_WASM_SIMD128
        for (; i + 8 <= n; i += 8) wasm_simd::store_float16x8<true>(dst + i, src + i);
#endif
        for (; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
    } else {
        f32_to_f16_buf(src, dst, n);
    }
}

inline float read_weight_f32(const uint8_t* ptr, KiriDType dt, size_t idx) {
    switch (dt) {
        case KIRI_DTYPE_F32:  return reinterpret_cast<const float*>(ptr)[idx];
        case KIRI_DTYPE_F16:  return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
        case KIRI_DTYPE_BF16: return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
        case KIRI_DTYPE_I8:   return static_cast<float>(reinterpret_cast<const int8_t*>(ptr)[idx]);
        case KIRI_DTYPE_U8:   return static_cast<float>(ptr[idx]);
        default:              return 0.0f;
    }
}

#if KIRI_EXEC_WASM_SIMD128
inline v128_t read_float4_wasm(const uint8_t* ptr, KiriDType dt, size_t idx) {
    if (dt == KIRI_DTYPE_F32) return wasm_v128_load(reinterpret_cast<const float*>(ptr) + idx);
    if (dt == KIRI_DTYPE_F16) return wasm_simd::load_f16x4(reinterpret_cast<const uint16_t*>(ptr) + idx);
    if (dt == KIRI_DTYPE_BF16) return wasm_simd::load_bf16x4(reinterpret_cast<const uint16_t*>(ptr) + idx);
    return wasm_f32x4_make(read_weight_f32(ptr, dt, idx), read_weight_f32(ptr, dt, idx + 1),
                            read_weight_f32(ptr, dt, idx + 2), read_weight_f32(ptr, dt, idx + 3));
}

inline void write_float4_wasm(uint8_t* ptr, KiriDType dt, size_t idx, v128_t values) {
    if (dt == KIRI_DTYPE_F32) {
        wasm_v128_store(reinterpret_cast<float*>(ptr) + idx, values);
    } else {
        const v128_t bits = dt == KIRI_DTYPE_F16 ? wasm_simd::to_f16x4(values) : wasm_simd::to_bf16x4(values);
        wasm_v128_store64_lane(reinterpret_cast<uint16_t*>(ptr) + idx, wasm_u16x8_narrow_i32x4(bits, bits), 0);
    }
}

// Convert a contiguous row once and round only the final result. The
// single-threaded WASM executor can reuse session scratch for wide rows.
// Keep the scalar fallback when the existing workspace is insufficient.
template <typename Fn>
inline bool run_float_rows_wasm(const CompiledOp& op, KiriSession& sess,
                                int start, int end, size_t width, Fn row) {
    const KiriDType xdt = op.in_dtypes[0], ydt = op.out_dtype;
    if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
        const auto* src = reinterpret_cast<const float*>(op.in_ptrs[0]);
        auto* dst = reinterpret_cast<float*>(op.out_ptr);
        for (int m = start; m < end; ++m) row(src + size_t(m) * width, dst + size_t(m) * width);
        return true;
    }
    constexpr size_t local_width = 4096 / sizeof(float);
    alignas(16) float local[local_width];
    float* tmp = width <= local_width ? local : sess.scratch;
    if (ydt != KIRI_DTYPE_F32 && width > local_width && width > sess.scratch_bytes / sizeof(float)) return false;
    for (int m = start; m < end; ++m) {
        const size_t base = size_t(m) * width;
        float* y = ydt == KIRI_DTYPE_F32 ? reinterpret_cast<float*>(op.out_ptr) + base : tmp;
        const float* x = y;
        if (xdt == KIRI_DTYPE_F32) {
            x = reinterpret_cast<const float*>(op.in_ptrs[0]) + base;
        } else {
            unpack_float16(xdt, reinterpret_cast<const uint16_t*>(op.in_ptrs[0]) + base, y, width);
        }
        row(x, y);
        if (ydt != KIRI_DTYPE_F32) {
            pack_float16(ydt, y, reinterpret_cast<uint16_t*>(op.out_ptr) + base, width);
        }
    }
    return true;
}

inline float hmax4_wasm(v128_t v) {
    v = wasm_f32x4_pmax(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));
    v = wasm_f32x4_pmax(v, wasm_i32x4_shuffle(v, v, 1, 0, 3, 2));
    return wasm_f32x4_extract_lane(v, 0);
}

inline float max_row_wasm(const float* x, size_t n) {
    size_t i = 0;
    v128_t v = wasm_f32x4_splat(-kiri::inf_f32());
    for (; i + 4 <= n; i += 4) v = wasm_f32x4_pmax(v, wasm_v128_load(x + i));
    float mx = hmax4_wasm(v);
    for (; i < n; ++i) if (x[i] > mx) mx = x[i];
    return mx;
}

// The FP64 sum stays in ascending index order. SDPA handles fully masked
// rows separately, so its remaining -infinity entries exponentiate to zero.
inline double exp_sum_wasm(const float* x, float* y, size_t n, float mx) {
    double sum = 0.0;
    size_t i = 0;
    const v128_t shift = wasm_f32x4_splat(mx);
    for (; i + 4 <= n; i += 4) {
        const v128_t e = math::exp_f32x4(wasm_f32x4_sub(wasm_v128_load(x + i), shift));
        wasm_v128_store(y + i, e);
        sum += wasm_f32x4_extract_lane(e, 0);
        sum += wasm_f32x4_extract_lane(e, 1);
        sum += wasm_f32x4_extract_lane(e, 2);
        sum += wasm_f32x4_extract_lane(e, 3);
    }
    for (; i < n; ++i) {
        y[i] = math::exp(x[i] - mx);
        sum += y[i];
    }
    return sum;
}

template <bool Attention>
inline void softmax_row_wasm(const float* x, float* y, size_t n, float mx) {
    const double sum = exp_sum_wasm(x, y, n, mx);
    const float inv = Attention && !(sum > 0.0) ? 0.0f : static_cast<float>(1.0 / sum);
    for (size_t i = 0; i < n; ++i) y[i] *= inv;
}

inline v128_t normalized4_wasm(v128_t x, v128_t inv, int i, const TensorView* scale, const TensorView* bias) {
    v128_t v = wasm_f32x4_mul(x, inv);
    if (scale) v = wasm_f32x4_mul(v, read_float4_wasm(scale->ptr, scale->dtype, i));
    if (bias) v = wasm_f32x4_add(v, read_float4_wasm(bias->ptr, bias->dtype, i));
    return v;
}
#endif

// Keep mean and variance reductions in their original FP64 order. Only the
// independent affine outputs are vectorized, also for a residual RMSNorm.
template <bool Centered>
inline void write_normalized_f32(const float* x, float* y, int n, float mean, float inv,
                                 const TensorView* scale, const TensorView* bias) {
    int i = 0;
#if KIRI_EXEC_WASM_SIMD128
    const v128_t center = wasm_f32x4_splat(mean), factor = wasm_f32x4_splat(inv);
    for (; i + 4 <= n; i += 4) {
        v128_t v = wasm_v128_load(x + i);
        if constexpr (Centered) v = wasm_f32x4_sub(v, center);
        wasm_v128_store(y + i, normalized4_wasm(v, factor, i, scale, bias));
    }
#elif KIRI_EXEC_NEON || KIRI_EXEC_AVX2
    if (!Centered && scale && scale->dtype == KIRI_DTYPE_F32 && !bias) {
        const float* w = reinterpret_cast<const float*>(scale->ptr);
#if KIRI_EXEC_NEON
        const float32x4_t factor = vdupq_n_f32(inv);
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(y + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), factor), vld1q_f32(w + i)));
        }
#elif KIRI_EXEC_AVX2
        const __m256 factor = _mm256_set1_ps(inv);
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), factor),
                                                   _mm256_loadu_ps(w + i)));
        }
#endif
    }
#endif
    for (; i < n; ++i) {
        float v = (Centered ? x[i] - mean : x[i]) * inv;
        if (scale) v *= read_weight_f32(scale->ptr, scale->dtype, i);
        if (bias) v += read_weight_f32(bias->ptr, bias->dtype, i);
        y[i] = v;
    }
}

inline float read_act_f32(const uint8_t* ptr, KiriDType dt, size_t idx) {
    if (dt == KIRI_DTYPE_F32) return reinterpret_cast<const float*>(ptr)[idx];
    if (dt == KIRI_DTYPE_F16) return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    if (dt == KIRI_DTYPE_BF16) return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    return 0.0f;
}

inline void write_act_f32(uint8_t* ptr, KiriDType dt, size_t idx, float v) {
    if (dt == KIRI_DTYPE_F32) reinterpret_cast<float*>(ptr)[idx] = v;
    else if (dt == KIRI_DTYPE_F16) reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_f16(v);
    else if (dt == KIRI_DTYPE_BF16) reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(v);
}

// SiLU, GLU and SwiGLU use the same division. Keep the optional output
// multiplication after it, with the same rounding as the scalar kernels.
inline void sigmoid_gate(const uint8_t* x, const uint8_t* gate, const uint8_t* up,
                         uint8_t* y, int n, KiriDType dt, KiriDType out_dt) {
    int i = 0;
#if KIRI_EXEC_WASM_SIMD128
    auto apply = [&](KiriDType in_type, KiriDType out_type) {
        const v128_t one = wasm_f32x4_splat(1.0f);
        for (; i + 4 <= n; i += 4) {
            const v128_t g = read_float4_wasm(gate, in_type, i);
            const v128_t e = math::exp_f32x4(wasm_f32x4_neg(g));
            const v128_t a = x ? (x == gate ? g : read_float4_wasm(x, in_type, i)) : one;
            v128_t value = wasm_f32x4_div(a, wasm_f32x4_add(one, e));
            if (up) value = wasm_f32x4_mul(value, read_float4_wasm(up, in_type, i));
            write_float4_wasm(y, out_type, i, value);
        }
    };
    if (dt == KIRI_DTYPE_F32 && out_dt == KIRI_DTYPE_F32) apply(KIRI_DTYPE_F32, KIRI_DTYPE_F32);
    else apply(dt, out_dt);
#endif
    if (dt == KIRI_DTYPE_F32 && out_dt == KIRI_DTYPE_F32) {
        const auto* a = reinterpret_cast<const float*>(x);
        const auto* g = reinterpret_cast<const float*>(gate);
        const auto* u = reinterpret_cast<const float*>(up);
        auto* dst = reinterpret_cast<float*>(y);
#if !defined(__wasm__)
        if (n >= 8) i = kiri_cpu::sigmoid_gate_f32(a, g, u, dst, n);
#endif
        for (; i < n; ++i) {
            float value = (a ? a[i] : 1.0f) / (1.0f + math::exp(-g[i]));
            dst[i] = u ? value * u[i] : value;
        }
    } else {
        for (; i < n; ++i) {
            const float a = x ? read_act_f32(x, dt, i) : 1.0f;
            const float value = a / (1.0f + math::exp(-read_act_f32(gate, dt, i)));
            write_act_f32(y, out_dt, i, up ? value * read_act_f32(up, dt, i) : value);
        }
    }
}

inline void write_pad_const(uint8_t* ptr, KiriDType dt, size_t idx, float fval, int64_t ival) {
    switch (dt) {
        case KIRI_DTYPE_F32:  reinterpret_cast<float*>(ptr)[idx] = fval; break;
        case KIRI_DTYPE_F16:  reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_f16(fval); break;
        case KIRI_DTYPE_BF16: reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(fval); break;
        case KIRI_DTYPE_I64:  reinterpret_cast<int64_t*>(ptr)[idx] = ival; break;
        case KIRI_DTYPE_I32:  reinterpret_cast<int32_t*>(ptr)[idx] = static_cast<int32_t>(ival); break;
        case KIRI_DTYPE_I8:   reinterpret_cast<int8_t*>(ptr)[idx] = static_cast<int8_t>(ival); break;
        case KIRI_DTYPE_U8:   ptr[idx] = static_cast<uint8_t>(ival); break;
        default: break;
    }
}

inline bool is_float_dtype(KiriDType dt) {
    return dt == KIRI_DTYPE_F32 || dt == KIRI_DTYPE_F16 || dt == KIRI_DTYPE_BF16;
}

inline int64_t read_index_i64(const uint8_t* ptr, KiriDType dt, size_t idx) {
    switch (dt) {
        case KIRI_DTYPE_I64:  return reinterpret_cast<const int64_t*>(ptr)[idx];
        case KIRI_DTYPE_I32:  return static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
        case KIRI_DTYPE_I8:   return static_cast<int64_t>(reinterpret_cast<const int8_t*>(ptr)[idx]);
        case KIRI_DTYPE_U8:   return static_cast<int64_t>(ptr[idx]);
        case KIRI_DTYPE_F32:  return static_cast<int64_t>(kiri::math::round(reinterpret_cast<const float*>(ptr)[idx]));
        case KIRI_DTYPE_F16:  return static_cast<int64_t>(kiri::math::round(f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx])));
        case KIRI_DTYPE_BF16: return static_cast<int64_t>(kiri::math::round(bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx])));
        default:              return 0;
    }
}

inline void write_integer(uint8_t* ptr, KiriDType dt, size_t idx, int64_t v) {
    switch (dt) {
        case KIRI_DTYPE_I64: reinterpret_cast<int64_t*>(ptr)[idx] = v; break;
        case KIRI_DTYPE_I32: reinterpret_cast<int32_t*>(ptr)[idx] = static_cast<int32_t>(v); break;
        case KIRI_DTYPE_I8:
        case KIRI_DTYPE_U8: ptr[idx] = static_cast<uint8_t>(v); break;
        default: break;
    }
}

inline bool read_cond_bool(const uint8_t* ptr, KiriDType dt, size_t idx) {
    switch (dt) {
        case KIRI_DTYPE_F32:  return reinterpret_cast<const float*>(ptr)[idx] != 0.0f;
        case KIRI_DTYPE_F16:  return f16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]) != 0.0f;
        case KIRI_DTYPE_BF16: return bf16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[idx]) != 0.0f;
        case KIRI_DTYPE_I64:  return reinterpret_cast<const int64_t*>(ptr)[idx] != 0;
        case KIRI_DTYPE_I32:  return reinterpret_cast<const int32_t*>(ptr)[idx] != 0;
        case KIRI_DTYPE_I8:   return reinterpret_cast<const int8_t*>(ptr)[idx] != 0;
        case KIRI_DTYPE_U8:   return ptr[idx] != 0;
        default:              return false;
    }
}

#if KIRI_EXEC_WASM_SIMD128
// Reduce four independent slices in parallel, preserving the FP64 sum
// in ascending axis order. Fall back on unordered sums to preserve the
// original NaN payload when infinities and NaNs occur together.
struct Sum4Wasm {
    v128_t lo = {}, hi = {};

    template <bool Square = false>
    void add(v128_t v, v128_t center = {}) {
        if constexpr (Square) v = wasm_f32x4_sub(v, center);
        auto a = wasm_f64x2_promote_low_f32x4(v);
        auto b = wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(v, v, 2, 3, 2, 3));
        if constexpr (Square) {
            a = wasm_f64x2_mul(a, a);
            b = wasm_f64x2_mul(b, b);
        }
        lo = wasm_f64x2_add(lo, a);
        hi = wasm_f64x2_add(hi, b);
    }
    static v128_t narrow(v128_t a, v128_t b) {
        return wasm_i32x4_shuffle(wasm_f32x4_demote_f64x2_zero(a), wasm_f32x4_demote_f64x2_zero(b), 0, 1, 4, 5);
    }
    v128_t scaled(double factor) const {
        const auto v = wasm_f64x2_splat(factor);
        return narrow(wasm_f64x2_mul(lo, v), wasm_f64x2_mul(hi, v));
    }
};

template <bool Square = false>
inline v128_t reduce4_wasm(const uint8_t* x, KiriDType dt, size_t base,
                            size_t count, size_t stride, double factor, v128_t center = {}) {
    Sum4Wasm sums;
    auto add = [&](v128_t v) { sums.add<Square>(v, center); };
    if (stride == 1) {
        size_t i = 0;
        auto load = [&](size_t j) { return read_float4_wasm(x, dt, base + j * count + i); };
        for (; i + 4 <= count; i += 4) {
            v128_t a = load(0), b = load(1), c = load(2), d = load(3);
            wasm_simd::transpose4(a, b, c, d);
            add(a); add(b); add(c); add(d);
        }
        auto tail = [&](size_t j) { return read_act_f32(x, dt, base + j * count + i); };
        for (; i < count; ++i) add(wasm_f32x4_make(tail(0), tail(1), tail(2), tail(3)));
    } else {
        for (size_t i = 0; i < count; ++i) add(read_float4_wasm(x, dt, base + i * stride));
    }
    return sums.scaled(factor);
}

// Compute the statistics of four independent normalization rows. Each
// lane observes the same FP32 centering and FP64 sum as the scalar row.
template <bool Centered>
inline bool norm_stats_wasm(const CompiledOp& op, size_t base, size_t n, double inv_n,
                            float mean[4], float inv[4]) {
    const uint8_t* x = op.in_ptrs[0];
    const auto dt = op.in_dtypes[0];
    v128_t m = {};
    if constexpr (Centered) m = reduce4_wasm(x, dt, base, n, 1, inv_n);
    const auto v = reduce4_wasm<true>(x, dt, base, n, 1, inv_n, m);
    const auto d = wasm_f32x4_sqrt(wasm_f32x4_add(v, wasm_f32x4_splat(op.f0)));
    if (wasm_v128_any_true(wasm_f32x4_ne(d, d))) return false;
    wasm_v128_store(mean, m);
    wasm_v128_store(inv, wasm_f32x4_div(wasm_f32x4_splat(1.0f), d));
    return true;
}

template <bool Centered>
inline int norm_rows_wasm(const CompiledOp& op, const float* x, float* y, int m, int end, double inv_d) {
    const int d = op.K;
    for (; end - m >= 4; m += 4) {
        float means[4], inv[4];
        if (!norm_stats_wasm<Centered>(op, size_t(m) * d, d, inv_d, means, inv)) break;
        if (d % 4 == 0 && op.w0 && op.w0->dtype != KIRI_DTYPE_F32) {
            // The same four rows use the same low-precision weight vector.
            // Convert that vector once per feature block.
            const auto* w = op.w0;
            const auto* bias = Centered ? op.w1 : nullptr;
            for (int i = 0; i < d; i += 4) {
                const auto scale = read_float4_wasm(w->ptr, w->dtype, i);
                const auto b = bias ? read_float4_wasm(bias->ptr, bias->dtype, i) : wasm_f32x4_splat(0.0f);
                for (int r = 0; r < 4; ++r) {
                    const size_t base = size_t(m + r) * d + i;
                    auto v = wasm_v128_load(x + base);
                    if constexpr (Centered) v = wasm_f32x4_sub(v, wasm_f32x4_splat(means[r]));
                    v = wasm_f32x4_mul(wasm_f32x4_mul(v, wasm_f32x4_splat(inv[r])), scale);
                    wasm_v128_store(y + base, bias ? wasm_f32x4_add(v, b) : v);
                }
            }
            continue;
        }
        for (int r = 0; r < 4; ++r) {
            const size_t base = size_t(m + r) * d;
            write_normalized_f32<Centered>(x + base, y + base, d, means[r], inv[r], op.w0,
                                            Centered ? op.w1 : nullptr);
        }
    }
    return m;
}

// A log-softmax sums double-precision exponentials. Keep the scalar
// subnormal path for the rare tail outside the normal exponent range.
inline v128_t log_softmax_exp2_wasm(v128_t v) {
    if (wasm_v128_any_true(wasm_f64x2_lt(v, wasm_f64x2_splat(-708.0)))) {
        return wasm_f64x2_make(math::exp(wasm_f64x2_extract_lane(v, 0)),
                               math::exp(wasm_f64x2_extract_lane(v, 1)));
    }
    return math::exp_f64_pair(v);
}

inline bool log_softmax_row_wasm(const CompiledOp& op, size_t base, size_t n) {
    const uint8_t* x = op.in_ptrs[0];
    const auto dt = op.in_dtypes[0];
    auto load = [&](size_t i) { return read_float4_wasm(x, dt, base + i); };
    auto read = [&](size_t i) { return read_act_f32(x, dt, base + i); };
    size_t i = 0;
    v128_t v = wasm_f32x4_splat(-inf_f32());
    for (; i + 4 <= n; i += 4) v = wasm_f32x4_pmax(v, load(i));
    float mx = hmax4_wasm(v);
    for (; i < n; ++i) if (read(i) > mx) mx = read(i);
    const v128_t shift = wasm_f32x4_splat(mx);
    double sum = 0.0;
    auto accumulate = [&](v128_t t) {
        const auto e = log_softmax_exp2_wasm(wasm_f64x2_promote_low_f32x4(t));
        sum += wasm_f64x2_extract_lane(e, 0);
        sum += wasm_f64x2_extract_lane(e, 1);
    };
    for (i = 0; i + 4 <= n; i += 4) {
        const auto t = wasm_f32x4_sub(load(i), shift);
        accumulate(t);
        accumulate(wasm_i32x4_shuffle(t, t, 2, 3, 2, 3));
    }
    for (; i < n; ++i) sum += math::exp(static_cast<double>(read(i) - mx));
    if (sum != sum) return false;
    const float lse = static_cast<float>(static_cast<double>(mx) + math::log(sum));
    for (i = 0; i + 4 <= n; i += 4)
        write_float4_wasm(op.out_ptr, op.out_dtype, base + i, wasm_f32x4_sub(load(i), wasm_f32x4_splat(lse)));
    for (; i < n; ++i) write_act_f32(op.out_ptr, op.out_dtype, base + i, read(i) - lse);
    return true;
}

template <bool Log>
inline bool softmax_columns4_wasm(const CompiledOp& op, size_t base, size_t count, size_t stride) {
    auto load = [&](size_t i) { return read_float4_wasm(op.in_ptrs[0], op.in_dtypes[0], base + i * stride); };
    v128_t mx = wasm_f32x4_splat(-inf_f32());
    v128_t unordered = {};
    for (size_t i = 0; i < count; ++i) {
        v128_t v = load(i);
        unordered = wasm_v128_or(unordered, wasm_f32x4_ne(v, v));
        mx = wasm_f32x4_pmax(mx, v);
    }
    if (wasm_v128_any_true(unordered)) return false;
    Sum4Wasm sums;
    auto* dst = reinterpret_cast<float*>(op.out_ptr);
    for (size_t i = 0; i < count; ++i) {
        v128_t t = wasm_f32x4_sub(load(i), mx);
        if constexpr (Log) {
            sums.lo = wasm_f64x2_add(sums.lo, log_softmax_exp2_wasm(wasm_f64x2_promote_low_f32x4(t)));
            t = wasm_i32x4_shuffle(t, t, 2, 3, 2, 3);
            sums.hi = wasm_f64x2_add(sums.hi, log_softmax_exp2_wasm(wasm_f64x2_promote_low_f32x4(t)));
        } else {
            const auto e = math::exp_f32x4(t);
            sums.add(e);
            if (op.out_dtype == KIRI_DTYPE_F32) wasm_v128_store(dst + base + i * stride, e);
        }
    }
    v128_t norm;
    if constexpr (Log) {
        auto lse = [](v128_t m, v128_t s) {
            return wasm_f64x2_add(wasm_f64x2_promote_low_f32x4(m),
                wasm_f64x2_make(math::log(wasm_f64x2_extract_lane(s, 0)), math::log(wasm_f64x2_extract_lane(s, 1))));
        };
        norm = Sum4Wasm::narrow(lse(mx, sums.lo), lse(wasm_i32x4_shuffle(mx, mx, 2, 3, 2, 3), sums.hi));
    } else {
        const auto one = wasm_f64x2_splat(1.0);
        norm = Sum4Wasm::narrow(wasm_f64x2_div(one, sums.lo), wasm_f64x2_div(one, sums.hi));
    }
    for (size_t i = 0; i < count; ++i) {
        const size_t idx = base + i * stride;
        v128_t y;
        if constexpr (Log) {
            y = wasm_f32x4_sub(load(i), norm);
        } else {
            auto v = op.out_dtype == KIRI_DTYPE_F32 ? wasm_v128_load(dst + idx)
                                                     : math::exp_f32x4(wasm_f32x4_sub(load(i), mx));
            y = wasm_f32x4_mul(v, norm);
        }
        write_float4_wasm(op.out_ptr, op.out_dtype, idx, y);
    }
    return true;
}

// Argmax returns the first NaN. Greedy generation compares strictly greater
// logits, so a NaN can only win if it is the first element.
template <bool PreferNaN>
inline size_t argmax_row_wasm(const uint8_t* x, KiriDType dt, size_t base, size_t n) {
    const float first = read_act_f32(x, dt, base);
    if (first != first) return 0;
    v128_t mx = wasm_f32x4_splat(first), index = {}, pos = wasm_i32x4_make(0, 1, 2, 3);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const auto v = read_float4_wasm(x, dt, base + i);
        if constexpr (PreferNaN) {
            const unsigned nan = wasm_i32x4_bitmask(wasm_f32x4_ne(v, v));
            if (nan) return i + __builtin_ctz(nan);
        }
        index = wasm_v128_bitselect(pos, index, wasm_f32x4_gt(v, mx));
        mx = wasm_f32x4_pmax(mx, v);
        pos = wasm_i32x4_add(pos, wasm_i32x4_splat(4));
    }
    float top = first;
    size_t best = 0;
    auto take = [&](float v, size_t j) {
        if (v > top || (v == top && j < best)) { top = v; best = j; }
    };
    take(wasm_f32x4_extract_lane(mx, 0), wasm_u32x4_extract_lane(index, 0));
    take(wasm_f32x4_extract_lane(mx, 1), wasm_u32x4_extract_lane(index, 1));
    take(wasm_f32x4_extract_lane(mx, 2), wasm_u32x4_extract_lane(index, 2));
    take(wasm_f32x4_extract_lane(mx, 3), wasm_u32x4_extract_lane(index, 3));
    for (; i < n; ++i) {
        const float v = read_act_f32(x, dt, base + i);
        if (PreferNaN && v != v) return i;
        take(v, i);
    }
    return best;
}

inline void argmax_columns4_wasm(const CompiledOp& op, size_t base, size_t count, size_t stride, int64_t* out) {
    auto load = [&](size_t i) { return read_float4_wasm(op.in_ptrs[0], op.in_dtypes[0], base + i * stride); };
    v128_t mx = load(0), index = {};
    for (size_t i = 1; i < count; ++i) {
        const auto v = load(i);
        const auto take = wasm_v128_andnot(wasm_f32x4_eq(mx, mx), wasm_f32x4_le(v, mx));
        index = wasm_v128_bitselect(wasm_i32x4_splat(i), index, take);
        mx = wasm_v128_bitselect(v, mx, take);
    }
    wasm_v128_store(out, wasm_u64x2_extend_low_u32x4(index));
    wasm_v128_store(out + 2, wasm_u64x2_extend_high_u32x4(index));
}
// Four adjacent pooling windows share a row and a divisor in the
// horizontal interior. Keep the original boundary and ceil-mode handling.
template <bool Average>
inline bool pool4_wasm(const CompiledOp& op, size_t src, size_t dst, int wi, int hi, bool spatial) {
    const int width = spatial ? op.W_in : op.L_in;
    const int height = spatial ? op.H_in : 1;
    const int rows = spatial ? op.K_h : 1;
    if (wi < 0 || op.stride_w > 2) return false;
    if (int64_t(wi) + 3 * op.stride_w + int64_t(op.K_w - 1) * op.dil_w >= width) return false;
    Sum4Wasm sums;
    v128_t mx = wasm_f32x4_splat(-inf_f32());
    auto update = [&](v128_t v) {
        if constexpr (Average) sums.add(v);
        else mx = wasm_f32x4_pmax(mx, v);
    };
    int valid = 0;
    for (int kh = 0; kh < rows; ++kh) {
        const int h = hi + kh * op.dil_h;
        if (h < 0 || h >= height) continue;
        valid += op.K_w;
        const size_t start = src + size_t(h) * width + wi;
        auto load = [&](int j) { return read_float4_wasm(op.in_ptrs[0], op.in_dtypes[0], start + j); };
        if (op.stride_w == 1) {
            for (int j = 0; j < op.K_w; ++j) update(load(j * op.dil_w));
        } else {
            int j = 0;
            if (op.dil_w == 1) {
                for (; j + 2 <= op.K_w; j += 2) {
                    const auto a = load(j), b = load(j + 4);
                    update(wasm_i32x4_shuffle(a, b, 0, 2, 4, 6));
                    update(wasm_i32x4_shuffle(a, b, 1, 3, 5, 7));
                }
            }
            // Use overlapping loads for the last seven input positions.
            for (; j < op.K_w; ++j) {
                const int col = j * op.dil_w;
                update(wasm_i32x4_shuffle(load(col), load(col + 3), 0, 2, 5, 7));
            }
        }
    }
    if constexpr (Average) {
        int denom = spatial ? op.divisor_override : 0;
        if (!denom) {
            const int padded = spatial ? min_val(rows, height + op.pad_h - hi) : 1;
            denom = op.flag0 ? padded * op.K_w : max_val(1, valid);
        }
        const auto d = wasm_f64x2_splat(denom);
        mx = Sum4Wasm::narrow(wasm_f64x2_div(sums.lo, d), wasm_f64x2_div(sums.hi, d));
        if (wasm_v128_any_true(wasm_f32x4_ne(mx, mx))) return false;
    }
    write_float4_wasm(op.out_ptr, op.out_dtype, dst, mx);
    return true;
}

// A nonzero condition selects the first argument. Ignore the sign of
// floating-point zeros and keep all NaNs true without converting to FP32.
inline v128_t condition4_wasm(const uint8_t* ptr, KiriDType dt, size_t i) {
    v128_t values;
    if (dt == KIRI_DTYPE_I64) {
        const auto* p = reinterpret_cast<const int64_t*>(ptr) + i;
        const v128_t a = wasm_v128_load(p), b = wasm_v128_load(p + 2);
        values = wasm_v128_or(wasm_i32x4_shuffle(a, b, 0, 2, 4, 6),
                              wasm_i32x4_shuffle(a, b, 1, 3, 5, 7));
    } else if (dt == KIRI_DTYPE_F32 || dt == KIRI_DTYPE_I32) {
        values = wasm_v128_load(ptr + i * 4);
        if (dt == KIRI_DTYPE_F32) values = wasm_v128_and(values, wasm_i32x4_splat(0x7fffffff));
    } else if (dt == KIRI_DTYPE_F16 || dt == KIRI_DTYPE_BF16) {
        values = wasm_v128_and(wasm_u32x4_load16x4(ptr + 2 * i), wasm_i32x4_splat(0x7fff));
    } else if (dt == KIRI_DTYPE_I8 || dt == KIRI_DTYPE_U8) {
        values = wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(wasm_v128_load32_zero(ptr + i)));
    } else {
        return wasm_i32x4_splat(0);
    }
    return wasm_i32x4_ne(values, wasm_i32x4_splat(0));
}

// An attention mask is either scalar or contiguous along the KV axis.
inline int mask_row_wasm(float* row, int count, const uint8_t* mask, KiriDType dt,
                         size_t offset, bool repeat) {
    int i = 0;
    if (is_float_dtype(dt)) {
        const float scalar = repeat ? read_act_f32(mask, dt, offset) : 0.0f;
        for (; i + 4 <= count; i += 4) {
            v128_t m = repeat ? wasm_f32x4_splat(scalar) : read_float4_wasm(mask, dt, offset + i);
            wasm_v128_store(row + i, wasm_f32x4_add(wasm_v128_load(row + i), m));
        }
        for (; i < count; ++i) row[i] += repeat ? scalar : read_act_f32(mask, dt, offset + i);
    } else {
        if (repeat) return read_cond_bool(mask, dt, offset) ? count : 0;
        const v128_t neg_inf = wasm_f32x4_splat(-kiri::inf_f32());
        for (; i + 4 <= count; i += 4) {
            v128_t keep = condition4_wasm(mask, dt, offset + i);
            wasm_v128_store(row + i, wasm_v128_bitselect(wasm_v128_load(row + i), neg_inf, keep));
        }
        for (; i < count; ++i) if (!read_cond_bool(mask, dt, offset + i)) row[i] = -kiri::inf_f32();
    }
    return count;
}
#endif

// =========================================================================
// BLAS-3 Accelerated Dense Linear (F32 / F16 / BF16 weights + optional bias)
// =========================================================================

// Bound KV conversion scratch independently of sequence length.
constexpr int kSdpaKvBlock = 32;

// WASM SIMD only packs one four-column panel of FP16/BF16 weights at a time.
static constexpr int KIRI_DENSE_CHUNK_N = KIRI_EXEC_WASM_SIMD128 ? 4 : 256;

void add_bias_rows_f32(float* y, const TensorView* b, int M, int N) {
    if (!b) return;
    const uint8_t* bptr = b->ptr;
    const KiriDType bdt = b->dtype;
    auto run = [&](int m0, int m1) {
        if (bdt == KIRI_DTYPE_F32) {
            const float* bf = reinterpret_cast<const float*>(bptr);
            for (int m = m0; m < m1; ++m) {
                float* ym = y + static_cast<size_t>(m) * N;
                int n = 0;
#if KIRI_EXEC_NEON
                for (; n + 4 <= N; n += 4) {
                    vst1q_f32(ym + n, vaddq_f32(vld1q_f32(ym + n), vld1q_f32(bf + n)));
                }
#elif KIRI_EXEC_AVX2
                for (; n + 8 <= N; n += 8) {
                    _mm256_storeu_ps(ym + n, _mm256_add_ps(_mm256_loadu_ps(ym + n), _mm256_loadu_ps(bf + n)));
                }
#endif
                for (; n < N; ++n) ym[n] += bf[n];
            }
        } else {
            for (int m = m0; m < m1; ++m) {
                float* ym = y + static_cast<size_t>(m) * N;
                for (int n = 0; n < N; ++n) {
                    ym[n] += read_weight_f32(bptr, bdt, static_cast<size_t>(n));
                }
            }
        }
    };
    if (static_cast<size_t>(M) * static_cast<size_t>(N) >= 16384 && M >= 8) {
        kiri_parallel_for(M, 4, run);
    } else {
        run(0, M);
    }
}

void dense_linear_f32(
    const float* x,
    const TensorView* w,
    const TensorView* b,
    float* y,
    int M, int N, int K,
    bool accumulate,
    float* w_chunk
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const KiriDType wdt = w->dtype;
    const uint8_t* wptr = w->ptr;

#if KIRI_EXEC_CBLAS
    const float beta = accumulate ? 1.0f : 0.0f;
    if (wdt == KIRI_DTYPE_F32) {
        const float* wf = reinterpret_cast<const float*>(wptr);
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasTrans,
            M, N, K,
            1.0f, x, K, wf, K,
            beta, y, N
        );
        add_bias_rows_f32(y, b, M, N);
        return;
    }
    if ((wdt == KIRI_DTYPE_F16 || wdt == KIRI_DTYPE_BF16) && w_chunk != nullptr) {
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(wptr);
        for (int n0 = 0; n0 < N; n0 += KIRI_DENSE_CHUNK_N) {
            const int cur_n = kiri::min_val(KIRI_DENSE_CHUNK_N, N - n0);
            auto conv_rows = [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const uint16_t* src = w16 + static_cast<size_t>(n0 + r) * K;
                    float* dst = w_chunk + static_cast<size_t>(r) * K;
                    if (wdt == KIRI_DTYPE_F16) f16_to_f32_buf(src, dst, static_cast<size_t>(K));
                    else bf16_to_f32_buf(src, dst, static_cast<size_t>(K));
                }
            };
            if (cur_n >= 16 && static_cast<size_t>(cur_n) * K >= 8192) {
                kiri_parallel_for(cur_n, 4, conv_rows);
            } else {
                conv_rows(0, cur_n);
            }
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                M, cur_n, K,
                1.0f, x, K, w_chunk, K,
                beta, y + n0, N
            );
        }
        add_bias_rows_f32(y, b, M, N);
        return;
    }
#else
    (void)w_chunk;
#endif

#if !defined(__wasm__)
    if (kiri_cpu::try_matmul_f32(true, M, N, K, x, K, wptr, K, wdt, y, N,
                                  1.f, accumulate ? 1.f : 0.f)) {
        add_bias_rows_f32(y, b, M, N);
        return;
    }
#endif
    // Parallel fallback when CBLAS is unavailable (e.g. WASM or BLAS-free builds)
    const uint8_t* bptr = b ? b->ptr : nullptr;
    const KiriDType bdt = b ? b->dtype : KIRI_DTYPE_F32;
    int half_columns = 0;
#if KIRI_EXEC_WASM_SIMD128
    if ((wdt == KIRI_DTYPE_F16 || wdt == KIRI_DTYPE_BF16) && (M == 1 || w_chunk)) {
        const auto* w16 = reinterpret_cast<const uint16_t*>(wptr);
        for (; half_columns + 4 <= N; half_columns += 4) {
            const int n = half_columns;
            const auto* wn = w16 + static_cast<size_t>(n) * K;
            const v128_t bias = bptr ? read_float4_wasm(bptr, bdt, n) : wasm_f32x4_splat(0.0f);
            if (wdt == KIRI_DTYPE_F16) {
                wasm_simd::dense_16x4<false>(x, wn, y + n, w_chunk, M, N, K, bias, bptr != nullptr, accumulate);
            } else {
                wasm_simd::dense_16x4<true>(x, wn, y + n, w_chunk, M, N, K, bias, bptr != nullptr, accumulate);
            }
        }
        if (half_columns == N) return;
    }
#endif
    auto run_rows = [&](int m0, int m1) {
        if (wdt == KIRI_DTYPE_F32) {
            const float* wf = reinterpret_cast<const float*>(wptr);
#if KIRI_EXEC_WASM_SIMD128
            if (((N | K) & 3) == 0) {
                for (; m0 + 2 <= m1; m0 += 2) {
                    const float* xm = x + static_cast<size_t>(m0) * K;
                    float* ym = y + static_cast<size_t>(m0) * N;
                    for (int n = 0; n < N; n += 4) {
                        const float* wn = wf + static_cast<size_t>(n) * K;
                        const float* rows[4] = {wn, wn + K, wn + 2 * K, wn + 3 * K};
                        v128_t s0, s1;
                        wasm_simd::dot_2x4<true>(xm, xm + K, rows, K, s0, s1);
                        if (bptr) {
                            const v128_t bias = read_float4_wasm(bptr, bdt, n);
                            s0 = wasm_f32x4_add(s0, bias);
                            s1 = wasm_f32x4_add(s1, bias);
                        }
                        if (accumulate) {
                            s0 = wasm_f32x4_add(wasm_v128_load(ym + n), s0);
                            s1 = wasm_f32x4_add(wasm_v128_load(ym + N + n), s1);
                        }
                        wasm_v128_store(ym + n, s0);
                        wasm_v128_store(ym + N + n, s1);
                    }
                }
            }
#endif
            for (int m = m0; m < m1; ++m) {
                const float* xm = x + static_cast<size_t>(m) * K;
                float* ym = y + static_cast<size_t>(m) * N;
                for (int n = 0; n < N; ++n) {
                    const float* wn = wf + static_cast<size_t>(n) * K;
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                    int k = 0;
                    for (; k + 4 <= K; k += 4) {
                        acc0 += xm[k]     * wn[k];
                        acc1 += xm[k + 1] * wn[k + 1];
                        acc2 += xm[k + 2] * wn[k + 2];
                        acc3 += xm[k + 3] * wn[k + 3];
                    }
                    float sum = (acc0 + acc1) + (acc2 + acc3);
                    for (; k < K; ++k) sum += xm[k] * wn[k];
                    if (bptr) sum += read_weight_f32(bptr, bdt, static_cast<size_t>(n));
                    if (accumulate) ym[n] += sum;
                    else ym[n] = sum;
                }
            }
        } else if (wdt == KIRI_DTYPE_F16) {
            const uint16_t* wh = reinterpret_cast<const uint16_t*>(wptr);
            for (int m = m0; m < m1; ++m) {
                const float* xm = x + static_cast<size_t>(m) * K;
                float* ym = y + static_cast<size_t>(m) * N;
                for (int n = half_columns; n < N; ++n) {
                    const uint16_t* wn = wh + static_cast<size_t>(n) * K;
                    float sum = 0.0f;
                    for (int k = 0; k < K; ++k) sum += xm[k] * f16_to_f32(wn[k]);
                    if (bptr) sum += read_weight_f32(bptr, bdt, static_cast<size_t>(n));
                    if (accumulate) ym[n] += sum;
                    else ym[n] = sum;
                }
            }
        } else {
            const uint16_t* wb = reinterpret_cast<const uint16_t*>(wptr);
            for (int m = m0; m < m1; ++m) {
                const float* xm = x + static_cast<size_t>(m) * K;
                float* ym = y + static_cast<size_t>(m) * N;
                for (int n = half_columns; n < N; ++n) {
                    const uint16_t* wn = wb + static_cast<size_t>(n) * K;
                    float sum = 0.0f;
                    for (int k = 0; k < K; ++k) sum += xm[k] * bf16_to_f32(wn[k]);
                    if (bptr) sum += read_weight_f32(bptr, bdt, static_cast<size_t>(n));
                    if (accumulate) ym[n] += sum;
                    else ym[n] = sum;
                }
            }
        }
    };
    if (M >= 4 && static_cast<size_t>(M) * N * K >= 32768) {
        kiri_parallel_for(M, 1, run_rows);
    } else {
        run_rows(0, M);
    }
}

void sgemm_rowmajor(
    bool trans_a, bool trans_b,
    int M, int N, int K,
    float alpha,
    const float* A, int lda,
    const float* B, int ldb,
    float beta,
    float* C, int ldc
) {
#if KIRI_EXEC_CBLAS
    cblas_sgemm(
        CblasRowMajor,
        trans_a ? CblasTrans : CblasNoTrans,
        trans_b ? CblasTrans : CblasNoTrans,
        M, N, K,
        alpha, A, lda, B, ldb,
        beta, C, ldc
    );
#else
#if !defined(__wasm__)
    if (!trans_a && kiri_cpu::try_matmul_f32(trans_b, M, N, K, A, lda, B, ldb,
                                               KIRI_DTYPE_F32, C, ldc, alpha, beta)) return;
#endif
#if KIRI_EXEC_WASM_SIMD128
    const int done = wasm_simd::sgemm_columns(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    if (done == N) return;
    B += trans_b ? static_cast<size_t>(done) * ldb : done;
    C += done;
    N -= done;
#endif
    for (int m = 0; m < M; ++m) {
        auto a = [&](int k) {
            return trans_a ? A[static_cast<size_t>(k) * lda + m] : A[static_cast<size_t>(m) * lda + k];
        };
        float* dst = C + static_cast<size_t>(m) * ldc;
        if (!trans_b && N >= 8) {
            // Accumulate a contiguous tile of B across columns. This preserves
            // k order for each dot product and allows vectorization without BLAS.
            for (int n = 0; n < N; ) {
                constexpr int tile = 64;
                int width = N - n < tile ? N - n : tile;
                alignas(64) float sum[tile]{};
                for (int k = 0; k < K; ++k) {
                    const float* row = B + static_cast<size_t>(k) * ldb + n;
                    float x = a(k);
                    for (int j = 0; j < width; ++j) sum[j] += x * row[j];
                }
                for (int j = 0; j < width; ++j) {
                    float& out = dst[n + j];
                    out = beta == 0.0f ? alpha * sum[j] : beta * out + alpha * sum[j];
                }
                n += width;
            }
        } else {
            for (int n = 0; n < N; ++n) {
                float sum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float b = trans_b ? B[static_cast<size_t>(n) * ldb + k] : B[static_cast<size_t>(k) * ldb + n];
                    sum += a(k) * b;
                }
                dst[n] = beta == 0.0f ? alpha * sum : beta * dst[n] + alpha * sum;
            }
        }
    }
#endif
}

// ActKind, RuntimeShape, SymDim, TensorSymMap, OpKind, LicmSlot live in kiri_session_internal.hpp

void fft_radix2_inplace(const FftPlan& plan, float* re, float* im, bool inverse);

bool build_fft_plan(int n_fft, int win_length, const TensorView* custom_win, FftPlan& plan) {
    if (n_fft <= 0 || n_fft > max_index / 2 || win_length <= 0 || win_length > n_fft) return false;
    if (custom_win && (custom_win->shape.size() != 1 || custom_win->shape[0] != win_length ||
                       !is_float_dtype(custom_win->dtype))) return false;
    plan.n_fft = n_fft;
    const bool radix2 = (n_fft & (n_fft - 1)) == 0;
    int work_n = 1;
    while (work_n < (radix2 ? n_fft : 2 * n_fft - 1)) {
        if (work_n > max_index / 4) return false;
        work_n *= 2;
        ++plan.log2_n;
    }
    if (uint64_t(work_n) * sizeof(float) * (radix2 ? 3u : 7u) > max_buffer_bytes()) return false;
    plan.work_n = work_n;
    // Store the swap pairs directly. Bit reversal is an involution, so
    // the list occupies no more than work_n indices.
    plan.bitrev.reserve(static_cast<size_t>(work_n));
    for (int i = 0; i < work_n; ++i) {
        int r = 0;
        int x = i;
        for (int b = 0; b < plan.log2_n; ++b) {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        if (i < r) {
            plan.bitrev.push_back(i);
            plan.bitrev.push_back(r);
        }
    }

    const int half = work_n / 2;
    plan.cos_tab.resize(static_cast<size_t>(half));
    plan.sin_tab.resize(static_cast<size_t>(half));
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    for (int k = 0; k < half; ++k) {
        double angle = TWO_PI * static_cast<double>(k) / work_n;
        plan.cos_tab[static_cast<size_t>(k)] = static_cast<float>(kiri::math::cos(angle));
        plan.sin_tab[static_cast<size_t>(k)] = static_cast<float>(kiri::math::sin(angle));
    }

    if (!radix2 && n_fft <= 32) {
        plan.short_cos.resize(n_fft);
        plan.short_sin.resize(n_fft);
        for (int k = 0; k < n_fft; ++k) {
            const double angle = TWO_PI * k / n_fft;
            plan.short_cos[k] = math::cos(angle);
            plan.short_sin[k] = math::sin(angle);
        }
    } else if (!radix2) {
        // Bluestein reduces an arbitrary DFT to a linear convolution. The
        // chirp and the Fourier transform of its mirror are session constants.
        plan.chirp_re.resize(n_fft);
        plan.chirp_im.resize(n_fft);
        plan.kernel_re.resize(work_n, 0.0f);
        plan.kernel_im.resize(work_n, 0.0f);
        for (int k = 0; k < n_fft; ++k) {
            const int64_t phase = (int64_t(k) * k) % (2 * n_fft);
            const double angle = TWO_PI * static_cast<double>(phase) / (2 * n_fft);
            const float c = static_cast<float>(math::cos(angle));
            const float s = static_cast<float>(math::sin(angle));
            plan.chirp_re[k] = c;
            plan.chirp_im[k] = -s;
            plan.kernel_re[k] = c;
            plan.kernel_im[k] = s;
            if (k) {
                plan.kernel_re[work_n - k] = c;
                plan.kernel_im[work_n - k] = s;
            }
        }
        fft_radix2_inplace(plan, plan.kernel_re.data(), plan.kernel_im.data(), false);
    }

    plan.window.resize(static_cast<size_t>(n_fft), 0.0f);
    if (custom_win != nullptr) {
        int wlen = static_cast<int>(custom_win->numel());
        if (wlen > n_fft || wlen <= 0) return false;
        int left = (n_fft - wlen) / 2;
        for (int i = 0; i < wlen; ++i) {
            plan.window[static_cast<size_t>(left + i)] = read_weight_f32(custom_win->ptr, custom_win->dtype, static_cast<size_t>(i));
        }
    } else {
        int left = (n_fft - win_length) / 2;
        for (int i = 0; i < win_length; ++i) {
            // Periodic Hann window matching torch.hann_window(win_length, periodic=True)
            double w = win_length == 1 ? 1.0 : 0.5 * (1.0 - kiri::math::cos(TWO_PI * static_cast<double>(i) / win_length));
            plan.window[static_cast<size_t>(left + i)] = static_cast<float>(w);
        }
    }
    return true;
}

// A plan owns a snapshot of its window and transform coefficients. The
// hop and normalization affect frame I/O only. Execution writes session
// scratch, so forward and inverse transforms can share an immutable plan.
KIRI_LOAD_ONLY
int prepare_fft_plan(KiriSession& sess, CompiledOp& op) {
    for (const auto& prev : sess.ops) {
        if (prev.fft_plan_idx >= 0 && prev.stft_n_fft == op.stft_n_fft &&
            prev.stft_win == op.stft_win && prev.w0 == op.w0) {
            op.fft_plan_idx = prev.fft_plan_idx;
            return sess.fft_plans[size_t(op.fft_plan_idx)].work_n;
        }
    }
    FftPlan plan;
    if (!build_fft_plan(op.stft_n_fft, op.stft_win, op.w0, plan)) return 0;
    const int work_n = plan.work_n;
    op.fft_plan_idx = static_cast<int>(sess.fft_plans.size());
    sess.fft_plans.push_back(kiri::move_val(plan));
    return work_n;
}

// The freestanding executor runs all batches on one thread. Its overlap-add
// and transform buffers are overwritten or cleared before every batch.
#if defined(__wasm__)
constexpr bool kSerialFft = true;
#else
constexpr bool kSerialFft = false;
#endif

#if KIRI_EXEC_WASM_SIMD128
// Run four independent complex butterflies without changing the order of
// the multiplies or additions. Retain double precision for short plans.
inline void fft4_wasm(v128_t& ur, v128_t& ui, v128_t& xr, v128_t& xi, v128_t wr, v128_t wi) {
    const auto vr = wasm_f32x4_sub(wasm_f32x4_mul(xr, wr), wasm_f32x4_mul(xi, wi));
    const auto vi = wasm_f32x4_add(wasm_f32x4_mul(xr, wi), wasm_f32x4_mul(xi, wr));
    xr = wasm_f32x4_sub(ur, vr);
    xi = wasm_f32x4_sub(ui, vi);
    ur = wasm_f32x4_add(ur, vr);
    ui = wasm_f32x4_add(ui, vi);
}

inline void fft_stages_wasm(int n, float* re, float* im, const float* c, const float* s, bool inverse) {
    // Two adjacent groups of four fit in registers through both of
    // the first stages. Shuffle their even and odd samples into lanes.
    const auto c0 = wasm_v128_load32_splat(c), s0 = wasm_v128_load32_splat(s);
    const auto c4 = wasm_f32x4_make(c[0], c[n / 4], c[0], c[n / 4]);
    const auto s4 = wasm_f32x4_make(s[0], s[n / 4], s[0], s[n / 4]);
    for (int i = 0; i < n; i += 8) {
        const auto ar = wasm_v128_load(re + i), ai = wasm_v128_load(im + i);
        const auto br = wasm_v128_load(re + i + 4), bi = wasm_v128_load(im + i + 4);
        auto ur = wasm_i32x4_shuffle(ar, br, 0, 2, 4, 6), ui = wasm_i32x4_shuffle(ai, bi, 0, 2, 4, 6);
        auto xr = wasm_i32x4_shuffle(ar, br, 1, 3, 5, 7), xi = wasm_i32x4_shuffle(ai, bi, 1, 3, 5, 7);
        fft4_wasm(ur, ui, xr, xi, c0, inverse ? s0 : wasm_f32x4_neg(s0));
        auto lr = wasm_i32x4_shuffle(ur, xr, 0, 4, 2, 6), li = wasm_i32x4_shuffle(ui, xi, 0, 4, 2, 6);
        auto hr = wasm_i32x4_shuffle(ur, xr, 1, 5, 3, 7), hi = wasm_i32x4_shuffle(ui, xi, 1, 5, 3, 7);
        fft4_wasm(lr, li, hr, hi, c4, inverse ? s4 : wasm_f32x4_neg(s4));
        wasm_v128_store(re + i, wasm_i64x2_shuffle(lr, hr, 0, 2));
        wasm_v128_store(im + i, wasm_i64x2_shuffle(li, hi, 0, 2));
        wasm_v128_store(re + i + 4, wasm_i64x2_shuffle(lr, hr, 1, 3));
        wasm_v128_store(im + i + 4, wasm_i64x2_shuffle(li, hi, 1, 3));
    }
    for (int len = 8; len <= n; len <<= 1) {
        const int half = len / 2, step = n / len;
        // One set of twiddles serves all blocks of this stage. The final
        // stage reads consecutive coefficients directly from the plan.
        for (int j = 0; j < half; j += 4) {
            auto twiddle = [&](const float* p) {
                p += j * step;
                return step == 1 ? wasm_v128_load(p) : wasm_f32x4_make(p[0], p[step], p[2 * step], p[3 * step]);
            };
            const auto wr = twiddle(c), wi = inverse ? twiddle(s) : wasm_f32x4_neg(twiddle(s));
            for (int i = j; i < n; i += len) {
                auto ur = wasm_v128_load(re + i), ui = wasm_v128_load(im + i);
                auto xr = wasm_v128_load(re + i + half), xi = wasm_v128_load(im + i + half);
                fft4_wasm(ur, ui, xr, xi, wr, wi);
                wasm_v128_store(re + i, ur);
                wasm_v128_store(im + i, ui);
                wasm_v128_store(re + i + half, xr);
                wasm_v128_store(im + i + half, xi);
            }
        }
    }
}
#endif

template <typename Acc>
void fft_butterflies(const FftPlan& plan, float* re, float* im, bool inverse) {
    const int N = plan.work_n;
    const int* bitrev = plan.bitrev.data();
    const float* cos_tab = plan.cos_tab.data();
    const float* sin_tab = plan.sin_tab.data();

    for (size_t p = 0; p < plan.bitrev.size(); p += 2) {
        const int i = bitrev[p], j = bitrev[p + 1];
        kiri::swap(re[i], re[j]);
        kiri::swap(im[i], im[j]);
    }

#if KIRI_EXEC_WASM_SIMD128
    if constexpr (sizeof(Acc) == sizeof(float)) {
        fft_stages_wasm(N, re, im, cos_tab, sin_tab, inverse);
    } else
#endif
    for (int len = 2; len <= N; len <<= 1) {
        const int half = len >> 1;
        const int step = N / len;
        for (int i = 0; i < N; i += len) {
            for (int j = 0; j < half; ++j) {
                const int tidx = j * step;
                const Acc wr = cos_tab[tidx];
                const Acc wi = inverse ? sin_tab[tidx] : -sin_tab[tidx];
                const float xr = re[i + j + half];
                const float xi = im[i + j + half];
                const Acc vr = xr * wr - xi * wi;
                const Acc vi = xr * wi + xi * wr;
                const float ur = re[i + j];
                const float ui = im[i + j];
                re[i + j]        = ur + vr;
                im[i + j]        = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
            }
        }
    }

    if (inverse) {
        const float inv_n = 1.0f / static_cast<float>(N);
        for (int i = 0; i < N; ++i) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

void fft_radix2_inplace(const FftPlan& plan, float* re, float* im, bool inverse) {
    if (plan.work_n <= 32) fft_butterflies<double>(plan, re, im, inverse);
    else fft_butterflies<float>(plan, re, im, inverse);
}

void fft_inplace(const FftPlan& plan, float* re, float* im, bool inverse) {
    const int n = plan.n_fft;
    if (n == plan.work_n) {
        fft_radix2_inplace(plan, re, im, inverse);
        return;
    }
    if (!plan.short_cos.empty()) {
        // Small DFTs avoid padding and two FFT passes. Sum in double precision
        // to preserve quiet bins in frames with a large DC component.
        float real[32], imag[32];
        for (int k = 0; k < n; ++k) {
            double r = 0, i = 0;
            for (int j = 0, phase = 0; j < n; ++j) {
                const double c = plan.short_cos[phase];
                const double s = inverse ? plan.short_sin[phase] : -plan.short_sin[phase];
                r += re[j] * c - im[j] * s;
                i += im[j] * c + re[j] * s;
                phase += k;
                if (phase >= n) phase -= n;
            }
            real[k] = static_cast<float>(inverse ? r / n : r);
            imag[k] = static_cast<float>(inverse ? i / n : i);
        }
        mem_copy(re, real, static_cast<size_t>(n) * sizeof(float));
        mem_copy(im, imag, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    auto multiply = [&](int k, float a, float b) {
        const float r = re[k], i = im[k];
        re[k] = r * a - i * b;
        im[k] = i * a + r * b;
    };
    for (int k = 0; k < n; ++k) {
        if (inverse) im[k] = -im[k];
        multiply(k, plan.chirp_re[k], plan.chirp_im[k]);
    }
    mem_set(re + n, 0, static_cast<size_t>(plan.work_n - n) * sizeof(float));
    mem_set(im + n, 0, static_cast<size_t>(plan.work_n - n) * sizeof(float));
    fft_radix2_inplace(plan, re, im, false);
    for (int k = 0; k < plan.work_n; ++k) multiply(k, plan.kernel_re[k], plan.kernel_im[k]);
    fft_radix2_inplace(plan, re, im, true);
    for (int k = 0; k < n; ++k) {
        multiply(k, plan.chirp_re[k], plan.chirp_im[k]);
        if (inverse) {
            re[k] /= static_cast<float>(n);
            im[k] /= -static_cast<float>(n);
        }
    }
}

// PadMode lives in kiri_session_internal.hpp

bool parse_padding(const Str& name, PadMode& mode) {
    if (name == "constant" || name == "zero" || name == "zeros") mode = PadMode::Zero;
    else if (name == "reflect") mode = PadMode::Reflect;
    else if (name == "replicate") mode = PadMode::Replicate;
    else if (name == "circular") mode = PadMode::Circular;
    else return false;
    return true;
}

bool valid_padding(PadMode mode, int64_t length, int pad) {
    return length > 0 && pad >= 0 && (mode != PadMode::Reflect || pad < length) &&
           (mode != PadMode::Circular || pad <= length);
}

inline int padded_index(int idx, int length, PadMode mode) {
    if (static_cast<unsigned>(idx) < static_cast<unsigned>(length)) return idx;
    switch (mode) {
        case PadMode::Zero: return -1;
        case PadMode::Reflect: return idx < 0 ? -idx : (length - 2) - (idx - length);
        case PadMode::Replicate: return idx < 0 ? 0 : length - 1;
        case PadMode::Circular: return idx < 0 ? idx + length : idx - length;
    }
    return -1;
}

#if KIRI_EXEC_CBLAS
// Share each input window across output channels. Bound the im2col panel to
// 512 KiB and keep the full reduction in one GEMM, even for long sequences.
int conv1d_panel_width(const CompiledOp& op) {
    if (op.K_w <= 1 || op.C_out / op.groups < 8 || op.L_out < 4 ||
        op.pad_mode != PadMode::Zero || op.in_dtypes[0] != KIRI_DTYPE_F32 ||
        op.out_dtype != KIRI_DTYPE_F32 || op.w0->dtype != KIRI_DTYPE_F32 ||
        (op.w1 && op.w1->dtype != KIRI_DTYPE_F32)) return 0;
    constexpr int capacity = 512 * 1024 / sizeof(float);
    const int64_t depth = int64_t(op.C_in / op.groups) * op.K_w;
    if (depth < 16 || depth > capacity / 4) return 0;
    return min_val(op.L_out, capacity / int(depth));
}

// ---------------------------------------------------------------------------
// 32-point Real DFT Overlap-Save Spectral Conv1d (K_w == 7, stride == 1)
// Reduces MACs by ~2.9x vs direct conv (26 outputs per 32-pt transform).
// ---------------------------------------------------------------------------
static inline void fft16_inplace(float re[16], float im[16], bool inverse) {
    // Bit-reversal for N = 16
    static constexpr int kSwaps[6][2] = {{1,8},{2,4},{3,12},{5,10},{7,14},{11,13}};
    for (int p = 0; p < 6; ++p) {
        const int a = kSwaps[p][0], b = kSwaps[p][1];
        float t = re[a]; re[a] = re[b]; re[b] = t;
        t = im[a]; im[a] = im[b]; im[b] = t;
    }
    // Stage 1: len = 2 (twiddle = 1)
    for (int i = 0; i < 16; i += 2) {
        const float ur = re[i], ui = im[i], vr = re[i + 1], vi = im[i + 1];
        re[i] = ur + vr; im[i] = ui + vi;
        re[i + 1] = ur - vr; im[i + 1] = ui - vi;
    }
    const float sgn = inverse ? 1.0f : -1.0f;
    // Stage 2: len = 4 (twiddle j=0: (1,0), j=1: (0,sgn))
    for (int i = 0; i < 16; i += 4) {
        float ur = re[i], ui = im[i], vr = re[i + 2], vi = im[i + 2];
        re[i] = ur + vr; im[i] = ui + vi;
        re[i + 2] = ur - vr; im[i + 2] = ui - vi;
        ur = re[i + 1]; ui = im[i + 1];
        const float xr = re[i + 3], xi = im[i + 3];
        vr = -sgn * xi; vi = sgn * xr;
        re[i + 1] = ur + vr; im[i + 1] = ui + vi;
        re[i + 3] = ur - vr; im[i + 3] = ui - vi;
    }
    // Stage 3: len = 8
    static constexpr float c8[4] = {1.0f, 0.7071067811865476f, 0.0f, -0.7071067811865476f};
    static constexpr float s8[4] = {0.0f, 0.7071067811865476f, 1.0f,  0.7071067811865476f};
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            const float wr = c8[j], wi = sgn * s8[j];
            const float xr = re[i + j + 4], xi = im[i + j + 4];
            const float vr = xr * wr - xi * wi, vi = xr * wi + xi * wr;
            const float ur = re[i + j], ui = im[i + j];
            re[i + j] = ur + vr; im[i + j] = ui + vi;
            re[i + j + 4] = ur - vr; im[i + j + 4] = ui - vi;
        }
    }
    // Stage 4: len = 16
    static constexpr float c16[8] = {
        1.0f, 0.9238795325112867f, 0.7071067811865476f, 0.3826834323650898f,
        0.0f, -0.3826834323650898f, -0.7071067811865476f, -0.9238795325112867f
    };
    static constexpr float s16[8] = {
        0.0f, 0.3826834323650898f, 0.7071067811865476f, 0.9238795325112867f,
        1.0f, 0.9238795325112867f, 0.7071067811865476f, 0.3826834323650898f
    };
    for (int j = 0; j < 8; ++j) {
        const float wr = c16[j], wi = sgn * s16[j];
        const float xr = re[j + 8], xi = im[j + 8];
        const float vr = xr * wr - xi * wi, vi = xr * wi + xi * wr;
        const float ur = re[j], ui = im[j];
        re[j] = ur + vr; im[j] = ui + vi;
        re[j + 8] = ur - vr; im[j + 8] = ui - vi;
    }
}

// cos/sin(2 * pi * k / 32) for k = 1..15
static constexpr float kRfft32Cos[15] = {
    0.9807852804032304f,  0.9238795325112867f,  0.8314696123025452f,  0.7071067811865476f,
    0.5555702330196023f,  0.3826834323650898f,  0.19509032201612833f, 0.0f,
   -0.19509032201612833f,-0.3826834323650898f, -0.5555702330196023f, -0.7071067811865476f,
   -0.8314696123025452f, -0.9238795325112867f, -0.9807852804032304f
};
static constexpr float kRfft32Sin[15] = {
    0.19509032201612825f, 0.3826834323650898f,  0.5555702330196022f,  0.7071067811865476f,
    0.8314696123025452f,  0.9238795325112867f,  0.9807852804032304f,  1.0f,
    0.9807852804032304f,  0.9238795325112867f,  0.8314696123025452f,  0.7071067811865476f,
    0.5555702330196022f,  0.3826834323650898f,  0.19509032201612825f
};

static inline void rfft32_forward(const float x[32], float re[17], float im[15]) {
    float zr[16], zi[16];
    for (int k = 0; k < 16; ++k) {
        zr[k] = x[2 * k];
        zi[k] = x[2 * k + 1];
    }
    fft16_inplace(zr, zi, false);
    re[0] = zr[0] + zi[0];
    re[16] = zr[0] - zi[0];
    for (int k = 1; k < 16; ++k) {
        const int m = 16 - k;
        const float er = 0.5f * (zr[k] + zr[m]);
        const float ei = 0.5f * (zi[k] - zi[m]);
        const float or_ = 0.5f * (zi[k] + zi[m]);
        const float oi = 0.5f * (zr[m] - zr[k]);
        const float c = kRfft32Cos[k - 1], s = kRfft32Sin[k - 1];
        re[k] = er + (c * or_ + s * oi);
        im[k - 1] = ei + (c * oi - s * or_);
    }
}

static inline void irfft32_unscaled(const float re[17], const float im[15], float y[32]) {
    float zr[16], zi[16];
    zr[0] = 0.5f * (re[0] + re[16]);
    zi[0] = 0.5f * (re[0] - re[16]);
    for (int k = 1; k < 16; ++k) {
        const int m = 16 - k;
        const float er = 0.5f * (re[k] + re[m]);
        const float ei = 0.5f * (im[k - 1] - im[m - 1]);
        const float dr = 0.5f * (re[k] - re[m]);
        const float di = 0.5f * (im[k - 1] + im[m - 1]);
        const float c = kRfft32Cos[k - 1], s = kRfft32Sin[k - 1];
        const float or_ = c * dr - s * di;
        const float oi = c * di + s * dr;
        zr[k] = er - oi;
        zi[k] = ei + or_;
    }
    fft16_inplace(zr, zi, true);
    for (int k = 0; k < 16; ++k) {
        y[2 * k] = zr[k];
        y[2 * k + 1] = zi[k];
    }
}

static constexpr int kSpecK7OutBlock = 26;
static constexpr int kSpecK7MaxBatch = 128;
// Four blocks amortize the per-lane FFT and small GEMM launches.
static constexpr int64_t kSpecK7MinLane = 4 * kSpecK7OutBlock;

static bool build_spectral_conv1d_k7(const CompiledOp& op, SpectralConv1dWeight& out, Str& err) {
    const int groups = op.groups;
    const int ci_g = op.C_in / groups;
    const int co_g = op.C_out / groups;
    const size_t mat = static_cast<size_t>(co_g) * static_cast<size_t>(ci_g);
    if (mat > max_buffer_bytes() / (17u * static_cast<size_t>(groups) * sizeof(float))) {
        err = "Spectral conv1d weight buffer overflow";
        return false;
    }
    const size_t n_re = static_cast<size_t>(groups) * 17u * mat;
    const size_t n_im = static_cast<size_t>(groups) * 15u * mat;
    out.groups = groups;
    out.ci_g = ci_g;
    out.co_g = co_g;
    out.w_re = static_cast<float*>(alloc_aligned64(n_re * sizeof(float)));
    out.w_im = static_cast<float*>(alloc_aligned64(n_im * sizeof(float)));
    if (!out.w_re || !out.w_im) {
        free_aligned64(out.w_re); out.w_re = nullptr;
        free_aligned64(out.w_im); out.w_im = nullptr;
        err = "Out of memory allocating spectral conv1d weights";
        return false;
    }

    const float* w = reinterpret_cast<const float*>(op.w0->ptr);
    // Exact double-precision DFT of time-reversed tap kernel h[(-kw) mod 32] = w[kw], scaled by 1/16.
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kInv16 = 1.0 / 16.0;
    double cos_tab[17][7], sin_tab[17][7];
    for (int f = 0; f <= 16; ++f) {
        for (int kw = 0; kw < 7; ++kw) {
            const int idx = (kw == 0) ? 0 : (32 - kw);
            const double ang = -2.0 * kPi * f * idx / 32.0;
            cos_tab[f][kw] = math::cos(ang) * kInv16;
            sin_tab[f][kw] = math::sin(ang) * kInv16;
        }
    }
    for (int g = 0; g < groups; ++g) {
        float* gr = out.w_re + static_cast<size_t>(g) * 17u * mat;
        float* gi = out.w_im + static_cast<size_t>(g) * 15u * mat;
        for (int co = 0; co < co_g; ++co) {
            const int co_abs = g * co_g + co;
            for (int ci = 0; ci < ci_g; ++ci) {
                const float* wk = w + (static_cast<size_t>(co_abs) * ci_g + ci) * 7u;
                const size_t pos = static_cast<size_t>(co) * ci_g + ci;
                for (int f = 0; f <= 16; ++f) {
                    double sr = 0.0, si = 0.0;
                    for (int kw = 0; kw < 7; ++kw) {
                        sr += static_cast<double>(wk[kw]) * cos_tab[f][kw];
                        si += static_cast<double>(wk[kw]) * sin_tab[f][kw];
                    }
                    gr[static_cast<size_t>(f) * mat + pos] = static_cast<float>(sr);
                    if (f >= 1 && f <= 15) {
                        gi[static_cast<size_t>(f - 1) * mat + pos] = static_cast<float>(si);
                    }
                }
            }
        }
    }
    return true;
}

static void conv1d_spectral_k7(const CompiledOp& op, const SpectralConv1dWeight& sw, float* scratch) {
    const int ci_g = sw.ci_g;
    const int co_g = sw.co_g;
    const int groups = sw.groups;
    const int dil = op.dil_w;
    const int pad = op.pad_w;
    const int L_in = op.L_in;
    const int L_out = op.L_out;
    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
    const float* bias = op.w1 ? reinterpret_cast<const float*>(op.w1->ptr) : nullptr;
    float* y = reinterpret_cast<float*>(op.out_ptr);
    const size_t mat = static_cast<size_t>(co_g) * static_cast<size_t>(ci_g);

    for (int b = 0; b < op.B; ++b) {
        for (int g = 0; g < groups; ++g) {
            const float* xg = x + (static_cast<size_t>(b) * op.C_in + g * ci_g) * L_in;
            float* yg = y + (static_cast<size_t>(b) * op.C_out + g * co_g) * L_out;
            const float* w_re_g = sw.w_re + static_cast<size_t>(g) * 17u * mat;
            const float* w_im_g = sw.w_im + static_cast<size_t>(g) * 15u * mat;

            for (int r = 0; r < dil; ++r) {
                const int p_in = r - pad;
                const int rem = ((p_in % dil) + dil) % dil;
                const int pad_eff = -(p_in - rem) / dil;
                const int L_in_lane = (L_in > rem) ? (L_in - rem + dil - 1) / dil : 0;
                const int L_out_lane = (L_out > r) ? (L_out - r + dil - 1) / dil : 0;
                const int n_blocks = (L_out_lane + kSpecK7OutBlock - 1) / kSpecK7OutBlock;

                for (int b0 = 0; b0 < n_blocks; b0 += kSpecK7MaxBatch) {
                    const int cur_nb = min_val(kSpecK7MaxBatch, n_blocks - b0);
                    float* X_re = scratch;
                    float* X_im = X_re + static_cast<size_t>(17) * ci_g * cur_nb;
                    float* Y_re = X_im + static_cast<size_t>(15) * ci_g * cur_nb;
                    float* Y_im = Y_re + static_cast<size_t>(17) * co_g * cur_nb;

                    // 1. Forward 32-pt real DFT of input windows
                    auto fwd = [&](int c0, int c1) {
                        float win[32], fre[17], fim[15];
                        for (int ci = c0; ci < c1; ++ci) {
                            const float* xrow = xg + static_cast<size_t>(ci) * L_in + rem;
                            for (int bi = 0; bi < cur_nb; ++bi) {
                                const int start = (b0 + bi) * kSpecK7OutBlock - pad_eff;
                                if (start >= 0 && start + 32 <= L_in_lane) {
                                    if (dil == 1) {
                                        mem_copy(win, xrow + start, 32 * sizeof(float));
                                    } else {
                                        for (int u = 0; u < 32; ++u) win[u] = xrow[(start + u) * dil];
                                    }
                                } else {
                                    for (int u = 0; u < 32; ++u) {
                                        const int idx = start + u;
                                        win[u] = (idx >= 0 && idx < L_in_lane) ? xrow[idx * dil] : 0.0f;
                                    }
                                }
                                rfft32_forward(win, fre, fim);
                                const size_t col = static_cast<size_t>(ci) * cur_nb + bi;
                                for (int f = 0; f <= 16; ++f) {
                                    X_re[static_cast<size_t>(f) * ci_g * cur_nb + col] = fre[f];
                                }
                                for (int f = 0; f < 15; ++f) {
                                    X_im[static_cast<size_t>(f) * ci_g * cur_nb + col] = fim[f];
                                }
                            }
                        }
                    };
                    if (static_cast<size_t>(ci_g) * cur_nb >= 128 && ci_g >= 4) {
                        kiri_parallel_for(ci_g, 1, fwd);
                    } else {
                        fwd(0, ci_g);
                    }

                    // 2. Frequency-domain batched BLAS-3 GEMM
                    const size_t x_plane = static_cast<size_t>(ci_g) * cur_nb;
                    const size_t y_plane = static_cast<size_t>(co_g) * cur_nb;
                    sgemm_rowmajor(false, false, co_g, cur_nb, ci_g, 1.0f,
                                   w_re_g, ci_g, X_re, cur_nb, 0.0f, Y_re, cur_nb);
                    sgemm_rowmajor(false, false, co_g, cur_nb, ci_g, 1.0f,
                                   w_re_g + 16u * mat, ci_g, X_re + 16u * x_plane, cur_nb,
                                   0.0f, Y_re + 16u * y_plane, cur_nb);
                    for (int f = 1; f <= 15; ++f) {
                        const float* Wr = w_re_g + static_cast<size_t>(f) * mat;
                        const float* Wi = w_im_g + static_cast<size_t>(f - 1) * mat;
                        const float* Xr = X_re + static_cast<size_t>(f) * x_plane;
                        const float* Xi = X_im + static_cast<size_t>(f - 1) * x_plane;
                        float* Yr = Y_re + static_cast<size_t>(f) * y_plane;
                        float* Yi = Y_im + static_cast<size_t>(f - 1) * y_plane;
                        sgemm_rowmajor(false, false, co_g, cur_nb, ci_g,  1.0f, Wr, ci_g, Xr, cur_nb, 0.0f, Yr, cur_nb);
                        sgemm_rowmajor(false, false, co_g, cur_nb, ci_g, -1.0f, Wi, ci_g, Xi, cur_nb, 1.0f, Yr, cur_nb);
                        sgemm_rowmajor(false, false, co_g, cur_nb, ci_g,  1.0f, Wr, ci_g, Xi, cur_nb, 0.0f, Yi, cur_nb);
                        sgemm_rowmajor(false, false, co_g, cur_nb, ci_g,  1.0f, Wi, ci_g, Xr, cur_nb, 1.0f, Yi, cur_nb);
                    }

                    // 3. Inverse 32-pt real DFT + bias + scatter valid 26 outputs
                    auto inv = [&](int c0, int c1) {
                        float fre[17], fim[15], ywin[32];
                        for (int co = c0; co < c1; ++co) {
                            const float bv = bias ? bias[g * co_g + co] : 0.0f;
                            float* yrow = yg + static_cast<size_t>(co) * L_out + r;
                            for (int bi = 0; bi < cur_nb; ++bi) {
                                const size_t col = static_cast<size_t>(co) * cur_nb + bi;
                                for (int f = 0; f <= 16; ++f) {
                                    fre[f] = Y_re[static_cast<size_t>(f) * co_g * cur_nb + col];
                                }
                                for (int f = 0; f < 15; ++f) {
                                    fim[f] = Y_im[static_cast<size_t>(f) * co_g * cur_nb + col];
                                }
                                irfft32_unscaled(fre, fim, ywin);
                                const int m_out = (b0 + bi) * kSpecK7OutBlock;
                                const int valid = min_val(kSpecK7OutBlock, L_out_lane - m_out);
                                if (dil == 1) {
                                    float* dst = yrow + m_out;
                                    for (int j = 0; j < valid; ++j) dst[j] = ywin[j] + bv;
                                } else {
                                    for (int j = 0; j < valid; ++j) yrow[(m_out + j) * dil] = ywin[j] + bv;
                                }
                            }
                        }
                    };
                    if (static_cast<size_t>(co_g) * cur_nb >= 128 && co_g >= 4) {
                        kiri_parallel_for(co_g, 1, inv);
                    } else {
                        inv(0, co_g);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Winograd / Toom-Cook F(3, 2) ConvTranspose1d (K_w = 2*stride, dil = 1)
// Reduces 3 output frames from 6 GEMMs to 4 GEMMs (2/3 FLOPs).
// ---------------------------------------------------------------------------
static constexpr int kWinogradCtBatch = 64;

static bool build_winograd_ct1d(const CompiledOp& op, WinogradCt1dWeight& out, Str& err) {
    const int groups = op.groups;
    const int ci_g = op.C_in / groups;
    const int co_g = op.C_out / groups;
    const int s = op.stride_w;
    const int m_rows = co_g * s;
    const size_t mat = static_cast<size_t>(m_rows) * static_cast<size_t>(ci_g);
    if (mat > max_buffer_bytes() / (4u * static_cast<size_t>(groups) * sizeof(float))) {
        err = "Winograd conv_transpose1d weight buffer overflow";
        return false;
    }
    out.groups = groups;
    out.ci_g = ci_g;
    out.co_g = co_g;
    out.stride = s;
    out.u = static_cast<float*>(alloc_aligned64(static_cast<size_t>(groups) * 4u * mat * sizeof(float)));
    if (!out.u) {
        err = "Out of memory allocating Winograd conv_transpose1d weights";
        return false;
    }
    const float* w = reinterpret_cast<const float*>(op.w0->ptr);
    for (int g = 0; g < groups; ++g) {
        float* u0 = out.u + static_cast<size_t>(g) * 4u * mat;
        float* u1 = u0 + mat;
        float* u2 = u1 + mat;
        float* u3 = u2 + mat;
        for (int ci = 0; ci < ci_g; ++ci) {
            const int ci_abs = g * ci_g + ci;
            for (int co = 0; co < co_g; ++co) {
                const float* wk = w + (static_cast<size_t>(ci_abs) * co_g + co) * static_cast<size_t>(2 * s);
                for (int r = 0; r < s; ++r) {
                    const float g0 = wk[r + s];
                    const float g1 = wk[r];
                    const size_t idx = static_cast<size_t>(co * s + r) * ci_g + ci;
                    u0[idx] = g0;
                    u1[idx] = 0.5f * (g0 + g1);
                    u2[idx] = 0.5f * (g0 - g1);
                    u3[idx] = g1;
                }
            }
        }
    }
    return true;
}

static void conv_transpose1d_winograd(const CompiledOp& op, const WinogradCt1dWeight& ww, float* scratch) {
    const int groups = ww.groups;
    const int ci_g = ww.ci_g;
    const int co_g = ww.co_g;
    const int s = ww.stride;
    const int m_rows = co_g * s;
    const int L_in = op.L_in;
    const int L_out = op.L_out;
    const int pad = op.pad_w;
    const size_t mat = static_cast<size_t>(m_rows) * static_cast<size_t>(ci_g);

    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
    const float* bias = op.w1 ? reinterpret_cast<const float*>(op.w1->ptr) : nullptr;
    float* y = reinterpret_cast<float*>(op.out_ptr);

    const int t_min = (pad >= s - 1) ? ((pad - (s - 1)) / s) : 0;
    const int t_max = min_val(L_in, (L_out - 1 + pad >= 0) ? ((L_out - 1 + pad) / s) : -1);
    if (t_min > t_max) {
        if (!bias) {
            mem_set(y, 0, static_cast<size_t>(op.B) * op.C_out * L_out * sizeof(float));
        } else {
            for (int b = 0; b < op.B; ++b) {
                for (int co = 0; co < op.C_out; ++co) {
                    float* dst = y + (static_cast<size_t>(b) * op.C_out + co) * L_out;
                    const float bv = bias[co];
                    for (int lo = 0; lo < L_out; ++lo) dst[lo] = bv;
                }
            }
        }
        return;
    }

    const int t_frames = t_max - t_min + 1;
    const int n_trip = (t_frames + 2) / 3;

    for (int b = 0; b < op.B; ++b) {
        for (int g = 0; g < groups; ++g) {
            const float* xg = x + (static_cast<size_t>(b) * op.C_in + g * ci_g) * L_in;
            float* yg = y + (static_cast<size_t>(b) * op.C_out + g * co_g) * L_out;
            const float* u0 = ww.u + static_cast<size_t>(g) * 4u * mat;

            for (int j0 = 0; j0 < n_trip; j0 += kWinogradCtBatch) {
                const int cur_bg = min_val(kWinogradCtBatch, n_trip - j0);
                float* V = scratch;
                float* M = V + static_cast<size_t>(4) * ci_g * cur_bg;
                const size_t v_plane = static_cast<size_t>(ci_g) * cur_bg;
                const size_t m_plane = static_cast<size_t>(m_rows) * cur_bg;

                for (int ci = 0; ci < ci_g; ++ci) {
                    const float* xrow = xg + static_cast<size_t>(ci) * L_in;
                    float* v0 = V + static_cast<size_t>(ci) * cur_bg;
                    float* v1 = v0 + v_plane;
                    float* v2 = v1 + v_plane;
                    float* v3 = v2 + v_plane;
                    for (int bi = 0; bi < cur_bg; ++bi) {
                        const int t = t_min + (j0 + bi) * 3;
                        const float d0 = (t - 1 >= 0 && t - 1 < L_in) ? xrow[t - 1] : 0.0f;
                        const float d1 = (t >= 0 && t < L_in) ? xrow[t] : 0.0f;
                        const float d2 = (t + 1 >= 0 && t + 1 < L_in) ? xrow[t + 1] : 0.0f;
                        const float d3 = (t + 2 >= 0 && t + 2 < L_in) ? xrow[t + 2] : 0.0f;
                        v0[bi] = d0 - d2;
                        v1[bi] = d1 + d2;
                        v2[bi] = d2 - d1;
                        v3[bi] = d3 - d1;
                    }
                }

                for (int m = 0; m < 4; ++m) {
                    sgemm_rowmajor(false, false, m_rows, cur_bg, ci_g, 1.0f,
                                   u0 + static_cast<size_t>(m) * mat, ci_g,
                                   V + static_cast<size_t>(m) * v_plane, cur_bg,
                                   0.0f, M + static_cast<size_t>(m) * m_plane, cur_bg);
                }

                auto scatter = [&](int c0, int c1) {
                    for (int co = c0; co < c1; ++co) {
                        const float bv = bias ? bias[g * co_g + co] : 0.0f;
                        float* yrow = yg + static_cast<size_t>(co) * L_out;
                        for (int r = 0; r < s; ++r) {
                            const int row = co * s + r;
                            const float* m0 = M + static_cast<size_t>(row) * cur_bg;
                            const float* m1 = m0 + m_plane;
                            const float* m2 = m1 + m_plane;
                            const float* m3 = m2 + m_plane;
                            for (int bi = 0; bi < cur_bg; ++bi) {
                                const int t = t_min + (j0 + bi) * 3;
                                const float p0 = m0[bi], p1 = m1[bi], p2 = m2[bi], p3 = m3[bi];
                                const float sum = p1 + p2;
                                const int lo0 = t * s + r - pad;
                                const int lo1 = lo0 + s;
                                const int lo2 = lo1 + s;
                                if (lo0 >= 0 && lo0 < L_out) yrow[lo0] = sum + p0 + bv;
                                if (t + 1 <= t_max && lo1 >= 0 && lo1 < L_out) yrow[lo1] = p1 - p2 + bv;
                                if (t + 2 <= t_max && lo2 >= 0 && lo2 < L_out) yrow[lo2] = sum + p3 + bv;
                            }
                        }
                    }
                };
                if (co_g >= 8 && static_cast<size_t>(co_g) * s * cur_bg >= 16384) {
                    kiri_parallel_for(co_g, 1, scatter);
                } else {
                    scatter(0, co_g);
                }
            }
        }
    }
}

static void conv_transpose1d_blas(const CompiledOp& op, int ci_g, int co_g, float* col_buf, int tile_l) {
    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
    const float* w = reinterpret_cast<const float*>(op.w0->ptr);
    const float* bias = op.w1 ? reinterpret_cast<const float*>(op.w1->ptr) : nullptr;
    float* y = reinterpret_cast<float*>(op.out_ptr);
    const int L_in = op.L_in;
    const int L_out = op.L_out;
    const int kw_n = op.K_w;
    const int rows = co_g * kw_n;

    if (!bias) {
        mem_set(y, 0, static_cast<size_t>(op.B) * op.C_out * L_out * sizeof(float));
    } else {
        for (int b = 0; b < op.B; ++b) {
            for (int co = 0; co < op.C_out; ++co) {
                float* dst = y + (static_cast<size_t>(b) * op.C_out + co) * L_out;
                const float bv = bias[co];
                for (int lo = 0; lo < L_out; ++lo) dst[lo] = bv;
            }
        }
    }

    for (int b = 0; b < op.B; ++b) {
        for (int g = 0; g < op.groups; ++g) {
            const float* xg = x + (static_cast<size_t>(b) * op.C_in + g * ci_g) * L_in;
            const float* wg = w + static_cast<size_t>(g * ci_g) * rows;
            float* yg = y + (static_cast<size_t>(b) * op.C_out + g * co_g) * L_out;
            for (int li0 = 0; li0 < L_in; li0 += tile_l) {
                const int cur_l = min_val(tile_l, L_in - li0);
                sgemm_rowmajor(true, false, rows, cur_l, ci_g, 1.0f,
                               wg, rows, xg + li0, L_in, 0.0f, col_buf, cur_l);
                for (int co = 0; co < co_g; ++co) {
                    float* yrow = yg + static_cast<size_t>(co) * L_out;
                    for (int kw = 0; kw < kw_n; ++kw) {
                        const float* src = col_buf + static_cast<size_t>(co * kw_n + kw) * cur_l;
                        const int base = li0 * op.stride_w - op.pad_w + kw * op.dil_w;
                        for (int j = 0; j < cur_l; ++j) {
                            const int lo = base + j * op.stride_w;
                            if (lo >= 0 && lo < L_out) yrow[lo] += src[j];
                        }
                    }
                }
            }
        }
    }
}

void conv1d_blas(const CompiledOp& op, int ci, int co, int width, float* panel) {
    const auto* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
    const auto* w = reinterpret_cast<const float*>(op.w0->ptr);
    const auto* bias = op.w1 ? reinterpret_cast<const float*>(op.w1->ptr) : nullptr;
    auto* y = reinterpret_cast<float*>(op.out_ptr);
    const int depth = ci * op.K_w;
    for (int b = 0; b < op.B; ++b) {
        for (int g = 0; g < op.groups; ++g) {
            const float* in = x + (size_t(b) * op.C_in + g * ci) * op.L_in;
            float* out = y + (size_t(b) * op.C_out + g * co) * op.L_out;
            for (int first = 0; first < op.L_out; ) {
                const int n = min_val(width, op.L_out - first);
                for (int c = 0; c < ci; ++c) {
                    const float* row = in + size_t(c) * op.L_in;
                    for (int k = 0; k < op.K_w; ++k) {
                        float* dst = panel + (c * op.K_w + k) * n;
                        int64_t t = int64_t(first) * op.stride_w - op.pad_w + int64_t(k) * op.dil_w;
                        for (int j = 0; j < n; ++j, t += op.stride_w)
                            dst[j] = t >= 0 && t < op.L_in ? row[t] : 0.f;
                    }
                }
                if (bias) {
                    for (int c = 0; c < co; ++c) {
                        float* dst = out + size_t(c) * op.L_out + first;
                        for (int j = 0; j < n; ++j) dst[j] = bias[g * co + c];
                    }
                }
                sgemm_rowmajor(false, false, co, n, depth, 1.f, w + size_t(g) * co * depth,
                               depth, panel, n, bias ? 1.f : 0.f, out + first, op.L_out);
                first += n;
            }
        }
    }
}
#endif

// A 1x1 NCHW convolution is a matrix product over the contiguous spatial
// dimension. Tile both dimensions so each input vector feeds four output
// planes. Keeping channel order and bias in the accumulator preserves the
// reference reduction, including SIMD128 builds without a BLAS library.
template<int Channels, int Tile>
inline void pointwise_f32_tile(const float* x, const float* w, const float* bias, float* y,
                               int ci, size_t plane) {
    alignas(64) float sum[Channels][Tile];
    for (int r = 0; r < Channels; ++r) {
        const float init = bias ? bias[r] : 0.f;
        for (int j = 0; j < Tile; ++j) sum[r][j] = init;
    }
    for (int k = 0; k < ci; ++k) {
        const float* in = x + size_t(k) * plane;
        for (int r = 0; r < Channels; ++r) {
            const float wk = w[size_t(r) * ci + k];
            for (int j = 0; j < Tile; ++j) sum[r][j] += wk * in[j];
        }
    }
    for (int r = 0; r < Channels; ++r) {
        for (int j = 0; j < Tile; ++j) y[r * plane + j] = sum[r][j];
    }
}

#if KIRI_EXEC_WASM_SIMD128
template <KiriDType Input>
inline void conv_add_wasm(const uint8_t* x, size_t src, int step, float* y, int n, float w) {
    const v128_t weight = wasm_f32x4_splat(w);
    int i = 0;
    auto add = [&](v128_t v) {
        wasm_v128_store(y + i, wasm_f32x4_add(wasm_v128_load(y + i), wasm_f32x4_mul(v, weight)));
    };
    if (step == 1) {
        for (; i + 4 <= n; i += 4, src += 4) add(read_float4_wasm(x, Input, src));
    } else {
        // A stride-two load also reads the sample just beyond its
        // last active lane. Keep that lane inside the source row.
        for (; i + 4 < n; i += 4, src += 8)
            add(wasm_i32x4_shuffle(read_float4_wasm(x, Input, src),
                                   read_float4_wasm(x, Input, src + 4), 0, 2, 4, 6));
    }
    for (; i < n; ++i, src += step) y[i] += read_act_f32(x, Input, src) * w;
}

// For each phase, output[j] uses input[j * step + offset] at a fixed
// kernel tap. Work out the valid intervals once, outside both channel
// loops. Transposed convolution then reads contiguous samples even for
// upsampling by a large stride, without inserting zeros or reordering sums.
static bool conv_rows_wasm(const CompiledOp& op, int ci_count, int co_count) {
    constexpr int MaxTaps = 128;
    constexpr int Tile = 512;
    const bool trans = op.kind == OpKind::ConvTranspose1d;
    const bool image = op.kind == OpKind::Conv2d;
    const int in_w = image ? op.W_in : op.L_in, out_w = image ? op.W_out : op.L_out;
    const int in_h = image ? op.H_in : 1, out_h = image ? op.H_out : 1;
    // Ordinary 1D convolution has one input, filter and output row.
    const int kernel_h = image ? op.K_h : 1;
    const int phases = trans ? op.stride_w : 1;
    const int step = trans ? 1 : op.stride_w;
    if (op.pad_mode != PadMode::Zero || step > 2 || op.K_w > MaxTaps || out_w / phases < 8)
        return false;
    const KiriDType xd = op.in_dtypes[0], yd = op.out_dtype;
    // Direct FP32 kernels already vectorize 1D forward convolution and
    // avoid copying the output of a single-channel transposed filter.
    if (!image && xd == KIRI_DTYPE_F32 && yd == KIRI_DTYPE_F32 && op.w0->dtype == KIRI_DTYPE_F32 &&
        (!trans || ci_count < 2 || op.K_w < 2)) return false;
    const size_t plane = size_t(in_h) * in_w;
    const size_t filter = size_t(kernel_h) * op.K_w;
    const size_t wstep = trans ? co_count * filter : filter;
    const uint8_t* x = op.in_ptrs[0];
    struct Tap { int k, begin, end, src; };
    Tap taps[MaxTaps];
    alignas(16) float y[Tile], packed[2 * Tile + MaxTaps];
    for (int phase = 0; phase < phases; ++phase) {
        const int samples = 1 + (out_w - phase - 1) / phases;
        for (int j = 0; j < samples;) {
            const int n = min_val(Tile, samples - j);
            int count = 0, start = in_w, stop = 0;
            for (int t = 0; t < op.K_w; ++t) {
                // The FP32 reference scatters inputs in ascending time, which
                // visits taps in reverse. The 16-bit reference gathers in order.
                const int k = trans && yd == KIRI_DTYPE_F32 ? op.K_w - 1 - t : t;
                int64_t offset = int64_t(k) * op.dil_w - op.pad_w;
                if (trans) {
                    if ((phase - offset) % phases != 0) continue;
                    offset = (phase - offset) / phases;
                }
                offset += int64_t(j) * step;
                const int64_t begin = offset < 0 ? (step - 1 - offset) / step : 0;
                const int64_t end = min_val<int64_t>(n, (int64_t(in_w) + step - 1 - offset) / step);
                if (begin >= end) continue;
                const int src = int(offset + begin * step);
                taps[count++] = {k, int(begin), int(end), src};
                start = min_val(start, src);
                stop = max_val(stop, int(offset + (end - 1) * step + 1));
            }
            // Convert each half sample once when multiple taps reuse it.
            const bool pack = xd == KIRI_DTYPE_F16 && count > step && stop - start <= 2 * Tile + MaxTaps;
            auto add_row = [&](size_t xbase, size_t wbase) {
                if (pack)
                    unpack_float16(xd, reinterpret_cast<const uint16_t*>(x) + xbase + start,
                                   packed, stop - start);
                for (int t = 0; t < count; ++t) {
                    const Tap& tap = taps[t];
                    const float w = read_weight_f32(op.w0->ptr, op.w0->dtype, wbase + tap.k);
                    const size_t src = pack ? size_t(tap.src - start) : xbase + tap.src;
                    const int len = tap.end - tap.begin;
                    float* dst = y + tap.begin;
                    if (pack || xd == KIRI_DTYPE_F32) {
                        const auto* data = pack ? reinterpret_cast<const uint8_t*>(packed) : x;
                        conv_add_wasm<KIRI_DTYPE_F32>(data, src, step, dst, len, w);
                    } else if (xd == KIRI_DTYPE_BF16) {
                        conv_add_wasm<KIRI_DTYPE_BF16>(x, src, step, dst, len, w);
                    } else {
                        conv_add_wasm<KIRI_DTYPE_F16>(x, src, step, dst, len, w);
                    }
                }
            };

            auto store = [&](size_t dst) {
                int i = 0;
                // A sum with multiple NaN operands can select a different
                // payload in SIMD. Replay on the original path in that case.
                if (phases == 1) {
                    for (; i + 4 <= n; i += 4) {
                        const auto v = wasm_v128_load(y + i);
                        if (wasm_v128_any_true(wasm_f32x4_ne(v, v))) return false;
                        write_float4_wasm(op.out_ptr, yd, dst + i, v);
                    }
                }
                for (; i < n; ++i) {
                    if (y[i] != y[i]) return false;
                    write_act_f32(op.out_ptr, yd, dst + i * phases, y[i]);
                }
                return true;
            };

            for (int bc = 0; bc < op.B * op.C_out; ++bc) {
                const int co = bc % op.C_out, ci0 = co / co_count * ci_count;
                const float bias = op.w1 ? read_weight_f32(op.w1->ptr, op.w1->dtype, co) : 0.0f;
                const size_t xb = (size_t(bc / op.C_out) * op.C_in + ci0) * plane;
                const size_t wb = (trans ? size_t(ci0) * co_count + co % co_count
                                         : size_t(co) * ci_count) * filter;
                for (int oh = 0; oh < out_h; ++oh) {
                    const int64_t top = image ? int64_t(oh) * op.stride_h - op.pad_h : 0;
                    for (int i = 0; i < n; ++i) y[i] = bias;
                    for (int ci = 0; ci < ci_count; ++ci) {
                        for (int kh = 0; kh < kernel_h; ++kh) {
                            const int64_t ih = top + int64_t(kh) * op.dil_h;
                            if (ih < 0 || ih >= in_h) continue;
                            const size_t xbase = xb + ci * plane + size_t(ih) * in_w;
                            const size_t wbase = wb + ci * wstep + size_t(kh) * op.K_w;
                            add_row(xbase, wbase);
                        }
                    }
                    const size_t dst = (size_t(bc) * out_h + oh) * out_w + phase + j * phases;
                    if (!store(dst)) return false;
                }
            }
            j += n;
        }
    }
    return true;
}

// Independent output positions occupy SIMD lanes, preserving the accumulation
// order over input channels and taps. Both vector loads must be in bounds for
// a stride-2 group, including the unused sample after its fourth output.
template <int Vectors>
inline void conv1d_tile_wasm(const CompiledOp& op, int channels, const float* x,
                             const float* w, float bias, float* y) {
    v128_t sums[Vectors];
    for (int j = 0; j < Vectors; ++j) sums[j] = wasm_f32x4_splat(bias);
    for (int c = 0; c < channels; ++c) {
        const float* row = x + size_t(c) * op.L_in;
        const float* weights = w + size_t(c) * op.K_w;
        for (int k = 0; k < op.K_w; ++k) {
            const v128_t coeff = wasm_v128_load32_splat(weights + k);
            for (int j = 0; j < Vectors; ++j) {
                const float* p = row + size_t(k) * op.dil_w + j * 4 * op.stride_w;
                v128_t v = wasm_v128_load(p);
                if (op.stride_w == 2) v = wasm_i32x4_shuffle(v, wasm_v128_load(p + 4), 0, 2, 4, 6);
                sums[j] = wasm_f32x4_add(sums[j], wasm_f32x4_mul(v, coeff));
            }
        }
    }
    for (int j = 0; j < Vectors; ++j) wasm_v128_store(y + j * 4, sums[j]);
}
#endif

void conv_pointwise_f32(const CompiledOp& op, int ci, int co, size_t plane) {
    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
    const float* w = reinterpret_cast<const float*>(op.w0->ptr);
    const float* b = op.w1 ? reinterpret_cast<const float*>(op.w1->ptr) : nullptr;
    float* y = reinterpret_cast<float*>(op.out_ptr);
#if KIRI_EXEC_CBLAS
    if (static_cast<size_t>(ci) * static_cast<size_t>(co) * plane >= 16384 &&
        plane <= static_cast<size_t>(max_index)) {
        constexpr size_t kChunk = 65536;
        for (int batch = 0; batch < op.B; ++batch) {
            for (int g = 0; g < op.groups; ++g) {
                const float* wg = w + static_cast<size_t>(g * co) * ci;
                const float* xg = x + (static_cast<size_t>(batch) * op.C_in + g * ci) * plane;
                float* yg = y + (static_cast<size_t>(batch) * op.C_out + g * co) * plane;
                for (size_t j0 = 0; j0 < plane; j0 += kChunk) {
                    const int cur = static_cast<int>(min_val<size_t>(kChunk, plane - j0));
                    sgemm_rowmajor(false, false, co, cur, ci, 1.0f,
                                   wg, ci, xg + j0, static_cast<int>(plane),
                                   0.0f, yg + j0, static_cast<int>(plane));
                    if (b) {
                        auto add_b = [&](int r0, int r1) {
                            for (int r = r0; r < r1; ++r) {
                                const float bv = b[g * co + r];
                                float* dst = yg + static_cast<size_t>(r) * plane + j0;
                                int j = 0;
#if KIRI_EXEC_NEON
                                const float32x4_t vb = vdupq_n_f32(bv);
                                for (; j + 4 <= cur; j += 4) {
                                    vst1q_f32(dst + j, vaddq_f32(vld1q_f32(dst + j), vb));
                                }
#endif
                                for (; j < cur; ++j) dst[j] += bv;
                            }
                        };
                        if (co >= 8 && static_cast<size_t>(co) * cur >= 16384) {
                            kiri_parallel_for(co, 1, add_b);
                        } else {
                            add_b(0, co);
                        }
                    }
                }
            }
        }
        return;
    }
#endif
    constexpr int rows = 4;
    const int blocks = 1 + (co - 1) / rows;
    const int tasks = op.B * op.groups * blocks;
    auto run_blocks = [&](int begin, int end) {
        for (int task = begin; task < end; ++task) {
            const int bg = task / blocks;
            const int first = task % blocks * rows;
            const int n = min_val(rows, co - first);
            const int c = (bg % op.groups) * co + first;
            const float* in = x + size_t(bg) * ci * plane;
            const float* mat = w + size_t(c) * ci;
            float* out = y + (size_t(bg) * co + first) * plane;
            size_t j = 0;
            if (n == rows) {
                for (; j + 16 <= plane; j += 16)
                    pointwise_f32_tile<rows,16>(in + j, mat, b ? b + c : nullptr, out + j, ci, plane);
            }
            for (int r = 0; r < n; ++r) {
                const float* weights = mat + size_t(r) * ci;
                for (size_t i = j; i < plane; ++i) {
                    float sum = b ? b[c + r] : 0.f;
                    for (int k = 0; k < ci; ++k) sum += weights[k] * in[size_t(k) * plane + i];
                    out[r * plane + i] = sum;
                }
            }
        }
    };
    if (tasks >= 2 && size_t(tasks) * plane * ci >= 4096) kiri_parallel_for(tasks, 1, run_blocks);
    else run_blocks(0, tasks);
}

// Zero-padded 3x3 depthwise / single-channel convolution. Peel horizontal
// boundaries once, letting the interior read consecutive stride-1 or stride-2
// triplets without padding checks for each multiply.
template<int Stride>
void conv3x3_plane(const float* x, const float* w, float bias, float* y,
                   int h, int width, int oh, int ow) {
    const int right = min_val(ow, (width - 2) / Stride + 1);
    for (int i = 0; i < oh; ++i) {
        const int hi = i * Stride - 1;
        float* dst = y + size_t(i) * ow;
        for (int j = 0; j < ow; ++j) dst[j] = bias;
        for (int ky = 0; ky < 3; ++ky) {
            if (hi + ky < 0 || hi + ky >= h) continue;
            const float* row = x + size_t(hi + ky) * width;
            const float* coeff = w + 3 * ky;
            dst[0] += row[0] * coeff[1];
            dst[0] += row[1] * coeff[2];
            for (int j = 1; j < right; ++j) {
                const int col = j * Stride;
                float s = dst[j] + row[col-1] * coeff[0];
                s += row[col] * coeff[1];
                dst[j] = s + row[col+1] * coeff[2];
            }
            if (right < ow) {
                dst[right] += row[width-2] * coeff[0];
                dst[right] += row[width-1] * coeff[1];
            }
        }
    }
}

// CompiledOp lives in kiri_session_internal.hpp

// =========================================================================
// Helper: Weight Lookup with Fallback Keys
// =========================================================================

const TensorView* find_weight(
    const OpDesc& od,
    const SafetensorsFile& st,
    std::initializer_list<const char*> keys,
    kiri::Str* missing_name = nullptr
) {
    for (const char* k : keys) {
        auto it = od.weights.find(k);
        if (it != od.weights.end()) {
            const TensorView* tv = st.find(it->second);
            if (!tv && missing_name) *missing_name = it->second;
            return tv;
        }
    }
    return nullptr;
}

bool has_weight_key(const OpDesc& od, std::initializer_list<const char*> keys) {
    for (const char* k : keys) {
        if (od.weights.find(k) != od.weights.end()) return true;
    }
    return false;
}

KIRI_LOAD_ONLY
void parse_pair_attr(
    const json::Value& attrs,
    const char* key_h, const char* key_w, const char* key_pair,
    int def_val, int& out_h, int& out_w
) {
    out_h = def_val;
    out_w = def_val;
    if (const json::Value* vp = attrs.find(key_pair)) {
        if (vp->is_array() && vp->arr_val.size() == 2) {
            out_h = static_cast<int>(vp->arr_val[0].as_int(def_val));
            out_w = static_cast<int>(vp->arr_val[1].as_int(def_val));
        } else if (vp->is_number()) {
            out_h = static_cast<int>(vp->as_int(def_val));
            out_w = out_h;
        }
    }
    if (attrs.find(key_h)) out_h = static_cast<int>(attrs.get_int(key_h, out_h));
    if (attrs.find(key_w)) out_w = static_cast<int>(attrs.get_int(key_w, out_w));
}

// =========================================================================
// Zero-Alloc Broadcast Strides Computation
// =========================================================================

bool compute_broadcast_strides_rt(
    const RuntimeShape& sa,
    const RuntimeShape& sb,
    RuntimeShape& sout,
    CompiledOp& cop
) {
    const int nd = kiri::max_val(sa.ndim, sb.ndim);
    if (nd > KIRI_MAX_RANK) return false;
    sout.ndim = nd;
    cop.ndim = nd;
    int64_t sa_pad[KIRI_MAX_RANK];
    int64_t sb_pad[KIRI_MAX_RANK];
    for (int i = 0; i < nd; ++i) {
        int ia = sa.ndim - nd + i;
        int ib = sb.ndim - nd + i;
        sa_pad[i] = (ia >= 0) ? sa.dims[ia] : 1;
        sb_pad[i] = (ib >= 0) ? sb.dims[ib] : 1;
        if (sa_pad[i] != sb_pad[i] && sa_pad[i] != 1 && sb_pad[i] != 1) {
            return false;
        }
        // A singleton expands to the other extent, including zero.
        sout.dims[i] = sa_pad[i] == 1 ? sb_pad[i] : sa_pad[i];
        cop.shape[i] = sout.dims[i];
    }
    int64_t stra = 1, strb = 1, stro = 1;
    for (int i = nd - 1; i >= 0; --i) {
        cop.strides_a[i] = (sa_pad[i] == 1) ? 0 : stra;
        cop.strides_b[i] = (sb_pad[i] == 1) ? 0 : strb;
        cop.out_strides[i] = stro;
        stra *= sa_pad[i];
        strb *= sb_pad[i];
        if (sout.dims[i] < 0 || (sout.dims[i] && stro > max_index / sout.dims[i])) return false;
        stro *= sout.dims[i];
    }
    return true;
}

bool compute_broadcast3_strides_rt(
    const RuntimeShape& sa,
    const RuntimeShape& sb,
    const RuntimeShape& sc,
    RuntimeShape& sout,
    CompiledOp& cop
) {
    const int nd = kiri::max_val(sa.ndim, kiri::max_val(sb.ndim, sc.ndim));
    if (nd > KIRI_MAX_RANK) return false;
    sout.ndim = nd;
    cop.ndim = nd;
    int64_t pa[KIRI_MAX_RANK], pb[KIRI_MAX_RANK], pc[KIRI_MAX_RANK];
    for (int i = 0; i < nd; ++i) {
        int ia = sa.ndim - nd + i;
        int ib = sb.ndim - nd + i;
        int ic = sc.ndim - nd + i;
        pa[i] = (ia >= 0) ? sa.dims[ia] : 1;
        pb[i] = (ib >= 0) ? sb.dims[ib] : 1;
        pc[i] = (ic >= 0) ? sc.dims[ic] : 1;
        const int64_t d = pa[i] != 1 ? pa[i] : (pb[i] != 1 ? pb[i] : pc[i]);
        if ((pa[i] != d && pa[i] != 1) || (pb[i] != d && pb[i] != 1) || (pc[i] != d && pc[i] != 1)) {
            return false;
        }
        sout.dims[i] = d;
        cop.shape[i] = d;
    }
    int64_t stra = 1, strb = 1, strc = 1, stro = 1;
    for (int i = nd - 1; i >= 0; --i) {
        cop.strides_a[i] = (pa[i] == 1) ? 0 : stra;
        cop.strides_b[i] = (pb[i] == 1) ? 0 : strb;
        cop.strides_c[i] = (pc[i] == 1) ? 0 : strc;
        cop.out_strides[i] = stro;
        stra *= pa[i];
        strb *= pb[i];
        strc *= pc[i];
        if (sout.dims[i] < 0 || (sout.dims[i] && stro > max_index / sout.dims[i])) return false;
        stro *= sout.dims[i];
    }
    return true;
}

#if KIRI_EXEC_WASM_SIMD128
inline v128_t apply_act4_wasm(v128_t value, ActKind act) {
    using F32x4 = float __attribute__((vector_size(16)));
    const F32x4 v = value;
    switch (act) {
        case ActKind::Silu: {
            const F32x4 e = math::exp_f32x4(-v);
            return v / (1.0f + e);
        }
        case ActKind::Gelu: {
            const F32x4 e = math::erf_f32x4(v * 0.7071067811865475244f);
            return 0.5f * v * (1.0f + e);
        }
        case ActKind::GeluTanh: {
            const F32x4 c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
            const F32x4 t = math::tanh_f32x4(c);
            return 0.5f * v * (1.0f + t);
        }
        case ActKind::Relu:
            return wasm_f32x4_pmax(wasm_f32x4_splat(0), value);
        default:
            return value;
    }
}

template <class Eval>
inline void unary4_wasm(const CompiledOp& op, size_t first, size_t end, Eval eval) {
    const auto xdt = op.in_dtypes[0], ydt = op.out_dtype;
    const auto* x = op.in_ptrs[0];
    size_t i = first;
    if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
        const auto* src = reinterpret_cast<const float*>(x);
        auto* dst = reinterpret_cast<float*>(op.out_ptr);
        for (; i + 4 <= end; i += 4)
            wasm_v128_store(dst + i, eval(wasm_v128_load(src + i)));
    } else if (is_float_dtype(xdt) && is_float_dtype(ydt)) {
        for (; i + 4 <= end; i += 4)
            write_float4_wasm(op.out_ptr, ydt, i, eval(read_float4_wasm(x, xdt, i)));
    }
    for (; i < end; ++i) {
        const v128_t v = eval(wasm_f32x4_splat(read_act_f32(x, xdt, i)));
        write_act_f32(op.out_ptr, ydt, i, wasm_f32x4_extract_lane(v, 0));
    }
}

template <class Eval>
inline void unary4_wasm(const CompiledOp& op, Eval eval) {
    unary4_wasm(op, 0, op.out_numel, eval);
}

inline void affine_channel_wasm(const CompiledOp& op, size_t base, size_t n, float scale, float shift) {
    unary4_wasm(op, base, base + n, [&](v128_t v) {
        return wasm_f32x4_add(wasm_f32x4_mul(v, wasm_f32x4_splat(scale)), wasm_f32x4_splat(shift));
    });
}
#endif

template <typename Fn>
void run_elementwise_unary(const CompiledOp& op, Fn&& fn) {
    const size_t n = op.out_numel;
    const KiriDType xdt = op.in_dtypes[0];
    const KiriDType ydt = op.out_dtype;
    auto run = [&](int s, int e) {
        if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
            const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
            float* y = reinterpret_cast<float*>(op.out_ptr);
            for (int i = s; i < e; ++i) y[i] = fn(x[i]);
        } else {
            for (int i = s; i < e; ++i) {
                float v = read_act_f32(op.in_ptrs[0], xdt, static_cast<size_t>(i));
                write_act_f32(op.out_ptr, ydt, static_cast<size_t>(i), fn(v));
            }
        }
    };
    if (n >= 4096 && n <= static_cast<size_t>(kiri::max_int())) {
        kiri_parallel_for(static_cast<int>(n), 1024, run);
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                reinterpret_cast<float*>(op.out_ptr)[i] = fn(reinterpret_cast<const float*>(op.in_ptrs[0])[i]);
            } else {
                write_act_f32(op.out_ptr, ydt, i, fn(read_act_f32(op.in_ptrs[0], xdt, i)));
            }
        }
    }
}

bool compute_matmul_batch_strides(
    const RuntimeShape& sa,
    const RuntimeShape& sb,
    RuntimeShape& sout,
    CompiledOp& cop
) {
    if (sa.ndim < 2 || sb.ndim < 2) return false;
    const int a_m = static_cast<int>(cop.flag1 ? sa.dims[sa.ndim - 1] : sa.dims[sa.ndim - 2]);
    const int a_k = static_cast<int>(cop.flag1 ? sa.dims[sa.ndim - 2] : sa.dims[sa.ndim - 1]);
    const int b_k = static_cast<int>(cop.flag0 ? sb.dims[sb.ndim - 1] : sb.dims[sb.ndim - 2]);
    const int b_n = static_cast<int>(cop.flag0 ? sb.dims[sb.ndim - 2] : sb.dims[sb.ndim - 1]);
    if (a_k < 0 || a_m < 0 || b_n < 0 || a_k != b_k || int64_t(a_m) * b_n > max_index) return false;

    const int bnd_a = sa.ndim - 2;
    const int bnd_b = sb.ndim - 2;
    const int bnd = kiri::max_val(bnd_a, bnd_b);
    if (bnd + 2 > KIRI_MAX_RANK) return false;

    cop.M = a_m;
    cop.K = a_k;
    cop.N = b_n;
    cop.batch_ndim = bnd;
    sout.ndim = bnd + 2;

    int64_t pa[KIRI_MAX_RANK];
    int64_t pb[KIRI_MAX_RANK];
    int64_t total_batch = 1;
    for (int i = 0; i < bnd; ++i) {
        int ia = bnd_a - bnd + i;
        int ib = bnd_b - bnd + i;
        pa[i] = (ia >= 0) ? sa.dims[ia] : 1;
        pb[i] = (ib >= 0) ? sb.dims[ib] : 1;
        if (pa[i] != pb[i] && pa[i] != 1 && pb[i] != 1) return false;
        const int64_t d = pa[i] == 1 ? pb[i] : pa[i];
        cop.batch_shape[i] = d;
        sout.dims[i] = d;
        if (d < 0 || (d && total_batch > max_index / d)) return false;
        total_batch *= d;
    }
    sout.dims[bnd]     = a_m;
    sout.dims[bnd + 1] = b_n;
    if (total_batch * a_m * b_n > max_index) return false;
    cop.batch_count = total_batch;

    int64_t stra = static_cast<int64_t>(a_m) * a_k;
    int64_t strb = static_cast<int64_t>(b_k) * b_n;
    int64_t stro = 1;
    for (int i = bnd - 1; i >= 0; --i) {
        cop.batch_strides_a[i] = (pa[i] == 1) ? 0 : stra;
        cop.batch_strides_b[i] = (pb[i] == 1) ? 0 : strb;
        cop.batch_out_strides[i] = stro;
        stra *= pa[i];
        strb *= pb[i];
        stro *= cop.batch_shape[i];
    }
    return true;
}

bool compute_sdpa_mask_strides(
    const RuntimeShape& sm,
    int B, int H, int T_q, int T_kv,
    kiri::Arr<int64_t, 4>& out_strides
) {
    if (sm.ndim < 1 || sm.ndim > 4) return false;
    const int64_t target[4] = {B, H, T_q, T_kv};
    int64_t pad[4] = {1, 1, 1, 1};
    for (int i = 0; i < 4; ++i) {
        int im = sm.ndim - 4 + i;
        pad[i] = (im >= 0) ? sm.dims[im] : 1;
        if (pad[i] != target[i] && pad[i] != 1) return false;
    }
    int64_t s = 1;
    for (int i = 3; i >= 0; --i) {
        out_strides[i] = (pad[i] == 1) ? 0 : s;
        s *= pad[i];
    }
    return true;
}

// Coalesce trailing dimensions while each operand stays either contiguous
// or constant. Advance outer coordinates once per span without division.
template <int Inputs>
struct BroadcastSpans {
    const CompiledOp& op;
    const int64_t* strides[3];
    size_t offset[Inputs]{}, step[Inputs]{}, coord[KIRI_MAX_RANK]{};
    size_t width = 1;
    int outer;

    explicit BroadcastSpans(const CompiledOp& desc)
        : op(desc), strides{op.strides_a.data(), op.strides_b.data(), op.strides_c.data()}, outer(op.ndim) {
        static_assert(Inputs == 2 || Inputs == 3);
        for (; outer > 0; --outer) {
            const int d = outer - 1;
            if (op.shape[d] <= 1) continue;
            for (int j = 0; j < Inputs; ++j) {
                if (width == 1) step[j] = strides[j][d] != 0;
                if (size_t(strides[j][d]) != step[j] * width) return;
            }
            width *= size_t(op.shape[d]);
        }
    }

    void next() {
        for (int d = outer - 1; d >= 0; --d) {
            for (int j = 0; j < Inputs; ++j) offset[j] += size_t(strides[j][d]);
            if (++coord[d] < size_t(op.shape[d])) break;
            for (int j = 0; j < Inputs; ++j) offset[j] -= coord[d] * size_t(strides[j][d]);
            coord[d] = 0;
        }
    }
};

#if KIRI_EXEC_WASM_SIMD128
// Select raw bytes so NaN payloads, signed zeros and I64 values round trip.
template <size_t Width>
inline size_t where_span_wasm(const CompiledOp& op, const BroadcastSpans<3>& s, size_t dst) {
    auto load = [&](int j, size_t i) {
        const uint8_t* src = op.in_ptrs[j] + (s.offset[j] + s.step[j] * i) * Width;
        if constexpr (Width == 8) return s.step[j] ? wasm_v128_load(src) : wasm_v128_load64_splat(src);
        if constexpr (Width == 4) return s.step[j] ? wasm_v128_load(src) : wasm_v128_load32_splat(src);
        if constexpr (Width == 2) return s.step[j] ? wasm_v128_load64_zero(src) : wasm_v128_load16_splat(src);
        return s.step[j] ? wasm_v128_load32_zero(src) : wasm_v128_load8_splat(src);
    };
    size_t i = 0;
    if (!s.step[0]) {
        // A constant condition with a contiguous result used memcpy above.
        const int j = read_cond_bool(op.in_ptrs[0], op.in_dtypes[0], s.offset[0]) ? 1 : 2;
        const v128_t value = load(j, 0);
        for (; i + 16 / Width <= s.width; i += 16 / Width) {
            wasm_v128_store(op.out_ptr + (dst + i) * Width, value);
        }
        return i;
    }
    for (; i + 4 <= s.width; i += 4) {
        v128_t mask = condition4_wasm(op.in_ptrs[0], op.in_dtypes[0], s.offset[0] + i);
        uint8_t* out = op.out_ptr + (dst + i) * Width;
        if constexpr (Width == 8) {
            auto lo = wasm_i32x4_shuffle(mask, mask, 0, 0, 1, 1);
            auto hi = wasm_i32x4_shuffle(mask, mask, 2, 2, 3, 3);
            wasm_v128_store(out, wasm_v128_bitselect(load(1, i), load(2, i), lo));
            wasm_v128_store(out + 16, wasm_v128_bitselect(load(1, i + 2), load(2, i + 2), hi));
        } else {
            if constexpr (Width < 4) mask = wasm_i16x8_narrow_i32x4(mask, mask);
            if constexpr (Width < 2) mask = wasm_i8x16_narrow_i16x8(mask, mask);
            const v128_t y = wasm_v128_bitselect(load(1, i), load(2, i), mask);
            if constexpr (Width == 4) wasm_v128_store(out, y);
            if constexpr (Width == 2) wasm_v128_store64_lane(out, y, 0);
            if constexpr (Width == 1) wasm_v128_store32_lane(out, y, 0);
        }
    }
    return i;
}
#endif

template <bool Arithmetic = false, typename Fn>
void run_elementwise_binary(const CompiledOp& op, Fn&& fn) {
    const size_t n = op.out_numel;
    if (!n) return;
    const KiriDType dt0 = op.in_dtypes[0], dt1 = op.in_dtypes[1], dto = op.out_dtype;
    auto run = [&](size_t dst, size_t ia, size_t ib, size_t width, bool repeat_a, bool repeat_b) {
        if (dt0 == KIRI_DTYPE_F32 && dt1 == KIRI_DTYPE_F32 && dto == KIRI_DTYPE_F32) {
            const float* a = reinterpret_cast<const float*>(op.in_ptrs[0]) + ia;
            const float* b = reinterpret_cast<const float*>(op.in_ptrs[1]) + ib;
            float* out = reinterpret_cast<float*>(op.out_ptr) + dst;
            if (repeat_a) {
                const float value = *a;
                for (size_t i = 0; i < width; ++i) out[i] = fn(value, b[i]);
            } else if (repeat_b) {
                const float value = *b;
                for (size_t i = 0; i < width; ++i) out[i] = fn(a[i], value);
            } else {
                for (size_t i = 0; i < width; ++i) out[i] = fn(a[i], b[i]);
            }
        } else {
            const float a0 = repeat_a ? read_act_f32(op.in_ptrs[0], dt0, ia) : 0.f;
            const float b0 = repeat_b ? read_act_f32(op.in_ptrs[1], dt1, ib) : 0.f;
            size_t i = 0;
#if KIRI_EXEC_WASM_SIMD128
            if constexpr (Arithmetic) {
                // The same expression handles scalar and four-lane operands.
                // Promote FP16/BF16 once and round only after the operation.
                using Float4 = float __attribute__((vector_size(16)));
                for (; i + 4 <= width; i += 4) {
                    const v128_t a = repeat_a ? wasm_f32x4_splat(a0) : read_float4_wasm(op.in_ptrs[0], dt0, ia + i);
                    const v128_t b = repeat_b ? wasm_f32x4_splat(b0) : read_float4_wasm(op.in_ptrs[1], dt1, ib + i);
                    const Float4 result = fn(__builtin_bit_cast(Float4, a), __builtin_bit_cast(Float4, b));
                    write_float4_wasm(op.out_ptr, dto, dst + i, __builtin_bit_cast(v128_t, result));
                }
            }
#endif
            if (repeat_a) {
                for (; i < width; ++i) {
                    const float b = read_act_f32(op.in_ptrs[1], dt1, ib + i);
                    write_act_f32(op.out_ptr, dto, dst + i, fn(a0, b));
                }
            } else if (repeat_b) {
                for (; i < width; ++i) {
                    const float a = read_act_f32(op.in_ptrs[0], dt0, ia + i);
                    write_act_f32(op.out_ptr, dto, dst + i, fn(a, b0));
                }
            } else {
                for (; i < width; ++i) {
                    const float a = read_act_f32(op.in_ptrs[0], dt0, ia + i);
                    const float b = read_act_f32(op.in_ptrs[1], dt1, ib + i);
                    write_act_f32(op.out_ptr, dto, dst + i, fn(a, b));
                }
            }
        }
    };

    const bool scalar_a = op.in_numels[0] == 1, scalar_b = op.in_numels[1] == 1;
    if ((op.in_numels[0] == n || scalar_a) && (op.in_numels[1] == n || scalar_b)) {
        if (!scalar_a && !scalar_b && n >= 16384 && n <= static_cast<size_t>(kiri::max_int())) {
            kiri_parallel_for(static_cast<int>(n), 4096, [&](int s, int e) {
                run(s, s, s, e - s, false, false);
            });
        } else {
            run(0, 0, 0, n, scalar_a, scalar_b);
        }
        return;
    }
    BroadcastSpans<2> spans(op);
    for (size_t dst = 0; dst < n; dst += spans.width, spans.next()) {
        run(dst, spans.offset[0], spans.offset[1], spans.width, !spans.step[0], !spans.step[1]);
    }
}

} // namespace
} // namespace kiri

// Concrete KiriSession definition lives in kiri_session_internal.hpp

namespace kiri {
namespace {

inline void init_default_options(KiriSessionOptions& opts) noexcept {
    opts.struct_size = static_cast<uint32_t>(sizeof(KiriSessionOptions));
    opts.backend = KIRI_BACKEND_AUTO;
    opts.device_id = 0;
    opts.num_threads = 0;
    opts.enable_fusion = 1;
    opts.enable_repack = 1;
    opts.enable_graph_capture = 1;
    opts.kv_cache_dtype = -1;
    opts.enable_l2_pin = 1;
}

inline bool uses_paged_kv(const KiriSessionOptions& opts) noexcept {
    const int mode = opts.kv_cache_dtype;
    return mode == KIRI_DTYPE_I8 || mode == KIRI_KV_CACHE_I4 || mode == KIRI_KV_CACHE_PAGED;
}

inline KiriSessionOptions resolve_options(const KiriSessionOptions* opts) noexcept {
    KiriSessionOptions out{};
    init_default_options(out);
    if (!opts) return out;
    const size_t copy_n = opts->struct_size > 0
        ? kiri::min_val<size_t>(opts->struct_size, sizeof(KiriSessionOptions))
        : sizeof(KiriSessionOptions);
    kiri::mem_copy(&out, opts, copy_n);
    out.struct_size = static_cast<uint32_t>(sizeof(KiriSessionOptions));
    return out;
}

// =========================================================================
// Zero-Alloc Runtime Shape Propagation (Dynamic Symbolic Dimensions)
// =========================================================================

// Shared by static compilation and dynamic shape inference. Keep the
// intermediates wide and check the bounds used by the int-indexed kernels.
int window_length(int input, int kernel, int stride, int pad, int dilation, bool ceil_mode = false) {
    if (input <= 0 || kernel <= 0 || stride <= 0 || pad < 0 || dilation <= 0) return 0;
    const int64_t span = int64_t(dilation) * (kernel - 1) + 1;
    const int64_t padded = input + 2LL * pad;
    if (span > max_index || padded > max_index) return 0;
    const int64_t numerator = padded - span + (ceil_mode ? stride - 1 : 0);
    if (numerator < 0) return 0;
    int64_t out = numerator / stride + 1;
    if (ceil_mode && (out - 1) * stride >= int64_t(input) + pad) --out;
    if ((out - 1) * stride + span > max_index) return 0;
    return static_cast<int>(out);
}

int transpose_window_length(const CompiledOp& op) {
    if (op.pad_w < 0 || op.output_pad_w < 0) return 0;
    const int64_t extent = int64_t(op.L_in - 1) * op.stride_w
                         + int64_t(op.dil_w) * (op.K_w - 1) + op.output_pad_w + 1;
    const int64_t out = extent - 2LL * op.pad_w;
    return extent <= max_index && out > 0 ? static_cast<int>(out) : 0;
}

bool sdpa_mask_layout(KiriSession& sess, CompiledOp& op) {
    if (!op.sdpa_has_mask) return true;
    RuntimeShape mask;
    if (op.w0) {
        if (op.w0->shape.size() > 4) return false;
        mask.ndim = static_cast<int>(op.w0->shape.size());
        for (int i = 0; i < mask.ndim; ++i) mask.dims[i] = op.w0->shape[i];
    } else {
        mask = sess.runtime_shapes[op.in_tensor_idx[3]];
    }
    return compute_sdpa_mask_strides(mask, op.B, op.H, op.T_q, op.T_kv, op.mask_strides);
}

// Validate every output separately, including projections whose weights
// are shared by horizontal fusion. An empty dynamic slice has zero bytes.
static bool bind_output_shape(KiriSession& sess, size_t out_idx) {
    const auto& out_td = sess.graph.tensors[out_idx];
    const auto& sout = sess.runtime_shapes[out_idx];
    // Check dimensions before multiplying. This also protects temporary
    // buffers sized from the per-axis maxima (not just the arena capacity).
    if (sout.ndim != static_cast<int>(out_td.max_shape.size())) return false;
    for (int d = 0; d < sout.ndim; ++d) {
        if (sout.dims[d] < 0 || sout.dims[d] > out_td.max_shape[d]) return false;
        if (!sess.has_dynamic_dims && !sess.has_runtime_shape_ops &&
            sout.dims[d] != out_td.max_shape[d]) return false;
    }
    if (size_t(sout.numel()) > out_td.bytes / dtype_nbytes(out_td.dtype)) return false;
    // Bind any unbound output symbolic dims produced by ops like conv1d/conv2d
    const TensorSymMap& out_smap = sess.tensor_sym_maps[out_idx];
    for (int d = 0; d < sout.ndim && d < out_smap.ndim; ++d) {
        int sym_i = out_smap.sym_idx[d];
        if (sym_i >= 0 && !sess.sym_dims[static_cast<size_t>(sym_i)].bound) {
            sess.sym_dims[static_cast<size_t>(sym_i)].cur_val = sout.dims[d];
            sess.sym_dims[static_cast<size_t>(sym_i)].bound = true;
        }
    }

    return true;
}

bool propagate_single_op_shape(KiriSession& sess, size_t oi, Str& error) {
    CompiledOp& cop = sess.ops[oi];
    if (cop.kind == OpKind::Nop) return true;
    const RuntimeShape& s0 = sess.runtime_shapes[cop.in_tensor_idx[0]];
    const size_t out_idx = cop.out_tensor_idx;
    const TensorDesc& out_td = sess.graph.tensors[out_idx];
    RuntimeShape& sout = sess.runtime_shapes[out_idx];

    for (int i = 0; i < cop.num_inputs; ++i) {
        cop.in_numels[i] = static_cast<size_t>(sess.runtime_shapes[cop.in_tensor_idx[i]].numel());
    }

    switch (cop.kind) {
        case OpKind::Nop:
            return true;
        case OpKind::FusedSwiglu: {
            if (s0.ndim != sess.runtime_shapes[cop.in_tensor_idx[1]].ndim) return false;
            sout = s0;
            break;
        }
        case OpKind::FusedResidualRmsNorm: {
            if (s0.ndim < 1 || s0.dims[s0.ndim - 1] != cop.K) return false;
            sess.runtime_shapes[cop.aux_out_tensor_idx] = s0;
            sout = s0;
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            break;
        }
        case OpKind::Linear:
        case OpKind::E8Linear:
        case OpKind::TrellisLinear:
        case OpKind::W4Linear:
        case OpKind::W8Linear:
        case OpKind::SharedBasisLinear:
        case OpKind::AffineBypassFfn:
        case OpKind::LicmLinear: {
            if (s0.ndim < 1 || s0.dims[s0.ndim - 1] != cop.K) return false;
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            if (cop.fused_residual && cop.in_numels[1] != size_t(cop.M) * cop.N) {
                error = "Fused residual size does not match projection output";
                return false;
            }
            if (cop.horiz_count > 0) {
                for (int k = 0; k < cop.horiz_count; ++k) {
                    const size_t htid = cop.horiz_out_tidx[k];
                    RuntimeShape& hs = sess.runtime_shapes[htid];
                    hs = s0;
                    hs.dims[hs.ndim - 1] = cop.horiz_N[k];
                    if (!bind_output_shape(sess, htid)) {
                        error = "Horizontal fused linear output exceeds max shape";
                        return false;
                    }
                }
                cop.out_numel = static_cast<size_t>(cop.M) * static_cast<size_t>(cop.N);
                return true;
            }
            sout = s0;
            sout.dims[sout.ndim - 1] = cop.N;
            break;
        }
        case OpKind::SharedFwht:
        case OpKind::LayerNorm:
        case OpKind::RmsNorm: {
            if (s0.ndim < 1 || s0.dims[s0.ndim - 1] != cop.K) return false;
            sout = s0;
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            break;
        }
        case OpKind::BatchNorm:
        case OpKind::GroupNorm: {
            if (s0.ndim < 2 || s0.dims[0] <= 0 || s0.dims[1] != cop.C_in) return false;
            sout = s0;
            cop.B = static_cast<int>(s0.dims[0]);
            cop.inner_size = static_cast<int64_t>(cop.in_numels[0]) / (static_cast<int64_t>(cop.B) * cop.C_in);
            break;
        }
        case OpKind::Silu:
        case OpKind::Gelu:
        case OpKind::Relu:
        case OpKind::Neg:
        case OpKind::Exp:
        case OpKind::Log:
        case OpKind::Sqrt:
        case OpKind::Tanh:
        case OpKind::Sin:
        case OpKind::Cos:
        case OpKind::Snake1d:
        case OpKind::Sigmoid:
        case OpKind::Scale:
        case OpKind::Cast: {
            sout = s0;
            break;
        }
        case OpKind::Pow: {
            if (cop.flag0 && cop.num_inputs >= 2) {
                const RuntimeShape& s1 = sess.runtime_shapes[cop.in_tensor_idx[1]];
                if (!compute_broadcast_strides_rt(s0, s1, sout, cop)) return false;
            } else {
                sout = s0;
            }
            break;
        }
        case OpKind::Glu: {
            if (s0.ndim < 1 || s0.dims[s0.ndim - 1] <= 0 || (s0.dims[s0.ndim - 1] & 1) != 0) return false;
            sout = s0;
            sout.dims[sout.ndim - 1] = s0.dims[s0.ndim - 1] / 2;
            cop.K = static_cast<int>(sout.dims[sout.ndim - 1]);
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(s0.dims[s0.ndim - 1]));
            break;
        }
        case OpKind::Softmax:
        case OpKind::LogSoftmax: {
            sout = s0;
            cop.outer_size = 1;
            for (int i = 0; i < cop.axis; ++i) cop.outer_size *= s0.dims[i];
            cop.in_axis_dim = s0.dims[cop.axis];
            cop.inner_size = 1;
            for (int i = cop.axis + 1; i < s0.ndim; ++i) cop.inner_size *= s0.dims[i];
            break;
        }
        case OpKind::ReduceSum:
        case OpKind::ReduceMean:
        case OpKind::Argmax: {
            if (s0.dims[cop.axis] == 0 && cop.kind != OpKind::ReduceSum) return false;
            cop.outer_size = 1;
            for (int i = 0; i < cop.axis; ++i) cop.outer_size *= s0.dims[i];
            cop.in_axis_dim = s0.dims[cop.axis];
            cop.inner_size = 1;
            for (int i = cop.axis + 1; i < s0.ndim; ++i) cop.inner_size *= s0.dims[i];
            if (cop.flag0) {
                // keepdim == true
                sout = s0;
                sout.dims[cop.axis] = 1;
            } else if (s0.ndim == 1) {
                if (cop.flag2) {
                    sout.ndim = 1;
                    sout.dims[0] = 1;
                } else {
                    sout.ndim = 0;
                }
            } else {
                sout.ndim = s0.ndim - 1;
                int dst_d = 0;
                for (int d = 0; d < s0.ndim; ++d) {
                    if (d != cop.axis) sout.dims[dst_d++] = s0.dims[d];
                }
            }
            break;
        }
        case OpKind::Conv1d: {
            if (s0.ndim < 2 || s0.dims[s0.ndim - 2] != cop.C_in ||
                !valid_padding(cop.pad_mode, s0.dims[s0.ndim - 1], cop.pad_w)) return false;
            if (s0.ndim == 3) {
                cop.B = static_cast<int>(s0.dims[0]);
                cop.C_in = static_cast<int>(s0.dims[1]);
                cop.L_in = static_cast<int>(s0.dims[2]);
                cop.L_out = window_length(cop.L_in, cop.K_w, cop.stride_w, cop.pad_w, cop.dil_w);
                if (cop.L_out <= 0) return false;
                sout.ndim = 3;
                sout.dims[0] = cop.B;
                sout.dims[1] = cop.C_out;
                sout.dims[2] = cop.L_out;
            } else if (s0.ndim == 2) {
                cop.B = 1;
                cop.C_in = static_cast<int>(s0.dims[0]);
                cop.L_in = static_cast<int>(s0.dims[1]);
                cop.L_out = window_length(cop.L_in, cop.K_w, cop.stride_w, cop.pad_w, cop.dil_w);
                if (cop.L_out <= 0) return false;
                sout.ndim = 2;
                sout.dims[0] = cop.C_out;
                sout.dims[1] = cop.L_out;
            } else {
                return false;
            }
            break;
        }
        case OpKind::ConvTranspose1d: {
            if (s0.ndim < 2 || s0.dims[s0.ndim - 2] != cop.C_in) return false;
            if (s0.ndim == 3) {
                cop.B = static_cast<int>(s0.dims[0]);
                cop.C_in = static_cast<int>(s0.dims[1]);
                cop.L_in = static_cast<int>(s0.dims[2]);
                cop.L_out = transpose_window_length(cop);
                if (cop.L_out <= 0) return false;
                sout.ndim = 3;
                sout.dims[0] = cop.B;
                sout.dims[1] = cop.C_out;
                sout.dims[2] = cop.L_out;
            } else if (s0.ndim == 2) {
                cop.B = 1;
                cop.C_in = static_cast<int>(s0.dims[0]);
                cop.L_in = static_cast<int>(s0.dims[1]);
                cop.L_out = transpose_window_length(cop);
                if (cop.L_out <= 0) return false;
                sout.ndim = 2;
                sout.dims[0] = cop.C_out;
                sout.dims[1] = cop.L_out;
            } else {
                return false;
            }
            break;
        }
        case OpKind::Conv2d: {
            if (s0.ndim != 3 && s0.ndim != 4) return false;
            cop.B = s0.ndim == 4 ? static_cast<int>(s0.dims[0]) : 1;
            if (s0.dims[s0.ndim - 3] != cop.C_in ||
                !valid_padding(cop.pad_mode, s0.dims[s0.ndim - 2], cop.pad_h) ||
                !valid_padding(cop.pad_mode, s0.dims[s0.ndim - 1], cop.pad_w)) return false;
            cop.H_in = static_cast<int>(s0.dims[s0.ndim - 2]);
            cop.W_in = static_cast<int>(s0.dims[s0.ndim - 1]);
            cop.H_out = window_length(cop.H_in, cop.K_h, cop.stride_h, cop.pad_h, cop.dil_h);
            cop.W_out = window_length(cop.W_in, cop.K_w, cop.stride_w, cop.pad_w, cop.dil_w);
            if (cop.H_out <= 0 || cop.W_out <= 0) return false;
            sout = s0;
            sout.dims[s0.ndim - 3] = cop.C_out;
            sout.dims[s0.ndim - 2] = cop.H_out;
            sout.dims[s0.ndim - 1] = cop.W_out;
            break;
        }
        case OpKind::AvgPool1d:
        case OpKind::MaxPool1d: {
            if (s0.ndim == 3) {
                cop.B = static_cast<int>(s0.dims[0]);
                cop.C_in = static_cast<int>(s0.dims[1]);
                cop.L_in = static_cast<int>(s0.dims[2]);
                cop.L_out = window_length(cop.L_in, cop.K_w, cop.stride_w, cop.pad_w, cop.dil_w, cop.ceil_mode);
                if (cop.L_out <= 0) return false;
                sout.ndim = 3;
                sout.dims[0] = cop.B;
                sout.dims[1] = cop.C_in;
                sout.dims[2] = cop.L_out;
            } else if (s0.ndim == 2) {
                cop.B = 1;
                cop.C_in = static_cast<int>(s0.dims[0]);
                cop.L_in = static_cast<int>(s0.dims[1]);
                cop.L_out = window_length(cop.L_in, cop.K_w, cop.stride_w, cop.pad_w, cop.dil_w, cop.ceil_mode);
                if (cop.L_out <= 0) return false;
                sout.ndim = 2;
                sout.dims[0] = cop.C_in;
                sout.dims[1] = cop.L_out;
            } else {
                return false;
            }
            break;
        }
        case OpKind::AvgPool2d:
        case OpKind::MaxPool2d: {
            if (s0.ndim != 3 && s0.ndim != 4) return false;
            cop.B = s0.ndim == 4 ? static_cast<int>(s0.dims[0]) : 1;
            if (s0.dims[s0.ndim - 3] != cop.C_in ||
                !valid_padding(cop.pad_mode, s0.dims[s0.ndim - 2], cop.pad_h) ||
                !valid_padding(cop.pad_mode, s0.dims[s0.ndim - 1], cop.pad_w)) return false;
            cop.H_in = static_cast<int>(s0.dims[s0.ndim - 2]);
            cop.W_in = static_cast<int>(s0.dims[s0.ndim - 1]);
            cop.H_out = window_length(cop.H_in, cop.K_h, cop.stride_h, cop.pad_h, cop.dil_h, cop.ceil_mode);
            cop.W_out = window_length(cop.W_in, cop.K_w, cop.stride_w, cop.pad_w, cop.dil_w, cop.ceil_mode);
            if (cop.H_out <= 0 || cop.W_out <= 0) return false;
            sout = s0;
            sout.dims[s0.ndim - 3] = cop.C_in;
            sout.dims[s0.ndim - 2] = cop.H_out;
            sout.dims[s0.ndim - 1] = cop.W_out;
            break;
        }
        case OpKind::Matmul: {
            const RuntimeShape& s1 = sess.runtime_shapes[cop.in_tensor_idx[1]];
            if (!compute_matmul_batch_strides(s0, s1, sout, cop)) return false;
            break;
        }
        case OpKind::Sdpa: {
            const RuntimeShape& sk = sess.runtime_shapes[cop.in_tensor_idx[1]];
            const RuntimeShape& sv = sess.runtime_shapes[cop.in_tensor_idx[2]];
            if (s0.ndim == 4 && sk.ndim == 4 && sv.ndim == 4) {
                cop.B    = static_cast<int>(s0.dims[0]);
                cop.H    = static_cast<int>(s0.dims[1]);
                cop.T_q  = static_cast<int>(s0.dims[2]);
                cop.D    = static_cast<int>(s0.dims[3]);
                cop.H_kv = static_cast<int>(sk.dims[1]);
                cop.T_kv = static_cast<int>(sk.dims[2]);
                if (sk.dims[0] != cop.B || sv.dims[0] != cop.B ||
                    sv.dims[1] != cop.H_kv || sv.dims[2] != cop.T_kv ||
                    sk.dims[3] != cop.D ||
                    cop.H_kv <= 0 || (cop.H % cop.H_kv) != 0) {
                    return false;
                }
                sout = s0;
            } else if (s0.ndim == 3 && sk.ndim == 3 && sv.ndim == 3) {
                cop.B    = 1;
                cop.H    = static_cast<int>(s0.dims[0]);
                cop.T_q  = static_cast<int>(s0.dims[1]);
                cop.D    = static_cast<int>(s0.dims[2]);
                cop.H_kv = static_cast<int>(sk.dims[0]);
                cop.T_kv = static_cast<int>(sk.dims[1]);
                if (sv.dims[0] != cop.H_kv || sv.dims[1] != cop.T_kv ||
                    sk.dims[2] != cop.D ||
                    cop.H_kv <= 0 || (cop.H % cop.H_kv) != 0) {
                    return false;
                }
                sout = s0;
            } else {
                return false;
            }
            cop.D_v = static_cast<int>(sv.dims[sv.ndim - 1]);
            sout.dims[sout.ndim - 1] = cop.D_v;
            if (cop.T_kv <= 0 || cop.D <= 0 || cop.D_v <= 0) return false;
            if (!sdpa_mask_layout(sess, cop)) {
                error = "Op #" + to_str(oi) + " (sdpa) mask must broadcast to [B, H, T_q, T_kv]";
                return false;
            }
            if (cop.sdpa_default_scale) cop.f0 = 1.0f / kiri::math::sqrt(static_cast<float>(cop.D));
            break;
        }
        case OpKind::Rope: {
            sout = s0;
            if (s0.ndim == 4) {
                cop.B = static_cast<int>(s0.dims[0]);
                if (!cop.flag0) { // BHTD
                    cop.H   = static_cast<int>(s0.dims[1]);
                    cop.T_q = static_cast<int>(s0.dims[2]);
                    cop.D   = static_cast<int>(s0.dims[3]);
                } else { // BTHD
                    cop.T_q = static_cast<int>(s0.dims[1]);
                    cop.H   = static_cast<int>(s0.dims[2]);
                    cop.D   = static_cast<int>(s0.dims[3]);
                }
            } else if (s0.ndim == 3) {
                cop.B = static_cast<int>(s0.dims[0]);
                cop.H = 1;
                cop.T_q = static_cast<int>(s0.dims[1]);
                cop.D = static_cast<int>(s0.dims[2]);
            } else {
                return false;
            }
            if (cop.D < cop.rotary_dim || (cop.flag2 && cop.in_numels[1] != 1)) return false;
            if (cop.rope_table_idx >= 0) {
                if (cop.T_q > sess.rope_tables[static_cast<size_t>(cop.rope_table_idx)].max_t) {
                    return false;
                }
            }
            break;
        }
        case OpKind::Add:
        case OpKind::Sub:
        case OpKind::Mul:
        case OpKind::Div:
        case OpKind::ResidualAdd: {
            if (cop.num_inputs == 1) { sout = s0; break; }
            const RuntimeShape& s1 = sess.runtime_shapes[cop.in_tensor_idx[1]];
            if (!compute_broadcast_strides_rt(s0, s1, sout, cop)) return false;
            break;
        }
        case OpKind::Where: {
            const RuntimeShape& s1 = sess.runtime_shapes[cop.in_tensor_idx[1]];
            const RuntimeShape& s2 = sess.runtime_shapes[cop.in_tensor_idx[2]];
            if (!compute_broadcast3_strides_rt(s0, s1, s2, sout, cop)) return false;
            break;
        }
        case OpKind::Gather: {
            const RuntimeShape& s1 = sess.runtime_shapes[cop.in_tensor_idx[1]];
            if (cop.flag0) {
                // PyTorch torch.gather mode
                if (s0.ndim != s1.ndim) return false;
                sout = s1;
                cop.ndim = s0.ndim;
                cop.in_axis_dim = s0.dims[cop.axis];
                int64_t sa = 1, so = 1;
                for (int d = s0.ndim - 1; d >= 0; --d) {
                    if (d != cop.axis && s1.dims[d] > s0.dims[d]) return false;
                    cop.strides_a[d] = sa;
                    cop.out_strides[d] = so;
                    sa *= s0.dims[d];
                    so *= sout.dims[d];
                }
            } else {
                // ONNX / NumPy take mode
                const int out_nd = s0.ndim + s1.ndim - 1;
                if (out_nd > KIRI_MAX_RANK) return false;
                sout.ndim = out_nd;
                int dst_d = 0;
                cop.outer_size = 1;
                for (int d = 0; d < cop.axis; ++d) {
                    sout.dims[dst_d++] = s0.dims[d];
                    cop.outer_size *= s0.dims[d];
                }
                cop.in_axis_dim = s0.dims[cop.axis];
                for (int d = 0; d < s1.ndim; ++d) {
                    sout.dims[dst_d++] = s1.dims[d];
                }
                cop.inner_size = 1;
                for (int d = cop.axis + 1; d < s0.ndim; ++d) {
                    sout.dims[dst_d++] = s0.dims[d];
                    cop.inner_size *= s0.dims[d];
                }
                cop.M = static_cast<int>(cop.in_numels[1]);
            }
            break;
        }
        case OpKind::Embedding:
        case OpKind::E8Embedding: {
            if (s0.ndim + 1 > KIRI_MAX_RANK) return false;
            sout.ndim = s0.ndim + 1;
            for (int i = 0; i < s0.ndim; ++i) sout.dims[i] = s0.dims[i];
            sout.dims[s0.ndim] = cop.K;
            cop.M = static_cast<int>(cop.in_numels[0]);
            break;
        }
        case OpKind::Constant: {
            if (!cop.w0) return false;
            sout.ndim = static_cast<int>(cop.w0->shape.size());
            for (int i = 0; i < sout.ndim; ++i) sout.dims[i] = cop.w0->shape[static_cast<size_t>(i)];
            break;
        }
        case OpKind::Transpose: {
            const int nd = s0.ndim;
            cop.ndim = nd;
            sout.ndim = nd;
            int64_t in_st[KIRI_MAX_RANK];
            int64_t st = 1;
            for (int i = nd - 1; i >= 0; --i) {
                in_st[i] = st;
                st *= s0.dims[i];
            }
            st = 1;
            for (int i = nd - 1; i >= 0; --i) {
                int src_d = cop.perm[i];
                sout.dims[i] = s0.dims[src_d];
                cop.shape[i] = sout.dims[i];
                cop.strides_a[i] = in_st[src_d];
                cop.out_strides[i] = st;
                st *= sout.dims[i];
            }
            break;
        }
        case OpKind::Reshape: {
            const int64_t in_nel = s0.numel();
            const TensorSymMap& smap = sess.tensor_sym_maps[out_idx];
            const int nd = static_cast<int>(out_td.max_shape.size());
            sout.ndim = nd;

            int unknown_dim = -1;
            int64_t known_prod = 1;
            bool used_attr_neg1 = false;

            if (cop.has_reshape_attr && cop.reshape_attr_ndim == nd) {
                for (int d = 0; d < nd; ++d) {
                    int64_t ad = cop.reshape_attr_dims[d];
                    int sym_i = (d < smap.ndim) ? smap.sym_idx[d] : -1;
                    if (ad == -1) {
                        if (unknown_dim >= 0) return false;
                        unknown_dim = d;
                        used_attr_neg1 = true;
                    } else if (sym_i >= 0 && sess.sym_dims[static_cast<size_t>(sym_i)].bound) {
                        sout.dims[d] = sess.sym_dims[static_cast<size_t>(sym_i)].cur_val;
                        if (sout.dims[d] <= 0 || sout.dims[d] > max_index / known_prod) return false;
                        known_prod *= sout.dims[d];
                    } else {
                        sout.dims[d] = ad;
                        if (ad <= 0 || ad > max_index / known_prod) return false;
                        known_prod *= ad;
                    }
                }
            } else {
                for (int d = 0; d < nd; ++d) {
                    int sym_i = (d < smap.ndim) ? smap.sym_idx[d] : -1;
                    if (sym_i >= 0) {
                        const SymDim& sd = sess.sym_dims[static_cast<size_t>(sym_i)];
                        if (sd.bound) {
                            sout.dims[d] = sd.cur_val;
                            if (sout.dims[d] <= 0 || sout.dims[d] > max_index / known_prod) return false;
                            known_prod *= sout.dims[d];
                        } else {
                            if (unknown_dim >= 0) return false;
                            unknown_dim = d;
                        }
                    } else {
                        sout.dims[d] = out_td.max_shape[static_cast<size_t>(d)];
                        if (sout.dims[d] <= 0 || sout.dims[d] > max_index / known_prod) return false;
                        known_prod *= sout.dims[d];
                    }
                }
            }

            if (unknown_dim >= 0) {
                if (known_prod <= 0 || (in_nel % known_prod) != 0) return false;
                int64_t inferred = in_nel / known_prod;
                if (inferred > out_td.max_shape[static_cast<size_t>(unknown_dim)]) return false;
                sout.dims[unknown_dim] = inferred;
                int sym_i = (unknown_dim < smap.ndim) ? smap.sym_idx[unknown_dim] : -1;
                if (sym_i >= 0) {
                    sess.sym_dims[static_cast<size_t>(sym_i)].cur_val = inferred;
                    sess.sym_dims[static_cast<size_t>(sym_i)].bound = true;
                }
            } else if (known_prod != in_nel && !used_attr_neg1) {
                int sym_cand = -1;
                int64_t other_prod = 1;
                for (int d = 0; d < nd; ++d) {
                    int sym_i = (d < smap.ndim) ? smap.sym_idx[d] : -1;
                    if (sym_i >= 0 && sym_cand < 0 && d > 0) {
                        sym_cand = d;
                    } else {
                        other_prod *= sout.dims[d];
                    }
                }
                if (sym_cand >= 0 && other_prod > 0 && (in_nel % other_prod) == 0) {
                    int64_t inferred = in_nel / other_prod;
                    if (inferred > out_td.max_shape[static_cast<size_t>(sym_cand)]) return false;
                    sout.dims[sym_cand] = inferred;
                } else {
                    return false;
                }
            }
            if (sout.numel() != in_nel) return false;
            break;
        }
        case OpKind::Concat: {
            sout = s0;
            cop.outer_size = 1;
            for (int i = 0; i < cop.axis; ++i) cop.outer_size *= s0.dims[i];
            cop.inner_size = 1;
            for (int i = cop.axis + 1; i < s0.ndim; ++i) cop.inner_size *= s0.dims[i];
            int64_t sum_ax = 0;
            for (int i = 0; i < cop.num_inputs; ++i) {
                const RuntimeShape& si = sess.runtime_shapes[cop.in_tensor_idx[i]];
                if (si.ndim != s0.ndim || cop.in_dtypes[i] != cop.out_dtype) return false;
                for (int d = 0; d < si.ndim; ++d)
                    if (d != cop.axis && si.dims[d] != s0.dims[d]) return false;
                cop.concat_dims[i] = si.dims[cop.axis];
                sum_ax += si.dims[cop.axis];
            }
            cop.out_axis_dim = sum_ax;
            sout.dims[cop.axis] = sum_ax;
            break;
        }
        case OpKind::Slice: {
            sout = s0;
            int64_t dim = s0.dims[cop.axis];
            int64_t st = cop.orig_slice_start;
            int64_t en = cop.slice_end_omitted ? dim : cop.orig_slice_end;
            if (cop.part_count) {
                // A traced graph has fixed arity. PyTorch may return fewer
                // chunks for short inputs, which cannot be represented here.
                if (dim <= 0) return false;
                const int64_t width = cop.chunks ? 1 + (dim - 1) / cop.chunks : cop.split_size;
                if (1 + (dim - 1) / width != cop.part_count) return false;
                st = width * cop.part_index;
                en = st + width;
            }
            if (st < 0) st += dim;
            if (en < 0) en += dim;
            st = kiri::clamp_val<int64_t>(st, 0, dim);
            en = kiri::clamp_val<int64_t>(en, st, dim);
            cop.slice_start = st;
            cop.slice_end = en;
            cop.in_axis_dim = dim;
            cop.out_axis_dim = en - st;
            cop.outer_size = 1;
            for (int i = 0; i < cop.axis; ++i) cop.outer_size *= s0.dims[i];
            cop.inner_size = 1;
            for (int i = cop.axis + 1; i < s0.ndim; ++i) cop.inner_size *= s0.dims[i];
            sout.dims[cop.axis] = cop.out_axis_dim;
            break;
        }
        case OpKind::Pad: {
            const int nd = s0.ndim;
            if (nd <= 0 || nd > KIRI_MAX_RANK) return false;
            sout.ndim = nd;
            cop.ndim = nd;
            for (int d = 0; d < nd; ++d) {
                const int64_t in_d = s0.dims[d];
                const int64_t pb = cop.pad_before[d];
                const int64_t pa = cop.pad_after[d];
                const int64_t out_d = in_d + pb + pa;
                if (out_d < 0) return false;
                if (cop.pad_mode != PadMode::Zero) {
                    if (pb < 0 || pa < 0 || in_d <= 0) return false;
                    if (cop.pad_mode == PadMode::Reflect && (pb >= in_d || pa >= in_d)) return false;
                    if (cop.pad_mode == PadMode::Circular && (pb > in_d || pa > in_d)) return false;
                }
                sout.dims[d] = out_d;
                cop.shape[d] = in_d;
            }
            int64_t st_in = 1;
            int64_t st_out = 1;
            for (int d = nd - 1; d >= 0; --d) {
                cop.strides_a[d] = st_in;
                cop.out_strides[d] = st_out;
                st_in *= s0.dims[d];
                st_out *= sout.dims[d];
            }
            break;
        }
        case OpKind::RelShift: {
            if (s0.ndim < 2) return false;
            const int nd = s0.ndim;
            cop.outer_size = 1;
            for (int i = 0; i < nd - 2; ++i) cop.outer_size *= s0.dims[i];
            cop.T_q = static_cast<int>(s0.dims[nd - 2]);
            cop.L_in = static_cast<int>(s0.dims[nd - 1]);
            cop.L_out = cop.flag1 ? static_cast<int>(cop.max_out_t) : cop.T_q;
            if (cop.L_out <= 0 || cop.L_out > cop.L_in) return false;
            sout = s0;
            sout.dims[nd - 1] = cop.L_out;
            break;
        }
        case OpKind::Stft: {
            if (s0.ndim == 2) {
                cop.B = static_cast<int>(s0.dims[0]);
                cop.L_in = static_cast<int>(s0.dims[1]);
                cop.flag1 = false;
            } else if (s0.ndim == 1) {
                cop.B = 1;
                cop.L_in = static_cast<int>(s0.dims[0]);
                cop.flag1 = true;
            } else {
                return false;
            }
            const int l_eff = cop.flag0 ? (cop.L_in + 2 * (cop.stft_n_fft / 2)) : cop.L_in;
            if (l_eff < cop.stft_n_fft ||
                !valid_padding(cop.pad_mode, cop.L_in, cop.flag0 ? cop.stft_n_fft / 2 : 0)) return false;
            cop.L_out = (l_eff - cop.stft_n_fft) / cop.stft_hop + 1;
            const int n_bins = cop.stft_n_fft / 2 + 1;
            if (cop.stft_mode == 2) {
                if (!cop.flag1) {
                    sout.ndim = 4;
                    sout.dims[0] = cop.B; sout.dims[1] = 2; sout.dims[2] = n_bins; sout.dims[3] = cop.L_out;
                } else {
                    sout.ndim = 3;
                    sout.dims[0] = 2; sout.dims[1] = n_bins; sout.dims[2] = cop.L_out;
                }
            } else {
                if (!cop.flag1) {
                    sout.ndim = 3;
                    sout.dims[0] = cop.B; sout.dims[1] = n_bins; sout.dims[2] = cop.L_out;
                } else {
                    sout.ndim = 2;
                    sout.dims[0] = n_bins; sout.dims[1] = cop.L_out;
                }
            }
            break;
        }
        case OpKind::Istft: {
            int n_bins = 0, n_frames = 0;
            if (cop.flag2) {
                const RuntimeShape& phase = sess.runtime_shapes[cop.in_tensor_idx[1]];
                if (s0.ndim != phase.ndim) return false;
                for (int d = 0; d < s0.ndim; ++d) if (s0.dims[d] != phase.dims[d]) return false;
            } else if (s0.ndim < 3 || s0.dims[s0.ndim - 3] != 2) {
                return false;
            }
            if (!cop.flag2) {
                // complex spec: [B, 2, n_bins, n_frames] or [2, n_bins, n_frames]
                if (s0.ndim == 4) {
                    cop.B = static_cast<int>(s0.dims[0]);
                    n_bins = static_cast<int>(s0.dims[2]);
                    n_frames = static_cast<int>(s0.dims[3]);
                    cop.flag1 = false;
                } else if (s0.ndim == 3) {
                    cop.B = 1;
                    n_bins = static_cast<int>(s0.dims[1]);
                    n_frames = static_cast<int>(s0.dims[2]);
                    cop.flag1 = true;
                } else {
                    return false;
                }
            } else {
                // mag + phase: [B, n_bins, n_frames] or [n_bins, n_frames]
                if (s0.ndim == 3) {
                    cop.B = static_cast<int>(s0.dims[0]);
                    n_bins = static_cast<int>(s0.dims[1]);
                    n_frames = static_cast<int>(s0.dims[2]);
                    cop.flag1 = false;
                } else if (s0.ndim == 2) {
                    cop.B = 1;
                    n_bins = static_cast<int>(s0.dims[0]);
                    n_frames = static_cast<int>(s0.dims[1]);
                    cop.flag1 = true;
                } else {
                    return false;
                }
            }
            if (n_bins != cop.stft_n_fft / 2 + 1 || n_frames <= 0) return false;
            cop.L_in = n_frames;
            const int full_len = cop.stft_n_fft + (n_frames - 1) * cop.stft_hop;
            cop.L_out = (cop.stft_length > 0)
                ? cop.stft_length
                : (cop.flag0 ? (full_len - 2 * (cop.stft_n_fft / 2)) : full_len);
            if (cop.L_out <= 0) return false;
            if (!cop.flag1) {
                sout.ndim = 2;
                sout.dims[0] = cop.B;
                sout.dims[1] = cop.L_out;
            } else {
                sout.ndim = 1;
                sout.dims[0] = cop.L_out;
            }
            break;
        }
        case OpKind::LengthRegulate: {
            const RuntimeShape& durations = sess.runtime_shapes[cop.in_tensor_idx[1]];
            if (durations.ndim != s0.ndim - 1) return false;
            for (int d = 0; d < durations.ndim; ++d) if (durations.dims[d] != s0.dims[d]) return false;
            if (s0.ndim == 3) {
                cop.B = static_cast<int>(s0.dims[0]);
                cop.T_q = static_cast<int>(s0.dims[1]);
                cop.D = static_cast<int>(s0.dims[2]);
                cop.flag1 = false;
            } else if (s0.ndim == 2) {
                cop.B = 1;
                cop.T_q = static_cast<int>(s0.dims[0]);
                cop.D = static_cast<int>(s0.dims[1]);
                cop.flag1 = true;
            } else {
                return false;
            }
            // A padded output slot can be larger than the maximum live
            // sequence. Downstream validation must use the actual limit.
            sout = s0;
            sout.dims[s0.ndim - 2] = cop.max_out_t;
            return true;
        }
        case OpKind::KvCacheUpdate: {
            // Runtime cached length is updated during execute_op; validate outer/inner here.
            if (s0.ndim <= cop.axis) return false;
            cop.outer_size = 1;
            for (int i = 0; i < cop.axis; ++i) cop.outer_size *= s0.dims[i];
            cop.in_axis_dim = s0.dims[cop.axis];
            cop.inner_size = 1;
            for (int i = cop.axis + 1; i < s0.ndim; ++i) cop.inner_size *= s0.dims[i];
            sout = s0;
            sout.dims[cop.axis] = cop.max_out_t;
            return true;
        }
    }

    if (!bind_output_shape(sess, out_idx)) return false;
    cop.out_numel = static_cast<size_t>(sout.numel());
    return true;
}

bool propagate_runtime_shapes(KiriSession& sess) {
    const size_t n_ops = sess.ops.size();
    for (size_t oi = 0; oi < n_ops; ++oi) {
        if (!propagate_single_op_shape(sess, oi, sess.last_error)) return false;
    }
    return true;
}

// =========================================================================
// Load-Time Session Compilation
// =========================================================================

// Validate the physical layout used by the kernels, independently of the
// safetensors header's internal byte count. In particular, packed rows round up.
int group_count(int width, int group) {
    return group <= 0 ? 1 : 1 + (width - 1) / group;
}

bool matrix_shape(const TensorView* w, int rows, int cols) {
    return w && w->shape.size() == 2 && w->shape[0] == rows && w->shape[1] == cols;
}

bool dense_matrix(const TensorView* w, int rows, int cols) {
    return matrix_shape(w, rows, cols) && is_float_dtype(w->dtype);
}

bool packed_matrix(const TensorView* w, int rows, int cols, KiriDType dtype) {
    return matrix_shape(w, rows, dtype == KIRI_DTYPE_U8 ? group_count(cols, 2) : cols)
        && w->dtype == dtype;
}

bool scale_matrix(const TensorView* s, int rows, int groups) {
    return s && is_float_dtype(s->dtype) &&
           (matrix_shape(s, rows, groups) ||
            (groups == 1 && s->shape.size() == 1 && s->shape[0] == rows));
}

bool optional_vector(const TensorView* w, int n) {
    return !w || (w->shape.size() == 1 && w->shape[0] == n && is_float_dtype(w->dtype));
}

bool valid_lrank(const TensorView* w, const TensorView* scales, int rows, int cols, int group) {
    if (is_float_dtype(w->dtype)) return !scales && dense_matrix(w, rows, cols);
    return (w->dtype == KIRI_DTYPE_U8 || w->dtype == KIRI_DTYPE_I8) && group >= 0 &&
           packed_matrix(w, rows, cols, w->dtype) && scale_matrix(scales, rows, group_count(cols, group));
}

bool fwht_layout(const TensorView* signs, int k, int block) {
    return signs && signs->dtype == KIRI_DTYPE_I8 && signs->numel() == k &&
           block >= 16 && block <= 1024 && !(block & (block - 1)) && k % block == 0;
}

KIRI_LOAD_ONLY
bool validate_op_layout(const CompiledOp& op) {
    // Element-wise floating kernels must never silently consume an integer
    // tensor as zero. Layout-only and index operators have their own contracts.
    const bool fp = is_float_dtype(op.in_dtypes[0]) && is_float_dtype(op.out_dtype);
    switch (op.kind) {
        case OpKind::Cast: return true;
        case OpKind::Div:
            return is_float_dtype(op.out_dtype) ||
                   ((op.flag0 || op.flag1) && !is_float_dtype(op.in_dtypes[0]) &&
                    (op.num_inputs == 1 || !is_float_dtype(op.in_dtypes[1])));
        case OpKind::Scale:
            return fp || (op.in_dtypes[0] == op.out_dtype && op.f0 == 1.0f && op.scale_bias == 0.0f);
        case OpKind::ReduceSum:
            return fp || (!is_float_dtype(op.in_dtypes[0]) &&
                           (op.out_dtype == KIRI_DTYPE_I64 || op.out_dtype == KIRI_DTYPE_I32));
        case OpKind::Where:
            return op.in_dtypes[1] == op.out_dtype && op.in_dtypes[2] == op.out_dtype;
        case OpKind::Concat:
        case OpKind::KvCacheUpdate:
            for (int i = 0; i < op.num_inputs; ++i) if (op.in_dtypes[i] != op.out_dtype) return false;
            return true;
        case OpKind::Add:
        case OpKind::Sub:
        case OpKind::Mul:
        case OpKind::ResidualAdd:
        case OpKind::Matmul:
        case OpKind::Pow:
            return fp && (op.num_inputs == 1 || is_float_dtype(op.in_dtypes[1]));
        case OpKind::LayerNorm:
        case OpKind::RmsNorm:
            return fp && optional_vector(op.w0, op.K) && optional_vector(op.w1, op.K);
        case OpKind::BatchNorm:
        case OpKind::GroupNorm:
            return fp && optional_vector(op.w0, op.C_in) && optional_vector(op.w1, op.C_in) &&
                   optional_vector(op.w2, op.C_in) && optional_vector(op.w3, op.C_in);
        case OpKind::Conv1d:
        case OpKind::Conv2d:
        case OpKind::ConvTranspose1d:
            return fp && is_float_dtype(op.w0->dtype) && optional_vector(op.w1, op.C_out) &&
                   (op.kind == OpKind::ConvTranspose1d || op.w0->shape[1] == op.C_in / op.groups);
        case OpKind::SharedBasisLinear:
            return fp && dense_matrix(op.w0, op.R, op.K) && dense_matrix(op.w1, op.N, op.R) &&
                   optional_vector(op.w2, op.N);
        case OpKind::AffineBypassFfn:
            return fp && (!op.w0 || dense_matrix(op.w0, op.R, op.K)) &&
                   (!op.w1 || dense_matrix(op.w1, op.N, op.w0 ? op.R : op.K)) &&
                   optional_vector(op.w2, op.N) && (!op.flag0 || op.K == op.N) &&
                   (!op.w3 || (dense_matrix(op.w3, op.R2, op.K) && dense_matrix(op.w4, op.N, op.R2))) &&
                   optional_vector(op.w5, op.R2) && optional_vector(op.w6, op.N) &&
                   (!op.w7 || dense_matrix(op.w7, op.R2, op.K));
        case OpKind::Stft:
        case OpKind::Istft:
            return fp && (op.num_inputs == 1 || is_float_dtype(op.in_dtypes[1])) &&
                   optional_vector(op.w0, op.stft_win);
        case OpKind::Embedding:
            return (op.in_dtypes[0] == KIRI_DTYPE_I64 || op.in_dtypes[0] == KIRI_DTYPE_I32) &&
                   is_float_dtype(op.out_dtype) && valid_lrank(op.w0, op.w1, op.N, op.K, op.group_size);
        case OpKind::E8Embedding:
            return (op.in_dtypes[0] == KIRI_DTYPE_I64 || op.in_dtypes[0] == KIRI_DTYPE_I32) &&
                   is_float_dtype(op.out_dtype) && op.w0 && op.w0->dtype == KIRI_DTYPE_U8 && op.w1;
        case OpKind::Snake1d:
            return is_float_dtype(op.in_dtypes[0]) && is_float_dtype(op.out_dtype) && op.w0 && op.w0->numel() > 0;
        case OpKind::Constant:
            return op.w0 != nullptr;
        case OpKind::Gather:
            return op.in_dtypes[0] == op.out_dtype &&
                   (op.in_dtypes[1] == KIRI_DTYPE_I32 || op.in_dtypes[1] == KIRI_DTYPE_I64);
        case OpKind::Transpose:
        case OpKind::Reshape:
        case OpKind::Slice:
        case OpKind::Pad:
        case OpKind::LengthRegulate:
            return op.in_dtypes[0] == op.out_dtype;
        case OpKind::Argmax:
            return op.out_dtype == KIRI_DTYPE_I64;
        case OpKind::Linear:
        case OpKind::E8Linear:
        case OpKind::TrellisLinear:
        case OpKind::W4Linear:
        case OpKind::W8Linear:
            return fp && (!op.fused_residual || (op.num_inputs >= 2 && is_float_dtype(op.in_dtypes[1])));
        default: return fp;
    }
}

KIRI_LOAD_ONLY
bool valid_arity(const Str& name, int n) {
    if (name == "constant") return n == 0;
    if (name == "concat") return n > 0;
    if (name == "sdpa") return n == 3 || n == 4;
    if (name == "where") return n == 3;
    if (name == "linear" || name == "e8_linear" || name == "trellis_linear" || name == "w4_linear" || name == "w8_linear") return n == 1 || n == 2;
    if (name == "rope" || name == "istft" || name == "pow" || name == "div") return n == 1 || n == 2;
    if (name == "add" || name == "mul" || name == "residual_add" || name == "matmul" ||
        name == "gather" || name == "sub" || name == "length_regulate" ||
        name == "repeat_interleave") return n == 2;
    return n == 1;
}

KIRI_LOAD_ONLY
bool parse_fused_epilogue(
    const OpDesc& od,
    const TensorDesc* out_td,
    const TensorDesc* in1_td,
    CompiledOp& cop,
    kiri::Str& err
) {
    kiri::Str act_str = od.attrs.get_string("fused_act", "");
    if (act_str.empty() || act_str == "none") {
        cop.fused_act = ActKind::None;
    } else if (act_str == "silu") {
        cop.fused_act = ActKind::Silu;
    } else if (act_str == "gelu") {
        cop.fused_act = ActKind::Gelu;
    } else if (act_str == "gelu_tanh") {
        cop.fused_act = ActKind::GeluTanh;
    } else if (act_str == "relu") {
        cop.fused_act = ActKind::Relu;
    } else {
        err = "Unsupported fused_act '" + act_str + "' on op '" + od.op + "'";
        return false;
    }

    cop.fused_residual = od.attrs.get_bool("fused_residual", false);
    cop.fused_residual_alpha = static_cast<float>(od.attrs.get_double("fused_residual_alpha", 1.0));
    if (cop.fused_residual) {
        if (cop.num_inputs < 2 || in1_td == nullptr || out_td == nullptr) {
            err = "fused_residual on '" + od.op + "' requires residual tensor at inputs[1]";
            return false;
        }
        if (in1_td->numel() != out_td->numel()) {
            err = "fused_residual shape mismatch on '" + od.op + "'";
            return false;
        }
    }
    return true;
}

#include "graph/kiri_runtime_fusion.hpp"

#if !defined(__wasm__) || KIRI_EXEC_WASM_SIMD128
// Validate the sequence axis at compile time. Batching a prompt is
// equivalent to individual steps only if the sole cross-token operation
// is causal attention, and positions advance with the token index.
static bool can_batch_prompt(const KiriSession& sess, size_t token) {
    const auto& ts = sess.graph.tensors;
    const auto& shape = ts[token].max_shape;
    if (shape.empty() || shape.back() <= 1 || ts[token].dtype != KIRI_DTYPE_I64) return false;
    for (size_t i = 0; i + 1 < shape.size(); ++i) if (shape[i] != 1) return false;
    const int sym = sess.tensor_sym_maps[token].sym_idx[shape.size() - 1];
    if (sym < 0) return false;
    for (size_t i = 0; i + 1 < shape.size(); ++i)
        if (sess.tensor_sym_maps[token].sym_idx[i] >= 0) return false;
    size_t pos = SIZE_MAX;
    for (auto id : sess.graph.input_ids) {
        const size_t input = sess.graph.id_to_index.find(id)->second;
        if (input == token) continue;
        pos = input;
        for (auto dim : ts[pos].max_shape) if (dim != 1) return false;
    }
    // -1 is the final token, -2 is unrelated, -3 is a direct cache.
    kiri::Vec<int> axes(ts.size(), -2);
    axes[token] = int(shape.size() - 1);
    auto carries = [&](size_t out, int axis) {
        const auto& map = sess.tensor_sym_maps[out];
        if (axis >= 0 && (axis >= map.ndim || map.sym_idx[axis] != sym ||
                          ts[out].max_shape[axis] != shape.back())) return false;
        for (int j = 0; j < map.ndim; ++j)
            if (j != axis && map.sym_idx[j] >= 0) return false;
        axes[out] = axis;
        return true;
    };
    for (const auto& op : sess.ops) {
        if (op.kind == OpKind::Nop) continue;
        if (!op.num_inputs) return false;
        const size_t src = op.in_tensor_idx[0], dst = op.out_tensor_idx;
        const auto& dims = ts[src].max_shape;
        const int a = axes[src];
        int next = a;
        if (a < -1) return false;
#if KIRI_EXEC_WASM_SIMD128
        // A batched quantized dot may round differently from GEMV. Require
        // an implementation with the single-token reduction order.
        if (op.kind == OpKind::E8Linear && (a >= 0 || op.M > 1)) {
            if (op.w3 || op.in_dtypes[0] != op.out_dtype || (op.N & 3) ||
                !kiri_cpu::wasm_prefill_e8_group(op.K, op.group_blocks)) return false;
        }
        if ((op.kind == OpKind::W4Linear || op.kind == OpKind::W8Linear) && (a >= 0 || op.M > 1)) {
            const bool w4 = op.kind == OpKind::W4Linear;
            if (!op.flag0 || (op.N & 3) ||
                !kiri_cpu::wasm_prefill_group(w4, op.K, op.group_size)) return false;
            for (int j = 0; j < op.horiz_count; ++j) if (op.horiz_N[j] & 3) return false;
        }
#endif
        switch (op.kind) {
            case OpKind::Embedding: case OpKind::E8Embedding:
                if (src != token) return false;
                break;
            case OpKind::Rope:
                if (a != (op.flag0 ? 1 : 2) || !op.flag2 || op.num_inputs != 2 ||
                    op.in_tensor_idx[1] != pos) return false;
                break;
            case OpKind::KvCacheUpdate:
                if (a < 0 || a != op.axis) return false;
                axes[dst] = -3;
                continue;
            case OpKind::Sdpa:
                if (a != 2 || op.num_inputs != 3 || !op.flag0 || op.sdpa_upper_left ||
                    op.sdpa_has_mask || axes[op.in_tensor_idx[1]] != -3 ||
                    axes[op.in_tensor_idx[2]] != -3) return false;
                break;
            case OpKind::Transpose:
                if (a < 0) return false;
                next = 0;
                while (next < int(dims.size()) && op.perm[next] != a) ++next;
                break;
            case OpKind::Reshape: {
                if (a < 0) return false;
                const auto& out = ts[dst].max_shape;
                const auto& map = sess.tensor_sym_maps[dst];
                next = 0;
                while (next < map.ndim && map.sym_idx[next] != sym) ++next;
                // Reshapes may split heads but may not mix tokens.
                int64_t left = 1, right = 1;
                for (int j = 0; j < a; ++j) left *= dims[j];
                for (int j = 0; j < next; ++j) right *= out[j];
                if (left != right) return false;
                break;
            }
            case OpKind::Slice:
                if (a < 0 || op.axis != a || op.orig_slice_start != -1 || !op.slice_end_omitted)
                    return false;
                next = -1;
                break;
            case OpKind::E8Linear: case OpKind::TrellisLinear: case OpKind::SharedFwht:
            case OpKind::W4Linear: case OpKind::W8Linear: case OpKind::Linear:
            case OpKind::RmsNorm: case OpKind::LayerNorm: case OpKind::FusedResidualRmsNorm:
            case OpKind::FusedSwiglu: case OpKind::Silu: case OpKind::Gelu: case OpKind::Relu:
            case OpKind::Add: case OpKind::Sub: case OpKind::Mul: case OpKind::Div:
            case OpKind::Scale: case OpKind::Cast: case OpKind::ResidualAdd:
                if (a == int(dims.size()) - 1) return false;
                for (int j = 1; j < op.num_inputs; ++j) {
                    const size_t other = op.in_tensor_idx[j];
                    if (axes[other] != a || ts[other].max_shape.size() != dims.size()) return false;
                }
                if (op.kind == OpKind::FusedResidualRmsNorm && !carries(op.aux_out_tensor_idx, a)) return false;
                for (int j = 0; j < op.horiz_count; ++j)
                    if (!carries(op.horiz_out_tidx[j], a)) return false;
                break;
            default: return false;
        }
        if (!carries(dst, next)) return false;
    }
    return axes[sess.graph.id_to_index.find(sess.graph.output_ids[0])->second] == -1;
}

#endif

static bool is_temporal_chunk_op(const CompiledOp& op, int& halo_l, int& halo_r) {
    halo_l = 0;
    halo_r = 0;
    if (op.kind == OpKind::Nop) return true;
    if (op.licm_idx >= 0 || op.horiz_count != 0 || op.fused_residual) return false;
    if (op.out_dtype != KIRI_DTYPE_F32) return false;
    for (int k = 0; k < op.num_inputs; ++k) {
        if (op.in_dtypes[k] != KIRI_DTYPE_F32) return false;
    }
    switch (op.kind) {
        case OpKind::Conv1d:
            if (op.stride_w != 1 || op.pad_mode != PadMode::Zero || op.L_out != op.L_in) return false;
            if (!op.w0 || op.w0->dtype != KIRI_DTYPE_F32) return false;
            if (op.w1 && op.w1->dtype != KIRI_DTYPE_F32) return false;
            halo_l = max_val(0, op.pad_w);
            halo_r = max_val(0, (op.K_w - 1) * op.dil_w - op.pad_w);
            return true;
        case OpKind::Snake1d:
            return op.num_inputs == 1;
        case OpKind::Tanh:
        case OpKind::Silu:
        case OpKind::Gelu:
        case OpKind::Relu:
        case OpKind::Sigmoid:
        case OpKind::Neg:
        case OpKind::Scale:
            return op.num_inputs == 1;
        case OpKind::Add:
        case OpKind::Sub:
        case OpKind::Mul:
            return op.num_inputs == 2;
        default:
            return false;
    }
}

static bool replan_cpu_arena(KiriSession& sess, const Vec<size_t>& size_override, Str& err) {
    const size_t nt = sess.graph.tensors.size();
    Vec<size_t> alias_parent(nt);
    for (size_t t = 0; t < nt; ++t) alias_parent[t] = t;
    for (const auto& op : sess.ops) {
        if (op.kind == OpKind::Reshape && op.is_zero_copy_reshape && op.num_inputs >= 1) {
            const size_t r_in = detail::uf_find(alias_parent, op.in_tensor_idx[0]);
            const size_t r_out = detail::uf_find(alias_parent, op.out_tensor_idx);
            if (r_in != r_out) alias_parent[r_out] = r_in;
        }
    }
    Vec<detail::PinnedRange> pinned;
    pinned.reserve(sess.temporal_chunks.size() * 2);
    for (const auto& tc : sess.temporal_chunks) {
        const int64_t b = static_cast<int64_t>(tc.start_op);
        const int64_t d = static_cast<int64_t>(tc.end_op);
        pinned.push_back({tc.in_tensor_idx, b, d});
        pinned.push_back({tc.out_tensor_idx, b, d});
    }
    return detail::replan_arena_for_compiled_ops(sess, alias_parent, err, &pinned, &size_override);
}

// INT8 uses one FP32 scale per head row. Each 16-component INT4 group
// stores a BF16 scale and its signed largest component in one header word.
// Code -8 selects that component. The remaining values use -7 through 7,
// so one outlier cannot set the quantization step for the entire head.
static constexpr uint64_t kv_scale_words(uint64_t width, int bits) {
    return bits == 4 ? (width + 15) / 16 : 1;
}

static constexpr uint64_t kv_quantized_bytes(uint64_t width, int bits) {
    return 4 * (kv_scale_words(width, bits) + (width * bits + 31) / 32);
}

static bool quantize_kv_row(const uint8_t* src, KiriDType dtype, int width, uint8_t* row, int bits) {
    const int groups = static_cast<int>(kv_scale_words(width, bits));
    uint8_t* dst = row + groups * sizeof(float);
    const int limit = bits == 4 ? 7 : 127;
    for (int g = 0; g < groups; ++g) {
        const int start = g * 16;
        const int end = bits == 4 ? start + min_val(16, width - start) : width;
        int special = -1;
        float peak = 0.f, outlier = 0.f;
        for (int j = start; j < end; ++j) {
            const float x = read_act_f32(src, dtype, j);
            const float mag = x < 0 ? -x : x;
            if (!(mag < inf_f32())) return false;
            const float largest = outlier < 0 ? -outlier : outlier;
            if (bits == 4 && mag > largest) {
                peak = largest;
                outlier = x;
                special = j;
            } else {
                peak = max_val(peak, mag);
            }
        }
        const float scale = peak / static_cast<float>(limit);
        if (bits == 4) {
            uint16_t saved = f32_to_bf16(outlier);
            if ((saved & 0x7fff) == 0x7f80) --saved; // Round finite extremes inward.
            const uint32_t pair = f32_to_bf16(scale) | (uint32_t(saved) << 16);
            mem_copy(row + g * sizeof(pair), &pair, sizeof(pair));
        } else {
            mem_copy(row, &scale, sizeof(scale));
        }
        auto code = [&](int j) -> int {
            if (j == special) return -8;
            if (!scale) return 0;
            const float x = read_act_f32(src, dtype, j);
            if (dtype == KIRI_DTYPE_F16) {
                // Exact half products resolve ties independently of reciprocal rounding.
                const float mag = x < 0 ? -x : x;
                const int lo = static_cast<int>(mag / scale);
                const int q = lo + (mag * limit >= (lo + 0.5f) * peak);
                return x < 0 ? -q : q;
            }
            return max_val(-limit, min_val(limit, static_cast<int>(math::round(x / scale))));
        };
        if (bits == 8) {
            for (int j = 0; j < end; ++j) dst[j] = static_cast<uint8_t>(code(j));
        } else {
            for (int j = start; j < end; j += 2) {
                const int hi = j + 1 < end ? code(j + 1) : 0;
                dst[j / 2] = static_cast<uint8_t>((code(j) & 15) | ((hi & 15) << 4));
            }
        }
    }
    return true;
}

static int grow_kv_pages(KiriSession& sess, KvCacheSlot& slot, int64_t length) {
    auto& p = slot.pages;
    const uint32_t need = static_cast<uint32_t>((length + KvPages::tokens - 1) / KvPages::tokens);
    if (need > p.count) return KIRI_ERR_SHAPE;
    const uint32_t saved = p.live;
    // Reserve the complete append before overwriting any live ring row.
    while (p.live < need) {
        auto* page = static_cast<uint8_t*>(alloc_aligned64(p.page_bytes));
        if (!page) {
            p.trim(saved);
            return KIRI_ERR_OOM;
        }
        p.table[p.live++] = page;
        ++sess.run_alloc_count;
    }
    p.trim(need);
    return KIRI_OK;
}

static bool append_kv_pages(KvCacheSlot& slot, size_t pos, size_t count,
                            const uint8_t* input, size_t input_stride) {
    auto& p = slot.pages;
    const size_t width = slot.layout.inner;
    const size_t step = width * dtype_nbytes(slot.dtype);
    p.row_bytes = p.bits ? static_cast<size_t>(kv_quantized_bytes(width, p.bits)) : step;
    for (size_t o = 0; o < slot.layout.outer; ++o) {
        const uint8_t* src = input + o * input_stride;
        size_t t = pos, left = count;
        while (left) {
            const size_t n = min_val(left, min_val(static_cast<size_t>(slot.max_len) - t,
                                                    KvPages::tokens - t % KvPages::tokens));
            uint8_t* dst = p.row(o, t);
            if (!p.bits) {
                mem_copy(dst, src, n * step);
            } else {
                for (size_t i = 0; i < n; ++i) {
                    if (!quantize_kv_row(src + i * step, slot.dtype, static_cast<int>(width),
                                         dst + i * p.row_bytes, p.bits)) return false;
                }
            }
            t += n;
            if (t == static_cast<size_t>(slot.max_len)) t = 0;
            left -= n;
            src += n * step;
        }
    }
    return true;
}

// Decode a single page into the shared panel. Native F32 pages are read by
// GEMM directly. The same panel is reused for K and V and all query rows.
static const float* kv_panel(const KvCacheSlot& slot, size_t head, size_t pos,
                             int n, int width, float* panel) {
    const auto& p = slot.pages;
    const uint8_t* src = p.row(head, pos);
    if (!p.bits) {
        if (slot.dtype == KIRI_DTYPE_F32) return reinterpret_cast<const float*>(src);
        unpack_float16(slot.dtype, reinterpret_cast<const uint16_t*>(src), panel, size_t(n) * width);
        return panel;
    }
    const int groups = static_cast<int>(kv_scale_words(width, p.bits));
    for (int i = 0; i < n; ++i, src += p.row_bytes) {
        const uint8_t* codes = src + groups * sizeof(float);
        float* y = panel + size_t(i) * width;
        for (int g = 0; g < groups; ++g) {
            int j = g * 16;
            int end = width;
            float scale, outlier = 0.f;
            if (p.bits == 4) {
                uint32_t pair;
                mem_copy(&pair, src + g * sizeof(pair), sizeof(pair));
                scale = bf16_to_f32(static_cast<uint16_t>(pair));
                outlier = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
                end = j + min_val(16, width - j);
            } else {
                mem_copy(&scale, src, sizeof(scale));
            }
#if KIRI_EXEC_WASM_SIMD128
            const v128_t factor = wasm_f32x4_splat(scale);
            for (; j + 16 <= end; j += 16) {
                v128_t bytes;
                if (p.bits == 4) {
                    const v128_t xy = wasm_v128_load64_zero(codes + j / 2);
                    const v128_t lo = wasm_i8x16_shr(wasm_i8x16_shl(xy, 4), 4);
                    const v128_t hi = wasm_i8x16_shr(xy, 4);
                    bytes = wasm_i8x16_shuffle(lo, hi, 0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23);
                } else bytes = wasm_v128_load(codes + j);
                auto store8 = [&](float* dst, v128_t v) {
                    wasm_v128_store(dst, wasm_f32x4_mul(factor, wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(v))));
                    wasm_v128_store(dst + 4, wasm_f32x4_mul(factor, wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(v))));
                };
                store8(y + j, wasm_i16x8_extend_low_i8x16(bytes));
                store8(y + j + 8, wasm_i16x8_extend_high_i8x16(bytes));
                if (p.bits == 4) {
                    const int mask = wasm_i8x16_bitmask(wasm_i8x16_eq(bytes, wasm_i8x16_splat(-8)));
                    if (mask) y[j + __builtin_ctz(mask)] = outlier;
                }
            }
#endif
            if (p.bits == 8) {
                for (; j < end; ++j) y[j] = static_cast<int8_t>(codes[j]) * scale;
            } else {
                for (; j < end; ++j) {
                    const int nibble = (codes[j / 2] >> (4 * (j & 1))) & 15;
                    y[j] = nibble == 8 ? outlier : ((nibble ^ 8) - 8) * scale;
                }
            }
        }
    }
    return panel;
}

// Online softmax stores (maximum, exp sum, unnormalized output) only.
// Changing the maximum rescales all preceding pages before the next GEMM.
static void paged_softmax(float* scores, int n, int valid, const uint8_t* mask,
                          KiriDType mask_dt, size_t offset, size_t stride,
                          float* output, int dv, float& maximum, float& sum) {
    float mx = -inf_f32();
#if KIRI_EXEC_WASM_SIMD128
    if (mask && valid) valid = mask_row_wasm(scores, valid, mask, mask_dt, offset, !stride);
    mx = max_row_wasm(scores, valid);
#else
    for (int j = 0; j < valid; ++j) {
        if (mask) {
            if (is_float_dtype(mask_dt)) scores[j] += read_act_f32(mask, mask_dt, offset + j * stride);
            else if (!read_index_i64(mask, mask_dt, offset + j * stride)) scores[j] = -inf_f32();
        }
        mx = max_val(mx, scores[j]);
    }
#endif
    if (mx == -inf_f32()) valid = 0;
    if (valid < n) mem_set(scores + valid, 0, size_t(n - valid) * sizeof(float));
    if (!valid) return;
    if (mx > maximum) {
        if (sum != 0.f) {
            const float correction = math::exp(maximum - mx);
            for (int j = 0; j < dv; ++j) output[j] *= correction;
            sum *= correction;
        }
        maximum = mx;
    }
#if KIRI_EXEC_WASM_SIMD128
    sum += static_cast<float>(exp_sum_wasm(scores, scores, valid, maximum));
#else
    double partial = 0.0;
    for (int j = 0; j < valid; ++j) {
        scores[j] = math::exp(scores[j] - maximum);
        partial += scores[j];
    }
    sum += static_cast<float>(partial);
#endif
}

static void paged_sdpa(KiriSession& sess, const CompiledOp& op) {
    const auto& keys = sess.kv_cache_slots[sess.kv_by_tensor[op.in_tensor_idx[1]]];
    const auto& values = sess.kv_cache_slots[sess.kv_by_tensor[op.in_tensor_idx[2]]];
    const auto* mask = op.w0 ? op.w0->ptr : (op.sdpa_has_mask ? op.in_ptrs[3] : nullptr);
    const KiriDType mask_dt = op.w0 ? op.w0->dtype : (mask ? op.in_dtypes[3] : KIRI_DTYPE_F32);
    const int d = op.D, dv = op.D_v, nq = op.T_q, nk = op.T_kv;
    const int gqa = op.H / op.H_kv;
    const int rows = nq * gqa, block = op.sdpa_block_q;
    const int tiles = 1 + (rows - 1) / block;
    const int tasks = op.B * op.H_kv * tiles;
    const size_t stride = op.sdpa_head_stride;
    // Split long contexts when there are fewer independent head/query
    // tiles than workers. Each partial stays in a distinct scratch slice.
#if defined(__wasm__)
    constexpr int splits = 1;
#else
    const int splits = max_val(1, min_val(min_val(8, nk / 512), op.sdpa_workers / tasks));
#endif
    const int workers = min_val(op.sdpa_workers, tasks * splits);
    const int pages = 1 + (nk - 1) / KvPages::tokens;

    auto finish = [&](int job, float* state) {
        const int q0 = (job % tiles) * block;
        const int m = min_val(block, rows - q0);
        const size_t row0 = size_t(job / tiles) * rows + q0;
        float* sums = state + block;
        float* output = sums + block;
        for (int r = 0; r < m; ++r) {
            float* out = output + size_t(r) * dv;
            float denom = sums[r];
            float mx = state[r];
            for (int part = 1; part < splits; ++part) {
                const float* p = state + stride * part;
                const float z = p[block + r];
                if (!z) continue;
                const float m2 = max_val(mx, p[r]);
                const float a = denom ? math::exp(mx - m2) : 0.f;
                const float b = math::exp(p[r] - m2);
                const float* other = out + stride * part;
                for (int j = 0; j < dv; ++j) out[j] = a * out[j] + b * other[j];
                denom = a * denom + b * z;
                mx = m2;
            }
            const float inv = denom > 0 ? 1.f / denom : 0.f;
            if (op.out_dtype == KIRI_DTYPE_F32) {
                float* dst = reinterpret_cast<float*>(op.out_ptr) + (row0 + r) * dv;
                for (int j = 0; j < dv; ++j) dst[j] = out[j] * inv;
            } else {
                for (int j = 0; j < dv; ++j) out[j] *= inv;
                pack_float16(op.out_dtype, out, reinterpret_cast<uint16_t*>(op.out_ptr) + (row0 + r) * dv, dv);
            }
        }
    };

    auto work = [&](int first, int last) {
        for (int w = first; w < last; ++w) {
            float* maxima = sess.scratch + w * stride;
            float* sums = maxima + block;
            float* output = sums + block;
            float* scores = output + size_t(block) * dv;
            float* q = scores + block * KvPages::tokens;
            float* panel = op.in_dtypes[0] == KIRI_DTYPE_F32 ? q : q + size_t(block) * d;
            for (int i = w; i < tasks * splits; i += workers) {
                const int job = i / splits, part = i % splits;
                const int head = job / tiles, q0 = (job % tiles) * block;
                const int m = min_val(block, rows - q0);
                const size_t row0 = size_t(head) * rows + q0;
                const float* queries;
                if (op.in_dtypes[0] == KIRI_DTYPE_F32) {
                    queries = reinterpret_cast<const float*>(op.in_ptrs[0]) + row0 * d;
                } else {
                    unpack_float16(op.in_dtypes[0], reinterpret_cast<const uint16_t*>(op.in_ptrs[0]) + row0 * d,
                                   q, size_t(m) * d);
                    queries = q;
                }
                for (int r = 0; r < m; ++r) { maxima[r] = -inf_f32(); sums[r] = 0.f; }
                mem_set(output, 0, size_t(m) * dv * sizeof(float));
                const int causal_base = op.sdpa_upper_left ? 0 : nk - nq;
                const int max_q = min_val(nq, q0 % nq + m);
                const int limit = op.flag0 ? min_val(nk, causal_base + max_q) : nk;
                const int end = static_cast<int>(min_val<int64_t>(limit,
                    int64_t(pages) * (part + 1) / splits * KvPages::tokens));
                int t = static_cast<int>(int64_t(pages) * part / splits * KvPages::tokens);
                while (t < end) {
                    int n = min_val(KvPages::tokens, end - t);
                    auto position = [&](const KvCacheSlot& slot) -> size_t {
                        int64_t pos = slot.layout.start + t;
                        if (pos >= slot.max_len) pos -= slot.max_len;
                        n = min_val(n, min_val(KvPages::tokens - int(pos % KvPages::tokens),
                                               static_cast<int>(slot.max_len - pos)));
                        return static_cast<size_t>(pos);
                    };
                    const auto pk = position(keys);
                    const auto pv = position(values);
                    const float* k = kv_panel(keys, head, pk, n, d, panel);
                    sgemm_rowmajor(false, true, m, n, d, op.f0, queries, d, k, d, 0.f, scores, n);
                    for (int r = 0; r < m; ++r) {
                        const int qi = (q0 + r) % nq;
                        const int valid = op.flag0 ? max_val(0, min_val(n, causal_base + qi + 1 - t)) : n;
                        const int h = (head % op.H_kv) * gqa + (q0 + r) / nq;
                        const auto& s = op.mask_strides;
                        const size_t offset = (head / op.H_kv) * s[0] + h * s[1] + qi * s[2] + t * s[3];
                        paged_softmax(scores + r * n, n, valid, mask, mask_dt, offset, s[3],
                                      output + size_t(r) * dv, dv, maxima[r], sums[r]);
                    }
                    const float* v = kv_panel(values, head, pv, n, dv, panel);
                    sgemm_rowmajor(false, false, m, dv, n, 1.f, scores, n, v, dv, 1.f, output, dv);
                    t += n;
                }
                if (splits == 1) finish(job, maxima);
            }
        }
    };
    if (workers > 1) kiri_parallel_for(workers, 1, work);
    else work(0, 1);
    if (splits > 1) {
        for (int job = 0; job < tasks; ++job) finish(job, sess.scratch + stride * job * splits);
    }
}

// KV outputs with no observable contiguous consumers live in the page
// tables alone. Keep their logical tensor sizes intact for shape checks.
static bool plan_paged_kv(KiriSession& sess, Str& err) {
    const GraphIR& g = sess.graph;
    if (sess.kv_cache_slots.empty()) {
        err = "Paged KV requires kv_cache_update feeding SDPA";
        return false;
    }
    Vec<size_t> sizes(g.tensors.size());
    for (size_t t = 0; t < sizes.size(); ++t) sizes[t] = g.tensors[t].bytes;
    for (const auto& op : sess.ops) {
        if (op.kind == OpKind::Nop) continue;
        if (op.kind == OpKind::Sdpa && op.sdpa_workers) {
            sizes[op.in_tensor_idx[1]] = sizes[op.in_tensor_idx[2]] = 0;
        }
        if (op.kind != OpKind::KvCacheUpdate && sess.kv_by_tensor[op.out_tensor_idx] >= 0) {
            err = "Paged KV requires a unique cache producer";
            return false;
        }
    }
    uint64_t page_count = 0;
    for (const auto& op : sess.ops) {
        if (op.kind != OpKind::KvCacheUpdate) continue;
        auto& slot = sess.kv_cache_slots[static_cast<size_t>(op.kv_slot_idx)];
        const size_t t = op.out_tensor_idx;
        if (slot.layout.materialize || sizes[t] || detail::is_graph_input(g, t) ||
            detail::is_graph_output(g, t) || sess.kv_by_tensor[t] != op.kv_slot_idx) {
            err = "Paged KV requires private K/V tensors used only as direct SDPA inputs";
            return false;
        }
        const auto& shape = g.tensors[t].max_shape;
        const uint64_t heads = shape[shape.size() - 3] * (shape.size() == 4 ? shape[0] : 1);
        const uint64_t width = shape.back();
        auto& p = slot.pages;
        const int mode = sess.options.kv_cache_dtype;
        p.bits = mode == KIRI_DTYPE_I8 ? 8 : (mode == KIRI_KV_CACHE_I4 ? 4 : 0);
        const uint64_t row = p.bits ? kv_quantized_bytes(width, p.bits) : width * dtype_nbytes(slot.dtype);
        const uint64_t count = (slot.max_len + KvPages::tokens - 1) / KvPages::tokens;
        if (row > max_buffer_bytes() / KvPages::tokens / heads / count ||
            count > 0xffffffffu - page_count) {
            err = "Paged KV capacity exceeds address space";
            return false;
        }
        p.count = static_cast<uint32_t>(count);
        p.row_bytes = static_cast<size_t>(row);
        p.page_bytes = p.row_bytes * KvPages::tokens * heads;
        slot.capacity_bytes = p.page_bytes * p.count;
        page_count += count;
        p.table = static_cast<uint8_t**>(alloc_aligned64(p.count * sizeof(uint8_t*)));
        if (!p.table) { err = "Out of memory allocating KV page table"; return false; }
    }
    return replan_cpu_arena(sess, sizes, err);
}

static bool plan_cpu_temporal_chunks(KiriSession& sess, Str& err) {
    GraphIR& g = sess.graph;
    const size_t n_ops = sess.ops.size();
    const size_t nt = g.tensors.size();
    if (n_ops < 3 || nt == 0) return true;

    // Mark tensors participating in zero-copy reshape aliasing so we never shrink them.
    Vec<uint8_t> is_aliased(nt, 0);
    Vec<uint32_t> write_count(nt, 0);
    Vec<uint32_t> read_count(nt, 0);
    for (size_t i = 0; i < n_ops; ++i) {
        const CompiledOp& op = sess.ops[i];
        if (op.kind == OpKind::Reshape && op.is_zero_copy_reshape) {
            if (op.num_inputs >= 1) is_aliased[op.in_tensor_idx[0]] = 1;
            is_aliased[op.out_tensor_idx] = 1;
            continue;
        }
        if (op.kind == OpKind::Nop) continue;
        if (op.horiz_count > 0) {
            for (int k = 0; k < op.horiz_count; ++k) write_count[op.horiz_out_tidx[k]]++;
        } else {
            write_count[op.out_tensor_idx]++;
        }
        if (op.kind == OpKind::FusedResidualRmsNorm) write_count[op.aux_out_tensor_idx]++;
        for (int k = 0; k < op.num_inputs; ++k) read_count[op.in_tensor_idx[k]]++;
    }

    auto tensor_is_chunkable = [&](size_t t, int64_t& B_out, int64_t& C_out, int64_t& L_out, int& sym_L) -> bool {
        if (t >= nt) return false;
        if (is_aliased[t] || sess.kv_by_tensor[t] >= 0) return false;
        const auto& td = g.tensors[t];
        if (td.dtype != KIRI_DTYPE_F32 || td.max_shape.size() != 3) return false;
        if (td.max_shape[0] <= 0 || td.max_shape[1] <= 0 || td.max_shape[2] <= 0) return false;
        B_out = td.max_shape[0];
        C_out = td.max_shape[1];
        L_out = td.max_shape[2];
        sym_L = sess.tensor_sym_maps[t].sym_idx[2];
        return true;
    };

    bool any_plan = false;
    Vec<size_t> size_override;
    Vec<uint32_t> local_reads(nt, 0);
    Vec<uint32_t> local_writes(nt, 0);
    Vec<size_t> touched;

    size_t s = 0;
    while (s < n_ops) {
        int hl0 = 0, hr0 = 0;
        if (sess.ops[s].kind == OpKind::Nop || !is_temporal_chunk_op(sess.ops[s], hl0, hr0)) {
            ++s;
            continue;
        }
        int64_t chain_B = 0, chain_L = 0, c_dummy = 0;
        int chain_sym_L = -1;
        if (!tensor_is_chunkable(sess.ops[s].in_tensor_idx[0], chain_B, c_dummy, chain_L, chain_sym_L)) {
            ++s;
            continue;
        }

        // Grow maximal contiguous range [s, max_e] of compatible 3D [B, *, L] ops.
        size_t max_e = s;
        for (size_t e = s; e < n_ops; ++e) {
            int hl = 0, hr = 0;
            const CompiledOp& op = sess.ops[e];
            if (op.kind == OpKind::Nop) { max_e = e; continue; }
            if (!is_temporal_chunk_op(op, hl, hr)) break;
            bool ok = true;
            for (int k = 0; k < op.num_inputs; ++k) {
                int64_t bi = 0, ci = 0, li = 0;
                int si = -1;
                if (!tensor_is_chunkable(op.in_tensor_idx[k], bi, ci, li, si) ||
                    bi != chain_B || li != chain_L || si != chain_sym_L) {
                    ok = false; break;
                }
            }
            if (ok) {
                int64_t bo = 0, co = 0, lo = 0;
                int so = -1;
                if (!tensor_is_chunkable(op.out_tensor_idx, bo, co, lo, so) ||
                    bo != chain_B || lo != chain_L || so != chain_sym_L) {
                    ok = false;
                } else if (op.kind == OpKind::Add || op.kind == OpKind::Sub || op.kind == OpKind::Mul) {
                    const auto& ms0 = g.tensors[op.in_tensor_idx[0]].max_shape;
                    const auto& ms1 = g.tensors[op.in_tensor_idx[1]].max_shape;
                    const auto& mso = g.tensors[op.out_tensor_idx].max_shape;
                    const auto& sm0 = sess.tensor_sym_maps[op.in_tensor_idx[0]];
                    const auto& sm1 = sess.tensor_sym_maps[op.in_tensor_idx[1]];
                    const auto& smo = sess.tensor_sym_maps[op.out_tensor_idx];
                    if (ms0[1] != mso[1] || ms1[1] != mso[1] ||
                        sm0.sym_idx[0] != smo.sym_idx[0] || sm1.sym_idx[0] != smo.sym_idx[0] ||
                        sm0.sym_idx[1] != smo.sym_idx[1] || sm1.sym_idx[1] != smo.sym_idx[1]) {
                        ok = false;
                    }
                }
            }
            if (!ok) break;
            max_e = e;
        }

        // Pick the longest sub-prefix [s, best_e] inside [s, max_e] with exactly 1 ext_in and 1 ext_out.
        touched.clear();
        int total_hl = 0, total_hr = 0;
        int best_hl = 0, best_hr = 0;
        int active_ops = 0;
        int conv_kgt1 = 0;
        int64_t max_C = 0, best_max_C = 0;
        bool has_best = false;
        size_t best_e = s, best_in = 0, best_out = 0;

        for (size_t e = s; e <= max_e; ++e) {
            const CompiledOp& op = sess.ops[e];
            if (op.kind == OpKind::Nop) continue;
            int hl = 0, hr = 0;
            is_temporal_chunk_op(op, hl, hr);
            total_hl += hl;
            total_hr += hr;
            ++active_ops;
            if (op.kind == OpKind::Conv1d && op.K_w > 1) ++conv_kgt1;

            for (int k = 0; k < op.num_inputs; ++k) {
                const size_t t = op.in_tensor_idx[k];
                if (local_reads[t] == 0 && local_writes[t] == 0) touched.push_back(t);
                local_reads[t]++;
                max_C = max_val(max_C, g.tensors[t].max_shape[1]);
            }
            const size_t to = op.out_tensor_idx;
            if (local_reads[to] == 0 && local_writes[to] == 0) touched.push_back(to);
            local_writes[to]++;
            max_C = max_val(max_C, g.tensors[to].max_shape[1]);

            if (active_ops >= 3 && conv_kgt1 >= 1) {
                size_t ext_in_cnt = 0, ext_out_cnt = 0;
                size_t cand_in = 0, cand_out = 0;
                bool clean = true;
                for (size_t t : touched) {
                    if (local_writes[t] == 0) {
                        cand_in = t;
                        ++ext_in_cnt;
                    } else {
                        if (write_count[t] != local_writes[t]) { clean = false; break; }
                        const bool read_outside = (read_count[t] > local_reads[t]);
                        const bool is_out = detail::is_graph_output(g, t);
                        if (read_outside || is_out) {
                            cand_out = t;
                            ++ext_out_cnt;
                        }
                    }
                }
                if (clean && ext_in_cnt == 1 && ext_out_cnt == 1) {
                    has_best = true;
                    best_e = e;
                    best_in = cand_in;
                    best_out = cand_out;
                    best_hl = total_hl;
                    best_hr = total_hr;
                    best_max_C = max_C;
                }
            }
        }

        const bool large_enough =
            has_best &&
            (static_cast<uint64_t>(chain_B) * static_cast<uint64_t>(best_max_C) *
             static_cast<uint64_t>(chain_L) * sizeof(float) >= 2ull * 1024ull * 1024ull) &&
            (best_hl + best_hr > 0) &&
            (best_hl + best_hr < chain_L / 4);

        // Clear scratch counters
        for (size_t t : touched) {
            local_reads[t] = 0;
            local_writes[t] = 0;
        }

        if (!large_enough) {
            ++s;
            continue;
        }

        // Recompute exact internal tensor list for [s, best_e]
        TemporalChunkPlan plan{};
        plan.start_op = s;
        plan.end_op = best_e;
        plan.in_tensor_idx = best_in;
        plan.out_tensor_idx = best_out;
        plan.halo_l = best_hl;
        plan.halo_r = best_hr;
        plan.B = static_cast<int>(chain_B);
        plan.C_in = static_cast<int>(g.tensors[best_in].max_shape[1]);
        plan.C_out = static_cast<int>(g.tensors[best_out].max_shape[1]);

        const int halo_sum = best_hl + best_hr;
        // Aim for ~768 KiB per intermediate tensor inside L2 cache.
        const int64_t target_elems = (768ll * 1024ll) / 4ll;
        int64_t target_w = max_val<int64_t>(256, target_elems / max_val<int64_t>(1, chain_B * best_max_C));
        int64_t chunk_l = max_val<int64_t>(256, min_val<int64_t>(2048, target_w - halo_sum));
        chunk_l = (chunk_l / 64) * 64;
        if (chunk_l < 256) chunk_l = 256;
        if (chunk_l + halo_sum >= chain_L) {
            s = best_e + 1;
            continue;
        }
        plan.chunk_L = static_cast<int>(chunk_l);
        plan.max_W = static_cast<int>(min_val<int64_t>(chain_L, chunk_l + halo_sum));

        // Collect strictly internal tensors and shrink their arena footprint.
        Vec<uint8_t> seen(nt, 0);
        for (size_t e = s; e <= best_e; ++e) {
            const CompiledOp& op = sess.ops[e];
            if (op.kind == OpKind::Nop) continue;
            const size_t t = op.out_tensor_idx;
            if (t != best_in && t != best_out && !seen[t]) {
                seen[t] = 1;
                plan.internal_tensors.push_back(t);
            }
        }
        if (plan.internal_tensors.empty()) {
            s = best_e + 1;
            continue;
        }

        const size_t in_bytes = static_cast<size_t>(plan.B) * plan.C_in * plan.max_W * sizeof(float);
        const size_t out_bytes = static_cast<size_t>(plan.B) * plan.C_out * plan.max_W * sizeof(float);
        plan.in_buf = static_cast<uint8_t*>(alloc_aligned64(in_bytes));
        plan.out_buf = static_cast<uint8_t*>(alloc_aligned64(out_bytes));
        if (!plan.in_buf || !plan.out_buf) {
            free_aligned64(plan.in_buf); plan.in_buf = nullptr;
            free_aligned64(plan.out_buf); plan.out_buf = nullptr;
            err = "Out of memory allocating temporal chunk buffers";
            return false;
        }

        if (size_override.empty()) {
            size_override.resize(nt);
            for (size_t t = 0; t < nt; ++t) size_override[t] = g.tensors[t].bytes;
        }
        for (size_t t : plan.internal_tensors) {
            const int64_t c = g.tensors[t].max_shape[1];
            size_override[t] = static_cast<size_t>(plan.B) * static_cast<size_t>(c) *
                               static_cast<size_t>(plan.max_W) * sizeof(float);
        }

        if (sess.op_to_chunk_plan.empty()) {
            sess.op_to_chunk_plan.resize(n_ops);
            for (size_t k = 0; k < n_ops; ++k) sess.op_to_chunk_plan[k] = -1;
        }
        const int pid = static_cast<int>(sess.temporal_chunks.size());
        sess.op_to_chunk_plan[s] = pid;
        sess.temporal_chunks.push_back(kiri::move_val(plan));
        any_plan = true;

        s = best_e + 1;
    }

    return !any_plan || replan_cpu_arena(sess, size_override, err);
}

// Match the linear and YaRN schedules in Transformers. Resolve them once
// before building the shared inverse-frequency table for all backends.
bool parse_rope_scaling(const OpDesc& op, int dim, double theta, RopeScaling& scale) {
    const auto* cfg = op.attrs.find("rope_scaling");
    if (!cfg || cfg->is_null()) return true;
    if (!cfg->is_object()) return false;
    const Str type = cfg->get_string("rope_type", cfg->get_string("type"));
    if ((cfg->find("rope_type") && cfg->get_string("rope_type") != type) ||
        (cfg->find("type") && cfg->get_string("type") != type)) return false;
    if (type == "default") return true;
    if (op.weights.find("cos") != op.weights.end() || op.weights.find("sin") != op.weights.end())
        return false;

    auto number = [&](StrView key, double fallback = 0.0) {
        const auto* v = cfg->find(key);
        return !v || v->is_null() ? fallback : v->as_double(0.0);
    };
    scale.factor = number("factor");
    if (!(scale.factor >= 1.0 && scale.factor <= max_index)) return false;
    if (type == "linear") return true;
    if (type != "yarn" || theta <= 1.0) return false;

    const double length = number("original_max_position_embeddings");
    const double fast = number("beta_fast", 32.0), slow = number("beta_slow", 1.0);
    const auto* truncate = cfg->find("truncate");
    scale.attention = number("attention_factor", 1.0 + 0.1 * math::log(scale.factor));
    if (!(length >= 1.0 && length <= max_index && length == math::floor(length) &&
          fast >= slow && slow > 0.0 && fast <= max_index &&
          scale.attention > 0.0 && scale.attention <= max_index) ||
        (truncate && !truncate->is_bool())) return false;
    auto correction = [&](double rotations) {
        return dim * math::log(length / (rotations * 6.283185307179586)) / (2.0 * math::log(theta));
    };
    double low = correction(fast), high = correction(slow);
    if (cfg->get_bool("truncate", true)) {
        low = math::floor(low);
        high = -math::floor(-high);
    }
    scale.low = max_val(0.0, low);
    scale.high = min_val(dim - 1.0, high);
    if (scale.low == scale.high) scale.high += 0.001;
    return true;
}

void fill_rope_table(RopeTable& tab, int64_t offset, int rows) {
    const int start = tab.valid && tab.cached_offset == offset ? tab.cached_t : 0;
    if (start >= rows) return;
    for (int t = start; t < rows; ++t) {
        const size_t row = static_cast<size_t>(t) * tab.half;
        for (int i = 0; i < tab.half; ++i) {
            const double angle = static_cast<double>(offset + t) * tab.inv_freq[i];
            tab.cos_tab[row + i] = static_cast<float>(math::cos(angle) * tab.scaling.attention);
            tab.sin_tab[row + i] = static_cast<float>(math::sin(angle) * tab.scaling.attention);
        }
    }
    tab.valid = true;
    tab.cached_offset = offset;
    tab.cached_t = rows;
}

KIRI_LOAD_ONLY
bool compile_session(KiriSession& sess, kiri::Str& err) {
    const bool paged = uses_paged_kv(sess.options);
    if (paged) {
        if (sess.options.backend != KIRI_BACKEND_AUTO && sess.options.backend != KIRI_BACKEND_CPU) {
            err = "Paged KV requires the CPU or WASM backend";
            return false;
        }
        sess.active_backend = KIRI_BACKEND_CPU;
    }
#if defined(KIRI_WITH_CUDA_EXECUTOR) || defined(KIRI_WITH_METAL_EXECUTOR)
    // An imported arena may have only scalar alignment. GPU vector loads
    // need aligned base addresses even when the row stride is a multiple
    // of the vector width. Repair the plan before establishing any aliases.
    if (sess.active_backend == KIRI_BACKEND_CUDA || sess.active_backend == KIRI_BACKEND_METAL) {
        for (const auto& tensor : sess.graph.tensors) {
            if (tensor.arena_offset % KIRI_ARENA_ALIGN == 0) continue;
            if (!plan_static_arena(sess.graph, true, &err)) return false;
            break;
        }
    }
#endif
    const GraphIR& g = sess.graph;

    // Defer allocation and all pointer arithmetic until shapes and storage
    // contracts have been checked, even when the IR supplies its own plan.
    sess.arena_bytes = g.arena_bytes;

    // 2. Build symbolic dim table & initial runtime shapes (at max_shape)
    kiri::Map<kiri::Str, int> sym_name_to_idx;
    auto intern_sym = [&](const kiri::Str& s, int64_t max_v) -> int {
        auto it = sym_name_to_idx.find(s);
        if (it != sym_name_to_idx.end()) {
            if (max_v > sess.sym_dims[static_cast<size_t>(it->second)].max_val) {
                sess.sym_dims[static_cast<size_t>(it->second)].max_val = max_v;
                sess.sym_dims[static_cast<size_t>(it->second)].cur_val = max_v;
            }
            return it->second;
        }
        int idx = static_cast<int>(sess.sym_dims.size());
        sym_name_to_idx[s] = idx;
        sess.sym_dims.push_back(SymDim{s, max_v, max_v, false});
        return idx;
    };

    for (const auto& kv : g.max_dims) {
        intern_sym(kv.first, kv.second);
        sess.has_dynamic_dims = true;
    }

    sess.runtime_shapes.resize(g.tensors.size());
    sess.tensor_sym_maps.resize(g.tensors.size());
    for (size_t ti = 0; ti < g.tensors.size(); ++ti) {
        const TensorDesc& td = g.tensors[ti];
        RuntimeShape& rs = sess.runtime_shapes[ti];
        TensorSymMap& sm = sess.tensor_sym_maps[ti];
        const int nd = static_cast<int>(td.max_shape.size());
        if (nd > KIRI_MAX_RANK) {
            err = "Tensor '" + td.name + "' rank exceeds KIRI_MAX_RANK";
            return false;
        }
        rs.ndim = nd;
        sm.ndim = nd;
        for (int d = 0; d < nd; ++d) {
            rs.dims[d] = td.max_shape[static_cast<size_t>(d)];
            if (d < static_cast<int>(td.sym_shape.size()) && !td.sym_shape[static_cast<size_t>(d)].empty()) {
                sm.sym_idx[d] = intern_sym(td.sym_shape[static_cast<size_t>(d)], rs.dims[d]);
                sess.has_dynamic_dims = true;
            } else {
                sm.sym_idx[d] = -1;
            }
        }
    }

    // Map input & output names
    for (int32_t id : g.input_ids) {
        auto it = g.id_to_index.find(id);
        if (it != g.id_to_index.end()) {
            sess.input_name_to_idx[g.tensors[it->second].name] = it->second;
            const auto& map = sess.tensor_sym_maps[it->second];
            for (int d = 0; d < map.ndim; ++d) {
                if (map.sym_idx[d] >= 0) sess.sym_dims[static_cast<size_t>(map.sym_idx[d])].bound = true;
            }
        }
    }
    for (int32_t id : g.output_ids) {
        auto it = g.id_to_index.find(id);
        if (it != g.id_to_index.end()) {
            sess.output_name_to_idx[g.tensors[it->second].name] = it->second;
        }
    }

    // 3. Compile every op and compute max scratch + weight chunk + kernel scratch needs
    uint64_t max_scratch_bytes = 0;
    size_t max_dense_chunk_k = 0;
    size_t max_e8_u8_scale_elems = 0;
    kiri_cpu::ScratchPlan plan;

    sess.ops.clear();
    sess.ops.reserve(g.ops.size());
    sess.kv_by_tensor = Vec<int>(g.tensors.size(), -1);

    auto get_tensor_idx = [&](int32_t id, size_t& out_idx) -> const TensorDesc* {
        auto it = g.id_to_index.find(id);
        if (it == g.id_to_index.end()) return nullptr;
        out_idx = it->second;
        return &g.tensors[out_idx];
    };

    auto reserve_quant = [&](uint64_t m, uint64_t n, uint64_t k, uint64_t groups,
                             uint64_t split_rows, bool asym, bool convert, bool bias) {
        if (convert) {
            plan.input = max_val(plan.input, m * k);
            plan.output = max_val(plan.output, m * n);
        }
        plan.split = max_val(plan.split, split_rows * ((k + 1) / 2));
        if (asym) {
            plan.sums = max_val(plan.sums, m * groups);
            plan.zeros = max_val(plan.zeros, n * groups);
        }
        plan.scales = max_val(plan.scales, n * groups);
        if (bias) plan.bias = max_val(plan.bias, n);
    };

    // Only the M=1 W4 kernel splits the input into even and odd columns.
    // In contrast, LRQ's fused U-add splits all its rows.
    auto gemv_split = [&](int m) { return m == 1 || sess.has_dynamic_dims || sess.has_runtime_shape_ops; };

    auto track_dense_weight = [&](const TensorView* w, int K) {
        if (w && (w->dtype == KIRI_DTYPE_F16 || w->dtype == KIRI_DTYPE_BF16)) {
            max_dense_chunk_k = kiri::max_val(max_dense_chunk_k, static_cast<size_t>(K));
        }
    };

    for (size_t oi = 0; oi < g.ops.size(); ++oi) {
        const OpDesc& od = g.ops[oi];
        CompiledOp cop;

        if (od.inputs.size() > CompiledOp::MAX_IO || !valid_arity(od.op, static_cast<int>(od.inputs.size()))) {
            err = "Op #" + kiri::to_str(oi) + " (" + od.op + ") has an invalid number of inputs";
            return false;
        }
        cop.num_inputs = static_cast<int>(od.inputs.size());
        for (int i = 0; i < cop.num_inputs; ++i) {
            size_t tidx = 0;
            const TensorDesc* td = get_tensor_idx(od.inputs[i], tidx);
            if (!td) {
                err = "Op #" + kiri::to_str(oi) + " unknown input tensor";
                return false;
            }
            cop.in_numels[i] = static_cast<size_t>(td->numel());
            cop.in_dtypes[i] = td->dtype;
            cop.in_tensor_idx[i] = tidx;
        }

        if (od.outputs.empty()) {
            err = "Op #" + kiri::to_str(oi) + " (" + od.op + ") has no outputs";
            return false;
        }
        size_t out_idx = 0;
        const TensorDesc* out_td = get_tensor_idx(od.outputs[0], out_idx);
        if (!out_td) {
            err = "Op #" + kiri::to_str(oi) + " unknown output tensor";
            return false;
        }
        cop.out_numel = static_cast<size_t>(out_td->numel());
        cop.out_dtype = out_td->dtype;
        cop.out_tensor_idx = out_idx;

        const TensorDesc* in0_td = cop.num_inputs > 0 ? &g.tensors[cop.in_tensor_idx[0]] : nullptr;
        const TensorDesc* in1_td = cop.num_inputs > 1 ? &g.tensors[cop.in_tensor_idx[1]] : nullptr;
        const TensorDesc* in2_td = cop.num_inputs > 2 ? &g.tensors[cop.in_tensor_idx[2]] : nullptr;

        auto require_weight = [&](std::initializer_list<const char*> keys, const char* label) -> const TensorView* {
            kiri::Str miss;
            const TensorView* tv = find_weight(od, sess.weights, keys, &miss);
            if (tv && tv->nbytes == 0) { err = "Empty required weight"; return nullptr; }
            if (!tv) {
                err = "Op #" + kiri::to_str(oi) + " (" + od.op + ") missing weight '" + label + "'"
                    + (miss.empty() ? "" : (" (tensor '" + miss + "' not in safetensors)"));
            }
            return tv;
        };

        auto optional_weight = [&](std::initializer_list<const char*> keys, const TensorView*& out_tv) -> bool {
            out_tv = nullptr;
            if (!has_weight_key(od, keys)) return true;
            kiri::Str miss;
            out_tv = find_weight(od, sess.weights, keys, &miss);
            if (out_tv && out_tv->nbytes == 0) { err = "Empty optional weight"; return false; }
            if (!out_tv) {
                err = "Op #" + kiri::to_str(oi) + " (" + od.op + ") referenced weight '" + miss + "' not in safetensors";
                return false;
            }
            return true;
        };

        const kiri::Str& name = od.op;
        if ((name == "conv1d" || name == "conv2d") &&
            !parse_padding(od.attrs.get_string("padding_mode", "zeros"), cop.pad_mode)) {
            err = "Invalid convolution padding_mode"; return false;
        }

        if (name == "linear") {
            cop.kind = OpKind::Linear;
            if (!in0_td || in0_td->shape.empty() || out_td->shape.empty()) {
                err = "linear op requires non-empty input/output shapes"; return false;
            }
            cop.w0 = require_weight({"weight"}, "weight");
            if (!cop.w0) return false;
            if (!is_float_dtype(cop.w0->dtype) || cop.w0->shape.size() != 2) {
                err = "linear weight must be 2D F32/F16/BF16"; return false;
            }
            if (!optional_weight({"bias"}, cop.w1)) return false;
            if (cop.w0->shape.size() != 2 || !is_float_dtype(cop.w0->dtype) ||
                !optional_vector(cop.w1, static_cast<int>(cop.w0->shape[0]))) {
                err = name + " invalid weight or bias"; return false;
            }
            cop.N = static_cast<int>(cop.w0->shape[0]);
            cop.K = static_cast<int>(cop.w0->shape[1]);
            if (in0_td->shape.back() != cop.K || out_td->shape.back() != cop.N) {
                err = "linear shape mismatch"; return false;
            }
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            track_dense_weight(cop.w0, cop.K);
            if (cop.in_dtypes[0] != KIRI_DTYPE_F32 || cop.out_dtype != KIRI_DTYPE_F32) {
                uint64_t need = (uint64_t(cop.M) * cop.K + uint64_t(cop.M) * cop.N) * sizeof(float);
                max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
            }
            if (!parse_fused_epilogue(od, out_td, in1_td, cop, err)) return false;
        }
        else if (name == "e8_linear") {
            cop.kind = OpKind::E8Linear;
            if (!in0_td || in0_td->shape.empty() || out_td->shape.empty()) {
                err = "e8_linear requires non-empty input/output shapes"; return false;
            }
            cop.w0 = require_weight({"codes", "weight_codes", "qweight"}, "codes");
            if (!cop.w0) return false;
            cop.w1 = require_weight({"scales", "weight_scales"}, "scales");
            if (!cop.w1) return false;
            if (!optional_weight({"fwht_signs", "signs"}, cop.w2)) return false;
            if (!optional_weight({"lrq_u"}, cop.w3)) return false;
            if (!optional_weight({"lrq_v"}, cop.w4)) return false;
            if (!optional_weight({"lrq_u_scales"}, cop.w5)) return false;
            if (!optional_weight({"lrq_v_scales"}, cop.w6)) return false;
            if (!optional_weight({"bias"}, cop.w7)) return false;
            if (!optional_weight({"scale_row"}, cop.w_scale_row)) return false;

            cop.K = static_cast<int>(in0_td->shape.back());
            cop.N = static_cast<int>(out_td->shape.back());
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            cop.k_level = static_cast<int>(od.attrs.get_int("k_level", od.attrs.get_int("k", 4)));
            cop.group_blocks = static_cast<int>(od.attrs.get_int("group_blocks", 0));
            cop.block_size = static_cast<int>(od.attrs.get_int("fwht_block_size", od.attrs.get_int("block_size", 128)));
            cop.flag0 = od.attrs.get_bool("pre_rotated", false);

            if (cop.k_level < 2 || cop.k_level > 6 || cop.K > max_index / 4 || cop.group_blocks < 0 ||
                !is_float_dtype(cop.in_dtypes[0]) || !is_float_dtype(cop.out_dtype)) {
                err = "Invalid E8 level, activation dtype or group size"; return false;
            }
            int B_blk = (cop.K + 7) / 8;
            int g_blk = (cop.group_blocks <= 0) ? B_blk : kiri::min_val(B_blk, cop.group_blocks);
            int n_g = (B_blk + g_blk - 1) / g_blk;
            int row_bytes = (B_blk * 4 * cop.k_level + 7) / 8;
            const bool valid_u8_scales = (cop.w1->dtype == KIRI_DTYPE_U8) &&
                                         matrix_shape(cop.w1, cop.N, n_g) &&
                                         cop.w_scale_row && is_float_dtype(cop.w_scale_row->dtype) &&
                                         cop.w_scale_row->numel() == static_cast<size_t>(cop.N);
            if (cop.w0->dtype != KIRI_DTYPE_U8 || !matrix_shape(cop.w0, cop.N, row_bytes) ||
                (!scale_matrix(cop.w1, cop.N, n_g) && !valid_u8_scales) || !optional_vector(cop.w7, cop.N) ||
                (cop.w2 && !fwht_layout(cop.w2, cop.K, cop.block_size)) ||
                (!!cop.w3 != !!cop.w4) || (!cop.w3 && (cop.w5 || cop.w6))) {
                err = "Invalid E8 codes, scales, signs, bias or LRQ pair"; return false;
            }
            if (valid_u8_scales) {
                max_e8_u8_scale_elems = kiri::max_val(max_e8_u8_scale_elems, static_cast<size_t>(cop.N) * static_cast<size_t>(n_g));
            }
            plan.uses_e8 = true;
            const bool rotate = cop.w2 && !cop.flag0;
            const bool half_kernel = cop.in_dtypes[0] == cop.out_dtype && cop.out_dtype != KIRI_DTYPE_F32;
            const uint64_t mk = uint64_t(cop.M) * cop.K;
            if (rotate) plan.rotated = max_val(plan.rotated, mk);
            else if (half_kernel) plan.input = max_val(plan.input, mk);
            if (half_kernel) plan.output = max_val(plan.output, uint64_t(cop.M) * cop.N);
            plan.scales = max_val(plan.scales, uint64_t(cop.N) * n_g);
            if (cop.w7 && cop.w7->dtype != KIRI_DTYPE_F32) plan.bias = max_val(plan.bias, uint64_t(cop.N));
            if (cop.M >= 16) plan.e8_chunk = max_val(plan.e8_chunk, uint64_t(min_val(256, cop.N)) * cop.K);

            if (cop.in_dtypes[0] != cop.out_dtype) {
                uint64_t need = (uint64_t(cop.M) * cop.K + uint64_t(cop.M) * cop.N) * sizeof(float);
                max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
            }

            if (!parse_fused_epilogue(od, out_td, in1_td, cop, err)) return false;
        }
        else if (name == "trellis_linear") {
            cop.kind = OpKind::TrellisLinear;
            if (!in0_td || in0_td->shape.empty() || out_td->shape.empty()) {
                err = "trellis_linear requires non-empty input/output shapes"; return false;
            }
            cop.w0 = require_weight({"codes", "weight_codes"}, "codes");
            if (!cop.w0) return false;
            cop.w1 = require_weight({"scales", "weight_scales"}, "scales");
            if (!cop.w1) return false;
            if (!optional_weight({"fwht_signs", "signs"}, cop.w2)) return false;
            if (!optional_weight({"lrq_u"}, cop.w3)) return false;
            if (!optional_weight({"lrq_v"}, cop.w4)) return false;
            if (!optional_weight({"lrq_u_scales"}, cop.w5)) return false;
            if (!optional_weight({"lrq_v_scales"}, cop.w6)) return false;
            if (!optional_weight({"bias"}, cop.w7)) return false;
            if (!optional_weight({"scale_row"}, cop.w_scale_row)) return false;
            if (!optional_weight({"sp_row_ptr"}, cop.w_sp_row_ptr)) return false;
            if (!optional_weight({"sp_col_idx"}, cop.w_sp_col_idx)) return false;
            if (!optional_weight({"sp_vals"}, cop.w_sp_vals)) return false;

            cop.K = static_cast<int>(in0_td->shape.back());
            cop.N = static_cast<int>(out_td->shape.back());
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            cop.trellis_L = static_cast<int>(od.attrs.get_int("L", 12));
            const int trellis_V = static_cast<int>(od.attrs.get_int("V", 2));
            cop.trellis_k_bits = static_cast<int>(od.attrs.get_int("k_bits", 3));
            cop.trellis_tile_n = static_cast<int>(od.attrs.get_int("tile_n", 256));
            cop.group_size = static_cast<int>(od.attrs.get_int("group_size", 64));
            cop.block_size = static_cast<int>(od.attrs.get_int("fwht_block_size", od.attrs.get_int("block_size", 128)));
            cop.flag0 = od.attrs.get_bool("pre_rotated", false);
            const Str cb_mode = od.attrs.get_string("codebook_mode", "ih4");
            if (cb_mode == "ih4") cop.trellis_codebook = kiri::trellis::kCodebookIh4;
            else if (cb_mode == "gauss_inv") cop.trellis_codebook = kiri::trellis::kCodebookGaussInv;
            else { err = "trellis_linear invalid codebook_mode: " + cb_mode; return false; }
            cop.trellis_seed = static_cast<uint32_t>(od.attrs.get_int("trellis_seed", static_cast<int64_t>(kiri::trellis::kDefaultSeed)));

            if (trellis_V != 2 || !kiri::trellis::is_supported_L(cop.trellis_L) ||
                cop.trellis_k_bits < 2 || cop.trellis_k_bits > 6 || cop.trellis_k_bits >= cop.trellis_L ||
                cop.trellis_tile_n <= 0 || cop.group_size <= 0 || cop.K <= 0 || cop.N <= 0 ||
                !is_float_dtype(cop.in_dtypes[0]) || !is_float_dtype(cop.out_dtype)) {
                err = "Invalid trellis_linear parameters or activation dtypes"; return false;
            }
            const uint64_t expected_codes = kiri::trellis::code_bytes(cop.N, cop.K, cop.trellis_L, cop.trellis_k_bits, cop.trellis_tile_n);
            if (expected_codes > max_buffer_bytes()) {
                err = "trellis_linear bitstream exceeds target address space"; return false;
            }
            const int n_g = 1 + (cop.K - 1) / cop.group_size;
            const bool valid_u8_scales = (cop.w1->dtype == KIRI_DTYPE_U8) &&
                                         matrix_shape(cop.w1, cop.N, n_g) &&
                                         cop.w_scale_row && is_float_dtype(cop.w_scale_row->dtype) &&
                                         cop.w_scale_row->numel() == static_cast<size_t>(cop.N);
            const bool any_sp = cop.w_sp_row_ptr || cop.w_sp_col_idx || cop.w_sp_vals;
            const bool all_sp = cop.w_sp_row_ptr && cop.w_sp_col_idx && cop.w_sp_vals;
            if (any_sp && (!all_sp || cop.w_sp_row_ptr->dtype != KIRI_DTYPE_I32 ||
                           cop.w_sp_row_ptr->numel() != static_cast<size_t>(cop.N + 1) ||
                           (cop.w_sp_col_idx->dtype != KIRI_DTYPE_U16 && cop.w_sp_col_idx->dtype != KIRI_DTYPE_I32) ||
                           !is_float_dtype(cop.w_sp_vals->dtype) ||
                           cop.w_sp_col_idx->numel() != cop.w_sp_vals->numel())) {
                err = "Invalid trellis_linear sparse CSR outlier tensors"; return false;
            }
            if (all_sp) {
                // All backends consume these indices directly. Validate bounds
                // once, before scheduling a device read or a captured replay.
                const auto* rp = reinterpret_cast<const int32_t*>(cop.w_sp_row_ptr->ptr);
                const auto* ci = cop.w_sp_col_idx->ptr;
                const size_t nnz = cop.w_sp_vals->numel();
                if (rp[0] != 0 || size_t(rp[cop.N]) != nnz) {
                    err = "trellis_linear CSR row offsets do not cover the values"; return false;
                }
                for (int r = 0; r < cop.N; ++r) {
                    if (rp[r] > rp[r + 1]) {
                        err = "trellis_linear CSR row offsets must be nondecreasing"; return false;
                    }
                }
                for (size_t j = 0; j < nnz; ++j) {
                    const int col = cop.w_sp_col_idx->dtype == KIRI_DTYPE_U16
                        ? reinterpret_cast<const uint16_t*>(ci)[j] : reinterpret_cast<const int32_t*>(ci)[j];
                    if (col < 0 || col >= cop.K) {
                        err = "trellis_linear CSR column exceeds input width"; return false;
                    }
                }
            }
            if (cop.w0->dtype != KIRI_DTYPE_U8 || static_cast<size_t>(cop.w0->numel()) != expected_codes ||
                (!scale_matrix(cop.w1, cop.N, n_g) && !valid_u8_scales) || !optional_vector(cop.w7, cop.N) ||
                (cop.w2 && !fwht_layout(cop.w2, cop.K, cop.block_size)) ||
                (!!cop.w3 != !!cop.w4) || (!cop.w3 && (cop.w5 || cop.w6))) {
                err = "Invalid trellis_linear codes, scales, signs, bias or LRQ pair"; return false;
            }
            plan.trellis_lut = max_val(plan.trellis_lut, uint64_t(kiri::trellis::cpu_lut_elements(
                cop.trellis_L, cop.trellis_k_bits, cop.trellis_codebook)));
            const uint64_t mk = uint64_t(cop.M) * cop.K;
            if (cop.w2 && !cop.flag0) plan.rotated = max_val(plan.rotated, mk);
            else if (cop.in_dtypes[0] != KIRI_DTYPE_F32) plan.input = max_val(plan.input, mk);
            if (cop.out_dtype != KIRI_DTYPE_F32) plan.output = max_val(plan.output, uint64_t(cop.M) * cop.N);
            if (cop.w7 && cop.w7->dtype != KIRI_DTYPE_F32) plan.bias = max_val(plan.bias, uint64_t(cop.N));
            if (cop.M >= 16) {
                const int rows = min_val(min_val(256, cop.trellis_tile_n), cop.N);
                plan.e8_chunk = max_val(plan.e8_chunk, uint64_t(rows) * cop.K);
            }
            if (!parse_fused_epilogue(od, out_td, in1_td, cop, err)) return false;
        }
        else if (name == "w4_linear" || name == "w8_linear") {
            const bool w4 = name == "w4_linear";
            cop.kind = w4 ? OpKind::W4Linear : OpKind::W8Linear;
            if (in0_td->shape.empty() || out_td->shape.empty()) {
                err = name + " requires non-empty shapes"; return false;
            }
            cop.w0 = require_weight({"qweight", "qweight_packed", "weight"}, "qweight");
            if (!cop.w0) return false;
            cop.w1 = require_weight({"scales", "weight_scales"}, "scales");
            if (!cop.w1) return false;
            if (!optional_weight({"zeros", "qzeros"}, cop.w2)) return false;
            if (!optional_weight({"bias"}, cop.w3)) return false;
            cop.K = static_cast<int>(in0_td->shape.back());
            cop.N = static_cast<int>(out_td->shape.back());
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            cop.group_size = static_cast<int>(od.attrs.get_int("group_size", 0));
            cop.flag0 = od.attrs.get_bool("symmetric", cop.w2 == nullptr);
            const int ng = group_count(cop.K, cop.group_size);
            if (cop.in_dtypes[0] != cop.out_dtype || !is_float_dtype(cop.out_dtype) ||
                cop.K > max_index / 4 || cop.group_size < 0 ||
                !packed_matrix(cop.w0, cop.N, cop.K, w4 ? KIRI_DTYPE_U8 : KIRI_DTYPE_I8) ||
                !scale_matrix(cop.w1, cop.N, ng) || (!cop.flag0 && !cop.w2) ||
                (cop.w2 && !scale_matrix(cop.w2, cop.N, ng)) || !optional_vector(cop.w3, cop.N)) {
                err = name + " incompatible activation dtypes, packed weight, scales, zeros or bias";
                return false;
            }
            int scratch_rows = cop.N;
#if defined(__wasm__)
            scratch_rows = kiri_cpu::wasm_linear_tile_rows(cop.M, cop.N, ng);
#endif
            // M is the upper bound before shape propagation. Horizontal
            // fusion retains the individual weight slices and their widths.
            const bool inlined = cop.M == 1 && cop.flag0 && kiri_cpu::gemv_inline_params(
                w4, cop.N, cop.K, cop.group_size, cop.w1->dtype, cop.w3 ? int(cop.w3->dtype) : KIRI_DT_NONE);
            bool split = w4;
#if defined(__x86_64__) && !defined(_MSC_VER)
            // A dynamic prompt can decode with M=1 even when its declared
            // upper bound needs GEMM. Reserve one row of VNNI digit planes.
            if (!w4 && cop.flag0 && !cop.w3 && kiri_cpu::w8_gemv_split(cop.N, cop.K, cop.group_size))
                split = kiri_cpu::gemv_inline_params(false, cop.N, cop.K, cop.group_size, cop.w1->dtype, KIRI_DT_NONE);
#endif
            reserve_quant(cop.M, scratch_rows, cop.K, inlined ? 0 : ng, split && gemv_split(cop.M), !cop.flag0,
                          cop.in_dtypes[0] != KIRI_DTYPE_F32, cop.w3 && !inlined);
            if (cop.M >= 16) {
                plan.e8_chunk = max_val(plan.e8_chunk, uint64_t(min_val(256, cop.N)) * cop.K);
            }
            if (!parse_fused_epilogue(od, out_td, in1_td, cop, err)) return false;
        }
        else if (name == "shared_fwht") {
            cop.kind = OpKind::SharedFwht;
            if (!in0_td || in0_td->shape.empty()) {
                err = "shared_fwht requires non-empty input shape"; return false;
            }
            cop.w0 = require_weight({"fwht_signs", "signs"}, "fwht_signs");
            if (!cop.w0) return false;
            cop.K = static_cast<int>(in0_td->shape.back());
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            cop.block_size = static_cast<int>(od.attrs.get_int("block_size", od.attrs.get_int("fwht_block_size", 128)));
            cop.n_head = static_cast<int>(od.attrs.get_int("n_head", cop.K));
            if (cop.n_head <= 0 || cop.n_head > cop.K || !fwht_layout(cop.w0, cop.n_head, cop.block_size) ||
                !is_float_dtype(cop.in_dtypes[0]) ||
                (cop.in_dtypes[0] != cop.out_dtype && cop.out_dtype != KIRI_DTYPE_F32)) {
                err = "shared_fwht invalid signs, block size, n_head or dtype"; return false;
            }
            cop.flag0 = od.attrs.get_bool("inverse", false);
        }
        else if (name == "shared_basis_linear") {
            cop.kind = OpKind::SharedBasisLinear;
            if (!in0_td || in0_td->shape.empty() || out_td->shape.empty()) {
                err = "shared_basis_linear requires non-empty shapes"; return false;
            }
            kiri::Str mode = od.attrs.get_string("mode", "row");
            cop.flag0 = (mode == "col");
            if (!cop.flag0) {
                cop.w0 = require_weight({"basis", "V", "v", "basis_v"}, "basis(V)");
                if (!cop.w0) return false;
                cop.w1 = require_weight({"coeff", "C", "c", "coeffs"}, "coeff(C)");
                if (!cop.w1) return false;
            } else {
                cop.w0 = require_weight({"coeff", "C", "c", "coeffs"}, "coeff(C)");
                if (!cop.w0) return false;
                cop.w1 = require_weight({"basis", "U", "u", "basis_u"}, "basis(U)");
                if (!cop.w1) return false;
            }
            if (!optional_weight({"bias"}, cop.w2)) return false;
            if (cop.w0->shape.size() != 2 || cop.w1->shape.size() != 2) {
                err = "shared_basis_linear basis/coeff must be 2D"; return false;
            }
            cop.K = static_cast<int>(cop.w0->shape[1]);
            cop.R = static_cast<int>(cop.w0->shape[0]);
            cop.N = static_cast<int>(cop.w1->shape[0]);
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            if (cop.w1->shape[1] != cop.R || in0_td->shape.back() != cop.K || out_td->shape.back() != cop.N) {
                err = "shared_basis_linear shape mismatch"; return false;
            }
            track_dense_weight(cop.w0, cop.K);
            track_dense_weight(cop.w1, cop.R);
            uint64_t need = uint64_t(cop.M) * uint64_t(cop.R) * sizeof(float);
            if (cop.in_dtypes[0] != KIRI_DTYPE_F32) need += uint64_t(cop.M) * cop.K * sizeof(float);
            if (cop.out_dtype != KIRI_DTYPE_F32)    need += uint64_t(cop.M) * cop.N * sizeof(float);
            max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
        }
        else if (name == "affine_bypass_ffn") {
            cop.kind = OpKind::AffineBypassFfn;
            if (!in0_td || in0_td->shape.empty() || out_td->shape.empty()) {
                err = "affine_bypass_ffn requires non-empty shapes"; return false;
            }
            cop.K = static_cast<int>(in0_td->shape.back());
            cop.N = static_cast<int>(out_td->shape.back());
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));

            if (!optional_weight({"bypass_a"}, cop.w0)) return false;
            if (!optional_weight({"bypass_b", "bypass_weight"}, cop.w1)) return false;
            if (!optional_weight({"bypass_bias"}, cop.w2)) return false;
            if (!optional_weight({"w1", "up_weight", "fc1_weight", "inner_w1"}, cop.w3)) return false;
            if (!optional_weight({"w2", "down_weight", "fc2_weight", "inner_w2"}, cop.w4)) return false;
            if (!optional_weight({"b1", "up_bias", "fc1_bias", "inner_b1"}, cop.w5)) return false;
            if (!optional_weight({"b2", "down_bias", "fc2_bias", "inner_b2"}, cop.w6)) return false;
            if (!optional_weight({"w_gate", "gate_weight", "inner_w_gate"}, cop.w7)) return false;

            cop.flag0 = od.attrs.get_bool("residual", false);
            cop.flag1 = (cop.w3 != nullptr && cop.w4 != nullptr);

            kiri::Str act_s = od.attrs.get_string("activation", "silu");
            if (act_s == "gelu") cop.act = ActKind::Gelu;
            else if (act_s == "gelu_tanh") cop.act = ActKind::GeluTanh;
            else if (act_s == "relu") cop.act = ActKind::Relu;
            else cop.act = ActKind::Silu;

            if ((cop.w0 && (!cop.w1 || cop.w0->shape.size() != 2)) ||
                (!!cop.w3 != !!cop.w4) || (cop.w3 && cop.w3->shape.size() != 2) ||
                (cop.w7 && !cop.w3)) {
                err = "affine_bypass_ffn incomplete or invalid matrix pair"; return false;
            }
            uint64_t base_need = 0;
            if (cop.in_dtypes[0] != KIRI_DTYPE_F32) base_need += uint64_t(cop.M) * cop.K * sizeof(float);
            if (cop.out_dtype != KIRI_DTYPE_F32)    base_need += uint64_t(cop.M) * cop.N * sizeof(float);

            uint64_t mid_need = 0;
            if (cop.w0 && cop.w1) {
                cop.R = static_cast<int>(cop.w0->shape[0]);
                track_dense_weight(cop.w0, cop.K);
                track_dense_weight(cop.w1, cop.R);
                mid_need = kiri::max_val(mid_need, uint64_t(cop.M) * uint64_t(cop.R) * sizeof(float));
            } else if (cop.w1) {
                track_dense_weight(cop.w1, cop.K);
            }
            if (cop.flag1) {
                cop.R2 = static_cast<int>(cop.w3->shape[0]);
                track_dense_weight(cop.w3, cop.K);
                track_dense_weight(cop.w4, cop.R2);
                track_dense_weight(cop.w7, cop.K);
                uint64_t mult = cop.w7 ? 2 : 1;
                mid_need = kiri::max_val(mid_need, mult * uint64_t(cop.M) * uint64_t(cop.R2) * sizeof(float));
            }
            max_scratch_bytes = kiri::max_val(max_scratch_bytes, base_need + mid_need);
        }
        else if (name == "licm_linear") {
            cop.kind = OpKind::LicmLinear;
            if (!in0_td || in0_td->shape.empty() || out_td->shape.empty()) {
                err = "licm_linear requires non-empty shapes"; return false;
            }
            cop.w0 = require_weight({"weight"}, "weight");
            if (!cop.w0) return false;
            if (!optional_weight({"bias"}, cop.w1)) return false;
            if (cop.w0->shape.size() != 2 || !is_float_dtype(cop.w0->dtype) ||
                !optional_vector(cop.w1, static_cast<int>(cop.w0->shape[0]))) {
                err = name + " invalid weight or bias"; return false;
            }
            cop.N = static_cast<int>(cop.w0->shape[0]);
            cop.K = static_cast<int>(cop.w0->shape[1]);
            if (cop.K != in0_td->shape.back() || cop.N != out_td->shape.back()) {
                err = "licm_linear shape mismatch"; return false;
            }
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            track_dense_weight(cop.w0, cop.K);

            LicmSlot slot;
            slot.max_x_bytes = cop.in_numels[0] * dtype_nbytes(cop.in_dtypes[0]);
            slot.max_y_bytes = cop.out_numel * dtype_nbytes(cop.out_dtype);
            cop.licm_idx = static_cast<int>(sess.licm_slots.size());
            sess.licm_slots.push_back(kiri::move_val(slot));
            if (cop.in_dtypes[0] != KIRI_DTYPE_F32 || cop.out_dtype != KIRI_DTYPE_F32) {
                uint64_t need = (uint64_t(cop.M) * cop.K + uint64_t(cop.M) * cop.N) * sizeof(float);
                max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
            }
        }
        else if (name == "matmul") {
            cop.kind = OpKind::Matmul;
            if (!in0_td || !in1_td) { err = "matmul requires 2 inputs"; return false; }
            cop.flag0 = od.attrs.get_bool("transpose_b", false);
            cop.flag1 = od.attrs.get_bool("transpose_a", false);
            cop.f0 = static_cast<float>(od.attrs.get_double("scale", 1.0));
            if (in0_td->shape.size() < 2 || in1_td->shape.size() < 2 || out_td->shape.size() < 2) {
                err = "matmul requires at least two axes"; return false;
            }
            if (cop.in_dtypes[0] != KIRI_DTYPE_F32 || cop.in_dtypes[1] != KIRI_DTYPE_F32 || cop.out_dtype != KIRI_DTYPE_F32) {
                // The longest slice may occur below the maximum input length.
                // Reserve a matrix for each declared bound, independent of the
                // shape produced by the first propagation pass.
                auto matrix = [](const TensorDesc* t) -> uint64_t {
                    const auto& s = t->max_shape;
                    return static_cast<uint64_t>(s[s.size() - 2]) * s[s.size() - 1];
                };
                const uint64_t need = (matrix(in0_td) + matrix(in1_td) + matrix(out_td)) * sizeof(float);
                max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
            }
        }
        else if (name == "sdpa") {
            cop.kind = OpKind::Sdpa;
            if (cop.num_inputs < 3 || !in0_td || !in1_td || !in2_td) {
                err = "sdpa requires 3 inputs (Q, K, V) and optional 4th mask"; return false;
            }
            const auto& q = in0_td->max_shape;
            const auto& k = in1_td->max_shape;
            const auto& v = in2_td->max_shape;
            const size_t nd = q.size();
            if ((nd != 3 && nd != 4) || k.size() != nd || v.size() != nd ||
                !is_float_dtype(cop.in_dtypes[0]) || !is_float_dtype(cop.in_dtypes[1]) ||
                !is_float_dtype(cop.in_dtypes[2]) || !is_float_dtype(cop.out_dtype)) {
                err = "sdpa requires rank 3 or 4 floating Q/K/V tensors"; return false;
            }
            cop.flag0 = od.attrs.get_bool("causal", od.attrs.get_bool("is_causal", false));
            const Str align = od.attrs.get_string("causal_alignment", "lower_right");
            if (align != "upper_left" && align != "lower_right") { err = "Unknown SDPA alignment"; return false; }
            cop.sdpa_upper_left = align == "upper_left";
            cop.sdpa_default_scale = od.attrs.find("scale") == nullptr;
            cop.f0 = static_cast<float>(od.attrs.get_double("scale", 0.0));
            if (!optional_weight({"attn_mask"}, cop.w0)) return false;
            cop.sdpa_has_mask = cop.w0 || cop.num_inputs == 4;
            if (cop.w0 && cop.num_inputs == 4) {
                err = "sdpa requires one broadcastable mask at most"; return false;
            }

            const bool cached_k = sess.kv_by_tensor[cop.in_tensor_idx[1]] >= 0;
            const bool cached_v = sess.kv_by_tensor[cop.in_tensor_idx[2]] >= 0;
            if (paged && (cached_k || cached_v)) {
                if (!cached_k || !cached_v) {
                    err = "Paged SDPA requires both K and V from cache updates";
                    return false;
                }
                // One query tile, one shared conversion panel and a page
                // of scores per worker, independent of context length.
                const uint64_t gqa = max_val<int64_t>(1, q[nd - 3] / k[nd - 3]);
                const uint64_t rows = min_val<uint64_t>(16, q[nd - 2] * gqa);
                const uint64_t dv = v.back();
                const uint64_t q_conv = cop.in_dtypes[0] == KIRI_DTYPE_F32 ? 0 : q.back();
                const bool quant = sess.options.kv_cache_dtype != KIRI_KV_CACHE_PAGED;
                const uint64_t k_conv = quant || cop.in_dtypes[1] != KIRI_DTYPE_F32 ? k.back() : 0;
                const uint64_t v_conv = quant || cop.in_dtypes[2] != KIRI_DTYPE_F32 ? dv : 0;
                const uint64_t panel = KvPages::tokens * max_val(k_conv, v_conv);
                const uint64_t stride = (panel + rows * (KvPages::tokens + q_conv + dv + 2) + 15) & ~uint64_t(15);
                cop.sdpa_workers = max_val(1, min_val(32, kiri_cpu_num_threads()));
                if (stride > max_buffer_bytes() / sizeof(float) / cop.sdpa_workers) {
                    err = "Paged SDPA scratch size overflow";
                    return false;
                }
                cop.sdpa_block_q = rows;
                cop.sdpa_head_stride = static_cast<size_t>(stride);
                max_scratch_bytes = max_val(max_scratch_bytes, stride * cop.sdpa_workers * sizeof(float));
            } else {
                // Native workers split query heads. Single-threaded WASM can
                // stream one KV head at a time and reuse a single score tile.
                constexpr bool stream = KIRI_EXEC_WASM_SIMD128;
                const uint64_t heads = stream ? 1 : static_cast<uint64_t>(nd == 4 ? q[0] : 1) * q[nd - 3];
                uint64_t rows = q[nd - 2];
                if constexpr (stream) {
                    const uint64_t kv_heads = max_val<uint64_t>(1, k[nd - 3]);
                    rows *= max_val<uint64_t>(1, uint64_t(q[nd - 3]) / kv_heads);
                }
                const uint64_t max_kv = k[nd - 2];
                const uint64_t scores_per_row = heads * max_kv;
                const uint64_t max_scores = 4u * 1024u * 1024u;
                const int blk_q = static_cast<int>(min_val(min_val<uint64_t>(rows, 32),
                    max_val<uint64_t>(1, max_scores / scores_per_row)));
                cop.sdpa_block_q = blk_q;
                uint64_t per_head = static_cast<uint64_t>(blk_q) * max_kv;
                // Q is fully consumed before P @ V writes the output tile.
                const uint64_t q_width = cop.in_dtypes[0] == KIRI_DTYPE_F32 ? 0 : q[nd - 1];
                const uint64_t v_width = cop.out_dtype == KIRI_DTYPE_F32 ? 0 : v[nd - 1];
                per_head += uint64_t(blk_q) * max_val(q_width, v_width);
                const uint64_t k_conv = cop.in_dtypes[1] == KIRI_DTYPE_F32 ? 0 : k[nd - 1];
                const uint64_t v_conv = cop.in_dtypes[2] == KIRI_DTYPE_F32 ? 0 : v[nd - 1];
                per_head += min_val<uint64_t>(max_kv, kSdpaKvBlock) * max_val(k_conv, v_conv);
                per_head = (per_head + 15) & ~uint64_t(15);
                const uint64_t capacity = max_buffer_bytes() / sizeof(float);
                if (per_head > capacity / heads) {
                    err = "sdpa scratch size overflow"; return false;
                }
                cop.sdpa_head_stride = static_cast<size_t>(per_head);
                max_scratch_bytes = max_val(max_scratch_bytes, uint64_t(heads * per_head) * sizeof(float));
            }
        }
        else if (name == "conv1d") {
            cop.kind = OpKind::Conv1d;
            if (!in0_td || (in0_td->shape.size() != 3 && in0_td->shape.size() != 2)) {
                err = "conv1d expects 3D [B, C, L] or 2D [C, L] input"; return false;
            }
            cop.w0 = require_weight({"weight"}, "weight");
            if (!cop.w0 || cop.w0->shape.size() != 3) {
                err = "conv1d weight must be 3D [C_out, C_in/groups, K_w]"; return false;
            }
            if (!optional_weight({"bias"}, cop.w1)) return false;

            if (in0_td->shape.size() == 3) {
                cop.B = static_cast<int>(in0_td->shape[0]);
                cop.C_in = static_cast<int>(in0_td->shape[1]);
                cop.L_in = static_cast<int>(in0_td->shape[2]);
            } else {
                cop.B = 1;
                cop.C_in = static_cast<int>(in0_td->shape[0]);
                cop.L_in = static_cast<int>(in0_td->shape[1]);
            }
            cop.C_out = static_cast<int>(cop.w0->shape[0]);
            cop.K_w = static_cast<int>(cop.w0->shape[2]);
            cop.stride_w = static_cast<int>(od.attrs.get_int("stride", 1));
            cop.pad_w = static_cast<int>(od.attrs.get_int("padding", 0));
            cop.dil_w = static_cast<int>(od.attrs.get_int("dilation", 1));
            cop.groups = static_cast<int>(od.attrs.get_int("groups", 1));
            if (cop.stride_w <= 0 || cop.dil_w <= 0 || cop.groups <= 0 ||
                (cop.C_in % cop.groups) != 0 || (cop.C_out % cop.groups) != 0) {
                err = "conv1d invalid stride/dilation/groups"; return false;
            }
            cop.L_out = window_length(cop.L_in, cop.K_w, cop.stride_w, cop.pad_w, cop.dil_w);
            if (cop.L_out <= 0) {
                err = "conv1d produced non-positive L_out"; return false;
            }
#if KIRI_EXEC_CBLAS
            const uint64_t width = conv1d_panel_width(cop);
            const uint64_t need = width * (cop.C_in / cop.groups) * cop.K_w * sizeof(float);
            max_scratch_bytes = max_val(max_scratch_bytes, need);
#endif
        }
        else if (name == "conv2d") {
            cop.kind = OpKind::Conv2d;
            if (in0_td->shape.size() != 4 && in0_td->shape.size() != 3) {
                err = "conv2d expects CHW or NCHW [B, C_in, H, W] input"; return false;
            }
            cop.w0 = require_weight({"weight"}, "weight");
            if (!cop.w0 || cop.w0->shape.size() != 4) {
                err = "conv2d weight must be 4D [C_out, C_in/groups, K_h, K_w]"; return false;
            }
            if (!optional_weight({"bias"}, cop.w1)) return false;

            const auto nd = in0_td->shape.size();
            cop.B = nd == 4 ? static_cast<int>(in0_td->shape[0]) : 1;
            cop.C_in = static_cast<int>(in0_td->shape[nd - 3]);
            cop.H_in = static_cast<int>(in0_td->shape[nd - 2]);
            cop.W_in = static_cast<int>(in0_td->shape[nd - 1]);
            cop.C_out = static_cast<int>(cop.w0->shape[0]);
            cop.K_h   = static_cast<int>(cop.w0->shape[2]);
            cop.K_w   = static_cast<int>(cop.w0->shape[3]);
            parse_pair_attr(od.attrs, "stride_h", "stride_w", "stride", 1, cop.stride_h, cop.stride_w);
            parse_pair_attr(od.attrs, "pad_h",    "pad_w",    "padding", 0, cop.pad_h, cop.pad_w);
            parse_pair_attr(od.attrs, "dil_h",    "dil_w",    "dilation", 1, cop.dil_h, cop.dil_w);
            cop.groups = static_cast<int>(od.attrs.get_int("groups", 1));
            if (cop.stride_h <= 0 || cop.stride_w <= 0 ||
                cop.dil_h <= 0 || cop.dil_w <= 0 || cop.groups <= 0 ||
                (cop.C_in % cop.groups) != 0 || (cop.C_out % cop.groups) != 0 ||
                cop.w0->shape[1] != (cop.C_in / cop.groups)) {
                err = "conv2d invalid stride/dilation/groups or weight channels"; return false;
            }
            cop.H_out = window_length(cop.H_in, cop.K_h, cop.stride_h, cop.pad_h, cop.dil_h);
            cop.W_out = window_length(cop.W_in, cop.K_w, cop.stride_w, cop.pad_w, cop.dil_w);
            if (cop.H_out <= 0 || cop.W_out <= 0) {
                err = "conv2d produced non-positive spatial output dims"; return false;
            }
        }
        else if (name == "rope") {
            cop.kind = OpKind::Rope;
            if (!in0_td || (in0_td->shape.size() != 4 && in0_td->shape.size() != 3)) {
                err = "rope expects 4D [B, H, T, D] / [B, T, H, D] or 3D [B, T, D] input"; return false;
            }
            if (cop.num_inputs >= 2) {
                if (!in1_td || (cop.in_dtypes[1] != KIRI_DTYPE_I64 && cop.in_dtypes[1] != KIRI_DTYPE_I32)) {
                    err = "rope optional 2nd input (pos_offset) must be i64 or i32"; return false;
                }
                cop.flag2 = true;
            }
            kiri::Str layout = od.attrs.get_string("layout", "bhtd");
            bool is_bthd = (layout == "bthd" || layout == "BTHD");
            cop.flag0 = is_bthd;
            cop.flag1 = od.attrs.get_bool("interleaved", false);
            double theta = od.attrs.get_double("theta", od.attrs.get_double("rope_theta", od.attrs.get_double("base", 10000.0)));
            cop.f0 = static_cast<float>(theta);
            cop.rope_offset = od.attrs.get_int("offset", od.attrs.get_int("pos_offset", 0));

            if (in0_td->shape.size() == 4) {
                cop.B = static_cast<int>(in0_td->shape[0]);
                if (!is_bthd) {
                    cop.H   = static_cast<int>(in0_td->shape[1]);
                    cop.T_q = static_cast<int>(in0_td->shape[2]);
                    cop.D   = static_cast<int>(in0_td->shape[3]);
                } else {
                    cop.T_q = static_cast<int>(in0_td->shape[1]);
                    cop.H   = static_cast<int>(in0_td->shape[2]);
                    cop.D   = static_cast<int>(in0_td->shape[3]);
                }
            } else {
                cop.B   = static_cast<int>(in0_td->shape[0]);
                cop.H   = 1;
                cop.T_q = static_cast<int>(in0_td->shape[1]);
                cop.D   = static_cast<int>(in0_td->shape[2]);
            }
            if (!(theta > 0.0) || theta > 0x1p52 || (cop.flag2 && cop.in_numels[1] != 1)) {
                err = "Invalid RoPE theta or position shape"; return false;
            }
            cop.rotary_dim = static_cast<int>(od.attrs.get_int("rotary_dim", cop.D));
            if (cop.rotary_dim <= 0 || cop.rotary_dim > cop.D || (cop.rotary_dim & 1) != 0) {
                err = "rope rotary_dim must be positive even integer <= D"; return false;
            }
            RopeScaling scaling;
            if (!parse_rope_scaling(od, cop.rotary_dim, theta, scaling)) {
                err = "Invalid rope_scaling or incompatible precomputed RoPE tables"; return false;
            }
            // Q/K and different layers often use the same frequencies. A table
            // is session-local and may share its mutable position cache only with
            // the same offset source. During compilation cached_offset is still
            // the static offset. Keep theta at the precision used by pow().
            const size_t position_tensor = cop.flag2 ? cop.in_tensor_idx[1] : SIZE_MAX;
            for (size_t ti = 0; ti < sess.rope_tables.size(); ++ti) {
                const RopeTable& tab = sess.rope_tables[ti];
                if (tab.theta == theta && tab.scaling == scaling && tab.half == cop.rotary_dim / 2 && tab.max_t == cop.T_q &&
                    tab.cached_offset == cop.rope_offset && tab.position_tensor == position_tensor) {
                    cop.rope_table_idx = static_cast<int>(ti);
                    break;
                }
            }
            if (cop.rope_table_idx < 0) {
                RopeTable tab;
                tab.theta = theta;
                tab.scaling = scaling;
                tab.position_tensor = position_tensor;
                tab.max_t = cop.T_q;
                tab.half = cop.rotary_dim / 2;
                if (uint64_t(tab.max_t) * tab.half > max_buffer_bytes() / sizeof(float) ||
                    uint64_t(tab.half) > max_buffer_bytes() / sizeof(double)) {
                    err = "RoPE table too large"; return false;
                }
                tab.inv_freq.resize(static_cast<size_t>(tab.half));
                tab.cos_tab.resize(static_cast<size_t>(tab.max_t) * static_cast<size_t>(tab.half));
                tab.sin_tab.resize(static_cast<size_t>(tab.max_t) * static_cast<size_t>(tab.half));
                for (int i = 0; i < tab.half; ++i) {
                    double inv_f = 1.0 / kiri::math::pow(theta, (2.0 * static_cast<double>(i)) / static_cast<double>(cop.rotary_dim));
                    // Linear scales every pair. YaRN keeps high frequencies
                    // unchanged and blends into interpolation for the rest.
                    if (scaling.factor != 1.0) {
                        const double ramp = scaling.low == scaling.high ? 1.0 :
                            min_val(1.0, max_val(0.0, (i - scaling.low) / (scaling.high - scaling.low)));
                        inv_f = inv_f * (1.0 - ramp) + inv_f / scaling.factor * ramp;
                    }
                    tab.inv_freq[static_cast<size_t>(i)] = inv_f;
                }
                fill_rope_table(tab, cop.rope_offset, tab.max_t);
                cop.rope_table_idx = static_cast<int>(sess.rope_tables.size());
                sess.rope_tables.push_back(kiri::move_val(tab));
            }
        }
        else if (name == "cast") {
            cop.kind = OpKind::Cast;
            if (!in0_td) { err = "cast missing input"; return false; }
            if (const auto* to = od.attrs.find("to")) {
                KiriDType target;
                if (!to->is_string() || !parse_dtype(to->str_val, target) || target != cop.out_dtype) {
                    err = "cast target dtype does not match the output"; return false;
                }
            }
        }
        else if (name == "layer_norm") {
            cop.kind = OpKind::LayerNorm;
            if (!in0_td || in0_td->shape.empty()) { err = "layer_norm missing input"; return false; }
            if (!optional_weight({"weight", "gamma"}, cop.w0)) return false;
            if (!optional_weight({"bias", "beta"}, cop.w1)) return false;
            cop.K = static_cast<int>(in0_td->shape.back());
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            cop.f0 = static_cast<float>(od.attrs.get_double("eps", 1e-5));
        }
        else if (name == "rms_norm") {
            cop.kind = OpKind::RmsNorm;
            if (!in0_td || in0_td->shape.empty()) { err = "rms_norm missing input"; return false; }
            if (!optional_weight({"weight", "gamma"}, cop.w0)) return false;
            cop.K = static_cast<int>(in0_td->shape.back());
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            cop.f0 = static_cast<float>(od.attrs.get_double("eps", 1e-6));
        }
        else if (name == "silu") {
            cop.kind = OpKind::Silu;
        }
        else if (name == "gelu") {
            cop.kind = OpKind::Gelu;
            kiri::Str approx = od.attrs.get_string("approximate", "none");
            cop.flag0 = (approx == "tanh");
        }
        else if (name == "relu") {
            cop.kind = OpKind::Relu;
        }
        else if (name == "glu") {
            cop.kind = OpKind::Glu;
            if (!in0_td || in0_td->shape.empty()) { err = "glu missing input"; return false; }
            int64_t last = in0_td->shape.back();
            if ((last & 1) != 0) { err = "glu last dim must be even"; return false; }
            cop.K = static_cast<int>(last / 2);
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(last));
        }
        else if (name == "softmax") {
            cop.kind = OpKind::Softmax;
            if (!in0_td || in0_td->shape.empty()) { err = "softmax missing input"; return false; }
            int nd = static_cast<int>(in0_td->shape.size());
            int ax = static_cast<int>(od.attrs.get_int("axis", -1));
            if (ax < 0) ax += nd;
            if (ax < 0 || ax >= nd) { err = "softmax axis out of bounds"; return false; }
            cop.axis = ax;
            cop.outer_size = 1;
            for (int i = 0; i < ax; ++i) cop.outer_size *= in0_td->shape[i];
            cop.in_axis_dim = in0_td->shape[ax];
            cop.inner_size = 1;
            for (int i = ax + 1; i < nd; ++i) cop.inner_size *= in0_td->shape[i];
        }
        else if (name == "add" || name == "mul" || name == "residual_add") {
            if (name == "add") cop.kind = OpKind::Add;
            else if (name == "mul") cop.kind = OpKind::Mul;
            else cop.kind = OpKind::ResidualAdd;
            if (!in0_td || !in1_td) { err = name + " requires 2 inputs"; return false; }
            cop.f0 = static_cast<float>(od.attrs.get_double("alpha", 1.0));
            RuntimeShape sout_chk;
            if (!compute_broadcast_strides_rt(
                    sess.runtime_shapes[cop.in_tensor_idx[0]],
                    sess.runtime_shapes[cop.in_tensor_idx[1]],
                    sout_chk, cop)) {
                err = "Incompatible broadcast shapes on " + name; return false;
            }
        }
        else if (name == "scale") {
            cop.kind = OpKind::Scale;
            const double factor = od.attrs.get_double("alpha", od.attrs.get_double("scale", od.attrs.get_double("factor", 1.0)));
            for (const char* attr : {"alpha", "scale", "factor"}) {
                if (od.attrs.get_double(attr, factor) != factor) {
                    err = "Conflicting scale attributes"; return false;
                }
            }
            cop.f0 = static_cast<float>(factor);
            cop.scale_bias = static_cast<float>(od.attrs.get_double("bias", 0.0));
        }
        // Both Zipf partitions use the same signed row map. A codes tensor
        // selects the E8 decoder, otherwise the partition uses ordinary rows.
        else if (name == "embedding" || (name == "zipf_embedding" && !has_weight_key(od, {"codes"}))) {
            cop.kind = OpKind::Embedding;
            if (!in0_td || !out_td || out_td->shape.empty()) { err = "embedding missing indices input"; return false; }
            cop.w0 = require_weight({"weight", "qweight_packed", "qweight"}, "weight");
            if (!cop.w0 || cop.w0->shape.size() != 2) {
                err = "embedding weight must be 2D [V, D]"; return false;
            }
            if (!optional_weight({"scales", "weight_scales"}, cop.w1)) return false;
            cop.N = static_cast<int>(cop.w0->shape[0]);
            if (cop.w0->dtype == KIRI_DTYPE_U8) {
                if (!cop.w1) {
                    err = "4-bit U8 embedding requires scales weight"; return false;
                }
                cop.K = static_cast<int>(out_td->shape.back());
                int64_t expected_packed = (static_cast<int64_t>(cop.K) + 1) / 2;
                if (cop.w0->shape[1] != expected_packed) {
                    err = "4-bit U8 embedding packed weight width mismatch"; return false;
                }
            } else {
                cop.K = static_cast<int>(cop.w0->shape[1]);
            }
            cop.M = static_cast<int>(cop.in_numels[0]);
            cop.group_size = static_cast<int>(od.attrs.get_int("group_size", 0));
        }
        else if (name == "e8_embedding" || name == "zipf_embedding") {
            cop.kind = OpKind::E8Embedding;
            if (!in0_td || !out_td || out_td->shape.empty()) { err = "e8_embedding missing indices input"; return false; }
            cop.w0 = require_weight({"codes", "weight_codes", "weight"}, "codes");
            if (!cop.w0 || cop.w0->shape.size() != 2 || cop.w0->dtype != KIRI_DTYPE_U8) {
                err = "e8_embedding codes must be 2D U8 [V, row_bytes]"; return false;
            }
            cop.w1 = require_weight({"scales", "weight_scales"}, "scales");
            if (!cop.w1) return false;
            if (!optional_weight({"fwht_signs", "signs"}, cop.w2)) return false;
            if (!optional_weight({"scale_row"}, cop.w3)) return false;
            cop.N = static_cast<int>(cop.w0->shape[0]);
            cop.K = static_cast<int>(od.attrs.get_int("embedding_dim", out_td->shape.back()));
            cop.M = static_cast<int>(cop.in_numels[0]);
            cop.k_level = static_cast<int>(od.attrs.get_int("k_level", 4));
            cop.group_blocks = static_cast<int>(od.attrs.get_int("group_blocks", 0));
            cop.block_size = static_cast<int>(od.attrs.get_int("fwht_block_size", 128));
            if (cop.k_level < 2 || cop.k_level > 6 || cop.K <= 0 || cop.K > max_index / 4 ||
                cop.group_blocks < 0) {
                err = "Invalid e8_embedding k_level, embedding_dim or group_blocks"; return false;
            }
            int B_blk = (cop.K + 7) / 8;
            int g_blk = (cop.group_blocks <= 0) ? B_blk : kiri::min_val(B_blk, cop.group_blocks);
            int n_g = (B_blk + g_blk - 1) / g_blk;
            int row_bytes = (B_blk * 4 * cop.k_level + 7) / 8;
            if (!is_float_dtype(cop.w1->dtype) && cop.w1->dtype != KIRI_DTYPE_U8) {
                err = "e8_embedding scales must be floating point or U8"; return false;
            }
            if (cop.w0->shape[1] != row_bytes || cop.w1->shape.size() != 2 ||
                cop.w1->shape[0] != cop.N || cop.w1->shape[1] != n_g) {
                err = "e8_embedding codes or scales shape mismatch"; return false;
            }
            if (cop.w1->dtype == KIRI_DTYPE_U8 && (!cop.w3 || !is_float_dtype(cop.w3->dtype) ||
                    cop.w3->numel() != static_cast<size_t>(cop.N))) {
                err = "e8_embedding U8 scales require scale_row [V]"; return false;
            }
            if (cop.w2 && !fwht_layout(cop.w2, cop.K, cop.block_size)) {
                err = "e8_embedding invalid fwht_signs"; return false;
            }
            plan.uses_e8 = true;
            max_scratch_bytes = kiri::max_val(max_scratch_bytes, static_cast<uint64_t>(cop.K + n_g) * sizeof(float));
        }
        else if (name == "transpose") {
            cop.kind = OpKind::Transpose;
            if (!in0_td) { err = "transpose missing input"; return false; }
            int nd = static_cast<int>(in0_td->shape.size());
            if (nd > KIRI_MAX_RANK) { err = "transpose rank exceeds KIRI_MAX_RANK"; return false; }
            cop.ndim = nd;
            kiri::Vec<int64_t> perm_v;
            if (od.attrs.get_int_array("perm", perm_v)) {
                if (static_cast<int>(perm_v.size()) != nd) {
                    err = "transpose perm length mismatch"; return false;
                }
                for (int i = 0; i < nd; ++i) cop.perm[i] = static_cast<int>(perm_v[i]);
            } else {
                for (int i = 0; i < nd; ++i) cop.perm[i] = i;
                if (nd >= 2) kiri::swap(cop.perm[nd - 2], cop.perm[nd - 1]);
            }
            bool seen[KIRI_MAX_RANK]{};
            for (int i = 0; i < nd; ++i) {
                int dim = cop.perm[i];
                if (dim < 0 || dim >= nd || seen[dim]) {
                    err = "transpose requires a valid permutation"; return false;
                }
                seen[dim] = true;
            }
            int64_t in_st[KIRI_MAX_RANK];
            int64_t s = 1;
            for (int i = nd - 1; i >= 0; --i) {
                in_st[i] = s;
                s *= in0_td->shape[i];
            }
            s = 1;
            for (int i = nd - 1; i >= 0; --i) {
                int src_d = cop.perm[i];
                if (src_d < 0 || src_d >= nd) { err = "transpose invalid perm dim"; return false; }
                cop.shape[i] = in0_td->shape[src_d];
                cop.strides_a[i] = in_st[src_d];
                cop.out_strides[i] = s;
                s *= cop.shape[i];
            }
        }
        else if (name == "reshape") {
            cop.kind = OpKind::Reshape;
            if (!in0_td || cop.in_numels[0] != cop.out_numel) {
                err = "reshape numel mismatch"; return false;
            }
            kiri::Vec<int64_t> sh_v;
            if (od.attrs.get_int_array("shape", sh_v) && sh_v.size() <= KIRI_MAX_RANK) {
                cop.has_reshape_attr = true;
                cop.reshape_attr_ndim = static_cast<int>(sh_v.size());
                for (size_t i = 0; i < sh_v.size(); ++i) cop.reshape_attr_dims[i] = sh_v[i];
            }
        }
        else if (name == "concat") {
            cop.kind = OpKind::Concat;
            if (cop.num_inputs < 1 || !in0_td) { err = "concat requires >= 1 inputs"; return false; }
            int nd = static_cast<int>(in0_td->shape.size());
            int ax = static_cast<int>(od.attrs.get_int("axis", -1));
            if (ax < 0) ax += nd;
            if (ax < 0 || ax >= nd) { err = "concat axis out of range"; return false; }
            cop.axis = ax;
            cop.outer_size = 1;
            for (int i = 0; i < ax; ++i) cop.outer_size *= in0_td->shape[i];
            cop.inner_size = 1;
            for (int i = ax + 1; i < nd; ++i) cop.inner_size *= in0_td->shape[i];
            int64_t sum_ax = 0;
            for (int i = 0; i < cop.num_inputs; ++i) {
                const TensorDesc& td = g.tensors[cop.in_tensor_idx[i]];
                if (static_cast<int>(td.shape.size()) != nd) {
                    err = "concat input rank mismatch"; return false;
                }
                cop.concat_dims[i] = td.shape[ax];
                sum_ax += td.shape[ax];
            }
            cop.out_axis_dim = sum_ax;
        }
        else if (name == "slice") {
            cop.kind = OpKind::Slice;
            if (!in0_td) { err = "slice missing input"; return false; }
            int nd = static_cast<int>(in0_td->shape.size());
            int ax = static_cast<int>(od.attrs.get_int("axis", -1));
            if (ax < 0) ax += nd;
            if (ax < 0 || ax >= nd) { err = "slice axis out of range"; return false; }
            int64_t dim = in0_td->shape[ax];
            if (od.attrs.find("chunks") || od.attrs.find("split_size")) {
                cop.chunks = od.attrs.get_int("chunks", 0);
                cop.split_size = od.attrs.get_int("split_size", 0);
                cop.part_index = od.attrs.get_int("part_index", -1);
                cop.part_count = od.attrs.get_int("part_count", 0);
                if ((cop.chunks > 0) == (cop.split_size > 0) || cop.chunks < 0 || cop.split_size < 0 ||
                    cop.part_index < 0 || cop.part_index >= cop.part_count) {
                    err = "slice invalid chunk or split arguments"; return false;
                }
            }
            cop.orig_slice_start = od.attrs.get_int("start", 0);
            const json::Value* end_val = od.attrs.find("end");
            cop.slice_end_omitted = (end_val == nullptr || end_val->is_null());
            cop.orig_slice_end = cop.slice_end_omitted ? dim : od.attrs.get_int("end", dim);
            int64_t st = cop.orig_slice_start;
            int64_t en = cop.orig_slice_end;
            if (st < 0) st += dim;
            if (en < 0) en += dim;
            st = kiri::clamp_val<int64_t>(st, 0, dim);
            en = kiri::clamp_val<int64_t>(en, st, dim);
            cop.axis = ax;
            cop.slice_start = st;
            cop.slice_end = en;
            cop.in_axis_dim = dim;
            cop.out_axis_dim = en - st;
            cop.outer_size = 1;
            for (int i = 0; i < ax; ++i) cop.outer_size *= in0_td->shape[i];
            cop.inner_size = 1;
            for (int i = ax + 1; i < nd; ++i) cop.inner_size *= in0_td->shape[i];
        }
        else if (name == "pad") {
            cop.kind = OpKind::Pad;
            if (!in0_td || !out_td) { err = "pad missing input/output"; return false; }
            const int nd = static_cast<int>(in0_td->shape.size());
            if (nd <= 0 || nd > KIRI_MAX_RANK || static_cast<int>(out_td->shape.size()) != nd) {
                err = "pad rank mismatch or exceeds KIRI_MAX_RANK"; return false;
            }
            const Str mode_str = od.attrs.get_string("mode", "constant");
            if (!parse_padding(mode_str, cop.pad_mode)) {
                err = "pad unsupported mode: " + mode_str; return false;
            }
            cop.f0 = static_cast<float>(od.attrs.get_double("value", 0.0));
            cop.pad_int_value = od.attrs.get_int("value", static_cast<int64_t>(cop.f0));
            for (int d = 0; d < nd; ++d) {
                cop.pad_before[d] = 0;
                cop.pad_after[d] = 0;
            }
            const json::Value* pads_val = od.attrs.find("pads");
            if (!pads_val || !pads_val->is_array()) {
                err = "pad requires array attribute 'pads'"; return false;
            }
            const size_t n_pads = pads_val->arr_val.size();
            if ((n_pads & 1u) != 0 || n_pads > static_cast<size_t>(2 * nd)) {
                err = "pad 'pads' must have even length <= 2 * rank"; return false;
            }
            for (size_t k = 0; k < n_pads / 2; ++k) {
                const int ax = nd - 1 - static_cast<int>(k);
                cop.pad_before[ax] = pads_val->arr_val[2 * k].as_int(0);
                cop.pad_after[ax] = pads_val->arr_val[2 * k + 1].as_int(0);
            }
            cop.ndim = nd;
            int64_t out_dims_tmp[KIRI_MAX_RANK] = {};
            for (int d = 0; d < nd; ++d) {
                const int64_t in_d = in0_td->shape[d];
                const int64_t pb = cop.pad_before[d];
                const int64_t pa = cop.pad_after[d];
                const int64_t out_d = in_d + pb + pa;
                if (out_d < 0 || out_d > out_td->shape[d]) {
                    err = "pad output shape mismatch on axis"; return false;
                }
                if (cop.pad_mode != PadMode::Zero) {
                    if (pb < 0 || pa < 0 || in_d <= 0) {
                        err = "non-constant pad requires non-negative pads and positive dim"; return false;
                    }
                    if (cop.pad_mode == PadMode::Reflect && (pb >= in_d || pa >= in_d)) {
                        err = "reflect pad must be strictly smaller than input dimension"; return false;
                    }
                    if (cop.pad_mode == PadMode::Circular && (pb > in_d || pa > in_d)) {
                        err = "circular pad must be <= input dimension"; return false;
                    }
                }
                cop.shape[d] = in_d;
                out_dims_tmp[d] = out_d;
            }
            int64_t st_in = 1;
            int64_t st_out = 1;
            for (int d = nd - 1; d >= 0; --d) {
                cop.strides_a[d] = st_in;
                cop.out_strides[d] = st_out;
                st_in *= in0_td->shape[d];
                st_out *= out_dims_tmp[d];
            }
        }
        else if (name == "batch_norm") {
            cop.kind = OpKind::BatchNorm;
            if (!in0_td || in0_td->shape.size() < 2) {
                err = "batch_norm expects rank >= 2 [B, C, ...] input"; return false;
            }
            cop.w0 = require_weight({"running_mean", "mean"}, "running_mean");
            if (!cop.w0) return false;
            cop.w1 = require_weight({"running_var", "var"}, "running_var");
            if (!cop.w1) return false;
            if (!optional_weight({"weight", "gamma"}, cop.w2)) return false;
            if (!optional_weight({"bias", "beta"}, cop.w3)) return false;
            cop.B = static_cast<int>(in0_td->shape[0]);
            cop.C_in = static_cast<int>(in0_td->shape[1]);
            if (static_cast<int64_t>(cop.w0->numel()) < cop.C_in || static_cast<int64_t>(cop.w1->numel()) < cop.C_in) {
                err = "batch_norm running_mean/running_var size < C"; return false;
            }
            cop.inner_size = static_cast<int64_t>(cop.in_numels[0]) / (static_cast<int64_t>(cop.B) * cop.C_in);
            cop.f0 = static_cast<float>(od.attrs.get_double("eps", 1e-5));
        }
        else if (name == "group_norm") {
            cop.kind = OpKind::GroupNorm;
            if (!in0_td || in0_td->shape.size() < 2) {
                err = "group_norm expects rank >= 2 [B, C, ...] input"; return false;
            }
            if (!optional_weight({"weight", "gamma"}, cop.w0)) return false;
            if (!optional_weight({"bias", "beta"}, cop.w1)) return false;
            cop.B = static_cast<int>(in0_td->shape[0]);
            cop.C_in = static_cast<int>(in0_td->shape[1]);
            cop.groups = static_cast<int>(od.attrs.get_int("num_groups", od.attrs.get_int("groups", 1)));
            if (cop.groups <= 0 || (cop.C_in % cop.groups) != 0) {
                err = "group_norm num_groups must be > 0 and divide C"; return false;
            }
            cop.inner_size = static_cast<int64_t>(cop.in_numels[0]) / (static_cast<int64_t>(cop.B) * cop.C_in);
            cop.f0 = static_cast<float>(od.attrs.get_double("eps", 1e-5));
        }
        else if (name == "conv_transpose1d") {
            cop.kind = OpKind::ConvTranspose1d;
            if (!in0_td || (in0_td->shape.size() != 3 && in0_td->shape.size() != 2)) {
                err = "conv_transpose1d expects 3D [B, C_in, L] or 2D [C_in, L] input"; return false;
            }
            cop.w0 = require_weight({"weight"}, "weight");
            if (!cop.w0 || cop.w0->shape.size() != 3) {
                err = "conv_transpose1d weight must be 3D [C_in, C_out/groups, K]"; return false;
            }
            if (!optional_weight({"bias"}, cop.w1)) return false;
            if (in0_td->shape.size() == 3) {
                cop.B = static_cast<int>(in0_td->shape[0]);
                cop.C_in = static_cast<int>(in0_td->shape[1]);
                cop.L_in = static_cast<int>(in0_td->shape[2]);
            } else {
                cop.B = 1;
                cop.C_in = static_cast<int>(in0_td->shape[0]);
                cop.L_in = static_cast<int>(in0_td->shape[1]);
            }
            cop.groups = static_cast<int>(od.attrs.get_int("groups", 1));
            cop.stride_w = static_cast<int>(od.attrs.get_int("stride", 1));
            cop.pad_w = static_cast<int>(od.attrs.get_int("padding", 0));
            cop.output_pad_w = static_cast<int>(od.attrs.get_int("output_padding", 0));
            cop.dil_w = static_cast<int>(od.attrs.get_int("dilation", 1));
            if (cop.groups <= 0 || cop.stride_w <= 0 || cop.dil_w <= 0 ||
                (cop.C_in % cop.groups) != 0 || cop.w0->shape[0] != cop.C_in) {
                err = "conv_transpose1d invalid stride/dilation/groups or weight C_in"; return false;
            }
            if (cop.w0->shape[1] > max_index / cop.groups) {
                err = "conv_transpose1d output channel count overflow"; return false;
            }
            cop.C_out = static_cast<int>(cop.w0->shape[1]) * cop.groups;
            cop.K_w = static_cast<int>(cop.w0->shape[2]);
            cop.L_out = transpose_window_length(cop);
            if (cop.L_out <= 0) {
                err = "conv_transpose1d produced non-positive L_out"; return false;
            }
#if KIRI_EXEC_CBLAS
            const int ct_ci = cop.C_in / cop.groups;
            const int ct_co = cop.C_out / cop.groups;
            if (cop.in_dtypes[0] == KIRI_DTYPE_F32 && cop.out_dtype == KIRI_DTYPE_F32 &&
                cop.w0->dtype == KIRI_DTYPE_F32 && (!cop.w1 || cop.w1->dtype == KIRI_DTYPE_F32)) {
                if (static_cast<uint64_t>(ct_ci) * ct_co * cop.K_w >= 64) {
                    const uint64_t rows = static_cast<uint64_t>(ct_co) * cop.K_w;
                    constexpr uint64_t kCapFloats = 512u * 1024u / sizeof(float);
                    const uint64_t tile_l = max_val<uint64_t>(1, min_val<uint64_t>(cop.L_in, kCapFloats / max_val<uint64_t>(1, rows)));
                    max_scratch_bytes = max_val(max_scratch_bytes, rows * tile_l * sizeof(float));
                }
            }
#endif
        }
        else if (name == "sub" || name == "div") {
            cop.kind = (name == "sub") ? OpKind::Sub : OpKind::Div;
            if (name == "div") {
                const Str mode = od.attrs.get_string("rounding_mode", "");
                cop.flag0 = mode == "floor";
                cop.flag1 = mode == "trunc";
                if (!mode.empty() && !cop.flag0 && !cop.flag1) { err = "Invalid rounding_mode"; return false; }
                if (!in1_td) {
                    const auto* divisor = od.attrs.find("divisor");
                    if (!divisor || !divisor->is_number() || (!is_float_dtype(cop.out_dtype) && !divisor->is_int())) {
                        err = "div requires a second input or scalar divisor"; return false;
                    }
                    cop.f0 = static_cast<float>(divisor->as_double());
                    cop.int_divisor = divisor->as_int();
                }
            }
        }
        else if (name == "neg")     { cop.kind = OpKind::Neg; }
        else if (name == "exp")     { cop.kind = OpKind::Exp; }
        else if (name == "log")     { cop.kind = OpKind::Log; }
        else if (name == "sqrt")    { cop.kind = OpKind::Sqrt; }
        else if (name == "tanh")    { cop.kind = OpKind::Tanh; }
        else if (name == "sin")     { cop.kind = OpKind::Sin; }
        else if (name == "cos")     { cop.kind = OpKind::Cos; }
        else if (name == "snake1d") {
            cop.kind = OpKind::Snake1d;
            if (!in0_td || in0_td->shape.size() != 3) { err = "snake1d requires 3D [B, C, L] input"; return false; }
            cop.w0 = require_weight({"alpha", "weight"}, "alpha");
            if (!cop.w0 || static_cast<int64_t>(cop.w0->numel()) != in0_td->shape[1]) {
                err = "snake1d alpha must have C elements"; return false;
            }
        }
        else if (name == "constant") {
            cop.kind = OpKind::Constant;
            cop.w0 = require_weight({"value", "weight"}, "value");
            if (!cop.w0) return false;
        }
        else if (name == "sigmoid") { cop.kind = OpKind::Sigmoid; }
        else if (name == "pow") {
            cop.kind = OpKind::Pow;
            if (!in0_td) { err = "pow missing input"; return false; }
            if (cop.num_inputs >= 2 && in1_td) {
                cop.flag0 = true; // binary pow(a, b)
                RuntimeShape sout_chk;
                if (!compute_broadcast_strides_rt(
                        sess.runtime_shapes[cop.in_tensor_idx[0]],
                        sess.runtime_shapes[cop.in_tensor_idx[1]],
                        sout_chk, cop)) {
                    err = "Incompatible broadcast shapes on pow"; return false;
                }
            } else {
                cop.flag0 = false; // unary pow(x, exponent)
                cop.f0 = static_cast<float>(od.attrs.get_double("exponent", od.attrs.get_double("exp", 1.0)));
            }
        }
        else if (name == "gather") {
            cop.kind = OpKind::Gather;
            if (cop.num_inputs < 2 || !in0_td || !in1_td) {
                err = "gather requires 2 inputs [data, indices]"; return false;
            }
            const int nd = static_cast<int>(in0_td->shape.size());
            int ax = static_cast<int>(od.attrs.get_int("axis", od.attrs.get_int("dim", 0)));
            if (ax < 0) ax += nd;
            if (ax < 0 || ax >= nd) { err = "gather axis out of range"; return false; }
            cop.axis = ax;

            kiri::Str mode = od.attrs.get_string("mode", "");
            bool torch_mode = (mode == "torch");
            if (mode.empty() && nd > 1 &&
                in1_td->shape.size() == in0_td->shape.size() &&
                out_td->shape.size() == in0_td->shape.size()) {
                torch_mode = true;
            }
            cop.flag0 = torch_mode;
            if (torch_mode) {
                cop.ndim = nd;
                cop.in_axis_dim = in0_td->shape[ax];
                int64_t sa = 1, so = 1;
                for (int d = nd - 1; d >= 0; --d) {
                    cop.strides_a[d] = sa;
                    cop.out_strides[d] = so;
                    sa *= in0_td->shape[d];
                    so *= in1_td->shape[d];
                }
            } else {
                cop.outer_size = 1;
                for (int d = 0; d < ax; ++d) cop.outer_size *= in0_td->shape[d];
                cop.in_axis_dim = in0_td->shape[ax];
                cop.inner_size = 1;
                for (int d = ax + 1; d < nd; ++d) cop.inner_size *= in0_td->shape[d];
                cop.M = static_cast<int>(cop.in_numels[1]);
            }
        }
        else if (name == "where") {
            cop.kind = OpKind::Where;
            if (cop.num_inputs < 3 || !in0_td || !in1_td || !in2_td) {
                err = "where requires 3 inputs [cond, a, b]"; return false;
            }
            RuntimeShape sout_chk;
            if (!compute_broadcast3_strides_rt(
                    sess.runtime_shapes[cop.in_tensor_idx[0]],
                    sess.runtime_shapes[cop.in_tensor_idx[1]],
                    sess.runtime_shapes[cop.in_tensor_idx[2]],
                    sout_chk, cop)) {
                err = "Incompatible broadcast shapes on where"; return false;
            }
        }
        else if (name == "avg_pool1d" || name == "max_pool1d") {
            cop.kind = (name == "avg_pool1d") ? OpKind::AvgPool1d : OpKind::MaxPool1d;
            if (!in0_td || (in0_td->shape.size() != 3 && in0_td->shape.size() != 2)) {
                err = name + " expects 3D [B, C, L] or 2D [C, L] input"; return false;
            }
            if (in0_td->shape.size() == 3) {
                cop.B = static_cast<int>(in0_td->shape[0]);
                cop.C_in = static_cast<int>(in0_td->shape[1]);
                cop.L_in = static_cast<int>(in0_td->shape[2]);
            } else {
                cop.B = 1;
                cop.C_in = static_cast<int>(in0_td->shape[0]);
                cop.L_in = static_cast<int>(in0_td->shape[1]);
            }
            cop.K_w = static_cast<int>(od.attrs.get_int("kernel_size", od.attrs.get_int("kernel_w", 1)));
            cop.stride_w = static_cast<int>(od.attrs.get_int("stride", od.attrs.get_int("stride_w", cop.K_w)));
            cop.pad_w = static_cast<int>(od.attrs.get_int("padding", od.attrs.get_int("padding_w", od.attrs.get_int("pad_w", 0))));
            cop.flag0 = od.attrs.get_bool("count_include_pad", true);
            cop.ceil_mode = od.attrs.get_bool("ceil_mode", false);
            cop.dil_w = static_cast<int>(od.attrs.get_int("dilation", 1));
            if (cop.K_w <= 0 || cop.stride_w <= 0 || cop.pad_w < 0) {
                err = name + " invalid kernel_size/stride/padding"; return false;
            }
            cop.L_out = window_length(cop.L_in, cop.K_w, cop.stride_w, cop.pad_w, cop.dil_w, cop.ceil_mode);
            if (cop.L_out <= 0) { err = name + " produced non-positive L_out"; return false; }
        }
        else if (name == "avg_pool2d" || name == "max_pool2d") {
            cop.kind = (name == "avg_pool2d") ? OpKind::AvgPool2d : OpKind::MaxPool2d;
            if (in0_td->shape.size() != 4 && in0_td->shape.size() != 3) {
                err = name + " expects CHW or NCHW [B, C, H, W] input"; return false;
            }
            const auto nd = in0_td->shape.size();
            cop.B = nd == 4 ? static_cast<int>(in0_td->shape[0]) : 1;
            cop.C_in = static_cast<int>(in0_td->shape[nd - 3]);
            cop.H_in = static_cast<int>(in0_td->shape[nd - 2]);
            cop.W_in = static_cast<int>(in0_td->shape[nd - 1]);
            parse_pair_attr(od.attrs, "kernel_h", "kernel_w", "kernel_size", 1, cop.K_h, cop.K_w);
            cop.stride_h = cop.K_h;
            cop.stride_w = cop.K_w;
            if (const json::Value* vp = od.attrs.find("stride")) {
                if (vp->is_array() && vp->arr_val.size() == 2) {
                    cop.stride_h = static_cast<int>(vp->arr_val[0].as_int(cop.K_h));
                    cop.stride_w = static_cast<int>(vp->arr_val[1].as_int(cop.K_w));
                } else if (vp->is_number()) {
                    cop.stride_h = cop.stride_w = static_cast<int>(vp->as_int(cop.K_h));
                }
            }
            if (od.attrs.find("stride_h")) cop.stride_h = static_cast<int>(od.attrs.get_int("stride_h", cop.stride_h));
            if (od.attrs.find("stride_w")) cop.stride_w = static_cast<int>(od.attrs.get_int("stride_w", cop.stride_w));
            parse_pair_attr(od.attrs, "pad_h", "pad_w", "padding", 0, cop.pad_h, cop.pad_w);
            if (od.attrs.find("padding_h")) cop.pad_h = static_cast<int>(od.attrs.get_int("padding_h", cop.pad_h));
            if (od.attrs.find("padding_w")) cop.pad_w = static_cast<int>(od.attrs.get_int("padding_w", cop.pad_w));
            cop.flag0 = od.attrs.get_bool("count_include_pad", true);
            cop.ceil_mode = od.attrs.get_bool("ceil_mode", false);
            parse_pair_attr(od.attrs, "dil_h", "dil_w", "dilation", 1, cop.dil_h, cop.dil_w);
            cop.divisor_override = static_cast<int>(od.attrs.get_int("divisor_override", 0));
            if (od.attrs.find("divisor_override") && !od.attrs.find("divisor_override")->is_null() &&
                cop.divisor_override == 0) {
                err = "avg_pool2d divisor_override cannot be zero"; return false;
            }
            if (int64_t(cop.K_h) * cop.K_w > max_index || cop.K_h <= 0 || cop.K_w <= 0 || cop.stride_h <= 0 || cop.stride_w <= 0 || cop.pad_h < 0 || cop.pad_w < 0) {
                err = name + " invalid kernel/stride/padding"; return false;
            }
            cop.H_out = window_length(cop.H_in, cop.K_h, cop.stride_h, cop.pad_h, cop.dil_h, cop.ceil_mode);
            cop.W_out = window_length(cop.W_in, cop.K_w, cop.stride_w, cop.pad_w, cop.dil_w, cop.ceil_mode);
            if (cop.H_out <= 0 || cop.W_out <= 0) { err = name + " produced non-positive spatial dims"; return false; }
        }
        else if (name == "reduce_sum" || name == "reduce_mean" || name == "argmax") {
            if (name == "reduce_sum") cop.kind = OpKind::ReduceSum;
            else if (name == "reduce_mean") cop.kind = OpKind::ReduceMean;
            else cop.kind = OpKind::Argmax;
            if (!in0_td || in0_td->shape.empty()) { err = name + " missing input"; return false; }
            if (cop.kind == OpKind::Argmax && cop.out_dtype != KIRI_DTYPE_I64) {
                err = "argmax output tensor must have dtype i64"; return false;
            }
            const int nd = static_cast<int>(in0_td->shape.size());
            int ax = static_cast<int>(od.attrs.get_int("axis", od.attrs.get_int("dim", -1)));
            if (ax < 0) ax += nd;
            if (ax < 0 || ax >= nd) { err = name + " axis out of range"; return false; }
            cop.axis = ax;
            cop.flag0 = od.attrs.get_bool("keepdim", od.attrs.get_bool("keepdims", false));
            cop.flag2 = (out_td->max_shape.size() == 1);
            cop.outer_size = 1;
            for (int i = 0; i < ax; ++i) cop.outer_size *= in0_td->shape[i];
            cop.in_axis_dim = in0_td->shape[ax];
            cop.inner_size = 1;
            for (int i = ax + 1; i < nd; ++i) cop.inner_size *= in0_td->shape[i];
        }
        else if (name == "log_softmax") {
            cop.kind = OpKind::LogSoftmax;
            if (!in0_td || in0_td->shape.empty()) { err = "log_softmax missing input"; return false; }
            int nd = static_cast<int>(in0_td->shape.size());
            int ax = static_cast<int>(od.attrs.get_int("axis", od.attrs.get_int("dim", -1)));
            if (ax < 0) ax += nd;
            if (ax < 0 || ax >= nd) { err = "log_softmax axis out of bounds"; return false; }
            cop.axis = ax;
            cop.outer_size = 1;
            for (int i = 0; i < ax; ++i) cop.outer_size *= in0_td->shape[i];
            cop.in_axis_dim = in0_td->shape[ax];
            cop.inner_size = 1;
            for (int i = ax + 1; i < nd; ++i) cop.inner_size *= in0_td->shape[i];
        }
        else if (name == "rel_shift") {
            cop.kind = OpKind::RelShift;
            if (!in0_td || in0_td->shape.size() < 2) {
                err = "rel_shift expects rank >= 2 [..., T, L_pos] input"; return false;
            }
            const int nd = static_cast<int>(in0_td->shape.size());
            cop.outer_size = 1;
            for (int i = 0; i < nd - 2; ++i) cop.outer_size *= in0_td->shape[i];
            cop.T_q = static_cast<int>(in0_td->shape[nd - 2]);
            cop.L_in = static_cast<int>(in0_td->shape[nd - 1]);
            if (od.attrs.find("out_len")) {
                cop.flag1 = true;
                cop.max_out_t = od.attrs.get_int("out_len", cop.T_q);
                cop.L_out = static_cast<int>(cop.max_out_t);
            } else {
                cop.flag1 = false;
                cop.L_out = cop.T_q;
            }
            if (cop.L_out <= 0 || cop.L_out > cop.L_in) {
                err = "rel_shift out_len must be in [1, L_pos]"; return false;
            }
        }
        else if (name == "stft") {
            cop.kind = OpKind::Stft;
            if (!in0_td || (in0_td->shape.size() != 2 && in0_td->shape.size() != 1)) {
                err = "stft expects 2D [B, L] or 1D [L] input"; return false;
            }
            if (!optional_weight({"window"}, cop.w0)) return false;
            if (in0_td->shape.size() == 2) {
                cop.B = static_cast<int>(in0_td->shape[0]);
                cop.L_in = static_cast<int>(in0_td->shape[1]);
                cop.flag1 = false;
            } else {
                cop.B = 1;
                cop.L_in = static_cast<int>(in0_td->shape[0]);
                cop.flag1 = true;
            }
            cop.stft_n_fft = static_cast<int>(od.attrs.get_int("n_fft", 512));
            cop.stft_hop = static_cast<int>(od.attrs.get_int("hop_length", cop.stft_n_fft / 4));
            cop.stft_win = static_cast<int>(od.attrs.get_int("win_length", cop.stft_n_fft));
            cop.flag0 = od.attrs.get_bool("center", true);
            cop.flag2 = od.attrs.get_bool("normalized", false);
            if (!parse_padding(od.attrs.get_string("pad_mode", "reflect"), cop.pad_mode)) {
                err = "Invalid STFT pad_mode"; return false;
            }
            kiri::Str mode = od.attrs.get_string("mode", "power");
            if (mode == "complex") cop.stft_mode = 2;
            else if (mode == "mag" || mode == "magnitude") cop.stft_mode = 1;
            else cop.stft_mode = 0;

            if (cop.stft_hop <= 0 || cop.stft_n_fft <= 0 || cop.L_in > max_index - cop.stft_n_fft ||
                int64_t(cop.B) * cop.stft_n_fft > max_index / 2 ||
                cop.stft_n_fft / 2 + 1 > static_cast<int64_t>(cop.out_numel)) {
                err = "Invalid STFT length, hop or FFT size"; return false;
            }
            const int work_n = prepare_fft_plan(sess, cop);
            if (!work_n) {
                err = "stft invalid FFT size, window shape or win_length"; return false;
            }

            const int l_eff = cop.flag0 ? (cop.L_in + 2 * (cop.stft_n_fft / 2)) : cop.L_in;
            if (l_eff < cop.stft_n_fft) { err = "stft input length too short for n_fft"; return false; }
            cop.L_out = (l_eff - cop.stft_n_fft) / cop.stft_hop + 1;
            if (work_n > 1024) {
                uint64_t need = uint64_t(kSerialFft ? 1 : cop.B) * 2u * uint64_t(work_n) * sizeof(float);
                max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
            }
        }
        else if (name == "istft") {
            cop.kind = OpKind::Istft;
            if (!in0_td) { err = "istft missing input"; return false; }
            if (!optional_weight({"window"}, cop.w0)) return false;
            const bool is_mag_phase = (cop.num_inputs >= 2 && in1_td != nullptr);
            if (is_mag_phase && !is_float_dtype(in1_td->dtype)) { err = "Invalid phase dtype"; return false; }
            cop.flag2 = is_mag_phase;

            int n_bins = 0, n_frames = 0;
            if (!is_mag_phase) {
                if (in0_td->shape.size() == 4) {
                    cop.B = static_cast<int>(in0_td->shape[0]);
                    if (in0_td->shape[1] != 2) { err = "istft complex input dim 1 must be 2"; return false; }
                    n_bins = static_cast<int>(in0_td->shape[2]);
                    n_frames = static_cast<int>(in0_td->shape[3]);
                    cop.flag1 = false;
                } else if (in0_td->shape.size() == 3) {
                    cop.B = 1;
                    if (in0_td->shape[0] != 2) { err = "istft complex input dim 0 must be 2"; return false; }
                    n_bins = static_cast<int>(in0_td->shape[1]);
                    n_frames = static_cast<int>(in0_td->shape[2]);
                    cop.flag1 = true;
                } else {
                    err = "istft complex spec expects [B, 2, n_bins, n_frames] or [2, n_bins, n_frames]"; return false;
                }
            } else {
                if (in0_td->shape.size() == 3) {
                    cop.B = static_cast<int>(in0_td->shape[0]);
                    n_bins = static_cast<int>(in0_td->shape[1]);
                    n_frames = static_cast<int>(in0_td->shape[2]);
                    cop.flag1 = false;
                } else if (in0_td->shape.size() == 2) {
                    cop.B = 1;
                    n_bins = static_cast<int>(in0_td->shape[0]);
                    n_frames = static_cast<int>(in0_td->shape[1]);
                    cop.flag1 = true;
                } else {
                    err = "istft mag/phase expects [B, n_bins, n_frames] or [n_bins, n_frames]"; return false;
                }
            }
            if (n_bins <= 1 || n_bins - 1 > max_index / 2) { err = "Invalid ISTFT frequency bins"; return false; }
            const int default_n_fft = (n_bins - 1) * 2;
            cop.stft_n_fft = static_cast<int>(od.attrs.get_int("n_fft", default_n_fft));
            if (cop.stft_n_fft / 2 + 1 != n_bins) {
                err = "istft n_fft mismatch with input frequency bins"; return false;
            }
            cop.stft_hop = static_cast<int>(od.attrs.get_int("hop_length", cop.stft_n_fft / 4));
            cop.stft_win = static_cast<int>(od.attrs.get_int("win_length", cop.stft_n_fft));
            cop.flag0 = od.attrs.get_bool("center", true);
            cop.groups = od.attrs.get_bool("normalized", false) ? 1 : 0;
            cop.stft_length = static_cast<int>(od.attrs.get_int("length", -1));
            cop.L_in = n_frames;
            if (cop.stft_hop <= 0 || n_frames <= 0 || cop.stft_n_fft <= 0 ||
                int64_t(n_frames - 1) * cop.stft_hop > max_index - cop.stft_n_fft) {
                err = "istft invalid hop length or frame count"; return false;
            }

            const int work_n = prepare_fft_plan(sess, cop);
            if (!work_n) {
                err = "istft invalid FFT size, window shape or win_length"; return false;
            }

            const int full_len = cop.stft_n_fft + (n_frames - 1) * cop.stft_hop;
            cop.L_out = (cop.stft_length > 0)
                ? cop.stft_length
                : (cop.flag0 ? (full_len - 2 * (cop.stft_n_fft / 2)) : full_len);
            if (cop.L_out <= 0) { err = "istft produced non-positive output length"; return false; }

            // Reserve one overlap-add, window sum and FFT buffer per concurrent batch.
            uint64_t per_b_floats = 2u * uint64_t(full_len) + 2u * uint64_t(work_n);
            per_b_floats = (per_b_floats + 15u) & ~uint64_t(15u);
            const uint64_t slots = kSerialFft ? 1 : cop.B;
            if (per_b_floats > max_buffer_bytes() / sizeof(float) / slots) {
                err = "ISTFT scratch exceeds target address space"; return false;
            }
            uint64_t need = slots * per_b_floats * sizeof(float);
            max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
        }
        else if (name == "length_regulate" || name == "repeat_interleave") {
            cop.kind = OpKind::LengthRegulate;
            if (cop.num_inputs < 2 || !in0_td || !in1_td) {
                err = name + " requires 2 inputs [hidden, durations]"; return false;
            }
            if (in0_td->shape.size() == 3) {
                cop.B = static_cast<int>(in0_td->shape[0]);
                cop.T_q = static_cast<int>(in0_td->shape[1]);
                cop.D = static_cast<int>(in0_td->shape[2]);
                cop.flag1 = false;
                if (out_td->max_shape.size() != 3 || out_td->max_shape[0] != cop.B || out_td->max_shape[2] != cop.D) {
                    err = name + " output max_shape mismatch"; return false;
                }
                cop.max_out_t = out_td->max_shape[1];
            } else if (in0_td->shape.size() == 2) {
                cop.B = 1;
                cop.T_q = static_cast<int>(in0_td->shape[0]);
                cop.D = static_cast<int>(in0_td->shape[1]);
                cop.flag1 = true;
                if (out_td->max_shape.size() != 2 || out_td->max_shape[1] != cop.D) {
                    err = name + " output max_shape mismatch"; return false;
                }
                cop.max_out_t = out_td->max_shape[0];
            } else {
                err = name + " expects 3D [B, T_in, D] or 2D [T_in, D] hidden input"; return false;
            }
            if (const auto* cap = od.attrs.find("max_len"); cap && !cap->is_null()) {
                if (cap->as_int() < 0 || cap->as_int() > cop.max_out_t) {
                    err = "length_regulate max_len exceeds output capacity"; return false;
                }
                cop.max_out_t = cap->as_int();
                cop.flag2 = true;
                cop.flag0 = od.attrs.get_bool("pad_to_max_len", false);
            }
            sess.has_runtime_shape_ops = true;
            sess.shapes_dirty = true;
        }
        else if (name == "kv_cache_update") {
            cop.kind = OpKind::KvCacheUpdate;
            if (!in0_td || in0_td->shape.empty()) {
                err = "kv_cache_update missing input tensor"; return false;
            }
            if (in0_td->dtype != out_td->dtype) {
                err = "kv_cache_update input and output dtypes must match"; return false;
            }
            const int nd = static_cast<int>(in0_td->shape.size());
            if (static_cast<int>(out_td->max_shape.size()) != nd) {
                err = "kv_cache_update input and output ranks must match"; return false;
            }
            int ax = static_cast<int>(od.attrs.get_int("axis", 2));
            if (ax < 0) ax += nd;
            if (ax < 0 || ax >= nd) { err = "kv_cache_update axis out of bounds"; return false; }
            int64_t max_len = od.attrs.get_int("max_len", out_td->max_shape[static_cast<size_t>(ax)]);
            if (max_len <= 0 || max_len > out_td->max_shape[static_cast<size_t>(ax)]) {
                err = "kv_cache_update max_len must be in [1, out.max_shape[axis]]"; return false;
            }
            for (int d = 0; d < nd; ++d) {
                if (d != ax && in0_td->max_shape[static_cast<size_t>(d)] != out_td->max_shape[static_cast<size_t>(d)]) {
                    err = "kv_cache_update non-axis dimensions must match"; return false;
                }
            }
            cop.axis = ax;
            cop.max_out_t = max_len;
            cop.flag0 = od.attrs.get_bool("ring", false);
            cop.outer_size = 1;
            for (int i = 0; i < ax; ++i) cop.outer_size *= in0_td->max_shape[static_cast<size_t>(i)];
            cop.in_axis_dim = in0_td->max_shape[static_cast<size_t>(ax)];
            cop.inner_size = 1;
            for (int i = ax + 1; i < nd; ++i) cop.inner_size *= in0_td->max_shape[static_cast<size_t>(i)];

            KvCacheSlot slot;
            slot.name = od.attrs.get_string("slot", "kv_" + kiri::to_str(oi));
            slot.dtype = out_td->dtype;
            slot.axis = ax;
            slot.max_len = max_len;
            slot.cur_len = 0;
            slot.ring = cop.flag0;
            slot.capacity_bytes = static_cast<size_t>(cop.outer_size * max_len * cop.inner_size) * dtype_nbytes(out_td->dtype);
            cop.kv_slot_idx = static_cast<int>(sess.kv_cache_slots.size());
            sess.kv_by_tensor[cop.out_tensor_idx] = cop.kv_slot_idx;
            sess.kv_cache_slots.push_back(kiri::move_val(slot));
            sess.has_runtime_shape_ops = true;
            sess.shapes_dirty = true;
        }
        else {
            err = "Unsupported op '" + name + "' at index " + kiri::to_str(oi);
            return false;
        }

        if ((cop.kind == OpKind::TrellisLinear || cop.kind == OpKind::E8Linear) && cop.w3 && cop.w4) {
            if (cop.w4->shape.size() != 2 || cop.w3->shape.size() != 2 ||
                cop.w4->shape[0] <= 0 || cop.w4->shape[0] > max_index) {
                err = name + " LRQ u/v weights must be 2D with a valid rank"; return false;
            }
            cop.R = static_cast<int>(cop.w4->shape[0]);
            cop.flag1 = (cop.w3->dtype == KIRI_DTYPE_I8);
            cop.lrq_u_group_size = static_cast<int>(od.attrs.get_int("lrq_u_group_size", od.attrs.get_int("lrq_group_size", 0)));
            cop.group_size_2 = static_cast<int>(od.attrs.get_int("lrq_v_group_size", od.attrs.get_int("lrq_group_size", 0)));
            if (!valid_lrank(cop.w3, cop.w5, cop.N, cop.R, cop.lrq_u_group_size) ||
                !valid_lrank(cop.w4, cop.w6, cop.R, cop.K, cop.group_size_2)) {
                err = "Invalid LRQ factor or scale shape"; return false;
            }
            track_dense_weight(cop.w4, cop.K);
#if KIRI_EXEC_CBLAS
            // The quantized V projection shares the BLAS dequantization
            // buffer with the main projection, but has R output rows instead of N.
            if (cop.w6 && cop.M >= 16)
                plan.e8_chunk = max_val(plan.e8_chunk, uint64_t(min_val(256, cop.R)) * cop.K);
#endif
            uint64_t need = uint64_t(cop.M) * uint64_t(cop.R) * sizeof(float);
            if (cop.in_dtypes[0] != KIRI_DTYPE_F32) {
                need += uint64_t(cop.M) * uint64_t(cop.K) * sizeof(float);
            }
            max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
            if (cop.w6) reserve_quant(cop.M, cop.R, cop.K, group_count(cop.K, cop.group_size_2),
                                      cop.w4->dtype == KIRI_DTYPE_U8 && gemv_split(cop.M), false, false, false);
            if (cop.w5) reserve_quant(cop.M, cop.N, cop.R, group_count(cop.R, cop.lrq_u_group_size),
                                      cop.w3->dtype == KIRI_DTYPE_U8 ? cop.M : 0, false, false, false);
        }

        if (int64_t(cop.M) * cop.R > max_index || int64_t(cop.M) * cop.R2 > max_index ||
            (cop.kind != OpKind::Embedding && cop.kind != OpKind::E8Embedding && int64_t(cop.M) * cop.N > max_index)) {
            err = "Op #" + to_str(oi) + " (" + name + ") matrix size overflow";
            return false;
        }
        if (cop.kind == OpKind::Embedding || cop.kind == OpKind::E8Embedding) {
            if (!optional_weight({"row_map"}, cop.w_row_map)) return false;
            const Str part = od.attrs.get_string("zipf_part", "");
            if (name == "zipf_embedding" || cop.w_row_map || !part.empty()) {
                const auto* map = cop.w_row_map;
                if (!map || map->dtype != KIRI_DTYPE_I32 || map->shape.size() != 1 ||
                    map->shape[0] <= 0 || map->shape[0] > max_index || (part != "hot" && part != "cold")) {
                    err = "Zipf embedding requires an I32 row_map [V] and zipf_part hot or cold";
                    return false;
                }
                cop.zipf_cold = part == "cold";
                // Validate this partition once, including the INT_MIN complement.
                const auto* rows = reinterpret_cast<const int32_t*>(map->ptr);
                for (int64_t j = 0; j < map->shape[0]; ++j) {
                    const int32_t row = cop.zipf_cold ? ~rows[j] : rows[j];
                    if (row >= cop.N) {
                        err = "Zipf embedding row_map index exceeds partition size";
                        return false;
                    }
                }
            }
        }
        if (!validate_op_layout(cop)) {
            err = "Op #" + to_str(oi) + " (" + name + ") has an incompatible weight, bias or dtype";
            return false;
        }
        sess.ops.push_back(cop);
        // Check the maximum shapes even for symbolic graphs. The data-dependent
        // operators repeat this check at runtime after their lengths are known.
        if (!propagate_single_op_shape(sess, oi, err)) {
            if (err.empty()) err = "Op #" + to_str(oi) + " (" + name + ") shape mismatch";
            return false;
        }
    }

    if (sess.options.enable_fusion != 0) {
        if (!apply_runtime_fusion(sess, err)) return false;
        if (sess.fusion_stats.fused_horiz_linears) {
            for (const auto& op : sess.ops) {
                if (op.kind != OpKind::TrellisLinear || !op.horiz_count) continue;
                if (op.out_dtype != KIRI_DTYPE_F32)
                    plan.output = max_val(plan.output, uint64_t(op.M) * op.N);
                for (int h = 0; h < op.horiz_count; ++h) {
                    const auto* bias = sess.ops[op.horiz_ops[h]].w7;
                    if (bias && bias->dtype != KIRI_DTYPE_F32)
                        plan.bias = max_val(plan.bias, uint64_t(op.N));
                }
            }
        }
    } else {
        sess.fusion_stats = {};
        sess.fusion_stats.ops_before = static_cast<uint32_t>(sess.ops.size());
        sess.fusion_stats.ops_after = static_cast<uint32_t>(sess.ops.size());
    }

    if (sess.has_dynamic_dims) sess.shapes_dirty = true;
    if (max_scratch_bytes > max_buffer_bytes() - KIRI_ARENA_ALIGN ||
        max_dense_chunk_k > (max_buffer_bytes() - KIRI_ARENA_ALIGN) / sizeof(float) / KIRI_DENSE_CHUNK_N) {
        err = "Scratch exceeds target address space"; return false;
    }

    // Determine KV-cache materialize flags before backend compile (uses logical indices only).
    for (const auto& op : sess.ops) {
        if (op.kind == OpKind::Nop) continue;
        for (int i = 0; i < op.num_inputs; ++i) {
            const size_t idx = op.in_tensor_idx[i];
            const int slot_id = sess.kv_by_tensor[idx];
            if (slot_id >= 0) {
                auto& slot = sess.kv_cache_slots[static_cast<size_t>(slot_id)];
                if (op.kind != OpKind::Sdpa || (i != 1 && i != 2) ||
                    slot.axis != static_cast<int>(g.tensors[idx].max_shape.size()) - 2) {
                    slot.layout.materialize = true;
                }
            }
        }
    }

    if (paged && !plan_paged_kv(sess, err)) return false;

#if !defined(__wasm__) || KIRI_EXEC_WASM_SIMD128
    if (!sess.kv_cache_slots.empty() && g.output_ids.size() == 1 && g.input_ids.size() <= 2) {
        for (auto id : g.input_ids) {
            const size_t input = g.id_to_index.find(id)->second;
            if (can_batch_prompt(sess, input)) sess.prefill_input = input;
        }
    }
#endif
#if defined(KIRI_WITH_CUDA_EXECUTOR)
    if (sess.active_backend == KIRI_BACKEND_CUDA) {
        sess.backend = kiri::cuda::create_backend();
        if (!sess.backend || !sess.backend->compile(sess, sess.options, err)) {
            delete sess.backend;
            sess.backend = nullptr;
            sess.arena = nullptr;
            sess.arena_owned_by_backend = false;
            for (auto& slot : sess.kv_cache_slots) {
                slot.data = nullptr;
                slot.owned_by_backend = false;
            }
            if (sess.options.backend == KIRI_BACKEND_AUTO) {
                err.clear();
#if defined(KIRI_WITH_METAL_EXECUTOR)
                sess.active_backend = kiri::metal::is_available() ? KIRI_BACKEND_METAL : KIRI_BACKEND_CPU;
#else
                sess.active_backend = KIRI_BACKEND_CPU;
#endif
            } else {
                if (err.empty()) err = "Failed to initialize CUDA backend";
                return false;
            }
        } else {
            sess.fusion_stats.repacked_bytes += sess.backend->repacked_bytes();
        }
    }
#endif

#if defined(KIRI_WITH_METAL_EXECUTOR)
    if (!sess.backend && sess.active_backend == KIRI_BACKEND_METAL) {
        sess.backend = kiri::metal::create_backend();
        if (!sess.backend || !sess.backend->compile(sess, sess.options, err)) {
            delete sess.backend;
            sess.backend = nullptr;
            sess.arena = nullptr;
            sess.arena_owned_by_backend = false;
            for (auto& slot : sess.kv_cache_slots) {
                slot.data = nullptr;
                slot.owned_by_backend = false;
            }
            if (sess.options.backend == KIRI_BACKEND_AUTO) {
                err.clear();
                sess.active_backend = KIRI_BACKEND_CPU;
            } else {
                if (err.empty()) err = "Failed to initialize Metal backend";
                return false;
            }
        } else {
            sess.fusion_stats.repacked_bytes += sess.backend->repacked_bytes();
        }
    }
#endif

#if KIRI_EXEC_CBLAS
    // Only transform validated CPU convolutions. The generic panels above
    // are still needed for short dynamic shapes and the final temporal tile.
    if (!sess.backend && sess.options.enable_repack) {
        for (auto& op : sess.ops) {
            if ((op.kind != OpKind::Conv1d && op.kind != OpKind::ConvTranspose1d) ||
                op.in_dtypes[0] != KIRI_DTYPE_F32 || op.out_dtype != KIRI_DTYPE_F32 ||
                op.w0->dtype != KIRI_DTYPE_F32 || (op.w1 && op.w1->dtype != KIRI_DTYPE_F32)) continue;
            const uint64_t ci = op.C_in / op.groups, co = op.C_out / op.groups;
            if (op.kind == OpKind::Conv1d && op.K_w == 7 && op.stride_w == 1 &&
                op.pad_mode == PadMode::Zero && ci >= 16 && co >= 16 && op.L_out >= kSpecK7MinLane * op.dil_w) {
                op.spectral_idx = static_cast<int>(sess.spectral_conv_weights.size());
                sess.spectral_conv_weights.push_back(SpectralConv1dWeight{});
                if (!build_spectral_conv1d_k7(op, sess.spectral_conv_weights.back(), err)) return false;
                sess.fusion_stats.repacked_bytes += 32 * ci * op.C_out * sizeof(float);
                const int lanes = (op.L_out - 1) / op.dil_w;
                const int blocks = min_val(kSpecK7MaxBatch, lanes / kSpecK7OutBlock + 1);
                max_scratch_bytes = max_val<uint64_t>(max_scratch_bytes, 32 * (ci + co) * blocks * sizeof(float));
            } else if (op.kind == OpKind::ConvTranspose1d && op.K_w == 2LL * op.stride_w &&
                       op.stride_w >= 2 && op.dil_w == 1 && op.L_in >= 6 && op.output_pad_w <= op.pad_w &&
                       co * op.stride_w <= static_cast<uint64_t>(max_index)) {
                op.winograd_ct_idx = static_cast<int>(sess.winograd_ct_weights.size());
                sess.winograd_ct_weights.push_back(WinogradCt1dWeight{});
                if (!build_winograd_ct1d(op, sess.winograd_ct_weights.back(), err)) return false;
                sess.fusion_stats.repacked_bytes += 4 * ci * op.C_out * op.stride_w * sizeof(float);
                const uint64_t rows = ci + co * op.stride_w;
                max_scratch_bytes = max_val<uint64_t>(max_scratch_bytes, 4 * rows * kWinogradCtBatch * sizeof(float));
            }
        }
        if (max_scratch_bytes > max_buffer_bytes() - KIRI_ARENA_ALIGN) {
            err = "Convolution scratch exceeds target address space"; return false;
        }
    }
#endif
    if (!sess.backend && sess.options.enable_fusion != 0 && !sess.has_runtime_shape_ops) {
        if (!plan_cpu_temporal_chunks(sess, err)) return false;
    }

    if (!sess.arena) {
        sess.arena = static_cast<uint8_t*>(alloc_large_aligned(sess.arena_bytes, sess.arena_mmap_bytes));
        if (!sess.arena) { err = "Failed to allocate static arena"; return false; }
    }
    const bool device_only = sess.backend && !sess.backend->needs_cpu_workspace();
    for (auto& slot : sess.kv_cache_slots) {
        if (!device_only && !slot.data && !slot.pages.table) {
            slot.data = static_cast<uint8_t*>(alloc_large_aligned(slot.capacity_bytes, slot.mmap_bytes));
            if (!slot.data) { err = "Failed to allocate KV cache"; return false; }
        }
    }

    for (auto& op : sess.ops) {
        if (op.kind == OpKind::Nop) continue;
        for (int i = 0; i < op.num_inputs; ++i) {
            const size_t idx = op.in_tensor_idx[i];
            op.in_ptrs[i] = sess.arena + static_cast<size_t>(g.tensors[idx].arena_offset);
        }
        op.out_ptr = sess.arena + static_cast<size_t>(g.tensors[op.out_tensor_idx].arena_offset);
        if (op.kind == OpKind::FusedResidualRmsNorm) {
            op.aux_out_ptr = sess.arena + static_cast<size_t>(g.tensors[op.aux_out_tensor_idx].arena_offset);
        }
        for (int k = 0; k < op.horiz_count; ++k) {
            op.horiz_out_ptrs[k] = sess.arena + static_cast<size_t>(g.tensors[op.horiz_out_tidx[k]].arena_offset);
        }
    }
    // Keep arena bindings for host I/O. A fully device-resident plan has
    // its own KV storage, workspace and any invariant linear caches.
    if (device_only) return true;
    for (auto& slot : sess.licm_slots) {
        slot.x_copy = static_cast<uint8_t*>(alloc_aligned64(slot.max_x_bytes));
        slot.y_cache = static_cast<uint8_t*>(alloc_aligned64(slot.max_y_bytes));
        if (!slot.x_copy || !slot.y_cache) { err = "Failed to allocate LICM cache"; return false; }
    }

    sess.scratch_bytes = align_up(static_cast<size_t>(max_scratch_bytes));
    if (sess.scratch_bytes > 0) {
        sess.scratch = static_cast<float*>(alloc_aligned64(sess.scratch_bytes));
        if (!sess.scratch) {
            err = "Failed to allocate session scratch buffer";
            return false;
        }
    }

    if (max_dense_chunk_k > 0) {
        sess.w_chunk_bytes = align_up(static_cast<size_t>(KIRI_DENSE_CHUNK_N) * max_dense_chunk_k * sizeof(float));
        sess.w_chunk = static_cast<float*>(alloc_aligned64(sess.w_chunk_bytes));
        if (!sess.w_chunk) {
            err = "Failed to allocate dense weight chunk buffer";
            return false;
        }
    }

    if (max_e8_u8_scale_elems > 0) {
        sess.e8_u8_scale_scratch_bytes = align_up(max_e8_u8_scale_elems * sizeof(float));
        sess.e8_u8_scale_scratch = static_cast<float*>(alloc_aligned64(sess.e8_u8_scale_scratch_bytes));
        if (!sess.e8_u8_scale_scratch) {
            err = "Failed to allocate E8 uint8_row scale scratch buffer";
            return false;
        }
    }

    if (!kiri_cpu::prepare_scratch(sess.kernel_scratch, plan)) {
        err = "Failed to allocate CPU kernel scratch";
        return false;
    }

    return true;
}

// =========================================================================
// Helper: Dense Linear with Native F32 / F16 Activations
// =========================================================================

void run_dense_linear_typed(
    const uint8_t* x_ptr, KiriDType x_dt,
    const TensorView* w, const TensorView* b,
    uint8_t* y_ptr, KiriDType y_dt,
    int M, int N, int K,
    float* scratch, float* w_chunk
) {
    if (x_dt == KIRI_DTYPE_F32 && y_dt == KIRI_DTYPE_F32) {
        dense_linear_f32(
            reinterpret_cast<const float*>(x_ptr),
            w, b,
            reinterpret_cast<float*>(y_ptr),
            M, N, K, false, w_chunk
        );
        return;
    }
    const size_t mk = static_cast<size_t>(M) * K;
    const size_t mn = static_cast<size_t>(M) * N;
    const float* xf = nullptr;
    float* cur_scratch = scratch;
    if (x_dt == KIRI_DTYPE_F32) {
        xf = reinterpret_cast<const float*>(x_ptr);
    } else if (x_dt == KIRI_DTYPE_F16) {
        f16_to_f32_buf(reinterpret_cast<const uint16_t*>(x_ptr), cur_scratch, mk);
        xf = cur_scratch;
        cur_scratch += mk;
    } else {
        bf16_to_f32_buf(reinterpret_cast<const uint16_t*>(x_ptr), cur_scratch, mk);
        xf = cur_scratch;
        cur_scratch += mk;
    }

    float* yf = (y_dt == KIRI_DTYPE_F32) ? reinterpret_cast<float*>(y_ptr) : cur_scratch;
    dense_linear_f32(xf, w, b, yf, M, N, K, false, w_chunk);
    if (y_dt == KIRI_DTYPE_F16) {
        f32_to_f16_buf(yf, reinterpret_cast<uint16_t*>(y_ptr), mn);
    } else if (y_dt == KIRI_DTYPE_BF16) {
        uint16_t* dst = reinterpret_cast<uint16_t*>(y_ptr);
        for (size_t i = 0; i < mn; ++i) dst[i] = f32_to_bf16(yf[i]);
    }
}

// =========================================================================
// Op Execution (Strictly Zero Heap Allocations)
// =========================================================================

// ZipfMixedEmbedding clamps the token before looking up its signed row.
// A negative result belongs to the other partition and contributes zero.
inline int64_t embedding_row(const CompiledOp& op, int m) {
    const int64_t id = op.in_dtypes[0] == KIRI_DTYPE_I64
        ? reinterpret_cast<const int64_t*>(op.in_ptrs[0])[m]
        : reinterpret_cast<const int32_t*>(op.in_ptrs[0])[m];
    if (!op.w_row_map) return id;
    const int64_t token = max_val<int64_t>(0, min_val(id, op.w_row_map->shape[0] - 1));
    const int32_t entry = reinterpret_cast<const int32_t*>(op.w_row_map->ptr)[token];
    const int32_t row = op.zipf_cold ? ~entry : entry;
    if (row < 0 && !op.zipf_scatter) {
        const size_t bytes = size_t(op.K) * dtype_nbytes(op.out_dtype);
        mem_set(op.out_ptr + size_t(m) * bytes, 0, bytes);
    }
    return row;
}

inline void apply_fused_epilogue(const CompiledOp& op) {
    if (op.fused_act == ActKind::None && !op.fused_residual) return;
    const size_t n = op.out_numel;
    const KiriDType ydt = op.out_dtype;
    const ActKind act = op.fused_act;
    const bool do_res = op.fused_residual;
    const float alpha = op.fused_residual_alpha;
    const uint8_t* res_ptr = do_res ? op.in_ptrs[1] : nullptr;
    const KiriDType rdt = do_res ? op.in_dtypes[1] : KIRI_DTYPE_F32;

    size_t i = 0;
#if KIRI_EXEC_WASM_SIMD128
    if (act == ActKind::None && ydt == KIRI_DTYPE_F32 && rdt == KIRI_DTYPE_F32) {
        auto* y = reinterpret_cast<float*>(op.out_ptr);
        const auto* r = reinterpret_cast<const float*>(res_ptr);
        for (; i < n; ++i) y[i] = r[i] + alpha * y[i];
        return;
    }
    if (is_float_dtype(ydt) && is_float_dtype(rdt)) {
        const v128_t scale = wasm_f32x4_splat(alpha);
        for (; i + 4 <= n; i += 4) {
            v128_t v = apply_act4_wasm(read_float4_wasm(op.out_ptr, ydt, i), act);
            if (do_res) v = wasm_f32x4_add(read_float4_wasm(res_ptr, rdt, i), wasm_f32x4_mul(scale, v));
            write_float4_wasm(op.out_ptr, ydt, i, v);
        }
    }
#endif
    if (ydt == KIRI_DTYPE_F32 && (!do_res || rdt == KIRI_DTYPE_F32)) {
        float* y = reinterpret_cast<float*>(op.out_ptr);
        const float* r = do_res ? reinterpret_cast<const float*>(res_ptr) : nullptr;
        for (; i < n; ++i) {
            float v = y[i];
            if (act != ActKind::None) v = apply_act(v, act);
            if (do_res) v = r[i] + alpha * v;
            y[i] = v;
        }
        return;
    }

    for (; i < n; ++i) {
        float v = read_act_f32(op.out_ptr, ydt, i);
        if (act != ActKind::None) v = apply_act(v, act);
        if (do_res) v = read_act_f32(res_ptr, rdt, i) + alpha * v;
        write_act_f32(op.out_ptr, ydt, i, v);
    }
}

// E8 row-quantized scales must be expanded for both ordinary execution and
// the SIMD prompt kernel. The scale matrix and row vector are validated at load.
static const void* linear_scales(KiriSession& sess, const CompiledOp& op, int& dtype) {
    dtype = static_cast<int>(op.w1->dtype);
    if (op.w1->dtype != KIRI_DTYPE_U8 || !op.w_scale_row) return op.w1->ptr;
    const size_t groups = static_cast<size_t>(op.w1->shape[1]);
    for (int r = 0; r < op.N; ++r) {
        const float scale = read_weight_f32(op.w_scale_row->ptr, op.w_scale_row->dtype, r) * (1.0f / 255.0f);
        const size_t base = static_cast<size_t>(r) * groups;
        for (size_t g = 0; g < groups; ++g)
            sess.e8_u8_scale_scratch[base + g] = scale * static_cast<float>(op.w1->ptr[base + g]);
    }
    dtype = KIRI_DTYPE_F32;
    return sess.e8_u8_scale_scratch;
}

static int add_low_rank_correction(KiriSession& sess, const CompiledOp& op) {
    if (!op.w3 || !op.w4 || op.R <= 0) return KIRI_OK;
    int rc = KIRI_OK;
    float* h = sess.scratch;
    const float* x_f32 = nullptr;
    if (op.in_dtypes[0] == KIRI_DTYPE_F32) {
        x_f32 = reinterpret_cast<const float*>(op.in_ptrs[0]);
    } else {
        float* x_buf = sess.scratch + static_cast<size_t>(op.M) * op.R;
        unpack_float16(op.in_dtypes[0], reinterpret_cast<const uint16_t*>(op.in_ptrs[0]),
                       x_buf, static_cast<size_t>(op.M) * op.K);
        x_f32 = x_buf;
    }

    if (op.w4->dtype == KIRI_DTYPE_I8 && op.w6) {
        rc = kiri_cpu_w8_linear(
            op.M, op.R, op.K,
            x_f32, KIRI_DTYPE_F32,
            reinterpret_cast<const int8_t*>(op.w4->ptr),
            op.w6->ptr, static_cast<int>(op.w6->dtype),
            nullptr, KIRI_DT_NONE,
            nullptr, KIRI_DT_NONE,
            h, op.group_size_2, 1
        );
    } else if (op.w4->dtype == KIRI_DTYPE_U8 && op.w6) {
        rc = kiri_cpu_w4_linear(
            op.M, op.R, op.K,
            x_f32, KIRI_DTYPE_F32,
            op.w4->ptr,
            op.w6->ptr, static_cast<int>(op.w6->dtype),
            nullptr, KIRI_DT_NONE,
            nullptr, KIRI_DT_NONE,
            h, op.group_size_2, 1
        );
    } else {
        dense_linear_f32(x_f32, op.w4, nullptr, h, op.M, op.R, op.K, false, sess.w_chunk);
        rc = 0;
    }
    if (rc != 0) return rc;

    int u_is_int8 = op.flag1 ? 1 : 0;
    const void* us_ptr = op.w5 ? op.w5->ptr : nullptr;
    int us_dtype = op.w5 ? static_cast<int>(op.w5->dtype) : static_cast<int>(op.w3->dtype);
    rc = kiri_cpu_lrq_u_add(
        op.M, op.N, op.R,
        h, KIRI_DTYPE_F32,
        op.w3->ptr, u_is_int8,
        us_ptr, us_dtype,
        op.out_ptr, static_cast<int>(op.out_dtype),
        op.lrq_u_group_size
    );
    return rc;
}

int execute_op(KiriSession& sess, CompiledOp& op, [[maybe_unused]] bool prompt = false) {
    // Empty slices and zero-duration expansions have no elements to write.
    // Only these two operations determine their output length during execution.
    if (!op.out_numel && op.kind != OpKind::KvCacheUpdate && op.kind != OpKind::LengthRegulate) return KIRI_OK;
#if KIRI_EXEC_WASM_SIMD128
    if (prompt && op.M > 1 && (op.kind == OpKind::W4Linear || op.kind == OpKind::W8Linear ||
                               op.kind == OpKind::E8Linear)) {
        const bool w4 = op.kind == OpKind::W4Linear, e8 = op.kind == OpKind::E8Linear;
        const int g = e8 ? kiri_cpu::wasm_prefill_e8_group(op.K, op.group_blocks)
                         : kiri_cpu::wasm_prefill_group(w4, op.K, op.group_size);
        kiri_cpu::WasmPrefillE8 params{op.k_level, nullptr, op.block_size};
        if (e8 && op.w2 && !op.flag0) params.signs = reinterpret_cast<const int8_t*>(op.w2->ptr);
        auto run = [&](const CompiledOp& part, int n, uint8_t* dst, bool reuse) {
            const auto* bias = e8 ? part.w7 : part.w3;
            int scale_dtype;
            const void* scales = linear_scales(sess, part, scale_dtype);
            return kiri_cpu::wasm_prefill_linear(w4, op.M, n, op.K, op.in_ptrs[0], op.in_dtypes[0],
                part.w0->ptr, scales, scale_dtype, bias ? bias->ptr : nullptr,
                bias ? int(bias->dtype) : KIRI_DT_NONE, dst, g, reuse, e8 ? &params : nullptr);
        };
        if (op.horiz_count) {
            for (int i = 0; i < op.horiz_count; ++i) {
                int rc = run(sess.ops[op.horiz_ops[i]], op.horiz_N[i], op.horiz_out_ptrs[i], i != 0);
                if (rc != KIRI_OK) return rc;
            }
        } else {
            int rc = run(op, op.N, op.out_ptr, false);
            if (rc != KIRI_OK) return rc;
            apply_fused_epilogue(op);
        }
        return KIRI_OK;
    }
#endif
    if (op.horiz_count > 0 && op.kind != OpKind::TrellisLinear) {
        kiri_cpu::LinearWeights slices[3];
        for (int i = 0; i < op.horiz_count; ++i) {
            const auto& part = sess.ops[op.horiz_ops[i]];
            slices[i] = {part.w0->ptr, part.w1->ptr};
        }
        return kiri_cpu::horizontal_linear(
            op.kind == OpKind::W4Linear, op.M, op.K, op.group_size,
            op.in_ptrs[0], static_cast<int>(op.in_dtypes[0]), static_cast<int>(op.w1->dtype),
            op.horiz_count, op.horiz_N, slices, op.horiz_out_ptrs);
    }
    switch (op.kind) {
        case OpKind::Linear: {
            run_dense_linear_typed(
                op.in_ptrs[0], op.in_dtypes[0],
                op.w0, op.w1,
                op.out_ptr, op.out_dtype,
                op.M, op.N, op.K,
                sess.scratch, sess.w_chunk
            );
            apply_fused_epilogue(op);
            return KIRI_OK;
        }

        case OpKind::E8Linear: {
            const void* bias_ptr = op.w7 ? op.w7->ptr : nullptr;
            int b_dtype = op.w7 ? static_cast<int>(op.w7->dtype) : KIRI_DT_NONE;

            // Direct native F32 or F16 dispatch when input and output dtypes match
            const bool direct_dt = (op.in_dtypes[0] == op.out_dtype) &&
                                   is_float_dtype(op.in_dtypes[0]);
            const void* x_in = op.in_ptrs[0];
            void* y_out = op.out_ptr;
            int exec_dt = static_cast<int>(op.in_dtypes[0]);

            if (!direct_dt) {
                const size_t mk = static_cast<size_t>(op.M) * op.K;
                float* xf = sess.scratch;
                if (op.in_dtypes[0] == KIRI_DTYPE_F32) {
                    x_in = op.in_ptrs[0];
                } else {
                    unpack_float16(op.in_dtypes[0], reinterpret_cast<const uint16_t*>(op.in_ptrs[0]), xf, mk);
                    x_in = xf;
                }
                y_out = (op.out_dtype == KIRI_DTYPE_F32) ? static_cast<void*>(op.out_ptr)
                                                        : static_cast<void*>(sess.scratch + mk);
                exec_dt = KIRI_DTYPE_F32;
            }

            int sc_dtype;
            const void* sc_ptr = linear_scales(sess, op, sc_dtype);

            int rc = 0;
            if (op.w2 != nullptr && !op.flag0) {
                rc = kiri_cpu_fwht_e8_linear(
                    op.M, op.N, op.K,
                    x_in, exec_dt,
                    reinterpret_cast<const int8_t*>(op.w2->ptr), op.block_size,
                    op.w0->ptr,
                    sc_ptr, sc_dtype,
                    bias_ptr, b_dtype,
                    y_out,
                    op.k_level, op.group_blocks
                );
            } else {
                rc = kiri_cpu_e8_linear(
                    op.M, op.N, op.K,
                    x_in, exec_dt,
                    op.w0->ptr,
                    sc_ptr, sc_dtype,
                    bias_ptr, b_dtype,
                    y_out,
                    op.k_level, op.group_blocks
                );
            }
            if (rc != 0) return rc;

            if (!direct_dt && op.out_dtype != KIRI_DTYPE_F32) {
                pack_float16(op.out_dtype, static_cast<const float*>(y_out),
                               reinterpret_cast<uint16_t*>(op.out_ptr),
                               static_cast<size_t>(op.M) * op.N);
            }

            // Optional LRQ residual branch: y += (x @ V^T) @ U^T
            rc = add_low_rank_correction(sess, op);
            if (rc != KIRI_OK) return rc;
            apply_fused_epilogue(op);
            return KIRI_OK;
        }

        case OpKind::TrellisLinear: {
            const int count = op.horiz_count ? op.horiz_count : 1;
            kiri_cpu::TrellisWeights slices[3];
            for (int i = 0; i < count; ++i) {
                const auto& part = i ? sess.ops[op.horiz_ops[i]] : op;
                const auto* row = part.w_scale_row;
                const auto* bias = part.w7;
                slices[i] = {part.w0->ptr, part.w1->ptr, row ? row->ptr : nullptr,
                             row ? int(row->dtype) : KIRI_DT_NONE, bias ? bias->ptr : nullptr,
                             bias ? int(bias->dtype) : KIRI_DT_NONE};
            }
            const auto* signs = op.w2 && !op.flag0 ? reinterpret_cast<const int8_t*>(op.w2->ptr) : nullptr;
            int rc = kiri_cpu::horizontal_trellis(
                op.M, op.K, op.in_ptrs[0], op.in_dtypes[0], op.out_dtype, op.w1->dtype,
                op.trellis_L, op.trellis_k_bits, op.trellis_tile_n, op.group_size,
                op.trellis_codebook, op.trellis_seed, count,
                op.horiz_count ? op.horiz_N : &op.N, slices,
                op.horiz_count ? op.horiz_out_ptrs : &op.out_ptr, signs, op.block_size);
            if (rc != KIRI_OK || op.horiz_count) return rc;
            rc = add_low_rank_correction(sess, op);
            if (rc != KIRI_OK) return rc;

            // Sparse outlier weights apply to the original, unrotated input.
            if (op.w_sp_row_ptr) {
                const auto* rp = reinterpret_cast<const int32_t*>(op.w_sp_row_ptr->ptr);
                const auto* ci = op.w_sp_col_idx->ptr;
                for (int m = 0; m < op.M; ++m) {
                    for (int r = 0; r < op.N; ++r) {
                        if (rp[r] == rp[r + 1]) continue;
                        const size_t out = size_t(m) * op.N + r;
                        float acc = read_act_f32(op.out_ptr, op.out_dtype, out);
                        for (int32_t j = rp[r]; j < rp[r + 1]; ++j) {
                            const int col = op.w_sp_col_idx->dtype == KIRI_DTYPE_U16
                                ? reinterpret_cast<const uint16_t*>(ci)[j] : reinterpret_cast<const int32_t*>(ci)[j];
                            acc += read_weight_f32(op.w_sp_vals->ptr, op.w_sp_vals->dtype, j) *
                                   read_act_f32(op.in_ptrs[0], op.in_dtypes[0], size_t(m) * op.K + col);
                        }
                        write_act_f32(op.out_ptr, op.out_dtype, out, acc);
                    }
                }
            }

            apply_fused_epilogue(op);
            return KIRI_OK;
        }

        case OpKind::Nop:
            return KIRI_OK;

        case OpKind::FusedSwiglu: {
            const size_t n = op.out_numel;
            const KiriDType dt = op.out_dtype;
            const size_t bytes = dtype_nbytes(dt);
            auto run = [&](int s, int e) {
                const size_t off = size_t(s) * bytes;
                const uint8_t* g = op.in_ptrs[0] + off;
                sigmoid_gate(g, g, op.in_ptrs[1] + off, op.out_ptr + off, e - s, dt, dt);
            };
            if (n >= 16384 && n <= static_cast<size_t>(kiri::max_int())) {
                kiri_parallel_for(static_cast<int>(n), 4096, run);
            } else {
                run(0, static_cast<int>(n));
            }
            return KIRI_OK;
        }

        case OpKind::FusedResidualRmsNorm: {
            const int D = op.K;
            const double inv_d = 1.0 / static_cast<double>(D);
            const float eps = op.f0;
            const KiriDType dt = op.out_dtype;
            auto run_rows = [&](int m0, int m1) {
                if (dt == KIRI_DTYPE_F32) {
                    const float* a = reinterpret_cast<const float*>(op.in_ptrs[0]);
                    const float* b = reinterpret_cast<const float*>(op.in_ptrs[1]);
                    float* sum_out = reinterpret_cast<float*>(op.aux_out_ptr);
                    float* y = reinterpret_cast<float*>(op.out_ptr);
                    for (int m = m0; m < m1; ++m) {
                        const size_t off = static_cast<size_t>(m) * static_cast<size_t>(D);
                        const float* am = a + off;
                        const float* bm = b + off;
                        float* sm = sum_out + off;
                        float* ym = y + off;
#if !defined(__wasm__)
                        if (kiri_cpu::try_rms_f32(am, bm, sm, ym, D, eps, op.w0 ? op.w0->ptr : nullptr,
                                                 op.w0 ? op.w0->dtype : KIRI_DTYPE_F32)) continue;
#endif
                        double sq = 0.0;
                        for (int i = 0; i < D; ++i) {
                            const float s = am[i] + bm[i];
                            sm[i] = s;
                            sq += static_cast<double>(s) * static_cast<double>(s);
                        }
                        const float inv_rms = 1.0f / kiri::math::sqrt(static_cast<float>(sq * inv_d) + eps);
                        write_normalized_f32<false>(sm, ym, D, 0.f, inv_rms, op.w0, nullptr);
                    }
                } else {
                    for (int m = m0; m < m1; ++m) {
                        const size_t base = static_cast<size_t>(m) * static_cast<size_t>(D);
                        double sq = 0.0;
                        int i = 0;
#if KIRI_EXEC_WASM_SIMD128
                        // The RMS reduction uses the unrounded F32 residual.
                        // The affine output then reads the stored FP16/BF16 sum.
                        for (; i + 4 <= D; i += 4) {
                            const v128_t v = wasm_f32x4_add(read_float4_wasm(op.in_ptrs[0], dt, base + i),
                                                            read_float4_wasm(op.in_ptrs[1], dt, base + i));
                            write_float4_wasm(op.aux_out_ptr, dt, base + i, v);
                            const v128_t a = wasm_f64x2_promote_low_f32x4(v);
                            const v128_t b = wasm_f64x2_promote_low_f32x4(wasm_i32x4_shuffle(v, v, 2, 3, 2, 3));
                            const v128_t aa = wasm_f64x2_mul(a, a), bb = wasm_f64x2_mul(b, b);
                            sq += wasm_f64x2_extract_lane(aa, 0);
                            sq += wasm_f64x2_extract_lane(aa, 1);
                            sq += wasm_f64x2_extract_lane(bb, 0);
                            sq += wasm_f64x2_extract_lane(bb, 1);
                        }
#endif
                        for (; i < D; ++i) {
                            const float s = read_act_f32(op.in_ptrs[0], dt, base + i) + read_act_f32(op.in_ptrs[1], dt, base + i);
                            write_act_f32(op.aux_out_ptr, dt, base + i, s);
                            sq += static_cast<double>(s) * static_cast<double>(s);
                        }
                        const float inv_rms = 1.0f / kiri::math::sqrt(static_cast<float>(sq * inv_d) + eps);
                        i = 0;
#if KIRI_EXEC_WASM_SIMD128
                        const v128_t inv = wasm_f32x4_splat(inv_rms);
                        for (; i + 4 <= D; i += 4) {
                            const v128_t v = read_float4_wasm(op.aux_out_ptr, dt, base + i);
                            write_float4_wasm(op.out_ptr, dt, base + i, normalized4_wasm(v, inv, i, op.w0, nullptr));
                        }
#endif
                        for (; i < D; ++i) {
                            float v = read_act_f32(op.aux_out_ptr, dt, base + i) * inv_rms;
                            if (op.w0) v *= read_weight_f32(op.w0->ptr, op.w0->dtype, static_cast<size_t>(i));
                            write_act_f32(op.out_ptr, dt, base + i, v);
                        }
                    }
                }
            };
            if (op.M >= 8 && static_cast<size_t>(op.M) * D >= 4096) {
                kiri_parallel_for(op.M, 4, run_rows);
            } else {
                run_rows(0, op.M);
            }
            return KIRI_OK;
        }

        case OpKind::W4Linear: {
            const void* z_ptr = op.w2 ? op.w2->ptr : nullptr;
            int z_dtype = op.w2 ? static_cast<int>(op.w2->dtype) : KIRI_DT_NONE;
            const void* b_ptr = op.w3 ? op.w3->ptr : nullptr;
            int b_dtype = op.w3 ? static_cast<int>(op.w3->dtype) : KIRI_DT_NONE;
            int rc = kiri_cpu_w4_linear(
                op.M, op.N, op.K,
                op.in_ptrs[0], static_cast<int>(op.in_dtypes[0]),
                op.w0->ptr,
                op.w1->ptr, static_cast<int>(op.w1->dtype),
                z_ptr, z_dtype,
                b_ptr, b_dtype,
                op.out_ptr,
                op.group_size, op.flag0 ? 1 : 0
            );
            if (rc != 0) return rc;
            apply_fused_epilogue(op);
            return KIRI_OK;
        }

        case OpKind::W8Linear: {
            int rc = kiri_cpu_w8_linear(
                op.M, op.N, op.K,
                op.in_ptrs[0], static_cast<int>(op.in_dtypes[0]),
                reinterpret_cast<const int8_t*>(op.w0->ptr),
                op.w1->ptr, static_cast<int>(op.w1->dtype),
                op.w2 ? op.w2->ptr : nullptr, op.w2 ? static_cast<int>(op.w2->dtype) : KIRI_DT_NONE,
                op.w3 ? op.w3->ptr : nullptr, op.w3 ? static_cast<int>(op.w3->dtype) : KIRI_DT_NONE,
                op.out_ptr, op.group_size, op.flag0 ? 1 : 0
            );
            if (rc != 0) return rc;
            apply_fused_epilogue(op);
            return KIRI_OK;
        }

        case OpKind::SharedFwht: {
            // A widened transform can use the result buffer for both the
            // conversion and the in-place butterflies, including any tail.
            const void* src = op.in_ptrs[0];
            if (op.in_dtypes[0] != op.out_dtype) {
                unpack_float16(op.in_dtypes[0], reinterpret_cast<const uint16_t*>(src),
                               reinterpret_cast<float*>(op.out_ptr), op.in_numels[0]);
                src = op.out_ptr;
            }
            int rc = kiri_cpu_fwht_block(
                src,
                reinterpret_cast<const int8_t*>(op.w0->ptr),
                op.out_ptr,
                op.M, op.K, op.K, op.n_head,
                op.block_size, op.flag0 ? 1 : 0, static_cast<int>(op.out_dtype)
            );
            if (rc != 0) return rc;
            if (op.n_head < op.K && src != op.out_ptr) {
                const size_t elem_sz = dtype_nbytes(op.out_dtype);
                const size_t tail = static_cast<size_t>(op.K - op.n_head) * elem_sz;
                const size_t row_bytes = static_cast<size_t>(op.K) * elem_sz;
                const size_t head_bytes = static_cast<size_t>(op.n_head) * elem_sz;
                for (int m = 0; m < op.M; ++m) {
                    kiri::mem_copy(op.out_ptr + static_cast<size_t>(m) * row_bytes + head_bytes,
                                op.in_ptrs[0] + static_cast<size_t>(m) * row_bytes + head_bytes, tail);
                }
            }
            return KIRI_OK;
        }

        case OpKind::SharedBasisLinear: {
            float* cur = sess.scratch;
            const float* xf = nullptr;
            if (op.in_dtypes[0] == KIRI_DTYPE_F32) {
                xf = reinterpret_cast<const float*>(op.in_ptrs[0]);
            } else {
                const size_t mk = static_cast<size_t>(op.M) * op.K;
                unpack_float16(op.in_dtypes[0], reinterpret_cast<const uint16_t*>(op.in_ptrs[0]), cur, mk);
                xf = cur;
                cur += mk;
            }
            float* tmp = cur;
            cur += static_cast<size_t>(op.M) * op.R;
            float* yf = (op.out_dtype == KIRI_DTYPE_F32) ? reinterpret_cast<float*>(op.out_ptr) : cur;
            dense_linear_f32(xf, op.w0, nullptr, tmp, op.M, op.R, op.K, false, sess.w_chunk);
            dense_linear_f32(tmp, op.w1, op.w2, yf, op.M, op.N, op.R, false, sess.w_chunk);
            if (op.out_dtype != KIRI_DTYPE_F32) {
                pack_float16(op.out_dtype, yf, reinterpret_cast<uint16_t*>(op.out_ptr), static_cast<size_t>(op.M) * op.N);
            }
            return KIRI_OK;
        }

        case OpKind::AffineBypassFfn: {
            float* cur = sess.scratch;
            const float* x = nullptr;
            if (op.in_dtypes[0] == KIRI_DTYPE_F32) {
                x = reinterpret_cast<const float*>(op.in_ptrs[0]);
            } else {
                const size_t mk = static_cast<size_t>(op.M) * op.K;
                unpack_float16(op.in_dtypes[0], reinterpret_cast<const uint16_t*>(op.in_ptrs[0]), cur, mk);
                x = cur;
                cur += mk;
            }
            const size_t out_n = static_cast<size_t>(op.M) * static_cast<size_t>(op.N);
            float* y = (op.out_dtype == KIRI_DTYPE_F32) ? reinterpret_cast<float*>(op.out_ptr) : cur;
            if (op.out_dtype != KIRI_DTYPE_F32) cur += out_n;

            if (op.w0 && op.w1) {
                float* tmp = cur;
                dense_linear_f32(x, op.w0, nullptr, tmp, op.M, op.R, op.K, false, sess.w_chunk);
                dense_linear_f32(tmp, op.w1, op.w2, y, op.M, op.N, op.R, false, sess.w_chunk);
            } else if (op.w1) {
                dense_linear_f32(x, op.w1, op.w2, y, op.M, op.N, op.K, false, sess.w_chunk);
            } else if (op.w2) {
                for (int m = 0; m < op.M; ++m) {
                    float* ym = y + static_cast<size_t>(m) * op.N;
                    for (int n = 0; n < op.N; ++n) {
                        ym[n] = read_weight_f32(op.w2->ptr, op.w2->dtype, static_cast<size_t>(n));
                    }
                }
            } else {
                kiri::mem_set(y, 0, out_n * sizeof(float));
            }

            if (op.flag1) {
                const size_t mh = static_cast<size_t>(op.M) * static_cast<size_t>(op.R2);
                float* h0 = cur;
                if (op.w7) {
                    float* h1 = cur + mh;
                    dense_linear_f32(x, op.w7, nullptr, h0, op.M, op.R2, op.K, false, sess.w_chunk);
                    dense_linear_f32(x, op.w3, op.w5, h1, op.M, op.R2, op.K, false, sess.w_chunk);
                    for (size_t i = 0; i < mh; ++i) {
                        h0[i] = apply_act(h0[i], op.act) * h1[i];
                    }
                } else {
                    dense_linear_f32(x, op.w3, op.w5, h0, op.M, op.R2, op.K, false, sess.w_chunk);
                    for (size_t i = 0; i < mh; ++i) {
                        h0[i] = apply_act(h0[i], op.act);
                    }
                }
                dense_linear_f32(h0, op.w4, op.w6, y, op.M, op.N, op.R2, true, sess.w_chunk);
            }

            if (op.flag0 && op.K == op.N) {
                for (size_t i = 0; i < out_n; ++i) y[i] += x[i];
            }
            if (op.out_dtype != KIRI_DTYPE_F32) {
                pack_float16(op.out_dtype, y, reinterpret_cast<uint16_t*>(op.out_ptr), out_n);
            }
            return KIRI_OK;
        }

        case OpKind::LicmLinear: {
            const size_t cur_x_bytes = op.in_numels[0] * dtype_nbytes(op.in_dtypes[0]);
            const size_t cur_y_bytes = op.out_numel * dtype_nbytes(op.out_dtype);
            LicmSlot& slot = sess.licm_slots[static_cast<size_t>(op.licm_idx)];
            if (slot.valid && slot.valid_x_bytes == cur_x_bytes &&
                kiri::mem_cmp(op.in_ptrs[0], slot.x_copy, cur_x_bytes) == 0) {
                kiri::mem_copy(op.out_ptr, slot.y_cache, cur_y_bytes);
                return KIRI_OK;
            }
            run_dense_linear_typed(
                op.in_ptrs[0], op.in_dtypes[0],
                op.w0, op.w1,
                slot.y_cache, op.out_dtype,
                op.M, op.N, op.K,
                sess.scratch, sess.w_chunk
            );
            kiri::mem_copy(slot.x_copy, op.in_ptrs[0], cur_x_bytes);
            slot.valid_x_bytes = cur_x_bytes;
            slot.valid = true;
            kiri::mem_copy(op.out_ptr, slot.y_cache, cur_y_bytes);
            return KIRI_OK;
        }

        case OpKind::Matmul: {
            const int M = op.M;
            const int N = op.N;
            const int K = op.K;
            if (!K) {
                mem_set(op.out_ptr, 0, op.out_numel * dtype_nbytes(op.out_dtype));
                return KIRI_OK;
            }
            const bool ta = op.flag1;
            const bool tb = op.flag0;
            const int lda = ta ? M : K;
            const int ldb = tb ? K : N;
            const float alpha = op.f0;
            const int64_t bcnt = op.batch_count;
            const int bnd = op.batch_ndim;
            const size_t out_mat = static_cast<size_t>(M) * N;
            const size_t a_mat = static_cast<size_t>(M) * K;
            const size_t b_mat = static_cast<size_t>(K) * N;

            const bool all_f32 = (op.in_dtypes[0] == KIRI_DTYPE_F32 &&
                                  op.in_dtypes[1] == KIRI_DTYPE_F32 &&
                                  op.out_dtype    == KIRI_DTYPE_F32);
            if (all_f32) {
                const float* A = reinterpret_cast<const float*>(op.in_ptrs[0]);
                const float* B = reinterpret_cast<const float*>(op.in_ptrs[1]);
                float* C = reinterpret_cast<float*>(op.out_ptr);
                auto run_batch = [&](int b0, int b1) {
                    for (int b = b0; b < b1; ++b) {
                        size_t rem = static_cast<size_t>(b);
                        size_t oa = 0, ob = 0;
                        for (int d = 0; d < bnd; ++d) {
                            size_t c = rem / static_cast<size_t>(op.batch_out_strides[d]);
                            rem %= static_cast<size_t>(op.batch_out_strides[d]);
                            oa += c * static_cast<size_t>(op.batch_strides_a[d]);
                            ob += c * static_cast<size_t>(op.batch_strides_b[d]);
                        }
                        sgemm_rowmajor(ta, tb, M, N, K, alpha,
                                       A + oa, lda, B + ob, ldb,
                                       0.0f, C + static_cast<size_t>(b) * out_mat, N);
                    }
                };
                // The native NN kernel is serial within each matrix. Share
                // independent batches even when one matrix is large.
                if (bcnt >= 4 && ((!KIRI_EXEC_CBLAS && !ta && !tb) || static_cast<size_t>(M) * N * K <= 262144)) {
                    kiri_parallel_for(static_cast<int>(bcnt), 1, run_batch);
                } else {
                    run_batch(0, static_cast<int>(bcnt));
                }
            } else {
                float* buf_a = sess.scratch;
                float* buf_b = buf_a + a_mat;
                float* buf_c = buf_b + b_mat;
                for (int64_t b = 0; b < bcnt; ++b) {
                    size_t rem = static_cast<size_t>(b);
                    size_t oa = 0, ob = 0;
                    for (int d = 0; d < bnd; ++d) {
                        size_t c = rem / static_cast<size_t>(op.batch_out_strides[d]);
                        rem %= static_cast<size_t>(op.batch_out_strides[d]);
                        oa += c * static_cast<size_t>(op.batch_strides_a[d]);
                        ob += c * static_cast<size_t>(op.batch_strides_b[d]);
                    }
                    const float* ap = nullptr;
                    if (op.in_dtypes[0] == KIRI_DTYPE_F32) {
                        ap = reinterpret_cast<const float*>(op.in_ptrs[0]) + oa;
                    } else {
                        unpack_float16(op.in_dtypes[0], reinterpret_cast<const uint16_t*>(op.in_ptrs[0]) + oa, buf_a, a_mat);
                        ap = buf_a;
                    }
                    const float* bp = nullptr;
                    if (op.in_dtypes[1] == KIRI_DTYPE_F32) {
                        bp = reinterpret_cast<const float*>(op.in_ptrs[1]) + ob;
                    } else {
                        unpack_float16(op.in_dtypes[1], reinterpret_cast<const uint16_t*>(op.in_ptrs[1]) + ob, buf_b, b_mat);
                        bp = buf_b;
                    }
                    float* cp = (op.out_dtype == KIRI_DTYPE_F32)
                        ? (reinterpret_cast<float*>(op.out_ptr) + static_cast<size_t>(b) * out_mat)
                        : buf_c;
                    sgemm_rowmajor(ta, tb, M, N, K, alpha, ap, lda, bp, ldb, 0.0f, cp, N);
                    if (op.out_dtype != KIRI_DTYPE_F32) {
                        pack_float16(op.out_dtype, cp, reinterpret_cast<uint16_t*>(op.out_ptr) + static_cast<size_t>(b) * out_mat, out_mat);
                    }
                }
            }
            return KIRI_OK;
        }

        case OpKind::Sdpa: {
            if (op.sdpa_workers) {
                paged_sdpa(sess, op);
                return KIRI_OK;
            }
            const int B = op.B;
            const int H = op.H;
            const int H_kv = op.H_kv;
            const int T_q = op.T_q;
            const int T_kv = op.T_kv;
            const int D = op.D;
            const int gqa = H / H_kv;
            const float scale = op.f0;
            const bool causal = op.flag0;
            // Group contiguous queries sharing K/V on single-threaded WASM.
            // Native workers retain independent per-head score tiles.
            constexpr bool stream = KIRI_EXEC_WASM_SIMD128;
            // For long decode, occupy adjacent head workspaces together.
            // One pass over a KV block feeds multiple query heads.
            const bool grouped = stream || (T_q == 1 && gqa > 1 && op.in_dtypes[1] == KIRI_DTYPE_F32 &&
                size_t(T_kv) * (size_t(D) + op.D_v) * sizeof(float) >= (1u << 20));
            const int query_rows = T_q * (grouped ? gqa : 1);
            const int tile_rows = min_val(grouped && !stream ? 4 : op.sdpa_block_q, query_rows);
            const size_t head_stride = op.sdpa_head_stride;
            const int Dv = op.D_v;
            const bool has_mask = op.sdpa_has_mask;
            const uint8_t* mask_ptr = op.w0 ? op.w0->ptr : (has_mask ? op.in_ptrs[3] : nullptr);
            const KiriDType mask_dt = op.w0 ? op.w0->dtype : (has_mask ? op.in_dtypes[3] : KIRI_DTYPE_F32);
            // FP32 can use the two live ring spans as GEMM operands directly.
            // Consume packed KV directly when the CPU has a matching vector
            // kernel. Other paths share a bounded panel between both products.
            struct KvRows {
                const float* data;
                size_t stride;
                size_t start;
                int first;
                const uint16_t* packed = nullptr;
            };
            auto prepare = [&](int i, int width, size_t head) -> KvRows {
                const int slot_id = sess.kv_by_tensor[op.in_tensor_idx[i]];
                const auto* slot = slot_id < 0 ? nullptr : &sess.kv_cache_slots[static_cast<size_t>(slot_id)];
                const bool direct = slot && !slot->layout.materialize;
                const uint8_t* raw = direct ? slot->data : op.in_ptrs[i];
                const size_t stride = direct ? static_cast<size_t>(slot->max_len) : static_cast<size_t>(T_kv);
                const size_t start = direct ? static_cast<size_t>(slot->layout.start) : 0;
                const int first = min_val(T_kv, static_cast<int>(stride - start));
                const size_t offset = head * stride * width;
                if (op.in_dtypes[i] == KIRI_DTYPE_F32) {
                    return {reinterpret_cast<const float*>(raw) + offset, stride, start, first};
                }
                const auto* src = reinterpret_cast<const uint16_t*>(raw) + offset;
                return {nullptr, stride, start, first, src};
            };
            auto run_heads = [&](int bh0, int bh1) {
                for (int tile = bh0; tile < bh1; ++tile) {
                    const int bh = grouped ? tile * gqa : tile;
                    const int b = bh / H;
                    const int h = bh % H;
                    float* scores = sess.scratch + (stream ? 0 : static_cast<size_t>(bh) * head_stride);
                    const auto keys = prepare(1, D, bh / gqa);
                    const auto values = prepare(2, Dv, bh / gqa);
                    const float* K_bh = keys.data;
                    const float* V_bh = values.data;
                    float* Q_tile = scores + static_cast<size_t>(tile_rows) * T_kv;
                    float* O_tile = Q_tile;
                    const int workspace_width = max_val(op.in_dtypes[0] == KIRI_DTYPE_F32 ? 0 : D,
                                                        op.out_dtype == KIRI_DTYPE_F32 ? 0 : Dv);
                    float* shared = Q_tile + static_cast<size_t>(tile_rows) * workspace_width;

                    // Visit the two live ring spans in logical order. A block
                    // may straddle their boundary, but never reads unused slots.
                    auto convert_blocks = [&](const KvRows& rows, KiriDType dt, int width, int count, auto apply) {
                        for (int t = 0; t < count; t += kSdpaKvBlock) {
                            const int n = min_val(count - t, kSdpaKvBlock);
                            const int len = t < rows.first ? min_val(n, rows.first - t) : n;
                            const size_t start = t < rows.first ? rows.start + t : t - rows.first;
                            unpack_float16(dt, rows.packed + start * width, shared, static_cast<size_t>(len) * width);
                            if (n > len) {
                                unpack_float16(dt, rows.packed, shared + len * width, static_cast<size_t>(n - len) * width);
                            }
                            apply(t, n);
                        }
                    };

                    const int64_t mask_bh_off = static_cast<int64_t>(b) * op.mask_strides[0]
                                              + static_cast<int64_t>(h) * op.mask_strides[1];

                    for (int q0 = 0; q0 < query_rows; q0 += tile_rows) {
                        const int cur_q = kiri::min_val(tile_rows, query_rows - q0);
                        const size_t row0 = static_cast<size_t>(bh) * T_q + q0;
                        const float* Q_cur = Q_tile;
                        if (op.in_dtypes[0] == KIRI_DTYPE_F32) {
                            Q_cur = reinterpret_cast<const float*>(op.in_ptrs[0]) + row0 * D;
                        } else {
                            unpack_float16(op.in_dtypes[0], reinterpret_cast<const uint16_t*>(op.in_ptrs[0]) + row0 * D,
                                           Q_tile, static_cast<size_t>(cur_q) * D);
                        }
                        float* O_cur = op.out_dtype == KIRI_DTYPE_F32
                            ? reinterpret_cast<float*>(op.out_ptr) + row0 * Dv : O_tile;

                        // 1. S = scale * Q_cur @ K_bh^T  -> [cur_q, T_kv]
                        int score_cols = T_kv;
                        if (causal) {
                            // A tile crossing a head boundary needs the full last query.
                            const int end = min_val(q0 + cur_q, T_q);
                            score_cols = op.sdpa_upper_left ? min_val(end, T_kv) : max_val(0, T_kv - T_q + end);
                        }
                        if (keys.packed) {
#if !defined(__wasm__)
                            const int first = min_val(keys.first, score_cols);
                            auto project = [&](size_t start, int t, int n) {
                                return n == 0 || kiri_cpu::try_matmul_f32(true, cur_q, n, D, Q_cur, D,
                                    keys.packed + start * D, D, op.in_dtypes[1], scores + t, T_kv, scale, 0.f);
                            };
                            if (!project(keys.start, 0, first) || !project(0, first, score_cols - first))
#endif
                            convert_blocks(keys, op.in_dtypes[1], D, score_cols, [&](int t, int n) {
                                sgemm_rowmajor(false, true, cur_q, n, D, scale, Q_cur, D,
                                               shared, D, 0.0f, scores + t, T_kv);
                            });
                        } else if (score_cols) {
                            sgemm_rowmajor(false, true, cur_q, min_val(score_cols, keys.first), D, scale, Q_cur, D,
                                           K_bh + keys.start * D, D, 0.0f, scores, T_kv);
                            if (keys.first < score_cols) {
                                sgemm_rowmajor(false, true, cur_q, score_cols - keys.first, D, scale, Q_cur, D,
                                               K_bh, D, 0.0f, scores + keys.first, T_kv);
                            }
                        }

                        // 2. Additive mask + causal mask + numerically stable softmax per row
                        for (int r = 0; r < cur_q; ++r) {
                            const int rel_head = grouped && gqa > 1 ? (q0 + r) / T_q : 0;
                            const int q_pos = q0 + r - rel_head * T_q;
                            const int causal_lim = op.sdpa_upper_left ? q_pos : T_kv - T_q + q_pos;
                            float* row = scores + static_cast<size_t>(r) * T_kv;
                            float mx = -kiri::inf_f32();
                            const int64_t mask_q_off = mask_bh_off + rel_head * op.mask_strides[1]
                                                        + static_cast<int64_t>(q_pos) * op.mask_strides[2];

#if KIRI_EXEC_WASM_SIMD128
                            int count = causal ? min_val(max_val(causal_lim + 1, 0), T_kv) : T_kv;
                            if (has_mask) {
                                count = mask_row_wasm(row, count, mask_ptr, mask_dt,
                                                       static_cast<size_t>(mask_q_off), !op.mask_strides[3]);
                            }
                            mx = max_row_wasm(row, count);
                            const int active = mx == -kiri::inf_f32() ? 0 : count;
                            if (active) softmax_row_wasm<true>(row, row, active, mx);
                            if (active < T_kv)
                                kiri::mem_set(row + active, 0, static_cast<size_t>(T_kv - active) * sizeof(float));
#else
                            const int active = causal ? min_val(max_val(causal_lim + 1, 0), T_kv) : T_kv;
                            if (active < T_kv)
                                kiri::mem_set(row + active, 0, static_cast<size_t>(T_kv - active) * sizeof(float));
                            if (!active) continue;
#if !defined(__wasm__)
                            if (!has_mask && kiri_cpu::try_softmax_f32(row, active)) continue;
#endif
                            for (int tk = 0; tk < active; ++tk) {
                                if (has_mask) {
                                    size_t midx = static_cast<size_t>(mask_q_off + static_cast<int64_t>(tk) * op.mask_strides[3]);
                                    if (is_float_dtype(mask_dt)) {
                                        row[tk] += read_act_f32(mask_ptr, mask_dt, midx);
                                    } else if (!read_index_i64(mask_ptr, mask_dt, midx)) {
                                        row[tk] = -kiri::inf_f32();
                                    }
                                }
                                if (row[tk] > mx) mx = row[tk];
                            }
                            if (mx == -kiri::inf_f32()) {
                                kiri::mem_set(row, 0, static_cast<size_t>(active) * sizeof(float));
                            } else {
                                double sum = 0.0;
                                for (int tk = 0; tk < active; ++tk) {
                                    float v = row[tk];
                                    float e = (v == -kiri::inf_f32()) ? 0.0f : kiri::math::exp(v - mx);
                                    row[tk] = e;
                                    sum += static_cast<double>(e);
                                }
                                float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
                                for (int tk = 0; tk < active; ++tk) row[tk] *= inv_s;
                            }
#endif
                        }

                        // 3. O_cur = P @ V_bh -> [cur_q, Dv]
                        const int cols = stream ? T_kv : score_cols;
                        const int first = min_val(cols, values.first);
                        if (!cols) {
                            kiri::mem_set(O_cur, 0, static_cast<size_t>(cur_q) * Dv * sizeof(float));
                        } else if (values.packed) {
#if !defined(__wasm__)
                            auto project = [&](size_t start, int t, int n) {
                                return n == 0 || kiri_cpu::try_matmul_f32(false, cur_q, Dv, n, scores + t, T_kv,
                                    values.packed + start * Dv, Dv, op.in_dtypes[2], O_cur, Dv, 1.f, t ? 1.f : 0.f);
                            };
                            if (!project(values.start, 0, first) || !project(0, first, cols - first))
#endif
                            convert_blocks(values, op.in_dtypes[2], Dv, cols, [&](int t, int n) {
#if KIRI_EXEC_WASM_SIMD128
                                wasm_simd::sgemm_nn(cur_q, Dv, n, 1.0f, scores + t, T_kv,
                                                    shared, Dv, 0.0f, O_cur, Dv, t != 0);
#else
                                sgemm_rowmajor(false, false, cur_q, Dv, n, 1.f, scores + t, T_kv,
                                               shared, Dv, t ? 1.f : 0.f, O_cur, Dv);
#endif
                            });
                        } else {
                            sgemm_rowmajor(false, false, cur_q, Dv, first, 1.0f, scores, T_kv,
                                           V_bh + values.start * Dv, Dv, 0.0f, O_cur, Dv);
                            if (values.first < cols) {
                                sgemm_rowmajor(false, false, cur_q, Dv, cols - values.first, 1.0f,
                                               scores + values.first, T_kv, V_bh, Dv, 1.0f, O_cur, Dv);
                            }
                        }
                        if (op.out_dtype != KIRI_DTYPE_F32) {
                            pack_float16(op.out_dtype, O_cur, reinterpret_cast<uint16_t*>(op.out_ptr) + row0 * Dv,
                                         static_cast<size_t>(cur_q) * Dv);
                        }
                    }
                }
            };

            const int total_heads = B * (grouped ? H_kv : H);
            if (!stream && total_heads >= 2) {
                kiri_parallel_for(total_heads, 1, run_heads);
            } else {
                run_heads(0, total_heads);
            }
            return KIRI_OK;
        }

        case OpKind::Conv1d: {
            const int c_in_g = op.C_in / op.groups;
            const int c_out_g = op.C_out / op.groups;
            const uint8_t* wptr = op.w0->ptr;
            const KiriDType wdt = op.w0->dtype;
            const uint8_t* bptr = op.w1 ? op.w1->ptr : nullptr;
            const KiriDType bdt = op.w1 ? op.w1->dtype : KIRI_DTYPE_F32;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            const int total_ch = op.B * op.C_out;

            if (op.K_w == 1 && op.stride_w == 1 && op.pad_w == 0 && c_out_g >= 4 && op.L_out >= 16 &&
                xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32 && wdt == KIRI_DTYPE_F32 && bdt == KIRI_DTYPE_F32) {
                conv_pointwise_f32(op, c_in_g, c_out_g, size_t(op.L_out));
                return KIRI_OK;
            }
#if KIRI_EXEC_CBLAS
            if (op.spectral_idx >= 0 && op.L_out >= kSpecK7MinLane * op.dil_w) {
                conv1d_spectral_k7(op, sess.spectral_conv_weights[static_cast<size_t>(op.spectral_idx)], sess.scratch);
                return KIRI_OK;
            }
            if (const int width = conv1d_panel_width(op)) {
                conv1d_blas(op, c_in_g, c_out_g, width, sess.scratch);
                return KIRI_OK;
            }
#endif
#if KIRI_EXEC_WASM_SIMD128
            if (conv_rows_wasm(op, c_in_g, c_out_g)) return KIRI_OK;
            const int64_t interior = int64_t(op.L_in) - int64_t(op.K_w - 1) * op.dil_w;
#endif
            auto run_ch = [&](int idx0, int idx1) {
                const bool fast_f32 = (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32 && wdt == KIRI_DTYPE_F32);
                const float* xf = fast_f32 ? reinterpret_cast<const float*>(op.in_ptrs[0]) : nullptr;
                float* yf = fast_f32 ? reinterpret_cast<float*>(op.out_ptr) : nullptr;
                const float* wf = fast_f32 ? reinterpret_cast<const float*>(wptr) : nullptr;

                for (int bc = idx0; bc < idx1; ++bc) {
                    const int b = bc / op.C_out;
                    const int co = bc % op.C_out;
                    const int g = co / c_out_g;
                    const int ci_base = g * c_in_g;
                    const float bv = bptr ? read_weight_f32(bptr, bdt, static_cast<size_t>(co)) : 0.0f;
                    const size_t y_base = static_cast<size_t>(bc) * op.L_out;
                    const size_t w_co_base = static_cast<size_t>(co) * c_in_g * op.K_w;

                    if (fast_f32) {
                        float* y_row = yf + y_base;
#if !KIRI_EXEC_WASM_SIMD128
                        if (op.stride_w == 1 && op.pad_mode == PadMode::Zero && op.L_out >= 16) {
                            const int span = (op.K_w - 1) * op.dil_w;
                            const int lo_begin = min_val(op.L_out, max_val(0, op.pad_w));
                            const int lo_end = max_val(lo_begin, min_val(op.L_out, op.L_in + op.pad_w - span));
                            const float* x_batch = xf + (static_cast<size_t>(b) * op.C_in + ci_base) * op.L_in;
                            const float* w_co = wf + w_co_base;
                            // Left boundary
                            for (int lo = 0; lo < lo_begin; ++lo) {
                                const int li_origin = lo - op.pad_w;
                                float acc = bv;
                                for (int ci = 0; ci < c_in_g; ++ci) {
                                    const float* x_row = x_batch + static_cast<size_t>(ci) * op.L_in;
                                    const float* w_row = w_co + static_cast<size_t>(ci) * op.K_w;
                                    for (int kw = 0; kw < op.K_w; ++kw) {
                                        const int li = li_origin + kw * op.dil_w;
                                        if (li >= 0 && li < op.L_in) acc += x_row[li] * w_row[kw];
                                    }
                                }
                                y_row[lo] = acc;
                            }
                            // Interior: zero bounds checks, vectorized 4-wide
                            int lo = lo_begin;
#if KIRI_EXEC_NEON
                            const float32x4_t vbv = vdupq_n_f32(bv);
                            for (; lo + 4 <= lo_end; lo += 4) {
                                float32x4_t acc = vbv;
                                const int base_off = lo - op.pad_w;
                                for (int ci = 0; ci < c_in_g; ++ci) {
                                    const float* x_row = x_batch + static_cast<size_t>(ci) * op.L_in + base_off;
                                    const float* w_row = w_co + static_cast<size_t>(ci) * op.K_w;
                                    for (int kw = 0; kw < op.K_w; ++kw) {
                                        acc = vfmaq_n_f32(acc, vld1q_f32(x_row + kw * op.dil_w), w_row[kw]);
                                    }
                                }
                                vst1q_f32(y_row + lo, acc);
                            }
#endif
                            for (; lo + 4 <= lo_end; lo += 4) {
                                float a0 = bv, a1 = bv, a2 = bv, a3 = bv;
                                const int base_off = lo - op.pad_w;
                                for (int ci = 0; ci < c_in_g; ++ci) {
                                    const float* x_row = x_batch + static_cast<size_t>(ci) * op.L_in + base_off;
                                    const float* w_row = w_co + static_cast<size_t>(ci) * op.K_w;
                                    for (int kw = 0; kw < op.K_w; ++kw) {
                                        const float wv = w_row[kw];
                                        const float* xp = x_row + kw * op.dil_w;
                                        a0 += xp[0] * wv; a1 += xp[1] * wv;
                                        a2 += xp[2] * wv; a3 += xp[3] * wv;
                                    }
                                }
                                y_row[lo] = a0; y_row[lo + 1] = a1;
                                y_row[lo + 2] = a2; y_row[lo + 3] = a3;
                            }
                            for (; lo < lo_end; ++lo) {
                                float acc = bv;
                                const int base_off = lo - op.pad_w;
                                for (int ci = 0; ci < c_in_g; ++ci) {
                                    const float* x_row = x_batch + static_cast<size_t>(ci) * op.L_in + base_off;
                                    const float* w_row = w_co + static_cast<size_t>(ci) * op.K_w;
                                    for (int kw = 0; kw < op.K_w; ++kw) acc += x_row[kw * op.dil_w] * w_row[kw];
                                }
                                y_row[lo] = acc;
                            }
                            // Right boundary
                            for (int lo = lo_end; lo < op.L_out; ++lo) {
                                const int li_origin = lo - op.pad_w;
                                float acc = bv;
                                for (int ci = 0; ci < c_in_g; ++ci) {
                                    const float* x_row = x_batch + static_cast<size_t>(ci) * op.L_in;
                                    const float* w_row = w_co + static_cast<size_t>(ci) * op.K_w;
                                    for (int kw = 0; kw < op.K_w; ++kw) {
                                        const int li = li_origin + kw * op.dil_w;
                                        if (li >= 0 && li < op.L_in) acc += x_row[li] * w_row[kw];
                                    }
                                }
                                y_row[lo] = acc;
                            }
                            continue;
                        }
#endif
                        for (int lo = 0; lo < op.L_out; ++lo) {
                            const int li_origin = lo * op.stride_w - op.pad_w;
#if KIRI_EXEC_WASM_SIMD128
                            if (op.stride_w <= 2 && li_origin >= 0 && op.L_out - lo >= 4 &&
                                int64_t(li_origin) + 4 * op.stride_w <= interior) {
                                const float* in = xf + (size_t(b) * op.C_in + ci_base) * op.L_in + li_origin;
                                if (op.L_out - lo >= 16 && int64_t(li_origin) + 16 * op.stride_w <= interior) {
                                    conv1d_tile_wasm<4>(op, c_in_g, in, wf + w_co_base, bv, y_row + lo);
                                    lo += 15;
                                } else {
                                    conv1d_tile_wasm<1>(op, c_in_g, in, wf + w_co_base, bv, y_row + lo);
                                    lo += 3;
                                }
                                continue;
                            }
#endif
                            float acc = bv;
                            for (int ci = 0; ci < c_in_g; ++ci) {
                                const float* x_row = xf + (static_cast<size_t>(b) * op.C_in + (ci_base + ci)) * op.L_in;
                                const float* w_row = wf + w_co_base + static_cast<size_t>(ci) * op.K_w;
                                for (int kw = 0; kw < op.K_w; ++kw) {
                                    const int li = padded_index(li_origin + kw * op.dil_w, op.L_in, op.pad_mode);
                                    if (li >= 0 && li < op.L_in) acc += x_row[li] * w_row[kw];
                                }
                            }
                            y_row[lo] = acc;
                        }
                    } else {
                        for (int lo = 0; lo < op.L_out; ++lo) {
                            const int li_origin = lo * op.stride_w - op.pad_w;
                            float acc = bv;
                            for (int ci = 0; ci < c_in_g; ++ci) {
                                const size_t x_row_base = (static_cast<size_t>(b) * op.C_in + (ci_base + ci)) * op.L_in;
                                const size_t w_ci_base = w_co_base + static_cast<size_t>(ci) * op.K_w;
                                for (int kw = 0; kw < op.K_w; ++kw) {
                                    const int li = padded_index(li_origin + kw * op.dil_w, op.L_in, op.pad_mode);
                                    if (li >= 0 && li < op.L_in) {
                                        float xv = read_act_f32(op.in_ptrs[0], xdt, x_row_base + static_cast<size_t>(li));
                                        acc += xv * read_weight_f32(wptr, wdt, w_ci_base + static_cast<size_t>(kw));
                                    }
                                }
                            }
                            write_act_f32(op.out_ptr, ydt, y_base + static_cast<size_t>(lo), acc);
                        }
                    }
                }
            };
            if (total_ch >= 4 && static_cast<size_t>(total_ch) * op.L_out * op.K_w >= 4096) {
                kiri_parallel_for(total_ch, 1, run_ch);
            } else {
                run_ch(0, total_ch);
            }
            return KIRI_OK;
        }

        case OpKind::Conv2d: {
            const int c_in_g = op.C_in / op.groups;
            const int c_out_g = op.C_out / op.groups;
            const uint8_t* wptr = op.w0->ptr;
            const KiriDType wdt = op.w0->dtype;
            const uint8_t* bptr = op.w1 ? op.w1->ptr : nullptr;
            const KiriDType bdt = op.w1 ? op.w1->dtype : KIRI_DTYPE_F32;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            const int total_ch = op.B * op.C_out;
            const size_t x_hw = static_cast<size_t>(op.H_in) * op.W_in;
            const size_t y_hw = static_cast<size_t>(op.H_out) * op.W_out;
            const size_t w_khw = static_cast<size_t>(op.K_h) * op.K_w;

            if (w_khw == 1 && op.stride_h == 1 && op.stride_w == 1 && op.pad_h == 0 &&
                op.pad_w == 0 && xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32 &&
                wdt == KIRI_DTYPE_F32 && bdt == KIRI_DTYPE_F32 && c_out_g >= 4 && y_hw >= 16) {
                conv_pointwise_f32(op, c_in_g, c_out_g, y_hw);
                return KIRI_OK;
            }
            const bool depthwise3 = c_in_g == 1 && op.K_h == 3 && op.K_w == 3 &&
                op.dil_h == 1 && op.dil_w == 1 && op.pad_h == 1 && op.pad_w == 1 &&
                op.pad_mode == PadMode::Zero && op.stride_h == op.stride_w &&
                (op.stride_w == 1 || op.stride_w == 2) && op.W_in >= 2;

#if KIRI_EXEC_WASM_SIMD128
            if ((!depthwise3 || xdt != KIRI_DTYPE_F32 || ydt != KIRI_DTYPE_F32 || wdt != KIRI_DTYPE_F32) &&
                conv_rows_wasm(op, c_in_g, c_out_g)) return KIRI_OK;
#endif
            auto run_ch = [&](int idx0, int idx1) {
                const bool fast_f32 = (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32 && wdt == KIRI_DTYPE_F32);
                const float* xf = fast_f32 ? reinterpret_cast<const float*>(op.in_ptrs[0]) : nullptr;
                float* yf = fast_f32 ? reinterpret_cast<float*>(op.out_ptr) : nullptr;
                const float* wf = fast_f32 ? reinterpret_cast<const float*>(wptr) : nullptr;

                for (int bc = idx0; bc < idx1; ++bc) {
                    const int b = bc / op.C_out;
                    const int co = bc % op.C_out;
                    const int g = co / c_out_g;
                    const int ci_base = g * c_in_g;
                    const float bv = bptr ? read_weight_f32(bptr, bdt, static_cast<size_t>(co)) : 0.0f;
                    const size_t y_base = static_cast<size_t>(bc) * y_hw;
                    const size_t w_co_base = static_cast<size_t>(co) * c_in_g * w_khw;

                    if (fast_f32) {
                        float* y_plane = yf + y_base;
                        if (depthwise3) {
                            const float* src = xf + (size_t(b) * op.C_in + ci_base) * x_hw;
                            const float* weights = wf + w_co_base;
                            auto fn = op.stride_w == 1 ? conv3x3_plane<1> : conv3x3_plane<2>;
                            fn(src, weights, bv, y_plane, op.H_in, op.W_in, op.H_out, op.W_out);
                            continue;
                        }
                        for (int ho = 0; ho < op.H_out; ++ho) {
                            const int hi_origin = ho * op.stride_h - op.pad_h;
                            float* y_row = y_plane + static_cast<size_t>(ho) * op.W_out;
                            for (int wo = 0; wo < op.W_out; ++wo) {
                                const int wi_origin = wo * op.stride_w - op.pad_w;
                                float acc = bv;
                                for (int ci = 0; ci < c_in_g; ++ci) {
                                    const float* x_plane = xf + (static_cast<size_t>(b) * op.C_in + (ci_base + ci)) * x_hw;
                                    const float* w_ci = wf + w_co_base + static_cast<size_t>(ci) * w_khw;
                                    for (int kh = 0; kh < op.K_h; ++kh) {
                                        const int hi = padded_index(hi_origin + kh * op.dil_h, op.H_in, op.pad_mode);
                                        if (hi < 0 || hi >= op.H_in) continue;
                                        const float* x_row = x_plane + static_cast<size_t>(hi) * op.W_in;
                                        const float* w_row = w_ci + static_cast<size_t>(kh) * op.K_w;
                                        for (int kw = 0; kw < op.K_w; ++kw) {
                                            const int wi = padded_index(wi_origin + kw * op.dil_w, op.W_in, op.pad_mode);
                                            if (wi >= 0 && wi < op.W_in) {
                                                acc += x_row[wi] * w_row[kw];
                                            }
                                        }
                                    }
                                }
                                y_row[wo] = acc;
                            }
                        }
                    } else {
                        for (int ho = 0; ho < op.H_out; ++ho) {
                            const int hi_origin = ho * op.stride_h - op.pad_h;
                            for (int wo = 0; wo < op.W_out; ++wo) {
                                const int wi_origin = wo * op.stride_w - op.pad_w;
                                float acc = bv;
                                for (int ci = 0; ci < c_in_g; ++ci) {
                                    const size_t x_plane_base = (static_cast<size_t>(b) * op.C_in + (ci_base + ci)) * x_hw;
                                    const size_t w_ci_base = w_co_base + static_cast<size_t>(ci) * w_khw;
                                    for (int kh = 0; kh < op.K_h; ++kh) {
                                        const int hi = padded_index(hi_origin + kh * op.dil_h, op.H_in, op.pad_mode);
                                        if (hi < 0 || hi >= op.H_in) continue;
                                        const size_t x_row_base = x_plane_base + static_cast<size_t>(hi) * op.W_in;
                                        const size_t w_row_base = w_ci_base + static_cast<size_t>(kh) * op.K_w;
                                        for (int kw = 0; kw < op.K_w; ++kw) {
                                            const int wi = padded_index(wi_origin + kw * op.dil_w, op.W_in, op.pad_mode);
                                            if (wi >= 0 && wi < op.W_in) {
                                                float xv = read_act_f32(op.in_ptrs[0], xdt, x_row_base + static_cast<size_t>(wi));
                                                acc += xv * read_weight_f32(wptr, wdt, w_row_base + static_cast<size_t>(kw));
                                            }
                                        }
                                    }
                                }
                                write_act_f32(op.out_ptr, ydt, y_base + static_cast<size_t>(ho) * op.W_out + static_cast<size_t>(wo), acc);
                            }
                        }
                    }
                }
            };
            if (total_ch >= 2 && static_cast<size_t>(total_ch) * y_hw >= 1024) {
                kiri_parallel_for(total_ch, 1, run_ch);
            } else {
                run_ch(0, total_ch);
            }
            return KIRI_OK;
        }

        case OpKind::Rope: {
            RopeTable& tab = sess.rope_tables[static_cast<size_t>(op.rope_table_idx)];
            const int B = op.B;
            const int H = op.H;
            const int T = op.T_q;
            const int D = op.D;
            const int half = tab.half;
            const int rdim = op.rotary_dim;
            const bool is_bthd = op.flag0;
            const bool interleaved = op.flag1;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            const int total_vecs = B * H * T;

            if (op.flag2 && op.num_inputs >= 2) {
                if (is_float_dtype(op.in_dtypes[1])) {
                    const double raw = read_act_f32(op.in_ptrs[1], op.in_dtypes[1], 0);
                    if (!(raw >= -max_index && raw <= max_index)) return KIRI_ERR_SHAPE;
                }
                const int64_t position = read_index_i64(op.in_ptrs[1], op.in_dtypes[1], 0);
                if (position < -max_index || position > max_index) return KIRI_ERR_SHAPE;
                fill_rope_table(tab, op.rope_offset + position, T);
            }

            auto run_vecs = [&](int v0, int v1) {
                const bool fast_f32 = (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32);
                const float* xf = fast_f32 ? reinterpret_cast<const float*>(op.in_ptrs[0]) : nullptr;
                float* yf = fast_f32 ? reinterpret_cast<float*>(op.out_ptr) : nullptr;

                for (int v = v0; v < v1; ++v) {
                    int t = 0;
                    if (!is_bthd) {
                        // [B, H, T, D]
                        t = v % T;
                    } else {
                        // [B, T, H, D]
                        t = (v / H) % T;
                    }
                    const float* c_row = tab.cos_tab.data() + static_cast<size_t>(t) * half;
                    const float* s_row = tab.sin_tab.data() + static_cast<size_t>(t) * half;
                    const size_t base = static_cast<size_t>(v) * D;

                    if (fast_f32) {
                        const float* xv = xf + base;
                        float* yv = yf + base;
                        if (!interleaved) {
                            for (int i = 0; i < half; ++i) {
                                float x0 = xv[i];
                                float x1 = xv[i + half];
                                float c = c_row[i];
                                float s = s_row[i];
                                yv[i]        = x0 * c - x1 * s;
                                yv[i + half] = x1 * c + x0 * s;
                            }
                        } else {
                            for (int i = 0; i < half; ++i) {
                                float x0 = xv[2 * i];
                                float x1 = xv[2 * i + 1];
                                float c = c_row[i];
                                float s = s_row[i];
                                yv[2 * i]     = x0 * c - x1 * s;
                                yv[2 * i + 1] = x0 * s + x1 * c;
                            }
                        }
                        if (rdim < D && yv != xv) {
                            kiri::mem_copy(yv + rdim, xv + rdim, static_cast<size_t>(D - rdim) * sizeof(float));
                        }
                    } else {
                        if (!interleaved) {
                            for (int i = 0; i < half; ++i) {
                                float x0 = read_act_f32(op.in_ptrs[0], xdt, base + static_cast<size_t>(i));
                                float x1 = read_act_f32(op.in_ptrs[0], xdt, base + static_cast<size_t>(i + half));
                                float c = c_row[i];
                                float s = s_row[i];
                                write_act_f32(op.out_ptr, ydt, base + static_cast<size_t>(i),        x0 * c - x1 * s);
                                write_act_f32(op.out_ptr, ydt, base + static_cast<size_t>(i + half), x1 * c + x0 * s);
                            }
                        } else {
                            for (int i = 0; i < half; ++i) {
                                float x0 = read_act_f32(op.in_ptrs[0], xdt, base + static_cast<size_t>(2 * i));
                                float x1 = read_act_f32(op.in_ptrs[0], xdt, base + static_cast<size_t>(2 * i + 1));
                                float c = c_row[i];
                                float s = s_row[i];
                                write_act_f32(op.out_ptr, ydt, base + static_cast<size_t>(2 * i),     x0 * c - x1 * s);
                                write_act_f32(op.out_ptr, ydt, base + static_cast<size_t>(2 * i + 1), x0 * s + x1 * c);
                            }
                        }
                        for (int i = rdim; i < D; ++i) {
                            float val = read_act_f32(op.in_ptrs[0], xdt, base + static_cast<size_t>(i));
                            write_act_f32(op.out_ptr, ydt, base + static_cast<size_t>(i), val);
                        }
                    }
                }
            };
            if (total_vecs >= 64) {
                kiri_parallel_for(total_vecs, 16, run_vecs);
            } else {
                run_vecs(0, total_vecs);
            }
            return KIRI_OK;
        }

        case OpKind::Cast: {
            const size_t n = op.out_numel;
            const KiriDType sdt = op.in_dtypes[0];
            const KiriDType ddt = op.out_dtype;
            if (sdt == ddt) {
                if (op.out_ptr != op.in_ptrs[0]) {
                    kiri::mem_copy(op.out_ptr, op.in_ptrs[0], n * dtype_nbytes(ddt));
                }
                return KIRI_OK;
            }
            auto run_chunk = [&](int s, int e) {
                const size_t off = static_cast<size_t>(s);
                const size_t cnt = static_cast<size_t>(e - s);
                if (!is_float_dtype(ddt)) {
                    for (size_t i = off; i < off + cnt; ++i) {
                        int64_t value;
                        if (is_float_dtype(sdt)) {
                            const double f = read_act_f32(op.in_ptrs[0], sdt, i);
                            const double limit = ddt == KIRI_DTYPE_I64 ? 0x1p63 : 0x1p31;
                            value = f >= -limit && f < limit ? static_cast<int64_t>(f)
                                : (ddt == KIRI_DTYPE_I64 ? -max_int64() - 1 : -max_index - 1);
                        } else {
                            value = read_index_i64(op.in_ptrs[0], sdt, i);
                        }
                        write_integer(op.out_ptr, ddt, i, value);
                    }
                } else if (sdt == KIRI_DTYPE_F32 && ddt == KIRI_DTYPE_F16) {
                    f32_to_f16_buf(reinterpret_cast<const float*>(op.in_ptrs[0]) + off,
                                   reinterpret_cast<uint16_t*>(op.out_ptr) + off, cnt);
                } else if (sdt == KIRI_DTYPE_F16 && ddt == KIRI_DTYPE_F32) {
                    f16_to_f32_buf(reinterpret_cast<const uint16_t*>(op.in_ptrs[0]) + off,
                                   reinterpret_cast<float*>(op.out_ptr) + off, cnt);
                } else if (sdt == KIRI_DTYPE_BF16 && ddt == KIRI_DTYPE_F32) {
                    bf16_to_f32_buf(reinterpret_cast<const uint16_t*>(op.in_ptrs[0]) + off,
                                    reinterpret_cast<float*>(op.out_ptr) + off, cnt);
                } else {
                    for (size_t i = off; i < off + cnt; ++i) {
                        float value = is_float_dtype(sdt) ? read_act_f32(op.in_ptrs[0], sdt, i)
                            : static_cast<float>(read_index_i64(op.in_ptrs[0], sdt, i));
                        write_act_f32(op.out_ptr, ddt, i, value);
                    }
                }
            };
            if (n >= 16384 && n <= static_cast<size_t>(kiri::max_int())) {
                kiri_parallel_for(static_cast<int>(n), 4096, run_chunk);
            } else {
                run_chunk(0, static_cast<int>(n));
            }
            return KIRI_OK;
        }

        case OpKind::LayerNorm: {
            const int D = op.K;
            const double inv_d = 1.0 / static_cast<double>(D);
            const float eps = op.f0;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;

            auto run_rows = [&](int m0, int m1) {
                auto row = [&](const float* xm, float* ym) {
                    double sum = 0.0;
                    for (int i = 0; i < D; ++i) sum += static_cast<double>(xm[i]);
                    float mean = static_cast<float>(sum * inv_d);
                    double var = 0.0;
                    for (int i = 0; i < D; ++i) {
                        double d = static_cast<double>(xm[i] - mean);
                        var += d * d;
                    }
                    float inv_std = 1.0f / kiri::math::sqrt(static_cast<float>(var * inv_d) + eps);
                    write_normalized_f32<true>(xm, ym, D, mean, inv_std, op.w0, op.w1);
                };
                if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
                    float* y = reinterpret_cast<float*>(op.out_ptr);
#if KIRI_EXEC_WASM_SIMD128
                    m0 = norm_rows_wasm<true>(op, x, y, m0, m1, inv_d);
#endif
                    for (int m = m0; m < m1; ++m) {
                        row(x + size_t(m) * D, y + size_t(m) * D);
                    }
                } else {
#if KIRI_EXEC_WASM_SIMD128
                    if (run_float_rows_wasm(op, sess, m0, m1, D, row)) return;
#endif
                    for (int m = m0; m < m1; ++m) {
                        const size_t base = static_cast<size_t>(m) * D;
                        double sum = 0.0;
                        for (int i = 0; i < D; ++i) sum += static_cast<double>(read_act_f32(op.in_ptrs[0], xdt, base + i));
                        float mean = static_cast<float>(sum * inv_d);
                        double var = 0.0;
                        for (int i = 0; i < D; ++i) {
                            double d = static_cast<double>(read_act_f32(op.in_ptrs[0], xdt, base + i) - mean);
                            var += d * d;
                        }
                        float inv_std = 1.0f / kiri::math::sqrt(static_cast<float>(var * inv_d) + eps);
                        for (int i = 0; i < D; ++i) {
                            float v = (read_act_f32(op.in_ptrs[0], xdt, base + i) - mean) * inv_std;
                            if (op.w0) v *= read_weight_f32(op.w0->ptr, op.w0->dtype, static_cast<size_t>(i));
                            if (op.w1) v += read_weight_f32(op.w1->ptr, op.w1->dtype, static_cast<size_t>(i));
                            write_act_f32(op.out_ptr, ydt, base + i, v);
                        }
                    }
                }
            };
            if (op.M >= 8 && static_cast<size_t>(op.M) * D >= 4096) {
                kiri_parallel_for(op.M, 4, run_rows);
            } else {
                run_rows(0, op.M);
            }
            return KIRI_OK;
        }

        case OpKind::RmsNorm: {
            const int D = op.K;
            const double inv_d = 1.0 / static_cast<double>(D);
            const float eps = op.f0;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;

            auto run_rows = [&](int m0, int m1) {
                auto row = [&](const float* xm, float* ym) {
#if !defined(__wasm__)
                    if (kiri_cpu::try_rms_f32(xm, nullptr, nullptr, ym, D, eps, op.w0 ? op.w0->ptr : nullptr,
                                              op.w0 ? op.w0->dtype : KIRI_DTYPE_F32)) return;
#endif
                    double sq = 0.0;
                    for (int i = 0; i < D; ++i) sq += static_cast<double>(xm[i]) * static_cast<double>(xm[i]);
                    float inv_rms = 1.0f / kiri::math::sqrt(static_cast<float>(sq * inv_d) + eps);
                    write_normalized_f32<false>(xm, ym, D, 0.f, inv_rms, op.w0, nullptr);
                };
                if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
                    float* y = reinterpret_cast<float*>(op.out_ptr);
#if KIRI_EXEC_WASM_SIMD128
                    m0 = norm_rows_wasm<false>(op, x, y, m0, m1, inv_d);
#endif
                    for (int m = m0; m < m1; ++m) {
                        row(x + size_t(m) * D, y + size_t(m) * D);
                    }
                } else {
#if KIRI_EXEC_WASM_SIMD128
                    if (run_float_rows_wasm(op, sess, m0, m1, D, row)) return;
#endif
                    for (int m = m0; m < m1; ++m) {
                        const size_t base = static_cast<size_t>(m) * D;
                        double sq = 0.0;
                        for (int i = 0; i < D; ++i) {
                            double xv = static_cast<double>(read_act_f32(op.in_ptrs[0], xdt, base + i));
                            sq += xv * xv;
                        }
                        float inv_rms = 1.0f / kiri::math::sqrt(static_cast<float>(sq * inv_d) + eps);
                        for (int i = 0; i < D; ++i) {
                            float v = read_act_f32(op.in_ptrs[0], xdt, base + i) * inv_rms;
                            if (op.w0) v *= read_weight_f32(op.w0->ptr, op.w0->dtype, static_cast<size_t>(i));
                            write_act_f32(op.out_ptr, ydt, base + i, v);
                        }
                    }
                }
            };
            if (op.M >= 8 && static_cast<size_t>(op.M) * D >= 4096) {
                kiri_parallel_for(op.M, 4, run_rows);
            } else {
                run_rows(0, op.M);
            }
            return KIRI_OK;
        }

        case OpKind::Silu: {
            const size_t n = op.out_numel;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            auto run = [&](int s, int e) {
                const uint8_t* x = op.in_ptrs[0] + size_t(s) * dtype_nbytes(xdt);
                sigmoid_gate(x, x, nullptr, op.out_ptr + size_t(s) * dtype_nbytes(ydt), e - s, xdt, ydt);
            };
            if (n >= 4096 && n <= static_cast<size_t>(kiri::max_int())) {
                kiri_parallel_for(static_cast<int>(n), 1024, run);
            } else {
                run(0, static_cast<int>(n));
            }
            return KIRI_OK;
        }

        case OpKind::Gelu: {
            const ActKind ak = op.flag0 ? ActKind::GeluTanh : ActKind::Gelu;
#if KIRI_EXEC_WASM_SIMD128
            unary4_wasm(op, [ak](v128_t v) { return apply_act4_wasm(v, ak); });
#else
            run_elementwise_unary(op, [ak](float v) { return apply_act(v, ak); });
#endif
            return KIRI_OK;
        }

        case OpKind::Relu: {
#if KIRI_EXEC_WASM_SIMD128
            if (op.in_dtypes[0] != KIRI_DTYPE_F32 || op.out_dtype != KIRI_DTYPE_F32) {
                unary4_wasm(op, [](v128_t v) { return apply_act4_wasm(v, ActKind::Relu); });
                return KIRI_OK;
            }
#endif
            const size_t n = op.out_numel;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            auto run = [&](int s, int e) {
                if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
                    float* y = reinterpret_cast<float*>(op.out_ptr);
                    for (int i = s; i < e; ++i) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
                } else {
                    for (int i = s; i < e; ++i) {
                        float v = read_act_f32(op.in_ptrs[0], xdt, static_cast<size_t>(i));
                        write_act_f32(op.out_ptr, ydt, static_cast<size_t>(i), v > 0.0f ? v : 0.0f);
                    }
                }
            };
            if (n >= 16384 && n <= static_cast<size_t>(kiri::max_int())) {
                kiri_parallel_for(static_cast<int>(n), 4096, run);
            } else {
                run(0, static_cast<int>(n));
            }
            return KIRI_OK;
        }

        case OpKind::Glu: {
            const int H = op.K;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            const size_t row = size_t(H) * dtype_nbytes(xdt);
            const size_t out_row = size_t(H) * dtype_nbytes(ydt);
            auto run = [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    const uint8_t* a = op.in_ptrs[0] + size_t(m) * 2 * row;
                    sigmoid_gate(a, a + row, nullptr, op.out_ptr + size_t(m) * out_row, H, xdt, ydt);
                }
            };
            if (op.M >= 8 && static_cast<size_t>(op.M) * H >= 4096) {
                kiri_parallel_for(op.M, 4, run);
            } else {
                run(0, op.M);
            }
            return KIRI_OK;
        }

        case OpKind::Softmax: {
            const int64_t D = op.in_axis_dim;
            const int64_t inner = op.inner_size;
            const int64_t total_slices = op.outer_size * inner;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;

            auto run_slices = [&](int s0, int s1) {
#if KIRI_EXEC_WASM_SIMD128
                if (inner == 1 && run_float_rows_wasm(op, sess, s0, s1, D, [&](const float* x, float* y) {
                    softmax_row_wasm<false>(x, y, D, max_row_wasm(x, D));
                })) return;
#endif
                if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
                    float* y = reinterpret_cast<float*>(op.out_ptr);
                    for (int s = s0; s < s1; ++s) {
                        int64_t o = static_cast<int64_t>(s) / inner;
                        int64_t in = static_cast<int64_t>(s) % inner;
                        size_t base = static_cast<size_t>(o * D * inner + in);
#if KIRI_EXEC_WASM_SIMD128
                    if (in + 4 <= inner && s + 4 <= s1 &&
                        softmax_columns4_wasm<false>(op, base, D, inner)) {
                        s += 3;
                        continue;
                    }
#endif
                        float mx = -kiri::inf_f32();
                        for (int64_t d = 0; d < D; ++d) {
                            float v = x[base + static_cast<size_t>(d * inner)];
                            if (v > mx) mx = v;
                        }
                        double sum = 0.0;
                        for (int64_t d = 0; d < D; ++d) {
                            float e = kiri::math::exp(x[base + static_cast<size_t>(d * inner)] - mx);
                            y[base + static_cast<size_t>(d * inner)] = e;
                            sum += static_cast<double>(e);
                        }
                        float inv_s = static_cast<float>(1.0 / sum);
                        for (int64_t d = 0; d < D; ++d) {
                            y[base + static_cast<size_t>(d * inner)] *= inv_s;
                        }
                    }
                } else {
                    for (int s = s0; s < s1; ++s) {
                        int64_t o = static_cast<int64_t>(s) / inner;
                        int64_t in = static_cast<int64_t>(s) % inner;
                        size_t base = static_cast<size_t>(o * D * inner + in);
#if KIRI_EXEC_WASM_SIMD128
                    if (in + 4 <= inner && s + 4 <= s1 &&
                        softmax_columns4_wasm<false>(op, base, D, inner)) {
                        s += 3;
                        continue;
                    }
#endif
                        float mx = -kiri::inf_f32();
                        for (int64_t d = 0; d < D; ++d) {
                            float v = read_act_f32(op.in_ptrs[0], xdt, base + static_cast<size_t>(d * inner));
                            if (v > mx) mx = v;
                        }
                        double sum = 0.0;
                        for (int64_t d = 0; d < D; ++d) {
                            float v = read_act_f32(op.in_ptrs[0], xdt, base + static_cast<size_t>(d * inner));
                            sum += static_cast<double>(kiri::math::exp(v - mx));
                        }
                        float inv_s = static_cast<float>(1.0 / sum);
                        for (int64_t d = 0; d < D; ++d) {
                            float v = read_act_f32(op.in_ptrs[0], xdt, base + static_cast<size_t>(d * inner));
                            write_act_f32(op.out_ptr, ydt, base + static_cast<size_t>(d * inner), kiri::math::exp(v - mx) * inv_s);
                        }
                    }
                }
            };
            if (total_slices >= 16 && total_slices * D >= 4096) {
                kiri_parallel_for(static_cast<int>(total_slices), 4, run_slices);
            } else {
                run_slices(0, static_cast<int>(total_slices));
            }
            return KIRI_OK;
        }

        case OpKind::Add: {
            run_elementwise_binary<true>(op, [](auto a, auto b) { return a + b; });
            return KIRI_OK;
        }

        case OpKind::Mul: {
            run_elementwise_binary<true>(op, [](auto a, auto b) { return a * b; });
            return KIRI_OK;
        }

        case OpKind::Scale: {
            const float alpha = op.f0;
            const size_t n = op.out_numel;
            if (!is_float_dtype(op.out_dtype)) {
                // The only supported integral scale is the identity. Preserve every bit.
                kiri::mem_copy(op.out_ptr, op.in_ptrs[0], n * dtype_nbytes(op.out_dtype));
                return KIRI_OK;
            }
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
                float* y = reinterpret_cast<float*>(op.out_ptr);
                if (op.scale_bias == 0.0f) {
                    for (size_t i = 0; i < n; ++i) y[i] = x[i] * alpha;
                } else {
                    for (size_t i = 0; i < n; ++i) y[i] = x[i] * alpha + op.scale_bias;
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    write_act_f32(op.out_ptr, ydt, i, read_act_f32(op.in_ptrs[0], xdt, i) * alpha + op.scale_bias);
                }
            }
            return KIRI_OK;
        }

        case OpKind::ResidualAdd: {
            const float alpha = op.f0;
            if (alpha == 1.0f) {
                run_elementwise_binary<true>(op, [](auto a, auto b) { return a + b; });
            } else {
                run_elementwise_binary<true>(op, [alpha](auto a, auto b) { return a + alpha * b; });
            }
            return KIRI_OK;
        }

        case OpKind::Embedding: {
            const int V = op.N;
            const int D = op.K;
            const uint8_t* wptr = op.w0->ptr;
            const KiriDType wdt = op.w0->dtype;
            const KiriDType ydt = op.out_dtype;

            for (int m = 0; m < op.M; ++m) {
                const int64_t idx = embedding_row(op, m);
                if (idx < 0 && op.w_row_map) continue;
                if (idx < 0 || idx >= V) return KIRI_ERR_INVALID_ARG;
                const size_t y_row = static_cast<size_t>(m) * D;
                const size_t row_off = static_cast<size_t>(idx) * D;

                if (wdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                    kiri::mem_copy(reinterpret_cast<float*>(op.out_ptr) + y_row,
                                reinterpret_cast<const float*>(wptr) + row_off,
                                static_cast<size_t>(D) * sizeof(float));
                } else if (wdt == KIRI_DTYPE_F16 && ydt == KIRI_DTYPE_F16) {
                    kiri::mem_copy(reinterpret_cast<uint16_t*>(op.out_ptr) + y_row,
                                reinterpret_cast<const uint16_t*>(wptr) + row_off,
                                static_cast<size_t>(D) * sizeof(uint16_t));
                } else if (wdt == KIRI_DTYPE_U8 && op.w1) {
                    const size_t k_packed = static_cast<size_t>((D + 1) / 2);
                    const uint8_t* qp = wptr + static_cast<size_t>(idx) * k_packed;
                    int n_g = (op.w1->shape.size() >= 2) ? static_cast<int>(op.w1->shape[1]) : 1;
                    int g = (op.group_size > 0) ? op.group_size : ((D + n_g - 1) / kiri::max_val(1, n_g));
                    const size_t sc_row = static_cast<size_t>(idx) * static_cast<size_t>(n_g);
                    for (int d = 0; d < D; ++d) {
                        uint8_t byte = qp[d >> 1];
                        int q = (((d & 1) == 0) ? static_cast<int>(byte & 0x0Fu)
                                                : static_cast<int>((byte >> 4) & 0x0Fu)) - 8;
                        int gi = kiri::min_val(n_g - 1, d / kiri::max_val(1, g));
                        float sc = read_weight_f32(op.w1->ptr, op.w1->dtype, sc_row + static_cast<size_t>(gi));
                        write_act_f32(op.out_ptr, ydt, y_row + static_cast<size_t>(d), static_cast<float>(q) * sc);
                    }
                } else if (wdt == KIRI_DTYPE_I8 && op.w1) {
                    const int8_t* qw = reinterpret_cast<const int8_t*>(wptr) + row_off;
                    int n_g = (op.w1->shape.size() >= 2) ? static_cast<int>(op.w1->shape[1]) : 1;
                    int g = (op.group_size > 0) ? op.group_size : ((D + n_g - 1) / kiri::max_val(1, n_g));
                    for (int d = 0; d < D; ++d) {
                        int gi = kiri::min_val(n_g - 1, d / kiri::max_val(1, g));
                        float sc = read_weight_f32(op.w1->ptr, op.w1->dtype, static_cast<size_t>(idx) * n_g + gi);
                        write_act_f32(op.out_ptr, ydt, y_row + d, static_cast<float>(qw[d]) * sc);
                    }
                } else {
                    for (int d = 0; d < D; ++d) {
                        write_act_f32(op.out_ptr, ydt, y_row + d, read_weight_f32(wptr, wdt, row_off + static_cast<size_t>(d)));
                    }
                }
            }
            return KIRI_OK;
        }

        case OpKind::E8Embedding: {
            const int V = op.N;
            const int D = op.K;
            const int B_blk = (D + 7) / 8;
            const int g_blk = (op.group_blocks <= 0) ? B_blk : kiri::min_val(B_blk, op.group_blocks);
            const int n_g = (B_blk + g_blk - 1) / g_blk;
            const size_t row_bytes = static_cast<size_t>((B_blk * 4 * op.k_level + 7) / 8);
            const uint8_t* cptr = op.w0->ptr;
            const KiriDType ydt = op.out_dtype;
            float* row_buf = sess.scratch;
            float* sc_buf = row_buf + D;

            for (int m = 0; m < op.M; ++m) {
                const int64_t idx = embedding_row(op, m);
                if (idx < 0 && op.w_row_map) continue;
                if (idx < 0 || idx >= V) return KIRI_ERR_INVALID_ARG;
                int rc = KIRI_OK;
                if (op.w1->dtype == KIRI_DTYPE_U8 && op.w3) {
                    const float rmax = read_weight_f32(op.w3->ptr, op.w3->dtype, static_cast<size_t>(idx));
                    const uint8_t* sq = op.w1->ptr + static_cast<size_t>(idx) * static_cast<size_t>(n_g);
                    for (int g = 0; g < n_g; ++g) {
                        // The Zipf codec rounds effective row scales to FP16.
                        sc_buf[g] = op.w_row_map
                            ? f16_to_f32(kiri::trellis::f32_to_f16_rne(rmax * (float(sq[g]) / 255.f)))
                            : rmax * (float(sq[g]) * (1.0f / 255.0f));
                    }
                    rc = kiri_cpu_e8_dequant_rows(
                        cptr + static_cast<size_t>(idx) * row_bytes,
                        sc_buf, KIRI_DTYPE_F32, row_buf,
                        0, 1, 1, D, op.k_level, g_blk
                    );
                } else {
                    rc = kiri_cpu_e8_dequant_rows(
                        cptr, op.w1->ptr, op.w1->dtype, row_buf,
                        static_cast<int>(idx), 1, V, D, op.k_level, g_blk
                    );
                }
                if (rc != KIRI_OK) return rc;
                if (op.w2) {
                    const int bs = (op.block_size > 0) ? op.block_size : D;
                    rc = kiri_cpu_fwht_block(
                        row_buf, reinterpret_cast<const int8_t*>(op.w2->ptr), row_buf,
                        1, D, D, D, bs, 1, KIRI_DTYPE_F32
                    );
                    if (rc != KIRI_OK) return rc;
                }
                const size_t y_row = static_cast<size_t>(m) * static_cast<size_t>(D);
                if (ydt == KIRI_DTYPE_F32) {
                    kiri::mem_copy(reinterpret_cast<float*>(op.out_ptr) + y_row, row_buf, static_cast<size_t>(D) * sizeof(float));
                } else {
                    for (int d = 0; d < D; ++d) {
                        write_act_f32(op.out_ptr, ydt, y_row + static_cast<size_t>(d), row_buf[d]);
                    }
                }
            }
            return KIRI_OK;
        }

        case OpKind::Transpose: {
            const size_t n = op.out_numel;
            if (!n || op.in_ptrs[0] == op.out_ptr) return KIRI_OK;
#if !defined(__wasm__)
            const int rank = op.ndim;
            if (op.out_dtype == KIRI_DTYPE_F32 && rank >= 2 &&
                op.perm[rank - 1] == rank - 2 && op.perm[rank - 2] == rank - 1) {
                bool contiguous = true;
                for (int i = 0; i < rank - 2; ++i) contiguous &= op.perm[i] == i;
                const size_t rows = op.shape[rank - 1], cols = op.shape[rank - 2];
                if (contiguous && kiri_cpu::try_transpose_f32(
                        reinterpret_cast<const float*>(op.in_ptrs[0]), reinterpret_cast<float*>(op.out_ptr),
                        n / (rows * cols), rows, cols)) return KIRI_OK;
            }
#endif
            // Coalesce the contiguous suffix, ignoring unit axes. A permutation
            // that moves only singleton axes is a single contiguous copy.
            int outer = op.ndim;
            size_t span = 1;
            while (outer > 0) {
                const int d = outer - 1;
                if (op.shape[d] > 1 && size_t(op.strides_a[d]) != span) break;
                span *= size_t(op.shape[d]);
                --outer;
            }
            const size_t elem_sz = dtype_nbytes(op.out_dtype);
            const size_t bytes = span * elem_sz;
#if KIRI_EXEC_WASM_SIMD128
            // Collapse two swapped dimensions to a plane, even when earlier
            // axes are also permuted or the suffix packs multiple elements.
            size_t rows = 0, cols = 0;
            if (outer >= 2 && bytes > 0 && bytes <= 8 && (bytes & (bytes - 1)) == 0) {
                int d = outer - 2;
                while (d >= 0 && op.shape[d] == 1) --d;
                if (d >= 0 && op.shape[d] >= 4 && op.shape[outer - 1] >= 4 &&
                    size_t(op.strides_a[d]) == span &&
                    size_t(op.strides_a[outer - 1]) == span * size_t(op.shape[d])) {
                    rows = op.shape[outer - 1];
                    cols = op.shape[d];
                    span *= rows * cols;
                    outer = d;
                }
            }
#endif
            // Increment the remaining coordinates instead of dividing the
            // output index by each runtime stride for every element.
            size_t coord[KIRI_MAX_RANK]{};
            size_t src = 0;
            for (size_t dst = 0; dst < n; dst += span) {
                auto* y = op.out_ptr + dst * elem_sz;
                const auto* x = op.in_ptrs[0] + src * elem_sz;
#if KIRI_EXEC_WASM_SIMD128
                if (rows) {
                    if (bytes == 4) wasm_simd::transpose_plane<4>(x, y, rows, cols);
                    else if (bytes == 2) wasm_simd::transpose_plane<2>(x, y, rows, cols);
                    else if (bytes == 1) wasm_simd::transpose_plane<1>(x, y, rows, cols);
                    else wasm_simd::transpose_plane<8>(x, y, rows, cols);
                } else
#endif
                switch (bytes) {
                    case 1: *y = *x; break;
                    case 2: kiri::mem_copy(y, x, 2); break;
                    case 4: kiri::mem_copy(y, x, 4); break;
                    case 8: kiri::mem_copy(y, x, 8); break;
                    default: kiri::mem_copy(y, x, bytes); break;
                }
                for (int d = outer - 1; d >= 0; --d) {
                    src += size_t(op.strides_a[d]);
                    if (++coord[d] < size_t(op.shape[d])) break;
                    src -= coord[d] * size_t(op.strides_a[d]);
                    coord[d] = 0;
                }
            }
            return KIRI_OK;
        }

        case OpKind::Reshape: {
            if (!op.is_zero_copy_reshape && op.out_ptr != op.in_ptrs[0]) {
                kiri::mem_copy(op.out_ptr, op.in_ptrs[0], op.out_numel * dtype_nbytes(op.out_dtype));
            }
            return KIRI_OK;
        }

        case OpKind::Concat: {
            const size_t elem_sz = dtype_nbytes(op.out_dtype);
            const size_t inner_bytes = static_cast<size_t>(op.inner_size) * elem_sz;
            const size_t out_outer_stride = static_cast<size_t>(op.out_axis_dim) * inner_bytes;
            for (int64_t o = 0; o < op.outer_size; ++o) {
                size_t dst_off = static_cast<size_t>(o) * out_outer_stride;
                for (int i = 0; i < op.num_inputs; ++i) {
                    size_t chunk = static_cast<size_t>(op.concat_dims[i]) * inner_bytes;
                    const uint8_t* src = op.in_ptrs[i] + static_cast<size_t>(o) * chunk;
                    kiri::mem_copy(op.out_ptr + dst_off, src, chunk);
                    dst_off += chunk;
                }
            }
            return KIRI_OK;
        }

        case OpKind::Slice: {
            const size_t elem_sz = dtype_nbytes(op.out_dtype);
            const size_t inner_bytes = static_cast<size_t>(op.inner_size) * elem_sz;
            const size_t in_outer_stride = static_cast<size_t>(op.in_axis_dim) * inner_bytes;
            const size_t out_outer_stride = static_cast<size_t>(op.out_axis_dim) * inner_bytes;
            const size_t start_bytes = static_cast<size_t>(op.slice_start) * inner_bytes;
            for (int64_t o = 0; o < op.outer_size; ++o) {
                const uint8_t* src = op.in_ptrs[0] + static_cast<size_t>(o) * in_outer_stride + start_bytes;
                uint8_t* dst = op.out_ptr + static_cast<size_t>(o) * out_outer_stride;
                kiri::mem_copy(dst, src, out_outer_stride);
            }
            return KIRI_OK;
        }

        case OpKind::Pad: {
            if (op.out_numel == 0) return KIRI_OK;
            const int nd = op.ndim;
            const size_t elem_sz = dtype_nbytes(op.out_dtype);

            bool all_zero_pads = true;
            bool last_axis_only = (op.pad_mode == PadMode::Zero);
            for (int d = 0; d < nd; ++d) {
                if (op.pad_before[d] != 0 || op.pad_after[d] != 0) all_zero_pads = false;
                if (d < nd - 1 && (op.pad_before[d] != 0 || op.pad_after[d] != 0)) last_axis_only = false;
            }
            if (all_zero_pads) {
                if (op.out_ptr != op.in_ptrs[0]) {
                    kiri::mem_copy(op.out_ptr, op.in_ptrs[0], op.out_numel * elem_sz);
                }
                return KIRI_OK;
            }

            const int64_t pb_last = op.pad_before[nd - 1];
            const int64_t pa_last = op.pad_after[nd - 1];
            if (last_axis_only && pb_last >= 0 && pa_last >= 0) {
                const int64_t in_last = op.shape[nd - 1];
                const int64_t out_last = in_last + pb_last + pa_last;
                const size_t outer = op.out_numel / static_cast<size_t>(out_last);
                const bool zero_fill = (op.f0 == 0.0f && op.pad_int_value == 0);
                const size_t in_row_bytes = static_cast<size_t>(in_last) * elem_sz;
                for (size_t o = 0; o < outer; ++o) {
                    const size_t dst_base = o * static_cast<size_t>(out_last);
                    const uint8_t* src_ptr = op.in_ptrs[0] + o * in_row_bytes;
                    if (pb_last > 0) {
                        if (zero_fill) {
                            kiri::mem_set(op.out_ptr + dst_base * elem_sz, 0, static_cast<size_t>(pb_last) * elem_sz);
                        } else {
                            for (int64_t j = 0; j < pb_last; ++j) {
                                write_pad_const(op.out_ptr, op.out_dtype, dst_base + static_cast<size_t>(j), op.f0, op.pad_int_value);
                            }
                        }
                    }
                    if (in_last > 0) {
                        kiri::mem_copy(op.out_ptr + (dst_base + static_cast<size_t>(pb_last)) * elem_sz, src_ptr, in_row_bytes);
                    }
                    if (pa_last > 0) {
                        const size_t r_base = dst_base + static_cast<size_t>(pb_last + in_last);
                        if (zero_fill) {
                            kiri::mem_set(op.out_ptr + r_base * elem_sz, 0, static_cast<size_t>(pa_last) * elem_sz);
                        } else {
                            for (int64_t j = 0; j < pa_last; ++j) {
                                write_pad_const(op.out_ptr, op.out_dtype, r_base + static_cast<size_t>(j), op.f0, op.pad_int_value);
                            }
                        }
                    }
                }
                return KIRI_OK;
            }

            // General ND path: arbitrary axes, negative crop pads, and constant/reflect/replicate/circular modes
            for (size_t idx = 0; idx < op.out_numel; ++idx) {
                size_t rem = idx;
                size_t src_off = 0;
                bool fill_const = false;
                for (int d = 0; d < nd; ++d) {
                    const int64_t out_st = op.out_strides[d];
                    const int64_t c = static_cast<int64_t>(rem / static_cast<size_t>(out_st));
                    rem %= static_cast<size_t>(out_st);
                    const int64_t src_c = c - op.pad_before[d];
                    const int64_t in_d = op.shape[d];
                    if (src_c >= 0 && src_c < in_d) {
                        src_off += static_cast<size_t>(src_c * op.strides_a[d]);
                    } else if (op.pad_mode == PadMode::Zero) {
                        fill_const = true;
                        break;
                    } else {
                        const int mapped = padded_index(static_cast<int>(src_c), static_cast<int>(in_d), op.pad_mode);
                        src_off += static_cast<size_t>(mapped) * static_cast<size_t>(op.strides_a[d]);
                    }
                }
                if (fill_const) {
                    write_pad_const(op.out_ptr, op.out_dtype, idx, op.f0, op.pad_int_value);
                } else {
                    kiri::mem_copy(op.out_ptr + idx * elem_sz, op.in_ptrs[0] + src_off * elem_sz, elem_sz);
                }
            }
            return KIRI_OK;
        }

        case OpKind::BatchNorm: {
            const int B = op.B;
            const int C = op.C_in;
            const size_t S = static_cast<size_t>(op.inner_size);
            const float eps = op.f0;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            const int total_bc = B * C;

            auto run_bc = [&](int bc0, int bc1) {
                const bool fast_f32 = (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32);
                const float* xf = fast_f32 ? reinterpret_cast<const float*>(op.in_ptrs[0]) : nullptr;
                float* yf = fast_f32 ? reinterpret_cast<float*>(op.out_ptr) : nullptr;
                for (int bc = bc0; bc < bc1; ++bc) {
                    const int c = bc % C;
                    const float mean = read_weight_f32(op.w0->ptr, op.w0->dtype, static_cast<size_t>(c));
                    const float var  = read_weight_f32(op.w1->ptr, op.w1->dtype, static_cast<size_t>(c));
                    const float w    = op.w2 ? read_weight_f32(op.w2->ptr, op.w2->dtype, static_cast<size_t>(c)) : 1.0f;
                    const float b    = op.w3 ? read_weight_f32(op.w3->ptr, op.w3->dtype, static_cast<size_t>(c)) : 0.0f;
                    const float scale = w / kiri::math::sqrt(var + eps);
                    const float shift = b - mean * scale;
                    const size_t base = static_cast<size_t>(bc) * S;
                    if (fast_f32) {
                        const float* xr = xf + base;
                        float* yr = yf + base;
                        for (size_t s = 0; s < S; ++s) yr[s] = xr[s] * scale + shift;
                    } else {
#if KIRI_EXEC_WASM_SIMD128
                        if (S >= 4 && scale == scale && shift == shift) {
                            affine_channel_wasm(op, base, S, scale, shift);
                            continue;
                        }
#endif
                        for (size_t s = 0; s < S; ++s) {
                            float v = read_act_f32(op.in_ptrs[0], xdt, base + s);
                            write_act_f32(op.out_ptr, ydt, base + s, v * scale + shift);
                        }
                    }
                }
            };
            if (total_bc >= 4 && static_cast<size_t>(total_bc) * S >= 4096) {
                kiri_parallel_for(total_bc, 1, run_bc);
            } else {
                run_bc(0, total_bc);
            }
            return KIRI_OK;
        }

        case OpKind::GroupNorm: {
            const int B = op.B;
            const int C = op.C_in;
            const int G = op.groups;
            const int c_per_g = C / G;
            const size_t S = static_cast<size_t>(op.inner_size);
            const size_t group_n = static_cast<size_t>(c_per_g) * S;
            const double inv_gn = 1.0 / static_cast<double>(group_n);
            const float eps = op.f0;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            const int total_bg = B * G;

            auto run_bg = [&](int bg0, int bg1) {
                const bool fast_f32 = (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32);
                const float* xf = fast_f32 ? reinterpret_cast<const float*>(op.in_ptrs[0]) : nullptr;
                float* yf = fast_f32 ? reinterpret_cast<float*>(op.out_ptr) : nullptr;
#if KIRI_EXEC_WASM_SIMD128
                auto output = [&](int bg, float mean, float inv_std) {
                    const int c0 = bg % G * c_per_g;
                    const size_t g_base = size_t(bg) * group_n;
                    for (int ci = 0; ci < c_per_g; ++ci) {
                        const int c = c0 + ci;
                        const float w = op.w0 ? read_weight_f32(op.w0->ptr, op.w0->dtype, static_cast<size_t>(c)) : 1.0f;
                        const float bv = op.w1 ? read_weight_f32(op.w1->ptr, op.w1->dtype, static_cast<size_t>(c)) : 0.0f;
                        const float sc = inv_std * w;
                        const float sh = bv - mean * sc;
                        const size_t c_base = g_base + static_cast<size_t>(ci) * S;
                        affine_channel_wasm(op, c_base, S, sc, sh);
                    }
                };
                for (; bg1 - bg0 >= 4; bg0 += 4) {
                    float mean[4], inv[4];
                    if (!norm_stats_wasm<true>(op, size_t(bg0) * group_n, group_n, inv_gn, mean, inv)) break;
                    for (int r = 0; r < 4; ++r) output(bg0 + r, mean[r], inv[r]);
                }
#endif
                for (int bg = bg0; bg < bg1; ++bg) {
                    const int b = bg / G;
                    const int g = bg % G;
                    const int c0 = g * c_per_g;
                    const size_t g_base = (static_cast<size_t>(b) * C + c0) * S;

                    double sum = 0.0;
                    if (fast_f32) {
                        const float* xg = xf + g_base;
                        for (size_t i = 0; i < group_n; ++i) sum += static_cast<double>(xg[i]);
                    } else {
                        for (size_t i = 0; i < group_n; ++i) sum += static_cast<double>(read_act_f32(op.in_ptrs[0], xdt, g_base + i));
                    }
                    const float mean = static_cast<float>(sum * inv_gn);

                    double var = 0.0;
                    if (fast_f32) {
                        const float* xg = xf + g_base;
                        for (size_t i = 0; i < group_n; ++i) {
                            double d = static_cast<double>(xg[i] - mean);
                            var += d * d;
                        }
                    } else {
                        for (size_t i = 0; i < group_n; ++i) {
                            double d = static_cast<double>(read_act_f32(op.in_ptrs[0], xdt, g_base + i) - mean);
                            var += d * d;
                        }
                    }
                    const float inv_std = 1.0f / kiri::math::sqrt(static_cast<float>(var * inv_gn) + eps);

                    for (int ci = 0; ci < c_per_g; ++ci) {
                        const int c = c0 + ci;
                        const float w = op.w0 ? read_weight_f32(op.w0->ptr, op.w0->dtype, static_cast<size_t>(c)) : 1.0f;
                        const float bv = op.w1 ? read_weight_f32(op.w1->ptr, op.w1->dtype, static_cast<size_t>(c)) : 0.0f;
                        const float sc = inv_std * w;
                        const float sh = bv - mean * sc;
                        const size_t c_base = g_base + static_cast<size_t>(ci) * S;
                        if (fast_f32) {
                            const float* xc = xf + c_base;
                            float* yc = yf + c_base;
                            for (size_t s = 0; s < S; ++s) yc[s] = xc[s] * sc + sh;
                        } else {
#if KIRI_EXEC_WASM_SIMD128
                            if (S >= 4 && sc == sc && sh == sh) {
                                affine_channel_wasm(op, c_base, S, sc, sh);
                                continue;
                            }
#endif
                            for (size_t s = 0; s < S; ++s) {
                                float v = read_act_f32(op.in_ptrs[0], xdt, c_base + s);
                                write_act_f32(op.out_ptr, ydt, c_base + s, v * sc + sh);
                            }
                        }
                    }
                }
            };
            if (total_bg >= 4 && static_cast<size_t>(total_bg) * group_n >= 4096) {
                kiri_parallel_for(total_bg, 1, run_bg);
            } else {
                run_bg(0, total_bg);
            }
            return KIRI_OK;
        }

        case OpKind::ConvTranspose1d: {
            const int c_in_g = op.C_in / op.groups;
            const int c_out_g = op.C_out / op.groups;
            const uint8_t* wptr = op.w0->ptr;
            const KiriDType wdt = op.w0->dtype;
            const uint8_t* bptr = op.w1 ? op.w1->ptr : nullptr;
            const KiriDType bdt = op.w1 ? op.w1->dtype : KIRI_DTYPE_F32;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            const int total_ch = op.B * op.C_out;

#if KIRI_EXEC_CBLAS
            if (op.winograd_ct_idx >= 0 && op.L_in >= 6) {
                conv_transpose1d_winograd(op, sess.winograd_ct_weights[static_cast<size_t>(op.winograd_ct_idx)], sess.scratch);
                return KIRI_OK;
            }
            if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32 && wdt == KIRI_DTYPE_F32 &&
                bdt == KIRI_DTYPE_F32 && static_cast<uint64_t>(c_in_g) * c_out_g * op.K_w >= 64) {
                const uint64_t rows = static_cast<uint64_t>(c_out_g) * op.K_w;
                constexpr uint64_t kCapFloats = 512u * 1024u / sizeof(float);
                const int tile_l = static_cast<int>(max_val<uint64_t>(1, min_val<uint64_t>(op.L_in, kCapFloats / max_val<uint64_t>(1, rows))));
                conv_transpose1d_blas(op, c_in_g, c_out_g, sess.scratch, tile_l);
                return KIRI_OK;
            }
#endif
#if KIRI_EXEC_WASM_SIMD128
            if (conv_rows_wasm(op, c_in_g, c_out_g)) return KIRI_OK;
#endif
            auto run_ch = [&](int idx0, int idx1) {
                const bool fast_f32 = (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32 && wdt == KIRI_DTYPE_F32);
                const float* xf = fast_f32 ? reinterpret_cast<const float*>(op.in_ptrs[0]) : nullptr;
                float* yf = (ydt == KIRI_DTYPE_F32) ? reinterpret_cast<float*>(op.out_ptr) : nullptr;
                const float* wf = fast_f32 ? reinterpret_cast<const float*>(wptr) : nullptr;

                for (int bc = idx0; bc < idx1; ++bc) {
                    const int b = bc / op.C_out;
                    const int co = bc % op.C_out;
                    const int g = co / c_out_g;
                    const int co_local = co % c_out_g;
                    const int ci_base = g * c_in_g;
                    const float bv = bptr ? read_weight_f32(bptr, bdt, static_cast<size_t>(co)) : 0.0f;
                    const size_t y_base = static_cast<size_t>(bc) * op.L_out;

                    if (fast_f32) {
                        float* y_row = yf + y_base;
                        for (int lo = 0; lo < op.L_out; ++lo) y_row[lo] = bv;
                        for (int ci = 0; ci < c_in_g; ++ci) {
                            const int ci_abs = ci_base + ci;
                            const float* x_row = xf + (static_cast<size_t>(b) * op.C_in + ci_abs) * op.L_in;
                            const float* w_row = wf + (static_cast<size_t>(ci_abs) * c_out_g + co_local) * op.K_w;
                            for (int li = 0; li < op.L_in; ++li) {
                                const float xv = x_row[li];
                                const int lo_origin = li * op.stride_w - op.pad_w;
                                for (int kw = 0; kw < op.K_w; ++kw) {
                                    const int lo = lo_origin + kw * op.dil_w;
                                    if (lo >= 0 && lo < op.L_out) {
                                        y_row[lo] += xv * w_row[kw];
                                    }
                                }
                            }
                        }
                    } else if (ydt == KIRI_DTYPE_F32) {
                        float* y_row = yf + y_base;
                        for (int lo = 0; lo < op.L_out; ++lo) y_row[lo] = bv;
                        for (int ci = 0; ci < c_in_g; ++ci) {
                            const int ci_abs = ci_base + ci;
                            const size_t x_row_base = (static_cast<size_t>(b) * op.C_in + ci_abs) * op.L_in;
                            const size_t w_row_base = (static_cast<size_t>(ci_abs) * c_out_g + co_local) * op.K_w;
                            for (int li = 0; li < op.L_in; ++li) {
                                const float xv = read_act_f32(op.in_ptrs[0], xdt, x_row_base + static_cast<size_t>(li));
                                const int lo_origin = li * op.stride_w - op.pad_w;
                                for (int kw = 0; kw < op.K_w; ++kw) {
                                    const int lo = lo_origin + kw * op.dil_w;
                                    if (lo >= 0 && lo < op.L_out) {
                                        y_row[lo] += xv * read_weight_f32(wptr, wdt, w_row_base + static_cast<size_t>(kw));
                                    }
                                }
                            }
                        }
                    } else {
                        // Gather accumulation in FP32 for F16/BF16 outputs
                        for (int lo = 0; lo < op.L_out; ++lo) {
                            float acc = bv;
                            for (int ci = 0; ci < c_in_g; ++ci) {
                                const int ci_abs = ci_base + ci;
                                const size_t x_row_base = (static_cast<size_t>(b) * op.C_in + ci_abs) * op.L_in;
                                const size_t w_row_base = (static_cast<size_t>(ci_abs) * c_out_g + co_local) * op.K_w;
                                for (int kw = 0; kw < op.K_w; ++kw) {
                                    const int num = lo + op.pad_w - kw * op.dil_w;
                                    if (num >= 0 && (num % op.stride_w) == 0) {
                                        const int li = num / op.stride_w;
                                        if (li < op.L_in) {
                                            float xv = read_act_f32(op.in_ptrs[0], xdt, x_row_base + static_cast<size_t>(li));
                                            acc += xv * read_weight_f32(wptr, wdt, w_row_base + static_cast<size_t>(kw));
                                        }
                                    }
                                }
                            }
                            write_act_f32(op.out_ptr, ydt, y_base + static_cast<size_t>(lo), acc);
                        }
                    }
                }
            };
            if (total_ch >= 4 && static_cast<size_t>(total_ch) * op.L_out * op.K_w >= 4096) {
                kiri_parallel_for(total_ch, 1, run_ch);
            } else {
                run_ch(0, total_ch);
            }
            return KIRI_OK;
        }

        case OpKind::Sub: {
            run_elementwise_binary<true>(op, [](auto a, auto b) { return a - b; });
            return KIRI_OK;
        }
        case OpKind::Div: {
            const bool scalar = op.num_inputs == 1;
            auto divide = [&](float a, float b) {
                if (op.flag0) return static_cast<float>(math::floor(static_cast<double>(a) / b));
                return op.flag1 ? math::trunc(a / b) : a / b;
            };
            if (is_float_dtype(op.in_dtypes[0]) && (scalar || is_float_dtype(op.in_dtypes[1]))) {
                if (scalar) run_elementwise_unary(op, [&](float v) { return divide(v, op.f0); });
                else if (!op.flag0 && !op.flag1)
                    run_elementwise_binary<true>(op, [](auto a, auto b) { return a / b; });
                else run_elementwise_binary(op, divide);
                return KIRI_OK;
            }
            for (size_t i = 0; i < op.out_numel; ++i) {
                size_t ia = i, ib = i;
                if (!scalar) {
                    ia = ib = 0;
                    for (int d = 0; d < op.ndim; ++d) {
                        const size_t coord = (i / op.out_strides[d]) % op.shape[d];
                        ia += coord * op.strides_a[d];
                        ib += coord * op.strides_b[d];
                    }
                }
                if (is_float_dtype(op.out_dtype)) {
                    auto get = [&](int input, size_t index) {
                        const auto dt = op.in_dtypes[input];
                        return is_float_dtype(dt) ? read_act_f32(op.in_ptrs[input], dt, index)
                            : static_cast<float>(read_index_i64(op.in_ptrs[input], dt, index));
                    };
                    write_act_f32(op.out_ptr, op.out_dtype, i, divide(get(0, ia), scalar ? op.f0 : get(1, ib)));
                } else {
                    const auto a = read_index_i64(op.in_ptrs[0], op.in_dtypes[0], ia);
                    const auto b = scalar ? op.int_divisor : read_index_i64(op.in_ptrs[1], op.in_dtypes[1], ib);
                    if (b == 0 || (a == -max_int64() - 1 && b == -1)) return KIRI_ERR_INVALID_ARG;
                    const int64_t q = a / b;
                    const bool adjust = op.flag0 && ((a < 0) != (b < 0)) && a % b != 0;
                    write_integer(op.out_ptr, op.out_dtype, i, q - adjust);
                }
            }
            return KIRI_OK;
        }
        case OpKind::Neg: {
#if KIRI_EXEC_WASM_SIMD128
            if (op.in_dtypes[0] != KIRI_DTYPE_F32 || op.out_dtype != KIRI_DTYPE_F32) {
                unary4_wasm(op, [](v128_t v) { return wasm_f32x4_neg(v); });
                return KIRI_OK;
            }
#endif
            run_elementwise_unary(op, [](float v) { return -v; });
            return KIRI_OK;
        }
        case OpKind::Exp: {
#if KIRI_EXEC_WASM_SIMD128
            unary4_wasm(op, [](v128_t v) { return math::exp_f32x4(v); });
#else
            run_elementwise_unary(op, [](float v) { return kiri::math::exp(v); });
#endif
            return KIRI_OK;
        }
        case OpKind::Log: {
#if KIRI_EXEC_WASM_SIMD128
            unary4_wasm(op, [](v128_t v) { return math::log_f32x4(v); });
#else
            run_elementwise_unary(op, [](float v) { return kiri::math::log(v); });
#endif
            return KIRI_OK;
        }
        case OpKind::Sqrt: {
#if KIRI_EXEC_WASM_SIMD128
            unary4_wasm(op, [](v128_t v) { return wasm_f32x4_sqrt(v); });
#else
            run_elementwise_unary(op, [](float v) { return kiri::math::sqrt(v); });
#endif
            return KIRI_OK;
        }
        case OpKind::Tanh: {
#if KIRI_EXEC_WASM_SIMD128
            unary4_wasm(op, [](v128_t v) { return math::tanh_f32x4(v); });
#else
            run_elementwise_unary(op, [](float v) { return kiri::math::tanh(v); });
#endif
            return KIRI_OK;
        }
        case OpKind::Sin: {
#if KIRI_EXEC_WASM_SIMD128
            unary4_wasm(op, [](v128_t v) { return math::sincos_f32x4<false>(v); });
#else
            run_elementwise_unary(op, [](float v) { return static_cast<float>(kiri::math::sin(static_cast<double>(v))); });
#endif
            return KIRI_OK;
        }
        case OpKind::Cos: {
#if KIRI_EXEC_WASM_SIMD128
            unary4_wasm(op, [](v128_t v) { return math::sincos_f32x4<true>(v); });
#else
            run_elementwise_unary(op, [](float v) { return static_cast<float>(kiri::math::cos(static_cast<double>(v))); });
#endif
            return KIRI_OK;
        }
        case OpKind::Snake1d: {
            const auto& sh = sess.runtime_shapes[op.in_tensor_idx[0]];
            const int64_t B = sh.dims[0], C = sh.dims[1], L = sh.dims[2];
            const KiriDType xdt = op.in_dtypes[0], ydt = op.out_dtype;
            const uint8_t* xptr = op.in_ptrs[0];
            uint8_t* yptr = op.out_ptr;
            const int64_t total_bc = B * C;
            auto run_bc = [&](int64_t i0, int64_t i1) {
                for (int64_t bc = i0; bc < i1; ++bc) {
                    const int64_t c = bc % C;
                    const float a = read_weight_f32(op.w0->ptr, op.w0->dtype, static_cast<size_t>(c));
                    const float inv_a = 1.0f / (a + 1e-9f);
                    const size_t base = static_cast<size_t>(bc * L);
#if KIRI_EXEC_WASM_SIMD128
                    if (L >= 4) {
                        unary4_wasm(op, base, base + L, [&](v128_t v) {
                            const auto arg = wasm_f32x4_mul(wasm_f32x4_splat(a), v);
                            const auto sine = math::sincos_f32x4<false>(arg);
                            const auto sq = wasm_f32x4_mul(sine, sine);
                            return wasm_f32x4_add(v, wasm_f32x4_mul(sq, wasm_f32x4_splat(inv_a)));
                        });
                        continue;
                    }
#endif
                    if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                        const float* xf = reinterpret_cast<const float*>(xptr) + base;
                        float* yf = reinterpret_cast<float*>(yptr) + base;
#if !defined(__wasm__)
                        kiri_cpu::snake1d_f32(xf, yf, L, a, inv_a);
#else
                        for (int64_t l = 0; l < L; ++l) {
                            const float v = xf[l];
                            const float s = static_cast<float>(kiri::math::sin(static_cast<double>(a * v)));
                            yf[l] = v + (s * s) * inv_a;
                        }
#endif
                    } else {
                        for (int64_t l = 0; l < L; ++l) {
                            const float v = read_act_f32(xptr, xdt, base + static_cast<size_t>(l));
                            const float s = static_cast<float>(kiri::math::sin(static_cast<double>(a * v)));
                            write_act_f32(yptr, ydt, base + static_cast<size_t>(l), v + (s * s) * inv_a);
                        }
                    }
                }
            };
            if (total_bc >= 4 && total_bc * L >= 16384) kiri_parallel_for(static_cast<int>(total_bc), 1, [&](int a, int b) { run_bc(a, b); });
            else run_bc(0, total_bc);
            return KIRI_OK;
        }
        case OpKind::Constant: {
            const size_t n = op.out_numel;
            if (op.w0->dtype == op.out_dtype) {
                kiri::mem_copy(op.out_ptr, op.w0->ptr, n * dtype_nbytes(op.out_dtype));
            } else {
                for (size_t i = 0; i < n; ++i) {
                    write_act_f32(op.out_ptr, op.out_dtype, i, read_weight_f32(op.w0->ptr, op.w0->dtype, i));
                }
            }
            return KIRI_OK;
        }
        case OpKind::Sigmoid: {
#if KIRI_EXEC_WASM_SIMD128
            sigmoid_gate(nullptr, op.in_ptrs[0], nullptr, op.out_ptr, static_cast<int>(op.out_numel),
                         op.in_dtypes[0], op.out_dtype);
#else
            run_elementwise_unary(op, [](float v) { return 1.0f / (1.0f + kiri::math::exp(-v)); });
#endif
            return KIRI_OK;
        }
        case OpKind::Pow: {
            if (op.flag0 && op.num_inputs >= 2) {
                run_elementwise_binary(op, [](float a, float b) { return kiri::math::pow(a, b); });
            } else {
                const float e = op.f0;
                if (e == 2.0f) {
                    run_elementwise_unary(op, [](float v) { return v * v; });
                } else if (e == -1.0f) {
                    run_elementwise_unary(op, [](float v) { return 1.0f / v; });
                } else {
                    run_elementwise_unary(op, [e](float v) { return kiri::math::pow(v, e); });
                }
            }
            return KIRI_OK;
        }

        case OpKind::Gather: {
            const KiriDType ddt = op.in_dtypes[0];
            const KiriDType idt = op.in_dtypes[1];
            const KiriDType odt = op.out_dtype;
            const int64_t axis_dim = op.in_axis_dim;

            if (op.flag0) {
                // PyTorch torch.gather mode
                const int nd = op.ndim;
                const size_t n = op.out_numel;
                const size_t elem_sz = dtype_nbytes(odt);
                const bool same_dt = (ddt == odt);
                for (size_t idx = 0; idx < n; ++idx) {
                    int64_t g_idx = read_index_i64(op.in_ptrs[1], idt, idx);
                    if (g_idx < 0) g_idx += axis_dim;
                    if (g_idx < 0 || g_idx >= axis_dim) return KIRI_ERR_INVALID_ARG;
                    size_t rem = idx;
                    size_t src = 0;
                    for (int d = 0; d < nd; ++d) {
                        size_t coord = rem / static_cast<size_t>(op.out_strides[d]);
                        rem %= static_cast<size_t>(op.out_strides[d]);
                        size_t use_c = (d == op.axis) ? static_cast<size_t>(g_idx) : coord;
                        src += use_c * static_cast<size_t>(op.strides_a[d]);
                    }
                    if (same_dt) {
                        kiri::mem_copy(op.out_ptr + idx * elem_sz, op.in_ptrs[0] + src * elem_sz, elem_sz);
                    } else {
                        write_act_f32(op.out_ptr, odt, idx, read_act_f32(op.in_ptrs[0], ddt, src));
                    }
                }
            } else {
                // ONNX Gather / NumPy take mode
                const int64_t outer = op.outer_size;
                const int64_t inner = op.inner_size;
                const int64_t M = op.M;
                const size_t elem_sz = dtype_nbytes(odt);
                const bool same_dt = (ddt == odt);
                const size_t inner_bytes = static_cast<size_t>(inner) * elem_sz;

                for (int64_t o = 0; o < outer; ++o) {
                    for (int64_t m = 0; m < M; ++m) {
                        int64_t g_idx = read_index_i64(op.in_ptrs[1], idt, static_cast<size_t>(m));
                        if (g_idx < 0) g_idx += axis_dim;
                        if (g_idx < 0 || g_idx >= axis_dim) return KIRI_ERR_INVALID_ARG;
                        const size_t src_off = static_cast<size_t>((o * axis_dim + g_idx) * inner);
                        const size_t dst_off = static_cast<size_t>((o * M + m) * inner);
                        if (same_dt) {
                            kiri::mem_copy(op.out_ptr + dst_off * elem_sz,
                                           op.in_ptrs[0] + src_off * elem_sz,
                                           inner_bytes);
                        } else {
                            for (int64_t k = 0; k < inner; ++k) {
                                float v = read_act_f32(op.in_ptrs[0], ddt, src_off + static_cast<size_t>(k));
                                write_act_f32(op.out_ptr, odt, dst_off + static_cast<size_t>(k), v);
                            }
                        }
                    }
                }
            }
            return KIRI_OK;
        }

        case OpKind::Where: {
            const size_t n = op.out_numel;
            const KiriDType dtc = op.in_dtypes[0];
            const size_t width = dtype_nbytes(op.out_dtype);
            const bool no_bcast = (op.in_numels[0] == n && op.in_numels[1] == n && op.in_numels[2] == n);

            if (!KIRI_EXEC_WASM_SIMD128 && no_bcast && op.out_dtype == KIRI_DTYPE_F32) {
                const float* a = reinterpret_cast<const float*>(op.in_ptrs[1]);
                const float* b = reinterpret_cast<const float*>(op.in_ptrs[2]);
                float* out = reinterpret_cast<float*>(op.out_ptr);
                for (size_t i = 0; i < n; ++i) {
                    out[i] = read_cond_bool(op.in_ptrs[0], dtc, i) ? a[i] : b[i];
                }
                return KIRI_OK;
            }
            BroadcastSpans<3> spans(op);
            for (size_t dst = 0; dst < n; dst += spans.width, spans.next()) {
                if (!spans.step[0]) {
                    const int j = read_cond_bool(op.in_ptrs[0], dtc, spans.offset[0]) ? 1 : 2;
                    if (spans.step[j]) {
                        mem_copy(op.out_ptr + dst * width, op.in_ptrs[j] + spans.offset[j] * width,
                                 spans.width * width);
                        continue;
                    }
                }
                size_t i = 0;
#if KIRI_EXEC_WASM_SIMD128
                if (spans.width >= 4) {
                    if (width == 4) i = where_span_wasm<4>(op, spans, dst);
                    else if (width == 2) i = where_span_wasm<2>(op, spans, dst);
                    else if (width == 1) i = where_span_wasm<1>(op, spans, dst);
                    else if (width == 8) i = where_span_wasm<8>(op, spans, dst);
                }
#endif
                for (; i < spans.width; ++i) {
                    const auto cond = spans.offset[0] + i * spans.step[0];
                    const int j = read_cond_bool(op.in_ptrs[0], dtc, cond) ? 1 : 2;
                    const auto src = spans.offset[j] + i * spans.step[j];
                    mem_copy(op.out_ptr + (dst + i) * width, op.in_ptrs[j] + src * width, width);
                }
            }
            return KIRI_OK;
        }

        case OpKind::AvgPool1d:
        case OpKind::MaxPool1d: {
            const bool is_avg = (op.kind == OpKind::AvgPool1d);
            const bool count_pad = op.flag0;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            const int total_ch = op.B * op.C_in;

            auto run_ch = [&](int bc0, int bc1) {
                const bool fast_f32 = (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32);
                const float* xf = fast_f32 ? reinterpret_cast<const float*>(op.in_ptrs[0]) : nullptr;
                float* yf = fast_f32 ? reinterpret_cast<float*>(op.out_ptr) : nullptr;
                for (int bc = bc0; bc < bc1; ++bc) {
                    const size_t x_base = static_cast<size_t>(bc) * op.L_in;
                    const size_t y_base = static_cast<size_t>(bc) * op.L_out;
                    for (int lo = 0; lo < op.L_out; ++lo) {
                        const int li0 = lo * op.stride_w - op.pad_w;
#if KIRI_EXEC_WASM_SIMD128
                        if (lo + 4 <= op.L_out &&
                            (is_avg ? pool4_wasm<true>(op, x_base, y_base + lo, li0, 0, false)
                                    : pool4_wasm<false>(op, x_base, y_base + lo, li0, 0, false))) {
                            lo += 3;
                            continue;
                        }
#endif
                        float out_v = 0.0f;
                        if (is_avg) {
                            double sum = 0.0;
                            int valid = 0;
                            for (int kw = 0; kw < op.K_w; ++kw) {
                                int li = li0 + kw * op.dil_w;
                                if (li >= 0 && li < op.L_in) {
                                    float xv = fast_f32 ? xf[x_base + li] : read_act_f32(op.in_ptrs[0], xdt, x_base + static_cast<size_t>(li));
                                    sum += static_cast<double>(xv);
                                    ++valid;
                                }
                            }
                            // Ceil mode can extend beyond the explicit right padding.
                            int denom = count_pad ? min_val(op.K_w, op.L_in + op.pad_w - li0) : max_val(1, valid);
                            out_v = static_cast<float>(sum / static_cast<double>(denom));
                        } else {
                            float mx = -kiri::inf_f32();
                            for (int kw = 0; kw < op.K_w; ++kw) {
                                int li = li0 + kw * op.dil_w;
                                if (li >= 0 && li < op.L_in) {
                                    float xv = fast_f32 ? xf[x_base + li] : read_act_f32(op.in_ptrs[0], xdt, x_base + static_cast<size_t>(li));
                                    if (xv > mx) mx = xv;
                                }
                            }
                            out_v = mx;
                        }
                        if (fast_f32) yf[y_base + lo] = out_v;
                        else write_act_f32(op.out_ptr, ydt, y_base + static_cast<size_t>(lo), out_v);
                    }
                }
            };
            if (total_ch >= 4 && static_cast<size_t>(total_ch) * op.L_out >= 4096) {
                kiri_parallel_for(total_ch, 1, run_ch);
            } else {
                run_ch(0, total_ch);
            }
            return KIRI_OK;
        }

        case OpKind::AvgPool2d:
        case OpKind::MaxPool2d: {
            const bool is_avg = (op.kind == OpKind::AvgPool2d);
            const bool count_pad = op.flag0;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            const int total_ch = op.B * op.C_in;
            const size_t x_hw = static_cast<size_t>(op.H_in) * op.W_in;
            const size_t y_hw = static_cast<size_t>(op.H_out) * op.W_out;

            auto run_ch = [&](int bc0, int bc1) {
                const bool fast_f32 = (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32);
                const float* xf = fast_f32 ? reinterpret_cast<const float*>(op.in_ptrs[0]) : nullptr;
                float* yf = fast_f32 ? reinterpret_cast<float*>(op.out_ptr) : nullptr;
                for (int bc = bc0; bc < bc1; ++bc) {
                    const size_t x_base = static_cast<size_t>(bc) * x_hw;
                    const size_t y_base = static_cast<size_t>(bc) * y_hw;
                    for (int ho = 0; ho < op.H_out; ++ho) {
                        const int hi0 = ho * op.stride_h - op.pad_h;
                        for (int wo = 0; wo < op.W_out; ++wo) {
                            const int wi0 = wo * op.stride_w - op.pad_w;
#if KIRI_EXEC_WASM_SIMD128
                            if (wo + 4 <= op.W_out &&
                                (is_avg ? pool4_wasm<true>(op, x_base, y_base + size_t(ho) * op.W_out + wo, wi0, hi0, true)
                                        : pool4_wasm<false>(op, x_base, y_base + size_t(ho) * op.W_out + wo, wi0, hi0, true))) {
                                wo += 3;
                                continue;
                            }
#endif
                            float out_v = 0.0f;
                            if (is_avg) {
                                double sum = 0.0;
                                int valid = 0;
                                for (int kh = 0; kh < op.K_h; ++kh) {
                                    const int hi = hi0 + kh * op.dil_h;
                                    if (hi < 0 || hi >= op.H_in) continue;
                                    const size_t row_off = x_base + static_cast<size_t>(hi) * op.W_in;
                                    for (int kw = 0; kw < op.K_w; ++kw) {
                                        const int wi = wi0 + kw * op.dil_w;
                                        if (wi >= 0 && wi < op.W_in) {
                                            float xv = fast_f32 ? xf[row_off + wi] : read_act_f32(op.in_ptrs[0], xdt, row_off + static_cast<size_t>(wi));
                                            sum += static_cast<double>(xv);
                                            ++valid;
                                        }
                                    }
                                }
                                int denom = op.divisor_override;
                                if (!denom) {
                                    denom = count_pad ? min_val(op.K_h, op.H_in + op.pad_h - hi0)
                                                        * min_val(op.K_w, op.W_in + op.pad_w - wi0)
                                                      : max_val(1, valid);
                                }
                                out_v = static_cast<float>(sum / static_cast<double>(denom));
                            } else {
                                float mx = -kiri::inf_f32();
                                for (int kh = 0; kh < op.K_h; ++kh) {
                                    const int hi = hi0 + kh * op.dil_h;
                                    if (hi < 0 || hi >= op.H_in) continue;
                                    const size_t row_off = x_base + static_cast<size_t>(hi) * op.W_in;
                                    for (int kw = 0; kw < op.K_w; ++kw) {
                                        const int wi = wi0 + kw * op.dil_w;
                                        if (wi >= 0 && wi < op.W_in) {
                                            float xv = fast_f32 ? xf[row_off + wi] : read_act_f32(op.in_ptrs[0], xdt, row_off + static_cast<size_t>(wi));
                                            if (xv > mx) mx = xv;
                                        }
                                    }
                                }
                                out_v = mx;
                            }
                            const size_t y_idx = y_base + static_cast<size_t>(ho) * op.W_out + static_cast<size_t>(wo);
                            if (fast_f32) yf[y_idx] = out_v;
                            else write_act_f32(op.out_ptr, ydt, y_idx, out_v);
                        }
                    }
                }
            };
            if (total_ch >= 2 && static_cast<size_t>(total_ch) * y_hw >= 1024) {
                kiri_parallel_for(total_ch, 1, run_ch);
            } else {
                run_ch(0, total_ch);
            }
            return KIRI_OK;
        }

        case OpKind::ReduceSum:
        case OpKind::ReduceMean: {
            const bool is_mean = (op.kind == OpKind::ReduceMean);
            const int64_t D = op.in_axis_dim;
            const int64_t inner = op.inner_size;
            const int64_t total_slices = op.outer_size * inner;
            const double inv_d = is_mean ? (1.0 / static_cast<double>(D)) : 1.0;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;

            auto run_slices = [&](int s0, int s1) {
                const bool fast_f32 = (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32);
                const float* xf = fast_f32 ? reinterpret_cast<const float*>(op.in_ptrs[0]) : nullptr;
                float* yf = fast_f32 ? reinterpret_cast<float*>(op.out_ptr) : nullptr;
                for (int s = s0; s < s1; ++s) {
                    const int64_t o = static_cast<int64_t>(s) / inner;
                    const int64_t in = static_cast<int64_t>(s) % inner;
                    const size_t base = static_cast<size_t>(o * D * inner + in);
#if KIRI_EXEC_WASM_SIMD128
                    if (is_float_dtype(xdt) && s + 4 <= s1 && (inner == 1 || in + 4 <= inner)) {
                        const auto v = reduce4_wasm(op.in_ptrs[0], xdt, base, D, inner, inv_d);
                        if (!wasm_v128_any_true(wasm_f32x4_ne(v, v))) {
                            write_float4_wasm(op.out_ptr, ydt, s, v);
                            s += 3;
                            continue;
                        }
                    }
#endif
                    if (!is_float_dtype(xdt)) {
                        // Use unsigned accumulation for defined two's-complement wrap.
                        uint64_t sum = 0;
                        for (int64_t d = 0; d < D; ++d) {
                            sum += static_cast<uint64_t>(read_index_i64(op.in_ptrs[0], xdt,
                                                        base + static_cast<size_t>(d * inner)));
                        }
                        if (ydt == KIRI_DTYPE_I64) reinterpret_cast<int64_t*>(op.out_ptr)[s] = static_cast<int64_t>(sum);
                        else reinterpret_cast<int32_t*>(op.out_ptr)[s] = static_cast<int32_t>(sum);
                        continue;
                    }
                    double acc = 0.0;
                    if (fast_f32) {
                        for (int64_t d = 0; d < D; ++d) {
                            acc += static_cast<double>(xf[base + static_cast<size_t>(d * inner)]);
                        }
                        yf[s] = static_cast<float>(acc * inv_d);
                    } else {
                        for (int64_t d = 0; d < D; ++d) {
                            acc += static_cast<double>(read_act_f32(op.in_ptrs[0], xdt, base + static_cast<size_t>(d * inner)));
                        }
                        write_act_f32(op.out_ptr, ydt, static_cast<size_t>(s), static_cast<float>(acc * inv_d));
                    }
                }
            };
            if (total_slices >= 16 && total_slices * D >= 4096) {
                kiri_parallel_for(static_cast<int>(total_slices), 4, run_slices);
            } else {
                run_slices(0, static_cast<int>(total_slices));
            }
            return KIRI_OK;
        }

        case OpKind::LogSoftmax: {
            const int64_t D = op.in_axis_dim;
            const int64_t inner = op.inner_size;
            const int64_t total_slices = op.outer_size * inner;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;

            auto run_slices = [&](int s0, int s1) {
                const bool fast_f32 = (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32);
                const float* xf = fast_f32 ? reinterpret_cast<const float*>(op.in_ptrs[0]) : nullptr;
                float* yf = fast_f32 ? reinterpret_cast<float*>(op.out_ptr) : nullptr;
                for (int s = s0; s < s1; ++s) {
                    const int64_t o = static_cast<int64_t>(s) / inner;
                    const int64_t in = static_cast<int64_t>(s) % inner;
                    const size_t base = static_cast<size_t>(o * D * inner + in);
#if KIRI_EXEC_WASM_SIMD128
                    if (inner == 1 && log_softmax_row_wasm(op, base, D)) continue;
                    if (in + 4 <= inner && s + 4 <= s1 &&
                        softmax_columns4_wasm<true>(op, base, D, inner)) {
                        s += 3;
                        continue;
                    }
#endif
                    float mx = -kiri::inf_f32();
                    for (int64_t d = 0; d < D; ++d) {
                        size_t idx = base + static_cast<size_t>(d * inner);
                        float v = fast_f32 ? xf[idx] : read_act_f32(op.in_ptrs[0], xdt, idx);
                        if (v > mx) mx = v;
                    }
                    double sum = 0.0;
                    for (int64_t d = 0; d < D; ++d) {
                        size_t idx = base + static_cast<size_t>(d * inner);
                        float v = fast_f32 ? xf[idx] : read_act_f32(op.in_ptrs[0], xdt, idx);
                        sum += kiri::math::exp(static_cast<double>(v - mx));
                    }
                    const float lse = static_cast<float>(static_cast<double>(mx) + kiri::math::log(sum));
                    for (int64_t d = 0; d < D; ++d) {
                        size_t idx = base + static_cast<size_t>(d * inner);
                        float v = fast_f32 ? xf[idx] : read_act_f32(op.in_ptrs[0], xdt, idx);
                        if (fast_f32) yf[idx] = v - lse;
                        else write_act_f32(op.out_ptr, ydt, idx, v - lse);
                    }
                }
            };
            if (total_slices >= 16 && total_slices * D >= 4096) {
                kiri_parallel_for(static_cast<int>(total_slices), 4, run_slices);
            } else {
                run_slices(0, static_cast<int>(total_slices));
            }
            return KIRI_OK;
        }

        case OpKind::Argmax: {
            const int64_t D = op.in_axis_dim;
            const int64_t inner = op.inner_size;
            const int64_t total_slices = op.outer_size * inner;
            const KiriDType xdt = op.in_dtypes[0];
            int64_t* out_i64 = reinterpret_cast<int64_t*>(op.out_ptr);

            auto run_slices = [&](int s0, int s1) {
                for (int s = s0; s < s1; ++s) {
                    const int64_t o = static_cast<int64_t>(s) / inner;
                    const int64_t in = static_cast<int64_t>(s) % inner;
                    const size_t base = static_cast<size_t>(o * D * inner + in);
#if KIRI_EXEC_WASM_SIMD128
                    if (is_float_dtype(xdt)) {
                        if (inner == 1 && D >= 16) {
                            out_i64[s] = argmax_row_wasm<true>(op.in_ptrs[0], xdt, base, D);
                            continue;
                        }
                        if (in + 4 <= inner && s + 4 <= s1) {
                            argmax_columns4_wasm(op, base, D, inner, out_i64 + s);
                            s += 3;
                            continue;
                        }
                    }
#endif
                    int64_t best_d = 0;
                    if (!is_float_dtype(xdt)) {
                        int64_t best_v = read_index_i64(op.in_ptrs[0], xdt, base);
                        for (int64_t d = 1; d < D; ++d) {
                            const int64_t v = read_index_i64(op.in_ptrs[0], xdt, base + static_cast<size_t>(d * inner));
                            if (v > best_v) { best_v = v; best_d = d; }
                        }
                    } else {
                        float best_v = read_act_f32(op.in_ptrs[0], xdt, base);
                        for (int64_t d = 1; d < D; ++d) {
                            const float v = read_act_f32(op.in_ptrs[0], xdt, base + static_cast<size_t>(d * inner));
                            if (v > best_v || (v != v && best_v == best_v)) { best_v = v; best_d = d; }
                        }
                    }
                    out_i64[s] = best_d;
                }
            };
            if (total_slices >= 16 && total_slices * D >= 4096) {
                kiri_parallel_for(static_cast<int>(total_slices), 4, run_slices);
            } else {
                run_slices(0, static_cast<int>(total_slices));
            }
            return KIRI_OK;
        }

        case OpKind::RelShift: {
            // Exact Conformer / NeMo / Transformer-XL relative positional shift:
            // Pad 1 zero column on left -> view [..., P+1, T] -> drop row 0 -> view [..., T, P] -> slice [..., :L_out].
            // Closed-form exact linear index: lin = T + q * P + k; r = lin / (P + 1); c = lin % (P + 1);
            // value = (c == 0) ? 0 : x[r, c - 1].
            const int64_t outer = op.outer_size;
            const int64_t T = op.T_q;
            const int64_t P = op.L_in;
            const int64_t L_out = op.L_out;
            const int64_t P1 = P + 1;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;

            auto run_outer = [&](int o0, int o1) {
                const bool fast_f32 = (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32);
                const float* xf = fast_f32 ? reinterpret_cast<const float*>(op.in_ptrs[0]) : nullptr;
                float* yf = fast_f32 ? reinterpret_cast<float*>(op.out_ptr) : nullptr;
                for (int o = o0; o < o1; ++o) {
                    const size_t x_base = static_cast<size_t>(o) * static_cast<size_t>(T * P);
                    const size_t y_base = static_cast<size_t>(o) * static_cast<size_t>(T * L_out);
                    for (int64_t q = 0; q < T; ++q) {
                        const int64_t lin_q = T + q * P;
                        const size_t y_row = y_base + static_cast<size_t>(q * L_out);
                        for (int64_t k = 0; k < L_out; ++k) {
                            const int64_t lin = lin_q + k;
                            const int64_t r = lin / P1;
                            const int64_t c = lin % P1;
                            float val = 0.0f;
                            if (c != 0) {
                                const size_t src = x_base + static_cast<size_t>(r * P + (c - 1));
                                val = fast_f32 ? xf[src] : read_act_f32(op.in_ptrs[0], xdt, src);
                            }
                            if (fast_f32) yf[y_row + static_cast<size_t>(k)] = val;
                            else write_act_f32(op.out_ptr, ydt, y_row + static_cast<size_t>(k), val);
                        }
                    }
                }
            };
            if (outer >= 4 && outer * T * L_out >= 4096) {
                kiri_parallel_for(static_cast<int>(outer), 1, run_outer);
            } else {
                run_outer(0, static_cast<int>(outer));
            }
            return KIRI_OK;
        }

        case OpKind::Stft: {
            const FftPlan& plan = sess.fft_plans[static_cast<size_t>(op.fft_plan_idx)];
            const int B = op.B;
            const int L = op.L_in;
            const int n_fft = op.stft_n_fft;
            const int hop = op.stft_hop;
            const int n_frames = op.L_out;
            const int n_bins = n_fft / 2 + 1;
            const bool center = op.flag0;
            const bool normalized = op.flag2;
            const int mode = op.stft_mode; // 0=power, 1=mag, 2=complex
            const int pad = center ? (n_fft / 2) : 0;
            const float norm_scale = normalized ? (1.0f / kiri::math::sqrt(static_cast<float>(n_fft))) : 1.0f;
            const float* win = plan.window.data();
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;

            auto fetch_sample = [&](size_t x_base, int idx) -> float {
                idx = padded_index(idx, L, op.pad_mode);
                if (idx < 0) return 0.0f;
                if (xdt == KIRI_DTYPE_F32) {
                    return reinterpret_cast<const float*>(op.in_ptrs[0])[x_base + static_cast<size_t>(idx)];
                }
                return read_act_f32(op.in_ptrs[0], xdt, x_base + static_cast<size_t>(idx));
            };

            auto process_frame = [&](int b, int f, float* re, float* im) {
                const size_t x_base = static_cast<size_t>(b) * static_cast<size_t>(L);
                const int start = f * hop - pad;
                int n = 0;
#if KIRI_EXEC_WASM_SIMD128
                if (start >= 0 && start <= L - n_fft) {
                    for (; n + 4 <= n_fft; n += 4) {
                        const auto x = read_float4_wasm(op.in_ptrs[0], xdt, x_base + start + n);
                        wasm_v128_store(re + n, wasm_f32x4_mul(x, wasm_v128_load(win + n)));
                        wasm_v128_store(im + n, wasm_f32x4_splat(0.0f));
                    }
                }
#endif
                for (; n < n_fft; ++n) {
                    re[n] = fetch_sample(x_base, start + n) * win[n];
                    im[n] = 0.0f;
                }
                fft_inplace(plan, re, im, false);

                if (mode == 2) {
                    // [B, 2, n_bins, n_frames]
                    const size_t b_stride = 2u * static_cast<size_t>(n_bins) * static_cast<size_t>(n_frames);
                    const size_t ch_stride = static_cast<size_t>(n_bins) * static_cast<size_t>(n_frames);
                    const size_t re_base = static_cast<size_t>(b) * b_stride;
                    const size_t im_base = re_base + ch_stride;
                    for (int k = 0; k < n_bins; ++k) {
                        const size_t off = static_cast<size_t>(k) * n_frames + static_cast<size_t>(f);
                        const float rv = re[k] * norm_scale;
                        const float iv = im[k] * norm_scale;
                        if (ydt == KIRI_DTYPE_F32) {
                            float* yf = reinterpret_cast<float*>(op.out_ptr);
                            yf[re_base + off] = rv;
                            yf[im_base + off] = iv;
                        } else {
                            write_act_f32(op.out_ptr, ydt, re_base + off, rv);
                            write_act_f32(op.out_ptr, ydt, im_base + off, iv);
                        }
                    }
                } else {
                    // [B, n_bins, n_frames]
                    const size_t b_base = static_cast<size_t>(b) * static_cast<size_t>(n_bins) * static_cast<size_t>(n_frames);
                    for (int k = 0; k < n_bins; ++k) {
                        const float rv = re[k] * norm_scale;
                        const float iv = im[k] * norm_scale;
                        const float pwr = rv * rv + iv * iv;
                        const float out_v = (mode == 1) ? kiri::math::sqrt(pwr) : pwr;
                        const size_t idx = b_base + static_cast<size_t>(k) * n_frames + static_cast<size_t>(f);
                        if (ydt == KIRI_DTYPE_F32) {
                            reinterpret_cast<float*>(op.out_ptr)[idx] = out_v;
                        } else {
                            write_act_f32(op.out_ptr, ydt, idx, out_v);
                        }
                    }
                }
            };

            if (plan.work_n <= 1024) {
                const int total_bf = B * n_frames;
                auto run_bf = [&](int i0, int i1) {
                    float re[1024];
                    float im[1024];
                    for (int idx = i0; idx < i1; ++idx) {
                        process_frame(idx / n_frames, idx % n_frames, re, im);
                    }
                };
                if (total_bf >= 8) {
                    kiri_parallel_for(total_bf, 2, run_bf);
                } else {
                    run_bf(0, total_bf);
                }
            } else {
                auto run_b = [&](int b0, int b1) {
                    for (int b = b0; b < b1; ++b) {
                        float* re = sess.scratch + size_t(kSerialFft ? 0 : b) * 2u * plan.work_n;
                        float* im = re + plan.work_n;
                        for (int f = 0; f < n_frames; ++f) {
                            process_frame(b, f, re, im);
                        }
                    }
                };
                if (B >= 2) {
                    kiri_parallel_for(B, 1, run_b);
                } else {
                    run_b(0, B);
                }
            }
            return KIRI_OK;
        }

        case OpKind::Istft: {
            const FftPlan& plan = sess.fft_plans[static_cast<size_t>(op.fft_plan_idx)];
            const int B = op.B;
            const int n_fft = op.stft_n_fft;
            const int hop = op.stft_hop;
            const int n_frames = op.L_in;
            const int n_bins = n_fft / 2 + 1;
            const int out_len = op.L_out;
            const int full_len = n_fft + (n_frames - 1) * hop;
            const bool center = op.flag0;
            const bool is_mag_phase = op.flag2;
            const bool normalized = (op.groups != 0);
            const float norm_scale = normalized ? kiri::math::sqrt(static_cast<float>(n_fft)) : 1.0f;
            const int start = center ? (n_fft / 2) : 0;
            const float* win = plan.window.data();
            const KiriDType dt0 = op.in_dtypes[0];
            const KiriDType dt1 = is_mag_phase ? op.in_dtypes[1] : KIRI_DTYPE_F32;
            const KiriDType ydt = op.out_dtype;

            size_t per_b_floats = 2u * static_cast<size_t>(full_len) + 2u * static_cast<size_t>(plan.work_n);
            per_b_floats = (per_b_floats + 15u) & ~size_t(15u);

            auto run_b = [&](int b0, int b1) {
                for (int b = b0; b < b1; ++b) {
                    float* buf = sess.scratch + size_t(kSerialFft ? 0 : b) * per_b_floats;
                    float* ola = buf;
                    float* wsum = ola + full_len;
                    float* re = wsum + full_len;
                    float* im = re + plan.work_n;
                    kiri::mem_set(ola, 0, static_cast<size_t>(full_len) * sizeof(float));
                    kiri::mem_set(wsum, 0, static_cast<size_t>(full_len) * sizeof(float));

                    const size_t ch_stride = static_cast<size_t>(n_bins) * static_cast<size_t>(n_frames);
                    for (int f = 0; f < n_frames; ++f) {
                        if (!is_mag_phase) {
                            const size_t re_base = static_cast<size_t>(b) * 2u * ch_stride;
                            const size_t im_base = re_base + ch_stride;
                            for (int k = 0; k < n_bins; ++k) {
                                const size_t off = static_cast<size_t>(k) * n_frames + static_cast<size_t>(f);
                                re[k] = read_act_f32(op.in_ptrs[0], dt0, re_base + off) * norm_scale;
                                im[k] = read_act_f32(op.in_ptrs[0], dt0, im_base + off) * norm_scale;
                            }
                        } else {
                            const size_t b_base = static_cast<size_t>(b) * ch_stride;
                            for (int k = 0; k < n_bins; ++k) {
                                const size_t off = b_base + static_cast<size_t>(k) * n_frames + static_cast<size_t>(f);
                                const float mag = read_act_f32(op.in_ptrs[0], dt0, off) * norm_scale;
                                const double ph = static_cast<double>(read_act_f32(op.in_ptrs[1], dt1, off));
#if defined(__wasm__)
                                double sine, cosine;
                                math::sincos_impl(ph, sine, cosine);
                                re[k] = mag * static_cast<float>(cosine);
                                im[k] = mag * static_cast<float>(sine);
#else
                                re[k] = mag * static_cast<float>(kiri::math::cos(ph));
                                im[k] = mag * static_cast<float>(kiri::math::sin(ph));
#endif
                            }
                        }
                        // Conjugate symmetry for real inverse FFT
                        for (int k = n_bins; k < n_fft; ++k) {
                            re[k] = re[n_fft - k];
                            im[k] = -im[n_fft - k];
                        }
                        fft_inplace(plan, re, im, true);

                        const int pos = f * hop;
                        for (int n = 0; n < n_fft; ++n) {
                            const float w = win[n];
                            ola[pos + n]  += re[n] * w;
                            wsum[pos + n] += w * w;
                        }
                    }

                    const size_t y_base = static_cast<size_t>(b) * static_cast<size_t>(out_len);
                    int i = 0;
#if KIRI_EXEC_WASM_SIMD128
                    const int active = min_val(out_len, full_len - start);
                    for (; i + 4 <= active; i += 4) {
                        const auto w = wasm_v128_load(wsum + start + i);
                        const auto v = wasm_f32x4_div(wasm_v128_load(ola + start + i), w);
                        const auto mask = wasm_f32x4_gt(w, wasm_f32x4_splat(1e-11f));
                        write_float4_wasm(op.out_ptr, ydt, y_base + i, wasm_v128_and(v, mask));
                    }
#endif
                    for (; i < out_len; ++i) {
                        const int src_i = start + i;
                        float val = 0.0f;
                        if (src_i >= 0 && src_i < full_len && wsum[src_i] > 1e-11f) {
                            val = ola[src_i] / wsum[src_i];
                        }
                        if (ydt == KIRI_DTYPE_F32) {
                            reinterpret_cast<float*>(op.out_ptr)[y_base + static_cast<size_t>(i)] = val;
                        } else {
                            write_act_f32(op.out_ptr, ydt, y_base + static_cast<size_t>(i), val);
                        }
                    }
                }
            };
            if (B >= 2) {
                kiri_parallel_for(B, 1, run_b);
            } else {
                run_b(0, B);
            }
            return KIRI_OK;
        }

        case OpKind::LengthRegulate: {
            const int B = op.B;
            const int T_in = op.T_q;
            const int D = op.D;
            const KiriDType ddt = op.in_dtypes[1];
            const size_t row_bytes = static_cast<size_t>(D) * dtype_nbytes(op.out_dtype);
            auto duration = [&](int b, int t) -> int64_t {
                const size_t i = static_cast<size_t>(b) * T_in + t;
                if (!is_float_dtype(ddt)) {
                    return clamp_val<int64_t>(read_index_i64(op.in_ptrs[1], ddt, i), 0, op.max_out_t + 1);
                }
                const double value = read_act_f32(op.in_ptrs[1], ddt, i);
                if (!(value > 0.0)) return 0;
                if (value >= static_cast<double>(op.max_out_t + 1)) return op.max_out_t + 1;
                const auto whole = static_cast<int64_t>(value);
                const double fraction = value - static_cast<double>(whole);
                return whole + (fraction > 0.5 || (fraction == 0.5 && (whole & 1)));
            };

            int64_t t_out = op.flag0 ? op.max_out_t : 0;
            for (int b = 0; b < B && !op.flag0; ++b) {
                int64_t sum = 0;
                for (int t = 0; t < T_in; ++t) {
                    sum += duration(b, t);
                    if (sum > op.max_out_t) {
                        if (!op.flag2) return KIRI_ERR_SHAPE;
                        sum = op.max_out_t;
                        break;
                    }
                }
                t_out = max_val(t_out, sum);
            }

            for (int b = 0; b < B; ++b) {
                int64_t cur = 0;
                for (int t = 0; t < T_in && cur < t_out; ++t) {
                    const int64_t d = min_val(duration(b, t), t_out - cur);
                    const uint8_t* src = op.in_ptrs[0] + (static_cast<size_t>(b) * T_in + t) * row_bytes;
                    for (int64_t r = 0; r < d; ++r, ++cur) {
                        mem_copy(op.out_ptr + (static_cast<size_t>(b) * t_out + cur) * row_bytes, src, row_bytes);
                    }
                }
                // Zero-pad any remaining frames if batch elements had different total durations
                if (cur < t_out) {
                    const size_t pad_off = static_cast<size_t>(b) * t_out + cur;
                    kiri::mem_set(op.out_ptr + pad_off * row_bytes, 0, static_cast<size_t>(t_out - cur) * row_bytes);
                }
            }

            // Update runtime output shape & symbolic bindings in-place (ZERO alloc!)
            RuntimeShape& sout = sess.runtime_shapes[op.out_tensor_idx];
            if (!op.flag1) {
                sout.ndim = 3;
                sout.dims[0] = B;
                sout.dims[1] = t_out;
                sout.dims[2] = D;
            } else {
                sout.ndim = 2;
                sout.dims[0] = t_out;
                sout.dims[1] = D;
            }
            op.out_numel = static_cast<size_t>(sout.numel());
            const TensorSymMap& out_smap = sess.tensor_sym_maps[op.out_tensor_idx];
            for (int d = 0; d < sout.ndim && d < out_smap.ndim; ++d) {
                int sym_i = out_smap.sym_idx[d];
                if (sym_i >= 0) {
                    sess.sym_dims[static_cast<size_t>(sym_i)].cur_val = sout.dims[d];
                    sess.sym_dims[static_cast<size_t>(sym_i)].bound = true;
                }
            }
            return KIRI_OK;
        }

        case OpKind::KvCacheUpdate: {
            KvCacheSlot& slot = sess.kv_cache_slots[static_cast<size_t>(op.kv_slot_idx)];
            const RuntimeShape& s0 = sess.runtime_shapes[op.in_tensor_idx[0]];
            const int64_t outer = op.outer_size;
            const int64_t t_new = op.in_axis_dim;
            const int64_t inner = op.inner_size;
            const int64_t max_len = slot.max_len;
            const size_t elem_sz = dtype_nbytes(op.out_dtype);
            const size_t inner_bytes = static_cast<size_t>(inner) * elem_sz;
            const size_t slot_outer_bytes = static_cast<size_t>(max_len) * inner_bytes;
            const size_t in_outer_bytes = static_cast<size_t>(t_new) * inner_bytes;

            auto& layout = slot.layout;
            bool same_shape = slot.cur_len != 0;
            for (int d = 0; d < s0.ndim; ++d) {
                if (d != op.axis && s0.dims[d] != layout.shape.dims[d]) same_shape = false;
            }
            const int64_t previous = same_shape ? slot.cur_len : 0;
            if (!slot.ring && previous + t_new > max_len) return KIRI_ERR_SHAPE;
            if (outer <= 0 || inner <= 0 || t_new < 0) return KIRI_ERR_SHAPE;
            if (slot.pages.table) {
                const int rc = grow_kv_pages(sess, slot, min_val(max_len, previous + t_new));
                if (rc != KIRI_OK) return rc;
            } else if (static_cast<size_t>(outer) > slot.capacity_bytes / slot_outer_bytes) {
                return KIRI_ERR_SHAPE;
            }

            // Mark the session invalid only at the first commit. A failed later
            // operator requires reset, an overflow before any writes does not.
            sess.state_invalid = true;
            layout.shape = s0;
            layout.outer = static_cast<size_t>(outer);
            layout.inner = static_cast<size_t>(inner);
            if (!same_shape || t_new >= max_len) layout.start = 0;
            const int64_t count = min_val(t_new, max_len);
            const int64_t pos = t_new >= max_len ? 0 : (layout.start + previous) % max_len;
            const size_t skip = static_cast<size_t>(t_new - count) * inner_bytes;
            const size_t bytes = static_cast<size_t>(count) * inner_bytes;
            const size_t first = min_val(bytes, static_cast<size_t>(max_len - pos) * inner_bytes);
            if (slot.pages.table) {
                if (!append_kv_pages(slot, static_cast<size_t>(pos), static_cast<size_t>(count),
                                     op.in_ptrs[0] + skip, in_outer_bytes)) return KIRI_ERR_INVALID_ARG;
            } else {
                for (size_t o = 0; o < layout.outer; ++o) {
                    uint8_t* dst = slot.data + o * slot_outer_bytes;
                    const uint8_t* src = op.in_ptrs[0] + o * in_outer_bytes + skip;
                    mem_copy(dst + static_cast<size_t>(pos) * inner_bytes, src, first);
                    if (bytes > first) mem_copy(dst, src + first, bytes - first);
                }
            }
            layout.position = (same_shape ? layout.position : 0) + t_new;
            slot.cur_len = min_val(max_len, previous + t_new);
            if (slot.cur_len == max_len) layout.start = (pos + count) % max_len;
            layout.pending_readback = !slot.pages.table && !layout.materialize;
            if (layout.materialize) slot.copy_to(op.out_ptr);

            // Update runtime output shape & symbolic bindings in-place (ZERO alloc!)
            RuntimeShape& sout = sess.runtime_shapes[op.out_tensor_idx];
            sout = s0;
            sout.dims[op.axis] = slot.cur_len;
            op.out_numel = static_cast<size_t>(sout.numel());
            const TensorSymMap& out_smap = sess.tensor_sym_maps[op.out_tensor_idx];
            for (int d = 0; d < sout.ndim && d < out_smap.ndim; ++d) {
                int sym_i = out_smap.sym_idx[d];
                if (sym_i >= 0) {
                    sess.sym_dims[static_cast<size_t>(sym_i)].cur_val = sout.dims[d];
                    sess.sym_dims[static_cast<size_t>(sym_i)].bound = true;
                }
            }
            return KIRI_OK;
        }
    }
    return KIRI_ERR_UNSUPPORTED;
}

// =========================================================================
// Shared Input Setter (Static & Symbolic Dynamic Shapes, Zero-Alloc)
// =========================================================================

int set_input_impl(
    KiriSession* sess,
    const char* name,
    const void* data,
    KiriDType expected_dtype,
    const int64_t* shape,
    int ndim
) KIRI_ABI_TRY {
    if (!sess || !name || !data) return KIRI_ERR_INVALID_ARG;
    sess->exception_error = nullptr;
    auto it = sess->input_name_to_idx.find(name);
    if (it == sess->input_name_to_idx.end()) {
        sess->last_error = kiri::Str("Input tensor not found: ") + name;
        return KIRI_ERR_NOT_FOUND;
    }
    const size_t tidx = it->second;
    const TensorDesc& td = sess->graph.tensors[tidx];
    const bool convert_i64_to_i32 = (expected_dtype == KIRI_DTYPE_I64 && td.dtype == KIRI_DTYPE_I32);
    if (td.dtype != expected_dtype && !convert_i64_to_i32) {
        sess->last_error = kiri::Str("Input tensor '") + name + "' dtype mismatch";
        return KIRI_ERR_INVALID_ARG;
    }

    RuntimeShape& rs = sess->runtime_shapes[tidx];
    const TensorSymMap& smap = sess->tensor_sym_maps[tidx];
    const int max_nd = static_cast<int>(td.max_shape.size());

    if (shape != nullptr) {
        if (ndim != max_nd) {
            sess->last_error = kiri::Str("Input tensor '") + name + "' rank mismatch";
            return KIRI_ERR_SHAPE;
        }
        for (int i = 0; i < ndim; ++i) {
            const int64_t d = shape[i];
            const int64_t dmax = td.max_shape[static_cast<size_t>(i)];
            const int sym_i = (i < smap.ndim) ? smap.sym_idx[i] : -1;
            if (d <= 0 || d > dmax) {
                sess->last_error = kiri::Str("Input tensor '") + name + "' dim out of bounds [1, max_dim]";
                return KIRI_ERR_SHAPE;
            }
            if (sym_i < 0 && d != dmax) {
                sess->last_error = kiri::Str("Input tensor '") + name + "' static dim mismatch";
                return KIRI_ERR_SHAPE;
            }
        }
    } else if (ndim != 0) {
        sess->last_error = "A null input shape requires ndim = 0";
        return KIRI_ERR_SHAPE;
    }
    rs.ndim = max_nd;
    for (int i = 0; i < max_nd; ++i) rs.dims[i] = shape ? shape[i] : td.max_shape[i];
    if (sess->has_dynamic_dims) sess->shapes_dirty = true;

    const size_t nel = static_cast<size_t>(rs.numel());
    const size_t copy_bytes = nel * dtype_nbytes(td.dtype);
    if (copy_bytes > td.bytes) return KIRI_ERR_SHAPE;
    if (convert_i64_to_i32) {
        const int64_t* src = reinterpret_cast<const int64_t*>(data);
        int32_t* dst = reinterpret_cast<int32_t*>(sess->arena + static_cast<size_t>(td.arena_offset));
        for (size_t i = 0; i < nel; ++i) {
            dst[i] = static_cast<int32_t>(src[i]);
        }
    } else {
        kiri::mem_copy(sess->arena + static_cast<size_t>(td.arena_offset), data, copy_bytes);
    }
    sess->outputs_valid = false;
    sess->last_error.clear();
    return KIRI_OK;
} KIRI_CATCH_SESSION

} // namespace
} // namespace kiri

// =========================================================================
// Official Public C ABI Implementation (`include/kiri_runtime.h`)
// =========================================================================

namespace kiri {
namespace {
#if !defined(__wasm__)
thread_local
#endif
char g_last_load_error[512] = "";

void set_load_error(const char* msg) {
    if (!msg) {
        g_last_load_error[0] = '\0';
        return;
    }
    size_t i = 0;
    for (; i + 1 < sizeof(g_last_load_error) && msg[i] != '\0'; ++i) {
        g_last_load_error[i] = msg[i];
    }
    g_last_load_error[i] = '\0';

}

struct SessionGuard {
    KiriSession* ptr;
    explicit SessionGuard(KiriSession* p) : ptr(p) {}
    ~SessionGuard() { delete ptr; }
    KiriSession* release() { KiriSession* r = ptr; ptr = nullptr; return r; }
};
} // namespace

int execute_temporal_chunk_plan(KiriSession& sess, const TemporalChunkPlan& plan, bool prompt) {
    const GraphIR& g = sess.graph;
    const auto& in_shape = sess.runtime_shapes[plan.in_tensor_idx];
    const int B = static_cast<int>(in_shape.dims[0]);
    const int L = static_cast<int>(in_shape.dims[2]);
    if (L <= 0 || B <= 0) return KIRI_OK;

    const float* full_in = reinterpret_cast<const float*>(
        sess.arena + static_cast<size_t>(g.tensors[plan.in_tensor_idx].arena_offset));
    float* full_out = reinterpret_cast<float*>(
        sess.arena + static_cast<size_t>(g.tensors[plan.out_tensor_idx].arena_offset));
    float* in_buf = reinterpret_cast<float*>(plan.in_buf);
    float* out_buf = reinterpret_cast<float*>(plan.out_buf);

    int rc = KIRI_OK;
    for (int out_s = 0; out_s < L; out_s += plan.chunk_L) {
        const int out_e = min_val(L, out_s + plan.chunk_L);
        const int win_s = max_val(0, out_s - plan.halo_l);
        const int win_e = min_val(L, out_e + plan.halo_r);
        const int W = win_e - win_s;
        if (W <= 0 || W > plan.max_W) { rc = KIRI_ERR_SHAPE; break; }

        // Gather input chunk [B, C_in, W]
        const int total_in = B * plan.C_in;
        for (int bc = 0; bc < total_in; ++bc) {
            mem_copy(in_buf + static_cast<size_t>(bc) * W,
                     full_in + static_cast<size_t>(bc) * L + win_s,
                     static_cast<size_t>(W) * sizeof(float));
        }

        // Temporarily shrink runtime shape L -> W
        sess.runtime_shapes[plan.in_tensor_idx].dims[2] = W;
        sess.runtime_shapes[plan.out_tensor_idx].dims[2] = W;
        for (size_t t : plan.internal_tensors) {
            sess.runtime_shapes[t].dims[2] = W;
        }

        for (size_t oi = plan.start_op; oi <= plan.end_op; ++oi) {
            CompiledOp& op = sess.ops[oi];
            if (op.kind == OpKind::Nop) continue;
            for (int k = 0; k < op.num_inputs; ++k) {
                const size_t tid = op.in_tensor_idx[k];
                op.in_ptrs[k] = (tid == plan.in_tensor_idx)
                    ? plan.in_buf
                    : (sess.arena + static_cast<size_t>(g.tensors[tid].arena_offset));
                op.in_numels[k] = static_cast<size_t>(B) *
                                  static_cast<size_t>(sess.runtime_shapes[tid].dims[1]) *
                                  static_cast<size_t>(W);
            }
            const size_t otid = op.out_tensor_idx;
            op.out_ptr = (otid == plan.out_tensor_idx)
                ? plan.out_buf
                : (sess.arena + static_cast<size_t>(g.tensors[otid].arena_offset));
            op.out_numel = static_cast<size_t>(B) *
                           static_cast<size_t>(sess.runtime_shapes[otid].dims[1]) *
                           static_cast<size_t>(W);
            if (op.kind == OpKind::Conv1d) {
                op.L_in = W;
                op.L_out = W;
            }
            rc = execute_op(sess, op, prompt);
            if (rc != KIRI_OK) break;
        }
        if (rc != KIRI_OK) break;

        // Scatter valid center slice [out_s - win_s, out_e - win_s) to output tensor
        const int off = out_s - win_s;
        const int valid = out_e - out_s;
        const int total_out = B * plan.C_out;
        for (int bc = 0; bc < total_out; ++bc) {
            mem_copy(full_out + static_cast<size_t>(bc) * L + out_s,
                     out_buf + static_cast<size_t>(bc) * W + off,
                     static_cast<size_t>(valid) * sizeof(float));
        }
    }

    // Always restore original arena pointers, lengths, and runtime shapes.
    sess.runtime_shapes[plan.in_tensor_idx].dims[2] = L;
    sess.runtime_shapes[plan.out_tensor_idx].dims[2] = L;
    for (size_t t : plan.internal_tensors) {
        sess.runtime_shapes[t].dims[2] = L;
    }
    for (size_t oi = plan.start_op; oi <= plan.end_op; ++oi) {
        CompiledOp& op = sess.ops[oi];
        if (op.kind == OpKind::Nop) continue;
        for (int k = 0; k < op.num_inputs; ++k) {
            const size_t tid = op.in_tensor_idx[k];
            op.in_ptrs[k] = sess.arena + static_cast<size_t>(g.tensors[tid].arena_offset);
            op.in_numels[k] = static_cast<size_t>(B) *
                              static_cast<size_t>(sess.runtime_shapes[tid].dims[1]) *
                              static_cast<size_t>(L);
        }
        const size_t otid = op.out_tensor_idx;
        op.out_ptr = sess.arena + static_cast<size_t>(g.tensors[otid].arena_offset);
        op.out_numel = static_cast<size_t>(B) *
                       static_cast<size_t>(sess.runtime_shapes[otid].dims[1]) *
                       static_cast<size_t>(L);
        if (op.kind == OpKind::Conv1d) {
            op.L_in = L;
            op.L_out = L;
        }
    }
    return rc;
}

int execute_op_cpu(KiriSession& sess, CompiledOp& op) {
    return execute_op(sess, op);
}
bool propagate_single_op_shape_cpu(KiriSession& sess, size_t oi, Str& error) {
    return propagate_single_op_shape(sess, oi, error);
}
bool propagate_runtime_shapes_cpu(KiriSession& sess) {
    return propagate_runtime_shapes(sess);
}

} // namespace kiri

extern "C" {

KIRI_RT_API int kiri_runtime_abi_version(void) {
    return KIRI_RUNTIME_ABI_VERSION;
}

KIRI_RT_API void kiri_session_options_default(KiriSessionOptions* opts) {
    if (!opts) return;
    kiri::init_default_options(*opts);
}

KIRI_RT_API void kiri_generate_config_default(KiriGenerateConfig* cfg) {
    if (!cfg) return;
    cfg->struct_size = static_cast<uint32_t>(sizeof(KiriGenerateConfig));
    cfg->token_input = "input_ids";
    cfg->pos_input = nullptr;
    cfg->logits_output = "logits";
    cfg->stop_ids = nullptr;
    cfg->num_stop_ids = 0;
    cfg->max_new_tokens = 32;
    cfg->temperature = 0.0f;
    cfg->top_p = 1.0f;
    cfg->top_k = 0;
    cfg->seed = 0;
}

KIRI_RT_API uint32_t kiri_available_backends(void) {
    return kiri::hal::available_backends_mask();
}

KIRI_RT_API const char* kiri_backend_device_name(KiriBackendKind kind) {
    return kiri::hal::device_name(kind);
}

KIRI_RT_API KiriBackendKind kiri_session_backend(const KiriSession* sess) {
    return sess ? sess->active_backend : KIRI_BACKEND_CPU;
}

KIRI_RT_API KiriSession* kiri_session_load(
    const char* graph_json_path,
    const char* weights_safetensors_path,
    const KiriSessionOptions* opts
) KIRI_ABI_TRY {
#if defined(__wasm__)
    (void)graph_json_path;
    (void)weights_safetensors_path;
    (void)opts;
    kiri::set_load_error("kiri_session_load: file I/O unavailable on WASM; use kiri_session_load_memory");
    return nullptr;
#else
    if (!graph_json_path || !weights_safetensors_path) {
        kiri::set_load_error("kiri_session_load: null path argument");
        return nullptr;
    }

    std::ifstream ifs(graph_json_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        kiri::Str msg = kiri::Str("Failed to open graph JSON: ") + graph_json_path;
        kiri::set_load_error(msg.c_str());
        return nullptr;
    }
    std::streamsize sz = ifs.tellg();
    if (sz <= 0 || static_cast<uint64_t>(sz) > kiri::max_buffer_bytes()) {
        kiri::Str msg = kiri::Str("Graph JSON size is invalid: ") + graph_json_path;
        kiri::set_load_error(msg.c_str());
        return nullptr;
    }
    ifs.seekg(0, std::ios::beg);
    kiri::Str json_str(static_cast<size_t>(sz), '\0');
    if (!ifs.read(json_str.data(), sz)) {
        kiri::Str msg = kiri::Str("Failed to read graph JSON: ") + graph_json_path;
        kiri::set_load_error(msg.c_str());
        return nullptr;
    }

    kiri::SessionGuard sess(new KiriSession());
    sess.ptr->options = kiri::resolve_options(opts);
    sess.ptr->active_backend = kiri::hal::select_backend(sess.ptr->options.backend);
    if (sess.ptr->options.num_threads > 0) {
        kiri_cpu_set_num_threads(sess.ptr->options.num_threads);
    }
    kiri::Str err;
    if (!kiri::parse_graph_ir(json_str, sess.ptr->graph, err)) {
        kiri::set_load_error(err.c_str());
        return nullptr;
    }
    if (!sess.ptr->weights.open_file(weights_safetensors_path, err)) {
        kiri::set_load_error(err.c_str());
        return nullptr;
    }
    if (!kiri::compile_session(*sess.ptr, err)) {
        kiri::set_load_error(err.c_str());
        return nullptr;
    }
    kiri::set_load_error("");
    return sess.release();
#endif
} KIRI_CATCH_LOAD

KIRI_RT_API KiriSession* kiri_session_load_memory(
    const uint8_t* graph_json,
    size_t graph_json_len,
    const uint8_t* weights_buf,
    size_t weights_len,
    int copy_weights,
    const KiriSessionOptions* opts
) KIRI_ABI_TRY {
    if (!graph_json || graph_json_len == 0 || !weights_buf || weights_len < 8) {
        kiri::set_load_error("kiri_session_load_memory: invalid buffer arguments");
        return nullptr;
    }

    kiri::SessionGuard sess(new KiriSession());
    sess.ptr->options = kiri::resolve_options(opts);
    sess.ptr->active_backend = kiri::hal::select_backend(sess.ptr->options.backend);
    if (sess.ptr->options.num_threads > 0) {
        kiri_cpu_set_num_threads(sess.ptr->options.num_threads);
    }
    kiri::Str err;
    kiri::StrView json_sv(reinterpret_cast<const char*>(graph_json), graph_json_len);
    if (!kiri::parse_graph_ir(json_sv, sess.ptr->graph, err)) {
        kiri::set_load_error(err.c_str());
        return nullptr;
    }
    if (!sess.ptr->weights.open_memory(weights_buf, weights_len, copy_weights != 0, err)) {
        kiri::set_load_error(err.c_str());
        return nullptr;
    }
    if (!kiri::compile_session(*sess.ptr, err)) {
        kiri::set_load_error(err.c_str());
        return nullptr;
    }
    kiri::set_load_error("");
    return sess.release();
} KIRI_CATCH_LOAD

KIRI_RT_API void kiri_session_free(KiriSession* sess) {
    delete sess;
}

KIRI_RT_API int kiri_session_stats(
    const KiriSession* sess,
    KiriSessionStats* out_stats
) {
    if (!sess || !out_stats) return KIRI_ERR_INVALID_ARG;
    out_stats->struct_size         = static_cast<uint32_t>(sizeof(KiriSessionStats));
    out_stats->backend             = sess->active_backend;
    out_stats->arena_bytes         = sess->arena_bytes;
    const uint64_t max_sz = static_cast<uint64_t>(~size_t{0});
    out_stats->naive_bytes         = sess->graph.naive_bytes > max_sz
                                         ? ~size_t{0}
                                         : static_cast<size_t>(sess->graph.naive_bytes);
    out_stats->weight_mmap_bytes   = sess->weights.total_bytes();
    out_stats->scratch_bytes       = sess->scratch_bytes + sess->w_chunk_bytes + sess->e8_u8_scale_scratch_bytes +
                                     (sess->backend ? sess->backend->device_scratch_bytes() : 0) +
                                     (sess->kernel_scratch ? kiri_cpu::scratch_bytes(*sess->kernel_scratch) : 0);
    out_stats->repacked_bytes      = sess->fusion_stats.repacked_bytes;
    out_stats->num_tensors         = static_cast<uint32_t>(sess->graph.tensors.size());
    out_stats->num_slots           = sess->graph.num_slots;
    out_stats->ops_before          = sess->fusion_stats.ops_before;
    out_stats->ops_after           = sess->fusion_stats.ops_after;
    out_stats->zero_copy_reshapes  = sess->fusion_stats.zero_copy_reshapes;
    out_stats->fused_residual_rms  = sess->fusion_stats.fused_residual_rms;
    out_stats->fused_swiglu        = sess->fusion_stats.fused_swiglu;
    out_stats->fused_horiz_linears = sess->fusion_stats.fused_horiz_linears;
    out_stats->gpu_ops_dispatched  = sess->backend ? sess->backend->gpu_ops_dispatched() : 0u;
    out_stats->cpu_fallback_ops    = sess->backend ? sess->backend->cpu_fallback_ops()
                                                   : sess->fusion_stats.ops_after;
    out_stats->run_alloc_count     = sess->run_alloc_count;
    return KIRI_OK;
}

#if defined(__wasm__)
// Keep the size_t field in the stable C ABI. Its logical sum may exceed
// 4 GiB even though the live activation arena fits in WASM32.
KIRI_RT_API uint64_t kiri_wasm_session_naive_bytes(const KiriSession* sess) {
    return sess ? sess->graph.naive_bytes : 0;
}
#endif

KIRI_RT_API int kiri_session_kv_cache_stats(const KiriSession* sess, KiriKvCacheStats* out) {
    if (!sess || !out) return KIRI_ERR_INVALID_ARG;
    *out = {};
    out->kv_cache_dtype = sess->options.kv_cache_dtype;
    if (!sess->kv_cache_slots.empty()) out->position = sess->kv_cache_slots[0].layout.position;
    for (const auto& slot : sess->kv_cache_slots) {
        out->capacity_bytes += slot.capacity_bytes;
        const auto& p = slot.pages;
        if (p.table) {
            out->page_tokens = kiri::KvPages::tokens;
            out->capacity_pages += p.count;
            out->live_pages += p.live;
            out->live_bytes += p.live * p.page_bytes;
            out->table_bytes += p.count * sizeof(uint8_t*);
        } else {
            out->live_bytes += slot.capacity_bytes;
        }
    }
    return KIRI_OK;
}

KIRI_RT_API int kiri_session_num_inputs(const KiriSession* sess) {
    if (!sess) return 0;
    return static_cast<int>(sess->graph.input_ids.size());
}

KIRI_RT_API int kiri_session_num_outputs(const KiriSession* sess) {
    if (!sess) return 0;
    return static_cast<int>(sess->graph.output_ids.size());
}

static int fill_tensor_info(const KiriSession* sess, const kiri::Vec<int32_t>& ids, int idx, KiriTensorInfo* out_info) {
    if (!sess || !out_info || idx < 0 || static_cast<size_t>(idx) >= ids.size()) return KIRI_ERR_INVALID_ARG;
    const kiri::TensorDesc* td = sess->graph.find_tensor(ids[static_cast<size_t>(idx)]);
    if (!td) return KIRI_ERR_NOT_FOUND;
    out_info->name = td->name.c_str();
    out_info->dtype = td->dtype;
    out_info->ndim = static_cast<int32_t>(td->max_shape.size() < KIRI_MAX_RANK ? td->max_shape.size() : KIRI_MAX_RANK);
    for (int i = 0; i < KIRI_MAX_RANK; ++i) {
        out_info->max_shape[i] = (i < out_info->ndim) ? td->max_shape[static_cast<size_t>(i)] : 0;
    }
    return KIRI_OK;
}

KIRI_RT_API int kiri_session_input_info(const KiriSession* sess, int idx, KiriTensorInfo* out_info) {
    if (!sess) return KIRI_ERR_INVALID_ARG;
    return fill_tensor_info(sess, sess->graph.input_ids, idx, out_info);
}

KIRI_RT_API int kiri_session_output_info(const KiriSession* sess, int idx, KiriTensorInfo* out_info) {
    if (!sess) return KIRI_ERR_INVALID_ARG;
    return fill_tensor_info(sess, sess->graph.output_ids, idx, out_info);
}

KIRI_RT_API int kiri_session_set_input(
    KiriSession* sess,
    const char* name,
    const void* data,
    KiriDType dtype,
    const int64_t* shape,
    int ndim
) {
    return kiri::set_input_impl(sess, name, data, dtype, shape, ndim);
}

static int run_session_impl(KiriSession* sess, bool omit_last_projection, bool prompt = false) KIRI_ABI_TRY {
    if (!sess) return KIRI_ERR_INVALID_ARG;
    sess->outputs_valid = false;
    sess->run_alloc_count = 0;
    kiri_cpu::ScratchScope scratch(sess->kernel_scratch, sess->run_alloc_count);
    sess->exception_error = nullptr;
    sess->last_error.clear();
    if (sess->state_invalid) {
        sess->last_error = "Previous inference failed after a state update. Call reset_state before running again";
        return KIRI_ERR_INVALID_ARG;
    }
    // Bind symbols only after the caller has finished replacing inputs. This
    // permits a change of T between calls, regardless of setter order.
    if (sess->has_dynamic_dims && (sess->shapes_dirty || sess->has_runtime_shape_ops)) {
        for (auto& dim : sess->sym_dims) dim.bound = false;
        for (int32_t id : sess->graph.input_ids) {
            const size_t idx = sess->graph.id_to_index.find(id)->second;
            const auto& rs = sess->runtime_shapes[idx];
            const auto& smap = sess->tensor_sym_maps[idx];
            for (int i = 0; i < rs.ndim; ++i) {
                const int si = smap.sym_idx[i];
                if (si < 0) continue;
                auto& sym = sess->sym_dims[static_cast<size_t>(si)];
                if (sym.bound && sym.cur_val != rs.dims[i]) {
                    sess->last_error = "Conflicting dimensions for shared input symbol '" + sym.name + "'";
                    return KIRI_ERR_SHAPE;
                }
                sym.cur_val = rs.dims[i];
                sym.bound = true;
            }
        }
    }
#if defined(__wasm__)
    const uint64_t allocs_before = kiri_wasm_alloc_count();
#endif

    if (sess->backend != nullptr) {
        int rc = sess->backend->run(*sess);
        if (rc != KIRI_OK) return rc;
#if defined(__wasm__)
        sess->run_alloc_count = kiri_wasm_alloc_count() - allocs_before;
#endif
        sess->state_invalid = false;
        sess->outputs_valid = true;
        return KIRI_OK;
    }

    const size_t n_ops = sess->ops.size();
    const size_t execute_count = n_ops - size_t(omit_last_projection);
    if (sess->has_runtime_shape_ops) {
        // Propagate each op's shape just-in-time so data-dependent runtime shape ops
        // (length_regulate, kv_cache_update) feed live shapes into downstream ops with 0 allocs.
        for (size_t i = 0; i < n_ops; ++i) {
            if (!kiri::propagate_single_op_shape(*sess, i, sess->last_error)) {
                if (sess->last_error.empty()) sess->last_error = "Dynamic runtime shape propagation failed at op #" + kiri::to_str(i);
                return KIRI_ERR_SHAPE;
            }
            // Validate even an unused projection's dynamic shape.
            if (i == execute_count) break;
            int rc = kiri::execute_op(*sess, sess->ops[i], prompt);
            if (rc != KIRI_OK) {
                sess->last_error = "Op #" + kiri::to_str(i) + " failed with status " + kiri::to_str(rc);
                return rc;
            }
        }
        sess->shapes_dirty = false;
    } else {
        if (sess->shapes_dirty) {
            if (!kiri::propagate_runtime_shapes(*sess)) {
                if (sess->last_error.empty()) sess->last_error = "Dynamic runtime shape propagation failed (check dims <= max_shape)";
                return KIRI_ERR_SHAPE;
            }
            sess->shapes_dirty = false;
        }

        for (size_t i = 0; i < execute_count; ++i) {
            if (i < sess->op_to_chunk_plan.size() && sess->op_to_chunk_plan[i] >= 0) {
                const auto& plan = sess->temporal_chunks[static_cast<size_t>(sess->op_to_chunk_plan[i])];
                if (plan.end_op < execute_count) {
                    int rc = kiri::execute_temporal_chunk_plan(*sess, plan, prompt);
                    if (rc != KIRI_OK) {
                        sess->last_error = "Temporal chunk plan starting at op #" + kiri::to_str(i) +
                                           " failed with status " + kiri::to_str(rc);
                        return rc;
                    }
                    i = plan.end_op;
                    continue;
                }
            }
            int rc = kiri::execute_op(*sess, sess->ops[i], prompt);
            if (rc != KIRI_OK) {
                sess->last_error = "Op #" + kiri::to_str(i) + " failed with status " + kiri::to_str(rc);
                return rc;
            }
        }
    }
#if defined(__wasm__)
    sess->run_alloc_count = kiri_wasm_alloc_count() - allocs_before;
#endif
    sess->state_invalid = false;
    sess->outputs_valid = !omit_last_projection;
    return KIRI_OK;
} KIRI_CATCH_SESSION

KIRI_RT_API int kiri_session_run(KiriSession* sess) {
    return run_session_impl(sess, false);
}

KIRI_RT_API int kiri_session_reset_state(KiriSession* sess) {
    if (!sess) return KIRI_ERR_INVALID_ARG;
    sess->state_invalid = false;
    sess->outputs_valid = false;
    sess->exception_error = nullptr;
    sess->last_error.clear();
    for (auto& slot : sess->kv_cache_slots) {
        slot.pages.trim(0);
        slot.cur_len = 0;
        slot.layout.start = slot.layout.position = 0;
    }
    for (auto& slot : sess->licm_slots) {
        slot.valid = false;
        slot.valid_x_bytes = 0;
    }
    if (sess->has_dynamic_dims || sess->has_runtime_shape_ops) {
        sess->shapes_dirty = true;
    }
    if (sess->backend) {
        sess->backend->reset_state(*sess);
    }
    return KIRI_OK;
}

KIRI_RT_API int kiri_session_kv_truncate(KiriSession* sess, int64_t new_len) {
    if (!sess || new_len < 0) return KIRI_ERR_INVALID_ARG;
    if (new_len == 0) {
        return kiri_session_reset_state(sess);
    }
    for (auto& slot : sess->kv_cache_slots) {
        if (new_len < slot.cur_len) {
            slot.pages.trim(static_cast<uint64_t>(new_len));
            slot.cur_len = new_len;
            slot.layout.position = (slot.max_len > 0)
                ? ((slot.layout.start + new_len) % slot.max_len)
                : new_len;
        }
    }
    if (sess->has_dynamic_dims || sess->has_runtime_shape_ops) {
        sess->shapes_dirty = true;
    }
    return KIRI_OK;
}

static int get_output_impl(
    const KiriSession* sess, const char* name, KiriDType dtype,
    const uint8_t** out_ptr, int64_t* out_shape, int* out_ndim,
    uint8_t* copy = nullptr, size_t capacity = 0
) {
    if (!sess || !name) return KIRI_ERR_INVALID_ARG;
    auto it = sess->output_name_to_idx.find(name);
    if (it == sess->output_name_to_idx.end()) return KIRI_ERR_NOT_FOUND;
    const size_t idx = it->second;
    const auto& td = sess->graph.tensors[idx];
    if (td.dtype != dtype || !sess->outputs_valid) return KIRI_ERR_INVALID_ARG;
    const auto& rs = sess->runtime_shapes[idx];
    if (copy || out_ptr) {
        uint8_t* arena = sess->arena + static_cast<size_t>(td.arena_offset);
        const size_t bytes = static_cast<size_t>(rs.numel()) * kiri::dtype_nbytes(dtype);
        if (copy && capacity < bytes) return KIRI_ERR_SHAPE;
        const int id = sess->kv_by_tensor[idx];
        const auto* slot = id >= 0 ? &sess->kv_cache_slots[static_cast<size_t>(id)] : nullptr;
        if (slot && slot->layout.pending_readback) {
            // Write directly to owned outputs. Borrowed outputs are linearized
            // in the arena only once, so an existing borrow stays read-only.
            slot->copy_to(copy ? copy : arena);
            if (!copy) slot->layout.pending_readback = false;
        } else if (copy) {
            kiri::mem_copy(copy, arena, bytes);
        }
        if (out_ptr) *out_ptr = arena;
    }
    if (out_ndim) *out_ndim = rs.ndim;
    if (out_shape) {
        for (int i = 0; i < rs.ndim; ++i) out_shape[i] = rs.dims[i];
    }
    return KIRI_OK;
}

KIRI_RT_API int kiri_session_copy_output(
    const KiriSession* sess, const char* name, KiriDType dtype,
    void* dst, size_t dst_bytes, int64_t* out_shape, int* out_ndim
) {
    return get_output_impl(sess, name, dtype, nullptr, out_shape, out_ndim,
                           static_cast<uint8_t*>(dst), dst_bytes);
}

KIRI_RT_API int kiri_session_get_output(
    const KiriSession* sess,
    const char* name,
    KiriDType dtype,
    const void** out_ptr,
    int64_t* out_shape,
    int* out_ndim
) {
    if (!out_ptr) return KIRI_ERR_INVALID_ARG;
    const uint8_t* data = nullptr;
    int rc = get_output_impl(sess, name, dtype, &data, out_shape, out_ndim);
    if (rc == KIRI_OK) *out_ptr = data;
    return rc;
}

KIRI_RT_API int kiri_session_generate(
    KiriSession* sess,
    const int64_t* prompt_ids,
    int prompt_len,
    const KiriGenerateConfig* cfg,
    int64_t* out_tokens,
    int* out_num_tokens
) KIRI_ABI_TRY {
    if (!sess || !prompt_ids || prompt_len <= 0 || !out_tokens || !out_num_tokens) {
        return KIRI_ERR_INVALID_ARG;
    }
    KiriGenerateConfig dc{};
    kiri_generate_config_default(&dc);
    const KiriGenerateConfig& c = cfg ? *cfg : dc;
    const char* token_input = (c.token_input && c.token_input[0] != '\0') ? c.token_input : "input_ids";
    const char* pos_input = (c.pos_input && c.pos_input[0] != '\0') ? c.pos_input : nullptr;
    const char* logits_output = (c.logits_output && c.logits_output[0] != '\0') ? c.logits_output : "logits";
    if (c.max_new_tokens < 0 || c.num_stop_ids < 0 || (c.num_stop_ids && !c.stop_ids))
        return KIRI_ERR_INVALID_ARG;

    if (sess->backend != nullptr) {
        int grc = sess->backend->generate(*sess, prompt_ids, prompt_len, c, out_tokens, out_num_tokens);
        if (grc != KIRI_ERR_UNSUPPORTED) return grc;
    }

    *out_num_tokens = 0;
    auto tit = sess->input_name_to_idx.find(token_input);
    auto oit = sess->output_name_to_idx.find(logits_output);
    if (tit == sess->input_name_to_idx.end() || oit == sess->output_name_to_idx.end()) {
        return KIRI_ERR_NOT_FOUND;
    }
    const size_t tok_ndim = sess->graph.tensors[tit->second].max_shape.size();
    int64_t tok_shape[KIRI_MAX_RANK] = {};
    for (size_t d = 0; d < tok_ndim && d < KIRI_MAX_RANK; ++d) tok_shape[d] = 1;

    int64_t pos_shape[KIRI_MAX_RANK] = {};
    int pos_ndim = 0;
    if (pos_input) {
        auto pit = sess->input_name_to_idx.find(pos_input);
        if (pit == sess->input_name_to_idx.end()) return KIRI_ERR_NOT_FOUND;
        pos_ndim = static_cast<int>(sess->graph.tensors[pit->second].max_shape.size());
        for (int d = 0; d < pos_ndim && d < KIRI_MAX_RANK; ++d) pos_shape[d] = 1;
    }

    const kiri::TensorDesc& out_td = sess->graph.tensors[oit->second];
    const size_t vocab = out_td.max_shape.empty() ? 1 : static_cast<size_t>(out_td.max_shape.back());
    const uint8_t* logits_ptr = sess->arena + static_cast<size_t>(out_td.arena_offset);

    auto pick_next = [&]() -> int64_t {
        const size_t out_nel = static_cast<size_t>(sess->runtime_shapes[oit->second].numel());
        const size_t base = (out_nel >= vocab) ? (out_nel - vocab) : 0;
#if !defined(__wasm__)
        const auto* row = logits_ptr + base * kiri::dtype_nbytes(out_td.dtype);
        const int selected = kiri_cpu::try_argmax(row, out_td.dtype, vocab);
        if (selected >= 0) return selected;
#elif KIRI_EXEC_WASM_SIMD128
        if (vocab >= 16 && kiri::is_float_dtype(out_td.dtype))
            return kiri::argmax_row_wasm<false>(logits_ptr, out_td.dtype, base, vocab);
#endif
        int64_t best_i = 0;
        float best_v = kiri::read_act_f32(logits_ptr, out_td.dtype, base);
        if (out_td.dtype == KIRI_DTYPE_F32) {
            const float* lp = reinterpret_cast<const float*>(logits_ptr) + base;
            for (size_t i = 1; i < vocab; ++i) {
                if (lp[i] > best_v) {
                    best_v = lp[i];
                    best_i = static_cast<int64_t>(i);
                }
            }
        } else {
            for (size_t i = 1; i < vocab; ++i) {
                const float v = kiri::read_act_f32(logits_ptr, out_td.dtype, base + i);
                if (v > best_v) {
                    best_v = v;
                    best_i = static_cast<int64_t>(i);
                }
            }
        }
        return best_i;
    };

    auto is_stop = [&](int64_t tok) -> bool {
        for (int32_t s = 0; s < c.num_stop_ids; ++s) {
            if (c.stop_ids[s] == tok) return true;
        }
        return false;
    };

    // Intermediate prompt logits are never consumed. Keep all state updates
    // and shape checks, skipping only a final, single-output projection.
    // The last prompt step runs in full even when max_new_tokens is zero.
    bool skip_logits = false;
    if (!sess->backend && !sess->ops.empty()) {
        const auto& last = sess->ops.back();
        using kiri::OpKind;
        skip_logits = last.out_tensor_idx == oit->second && !last.horiz_count &&
                      (last.kind == OpKind::Linear || last.kind == OpKind::W4Linear ||
                       last.kind == OpKind::W8Linear || last.kind == OpKind::E8Linear ||
                       last.kind == OpKind::TrellisLinear);
    }

    int rc = KIRI_OK;
    const int64_t start = sess->kv_cache_slots.empty() ? 0 : sess->kv_cache_slots[0].layout.position;
    int first_step = 0;
#if !defined(__wasm__) || KIRI_EXEC_WASM_SIMD128
    // Keep the final prompt token on the normal step path. This restores
    // single-token input shapes, preserves the visible output and avoids
    // an unnecessary vocabulary projection for the causal prefix.
    if (!sess->backend && sess->prefill_input == tit->second && prompt_len > (KIRI_EXEC_WASM_SIMD128 ? 3 : 16) &&
        sess->graph.input_ids.size() == (pos_input ? 2u : 1u) &&
        (!pos_input || sess->input_name_to_idx.find(pos_input)->second != tit->second)) {
        bool contiguous = true;
        for (const auto& slot : sess->kv_cache_slots) {
            if (slot.layout.materialize || slot.layout.start || prompt_len > slot.max_len - slot.cur_len)
                contiguous = false;
        }
        // The exported input bound is the working-set limit, independent
        // of the KV capacity. Keep absolute RoPE positions across chunks.
        const int chunk = static_cast<int>(sess->graph.tensors[tit->second].max_shape.back());
        if (contiguous && chunk > 1) {
            while (first_step < prompt_len - 1) {
                const int n = kiri::min_val(chunk, prompt_len - 1 - first_step);
                tok_shape[tok_ndim - 1] = n;
                rc = kiri_session_set_input(sess, token_input, prompt_ids + first_step, KIRI_DTYPE_I64,
                                            tok_shape, int(tok_ndim));
                if (rc != KIRI_OK) return rc;
                if (pos_input) {
                    const int64_t offset = start + first_step;
                    rc = kiri_session_set_input(sess, pos_input, &offset, KIRI_DTYPE_I64, pos_shape, pos_ndim);
                    if (rc != KIRI_OK) return rc;
                }
                rc = run_session_impl(sess, skip_logits, n > 1);
                if (rc != KIRI_OK) return rc;
                first_step += n;
            }
            tok_shape[tok_ndim - 1] = 1;
        }
    }
#endif
    for (int i = first_step; i < prompt_len; ++i) {
        int64_t tid = prompt_ids[i];
        rc = kiri_session_set_input(sess, token_input, &tid, KIRI_DTYPE_I64, tok_shape, static_cast<int>(tok_ndim));
        if (rc != KIRI_OK) return rc;
        if (pos_input) {
            int64_t pval = start + i;
            rc = kiri_session_set_input(sess, pos_input, &pval, KIRI_DTYPE_I64, pos_shape, pos_ndim);
            if (rc != KIRI_OK) return rc;
        }
        rc = run_session_impl(sess, skip_logits && i + 1 < prompt_len);
        if (rc != KIRI_OK) return rc;
    }

    int produced = 0;
    int64_t cur_pos = start + prompt_len;
    for (int32_t step = 0; step < c.max_new_tokens; ++step) {
        int64_t next_tok = pick_next();
        out_tokens[produced++] = next_tok;
        if (is_stop(next_tok)) break;
        if (step + 1 >= c.max_new_tokens) break;

        rc = kiri_session_set_input(sess, token_input, &next_tok, KIRI_DTYPE_I64, tok_shape, static_cast<int>(tok_ndim));
        if (rc != KIRI_OK) return rc;
        if (pos_input) {
            rc = kiri_session_set_input(sess, pos_input, &cur_pos, KIRI_DTYPE_I64, pos_shape, pos_ndim);
            if (rc != KIRI_OK) return rc;
        }
        rc = kiri_session_run(sess);
        if (rc != KIRI_OK) return rc;
        cur_pos++;
    }
    *out_num_tokens = produced;
    return KIRI_OK;
} KIRI_CATCH_SESSION

KIRI_RT_API void kiri_speculative_config_default(KiriSpeculativeConfig* cfg) {
    if (!cfg) return;
    cfg->max_new_tokens = 64;
    cfg->draft_tokens = 4;
    cfg->ngram_max = 4;
    cfg->reset_state = 1;
    cfg->stop_ids = nullptr;
    cfg->num_stop_ids = 0;
    cfg->token_input = "input_ids";
    cfg->pos_input = "pos_offset";
    cfg->logits_output = "logits";
    cfg->shortlist_ids = nullptr;
    cfg->shortlist_size = 0;
}

KIRI_RT_API int kiri_session_generate_speculative(
    KiriSession* target_sess,
    KiriSession* draft_sess,
    const int64_t* prompt_ids,
    int prompt_len,
    const KiriSpeculativeConfig* cfg,
    int64_t* out_tokens,
    int* out_num_tokens,
    KiriSpeculativeStats* out_stats
) {
    if (!target_sess || !prompt_ids || prompt_len <= 0 || !out_tokens || !out_num_tokens) {
        return KIRI_ERR_INVALID_ARG;
    }
    KiriSpeculativeConfig dc{};
    kiri_speculative_config_default(&dc);
    const KiriSpeculativeConfig& c = cfg ? *cfg : dc;
    if (c.max_new_tokens < 0 || c.draft_tokens < 1 || c.num_stop_ids < 0 || (c.num_stop_ids && !c.stop_ids)) {
        return KIRI_ERR_INVALID_ARG;
    }
    if (c.shortlist_size < 0 || (c.shortlist_size > 0 && !c.shortlist_ids)) {
        return KIRI_ERR_INVALID_ARG;
    }

    const char* token_input = (c.token_input && c.token_input[0] != '\0') ? c.token_input : "input_ids";
    const char* pos_input = (c.pos_input && c.pos_input[0] != '\0') ? c.pos_input : nullptr;
    const char* logits_output = (c.logits_output && c.logits_output[0] != '\0') ? c.logits_output : "logits";

    if (c.reset_state) {
        int r0 = kiri_session_reset_state(target_sess);
        if (r0 != KIRI_OK) return r0;
        if (draft_sess) {
            int r1 = kiri_session_reset_state(draft_sess);
            if (r1 != KIRI_OK) return r1;
        }
    }

    auto t_tit = target_sess->input_name_to_idx.find(token_input);
    auto t_oit = target_sess->output_name_to_idx.find(logits_output);
    if (t_tit == target_sess->input_name_to_idx.end() || t_oit == target_sess->output_name_to_idx.end()) {
        return KIRI_ERR_NOT_FOUND;
    }
    const size_t t_tok_ndim = target_sess->graph.tensors[t_tit->second].max_shape.size();
    const int t_max_seq = static_cast<int>(target_sess->graph.tensors[t_tit->second].max_shape.back());
    int64_t t_tok_shape[KIRI_MAX_RANK] = {};
    for (size_t d = 0; d < t_tok_ndim && d < KIRI_MAX_RANK; ++d) t_tok_shape[d] = 1;

    int64_t t_pos_shape[KIRI_MAX_RANK] = {};
    int t_pos_ndim = 0;
    if (pos_input) {
        auto pit = target_sess->input_name_to_idx.find(pos_input);
        if (pit != target_sess->input_name_to_idx.end()) {
            t_pos_ndim = static_cast<int>(target_sess->graph.tensors[pit->second].max_shape.size());
            for (int d = 0; d < t_pos_ndim && d < KIRI_MAX_RANK; ++d) t_pos_shape[d] = 1;
        } else {
            pos_input = nullptr;
        }
    }

    const kiri::TensorDesc& t_out_td = target_sess->graph.tensors[t_oit->second];
    const size_t t_vocab = t_out_td.max_shape.empty() ? 1 : static_cast<size_t>(t_out_td.max_shape.back());
    const uint8_t* t_logits_ptr = target_sess->arena + static_cast<size_t>(t_out_td.arena_offset);

    // Optional draft session metadata
    size_t d_tok_ndim = 0;
    int d_max_seq = 1;
    int64_t d_tok_shape[KIRI_MAX_RANK] = {};
    int64_t d_pos_shape[KIRI_MAX_RANK] = {};
    int d_pos_ndim = 0;
    size_t d_vocab = 0;
    const uint8_t* d_logits_ptr = nullptr;
    KiriDType d_out_dtype = KIRI_DTYPE_F32;
    size_t d_out_idx = 0;
    if (draft_sess) {
        auto d_tit = draft_sess->input_name_to_idx.find(token_input);
        auto d_oit = draft_sess->output_name_to_idx.find(logits_output);
        if (d_tit == draft_sess->input_name_to_idx.end() || d_oit == draft_sess->output_name_to_idx.end()) {
            return KIRI_ERR_NOT_FOUND;
        }
        d_tok_ndim = draft_sess->graph.tensors[d_tit->second].max_shape.size();
        d_max_seq = static_cast<int>(draft_sess->graph.tensors[d_tit->second].max_shape.back());
        for (size_t d = 0; d < d_tok_ndim && d < KIRI_MAX_RANK; ++d) d_tok_shape[d] = 1;
        if (pos_input) {
            auto d_pit = draft_sess->input_name_to_idx.find(pos_input);
            if (d_pit != draft_sess->input_name_to_idx.end()) {
                d_pos_ndim = static_cast<int>(draft_sess->graph.tensors[d_pit->second].max_shape.size());
                for (int d = 0; d < d_pos_ndim && d < KIRI_MAX_RANK; ++d) d_pos_shape[d] = 1;
            }
        }
        d_out_idx = d_oit->second;
        const kiri::TensorDesc& d_out_td = draft_sess->graph.tensors[d_out_idx];
        d_vocab = d_out_td.max_shape.empty() ? 1 : static_cast<size_t>(d_out_td.max_shape.back());
        d_logits_ptr = draft_sess->arena + static_cast<size_t>(d_out_td.arena_offset);
        d_out_dtype = d_out_td.dtype;
    }

    auto argmax_row = [](const uint8_t* ptr, KiriDType dt, size_t base, size_t vocab) -> int64_t {
#if !defined(__wasm__)
        const auto* row = ptr + base * kiri::dtype_nbytes(dt);
        const int selected = kiri_cpu::try_argmax(row, dt, vocab);
        if (selected >= 0) return selected;
#endif
        int64_t best_i = 0;
        float best_v = kiri::read_act_f32(ptr, dt, base);
        for (size_t i = 1; i < vocab; ++i) {
            const float v = kiri::read_act_f32(ptr, dt, base + i);
            if (v > best_v) { best_v = v; best_i = static_cast<int64_t>(i); }
        }
        return best_i;
    };

    auto is_stop = [&](int64_t tok) -> bool {
        for (int32_t s = 0; s < c.num_stop_ids; ++s) {
            if (c.stop_ids[s] == tok) return true;
        }
        return false;
    };

    auto run_target_chunk = [&](const int64_t* toks, int n_toks, int64_t pos_val) -> int {
        t_tok_shape[t_tok_ndim - 1] = n_toks;
        int rc = kiri_session_set_input(target_sess, token_input, toks, KIRI_DTYPE_I64, t_tok_shape, static_cast<int>(t_tok_ndim));
        if (rc != KIRI_OK) return rc;
        if (pos_input && t_pos_ndim > 0) {
            rc = kiri_session_set_input(target_sess, pos_input, &pos_val, KIRI_DTYPE_I64, t_pos_shape, t_pos_ndim);
            if (rc != KIRI_OK) return rc;
        }
        return kiri_session_run(target_sess);
    };

    auto run_draft_chunk = [&](const int64_t* toks, int n_toks, int64_t pos_val) -> int {
        d_tok_shape[d_tok_ndim - 1] = n_toks;
        int rc = kiri_session_set_input(draft_sess, token_input, toks, KIRI_DTYPE_I64, d_tok_shape, static_cast<int>(d_tok_ndim));
        if (rc != KIRI_OK) return rc;
        if (pos_input && d_pos_ndim > 0) {
            rc = kiri_session_set_input(draft_sess, pos_input, &pos_val, KIRI_DTYPE_I64, d_pos_shape, d_pos_ndim);
            if (rc != KIRI_OK) return rc;
        }
        return kiri_session_run(draft_sess);
    };

    KiriSpeculativeStats st{};
    *out_num_tokens = 0;

    // 1. Chunked Prefill on target_sess (handles arbitrary prompt_len >= t_max_seq!)
    const int64_t start_pos = target_sess->kv_cache_slots.empty() ? 0 : target_sess->kv_cache_slots[0].cur_len;
    int fed = 0;
    while (fed < prompt_len) {
        const int n = kiri::min_val(t_max_seq > 0 ? t_max_seq : 1, prompt_len - fed);
        int rc = run_target_chunk(prompt_ids + fed, n, start_pos + fed);
        if (rc != KIRI_OK) return rc;
        fed += n;
    }

    if (c.max_new_tokens <= 0) {
        if (out_stats) *out_stats = st;
        return KIRI_OK;
    }

    // Track full token history for N-gram lookup and draft KV synchronization
    kiri::Vec<int64_t> history;
    history.reserve(static_cast<size_t>(prompt_len + c.max_new_tokens + 8));
    for (int i = 0; i < prompt_len; ++i) history.push_back(prompt_ids[i]);

    // First generated token from prefill's last position
    const size_t pf_nel = static_cast<size_t>(target_sess->runtime_shapes[t_oit->second].numel());
    const size_t pf_base = (pf_nel >= t_vocab) ? (pf_nel - t_vocab) : 0;
    int64_t first_tok = argmax_row(t_logits_ptr, t_out_td.dtype, pf_base, t_vocab);
    int produced = 0;
    out_tokens[produced++] = first_tok;
    history.push_back(first_tok);
    if (is_stop(first_tok) || produced >= c.max_new_tokens) {
        *out_num_tokens = produced;
        st.generated_tokens = produced;
        if (out_stats) *out_stats = st;
        return KIRI_OK;
    }

    int64_t cur_kv = start_pos + prompt_len;
    int64_t draft_kv = draft_sess ? (draft_sess->kv_cache_slots.empty() ? 0 : draft_sess->kv_cache_slots[0].cur_len) : 0;
    const int64_t kv_cap = target_sess->kv_cache_slots.empty() ? 1000000 : target_sess->kv_cache_slots[0].max_len;

    kiri::Vec<int64_t> draft_buf;
    kiri::Vec<int64_t> verify_buf;
    draft_buf.reserve(32);
    verify_buf.reserve(32);

    // Adaptive neural-draft controller: scales effective draft depth by rolling EMA acceptance
    // and backs off cleanly when neural draft acceptance is too low (zero slowdown guarantee).
    float neural_ema = 0.65f;
    int neural_cooldown = 0;

    // 2. Speculative Decode Loop (Prompt/N-gram Lookup + Self-Speculative Draft + Batched Verify)
    while (produced < c.max_new_tokens) {
        const int rem_toks = c.max_new_tokens - produced;
        const int rem_kv = static_cast<int>(kv_cap - cur_kv - 1);
        int K = c.draft_tokens;
        if (t_max_seq > 1) K = kiri::min_val(K, t_max_seq - 1);
        else K = 0;
        if (rem_toks - 1 < K) K = rem_toks - 1;
        if (rem_kv < K) K = rem_kv;
        if (K < 0) K = 0;

        // If target doesn't support multi-token verify (t_max_seq <= 1) or K == 0, do 1 normal AR step
        if (K == 0) {
            int64_t last_t = history.back();
            int rc = run_target_chunk(&last_t, 1, cur_kv);
            if (rc != KIRI_OK) return rc;
            st.verify_calls++;
            cur_kv++;
            const size_t nel = static_cast<size_t>(target_sess->runtime_shapes[t_oit->second].numel());
            const size_t base = (nel >= t_vocab) ? (nel - t_vocab) : 0;
            int64_t nt = argmax_row(t_logits_ptr, t_out_td.dtype, base, t_vocab);
            out_tokens[produced++] = nt;
            history.push_back(nt);
            if (is_stop(nt)) break;
            continue;
        }

        draft_buf.clear();
        bool used_neural_draft = false;

        // Fast Path A: Zero-cost Prompt / History N-gram Lookup!
        if (c.ngram_max >= 2 && static_cast<int>(history.size()) >= 3) {
            const int hlen = static_cast<int>(history.size());
            const int max_n = kiri::min_val(c.ngram_max, hlen - 1);
            for (int n = max_n; n >= 2 && draft_buf.empty(); --n) {
                for (int pos = hlen - n - 1; pos >= 0; --pos) {
                    bool match = true;
                    for (int k = 0; k < n; ++k) {
                        if (history[static_cast<size_t>(pos + k)] != history[static_cast<size_t>(hlen - n + k)]) {
                            match = false;
                            break;
                        }
                    }
                    if (match) {
                        // Longer n-gram matches (n >= 3) justify full draft length K;
                        // short 2-gram matches are capped at min(K, 3) to avoid false-hit verify overhead.
                        const int ng_cap = (n >= 3) ? K : kiri::min_val(K, 3);
                        const int take = kiri::min_val(ng_cap, hlen - (pos + n));
                        for (int j = 0; j < take; ++j) {
                            draft_buf.push_back(history[static_cast<size_t>(pos + n + j)]);
                        }
                        if (!draft_buf.empty()) st.ngram_hits++;
                        break;
                    }
                }
            }
        }

        // Fast Path B: Neural Self-Speculative Draft Function (`draft_sess`) with Adaptive Depth
        if (draft_buf.empty() && draft_sess != nullptr) {
            int eff_k = 0;
            if (neural_cooldown > 0) {
                neural_cooldown--;
            } else if (neural_ema >= 0.65f) {
                eff_k = K;
            } else if (neural_ema >= 0.40f) {
                eff_k = kiri::min_val(K, 3);
            } else if (neural_ema >= 0.20f) {
                eff_k = kiri::min_val(K, 2);
            } else {
                // Probe once with 2 tokens after cooldown expires
                eff_k = kiri::min_val(K, 2);
            }
            if (eff_k > 0) {
                used_neural_draft = true;
                // Sync draft KV cache up to `cur_kv` (history[0 .. cur_kv - 1])
                if (draft_kv > cur_kv) {
                    int rc = kiri_session_kv_truncate(draft_sess, cur_kv);
                    if (rc != KIRI_OK) return rc;
                    draft_kv = cur_kv;
                }
                while (draft_kv < cur_kv) {
                    const int sync_n = kiri::min_val(d_max_seq > 0 ? d_max_seq : 1, static_cast<int>(cur_kv - draft_kv));
                    const size_t hist_off = static_cast<size_t>(draft_kv - start_pos);
                    int rc = run_draft_chunk(history.data() + hist_off, sync_n, draft_kv);
                    if (rc != KIRI_OK) return rc;
                    draft_kv += sync_n;
                }
                // Autoregressively generate eff_k draft tokens
                int64_t d_in_tok = history.back();
                for (int j = 0; j < eff_k; ++j) {
                    int rc = run_draft_chunk(&d_in_tok, 1, draft_kv);
                    if (rc != KIRI_OK) return rc;
                    draft_kv++;
                    st.draft_calls++;
                    const size_t d_nel = static_cast<size_t>(draft_sess->runtime_shapes[d_out_idx].numel());
                    const size_t d_base = (d_nel >= d_vocab) ? (d_nel - d_vocab) : 0;
                    int64_t pred = argmax_row(d_logits_ptr, d_out_dtype, d_base, d_vocab);
                    if (c.shortlist_ids && c.shortlist_size > 0 && pred >= 0 && pred < c.shortlist_size) {
                        pred = static_cast<int64_t>(c.shortlist_ids[pred]);
                    }
                    draft_buf.push_back(pred);
                    d_in_tok = pred;
                    if (is_stop(pred)) break;
                }
            }
        }

        // If neither N-gram nor draft proposed anything, fall back to 1 normal target step
        if (draft_buf.empty()) {
            int64_t last_t = history.back();
            int rc = run_target_chunk(&last_t, 1, cur_kv);
            if (rc != KIRI_OK) return rc;
            st.verify_calls++;
            cur_kv++;
            const size_t nel = static_cast<size_t>(target_sess->runtime_shapes[t_oit->second].numel());
            const size_t base = (nel >= t_vocab) ? (nel - t_vocab) : 0;
            int64_t nt = argmax_row(t_logits_ptr, t_out_td.dtype, base, t_vocab);
            out_tokens[produced++] = nt;
            history.push_back(nt);
            if (is_stop(nt)) break;
            continue;
        }

        // Single-shot Batched Verify: feed [last_tok, draft[0], ..., draft[m-1]] (m+1 tokens!)
        const int m = static_cast<int>(draft_buf.size());
        verify_buf.clear();
        verify_buf.push_back(history.back());
        for (int j = 0; j < m; ++j) verify_buf.push_back(draft_buf[static_cast<size_t>(j)]);

        int rc = run_target_chunk(verify_buf.data(), m + 1, cur_kv);
        if (rc != KIRI_OK) return rc;
        st.verify_calls++;
        st.total_proposed += m;

        const size_t v_nel = static_cast<size_t>(target_sess->runtime_shapes[t_oit->second].numel());
        const int n_rows = (t_vocab > 0) ? static_cast<int>(v_nel / t_vocab) : 0;
        if (n_rows < m + 1) {
            return KIRI_ERR_SHAPE; // verify_step must output all (m+1) token logits!
        }

        int n_accept = 0;
        bool mismatched = false;
        bool hit_stop = false;
        for (int j = 0; j < m; ++j) {
            const int64_t target_tok = argmax_row(t_logits_ptr, t_out_td.dtype, static_cast<size_t>(j) * t_vocab, t_vocab);
            if (target_tok == draft_buf[static_cast<size_t>(j)]) {
                out_tokens[produced++] = target_tok;
                history.push_back(target_tok);
                n_accept++;
                st.total_accepted++;
                if (is_stop(target_tok) || produced >= c.max_new_tokens) {
                    hit_stop = true;
                    break;
                }
            } else {
                // Exact corrected token from target — mathematically 100% lossless!
                out_tokens[produced++] = target_tok;
                history.push_back(target_tok);
                mismatched = true;
                if (is_stop(target_tok) || produced >= c.max_new_tokens) {
                    hit_stop = true;
                }
                break;
            }
        }
        if (!mismatched && !hit_stop && produced < c.max_new_tokens) {
            // Bonus token from position `m` (m+1 tokens confirmed in ONE target pass!)
            const int64_t bonus_tok = argmax_row(t_logits_ptr, t_out_td.dtype, static_cast<size_t>(m) * t_vocab, t_vocab);
            out_tokens[produced++] = bonus_tok;
            history.push_back(bonus_tok);
            if (is_stop(bonus_tok)) hit_stop = true;
        }

        // Update adaptive neural-draft EMA and cooldown
        if (used_neural_draft && m > 0) {
            const float step_acc = static_cast<float>(n_accept) / static_cast<float>(m);
            neural_ema = 0.65f * neural_ema + 0.35f * step_acc;
            if (neural_ema < 0.20f) {
                neural_cooldown = 8;
            }
        }

        // Rollback KV cache to exact valid prefix length `cur_kv + n_accept + 1`
        const int64_t new_kv = cur_kv + n_accept + 1;
        rc = kiri_session_kv_truncate(target_sess, new_kv);
        if (rc != KIRI_OK) return rc;
        cur_kv = new_kv;
        if (draft_sess && draft_kv > new_kv) {
            rc = kiri_session_kv_truncate(draft_sess, new_kv);
            if (rc != KIRI_OK) return rc;
            draft_kv = new_kv;
        }

        if (hit_stop) break;
    }

    *out_num_tokens = produced;
    st.generated_tokens = produced;
    if (out_stats) *out_stats = st;
    return KIRI_OK;
}

KIRI_RT_API const char* kiri_session_last_error(const KiriSession* sess) {
    if (!sess) return kiri::g_last_load_error;
    return sess->exception_error ? sess->exception_error : sess->last_error.c_str();
}

} // extern "C"
