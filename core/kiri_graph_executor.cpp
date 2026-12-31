/*
 * kiri_graph_executor.cpp — Static-Arena Graph IR Execution Engine
 *
 * Implements the full public C ABI declared in `include/kiri_runtime.h`:
 *   - Single 64-byte aligned static activation arena allocated at load time
 *     (supports native FP32 and FP16 activation tensors with 2x RAM savings)
 *   - Single 64-byte aligned scratch & weight-conversion chunk buffer allocated at load time
 *   - Pre-compiled flat op table with pre-resolved weight pointers & strides
 *   - Symbolic dynamic dimensions (e.g. sequence length `T`) with zero-realloc shape propagation
 *   - ZERO heap allocations during `kiri_session_run()` (`run_alloc_count == 0`)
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

// =========================================================================
// 64-Byte Aligned Buffer Helpers
// =========================================================================

void* alloc_aligned64(size_t bytes) {
    size_t sz = align_up(bytes == 0 ? 64 : bytes, 64);
    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(sz, 64);
#elif defined(__wasm__)
    uint32_t raw = kiri_wasm_alloc(static_cast<uint32_t>(sz + 64));
    if (raw != 0u) {
        uintptr_t aligned = (static_cast<uintptr_t>(raw) + sizeof(uint32_t) + 63u) & ~uintptr_t(63u);
        reinterpret_cast<uint32_t*>(aligned)[-1] = raw;
        ptr = reinterpret_cast<void*>(aligned);
    }
#else
    if (::posix_memalign(&ptr, 64, sz) != 0) {
        ptr = nullptr;
    }
#endif
    if (ptr) {
        mem_set(ptr, 0, sz);
    }
    return ptr;
}

void free_aligned64(void* ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#elif defined(__wasm__)
    uint32_t raw = reinterpret_cast<const uint32_t*>(ptr)[-1];
    kiri_wasm_free(raw);
#else
    std::free(ptr);
#endif
}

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
#endif
    for (; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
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

// =========================================================================
// BLAS-3 Accelerated Dense Linear (F32 / F16 / BF16 weights + optional bias)
// =========================================================================

static constexpr int KIRI_DENSE_CHUNK_N = 256;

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

    // Parallel fallback when CBLAS is unavailable (e.g. WASM or BLAS-free builds)
    const uint8_t* bptr = b ? b->ptr : nullptr;
    const KiriDType bdt = b ? b->dtype : KIRI_DTYPE_F32;
    auto run_rows = [&](int m0, int m1) {
        if (wdt == KIRI_DTYPE_F32) {
            const float* wf = reinterpret_cast<const float*>(wptr);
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
                for (int n = 0; n < N; ++n) {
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
                for (int n = 0; n < N; ++n) {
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
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float a_val = trans_a ? A[static_cast<size_t>(k) * lda + m]
                                      : A[static_cast<size_t>(m) * lda + k];
                float b_val = trans_b ? B[static_cast<size_t>(n) * ldb + k]
                                      : B[static_cast<size_t>(k) * ldb + n];
                acc += a_val * b_val;
            }
            float& dst = C[static_cast<size_t>(m) * ldc + n];
            dst = (beta == 0.0f) ? (alpha * acc) : (beta * dst + alpha * acc);
        }
    }
#endif
}

enum class ActKind : uint8_t { None = 0, Silu = 1, Gelu = 2, GeluTanh = 3, Relu = 4 };

inline float apply_act(float v, ActKind act) {
    switch (act) {
        case ActKind::Silu:
            return v / (1.0f + kiri::math::exp(-v));
        case ActKind::Gelu:
            return 0.5f * v * (1.0f + kiri::math::erf(v * 0.7071067811865475244f));
        case ActKind::GeluTanh: {
            float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
            return 0.5f * v * (1.0f + kiri::math::tanh(c));
        }
        case ActKind::Relu:
            return v > 0.0f ? v : 0.0f;
        default:
            return v;
    }
}

// =========================================================================
// Symbolic & Runtime Shape Metadata (Zero-Alloc Propagation)
// =========================================================================

struct RuntimeShape {
    int ndim = 0;
    kiri::Arr<int64_t, KIRI_MAX_RANK> dims{};

    int64_t numel() const {
        int64_t n = 1;
        for (int i = 0; i < ndim; ++i) n *= dims[i];
        return n;
    }
};

struct SymDim {
    kiri::Str name;
    int64_t max_val = 0;
    int64_t cur_val = 0;
    bool bound = false;
};

struct TensorSymMap {
    int ndim = 0;
    kiri::Arr<int, KIRI_MAX_RANK> sym_idx{}; // -1 if concrete static dim
    TensorSymMap() { sym_idx.fill(-1); }
};

// =========================================================================
// Pre-Compiled Op Representation (Zero-Alloc Execution)
// =========================================================================

enum class OpKind : uint8_t {
    Linear,
    E8Linear,
    W4Linear,
    W8Linear,
    SharedFwht,
    SharedBasisLinear,
    AffineBypassFfn,
    LicmLinear,
    Matmul,
    Sdpa,
    Conv1d,
    Conv2d,
    ConvTranspose1d,
    Rope,
    Cast,
    LayerNorm,
    RmsNorm,
    BatchNorm,
    GroupNorm,
    Silu,
    Gelu,
    Relu,
    Glu,
    Softmax,
    LogSoftmax,
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Exp,
    Log,
    Sqrt,
    Tanh,
    Sigmoid,
    Pow,
    Scale,
    ResidualAdd,
    Where,
    Gather,
    AvgPool1d,
    MaxPool1d,
    AvgPool2d,
    MaxPool2d,
    ReduceSum,
    ReduceMean,
    Argmax,
    Embedding,
    Transpose,
    Reshape,
    Concat,
    Slice,
    RelShift,
    Stft,
    Istft,
    LengthRegulate,
    KvCacheUpdate,
};

struct LicmSlot {
    uint8_t* x_copy = nullptr;
    uint8_t* y_cache = nullptr;
    size_t max_x_bytes = 0;
    size_t max_y_bytes = 0;
    size_t valid_x_bytes = 0;
    bool valid = false;

    ~LicmSlot() {
        free_aligned64(x_copy);
        free_aligned64(y_cache);
    }
    LicmSlot() = default;
    LicmSlot(const LicmSlot&) = delete;
    LicmSlot& operator=(const LicmSlot&) = delete;
    LicmSlot(LicmSlot&& o) noexcept
        : x_copy(o.x_copy), y_cache(o.y_cache),
          max_x_bytes(o.max_x_bytes), max_y_bytes(o.max_y_bytes),
          valid_x_bytes(o.valid_x_bytes), valid(o.valid) {
        o.x_copy = nullptr; o.y_cache = nullptr;
        o.max_x_bytes = 0; o.max_y_bytes = 0; o.valid_x_bytes = 0; o.valid = false;
    }
    LicmSlot& operator=(LicmSlot&& o) noexcept {
        if (this != &o) {
            free_aligned64(x_copy);
            free_aligned64(y_cache);
            x_copy = o.x_copy; y_cache = o.y_cache;
            max_x_bytes = o.max_x_bytes; max_y_bytes = o.max_y_bytes;
            valid_x_bytes = o.valid_x_bytes; valid = o.valid;
            o.x_copy = nullptr; o.y_cache = nullptr;
            o.max_x_bytes = 0; o.max_y_bytes = 0; o.valid_x_bytes = 0; o.valid = false;
        }
        return *this;
    }
};

struct RopeTable {
    int max_t = 0;
    int half = 0;
    bool valid = false;
    int64_t cached_offset = 0;
    int cached_t = 0;
    kiri::Vec<double> inv_freq; // [half]
    kiri::Vec<float> cos_tab;   // [max_t, half]
    kiri::Vec<float> sin_tab;   // [max_t, half]
};

struct FftPlan {
    int n_fft = 0;
    int log2_n = 0;
    kiri::Vec<int> bitrev;    // [n_fft]
    kiri::Vec<float> cos_tab; // [n_fft / 2]
    kiri::Vec<float> sin_tab; // [n_fft / 2]
    kiri::Vec<float> window;  // [n_fft] centered periodic Hann or custom window
};

struct KvCacheSlot {
    kiri::Str name;
    uint8_t* data = nullptr;
    size_t capacity_bytes = 0;
    KiriDType dtype = KIRI_DTYPE_F32;
    int axis = 2;
    int64_t max_len = 0;
    int64_t cur_len = 0;
    bool ring = false;

    KvCacheSlot() = default;
    ~KvCacheSlot() { free_aligned64(data); }
    KvCacheSlot(const KvCacheSlot&) = delete;
    KvCacheSlot& operator=(const KvCacheSlot&) = delete;
    KvCacheSlot(KvCacheSlot&& o) noexcept
        : name(kiri::move_val(o.name)), data(o.data), capacity_bytes(o.capacity_bytes),
          dtype(o.dtype), axis(o.axis), max_len(o.max_len), cur_len(o.cur_len), ring(o.ring) {
        o.data = nullptr; o.capacity_bytes = 0; o.cur_len = 0;
    }
    KvCacheSlot& operator=(KvCacheSlot&& o) noexcept {
        if (this != &o) {
            free_aligned64(data);
            name = kiri::move_val(o.name);
            data = o.data; capacity_bytes = o.capacity_bytes;
            dtype = o.dtype; axis = o.axis;
            max_len = o.max_len; cur_len = o.cur_len; ring = o.ring;
            o.data = nullptr; o.capacity_bytes = 0; o.cur_len = 0;
        }
        return *this;
    }
};

bool build_fft_plan(int n_fft, int win_length, const TensorView* custom_win, FftPlan& plan) {
    if (n_fft <= 0 || (n_fft & (n_fft - 1)) != 0) return false;
    if (win_length <= 0 || win_length > n_fft) return false;
    plan.n_fft = n_fft;
    plan.log2_n = 0;
    for (int v = n_fft; v > 1; v >>= 1) ++plan.log2_n;

    plan.bitrev.resize(static_cast<size_t>(n_fft));
    for (int i = 0; i < n_fft; ++i) {
        int r = 0;
        int x = i;
        for (int b = 0; b < plan.log2_n; ++b) {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        plan.bitrev[static_cast<size_t>(i)] = r;
    }

    const int half = n_fft / 2;
    plan.cos_tab.resize(static_cast<size_t>(half));
    plan.sin_tab.resize(static_cast<size_t>(half));
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    for (int k = 0; k < half; ++k) {
        double angle = TWO_PI * static_cast<double>(k) / static_cast<double>(n_fft);
        plan.cos_tab[static_cast<size_t>(k)] = static_cast<float>(kiri::math::cos(angle));
        plan.sin_tab[static_cast<size_t>(k)] = static_cast<float>(kiri::math::sin(angle));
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
            double w = 0.5 * (1.0 - kiri::math::cos(TWO_PI * static_cast<double>(i) / static_cast<double>(win_length)));
            plan.window[static_cast<size_t>(left + i)] = static_cast<float>(w);
        }
    }
    return true;
}

void fft_radix2_inplace(const FftPlan& plan, float* re, float* im, bool inverse) {
    const int N = plan.n_fft;
    const int* bitrev = plan.bitrev.data();
    const float* cos_tab = plan.cos_tab.data();
    const float* sin_tab = plan.sin_tab.data();

    for (int i = 0; i < N; ++i) {
        int j = bitrev[i];
        if (i < j) {
            kiri::swap(re[i], re[j]);
            kiri::swap(im[i], im[j]);
        }
    }

    for (int len = 2; len <= N; len <<= 1) {
        const int half = len >> 1;
        const int step = N / len;
        for (int i = 0; i < N; i += len) {
            for (int j = 0; j < half; ++j) {
                const int tidx = j * step;
                const float wr = cos_tab[tidx];
                const float wi = inverse ? sin_tab[tidx] : -sin_tab[tidx];
                const float xr = re[i + j + half];
                const float xi = im[i + j + half];
                const float vr = xr * wr - xi * wi;
                const float vi = xr * wi + xi * wr;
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

struct CompiledOp {
    OpKind kind = OpKind::Linear;

    // Pre-resolved activation pointers & tensor indices in static arena
    static constexpr int MAX_IO = 8;
    uint8_t* in_ptrs[MAX_IO] = {};
    size_t   in_numels[MAX_IO] = {};
    KiriDType in_dtypes[MAX_IO] = {};
    size_t   in_tensor_idx[MAX_IO] = {};
    int      num_inputs = 0;

    uint8_t* out_ptr = nullptr;
    size_t   out_numel = 0;
    KiriDType out_dtype = KIRI_DTYPE_F32;
    size_t   out_tensor_idx = 0;

    // Pre-resolved zero-copy safetensors views
    const TensorView* w0 = nullptr;
    const TensorView* w1 = nullptr;
    const TensorView* w2 = nullptr;
    const TensorView* w3 = nullptr;
    const TensorView* w4 = nullptr;
    const TensorView* w5 = nullptr;
    const TensorView* w6 = nullptr;
    const TensorView* w7 = nullptr;

    // Dimensions & integer attributes
    int M = 0;
    int N = 0;
    int K = 0;
    int R = 0;
    int R2 = 0;
    int k_level = 4;
    int group_blocks = 0;
    int group_size = 0;
    int group_size_2 = 0;
    int block_size = 128;
    int n_head = 0;
    bool flag0 = false; // pre_rotated / symmetric / inverse / gelu_tanh / col_mode / residual / transpose_b / causal / bthd / torch_gather / count_include_pad / center / keepdim / pow_binary / ring
    bool flag1 = false; // u_is_int8 / has_inner_ffn / transpose_a / interleaved / pad_reflect / has_out_len / unbatched
    bool flag2 = false; // normalized / istft_mag_phase / reduce_scalar_1d / rope_has_dyn_pos
    ActKind act = ActKind::Silu;

    // Float attributes
    float f0 = 0.0f; // eps / alpha / scale / rope_theta / exponent

    // Conv1d / Conv2d / ConvTranspose1d / Pooling / SDPA / RoPE params
    int B = 0;
    int C_in = 0;
    int C_out = 0;
    int L_in = 0;
    int L_out = 0;
    int H_in = 0;
    int W_in = 0;
    int H_out = 0;
    int W_out = 0;
    int K_h = 0;
    int K_w = 0;
    int stride_h = 1;
    int stride_w = 1;
    int pad_h = 0;
    int pad_w = 0;
    int output_pad_w = 0;
    int dil_h = 1;
    int dil_w = 1;
    int groups = 1;

    // STFT / ISTFT / LengthRegulate / KV-cache metadata
    int stft_n_fft = 0;
    int stft_hop = 0;
    int stft_win = 0;
    int stft_mode = 0;      // 0 = power, 1 = mag, 2 = complex
    int stft_length = -1;   // explicit istft output length (-1 = default)
    int fft_plan_idx = -1;
    int kv_slot_idx = -1;
    int64_t max_out_t = 0;

    // SDPA / RoPE specific
    int H = 0;
    int H_kv = 0;
    int T_q = 0;
    int T_kv = 0;
    int D = 0;
    int rotary_dim = 0;
    int64_t rope_offset = 0;
    int rope_table_idx = -1;
    int sdpa_block_q = 1;
    size_t sdpa_head_stride = 0; // floats per head in sess.scratch
    bool sdpa_has_scale = false;
    bool sdpa_has_mask = false;
    kiri::Arr<int64_t, 4> mask_strides{}; // strides for [B, H, T_q, T_kv]

    // Batched Matmul metadata
    int batch_ndim = 0;
    int64_t batch_count = 1;
    kiri::Arr<int64_t, KIRI_MAX_RANK> batch_shape{};
    kiri::Arr<int64_t, KIRI_MAX_RANK> batch_strides_a{};
    kiri::Arr<int64_t, KIRI_MAX_RANK> batch_strides_b{};
    kiri::Arr<int64_t, KIRI_MAX_RANK> batch_out_strides{};

    // Shape / broadcast / transpose / concat / slice metadata
    int ndim = 0;
    int axis = 0;
    int64_t slice_start = 0;
    int64_t slice_end = 0;
    int64_t orig_slice_start = 0;
    int64_t orig_slice_end = 0;
    bool slice_end_omitted = false;
    bool has_reshape_attr = false;
    int reshape_attr_ndim = 0;
    kiri::Arr<int64_t, KIRI_MAX_RANK> reshape_attr_dims{};

    int64_t outer_size = 1;
    int64_t inner_size = 1;
    int64_t in_axis_dim = 1;
    int64_t out_axis_dim = 1;
    kiri::Arr<int64_t, KIRI_MAX_RANK> shape{};
    kiri::Arr<int64_t, KIRI_MAX_RANK> strides_a{};
    kiri::Arr<int64_t, KIRI_MAX_RANK> strides_b{};
    kiri::Arr<int64_t, KIRI_MAX_RANK> strides_c{};
    kiri::Arr<int64_t, KIRI_MAX_RANK> out_strides{};
    kiri::Arr<int, KIRI_MAX_RANK> perm{};
    kiri::Arr<int64_t, MAX_IO> concat_dims{};

    // LICM slot index (-1 if none)
    int licm_idx = -1;
};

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
        sout.dims[i] = kiri::max_val(sa_pad[i], sb_pad[i]);
        cop.shape[i] = sout.dims[i];
    }
    int64_t stra = 1, strb = 1, stro = 1;
    for (int i = nd - 1; i >= 0; --i) {
        cop.strides_a[i] = (sa_pad[i] == 1) ? 0 : stra;
        cop.strides_b[i] = (sb_pad[i] == 1) ? 0 : strb;
        cop.out_strides[i] = stro;
        stra *= sa_pad[i];
        strb *= sb_pad[i];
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
        int64_t d = kiri::max_val(pa[i], kiri::max_val(pb[i], pc[i]));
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
        stro *= sout.dims[i];
    }
    return true;
}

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
    if (a_k != b_k) return false;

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
        int64_t d = kiri::max_val(pa[i], pb[i]);
        cop.batch_shape[i] = d;
        sout.dims[i] = d;
        total_batch *= d;
    }
    sout.dims[bnd]     = a_m;
    sout.dims[bnd + 1] = b_n;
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

template <typename Fn>
void run_elementwise_binary(const CompiledOp& op, Fn&& fn) {
    const size_t n = op.out_numel;
    const KiriDType dt0 = op.in_dtypes[0];
    const KiriDType dt1 = op.in_dtypes[1];
    const KiriDType dto = op.out_dtype;

    if (dt0 == KIRI_DTYPE_F32 && dt1 == KIRI_DTYPE_F32 && dto == KIRI_DTYPE_F32) {
        const float* a = reinterpret_cast<const float*>(op.in_ptrs[0]);
        const float* b = reinterpret_cast<const float*>(op.in_ptrs[1]);
        float* out = reinterpret_cast<float*>(op.out_ptr);
        if (op.in_numels[0] == n && op.in_numels[1] == n) {
            auto run = [&](int s, int e) {
                for (int i = s; i < e; ++i) out[i] = fn(a[i], b[i]);
            };
            if (n >= 16384 && n <= static_cast<size_t>(kiri::max_int())) {
                kiri_parallel_for(static_cast<int>(n), 4096, run);
            } else {
                for (size_t i = 0; i < n; ++i) out[i] = fn(a[i], b[i]);
            }
            return;
        }
        if (op.in_numels[0] == n && op.in_numels[1] == 1) {
            const float bv = b[0];
            for (size_t i = 0; i < n; ++i) out[i] = fn(a[i], bv);
            return;
        }
        if (op.in_numels[1] == n && op.in_numels[0] == 1) {
            const float av = a[0];
            for (size_t i = 0; i < n; ++i) out[i] = fn(av, b[i]);
            return;
        }
        const int nd = op.ndim;
        for (size_t idx = 0; idx < n; ++idx) {
            size_t rem = idx;
            size_t oa = 0, ob = 0;
            for (int d = 0; d < nd; ++d) {
                size_t coord = rem / static_cast<size_t>(op.out_strides[d]);
                rem %= static_cast<size_t>(op.out_strides[d]);
                oa += coord * static_cast<size_t>(op.strides_a[d]);
                ob += coord * static_cast<size_t>(op.strides_b[d]);
            }
            out[idx] = fn(a[oa], b[ob]);
        }
        return;
    }

    // Native FP16 / mixed-dtype path
    if (op.in_numels[0] == n && op.in_numels[1] == n) {
        auto run = [&](int s, int e) {
            for (int i = s; i < e; ++i) {
                float av = read_act_f32(op.in_ptrs[0], dt0, static_cast<size_t>(i));
                float bv = read_act_f32(op.in_ptrs[1], dt1, static_cast<size_t>(i));
                write_act_f32(op.out_ptr, dto, static_cast<size_t>(i), fn(av, bv));
            }
        };
        if (n >= 16384 && n <= static_cast<size_t>(kiri::max_int())) {
            kiri_parallel_for(static_cast<int>(n), 4096, run);
        } else {
            for (size_t i = 0; i < n; ++i) {
                float av = read_act_f32(op.in_ptrs[0], dt0, i);
                float bv = read_act_f32(op.in_ptrs[1], dt1, i);
                write_act_f32(op.out_ptr, dto, i, fn(av, bv));
            }
        }
        return;
    }
    if (op.in_numels[0] == n && op.in_numels[1] == 1) {
        const float bv = read_act_f32(op.in_ptrs[1], dt1, 0);
        for (size_t i = 0; i < n; ++i) {
            write_act_f32(op.out_ptr, dto, i, fn(read_act_f32(op.in_ptrs[0], dt0, i), bv));
        }
        return;
    }
    if (op.in_numels[1] == n && op.in_numels[0] == 1) {
        const float av = read_act_f32(op.in_ptrs[0], dt0, 0);
        for (size_t i = 0; i < n; ++i) {
            write_act_f32(op.out_ptr, dto, i, fn(av, read_act_f32(op.in_ptrs[1], dt1, i)));
        }
        return;
    }
    const int nd = op.ndim;
    for (size_t idx = 0; idx < n; ++idx) {
        size_t rem = idx;
        size_t oa = 0, ob = 0;
        for (int d = 0; d < nd; ++d) {
            size_t coord = rem / static_cast<size_t>(op.out_strides[d]);
            rem %= static_cast<size_t>(op.out_strides[d]);
            oa += coord * static_cast<size_t>(op.strides_a[d]);
            ob += coord * static_cast<size_t>(op.strides_b[d]);
        }
        float av = read_act_f32(op.in_ptrs[0], dt0, oa);
        float bv = read_act_f32(op.in_ptrs[1], dt1, ob);
        write_act_f32(op.out_ptr, dto, idx, fn(av, bv));
    }
}

} // namespace
} // namespace kiri

// =========================================================================
// Concrete KiriSession Definition
// =========================================================================

struct KiriSession {
    kiri::GraphIR graph;
    kiri::SafetensorsFile weights;

    uint8_t* arena = nullptr;
    size_t   arena_bytes = 0;

    float*   scratch = nullptr;
    size_t   scratch_bytes = 0;

    // Pre-allocated chunk buffer for F16/BF16 dense weight conversion (256 * max_K)
    float*   w_chunk = nullptr;
    size_t   w_chunk_bytes = 0;

    kiri::Vec<kiri::CompiledOp> ops;
    kiri::Vec<kiri::LicmSlot>   licm_slots;
    kiri::Vec<kiri::RopeTable>  rope_tables;
    kiri::Vec<kiri::FftPlan>    fft_plans;
    kiri::Vec<kiri::KvCacheSlot> kv_cache_slots;

    // Symbolic dynamic dimension state (pre-allocated at load time -> 0 allocs at run!)
    kiri::Vec<kiri::SymDim>       sym_dims;
    kiri::Vec<kiri::TensorSymMap> tensor_sym_maps;
    kiri::Vec<kiri::RuntimeShape> runtime_shapes;
    bool has_dynamic_dims = false;
    bool has_runtime_shape_ops = false;
    bool shapes_dirty = false;

    kiri::Map<kiri::Str, size_t> input_name_to_idx;
    kiri::Map<kiri::Str, size_t> output_name_to_idx;

    uint64_t run_alloc_count = 0;
    kiri::Str last_error;

    ~KiriSession() {
        kiri::free_aligned64(arena);
        kiri::free_aligned64(scratch);
        kiri::free_aligned64(w_chunk);
    }
};

namespace kiri {
namespace {

// =========================================================================
// Zero-Alloc Runtime Shape Propagation (Dynamic Symbolic Dimensions)
// =========================================================================

bool propagate_single_op_shape(KiriSession& sess, size_t oi) {
    CompiledOp& cop = sess.ops[oi];
    const RuntimeShape& s0 = sess.runtime_shapes[cop.in_tensor_idx[0]];
    const size_t out_idx = cop.out_tensor_idx;
    const TensorDesc& out_td = sess.graph.tensors[out_idx];
    RuntimeShape& sout = sess.runtime_shapes[out_idx];

    for (int i = 0; i < cop.num_inputs; ++i) {
        cop.in_numels[i] = static_cast<size_t>(sess.runtime_shapes[cop.in_tensor_idx[i]].numel());
    }

    switch (cop.kind) {
        case OpKind::Linear:
        case OpKind::E8Linear:
        case OpKind::W4Linear:
        case OpKind::W8Linear:
        case OpKind::SharedBasisLinear:
        case OpKind::AffineBypassFfn:
        case OpKind::LicmLinear: {
            if (s0.ndim < 1 || s0.dims[s0.ndim - 1] != cop.K) return false;
            sout = s0;
            sout.dims[sout.ndim - 1] = cop.N;
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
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
            if (s0.ndim < 2 || s0.dims[1] != cop.C_in) return false;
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
            if (s0.ndim < 1 || (s0.dims[s0.ndim - 1] & 1) != 0) return false;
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
            if (s0.ndim == 3) {
                cop.B = static_cast<int>(s0.dims[0]);
                cop.C_in = static_cast<int>(s0.dims[1]);
                cop.L_in = static_cast<int>(s0.dims[2]);
                cop.L_out = (cop.L_in + 2 * cop.pad_w - cop.dil_w * (cop.K_w - 1) - 1) / cop.stride_w + 1;
                if (cop.L_out <= 0) return false;
                sout.ndim = 3;
                sout.dims[0] = cop.B;
                sout.dims[1] = cop.C_out;
                sout.dims[2] = cop.L_out;
            } else if (s0.ndim == 2) {
                cop.B = 1;
                cop.C_in = static_cast<int>(s0.dims[0]);
                cop.L_in = static_cast<int>(s0.dims[1]);
                cop.L_out = (cop.L_in + 2 * cop.pad_w - cop.dil_w * (cop.K_w - 1) - 1) / cop.stride_w + 1;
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
            if (s0.ndim == 3) {
                cop.B = static_cast<int>(s0.dims[0]);
                cop.C_in = static_cast<int>(s0.dims[1]);
                cop.L_in = static_cast<int>(s0.dims[2]);
                cop.L_out = (cop.L_in - 1) * cop.stride_w - 2 * cop.pad_w + cop.dil_w * (cop.K_w - 1) + cop.output_pad_w + 1;
                if (cop.L_out <= 0) return false;
                sout.ndim = 3;
                sout.dims[0] = cop.B;
                sout.dims[1] = cop.C_out;
                sout.dims[2] = cop.L_out;
            } else if (s0.ndim == 2) {
                cop.B = 1;
                cop.C_in = static_cast<int>(s0.dims[0]);
                cop.L_in = static_cast<int>(s0.dims[1]);
                cop.L_out = (cop.L_in - 1) * cop.stride_w - 2 * cop.pad_w + cop.dil_w * (cop.K_w - 1) + cop.output_pad_w + 1;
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
            if (s0.ndim != 4) return false;
            cop.B = static_cast<int>(s0.dims[0]);
            cop.C_in = static_cast<int>(s0.dims[1]);
            cop.H_in = static_cast<int>(s0.dims[2]);
            cop.W_in = static_cast<int>(s0.dims[3]);
            cop.H_out = (cop.H_in + 2 * cop.pad_h - cop.dil_h * (cop.K_h - 1) - 1) / cop.stride_h + 1;
            cop.W_out = (cop.W_in + 2 * cop.pad_w - cop.dil_w * (cop.K_w - 1) - 1) / cop.stride_w + 1;
            if (cop.H_out <= 0 || cop.W_out <= 0) return false;
            sout.ndim = 4;
            sout.dims[0] = cop.B;
            sout.dims[1] = cop.C_out;
            sout.dims[2] = cop.H_out;
            sout.dims[3] = cop.W_out;
            break;
        }
        case OpKind::AvgPool1d:
        case OpKind::MaxPool1d: {
            if (s0.ndim == 3) {
                cop.B = static_cast<int>(s0.dims[0]);
                cop.C_in = static_cast<int>(s0.dims[1]);
                cop.L_in = static_cast<int>(s0.dims[2]);
                cop.L_out = (cop.L_in + 2 * cop.pad_w - cop.K_w) / cop.stride_w + 1;
                if (cop.L_out <= 0) return false;
                sout.ndim = 3;
                sout.dims[0] = cop.B;
                sout.dims[1] = cop.C_in;
                sout.dims[2] = cop.L_out;
            } else if (s0.ndim == 2) {
                cop.B = 1;
                cop.C_in = static_cast<int>(s0.dims[0]);
                cop.L_in = static_cast<int>(s0.dims[1]);
                cop.L_out = (cop.L_in + 2 * cop.pad_w - cop.K_w) / cop.stride_w + 1;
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
            if (s0.ndim != 4) return false;
            cop.B = static_cast<int>(s0.dims[0]);
            cop.C_in = static_cast<int>(s0.dims[1]);
            cop.H_in = static_cast<int>(s0.dims[2]);
            cop.W_in = static_cast<int>(s0.dims[3]);
            cop.H_out = (cop.H_in + 2 * cop.pad_h - cop.K_h) / cop.stride_h + 1;
            cop.W_out = (cop.W_in + 2 * cop.pad_w - cop.K_w) / cop.stride_w + 1;
            if (cop.H_out <= 0 || cop.W_out <= 0) return false;
            sout.ndim = 4;
            sout.dims[0] = cop.B;
            sout.dims[1] = cop.C_in;
            sout.dims[2] = cop.H_out;
            sout.dims[3] = cop.W_out;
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
                    sk.dims[3] != cop.D || sv.dims[3] != cop.D ||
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
                    sk.dims[2] != cop.D || sv.dims[2] != cop.D ||
                    cop.H_kv <= 0 || (cop.H % cop.H_kv) != 0) {
                    return false;
                }
                sout = s0;
            } else {
                return false;
            }
            if (cop.sdpa_has_mask) {
                const RuntimeShape& sm = sess.runtime_shapes[cop.in_tensor_idx[3]];
                if (!compute_sdpa_mask_strides(sm, cop.B, cop.H, cop.T_q, cop.T_kv, cop.mask_strides)) {
                    return false;
                }
            }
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
        case OpKind::Embedding: {
            if (s0.ndim + 1 > KIRI_MAX_RANK) return false;
            sout.ndim = s0.ndim + 1;
            for (int i = 0; i < s0.ndim; ++i) sout.dims[i] = s0.dims[i];
            sout.dims[s0.ndim] = cop.K;
            cop.M = static_cast<int>(cop.in_numels[0]);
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
                        unknown_dim = d;
                        used_attr_neg1 = true;
                    } else if (sym_i >= 0 && sess.sym_dims[static_cast<size_t>(sym_i)].bound) {
                        sout.dims[d] = sess.sym_dims[static_cast<size_t>(sym_i)].cur_val;
                        known_prod *= sout.dims[d];
                    } else {
                        sout.dims[d] = ad;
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
                            known_prod *= sout.dims[d];
                        } else {
                            if (unknown_dim >= 0) return false;
                            unknown_dim = d;
                        }
                    } else {
                        sout.dims[d] = out_td.max_shape[static_cast<size_t>(d)];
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
            const int l_eff = cop.flag0 ? (cop.L_in + cop.stft_n_fft) : cop.L_in;
            if (l_eff < cop.stft_n_fft) return false;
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
                : (cop.flag0 ? (full_len - cop.stft_n_fft) : full_len);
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
            // Runtime T_out is determined from input duration data during execute_op;
            // validate input dimensions here.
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
            return true;
        }
    }

    // Bind any unbound output symbolic dims produced by ops like conv1d/conv2d
    const TensorSymMap& out_smap = sess.tensor_sym_maps[out_idx];
    for (int d = 0; d < sout.ndim && d < out_smap.ndim; ++d) {
        int sym_i = out_smap.sym_idx[d];
        if (sym_i >= 0 && !sess.sym_dims[static_cast<size_t>(sym_i)].bound) {
            sess.sym_dims[static_cast<size_t>(sym_i)].cur_val = sout.dims[d];
            sess.sym_dims[static_cast<size_t>(sym_i)].bound = true;
        }
    }

    cop.out_numel = static_cast<size_t>(sout.numel());
    // Safety guard: runtime bytes must NEVER exceed static arena slot bytes!
    if (cop.out_numel * dtype_nbytes(cop.out_dtype) > out_td.bytes) {
        return false;
    }
    return true;
}

bool propagate_runtime_shapes(KiriSession& sess) {
    const size_t n_ops = sess.ops.size();
    for (size_t oi = 0; oi < n_ops; ++oi) {
        if (!propagate_single_op_shape(sess, oi)) return false;
    }
    return true;
}

// =========================================================================
// Load-Time Session Compilation
// =========================================================================

bool compile_session(KiriSession& sess, kiri::Str& err) {
    const GraphIR& g = sess.graph;

    // 1. Allocate single 64-byte aligned static activation arena
    sess.arena_bytes = g.arena_bytes;
    sess.arena = static_cast<uint8_t*>(alloc_aligned64(sess.arena_bytes));
    if (!sess.arena) {
        err = "Failed to allocate static arena (" + kiri::to_str(sess.arena_bytes) + " bytes)";
        return false;
    }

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
        }
    }
    for (int32_t id : g.output_ids) {
        auto it = g.id_to_index.find(id);
        if (it != g.id_to_index.end()) {
            sess.output_name_to_idx[g.tensors[it->second].name] = it->second;
        }
    }

    // 3. Compile every op and compute max scratch + weight chunk + kernel scratch needs
    size_t max_scratch_bytes = 0;
    size_t max_dense_chunk_k = 0;
    size_t max_e8_k = 0;
    size_t max_mk = 0, max_mn = 0, max_n_sc = 0, max_n = 0;

    sess.ops.clear();
    sess.ops.reserve(g.ops.size());

    auto get_tensor_idx = [&](int32_t id, size_t& out_idx) -> const TensorDesc* {
        auto it = g.id_to_index.find(id);
        if (it == g.id_to_index.end()) return nullptr;
        out_idx = it->second;
        return &g.tensors[out_idx];
    };

    auto update_kernel_scratch = [&](int M, int N, int K, int n_g) {
        max_mk   = kiri::max_val(max_mk,   static_cast<size_t>(M) * static_cast<size_t>(K));
        max_mn   = kiri::max_val(max_mn,   static_cast<size_t>(M) * static_cast<size_t>(N));
        max_n_sc = kiri::max_val(max_n_sc, static_cast<size_t>(N) * static_cast<size_t>(kiri::max_val(1, n_g)));
        max_n    = kiri::max_val(max_n,    static_cast<size_t>(N));
    };

    auto track_dense_weight = [&](const TensorView* w, int K) {
        if (w && (w->dtype == KIRI_DTYPE_F16 || w->dtype == KIRI_DTYPE_BF16)) {
            max_dense_chunk_k = kiri::max_val(max_dense_chunk_k, static_cast<size_t>(K));
        }
    };

    for (size_t oi = 0; oi < g.ops.size(); ++oi) {
        const OpDesc& od = g.ops[oi];
        CompiledOp cop;

        if (od.inputs.size() > CompiledOp::MAX_IO) {
            err = "Op #" + kiri::to_str(oi) + " (" + od.op + ") exceeds MAX_IO inputs";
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
            cop.in_ptrs[i] = sess.arena + static_cast<size_t>(td->arena_offset);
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
        cop.out_ptr = sess.arena + static_cast<size_t>(out_td->arena_offset);
        cop.out_numel = static_cast<size_t>(out_td->numel());
        cop.out_dtype = out_td->dtype;
        cop.out_tensor_idx = out_idx;

        const TensorDesc* in0_td = cop.num_inputs > 0 ? &g.tensors[cop.in_tensor_idx[0]] : nullptr;
        const TensorDesc* in1_td = cop.num_inputs > 1 ? &g.tensors[cop.in_tensor_idx[1]] : nullptr;
        const TensorDesc* in2_td = cop.num_inputs > 2 ? &g.tensors[cop.in_tensor_idx[2]] : nullptr;

        auto require_weight = [&](std::initializer_list<const char*> keys, const char* label) -> const TensorView* {
            kiri::Str miss;
            const TensorView* tv = find_weight(od, sess.weights, keys, &miss);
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
            if (!out_tv) {
                err = "Op #" + kiri::to_str(oi) + " (" + od.op + ") referenced weight '" + miss + "' not in safetensors";
                return false;
            }
            return true;
        };

        const kiri::Str& name = od.op;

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
            cop.N = static_cast<int>(cop.w0->shape[0]);
            cop.K = static_cast<int>(cop.w0->shape[1]);
            if (in0_td->shape.back() != cop.K || out_td->shape.back() != cop.N) {
                err = "linear shape mismatch"; return false;
            }
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            track_dense_weight(cop.w0, cop.K);
            if (cop.in_dtypes[0] != KIRI_DTYPE_F32 || cop.out_dtype != KIRI_DTYPE_F32) {
                size_t need = (static_cast<size_t>(cop.M) * cop.K + static_cast<size_t>(cop.M) * cop.N) * sizeof(float);
                max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
            }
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

            cop.K = static_cast<int>(in0_td->shape.back());
            cop.N = static_cast<int>(out_td->shape.back());
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            cop.k_level = static_cast<int>(od.attrs.get_int("k_level", od.attrs.get_int("k", 4)));
            cop.group_blocks = static_cast<int>(od.attrs.get_int("group_blocks", 0));
            cop.block_size = static_cast<int>(od.attrs.get_int("fwht_block_size", od.attrs.get_int("block_size", 128)));
            cop.flag0 = od.attrs.get_bool("pre_rotated", false);

            int B_blk = (cop.K + 7) / 8;
            int g_blk = (cop.group_blocks <= 0) ? B_blk : kiri::min_val(B_blk, cop.group_blocks);
            int n_g = (B_blk + g_blk - 1) / g_blk;
            update_kernel_scratch(cop.M, cop.N, cop.K, n_g);
            max_e8_k = kiri::max_val(max_e8_k, static_cast<size_t>(cop.K));

            if (cop.in_dtypes[0] != cop.out_dtype) {
                size_t need = (static_cast<size_t>(cop.M) * cop.K + static_cast<size_t>(cop.M) * cop.N) * sizeof(float);
                max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
            }

            if (cop.w3 && cop.w4) {
                if (cop.w4->shape.size() != 2 || cop.w3->shape.size() != 2) {
                    err = "e8_linear LRQ u/v weights must be 2D"; return false;
                }
                cop.R = static_cast<int>(cop.w4->shape[0]);
                cop.flag1 = (cop.w3->dtype == KIRI_DTYPE_I8);
                cop.group_size = static_cast<int>(od.attrs.get_int("lrq_u_group_size", od.attrs.get_int("lrq_group_size", 0)));
                cop.group_size_2 = static_cast<int>(od.attrs.get_int("lrq_v_group_size", od.attrs.get_int("lrq_group_size", 0)));
                track_dense_weight(cop.w4, cop.K);
                size_t need = static_cast<size_t>(cop.M) * static_cast<size_t>(cop.R) * sizeof(float);
                if (cop.in_dtypes[0] != KIRI_DTYPE_F32) {
                    need += static_cast<size_t>(cop.M) * static_cast<size_t>(cop.K) * sizeof(float);
                }
                max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
                update_kernel_scratch(cop.M, cop.R, cop.K, cop.K);
                update_kernel_scratch(cop.M, cop.N, cop.R, cop.R);
            }
        }
        else if (name == "w4_linear") {
            cop.kind = OpKind::W4Linear;
            if (!in0_td || in0_td->shape.empty() || out_td->shape.empty()) {
                err = "w4_linear requires non-empty shapes"; return false;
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
            int g_sz = (cop.group_size <= 0) ? cop.K : kiri::min_val(cop.K, cop.group_size);
            int n_g = (cop.K + g_sz - 1) / g_sz;
            update_kernel_scratch(cop.M, cop.N, cop.K, n_g);
        }
        else if (name == "w8_linear") {
            cop.kind = OpKind::W8Linear;
            if (!in0_td || in0_td->shape.empty() || out_td->shape.empty()) {
                err = "w8_linear requires non-empty shapes"; return false;
            }
            cop.w0 = require_weight({"qweight", "weight"}, "qweight");
            if (!cop.w0) return false;
            cop.w1 = require_weight({"scales", "weight_scales"}, "scales");
            if (!cop.w1) return false;
            if (!optional_weight({"bias"}, cop.w2)) return false;

            cop.K = static_cast<int>(in0_td->shape.back());
            cop.N = static_cast<int>(out_td->shape.back());
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            cop.group_size = static_cast<int>(od.attrs.get_int("group_size", 0));
            int g_sz = (cop.group_size <= 0) ? cop.K : kiri::min_val(cop.K, cop.group_size);
            int n_g = (cop.K + g_sz - 1) / g_sz;
            update_kernel_scratch(cop.M, cop.N, cop.K, n_g);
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
            size_t need = static_cast<size_t>(cop.M) * static_cast<size_t>(cop.R) * sizeof(float);
            if (cop.in_dtypes[0] != KIRI_DTYPE_F32) need += static_cast<size_t>(cop.M) * cop.K * sizeof(float);
            if (cop.out_dtype != KIRI_DTYPE_F32)    need += static_cast<size_t>(cop.M) * cop.N * sizeof(float);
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

            size_t base_need = 0;
            if (cop.in_dtypes[0] != KIRI_DTYPE_F32) base_need += static_cast<size_t>(cop.M) * cop.K * sizeof(float);
            if (cop.out_dtype != KIRI_DTYPE_F32)    base_need += static_cast<size_t>(cop.M) * cop.N * sizeof(float);

            size_t mid_need = 0;
            if (cop.w0 && cop.w1) {
                cop.R = static_cast<int>(cop.w0->shape[0]);
                track_dense_weight(cop.w0, cop.K);
                track_dense_weight(cop.w1, cop.R);
                mid_need = kiri::max_val(mid_need, static_cast<size_t>(cop.M) * static_cast<size_t>(cop.R) * sizeof(float));
            } else if (cop.w1) {
                track_dense_weight(cop.w1, cop.K);
            }
            if (cop.flag1) {
                cop.R2 = static_cast<int>(cop.w3->shape[0]);
                track_dense_weight(cop.w3, cop.K);
                track_dense_weight(cop.w4, cop.R2);
                track_dense_weight(cop.w7, cop.K);
                size_t mult = cop.w7 ? 2 : 1;
                mid_need = kiri::max_val(mid_need, mult * static_cast<size_t>(cop.M) * static_cast<size_t>(cop.R2) * sizeof(float));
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
            cop.N = static_cast<int>(cop.w0->shape[0]);
            cop.K = static_cast<int>(cop.w0->shape[1]);
            cop.M = static_cast<int>(cop.in_numels[0] / static_cast<size_t>(cop.K));
            track_dense_weight(cop.w0, cop.K);

            LicmSlot slot;
            slot.max_x_bytes = cop.in_numels[0] * dtype_nbytes(cop.in_dtypes[0]);
            slot.max_y_bytes = cop.out_numel * dtype_nbytes(cop.out_dtype);
            slot.x_copy = static_cast<uint8_t*>(alloc_aligned64(slot.max_x_bytes));
            slot.y_cache = static_cast<uint8_t*>(alloc_aligned64(slot.max_y_bytes));
            if (!slot.x_copy || !slot.y_cache) {
                err = "Failed to allocate LICM cache buffers"; return false;
            }
            cop.licm_idx = static_cast<int>(sess.licm_slots.size());
            sess.licm_slots.push_back(kiri::move_val(slot));
            if (cop.in_dtypes[0] != KIRI_DTYPE_F32 || cop.out_dtype != KIRI_DTYPE_F32) {
                size_t need = (static_cast<size_t>(cop.M) * cop.K + static_cast<size_t>(cop.M) * cop.N) * sizeof(float);
                max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
            }
        }
        else if (name == "matmul") {
            cop.kind = OpKind::Matmul;
            if (!in0_td || !in1_td) { err = "matmul requires 2 inputs"; return false; }
            cop.flag0 = od.attrs.get_bool("transpose_b", false);
            cop.flag1 = od.attrs.get_bool("transpose_a", false);
            cop.f0 = static_cast<float>(od.attrs.get_double("scale", 1.0));
            RuntimeShape sout_chk;
            if (!compute_matmul_batch_strides(
                    sess.runtime_shapes[cop.in_tensor_idx[0]],
                    sess.runtime_shapes[cop.in_tensor_idx[1]],
                    sout_chk, cop)) {
                err = "matmul incompatible input shapes"; return false;
            }
            if (cop.in_dtypes[0] != KIRI_DTYPE_F32 || cop.in_dtypes[1] != KIRI_DTYPE_F32 || cop.out_dtype != KIRI_DTYPE_F32) {
                size_t need = (static_cast<size_t>(cop.M) * cop.K +
                               static_cast<size_t>(cop.K) * cop.N +
                               static_cast<size_t>(cop.M) * cop.N) * sizeof(float);
                max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
            }
        }
        else if (name == "sdpa") {
            cop.kind = OpKind::Sdpa;
            if (cop.num_inputs < 3 || !in0_td || !in1_td || !in2_td) {
                err = "sdpa requires 3 inputs (Q, K, V) and optional 4th mask"; return false;
            }
            const auto& sq = sess.runtime_shapes[cop.in_tensor_idx[0]];
            const auto& sk = sess.runtime_shapes[cop.in_tensor_idx[1]];
            const auto& sv = sess.runtime_shapes[cop.in_tensor_idx[2]];
            if (sq.ndim == 4 && sk.ndim == 4 && sv.ndim == 4) {
                cop.B = static_cast<int>(sq.dims[0]);
                cop.H = static_cast<int>(sq.dims[1]);
                cop.T_q = static_cast<int>(sq.dims[2]);
                cop.D = static_cast<int>(sq.dims[3]);
                cop.H_kv = static_cast<int>(sk.dims[1]);
                cop.T_kv = static_cast<int>(sk.dims[2]);
            } else if (sq.ndim == 3 && sk.ndim == 3 && sv.ndim == 3) {
                cop.B = 1;
                cop.H = static_cast<int>(sq.dims[0]);
                cop.T_q = static_cast<int>(sq.dims[1]);
                cop.D = static_cast<int>(sq.dims[2]);
                cop.H_kv = static_cast<int>(sk.dims[0]);
                cop.T_kv = static_cast<int>(sk.dims[1]);
            } else {
                err = "sdpa expects 4D [B, H, T, D] or 3D [H, T, D] Q/K/V tensors"; return false;
            }
            if (cop.H_kv <= 0 || cop.D <= 0 || (cop.H % cop.H_kv) != 0) {
                err = "sdpa invalid head dimensions (H must be divisible by H_kv)"; return false;
            }
            cop.flag0 = od.attrs.get_bool("causal", false);
            if (od.attrs.find("scale")) {
                cop.f0 = static_cast<float>(od.attrs.get_double("scale", 0.0));
                cop.sdpa_has_scale = (cop.f0 > 0.0f);
            }
            if (!cop.sdpa_has_scale) {
                cop.f0 = 1.0f / kiri::math::sqrt(static_cast<float>(cop.D));
            }
            cop.sdpa_has_mask = (cop.num_inputs >= 4);
            if (cop.sdpa_has_mask) {
                const auto& sm = sess.runtime_shapes[cop.in_tensor_idx[3]];
                if (!compute_sdpa_mask_strides(sm, cop.B, cop.H, cop.T_q, cop.T_kv, cop.mask_strides)) {
                    err = "sdpa mask shape is not broadcastable to [B, H, T_q, T_kv]"; return false;
                }
            }
            // Pre-allocate per-head score tile (plus optional F16->F32 tile) in sess.scratch
            size_t n_heads_tot = static_cast<size_t>(kiri::max_val(1, cop.B * cop.H));
            int blk_q = kiri::min_val(cop.T_q, 32);
            const size_t max_score_floats = 4u * 1024u * 1024u;
            if (n_heads_tot * static_cast<size_t>(blk_q) * static_cast<size_t>(cop.T_kv) > max_score_floats) {
                blk_q = kiri::max_val(1, static_cast<int>(max_score_floats / kiri::max_val<size_t>(1, n_heads_tot * static_cast<size_t>(cop.T_kv))));
            }
            cop.sdpa_block_q = blk_q;
            size_t per_head_floats = static_cast<size_t>(blk_q) * static_cast<size_t>(cop.T_kv);
            bool any_non_f32 = (cop.in_dtypes[0] != KIRI_DTYPE_F32 ||
                                cop.in_dtypes[1] != KIRI_DTYPE_F32 ||
                                cop.in_dtypes[2] != KIRI_DTYPE_F32 ||
                                cop.out_dtype    != KIRI_DTYPE_F32);
            if (any_non_f32) {
                per_head_floats += static_cast<size_t>(blk_q) * cop.D * 2u
                                 + static_cast<size_t>(cop.T_kv) * cop.D * 2u;
            }
            // 16-float alignment per head to avoid false sharing across threads
            per_head_floats = (per_head_floats + 15u) & ~size_t(15u);
            cop.sdpa_head_stride = per_head_floats;
            max_scratch_bytes = kiri::max_val(max_scratch_bytes, n_heads_tot * per_head_floats * sizeof(float));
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
            cop.L_out = (cop.L_in + 2 * cop.pad_w - cop.dil_w * (cop.K_w - 1) - 1) / cop.stride_w + 1;
            if (cop.L_out <= 0) {
                err = "conv1d produced non-positive L_out"; return false;
            }
        }
        else if (name == "conv2d") {
            cop.kind = OpKind::Conv2d;
            if (!in0_td || in0_td->shape.size() != 4) {
                err = "conv2d expects 4D NCHW [B, C_in, H, W] input"; return false;
            }
            cop.w0 = require_weight({"weight"}, "weight");
            if (!cop.w0 || cop.w0->shape.size() != 4) {
                err = "conv2d weight must be 4D [C_out, C_in/groups, K_h, K_w]"; return false;
            }
            if (!optional_weight({"bias"}, cop.w1)) return false;

            cop.B     = static_cast<int>(in0_td->shape[0]);
            cop.C_in  = static_cast<int>(in0_td->shape[1]);
            cop.H_in  = static_cast<int>(in0_td->shape[2]);
            cop.W_in  = static_cast<int>(in0_td->shape[3]);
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
            cop.H_out = (cop.H_in + 2 * cop.pad_h - cop.dil_h * (cop.K_h - 1) - 1) / cop.stride_h + 1;
            cop.W_out = (cop.W_in + 2 * cop.pad_w - cop.dil_w * (cop.K_w - 1) - 1) / cop.stride_w + 1;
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
            cop.rotary_dim = static_cast<int>(od.attrs.get_int("rotary_dim", cop.D));
            if (cop.rotary_dim <= 0 || cop.rotary_dim > cop.D || (cop.rotary_dim & 1) != 0) {
                err = "rope rotary_dim must be positive even integer <= D"; return false;
            }
            // Precompute inv_freq and cos/sin buffer up to max T_q at load time (ZERO alloc during run!)
            RopeTable tab;
            tab.max_t = cop.T_q;
            tab.half = cop.rotary_dim / 2;
            tab.inv_freq.resize(static_cast<size_t>(tab.half));
            tab.cos_tab.resize(static_cast<size_t>(tab.max_t) * static_cast<size_t>(tab.half));
            tab.sin_tab.resize(static_cast<size_t>(tab.max_t) * static_cast<size_t>(tab.half));
            for (int i = 0; i < tab.half; ++i) {
                double inv_f = 1.0 / kiri::math::pow(theta, (2.0 * static_cast<double>(i)) / static_cast<double>(cop.rotary_dim));
                tab.inv_freq[static_cast<size_t>(i)] = inv_f;
                for (int t = 0; t < tab.max_t; ++t) {
                    double angle = static_cast<double>(cop.rope_offset + t) * inv_f;
                    size_t idx = static_cast<size_t>(t) * tab.half + static_cast<size_t>(i);
                    tab.cos_tab[idx] = static_cast<float>(kiri::math::cos(angle));
                    tab.sin_tab[idx] = static_cast<float>(kiri::math::sin(angle));
                }
            }
            tab.valid = true;
            tab.cached_offset = cop.rope_offset;
            tab.cached_t = tab.max_t;
            cop.rope_table_idx = static_cast<int>(sess.rope_tables.size());
            sess.rope_tables.push_back(kiri::move_val(tab));
        }
        else if (name == "cast") {
            cop.kind = OpKind::Cast;
            if (!in0_td) { err = "cast missing input"; return false; }
            if (!is_float_dtype(cop.in_dtypes[0]) || !is_float_dtype(cop.out_dtype)) {
                err = "cast currently supports F32 / F16 / BF16 tensors"; return false;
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
            cop.f0 = static_cast<float>(od.attrs.get_double("alpha", 1.0));
        }
        else if (name == "embedding") {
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
            cop.C_out = static_cast<int>(cop.w0->shape[1]) * cop.groups;
            cop.K_w = static_cast<int>(cop.w0->shape[2]);
            cop.L_out = (cop.L_in - 1) * cop.stride_w - 2 * cop.pad_w + cop.dil_w * (cop.K_w - 1) + cop.output_pad_w + 1;
            if (cop.L_out <= 0) {
                err = "conv_transpose1d produced non-positive L_out"; return false;
            }
        }
        else if (name == "sub" || name == "div") {
            cop.kind = (name == "sub") ? OpKind::Sub : OpKind::Div;
            if (!in0_td || !in1_td) { err = name + " requires 2 inputs"; return false; }
            RuntimeShape sout_chk;
            if (!compute_broadcast_strides_rt(
                    sess.runtime_shapes[cop.in_tensor_idx[0]],
                    sess.runtime_shapes[cop.in_tensor_idx[1]],
                    sout_chk, cop)) {
                err = "Incompatible broadcast shapes on " + name; return false;
            }
        }
        else if (name == "neg")     { cop.kind = OpKind::Neg; }
        else if (name == "exp")     { cop.kind = OpKind::Exp; }
        else if (name == "log")     { cop.kind = OpKind::Log; }
        else if (name == "sqrt")    { cop.kind = OpKind::Sqrt; }
        else if (name == "tanh")    { cop.kind = OpKind::Tanh; }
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
            if (cop.K_w <= 0 || cop.stride_w <= 0 || cop.pad_w < 0) {
                err = name + " invalid kernel_size/stride/padding"; return false;
            }
            cop.L_out = (cop.L_in + 2 * cop.pad_w - cop.K_w) / cop.stride_w + 1;
            if (cop.L_out <= 0) { err = name + " produced non-positive L_out"; return false; }
        }
        else if (name == "avg_pool2d" || name == "max_pool2d") {
            cop.kind = (name == "avg_pool2d") ? OpKind::AvgPool2d : OpKind::MaxPool2d;
            if (!in0_td || in0_td->shape.size() != 4) {
                err = name + " expects 4D NCHW [B, C, H, W] input"; return false;
            }
            cop.B = static_cast<int>(in0_td->shape[0]);
            cop.C_in = static_cast<int>(in0_td->shape[1]);
            cop.H_in = static_cast<int>(in0_td->shape[2]);
            cop.W_in = static_cast<int>(in0_td->shape[3]);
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
            if (cop.K_h <= 0 || cop.K_w <= 0 || cop.stride_h <= 0 || cop.stride_w <= 0 || cop.pad_h < 0 || cop.pad_w < 0) {
                err = name + " invalid kernel/stride/padding"; return false;
            }
            cop.H_out = (cop.H_in + 2 * cop.pad_h - cop.K_h) / cop.stride_h + 1;
            cop.W_out = (cop.W_in + 2 * cop.pad_w - cop.K_w) / cop.stride_w + 1;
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
            kiri::Str pad_mode = od.attrs.get_string("pad_mode", "reflect");
            // Reuse groups bit as reflect vs zero pad (1 = reflect, 0 = zero/constant)
            cop.groups = (pad_mode == "constant" || pad_mode == "zero") ? 0 : 1;
            kiri::Str mode = od.attrs.get_string("mode", "power");
            if (mode == "complex") cop.stft_mode = 2;
            else if (mode == "mag" || mode == "magnitude") cop.stft_mode = 1;
            else cop.stft_mode = 0;

            if (cop.stft_hop <= 0) { err = "stft hop_length must be > 0"; return false; }
            FftPlan plan;
            if (!build_fft_plan(cop.stft_n_fft, cop.stft_win, cop.w0, plan)) {
                err = "stft n_fft must be a power of 2 and 0 < win_length <= n_fft"; return false;
            }
            cop.fft_plan_idx = static_cast<int>(sess.fft_plans.size());
            sess.fft_plans.push_back(kiri::move_val(plan));

            const int l_eff = cop.flag0 ? (cop.L_in + cop.stft_n_fft) : cop.L_in;
            if (l_eff < cop.stft_n_fft) { err = "stft input length too short for n_fft"; return false; }
            cop.L_out = (l_eff - cop.stft_n_fft) / cop.stft_hop + 1;
            if (cop.stft_n_fft > 1024) {
                size_t need = static_cast<size_t>(cop.B) * 2u * static_cast<size_t>(cop.stft_n_fft) * sizeof(float);
                max_scratch_bytes = kiri::max_val(max_scratch_bytes, need);
            }
        }
        else if (name == "istft") {
            cop.kind = OpKind::Istft;
            if (!in0_td) { err = "istft missing input"; return false; }
            if (!optional_weight({"window"}, cop.w0)) return false;
            const bool is_mag_phase = (cop.num_inputs >= 2 && in1_td != nullptr);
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
            if (cop.stft_hop <= 0 || n_frames <= 0) { err = "istft invalid hop_length or n_frames"; return false; }

            FftPlan plan;
            if (!build_fft_plan(cop.stft_n_fft, cop.stft_win, cop.w0, plan)) {
                err = "istft n_fft must be a power of 2 and 0 < win_length <= n_fft"; return false;
            }
            cop.fft_plan_idx = static_cast<int>(sess.fft_plans.size());
            sess.fft_plans.push_back(kiri::move_val(plan));

            const int full_len = cop.stft_n_fft + (n_frames - 1) * cop.stft_hop;
            cop.L_out = (cop.stft_length > 0)
                ? cop.stft_length
                : (cop.flag0 ? (full_len - cop.stft_n_fft) : full_len);
            if (cop.L_out <= 0) { err = "istft produced non-positive output length"; return false; }

            // Pre-allocate per-batch overlap-add + win_sum + FFT buffers in sess.scratch
            size_t per_b_floats = 2u * static_cast<size_t>(full_len) + 2u * static_cast<size_t>(cop.stft_n_fft);
            per_b_floats = (per_b_floats + 15u) & ~size_t(15u);
            size_t need = static_cast<size_t>(cop.B) * per_b_floats * sizeof(float);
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
            slot.data = static_cast<uint8_t*>(alloc_aligned64(slot.capacity_bytes));
            if (!slot.data) {
                err = "Failed to allocate persistent KV-cache buffer"; return false;
            }
            cop.kv_slot_idx = static_cast<int>(sess.kv_cache_slots.size());
            sess.kv_cache_slots.push_back(kiri::move_val(slot));
            sess.has_runtime_shape_ops = true;
            sess.shapes_dirty = true;
        }
        else {
            err = "Unsupported op '" + name + "' at index " + kiri::to_str(oi);
            return false;
        }

        sess.ops.push_back(cop);
    }

    // 4. Allocate single pre-allocated scratch buffer + dense weight conversion chunk buffer
    sess.scratch_bytes = align_up(max_scratch_bytes);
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

    // 5. Pre-warm CPU thread pool, E8 LUTs, and kernel thread-local scratch so run() does 0 mallocs!
    kiri_cpu_reserve_scratch(max_mk, max_mn, max_n_sc, max_n);
    if (max_e8_k > 0) {
        kiri_cpu_reserve_e8_chunk(max_e8_k);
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

int execute_op(KiriSession& sess, CompiledOp& op) {
    switch (op.kind) {
        case OpKind::Linear: {
            run_dense_linear_typed(
                op.in_ptrs[0], op.in_dtypes[0],
                op.w0, op.w1,
                op.out_ptr, op.out_dtype,
                op.M, op.N, op.K,
                sess.scratch, sess.w_chunk
            );
            return KIRI_OK;
        }

        case OpKind::E8Linear: {
            const void* bias_ptr = op.w7 ? op.w7->ptr : nullptr;
            int b_dtype = op.w7 ? static_cast<int>(op.w7->dtype) : KIRI_DT_NONE;

            // Direct native F32 or F16 dispatch when input and output dtypes match
            const bool direct_dt = (op.in_dtypes[0] == op.out_dtype) &&
                                   (op.in_dtypes[0] == KIRI_DTYPE_F32 || op.in_dtypes[0] == KIRI_DTYPE_F16);
            const void* x_in = op.in_ptrs[0];
            void* y_out = op.out_ptr;
            int exec_dt = static_cast<int>(op.in_dtypes[0]);

            if (!direct_dt) {
                const size_t mk = static_cast<size_t>(op.M) * op.K;
                float* xf = sess.scratch;
                if (op.in_dtypes[0] == KIRI_DTYPE_F32) {
                    x_in = op.in_ptrs[0];
                } else {
                    f16_to_f32_buf(reinterpret_cast<const uint16_t*>(op.in_ptrs[0]), xf, mk);
                    x_in = xf;
                }
                y_out = (op.out_dtype == KIRI_DTYPE_F32) ? static_cast<void*>(op.out_ptr)
                                                        : static_cast<void*>(sess.scratch + mk);
                exec_dt = KIRI_DTYPE_F32;
            }

            int rc = 0;
            if (op.w2 != nullptr && !op.flag0) {
                rc = kiri_cpu_fwht_e8_linear(
                    op.M, op.N, op.K,
                    x_in, exec_dt,
                    reinterpret_cast<const int8_t*>(op.w2->ptr), op.block_size,
                    op.w0->ptr,
                    op.w1->ptr, static_cast<int>(op.w1->dtype),
                    bias_ptr, b_dtype,
                    y_out,
                    op.k_level, op.group_blocks
                );
            } else {
                rc = kiri_cpu_e8_linear(
                    op.M, op.N, op.K,
                    x_in, exec_dt,
                    op.w0->ptr,
                    op.w1->ptr, static_cast<int>(op.w1->dtype),
                    bias_ptr, b_dtype,
                    y_out,
                    op.k_level, op.group_blocks
                );
            }
            if (rc != 0) return rc;

            if (!direct_dt && op.out_dtype == KIRI_DTYPE_F16) {
                f32_to_f16_buf(static_cast<const float*>(y_out),
                               reinterpret_cast<uint16_t*>(op.out_ptr),
                               static_cast<size_t>(op.M) * op.N);
            }

            // Optional LRQ residual branch: y += (x @ V^T) @ U^T
            if (op.w3 && op.w4 && op.R > 0) {
                float* h = sess.scratch;
                const float* x_f32 = nullptr;
                if (op.in_dtypes[0] == KIRI_DTYPE_F32) {
                    x_f32 = reinterpret_cast<const float*>(op.in_ptrs[0]);
                } else {
                    float* x_buf = sess.scratch + static_cast<size_t>(op.M) * op.R;
                    f16_to_f32_buf(reinterpret_cast<const uint16_t*>(op.in_ptrs[0]),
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
                        h, op.group_size_2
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
                    op.group_size
                );
                if (rc != 0) return rc;
            }
            return KIRI_OK;
        }

        case OpKind::W4Linear: {
            const void* z_ptr = op.w2 ? op.w2->ptr : nullptr;
            int z_dtype = op.w2 ? static_cast<int>(op.w2->dtype) : KIRI_DT_NONE;
            const void* b_ptr = op.w3 ? op.w3->ptr : nullptr;
            int b_dtype = op.w3 ? static_cast<int>(op.w3->dtype) : KIRI_DT_NONE;
            return kiri_cpu_w4_linear(
                op.M, op.N, op.K,
                op.in_ptrs[0], static_cast<int>(op.in_dtypes[0]),
                op.w0->ptr,
                op.w1->ptr, static_cast<int>(op.w1->dtype),
                z_ptr, z_dtype,
                b_ptr, b_dtype,
                op.out_ptr,
                op.group_size, op.flag0 ? 1 : 0
            );
        }

        case OpKind::W8Linear: {
            const void* b_ptr = op.w2 ? op.w2->ptr : nullptr;
            int b_dtype = op.w2 ? static_cast<int>(op.w2->dtype) : KIRI_DT_NONE;
            return kiri_cpu_w8_linear(
                op.M, op.N, op.K,
                op.in_ptrs[0], static_cast<int>(op.in_dtypes[0]),
                reinterpret_cast<const int8_t*>(op.w0->ptr),
                op.w1->ptr, static_cast<int>(op.w1->dtype),
                b_ptr, b_dtype,
                op.out_ptr,
                op.group_size
            );
        }

        case OpKind::SharedFwht: {
            int rc = kiri_cpu_fwht_block(
                op.in_ptrs[0],
                reinterpret_cast<const int8_t*>(op.w0->ptr),
                op.out_ptr,
                op.M, op.K, op.K, op.n_head,
                op.block_size, op.flag0 ? 1 : 0, static_cast<int>(op.in_dtypes[0])
            );
            if (rc != 0) return rc;
            if (op.n_head < op.K) {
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
                f16_to_f32_buf(reinterpret_cast<const uint16_t*>(op.in_ptrs[0]), cur, mk);
                xf = cur;
                cur += mk;
            }
            float* tmp = cur;
            cur += static_cast<size_t>(op.M) * op.R;
            float* yf = (op.out_dtype == KIRI_DTYPE_F32) ? reinterpret_cast<float*>(op.out_ptr) : cur;
            dense_linear_f32(xf, op.w0, nullptr, tmp, op.M, op.R, op.K, false, sess.w_chunk);
            dense_linear_f32(tmp, op.w1, op.w2, yf, op.M, op.N, op.R, false, sess.w_chunk);
            if (op.out_dtype == KIRI_DTYPE_F16) {
                f32_to_f16_buf(yf, reinterpret_cast<uint16_t*>(op.out_ptr), static_cast<size_t>(op.M) * op.N);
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
                f16_to_f32_buf(reinterpret_cast<const uint16_t*>(op.in_ptrs[0]), cur, mk);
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
            if (op.out_dtype == KIRI_DTYPE_F16) {
                f32_to_f16_buf(y, reinterpret_cast<uint16_t*>(op.out_ptr), out_n);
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
                if (bcnt >= 4 && static_cast<size_t>(M) * N * K <= 262144) {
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
                        f16_to_f32_buf(reinterpret_cast<const uint16_t*>(op.in_ptrs[0]) + oa, buf_a, a_mat);
                        ap = buf_a;
                    }
                    const float* bp = nullptr;
                    if (op.in_dtypes[1] == KIRI_DTYPE_F32) {
                        bp = reinterpret_cast<const float*>(op.in_ptrs[1]) + ob;
                    } else {
                        f16_to_f32_buf(reinterpret_cast<const uint16_t*>(op.in_ptrs[1]) + ob, buf_b, b_mat);
                        bp = buf_b;
                    }
                    float* cp = (op.out_dtype == KIRI_DTYPE_F32)
                        ? (reinterpret_cast<float*>(op.out_ptr) + static_cast<size_t>(b) * out_mat)
                        : buf_c;
                    sgemm_rowmajor(ta, tb, M, N, K, alpha, ap, lda, bp, ldb, 0.0f, cp, N);
                    if (op.out_dtype == KIRI_DTYPE_F16) {
                        f32_to_f16_buf(cp, reinterpret_cast<uint16_t*>(op.out_ptr) + static_cast<size_t>(b) * out_mat, out_mat);
                    }
                }
            }
            return KIRI_OK;
        }

        case OpKind::Sdpa: {
            const int B = op.B;
            const int H = op.H;
            const int H_kv = op.H_kv;
            const int T_q = op.T_q;
            const int T_kv = op.T_kv;
            const int D = op.D;
            const int gqa = H / H_kv;
            const float scale = op.f0;
            const bool causal = op.flag0;
            const int blk_q = kiri::min_val(op.sdpa_block_q, T_q);
            const size_t head_stride = op.sdpa_head_stride;
            const bool all_f32 = (op.in_dtypes[0] == KIRI_DTYPE_F32 &&
                                  op.in_dtypes[1] == KIRI_DTYPE_F32 &&
                                  op.in_dtypes[2] == KIRI_DTYPE_F32 &&
                                  op.out_dtype    == KIRI_DTYPE_F32);
            const bool has_mask = op.sdpa_has_mask;
            const uint8_t* mask_ptr = has_mask ? op.in_ptrs[3] : nullptr;
            const KiriDType mask_dt = has_mask ? op.in_dtypes[3] : KIRI_DTYPE_F32;

            auto run_heads = [&](int bh0, int bh1) {
                for (int bh = bh0; bh < bh1; ++bh) {
                    const int b = bh / H;
                    const int h = bh % H;
                    const int h_kv = h / gqa;
                    const size_t q_off = static_cast<size_t>(bh) * T_q * D;
                    const size_t kv_off = (static_cast<size_t>(b) * H_kv + h_kv) * T_kv * D;

                    float* head_buf = sess.scratch + static_cast<size_t>(bh) * head_stride;
                    float* scores = head_buf;
                    float* f32_area = head_buf + static_cast<size_t>(blk_q) * T_kv;

                    const float* K_bh = nullptr;
                    const float* V_bh = nullptr;
                    float* Q_tile = nullptr;
                    float* O_tile = nullptr;
                    if (all_f32) {
                        K_bh = reinterpret_cast<const float*>(op.in_ptrs[1]) + kv_off;
                        V_bh = reinterpret_cast<const float*>(op.in_ptrs[2]) + kv_off;
                    } else {
                        Q_tile = f32_area;
                        O_tile = Q_tile + static_cast<size_t>(blk_q) * D;
                        float* K_buf = O_tile + static_cast<size_t>(blk_q) * D;
                        float* V_buf = K_buf + static_cast<size_t>(T_kv) * D;
                        if (op.in_dtypes[1] == KIRI_DTYPE_F32) {
                            K_bh = reinterpret_cast<const float*>(op.in_ptrs[1]) + kv_off;
                        } else {
                            f16_to_f32_buf(reinterpret_cast<const uint16_t*>(op.in_ptrs[1]) + kv_off,
                                           K_buf, static_cast<size_t>(T_kv) * D);
                            K_bh = K_buf;
                        }
                        if (op.in_dtypes[2] == KIRI_DTYPE_F32) {
                            V_bh = reinterpret_cast<const float*>(op.in_ptrs[2]) + kv_off;
                        } else {
                            f16_to_f32_buf(reinterpret_cast<const uint16_t*>(op.in_ptrs[2]) + kv_off,
                                           V_buf, static_cast<size_t>(T_kv) * D);
                            V_bh = V_buf;
                        }
                    }

                    const int64_t mask_bh_off = static_cast<int64_t>(b) * op.mask_strides[0]
                                              + static_cast<int64_t>(h) * op.mask_strides[1];

                    for (int q0 = 0; q0 < T_q; q0 += blk_q) {
                        const int cur_q = kiri::min_val(blk_q, T_q - q0);
                        const float* Q_cur = nullptr;
                        float* O_cur = nullptr;
                        if (all_f32) {
                            Q_cur = reinterpret_cast<const float*>(op.in_ptrs[0]) + q_off + static_cast<size_t>(q0) * D;
                            O_cur = reinterpret_cast<float*>(op.out_ptr) + q_off + static_cast<size_t>(q0) * D;
                        } else {
                            if (op.in_dtypes[0] == KIRI_DTYPE_F32) {
                                Q_cur = reinterpret_cast<const float*>(op.in_ptrs[0]) + q_off + static_cast<size_t>(q0) * D;
                            } else {
                                f16_to_f32_buf(reinterpret_cast<const uint16_t*>(op.in_ptrs[0]) + q_off + static_cast<size_t>(q0) * D,
                                               Q_tile, static_cast<size_t>(cur_q) * D);
                                Q_cur = Q_tile;
                            }
                            O_cur = (op.out_dtype == KIRI_DTYPE_F32)
                                ? (reinterpret_cast<float*>(op.out_ptr) + q_off + static_cast<size_t>(q0) * D)
                                : O_tile;
                        }

                        // 1. S = scale * Q_cur @ K_bh^T  -> [cur_q, T_kv]
                        sgemm_rowmajor(false, true, cur_q, T_kv, D, scale, Q_cur, D, K_bh, D, 0.0f, scores, T_kv);

                        // 2. Additive mask + causal mask + numerically stable softmax per row
                        for (int r = 0; r < cur_q; ++r) {
                            const int q_pos = q0 + r;
                            const int causal_lim = T_kv - T_q + q_pos;
                            float* row = scores + static_cast<size_t>(r) * T_kv;
                            float mx = -kiri::inf_f32();
                            const int64_t mask_q_off = mask_bh_off + static_cast<int64_t>(q_pos) * op.mask_strides[2];

                            for (int tk = 0; tk < T_kv; ++tk) {
                                if (causal && tk > causal_lim) {
                                    row[tk] = -kiri::inf_f32();
                                } else {
                                    if (has_mask) {
                                        size_t midx = static_cast<size_t>(mask_q_off + static_cast<int64_t>(tk) * op.mask_strides[3]);
                                        row[tk] += read_act_f32(mask_ptr, mask_dt, midx);
                                    }
                                    if (row[tk] > mx) mx = row[tk];
                                }
                            }
                            if (mx == -kiri::inf_f32()) {
                                kiri::mem_set(row, 0, static_cast<size_t>(T_kv) * sizeof(float));
                            } else {
                                double sum = 0.0;
                                for (int tk = 0; tk < T_kv; ++tk) {
                                    float v = row[tk];
                                    float e = (v == -kiri::inf_f32()) ? 0.0f : kiri::math::exp(v - mx);
                                    row[tk] = e;
                                    sum += static_cast<double>(e);
                                }
                                float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
                                for (int tk = 0; tk < T_kv; ++tk) row[tk] *= inv_s;
                            }
                        }

                        // 3. O_cur = P @ V_bh  -> [cur_q, D]
                        sgemm_rowmajor(false, false, cur_q, D, T_kv, 1.0f, scores, T_kv, V_bh, D, 0.0f, O_cur, D);

                        if (!all_f32 && op.out_dtype == KIRI_DTYPE_F16) {
                            f32_to_f16_buf(O_cur,
                                           reinterpret_cast<uint16_t*>(op.out_ptr) + q_off + static_cast<size_t>(q0) * D,
                                           static_cast<size_t>(cur_q) * D);
                        }
                    }
                }
            };

            const int total_heads = B * H;
            if (total_heads >= 2) {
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
                        for (int lo = 0; lo < op.L_out; ++lo) {
                            const int li_origin = lo * op.stride_w - op.pad_w;
                            float acc = bv;
                            for (int ci = 0; ci < c_in_g; ++ci) {
                                const float* x_row = xf + (static_cast<size_t>(b) * op.C_in + (ci_base + ci)) * op.L_in;
                                const float* w_row = wf + w_co_base + static_cast<size_t>(ci) * op.K_w;
                                for (int kw = 0; kw < op.K_w; ++kw) {
                                    int li = li_origin + kw * op.dil_w;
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
                                    int li = li_origin + kw * op.dil_w;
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
                                        const int hi = hi_origin + kh * op.dil_h;
                                        if (hi < 0 || hi >= op.H_in) continue;
                                        const float* x_row = x_plane + static_cast<size_t>(hi) * op.W_in;
                                        const float* w_row = w_ci + static_cast<size_t>(kh) * op.K_w;
                                        for (int kw = 0; kw < op.K_w; ++kw) {
                                            const int wi = wi_origin + kw * op.dil_w;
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
                                        const int hi = hi_origin + kh * op.dil_h;
                                        if (hi < 0 || hi >= op.H_in) continue;
                                        const size_t x_row_base = x_plane_base + static_cast<size_t>(hi) * op.W_in;
                                        const size_t w_row_base = w_ci_base + static_cast<size_t>(kh) * op.K_w;
                                        for (int kw = 0; kw < op.K_w; ++kw) {
                                            const int wi = wi_origin + kw * op.dil_w;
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
                int64_t eff_offset = op.rope_offset + read_index_i64(op.in_ptrs[1], op.in_dtypes[1], 0);
                if (!tab.valid || tab.cached_offset != eff_offset) {
                    for (int t = 0; t < T; ++t) {
                        const double pos_d = static_cast<double>(eff_offset + t);
                        const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(half);
                        for (int i = 0; i < half; ++i) {
                            double angle = pos_d * tab.inv_freq[static_cast<size_t>(i)];
                            tab.cos_tab[row_off + static_cast<size_t>(i)] = static_cast<float>(kiri::math::cos(angle));
                            tab.sin_tab[row_off + static_cast<size_t>(i)] = static_cast<float>(kiri::math::sin(angle));
                        }
                    }
                    tab.valid = true;
                    tab.cached_offset = eff_offset;
                    tab.cached_t = T;
                } else if (T > tab.cached_t) {
                    for (int t = tab.cached_t; t < T; ++t) {
                        const double pos_d = static_cast<double>(eff_offset + t);
                        const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(half);
                        for (int i = 0; i < half; ++i) {
                            double angle = pos_d * tab.inv_freq[static_cast<size_t>(i)];
                            tab.cos_tab[row_off + static_cast<size_t>(i)] = static_cast<float>(kiri::math::cos(angle));
                            tab.sin_tab[row_off + static_cast<size_t>(i)] = static_cast<float>(kiri::math::sin(angle));
                        }
                    }
                    tab.cached_t = T;
                }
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
                if (sdt == KIRI_DTYPE_F32 && ddt == KIRI_DTYPE_F16) {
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
                        write_act_f32(op.out_ptr, ddt, i, read_act_f32(op.in_ptrs[0], sdt, i));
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
                if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
                    float* y = reinterpret_cast<float*>(op.out_ptr);
                    for (int m = m0; m < m1; ++m) {
                        const float* xm = x + static_cast<size_t>(m) * D;
                        float* ym = y + static_cast<size_t>(m) * D;
                        double sum = 0.0;
                        for (int i = 0; i < D; ++i) sum += static_cast<double>(xm[i]);
                        float mean = static_cast<float>(sum * inv_d);
                        double var = 0.0;
                        for (int i = 0; i < D; ++i) {
                            double d = static_cast<double>(xm[i] - mean);
                            var += d * d;
                        }
                        float inv_std = 1.0f / kiri::math::sqrt(static_cast<float>(var * inv_d) + eps);
                        for (int i = 0; i < D; ++i) {
                            float v = (xm[i] - mean) * inv_std;
                            if (op.w0) v *= read_weight_f32(op.w0->ptr, op.w0->dtype, static_cast<size_t>(i));
                            if (op.w1) v += read_weight_f32(op.w1->ptr, op.w1->dtype, static_cast<size_t>(i));
                            ym[i] = v;
                        }
                    }
                } else {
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
                if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
                    float* y = reinterpret_cast<float*>(op.out_ptr);
                    for (int m = m0; m < m1; ++m) {
                        const float* xm = x + static_cast<size_t>(m) * D;
                        float* ym = y + static_cast<size_t>(m) * D;
                        double sq = 0.0;
                        for (int i = 0; i < D; ++i) sq += static_cast<double>(xm[i]) * static_cast<double>(xm[i]);
                        float inv_rms = 1.0f / kiri::math::sqrt(static_cast<float>(sq * inv_d) + eps);
                        for (int i = 0; i < D; ++i) {
                            float v = xm[i] * inv_rms;
                            if (op.w0) v *= read_weight_f32(op.w0->ptr, op.w0->dtype, static_cast<size_t>(i));
                            ym[i] = v;
                        }
                    }
                } else {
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
                if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
                    float* y = reinterpret_cast<float*>(op.out_ptr);
                    for (int i = s; i < e; ++i) y[i] = x[i] / (1.0f + kiri::math::exp(-x[i]));
                } else {
                    for (int i = s; i < e; ++i) {
                        float v = read_act_f32(op.in_ptrs[0], xdt, static_cast<size_t>(i));
                        write_act_f32(op.out_ptr, ydt, static_cast<size_t>(i), v / (1.0f + kiri::math::exp(-v)));
                    }
                }
            };
            if (n >= 4096 && n <= static_cast<size_t>(kiri::max_int())) {
                kiri_parallel_for(static_cast<int>(n), 1024, run);
            } else {
                run(0, static_cast<int>(n));
            }
            return KIRI_OK;
        }

        case OpKind::Gelu: {
            const size_t n = op.out_numel;
            const ActKind ak = op.flag0 ? ActKind::GeluTanh : ActKind::Gelu;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            auto run = [&](int s, int e) {
                if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
                    float* y = reinterpret_cast<float*>(op.out_ptr);
                    for (int i = s; i < e; ++i) y[i] = apply_act(x[i], ak);
                } else {
                    for (int i = s; i < e; ++i) {
                        float v = read_act_f32(op.in_ptrs[0], xdt, static_cast<size_t>(i));
                        write_act_f32(op.out_ptr, ydt, static_cast<size_t>(i), apply_act(v, ak));
                    }
                }
            };
            if (n >= 4096 && n <= static_cast<size_t>(kiri::max_int())) {
                kiri_parallel_for(static_cast<int>(n), 1024, run);
            } else {
                run(0, static_cast<int>(n));
            }
            return KIRI_OK;
        }

        case OpKind::Relu: {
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
            auto run = [&](int m0, int m1) {
                if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
                    float* y = reinterpret_cast<float*>(op.out_ptr);
                    for (int m = m0; m < m1; ++m) {
                        const float* a = x + static_cast<size_t>(m) * (2 * H);
                        const float* b = a + H;
                        float* ym = y + static_cast<size_t>(m) * H;
                        for (int i = 0; i < H; ++i) ym[i] = a[i] / (1.0f + kiri::math::exp(-b[i]));
                    }
                } else {
                    for (int m = m0; m < m1; ++m) {
                        const size_t x_base = static_cast<size_t>(m) * (2 * H);
                        const size_t y_base = static_cast<size_t>(m) * H;
                        for (int i = 0; i < H; ++i) {
                            float av = read_act_f32(op.in_ptrs[0], xdt, x_base + i);
                            float bv = read_act_f32(op.in_ptrs[0], xdt, x_base + H + i);
                            write_act_f32(op.out_ptr, ydt, y_base + i, av / (1.0f + kiri::math::exp(-bv)));
                        }
                    }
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
                if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                    const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
                    float* y = reinterpret_cast<float*>(op.out_ptr);
                    for (int s = s0; s < s1; ++s) {
                        int64_t o = static_cast<int64_t>(s) / inner;
                        int64_t in = static_cast<int64_t>(s) % inner;
                        size_t base = static_cast<size_t>(o * D * inner + in);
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
            run_elementwise_binary(op, [](float a, float b) { return a + b; });
            return KIRI_OK;
        }

        case OpKind::Mul: {
            run_elementwise_binary(op, [](float a, float b) { return a * b; });
            return KIRI_OK;
        }

        case OpKind::Scale: {
            const float alpha = op.f0;
            const size_t n = op.out_numel;
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;
            if (xdt == KIRI_DTYPE_F32 && ydt == KIRI_DTYPE_F32) {
                const float* x = reinterpret_cast<const float*>(op.in_ptrs[0]);
                float* y = reinterpret_cast<float*>(op.out_ptr);
                for (size_t i = 0; i < n; ++i) y[i] = x[i] * alpha;
            } else {
                for (size_t i = 0; i < n; ++i) {
                    write_act_f32(op.out_ptr, ydt, i, read_act_f32(op.in_ptrs[0], xdt, i) * alpha);
                }
            }
            return KIRI_OK;
        }

        case OpKind::ResidualAdd: {
            const float alpha = op.f0;
            if (alpha == 1.0f) {
                run_elementwise_binary(op, [](float a, float b) { return a + b; });
            } else {
                run_elementwise_binary(op, [alpha](float a, float b) { return a + alpha * b; });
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
                int64_t idx = 0;
                if (op.in_dtypes[0] == KIRI_DTYPE_I64) {
                    idx = reinterpret_cast<const int64_t*>(op.in_ptrs[0])[m];
                } else if (op.in_dtypes[0] == KIRI_DTYPE_I32) {
                    idx = static_cast<int64_t>(reinterpret_cast<const int32_t*>(op.in_ptrs[0])[m]);
                } else {
                    return KIRI_ERR_INVALID_ARG;
                }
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

        case OpKind::Transpose: {
            const int nd = op.ndim;
            const size_t n = op.out_numel;
            const size_t elem_sz = dtype_nbytes(op.out_dtype);
            if (elem_sz == 4) {
                const uint32_t* x = reinterpret_cast<const uint32_t*>(op.in_ptrs[0]);
                uint32_t* y = reinterpret_cast<uint32_t*>(op.out_ptr);
                for (size_t idx = 0; idx < n; ++idx) {
                    size_t rem = idx;
                    size_t src = 0;
                    for (int d = 0; d < nd; ++d) {
                        size_t c = rem / static_cast<size_t>(op.out_strides[d]);
                        rem %= static_cast<size_t>(op.out_strides[d]);
                        src += c * static_cast<size_t>(op.strides_a[d]);
                    }
                    y[idx] = x[src];
                }
            } else if (elem_sz == 2) {
                const uint16_t* x = reinterpret_cast<const uint16_t*>(op.in_ptrs[0]);
                uint16_t* y = reinterpret_cast<uint16_t*>(op.out_ptr);
                for (size_t idx = 0; idx < n; ++idx) {
                    size_t rem = idx;
                    size_t src = 0;
                    for (int d = 0; d < nd; ++d) {
                        size_t c = rem / static_cast<size_t>(op.out_strides[d]);
                        rem %= static_cast<size_t>(op.out_strides[d]);
                        src += c * static_cast<size_t>(op.strides_a[d]);
                    }
                    y[idx] = x[src];
                }
            } else {
                for (size_t idx = 0; idx < n; ++idx) {
                    size_t rem = idx;
                    size_t src = 0;
                    for (int d = 0; d < nd; ++d) {
                        size_t c = rem / static_cast<size_t>(op.out_strides[d]);
                        rem %= static_cast<size_t>(op.out_strides[d]);
                        src += c * static_cast<size_t>(op.strides_a[d]);
                    }
                    kiri::mem_copy(op.out_ptr + idx * elem_sz, op.in_ptrs[0] + src * elem_sz, elem_sz);
                }
            }
            return KIRI_OK;
        }

        case OpKind::Reshape: {
            if (op.out_ptr != op.in_ptrs[0]) {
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
            run_elementwise_binary(op, [](float a, float b) { return a - b; });
            return KIRI_OK;
        }
        case OpKind::Div: {
            run_elementwise_binary(op, [](float a, float b) { return a / b; });
            return KIRI_OK;
        }
        case OpKind::Neg: {
            run_elementwise_unary(op, [](float v) { return -v; });
            return KIRI_OK;
        }
        case OpKind::Exp: {
            run_elementwise_unary(op, [](float v) { return kiri::math::exp(v); });
            return KIRI_OK;
        }
        case OpKind::Log: {
            run_elementwise_unary(op, [](float v) { return kiri::math::log(v); });
            return KIRI_OK;
        }
        case OpKind::Sqrt: {
            run_elementwise_unary(op, [](float v) { return kiri::math::sqrt(v); });
            return KIRI_OK;
        }
        case OpKind::Tanh: {
            run_elementwise_unary(op, [](float v) { return kiri::math::tanh(v); });
            return KIRI_OK;
        }
        case OpKind::Sigmoid: {
            run_elementwise_unary(op, [](float v) { return 1.0f / (1.0f + kiri::math::exp(-v)); });
            return KIRI_OK;
        }
        case OpKind::Pow: {
            if (op.flag0 && op.num_inputs >= 2) {
                run_elementwise_binary(op, [](float a, float b) { return kiri::math::pow(a, b); });
            } else {
                const float e = op.f0;
                if (e == 2.0f) {
                    run_elementwise_unary(op, [](float v) { return v * v; });
                } else if (e == 0.5f) {
                    run_elementwise_unary(op, [](float v) { return kiri::math::sqrt(v); });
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
            const KiriDType dta = op.in_dtypes[1];
            const KiriDType dtb = op.in_dtypes[2];
            const KiriDType dto = op.out_dtype;
            const bool no_bcast = (op.in_numels[0] == n && op.in_numels[1] == n && op.in_numels[2] == n);

            if (no_bcast && dta == KIRI_DTYPE_F32 && dtb == KIRI_DTYPE_F32 && dto == KIRI_DTYPE_F32) {
                const float* a = reinterpret_cast<const float*>(op.in_ptrs[1]);
                const float* b = reinterpret_cast<const float*>(op.in_ptrs[2]);
                float* out = reinterpret_cast<float*>(op.out_ptr);
                for (size_t i = 0; i < n; ++i) {
                    out[i] = read_cond_bool(op.in_ptrs[0], dtc, i) ? a[i] : b[i];
                }
                return KIRI_OK;
            }
            const int nd = op.ndim;
            for (size_t idx = 0; idx < n; ++idx) {
                size_t oc = idx, oa = idx, ob = idx;
                if (!no_bcast) {
                    size_t rem = idx;
                    oc = oa = ob = 0;
                    for (int d = 0; d < nd; ++d) {
                        size_t coord = rem / static_cast<size_t>(op.out_strides[d]);
                        rem %= static_cast<size_t>(op.out_strides[d]);
                        oc += coord * static_cast<size_t>(op.strides_a[d]);
                        oa += coord * static_cast<size_t>(op.strides_b[d]);
                        ob += coord * static_cast<size_t>(op.strides_c[d]);
                    }
                }
                const bool take_a = read_cond_bool(op.in_ptrs[0], dtc, oc);
                if (dto == KIRI_DTYPE_I64 && dta == KIRI_DTYPE_I64 && dtb == KIRI_DTYPE_I64) {
                    reinterpret_cast<int64_t*>(op.out_ptr)[idx] = take_a
                        ? reinterpret_cast<const int64_t*>(op.in_ptrs[1])[oa]
                        : reinterpret_cast<const int64_t*>(op.in_ptrs[2])[ob];
                } else {
                    float v = take_a ? read_act_f32(op.in_ptrs[1], dta, oa)
                                     : read_act_f32(op.in_ptrs[2], dtb, ob);
                    write_act_f32(op.out_ptr, dto, idx, v);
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
                        float out_v = 0.0f;
                        if (is_avg) {
                            double sum = 0.0;
                            int valid = 0;
                            for (int kw = 0; kw < op.K_w; ++kw) {
                                int li = li0 + kw;
                                if (li >= 0 && li < op.L_in) {
                                    float xv = fast_f32 ? xf[x_base + li] : read_act_f32(op.in_ptrs[0], xdt, x_base + static_cast<size_t>(li));
                                    sum += static_cast<double>(xv);
                                    ++valid;
                                }
                            }
                            int denom = count_pad ? op.K_w : kiri::max_val(1, valid);
                            out_v = static_cast<float>(sum / static_cast<double>(denom));
                        } else {
                            float mx = -kiri::inf_f32();
                            for (int kw = 0; kw < op.K_w; ++kw) {
                                int li = li0 + kw;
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
                            float out_v = 0.0f;
                            if (is_avg) {
                                double sum = 0.0;
                                int valid = 0;
                                for (int kh = 0; kh < op.K_h; ++kh) {
                                    const int hi = hi0 + kh;
                                    if (hi < 0 || hi >= op.H_in) continue;
                                    const size_t row_off = x_base + static_cast<size_t>(hi) * op.W_in;
                                    for (int kw = 0; kw < op.K_w; ++kw) {
                                        const int wi = wi0 + kw;
                                        if (wi >= 0 && wi < op.W_in) {
                                            float xv = fast_f32 ? xf[row_off + wi] : read_act_f32(op.in_ptrs[0], xdt, row_off + static_cast<size_t>(wi));
                                            sum += static_cast<double>(xv);
                                            ++valid;
                                        }
                                    }
                                }
                                int denom = count_pad ? (op.K_h * op.K_w) : kiri::max_val(1, valid);
                                out_v = static_cast<float>(sum / static_cast<double>(denom));
                            } else {
                                float mx = -kiri::inf_f32();
                                for (int kh = 0; kh < op.K_h; ++kh) {
                                    const int hi = hi0 + kh;
                                    if (hi < 0 || hi >= op.H_in) continue;
                                    const size_t row_off = x_base + static_cast<size_t>(hi) * op.W_in;
                                    for (int kw = 0; kw < op.K_w; ++kw) {
                                        const int wi = wi0 + kw;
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
                    int64_t best_d = 0;
                    if (xdt == KIRI_DTYPE_I64) {
                        const int64_t* xi = reinterpret_cast<const int64_t*>(op.in_ptrs[0]);
                        int64_t best_v = xi[base];
                        for (int64_t d = 1; d < D; ++d) {
                            int64_t v = xi[base + static_cast<size_t>(d * inner)];
                            if (v > best_v) { best_v = v; best_d = d; }
                        }
                    } else if (xdt == KIRI_DTYPE_I32) {
                        const int32_t* xi = reinterpret_cast<const int32_t*>(op.in_ptrs[0]);
                        int32_t best_v = xi[base];
                        for (int64_t d = 1; d < D; ++d) {
                            int32_t v = xi[base + static_cast<size_t>(d * inner)];
                            if (v > best_v) { best_v = v; best_d = d; }
                        }
                    } else if (xdt == KIRI_DTYPE_F32) {
                        const float* xf = reinterpret_cast<const float*>(op.in_ptrs[0]);
                        float best_v = xf[base];
                        for (int64_t d = 1; d < D; ++d) {
                            float v = xf[base + static_cast<size_t>(d * inner)];
                            if (v > best_v) { best_v = v; best_d = d; }
                        }
                    } else {
                        float best_v = read_act_f32(op.in_ptrs[0], xdt, base);
                        for (int64_t d = 1; d < D; ++d) {
                            float v = read_act_f32(op.in_ptrs[0], xdt, base + static_cast<size_t>(d * inner));
                            if (v > best_v) { best_v = v; best_d = d; }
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
            const bool reflect = (op.groups != 0);
            const bool normalized = op.flag2;
            const int mode = op.stft_mode; // 0=power, 1=mag, 2=complex
            const int pad = center ? (n_fft / 2) : 0;
            const float norm_scale = normalized ? (1.0f / kiri::math::sqrt(static_cast<float>(n_fft))) : 1.0f;
            const float* win = plan.window.data();
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ydt = op.out_dtype;

            auto fetch_sample = [&](size_t x_base, int idx) -> float {
                if (idx < 0 || idx >= L) {
                    if (!reflect) return 0.0f;
                    if (L <= 1) return read_act_f32(op.in_ptrs[0], xdt, x_base);
                    int r = idx;
                    while (r < 0 || r >= L) {
                        if (r < 0) r = -r;
                        if (r >= L) r = 2 * (L - 1) - r;
                    }
                    idx = r;
                }
                if (xdt == KIRI_DTYPE_F32) {
                    return reinterpret_cast<const float*>(op.in_ptrs[0])[x_base + static_cast<size_t>(idx)];
                }
                return read_act_f32(op.in_ptrs[0], xdt, x_base + static_cast<size_t>(idx));
            };

            auto process_frame = [&](int b, int f, float* re, float* im) {
                const size_t x_base = static_cast<size_t>(b) * static_cast<size_t>(L);
                const int start = f * hop - pad;
                for (int n = 0; n < n_fft; ++n) {
                    re[n] = fetch_sample(x_base, start + n) * win[n];
                    im[n] = 0.0f;
                }
                fft_radix2_inplace(plan, re, im, false);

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

            if (n_fft <= 1024) {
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
                        float* re = sess.scratch + static_cast<size_t>(b) * 2u * static_cast<size_t>(n_fft);
                        float* im = re + n_fft;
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

            size_t per_b_floats = 2u * static_cast<size_t>(full_len) + 2u * static_cast<size_t>(n_fft);
            per_b_floats = (per_b_floats + 15u) & ~size_t(15u);

            auto run_b = [&](int b0, int b1) {
                for (int b = b0; b < b1; ++b) {
                    float* buf = sess.scratch + static_cast<size_t>(b) * per_b_floats;
                    float* ola = buf;
                    float* wsum = ola + full_len;
                    float* re = wsum + full_len;
                    float* im = re + n_fft;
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
                                re[k] = mag * static_cast<float>(kiri::math::cos(ph));
                                im[k] = mag * static_cast<float>(kiri::math::sin(ph));
                            }
                        }
                        // Conjugate symmetry for real inverse FFT
                        for (int k = n_bins; k < n_fft; ++k) {
                            re[k] = re[n_fft - k];
                            im[k] = -im[n_fft - k];
                        }
                        fft_radix2_inplace(plan, re, im, true);

                        const int pos = f * hop;
                        for (int n = 0; n < n_fft; ++n) {
                            const float w = win[n];
                            ola[pos + n]  += re[n] * w;
                            wsum[pos + n] += w * w;
                        }
                    }

                    const size_t y_base = static_cast<size_t>(b) * static_cast<size_t>(out_len);
                    for (int i = 0; i < out_len; ++i) {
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
            const KiriDType xdt = op.in_dtypes[0];
            const KiriDType ddt = op.in_dtypes[1];
            const KiriDType ydt = op.out_dtype;
            const size_t elem_sz = dtype_nbytes(ydt);
            const size_t row_bytes = static_cast<size_t>(D) * elem_sz;

            // Compute runtime T_out = max_b sum_t max(0, dur[b, t])
            int64_t t_out = 0;
            for (int b = 0; b < B; ++b) {
                int64_t sum_b = 0;
                for (int t = 0; t < T_in; ++t) {
                    int64_t d = read_index_i64(op.in_ptrs[1], ddt, static_cast<size_t>(b) * T_in + static_cast<size_t>(t));
                    if (d > 0) sum_b += d;
                }
                if (sum_b > t_out) t_out = sum_b;
            }
            if (t_out > op.max_out_t) return KIRI_ERR_SHAPE;

            // Expand frames into static arena
            const bool same_dt = (xdt == ydt);
            for (int b = 0; b < B; ++b) {
                int64_t cur = 0;
                for (int t = 0; t < T_in; ++t) {
                    int64_t d = read_index_i64(op.in_ptrs[1], ddt, static_cast<size_t>(b) * T_in + static_cast<size_t>(t));
                    if (d <= 0) continue;
                    const size_t src_row = (static_cast<size_t>(b) * T_in + static_cast<size_t>(t)) * D;
                    for (int64_t r = 0; r < d; ++r) {
                        const size_t dst_row = (static_cast<size_t>(b) * static_cast<size_t>(t_out) + static_cast<size_t>(cur)) * D;
                        if (same_dt) {
                            kiri::mem_copy(op.out_ptr + dst_row * elem_sz,
                                           op.in_ptrs[0] + src_row * elem_sz,
                                           row_bytes);
                        } else {
                            for (int k = 0; k < D; ++k) {
                                write_act_f32(op.out_ptr, ydt, dst_row + static_cast<size_t>(k),
                                              read_act_f32(op.in_ptrs[0], xdt, src_row + static_cast<size_t>(k)));
                            }
                        }
                        ++cur;
                    }
                }
                // Zero-pad any remaining frames if batch elements had different total durations
                if (cur < t_out) {
                    const size_t pad_off = (static_cast<size_t>(b) * static_cast<size_t>(t_out) + static_cast<size_t>(cur)) * D;
                    kiri::mem_set(op.out_ptr + pad_off * elem_sz, 0, static_cast<size_t>(t_out - cur) * row_bytes);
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

            if (!slot.ring) {
                if (slot.cur_len + t_new > max_len) return KIRI_ERR_SHAPE;
                const size_t write_off = static_cast<size_t>(slot.cur_len) * inner_bytes;
                for (int64_t o = 0; o < outer; ++o) {
                    kiri::mem_copy(
                        slot.data + static_cast<size_t>(o) * slot_outer_bytes + write_off,
                        op.in_ptrs[0] + static_cast<size_t>(o) * in_outer_bytes,
                        in_outer_bytes
                    );
                }
                slot.cur_len += t_new;
            } else {
                // Sliding-window ring cache up to max_len
                if (t_new >= max_len) {
                    const size_t skip = static_cast<size_t>(t_new - max_len) * inner_bytes;
                    for (int64_t o = 0; o < outer; ++o) {
                        kiri::mem_copy(
                            slot.data + static_cast<size_t>(o) * slot_outer_bytes,
                            op.in_ptrs[0] + static_cast<size_t>(o) * in_outer_bytes + skip,
                            slot_outer_bytes
                        );
                    }
                    slot.cur_len = max_len;
                } else if (slot.cur_len + t_new <= max_len) {
                    const size_t write_off = static_cast<size_t>(slot.cur_len) * inner_bytes;
                    for (int64_t o = 0; o < outer; ++o) {
                        kiri::mem_copy(
                            slot.data + static_cast<size_t>(o) * slot_outer_bytes + write_off,
                            op.in_ptrs[0] + static_cast<size_t>(o) * in_outer_bytes,
                            in_outer_bytes
                        );
                    }
                    slot.cur_len += t_new;
                } else {
                    const int64_t shift = (slot.cur_len + t_new) - max_len;
                    const int64_t keep = slot.cur_len - shift;
                    const size_t shift_bytes = static_cast<size_t>(shift) * inner_bytes;
                    const size_t keep_bytes = static_cast<size_t>(keep) * inner_bytes;
                    for (int64_t o = 0; o < outer; ++o) {
                        uint8_t* dst = slot.data + static_cast<size_t>(o) * slot_outer_bytes;
                        if (keep_bytes > 0) {
                            kiri::mem_move(dst, dst + shift_bytes, keep_bytes);
                        }
                        kiri::mem_copy(
                            dst + keep_bytes,
                            op.in_ptrs[0] + static_cast<size_t>(o) * in_outer_bytes,
                            in_outer_bytes
                        );
                    }
                    slot.cur_len = max_len;
                }
            }

            // Copy compact live [..., cur_len, ...] tensor into static arena output slot
            const size_t live_bytes = static_cast<size_t>(slot.cur_len) * inner_bytes;
            for (int64_t o = 0; o < outer; ++o) {
                kiri::mem_copy(
                    op.out_ptr + static_cast<size_t>(o) * live_bytes,
                    slot.data + static_cast<size_t>(o) * slot_outer_bytes,
                    live_bytes
                );
            }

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
) {
    if (!sess || !name || !data) return KIRI_ERR_INVALID_ARG;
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
        // Reset unbound derived symbols when an input shape changes
        if (sess->has_dynamic_dims) {
            for (auto& sd : sess->sym_dims) sd.bound = false;
        }
        rs.ndim = ndim;
        for (int i = 0; i < ndim; ++i) {
            rs.dims[i] = shape[i];
            const int sym_i = (i < smap.ndim) ? smap.sym_idx[i] : -1;
            if (sym_i >= 0) {
                sess->sym_dims[static_cast<size_t>(sym_i)].cur_val = shape[i];
                sess->sym_dims[static_cast<size_t>(sym_i)].bound = true;
            }
        }
        if (sess->has_dynamic_dims) {
            // Re-bind symbols from any other inputs that already have runtime shapes
            for (int32_t iid : sess->graph.input_ids) {
                auto iit = sess->graph.id_to_index.find(iid);
                if (iit == sess->graph.id_to_index.end() || iit->second == tidx) continue;
                const RuntimeShape& irs = sess->runtime_shapes[iit->second];
                const TensorSymMap& ismap = sess->tensor_sym_maps[iit->second];
                for (int d = 0; d < irs.ndim && d < ismap.ndim; ++d) {
                    int si = ismap.sym_idx[d];
                    if (si >= 0 && !sess->sym_dims[static_cast<size_t>(si)].bound) {
                        sess->sym_dims[static_cast<size_t>(si)].cur_val = irs.dims[d];
                        sess->sym_dims[static_cast<size_t>(si)].bound = true;
                    }
                }
            }
            sess->shapes_dirty = true;
        }
    } else {
        // Use static max shape
        rs.ndim = max_nd;
        for (int i = 0; i < max_nd; ++i) {
            rs.dims[i] = td.max_shape[static_cast<size_t>(i)];
            const int sym_i = (i < smap.ndim) ? smap.sym_idx[i] : -1;
            if (sym_i >= 0) {
                sess->sym_dims[static_cast<size_t>(sym_i)].cur_val = rs.dims[i];
                sess->sym_dims[static_cast<size_t>(sym_i)].bound = true;
            }
        }
        if (sess->has_dynamic_dims) sess->shapes_dirty = true;
    }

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
    return KIRI_OK;
}

} // namespace
} // namespace kiri

// =========================================================================
// Official Public C ABI Implementation (`include/kiri_runtime.h`)
// =========================================================================

namespace kiri {
namespace {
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
#if !defined(__wasm__)
    std::fprintf(stderr, "[kiri_runtime] %s\n", msg);
#endif
}

struct SessionGuard {
    KiriSession* ptr;
    explicit SessionGuard(KiriSession* p) : ptr(p) {}
    ~SessionGuard() { delete ptr; }
    KiriSession* release() { KiriSession* r = ptr; ptr = nullptr; return r; }
};
} // namespace
} // namespace kiri

extern "C" {

KIRI_RT_API int kiri_runtime_abi_version(void) {
    return KIRI_RUNTIME_ABI_VERSION;
}

KIRI_RT_API KiriSession* kiri_session_load(
    const char* graph_json_path,
    const char* weights_safetensors_path
) {
#if defined(__wasm__)
    (void)graph_json_path;
    (void)weights_safetensors_path;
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
    if (sz <= 0) {
        kiri::Str msg = kiri::Str("Graph JSON file is empty: ") + graph_json_path;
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
}

KIRI_RT_API KiriSession* kiri_session_load_memory(
    const uint8_t* graph_json,
    size_t graph_json_len,
    const uint8_t* weights_buf,
    size_t weights_len,
    int copy_weights
) {
    if (!graph_json || graph_json_len == 0 || !weights_buf || weights_len < 8) {
        kiri::set_load_error("kiri_session_load_memory: invalid buffer arguments");
        return nullptr;
    }

    kiri::SessionGuard sess(new KiriSession());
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
}

KIRI_RT_API void kiri_session_free(KiriSession* sess) {
    delete sess;
}

KIRI_RT_API int kiri_session_arena_stats(
    const KiriSession* sess,
    KiriArenaStats* out_stats
) {
    if (!sess || !out_stats) return KIRI_ERR_INVALID_ARG;
    out_stats->arena_bytes       = sess->arena_bytes;
    out_stats->naive_bytes       = sess->graph.naive_bytes;
    out_stats->weight_mmap_bytes = sess->weights.total_bytes();
    out_stats->num_ops           = static_cast<uint32_t>(sess->ops.size());
    out_stats->num_tensors       = static_cast<uint32_t>(sess->graph.tensors.size());
    out_stats->num_slots         = sess->graph.num_slots;
    out_stats->run_alloc_count   = sess->run_alloc_count;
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

KIRI_RT_API const char* kiri_session_input_name(const KiriSession* sess, int idx) {
    if (!sess || idx < 0 || static_cast<size_t>(idx) >= sess->graph.input_ids.size()) return nullptr;
    const kiri::TensorDesc* td = sess->graph.find_tensor(sess->graph.input_ids[static_cast<size_t>(idx)]);
    return td ? td->name.c_str() : nullptr;
}

KIRI_RT_API const char* kiri_session_output_name(const KiriSession* sess, int idx) {
    if (!sess || idx < 0 || static_cast<size_t>(idx) >= sess->graph.output_ids.size()) return nullptr;
    const kiri::TensorDesc* td = sess->graph.find_tensor(sess->graph.output_ids[static_cast<size_t>(idx)]);
    return td ? td->name.c_str() : nullptr;
}

KIRI_RT_API int kiri_session_set_input_f32(
    KiriSession* sess,
    const char* name,
    const float* data,
    const int64_t* shape,
    int ndim
) {
    return kiri::set_input_impl(sess, name, data, KIRI_DTYPE_F32, shape, ndim);
}

KIRI_RT_API int kiri_session_set_input_f16(
    KiriSession* sess,
    const char* name,
    const uint16_t* data,
    const int64_t* shape,
    int ndim
) {
    return kiri::set_input_impl(sess, name, data, KIRI_DTYPE_F16, shape, ndim);
}

KIRI_RT_API int kiri_session_set_input_i64(
    KiriSession* sess,
    const char* name,
    const int64_t* data,
    const int64_t* shape,
    int ndim
) {
    return kiri::set_input_impl(sess, name, data, KIRI_DTYPE_I64, shape, ndim);
}

KIRI_RT_API int kiri_session_run(KiriSession* sess) {
    if (!sess) return KIRI_ERR_INVALID_ARG;
    sess->run_alloc_count = 0;
#if defined(__wasm__)
    const uint64_t allocs_before = kiri_wasm_alloc_count();
#endif

    const size_t n_ops = sess->ops.size();
    if (sess->has_runtime_shape_ops) {
        // Propagate each op's shape just-in-time so data-dependent runtime shape ops
        // (length_regulate, kv_cache_update) feed live shapes into downstream ops with 0 allocs.
        for (size_t i = 0; i < n_ops; ++i) {
            if (!kiri::propagate_single_op_shape(*sess, i)) {
                sess->last_error = "Dynamic runtime shape propagation failed at op #" + kiri::to_str(i);
                return KIRI_ERR_SHAPE;
            }
            int rc = kiri::execute_op(*sess, sess->ops[i]);
            if (rc != KIRI_OK) {
                sess->last_error = "Op #" + kiri::to_str(i) + " failed with status " + kiri::to_str(rc);
                return rc;
            }
        }
        sess->shapes_dirty = false;
    } else {
        if (sess->shapes_dirty) {
            if (!kiri::propagate_runtime_shapes(*sess)) {
                sess->last_error = "Dynamic runtime shape propagation failed (check dims <= max_shape)";
                return KIRI_ERR_SHAPE;
            }
            sess->shapes_dirty = false;
        }

        for (size_t i = 0; i < n_ops; ++i) {
            int rc = kiri::execute_op(*sess, sess->ops[i]);
            if (rc != KIRI_OK) {
                sess->last_error = "Op #" + kiri::to_str(i) + " failed with status " + kiri::to_str(rc);
                return rc;
            }
        }
    }
#if defined(__wasm__)
    sess->run_alloc_count = kiri_wasm_alloc_count() - allocs_before;
#endif
    return KIRI_OK;
}

KIRI_RT_API int kiri_session_reset_state(KiriSession* sess) {
    if (!sess) return KIRI_ERR_INVALID_ARG;
    for (auto& slot : sess->kv_cache_slots) {
        slot.cur_len = 0;
    }
    for (auto& slot : sess->licm_slots) {
        slot.valid = false;
        slot.valid_x_bytes = 0;
    }
    if (sess->has_dynamic_dims || sess->has_runtime_shape_ops) {
        sess->shapes_dirty = true;
    }
    return KIRI_OK;
}

KIRI_RT_API int kiri_session_get_output_f32(
    const KiriSession* sess,
    const char* name,
    const float** out_ptr,
    int64_t* out_shape,
    int* out_ndim
) {
    if (!sess || !name || !out_ptr) return KIRI_ERR_INVALID_ARG;
    auto it = sess->output_name_to_idx.find(name);
    if (it == sess->output_name_to_idx.end()) {
        return KIRI_ERR_NOT_FOUND;
    }
    const size_t tidx = it->second;
    const kiri::TensorDesc& td = sess->graph.tensors[tidx];
    if (td.dtype != KIRI_DTYPE_F32) {
        return KIRI_ERR_INVALID_ARG;
    }
    *out_ptr = reinterpret_cast<const float*>(sess->arena + static_cast<size_t>(td.arena_offset));
    const kiri::RuntimeShape& rs = sess->runtime_shapes[tidx];
    if (out_ndim) *out_ndim = rs.ndim;
    if (out_shape) {
        int copy_nd = kiri::min_val(rs.ndim, KIRI_MAX_RANK);
        for (int i = 0; i < copy_nd; ++i) out_shape[i] = rs.dims[i];
    }
    return KIRI_OK;
}

KIRI_RT_API int kiri_session_get_output_f16(
    const KiriSession* sess,
    const char* name,
    const uint16_t** out_ptr,
    int64_t* out_shape,
    int* out_ndim
) {
    if (!sess || !name || !out_ptr) return KIRI_ERR_INVALID_ARG;
    auto it = sess->output_name_to_idx.find(name);
    if (it == sess->output_name_to_idx.end()) {
        return KIRI_ERR_NOT_FOUND;
    }
    const size_t tidx = it->second;
    const kiri::TensorDesc& td = sess->graph.tensors[tidx];
    if (td.dtype != KIRI_DTYPE_F16) {
        return KIRI_ERR_INVALID_ARG;
    }
    *out_ptr = reinterpret_cast<const uint16_t*>(sess->arena + static_cast<size_t>(td.arena_offset));
    const kiri::RuntimeShape& rs = sess->runtime_shapes[tidx];
    if (out_ndim) *out_ndim = rs.ndim;
    if (out_shape) {
        int copy_nd = kiri::min_val(rs.ndim, KIRI_MAX_RANK);
        for (int i = 0; i < copy_nd; ++i) out_shape[i] = rs.dims[i];
    }
    return KIRI_OK;
}

KIRI_RT_API int kiri_session_get_output_i64(
    const KiriSession* sess,
    const char* name,
    const int64_t** out_ptr,
    int64_t* out_shape,
    int* out_ndim
) {
    if (!sess || !name || !out_ptr) return KIRI_ERR_INVALID_ARG;
    auto it = sess->output_name_to_idx.find(name);
    if (it == sess->output_name_to_idx.end()) {
        return KIRI_ERR_NOT_FOUND;
    }
    const size_t tidx = it->second;
    const kiri::TensorDesc& td = sess->graph.tensors[tidx];
    if (td.dtype != KIRI_DTYPE_I64) {
        return KIRI_ERR_INVALID_ARG;
    }
    *out_ptr = reinterpret_cast<const int64_t*>(sess->arena + static_cast<size_t>(td.arena_offset));
    const kiri::RuntimeShape& rs = sess->runtime_shapes[tidx];
    if (out_ndim) *out_ndim = rs.ndim;
    if (out_shape) {
        int copy_nd = kiri::min_val(rs.ndim, KIRI_MAX_RANK);
        for (int i = 0; i < copy_nd; ++i) out_shape[i] = rs.dims[i];
    }
    return KIRI_OK;
}

KIRI_RT_API const char* kiri_session_last_error(const KiriSession* sess) {
    if (!sess) return kiri::g_last_load_error;
    return sess->last_error.c_str();
}

} // extern "C"
