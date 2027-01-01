#pragma once

// Exact conversions and dot products for baseline WebAssembly SIMD128.
// No relaxed SIMD, FP16 extension or runtime imports are needed.
#if defined(__wasm__) && defined(__wasm_simd128__)
#include <stddef.h>
#include <stdint.h>
#include <wasm_simd128.h>

namespace kiri::wasm_simd {

inline v128_t load_f16x4(const uint16_t* src) {
    const v128_t h = wasm_u32x4_load16x4(src);
    const v128_t mag = wasm_v128_and(h, wasm_i32x4_splat(0x7fff));
    const v128_t sign = wasm_i32x4_shl(wasm_v128_and(h, wasm_i32x4_splat(0x8000)), 16);
    const v128_t bias = wasm_i32x4_splat((127 - 15) << 23);
    v128_t bits = wasm_i32x4_add(wasm_i32x4_shl(mag, 13), bias);
    // Exponent 31 maps to 255, preserving both infinities and NaN payloads.
    bits = wasm_i32x4_add(bits, wasm_v128_and(bias, wasm_i32x4_ge(mag, wasm_i32x4_splat(0x7c00))));
    // At 0.5 the FP32 spacing is exactly 2^-24, one FP16 subnormal unit.
    const v128_t half = wasm_f32x4_splat(0.5f);
    const v128_t sub = wasm_f32x4_sub(wasm_v128_or(mag, half), half);
    bits = wasm_v128_bitselect(sub, bits, wasm_i32x4_lt(mag, wasm_i32x4_splat(0x400)));
    return wasm_v128_or(bits, sign);
}

// Convert 32 values per branch. Subtract the lowest normal magnitude in
// unsigned 16-bit lanes: subnormal/zero and Inf/NaN now sort above 0x77ff.
template <bool Clamp = false>
inline size_t unpack_f16(const uint16_t* src, float* dst, size_t n, float minimum = 0.0f) {
    auto store = [&](size_t i, v128_t x) {
        if constexpr (Clamp) x = wasm_f32x4_pmax(x, wasm_f32x4_splat(minimum));
        wasm_v128_store(dst + i, x);
    };
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        v128_t h[4], largest = {};
        for (int j = 0; j < 4; ++j) {
            h[j] = wasm_v128_load(src + i + j*8);
            v128_t m = wasm_v128_and(h[j], wasm_i16x8_splat(0x7fff));
            largest = wasm_u16x8_max(largest, wasm_i16x8_sub(m, wasm_i16x8_splat(0x400)));
        }
        if (wasm_v128_any_true(wasm_u16x8_ge(largest, wasm_i16x8_splat(0x7800)))) {
            for (int j = 0; j < 32; j += 4) store(i + j, load_f16x4(src + i + j));
            continue;
        }
        for (int j = 0; j < 4; ++j) {
            // Interleave the low mantissa bits with rebased high halves.
            const v128_t lo = wasm_i16x8_shl(h[j], 13);
            const v128_t mag = wasm_v128_and(h[j], wasm_i16x8_splat(0x7fff));
            const v128_t sign = wasm_v128_and(h[j], wasm_i16x8_splat(0x8000));
            const v128_t hi = wasm_v128_or(sign, wasm_i16x8_add(
                wasm_u16x8_shr(mag, 3), wasm_i16x8_splat((127 - 15) << 7)));
            store(i + j*8, wasm_i16x8_shuffle(lo, hi, 0,8,1,9,2,10,3,11));
            store(i + j*8 + 4, wasm_i16x8_shuffle(lo, hi, 4,12,5,13,6,14,7,15));
        }
    }
    for (; i + 4 <= n; i += 4) store(i, load_f16x4(src + i));
    return i;
}

inline v128_t load_bf16x4(const uint16_t* src) {
    return wasm_i32x4_shl(wasm_u32x4_load16x4(src), 16);
}

// Return four zero-extended binary16 values for packing with narrow_i32x4.
inline v128_t to_f16x4(v128_t x) {
    const v128_t mag = wasm_v128_and(x, wasm_i32x4_splat(0x7fffffff));
    const v128_t sign = wasm_v128_and(wasm_u32x4_shr(x, 16), wasm_i32x4_splat(0x8000));
    const v128_t odd = wasm_v128_and(wasm_u32x4_shr(mag, 13), wasm_i32x4_splat(1));
    const v128_t offset = wasm_i32x4_splat(0xfff - ((127 - 15) << 23));
    v128_t rounded = wasm_u32x4_shr(wasm_i32x4_add(wasm_i32x4_add(mag, offset), odd), 13);
    // Adding 0.5 rounds subnormals to nearest-even before removing the bias.
    const v128_t half = wasm_f32x4_splat(0.5f);
    const v128_t sub = wasm_i32x4_sub(wasm_f32x4_add(mag, half), half);
    rounded = wasm_v128_bitselect(sub, rounded, wasm_i32x4_lt(mag, wasm_i32x4_splat(0x38800000)));
    rounded = wasm_u32x4_min(rounded, wasm_i32x4_splat(0x7c00));
    rounded = wasm_v128_bitselect(wasm_i32x4_splat(0x7e00), rounded,
                                  wasm_i32x4_gt(mag, wasm_i32x4_splat(0x7f800000)));
    return wasm_v128_or(sign, rounded);
}

inline v128_t to_bf16x4(v128_t x) {
    const v128_t hi = wasm_u32x4_shr(x, 16);
    const v128_t odd = wasm_v128_and(hi, wasm_i32x4_splat(1));
    const v128_t rounded = wasm_i32x4_add(x, wasm_i32x4_add(wasm_i32x4_splat(0x7fff), odd));
    const v128_t mag = wasm_v128_and(x, wasm_i32x4_splat(0x7fffffff));
    const v128_t nan = wasm_i32x4_gt(mag, wasm_i32x4_splat(0x7f800000));
    return wasm_v128_bitselect(wasm_v128_or(hi, wasm_i32x4_splat(0x40)),
                               wasm_u32x4_shr(rounded, 16), nan);
}

template <bool BF16>
inline void store_float16x8(uint16_t* dst, const float* src) {
    const v128_t a = wasm_v128_load(src);
    const v128_t b = wasm_v128_load(src + 4);
    const v128_t lo = BF16 ? to_bf16x4(a) : to_f16x4(a);
    const v128_t hi = BF16 ? to_bf16x4(b) : to_f16x4(b);
    wasm_v128_store(dst, wasm_u16x8_narrow_i32x4(lo, hi));
}

// Quantized dots reduce (0+2)+(1+3), while F32 dense dots use (0+1)+(2+3).
// Preserve both established reduction orders, grouping four outputs in SIMD.
template <bool PairAdjacent = false>
inline v128_t hsum_four(v128_t a, v128_t b, v128_t c, v128_t d) {
    v128_t ab, cd;
    if constexpr (PairAdjacent) {
        ab = wasm_f32x4_add(wasm_i32x4_shuffle(a, b, 0, 2, 4, 6), wasm_i32x4_shuffle(a, b, 1, 3, 5, 7));
        cd = wasm_f32x4_add(wasm_i32x4_shuffle(c, d, 0, 2, 4, 6), wasm_i32x4_shuffle(c, d, 1, 3, 5, 7));
    } else {
        ab = wasm_f32x4_add(wasm_i32x4_shuffle(a, b, 0, 1, 4, 5), wasm_i32x4_shuffle(a, b, 2, 3, 6, 7));
        cd = wasm_f32x4_add(wasm_i32x4_shuffle(c, d, 0, 1, 4, 5), wasm_i32x4_shuffle(c, d, 2, 3, 6, 7));
    }
    return wasm_f32x4_add(wasm_i32x4_shuffle(ab, cd, 0, 2, 4, 6), wasm_i32x4_shuffle(ab, cd, 1, 3, 5, 7));
}

// len is a multiple of four. A 2x4 tile shares x across four outputs and weights
// across two rows, leaving room for loads in V8's SIMD register file.
template <bool PairAdjacent>
inline void dot_2x4(const float* x0, const float* x1, const float* const w[4], int len,
                    v128_t& s0, v128_t& s1) {
    v128_t a[4] = {}, b[4] = {};
    for (int j = 0; j < len; j += 4) {
        v128_t u = wasm_v128_load(x0 + j);
        v128_t v = wasm_v128_load(x1 + j);
        for (int nr = 0; nr < 4; ++nr) {
            v128_t q = wasm_v128_load(w[nr] + j);
            a[nr] = wasm_f32x4_add(a[nr], wasm_f32x4_mul(q, u));
            b[nr] = wasm_f32x4_add(b[nr], wasm_f32x4_mul(q, v));
        }
    }
    s0 = hsum_four<PairAdjacent>(a[0], a[1], a[2], a[3]);
    s1 = hsum_four<PairAdjacent>(b[0], b[1], b[2], b[3]);
}

inline void transpose4(v128_t& a, v128_t& b, v128_t& c, v128_t& d) {
    const v128_t ab0 = wasm_i32x4_shuffle(a, b, 0, 4, 1, 5);
    const v128_t ab1 = wasm_i32x4_shuffle(a, b, 2, 6, 3, 7);
    const v128_t cd0 = wasm_i32x4_shuffle(c, d, 0, 4, 1, 5);
    const v128_t cd1 = wasm_i32x4_shuffle(c, d, 2, 6, 3, 7);
    a = wasm_i32x4_shuffle(ab0, cd0, 0, 1, 4, 5);
    b = wasm_i32x4_shuffle(ab0, cd0, 2, 3, 6, 7);
    c = wasm_i32x4_shuffle(ab1, cd1, 0, 1, 4, 5);
    d = wasm_i32x4_shuffle(ab1, cd1, 2, 3, 6, 7);
}

// One 4x4 tile of untyped elements. The two-stage interleave handles
// 1/2-byte values without widening them or losing any payload bits.
template <size_t Width>
inline void transpose_tile(const uint8_t* src, size_t xs, uint8_t* dst, size_t ys) {
    if constexpr (Width == 8) {
        for (int i = 0; i < 4; i += 2) {
            for (int j = 0; j < 4; j += 2) {
                const uint8_t* x = src + i * xs + j * Width;
                uint8_t* y = dst + j * ys + i * Width;
                const auto a = wasm_v128_load(x), b = wasm_v128_load(x + xs);
                wasm_v128_store(y, wasm_i64x2_shuffle(a, b, 0, 2));
                wasm_v128_store(y + ys, wasm_i64x2_shuffle(a, b, 1, 3));
            }
        }
    } else if constexpr (Width == 4) {
        v128_t a = wasm_v128_load(src), b = wasm_v128_load(src + xs);
        v128_t c = wasm_v128_load(src + 2 * xs), d = wasm_v128_load(src + 3 * xs);
        transpose4(a, b, c, d);
        wasm_v128_store(dst, a);
        wasm_v128_store(dst + ys, b);
        wasm_v128_store(dst + 2 * ys, c);
        wasm_v128_store(dst + 3 * ys, d);
    } else if constexpr (Width == 2) {
        auto zip = [xs](const uint8_t* p) {
            auto a = wasm_v128_load64_zero(p), b = wasm_v128_load64_zero(p + xs);
            return wasm_i16x8_shuffle(a, b, 0, 8, 1, 9, 2, 10, 3, 11);
        };
        const auto a = zip(src), b = zip(src + 2 * xs);
        const auto lo = wasm_i32x4_shuffle(a, b, 0, 4, 1, 5);
        const auto hi = wasm_i32x4_shuffle(a, b, 2, 6, 3, 7);
        wasm_v128_store64_lane(dst, lo, 0);
        wasm_v128_store64_lane(dst + ys, lo, 1);
        wasm_v128_store64_lane(dst + 2 * ys, hi, 0);
        wasm_v128_store64_lane(dst + 3 * ys, hi, 1);
    } else {
        auto zip = [xs](const uint8_t* p) {
            auto a = wasm_v128_load32_zero(p), b = wasm_v128_load32_zero(p + xs);
            return wasm_i8x16_shuffle(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        };
        const auto a = zip(src), b = zip(src + 2 * xs);
        const auto cols = wasm_i16x8_shuffle(a, b, 0, 8, 1, 9, 2, 10, 3, 11);
        wasm_v128_store32_lane(dst, cols, 0);
        wasm_v128_store32_lane(dst + ys, cols, 1);
        wasm_v128_store32_lane(dst + 2 * ys, cols, 2);
        wasm_v128_store32_lane(dst + 3 * ys, cols, 3);
    }
}

// Write four adjacent output columns at a time and limit the strided
// source working set on large matrices. The suffix can be a packed item.
template <size_t Width>
inline void transpose_plane(const uint8_t* x, uint8_t* y, size_t rows, size_t cols) {
    const size_t xs = cols * Width, ys = rows * Width;
    const size_t r4 = rows & ~size_t(3), c4 = cols & ~size_t(3);
    constexpr size_t block = 128;
    for (size_t start = 0; start < r4; start += block) {
        const size_t end = start + block < r4 ? start + block : r4;
        for (size_t c = 0; c < c4; c += 4) {
            for (size_t r = start; r < end; r += 4) {
                transpose_tile<Width>(x + r * xs + c * Width, xs, y + c * ys + r * Width, ys);
            }
        }
    }
    if (cols != c4 || rows != r4) {
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = r < r4 ? c4 : 0; c < cols; ++c) {
                __builtin_memcpy(y + c * ys + r * Width, x + r * xs + c * Width, Width);
            }
        }
    }
}

inline void store_mm(float* dst, v128_t sum, float alpha, float beta) {
    v128_t value = wasm_f32x4_mul(wasm_f32x4_splat(alpha), sum);
    if (beta != 0.0f) {
        value = wasm_f32x4_add(wasm_f32x4_mul(wasm_f32x4_splat(beta), wasm_v128_load(dst)), value);
    }
    wasm_v128_store(dst, value);
}

// SGEMM keeps ascending-k order. Up to eight independent vectors share
// contiguous rows of B while leaving space for the input vectors in V8.
template <int Rows, int Vectors>
inline void sgemm_tile(int K, const float* a, int lda, const float* b, int ldb,
                       float* c, int ldc, float alpha, float beta, bool resume = false, int step = 1) {
    v128_t sums[Rows][Vectors] = {};
    if (resume) {
        for (int r = 0; r < Rows; ++r)
            for (int j = 0; j < Vectors; ++j) sums[r][j] = wasm_v128_load(c + r*ldc + 4*j);
    }
    for (int k = 0; k < K; ++k) {
        const float* w = b + static_cast<size_t>(k) * ldb;
        for (int r = 0; r < Rows; ++r) {
            const v128_t x = wasm_v128_load32_splat(a + r*lda + k*step);
            for (int j = 0; j < Vectors; ++j) {
                sums[r][j] = wasm_f32x4_add(sums[r][j], wasm_f32x4_mul(x, wasm_v128_load(w + 4*j)));
            }
        }
    }
    for (int r = 0; r < Rows; ++r)
        for (int j = 0; j < Vectors; ++j)
            store_mm(c + r*ldc + 4*j, sums[r][j], alpha, beta);
}

// A single query or a narrow tail needs no panel. Transpose the products
// in registers so each lane accumulates a different output, in k order.
template <int Vectors>
inline void sgemm_nt_row(int K, const float* a, const float* b, int ldb,
                         float* c, float alpha, float beta) {
    v128_t sums[Vectors] = {};
    int k = 0;
    for (; k + 4 <= K; k += 4) {
        const v128_t x = wasm_v128_load(a + k);
        for (int j = 0; j < Vectors; ++j) {
            const float* src = b + 4*j*ldb + k;
            v128_t p0 = wasm_f32x4_mul(x, wasm_v128_load(src));
            v128_t p1 = wasm_f32x4_mul(x, wasm_v128_load(src + ldb));
            v128_t p2 = wasm_f32x4_mul(x, wasm_v128_load(src + 2*ldb));
            v128_t p3 = wasm_f32x4_mul(x, wasm_v128_load(src + 3*ldb));
            transpose4(p0, p1, p2, p3);
            sums[j] = wasm_f32x4_add(wasm_f32x4_add(sums[j], p0), p1);
            sums[j] = wasm_f32x4_add(wasm_f32x4_add(sums[j], p2), p3);
        }
    }
    for (; k < K; ++k) {
        for (int j = 0; j < Vectors; ++j) {
            const float* p = b + 4*j*ldb + k;
            v128_t y = wasm_f32x4_make(p[0], p[ldb], p[2*ldb], p[3*ldb]);
            sums[j] = wasm_f32x4_add(sums[j], wasm_f32x4_mul(wasm_v128_load32_splat(a + k), y));
        }
    }
    for (int j = 0; j < Vectors; ++j) store_mm(c + 4*j, sums[j], alpha, beta);
}

// A resumed block reads the unscaled running sums. This keeps ascending k
// order across tiles, without rounding partial dot products separately.
inline void sgemm_nn(int M, int N, int K, float alpha, const float* a, int lda,
                     const float* b, int ldb, float beta, float* c, int ldc, bool resume = false) {
    int n = 0;
    if (M == 1) {
        for (; n + 32 <= N; n += 32)
            sgemm_tile<1, 8>(K, a, lda, b + n, ldb, c + n, ldc, alpha, beta, resume);
    }
    for (; n + 16 <= N; n += 16) {
        int m = 0;
        for (; m + 2 <= M; m += 2)
            sgemm_tile<2, 4>(K, a + m*lda, lda, b + n, ldb, c + m*ldc + n, ldc, alpha, beta, resume);
        if (m < M) sgemm_tile<1, 4>(K, a + m*lda, lda, b + n, ldb, c + m*ldc + n, ldc, alpha, beta, resume);
    }
    for (; n + 8 <= N; n += 8) {
        for (int m = 0; m < M; ++m)
            sgemm_tile<1, 2>(K, a + m*lda, lda, b + n, ldb, c + m*ldc + n, ldc, alpha, beta, resume);
    }
    for (; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            float& dst = c[m*ldc + n];
            float sum = resume ? dst : 0.0f;
            for (int k = 0; k < K; ++k) sum += a[m*lda + k] * b[k*ldb + n];
            dst = beta == 0.0f ? alpha * sum : beta * dst + alpha * sum;
        }
    }
}

// Return the number of completed columns. Tail columns use scalar SGEMM.
inline int sgemm_columns(bool trans_a, bool trans_b, int M, int N, int K,
                          float alpha, const float* a, int lda, const float* b, int ldb,
                          float beta, float* c, int ldc) {
    int n = 0;
    if (trans_a) {
        if (trans_b) return 0;
        for (; n + 16 <= N; n += 16)
            for (int m = 0; m < M; ++m)
                sgemm_tile<1, 4>(K, a + m, 1, b + n, ldb, c + m*ldc + n, ldc, alpha, beta, false, lda);
        return n;
    }
    if (!trans_b) {
        constexpr int block = 32;
        // Block large (>= 2 MiB) right operands so adjacent columns can reuse cache lines.
        if (N >= 32 && K > block && uint64_t(K) * N >= 512u * 1024u &&
            alpha == 1.0f && beta == 0.0f) {
            for (int k = 0; k < K; k += block) {
                const int len = K - k < block ? K - k : block;
                sgemm_nn(M, N, len, 1.0f, a + k, lda, b + k*ldb, ldb, 0.0f, c, ldc, k != 0);
            }
        } else {
            sgemm_nn(M, N, K, alpha, a, lda, b, ldb, beta, c, ldc);
        }
        return N;
    }

    // Transpose a bounded panel of eight keys once for all queries.
    constexpr int max_width = 8192 / (8 * sizeof(float));
    if (M >= 2 && K <= max_width) {
        alignas(16) float panel[8 * max_width];
        for (; n + 8 <= N; n += 8) {
            for (int j = 0; j < 8; j += 4) {
                const float* src = b + static_cast<size_t>(n + j) * ldb;
                int k = 0;
                for (; k + 4 <= K; k += 4) {
                    v128_t u0 = wasm_v128_load(src + k), u1 = wasm_v128_load(src + ldb + k);
                    v128_t u2 = wasm_v128_load(src + 2*ldb + k), u3 = wasm_v128_load(src + 3*ldb + k);
                    transpose4(u0, u1, u2, u3);
                    wasm_v128_store(panel + 8*k + j, u0);
                    wasm_v128_store(panel + 8*k + j + 8, u1);
                    wasm_v128_store(panel + 8*k + j + 16, u2);
                    wasm_v128_store(panel + 8*k + j + 24, u3);
                }
                for (; k < K; ++k)
                    for (int i = 0; i < 4; ++i) panel[8*k + j + i] = src[i*ldb + k];
            }
            int m = 0;
            for (; m + 4 <= M; m += 4)
                sgemm_tile<4, 2>(K, a + m*lda, lda, panel, 8, c + m*ldc + n, ldc, alpha, beta);
            if (m + 2 <= M) {
                sgemm_tile<2, 2>(K, a + m*lda, lda, panel, 8, c + m*ldc + n, ldc, alpha, beta);
                m += 2;
            }
            if (m < M) sgemm_tile<1, 2>(K, a + m*lda, lda, panel, 8, c + m*ldc + n, ldc, alpha, beta);
        }
    }
    if (n + 4 > N) return n;
    for (int m = 0; m < M; ++m) {
        int j = n;
        for (; j + 8 <= N; j += 8)
            sgemm_nt_row<2>(K, a + m*lda, b + j*ldb, ldb, c + m*ldc + j, alpha, beta);
        if (j + 4 <= N) sgemm_nt_row<1>(K, a + m*lda, b + j*ldb, ldb, c + m*ldc + j, alpha, beta);
    }
    return N & ~3;
}

// FP16/BF16 dense dots are accumulated strictly from left to right. Vectorize
// across output channels to preserve that order, and share one decoded panel
// across all batch rows. packed has space for four FP32 rows.
template <bool BF16>
inline void dense_16x4(const float* x, const uint16_t* w, float* y, float* packed,
                       int M, int N, int K, v128_t bias, bool has_bias, bool accumulate) {
    auto load = [](const uint16_t* src) {
        return BF16 ? load_bf16x4(src) : load_f16x4(src);
    };
    auto load_tail = [&](int k) {
        const uint16_t tail[4] = {w[k], w[K + k], w[2*K + k], w[3*K + k]};
        return load(tail);
    };
    auto store = [&](int m, v128_t value) {
        float* dst = y + static_cast<size_t>(m) * N;
        if (has_bias) value = wasm_f32x4_add(value, bias);
        if (accumulate) value = wasm_f32x4_add(wasm_v128_load(dst), value);
        wasm_v128_store(dst, value);
    };
    if (M == 1) {
        v128_t acc = {};
        for (int k = 0; k + 4 <= K; k += 4) {
            const v128_t a = wasm_v128_load(x + k);
            v128_t q0 = wasm_f32x4_mul(a, load(w + k));
            v128_t q1 = wasm_f32x4_mul(a, load(w + K + k));
            v128_t q2 = wasm_f32x4_mul(a, load(w + 2*K + k));
            v128_t q3 = wasm_f32x4_mul(a, load(w + 3*K + k));
            transpose4(q0, q1, q2, q3);
            acc = wasm_f32x4_add(acc, q0);
            acc = wasm_f32x4_add(acc, q1);
            acc = wasm_f32x4_add(acc, q2);
            acc = wasm_f32x4_add(acc, q3);
        }
        for (int k = K & ~3; k < K; ++k) {
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load32_splat(x + k), load_tail(k)));
        }
        store(0, acc);
        return;
    }
    for (int k = 0; k + 4 <= K; k += 4) {
        v128_t q0 = load(w + k), q1 = load(w + K + k);
        v128_t q2 = load(w + 2*K + k), q3 = load(w + 3*K + k);
        transpose4(q0, q1, q2, q3);
        wasm_v128_store(packed + 4*k, q0);
        wasm_v128_store(packed + 4*k + 4, q1);
        wasm_v128_store(packed + 4*k + 8, q2);
        wasm_v128_store(packed + 4*k + 12, q3);
    }
    for (int k = K & ~3; k < K; ++k) wasm_v128_store(packed + 4*k, load_tail(k));
    int m = 0;
    for (; m + 4 <= M; m += 4) {
        const float* in = x + static_cast<size_t>(m) * K;
        v128_t sums[4] = {};
        for (int k = 0; k < K; ++k) {
            const v128_t q = wasm_v128_load(packed + 4*k);
            for (int i = 0; i < 4; ++i) {
                const v128_t a = wasm_v128_load32_splat(in + i*K + k);
                sums[i] = wasm_f32x4_add(sums[i], wasm_f32x4_mul(a, q));
            }
        }
        for (int i = 0; i < 4; ++i) store(m + i, sums[i]);
    }
    for (; m < M; ++m) {
        const float* in = x + static_cast<size_t>(m) * K;
        v128_t sum = {};
        for (int k = 0; k < K; ++k) {
            v128_t q = wasm_v128_load(packed + 4*k);
            sum = wasm_f32x4_add(sum, wasm_f32x4_mul(wasm_v128_load32_splat(in + k), q));
        }
        store(m, sum);
    }
}

} // namespace kiri::wasm_simd
#endif
