#pragma once

/*
 * kiri_trellis_decode.hpp — Portable KIRI-Trellis (Output-Axis Bitshift-Trellis)
 * procedural codebook, bitstream extraction, and scale decode helpers.
 *
 * Shared across C++20 CPU/WASM kernels, CUDA device code, and Graph IR validation.
 * Specification: kiri/docs/KIRI_TRELLIS_SPEC.md
 *
 * Bitstream invariants (V=2 rows/step, LSB-first):
 *   n_full          = N / tile_n
 *   rem             = N % tile_n
 *   tile_steps(r)   = (r + 1) / 2
 *   tile_bytes(r)   = ((L - k_bits) + tile_steps(r) * k_bits + 7) / 8
 *   full_region     = n_full * K * tile_bytes(tile_n)
 *   total_bytes     = full_region + K * tile_bytes(rem) + 4   (4 trailing zero pad bytes)
 */

#if defined(__wasm__)
#include "kiri_wasm_compat.hpp"
#else
#include <cmath>
#include <cstdint>
#include <cstring>
#endif

#if defined(__CUDACC__)
#define KIRI_TRELLIS_HD __host__ __device__ __forceinline__
#elif defined(__GNUC__) || defined(__clang__)
#define KIRI_TRELLIS_HD inline __attribute__((always_inline))
#else
#define KIRI_TRELLIS_HD inline
#endif

namespace kiri::trellis {

static constexpr uint32_t kDefaultSeed = 0x5452454Cu; // "TREL"
static constexpr int kCodebookGaussInv = 0;
static constexpr int kCodebookIh4 = 1;
static constexpr float kIh4Scale = 0.10846522890932808f; // 1.0f / sqrtf(85.0f)

KIRI_TRELLIS_HD bool is_supported_L(int L) noexcept {
    return (L == 10 || L == 11 || L == 12 || L == 14);
}

// CPU scratch in 32-bit words. Adjacent windows share L-k_bits bits, so
// the small ih4 alphabets can decode four rows with one (L+k_bits)-bit key.
inline bool cpu_pair_windows(int L, int k_bits) noexcept {
    return k_bits <= 3 && L + k_bits <= 15;
}

inline size_t cpu_lut_elements(int L, int k_bits, int mode) noexcept {
    if (mode == kCodebookGaussInv) return size_t(2) << L;
    return size_t(1) << (L + (cpu_pair_windows(L, k_bits) ? k_bits : 0));
}

KIRI_TRELLIS_HD int tile_bytes(int tile_rows, int L, int k_bits) noexcept {
    if (tile_rows <= 0) return 0;
    const uint64_t n_steps = (uint64_t(tile_rows) + 1) / 2;
    return int(((L - k_bits) + n_steps * k_bits + 7) / 8);
}

KIRI_TRELLIS_HD uint64_t code_bytes(int N, int K, int L, int k_bits, int tile_n) noexcept {
    if (N <= 0 || K <= 0 || tile_n <= 0) return 0;
    const int n_full = N / tile_n;
    const int rem = N % tile_n;
    // Keep the logical byte count even when size_t is 32-bit (WASM).
    const uint64_t tb_full = tile_bytes(tile_n, L, k_bits);
    const uint64_t tb_last = tile_bytes(rem, L, k_bits);
    return (n_full * tb_full + tb_last) * uint64_t(K) + 4;
}

KIRI_TRELLIS_HD uint32_t hash32(uint32_t x, uint32_t seed) noexcept {
    uint32_t h = (x ^ (seed * 0x9E3779B9u)) * 0x9E3779B1u + 0x85EBCA6Bu;
    h = (h ^ (h >> 16)) * 0x7FEB352Du;
    h = (h ^ (h >> 15)) * 0x846CA68Bu;
    return h ^ (h >> 16);
}

// Peter J. Acklam rational approximation of Phi^{-1}(p), max rel error < 1.15e-9.
KIRI_TRELLIS_HD double norm_ppf_acklam(double p) noexcept {
#if defined(__wasm__)
    using kiri::math::log;
    using kiri::math::sqrt;
#endif
    constexpr double a1 = -3.969683028665376e+01;
    constexpr double a2 =  2.209460984245205e+02;
    constexpr double a3 = -2.759285104469687e+02;
    constexpr double a4 =  1.383577518672690e+02;
    constexpr double a5 = -3.066479806614716e+01;
    constexpr double a6 =  2.506628277459239e+00;

    constexpr double b1 = -5.447609879822406e+01;
    constexpr double b2 =  1.615858368580409e+02;
    constexpr double b3 = -1.556989798598866e+02;
    constexpr double b4 =  6.680131188771972e+01;
    constexpr double b5 = -1.328068155288572e+01;

    constexpr double c1 = -7.784894002430293e-03;
    constexpr double c2 = -3.223964580411365e-01;
    constexpr double c3 = -2.400758277161838e+00;
    constexpr double c4 = -2.549732539343734e+00;
    constexpr double c5 =  4.374664141464968e+00;
    constexpr double c6 =  2.938163982698783e+00;

    constexpr double d1 =  7.784695709041462e-03;
    constexpr double d2 =  3.224671290700398e-01;
    constexpr double d3 =  2.445134137142996e+00;
    constexpr double d4 =  3.754408661907416e+00;

    constexpr double p_low  = 0.02425;
    constexpr double p_high = 1.0 - p_low;

    if (p < p_low) {
        const double q = sqrt(-2.0 * log(p));
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
               ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    if (p <= p_high) {
        const double q = p - 0.5;
        const double r = q * q;
        return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
               (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    }
    const double q = sqrt(-2.0 * log(1.0 - p));
    return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
}

KIRI_TRELLIS_HD void decode_ih4_int(uint32_t w, uint32_t seed, int& s0, int& s1) noexcept {
    const uint32_t h = hash32(w, seed);
    s0 = int((h >> 0) & 0xFu) + int((h >> 4) & 0xFu) +
         int((h >> 8) & 0xFu) + int((h >> 12) & 0xFu) - 30;
    s1 = int((h >> 16) & 0xFu) + int((h >> 20) & 0xFu) +
         int((h >> 24) & 0xFu) + int((h >> 28) & 0xFu) - 30;
}

KIRI_TRELLIS_HD void decode_ih4(uint32_t w, uint32_t seed, float& u0, float& u1) noexcept {
    int s0, s1;
    decode_ih4_int(w, seed, s0, s1);
    u0 = float(s0) * kIh4Scale;
    u1 = float(s1) * kIh4Scale;
}

KIRI_TRELLIS_HD void decode_gauss_inv(uint32_t w, uint32_t seed, float& u0, float& u1) noexcept {
    constexpr double kInv2p32 = 1.0 / 4294967296.0;
    const uint32_t h0 = hash32(w, seed);
    const uint32_t h1 = hash32(w, seed ^ 0xA5A55A5Au);
    u0 = static_cast<float>(norm_ppf_acklam((double(h0) + 0.5) * kInv2p32));
    u1 = static_cast<float>(norm_ppf_acklam((double(h1) + 0.5) * kInv2p32));
}

KIRI_TRELLIS_HD void decode_codeword(uint32_t w, int codebook_mode, uint32_t seed, float& u0, float& u1) noexcept {
    if (codebook_mode == kCodebookIh4) {
        decode_ih4(w, seed, u0, u1);
    } else {
        decode_gauss_inv(w, seed, u0, u1);
    }
}

// Safe unaligned little-endian 4-byte load (works on CPU, WASM, and CUDA device code).
KIRI_TRELLIS_HD uint32_t extract_window(
    const uint8_t* tile_col_ptr,
    int t,
    int k_bits,
    uint32_t w_mask
) noexcept {
    const uint32_t bit_pos = static_cast<uint32_t>(t) * static_cast<uint32_t>(k_bits);
    const uint8_t* p = tile_col_ptr + (bit_pos >> 3);
    const uint32_t word = uint32_t(p[0]) |
                          (uint32_t(p[1]) << 8) |
                          (uint32_t(p[2]) << 16) |
                          (uint32_t(p[3]) << 24);
    return (word >> (bit_pos & 7u)) & w_mask;
}

KIRI_TRELLIS_HD float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    uint32_t exp = (uint32_t(h) >> 10) & 0x1Fu;
    uint32_t mant = uint32_t(h) & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#elif defined(__wasm__)
    return __builtin_bit_cast(float, bits);
#else
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

KIRI_TRELLIS_HD uint16_t f32_to_f16_rne(float f) noexcept {
#if defined(__CUDA_ARCH__)
    uint32_t x = __float_as_uint(f);
#elif defined(__wasm__)
    uint32_t x = __builtin_bit_cast(uint32_t, f);
#else
    uint32_t x;
    std::memcpy(&x, &f, sizeof(uint32_t));
#endif
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant != 0) return uint16_t(sign | 0x7E00u);
        return uint16_t(sign | 0x7C00u);
    }
    const int32_t new_exp = int32_t(exp) - 127 + 15;
    if (new_exp >= 31) return uint16_t(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        const uint32_t shift = uint32_t(14 - new_exp);
        uint32_t sub = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (sub & 1u))) ++sub;
        return uint16_t(sign | sub);
    }
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u))) {
        ++hmant;
        if (hmant == 0x0400u) {
            hmant = 0;
            if (new_exp + 1 >= 31) return uint16_t(sign | 0x7C00u);
            return uint16_t(sign | (uint32_t(new_exp + 1) << 10));
        }
    }
    return uint16_t(sign | (uint32_t(new_exp) << 10) | hmant);
}

KIRI_TRELLIS_HD float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = uint32_t(b) << 16;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#elif defined(__wasm__)
    return __builtin_bit_cast(float, bits);
#else
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

// Match kiri_runtime.layers.seed_vq.unpack_row_uint8_scales bit-for-bit:
//   eff = float(half(row_scale * (float(q) / 255.0f)))
// DType ints match KiriDType: 0=F32, 1=F16, 2=BF16, 4=U8.
KIRI_TRELLIS_HD float load_scale(
    const void* scales, int s_dtype,
    const void* scale_row, int sr_dtype,
    int row, int group, int n_groups
) noexcept {
    const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(n_groups) + static_cast<size_t>(group);
    if (s_dtype == 0) {
        return static_cast<const float*>(scales)[idx];
    }
    if (s_dtype == 1) {
        return f16_to_f32(static_cast<const uint16_t*>(scales)[idx]);
    }
    if (s_dtype == 2) {
        return bf16_to_f32(static_cast<const uint16_t*>(scales)[idx]);
    }
    if (s_dtype == 4 && scale_row != nullptr) {
        float rs = 0.0f;
        if (sr_dtype == 0) rs = static_cast<const float*>(scale_row)[row];
        else if (sr_dtype == 1) rs = f16_to_f32(static_cast<const uint16_t*>(scale_row)[row]);
        else if (sr_dtype == 2) rs = bf16_to_f32(static_cast<const uint16_t*>(scale_row)[row]);
        const uint8_t q = static_cast<const uint8_t*>(scales)[idx];
        return f16_to_f32(f32_to_f16_rne(rs * (static_cast<float>(q) / 255.0f)));
    }
    return 0.0f;
}

} // namespace kiri::trellis
