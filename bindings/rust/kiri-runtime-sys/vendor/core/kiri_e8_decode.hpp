#pragma once
#include <stdint.h>

#if defined(__CUDACC__)
#define KIRI_E8_INLINE __device__ __forceinline__
#elif defined(__GNUC__) || defined(__clang__)
#define KIRI_E8_INLINE inline __attribute__((always_inline))
#else
#define KIRI_E8_INLINE inline
#endif
#if !defined(__CUDACC__) && defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#include <arm_neon.h>
#define KIRI_E8_NEON 1
#endif

namespace kiri::quant {

// Exact integer Conway-Sloane for E8 with input Y = round(y * 2^22).
// Returns q2 = 2 * q (exact integers; all even for D8, all odd for D8+0.5).
// Uses integer operations for deterministic tie breaking on CPU and CUDA.
#if defined(KIRI_E8_NEON)
KIRI_E8_INLINE void cvp_e8_scaled22_neon(
    int32x4_t y_lo, int32x4_t y_hi,
    int32x4_t& q2_lo, int32x4_t& q2_hi
) {
    static constexpr int32_t HALF = 1 << 21;
    static constexpr int32_t ONE  = 1 << 22;
    const int32x4_t v_half = vdupq_n_s32(HALF);
    const int32x4_t v_tie0 = {7, 6, 5, 4};
    const int32x4_t v_tie1 = {3, 2, 1, 0};
    const int32x4_t v_idx0 = {0, 1, 2, 3};
    const int32x4_t v_idx1 = {4, 5, 6, 7};

    // Candidate 0: D8 (100% branchless parity flip)
    int32x4_t r0_lo = vshrq_n_s32(vaddq_s32(y_lo, v_half), 22);
    int32x4_t r0_hi = vshrq_n_s32(vaddq_s32(y_hi, v_half), 22);
    int32x4_t df0_lo = vsubq_s32(y_lo, vshlq_n_s32(r0_lo, 22));
    int32x4_t df0_hi = vsubq_s32(y_hi, vshlq_n_s32(r0_hi, 22));
    int32x4_t ad0_lo = vabsq_s32(df0_lo);
    int32x4_t ad0_hi = vabsq_s32(df0_hi);
    // Half-integer distances are HALF - abs(diff0). The difference of
    // squared scores divided by ONE therefore fits in signed 32 bits.
    int32_t score = vaddvq_s32(vaddq_s32(ad0_lo, ad0_hi)) - 2 * ONE;
    {
        int32_t par = vaddvq_s32(vaddq_s32(r0_lo, r0_hi)) & 1;
        int32x4_t k0 = vorrq_s32(vshlq_n_s32(ad0_lo, 3), v_tie0);
        int32x4_t k1 = vorrq_s32(vshlq_n_s32(ad0_hi, 3), v_tie1);
        int32_t best = vmaxvq_s32(vmaxq_s32(k0, k1));
        int32_t old_ad = best >> 3;
        score += par * (ONE - 2 * old_ad);
        int32x4_t v_idx = vdupq_n_s32(par ? (7 - (best & 7)) : -1);
        uint32x4_t m_lo = vceqq_s32(v_idx0, v_idx);
        uint32x4_t m_hi = vceqq_s32(v_idx1, v_idx);
        int32x4_t st_lo = vbslq_s32(vcgeq_s32(df0_lo, vdupq_n_s32(0)), vdupq_n_s32(1), vdupq_n_s32(-1));
        int32x4_t st_hi = vbslq_s32(vcgeq_s32(df0_hi, vdupq_n_s32(0)), vdupq_n_s32(1), vdupq_n_s32(-1));
        r0_lo = vaddq_s32(r0_lo, vandq_s32(st_lo, vreinterpretq_s32_u32(m_lo)));
        r0_hi = vaddq_s32(r0_hi, vandq_s32(st_hi, vreinterpretq_s32_u32(m_hi)));
    }

    // Candidate 1: D8 + 0.5 (100% branchless parity flip)
    int32x4_t y1_lo = vsubq_s32(y_lo, v_half);
    int32x4_t y1_hi = vsubq_s32(y_hi, v_half);
    int32x4_t r1_lo = vshrq_n_s32(y_lo, 22);
    int32x4_t r1_hi = vshrq_n_s32(y_hi, 22);
    int32x4_t df1_lo = vsubq_s32(y1_lo, vshlq_n_s32(r1_lo, 22));
    int32x4_t df1_hi = vsubq_s32(y1_hi, vshlq_n_s32(r1_hi, 22));
    int32x4_t ad1_lo = vabsq_s32(df1_lo);
    int32x4_t ad1_hi = vabsq_s32(df1_hi);
    {
        int32_t par = vaddvq_s32(vaddq_s32(r1_lo, r1_hi)) & 1;
        int32x4_t k0 = vorrq_s32(vshlq_n_s32(ad1_lo, 3), v_tie0);
        int32x4_t k1 = vorrq_s32(vshlq_n_s32(ad1_hi, 3), v_tie1);
        int32_t best = vmaxvq_s32(vmaxq_s32(k0, k1));
        int32_t old_ad = best >> 3;
        score -= par * (ONE - 2 * old_ad);
        int32x4_t v_idx = vdupq_n_s32(par ? (7 - (best & 7)) : -1);
        uint32x4_t m_lo = vceqq_s32(v_idx0, v_idx);
        uint32x4_t m_hi = vceqq_s32(v_idx1, v_idx);
        int32x4_t st_lo = vbslq_s32(vcgeq_s32(df1_lo, vdupq_n_s32(0)), vdupq_n_s32(1), vdupq_n_s32(-1));
        int32x4_t st_hi = vbslq_s32(vcgeq_s32(df1_hi, vdupq_n_s32(0)), vdupq_n_s32(1), vdupq_n_s32(-1));
        r1_lo = vaddq_s32(r1_lo, vandq_s32(st_lo, vreinterpretq_s32_u32(m_lo)));
        r1_hi = vaddq_s32(r1_hi, vandq_s32(st_hi, vreinterpretq_s32_u32(m_hi)));
    }

    uint32x4_t win0 = vdupq_n_u32((score <= 0) ? 0xFFFFFFFFu : 0u);
    q2_lo = vbslq_s32(win0, vshlq_n_s32(r0_lo, 1), vaddq_s32(vshlq_n_s32(r1_lo, 1), vdupq_n_s32(1)));
    q2_hi = vbslq_s32(win0, vshlq_n_s32(r0_hi, 1), vaddq_s32(vshlq_n_s32(r1_hi, 1), vdupq_n_s32(1)));
}
#endif

// Each signed 32-bit lane is an independent code (scalar, SIMD128 or AVX2).
template <typename V>
KIRI_E8_INLINE void cvp_e8_scaled22(const V Y[8], V q2[8]) {
#if defined(KIRI_E8_NEON)
    int32x4_t ql, qh;
    cvp_e8_scaled22_neon(vld1q_s32(Y), vld1q_s32(Y + 4), ql, qh);
    vst1q_s32(q2, ql);
    vst1q_s32(q2 + 4, qh);
#else
    // For distance d to the nearest integer, the half-integer candidate is
    // HALF - d away. The difference of their squared distances divided by
    // ONE is d - ONE/4. Reversing one coordinate to fix odd parity costs
    // ONE - 2*d for the integer candidate or 2*d for the half-integer one.
    constexpr int32_t ONE = 1 << 22, HALF = ONE / 2;
    V score = V{} - 2 * ONE, par0{}, par1{};
    V largest = V{} - 1, smallest = V{} + ONE * 16;
    for (int i = 0; i < 8; ++i) {
        const V r = (Y[i] + HALF) >> 22;
        const V e = Y[i] - r * ONE;
        const V d = e < 0 ? -e : e;
        score += d;
        par0 ^= r;
        par1 ^= Y[i] >> 22;
        // Pack the index and direction below the distance. Complement the
        // tie-break bits for max so both candidates pick the first index.
        const V key = d * 16 + i * 2 + ((e >= 0) & 1);
        largest = (key ^ 15) > largest ? key ^ 15 : largest;
        smallest = key < smallest ? key : smallest;
    }
    score += (par0 & 1) * (ONE - 2 * (largest >> 4)) - (par1 & 1) * (2 * (smallest >> 4));
    const auto odd = score > 0;
    const V key = odd ? smallest : largest;
    const V index = ((key >> 1) & 7) ^ (odd ? 0 : 7);
    const V correction = ((key & 1) ? -2 : 2) * ((odd ? par1 : par0) & 1);
    for (int i = 0; i < 8; ++i) {
        const V q = 2 * ((Y[i] + (odd ? 0 : HALF)) >> 22) + (odd & 1);
        q2[i] = q + (index == i ? correction : 0);
    }
#endif
}

// Exact algebraic decode for 20-bit codes. u4 is four times each E8 coordinate.
template <typename V, typename Out>
KIRI_E8_INLINE void decode_e8_k5_i8(const V& code, Out u4[8]) {
    const V d0 =  code        & 3;
    const V d1 = (code >>  2) & 3;
    const V d2 = (code >>  4) & 3;
    const V d3 = (code >>  6) & 3;
    const V d4 = (code >>  8) & 7;
    const V d5 = (code >> 11) & 7;
    const V d6 = (code >> 14) & 7;
    const V d7 = (code >> 17) & 7;

    // 4 * (digits @ b_tilde_k5 + 0.25) = 1 + 2 * (digits @ (2 * b_tilde_k5))
    V x4[8];
    x4[0] = 1 + 2 * (-2 * d1 + d6);
    x4[1] = 1 + 2 * ( 4 * d0 + 2 * d1 - 4 * d2 - 2 * d3 + d6);
    x4[2] = 1 + 2 * ( 2 * d1 + 2 * d2 + 2 * d3 + d6);
    x4[3] = 1 + 2 * (-2 * d1 + 2 * d2 - 4 * d3 + 8 * d4 - 6 * d5 - 3 * d6 - 2 * d7);
    x4[4] = 1 + 2 * (-2 * d2 + 4 * d3 - 10 * d4 + 6 * d5 + 5 * d6 + 2 * d7);
    x4[5] = 1 + 2 * ( 2 * d2 - 2 * d3 + 6 * d4 - 2 * d5 + d6);
    x4[6] = 1 + 2 * ( 2 * d3 - 4 * d4 + 2 * d5 + d6);
    x4[7] = 1 + 2 * (d6);

    // Exact tie-breaking offset multiplied by 2^19.
    constexpr int32_t tie[8] = {1, 3, 9, 27, 81, 243, 729, 2187};
    V Y[8];
    for (int p = 0; p < 4; ++p) {
        const V s0 = (x4[2 * p]     * (1 << 17)) - tie[2 * p];
        const V s1 = (x4[2 * p + 1] * (1 << 17)) - tie[2 * p + 1];
        Y[2 * p]     = s1 - s0;
        Y[2 * p + 1] = -(s0 + s1);
    }

    V q2[8];
    cvp_e8_scaled22(Y, q2);

    for (int p = 0; p < 4; ++p) {
        const V q0 = q2[2 * p];
        const V q1 = q2[2 * p + 1];
        u4[2 * p]     = static_cast<Out>(x4[2 * p]     + 8 * (q0 + q1));
        u4[2 * p + 1] = static_cast<Out>(x4[2 * p + 1] - 8 * (q0 - q1));
    }
}

// Exact algebraic decode for 24-bit codes. u4 is four times each E8 coordinate.
template <typename V, typename Out>
KIRI_E8_INLINE void decode_e8_k6_i8(const V& code, Out u4[8]) {
    const V d0 =  code        & 7;
    const V d1 = (code >>  3) & 7;
    const V d2 = (code >>  6) & 7;
    const V d3 = (code >>  9) & 7;
    const V d4 = (code >> 12) & 7;
    const V d5 = (code >> 15) & 7;
    const V d6 = (code >> 18) & 7;
    const V d7 = (code >> 21) & 7;

    const V t7 = (d7 << 1) + 1;
    V x4[8] = {
        (d0 << 3) - (d1 << 2) + t7,
        (d1 << 2) - (d2 << 2) + t7,
        (d2 << 2) - (d3 << 2) + t7,
        (d3 << 2) - (d4 << 2) + t7,
        (d4 << 2) - (d5 << 2) + t7,
        (d5 << 2) - (d6 << 2) + t7,
        (d6 << 2) + t7,
        t7,
    };

    // Exact tie-breaking offset multiplied by 2^19.
    constexpr int32_t tie[8] = {1, 3, 9, 27, 81, 243, 729, 2187};
    V Y[8];
    for (int p = 0; p < 4; ++p) {
        const V s0 = (x4[2 * p]     * (1 << 17)) - tie[2 * p];
        const V s1 = (x4[2 * p + 1] * (1 << 17)) - tie[2 * p + 1];
        Y[2 * p]     = s1;
        Y[2 * p + 1] = -s0;
    }

    V q2[8];
    cvp_e8_scaled22(Y, q2);

    for (int p = 0; p < 4; ++p) {
        u4[2 * p]     = static_cast<Out>(x4[2 * p]     + (q2[2 * p + 1] * 16));
        u4[2 * p + 1] = static_cast<Out>(x4[2 * p + 1] - (q2[2 * p]     * 16));
    }
}

} // namespace kiri::quant

#undef KIRI_E8_INLINE
#undef KIRI_E8_NEON
