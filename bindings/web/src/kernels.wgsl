// KIRI WebGPU Compute Shaders (100% Core WGSL, zero optional features)
// Compatible with Chrome, Safari, Firefox, Edge, and Deno WebGPU (features: []).
//
// Entry points (all @workgroup_size(64)):
//   1. w4_linear       - Symmetric & asymmetric packed INT4 GEMV/GEMM (BM=4 tiled)
//   2. w8_linear       - Symmetric & asymmetric INT8 GEMV/GEMM (BM=4 tiled)
//   3. e8_linear       - Zero-LUT exact Conway-Sloane E8 Voronoi ladder (k in {3,4,5,6}, BM=4 tiled)
//   4. fwht_block      - In-workgroup butterfly block-FWHT (16..1024, fwd/inv)
//   5. fwht_e8_linear  - Single-dispatch fused FWHT -> E8 linear (K <= 4096)
//   6. lrq_u_add       - In-place low-rank U(h) + optional bias epilogue (W4/W8/Linear)
//   7. e8_build_lut    - Procedural GPU E8 LUT builder (k in {3,4}, 2 u32 / code)
//   8. e8_linear_lut   - Exact LUT-backed E8 linear (k in {3,4}, BM=4 tiled)
//
// Dtype constants (matching kiri_common.hpp):
//   KIRI_DT_F32  = 0
//   KIRI_DT_F16  = 1
//   KIRI_DT_BF16 = 2
//   KIRI_DT_I8   = 3
//
// LRQ U mode constants (matching kiri_common.hpp):
//   KIRI_U_MODE_W4     = 0
//   KIRI_U_MODE_W8     = 1
//   KIRI_U_MODE_LINEAR = 2

struct Params {
    m: u32,
    n: u32,
    k: u32,
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> buf_a: array<u32>;          // x / h
@group(0) @binding(2) var<storage, read> buf_b: array<u32>;          // qw / codes / signs / u_weight
@group(0) @binding(3) var<storage, read> buf_c: array<u32>;          // scales / codes(fused) / u_scales
@group(0) @binding(4) var<storage, read> buf_d: array<u32>;          // zeros / scales(fused) / u_zeros
@group(0) @binding(5) var<storage, read> buf_e: array<u32>;          // bias
@group(0) @binding(6) var<storage, read_write> buf_out: array<f32>;  // out / y
@group(0) @binding(7) var<storage, read_write> buf_lut_out: array<u32>; // procedural E8 LUT output (2 u32/code)

// Per-entry-point workgroup scratch arrays (each <= 16384B WebGPU minimum limit).
// Keeping wg_sum4 tiny (1024B) preserves full GPU occupancy for w4/w8/e8 kernels!
var<workgroup> wg_sum4: array<f32, 256>;
var<workgroup> wg_fwht: array<f32, 1024>;
var<workgroup> wg_sx: array<f32, 4096>;
var<workgroup> wg_tA: array<vec4<f32>, 256>;
var<workgroup> wg_tB: array<vec4<f32>, 256>;

const KIRI_DT_F32: u32 = 0u;
const KIRI_DT_F16: u32 = 1u;
const KIRI_DT_BF16: u32 = 2u;
const KIRI_DT_I8: u32 = 3u;

const KIRI_U_MODE_W4: u32 = 0u;
const KIRI_U_MODE_W8: u32 = 1u;
const KIRI_U_MODE_LINEAR: u32 = 2u;

const KIRI_MIN_SCALE_F16: f32 = 5.960464477539063e-8;
const KIRI_MIN_SCALE_F32: f32 = 1.0e-12;

// ---------------------------------------------------------------------------
// Core WGSL sub-word decoding helpers (no pointer params for max portability)
// ---------------------------------------------------------------------------

fn u8_from_word(word: u32, byte_idx: u32) -> u32 {
    return (word >> ((byte_idx & 3u) * 8u)) & 0xFFu;
}

fn i8_from_word(word: u32, byte_idx: u32) -> i32 {
    return extractBits(bitcast<i32>(word), (byte_idx & 3u) * 8u, 8u);
}

fn f16_from_word(word: u32, idx: u32) -> f32 {
    let p = unpack2x16float(word);
    return select(p.x, p.y, (idx & 1u) != 0u);
}

fn bf16_from_word(word: u32, idx: u32) -> f32 {
    let half_bits = (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
    return bitcast<f32>(half_bits << 16u);
}

fn scalar_from_word(word: u32, idx: u32, dt: u32) -> f32 {
    if (dt == KIRI_DT_F32) {
        return bitcast<f32>(word);
    }
    if (dt == KIRI_DT_F16) {
        return f16_from_word(word, idx);
    }
    if (dt == KIRI_DT_BF16) {
        return bf16_from_word(word, idx);
    }
    return f32(i8_from_word(word, idx));
}

fn word_idx(elem_idx: u32, dt: u32) -> u32 {
    if (dt == KIRI_DT_F32) {
        return elem_idx;
    }
    if (dt == KIRI_DT_I8) {
        return elem_idx >> 2u;
    }
    return elem_idx >> 1u;
}

fn ld_a_scalar(idx: u32, dt: u32) -> f32 {
    return scalar_from_word(buf_a[word_idx(idx, dt)], idx, dt);
}

fn ld_b_scalar(idx: u32, dt: u32) -> f32 {
    return scalar_from_word(buf_b[word_idx(idx, dt)], idx, dt);
}

fn ld_c_scalar(idx: u32, dt: u32) -> f32 {
    return scalar_from_word(buf_c[word_idx(idx, dt)], idx, dt);
}

fn ld_d_scalar(idx: u32, dt: u32) -> f32 {
    return scalar_from_word(buf_d[word_idx(idx, dt)], idx, dt);
}

fn ld_e_scalar(idx: u32, dt: u32) -> f32 {
    return scalar_from_word(buf_e[word_idx(idx, dt)], idx, dt);
}

fn ld_b_u8(byte_idx: u32) -> u32 {
    return u8_from_word(buf_b[byte_idx >> 2u], byte_idx);
}

fn ld_b_i8(byte_idx: u32) -> i32 {
    return i8_from_word(buf_b[byte_idx >> 2u], byte_idx);
}

fn ld_c_u8(byte_idx: u32) -> u32 {
    return u8_from_word(buf_c[byte_idx >> 2u], byte_idx);
}

fn clamp_scale(s: f32, s_dt: u32) -> f32 {
    let min_s = select(KIRI_MIN_SCALE_F32, KIRI_MIN_SCALE_F16, s_dt == KIRI_DT_F16);
    return max(s, min_s);
}

// ---------------------------------------------------------------------------
// Exact Zero-LUT Conway-Sloane E8 Voronoi Ladder Decode (k in {3, 4, 5, 6})
// Uses exact i32 coordinates + exact u32x2 (64-bit) squared-norm comparison
// to match kiri_cpu_kernels.cpp and PyTorch decode_e8_codes bit-for-bit.
// ---------------------------------------------------------------------------

// Exact 64-bit unsigned squared value of |df| <= 2^21 -> vec2<u32>(lo, hi)
fn sq_u22_to_u64(df: i32) -> vec2<u32> {
    let u = u32(select(-df, df, df >= 0));
    let a = u & 0xFFFFu;
    let b = u >> 16u;
    let t0 = a * a;
    let t1 = a * b;
    let add_lo = t1 << 17u;
    let lo = t0 + add_lo;
    let carry = u32(lo < t0);
    let hi = b * b + (t1 >> 15u) + carry;
    return vec2<u32>(lo, hi);
}

fn add_u64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = u32(lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn le_u64(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (a.y < b.y) || (a.y == b.y && a.x <= b.x);
}

// Exact integer Conway-Sloane CVP for E8 with input Y = round(y * 2^22).
// Returns q2 = 2 * q (all even for D8, all odd for D8 + 0.5).
fn cvp_e8_scaled22(Y: array<i32, 8>) -> array<i32, 8> {
    let HALF: i32 = 1 << 21; // 2097152
    let ONE_U: u32 = 1u << 22u;

    // Candidate 0: D8
    var r0: array<i32, 8>;
    var df0: array<i32, 8>;
    var par0: i32 = 0;
    var idx0: u32 = 0u;
    var max_a0: i32 = -1;
    var d0 = vec2<u32>(0u, 0u);
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let yi = Y[i];
        let r = (yi + HALF) >> 22u;
        let df = yi - (r << 22u);
        r0[i] = r;
        df0[i] = df;
        par0 = par0 + r;
        let ad = select(-df, df, df >= 0);
        if (ad > max_a0) {
            max_a0 = ad;
            idx0 = i;
        }
        d0 = add_u64(d0, sq_u22_to_u64(df));
    }
    if ((par0 & 1) != 0) {
        let df_i = df0[idx0];
        let step = select(-1, 1, df_i >= 0);
        let old_ad = u32(select(-df_i, df_i, df_i >= 0));
        // (ONE - old_ad)^2 - old_ad^2 = ONE * (ONE - 2 * old_ad) >= 0
        let diff_u = ONE_U - (old_ad << 1u);
        let delta = vec2<u32>(diff_u << 22u, diff_u >> 10u);
        d0 = add_u64(d0, delta);
        r0[idx0] = r0[idx0] + step;
    }

    // Candidate 1: D8 + 0.5
    var r1: array<i32, 8>;
    var df1: array<i32, 8>;
    var par1: i32 = 0;
    var idx1: u32 = 0u;
    var max_a1: i32 = -1;
    var d1 = vec2<u32>(0u, 0u);
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let y1 = Y[i] - HALF;
        let r = Y[i] >> 22u; // == (y1 + HALF) >> 22
        let df = y1 - (r << 22u);
        r1[i] = r;
        df1[i] = df;
        par1 = par1 + r;
        let ad = select(-df, df, df >= 0);
        if (ad > max_a1) {
            max_a1 = ad;
            idx1 = i;
        }
        d1 = add_u64(d1, sq_u22_to_u64(df));
    }
    if ((par1 & 1) != 0) {
        let df_i = df1[idx1];
        let step = select(-1, 1, df_i >= 0);
        let old_ad = u32(select(-df_i, df_i, df_i >= 0));
        let diff_u = ONE_U - (old_ad << 1u);
        let delta = vec2<u32>(diff_u << 22u, diff_u >> 10u);
        d1 = add_u64(d1, delta);
        r1[idx1] = r1[idx1] + step;
    }

    var q2: array<i32, 8>;
    if (le_u64(d0, d1)) {
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            q2[i] = r0[i] << 1u;
        }
    } else {
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            q2[i] = (r1[i] << 1u) + 1;
        }
    }
    return q2;
}

// Exact k=2 (e8_1p0: 240 E8 minimal roots + 16 inner-shell axes) integer 10 * raw_i decode.
// Every coordinate in {-1, -0.8, -0.5, 0, +0.5, +0.8, +1} becomes an exact int8 in [-10, +10].
// Multiply by E8_K2_I10_SCALE = 0.1 / sqrt(490.24 / 2048.0) = 0.20439045214515642f for exact values.
const E8_K2_I10_SCALE: f32 = 0.20439045214515642;

fn e8_decode_k2_i10(code_in: u32) -> array<i32, 8> {
    let code = code_in & 0xFFu;
    var v = array<i32, 8>(0, 0, 0, 0, 0, 0, 0, 0);
    if (code < 112u) {
        // 112 integer minimal roots: 28 pairs (i < j) x 4 sign combinations (-1,+1)
        let pair = code >> 2u;
        let sbits = code & 3u;
        let si = select(10, -10, (sbits & 2u) == 0u);
        let sj = select(10, -10, (sbits & 1u) == 0u);
        var idx: u32 = 0u;
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            for (var j: u32 = i + 1u; j < 8u; j = j + 1u) {
                if (idx == pair) {
                    v[i] = si;
                    v[j] = sj;
                    return v;
                }
                idx = idx + 1u;
            }
        }
        return v;
    }
    if (code < 240u) {
        // 128 half-integer minimal roots: closed-form bijection with sorted even-popcount masks in 0..255
        let h = code - 112u;
        let mask = (h << 1u) | (countOneBits(h) & 1u);
        for (var d: u32 = 0u; d < 8u; d = d + 1u) {
            v[d] = select(5, -5, ((mask >> d) & 1u) != 0u);
        }
        return v;
    }
    // 16 inner-shell axes: single non-zero +-0.8 -> +-8
    let rem = code - 240u;
    let axis = rem >> 1u;
    v[axis] = select(8, -8, (rem & 1u) != 0u);
    return v;
}

// Exact zero-LUT decode: integer 10*raw_i for k=2 (e8_1p0), integer 4*u_i for k in {3, 4, 5, 6}.
fn e8_decode_u4(code: u32, k_level: u32) -> array<i32, 8> {
    if (k_level == 2u) {
        return e8_decode_k2_i10(code);
    }
    var x4: array<i32, 8>;
    var Y: array<i32, 8>;
    var u4: array<i32, 8>;
    var a_tie = array<i32, 8>(1, 3, 9, 27, 81, 243, 729, 2187);

    if (k_level == 3u) {
        let d0 = i32(code & 1u);
        let d1 = i32((code >> 1u) & 1u);
        let d2 = i32((code >> 2u) & 1u);
        let d3 = i32((code >> 3u) & 1u);
        let d4 = i32((code >> 4u) & 3u);
        let d5 = i32((code >> 6u) & 3u);
        let d6 = i32((code >> 8u) & 3u);
        let d7 = i32((code >> 10u) & 3u);
        let b7 = 1 + 2 * d7;
        // 4 * (digits @ b_tilde_k3 + 0.25)
        x4[0] = b7 + 8 * d0 - 4 * d1 + 4 * d3 + 4 * d5 - 4 * d6;
        x4[1] = b7 - 4 * d1 - 8 * d2 + 4 * d5 - 4 * d6;
        x4[2] = b7 + 4 * d1 + 4 * d2 + 8 * d3 + 4 * d5 - 4 * d6;
        x4[3] = b7 + 4 * d1 + 12 * d2 + 4 * d3 - 8 * d4 - 4 * d6;
        x4[4] = b7 - 4 * d2 + 4 * d3 + 4 * d4 + 8 * d5 - 4 * d6;
        x4[5] = b7 - 4 * d2 + 8 * d3 + 4 * d4 + 8 * d5 - 8 * d6;
        x4[6] = b7;
        x4[7] = b7 + 4 * d3 + 4 * d5 - 4 * d6;
        for (var p: u32 = 0u; p < 4u; p = p + 1u) {
            let s0 = (x4[2u * p] << 17u) - a_tie[2u * p];
            let s1 = (x4[2u * p + 1u] << 17u) - a_tie[2u * p + 1u];
            Y[2u * p] = -2 * (s0 + s1);
            Y[2u * p + 1u] = 2 * (s0 - s1);
        }
        let q2 = cvp_e8_scaled22(Y);
        for (var p: u32 = 0u; p < 4u; p = p + 1u) {
            let q0 = q2[2u * p];
            let q1 = q2[2u * p + 1u];
            u4[2u * p] = x4[2u * p] + 4 * (q0 - q1);
            u4[2u * p + 1u] = x4[2u * p + 1u] + 4 * (q0 + q1);
        }
    } else if (k_level == 4u) {
        let d0 = i32(code & 3u);
        let d1 = i32((code >> 2u) & 3u);
        let d2 = i32((code >> 4u) & 3u);
        let d3 = i32((code >> 6u) & 3u);
        let d4 = i32((code >> 8u) & 3u);
        let d5 = i32((code >> 10u) & 3u);
        let d6 = i32((code >> 12u) & 3u);
        let d7 = i32((code >> 14u) & 3u);
        let b7 = 1 + 2 * d7;
        x4[0] = (d0 << 3u) - (d1 << 2u) + b7;
        x4[1] = (d1 << 2u) - (d2 << 2u) + b7;
        x4[2] = (d2 << 2u) - (d3 << 2u) + b7;
        x4[3] = (d3 << 2u) - (d4 << 2u) + b7;
        x4[4] = (d4 << 2u) - (d5 << 2u) + b7;
        x4[5] = (d5 << 2u) - (d6 << 2u) + b7;
        x4[6] = (d6 << 2u) + b7;
        x4[7] = b7;
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let s = (x4[i] << 17u) - a_tie[i];
            Y[i] = -2 * s;
        }
        let q2 = cvp_e8_scaled22(Y);
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            u4[i] = x4[i] + (q2[i] << 3u);
        }
    } else if (k_level == 5u) {
        let d0 = i32(code & 3u);
        let d1 = i32((code >> 2u) & 3u);
        let d2 = i32((code >> 4u) & 3u);
        let d3 = i32((code >> 6u) & 3u);
        let d4 = i32((code >> 8u) & 7u);
        let d5 = i32((code >> 11u) & 7u);
        let d6 = i32((code >> 14u) & 7u);
        let d7 = i32((code >> 17u) & 7u);
        x4[0] = 1 + 2 * (-2 * d1 + d6);
        x4[1] = 1 + 2 * (4 * d0 + 2 * d1 - 4 * d2 - 2 * d3 + d6);
        x4[2] = 1 + 2 * (2 * d1 + 2 * d2 + 2 * d3 + d6);
        x4[3] = 1 + 2 * (-2 * d1 + 2 * d2 - 4 * d3 + 8 * d4 - 6 * d5 - 3 * d6 - 2 * d7);
        x4[4] = 1 + 2 * (-2 * d2 + 4 * d3 - 10 * d4 + 6 * d5 + 5 * d6 + 2 * d7);
        x4[5] = 1 + 2 * (2 * d2 - 2 * d3 + 6 * d4 - 2 * d5 + d6);
        x4[6] = 1 + 2 * (2 * d3 - 4 * d4 + 2 * d5 + d6);
        x4[7] = 1 + 2 * d6;
        for (var p: u32 = 0u; p < 4u; p = p + 1u) {
            let s0 = (x4[2u * p] << 17u) - a_tie[2u * p];
            let s1 = (x4[2u * p + 1u] << 17u) - a_tie[2u * p + 1u];
            Y[2u * p] = s1 - s0;
            Y[2u * p + 1u] = -(s0 + s1);
        }
        let q2 = cvp_e8_scaled22(Y);
        for (var p: u32 = 0u; p < 4u; p = p + 1u) {
            let q0 = q2[2u * p];
            let q1 = q2[2u * p + 1u];
            u4[2u * p] = x4[2u * p] + 8 * (q0 + q1);
            u4[2u * p + 1u] = x4[2u * p + 1u] - 8 * (q0 - q1);
        }
    } else {
        // k_level == 6
        let d0 = i32(code & 7u);
        let d1 = i32((code >> 3u) & 7u);
        let d2 = i32((code >> 6u) & 7u);
        let d3 = i32((code >> 9u) & 7u);
        let d4 = i32((code >> 12u) & 7u);
        let d5 = i32((code >> 15u) & 7u);
        let d6 = i32((code >> 18u) & 7u);
        let d7 = i32((code >> 21u) & 7u);
        let t7 = (d7 << 1u) + 1;
        x4[0] = (d0 << 3u) - (d1 << 2u) + t7;
        x4[1] = (d1 << 2u) - (d2 << 2u) + t7;
        x4[2] = (d2 << 2u) - (d3 << 2u) + t7;
        x4[3] = (d3 << 2u) - (d4 << 2u) + t7;
        x4[4] = (d4 << 2u) - (d5 << 2u) + t7;
        x4[5] = (d5 << 2u) - (d6 << 2u) + t7;
        x4[6] = (d6 << 2u) + t7;
        x4[7] = t7;
        for (var p: u32 = 0u; p < 4u; p = p + 1u) {
            let s0 = (x4[2u * p] << 17u) - a_tie[2u * p];
            let s1 = (x4[2u * p + 1u] << 17u) - a_tie[2u * p + 1u];
            Y[2u * p] = s1;
            Y[2u * p + 1u] = -s0;
        }
        let q2 = cvp_e8_scaled22(Y);
        for (var p: u32 = 0u; p < 4u; p = p + 1u) {
            u4[2u * p] = x4[2u * p] + (q2[2u * p + 1u] << 4u);
            u4[2u * p + 1u] = x4[2u * p + 1u] - (q2[2u * p] << 4u);
        }
    }

    return u4;
}

fn e8_decode(code: u32, k_level: u32) -> array<f32, 8> {
    let u4 = e8_decode_u4(code, k_level);
    let sc = select(0.25, E8_K2_I10_SCALE, k_level == 2u);
    var out: array<f32, 8>;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        out[i] = f32(u4[i]) * sc;
    }
    return out;
}

fn unpack_e8_code_b(row_base: u32, b: u32, k_level: u32) -> u32 {
    if (k_level == 2u) {
        return ld_b_u8(row_base + b);
    }
    if (k_level == 4u) {
        let off = row_base + (b << 1u);
        return ld_b_u8(off) | (ld_b_u8(off + 1u) << 8u);
    }
    if (k_level == 3u) {
        let off = row_base + (b >> 1u) * 3u;
        if ((b & 1u) == 0u) {
            return ld_b_u8(off) | ((ld_b_u8(off + 1u) & 0x0Fu) << 8u);
        }
        return (ld_b_u8(off + 1u) >> 4u) | (ld_b_u8(off + 2u) << 4u);
    }
    if (k_level == 5u) {
        let off = row_base + (b >> 1u) * 5u;
        if ((b & 1u) == 0u) {
            return ld_b_u8(off) | (ld_b_u8(off + 1u) << 8u) | ((ld_b_u8(off + 2u) & 0x0Fu) << 16u);
        }
        return (ld_b_u8(off + 2u) >> 4u) | (ld_b_u8(off + 3u) << 4u) | (ld_b_u8(off + 4u) << 12u);
    }
    // k_level == 6
    let off = row_base + b * 3u;
    return ld_b_u8(off) | (ld_b_u8(off + 1u) << 8u) | (ld_b_u8(off + 2u) << 16u);
}

fn unpack_e8_code_c(row_base: u32, b: u32, k_level: u32) -> u32 {
    if (k_level == 2u) {
        return ld_c_u8(row_base + b);
    }
    if (k_level == 4u) {
        let off = row_base + (b << 1u);
        return ld_c_u8(off) | (ld_c_u8(off + 1u) << 8u);
    }
    if (k_level == 3u) {
        let off = row_base + (b >> 1u) * 3u;
        if ((b & 1u) == 0u) {
            return ld_c_u8(off) | ((ld_c_u8(off + 1u) & 0x0Fu) << 8u);
        }
        return (ld_c_u8(off + 1u) >> 4u) | (ld_c_u8(off + 2u) << 4u);
    }
    if (k_level == 5u) {
        let off = row_base + (b >> 1u) * 5u;
        if ((b & 1u) == 0u) {
            return ld_c_u8(off) | (ld_c_u8(off + 1u) << 8u) | ((ld_c_u8(off + 2u) & 0x0Fu) << 16u);
        }
        return (ld_c_u8(off + 2u) >> 4u) | (ld_c_u8(off + 3u) << 4u) | (ld_c_u8(off + 4u) << 12u);
    }
    let off = row_base + b * 3u;
    return ld_c_u8(off) | (ld_c_u8(off + 1u) << 8u) | (ld_c_u8(off + 2u) << 16u);
}

// ---------------------------------------------------------------------------
// 1. w4_linear: Packed INT4 (sym & asym), BM=4 batched weight-reuse, dispatch (N, ceil(M/4), 1)
//    Params: m=M, n=N, k=K, p0=group_size, p1=symmetric,
//            p2=x_dt | (s_dt<<4) | (z_dt<<8) | (b_dt<<12) | (has_bias<<16) | (has_zeros<<17)
//            p3=k_packed
//    Bindings: 0=P, 1=x, 2=qw, 3=scales, 4=zeros, 5=bias, 6=out
// ---------------------------------------------------------------------------
// Fold excess X and Y workgroups into Z. Reconstruct the logical tile
// before indexing, including partial tiles at the end of a row.
fn logical_tile(id: vec3<u32>, grid: vec3<u32>, width: u32) -> vec2<u32> {
    let tiles = (width + grid.x - 1u) / grid.x;
    return id.xy + vec2<u32>(id.z % tiles, id.z / tiles) * grid.xy;
}

@compute @workgroup_size(64)
fn w4_linear(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tile = logical_tile(wg_id, grid, P.n);
    let n = tile.x;
    let m0 = tile.y * 4u;
    if (n >= P.n || m0 >= P.m) {
        return;
    }
    let m_cnt = min(4u, P.m - m0);
    let K = P.k;
    let tid = lid.x;
    let g = select(min(K, P.p0), K, P.p0 == 0u);
    let n_g = (K + g - 1u) / g;
    let k_packed = P.p3;
    let flags = P.p2;
    let x_dt = flags & 0xFu;
    let s_dt = (flags >> 4u) & 0xFu;
    let z_dt = (flags >> 8u) & 0xFu;
    let b_dt = (flags >> 12u) & 0xFu;
    let has_bias = ((flags >> 16u) & 1u) != 0u;
    let has_zeros = ((flags >> 17u) & 1u) != 0u;
    let sym = (P.p1 != 0u) || !has_zeros;

    let qw_row = n * k_packed;
    let sc_row = n * n_g;

    if (m_cnt == 1u) {
        let x_row = m0 * K;
        var acc: f32 = 0.0;
        for (var gi: u32 = 0u; gi < n_g; gi = gi + 1u) {
            let sg_idx = sc_row + gi;
            let s = clamp_scale(ld_c_scalar(sg_idx, s_dt), s_dt);
            let z = select(ld_d_scalar(sg_idx, z_dt), 8.0, sym);
            let c0 = gi * g;
            let c1 = min(K, c0 + g);
            var g_acc: f32 = 0.0;
            for (var j: u32 = c0 + tid; j < c1; j = j + 64u) {
                let byte_val = ld_b_u8(qw_row + (j >> 1u));
                let nib = select(byte_val & 0x0Fu, byte_val >> 4u, (j & 1u) != 0u);
                g_acc = fma(ld_a_scalar(x_row + j, x_dt), f32(nib) - z, g_acc);
            }
            acc = fma(g_acc, s, acc);
        }

        wg_sum4[tid] = acc;
        workgroupBarrier();
        for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                wg_sum4[tid] = wg_sum4[tid] + wg_sum4[tid + stride];
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            var total = wg_sum4[0];
            if (has_bias) {
                total = total + ld_e_scalar(n, b_dt);
            }
            buf_out[m0 * P.n + n] = total;
        }
    } else {
        let xr0 = m0 * K;
        let xr1 = select(xr0, (m0 + 1u) * K, m_cnt > 1u);
        let xr2 = select(xr0, (m0 + 2u) * K, m_cnt > 2u);
        let xr3 = select(xr0, (m0 + 3u) * K, m_cnt > 3u);

        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;
        var acc2: f32 = 0.0;
        var acc3: f32 = 0.0;
        for (var gi: u32 = 0u; gi < n_g; gi = gi + 1u) {
            let sg_idx = sc_row + gi;
            let s = clamp_scale(ld_c_scalar(sg_idx, s_dt), s_dt);
            let z = select(ld_d_scalar(sg_idx, z_dt), 8.0, sym);
            let c0 = gi * g;
            let c1 = min(K, c0 + g);
            var ga0: f32 = 0.0;
            var ga1: f32 = 0.0;
            var ga2: f32 = 0.0;
            var ga3: f32 = 0.0;
            for (var j: u32 = c0 + tid; j < c1; j = j + 64u) {
                let byte_val = ld_b_u8(qw_row + (j >> 1u));
                let nib = select(byte_val & 0x0Fu, byte_val >> 4u, (j & 1u) != 0u);
                let w = f32(nib) - z;
                ga0 = fma(ld_a_scalar(xr0 + j, x_dt), w, ga0);
                ga1 = fma(ld_a_scalar(xr1 + j, x_dt), w, ga1);
                if (m_cnt > 2u) { ga2 = fma(ld_a_scalar(xr2 + j, x_dt), w, ga2); }
                if (m_cnt > 3u) { ga3 = fma(ld_a_scalar(xr3 + j, x_dt), w, ga3); }
            }
            acc0 = fma(ga0, s, acc0);
            acc1 = fma(ga1, s, acc1);
            if (m_cnt > 2u) { acc2 = fma(ga2, s, acc2); }
            if (m_cnt > 3u) { acc3 = fma(ga3, s, acc3); }
        }

        wg_sum4[tid] = acc0;
        wg_sum4[64u + tid] = acc1;
        wg_sum4[128u + tid] = acc2;
        wg_sum4[192u + tid] = acc3;
        workgroupBarrier();
        for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                wg_sum4[tid] = wg_sum4[tid] + wg_sum4[tid + stride];
                wg_sum4[64u + tid] = wg_sum4[64u + tid] + wg_sum4[64u + tid + stride];
                if (m_cnt > 2u) { wg_sum4[128u + tid] = wg_sum4[128u + tid] + wg_sum4[128u + tid + stride]; }
                if (m_cnt > 3u) { wg_sum4[192u + tid] = wg_sum4[192u + tid] + wg_sum4[192u + tid + stride]; }
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            let b_val = select(0.0, ld_e_scalar(n, b_dt), has_bias);
            buf_out[m0 * P.n + n] = wg_sum4[0] + b_val;
            buf_out[(m0 + 1u) * P.n + n] = wg_sum4[64] + b_val;
            if (m_cnt > 2u) { buf_out[(m0 + 2u) * P.n + n] = wg_sum4[128] + b_val; }
            if (m_cnt > 3u) { buf_out[(m0 + 3u) * P.n + n] = wg_sum4[192] + b_val; }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. w8_linear: INT8 (sym & asym), BM=4 batched weight-reuse, dispatch (N, ceil(M/4), 1)
//    Params: m=M, n=N, k=K, p0=group_size, p1=symmetric,
//            p2=x_dt | (s_dt<<4) | (z_dt<<8) | (b_dt<<12) | (has_bias<<16) | (has_zeros<<17)
//    Bindings: 0=P, 1=x, 2=qw, 3=scales, 4=zeros, 5=bias, 6=out
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn w8_linear(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tile = logical_tile(wg_id, grid, P.n);
    let n = tile.x;
    let m0 = tile.y * 4u;
    if (n >= P.n || m0 >= P.m) {
        return;
    }
    let m_cnt = min(4u, P.m - m0);
    let K = P.k;
    let tid = lid.x;
    let g = select(min(K, P.p0), K, P.p0 == 0u);
    let n_g = (K + g - 1u) / g;
    let flags = P.p2;
    let x_dt = flags & 0xFu;
    let s_dt = (flags >> 4u) & 0xFu;
    let z_dt = (flags >> 8u) & 0xFu;
    let b_dt = (flags >> 12u) & 0xFu;
    let has_bias = ((flags >> 16u) & 1u) != 0u;
    let has_zeros = ((flags >> 17u) & 1u) != 0u;
    let sym = (P.p1 != 0u) || !has_zeros;

    let qw_row = n * K;
    let sc_row = n * n_g;

    if (m_cnt == 1u) {
        let x_row = m0 * K;
        var acc: f32 = 0.0;
        for (var gi: u32 = 0u; gi < n_g; gi = gi + 1u) {
            let sg_idx = sc_row + gi;
            let s = clamp_scale(ld_c_scalar(sg_idx, s_dt), s_dt);
            let z = select(ld_d_scalar(sg_idx, z_dt), 0.0, sym);
            let c0 = gi * g;
            let c1 = min(K, c0 + g);
            var g_acc: f32 = 0.0;
            for (var j: u32 = c0 + tid; j < c1; j = j + 64u) {
                let q = f32(ld_b_i8(qw_row + j));
                g_acc = fma(ld_a_scalar(x_row + j, x_dt), q - z, g_acc);
            }
            acc = fma(g_acc, s, acc);
        }

        wg_sum4[tid] = acc;
        workgroupBarrier();
        for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                wg_sum4[tid] = wg_sum4[tid] + wg_sum4[tid + stride];
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            var total = wg_sum4[0];
            if (has_bias) {
                total = total + ld_e_scalar(n, b_dt);
            }
            buf_out[m0 * P.n + n] = total;
        }
    } else {
        let xr0 = m0 * K;
        let xr1 = select(xr0, (m0 + 1u) * K, m_cnt > 1u);
        let xr2 = select(xr0, (m0 + 2u) * K, m_cnt > 2u);
        let xr3 = select(xr0, (m0 + 3u) * K, m_cnt > 3u);

        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;
        var acc2: f32 = 0.0;
        var acc3: f32 = 0.0;
        for (var gi: u32 = 0u; gi < n_g; gi = gi + 1u) {
            let sg_idx = sc_row + gi;
            let s = clamp_scale(ld_c_scalar(sg_idx, s_dt), s_dt);
            let z = select(ld_d_scalar(sg_idx, z_dt), 0.0, sym);
            let c0 = gi * g;
            let c1 = min(K, c0 + g);
            var ga0: f32 = 0.0;
            var ga1: f32 = 0.0;
            var ga2: f32 = 0.0;
            var ga3: f32 = 0.0;
            for (var j: u32 = c0 + tid; j < c1; j = j + 64u) {
                let w = f32(ld_b_i8(qw_row + j)) - z;
                ga0 = fma(ld_a_scalar(xr0 + j, x_dt), w, ga0);
                ga1 = fma(ld_a_scalar(xr1 + j, x_dt), w, ga1);
                if (m_cnt > 2u) { ga2 = fma(ld_a_scalar(xr2 + j, x_dt), w, ga2); }
                if (m_cnt > 3u) { ga3 = fma(ld_a_scalar(xr3 + j, x_dt), w, ga3); }
            }
            acc0 = fma(ga0, s, acc0);
            acc1 = fma(ga1, s, acc1);
            if (m_cnt > 2u) { acc2 = fma(ga2, s, acc2); }
            if (m_cnt > 3u) { acc3 = fma(ga3, s, acc3); }
        }

        wg_sum4[tid] = acc0;
        wg_sum4[64u + tid] = acc1;
        wg_sum4[128u + tid] = acc2;
        wg_sum4[192u + tid] = acc3;
        workgroupBarrier();
        for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                wg_sum4[tid] = wg_sum4[tid] + wg_sum4[tid + stride];
                wg_sum4[64u + tid] = wg_sum4[64u + tid] + wg_sum4[64u + tid + stride];
                if (m_cnt > 2u) { wg_sum4[128u + tid] = wg_sum4[128u + tid] + wg_sum4[128u + tid + stride]; }
                if (m_cnt > 3u) { wg_sum4[192u + tid] = wg_sum4[192u + tid] + wg_sum4[192u + tid + stride]; }
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            let b_val = select(0.0, ld_e_scalar(n, b_dt), has_bias);
            buf_out[m0 * P.n + n] = wg_sum4[0] + b_val;
            buf_out[(m0 + 1u) * P.n + n] = wg_sum4[64] + b_val;
            if (m_cnt > 2u) { buf_out[(m0 + 2u) * P.n + n] = wg_sum4[128] + b_val; }
            if (m_cnt > 3u) { buf_out[(m0 + 3u) * P.n + n] = wg_sum4[192] + b_val; }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. e8_linear: Zero-LUT E8 Voronoi ladder (k in {3, 4, 5, 6}), BM=4 batched, dispatch (N, ceil(M/4), 1)
//    Params: m=M, n=N, k=K, p0=k_level, p1=group_blocks,
//            p2=x_dt | (s_dt<<4) | (b_dt<<12) | (has_bias<<16),
//            p3=row_bytes
//    Bindings: 0=P, 1=x, 2=codes, 3=scales, 5=bias, 6=out
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn e8_linear(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tile = logical_tile(wg_id, grid, P.n);
    let n = tile.x;
    let m0 = tile.y * 4u;
    if (n >= P.n || m0 >= P.m) {
        return;
    }
    let m_cnt = min(4u, P.m - m0);
    let K = P.k;
    let tid = lid.x;
    let k_level = P.p0;
    let B = (K + 7u) >> 3u;
    let g_blk = select(min(B, P.p1), B, P.p1 == 0u);
    let n_g = (B + g_blk - 1u) / g_blk;
    let flags = P.p2;
    let x_dt = flags & 0xFu;
    let s_dt = (flags >> 4u) & 0xFu;
    let b_dt = (flags >> 12u) & 0xFu;
    let has_bias = ((flags >> 16u) & 1u) != 0u;
    let row_bytes = P.p3;

    let code_row = n * row_bytes;
    let sc_row = n * n_g;

    if (m_cnt == 1u) {
        let x_row = m0 * K;
        var acc: f32 = 0.0;
        for (var gi: u32 = 0u; gi < n_g; gi = gi + 1u) {
            let s = ld_c_scalar(sc_row + gi, s_dt);
            let b0 = gi * g_blk;
            let b1 = min(B, b0 + g_blk);
            var g_acc: f32 = 0.0;
            for (var b: u32 = b0 + tid; b < b1; b = b + 64u) {
                let code = unpack_e8_code_b(code_row, b, k_level);
                var u = e8_decode(code, k_level);
                let c_base = b << 3u;
                let lim = min(8u, K - c_base);
                var blk_dot: f32 = 0.0;
                for (var j: u32 = 0u; j < lim; j = j + 1u) {
                    blk_dot = fma(u[j], ld_a_scalar(x_row + c_base + j, x_dt), blk_dot);
                }
                g_acc = g_acc + blk_dot;
            }
            acc = fma(s, g_acc, acc);
        }

        wg_sum4[tid] = acc;
        workgroupBarrier();
        for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                wg_sum4[tid] = wg_sum4[tid] + wg_sum4[tid + stride];
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            var total = wg_sum4[0];
            if (has_bias) {
                total = total + ld_e_scalar(n, b_dt);
            }
            buf_out[m0 * P.n + n] = total;
        }
    } else {
        let xr0 = m0 * K;
        let xr1 = select(xr0, (m0 + 1u) * K, m_cnt > 1u);
        let xr2 = select(xr0, (m0 + 2u) * K, m_cnt > 2u);
        let xr3 = select(xr0, (m0 + 3u) * K, m_cnt > 3u);

        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;
        var acc2: f32 = 0.0;
        var acc3: f32 = 0.0;
        for (var gi: u32 = 0u; gi < n_g; gi = gi + 1u) {
            let s = ld_c_scalar(sc_row + gi, s_dt);
            let b0 = gi * g_blk;
            let b1 = min(B, b0 + g_blk);
            var ga0: f32 = 0.0;
            var ga1: f32 = 0.0;
            var ga2: f32 = 0.0;
            var ga3: f32 = 0.0;
            for (var b: u32 = b0 + tid; b < b1; b = b + 64u) {
                let code = unpack_e8_code_b(code_row, b, k_level);
                var u = e8_decode(code, k_level);
                let c_base = b << 3u;
                let lim = min(8u, K - c_base);
                var d0: f32 = 0.0;
                var d1: f32 = 0.0;
                var d2: f32 = 0.0;
                var d3: f32 = 0.0;
                for (var j: u32 = 0u; j < lim; j = j + 1u) {
                    let uj = u[j];
                    let cj = c_base + j;
                    d0 = fma(uj, ld_a_scalar(xr0 + cj, x_dt), d0);
                    d1 = fma(uj, ld_a_scalar(xr1 + cj, x_dt), d1);
                    if (m_cnt > 2u) { d2 = fma(uj, ld_a_scalar(xr2 + cj, x_dt), d2); }
                    if (m_cnt > 3u) { d3 = fma(uj, ld_a_scalar(xr3 + cj, x_dt), d3); }
                }
                ga0 = ga0 + d0;
                ga1 = ga1 + d1;
                if (m_cnt > 2u) { ga2 = ga2 + d2; }
                if (m_cnt > 3u) { ga3 = ga3 + d3; }
            }
            acc0 = fma(s, ga0, acc0);
            acc1 = fma(s, ga1, acc1);
            if (m_cnt > 2u) { acc2 = fma(s, ga2, acc2); }
            if (m_cnt > 3u) { acc3 = fma(s, ga3, acc3); }
        }

        wg_sum4[tid] = acc0;
        wg_sum4[64u + tid] = acc1;
        wg_sum4[128u + tid] = acc2;
        wg_sum4[192u + tid] = acc3;
        workgroupBarrier();
        for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                wg_sum4[tid] = wg_sum4[tid] + wg_sum4[tid + stride];
                wg_sum4[64u + tid] = wg_sum4[64u + tid] + wg_sum4[64u + tid + stride];
                if (m_cnt > 2u) { wg_sum4[128u + tid] = wg_sum4[128u + tid] + wg_sum4[128u + tid + stride]; }
                if (m_cnt > 3u) { wg_sum4[192u + tid] = wg_sum4[192u + tid] + wg_sum4[192u + tid + stride]; }
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            let b_val = select(0.0, ld_e_scalar(n, b_dt), has_bias);
            buf_out[m0 * P.n + n] = wg_sum4[0] + b_val;
            buf_out[(m0 + 1u) * P.n + n] = wg_sum4[64] + b_val;
            if (m_cnt > 2u) { buf_out[(m0 + 2u) * P.n + n] = wg_sum4[128] + b_val; }
            if (m_cnt > 3u) { buf_out[(m0 + 3u) * P.n + n] = wg_sum4[192] + b_val; }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. fwht_block: In-workgroup butterfly block-FWHT, dispatch (n_full, M, 1)
//    Params: m=M, n=n_head, k=block_size (16..1024),
//            p0=stride_in, p1=stride_out, p2=inverse, p3=x_dt
//    Bindings: 0=P, 1=x, 2=signs(i8), 6=out(f32)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn fwht_block(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let bs = P.k;
    let n_full = P.n / bs;
    let tile = logical_tile(wg_id, grid, n_full);
    let b = tile.x;
    let m = tile.y;
    if (b >= n_full || m >= P.m) {
        return;
    }
    let tid = lid.x;
    let stride_in = P.p0;
    let stride_out = P.p1;
    let inv = P.p2 != 0u;
    let x_dt = P.p3;
    let j0 = b * bs;
    let in_base = m * stride_in + j0;
    let out_base = m * stride_out + j0;
    let inv_sq = inverseSqrt(f32(bs));

    // Cooperative load + forward sign multiply
    for (var i: u32 = tid; i < bs; i = i + 64u) {
        var v = ld_a_scalar(in_base + i, x_dt);
        if (!inv) {
            v = v * f32(ld_b_i8(j0 + i));
        }
        wg_fwht[i] = v;
    }
    workgroupBarrier();

    // In-workgroup butterfly stages (uniform loop bounds -> uniform barriers)
    let n_pairs = bs >> 1u;
    for (var h: u32 = 1u; h < bs; h = h << 1u) {
        let low_mask = h - 1u;
        for (var p: u32 = tid; p < n_pairs; p = p + 64u) {
            let group = p & ~low_mask;
            let off = p & low_mask;
            let i0 = (group << 1u) | off;
            let i1 = i0 | h;
            let a = wg_fwht[i0];
            let bv = wg_fwht[i1];
            wg_fwht[i0] = a + bv;
            wg_fwht[i1] = a - bv;
        }
        workgroupBarrier();
    }

    // Scale + inverse sign multiply + store
    for (var i: u32 = tid; i < bs; i = i + 64u) {
        var v = wg_fwht[i] * inv_sq;
        if (inv) {
            v = v * f32(ld_b_i8(j0 + i));
        }
        buf_out[out_base + i] = v;
    }
}

// ---------------------------------------------------------------------------
// 5. fwht_e8_linear: Single-dispatch fused FWHT -> E8 linear (K <= 4096)
//    Dispatch (N, M, 1).
//    Params: m=M, n=N, k=K, p0=k_level, p1=group_blocks, p2=block_size,
//            p3=x_dt | (s_dt<<4) | (b_dt<<12) | (has_bias<<16),
//            p4=row_bytes
//    Bindings: 0=P, 1=x, 2=signs(i8), 3=codes, 4=scales, 5=bias, 6=out(f32)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn fwht_e8_linear(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tile = logical_tile(wg_id, grid, P.n);
    let n = tile.x;
    let m = tile.y;
    if (n >= P.n || m >= P.m) {
        return;
    }
    let K = P.k;
    let tid = lid.x;
    let k_level = P.p0;
    let bs = P.p2;
    let n_fb = K / bs;
    let B = (K + 7u) >> 3u;
    let g_blk = select(min(B, P.p1), B, P.p1 == 0u);
    let n_g = (B + g_blk - 1u) / g_blk;
    let flags = P.p3;
    let x_dt = flags & 0xFu;
    let s_dt = (flags >> 4u) & 0xFu;
    let b_dt = (flags >> 12u) & 0xFu;
    let has_bias = ((flags >> 16u) & 1u) != 0u;
    let row_bytes = P.p4;

    let x_row = m * K;
    let inv_sq = inverseSqrt(f32(bs));

    // Step 1: Load x[m, :] * signs into workgroup SRAM
    for (var j: u32 = tid; j < K; j = j + 64u) {
        wg_sx[j] = ld_a_scalar(x_row + j, x_dt) * f32(ld_b_i8(j));
    }
    workgroupBarrier();

    // Step 2: Parallel in-workgroup butterfly FWHT across all blocks
    let total_pairs = n_fb * (bs >> 1u);
    let half_bs = bs >> 1u;
    for (var h: u32 = 1u; h < bs; h = h << 1u) {
        let low_mask = h - 1u;
        for (var tp: u32 = tid; tp < total_pairs; tp = tp + 64u) {
            let fb = tp / half_bs;
            let p = tp - fb * half_bs;
            let group = p & ~low_mask;
            let off = p & low_mask;
            let i0 = fb * bs + ((group << 1u) | off);
            let i1 = i0 | h;
            let a = wg_sx[i0];
            let bv = wg_sx[i1];
            wg_sx[i0] = a + bv;
            wg_sx[i1] = a - bv;
        }
        workgroupBarrier();
    }

    // Apply 1 / sqrt(block_size)
    for (var j: u32 = tid; j < K; j = j + 64u) {
        wg_sx[j] = wg_sx[j] * inv_sq;
    }
    workgroupBarrier();

    // Step 3: Zero-materialization E8 dot product directly from wg_sx
    let code_row = n * row_bytes;
    let sc_row = n * n_g;
    var acc: f32 = 0.0;
    for (var gi: u32 = 0u; gi < n_g; gi = gi + 1u) {
        let s = ld_d_scalar(sc_row + gi, s_dt);
        let b0 = gi * g_blk;
        let b1 = min(B, b0 + g_blk);
        var g_acc: f32 = 0.0;
        for (var b: u32 = b0 + tid; b < b1; b = b + 64u) {
            let code = unpack_e8_code_c(code_row, b, k_level);
            var u = e8_decode(code, k_level);
            let c_base = b << 3u;
            let lim = min(8u, K - c_base);
            var blk_dot: f32 = 0.0;
            for (var j: u32 = 0u; j < lim; j = j + 1u) {
                blk_dot = fma(u[j], wg_sx[c_base + j], blk_dot);
            }
            g_acc = g_acc + blk_dot;
        }
        acc = fma(s, g_acc, acc);
    }

    // Ensure every thread finished reading wg_sx before reusing [0..63] for reduction
    workgroupBarrier();
    wg_sx[tid] = acc;
    workgroupBarrier();
    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            wg_sx[tid] = wg_sx[tid] + wg_sx[tid + stride];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        var total = wg_sx[0];
        if (has_bias) {
            total = total + ld_e_scalar(n, b_dt);
        }
        buf_out[m * P.n + n] = total;
    }
}

// ---------------------------------------------------------------------------
// 6. lrq_u_add: In-place y += U(h) + optional bias, dispatch (ceil(N/64), M, 1)
//    Params: m=M, n=N, k=R, p0=u_mode (0=W4, 1=W8, 2=Linear),
//            p1=u_group_size, p2=u_symmetric,
//            p3=h_dt | (u_w_dt<<4) | (u_s_dt<<8) | (u_z_dt<<12) | (b_dt<<16) | (has_bias<<20) | (has_zeros<<21),
//            p4=u_row_bytes
//    Bindings: 0=P, 1=h, 2=u_weight, 3=u_scales, 4=u_zeros, 5=bias, 6=y(read_write)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn lrq_u_add(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tile = logical_tile(wg_id, grid, (P.n + 63u) / 64u);
    let n = tile.x * 64u + lid.x;
    let m = tile.y;
    if (n >= P.n || m >= P.m) {
        return;
    }
    let R = P.k;
    let u_mode = P.p0;
    let g = select(min(R, P.p1), R, P.p1 == 0u);
    let n_g = (R + g - 1u) / g;
    let flags = P.p3;
    let h_dt = flags & 0xFu;
    let u_w_dt = (flags >> 4u) & 0xFu;
    let u_s_dt = (flags >> 8u) & 0xFu;
    let u_z_dt = (flags >> 12u) & 0xFu;
    let b_dt = (flags >> 16u) & 0xFu;
    let has_bias = ((flags >> 20u) & 1u) != 0u;
    let has_zeros = ((flags >> 21u) & 1u) != 0u;
    let u_sym = (P.p2 != 0u) || !has_zeros;
    let u_row_bytes = P.p4;

    let h_row = m * R;
    let sc_row = n * n_g;
    var acc: f32 = 0.0;

    if (u_mode == KIRI_U_MODE_W4) {
        let uw_row = n * u_row_bytes;
        for (var j: u32 = 0u; j < R; j = j + 1u) {
            let byte_val = ld_b_u8(uw_row + (j >> 1u));
            let nib = select(byte_val & 0x0Fu, byte_val >> 4u, (j & 1u) != 0u);
            let sg_idx = sc_row + (j / g);
            let s = clamp_scale(ld_c_scalar(sg_idx, u_s_dt), u_s_dt);
            let z = select(ld_d_scalar(sg_idx, u_z_dt), 8.0, u_sym);
            let uv = (f32(nib) - z) * s;
            acc = fma(ld_a_scalar(h_row + j, h_dt), uv, acc);
        }
    } else if (u_mode == KIRI_U_MODE_W8) {
        let uw_row = n * R;
        for (var j: u32 = 0u; j < R; j = j + 1u) {
            let q = f32(ld_b_i8(uw_row + j));
            let sg_idx = sc_row + (j / g);
            let s = clamp_scale(ld_c_scalar(sg_idx, u_s_dt), u_s_dt);
            let z = select(ld_d_scalar(sg_idx, u_z_dt), 0.0, u_sym);
            let uv = (q - z) * s;
            acc = fma(ld_a_scalar(h_row + j, h_dt), uv, acc);
        }
    } else {
        // KIRI_U_MODE_LINEAR
        let uw_row = n * R;
        for (var j: u32 = 0u; j < R; j = j + 1u) {
            let uv = ld_b_scalar(uw_row + j, u_w_dt);
            acc = fma(ld_a_scalar(h_row + j, h_dt), uv, acc);
        }
    }

    if (has_bias) {
        acc = acc + ld_e_scalar(n, b_dt);
    }
    let y_idx = m * P.n + n;
    buf_out[y_idx] = buf_out[y_idx] + acc;
}

// ---------------------------------------------------------------------------
// 7. e8_build_lut: Procedural GPU E8 LUT builder (k in {3, 4}), dispatch (ceil(n_codes/64), 1, 1)
//    Params: m=n_codes, n=0, k=k_level
//    Bindings: 0=P, 7=buf_lut_out (array<u32>, 2 packed u32 words per code storing 8 exact i8 = 4*u_i)
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn e8_build_lut(
    @builtin(global_invocation_id) gid: vec3<u32>
) {
    let code = gid.x;
    if (code >= P.m) {
        return;
    }
    let u4 = e8_decode_u4(code, P.k);
    let w0 = (u32(u4[0]) & 0xFFu) |
             ((u32(u4[1]) & 0xFFu) << 8u) |
             ((u32(u4[2]) & 0xFFu) << 16u) |
             ((u32(u4[3]) & 0xFFu) << 24u);
    let w1 = (u32(u4[4]) & 0xFFu) |
             ((u32(u4[5]) & 0xFFu) << 8u) |
             ((u32(u4[6]) & 0xFFu) << 16u) |
             ((u32(u4[7]) & 0xFFu) << 24u);
    buf_lut_out[code * 2u] = w0;
    buf_lut_out[code * 2u + 1u] = w1;
}

// ---------------------------------------------------------------------------
// 8. e8_linear_lut: Exact GPU-LUT E8 Voronoi linear (k in {3, 4}), BM=4 batched,
//    dispatch (N, ceil(M/4), 1).
//    Params: m=M, n=N, k=K, p0=k_level, p1=group_blocks,
//            p2=x_dt | (s_dt<<4) | (b_dt<<12) | (has_bias<<16),
//            p3=row_bytes
//    Bindings: 0=P, 1=x, 2=codes, 3=scales, 4=lut(u32[n_codes*2]), 5=bias, 6=out
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn e8_linear_lut(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tile = logical_tile(wg_id, grid, P.n);
    let n = tile.x;
    let m0 = tile.y * 4u;
    if (n >= P.n || m0 >= P.m) {
        return;
    }
    let m_cnt = min(4u, P.m - m0);
    let K = P.k;
    let tid = lid.x;
    let k_level = P.p0;
    let B = (K + 7u) >> 3u;
    let g_blk = select(min(B, P.p1), B, P.p1 == 0u);
    let n_g = (B + g_blk - 1u) / g_blk;
    let flags = P.p2;
    let x_dt = flags & 0xFu;
    let s_dt = (flags >> 4u) & 0xFu;
    let b_dt = (flags >> 12u) & 0xFu;
    let has_bias = ((flags >> 16u) & 1u) != 0u;
    let row_bytes = P.p3;

    let code_row = n * row_bytes;
    let sc_row = n * n_g;
    let lut_scale = select(0.25, E8_K2_I10_SCALE, k_level == 2u);

    if (m_cnt == 1u) {
        let x_row = m0 * K;
        var acc: f32 = 0.0;
        for (var b: u32 = tid; b < B; b = b + 64u) {
            let gi = b / g_blk;
            let s = ld_c_scalar(sc_row + gi, s_dt) * lut_scale;
            let code = unpack_e8_code_b(code_row, b, k_level);
            let w0 = bitcast<i32>(buf_d[code * 2u]);
            let w1 = bitcast<i32>(buf_d[code * 2u + 1u]);
            let u0 = f32(extractBits(w0, 0u, 8u));
            let u1 = f32(extractBits(w0, 8u, 8u));
            let u2 = f32(extractBits(w0, 16u, 8u));
            let u3 = f32(extractBits(w0, 24u, 8u));
            let u4 = f32(extractBits(w1, 0u, 8u));
            let u5 = f32(extractBits(w1, 8u, 8u));
            let u6 = f32(extractBits(w1, 16u, 8u));
            let u7 = f32(extractBits(w1, 24u, 8u));
            let c_base = b << 3u;
            var blk_dot: f32 = 0.0;
            if (c_base + 8u <= K) {
                let xi = x_row + c_base;
                blk_dot = fma(u0, ld_a_scalar(xi + 0u, x_dt), blk_dot);
                blk_dot = fma(u1, ld_a_scalar(xi + 1u, x_dt), blk_dot);
                blk_dot = fma(u2, ld_a_scalar(xi + 2u, x_dt), blk_dot);
                blk_dot = fma(u3, ld_a_scalar(xi + 3u, x_dt), blk_dot);
                blk_dot = fma(u4, ld_a_scalar(xi + 4u, x_dt), blk_dot);
                blk_dot = fma(u5, ld_a_scalar(xi + 5u, x_dt), blk_dot);
                blk_dot = fma(u6, ld_a_scalar(xi + 6u, x_dt), blk_dot);
                blk_dot = fma(u7, ld_a_scalar(xi + 7u, x_dt), blk_dot);
            } else {
                let lim = K - c_base;
                var u = array<f32, 8>(u0, u1, u2, u3, u4, u5, u6, u7);
                for (var j: u32 = 0u; j < lim; j = j + 1u) {
                    blk_dot = fma(u[j], ld_a_scalar(x_row + c_base + j, x_dt), blk_dot);
                }
            }
            acc = fma(s, blk_dot, acc);
        }

        wg_sum4[tid] = acc;
        workgroupBarrier();
        for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                wg_sum4[tid] = wg_sum4[tid] + wg_sum4[tid + stride];
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            var total = wg_sum4[0];
            if (has_bias) {
                total = total + ld_e_scalar(n, b_dt);
            }
            buf_out[m0 * P.n + n] = total;
        }
    } else {
        let xr0 = m0 * K;
        let xr1 = select(xr0, (m0 + 1u) * K, m_cnt > 1u);
        let xr2 = select(xr0, (m0 + 2u) * K, m_cnt > 2u);
        let xr3 = select(xr0, (m0 + 3u) * K, m_cnt > 3u);

        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;
        var acc2: f32 = 0.0;
        var acc3: f32 = 0.0;
        for (var b: u32 = tid; b < B; b = b + 64u) {
            let gi = b / g_blk;
            let s = ld_c_scalar(sc_row + gi, s_dt) * lut_scale;
            let code = unpack_e8_code_b(code_row, b, k_level);
            let w0 = bitcast<i32>(buf_d[code * 2u]);
            let w1 = bitcast<i32>(buf_d[code * 2u + 1u]);
            let u0 = f32(extractBits(w0, 0u, 8u));
            let u1 = f32(extractBits(w0, 8u, 8u));
            let u2 = f32(extractBits(w0, 16u, 8u));
            let u3 = f32(extractBits(w0, 24u, 8u));
            let u4 = f32(extractBits(w1, 0u, 8u));
            let u5 = f32(extractBits(w1, 8u, 8u));
            let u6 = f32(extractBits(w1, 16u, 8u));
            let u7 = f32(extractBits(w1, 24u, 8u));
            let c_base = b << 3u;
            var d0: f32 = 0.0;
            var d1: f32 = 0.0;
            var d2: f32 = 0.0;
            var d3: f32 = 0.0;
            if (c_base + 8u <= K) {
                let x0 = xr0 + c_base;
                d0 = fma(u0, ld_a_scalar(x0 + 0u, x_dt), d0);
                d0 = fma(u1, ld_a_scalar(x0 + 1u, x_dt), d0);
                d0 = fma(u2, ld_a_scalar(x0 + 2u, x_dt), d0);
                d0 = fma(u3, ld_a_scalar(x0 + 3u, x_dt), d0);
                d0 = fma(u4, ld_a_scalar(x0 + 4u, x_dt), d0);
                d0 = fma(u5, ld_a_scalar(x0 + 5u, x_dt), d0);
                d0 = fma(u6, ld_a_scalar(x0 + 6u, x_dt), d0);
                d0 = fma(u7, ld_a_scalar(x0 + 7u, x_dt), d0);

                let x1 = xr1 + c_base;
                d1 = fma(u0, ld_a_scalar(x1 + 0u, x_dt), d1);
                d1 = fma(u1, ld_a_scalar(x1 + 1u, x_dt), d1);
                d1 = fma(u2, ld_a_scalar(x1 + 2u, x_dt), d1);
                d1 = fma(u3, ld_a_scalar(x1 + 3u, x_dt), d1);
                d1 = fma(u4, ld_a_scalar(x1 + 4u, x_dt), d1);
                d1 = fma(u5, ld_a_scalar(x1 + 5u, x_dt), d1);
                d1 = fma(u6, ld_a_scalar(x1 + 6u, x_dt), d1);
                d1 = fma(u7, ld_a_scalar(x1 + 7u, x_dt), d1);

                if (m_cnt > 2u) {
                    let x2 = xr2 + c_base;
                    d2 = fma(u0, ld_a_scalar(x2 + 0u, x_dt), d2);
                    d2 = fma(u1, ld_a_scalar(x2 + 1u, x_dt), d2);
                    d2 = fma(u2, ld_a_scalar(x2 + 2u, x_dt), d2);
                    d2 = fma(u3, ld_a_scalar(x2 + 3u, x_dt), d2);
                    d2 = fma(u4, ld_a_scalar(x2 + 4u, x_dt), d2);
                    d2 = fma(u5, ld_a_scalar(x2 + 5u, x_dt), d2);
                    d2 = fma(u6, ld_a_scalar(x2 + 6u, x_dt), d2);
                    d2 = fma(u7, ld_a_scalar(x2 + 7u, x_dt), d2);
                }
                if (m_cnt > 3u) {
                    let x3 = xr3 + c_base;
                    d3 = fma(u0, ld_a_scalar(x3 + 0u, x_dt), d3);
                    d3 = fma(u1, ld_a_scalar(x3 + 1u, x_dt), d3);
                    d3 = fma(u2, ld_a_scalar(x3 + 2u, x_dt), d3);
                    d3 = fma(u3, ld_a_scalar(x3 + 3u, x_dt), d3);
                    d3 = fma(u4, ld_a_scalar(x3 + 4u, x_dt), d3);
                    d3 = fma(u5, ld_a_scalar(x3 + 5u, x_dt), d3);
                    d3 = fma(u6, ld_a_scalar(x3 + 6u, x_dt), d3);
                    d3 = fma(u7, ld_a_scalar(x3 + 7u, x_dt), d3);
                }
            } else {
                let lim = K - c_base;
                var u = array<f32, 8>(u0, u1, u2, u3, u4, u5, u6, u7);
                for (var j: u32 = 0u; j < lim; j = j + 1u) {
                    let uj = u[j];
                    let cj = c_base + j;
                    d0 = fma(uj, ld_a_scalar(xr0 + cj, x_dt), d0);
                    d1 = fma(uj, ld_a_scalar(xr1 + cj, x_dt), d1);
                    if (m_cnt > 2u) { d2 = fma(uj, ld_a_scalar(xr2 + cj, x_dt), d2); }
                    if (m_cnt > 3u) { d3 = fma(uj, ld_a_scalar(xr3 + cj, x_dt), d3); }
                }
            }
            acc0 = fma(s, d0, acc0);
            acc1 = fma(s, d1, acc1);
            if (m_cnt > 2u) { acc2 = fma(s, d2, acc2); }
            if (m_cnt > 3u) { acc3 = fma(s, d3, acc3); }
        }

        wg_sum4[tid] = acc0;
        wg_sum4[64u + tid] = acc1;
        wg_sum4[128u + tid] = acc2;
        wg_sum4[192u + tid] = acc3;
        workgroupBarrier();
        for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
            if (tid < stride) {
                wg_sum4[tid] = wg_sum4[tid] + wg_sum4[tid + stride];
                wg_sum4[64u + tid] = wg_sum4[64u + tid] + wg_sum4[64u + tid + stride];
                if (m_cnt > 2u) { wg_sum4[128u + tid] = wg_sum4[128u + tid] + wg_sum4[128u + tid + stride]; }
                if (m_cnt > 3u) { wg_sum4[192u + tid] = wg_sum4[192u + tid] + wg_sum4[192u + tid + stride]; }
            }
            workgroupBarrier();
        }
        if (tid == 0u) {
            let b_val = select(0.0, ld_e_scalar(n, b_dt), has_bias);
            buf_out[m0 * P.n + n] = wg_sum4[0] + b_val;
            buf_out[(m0 + 1u) * P.n + n] = wg_sum4[64] + b_val;
            if (m_cnt > 2u) { buf_out[(m0 + 2u) * P.n + n] = wg_sum4[128] + b_val; }
            if (m_cnt > 3u) { buf_out[(m0 + 3u) * P.n + n] = wg_sum4[192] + b_val; }
        }
    }
}

// ---------------------------------------------------------------------------
// 9. e8_linear_lut_tiled: High-throughput 32x32x32 shared-memory tiled E8 GEMM
//    (k in {2, 3, 4}), 8x8 workgroup = 64 threads, 4x4 register tile per thread,
//    cooperative vec4 sA load + cooperative E8 decode into sB (2 blocks/thread!).
//    Dispatch: (ceil(N/32), ceil(M/32), 1).
//    Bindings: 0=P, 1=x, 2=codes, 3=scales, 4=lut(u32[n_codes*2]), 5=bias, 6=out
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn e8_linear_lut_tiled(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 8u + tx;
    let tile = logical_tile(wg_id, grid, (P.n + 31u) / 32u);
    let n_base = tile.x * 32u;
    let m_base = tile.y * 32u;
    let M = P.m;
    let N = P.n;
    let K = P.k;
    let k_level = P.p0;
    let B = (K + 7u) >> 3u;
    let g_blk = select(min(B, P.p1), B, P.p1 == 0u);
    let n_g = (B + g_blk - 1u) / g_blk;
    let flags = P.p2;
    let x_dt = flags & 0xFu;
    let s_dt = (flags >> 4u) & 0xFu;
    let b_dt = (flags >> 12u) & 0xFu;
    let has_bias = ((flags >> 16u) & 1u) != 0u;
    let row_bytes = P.p3;
    let lut_scale = select(0.25, E8_K2_I10_SCALE, k_level == 2u);

    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);

    let a_row0 = (ty * 4u + 0u) * 8u;
    let a_row1 = (ty * 4u + 1u) * 8u;
    let a_row2 = (ty * 4u + 2u) * 8u;
    let a_row3 = (ty * 4u + 3u) * 8u;
    let b_row0 = (tx * 4u + 0u) * 8u;
    let b_row1 = (tx * 4u + 1u) * 8u;
    let b_row2 = (tx * 4u + 2u) * 8u;
    let b_row3 = (tx * 4u + 3u) * 8u;

    for (var k_tile: u32 = 0u; k_tile < K; k_tile = k_tile + 32u) {
        // 1. Cooperative load of A tile (32 x 32 floats = 256 vec4s -> 4 vec4/thread)
        for (var st: u32 = 0u; st < 4u; st = st + 1u) {
            let idx = tid + st * 64u;
            let mr = idx >> 3u;
            let kv = idx & 7u;
            let gm = m_base + mr;
            let gk = k_tile + (kv << 2u);
            var va = vec4<f32>(0.0);
            if (gm < M && gk < K) {
                let base_i = gm * K + gk;
                if (x_dt == KIRI_DT_F32 && gk + 4u <= K) {
                    va = vec4<f32>(
                        bitcast<f32>(buf_a[base_i]),
                        bitcast<f32>(buf_a[base_i + 1u]),
                        bitcast<f32>(buf_a[base_i + 2u]),
                        bitcast<f32>(buf_a[base_i + 3u])
                    );
                } else {
                    va = vec4<f32>(
                        select(0.0, ld_a_scalar(base_i + 0u, x_dt), gk + 0u < K),
                        select(0.0, ld_a_scalar(base_i + 1u, x_dt), gk + 1u < K),
                        select(0.0, ld_a_scalar(base_i + 2u, x_dt), gk + 2u < K),
                        select(0.0, ld_a_scalar(base_i + 3u, x_dt), gk + 3u < K)
                    );
                }
            }
            wg_tA[idx] = va;
        }

        // 2. Cooperative decode of B tile (32 N-rows x 4 E8 blocks = 128 blocks -> 2 blocks/thread)
        for (var st: u32 = 0u; st < 2u; st = st + 1u) {
            let bi = tid + st * 64u;
            let nr = bi >> 2u;
            let kb = bi & 3u;
            let gn = n_base + nr;
            let b = (k_tile >> 3u) + kb;
            let dst_v = nr * 8u + (kb << 1u);
            if (gn < N && b < B) {
                let gi = b / g_blk;
                let s = ld_c_scalar(gn * n_g + gi, s_dt) * lut_scale;
                let code = unpack_e8_code_b(gn * row_bytes, b, k_level);
                let w0 = bitcast<i32>(buf_d[code * 2u]);
                let w1 = bitcast<i32>(buf_d[code * 2u + 1u]);
                var v0 = vec4<f32>(
                    f32(extractBits(w0, 0u, 8u)),
                    f32(extractBits(w0, 8u, 8u)),
                    f32(extractBits(w0, 16u, 8u)),
                    f32(extractBits(w0, 24u, 8u))
                ) * s;
                var v1 = vec4<f32>(
                    f32(extractBits(w1, 0u, 8u)),
                    f32(extractBits(w1, 8u, 8u)),
                    f32(extractBits(w1, 16u, 8u)),
                    f32(extractBits(w1, 24u, 8u))
                ) * s;
                let c_base = b << 3u;
                if (c_base + 8u > K) {
                    let lim = K - c_base;
                    v0 = vec4<f32>(
                        select(0.0, v0.x, 0u < lim),
                        select(0.0, v0.y, 1u < lim),
                        select(0.0, v0.z, 2u < lim),
                        select(0.0, v0.w, 3u < lim)
                    );
                    v1 = vec4<f32>(
                        select(0.0, v1.x, 4u < lim),
                        select(0.0, v1.y, 5u < lim),
                        select(0.0, v1.z, 6u < lim),
                        select(0.0, v1.w, 7u < lim)
                    );
                }
                wg_tB[dst_v] = v0;
                wg_tB[dst_v + 1u] = v1;
            } else {
                wg_tB[dst_v] = vec4<f32>(0.0);
                wg_tB[dst_v + 1u] = vec4<f32>(0.0);
            }
        }

        workgroupBarrier();

        // 3. Pure register-blocked 4x4 vec4 dot inner loop (512 FMAs/thread per tile!)
        for (var kv: u32 = 0u; kv < 8u; kv = kv + 1u) {
            let a0 = wg_tA[a_row0 + kv];
            let a1 = wg_tA[a_row1 + kv];
            let a2 = wg_tA[a_row2 + kv];
            let a3 = wg_tA[a_row3 + kv];
            let b0 = wg_tB[b_row0 + kv];
            let b1 = wg_tB[b_row1 + kv];
            let b2 = wg_tB[b_row2 + kv];
            let b3 = wg_tB[b_row3 + kv];
            c0 = c0 + vec4<f32>(dot(a0, b0), dot(a0, b1), dot(a0, b2), dot(a0, b3));
            c1 = c1 + vec4<f32>(dot(a1, b0), dot(a1, b1), dot(a1, b2), dot(a1, b3));
            c2 = c2 + vec4<f32>(dot(a2, b0), dot(a2, b1), dot(a2, b2), dot(a2, b3));
            c3 = c3 + vec4<f32>(dot(a3, b0), dot(a3, b1), dot(a3, b2), dot(a3, b3));
        }

        workgroupBarrier();
    }

    // 4. Write 4x4 output tile with optional bias
    let gn0 = n_base + tx * 4u;
    var bv = vec4<f32>(0.0);
    if (has_bias) {
        bv = vec4<f32>(
            select(0.0, ld_e_scalar(gn0 + 0u, b_dt), gn0 + 0u < N),
            select(0.0, ld_e_scalar(gn0 + 1u, b_dt), gn0 + 1u < N),
            select(0.0, ld_e_scalar(gn0 + 2u, b_dt), gn0 + 2u < N),
            select(0.0, ld_e_scalar(gn0 + 3u, b_dt), gn0 + 3u < N)
        );
    }
    let r0 = c0 + bv;
    let r1 = c1 + bv;
    let r2 = c2 + bv;
    let r3 = c3 + bv;

    let gm0 = m_base + ty * 4u;
    if (gm0 + 0u < M) {
        let o = (gm0 + 0u) * N + gn0;
        if (gn0 + 0u < N) { buf_out[o + 0u] = r0.x; }
        if (gn0 + 1u < N) { buf_out[o + 1u] = r0.y; }
        if (gn0 + 2u < N) { buf_out[o + 2u] = r0.z; }
        if (gn0 + 3u < N) { buf_out[o + 3u] = r0.w; }
    }
    if (gm0 + 1u < M) {
        let o = (gm0 + 1u) * N + gn0;
        if (gn0 + 0u < N) { buf_out[o + 0u] = r1.x; }
        if (gn0 + 1u < N) { buf_out[o + 1u] = r1.y; }
        if (gn0 + 2u < N) { buf_out[o + 2u] = r1.z; }
        if (gn0 + 3u < N) { buf_out[o + 3u] = r1.w; }
    }
    if (gm0 + 2u < M) {
        let o = (gm0 + 2u) * N + gn0;
        if (gn0 + 0u < N) { buf_out[o + 0u] = r2.x; }
        if (gn0 + 1u < N) { buf_out[o + 1u] = r2.y; }
        if (gn0 + 2u < N) { buf_out[o + 2u] = r2.z; }
        if (gn0 + 3u < N) { buf_out[o + 3u] = r2.w; }
    }
    if (gm0 + 3u < M) {
        let o = (gm0 + 3u) * N + gn0;
        if (gn0 + 0u < N) { buf_out[o + 0u] = r3.x; }
        if (gn0 + 1u < N) { buf_out[o + 1u] = r3.y; }
        if (gn0 + 2u < N) { buf_out[o + 2u] = r3.z; }
        if (gn0 + 3u < N) { buf_out[o + 3u] = r3.w; }
    }
}
