// KIRI WebGPU Compute Shaders (100% Core WGSL, zero optional features)
// Compatible with Chrome, Safari, Firefox, Edge, and Deno WebGPU (features: []).
//
// Entry points:
//   1. w4_linear       - Symmetric & asymmetric packed INT4 GEMV/GEMM (BM=4 tiled)
//   2. w8_linear       - Symmetric & asymmetric INT8 GEMV/GEMM (BM=4 tiled)
//   3. e8_linear       - Zero-LUT exact Conway-Sloane E8 Voronoi ladder (k in {2,3,4,5,6}, BM=4 tiled)
//   4. fwht_block      - In-workgroup butterfly block-FWHT (1..4096, fwd/inv)
//   5. fwht_e8_linear  - Single-dispatch fused FWHT -> E8 linear (K <= 4096)
//   6. lrq_u_add       - In-place low-rank U(h) + optional bias epilogue (W4/W8/Linear)
//   7. e8_build_lut    - Procedural GPU E8 LUT builder (full and compact, k in {2,3,4})
//   8. e8_linear_lut   - Exact LUT-backed E8 linear (k in {2,3,4}, BM=4 tiled)
//
//   9. *_gemm - Batched packed and dense 4x4 register tiles
//  10. *_gemv, *_gemv_wide, *_row, *_short_k, *_short_vector - Packed vector products
//  11. gemv_tail, gemm_tail - Unaligned rows and scale groups
//  12. w4_rms, w8_rms - Symmetric four-column products with RMS normalization
//
// W4/W8 and packed E8 lookup pipelines share a smaller module. Keep
// their entry points and dependencies outside the full-only regions.
// This file remains a valid standalone module with every entry point.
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
// Input is only read. Storage access matches buf_out so graph sessions can
// bind disjoint input/output ranges of the same GPU arena without copying.
@group(0) @binding(1) var<storage, read_write> buf_a: array<u32>;    // x / h
@group(0) @binding(2) var<storage, read> buf_b: array<u32>;          // qw / codes / signs / u_weight
@group(0) @binding(3) var<storage, read> buf_c: array<u32>;          // scales / codes(fused) / u_scales
@group(0) @binding(4) var<storage, read> buf_d: array<u32>;          // zeros / gamma / LUT / scales(fused) / u_zeros
@group(0) @binding(5) var<storage, read> buf_e: array<u32>;          // bias
@group(0) @binding(6) var<storage, read_write> buf_out: array<f32>;  // out / y
@group(0) @binding(7) var<storage, read_write> buf_lut_out: array<u32>; // procedural E8 LUT output

// Per-entry-point workgroup scratch arrays (each <= 16384B WebGPU minimum limit).
var<workgroup> wg_sum4: array<f32, 128>;
// Explicit uniforms can select any supported block size. Specialized
// launches reserve only the span used by this workgroup.
override FWHT_CAPACITY: u32 = 4096u;
var<workgroup> wg_fwht: array<f32, FWHT_CAPACITY>;
var<workgroup> wg_tA: array<vec4<f32>, 256>;
var<workgroup> wg_tB: array<vec4<f32>, 512>;

const KIRI_DT_F32: u32 = 0u;
const KIRI_DT_F16: u32 = 1u;
const KIRI_DT_BF16: u32 = 2u;
const KIRI_DT_I8: u32 = 3u;

const KIRI_U_MODE_W4: u32 = 0u;
const KIRI_U_MODE_W8: u32 = 1u;
const KIRI_U_MODE_LINEAR: u32 = 2u;

const KIRI_MIN_SCALE_F16: f32 = 5.960464477539063e-8;
const KIRI_MIN_SCALE_F32: f32 = 1.0e-12;
const E8_K2_I10_SCALE: f32 = 0.20439045214515642;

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

fn clamp_scale(s: f32, s_dt: u32) -> f32 {
    let min_s = select(KIRI_MIN_SCALE_F32, KIRI_MIN_SCALE_F16, s_dt == KIRI_DT_F16);
    return max(s, min_s);
}

// #region full-only
// ---------------------------------------------------------------------------
// Exact Zero-LUT Conway-Sloane E8 Voronoi Ladder Decode (k in {2, 3, 4, 5, 6})
// ---------------------------------------------------------------------------

// The two candidates are the integer and half-integer E8 cosets. For
// r = abs(error) relative to the nearest integer, the other error has
// magnitude HALF-r. Their squared distances differ by ONE*(r-ONE/4).
// Correcting odd parity at the farthest coordinate adds ONE*(ONE-2*r)
// to that candidate. Cancel the common factor before summing, so the
// score and the tie break are exact i32 even at 22 fractional bits.
fn cvp_e8_scaled22(Y: array<i32, 8>) -> array<i32, 8> {
    let one = 1 << 22;
    let half = 1 << 21;
    var p0 = 0;
    var p1 = 0;
    var score = -2 * one;
    var largest = -1;
    var smallest = one;
    var i0 = 0u;
    var i1 = 0u;
    var step0 = 0;
    var step1 = 0;
    for (var i = 0u; i < 8u; i++) {
        let y = Y[i];
        let r0 = (y + half) >> 22u;
        let err = y - (r0 << 22u);
        let d = abs(err);
        p0 += r0;
        p1 += y >> 22u;
        score += d;
        // Strict comparisons retain the first coordinate on a tie.
        if (d > largest) {
            largest = d;
            i0 = i;
            step0 = select(-2, 2, err >= 0);
        }
        if (d < smallest) {
            smallest = d;
            i1 = i;
            step1 = select(-2, 2, err < 0);
        }
    }
    score += (p0 & 1) * (one - 2 * largest) - (p1 & 1) * (2 * smallest);
    let odd = score > 0;
    let coord = select(i0, i1, odd);
    let step = select((p0 & 1) * step0, (p1 & 1) * step1, odd);
    var q2: array<i32, 8>;
    for (var i = 0u; i < 8u; i++) {
        let v = ((Y[i] + select(half, 0, odd)) >> 22u) * 2 + i32(odd);
        q2[i] = v + select(0, step, i == coord);
    }
    return q2;
}

// Exact k=2 (e8_1p0: 240 E8 minimal roots + 16 inner-shell axes) integer 10 * raw_i decode.
// Every coordinate in {-1, -0.8, -0.5, 0, +0.5, +0.8, +1} becomes an exact int8 in [-10, +10].
// Multiply by E8_K2_I10_SCALE = 0.1 / sqrt(490.24 / 2048.0) = 0.20439045214515642f for exact values.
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

// Exact zero-LUT decode: integer 10*raw_i for k=2 (e8_1p0), integer 4*u_i for k in {2, 3, 4, 5, 6}.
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
        // K4 and K6 share a difference basis, with two or three bits
        // per digit. Only the scale and pair rotation differ.
        let width = k_level >> 1u;
        let mask = (1u << width) - 1u;
        let last = i32((code >> (7u * width)) & mask) * 2 + 1;
        var prev = i32(code & mask) * 2;
        for (var i = 0u; i < 7u; i++) {
            let next = select(i32((code >> ((i + 1u) * width)) & mask), 0, i == 6u);
            x4[i] = 4 * (prev - next) + last;
            prev = next;
        }
        x4[7] = last;
        for (var p = 0u; p < 8u; p += 2u) {
            let s0 = (x4[p] << 17u) - a_tie[p];
            let s1 = (x4[p + 1u] << 17u) - a_tie[p + 1u];
            Y[p] = select(s1, -2 * s0, k_level == 4u);
            Y[p + 1u] = select(-s0, -2 * s1, k_level == 4u);
        }
        let q2 = cvp_e8_scaled22(Y);
        for (var p = 0u; p < 8u; p += 2u) {
            u4[p] = x4[p] + select(16 * q2[p + 1u], 8 * q2[p], k_level == 4u);
            u4[p + 1u] = x4[p + 1u] + select(-16 * q2[p], 8 * q2[p + 1u], k_level == 4u);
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

// #endregion full-only

// Codes use 4 * level bits. Read only words within the current row.
// A fused FWHT binds the codes at C instead of B.
fn code_word(i: u32, fused: bool) -> u32 {
    if (fused) { return buf_c[i]; }
    return buf_b[i];
}

fn unpack_e8_code(row: u32, b: u32, level: u32, fused: bool) -> u32 {
    let digit = b * level;
    let off = row + (digit >> 1u);
    let i = off >> 2u;
    // K4 rows are whole pairs of bytes, aligned even for odd block counts.
    if (level == 4u) { return (code_word(i, fused) >> ((off & 2u) * 8u)) & 65535u; }
    let shift = (off & 3u) * 8u + (digit & 1u) * 4u;
    // When both ends lie in one word the second load duplicates the
    // first. Its extra bits fall outside the mask (or coincide at shift 0).
    let end = (off + ((level - 1u) >> 1u)) >> 2u;
    let q = (code_word(i, fused) >> shift) | (code_word(end, fused) << ((32u - shift) & 31u));
    return q & ((1u << (4u * level)) - 1u);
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
    if (id.z == 0u) { return id.xy; }
    let tiles = (width + grid.x - 1u) / grid.x;
    return id.xy + vec2<u32>(id.z % tiles, id.z / tiles) * grid.xy;
}

// Specialize the activation/scale loads per pipeline, so a packed inner
// loop only performs the needed conversions. Explicit external uniforms
// retain the dynamic dtype path.
// Keep these bits in sync with _linearFormat in webgpu_runtime.mjs.
const FORMAT_HORIZONTAL: u32 = 1u << 8u;
const FORMAT_ACCUMULATE: u32 = 1u << 9u;
const FORMAT_SWIGLU: u32 = 1u << 10u;
const FORMAT_ASYMMETRIC: u32 = 1u << 11u;
const FORMAT_FWHT: u32 = 1u << 20u;
const FORMAT_LRQ: u32 = 1u << 21u;
const FORMAT_MULTIPLY: u32 = 1u << 22u;
const FORMAT_PARTIAL: u32 = 1u << 23u;
const FORMAT_MIXED: u32 = 1u << 24u;
const FORMAT_BATCHED: u32 = 1u << 30u;
override PACKED_FORMAT: u32 = 255u;
// Large weights are sliced on whole output rows. Each dispatch sees its
// local N but writes directly into the original, unpadded output matrix.
override OUTPUT_PITCH: u32 = 0u;
// For split dense and quantized projections p1 holds the first output
// column. The symmetry flag is already part of the pipeline format.

// The two halves of fwhtE8LinearGpu share its original uniform record.
// The transform consumes P.p2 (block size), while the projection consumes
// P.p3 (input flags) and P.p4 (bytes per code row).
fn from_fwht() -> bool {
    return (PACKED_FORMAT & FORMAT_FWHT) != 0u;
}

// lrqUAddGpu retains its original 8-word record. Reuse ordinary
// projections without allocating a second uniform or changing its format.
fn low_rank() -> bool {
    return (PACKED_FORMAT & FORMAT_LRQ) != 0u;
}

fn low_rank_flags() -> u32 {
    return (P.p3 & 15u) | ((P.p3 >> 4u) & ~15u);
}

fn quant_group_size() -> u32 {
    let group = select(P.p0, P.p1, low_rank());
    return select(min(P.k, group), P.k, group == 0u);
}

fn linear_flags() -> u32 {
    if (low_rank()) { return low_rank_flags(); }
    return select(P.p2, P.p3, from_fwht());
}

fn packed_format() -> u32 {
    if ((PACKED_FORMAT & 255u) == 255u) {
        return select(P.p2, P.p3 & ~15u, from_fwht());
    }
    return PACKED_FORMAT;
}

// Paired gate/up projections retain contiguous weight rows. A lane that
// computes four channels instead visits two adjacent channels of each
// projection, so the activation and product require no intermediate tensor.
fn packed_columns(n: u32) -> vec4<u32> {
    if ((PACKED_FORMAT & FORMAT_SWIGLU) != 0u) {
        let a = n >> 1u;
        let b = a + (P.n >> 1u);
        return vec4<u32>(a, a + 1u, b, b + 1u);
    }
    return vec4<u32>(n, n + 1u, n + 2u, n + 3u);
}

// A horizontal dispatch reads concatenated weight rows but writes the
// individual [M, N_i] tensors. P.p1/P.p3 are the first two column ends
// (P.p3 == N for two outputs). Each slice reserves P.p4 rows, padded
// to the same 256-byte boundary as the arena.
fn packed_output(m: u32, n: u32) -> vec2<u32> {
    if (OUTPUT_PITCH != 0u) { return vec2u(m * OUTPUT_PITCH + P.p1 + n, OUTPUT_PITCH); }
    // For wide W4/W8 the two layouts share one pipeline. Ordinary
    // weights use a 0/1 symmetry flag in p1. A joined projection has a
    // four-column aligned first boundary in the same slot.
    if ((PACKED_FORMAT & FORMAT_HORIZONTAL) == 0u || (MATRIX_WIDE && P.p1 <= 1u)) {
        return vec2<u32>(m * P.n + n, P.n);
    }
    let base = select(select(0u, P.p1, n >= P.p1), P.p3, n >= P.p3);
    let end = select(select(P.p1, P.p3, n >= P.p1), P.n, n >= P.p3);
    let stride = end - base;
    let first = (P.p1 * P.p4 + 63u) & ~63u;
    let second = ((P.p3 - P.p1) * P.p4 + 63u) & ~63u;
    let offset = select(0u, first, n >= P.p1) + select(0u, second, n >= P.p3);
    return vec2<u32>(offset + m * stride + (n - base), stride);
}

// Match the graph activation exactly, including its erf approximation.
// The pipeline constant eliminates all unused modes, including the common
// case with no activation. Zero is identity, other values are mode + 1.
fn linear_activation(x: f32) -> f32 {
    let act = (PACKED_FORMAT >> 16u) & 15u;
    if (act == 1u) { return x / (1.0 + exp(-x)); }
    if (act == 2u) {
        let z = x * 0.7071067811865476;
        let a = abs(z);
        let t = 1.0 / (1.0 + 0.3275911 * a);
        let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        let erf = select(-1.0, 1.0, z >= 0.0) * (1.0 - p * exp(-a * a));
        return 0.5 * x * (1.0 + erf);
    }
    if (act == 3u) {
        let c = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + tanh(c));
    }
    if (act == 4u) { return max(0.0, x); }
    return x;
}

// A group of independent low-rank corrections uses matching horizontal
// slices for both activations and outputs. Its residual coefficient is one
// because P.p4 contains the reserved row count for the padded slices.
fn accum_parts() -> bool {
    let mask = FORMAT_HORIZONTAL | FORMAT_ACCUMULATE;
    return (PACKED_FORMAT & mask) == mask;
}

// A projection can own the last use of its output's previous value.
// Fetch it before any dot product or barrier in a one-row reduction.
// The only lane allowed to fetch it is the lane that will write it.
fn previous_output(i: u32) -> f32 {
    if ((PACKED_FORMAT & (FORMAT_ACCUMULATE | FORMAT_MULTIPLY | FORMAT_LRQ)) != 0u) {
        return buf_out[i];
    }
    return 0.0;
}

fn finish_linear(i: u32, value: f32, previous: f32) {
    if (low_rank() || accum_parts()) {
        buf_out[i] = previous + value;
    } else if ((PACKED_FORMAT & FORMAT_ACCUMULATE) != 0u) {
        // Ordinary residual projections store alpha as f32 bits in P.p4.
        buf_out[i] = previous + bitcast<f32>(P.p4) * value;
    } else if ((PACKED_FORMAT & FORMAT_MULTIPLY) != 0u) {
        buf_out[i] = linear_activation(value) * previous;
    } else {
        buf_out[i] = linear_activation(value);
    }
}

fn store_linear(i: u32, value: f32) {
    finish_linear(i, value, previous_output(i));
}

// Vectorized group-quantized GEMV. Every lane consumes a packed
// word (two for W8) and reuses the same eight activations for four outputs.
// The two layouts have identical binding types. Only one declaration per
// binding is statically used by any entry point.
@group(0) @binding(1) var<storage, read_write> x_packed: array<vec4<u32>>;
var<workgroup> q_sums: array<vec4<f32>, 128>;

fn unpack_w4x4(q: u32) -> vec4<f32> {
    // OR the nibbles into the mantissa of 2^23 (ULP=1), then subtract
    // 2^23 + 8. This implements integer-to-float and centering exactly.
    let n = (vec4<u32>(q) >> vec4<u32>(0, 4, 8, 12)) & vec4<u32>(15u);
    return bitcast<vec4<f32>>(n | vec4<u32>(0x4b000000u)) - vec4<f32>(8388616.0);
}

fn unpack_w8x4(q: u32) -> vec4<f32> {
    let v = vec4<u32>(q) << vec4<u32>(24, 16, 8, 0);
    return vec4<f32>(bitcast<vec4<i32>>(v) >> vec4<u32>(24u));
}

struct X8 {
    lo: vec4<f32>,
    hi: vec4<f32>,
};

fn unpack_x8(p: vec4<u32>, i: u32, dt: u32) -> X8 {
    if (dt == KIRI_DT_I8) {
        let q = select(p.xy, p.zw, (i & 1u) != 0u);
        return X8(unpack_w8x4(q.x), unpack_w8x4(q.y));
    }
    return X8(unpack_16x4(p.xy, dt), unpack_16x4(p.zw, dt));
}

fn load_x8(i: u32, dt: u32) -> X8 {
    if (dt == KIRI_DT_F32) {
        return X8(bitcast<vec4<f32>>(x_packed[2u * i]),
                  bitcast<vec4<f32>>(x_packed[2u * i + 1u]));
    }
    return unpack_x8(x_packed[select(i, i >> 1u, dt == KIRI_DT_I8)], i, dt);
}

// As for the activation binding, only a single declaration is statically
// used in each entry point. Dense F16/BF16 weights stay in their raw format.
@group(0) @binding(2) var<storage, read> dense_weights: array<vec4<u32>>;

fn load_dense8(i: u32, dt: u32) -> X8 {
    if (dt == KIRI_DT_F32) {
        return X8(bitcast<vec4<f32>>(dense_weights[2u * i]),
                  bitcast<vec4<f32>>(dense_weights[2u * i + 1u]));
    }
    return unpack_x8(dense_weights[select(i, i >> 1u, dt == KIRI_DT_I8)], i, dt);
}

// The same decoder feeds vector and matrix products. A mode is constant
// per entry point, so unused weight formats disappear at pipeline creation.
fn packed_group_size(mode: u32, kw: u32) -> u32 {
    // Specialize power-of-two groups without fixing the input width.
    let words = (1u << ((PACKED_FORMAT >> 25u) & 31u)) >> 3u;
    if (words != 0u) { return words; }
    // For horizontal E8 the column boundaries occupy p1 and p3.
    // A sliced E8 projection stores its group width in p4 instead of p1.
    let blocks = select(select(P.p1, P.p4, OUTPUT_PITCH != 0u),
                        P.p2 >> 17u, (PACKED_FORMAT & FORMAT_HORIZONTAL) != 0u);
    let group = select(quant_group_size() >> 3u, blocks, mode == 0u);
    return select(group, kw, group == 0u);
}

fn packed_scale(mode: u32, i: u32, dt: u32) -> f32 {
    if (mode == 1u) { return 1.0; }
    let s = ld_c_scalar(i, dt);
    if (mode == 0u) {
        return s * select(0.25, E8_K2_I10_SCALE, P.p0 == 2u);
    }
    return clamp_scale(s, dt);
}

// K4 codes are eight base-4 digits. Recover all eight exact odd
// coordinates from a four-bit correction, instead of fetching a random
// eight-byte vector from a 512 KiB table. Each nibble c stores (u4+15)/2.
//
// The E8 closest point q2 has a common parity. With that parity fixed,
// each c lies in [4,11] except at most one coordinate adjusted by +/-8
// to satisfy the D8 parity constraint. The LUT supplies the common phase
// and the index of that possible adjustment.
fn e8_k4_nibbles(code: u32) -> u32 {
    let r = buf_d[code >> 3u] >> ((code & 7u) * 4u);
    // Spread d0..d6 into nibbles and form the consecutive differences
    // of x4/2. The first digit has coefficient 4, all others 2. Setting
    // bit 3 before subtraction prevents a borrow into the next nibble.
    var d = code & 0x3fffu;
    d = (d | (d << 8u)) & 0x00ff00ffu;
    d = (d | (d << 4u)) & 0x0f0f0f0fu;
    d = (d | (d << 2u)) & 0x33333333u;
    let pos = ((d & 0x03333330u) << 1u) | ((d & 1u) << 2u);
    let neg = (d >> 3u) & 0x06666666u;
    let diff = ((0x88888888u | pos) - neg) & 0x77777777u;
    let phase = ((r & 1u) << 2u) | (code >> 14u);
    let c = ((diff + phase * 0x11111111u) & 0x77777777u) + 0x44444444u;

    // sum(q2) is a multiple of four, so sum(c) == 4*d0 + 8*d7 (mod 16).
    // Sum the nibbles in byte lanes, then toggle bit 3 only on mismatch.
    let pairs = (c & 0x0f0f0f0fu) + ((c >> 4u) & 0x0f0f0f0fu);
    let sum = (pairs * 0x01010101u) >> 24u;
    let flip = (sum ^ (code << 2u) ^ (code >> 11u)) & 8u;
    return c ^ (flip << ((r << 1u) & 28u));
}

fn e8_k4_values(q: u32) -> vec4<f32> {
    let n = (vec4<u32>(q) >> vec4<u32>(0, 4, 8, 12)) & vec4<u32>(15u);
    return bitcast<vec4<f32>>((n * 2u) | vec4<u32>(0x4b000000u)) - vec4<f32>(8388623.0);
}

// #prepack-e8
// For K5, each coordinate is 4*t + 2*p - 15. For K6 replace
// 15 by 31. The digits and even q2 pair sums in e8_decode_u4
// give the same residue modulo four throughout a code and a sum
// divisible by eight. Thus the eight 3- or 4-bit t values have
// even total parity. Use the last value's low bit to store p.
fn unpack_e8_row(code: u32, width: u32) -> X8 {
    let high = 7u * width;
    let parity = (code >> high) & 1u;
    let mask = select(0x11111111u, 0x00249249u, width == 3u);
    let q = code ^ ((countOneBits(code & mask) & 1u) << high);
    let shifts = vec4<u32>(0, 1, 2, 3) * width;
    let low = (1u << width) - 1u;
    let a = (vec4<u32>(q << 2u) >> shifts) & vec4<u32>(low << 2u);
    let b = (vec4<u32>(q >> (4u * width - 2u)) >> shifts) & vec4<u32>(low << 2u);
    let bias = vec4<u32>(0x4b000000u | (parity << 1u));
    let center = vec4<f32>(8388608.0 + f32(2u * low + 1u));
    return X8(bitcast<vec4<f32>>(a | bias) - center, bitcast<vec4<f32>>(b | bias) - center);
}

fn asymmetric() -> bool {
    if (PACKED_FORMAT == 255u) {
        return P.p1 == 0u && (P.p2 & 131072u) != 0u;
    }
    return (PACKED_FORMAT & FORMAT_ASYMMETRIC) != 0u;
}

fn packed_weight8(mode: u32, n: u32, j: u32, kw: u32, scale_idx: u32) -> X8 {
    if (mode == 0u) {
        let decoder = (PACKED_FORMAT >> 12u) & 15u;
        // Repacked K5 uses 24-bit units, like the original K6 codes.
        if (decoder == 5u) { return unpack_e8_row(unpack_e8_code(0u, n * kw + j, 6u, false), 3u); }
        if (decoder == 6u) { return unpack_e8_row(buf_b[n * kw + j], 4u); }
        let level = select(P.p0, decoder & 7u, decoder != 0u);
        let row_bytes = select(P.p3, P.p4, from_fwht());
        let stride = select(row_bytes, (kw * level + 1u) >> 1u, (PACKED_FORMAT & FORMAT_HORIZONTAL) != 0u);
        let code = unpack_e8_code(n * stride, j, level, false);
        // #region full-only
        if ((decoder & 8u) != 0u) {
            let u = e8_decode_u4(code, level);
            return X8(vec4<f32>(vec4<i32>(u[0], u[1], u[2], u[3])),
                      vec4<f32>(vec4<i32>(u[4], u[5], u[6], u[7])));
        }
        // #endregion full-only
        if (decoder == 3u) {
            let q = buf_d[code];
            return X8(unpack_w4x4(q), unpack_w4x4(q >> 16u));
        }
        if (decoder == 4u) {
            let q = e8_k4_nibbles(code);
            return X8(e8_k4_values(q), e8_k4_values(q >> 16u));
        }
        return X8(unpack_w8x4(buf_d[2u * code]), unpack_w8x4(buf_d[2u * code + 1u]));
    }
    return dequant8(quant_words8(mode, n, j, kw), scale_idx);
}

struct QuantWords8 {
    lo: u32,
    hi: u32,
    w4: bool,
}

fn quant_words8(mode: u32, n: u32, j: u32, kw: u32) -> QuantWords8 {
    let i = n * kw + j;
    if (mode == 4u) {
        // A mixed projection appends native W8 rows to the W4 matrix.
        // P.p1 is the first column boundary, and each W8 row occupies
        // twice as many words. The scale and output layouts are unchanged.
        if ((PACKED_FORMAT & FORMAT_MIXED) != 0u && n >= P.p1) {
            let v = (2u * n - P.p1) * kw + 2u * j;
            return QuantWords8(buf_b[v], buf_b[v + 1u], false);
        }
        let q = buf_b[i];
        return QuantWords8(q, q >> 16u, true);
    }
    return QuantWords8(buf_b[i * 2u], buf_b[i * 2u + 1u], false);
}

fn signed8(q: QuantWords8) -> X8 {
    if (q.w4) { return X8(unpack_w4x4(q.lo), unpack_w4x4(q.hi)); }
    return X8(unpack_w8x4(q.lo), unpack_w8x4(q.hi));
}

fn dequant8(q: QuantWords8, scale_idx: u32) -> X8 {
    let w = signed8(q);
    if (asymmetric()) {
        // Recover the raw nibble before subtracting an arbitrary zero point.
        let z = vec4<f32>(ld_d_scalar(scale_idx, (linear_flags() >> 8u) & 15u));
        let bias = vec4<f32>(select(0.0, 8.0, q.w4));
        return X8((w.lo + bias) - z, (w.hi + bias) - z);
    }
    return w;
}

fn dot8(x: X8, w: X8) -> f32 {
    return dot(x.lo, w.lo) + dot(x.hi, w.hi);
}

// For small GEMV dispatches a projection can consume the input to an
// RMS normalization directly. Multiply by gamma (in the unused zero-point
// binding) during the dot products, and apply the row's inverse RMS once
// per output before bias or activation. Bind only symmetric projections.
override PRE_RMS_EPS: f32 = -1.0;

@group(0) @binding(4) var<storage, read> rms_gamma: array<vec4<f32>>;

fn gemv_scales(mode: u32, s: vec4<u32>, dt: u32) -> vec4<f32> {
    return vec4<f32>(packed_scale(mode, s.x, dt), packed_scale(mode, s.y, dt),
                     packed_scale(mode, s.z, dt), packed_scale(mode, s.w, dt));
}

// F32 inputs and symmetric weights allow two vector reads per lane for
// both x and gamma. Keep a distinct entry point so binding 4 is never
// referenced simultaneously by the scalar zero-point and vector readers.
fn rms_gemv(id: vec3<u32>, grid: vec3<u32>, tid: u32, mode: u32) {
    let partial = (PACKED_FORMAT & FORMAT_PARTIAL) != 0u;
    let tiles = (P.n + 3u) >> 2u;
    let tile = logical_tile(id, grid, tiles);
    if (tile.x >= tiles || tile.y >= P.m) { return; }
    let n = tile.x * 4u;
    var cols = packed_columns(n);
    if (partial) { cols = min(cols, vec4<u32>(P.n - 1u)); }
    let kw = P.k >> 3u;
    let group_words = packed_group_size(mode, kw);
    let ng = 1u + (kw - 1u) / group_words;
    let s_dt = (packed_format() >> 4u) & 15u;
    var acc = vec4<f32>(0.0);
    var norm = 0.0;
    for (var j = tid; j < kw; j += 128u) {
        let row = load_x8(tile.y * kw + j, KIRI_DT_F32);
        norm += dot8(row, row);
        let x = X8(row.lo * rms_gamma[j * 2u], row.hi * rms_gamma[j * 2u + 1u]);
        let sc = gemv_scales(mode, cols * ng + vec4<u32>(j / group_words), s_dt);
        let v = vec4<f32>(dot8(x, signed8(quant_words8(mode, cols.x, j, kw))),
                          dot8(x, signed8(quant_words8(mode, cols.y, j, kw))),
                          dot8(x, signed8(quant_words8(mode, cols.z, j, kw))),
                          dot8(x, signed8(quant_words8(mode, cols.w, j, kw))));
        acc = fma(v, sc, acc);
    }
    reduce_vector(tile.y, n, tid, 128u, cols, acc, partial, norm);
}

// A batch concatenates independent projections of the same width. Each
// four-column tile stays in a single projection. Outputs remain contiguous.
fn activation_row(m: u32, n: u32) -> u32 {
    if ((PACKED_FORMAT & FORMAT_BATCHED) != 0u) { return n / P.p4; }
    return m;
}

fn packed_gemv(id: vec3<u32>, grid: vec3<u32>, tid: u32, mode: u32, lanes: u32) {
    let tile_n = 4u * (128u / lanes);
    let partial = PACKED_FORMAT == 255u || (PACKED_FORMAT & FORMAT_PARTIAL) != 0u;
    let tiles = select(P.n / tile_n, (P.n + tile_n - 1u) / tile_n, partial);
    let tile = logical_tile(id, grid, tiles);
    if (tile.x >= tiles || tile.y >= P.m) { return; }
    let n = tile.x * tile_n + (tid / lanes) * 4u;
    let lane = tid % lanes;
    // Keep every lane active through both barriers. Only the final
    // stores are predicated, and no invalid weight or bias row is read.
    var cols = packed_columns(n);
    if (partial) { cols = min(cols, vec4<u32>(P.n - 1u)); }
    let kw = P.k >> 3u;
    let group_words = packed_group_size(mode, kw);
    let ng = 1u + (kw - 1u) / group_words;
    let s_dt = (packed_format() >> 4u) & 15u;
    var acc = vec4<f32>(0.0);
    let row = activation_row(tile.y, n);
    for (var j = lane; j < kw; j += lanes) {
        let x = load_x8(row * kw + j, packed_format() & 15u);
        let s = cols * ng + vec4<u32>(j / group_words);
        let sc = gemv_scales(mode, s, s_dt);
        let v = vec4<f32>(dot8(x, packed_weight8(mode, cols.x, j, kw, s.x)),
                          dot8(x, packed_weight8(mode, cols.y, j, kw, s.y)),
                          dot8(x, packed_weight8(mode, cols.z, j, kw, s.z)),
                          dot8(x, packed_weight8(mode, cols.w, j, kw, s.w)));
        acc = fma(v, sc, acc);
    }
    reduce_vector(tile.y, n, tid, lanes, cols, acc, partial, 0.0);
}

fn reduce_vector(m: u32, n: u32, tid: u32, lanes: u32, cols: vec4<u32>, value: vec4<f32>,
                 partial: bool, norm: f32) {
    let lane = tid % lanes;
    var acc = value;
    // The first eight lanes reduce columns, then lane zero reduces lanes.
    var ss = norm;
    if (PRE_RMS_EPS >= 0.0) { wg_sum4[tid] = ss; }
    q_sums[tid] = acc;
    workgroupBarrier();
    if (lane < 8u) {
        for (var i = 8u; i < lanes; i += 8u) {
            acc += q_sums[tid + i];
        }
        if (PRE_RMS_EPS >= 0.0) {
            for (var i = 8u; i < lanes; i += 8u) { ss += wg_sum4[tid + i]; }
            wg_sum4[tid] = ss;
        }
        q_sums[tid] = acc;
    }
    workgroupBarrier();
    if (lane == 0u && (!partial || n < P.n)) {
        for (var i = 1u; i < 8u; i++) {
            acc += q_sums[tid + i];
        }
        if (PRE_RMS_EPS >= 0.0) {
            for (var i = 1u; i < 8u; i++) { ss += wg_sum4[tid + i]; }
            let inv = inverseSqrt(PRE_RMS_EPS + ss / f32(P.k));
            acc *= inv;
        }
        store_vector(m, n, cols, acc, partial);
    }
}

fn store_vector(m: u32, n: u32, cols: vec4<u32>, value: vec4<f32>, partial: bool) {
    var acc = value;
    if ((linear_flags() & 65536u) != 0u) {
        let b_dt = (linear_flags() >> 12u) & 15u;
        acc += vec4<f32>(ld_e_scalar(cols.x, b_dt), ld_e_scalar(cols.y, b_dt),
                         ld_e_scalar(cols.z, b_dt), ld_e_scalar(cols.w, b_dt));
    }
    if ((PACKED_FORMAT & FORMAT_SWIGLU) != 0u) {
        let y = (acc.xy / (vec2<f32>(1.0) + exp(-acc.xy))) * acc.zw;
        let out = m * (P.n >> 1u) + cols.x;
        buf_out[out] = y.x;
        buf_out[out + 1u] = y.y;
        return;
    }
    let out = packed_output(m, n).x;
    store_linear(out, acc.x);
    if (!partial || n + 1u < P.n) { store_linear(out + 1u, acc.y); }
    if (!partial || n + 2u < P.n) { store_linear(out + 2u, acc.z); }
    if (!partial || n + 3u < P.n) { store_linear(out + 3u, acc.w); }
}

@compute @workgroup_size(128)
fn w4_rms(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
           @builtin(local_invocation_index) tid: u32) {
    rms_gemv(id, grid, tid, 4u);
}

@compute @workgroup_size(128)
fn w4_gemv(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
           @builtin(local_invocation_index) tid: u32) {
    packed_gemv(id, grid, tid, 4u, 128u);
}

@compute @workgroup_size(128)
fn w4_gemv_wide(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
                @builtin(local_invocation_index) tid: u32) {
    packed_gemv(id, grid, tid, 4u, 32u);
}

@compute @workgroup_size(128)
fn w8_rms(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
           @builtin(local_invocation_index) tid: u32) {
    rms_gemv(id, grid, tid, 8u);
}

@compute @workgroup_size(128)
fn w8_gemv(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
           @builtin(local_invocation_index) tid: u32) {
    packed_gemv(id, grid, tid, 8u, 128u);
}

@compute @workgroup_size(128)
fn w8_gemv_wide(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
                @builtin(local_invocation_index) tid: u32) {
    packed_gemv(id, grid, tid, 8u, 32u);
}

@compute @workgroup_size(128)
fn e8_gemv(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
           @builtin(local_invocation_index) tid: u32) {
    packed_gemv(id, grid, tid, 0u, 128u);
}

// Small output matrices need more independent workgroups than the tiled
// kernels provide. This variant also handles arbitrary output widths.
fn packed_row(id: vec3<u32>, grid: vec3<u32>, tid: u32, mode: u32) {
    let tile = logical_tile(id, grid, P.n);
    let n = tile.x;
    let m = tile.y;
    if (n >= P.n || m >= P.m) { return; }
    var previous = 0.0;
    if (tid == 0u) { previous = previous_output(packed_output(m, n).x); }
    let kw = P.k >> 3u;
    let group_words = packed_group_size(mode, kw);
    let ng = 1u + (kw - 1u) / group_words;
    let s_dt = (packed_format() >> 4u) & 15u;
    var v = 0.0;
    let row = activation_row(m, n);
    for (var j = tid; j < kw; j += 128u) {
        let x = load_x8(row * kw + j, packed_format() & 15u);
        let index = n * ng + j / group_words;
        let scale = packed_scale(mode, index, s_dt);
        let w = packed_weight8(mode, n, j, kw, index);
        v = fma(dot8(x, w), scale, v);
    }
    reduce_row(m, n, tid, 128u, v, previous);
}

fn reduce_row(m: u32, n: u32, tid: u32, lanes: u32, acc: f32, previous: f32) {
    let lane = tid % lanes;
    var v = acc;
    wg_sum4[tid] = v;
    workgroupBarrier();
    if (lane < 8u) {
        for (var i = 8u; i < lanes; i += 8u) { v += wg_sum4[tid + i]; }
        wg_sum4[tid] = v;
    }
    workgroupBarrier();
    if (lane == 0u && n < P.n) {
        for (var i = 1u; i < 8u; i++) { v += wg_sum4[tid + i]; }
        if ((linear_flags() & 65536u) != 0u) {
            v += ld_e_scalar(n, (linear_flags() >> 12u) & 15u);
        }
        finish_linear(packed_output(m, n).x, v, previous);
    }
}

// Dynamic row counts can cross the one-column/four-column threshold
// without compiling another pipeline. The launcher supplies a matching
// grid, with complete four-column tiles on the packed branch.
@compute @workgroup_size(128)
fn w4_row(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
             @builtin(local_invocation_index) tid: u32) {
    if (P.m * P.n >= 2048u) {
        packed_gemv(id, grid, tid, 4u, 128u);
    } else {
        packed_row(id, grid, tid, 4u);
    }
}

@compute @workgroup_size(128)
fn w8_row(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
          @builtin(local_invocation_index) tid: u32) {
    if (P.m * P.n >= 2048u) {
        packed_gemv(id, grid, tid, 8u, 128u);
    } else {
        packed_row(id, grid, tid, 8u);
    }
}

@compute @workgroup_size(128)
fn e8_row(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
          @builtin(local_invocation_index) tid: u32) {
    packed_row(id, grid, tid, 0u);
}

// One short quantization group per row is common in low-rank updates.
// Specialize only those reductions. All other layouts use the uniform.
override SHORT_K: u32 = 0u;

fn short_width() -> u32 {
    return select(P.k, SHORT_K, SHORT_K != 0u);
}

// Aligned short reductions load four activations at once. Fall back to
// individual elements for unaligned groups, odd strides or padded weights.
fn unpack_16x4(a: vec2<u32>, dt: u32) -> vec4<f32> {
    if (dt == KIRI_DT_F16) {
        return vec4<f32>(unpack2x16float(a.x), unpack2x16float(a.y));
    }
    let lo = bitcast<vec2<f32>>(a << vec2<u32>(16u));
    let hi = bitcast<vec2<f32>>(a & vec2<u32>(0xffff0000u));
    return vec4<f32>(lo.x, hi.x, lo.y, hi.y);
}

fn load_a4(i: u32, dt: u32) -> vec4<f32> {
    if (dt == KIRI_DT_F32) {
        return vec4<f32>(bitcast<f32>(buf_a[i]), bitcast<f32>(buf_a[i + 1u]),
                         bitcast<f32>(buf_a[i + 2u]), bitcast<f32>(buf_a[i + 3u]));
    }
    if (dt == KIRI_DT_I8) { return unpack_w8x4(buf_a[i >> 2u]); }
    return unpack_16x4(vec2<u32>(buf_a[i >> 1u], buf_a[(i >> 1u) + 1u]), dt);
}

fn load_b4(i: u32, dt: u32) -> vec4<f32> {
    if (dt == KIRI_DT_F32) {
        return vec4<f32>(bitcast<f32>(buf_b[i]), bitcast<f32>(buf_b[i + 1u]),
                         bitcast<f32>(buf_b[i + 2u]), bitcast<f32>(buf_b[i + 3u]));
    }
    if (dt == KIRI_DT_I8) { return unpack_w8x4(buf_b[i >> 2u]); }
    return unpack_16x4(vec2<u32>(buf_b[i >> 1u], buf_b[(i >> 1u) + 1u]), dt);
}

fn short_input(m: u32, n: u32) -> u32 {
    let k = short_width();
    var x = m * k;
    if (accum_parts()) {
        let arm = u32(n >= P.p1) + u32(n >= P.p3);
        x += arm * ((P.p4 * k + 63u) & ~63u);
    }
    return x;
}

fn short_weight4(i: u32, mode: u32, dt: u32, z: f32) -> vec4<f32> {
    if (mode == KIRI_U_MODE_W4) {
        let q = unpack_w4x4(buf_b[i >> 3u] >> ((i & 4u) * 4u));
        return (q + vec4<f32>(8.0)) - vec4<f32>(z);
    }
    if (mode == KIRI_U_MODE_W8) {
        return unpack_w8x4(buf_b[i >> 2u]) - vec4<f32>(z);
    }
    return load_b4(i, dt);
}

fn short_dot(m: u32, n: u32, x_dt: u32, mode: u32, w_dt: u32,
             begin: u32, end: u32, z: f32, stride: u32) -> f32 {
    let k = short_width();
    let x = short_input(m, n);
    let w = n * k;
    var acc = 0.0;
    if (((begin | end | k) & 3u) == 0u && (mode != KIRI_U_MODE_W4 || stride * 2u == k)) {
        for (var j = begin; j < end; j += 4u) {
            let q = short_weight4(w + j, mode, w_dt, z);
            acc += dot(q, load_a4(x + j, x_dt));
        }
        return acc;
    }
    for (var j = begin; j < end; j++) {
        var q: f32;
        if (mode == KIRI_U_MODE_W4) {
            let b = ld_b_u8(n * stride + (j >> 1u));
            q = f32((b >> ((j & 1u) * 4u)) & 15u) - z;
        } else if (mode == KIRI_U_MODE_W8) {
            q = f32(ld_b_i8(w + j)) - z;
        } else {
            q = ld_b_scalar(w + j, w_dt);
        }
        acc = fma(ld_a_scalar(x + j, x_dt), q, acc);
    }
    return acc;
}

// Small ranks use one invocation per output. Hoist each scale and
// zero point out of the inner loop, including partial last groups.
fn short_quant(m: u32, n: u32, mode: u32, format: u32, stride: u32, g: u32,
               has_zeros: bool, z_dt: u32) -> f32 {
    let k = short_width();
    let x_dt = format & 15u;
    let s_dt = (format >> 4u) & 15u;
    let ng = (k + g - 1u) / g;
    var y = 0.0;
    for (var group = 0u; group < ng; group++) {
        let index = n * ng + group;
        let s = clamp_scale(ld_c_scalar(index, s_dt), s_dt);
        var z = select(0.0, 8.0, mode == KIRI_U_MODE_W4);
        if (has_zeros) { z = ld_d_scalar(index, z_dt); }
        let v = short_dot(m, n, x_dt, mode, 0u, group * g, min(k, (group + 1u) * g), z, stride);
        y = fma(v, s, y);
    }
    return y;
}

fn finish_short(n: u32, out: u32, value: f32, previous: f32) {
    let flags = linear_flags();
    var y = value;
    if ((flags & 65536u) != 0u) {
        y += ld_e_scalar(n, (flags >> 12u) & 15u);
    }
    finish_linear(out, y, previous);
}

// A full aligned quantization group with F32 input can read each four
// activations as a vector. Use a separate entry point so the scalar and
// vector declarations of binding 1 are never used together.
fn short_vector(id: vec3<u32>, grid: vec3<u32>, tid: u32, w4: bool) {
    let tile = logical_tile(id, grid, (P.n + 63u) / 64u);
    let n = tile.x * 64u + tid;
    let m = tile.y;
    if (n >= P.n || m >= P.m) { return; }
    let out = packed_output(m, n).x;
    let previous = previous_output(out);
    let mode = select(KIRI_U_MODE_W8, KIRI_U_MODE_W4, w4);
    let s_dt = (packed_format() >> 4u) & 15u;
    let scale = clamp_scale(ld_c_scalar(n, s_dt), s_dt);
    var z = select(0.0, 8.0, w4);
    if (asymmetric()) { z = ld_d_scalar(n, (linear_flags() >> 8u) & 15u); }
    let x = short_input(m, n) >> 2u;
    var v = 0.0;
    for (var j = 0u; j < (SHORT_K >> 2u); j++) {
        let q = short_weight4(n * SHORT_K + 4u * j, mode, 0u, z);
        v += dot(q, bitcast<vec4<f32>>(x_packed[x + j]));
    }
    finish_short(n, out, v * scale, previous);
}

@compute @workgroup_size(64)
fn w4_short_vector(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
                   @builtin(local_invocation_index) tid: u32) {
    short_vector(id, grid, tid, true);
}

@compute @workgroup_size(64)
fn w8_short_vector(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
                   @builtin(local_invocation_index) tid: u32) {
    short_vector(id, grid, tid, false);
}

fn quant_short_k(id: vec3<u32>, grid: vec3<u32>, tid: u32, w4: bool) {
    let tile = logical_tile(id, grid, (P.n + 63u) / 64u);
    let n = tile.x * 64u + tid;
    let m = tile.y;
    if (n >= P.n || m >= P.m) { return; }
    let out = packed_output(m, n).x;
    let previous = previous_output(out);
    let mode = select(KIRI_U_MODE_W8, KIRI_U_MODE_W4, w4);
    let stride = (short_width() + 1u) >> 1u;
    let flags = linear_flags();
    let g = select(quant_group_size(), SHORT_K, SHORT_K != 0u);
    let y = short_quant(m, n, mode, packed_format(), stride, g,
                        asymmetric(), (flags >> 8u) & 15u);
    finish_short(n, out, y, previous);
}

@compute @workgroup_size(64)
fn w4_short_k(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
              @builtin(local_invocation_index) tid: u32) {
    quant_short_k(id, grid, tid, true);
}

@compute @workgroup_size(64)
fn w8_short_k(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
              @builtin(local_invocation_index) tid: u32) {
    quant_short_k(id, grid, tid, false);
}

// Batched packed GEMM. For small M (e.g. a streaming encoder chunk), a
// 32x32 tile launches too few workgroups to hide the LUT and memory latency.
// Instead use 8 to 64 lanes along K and a 4x4 register tile per lane. No
// subgroup size assumptions or optional features are needed.
override MATRIX_LANES: u32 = 32u;
var<workgroup> mm_sums: array<vec4<f32>, 512>;

struct MatrixRows {
    x0: X8, x1: X8, x2: X8, x3: X8,
};

fn matrix_rows(m: u32, j: u32, kw: u32, dt: u32) -> MatrixRows {
    return MatrixRows(
        load_x8(m * kw + j, dt),
        load_x8(min(m + 1u, P.m - 1u) * kw + j, dt),
        load_x8(min(m + 2u, P.m - 1u) * kw + j, dt),
        load_x8(min(m + 3u, P.m - 1u) * kw + j, dt));
}

fn matrix_dot(x: MatrixRows, w: X8) -> vec4<f32> {
    return vec4<f32>(dot8(x.x0, w), dot8(x.x1, w), dot8(x.x2, w), dot8(x.x3, w));
}

fn matrix_madd(acc: vec4<f32>, x: MatrixRows, mode: u32, n: u32, j: u32, kw: u32, ng: u32, group_id: u32, dt: u32) -> vec4<f32> {
    let index = n * ng + group_id;
    let scale = packed_scale(mode, index, dt);
    let w = packed_weight8(mode, n, j, kw, index);
    return fma(matrix_dot(x, w), vec4<f32>(scale), acc);
}

fn matrix_result(i: u32, column: u32) -> vec4<f32> {
    var v = mm_sums[i] + mm_sums[i + 1u] + mm_sums[i + 2u] + mm_sums[i + 3u]
          + mm_sums[i + 4u] + mm_sums[i + 5u] + mm_sums[i + 6u] + mm_sums[i + 7u];
    if ((linear_flags() & 65536u) != 0u) {
        v += vec4<f32>(ld_e_scalar(column, (linear_flags() >> 12u) & 15u));
    }
    return v;
}

// Interleave two E8 blocks to overlap the LUT fetches and unpacking.
// Each dot still accumulates in the original order. The wider loop is
// enabled only for full pairs of 64-lane, eight-value blocks.
override E8_PAIRED: bool = false;

struct TileValues {
    c0: vec4<f32>, c1: vec4<f32>, c2: vec4<f32>, c3: vec4<f32>,
};

// Wide tiles reuse one four-row input for three groups of four
// output columns. The groups reduce in turn to reuse the same 8 KiB.
override MATRIX_WIDE: bool = false;

fn matrix_block(v: TileValues, x: MatrixRows, mode: u32, n: u32, j: u32,
                kw: u32, ng: u32, group: u32, dt: u32) -> TileValues {
    let cols = min(packed_columns(n), vec4<u32>(P.n - 1u));
    return TileValues(matrix_madd(v.c0, x, mode, cols.x, j, kw, ng, group, dt),
                      matrix_madd(v.c1, x, mode, cols.y, j, kw, ng, group, dt),
                      matrix_madd(v.c2, x, mode, cols.z, j, kw, ng, group, dt),
                      matrix_madd(v.c3, x, mode, cols.w, j, kw, ng, group, dt));
}

fn packed_gemm(id: vec3<u32>, grid: vec3<u32>, tid: u32, mode: u32, lanes: u32) {
    let nr = select(4u, 12u, MATRIX_WIDE);
    let width = nr * (128u / lanes);
    let tiles = (P.n + width - 1u) / width;
    let tile = logical_tile(id, grid, tiles);
    let m = 4u * tile.y;
    if (tile.x >= tiles || m >= P.m) { return; }
    let n = width * tile.x + (tid / lanes) * nr;
    let lane = tid % lanes;
    let kw = P.k >> 3u;
    let group = packed_group_size(mode, kw);
    let ng = 1u + (kw - 1u) / group;
    let x_dt = packed_format() & 15u;
    let s_dt = (packed_format() >> 4u) & 15u;
    var a: TileValues;
    var b: TileValues;
    var c: TileValues;
    for (var j = lane; j < kw; j += select(lanes, 2u * lanes, E8_PAIRED)) {
        let x = matrix_rows(m, j, kw, x_dt);
        a = matrix_block(a, x, mode, n, j, kw, ng, j / group, s_dt);
        if (MATRIX_WIDE) {
            b = matrix_block(b, x, mode, n + 4u, j, kw, ng, j / group, s_dt);
            c = matrix_block(c, x, mode, n + 8u, j, kw, ng, j / group, s_dt);
        } else if (E8_PAIRED) {
            let k = j + lanes;
            a = matrix_block(a, matrix_rows(m, k, kw, x_dt), mode, n, k, kw, ng, k / group, s_dt);
        }
    }
    reduce_matrix(m, n, tid, lanes, a);
    if (MATRIX_WIDE) {
        workgroupBarrier();
        reduce_matrix(m, n + 4u, tid, lanes, b);
        workgroupBarrier();
        reduce_matrix(m, n + 8u, tid, lanes, c);
    }
}

fn reduce_matrix(m: u32, n: u32, tid: u32, lanes: u32, sums: TileValues) {
    let lane = tid % lanes;
    mm_sums[tid] = sums.c0;
    mm_sums[tid + 128u] = sums.c1;
    mm_sums[tid + 256u] = sums.c2;
    mm_sums[tid + 384u] = sums.c3;
    workgroupBarrier();
    // Leave eight terms per column for matrix_result. With only eight
    // lanes the register tile already has this layout. Sixteen lanes each
    // fold two columns, wider groups fold one column per active lane.
    if (lanes == 16u) {
        let i = tid - lane + (lane >> 3u) * 128u + (lane & 7u);
        mm_sums[i] += mm_sums[i + 8u];
        mm_sums[i + 256u] += mm_sums[i + 264u];
    } else if (lanes >= 32u && lane < 32u) {
        let i = tid - lane + (lane >> 3u) * 128u + (lane & 7u);
        var v = mm_sums[i] + mm_sums[i + 8u] + mm_sums[i + 16u] + mm_sums[i + 24u];
        if (lanes == 64u) {
            v += mm_sums[i + 32u] + mm_sums[i + 40u] + mm_sums[i + 48u] + mm_sums[i + 56u];
        }
        mm_sums[i] = v;
    }
    if (lanes > 8u) { workgroupBarrier(); }
    let swiglu = (PACKED_FORMAT & FORMAT_SWIGLU) != 0u;
    if (lane < select(4u, 2u, swiglu) && n + lane < P.n) {
        let i = tid - lane + lane * 128u;
        let column = packed_columns(n).x + lane;
        var v = matrix_result(i, column);
        var y = packed_output(m, column);
        if (swiglu) {
            let width_out = P.n >> 1u;
            let gate = matrix_result(i + 256u, column + width_out);
            v = (v / (vec4<f32>(1.0) + exp(-v))) * gate;
            y = vec2<u32>(m * width_out + column, width_out);
        }
        store_linear(y.x, v.x);
        if (m + 1u < P.m) { store_linear(y.x + y.y, v.y); }
        if (m + 2u < P.m) { store_linear(y.x + y.y * 2u, v.z); }
        if (m + 3u < P.m) { store_linear(y.x + y.y * 3u, v.w); }
    }
}

@compute @workgroup_size(128)
fn w4_gemm(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
           @builtin(local_invocation_index) tid: u32) {
    packed_gemm(id, grid, tid, 4u, MATRIX_LANES);
}

@compute @workgroup_size(128)
fn w8_gemm(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
           @builtin(local_invocation_index) tid: u32) {
    packed_gemm(id, grid, tid, 8u, MATRIX_LANES);
}

@compute @workgroup_size(128)
fn e8_gemm(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
           @builtin(local_invocation_index) tid: u32) {
    packed_gemm(id, grid, tid, 0u, MATRIX_LANES);
}

// Fallback for arbitrary packing and group boundaries. All
// lanes contribute to one output column and up to four input rows.
fn store_four_rows(sum: vec4<f32>, tid: u32, m: u32, n: u32) {
    var acc = sum;
    q_sums[tid] = acc;
    workgroupBarrier();
    if (tid < 8u) {
        for (var i = 8u; i < 64u; i += 8u) { acc += q_sums[tid + i]; }
        q_sums[tid] = acc;
    }
    workgroupBarrier();
    if (tid == 0u) {
        for (var i = 1u; i < 8u; i++) { acc += q_sums[i]; }
        if ((linear_flags() & 65536u) != 0u) {
            acc += vec4<f32>(ld_e_scalar(n, (linear_flags() >> 12u) & 15u));
        }
        let y = packed_output(m, n);
        store_linear(y.x, acc.x);
        if (m + 1u < P.m) { store_linear(y.x + y.y, acc.y); }
        if (m + 2u < P.m) { store_linear(y.x + y.y * 2u, acc.z); }
        if (m + 3u < P.m) { store_linear(y.x + y.y * 3u, acc.w); }
    }
}

fn scalar_quantized(id: vec3<u32>, grid: vec3<u32>, tid: u32, w4: bool) {
    let tile = logical_tile(id, grid, P.n);
    let n = tile.x;
    let m = tile.y * 4u;
    if (n >= P.n || m >= P.m) { return; }
    let g = quant_group_size();
    let ng = 1u + (P.k - 1u) / g;
    let x_dt = packed_format() & 15u;
    let s_dt = (packed_format() >> 4u) & 15u;
    let x = m * P.k;
    let asym = asymmetric();
    var acc = vec4<f32>(0.0);
    // Follow only groups that contain this lane's next packed value.
    // Small groups no longer serialize all lanes through every group.
    for (var k = tid; k < P.k;) {
        let group_id = k / g;
        let i = n * ng + group_id;
        let s = clamp_scale(ld_c_scalar(i, s_dt), s_dt);
        var z = select(0.0, 8.0, w4);
        if (asym) { z = ld_d_scalar(i, (linear_flags() >> 8u) & 15u); }
        var v = vec4<f32>(0.0);
        let end = min(P.k, (group_id + 1u) * g);
        for (; k < end; k += 64u) {
            var q: f32;
            if (w4) {
                let b = ld_b_u8(n * select(P.p3, P.p4, low_rank()) + (k >> 1u));
                q = f32((b >> ((k & 1u) * 4u)) & 15u);
            } else {
                q = f32(ld_b_i8(n * P.k + k));
            }
            let w = q - z;
            v.x = fma(ld_a_scalar(x + k, x_dt), w, v.x);
            if (m + 1u < P.m) { v.y = fma(ld_a_scalar(x + P.k + k, x_dt), w, v.y); }
            if (m + 2u < P.m) { v.z = fma(ld_a_scalar(x + 2u * P.k + k, x_dt), w, v.z); }
            if (m + 3u < P.m) { v.w = fma(ld_a_scalar(x + 3u * P.k + k, x_dt), w, v.w); }
        }
        acc = fma(v, vec4<f32>(s), acc);
    }
    store_four_rows(acc, tid, m, n);
}

@compute @workgroup_size(64)
fn w4_linear(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
             @builtin(local_invocation_index) tid: u32) {
    scalar_quantized(id, grid, tid, true);
}

@compute @workgroup_size(64)
fn w8_linear(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
             @builtin(local_invocation_index) tid: u32) {
    scalar_quantized(id, grid, tid, false);
}

// #region full-only
// ---------------------------------------------------------------------------
// 3. Arbitrary E8 input alignment, partial last blocks and explicit
//    uniform buffers. Reuse the four-row reduction for either decoder.
// ---------------------------------------------------------------------------
fn partial_x8(offset: u32, count: u32, dt: u32) -> X8 {
    if (count >= 8u) {
        return X8(vec4<f32>(ld_a_scalar(offset, dt), ld_a_scalar(offset + 1u, dt),
                           ld_a_scalar(offset + 2u, dt), ld_a_scalar(offset + 3u, dt)),
                  vec4<f32>(ld_a_scalar(offset + 4u, dt), ld_a_scalar(offset + 5u, dt),
                           ld_a_scalar(offset + 6u, dt), ld_a_scalar(offset + 7u, dt)));
    }
    var x = X8(vec4<f32>(0.0), vec4<f32>(0.0));
    x.lo.x = ld_a_scalar(offset, dt);
    if (count >= 2u) { x.lo.y = ld_a_scalar(offset + 1u, dt); }
    if (count >= 3u) { x.lo.z = ld_a_scalar(offset + 2u, dt); }
    if (count >= 4u) { x.lo.w = ld_a_scalar(offset + 3u, dt); }
    if (count >= 5u) { x.hi.x = ld_a_scalar(offset + 4u, dt); }
    if (count >= 6u) { x.hi.y = ld_a_scalar(offset + 5u, dt); }
    if (count >= 7u) { x.hi.z = ld_a_scalar(offset + 6u, dt); }
    return x;
}

fn scalar_x8(offset: u32, k: u32, dt: u32) -> X8 {
    return partial_x8(offset, P.k - k, dt);
}

fn e8_tail(id: vec3<u32>, grid: vec3<u32>, tid: u32, lut: bool) {
    let tile = logical_tile(id, grid, P.n);
    let n = tile.x;
    let m = tile.y * 4u;
    if (n >= P.n || m >= P.m) { return; }
    let blocks = (P.k + 7u) >> 3u;
    let group = packed_group_size(0u, blocks);
    let ng = 1u + (blocks - 1u) / group;
    let x_dt = packed_format() & 15u;
    let s_dt = (packed_format() >> 4u) & 15u;
    var acc = vec4<f32>(0.0);
    for (var b = tid; b < blocks; b += 64u) {
        let si = n * ng + b / group;
        let s = packed_scale(0u, si, s_dt);
        var w: X8;
        if (lut) {
            w = packed_weight8(0u, n, b, blocks, si);
        } else {
            let bytes = select(P.p3, P.p4, from_fwht());
            let u = e8_decode_u4(unpack_e8_code(n * bytes, b, P.p0, false), P.p0);
            w = X8(vec4<f32>(vec4<i32>(u[0], u[1], u[2], u[3])),
                   vec4<f32>(vec4<i32>(u[4], u[5], u[6], u[7])));
        }
        let k = b * 8u;
        let offset = m * P.k + k;
        var v = vec4<f32>(0.0);
        v.x = dot8(scalar_x8(offset, k, x_dt), w);
        if (m + 1u < P.m) { v.y = dot8(scalar_x8(offset + P.k, k, x_dt), w); }
        if (m + 2u < P.m) { v.z = dot8(scalar_x8(offset + 2u * P.k, k, x_dt), w); }
        if (m + 3u < P.m) { v.w = dot8(scalar_x8(offset + 3u * P.k, k, x_dt), w); }
        acc = fma(v, vec4<f32>(s), acc);
    }
    store_four_rows(acc, tid, m, n);
}

@compute @workgroup_size(64)
fn e8_linear(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
             @builtin(local_invocation_index) tid: u32) {
    e8_tail(id, grid, tid, false);
}

@compute @workgroup_size(64)
fn e8_linear_lut(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
                 @builtin(local_invocation_index) tid: u32) {
    e8_tail(id, grid, tid, true);
}

// ---------------------------------------------------------------------------
// 4. fwht_block: In-workgroup butterfly block-FWHT, dispatch (ceil(n_head / max(256, bs)), M, 1)
//    Params: m=M, n=n_head, k=block_size (1..4096),
//            p0=stride_in, p1=stride_out, p2=0 forward, 1 inverse, 2 inverse + add, p3=x_dt
//    Bindings: 0=P, 1=x, 2=signs(i8), 6=out(f32)
// ---------------------------------------------------------------------------
override FWHT_SIZE: u32 = 0u;
override FWHT_PROJECTION: bool = false;

fn fwht4(v: vec4<f32>) -> vec4<f32> {
    let p = vec4<f32>(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    return vec4<f32>(p.xy + p.zw, p.xy - p.zw);
}

fn fwht_prepare(in_base: u32, j0: u32, count: u32, bs: u32, dt: u32, inv: bool, tid: u32) -> u32 {
    // Fuse sign application and the first two butterfly stages on load.
    if (bs < 4u) {
        for (var i = tid; i < count; i += 128u) {
            var v = ld_a_scalar(in_base + i, dt);
            if (!inv) { v *= f32(ld_b_i8(j0 + i)); }
            wg_fwht[i] = v;
        }
    } else {
        for (var p = tid; p < count / 4u; p += 128u) {
            let i = p * 4u;
            let b = in_base + i;
            var v = vec4<f32>(ld_a_scalar(b, dt), ld_a_scalar(b + 1u, dt),
                              ld_a_scalar(b + 2u, dt), ld_a_scalar(b + 3u, dt));
            if (!inv) { v *= unpack_w8x4(buf_b[(j0 + i) >> 2u]); }
            let x = fwht4(v);
            wg_fwht[i] = x.x;
            wg_fwht[i + 1u] = x.y;
            wg_fwht[i + 2u] = x.z;
            wg_fwht[i + 3u] = x.w;
        }
    }
    workgroupBarrier();
    // Each radix-four step performs two ordinary FWHT stages in the
    // original arithmetic order, with one barrier instead of two.
    var h = select(4u, 1u, bs < 4u);
    for (; 4u * h <= bs; h *= 4u) {
        let mask = h - 1u;
        for (var p = tid; p < count / 4u; p += 128u) {
            let i = ((p & ~mask) << 2u) | (p & mask);
            let v = fwht4(vec4<f32>(wg_fwht[i], wg_fwht[i + h], wg_fwht[i + 2u * h], wg_fwht[i + 3u * h]));
            wg_fwht[i] = v.x;
            wg_fwht[i + h] = v.y;
            wg_fwht[i + 2u * h] = v.z;
            wg_fwht[i + 3u * h] = v.w;
        }
        workgroupBarrier();
    }
    return h;
}

fn fwht_store(dst: u32, j: u32, value: f32, inv: bool) {
    var v = value;
    if (inv) {
        v *= f32(ld_b_i8(j));
        if (P.p2 == 2u) { v += buf_out[dst]; }
    }
    buf_out[dst] = v;
}

@compute @workgroup_size(128)
fn fwht_block(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32
) {
    let bs = select(FWHT_SIZE, select(P.k, P.p2, FWHT_PROJECTION), FWHT_SIZE == 0u);
    let head = select(P.n, P.k, FWHT_PROJECTION);
    // Batch independent small blocks to keep the 128 lanes busy. The
    // span is a multiple of the power-of-two block size.
    let span = max(256u, bs);
    let n_full = (head + span - 1u) / span;
    let tile = logical_tile(wg_id, grid, n_full);
    if (tile.x >= n_full || tile.y >= P.m) { return; }
    let j0 = tile.x * span;
    let count = min(span, head - j0);
    let in_base = tile.y * select(P.p0, P.k, FWHT_PROJECTION) + j0;
    let out_base = tile.y * select(P.p1, P.k, FWHT_PROJECTION) + j0;
    let inv = !FWHT_PROJECTION && P.p2 != 0u;
    let dt = select(PACKED_FORMAT, P.p3 & 15u, PACKED_FORMAT == 255u);
    let inv_sq = inverseSqrt(f32(bs));

    let h = fwht_prepare(in_base, j0, count, bs, dt, inv, tid);
    // Odd log2(block size) leaves one radix-two stage. Its outputs
    // are final and can go directly to storage.
    if (h < bs) {
        for (var p = tid; p < count / 2u; p += 128u) {
            let mask = h - 1u;
            let i = ((p & ~mask) << 1u) | (p & mask);
            let a = wg_fwht[i];
            let b = wg_fwht[i + h];
            fwht_store(out_base + i, j0 + i, (a + b) * inv_sq, inv);
            fwht_store(out_base + i + h, j0 + i + h, (a - b) * inv_sq, inv);
        }
        return;
    }
    for (var i = tid; i < count; i += 128u) {
        fwht_store(out_base + i, j0 + i, wg_fwht[i] * inv_sq, inv);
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
@compute @workgroup_size(128)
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
    let blocks = (K + 7u) >> 3u;
    let group = packed_group_size(0u, blocks);
    let stride = select(P.p4, (blocks * k_level + 1u) >> 1u, OUTPUT_PITCH != 0u);
    let ng = 1u + (blocks - 1u) / group;
    let flags = P.p3;
    let x_dt = flags & 15u;
    let s_dt = (flags >> 4u) & 15u;
    let inv_sq = inverseSqrt(f32(bs));
    let h = fwht_prepare(m * K, 0u, K, bs, x_dt, false, tid);
    if (h < bs) {
        for (var p = tid; p < K / 2u; p += 128u) {
            let mask = h - 1u;
            let i = ((p & ~mask) << 1u) | (p & mask);
            let a = wg_fwht[i];
            let b = wg_fwht[i + h];
            wg_fwht[i] = (a + b) * inv_sq;
            wg_fwht[i + h] = (a - b) * inv_sq;
        }
    } else {
        for (var i = tid; i < K; i += 128u) { wg_fwht[i] *= inv_sq; }
    }
    workgroupBarrier();

    var acc = 0.0;
    for (var b = tid; b < blocks; b += 128u) {
        let scale = ld_d_scalar(n * ng + b / group, s_dt);
        let u = e8_decode(unpack_e8_code(n * stride, b, k_level, true), k_level);
        let start = b * 8u;
        var v = 0.0;
        for (var j = 0u; j < min(8u, K - start); j++) {
            v = fma(u[j], wg_fwht[start + j], v);
        }
        acc = fma(scale, v, acc);
    }
    // Reuse transform storage after the final dot product, keeping the
    // total footprint within WebGPU's 16 KiB workgroup minimum.
    workgroupBarrier();
    wg_fwht[tid] = acc;
    workgroupBarrier();
    if (tid < 8u) {
        for (var i = 8u; i < 128u; i += 8u) { acc += wg_fwht[tid + i]; }
        wg_fwht[tid] = acc;
    }
    workgroupBarrier();
    if (tid == 0u) {
        for (var i = 1u; i < 8u; i++) { acc += wg_fwht[i]; }
        if ((flags & 65536u) != 0u) { acc += ld_e_scalar(n, (flags >> 12u) & 15u); }
        store_linear(packed_output(m, n).x, acc);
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
    // A caller that supplies its own uniform buffer may change the
    // mode and dtypes at submission. Known layouts use the packed paths.
    let mode = P.p0;
    var acc = 0.0;
    if (mode == KIRI_U_MODE_LINEAR) {
        acc = short_dot(m, n, P.p3 & 15u, mode, (P.p3 >> 4u) & 15u, 0u, P.k, 0.0, P.p4);
    } else {
        let g = select(min(P.k, P.p1), P.k, P.p1 == 0u);
        let has_zeros = P.p2 == 0u && (P.p3 & (1u << 21u)) != 0u;
        acc = short_quant(m, n, mode, low_rank_flags(), P.p4, g, has_zeros, (P.p3 >> 12u) & 15u);
    }
    if ((P.p3 & (1u << 20u)) != 0u) {
        acc += ld_e_scalar(n, (P.p3 >> 16u) & 15u);
    }
    buf_out[m * P.n + n] += acc;
}

// ---------------------------------------------------------------------------
// 7. e8_build_lut: full i8 (p0=0), signed K3 nibbles (p0=3), or
//    K4 correction nibbles (p0=4), or K5/K6 packed rows (p0=5/6).
// ---------------------------------------------------------------------------
var<workgroup> e8_codes: array<u32, 64>;

@compute @workgroup_size(64)
fn e8_build_lut(
    @builtin(workgroup_id) id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32
) {
    let tiles = (P.m + 63u) >> 6u;
    let tile = logical_tile(id, grid, tiles);
    if (tile.x >= tiles || tile.y != 0u) { return; }
    let code = tile.x * 64u + tid;
    var input = code;
    if (P.n != 0u) {
        let i = min(code, P.m - 1u);
        input = unpack_e8_code((i / P.n) * P.p1, i % P.n, P.k, false);
    }
    let u4 = e8_decode_u4(input, P.k);
    if (P.p0 >= 5u) {
        // Inverse of unpack_e8_row. Four 24-bit codes share three
        // whole words, including the padded final block.
        let width = P.p0 - 2u;
        let high = 7u * width;
        let offset = (1 << (width + 1u)) - 1;
        var q = 0u;
        for (var j = 0u; j < 8u; j++) {
            q |= (u32(u4[j] + offset) >> 2u) << (j * width);
        }
        q = (q & ~(1u << high)) | (((u32(u4[7] + offset) >> 1u) & 1u) << high);
        if (P.p0 == 5u) {
            e8_codes[tid] = q;
            workgroupBarrier();
            if ((tid & 3u) == 0u && code < P.m) {
                let a = e8_codes[tid + 1u];
                let b = e8_codes[tid + 2u];
                let c = e8_codes[tid + 3u];
                let i = (code >> 2u) * 3u;
                buf_lut_out[i] = q | (a << 24u);
                buf_lut_out[i + 1u] = (a >> 8u) | (b << 16u);
                buf_lut_out[i + 2u] = (b >> 16u) | (c << 8u);
            }
        } else if (code < P.m) { buf_lut_out[code] = q; }
        return;
    }
    if (P.p0 == 3u) {
        // K3 coordinates are odd integers in [-7,7].
        var packed = 0u;
        for (var j = 0u; j < 8u; j++) {
            packed |= u32(u4[j] + 8) << (4u * j);
        }
        buf_lut_out[code] = packed;
        return;
    }
    if (P.p0 == 4u) {
        // The last base digit has no difference term. Its low three bits
        // therefore encode the common phase, even after a parity flip.
        let c7 = u32(u4[7] + 15) >> 1u;
        let phase = ((c7 + 4u) >> 2u) & 1u;
        var coord = 0u;
        for (var j = 0u; j < 8u; j++) {
            if (abs(u4[j]) > 7) { coord = j; }
        }
        e8_codes[tid] = phase | (coord << 1u);
        workgroupBarrier();
        if ((tid & 7u) == 0u) {
            var packed = 0u;
            for (var j = 0u; j < 8u; j++) {
                packed |= e8_codes[tid + j] << (4u * j);
            }
            buf_lut_out[code >> 3u] = packed;
        }
        return;
    }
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
// 9. Larger matrices amortize weight loads and E8 decoding in a 32 x 64 tile.
// Store vectors at fixed K contiguously so neighboring invocations do
// not all read different rows from the same workgroup-memory bank.
// ---------------------------------------------------------------------------
fn tile_write(m: u32, n: u32, v: vec4<f32>) {
    if (n >= P.n) { return; }
    var y = v;
    if ((linear_flags() & 65536u) != 0u) {
        y += vec4<f32>(ld_e_scalar(n, (linear_flags() >> 12u) & 15u));
    }
    let out = packed_output(m, n);
    if (m < P.m) { store_linear(out.x, y.x); }
    if (m + 8u < P.m) { store_linear(out.x + 8u * out.y, y.y); }
    if (m + 16u < P.m) { store_linear(out.x + 16u * out.y, y.z); }
    if (m + 24u < P.m) { store_linear(out.x + 24u * out.y, y.w); }
}

// Four consecutive lanes stage different K blocks. Stagger their
// rows to write eight distinct 16-byte workgroup vectors per bank cycle.
fn tile_row(tid: u32) -> u32 {
    return (tid >> 2u) ^ ((tid & 3u) << 1u);
}

fn tile_step(tid: u32, v: TileValues, count: u32) -> TileValues {
    let tx = tid & 15u;
    let ty = tid >> 4u;
    var c0 = v.c0;
    var c1 = v.c1;
    var c2 = v.c2;
    var c3 = v.c3;
    workgroupBarrier();
    // Edge loads duplicate the last valid row, column or block. Only
    // consume the active K blocks, in the same order as on a full tile.
    for (var k = 0u; k < min(count, 4u) * 64u; k += 32u) {
        let a0 = wg_tA[k + ty];
        let a1 = wg_tA[k + ty + 8u];
        let a2 = wg_tA[k + ty + 16u];
        let a3 = wg_tA[k + ty + 24u];
        let b0 = wg_tB[k * 2u + tx];
        let b1 = wg_tB[k * 2u + tx + 16u];
        let b2 = wg_tB[k * 2u + tx + 32u];
        let b3 = wg_tB[k * 2u + tx + 48u];
        c0 += vec4<f32>(dot(a0, b0), dot(a1, b0), dot(a2, b0), dot(a3, b0));
        c1 += vec4<f32>(dot(a0, b1), dot(a1, b1), dot(a2, b1), dot(a3, b1));
        c2 += vec4<f32>(dot(a0, b2), dot(a1, b2), dot(a2, b2), dot(a3, b2));
        c3 += vec4<f32>(dot(a0, b3), dot(a1, b3), dot(a2, b3), dot(a3, b3));
    }
    workgroupBarrier();
    return TileValues(c0, c1, c2, c3);
}

fn tile_finish(tid: u32, m0: u32, n0: u32, v: TileValues) {
    let tx = tid & 15u;
    let ty = tid >> 4u;
    tile_write(m0 + ty, n0 + tx, v.c0);
    tile_write(m0 + ty, n0 + tx + 16u, v.c1);
    tile_write(m0 + ty, n0 + tx + 32u, v.c2);
    tile_write(m0 + ty, n0 + tx + 48u, v.c3);
}

// The vector entry point reads aligned rows in 16-byte loads. WGSL
// requires the scalar binding for partial rows to stay in another entry.
fn e8_tile_load(tid: u32, x: X8, b: u32, n0: u32, blocks: u32) {
    let row = tile_row(tid);
    let ia = (tid & 3u) * 64u + row;
    let group = packed_group_size(0u, blocks);
    let ng = 1u + (blocks - 1u) / group;
    let s_dt = (packed_format() >> 4u) & 15u;
    wg_tA[ia] = x.lo;
    wg_tA[ia + 32u] = x.hi;
    for (var phase = 0u; phase < 2u; phase++) {
        let outer = phase * 32u + row;
        let n = min(n0 + outer, P.n - 1u);
        let si = n * ng + b / group;
        let s = packed_scale(0u, si, s_dt);
        let q = packed_weight8(0u, n, b, blocks, si);
        let ib = (tid & 3u) * 128u + outer;
        wg_tB[ib] = q.lo * s;
        wg_tB[ib + 64u] = q.hi * s;
    }
}

@compute @workgroup_size(128)
fn e8_linear_lut_tiled(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
                       @builtin(local_invocation_index) tid: u32) {
    let tile = logical_tile(id, grid, (P.n + 63u) >> 6u) * vec2<u32>(64, 32);
    if (tile.y >= P.m || tile.x >= P.n) { return; }
    let blocks = (P.k + 7u) >> 3u;
    let dt = packed_format() & 15u;
    let m = min(tile.y + tile_row(tid), P.m - 1u);
    var v: TileValues;
    for (var base = 0u; base < blocks; base += 4u) {
        let b = min(base + (tid & 3u), blocks - 1u);
        let x = scalar_x8(m * P.k + b * 8u, b * 8u, dt);
        e8_tile_load(tid, x, b, tile.x, blocks);
        v = tile_step(tid, v, blocks - base);
    }
    tile_finish(tid, tile.y, tile.x, v);
}

@compute @workgroup_size(128)
fn e8_vectors(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
              @builtin(local_invocation_index) tid: u32) {
    let tile = logical_tile(id, grid, (P.n + 63u) >> 6u) * vec2<u32>(64, 32);
    if (tile.y >= P.m || tile.x >= P.n) { return; }
    let blocks = (P.k + 7u) >> 3u;
    let dt = packed_format() & 15u;
    let m = min(tile.y + tile_row(tid), P.m - 1u);
    var v: TileValues;
    for (var base = 0u; base < blocks; base += 4u) {
        let b = min(base + (tid & 3u), blocks - 1u);
        let x = load_x8(m * blocks + b, dt);
        e8_tile_load(tid, x, b, tile.x, blocks);
        v = tile_step(tid, v, blocks - base);
    }
    tile_finish(tid, tile.y, tile.x, v);
}

// Dense paths share the reduction and epilogue with packed projections.
// The weight dtype takes the place of the scale dtype.
@compute @workgroup_size(64)
fn dense_single(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
                @builtin(local_invocation_index) tid: u32) {
    let tile = logical_tile(id, grid, (P.n + 63u) / 64u);
    let n = tile.x * 64u + tid;
    let m = tile.y;
    if (n >= P.n || m >= P.m) { return; }
    let format = packed_format();
    var v = short_dot(m, n, format & 15u, KIRI_U_MODE_LINEAR, (format >> 4u) & 15u, 0u, P.k, 0.0, 0u);
    if ((linear_flags() & 65536u) != 0u) {
        v += ld_e_scalar(n, (linear_flags() >> 12u) & 15u);
    }
    store_linear(packed_output(m, n).x, v);
}

fn dense_product(id: vec3<u32>, grid: vec3<u32>, tid: u32, lanes: u32) {
    let width = 128u / lanes;
    let tiles = (P.n + width - 1u) / width;
    let tile = logical_tile(id, grid, tiles);
    if (tile.x >= tiles || tile.y >= P.m) { return; }
    let n = tile.x * width + tid / lanes;
    let m = tile.y;
    var previous = 0.0;
    if (tid % lanes == 0u && n < P.n) { previous = previous_output(packed_output(m, n).x); }
    let kw = P.k >> 3u;
    var v = 0.0;
    for (var j = tid % lanes; j < kw; j += lanes) {
        let x = load_x8(m * kw + j, packed_format() & 15u);
        let w = load_dense8(min(n, P.n - 1u) * kw + j, (packed_format() >> 4u) & 15u);
        v += dot8(x, w);
    }
    reduce_row(m, n, tid, lanes, v, previous);
}

@compute @workgroup_size(128)
fn dense_row(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
             @builtin(local_invocation_index) tid: u32) {
    dense_product(id, grid, tid, 128u);
}

@compute @workgroup_size(128)
fn dense_rows(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
               @builtin(local_invocation_index) tid: u32) {
    dense_product(id, grid, tid, 32u);
}

fn dense_matrix(id: vec3<u32>, grid: vec3<u32>, tid: u32, lanes: u32) {
    let width = 4u * (128u / lanes);
    let tiles = (P.n + width - 1u) / width;
    let tile = logical_tile(id, grid, tiles);
    let m = 4u * tile.y;
    if (tile.x >= tiles || m >= P.m) { return; }
    let n = width * tile.x + (tid / lanes) * 4u;
    let cols = min(packed_columns(n), vec4<u32>(P.n - 1u));
    let kw = P.k >> 3u;
    let x_dt = packed_format() & 15u;
    let w_dt = (packed_format() >> 4u) & 15u;
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);
    for (var j = tid % lanes; j < kw; j += lanes) {
        let x = matrix_rows(m, j, kw, x_dt);
        c0 += matrix_dot(x, load_dense8(cols.x * kw + j, w_dt));
        c1 += matrix_dot(x, load_dense8(cols.y * kw + j, w_dt));
        c2 += matrix_dot(x, load_dense8(cols.z * kw + j, w_dt));
        c3 += matrix_dot(x, load_dense8(cols.w * kw + j, w_dt));
    }
    reduce_matrix(m, n, tid, lanes, TileValues(c0, c1, c2, c3));
}

@compute @workgroup_size(128)
fn dense_gemm(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
              @builtin(local_invocation_index) tid: u32) {
    dense_matrix(id, grid, tid, MATRIX_LANES);
}

@compute @workgroup_size(128)
fn dense_shared(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
                @builtin(local_invocation_index) tid: u32) {
    let tile = logical_tile(id, grid, (P.n + 63u) >> 6u);
    let m0 = tile.y * 32u;
    let n0 = tile.x * 64u;
    if (m0 >= P.m || n0 >= P.n) { return; }
    let blocks = P.k >> 3u;
    let x_dt = packed_format() & 15u;
    let w_dt = (packed_format() >> 4u) & 15u;
    let row = tile_row(tid);
    let m = min(m0 + row, P.m - 1u);
    let ia = (tid & 3u) * 64u + row;
    let ib = (tid & 3u) * 128u + row;
    var v: TileValues;
    for (var base = 0u; base < blocks; base += 4u) {
        let b = min(base + (tid & 3u), blocks - 1u);
        let x = load_x8(m * blocks + b, x_dt);
        wg_tA[ia] = x.lo;
        wg_tA[ia + 32u] = x.hi;
        for (var phase = 0u; phase < 64u; phase += 32u) {
            let n = min(n0 + phase + row, P.n - 1u);
            let w = load_dense8(n * blocks + b, w_dt);
            wg_tB[ib + phase] = w.lo;
            wg_tB[ib + phase + 64u] = w.hi;
        }
        v = tile_step(tid, v, blocks - base);
    }
    tile_finish(tid, m0, n0, v);
}

// Unaligned rows or groups. TAIL_MODE selects E8 (0), dense (1),
// W4 (4) or W8 (8). Keep the final word inside its row; the corresponding
// activation lanes outside the group are zero.
override TAIL_MODE: u32 = 0u;

fn align_pair(lo: u32, hi: u32, shift: u32) -> u32 {
    return select((lo >> shift) | (hi << ((32u - shift) & 31u)), lo, shift == 0u);
}

fn tail_weight8(n: u32, k: u32, si: u32, mode: u32, stride: u32) -> X8 {
    if (mode == 0u) { return packed_weight8(0u, n, k >> 3u, (P.k + 7u) >> 3u, si); }
    if (mode == 1u) {
        let i = n * P.k + k;
        let last = n * P.k + P.k - 1u;
        let dt = (packed_format() >> 4u) & 15u;
        return X8(vec4<f32>(ld_b_scalar(i, dt), ld_b_scalar(min(i + 1u, last), dt),
                            ld_b_scalar(min(i + 2u, last), dt), ld_b_scalar(min(i + 3u, last), dt)),
                  vec4<f32>(ld_b_scalar(min(i + 4u, last), dt), ld_b_scalar(min(i + 5u, last), dt),
                            ld_b_scalar(min(i + 6u, last), dt), ld_b_scalar(min(i + 7u, last), dt)));
    }
    let w4 = mode == 4u;
    let row = n * stride;
    let byte = row + select(k, k >> 1u, w4);
    let shift = (byte & 3u) * 8u + select(0u, (k & 1u) * 4u, w4);
    let i = byte >> 2u;
    let last = (row + stride - 1u) >> 2u;
    let lo = buf_b[i];
    let mid = buf_b[min(i + 1u, last)];
    let a = align_pair(lo, mid, shift);
    if (w4) { return dequant8(QuantWords8(a, a >> 16u, true), si); }
    let b = align_pair(mid, buf_b[min(i + 2u, last)], shift);
    return dequant8(QuantWords8(a, b, false), si);
}

fn tail_group_size(mode: u32) -> u32 {
    if (mode == 1u) { return P.k; }
    if (mode == 0u) {
        let blocks = (P.k + 7u) >> 3u;
        return min(blocks, packed_group_size(0u, blocks)) * 8u;
    }
    return quant_group_size();
}

fn unaligned_product(id: vec3<u32>, grid: vec3<u32>, tid: u32, mode: u32, rows: bool) {
    let tiles = (P.n + 15u) >> 4u;
    let tile = logical_tile(id, grid, tiles);
    let m = tile.y * select(1u, 4u, rows);
    if (tile.x >= tiles || m >= P.m) { return; }
    let n = tile.x * 16u + (tid >> 5u) * 4u;
    let lane = tid & 31u;
    let cols = min(packed_columns(n), vec4<u32>(P.n - 1u));
    let w4 = mode == 4u;
    let g = tail_group_size(mode);
    let ng = 1u + (P.k - 1u) / g;
    // Count 8-element units within each group independently. A unit
    // may end early at a scale boundary or at the last element of K.
    let per_group = (g + 7u) >> 3u;
    let last = P.k - (ng - 1u) * g;
    let units = per_group * (ng - 1u) + ((last + 7u) >> 3u);
    let x_dt = packed_format() & 15u;
    let s_dt = (packed_format() >> 4u) & 15u;
    let stride = select(P.k, select(P.p3, P.p4, low_rank()), w4);
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);
    for (var j = lane; j < units; j += 32u) {
        let group = j / per_group;
        let k = group * g + (j - group * per_group) * 8u;
        let count = min(P.k, (group + 1u) * g) - k;
        let x0 = partial_x8(m * P.k + k, count, x_dt);
        let si = cols * ng + vec4<u32>(group);
        let scale = vec4<f32>(packed_scale(mode, si.x, s_dt), packed_scale(mode, si.y, s_dt),
                              packed_scale(mode, si.z, s_dt), packed_scale(mode, si.w, s_dt));
        let w0 = tail_weight8(cols.x, k, si.x, mode, stride);
        let w1 = tail_weight8(cols.y, k, si.y, mode, stride);
        let w2 = tail_weight8(cols.z, k, si.z, mode, stride);
        let w3 = tail_weight8(cols.w, k, si.w, mode, stride);
        if (rows) {
            let x = MatrixRows(x0, partial_x8(min(m + 1u, P.m - 1u) * P.k + k, count, x_dt),
                              partial_x8(min(m + 2u, P.m - 1u) * P.k + k, count, x_dt),
                              partial_x8(min(m + 3u, P.m - 1u) * P.k + k, count, x_dt));
            c0 = fma(matrix_dot(x, w0), vec4<f32>(scale.x), c0);
            c1 = fma(matrix_dot(x, w1), vec4<f32>(scale.y), c1);
            c2 = fma(matrix_dot(x, w2), vec4<f32>(scale.z), c2);
            c3 = fma(matrix_dot(x, w3), vec4<f32>(scale.w), c3);
        } else {
            let v = vec4<f32>(dot8(x0, w0), dot8(x0, w1), dot8(x0, w2), dot8(x0, w3));
            c0 = fma(v, scale, c0);
        }
    }
    if (rows) {
        reduce_matrix(m, n, tid, 32u, TileValues(c0, c1, c2, c3));
    } else {
        reduce_vector(m, n, tid, 32u, cols, c0, true, 0.0);
    }
}

@compute @workgroup_size(128)
fn gemv_tail(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
             @builtin(local_invocation_index) tid: u32) {
    unaligned_product(id, grid, tid, TAIL_MODE, false);
}

@compute @workgroup_size(128)
fn gemm_tail(@builtin(workgroup_id) id: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>,
             @builtin(local_invocation_index) tid: u32) {
    unaligned_product(id, grid, tid, TAIL_MODE, true);
}

// Embedding weights, scales, optional E8 LUT and signed Zipf map use B..E.
// P: tokens, width, group size, format, row start, row count, vocab, map start.
// The owning map shard and weight shard write once. Only the first weight
// shard clears unselected rows, so later shards cannot overwrite a lookup.
fn embedding_row(i: u32) -> i32 {
    let dt = (P.p0 >> 4u) & 3u;
    let part = (P.p0 >> 6u) & 3u;
    let index = i + (P.p0 >> 16u);
    var id: u32;
    if (dt == 3u) {
        let hi = bitcast<i32>(buf_a[index * 2u + 1u]);
        id = buf_a[index * 2u];
        if (hi != 0) { id = select(0xffffffffu, 0u, hi < 0 && part != 0u); }
    } else {
        var token = bitcast<i32>(buf_a[index]);
        if (dt < 2u) { token = i32(ld_a_scalar(index, dt)); }
        id = u32(select(token, max(0, token), part != 0u));
    }
    if (part != 0u) {
        let pos = min(id, P.p3 - 1u) - P.p4;
        if (pos >= arrayLength(&buf_e)) { return -1; }
        let mapped = buf_e[pos];
        id = select(mapped, ~mapped, part == 2u);
    }
    if (id - P.p1 < P.p2) { return i32(id - P.p1); }
    return select(-1, -2, P.p1 == 0u && id >= P.p3 && (P.p0 & 1024u) == 0u);
}

@compute @workgroup_size(64)
fn embedding(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.x + gid.z * grid.x * 64u;
    let blocks = (P.n + 7u) / 8u;
    let token = idx / blocks;
    if (token >= P.m) { return; }
    let row = embedding_row(token);
    if (row == -1) { return; }
    let b = idx % blocks;
    let col = b * 8u;
    let dst = token * P.n + col;
    let width = min(8u, P.n - col);
    let mode = P.p0 & 15u;
    let scale_dt = (P.p0 >> 9u) & 1u;
    var values: array<f32, 8>;
    if (row >= 0 && mode >= 8u) {
        let level = mode - 8u;
        let stride = (blocks * level + 1u) / 2u;
        let code = unpack_e8_code(u32(row) * stride, b, level, false);
        let ng = (blocks + P.k - 1u) / P.k;
        let scale = ld_c_scalar(u32(row) * ng + b / P.k, scale_dt);
        if ((P.p0 & 256u) != 0u) {
            let factor = select(0.25, E8_K2_I10_SCALE, level == 2u);
            for (var j = 0u; j < 8u; j++) {
                values[j] = f32(i8_from_word(buf_d[code * 2u + (j >> 2u)], j)) * factor;
            }
        } else {
            values = e8_decode(code, level);
        }
        for (var j = 0u; j < 8u; j++) { values[j] *= scale; }
    } else if (row >= 0) {
        let ng = (P.n + P.k - 1u) / P.k;
        for (var j = 0u; j < width; j++) {
            let d = col + j;
            let i = u32(row) * P.n + d;
            if (mode < 2u) {
                values[j] = ld_b_scalar(i, mode);
            } else {
                var q: i32;
                if (mode == 4u) {
                    let pair = ld_b_u8(u32(row) * ((P.n + 1u) / 2u) + (d >> 1u));
                    q = i32((pair >> ((d & 1u) * 4u)) & 15u) - 8;
                } else {
                    q = ld_b_i8(i);
                }
                values[j] = f32(q) * ld_c_scalar(u32(row) * ng + d / P.k, scale_dt);
            }
        }
    }
    for (var j = 0u; j < width; j++) { buf_out[dst + j] = values[j]; }
}

// ============================================================================
// KIRI-Trellis v1 (Output-Axis Bitshift-Trellis, V=2, zero-LUT inline ih4)
//   Bindings: buf_a=x, buf_b=codes, buf_c=scales, buf_d=scale_row, buf_e=bias, buf_out=out
//   Uniforms: P.m=M, P.n=N, P.k=K,
//             P.p0=L | (k_bits<<4) | (x_dt<<8) | (s_dt<<10) | (sr_dt<<12) | (b_dt<<14)
//                   | (has_scale_row<<16) | (has_bias<<17)
//             P.p1=tile_n, P.p2=group_size, P.p3=first_tile, P.p4=trellis_seed
// ============================================================================

fn trellis_hash32(x: u32, seed: u32) -> u32 {
    var h = (x ^ (seed * 0x9E3779B9u)) * 0x9E3779B1u + 0x85EBCA6Bu;
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    h = (h ^ (h >> 15u)) * 0x846CA68Bu;
    return h ^ (h >> 16u);
}

fn trellis_decode_ih4(w: u32, seed: u32) -> vec2<f32> {
    let h = trellis_hash32(w, seed);
    let pairs = (h & 0x0f0f0f0fu) + ((h >> 4u) & 0x0f0f0f0fu);
    let sums = (pairs & 0x00ff00ffu) + ((pairs >> 8u) & 0x00ff00ffu);
    let s0 = sums & 255u;
    let s1 = sums >> 16u;
    return vec2<f32>(f32(s0) - 30.0, f32(s1) - 30.0);
}

fn trellis_window(start: u32, bit: u32, L: u32) -> u32 {
    let pos = start + (bit >> 3u);
    let word = pos >> 2u;
    let shift = (pos & 3u) * 8u + (bit & 7u);
    var w = buf_b[word] >> shift;
    if (shift + L > 32u) { w |= buf_b[word + 1u] << (32u - shift); }
    return w & ((1u << L) - 1u);
}

// SwiftShader may truncate quantizeToF16. Packing both scales together
// gives the same conversion as storing an FP16 pair.
fn trellis_round(v: vec2<f32>) -> vec2<f32> {
    let normal = unpack2x16float(pack2x16float(v));
    // Half subnormals have a fixed spacing of 2^-24. Some drivers
    // flush the smallest results of pack2x16float to zero.
    return select(normal, round(v * 0x1p24) * 0x1p-24, abs(v) < vec2<f32>(0x1p-14));
}

fn trellis_load_scale(row: u32, grp: u32, n_groups: u32, s_dt: u32, sr_dt: u32, has_scale_row: u32) -> f32 {
    let idx = row * n_groups + grp;
    if (has_scale_row != 0u) {
        let rs = ld_d_scalar(row, sr_dt);
        let q = u8_from_word(buf_c[idx >> 2u], idx);
        // q / 255 repeats the byte in binary. Round the 32-bit prefix
        // upward for interior values before converting to f32. This avoids
        // reciprocal approximation at FP16 rounding boundaries.
        let fraction = f32(q * 0x01010101u + u32(q > 0u && q < 255u)) * 0x1p-32;
        return rs * fraction;
    }
    return ld_c_scalar(idx, s_dt);
}

@compute @workgroup_size(128)
fn trellis_linear(
    @builtin(workgroup_id) tgid: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32
) {
    let N = P.n;
    let K = P.k;
    // Four independent scale groups, eight K lanes and four adjacent
    // windows per workgroup. Each decoded pair feeds four input rows.
    let bands = (min(P.p1, N) + 7u) / 8u;
    let group = tgid.y + tgid.z * grid.y;
    let m = (group / bands) * 4u;
    let nr = (group % bands) * 8u;
    if (m >= P.m) { return; }

    let L = P.p0 & 15u;
    let k_bits = (P.p0 >> 4u) & 15u;
    let has_scale_row = (P.p0 >> 16u) & 1u;
    let has_bias = (P.p0 >> 17u) & 1u;
    let tile_n = P.p1;
    let group_size = P.p2;
    let x_dt = (P.p0 >> 8u) & 3u;
    let s_dt = (P.p0 >> 10u) & 3u;
    let sr_dt = (P.p0 >> 12u) & 3u;
    let b_dt = (P.p0 >> 14u) & 3u;
    let seed = P.p4;

    let r0 = tgid.x * tile_n;
    let first = P.p3 * tile_n;
    let r1 = min(N - first, r0 + tile_n);
    let tile_rows = r1 - r0;
    let tile_steps = (tile_rows + 1u) >> 1u;
    let state_bits = L - k_bits;
    let tb_full = (state_bits + ((tile_n + 1u) >> 1u) * k_bits + 7u) >> 3u;
    let tb = (state_bits + tile_steps * k_bits + 7u) >> 3u;
    let tile_base = tgid.x * K * tb_full;
    let n_groups = (K + group_size - 1u) / group_size;
    if (nr >= tile_rows) { return; }
    let t = (nr >> 1u) + (tid & 3u);
    let row = r0 + (t << 1u);
    var even = vec4<f32>(0.0);
    var odd = vec4<f32>(0.0);
    if (row < r1) {
        let bit = t * k_bits;
        let xbase = min(vec4<u32>(m) + vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(P.m - 1u)) * K;
        for (var g = tid / 32u; g < n_groups; g += 4u) {
            let first_k = g * group_size;
            let end = min(K, first_k + group_size);
            var a = vec4<f32>(0.0);
            var b = vec4<f32>(0.0);
            for (var k = first_k + (tid % 32u) / 4u; k < end; k += 8u) {
                let v = trellis_decode_ih4(trellis_window(tile_base + k * tb, bit, L), seed);
                let j = xbase + vec4<u32>(k);
                var x: vec4<f32>;
                if (x_dt == 0u) {
                    x = bitcast<vec4<f32>>(vec4<u32>(buf_a[j.x], buf_a[j.y], buf_a[j.z], buf_a[j.w]));
                } else {
                    x = vec4<f32>(ld_a_scalar(j.x, x_dt), ld_a_scalar(j.y, x_dt),
                                  ld_a_scalar(j.z, x_dt), ld_a_scalar(j.w, x_dt));
                }
                a = fma(x, vec4<f32>(v.x), a);
                b = fma(x, vec4<f32>(v.y), b);
            }
            var s = vec2<f32>(
                trellis_load_scale(row, g, n_groups, s_dt, sr_dt, has_scale_row),
                trellis_load_scale(min(row + 1u, r1 - 1u), g, n_groups, s_dt, sr_dt, has_scale_row));
            if (has_scale_row != 0u) { s = trellis_round(s); }
            even = fma(a, vec4<f32>(s.x), even);
            odd = fma(b, vec4<f32>(s.y), odd);
        }
    }
    wg_tA[tid] = even;
    wg_tA[tid + 128u] = odd;
    workgroupBarrier();
    let n = r0 + nr + tid;
    if (tid >= 8u || n >= r1) { return; }
    let pair = (tid >> 1u) + (tid & 1u) * 128u;
    var y = wg_tA[pair];
    for (var j = 4u; j < 128u; j += 4u) {
        y += wg_tA[pair + j];
    }
    y *= 0.10846522890932808;
    if (has_bias != 0u) {
        y += vec4<f32>(ld_e_scalar(n, b_dt));
    }
    for (var i = 0u; i < min(4u, P.m - m); i++) {
        buf_out[(m + i) * N + first + n] = y[i];
    }
}

// The dense projection already wrote buf_out. A thread owns one output
// element and applies the portion of its sparse row in the current page.
@compute @workgroup_size(64)
fn trellis_csr(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let i = gid.x + gid.z * grid.x * 64u;
    let m = i / P.p2;
    if (m >= P.m) { return; }
    let r = i % P.p2;
    let row_start = buf_b[r];
    let begin = max(row_start, P.p3);
    let end = min(buf_b[r + 1u], P.p3 + P.p4);
    if (begin >= end) { return; }
    let y = m * P.n + P.p1 + r;
    var sum = buf_out[y];
    // Match the stored dense result once, then retain FP32 across CSR pages.
    if ((P.p0 & 4u) != 0u && begin == row_start) { sum = trellis_round(vec2<f32>(sum)).x; }
    for (var j = begin - P.p3; j < end - P.p3; j++) {
        var k: u32;
        if ((P.p0 & 2u) != 0u) {
            k = extractBits(buf_c[j >> 1u], (j & 1u) * 16u, 16u);
        } else {
            k = buf_c[j];
        }
        sum = fma(ld_a_scalar(m * P.k + k, P.p0 & 1u), ld_d_scalar(j, P.p0 >> 3u), sum);
    }
    buf_out[y] = sum;
}

// #endregion full-only
