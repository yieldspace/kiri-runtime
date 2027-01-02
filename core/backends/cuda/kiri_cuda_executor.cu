/*
 * kiri_cuda_executor.cu — Native CUDA Graph Executor (kiri-runtime v2, Phase 3).
 *
 * Engineered for maximum throughput on NVIDIA RTX 5090 (170 SMs, 1,792 GB/s, 96 MB L2)
 * and portable across SM 7.5+ (T4 / Ampere / Hopper / Blackwell):
 *   - Static GPU activation arena & static KV-cache buffers (zero malloc during run()).
 *   - Shared weight views, bulk H2D upload and in-place W4 repacking.
 *   - Device-bounded L2 persistence for the largest W4/W8 matrix.
 *   - Warp-tiled GEMV with local reductions and Split-K for narrow outputs.
 *   - Direct horizontal scatter (QKV / Gate+Up) with zero scratch copies.
 *   - Reusable short and split-KV graphs with device-side step state for variable lengths.
 *   - GPU-only `generate()` loop with parallel argmax + zero per-token host sync.
 */

#include <cuda_runtime.h>

#include "kiri_cuda_backend.hpp"
#include "kiri_cuda_kernels_graph.cuh"
#include "../../kiri_session_internal.hpp"
#include "../../kiri_trellis_decode.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace kiri::cuda {

namespace {

using namespace kiri::cuda::kernels;

inline size_t align_up_sz(size_t v, size_t a) noexcept {
    return (v + (a - 1)) & ~(a - 1);
}

// Each projection keeps its own compressed bitstream, scale rows and output.
// The launch is passed by value so graph replay needs no descriptor upload.
struct TrellisSlice {
    const uint8_t *codes, *scales, *scale_row, *bias;
    uint8_t* out;
    unsigned N, blocks, sr_dt, b_dt;
    bool packed;
};

struct TrellisLaunch {
    TrellisSlice first, second, third;
    const uint8_t *x, *res, *lut;
    const uint8_t *original, *columns, *values;
    const int32_t* row_ptr;
    unsigned value_dt, original_dt;
    bool short_col;
    unsigned M, K, tile_n, tile_bytes, blocks_per_tile, mask, bits, group_size, groups;
    unsigned x_dt, s_dt, out_dt, res_dt, act;
    float alpha;

    __device__ __forceinline__ TrellisSlice slice(unsigned& block) const {
        if (block < first.blocks) return first;
        block -= first.blocks;
        if (block < second.blocks) return second;
        block -= second.blocks;
        return third;
    }
};

// Build one table per distinct procedural codebook, never a dense weight
// matrix. The two ih4 integers are represented exactly in a half2.
__global__ void kiri_cuda_trellis_table(uint8_t* table, unsigned seed, unsigned size, bool ih4) {
    const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= size) return;
    if (ih4) {
        int a, b;
        kiri::trellis::decode_ih4_int(w, seed, a, b);
        reinterpret_cast<__half2*>(table)[w] = __floats2half2_rn(float(a), float(b));
    } else {
        float u, v;
        kiri::trellis::decode_gauss_inv(w, seed, u, v);
        reinterpret_cast<float2*>(table)[w] = make_float2(u, v);
    }
}

// Transpose 32 adjacent K stripes in place. A warp can now fetch the
// same 16-bit word for 32 columns in two transactions. No expanded copy
// of the stream survives (or is needed during) loading.
__global__ void kiri_cuda_trellis_pack(uint16_t* data, unsigned words) {
    extern __shared__ uint16_t stripe[];
    data += size_t(blockIdx.x) * words * 32;
    for (unsigned i = threadIdx.x; i < words * 32; i += blockDim.x) stripe[i] = data[i];
    __syncthreads();
    for (unsigned i = threadIdx.x; i < words * 32; i += blockDim.x)
        data[i] = stripe[(i % 32) * words + i / 32];
}

struct TrellisTile {
    const uint8_t* codes;
    unsigned start, rows, bytes, offset;
    bool packed;

    __device__ __forceinline__ TrellisTile(const TrellisLaunch& p, const TrellisSlice& w, unsigned block,
                                           bool full = false) {
        packed = full || w.packed;
        const unsigned tile = block / p.blocks_per_tile;
        start = tile * p.tile_n;
        rows = full ? p.tile_n : min(w.N - start, p.tile_n);
        offset = (block - tile * p.blocks_per_tile) * 16;
        bytes = rows == p.tile_n ? p.tile_bytes :
                unsigned((__popc(p.mask) + size_t((rows - 1) / 2) * p.bits + 7) / 8);
        codes = w.codes + size_t(tile) * p.K * p.tile_bytes;
        if (!packed) {
            // Each 16-row sub-tile starts on a byte boundary. Keep window
            // indices relative even for bitstreams spanning more than 4G bits.
            codes += (offset / 16) * p.bits;
            start += offset;
            rows -= offset;
            offset = 0;
        }
    }

    // Window starts can be byte or bit misaligned. Two aligned halfwords
    // cover up to 14 bits at any bit offset, including the four-byte guard.
    __device__ __forceinline__ unsigned index(unsigned bit, unsigned k, unsigned mask) const {
        if (packed) {
            const size_t off = size_t(k / 32) * bytes * 16 + (bit / 16) * 32 + k % 32;
            const auto* ptr = reinterpret_cast<const uint16_t*>(codes) + off;
            const unsigned hi = bit / 16 + 1 < bytes / 2 ? ptr[32] : 0;
            return ((unsigned(ptr[0]) | (hi << 16)) >> (bit % 16)) & mask;
        }
        const size_t pos = size_t(k) * bytes + (bit >> 3);
        const auto* ptr = reinterpret_cast<const uint16_t*>(codes - (uintptr_t(codes) & 1));
        const size_t byte = pos + (uintptr_t(codes) & 1);
        const unsigned shift = unsigned(byte & 1) * 8 + (bit & 7);
        const unsigned word = unsigned(ptr[byte / 2]) | (unsigned(ptr[byte / 2 + 1]) << 16);
        return (word >> shift) & mask;
    }

    __device__ __forceinline__ uint4 indices(unsigned bit, unsigned k, unsigned mask) const {
        if (!packed)
            return make_uint4(index(bit, k, mask), index(bit, k + 1, mask),
                              index(bit, k + 2, mask), index(bit, k + 3, mask));
        const size_t off = size_t(k / 32) * bytes * 4 + (bit / 16) * 8 + (k % 32) / 4;
        const auto* ptr = reinterpret_cast<const uint2*>(codes) + off;
        const uint2 a = ptr[0];
        const uint2 b = bit / 16 + 1 < bytes / 2 ? ptr[8] : make_uint2(0, 0);
        const unsigned shift = bit % 16;
        return make_uint4((__byte_perm(a.x, b.x, 0x5410) >> shift) & mask,
                          (__byte_perm(a.x, b.x, 0x7632) >> shift) & mask,
                          (__byte_perm(a.y, b.y, 0x5410) >> shift) & mask,
                          (__byte_perm(a.y, b.y, 0x7632) >> shift) & mask);
    }
};

template<bool ByteHalf = false>
__device__ __forceinline__ float trellis_scale(const TrellisLaunch& p, const TrellisSlice& w,
                                               unsigned row, unsigned group) {
    const size_t g = size_t(row) * p.groups + group;
    if (!ByteHalf && p.s_dt != KIRI_DTYPE_U8) return load_f32_d(w.scales, g, p.s_dt);
    const float scale = ByteHalf ? __half2float(reinterpret_cast<const __half*>(w.scale_row)[row])
                                 : load_f32_d(w.scale_row, row, w.sr_dt);
    const float q = float(w.scales[g]);
    // Wider exponent ranges can place a BF16 or FP32 row at a half
    // rounding boundary. Only FP16 row scales admit the reciprocal shortcut.
    const float fraction = ByteHalf || w.sr_dt == KIRI_DTYPE_F16 ? q * (1.f / 255.f) : __fdiv_rn(q, 255.f);
    return __half2float(__float2half_rn(scale * fraction));
}

__device__ __forceinline__ float trellis_round(float v, unsigned dtype) {
    if (dtype == KIRI_DTYPE_F16) return __half2float(__float2half_rn(v));
    if (dtype == KIRI_DTYPE_BF16) return bf16_to_f32_d(f32_to_bf16_d(v));
    return v;
}

__device__ __forceinline__ void trellis_store(const TrellisLaunch& p, const TrellisSlice& w,
                                              unsigned m, unsigned n, float value) {
    const size_t idx = size_t(m) * w.N + n;
    if (w.bias) value += load_f32_d(w.bias, n, w.b_dt);
    if (p.row_ptr) {
        value = trellis_round(value, p.out_dt);
        // CSR outliers refer to X before rotation, not to the FWHT workspace.
        for (int j = p.row_ptr[n]; j < p.row_ptr[n + 1]; ++j) {
            const unsigned k = p.short_col ? reinterpret_cast<const uint16_t*>(p.columns)[j]
                                           : reinterpret_cast<const uint32_t*>(p.columns)[j];
            value = fmaf(load_f32_d(p.original, size_t(m) * p.K + k, p.original_dt),
                         load_f32_d(p.values, j, p.value_dt), value);
        }
    }
    if (p.act || p.res)
        value = linear_epilogue_d(trellis_round(value, p.out_dt), p.res, idx, p.res_dt,
                                  p.act, p.res != nullptr, p.alpha);
    store_f32_d(w.out, idx, p.out_dt, value);
}

// Embedded low-rank factors use the original (unrotated) input. The
// narrow intermediate lives in the existing stream-ordered split-K scratch.
struct TrellisFactor {
    const uint8_t *weight, *scales;
    unsigned rows, cols, group, dtype, s_dt;
};

template<bool Expand>
__global__ void kiri_cuda_trellis_rank(const TrellisLaunch p, TrellisFactor f, float* tmp) {
    const unsigned m = blockIdx.y + blockIdx.z * gridDim.y;
    const unsigned n = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (m >= p.M || n >= f.rows) return;
    const unsigned groups = 1 + (f.cols - 1) / f.group;
    float sum = 0.f;
    for (unsigned k = lane; k < f.cols; k += 32) {
        const size_t xi = size_t(m) * f.cols + k;
        const float x = Expand ? tmp[xi] : load_f32_d(p.original, xi, p.original_dt);
        float w;
        if (f.dtype == KIRI_DTYPE_U8) {
            const unsigned q = f.weight[size_t(n) * ((f.cols + 1) / 2) + k / 2];
            w = float((q >> (4 * (k % 2))) & 15) - 8.f;
        } else if (f.dtype == KIRI_DTYPE_I8) {
            w = float(reinterpret_cast<const int8_t*>(f.weight)[size_t(n) * f.cols + k]);
        } else {
            w = load_f32_d(f.weight, size_t(n) * f.cols + k, f.dtype);
        }
        if (f.scales) w *= load_scale_clamped_d(f.scales, size_t(n) * groups + k / f.group, f.s_dt);
        sum = fmaf(x, w, sum);
    }
    sum = warp_sum_d(sum);
    if (lane) return;
    const size_t idx = size_t(m) * f.rows + n;
    if constexpr (Expand) {
        auto out = p.first;
        out.bias = nullptr;  // already included in the main projection
        trellis_store(p, out, m, n, load_f32_d(out.out, idx, p.out_dt) + sum);
    } else {
        tmp[idx] = sum;
    }
}

// Each warp processes four K values per lane and reduces a pair of
// outputs. Unroll independent table lookups to cover their latency.
template<int Split, bool ByteHalf = false>
__global__ void kiri_cuda_trellis_gemv(const TrellisLaunch p) {
    unsigned block = blockIdx.x;
    const TrellisSlice w = p.slice(block);
    const TrellisTile tile(p, w, block, Split > 1);
    constexpr unsigned Pairs = 8 / Split;
    const unsigned warp = threadIdx.x / 32;
    const unsigned pair = tile.offset + (blockIdx.y * Pairs + warp % Pairs) * 2;
    if (pair >= tile.rows) return;
    const unsigned n = tile.start + pair, bit = (pair / 2) * p.bits;
    const unsigned lane = threadIdx.x % 32;
    const unsigned shift = __ffs(p.group_size) - 1;
    float2 sum{};
    #pragma unroll 4
    for (unsigned k = lane * 4 + (warp / Pairs) * 128; k < p.K; k += 128 * Split) {
        const uint4 code = tile.indices(bit, k, p.mask);
        const auto* lut = reinterpret_cast<const __half2*>(p.lut);
        const float2 a = __half22float2(lut[code.x]), b = __half22float2(lut[code.y]);
        const float2 c = __half22float2(lut[code.z]), d = __half22float2(lut[code.w]);
        const unsigned g = k >> shift;
        const float s0 = trellis_scale<ByteHalf>(p, w, n, g);
        const float s1 = Split > 1 || pair + 1 < tile.rows ? trellis_scale<ByteHalf>(p, w, n + 1, g) : 0.f;
        const float4 x = ByteHalf || p.x_dt == KIRI_DTYPE_F32 ? reinterpret_cast<const float4*>(p.x)[k / 4] :
            make_float4(load_f32_d(p.x, k, p.x_dt), load_f32_d(p.x, k + 1, p.x_dt),
                        load_f32_d(p.x, k + 2, p.x_dt), load_f32_d(p.x, k + 3, p.x_dt));
        sum.x = fmaf(s0, x.x * a.x + x.y * b.x + x.z * c.x + x.w * d.x, sum.x);
        sum.y = fmaf(s1, x.x * a.y + x.y * b.y + x.z * c.y + x.w * d.y, sum.y);
    }
    #pragma unroll
    for (unsigned d = 16; d; d >>= 1) {
        sum.x += __shfl_down_sync(0xffffffffu, sum.x, d);
        sum.y += __shfl_down_sync(0xffffffffu, sum.y, d);
    }
    if constexpr (Split > 1) {
        __shared__ float2 partial[8];
        if (!lane) partial[warp] = sum;
        __syncthreads();
        if (warp >= Pairs) return;
        #pragma unroll
        for (unsigned i = 1; i < Split; ++i) {
            sum.x += partial[warp + Pairs * i].x;
            sum.y += partial[warp + Pairs * i].y;
        }
    }
    if (!lane) {
        trellis_store(p, w, 0, n, sum.x * kiri::trellis::kIh4Scale);
        if (pair + 1 < tile.rows) trellis_store(p, w, 0, n + 1, sum.y * kiri::trellis::kIh4Scale);
    }
}

// One warp per row pair. Reduce once across K, not once per scale group.
// Also handles arbitrary group boundaries and devices without tensor cores.
template<int Rows, bool Ih4>
__global__ void kiri_cuda_trellis_dot(const TrellisLaunch p) {
    unsigned block = blockIdx.x;
    const TrellisSlice w = p.slice(block);
    const TrellisTile tile(p, w, block);
    const unsigned pair = tile.offset + 2 * (threadIdx.x / 32);
    const unsigned m = (blockIdx.y + blockIdx.z * gridDim.y) * Rows;
    if (pair >= tile.rows || m >= p.M) return;
    const unsigned n = tile.start + pair;
    const unsigned bit = (pair / 2) * p.bits;
    const unsigned lane = threadIdx.x % 32;
    float2 result[Rows]{};
    for (unsigned g = 0; g < p.groups; ++g) {
        const unsigned begin = g * p.group_size;
        const unsigned end = min(p.K, begin + p.group_size);
        float2 dot[Rows]{};
        #pragma unroll 2
        for (unsigned k = begin + lane; k < end; k += 32) {
            const unsigned idx = tile.index(bit, k, p.mask);
            float2 v;
            if constexpr (Ih4) v = __half22float2(reinterpret_cast<const __half2*>(p.lut)[idx]);
            else v = reinterpret_cast<const float2*>(p.lut)[idx];
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float a = load_f32_d(p.x, size_t(min(m + r, p.M - 1)) * p.K + k, p.x_dt);
                dot[r].x = fmaf(a, v.x, dot[r].x);
                dot[r].y = fmaf(a, v.y, dot[r].y);
            }
        }
        const float s0 = trellis_scale(p, w, n, g);
        const float s1 = pair + 1 < tile.rows ? trellis_scale(p, w, n + 1, g) : 0.f;
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            result[r].x = fmaf(s0, dot[r].x, result[r].x);
            result[r].y = fmaf(s1, dot[r].y, result[r].y);
        }
    }
    constexpr float norm = Ih4 ? kiri::trellis::kIh4Scale : 1.f;
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float2 sum = result[r];
        #pragma unroll
        for (unsigned d = 16; d; d >>= 1) {
            sum.x += __shfl_down_sync(0xffffffffu, sum.x, d);
            sum.y += __shfl_down_sync(0xffffffffu, sum.y, d);
        }
        if (!lane && m + r < p.M) {
            trellis_store(p, w, m + r, n, norm * sum.x);
            if (pair + 1 < tile.rows) trellis_store(p, w, m + r, n + 1, norm * sum.y);
        }
    }
}

// A float has at most 24 significant bits. Splitting it into nonoverlapping
// BF16 terms keeps the FP32 exponent range and avoids rounding all inputs
// to a single half. FP16/BF16 activations need just one pair of MMAs.
__device__ __forceinline__ unsigned trellis_bf_pair(float x, float y) {
    return __byte_perm(__float_as_uint(x), __float_as_uint(y), 0x7632);
}

__device__ __forceinline__ uint2 trellis_fragment(float4 a) {
    return make_uint2(trellis_bf_pair(a.x, a.y), trellis_bf_pair(a.z, a.w));
}

__device__ __forceinline__ float4 trellis_remainder(float4 a) {
    a.x -= __uint_as_float(__float_as_uint(a.x) & 0xffff0000u);
    a.y -= __uint_as_float(__float_as_uint(a.y) & 0xffff0000u);
    a.z -= __uint_as_float(__float_as_uint(a.z) & 0xffff0000u);
    a.w -= __uint_as_float(__float_as_uint(a.w) & 0xffff0000u);
    return a;
}

// A short last scale group may end in the middle of an MMA fragment.
// Zero-fill its activations and preserve the bits of FP16/BF16 elements.
template<int DT, bool Packed64>
__device__ __forceinline__ auto trellis_input4(const TrellisLaunch& p, unsigned m, unsigned k, unsigned count) {
    const size_t i = size_t(Packed64 ? m : min(m, p.M - 1)) * p.K + k;
    if constexpr (DT == KIRI_DTYPE_F32) {
        if (Packed64 || (count == 4 && i % 4 == 0)) return reinterpret_cast<const float4*>(p.x)[i / 4];
        const auto* x = reinterpret_cast<const float*>(p.x);
        return make_float4(count ? x[i] : 0.f, count > 1 ? x[i + 1] : 0.f,
                           count > 2 ? x[i + 2] : 0.f, count > 3 ? x[i + 3] : 0.f);
    } else {
        if (Packed64 || (count == 4 && i % 4 == 0)) return reinterpret_cast<const uint2*>(p.x)[i / 4];
        const auto* x = reinterpret_cast<const uint16_t*>(p.x);
        return make_uint2((count ? x[i] : 0u) | (count > 1 ? unsigned(x[i + 1]) << 16 : 0u),
                          (count > 2 ? x[i + 2] : 0u) | (count > 3 ? unsigned(x[i + 3]) << 16 : 0u));
    }
}

template<int DT, int Warps, bool Packed64 = false>
__global__ void __launch_bounds__(32 * Warps, 6) kiri_cuda_trellis_mma(const TrellisLaunch p) {
    unsigned block = blockIdx.x;
    const TrellisSlice w = p.slice(block);
    const TrellisTile tile(p, w, block, Packed64);
    const unsigned m0 = (blockIdx.y + blockIdx.z * gridDim.y) * 16;
    if (m0 >= p.M) return;
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned row = lane / 4, col = lane % 4;
    const unsigned m = m0 + row;
    // Each lane group reads one overlapping codeword and supplies both
    // even and odd columns of a 16x16 output tile. Mask only at the store.
    const unsigned pair = tile.offset / 2 + row;
    const unsigned bit = (Packed64 ? pair : min(pair, (tile.rows - 1) / 2)) * p.bits;
    const unsigned n = tile.offset + 4 * col;
    float4 result[2]{};
    for (unsigned g = warp; g < p.groups; g += Warps) {
        float sc[4];
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned r = Packed64 ? n + i : min(n + i, tile.rows - 1);
            sc[i] = trellis_scale<Packed64>(p, w, tile.start + r, g);
        }
        float4 dot[2]{};
        const unsigned k0 = g * (Packed64 ? 64u : p.group_size);
        const unsigned group_size = Packed64 ? 64u : min(p.K - k0, p.group_size);
        #pragma unroll (Packed64 ? 4 : 1)
        for (unsigned t = 0; t < group_size; t += 16) {
            const unsigned k = k0 + t + 4 * col;
            const unsigned count = Packed64 ? 4u : min(4u, p.K - min(k, p.K));
            const uint4 code = count == 4 ? tile.indices(bit, k, p.mask) :
                make_uint4(count ? tile.index(bit, k, p.mask) : 0u,
                           count > 1 ? tile.index(bit, k + 1, p.mask) : 0u,
                           count > 2 ? tile.index(bit, k + 2, p.mask) : 0u, 0u);
            unsigned q[4] = {code.x, code.y, code.z, code.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                q[j] = reinterpret_cast<const unsigned*>(p.lut)[q[j]];
                if constexpr (DT != KIRI_DTYPE_F16) q[j] = int_pair_bf16(q[j]);
            }
            const uint2 even = make_uint2(__byte_perm(q[0], q[1], 0x5410), __byte_perm(q[2], q[3], 0x5410));
            const uint2 odd  = make_uint2(__byte_perm(q[0], q[1], 0x7632), __byte_perm(q[2], q[3], 0x7632));
            auto x = trellis_input4<DT, Packed64>(p, m, k, count);
            auto y = trellis_input4<DT, Packed64>(p, m + 8, k, count);
            if constexpr (DT == KIRI_DTYPE_F32) {
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const uint2 a = trellis_fragment(x), b = trellis_fragment(y);
                    mma_16x8x16<true>(dot[0], a, b, even);
                    mma_16x8x16<true>(dot[1], a, b, odd);
                    x = trellis_remainder(x);
                    y = trellis_remainder(y);
                }
            } else {
                mma_16x8x16<DT == KIRI_DTYPE_BF16>(dot[0], x, y, even);
                mma_16x8x16<DT == KIRI_DTYPE_BF16>(dot[1], x, y, odd);
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            result[j].x = fmaf(dot[j].x, sc[j], result[j].x);
            result[j].y = fmaf(dot[j].y, sc[j + 2], result[j].y);
            result[j].z = fmaf(dot[j].z, sc[j], result[j].z);
            result[j].w = fmaf(dot[j].w, sc[j + 2], result[j].w);
        }
    }
    if constexpr (Warps > 1) {
        __shared__ float4 partial[Warps - 1][2][32];
        if (warp) {
            partial[warp - 1][0][lane] = result[0];
            partial[warp - 1][1][lane] = result[1];
        }
        __syncthreads();
        if (warp) return;
        #pragma unroll
        for (int i = 0; i < Warps - 1; ++i) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float4 v = partial[i][j][lane];
                result[j].x += v.x; result[j].y += v.y;
                result[j].z += v.z; result[j].w += v.w;
            }
        }
    }
    // A full aligned row needs one vector store per lane.
    if (p.out_dt == KIRI_DTYPE_F32 && !p.res && !p.act && !p.row_ptr &&
        ((w.N | tile.start) & 3) == 0 && n + 3 < tile.rows) {
        const unsigned j = tile.start + n;
        float4 bias{};
        if (w.bias) bias = make_float4(load_f32_d(w.bias, j, w.b_dt), load_f32_d(w.bias, j + 1, w.b_dt),
                                       load_f32_d(w.bias, j + 2, w.b_dt), load_f32_d(w.bias, j + 3, w.b_dt));
        const float f = kiri::trellis::kIh4Scale;
        auto* dst = reinterpret_cast<float4*>(w.out);
        if (m < p.M) dst[(size_t(m) * w.N + j) / 4] =
            make_float4(f * result[0].x + bias.x, f * result[1].x + bias.y,
                        f * result[0].y + bias.z, f * result[1].y + bias.w);
        if (m + 8 < p.M) dst[(size_t(m + 8) * w.N + j) / 4] =
            make_float4(f * result[0].z + bias.x, f * result[1].z + bias.y,
                        f * result[0].w + bias.z, f * result[1].w + bias.w);
        return;
    }
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        if (n + i >= tile.rows) break;
        const float4 v = result[i & 1];
        if (m < p.M) trellis_store(p, w, m, tile.start + n + i, (i < 2 ? v.x : v.y) * kiri::trellis::kIh4Scale);
        if (m + 8 < p.M) trellis_store(p, w, m + 8, tile.start + n + i, (i < 2 ? v.z : v.w) * kiri::trellis::kIh4Scale);
    }
}

inline uint32_t pow2_shift(uint32_t g) noexcept {
    if (g < 8u || (g & (g - 1u)) != 0u) return 0u;
    uint32_t s = 0u;
    while ((1u << s) < g) ++s;
    return s;
}

inline int group_cnt(int width, int group) noexcept {
    return (group <= 0) ? 1 : (1 + (width - 1) / group);
}

inline uint64_t fnv1a_step(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ull;
    return h;
}

struct CudaGlobalState {
    std::once_flag init_flag;
    bool available = false;
    int device_count = 0;
    int num_sms = 1;
    int l2_persist_max = 0;
    std::string dev_name = "unavailable";

    void ensure_init() noexcept {
        std::call_once(init_flag, [&]() {
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
                available = false;
                return;
            }
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
                available = false;
                return;
            }
            available = true;
            device_count = count;
            num_sms = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 1;
            l2_persist_max = prop.persistingL2CacheMaxSize;
            dev_name = prop.name[0] ? std::string(prop.name) : std::string("CUDA GPU");
        });
    }
};

CudaGlobalState& get_global() {
    static CudaGlobalState st;
    return st;
}

// CUDA tracks the active device per host thread. A session may be
// invoked from a different thread, or interleaved with another GPU.
// Single-device hosts do not need a CUDA call on the hot path.
struct DeviceScope {
    int previous = -1;
    bool valid = true;

    explicit DeviceScope(int device) noexcept {
        if (device < 0) return;
        int active;
        valid = cudaGetDevice(&active) == cudaSuccess;
        if (valid && active != device) {
            valid = cudaSetDevice(device) == cudaSuccess;
            if (valid) previous = active;
        }
    }
    ~DeviceScope() {
        if (previous >= 0) (void)cudaSetDevice(previous);
    }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
};

struct CudaOpBinding {
    uint8_t* w[8] = {};
    uint8_t* w_scale_row = nullptr;
    const uint8_t* trellis_lut = nullptr;
    const uint8_t* sparse[3] = {};
    bool packed_trellis = false;

    EmbeddingRows embedding_rows(const CompiledOp& op) const {
        if (!op.w_row_map) return {};
        return {reinterpret_cast<const int32_t*>(w[4]), unsigned(op.w_row_map->shape[0]), op.zipf_cold, op.zipf_scatter};
    }
    float* rope_inv_freq = nullptr;
    bool gpu_supported = false;
    bool packed_w4 = false;
    size_t licm_input = 0, licm_output = 0;
    bool compare_input = false;
    bool segmented = false; // shared storage or padding prevents a single grouped launch
};

// Only shape-dependent pointers and extents are baked into the graph.
// The request's prompt length, sample count and stops live in CudaStepState.
struct GreedyReplay {
    const uint8_t* logits;
    uint8_t* token;
    uint8_t* pos;
    uint32_t vocab, log_dt, tok_dt, pos_dt;
    int64_t max_len;
};

struct GraphCacheEntry {
    uint64_t key = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    uint32_t gpu_ops = 0;
    bool direct_output = false;
    unsigned kv_tile = 0;
    bool copy_io = false;
    cudaGraphNode_t projection = nullptr;
    uint8_t* sample_token = nullptr;
};

class CudaGraphBackend final : public kiri::hal::GraphBackend {
public:
    ~CudaGraphBackend() override {
        DeviceScope guard(device_);
        for (auto& entry : graph_cache_) {
            if (entry.exec) cudaGraphExecDestroy(entry.exec);
            if (entry.graph) cudaGraphDestroy(entry.graph);
        }
        graph_cache_.clear();
        if (stream_) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        for (uint8_t* p : d_kv_) {
            if (p) cudaFree(p);
        }
        d_kv_.clear();
        if (h_arena_) cudaFreeHost(h_arena_);
        if (d_arena_) cudaFree(d_arena_);
        if (d_weights_) cudaFree(d_weights_);
        if (d_licm_) cudaFree(d_licm_);
        for (auto* lut : e8_lut_) if (lut) cudaFree(lut);
        if (d_splitk_buf_) cudaFree(d_splitk_buf_);
        if (d_fwht_scratch_) cudaFree(d_fwht_scratch_);
        if (d_step_state_) cudaFree(d_step_state_);
        if (h_step_state_) cudaFreeHost(h_step_state_);
        if (d_out_tokens_) cudaFree(d_out_tokens_);
        if (d_dummy_) cudaFree(d_dummy_);
    }

    KiriBackendKind kind() const noexcept override { return KIRI_BACKEND_CUDA; }
    const char* name() const noexcept override { return "cuda"; }
    bool needs_cpu_workspace() const noexcept override { return total_cpu_fallback_ops_ != 0; }
    size_t device_scratch_bytes() const noexcept override { return scratch_bytes_; }
    size_t repacked_bytes() const noexcept override { return repacked_bytes_; }
    uint32_t gpu_ops_dispatched() const noexcept override { return gpu_ops_dispatched_; }
    uint32_t cpu_fallback_ops() const noexcept override { return cpu_fallback_ops_; }

    bool compile(KiriSession& sess, const KiriSessionOptions& opts, kiri::Str& err) override {
        CudaGlobalState& gs = get_global();
        gs.ensure_init();
        if (!gs.available) {
            err = "No CUDA device available";
            return false;
        }
        const int id = std::max(0, int(opts.device_id));
        if (id >= gs.device_count) {
            err = "CUDA device index out of range";
            return false;
        }
        device_ = gs.device_count > 1 ? id : -1;
        DeviceScope guard(device_);
        if (!guard.valid) {
            err = "Failed to select CUDA session device";
            return false;
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, id) == cudaSuccess) {
            num_sms_ = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : gs.num_sms;
            l2_persist_max_ = prop.persistingL2CacheMaxSize;
            // Check the image as well as the current device: when older
            // PTX is JIT compiled its target may lack MMA or grid waits.
            cudaFuncAttributes attr{};
            if (cudaFuncGetAttributes(&attr, kiri_cuda_w4_packed_gemv<1,1,false>) == cudaSuccess) {
                mma_ = attr.ptxVersion >= 75;
                tf32_ = attr.ptxVersion >= 80;
                pdl_ = prop.major >= 9 && attr.ptxVersion >= 90;
            }
        } else {
            num_sms_ = gs.num_sms;
            l2_persist_max_ = gs.l2_persist_max;
        }
        opts_ = opts;
        graph_cache_.reserve(8);

        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "cudaStreamCreateWithFlags failed";
            return false;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&d_dummy_), 64) != cudaSuccess) {
            err = "cudaMalloc dummy failed";
            return false;
        }
        cudaMemsetAsync(d_dummy_, 0, 64, stream_);

        // 1. Static GPU activation arena (host sess.arena stays allocated for I/O & fallback)
        const size_t arena_alloc = align_up_sz(sess.arena_bytes == 0 ? 64 : sess.arena_bytes, 256);
        if (cudaMalloc(reinterpret_cast<void**>(&d_arena_), arena_alloc) != cudaSuccess) {
            err = "cudaMalloc arena failed";
            return false;
        }
        cudaMemsetAsync(d_arena_, 0, arena_alloc, stream_);

        // 2. Static GPU KV-cache buffers
        d_kv_.resize(sess.kv_cache_slots.size(), nullptr);
        for (size_t i = 0; i < sess.kv_cache_slots.size(); ++i) {
            const size_t cap = align_up_sz(sess.kv_cache_slots[i].capacity_bytes == 0 ? 64 : sess.kv_cache_slots[i].capacity_bytes, 256);
            if (cudaMalloc(reinterpret_cast<void**>(&d_kv_[i]), cap) != cudaSuccess) {
                err = "cudaMalloc KV cache failed";
                return false;
            }
            cudaMemsetAsync(d_kv_[i], 0, cap, stream_);
        }

        scratch_bytes_ += 64 + sizeof(CudaStepState);

        // 3. Plan the upload of distinct weights and derived RoPE frequencies.
        // Plan the exact size before touching the payload. Fused linears leave
        // dead ops with their original TensorViews; these must not be uploaded.
        struct Upload { const TensorView* view; size_t offset; unsigned trellis_words; };
        std::vector<Upload> uploads;
        struct Codebook { size_t offset; unsigned seed, size; bool ih4; };
        std::unordered_map<uint64_t, Codebook> tables;
        auto codebook_key = [](const CompiledOp& op) {
            return (uint64_t(op.trellis_seed) << 32) | (unsigned(op.trellis_L) << 1) | op.trellis_codebook;
        };
        size_t staging_bytes = 0;
        std::unordered_map<const void*, size_t> upload_index;
        size_t largest_pin_off = 0;
        size_t largest_pin_bytes = 0;

        auto stage_weight = [&](const TensorView* tv, bool candidate_l2, size_t alignment = 128,
                                unsigned trellis_words = 0) -> size_t {
            if (!tv || !tv->ptr || tv->nbytes == 0) return SIZE_MAX;
            const auto [it, first] = upload_index.emplace(tv->ptr, uploads.size());
            const size_t off = first ? align_up_sz(staging_bytes, alignment) : uploads[it->second].offset;
            if (first) {
                staging_bytes = off + tv->nbytes;
                uploads.push_back({tv, off, trellis_words});
                repacked_bytes_ += tv->nbytes;
            } else if (uploads[it->second].trellis_words != trellis_words) {
                // A tied buffer must have the same stripe layout for all readers.
                uploads[it->second].trellis_words = 0;
            }
            // A tied embedding can be seen before its projection.
            if (candidate_l2 && tv->nbytes > largest_pin_bytes) {
                largest_pin_bytes = tv->nbytes;
                largest_pin_off = off;
            }
            return off;
        };

        std::vector<size_t> rope_off(sess.rope_tables.size(), SIZE_MAX);
        for (size_t i = 0; i < sess.rope_tables.size(); ++i) {
            const auto& tab = sess.rope_tables[i];
            const size_t off = align_up_sz(staging_bytes, 64);
            staging_bytes = off + tab.inv_freq.size() * sizeof(float);
            rope_off[i] = off;
        }

        // Collect offsets & track GPU support / scratch requirements
        std::vector<size_t> w_offs(sess.ops.size() * 8, SIZE_MAX);
        std::vector<size_t> sr_offs(sess.ops.size(), SIZE_MAX);
        size_t max_splitk_floats = 0;
        size_t max_fwht_scratch = 0;
        std::unordered_map<size_t, size_t> invariant_inputs;
        total_cpu_fallback_ops_ = 0;
        has_non_kv_runtime_shape_ops_ = false;
        bindings_.resize(sess.ops.size());
        uses_.resize(sess.graph.tensors.size());
        // Arena addresses are fixed, even when the shape changes on replay.
        auto index_io = [&](const auto& ids, std::vector<size_t>& order) {
            order.reserve(ids.size());
            for (int32_t id : ids) order.push_back(sess.graph.id_to_index.find(id)->second);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return sess.graph.tensors[a].arena_offset < sess.graph.tensors[b].arena_offset;
            });
        };
        index_io(sess.graph.input_ids, inputs_);
        index_io(sess.graph.output_ids, outputs_);
        for (size_t idx : outputs_) {
            ++uses_[idx];
            // Public cache outputs need an ordered device view for readback.
            // The lazy copy used by CPU sessions cannot see device KV storage.
            const int slot = sess.kv_by_tensor[idx];
            if (slot >= 0) sess.kv_cache_slots[size_t(slot)].layout.materialize = true;
        }

        for (size_t i = 0; i < sess.ops.size(); ++i) {
            const CompiledOp& op = sess.ops[i];
            if (op.kind != OpKind::Nop) {
                for (int j = 0; j < op.num_inputs; ++j) ++uses_[op.in_tensor_idx[j]];
            }
            if (op.kind == OpKind::LengthRegulate) has_non_kv_runtime_shape_ops_ = true;
            if (op.kind == OpKind::KvCacheUpdate) kv_ops_.push_back(i);
            bool sup = check_op_supported(op);
            if (op.kind == OpKind::Sdpa) {
                const auto& q = sess.graph.tensors[op.in_tensor_idx[0]].max_shape;
                const auto& v = sess.graph.tensors[op.in_tensor_idx[2]].max_shape;
                sup = sup && q.back() <= 256 && v.back() <= 256;
                const bool k_cache = sess.kv_by_tensor[op.in_tensor_idx[1]] >= 0;
                const bool v_cache = sess.kv_by_tensor[op.in_tensor_idx[2]] >= 0;
                // A captured cache has its full capacity during propagation.
                // If a second input depends on the *live* KV length, check
                // it after the append and dispatch on the same GPU stream.
                if (k_cache != v_cache || (k_cache && op.sdpa_has_mask &&
                        (op.w0 ? op.w0->shape.back() :
                         sess.graph.tensors[op.in_tensor_idx[3]].max_shape.back()) != 1))
                    has_non_kv_runtime_shape_ops_ = true;
            }
            if (sup && !op.w_row_map && (op.kind == OpKind::Embedding || op.kind == OpKind::E8Embedding)) {
                const size_t input = op.in_tensor_idx[0];
                if (std::find(inputs_.begin(), inputs_.end(), input) != inputs_.end())
                    embedding_ops_.push_back(i);
                else if (op.kind == OpKind::E8Embedding) sup = false;
            }
            bindings_[i].gpu_supported = sup;
            if (op.kind == OpKind::Nop || (op.kind == OpKind::Reshape && op.is_zero_copy_reshape)) {
                continue;
            }
            if (!sup) {
                // The fallback transfers operands from the activation arena.
                for (int j = 0; j < op.num_inputs; ++j) {
                    const int slot = sess.kv_by_tensor[op.in_tensor_idx[j]];
                    if (slot >= 0) sess.kv_cache_slots[size_t(slot)].layout.materialize = true;
                }
                total_cpu_fallback_ops_++;
                continue;
            }
            const bool l2_cand = (op.kind == OpKind::W4Linear || op.kind == OpKind::W8Linear);
            // Embeddings have no LRQ weights. Slot 4 can hold their shared row map.
            const TensorView* tvs[8] = {op.w0, op.w1, op.w2, op.w3, op.w_row_map ? op.w_row_map : op.w4,
                                        op.w5, op.w6, op.w7};
            if (op.kind == OpKind::TrellisLinear) {
                // Only the first projection needs the signs. All slices share
                // the same rotation, even when stored under different names.
                if (op.w2 && !op.flag0) w_offs[i * 8 + 2] = stage_weight(op.w2, false);
                if (op.w_sp_row_ptr) {
                    stage_weight(op.w_sp_row_ptr, false);
                    stage_weight(op.w_sp_col_idx, false);
                    stage_weight(op.w_sp_vals, false);
                }
                if (op.w3) {
                    for (int k = 3; k <= 6; ++k) w_offs[i * 8 + k] = stage_weight(tvs[k], false);
                    max_splitk_floats = std::max(max_splitk_floats, size_t(op.M) * op.R);
                }
                for (int h = 0; h < std::max(1, op.horiz_count); ++h) {
                    const size_t index = h ? op.horiz_ops[h] : i;
                    const auto& part = sess.ops[index];
                    const int tb = kiri::trellis::tile_bytes(op.trellis_tile_n, op.trellis_L, op.trellis_k_bits);
                    const bool pack = opts.enable_repack && op.K % 32 == 0 && tb % 2 == 0 && tb <= 256 &&
                                      (op.horiz_count ? op.horiz_N[h] : op.N) % op.trellis_tile_n == 0;
                    w_offs[index * 8] = stage_weight(part.w0, true, 128, pack ? tb / 2 : 0);
                    w_offs[index * 8 + 1] = stage_weight(part.w1, false);
                    w_offs[index * 8 + 7] = stage_weight(part.w7, false);
                    if (h) sr_offs[index] = stage_weight(part.w_scale_row, false);
                }
                const auto key = codebook_key(op);
                if (!tables.count(key)) {
                    const unsigned size = 1u << op.trellis_L;
                    const bool ih4 = op.trellis_codebook == kiri::trellis::kCodebookIh4;
                    const size_t bytes = size * (ih4 ? sizeof(__half2) : sizeof(float2));
                    const size_t off = align_up_sz(staging_bytes, 128);
                    tables.emplace(key, Codebook{off, op.trellis_seed, size, ih4});
                    staging_bytes = off + bytes;
                    repacked_bytes_ += bytes;
                }
            } else if (op.horiz_count) {
                // Make the pieces contiguous on the device, without a host
                // concatenation. A tied slice already staged elsewhere keeps
                // its original address and can still launch independently.
                for (int k = 0; k < 2; ++k) {
                    size_t next = 0;
                    for (int h = 0; h < op.horiz_count; ++h) {
                        const auto index = op.horiz_ops[h];
                        const auto& part = sess.ops[index];
                        const auto* tv = k ? part.w1 : part.w0;
                        const size_t offset = stage_weight(tv, k == 0, h ? 16 : 128);
                        w_offs[index * 8 + k] = offset;
                        if (h && offset != next) bindings_[i].segmented = true;
                        next = offset + tv->nbytes;
                    }
                }
            } else {
                for (int k = 0; k < 8; ++k) {
                    w_offs[i * 8 + k] = stage_weight(tvs[k], l2_cand && k == 0);
                }
            }
            sr_offs[i] = stage_weight(op.w_scale_row, false);
            if (op.kind == OpKind::W4Linear || op.kind == OpKind::W8Linear) {
                if (op.kind == OpKind::W4Linear && op.horiz_count == 2)
                    max_splitk_floats = std::max(max_splitk_floats, size_t(op.horiz_N[0]));
                if (op.kind == OpKind::W8Linear && op.N <= 3 * 32)
                    max_splitk_floats = std::max(max_splitk_floats, size_t(op.N));
                const uint32_t sk = choose_split_k(op.N, op.K);
                if (sk > 1u) {
                    const size_t need = static_cast<size_t>(sk) * static_cast<size_t>(op.N);
                    if (need > max_splitk_floats) max_splitk_floats = need;
                }
            } else if (op.kind == OpKind::LicmLinear) {
                const auto& slot = sess.licm_slots[op.licm_idx];
                auto entry = invariant_inputs.emplace(op.in_tensor_idx[0], licm_bytes_);
                bindings_[i].licm_input = entry.first->second;
                bindings_[i].compare_input = entry.second;
                if (entry.second) licm_bytes_ += sizeof(LicmState) + align_up_sz(slot.max_x_bytes, 16);
                bindings_[i].licm_output = licm_bytes_;
                licm_bytes_ += align_up_sz(slot.max_y_bytes, 16);
            } else if (op.kind == OpKind::AffineBypassFfn && op.w0) {
                // A slice can be longest below the maximum input length.
                const size_t rows = sess.graph.tensors[op.in_tensor_idx[0]].numel() / op.K;
                max_splitk_floats = std::max(max_splitk_floats, rows * op.R);
            } else if (op.kind == OpKind::Sdpa) {
                // Split-K and split-KV operations are ordered on the same stream.
                // Size for the maximum shape; smaller dynamic heads use the prefix.
                const auto& q = sess.graph.tensors[op.in_tensor_idx[0]].max_shape;
                const auto& v = sess.graph.tensors[op.in_tensor_idx[2]].max_shape;
                const size_t h = q[q.size() - 3];
                const size_t heads = (q.size() == 4 ? q[0] : 1) * h;
                if ((q.back() == 64 || q.back() == 128) && q.back() == v.back() && h <= 1024)
                    max_kv_heads_ = std::max(max_kv_heads_, h);
                // A large batch already provides independent work. Bound the
                // number of partial rows by the device's resident CTA budget.
                const size_t rows = std::min(heads * kMaxKvSplits, align_up_sz(size_t(3) * num_sms_, kMaxKvSplits));
                const size_t stride = align_up_sz(v.back(), 32) + 2;
                max_splitk_floats = std::max(max_splitk_floats, rows * stride);
            } else if (op.kind == OpKind::TrellisLinear) {
                if (op.w2 != nullptr && !op.flag0) {
                    const size_t need = sess.graph.tensors[op.in_tensor_idx[0]].numel() * sizeof(float);
                    if (need > max_fwht_scratch) max_fwht_scratch = need;
                }
            } else if (op.kind == OpKind::E8Linear || op.kind == OpKind::E8Embedding) {
                if (op.k_level <= 4 && !upload_e8_lut(op.k_level)) {
                    bindings_[i].gpu_supported = false;
                    total_cpu_fallback_ops_++;
                } else if (op.kind == OpKind::E8Linear && op.w2 && !op.flag0) {
                    const size_t need = sess.graph.tensors[op.in_tensor_idx[0]].numel() * dtype_nbytes(op.in_dtypes[0]);
                    if (need > max_fwht_scratch) max_fwht_scratch = need;
                }
            }
        }

        for (const auto& slot : sess.kv_cache_slots) {
            if (slot.layout.materialize) has_non_kv_runtime_shape_ops_ = true;
        }

        // A shared view gets a single physical representation. Use the packed
        // layout only when *every* live reader understands it.
        std::unordered_map<const void*, bool> pack_w4;
        if (opts.enable_repack) {
            for (const auto& op : sess.ops) {
                if (can_pack_projection(op)) {
                    pack_w4.emplace(op.w0->ptr, true);
                    for (int h = 1; h < op.horiz_count; ++h)
                        pack_w4.emplace(sess.ops[op.horiz_ops[h]].w0->ptr, true);
                }
            }
            for (const auto& op : sess.ops) {
                if (op.kind == OpKind::Nop) continue;
                const TensorView* tvs[] = {op.w0, op.w1, op.w2, op.w3, op.w4, op.w5, op.w6, op.w7};
                for (int k = 0; k < 8; ++k) {
                    if (!tvs[k]) continue;
                    if (k == 0 && (op.kind == OpKind::W4Linear || op.kind == OpKind::Embedding) &&
                        op.K % kW4PackCols == 0) continue;
                    pack_w4.erase(tvs[k]->ptr);
                }
                for (int h = 1; h < op.horiz_count; ++h) {
                    const auto& part = sess.ops[op.horiz_ops[h]];
                    pack_w4.erase(part.w1->ptr);
                    if (op.kind != OpKind::W4Linear || op.K % kW4PackCols)
                        pack_w4.erase(part.w0->ptr);
                }
            }
        }

        if (staging_bytes) {
            // Copy directly from each immutable view. A model-sized pageable
            // staging vector costs two additional host memory passes. Merge
            // adjacent file views when device alignment also permits it.
            const size_t wsz = align_up_sz(staging_bytes, 256);
            if (cudaMalloc(reinterpret_cast<void**>(&d_weights_), wsz) != cudaSuccess) {
                err = "cudaMalloc weights failed";
                return false;
            }
            for (size_t i = 0; i < uploads.size();) {
                const auto& u = uploads[i++];
                size_t bytes = u.view->nbytes;
                while (i < uploads.size() && uploads[i].offset == u.offset + bytes &&
                       uintptr_t(uploads[i].view->ptr) == uintptr_t(u.view->ptr) + bytes)
                    bytes += uploads[i++].view->nbytes;
                if (cudaMemcpyAsync(d_weights_ + u.offset, u.view->ptr, bytes,
                                    cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                    err = "cudaMemcpy weights H2D failed";
                    return false;
                }
            }
            // Only frequency tables require host-side type conversion.
            std::vector<float> freq;
            for (const auto& tab : sess.rope_tables)
                for (double value : tab.inv_freq) freq.push_back(static_cast<float>(value));
            size_t pos = 0;
            for (size_t i = 0; i < sess.rope_tables.size(); ++i) {
                const auto count = sess.rope_tables[i].inv_freq.size();
                if (count && cudaMemcpyAsync(d_weights_ + rope_off[i], freq.data() + pos, count * sizeof(float),
                                              cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                    err = "cudaMemcpy RoPE H2D failed";
                    return false;
                }
                pos += count;
            }
            for (const auto& entry : tables) {
                const auto& tab = entry.second;
                kiri_cuda_trellis_table<<<(tab.size + 127) / 128, 128, 0, stream_>>>(
                    d_weights_ + tab.offset, tab.seed, tab.size, tab.ih4);
            }
            // Order in-place repacking after DMA on the same stream.
            for (const auto& u : uploads) {
                if (u.trellis_words) {
                    const unsigned words = u.trellis_words;
                    const size_t stripes = (u.view->nbytes - 4) / (64 * words);
                    kiri_cuda_trellis_pack<<<stripes, 128, words * 64, stream_>>>(
                        reinterpret_cast<uint16_t*>(d_weights_ + u.offset), words);
                }
                if (!pack_w4.count(u.view->ptr)) continue;
                const size_t count = u.view->nbytes / sizeof(uint4);
                kiri_cuda_pack_w4<<<(count + 127) / 128, 128, 0, stream_>>>(
                    reinterpret_cast<uint4*>(d_weights_ + u.offset), count);
            }
            if (cudaStreamSynchronize(stream_) != cudaSuccess) {
                err = "CUDA weight preparation failed";
                return false;
            }
        }

        for (size_t i = 0; i < sess.ops.size(); ++i) {
            for (int k = 0; k < 8; ++k) {
                const size_t off = w_offs[i * 8 + k];
                bindings_[i].w[k] = (off != SIZE_MAX && d_weights_) ? (d_weights_ + off) : d_dummy_;
            }
            bindings_[i].w_scale_row = (sr_offs[i] != SIZE_MAX && d_weights_) ? (d_weights_ + sr_offs[i]) : d_dummy_;
            bindings_[i].packed_w4 = sess.ops[i].w0 && pack_w4.count(sess.ops[i].w0->ptr);
            if (sess.ops[i].w0 && !tables.empty()) {
                const auto t = upload_index.find(sess.ops[i].w0->ptr);
                bindings_[i].packed_trellis = t != upload_index.end() && uploads[t->second].trellis_words;
            }
            const auto& op = sess.ops[i];
            if (op.kind == OpKind::TrellisLinear && bindings_[i].gpu_supported) {
                bindings_[i].trellis_lut = d_weights_ + tables.at(codebook_key(op)).offset;
                if (op.w_sp_row_ptr) {
                    const TensorView* csr[] = {op.w_sp_row_ptr, op.w_sp_col_idx, op.w_sp_vals};
                    for (int j = 0; j < 3; ++j)
                        bindings_[i].sparse[j] = csr[j]->nbytes
                            ? d_weights_ + uploads[upload_index.at(csr[j]->ptr)].offset : d_dummy_;
                }
            }
            for (int h = 1; h < op.horiz_count; ++h) {
                const auto& part = sess.ops[op.horiz_ops[h]];
                if (bindings_[i].packed_w4 != bool(pack_w4.count(part.w0->ptr)))
                    bindings_[i].segmented = true;
            }
            const int rti = op.rope_table_idx;
            if (rti >= 0 && static_cast<size_t>(rti) < rope_off.size() && rope_off[static_cast<size_t>(rti)] != SIZE_MAX && d_weights_) {
                bindings_[i].rope_inv_freq = reinterpret_cast<float*>(d_weights_ + rope_off[static_cast<size_t>(rti)]);
            }
        }

        // 4. RTX 5090 / Hopper / Ampere L2 persistence pinning (largest W4/W8 matrix, e.g. lm_head)
        if (opts.enable_l2_pin != 0 && l2_persist_max_ > 0 && d_weights_ && largest_pin_bytes > 0) {
            const size_t pin_bytes = std::min(largest_pin_bytes, static_cast<size_t>(l2_persist_max_));
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes) == cudaSuccess) {
                cudaStreamAttrValue attr{};
                attr.accessPolicyWindow.base_ptr = d_weights_ + largest_pin_off;
                attr.accessPolicyWindow.num_bytes = pin_bytes;
                attr.accessPolicyWindow.hitRatio = 1.0f;
                attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
                (void)cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
            }
        }

        if (!kv_ops_.empty() && !total_cpu_fallback_ops_ && !has_non_kv_runtime_shape_ops_ &&
            opts.enable_graph_capture) {
            if (cudaMalloc(&d_out_tokens_, (kTokenChunk + kStopCap) * sizeof(int64_t)) != cudaSuccess) {
                err = "Failed to allocate CUDA token buffer";
                return false;
            }
            scratch_bytes_ += (kTokenChunk + kStopCap) * sizeof(int64_t);
            d_stop_ids_ = d_out_tokens_ + kTokenChunk;
            max_splitk_floats = std::max(max_splitk_floats, 512 * sizeof(BestToken) / sizeof(float));
        }
        if (max_splitk_floats > 0) {
            const size_t query_offset = align_up_sz(max_splitk_floats, 32);
            const size_t scratch_floats = query_offset + max_kv_heads_ * 128;
            if (cudaMalloc(&d_splitk_buf_, scratch_floats * sizeof(float)) != cudaSuccess) {
                err = "cudaMalloc splitk buffer failed";
                return false;
            }
            scratch_bytes_ += scratch_floats * sizeof(float);
            splitk_floats_ = query_offset;
            d_query_ = d_splitk_buf_ + query_offset;
        }
        if (licm_bytes_) {
            scratch_bytes_ += licm_bytes_;
            if (cudaMalloc(&d_licm_, licm_bytes_) != cudaSuccess ||
                cudaMemsetAsync(d_licm_, 0, licm_bytes_, stream_) != cudaSuccess) {
                err = "CUDA invariant projection cache allocation failed";
                return false;
            }
        }
        if (max_fwht_scratch > 0) {
            scratch_bytes_ += align_up_sz(max_fwht_scratch, 256);
            if (cudaMalloc(reinterpret_cast<void**>(&d_fwht_scratch_), align_up_sz(max_fwht_scratch, 256)) != cudaSuccess) {
                err = "cudaMalloc fwht scratch failed";
                return false;
            }
        }
        if (cudaMalloc(reinterpret_cast<void**>(&d_step_state_), sizeof(CudaStepState)) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&h_step_state_), sizeof(CudaStepState), cudaHostAllocDefault) != cudaSuccess) {
            err = "Failed to allocate CudaStepState";
            return false;
        }
        std::memset(h_step_state_, 0, sizeof(CudaStepState));
        if (cudaMemsetAsync(d_step_state_, 0, sizeof(CudaStepState), stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "Initializing CUDA step state failed";
            return false;
        }

        // Let the C API write inputs and read outputs directly in pinned memory.
        // Bound the amount of page-locked RAM; larger arenas use the normal allocator.
        if (!sess.arena && arena_alloc <= (64u << 20)) {
            if (cudaHostAlloc(&h_arena_, arena_alloc, cudaHostAllocMapped) == cudaSuccess) {
                std::memset(h_arena_, 0, arena_alloc);
                sess.arena = h_arena_;
                sess.arena_owned_by_backend = true;
                if (prop.canMapHostMemory &&
                    cudaHostGetDevicePointer(&mapped_arena_, h_arena_, 0) != cudaSuccess) {
                    mapped_arena_ = nullptr;
                    (void)cudaGetLastError();
                }
            } else {
                (void)cudaGetLastError();
            }
        }

        return true;
    }

    int reset_state(KiriSession&) override {
        DeviceScope guard(device_);
        if (!guard.valid) return KIRI_ERR_INTERNAL;
        if (h_step_state_) {
            std::memset(h_step_state_, 0, sizeof(CudaStepState));
        }
        if (d_step_state_ && cudaMemsetAsync(d_step_state_, 0, sizeof(CudaStepState), stream_) != cudaSuccess)
            return KIRI_ERR_INTERNAL;
        if (d_licm_ && cudaMemsetAsync(d_licm_, 0, licm_bytes_, stream_) != cudaSuccess) return KIRI_ERR_INTERNAL;
        // NOTE: Keep captured cudaGraphExec_t intact so next generation replays immediately!
        return KIRI_OK;
    }

    int run(KiriSession& sess) override {
        DeviceScope guard(device_);
        if (!guard.valid) return KIRI_ERR_INTERNAL;
        // Validate host-provided indices before any cache writes, without
        // introducing an error flag or an extra device synchronization.
        for (size_t i : embedding_ops_) {
            const auto& op = sess.ops[i];
            const size_t input = op.in_tensor_idx[0];
            const auto* x = sess.arena + sess.graph.tensors[input].arena_offset;
            const auto count = sess.runtime_shapes[input].numel();
            for (int64_t j = 0; j < count; ++j) {
                const int64_t value = op.in_dtypes[0] == KIRI_DTYPE_I64
                    ? reinterpret_cast<const int64_t*>(x)[j] : reinterpret_cast<const int32_t*>(x)[j];
                if (value < 0 || value >= op.N) return KIRI_ERR_INVALID_ARG;
            }
        }
        gpu_ops_dispatched_ = 0;
        cpu_fallback_ops_ = 0;

        bool can_capture = opts_.enable_graph_capture && !total_cpu_fallback_ops_ &&
                           !has_non_kv_runtime_shape_ops_;
        const uint64_t key = compute_shape_key(sess);
        if (can_capture) {
            if (!prepare_shapes(sess, key)) return KIRI_ERR_SHAPE;
            for (size_t i : kv_ops_) {
                const auto& op = sess.ops[i];
                const auto& slot = sess.kv_cache_slots[static_cast<size_t>(op.kv_slot_idx)];
                const auto& first = sess.kv_cache_slots[0];
                if (slot.layout.materialize || slot.max_len != first.max_len ||
                    slot.cur_len != first.cur_len || slot.layout.start != first.layout.start ||
                    (slot.cur_len && !same_kv_shape(sess, op, slot)) ||
                    op.in_axis_dim != sess.ops[kv_ops_[0]].in_axis_dim) {
                    can_capture = false;
                    break;
                }
                if (!slot.ring && op.in_axis_dim > slot.max_len - slot.cur_len) return KIRI_ERR_SHAPE;
            }
        }
        if (!can_capture) {
            shapes_ready_ = false;
            if (!sess.has_runtime_shape_ops && sess.shapes_dirty) {
                if (!kiri::propagate_runtime_shapes_cpu(sess)) return KIRI_ERR_SHAPE;
                sess.shapes_dirty = false;
            }
        }

        // Page-locked I/O has stable lifetime and addresses, just like the
        // device arena. Include DMA in a replay instead of enqueueing each
        // tiny transfer separately on every invocation.
        const bool copy_io = can_capture && h_arena_;

        // Sync device step state from host KV metadata before launch
        if (can_capture && !kv_ops_.empty()) {
            const auto& kv0 = sess.kv_cache_slots[0];
            const int64_t t_new = sess.ops[kv_ops_[0]].in_axis_dim;
            const int64_t prev = kv0.cur_len;
            const int64_t max_len = kv0.max_len;
            const int64_t pos = (t_new >= max_len) ? 0 : ((kv0.layout.start + prev) % max_len);
            h_step_state_->kv_pos = pos;
            h_step_state_->kv_len = min_val(max_len, prev + t_new);
            h_step_state_->kv_start = (h_step_state_->kv_len == max_len) ? ((pos + min_val(t_new, max_len)) % max_len) : kv0.layout.start;
        }
        if (!copy_io && !copy_inputs(sess, can_capture)) {
            sess.last_error = "CUDA input transfer failed";
            return KIRI_ERR_INTERNAL;
        }

        int rc = KIRI_OK;
        bool direct_output = false;
        if (can_capture) {
            direct_output = can_write_direct(sess);
            const unsigned warps = kv_ops_.empty() ? 0 : decode_tile(h_step_state_->kv_len);
            cudaGraphExec_t exec = get_or_capture_graph(sess, key, rc, direct_output, warps, copy_io);
            if (rc != KIRI_OK) return rc;
            if (cudaGraphLaunch(exec, stream_) != cudaSuccess) {
                sess.last_error = "cudaGraphLaunch failed";
                return KIRI_ERR_INTERNAL;
            }
            sync_host_kv_metadata(sess);
        } else {
            rc = launch_all_ops(sess, false);
            if (rc != KIRI_OK) {
                // The first projection may have updated a shared LICM input
                // before a later projection could refresh its cached output.
                if (d_licm_ && cudaMemsetAsync(d_licm_, 0, licm_bytes_, stream_) != cudaSuccess)
                    return KIRI_ERR_INTERNAL;
                if (cudaStreamSynchronize(stream_) != cudaSuccess) return KIRI_ERR_INTERNAL;
                return rc;
            }
            if (sess.has_runtime_shape_ops) sess.shapes_dirty = false;
        }

        if (!copy_io && !direct_output && !copy_outputs(sess)) {
            sess.last_error = "CUDA output transfer failed";
            return KIRI_ERR_INTERNAL;
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            sess.last_error = "cudaStreamSynchronize failed";
            return KIRI_ERR_INTERNAL;
        }
        return KIRI_OK;
    }

    // Greedy decode. A graph replay consumes a token and argmax feeds back the next.
    int generate(
        KiriSession& sess,
        const int64_t* prompt_ids,
        int prompt_len,
        const KiriGenerateConfig& cfg,
        int64_t* out_tokens,
        int* out_num_tokens
    ) override {
        DeviceScope guard(device_);
        if (!guard.valid) return KIRI_ERR_INTERNAL;
        if (cfg.temperature > 0.f || !d_out_tokens_ || sess.state_invalid ||
            cfg.num_stop_ids > kStopCap || cfg.num_stop_ids < 0 ||
            sess.graph.output_ids.size() != 1) return KIRI_ERR_UNSUPPORTED;
        if (cfg.num_stop_ids && !cfg.stop_ids) return KIRI_ERR_INVALID_ARG;

        const char* tok_name = (cfg.token_input && cfg.token_input[0]) ? cfg.token_input : "input_ids";
        const char* pos_name = (cfg.pos_input && cfg.pos_input[0]) ? cfg.pos_input : nullptr;
        const char* log_name = (cfg.logits_output && cfg.logits_output[0]) ? cfg.logits_output : "logits";
        auto tit = sess.input_name_to_idx.find(tok_name);
        auto oit = sess.output_name_to_idx.find(log_name);
        if (tit == sess.input_name_to_idx.end() || oit == sess.output_name_to_idx.end())
            return KIRI_ERR_NOT_FOUND;

        const auto& token = sess.graph.tensors[tit->second];
        const auto& log = sess.graph.tensors[oit->second];
        if (sess.graph.input_ids.size() != (pos_name ? 2u : 1u) ||
            !is_gpu_float(log.dtype) || log.max_shape.empty()) return KIRI_ERR_UNSUPPORTED;
        const auto& first = sess.kv_cache_slots[0];
        const int64_t max_len = first.max_len;
        const int64_t steps = int64_t(prompt_len) + std::max(0, cfg.max_new_tokens - 1);
        for (const auto& slot : sess.kv_cache_slots) {
            if (slot.layout.materialize || slot.cur_len != first.cur_len ||
                slot.layout.start != first.layout.start || slot.layout.position != first.layout.position ||
                slot.max_len != max_len ||
                (!slot.ring && steps > max_len - first.cur_len)) return KIRI_ERR_UNSUPPORTED;
        }

        // Bind the same one-token shapes as the generic generator. The model
        // may have symbolic S and T_kv even though every replay decodes S=1.
        int64_t one[KIRI_MAX_RANK];
        std::fill_n(one, KIRI_MAX_RANK, int64_t(1));
        int rc = kiri_session_set_input(&sess, tok_name, prompt_ids, KIRI_DTYPE_I64,
                                        one, static_cast<int>(token.max_shape.size()));
        if (rc != KIRI_OK) return rc;
        const int64_t start_pos = first.layout.position;
        uint8_t* pos_ptr = nullptr;
        const uint8_t* host_pos = nullptr;
        uint32_t pos_dt = 6u;
        if (pos_name) {
            auto pit = sess.input_name_to_idx.find(pos_name);
            if (pit == sess.input_name_to_idx.end()) return KIRI_ERR_NOT_FOUND;
            if (pit->second == tit->second) return KIRI_ERR_UNSUPPORTED;
            const auto& pos = sess.graph.tensors[pit->second];
            rc = kiri_session_set_input(&sess, pos_name, &start_pos, KIRI_DTYPE_I64,
                                        one, static_cast<int>(pos.max_shape.size()));
            if (rc != KIRI_OK) return rc;
            host_pos = sess.arena + pos.arena_offset;
            pos_ptr = d_arena_ + pos.arena_offset;
            pos_dt = static_cast<uint32_t>(pos.dtype);
        }
        for (auto& dim : sess.sym_dims) dim.bound = false;
        for (int32_t id : sess.graph.input_ids) {
            const auto& map = sess.tensor_sym_maps[sess.graph.id_to_index.find(id)->second];
            for (int i = 0; i < map.ndim; ++i) {
                if (map.sym_idx[i] < 0) continue;
                auto& sym = sess.sym_dims[static_cast<size_t>(map.sym_idx[i])];
                sym.cur_val = 1;
                sym.bound = true;
            }
        }
        const uint64_t key = compute_shape_key(sess);
        if (!prepare_shapes(sess, key)) return KIRI_ERR_SHAPE;
        for (size_t i : kv_ops_) {
            const auto& op = sess.ops[i];
            const auto& slot = sess.kv_cache_slots[size_t(op.kv_slot_idx)];
            if (op.in_axis_dim != 1 || (slot.cur_len && !same_kv_shape(sess, op, slot)))
                return KIRI_ERR_UNSUPPORTED;
        }
        const size_t vocab = static_cast<size_t>(log.max_shape.back());
        const size_t elements = static_cast<size_t>(sess.runtime_shapes[oit->second].numel());
        if (!vocab || elements < vocab || vocab > INT32_MAX) return KIRI_ERR_UNSUPPORTED;

        for (size_t i : embedding_ops_) {
            const auto& op = sess.ops[i];
            if (op.in_tensor_idx[0] != tit->second || vocab > size_t(op.N)) return KIRI_ERR_UNSUPPORTED;
            for (int j = 0; j < prompt_len; ++j)
                if (prompt_ids[j] < 0 || prompt_ids[j] >= op.N) return KIRI_ERR_INVALID_ARG;
        }

        uint8_t* tok_ptr = d_arena_ + token.arena_offset;
        const auto* logits = d_arena_ + log.arena_offset + (elements - vocab) * dtype_nbytes(log.dtype);
        const GreedyReplay greedy{logits, tok_ptr, pos_ptr, uint32_t(vocab), uint32_t(log.dtype),
                                  uint32_t(token.dtype), pos_dt, max_len};

        // Batch a non-wrapping causal prompt into one GEMM graph. Capture
        // with the full input shape, then restore one-token shapes before
        // acquiring any decode handles. The final-token output is unchanged.
        cudaGraphExec_t prefill = nullptr;
        if (tf32_ && tit->second == sess.prefill_input && prompt_len >= 6 && prompt_len <= token.max_shape.back() &&
            first.layout.start == 0 && prompt_len <= max_len - first.cur_len) {
            const int ndim = int(token.max_shape.size());
            auto& sym = sess.sym_dims[sess.tensor_sym_maps[tit->second].sym_idx[ndim - 1]];
            auto bind = [&](int n) {
                one[ndim - 1] = n;
                sym.cur_val = n;
                return kiri_session_set_input(&sess, tok_name, prompt_ids, KIRI_DTYPE_I64, one, ndim);
            };
            if (bind(prompt_len) == KIRI_OK) {
                const uint64_t batch_key = compute_shape_key(sess);
                bool valid = prepare_shapes(sess, batch_key);
                for (size_t i : kv_ops_) valid &= sess.ops[i].in_axis_dim == prompt_len;
                if (valid && sess.runtime_shapes[oit->second].numel() == int64_t(elements))
                    prefill = get_or_capture_graph(sess, batch_key, rc, false, 0, false, &greedy);
            }
            if (bind(1) != KIRI_OK || !prepare_shapes(sess, key)) return KIRI_ERR_SHAPE;
            if (rc != KIRI_OK) return rc;
        }

        // Prepare the next context tier while the current graph is
        // executing. Each handle is promoted on lookup and stays resident
        // for the entire call (at most four tiers plus prompt).
        auto until = [&](int64_t limit) {
            if (max_len <= limit) return steps;
            return std::min(steps, std::max<int64_t>(0, limit - first.cur_len));
        };
        struct Tier {
            int64_t end;
            unsigned tile;
            cudaGraphExec_t exec = nullptr;
        } tiers[] = {{until(32), 32}, {until(64), 64}, {until(kShortKv), kShortKv}, {steps, 0}};
        unsigned idx = 0;
        int64_t replay = prefill ? prompt_len : 0;
        auto acquire = [&](Tier& tier) {
            if (!tier.exec)
                tier.exec = get_or_capture_graph(sess, key, rc, false, tier.tile, false, &greedy);
            return tier.exec;
        };
        auto launch_step = [&](bool intermediate = false) {
            while (idx < 3 && replay >= tiers[idx].end) ++idx;
            auto& tier = tiers[idx];
            const auto exec = acquire(tier);
            if (!exec) return false;
            if (tier.end < steps && tier.end - replay <= 16 && !acquire(tiers[idx + 1])) return false;
            ++replay;
#if CUDART_VERSION >= 11060
            // Intermediate prompt logits are never consumed. Disabling a
            // leaf affects only future launches, so no stream sync or extra
            // graph instance is needed. Always restore it for the last step.
            if (intermediate) {
                for (auto it = graph_cache_.begin(); it != graph_cache_.end(); ++it) {
                    if (it->exec != exec || !it->projection) continue;
                    if (cudaGraphNodeSetEnabled(exec, it->projection, 0) != cudaSuccess) return false;
                    const auto launched = cudaGraphLaunch(exec, stream_);
                    if (cudaGraphNodeSetEnabled(exec, it->projection, 1) != cudaSuccess) {
                        cudaGraphExecDestroy(exec);
                        cudaGraphDestroy(it->graph);
                        graph_cache_.erase(it);
                        return false;
                    }
                    return launched == cudaSuccess;
                }
            }
#endif
            return cudaGraphLaunch(exec, stream_) == cudaSuccess;
        };
        auto fail = [&]() {
            (void)cudaStreamSynchronize(stream_);
            sess.state_invalid = true;
            sess.last_error = "CUDA generation failed";
            return KIRI_ERR_INTERNAL;
        };
        *h_step_state_ = {};
        h_step_state_->kv_len = first.cur_len + replay;
        h_step_state_->kv_start = first.layout.start;
        h_step_state_->kv_pos = first.cur_len;
        h_step_state_->cur_pos = start_pos + (prefill ? prompt_len - 1 : 0);
        h_step_state_->first_sample = start_pos + prompt_len - 1;
        h_step_state_->max_samples = cfg.max_new_tokens;
        h_step_state_->num_stop_ids = cfg.num_stop_ids;
        if (cudaMemcpyAsync(d_step_state_, h_step_state_, sizeof(CudaStepState),
                            cudaMemcpyHostToDevice, stream_) != cudaSuccess) return fail();
        if (cfg.num_stop_ids && cudaMemcpyAsync(d_stop_ids_, cfg.stop_ids,
                size_t(cfg.num_stop_ids) * sizeof(int64_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return fail();

        if (prefill) {
            // The input setter populated the whole host span. Rebinding
            // a single token rewrote only its first (identical) element.
            if (cudaMemcpyAsync(tok_ptr, sess.arena + token.arena_offset, size_t(prompt_len) * dtype_nbytes(token.dtype),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                (pos_ptr && cudaMemcpyAsync(pos_ptr, host_pos, dtype_nbytes(KiriDType(pos_dt)),
                                            cudaMemcpyHostToDevice, stream_) != cudaSuccess) ||
                cudaGraphLaunch(prefill, stream_) != cudaSuccess) return fail();
        }
        for (int i = int(replay); i < prompt_len; ++i) {
            kiri_cuda_set_step_token<<<1, 1, 0, stream_>>>(
                tok_ptr, token.dtype, pos_ptr, pos_dt, d_step_state_, prompt_ids[i], start_pos + i, max_len);
            if (!launch_step(i + 1 < prompt_len)) return fail();
        }

        // Reuse a bounded token buffer even for long-running ring caches. Only
        // poll stop status when the caller provided a stop set.
        int produced = 0;
        while (produced < cfg.max_new_tokens) {
            int count = std::min(kTokenChunk, cfg.max_new_tokens - produced);
            for (int j = 0; j < count; ++j) {
                // The last prompt replay already sampled token zero. Queue
                // every later replay after the preceding chunk's D2H copy,
                // before reusing slot zero in the bounded token buffer.
                if ((produced || j) && !launch_step()) return fail();
                // A stopped decode can replay the same one-token write
                // idempotently. A batch prefill wrote several positions,
                // so confirm its first token before any single-token replay.
                if (cfg.num_stop_ids && ((prefill && !produced && !j) || (j & 7) == 7 || j + 1 == count)) {
                    if (cudaMemcpyAsync(h_step_state_, d_step_state_, sizeof(CudaStepState),
                                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                        cudaStreamSynchronize(stream_) != cudaSuccess) return fail();
                    if (h_step_state_->stop_hit) {
                        count = h_step_state_->stop_hit;
                        break;
                    }
                }
            }
            if (cudaMemcpyAsync(out_tokens + produced, d_out_tokens_, size_t(count) * sizeof(int64_t),
                                cudaMemcpyDeviceToHost, stream_) != cudaSuccess) return fail();
            produced += count;
            if (h_step_state_->stop_hit) break;
        }

        // Preserve the last run's visible logits and the cache for continuation.
        if (cudaMemcpyAsync(sess.arena + log.arena_offset, d_arena_ + log.arena_offset,
                            elements * dtype_nbytes(log.dtype), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess) return fail();
        const int64_t consumed = int64_t(prompt_len) + std::max(0, produced - 1);
        sync_host_kv_metadata(sess, consumed);
        const int64_t last_tok = produced > 1 ? out_tokens[produced - 2] : prompt_ids[prompt_len - 1];
        const int64_t last_pos = start_pos + consumed - 1;
        std::memcpy(sess.arena + token.arena_offset, &last_tok, dtype_nbytes(token.dtype));
        if (pos_ptr) std::memcpy(sess.arena + (pos_ptr - d_arena_), &last_pos, dtype_nbytes(KiriDType(pos_dt)));
        *out_num_tokens = produced;
        sess.outputs_valid = true;
        return KIRI_OK;
    }

private:
    // The table belongs to this session's CUDA device. Use canonical
    // codewords directly and keep the non-integral K2 roots in FP32.
    bool upload_e8_lut(int level) {
        if (e8_lut_[level]) return true;
        const size_t count = size_t(1) << (4 * level);
        const void* src = kiri_cpu::raw_e8_codebook(level);
        std::vector<uint32_t> packed;
        if (level != 2) {
            // K3 is odd in [-7,7], K4 is odd in [-15,15].
            const auto* u = static_cast<const int8_t*>(src);
            packed.resize(count);
            for (size_t code = 0; code < count; ++code) {
                uint32_t word = 0;
                for (int k = 0; k < 8; ++k) {
                    const int q = u[code * 8 + k];
                    const unsigned c = level == 3 ? q + 8 : (q + 15) / 2;
                    word |= c << (4 * k);
                }
                packed[code] = word;
            }
            src = packed.data();
        }
        const size_t bytes = count * (level == 2 ? 8 * sizeof(float) : sizeof(uint32_t));
        uint32_t* dst = nullptr;
        if (cudaMalloc(&dst, bytes) != cudaSuccess) return false;
        if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess) {
            cudaFree(dst);
            return false;
        }
        e8_lut_[level] = dst;
        scratch_bytes_ += bytes;
        return true;
    }

    static bool is_gpu_float(KiriDType dt) noexcept {
        return dt == KIRI_DTYPE_F32 || dt == KIRI_DTYPE_F16 || dt == KIRI_DTYPE_BF16;
    }

    static bool check_op_supported(const CompiledOp& op) noexcept {
        switch (op.kind) {
            case OpKind::Nop:
            case OpKind::Reshape:
                return true;
            case OpKind::Constant:
                return op.w0 && op.w0->dtype == op.out_dtype;
            case OpKind::W4Linear:
            case OpKind::W8Linear:
                return op.w0 && op.w1 && is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype) &&
                       (op.horiz_count == 0 || (op.horiz_count >= 2 && op.horiz_count <= 3));
            case OpKind::LicmLinear:
                return op.licm_idx >= 0 && op.in_dtypes[0] == KIRI_DTYPE_F32 && op.out_dtype == KIRI_DTYPE_F32 &&
                       op.w0 && op.w0->dtype == KIRI_DTYPE_F32 && (!op.w1 || is_gpu_float(op.w1->dtype));
            case OpKind::AffineBypassFfn:
                // A factored affine transform without the optional FFN branch.
                return !op.flag1 && op.w1 && op.in_dtypes[0] == KIRI_DTYPE_F32 && op.out_dtype == KIRI_DTYPE_F32 &&
                       op.w1->dtype == KIRI_DTYPE_F32 && (!op.w0 || op.w0->dtype == KIRI_DTYPE_F32) &&
                       (!op.w2 || is_gpu_float(op.w2->dtype));
            case OpKind::Linear:
                return op.w0 && is_gpu_float(op.w0->dtype) && is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::E8Linear:
                return op.w0 && op.w1 && (op.k_level >= 2 && op.k_level <= 6) &&
                       op.w3 == nullptr && op.w5 == nullptr &&
                       (op.w1->dtype != KIRI_DTYPE_U8 || op.w_scale_row != nullptr) &&
                       (op.w2 == nullptr || op.flag0 || op.block_size <= 1024) &&
                       is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::TrellisLinear:
                return op.w0 && op.w1 && kiri::trellis::is_supported_L(op.trellis_L) &&
                       (op.trellis_k_bits >= 2 && op.trellis_k_bits <= 6 && op.trellis_k_bits < op.trellis_L) &&
                       (op.w1->dtype != KIRI_DTYPE_U8 || op.w_scale_row != nullptr) &&
                       (op.w2 == nullptr || op.flag0 || op.block_size <= 1024) &&
                       is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::SharedFwht:
                return op.w0 && op.n_head == op.K && op.block_size <= 1024 &&
                       is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);

            case OpKind::E8Embedding:
                return op.w0 && op.w1 && op.w0->dtype == KIRI_DTYPE_U8 &&
                       (is_gpu_float(op.w1->dtype) || (op.w1->dtype == KIRI_DTYPE_U8 &&
                        op.w3 && is_gpu_float(op.w3->dtype))) && is_gpu_float(op.out_dtype) &&
                       (!op.w2 || (op.block_size > 0 && op.block_size <= 1024)) &&
                       (op.in_dtypes[0] == KIRI_DTYPE_I64 || op.in_dtypes[0] == KIRI_DTYPE_I32);
            case OpKind::Embedding:
                return op.w0 && is_gpu_float(op.out_dtype) &&
                       (op.in_dtypes[0] == KIRI_DTYPE_I64 || op.in_dtypes[0] == KIRI_DTYPE_I32);
            case OpKind::RmsNorm:
            case OpKind::LayerNorm:
                return is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::FusedResidualRmsNorm:
                return op.in_dtypes[0] == op.in_dtypes[1] && is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::FusedSwiglu:
                return op.in_dtypes[0] == op.in_dtypes[1] && op.in_dtypes[0] == op.out_dtype && is_gpu_float(op.out_dtype);
            case OpKind::Silu:
            case OpKind::Gelu:
            case OpKind::Relu:
            case OpKind::Sigmoid:
            case OpKind::Tanh:
            case OpKind::Neg:
            case OpKind::Exp:
            case OpKind::Log:
            case OpKind::Sqrt:
            case OpKind::Sin:
            case OpKind::Cos:
            case OpKind::Scale:
            case OpKind::Cast:
                return is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::Add:
            case OpKind::Sub:
            case OpKind::Mul:
            case OpKind::Div:
            case OpKind::ResidualAdd:
                return op.num_inputs == 2 && is_gpu_float(op.in_dtypes[0]) &&
                       is_gpu_float(op.in_dtypes[1]) && is_gpu_float(op.out_dtype) &&
                       op.ndim <= KIRI_MAX_RANK;
            case OpKind::Transpose:
                return op.ndim <= KIRI_MAX_RANK && op.in_dtypes[0] == op.out_dtype;
            case OpKind::Slice:
                return op.in_dtypes[0] == op.out_dtype;
            case OpKind::Concat:
                for (int j = 0; j < op.num_inputs; ++j)
                    if (op.in_dtypes[j] != op.out_dtype) return false;
                return true;
            case OpKind::ReduceSum:
            case OpKind::ReduceMean:
            case OpKind::RelShift:
                return is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::Glu:
            case OpKind::Softmax:
            case OpKind::LogSoftmax:
                return is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::Rope:
                return op.rope_table_idx >= 0 && is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.out_dtype);
            case OpKind::KvCacheUpdate:
                return op.kv_slot_idx >= 0 && op.in_dtypes[0] == op.out_dtype;
            case OpKind::Sdpa:
                return is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.in_dtypes[1]) &&
                       is_gpu_float(op.in_dtypes[2]) && is_gpu_float(op.out_dtype) &&
                       op.D <= 256 && op.D_v <= 256;
            case OpKind::Conv2d:
            case OpKind::Conv1d:
                return op.w0 && is_gpu_float(op.in_dtypes[0]) && is_gpu_float(op.w0->dtype) && is_gpu_float(op.out_dtype);
            case OpKind::Matmul:
                return op.batch_ndim <= KIRI_MAX_RANK && is_gpu_float(op.in_dtypes[0]) &&
                       is_gpu_float(op.in_dtypes[1]) && is_gpu_float(op.out_dtype);
            default:
                return false;
        }
    }

    uint32_t choose_split_k(int N, int K) const noexcept {
        if (N <= 0 || K < 512) return 1u;
        const uint32_t blocks_n = static_cast<uint32_t>((N + 7) / 8);
        const uint32_t target = static_cast<uint32_t>(num_sms_ * 2);
        if (blocks_n >= target) return 1u;
        uint32_t sk = (target + blocks_n - 1u) / blocks_n;
        const uint32_t max_k_splits = static_cast<uint32_t>(K / 256);
        if (sk > max_k_splits) sk = max_k_splits;
        if (sk > 8u) sk = 8u;
        return sk < 1u ? 1u : sk;
    }

    static bool same_kv_shape(const KiriSession& sess, const CompiledOp& op,
                              const KvCacheSlot& slot) noexcept {
        const auto& shape = sess.runtime_shapes[op.in_tensor_idx[0]];
        for (int d = 0; d < shape.ndim; ++d) {
            if (d != op.axis && shape.dims[d] != slot.layout.shape.dims[d]) return false;
        }
        return true;
    }

    bool prepare_shapes(KiriSession& sess, uint64_t key) {
        // The only runtime-dependent extent in a captured decoder is the
        // direct KV cache. Its length is supplied to SDPA by CudaStepState.
        if (shapes_ready_ && shape_key_ == key) {
            sess.shapes_dirty = false;
            return true;
        }
        shapes_ready_ = false;
        if (!kiri::propagate_runtime_shapes_cpu(sess)) return false;
        sess.shapes_dirty = false;
        shape_key_ = key;
        shapes_ready_ = true;
        return true;
    }

    uint64_t compute_shape_key(const KiriSession& sess) const noexcept {
        uint64_t h = 14695981039346656037ull;
        for (size_t idx : inputs_) {
            const auto& rs = sess.runtime_shapes[idx];
            h = fnv1a_step(h, static_cast<uint64_t>(rs.ndim));
            for (int d = 0; d < rs.ndim; ++d) h = fnv1a_step(h, static_cast<uint64_t>(rs.dims[d]));
        }
        return h;
    }

    static bool can_pack_projection(const CompiledOp& op) noexcept {
        if (op.kind != OpKind::W4Linear || !op.flag0 || op.K % kW4PackCols) return false;
        const int gs = op.group_size > 0 ? op.group_size : op.K;
        return gs >= kW4Vec && (gs & (gs - 1)) == 0;
    }

    // Full warp tiles with one scale per permutation group can omit all
    // bounds and epilogue branches. Other aligned rows use the vector kernel.
    static bool fast_projection(const CompiledOp& op) noexcept {
        return can_pack_projection(op) && op.in_dtypes[0] == KIRI_DTYPE_F32 &&
               op.group_size == kW4PackCols &&
               op.K % kW4WarpCols == 0 && op.K / kW4WarpCols <= 4 &&
               op.out_dtype == KIRI_DTYPE_F32 &&
               (op.w1->dtype == KIRI_DTYPE_F16 || op.w1->dtype == KIRI_DTYPE_F32) &&
               !op.w3 && op.fused_act == ActKind::None && !op.fused_residual;
    }

    void write_direct(const KiriSession& sess, const CompiledOp& op, const CudaOpBinding& b, const uint8_t* x) {
        auto* dst = mapped_arena_ + sess.graph.tensors[op.out_tensor_idx].arena_offset;
        overlap_immutable_reads();
        kiri_cuda_w4_packed_gemv<4,1,true><<<op.N / 32, 256, 0, stream_>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<const uint4*>(b.w[0]), b.w[1],
            reinterpret_cast<float*>(dst), nullptr, nullptr,
            op.N, op.N, 0, op.w1->dtype == KIRI_DTYPE_F16);
    }

    bool can_write_direct(const KiriSession& sess) const noexcept {
        if (!mapped_arena_ || sess.graph.output_ids.size() != 1 || sess.ops.empty()) return false;
        const auto& op = sess.ops.back();
        return bindings_.back().packed_w4 && fast_projection(op) && op.M == 1 &&
               op.K == kW4WarpCols && op.N >= 8192 && op.N % 32 == 0 && !op.horiz_count &&
               sess.graph.tensors[op.out_tensor_idx].id == sess.graph.output_ids[0];
    }

    // Batch neighboring views into one transfer. Input alignment padding is
    // dead at entry. Only read back actual output bytes, including aliases once.
    bool copy_views(const KiriSession& sess, const std::vector<size_t>& order, cudaMemcpyKind dir) {
        const bool input = dir == cudaMemcpyHostToDevice;
        auto* dst = input ? d_arena_ : sess.arena;
        auto* src = input ? sess.arena : d_arena_;
        size_t begin = 0, end = 0;
        auto flush = [&]() {
            return begin == end || cudaMemcpyAsync(dst + begin, src + begin, end - begin, dir, stream_) == cudaSuccess;
        };
        for (size_t idx : order) {
            const auto& t = sess.graph.tensors[idx];
            const size_t bytes = size_t(sess.runtime_shapes[idx].numel()) * dtype_nbytes(t.dtype);
            if (!bytes) continue;
            const size_t off = size_t(t.arena_offset);
            if (!end || off > (input ? kiri::align_up(end) : end)) {
                if (!flush()) return false;
                begin = off;
            }
            end = std::max(end, off + bytes);
        }
        return flush();
    }

    bool copy_inputs(const KiriSession& sess, bool step) {
        if (!copy_views(sess, inputs_, cudaMemcpyHostToDevice)) return false;
        return !step || kv_ops_.empty() ||
            cudaMemcpyAsync(d_step_state_, h_step_state_, sizeof(CudaStepState),
                            cudaMemcpyHostToDevice, stream_) == cudaSuccess;
    }

    bool copy_outputs(const KiriSession& sess) {
        return copy_views(sess, outputs_, cudaMemcpyDeviceToHost);
    }

    static constexpr unsigned decode_tile(int64_t len) {
        return len <= 32 ? 32u : len <= 64 ? 64u : len <= kShortKv ? kShortKv : 0u;
    }

    cudaGraphExec_t get_or_capture_graph(KiriSession& sess, uint64_t key, int& rc,
                                          bool direct_output, unsigned kv_tile, bool copy_io,
                                          const GreedyReplay* greedy = nullptr) {
        rc = KIRI_OK;
        for (auto it = graph_cache_.begin(); it != graph_cache_.end(); ++it) {
            const auto& e = *it;
            if (e.key == key && e.direct_output == direct_output && e.kv_tile == kv_tile &&
                e.copy_io == copy_io && e.sample_token == (greedy ? greedy->token : nullptr)) {
                gpu_ops_dispatched_ = e.gpu_ops;
                // The next lookup may insert a second context variant.
                // Keep this handle away from the eviction end.
                std::rotate(it, it + 1, graph_cache_.end());
                return graph_cache_.back().exec;
            }
        }
        if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            sess.last_error = "cudaStreamBeginCapture failed";
            rc = KIRI_ERR_INTERNAL;
            return nullptr;
        }
        if (copy_io && !copy_inputs(sess, true)) rc = KIRI_ERR_INTERNAL;
        if (rc == KIRI_OK) rc = launch_all_ops(sess, true, direct_output, kv_tile);
        if (rc == KIRI_OK && copy_io && !direct_output && !copy_outputs(sess)) rc = KIRI_ERR_INTERNAL;
        cudaGraphNode_t projection = nullptr;
        if (rc == KIRI_OK && !copy_io && !direct_output && !sess.ops.empty() && outputs_.size() == 1) {
            const auto& last = sess.ops.back();
            if (!last.horiz_count && last.out_tensor_idx == outputs_[0] && last.M && last.N && last.K &&
                (last.kind == OpKind::Linear || last.kind == OpKind::W4Linear ||
                 last.kind == OpKind::W8Linear || last.kind == OpKind::E8Linear ||
                 last.kind == OpKind::TrellisLinear))
                projection = captured_kernel();
        }
        if (rc == KIRI_OK && greedy) {
            // Sampling and preparing the next input are part of each replay.
            // A regular dependency protects the last logits and cursor readers.
            const auto& g = *greedy;
            const uint32_t tiles = g.vocab > 2048 ? std::min(512u, (g.vocab + 511) / 512) : 0;
            auto* partials = reinterpret_cast<BestToken*>(d_splitk_buf_);
            if (tiles) kiri_cuda_argmax_tiles<<<tiles, 256, 0, stream_>>>(
                g.logits, g.log_dt, g.vocab, partials, d_step_state_);
            kiri_cuda_argmax_and_advance<<<1, 256, 0, stream_>>>(
                g.logits, g.log_dt, g.vocab, partials, tiles, g.token, g.tok_dt, g.pos, g.pos_dt,
                d_step_state_, d_out_tokens_, g.max_len, d_stop_ids_);
        }
        cudaGraph_t graph = nullptr;
        cudaError_t end_err = cudaStreamEndCapture(stream_, &graph);
        if (rc != KIRI_OK || end_err != cudaSuccess || !graph) {
            if (graph) cudaGraphDestroy(graph);
            if (rc == KIRI_OK) rc = KIRI_ERR_INTERNAL;
            sess.last_error = "cudaStreamEndCapture failed";
            return nullptr;
        }
        cudaGraphExec_t exec = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
        if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) {
#else
        if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
#endif
            cudaGraphDestroy(graph);
            sess.last_error = "cudaGraphInstantiate failed";
            rc = KIRI_ERR_INTERNAL;
            return nullptr;
        }
        if (graph_cache_.size() >= 8) {
            if (graph_cache_[0].exec) cudaGraphExecDestroy(graph_cache_[0].exec);
            if (graph_cache_[0].graph) cudaGraphDestroy(graph_cache_[0].graph);
            graph_cache_.erase(graph_cache_.begin());
        }
        graph_cache_.push_back(GraphCacheEntry{key, graph, exec, gpu_ops_dispatched_, direct_output,
                                               kv_tile, copy_io, projection, greedy ? greedy->token : nullptr});
        return exec;
    }

    void sync_host_kv_metadata(KiriSession& sess, int64_t repeats = 1) const {
        for (size_t i : kv_ops_) {
            CompiledOp& op = sess.ops[i];
            KvCacheSlot& slot = sess.kv_cache_slots[static_cast<size_t>(op.kv_slot_idx)];
            const RuntimeShape& s0 = sess.runtime_shapes[op.in_tensor_idx[0]];
            const int64_t t_new = op.in_axis_dim * repeats;
            const int64_t len = slot.cur_len + t_new;
            slot.layout.shape = s0;
            slot.layout.outer = static_cast<size_t>(op.outer_size);
            slot.layout.inner = static_cast<size_t>(op.inner_size);
            slot.layout.position += t_new;
            slot.cur_len = min_val(slot.max_len, len);
            if (len >= slot.max_len) {
                slot.layout.start = (op.in_axis_dim >= slot.max_len) ? 0 :
                    (slot.layout.start + len) % slot.max_len;
            }
            slot.layout.pending_readback = false;
            RuntimeShape& sout = sess.runtime_shapes[op.out_tensor_idx];
            sout = s0;
            sout.dims[op.axis] = slot.cur_len;
            op.out_numel = static_cast<size_t>(sout.numel());
        }
    }

    uint8_t* d_ptr(const KiriSession& sess, size_t tidx) const noexcept {
        return d_arena_ + static_cast<size_t>(sess.graph.tensors[tidx].arena_offset);
    }

    int launch_all_ops(KiriSession& sess, bool use_dev_state, bool direct_output = false,
                       unsigned kv_tile = 0) {
        gpu_ops_dispatched_ = 0;
        cpu_fallback_ops_ = 0;
        const size_t n_ops = sess.ops.size();
        for (size_t i = 0; i < n_ops; ++i) {
            CompiledOp& op = sess.ops[i];
            if (!use_dev_state && sess.has_runtime_shape_ops) {
                if (!kiri::propagate_single_op_shape_cpu(sess, i, sess.last_error)) {
                    return KIRI_ERR_SHAPE;
                }
            }
            if (op.kind == OpKind::Nop) continue;
            if (!op.out_numel && op.kind != OpKind::KvCacheUpdate && op.kind != OpKind::LengthRegulate) continue;
            if (op.kind == OpKind::Reshape && op.is_zero_copy_reshape) continue;
            const CudaOpBinding& b = bindings_[i];
            if (!b.gpu_supported) {
                // Hybrid CPU fallback: sync inputs D2H -> execute on CPU -> copy output H2D
                for (int k = 0; k < op.num_inputs; ++k) {
                    const size_t tidx = op.in_tensor_idx[k];
                    const size_t nb = op.in_numels[k] * dtype_nbytes(op.in_dtypes[k]);
                    if (nb > 0) cudaMemcpyAsync(sess.arena + sess.graph.tensors[tidx].arena_offset,
                                                d_ptr(sess, tidx), nb, cudaMemcpyDeviceToHost, stream_);
                }
                if (op.zipf_scatter) {
                    // Its peer may already have filled the other rows on GPU.
                    const auto idx = op.out_tensor_idx;
                    cudaMemcpyAsync(sess.arena + sess.graph.tensors[idx].arena_offset, d_ptr(sess, idx),
                                    op.out_numel * dtype_nbytes(op.out_dtype), cudaMemcpyDeviceToHost, stream_);
                }
                if (cudaStreamSynchronize(stream_) != cudaSuccess) return KIRI_ERR_INTERNAL;
                int rc = kiri::execute_op_cpu(sess, op);
                if (rc != KIRI_OK) return rc;
                const size_t onb = op.out_numel * dtype_nbytes(op.out_dtype);
                if (onb > 0) cudaMemcpyAsync(d_ptr(sess, op.out_tensor_idx),
                                             sess.arena + sess.graph.tensors[op.out_tensor_idx].arena_offset,
                                             onb, cudaMemcpyHostToDevice, stream_);
                cpu_fallback_ops_++;
                continue;
            }
            if (opts_.enable_fusion && (use_dev_state || !sess.has_runtime_shape_ops)) {
                size_t span = 0;
                if (op.kind == OpKind::W4Linear && !b.segmented)
                    span = op.horiz_count == 2 ? try_swiglu(sess, i) : try_low_rank(sess, i);
                else if (use_dev_state && op.kind == OpKind::RmsNorm) span = try_decode_attention<true>(sess, i, kv_tile);
                else if (use_dev_state && op.kind == OpKind::Transpose) span = try_decode_attention<false>(sess, i, kv_tile);
                else if (use_dev_state && op.kind == OpKind::KvCacheUpdate) span = try_kv_pair(sess, i);
                else if (op.kind == OpKind::Slice && i + 1 < n_ops)
                    span = try_slice_projection(sess, i, direct_output && i + 2 == n_ops);
                if (span == SIZE_MAX) return KIRI_ERR_INTERNAL;
                if (span) {
                    // Report logical GPU operators, excluding eliminated no-ops.
                    for (size_t j = i; j < i + span; ++j) {
                        const auto& sub = sess.ops[j];
                        if (sub.kind != OpKind::Nop && !(sub.kind == OpKind::Reshape && sub.is_zero_copy_reshape))
                            ++gpu_ops_dispatched_;
                    }
                    i += span - 1;
                    continue;
                }
            }
            if (direct_output && i + 1 == n_ops) {
                write_direct(sess, op, b, d_ptr(sess, op.in_tensor_idx[0]));
                ++gpu_ops_dispatched_;
                continue;
            }
            int rc = launch_op(sess, op, b, use_dev_state);
            if (rc != KIRI_OK) return rc;
            gpu_ops_dispatched_++;
        }
        return KIRI_OK;
    }

    // Consume a single contiguous row at the source of the slice. If
    // the arena planner has already recycled that row, keep the copy.
    size_t try_slice_projection(const KiriSession& sess, size_t i, bool direct) {
        const auto& slice = sess.ops[i];
        const auto& w = sess.ops[i + 1];
        const auto& binding = bindings_[i + 1];
        if (!binding.packed_w4 || !fast_projection(w) || w.M != 1 || w.horiz_count ||
            slice.out_tensor_idx != w.in_tensor_idx[0] || uses_[slice.out_tensor_idx] != 1 ||
            slice.outer_size != 1 || slice.out_axis_dim != 1 || slice.inner_size != w.K ||
            slice.slice_start < 0 || slice.slice_start >= slice.in_axis_dim) return 0;
        const auto* x = d_ptr(sess, slice.in_tensor_idx[0]) + size_t(slice.slice_start) * w.K * sizeof(float);
        if (direct) write_direct(sess, w, binding, x);
        else {
            auto* y = d_ptr(sess, w.out_tensor_idx);
            if (y < x + w.K * sizeof(float) && x < y + w.N * sizeof(float)) return 0;
            LinearParams p{};
            p.N = p.N0 = w.N;
            p.K = w.K;
            p.s_dt = w.w1->dtype;
            launch_projection(x, binding, p, y, nullptr, nullptr);
        }
        return 2;
    }

    // Adjacent single-step caches share the decoder cursor. Copy both
    // vectors in one CTA per head without dividing by dynamic extents.
    size_t try_kv_pair(const KiriSession& sess, size_t i) {
        if (i + 1 >= sess.ops.size()) return 0;
        const auto& k = sess.ops[i];
        const auto& v = sess.ops[i + 1];
        if (v.kind != OpKind::KvCacheUpdate || k.in_axis_dim != 1 || v.in_axis_dim != 1 ||
            v.in_tensor_idx[0] == k.out_tensor_idx || v.kv_slot_idx == k.kv_slot_idx ||
            v.inner_size != k.inner_size || v.outer_size != k.outer_size || v.out_dtype != k.out_dtype ||
            k.outer_size <= 0 || k.outer_size > INT32_MAX) return 0;
        const auto& ks = sess.kv_cache_slots[k.kv_slot_idx];
        const auto& vs = sess.kv_cache_slots[v.kv_slot_idx];
        const size_t bytes = k.inner_size * dtype_nbytes(k.out_dtype);
        if (ks.layout.materialize || vs.layout.materialize || ks.max_len != vs.max_len ||
            !bytes || bytes % sizeof(uint4) || bytes > 1024 * sizeof(uint4)) return 0;
        const auto* x = d_ptr(sess, k.in_tensor_idx[0]);
        const auto* y = d_ptr(sess, v.in_tensor_idx[0]);
        if ((uintptr_t(x) | uintptr_t(y)) % alignof(uint4)) return 0;
        kiri_cuda_append_kv<<<k.outer_size, bytes / sizeof(uint4), 0, stream_>>>(
            reinterpret_cast<const uint4*>(x), reinterpret_cast<const uint4*>(y),
            reinterpret_cast<uint4*>(d_kv_[k.kv_slot_idx]), reinterpret_cast<uint4*>(d_kv_[v.kv_slot_idx]),
            d_step_state_, ks.max_len);
        return 2;
    }

    // If the planner reused the input for the activation, writing the
    // result there would race with other CTAs. In that case keep the
    // result in the stream scratch until its sole, adjacent projection.
    size_t try_swiglu(KiriSession& sess, size_t i) {
        const auto& op = sess.ops[i];
        if (op.horiz_count != 2 || op.M != 1 || op.K != kW4WarpCols || !bindings_[i].packed_w4 ||
            !fast_projection(op) || op.horiz_N[0] != op.horiz_N[1]) return 0;
        size_t j = i + 1;
        while (j < sess.ops.size() && sess.ops[j].kind == OpKind::Nop) ++j;
        if (j >= sess.ops.size()) return 0;
        const auto& act = sess.ops[j];
        if (act.kind != OpKind::FusedSwiglu || act.out_dtype != KIRI_DTYPE_F32 ||
            act.out_numel != size_t(op.horiz_N[0])) return 0;
        for (int r = 0; r < 2; ++r) {
            if (op.horiz_out_tidx[r] != act.in_tensor_idx[r] ||
                uses_[op.horiz_out_tidx[r]] != 1) return 0;
        }
        const auto* x = d_ptr(sess, op.in_tensor_idx[0]);
        auto* y = d_ptr(sess, act.out_tensor_idx);
        const bool overlap = y < x + op.K * sizeof(float) && x < y + act.out_numel * sizeof(float);
        if (overlap) {
            if (j+1 >= sess.ops.size() || uses_[act.out_tensor_idx] != 1) return 0;
            const auto& down = sess.ops[j+1];
            if (!bindings_[j+1].packed_w4 || !fast_projection(down) || down.horiz_count ||
                down.M != 1 || down.K != op.horiz_N[0] || down.in_tensor_idx[0] != act.out_tensor_idx ||
                down.K <= kW4WarpCols) return 0;
            y = reinterpret_cast<uint8_t*>(d_splitk_buf_);
        }
        const auto& b = bindings_[i];
        const int n = op.horiz_N[0];
        overlap_immutable_reads();
        kiri_cuda_w4_packed_gemv<2,1,false,false,true><<<(n + 3) / 4, 128, 0, stream_>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<const uint4*>(b.w[0]),
            b.w[1], reinterpret_cast<float*>(y), nullptr, nullptr, op.N, n, 0, op.w1->dtype == KIRI_DTYPE_F16);
        if (overlap) {
            ++j;
            const auto& down = sess.ops[j];
            LinearParams p{};
            p.N = p.N0 = down.N;
            p.s_dt = down.w1->dtype;
            auto* dst = d_ptr(sess, down.out_tensor_idx);
            p.K = down.K;
            launch_projection(y, bindings_[j], p, dst, nullptr, nullptr);
        }
        return j - i + 1;
    }

    // Match x W^T + (x V^T) U^T, including a horizontal Q/K/V pair of
    // projections. Only eliminate temporaries with no other readers. The
    // fused writes must also be disjoint from x for the entire grid.
    size_t try_low_rank(KiriSession& sess, size_t i) {
        if (i + 3 >= sess.ops.size()) return 0;
        const auto& w = sess.ops[i];
        const auto& v = sess.ops[i+1];
        auto symmetric = [](const CompiledOp& op) {
            return op.kind == OpKind::W8Linear && op.flag0 && op.M == 1 &&
                   op.in_dtypes[0] == KIRI_DTYPE_F32 && op.out_dtype == KIRI_DTYPE_F32 &&
                   op.w1->dtype == KIRI_DTYPE_F16 && !op.w3 &&
                   op.fused_act == ActKind::None && !op.fused_residual;
        };
        if (bindings_[i+1].segmented || !symmetric(v) || v.K != w.K || v.group_size != 32 * 4 ||
            v.in_tensor_idx[0] != w.in_tensor_idx[0] || v.horiz_count != w.horiz_count ||
            w.horiz_count > 3 || !bindings_[i].packed_w4 ||
            w.M != 1 || !fast_projection(w) || w.N % 2) return 0;
        const int parts = w.horiz_count ? w.horiz_count : 1;
        const int r = v.N / parts;
        if (r <= 0 || r > 32 || v.N != r * parts) return 0;
        const auto* x = d_ptr(sess, w.in_tensor_idx[0]);
        LowRankParams rank{};
        rank.x = d_splitk_buf_;
        rank.rank = r;
        float* y[3]{};
        int width[3]{};
        size_t j = i + 2;
        for (int part = 0; part < parts; ++part) {
            while (j < sess.ops.size() && sess.ops[j].kind == OpKind::Nop) ++j;
            if (j + 1 >= sess.ops.size()) return 0;
            const auto& u = sess.ops[j];
            const auto& add = sess.ops[j+1];
            const size_t wi = parts > 1 ? w.horiz_out_tidx[part] : w.out_tensor_idx;
            const size_t vi = parts > 1 ? v.horiz_out_tidx[part] : v.out_tensor_idx;
            width[part] = parts > 1 ? w.horiz_N[part] : w.N;
            if ((parts > 1 && v.horiz_N[part] != r) || !symmetric(u) || u.K != r ||
                u.N != width[part] || u.horiz_count || (u.group_size > 0 && u.group_size < r) || u.in_tensor_idx[0] != vi ||
                add.kind != OpKind::Add || add.in_tensor_idx[0] != wi ||
                add.in_tensor_idx[1] != u.out_tensor_idx || add.out_dtype != KIRI_DTYPE_F32 ||
                add.out_numel != size_t(u.N) || uses_[wi] != 1 || uses_[vi] != 1 ||
                uses_[u.out_tensor_idx] != 1) return 0;
            rank.weight[part] = reinterpret_cast<const int8_t*>(bindings_[j].w[0]);
            rank.scale[part] = reinterpret_cast<const __half*>(bindings_[j].w[1]);
            auto* dst = d_ptr(sess, add.out_tensor_idx);
            if (dst < x + sizeof(float) * w.K && x < dst + sizeof(float) * u.N) return 0;
            y[part] = reinterpret_cast<float*>(dst);
            for (int prev = 0; prev < part; ++prev) {
                if (y[part] < y[prev] + width[prev] && y[prev] < y[part] + u.N) return 0;
            }
            j += 2;
            if (part + 1 < parts && j < sess.ops.size()) {
                const auto& next = sess.ops[j];
                if (next.kind == OpKind::Reshape && next.is_zero_copy_reshape &&
                    next.in_tensor_idx[0] == add.out_tensor_idx) ++j;
            }
        }
        const auto& b = bindings_[i];
        const auto& bv = bindings_[i+1];
#if CUDART_VERSION >= 13000
        auto parent = pdl_ && r >= 4 && !(r & (r - 1)) ? captured_kernel() : nullptr;
#endif
        overlap_immutable_reads();
        kiri_cuda_w8_narrow<2><<<v.N, v.K / 8, 0, stream_>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<const char4*>(bv.w[0]),
            reinterpret_cast<const __half*>(bv.w[1]), d_splitk_buf_);
#if CUDART_VERSION >= 13000
        // Both projections consume the same activation. Let them start
        // together instead of serializing the larger one on the smaller.
        if (parent) {
            auto narrow = captured_kernel();
            cudaGraphEdgeData edge{};
            if (narrow && cudaStreamUpdateCaptureDependencies(
                    stream_, &parent, &edge, 1, cudaStreamSetCaptureDependencies) == cudaSuccess) {
                LinearParams p{};
                p.N0 = width[0]; p.N1 = width[1]; p.K = w.K; p.N = w.N; p.s_dt = w.w1->dtype;
                launch_projection(x, b, p, reinterpret_cast<uint8_t*>(y[0]),
                    reinterpret_cast<uint8_t*>(y[1]), reinterpret_cast<uint8_t*>(y[2]));
                cudaGraphNode_t join[2]{narrow, captured_kernel()};
                edge.from_port = cudaGraphKernelNodePortLaunchCompletion;
                edge.type = cudaGraphDependencyTypeProgrammatic;
                cudaGraphEdgeData deps[2]{edge, edge};
                if (!join[1] || cudaStreamUpdateCaptureDependencies(
                        stream_, join, deps, 2, cudaStreamSetCaptureDependencies) != cudaSuccess) {
                    cudaGraphEdgeData normal{};
                    if (cudaStreamUpdateCaptureDependencies(
                            stream_, &narrow, &normal, 1, cudaStreamAddCaptureDependencies) != cudaSuccess)
                        return SIZE_MAX;
                }
                auto combine = [&](auto packs) {
                    kiri_cuda_rank_add<decltype(packs)::value><<<(w.N + 63) / 64, 64, 0, stream_>>>(
                        y[0], y[1], y[2], rank, w.N, width[0], width[1]);
                };
                switch (r) {
                    case 4: combine(std::integral_constant<int,1>{}); break;
                    case 8: combine(std::integral_constant<int,2>{}); break;
                    case 16: combine(std::integral_constant<int,4>{}); break;
                    default: combine(std::integral_constant<int,8>{});
                }
                return j - i;
            }
        }
#endif
        auto launch = [&](auto warps) {
            constexpr int nw = decltype(warps)::value, rows = 2;
            constexpr int threads = nw == 1 ? 64 : 32 * nw;
            constexpr int tile = threads / (32 * nw) * rows;
            overlap_immutable_reads();
            kiri_cuda_w4_packed_gemv<rows,nw,false,true><<<(w.N + tile-1)/tile, threads, 0, stream_>>>(
                reinterpret_cast<const float4*>(x), reinterpret_cast<const uint4*>(b.w[0]), b.w[1],
                y[0], y[1], y[2], w.N, width[0], width[1], w.w1->dtype == KIRI_DTYPE_F16, rank);
        };
        switch (w.K / kW4WarpCols) {
            case 4: launch(std::integral_constant<int,4>{}); break;
            case 3: launch(std::integral_constant<int,3>{}); break;
            case 2: launch(std::integral_constant<int,2>{}); break;
            default: launch(std::integral_constant<int,1>{}); break;
        }
        return j - i;
    }

    template<int D>
    void launch_rms4(KiriSession& sess, const CompiledOp& op, const CudaOpBinding& b) {
        const auto* a = reinterpret_cast<const float4*>(d_ptr(sess, op.in_tensor_idx[0]));
        const auto* w = reinterpret_cast<const float4*>(b.w[0]);
        auto* y = reinterpret_cast<float4*>(d_ptr(sess, op.out_tensor_idx));
        overlap_immutable_reads();
        if (op.kind == OpKind::FusedResidualRmsNorm) {
            const auto* res = reinterpret_cast<const float4*>(d_ptr(sess, op.in_tensor_idx[1]));
            auto* sum = reinterpret_cast<float4*>(d_ptr(sess, op.aux_out_tensor_idx));
            kiri_cuda_rms4<D,true><<<op.M, op.K / 4, 0, stream_>>>(a, res, w, sum, y, op.f0);
        } else {
            kiri_cuda_rms4<D,false><<<op.M, op.K / 4, 0, stream_>>>(a, nullptr, w, nullptr, y, op.f0);
        }
    }

    cudaGraphNode_t captured_kernel() {
#if CUDART_VERSION >= 11060
        cudaStreamCaptureStatus status{};
        const cudaGraphNode_t* deps = nullptr;
        size_t count = 0;
#if CUDART_VERSION >= 13000
        const cudaGraphEdgeData* data = nullptr;
        if (cudaStreamGetCaptureInfo(stream_, &status, nullptr, nullptr, &deps, &data, &count) != cudaSuccess ||
            status != cudaStreamCaptureStatusActive || count != 1 || data[0].type) return nullptr;
#else
        if (cudaStreamGetCaptureInfo_v2(stream_, &status, nullptr, nullptr, &deps, &count) != cudaSuccess ||
            status != cudaStreamCaptureStatusActive || count != 1) return nullptr;
#endif
        cudaGraphNode_t node = deps[0];
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(node, &type) == cudaSuccess && type == cudaGraphNodeTypeKernel) return node;
#endif
        return nullptr;
    }

    // During graph construction allow weight reads to start once the
    // producer has been scheduled. Preserve normal edges for copies,
    // fan-in, older hardware/toolkits and non-captured execution.
    void overlap_immutable_reads() {
#if CUDART_VERSION >= 13000
        if (!pdl_) return;
        cudaGraphNode_t from = captured_kernel();
        if (!from) return;
        cudaGraphEdgeData edge{};
        edge.from_port = cudaGraphKernelNodePortLaunchCompletion;
        edge.type = cudaGraphDependencyTypeProgrammatic;
        cudaStreamUpdateCaptureDependencies(stream_, &from, &edge, 1, cudaStreamSetCaptureDependencies);
#endif
    }

    template<int Rows, int Warps>
    void launch_packed_gemv(const uint8_t* x, const CudaOpBinding& b, const LinearParams& p,
                            uint8_t* y0, uint8_t* y1, uint8_t* y2) {
        constexpr int threads = Warps > 1 ? 32 * Warps : 128;
        constexpr int tile = threads / (32 * Warps) * Rows;
        overlap_immutable_reads();
        kiri_cuda_w4_packed_gemv<Rows, Warps, false><<<(p.N + tile - 1) / tile, threads, 0, stream_>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<const uint4*>(b.w[0]), b.w[1],
            reinterpret_cast<float*>(y0), reinterpret_cast<float*>(y1), reinterpret_cast<float*>(y2),
            p.N, p.N0, p.N1, p.s_dt == 1u);
    }

    void launch_projection(const uint8_t* x, const CudaOpBinding& b, const LinearParams& p,
                           uint8_t* y0, uint8_t* y1, uint8_t* y2) {
        // Each extra warp handles a full row tile, reduced within the CTA.
        switch (p.K / kW4WarpCols) {
            case 4:
                if (p.N % 2 == 0 && p.N >= 4u * num_sms_)
                    launch_packed_gemv<2,4>(x, b, p, y0, y1, y2);
                else launch_packed_gemv<1,4>(x, b, p, y0, y1, y2);
                break;
            case 3:
                if (p.N % 2 == 0 && p.N >= 4u * num_sms_)
                    launch_packed_gemv<2,3>(x, b, p, y0, y1, y2);
                else launch_packed_gemv<1,3>(x, b, p, y0, y1, y2);
                break;
            case 2:
                if (p.N % 2 == 0 && p.N >= 4u * num_sms_)
                    launch_packed_gemv<2,2>(x, b, p, y0, y1, y2);
                else launch_packed_gemv<1,2>(x, b, p, y0, y1, y2);
                break;
            default:
                if (p.N % 4 == 0 && p.N >= 64u * num_sms_)
                    launch_packed_gemv<4,1>(x, b, p, y0, y1, y2);
                else if (p.N % 2 == 0) launch_packed_gemv<2,1>(x, b, p, y0, y1, y2);
                else launch_packed_gemv<1,1>(x, b, p, y0, y1, y2);
        }
    }

    // Split the row dimension evenly over y and z. A long prefill can
    // exceed 65535 head/token pairs even with a small batch.
    static dim3 row_grid(unsigned columns, unsigned rows) {
        const unsigned planes = (rows + 65534u) / 65535u;
        return dim3(columns, (rows + planes - 1) / planes, planes);
    }

    static int attention_span(unsigned d, unsigned dv) {
        const unsigned width = std::max(d, dv);
        return width <= 64 ? 64 : width <= 128 ? 128 : 256;
    }

    template<int D, bool Generic = false>
    void launch_decode_kv(const uint8_t* q, const uint8_t* k, const uint8_t* v,
                          uint8_t* out, SdpaParams p, const uint8_t* mask = nullptr) {
        const uint32_t heads = p.B * p.H * p.T_q;
        const uint32_t capacity = p.use_dev_state ? p.k_stride : p.T_kv;
        // Recompute the number of rows fitting in the shared scratch when a
        // dynamic batch or width changes. A single CTA needs no partials.
        uint32_t splits = 1;
        if (p.T_q == 1 && heads && !(p.causal && p.upper_left) && capacity > kKvTile) {
            const size_t stride = align_up_sz(p.D_v, 32) + 2;
            const size_t limit = std::min<size_t>(kMaxKvSplits, splitk_floats_ / (heads * stride));
            splits = std::max(1u, std::min(uint32_t(limit), (capacity + kKvTile - 1u) / kKvTile));
        }
        auto* dst = splits == 1 ? out : reinterpret_cast<uint8_t*>(d_splitk_buf_);
        dim3 grid(heads, splits);
        if constexpr (Generic) {
            kiri_cuda_sdpa_tiled<D><<<grid, 128, 0, stream_>>>(q, k, v, mask, dst, d_step_state_, p);
        } else {
            overlap_immutable_reads();
            if (p.q_dt == 0u)
                kiri_cuda_decode_kv<0,D><<<grid, 128, 0, stream_>>>(q, k, v, dst, d_step_state_, p);
            else if (p.q_dt == 1u)
                kiri_cuda_decode_kv<1,D><<<grid, 128, 0, stream_>>>(q, k, v, dst, d_step_state_, p);
            else
                kiri_cuda_decode_kv<2,D><<<grid, 128, 0, stream_>>>(q, k, v, dst, d_step_state_, p);
        }
        if (splits == 1) return;
        overlap_immutable_reads();
        const unsigned width = Generic ? (p.D_v + 31u) & ~31u : D;
        kiri_cuda_merge_kv<D,kKvTile,Generic><<<heads, width, 0, stream_>>>(
            d_splitk_buf_, out, d_step_state_, splits, p);
    }

    static bool identity_transpose(const CompiledOp& op) {
        if (op.kind != OpKind::Transpose) return false;
        for (int d = 0; d < op.ndim; ++d)
            if (op.shape[d] > 1 && op.strides_a[d] != op.out_strides[d]) return false;
        return true;
    }

    bool try_transpose_pair(const CompiledOp& op, const uint8_t* src, uint8_t* dst) {
        int a = -1, b = -1;
        for (int i = 0; i < op.ndim; ++i) {
            if (op.shape[i] <= 1 || op.strides_a[i] == op.out_strides[i]) continue;
            if (a < 0) a = i;
            else if (b < 0) b = i;
            else return false;
        }
        if (b < 0 || op.out_numel > UINT32_MAX) return false;
        const unsigned rows = op.shape[b], cols = op.shape[a];
        const int64_t suffix = op.out_strides[b];
        if (op.strides_a[a] != suffix || op.strides_a[b] != cols * suffix ||
            op.out_strides[a] != rows * suffix) return false;
        const size_t width = size_t(suffix) * dtype_nbytes(op.out_dtype);
        if (width >= 64 && width % sizeof(uint4) == 0 && width / sizeof(uint4) < UINT32_MAX - 32) {
            const unsigned count = op.out_numel / suffix;
            kiri_cuda_transpose_vectors<<<(size_t(count)+3)/4,128,0,stream_>>>(
                reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst),
                rows, cols, width / sizeof(uint4), count);
            return true;
        }
        const size_t batches = op.out_numel / (size_t(rows) * cols);
        if (suffix != 1 || rows < 8 || cols < 8 || rows > 65535 * 32u || batches > 65535) return false;
        const dim3 grid((cols+31)/32, (rows+31)/32, batches);
        auto launch = [&](auto t) {
            using T = decltype(t);
            kiri_cuda_transpose_matrix<<<grid, dim3(32,8), 0, stream_>>>(
                reinterpret_cast<const T*>(src), reinterpret_cast<T*>(dst), rows, cols);
        };
        switch (dtype_nbytes(op.out_dtype)) {
            case 1: launch(uint8_t{}); break;
            case 2: launch(uint16_t{}); break;
            case 4: launch(uint32_t{}); break;
            case 8: launch(uint64_t{}); break;
            default: return false;
        }
        return true;
    }

    // Only fold a closed, single-consumer sequence. The graph's arena was
    // planned before this lowering, so do not extend any intermediate lifetime.
    template<bool Norm>
    size_t try_decode_attention(KiriSession& sess, size_t i, unsigned kv_tile) {
        constexpr int qt = Norm ? 1 : 0, kt = Norm ? 3 : 1, vt = kt + 1;
        constexpr int qr = vt + 1, kr = qr + 1, kc = kr + 1, vc = kc + 1, att = vc + 1;
        if (i + att >= sess.ops.size()) return 0;
        const auto* op = &sess.ops[i];
        const auto& a = op[att];
        if (a.kind != OpKind::Sdpa || a.B != 1 || a.T_q != 1 || (a.D != 128 && a.D != 64) ||
            a.D != a.D_v || a.sdpa_has_mask || (a.flag0 && a.sdpa_upper_left) ||
            a.out_dtype != KIRI_DTYPE_F32 || size_t(a.H) > max_kv_heads_) return 0;
        for (int j = 0; j < att; ++j) {
            if (op[j].out_dtype != KIRI_DTYPE_F32 || uses_[op[j].out_tensor_idx] != 1) return 0;
        }
        if (!identity_transpose(op[qt]) || !identity_transpose(op[kt]) || !identity_transpose(op[vt]) ||
            op[qr].kind != OpKind::Rope || op[kr].kind != OpKind::Rope ||
            op[kc].kind != OpKind::KvCacheUpdate || op[vc].kind != OpKind::KvCacheUpdate ||
            op[qr].in_tensor_idx[0] != op[qt].out_tensor_idx || op[kr].in_tensor_idx[0] != op[kt].out_tensor_idx ||
            op[kc].in_tensor_idx[0] != op[kr].out_tensor_idx || op[vc].in_tensor_idx[0] != op[vt].out_tensor_idx ||
            a.in_tensor_idx[0] != op[qr].out_tensor_idx || a.in_tensor_idx[1] != op[kc].out_tensor_idx ||
            a.in_tensor_idx[2] != op[vc].out_tensor_idx) return 0;

        const int q_src = Norm ? 0 : qt, k_src = Norm ? 2 : kt;
        if (op[q_src].in_dtypes[0] != KIRI_DTYPE_F32 || op[k_src].in_dtypes[0] != KIRI_DTYPE_F32 ||
            op[vt].in_dtypes[0] != KIRI_DTYPE_F32) return 0;
        if constexpr (Norm) {
            for (int j : {0, 2}) {
                if (op[j].kind != OpKind::RmsNorm || !op[j].w0 || op[j].w0->dtype != KIRI_DTYPE_F32 ||
                    op[j].K != a.D || op[j+1].in_tensor_idx[0] != op[j].out_tensor_idx) return 0;
            }
        }
        for (int j : {qr, kr}) {
            if (op[j].flag0 || op[j].flag1 || op[j].D != a.D || op[j].T_q != 1 ||
                op[j].rotary_dim != a.D || op[j].rope_offset != op[qr].rope_offset ||
                op[j].flag2 != op[qr].flag2 || (op[j].flag2 && (op[j].num_inputs < 2 ||
                op[j].in_dtypes[1] != KIRI_DTYPE_I64 || op[j].in_tensor_idx[1] != op[qr].in_tensor_idx[1])))
                return 0;
        }
        for (int j : {kc, vc}) {
            if (op[j].in_axis_dim != 1 || op[j].inner_size != a.D || op[j].outer_size != a.H_kv ||
                sess.kv_cache_slots[op[j].kv_slot_idx].layout.materialize) return 0;
        }
        if (op[kc].kv_slot_idx == op[vc].kv_slot_idx) return 0;

        size_t count = att + 1;
        size_t out = a.out_tensor_idx;
        if (i + count < sess.ops.size() && identity_transpose(op[count]) &&
            op[count].in_tensor_idx[0] == out && uses_[out] == 1) {
            out = op[count++].out_tensor_idx;
        }
        const auto* pos = op[qr].flag2 ? reinterpret_cast<const int64_t*>(d_ptr(sess, op[qr].in_tensor_idx[1])) : nullptr;
        const bool stable_pos = !pos ||
            std::find(inputs_.begin(), inputs_.end(), op[qr].in_tensor_idx[1]) != inputs_.end();
        const float2 gain = make_float2(
            static_cast<float>(sess.rope_tables[op[qr].rope_table_idx].scaling.attention),
            static_cast<float>(sess.rope_tables[op[kr].rope_table_idx].scaling.attention));
        auto* keys = d_kv_[op[kc].kv_slot_idx];
        auto* vals = d_kv_[op[vc].kv_slot_idx];
        const auto& slot = sess.kv_cache_slots[op[kc].kv_slot_idx];
        auto src = [&](int j) { return reinterpret_cast<const float*>(d_ptr(sess, op[j].in_tensor_idx[0])); };
        auto weight = [&](int j) { return reinterpret_cast<const float*>(bindings_[i+j].w[0]); };
        SdpaParams p{};
        p.B = 1; p.T_q = 1; p.H = a.H; p.H_kv = a.H_kv; p.D = p.D_v = a.D;
        p.scale = a.f0; p.k_stride = p.v_stride = slot.max_len; p.use_dev_state = 1;
        const size_t tiles = (size_t(p.k_stride) + kShortKv - 1) / kShortKv;
        const bool fit = tiles <= kMaxKvSplits && tiles * p.H * (p.D + 2) <= splitk_floats_;
        if ((kv_tile || fit) && a.H_kv > 0 && a.H % a.H_kv == 0) {
            auto* y = reinterpret_cast<float*>(d_ptr(sess, out));
            const auto* end = y + size_t(a.H) * a.D;
            auto separate = [&](int j) {
                return src(j) >= end || src(j) + op[j].in_numels[0] <= y;
            };
            if (separate(q_src) && separate(k_src) && separate(vt) &&
                (!pos || reinterpret_cast<const float*>(pos) >= end ||
                 reinterpret_cast<const float*>(pos + 1) <= y)) {
                if (stable_pos) overlap_immutable_reads();
                auto launch = [&](auto width, auto size) {
                    constexpr unsigned D = decltype(width)::value;
                    using Vec = std::conditional_t<D == 128, float4, float2>;
                    constexpr bool split = decltype(size)::value == 0;
                    constexpr unsigned tile = split ? kShortKv : decltype(size)::value;
                    constexpr unsigned warps = tile == kShortKv ? 16 : 8;
                    const unsigned parts = split ? (p.k_stride + kShortKv - 1) / kShortKv : 1;
                    const dim3 grid(p.H, parts);
                    kiri_cuda_tiled_decode<Vec,Norm,tile,split><<<grid, 32 * warps, 0, stream_>>>(
                        src(q_src), src(k_src), src(vt), weight(q_src), weight(k_src),
                        bindings_[i+qr].rope_inv_freq, bindings_[i+kr].rope_inv_freq, pos, split ? d_splitk_buf_ : y,
                        reinterpret_cast<float*>(keys), reinterpret_cast<float*>(vals), d_step_state_,
                        p.H / p.H_kv, p.k_stride, op[qr].rope_offset, gain, op[q_src].f0, op[k_src].f0, p.scale);
                    if constexpr (split) {
                        overlap_immutable_reads();
                        kiri_cuda_merge_kv<D,kShortKv><<<p.H,D,0,stream_>>>(
                            d_splitk_buf_, reinterpret_cast<uint8_t*>(y), d_step_state_, parts, p);
                    }
                };
                auto select = [&](auto width) {
                    if (!kv_tile) launch(width, std::integral_constant<int,0>{});
                    else if (kv_tile == 32) launch(width, std::integral_constant<int,32>{});
                    else if (kv_tile == 64) launch(width, std::integral_constant<int,64>{});
                    else launch(width, std::integral_constant<int,kShortKv>{});
                };
                if (a.D == 128) select(std::integral_constant<int,128>{});
                else select(std::integral_constant<int,64>{});
                return count;
            }
        }
        auto dispatch = [&](auto width) {
            constexpr int D = decltype(width)::value;
            if (stable_pos) overlap_immutable_reads();
            kiri_cuda_decode_qkv<D,Norm><<<p.H + 2 * p.H_kv, 32, 0, stream_>>>(
                src(q_src), src(k_src), src(vt), weight(q_src), weight(k_src),
                bindings_[i+qr].rope_inv_freq, bindings_[i+kr].rope_inv_freq, pos, d_query_,
                reinterpret_cast<float*>(keys), reinterpret_cast<float*>(vals), d_step_state_,
                p.H, p.H_kv, p.k_stride, op[qr].rope_offset, gain, op[q_src].f0, op[k_src].f0);
            launch_decode_kv<D>(reinterpret_cast<const uint8_t*>(d_query_), keys, vals, d_ptr(sess, out), p);
        };
        if (a.D == 128) dispatch(std::integral_constant<int,128>{});
        else dispatch(std::integral_constant<int,64>{});
        return count;
    }

    void launch_quant(KiriSession& sess, const CompiledOp& op, const CudaOpBinding& b, int slice) {
        const bool is_w4 = (op.kind == OpKind::W4Linear);
        LinearParams p{};
        p.M = static_cast<uint32_t>(op.M);
        p.N = static_cast<uint32_t>(slice < 0 ? op.N : op.horiz_N[slice]);
        p.K = static_cast<uint32_t>(op.K);
        p.group_size = static_cast<uint32_t>(op.group_size > 0 ? op.group_size : op.K);
        p.n_g = static_cast<uint32_t>(group_cnt(op.K, op.group_size));
        p.packed_stride = static_cast<uint32_t>((op.K + 1) / 2);
        p.g_shift = pow2_shift(p.group_size);
        p.sym = op.flag0 ? 1u : 0u;
        p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
        p.s_dt = static_cast<uint32_t>(op.w1->dtype);
        p.z_dt = op.w2 ? static_cast<uint32_t>(op.w2->dtype) : 0u;
        p.b_dt = op.w3 ? static_cast<uint32_t>(op.w3->dtype) : 0u;
        p.out_dt = static_cast<uint32_t>(op.out_dtype);
        p.res_dt = op.fused_residual ? static_cast<uint32_t>(op.in_dtypes[1]) : 0u;
        p.has_bias = op.w3 ? 1u : 0u;
        p.fused_act = static_cast<uint32_t>(op.fused_act);
        p.fused_res = op.fused_residual ? 1u : 0u;
        p.res_alpha = op.fused_residual_alpha;
        // Scratch was sized for the whole group, so shared slices use one pass.
        p.split_k = (slice < 0 && p.M == 1u) ? choose_split_k(op.N, op.K) : 1u;

        uint8_t *y0, *y1, *y2;
        if (slice >= 0) {
            p.N0 = p.N;
            y0 = y1 = y2 = d_ptr(sess, op.horiz_out_tidx[slice]);
        } else if (op.horiz_count >= 2) {
            p.N0 = static_cast<uint32_t>(op.horiz_N[0]);
            p.N1 = (op.horiz_count >= 3) ? static_cast<uint32_t>(op.horiz_N[1]) : 0u;
            y0 = d_ptr(sess, op.horiz_out_tidx[0]);
            y1 = (op.horiz_count >= 3) ? d_ptr(sess, op.horiz_out_tidx[1]) : y0;
            y2 = d_ptr(sess, op.horiz_out_tidx[op.horiz_count - 1]);
        } else {
            p.N0 = p.N; p.N1 = 0u;
            y0 = y1 = y2 = d_ptr(sess, op.out_tensor_idx);
        }
        uint8_t* x = d_ptr(sess, op.in_tensor_idx[0]);
        uint8_t* res = op.fused_residual ? d_ptr(sess, op.in_tensor_idx[1]) : d_dummy_;

        p.packed_w4 = b.packed_w4;
        if (p.M == 1u && b.packed_w4 && fast_projection(op)) {
            launch_projection(x, b, p, y0, y1, y2);
        } else if (p.M == 1 && b.packed_w4 && can_pack_projection(op)) {
            const unsigned warps = std::min(8u, (p.K + kW4WarpCols - 1) / kW4WarpCols);
            const unsigned rows = warps == 1 ? 4 : 1;
            auto dispatch = [&](auto dtype) {
                kiri_cuda_w4_vector_gemv<decltype(dtype)::value>
                    <<<(p.N + rows - 1) / rows, dim3(32 * warps, rows), 0, stream_>>>(
                        x, reinterpret_cast<const uint4*>(b.w[0]), b.w[1], b.w[3], y0, y1, y2, res, p);
            };
            if (p.x_dt == KIRI_DTYPE_F16) dispatch(std::integral_constant<int,1>{});
            else if (p.x_dt == KIRI_DTYPE_BF16) dispatch(std::integral_constant<int,2>{});
            else dispatch(std::integral_constant<int,0>{});
        } else if (p.M == 1u && is_w4 && !b.packed_w4 && p.sym && p.x_dt == 0u) {
            dim3 grid((p.N + 7u) / 8u, p.split_k, 1u);
            kiri_cuda_w4_gemv_m1_splitk<<<grid, 128, 0, stream_>>>(
                reinterpret_cast<const float*>(x), b.w[0], b.w[1], b.w[3],
                y0, y1, y2, res, d_splitk_buf_, p);
            if (p.split_k > 1u) {
                uint32_t rb = 256u, rg = (p.N + rb - 1u) / rb;
                kiri_cuda_splitk_reduce<<<rg, rb, 0, stream_>>>(d_splitk_buf_, b.w[3], y0, y1, y2, res, p);
            }
        } else if (!is_w4 && p.sym && p.x_dt == KIRI_DTYPE_F32 && p.M <= 65535 &&
                   p.K <= 32 && p.n_g == 1) {
            kiri_cuda_w8_expand<<<dim3((p.N + 127) / 128, p.M), 128, 0, stream_>>>(
                reinterpret_cast<const float*>(x), reinterpret_cast<const int8_t*>(b.w[0]),
                b.w[1], b.w[3], y0, y1, y2, res, p);
        } else if (!is_w4 && p.sym && p.x_dt == KIRI_DTYPE_F32 && p.out_dt == KIRI_DTYPE_F32 &&
                   p.s_dt == KIRI_DTYPE_F16 && p.M <= 65535 && p.N <= 64 &&
                   p.K % 128 == 0 && p.K <= 4096 && p.group_size == 128 &&
                   !p.has_bias && !p.fused_act && !p.fused_res) {
            overlap_immutable_reads();
            kiri_cuda_w8_narrow<1><<<dim3(p.N, p.M), p.K / 4, 0, stream_>>>(
                reinterpret_cast<const float4*>(x), reinterpret_cast<const char4*>(b.w[0]),
                reinterpret_cast<const __half*>(b.w[1]), reinterpret_cast<float*>(y0),
                reinterpret_cast<float*>(y1), reinterpret_cast<float*>(y2), p.N0, p.N1);
        } else if (p.M == 1u && !is_w4) {
            dim3 grid((p.N + 7u) / 8u, p.split_k, 1u);
            kiri_cuda_w8_gemv_m1_splitk<<<grid, 128, 0, stream_>>>(
                x, reinterpret_cast<const int8_t*>(b.w[0]), b.w[1], b.w[2], b.w[3],
                y0, y1, y2, res, d_splitk_buf_, p);
            if (p.split_k > 1u) {
                uint32_t rb = 256u, rg = (p.N + rb - 1u) / rb;
                kiri_cuda_splitk_reduce<<<rg, rb, 0, stream_>>>(d_splitk_buf_, b.w[3], y0, y1, y2, res, p);
            }
        } else if (p.M > 1u && p.M <= 8u && b.packed_w4 && can_pack_projection(op)) {
            const unsigned warps = std::min(8u, (p.K + kW4WarpCols - 1) / kW4WarpCols);
            const unsigned rows = warps == 1 ? 4 : 1;
            auto dispatch = [&](auto dtype) {
                kiri_cuda_w4_vector_gemv_mn<decltype(dtype)::value>
                    <<<(p.N + rows - 1) / rows, dim3(32 * warps, rows), 0, stream_>>>(
                        x, reinterpret_cast<const uint4*>(b.w[0]), b.w[1], b.w[3], y0, y1, y2, res, p);
            };
            if (p.x_dt == KIRI_DTYPE_F16) dispatch(std::integral_constant<int,1>{});
            else if (p.x_dt == KIRI_DTYPE_BF16) dispatch(std::integral_constant<int,2>{});
            else dispatch(std::integral_constant<int,0>{});
        } else if (p.M > 1 && p.group_size && (tf32_ ||
                   (mma_ && p.x_dt == KIRI_DTYPE_F16 && (p.K | p.group_size) % 4 == 0))) {
            constexpr unsigned tiles = 2;
            const unsigned tile_count = ((p.M + 15) / 16) * ((p.N + 8 * tiles - 1) / (8 * tiles));
            constexpr unsigned warps = 4;
            p.split_k = p.n_g >= warps && tile_count < warps * num_sms_ ? warps : 1;
            const unsigned width = 8 * tiles * warps / p.split_k;
            const dim3 grid((p.N + width - 1) / width, (p.M + 15) / 16);
            auto dispatch = [&](auto w4, auto dtype) {
                auto run = [&](auto full) {
                    kiri_cuda_quant_mma<decltype(w4)::value,decltype(dtype)::value,tiles,decltype(full)::value>
                        <<<grid, warps * 32, 0, stream_>>>(x, b.w[0], b.w[1], b.w[2], b.w[3], y0, y1, y2, res, p);
                };
                if (p.sym && p.group_size == kW4PackCols && p.K % kW4PackCols == 0 && (b.packed_w4 || !is_w4)) run(std::true_type{});
                else run(std::false_type{});
            };
            auto typed = [&](auto w4) {
                if ((p.K | p.group_size) % 4) {
                    kiri_cuda_quant_mma<decltype(w4)::value,0,tiles,false,true>
                        <<<grid, warps * 32, 0, stream_>>>(x, b.w[0], b.w[1], b.w[2], b.w[3], y0, y1, y2, res, p);
                } else if (p.x_dt == KIRI_DTYPE_F16) dispatch(w4, std::integral_constant<int,1>{});
                else if (p.x_dt == KIRI_DTYPE_BF16) dispatch(w4, std::integral_constant<int,2>{});
                else dispatch(w4, std::integral_constant<int,0>{});
            };
            if (is_w4) typed(std::true_type{});
            else typed(std::false_type{});
        } else if (p.M <= 8u) {
            uint32_t grd = (p.N + 3u) / 4u;
            if (is_w4) kiri_cuda_w4_gemv_mn<<<grd, 128, 0, stream_>>>(x, b.w[0], b.w[1], b.w[2], b.w[3], y0, y1, y2, res, p);
            else       kiri_cuda_w8_gemv_mn<<<grd, 128, 0, stream_>>>(x, reinterpret_cast<const int8_t*>(b.w[0]), b.w[1], b.w[2], b.w[3], y0, y1, y2, res, p);
        } else {
            const dim3 grid((p.N + 63) / 64, (p.M + 31) / 32);
            auto tile = [&](auto bits) {
                kiri_cuda_linear_tile<decltype(bits)::value><<<grid,128,0,stream_>>>(
                    x, b.w[0], b.w[1], b.w[2], b.w[3], y0, y1, y2, res, p);
            };
            if (is_w4) tile(std::integral_constant<int,4>{});
            else tile(std::integral_constant<int,8>{});
        }
    }

    void launch_fwht(const uint8_t* x, const uint8_t* sign_bytes, uint8_t* y,
                     unsigned m, unsigned k, unsigned block, unsigned in_dt, unsigned out_dt, bool inverse) {
        const auto* signs = reinterpret_cast<const int8_t*>(sign_bytes);
        const size_t blocks = size_t(m) * (k / block);
        if (!blocks) return;
        auto launch = [&](auto width) {
            kiri_cuda_warp_fwht<decltype(width)::value><<<(blocks + 1) / 2, 64, 0, stream_>>>(
                x, signs, y, blocks, k, in_dt, out_dt, inverse);
        };
        switch (block) {
            case 32:  launch(std::integral_constant<int, 32>{}); break;
            case 64:  launch(std::integral_constant<int, 64>{}); break;
            case 128: launch(std::integral_constant<int, 128>{}); break;
            case 256: launch(std::integral_constant<int, 256>{}); break;
            default:
                kiri_cuda_shared_fwht<<<blocks, std::min(block, 256u), 0, stream_>>>(
                    x, signs, y, m, k, block, in_dt, out_dt, 1, inverse);
        }
    }

    int launch_op(KiriSession& sess, CompiledOp& op, const CudaOpBinding& b, bool use_dev_state) {
        switch (op.kind) {
            case OpKind::Constant:
            case OpKind::Reshape: {
                // Loop-fold scales and biases are already resident in the weight buffer.
                const uint8_t* src = op.kind == OpKind::Constant ? b.w[0] : d_ptr(sess, op.in_tensor_idx[0]);
                uint8_t* dst = d_ptr(sess, op.out_tensor_idx);
                if (src == dst) return KIRI_OK;
                uint64_t nb = static_cast<uint64_t>(op.out_numel) * dtype_nbytes(op.out_dtype);
                uint64_t n4 = (nb + 3ul) >> 2u;
                uint32_t blk = 256u, grd = static_cast<uint32_t>((n4 + blk - 1) / blk);
                if (grd > 0) kiri_cuda_copy_bytes<<<grd, blk, 0, stream_>>>(src, dst, nb);
                return KIRI_OK;
            }

            case OpKind::W4Linear:
            case OpKind::W8Linear: {
                if (b.segmented) {
                    for (int h = 0; h < op.horiz_count; ++h)
                        launch_quant(sess, op, bindings_[op.horiz_ops[h]], h);
                } else {
                    launch_quant(sess, op, b, -1);
                }
                return KIRI_OK;
            }

            case OpKind::AffineBypassFfn: {
                if (!op.M || !op.N) return KIRI_OK;
                const auto* x = d_ptr(sess, op.in_tensor_idx[0]);
                auto* y = d_ptr(sess, op.out_tensor_idx);
                auto* tmp = reinterpret_cast<uint8_t*>(d_splitk_buf_);
                LinearParams p{};
                p.M = op.M;
                p.K = op.K;
                if (op.w0) {
                    p.N = op.R;
                    const dim3 grid((p.N + 15) / 16, (p.M + 15) / 16);
                    kiri_cuda_dense_gemm_f32<<<grid, dim3(16,16), 0, stream_>>>(
                        x, b.w[0], nullptr, tmp, nullptr, p);
                    p.K = op.R;
                }
                p.N = op.N;
                p.has_bias = op.w2 != nullptr;
                p.b_dt = op.w2 ? unsigned(op.w2->dtype) : 0u;
                p.fused_res = op.flag0 && op.K == op.N;
                p.res_alpha = 1.f;
                const dim3 grid((p.N + 15) / 16, (p.M + 15) / 16);
                kiri_cuda_dense_gemm_f32<<<grid, dim3(16,16), 0, stream_>>>(
                    op.w0 ? tmp : x, b.w[1], b.w[2], y, x, p);
                return KIRI_OK;
            }

            case OpKind::LicmLinear:
            case OpKind::Linear: {
                LinearParams p{};
                p.M = static_cast<uint32_t>(op.M);
                p.N = static_cast<uint32_t>(op.N);
                p.K = static_cast<uint32_t>(op.K);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.s_dt = static_cast<uint32_t>(op.w0->dtype);
                p.b_dt = op.w1 ? static_cast<uint32_t>(op.w1->dtype) : 0u;
                p.out_dt = static_cast<uint32_t>(op.out_dtype);
                p.res_dt = op.fused_residual ? static_cast<uint32_t>(op.in_dtypes[1]) : 0u;
                p.has_bias = op.w1 ? 1u : 0u;
                p.fused_act = static_cast<uint32_t>(op.fused_act);
                p.fused_res = op.fused_residual ? 1u : 0u;
                p.res_alpha = op.fused_residual_alpha;
                uint8_t* x = d_ptr(sess, op.in_tensor_idx[0]);
                uint8_t* y = d_ptr(sess, op.out_tensor_idx);
                uint8_t* res = op.fused_residual ? d_ptr(sess, op.in_tensor_idx[1]) : d_dummy_;
                if (!p.M || !p.N) return KIRI_OK;
                if (op.kind == OpKind::LicmLinear) {
                    auto* state = reinterpret_cast<LicmState*>(d_licm_ + b.licm_input);
                    float* cached = reinterpret_cast<float*>(d_licm_ + b.licm_output);
                    if (b.compare_input) {
                        const size_t count = size_t(p.M) * p.K;
                        const unsigned blocks = std::min<size_t>((count + 255) / 256, 4 * num_sms_);
                        if (cudaMemsetAsync(&state->changed, 0, sizeof(int), stream_) != cudaSuccess)
                            return KIRI_ERR_INTERNAL;
                        kiri_cuda_compare_licm<<<blocks, 256, 0, stream_>>>(
                            reinterpret_cast<const uint32_t*>(x), state, count);
                    }
                    const dim3 grid((p.N + 15) / 16, (p.M + 15) / 16);
                    kiri_cuda_dense_gemm_f32<<<grid, dim3(16,16), 0, stream_>>>(
                        x, b.w[0], b.w[1], y, res, p, state, cached);
                } else if (p.M == 1 && p.x_dt == p.s_dt && p.K % 4 == 0) {
                    auto run = [&](auto dtype) {
                        kiri_cuda_dense_vec<decltype(dtype)::value><<<(p.N+3)/4,128,0,stream_>>>(x, b.w[0], b.w[1], y, res, p);
                    };
                    if (p.x_dt == 0) run(std::integral_constant<int,0>{});
                    else if (p.x_dt == 1) run(std::integral_constant<int,1>{});
                    else run(std::integral_constant<int,2>{});
                } else if (p.M == 1) {
                    kiri_cuda_dense_gemv_m1<<<(p.N + 3u) / 4u, 128, 0, stream_>>>(x, b.w[0], b.w[1], y, res, p);
                } else if (p.K % 16 == 0 && p.x_dt == p.s_dt &&
                           ((mma_ && p.s_dt == 1) || (tf32_ && p.s_dt == 2))) {
                    const unsigned rows = (p.M + 15) / 16;
                    p.split_k = p.K >= 128 && rows * ((p.N + 15) / 16) < 4u * num_sms_ ? 4 : 1;
                    const unsigned width = 64 / p.split_k;
                    auto run = [&](auto bf16) {
                        kiri_cuda_dense_mma<decltype(bf16)::value><<<dim3((p.N+width-1)/width,rows),128,0,stream_>>>(
                            reinterpret_cast<const uint2*>(x), reinterpret_cast<const uint2*>(b.w[0]), b.w[1], y, res, p);
                    };
                    if (p.x_dt == 1) run(std::false_type{});
                    else run(std::true_type{});
                } else if (p.x_dt == 0 && p.s_dt == 0 && p.K % 16 == 0) {
                    const dim3 grid((p.N + 63) / 64, (p.M + 31) / 32);
                    kiri_cuda_linear_tile<0><<<grid,128,0,stream_>>>(
                        x, b.w[0], nullptr, nullptr, b.w[1], y, nullptr, nullptr, res, p);
                } else {
                    dim3 grid((p.N + 15u) / 16u, (p.M + 15u) / 16u);
                    kiri_cuda_dense_gemm_f32<<<grid, dim3(16,16), 0, stream_>>>(x, b.w[0], b.w[1], y, res, p);
                }
                return KIRI_OK;
            }

            case OpKind::SharedFwht:
                launch_fwht(d_ptr(sess, op.in_tensor_idx[0]), b.w[0], d_ptr(sess, op.out_tensor_idx),
                            op.M, op.K, op.block_size, op.in_dtypes[0], op.out_dtype, op.flag0);
                return KIRI_OK;

            case OpKind::TrellisLinear: {
                if (!op.M || !op.N) return KIRI_OK;
                uint8_t* x = d_ptr(sess, op.in_tensor_idx[0]);
                const bool rotate = op.w2 && !op.flag0;
                if (rotate) {
                    // A normalized butterfly can still overflow an FP16 activation.
                    launch_fwht(x, b.w[2], d_fwht_scratch_, op.M, op.K, op.block_size,
                                op.in_dtypes[0], KIRI_DTYPE_F32, false);
                    x = d_fwht_scratch_;
                }
                TrellisLaunch p{};
                p.x = x;
                p.res = op.fused_residual ? d_ptr(sess, op.in_tensor_idx[1]) : nullptr;
                p.lut = b.trellis_lut;
                p.original = d_ptr(sess, op.in_tensor_idx[0]);
                p.original_dt = op.in_dtypes[0];
                if (op.w_sp_row_ptr) {
                    p.row_ptr = reinterpret_cast<const int32_t*>(b.sparse[0]);
                    p.columns = b.sparse[1]; p.values = b.sparse[2];
                    p.short_col = op.w_sp_col_idx->dtype == KIRI_DTYPE_U16;
                    p.value_dt = op.w_sp_vals->dtype;
                }
                p.M = op.M; p.K = op.K; p.tile_n = op.trellis_tile_n;
                p.bits = op.trellis_k_bits; p.mask = (1u << op.trellis_L) - 1;
                p.tile_bytes = kiri::trellis::tile_bytes(op.trellis_tile_n, op.trellis_L, op.trellis_k_bits);
                p.blocks_per_tile = (p.tile_n + 15) / 16;
                p.group_size = op.group_size; p.groups = 1 + (p.K - 1) / p.group_size;
                p.x_dt = rotate ? KIRI_DTYPE_F32 : op.in_dtypes[0];
                p.s_dt = op.w1->dtype; p.out_dt = op.out_dtype;
                p.res_dt = op.in_dtypes[1]; p.alpha = op.fused_residual_alpha;
                p.act = static_cast<unsigned>(op.fused_act);
                auto part = [&](int h) {
                    const auto& desc = h ? sess.ops[op.horiz_ops[h]] : op;
                    const auto& bind = h ? bindings_[op.horiz_ops[h]] : b;
                    const unsigned n = op.horiz_count ? op.horiz_N[h] : op.N;
                    const unsigned blocks = (n / p.tile_n) * p.blocks_per_tile + (n % p.tile_n + 15) / 16;
                    return TrellisSlice{bind.w[0], bind.w[1], bind.w_scale_row, desc.w7 ? bind.w[7] : nullptr,
                                        d_ptr(sess, desc.out_tensor_idx), n, blocks,
                                        desc.w_scale_row ? unsigned(desc.w_scale_row->dtype) : 0,
                                        desc.w7 ? unsigned(desc.w7->dtype) : 0, bind.packed_trellis};
                };
                p.first = part(0);
                if (op.horiz_count > 1) p.second = part(1);
                if (op.horiz_count > 2) p.third = part(2);
                const TrellisLaunch epilogue = p;
                if (op.w3) {
                    // The correction precedes CSR, activation and residual.
                    p.row_ptr = nullptr; p.res = nullptr; p.act = 0;
                }
                const unsigned blocks = p.first.blocks + p.second.blocks + p.third.blocks;
                const bool ih4 = op.trellis_codebook == kiri::trellis::kCodebookIh4;
                const bool full = p.tile_n % 16 == 0 && p.first.packed &&
                                  (!p.second.blocks || p.second.packed) && (!p.third.blocks || p.third.packed);
                const bool byte_half = full && p.s_dt == KIRI_DTYPE_U8 && p.first.sr_dt == KIRI_DTYPE_F16 &&
                                       (!p.second.blocks || p.second.sr_dt == KIRI_DTYPE_F16) &&
                                       (!p.third.blocks || p.third.sr_dt == KIRI_DTYPE_F16);
                if (ih4 && p.M == 1 && p.K % 4 == 0 && p.group_size >= 4 &&
                    (p.group_size & (p.group_size - 1)) == 0) {
                    if (p.K >= 512 && byte_half && p.x_dt == KIRI_DTYPE_F32)
                        kiri_cuda_trellis_gemv<4, true><<<dim3(blocks, 4), 256, 0, stream_>>>(p);
                    else if (p.K >= 512 && full)
                        kiri_cuda_trellis_gemv<4><<<dim3(blocks, 4), 256, 0, stream_>>>(p);
                    else
                        kiri_cuda_trellis_gemv<1><<<blocks, 256, 0, stream_>>>(p);
                } else if (ih4 && p.M >= 16 && p.group_size % 16 == 0 &&
                    (tf32_ || (mma_ && p.x_dt == KIRI_DTYPE_F16))) {
                    const auto grid = row_grid(blocks, (p.M + 15) / 16);
                    auto run = [&](auto type) {
                        constexpr int dt = decltype(type)::value;
                        if (p.group_size == 64 && p.K % 64 == 0 && p.groups >= 4 && p.M % 16 == 0 && byte_half)
                            kiri_cuda_trellis_mma<dt, 4, true><<<grid, 128, 0, stream_>>>(p);
                        else if (p.groups >= 4)
                            kiri_cuda_trellis_mma<dt, 4><<<grid, 128, 0, stream_>>>(p);
                        else
                            kiri_cuda_trellis_mma<dt, 1><<<grid, 32, 0, stream_>>>(p);
                    };
                    if (p.x_dt == KIRI_DTYPE_F32) run(std::integral_constant<int, 0>{});
                    else if (p.x_dt == KIRI_DTYPE_F16) run(std::integral_constant<int, 1>{});
                    else run(std::integral_constant<int, 2>{});
                } else {
                    auto run = [&](auto rows) {
                        constexpr int r = decltype(rows)::value;
                        const auto grid = row_grid(blocks, (p.M + r - 1) / r);
                        if (ih4) kiri_cuda_trellis_dot<r, true><<<grid, 256, 0, stream_>>>(p);
                        else kiri_cuda_trellis_dot<r, false><<<grid, 256, 0, stream_>>>(p);
                    };
                    if (p.M == 1) run(std::integral_constant<int, 1>{});
                    else run(std::integral_constant<int, 4>{});
                }
                if (op.w3) {
                    const TrellisFactor v{b.w[4], op.w6 ? b.w[6] : nullptr, unsigned(op.R), p.K,
                        op.group_size_2 > 0 ? unsigned(op.group_size_2) : p.K,
                        unsigned(op.w4->dtype), op.w6 ? unsigned(op.w6->dtype) : 0u};
                    const TrellisFactor u{b.w[3], op.w5 ? b.w[5] : nullptr, p.first.N, unsigned(op.R),
                        unsigned(op.lrq_u_group_size > 0 ? op.lrq_u_group_size : op.R),
                        unsigned(op.w3->dtype), op.w5 ? unsigned(op.w5->dtype) : 0u};
                    kiri_cuda_trellis_rank<false><<<row_grid((v.rows+3)/4, p.M), 128, 0, stream_>>>(
                        epilogue, v, d_splitk_buf_);
                    kiri_cuda_trellis_rank<true><<<row_grid((u.rows+3)/4, p.M), 128, 0, stream_>>>(
                        epilogue, u, d_splitk_buf_);
                }
                return KIRI_OK;
            }

            case OpKind::E8Embedding:
            case OpKind::E8Linear: {
                if (!op.M || !op.N) return KIRI_OK;
                const bool embedding = op.kind == OpKind::E8Embedding;
                uint8_t* x = d_ptr(sess, op.in_tensor_idx[0]);
                if (!embedding && op.w2 != nullptr && !op.flag0) {
                    launch_fwht(x, b.w[2], d_fwht_scratch_, op.M, op.K, op.block_size,
                                op.in_dtypes[0], op.in_dtypes[0], false);
                    x = d_fwht_scratch_;
                }
                const auto* lut = op.k_level <= 4 ? e8_lut_[op.k_level] : nullptr;
                E8Params p{};
                p.M = static_cast<uint32_t>(op.M); p.N = static_cast<uint32_t>(op.N); p.K = static_cast<uint32_t>(op.K);
                p.B_blk = static_cast<uint32_t>((op.K + 7) / 8); p.k_level = static_cast<uint32_t>(op.k_level);
                p.g_blk = static_cast<uint32_t>(op.group_blocks <= 0 ? p.B_blk : static_cast<uint32_t>(op.group_blocks));
                p.n_g = (p.B_blk + p.g_blk - 1u) / p.g_blk;
                p.row_bytes = static_cast<uint32_t>((p.B_blk * 4u * p.k_level + 7u) / 8u);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.s_dt = static_cast<uint32_t>(op.w1->dtype);
                p.b_dt = op.w7 ? static_cast<uint32_t>(op.w7->dtype) : 0u; p.out_dt = static_cast<uint32_t>(op.out_dtype);
                p.res_dt = op.fused_residual ? static_cast<uint32_t>(op.in_dtypes[1]) : 0u;
                p.has_bias = op.w7 ? 1u : 0u; p.fused_act = static_cast<uint32_t>(op.fused_act);
                p.fused_res = op.fused_residual ? 1u : 0u; p.res_alpha = op.fused_residual_alpha;
                p.sr_dt = op.w_scale_row ? static_cast<uint32_t>(op.w_scale_row->dtype) : 0u;
                p.has_scale_row = (!embedding && op.w1->dtype == KIRI_DTYPE_U8 && op.w_scale_row) ? 1u : 0u;
                uint8_t* y = d_ptr(sess, op.out_tensor_idx);
                uint8_t* res = op.fused_residual ? d_ptr(sess, op.in_tensor_idx[1]) : d_dummy_;
                if (embedding) {
                    const unsigned threads = op.w2 ? unsigned(op.block_size) / 8 : 128;
                    const auto grid = row_grid((p.B_blk + threads - 1) / threads, p.M);
                    const size_t shmem = op.w2 ? op.block_size * sizeof(float) : 0;
                    kiri_cuda_e8_embedding<<<grid, threads, shmem, stream_>>>(
                        x, b.w[0], b.w[1], b.w[3], lut, y, p, op.w3 ? op.w3->dtype : KIRI_DTYPE_F32,
                        b.embedding_rows(op), op.w2 ? reinterpret_cast<const int8_t*>(b.w[2]) : nullptr);
                } else if (p.M == 1u) {
                    kiri_cuda_e8_gemv_m1<<<(p.N + 3u) / 4u, 128, 0, stream_>>>(x, b.w[0], b.w[1], b.w[7], lut, y, res, b.w_scale_row, p);
                } else if ((tf32_ || (mma_ && p.x_dt == KIRI_DTYPE_F16)) &&
                           (p.k_level == 3 || p.k_level == 4) && p.g_blk == 16 &&
                           p.K % 128 == 0 && p.n_g >= 4) {
                    const dim3 grid((p.N + 7) / 8, (p.M + 15) / 16);
                    auto launch = [&](auto bits) {
                        auto run = [&](auto split) {
                            constexpr int warps = decltype(split)::value;
                            if (!p.fused_res) overlap_immutable_reads();
                            auto dispatch = [&](auto half) {
                                kiri_cuda_e8_mma<decltype(bits)::value,warps,decltype(half)::value>
                                    <<<grid, warps * 32, 0, stream_>>>(x, b.w[0], b.w[1], b.w[7], lut, y, res, b.w_scale_row, p);
                            };
                            if (p.x_dt == KIRI_DTYPE_F32) dispatch(std::false_type{});
                            else dispatch(std::true_type{});
                        };
                        const unsigned tiles = grid.x * grid.y;
                        if (p.n_g >= 16 && tiles < 2u * num_sms_) run(std::integral_constant<int,16>{});
                        else if (p.n_g >= 8 && tiles < 4u * num_sms_) run(std::integral_constant<int,8>{});
                        else run(std::integral_constant<int,4>{});
                    };
                    if (p.k_level == 3) launch(std::integral_constant<int,3>{});
                    else launch(std::integral_constant<int,4>{});
                } else {
                    auto tiled = [&](auto width) {
                        constexpr unsigned block = decltype(width)::value;
                        const dim3 grid((p.N + block - 1) / block, (p.M + block - 1) / block);
                        kiri_cuda_e8_gemm_f32<block><<<grid, 128, 0, stream_>>>(
                            x, b.w[0], b.w[1], b.w[7], lut, y, res, b.w_scale_row, p);
                    };
                    // Reuse each code over more rows once there are enough
                    // output tiles to keep all SMs busy.
                    const size_t tiles = size_t((p.N + 31) / 32) * ((p.M + 31) / 32);
                    if (p.M > 16 && p.N > 16 && tiles * (p.x_dt ? 1 : 2) >= num_sms_)
                        tiled(std::integral_constant<int,32>{});
                    else tiled(std::integral_constant<int,16>{});
                }
                return KIRI_OK;
            }

            case OpKind::Embedding: {
                EmbedParams p{};
                p.M = static_cast<uint32_t>(op.M); p.V = static_cast<uint32_t>(op.N); p.D = static_cast<uint32_t>(op.K);
                p.idx_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.w_dt = static_cast<uint32_t>(op.w0->dtype);
                p.s_dt = op.w1 ? static_cast<uint32_t>(op.w1->dtype) : 0u; p.out_dt = static_cast<uint32_t>(op.out_dtype);
                p.has_scales = op.w1 ? 1u : 0u;
                p.packed_w4 = b.packed_w4;
                p.n_g = (op.w1 && op.w1->shape.size() >= 2) ? static_cast<uint32_t>(op.w1->shape[1]) : 1u;
                p.group_size = (op.group_size > 0) ? static_cast<uint32_t>(op.group_size) : ((p.D + p.n_g - 1u) / (p.n_g ? p.n_g : 1u));
                if (!p.D || !p.M) return KIRI_OK;
                auto run = [&](auto width) {
                    constexpr int n = decltype(width)::value;
                    const dim3 grid((p.D + n * 128 - 1) / (n * 128), std::min(65535u, p.M));
                    kiri_cuda_embedding<n><<<grid, 128, 0, stream_>>>(
                        d_ptr(sess, op.in_tensor_idx[0]), b.w[0], b.w[1], d_ptr(sess, op.out_tensor_idx),
                        p, b.embedding_rows(op));
                };
                if (p.has_scales && (p.w_dt == KIRI_DTYPE_I8 || p.w_dt == KIRI_DTYPE_U8) &&
                    p.out_dt == KIRI_DTYPE_F32 && p.group_size && (p.D | p.group_size) % 4 == 0)
                    run(std::integral_constant<int,4>{});
                else run(std::integral_constant<int,1>{});
                return KIRI_OK;
            }

            case OpKind::RmsNorm:
            case OpKind::LayerNorm:
            case OpKind::FusedResidualRmsNorm: {
                NormParams p{};
                p.M = static_cast<uint32_t>(op.M); p.D = static_cast<uint32_t>(op.K); p.eps = op.f0;
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.w_dt = op.w0 ? static_cast<uint32_t>(op.w0->dtype) : 0u;
                p.b_dt = op.w1 ? static_cast<uint32_t>(op.w1->dtype) : 0u; p.y_dt = static_cast<uint32_t>(op.out_dtype);
                p.has_w = op.w0 ? 1u : 0u; p.has_b = op.w1 ? 1u : 0u;
                uint32_t th = (p.D >= 256u) ? 256u : (p.D >= 128u ? 128u : (p.D >= 64u ? 64u : 32u));
                if (!p.M || !p.D) return KIRI_OK;
                if (p.x_dt == 0 && p.y_dt == 0 && p.has_w && p.w_dt == 0 &&
                    p.D % 128 == 0 && p.D / 4 <= 1024 &&
                    (op.kind != OpKind::LayerNorm || !p.has_b || p.b_dt == 0) &&
                    (op.kind != OpKind::FusedResidualRmsNorm || op.in_dtypes[1] == KIRI_DTYPE_F32)) {
                    if (op.kind == OpKind::LayerNorm) {
                        overlap_immutable_reads();
                        kiri_cuda_rms4<0,false,true><<<p.M,p.D/4,0,stream_>>>(
                            reinterpret_cast<const float4*>(d_ptr(sess, op.in_tensor_idx[0])), nullptr,
                            reinterpret_cast<const float4*>(b.w[0]), nullptr,
                            reinterpret_cast<float4*>(d_ptr(sess, op.out_tensor_idx)), p.eps,
                            p.has_b ? reinterpret_cast<const float4*>(b.w[1]) : nullptr);
                    } else if (p.D == 128) launch_rms4<128>(sess, op, b);
                    else if (p.D == 8 * 128) launch_rms4<8 * 128>(sess, op, b);
                    else if (p.D == 16 * 128) launch_rms4<16 * 128>(sess, op, b);
                    else launch_rms4<0>(sess, op, b);
                } else if (op.kind == OpKind::RmsNorm) {
                    kiri_cuda_rms_norm<<<p.M, th, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), b.w[0], d_ptr(sess, op.out_tensor_idx), p);
                } else if (op.kind == OpKind::FusedResidualRmsNorm) {
                    kiri_cuda_fused_residual_rms_norm<<<p.M, th, 0, stream_>>>(
                        d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.in_tensor_idx[1]), b.w[0],
                        d_ptr(sess, op.aux_out_tensor_idx), d_ptr(sess, op.out_tensor_idx), p);
                } else {
                    kiri_cuda_layer_norm<<<p.M, th, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), b.w[0], b.w[1], d_ptr(sess, op.out_tensor_idx), p);
                }
                return KIRI_OK;
            }

            case OpKind::FusedSwiglu: {
                uint64_t n = static_cast<uint64_t>(op.out_numel);
                uint32_t blk = 256u, grd = static_cast<uint32_t>((n + blk - 1) / blk);
                kiri_cuda_fused_swiglu<<<grd, blk, 0, stream_>>>(
                    d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.in_tensor_idx[1]),
                    d_ptr(sess, op.out_tensor_idx), n, static_cast<uint32_t>(op.out_dtype));
                return KIRI_OK;
            }

            case OpKind::Silu: case OpKind::Gelu: case OpKind::Relu: case OpKind::Sigmoid:
            case OpKind::Tanh: case OpKind::Neg: case OpKind::Exp: case OpKind::Log:
            case OpKind::Sqrt: case OpKind::Sin: case OpKind::Cos: case OpKind::Scale: case OpKind::Cast: {
                UnaryParams p{};
                p.n = static_cast<uint64_t>(op.out_numel);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.y_dt = static_cast<uint32_t>(op.out_dtype);
                p.alpha = op.f0; p.beta = op.scale_bias;
                switch (op.kind) {
                    case OpKind::Cast: p.opcode = 0u; break; case OpKind::Silu: p.opcode = 1u; break;
                    case OpKind::Gelu: p.opcode = op.flag0 ? 3u : 2u; break; case OpKind::Relu: p.opcode = 4u; break;
                    case OpKind::Sigmoid: p.opcode = 5u; break; case OpKind::Tanh: p.opcode = 6u; break;
                    case OpKind::Neg: p.opcode = 7u; break; case OpKind::Exp: p.opcode = 8u; break;
                    case OpKind::Log: p.opcode = 9u; break; case OpKind::Sqrt: p.opcode = 10u; break;
                    case OpKind::Sin: p.opcode = 11u; break; case OpKind::Cos: p.opcode = 12u; break;
                    case OpKind::Scale: p.opcode = 13u; break; default: p.opcode = 0u; break;
                }
                uint32_t blk = 256u, grd = static_cast<uint32_t>((p.n + blk - 1) / blk);
                if (grd > 0) kiri_cuda_unary_op<<<grd, blk, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::Add: case OpKind::Sub: case OpKind::Mul: case OpKind::Div: case OpKind::ResidualAdd: {
                BinaryParams p{};
                p.n = static_cast<uint64_t>(op.out_numel);
                p.a_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.b_dt = static_cast<uint32_t>(op.in_dtypes[1]);
                p.y_dt = static_cast<uint32_t>(op.out_dtype); p.alpha = op.f0;
                p.opcode = (op.kind == OpKind::Add) ? 0u : (op.kind == OpKind::Sub) ? 1u : (op.kind == OpKind::Mul) ? 2u : (op.kind == OpKind::Div) ? 3u : 4u;
                const bool needs_bcast = (op.ndim > 0) &&
                    (op.in_numels[0] != op.out_numel || op.in_numels[1] != op.out_numel);
                p.ndim = needs_bcast ? static_cast<uint32_t>(op.ndim) : 0u;
                for (uint32_t d = 0; d < p.ndim; ++d) {
                    p.strides_a[d] = op.strides_a[d]; p.strides_b[d] = op.strides_b[d]; p.out_strides[d] = op.out_strides[d];
                }
                uint32_t blk = 256u, grd = static_cast<uint32_t>((p.n + blk - 1) / blk);
                if (grd > 0) kiri_cuda_binary_op<<<grd, blk, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.in_tensor_idx[1]), d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::Transpose: {
                uint8_t* src = d_ptr(sess, op.in_tensor_idx[0]), *dst = d_ptr(sess, op.out_tensor_idx);
                if (!op.out_numel) return KIRI_OK;
                if (identity_transpose(op)) {
                    if (src == dst) return KIRI_OK;
                    uint64_t nb = static_cast<uint64_t>(op.out_numel) * dtype_nbytes(op.out_dtype);
                    uint64_t n4 = (nb + 3ul) >> 2u;
                    kiri_cuda_copy_bytes<<<static_cast<uint32_t>((n4 + 255) / 256), 256, 0, stream_>>>(src, dst, nb);
                    return KIRI_OK;
                }
                if (try_transpose_pair(op, src, dst)) return KIRI_OK;
                TransposeParams p{};
                p.n = static_cast<uint64_t>(op.out_numel); p.elem_sz = static_cast<uint32_t>(dtype_nbytes(op.out_dtype)); p.ndim = static_cast<uint32_t>(op.ndim);
                for (int d = 0; d < op.ndim; ++d) { p.strides_a[d] = op.strides_a[d]; p.out_strides[d] = op.out_strides[d]; }
                kiri_cuda_transpose<<<static_cast<uint32_t>((p.n + 255) / 256), 256, 0, stream_>>>(src, dst, p);
                return KIRI_OK;
            }

            case OpKind::Concat: {
                // Each input is a rectangle in the output, including for
                // non-trailing axes. The copies are captured on the device.
                const size_t inner = size_t(op.inner_size) * dtype_nbytes(op.out_dtype);
                const size_t stride = size_t(op.out_axis_dim) * inner;
                auto* dst = d_ptr(sess, op.out_tensor_idx);
                if (!op.out_numel) return KIRI_OK;
                for (int j = 0; j < op.num_inputs; ++j) {
                    const size_t width = size_t(op.concat_dims[j]) * inner;
                    if (!width) continue;
                    if (cudaMemcpy2DAsync(dst, stride, d_ptr(sess, op.in_tensor_idx[j]), width,
                                          width, op.outer_size, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                        return KIRI_ERR_INTERNAL;
                    dst += width;
                }
                return KIRI_OK;
            }

            case OpKind::ReduceSum: case OpKind::ReduceMean: {
                if (!op.out_numel) return KIRI_OK;
                const double scale = op.kind == OpKind::ReduceMean ? 1.0 / double(op.in_axis_dim) : 1.0;
                auto launch = [&](auto lanes) {
                    constexpr int width = decltype(lanes)::value, tile = 128 / width;
                    kiri_cuda_reduce_axis<width><<<(op.out_numel + tile - 1) / tile, 128, 0, stream_>>>(
                        d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.out_tensor_idx), op.out_numel,
                        op.in_axis_dim, op.inner_size, scale, op.in_dtypes[0], op.out_dtype);
                };
                if (op.in_axis_dim >= 32 && op.inner_size < 8) launch(std::integral_constant<int,32>{});
                else launch(std::integral_constant<int,1>{});
                return KIRI_OK;
            }

            case OpKind::RelShift: {
                if (!op.out_numel) return KIRI_OK;
                kiri_cuda_rel_shift<<<(op.out_numel + 255) / 256, 256, 0, stream_>>>(
                    d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.out_tensor_idx), op.out_numel,
                    op.T_q, op.L_in, op.L_out, op.in_dtypes[0], op.out_dtype);
                return KIRI_OK;
            }

            case OpKind::Slice: {
                SliceParams p{};
                p.outer = static_cast<uint64_t>(op.outer_size); p.out_axis = static_cast<uint64_t>(op.out_axis_dim);
                p.in_axis = static_cast<uint64_t>(op.in_axis_dim); p.inner = static_cast<uint64_t>(op.inner_size);
                p.start = static_cast<uint64_t>(op.slice_start); p.elem_sz = static_cast<uint32_t>(dtype_nbytes(op.out_dtype));
                uint64_t tot = p.outer * p.out_axis * p.inner;
                if (tot > 0) {
                    overlap_immutable_reads();
                    kiri_cuda_slice<<<static_cast<uint32_t>((tot + 255) / 256), 256, 0, stream_>>>(
                        d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.out_tensor_idx), p);
                }
                return KIRI_OK;
            }

            case OpKind::Glu: {
                GluParams p{};
                p.outer = static_cast<uint64_t>(op.M); p.half_dim = static_cast<uint64_t>(op.K); p.inner = 1ul;
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.y_dt = static_cast<uint32_t>(op.out_dtype);
                uint64_t tot = p.outer * p.half_dim;
                if (tot > 0) kiri_cuda_glu<<<static_cast<uint32_t>((tot + 255) / 256), 256, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::Softmax:
            case OpKind::LogSoftmax: {
                SoftmaxParams p{};
                p.outer = static_cast<uint64_t>(op.outer_size); p.axis_dim = static_cast<uint32_t>(op.in_axis_dim);
                p.inner = static_cast<uint64_t>(op.inner_size); p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.y_dt = static_cast<uint32_t>(op.out_dtype); p.is_log = (op.kind == OpKind::LogSoftmax) ? 1u : 0u;
                uint64_t tot = p.outer * p.inner;
                if (!tot || !p.axis_dim) return KIRI_OK;
                const auto* x = d_ptr(sess, op.in_tensor_idx[0]);
                auto* y = d_ptr(sess, op.out_tensor_idx);
                if (p.inner == 1 && p.axis_dim >= 16 && p.axis_dim <= 512) {
                    const unsigned blocks = unsigned((tot + 3) / 4);
                    if (p.axis_dim <= 128)
                        kiri_cuda_softmax_rows<4><<<blocks, dim3(32, 4), 0, stream_>>>(x, y, p);
                    else
                        kiri_cuda_softmax_rows<16><<<blocks, dim3(32, 4), 0, stream_>>>(x, y, p);
                } else {
                    kiri_cuda_softmax<<<unsigned((tot + 127) / 128), 128, 0, stream_>>>(x, y, p);
                }
                return KIRI_OK;
            }

            case OpKind::Rope: {
                const RopeTable& tab = sess.rope_tables[static_cast<size_t>(op.rope_table_idx)];
                RopeParams p{};
                p.B = static_cast<uint32_t>(op.B); p.H = static_cast<uint32_t>(op.H); p.T = static_cast<uint32_t>(op.T_q);
                p.D = static_cast<uint32_t>(op.D); p.half_dim = static_cast<uint32_t>(tab.half);
                p.rotary_dim = static_cast<uint32_t>(op.rotary_dim > 0 ? op.rotary_dim : op.D);
                p.rope_offset = op.rope_offset; p.is_bthd = op.flag0 ? 1u : 0u; p.interleaved = op.flag1 ? 1u : 0u;
                p.has_dyn_pos = (op.flag2 && op.num_inputs >= 2) ? 1u : 0u;
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]);
                p.attention_factor = static_cast<float>(tab.scaling.attention);
                p.pos_dt = p.has_dyn_pos ? static_cast<uint32_t>(op.in_dtypes[1]) : 0u;
                p.y_dt = static_cast<uint32_t>(op.out_dtype);
                const unsigned tx = std::min(p.half_dim, 128u);
                const auto grid = row_grid((p.half_dim + tx - 1u) / tx, p.B * p.H * p.T);
                kiri_cuda_rope<<<grid, tx, 0, stream_>>>(
                    d_ptr(sess, op.in_tensor_idx[0]), b.rope_inv_freq,
                    p.has_dyn_pos ? d_ptr(sess, op.in_tensor_idx[1]) : d_dummy_,
                    d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::KvCacheUpdate: {
                KvCacheSlot& slot = sess.kv_cache_slots[static_cast<size_t>(op.kv_slot_idx)];
                const RuntimeShape& s0 = sess.runtime_shapes[op.in_tensor_idx[0]];
                const int64_t t_new = op.in_axis_dim;
                const int64_t max_len = slot.max_len;
                const int64_t count = min_val(t_new, max_len);
                const int64_t skip = t_new - count;
                const uint32_t elem_sz = static_cast<uint32_t>(dtype_nbytes(op.out_dtype));

                KvUpdateParams p{};
                p.outer = static_cast<uint64_t>(op.outer_size); p.count = static_cast<uint64_t>(count);
                p.t_new = static_cast<uint64_t>(t_new); p.max_len = static_cast<uint64_t>(max_len);
                p.skip = static_cast<uint64_t>(skip); p.inner = static_cast<uint64_t>(op.inner_size);
                p.elem_sz = elem_sz; p.use_dev_state = use_dev_state ? 1u : 0u;
                if (!use_dev_state) {
                    const bool same = slot.cur_len && same_kv_shape(sess, op, slot);
                    const int64_t prev = same ? slot.cur_len : 0;
                    if ((!slot.ring && t_new > max_len - prev) || !p.outer || !p.inner ||
                        p.outer > slot.capacity_bytes / (p.max_len * p.inner * elem_sz))
                        return KIRI_ERR_SHAPE;
                    sess.state_invalid = true;
                    if (!same || t_new >= max_len) slot.layout.start = 0;
                    p.pos = static_cast<uint64_t>((t_new >= max_len) ? 0 : ((slot.layout.start + prev) % max_len));
                    slot.layout.shape = s0; slot.layout.outer = op.outer_size; slot.layout.inner = op.inner_size;
                    slot.layout.position = (same ? slot.layout.position : 0) + t_new;
                    slot.cur_len = min_val(max_len, prev + t_new);
                    if (slot.cur_len == max_len) slot.layout.start = (static_cast<int64_t>(p.pos) + count) % max_len;
                    slot.layout.pending_readback = false;
                    RuntimeShape& sout = sess.runtime_shapes[op.out_tensor_idx];
                    sout = s0; sout.dims[op.axis] = slot.cur_len;
                    op.out_numel = static_cast<size_t>(sout.numel());
                }
                uint64_t tot = p.outer * p.count * p.inner;
                if (tot > 0) {
                    kiri_cuda_kv_cache_update<<<static_cast<uint32_t>((tot + 255) / 256), 256, 0, stream_>>>(
                        d_ptr(sess, op.in_tensor_idx[0]), d_kv_[static_cast<size_t>(op.kv_slot_idx)], d_step_state_, p);
                }
                if (slot.layout.materialize && slot.cur_len > 0) {
                    KvMatParams mp{};
                    mp.outer = p.outer; mp.cur_len = static_cast<uint64_t>(slot.cur_len); mp.max_len = p.max_len;
                    mp.start = static_cast<uint64_t>(slot.layout.start); mp.inner = p.inner; mp.elem_sz = elem_sz;
                    mp.use_dev_state = use_dev_state ? 1u : 0u;
                    uint64_t mt = mp.outer * mp.cur_len * mp.inner;
                    kiri_cuda_kv_cache_materialize<<<static_cast<uint32_t>((mt + 255) / 256), 256, 0, stream_>>>(
                        d_kv_[static_cast<size_t>(op.kv_slot_idx)], d_ptr(sess, op.out_tensor_idx), d_step_state_, mp);
                }
                return KIRI_OK;
            }

            case OpKind::Sdpa: {
                SdpaParams p{};
                p.B = static_cast<uint32_t>(op.B); p.H = static_cast<uint32_t>(op.H); p.H_kv = static_cast<uint32_t>(op.H_kv);
                p.T_q = static_cast<uint32_t>(op.T_q); p.T_kv = static_cast<uint32_t>(op.T_kv);
                p.D = static_cast<uint32_t>(op.D); p.D_v = static_cast<uint32_t>(op.D_v);
                p.scale = op.f0; p.causal = op.flag0 ? 1u : 0u; p.upper_left = op.sdpa_upper_left ? 1u : 0u;
                p.has_mask = op.sdpa_has_mask ? 1u : 0u;
                p.q_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.k_dt = static_cast<uint32_t>(op.in_dtypes[1]);
                p.v_dt = static_cast<uint32_t>(op.in_dtypes[2]); p.o_dt = static_cast<uint32_t>(op.out_dtype);

                const int k_id = sess.kv_by_tensor[op.in_tensor_idx[1]];
                const auto* k_slot = k_id >= 0 ? &sess.kv_cache_slots[static_cast<size_t>(k_id)] : nullptr;
                const bool k_direct = k_slot && !k_slot->layout.materialize;
                uint8_t* k_ptr = k_direct ? d_kv_[static_cast<size_t>(k_id)] : d_ptr(sess, op.in_tensor_idx[1]);
                p.k_stride = k_direct ? static_cast<uint32_t>(k_slot->max_len) : p.T_kv;
                p.k_start = k_direct ? static_cast<uint32_t>(k_slot->layout.start) : 0u;

                const int v_id = sess.kv_by_tensor[op.in_tensor_idx[2]];
                const auto* v_slot = v_id >= 0 ? &sess.kv_cache_slots[static_cast<size_t>(v_id)] : nullptr;
                const bool v_direct = v_slot && !v_slot->layout.materialize;
                uint8_t* v_ptr = v_direct ? d_kv_[static_cast<size_t>(v_id)] : d_ptr(sess, op.in_tensor_idx[2]);
                p.v_stride = v_direct ? static_cast<uint32_t>(v_slot->max_len) : p.T_kv;
                p.v_start = v_direct ? static_cast<uint32_t>(v_slot->layout.start) : 0u;
                p.use_dev_state = (use_dev_state && k_direct && v_direct) ? 1u : 0u;

                uint8_t* m_ptr = d_dummy_;
                if (p.has_mask) {
                    if (op.w0) { m_ptr = b.w[0]; p.m_dt = static_cast<uint32_t>(op.w0->dtype); }
                    else { m_ptr = d_ptr(sess, op.in_tensor_idx[3]); p.m_dt = static_cast<uint32_t>(op.in_dtypes[3]); }
                    for (int d = 0; d < 4; ++d) p.m_stride[d] = op.mask_strides[d];
                }
                auto* q = d_ptr(sess, op.in_tensor_idx[0]);
                auto* out = d_ptr(sess, op.out_tensor_idx);
                if (!p.has_mask && (!p.causal || !p.upper_left) &&
                    (p.D == 128 || p.D == 64) && p.D_v == p.D &&
                    p.q_dt == p.k_dt && p.q_dt == p.v_dt &&
                    p.k_stride == p.v_stride && p.k_start == p.v_start) {
                    if (p.D == 128) launch_decode_kv<128>(q, k_ptr, v_ptr, out, p);
                    else launch_decode_kv<64>(q, k_ptr, v_ptr, out, p);
                } else {
                    switch (attention_span(p.D, p.D_v)) {
                        case 64: launch_decode_kv<64,true>(q, k_ptr, v_ptr, out, p, m_ptr); break;
                        case 128: launch_decode_kv<128,true>(q, k_ptr, v_ptr, out, p, m_ptr); break;
                        default: launch_decode_kv<256,true>(q, k_ptr, v_ptr, out, p, m_ptr); break;
                    }
                }
                return KIRI_OK;
            }

            case OpKind::Conv2d: {
                if (!op.out_numel) return KIRI_OK;
                const auto* x = d_ptr(sess, op.in_tensor_idx[0]);
                auto* y = d_ptr(sess, op.out_tensor_idx);
                const auto* bias = op.w1 ? b.w[1] : nullptr;
                const unsigned b_dt = op.w1 ? unsigned(op.w1->dtype) : 0u;
                if (op.K_h == 1 && op.K_w == 1 && op.groups == 1 && op.C_in >= 16 && op.C_out >= 16 &&
                    !op.pad_h && !op.pad_w && op.stride_h == 1 && op.stride_w == 1 &&
                    op.in_dtypes[0] == KIRI_DTYPE_F32 && op.out_dtype == KIRI_DTYPE_F32 &&
                    op.w0->dtype == KIRI_DTYPE_F32 && !b_dt && op.B <= 65535 && op.C_out <= 65535 * 32) {
                    const size_t spatial = size_t(op.H_out) * op.W_out;
                    const dim3 grid((spatial + 31) / 32, (op.C_out + 31) / 32, op.B);
                    kiri_cuda_pointwise_f32<<<grid, 128, 0, stream_>>>(
                        reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(b.w[0]),
                        reinterpret_cast<const float*>(bias), reinterpret_cast<float*>(y), spatial, op.C_in, op.C_out);
                    return KIRI_OK;
                }
                const Conv2dParams p{op.B, op.C_in, op.C_out, op.H_in, op.W_in, op.H_out, op.W_out, op.K_h, op.K_w,
                    op.stride_h, op.stride_w, op.pad_h, op.pad_w, op.dil_h, op.dil_w, op.groups,
                    unsigned(op.pad_mode), unsigned(op.in_dtypes[0]), unsigned(op.w0->dtype), b_dt, unsigned(op.out_dtype)};
                const unsigned grid = (op.out_numel + 255) / 256;
                if (op.C_in == op.groups && op.K_h == 3 && op.K_w == 3 && op.dil_h == 1 &&
                    op.dil_w == 1 && op.pad_mode == PadMode::Zero)
                    kiri_cuda_conv2d<true><<<grid, 256, 0, stream_>>>(x, b.w[0], bias, y, op.out_numel, p);
                else
                    kiri_cuda_conv2d<false><<<grid, 256, 0, stream_>>>(x, b.w[0], bias, y, op.out_numel, p);
                return KIRI_OK;
            }

            case OpKind::Conv1d: {
                Conv1dParams p{};
                p.B = static_cast<uint32_t>(op.B); p.C_in = static_cast<uint32_t>(op.C_in); p.C_out = static_cast<uint32_t>(op.C_out);
                p.L_in = static_cast<uint32_t>(op.L_in); p.L_out = static_cast<uint32_t>(op.L_out); p.K_w = static_cast<uint32_t>(op.K_w);
                p.stride = static_cast<uint32_t>(op.stride_w); p.pad = static_cast<uint32_t>(op.pad_w); p.dil = static_cast<uint32_t>(op.dil_w);
                p.groups = static_cast<uint32_t>(op.groups); p.pad_mode = static_cast<uint32_t>(op.pad_mode);
                p.x_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.w_dt = static_cast<uint32_t>(op.w0->dtype);
                p.b_dt = op.w1 ? static_cast<uint32_t>(op.w1->dtype) : 0u; p.y_dt = static_cast<uint32_t>(op.out_dtype); p.has_bias = op.w1 ? 1u : 0u;
                dim3 blk(64, 4, 1), grid((p.L_out + 63u) / 64u, (p.C_out + 3u) / 4u, p.B);
                kiri_cuda_conv1d<<<grid, blk, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), b.w[0], b.w[1], d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            case OpKind::Matmul: {
                MatmulParams p{};
                p.batch_count = static_cast<uint32_t>(op.batch_count); p.M = static_cast<uint32_t>(op.M); p.N = static_cast<uint32_t>(op.N); p.K = static_cast<uint32_t>(op.K);
                p.trans_a = op.flag1 ? 1u : 0u; p.trans_b = op.flag0 ? 1u : 0u; p.scale = op.f0;
                p.a_dt = static_cast<uint32_t>(op.in_dtypes[0]); p.b_dt = static_cast<uint32_t>(op.in_dtypes[1]); p.o_dt = static_cast<uint32_t>(op.out_dtype);
                p.batch_ndim = static_cast<uint32_t>(op.batch_ndim);
                for (int d = 0; d < op.batch_ndim; ++d) {
                    p.batch_out_strides[d] = op.batch_out_strides[d]; p.batch_strides_a[d] = op.batch_strides_a[d]; p.batch_strides_b[d] = op.batch_strides_b[d];
                }
                if (!p.M || !p.N || !p.batch_count) return KIRI_OK;
                if (!p.trans_a && !p.trans_b && p.a_dt == KIRI_DTYPE_F32 &&
                    p.b_dt == KIRI_DTYPE_F32 && p.o_dt == KIRI_DTYPE_F32 && p.K >= 32) {
                    dim3 block(32, 4), grid((p.N + 7) / 8, (p.M + 3) / 4, p.batch_count);
                    kiri_cuda_matmul_warp<<<grid, block, 0, stream_>>>(
                        reinterpret_cast<const float*>(d_ptr(sess, op.in_tensor_idx[0])),
                        reinterpret_cast<const float*>(d_ptr(sess, op.in_tensor_idx[1])),
                        reinterpret_cast<float*>(d_ptr(sess, op.out_tensor_idx)), p);
                    return KIRI_OK;
                }
                dim3 blk(16, 8, 1), grid((p.N + 15u) / 16u, (p.M + 7u) / 8u, p.batch_count);
                kiri_cuda_matmul<<<grid, blk, 0, stream_>>>(d_ptr(sess, op.in_tensor_idx[0]), d_ptr(sess, op.in_tensor_idx[1]), d_ptr(sess, op.out_tensor_idx), p);
                return KIRI_OK;
            }

            default:
                return KIRI_ERR_UNSUPPORTED;
        }
    }

    KiriSessionOptions opts_{};
    bool mma_ = false;
    int device_ = -1;
    bool tf32_ = false;
    bool pdl_ = false;
    int num_sms_ = 1;
    int l2_persist_max_ = 0;
    cudaStream_t stream_ = nullptr;
    uint8_t* h_arena_ = nullptr;
    uint8_t* mapped_arena_ = nullptr;
    uint8_t* d_arena_ = nullptr;
    uint8_t* d_weights_ = nullptr;
    uint32_t* e8_lut_[5]{};
    uint8_t* d_licm_ = nullptr;
    size_t licm_bytes_ = 0;
    uint8_t* d_fwht_scratch_ = nullptr;
    uint8_t* d_dummy_ = nullptr;
    size_t max_kv_heads_ = 0;
    size_t splitk_floats_ = 0;
    float* d_splitk_buf_ = nullptr;
    CudaStepState* d_step_state_ = nullptr;
    CudaStepState* h_step_state_ = nullptr;
    int64_t* d_out_tokens_ = nullptr;
    int64_t* d_stop_ids_ = nullptr;
    static constexpr int kStopCap = 256;
    float* d_query_ = nullptr;
    std::vector<size_t> inputs_, outputs_, kv_ops_, embedding_ops_;
    std::vector<unsigned> uses_;
    uint64_t shape_key_ = 0;
    bool shapes_ready_ = false;
    std::vector<uint8_t*> d_kv_;
    std::vector<CudaOpBinding> bindings_;
    std::vector<GraphCacheEntry> graph_cache_;
    size_t scratch_bytes_ = 0;
    size_t repacked_bytes_ = 0;
    uint32_t total_cpu_fallback_ops_ = 0;
    uint32_t gpu_ops_dispatched_ = 0;
    uint32_t cpu_fallback_ops_ = 0;
    bool has_non_kv_runtime_shape_ops_ = false;
};

} // namespace

bool is_available() noexcept {
    get_global().ensure_init();
    return get_global().available;
}

const char* device_name() noexcept {
    get_global().ensure_init();
    return get_global().dev_name.c_str();
}

kiri::hal::GraphBackend* create_backend() noexcept {
    return new (std::nothrow) CudaGraphBackend();
}

} // namespace kiri::cuda
