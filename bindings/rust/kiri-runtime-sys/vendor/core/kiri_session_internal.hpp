/*
 * kiri_session_internal.hpp — Shared internal session/op structures for kiri-runtime v2.
 *
 * Pure C++20 header (no Objective-C, no CUDA headers) shared by the CPU, Metal,
 * and future CUDA graph executors.
 */

#pragma once

#include "kiri_common.hpp"
#include "kiri_graph_ir.hpp"
#include "kiri_runtime.h"
#include "kiri_safetensors.hpp"
#include "hal/kiri_device.hpp"
#include "kiri_wasm_compat.hpp"

#if defined(_WIN32)
#include <malloc.h>
#elif defined(__linux__) && !defined(__wasm__)
#include <sys/mman.h>
#endif

namespace kiri {

inline void* alloc_aligned64(size_t bytes) {
    if (bytes > max_buffer_bytes()) return nullptr;
    const size_t sz = align_up(bytes == 0 ? 64 : bytes, 64);
    size_t clear_bytes = sz;
    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(sz, 64);
#elif defined(__wasm__)
    // memory.grow returns zero-filled pages. Clear previously mapped bytes,
    // including the reused prefix of a block that grew at the heap boundary.
    const size_t old_end = __builtin_wasm_memory_size(0) * 65536u;
    uint32_t raw = kiri_wasm_alloc(static_cast<uint32_t>(sz + 64));
    if (raw != 0u) {
        uintptr_t aligned = (static_cast<uintptr_t>(raw) + sizeof(uint32_t) + 63u) & ~uintptr_t(63u);
        reinterpret_cast<uint32_t*>(aligned)[-1] = raw;
        ptr = reinterpret_cast<void*>(aligned);
        clear_bytes = aligned < old_end ? min_val(sz, old_end - aligned) : 0;
    }
#else
    if (::posix_memalign(&ptr, 64, sz) != 0) {
        ptr = nullptr;
    }
#endif
    if (ptr && clear_bytes) {
        mem_set(ptr, 0, clear_bytes);
    }
    return ptr;
}

inline void free_aligned64(void* ptr) {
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

// Allocate large (>= 2 MiB) zero-initialized buffers with THP hint on Linux.
// Sets mapped_bytes_out > 0 when backed by mmap (must be freed with free_large_aligned).
inline void* alloc_large_aligned(size_t bytes, size_t& mapped_bytes_out) {
    mapped_bytes_out = 0;
#if defined(__linux__) && !defined(__wasm__)
    constexpr size_t kHugePage = 2u << 20;
    if (bytes >= kHugePage && bytes <= max_buffer_bytes() - kHugePage) {
        const size_t sz = align_up(bytes, kHugePage);
        void* ptr = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
            (void)::madvise(ptr, sz, MADV_HUGEPAGE);
#endif
            mapped_bytes_out = sz;
            return ptr;
        }
    }
#endif
    return alloc_aligned64(bytes);
}

inline void free_large_aligned(void* ptr, size_t mapped_bytes) {
    if (!ptr) return;
#if defined(__linux__) && !defined(__wasm__)
    if (mapped_bytes > 0) {
        ::munmap(ptr, mapped_bytes);
        return;
    }
#else
    (void)mapped_bytes;
#endif
    free_aligned64(ptr);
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
    TrellisLinear,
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
    Sin,
    Cos,
    Snake1d,
    Constant,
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
    E8Embedding,
    Transpose,
    Reshape,
    Concat,
    Slice,
    Pad,
    RelShift,
    Stft,
    Istft,
    LengthRegulate,
    KvCacheUpdate,
    Nop,
    FusedSwiglu,
    FusedResidualRmsNorm,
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

// The same base and dimension can be used with different scaling schedules.
struct RopeScaling {
    double factor = 1.0;
    double low = 0.0, high = 0.0;
    double attention = 1.0;

    bool operator==(const RopeScaling& o) const {
        return factor == o.factor && low == o.low && high == o.high && attention == o.attention;
    }
};

struct RopeTable {
    RopeScaling scaling;
    int max_t = 0;
    int half = 0;
    double theta = 0.0;
    size_t position_tensor = SIZE_MAX; // no dynamic position input
    bool valid = false;
    int64_t cached_offset = 0;
    int cached_t = 0;
    kiri::Vec<double> inv_freq; // [half]
    kiri::Vec<float> cos_tab;   // [max_t, half]
    kiri::Vec<float> sin_tab;   // [max_t, half]
};

struct FftPlan {
    int n_fft = 0;
    int work_n = 0;  // radix-2 transform size, padded for non-power-of-two FFTs
    kiri::Vec<float> chirp_re, chirp_im, kernel_re, kernel_im;
    kiri::Vec<double> short_cos, short_sin;
    int log2_n = 0;
    kiri::Vec<int> bitrev;    // pairs of indices to swap, at most work_n entries
    kiri::Vec<float> cos_tab; // [work_n / 2]
    kiri::Vec<float> sin_tab; // [work_n / 2]
    kiri::Vec<float> window;  // [n_fft] centered periodic Hann or custom window
};

struct KvLayout {
    RuntimeShape shape{};
    size_t outer = 0;
    size_t inner = 0;
    int64_t start = 0;
    int64_t position = 0; // Absolute cursor, independent of the ring index.
    bool materialize = false;  // A consumer other than SDPA needs a contiguous tensor.
    mutable bool pending_readback = false;
};

// A table entry owns all batch/head rows for one token range. Pages are
// allocated on append and stay in place when the logical ring wraps.
struct KvPages {
    static constexpr int tokens = 64;
    uint8_t** table = nullptr;
    uint32_t count = 0;
    uint32_t live = 0;
    size_t row_bytes = 0;
    size_t page_bytes = 0;
    int bits = 0; // 0 preserves the graph dtype

    void trim(uint32_t keep) {
        while (live > keep) free_aligned64(table[--live]);
    }
    void release() {
        trim(0);
        free_aligned64(table);
    }
    uint8_t* row(size_t head, size_t pos) const {
        return table[pos / tokens] + (head * tokens + pos % tokens) * row_bytes;
    }
};

struct KvCacheSlot {
    kiri::Str name;
    uint8_t* data = nullptr;
    size_t capacity_bytes = 0;
    size_t mmap_bytes = 0;
    KiriDType dtype = KIRI_DTYPE_F32;
    int axis = 2;
    int64_t max_len = 0;
    int64_t cur_len = 0;
    bool ring = false;
    bool owned_by_backend = false;

    KvLayout layout;
    KvPages pages;

    void copy_to(uint8_t* dst) const {
        if (cur_len == 0) return;
        const size_t step = layout.inner * dtype_nbytes(dtype);
        const size_t first = static_cast<size_t>(min_val(cur_len, max_len - layout.start)) * step;
        const size_t live = static_cast<size_t>(cur_len) * step;
        for (size_t o = 0; o < layout.outer; ++o) {
            const uint8_t* base = data + o * max_len * step;
            mem_copy(dst, base + layout.start * step, first);
            if (first < live) mem_copy(dst + first, base, live - first);
            dst += live;
        }
    }

    KvCacheSlot() = default;
    ~KvCacheSlot() {
        pages.release();
        if (!owned_by_backend) free_large_aligned(data, mmap_bytes);
    }
    KvCacheSlot(const KvCacheSlot&) = delete;
    KvCacheSlot& operator=(const KvCacheSlot&) = delete;
    KvCacheSlot(KvCacheSlot&& o) noexcept
        : name(kiri::move_val(o.name)), data(o.data), capacity_bytes(o.capacity_bytes),
          mmap_bytes(o.mmap_bytes),
          dtype(o.dtype), axis(o.axis), max_len(o.max_len), cur_len(o.cur_len),
          ring(o.ring), owned_by_backend(o.owned_by_backend), layout(o.layout), pages(o.pages) {
        o.pages = {};
        o.data = nullptr; o.capacity_bytes = 0; o.mmap_bytes = 0; o.cur_len = 0; o.owned_by_backend = false;
    }
    KvCacheSlot& operator=(KvCacheSlot&& o) noexcept {
        if (this != &o) {
            pages.release();
            pages = o.pages;
            o.pages = {};
            if (!owned_by_backend) free_large_aligned(data, mmap_bytes);
            name = kiri::move_val(o.name);
            data = o.data; capacity_bytes = o.capacity_bytes; mmap_bytes = o.mmap_bytes;
            dtype = o.dtype; axis = o.axis;
            max_len = o.max_len; cur_len = o.cur_len; ring = o.ring;
            owned_by_backend = o.owned_by_backend; layout = o.layout;
            o.data = nullptr; o.capacity_bytes = 0; o.mmap_bytes = 0; o.cur_len = 0; o.owned_by_backend = false;
        }
        return *this;
    }
};

enum class PadMode { Zero, Reflect, Replicate, Circular };

struct CompiledOp {
    PadMode pad_mode = PadMode::Zero;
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
    const TensorView* w_scale_row = nullptr;
    // Zipf partitions share a signed vocabulary map. The cold index is ~entry.
    const TensorView* w_row_map = nullptr;
    bool zipf_cold = false;
    bool zipf_scatter = false; // complementary partitions write disjoint rows of one output
    const TensorView* w_sp_row_ptr = nullptr;
    const TensorView* w_sp_col_idx = nullptr;
    const TensorView* w_sp_vals = nullptr;

    // Trellis parameters (OpKind::TrellisLinear)
    int trellis_L = 12;
    int trellis_k_bits = 3;
    int trellis_tile_n = 256;
    int trellis_codebook = 1; // 0=gauss_inv, 1=ih4
    uint32_t trellis_seed = 0x5452454Cu;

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
    int lrq_u_group_size = 0;
    int block_size = 128;
    int n_head = 0;
    bool flag0 = false;
    bool flag1 = false;
    bool flag2 = false;
    ActKind act = ActKind::Silu;

    // Optional fused vertical epilogue (linear / e8_linear / w4_linear / w8_linear)
    ActKind fused_act = ActKind::None;
    bool fused_residual = false;
    float fused_residual_alpha = 1.0f;

    // Runtime Fusion v2 metadata (zero-copy reshape, dual-output residual+RMSNorm, horiz QKV/GateUp)
    bool is_zero_copy_reshape = false;
    uint8_t* aux_out_ptr = nullptr;
    size_t   aux_out_tensor_idx = 0;
    int      horiz_count = 0;
    int      horiz_N[3] = {};
    uint8_t* horiz_out_ptrs[3] = {};
    size_t   horiz_out_tidx[3] = {};
    // Original ops retain their immutable TensorViews even when their
    // dispatch is elided. Each backend chooses its physical layout.
    size_t   horiz_ops[3] = {};

    // Float attributes
    float f0 = 0.0f;
    float scale_bias = 0.0f;
    bool ceil_mode = false;
    int divisor_override = 0;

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
    int stft_mode = 0;
    int stft_length = -1;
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
    int D_v = 0;
    int sdpa_block_q = 1;
    int sdpa_workers = 0; // nonzero when reading paged KV
    bool sdpa_default_scale = true;
    bool sdpa_upper_left = false;
    size_t sdpa_head_stride = 0;
    bool sdpa_has_mask = false;
    kiri::Arr<int64_t, 4> mask_strides{};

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
    int64_t int_divisor = 0;
    int64_t chunks = 0, split_size = 0;
    int64_t part_index = 0, part_count = 0;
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
    kiri::Arr<int64_t, KIRI_MAX_RANK> pad_before{};
    kiri::Arr<int64_t, KIRI_MAX_RANK> pad_after{};
    int64_t pad_int_value = 0;

    // LICM slot index (-1 if none)
    int licm_idx = -1;
    // Algebraic conv acceleration handles (-1 if none)
    int spectral_idx = -1;
    int winograd_ct_idx = -1;
};

struct SpectralConv1dWeight {
    int groups = 0;
    int ci_g = 0;
    int co_g = 0;
    float* w_re = nullptr;  // [groups, 17, co_g, ci_g], pre-scaled by 1/16
    float* w_im = nullptr;  // [groups, 15, co_g, ci_g], pre-scaled by 1/16 (bins 1..15)
};

struct WinogradCt1dWeight {
    int groups = 0;
    int ci_g = 0;
    int co_g = 0;
    int stride = 0;
    float* u = nullptr;     // [groups, 4, co_g * stride, ci_g]
};

struct TemporalChunkPlan {
    size_t start_op = 0;
    size_t end_op = 0;      // inclusive
    size_t in_tensor_idx = 0;
    size_t out_tensor_idx = 0;
    int halo_l = 0;
    int halo_r = 0;
    int chunk_L = 0;
    int max_W = 0;
    int B = 0;
    int C_in = 0;
    int C_out = 0;
    uint8_t* in_buf = nullptr;
    uint8_t* out_buf = nullptr;
    kiri::Vec<size_t> internal_tensors;
};

struct FusionStats {
    uint32_t ops_before = 0;
    uint32_t ops_after = 0;
    uint32_t zero_copy_reshapes = 0;
    uint32_t fused_residual_rms = 0;
    uint32_t fused_swiglu = 0;
    uint32_t fused_horiz_linears = 0;
    size_t   repacked_bytes = 0;
};

int execute_op_cpu(KiriSession& sess, CompiledOp& op);
bool propagate_single_op_shape_cpu(KiriSession& sess, size_t oi, Str& error);
bool propagate_runtime_shapes_cpu(KiriSession& sess);

} // namespace kiri

// =========================================================================
// Concrete KiriSession Definition
// =========================================================================

struct KiriSession {
    kiri::GraphIR graph;
    kiri::SafetensorsFile weights;

    KiriSessionOptions options{};
    kiri::FusionStats fusion_stats{};
    KiriBackendKind active_backend = KIRI_BACKEND_CPU;

    kiri::hal::GraphBackend* backend = nullptr;
    bool arena_owned_by_backend = false;

    uint8_t* arena = nullptr;
    size_t   arena_bytes = 0;
    size_t   arena_mmap_bytes = 0;

    float*   scratch = nullptr;
    size_t   scratch_bytes = 0;
    kiri_cpu::ScratchBuf* kernel_scratch = nullptr;

    // Pre-allocated chunk buffer for F16/BF16 dense weight conversion (256 * max_K)
    float*   w_chunk = nullptr;
    size_t   w_chunk_bytes = 0;

    // Pre-allocated scratch buffer for E8 U8 row-scaled dequantization
    float*   e8_u8_scale_scratch = nullptr;
    size_t   e8_u8_scale_scratch_bytes = 0;

    kiri::Vec<kiri::CompiledOp> ops;
    kiri::Vec<kiri::LicmSlot>   licm_slots;
    kiri::Vec<kiri::RopeTable>  rope_tables;
    kiri::Vec<kiri::FftPlan>    fft_plans;
    kiri::Vec<kiri::SpectralConv1dWeight> spectral_conv_weights;
    kiri::Vec<kiri::WinogradCt1dWeight>   winograd_ct_weights;
    kiri::Vec<kiri::TemporalChunkPlan>    temporal_chunks;
    kiri::Vec<int> op_to_chunk_plan;
    kiri::Vec<kiri::KvCacheSlot> kv_cache_slots;
    kiri::Vec<int> kv_by_tensor;

    // Symbolic dynamic dimension state (pre-allocated at load time -> 0 allocs at run!)
    kiri::Vec<kiri::SymDim>       sym_dims;
    kiri::Vec<kiri::TensorSymMap> tensor_sym_maps;
    kiri::Vec<kiri::RuntimeShape> runtime_shapes;
    bool has_dynamic_dims = false;
    bool has_runtime_shape_ops = false;
    bool shapes_dirty = false;
    bool state_invalid = false;
    bool outputs_valid = false;

    // The graph owns these names for the lifetime of the session.
    kiri::Map<kiri::StrView, size_t> input_name_to_idx;
    kiri::Map<kiri::StrView, size_t> output_name_to_idx;

    uint64_t run_alloc_count = 0;
    kiri::Str last_error;
    const char* exception_error = nullptr;
#if !defined(__wasm__) || defined(__wasm_simd128__)
    size_t prefill_input = SIZE_MAX;
#endif

    ~KiriSession() {
        // Release GPU buffers before their host backing storage.
        delete backend;
        backend = nullptr;
        if (!arena_owned_by_backend) {
            kiri::free_large_aligned(arena, arena_mmap_bytes);
        }
        for (auto& sw : spectral_conv_weights) {
            kiri::free_aligned64(sw.w_re);
            kiri::free_aligned64(sw.w_im);
        }
        for (auto& ww : winograd_ct_weights) {
            kiri::free_aligned64(ww.u);
        }
        for (auto& tc : temporal_chunks) {
            kiri::free_aligned64(tc.in_buf);
            kiri::free_aligned64(tc.out_buf);
        }
        kiri::free_aligned64(scratch);
        kiri_cpu::free_scratch(kernel_scratch);
        kiri::free_aligned64(w_chunk);
        kiri::free_aligned64(e8_u8_scale_scratch);
    }
};
