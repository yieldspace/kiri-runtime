// Shared C++20/C++17 common definitions and kernel C ABI prototypes.
// Included by:
//   - core/kiri_cpu_kernels.cpp    (CPU SIMD / WASM kernel core)
//   - core/cuda/kiri_cuda_kernels.cu (CUDA kernel core)
//   - core/kiri_graph_executor.cpp (Static-arena graph execution engine)

#pragma once

#if defined(__wasm__)
#include <stdint.h>
#include <stddef.h>
#else
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <new>
#endif

#if defined(__wasm__) || defined(__GNUC__) || defined(__clang__)
#define KIRI_EXPORT __attribute__((visibility("default")))
#else
#define KIRI_EXPORT
#endif

#ifndef KIRI_COMMON_CONSTANTS_DEFINED
#define KIRI_COMMON_CONSTANTS_DEFINED

static constexpr int KIRI_DT_NONE = -1;
static constexpr int KIRI_DT_F32  = 0;
static constexpr int KIRI_DT_F16  = 1;
static constexpr int KIRI_DT_BF16 = 2;
static constexpr int KIRI_DT_I8   = 3;

static constexpr int KIRI_U_MODE_W4     = 0;
static constexpr int KIRI_U_MODE_W8     = 1;
static constexpr int KIRI_U_MODE_LINEAR = 2;

static constexpr float KIRI_MIN_SCALE_F16_VAL = 1.0e-7f;
static constexpr float KIRI_MIN_SCALE_F32_VAL = 1.0e-12f;

#endif // KIRI_COMMON_CONSTANTS_DEFINED

#if defined(__cplusplus) && !defined(__CUDACC__)

// Function try blocks keep exceptions inside the C ABI. Never allocate a
// diagnostic while handling an allocation failure. WASM has no C++ exceptions.
#if defined(__wasm__)
#define KIRI_ABI_TRY
#define KIRI_CATCH_STATUS
#define KIRI_CATCH_VOID
#define KIRI_CATCH_LOAD
#define KIRI_CATCH_SESSION
#else
#define KIRI_ABI_TRY try
#define KIRI_CATCH_STATUS \
    catch (const std::bad_alloc&) { return KIRI_ERR_OOM; } \
    catch (...) { return KIRI_ERR_INTERNAL; }
#define KIRI_CATCH_VOID catch (...) { return; }
#define KIRI_CATCH_LOAD \
    catch (const std::bad_alloc&) { kiri::set_load_error("Out of memory loading session"); return nullptr; } \
    catch (...) { kiri::set_load_error("Internal error loading session"); return nullptr; }
#define KIRI_CATCH_SESSION \
    catch (const std::bad_alloc&) { sess->exception_error = "Out of memory"; return KIRI_ERR_OOM; } \
    catch (...) { sess->exception_error = "Internal runtime error"; return KIRI_ERR_INTERNAL; }
#endif

namespace kiri_cpu {
// Element counts, shared across sequential operators in a single session.
struct ScratchPlan {
    uint64_t input = 0, rotated = 0, split = 0, sums = 0, output = 0;
    uint64_t scales = 0, zeros = 0, bias = 0, e8_chunk = 0;
    bool uses_e8 = false;
};

struct ScratchBuf;
bool prepare_scratch(ScratchBuf*& storage, const ScratchPlan& plan);
size_t scratch_bytes(const ScratchBuf& storage) noexcept;
void free_scratch(ScratchBuf* storage) noexcept;

class ScratchScope {
    ScratchBuf* previous;
public:
    ScratchScope(ScratchBuf* storage, uint64_t& allocations) noexcept;
    ~ScratchScope();
    ScratchScope(const ScratchScope&) = delete;
    ScratchScope& operator=(const ScratchScope&) = delete;
};
}  // namespace kiri_cpu

extern "C" {

// ---------------------------------------------------------------------------
// CPU SIMD C-ABI Core (`libkiri_cpu_*`)
// ---------------------------------------------------------------------------

KIRI_EXPORT void kiri_cpu_init(void);
KIRI_EXPORT int kiri_cpu_num_threads(void);
KIRI_EXPORT void kiri_cpu_set_num_threads(int n);
KIRI_EXPORT void kiri_cpu_reserve_scratch(
    size_t max_mk, size_t max_mn, size_t max_n_sc, size_t max_n);
KIRI_EXPORT void kiri_cpu_reserve_e8_chunk(size_t max_k);

KIRI_EXPORT int kiri_cpu_w4_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const uint8_t* qweight_packed,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size, int symmetric);

KIRI_EXPORT int kiri_cpu_w8_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* qweight,
    const void* scales, int s_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size);

KIRI_EXPORT int kiri_cpu_w8_linear_ex(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* qweight,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size, int symmetric);

KIRI_EXPORT int kiri_cpu_e8_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* bias, int b_dtype,
    void* out,
    int k, int group_blocks);

KIRI_EXPORT int kiri_cpu_e8_dequant_rows(
    const uint8_t* codes,
    const void* scales, int s_dtype,
    float* dst_f32,
    int n_start, int chunk_n, int N, int K,
    int k_level, int group_blocks);

KIRI_EXPORT int kiri_cpu_w4_dequant_rows(
    const uint8_t* qweight_packed,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    float* dst_f32,
    int n_start, int chunk_n, int N, int K,
    int group_size, int symmetric);

KIRI_EXPORT int kiri_cpu_w8_dequant_rows(
    const int8_t* qweight,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    float* dst_f32,
    int n_start, int chunk_n, int N, int K,
    int group_size, int symmetric);

KIRI_EXPORT int kiri_cpu_fwht_block(
    const void* x, const int8_t* signs, void* y,
    int M, int stride_in, int stride_out, int n_head,
    int block_size, int inverse, int x_dtype);

KIRI_EXPORT int kiri_cpu_lrq_u_add(
    int M, int N, int r,
    const void* h, int h_dtype,
    const void* u_q, int u_is_int8,
    const void* u_scales, int us_dtype,
    void* out, int out_dtype,
    int group_size);

KIRI_EXPORT int kiri_cpu_fwht_e8_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* fwht_signs, int fwht_block_size,
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* bias, int b_dtype,
    void* out,
    int k_level, int group_blocks);

#if defined(__wasm__)
KIRI_EXPORT int kiri_cpu_lrq_u_add_ex(
    const void* h, const void* u_weight, const void* u_scales,
    const void* u_zeros, const void* bias, void* y,
    int M, int N, int R,
    int u_mode, int u_group_size, int u_symmetric,
    int x_dtype, int u_s_dtype, int u_z_dtype, int b_dtype);

// ---------------------------------------------------------------------------
// Freestanding WASM Runtime Helpers
// ---------------------------------------------------------------------------

KIRI_EXPORT uint32_t kiri_wasm_alloc(uint32_t bytes);
KIRI_EXPORT void kiri_wasm_free(uint32_t ptr);
KIRI_EXPORT uint32_t kiri_wasm_heap_bytes(void);
KIRI_EXPORT uint64_t kiri_wasm_alloc_count(void);
KIRI_EXPORT int kiri_wasm_has_simd128(void);
KIRI_EXPORT int kiri_wasm_abi_version(void);
#endif // defined(__wasm__)

#ifdef KIRI_WITH_CUDA
// ---------------------------------------------------------------------------
// CUDA C-ABI Core (`libkiri_cuda_*`)
// Note: `void*` is used for `cudaStream_t` so CPU-only builds stay clean.
// ---------------------------------------------------------------------------

int kiri_e8_init_tables(void* stream);

int kiri_w4_linear(
    const void* x, const uint8_t* qweight_packed, const void* scales,
    const void* zeros, const void* bias, void* y,
    int M, int N, int K, int group_size, int symmetric,
    int x_dtype, int s_dtype, int z_dtype, int b_dtype,
    void* stream);

int kiri_w8_linear(
    const void* x, const int8_t* qweight, const void* scales,
    const void* zeros, const void* bias, void* y,
    int M, int N, int K, int group_size, int symmetric,
    int x_dtype, int s_dtype, int z_dtype, int b_dtype,
    void* stream);

int kiri_e8_linear(
    const void* x, const uint8_t* codes, const void* scales,
    const void* bias, void* y,
    int M, int N, int K, int k_level, int group_blocks,
    int x_dtype, int s_dtype, int b_dtype,
    void* stream);

int kiri_w4_dequant_rows(
    const uint8_t* qweight_packed, const void* scales, const void* zeros,
    void* dst, int n_start, int chunk_n, int N, int K,
    int group_size, int symmetric,
    int dst_dtype, int s_dtype, int z_dtype,
    void* stream);

int kiri_w8_dequant_rows(
    const int8_t* qweight, const void* scales, const void* zeros,
    void* dst, int n_start, int chunk_n, int N, int K,
    int group_size, int symmetric,
    int dst_dtype, int s_dtype, int z_dtype,
    void* stream);

int kiri_e8_dequant_rows(
    const uint8_t* codes, const void* scales, void* dst,
    int n_start, int chunk_n, int N, int K,
    int k_level, int group_blocks,
    int dst_dtype, int s_dtype,
    void* stream);

int kiri_fwht_block(
    const void* x, const int8_t* signs, void* y,
    int M, int stride_in, int stride_out, int n_head,
    int block_size, int inverse, int x_dtype,
    void* stream);

int kiri_lrq_u_add(
    const void* h, const void* u_weight, const void* u_scales,
    const void* u_zeros, const void* bias, void* y,
    int M, int n_start, int chunk_n, int N, int y_stride, int R,
    int u_mode, int u_group_size, int u_symmetric,
    int x_dtype, int u_s_dtype, int u_z_dtype, int b_dtype,
    void* stream);

int kiri_e8_lrq_m1(
    const void* x, const void* h, const uint8_t* codes, const void* scales,
    const void* bias, const void* u_weight, const void* u_scales,
    const void* u_zeros, void* y,
    int N, int K, int k_level, int group_blocks,
    int R, int u_mode, int u_group_size, int u_symmetric,
    int x_dtype, int s_dtype, int u_s_dtype, int u_z_dtype, int b_dtype,
    void* stream);

int kiri_fwht_e8_linear(
    const void* x, const int8_t* signs, const uint8_t* codes,
    const void* scales, const void* bias, void* y,
    int M, int N, int K, int k_level, int group_blocks, int block_size,
    int x_dtype, int s_dtype, int b_dtype,
    void* stream);

int kiri_fwht_e8_lrq_linear(
    const void* x, const int8_t* signs, const uint8_t* codes,
    const void* scales, const void* h, const void* u_weight,
    const void* u_scales, const void* u_zeros, const void* bias, void* y,
    int M, int N, int K, int R,
    int k_level, int group_blocks, int block_size,
    int u_mode, int u_group_size, int u_symmetric,
    int x_dtype, int s_dtype, int u_s_dtype, int u_z_dtype, int b_dtype,
    void* stream);

int kiri_fwht_w4_linear(
    const void* x, const int8_t* signs, const uint8_t* qweight_packed,
    const void* scales, const void* zeros, const void* bias, void* y,
    int M, int N, int K, int group_size, int symmetric, int block_size,
    int x_dtype, int s_dtype, int z_dtype, int b_dtype,
    void* stream);

int kiri_fwht_w8_linear(
    const void* x, const int8_t* signs, const int8_t* qweight,
    const void* scales, const void* zeros, const void* bias, void* y,
    int M, int N, int K, int group_size, int symmetric, int block_size,
    int x_dtype, int s_dtype, int z_dtype, int b_dtype,
    void* stream);
#endif // KIRI_WITH_CUDA

} // extern "C"

#if !defined(__wasm__)
// Zero-allocation parallel-for backed by the persistent CPU ThreadPool.
KIRI_EXPORT void kiri_cpu_parallel_for(
    int n, int grain, void (*fn)(int start, int end, void* ctx), void* ctx);

template <typename Fn>
inline void kiri_parallel_for(int n, int grain, Fn&& fn) {
    if (n <= 0) return;
    auto thunk = [](int s, int e, void* p) {
        (*static_cast<std::remove_reference_t<Fn>*>(p))(s, e);
    };
    kiri_cpu_parallel_for(n, grain, thunk, &fn);
}
#else
inline void kiri_cpu_parallel_for(
    int n, int /*grain*/, void (*fn)(int start, int end, void* ctx), void* ctx) {
    if (n > 0) fn(0, n, ctx);
}

template <typename Fn>
inline void kiri_parallel_for(int n, int /*grain*/, Fn&& fn) {
    if (n > 0) fn(0, n);
}
#endif

#endif // defined(__cplusplus) && !defined(__CUDACC__)
