/*
 * kiri_runtime.h — Stable C11/C++20 ABI for kiri-runtime (v1).
 *
 * Provides:
 *   1. Fused quantized linear and transform kernels (E8 lattice, W4, W8, FWHT, LRQ).
 *   2. Static-arena graph execution session with zero-copy mmap safetensors loading
 *      and zero heap allocations during inference.
 *
 * Compatible with C11, C++20, Rust FFI, Python ctypes, Swift, and Zig.
 */

#ifndef KIRI_RUNTIME_H
#define KIRI_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #if defined(KIRI_RUNTIME_BUILD_SHARED)
    #define KIRI_RT_API __declspec(dllexport)
  #elif defined(KIRI_RUNTIME_USE_SHARED)
    #define KIRI_RT_API __declspec(dllimport)
  #else
    #define KIRI_RT_API
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define KIRI_RT_API __attribute__((visibility("default")))
#else
  #define KIRI_RT_API
#endif

#define KIRI_RUNTIME_ABI_VERSION 1
#define KIRI_MAX_RANK 8

/* Scalar data types matching kiri_common.hpp */
typedef enum KiriDType {
    KIRI_DTYPE_F32  = 0,
    KIRI_DTYPE_F16  = 1,
    KIRI_DTYPE_BF16 = 2,
    KIRI_DTYPE_I8   = 3,
    KIRI_DTYPE_U8   = 4,
    KIRI_DTYPE_I32  = 5,
    KIRI_DTYPE_I64  = 6
} KiriDType;

/* Status codes */
typedef enum KiriStatus {
    KIRI_OK               = 0,
    KIRI_ERR_INVALID_ARG  = -1,
    KIRI_ERR_UNSUPPORTED  = -2,
    KIRI_ERR_IO           = -3,
    KIRI_ERR_PARSE        = -4,
    KIRI_ERR_SHAPE        = -5,
    KIRI_ERR_OOM          = -6,
    KIRI_ERR_NOT_FOUND    = -7,
    KIRI_ERR_INTERNAL     = -8
} KiriStatus;

/* =========================================================================
 * 1. Runtime Initialization & Thread Control
 * ========================================================================= */

KIRI_RT_API int  kiri_runtime_abi_version(void);
/* Active CPU implementation in this library, not all features of the host.
 * KIRI_CPU_RUNTIME_AVX2 denotes a build that selects AVX2 at run time.
 * KIRI_CPU_AVX2_FMA is set only when the AVX2 kernels are active. */
typedef enum KiriCpuFeature {
    KIRI_CPU_CBLAS        = 1 << 0,
    KIRI_CPU_ACCELERATE   = 1 << 1,
    KIRI_CPU_AVX2_FMA     = 1 << 2,
    KIRI_CPU_NEON         = 1 << 3,
    KIRI_CPU_WASM_SIMD128 = 1 << 4,
    KIRI_CPU_RUNTIME_AVX2 = 1 << 5
} KiriCpuFeature;
KIRI_RT_API uint32_t kiri_cpu_features(void);
KIRI_RT_API void kiri_cpu_init(void);
KIRI_RT_API int  kiri_cpu_num_threads(void);
KIRI_RT_API void kiri_cpu_set_num_threads(int n);

/* =========================================================================
 * 2. Direct Fused Kernel C ABI (NEON / AVX2 / WASM-SIMD128 / Scalar)
 * ========================================================================= */

KIRI_RT_API int kiri_cpu_w4_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const uint8_t* qweight_packed,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size, int symmetric
);

KIRI_RT_API int kiri_cpu_w8_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* qweight,
    const void* scales, int s_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size
);

KIRI_RT_API int kiri_cpu_w8_linear_ex(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* qweight,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    const void* bias, int b_dtype,
    void* out,
    int group_size, int symmetric
);

KIRI_RT_API int kiri_cpu_e8_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* bias, int b_dtype,
    void* out,
    int k_level, int group_blocks
);

KIRI_RT_API int kiri_cpu_e8_dequant_rows(
    const uint8_t* codes,
    const void* scales, int s_dtype,
    float* dst_f32,
    int n_start, int chunk_n, int N, int K,
    int k_level, int group_blocks
);

KIRI_RT_API int kiri_cpu_w4_dequant_rows(
    const uint8_t* qweight_packed,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    float* dst_f32,
    int n_start, int chunk_n, int N, int K,
    int group_size, int symmetric
);

KIRI_RT_API int kiri_cpu_w8_dequant_rows(
    const int8_t* qweight,
    const void* scales, int s_dtype,
    const void* zeros, int z_dtype,
    float* dst_f32,
    int n_start, int chunk_n, int N, int K,
    int group_size, int symmetric
);

KIRI_RT_API int kiri_cpu_fwht_block(
    const void* x, const int8_t* signs, void* y,
    int M, int stride_in, int stride_out, int n_head,
    int block_size, int inverse, int x_dtype
);

KIRI_RT_API int kiri_cpu_lrq_u_add(
    int M, int N, int r,
    const void* h, int h_dtype,
    const void* u_q, int u_is_int8,
    const void* u_scales, int us_dtype,
    void* out, int out_dtype,
    int group_size
);

KIRI_RT_API int kiri_cpu_fwht_e8_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* fwht_signs, int fwht_block_size,
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* bias, int b_dtype,
    void* out,
    int k_level, int group_blocks
);

/* =========================================================================
 * 3. KIRI Graph IR Session & Static Arena Executor
 * ========================================================================= */

typedef struct KiriSession KiriSession;

typedef struct KiriArenaStats {
    size_t   arena_bytes;        /* Single static activation arena size (zero malloc during run) */
    size_t   naive_bytes;        /* Sum of all intermediate tensor bytes without reuse */
    size_t   weight_mmap_bytes;  /* Zero-copy safetensors weight blob size */
    uint32_t num_ops;            /* Number of ops in the compiled graph */
    uint32_t num_tensors;        /* Number of activation tensors in the graph */
    uint32_t num_slots;          /* Number of arena memory slots after interval coloring */
    uint64_t run_alloc_count;    /* Last run: native kernel scratch growths, or WASM allocator calls.
                                   Excludes caller, BLAS, and OS allocations. */
} KiriArenaStats;

/**
 * Load a KIRI Graph IR model from disk (`kiri_graph.json` + zero-copy mmap `model.safetensors`).
 * Returns NULL on error (read kiri_session_last_error(NULL) on this thread).
 */
KIRI_RT_API KiriSession* kiri_session_load(
    const char* graph_json_path,
    const char* weights_safetensors_path
);

/**
 * Load a KIRI Graph IR model directly from in-memory buffers (ideal for WASM / embedded / tests).
 * Note: `weights_buf` must remain valid for the lifetime of the session if `copy_weights == 0`.
 * Individual tensors with unaligned storage are copied to satisfy their dtype alignment.
 */
KIRI_RT_API KiriSession* kiri_session_load_memory(
    const uint8_t* graph_json,
    size_t graph_json_len,
    const uint8_t* weights_buf,
    size_t weights_len,
    int copy_weights
);

KIRI_RT_API void kiri_session_free(KiriSession* sess);

KIRI_RT_API int kiri_session_arena_stats(
    const KiriSession* sess,
    KiriArenaStats* out_stats
);

/* Temporary buffers reserved by this session, excluding activations, weights,
 * persistent caches, allocator overhead and memory owned by third parties. */
KIRI_RT_API size_t kiri_session_scratch_bytes(const KiriSession* sess);

KIRI_RT_API int kiri_session_num_inputs(const KiriSession* sess);
KIRI_RT_API int kiri_session_num_outputs(const KiriSession* sess);
/* Maximum number of elements copied when set_input receives a NULL shape.
 * Returns zero if the input does not exist. */
KIRI_RT_API size_t kiri_session_input_numel(const KiriSession* sess, const char* name);
KIRI_RT_API const char* kiri_session_input_name(const KiriSession* sess, int idx);
KIRI_RT_API const char* kiri_session_output_name(const KiriSession* sess, int idx);

/**
 * Copy caller input data into the pre-allocated static arena input slot.
 * `shape` may be NULL to use the static shape recorded in kiri_graph.json.
 * For graphs with symbolic dimensions (`sym_shape`), `shape` binds runtime
 * dimensions (every dim must be <= the static max shape).
 */
KIRI_RT_API int kiri_session_set_input_f32(
    KiriSession* sess,
    const char* name,
    const float* data,
    const int64_t* shape,
    int ndim
);

KIRI_RT_API int kiri_session_set_input_f16(
    KiriSession* sess,
    const char* name,
    const uint16_t* data,
    const int64_t* shape,
    int ndim
);

KIRI_RT_API int kiri_session_set_input_i8(
    KiriSession* sess, const char* name, const int8_t* data,
    const int64_t* shape, int ndim
);

KIRI_RT_API int kiri_session_set_input_u8(
    KiriSession* sess, const char* name, const uint8_t* data,
    const int64_t* shape, int ndim
);

KIRI_RT_API int kiri_session_set_input_bf16(
    KiriSession* sess, const char* name, const uint16_t* data,
    const int64_t* shape, int ndim
);

KIRI_RT_API int kiri_session_set_input_i32(
    KiriSession* sess, const char* name, const int32_t* data,
    const int64_t* shape, int ndim
);

KIRI_RT_API int kiri_session_set_input_i64(
    KiriSession* sess,
    const char* name,
    const int64_t* data,
    const int64_t* shape,
    int ndim
);

/**
 * Execute the full graph inside the preallocated activation arena. Inputs
 * persist across runs. If execution fails after writing a stateful cache,
 * call kiri_session_reset_state() before retrying.
 */
KIRI_RT_API int kiri_session_run(KiriSession* sess);

/**
 * Reset all persistent stateful cache positions (KV-cache / streaming conv cache / LICM)
 * to 0 without reallocating memory or clearing the full cache buffers.
 */
KIRI_RT_API int kiri_session_reset_state(KiriSession* sess);

/**
 * Copy a successful result into caller-owned memory. Pass NULL for dst to
 * query the current shape (out_shape needs KIRI_MAX_RANK slots) without
 * linearizing a KV cache. A non-NULL dst must not overlap session storage.
 * An undersized dst is rejected without writing any tensor data.
 */
KIRI_RT_API int kiri_session_copy_output(
    const KiriSession* sess, const char* name, KiriDType dtype,
    void* dst, size_t dst_bytes, int64_t* out_shape, int* out_ndim
);

/**
 * Obtain a zero-copy read-only pointer into the static arena output slot.
 * Outputs are available after a successful run, until the next successful
 * input setter, run, reset or free. A KV output is linearized on first read.
 */
KIRI_RT_API int kiri_session_get_output_f32(
    const KiriSession* sess,
    const char* name,
    const float** out_ptr,
    int64_t* out_shape,
    int* out_ndim
);

KIRI_RT_API int kiri_session_get_output_f16(
    const KiriSession* sess,
    const char* name,
    const uint16_t** out_ptr,
    int64_t* out_shape,
    int* out_ndim
);

KIRI_RT_API int kiri_session_get_output_i64(
    const KiriSession* sess,
    const char* name,
    const int64_t** out_ptr,
    int64_t* out_shape,
    int* out_ndim
);

KIRI_RT_API int kiri_session_get_output_bf16(
    const KiriSession* sess, const char* name,
    const uint16_t** out_ptr, int64_t* out_shape, int* out_ndim
);

KIRI_RT_API int kiri_session_get_output_i32(
    const KiriSession* sess, const char* name,
    const int32_t** out_ptr, int64_t* out_shape, int* out_ndim
);

KIRI_RT_API int kiri_session_get_output_i8(
    const KiriSession* sess, const char* name,
    const int8_t** out_ptr, int64_t* out_shape, int* out_ndim
);

KIRI_RT_API int kiri_session_get_output_u8(
    const KiriSession* sess, const char* name,
    const uint8_t** out_ptr, int64_t* out_shape, int* out_ndim
);

KIRI_RT_API const char* kiri_session_last_error(const KiriSession* sess);

/* =========================================================================
 * 4. Runtime v2 Extensions: Unified Backend HAL, Options, Fusion & Generate
 * ========================================================================= */

typedef enum KiriBackendKind {
    KIRI_BACKEND_AUTO   = 0,
    KIRI_BACKEND_CPU    = 1,
    KIRI_BACKEND_CUDA   = 2,
    KIRI_BACKEND_METAL  = 3,
    KIRI_BACKEND_WEBGPU = 4
} KiriBackendKind;

typedef struct KiriSessionOptions {
    uint32_t        struct_size;
    KiriBackendKind backend;
    int32_t         device_id;
    int32_t         num_threads;          /* 0 = auto */
    int32_t         enable_fusion;        /* 1 = enable load-time graph fusion */
    int32_t         enable_repack;        /* 1 = enable backend weight repacking */
    int32_t         enable_graph_capture; /* 1 = CUDA Graph / single Metal cmdbuf */
    int32_t         kv_cache_dtype;       /* -1 = preserve graph dtype */
    int32_t         enable_l2_pin;        /* 1 = hint L2 residency on GPU */
} KiriSessionOptions;

typedef struct KiriFusionStats {
    uint32_t ops_before;
    uint32_t ops_after;
    uint32_t zero_copy_reshapes;
    uint32_t fused_residual_rms;
    uint32_t fused_swiglu;
    uint32_t fused_horiz_linears;
    size_t   repacked_bytes;
} KiriFusionStats;

KIRI_RT_API void kiri_session_options_default(KiriSessionOptions* opts);
/* Bitmask indexed by (1u << KiriBackendKind). */
KIRI_RT_API uint32_t kiri_available_backends(void);
KIRI_RT_API KiriBackendKind kiri_session_backend(const KiriSession* sess);

KIRI_RT_API KiriSession* kiri_session_load_ex(
    const char* graph_json_path,
    const char* weights_safetensors_path,
    const KiriSessionOptions* opts
);

KIRI_RT_API KiriSession* kiri_session_load_memory_ex(
    const uint8_t* graph_json,
    size_t graph_json_len,
    const uint8_t* weights_buf,
    size_t weights_len,
    int copy_weights,
    const KiriSessionOptions* opts
);

KIRI_RT_API int kiri_session_fusion_stats(
    const KiriSession* sess,
    KiriFusionStats* out_stats
);

/* Host-zero-copy greedy autoregressive loop using the precompiled session. */
KIRI_RT_API int kiri_session_generate_greedy(
    KiriSession* sess,
    const char* token_input,
    const char* pos_input,
    const char* logits_output,
    const int64_t* prompt_ids,
    int prompt_len,
    const int64_t* stop_ids,
    int num_stop_ids,
    int max_new_tokens,
    int64_t* out_tokens,
    int* out_num_tokens
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KIRI_RUNTIME_H */
