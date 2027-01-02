/*
 * kiri_runtime.h — Clean C11/C++20 ABI for kiri-runtime (v2).
 *
 * Provides:
 *   1. Runtime, CPU feature detection, and unified backend HAL (`auto`/`cpu`/`cuda`/`metal`/`webgpu`).
 *   2. Direct fused quantized linear & transform kernels (E8 lattice, W4, W8, FWHT, LRQ).
 *   3. Unified static-arena graph session with load-time SSA fusion, zero-copy mmap weights,
 *      dtype-agnostic tensor I/O, unified introspection/stats, and on-device greedy/sampled generate.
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

#define KIRI_RUNTIME_ABI_VERSION 2
#define KIRI_MAX_RANK 8

/* Scalar data types matching kiri_common.hpp */
typedef enum KiriDType {
    KIRI_DTYPE_F32  = 0,
    KIRI_DTYPE_F16  = 1,
    KIRI_DTYPE_BF16 = 2,
    KIRI_DTYPE_I8   = 3,
    KIRI_DTYPE_U8   = 4,
    KIRI_DTYPE_I32  = 5,
    KIRI_DTYPE_I64  = 6,
    KIRI_DTYPE_U16  = 9  /* 7 & 8 reserved for KIRI_KV_CACHE_I4 / KIRI_KV_CACHE_PAGED */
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

/* Compute backend kinds */
typedef enum KiriBackendKind {
    KIRI_BACKEND_AUTO   = 0,
    KIRI_BACKEND_CPU    = 1,
    KIRI_BACKEND_CUDA   = 2,
    KIRI_BACKEND_METAL  = 3,
    KIRI_BACKEND_WEBGPU = 4
} KiriBackendKind;

/* Active CPU implementation bitmask */
typedef enum KiriCpuFeature {
    KIRI_CPU_CBLAS        = 1 << 0,
    KIRI_CPU_ACCELERATE   = 1 << 1,
    KIRI_CPU_AVX2_FMA     = 1 << 2,
    KIRI_CPU_NEON         = 1 << 3,
    KIRI_CPU_WASM_SIMD128 = 1 << 4,
    KIRI_CPU_RUNTIME_AVX2 = 1 << 5,
    KIRI_CPU_ARM_SME      = 1 << 6,
    KIRI_CPU_ARM_DOTPROD  = 1 << 7
} KiriCpuFeature;

/* =========================================================================
 * 1. Runtime Initialization, Hardware Discovery & Thread Control
 * ========================================================================= */

KIRI_RT_API int         kiri_runtime_abi_version(void);
KIRI_RT_API uint32_t    kiri_cpu_features(void);
KIRI_RT_API void        kiri_cpu_init(void);
KIRI_RT_API int         kiri_cpu_num_threads(void);
KIRI_RT_API void        kiri_cpu_set_num_threads(int n);

/* Bitmask indexed by (1u << KiriBackendKind). */
KIRI_RT_API uint32_t    kiri_available_backends(void);
KIRI_RT_API const char* kiri_backend_device_name(KiriBackendKind kind);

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

KIRI_RT_API int kiri_cpu_trellis_dequant_rows(
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* scale_row, int sr_dtype,
    float* dst_f32,
    int n_start, int chunk_n, int N, int K,
    int L, int k_bits, int tile_n, int group_size,
    int codebook_mode, uint32_t seed
);

KIRI_RT_API int kiri_cpu_trellis_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* scale_row, int sr_dtype,
    const void* bias, int b_dtype,
    void* out,
    int L, int k_bits, int tile_n, int group_size,
    int codebook_mode, uint32_t seed
);

KIRI_RT_API int kiri_cpu_fwht_trellis_linear(
    int M, int N, int K,
    const void* x, int x_dtype,
    const int8_t* fwht_signs, int fwht_block_size,
    const uint8_t* codes,
    const void* scales, int s_dtype,
    const void* scale_row, int sr_dtype,
    const void* bias, int b_dtype,
    void* out,
    int L, int k_bits, int tile_n, int group_size,
    int codebook_mode, uint32_t seed
);

/* =========================================================================
 * 3. KIRI Graph IR v2 Session, Introspection, Dtype-Agnostic I/O & Generate
 * ========================================================================= */

typedef struct KiriSession KiriSession;

/* KV storage modes, not tensor dtypes. KIRI_DTYPE_I8, KIRI_KV_CACHE_I4 and
 * KIRI_KV_CACHE_PAGED use demand-allocated pages on CPU/WASM. The last
 * preserves the graph's K/V element type. */
#define KIRI_KV_CACHE_I4 7
#define KIRI_KV_CACHE_PAGED 8

typedef struct KiriSessionOptions {
    uint32_t        struct_size;
    KiriBackendKind backend;
    int32_t         device_id;
    int32_t         num_threads;          /* 0 = auto */
    int32_t         enable_fusion;        /* 1 = enable load-time graph fusion */
    int32_t         enable_repack;        /* 1 = enable backend weight repacking */
    int32_t         enable_graph_capture; /* 1 = CUDA Graph / single Metal cmdbuf */
    int32_t         kv_cache_dtype;       /* -1 = default, or a KV storage mode above */
    int32_t         enable_l2_pin;        /* 1 = hint L2 residency on GPU */
} KiriSessionOptions;

typedef struct KiriTensorInfo {
    const char* name;
    KiriDType   dtype;
    int32_t     ndim;
    int64_t     max_shape[KIRI_MAX_RANK];
} KiriTensorInfo;

typedef struct KiriSessionStats {
    uint32_t        struct_size;
    KiriBackendKind backend;
    size_t          arena_bytes;
    size_t          naive_bytes;
    size_t          weight_mmap_bytes;
    size_t          scratch_bytes;
    size_t          repacked_bytes;
    uint32_t        num_tensors;
    uint32_t        num_slots;
    uint32_t        ops_before;
    uint32_t        ops_after;
    uint32_t        zero_copy_reshapes;
    uint32_t        fused_residual_rms;
    uint32_t        fused_swiglu;
    uint32_t        fused_horiz_linears;
    uint32_t        gpu_ops_dispatched;
    uint32_t        cpu_fallback_ops;
    uint64_t        run_alloc_count;
} KiriSessionStats;

/* Aggregate K and V storage. For paged slots, byte counts include scales
 * and the last page's unused rows. Table storage is reported separately.
 * Byte counters can represent a logical capacity larger than SIZE_MAX. */
typedef struct KiriKvCacheStats {
    uint64_t capacity_bytes;
    uint64_t live_bytes;
    uint64_t table_bytes;
    uint32_t page_tokens;
    uint32_t capacity_pages;
    uint32_t live_pages;
    int32_t  kv_cache_dtype;
    int64_t  position; /* Tokens consumed by the first slot, including evicted rows. */
} KiriKvCacheStats;

typedef struct KiriGenerateConfig {
    uint32_t       struct_size;
    const char*    token_input;    /* default: "input_ids" */
    const char*    pos_input;      /* optional: NULL if unused */
    const char*    logits_output;  /* default: "logits" */
    const int64_t* stop_ids;
    int32_t        num_stop_ids;
    int32_t        max_new_tokens;
    float          temperature;    /* 0.0f = greedy argmax */
    float          top_p;          /* 1.0f = disabled */
    int32_t        top_k;          /* 0 = disabled */
    uint64_t       seed;
} KiriGenerateConfig;

KIRI_RT_API void kiri_session_options_default(KiriSessionOptions* opts);
KIRI_RT_API void kiri_generate_config_default(KiriGenerateConfig* cfg);

/* Pass opts == NULL to use default options. */
KIRI_RT_API KiriSession* kiri_session_load(
    const char* graph_json_path,
    const char* weights_safetensors_path,
    const KiriSessionOptions* opts
);

KIRI_RT_API KiriSession* kiri_session_load_memory(
    const uint8_t* graph_json,
    size_t graph_json_len,
    const uint8_t* weights_buf,
    size_t weights_len,
    int copy_weights,
    const KiriSessionOptions* opts
);

KIRI_RT_API void            kiri_session_free(KiriSession* sess);
KIRI_RT_API KiriBackendKind kiri_session_backend(const KiriSession* sess);
KIRI_RT_API int             kiri_session_stats(const KiriSession* sess, KiriSessionStats* out_stats);
KIRI_RT_API int             kiri_session_kv_cache_stats(const KiriSession* sess, KiriKvCacheStats* out_stats);

KIRI_RT_API int kiri_session_num_inputs(const KiriSession* sess);
KIRI_RT_API int kiri_session_num_outputs(const KiriSession* sess);
KIRI_RT_API int kiri_session_input_info(const KiriSession* sess, int idx, KiriTensorInfo* out_info);
KIRI_RT_API int kiri_session_output_info(const KiriSession* sess, int idx, KiriTensorInfo* out_info);

/* Unified dtype-agnostic tensor I/O. */
KIRI_RT_API int kiri_session_set_input(
    KiriSession* sess,
    const char* name,
    const void* data,
    KiriDType dtype,
    const int64_t* shape,
    int ndim
);

KIRI_RT_API int kiri_session_get_output(
    const KiriSession* sess,
    const char* name,
    KiriDType dtype,
    const void** out_ptr,
    int64_t* out_shape,
    int* out_ndim
);

KIRI_RT_API int kiri_session_copy_output(
    const KiriSession* sess,
    const char* name,
    KiriDType dtype,
    void* dst,
    size_t dst_bytes,
    int64_t* out_shape,
    int* out_ndim
);

KIRI_RT_API int kiri_session_run(KiriSession* sess);
KIRI_RT_API int kiri_session_reset_state(KiriSession* sess);
KIRI_RT_API int kiri_session_kv_truncate(KiriSession* sess, int64_t new_len);

typedef struct KiriSpeculativeConfig {
    int32_t max_new_tokens;        /* Max new tokens to generate */
    int32_t draft_tokens;          /* K: speculative lookahead tokens per verify step (default: 4) */
    int32_t ngram_max;             /* Prompt/history N-gram lookup max N (default: 4; 0 = disabled) */
    int32_t reset_state;           /* 1 = reset target & draft sessions before prefill */
    const int64_t* stop_ids;       /* Optional stop token IDs */
    int32_t num_stop_ids;
    const char* token_input;       /* Default: "input_ids" */
    const char* pos_input;         /* Default: "pos_offset" (nullable) */
    const char* logits_output;     /* Default: "logits" */
    const int32_t* shortlist_ids;  /* Optional Shortlist vocab map [shortlist_size] for draft_sess */
    int32_t shortlist_size;        /* 0 => draft outputs full vocab directly */
} KiriSpeculativeConfig;

typedef struct KiriSpeculativeStats {
    int32_t generated_tokens;
    int32_t verify_calls;
    int32_t draft_calls;
    int32_t ngram_hits;
    int32_t total_proposed;
    int32_t total_accepted;
} KiriSpeculativeStats;

KIRI_RT_API void kiri_speculative_config_default(KiriSpeculativeConfig* cfg);

KIRI_RT_API int kiri_session_generate_speculative(
    KiriSession* target_sess,
    KiriSession* draft_sess,
    const int64_t* prompt_ids,
    int prompt_len,
    const KiriSpeculativeConfig* cfg,
    int64_t* out_tokens,
    int* out_num_tokens,
    KiriSpeculativeStats* out_stats
);

KIRI_RT_API int kiri_session_generate(
    KiriSession* sess,
    const int64_t* prompt_ids,
    int prompt_len,
    const KiriGenerateConfig* cfg,
    int64_t* out_tokens,
    int* out_num_tokens
);

KIRI_RT_API const char* kiri_session_last_error(const KiriSession* sess);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* KIRI_RUNTIME_H */
