//! Raw C11/C++20 FFI declarations matching `include/kiri_runtime.h` (ABI v2).

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void};

pub const KIRI_RUNTIME_ABI_VERSION: c_int = 2;
pub const KIRI_MAX_RANK: usize = 8;

pub const KIRI_CPU_CBLAS: u32 = 1 << 0;
pub const KIRI_CPU_ACCELERATE: u32 = 1 << 1;
pub const KIRI_CPU_AVX2_FMA: u32 = 1 << 2;
pub const KIRI_CPU_NEON: u32 = 1 << 3;
pub const KIRI_CPU_WASM_SIMD128: u32 = 1 << 4;
pub const KIRI_CPU_RUNTIME_AVX2: u32 = 1 << 5;
pub const KIRI_CPU_ARM_SME: u32 = 1 << 6;
pub const KIRI_CPU_ARM_DOTPROD: u32 = 1 << 7;

// Options for KiriSessionOptions::kv_cache_dtype, never tensor dtypes.
pub const KIRI_KV_CACHE_I4: i32 = 7;
pub const KIRI_KV_CACHE_PAGED: i32 = 8;

/// Scalar data types matching `enum KiriDType` in `kiri_runtime.h`.
#[repr(i32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum KiriDType {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I8 = 3,
    U8 = 4,
    I32 = 5,
    I64 = 6,
}

/// Sentinel dtype for omitted optional tensors (bias / zeros).
pub const KIRI_DTYPE_NONE: c_int = -1;

/// Status codes matching `enum KiriStatus` in `kiri_runtime.h`.
#[repr(i32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum KiriStatus {
    Ok = 0,
    ErrInvalidArg = -1,
    ErrUnsupported = -2,
    ErrIo = -3,
    ErrParse = -4,
    ErrShape = -5,
    ErrOom = -6,
    ErrNotFound = -7,
    ErrInternal = -8,
}

/// Compute backend kinds matching `enum KiriBackendKind` in `kiri_runtime.h`.
#[repr(i32)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum KiriBackendKind {
    Auto = 0,
    Cpu = 1,
    Cuda = 2,
    Metal = 3,
    WebGpu = 4,
}

/// Opaque Graph IR execution session (`struct KiriSession`).
#[repr(C)]
pub struct KiriSession {
    _private: [u8; 0],
}

/// Session options matching `struct KiriSessionOptions`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct KiriSessionOptions {
    pub struct_size: u32,
    pub backend: KiriBackendKind,
    pub device_id: i32,
    pub num_threads: i32,
    pub enable_fusion: i32,
    pub enable_repack: i32,
    pub enable_graph_capture: i32,
    pub kv_cache_dtype: i32,
    pub enable_l2_pin: i32,
}

impl Default for KiriSessionOptions {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            backend: KiriBackendKind::Auto,
            device_id: 0,
            num_threads: 0,
            enable_fusion: 1,
            enable_repack: 1,
            enable_graph_capture: 1,
            kv_cache_dtype: -1,
            enable_l2_pin: 1,
        }
    }
}

/// Tensor metadata matching `struct KiriTensorInfo`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct KiriTensorInfo {
    pub name: *const c_char,
    pub dtype: KiriDType,
    pub ndim: i32,
    pub max_shape: [i64; KIRI_MAX_RANK],
}

impl Default for KiriTensorInfo {
    fn default() -> Self {
        Self {
            name: std::ptr::null(),
            dtype: KiriDType::F32,
            ndim: 0,
            max_shape: [0; KIRI_MAX_RANK],
        }
    }
}

/// KV storage across all slots, including row scales and final-page padding.
#[repr(C)]
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub struct KiriKvCacheStats {
    pub capacity_bytes: u64,
    pub live_bytes: u64,
    pub table_bytes: u64,
    pub page_tokens: u32,
    pub capacity_pages: u32,
    pub live_pages: u32,
    pub kv_cache_dtype: i32,
    pub position: i64,
}

/// Unified session statistics matching `struct KiriSessionStats`.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct KiriSessionStats {
    pub struct_size: u32,
    pub backend: KiriBackendKind,
    pub arena_bytes: usize,
    pub naive_bytes: usize,
    pub weight_mmap_bytes: usize,
    pub scratch_bytes: usize,
    pub repacked_bytes: usize,
    pub num_tensors: u32,
    pub num_slots: u32,
    pub ops_before: u32,
    pub ops_after: u32,
    pub zero_copy_reshapes: u32,
    pub fused_residual_rms: u32,
    pub fused_swiglu: u32,
    pub fused_horiz_linears: u32,
    pub gpu_ops_dispatched: u32,
    pub cpu_fallback_ops: u32,
    pub run_alloc_count: u64,
}

impl Default for KiriSessionStats {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            backend: KiriBackendKind::Cpu,
            arena_bytes: 0,
            naive_bytes: 0,
            weight_mmap_bytes: 0,
            scratch_bytes: 0,
            repacked_bytes: 0,
            num_tensors: 0,
            num_slots: 0,
            ops_before: 0,
            ops_after: 0,
            zero_copy_reshapes: 0,
            fused_residual_rms: 0,
            fused_swiglu: 0,
            fused_horiz_linears: 0,
            gpu_ops_dispatched: 0,
            cpu_fallback_ops: 0,
            run_alloc_count: 0,
        }
    }
}

/// On-device generation config matching `struct KiriGenerateConfig`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct KiriGenerateConfig {
    pub struct_size: u32,
    pub token_input: *const c_char,
    pub pos_input: *const c_char,
    pub logits_output: *const c_char,
    pub stop_ids: *const i64,
    pub num_stop_ids: i32,
    pub max_new_tokens: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
}

impl Default for KiriGenerateConfig {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            token_input: std::ptr::null(),
            pos_input: std::ptr::null(),
            logits_output: std::ptr::null(),
            stop_ids: std::ptr::null(),
            num_stop_ids: 0,
            max_new_tokens: 64,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
        }
    }
}

extern "C" {
    // =========================================================================
    // 1. Runtime Initialization, Hardware Discovery & Thread Control
    // =========================================================================

    pub fn kiri_runtime_abi_version() -> c_int;
    pub fn kiri_cpu_features() -> u32;
    pub fn kiri_cpu_init();
    pub fn kiri_cpu_num_threads() -> c_int;
    pub fn kiri_cpu_set_num_threads(n: c_int);
    pub fn kiri_available_backends() -> u32;
    pub fn kiri_backend_device_name(kind: KiriBackendKind) -> *const c_char;

    // =========================================================================
    // 2. Direct Fused Kernel C ABI (NEON / AVX2 / WASM-SIMD128 / Scalar)
    // =========================================================================

    pub fn kiri_cpu_w4_linear(
        M: c_int,
        N: c_int,
        K: c_int,
        x: *const c_void,
        x_dtype: c_int,
        qweight_packed: *const u8,
        scales: *const c_void,
        s_dtype: c_int,
        zeros: *const c_void,
        z_dtype: c_int,
        bias: *const c_void,
        b_dtype: c_int,
        out: *mut c_void,
        group_size: c_int,
        symmetric: c_int,
    ) -> c_int;

    pub fn kiri_cpu_w8_linear(
        M: c_int,
        N: c_int,
        K: c_int,
        x: *const c_void,
        x_dtype: c_int,
        qweight: *const i8,
        scales: *const c_void,
        s_dtype: c_int,
        zeros: *const c_void,
        z_dtype: c_int,
        bias: *const c_void,
        b_dtype: c_int,
        out: *mut c_void,
        group_size: c_int,
        symmetric: c_int,
    ) -> c_int;

    pub fn kiri_cpu_e8_linear(
        M: c_int,
        N: c_int,
        K: c_int,
        x: *const c_void,
        x_dtype: c_int,
        codes: *const u8,
        scales: *const c_void,
        s_dtype: c_int,
        bias: *const c_void,
        b_dtype: c_int,
        out: *mut c_void,
        k_level: c_int,
        group_blocks: c_int,
    ) -> c_int;

    pub fn kiri_cpu_e8_dequant_rows(
        codes: *const u8,
        scales: *const c_void,
        s_dtype: c_int,
        dst_f32: *mut f32,
        n_start: c_int,
        chunk_n: c_int,
        N: c_int,
        K: c_int,
        k_level: c_int,
        group_blocks: c_int,
    ) -> c_int;

    pub fn kiri_cpu_w4_dequant_rows(
        qweight_packed: *const u8,
        scales: *const c_void,
        s_dtype: c_int,
        zeros: *const c_void,
        z_dtype: c_int,
        dst_f32: *mut f32,
        n_start: c_int,
        chunk_n: c_int,
        N: c_int,
        K: c_int,
        group_size: c_int,
        symmetric: c_int,
    ) -> c_int;

    pub fn kiri_cpu_w8_dequant_rows(
        qweight: *const i8,
        scales: *const c_void,
        s_dtype: c_int,
        zeros: *const c_void,
        z_dtype: c_int,
        dst_f32: *mut f32,
        n_start: c_int,
        chunk_n: c_int,
        N: c_int,
        K: c_int,
        group_size: c_int,
        symmetric: c_int,
    ) -> c_int;

    pub fn kiri_cpu_fwht_block(
        x: *const c_void,
        signs: *const i8,
        y: *mut c_void,
        M: c_int,
        stride_in: c_int,
        stride_out: c_int,
        n_head: c_int,
        block_size: c_int,
        inverse: c_int,
        x_dtype: c_int,
    ) -> c_int;

    pub fn kiri_cpu_lrq_u_add(
        M: c_int,
        N: c_int,
        r: c_int,
        h: *const c_void,
        h_dtype: c_int,
        u_q: *const c_void,
        u_is_int8: c_int,
        u_scales: *const c_void,
        us_dtype: c_int,
        out: *mut c_void,
        out_dtype: c_int,
        group_size: c_int,
    ) -> c_int;

    pub fn kiri_cpu_fwht_e8_linear(
        M: c_int,
        N: c_int,
        K: c_int,
        x: *const c_void,
        x_dtype: c_int,
        fwht_signs: *const i8,
        fwht_block_size: c_int,
        codes: *const u8,
        scales: *const c_void,
        s_dtype: c_int,
        bias: *const c_void,
        b_dtype: c_int,
        out: *mut c_void,
        k_level: c_int,
        group_blocks: c_int,
    ) -> c_int;

    pub fn kiri_cpu_trellis_dequant_rows(
        codes: *const u8,
        scales: *const c_void,
        s_dtype: c_int,
        scale_row: *const c_void,
        sr_dtype: c_int,
        dst_f32: *mut f32,
        n_start: c_int,
        chunk_n: c_int,
        N: c_int,
        K: c_int,
        L: c_int,
        k_bits: c_int,
        tile_n: c_int,
        group_size: c_int,
        codebook_mode: c_int,
        seed: u32,
    ) -> c_int;

    pub fn kiri_cpu_trellis_linear(
        M: c_int,
        N: c_int,
        K: c_int,
        x: *const c_void,
        x_dtype: c_int,
        codes: *const u8,
        scales: *const c_void,
        s_dtype: c_int,
        scale_row: *const c_void,
        sr_dtype: c_int,
        bias: *const c_void,
        b_dtype: c_int,
        out: *mut c_void,
        L: c_int,
        k_bits: c_int,
        tile_n: c_int,
        group_size: c_int,
        codebook_mode: c_int,
        seed: u32,
    ) -> c_int;

    pub fn kiri_cpu_fwht_trellis_linear(
        M: c_int,
        N: c_int,
        K: c_int,
        x: *const c_void,
        x_dtype: c_int,
        fwht_signs: *const i8,
        fwht_block_size: c_int,
        codes: *const u8,
        scales: *const c_void,
        s_dtype: c_int,
        scale_row: *const c_void,
        sr_dtype: c_int,
        bias: *const c_void,
        b_dtype: c_int,
        out: *mut c_void,
        L: c_int,
        k_bits: c_int,
        tile_n: c_int,
        group_size: c_int,
        codebook_mode: c_int,
        seed: u32,
    ) -> c_int;

    // =========================================================================
    // 3. KIRI Graph IR v2 Session, Introspection, Dtype-Agnostic I/O & Generate
    // =========================================================================

    pub fn kiri_session_options_default(opts: *mut KiriSessionOptions);
    pub fn kiri_generate_config_default(cfg: *mut KiriGenerateConfig);

    pub fn kiri_session_load(
        graph_json_path: *const c_char,
        weights_safetensors_path: *const c_char,
        opts: *const KiriSessionOptions,
    ) -> *mut KiriSession;

    pub fn kiri_session_load_memory(
        graph_json: *const u8,
        graph_json_len: usize,
        weights_buf: *const u8,
        weights_len: usize,
        copy_weights: c_int,
        opts: *const KiriSessionOptions,
    ) -> *mut KiriSession;

    pub fn kiri_session_free(sess: *mut KiriSession);
    pub fn kiri_session_backend(sess: *const KiriSession) -> KiriBackendKind;
    pub fn kiri_session_stats(sess: *const KiriSession, out_stats: *mut KiriSessionStats) -> c_int;
    pub fn kiri_session_kv_cache_stats(
        sess: *const KiriSession,
        out_stats: *mut KiriKvCacheStats,
    ) -> c_int;

    pub fn kiri_session_num_inputs(sess: *const KiriSession) -> c_int;
    pub fn kiri_session_num_outputs(sess: *const KiriSession) -> c_int;
    pub fn kiri_session_input_info(
        sess: *const KiriSession,
        idx: c_int,
        out_info: *mut KiriTensorInfo,
    ) -> c_int;
    pub fn kiri_session_output_info(
        sess: *const KiriSession,
        idx: c_int,
        out_info: *mut KiriTensorInfo,
    ) -> c_int;

    pub fn kiri_session_set_input(
        sess: *mut KiriSession,
        name: *const c_char,
        data: *const c_void,
        dtype: KiriDType,
        shape: *const i64,
        ndim: c_int,
    ) -> c_int;

    pub fn kiri_session_get_output(
        sess: *const KiriSession,
        name: *const c_char,
        dtype: KiriDType,
        out_ptr: *mut *const c_void,
        out_shape: *mut i64,
        out_ndim: *mut c_int,
    ) -> c_int;

    pub fn kiri_session_copy_output(
        sess: *const KiriSession,
        name: *const c_char,
        dtype: KiriDType,
        dst: *mut c_void,
        dst_bytes: usize,
        out_shape: *mut i64,
        out_ndim: *mut c_int,
    ) -> c_int;

    pub fn kiri_session_run(sess: *mut KiriSession) -> c_int;
    pub fn kiri_session_reset_state(sess: *mut KiriSession) -> c_int;

    pub fn kiri_session_generate(
        sess: *mut KiriSession,
        prompt_ids: *const i64,
        prompt_len: c_int,
        cfg: *const KiriGenerateConfig,
        out_tokens: *mut i64,
        out_num_tokens: *mut c_int,
    ) -> c_int;

    pub fn kiri_session_last_error(sess: *const KiriSession) -> *const c_char;
}
