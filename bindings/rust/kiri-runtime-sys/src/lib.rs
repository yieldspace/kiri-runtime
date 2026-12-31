//! Raw C11/C++20 FFI declarations matching `include/kiri_runtime.h` (ABI v1).

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void};

pub const KIRI_RUNTIME_ABI_VERSION: c_int = 1;
pub const KIRI_MAX_RANK: usize = 8;

pub const KIRI_CPU_CBLAS: u32 = 1 << 0;
pub const KIRI_CPU_ACCELERATE: u32 = 1 << 1;
pub const KIRI_CPU_AVX2_FMA: u32 = 1 << 2;
pub const KIRI_CPU_NEON: u32 = 1 << 3;
pub const KIRI_CPU_WASM_SIMD128: u32 = 1 << 4;
pub const KIRI_CPU_RUNTIME_AVX2: u32 = 1 << 5;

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

/// Opaque Graph IR execution session (`struct KiriSession`).
#[repr(C)]
pub struct KiriSession {
    _private: [u8; 0],
}

/// Static arena statistics (`struct KiriArenaStats`).
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct KiriArenaStats {
    pub arena_bytes: usize,
    pub naive_bytes: usize,
    pub weight_mmap_bytes: usize,
    pub num_ops: u32,
    pub num_tensors: u32,
    pub num_slots: u32,
    pub run_alloc_count: u64,
}

extern "C" {
    // =========================================================================
    // 1. Runtime Initialization & Thread Control
    // =========================================================================

    pub fn kiri_runtime_abi_version() -> c_int;
    pub fn kiri_cpu_features() -> u32;
    pub fn kiri_cpu_init();
    pub fn kiri_cpu_num_threads() -> c_int;
    pub fn kiri_cpu_set_num_threads(n: c_int);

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
        bias: *const c_void,
        b_dtype: c_int,
        out: *mut c_void,
        group_size: c_int,
    ) -> c_int;

    pub fn kiri_cpu_w8_linear_ex(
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

    // =========================================================================
    // 3. KIRI Graph IR Session & Static Arena Executor
    // =========================================================================

    pub fn kiri_session_load(
        graph_json_path: *const c_char,
        weights_safetensors_path: *const c_char,
    ) -> *mut KiriSession;

    pub fn kiri_session_load_memory(
        graph_json: *const u8,
        graph_json_len: usize,
        weights_buf: *const u8,
        weights_len: usize,
        copy_weights: c_int,
    ) -> *mut KiriSession;

    pub fn kiri_session_free(sess: *mut KiriSession);

    pub fn kiri_session_arena_stats(
        sess: *const KiriSession,
        out_stats: *mut KiriArenaStats,
    ) -> c_int;

    pub fn kiri_session_scratch_bytes(sess: *const KiriSession) -> usize;
    pub fn kiri_session_num_inputs(sess: *const KiriSession) -> c_int;
    pub fn kiri_session_num_outputs(sess: *const KiriSession) -> c_int;
    pub fn kiri_session_input_numel(sess: *const KiriSession, name: *const c_char) -> usize;
    pub fn kiri_session_input_name(sess: *const KiriSession, idx: c_int) -> *const c_char;
    pub fn kiri_session_output_name(sess: *const KiriSession, idx: c_int) -> *const c_char;

    pub fn kiri_session_set_input_f32(
        sess: *mut KiriSession,
        name: *const c_char,
        data: *const f32,
        shape: *const i64,
        ndim: c_int,
    ) -> c_int;

    pub fn kiri_session_set_input_f16(
        sess: *mut KiriSession,
        name: *const c_char,
        data: *const u16,
        shape: *const i64,
        ndim: c_int,
    ) -> c_int;

    pub fn kiri_session_set_input_bf16(
        sess: *mut KiriSession,
        name: *const c_char,
        data: *const u16,
        shape: *const i64,
        ndim: c_int,
    ) -> c_int;

    pub fn kiri_session_set_input_i8(
        sess: *mut KiriSession,
        name: *const c_char,
        data: *const i8,
        shape: *const i64,
        ndim: c_int,
    ) -> c_int;

    pub fn kiri_session_set_input_u8(
        sess: *mut KiriSession,
        name: *const c_char,
        data: *const u8,
        shape: *const i64,
        ndim: c_int,
    ) -> c_int;

    pub fn kiri_session_set_input_i32(
        sess: *mut KiriSession,
        name: *const c_char,
        data: *const i32,
        shape: *const i64,
        ndim: c_int,
    ) -> c_int;

    pub fn kiri_session_set_input_i64(
        sess: *mut KiriSession,
        name: *const c_char,
        data: *const i64,
        shape: *const i64,
        ndim: c_int,
    ) -> c_int;

    pub fn kiri_session_run(sess: *mut KiriSession) -> c_int;

    pub fn kiri_session_reset_state(sess: *mut KiriSession) -> c_int;

    pub fn kiri_session_copy_output(
        sess: *const KiriSession,
        name: *const c_char,
        dtype: KiriDType,
        dst: *mut c_void,
        dst_bytes: usize,
        out_shape: *mut i64,
        out_ndim: *mut c_int,
    ) -> c_int;

    pub fn kiri_session_get_output_f32(
        sess: *const KiriSession,
        name: *const c_char,
        out_ptr: *mut *const f32,
        out_shape: *mut i64,
        out_ndim: *mut c_int,
    ) -> c_int;

    pub fn kiri_session_get_output_f16(
        sess: *const KiriSession,
        name: *const c_char,
        out_ptr: *mut *const u16,
        out_shape: *mut i64,
        out_ndim: *mut c_int,
    ) -> c_int;

    pub fn kiri_session_get_output_bf16(
        sess: *const KiriSession,
        name: *const c_char,
        out_ptr: *mut *const u16,
        out_shape: *mut i64,
        out_ndim: *mut c_int,
    ) -> c_int;

    pub fn kiri_session_get_output_i8(
        sess: *const KiriSession,
        name: *const c_char,
        out_ptr: *mut *const i8,
        out_shape: *mut i64,
        out_ndim: *mut c_int,
    ) -> c_int;

    pub fn kiri_session_get_output_u8(
        sess: *const KiriSession,
        name: *const c_char,
        out_ptr: *mut *const u8,
        out_shape: *mut i64,
        out_ndim: *mut c_int,
    ) -> c_int;

    pub fn kiri_session_get_output_i32(
        sess: *const KiriSession,
        name: *const c_char,
        out_ptr: *mut *const i32,
        out_shape: *mut i64,
        out_ndim: *mut c_int,
    ) -> c_int;

    pub fn kiri_session_get_output_i64(
        sess: *const KiriSession,
        name: *const c_char,
        out_ptr: *mut *const i64,
        out_shape: *mut i64,
        out_ndim: *mut c_int,
    ) -> c_int;

    pub fn kiri_session_last_error(sess: *const KiriSession) -> *const c_char;
}
