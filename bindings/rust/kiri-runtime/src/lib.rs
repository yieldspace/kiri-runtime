//! Safe, ergonomic Rust API for KIRI Runtime (`libkiri_runtime`).
//!
//! Provides two layers over the zero-dependency C++20 SIMD core:
//! 1. **Static-Arena Graph IR Session** (`KiriSession`):
//!    - Zero-copy mmap `model.safetensors` loading (`KiriSession::load`) or in-memory (`KiriSession::from_bytes`)
//!    - Static activation arena planning, with demand allocation for optional paged KV
//!    - Borrow-checked zero-copy output slice access (`output_f32`)
//! 2. **Direct Fused Kernel Helpers**:
//!    - `e8_linear_f32`, `fwht_block_f32`, `fwht_e8_linear_f32`, `w4_linear_f32`, `set_num_threads`

use std::ffi::{c_int, c_void, CStr, CString};
use std::fmt;
use std::path::Path;
use std::ptr;
use std::str::FromStr;

pub use kiri_runtime_sys as sys;

/// Compute device / backend selection.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum Device {
    #[default]
    Auto,
    Cpu,
    Cuda,
    Metal,
    WebGpu,
}

impl Device {
    pub fn as_str(self) -> &'static str {
        match self {
            Device::Auto => "auto",
            Device::Cpu => "cpu",
            Device::Cuda => "cuda",
            Device::Metal => "metal",
            Device::WebGpu => "webgpu",
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Device {
    type Err = KiriError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Device::Auto),
            "cpu" => Ok(Device::Cpu),
            "cuda" => Ok(Device::Cuda),
            "metal" => Ok(Device::Metal),
            "webgpu" => Ok(Device::WebGpu),
            other => Err(KiriError::new(
                sys::KiriStatus::ErrInvalidArg as i32,
                format!("unsupported device '{other}' (expected auto|cpu|cuda|metal|webgpu)"),
            )),
        }
    }
}

impl From<sys::KiriBackendKind> for Device {
    fn from(k: sys::KiriBackendKind) -> Self {
        match k {
            sys::KiriBackendKind::Auto => Device::Auto,
            sys::KiriBackendKind::Cpu => Device::Cpu,
            sys::KiriBackendKind::Cuda => Device::Cuda,
            sys::KiriBackendKind::Metal => Device::Metal,
            sys::KiriBackendKind::WebGpu => Device::WebGpu,
        }
    }
}

impl From<Device> for sys::KiriBackendKind {
    fn from(d: Device) -> Self {
        match d {
            Device::Auto => sys::KiriBackendKind::Auto,
            Device::Cpu => sys::KiriBackendKind::Cpu,
            Device::Cuda => sys::KiriBackendKind::Cuda,
            Device::Metal => sys::KiriBackendKind::Metal,
            Device::WebGpu => sys::KiriBackendKind::WebGpu,
        }
    }
}

/// Configuration options for loading a [`KiriSession`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct SessionOptions {
    pub device: Device,
    pub device_id: i32,
    pub num_threads: usize,
    pub enable_fusion: bool,
    pub enable_repack: bool,
    pub enable_graph_capture: bool,
    pub kv_cache_dtype: Option<sys::KiriDType>,
    pub enable_l2_pin: bool,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            device: Device::Auto,
            device_id: 0,
            num_threads: 0,
            enable_fusion: true,
            enable_repack: true,
            enable_graph_capture: true,
            kv_cache_dtype: None,
            enable_l2_pin: true,
        }
    }
}

impl SessionOptions {
    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }
    pub fn device_id(mut self, id: i32) -> Self {
        self.device_id = id;
        self
    }
    pub fn num_threads(mut self, n: usize) -> Self {
        self.num_threads = n;
        self
    }
    pub fn enable_fusion(mut self, v: bool) -> Self {
        self.enable_fusion = v;
        self
    }
    pub fn enable_repack(mut self, v: bool) -> Self {
        self.enable_repack = v;
        self
    }
    pub fn enable_graph_capture(mut self, v: bool) -> Self {
        self.enable_graph_capture = v;
        self
    }
    pub fn enable_l2_pin(mut self, v: bool) -> Self {
        self.enable_l2_pin = v;
        self
    }
    pub fn kv_cache_dtype(mut self, dt: Option<sys::KiriDType>) -> Self {
        self.kv_cache_dtype = dt;
        self
    }

    fn to_raw(self) -> sys::KiriSessionOptions {
        let mut raw = sys::KiriSessionOptions::default();
        unsafe { sys::kiri_session_options_default(&mut raw) };
        raw.backend = self.device.into();
        raw.device_id = self.device_id;
        raw.num_threads = self.num_threads.min(i32::MAX as usize) as c_int;
        raw.enable_fusion = if self.enable_fusion { 1 } else { 0 };
        raw.enable_repack = if self.enable_repack { 1 } else { 0 };
        raw.enable_graph_capture = if self.enable_graph_capture { 1 } else { 0 };
        raw.kv_cache_dtype = match self.kv_cache_dtype {
            Some(dt) => dt as i32,
            None => -1,
        };
        raw.enable_l2_pin = if self.enable_l2_pin { 1 } else { 0 };
        raw
    }
}

/// Graph input/output tensor metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: sys::KiriDType,
    pub max_shape: Vec<i64>,
}

impl TensorInfo {
    pub fn max_numel(&self) -> usize {
        self.max_shape
            .iter()
            .try_fold(1usize, |n, &d| {
                usize::try_from(d).ok().and_then(|u| n.checked_mul(u))
            })
            .unwrap_or(0)
    }
}

/// Unified session runtime and fusion statistics.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct SessionStats {
    pub backend: Device,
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

impl SessionStats {
    pub fn savings_ratio(&self) -> f64 {
        if self.naive_bytes == 0 {
            0.0
        } else {
            1.0 - (self.arena_bytes as f64 / self.naive_bytes as f64)
        }
    }
}

impl From<sys::KiriSessionStats> for SessionStats {
    fn from(s: sys::KiriSessionStats) -> Self {
        Self {
            backend: Device::from(s.backend),
            arena_bytes: s.arena_bytes,
            naive_bytes: s.naive_bytes,
            weight_mmap_bytes: s.weight_mmap_bytes,
            scratch_bytes: s.scratch_bytes,
            repacked_bytes: s.repacked_bytes,
            num_tensors: s.num_tensors,
            num_slots: s.num_slots,
            ops_before: s.ops_before,
            ops_after: s.ops_after,
            zero_copy_reshapes: s.zero_copy_reshapes,
            fused_residual_rms: s.fused_residual_rms,
            fused_swiglu: s.fused_swiglu,
            fused_horiz_linears: s.fused_horiz_linears,
            gpu_ops_dispatched: s.gpu_ops_dispatched,
            cpu_fallback_ops: s.cpu_fallback_ops,
            run_alloc_count: s.run_alloc_count,
        }
    }
}

/// Configuration for [`KiriSession::generate`].
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateConfig {
    pub token_input: String,
    pub pos_input: Option<String>,
    pub logits_output: String,
    pub stop_ids: Vec<i64>,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            token_input: "input_ids".to_string(),
            pos_input: Some("pos_offset".to_string()),
            logits_output: "logits".to_string(),
            stop_ids: Vec::new(),
            max_new_tokens: 64,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
        }
    }
}

impl GenerateConfig {
    pub fn token_input(mut self, s: impl Into<String>) -> Self {
        self.token_input = s.into();
        self
    }
    pub fn pos_input(mut self, s: Option<String>) -> Self {
        self.pos_input = s;
        self
    }
    pub fn logits_output(mut self, s: impl Into<String>) -> Self {
        self.logits_output = s.into();
        self
    }
    pub fn stop_ids(mut self, ids: impl Into<Vec<i64>>) -> Self {
        self.stop_ids = ids.into();
        self
    }
    pub fn max_new_tokens(mut self, n: usize) -> Self {
        self.max_new_tokens = n;
        self
    }
    pub fn temperature(mut self, t: f32) -> Self {
        self.temperature = t;
        self
    }
    pub fn top_p(mut self, p: f32) -> Self {
        self.top_p = p;
        self
    }
    pub fn top_k(mut self, k: usize) -> Self {
        self.top_k = k;
        self
    }
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Error returned by KIRI Runtime operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KiriError {
    pub code: i32,
    pub message: String,
}

impl KiriError {
    fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    fn from_status(code: c_int, context: &str, sess: Option<*const sys::KiriSession>) -> Self {
        let mut msg = match code {
            -1 => "invalid argument",
            -2 => "unsupported operation or dtype",
            -3 => "I/O error",
            -4 => "parse error",
            -5 => "shape mismatch",
            -6 => "out of memory",
            -7 => "tensor not found",
            _ => "runtime error",
        }
        .to_string();

        if let Some(s) = sess {
            // A null session names the most recent load failure on this thread.
            let err_ptr = unsafe { sys::kiri_session_last_error(s) };
            if !err_ptr.is_null() {
                let detail = unsafe { CStr::from_ptr(err_ptr) }.to_string_lossy();
                if !detail.is_empty() {
                    msg = detail.into_owned();
                }
            }
        }

        Self {
            code,
            message: format!("{context}: {msg} (code {code})"),
        }
    }
}

impl fmt::Display for KiriError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for KiriError {}

/// Static activation arena memory statistics.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ArenaStats {
    pub arena_bytes: usize,
    pub naive_bytes: usize,
    pub weight_mmap_bytes: usize,
    pub num_ops: u32,
    pub num_tensors: u32,
    pub num_slots: u32,
    pub run_alloc_count: u64,
}

impl ArenaStats {
    /// Fraction of activation memory saved by static interval reuse (`0.0..1.0`).
    pub fn savings_ratio(&self) -> f64 {
        if self.naive_bytes == 0 {
            0.0
        } else {
            1.0 - (self.arena_bytes as f64 / self.naive_bytes as f64)
        }
    }
}

impl From<sys::KiriSessionStats> for ArenaStats {
    fn from(s: sys::KiriSessionStats) -> Self {
        Self {
            arena_bytes: s.arena_bytes,
            naive_bytes: s.naive_bytes,
            weight_mmap_bytes: s.weight_mmap_bytes,
            num_ops: s.ops_after,
            num_tensors: s.num_tensors,
            num_slots: s.num_slots,
            run_alloc_count: s.run_alloc_count,
        }
    }
}

// =========================================================================
// Runtime Control Helpers
// =========================================================================

/// Return the C ABI version implemented by the linked `libkiri_runtime`.
pub fn abi_version() -> i32 {
    unsafe { sys::kiri_runtime_abi_version() }
}

/// Return the list of backends available on the current host.
pub fn available_backends() -> Vec<Device> {
    let mask = unsafe { sys::kiri_available_backends() };
    let all = [Device::Cpu, Device::Cuda, Device::Metal, Device::WebGpu];
    all.into_iter()
        .filter(|&d| {
            let bit = sys::KiriBackendKind::from(d) as u32;
            (mask & (1u32 << bit)) != 0
        })
        .collect()
}

/// Return the human-readable device name reported for a backend kind.
pub fn backend_device_name(device: Device) -> String {
    let p = unsafe { sys::kiri_backend_device_name(device.into()) };
    if p.is_null() {
        "unknown".to_string()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// Return the active CPU implementation flags (`sys::KIRI_CPU_*`).
pub fn cpu_features() -> u32 {
    unsafe { sys::kiri_cpu_features() }
}

/// Initialize CPU kernel lookup tables (idempotent, automatically called as needed).
pub fn init() {
    unsafe { sys::kiri_cpu_init() }
}

/// Get the active worker thread count for direct CPU kernels.
pub fn num_threads() -> usize {
    unsafe { sys::kiri_cpu_num_threads().max(1) as usize }
}

/// Set the worker thread count for CPU kernels (`>= 1`).
pub fn set_num_threads(n: usize) {
    let clamped = n.clamp(1, i32::MAX as usize) as c_int;
    unsafe { sys::kiri_cpu_set_num_threads(clamped) }
}

// =========================================================================
// Safe Graph IR Session
// =========================================================================

/// Owning handle to a compiled KIRI Graph IR session with static activation arena.
pub struct KiriSession {
    raw: *mut sys::KiriSession,
}

/// Ergonomic alias for [`KiriSession`].
pub type Session = KiriSession;

// KiriSession is exclusively owned; mutating methods require `&mut self`.
unsafe impl Send for KiriSession {}

impl Drop for KiriSession {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { sys::kiri_session_free(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

fn to_cstring(s: &str, label: &str) -> Result<CString, KiriError> {
    CString::new(s).map_err(|_| {
        KiriError::new(
            sys::KiriStatus::ErrInvalidArg as i32,
            format!("{label} contains interior NUL byte"),
        )
    })
}

fn path_to_cstring(p: &Path, label: &str) -> Result<CString, KiriError> {
    let s = p.to_str().ok_or_else(|| {
        KiriError::new(
            sys::KiriStatus::ErrInvalidArg as i32,
            format!("{label} is not valid UTF-8"),
        )
    })?;
    to_cstring(s, label)
}

// Use the same validation on every typed ABI boundary. Half and bfloat16
// values use their native u16 bit patterns, with separate dtype checks in C.
macro_rules! session_io {
    ($ty:ty, $dtype:expr, $set:ident, $get:ident) => {
        /// Copy an input to the arena. Pass `&[]` to use the graph's maximum
        /// shape or an explicit, bounded runtime shape for dynamic dimensions.
        pub fn $set(&mut self, name: &str, slice: &[$ty], shape: &[i64]) -> Result<(), KiriError> {
            let (cname, shape_ptr, ndim) = self.checked_input(name, slice.len(), shape)?;
            let rc = unsafe {
                sys::kiri_session_set_input(
                    self.raw,
                    cname.as_ptr(),
                    slice.as_ptr() as *const c_void,
                    $dtype,
                    shape_ptr,
                    ndim,
                )
            };
            if rc != 0 {
                return Err(KiriError::from_status(
                    rc,
                    &format!("{}('{name}')", stringify!($set)),
                    Some(self.raw),
                ));
            }
            Ok(())
        }

        /// Borrow the last successful run's output and return its active shape.
        pub fn $get(&self, name: &str) -> Result<(&[$ty], Vec<i64>), KiriError> {
            let cname = to_cstring(name, "output name")?;
            let mut data: *const c_void = ptr::null();
            let mut dims = [0i64; sys::KIRI_MAX_RANK];
            let mut rank = 0;
            let rc = unsafe {
                sys::kiri_session_get_output(
                    self.raw,
                    cname.as_ptr(),
                    $dtype,
                    &mut data,
                    dims.as_mut_ptr(),
                    &mut rank,
                )
            };
            if rc != 0 {
                return Err(KiriError::from_status(
                    rc,
                    &format!("{}('{name}')", stringify!($get)),
                    Some(self.raw),
                ));
            }
            let invalid = || {
                KiriError::new(
                    sys::KiriStatus::ErrShape as i32,
                    format!("invalid output for '{name}'"),
                )
            };
            let shape = dims.get(..rank as usize).ok_or_else(invalid)?;
            let count = shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(usize::try_from(d).ok()?))
                .ok_or_else(invalid)?;
            if count == 0 {
                return Ok((&[], shape.to_vec()));
            }
            if data.is_null() || count > isize::MAX as usize / std::mem::size_of::<$ty>() {
                return Err(invalid());
            }
            Ok((
                unsafe { std::slice::from_raw_parts(data as *const $ty, count) },
                shape.to_vec(),
            ))
        }
    };
}

impl KiriSession {
    /// Load a KIRI Graph IR model from disk with default options (`Device::Auto`).
    pub fn load(
        graph_path: impl AsRef<Path>,
        weights_path: impl AsRef<Path>,
    ) -> Result<Self, KiriError> {
        Self::load_with_options(graph_path, weights_path, &SessionOptions::default())
    }

    /// Load a KIRI Graph IR model from disk with explicit [`SessionOptions`].
    pub fn load_with_options(
        graph_path: impl AsRef<Path>,
        weights_path: impl AsRef<Path>,
        options: &SessionOptions,
    ) -> Result<Self, KiriError> {
        let g = path_to_cstring(graph_path.as_ref(), "graph_path")?;
        let w = path_to_cstring(weights_path.as_ref(), "weights_path")?;
        let raw_opts = options.to_raw();
        let raw = unsafe { sys::kiri_session_load(g.as_ptr(), w.as_ptr(), &raw_opts) };
        if raw.is_null() {
            return Err(KiriError::from_status(
                sys::KiriStatus::ErrIo as i32,
                &format!(
                    "kiri_session_load failed for graph='{}', weights='{}'",
                    graph_path.as_ref().display(),
                    weights_path.as_ref().display()
                ),
                Some(raw),
            ));
        }
        Ok(Self { raw })
    }

    /// Load a KIRI Graph IR model from in-memory buffers with default options (`Device::Auto`).
    pub fn from_bytes(graph_json: &[u8], weights_bytes: &[u8]) -> Result<Self, KiriError> {
        Self::from_bytes_with_options(graph_json, weights_bytes, &SessionOptions::default())
    }

    /// Load a KIRI Graph IR model from in-memory buffers with explicit [`SessionOptions`].
    pub fn from_bytes_with_options(
        graph_json: &[u8],
        weights_bytes: &[u8],
        options: &SessionOptions,
    ) -> Result<Self, KiriError> {
        let raw_opts = options.to_raw();
        let raw = unsafe {
            sys::kiri_session_load_memory(
                graph_json.as_ptr(),
                graph_json.len(),
                weights_bytes.as_ptr(),
                weights_bytes.len(),
                1,
                &raw_opts,
            )
        };
        if raw.is_null() {
            return Err(KiriError::from_status(
                sys::KiriStatus::ErrParse as i32,
                "kiri_session_load_memory",
                Some(raw),
            ));
        }
        Ok(Self { raw })
    }

    /// Active execution backend for this session.
    pub fn backend(&self) -> Device {
        Device::from(unsafe { sys::kiri_session_backend(self.raw) })
    }

    /// Human-readable device name for this session's active backend.
    pub fn device_name(&self) -> String {
        backend_device_name(self.backend())
    }

    /// Number of declared graph input tensors.
    pub fn num_inputs(&self) -> usize {
        unsafe { sys::kiri_session_num_inputs(self.raw).max(0) as usize }
    }

    /// Number of declared graph output tensors.
    pub fn num_outputs(&self) -> usize {
        unsafe { sys::kiri_session_num_outputs(self.raw).max(0) as usize }
    }

    /// Retrieve metadata for input `idx`.
    pub fn input_info(&self, idx: usize) -> Result<TensorInfo, KiriError> {
        let mut raw_info = sys::KiriTensorInfo::default();
        let rc = unsafe { sys::kiri_session_input_info(self.raw, idx as c_int, &mut raw_info) };
        if rc != 0 {
            return Err(KiriError::from_status(rc, "input_info", Some(self.raw)));
        }
        let name = if raw_info.name.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(raw_info.name) }
                .to_string_lossy()
                .into_owned()
        };
        let ndim = raw_info.ndim.clamp(0, sys::KIRI_MAX_RANK as i32) as usize;
        Ok(TensorInfo {
            name,
            dtype: raw_info.dtype,
            max_shape: raw_info.max_shape[..ndim].to_vec(),
        })
    }

    /// Retrieve metadata for output `idx`.
    pub fn output_info(&self, idx: usize) -> Result<TensorInfo, KiriError> {
        let mut raw_info = sys::KiriTensorInfo::default();
        let rc = unsafe { sys::kiri_session_output_info(self.raw, idx as c_int, &mut raw_info) };
        if rc != 0 {
            return Err(KiriError::from_status(rc, "output_info", Some(self.raw)));
        }
        let name = if raw_info.name.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(raw_info.name) }
                .to_string_lossy()
                .into_owned()
        };
        let ndim = raw_info.ndim.clamp(0, sys::KIRI_MAX_RANK as i32) as usize;
        Ok(TensorInfo {
            name,
            dtype: raw_info.dtype,
            max_shape: raw_info.max_shape[..ndim].to_vec(),
        })
    }

    /// List all graph input tensor names.
    pub fn input_names(&self) -> Vec<String> {
        (0..self.num_inputs())
            .filter_map(|i| self.input_info(i).ok().map(|ti| ti.name))
            .collect()
    }

    /// List all graph output tensor names.
    pub fn output_names(&self) -> Vec<String> {
        (0..self.num_outputs())
            .filter_map(|i| self.output_info(i).ok().map(|ti| ti.name))
            .collect()
    }

    fn checked_input(
        &self,
        name: &str,
        len: usize,
        shape: &[i64],
    ) -> Result<(CString, *const i64, c_int), KiriError> {
        let cname = to_cstring(name, "input name")?;
        let (expected, shape_ptr) = if shape.is_empty() {
            let mut count = 0usize;
            for i in 0..self.num_inputs() {
                if let Ok(info) = self.input_info(i) {
                    if info.name == name {
                        count = info.max_numel();
                        break;
                    }
                }
            }
            (count, ptr::null())
        } else {
            let count = shape
                .iter()
                .try_fold(1usize, |n, &d| {
                    usize::try_from(d).ok().and_then(|u| n.checked_mul(u))
                })
                .unwrap_or(0);
            (count, shape.as_ptr())
        };
        if expected == 0 || expected != len || shape.len() > sys::KIRI_MAX_RANK {
            return Err(KiriError::new(
                sys::KiriStatus::ErrShape as i32,
                format!(
                    "invalid input '{name}' length {len} for shape {shape:?} (expected {expected})"
                ),
            ));
        }
        Ok((cname, shape_ptr, shape.len() as c_int))
    }

    session_io!(f32, sys::KiriDType::F32, set_input_f32, output_f32);
    session_io!(u16, sys::KiriDType::F16, set_input_f16, output_f16);
    session_io!(u16, sys::KiriDType::BF16, set_input_bf16, output_bf16);
    session_io!(i8, sys::KiriDType::I8, set_input_i8, output_i8);
    session_io!(u8, sys::KiriDType::U8, set_input_u8, output_u8);
    session_io!(i32, sys::KiriDType::I32, set_input_i32, output_i32);
    session_io!(i64, sys::KiriDType::I64, set_input_i64, output_i64);

    /// Execute the compiled KIRI Graph IR inside the pre-allocated static arena (ZERO heap mallocs).
    pub fn run(&mut self) -> Result<(), KiriError> {
        let rc = unsafe { sys::kiri_session_run(self.raw) };
        if rc != 0 {
            return Err(KiriError::from_status(
                rc,
                "kiri_session_run",
                Some(self.raw),
            ));
        }
        Ok(())
    }

    /// Reset all persistent KV/streaming cache positions without reallocating.
    pub fn reset_state(&mut self) -> Result<(), KiriError> {
        let rc = unsafe { sys::kiri_session_reset_state(self.raw) };
        if rc != 0 {
            return Err(KiriError::from_status(
                rc,
                "kiri_session_reset_state",
                Some(self.raw),
            ));
        }
        Ok(())
    }

    /// Run autoregressive token generation on-device (GPU-only loop on CUDA when eligible).
    pub fn generate(
        &mut self,
        prompt_ids: &[i64],
        cfg: &GenerateConfig,
    ) -> Result<Vec<i64>, KiriError> {
        if prompt_ids.is_empty() {
            return Err(KiriError::new(
                sys::KiriStatus::ErrInvalidArg as i32,
                "generate requires non-empty prompt_ids",
            ));
        }
        let tok_c = to_cstring(&cfg.token_input, "token_input")?;
        let log_c = to_cstring(&cfg.logits_output, "logits_output")?;
        let pos_c = match &cfg.pos_input {
            Some(p) if !p.is_empty() => Some(to_cstring(p, "pos_input")?),
            _ => None,
        };
        let mut raw_cfg = sys::KiriGenerateConfig::default();
        unsafe { sys::kiri_generate_config_default(&mut raw_cfg) };
        raw_cfg.token_input = tok_c.as_ptr();
        raw_cfg.pos_input = pos_c.as_ref().map_or(ptr::null(), |s| s.as_ptr());
        raw_cfg.logits_output = log_c.as_ptr();
        raw_cfg.stop_ids = if cfg.stop_ids.is_empty() {
            ptr::null()
        } else {
            cfg.stop_ids.as_ptr()
        };
        raw_cfg.num_stop_ids = cfg.stop_ids.len() as i32;
        raw_cfg.max_new_tokens = cfg.max_new_tokens.min(i32::MAX as usize) as i32;
        raw_cfg.temperature = cfg.temperature;
        raw_cfg.top_p = cfg.top_p;
        raw_cfg.top_k = cfg.top_k.min(i32::MAX as usize) as i32;
        raw_cfg.seed = cfg.seed;

        let mut out_tokens = vec![0i64; cfg.max_new_tokens.max(1)];
        let mut out_n: c_int = 0;
        let rc = unsafe {
            sys::kiri_session_generate(
                self.raw,
                prompt_ids.as_ptr(),
                prompt_ids.len() as c_int,
                &raw_cfg,
                out_tokens.as_mut_ptr(),
                &mut out_n,
            )
        };
        if rc != 0 {
            return Err(KiriError::from_status(
                rc,
                "kiri_session_generate",
                Some(self.raw),
            ));
        }
        out_tokens.truncate(out_n.max(0) as usize);
        Ok(out_tokens)
    }

    /// Bind one or more dynamic-shape FP32 inputs and execute the graph inside the static arena
    /// with zero heap reallocations.
    pub fn run_with_dynamic_shapes<'a, I>(&mut self, inputs: I) -> Result<(), KiriError>
    where
        I: IntoIterator<Item = (&'a str, &'a [f32], &'a [i64])>,
    {
        for (name, data, shape) in inputs {
            self.set_input_f32(name, data, shape)?;
        }
        self.run()
    }

    /// Retrieve unified v2 session runtime and fusion statistics.
    pub fn stats(&self) -> Result<SessionStats, KiriError> {
        let mut raw_stats = sys::KiriSessionStats::default();
        let rc = unsafe { sys::kiri_session_stats(self.raw, &mut raw_stats) };
        if rc != 0 {
            return Err(KiriError::from_status(rc, "stats", Some(self.raw)));
        }
        Ok(SessionStats::from(raw_stats))
    }

    /// KV capacity, allocated pages, and the first slot's absolute position.
    pub fn kv_cache_stats(&self) -> Result<sys::KiriKvCacheStats, KiriError> {
        let mut stats = sys::KiriKvCacheStats::default();
        let rc = unsafe { sys::kiri_session_kv_cache_stats(self.raw, &mut stats) };
        if rc != 0 {
            return Err(KiriError::from_status(rc, "kv_cache_stats", Some(self.raw)));
        }
        Ok(stats)
    }

    /// Temporary kernel and graph buffers reserved outside the activation arena.
    pub fn scratch_bytes(&self) -> usize {
        self.stats().map(|s| s.scratch_bytes).unwrap_or(0)
    }

    /// Retrieve static arena memory planning and execution statistics.
    pub fn arena_stats(&self) -> Result<ArenaStats, KiriError> {
        let mut raw_stats = sys::KiriSessionStats::default();
        let rc = unsafe { sys::kiri_session_stats(self.raw, &mut raw_stats) };
        if rc != 0 {
            return Err(KiriError::from_status(rc, "arena_stats", Some(self.raw)));
        }
        Ok(ArenaStats::from(raw_stats))
    }
}

// =========================================================================
// Safe Direct Fused Kernel Helpers (FP32)
// =========================================================================

// Native kernels use signed int loop indices and rounded tile counts. Check
// all extents before arithmetic, casting, or allocating an output buffer.
fn check_matrix(m: usize, n: usize, k: usize, group: usize) -> Result<(), KiriError> {
    let limit = c_int::MAX as usize;
    if m == 0
        || n == 0
        || k == 0
        || group > limit
        || k > limit / 4
        || m > limit - 1024
        || n > limit - 1024
        || [m.checked_mul(k), n.checked_mul(k), m.checked_mul(n)]
            .iter()
            .any(|&v| v.unwrap_or(usize::MAX) > limit.min(isize::MAX as usize / 4))
    {
        return Err(KiriError::new(
            -5,
            "invalid or overflowing matrix dimensions",
        ));
    }
    Ok(())
}

fn check_fwht(signs: &[i8], k: usize, block_size: usize) -> Result<(), KiriError> {
    if signs.len() < k
        || !(16..=1024).contains(&block_size)
        || !block_size.is_power_of_two()
        || k & (block_size - 1) != 0
    {
        return Err(KiriError::new(-5, "invalid FWHT signs or block size"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_e8(
    x: &[f32],
    codes: &[u8],
    scales: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    k_level: i32,
    group_blocks: usize,
) -> Result<(), KiriError> {
    check_matrix(m, n, k, group_blocks)?;
    if !(2..=6).contains(&k_level) {
        return Err(KiriError::new(-5, "invalid E8 level"));
    }
    let blocks = k.div_ceil(8);
    let row_bytes = (blocks * 4 * k_level as usize).div_ceil(8);
    let groups = if group_blocks == 0 {
        1
    } else {
        blocks.div_ceil(group_blocks)
    };
    if x.len() < m * k
        || codes.len() < n * row_bytes
        || scales.len() < n * groups
        || bias.is_some_and(|v| v.len() < n)
    {
        return Err(KiriError::new(-5, "short E8 input, codes, scales, or bias"));
    }
    Ok(())
}

/// Fused zero-materialization E8 Voronoi ladder linear (`k_level` in 2..=6):
/// `out[M, N] = x[M, K] @ dequant_e8(codes, scales)^T + bias`.
#[allow(clippy::too_many_arguments)]
pub fn e8_linear_f32(
    x: &[f32],
    codes: &[u8],
    scales: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    k_level: i32,
    group_blocks: usize,
) -> Result<Vec<f32>, KiriError> {
    check_e8(x, codes, scales, bias, m, n, k, k_level, group_blocks)?;
    let mut out = vec![0.0f32; m * n];
    let (b_ptr, b_dt) = match bias {
        Some(b) => (b.as_ptr() as *const c_void, sys::KiriDType::F32 as c_int),
        None => (ptr::null(), sys::KIRI_DTYPE_NONE),
    };
    let rc = unsafe {
        sys::kiri_cpu_e8_linear(
            m as c_int,
            n as c_int,
            k as c_int,
            x.as_ptr() as *const c_void,
            sys::KiriDType::F32 as c_int,
            codes.as_ptr(),
            scales.as_ptr() as *const c_void,
            sys::KiriDType::F32 as c_int,
            b_ptr,
            b_dt,
            out.as_mut_ptr() as *mut c_void,
            k_level as c_int,
            group_blocks as c_int,
        )
    };
    if rc != 0 {
        return Err(KiriError::from_status(rc, "e8_linear_f32", None));
    }
    Ok(out)
}

/// Fused sign-flipped block Fast Walsh-Hadamard Transform (`block_size` power of 2 in 16..=1024).
pub fn fwht_block_f32(
    x: &[f32],
    signs: &[i8],
    m: usize,
    k: usize,
    block_size: usize,
    inverse: bool,
) -> Result<Vec<f32>, KiriError> {
    check_matrix(m, 1, k, 0)?;
    check_fwht(signs, k, block_size)?;
    if x.len() < m * k {
        return Err(KiriError::new(-5, "short FWHT input"));
    }
    let mut y = vec![0.0f32; m * k];
    let rc = unsafe {
        sys::kiri_cpu_fwht_block(
            x.as_ptr() as *const c_void,
            signs.as_ptr(),
            y.as_mut_ptr() as *mut c_void,
            m as c_int,
            k as c_int,
            k as c_int,
            k as c_int,
            block_size as c_int,
            if inverse { 1 } else { 0 },
            sys::KiriDType::F32 as c_int,
        )
    };
    if rc != 0 {
        return Err(KiriError::from_status(rc, "fwht_block_f32", None));
    }
    Ok(y)
}

/// Fused sign-FWHT + E8 Voronoi ladder linear in a single C ABI call.
#[allow(clippy::too_many_arguments)]
pub fn fwht_e8_linear_f32(
    x: &[f32],
    signs: &[i8],
    codes: &[u8],
    scales: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    k_level: i32,
    group_blocks: usize,
    block_size: usize,
) -> Result<Vec<f32>, KiriError> {
    check_e8(x, codes, scales, bias, m, n, k, k_level, group_blocks)?;
    check_fwht(signs, k, block_size)?;
    let mut out = vec![0.0f32; m * n];
    let (b_ptr, b_dt) = match bias {
        Some(b) => (b.as_ptr() as *const c_void, sys::KiriDType::F32 as c_int),
        None => (ptr::null(), sys::KIRI_DTYPE_NONE),
    };
    let rc = unsafe {
        sys::kiri_cpu_fwht_e8_linear(
            m as c_int,
            n as c_int,
            k as c_int,
            x.as_ptr() as *const c_void,
            sys::KiriDType::F32 as c_int,
            signs.as_ptr(),
            block_size as c_int,
            codes.as_ptr(),
            scales.as_ptr() as *const c_void,
            sys::KiriDType::F32 as c_int,
            b_ptr,
            b_dt,
            out.as_mut_ptr() as *mut c_void,
            k_level as c_int,
            group_blocks as c_int,
        )
    };
    if rc != 0 {
        return Err(KiriError::from_status(rc, "fwht_e8_linear_f32", None));
    }
    Ok(out)
}

/// Fused packed INT4 linear (`symmetric` or asymmetric with `zeros`).
#[allow(clippy::too_many_arguments)]
pub fn w4_linear_f32(
    x: &[f32],
    qweight_packed: &[u8],
    scales: &[f32],
    zeros: Option<&[f32]>,
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    group_size: usize,
    symmetric: bool,
) -> Result<Vec<f32>, KiriError> {
    check_matrix(m, n, k, group_size)?;
    if x.len() < m * k {
        return Err(KiriError::new(
            -5,
            "w4_linear_f32: x slice smaller than M*K",
        ));
    }
    let k_packed = k.div_ceil(2);
    if qweight_packed.len() < n * k_packed {
        return Err(KiriError::new(
            -5,
            "w4_linear_f32: qweight_packed slice smaller than N*ceil(K/2)",
        ));
    }
    let eff_gs = if group_size == 0 {
        k
    } else {
        group_size.min(k)
    };
    let n_groups = k.div_ceil(eff_gs.max(1));
    if scales.len() < n * n_groups {
        return Err(KiriError::new(
            -5,
            "w4_linear_f32: scales slice smaller than N*n_groups",
        ));
    }
    let use_sym = symmetric || zeros.is_none();
    let (z_ptr, z_dt) = match (use_sym, zeros) {
        (false, Some(z)) => {
            if z.len() < n * n_groups {
                return Err(KiriError::new(
                    -5,
                    "w4_linear_f32: zeros slice smaller than N*n_groups",
                ));
            }
            (z.as_ptr() as *const c_void, sys::KiriDType::F32 as c_int)
        }
        _ => (ptr::null(), sys::KIRI_DTYPE_NONE),
    };
    let (b_ptr, b_dt) = match bias {
        Some(b) => {
            if b.len() < n {
                return Err(KiriError::new(
                    -5,
                    "w4_linear_f32: bias slice smaller than N",
                ));
            }
            (b.as_ptr() as *const c_void, sys::KiriDType::F32 as c_int)
        }
        None => (ptr::null(), sys::KIRI_DTYPE_NONE),
    };

    let mut out = vec![0.0f32; m * n];
    let rc = unsafe {
        sys::kiri_cpu_w4_linear(
            m as c_int,
            n as c_int,
            k as c_int,
            x.as_ptr() as *const c_void,
            sys::KiriDType::F32 as c_int,
            qweight_packed.as_ptr(),
            scales.as_ptr() as *const c_void,
            sys::KiriDType::F32 as c_int,
            z_ptr,
            z_dt,
            b_ptr,
            b_dt,
            out.as_mut_ptr() as *mut c_void,
            eff_gs as c_int,
            if use_sym { 1 } else { 0 },
        )
    };
    if rc != 0 {
        return Err(KiriError::from_status(rc, "w4_linear_f32", None));
    }
    Ok(out)
}

/// Exact packed byte count required by Col-Trellis (`codes_packed`) for an `[N, K]` layer.
pub fn trellis_packed_bytes(
    n: usize,
    k: usize,
    l_bits: usize,
    k_bits: usize,
    tile_n: usize,
) -> usize {
    if n == 0 || k == 0 || tile_n == 0 || l_bits <= k_bits {
        return 0;
    }
    let tile_bytes = |rows: usize| -> usize {
        let steps = rows.div_ceil(2);
        ((l_bits - k_bits) + steps * k_bits).div_ceil(8)
    };
    let n_full = n / tile_n;
    let rem = n % tile_n;
    let full_region = n_full * k * tile_bytes(tile_n);
    let tail_region = if rem > 0 { k * tile_bytes(rem) } else { 0 };
    full_region + tail_region + 4
}

#[allow(clippy::too_many_arguments)]
fn check_trellis(
    codes: &[u8],
    scales: &[f32],
    bias: Option<&[f32]>,
    n: usize,
    k: usize,
    l_bits: usize,
    k_bits: usize,
    tile_n: usize,
    group_size: usize,
) -> Result<(), KiriError> {
    if n == 0 || k == 0 || tile_n == 0 || group_size == 0 {
        return Err(KiriError::new(-1, "trellis: invalid zero dimension"));
    }
    if !(l_bits == 8 || l_bits == 10 || l_bits == 12 || l_bits == 14)
        || !(2..=6).contains(&k_bits)
        || k_bits >= l_bits
    {
        return Err(KiriError::new(
            -1,
            "trellis: unsupported (L, k_bits) parameters",
        ));
    }
    let need_codes = trellis_packed_bytes(n, k, l_bits, k_bits, tile_n);
    if codes.len() < need_codes {
        return Err(KiriError::new(
            -5,
            format!("trellis: codes len {} < required {need_codes}", codes.len()),
        ));
    }
    let n_groups = k.div_ceil(group_size);
    if scales.len() < n * n_groups {
        return Err(KiriError::new(
            -5,
            "trellis: scales slice smaller than N*n_groups",
        ));
    }
    if let Some(b) = bias {
        if b.len() < n {
            return Err(KiriError::new(-5, "trellis: bias slice smaller than N"));
        }
    }
    Ok(())
}

/// Dequantize a row slice `[n_start .. n_start + chunk_n]` of a Col-Trellis weight matrix into F32.
#[allow(clippy::too_many_arguments)]
pub fn trellis_dequant_rows_f32(
    codes: &[u8],
    scales: &[f32],
    n_start: usize,
    chunk_n: usize,
    n: usize,
    k: usize,
    l_bits: usize,
    k_bits: usize,
    tile_n: usize,
    group_size: usize,
    codebook_mode: i32,
    seed: u32,
) -> Result<Vec<f32>, KiriError> {
    check_trellis(
        codes, scales, None, n, k, l_bits, k_bits, tile_n, group_size,
    )?;
    if chunk_n == 0 || n_start + chunk_n > n {
        return Err(KiriError::new(
            -1,
            "trellis_dequant_rows_f32: invalid [n_start, chunk_n) range",
        ));
    }
    let mut dst = vec![0.0f32; chunk_n * k];
    let rc = unsafe {
        sys::kiri_cpu_trellis_dequant_rows(
            codes.as_ptr(),
            scales.as_ptr() as *const c_void,
            sys::KiriDType::F32 as c_int,
            ptr::null(),
            sys::KIRI_DTYPE_NONE,
            dst.as_mut_ptr(),
            n_start as c_int,
            chunk_n as c_int,
            n as c_int,
            k as c_int,
            l_bits as c_int,
            k_bits as c_int,
            tile_n as c_int,
            group_size as c_int,
            codebook_mode as c_int,
            seed,
        )
    };
    if rc != 0 {
        return Err(KiriError::from_status(rc, "trellis_dequant_rows_f32", None));
    }
    Ok(dst)
}

/// Fused Col-Trellis linear (`out = x @ dequant(codes, scales)^T + bias`).
#[allow(clippy::too_many_arguments)]
pub fn trellis_linear_f32(
    x: &[f32],
    codes: &[u8],
    scales: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    l_bits: usize,
    k_bits: usize,
    tile_n: usize,
    group_size: usize,
    codebook_mode: i32,
    seed: u32,
) -> Result<Vec<f32>, KiriError> {
    if m == 0 || x.len() < m * k {
        return Err(KiriError::new(
            -5,
            "trellis_linear_f32: x slice smaller than M*K",
        ));
    }
    check_trellis(
        codes, scales, bias, n, k, l_bits, k_bits, tile_n, group_size,
    )?;
    let (b_ptr, b_dt) = match bias {
        Some(b) => (b.as_ptr() as *const c_void, sys::KiriDType::F32 as c_int),
        None => (ptr::null(), sys::KIRI_DTYPE_NONE),
    };
    let mut out = vec![0.0f32; m * n];
    let rc = unsafe {
        sys::kiri_cpu_trellis_linear(
            m as c_int,
            n as c_int,
            k as c_int,
            x.as_ptr() as *const c_void,
            sys::KiriDType::F32 as c_int,
            codes.as_ptr(),
            scales.as_ptr() as *const c_void,
            sys::KiriDType::F32 as c_int,
            ptr::null(),
            sys::KIRI_DTYPE_NONE,
            b_ptr,
            b_dt,
            out.as_mut_ptr() as *mut c_void,
            l_bits as c_int,
            k_bits as c_int,
            tile_n as c_int,
            group_size as c_int,
            codebook_mode as c_int,
            seed,
        )
    };
    if rc != 0 {
        return Err(KiriError::from_status(rc, "trellis_linear_f32", None));
    }
    Ok(out)
}

/// Fused sign-FWHT + Col-Trellis linear (`out = fwht(x) @ dequant(codes, scales)^T + bias`).
#[allow(clippy::too_many_arguments)]
pub fn fwht_trellis_linear_f32(
    x: &[f32],
    signs: &[i8],
    codes: &[u8],
    scales: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    l_bits: usize,
    k_bits: usize,
    tile_n: usize,
    group_size: usize,
    block_size: usize,
    codebook_mode: i32,
    seed: u32,
) -> Result<Vec<f32>, KiriError> {
    if m == 0 || x.len() < m * k {
        return Err(KiriError::new(
            -5,
            "fwht_trellis_linear_f32: x slice smaller than M*K",
        ));
    }
    check_trellis(
        codes, scales, bias, n, k, l_bits, k_bits, tile_n, group_size,
    )?;
    check_fwht(signs, k, block_size)?;
    let (b_ptr, b_dt) = match bias {
        Some(b) => (b.as_ptr() as *const c_void, sys::KiriDType::F32 as c_int),
        None => (ptr::null(), sys::KIRI_DTYPE_NONE),
    };
    let mut out = vec![0.0f32; m * n];
    let rc = unsafe {
        sys::kiri_cpu_fwht_trellis_linear(
            m as c_int,
            n as c_int,
            k as c_int,
            x.as_ptr() as *const c_void,
            sys::KiriDType::F32 as c_int,
            signs.as_ptr(),
            block_size as c_int,
            codes.as_ptr(),
            scales.as_ptr() as *const c_void,
            sys::KiriDType::F32 as c_int,
            ptr::null(),
            sys::KIRI_DTYPE_NONE,
            b_ptr,
            b_dt,
            out.as_mut_ptr() as *mut c_void,
            l_bits as c_int,
            k_bits as c_int,
            tile_n as c_int,
            group_size as c_int,
            codebook_mode as c_int,
            seed,
        )
    };
    if rc != 0 {
        return Err(KiriError::from_status(rc, "fwht_trellis_linear_f32", None));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u32);
    impl Rng {
        fn new(seed: u32) -> Self {
            Self(seed)
        }
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_add(0x6d2b_79f5);
            let mut t = (self.0 ^ (self.0 >> 15)).wrapping_mul(1 | self.0);
            t = (t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t))) ^ t;
            t ^ (t >> 14)
        }
        fn next_f32(&mut self) -> f32 {
            (self.next_u32() as f64 / 4294967296.0) as f32
        }
        fn randn(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n)
                .map(|_| (self.next_f32() * 2.0 - 1.0) * scale)
                .collect()
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| {
                let d = (x - y).abs();
                assert!(d.is_finite(), "non-finite diff: {x} vs {y}");
                d
            })
            .fold(0.0f32, f32::max)
    }

    fn ref_fwht_block(
        x: &[f32],
        signs: &[i8],
        m: usize,
        k: usize,
        block_size: usize,
        inverse: bool,
    ) -> Vec<f32> {
        let mut y = vec![0.0f32; m * k];
        let inv_sqrt = 1.0 / (block_size as f64).sqrt();
        let mut tmp = vec![0.0f64; block_size];
        for row in 0..m {
            for base in (0..k).step_by(block_size) {
                for i in 0..block_size {
                    let v = x[row * k + base + i] as f64;
                    tmp[i] = if inverse {
                        v
                    } else {
                        v * signs[base + i] as f64
                    };
                }
                let mut h = 1usize;
                while h < block_size {
                    for i in (0..block_size).step_by(h << 1) {
                        for j in i..(i + h) {
                            let a = tmp[j];
                            let b = tmp[j + h];
                            tmp[j] = a + b;
                            tmp[j + h] = a - b;
                        }
                    }
                    h <<= 1;
                }
                for i in 0..block_size {
                    let mut v = tmp[i] * inv_sqrt;
                    if inverse {
                        v *= signs[base + i] as f64;
                    }
                    y[row * k + base + i] = v as f32;
                }
            }
        }
        y
    }

    fn build_safetensors(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut header_parts = Vec::with_capacity(entries.len());
        let mut data_buf: Vec<u8> = Vec::new();
        for &(name, dtype, shape, raw) in entries {
            let pad = (8 - (data_buf.len() % 8)) % 8;
            data_buf.resize(data_buf.len() + pad, 0);
            let start = data_buf.len();
            data_buf.extend_from_slice(raw);
            let end = data_buf.len();
            let shape_str: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header_parts.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                shape_str.join(",")
            ));
        }
        let mut header_bytes = format!("{{{}}}", header_parts.join(",")).into_bytes();
        while header_bytes.len() % 8 != 0 {
            header_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data_buf.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data_buf);
        out
    }

    fn f32_as_bytes(s: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(s.len() * 4);
        for &v in s {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn i8_as_bytes(s: &[i8]) -> Vec<u8> {
        s.iter().map(|&v| v as u8).collect()
    }

    #[test]
    fn test_direct_fused_e8_fwht_w4_kernels() {
        assert_eq!(abi_version(), sys::KIRI_RUNTIME_ABI_VERSION);
        init();
        set_num_threads(2);
        assert_eq!(num_threads(), 2);

        let mut rng = Rng::new(42);
        let (m, k, n) = (3usize, 64usize, 32usize);
        let x = rng.randn(m * k, 0.8);
        let signs: Vec<i8> = (0..k)
            .map(|_| if rng.next_u32() & 1 == 0 { 1 } else { -1 })
            .collect();
        let bias = rng.randn(n, 0.2);
        assert!(fwht_e8_linear_f32(&x, &signs, &[], &bias, None, m, n, k, 4, 0, 64).is_err());

        // 1. FWHT forward + inverse parity
        let y_fwht = fwht_block_f32(&x, &signs, m, k, 64, false).expect("fwht fwd");
        let ref_fwht = ref_fwht_block(&x, &signs, m, k, 64, false);
        assert!(max_abs_diff(&y_fwht, &ref_fwht) < 1e-5);
        let x_rec = fwht_block_f32(&y_fwht, &signs, m, k, 64, true).expect("fwht inv");
        assert!(max_abs_diff(&x_rec, &x) < 1e-5);

        // 2. W4 linear symmetric parity
        let group_size = 32usize;
        let n_g = k / group_size;
        let qw: Vec<u8> = (0..(n * (k / 2)))
            .map(|_| (rng.next_u32() & 0xff) as u8)
            .collect();
        let scales_w4: Vec<f32> = (0..(n * n_g))
            .map(|_| 0.05 + rng.next_f32() * 0.2)
            .collect();
        let y_w4 = w4_linear_f32(
            &x,
            &qw,
            &scales_w4,
            None,
            Some(&bias),
            m,
            n,
            k,
            group_size,
            true,
        )
        .expect("w4_linear_f32");
        let mut ref_w4 = vec![0.0f32; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = bias[col] as f64;
                for gi in 0..n_g {
                    let s = scales_w4[col * n_g + gi] as f64;
                    let mut g_acc = 0.0f64;
                    for j in (gi * group_size)..((gi + 1) * group_size) {
                        let bv = qw[col * (k / 2) + (j >> 1)];
                        let nib = if (j & 1) == 0 { bv & 0x0f } else { bv >> 4 };
                        g_acc += x[row * k + j] as f64 * (nib as f64 - 8.0);
                    }
                    acc += g_acc * s;
                }
                ref_w4[row * n + col] = acc as f32;
            }
        }
        assert!(max_abs_diff(&y_w4, &ref_w4) < 1e-4);

        // 3. E8 linear (k=2, 3, 4) + fused FWHT+E8 parity
        let blocks = k / 8;
        let group_blocks = 4usize;
        let n_groups = blocks / group_blocks;
        for k_level in [2, 3, 4] {
            let row_bytes = (blocks * 4 * k_level as usize).div_ceil(8);
            let codes: Vec<u8> = (0..(n * row_bytes))
                .map(|_| (rng.next_u32() & 0xff) as u8)
                .collect();
            let scales_e8: Vec<f32> = (0..(n * n_groups))
                .map(|_| 0.1 + rng.next_f32() * 0.3)
                .collect();

            let y_unfused = e8_linear_f32(
                &y_fwht,
                &codes,
                &scales_e8,
                Some(&bias),
                m,
                n,
                k,
                k_level,
                group_blocks,
            )
            .expect("e8_linear_f32");
            let y_fused = fwht_e8_linear_f32(
                &x,
                &signs,
                &codes,
                &scales_e8,
                Some(&bias),
                m,
                n,
                k,
                k_level,
                group_blocks,
                64,
            )
            .expect("fwht_e8_linear_f32");
            let err = max_abs_diff(&y_unfused, &y_fused);
            assert!(err < 1e-4, "fwht_e8_linear k={k_level} err={err}");
        }
    }

    #[test]
    fn test_graph_ir_session_static_arena_zero_alloc() {
        let mut rng = Rng::new(777);
        let (m, d) = (2usize, 64usize);
        let k_level = 4i32;
        let group_blocks = 4usize;
        let blocks = d / 8;
        let n_groups = blocks / group_blocks;
        let row_bytes = (blocks * 4 * k_level as usize).div_ceil(8);

        let ln_w: Vec<f32> = (0..d).map(|_| 0.8 + rng.next_f32() * 0.4).collect();
        let ln_b = rng.randn(d, 0.1);
        let signs: Vec<i8> = (0..d)
            .map(|_| if rng.next_u32() & 1 == 0 { 1 } else { -1 })
            .collect();
        let codes: Vec<u8> = (0..(d * row_bytes))
            .map(|_| (rng.next_u32() & 0xff) as u8)
            .collect();
        let scales: Vec<f32> = (0..(d * n_groups))
            .map(|_| 0.08 + rng.next_f32() * 0.12)
            .collect();
        let e8_b = rng.randn(d, 0.15);

        let ln_w_bytes = f32_as_bytes(&ln_w);
        let ln_b_bytes = f32_as_bytes(&ln_b);
        let signs_bytes = i8_as_bytes(&signs);
        let scales_bytes = f32_as_bytes(&scales);
        let e8_b_bytes = f32_as_bytes(&e8_b);

        let weights_bytes = build_safetensors(&[
            ("ln0.weight", "F32", &[d], &ln_w_bytes),
            ("ln0.bias", "F32", &[d], &ln_b_bytes),
            ("fwht0.signs", "I8", &[d], &signs_bytes),
            ("e8_0.codes", "U8", &[d, row_bytes], &codes),
            ("e8_0.scales", "F32", &[d, n_groups], &scales_bytes),
            ("e8_0.bias", "F32", &[d], &e8_b_bytes),
        ]);

        let graph_json = format!(
            r#"{{
              "format": "kiri_graph_ir",
              "version": 2,
              "name": "rust_e8_residual_block",
              "inputs": [0],
              "outputs": [5],
              "tensors": [
                {{"id": 0, "name": "x",     "dtype": "f32", "shape": [{m}, {d}]}},
                {{"id": 1, "name": "h_ln",  "dtype": "f32", "shape": [{m}, {d}]}},
                {{"id": 2, "name": "h_rot", "dtype": "f32", "shape": [{m}, {d}]}},
                {{"id": 3, "name": "h_e8",  "dtype": "f32", "shape": [{m}, {d}]}},
                {{"id": 4, "name": "h_act", "dtype": "f32", "shape": [{m}, {d}]}},
                {{"id": 5, "name": "y",     "dtype": "f32", "shape": [{m}, {d}]}}
              ],
              "ops": [
                {{
                  "op": "layer_norm",
                  "inputs": [0],
                  "outputs": [1],
                  "weights": {{"weight": "ln0.weight", "bias": "ln0.bias"}},
                  "attrs": {{"eps": 1e-5}}
                }},
                {{
                  "op": "shared_fwht",
                  "inputs": [1],
                  "outputs": [2],
                  "weights": {{"signs": "fwht0.signs"}},
                  "attrs": {{"block_size": {d}, "inverse": false}}
                }},
                {{
                  "op": "e8_linear",
                  "inputs": [2],
                  "outputs": [3],
                  "weights": {{"codes": "e8_0.codes", "scales": "e8_0.scales", "bias": "e8_0.bias"}},
                  "attrs": {{"in_features": {d}, "out_features": {d}, "k_level": {k_level}, "group_blocks": {group_blocks}, "pre_rotated": true}}
                }},
                {{
                  "op": "silu",
                  "inputs": [3],
                  "outputs": [4]
                }},
                {{
                  "op": "residual_add",
                  "inputs": [0, 4],
                  "outputs": [5]
                }}
              ]
            }}"#
        );

        let mut sess = KiriSession::from_bytes(graph_json.as_bytes(), &weights_bytes)
            .expect("KiriSession::from_bytes");
        assert_eq!(sess.input_names(), vec!["x".to_string()]);
        assert_eq!(sess.output_names(), vec!["y".to_string()]);

        let x = rng.randn(m * d, 0.9);
        assert!(sess.set_input_f32("x", &x[1..], &[]).is_err());
        sess.set_input_f32("x", &x, &[]).expect("static shape");
        sess.set_input_f32("x", &x, &[m as i64, d as i64])
            .expect("set_input_f32");
        sess.run().expect("kiri_session_run");

        let stats = sess.arena_stats().expect("arena_stats");
        assert!(
            stats.arena_bytes < stats.naive_bytes,
            "Expected static arena reuse: arena_bytes={} < naive_bytes={}",
            stats.arena_bytes,
            stats.naive_bytes
        );
        assert_eq!(
            stats.run_alloc_count, 0,
            "Expected ZERO heap allocations during kiri_session_run"
        );
        assert_eq!(stats.num_ops, 5);

        let (out, shape) = sess.output_f32("y").expect("output_f32");
        assert_eq!(shape, vec![m as i64, d as i64]);

        // Reference calculation using direct kernels
        let mut ref_ln = vec![0.0f32; m * d];
        for row in 0..m {
            let mean = (0..d).map(|j| x[row * d + j] as f64).sum::<f64>() / d as f64;
            let var = (0..d)
                .map(|j| {
                    let df = x[row * d + j] as f64 - mean;
                    df * df
                })
                .sum::<f64>()
                / d as f64;
            let inv_std = 1.0 / (var + 1e-5).sqrt();
            for j in 0..d {
                ref_ln[row * d + j] = ((x[row * d + j] as f64 - mean) * inv_std * ln_w[j] as f64
                    + ln_b[j] as f64) as f32;
            }
        }
        let ref_rot = fwht_block_f32(&ref_ln, &signs, m, d, d, false).unwrap();
        let ref_e8 = e8_linear_f32(
            &ref_rot,
            &codes,
            &scales,
            Some(&e8_b),
            m,
            d,
            d,
            k_level,
            group_blocks,
        )
        .unwrap();
        let ref_y: Vec<f32> = (0..(m * d))
            .map(|i| {
                let v = ref_e8[i] as f64;
                let silu = v / (1.0 + (-v).exp());
                (x[i] as f64 + silu) as f32
            })
            .collect();

        let err = max_abs_diff(out, &ref_y);
        assert!(err < 1e-4, "Graph IR numerical mismatch: max_err={err}");
    }

    #[test]
    fn test_dynamic_shapes_and_transformer_block_benchmark() {
        use std::time::Instant;

        init();
        let mut rng = Rng::new(2026);
        let max_m = 64usize;
        let d = 512usize;
        let k_level = 4i32;
        let group_blocks = 8usize;
        let blocks = d / 8;
        let n_groups = blocks / group_blocks;
        let row_bytes = (blocks * 4 * k_level as usize).div_ceil(8);

        let ln_w: Vec<f32> = (0..d).map(|_| 0.8 + rng.next_f32() * 0.4).collect();
        let ln_b = rng.randn(d, 0.1);
        let signs: Vec<i8> = (0..d)
            .map(|_| if rng.next_u32() & 1 == 0 { 1 } else { -1 })
            .collect();
        let codes: Vec<u8> = (0..(d * row_bytes))
            .map(|_| (rng.next_u32() & 0xff) as u8)
            .collect();
        let scales: Vec<f32> = (0..(d * n_groups))
            .map(|_| 0.05 + rng.next_f32() * 0.08)
            .collect();
        let e8_b = rng.randn(d, 0.1);

        let ln_w_bytes = f32_as_bytes(&ln_w);
        let ln_b_bytes = f32_as_bytes(&ln_b);
        let signs_bytes = i8_as_bytes(&signs);
        let scales_bytes = f32_as_bytes(&scales);
        let e8_b_bytes = f32_as_bytes(&e8_b);

        let weights_bytes = build_safetensors(&[
            ("ln0.weight", "F32", &[d], &ln_w_bytes),
            ("ln0.bias", "F32", &[d], &ln_b_bytes),
            ("fwht0.signs", "I8", &[d], &signs_bytes),
            ("e8_0.codes", "U8", &[d, row_bytes], &codes),
            ("e8_0.scales", "F32", &[d, n_groups], &scales_bytes),
            ("e8_0.bias", "F32", &[d], &e8_b_bytes),
        ]);

        let graph_json = format!(
            r#"{{
              "format": "kiri_graph_ir",
              "version": 2,
              "name": "rust_dynamic_transformer_block",
              "max_dims": {{"T": {max_m}}},
              "inputs": [0],
              "outputs": [5],
              "tensors": [
                {{"id": 0, "name": "x",     "dtype": "f32", "sym_shape": ["T", {d}]}},
                {{"id": 1, "name": "h_ln",  "dtype": "f32", "sym_shape": ["T", {d}]}},
                {{"id": 2, "name": "h_rot", "dtype": "f32", "sym_shape": ["T", {d}]}},
                {{"id": 3, "name": "h_e8",  "dtype": "f32", "sym_shape": ["T", {d}]}},
                {{"id": 4, "name": "h_act", "dtype": "f32", "sym_shape": ["T", {d}]}},
                {{"id": 5, "name": "y",     "dtype": "f32", "sym_shape": ["T", {d}]}}
              ],
              "ops": [
                {{
                  "op": "layer_norm",
                  "inputs": [0],
                  "outputs": [1],
                  "weights": {{"weight": "ln0.weight", "bias": "ln0.bias"}},
                  "attrs": {{"eps": 1e-5}}
                }},
                {{
                  "op": "shared_fwht",
                  "inputs": [1],
                  "outputs": [2],
                  "weights": {{"signs": "fwht0.signs"}},
                  "attrs": {{"block_size": 128, "inverse": false}}
                }},
                {{
                  "op": "e8_linear",
                  "inputs": [2],
                  "outputs": [3],
                  "weights": {{"codes": "e8_0.codes", "scales": "e8_0.scales", "bias": "e8_0.bias"}},
                  "attrs": {{"in_features": {d}, "out_features": {d}, "k_level": {k_level}, "group_blocks": {group_blocks}, "pre_rotated": true}}
                }},
                {{
                  "op": "silu",
                  "inputs": [3],
                  "outputs": [4]
                }},
                {{
                  "op": "residual_add",
                  "inputs": [0, 4],
                  "outputs": [5]
                }}
              ]
            }}"#
        );

        let compute_ref = |x: &[f32], m: usize| -> Vec<f32> {
            let mut ref_ln = vec![0.0f32; m * d];
            for row in 0..m {
                let mean = (0..d).map(|j| x[row * d + j] as f64).sum::<f64>() / d as f64;
                let var = (0..d)
                    .map(|j| {
                        let df = x[row * d + j] as f64 - mean;
                        df * df
                    })
                    .sum::<f64>()
                    / d as f64;
                let inv_std = 1.0 / (var + 1e-5).sqrt();
                for j in 0..d {
                    ref_ln[row * d + j] = ((x[row * d + j] as f64 - mean)
                        * inv_std
                        * ln_w[j] as f64
                        + ln_b[j] as f64) as f32;
                }
            }
            let ref_rot = fwht_block_f32(&ref_ln, &signs, m, d, 128, false).unwrap();
            let ref_e8 = e8_linear_f32(
                &ref_rot,
                &codes,
                &scales,
                Some(&e8_b),
                m,
                d,
                d,
                k_level,
                group_blocks,
            )
            .unwrap();
            (0..(m * d))
                .map(|i| {
                    let v = ref_e8[i] as f64;
                    let silu = v / (1.0 + (-v).exp());
                    (x[i] as f64 + silu) as f32
                })
                .collect()
        };

        let mut sess = KiriSession::from_bytes(graph_json.as_bytes(), &weights_bytes)
            .expect("KiriSession::from_bytes (dynamic)");
        let stats_init = sess.arena_stats().expect("arena_stats");
        assert!(
            stats_init.arena_bytes < stats_init.naive_bytes,
            "Expected arena reuse: {} < {}",
            stats_init.arena_bytes,
            stats_init.naive_bytes
        );

        let x_m1 = rng.randn(d, 0.9);
        let x_m64 = rng.randn(64 * d, 0.9);
        let ref_m1 = compute_ref(&x_m1, 1);
        let ref_m64 = compute_ref(&x_m64, 64);

        // 1. Dynamic run at M = 1 (decode regime)
        sess.run_with_dynamic_shapes([("x", x_m1.as_slice(), [1i64, d as i64].as_slice())])
            .expect("run M=1");
        let stats_m1 = sess.arena_stats().expect("arena_stats M=1");
        assert_eq!(stats_m1.run_alloc_count, 0, "Expected 0 allocs at M=1");
        {
            let (out_m1, shape_m1) = sess.output_f32("y").expect("output M=1");
            assert_eq!(shape_m1, vec![1i64, d as i64]);
            let err_m1 = max_abs_diff(out_m1, &ref_m1);
            assert!(err_m1 < 1e-4, "M=1 parity mismatch: {err_m1}");
        }

        // 2. Dynamic run at M = 64 (prefill / BLAS-3 regime) on the SAME session
        sess.run_with_dynamic_shapes([("x", x_m64.as_slice(), [64i64, d as i64].as_slice())])
            .expect("run M=64");
        let stats_m64 = sess.arena_stats().expect("arena_stats M=64");
        assert_eq!(stats_m64.run_alloc_count, 0, "Expected 0 allocs at M=64");
        assert_eq!(
            stats_m64.arena_bytes, stats_init.arena_bytes,
            "Static arena must not reallocate across dynamic shapes"
        );
        {
            let (out_m64, shape_m64) = sess.output_f32("y").expect("output M=64");
            assert_eq!(shape_m64, vec![64i64, d as i64]);
            let err_m64 = max_abs_diff(out_m64, &ref_m64);
            assert!(err_m64 < 1e-4, "M=64 parity mismatch: {err_m64}");
        }

        // 3. Switch back to M = 1 on the SAME session to verify bi-directional resizing
        sess.run_with_dynamic_shapes([("x", x_m1.as_slice(), [1i64, d as i64].as_slice())])
            .expect("run M=1 roundtrip");
        assert_eq!(sess.arena_stats().unwrap().run_alloc_count, 0);
        {
            let (out_back, shape_back) = sess.output_f32("y").expect("output M=1 roundtrip");
            assert_eq!(shape_back, vec![1i64, d as i64]);
            assert!(max_abs_diff(out_back, &ref_m1) < 1e-4);
        }

        // 4. Micro-benchmark at M = 1 and M = 64
        let iters_m1 = 50usize;
        sess.set_input_f32("x", &x_m1, &[1, d as i64]).unwrap();
        sess.run().unwrap();
        let t0 = Instant::now();
        for _ in 0..iters_m1 {
            sess.run().unwrap();
        }
        let ms_m1 = t0.elapsed().as_secs_f64() * 1000.0 / iters_m1 as f64;

        let iters_m64 = 20usize;
        sess.set_input_f32("x", &x_m64, &[64, d as i64]).unwrap();
        sess.run().unwrap();
        let t1 = Instant::now();
        for _ in 0..iters_m64 {
            sess.run().unwrap();
        }
        let ms_m64 = t1.elapsed().as_secs_f64() * 1000.0 / iters_m64 as f64;
        assert_eq!(sess.arena_stats().unwrap().run_alloc_count, 0);

        println!(
            "[RUST BENCH] Quantized Transformer block (D={d}, E8 k={k_level}): \
             arena={}B < naive={}B (saved {:.1}%, slots={}/{}), run_alloc_count=0, \
             M=1: {:.3} ms, M=64: {:.3} ms",
            stats_init.arena_bytes,
            stats_init.naive_bytes,
            stats_init.savings_ratio() * 100.0,
            stats_init.num_slots,
            stats_init.num_tensors,
            ms_m1,
            ms_m64
        );
    }

    #[test]
    fn test_stateful_kv_cache_argmax_and_reset_state() {
        let mut rng = Rng::new(777);
        let d = 8usize;
        let max_len = 4usize;
        let dummy_w = vec![0.0f32; 1];
        let weights_bytes = build_safetensors(&[("dummy", "F32", &[1], &f32_as_bytes(&dummy_w))]);

        let graph_json = format!(
            r#"{{
              "format": "kiri_graph_ir",
              "version": 2,
              "name": "rust_kv_cache_argmax",
              "inputs": [0, 1, 2],
              "outputs": [5, 6],
              "tensors": [
                {{"id": 0, "name": "q", "dtype": "f32", "shape": [1, 1, 1, {d}]}},
                {{"id": 1, "name": "k_new", "dtype": "f32", "shape": [1, 1, 1, {d}]}},
                {{"id": 2, "name": "v_new", "dtype": "f32", "shape": [1, 1, 1, {d}]}},
                {{"id": 3, "name": "k_cache", "dtype": "f32", "shape": [1, 1, {max_len}, {d}]}},
                {{"id": 4, "name": "v_cache", "dtype": "f32", "shape": [1, 1, {max_len}, {d}]}},
                {{"id": 5, "name": "attn_out", "dtype": "f32", "shape": [1, 1, 1, {d}]}},
                {{"id": 6, "name": "top_idx", "dtype": "i64", "shape": [1, 1, 1]}}
              ],
              "ops": [
                {{"op": "kv_cache_update", "inputs": [1], "outputs": [3], "attrs": {{"slot": "k0", "axis": 2, "max_len": {max_len}}}}},
                {{"op": "kv_cache_update", "inputs": [2], "outputs": [4], "attrs": {{"slot": "v0", "axis": 2, "max_len": {max_len}}}}},
                {{"op": "sdpa", "inputs": [0, 3, 4], "outputs": [5], "attrs": {{"causal": true}}}},
                {{"op": "argmax", "inputs": [5], "outputs": [6], "attrs": {{"axis": -1}}}}
              ]
            }}"#
        );

        let mut sess = KiriSession::from_bytes(graph_json.as_bytes(), &weights_bytes)
            .expect("KiriSession::from_bytes (kv_cache)");

        let q0 = rng.randn(d, 0.8);
        let k0 = rng.randn(d, 0.8);
        let v0 = rng.randn(d, 0.8);
        let q1 = rng.randn(d, 0.8);
        let k1 = rng.randn(d, 0.8);
        let v1 = rng.randn(d, 0.8);

        // Step 1
        sess.set_input_f32("q", &q0, &[1, 1, 1, d as i64]).unwrap();
        sess.set_input_f32("k_new", &k0, &[1, 1, 1, d as i64])
            .unwrap();
        sess.set_input_f32("v_new", &v0, &[1, 1, 1, d as i64])
            .unwrap();
        sess.run().unwrap();
        assert_eq!(sess.arena_stats().unwrap().run_alloc_count, 0);

        let step1_attn = sess.output_f32("attn_out").unwrap().0.to_vec();
        let (step1_idx_slice, step1_idx_shape) = sess.output_i64("top_idx").unwrap();
        assert_eq!(step1_idx_shape, vec![1, 1, 1]);
        let step1_idx = step1_idx_slice[0];
        let expected_idx = step1_attn
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as i64;
        assert_eq!(step1_idx, expected_idx);
        assert!(max_abs_diff(&step1_attn, &v0) < 1e-6);

        // Step 2 (attends to both step 1 and step 2)
        sess.set_input_f32("q", &q1, &[1, 1, 1, d as i64]).unwrap();
        sess.set_input_f32("k_new", &k1, &[1, 1, 1, d as i64])
            .unwrap();
        sess.set_input_f32("v_new", &v1, &[1, 1, 1, d as i64])
            .unwrap();
        sess.run().unwrap();
        let step2_attn = sess.output_f32("attn_out").unwrap().0.to_vec();
        assert!(
            max_abs_diff(&step2_attn, &v1) > 1e-4,
            "Step 2 must attend to cached step 1"
        );

        // Reset state in O(1) and re-run Step 1 -> bit-exact match
        sess.reset_state().unwrap();
        sess.set_input_f32("q", &q0, &[1, 1, 1, d as i64]).unwrap();
        sess.set_input_f32("k_new", &k0, &[1, 1, 1, d as i64])
            .unwrap();
        sess.set_input_f32("v_new", &v0, &[1, 1, 1, d as i64])
            .unwrap();
        sess.run().unwrap();
        let replay_attn = sess.output_f32("attn_out").unwrap().0;
        let replay_idx = sess.output_i64("top_idx").unwrap().0[0];
        assert_eq!(replay_attn, step1_attn.as_slice());
        assert_eq!(replay_idx, step1_idx);
    }

    #[test]
    fn test_v2_device_hal_stats_and_generate() {
        assert_eq!(abi_version(), 2);
        assert_eq!("auto".parse::<Device>().unwrap(), Device::Auto);
        assert_eq!("cpu".parse::<Device>().unwrap(), Device::Cpu);
        assert_eq!("cuda".parse::<Device>().unwrap(), Device::Cuda);
        assert_eq!("metal".parse::<Device>().unwrap(), Device::Metal);
        assert_eq!("webgpu".parse::<Device>().unwrap(), Device::WebGpu);
        assert!("bogus".parse::<Device>().is_err());

        let backends = available_backends();
        assert!(backends.contains(&Device::Cpu));
        assert!(!backend_device_name(Device::Cpu).is_empty());

        let v = 8usize;
        let d = 16usize;
        let gs = 16usize;
        let emb_q: Vec<u8> = (0..(v * d / 2))
            .map(|i| ((i * 29 + 3) & 0xff) as u8)
            .collect();
        let emb_s = vec![0.1f32; v];
        let lm_q: Vec<u8> = (0..(v * d / 2))
            .map(|i| ((i * 37 + 7) & 0xff) as u8)
            .collect();
        let lm_s = vec![0.1f32; v];

        let weights_bytes = build_safetensors(&[
            ("e.q", "U8", &[v, d / 2], &emb_q),
            ("e.s", "F32", &[v, 1], &f32_as_bytes(&emb_s)),
            ("l.q", "U8", &[v, d / 2], &lm_q),
            ("l.s", "F32", &[v, 1], &f32_as_bytes(&lm_s)),
        ]);

        let graph_json = format!(
            r#"{{
              "format": "kiri_graph_ir",
              "version": 2,
              "name": "rust_v2_gen",
              "inputs": [0, 1],
              "outputs": [4],
              "tensors": [
                {{"id": 0, "name": "input_ids", "dtype": "i64", "shape": [1, 1]}},
                {{"id": 1, "name": "pos_offset", "dtype": "i64", "shape": [1]}},
                {{"id": 2, "name": "h", "dtype": "f32", "shape": [1, 1, {d}]}},
                {{"id": 3, "name": "hc", "dtype": "f32", "shape": [1, 16, {d}], "sym_shape": [1, "T_kv", {d}]}},
                {{"id": 4, "name": "logits", "dtype": "f32", "shape": [1, 1, {v}]}}
              ],
              "ops": [
                {{"op": "embedding", "inputs": [0], "outputs": [2], "weights": {{"qweight": "e.q", "scales": "e.s"}}, "attrs": {{"vocab_size": {v}, "dim": {d}, "group_size": {gs}}}}},
                {{"op": "kv_cache_update", "inputs": [2], "outputs": [3], "weights": {{}}, "attrs": {{"axis": 1, "max_len": 16, "slot": "k0"}}}},
                {{"op": "w4_linear", "inputs": [2], "outputs": [4], "weights": {{"qweight": "l.q", "scales": "l.s"}}, "attrs": {{"group_size": {gs}, "symmetric": true}}}}
              ]
            }}"#
        );

        let cpu_opts = SessionOptions::default().device(Device::Cpu);
        let mut s_cpu =
            KiriSession::from_bytes_with_options(graph_json.as_bytes(), &weights_bytes, &cpu_opts)
                .expect("load cpu session");
        assert_eq!(s_cpu.backend(), Device::Cpu);
        let st_cpu = s_cpu.stats().expect("stats cpu");
        assert_eq!(st_cpu.backend, Device::Cpu);
        assert_eq!(st_cpu.run_alloc_count, 0);

        let gcfg = GenerateConfig::default()
            .pos_input(Some("pos_offset".to_string()))
            .max_new_tokens(5)
            .temperature(0.0);
        let toks_cpu = s_cpu.generate(&[1, 3], &gcfg).expect("cpu generate");
        assert_eq!(toks_cpu.len(), 5);

        let auto_opts = SessionOptions::default().device(Device::Auto);
        let mut s_auto =
            KiriSession::from_bytes_with_options(graph_json.as_bytes(), &weights_bytes, &auto_opts)
                .expect("load auto session");
        assert!(backends.contains(&s_auto.backend()));
        let toks_auto = s_auto.generate(&[1, 3], &gcfg).expect("auto generate");
        assert_eq!(toks_auto, toks_cpu);
    }

    #[test]
    fn test_direct_fused_trellis_kernels_and_graph_ir() {
        init();
        let mut rng = Rng::new(314159);
        let (m, n, k) = (4usize, 48usize, 64usize);
        let l_bits = 12usize;
        let tile_n = 32usize;
        let group_size = 32usize;
        let n_groups = k.div_ceil(group_size);
        let seed = 0x5452_454Cu32;
        let x = rng.randn(m * k, 0.7);
        let signs: Vec<i8> = (0..k)
            .map(|_| if rng.next_u32() & 1 == 0 { 1 } else { -1 })
            .collect();
        let bias = rng.randn(n, 0.15);
        let scales: Vec<f32> = (0..(n * n_groups))
            .map(|_| 0.05 + rng.next_f32() * 0.15)
            .collect();
        let x_rot = fwht_block_f32(&x, &signs, m, k, 64, false).expect("fwht_block_f32");

        for k_bits in [2usize, 3usize, 4usize] {
            let n_bytes = trellis_packed_bytes(n, k, l_bits, k_bits, tile_n);
            let mut codes: Vec<u8> = (0..n_bytes)
                .map(|_| (rng.next_u32() & 0xff) as u8)
                .collect();
            for b in &mut codes[n_bytes - 4..] {
                *b = 0;
            }

            let w_dq = trellis_dequant_rows_f32(
                &codes, &scales, 0, n, n, k, l_bits, k_bits, tile_n, group_size, 1, seed,
            )
            .expect("trellis_dequant_rows_f32");
            let mut ref_out = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = bias[c] as f64;
                    for j in 0..k {
                        acc += x_rot[r * k + j] as f64 * w_dq[c * k + j] as f64;
                    }
                    ref_out[r * n + c] = acc as f32;
                }
            }

            let y_lin = trellis_linear_f32(
                &x_rot,
                &codes,
                &scales,
                Some(&bias),
                m,
                n,
                k,
                l_bits,
                k_bits,
                tile_n,
                group_size,
                1,
                seed,
            )
            .expect("trellis_linear_f32");
            let y_fused = fwht_trellis_linear_f32(
                &x,
                &signs,
                &codes,
                &scales,
                Some(&bias),
                m,
                n,
                k,
                l_bits,
                k_bits,
                tile_n,
                group_size,
                64,
                1,
                seed,
            )
            .expect("fwht_trellis_linear_f32");
            assert!(
                max_abs_diff(&y_lin, &ref_out) < 1e-4,
                "trellis_linear_f32 k_bits={k_bits} mismatch"
            );
            assert!(
                max_abs_diff(&y_fused, &ref_out) < 1e-4,
                "fwht_trellis_linear_f32 k_bits={k_bits} mismatch"
            );

            // Graph IR session parity with zero heap allocs
            let weights_bytes = build_safetensors(&[
                ("t0.codes", "U8", &[n_bytes], &codes),
                ("t0.scales", "F32", &[n, n_groups], &f32_as_bytes(&scales)),
                ("t0.bias", "F32", &[n], &f32_as_bytes(&bias)),
                ("t0.signs", "I8", &[k], &i8_as_bytes(&signs)),
            ]);
            let graph_json = format!(
                r#"{{
                  "format": "kiri_graph_ir",
                  "version": 2,
                  "name": "rust_trellis_ir",
                  "inputs": [0],
                  "outputs": [1],
                  "tensors": [
                    {{"id": 0, "name": "x", "dtype": "f32", "shape": [{m}, {k}]}},
                    {{"id": 1, "name": "y", "dtype": "f32", "shape": [{m}, {n}]}}
                  ],
                  "ops": [
                    {{
                      "op": "trellis_linear",
                      "inputs": [0],
                      "outputs": [1],
                      "weights": {{"codes": "t0.codes", "scales": "t0.scales", "bias": "t0.bias", "fwht_signs": "t0.signs"}},
                      "attrs": {{"in_features": {k}, "out_features": {n}, "L": {l_bits}, "k_bits": {k_bits}, "tile_n": {tile_n}, "group_size": {group_size}, "codebook_mode": "ih4", "trellis_seed": {seed}, "fwht_block_size": 64}}
                    }}
                  ]
                }}"#
            );
            let mut sess = KiriSession::from_bytes(graph_json.as_bytes(), &weights_bytes)
                .expect("trellis KiriSession");
            sess.set_input_f32("x", &x, &[m as i64, k as i64]).unwrap();
            sess.run().unwrap();
            assert_eq!(sess.arena_stats().unwrap().run_alloc_count, 0);
            let (out_ir, shape_ir) = sess.output_f32("y").unwrap();
            assert_eq!(shape_ir, vec![m as i64, n as i64]);
            assert!(
                max_abs_diff(out_ir, &ref_out) < 1e-4,
                "trellis Graph IR k_bits={k_bits} mismatch"
            );
        }
    }
}
