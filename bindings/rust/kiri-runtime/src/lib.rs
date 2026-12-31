//! Safe, ergonomic Rust API for KIRI Runtime (`libkiri_runtime`).
//!
//! Provides two layers over the zero-dependency C++20 SIMD core:
//! 1. **Static-Arena Graph IR Session** (`KiriSession`):
//!    - Zero-copy mmap `model.safetensors` loading (`KiriSession::load`) or in-memory (`KiriSession::from_bytes`)
//!    - Exact static activation arena planning with ZERO heap allocations during `run()`
//!    - Borrow-checked zero-copy output slice access (`output_f32`)
//! 2. **Direct Fused Kernel Helpers**:
//!    - `e8_linear_f32`, `fwht_block_f32`, `fwht_e8_linear_f32`, `w4_linear_f32`, `set_num_threads`

use std::ffi::{c_int, c_void, CStr, CString};
use std::fmt;
use std::path::Path;
use std::ptr;

pub use kiri_runtime_sys as sys;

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
            if !s.is_null() {
                let err_ptr = unsafe { sys::kiri_session_last_error(s) };
                if !err_ptr.is_null() {
                    if let Ok(detail) = unsafe { CStr::from_ptr(err_ptr) }.to_str() {
                        if !detail.is_empty() {
                            msg = detail.to_string();
                        }
                    }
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

impl From<sys::KiriArenaStats> for ArenaStats {
    fn from(s: sys::KiriArenaStats) -> Self {
        Self {
            arena_bytes: s.arena_bytes,
            naive_bytes: s.naive_bytes,
            weight_mmap_bytes: s.weight_mmap_bytes,
            num_ops: s.num_ops,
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

impl KiriSession {
    /// Load a KIRI Graph IR model from disk (`kiri_graph.json` + zero-copy mmap `model.safetensors`).
    pub fn load(
        graph_path: impl AsRef<Path>,
        weights_path: impl AsRef<Path>,
    ) -> Result<Self, KiriError> {
        let g = path_to_cstring(graph_path.as_ref(), "graph_path")?;
        let w = path_to_cstring(weights_path.as_ref(), "weights_path")?;
        let raw = unsafe { sys::kiri_session_load(g.as_ptr(), w.as_ptr()) };
        if raw.is_null() {
            return Err(KiriError::new(
                sys::KiriStatus::ErrIo as i32,
                format!(
                    "kiri_session_load failed for graph='{}', weights='{}'",
                    graph_path.as_ref().display(),
                    weights_path.as_ref().display()
                ),
            ));
        }
        Ok(Self { raw })
    }

    /// Load a KIRI Graph IR model from in-memory JSON and safetensors buffers.
    ///
    /// Copies the weights internally (`copy_weights = 1`) so the returned `KiriSession`
    /// has no lifetime dependency on caller buffers.
    pub fn from_bytes(graph_json: &[u8], weights_bytes: &[u8]) -> Result<Self, KiriError> {
        let raw = unsafe {
            sys::kiri_session_load_memory(
                graph_json.as_ptr(),
                graph_json.len(),
                weights_bytes.as_ptr(),
                weights_bytes.len(),
                1,
            )
        };
        if raw.is_null() {
            return Err(KiriError::new(
                sys::KiriStatus::ErrParse as i32,
                "kiri_session_load_memory failed to load graph or weights",
            ));
        }
        Ok(Self { raw })
    }

    /// Number of declared graph input tensors.
    pub fn num_inputs(&self) -> usize {
        unsafe { sys::kiri_session_num_inputs(self.raw).max(0) as usize }
    }

    /// Number of declared graph output tensors.
    pub fn num_outputs(&self) -> usize {
        unsafe { sys::kiri_session_num_outputs(self.raw).max(0) as usize }
    }

    /// List all graph input tensor names.
    pub fn input_names(&self) -> Vec<String> {
        (0..self.num_inputs())
            .filter_map(|i| {
                let p = unsafe { sys::kiri_session_input_name(self.raw, i as c_int) };
                if p.is_null() {
                    None
                } else {
                    Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
                }
            })
            .collect()
    }

    /// List all graph output tensor names.
    pub fn output_names(&self) -> Vec<String> {
        (0..self.num_outputs())
            .filter_map(|i| {
                let p = unsafe { sys::kiri_session_output_name(self.raw, i as c_int) };
                if p.is_null() {
                    None
                } else {
                    Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
                }
            })
            .collect()
    }

    /// Copy caller FP32 input data into the pre-allocated static arena input slot.
    ///
    /// Pass an empty `shape` slice (`&[]`) to validate against the static shape in `kiri_graph.json`,
    /// or provide an explicit runtime shape (e.g. `&[seq_len, dim]`) for graphs with dynamic
    /// symbolic dimensions (`sym_shape` bounded by `max_dims`). Dynamic sequence lengths can vary
    /// freely across calls on the same loaded session with zero arena reallocations.
    pub fn set_input_f32(
        &mut self,
        name: &str,
        slice: &[f32],
        shape: &[i64],
    ) -> Result<(), KiriError> {
        if !shape.is_empty() {
            let expected = shape
                .iter()
                .try_fold(1usize, |acc, &d| {
                    usize::try_from(d).ok().and_then(|u| acc.checked_mul(u))
                })
                .ok_or_else(|| {
                    KiriError::new(
                        sys::KiriStatus::ErrShape as i32,
                        format!("invalid shape {:?} for input '{}'", shape, name),
                    )
                })?;
            if expected != slice.len() {
                return Err(KiriError::new(
                    sys::KiriStatus::ErrShape as i32,
                    format!(
                        "input '{}' slice len {} does not match shape {:?} ({} elements)",
                        name,
                        slice.len(),
                        shape,
                        expected
                    ),
                ));
            }
        }

        let cname = to_cstring(name, "input name")?;
        let (shape_ptr, ndim) = if shape.is_empty() {
            (ptr::null(), 0)
        } else {
            (shape.as_ptr(), shape.len() as c_int)
        };
        let rc = unsafe {
            sys::kiri_session_set_input_f32(
                self.raw,
                cname.as_ptr(),
                slice.as_ptr(),
                shape_ptr,
                ndim,
            )
        };
        if rc != 0 {
            return Err(KiriError::from_status(
                rc,
                &format!("set_input_f32('{name}')"),
                Some(self.raw),
            ));
        }
        Ok(())
    }

    /// Copy caller FP16 (IEEE-754 `u16` bit patterns) input data into the static arena input slot.
    ///
    /// Supports both static shapes (`shape = &[]`) and dynamic runtime shapes bounded by `max_dims`.
    pub fn set_input_f16(
        &mut self,
        name: &str,
        slice: &[u16],
        shape: &[i64],
    ) -> Result<(), KiriError> {
        if !shape.is_empty() {
            let expected = shape
                .iter()
                .try_fold(1usize, |acc, &d| {
                    usize::try_from(d).ok().and_then(|u| acc.checked_mul(u))
                })
                .ok_or_else(|| {
                    KiriError::new(
                        sys::KiriStatus::ErrShape as i32,
                        format!("invalid shape {:?} for input '{}'", shape, name),
                    )
                })?;
            if expected != slice.len() {
                return Err(KiriError::new(
                    sys::KiriStatus::ErrShape as i32,
                    format!(
                        "input '{}' slice len {} does not match shape {:?} ({} elements)",
                        name,
                        slice.len(),
                        shape,
                        expected
                    ),
                ));
            }
        }

        let cname = to_cstring(name, "input name")?;
        let (shape_ptr, ndim) = if shape.is_empty() {
            (ptr::null(), 0)
        } else {
            (shape.as_ptr(), shape.len() as c_int)
        };
        let rc = unsafe {
            sys::kiri_session_set_input_f16(
                self.raw,
                cname.as_ptr(),
                slice.as_ptr(),
                shape_ptr,
                ndim,
            )
        };
        if rc != 0 {
            return Err(KiriError::from_status(
                rc,
                &format!("set_input_f16('{name}')"),
                Some(self.raw),
            ));
        }
        Ok(())
    }

    /// Copy caller I64 input data into the pre-allocated static arena input slot.
    pub fn set_input_i64(
        &mut self,
        name: &str,
        slice: &[i64],
        shape: &[i64],
    ) -> Result<(), KiriError> {
        if !shape.is_empty() {
            let expected = shape
                .iter()
                .try_fold(1usize, |acc, &d| {
                    usize::try_from(d).ok().and_then(|u| acc.checked_mul(u))
                })
                .ok_or_else(|| {
                    KiriError::new(
                        sys::KiriStatus::ErrShape as i32,
                        format!("invalid shape {:?} for input '{}'", shape, name),
                    )
                })?;
            if expected != slice.len() {
                return Err(KiriError::new(
                    sys::KiriStatus::ErrShape as i32,
                    format!(
                        "input '{}' slice len {} does not match shape {:?}",
                        name,
                        slice.len(),
                        shape
                    ),
                ));
            }
        }

        let cname = to_cstring(name, "input name")?;
        let (shape_ptr, ndim) = if shape.is_empty() {
            (ptr::null(), 0)
        } else {
            (shape.as_ptr(), shape.len() as c_int)
        };
        let rc = unsafe {
            sys::kiri_session_set_input_i64(
                self.raw,
                cname.as_ptr(),
                slice.as_ptr(),
                shape_ptr,
                ndim,
            )
        };
        if rc != 0 {
            return Err(KiriError::from_status(
                rc,
                &format!("set_input_i64('{name}')"),
                Some(self.raw),
            ));
        }
        Ok(())
    }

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

    /// Reset all persistent stateful KV/streaming cache positions to 0 in O(1) without reallocating.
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

    /// Bind one or more dynamic-shape FP32 inputs and execute the graph inside the static arena
    /// with zero heap reallocations.
    ///
    /// Each `(name, data, shape)` tuple updates the input's active runtime shape (bounded by
    /// `max_dims` in `kiri_graph.json`) before running the graph.
    pub fn run_with_dynamic_shapes<'a, I>(&mut self, inputs: I) -> Result<(), KiriError>
    where
        I: IntoIterator<Item = (&'a str, &'a [f32], &'a [i64])>,
    {
        for (name, data, shape) in inputs {
            self.set_input_f32(name, data, shape)?;
        }
        self.run()
    }

    /// Obtain a zero-copy borrowed read-only slice pointing directly into the static arena output slot,
    /// along with its active runtime shape (reflecting any dynamic input dimensions).
    ///
    /// Rust's borrow checker ensures this slice cannot outlive the next `run(&mut self)` or `drop`.
    pub fn output_f32(&self, name: &str) -> Result<(&[f32], Vec<i64>), KiriError> {
        let cname = to_cstring(name, "output name")?;
        let mut out_ptr: *const f32 = ptr::null();
        let mut shape_buf = [0i64; sys::KIRI_MAX_RANK];
        let mut ndim: c_int = 0;

        let rc = unsafe {
            sys::kiri_session_get_output_f32(
                self.raw,
                cname.as_ptr(),
                &mut out_ptr,
                shape_buf.as_mut_ptr(),
                &mut ndim,
            )
        };
        if rc != 0 {
            return Err(KiriError::from_status(
                rc,
                &format!("output_f32('{name}')"),
                Some(self.raw),
            ));
        }
        let rank = (ndim.max(0) as usize).min(sys::KIRI_MAX_RANK);
        let shape = shape_buf[..rank].to_vec();
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| {
                usize::try_from(d).ok().and_then(|u| acc.checked_mul(u))
            })
            .ok_or_else(|| {
                KiriError::new(
                    sys::KiriStatus::ErrShape as i32,
                    format!("invalid output shape {:?} for '{name}'", shape),
                )
            })?;

        let slice = if numel == 0 {
            &[][..]
        } else {
            if out_ptr.is_null() {
                return Err(KiriError::new(
                    sys::KiriStatus::ErrInvalidArg as i32,
                    format!("output_f32('{name}') returned null pointer"),
                ));
            }
            unsafe { std::slice::from_raw_parts(out_ptr, numel) }
        };
        Ok((slice, shape))
    }

    /// Obtain a zero-copy borrowed read-only FP16 (`u16` bit patterns) slice pointing directly
    /// into the static arena output slot, along with its active runtime shape.
    pub fn output_f16(&self, name: &str) -> Result<(&[u16], Vec<i64>), KiriError> {
        let cname = to_cstring(name, "output name")?;
        let mut out_ptr: *const u16 = ptr::null();
        let mut shape_buf = [0i64; sys::KIRI_MAX_RANK];
        let mut ndim: c_int = 0;

        let rc = unsafe {
            sys::kiri_session_get_output_f16(
                self.raw,
                cname.as_ptr(),
                &mut out_ptr,
                shape_buf.as_mut_ptr(),
                &mut ndim,
            )
        };
        if rc != 0 {
            return Err(KiriError::from_status(
                rc,
                &format!("output_f16('{name}')"),
                Some(self.raw),
            ));
        }
        let rank = (ndim.max(0) as usize).min(sys::KIRI_MAX_RANK);
        let shape = shape_buf[..rank].to_vec();
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| {
                usize::try_from(d).ok().and_then(|u| acc.checked_mul(u))
            })
            .ok_or_else(|| {
                KiriError::new(
                    sys::KiriStatus::ErrShape as i32,
                    format!("invalid output shape {:?} for '{name}'", shape),
                )
            })?;

        let slice = if numel == 0 {
            &[][..]
        } else {
            if out_ptr.is_null() {
                return Err(KiriError::new(
                    sys::KiriStatus::ErrInvalidArg as i32,
                    format!("output_f16('{name}') returned null pointer"),
                ));
            }
            unsafe { std::slice::from_raw_parts(out_ptr, numel) }
        };
        Ok((slice, shape))
    }

    /// Obtain a zero-copy borrowed read-only I64 slice pointing directly into the static arena
    /// output slot (e.g., from `argmax`), along with its active runtime shape.
    pub fn output_i64(&self, name: &str) -> Result<(&[i64], Vec<i64>), KiriError> {
        let cname = to_cstring(name, "output name")?;
        let mut out_ptr: *const i64 = ptr::null();
        let mut shape_buf = [0i64; sys::KIRI_MAX_RANK];
        let mut ndim: c_int = 0;

        let rc = unsafe {
            sys::kiri_session_get_output_i64(
                self.raw,
                cname.as_ptr(),
                &mut out_ptr,
                shape_buf.as_mut_ptr(),
                &mut ndim,
            )
        };
        if rc != 0 {
            return Err(KiriError::from_status(
                rc,
                &format!("output_i64('{name}')"),
                Some(self.raw),
            ));
        }
        let rank = (ndim.max(0) as usize).min(sys::KIRI_MAX_RANK);
        let shape = shape_buf[..rank].to_vec();
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| {
                usize::try_from(d).ok().and_then(|u| acc.checked_mul(u))
            })
            .ok_or_else(|| {
                KiriError::new(
                    sys::KiriStatus::ErrShape as i32,
                    format!("invalid output shape {:?} for '{name}'", shape),
                )
            })?;

        let slice = if numel == 0 {
            &[][..]
        } else {
            if out_ptr.is_null() {
                return Err(KiriError::new(
                    sys::KiriStatus::ErrInvalidArg as i32,
                    format!("output_i64('{name}') returned null pointer"),
                ));
            }
            unsafe { std::slice::from_raw_parts(out_ptr, numel) }
        };
        Ok((slice, shape))
    }

    /// Retrieve static arena memory planning and execution statistics.
    pub fn arena_stats(&self) -> Result<ArenaStats, KiriError> {
        let mut raw_stats = sys::KiriArenaStats::default();
        let rc = unsafe { sys::kiri_session_arena_stats(self.raw, &mut raw_stats) };
        if rc != 0 {
            return Err(KiriError::from_status(rc, "arena_stats", Some(self.raw)));
        }
        Ok(ArenaStats::from(raw_stats))
    }
}

// =========================================================================
// Safe Direct Fused Kernel Helpers (FP32)
// =========================================================================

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
    if x.len() < m * k {
        return Err(KiriError::new(
            -5,
            "e8_linear_f32: x slice smaller than M*K",
        ));
    }
    let blocks = k.div_ceil(8);
    let row_bytes = (blocks * 4 * (k_level.max(0) as usize)).div_ceil(8);
    if codes.len() < n * row_bytes {
        return Err(KiriError::new(
            -5,
            "e8_linear_f32: codes slice smaller than N*row_bytes",
        ));
    }
    let eff_gb = if group_blocks == 0 {
        blocks
    } else {
        group_blocks.min(blocks)
    };
    let n_groups = blocks.div_ceil(eff_gb.max(1));
    if scales.len() < n * n_groups {
        return Err(KiriError::new(
            -5,
            "e8_linear_f32: scales slice smaller than N*n_groups",
        ));
    }
    if let Some(b) = bias {
        if b.len() < n {
            return Err(KiriError::new(
                -5,
                "e8_linear_f32: bias slice smaller than N",
            ));
        }
    }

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
    if x.len() < m * k {
        return Err(KiriError::new(
            -5,
            "fwht_block_f32: x slice smaller than M*K",
        ));
    }
    if signs.len() < k {
        return Err(KiriError::new(
            -5,
            "fwht_block_f32: signs slice smaller than K",
        ));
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
    if x.len() < m * k || signs.len() < k {
        return Err(KiriError::new(
            -5,
            "fwht_e8_linear_f32: invalid x or signs length",
        ));
    }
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
              "version": 1,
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
              "version": 1,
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
              "version": 1,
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
}
