use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

const WATCHED_CORE_FILES: &[&str] = &[
    "include/kiri_runtime.h",
    "core/kiri_common.hpp",
    "core/kiri_wasm_compat.hpp",
    "core/kiri_e8_decode.hpp",
    "core/kiri_trellis_decode.hpp",
    "core/kiri_wasm_simd.hpp",
    "core/kiri_cpu_kernels.cpp",
    "core/kiri_graph_ir.hpp",
    "core/kiri_safetensors.hpp",
    "core/kiri_session_internal.hpp",
    "core/hal/kiri_device.hpp",
    "core/graph/kiri_runtime_fusion.hpp",
    "core/kiri_graph_executor.cpp",
    "core/backends/metal/kiri_metal_backend.hpp",
    "core/backends/metal/kiri_metal_kernels_src.hpp",
    "core/backends/metal/kiri_metal_executor.mm",
];

#[derive(Debug, Default)]
struct LinuxOpenBlas {
    found: bool,
    include_dirs: Vec<PathBuf>,
    lib_dirs: Vec<PathBuf>,
    libs: Vec<String>,
    use_openblas_subdir_header: bool,
}

fn has_core_sources(root: &Path) -> bool {
    root.join("include/kiri_runtime.h").is_file()
        && root.join("core/kiri_cpu_kernels.cpp").is_file()
        && root.join("core/kiri_graph_executor.cpp").is_file()
}

fn avx2_flags(target_arch: &str, msvc: bool) -> &'static [&'static str] {
    if target_arch != "x86_64" {
        return &[];
    }
    let mode = env::var("KIRI_ENABLE_AVX2").unwrap_or_else(|_| {
        // A target requiring AVX2 alone need not support FMA or F16C.
        let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
        if ["avx2", "fma", "f16c"]
            .iter()
            .all(|flag| features.split(',').any(|f| f == *flag))
        {
            "on".into()
        } else {
            "auto".into()
        }
    });
    match (mode.trim().to_ascii_lowercase().as_str(), msvc) {
        ("" | "auto", true) => &["/DKIRI_RUNTIME_AVX2=1"],
        ("" | "auto", false) => &["-DKIRI_RUNTIME_AVX2=1"],
        ("1" | "on" | "true" | "yes", true) => &["/arch:AVX2"],
        ("1" | "on" | "true" | "yes", false) => &["-mavx2", "-mfma", "-mf16c"],
        _ => &[],
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    // Prefer repository root (../../../) when building inside the monorepo, and
    // fall back automatically to vendored sources (vendor/) for standalone .crate builds.
    let repo_candidate = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .map(Path::to_path_buf);

    let (source_root, repo_build_dir) = match repo_candidate {
        Some(ref root) if has_core_sources(root) => (root.clone(), Some(root.join("build"))),
        _ => {
            let vendor_root = manifest_dir.join("vendor");
            assert!(
                has_core_sources(&vendor_root),
                "Could not locate KIRI C++ core sources in either repo root or {}",
                vendor_root.display()
            );
            (vendor_root, None)
        }
    };

    let include_dir = source_root.join("include");
    let core_dir = source_root.join("core");

    // Watch C/C++ headers and sources for rebuild triggers
    let mut latest_src_mtime: Option<SystemTime> = None;
    for rel in WATCHED_CORE_FILES {
        let p = source_root.join(rel);
        println!("cargo:rerun-if-changed={}", p.display());
        if let Ok(meta) = std::fs::metadata(&p) {
            if let Ok(mt) = meta.modified() {
                latest_src_mtime = Some(match latest_src_mtime {
                    Some(prev) => prev.max(mt),
                    None => mt,
                });
            }
        }
    }
    println!("cargo:rerun-if-env-changed=KIRI_RUNTIME_LIB_DIR");
    println!("cargo:rerun-if-env-changed=KIRI_FORCE_BUILD_FROM_SOURCE");
    println!("cargo:rerun-if-env-changed=KIRI_ENABLE_AVX2");
    println!("cargo:rerun-if-env-changed=CXX");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let is_msvc = target_env == "msvc";
    let force_source = env::var("KIRI_FORCE_BUILD_FROM_SOURCE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let cpu_flags = avx2_flags(&target_arch, is_msvc);

    let linux_openblas = if target_os == "linux" {
        detect_linux_openblas()
    } else {
        LinuxOpenBlas::default()
    };

    let archive_name = if is_msvc {
        "kiri_runtime.lib"
    } else {
        "libkiri_runtime.a"
    };

    // 1. Check explicit env override or up-to-date prebuilt ../../../build/libkiri_runtime.a
    let prebuilt_dir = if force_source {
        None
    } else {
        env::var("KIRI_RUNTIME_LIB_DIR")
            .ok()
            .map(PathBuf::from)
            .filter(|d| d.join(archive_name).is_file())
            .or_else(|| {
                let build_dir = repo_build_dir.as_ref()?;
                let archive = build_dir.join(archive_name);
                if archive.is_file() && is_archive_fresh(&archive, latest_src_mtime) {
                    Some(build_dir.clone())
                } else {
                    None
                }
            })
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let out_archive = out_dir.join(archive_name);

    let used_prebuilt = prebuilt_dir.is_some();
    let lib_dir = if let Some(dir) = prebuilt_dir {
        // Copy static archive into OUT_DIR so the linker strictly links the static archive
        // even when build/ also contains a shared library.
        let src_archive = dir.join(archive_name);
        println!("cargo:rerun-if-changed={}", src_archive.display());
        std::fs::copy(&src_archive, &out_archive).unwrap_or_else(|e| {
            panic!(
                "Failed to copy {} to {}: {e}",
                src_archive.display(),
                out_archive.display()
            )
        });
        out_dir
    } else if is_msvc {
        compile_static_lib_msvc(&include_dir, &core_dir, &out_dir, cpu_flags);
        out_dir
    } else {
        // 2. Compile C++20 sources directly into OUT_DIR/libkiri_runtime.a
        compile_static_lib_unix(
            &include_dir,
            &core_dir,
            &out_dir,
            &target_os,
            cpu_flags,
            &linux_openblas,
        );
        out_dir
    };

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=kiri_runtime");

    // Link C++ standard library, threading libs, and platform BLAS-3 (Accelerate / OpenBLAS)
    match target_os.as_str() {
        "macos" | "ios" => {
            println!("cargo:rustc-link-lib=framework=Accelerate");
            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=Foundation");
            println!("cargo:rustc-link-lib=dylib=c++");
            if used_prebuilt && target_os == "macos" {
                if let Some(rt_dir) = find_macos_clang_rt_dir(&find_cxx()) {
                    println!("cargo:rustc-link-search=native={}", rt_dir.display());
                    println!("cargo:rustc-link-lib=static=clang_rt.osx");
                }
            }
        }
        "linux" | "android" => {
            if linux_openblas.found {
                for dir in &linux_openblas.lib_dirs {
                    println!("cargo:rustc-link-search=native={}", dir.display());
                }
                for lib in &linux_openblas.libs {
                    println!("cargo:rustc-link-lib=dylib={lib}");
                }
            }
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=pthread");
            println!("cargo:rustc-link-lib=dylib=m");
        }
        "freebsd" => {
            println!("cargo:rustc-link-lib=dylib=c++");
            println!("cargo:rustc-link-lib=dylib=pthread");
        }
        _ => {}
    }
}

fn is_archive_fresh(archive: &Path, latest_src: Option<SystemTime>) -> bool {
    let Some(src_mt) = latest_src else {
        return true;
    };
    let Ok(meta) = std::fs::metadata(archive) else {
        return false;
    };
    let Ok(arch_mt) = meta.modified() else {
        return false;
    };
    arch_mt >= src_mt
}

fn detect_linux_openblas() -> LinuxOpenBlas {
    let mut cfg = LinuxOpenBlas::default();

    // 1. Try pkg-config first
    let pc_cflags = Command::new("pkg-config")
        .args(["--cflags", "openblas"])
        .output()
        .ok()
        .filter(|o| o.status.success());
    let pc_libs = Command::new("pkg-config")
        .args(["--libs", "openblas"])
        .output()
        .ok()
        .filter(|o| o.status.success());

    if let (Some(cf), Some(lb)) = (pc_cflags, pc_libs) {
        for tok in String::from_utf8_lossy(&cf.stdout).split_whitespace() {
            if let Some(inc) = tok.strip_prefix("-I") {
                cfg.include_dirs.push(PathBuf::from(inc));
            }
        }
        for tok in String::from_utf8_lossy(&lb.stdout).split_whitespace() {
            if let Some(dir) = tok.strip_prefix("-L") {
                cfg.lib_dirs.push(PathBuf::from(dir));
            } else if let Some(lib) = tok.strip_prefix("-l") {
                cfg.libs.push(lib.to_string());
            }
        }
        if cfg.libs.is_empty() {
            cfg.libs.push("openblas".to_string());
        }
        // Verify cblas.h is reachable in pkg-config include dirs or system include dirs
        let mut search_incs = cfg.include_dirs.clone();
        search_incs.extend([
            PathBuf::from("/usr/include"),
            PathBuf::from("/usr/local/include"),
            PathBuf::from("/usr/include/x86_64-linux-gnu"),
            PathBuf::from("/usr/include/aarch64-linux-gnu"),
        ]);
        for dir in &search_incs {
            if dir.join("cblas.h").is_file() {
                cfg.found = true;
                cfg.use_openblas_subdir_header = false;
                return cfg;
            }
            if dir.join("openblas/cblas.h").is_file() {
                cfg.found = true;
                cfg.use_openblas_subdir_header = true;
                return cfg;
            }
        }
    }

    // 2. Fallback: probe standard Linux include & library paths for OpenBLAS
    let inc_candidates = [
        "/usr/include",
        "/usr/local/include",
        "/usr/include/x86_64-linux-gnu",
        "/usr/include/aarch64-linux-gnu",
        "/usr/include/openblas",
    ];
    let lib_candidates = [
        "/usr/lib",
        "/usr/local/lib",
        "/usr/lib64",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
    ];

    let mut found_inc: Option<(PathBuf, bool)> = None;
    for dir in inc_candidates {
        let p = PathBuf::from(dir);
        if p.join("cblas.h").is_file() {
            found_inc = Some((p, false));
            break;
        }
        if p.join("openblas/cblas.h").is_file() {
            found_inc = Some((p, true));
            break;
        }
    }

    let mut found_lib_dir: Option<PathBuf> = None;
    for dir in lib_candidates {
        let p = PathBuf::from(dir);
        if p.join("libopenblas.so").is_file()
            || p.join("libopenblas.so.0").is_file()
            || p.join("libopenblas.a").is_file()
        {
            found_lib_dir = Some(p);
            break;
        }
    }

    if let (Some((inc, subdir)), Some(ldir)) = (found_inc, found_lib_dir) {
        cfg.found = true;
        cfg.include_dirs.push(inc);
        cfg.lib_dirs.push(ldir);
        cfg.libs.push("openblas".to_string());
        cfg.use_openblas_subdir_header = subdir;
    }

    cfg
}

fn find_macos_clang_rt_dir(cxx: &str) -> Option<PathBuf> {
    for cand in [cxx, "clang", "/usr/bin/clang"] {
        let Ok(out) = Command::new(cand).arg("-print-resource-dir").output() else {
            continue;
        };
        if !out.status.success() {
            continue;
        }
        let res_dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if res_dir.is_empty() {
            continue;
        }
        let darwin_dir = PathBuf::from(res_dir).join("lib/darwin");
        if darwin_dir.join("libclang_rt.osx.a").is_file() {
            return Some(darwin_dir);
        }
    }
    None
}

fn find_cxx() -> String {
    if let Ok(cxx) = env::var("CXX") {
        if !cxx.is_empty() {
            return cxx;
        }
    }
    for cand in ["clang++", "c++", "g++"] {
        if Command::new(cand)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return cand.to_string();
        }
    }
    panic!("No C++20 compiler found (tried $CXX, clang++, c++, g++)");
}

fn compile_static_lib_msvc(
    include_dir: &Path,
    core_dir: &Path,
    out_dir: &Path,
    cpu_flags: &[&str],
) {
    let sources = [
        core_dir.join("kiri_cpu_kernels.cpp"),
        core_dir.join("kiri_graph_executor.cpp"),
    ];
    for src in &sources {
        assert!(
            src.is_file(),
            "Missing required KIRI C++ core source: {}",
            src.display()
        );
    }

    let cl = env::var("CXX").unwrap_or_else(|_| "cl.exe".to_string());
    let mut objs = Vec::with_capacity(sources.len());

    for src in &sources {
        let stem = src.file_stem().unwrap().to_string_lossy();
        let obj = out_dir.join(format!("{stem}.obj"));

        let mut cmd = Command::new(&cl);
        cmd.arg("/nologo")
            .arg("/std:c++20")
            .arg("/O2")
            .arg("/EHsc")
            .arg("/MD")
            .arg(format!("/I{}", include_dir.display()))
            .arg(format!("/I{}", core_dir.display()));

        cmd.args(cpu_flags);

        cmd.arg("/c").arg(src).arg(format!("/Fo{}", obj.display()));

        let status = cmd
            .status()
            .unwrap_or_else(|e| panic!("Failed to spawn {}: {e}", cl));
        assert!(
            status.success(),
            "MSVC C++ compilation failed for {} with status {}",
            src.display(),
            status
        );
        objs.push(obj);
    }

    let archive = out_dir.join("kiri_runtime.lib");
    let _ = std::fs::remove_file(&archive);
    let mut lib = Command::new("lib.exe");
    lib.arg("/nologo")
        .arg(format!("/OUT:{}", archive.display()));
    for obj in &objs {
        lib.arg(obj);
    }
    let status = lib.status().expect("Failed to invoke `lib.exe`");
    assert!(
        status.success(),
        "Failed to archive {} (status {})",
        archive.display(),
        status
    );
}

fn compile_static_lib_unix(
    include_dir: &Path,
    core_dir: &Path,
    out_dir: &Path,
    target_os: &str,
    cpu_flags: &[&str],
    linux_openblas: &LinuxOpenBlas,
) {
    let mut sources = vec![
        core_dir.join("kiri_cpu_kernels.cpp"),
        core_dir.join("kiri_graph_executor.cpp"),
    ];
    let use_metal = (target_os == "macos" || target_os == "ios")
        && core_dir
            .join("backends/metal/kiri_metal_executor.mm")
            .is_file();
    if use_metal {
        sources.push(core_dir.join("backends/metal/kiri_metal_executor.mm"));
    }
    for src in &sources {
        assert!(
            src.is_file(),
            "Missing required KIRI C++ core source: {}",
            src.display()
        );
    }

    let cxx = find_cxx();
    let mut objs = Vec::with_capacity(sources.len());

    for src in &sources {
        let stem = src.file_stem().unwrap().to_string_lossy();
        let obj = out_dir.join(format!("{stem}.o"));

        let mut cmd = Command::new(&cxx);
        if src.extension().and_then(|e| e.to_str()) == Some("mm") {
            cmd.arg("-x").arg("objective-c++").arg("-fobjc-arc");
        }
        cmd.arg("-std=c++20")
            .arg("-O3")
            .arg("-fno-math-errno")
            .arg("-fPIC")
            .arg(format!("-I{}", include_dir.display()))
            .arg(format!("-I{}", core_dir.display()));

        cmd.args(cpu_flags);
        if target_os == "macos" || target_os == "ios" {
            cmd.arg("-DKIRI_USE_ACCELERATE=1")
                .arg("-DACCELERATE_NEW_LAPACK=1")
                // Disable SME streaming codegen for Rust static builds because rustc links
                // with -nodefaultlibs and LLVM 21+ emits ___arm_sc_* helpers absent from
                // libclang_rt.osx.a (Accelerate already provides AMX/SME BLAS-3 on macOS).
                .arg("-DKIRI_DISABLE_ARM_SME=1");
            if use_metal {
                cmd.arg("-DKIRI_WITH_METAL_EXECUTOR=1");
            }
        }
        if target_os == "linux" {
            cmd.arg("-pthread");
            if linux_openblas.found {
                cmd.arg("-DKIRI_USE_CBLAS=1");
                if linux_openblas.use_openblas_subdir_header {
                    cmd.arg("-DKIRI_CBLAS_OPENBLAS_HEADER=1");
                }
                for inc in &linux_openblas.include_dirs {
                    cmd.arg(format!("-I{}", inc.display()));
                }
            }
        }

        cmd.arg("-c").arg(src).arg("-o").arg(&obj);

        let status = cmd
            .status()
            .unwrap_or_else(|e| panic!("Failed to spawn {}: {e}", cxx));
        assert!(
            status.success(),
            "C++ compilation failed for {} with status {}",
            src.display(),
            status
        );
        objs.push(obj);
    }

    let archive = out_dir.join("libkiri_runtime.a");
    let _ = std::fs::remove_file(&archive);
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&archive);
    for obj in &objs {
        ar.arg(obj);
    }
    let status = ar.status().expect("Failed to invoke `ar`");
    assert!(
        status.success(),
        "Failed to archive {} (status {})",
        archive.display(),
        status
    );
}
