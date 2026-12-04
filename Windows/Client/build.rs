//! Stages Valve Steam Audio's shared library (`phonon.dll` / `libphonon.so`) alongside the
//! compiled client binary and configures `$ORIGIN` `rpath` when built on Linux targets so direct
//! execution requires zero `PATH` / `LD_LIBRARY_PATH` overrides.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo::rerun-if-env-changed=STEAMAUDIO_LIB_DIR");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!("cargo::rustc-link-arg=-Wl,-rpath,$ORIGIN");
    }

    let lib_name = match target_os.as_str() {
        "linux" => "libphonon.so",
        "windows" => "phonon.dll",
        "macos" => "libphonon.dylib",
        _ => return,
    };

    let Ok(out_dir) = env::var("OUT_DIR") else {
        return;
    };
    let out_path = PathBuf::from(out_dir);
    let Some(build_dir) = out_path.parent().and_then(Path::parent) else {
        return;
    };
    let Some(profile_dir) = build_dir.parent() else {
        return;
    };

    let src = find_phonon_lib(build_dir, lib_name);
    if let Some(src_path) = src {
        let dest = profile_dir.join(lib_name);
        println!("cargo::rerun-if-changed={}", src_path.display());
        println!("cargo::rerun-if-changed={}", dest.display());
        let needs_copy = match (fs::metadata(&src_path), fs::metadata(&dest)) {
            (Ok(s), Ok(d)) => s.len() != d.len(),
            (Ok(_), Err(_)) => true,
            _ => false,
        };
        if needs_copy {
            let _ = fs::copy(&src_path, &dest);
        }
    } else {
        // `audionimbus-sys` may still be downloading/extracting in parallel on a cold build;
        // force a rerun on the next build invocation so `phonon.dll` / `libphonon.so` is staged.
        println!("cargo::rerun-if-changed=RERUN_FOR_PHONON");
    }
}

fn find_phonon_lib(build_dir: &Path, lib_name: &str) -> Option<PathBuf> {
    if let Ok(manual_dir) = env::var("STEAMAUDIO_LIB_DIR") {
        let candidate = Path::new(&manual_dir).join(lib_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let entries = fs::read_dir(build_dir).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().starts_with("audionimbus-sys-") {
            let candidate = entry.path().join("out").join("lib").join(lib_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}
