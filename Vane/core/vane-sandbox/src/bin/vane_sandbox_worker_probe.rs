//! Minimal Worker executable binary used by `vane-sandbox` automated integration and red-team
//! escape tests (`CARGO_BIN_EXE_vane_sandbox_worker_probe`).

fn main() {
    let args: Vec<String> = std::env::args().collect();

    #[cfg(target_os = "linux")]
    let res = vane_sandbox::linux::run_linux_worker_from_args(&args);

    #[cfg(target_os = "windows")]
    let res = vane_sandbox::windows::run_windows_worker_from_args(&args);

    if let Err(err) = res {
        eprintln!("vane_sandbox_worker_probe error: {err}");
        std::process::exit(1);
    }
}
