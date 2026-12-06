//! Native Linux Vane Client entrypoint.
//!
//! Targets 100% native Linux execution (Vulkan + Wayland/X11 + `landlock` / `seccompiler`
//! worker isolation). Never targets Wine or Proton compatibility layers.

mod hdr_linux;

use tracing::info;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();

    #[cfg(target_os = "linux")]
    {
        if args.iter().any(|arg| arg == vane_sandbox::WORKER_MODE_FLAG) {
            vane_sandbox::linux::run_linux_worker_from_args(&args)?;
            return Ok(());
        }
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init()
        .map_err(|err| anyhow::anyhow!("failed to initialize tracing subscriber: {err}"))?;

    let hdr_probe = hdr_linux::probe_linux_hdr_display(true);
    info!(
        platform = vane_branding::PLATFORM_NAME,
        origin = vane_branding::CANONICAL_ORIGIN,
        target = "linux-native",
        sandbox = "memfd+landlock+seccompiler-tsync",
        hdr_mode = hdr_linux::format_hdr_summary(&hdr_probe),
        hdr_wsi = hdr_probe.hdr_wsi_requested,
        wayland = hdr_probe.wayland_session,
        gpu = hdr_probe.gpu_adapter_name.as_deref().unwrap_or("none"),
        version = env!("CARGO_PKG_VERSION"),
        "Vane Client (Linux Native) initialized"
    );

    if args.iter().any(|arg| arg == "--version-check") {
        return Ok(());
    }

    let cfg = vane_client_app::parse_client_cli_args(&args);
    vane_client_app::run_vane_client(cfg)?;

    Ok(())
}
