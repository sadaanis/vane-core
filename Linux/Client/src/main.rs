//! Native Linux Vane Client entrypoint.
//!
//! Targets 100% native Linux execution (Vulkan + Wayland/X11 + `landlock` / `seccompiler`
//! worker isolation). Never targets Wine or Proton compatibility layers.

use tracing::info;

fn main() -> anyhow::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let args: Vec<String> = std::env::args().collect();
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

    info!(
        platform = vane_branding::PLATFORM_NAME,
        origin = vane_branding::CANONICAL_ORIGIN,
        target = "linux-native",
        sandbox = "memfd+landlock+seccompiler-tsync",
        version = env!("CARGO_PKG_VERSION"),
        "Vane Client (Linux Native) initialized"
    );

    Ok(())
}
