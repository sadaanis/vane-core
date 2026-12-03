//! Native Windows Vane Client entrypoint.
//!
//! Targets native Windows execution (DX12/Vulkan swapchain, Windows HDR headroom hooks,
//! `StrictLpac` `AppContainer` worker isolation, Velopack delta updates).

use tracing::info;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();

    #[cfg(target_os = "windows")]
    {
        if args.iter().any(|arg| arg == vane_sandbox::WORKER_MODE_FLAG) {
            vane_sandbox::windows::run_windows_worker_from_args(&args)?;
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
        target = "windows-native",
        sandbox = "strict-lpac+job-object",
        version = env!("CARGO_PKG_VERSION"),
        "Vane Client (Windows Native) initialized"
    );

    if args.iter().any(|arg| arg == "--version-check") {
        return Ok(());
    }

    let cfg = vane_client_app::parse_client_cli_args(&args);
    vane_client_app::run_vane_client(cfg)?;

    Ok(())
}
