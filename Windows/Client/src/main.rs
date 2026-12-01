//! Native Windows Vane Client entrypoint.
//!
//! Targets native Windows execution (DX12/Vulkan swapchain, Windows HDR headroom hooks,
//! AppContainer/LPAC worker isolation, Velopack delta updates).

use tracing::info;

fn main() -> anyhow::Result<()> {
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
        version = env!("CARGO_PKG_VERSION"),
        "Vane Client (Windows Native) initialized"
    );

    Ok(())
}
