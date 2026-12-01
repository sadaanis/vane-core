//! Native Windows Vane Dedicated Server entrypoint.
//!
//! Runs as an unprivileged interactive executable or Windows Service with outer Supervisor
//! and AppContainer/LPAC + Job Object isolated Worker.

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
        relay = vane_branding::CANONICAL_RELAY_HOST,
        target = "windows-native-server",
        version = env!("CARGO_PKG_VERSION"),
        "Vane Dedicated Server (Windows Native) initialized"
    );

    Ok(())
}
