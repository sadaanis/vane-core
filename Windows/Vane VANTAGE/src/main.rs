//! Native Windows Vane VANTAGE Studio IDE entrypoint.
//!
//! Displayed as **VANTAGE** (*Vane Authoritative Native Transport & Asset Graphics Engine*);
//! official product title: **Vane VANTAGE**.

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
        studio = vane_branding::STUDIO_OFFICIAL_NAME,
        display = vane_branding::STUDIO_DISPLAY_NAME,
        acronym = vane_branding::STUDIO_ACRONYM,
        target = "windows-native-studio",
        version = env!("CARGO_PKG_VERSION"),
        "Vane VANTAGE (Windows Native) initialized"
    );

    Ok(())
}
