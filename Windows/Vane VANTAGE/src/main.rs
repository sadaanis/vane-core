//! Native Windows Vane VANTAGE Studio IDE entrypoint.
//!
//! Displayed as **VANTAGE** (*Vane Authoritative Native Transport & Asset Graphics Engine*);
//! official product title: **Vane VANTAGE**.

mod profilers_windows;

use tracing::info;
use vane_studio_app::{parse_studio_cli_args, run_vane_studio};

fn main() -> anyhow::Result<()> {
    #[cfg(target_os = "windows")]
    velopack::VelopackApp::build().run();

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .try_init()
        .map_err(|err| anyhow::anyhow!("failed to initialize tracing subscriber: {err}"))?;

    let tools = profilers_windows::probe_windows_studio_tools();
    let mcp_tool_count = vane_mcp::VaneMcpDispatcher::tool_catalog().len();
    let gi_baker_ready = vane_gi_baker::validate_gi_baker_shaders().is_ok();
    info!(
        studio = vane_branding::STUDIO_OFFICIAL_NAME,
        display = vane_branding::STUDIO_DISPLAY_NAME,
        pix = tools.pix_available,
        renderdoc = tools.renderdoc_available,
        wgsl_analyzer = tools.wgsl_analyzer_available,
        blender = tools.blender_available,
        mcp_tools = mcp_tool_count,
        gi_baker_ready,
        version = env!("CARGO_PKG_VERSION"),
        "Vane VANTAGE (Windows Native) initialized"
    );

    let cfg = parse_studio_cli_args(std::env::args());
    run_vane_studio(&cfg)?;
    Ok(())
}
