//! Native Windows Vane Dedicated Server entrypoint.
//!
//! Runs as an unprivileged interactive executable or Windows Service with outer Supervisor
//! and `StrictLpac` `AppContainer` + `KILL_ON_JOB_CLOSE` Job Object isolated Worker.

use tracing::info;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();

    // Fast path: when self-spawned with `--vane-worker`, immediately enter the isolated
    // Windows StrictLpac Worker loop (zero stdout logs — stdout carries binary IPC frames!).
    if vane_server_app::is_worker_mode(&args) {
        vane_server_app::run_worker_entrypoint(&args)?;
        return Ok(());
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
        relay = vane_branding::CANONICAL_RELAY_HOST,
        target = "windows-native-server",
        sandbox = "strict-lpac+job-object",
        version = env!("CARGO_PKG_VERSION"),
        "Vane Dedicated Server (Windows Native) initialized"
    );

    Ok(())
}
