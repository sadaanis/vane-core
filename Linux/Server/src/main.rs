//! Native Linux Vane Dedicated Server entrypoint.
//!
//! Operates as a single unprivileged native executable with zero container runtime:
//! - Default mode: outer Supervisor (networking, auth, saves, Cranelift AOT compilation).
//! - `--vane-worker`: OS-jailed Worker (`memfd_create` + `landlock` + `seccompiler` BPF `TSYNC`).

use tracing::info;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();

    // Fast path: when self-spawned with `--vane-worker`, skip host logging/FS initialization
    // and immediately enter the sealed Linux Worker lockdown loop.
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
        target = "linux-native-server",
        sandbox = "memfd+landlock+seccompiler-tsync",
        version = env!("CARGO_PKG_VERSION"),
        "Vane Dedicated Server (Linux Native) initialized"
    );

    Ok(())
}
