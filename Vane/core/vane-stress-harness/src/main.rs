//! CLI entrypoint for running the 64-player *Vane: Voidbreaker* authoritative soak gauntlet.

use std::path::PathBuf;

use anyhow::Result;
use vane_stress_harness::{SoakConfig, run_authoritative_soak};

fn main() -> Result<()> {
    tracing_subscriber::fmt().init();
    let args: Vec<String> = std::env::args().collect();

    let mut clients = 64_usize;
    let mut ticks = 3_600_u32;
    let mut vb_dir = SoakConfig::default_voidbreaker_dir();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--clients" if i + 1 < args.len() => {
                clients = args[i + 1].parse()?;
                i += 2;
            }
            "--ticks" if i + 1 < args.len() => {
                ticks = args[i + 1].parse()?;
                i += 2;
            }
            "--voidbreaker-dir" if i + 1 < args.len() => {
                vb_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let report = run_authoritative_soak(&SoakConfig {
        clients,
        ticks,
        voidbreaker_dir: vb_dir,
        cache_dir: None,
    })?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    anyhow::ensure!(
        report.p99_ms <= 14.0,
        "p99 tick latency {:.3} ms exceeded 14.0 ms locked-60Hz budget",
        report.p99_ms
    );
    anyhow::ensure!(
        report.max_rollback_bytes_per_ship <= 256,
        "rollback size {} B exceeded 256 B ceiling",
        report.max_rollback_bytes_per_ship
    );
    anyhow::ensure!(
        report.warm_rejoin_network_bytes == 0,
        "warm rejoin downloaded {} network bytes (expected 0)",
        report.warm_rejoin_network_bytes
    );
    Ok(())
}
