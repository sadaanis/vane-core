//! Phase 20 Exit-Gate Test: 64-Player Voidbreaker Soak Gauntlet (locked 60 Hz, p99 <= 14 ms).

use vane_stress_harness::{SoakConfig, run_authoritative_soak};

#[test]
fn exit_gate_20_64_player_voidbreaker_60hz_soak_and_cas_join_latency() {
    let report = run_authoritative_soak(&SoakConfig {
        clients: 64,
        ticks: 3_600,
        voidbreaker_dir: SoakConfig::default_voidbreaker_dir(),
        cache_dir: None,
    })
    .expect("64-player Voidbreaker soak must succeed cleanly");

    assert_eq!(report.clients, 64);
    assert_eq!(report.ticks_executed, 3_600);
    assert_eq!(report.physics_body_drift, 0);
    assert!(report.max_rollback_bytes_per_ship <= 256);
    assert!(
        report.p99_ms <= 14.0,
        "64-player 60 Hz p99={:.3} ms exceeded 14.0 ms",
        report.p99_ms
    );
    assert!(
        report.cold_join_ms < 2000.0,
        "cold join {:.2} ms exceeded 2.0 s target",
        report.cold_join_ms
    );
    assert!(
        report.warm_join_ms < 600.0 && report.warm_rejoin_network_bytes == 0,
        "warm rejoin {:.2} ms / {} bytes failed",
        report.warm_join_ms,
        report.warm_rejoin_network_bytes
    );
}
