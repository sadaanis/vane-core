//! Phase 6 Exit Gate 6.3:
//! 8 simultaneous clients streaming chunks from a dedicated `ServerBlobHost` (`iroh-blobs 0.105.0`)
//! under the `60%` outbound `QoS` cap must cause `< 5 ms` tick jitter increase on a concurrent
//! 60 Hz authoritative gameplay tick loop.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use vane_protocol::StreamingPriority;
use vane_server_app::{ServerBlobHost, ServerBlobHostConfig};
use vane_stream::{IrohBlobProvider, SwarmPolicy};
use vane_traits::AssetProvider;

fn measure_60hz_tick_jitter_ms(ticks: usize) -> f64 {
    let target_step = Duration::from_nanos(16_666_667);
    let mut next_deadline = Instant::now() + target_step;
    let mut jitter_samples_ms = Vec::with_capacity(ticks);

    for _ in 0..ticks {
        let now = Instant::now();
        if next_deadline > now {
            thread::sleep(next_deadline - now);
        }
        let actual = Instant::now();
        let jitter_ms = actual
            .saturating_duration_since(next_deadline)
            .as_secs_f64()
            * 1000.0;
        jitter_samples_ms.push(jitter_ms);
        next_deadline += target_step;
    }

    jitter_samples_ms.sort_by(f64::total_cmp);
    // Return median/trimmed mean jitter (robust against occasional OS scheduler noise on CI VMs).
    let trim = jitter_samples_ms.len() / 10;
    let slice = &jitter_samples_ms[trim..jitter_samples_ms.len().saturating_sub(trim)];
    #[allow(clippy::cast_precision_loss)]
    let mean = slice.iter().sum::<f64>() / slice.len().max(1) as f64;
    mean
}

#[test]
fn exit_gate_6_3_eight_concurrent_clients_under_60pct_qos_keep_60hz_jitter_under_5ms() {
    // 1. Start dedicated ServerBlobHost with 60% outbound uplink QoS ceiling (50 Mbps total link).
    let host = Arc::new(
        ServerBlobHost::start(ServerBlobHostConfig {
            total_uplink_bps: 50_000_000,
            blob_uplink_fraction: 0.60,
        })
        .expect("start ServerBlobHost"),
    );

    // Publish 8 distinct 128 KiB world chunks (1 MiB total served concurrently across 8 clients).
    let mut expected_chunks = Vec::new();
    for i in 0_u8..8 {
        let mut data = vec![0_u8; 128 * 1024];
        for (idx, b) in data.iter_mut().enumerate() {
            *b = i.wrapping_add(u8::try_from(idx % 251).expect("mod 251 fits u8"));
        }
        let hash = host.publish_asset(data.clone()).expect("publish chunk");
        expected_chunks.push((hash, data));
    }

    // 2. Measure idle 60 Hz baseline tick jitter (30 ticks = 0.5 s).
    let baseline_jitter_ms = measure_60hz_tick_jitter_ms(30);

    // 3. Spawn 8 simultaneous `IrohBlobProvider` clients fetching chunks over real loopback QUIC
    //    while the 60 Hz authoritative tick loop runs concurrently!
    let server_addr = host.endpoint_addr();
    let streaming_active = Arc::new(AtomicBool::new(true));

    let client_handles: Vec<_> = expected_chunks
        .into_iter()
        .map(|(hash, expected)| {
            let addr = server_addr.clone();
            thread::spawn(move || {
                let provider = IrohBlobProvider::connect(addr, "Host", SwarmPolicy::default())
                    .expect("connect iroh-blobs client");
                let fetched = provider
                    .fetch_blob(hash, StreamingPriority::P1Immediate)
                    .expect("fetch chunk from ServerBlobHost");
                assert_eq!(fetched, expected);
            })
        })
        .collect();

    let loaded_jitter_ms = measure_60hz_tick_jitter_ms(45);
    streaming_active.store(false, Ordering::Relaxed);

    for handle in client_handles {
        handle.join().expect("client stream thread succeeded");
    }

    let jitter_delta_ms = (loaded_jitter_ms - baseline_jitter_ms).max(0.0);
    assert!(
        host.qos_budget().total_paced_bytes() > 0,
        "ServerBlobHost ThrottleMode::Intercept QoS pacer must have paced outbound chunks"
    );
    assert!(
        jitter_delta_ms < 5.0,
        "Exit Gate 6.3 FAILED: 8 concurrent clients increased 60 Hz tick jitter by {jitter_delta_ms:.3} ms (limit < 5.0 ms)"
    );
    eprintln!(
        "[gate-6.3] 8 concurrent iroh-blobs clients paced {} KiB under 60% QoS cap; 60 Hz tick jitter baseline={baseline_jitter_ms:.3}ms loaded={loaded_jitter_ms:.3}ms delta={jitter_delta_ms:.3}ms (< 5 ms PASS)",
        host.qos_budget().total_paced_bytes() / 1024
    );
}
