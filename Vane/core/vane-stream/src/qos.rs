//! Host outbound uplink `QoS` pacing (60% default ceiling) and client-to-client room swarming
//! policy (auto-disabled on metered networks).

use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Default fraction of host uplink reserved for asset blob serving (`60%`), preserving `40%`
/// headroom for 60 Hz Lightyear gameplay ticks.
pub const DEFAULT_HOST_BLOB_UPLINK_FRACTION: f64 = 0.60;

/// Client-to-client P2P room swarming policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwarmPolicy {
    /// User opt-in toggle allowing this client to seed cached world chunks to room peers.
    pub opt_in_enabled: bool,
    /// True when the OS reports a metered connection (cellular / hotspot / data-capped link).
    pub metered_network: bool,
    /// Maximum outbound swarm upload bandwidth in bytes/second when enabled.
    pub max_swarm_upload_bytes_per_sec: u64,
}

impl Default for SwarmPolicy {
    fn default() -> Self {
        Self {
            opt_in_enabled: false,
            metered_network: false,
            max_swarm_upload_bytes_per_sec: 4 * 1024 * 1024, // 4 MiB/s
        }
    }
}

impl SwarmPolicy {
    /// Returns `true` strictly when the user opted in AND the link is NOT metered.
    pub const fn allow_peer_seeding(&self) -> bool {
        self.opt_in_enabled && !self.metered_network
    }
}

/// Token-bucket bandwidth pacer enforcing the dedicated server's outbound asset `QoS` ceiling.
#[derive(Debug)]
pub struct UplinkQoSBudget {
    /// Effective blob streaming rate ceiling in bytes/second.
    blob_bytes_per_sec: u64,
    /// Burst bucket capacity in bytes (prevents micro-stalls while capping sustained rate).
    burst_bytes: u64,
    state: Mutex<BucketState>,
}

#[derive(Debug)]
struct BucketState {
    available_bytes: f64,
    last_refill: Instant,
    total_paced_bytes: u64,
}

impl UplinkQoSBudget {
    /// Builds a `QoS` budget from total link capacity (`total_uplink_bps` in bits/sec) and the
    /// fraction allocated to blob streaming (clamped to `0.05..=0.90`, defaulting to `0.60`).
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn from_link_bps(total_uplink_bps: u64, blob_fraction: f64) -> Self {
        let clamped_fraction = blob_fraction.clamp(0.05, 0.90);
        let total_bytes_per_sec = (total_uplink_bps / 8).max(64 * 1024);
        let blob_bytes_per_sec = ((total_bytes_per_sec as f64) * clamped_fraction)
            .round()
            .max(32_768.0) as u64;
        // 50 ms burst window keeps chunk writes smooth while strictly honoring the 60% ceiling.
        let burst_bytes = (blob_bytes_per_sec / 20).max(16 * 1024);
        Self {
            blob_bytes_per_sec,
            burst_bytes,
            state: Mutex::new(BucketState {
                available_bytes: burst_bytes as f64,
                last_refill: Instant::now(),
                total_paced_bytes: 0,
            }),
        }
    }

    /// Returns the effective blob-streaming rate ceiling in bytes/second.
    pub const fn blob_bytes_per_sec(&self) -> u64 {
        self.blob_bytes_per_sec
    }

    /// Returns total bytes paced through this `QoS` bucket since creation.
    pub fn total_paced_bytes(&self) -> u64 {
        self.state.lock().map_or(0, |guard| guard.total_paced_bytes)
    }

    /// Consumes `byte_count` tokens from the `QoS` bucket and returns the delay required before
    /// transmitting so outbound blob traffic never exceeds the configured uplink fraction.
    #[allow(clippy::cast_precision_loss)]
    pub fn reserve_delay(&self, byte_count: u64) -> Duration {
        let Ok(mut state) = self.state.lock() else {
            return Duration::ZERO;
        };
        let now = Instant::now();
        let elapsed = now
            .saturating_duration_since(state.last_refill)
            .as_secs_f64();
        let refill = elapsed * (self.blob_bytes_per_sec as f64);
        state.available_bytes = (state.available_bytes + refill).min(self.burst_bytes as f64);
        state.last_refill = now;
        state.total_paced_bytes = state.total_paced_bytes.saturating_add(byte_count);

        let needed = byte_count as f64;
        state.available_bytes -= needed;
        if state.available_bytes >= 0.0 {
            Duration::ZERO
        } else {
            let deficit = -state.available_bytes;
            Duration::from_secs_f64(deficit / (self.blob_bytes_per_sec as f64))
        }
    }

    /// Asynchronously paces a transmission of `byte_count` bytes under the `QoS` ceiling.
    pub async fn pace_async(&self, byte_count: u64) {
        let delay = self.reserve_delay(byte_count);
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
    }
}
