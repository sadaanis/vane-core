//! Dedicated server `iroh-blobs 0.105.0` asset host with 60% default outbound uplink `QoS` cap.
//!
//! Serves immutable world assets and `.ktx2` mip chunks directly from the authoritative server
//! while preserving 40% uplink headroom for 60 Hz Lightyear gameplay ticks.

use std::sync::Arc;

use iroh::EndpointAddr;
use vane_protocol::AssetHash;
use vane_stream::{DEFAULT_HOST_BLOB_UPLINK_FRACTION, IrohBlobServer, UplinkQoSBudget};
use vane_traits::AssetProviderError;

/// Configuration for [`ServerBlobHost`].
#[derive(Debug, Clone, Copy)]
pub struct ServerBlobHostConfig {
    /// Total server uplink capacity in bits/second (e.g. `100_000_000` for 100 Mbps).
    pub total_uplink_bps: u64,
    /// Fraction of uplink dedicated to blob serving (defaults to `0.60`, preserving `40%` for
    /// 60 Hz gameplay ticks).
    pub blob_uplink_fraction: f64,
}

impl Default for ServerBlobHostConfig {
    fn default() -> Self {
        Self {
            total_uplink_bps: 100_000_000, // 100 Mbps default dedicated host link
            blob_uplink_fraction: DEFAULT_HOST_BLOB_UPLINK_FRACTION,
        }
    }
}

/// Dedicated server blob-serving subsystem backed by [`IrohBlobServer`] and [`UplinkQoSBudget`].
#[derive(Debug)]
pub struct ServerBlobHost {
    server: IrohBlobServer,
    config: ServerBlobHostConfig,
}

impl ServerBlobHost {
    /// Starts the dedicated server's `iroh-blobs` QUIC listener under the configured `QoS` cap.
    ///
    /// # Errors
    /// Returns [`AssetProviderError::Network`] if the QUIC endpoint cannot bind.
    pub fn start(config: ServerBlobHostConfig) -> Result<Self, AssetProviderError> {
        let qos = Arc::new(UplinkQoSBudget::from_link_bps(
            config.total_uplink_bps,
            config.blob_uplink_fraction,
        ));
        let server = IrohBlobServer::start_local(qos)?;
        tracing::info!(
            endpoint_id = %server.endpoint_addr().id,
            blob_bytes_per_sec = server.qos_budget().blob_bytes_per_sec(),
            uplink_fraction = config.blob_uplink_fraction,
            "Started Vane dedicated server iroh-blobs host with QoS ceiling"
        );
        Ok(Self { server, config })
    }

    /// Publishes immutable world asset bytes to the server's `iroh-blobs` store and returns their
    /// canonical BLAKE3 [`AssetHash`].
    ///
    /// # Errors
    /// Returns [`AssetProviderError`] on store import or integrity failure.
    pub fn publish_asset(&self, bytes: Vec<u8>) -> Result<AssetHash, AssetProviderError> {
        self.server.insert_blob(bytes)
    }

    /// Returns the server's `iroh` [`EndpointAddr`] advertised to connecting clients.
    pub fn endpoint_addr(&self) -> EndpointAddr {
        self.server.endpoint_addr()
    }

    /// Returns the server's active outbound `QoS` budget.
    pub fn qos_budget(&self) -> &Arc<UplinkQoSBudget> {
        self.server.qos_budget()
    }

    /// Returns the active [`ServerBlobHostConfig`].
    pub const fn config(&self) -> ServerBlobHostConfig {
        self.config
    }
}
