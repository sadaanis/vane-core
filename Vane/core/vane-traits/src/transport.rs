//! Abstraction seam unifying native `iroh` QUIC multipath and browser `WebTransport`.

use thiserror::Error;

/// 32-byte Ed25519 public-key peer identifier (`iroh` `EndpointId`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PeerEndpointId(pub [u8; 32]);

/// Delivery channel classes mapped onto QUIC datagrams and streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransportChannel {
    /// Unreliable QUIC datagrams prioritized for 60 Hz ticks and spatial voice.
    UnreliableDatagram,
    /// Reliable ordered bidirectional stream for handshakes and critical RPCs.
    ReliableOrdered,
    /// Reliable unordered stream for independent event batches.
    ReliableUnordered,
}

/// Live link telemetry exposed to Client HUD, Vane VANTAGE Multiplayer Lab, and watchdog.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TransportStats {
    /// Smoothed round-trip time in milliseconds.
    pub rtt_ms: f32,
    /// Packet loss ratio in `[0.0, 1.0]`.
    pub packet_loss: f32,
    /// True when traversing a direct P2P hole-punched QUIC path rather than a relay.
    pub is_direct_p2p: bool,
    /// Outbound bytes per second.
    pub tx_bytes_per_sec: u64,
    /// Inbound bytes per second.
    pub rx_bytes_per_sec: u64,
}

/// Errors returned by a [`Transport`] implementation.
#[derive(Debug, Error)]
pub enum TransportError {
    /// Peer disconnected or timed out.
    #[error("peer disconnected: {0}")]
    Disconnected(String),
    /// Payload exceeded datagram MTU or stream frame ceiling.
    #[error("payload size {0} exceeds transport channel ceiling")]
    PayloadTooLarge(usize),
    /// Underlying QUIC/WebTransport I/O error.
    #[error("transport i/o error: {0}")]
    Io(String),
}

/// Unifies native desktop `iroh` QUIC and browser `lightyear_webtransport`.
pub trait Transport: Send {
    /// Returns the local node's cryptographic [`PeerEndpointId`].
    fn local_endpoint_id(&self) -> PeerEndpointId;

    /// Queues `payload` for delivery to `peer` on `channel`.
    ///
    /// # Errors
    /// Returns [`TransportError`] if the peer is unreachable or payload exceeds channel limits.
    fn send(
        &mut self,
        peer: PeerEndpointId,
        channel: TransportChannel,
        payload: &[u8],
    ) -> Result<(), TransportError>;

    /// Polls the next incoming `(peer, channel, payload)` packet without blocking.
    ///
    /// # Errors
    /// Returns [`TransportError`] on fatal transport failure.
    fn try_recv(
        &mut self,
    ) -> Result<Option<(PeerEndpointId, TransportChannel, Vec<u8>)>, TransportError>;

    /// Returns live link telemetry for `peer`, if connected.
    fn peer_stats(&self, peer: PeerEndpointId) -> Option<TransportStats>;
}
