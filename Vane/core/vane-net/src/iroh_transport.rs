//! Real `iroh 1.6.0` QUIC transport implementing both [`vane_traits::Transport`] and a
//! `lightyear 0.31.0` (`lightyear::link::Link` + `RawClient`/`RawServer`) Bevy ECS adapter.
//!
//! - Unreliable 60 Hz gameplay ticks & inputs travel over QUIC datagrams (`send_datagram`).
//! - Reliable handshakes, manifest hashes, and RPCs travel over length-prefixed bidirectional
//!   QUIC streams (`open_bi` / `accept_bi`, hard-capped at `4 MiB`).

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use aeronet_io::connection::{LocalAddr, PeerAddr};
use bevy::prelude::*;
use bytes::Bytes;
use iroh::endpoint::{Connection, presets};
use iroh::{Endpoint, EndpointAddr, RelayMode};
use lightyear::link::{
    Link, LinkConditioner, LinkSystems, Linked, Linking, recv_payload_from_bytes,
};
use lightyear::prelude::*;
use tokio::runtime::{Builder as TokioRuntimeBuilder, Runtime};
use tokio::sync::mpsc;
use tracing::{debug, warn};
use vane_traits::{PeerEndpointId, Transport, TransportChannel, TransportError, TransportStats};

use crate::NetError;

/// Canonical ALPN negotiated on all Project Vane `iroh` QUIC game connections.
pub const VANE_GAME_ALPN: &[u8] = b"vane/game/0.1";

/// Maximum accepted reliable bidirectional stream message length (`4 MiB`).
const MAX_RELIABLE_FRAME_BYTES: usize = 4 * 1024 * 1024;

/// Internal lifecycle / packet event queued by background Tokio `iroh` reader tasks.
#[derive(Debug)]
pub enum IrohEvent {
    /// New remote peer completed TLS 1.3 + Ed25519 QUIC handshake.
    Connected(PeerEndpointId),
    /// Received an unreliable QUIC datagram or reliable bidirectional stream frame.
    Packet {
        /// Authenticated remote peer Ed25519 key.
        peer: PeerEndpointId,
        /// Channel class on which the payload arrived.
        channel: TransportChannel,
        /// Raw payload bytes.
        payload: Vec<u8>,
    },
    /// Peer connection closed or timed out.
    Disconnected {
        /// Disconnected remote peer.
        peer: PeerEndpointId,
        /// Closure reason.
        reason: String,
    },
}

/// Configuration for binding an `iroh 1.6.0` QUIC endpoint.
#[derive(Debug, Clone, Default)]
pub struct IrohEndpointConfig {
    /// Whether to disable external relay/DNS discovery (ideal for deterministic loopback/LAN tests).
    pub loopback_only: bool,
    /// Optional simulated network conditions (latency, jitter, packet loss) applied to Lightyear links.
    pub conditioner: Option<LinkConditionerConfig>,
}

impl IrohEndpointConfig {
    /// Loopback/LAN-only configuration (zero external DNS or relay traffic).
    pub const fn loopback() -> Self {
        Self {
            loopback_only: true,
            conditioner: None,
        }
    }

    /// Attaches a deterministic Lightyear [`LinkConditionerConfig`] (e.g. `150 ms` RTT + `5%` loss).
    #[must_use]
    pub const fn with_conditioner(mut self, conditioner: LinkConditionerConfig) -> Self {
        self.conditioner = Some(conditioner);
        self
    }
}

/// Real `iroh 1.6.0` QUIC peer-to-peer / client-server transport implementing
/// [`vane_traits::Transport`].
pub struct IrohQuicTransport {
    runtime: Option<Runtime>,
    endpoint: Endpoint,
    peers: Arc<RwLock<HashMap<PeerEndpointId, Connection>>>,
    events_rx: mpsc::UnboundedReceiver<IrohEvent>,
    events_tx: mpsc::UnboundedSender<IrohEvent>,
}

impl IrohQuicTransport {
    /// Binds a new `iroh 1.6.0` QUIC endpoint and spawns its background connection acceptor task.
    ///
    /// # Errors
    /// Returns [`NetError::Iroh`] if Tokio runtime creation or `iroh` socket binding fails.
    pub fn bind(config: &IrohEndpointConfig) -> Result<Self, NetError> {
        let runtime = TokioRuntimeBuilder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .thread_name("vane-iroh-io")
            .build()
            .map_err(|err| NetError::Iroh(format!("tokio runtime init failed: {err}")))?;

        let endpoint = runtime.block_on(async {
            let mut builder = if config.loopback_only {
                Endpoint::builder(presets::Minimal).relay_mode(RelayMode::Disabled)
            } else {
                Endpoint::builder(presets::N0)
            };
            builder = builder.alpns(vec![VANE_GAME_ALPN.to_vec()]);
            builder
                .bind()
                .await
                .map_err(|err| NetError::Iroh(format!("iroh endpoint bind failed: {err}")))
        })?;

        let peers: Arc<RwLock<HashMap<PeerEndpointId, Connection>>> =
            Arc::new(RwLock::new(HashMap::new()));
        let (events_tx, events_rx) = mpsc::unbounded_channel();

        // Spawn background acceptor for inbound QUIC connections.
        let accept_ep = endpoint.clone();
        let accept_peers = Arc::clone(&peers);
        let accept_tx = events_tx.clone();
        runtime.spawn(async move {
            while let Some(incoming) = accept_ep.accept().await {
                let peers_map = Arc::clone(&accept_peers);
                let tx = accept_tx.clone();
                tokio::spawn(async move {
                    match incoming.await {
                        Ok(conn) => {
                            let peer = peer_id_from_conn(&conn);
                            if let Ok(mut guard) = peers_map.write() {
                                guard.insert(peer, conn.clone());
                            }
                            let _ = tx.send(IrohEvent::Connected(peer));
                            spawn_connection_readers(conn, peer, peers_map, tx);
                        }
                        Err(err) => {
                            debug!(error = %err, "rejected inbound iroh connection");
                        }
                    }
                });
            }
        });

        Ok(Self {
            runtime: Some(runtime),
            endpoint,
            peers,
            events_rx,
            events_tx,
        })
    }

    /// Returns this endpoint's full [`EndpointAddr`] (Ed25519 `NodeId` + direct socket addresses).
    pub fn local_addr(&self) -> EndpointAddr {
        self.endpoint.addr()
    }

    /// Connects to a remote `iroh` peer over QUIC using [`VANE_GAME_ALPN`] and returns its
    /// authenticated [`PeerEndpointId`].
    ///
    /// # Errors
    /// Returns [`NetError::Iroh`] if QUIC handshake fails.
    pub fn connect(&self, remote: EndpointAddr) -> Result<PeerEndpointId, NetError> {
        let Some(runtime) = self.runtime.as_ref() else {
            return Err(NetError::Iroh(
                "iroh transport runtime shut down".to_owned(),
            ));
        };
        let ep = self.endpoint.clone();
        let conn = runtime.block_on(async move {
            tokio::time::timeout(
                std::time::Duration::from_secs(15),
                ep.connect(remote, VANE_GAME_ALPN),
            )
            .await
            .map_err(|_| NetError::Iroh("iroh connect timed out after 15s".to_owned()))?
            .map_err(|err| NetError::Iroh(format!("iroh connect failed: {err}")))
        })?;

        let peer = peer_id_from_conn(&conn);
        if let Ok(mut guard) = self.peers.write() {
            guard.insert(peer, conn.clone());
        }
        let _ = self.events_tx.send(IrohEvent::Connected(peer));

        let peers_map = Arc::clone(&self.peers);
        let tx = self.events_tx.clone();
        runtime.spawn(async move {
            spawn_connection_readers(conn, peer, peers_map, tx);
        });

        Ok(peer)
    }

    /// Drains all queued connection lifecycle and packet events without blocking.
    pub fn drain_events(&mut self) -> Vec<IrohEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.events_rx.try_recv() {
            out.push(ev);
        }
        out
    }

    /// Disconnects a specific remote peer cleanly.
    pub fn disconnect(&mut self, peer: PeerEndpointId) {
        if let Ok(mut guard) = self.peers.write()
            && let Some(conn) = guard.remove(&peer)
        {
            conn.close(0u32.into(), b"vane-disconnect");
        }
    }

    /// Sends an unreliable QUIC datagram directly to `peer`.
    ///
    /// # Errors
    /// Returns [`TransportError`] if `peer` is unknown or datagram transmission fails.
    pub fn send_datagram(
        &self,
        peer: PeerEndpointId,
        payload: &[u8],
    ) -> Result<(), TransportError> {
        let conn = self
            .peers
            .read()
            .map_err(|_| TransportError::Io("peer map lock poisoned".to_owned()))?
            .get(&peer)
            .cloned()
            .ok_or_else(|| TransportError::Disconnected(format!("{:02x?}", &peer.0[..4])))?;

        conn.send_datagram(Bytes::copy_from_slice(payload))
            .map_err(|err| TransportError::Io(format!("iroh send_datagram failed: {err}")))
    }

    /// Sends a length-prefixed reliable frame over a bidirectional QUIC stream to `peer`.
    ///
    /// # Errors
    /// Returns [`TransportError`] if `payload` exceeds `4 MiB` or `peer` is disconnected.
    pub fn send_reliable_stream(
        &self,
        peer: PeerEndpointId,
        payload: &[u8],
    ) -> Result<(), TransportError> {
        if payload.len() > MAX_RELIABLE_FRAME_BYTES {
            return Err(TransportError::PayloadTooLarge(payload.len()));
        }
        let conn = self
            .peers
            .read()
            .map_err(|_| TransportError::Io("peer map lock poisoned".to_owned()))?
            .get(&peer)
            .cloned()
            .ok_or_else(|| TransportError::Disconnected(format!("{:02x?}", &peer.0[..4])))?;

        let len_u32 = u32::try_from(payload.len())
            .map_err(|_| TransportError::PayloadTooLarge(payload.len()))?;
        let owned = payload.to_vec();

        let Some(runtime) = self.runtime.as_ref() else {
            return Err(TransportError::Io(
                "iroh transport runtime shut down".to_owned(),
            ));
        };
        runtime.spawn(async move {
            match conn.open_bi().await {
                Ok((mut send, _recv)) => {
                    if let Err(err) = send.write_all(&len_u32.to_le_bytes()).await {
                        warn!(error = %err, "iroh reliable header write failed");
                        return;
                    }
                    if let Err(err) = send.write_all(&owned).await {
                        warn!(error = %err, "iroh reliable payload write failed");
                        return;
                    }
                    let _ = send.finish();
                }
                Err(err) => {
                    warn!(error = %err, "iroh open_bi failed");
                }
            }
        });
        Ok(())
    }

    /// Gracefully closes the underlying `iroh` endpoint and all active QUIC connections.
    pub fn close(self) {
        // Explicit `Drop` performs graceful `endpoint.close().await`.
        drop(self);
    }
}

impl Drop for IrohQuicTransport {
    fn drop(&mut self) {
        if let Ok(mut peers) = self.peers.write() {
            for (_, conn) in peers.drain() {
                conn.close(0u32.into(), b"vane-shutdown");
            }
        }
        if let Some(runtime) = self.runtime.take() {
            let ep = self.endpoint.clone();
            runtime.block_on(async move {
                let _ = tokio::time::timeout(std::time::Duration::from_secs(2), ep.close()).await;
            });
            runtime.shutdown_timeout(std::time::Duration::from_millis(500));
        }
    }
}

impl Transport for IrohQuicTransport {
    fn local_endpoint_id(&self) -> PeerEndpointId {
        PeerEndpointId(*self.endpoint.id().as_bytes())
    }

    fn send(
        &mut self,
        peer: PeerEndpointId,
        channel: TransportChannel,
        payload: &[u8],
    ) -> Result<(), TransportError> {
        match channel {
            TransportChannel::UnreliableDatagram => self.send_datagram(peer, payload),
            TransportChannel::ReliableOrdered | TransportChannel::ReliableUnordered => {
                self.send_reliable_stream(peer, payload)
            }
        }
    }

    fn try_recv(
        &mut self,
    ) -> Result<Option<(PeerEndpointId, TransportChannel, Vec<u8>)>, TransportError> {
        loop {
            match self.events_rx.try_recv() {
                Ok(IrohEvent::Packet {
                    peer,
                    channel,
                    payload,
                }) => return Ok(Some((peer, channel, payload))),
                Ok(IrohEvent::Connected(_) | IrohEvent::Disconnected { .. }) => {}
                Err(mpsc::error::TryRecvError::Empty) => return Ok(None),
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    return Err(TransportError::Io("iroh event channel closed".to_owned()));
                }
            }
        }
    }

    fn peer_stats(&self, peer: PeerEndpointId) -> Option<TransportStats> {
        let guard = self.peers.read().ok()?;
        let _conn = guard.get(&peer)?;
        Some(TransportStats {
            rtt_ms: 0.0,
            packet_loss: 0.0,
            is_direct_p2p: true,
            tx_bytes_per_sec: 0,
            rx_bytes_per_sec: 0,
        })
    }
}

fn peer_id_from_conn(conn: &Connection) -> PeerEndpointId {
    PeerEndpointId(*conn.remote_id().as_bytes())
}

fn spawn_connection_readers(
    conn: Connection,
    peer: PeerEndpointId,
    peers: Arc<RwLock<HashMap<PeerEndpointId, Connection>>>,
    tx: mpsc::UnboundedSender<IrohEvent>,
) {
    // 1. Unreliable QUIC datagram reader task (60 Hz ticks / inputs).
    let dgram_conn = conn.clone();
    let dgram_tx = tx.clone();
    let dgram_peers = Arc::clone(&peers);
    tokio::spawn(async move {
        loop {
            match dgram_conn.read_datagram().await {
                Ok(data) => {
                    let _ = dgram_tx.send(IrohEvent::Packet {
                        peer,
                        channel: TransportChannel::UnreliableDatagram,
                        payload: data.to_vec(),
                    });
                }
                Err(err) => {
                    if let Ok(mut guard) = dgram_peers.write() {
                        guard.remove(&peer);
                    }
                    let _ = dgram_tx.send(IrohEvent::Disconnected {
                        peer,
                        reason: err.to_string(),
                    });
                    break;
                }
            }
        }
    });

    // 2. Reliable bidirectional QUIC stream reader task (handshakes, RPCs).
    tokio::spawn(async move {
        while let Ok((_send, mut recv)) = conn.accept_bi().await {
            let tx_inner = tx.clone();
            tokio::spawn(async move {
                let mut len_buf = [0u8; 4];
                if recv.read_exact(&mut len_buf).await.is_err() {
                    return;
                }
                let len = u32::from_le_bytes(len_buf) as usize;
                if len > MAX_RELIABLE_FRAME_BYTES {
                    return;
                }
                let mut payload = vec![0u8; len];
                if recv.read_exact(&mut payload).await.is_err() {
                    return;
                }
                let _ = tx_inner.send(IrohEvent::Packet {
                    peer,
                    channel: TransportChannel::ReliableOrdered,
                    payload,
                });
            });
        }
    });
}

/// Deterministic `u64` peer key derived from the first 8 bytes of an `iroh` Ed25519 public key.
pub fn peer_id_to_u64(peer: PeerEndpointId) -> u64 {
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&peer.0[0..8]);
    u64::from_le_bytes(buf)
}

/// Synthesizes a deterministic loopback `SocketAddr` placeholder for Lightyear `LocalAddr`/`PeerAddr`
/// metadata from a 32-byte `iroh` `PeerEndpointId` (actual transport routing uses `iroh` QUIC).
fn synthetic_peer_socket_addr(peer: PeerEndpointId) -> SocketAddr {
    let port = u16::from_le_bytes([peer.0[0], peer.0[1]]).max(1024);
    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)
}

/// Bevy component attaching an authoritative `iroh 1.6.0` QUIC server endpoint to a Lightyear
/// `RawServer` entity.
#[derive(Component)]
pub struct IrohServerEndpoint {
    transport: IrohQuicTransport,
    conditioner: Option<LinkConditionerConfig>,
    peer_entities: HashMap<PeerEndpointId, Entity>,
}

impl IrohServerEndpoint {
    /// Binds a new `iroh` server endpoint for Lightyear.
    ///
    /// # Errors
    /// Returns [`NetError::Iroh`] if endpoint binding fails.
    pub fn bind(config: &IrohEndpointConfig) -> Result<Self, NetError> {
        let transport = IrohQuicTransport::bind(config)?;
        Ok(Self {
            transport,
            conditioner: config.conditioner.clone(),
            peer_entities: HashMap::new(),
        })
    }

    /// Returns the server's shareable `iroh` [`EndpointAddr`].
    pub fn local_addr(&self) -> EndpointAddr {
        self.transport.local_addr()
    }
}

/// Bevy component attaching an `iroh 1.6.0` QUIC client link to a Lightyear `RawClient` entity.
#[derive(Component)]
pub struct IrohClientLink {
    transport: IrohQuicTransport,
    remote_peer: PeerEndpointId,
}

impl IrohClientLink {
    /// Binds a client `iroh` endpoint and dials `server_addr` over QUIC (`VANE_GAME_ALPN`).
    ///
    /// # Errors
    /// Returns [`NetError::Iroh`] if binding or QUIC handshake fails.
    pub fn connect(
        config: &IrohEndpointConfig,
        server_addr: EndpointAddr,
    ) -> Result<(Self, Link, LocalAddr, PeerAddr, LocalId, RemoteId), NetError> {
        let transport = IrohQuicTransport::bind(config)?;
        let local_peer = transport.local_endpoint_id();
        let remote_peer = transport.connect(server_addr)?;

        let mut link = Link::default();
        if let Some(cond) = config.conditioner.clone() {
            link = link.with_conditioner(LinkConditioner::new(cond));
        }

        let local_addr = LocalAddr(synthetic_peer_socket_addr(local_peer));
        let peer_addr = PeerAddr(synthetic_peer_socket_addr(remote_peer));
        let local_id = LocalId(lightyear::prelude::PeerId::Netcode(peer_id_to_u64(
            local_peer,
        )));
        let remote_id = RemoteId(lightyear::prelude::PeerId::Server);

        Ok((
            Self {
                transport,
                remote_peer,
            },
            link,
            local_addr,
            peer_addr,
            local_id,
            remote_id,
        ))
    }

    /// Returns this client's deterministic numeric peer ID.
    pub fn local_peer_u64(&self) -> u64 {
        peer_id_to_u64(self.transport.local_endpoint_id())
    }
}

/// Marker linking a server-side Lightyear `LinkOf` entity back to its `iroh` [`PeerEndpointId`].
#[derive(Component, Debug, Clone, Copy)]
struct IrohPeerTag(PeerEndpointId);

/// Bevy plugin pumping `iroh 1.6.0` QUIC datagrams directly into Lightyear `0.31.0` `Link`
/// receive/send queues inside [`LinkSystems::Receive`] and [`LinkSystems::Send`].
#[derive(Debug, Clone, Copy, Default)]
pub struct IrohLightyearPlugin;

impl Plugin for IrohLightyearPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            PreUpdate,
            (pump_iroh_server_recv, pump_iroh_client_recv).in_set(LinkSystems::Receive),
        )
        .add_systems(
            PostUpdate,
            (pump_iroh_server_send, pump_iroh_client_send).in_set(LinkSystems::Send),
        );
    }
}

fn pump_iroh_server_recv(
    mut commands: Commands,
    mut servers: Query<(Entity, &mut IrohServerEndpoint)>,
    mut links: Query<&mut Link>,
) {
    let now = Instant::now();
    for (server_entity, mut server) in &mut servers {
        let events = server.transport.drain_events();
        for ev in events {
            match ev {
                IrohEvent::Connected(peer) => {
                    if server.peer_entities.contains_key(&peer) {
                        continue;
                    }
                    let mut link = Link::default();
                    if let Some(cond) = server.conditioner.clone() {
                        link = link.with_conditioner(LinkConditioner::new(cond));
                    }
                    let link_entity = commands
                        .spawn((
                            LinkOf {
                                endpoint: server_entity,
                            },
                            lightyear::prelude::server::ClientOf,
                            link,
                            Linking,
                            PeerAddr(synthetic_peer_socket_addr(peer)),
                            RemoteId(lightyear::prelude::PeerId::Netcode(peer_id_to_u64(peer))),
                            IrohPeerTag(peer),
                        ))
                        .id();
                    commands.entity(link_entity).insert(Linked);
                    server.peer_entities.insert(peer, link_entity);
                }
                IrohEvent::Packet { peer, payload, .. } => {
                    if let Some(&link_entity) = server.peer_entities.get(&peer)
                        && let Ok(mut link) = links.get_mut(link_entity)
                    {
                        link.recv
                            .push(recv_payload_from_bytes(Bytes::from(payload)), now);
                    }
                }
                IrohEvent::Disconnected { peer, .. } => {
                    if let Some(link_entity) = server.peer_entities.remove(&peer) {
                        commands.entity(link_entity).despawn();
                    }
                }
            }
        }
    }
}

fn pump_iroh_server_send(
    servers: Query<&IrohServerEndpoint>,
    mut links: Query<(&LinkOf, &IrohPeerTag, &mut Link)>,
) {
    for (link_of, peer_tag, mut link) in &mut links {
        let Ok(server) = servers.get(link_of.endpoint) else {
            continue;
        };
        for payload in link.send.drain() {
            if let Err(err) = server.transport.send_datagram(peer_tag.0, &payload) {
                debug!(error = %err, "iroh server datagram send dropped");
            }
        }
    }
}

fn pump_iroh_client_recv(mut clients: Query<(&mut IrohClientLink, &mut Link)>) {
    let now = Instant::now();
    for (mut client, mut link) in &mut clients {
        let events = client.transport.drain_events();
        for ev in events {
            if let IrohEvent::Packet { payload, .. } = ev {
                link.recv
                    .push(recv_payload_from_bytes(Bytes::from(payload)), now);
            }
        }
    }
}

fn pump_iroh_client_send(mut clients: Query<(&IrohClientLink, &mut Link)>) {
    for (client, mut link) in &mut clients {
        for payload in link.send.drain() {
            if let Err(err) = client.transport.send_datagram(client.remote_peer, &payload) {
                debug!(error = %err, "iroh client datagram send dropped");
            }
        }
    }
}
