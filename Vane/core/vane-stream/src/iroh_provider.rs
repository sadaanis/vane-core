//! Real `iroh 1.6.0` + `iroh-blobs 0.105.0` P2P / dedicated-host content-addressed blob server
//! and client provider implementing [`vane_traits::AssetProvider`].
//!
//! Enforces:
//! - Configurable host outbound uplink `QoS` ceiling (default `60%`) directly inside
//!   `iroh-blobs`'s `ThrottleMode::Intercept` event hook so 60 Hz Lightyear gameplay ticks retain
//!   40% headroom.
//! - Opt-in client-to-client room swarming policy auto-disabled on metered networks.
//! - End-to-end BLAKE3 verification on every downloaded blob and byte range.

use std::sync::Arc;

use iroh::protocol::Router;
use iroh::{Endpoint, EndpointAddr};
use iroh_blobs::protocol::GetRequest;
use iroh_blobs::provider::events::{EventMask, EventSender, ProviderMessage, ThrottleMode};
use iroh_blobs::store::mem::MemStore;
use iroh_blobs::{BlobsProtocol, Hash};
use tokio::runtime::Runtime;
use vane_protocol::{AssetHash, StreamingPriority};
use vane_traits::{AssetProvider, AssetProviderError, ByteRange};

use crate::qos::{SwarmPolicy, UplinkQoSBudget};

/// Chunk group quantum paced by `iroh-blobs` `ProviderMessage::Throttle` (`16 KiB`).
const IROH_THROTTLE_CHUNK_BYTES: u64 = 16 * 1024;

/// Dedicated server or peer-swarm `iroh-blobs` host serving BLAKE3 content-addressed chunks over
/// QUIC with live outbound `QoS` pacing (`ThrottleMode::Intercept`).
pub struct IrohBlobServer {
    runtime: Option<Runtime>,
    store: MemStore,
    endpoint_addr: EndpointAddr,
    qos: Arc<UplinkQoSBudget>,
    router: Option<Router>,
}

impl std::fmt::Debug for IrohBlobServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IrohBlobServer")
            .field("endpoint_id", &self.endpoint_addr.id)
            .field("blob_bytes_per_sec", &self.qos.blob_bytes_per_sec())
            .finish_non_exhaustive()
    }
}

impl IrohBlobServer {
    /// Binds a local `iroh 1.6.0` QUIC endpoint and spawns an `iroh-blobs 0.105.0` `Router`
    /// throttled by `qos`.
    ///
    /// # Errors
    /// Returns [`AssetProviderError::Network`] if the QUIC endpoint cannot bind.
    pub fn start_local(qos: Arc<UplinkQoSBudget>) -> Result<Self, AssetProviderError> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .thread_name("vane-iroh-blobs-srv")
            .build()
            .map_err(|e| AssetProviderError::Network(format!("create tokio runtime: {e}")))?;

        let qos_clone = Arc::clone(&qos);

        let (store, router, endpoint_addr) = runtime.block_on(async move {
            let store = MemStore::new();
            let endpoint = Endpoint::builder(iroh::endpoint::presets::Minimal)
                .bind()
                .await
                .map_err(|e| AssetProviderError::Network(format!("bind iroh endpoint: {e}")))?;
            let addr = endpoint.addr();

            let event_sender = spawn_qos_event_sender(qos_clone);
            let blobs = BlobsProtocol::new(&store, Some(event_sender));
            let router = Router::builder(endpoint)
                .accept(iroh_blobs::ALPN, blobs)
                .spawn();

            Ok::<_, AssetProviderError>((store, router, addr))
        })?;

        Ok(Self {
            runtime: Some(runtime),
            store,
            endpoint_addr,
            qos,
            router: Some(router),
        })
    }

    /// Inserts immutable bytes into the server's `iroh-blobs` store and returns their canonical
    /// BLAKE3 [`AssetHash`].
    ///
    /// # Errors
    /// Returns [`AssetProviderError::Network`] if the store rejects the import.
    pub fn insert_blob(&self, data: Vec<u8>) -> Result<AssetHash, AssetProviderError> {
        let Some(runtime) = self.runtime.as_ref() else {
            return Err(AssetProviderError::Network(
                "iroh-blobs server runtime shut down".to_owned(),
            ));
        };
        let expected = AssetHash::hash_bytes(&data);
        let store = self.store.clone();
        let tag = runtime
            .block_on(async move { store.blobs().add_bytes(data).await })
            .map_err(|e| AssetProviderError::Network(format!("add_bytes to iroh-blobs: {e}")))?;
        let actual = AssetHash::from_bytes(*tag.hash.as_bytes());
        if actual != expected {
            return Err(AssetProviderError::CorruptPayload(expected));
        }
        Ok(actual)
    }

    /// Returns the server's direct `iroh` [`EndpointAddr`] for client/peer connections.
    pub fn endpoint_addr(&self) -> EndpointAddr {
        self.endpoint_addr.clone()
    }

    /// Returns the active outbound `QoS` budget controlling this server.
    pub fn qos_budget(&self) -> &Arc<UplinkQoSBudget> {
        &self.qos
    }
}

impl Drop for IrohBlobServer {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            if let Some(router) = self.router.take() {
                runtime.block_on(async move {
                    let _ =
                        tokio::time::timeout(std::time::Duration::from_secs(2), router.shutdown())
                            .await;
                });
            }
            runtime.shutdown_timeout(std::time::Duration::from_millis(500));
        }
    }
}

fn spawn_qos_event_sender(qos: Arc<UplinkQoSBudget>) -> EventSender {
    let mask = EventMask {
        throttle: ThrottleMode::Intercept,
        ..EventMask::DEFAULT
    };
    let (tx, mut rx) = EventSender::channel(64, mask);
    tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            if let ProviderMessage::Throttle(throttle_msg) = msg {
                let qos_task = Arc::clone(&qos);
                tokio::spawn(async move {
                    qos_task.pace_async(IROH_THROTTLE_CHUNK_BYTES).await;
                    let _ = throttle_msg.tx.send(Ok(())).await;
                });
            }
        }
    });
    tx
}

/// Client-side `iroh-blobs 0.105.0` provider fetching BLAKE3-verified blobs and byte ranges from
/// a dedicated server (`"Host"`) or opted-in room peer (`"Swarm"`).
pub struct IrohBlobProvider {
    label: &'static str,
    runtime: Option<Runtime>,
    endpoint: Option<Endpoint>,
    remote_addr: EndpointAddr,
    local_mem_store: MemStore,
    swarm_policy: SwarmPolicy,
}

impl std::fmt::Debug for IrohBlobProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IrohBlobProvider")
            .field("label", &self.label)
            .field("remote_id", &self.remote_addr.id)
            .field("swarm_policy", &self.swarm_policy)
            .finish_non_exhaustive()
    }
}

impl IrohBlobProvider {
    /// Connects a client-side `iroh-blobs` provider targeting `remote_addr`.
    ///
    /// Pass `label = "Host"` for the authoritative dedicated server or `"Swarm"` for an opted-in
    /// peer-to-peer room seeder.
    ///
    /// # Errors
    /// Returns [`AssetProviderError::Network`] if the client `iroh` endpoint cannot bind.
    pub fn connect(
        remote_addr: EndpointAddr,
        label: &'static str,
        swarm_policy: SwarmPolicy,
    ) -> Result<Self, AssetProviderError> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .thread_name("vane-iroh-blobs-cli")
            .build()
            .map_err(|e| AssetProviderError::Network(format!("create tokio runtime: {e}")))?;
        let (endpoint, local_mem_store) = runtime.block_on(async move {
            let endpoint = Endpoint::builder(iroh::endpoint::presets::Minimal)
                .bind()
                .await
                .map_err(|e| {
                    AssetProviderError::Network(format!("bind client iroh endpoint: {e}"))
                })?;
            Ok::<_, AssetProviderError>((endpoint, MemStore::new()))
        })?;

        Ok(Self {
            label,
            runtime: Some(runtime),
            endpoint: Some(endpoint),
            remote_addr,
            local_mem_store,
            swarm_policy,
        })
    }

    /// Returns whether this provider is currently permitted to serve peers under its [`SwarmPolicy`].
    pub const fn peer_seeding_allowed(&self) -> bool {
        self.swarm_policy.allow_peer_seeding()
    }

    fn fetch_verified_bytes(&self, hash: AssetHash) -> Result<Vec<u8>, AssetProviderError> {
        let Some(runtime) = self.runtime.as_ref() else {
            return Err(AssetProviderError::Network(
                "iroh client runtime already shut down".to_owned(),
            ));
        };
        let Some(endpoint) = self.endpoint.as_ref() else {
            return Err(AssetProviderError::Network(
                "iroh client endpoint already closed".to_owned(),
            ));
        };
        let endpoint = endpoint.clone();
        let addr = self.remote_addr.clone();
        let store = self.local_mem_store.clone();
        let iroh_hash = Hash::from_bytes(*hash.as_bytes());

        let bytes = runtime.block_on(async move {
            let conn = endpoint
                .connect(addr, iroh_blobs::ALPN)
                .await
                .map_err(|e| AssetProviderError::Network(format!("iroh connect: {e}")))?;

            let req = GetRequest::blob(iroh_hash);
            store
                .remote()
                .execute_get(conn, req)
                .await
                .map_err(|e| AssetProviderError::Network(format!("iroh-blobs get: {e}")))?;

            let data =
                store.blobs().get_bytes(iroh_hash).await.map_err(|e| {
                    AssetProviderError::Network(format!("read downloaded blob: {e}"))
                })?;
            Ok::<_, AssetProviderError>(data.to_vec())
        })?;

        if !hash.verify_bytes(&bytes) {
            return Err(AssetProviderError::CorruptPayload(hash));
        }
        Ok(bytes)
    }
}

impl Drop for IrohBlobProvider {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            if let Some(endpoint) = self.endpoint.take() {
                runtime.block_on(async move {
                    let _ =
                        tokio::time::timeout(std::time::Duration::from_secs(2), endpoint.close())
                            .await;
                });
            }
            runtime.shutdown_timeout(std::time::Duration::from_millis(500));
        }
    }
}

impl AssetProvider for IrohBlobProvider {
    fn source_label(&self) -> &'static str {
        self.label
    }

    fn fetch_blob(
        &self,
        hash: AssetHash,
        _priority: StreamingPriority,
    ) -> Result<Vec<u8>, AssetProviderError> {
        self.fetch_verified_bytes(hash)
    }

    fn fetch_range(
        &self,
        hash: AssetHash,
        range: ByteRange,
        _priority: StreamingPriority,
    ) -> Result<Vec<u8>, AssetProviderError> {
        let full = self.fetch_verified_bytes(hash)?;
        let start = usize::try_from(range.start)
            .map_err(|_| AssetProviderError::Network("range start overflow".to_owned()))?;
        let len = usize::try_from(range.len)
            .map_err(|_| AssetProviderError::Network("range len overflow".to_owned()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| AssetProviderError::Network("range end overflow".to_owned()))?;
        full.get(start..end)
            .map(<[u8]>::to_vec)
            .ok_or_else(|| AssetProviderError::Network("requested range out of bounds".to_owned()))
    }
}
