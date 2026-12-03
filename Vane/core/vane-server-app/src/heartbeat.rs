//! Ed25519-signed `30 s` server heartbeat client targeting `POST /v1/servers/heartbeat`.

use std::time::Duration;

use ed25519_dalek::SigningKey;
use vane_protocol::{
    AuthError, ServerHeartbeatPayload, SignedServerHeartbeat, current_unix_secs, encode_hex,
};

/// Default interval between Control Plane server directory heartbeats (`30 s`; directory TTL is
/// `90 s`).
pub const DEFAULT_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(30);

/// Default official Control Plane base URL.
pub const OFFICIAL_CONTROL_PLANE_URL: &str = "https://vane.sadaani.com";

/// Configuration for [`ServerHeartbeatClient`].
#[derive(Debug, Clone)]
pub struct HeartbeatConfig {
    /// Control Plane base URL (default `"https://vane.sadaani.com"`).
    pub control_plane_url: String,
    /// World `UUIDv7` hosted by this dedicated server.
    pub world_id: String,
    /// Human-readable server title.
    pub title: String,
    /// Geographic region label (e.g. `"me-central"`, `"eu-west"`).
    pub region: String,
    /// Searchable tags.
    pub tags: Vec<String>,
    /// Maximum players supported by this server.
    pub max_players: u32,
    /// Whether this server enforces Biscuit auth (`true`) or LAN `auth = "none"` (`false`).
    pub requires_biscuit_auth: bool,
}

/// Signs and submits periodic server directory heartbeats to `vane.sadaani.com/v1/servers/heartbeat`.
pub struct ServerHeartbeatClient {
    config: HeartbeatConfig,
    signing_key: SigningKey,
    http: reqwest::Client,
}

impl std::fmt::Debug for ServerHeartbeatClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServerHeartbeatClient")
            .field("control_plane_url", &self.config.control_plane_url)
            .field("endpoint_id", &self.endpoint_id_hex())
            .finish_non_exhaustive()
    }
}

impl ServerHeartbeatClient {
    /// Creates a new heartbeat client backed by the server's Ed25519 [`SigningKey`].
    ///
    /// # Errors
    /// Returns [`AuthError::Encoding`] if the HTTP client fails to initialize.
    pub fn new(config: HeartbeatConfig, signing_key: SigningKey) -> Result<Self, AuthError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(8))
            .user_agent("ProjectVaneServer/0.2.0-alpha.4")
            .build()
            .map_err(|e| AuthError::Encoding(format!("build heartbeat http client: {e}")))?;
        Ok(Self {
            config,
            signing_key,
            http,
        })
    }

    /// Returns this server's self-certifying lowercase hex Ed25519 `EndpointId`.
    pub fn endpoint_id_hex(&self) -> String {
        encode_hex(self.signing_key.verifying_key().as_bytes())
    }

    /// Builds and cryptographically signs a fresh [`SignedServerHeartbeat`] snapshot.
    ///
    /// # Errors
    /// Returns [`AuthError::Encoding`] if canonical CBOR serialization fails.
    pub fn build_signed_heartbeat(
        &self,
        players_online: u32,
    ) -> Result<SignedServerHeartbeat, AuthError> {
        let payload = ServerHeartbeatPayload {
            endpoint_id: self.endpoint_id_hex(),
            world_id: self.config.world_id.clone(),
            title: self.config.title.clone(),
            region: self.config.region.clone(),
            tags: self.config.tags.clone(),
            players_online,
            max_players: self.config.max_players,
            requires_biscuit_auth: self.config.requires_biscuit_auth,
            timestamp_unix: current_unix_secs(),
        };
        SignedServerHeartbeat::sign(payload, &self.signing_key)
    }

    /// Sends one signed heartbeat to `POST <control_plane_url>/v1/servers/heartbeat`.
    ///
    /// # Errors
    /// Returns [`AuthError::Encoding`] if signing or HTTP submission fails.
    pub async fn send_heartbeat(&self, players_online: u32) -> Result<(), AuthError> {
        let signed = self.build_signed_heartbeat(players_online)?;
        let url = format!(
            "{}/v1/servers/heartbeat",
            self.config.control_plane_url.trim_end_matches('/')
        );
        let body = serde_json::to_vec(&signed)
            .map_err(|e| AuthError::Encoding(format!("serialize heartbeat json: {e}")))?;
        let resp = self
            .http
            .post(&url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body)
            .send()
            .await
            .map_err(|e| AuthError::Encoding(format!("post heartbeat {url}: {e}")))?;
        if !resp.status().is_success() {
            return Err(AuthError::Encoding(format!(
                "heartbeat endpoint {url} returned HTTP {}",
                resp.status()
            )));
        }
        Ok(())
    }
}
