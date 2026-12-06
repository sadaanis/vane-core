//! Async & synchronous HTTP client bridging `vane:game/platform` into the Control Plane
//! (`/v1/datastores`, `/v1/parties`, `/v1/matchmake`).

use std::collections::BTreeMap;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use vane_wasm_host::WitCasEntry;

/// Errors returned by [`PlatformClient`].
#[derive(Debug, Error)]
pub enum PlatformError {
    /// Underlying HTTP transport error.
    #[error("platform HTTP error: {0}")]
    Http(#[from] reqwest::Error),
    /// Compare-And-Swap write rejected (`409 Conflict`) because another server wrote first.
    #[error("CAS version conflict (server currently at version {current_version})")]
    CasConflict {
        /// Authoritative version currently stored on the Control Plane.
        current_version: u64,
    },
    /// Unexpected non-success HTTP status code from the Control Plane.
    #[error("control plane returned HTTP {status}: {body}")]
    ServerError {
        /// HTTP status code.
        status: u16,
        /// Server diagnostic body.
        body: String,
    },
    /// Failed to decode base64 datastore payload.
    #[error("invalid base64 payload from control plane: {0}")]
    InvalidBase64(#[from] base64::DecodeError),
}

/// Wire payload returned by `GET /v1/datastores/{namespace}/{key}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatastoreGetResponse {
    /// Namespace identifier.
    pub namespace: String,
    /// Record key.
    pub key: String,
    /// Monotonic CAS version (`>= 1`).
    pub version: u64,
    /// Base64-encoded binary payload.
    pub value_b64: String,
}

/// Wire payload returned by `POST /v1/parties` & `GET /v1/parties/{party_id}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartyInfo {
    /// Unique party identifier.
    pub party_id: String,
    /// Party leader user ID.
    pub leader_id: String,
    /// Short invite code for joining.
    pub invite_code: String,
    /// Synchronized list of member user IDs.
    pub members: Vec<String>,
    /// Assigned game server endpoint ID once matchmade.
    pub assigned_server_endpoint: Option<String>,
}

/// Matchmaking ticket returned by `POST /v1/matchmake`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchmakeResult {
    /// Unique matchmaking ticket ID.
    pub ticket_id: String,
    /// Ticket status (`"matched"`).
    pub status: String,
    /// Selected server's `iroh` `EndpointId`.
    pub server_endpoint_id: String,
    /// Selected server region.
    pub region: String,
    /// Optional synchronized party ID.
    pub party_id: Option<String>,
    /// All player IDs assigned together onto `server_endpoint_id`.
    pub assigned_members: Vec<String>,
    /// Computed Elo bucket label.
    pub elo_bucket: i32,
}

/// HTTP client targeting `https://vane.sadaani.com` (or local test Control Plane URL).
#[derive(Debug, Clone)]
pub struct PlatformClient {
    base_url: String,
    http: reqwest::Client,
}

impl Default for PlatformClient {
    fn default() -> Self {
        Self::new("https://vane.sadaani.com")
    }
}

impl PlatformClient {
    /// Creates a new Control Plane client targeting `base_url`.
    pub fn new(base_url: impl Into<String>) -> Self {
        let base_url = base_url.into().trim_end_matches('/').to_owned();
        Self {
            base_url,
            http: reqwest::Client::new(),
        }
    }

    /// Reads an atomic CAS datastore entry (`GET /v1/datastores/{namespace}/{key}`).
    ///
    /// # Errors
    /// Returns [`PlatformError`] if the request fails or the server returns a non-404 error.
    pub async fn datastore_get(
        &self,
        namespace: &str,
        key: &str,
    ) -> Result<Option<WitCasEntry>, PlatformError> {
        let url = format!("{}/v1/datastores/{namespace}/{key}", self.base_url);
        let resp = self.http.get(url).send().await?;
        if resp.status() == StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(PlatformError::ServerError { status, body });
        }
        let parsed: DatastoreGetResponse = resp.json().await?;
        let value = BASE64.decode(parsed.value_b64.as_bytes())?;
        Ok(Some(WitCasEntry {
            version: parsed.version,
            value,
        }))
    }

    /// Performs an atomic CAS write (`PUT /v1/datastores/{namespace}/{key}`).
    ///
    /// Pass `expected_version == 0` for create-if-absent semantics.
    ///
    /// # Errors
    /// Returns [`PlatformError::CasConflict`] on HTTP `409`, or [`PlatformError`] on failure.
    pub async fn datastore_cas_put(
        &self,
        namespace: &str,
        key: &str,
        expected_version: u64,
        value: &[u8],
    ) -> Result<u64, PlatformError> {
        #[derive(Serialize)]
        struct Body {
            expected_version: u64,
            value_b64: String,
        }
        #[derive(Deserialize)]
        struct OkResp {
            version: u64,
        }
        #[derive(Deserialize)]
        struct ConflictResp {
            current_version: u64,
        }

        let url = format!("{}/v1/datastores/{namespace}/{key}", self.base_url);
        let resp = self
            .http
            .put(url)
            .json(&Body {
                expected_version,
                value_b64: BASE64.encode(value),
            })
            .send()
            .await?;

        if resp.status() == StatusCode::CONFLICT {
            let conflict: ConflictResp = resp.json().await?;
            return Err(PlatformError::CasConflict {
                current_version: conflict.current_version,
            });
        }
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(PlatformError::ServerError { status, body });
        }
        let ok: OkResp = resp.json().await?;
        Ok(ok.version)
    }

    /// Creates a new persistent party (`POST /v1/parties`).
    ///
    /// # Errors
    /// Returns [`PlatformError`] if the Control Plane rejects or fails the request.
    pub async fn create_party(&self, leader_id: &str) -> Result<PartyInfo, PlatformError> {
        #[derive(Serialize)]
        struct Req<'a> {
            leader_id: &'a str,
        }
        let resp = self
            .http
            .post(format!("{}/v1/parties", self.base_url))
            .json(&Req { leader_id })
            .send()
            .await?;
        parse_json_or_err(resp).await
    }

    /// Joins an existing party (`POST /v1/parties/{party_id}/join`).
    ///
    /// # Errors
    /// Returns [`PlatformError`] on invalid invite code, missing party, or network error.
    pub async fn join_party(
        &self,
        party_id: &str,
        player_id: &str,
        invite_code: &str,
    ) -> Result<PartyInfo, PlatformError> {
        #[derive(Serialize)]
        struct Req<'a> {
            player_id: &'a str,
            invite_code: &'a str,
        }
        let resp = self
            .http
            .post(format!("{}/v1/parties/{party_id}/join", self.base_url))
            .json(&Req {
                player_id,
                invite_code,
            })
            .send()
            .await?;
        parse_json_or_err(resp).await
    }

    /// Requests Elo & latency-bucket regional matchmaking (`POST /v1/matchmake`).
    ///
    /// # Errors
    /// Returns [`PlatformError`] if no eligible server has capacity or the request fails.
    pub async fn request_matchmake(
        &self,
        world_id: &str,
        player_id: &str,
        party_id: Option<&str>,
        elo: Option<i32>,
        region_hint: Option<&str>,
        latency_ms_by_region: BTreeMap<String, u32>,
    ) -> Result<MatchmakeResult, PlatformError> {
        #[derive(Serialize)]
        struct Req<'a> {
            world_id: &'a str,
            player_id: &'a str,
            party_id: Option<&'a str>,
            elo: Option<i32>,
            region_hint: Option<&'a str>,
            latency_ms_by_region: BTreeMap<String, u32>,
        }
        let resp = self
            .http
            .post(format!("{}/v1/matchmake", self.base_url))
            .json(&Req {
                world_id,
                player_id,
                party_id,
                elo,
                region_hint,
                latency_ms_by_region,
            })
            .send()
            .await?;
        parse_json_or_err(resp).await
    }

    /// Executes an async future synchronously for synchronous Wasmtime WIT host calls.
    pub(crate) fn block_on_sync<F, T>(fut: F) -> Result<T, String>
    where
        F: std::future::Future<Output = Result<T, PlatformError>>,
    {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            tokio::task::block_in_place(|| handle.block_on(fut)).map_err(|e| e.to_string())
        } else {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?;
            rt.block_on(fut).map_err(|e| e.to_string())
        }
    }
}

async fn parse_json_or_err<T: for<'de> Deserialize<'de>>(
    resp: reqwest::Response,
) -> Result<T, PlatformError> {
    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        return Err(PlatformError::ServerError { status, body });
    }
    Ok(resp.json().await?)
}
