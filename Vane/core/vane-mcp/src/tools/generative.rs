//! Real Generative AI Ingestion Adapters (OpenAI-compatible + local ComfyUI/HTTP endpoints)
//! feeding received meshes, textures, and audio directly through Vane's `ingest_pipeline.rs`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::McpError;
use crate::ingest_pipeline::{
    IngestedAssetReport, ingest_audio_asset, ingest_mesh_asset, ingest_texture_asset,
};

/// Provider mode for generative HTTP inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema, Default)]
pub enum GenerativeProviderKind {
    /// OpenAI-compatible JSON endpoint (`/v1/...`).
    #[default]
    OpenAiCompatible,
    /// Local `ComfyUI` / local HTTP inference server.
    ComfyUiLocal,
}

/// HTTP endpoint & auth configuration for generative ingestion adapters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GenerativeEndpointConfig {
    /// Provider kind.
    pub provider: GenerativeProviderKind,
    /// Full HTTP/HTTPS URL of the generation endpoint.
    pub endpoint_url: String,
    /// Optional bearer token (empty for unauthenticated local inference).
    #[serde(default)]
    pub api_key: String,
}

#[derive(Debug, Serialize)]
struct GenerativePromptReq<'a> {
    prompt: &'a str,
    model: &'a str,
}

#[derive(Debug, Deserialize)]
struct GeneratedMeshPayload {
    positions: Vec<[f32; 3]>,
    #[serde(default)]
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct GeneratedTexturePayload {
    width: u32,
    height: u32,
    rgba_bytes: Vec<u8>,
}

#[derive(Debug, Deserialize)]
struct GeneratedAudioPayload {
    channels: u32,
    sample_rate_hz: u32,
    pcm_samples: Vec<f32>,
}

async fn post_json_and_read(
    cfg: &GenerativeEndpointConfig,
    prompt: &str,
    model: &str,
) -> Result<Vec<u8>, McpError> {
    let client = reqwest::Client::new();
    let body = serde_json::to_vec(&GenerativePromptReq { prompt, model })
        .map_err(|err| McpError::Network(err.to_string()))?;

    let mut req = client
        .post(&cfg.endpoint_url)
        .header("content-type", "application/json")
        .body(body);
    if !cfg.api_key.is_empty() {
        req = req.bearer_auth(&cfg.api_key);
    }

    let resp = req
        .send()
        .await
        .map_err(|err| McpError::Network(format!("generative HTTP POST failed: {err}")))?;
    if !resp.status().is_success() {
        return Err(McpError::Network(format!(
            "generative endpoint returned HTTP {}",
            resp.status()
        )));
    }
    resp.bytes()
        .await
        .map(|b| b.to_vec())
        .map_err(|err| McpError::Network(format!("failed reading generative body: {err}")))
}

/// Requests a 3D mesh from `cfg.endpoint_url` over HTTP and ingests it through `uvunwrap` ->
/// `vane-lod` (`meshopt-pure`) LOD0–LOD4 -> `oxijolt` collider -> `blake3` CAS.
///
/// # Errors
/// Returns [`McpError`] on HTTP transport failure, invalid JSON geometry, or ingestion error.
pub async fn generate_3d_mesh_http(
    cfg: &GenerativeEndpointConfig,
    prompt: &str,
    model: &str,
) -> Result<IngestedAssetReport, McpError> {
    let raw = post_json_and_read(cfg, prompt, model).await?;
    let payload: GeneratedMeshPayload = serde_json::from_slice(&raw)
        .map_err(|err| McpError::Ingest(format!("invalid generated mesh JSON: {err}")))?;
    ingest_mesh_asset(&payload.positions, &payload.normals, &payload.indices)
}

/// Requests a texture buffer from `cfg.endpoint_url` over HTTP and ingests it through KTX2/RGBA8
/// validation + `blake3` CAS.
///
/// # Errors
/// Returns [`McpError`] on HTTP failure or malformed texture dimensions.
pub async fn generate_texture_http(
    cfg: &GenerativeEndpointConfig,
    prompt: &str,
    model: &str,
) -> Result<IngestedAssetReport, McpError> {
    let raw = post_json_and_read(cfg, prompt, model).await?;
    let payload: GeneratedTexturePayload = serde_json::from_slice(&raw)
        .map_err(|err| McpError::Ingest(format!("invalid generated texture JSON: {err}")))?;
    ingest_texture_asset(&payload.rgba_bytes, payload.width, payload.height)
}

/// Requests generated audio PCM samples from `cfg.endpoint_url` over HTTP and feeds them through
/// `ebur128` `-16 LUFS` calibration + `blake3` CAS.
///
/// # Errors
/// Returns [`McpError`] on HTTP failure or invalid audio payload.
pub async fn generate_audio_http(
    cfg: &GenerativeEndpointConfig,
    prompt: &str,
    model: &str,
) -> Result<IngestedAssetReport, McpError> {
    let raw = post_json_and_read(cfg, prompt, model).await?;
    let payload: GeneratedAudioPayload = serde_json::from_slice(&raw)
        .map_err(|err| McpError::Ingest(format!("invalid generated audio JSON: {err}")))?;
    let (report, _pcm) = ingest_audio_asset(
        payload.channels,
        payload.sample_rate_hz,
        &payload.pcm_samples,
    )?;
    Ok(report)
}
