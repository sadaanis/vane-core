//! Abstraction seam over content-addressed asset fetching (`IrohBlobProvider` P2P swarming
//! and `Http3MirrorProvider` Cloudflare R2 byte-range mirrors).

use thiserror::Error;
use vane_protocol::{AssetHash, StreamingPriority};

/// Inclusive-start, exclusive-end byte range for `.ktx2` per-mip seek-table streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ByteRange {
    /// Start byte offset (inclusive).
    pub start: u64,
    /// Length in bytes (`> 0`).
    pub len: u64,
}

/// Errors returned while fetching content-addressed assets.
#[derive(Debug, Error)]
pub enum AssetProviderError {
    /// Requested BLAKE3 hash is not available from this provider.
    #[error("asset not found: {0}")]
    NotFound(AssetHash),
    /// Downloaded payload failed local BLAKE3 verification.
    #[error("asset {0} failed blake3 verification")]
    CorruptPayload(AssetHash),
    /// Remote source rejected or throttled the request.
    #[error("provider transport failure: {0}")]
    Network(String),
}

/// Priority-aware BLAKE3 chunk and byte-range asset fetcher.
pub trait AssetProvider: Send + Sync {
    /// Human-readable source badge shown in Client join overlay (e.g. `"R2 Mirror"`, `"Swarm"`, `"Host"`).
    fn source_label(&self) -> &'static str;

    /// Fetches and BLAKE3-verifies an entire immutable chunk at `priority`.
    ///
    /// # Errors
    /// Returns [`AssetProviderError`] if missing, unreachable, or corrupt.
    fn fetch_blob(
        &self,
        hash: AssetHash,
        priority: StreamingPriority,
    ) -> Result<Vec<u8>, AssetProviderError>;

    /// Fetches a specific byte range (used for `ktx2_slice_offset_len_desc_std` mip streaming).
    ///
    /// # Errors
    /// Returns [`AssetProviderError`] if the provider does not support range requests or fails.
    fn fetch_range(
        &self,
        hash: AssetHash,
        range: ByteRange,
        priority: StreamingPriority,
    ) -> Result<Vec<u8>, AssetProviderError>;
}
