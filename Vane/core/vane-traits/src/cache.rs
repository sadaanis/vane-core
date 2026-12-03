//! Abstraction seam over BLAKE3 content-addressed local caching (SSD LRU + `redb` on desktop,
//! OPFS / `IndexedDB` on WebGPU browsers).

use thiserror::Error;
use vane_protocol::AssetHash;

/// Composite key isolating Cranelift AOT `.cwasm` artifacts by engine version and CPU target.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AotCacheKey {
    /// Engine release `SemVer` string (e.g. `"0.1.0-alpha.1"`).
    pub engine_version: String,
    /// Host target architecture & CPU feature fingerprint (e.g. `"x86_64-linux-avx2"`).
    pub target_arch: String,
    /// BLAKE3 digest of the source `.wasm` component.
    pub module_hash: AssetHash,
}

/// Summary metrics for the Client Cache & Storage Manager UI.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Total bytes currently stored on disk.
    pub used_bytes: u64,
    /// Configured user cache cap in bytes (`4 GiB..=128 GiB`).
    pub capacity_bytes: u64,
    /// Bytes held by pinned favorite worlds excluded from LRU eviction.
    pub pinned_bytes: u64,
    /// Number of indexed BLAKE3 blobs.
    pub blob_count: u64,
}

/// Errors returned by a [`CacheStore`] backend.
#[derive(Debug, Error)]
pub enum CacheError {
    /// Data failed BLAKE3 cryptographic verification on write or read.
    #[error("blake3 integrity mismatch for asset {expected}")]
    IntegrityMismatch {
        /// Expected digest.
        expected: AssetHash,
    },
    /// Cache capacity is exhausted by pinned items and cannot evict further.
    #[error("cache capacity exhausted ({used} / {capacity} bytes)")]
    CapacityExhausted {
        /// Currently used bytes.
        used: u64,
        /// Configured cap in bytes.
        capacity: u64,
    },
    /// Underlying filesystem or database error.
    #[error("cache storage error: {0}")]
    Storage(String),
}

/// Persistent BLAKE3 content-addressed blob and AOT code cache abstraction.
pub trait CacheStore: Send + Sync {
    /// Returns `true` if `hash` is present in local cache.
    ///
    /// # Errors
    /// Returns [`CacheError::Storage`] on underlying cache index I/O failure.
    fn contains_blob(&self, hash: AssetHash) -> Result<bool, CacheError>;

    /// Reads and verifies blob bytes for `hash`, returning `Ok(None)` on cache miss.
    ///
    /// # Errors
    /// Returns [`CacheError::IntegrityMismatch`] if stored bytes do not match `hash`.
    fn get_blob(&self, hash: AssetHash) -> Result<Option<Vec<u8>>, CacheError>;

    /// Verifies `data` against `hash`, persists it, and runs atomic LRU eviction if over cap.
    ///
    /// # Errors
    /// Returns [`CacheError::IntegrityMismatch`] if `data` does not hash to `hash`.
    fn put_blob(&self, hash: AssetHash, data: &[u8]) -> Result<(), CacheError>;

    /// Reads a host-local Cranelift AOT `.cwasm` artifact matching `key`, if cached.
    ///
    /// # Errors
    /// Returns [`CacheError::Storage`] on underlying cache read failure.
    fn get_aot_module(&self, key: &AotCacheKey) -> Result<Option<Vec<u8>>, CacheError>;

    /// Persists a locally compiled Cranelift AOT `.cwasm` artifact under `key`.
    ///
    /// # Errors
    /// Returns [`CacheError::Storage`] if the AOT cache cannot write the file.
    fn put_aot_module(&self, key: &AotCacheKey, cwasm_bytes: &[u8]) -> Result<(), CacheError>;

    /// Pins or unpins a world's asset set so LRU eviction skips favorite worlds.
    ///
    /// # Errors
    /// Returns [`CacheError::Storage`] if updating pin metadata fails.
    fn set_world_pinned(&self, world_id: &str, pinned: bool) -> Result<(), CacheError>;

    /// Returns current cache storage telemetry.
    ///
    /// # Errors
    /// Returns [`CacheError::Storage`] if reading cache index statistics fails.
    fn stats(&self) -> Result<CacheStats, CacheError>;
}
