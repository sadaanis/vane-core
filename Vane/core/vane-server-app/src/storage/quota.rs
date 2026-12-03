//! Hard key/value size ceilings and per-world disk quota enforcement for server persistence.

use thiserror::Error;
use vane_protocol::{DEFAULT_WORLD_QUOTA_BYTES, MAX_SAVE_KEY_BYTES, MAX_SAVE_VALUE_BYTES};

/// Configurable quota bounds enforced atomically on every [`crate::storage::RedbWorldStore`] write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StorageQuotaConfig {
    /// Maximum key length in bytes (default `256 B`).
    pub max_key_bytes: usize,
    /// Maximum single value payload length in bytes (default `64 KiB`).
    pub max_value_bytes: usize,
    /// Hard total byte quota per `world_id` across keys and encoded envelopes (default `512 MiB`).
    pub max_world_bytes: u64,
}

impl Default for StorageQuotaConfig {
    fn default() -> Self {
        Self {
            max_key_bytes: MAX_SAVE_KEY_BYTES,
            max_value_bytes: MAX_SAVE_VALUE_BYTES,
            max_world_bytes: DEFAULT_WORLD_QUOTA_BYTES,
        }
    }
}

/// Errors returned by quota-enforced ACID server storage operations.
#[derive(Debug, Error)]
pub enum StorageError {
    /// Key or world identifier failed protocol validation.
    #[error("invalid save key or envelope: {0}")]
    InvalidProtocol(#[from] vane_protocol::SaveKeyError),
    /// Key length exceeded configured ceiling.
    #[error("key length {actual} exceeds maximum {max} bytes")]
    KeyTooLarge {
        /// Actual key byte length.
        actual: usize,
        /// Configured key byte ceiling.
        max: usize,
    },
    /// Value payload length exceeded configured ceiling.
    #[error("value length {actual} exceeds maximum {max} bytes")]
    ValueTooLarge {
        /// Actual payload byte length.
        actual: usize,
        /// Configured value byte ceiling.
        max: usize,
    },
    /// Per-world disk quota would be exceeded by this write.
    #[error("world '{world_id}' storage quota exceeded ({projected} > {limit} bytes)")]
    WorldQuotaExceeded {
        /// Target world identifier.
        world_id: String,
        /// Projected total byte usage after the write.
        projected: u64,
        /// Hard configured byte limit.
        limit: u64,
    },
    /// Atomic Compare-And-Swap precondition failed.
    #[error("compare-and-swap mismatch (expected version {expected:?}, actual {actual:?})")]
    CasMismatch {
        /// Version expected by caller (`None` means key must not exist).
        expected: Option<u64>,
        /// Actual committed version currently in `redb`.
        actual: Option<u64>,
    },
    /// Stored record bytes were corrupted or truncated.
    #[error("corrupt stored record: {0}")]
    CorruptRecord(String),
    /// Underlying `redb` ACID database or transaction error.
    #[error("redb storage error: {0}")]
    Redb(String),
}
