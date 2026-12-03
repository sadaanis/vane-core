//! Quota-enforced ACID server key-value & Compare-And-Swap persistence (`redb 5.0.1`).
//!
//! Workload separation policy:
//! - `redb` owns all ACID Compare-And-Swap datastores, player saves, and entitlements (`~1.4 µs`
//!   point reads, crash-safe B+tree transactions).
//! - Write-heavy append/chunk delta logs (`fjall`) are intentionally deferred until chunk
//!   persistence is introduced in later phases.

pub mod quota;
pub mod redb_store;

pub use quota::{StorageError, StorageQuotaConfig};
pub use redb_store::{RedbWorldStore, StoredRecord};
