//! Persistent `redb 5.0.1` shader quarantine store & runtime `wgpu::DeviceLost` TDR trap.
//!
//! When a GPU driver TDR (`wgpu::DeviceLost`) fires during gameplay, [`DeviceLostTrap`] immediately
//! records the offending shader's BLAKE3 [`AssetHash`] into [`ShaderQuarantineStore`] (durable
//! ACID `redb` database) and emits a [`QuarantineIncident`] transitioning the Client UX Shell out
//! of the match and directly into the top-camera Quarantine Modal.

use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use vane_protocol::AssetHash;

use crate::ShaderGuardError;

const QUARANTINE_TABLE: TableDefinition<&[u8], &[u8]> =
    TableDefinition::new("vane_shader_quarantine_v1");

/// Persistent metadata describing why a shader BLAKE3 hash was locally quarantined.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantineRecord {
    /// BLAKE3 hash of the offending shader asset.
    pub shader_hash_hex: String,
    /// Human-readable reason (e.g. `wgpu::DeviceLost (TDR)` or static violation).
    pub reason: String,
    /// Optional experience/world ID active when the fault occurred.
    pub world_id: Option<String>,
    /// Unix timestamp in seconds when quarantined.
    pub quarantined_at_unix: u64,
}

/// Durable ACID `redb 5.0.1` local blocklist of quarantined shader BLAKE3 hashes.
pub struct ShaderQuarantineStore {
    db: Database,
}

impl ShaderQuarantineStore {
    /// Opens or creates the persistent quarantine database at `path`.
    ///
    /// # Errors
    /// Returns [`ShaderGuardError::QuarantineStorage`] if `redb` cannot open or initialize the file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ShaderGuardError> {
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|err| {
                ShaderGuardError::QuarantineStorage(format!("create quarantine dir: {err}"))
            })?;
        }
        let db = Database::create(path.as_ref())
            .map_err(|err| ShaderGuardError::QuarantineStorage(format!("redb open: {err}")))?;
        let write_txn = db.begin_write().map_err(|err| {
            ShaderGuardError::QuarantineStorage(format!("redb begin_write: {err}"))
        })?;
        {
            let _ = write_txn.open_table(QUARANTINE_TABLE).map_err(|err| {
                ShaderGuardError::QuarantineStorage(format!("redb init table: {err}"))
            })?;
        }
        write_txn
            .commit()
            .map_err(|err| ShaderGuardError::QuarantineStorage(format!("redb commit: {err}")))?;
        Ok(Self { db })
    }

    /// Persists `shader_hash` to the local quarantine blocklist inside an ACID transaction.
    ///
    /// # Errors
    /// Returns [`ShaderGuardError::QuarantineStorage`] if serialization or commit fails.
    pub fn quarantine_shader(
        &self,
        shader_hash: AssetHash,
        reason: impl Into<String>,
        world_id: Option<String>,
    ) -> Result<QuarantineRecord, ShaderGuardError> {
        let now_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let record = QuarantineRecord {
            shader_hash_hex: shader_hash.to_string(),
            reason: reason.into(),
            world_id,
            quarantined_at_unix: now_unix,
        };
        let encoded = serde_json::to_vec(&record).map_err(|err| {
            ShaderGuardError::QuarantineStorage(format!("serialize record: {err}"))
        })?;

        let write_txn = self.db.begin_write().map_err(|err| {
            ShaderGuardError::QuarantineStorage(format!("redb begin_write: {err}"))
        })?;
        {
            let mut table = write_txn.open_table(QUARANTINE_TABLE).map_err(|err| {
                ShaderGuardError::QuarantineStorage(format!("redb open_table: {err}"))
            })?;
            table
                .insert(shader_hash.as_bytes().as_slice(), encoded.as_slice())
                .map_err(|err| {
                    ShaderGuardError::QuarantineStorage(format!("redb insert: {err}"))
                })?;
        }
        write_txn
            .commit()
            .map_err(|err| ShaderGuardError::QuarantineStorage(format!("redb commit: {err}")))?;
        Ok(record)
    }

    /// Returns `true` if `shader_hash` is currently quarantined on this device.
    ///
    /// # Errors
    /// Returns [`ShaderGuardError::QuarantineStorage`] on read failure.
    pub fn is_quarantined(&self, shader_hash: AssetHash) -> Result<bool, ShaderGuardError> {
        Ok(self.get_record(shader_hash)?.is_some())
    }

    /// Looks up the full [`QuarantineRecord`] for `shader_hash` if present.
    ///
    /// # Errors
    /// Returns [`ShaderGuardError::QuarantineStorage`] on read or JSON decode failure.
    pub fn get_record(
        &self,
        shader_hash: AssetHash,
    ) -> Result<Option<QuarantineRecord>, ShaderGuardError> {
        let read_txn = self.db.begin_read().map_err(|err| {
            ShaderGuardError::QuarantineStorage(format!("redb begin_read: {err}"))
        })?;
        let table = read_txn.open_table(QUARANTINE_TABLE).map_err(|err| {
            ShaderGuardError::QuarantineStorage(format!("redb open_table: {err}"))
        })?;
        let Some(guard) = table
            .get(shader_hash.as_bytes().as_slice())
            .map_err(|err| ShaderGuardError::QuarantineStorage(format!("redb get: {err}")))?
        else {
            return Ok(None);
        };
        let record: QuarantineRecord = serde_json::from_slice(guard.value()).map_err(|err| {
            ShaderGuardError::QuarantineStorage(format!("decode quarantine record: {err}"))
        })?;
        Ok(Some(record))
    }

    /// Lists all locally quarantined shaders.
    ///
    /// # Errors
    /// Returns [`ShaderGuardError::QuarantineStorage`] on table scan failure.
    pub fn list_all(&self) -> Result<Vec<QuarantineRecord>, ShaderGuardError> {
        let read_txn = self.db.begin_read().map_err(|err| {
            ShaderGuardError::QuarantineStorage(format!("redb begin_read: {err}"))
        })?;
        let table = read_txn.open_table(QUARANTINE_TABLE).map_err(|err| {
            ShaderGuardError::QuarantineStorage(format!("redb open_table: {err}"))
        })?;
        let mut records = Vec::new();
        for entry in table
            .iter()
            .map_err(|err| ShaderGuardError::QuarantineStorage(format!("redb iter: {err}")))?
        {
            let (_k, v) = entry
                .map_err(|err| ShaderGuardError::QuarantineStorage(format!("redb entry: {err}")))?;
            let rec: QuarantineRecord = serde_json::from_slice(v.value()).map_err(|err| {
                ShaderGuardError::QuarantineStorage(format!("decode record: {err}"))
            })?;
            records.push(rec);
        }
        Ok(records)
    }

    /// Removes `shader_hash` from the quarantine blocklist (e.g. after creator publishes fixed hash).
    ///
    /// # Errors
    /// Returns [`ShaderGuardError::QuarantineStorage`] on delete/commit failure.
    pub fn remove(&self, shader_hash: AssetHash) -> Result<bool, ShaderGuardError> {
        let write_txn = self.db.begin_write().map_err(|err| {
            ShaderGuardError::QuarantineStorage(format!("redb begin_write: {err}"))
        })?;
        let removed = {
            let mut table = write_txn.open_table(QUARANTINE_TABLE).map_err(|err| {
                ShaderGuardError::QuarantineStorage(format!("redb open_table: {err}"))
            })?;
            table
                .remove(shader_hash.as_bytes().as_slice())
                .map_err(|err| ShaderGuardError::QuarantineStorage(format!("redb remove: {err}")))?
                .is_some()
        };
        write_txn
            .commit()
            .map_err(|err| ShaderGuardError::QuarantineStorage(format!("redb commit: {err}")))?;
        Ok(removed)
    }
}

/// Reason passed by `wgpu`'s device-lost callback or synthetic test harness into [`DeviceLostTrap`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceLostEvent {
    /// BLAKE3 hash of the active creator shader suspected of triggering the TDR.
    pub offending_shader: AssetHash,
    /// Optional world/experience identifier.
    pub world_id: Option<String>,
    /// Driver-reported diagnostic message.
    pub driver_message: String,
}

/// Result produced by [`DeviceLostTrap::handle_device_lost`] instructing the client shell to exit
/// the active match immediately and display the Quarantine Modal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuarantineIncident {
    /// Persisted ACID quarantine record stored in `redb`.
    pub record: QuarantineRecord,
    /// Always `true`: signals the client runtime to tear down the active match session immediately.
    pub exit_match_immediately: bool,
    /// Always `true`: signals the isolated host overlay to open the Quarantine Modal.
    pub open_quarantine_modal: bool,
}

/// Runtime GPU driver TDR (`wgpu::DeviceLost`) trap bridging `wgpu` faults to durable `redb`
/// shader quarantine and client recovery UI.
pub struct DeviceLostTrap {
    store: ShaderQuarantineStore,
}

impl DeviceLostTrap {
    /// Creates a trap backed by `store`.
    pub const fn new(store: ShaderQuarantineStore) -> Self {
        Self { store }
    }

    /// Handles a real or synthetic `wgpu::DeviceLost` event:
    /// 1. Immediately persists the offending shader's BLAKE3 hash into `redb`.
    /// 2. Returns a [`QuarantineIncident`] instructing the Client UX Shell to exit the match and
    ///    present the Quarantine/Report modal.
    ///
    /// # Errors
    /// Returns [`ShaderGuardError::QuarantineStorage`] if `redb` persistence fails.
    pub fn handle_device_lost(
        &self,
        event: &DeviceLostEvent,
    ) -> Result<QuarantineIncident, ShaderGuardError> {
        let reason = format!("wgpu::DeviceLost (GPU TDR): {}", event.driver_message);
        let record =
            self.store
                .quarantine_shader(event.offending_shader, reason, event.world_id.clone())?;
        Ok(QuarantineIncident {
            record,
            exit_match_immediately: true,
            open_quarantine_modal: true,
        })
    }

    /// Returns a reference to the underlying persistent [`ShaderQuarantineStore`].
    pub const fn store(&self) -> &ShaderQuarantineStore {
        &self.store
    }
}
