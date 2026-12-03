//! Pure-Rust ACID B+tree KV & Compare-And-Swap datastore backed by `redb 5.0.1`.
//!
//! Layout inside `redb`:
//! - `KV_TABLE`: `composite_key(world_id \0 scope \0 key)` -> `[u64 cas_version_le][SaveValueEnvelope]`
//! - `QUOTA_TABLE`: `world_id (&str)` -> `used_bytes (u64)` updated atomically in the same
//!   `WriteTransaction` so quota accounting is crash-safe and never drifts.

use std::path::Path;

use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use vane_protocol::{SaveRecordKey, SaveScope, SaveValueEnvelope};

use crate::storage::quota::{StorageError, StorageQuotaConfig};

const KV_TABLE: TableDefinition<&[u8], &[u8]> = TableDefinition::new("vane_world_kv_v1");
const QUOTA_TABLE: TableDefinition<&str, u64> = TableDefinition::new("vane_world_quota_v1");

/// Committed record returned from [`RedbWorldStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredRecord {
    /// Monotonic per-key Compare-And-Swap version (`1` on first insert, incremented on every update).
    pub version: u64,
    /// Creator-defined `schema_v` migration tag from [`SaveValueEnvelope`].
    pub schema_v: u32,
    /// Raw stored payload bytes (`<= 64 KiB`).
    pub payload: Vec<u8>,
}

impl StoredRecord {
    fn encode(&self) -> Result<Vec<u8>, StorageError> {
        let env = SaveValueEnvelope::try_new(self.schema_v, self.payload.clone())?;
        let env_bytes = env.encode();
        let mut out = Vec::with_capacity(8 + env_bytes.len());
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&env_bytes);
        Ok(out)
    }

    fn decode(bytes: &[u8]) -> Result<Self, StorageError> {
        if bytes.len() < 14 {
            return Err(StorageError::CorruptRecord(format!(
                "record length {} < 14 bytes",
                bytes.len()
            )));
        }
        let version = u64::from_le_bytes(
            bytes[0..8]
                .try_into()
                .map_err(|_| StorageError::CorruptRecord("version slice error".to_owned()))?,
        );
        let env = SaveValueEnvelope::decode(&bytes[8..])?;
        Ok(Self {
            version,
            schema_v: env.schema_v,
            payload: env.payload,
        })
    }
}

#[derive(Debug, Clone, Copy)]
enum CasCondition {
    Unconditional,
    MustMatch(Option<u64>),
}

/// Crash-safe ACID `redb 5.0.1` KV & Compare-And-Swap store with per-world byte quotas and
/// `schema_v` migration envelopes.
pub struct RedbWorldStore {
    db: Database,
    quota: StorageQuotaConfig,
}

impl RedbWorldStore {
    /// Opens or creates an ACID `redb` datastore at `path`, ensuring tables exist cleanly after
    /// restart or crash recovery.
    ///
    /// # Errors
    /// Returns [`StorageError::Redb`] if file open/creation or initial transaction fails.
    pub fn open(path: impl AsRef<Path>, quota: StorageQuotaConfig) -> Result<Self, StorageError> {
        let db = Database::create(path)
            .map_err(|err| StorageError::Redb(format!("open failed: {err}")))?;
        let write_txn = db
            .begin_write()
            .map_err(|err| StorageError::Redb(format!("begin_write init failed: {err}")))?;
        {
            let _ = write_txn
                .open_table(KV_TABLE)
                .map_err(|err| StorageError::Redb(format!("open KV_TABLE failed: {err}")))?;
            let _ = write_txn
                .open_table(QUOTA_TABLE)
                .map_err(|err| StorageError::Redb(format!("open QUOTA_TABLE failed: {err}")))?;
        }
        write_txn
            .commit()
            .map_err(|err| StorageError::Redb(format!("init commit failed: {err}")))?;

        Ok(Self { db, quota })
    }

    /// Reads a scoped record under `(world_id, scope, key)`.
    ///
    /// # Errors
    /// Returns [`StorageError`] on invalid key, corrupt envelope, or `redb` read error.
    pub fn get(
        &self,
        world_id: &str,
        scope: SaveScope,
        key: &[u8],
    ) -> Result<Option<StoredRecord>, StorageError> {
        let composite = self.encode_validated_key(world_id, scope, key)?;
        let read_txn = self
            .db
            .begin_read()
            .map_err(|err| StorageError::Redb(format!("begin_read failed: {err}")))?;
        let table = read_txn
            .open_table(KV_TABLE)
            .map_err(|err| StorageError::Redb(format!("open_table read failed: {err}")))?;
        match table
            .get(composite.as_slice())
            .map_err(|err| StorageError::Redb(format!("get failed: {err}")))?
        {
            Some(guard) => Ok(Some(StoredRecord::decode(guard.value())?)),
            None => Ok(None),
        }
    }

    /// Unconditionally writes `(schema_v, payload)` under `(world_id, scope, key)` inside a single
    /// ACID transaction, enforcing key/value ceilings and per-world disk quota.
    ///
    /// Returns the new monotonic CAS version (`>= 1`).
    ///
    /// # Errors
    /// Returns [`StorageError`] if key/value size or world quota is exceeded, or `redb` fails.
    pub fn put(
        &self,
        world_id: &str,
        scope: SaveScope,
        key: &[u8],
        schema_v: u32,
        payload: Vec<u8>,
    ) -> Result<u64, StorageError> {
        self.write_inner(
            world_id,
            scope,
            key,
            CasCondition::Unconditional,
            schema_v,
            payload,
        )
    }

    /// Executes an atomic ACID Compare-And-Swap under `(world_id, scope, key)`:
    /// - `expected_version == None`: succeeds ONLY if the key does not yet exist (writes version `1`).
    /// - `expected_version == Some(v)`: succeeds ONLY if current version equals `v` (writes `v + 1`).
    ///
    /// Enforces all key/value size limits and hard per-world byte quotas atomically inside the
    /// same `WriteTransaction`.
    ///
    /// # Errors
    /// Returns [`StorageError::CasMismatch`] if the precondition fails, or quota/validation/DB errors.
    pub fn compare_and_swap(
        &self,
        world_id: &str,
        scope: SaveScope,
        key: &[u8],
        expected_version: Option<u64>,
        schema_v: u32,
        payload: Vec<u8>,
    ) -> Result<u64, StorageError> {
        self.write_inner(
            world_id,
            scope,
            key,
            CasCondition::MustMatch(expected_version),
            schema_v,
            payload,
        )
    }

    /// Deletes a record and atomically reclaims its bytes from the world's quota accounting.
    ///
    /// Returns `true` if a record existed and was removed.
    ///
    /// # Errors
    /// Returns [`StorageError`] on invalid key or `redb` error.
    pub fn delete(
        &self,
        world_id: &str,
        scope: SaveScope,
        key: &[u8],
    ) -> Result<bool, StorageError> {
        let composite = self.encode_validated_key(world_id, scope, key)?;
        let write_txn = self
            .db
            .begin_write()
            .map_err(|err| StorageError::Redb(format!("begin_write delete failed: {err}")))?;
        let removed_bytes: u64 = {
            let mut kv = write_txn
                .open_table(KV_TABLE)
                .map_err(|err| StorageError::Redb(format!("open KV_TABLE failed: {err}")))?;
            let prev = kv
                .remove(composite.as_slice())
                .map_err(|err| StorageError::Redb(format!("remove failed: {err}")))?;
            if let Some(old) = prev {
                let bytes = u64::try_from(composite.len() + old.value().len()).unwrap_or(u64::MAX);
                let mut qtable = write_txn
                    .open_table(QUOTA_TABLE)
                    .map_err(|err| StorageError::Redb(format!("open QUOTA_TABLE failed: {err}")))?;
                let cur = qtable
                    .get(world_id)
                    .map_err(|err| StorageError::Redb(format!("quota get failed: {err}")))?
                    .map_or(0, |g| g.value());
                let updated = cur.saturating_sub(bytes);
                qtable
                    .insert(world_id, updated)
                    .map_err(|err| StorageError::Redb(format!("quota update failed: {err}")))?;
                bytes
            } else {
                0
            }
        };
        write_txn
            .commit()
            .map_err(|err| StorageError::Redb(format!("delete commit failed: {err}")))?;
        Ok(removed_bytes > 0)
    }

    /// Returns the exact committed byte usage currently accounted against `world_id`.
    ///
    /// # Errors
    /// Returns [`StorageError::Redb`] on read transaction failure.
    pub fn world_used_bytes(&self, world_id: &str) -> Result<u64, StorageError> {
        let read_txn = self
            .db
            .begin_read()
            .map_err(|err| StorageError::Redb(format!("begin_read failed: {err}")))?;
        let qtable = read_txn
            .open_table(QUOTA_TABLE)
            .map_err(|err| StorageError::Redb(format!("open QUOTA_TABLE failed: {err}")))?;
        Ok(qtable
            .get(world_id)
            .map_err(|err| StorageError::Redb(format!("quota get failed: {err}")))?
            .map_or(0, |g| g.value()))
    }

    /// Atomically migrates a stored record to `target_schema_v` via `migrate_fn` if its current
    /// `schema_v < target_schema_v`, using Compare-And-Swap semantics.
    ///
    /// # Errors
    /// Returns [`StorageError`] if reading, validating, or writing the migrated record fails.
    pub fn migrate_record<F>(
        &self,
        world_id: &str,
        scope: SaveScope,
        key: &[u8],
        target_schema_v: u32,
        migrate_fn: F,
    ) -> Result<Option<StoredRecord>, StorageError>
    where
        F: FnOnce(u32, &[u8]) -> Vec<u8>,
    {
        let Some(existing) = self.get(world_id, scope.clone(), key)? else {
            return Ok(None);
        };
        if existing.schema_v >= target_schema_v {
            return Ok(Some(existing));
        }
        let migrated_payload = migrate_fn(existing.schema_v, &existing.payload);
        let new_version = self.compare_and_swap(
            world_id,
            scope,
            key,
            Some(existing.version),
            target_schema_v,
            migrated_payload.clone(),
        )?;
        Ok(Some(StoredRecord {
            version: new_version,
            schema_v: target_schema_v,
            payload: migrated_payload,
        }))
    }

    fn encode_validated_key(
        &self,
        world_id: &str,
        scope: SaveScope,
        key: &[u8],
    ) -> Result<Vec<u8>, StorageError> {
        if key.len() > self.quota.max_key_bytes {
            return Err(StorageError::KeyTooLarge {
                actual: key.len(),
                max: self.quota.max_key_bytes,
            });
        }
        let record_key = SaveRecordKey::try_new(world_id, scope, key.to_vec())?;
        Ok(record_key.encode_composite())
    }

    fn write_inner(
        &self,
        world_id: &str,
        scope: SaveScope,
        key: &[u8],
        cas: CasCondition,
        schema_v: u32,
        payload: Vec<u8>,
    ) -> Result<u64, StorageError> {
        if payload.len() > self.quota.max_value_bytes {
            return Err(StorageError::ValueTooLarge {
                actual: payload.len(),
                max: self.quota.max_value_bytes,
            });
        }
        let composite = self.encode_validated_key(world_id, scope, key)?;

        let write_txn = self
            .db
            .begin_write()
            .map_err(|err| StorageError::Redb(format!("begin_write failed: {err}")))?;

        let new_version = {
            let mut kv = write_txn
                .open_table(KV_TABLE)
                .map_err(|err| StorageError::Redb(format!("open KV_TABLE failed: {err}")))?;
            let mut qtable = write_txn
                .open_table(QUOTA_TABLE)
                .map_err(|err| StorageError::Redb(format!("open QUOTA_TABLE failed: {err}")))?;

            let existing = kv
                .get(composite.as_slice())
                .map_err(|err| StorageError::Redb(format!("get existing failed: {err}")))?
                .map(|g| {
                    let raw = g.value();
                    let decoded = StoredRecord::decode(raw)?;
                    Ok::<(StoredRecord, usize), StorageError>((decoded, raw.len()))
                })
                .transpose()?;

            let existing_version = existing.as_ref().map(|(rec, _)| rec.version);
            if let CasCondition::MustMatch(expected) = cas
                && existing_version != expected
            {
                return Err(StorageError::CasMismatch {
                    expected,
                    actual: existing_version,
                });
            }

            let next_version = existing_version.unwrap_or(0).saturating_add(1);
            let new_record = StoredRecord {
                version: next_version,
                schema_v,
                payload,
            };
            let encoded = new_record.encode()?;

            let cur_used = qtable
                .get(world_id)
                .map_err(|err| StorageError::Redb(format!("quota get failed: {err}")))?
                .map_or(0, |g| g.value());
            let old_entry_bytes = existing.as_ref().map_or(0u64, |(_, val_len)| {
                u64::try_from(composite.len() + *val_len).unwrap_or(u64::MAX)
            });
            let new_entry_bytes =
                u64::try_from(composite.len() + encoded.len()).unwrap_or(u64::MAX);
            let projected = cur_used
                .saturating_sub(old_entry_bytes)
                .saturating_add(new_entry_bytes);

            if projected > self.quota.max_world_bytes {
                return Err(StorageError::WorldQuotaExceeded {
                    world_id: world_id.to_owned(),
                    projected,
                    limit: self.quota.max_world_bytes,
                });
            }

            kv.insert(composite.as_slice(), encoded.as_slice())
                .map_err(|err| StorageError::Redb(format!("kv insert failed: {err}")))?;
            qtable
                .insert(world_id, projected)
                .map_err(|err| StorageError::Redb(format!("quota insert failed: {err}")))?;
            next_version
        };

        write_txn
            .commit()
            .map_err(|err| StorageError::Redb(format!("commit failed: {err}")))?;
        Ok(new_version)
    }
}
