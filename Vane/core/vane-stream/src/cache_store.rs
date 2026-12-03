//! Sharded SSD LRU cache backed by `redb 5.0.1` implementing [`vane_traits::CacheStore`].
//!
//! On-disk layout:
//! - `<root>/cache_index.redb` (ACID B+tree index of blob metadata, LRU timestamps, and world pins)
//! - `<root>/blobs/<hex[0..2]>/<hex[2..4]>/<blake3>.bin`
//! - `<root>/aot/<engine_ver>_<arch>/<blake3>.cwasm`
//!
//! Default platform roots:
//! - Linux: `$XDG_CACHE_HOME/project-vane` (fallback `$HOME/.cache/project-vane`)
//! - Windows: `%LOCALAPPDATA%/ProjectVane/cache`

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use vane_protocol::AssetHash;
use vane_traits::{AotCacheKey, CacheError, CacheStats, CacheStore};

/// Minimum recommended desktop user cache capacity (`4 GiB`).
pub const MIN_RECOMMENDED_CACHE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Default desktop user cache capacity (`16 GiB`).
pub const DEFAULT_CACHE_CAPACITY_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// Maximum desktop user cache capacity (`128 GiB`).
pub const MAX_RECOMMENDED_CACHE_BYTES: u64 = 128 * 1024 * 1024 * 1024;

/// `blob_hash ([u8; 32]) -> CBOR(BlobIndexEntry)`
const BLOB_INDEX_TABLE: TableDefinition<'static, &[u8], &[u8]> =
    TableDefinition::new("vane_cache_blob_index");
/// `world_id (&str) -> CBOR(WorldPinRecord)`
const WORLD_PINS_TABLE: TableDefinition<'static, &str, &[u8]> =
    TableDefinition::new("vane_cache_world_pins");

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BlobIndexEntry {
    size_bytes: u64,
    last_access_seq: u64,
    /// True when the on-disk `.bin` file is wrapped with `lz4_flex::compress_prepend_size`.
    lz4_compressed: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct WorldPinRecord {
    pinned: bool,
    blob_hashes: Vec<[u8; 32]>,
}

/// Configuration for [`ShardedLruCacheStore`].
#[derive(Debug, Clone)]
pub struct CacheConfig {
    /// Root cache directory containing `cache_index.redb`, `blobs/`, and `aot/`.
    pub root_dir: PathBuf,
    /// Maximum total bytes allowed for cached blobs before LRU eviction triggers.
    pub capacity_bytes: u64,
    /// Compress stored blob files on SSD with `lz4_flex` for fast hot reads and lower disk wear.
    pub lz4_compress_on_disk: bool,
}

impl CacheConfig {
    /// Returns the platform-native default cache directory (`$XDG_CACHE_HOME/project-vane` on
    /// Linux, `%LOCALAPPDATA%/ProjectVane/cache` on Windows).
    pub fn default_platform_root() -> PathBuf {
        #[cfg(target_os = "windows")]
        {
            if let Ok(local) = std::env::var("LOCALAPPDATA") {
                return PathBuf::from(local).join("ProjectVane").join("cache");
            }
            std::env::temp_dir().join("ProjectVane").join("cache")
        }
        #[cfg(not(target_os = "windows"))]
        {
            if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
                && !xdg.is_empty()
            {
                return PathBuf::from(xdg).join("project-vane");
            }
            if let Ok(home) = std::env::var("HOME")
                && !home.is_empty()
            {
                return PathBuf::from(home).join(".cache").join("project-vane");
            }
            std::env::temp_dir().join("project-vane-cache")
        }
    }

    /// Creates a configuration rooted at `root_dir` with `capacity_bytes`.
    pub fn new(root_dir: impl Into<PathBuf>, capacity_bytes: u64) -> Self {
        Self {
            root_dir: root_dir.into(),
            capacity_bytes,
            lz4_compress_on_disk: false,
        }
    }
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            root_dir: Self::default_platform_root(),
            capacity_bytes: DEFAULT_CACHE_CAPACITY_BYTES,
            lz4_compress_on_disk: false,
        }
    }
}

/// Persistent sharded SSD LRU cache backed by `redb 5.0.1`.
pub struct ShardedLruCacheStore {
    config: CacheConfig,
    db: Mutex<Database>,
    access_clock: AtomicU64,
}

impl std::fmt::Debug for ShardedLruCacheStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardedLruCacheStore")
            .field("root_dir", &self.config.root_dir)
            .field("capacity_bytes", &self.config.capacity_bytes)
            .field("lz4_compress_on_disk", &self.config.lz4_compress_on_disk)
            .finish_non_exhaustive()
    }
}

impl ShardedLruCacheStore {
    /// Opens or initializes a sharded SSD LRU cache at `config.root_dir`.
    ///
    /// # Errors
    /// Returns [`CacheError::Storage`] if directories or the `redb` index cannot be created.
    pub fn open(config: CacheConfig) -> Result<Self, CacheError> {
        fs::create_dir_all(config.root_dir.join("blobs"))
            .map_err(|e| CacheError::Storage(format!("create blobs dir: {e}")))?;
        fs::create_dir_all(config.root_dir.join("aot"))
            .map_err(|e| CacheError::Storage(format!("create aot dir: {e}")))?;

        let db_path = config.root_dir.join("cache_index.redb");
        let db = Database::create(&db_path)
            .map_err(|e| CacheError::Storage(format!("open redb cache index: {e}")))?;

        let mut max_seq = 0_u64;
        {
            let write_txn = db
                .begin_write()
                .map_err(|e| CacheError::Storage(format!("begin init txn: {e}")))?;
            {
                let blob_table = write_txn
                    .open_table(BLOB_INDEX_TABLE)
                    .map_err(|e| CacheError::Storage(format!("open blob index: {e}")))?;
                let _pins = write_txn
                    .open_table(WORLD_PINS_TABLE)
                    .map_err(|e| CacheError::Storage(format!("open pins table: {e}")))?;
                for entry in blob_table
                    .iter()
                    .map_err(|e| CacheError::Storage(format!("scan blob index: {e}")))?
                {
                    let (_, val) =
                        entry.map_err(|e| CacheError::Storage(format!("read blob index: {e}")))?;
                    if let Ok(meta) = decode_cbor::<BlobIndexEntry>(val.value()) {
                        max_seq = max_seq.max(meta.last_access_seq);
                    }
                }
            }
            write_txn
                .commit()
                .map_err(|e| CacheError::Storage(format!("commit init txn: {e}")))?;
        }

        Ok(Self {
            config,
            db: Mutex::new(db),
            access_clock: AtomicU64::new(max_seq + 1),
        })
    }

    /// Returns the sharded filesystem path `blobs/<hex[0..2]>/<hex[2..4]>/<blake3>.bin`.
    pub fn blob_path(&self, hash: AssetHash) -> PathBuf {
        self.config
            .root_dir
            .join("blobs")
            .join(hash.cache_shard_path())
    }

    /// Returns the host-local AOT `.cwasm` path `aot/<engine_ver>_<arch>/<blake3>.cwasm`.
    pub fn aot_path(&self, key: &AotCacheKey) -> PathBuf {
        let folder = sanitize_path_segment(&format!("{}_{}", key.engine_version, key.target_arch));
        self.config
            .root_dir
            .join("aot")
            .join(folder)
            .join(format!("{}.cwasm", key.module_hash))
    }

    /// Associates a set of blob hashes with `world_id` so pinning `world_id` protects its assets
    /// from LRU eviction.
    ///
    /// # Errors
    /// Returns [`CacheError::Storage`] on database write failure.
    pub fn register_world_blobs(
        &self,
        world_id: &str,
        hashes: &[AssetHash],
    ) -> Result<(), CacheError> {
        let db = self
            .db
            .lock()
            .map_err(|_| CacheError::Storage("cache mutex poisoned".to_owned()))?;
        let write_txn = db
            .begin_write()
            .map_err(|e| CacheError::Storage(format!("begin pin register txn: {e}")))?;
        {
            let mut pins = write_txn
                .open_table(WORLD_PINS_TABLE)
                .map_err(|e| CacheError::Storage(format!("open pins table: {e}")))?;
            let mut rec = match pins
                .get(world_id)
                .map_err(|e| CacheError::Storage(format!("read world pin: {e}")))?
            {
                Some(guard) => decode_cbor::<WorldPinRecord>(guard.value())?,
                None => WorldPinRecord::default(),
            };
            let mut set: BTreeSet<[u8; 32]> = rec.blob_hashes.into_iter().collect();
            for h in hashes {
                set.insert(*h.as_bytes());
            }
            rec.blob_hashes = set.into_iter().collect();
            let encoded = encode_cbor(&rec)?;
            pins.insert(world_id, encoded.as_slice())
                .map_err(|e| CacheError::Storage(format!("write world pin: {e}")))?;
        }
        write_txn
            .commit()
            .map_err(|e| CacheError::Storage(format!("commit pin register txn: {e}")))?;
        Ok(())
    }

    /// Returns the root directory of this cache store.
    pub fn root_dir(&self) -> &Path {
        &self.config.root_dir
    }

    fn next_seq(&self) -> u64 {
        self.access_clock.fetch_add(1, Ordering::Relaxed)
    }
}

impl CacheStore for ShardedLruCacheStore {
    fn contains_blob(&self, hash: AssetHash) -> Result<bool, CacheError> {
        let db = self
            .db
            .lock()
            .map_err(|_| CacheError::Storage("cache mutex poisoned".to_owned()))?;
        let read_txn = db
            .begin_read()
            .map_err(|e| CacheError::Storage(format!("begin read txn: {e}")))?;
        let table = read_txn
            .open_table(BLOB_INDEX_TABLE)
            .map_err(|e| CacheError::Storage(format!("open blob index: {e}")))?;
        let indexed = table
            .get(hash.as_bytes().as_slice())
            .map_err(|e| CacheError::Storage(format!("get blob index: {e}")))?
            .is_some();
        Ok(indexed && self.blob_path(hash).is_file())
    }

    fn get_blob(&self, hash: AssetHash) -> Result<Option<Vec<u8>>, CacheError> {
        let meta = {
            let db = self
                .db
                .lock()
                .map_err(|_| CacheError::Storage("cache mutex poisoned".to_owned()))?;
            let read_txn = db
                .begin_read()
                .map_err(|e| CacheError::Storage(format!("begin read txn: {e}")))?;
            let table = read_txn
                .open_table(BLOB_INDEX_TABLE)
                .map_err(|e| CacheError::Storage(format!("open blob index: {e}")))?;
            match table
                .get(hash.as_bytes().as_slice())
                .map_err(|e| CacheError::Storage(format!("get blob index: {e}")))?
            {
                Some(guard) => decode_cbor::<BlobIndexEntry>(guard.value())?,
                None => return Ok(None),
            }
        };

        let path = self.blob_path(hash);
        if !path.is_file() {
            return Ok(None);
        }
        let disk_bytes =
            fs::read(&path).map_err(|e| CacheError::Storage(format!("read blob file: {e}")))?;
        let payload = if meta.lz4_compressed {
            lz4_flex::decompress_size_prepended(&disk_bytes)
                .map_err(|e| CacheError::Storage(format!("lz4 decompress blob: {e}")))?
        } else {
            disk_bytes
        };

        // Always verify local BLAKE3 digest on read so silent disk corruption is caught immediately.
        if !hash.verify_bytes(&payload) {
            return Err(CacheError::IntegrityMismatch { expected: hash });
        }

        // Bump LRU access sequence atomically.
        let new_seq = self.next_seq();
        let updated = BlobIndexEntry {
            last_access_seq: new_seq,
            ..meta
        };
        let encoded = encode_cbor(&updated)?;
        let db = self
            .db
            .lock()
            .map_err(|_| CacheError::Storage("cache mutex poisoned".to_owned()))?;
        let write_txn = db
            .begin_write()
            .map_err(|e| CacheError::Storage(format!("begin lru touch txn: {e}")))?;
        {
            let mut table = write_txn
                .open_table(BLOB_INDEX_TABLE)
                .map_err(|e| CacheError::Storage(format!("open blob index: {e}")))?;
            table
                .insert(hash.as_bytes().as_slice(), encoded.as_slice())
                .map_err(|e| CacheError::Storage(format!("touch lru seq: {e}")))?;
        }
        write_txn
            .commit()
            .map_err(|e| CacheError::Storage(format!("commit lru touch: {e}")))?;

        Ok(Some(payload))
    }

    #[allow(clippy::too_many_lines)]
    fn put_blob(&self, hash: AssetHash, data: &[u8]) -> Result<(), CacheError> {
        if !hash.verify_bytes(data) {
            return Err(CacheError::IntegrityMismatch { expected: hash });
        }

        let disk_bytes = if self.config.lz4_compress_on_disk {
            lz4_flex::compress_prepend_size(data)
        } else {
            data.to_vec()
        };
        let size_bytes = u64::try_from(disk_bytes.len()).unwrap_or(u64::MAX);
        if size_bytes > self.config.capacity_bytes {
            return Err(CacheError::CapacityExhausted {
                used: size_bytes,
                capacity: self.config.capacity_bytes,
            });
        }

        // Write atomically via sibling temp file + rename so readers never observe partial blobs.
        let path = self.blob_path(hash);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| CacheError::Storage(format!("create shard dir: {e}")))?;
        }
        let tmp_path = path.with_extension(format!("tmp.{}", self.next_seq()));
        fs::write(&tmp_path, &disk_bytes)
            .map_err(|e| CacheError::Storage(format!("write temp blob: {e}")))?;
        fs::rename(&tmp_path, &path)
            .map_err(|e| CacheError::Storage(format!("rename blob into shard: {e}")))?;

        let new_entry = BlobIndexEntry {
            size_bytes,
            last_access_seq: self.next_seq(),
            lz4_compressed: self.config.lz4_compress_on_disk,
        };
        let encoded_new = encode_cbor(&new_entry)?;

        let evicted_hashes = {
            let db = self
                .db
                .lock()
                .map_err(|_| CacheError::Storage("cache mutex poisoned".to_owned()))?;
            let write_txn = db
                .begin_write()
                .map_err(|e| CacheError::Storage(format!("begin put_blob txn: {e}")))?;

            let mut to_evict: Vec<[u8; 32]> = Vec::new();
            {
                let mut blob_table = write_txn
                    .open_table(BLOB_INDEX_TABLE)
                    .map_err(|e| CacheError::Storage(format!("open blob index: {e}")))?;
                let pins_table = write_txn
                    .open_table(WORLD_PINS_TABLE)
                    .map_err(|e| CacheError::Storage(format!("open pins table: {e}")))?;

                blob_table
                    .insert(hash.as_bytes().as_slice(), encoded_new.as_slice())
                    .map_err(|e| CacheError::Storage(format!("insert blob index: {e}")))?;

                let mut pinned_set = BTreeSet::<[u8; 32]>::new();
                for pin_row in pins_table
                    .iter()
                    .map_err(|e| CacheError::Storage(format!("scan pins: {e}")))?
                {
                    let (_, val) =
                        pin_row.map_err(|e| CacheError::Storage(format!("read pin: {e}")))?;
                    let rec = decode_cbor::<WorldPinRecord>(val.value())?;
                    if rec.pinned {
                        pinned_set.extend(rec.blob_hashes);
                    }
                }

                let mut total_bytes = 0_u64;
                let mut evictable: Vec<(u64, [u8; 32], u64)> = Vec::new();
                for row in blob_table
                    .iter()
                    .map_err(|e| CacheError::Storage(format!("scan blobs for lru: {e}")))?
                {
                    let (k, v) =
                        row.map_err(|e| CacheError::Storage(format!("read blob row: {e}")))?;
                    let key_bytes: [u8; 32] = k
                        .value()
                        .try_into()
                        .map_err(|_| CacheError::Storage("corrupt hash key length".to_owned()))?;
                    let entry = decode_cbor::<BlobIndexEntry>(v.value())?;
                    total_bytes = total_bytes.saturating_add(entry.size_bytes);
                    if &key_bytes != hash.as_bytes() && !pinned_set.contains(&key_bytes) {
                        evictable.push((entry.last_access_seq, key_bytes, entry.size_bytes));
                    }
                }

                if total_bytes > self.config.capacity_bytes {
                    // Evict oldest-accessed unpinned entries first.
                    evictable.sort_unstable_by_key(|&(seq, _, _)| seq);
                    for (_, victim_hash, victim_size) in evictable {
                        if total_bytes <= self.config.capacity_bytes {
                            break;
                        }
                        blob_table
                            .remove(victim_hash.as_slice())
                            .map_err(|e| CacheError::Storage(format!("evict lru entry: {e}")))?;
                        total_bytes = total_bytes.saturating_sub(victim_size);
                        to_evict.push(victim_hash);
                    }
                }

                if total_bytes > self.config.capacity_bytes {
                    // Roll back by removing newly inserted blob from index and file.
                    let _ = blob_table.remove(hash.as_bytes().as_slice());
                    let _ = fs::remove_file(&path);
                    return Err(CacheError::CapacityExhausted {
                        used: total_bytes,
                        capacity: self.config.capacity_bytes,
                    });
                }
            }

            write_txn
                .commit()
                .map_err(|e| CacheError::Storage(format!("commit put_blob txn: {e}")))?;
            to_evict
        };

        for victim in evicted_hashes {
            let _ = fs::remove_file(self.blob_path(AssetHash::from_bytes(victim)));
        }

        Ok(())
    }

    fn get_aot_module(&self, key: &AotCacheKey) -> Result<Option<Vec<u8>>, CacheError> {
        let path = self.aot_path(key);
        if !path.is_file() {
            return Ok(None);
        }
        let bytes =
            fs::read(&path).map_err(|e| CacheError::Storage(format!("read aot module: {e}")))?;
        Ok(Some(bytes))
    }

    fn put_aot_module(&self, key: &AotCacheKey, cwasm_bytes: &[u8]) -> Result<(), CacheError> {
        let path = self.aot_path(key);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| CacheError::Storage(format!("create aot dir: {e}")))?;
        }
        let tmp = path.with_extension(format!("tmp.{}", self.next_seq()));
        fs::write(&tmp, cwasm_bytes)
            .map_err(|e| CacheError::Storage(format!("write temp aot: {e}")))?;
        fs::rename(&tmp, &path)
            .map_err(|e| CacheError::Storage(format!("rename aot module: {e}")))?;
        Ok(())
    }

    fn set_world_pinned(&self, world_id: &str, pinned: bool) -> Result<(), CacheError> {
        let db = self
            .db
            .lock()
            .map_err(|_| CacheError::Storage("cache mutex poisoned".to_owned()))?;
        let write_txn = db
            .begin_write()
            .map_err(|e| CacheError::Storage(format!("begin set_world_pinned txn: {e}")))?;
        {
            let mut pins = write_txn
                .open_table(WORLD_PINS_TABLE)
                .map_err(|e| CacheError::Storage(format!("open pins table: {e}")))?;
            let mut rec = match pins
                .get(world_id)
                .map_err(|e| CacheError::Storage(format!("get world pin: {e}")))?
            {
                Some(guard) => decode_cbor::<WorldPinRecord>(guard.value())?,
                None => WorldPinRecord::default(),
            };
            rec.pinned = pinned;
            let encoded = encode_cbor(&rec)?;
            pins.insert(world_id, encoded.as_slice())
                .map_err(|e| CacheError::Storage(format!("update world pin: {e}")))?;
        }
        write_txn
            .commit()
            .map_err(|e| CacheError::Storage(format!("commit set_world_pinned txn: {e}")))?;
        Ok(())
    }

    fn stats(&self) -> Result<CacheStats, CacheError> {
        let db = self
            .db
            .lock()
            .map_err(|_| CacheError::Storage("cache mutex poisoned".to_owned()))?;
        let read_txn = db
            .begin_read()
            .map_err(|e| CacheError::Storage(format!("begin stats txn: {e}")))?;
        let blob_table = read_txn
            .open_table(BLOB_INDEX_TABLE)
            .map_err(|e| CacheError::Storage(format!("open blob index: {e}")))?;
        let pins_table = read_txn
            .open_table(WORLD_PINS_TABLE)
            .map_err(|e| CacheError::Storage(format!("open pins table: {e}")))?;

        let mut pinned_set = BTreeSet::<[u8; 32]>::new();
        for pin_row in pins_table
            .iter()
            .map_err(|e| CacheError::Storage(format!("scan pins: {e}")))?
        {
            let (_, val) = pin_row.map_err(|e| CacheError::Storage(format!("read pin: {e}")))?;
            let rec = decode_cbor::<WorldPinRecord>(val.value())?;
            if rec.pinned {
                pinned_set.extend(rec.blob_hashes);
            }
        }

        let mut stats = CacheStats {
            used_bytes: 0,
            capacity_bytes: self.config.capacity_bytes,
            pinned_bytes: 0,
            blob_count: 0,
        };
        for row in blob_table
            .iter()
            .map_err(|e| CacheError::Storage(format!("scan blobs: {e}")))?
        {
            let (k, v) = row.map_err(|e| CacheError::Storage(format!("read blob row: {e}")))?;
            let key_bytes: [u8; 32] = k
                .value()
                .try_into()
                .map_err(|_| CacheError::Storage("corrupt hash key length".to_owned()))?;
            let entry = decode_cbor::<BlobIndexEntry>(v.value())?;
            stats.used_bytes = stats.used_bytes.saturating_add(entry.size_bytes);
            if pinned_set.contains(&key_bytes) {
                stats.pinned_bytes = stats.pinned_bytes.saturating_add(entry.size_bytes);
            }
            stats.blob_count += 1;
        }
        Ok(stats)
    }
}

fn sanitize_path_segment(input: &str) -> String {
    input
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn encode_cbor<T: Serialize>(value: &T) -> Result<Vec<u8>, CacheError> {
    let mut out = Vec::new();
    ciborium::into_writer(value, &mut out)
        .map_err(|e| CacheError::Storage(format!("encode cbor: {e}")))?;
    Ok(out)
}

fn decode_cbor<T: for<'de> Deserialize<'de>>(bytes: &[u8]) -> Result<T, CacheError> {
    ciborium::from_reader(bytes).map_err(|e| CacheError::Storage(format!("decode cbor: {e}")))
}
