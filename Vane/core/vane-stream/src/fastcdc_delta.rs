//! `fastcdc 5.0.0` content-defined chunking and delta deduplication across world updates.
//!
//! Splits large world pack blobs into content-defined BLAKE3 chunks (`min 8 KiB / avg 32 KiB /
//! max 128 KiB` default) so inserting or editing bytes inside a world update only transfers the
//! modified chunks while reusing unchanged chunks directly from [`crate::ShardedLruCacheStore`].

use std::collections::{BTreeMap, BTreeSet};

use fastcdc::v2020::FastCDC;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use vane_protocol::AssetHash;

/// Default minimum `FastCDC` chunk size (`8 KiB`).
pub const DEFAULT_MIN_CHUNK_BYTES: u32 = 8 * 1024;
/// Default average `FastCDC` chunk size (`32 KiB`).
pub const DEFAULT_AVG_CHUNK_BYTES: u32 = 32 * 1024;
/// Default maximum `FastCDC` chunk size (`128 KiB`).
pub const DEFAULT_MAX_CHUNK_BYTES: u32 = 128 * 1024;

/// Errors returned during `FastCDC` delta chunking or reassembly.
#[derive(Debug, Error)]
pub enum FastCdcError {
    /// Required chunk was missing from the supplied chunk map during reassembly.
    #[error("missing FastCDC chunk {0}")]
    MissingChunk(AssetHash),
    /// Reassembled blob did not match the recipe's full-object BLAKE3 digest.
    #[error("reassembled blob digest mismatch: expected {expected}, got {actual}")]
    WholeHashMismatch {
        /// Expected whole-blob BLAKE3 digest.
        expected: AssetHash,
        /// Actual computed digest after reassembly.
        actual: AssetHash,
    },
    /// Individual chunk payload failed BLAKE3 verification.
    #[error("corrupt FastCDC chunk {expected}")]
    CorruptChunk {
        /// Expected chunk BLAKE3 digest.
        expected: AssetHash,
    },
}

/// Content-defined chunk metadata entry inside a [`FastCdcRecipe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastCdcChunkRef {
    /// BLAKE3 hash of this content-defined chunk.
    pub hash: AssetHash,
    /// Byte length of this chunk.
    pub length: u32,
}

/// Ordered content-defined chunk recipe representing a world asset or `.vanepkg` payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastCdcRecipe {
    /// BLAKE3 hash of the complete reassembled blob.
    pub whole_hash: AssetHash,
    /// Total uncompressed byte length of the reassembled blob.
    pub total_bytes: u64,
    /// Ordered sequence of content-defined chunk references.
    pub chunks: Vec<FastCdcChunkRef>,
}

/// Delta transfer summary comparing a new [`FastCdcRecipe`] against locally cached chunk hashes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaTransferPlan {
    /// Chunks already available in local cache (0 wire bytes).
    pub reused_chunks: Vec<FastCdcChunkRef>,
    /// Unique new chunks that must be fetched over the network.
    pub missing_chunks: Vec<FastCdcChunkRef>,
    /// Total bytes saved via deduplication.
    pub reused_bytes: u64,
    /// Total unique bytes that must be transferred over the wire.
    pub transfer_bytes: u64,
}

impl DeltaTransferPlan {
    /// Fraction of the target blob satisfied from local cache (`0.0..=1.0`).
    #[allow(clippy::cast_precision_loss)]
    pub fn reuse_ratio(&self) -> f64 {
        let total = self.reused_bytes.saturating_add(self.transfer_bytes);
        if total == 0 {
            1.0
        } else {
            self.reused_bytes as f64 / total as f64
        }
    }
}

/// Splits `data` into content-defined BLAKE3 chunks using `fastcdc::v2020::FastCDC`, returning
/// both the [`FastCdcRecipe`] and the deduplicated map of `AssetHash -> chunk bytes`.
pub fn chunk_blob(
    data: &[u8],
    min_size: u32,
    avg_size: u32,
    max_size: u32,
) -> (FastCdcRecipe, BTreeMap<AssetHash, Vec<u8>>) {
    let whole_hash = AssetHash::hash_bytes(data);
    let mut chunks = Vec::new();
    let mut chunk_store = BTreeMap::new();

    if !data.is_empty() {
        let chunker = FastCDC::new(
            data,
            min_size as usize,
            avg_size as usize,
            max_size as usize,
        );
        for chunk in chunker {
            let slice = &data[chunk.offset..chunk.offset + chunk.length];
            let hash = AssetHash::hash_bytes(slice);
            chunks.push(FastCdcChunkRef {
                hash,
                length: u32::try_from(chunk.length).unwrap_or(u32::MAX),
            });
            chunk_store.entry(hash).or_insert_with(|| slice.to_vec());
        }
    }

    let recipe = FastCdcRecipe {
        whole_hash,
        total_bytes: u64::try_from(data.len()).unwrap_or(u64::MAX),
        chunks,
    };
    (recipe, chunk_store)
}

/// Computes which chunks in `target_recipe` are already present in `local_hashes` and which
/// unique chunks must be downloaded for a world update.
pub fn compute_delta_plan(
    target_recipe: &FastCdcRecipe,
    local_hashes: &BTreeSet<AssetHash>,
) -> DeltaTransferPlan {
    let mut reused_chunks = Vec::new();
    let mut missing_chunks = Vec::new();
    let mut seen_missing = BTreeSet::new();
    let mut reused_bytes = 0_u64;
    let mut transfer_bytes = 0_u64;

    for chunk in &target_recipe.chunks {
        if local_hashes.contains(&chunk.hash) {
            reused_chunks.push(*chunk);
            reused_bytes = reused_bytes.saturating_add(u64::from(chunk.length));
        } else if seen_missing.insert(chunk.hash) {
            missing_chunks.push(*chunk);
            transfer_bytes = transfer_bytes.saturating_add(u64::from(chunk.length));
        }
    }

    DeltaTransferPlan {
        reused_chunks,
        missing_chunks,
        reused_bytes,
        transfer_bytes,
    }
}

/// Reassembles a complete blob from `recipe` and `chunk_map`, verifying every chunk hash AND the
/// final whole-blob BLAKE3 digest.
///
/// # Errors
/// Returns [`FastCdcError::MissingChunk`], [`FastCdcError::CorruptChunk`], or
/// [`FastCdcError::WholeHashMismatch`].
pub fn reassemble_blob(
    recipe: &FastCdcRecipe,
    chunk_map: &BTreeMap<AssetHash, Vec<u8>>,
) -> Result<Vec<u8>, FastCdcError> {
    let cap = usize::try_from(recipe.total_bytes).unwrap_or(0);
    let mut out = Vec::with_capacity(cap);

    for chunk_ref in &recipe.chunks {
        let bytes = chunk_map
            .get(&chunk_ref.hash)
            .ok_or(FastCdcError::MissingChunk(chunk_ref.hash))?;
        if !chunk_ref.hash.verify_bytes(bytes) {
            return Err(FastCdcError::CorruptChunk {
                expected: chunk_ref.hash,
            });
        }
        out.extend_from_slice(bytes);
    }

    let actual = AssetHash::hash_bytes(&out);
    if actual != recipe.whole_hash {
        return Err(FastCdcError::WholeHashMismatch {
            expected: recipe.whole_hash,
            actual,
        });
    }

    Ok(out)
}
