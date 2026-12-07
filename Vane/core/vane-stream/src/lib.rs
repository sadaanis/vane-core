//! Project Vane Split Lossless Spatial Asset Streaming (`vane-stream`).
//!
//! Provides:
//! - [`ShardedLruCacheStore`]: Sharded SSD LRU cache backed by `redb 5.0.1` implementing
//!   [`vane_traits::CacheStore`].
//! - [`codecs`]: `meshopt-pure 1.3.0` + `zstd 0.14.5` trained dictionary mesh codecs, `lz4_flex`
//!   hot SSD chunk compression, and pure-Rust `imgio 0.2.0` Basis Universal `XUBC7` `.ktx2`
//!   encoding & on-cache-write GPU transcoding (`BC7`, `ASTC 4x4`, `BC4`, `BC6H`, `RGBA8`).
//! - [`ktx2_seek`]: Zero-copy `.ktx2` per-mip byte-range seek table
//!   (`ktx2_slice_offset_len_desc_std`) splitting P0 base mips (`<= 128x128`) from P3 high-res mips.
//! - [`fastcdc_delta`]: `fastcdc 5.0.0` content-defined delta deduplication across world updates.
//! - [`iroh_provider`]: Real `iroh 1.6.0` + `iroh-blobs 0.105.0` P2P/Host blob provider with
//!   live `60%` outbound uplink `QoS` pacing (`ThrottleMode::Intercept`).
//! - [`http3_provider`]: Native HTTP/3 (QUIC) byte-range mirror client (`h3 0.0.8` + `h3-quinn` +
//!   `quinn`) with automatic `reqwest` HTTP/2 fallback and local BLAKE3 verification.
//! - [`scheduler`]: 5-queue priority streaming scheduler (`P0..=P4`) with multi-provider failover
//!   and `vane:game/stream-budget@0.1.0` telemetry.
//! - [`staging_ring`]: Bounded `8–16 MiB/frame` zero-copy GPU staging ring.

pub mod cache_store;
pub mod codecs;
pub mod fastcdc_delta;
pub mod http3_provider;
pub mod iroh_provider;
pub mod ktx2_seek;
pub mod qos;
pub mod scheduler;
pub mod staging_ring;

pub use cache_store::{
    CacheConfig, DEFAULT_CACHE_CAPACITY_BYTES, MAX_RECOMMENDED_CACHE_BYTES,
    MIN_RECOMMENDED_CACHE_BYTES, ShardedLruCacheStore,
};
pub use codecs::{
    CodecError, DecodedMeshPayload, EncodedMeshPayload, GpuTranscodeTarget, TranscodedMipLevel,
    decode_mesh_payload, encode_mesh_payload, encode_xubc7_ktx2, lz4_compress_chunk,
    lz4_decompress_chunk, train_zstd_dictionary, transcode_ktx2_mip, zstd_compress,
    zstd_decompress,
};
pub use fastcdc_delta::{
    DEFAULT_AVG_CHUNK_BYTES, DEFAULT_MAX_CHUNK_BYTES, DEFAULT_MIN_CHUNK_BYTES, DeltaTransferPlan,
    FastCdcChunkRef, FastCdcError, FastCdcRecipe, chunk_blob, compute_delta_plan, reassemble_blob,
};
pub use http3_provider::{Http3MirrorConfig, Http3MirrorProvider, OFFICIAL_CAS_MIRROR_BASE};
pub use iroh_provider::{IrohBlobProvider, IrohBlobServer};
pub use ktx2_seek::{
    KTX2_HEADER_BYTES, KTX2_SS_UASTC_HDR_6X6I, KTX2_SS_XUASTC_LDR, KTX2_SS_XUBC7, Ktx2MipSeekEntry,
    Ktx2MipSeekTable, Ktx2SeekError, P0_BASE_MIP_MAX_DIM,
};
pub use qos::{DEFAULT_HOST_BLOB_UPLINK_FRACTION, SwarmPolicy, UplinkQoSBudget};
pub use scheduler::{
    CompletedStreamItem, CompositeAssetProvider, FoveaStreamZone, FoveatedPumpReport,
    StreamBudgetSnapshot, StreamBudgetTelemetry, StreamRequest, StreamScheduler,
};
pub use staging_ring::{
    DEFAULT_FRAME_UPLOAD_BUDGET_BYTES, FrameUploadBatch, GpuStagingRing, GpuUploadKind,
    MAX_FRAME_UPLOAD_BUDGET_BYTES, MIN_FRAME_UPLOAD_BUDGET_BYTES, StagedGpuUpload,
};
