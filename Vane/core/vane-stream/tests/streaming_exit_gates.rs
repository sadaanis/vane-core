//! Phase 6 Exit Gates 6.1, 6.2, and Split Lossless Streaming verification suite.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use vane_protocol::{AssetHash, StreamingPriority};
use vane_stream::{
    CacheConfig, DEFAULT_AVG_CHUNK_BYTES, DEFAULT_FRAME_UPLOAD_BUDGET_BYTES,
    DEFAULT_MAX_CHUNK_BYTES, DEFAULT_MIN_CHUNK_BYTES, GpuStagingRing, GpuTranscodeTarget,
    GpuUploadKind, Http3MirrorConfig, Http3MirrorProvider, IrohBlobProvider, IrohBlobServer,
    KTX2_SS_XUBC7, Ktx2MipSeekTable, P0_BASE_MIP_MAX_DIM, ShardedLruCacheStore, StagedGpuUpload,
    StreamBudgetTelemetry, StreamRequest, StreamScheduler, SwarmPolicy, UplinkQoSBudget,
    chunk_blob, compute_delta_plan, decode_mesh_payload, encode_mesh_payload, encode_xubc7_ktx2,
    lz4_compress_chunk, lz4_decompress_chunk, reassemble_blob, train_zstd_dictionary,
    transcode_ktx2_mip,
};
use vane_traits::{AotCacheKey, AssetProvider, AssetProviderError, ByteRange, CacheStore};

fn unique_temp_cache_dir(tag: &str) -> std::path::PathBuf {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "vane-stream-cache-{tag}-{}-{ts}",
        std::process::id()
    ))
}

/// Deterministic 50 Mbps throttled provider serving a synthetic 500 MB multi-cell world.
struct ThrottledSyntheticWorldProvider {
    /// Small concrete P0/P1 assets + real XUBC7 KTX2 textures stored in memory.
    blobs: BTreeMap<AssetHash, Vec<u8>>,
    /// Simulated link rate (`50 Mbps` = `6,250,000 B/s`).
    bytes_per_sec: u64,
    bytes_served: AtomicU64,
}

impl ThrottledSyntheticWorldProvider {
    fn new(blobs: BTreeMap<AssetHash, Vec<u8>>, link_bps: u64) -> Self {
        Self {
            blobs,
            bytes_per_sec: link_bps / 8,
            bytes_served: AtomicU64::new(0),
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn throttle(&self, byte_len: usize) {
        self.bytes_served
            .fetch_add(byte_len as u64, Ordering::Relaxed);
        let secs = (byte_len as f64) / (self.bytes_per_sec as f64);
        if secs > 0.0001 {
            thread::sleep(Duration::from_secs_f64(secs));
        }
    }
}

impl AssetProvider for ThrottledSyntheticWorldProvider {
    fn source_label(&self) -> &'static str {
        "R2 Mirror (50 Mbps)"
    }

    fn fetch_blob(
        &self,
        hash: AssetHash,
        _priority: StreamingPriority,
    ) -> Result<Vec<u8>, AssetProviderError> {
        let data = self
            .blobs
            .get(&hash)
            .ok_or(AssetProviderError::NotFound(hash))?;
        self.throttle(data.len());
        Ok(data.clone())
    }

    fn fetch_range(
        &self,
        hash: AssetHash,
        range: ByteRange,
        _priority: StreamingPriority,
    ) -> Result<Vec<u8>, AssetProviderError> {
        let data = self
            .blobs
            .get(&hash)
            .ok_or(AssetProviderError::NotFound(hash))?;
        let start = usize::try_from(range.start).unwrap_or(usize::MAX);
        let len = usize::try_from(range.len).unwrap_or(usize::MAX);
        let slice = data
            .get(start..start.saturating_add(len))
            .ok_or_else(|| AssetProviderError::Network("range out of bounds".to_owned()))?;
        self.throttle(slice.len());
        Ok(slice.to_vec())
    }
}

/// Builds a synthetic 256x256 RGBA8 gradient/checkerboard texture for real XUBC7 `.ktx2` tests.
#[allow(clippy::cast_possible_truncation)]
fn synthetic_rgba8_texture(width: u32, height: u32) -> Vec<u8> {
    let mut out = vec![0_u8; (width * height * 4) as usize];
    for y in 0..height {
        for x in 0..width {
            let idx = ((y * width + x) * 4) as usize;
            let checker = ((x / 16) ^ (y / 16)) & 1;
            out[idx] = ((x * 255) / width.max(1)) as u8;
            out[idx + 1] = ((y * 255) / height.max(1)) as u8;
            out[idx + 2] = if checker == 0 { 40 } else { 210 };
            out[idx + 3] = 255;
        }
    }
    out
}

#[test]
#[allow(clippy::too_many_lines)]
fn exit_gate_6_1_500mb_synthetic_world_cold_spawn_under_2s_and_warm_rejoin_zero_bytes() {
    let cache_dir = unique_temp_cache_dir("gate-6-1");

    // 1. Construct a real XUBC7 mip-partitioned .ktx2 texture (256x256 full mip chain) so P0
    //    only fetches the <= 128x128 base mip tail while P3 holds the high-res top mip!
    let rgba = synthetic_rgba8_texture(256, 256);
    let ktx2_bytes = encode_xubc7_ktx2(256, 256, &rgba, true, true).expect("encode XUBC7 ktx2");
    let seek = Ktx2MipSeekTable::parse_from_prefix(&ktx2_bytes).expect("parse ktx2 seek table");
    assert_eq!(seek.supercompression_scheme, KTX2_SS_XUBC7);
    let p0_mip_range = seek
        .coalesced_p0_range(P0_BASE_MIP_MAX_DIM)
        .expect("coalesced P0 mip tail");
    let p0_start = usize::try_from(p0_mip_range.start).expect("start fits usize");
    let p0_end = usize::try_from(p0_mip_range.start + p0_mip_range.len).expect("end fits usize");
    let p0_mip_bytes = &ktx2_bytes[p0_start..p0_end];
    let p0_mip_hash = AssetHash::hash_bytes(p0_mip_bytes);
    let ktx2_hash = AssetHash::hash_bytes(&ktx2_bytes);

    // 2. Construct realistic P0 blocking spawn assets (~3.5 MB total, representing manifest +
    //    client.wasm + spawn cell collision + base shaders + base mips) alongside a 500 MB
    //    multi-cell world catalog (250 x 2 MiB P1-P4 cell/4K-mip descriptors).
    let manifest_bytes = vec![0x10_u8; 64 * 1024]; // 64 KiB manifest
    let client_wasm_bytes = vec![0x20_u8; 512 * 1024]; // 512 KiB guest component
    let spawn_collision_bytes = vec![0x30_u8; 1024 * 1024]; // 1 MiB spawn cell collision
    let base_shaders_bytes = vec![0x40_u8; 256 * 1024]; // 256 KiB base WESL/WGSL shaders

    let mut blobs = BTreeMap::new();
    let h_manifest = AssetHash::hash_bytes(&manifest_bytes);
    let h_wasm = AssetHash::hash_bytes(&client_wasm_bytes);
    let h_coll = AssetHash::hash_bytes(&spawn_collision_bytes);
    let h_shader = AssetHash::hash_bytes(&base_shaders_bytes);
    blobs.insert(h_manifest, manifest_bytes);
    blobs.insert(h_wasm, client_wasm_bytes);
    blobs.insert(h_coll, spawn_collision_bytes);
    blobs.insert(h_shader, base_shaders_bytes);
    blobs.insert(ktx2_hash, ktx2_bytes);

    // Track logical 500 MB multi-cell world manifest (P1-P4 chunks stay queued behind P0!).
    let mut deferred_cell_hashes = Vec::new();
    let mut logical_world_bytes: u64 = blobs.values().map(|v| v.len() as u64).sum();
    for cell_idx in 0_u32..250 {
        let h = AssetHash::hash_bytes(&cell_idx.to_le_bytes());
        deferred_cell_hashes.push(h);
        logical_world_bytes += 2 * 1024 * 1024; // 2 MiB per cell/4K-mip chunk -> > 500 MB total!
    }
    assert!(
        logical_world_bytes >= 500 * 1024 * 1024,
        "synthetic world must represent >= 500 MB total"
    );

    let p0_requests = vec![
        StreamRequest {
            hash: h_manifest,
            priority: StreamingPriority::P0Spawn,
            range: None,
            expected_range_hash: None,
        },
        StreamRequest {
            hash: h_wasm,
            priority: StreamingPriority::P0Spawn,
            range: None,
            expected_range_hash: None,
        },
        StreamRequest {
            hash: h_coll,
            priority: StreamingPriority::P0Spawn,
            range: None,
            expected_range_hash: None,
        },
        StreamRequest {
            hash: h_shader,
            priority: StreamingPriority::P0Spawn,
            range: None,
            expected_range_hash: None,
        },
        StreamRequest {
            hash: ktx2_hash,
            priority: StreamingPriority::P0Spawn,
            range: Some(p0_mip_range),
            expected_range_hash: Some(p0_mip_hash),
        },
    ];

    // 3. COLD SPAWN over 50 Mbps throttled link MUST complete in < 2.0 s!
    let cache = Arc::new(
        ShardedLruCacheStore::open(CacheConfig::new(&cache_dir, 64 * 1024 * 1024))
            .expect("open sharded cache"),
    );
    let provider = Arc::new(ThrottledSyntheticWorldProvider::new(blobs, 50_000_000));
    let cold_telemetry = Arc::new(StreamBudgetTelemetry::default());
    let mut cold_scheduler = StreamScheduler::new(
        Arc::clone(&cache) as Arc<dyn CacheStore>,
        vec![Arc::clone(&provider) as Arc<dyn AssetProvider>],
        Arc::clone(&cold_telemetry),
    );

    // Enqueue 500 MB of P2/P3/P4 chunks FIRST, then P0 — verifying strict priority preemption!
    for (idx, h) in deferred_cell_hashes.iter().enumerate() {
        let prio = match idx % 3 {
            0 => StreamingPriority::P2Horizon,
            1 => StreamingPriority::P3Detail,
            _ => StreamingPriority::P4Speculative,
        };
        cold_scheduler.enqueue(StreamRequest {
            hash: *h,
            priority: prio,
            range: None,
            expected_range_hash: None,
        });
    }
    for req in &p0_requests {
        cold_scheduler.enqueue(*req);
    }

    let cold_start = Instant::now();
    let p0_items = cold_scheduler
        .drain_p0_blocking()
        .expect("P0 cold spawn must succeed");
    let cold_elapsed = cold_start.elapsed();

    assert_eq!(p0_items.len(), p0_requests.len());
    assert!(
        p0_items.iter().all(|i| !i.from_cache),
        "cold spawn must fetch from network"
    );
    assert!(
        cold_elapsed < Duration::from_secs(2),
        "Exit Gate 6.1 FAILED: cold spawn took {cold_elapsed:?} (limit < 2.0 s)"
    );
    assert_eq!(
        cold_scheduler.pending_p0(),
        0,
        "all P0 items drained for immediate spawn"
    );
    assert_eq!(
        cold_scheduler.total_pending(),
        250,
        "P2-P4 background cells remain queued asynchronously without blocking spawn"
    );
    eprintln!(
        "[gate-6.1] Cold spawn ({} MiB logical world, {} KiB P0 over 50 Mbps) completed in {:?}",
        logical_world_bytes / (1024 * 1024),
        cold_telemetry.network_bytes_downloaded() / 1024,
        cold_elapsed
    );

    // 4. WARM CACHE REJOIN MUST complete in < 0.6 s with ZERO network bytes downloaded!
    let warm_telemetry = Arc::new(StreamBudgetTelemetry::default());
    let mut warm_scheduler = StreamScheduler::new(
        cache as Arc<dyn CacheStore>,
        vec![provider as Arc<dyn AssetProvider>],
        Arc::clone(&warm_telemetry),
    );
    for req in &p0_requests {
        warm_scheduler.enqueue(*req);
    }

    let warm_start = Instant::now();
    let warm_items = warm_scheduler
        .drain_p0_blocking()
        .expect("P0 warm rejoin must succeed");
    let warm_elapsed = warm_start.elapsed();

    assert_eq!(warm_items.len(), p0_requests.len());
    assert!(
        warm_items
            .iter()
            .all(|i| i.from_cache && i.source_label == "Cache"),
        "every P0 asset on warm rejoin must come from ShardedLruCacheStore"
    );
    assert_eq!(
        warm_telemetry.network_bytes_downloaded(),
        0,
        "Exit Gate 6.1 FAILED: warm rejoin must download 0 bytes"
    );
    assert!(
        warm_elapsed < Duration::from_millis(600),
        "Exit Gate 6.1 FAILED: warm rejoin took {warm_elapsed:?} (limit < 0.6 s)"
    );
    eprintln!("[gate-6.1] Warm cache rejoin completed in {warm_elapsed:?} (0 bytes downloaded)");

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn exit_gate_6_2_corrupted_mirror_rejected_by_blake3_and_fails_over_to_healthy_iroh_blobs() {
    let cache_dir = unique_temp_cache_dir("gate-6-2");
    let healthy_payload =
        b"Vane Voidbreaker orbital hangar mesh chunk v1 - authoritative bytes".repeat(256);
    let expected_hash = AssetHash::hash_bytes(&healthy_payload);

    // 1. Spin up a real local HTTP server acting as a CORRUPTED mirror (flips 1 bit in payload!).
    let mut corrupted_payload = healthy_payload.clone();
    corrupted_payload[42] ^= 0x01;
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind corrupt mirror");
    let mirror_addr = listener.local_addr().expect("mirror addr");
    let corrupt_server = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut req_buf = [0_u8; 1024];
            let _ = stream.read(&mut req_buf);
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                corrupted_payload.len()
            );
            let _ = stream.write_all(header.as_bytes());
            let _ = stream.write_all(&corrupted_payload);
            let _ = stream.flush();
        }
    });

    // 2. Spin up a real healthy `iroh 1.6.0` + `iroh-blobs 0.105.0` host server holding the
    //    untampered chunk.
    let qos = Arc::new(UplinkQoSBudget::from_link_bps(100_000_000, 0.60));
    let iroh_server = IrohBlobServer::start_local(qos).expect("start iroh-blobs server");
    let inserted = iroh_server
        .insert_blob(healthy_payload.clone())
        .expect("insert healthy blob");
    assert_eq!(inserted, expected_hash);

    // 3. Configure scheduler with [Corrupt Http3MirrorProvider, Healthy IrohBlobProvider].
    let mut mirror_cfg = Http3MirrorConfig::single(format!("http://{mirror_addr}/cas"));
    mirror_cfg.prefer_http3 = false; // Local plaintext TCP mirror for deterministic corruption test.
    let mirror_provider =
        Arc::new(Http3MirrorProvider::new(mirror_cfg).expect("init mirror provider"));
    let host_provider = Arc::new(
        IrohBlobProvider::connect(iroh_server.endpoint_addr(), "Host", SwarmPolicy::default())
            .expect("connect iroh-blobs client"),
    );

    let cache = Arc::new(
        ShardedLruCacheStore::open(CacheConfig::new(&cache_dir, 16 * 1024 * 1024))
            .expect("open cache"),
    );
    let telemetry = Arc::new(StreamBudgetTelemetry::default());
    let mut scheduler = StreamScheduler::new(
        Arc::clone(&cache) as Arc<dyn CacheStore>,
        vec![
            mirror_provider as Arc<dyn AssetProvider>,
            host_provider as Arc<dyn AssetProvider>,
        ],
        Arc::clone(&telemetry),
    );

    scheduler.enqueue(StreamRequest {
        hash: expected_hash,
        priority: StreamingPriority::P0Spawn,
        range: None,
        expected_range_hash: None,
    });

    let completed = scheduler
        .pump_next()
        .expect("failover must succeed")
        .expect("completed item");

    assert_eq!(
        completed.source_label, "Host",
        "corrupted R2 mirror must fail BLAKE3 verification and fall back to healthy iroh-blobs Host"
    );
    assert_eq!(completed.bytes, healthy_payload);
    assert_eq!(
        telemetry.corrupt_rejections(),
        1,
        "corrupted mirror chunk must increment corrupt_rejections telemetry"
    );
    assert_eq!(
        cache.get_blob(expected_hash).expect("read cache"),
        Some(healthy_payload),
        "only the BLAKE3-verified healthy blob may be written to ShardedLruCacheStore"
    );

    let _ = corrupt_server.join();
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn codecs_xubc7_ktx2_seek_fastcdc_delta_lru_pin_and_staging_ring() {
    // 1. Split lossless mesh codec (`meshopt-pure 1.3.0` + `zstd 0.14.5` trained dictionary + `lz4_flex`).
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for i in 0_u32..120 {
        #[allow(clippy::cast_precision_loss)]
        let fi = i as f32;
        for f in [fi * 0.25, (fi * 0.1).sin(), (fi * 0.1).cos()] {
            vertices.extend_from_slice(&f.to_le_bytes());
        }
        if i >= 2 {
            indices.extend_from_slice(&[i - 2, i - 1, i]);
        }
    }
    let samples: Vec<Vec<u8>> = (0..12)
        .map(|k| {
            let mut s = vertices.clone();
            s[0] = k;
            s
        })
        .collect();
    let sample_refs: Vec<&[u8]> = samples.iter().map(Vec::as_slice).collect();
    let dict = train_zstd_dictionary(&sample_refs, 4096).expect("train zstd dict");

    let encoded_mesh =
        encode_mesh_payload(&vertices, 12, &indices, Some(3), Some(&dict)).expect("encode mesh");
    let decoded_mesh = decode_mesh_payload(&encoded_mesh, Some(&dict)).expect("decode mesh");
    assert_eq!(decoded_mesh.vertices, vertices);
    assert_eq!(decoded_mesh.indices.len(), indices.len());
    // `meshoptimizer::encode_index_buffer` preserves exact triangle winding via cyclic rotation.
    for (dec, orig) in decoded_mesh
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .zip(indices.as_chunks::<3>().0.iter())
    {
        let same_winding = dec == orig
            || *dec == [orig[1], orig[2], orig[0]]
            || *dec == [orig[2], orig[0], orig[1]];
        assert!(
            same_winding,
            "triangle winding changed: {dec:?} vs {orig:?}"
        );
    }

    let lz4_packed = lz4_compress_chunk(&vertices);
    assert_eq!(lz4_decompress_chunk(&lz4_packed).expect("lz4"), vertices);

    // 2. XUBC7 `.ktx2` encode -> `ktx2_slice_offset_len_desc_std` seek table -> BC7 & ASTC 4x4 transcode.
    let rgba = synthetic_rgba8_texture(256, 256);
    let ktx2_bytes = encode_xubc7_ktx2(256, 256, &rgba, true, true).expect("encode XUBC7 ktx2");
    let seek = Ktx2MipSeekTable::parse_from_prefix(&ktx2_bytes).expect("parse seek table");
    assert_eq!(seek.width, 256);
    assert_eq!(seek.height, 256);
    assert_eq!(seek.supercompression_scheme, KTX2_SS_XUBC7);
    assert!(seek.levels.len() >= 8);
    assert!(seek.levels[0].std_slice_length.is_some());
    assert!(seek.p0_base_mips(P0_BASE_MIP_MAX_DIM).len() >= 7);
    assert_eq!(seek.p3_high_res_mips(P0_BASE_MIP_MAX_DIM).len(), 1);

    let bc7 = transcode_ktx2_mip(&ktx2_bytes, 0, GpuTranscodeTarget::Bc7).expect("transcode BC7");
    assert_eq!((bc7.width, bc7.height), (256, 256));
    assert_eq!(bc7.data.len(), 65_536); // 64x64 BC7 blocks * 16 bytes
    let astc =
        transcode_ktx2_mip(&ktx2_bytes, 0, GpuTranscodeTarget::Astc4x4).expect("transcode ASTC4x4");
    assert_eq!(astc.data.len(), 65_536);

    // 3. FastCDC 5.0.0 delta deduplication across a world patch (insert bytes in the middle).
    let mut world_v1 = vec![0_u8; 512 * 1024];
    for (idx, b) in world_v1.iter_mut().enumerate() {
        *b = u8::try_from((idx.wrapping_mul(31) ^ (idx >> 5)) & 0xFF).expect("masked to u8");
    }
    let (_recipe_v1, chunks_v1) = chunk_blob(
        &world_v1,
        DEFAULT_MIN_CHUNK_BYTES,
        DEFAULT_AVG_CHUNK_BYTES,
        DEFAULT_MAX_CHUNK_BYTES,
    );
    let local_hashes: BTreeSet<AssetHash> = chunks_v1.keys().copied().collect();

    let mut world_v2 = world_v1.clone();
    world_v2.splice(200_000..200_000, [0xEE_u8; 4096]); // Mid-blob insertion shifts all later offsets!
    let (recipe_v2, chunks_v2) = chunk_blob(
        &world_v2,
        DEFAULT_MIN_CHUNK_BYTES,
        DEFAULT_AVG_CHUNK_BYTES,
        DEFAULT_MAX_CHUNK_BYTES,
    );
    let delta = compute_delta_plan(&recipe_v2, &local_hashes);
    assert!(
        delta.reuse_ratio() > 0.75,
        "FastCDC must deduplicate shifted world patch (>75% reuse), got {:.1}%",
        delta.reuse_ratio() * 100.0
    );
    let mut merged_chunks = chunks_v1;
    for missing in &delta.missing_chunks {
        merged_chunks.insert(missing.hash, chunks_v2[&missing.hash].clone());
    }
    let rebuilt = reassemble_blob(&recipe_v2, &merged_chunks).expect("reassemble world v2");
    assert_eq!(rebuilt, world_v2);

    // 4. Sharded SSD LRU cache eviction, pinned-world protection, and AOT `.cwasm` caching.
    let cache_dir = unique_temp_cache_dir("lru-pin");
    let mut cfg = CacheConfig::new(&cache_dir, 4_096);
    cfg.lz4_compress_on_disk = false;
    let store = ShardedLruCacheStore::open(cfg).expect("open lru cache");

    let blob_a = vec![0xAA_u8; 1_800];
    let blob_b = vec![0xBB_u8; 1_800];
    let blob_c = vec![0xCC_u8; 1_800];
    let ha = AssetHash::hash_bytes(&blob_a);
    let hb = AssetHash::hash_bytes(&blob_b);
    let hc = AssetHash::hash_bytes(&blob_c);

    store.put_blob(ha, &blob_a).expect("put A");
    store
        .register_world_blobs("voidbreaker-fav", &[ha])
        .expect("register pin");
    store
        .set_world_pinned("voidbreaker-fav", true)
        .expect("pin world");
    store.put_blob(hb, &blob_b).expect("put B");
    // Inserting C exceeds 4,096 B cap: A is pinned, so B MUST be evicted while A survives!
    store
        .put_blob(hc, &blob_c)
        .expect("put C triggers LRU eviction of B");

    assert!(store.contains_blob(ha).expect("A pinned survives"));
    assert!(!store.contains_blob(hb).expect("B unpinned evicted"));
    assert!(store.contains_blob(hc).expect("C resident"));

    let aot_key = AotCacheKey {
        engine_version: "0.2.0-alpha.3".to_owned(),
        target_arch: "x86_64-linux".to_owned(),
        module_hash: ha,
    };
    store
        .put_aot_module(&aot_key, b"cwasm-artifact")
        .expect("put aot");
    assert_eq!(
        store.get_aot_module(&aot_key).expect("get aot"),
        Some(b"cwasm-artifact".to_vec())
    );

    // 5. SwarmPolicy metered-network auto-disable guard & GPU Staging Ring bounded 12 MiB/frame.
    let metered_policy = SwarmPolicy {
        opt_in_enabled: true,
        metered_network: true,
        ..SwarmPolicy::default()
    };
    assert!(!metered_policy.allow_peer_seeding());

    let mut ring = GpuStagingRing::new(DEFAULT_FRAME_UPLOAD_BUDGET_BYTES);
    for idx in 0_u8..4 {
        ring.enqueue(StagedGpuUpload {
            asset_hash: AssetHash::hash_bytes(&[idx]),
            priority: if idx == 3 {
                StreamingPriority::P0Spawn
            } else {
                StreamingPriority::P3Detail
            },
            kind: GpuUploadKind::MeshBuffer,
            payload: vec![idx; 5 * 1024 * 1024], // 5 MiB each (total 20 MiB > 12 MiB/frame cap)
        });
    }
    let frame1 = ring.drain_frame_batch();
    assert_eq!(frame1.uploads.len(), 2); // 10 MiB <= 12 MiB cap
    assert_eq!(frame1.uploads[0].priority, StreamingPriority::P0Spawn);
    let frame2 = ring.drain_frame_batch();
    assert_eq!(frame2.uploads.len(), 2);
    assert_eq!(ring.queued_bytes(), 0);

    let _ = std::fs::remove_dir_all(&cache_dir);
}
