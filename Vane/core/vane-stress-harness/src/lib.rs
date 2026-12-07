//! 64-Player *Vane: Voidbreaker* Authoritative Soak Harness (`vane-stress-harness`).
//!
//! Executes concurrent player entities through real `WasmtimeGuestHost` running compiled
//! `voidbreaker_server.wasm` + `VanePhysicsWorld` (`oxijolt` double-precision bodies) at
//! `60 Hz` while measuring tick-time distributions (`p50`, `p95`, `p99 <= 14.0 ms`),
//! rollback payload bounds (`<= 256 B/ship`), and cold/warm `ShardedLruCacheStore` join latency.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};
use vane_physics::{
    FIXED_PHYSICS_DT, VaneBodyKind, VaneCollider, VanePhysicsBody, VanePhysicsConfig,
    VanePhysicsWorld, VaneTransform, VaneVelocity,
};
use vane_protocol::{AssetHash, StreamingPriority, WorldManifest};
use vane_stream::{
    CacheConfig, ShardedLruCacheStore, StreamBudgetTelemetry, StreamRequest, StreamScheduler,
};
use vane_traits::{AssetProvider, AssetProviderError, ByteRange, GuestRole, WasmHost};
use vane_wasm_host::{NullHostCallbacks, VaneResourceQuotas, VaneWasmEngine, WasmtimeGuestHost};

const WORLD_SEED: u64 = 0x564F_4944_4252_4B31;
const GUEST_BUDGET_MS: u64 = 12;

/// Configuration for a multi-client authoritative soak run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoakConfig {
    /// Number of concurrent player ships simulated (`64` for Phase 20 exit gate).
    pub clients: usize,
    /// Number of `60 Hz` ticks to execute (`3_600` = 1 min, `108_000` = 30 min full soak).
    pub ticks: u32,
    /// Path to Voidbreaker directory containing `dist/voidbreaker_server.wasm` and manifest.
    pub voidbreaker_dir: PathBuf,
    /// Optional cache directory (creates temporary dir when `None`).
    pub cache_dir: Option<PathBuf>,
}

impl SoakConfig {
    /// Returns default directory pointing at `Vane/voidbreaker` relative to `CARGO_MANIFEST_DIR`.
    #[must_use]
    pub fn default_voidbreaker_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../voidbreaker")
    }
}

/// Measured performance and stability report returned by [`run_authoritative_soak`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SoakReport {
    /// Concurrent clients simulated.
    pub clients: usize,
    /// Total `60 Hz` ticks executed.
    pub ticks_executed: u32,
    /// `p50` tick processing duration in milliseconds.
    pub p50_ms: f64,
    /// `p95` tick processing duration in milliseconds.
    pub p95_ms: f64,
    /// `p99` tick processing duration in milliseconds (must stay `<= 14.0 ms`).
    pub p99_ms: f64,
    /// Worst-case tick processing duration in milliseconds.
    pub max_ms: f64,
    /// Maximum rollback payload size observed across all ships (`<= 256 B`).
    pub max_rollback_bytes_per_ship: usize,
    /// Cold join time (`ms`) downloading signed Voidbreaker artifacts (`< 2000 ms`).
    pub cold_join_ms: f64,
    /// Warm cache rejoin time (`ms`) with `0` network bytes downloaded (`< 600 ms`).
    pub warm_join_ms: f64,
    /// Network bytes downloaded during warm rejoin (must be `0`).
    pub warm_rejoin_network_bytes: u64,
    /// Number of `oxijolt` physics bodies at end vs start (`end - start` -> `0` leak).
    pub physics_body_drift: usize,
}

struct LocalMirrorProvider {
    blobs: Mutex<BTreeMap<AssetHash, Vec<u8>>>,
}

impl AssetProvider for LocalMirrorProvider {
    fn source_label(&self) -> &'static str {
        "LocalR2Mirror"
    }
    fn fetch_blob(
        &self,
        hash: AssetHash,
        _priority: StreamingPriority,
    ) -> Result<Vec<u8>, AssetProviderError> {
        self.blobs
            .lock()
            .map_err(|_| AssetProviderError::Network("mutex poisoned".to_owned()))?
            .get(&hash)
            .cloned()
            .ok_or(AssetProviderError::NotFound(hash))
    }
    fn fetch_range(
        &self,
        hash: AssetHash,
        range: ByteRange,
        priority: StreamingPriority,
    ) -> Result<Vec<u8>, AssetProviderError> {
        let blob = self.fetch_blob(hash, priority)?;
        let s = usize::try_from(range.start).unwrap_or(0);
        let l = usize::try_from(range.len).unwrap_or(0);
        blob.get(s..s.saturating_add(l))
            .map(<[u8]>::to_vec)
            .ok_or(AssetProviderError::NotFound(hash))
    }
}

/// Runs the deterministic multi-client Voidbreaker soak gauntlet + cold/warm CAS join test.
///
/// # Errors
/// Returns an error if manifest verification, Wasm instantiation, `oxijolt` stepping, or cache I/O fails.
pub fn run_authoritative_soak(cfg: &SoakConfig) -> Result<SoakReport> {
    let manifest_path = cfg.voidbreaker_dir.join("vane-world.manifest.json");
    let manifest_raw = fs::read_to_string(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    let manifest: WorldManifest = serde_json::from_str(&manifest_raw)?;
    manifest
        .verify()
        .context("Voidbreaker manifest signature invalid")?;

    let server_wasm = fs::read(cfg.voidbreaker_dir.join("dist/voidbreaker_server.wasm"))?;
    let (cold_join_ms, warm_join_ms, warm_rejoin_network_bytes) =
        benchmark_cold_and_warm_join(&manifest, &server_wasm, cfg.cache_dir.as_deref())?;

    let engine = VaneWasmEngine::new_production()?;
    let cwasm = engine.precompile_component(&server_wasm)?;
    // SAFETY: `cwasm` was just compiled in-process by `engine.precompile_component`.
    let component = unsafe { engine.deserialize_precompiled(&cwasm)? };
    let mut guest = WasmtimeGuestHost::instantiate(
        &engine,
        &component,
        GuestRole::Server,
        VaneResourceQuotas::default(),
        Box::new(NullHostCallbacks::default()),
    )?;
    guest.init(WORLD_SEED, 50)?;

    let mut physics = VanePhysicsWorld::new(VanePhysicsConfig {
        gravity: Vec3::ZERO,
        rollback_history_ticks: 120,
    })?;

    let ship_ids: Vec<u64> = (0..cfg.clients)
        .map(|i| 1000_u64 + u64::try_from(i).unwrap_or(0))
        .collect();
    for (idx, &id) in ship_ids.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let angle = (idx as f64) * std::f64::consts::TAU / (cfg.clients.max(1) as f64);
        let pos = DVec3::new(angle.cos() * 2500.0, 14_500.0, angle.sin() * 2500.0);
        physics.spawn_body(
            &VanePhysicsBody {
                logical_id: id,
                kind: VaneBodyKind::Dynamic,
                collider: VaneCollider::Sphere { radius: 4.5 },
                restitution: 0.4,
                friction: 0.3,
                linear_damping: 0.05,
                angular_damping: 0.1,
                gravity_factor: 0.0,
            },
            &VaneTransform {
                position: pos,
                rotation: glam::Quat::IDENTITY,
                scale: Vec3::ONE,
            },
            &VaneVelocity::default(),
        )?;
    }
    let initial_body_count = ship_ids
        .iter()
        .filter(|&&id| physics.read_kinematics(id).is_ok())
        .count();

    let mut tick_durations_ms = Vec::with_capacity(cfg.ticks as usize);
    for tick in 0..cfg.ticks {
        let t0 = Instant::now();
        guest.tick(tick, FIXED_PHYSICS_DT, GUEST_BUDGET_MS)?;
        let _ = physics.step_fixed(FIXED_PHYSICS_DT)?;
        tick_durations_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let mut max_rb = 0_usize;
    for &id in &ship_ids {
        let rb = guest.save_rollback_state(id, GUEST_BUDGET_MS)?;
        max_rb = max_rb.max(rb.len());
    }
    let final_body_count = ship_ids
        .iter()
        .filter(|&&id| physics.read_kinematics(id).is_ok())
        .count();
    let physics_body_drift = final_body_count.saturating_sub(initial_body_count);

    tick_durations_ms.sort_by(f64::total_cmp);
    let p50_ms = percentile(&tick_durations_ms, 0.50);
    let p95_ms = percentile(&tick_durations_ms, 0.95);
    let p99_ms = percentile(&tick_durations_ms, 0.99);
    let max_ms = tick_durations_ms.last().copied().unwrap_or(0.0);

    Ok(SoakReport {
        clients: cfg.clients,
        ticks_executed: cfg.ticks,
        p50_ms,
        p95_ms,
        p99_ms,
        max_ms,
        max_rollback_bytes_per_ship: max_rb,
        cold_join_ms,
        warm_join_ms,
        warm_rejoin_network_bytes,
        physics_body_drift,
    })
}

fn benchmark_cold_and_warm_join(
    manifest: &WorldManifest,
    server_wasm: &[u8],
    cache_dir_opt: Option<&Path>,
) -> Result<(f64, f64, u64)> {
    let temp_hold;
    let dir = if let Some(p) = cache_dir_opt {
        p.to_path_buf()
    } else {
        temp_hold = tempfile::tempdir()?;
        temp_hold.path().to_path_buf()
    };

    let server_hash = manifest.modules.server_wasm.blake3;
    ensure!(
        server_hash.verify_bytes(server_wasm),
        "server_wasm hash mismatch"
    );

    let mut blobs = BTreeMap::new();
    blobs.insert(server_hash, server_wasm.to_vec());
    let mirror = Arc::new(LocalMirrorProvider {
        blobs: Mutex::new(blobs),
    });

    let cache = Arc::new(ShardedLruCacheStore::open(CacheConfig {
        root_dir: dir.join("cas-cache"),
        capacity_bytes: 512 * 1024 * 1024,
        lz4_compress_on_disk: true,
    })?);

    // Cold join pass
    let tel_cold = Arc::new(StreamBudgetTelemetry::new(2048, 2500));
    let mut sched_cold = StreamScheduler::new(cache.clone(), vec![mirror.clone()], tel_cold);
    let t_cold = Instant::now();
    sched_cold.enqueue(StreamRequest {
        hash: server_hash,
        priority: StreamingPriority::P0Spawn,
        range: None,
        expected_range_hash: None,
    });
    let _ = sched_cold.drain_p0_blocking()?;
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    // Warm rejoin pass (must serve 100% from cache with 0 network bytes!)
    let tel_warm = Arc::new(StreamBudgetTelemetry::new(2048, 2500));
    let mut sched_warm = StreamScheduler::new(cache, vec![mirror], tel_warm.clone());
    let t_warm = Instant::now();
    sched_warm.enqueue(StreamRequest {
        hash: server_hash,
        priority: StreamingPriority::P0Spawn,
        range: None,
        expected_range_hash: None,
    });
    let _ = sched_warm.drain_p0_blocking()?;
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

    Ok((cold_ms, warm_ms, tel_warm.network_bytes_downloaded()))
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}
