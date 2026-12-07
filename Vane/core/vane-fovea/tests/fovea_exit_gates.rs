//! Phase 17 Exit-Gate Integration Tests for `vane-fovea` & `vane-stream` 3-Zone Scheduler.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use glam::{Vec2, Vec3};
use vane_fovea::{
    AngularConeScheduler, CameraAngularPredictor, DEFAULT_LOOKAHEAD_MS, FoveaTargetDescriptor,
    FoveaZone, QuadviewPassConfig, VaneFoveaPlugin, VaneVrsBackend, compute_foveal_inset_uniforms,
    pack_visbuffer_tag, unpack_visbuffer_tag, validate_fovea_shaders,
};
use vane_protocol::{AssetHash, StreamingPriority};
use vane_stream::{StreamBudgetTelemetry, StreamScheduler};
use vane_traits::{
    AotCacheKey, AssetProvider, AssetProviderError, ByteRange, CacheError, CacheStats, CacheStore,
    ShadingRate,
};

#[derive(Default)]
struct MemCache(Mutex<BTreeMap<AssetHash, Vec<u8>>>);

impl CacheStore for MemCache {
    fn contains_blob(&self, hash: AssetHash) -> Result<bool, CacheError> {
        Ok(self.0.lock().expect("lock").contains_key(&hash))
    }
    fn get_blob(&self, hash: AssetHash) -> Result<Option<Vec<u8>>, CacheError> {
        Ok(self.0.lock().expect("lock").get(&hash).cloned())
    }
    fn put_blob(&self, hash: AssetHash, bytes: &[u8]) -> Result<(), CacheError> {
        self.0.lock().expect("lock").insert(hash, bytes.to_vec());
        Ok(())
    }
    fn get_aot_module(&self, _key: &AotCacheKey) -> Result<Option<Vec<u8>>, CacheError> {
        Ok(None)
    }
    fn put_aot_module(&self, _key: &AotCacheKey, _cwasm_bytes: &[u8]) -> Result<(), CacheError> {
        Ok(())
    }
    fn set_world_pinned(&self, _world_id: &str, _pinned: bool) -> Result<(), CacheError> {
        Ok(())
    }
    fn stats(&self) -> Result<CacheStats, CacheError> {
        Ok(CacheStats::default())
    }
}

struct MapProvider(BTreeMap<AssetHash, Vec<u8>>);

impl AssetProvider for MapProvider {
    fn source_label(&self) -> &'static str {
        "MockMirror"
    }
    fn fetch_blob(
        &self,
        hash: AssetHash,
        _priority: StreamingPriority,
    ) -> Result<Vec<u8>, AssetProviderError> {
        self.0
            .get(&hash)
            .cloned()
            .ok_or(AssetProviderError::NotFound(hash))
    }
    fn fetch_range(
        &self,
        hash: AssetHash,
        range: ByteRange,
        _priority: StreamingPriority,
    ) -> Result<Vec<u8>, AssetProviderError> {
        let blob = self
            .0
            .get(&hash)
            .ok_or(AssetProviderError::NotFound(hash))?;
        let s = usize::try_from(range.start).unwrap_or(0);
        let l = usize::try_from(range.len).unwrap_or(0);
        Ok(blob[s..s + l].to_vec())
    }
}

#[test]
fn exit_gate_17_1_fovea_shaders_visbuffer_tags_and_vrs_grid() {
    validate_fovea_shaders().expect("vane-fovea WGSL shaders must pass vane-shader-guard");

    // Visibility-buffer packed `(meshlet_id << 8) | tri_local_id` round-trip.
    assert_eq!(unpack_visbuffer_tag(0), None);
    for (meshlet, tri) in [(0_u32, 0_u8), (42, 123), (65_535, 124)] {
        let packed = pack_visbuffer_tag(meshlet, tri);
        assert_eq!(unpack_visbuffer_tag(packed), Some((meshlet, tri)));
    }

    // Quadview inset uniform calculation.
    let uniforms = compute_foveal_inset_uniforms(
        &QuadviewPassConfig::default(),
        [1920, 1080],
        Vec2::splat(0.5),
        90.0,
    );
    assert!(uniforms.inset_max_uv[0] > uniforms.inset_min_uv[0]);
    assert!(uniforms.inset_max_uv[1] > uniforms.inset_min_uv[1]);

    // VrsBackend grid assignment: 1x1 at gaze center, coarse 4x4 at periphery under 120 deg/s pan.
    let mut vrs = VaneVrsBackend::default();
    vrs.generate_foveated_grid(1920, 1080, Vec2::splat(0.5), 90.0, 120.0);
    let (wt, ht) = vrs.grid_dimensions();
    let grid = vrs.rate_grid();
    assert_eq!(grid.len(), (wt * ht) as usize);
    let center_rate = grid[((ht / 2) * wt + (wt / 2)) as usize];
    let corner_rate = grid[0];
    assert_eq!(center_rate, ShadingRate::Rate1x1);
    assert!(matches!(
        corner_rate,
        ShadingRate::Rate2x2 | ShadingRate::Rate4x4
    ));
}

#[test]
fn exit_gate_17_2_3zone_scheduler_reserves_70_pct_foveal_bandwidth_during_120_dps_pan() {
    let mut predictor = CameraAngularPredictor::new(1.0);
    // Simulate a fast 120 deg/s horizontal pan right (+X from -Z) over two 16.667 ms frames.
    let angle_step = 120.0_f32.to_radians() / 60.0;
    predictor.update(Vec3::NEG_Z, 1.0 / 60.0);
    let dir1 = Vec3::new(angle_step.sin(), 0.0, -angle_step.cos());
    predictor.update(dir1, 1.0 / 60.0);
    let dir2 = Vec3::new((2.0 * angle_step).sin(), 0.0, -(2.0 * angle_step).cos());
    predictor.update(dir2, 1.0 / 60.0);

    assert!(
        (predictor.angular_speed_deg_s() - 120.0).abs() < 2.5,
        "expected ~120 deg/s tracked angular velocity, got {}",
        predictor.angular_speed_deg_s()
    );
    let predicted = predictor.predicted_forward(DEFAULT_LOOKAHEAD_MS);
    // Target sitting 21 deg ahead of dir2 (just entering fovea in 150ms = 18 deg further!) must
    // already classify as FovealCore thanks to angular lookahead.
    let target_ahead_angle = 2.0 * angle_step + 21.0_f32.to_radians();
    let target_ahead = Vec3::new(
        target_ahead_angle.sin() * 100.0,
        0.0,
        -target_ahead_angle.cos() * 100.0,
    );
    let cone = AngularConeScheduler::default();
    assert_eq!(
        cone.classify_target(Vec3::ZERO, predicted, target_ahead, 1.0),
        FoveaZone::FovealCore
    );

    // Populate a heavily contended stream queue across FovealCore, MidPeriphery, and OuterPeriphery.
    let mut blobs = BTreeMap::new();
    let mut targets = Vec::new();
    let chunk_size = 4096_usize;
    for i in 0_u8..12 {
        let data = vec![i.wrapping_add(1); chunk_size];
        let hash = AssetHash::hash_bytes(&data);
        blobs.insert(hash, data);
        // 4 targets inside foveal cone, 4 in ~40 deg mid-periphery, 4 in ~85 deg outer periphery
        let offset_deg = match i / 4 {
            0 => f32::from(i) * 3.0,
            1 => 35.0 + f32::from(i - 4) * 3.0,
            _ => 80.0 + f32::from(i - 8) * 3.0,
        };
        let ang = (2.0 * angle_step) + 18.0_f32.to_radians() + offset_deg.to_radians();
        targets.push(FoveaTargetDescriptor {
            hash,
            range: None,
            expected_range_hash: None,
            base_priority: StreamingPriority::P2Horizon,
            world_pos: Vec3::new(ang.sin() * 100.0, 0.0, -ang.cos() * 100.0),
            bounding_radius_m: 1.0,
        });
    }

    let telemetry = Arc::new(StreamBudgetTelemetry::new(4096, 4000));
    let mut scheduler = StreamScheduler::new(
        Arc::new(MemCache::default()),
        vec![Arc::new(MapProvider(blobs))],
        telemetry,
    );
    cone.enqueue_targets(&mut scheduler, Vec3::ZERO, predicted, &targets);

    // Constrained per-frame transfer budget: 5 * 4 KiB = 20 KiB while 48 KiB is queued.
    let report = cone
        .update_and_pump(&mut scheduler, Vec3::ZERO, predicted, &targets, 20_480)
        .expect("foveated batch pump succeeds");

    let total = report.foveal_bytes + report.mid_bytes + report.outer_bytes;
    assert_eq!(total, 20_480);
    #[allow(clippy::cast_precision_loss)]
    let foveal_ratio = (report.foveal_bytes as f64) / (total as f64);
    assert!(
        foveal_ratio >= 0.70,
        "foveal core must receive >= 70% under contention (got {:.1}%)",
        foveal_ratio * 100.0
    );

    // Also verify VaneFoveaPlugin initializes cleanly inside a headless Bevy App.
    let mut app = bevy::prelude::App::new();
    app.add_plugins(VaneFoveaPlugin);
    app.update();
}
