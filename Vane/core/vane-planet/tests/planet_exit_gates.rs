//! Phase 10.2 & Exit Gate 10.2 verification tests for `vane-planet`:
//! - Real `wgpu 30.0.2` WGSL compute execution vs CPU height parity (`< 2 cm` max delta)
//! - Seamless 40 km orbital -> 20 m canyon descent with 4 km `oxijolt` patch streaming,
//!   radial gravity, atmosphere trigger zones, and `PhysicsBubbleRegistry` handoff.

use std::time::Instant;

use glam::{DVec3, Quat, Vec2, Vec3};
use vane_physics::{
    BubbleId, FIXED_PHYSICS_DT, PhysicsBubbleConfig, PhysicsBubbleRegistry,
    VANE_GRID_CELL_EDGE_F64, VaneBigPosition, VaneCellCoord, VanePhysicsBody, VanePhysicsConfig,
    VanePhysicsWorld, VaneTransform, VaneVelocity,
};
use vane_planet::{
    CubeFace, CubesphereComputeEvaluator, PhysicsPatchConfig, PlanetBiome, PlanetGravityWell,
    PlanetTerrainSpec, PlanetaryPhysicsPatchStreamer, QuadNode, QuadtreeLodConfig,
    eval_surface_height_m, scatter_patch_props, select_lod_patches, validate_planet_compute_shader,
};

#[test]
fn wgsl_compute_matches_cpu_within_2cm_across_all_biomes() {
    validate_planet_compute_shader().expect("cubesphere_lod.wgsl must pass vane-shader-guard");

    let gpu = CubesphereComputeEvaluator::new_headless().expect("headless wgpu compute device");
    let biomes = [
        PlanetBiome::AridCanyon,
        PlanetBiome::OceanicArchipelago,
        PlanetBiome::VolcanicBasalt,
        PlanetBiome::IceMoon,
    ];

    let mut total_samples = 0usize;
    let mut worst_delta_m = 0.0_f32;
    let patch_start = Instant::now();

    for (bi, biome) in biomes.iter().enumerate() {
        let spec = PlanetTerrainSpec {
            seed: 0x0000_564F_4944_0001 + bi as u64,
            radius_m: 12_000.0,
            amplitude_m: 650.0,
            noise_freq: 3.2,
            biome: *biome,
        };
        for face in [CubeFace::PosX, CubeFace::PosY, CubeFace::NegZ] {
            let node = QuadNode {
                face,
                depth: 3,
                uv_min: Vec2::new(0.25, 0.375),
                uv_size: 0.125,
                center_dir: Vec3::Y,
                geometric_error_m: 10.0,
            };
            // 65 x 65 = 4,225 vertices per patch -> 12,675 vertices per biome -> 50,700 total.
            let delta = gpu
                .measure_cpu_gpu_max_delta_m(&spec, &node, 65)
                .expect("gpu patch compute");
            total_samples += 65 * 65;
            if delta > worst_delta_m {
                worst_delta_m = delta;
            }
            assert!(
                delta < 0.02,
                "Trigger 10A: GPU vs CPU delta {delta:.5} m exceeded 2 cm on {:?} ({})",
                biome,
                gpu.adapter_name()
            );
        }
    }

    let elapsed = patch_start.elapsed();
    assert!(total_samples >= 50_000);
    println!(
        "GPU compute parity OK on `{}`: {} vertices, worst delta = {:.6} m (< 0.02 m), total elapsed = {:?}",
        gpu.adapter_name(),
        total_samples,
        worst_delta_m,
        elapsed
    );
}

fn verify_probe_drop_collision(
    physics: &mut VanePhysicsWorld,
    planet_center: DVec3,
    canyon_floor_r: f64,
    low_ship_pos: DVec3,
    gravity_accel: Vec3,
) {
    let hit = physics
        .cast_ray(low_ship_pos, Vec3::new(0.0, -250.0, 0.0))
        .expect("raycast")
        .expect("terrain collision hit");
    let hit_r = (hit.point - planet_center).length();
    let delta_m = (hit_r - canyon_floor_r).abs();
    assert!(
        delta_m < 0.02,
        "oxijolt terrain hit delta {delta_m:.5} m exceeded 2 cm"
    );

    let probe = VanePhysicsBody::dynamic_sphere(777, 1.0);
    physics
        .spawn_body_with_mass(
            &probe,
            &VaneTransform::from_position(low_ship_pos),
            &VaneVelocity::default(),
            10.0,
        )
        .expect("spawn probe");
    let probe_mass = physics.body_mass(777).expect("mass").unwrap_or(10.0);
    for _ in 0..180 {
        physics
            .add_force(777, gravity_accel * probe_mass, FIXED_PHYSICS_DT)
            .expect("radial gravity");
        assert!(
            physics
                .step_fixed(FIXED_PHYSICS_DT)
                .expect("step")
                .is_complete()
        );
    }
    let (probe_pos, _, _) = physics.read_kinematics(777).expect("read probe");
    let probe_alt = (probe_pos - planet_center).length() - canyon_floor_r;
    assert!(
        probe_alt > 0.5 && probe_alt < 2.5,
        "probe should collide & rest near terrain surface, got alt={probe_alt:.3} m"
    );
}

#[test]
fn seamless_40km_orbit_to_20m_canyon_descent_streams_4km_oxijolt_patch() {
    let spec = PlanetTerrainSpec {
        seed: 0xDEAD_BEEF_CAFE_2026,
        radius_m: 12_000.0,
        amplitude_m: 550.0,
        noise_freq: 3.5,
        biome: PlanetBiome::AridCanyon,
    };
    let planet_center = DVec3::new(0.0, 0.0, -50_000.0);
    let well = PlanetGravityWell {
        center: VaneBigPosition::from_anchor_offset(
            VaneCellCoord::ZERO,
            planet_center,
            VANE_GRID_CELL_EDGE_F64,
        ),
        surface_radius_m: f64::from(spec.radius_m),
        surface_gravity_mps2: 9.81,
        atmosphere_height_m: 4_500.0,
        gravity_cutoff_alt_m: 28_000.0,
    };

    let mut physics = VanePhysicsWorld::new(VanePhysicsConfig {
        gravity: Vec3::ZERO,
        rollback_history_ticks: 64,
    })
    .expect("init oxijolt");
    let mut streamer =
        PlanetaryPhysicsPatchStreamer::new(spec, planet_center, PhysicsPatchConfig::default());

    // Step 1: High orbit at 40 km altitude -> zero gravity, zero atmosphere, zero terrain patches.
    let orbit_pos = planet_center + DVec3::new(0.0, 12_000.0 + 40_000.0, 0.0);
    let orbit_env = well.sample_environment(orbit_pos);
    assert!(!orbit_env.in_gravity_well);
    assert!(!orbit_env.in_atmosphere);
    assert_eq!(orbit_env.gravity_accel, Vec3::ZERO);
    let (spawned_orb, _) = streamer
        .update_for_observer(orbit_pos, &mut physics)
        .expect("orbit patch update");
    assert_eq!(spawned_orb, 0);
    assert_eq!(streamer.active_patch_count(), 0);

    let orbit_patches = select_lod_patches(
        &spec,
        orbit_pos - planet_center,
        QuadtreeLodConfig::default(),
    );
    assert!(
        !orbit_patches.is_empty() && orbit_patches.len() < 120,
        "orbit LOD count bounded, got {}",
        orbit_patches.len()
    );

    // Step 2: Descent down to 20 m above procedural canyon floor along +Y pole.
    let surface_h = eval_surface_height_m(&spec, Vec3::Y);
    let canyon_floor_r = f64::from(spec.radius_m + surface_h);
    let low_ship_pos = planet_center + DVec3::new(0.0, canyon_floor_r + 20.0, 0.0);
    let low_env = well.sample_environment(low_ship_pos);
    assert!(low_env.in_gravity_well);
    assert!(low_env.in_atmosphere);
    assert!(low_env.gravity_accel.y < -8.0);
    assert!(low_env.atmosphere_density > 0.8);

    let frame_t0 = Instant::now();
    let surface_patches = select_lod_patches(
        &spec,
        low_ship_pos - planet_center,
        QuadtreeLodConfig::default(),
    );
    let (spawned_surf, _) = streamer
        .update_for_observer(low_ship_pos, &mut physics)
        .expect("surface patch stream");
    let stream_ms = frame_t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(spawned_surf, 1);
    assert_eq!(streamer.active_patch_count(), 1);
    assert!(
        stream_ms < 16.6,
        "patch stream + quadtree LOD took {stream_ms:.2} ms (exceeds 16.6 ms budget)"
    );

    let deep_props: usize = surface_patches
        .iter()
        .map(|n| scatter_patch_props(&spec, n, 16).len())
        .sum();
    assert!(
        deep_props > 0,
        "deep surface quadtree patches should scatter spires/rocks"
    );

    verify_probe_drop_collision(
        &mut physics,
        planet_center,
        canyon_floor_r,
        low_ship_pos,
        low_env.gravity_accel,
    );

    // Step 3: Ascend back to 40 km orbit -> patch evicts cleanly.
    let (_, evicted) = streamer
        .update_for_observer(orbit_pos, &mut physics)
        .expect("evict patch");
    assert_eq!(evicted, 1);
    assert_eq!(streamer.active_patch_count(), 0);
}

#[test]
fn orbit_to_planet_bubble_handoff_preserves_velocity_and_position() {
    let planet_center = DVec3::new(0.0, 0.0, -50_000.0);
    let well = PlanetGravityWell {
        center: VaneBigPosition::from_anchor_offset(
            VaneCellCoord::ZERO,
            planet_center,
            VANE_GRID_CELL_EDGE_F64,
        ),
        surface_radius_m: 12_000.0,
        surface_gravity_mps2: 9.81,
        atmosphere_height_m: 4_500.0,
        gravity_cutoff_alt_m: 28_000.0,
    };

    let mut registry = PhysicsBubbleRegistry::new();
    let orbit_id = BubbleId(1);
    let planet_id = BubbleId(2);
    registry
        .create_bubble(PhysicsBubbleConfig::orbital(1, [0, 0, -25], 30_000.0))
        .expect("orbit bubble");
    registry
        .create_bubble(PhysicsBubbleConfig::planetary_surface(
            2,
            [0, 6, -25],
            Vec3::ZERO,
            15_000.0,
        ))
        .expect("planet bubble");

    let ship_spec = VanePhysicsBody::dynamic_sphere(500, 2.5);
    let entry_pos = planet_center + DVec3::new(0.0, 16_000.0, 0.0);
    let entry_vel = VaneVelocity {
        linear: Vec3::new(45.0, -120.0, 15.0),
        angular: Vec3::new(0.0, 0.1, 0.0),
    };
    registry
        .spawn_entity(
            orbit_id,
            ship_spec,
            VaneBigPosition::from_anchor_offset(
                VaneCellCoord::ZERO,
                entry_pos,
                VANE_GRID_CELL_EDGE_F64,
            ),
            Quat::IDENTITY,
            entry_vel,
        )
        .expect("spawn ship");

    let receipt = well
        .maybe_handoff_bubble(&mut registry, 500, orbit_id, planet_id, 5_000.0)
        .expect("handoff")
        .expect("ship inside 5 km handoff altitude");
    assert_eq!(receipt.from_bubble, orbit_id);
    assert_eq!(receipt.to_bubble, planet_id);
    let before = receipt
        .position_before
        .offset_from_anchor(VaneCellCoord::ZERO, VANE_GRID_CELL_EDGE_F64);
    let after = receipt
        .position_after
        .offset_from_anchor(VaneCellCoord::ZERO, VANE_GRID_CELL_EDGE_F64);
    assert!((after - before).length() < 1e-6);
    assert!((receipt.velocity_after.linear - receipt.velocity_before.linear).length() < 1e-5);
}
