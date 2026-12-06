//! Phase 12 Exit Gate 12.2 Verification Suite (`vane-volumetrics`).
//!
//! Covers:
//! - Explicit Bevy `0.20.1` `#26670` volumetric fog regression fix (0.0 ambient glow in vacuum/zero ray length)
//! - WGSL validation of `VOLUMETRIC_FOG_PATCH_26670_WGSL`, `clouds_raymarch.wgsl`, and `froxel_smoke_fire.wgsl`
//! - Real headless `wgpu 30.0.2` GPU compute execution of `clouds_raymarch.wgsl` (`Planar` & `SphericalShell`)
//! - Nearest-planet atmosphere transmittance & `LocalFroxelGrid` blackbody fire + projectile smoke carving

use glam::Vec3;
use vane_physics::VaneBigPosition;
use vane_planet::PlanetGravityWell;
use vane_volumetrics::{
    ActiveAtmosphereBinding, CloudTopology, GpuCloudsRaymarcher, LocalFroxelGrid, VaneCloudsConfig,
    blackbody_kelvin_to_hdr_rgb, integrate_volumetric_fog_patched,
    integrate_volumetric_fog_upstream_buggy, validate_clouds_shader, validate_fog_patch_shader,
    validate_froxel_shader,
};

#[test]
fn exit_gate_12_2_bevy_26670_fog_patch_prevents_zero_density_glow() {
    validate_fog_patch_shader().expect("fog patch shader passes vane-shader-guard");

    let ambient = Vec3::new(0.4, 0.6, 1.0);

    // At ray_length = 0.0 (camera / clear foreground), upstream #26670 emitted full ambient glow `1.0 * ambient`!
    let buggy_zero = integrate_volumetric_fog_upstream_buggy(0.0, 0.05, 0.1, ambient, 1.0);
    assert!(
        buggy_zero.length() > 0.5,
        "upstream #26670 formula wrongly produces non-zero ambient glow at zero ray length"
    );

    let (patched_zero, trans_zero) =
        integrate_volumetric_fog_patched(0.0, 0.05, 0.05, 0.1, ambient, 1.0);
    assert_eq!(patched_zero, Vec3::ZERO);
    assert!((trans_zero - 1.0).abs() < 1e-6);

    // At density = 0.0 (vacuum outside fog volume), patched shader emits strictly zero ambient haze.
    let (patched_vacuum, trans_vac) =
        integrate_volumetric_fog_patched(500.0, 0.0, 0.05, 0.1, ambient, 1.0);
    assert_eq!(patched_vacuum, Vec3::ZERO);
    assert!((trans_vac - 1.0).abs() < 1e-6);

    // Inside dense fog, transmittance drops via Beer-Lambert while scattered light remains bounded.
    let (inscatter, trans_fog) =
        integrate_volumetric_fog_patched(100.0, 1.0, 0.02, 0.08, ambient, 1.0);
    assert!(trans_fog < 0.01);
    assert!(inscatter.length() > 0.1 && inscatter.max_element() <= 1.0);
}

#[test]
fn atmosphere_binding_gpu_clouds_and_froxel_smoke_carving() {
    validate_clouds_shader().expect("clouds_raymarch.wgsl valid");
    validate_froxel_shader().expect("froxel_smoke_fire.wgsl valid");

    // Bind nearest planet atmosphere from vane-planet gravity well spec
    let mut atm = ActiveAtmosphereBinding::default();
    let well = PlanetGravityWell {
        center: VaneBigPosition::default(),
        surface_radius_m: 12_000.0,
        surface_gravity_mps2: 9.81,
        atmosphere_height_m: 4_500.0,
        gravity_cutoff_alt_m: 28_000.0,
    };
    atm.bind_from_planet_well(Vec3::ZERO, &well);
    let space_t = atm.evaluate_transmittance(5_000.0, 1.0);
    let sea_horizon_t = atm.evaluate_transmittance(0.0, 0.12);
    assert!(
        space_t.z > sea_horizon_t.z && sea_horizon_t.x > sea_horizon_t.z,
        "horizon Rayleigh extinction should redden low sun vs exosphere: space={space_t}, horizon={sea_horizon_t}"
    );
    assert!(
        atm.to_bevy_atmosphere(bevy::prelude::Handle::default())
            .is_some()
    );

    // Execute temporal raymarched clouds on real wgpu 30.0.2 Intel LNL Vulkan GPU in both modes.
    let raymarcher = GpuCloudsRaymarcher::new_headless().expect("headless clouds raymarcher");
    let cfg_planar = VaneCloudsConfig {
        topology: CloudTopology::Planar,
        altitude_min_m: 1_200.0,
        altitude_max_m: 3_200.0,
        coverage: 0.72,
        density: 0.08,
        ..Default::default()
    };
    let planar_res = raymarcher
        .raymarch(16, 16, Vec3::new(0.0, 100.0, 0.0), &cfg_planar)
        .expect("planar clouds");
    assert_eq!(planar_res.samples.len(), 256);
    assert!(planar_res.mean_transmittance > 0.0 && planar_res.mean_transmittance <= 1.0);

    let cfg_sphere = VaneCloudsConfig {
        topology: CloudTopology::SphericalShell,
        planet_radius_m: 12_000.0,
        ..cfg_planar
    };
    let sphere_res = raymarcher
        .raymarch(16, 16, Vec3::new(0.0, 12_200.0, 0.0), &cfg_sphere)
        .expect("spherical shell clouds");
    assert_eq!(sphere_res.samples.len(), 256);

    // Local froxel fire + smoke carving (centered on a 2 m froxel cell center `(1, 9, 1)`)
    let mut froxels = LocalFroxelGrid::default();
    let blast_center = Vec3::new(1.0, 9.0, 1.0);
    froxels.spawn_local_volume(blast_center, 8.0, 3_400.0, 4.0, 5.0);
    let (dens_before, temp_before, emit_before) = froxels.sample_at(blast_center);
    assert!(dens_before > 1.0);
    assert!(temp_before > 2_500.0);
    assert!(
        emit_before.x > 1.0,
        "3400 K blackbody explosion must emit HDR radiance > 1.0, got {emit_before}"
    );
    assert_eq!(blackbody_kelvin_to_hdr_rgb(400.0), Vec3::ZERO);

    // Projectile blasts through `blast_center` carving a deterministic smoke tunnel!
    froxels.carve_smoke_volume(blast_center, Vec3::new(0.0, 0.0, 40.0), 6.0);
    let (dens_after, _, _) = froxels.sample_at(blast_center);
    assert!(
        dens_after < dens_before * 0.25,
        "carve_smoke_volume must excavate >75% smoke at blast center: before={dens_before}, after={dens_after}"
    );
}
