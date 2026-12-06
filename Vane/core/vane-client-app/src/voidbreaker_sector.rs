//! Voidbreaker planetary sector streaming, radial gravity, and cockpit HUD telemetry inside
//! `vane-client-app`.

use bevy::prelude::*;
use glam::DVec3;
use vane_physics::{
    FIXED_PHYSICS_DT, VANE_GRID_CELL_EDGE_F64, VaneBigPosition, VaneCellCoord, VanePhysicsBody,
    VanePhysicsSystems, VanePhysicsWorld, VaneTransform,
};
use vane_planet::{
    PhysicsPatchConfig, PlanetBiome, PlanetEnvironmentSample, PlanetGravityWell, PlanetTerrainSpec,
    PlanetaryPhysicsPatchStreamer, QuadtreeLodConfig, select_lod_patches,
};

/// Active Voidbreaker planetary sector configuration and streaming telemetry resource.
#[derive(Resource)]
pub struct VoidbreakerSectorState {
    /// Primary planet terrain specification (`Kharos Canyon` default).
    pub planet_spec: PlanetTerrainSpec,
    /// Authoritative radial gravity well and atmospheric envelope.
    pub gravity_well: PlanetGravityWell,
    /// On-demand 4 km `oxijolt` terrain collision patch streamer.
    pub patch_streamer: PlanetaryPhysicsPatchStreamer,
    /// Whether planetary gravity & patch streaming are currently active for the vertical slice.
    pub sector_active: bool,
    /// Latest number of active Cube-Sphere Quadtree leaf patches.
    pub active_lod_patches: usize,
    /// Latest sampled planetary environment at the local player ship.
    pub last_env: PlanetEnvironmentSample,
    /// Cockpit shield-impact HUD flash intensity `[0.0, 1.0]`.
    pub shield_flash_intensity: f32,
    /// Flight Assist ON/OFF indicator.
    pub flight_assist_enabled: bool,
}

impl Default for VoidbreakerSectorState {
    fn default() -> Self {
        let planet_spec = PlanetTerrainSpec {
            seed: 0x564F_4944_4252_4B31,
            radius_m: 12_000.0,
            amplitude_m: 550.0,
            noise_freq: 3.25,
            biome: PlanetBiome::AridCanyon,
        };
        let center_offset = DVec3::new(0.0, -35_000.0, -40_000.0);
        let gravity_well = PlanetGravityWell {
            center: VaneBigPosition::from_anchor_offset(
                VaneCellCoord::ZERO,
                center_offset,
                VANE_GRID_CELL_EDGE_F64,
            ),
            surface_radius_m: f64::from(planet_spec.radius_m),
            surface_gravity_mps2: 9.81,
            atmosphere_height_m: 4_500.0,
            gravity_cutoff_alt_m: 28_000.0,
        };
        let patch_streamer = PlanetaryPhysicsPatchStreamer::new(
            planet_spec,
            center_offset,
            PhysicsPatchConfig::default(),
        );
        Self {
            planet_spec,
            gravity_well,
            patch_streamer,
            sector_active: false,
            active_lod_patches: 0,
            last_env: PlanetEnvironmentSample {
                altitude_m: 40_000.0,
                gravity_accel: Vec3::ZERO,
                atmosphere_density: 0.0,
                in_atmosphere: false,
                in_gravity_well: false,
            },
            shield_flash_intensity: 0.0,
            flight_assist_enabled: true,
        }
    }
}

/// Bevy plugin wiring `vane-planet` Cube-Sphere LOD selection, 4 km `oxijolt` patch streaming,
/// and radial gravity into [`VanePhysicsSystems`].
#[derive(Debug, Clone, Copy, Default)]
pub struct VanePlanetSectorPlugin;

impl Plugin for VanePlanetSectorPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<VoidbreakerSectorState>().add_systems(
            FixedUpdate,
            step_voidbreaker_planet_sector
                .after(VanePhysicsSystems::SpawnBodies)
                .before(VanePhysicsSystems::StepSimulation),
        );
    }
}

fn step_voidbreaker_planet_sector(
    mut sector: ResMut<VoidbreakerSectorState>,
    mut physics: ResMut<VanePhysicsWorld>,
    ships: Query<(&VanePhysicsBody, &VaneTransform)>,
) {
    if !sector.sector_active {
        return;
    }
    let center = sector
        .gravity_well
        .center
        .offset_from_anchor(VaneCellCoord::ZERO, VANE_GRID_CELL_EDGE_F64);

    if let Some((_, first_tf)) = ships.iter().next() {
        let _ = sector
            .patch_streamer
            .update_for_observer(first_tf.position, &mut physics);
        let patches = select_lod_patches(
            &sector.planet_spec,
            first_tf.position - center,
            QuadtreeLodConfig::default(),
        );
        sector.active_lod_patches = patches.len();
        sector.last_env = sector.gravity_well.sample_environment(first_tf.position);
    }

    for (body, tf) in &ships {
        if body.gravity_factor == 0.0 {
            let env = sector.gravity_well.sample_environment(tf.position);
            if env.in_gravity_well
                && let Ok(Some(mass)) = physics.body_mass(body.logical_id)
            {
                let _ =
                    physics.add_force(body.logical_id, env.gravity_accel * mass, FIXED_PHYSICS_DT);
            }
        }
    }
}
