//! Authoritative server-side planetary terrain patch streaming and radial gravity orchestration.

use glam::DVec3;
use vane_physics::{VANE_GRID_CELL_EDGE_F64, VaneBigPosition, VaneCellCoord, VanePhysicsWorld};
use vane_planet::{
    PhysicsPatchConfig, PlanetError, PlanetGravityWell, PlanetTerrainSpec,
    PlanetaryPhysicsPatchStreamer,
};

/// Server-side authoritative planet patch streamer & radial gravity evaluator.
pub struct PlanetaryServerRuntime {
    /// Terrain specification matching the client and `MoonBit` guest.
    pub spec: PlanetTerrainSpec,
    /// Authoritative radial gravity well.
    pub gravity_well: PlanetGravityWell,
    /// On-demand 4 km `oxijolt` terrain collider streamer.
    pub patch_streamer: PlanetaryPhysicsPatchStreamer,
}

impl PlanetaryServerRuntime {
    /// Constructs a server-authoritative planetary physics runtime anchored at `planet_center`.
    pub fn new(spec: PlanetTerrainSpec, planet_center: DVec3) -> Self {
        let gravity_well = PlanetGravityWell {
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
        let patch_streamer =
            PlanetaryPhysicsPatchStreamer::new(spec, planet_center, PhysicsPatchConfig::default());
        Self {
            spec,
            gravity_well,
            patch_streamer,
        }
    }

    /// Streams 4 km `oxijolt` terrain collision patches around `observer_world_pos` and applies
    /// radial gravity to dynamic entities inside the gravity well.
    ///
    /// # Errors
    /// Returns [`PlanetError`] if `oxijolt` rejects mesh creation/removal or force application.
    pub fn step_observer(
        &mut self,
        observer_world_pos: DVec3,
        physics: &mut VanePhysicsWorld,
        dynamic_entity_ids: &[u64],
        dt_secs: f32,
    ) -> Result<(), PlanetError> {
        let _ = self
            .patch_streamer
            .update_for_observer(observer_world_pos, physics)?;
        for &id in dynamic_entity_ids {
            if let Ok((pos, _, _)) = physics.read_kinematics(id) {
                let env = self.gravity_well.sample_environment(pos);
                if env.in_gravity_well
                    && let Ok(Some(mass)) = physics.body_mass(id)
                {
                    physics.add_force(id, env.gravity_accel * mass, dt_secs)?;
                }
            }
        }
        Ok(())
    }
}
