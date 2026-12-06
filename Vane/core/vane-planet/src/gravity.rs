//! Seamless zero-G orbital flight <-> radial planetary gravity & atmospheric density zones.

use glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};
use vane_physics::{
    BubbleId, BubbleTransferReceipt, PhysicsBubbleRegistry, PhysicsError, VANE_GRID_CELL_EDGE_F64,
    VaneBigPosition, VaneCellCoord,
};

/// Radial gravitational field and atmospheric envelope of a procedural planet.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlanetGravityWell {
    /// Planet center in authoritative `big_space` hierarchical coordinates.
    pub center: VaneBigPosition,
    /// Mean surface radius `R` in meters.
    pub surface_radius_m: f64,
    /// Surface gravitational acceleration magnitude in `m/s^2` (e.g. `9.81`).
    pub surface_gravity_mps2: f32,
    /// Atmosphere ceiling altitude above `surface_radius_m` in meters (e.g. `4_500.0 m`).
    pub atmosphere_height_m: f64,
    /// Hill-sphere orbital gravity cutoff altitude above `surface_radius_m` in meters (e.g. `28_000.0 m`).
    pub gravity_cutoff_alt_m: f64,
}

/// Instantaneous gravitational acceleration and atmospheric density sampled at a ship position.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanetEnvironmentSample {
    /// Altitude above mean sphere radius in meters.
    pub altitude_m: f64,
    /// Radial gravity acceleration vector in `m/s^2` (`Vec3::ZERO` in deep orbit).
    pub gravity_accel: Vec3,
    /// Normalized atmospheric density in `[0.0, 1.0]` (`0.0` in vacuum, `1.0` at sea-level).
    pub atmosphere_density: f32,
    /// `true` when inside the planetary atmosphere trigger zone.
    pub in_atmosphere: bool,
    /// `true` when inside the planetary gravity well.
    pub in_gravity_well: bool,
}

impl PlanetGravityWell {
    /// Evaluates radial gravity and atmospheric density at a planet-relative displacement `delta_m`
    /// (`ship_pos - planet_center`) with zero discontinuities.
    #[allow(clippy::cast_possible_truncation)]
    pub fn sample_environment_delta(&self, delta_m: DVec3) -> PlanetEnvironmentSample {
        let dist = delta_m.length();
        if dist < 1.0 {
            return PlanetEnvironmentSample {
                altitude_m: -self.surface_radius_m,
                gravity_accel: Vec3::ZERO,
                atmosphere_density: 1.0,
                in_atmosphere: true,
                in_gravity_well: true,
            };
        }
        let dir = (delta_m / dist).as_vec3();
        let altitude_m = dist - self.surface_radius_m;

        // Smooth inverse-square falloff tapered cleanly to 0 at gravity_cutoff_alt_m.
        let (in_gravity_well, gravity_accel) = if altitude_m >= self.gravity_cutoff_alt_m {
            (false, Vec3::ZERO)
        } else {
            let ratio = self.surface_radius_m / dist.max(self.surface_radius_m);
            let inv_sq = (ratio * ratio) as f32;
            let edge_t = ((self.gravity_cutoff_alt_m - altitude_m)
                / (self.gravity_cutoff_alt_m * 0.25))
                .clamp(0.0, 1.0) as f32;
            let smooth_t = edge_t * edge_t * (3.0 - 2.0 * edge_t);
            let mag = self.surface_gravity_mps2 * inv_sq * smooth_t;
            (true, -dir * mag)
        };

        // Smooth quadratic atmospheric density ramp inside [0, atmosphere_height_m].
        let (in_atmosphere, atmosphere_density) = if altitude_m >= self.atmosphere_height_m
            || self.atmosphere_height_m <= 0.0
        {
            (false, 0.0)
        } else {
            let norm = ((self.atmosphere_height_m - altitude_m.max(0.0)) / self.atmosphere_height_m)
                .clamp(0.0, 1.0) as f32;
            (true, norm * norm)
        };

        PlanetEnvironmentSample {
            altitude_m,
            gravity_accel,
            atmosphere_density,
            in_atmosphere,
            in_gravity_well,
        }
    }

    /// Evaluates radial gravity and atmospheric density at global `world_pos` relative to
    /// `self.center` (assuming global origin `CellCoord::ZERO`).
    pub fn sample_environment(&self, world_pos: DVec3) -> PlanetEnvironmentSample {
        let center_global = self
            .center
            .offset_from_anchor(VaneCellCoord::ZERO, VANE_GRID_CELL_EDGE_F64);
        self.sample_environment_delta(world_pos - center_global)
    }

    /// Evaluates radial gravity and atmospheric density at a [`VaneBigPosition`] using integer
    /// cell-first subtraction for full multi-million-meter precision.
    pub fn sample_environment_big(&self, ship_pos: VaneBigPosition) -> PlanetEnvironmentSample {
        let delta = ship_pos.offset_from_anchor(self.center.cell_coord(), VANE_GRID_CELL_EDGE_F64)
            - self.center.local;
        self.sample_environment_delta(delta)
    }

    /// Evaluates whether `logical_id` should transition seamlessly between an orbital `PhysicsBubble`
    /// and a planetary surface `PhysicsBubble` (zero velocity loss, zero loading screen).
    ///
    /// # Errors
    /// Returns [`PhysicsError`] if `registry` fails to read or transfer the entity.
    pub fn maybe_handoff_bubble(
        &self,
        registry: &mut PhysicsBubbleRegistry,
        logical_id: u64,
        orbital_bubble: BubbleId,
        planetary_bubble: BubbleId,
        handoff_altitude_m: f64,
    ) -> Result<Option<BubbleTransferReceipt>, PhysicsError> {
        let (current_bubble, big_pos, _, _) = registry.read_big_pose(logical_id)?;
        let delta = big_pos.offset_from_anchor(self.center.cell_coord(), VANE_GRID_CELL_EDGE_F64)
            - self.center.local;
        let altitude_m = delta.length() - self.surface_radius_m;

        if current_bubble == orbital_bubble && altitude_m <= handoff_altitude_m {
            let receipt = registry.transfer_entity(logical_id, planetary_bubble, Some(0.0))?;
            return Ok(Some(receipt));
        }
        if current_bubble == planetary_bubble && altitude_m > handoff_altitude_m + 1_000.0 {
            let receipt = registry.transfer_entity(logical_id, orbital_bubble, Some(0.0))?;
            return Ok(Some(receipt));
        }
        Ok(None)
    }
}
