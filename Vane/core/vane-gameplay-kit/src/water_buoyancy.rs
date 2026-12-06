//! Gerstner ocean wave height/normal evaluation (`bevy_water 0.20.0` bridge) and multi-point
//! `oxijolt` buoyancy forces (`vane:game/water`).

use std::collections::BTreeMap;

use bevy::prelude::*;
use bevy_water::{WaterPlugin, WaterSettings};
use glam::{DVec3, Vec2, Vec3};
use vane_physics::VanePhysicsWorld;

/// Seawater density in `kg/m^3` used for Archimedean displacement force calculations.
pub const SEAWATER_DENSITY_KG_M3: f32 = 1_025.0;

/// Single directional Gerstner wave component.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GerstnerWave {
    /// Normalized XZ propagation direction.
    pub direction: Vec2,
    /// Wave amplitude in meters.
    pub amplitude: f32,
    /// Spatial wavelength in meters.
    pub wavelength: f32,
    /// Steepness in `[0.0, 1.0]`.
    pub steepness: f32,
    /// Phase speed multiplier.
    pub speed: f32,
}

/// Deterministic ocean surface model synchronized with `bevy_water`'s [`WaterSettings`].
#[derive(Resource, Debug, Clone)]
pub struct WaterSurfaceConfig {
    /// Base sea-level elevation in meters (`y = base_height`).
    pub base_height: f32,
    /// Primary gravity magnitude in `m/s^2`.
    pub gravity_mps2: f32,
    /// Multi-component Gerstner wave spectrum.
    pub waves: Vec<GerstnerWave>,
}

impl Default for WaterSurfaceConfig {
    fn default() -> Self {
        Self {
            base_height: 0.0,
            gravity_mps2: 9.81,
            waves: vec![
                GerstnerWave {
                    direction: Vec2::new(0.8, 0.6).normalize(),
                    amplitude: 0.45,
                    wavelength: 18.0,
                    steepness: 0.45,
                    speed: 1.0,
                },
                GerstnerWave {
                    direction: Vec2::new(-0.35, 0.93).normalize(),
                    amplitude: 0.22,
                    wavelength: 9.5,
                    steepness: 0.35,
                    speed: 1.15,
                },
            ],
        }
    }
}

impl WaterSurfaceConfig {
    /// Evaluates deterministic `(height_y, unit_normal)` at world `(pos_x, pos_z)` and simulation
    /// `time_secs`.
    pub fn sample_surface(&self, pos_x: f32, pos_z: f32, time_secs: f32) -> (f32, Vec3) {
        let xz = Vec2::new(pos_x, pos_z);
        let mut height = self.base_height;
        let mut slope_x = 0.0_f32;
        let mut slope_z = 0.0_f32;

        for wave in &self.waves {
            let dir = wave.direction.normalize_or(Vec2::X);
            let wave_num = std::f32::consts::TAU / wave.wavelength.max(0.25);
            let omega = (self.gravity_mps2 * wave_num).sqrt() * wave.speed;
            let phase = wave_num * dir.dot(xz) - omega * time_secs;
            let (sin_p, cos_p) = phase.sin_cos();

            height += wave.amplitude * sin_p;
            let d_phase = wave_num * wave.amplitude * cos_p * (1.0 + 0.15 * wave.steepness);
            slope_x += dir.x * d_phase;
            slope_z += dir.y * d_phase;
        }

        let normal = Vec3::new(-slope_x, 1.0, -slope_z).normalize_or(Vec3::Y);
        (height, normal)
    }
}

/// Multi-point rigid-body buoyancy descriptor attached to a logical physics entity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuoyancyProfile {
    /// Effective average body density in `kg/m^3` (`< 1025` floats cleanly, `> 1025` sinks).
    pub density_kg_m3: f32,
    /// Linear hydrodynamic water drag coefficient.
    pub linear_drag: f32,
    /// Angular hydrodynamic damping coefficient.
    pub angular_drag: f32,
    /// Sample box half-extents `(hx, hy, hz)` in meters defining the 8 buoyant probes.
    pub half_extents: Vec3,
    /// Total displaced hull volume in `m^3`.
    pub volume_m3: f32,
}

impl Default for BuoyancyProfile {
    fn default() -> Self {
        Self {
            density_kg_m3: 450.0,
            linear_drag: 1.8,
            angular_drag: 2.2,
            half_extents: Vec3::splat(1.0),
            volume_m3: 8.0,
        }
    }
}

/// Registry holding [`BuoyancyProfile`]s configured via `vane:game/water/set-buoyancy-profile`.
#[derive(Resource, Debug, Default, Clone)]
pub struct BuoyancyRegistry {
    /// Configured buoyancy profiles mapped by logical entity ID.
    pub profiles: BTreeMap<u64, BuoyancyProfile>,
}

impl BuoyancyRegistry {
    /// Registers or updates buoyancy settings for `logical_id`.
    pub fn set_buoyancy_profile(
        &mut self,
        logical_id: u64,
        density_kg_m3: f32,
        linear_drag: f32,
        angular_drag: f32,
    ) {
        let entry = self.profiles.entry(logical_id).or_default();
        entry.density_kg_m3 = if density_kg_m3.is_finite() {
            density_kg_m3.clamp(50.0, 20_000.0)
        } else {
            450.0
        };
        entry.linear_drag = if linear_drag.is_finite() {
            linear_drag.max(0.0)
        } else {
            1.5
        };
        entry.angular_drag = if angular_drag.is_finite() {
            angular_drag.max(0.0)
        } else {
            2.0
        };
    }

    /// Evaluates multi-point buoyancy across 8 hull corners and applies deterministic buoyant and
    /// hydrodynamic drag forces to `physics`.
    pub fn step_buoyancy(
        &self,
        physics: &mut VanePhysicsWorld,
        surface: &WaterSurfaceConfig,
        time_secs: f32,
        dt_secs: f32,
    ) {
        let signs = [
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, -1.0, -1.0),
            Vec3::new(-1.0, 1.0, -1.0),
            Vec3::new(1.0, 1.0, -1.0),
            Vec3::new(-1.0, -1.0, 1.0),
            Vec3::new(1.0, -1.0, 1.0),
            Vec3::new(-1.0, 1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
        ];

        for (&logical_id, profile) in &self.profiles {
            let Ok((pos, rot, vel)) = physics.read_kinematics(logical_id) else {
                continue;
            };
            let Ok(Some(mass_kg)) = physics.body_mass(logical_id) else {
                continue;
            };

            // Effective displaced volume scales mass vs configured body density.
            let total_volume = (mass_kg / profile.density_kg_m3.max(1.0)).max(0.01);
            let per_probe_vol = total_volume / 8.0;
            let depth_scale = (profile.half_extents.y * 2.0).max(0.25);

            let mut total_submerged_frac = 0.0_f32;
            for sign in signs {
                let local_pt = sign * profile.half_extents;
                let world_pt = pos + (rot * local_pt).as_dvec3();
                #[allow(clippy::cast_possible_truncation)]
                let (water_y, _) =
                    surface.sample_surface(world_pt.x as f32, world_pt.z as f32, time_secs);
                #[allow(clippy::cast_possible_truncation)]
                let submergence = (water_y - world_pt.y as f32).max(0.0);
                let frac = (submergence / depth_scale).clamp(0.0, 1.0);
                if frac > 0.0 {
                    total_submerged_frac += frac / 8.0;
                    let upward =
                        SEAWATER_DENSITY_KG_M3 * (per_probe_vol * frac) * surface.gravity_mps2;
                    let _ = physics.add_force_at_position(
                        logical_id,
                        Vec3::new(0.0, upward, 0.0),
                        DVec3::new(
                            world_pt.x,
                            pos.y + f64::from((rot * local_pt).y),
                            world_pt.z,
                        ),
                        dt_secs,
                    );
                }
            }

            if total_submerged_frac > 0.0 {
                let drag_force =
                    -vel.linear * (profile.linear_drag * mass_kg * total_submerged_frac);
                let _ = physics.add_force(logical_id, drag_force, dt_secs);

                let ang_impulse = -vel.angular
                    * (profile.angular_drag * mass_kg * total_submerged_frac * dt_secs);
                let _ = physics.add_angular_impulse(logical_id, ang_impulse);
            }
        }
    }
}

/// Plugin initializing `bevy_water` together with [`WaterSurfaceConfig`] and [`BuoyancyRegistry`].
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneWaterPlugin;

impl Plugin for VaneWaterPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<WaterPlugin>() {
            app.add_plugins(WaterPlugin);
        }
        app.init_resource::<WaterSurfaceConfig>()
            .init_resource::<BuoyancyRegistry>()
            .insert_resource(WaterSettings {
                height: 0.0,
                amplitude: 0.5,
                spawn_tiles: None,
                ..Default::default()
            })
            .add_systems(Update, (sync_water_settings, step_water_buoyancy));
    }
}

fn sync_water_settings(surface: Res<WaterSurfaceConfig>, mut settings: ResMut<WaterSettings>) {
    if surface.is_changed() {
        settings.height = surface.base_height;
        if let Some(primary) = surface.waves.first() {
            settings.amplitude = primary.amplitude;
            settings.wave_direction =
                bevy::math::Vec2::new(primary.direction.x, primary.direction.y);
        }
    }
}

fn step_water_buoyancy(
    time: Res<Time>,
    surface: Res<WaterSurfaceConfig>,
    registry: Res<BuoyancyRegistry>,
    mut physics: ResMut<VanePhysicsWorld>,
) {
    let dt = time.delta_secs().clamp(1.0 / 240.0, 1.0 / 20.0);
    registry.step_buoyancy(&mut physics, &surface, time.elapsed_secs(), dt);
}
