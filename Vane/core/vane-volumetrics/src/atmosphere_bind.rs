//! Dynamic nearest-planet Bevy `0.20` `Atmosphere` and optical-depth binding.

use bevy::light::Atmosphere;
use bevy::light::atmosphere::ScatteringMedium;
use bevy::prelude::*;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use vane_planet::PlanetGravityWell;

/// Physical atmospheric parameters bound dynamically to the nearest planetary body.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlanetaryAtmosphereParams {
    /// Global or origin-relative planetary center in meters.
    pub center: Vec3,
    /// Mean rocky/ocean surface radius in meters.
    pub surface_radius_m: f32,
    /// Top of atmosphere (exosphere boundary) radius in meters.
    pub atmosphere_top_m: f32,
    /// Rayleigh scattering scale multiplier (`1.0` = Earthlike N2/O2 sky).
    pub rayleigh_scale: f32,
    /// Mie aerosol haze scale multiplier (`0.0..5.0`).
    pub mie_scale: f32,
}

impl Default for PlanetaryAtmosphereParams {
    fn default() -> Self {
        Self {
            center: Vec3::ZERO,
            surface_radius_m: 12_000.0,
            atmosphere_top_m: 20_000.0,
            rayleigh_scale: 1.0,
            mie_scale: 0.35,
        }
    }
}

/// Active Bevy resource holding the nearest planet's atmosphere parameters.
#[derive(Resource, Debug, Clone, Default)]
pub struct ActiveAtmosphereBinding {
    /// Currently bound planetary atmosphere descriptor (`None` in deep interstellar void).
    pub active: Option<PlanetaryAtmosphereParams>,
}

impl ActiveAtmosphereBinding {
    /// Binds an atmosphere explicitly from `vane:game/world-volumetrics/set-planet-atmosphere`.
    pub fn set_planet_atmosphere(
        &mut self,
        center: Vec3,
        surface_radius_m: f32,
        atmosphere_top_m: f32,
        rayleigh_scale: f32,
        mie_scale: f32,
    ) {
        self.active = Some(PlanetaryAtmosphereParams {
            center,
            surface_radius_m: surface_radius_m.max(100.0),
            atmosphere_top_m: atmosphere_top_m.max(surface_radius_m + 500.0),
            rayleigh_scale: rayleigh_scale.clamp(0.0, 10.0),
            mie_scale: mie_scale.clamp(0.0, 10.0),
        });
    }

    /// Derives atmospheric parameters directly from a procedural `vane-planet` [`PlanetGravityWell`].
    #[allow(clippy::cast_possible_truncation)]
    pub fn bind_from_planet_well(&mut self, center: Vec3, well: &PlanetGravityWell) {
        if well.atmosphere_height_m <= 1.0 {
            self.active = None;
            return;
        }
        let surface_r = well.surface_radius_m as f32;
        self.active = Some(PlanetaryAtmosphereParams {
            center,
            surface_radius_m: surface_r,
            atmosphere_top_m: surface_r + (well.atmosphere_height_m as f32),
            rayleigh_scale: 1.0,
            mie_scale: 0.35,
        });
    }

    /// Evaluates physical Rayleigh/Mie optical transmittance along a zenith angle `cos_zenith` at
    /// `altitude_m` above `surface_radius_m`.
    pub fn evaluate_transmittance(&self, altitude_m: f32, cos_zenith: f32) -> Vec3 {
        let Some(atm) = self.active else {
            return Vec3::ONE;
        };
        let thickness = (atm.atmosphere_top_m - atm.surface_radius_m).max(1.0);
        let h_norm = (altitude_m.max(0.0) / thickness).clamp(0.0, 1.0);
        let air_mass = 1.0 / cos_zenith.clamp(0.08, 1.0);
        let density_rem = (1.0 - h_norm).powi(2) * air_mass;

        let rayleigh_beta = Vec3::new(0.058, 0.135, 0.331) * atm.rayleigh_scale;
        let mie_beta = Vec3::splat(0.04) * atm.mie_scale;
        let optical_depth = (rayleigh_beta + mie_beta) * density_rem;
        Vec3::new(
            (-optical_depth.x).exp(),
            (-optical_depth.y).exp(),
            (-optical_depth.z).exp(),
        )
    }

    /// Builds a matching Bevy `0.20` [`Atmosphere`] component calibrated for the active world.
    pub fn to_bevy_atmosphere(&self, medium: Handle<ScatteringMedium>) -> Option<Atmosphere> {
        let atm = self.active?;
        let mut comp = Atmosphere::earth(medium);
        comp.inner_radius = atm.surface_radius_m;
        comp.outer_radius = atm.atmosphere_top_m;
        Some(comp)
    }
}
