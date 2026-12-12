//! Scientifically accurate Keplerian orbital mechanics and planetary frames powered by `anise`.
//!
//! Computes J2000-anchored planetary state vectors in meters (`DVec3`) and `m/s`,
//! Hill sphere-of-influence radii, and rotating axial-tilted planetary surface frames.

use std::f64::consts::TAU;

use anise::constants::frames::SUN_J2000;
use anise::prelude::Orbit;
use anise::time::Epoch;
use glam::{DVec3, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Astronomical Unit in meters (IAU 2012 exact definition).
pub const AU_METERS: f64 = 149_597_870_700.0;

/// Speed of light in vacuum (`m/s`).
pub const SPEED_OF_LIGHT_MPS: f64 = 299_792_458.0;

/// Solar standard gravitational parameter (`km^3 / s^2`).
pub const SOLAR_GM_KM3_S2: f64 = 132_712_440_041.939_38;

/// Solar mass in kilograms (`kg`).
pub const SOLAR_MASS_KG: f64 = 1.988_47e30;

/// Earth reference mass in kilograms (`kg`).
pub const EARTH_MASS_KG: f64 = 5.972_2e24;

/// Keplerian elements and spin frame descriptor for an orbiting celestial body.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbitalElements {
    /// Semi-major axis in Astronomical Units (`AU`).
    pub semi_major_axis_au: f64,
    /// Orbital eccentricity (`0.0 <= e < 0.95`).
    pub eccentricity: f64,
    /// Orbital inclination (`deg`).
    pub inclination_deg: f64,
    /// Longitude of ascending node (`deg`).
    pub raan_deg: f64,
    /// Argument of periapsis (`deg`).
    pub arg_periapsis_deg: f64,
    /// Mean anomaly at `t = 0` (`deg`).
    pub mean_anomaly_deg: f64,
    /// Host star gravitational parameter (`km^3 / s^2`).
    pub central_gm_km3_s2: f64,
    /// Planetary obliquity / axial tilt (`deg`).
    pub axial_tilt_deg: f64,
    /// Sidereal rotation period (`s`).
    pub rotation_period_s: f64,
}

/// Heliocentric Cartesian state evaluated via `anise` in simulation meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitalState {
    /// Position relative to host star center in meters (`(X_ecl, Z_ecl, -Y_ecl)`).
    pub position_m: DVec3,
    /// Linear orbital velocity in `m/s`.
    pub velocity_mps: DVec3,
    /// Keplerian orbital period in seconds.
    pub orbital_period_s: f64,
    /// Ephemeris time offset in seconds past J2000.
    pub epoch_et_s: f64,
}

/// Evaluates heliocentric Keplerian position & velocity using `anise::astro::Orbit`.
#[must_use]
pub fn evaluate_keplerian_orbit(elements: &OrbitalElements, elapsed_sim_s: f64) -> OrbitalState {
    let sma_km = (elements.semi_major_axis_au * AU_METERS) / 1_000.0;
    let ecc = elements.eccentricity.clamp(0.0, 0.94);
    let gm_km3_s2 = elements.central_gm_km3_s2.max(1.0);
    let period_s = TAU * (sma_km.powi(3) / gm_km3_s2).sqrt();
    let ma_deg =
        (elements.mean_anomaly_deg + (elapsed_sim_s / period_s.max(1.0)) * 360.0).rem_euclid(360.0);

    let epoch = Epoch::from_et_seconds(elapsed_sim_s);
    let frame = SUN_J2000.with_mu_km3_s2(gm_km3_s2);

    if let Ok(orbit) = Orbit::try_keplerian_mean_anomaly(
        sma_km,
        ecc,
        elements.inclination_deg,
        elements.raan_deg,
        elements.arg_periapsis_deg,
        ma_deg,
        epoch,
        frame,
    ) {
        let r = orbit.radius_km;
        let v = orbit.velocity_km_s;
        // Map J2000 ecliptic XY plane onto Bevy horizontal XZ plane (+Y north ecliptic pole).
        OrbitalState {
            position_m: DVec3::new(r.x, r.z, -r.y) * 1_000.0,
            velocity_mps: DVec3::new(v.x, v.z, -v.y) * 1_000.0,
            orbital_period_s: period_s,
            epoch_et_s: elapsed_sim_s,
        }
    } else {
        // Fallback circular solution should numerical root-finding ever reject degenerate elements.
        let theta = ma_deg.to_radians();
        let rad_m = elements.semi_major_axis_au * AU_METERS;
        OrbitalState {
            position_m: DVec3::new(rad_m * theta.cos(), 0.0, -rad_m * theta.sin()),
            velocity_mps: DVec3::ZERO,
            orbital_period_s: period_s,
            epoch_et_s: elapsed_sim_s,
        }
    }
}

/// Computes the gravitational Hill sphere-of-influence radius (`m`) around an orbiting world.
#[must_use]
pub fn compute_hill_soi_m(semi_major_axis_m: f64, body_mass_kg: f64, star_mass_kg: f64) -> f64 {
    let ratio = (body_mass_kg / (3.0 * star_mass_kg.max(1.0))).max(1e-18);
    semi_major_axis_m * ratio.cbrt()
}

/// Returns the sidereal axial-tilted planetary surface orientation quaternion at `elapsed_sim_s`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Axial spin angle reduced to [0, TAU) before f32 conversion"
)]
pub fn planetary_surface_frame_quat(
    axial_tilt_deg: f64,
    rotation_period_s: f64,
    elapsed_sim_s: f64,
) -> Quat {
    let tilt = Quat::from_rotation_x((axial_tilt_deg as f32).to_radians());
    let period = rotation_period_s.abs().max(60.0);
    let phase = ((elapsed_sim_s / period) * TAU).rem_euclid(TAU) as f32;
    let spin = Quat::from_axis_angle(Vec3::Y, phase);
    (tilt * spin).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anise_orbital_keplerian_positions_and_periods() {
        let earth_like = OrbitalElements {
            semi_major_axis_au: 1.0,
            eccentricity: 0.0167,
            inclination_deg: 0.0,
            raan_deg: 0.0,
            arg_periapsis_deg: 0.0,
            mean_anomaly_deg: 0.0,
            central_gm_km3_s2: SOLAR_GM_KM3_S2,
            axial_tilt_deg: 23.44,
            rotation_period_s: 86_164.0,
        };

        let peri = evaluate_keplerian_orbit(&earth_like, 0.0);
        let expected_period_s = 365.256_36 * 86_400.0;
        let period_rel_err =
            ((peri.orbital_period_s - expected_period_s) / expected_period_s).abs();
        assert!(
            period_rel_err < 1e-3,
            "1 AU solar period mismatch: got={} s expected={} s",
            peri.orbital_period_s,
            expected_period_s
        );

        let expected_peri_m = AU_METERS * (1.0 - 0.0167);
        assert!(
            (peri.position_m.length() - expected_peri_m).abs() < 25_000.0,
            "Perihelion mismatch: got={} expected={}",
            peri.position_m.length(),
            expected_peri_m
        );

        let apo = evaluate_keplerian_orbit(&earth_like, peri.orbital_period_s * 0.5);
        let expected_apo_m = AU_METERS * (1.0 + 0.0167);
        assert!(
            (apo.position_m.length() - expected_apo_m).abs() < 25_000.0,
            "Aphelion mismatch: got={} expected={}",
            apo.position_m.length(),
            expected_apo_m
        );

        let hill = compute_hill_soi_m(AU_METERS, EARTH_MASS_KG, SOLAR_MASS_KG);
        assert!(
            hill > 1.4e9 && hill < 1.6e9,
            "Expected ~1.5e9 m Earth Hill SOI, got {hill}"
        );
    }
}
