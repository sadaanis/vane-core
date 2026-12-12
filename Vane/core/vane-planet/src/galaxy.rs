//! Deterministic 64-bit infinite procedural galaxy generator & 8 Campaign Anchor Systems.
//!
//! Derives star systems across a 64-bit galactic lattice (`GalaxyCoord -> Sector -> Star`),
//! computes Titius-Bode planetary orbits (`anise`), frost lines, spectral radiation, and
//! biome assignments while pinning the 8 Campaign Anchor Systems verbatim.

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::orbital::{
    AU_METERS, EARTH_MASS_KG, OrbitalElements, SOLAR_GM_KM3_S2, SOLAR_MASS_KG, compute_hill_soi_m,
    evaluate_keplerian_orbit,
};
use crate::{PlanetBiome, PlanetTerrainSpec};

/// Number of hand-pinned Voidbreaker campaign star systems (`system_index 0..8`).
pub const CAMPAIGN_ANCHOR_COUNT: usize = 8;

/// Harvard spectral classification driving star scale, temperature, frost line, and lighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpectralClass {
    /// Luminous hot O-type blue hypergiant (`34,000 K`).
    OClass,
    /// Ice-blue B-type giant (`14,200 K`).
    BClass,
    /// White-blue A-type star (`8,600 K`).
    AClass,
    /// Pale cream F-type star (`6,700 K`).
    FClass,
    /// Golden-white G2V solar analog (`5,800 K`).
    GClass,
    /// Warm amber K-type orange dwarf (`4,350 K`).
    KClass,
    /// Crimson M-type red dwarf (`3,450 K`).
    MClass,
}

impl SpectralClass {
    /// Human-readable Harvard spectral designation.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::OClass => "O8V Blue Hypergiant",
            Self::BClass => "B3III Blue Giant",
            Self::AClass => "A2V Ivory Star",
            Self::FClass => "F5V White-Gold Star",
            Self::GClass => "G2V Yellow Star",
            Self::KClass => "K4V Amber Dwarf",
            Self::MClass => "M1V Crimson Dwarf",
        }
    }

    /// Surface photosphere effective temperature in Kelvin.
    #[must_use]
    pub const fn temp_kelvin(self) -> u32 {
        match self {
            Self::OClass => 34_000,
            Self::BClass => 14_200,
            Self::AClass => 8_600,
            Self::FClass => 6_700,
            Self::GClass => 5_800,
            Self::KClass => 4_350,
            Self::MClass => 3_450,
        }
    }

    /// Stellar mass relative to Sol.
    #[must_use]
    pub const fn mass_solar(self) -> f64 {
        match self {
            Self::OClass => 18.0,
            Self::BClass => 5.4,
            Self::AClass => 2.1,
            Self::FClass => 1.35,
            Self::GClass => 1.0,
            Self::KClass => 0.72,
            Self::MClass => 0.42,
        }
    }

    /// Bolometric luminosity relative to Sol.
    #[must_use]
    pub const fn luminosity_solar(self) -> f64 {
        match self {
            Self::OClass => 850.0,
            Self::BClass => 120.0,
            Self::AClass => 18.0,
            Self::FClass => 2.8,
            Self::GClass => 1.0,
            Self::KClass => 0.28,
            Self::MClass => 0.05,
        }
    }

    /// Real 1:1 physical photosphere radius in meters (Sol = `696,340 km`).
    #[must_use]
    pub const fn physical_radius_m(self) -> f64 {
        match self {
            Self::OClass => 2_850_000_000.0,
            Self::BClass => 1_750_000_000.0,
            Self::AClass => 1_120_000_000.0,
            Self::FClass => 870_000_000.0,
            Self::GClass => 696_340_000.0,
            Self::KClass => 515_000_000.0,
            Self::MClass => 310_000_000.0,
        }
    }

    /// Water-ice frost line distance in AU (`~2.7 * sqrt(L/L_sun)`).
    #[must_use]
    pub fn frost_line_au(self) -> f64 {
        2.7 * self.luminosity_solar().sqrt()
    }

    /// HDR emissive core RGB values (scaled `> 1.0` for Bevy Bloom).
    #[must_use]
    pub const fn hdr_core_rgb(self) -> [f32; 3] {
        match self {
            Self::OClass => [4.2, 6.8, 12.5],
            Self::BClass => [4.8, 7.2, 11.2],
            Self::AClass => [7.5, 8.2, 10.5],
            Self::FClass => [8.8, 8.2, 6.4],
            Self::GClass => [8.6, 6.8, 3.8],
            Self::KClass => [8.2, 4.1, 1.4],
            Self::MClass => [7.8, 2.1, 1.2],
        }
    }

    /// Directional sunlight tint across the system.
    #[must_use]
    pub const fn light_rgb(self) -> [f32; 3] {
        match self {
            Self::OClass => [0.74, 0.86, 1.0],
            Self::BClass => [0.80, 0.90, 1.0],
            Self::AClass => [0.92, 0.95, 1.0],
            Self::FClass => [1.0, 0.97, 0.90],
            Self::GClass => [1.0, 0.94, 0.85],
            Self::KClass => [1.0, 0.78, 0.56],
            Self::MClass => [1.0, 0.64, 0.48],
        }
    }
}

/// Identifies the 8 campaign systems pinned deterministically atop the infinite galaxy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CampaignAnchorId {
    /// Act II / Hub — Kharos Reach (`system_index = 0`).
    KharosReach = 0,
    /// Act I — Pelagos System (`system_index = 1`).
    PelagosSystem = 1,
    /// Act III — Helios Gate (`system_index = 2`).
    HeliosGate = 2,
    /// Act IV — Null-Archive IV (`system_index = 3`).
    NullArchiveIV = 3,
    /// Act V — The Binary Forge (`system_index = 4`).
    BinaryForge = 4,
    /// Frontier Corridor — Vespera Drift (`system_index = 5`).
    VesperaDrift = 5,
    /// Outer Sector — Draconis Verge (`system_index = 6`).
    DraconisVerge = 6,
    /// Deep Rim — Cygnus Hollow (`system_index = 7`).
    CygnusHollow = 7,
}

impl CampaignAnchorId {
    /// Looks up a pinned campaign anchor for `system_index`.
    #[must_use]
    pub const fn from_system_index(idx: u64) -> Option<Self> {
        match idx {
            0 => Some(Self::KharosReach),
            1 => Some(Self::PelagosSystem),
            2 => Some(Self::HeliosGate),
            3 => Some(Self::NullArchiveIV),
            4 => Some(Self::BinaryForge),
            5 => Some(Self::VesperaDrift),
            6 => Some(Self::DraconisVerge),
            7 => Some(Self::CygnusHollow),
            _ => None,
        }
    }

    /// Canonical campaign star system name.
    #[must_use]
    pub const fn system_name(self) -> &'static str {
        match self {
            Self::KharosReach => "Kharos Reach",
            Self::PelagosSystem => "Pelagos System",
            Self::HeliosGate => "Helios Gate",
            Self::NullArchiveIV => "Null-Archive IV",
            Self::BinaryForge => "The Binary Forge",
            Self::VesperaDrift => "Vespera Drift",
            Self::DraconisVerge => "Draconis Verge",
            Self::CygnusHollow => "Cygnus Hollow",
        }
    }
}

/// 64-bit galactic sector coordinate for infinite star addressing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GalaxyCoord {
    /// 100-parsec galactic sector integer coordinates `(x, y, z)`.
    pub sector: [i64; 3],
    /// Star slot inside the sector.
    pub star_slot: u32,
}

impl GalaxyCoord {
    /// Maps a sequential `system_index` into its deterministic galactic lattice coordinate.
    #[must_use]
    #[expect(
        clippy::cast_possible_wrap,
        reason = "16-bit sector slices fit cleanly inside i64"
    )]
    pub const fn from_system_index(system_index: u64) -> Self {
        let sx = (system_index % 64) as i64;
        let sy = ((system_index / 64) % 16) as i64 - 8;
        let sz = (system_index / 1024) as i64;
        let slot = (system_index % 256) as u32;
        Self {
            sector: [sx, sy, sz],
            star_slot: slot,
        }
    }
}

/// Deterministic splitmix64 PRNG helper.
#[must_use]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic 64-bit star system seed derived from `system_index`.
#[must_use]
pub const fn system_seed_for_index(system_index: u64) -> u64 {
    splitmix64(0x564F_4944_4252_4B31 ^ system_index.wrapping_mul(0xD1B5_4A32_D192_ED03))
}

/// Body archetype generated inside a 1:1 star system blueprint.
#[derive(Debug, Clone)]
pub enum GalaxyBodyArchetype {
    /// Host star (`radius_m` = true photosphere radius).
    Star {
        /// Harvard spectral class.
        spectral: SpectralClass,
    },
    /// Landable solid rocky world with `vane-planet` terrain generator spec.
    RockyPlanet {
        /// Procedural terrain parameters.
        terrain: PlanetTerrainSpec,
        /// Ocean presence (`OceanicArchipelago`).
        has_ocean: bool,
        /// Daytime upper-atmosphere scatter RGB (`sRGB`).
        sky_day_rgb: [f32; 3],
        /// Atmospheric height (`m`).
        atmosphere_height_m: f32,
        /// Cloud deck opacity `[0.25, 0.85]`.
        cloud_opacity: f32,
    },
    /// Colossal 1:1 Jovian/Saturnian gas giant.
    GasGiant {
        /// Primary cloud band tint (`sRGB`).
        primary_rgb: [f32; 3],
        /// Storm belt tint (`sRGB`).
        band_rgb: [f32; 3],
        /// Atmospheric limb tint (`sRGB`).
        halo_rgb: [f32; 3],
        /// Whether planetary rings encircle this giant.
        has_rings: bool,
        /// Axial ring tilt (`rad`).
        ring_tilt_rad: f32,
        /// Outer cloud pressure scale height (`m`).
        atmosphere_height_m: f32,
    },
}

/// Complete physical descriptor for one generated celestial body.
#[derive(Debug, Clone)]
pub struct GalaxyBodyBlueprint {
    /// Sequential body index within the active system (`0` = central star).
    pub id: usize,
    /// Display name (e.g. `"Kharos Prime"`).
    pub name: String,
    /// Heliocentric double-precision world coordinates in meters (`m`).
    pub world_pos_m: DVec3,
    /// Orbital velocity in `m/s`.
    pub velocity_mps: DVec3,
    /// Physical radius used for visual/LOD projection in meters (`m`).
    pub render_radius_m: f64,
    /// Scientific body radius in kilometers (`km`).
    pub scientific_radius_km: f64,
    /// Gravitational Hill SOI radius (`m`).
    pub hill_soi_m: f64,
    /// Surface gravity (`m/s^2`).
    pub surface_gravity_mps2: f32,
    /// Keplerian elements around the host star (`None` for the star itself).
    pub orbital_elements: Option<OrbitalElements>,
    /// Detailed archetype parameters.
    pub archetype: GalaxyBodyArchetype,
}

/// Deterministic blueprint for an entire 1:1 scale star system.
#[derive(Debug, Clone)]
pub struct GalaxySystemBlueprint {
    /// Star system index (`0..8` = Campaign Anchors, `8..` = infinite procedural galaxy).
    pub system_index: u64,
    /// Deterministic 64-bit seed.
    pub seed: u64,
    /// Galactic sector address.
    pub coord: GalaxyCoord,
    /// Pinned campaign anchor ID if this is one of the 8 hero systems.
    pub campaign_anchor: Option<CampaignAnchorId>,
    /// System display name.
    pub system_name: String,
    /// Dominant star spectral class.
    pub spectral: SpectralClass,
    /// Frost line distance (`AU`).
    pub frost_line_au: f64,
    /// Primary spawn planet ID (`bodies[1]`).
    pub home_planet_id: usize,
    /// All generated celestial bodies in heliocentric order.
    pub bodies: Vec<GalaxyBodyBlueprint>,
}

fn biome_sky_color(biome: PlanetBiome) -> [f32; 3] {
    match biome {
        PlanetBiome::AridCanyon => [0.56, 0.36, 0.24],
        PlanetBiome::OceanicArchipelago => [0.22, 0.52, 0.84],
        PlanetBiome::VolcanicBasalt => [0.42, 0.16, 0.10],
        PlanetBiome::IceMoon => [0.46, 0.72, 0.88],
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Seed modulo cleanly selects table slices"
)]
fn system_display_name(system_index: u64, seed: u64) -> String {
    const PREFIXES: [&str; 12] = [
        "Kharos", "Vespera", "Aurelia", "Cygnus", "Nereid", "Solis", "Valkor", "Thalassa",
        "Draconis", "Hyperion", "Zephyria", "Astral",
    ];
    const SUFFIXES: [&str; 8] = [
        "Reach", "Drift", "Expanse", "Rift", "Verge", "Hollow", "Basin", "Crown",
    ];
    if let Some(anchor) = CampaignAnchorId::from_system_index(system_index) {
        return anchor.system_name().to_owned();
    }
    let p = PREFIXES[(seed as usize) % PREFIXES.len()];
    let s = SUFFIXES[((seed >> 8) as usize) % SUFFIXES.len()];
    let sector = (system_index % 999) + 1;
    format!("{p} {s} {sector:03}")
}

#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Generates complete 1:1 Keplerian star system across Titius-Bode AU orbits"
)]
/// Deterministically generates any star system in the 64-bit infinite galaxy (`0..=u64::MAX`),
/// with Campaign Anchors (`0..8`) overridden to exact narrative/biome specifications.
#[must_use]
pub fn generate_galaxy_system(system_index: u64, epoch_s: f64) -> GalaxySystemBlueprint {
    let seed = system_seed_for_index(system_index);
    let anchor = CampaignAnchorId::from_system_index(system_index);
    let system_name = system_display_name(system_index, seed);
    let coord = GalaxyCoord::from_system_index(system_index);

    let mut rng = seed;
    let mut next_f = |lo: f64, hi: f64| -> f64 {
        rng = splitmix64(rng);
        let u = ((rng >> 11) as f64) / ((1_u64 << 53) as f64);
        lo + (hi - lo) * u.clamp(0.0, 1.0)
    };

    let spectral = match anchor {
        Some(CampaignAnchorId::KharosReach) => SpectralClass::GClass,
        Some(CampaignAnchorId::PelagosSystem) => SpectralClass::KClass,
        Some(CampaignAnchorId::HeliosGate) => SpectralClass::BClass,
        Some(CampaignAnchorId::NullArchiveIV) => SpectralClass::MClass,
        Some(CampaignAnchorId::BinaryForge | CampaignAnchorId::CygnusHollow) => {
            SpectralClass::OClass
        }
        Some(CampaignAnchorId::VesperaDrift) => SpectralClass::FClass,
        Some(CampaignAnchorId::DraconisVerge) => SpectralClass::AClass,
        None => match (seed >> 16) % 7 {
            0 => SpectralClass::GClass,
            1 => SpectralClass::KClass,
            2 => SpectralClass::BClass,
            3 => SpectralClass::MClass,
            4 => SpectralClass::FClass,
            5 => SpectralClass::AClass,
            _ => SpectralClass::OClass,
        },
    };

    let star_mass_kg = spectral.mass_solar() * SOLAR_MASS_KG;
    let star_gm_km3_s2 = spectral.mass_solar() * SOLAR_GM_KM3_S2;
    let star_radius_m = spectral.physical_radius_m();
    let frost_line_au = spectral.frost_line_au();

    let mut bodies = Vec::with_capacity(6);
    bodies.push(GalaxyBodyBlueprint {
        id: 0,
        name: match anchor {
            Some(CampaignAnchorId::KharosReach) => "Kharos Sol".to_owned(),
            Some(CampaignAnchorId::BinaryForge) => "Binary Forge Primary".to_owned(),
            _ => format!("{system_name} Star"),
        },
        world_pos_m: DVec3::ZERO,
        velocity_mps: DVec3::ZERO,
        render_radius_m: star_radius_m,
        scientific_radius_km: star_radius_m / 1_000.0,
        hill_soi_m: 35.0 * AU_METERS,
        surface_gravity_mps2: 274.0,
        orbital_elements: None,
        archetype: GalaxyBodyArchetype::Star { spectral },
    });

    // Titius-Bode semi-major axes (AU) spanning inner rocky -> gas giants -> outer ice rim (up to 30 AU)
    let sma_list_au: [f64; 5] = if system_index == 0 {
        [1.00, 1.52, 5.20, 19.20, 29.50]
    } else {
        let scale = (frost_line_au / 2.7).clamp(0.45, 2.2);
        [
            (0.4 + 0.3 * 1.0) * scale,
            (0.4 + 0.3 * 2.0) * scale,
            (0.4 + 0.3 * 4.0) * scale,
            (0.4 + 0.3 * 16.0) * scale.min(1.5),
            (0.4 + 0.3 * 32.0 * scale.min(1.5)).min(34.0),
        ]
    };

    let gas_palettes = [
        ([0.76, 0.58, 0.41], [0.54, 0.35, 0.24], [0.85, 0.65, 0.45]),
        ([0.28, 0.56, 0.82], [0.16, 0.34, 0.62], [0.35, 0.72, 0.96]),
        ([0.62, 0.52, 0.72], [0.40, 0.30, 0.52], [0.68, 0.58, 0.88]),
    ];

    for (slot_idx, &sma_au) in sma_list_au.iter().enumerate() {
        let body_id = slot_idx + 1;
        let ma_deg = if system_index == 0 {
            match slot_idx {
                0 => 18.0,
                1 => 42.0,
                2 => 348.0,
                3 => 305.0,
                _ => 22.0,
            }
        } else {
            next_f(0.0, 360.0)
        };
        let ecc = if system_index == 0 {
            0.012 + (slot_idx as f64) * 0.006
        } else {
            next_f(0.005, 0.065)
        };
        let inc_deg = if system_index == 0 {
            match slot_idx {
                0 => 0.0,
                1 => 2.1,
                2 => 1.4,
                3 => 3.2,
                _ => 4.5,
            }
        } else {
            next_f(-4.5, 4.5)
        };
        let elems = OrbitalElements {
            semi_major_axis_au: sma_au,
            eccentricity: ecc,
            inclination_deg: inc_deg,
            raan_deg: if system_index == 0 {
                (slot_idx as f64) * 14.0
            } else {
                next_f(0.0, 360.0)
            },
            arg_periapsis_deg: if system_index == 0 {
                (slot_idx as f64) * 23.0
            } else {
                next_f(0.0, 360.0)
            },
            mean_anomaly_deg: ma_deg,
            central_gm_km3_s2: star_gm_km3_s2,
            axial_tilt_deg: 8.0 + (slot_idx as f64) * 5.2,
            rotation_period_s: 28_000.0 + (slot_idx as f64) * 14_400.0,
        };
        let orb_state = evaluate_keplerian_orbit(&elems, epoch_s);

        let is_gas_giant = slot_idx == 2
            || (slot_idx == 3
                && system_index > 0
                && sma_au > frost_line_au
                && (seed & (1 << 24)) != 0);

        if is_gas_giant {
            let radius_m = if system_index == 0 {
                69_911_000.0 // 1:1 Jupiter scale (69,911 km)
            } else {
                next_f(48_000_000.0, 74_000_000.0)
            };
            let (primary_rgb, band_rgb, halo_rgb) =
                gas_palettes[(seed as usize + slot_idx) % gas_palettes.len()];
            let has_rings = system_index == 0 || ((seed >> (20 + slot_idx)) & 1) == 0;
            let body_mass_kg = EARTH_MASS_KG * 317.8;
            let hill_soi_m = compute_hill_soi_m(sma_au * AU_METERS, body_mass_kg, star_mass_kg);
            let name = match (system_index, slot_idx) {
                (0, 2) => "Valkor Major".to_owned(),
                _ => format!("{system_name} {}", roman_numeral(body_id)),
            };
            bodies.push(GalaxyBodyBlueprint {
                id: body_id,
                name,
                world_pos_m: orb_state.position_m,
                velocity_mps: orb_state.velocity_mps,
                render_radius_m: radius_m,
                scientific_radius_km: radius_m / 1_000.0,
                hill_soi_m,
                surface_gravity_mps2: 24.79,
                orbital_elements: Some(elems),
                archetype: GalaxyBodyArchetype::GasGiant {
                    primary_rgb,
                    band_rgb,
                    halo_rgb,
                    has_rings,
                    ring_tilt_rad: 0.36,
                    atmosphere_height_m: (radius_m * 0.08) as f32,
                },
            });
        } else {
            let biome = match (anchor, slot_idx) {
                (Some(CampaignAnchorId::KharosReach), 0) => PlanetBiome::AridCanyon,
                (Some(CampaignAnchorId::KharosReach), 1)
                | (Some(CampaignAnchorId::PelagosSystem), 0) => PlanetBiome::OceanicArchipelago,
                (Some(CampaignAnchorId::KharosReach), 3)
                | (Some(CampaignAnchorId::NullArchiveIV), 0) => PlanetBiome::IceMoon,
                (Some(CampaignAnchorId::KharosReach), _)
                | (Some(CampaignAnchorId::HeliosGate), 0) => PlanetBiome::VolcanicBasalt,
                _ if sma_au > frost_line_au => PlanetBiome::IceMoon,
                _ => PlanetBiome::from_selector(seed.wrapping_add(slot_idx as u64 * 17)),
            };
            // Phase G1 uses 6.0-8.6 km near-field Cube-Sphere LOD shells (scaled to 1:1 Earth radius in Phase G2)
            // while storing true scientific planetary radius in `scientific_radius_km`.
            let lod_radius_m = match (system_index, slot_idx) {
                (0, 0) => 7_600.0_f32,
                (0, 1) => 7_150.0,
                _ => next_f(5_600.0, 8_400.0) as f32,
            };
            let scientific_radius_km = next_f(4_200.0, 7_400.0);
            let atmo_h = match biome {
                PlanetBiome::AridCanyon => 3_100.0,
                PlanetBiome::OceanicArchipelago => 3_300.0,
                PlanetBiome::VolcanicBasalt => 2_800.0,
                PlanetBiome::IceMoon => 2_600.0,
            };
            let body_mass_kg = EARTH_MASS_KG * (scientific_radius_km / 6_371.0).powi(3);
            let hill_soi_m = compute_hill_soi_m(sma_au * AU_METERS, body_mass_kg, star_mass_kg);
            let name = match (system_index, slot_idx) {
                (0, 0) => "Kharos Prime".to_owned(),
                (0, 1) => "Pelagia IV".to_owned(),
                (0, 3) => "Cryo IX".to_owned(),
                (0, 4) => "Kharos Rim".to_owned(),
                _ => format!("{system_name} {}", roman_numeral(body_id)),
            };
            let grav = match biome {
                PlanetBiome::IceMoon => 5.4,
                PlanetBiome::VolcanicBasalt => 11.2,
                _ => 9.81,
            };
            bodies.push(GalaxyBodyBlueprint {
                id: body_id,
                name,
                world_pos_m: orb_state.position_m,
                velocity_mps: orb_state.velocity_mps,
                render_radius_m: f64::from(lod_radius_m),
                scientific_radius_km,
                hill_soi_m,
                surface_gravity_mps2: grav,
                orbital_elements: Some(elems),
                archetype: GalaxyBodyArchetype::RockyPlanet {
                    terrain: PlanetTerrainSpec {
                        seed: splitmix64(seed ^ (0x65_u64 * body_id as u64)),
                        radius_m: lod_radius_m,
                        amplitude_m: 410.0,
                        noise_freq: 3.1 + (slot_idx as f32) * 0.35,
                        biome,
                    },
                    has_ocean: biome == PlanetBiome::OceanicArchipelago,
                    sky_day_rgb: biome_sky_color(biome),
                    atmosphere_height_m: atmo_h,
                    cloud_opacity: if biome == PlanetBiome::IceMoon {
                        0.55
                    } else {
                        0.74
                    },
                },
            });
        }
    }

    GalaxySystemBlueprint {
        system_index,
        seed,
        coord,
        campaign_anchor: anchor,
        system_name,
        spectral,
        frost_line_au,
        home_planet_id: 1,
        bodies,
    }
}

const fn roman_numeral(idx: usize) -> &'static str {
    match idx {
        1 => "I",
        2 => "II",
        3 => "III",
        4 => "IV",
        5 => "V",
        _ => "VI",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn galaxy_generator_deterministic_and_8_campaign_anchors() {
        let kharos_a = generate_galaxy_system(0, 0.0);
        let kharos_b = generate_galaxy_system(0, 0.0);
        assert_eq!(kharos_a.seed, kharos_b.seed);
        assert_eq!(kharos_a.system_name, "Kharos Reach");
        assert_eq!(kharos_a.bodies[0].name, "Kharos Sol");
        assert!((kharos_a.bodies[0].render_radius_m - 696_340_000.0).abs() < 1.0);
        assert_eq!(kharos_a.bodies[1].name, "Kharos Prime");
        let dist_kharos_prime_au = kharos_a.bodies[1].world_pos_m.length() / AU_METERS;
        assert!(
            (dist_kharos_prime_au - 1.0).abs() < 0.05,
            "Expected Kharos Prime ~1 AU from Kharos Sol, got {dist_kharos_prime_au}"
        );

        let valkor_au = kharos_a.bodies[3].world_pos_m.length() / AU_METERS;
        assert!(valkor_au > 4.8 && valkor_au < 5.6);

        let outer_au = kharos_a.bodies[5].world_pos_m.length() / AU_METERS;
        assert!(outer_au > 25.0 && outer_au < 32.0);

        for idx in 0..CAMPAIGN_ANCHOR_COUNT as u64 {
            let sys = generate_galaxy_system(idx, 0.0);
            assert_eq!(
                sys.campaign_anchor,
                CampaignAnchorId::from_system_index(idx)
            );
            assert!(sys.bodies.len() >= 6);
        }

        let proc_sys = generate_galaxy_system(42_1337, 0.0);
        assert!(proc_sys.campaign_anchor.is_none());
        assert_eq!(proc_sys.bodies.len(), 6);
    }
}
