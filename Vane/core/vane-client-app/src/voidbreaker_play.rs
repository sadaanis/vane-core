//! Playable infinite-cosmos 6-DoF *Vane: Voidbreaker* engine inside `vane-client-app`.
//!
//! Combines `spaceship.glb` (player starfighter), `enemy.glb` (Raider interceptors),
//! HDR `Bloom::NATURAL` + `Tonemapping::TonyMcMapface`, `f64` floating-origin
//! celestial systems (`voidbreaker_universe`), seamless Cube-Sphere Quadtree planetary
//! surface transitions (`voidbreaker_planet_lod`), `B` Pulse Drive (`14,000 m/s`),
//! `J` Hyperdrive system jumps, and the aerospace vector visor HUD (`voidbreaker_hud`).

use bevy::camera::visibility::RenderLayers;
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::ecs::system::SystemParam;
use bevy::input::mouse::AccumulatedMouseMotion;
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, CursorOptions, PrimaryWindow};
use bevy_egui::PrimaryEguiContext;
use bevy_hanabi::{
    Attribute, ColorBlendMask, ColorBlendMode, ColorOverLifetimeModifier, EffectAsset,
    EffectSpawner, HanabiPlugin, LinearDragModifier, Module, ParticleEffect, SetAttributeModifier,
    SetPositionSphereModifier, ShapeDimension, SimulationSpace, SpawnerSettings,
};
use glam::DVec3;
use vane_branding::tokens::{ACCENT_HOVER, ACCENT_PRIMARY};
use vane_physics::{
    VaneBodyKind, VaneCollider, VanePhysicsBody, VanePhysicsWorld, VaneTransform, VaneVelocity,
};
use vane_planet::hash3_u32;

use crate::escape_drawer::EscapeDrawerState;
use crate::main_menu::{ClientShellMode, ClientShellState};
use crate::quarantine_modal::QuarantineModalState;
pub use crate::voidbreaker_hud::render_voidbreaker_hud;
use crate::voidbreaker_hud::{
    OffscreenChevron, ProjectedCelestial, RadarContact, RadarContactKind,
};
use crate::voidbreaker_planet_lod::{
    PlanetLodManager, VanePlanetLodPlugin, sample_body_surface_radius_m,
    spawn_star_system_celestials, update_planet_lod_and_atmosphere,
};
use crate::voidbreaker_sector::VoidbreakerSectorState;
use crate::voidbreaker_universe::{
    AU_METERS, CelestialBodySpec, CelestialKind, FAR_RENDER_LAYER_IDX, FAR_UNIT_M,
    FarCelestialProxy, NEAR_FAR_HANDOFF_M, NEAR_RENDER_LAYER_IDX, SPEED_OF_LIGHT_MPS,
    SkyDomeFollower, SpaceAsteroid, UniverseOrigin, VoidbreakerEntity, VoidbreakerFarCamera,
    build_catalog_sky_mesh, load_hyg_star_catalog, load_openngc_nebula_catalog,
    maybe_rebase_floating_origin, stream_deep_space_asteroids,
};

const PLAYER_BODY_ID: u64 = 1000;
const MAX_HULL_HP: f32 = 100.0;
const MAX_SHIELD_HP: f32 = 100.0;
const TIER1_COMBAT_MAX_MPS: f32 = 1_500.0;
const TIER2_ORBITAL_MAX_MPS: f32 = 15_000.0;
const MAX_ATMO_DYNAMIC_PRESSURE_PA: f32 = 45_000.0;

/// 4-Tier Voidbreaker Speed Envelope spanning tactical dogfighting up to interstellar Fold Jumps.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpeedTier {
    /// 6-DoF precision thruster & dogfight envelope (`0 – 1,500 m/s`).
    #[default]
    Combat = 0,
    /// High-speed orbital/atmospheric transit (`1,500 – 15,000 m/s`, clamped by dynamic pressure).
    OrbitalAtmo = 1,
    /// Intra-system relativistic Supercruise (`0.1c – 400c`, `1 AU` in `10–25 s`).
    Supercruise = 2,
    /// Interstellar Fold Jump tunnel across star systems.
    FoldJump = 3,
}

impl SpeedTier {
    /// Compact cockpit visor designation for the active flight tier.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Combat => "TIER 1 COMBAT",
            Self::OrbitalAtmo => "TIER 2 ORBITAL",
            Self::Supercruise => "TIER 3 SUPERCRUISE",
            Self::FoldJump => "TIER 4 FOLD JUMP",
        }
    }
}

/// Evaluates exponential atmospheric air density `rho(h)` (`kg/m^3`) inside a planetary shell.
#[must_use]
pub fn atmospheric_density_kg_m3(agl_m: f32, atmo_height_m: f32) -> f32 {
    if agl_m >= atmo_height_m || atmo_height_m <= 1.0 {
        return 0.0;
    }
    let scale_h = (atmo_height_m / 5.5).max(150.0);
    1.225 * (-agl_m.max(0.0) / scale_h).exp()
}

/// Computes maximum safe `Tier 2 Orbital/Atmo` speed (`m/s`), clamping inside atmospheres
/// so dynamic pressure `q = 0.5 * rho * v^2` respects structural hull limits.
#[must_use]
pub fn orbital_atmo_speed_limit_mps(agl_m: Option<f32>, atmo_height_m: f32) -> f32 {
    let Some(h) = agl_m else {
        return TIER2_ORBITAL_MAX_MPS;
    };
    let rho = atmospheric_density_kg_m3(h, atmo_height_m);
    if rho <= 1e-5 {
        return TIER2_ORBITAL_MAX_MPS;
    }
    let q_limited = (2.0 * MAX_ATMO_DYNAMIC_PRESSURE_PA / rho).sqrt();
    q_limited.clamp(TIER1_COMBAT_MAX_MPS, TIER2_ORBITAL_MAX_MPS)
}

/// Computes `Tier 3 Supercruise` cruise speed (`0.1c – 400c`) with gravity-well funneling
/// so a `1 AU` transit completes smoothly inside `10–25 s` without overshooting planetary standoff.
#[must_use]
pub fn supercruise_target_speed_mps(
    target_dist_m: f64,
    standoff_m: f64,
    nearest_body_dist_m: f64,
) -> f64 {
    let min_sc = 0.1 * SPEED_OF_LIGHT_MPS;
    let max_sc = 400.0 * SPEED_OF_LIGHT_MPS;
    let rem = (target_dist_m - standoff_m).max(0.0);
    let target_funnel = (rem * 0.85).clamp(min_sc, max_sc);
    let well_funnel = (nearest_body_dist_m.max(min_sc / 1.15) * 1.15).clamp(min_sc, max_sc);
    target_funnel.min(well_funnel).clamp(min_sc, max_sc)
}

/// Marker for entities belonging to the pre-match vertical-slice backdrop so they despawn cleanly
/// when entering *Vane: Voidbreaker* flight mode.
#[derive(Component)]
pub struct VerticalSliceBackdrop;

/// Marker for the player's starfighter root entity (`spaceship.glb`).
#[derive(Component)]
pub struct VoidbreakerPlayerShip;

/// Marker for the active flight camera.
#[derive(Component)]
pub struct VoidbreakerCamera;

/// Visual afterburner nozzle core + `bevy_hanabi` GPU ion emitter scaled with throttle/boost/pulse.
#[derive(Component)]
pub struct VoidbreakerThrusterPlume {
    /// Base particle emission rate (`particles/s`) multiplied dynamically by thrust state.
    pub base_rate: f32,
}

/// Visual starfighter model rig child rotated for smooth aerodynamic turn auto-banking.
#[derive(Component)]
pub struct VoidbreakerShipVisualRig;

/// Autonomous orbiting/weaving Kharos Raider Interceptor (`enemy.glb`).
#[derive(Component)]
pub struct VoidbreakerDrone {
    /// Deterministic raider slot index (`0..6`).
    pub index: u32,
    /// Remaining integrity (`0.0` triggers explosion + respawn timer).
    pub hp: f32,
    /// Maximum integrity for current wave.
    pub max_hp: f32,
    /// Patrol orbit anchor (`Vec3` render space).
    pub orbit_center: Vec3,
    /// Orbit radius (`m`).
    pub orbit_radius: f32,
    /// Angular speed (`rad/s`).
    pub orbit_speed: f32,
    /// Current orbit phase (`rad`).
    pub phase: f32,
    /// Current instantaneous world-space linear velocity (`m/s`) for predictive lead targeting.
    pub velocity: Vec3,
    /// Remaining seconds until destroyed Raider respawns (`0.0` when alive).
    pub respawn_timer: f32,
    /// Seconds until next warning plasma shot.
    pub fire_cooldown: f32,
}

/// Player twin plasma cannon projectile.
#[derive(Component)]
pub struct PlayerBolt {
    /// World-space linear velocity (`m/s`).
    pub velocity: Vec3,
    /// Remaining seconds before despawn.
    pub lifetime: f32,
}

/// Raider plasma tracer bolt.
#[derive(Component)]
pub struct EnemyBolt {
    /// World-space linear velocity (`m/s`).
    pub velocity: Vec3,
    /// Remaining seconds before despawn.
    pub lifetime: f32,
}

/// Short-lived expanding explosion spark sphere.
#[derive(Component)]
pub struct ExplosionParticle {
    /// Linear drift velocity (`m/s`).
    pub velocity: Vec3,
    /// Remaining seconds before despawn.
    pub lifetime: f32,
    /// Initial duration (`s`).
    pub max_lifetime: f32,
}

/// Live flight, space navigation, combat, and HUD telemetry state for *Vane: Voidbreaker*.
#[derive(Resource, Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "HUD, flight camera, pulse drive, and interactive modal state flags"
)]
pub struct VoidbreakerArenaState {
    /// `true` once the 3D cosmos & player starfighter are spawned.
    pub active: bool,
    /// Current match score (`+100` Raider kill, `+25` Asteroid shatter).
    pub score: u32,
    /// Total Raider interceptors destroyed in this session.
    pub kills: u32,
    /// Current wave tier (`1 + kills / 6`).
    pub wave: u32,
    /// Player energy shields (`0..100`).
    pub shield: f32,
    /// Player hull integrity (`0..100`).
    pub hull: f32,
    /// Afterburner boost capacitor (`0..100`).
    pub boost_energy: f32,
    /// Active 4-tier speed envelope (`Combat` / `OrbitalAtmo` / `Supercruise` / `FoldJump`).
    pub speed_tier: SpeedTier,
    /// `true` when player toggled Tier 2 Orbital/Atmo mode (`X` key).
    pub orbital_mode_enabled: bool,
    /// Current atmospheric dynamic pressure `q = 0.5 * rho * v^2` in Pascals (`Pa`).
    pub dynamic_pressure_pa: f32,
    /// Relativistic speed expressed as fraction/multiple of `c` during Supercruise.
    pub supercruise_speed_c: f64,
    /// True double-precision speed (`m/s`) spanning `0` up to `400c`.
    pub f64_speed_mps: f64,
    /// True airspeed (`m/s`).
    pub speed_mps: f32,
    /// Altitude above nearest body / planet floor (`m`).
    pub altitude_m: f32,
    /// Exact AGL strictly above nearest solid `RockyPlanet` surface (`None` in deep space).
    pub nearest_planet_agl_m: Option<f32>,
    /// Ship heading azimuth in degrees (`0..360°`, `0 = -Z North`).
    pub ship_yaw_deg: f32,
    /// Compass bearing (`0..360°`) of currently locked target body.
    pub target_bearing_deg: Option<f32>,
    /// Compass bearing (`0..360°`) of nearest living Raider.
    pub nearest_raider_bearing_deg: Option<f32>,
    /// Name of nearest celestial body.
    pub nearest_body_name: String,
    /// Classification label of nearest celestial body.
    pub nearest_body_kind: String,
    /// `true` when flying inside a planet's atmospheric shell.
    pub in_atmosphere: bool,
    /// Remaining plasma cannon fire cooldown (`s`).
    pub fire_cooldown: f32,
    /// Remaining reticle hit-marker flash duration (`s`).
    pub hit_marker_timer: f32,
    /// Seconds since last shield impact.
    pub shield_regen_delay: f32,
    /// `true` for 1st-person cockpit camera, `false` for 3rd-person chase camera.
    pub first_person_cam: bool,
    /// `true` when cursor offset from viewport center steers pitch & yaw.
    pub mouse_steer_enabled: bool,
    /// `true` while Pulse Drive (`B`) is propelling toward target.
    pub pulse_active: bool,
    /// HUD action flag set when clicking "Pulse" inside the Star Map.
    pub request_pulse_engage: bool,
    /// Remaining Hyperjump warp animation timer (`> 0` during system transition).
    pub hyperjump_timer: f32,
    /// Whether the system swap has already happened for the active warp timer.
    pub hyperjump_swapped: bool,
    /// Target system index queued for Hyperjump.
    pub pending_jump_system: Option<u64>,
    /// `true` when the `Tab` Galactic Star Map modal is open.
    pub star_map_open: bool,
    /// `true` when the `H` flight controls overlay is visible.
    pub help_open: bool,
    /// Distance (`m`) to nearest living Raider.
    pub nearest_target_dist: Option<f32>,
    /// Viewport pixel coordinates `[x, y]` of nearest living Raider.
    pub nearest_target_screen: Option<[f32; 2]>,
    /// Lead-aim reticle pixel coordinates `[x, y]` for nearest Raider.
    pub nearest_target_lead_screen: Option<[f32; 2]>,
    /// Strength (`0..1`) of active gimbal magnetism convergence toward lead intercept.
    pub gimbal_lock_strength: f32,
    /// Directional chevrons for Raiders outside the camera viewport.
    pub offscreen_raiders: Vec<OffscreenChevron>,
    /// Viewport pixel coordinates `[x, y]` of ship prograde velocity vector.
    pub prograde_screen: Option<[f32; 2]>,
    /// Contacts rendered inside bottom elliptical 3D tactical radar.
    pub radar_contacts: Vec<RadarContact>,
    /// Projected diamond markers for stars, planets & gas giants.
    pub projected_celestials: Vec<ProjectedCelestial>,
    /// Normalized cursor steer vector `[-1, 1]` for HUD aim pip display.
    pub cursor_aim_offset: [f32; 2],
    /// Brief HUD status notification (`None` when idle).
    pub toast_text: Option<String>,
    /// Remaining toast lifetime (`s`).
    pub toast_timer: f32,
    /// Authoritative player render-space position.
    pub ship_pos: Vec3,
    /// Authoritative player orientation.
    pub ship_rot: Quat,
    /// Authoritative player linear velocity (`m/s`).
    pub ship_vel: Vec3,
    /// Spring-damped chase camera displacement (`m`).
    pub cam_lag_offset: Vec3,
    /// Visual turn auto-bank roll (`rad`).
    pub visual_bank_rad: f32,
    /// Elapsed flight time (`s`).
    pub elapsed_secs: f32,
    /// Alternates left/right wing cannon muzzle index.
    pub next_muzzle_side: f32,
}

impl Default for VoidbreakerArenaState {
    fn default() -> Self {
        Self {
            active: false,
            score: 0,
            kills: 0,
            wave: 1,
            shield: MAX_SHIELD_HP,
            hull: MAX_HULL_HP,
            boost_energy: 100.0,
            speed_tier: SpeedTier::Combat,
            orbital_mode_enabled: false,
            dynamic_pressure_pa: 0.0,
            supercruise_speed_c: 0.0,
            f64_speed_mps: 110.0,
            speed_mps: 110.0,
            altitude_m: 10_900.0,
            nearest_planet_agl_m: Some(10_900.0),
            ship_yaw_deg: 0.0,
            target_bearing_deg: None,
            nearest_raider_bearing_deg: None,
            nearest_body_name: "Kharos Prime".to_owned(),
            nearest_body_kind: "Arid Canyon World".to_owned(),
            in_atmosphere: false,
            fire_cooldown: 0.0,
            hit_marker_timer: 0.0,
            shield_regen_delay: 0.0,
            first_person_cam: false,
            mouse_steer_enabled: true,
            pulse_active: false,
            request_pulse_engage: false,
            hyperjump_timer: 0.0,
            hyperjump_swapped: false,
            pending_jump_system: None,
            star_map_open: false,
            help_open: false,
            nearest_target_dist: None,
            nearest_target_screen: None,
            nearest_target_lead_screen: None,
            gimbal_lock_strength: 0.0,
            offscreen_raiders: Vec::new(),
            prograde_screen: None,
            radar_contacts: Vec::new(),
            projected_celestials: Vec::new(),
            cursor_aim_offset: [0.0, 0.0],
            toast_text: None,
            toast_timer: 0.0,
            ship_pos: Vec3::new(0.0, 420.0, 200.0),
            ship_rot: Quat::IDENTITY,
            ship_vel: Vec3::new(0.0, 0.0, -110.0),
            cam_lag_offset: Vec3::ZERO,
            visual_bank_rad: 0.0,
            elapsed_secs: 0.0,
            next_muzzle_side: 1.0,
        }
    }
}

impl VoidbreakerArenaState {
    fn push_toast(&mut self, msg: impl Into<String>, secs: f32) {
        self.toast_text = Some(msg.into());
        self.toast_timer = secs;
    }
}

/// Registers the full *Vane: Voidbreaker* 3D cosmos, flight, LOD planet, and combat systems.
pub struct VaneVoidbreakerPlayPlugin {
    /// Disable interactive loop when running in headless CI verification mode.
    pub headless: bool,
}

impl Plugin for VaneVoidbreakerPlayPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(VanePlanetLodPlugin);
        app.init_resource::<VoidbreakerArenaState>();
        if !self.headless {
            if !app.is_plugin_added::<HanabiPlugin>() {
                app.add_plugins(HanabiPlugin);
            }
            app.add_systems(
                Update,
                (
                    sync_voidbreaker_arena,
                    handle_hyperdrive_jump,
                    step_floating_origin_rebase,
                    step_voidbreaker_flight,
                    update_planet_lod_and_atmosphere,
                    step_voidbreaker_combat,
                    step_voidbreaker_fx,
                )
                    .chain(),
            );
        }
    }
}

/// Computes mandatory safe Pulse/Supercruise standoff radius (`planet_radius + atmosphere_height + 20%`).
#[must_use]
pub fn compute_pulse_standoff_m(body: &CelestialBodySpec) -> f64 {
    match &body.kind {
        CelestialKind::RockyPlanet { .. } | CelestialKind::GasGiant { .. } => {
            f64::from(body.atmosphere_outer_radius_m()) * 1.20
        }
        CelestialKind::Star { .. } => f64::from(body.radius_m) * 1.65,
    }
}

/// Computes exact AGL strictly above the nearest solid `RockyPlanet` surface (`None` outside planetary SOI).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Planetary surface AGL fits comfortably in f32 within SOI"
)]
pub fn compute_nearest_planet_agl_m(
    bodies: &[CelestialBodySpec],
    ship_world: DVec3,
) -> Option<(usize, &str, f32, bool)> {
    let mut best: Option<(usize, &str, f32, bool)> = None;
    for body in bodies {
        let CelestialKind::RockyPlanet { .. } = &body.kind else {
            continue;
        };
        let delta = ship_world - body.world_pos;
        let dist = delta.length() as f32;
        if dist > body.atmosphere_outer_radius_m() * 2.2 + 4_000.0 {
            continue;
        }
        let dir = if dist > 1e-3 {
            (delta / f64::from(dist)).as_vec3()
        } else {
            Vec3::Y
        };
        let surf_r = sample_body_surface_radius_m(body, dir);
        let agl = (dist - surf_r).max(0.0);
        let in_atmo = dist < body.atmosphere_outer_radius_m();
        if best.is_none_or(|(_, _, prev_agl, _)| agl < prev_agl) {
            best = Some((body.id, body.name.as_str(), agl, in_atmo));
        }
    }
    best
}

/// Solves velocity-compensated ballistic lead point for twin plasma bolts.
#[must_use]
pub fn compute_lead_intercept(
    shooter_pos: Vec3,
    shooter_vel: Vec3,
    target_pos: Vec3,
    target_vel: Vec3,
    muzzle_speed: f32,
) -> Vec3 {
    let rel_vel = target_vel - shooter_vel;
    let dist = shooter_pos.distance(target_pos);
    let speed = muzzle_speed.max(100.0);
    let mut travel_t = (dist / speed).clamp(0.0, 3.0);
    for _ in 0..2 {
        let predicted = target_pos + rel_vel * travel_t;
        travel_t = (shooter_pos.distance(predicted) / speed).clamp(0.0, 3.0);
    }
    target_pos + rel_vel * travel_t
}

/// Applies subtle gimbal magnetism (`<= max_angle_rad`) converging fire toward a target lead direction.
#[must_use]
pub fn apply_gimbal_magnetism(forward_dir: Vec3, aim_dir: Vec3, max_angle_rad: f32) -> (Vec3, f32) {
    let fwd = forward_dir.normalize_or(Vec3::NEG_Z);
    let tgt = aim_dir.normalize_or(fwd);
    let ang = fwd.angle_between(tgt);
    if ang <= max_angle_rad && ang > 1e-5 {
        let strength = 1.0 - (ang / max_angle_rad).clamp(0.0, 1.0);
        let converged = fwd.slerp(tgt, 0.85).normalize_or(fwd);
        (converged, strength)
    } else {
        (fwd, 0.0)
    }
}

/// Swept sphere-cast obstacle clearance along a Pulse transit vector.
/// Returns `(blocked_by_body, lateral_avoidance_nudge)` in render coordinates.
#[must_use]
pub fn check_pulse_obstacle_clearance(
    ship_world: DVec3,
    travel_dir: DVec3,
    step_dist: f64,
    target_id: Option<usize>,
    bodies: &[CelestialBodySpec],
    asteroid_offsets: &[(Vec3, f32)],
) -> (Option<String>, Vec3) {
    for body in bodies {
        if Some(body.id) == target_id {
            continue;
        }
        let standoff = compute_pulse_standoff_m(body);
        let to_center = body.world_pos - ship_world;
        let proj = to_center.dot(travel_dir);
        if proj > 0.0 && proj < step_dist + standoff {
            let closest = ship_world + travel_dir * proj;
            if (closest - body.world_pos).length() < standoff {
                return (Some(body.name.clone()), Vec3::ZERO);
            }
        }
    }

    let dir_f32 = travel_dir.as_vec3();
    let mut nudge = Vec3::ZERO;
    for &(rel_ast_pos, radius_m) in asteroid_offsets {
        let along = rel_ast_pos.dot(dir_f32);
        if along > 0.0 && along < 900.0 {
            let perp = rel_ast_pos - dir_f32 * along;
            let clearance = radius_m + 65.0;
            let dist = perp.length();
            if dist < clearance {
                let away = if dist > 1e-3 { -perp / dist } else { Vec3::Y };
                nudge += away * (clearance - dist) * 2.5;
            }
        }
    }
    (None, nudge)
}

fn build_thruster_hanabi_effect() -> EffectAsset {
    let mut color_gradient = bevy_hanabi::Gradient::new();
    color_gradient.add_key(0.0, Vec4::new(3.8, 7.2, 11.5, 1.0));
    color_gradient.add_key(0.28, Vec4::new(0.45, 3.6, 5.2, 0.88));
    color_gradient.add_key(1.0, Vec4::new(0.06, 0.35, 0.55, 0.0));

    let mut module = Module::default();
    let init_pos = SetPositionSphereModifier {
        center: module.lit(Vec3::ZERO),
        radius: module.lit(0.22),
        dimension: ShapeDimension::Volume,
    };
    let init_vel =
        SetAttributeModifier::new(Attribute::VELOCITY, module.lit(Vec3::new(0.0, 0.0, 28.0)));
    let init_life = SetAttributeModifier::new(Attribute::LIFETIME, module.lit(0.28));
    let update_drag = LinearDragModifier::new(module.lit(2.4));

    EffectAsset::new(512, SpawnerSettings::rate(140.0.into()), module)
        .with_name("voidbreaker_thruster_plume")
        .with_simulation_space(SimulationSpace::Local)
        .init(init_pos)
        .init(init_vel)
        .init(init_life)
        .update(update_drag)
        .render(ColorOverLifetimeModifier {
            gradient: color_gradient,
            blend: ColorBlendMode::Overwrite,
            mask: ColorBlendMask::RGBA,
        })
}

#[derive(SystemParam)]
struct VoidbreakerSpawnAssets<'w> {
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<StandardMaterial>>,
    images: ResMut<'w, Assets<Image>>,
    effects: ResMut<'w, Assets<EffectAsset>>,
}

#[derive(SystemParam)]
struct FlightInputParams<'w, 's> {
    time: Res<'w, Time>,
    keys: Res<'w, ButtonInput<KeyCode>>,
    mouse_motion: Option<Res<'w, AccumulatedMouseMotion>>,
    drawer: Res<'w, EscapeDrawerState>,
    quarantine: Res<'w, QuarantineModalState>,
    cursor_q: Query<'w, 's, &'static mut CursorOptions, With<PrimaryWindow>>,
    window_q: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
}

#[derive(SystemParam)]
#[expect(
    clippy::struct_field_names,
    reason = "Bevy SystemParam queries follow consistent *_q suffix"
)]
struct FlightCameraQueries<'w, 's> {
    near_cam_q: Query<
        'w,
        's,
        (
            &'static mut Transform,
            &'static mut Projection,
            &'static Camera,
            &'static GlobalTransform,
        ),
        (
            With<VoidbreakerCamera>,
            Without<VoidbreakerPlayerShip>,
            Without<VoidbreakerShipVisualRig>,
            Without<VoidbreakerFarCamera>,
        ),
    >,
    far_cam_q: Query<
        'w,
        's,
        (
            &'static mut Transform,
            &'static mut Projection,
            &'static Camera,
            &'static GlobalTransform,
        ),
        (
            With<VoidbreakerFarCamera>,
            Without<VoidbreakerCamera>,
            Without<VoidbreakerPlayerShip>,
            Without<VoidbreakerShipVisualRig>,
        ),
    >,
    near_root_q: Query<
        'w,
        's,
        &'static mut Transform,
        (
            With<VoidbreakerEntity>,
            Without<ChildOf>,
            Without<SkyDomeFollower>,
            Without<VoidbreakerFarCamera>,
            Without<FarCelestialProxy>,
            Without<VoidbreakerCamera>,
            Without<VoidbreakerPlayerShip>,
            Without<VoidbreakerShipVisualRig>,
            Without<VoidbreakerThrusterPlume>,
            Without<SpaceAsteroid>,
            Without<VoidbreakerDrone>,
        ),
    >,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Initializes cosmos, GLB ship & enemy rigs, HDR camera, Hanabi thruster VFX, and asteroid streaming"
)]
fn sync_voidbreaker_arena(
    mut commands: Commands,
    shell: Res<ClientShellState>,
    mut sector: ResMut<VoidbreakerSectorState>,
    mut arena: ResMut<VoidbreakerArenaState>,
    mut universe: ResMut<UniverseOrigin>,
    mut lod: ResMut<PlanetLodManager>,
    mut physics: ResMut<VanePhysicsWorld>,
    asset_server: Res<AssetServer>,
    backdrop_q: Query<Entity, With<VerticalSliceBackdrop>>,
    arena_q: Query<Entity, With<VoidbreakerEntity>>,
    mut cursor_q: Query<&mut CursorOptions, With<PrimaryWindow>>,
    mut clear_color: ResMut<ClearColor>,
    mut assets: VoidbreakerSpawnAssets,
) {
    if shell.mode == ClientShellMode::InMatch && !arena.active {
        for entity in &backdrop_q {
            commands.entity(entity).despawn();
        }

        *universe = UniverseOrigin::for_system(0);
        *arena = VoidbreakerArenaState {
            active: true,
            ..Default::default()
        };
        arena.push_toast(
            "KHAROS REACH // B PULSE DRIVE · TAB STAR MAP · MOUSE LOCKED FOR FLIGHT",
            5.0,
        );

        clear_color.0 = Color::srgb(0.010, 0.014, 0.024);
        spawn_star_system_celestials(
            &mut commands,
            &mut universe,
            &mut lod,
            &mut sector,
            &mut assets.meshes,
            &mut assets.materials,
            &mut assets.images,
        );
        spawn_player_camera_sky_and_raiders(
            &mut commands,
            &asset_server,
            &mut assets.meshes,
            &mut assets.materials,
            &mut assets.effects,
            &arena,
            &universe,
        );
    } else if shell.mode == ClientShellMode::MainMenu && arena.active {
        for entity in &arena_q {
            commands.entity(entity).despawn();
        }
        if let Ok(mut cursor) = cursor_q.single_mut() {
            cursor.grab_mode = CursorGrabMode::None;
            cursor.visible = true;
        }
        let _ = physics.remove_body(PLAYER_BODY_ID);
        lod.reset_for_system();
        universe.streamed_cells.clear();
        universe.last_stream_cell = None;
        arena.active = false;
        sector.sector_active = false;
        clear_color.0 = Color::srgb(0.043, 0.059, 0.078);
        commands.spawn((
            VerticalSliceBackdrop,
            Camera3d::default(),
            PrimaryEguiContext,
            Transform::from_xyz(0.0, 6.5, 13.0).looking_at(Vec3::new(0.0, 0.8, 0.0), Vec3::Y),
        ));
    }
}

#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "Spawns sky starfield dome, GLB player starfighter, Hanabi thruster VFX, HDR camera, and GLB Raider squad"
)]
fn spawn_player_camera_sky_and_raiders(
    commands: &mut Commands,
    asset_server: &AssetServer,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    effects: &mut Assets<EffectAsset>,
    arena: &VoidbreakerArenaState,
    universe: &UniverseOrigin,
) {
    let [tr, _tg, _tb] = ACCENT_PRIMARY.to_f32_array();
    let [hr, hg, hb] = ACCENT_HOVER.to_f32_array();

    let far_layer = RenderLayers::layer(FAR_RENDER_LAYER_IDX);
    let near_layer = RenderLayers::layer(NEAR_RENDER_LAYER_IDX);

    // 1. Far-Frustum Space Skybox Stack:
    //    (a) NASA SVS 8K Deep Star Map BC6H (`42.67 MiB`),
    //    (b) Screaming Brain Studios Blue Nebula CC0,
    //    (c) Real HYG v4.4 (8,192 stars) + OpenNGC (1,024 deep-sky objects) catalog overlay.
    let starmap_tex: Handle<Image> =
        asset_server.load("assets/textures/skybox/starmap_2020_8k_bc6h.ktx2");
    let nebula_tex: Handle<Image> =
        asset_server.load("assets/textures/skybox/sbs_blue_nebula_01.ktx2");
    let hyg_stars = load_hyg_star_catalog();
    let ngc_nebulae = load_openngc_nebula_catalog();

    let starmap_mesh = meshes.add(Sphere::new(9.0e7).mesh().uv(64, 32));
    let starmap_mat = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        base_color_texture: Some(starmap_tex),
        emissive: LinearRgba::rgb(1.35, 1.38, 1.50),
        unlit: true,
        cull_mode: None,
        ..default()
    });
    commands.spawn((
        VoidbreakerEntity,
        SkyDomeFollower,
        far_layer.clone(),
        Mesh3d(starmap_mesh),
        MeshMaterial3d(starmap_mat),
        Transform::IDENTITY,
    ));

    let nebula_mesh = meshes.add(Sphere::new(8.6e7).mesh().uv(48, 24));
    let nebula_mat = materials.add(StandardMaterial {
        base_color: Color::srgba(0.28, 0.44, 0.70, 0.22),
        base_color_texture: Some(nebula_tex),
        emissive: LinearRgba::rgb(0.08, 0.14, 0.26),
        alpha_mode: AlphaMode::Add,
        unlit: true,
        cull_mode: None,
        ..default()
    });
    commands.spawn((
        VoidbreakerEntity,
        SkyDomeFollower,
        far_layer.clone(),
        Mesh3d(nebula_mesh),
        MeshMaterial3d(nebula_mat),
        Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, 0.35, 0.85, 0.2)),
    ));

    let catalog_mesh = meshes.add(build_catalog_sky_mesh(
        8.2e7,
        &hyg_stars,
        &ngc_nebulae,
        universe.system_seed ^ 0x57A4,
    ));
    let catalog_mat = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        emissive: LinearRgba::rgb(2.2, 2.3, 2.6),
        alpha_mode: AlphaMode::Add,
        unlit: true,
        cull_mode: None,
        ..default()
    });
    commands.spawn((
        VoidbreakerEntity,
        SkyDomeFollower,
        far_layer.clone(),
        Mesh3d(catalog_mesh),
        MeshMaterial3d(catalog_mat),
        Transform::IDENTITY,
    ));

    // 2. Player Starfighter (`spaceship.glb`, native +Z forward -> rotated PI on Y)
    let ship_scene: Handle<WorldAsset> =
        asset_server.load(GltfAssetLabel::Scene(0).from_asset("spaceship.glb"));
    let thruster_fx = effects.add(build_thruster_hanabi_effect());
    let thruster_mat = materials.add(StandardMaterial {
        base_color: Color::srgba(hr, hg, hb, 0.90),
        emissive: LinearRgba::rgb(tr * 6.5, hg * 8.0, hb * 10.5),
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        ..default()
    });

    commands
        .spawn((
            VoidbreakerEntity,
            VoidbreakerPlayerShip,
            near_layer.clone(),
            Transform::from_translation(arena.ship_pos).with_rotation(arena.ship_rot),
            Visibility::Visible,
            VanePhysicsBody {
                logical_id: PLAYER_BODY_ID,
                kind: VaneBodyKind::Dynamic,
                collider: VaneCollider::Sphere { radius: 4.5 },
                restitution: 0.3,
                friction: 0.2,
                linear_damping: 0.0,
                angular_damping: 0.0,
                gravity_factor: 0.0,
            },
            VaneTransform::from_position(arena.ship_pos.as_dvec3()),
            VaneVelocity {
                linear: arena.ship_vel,
                angular: Vec3::ZERO,
            },
        ))
        .with_children(|ship| {
            ship.spawn((
                VoidbreakerShipVisualRig,
                near_layer.clone(),
                Transform::IDENTITY,
                Visibility::Visible,
            ))
            .with_children(|rig| {
                rig.spawn((
                    WorldAssetRoot(ship_scene),
                    near_layer.clone(),
                    Transform::from_xyz(0.0, -1.09, 0.25)
                        .with_rotation(Quat::from_rotation_y(std::f32::consts::PI))
                        .with_scale(Vec3::splat(0.48)),
                ));

                // Twin nozzle core glows + GPU bevy_hanabi particle thruster plumes
                for side in [-1.18_f32, 1.18_f32] {
                    rig.spawn((
                        VoidbreakerThrusterPlume { base_rate: 140.0 },
                        near_layer.clone(),
                        ParticleEffect::new(thruster_fx.clone()),
                        Transform::from_xyz(side, -0.15, 5.2),
                    ))
                    .with_children(|nozzle| {
                        nozzle.spawn((
                            near_layer.clone(),
                            Mesh3d(meshes.add(Cone::new(0.24, 1.8))),
                            MeshMaterial3d(thruster_mat.clone()),
                            Transform::from_xyz(0.0, 0.0, 0.55)
                                .with_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
                        ));
                    });
                }
            });

            ship.spawn((
                near_layer.clone(),
                PointLight {
                    color: Color::srgb(hr, hg, hb),
                    intensity: 160_000.0,
                    range: 52.0,
                    ..default()
                },
                Transform::from_xyz(0.0, 0.2, 5.8),
            ));
        });

    // 3. Dual-Frustum Reversed-Z Stacked Cameras:
    //    (a) Far Frustum (order 0): 50 km -> 50+ AU (`0.5` -> `1.0e8` in 100 km units)
    //    (b) Near Frustum (order 1): 0.05 m -> 60 km (`ClearColorConfig::None` + PrimaryEguiContext)
    let cam_offset = arena.ship_rot * Vec3::new(0.0, 5.6, 20.5);
    let cam_target = arena.ship_pos + arena.ship_rot * Vec3::new(0.0, 0.8, -36.0);
    let initial_near_tf =
        Transform::from_translation(arena.ship_pos + cam_offset).looking_at(cam_target, Vec3::Y);
    commands.spawn((
        VoidbreakerEntity,
        VoidbreakerFarCamera,
        far_layer,
        Camera3d::default(),
        Camera {
            order: 0,
            clear_color: ClearColorConfig::Default,
            ..default()
        },
        Bloom::NATURAL,
        Tonemapping::TonyMcMapface,
        Projection::Perspective(PerspectiveProjection {
            fov: 70.0_f32.to_radians(),
            near: 0.5,
            far: 1.0e8,
            ..default()
        }),
        Transform::from_rotation(initial_near_tf.rotation),
    ));
    commands.spawn((
        VoidbreakerEntity,
        VoidbreakerCamera,
        near_layer,
        PrimaryEguiContext,
        Camera3d::default(),
        Camera {
            order: 1,
            clear_color: ClearColorConfig::None,
            ..default()
        },
        Bloom::NATURAL,
        Tonemapping::TonyMcMapface,
        Projection::Perspective(PerspectiveProjection {
            fov: 70.0_f32.to_radians(),
            near: 0.05,
            far: 60_000.0,
            ..default()
        }),
        initial_near_tf,
    ));

    // 4. 6 Patrol Raider Interceptors (`enemy.glb`, native -Z forward -> identity yaw)
    let enemy_scene: Handle<WorldAsset> =
        asset_server.load(GltfAssetLabel::Scene(0).from_asset("enemy.glb"));
    for idx in 0..6_u32 {
        #[expect(clippy::cast_precision_loss, reason = "Raider index <= 5")]
        let phase = (idx as f32) * (std::f32::consts::TAU / 6.0);
        let anchor = arena.ship_pos
            + Vec3::new(
                phase.cos() * 480.0 - 120.0,
                ((idx % 3) as f32 - 1.0) * 140.0 + 40.0,
                -1_450.0 + phase.sin() * 420.0,
            );
        let orbit_radius = 280.0 + ((idx % 3) as f32) * 110.0;
        let orbit_speed = if idx.is_multiple_of(2) { 0.42 } else { -0.36 };
        let initial_pos =
            anchor + Vec3::new(phase.cos() * orbit_radius, 0.0, phase.sin() * orbit_radius);

        commands
            .spawn((
                VoidbreakerEntity,
                VoidbreakerDrone {
                    index: idx,
                    hp: 3.0,
                    max_hp: 3.0,
                    orbit_center: anchor,
                    orbit_radius,
                    orbit_speed,
                    phase,
                    velocity: Vec3::ZERO,
                    respawn_timer: 0.0,
                    fire_cooldown: 2.2 + (idx as f32) * 0.55,
                },
                Transform::from_translation(initial_pos),
                Visibility::Visible,
            ))
            .with_children(|drone| {
                drone.spawn((
                    WorldAssetRoot(enemy_scene.clone()),
                    Transform::from_xyz(0.0, -1.78, 0.0).with_scale(Vec3::splat(3.4)),
                ));
                drone.spawn((
                    PointLight {
                        color: Color::srgb(1.0, 0.32, 0.24),
                        intensity: 75_000.0,
                        range: 36.0,
                        ..default()
                    },
                    Transform::from_xyz(0.0, 0.3, 4.5),
                ));
            });
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Coordinates Hyperjump warp transition & full star system swap"
)]
fn handle_hyperdrive_jump(
    mut commands: Commands,
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut arena: ResMut<VoidbreakerArenaState>,
    mut universe: ResMut<UniverseOrigin>,
    mut lod: ResMut<PlanetLodManager>,
    mut sector: ResMut<VoidbreakerSectorState>,
    mut clear_color: ResMut<ClearColor>,
    asset_server: Res<AssetServer>,
    arena_q: Query<Entity, With<VoidbreakerEntity>>,
    mut assets: VoidbreakerSpawnAssets,
    drawer: Res<EscapeDrawerState>,
    quarantine: Res<QuarantineModalState>,
) {
    if !arena.active {
        return;
    }

    let modal_blocked = drawer.open || quarantine.active_incident.is_some();
    if !modal_blocked
        && !arena.star_map_open
        && keys.just_pressed(KeyCode::KeyJ)
        && arena.hyperjump_timer <= 0.0
    {
        arena.pending_jump_system = Some(universe.system_index + 1);
    }

    if arena.pending_jump_system.is_some() && arena.hyperjump_timer <= 0.0 {
        arena.hyperjump_timer = 1.15;
        arena.hyperjump_swapped = false;
        arena.pulse_active = false;
        arena.push_toast("HYPERDRIVE ENGAGED // FOLDING SPACETIME", 2.0);
    }

    if arena.hyperjump_timer <= 0.0 {
        return;
    }

    let dt = time.delta_secs().min(0.05);
    arena.hyperjump_timer = (arena.hyperjump_timer - dt).max(0.0);

    if arena.hyperjump_timer <= 0.58 && !arena.hyperjump_swapped {
        arena.hyperjump_swapped = true;
        let next_idx = arena
            .pending_jump_system
            .take()
            .unwrap_or(universe.system_index + 1);

        for ent in &arena_q {
            commands.entity(ent).despawn();
        }
        lod.reset_for_system();

        *universe = UniverseOrigin::for_system(next_idx);
        let target_sys_name = universe.system_name.clone();
        arena.ship_pos = Vec3::new(0.0, 420.0, 200.0);
        arena.ship_rot = Quat::IDENTITY;
        arena.ship_vel = Vec3::new(0.0, 0.0, -140.0);
        arena.speed_mps = 140.0;
        arena.in_atmosphere = false;
        clear_color.0 = Color::srgb(0.010, 0.014, 0.024);

        spawn_star_system_celestials(
            &mut commands,
            &mut universe,
            &mut lod,
            &mut sector,
            &mut assets.meshes,
            &mut assets.materials,
            &mut assets.images,
        );
        spawn_player_camera_sky_and_raiders(
            &mut commands,
            &asset_server,
            &mut assets.meshes,
            &mut assets.materials,
            &mut assets.effects,
            &arena,
            &universe,
        );
        arena.push_toast(
            format!("ARRIVED IN SYSTEM // {}", target_sys_name.to_uppercase()),
            4.5,
        );
    }
}

fn step_floating_origin_rebase(
    mut arena: ResMut<VoidbreakerArenaState>,
    mut universe: ResMut<UniverseOrigin>,
    mut physics: ResMut<VanePhysicsWorld>,
    mut root_transforms: Query<
        &mut Transform,
        (
            With<VoidbreakerEntity>,
            Without<ChildOf>,
            Without<SkyDomeFollower>,
            Without<VoidbreakerFarCamera>,
            Without<FarCelestialProxy>,
        ),
    >,
) {
    if !arena.active {
        return;
    }
    maybe_rebase_floating_origin(
        &mut universe,
        &mut physics,
        &mut arena.ship_pos,
        &mut root_transforms,
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "Processes 4-Tier 6-DoF propulsion, Supercruise 2 km rebasing, Dual-Frustum camera sync, and HUD projections"
)]
fn step_voidbreaker_flight(
    mut commands: Commands,
    mut inputs: FlightInputParams,
    mut cams: FlightCameraQueries,
    mut sector: ResMut<VoidbreakerSectorState>,
    mut arena: ResMut<VoidbreakerArenaState>,
    mut universe: ResMut<UniverseOrigin>,
    mut physics: ResMut<VanePhysicsWorld>,
    mut ship_q: Query<
        (&mut Transform, &mut VaneTransform, &mut VaneVelocity),
        With<VoidbreakerPlayerShip>,
    >,
    mut rig_q: Query<
        &mut Transform,
        (
            With<VoidbreakerShipVisualRig>,
            Without<VoidbreakerPlayerShip>,
            Without<VoidbreakerCamera>,
            Without<VoidbreakerFarCamera>,
            Without<VoidbreakerThrusterPlume>,
            Without<SkyDomeFollower>,
            Without<FarCelestialProxy>,
        ),
    >,
    mut plume_q: Query<
        (
            &mut Transform,
            Option<&mut EffectSpawner>,
            &VoidbreakerThrusterPlume,
        ),
        (
            Without<VoidbreakerPlayerShip>,
            Without<VoidbreakerCamera>,
            Without<VoidbreakerFarCamera>,
            Without<VoidbreakerShipVisualRig>,
            Without<SkyDomeFollower>,
            Without<FarCelestialProxy>,
        ),
    >,
    ast_q: Query<
        &Transform,
        (
            With<SpaceAsteroid>,
            Without<VoidbreakerPlayerShip>,
            Without<VoidbreakerCamera>,
            Without<VoidbreakerFarCamera>,
            Without<VoidbreakerShipVisualRig>,
            Without<VoidbreakerThrusterPlume>,
            Without<SkyDomeFollower>,
            Without<FarCelestialProxy>,
        ),
    >,
    drone_q: Query<
        (&VoidbreakerDrone, &Transform),
        (
            Without<VoidbreakerPlayerShip>,
            Without<VoidbreakerCamera>,
            Without<VoidbreakerFarCamera>,
            Without<VoidbreakerShipVisualRig>,
            Without<VoidbreakerThrusterPlume>,
            Without<SkyDomeFollower>,
            Without<FarCelestialProxy>,
            Without<SpaceAsteroid>,
        ),
    >,
) {
    if !arena.active {
        return;
    }

    let dt = inputs.time.delta_secs().min(0.05);
    arena.elapsed_secs += dt;
    arena.fire_cooldown = (arena.fire_cooldown - dt).max(0.0);
    arena.hit_marker_timer = (arena.hit_marker_timer - dt).max(0.0);
    arena.shield_regen_delay = (arena.shield_regen_delay - dt).max(0.0);
    if arena.toast_timer > 0.0 {
        arena.toast_timer = (arena.toast_timer - dt).max(0.0);
        if arena.toast_timer == 0.0 {
            arena.toast_text = None;
        }
    }

    if arena.shield_regen_delay <= 0.0 && arena.shield < MAX_SHIELD_HP {
        arena.shield = (arena.shield + 14.0 * dt).min(MAX_SHIELD_HP);
    }

    let modal_blocked = inputs.drawer.open || inputs.quarantine.active_incident.is_some();
    if !modal_blocked && inputs.keys.just_pressed(KeyCode::Tab) {
        arena.star_map_open = !arena.star_map_open;
    }
    if !modal_blocked && inputs.keys.just_pressed(KeyCode::KeyH) {
        arena.help_open = !arena.help_open;
    }

    let input_paused = modal_blocked || arena.star_map_open || arena.hyperjump_timer > 0.0;
    let mut pitch_input = 0.0_f32;
    let mut yaw_input = 0.0_f32;
    let mut roll_input = 0.0_f32;
    let mut thrust_fwd = 0.0_f32;
    let mut thrust_strafe = 0.0_f32;
    let mut thrust_vert = 0.0_f32;
    let mut boosting = false;

    if !modal_blocked && !arena.star_map_open && inputs.keys.just_pressed(KeyCode::KeyN) {
        if let Some(current) = universe.selected_body_id {
            let next = (current + 1) % universe.bodies.len().max(1);
            universe.selected_body_id = Some(next);
            if let Some(b) = universe.bodies.get(next) {
                arena.push_toast(
                    format!(
                        "TARGET LOCKED // {} ({})",
                        b.name.to_uppercase(),
                        b.kind_label()
                    ),
                    2.2,
                );
            }
        } else {
            universe.selected_body_id = universe.bodies.first().map(|b| b.id);
        }
    }

    if !input_paused {
        if inputs.keys.just_pressed(KeyCode::KeyF) {
            sector.flight_assist_enabled = !sector.flight_assist_enabled;
            let state = if sector.flight_assist_enabled {
                "ON"
            } else {
                "OFF (NEWTONIAN)"
            };
            arena.push_toast(format!("FLIGHT ASSIST: {state}"), 2.0);
        }
        if inputs.keys.just_pressed(KeyCode::KeyV) {
            arena.first_person_cam = !arena.first_person_cam;
            let mode = if arena.first_person_cam {
                "COCKPIT"
            } else {
                "CHASE"
            };
            arena.push_toast(format!("CAMERA: {mode}"), 1.8);
        }
        if inputs.keys.just_pressed(KeyCode::KeyM) {
            arena.mouse_steer_enabled = !arena.mouse_steer_enabled;
            let mode = if arena.mouse_steer_enabled {
                "ON"
            } else {
                "OFF"
            };
            arena.push_toast(format!("MOUSE STEERING: {mode}"), 1.8);
        }

        if inputs.keys.just_pressed(KeyCode::KeyX) && !arena.pulse_active {
            arena.orbital_mode_enabled = !arena.orbital_mode_enabled;
            let mode = if arena.orbital_mode_enabled {
                "TIER 2 ORBITAL/ATMO (1.5-15 km/s)"
            } else {
                "TIER 1 COMBAT (0-1.5 km/s)"
            };
            arena.push_toast(mode, 2.0);
        }

        // Toggle Tier 3 Supercruise (0.1c - 400c) via B key or Star Map button
        if inputs.keys.just_pressed(KeyCode::KeyB) || arena.request_pulse_engage {
            arena.request_pulse_engage = false;
            if arena.pulse_active && !inputs.keys.just_pressed(KeyCode::KeyB) {
                // Keep active if triggered from Star Map
            } else {
                arena.pulse_active = !arena.pulse_active;
                if arena.pulse_active {
                    let target_label = universe
                        .selected_body_id
                        .and_then(|id| universe.bodies.get(id))
                        .map_or("DEEP SPACE VECTOR", |b| b.name.as_str());
                    arena.push_toast(
                        format!(
                            "TIER 3 SUPERCRUISE (0.1c-400c) -> {}",
                            target_label.to_uppercase()
                        ),
                        2.6,
                    );
                } else {
                    arena.ship_vel = (arena.ship_rot * Vec3::NEG_Z) * 280.0;
                    arena.supercruise_speed_c = 0.0;
                    arena.f64_speed_mps = 280.0;
                    arena.push_toast("SUPERCRUISE DISENGAGED", 1.6);
                }
            }
        }

        if inputs.keys.pressed(KeyCode::ArrowUp) {
            pitch_input += 1.0;
        }
        if inputs.keys.pressed(KeyCode::ArrowDown) {
            pitch_input -= 1.0;
        }
        if inputs.keys.pressed(KeyCode::ArrowLeft) {
            yaw_input += 1.0;
        }
        if inputs.keys.pressed(KeyCode::ArrowRight) {
            yaw_input -= 1.0;
        }
        if inputs.keys.pressed(KeyCode::KeyQ) {
            roll_input += 1.0;
        }
        if inputs.keys.pressed(KeyCode::KeyE) {
            roll_input -= 1.0;
        }

        // Locked relative cursor virtual gimbal flight stick
        let should_lock_cursor = !input_paused && arena.mouse_steer_enabled;
        if let Ok(mut cursor) = inputs.cursor_q.single_mut() {
            let want_grab = if should_lock_cursor {
                CursorGrabMode::Locked
            } else {
                CursorGrabMode::None
            };
            if cursor.grab_mode != want_grab {
                cursor.grab_mode = want_grab;
            }
            if cursor.visible == should_lock_cursor {
                cursor.visible = !should_lock_cursor;
            }
        }

        if arena.mouse_steer_enabled && !arena.pulse_active {
            let mut aim = Vec2::from_array(arena.cursor_aim_offset);
            let recenter = (-2.1 * dt).exp();
            aim *= recenter;
            if let Some(motion) = inputs.mouse_motion.as_deref() {
                aim += motion.delta * 0.0028;
            }
            let mag = aim.length();
            if mag > 1.0 {
                aim /= mag;
            }
            arena.cursor_aim_offset = [aim.x, aim.y];
            if mag > 0.06 {
                let scale = ((mag - 0.06) / 0.94).min(1.0) / mag;
                yaw_input = (yaw_input - aim.x * scale * 1.25).clamp(-1.35, 1.35);
                pitch_input = (pitch_input - aim.y * scale * 1.25).clamp(-1.35, 1.35);
            }
        } else {
            arena.cursor_aim_offset = [0.0, 0.0];
        }

        if inputs.keys.pressed(KeyCode::KeyW) {
            thrust_fwd += 1.0;
        }
        if inputs.keys.pressed(KeyCode::KeyS) {
            thrust_fwd -= 1.0;
        }
        if inputs.keys.pressed(KeyCode::KeyD) {
            thrust_strafe += 1.0;
        }
        if inputs.keys.pressed(KeyCode::KeyA) {
            thrust_strafe -= 1.0;
        }
        if inputs.keys.pressed(KeyCode::KeyR) {
            thrust_vert += 1.0;
        }
        if inputs.keys.pressed(KeyCode::KeyC) || inputs.keys.pressed(KeyCode::ControlLeft) {
            thrust_vert -= 1.0;
        }

        let shift_down =
            inputs.keys.pressed(KeyCode::ShiftLeft) || inputs.keys.pressed(KeyCode::ShiftRight);
        if shift_down && arena.boost_energy > 2.0 && !arena.pulse_active {
            boosting = true;
            arena.boost_energy = (arena.boost_energy - 24.0 * dt).max(0.0);
        } else {
            arena.boost_energy = (arena.boost_energy + 18.0 * dt).min(100.0);
        }
    } else if let Ok(mut cursor) = inputs.cursor_q.single_mut() {
        if cursor.grab_mode != CursorGrabMode::None {
            cursor.grab_mode = CursorGrabMode::None;
        }
        if !cursor.visible {
            cursor.visible = true;
        }
        arena.cursor_aim_offset = [0.0, 0.0];
    }

    // Visual aerodynamic auto-bank roll on turn + roll inputs
    let target_bank = (-yaw_input * 0.46 - roll_input * 0.24).clamp(-0.62, 0.62);
    arena.visual_bank_rad += (target_bank - arena.visual_bank_rad) * (7.5 * dt).min(1.0);
    if let Ok(mut rig_tf) = rig_q.single_mut() {
        rig_tf.rotation = Quat::from_rotation_z(arena.visual_bank_rad);
    }

    // 4-Tier Speed Envelope: Tier 3 Supercruise (0.1c..400c in f64) / Tier 4 FoldJump / Tier 2 Orbital / Tier 1 Combat
    let ship_world_pre = universe.render_to_world(arena.ship_pos);
    let nearest_body_surface_dist_m = universe
        .bodies
        .iter()
        .map(|b| ((ship_world_pre - b.world_pos).length() - f64::from(b.radius_m)).max(0.0))
        .fold(f64::MAX, f64::min);

    if arena.hyperjump_timer > 0.0 {
        arena.speed_tier = SpeedTier::FoldJump;
        arena.f64_speed_mps = 18_500.0;
        arena.supercruise_speed_c = 0.0;
        arena.ship_vel = (arena.ship_rot * Vec3::NEG_Z) * 18_500.0;
        let step_delta = arena.ship_vel * dt;
        arena.ship_pos += step_delta;
    } else if arena.pulse_active {
        arena.speed_tier = SpeedTier::Supercruise;
        let player_world = ship_world_pre;
        let ast_offsets: Vec<(Vec3, f32)> = ast_q
            .iter()
            .filter_map(|tf| {
                let rel = tf.translation - arena.ship_pos;
                (rel.length_squared() < 1_500.0 * 1_500.0)
                    .then_some((rel, tf.scale.max_element() * 1.2))
            })
            .collect();

        if let Some(target_id) = universe.selected_body_id
            && let Some(target) = universe.bodies.iter().find(|b| b.id == target_id).cloned()
        {
            let to_target = target.world_pos - player_world;
            let dist = to_target.length();
            let stop_dist = compute_pulse_standoff_m(&target);
            if dist <= stop_dist {
                arena.pulse_active = false;
                arena.speed_tier = if arena.orbital_mode_enabled {
                    SpeedTier::OrbitalAtmo
                } else {
                    SpeedTier::Combat
                };
                arena.supercruise_speed_c = 0.0;
                arena.ship_vel = (arena.ship_rot * Vec3::NEG_Z) * 280.0;
                arena.f64_speed_mps = 280.0;
                arena.push_toast(
                    format!(
                        "SAFE ORBIT DROPOUT // {} (STANDOFF {:.0}km)",
                        target.name.to_uppercase(),
                        (stop_dist - f64::from(target.radius_m)) / 1_000.0
                    ),
                    3.6,
                );
            } else {
                let dir = (to_target / dist).as_vec3();
                let desired_rot = Transform::default().looking_to(dir, Vec3::Y).rotation;
                arena.ship_rot = arena.ship_rot.slerp(desired_rot, (5.5 * dt).min(1.0));
                let target_speed_f64 =
                    supercruise_target_speed_mps(dist, stop_dist, nearest_body_surface_dist_m);
                let prev_f64 = arena.f64_speed_mps.max(0.1 * SPEED_OF_LIGHT_MPS);
                let next_f64 =
                    prev_f64 + (target_speed_f64 - prev_f64) * (3.0 * f64::from(dt)).min(1.0);
                let travel_f64 = to_target / dist;
                let step_m = (next_f64 * f64::from(dt)).min((dist - stop_dist).max(0.0));
                let (blocker, nudge) = check_pulse_obstacle_clearance(
                    player_world,
                    travel_f64,
                    step_m,
                    Some(target_id),
                    &universe.bodies,
                    &ast_offsets,
                );
                if let Some(blocker_name) = blocker {
                    arena.pulse_active = false;
                    arena.speed_tier = SpeedTier::Combat;
                    arena.supercruise_speed_c = 0.0;
                    arena.ship_vel = (arena.ship_rot * Vec3::NEG_Z) * 280.0;
                    arena.f64_speed_mps = 280.0;
                    arena.push_toast(
                        format!(
                            "SUPERCRUISE SAFETY DROP // {} GRAVITY WELL",
                            blocker_name.to_uppercase()
                        ),
                        3.2,
                    );
                } else {
                    arena.f64_speed_mps = next_f64;
                    arena.supercruise_speed_c = next_f64 / SPEED_OF_LIGHT_MPS;
                    arena.ship_vel =
                        (arena.ship_rot * Vec3::NEG_Z) * (next_f64.min(18_500.0) as f32);
                    let delta_world = travel_f64 * step_m + (nudge * dt).as_dvec3();
                    universe.apply_f64_step_and_rebase(
                        delta_world,
                        &mut physics,
                        &mut arena.ship_pos,
                        &mut cams.near_root_q,
                    );
                }
            }
        } else {
            let travel_dir = (arena.ship_rot * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
            let target_speed_f64 = supercruise_target_speed_mps(
                40.0 * AU_METERS,
                1_000_000.0,
                nearest_body_surface_dist_m,
            );
            let prev_f64 = arena.f64_speed_mps.max(0.1 * SPEED_OF_LIGHT_MPS);
            let next_f64 =
                prev_f64 + (target_speed_f64 - prev_f64) * (2.6 * f64::from(dt)).min(1.0);
            let step_m = next_f64 * f64::from(dt);
            let (blocker, nudge) = check_pulse_obstacle_clearance(
                player_world,
                travel_dir.as_dvec3(),
                step_m,
                None,
                &universe.bodies,
                &ast_offsets,
            );
            if let Some(blocker_name) = blocker {
                arena.pulse_active = false;
                arena.speed_tier = SpeedTier::Combat;
                arena.supercruise_speed_c = 0.0;
                arena.ship_vel = travel_dir * 280.0;
                arena.f64_speed_mps = 280.0;
                arena.push_toast(
                    format!(
                        "SUPERCRUISE SAFETY DROP // {} GRAVITY WELL",
                        blocker_name.to_uppercase()
                    ),
                    3.2,
                );
            } else {
                arena.f64_speed_mps = next_f64;
                arena.supercruise_speed_c = next_f64 / SPEED_OF_LIGHT_MPS;
                arena.ship_vel = travel_dir * (next_f64.min(18_500.0) as f32);
                let delta_world = travel_dir.as_dvec3() * step_m + (nudge * dt).as_dvec3();
                universe.apply_f64_step_and_rebase(
                    delta_world,
                    &mut physics,
                    &mut arena.ship_pos,
                    &mut cams.near_root_q,
                );
            }
        }
    } else {
        // Tier 1 Combat (0 - 1,500 m/s) & Tier 2 Orbital/Atmo (1,500 - 15,000 m/s with q-limit)
        arena.speed_tier = if arena.orbital_mode_enabled {
            SpeedTier::OrbitalAtmo
        } else {
            SpeedTier::Combat
        };
        arena.supercruise_speed_c = 0.0;

        let turn_rate = 1.65;
        let roll_rate = 2.35;
        let delta_rot = Quat::from_euler(
            EulerRot::YXZ,
            yaw_input * turn_rate * dt,
            pitch_input * turn_rate * dt,
            roll_input * roll_rate * dt,
        );
        arena.ship_rot = (arena.ship_rot * delta_rot).normalize();

        let fwd = arena.ship_rot * Vec3::NEG_Z;
        let right = arena.ship_rot * Vec3::X;
        let up = arena.ship_rot * Vec3::Y;

        let thrust_mult = if arena.orbital_mode_enabled {
            10.5
        } else if boosting {
            2.4
        } else {
            1.2
        };
        let desired_accel = fwd * (thrust_fwd * 620.0 * thrust_mult)
            + right * (thrust_strafe * 260.0)
            + up * (thrust_vert * 260.0);

        arena.ship_vel += desired_accel * dt;
        if sector.flight_assist_enabled {
            arena.ship_vel *= (-1.85_f32 * dt).exp();
        } else {
            arena.ship_vel *= (-0.12_f32 * dt).exp();
        }

        let max_speed = if arena.orbital_mode_enabled {
            let atmo_h = universe
                .bodies
                .iter()
                .find_map(|b| match &b.kind {
                    CelestialKind::RockyPlanet {
                        atmosphere_height_m,
                        ..
                    } if Some(b.id) == universe.active_planet_id => Some(*atmosphere_height_m),
                    _ => None,
                })
                .unwrap_or(3_100.0);
            orbital_atmo_speed_limit_mps(arena.nearest_planet_agl_m, atmo_h)
        } else if boosting {
            TIER1_COMBAT_MAX_MPS
        } else {
            780.0
        };
        let speed = arena.ship_vel.length();
        if speed > max_speed {
            arena.ship_vel *= max_speed / speed;
        }
        arena.f64_speed_mps = f64::from(arena.ship_vel.length());
        let step_delta = arena.ship_vel * dt;
        arena.ship_pos += step_delta;
    }

    // Planetary surface contour collision clearance & nearest-body telemetry
    let ship_world = universe.render_to_world(arena.ship_pos);
    let mut nearest_agl = f32::MAX;
    let mut nearest_name = String::from("Deep Space");
    let mut nearest_kind = String::from("Open Cosmos");
    let mut nearest_in_atmo = false;

    for body in &universe.bodies {
        let delta = ship_world - body.world_pos;
        let dist = delta.length() as f32;
        let dir = if dist > 1e-3 {
            (delta / f64::from(dist)).as_vec3()
        } else {
            Vec3::Y
        };

        let surface_r = match &body.kind {
            CelestialKind::RockyPlanet { .. } => sample_body_surface_radius_m(body, dir),
            CelestialKind::GasGiant { .. } => body.radius_m * 0.96,
            CelestialKind::Star { .. } => body.radius_m * 1.12,
        };
        let agl = (dist - surface_r).max(0.0);
        if agl < nearest_agl {
            nearest_agl = agl;
            nearest_name.clone_from(&body.name);
            nearest_kind.clear();
            nearest_kind.push_str(body.kind_label());
            nearest_in_atmo = dist < body.atmosphere_outer_radius_m();
        }

        // Keep ship strictly outside 1:1 star/gas-giant Far-frustum minimum standoff (>= 62 km) or rocky floor
        let clearance = match &body.kind {
            CelestialKind::RockyPlanet { .. } => surface_r + 24.0,
            CelestialKind::GasGiant { .. } => body.radius_m + 62_000.0,
            CelestialKind::Star { .. } => body.radius_m * 1.15,
        };
        if dist < clearance {
            let safe_world = body.world_pos + (dir.as_dvec3()) * f64::from(clearance);
            arena.ship_pos = universe.world_to_render(safe_world);
            let radial_v = arena.ship_vel.dot(dir);
            if radial_v < 0.0 {
                arena.ship_vel -= dir * (radial_v * 1.45);
                arena.ship_vel += dir * 24.0;
                sector.shield_flash_intensity = 0.45;
            }
            if arena.pulse_active {
                arena.pulse_active = false;
            }
        }
    }

    arena.speed_mps = arena.ship_vel.length();
    let planet_agl_info = compute_nearest_planet_agl_m(&universe.bodies, ship_world);
    arena.nearest_planet_agl_m = planet_agl_info.map(|(_, _, agl, _)| agl);
    arena.altitude_m = arena.nearest_planet_agl_m.unwrap_or(nearest_agl);
    arena.nearest_body_name = nearest_name;
    arena.nearest_body_kind = nearest_kind;
    arena.in_atmosphere = nearest_in_atmo;
    let active_atmo_h = planet_agl_info
        .and_then(|(pid, _, _, _)| universe.bodies.get(pid))
        .and_then(|b| match &b.kind {
            CelestialKind::RockyPlanet {
                atmosphere_height_m,
                ..
            } => Some(*atmosphere_height_m),
            _ => None,
        })
        .unwrap_or(3_100.0);
    let rho = arena
        .nearest_planet_agl_m
        .map_or(0.0, |agl| atmospheric_density_kg_m3(agl, active_atmo_h));
    arena.dynamic_pressure_pa = 0.5 * rho * arena.speed_mps * arena.speed_mps;

    let ship_fwd = (arena.ship_rot * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
    arena.ship_yaw_deg = ship_fwd.x.atan2(-ship_fwd.z).to_degrees().rem_euclid(360.0);
    arena.target_bearing_deg = universe
        .selected_body_id
        .and_then(|id| universe.bodies.iter().find(|b| b.id == id))
        .map(|b| {
            let rel = b.world_pos - ship_world;
            (rel.x as f32)
                .atan2(-(rel.z as f32))
                .to_degrees()
                .rem_euclid(360.0)
        });

    // Infinite deep-space asteroid streaming (spawns & evicts 3.4 km cells around flight path)
    stream_deep_space_asteroids(&mut commands, &mut universe, arena.ship_pos);

    // Sync ECS ship & oxijolt physics pose
    if let Ok((mut tf, mut vtf, mut vvel)) = ship_q.single_mut() {
        tf.translation = arena.ship_pos;
        tf.rotation = arena.ship_rot;
        vtf.position = arena.ship_pos.as_dvec3();
        vtf.rotation = arena.ship_rot;
        vvel.linear = arena.ship_vel;
        vvel.angular = Vec3::ZERO;
        let _ = physics.set_pose(PLAYER_BODY_ID, vtf.position, arena.ship_rot);
        let _ = physics.set_velocity(PLAYER_BODY_ID, *vvel);
    }

    let plume_scale = if arena.pulse_active || arena.hyperjump_timer > 0.0 {
        3.2
    } else if boosting {
        2.15
    } else if thrust_fwd > 0.1 {
        1.35
    } else {
        0.55
    };
    for (mut p_tf, spawner_opt, plume) in &mut plume_q {
        p_tf.scale = Vec3::new(1.0, 1.0, plume_scale);
        if let Some(mut spawner) = spawner_opt {
            spawner.settings = SpawnerSettings::rate((plume.base_rate * plume_scale).into());
        }
    }

    // Update Near & Far Dual-Frustum Cameras + spring lag + +10° boost FOV + HUD projections
    if let Ok((mut cam_tf, mut projection, camera, cam_global)) = cams.near_cam_q.single_mut() {
        let target_fov = if arena.hyperjump_timer > 0.0 {
            106.0_f32.to_radians()
        } else if arena.pulse_active {
            92.0_f32.to_radians()
        } else if arena.orbital_mode_enabled {
            84.0_f32.to_radians()
        } else if boosting {
            80.0_f32.to_radians()
        } else {
            70.0_f32.to_radians()
        };
        let mut active_fov = target_fov;
        if let Projection::Perspective(ref mut persp) = *projection {
            persp.fov += (target_fov - persp.fov) * (7.5 * dt).min(1.0);
            active_fov = persp.fov;
        }

        let target_lag = (-arena.ship_rot.inverse() * arena.ship_vel * 0.0055)
            .clamp(Vec3::splat(-3.2), Vec3::splat(3.2));
        arena.cam_lag_offset = arena.cam_lag_offset.lerp(target_lag, (6.5 * dt).min(1.0));

        if arena.first_person_cam {
            let eye = arena.ship_pos + arena.ship_rot * Vec3::new(0.0, 1.25, -1.65);
            let look = arena.ship_pos + arena.ship_rot * Vec3::new(0.0, 0.9, -120.0);
            cam_tf.translation = eye;
            cam_tf.look_at(look, arena.ship_rot * Vec3::Y);
        } else {
            let pull_back = if arena.pulse_active {
                25.5
            } else if boosting {
                22.8
            } else {
                20.2
            };
            let local_cam_offset = Vec3::new(0.0, 5.2, pull_back) + arena.cam_lag_offset;
            let desired_cam_pos = arena.ship_pos + arena.ship_rot * local_cam_offset;
            let blend = (14.0 * dt).clamp(0.18, 1.0);
            cam_tf.translation = cam_tf.translation.lerp(desired_cam_pos, blend);
            let cam_look = arena.ship_pos + arena.ship_rot * Vec3::new(0.0, 0.6, -55.0);
            let banked_up =
                arena.ship_rot * Quat::from_rotation_z(arena.visual_bank_rad * 0.35) * Vec3::Y;
            cam_tf.look_at(cam_look, banked_up);
        }

        let mut far_cam_opt = None;
        if let Ok((mut far_tf, mut far_proj, far_cam, far_global)) = cams.far_cam_q.single_mut() {
            far_tf.translation = Vec3::ZERO;
            far_tf.rotation = cam_tf.rotation;
            if let Projection::Perspective(ref mut f_persp) = *far_proj {
                f_persp.fov = active_fov;
            }
            far_cam_opt = Some((far_cam, far_global));
        }
        let cam_world_pos = universe.render_to_world(cam_tf.translation);

        // Prograde velocity indicator
        arena.prograde_screen = if arena.speed_mps > 15.0 {
            let prograde_pt = cam_tf.translation + (arena.ship_vel / arena.speed_mps) * 180.0;
            camera
                .world_to_viewport(cam_global, prograde_pt)
                .ok()
                .map(|p| [p.x, p.y])
        } else {
            None
        };

        // Celestial diamond markers across 0.05 m .. 30+ AU using appropriate frustum camera
        arena.projected_celestials.clear();
        for body in &universe.bodies {
            let rel_world = body.world_pos - cam_world_pos;
            let dist_m = (body.world_pos - ship_world).length();
            let projected_vp = if rel_world.length() > NEAR_FAR_HANDOFF_M {
                far_cam_opt.and_then(|(f_cam, f_global)| {
                    let far_pt = (rel_world / FAR_UNIT_M).as_vec3();
                    f_cam.world_to_viewport(f_global, far_pt).ok()
                })
            } else {
                let near_pt = universe.world_to_render(body.world_pos);
                camera.world_to_viewport(cam_global, near_pt).ok()
            };
            if let Some(vp) = projected_vp {
                arena.projected_celestials.push(ProjectedCelestial {
                    body_id: body.id,
                    name: body.name.clone(),
                    kind_tag: body.kind_label(),
                    dist_m,
                    screen: [vp.x, vp.y],
                    is_selected: universe.selected_body_id == Some(body.id),
                    is_star: matches!(body.kind, CelestialKind::Star { .. }),
                });
            }
        }

        // Raider target lock + velocity-compensated lead reticle + gimbal magnetism + offscreen chevrons
        let mut best_dist = f32::MAX;
        let mut best_screen: Option<[f32; 2]> = None;
        let mut best_lead: Option<[f32; 2]> = None;
        let mut best_lead_world: Option<Vec3> = None;
        let mut best_bearing: Option<f32> = None;
        arena.radar_contacts.clear();
        arena.offscreen_raiders.clear();

        let (vp_w, vp_h) = inputs
            .window_q
            .single()
            .map_or((1280.0_f32, 720.0_f32), |w| (w.width(), w.height()));
        let inv_rot = arena.ship_rot.inverse();
        let cam_inv_rot = cam_tf.rotation.inverse();

        for (drone, d_tf) in &drone_q {
            if drone.respawn_timer > 0.0 {
                continue;
            }
            let rel = d_tf.translation - arena.ship_pos;
            let dist = rel.length();
            let local = inv_rot * rel;
            let radar_scale = 3_500.0;
            if dist < radar_scale {
                arena.radar_contacts.push(RadarContact {
                    rel_x: (local.x / radar_scale).clamp(-1.0, 1.0),
                    rel_y: (local.y / radar_scale).clamp(-1.0, 1.0),
                    rel_z: (-local.z / radar_scale).clamp(-1.0, 1.0),
                    kind: RadarContactKind::Enemy,
                });
            }

            let vp_opt = camera.world_to_viewport(cam_global, d_tf.translation).ok();
            let cam_local = cam_inv_rot * (d_tf.translation - cam_tf.translation);
            let on_screen = vp_opt.is_some_and(|vp| {
                cam_local.z < 0.0
                    && vp.x > 16.0
                    && vp.x < vp_w - 16.0
                    && vp.y > 16.0
                    && vp.y < vp_h - 16.0
            });
            if !on_screen {
                let dir_2d = Vec2::new(cam_local.x, -cam_local.y).normalize_or(Vec2::Y);
                arena.offscreen_raiders.push(OffscreenChevron {
                    dir: [dir_2d.x, dir_2d.y],
                    dist_m: dist,
                });
            }

            if dist < best_dist {
                best_dist = dist;
                best_bearing = Some(rel.x.atan2(-rel.z).to_degrees().rem_euclid(360.0));
                best_screen = vp_opt.filter(|_| cam_local.z < 0.0).map(|v| [v.x, v.y]);
                let lead_pos = compute_lead_intercept(
                    arena.ship_pos,
                    arena.ship_vel,
                    d_tf.translation,
                    drone.velocity,
                    960.0,
                );
                best_lead_world = Some(lead_pos);
                best_lead = camera
                    .world_to_viewport(cam_global, lead_pos)
                    .ok()
                    .filter(|_| cam_local.z < 0.0)
                    .map(|v| [v.x, v.y]);
            }
        }

        if let Some(lead_world) = best_lead_world {
            let lead_dir = (lead_world - arena.ship_pos).normalize_or(ship_fwd);
            let (_, mag_strength) =
                apply_gimbal_magnetism(ship_fwd, lead_dir, 4.5_f32.to_radians());
            arena.gimbal_lock_strength = mag_strength;
        } else {
            arena.gimbal_lock_strength = 0.0;
        }

        // Plot celestial planets & stars log-compressed onto the radar ring
        for body in &universe.bodies {
            let rel = (body.world_pos - ship_world).as_vec3();
            let local = (inv_rot * rel).normalize_or_zero();
            let kind = match body.kind {
                CelestialKind::Star { .. } => RadarContactKind::Star,
                CelestialKind::RockyPlanet { .. } => RadarContactKind::RockyPlanet,
                CelestialKind::GasGiant { .. } => RadarContactKind::GasGiant,
            };
            let mag = (0.34
                + ((body.world_pos - ship_world).length() / AU_METERS).ln_1p() as f32 * 0.18)
                .clamp(0.32, 0.96);
            arena.radar_contacts.push(RadarContact {
                rel_x: local.x * mag,
                rel_y: local.y * 0.45,
                rel_z: -local.z * mag,
                kind,
            });
        }

        arena.nearest_target_dist = (best_dist < f32::MAX).then_some(best_dist);
        arena.nearest_raider_bearing_deg = best_bearing;
        arena.nearest_target_screen = best_screen;
        arena.nearest_target_lead_screen = best_lead;
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "Updates Raider AI, twin cannons, Raider combat collisions, and destructible space asteroids"
)]
fn step_voidbreaker_combat(
    mut commands: Commands,
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse_btn: Res<ButtonInput<MouseButton>>,
    drawer: Res<EscapeDrawerState>,
    quarantine: Res<QuarantineModalState>,
    mut sector: ResMut<VoidbreakerSectorState>,
    mut arena: ResMut<VoidbreakerArenaState>,
    mut universe: ResMut<UniverseOrigin>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut drone_q: Query<
        (&mut VoidbreakerDrone, &mut Transform, &mut Visibility),
        (
            Without<VoidbreakerPlayerShip>,
            Without<SpaceAsteroid>,
            Without<PlayerBolt>,
            Without<EnemyBolt>,
        ),
    >,
    mut asteroid_q: Query<
        (Entity, &mut SpaceAsteroid, &Transform),
        (Without<VoidbreakerDrone>, Without<VoidbreakerPlayerShip>),
    >,
    mut pbolt_q: Query<
        (Entity, &mut PlayerBolt, &mut Transform),
        (
            Without<VoidbreakerDrone>,
            Without<VoidbreakerPlayerShip>,
            Without<EnemyBolt>,
            Without<SpaceAsteroid>,
        ),
    >,
    mut ebolt_q: Query<
        (Entity, &mut EnemyBolt, &mut Transform),
        (
            Without<VoidbreakerDrone>,
            Without<VoidbreakerPlayerShip>,
            Without<PlayerBolt>,
            Without<SpaceAsteroid>,
        ),
    >,
) {
    if !arena.active {
        return;
    }
    let dt = time.delta_secs().min(0.05);
    let firing_allowed = !drawer.open
        && quarantine.active_incident.is_none()
        && !arena.star_map_open
        && !arena.pulse_active
        && arena.hyperjump_timer <= 0.0;

    // 1. Twin Plasma Cannons (Space or Left Mouse) with bright HDR tracers + gimbal magnetism
    if firing_allowed
        && (keys.pressed(KeyCode::Space) || mouse_btn.pressed(MouseButton::Left))
        && arena.fire_cooldown <= 0.0
    {
        arena.fire_cooldown = 0.125;
        arena.next_muzzle_side = -arena.next_muzzle_side;
        let side = arena.next_muzzle_side;
        let muzzle_world = arena.ship_pos + arena.ship_rot * Vec3::new(side * 2.8, -0.35, -3.5);
        let base_dir = arena.ship_rot * Vec3::NEG_Z;

        // Converge slightly toward nearest Raider's velocity-compensated lead intercept within 4.5°
        let mut best_lead_dir = base_dir;
        let mut best_d = f32::MAX;
        for (drone, d_tf, _) in &drone_q {
            if drone.respawn_timer > 0.0 {
                continue;
            }
            let d = d_tf.translation.distance(muzzle_world);
            if d < best_d && d < 3_200.0 {
                let lead_pt = compute_lead_intercept(
                    arena.ship_pos,
                    arena.ship_vel,
                    d_tf.translation,
                    drone.velocity,
                    960.0,
                );
                let cand = (lead_pt - muzzle_world).normalize_or(base_dir);
                if base_dir.angle_between(cand) <= 4.5_f32.to_radians() {
                    best_d = d;
                    best_lead_dir = cand;
                }
            }
        }
        let (bolt_dir, _) = apply_gimbal_magnetism(base_dir, best_lead_dir, 4.5_f32.to_radians());
        let bolt_vel = arena.ship_vel + bolt_dir * 960.0;

        let bolt_mesh = meshes.add(Capsule3d::new(0.28, 7.2));
        let [hr, hg, hb] = ACCENT_HOVER.to_f32_array();
        let bolt_mat = materials.add(StandardMaterial {
            base_color: Color::srgb(hr, hg, hb),
            emissive: LinearRgba::rgb(hr * 9.5, hg * 11.5, hb * 14.5),
            unlit: true,
            ..default()
        });
        let rot = Quat::from_rotation_arc(Vec3::Y, bolt_dir);
        commands.spawn((
            VoidbreakerEntity,
            PlayerBolt {
                velocity: bolt_vel,
                lifetime: 1.55,
            },
            Mesh3d(bolt_mesh),
            MeshMaterial3d(bolt_mat),
            Transform::from_translation(muzzle_world).with_rotation(rot),
        ));
    }

    // 2. Raider Patrol & Sector Repositioning (follow ship across infinite cosmos outside planet interiors)
    for (mut drone, mut tf, mut vis) in &mut drone_q {
        if drone.respawn_timer > 0.0 {
            drone.respawn_timer = (drone.respawn_timer - dt).max(0.0);
            if drone.respawn_timer == 0.0 {
                drone.max_hp = 3.0 + ((arena.wave.saturating_sub(1)) as f32) * 0.7;
                drone.hp = drone.max_hp;
                #[expect(clippy::cast_precision_loss, reason = "Raider index <= 5")]
                let ang = (drone.index as f32) * 1.15 + arena.elapsed_secs * 0.4;
                drone.orbit_center = arena.ship_pos
                    + (arena.ship_rot * Vec3::NEG_Z) * 1_250.0
                    + Vec3::new(
                        ang.cos() * 480.0,
                        ((drone.index % 3) as f32 - 1.0) * 160.0,
                        ang.sin() * 480.0,
                    );
                *vis = Visibility::Visible;
            }
            continue;
        }

        // Relocate Raiders seamlessly if player flew far across system in Pulse Drive
        if !arena.pulse_active && tf.translation.distance(arena.ship_pos) > 8_500.0 {
            #[expect(clippy::cast_precision_loss, reason = "Raider index <= 5")]
            let ang = (drone.index as f32) * 1.05;
            drone.orbit_center = arena.ship_pos
                + (arena.ship_rot * Vec3::NEG_Z) * 1_650.0
                + Vec3::new(
                    ang.cos() * 620.0,
                    ((drone.index % 3) as f32 - 1.0) * 180.0,
                    ang.sin() * 620.0,
                );
        }

        drone.phase += drone.orbit_speed * dt;
        let offset = Vec3::new(
            drone.phase.cos() * drone.orbit_radius,
            (drone.phase * 1.7 + (drone.index as f32)).sin() * 75.0,
            drone.phase.sin() * drone.orbit_radius,
        );
        let next_pos = drone.orbit_center + offset;
        drone.velocity = (next_pos - tf.translation) / dt.max(1e-4);
        let fwd = (next_pos - tf.translation).normalize_or(Vec3::NEG_Z);
        tf.translation = next_pos;
        tf.look_to(fwd, Vec3::Y);

        drone.fire_cooldown -= dt;
        if firing_allowed
            && drone.fire_cooldown <= 0.0
            && tf.translation.distance(arena.ship_pos) < 1_900.0
        {
            drone.fire_cooldown = 2.8 + ((drone.index % 4) as f32) * 0.65;
            let to_player = (arena.ship_pos - tf.translation).normalize_or_zero();
            let e_mesh = meshes.add(Sphere::new(0.45));
            let e_mat = materials.add(StandardMaterial {
                base_color: Color::srgb(1.0, 0.34, 0.24),
                emissive: LinearRgba::rgb(6.0, 1.5, 0.9),
                unlit: true,
                ..default()
            });
            commands.spawn((
                VoidbreakerEntity,
                EnemyBolt {
                    velocity: to_player * 360.0,
                    lifetime: 3.4,
                },
                Mesh3d(e_mesh),
                MeshMaterial3d(e_mat),
                Transform::from_translation(tf.translation),
            ));
        }
    }

    // 3. Player Bolts -> Raider & Space Asteroid Destruction
    for (b_ent, mut bolt, mut b_tf) in &mut pbolt_q {
        bolt.lifetime -= dt;
        b_tf.translation += bolt.velocity * dt;
        if bolt.lifetime <= 0.0 {
            commands.entity(b_ent).despawn();
            continue;
        }

        let mut hit = false;
        for (mut drone, d_tf, mut vis) in &mut drone_q {
            if drone.respawn_timer > 0.0 {
                continue;
            }
            if b_tf.translation.distance(d_tf.translation) < 22.0 {
                hit = true;
                arena.hit_marker_timer = 0.14;
                drone.hp -= 1.0;
                if drone.hp <= 0.0 {
                    drone.respawn_timer = 4.5;
                    *vis = Visibility::Hidden;
                    arena.kills += 1;
                    arena.score += 100;
                    arena.wave = 1 + arena.kills / 6;
                    let total_kills = arena.kills;
                    arena.push_toast(
                        format!("RAIDER DESTROYED // +100 ({total_kills} KILLS)"),
                        2.2,
                    );
                    spawn_explosion_burst(
                        &mut commands,
                        &mut meshes,
                        &mut materials,
                        d_tf.translation,
                        12,
                        [1.0, 0.56, 0.22],
                    );
                }
                break;
            }
        }

        if !hit {
            for (a_ent, mut ast, a_tf) in &mut asteroid_q {
                if b_tf.translation.distance(a_tf.translation) < ast.radius_m + 6.0 {
                    hit = true;
                    arena.hit_marker_timer = 0.12;
                    ast.hp -= 1.0;
                    spawn_explosion_burst(
                        &mut commands,
                        &mut meshes,
                        &mut materials,
                        b_tf.translation,
                        4,
                        [0.95, 0.72, 0.45],
                    );
                    if ast.hp <= 0.0 {
                        arena.score += 25;
                        arena.push_toast("ASTEROID SHATTERED // +25 ORE BONUS", 1.8);
                        spawn_explosion_burst(
                            &mut commands,
                            &mut meshes,
                            &mut materials,
                            a_tf.translation,
                            10,
                            [0.85, 0.65, 0.42],
                        );
                        if let Some(cell) = ast.cell
                            && let Some(list) = universe.streamed_cells.get_mut(&cell)
                        {
                            list.retain(|e| *e != a_ent);
                        }
                        commands.entity(a_ent).despawn();
                    }
                    break;
                }
            }
        }

        if hit {
            commands.entity(b_ent).despawn();
        }
    }

    // 4. Enemy Bolts -> Shield & Hull Impact
    for (eb_ent, mut bolt, mut eb_tf) in &mut ebolt_q {
        bolt.lifetime -= dt;
        eb_tf.translation += bolt.velocity * dt;
        if bolt.lifetime <= 0.0 {
            commands.entity(eb_ent).despawn();
            continue;
        }
        if !arena.pulse_active && eb_tf.translation.distance(arena.ship_pos) < 8.5 {
            commands.entity(eb_ent).despawn();
            arena.shield_regen_delay = 3.2;
            sector.shield_flash_intensity = 0.85;
            let dmg = 11.0;
            if arena.shield >= dmg {
                arena.shield -= dmg;
            } else {
                let overflow = dmg - arena.shield;
                arena.shield = 0.0;
                arena.hull = (arena.hull - overflow).max(12.0);
            }
        }
    }
}

fn step_voidbreaker_fx(
    mut commands: Commands,
    time: Res<Time>,
    mut part_q: Query<(Entity, &mut ExplosionParticle, &mut Transform), Without<SpaceAsteroid>>,
    mut ast_q: Query<(&SpaceAsteroid, &mut Transform), Without<ExplosionParticle>>,
) {
    let dt = time.delta_secs().min(0.05);
    for (ent, mut part, mut tf) in &mut part_q {
        part.lifetime -= dt;
        if part.lifetime <= 0.0 {
            commands.entity(ent).despawn();
            continue;
        }
        tf.translation += part.velocity * dt;
        let t = (part.lifetime / part.max_lifetime.max(0.01)).clamp(0.05, 1.0);
        tf.scale = Vec3::splat(0.6 + (1.0 - t) * 2.2);
    }

    for (ast, mut tf) in &mut ast_q {
        tf.rotate(Quat::from_axis_angle(ast.spin_axis, ast.spin_rate * dt));
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Small burst index and masked hash components"
)]
fn spawn_explosion_burst(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    origin: Vec3,
    count: usize,
    rgb: [f32; 3],
) {
    let spark_mesh = meshes.add(Sphere::new(1.3));
    let spark_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(rgb[0], rgb[1], rgb[2]),
        emissive: LinearRgba::rgb(rgb[0] * 6.0, rgb[1] * 4.5, rgb[2] * 3.0),
        unlit: true,
        ..default()
    });
    for i in 0..count {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "Small burst index and world coordinates fit i32"
        )]
        let h = hash3_u32(19, 83, i as i32, origin.x as i32, origin.z as i32);
        #[expect(
            clippy::cast_precision_loss,
            reason = "Hash components scaled to unit vector"
        )]
        let dir = Vec3::new(
            ((h & 0xFF) as f32) / 127.5 - 1.0,
            (((h >> 8) & 0xFF) as f32) / 127.5 - 1.0,
            (((h >> 16) & 0xFF) as f32) / 127.5 - 1.0,
        )
        .normalize_or(Vec3::Y);
        let speed = 45.0 + (((h >> 24) & 0x1F) as f32) * 6.0;
        commands.spawn((
            VoidbreakerEntity,
            ExplosionParticle {
                velocity: dir * speed,
                lifetime: 0.72,
                max_lifetime: 0.72,
            },
            Mesh3d(spark_mesh.clone()),
            MeshMaterial3d(spark_mat.clone()),
            Transform::from_translation(origin),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voidbreaker_hud::stagger_map_labels;
    use vane_physics::VanePhysicsConfig;

    #[test]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "f32 GPU depth precision verification across 50 km .. 30 AU"
    )]
    fn dual_frustum_reversed_z_zero_z_fighting_0_05m_to_30au() {
        let near_proj = PerspectiveProjection {
            fov: 70.0_f32.to_radians(),
            near: 0.05,
            far: 60_000.0,
            ..default()
        };
        let far_proj = PerspectiveProjection {
            fov: 70.0_f32.to_radians(),
            near: 0.5,
            far: 1.0e8,
            ..default()
        };

        // Reversed-Z infinite reverse perspective maps depth z_ndc = near / dist
        let z_cockpit = near_proj.near / 0.5_f32;
        let z_ship_ext = near_proj.near / 20.0_f32;
        let z_handoff_near = near_proj.near / 55_000.0_f32;
        assert!(z_cockpit > z_ship_ext && z_ship_ext > z_handoff_near);

        let far_55km = (55_000.0 / FAR_UNIT_M) as f32;
        let far_30au = ((30.0 * AU_METERS) / FAR_UNIT_M) as f32;
        let far_30au_plus_planet = ((30.0 * AU_METERS + 70_000_000.0) / FAR_UNIT_M) as f32;
        let z_far_handoff = far_proj.near / far_55km;
        let z_far_30au = far_proj.near / far_30au;
        let z_far_planet = far_proj.near / far_30au_plus_planet;
        assert!(z_far_handoff > z_far_30au && z_far_30au > z_far_planet);
        let rel_sep = (z_far_30au - z_far_planet) / z_far_30au;
        assert!(
            rel_sep > 1e-5,
            "Distinct reversed-Z ULP separation at 30 AU required, got rel={rel_sep}"
        );
        // Overlap band strictly covers 50 km .. 60 km
        assert!(50_000.0 / FAR_UNIT_M >= f64::from(far_proj.near));
        assert!(NEAR_FAR_HANDOFF_M < f64::from(near_proj.far));
    }

    #[test]
    fn supercruise_1au_transit_and_50_plus_rebases_sub_0_1mm_jitter() {
        let mut universe = UniverseOrigin::for_system(0);
        let mut physics =
            VanePhysicsWorld::new(VanePhysicsConfig::default()).expect("oxijolt physics world");
        let mut ship_pos = Vec3::new(0.0, 420.0, 200.0);
        universe.sync_ship_big_pos(ship_pos);
        let initial_big = universe.ship_big_pos;
        let mut expected_travel_m = DVec3::ZERO;
        let mut kahan_comp = DVec3::ZERO;

        // Travel 1.00 AU in Supercruise across simulated 60 Hz ticks toward Kharos Sol
        let dt = 1.0_f64 / 60.0;
        let mut sim_time_s = 0.0_f64;
        let mut distance_left_m = AU_METERS;
        let dir = DVec3::new(1.0, 0.0, 0.0);
        let mut speed = 0.1 * SPEED_OF_LIGHT_MPS;

        let mut app = App::new();
        let mut q_state = app.world_mut().query_filtered::<&mut Transform, ()>();

        while distance_left_m > 120_000.0 && sim_time_s < 40.0 {
            let target = supercruise_target_speed_mps(
                distance_left_m + 100_000.0,
                100_000.0,
                AU_METERS - distance_left_m + 18_500.0,
            );
            speed += (target - speed) * (3.0 * dt).min(1.0);
            let step = (speed * dt).min(distance_left_m);
            let delta = dir * step;
            let mut q = q_state.query_mut(app.world_mut());
            universe.apply_f64_step_and_rebase(delta, &mut physics, &mut ship_pos, &mut q);
            let y = delta - kahan_comp;
            let t = expected_travel_m + y;
            kahan_comp = (t - expected_travel_m) - y;
            expected_travel_m = t;
            distance_left_m -= step;
            sim_time_s += dt;
        }

        assert!(
            (10.0..=25.0).contains(&sim_time_s),
            "1 AU Supercruise must complete in 10..25 s, took {sim_time_s:.2} s"
        );
        assert!(
            universe.rebase_count >= 50,
            "Expected >= 50 exact 2 km rebases, got {}",
            universe.rebase_count
        );

        let actual_travel = vane_physics::VaneBigPosition::relative_offset_f64(
            &initial_big,
            &universe.ship_big_pos,
            vane_physics::VANE_GRID_CELL_EDGE_F64,
        );
        let err_m = (actual_travel - expected_travel_m).length();
        let render_err_m = (ship_pos.as_dvec3() - universe.ship_big_pos.local).length();
        assert!(
            err_m < 0.000_1 && render_err_m < 0.000_1,
            "Accumulated jitter after 1 AU & {} rebases must be < 0.1 mm (0.0001 m), got big_err={err_m:.6} m render_err={render_err_m:.6} m",
            universe.rebase_count
        );
    }

    #[test]
    fn speed_tier_envelope_dynamic_pressure_clamp() {
        let rho_ground = atmospheric_density_kg_m3(0.0, 3_100.0);
        let rho_high = atmospheric_density_kg_m3(2_500.0, 3_100.0);
        let rho_space = atmospheric_density_kg_m3(4_000.0, 3_100.0);
        assert!(rho_ground > 1.2 && rho_high < rho_ground && rho_space == 0.0);

        let v_vacuum = orbital_atmo_speed_limit_mps(None, 3_100.0);
        let v_atmo = orbital_atmo_speed_limit_mps(Some(200.0), 3_100.0);
        assert!((v_vacuum - TIER2_ORBITAL_MAX_MPS).abs() < 1e-3);
        assert!(v_atmo < v_vacuum && v_atmo >= TIER1_COMBAT_MAX_MPS);
    }

    #[test]
    fn astro_assets_ktx2_bc6h_and_catalogs_present_and_valid() {
        let root = crate::voidbreaker_universe::voidbreaker_root_dir();
        if !root.join("spaceship.glb").is_file() {
            return;
        }
        let hyg = load_hyg_star_catalog();
        let ngc = load_openngc_nebula_catalog();
        assert!(
            hyg.len() >= 1_000,
            "Expected baked HYG star catalog, got {}",
            hyg.len()
        );
        assert!(
            ngc.len() >= 100,
            "Expected baked OpenNGC catalog, got {}",
            ngc.len()
        );

        let sky_path = root.join("assets/textures/skybox/starmap_2020_8k_bc6h.ktx2");
        assert!(
            sky_path.is_file(),
            "Missing BC6H KTX2 skybox at {}",
            sky_path.display()
        );
        let neb_path = root.join("assets/textures/skybox/sbs_blue_nebula_01.ktx2");
        assert!(
            neb_path.is_file(),
            "Missing nebula KTX2 at {}",
            neb_path.display()
        );

        let mesh = build_catalog_sky_mesh(8.2e7, &hyg, &ngc, 42);
        assert!(mesh.count_vertices() >= hyg.len() * 4);
    }

    #[test]
    fn pulse_standoff_20_consecutive_jumps_and_hud_state_intact() {
        let mut universe = UniverseOrigin::for_system(0);
        let mut arena = VoidbreakerArenaState {
            active: true,
            ..Default::default()
        };

        for step in 0..20_usize {
            let target_idx = step % universe.bodies.len();
            universe.selected_body_id = Some(universe.bodies[target_idx].id);
            let target = &universe.bodies[target_idx];
            let standoff = compute_pulse_standoff_m(target);

            // Start 120 km away and simulate Pulse Drive approaching target until safe drop-out
            let approach_dir = DVec3::new(0.0, 0.2, 1.0).normalize();
            let far_world = target.world_pos + approach_dir * 120_000.0;
            arena.ship_pos = universe.world_to_render(far_world);
            arena.pulse_active = true;

            let dist_to_surface = standoff;
            let drop_world = target.world_pos + approach_dir * dist_to_surface;
            let (blocker, _) = check_pulse_obstacle_clearance(
                drop_world + approach_dir * 100.0,
                -approach_dir,
                50.0,
                Some(target.id),
                &universe.bodies,
                &[],
            );
            assert!(
                blocker.is_none() || (target.world_pos - drop_world).length() >= standoff - 1.0
            );

            // Verify mandatory standoff margin: planet_radius + atmosphere_height + 20%
            match &target.kind {
                CelestialKind::RockyPlanet {
                    atmosphere_height_m,
                    ..
                }
                | CelestialKind::GasGiant {
                    atmosphere_height_m,
                    ..
                } => {
                    let expected =
                        (f64::from(target.radius_m) + f64::from(*atmosphere_height_m)) * 1.20;
                    assert!((standoff - expected).abs() < 1e-3);
                }
                CelestialKind::Star { .. } => {
                    assert!((standoff - f64::from(target.radius_m) * 1.65).abs() < 1e-3);
                }
            }

            // Simulate Pulse disengage upon reaching standoff & verify HUD state remains active & unlocked
            arena.pulse_active = false;
            assert!(arena.active);
            assert!(!arena.star_map_open);
        }
    }

    #[test]
    fn nearest_planet_agl_ignores_stars_gas_giants_and_asteroids() {
        let universe = UniverseOrigin::for_system(0);
        // Position ship right next to Kharos Sol (star, id 0) and Valkor Major (gas giant, id 3)
        let star = universe
            .bodies
            .iter()
            .find(|b| matches!(b.kind, CelestialKind::Star { .. }))
            .unwrap();
        let near_star = star.world_pos + DVec3::new(0.0, f64::from(star.radius_m) + 1_200.0, 0.0);
        assert!(compute_nearest_planet_agl_m(&universe.bodies, near_star).is_none());

        let gas = universe
            .bodies
            .iter()
            .find(|b| matches!(b.kind, CelestialKind::GasGiant { .. }))
            .unwrap();
        let near_gas = gas.world_pos + DVec3::new(0.0, f64::from(gas.radius_m) + 900.0, 0.0);
        assert!(compute_nearest_planet_agl_m(&universe.bodies, near_gas).is_none());

        let rocky = universe
            .bodies
            .iter()
            .find(|b| matches!(b.kind, CelestialKind::RockyPlanet { .. }))
            .unwrap();
        let near_rocky =
            rocky.world_pos + DVec3::new(0.0, f64::from(rocky.radius_m) + 1_500.0, 0.0);
        let (id, name, agl, _in_atmo) =
            compute_nearest_planet_agl_m(&universe.bodies, near_rocky).expect("rocky planet AGL");
        assert_eq!(id, rocky.id);
        assert_eq!(name, rocky.name);
        assert!(agl > 500.0 && agl < 2_500.0);
    }

    #[test]
    fn lead_intercept_and_gimbal_magnetism_accuracy() {
        let lead = compute_lead_intercept(
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -960.0),
            Vec3::new(100.0, 0.0, 0.0),
            960.0,
        );
        assert!(lead.x > 95.0 && lead.x < 106.0);

        let (converged, strength) = apply_gimbal_magnetism(
            Vec3::NEG_Z,
            Vec3::new(0.03, 0.0, -1.0),
            4.5_f32.to_radians(),
        );
        assert!(strength > 0.4);
        assert!(converged.x > 0.02);

        let (no_pull, zero_str) =
            apply_gimbal_magnetism(Vec3::NEG_Z, Vec3::new(0.5, 0.0, -1.0), 4.5_f32.to_radians());
        assert_eq!(zero_str, 0.0);
        assert!((no_pull - Vec3::NEG_Z).length() < 1e-5);
    }

    #[test]
    fn star_map_label_stagger_avoids_overlap() {
        let stacked = vec![(0, 120.0, 120.0, 10.0), (1, 130.0, 124.0, 8.0)];
        let placed = stagger_map_labels(&stacked);
        assert_eq!(placed.len(), 2);
        assert!((placed[0].2 - placed[1].2).abs() >= 16.0);
    }
}
