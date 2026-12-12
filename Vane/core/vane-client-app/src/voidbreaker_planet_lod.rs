//! Seamless No-Man's-Sky-style Space-to-Planet Cube-Sphere Quadtree LOD,
//! displaced clouded orbital planets, atmospheric sky transitions, ringed gas
//! giants, and blazing star illumination for *Vane: Voidbreaker*.

use std::collections::{HashMap, HashSet};

use bevy::asset::RenderAssetUsages;
use bevy::camera::visibility::RenderLayers;
use bevy::ecs::system::SystemParam;
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use vane_physics::{VANE_GRID_CELL_EDGE_F64, VaneBigPosition, VaneCellCoord, VanePhysicsWorld};
use vane_planet::{
    CubeFace, PhysicsPatchConfig, PlanetBiome, PlanetTerrainSpec, PlanetaryPhysicsPatchStreamer,
    QuadNode, QuadtreeLodConfig, eval_surface_height_m, face_uv_to_dir, hash3_u32,
    select_lod_patches,
};

use crate::voidbreaker_play::{VoidbreakerArenaState, VoidbreakerCamera, VoidbreakerPlayerShip};
use crate::voidbreaker_sector::VoidbreakerSectorState;
use crate::voidbreaker_universe::{
    CelestialBodySpec, CelestialKind, CelestialRootEntity, FAR_RENDER_LAYER_IDX, FAR_UNIT_M,
    FarCelestialProxy, NEAR_FAR_HANDOFF_M, NEAR_RENDER_LAYER_IDX, PlanetAtmosphereHalo,
    PlanetCloudShell, RotatingCosmeticShell, UniverseOrigin, VoidbreakerEntity,
    ensure_asteroid_assets, spawn_belt_asteroids,
};

const PATCH_GRID_RES: u32 = 17;
const SKIRT_DROP_M: f32 = 42.0;
const MAX_CHUNKS_PER_FRAME: usize = 6;
const LOD_ENTER_AGL_M: f32 = 5_800.0;
const LOD_EXIT_AGL_M: f32 = 6_600.0;

/// Directional sunlight updated continuously from the system's active star toward the player.
#[derive(Component)]
pub struct VoidbreakerSunLight;

/// Marker for the low-res orbital terrain sphere belonging to a rocky planet.
#[derive(Component)]
pub struct OrbitalPlanetMesh(pub usize);

/// Marker for a streamed high-res Cube-Sphere LOD surface terrain chunk.
#[derive(Component)]
pub struct PlanetLodChunk {
    /// Owning rocky planet `CelestialBodySpec::id`.
    pub planet_id: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PatchKey {
    planet_id: usize,
    face: u8,
    depth: u8,
    qx: u32,
    qy: u32,
}

#[derive(Debug, Clone)]
struct RockyPlanetRenderEntry {
    root_entity: Entity,
    orbital_mesh_entity: Entity,
    terrain: PlanetTerrainSpec,
}

/// Manages active Cube-Sphere LOD terrain chunks, orbital sphere swapping, and procedural space textures.
#[derive(Resource, Default)]
pub struct PlanetLodManager {
    rocky_planets: HashMap<usize, RockyPlanetRenderEntry>,
    active_chunks: HashMap<PatchKey, Entity>,
    active_lod_planet: Option<usize>,
    last_physics_planet: Option<usize>,
    cloud_texture: Option<Handle<Image>>,
    ring_texture: Option<Handle<Image>>,
    shared_terrain_mat: Option<Handle<StandardMaterial>>,
}

impl PlanetLodManager {
    /// Clears cached handles and chunk maps when despawning or hyperjumping to a new star system.
    pub fn reset_for_system(&mut self) {
        self.rocky_planets.clear();
        self.active_chunks.clear();
        self.active_lod_planet = None;
        self.last_physics_planet = None;
    }
}

/// Registers Planet LOD resources. Updates are orchestrated inside [`crate::voidbreaker_play::VaneVoidbreakerPlayPlugin`].
pub struct VanePlanetLodPlugin;

impl Plugin for VanePlanetLodPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UniverseOrigin>();
        app.init_resource::<PlanetLodManager>();
    }
}

/// Spawns the active system's star, rocky worlds, cloud layers, atmosphere halos,
/// ocean shells, ringed gas giants, and orbital asteroid belts.
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "Spawns complete star system (blazing star, rocky planets with clouds/atmosphere/oceans, ringed gas giants, asteroid belts)"
)]
pub fn spawn_star_system_celestials(
    commands: &mut Commands,
    universe: &mut UniverseOrigin,
    lod: &mut PlanetLodManager,
    sector: &mut VoidbreakerSectorState,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    images: &mut Assets<Image>,
) {
    lod.reset_for_system();
    ensure_asteroid_assets(universe, meshes, materials);

    let cloud_tex = lod
        .cloud_texture
        .get_or_insert_with(|| images.add(build_cloud_deck_image(universe.system_seed ^ 0xC10D)))
        .clone();
    let ring_tex = lod
        .ring_texture
        .get_or_insert_with(|| {
            images.add(build_planetary_ring_image(universe.system_seed ^ 0x4196))
        })
        .clone();
    let terrain_mat = lod
        .shared_terrain_mat
        .get_or_insert_with(|| {
            materials.add(StandardMaterial {
                base_color: Color::WHITE,
                perceptual_roughness: 0.88,
                metallic: 0.04,
                ..default()
            })
        })
        .clone();

    let star_light_rgb = universe
        .star()
        .and_then(|s| match s.kind {
            CelestialKind::Star { spectral } => Some(spectral.light_rgb()),
            _ => None,
        })
        .unwrap_or([1.0, 0.94, 0.85]);

    let far_layer = RenderLayers::layer(FAR_RENDER_LAYER_IDX);
    let near_layer = RenderLayers::layer(NEAR_RENDER_LAYER_IDX);
    let both_layers = RenderLayers::from_layers(&[NEAR_RENDER_LAYER_IDX, FAR_RENDER_LAYER_IDX]);
    let cam_origin_world = universe.render_origin();

    // Primary dynamic directional sunlight oriented from the active system's star across both Near & Far frustums.
    commands.spawn((
        VoidbreakerEntity,
        VoidbreakerSunLight,
        both_layers,
        DirectionalLight {
            color: Color::srgb(star_light_rgb[0], star_light_rgb[1], star_light_rgb[2]),
            illuminance: 24_000.0,
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -0.35, -0.45, 0.0)),
    ));

    // Ambient cosmic fill so planet night-sides remain readable starlit silhouettes.
    commands.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.42, 0.56, 0.82),
        brightness: 420.0,
        affects_lightmapped_meshes: true,
    });

    for body in &universe.bodies {
        let render_pos = universe.world_to_render(body.world_pos);
        let far_pos = ((body.world_pos - cam_origin_world) / FAR_UNIT_M).as_vec3();
        let inv_far = (1.0 / FAR_UNIT_M) as f32;

        match &body.kind {
            CelestialKind::Star { spectral } => {
                let [er, eg, eb] = spectral.hdr_core_rgb();
                let [lr, lg, lb] = spectral.light_rgb();
                let far_r = body.radius_m * inv_far;
                let photosphere = meshes.add(Sphere::new(far_r).mesh().uv(48, 36));
                let corona_mesh = meshes.add(Sphere::new(far_r * 1.38).mesh().uv(36, 24));
                let photosphere_mat = materials.add(StandardMaterial {
                    base_color: Color::srgb(lr, lg, lb),
                    emissive: LinearRgba::rgb(er * 1.4, eg * 1.4, eb * 1.4),
                    unlit: true,
                    ..default()
                });
                let corona_mat = materials.add(StandardMaterial {
                    base_color: Color::srgba(lr, lg, lb, 0.28),
                    emissive: LinearRgba::rgb(er * 0.55, eg * 0.55, eb * 0.55),
                    alpha_mode: AlphaMode::Add,
                    cull_mode: None,
                    unlit: true,
                    ..default()
                });

                commands
                    .spawn((
                        VoidbreakerEntity,
                        FarCelestialProxy(body.id),
                        far_layer.clone(),
                        Transform::from_translation(far_pos),
                        Visibility::Visible,
                    ))
                    .with_children(|parent| {
                        parent.spawn((
                            far_layer.clone(),
                            Mesh3d(photosphere),
                            MeshMaterial3d(photosphere_mat),
                            Transform::IDENTITY,
                        ));
                        parent.spawn((
                            far_layer.clone(),
                            RotatingCosmeticShell {
                                axis: Vec3::new(0.15, 1.0, 0.08).normalize(),
                                rate: 0.018,
                            },
                            Mesh3d(corona_mesh),
                            MeshMaterial3d(corona_mat),
                            Transform::IDENTITY,
                        ));
                    });
            }
            CelestialKind::RockyPlanet {
                terrain,
                has_ocean,
                sky_day_rgb,
                atmosphere_height_m,
                cloud_opacity,
            } => {
                let orbital_mesh = meshes.add(build_orbital_planet_mesh(terrain, 24));
                let inner_cloud_mesh = meshes.add(
                    Sphere::new(body.radius_m + atmosphere_height_m * 0.36)
                        .mesh()
                        .uv(48, 32),
                );
                let outer_cloud_mesh = meshes.add(
                    Sphere::new(body.radius_m + atmosphere_height_m * 0.56)
                        .mesh()
                        .uv(44, 28),
                );
                let halo_mesh = meshes.add(
                    Sphere::new(body.radius_m + *atmosphere_height_m)
                        .mesh()
                        .uv(40, 28),
                );

                let cloud_tint = cloud_tint_for_biome(terrain.biome);
                let inner_cloud_mat = materials.add(StandardMaterial {
                    base_color: Color::srgba(
                        cloud_tint[0],
                        cloud_tint[1],
                        cloud_tint[2],
                        *cloud_opacity,
                    ),
                    base_color_texture: Some(cloud_tex.clone()),
                    alpha_mode: AlphaMode::Blend,
                    perceptual_roughness: 0.92,
                    cull_mode: None,
                    ..default()
                });
                let outer_cloud_mat = materials.add(StandardMaterial {
                    base_color: Color::srgba(
                        cloud_tint[0],
                        cloud_tint[1],
                        cloud_tint[2],
                        (*cloud_opacity * 0.52).clamp(0.15, 0.55),
                    ),
                    base_color_texture: Some(cloud_tex.clone()),
                    alpha_mode: AlphaMode::Blend,
                    perceptual_roughness: 0.94,
                    cull_mode: None,
                    ..default()
                });
                let halo_mat = materials.add(StandardMaterial {
                    base_color: Color::srgba(sky_day_rgb[0], sky_day_rgb[1], sky_day_rgb[2], 0.14),
                    emissive: LinearRgba::rgb(
                        sky_day_rgb[0] * 0.28,
                        sky_day_rgb[1] * 0.30,
                        sky_day_rgb[2] * 0.34,
                    ),
                    alpha_mode: AlphaMode::Blend,
                    cull_mode: None,
                    unlit: true,
                    ..default()
                });

                let near_initial_vis =
                    if (body.world_pos - cam_origin_world).length() < NEAR_FAR_HANDOFF_M {
                        Visibility::Visible
                    } else {
                        Visibility::Hidden
                    };
                let far_initial_vis = if matches!(near_initial_vis, Visibility::Hidden) {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                };

                // Far-frustum rocky planet proxy (renders when > 55 km away across AU distances)
                let far_planet_mesh =
                    meshes.add(Sphere::new(body.radius_m * inv_far).mesh().uv(24, 16));
                let far_planet_mat = materials.add(StandardMaterial {
                    base_color: Color::srgb(
                        (sky_day_rgb[0] * 0.7 + 0.22).min(1.0),
                        (sky_day_rgb[1] * 0.7 + 0.22).min(1.0),
                        (sky_day_rgb[2] * 0.7 + 0.22).min(1.0),
                    ),
                    emissive: LinearRgba::rgb(
                        sky_day_rgb[0] * 0.12,
                        sky_day_rgb[1] * 0.12,
                        sky_day_rgb[2] * 0.14,
                    ),
                    perceptual_roughness: 0.85,
                    ..default()
                });
                commands.spawn((
                    VoidbreakerEntity,
                    FarCelestialProxy(body.id),
                    far_layer.clone(),
                    Mesh3d(far_planet_mesh),
                    MeshMaterial3d(far_planet_mat),
                    Transform::from_translation(far_pos),
                    far_initial_vis,
                ));

                let root_entity = commands
                    .spawn((
                        VoidbreakerEntity,
                        CelestialRootEntity(body.id),
                        near_layer.clone(),
                        Transform::from_translation(render_pos),
                        near_initial_vis,
                    ))
                    .id();

                let orbital_mesh_entity = commands
                    .spawn((
                        OrbitalPlanetMesh(body.id),
                        ChildOf(root_entity),
                        near_layer.clone(),
                        Mesh3d(orbital_mesh),
                        MeshMaterial3d(terrain_mat.clone()),
                        Transform::IDENTITY,
                        Visibility::Visible,
                    ))
                    .id();

                if *has_ocean {
                    let ocean_mesh = meshes.add(Sphere::new(body.radius_m - 6.0).mesh().uv(56, 36));
                    let ocean_mat = materials.add(StandardMaterial {
                        base_color: Color::srgba(0.06, 0.27, 0.46, 0.92),
                        metallic: 0.22,
                        perceptual_roughness: 0.14,
                        reflectance: 0.72,
                        ..default()
                    });
                    commands.spawn((
                        ChildOf(root_entity),
                        near_layer.clone(),
                        Mesh3d(ocean_mesh),
                        MeshMaterial3d(ocean_mat),
                        Transform::IDENTITY,
                    ));
                }

                // Dual drifting cloud shells for orbital volumetric depth parallax
                commands.spawn((
                    ChildOf(root_entity),
                    near_layer.clone(),
                    PlanetCloudShell {
                        body_id: body.id,
                        material: inner_cloud_mat.clone(),
                        base_alpha: *cloud_opacity,
                        tint_rgb: cloud_tint,
                    },
                    RotatingCosmeticShell {
                        axis: Vec3::new(0.08, 1.0, 0.04).normalize(),
                        rate: 0.011,
                    },
                    Mesh3d(inner_cloud_mesh),
                    MeshMaterial3d(inner_cloud_mat),
                    Transform::IDENTITY,
                ));
                commands.spawn((
                    ChildOf(root_entity),
                    near_layer.clone(),
                    PlanetCloudShell {
                        body_id: body.id,
                        material: outer_cloud_mat.clone(),
                        base_alpha: (*cloud_opacity * 0.52).clamp(0.15, 0.55),
                        tint_rgb: cloud_tint,
                    },
                    RotatingCosmeticShell {
                        axis: Vec3::new(-0.06, 1.0, 0.07).normalize(),
                        rate: -0.007,
                    },
                    Mesh3d(outer_cloud_mesh),
                    MeshMaterial3d(outer_cloud_mat),
                    Transform::from_rotation(Quat::from_rotation_y(1.4)),
                ));

                // Outer atmospheric scatter rim
                commands.spawn((
                    ChildOf(root_entity),
                    near_layer.clone(),
                    PlanetAtmosphereHalo {
                        body_id: body.id,
                        material: halo_mat.clone(),
                        halo_rgb: *sky_day_rgb,
                    },
                    Mesh3d(halo_mesh),
                    MeshMaterial3d(halo_mat),
                    Transform::IDENTITY,
                ));

                lod.rocky_planets.insert(
                    body.id,
                    RockyPlanetRenderEntry {
                        root_entity,
                        orbital_mesh_entity,
                        terrain: *terrain,
                    },
                );
            }
            CelestialKind::GasGiant {
                primary_rgb,
                band_rgb,
                halo_rgb,
                has_rings,
                ring_tilt_rad,
                atmosphere_height_m,
            } => {
                let gas_tex = images.add(build_gas_giant_image(
                    *primary_rgb,
                    *band_rgb,
                    universe.system_seed ^ (body.id as u64 * 911),
                ));
                let far_gas_r = body.radius_m * inv_far;
                let far_atmo_h = *atmosphere_height_m * inv_far;
                let gas_mesh = meshes.add(Sphere::new(far_gas_r).mesh().uv(64, 48));
                let halo_mesh = meshes.add(Sphere::new(far_gas_r + far_atmo_h).mesh().uv(48, 32));
                let gas_mat = materials.add(StandardMaterial {
                    base_color: Color::WHITE,
                    base_color_texture: Some(gas_tex),
                    perceptual_roughness: 0.72,
                    metallic: 0.02,
                    ..default()
                });
                let halo_mat = materials.add(StandardMaterial {
                    base_color: Color::srgba(halo_rgb[0], halo_rgb[1], halo_rgb[2], 0.16),
                    emissive: LinearRgba::rgb(
                        halo_rgb[0] * 0.22,
                        halo_rgb[1] * 0.22,
                        halo_rgb[2] * 0.24,
                    ),
                    alpha_mode: AlphaMode::Blend,
                    cull_mode: None,
                    unlit: true,
                    ..default()
                });

                let root = commands
                    .spawn((
                        VoidbreakerEntity,
                        FarCelestialProxy(body.id),
                        far_layer.clone(),
                        Transform::from_translation(far_pos),
                        Visibility::Visible,
                    ))
                    .id();

                commands.spawn((
                    ChildOf(root),
                    far_layer.clone(),
                    RotatingCosmeticShell {
                        axis: Vec3::new(0.05, 1.0, 0.02).normalize(),
                        rate: 0.008,
                    },
                    Mesh3d(gas_mesh),
                    MeshMaterial3d(gas_mat),
                    Transform::IDENTITY,
                ));

                commands.spawn((
                    ChildOf(root),
                    far_layer.clone(),
                    PlanetAtmosphereHalo {
                        body_id: body.id,
                        material: halo_mat.clone(),
                        halo_rgb: *halo_rgb,
                    },
                    Mesh3d(halo_mesh),
                    MeshMaterial3d(halo_mat),
                    Transform::IDENTITY,
                ));

                if *has_rings {
                    let ring_mesh = meshes.add(build_gas_giant_ring_mesh(
                        far_gas_r * 1.38,
                        far_gas_r * 2.24,
                        96,
                    ));
                    let ring_mat = materials.add(StandardMaterial {
                        base_color: Color::srgba(
                            (primary_rgb[0] + 0.28).min(1.0),
                            (primary_rgb[1] + 0.24).min(1.0),
                            (primary_rgb[2] + 0.20).min(1.0),
                            0.84,
                        ),
                        base_color_texture: Some(ring_tex.clone()),
                        alpha_mode: AlphaMode::Blend,
                        perceptual_roughness: 0.65,
                        cull_mode: None,
                        ..default()
                    });
                    commands.spawn((
                        ChildOf(root),
                        far_layer.clone(),
                        Mesh3d(ring_mesh),
                        MeshMaterial3d(ring_mat),
                        Transform::from_rotation(Quat::from_euler(
                            EulerRot::XZY,
                            *ring_tilt_rad,
                            0.2,
                            0.18,
                        )),
                    ));
                }
            }
        }
    }

    // Seed initial planetary sector spec from hero rocky planet.
    if let Some(first_rocky) = universe
        .bodies
        .iter()
        .find(|b| matches!(b.kind, CelestialKind::RockyPlanet { .. }))
        && let CelestialKind::RockyPlanet { terrain, .. } = &first_rocky.kind
    {
        sector.planet_spec = *terrain;
        let center_render = universe.world_to_render(first_rocky.world_pos).as_dvec3();
        sector.gravity_well.center = VaneBigPosition::from_anchor_offset(
            VaneCellCoord::ZERO,
            center_render,
            VANE_GRID_CELL_EDGE_F64,
        );
        sector.patch_streamer = PlanetaryPhysicsPatchStreamer::new(
            *terrain,
            center_render,
            PhysicsPatchConfig::default(),
        );
    }

    spawn_belt_asteroids(commands, universe);
}

/// Samples exact surface elevation above the active rocky planet's ocean/radius floor.
#[must_use]
pub fn sample_body_surface_radius_m(body: &CelestialBodySpec, unit_dir: Vec3) -> f32 {
    match &body.kind {
        CelestialKind::RockyPlanet {
            terrain, has_ocean, ..
        } => {
            let relief = eval_surface_height_m(terrain, unit_dir);
            let surface = terrain.radius_m + relief;
            if *has_ocean {
                surface.max(terrain.radius_m - 4.0)
            } else {
                surface
            }
        }
        _ => body.radius_m,
    }
}

/// Bundled queries for planetary LOD, Near/Far handoff, and atmospheric modulation (`<= 16` Bevy params).
#[derive(SystemParam)]
#[expect(
    clippy::struct_field_names,
    reason = "Bevy SystemParam queries follow consistent *_q suffix"
)]
pub struct LodUpdateQueries<'w, 's> {
    cam_q: Query<
        'w,
        's,
        &'static Transform,
        (
            With<VoidbreakerCamera>,
            Without<VoidbreakerPlayerShip>,
            Without<FarCelestialProxy>,
            Without<CelestialRootEntity>,
        ),
    >,
    sun_q: Query<
        'w,
        's,
        &'static mut Transform,
        (
            With<VoidbreakerSunLight>,
            Without<VoidbreakerCamera>,
            Without<VoidbreakerPlayerShip>,
            Without<RotatingCosmeticShell>,
            Without<FarCelestialProxy>,
            Without<CelestialRootEntity>,
        ),
    >,
    shells_q: Query<
        'w,
        's,
        (&'static RotatingCosmeticShell, &'static mut Transform),
        (
            Without<VoidbreakerCamera>,
            Without<VoidbreakerPlayerShip>,
            Without<VoidbreakerSunLight>,
            Without<FarCelestialProxy>,
            Without<CelestialRootEntity>,
        ),
    >,
    far_proxy_q: Query<
        'w,
        's,
        (
            &'static FarCelestialProxy,
            &'static mut Transform,
            &'static mut Visibility,
        ),
        (
            Without<CelestialRootEntity>,
            Without<OrbitalPlanetMesh>,
            Without<VoidbreakerCamera>,
            Without<VoidbreakerPlayerShip>,
            Without<VoidbreakerSunLight>,
            Without<RotatingCosmeticShell>,
        ),
    >,
    near_root_q: Query<
        'w,
        's,
        (
            &'static CelestialRootEntity,
            &'static mut Transform,
            &'static mut Visibility,
        ),
        (
            Without<FarCelestialProxy>,
            Without<OrbitalPlanetMesh>,
            Without<VoidbreakerCamera>,
            Without<VoidbreakerPlayerShip>,
            Without<VoidbreakerSunLight>,
            Without<RotatingCosmeticShell>,
        ),
    >,
    cloud_q: Query<'w, 's, &'static PlanetCloudShell>,
    halo_q: Query<'w, 's, &'static PlanetAtmosphereHalo>,
    vis_q: Query<
        'w,
        's,
        &'static mut Visibility,
        (
            With<OrbitalPlanetMesh>,
            Without<FarCelestialProxy>,
            Without<CelestialRootEntity>,
        ),
    >,
}

/// Updates directional sunlight, Near/Far frustum proxy handoffs, cloud/halo entry transparency,
/// sky clear color, Cube-Sphere Quadtree LOD chunks, and `oxijolt` patch streaming every frame.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Coordinates planetary sky blending, Quadtree LOD streaming (max 6 chunks/frame), and oxijolt physics patches"
)]
pub fn update_planet_lod_and_atmosphere(
    mut commands: Commands,
    time: Res<Time>,
    arena: Res<VoidbreakerArenaState>,
    mut universe: ResMut<UniverseOrigin>,
    mut lod: ResMut<PlanetLodManager>,
    mut sector: ResMut<VoidbreakerSectorState>,
    mut physics: ResMut<VanePhysicsWorld>,
    mut clear_color: ResMut<ClearColor>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut q: LodUpdateQueries,
) {
    if !arena.active {
        return;
    }
    let dt = time.delta_secs().min(0.05);

    // 1. Rotate clouds & solar corona smoothly
    for (shell, mut tf) in &mut q.shells_q {
        tf.rotate(Quat::from_axis_angle(shell.axis, shell.rate * dt));
    }

    let cam_render_pos = q.cam_q.single().map_or(arena.ship_pos, |t| t.translation);
    let cam_world_pos = universe.render_to_world(cam_render_pos);

    // 2. Position Far-Frustum Celestial Proxies & hand off Near Rocky Planets inside 55 km
    for (proxy, mut p_tf, mut p_vis) in &mut q.far_proxy_q {
        if let Some(body) = universe.bodies.get(proxy.0) {
            let rel = body.world_pos - cam_world_pos;
            p_tf.translation = (rel / FAR_UNIT_M).as_vec3();
            let in_near_band = matches!(body.kind, CelestialKind::RockyPlanet { .. })
                && rel.length() < NEAR_FAR_HANDOFF_M;
            *p_vis = if in_near_band {
                Visibility::Hidden
            } else {
                Visibility::Visible
            };
        }
    }
    for (near_id, mut r_tf, mut r_vis) in &mut q.near_root_q {
        if let Some(body) = universe.bodies.get(near_id.0) {
            let rel = body.world_pos - cam_world_pos;
            let visible = rel.length() < NEAR_FAR_HANDOFF_M;
            *r_vis = if visible {
                r_tf.translation = universe.world_to_render(body.world_pos);
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
        }
    }

    // 3. Point system DirectionalLight from real Star toward camera/ship
    if let Some(star_world) = universe.star().map(|s| s.world_pos)
        && let Ok(mut sun_tf) = q.sun_q.single_mut()
    {
        let light_dir = (cam_world_pos - star_world).normalize_or_zero().as_vec3();
        if light_dir.length_squared() > 1e-4 {
            sun_tf.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, light_dir);
        }
    }

    // 4. Find nearest planet (rocky or gas giant) for atmosphere & sky blending
    let mut nearest_rocky_id: Option<usize> = None;
    let mut nearest_rocky_agl = f32::MAX;
    let mut nearest_atmo_t = 0.0_f32;
    let mut nearest_sky_rgb = [0.012_f32, 0.016_f32, 0.028_f32];
    let mut nearest_entry_id: Option<usize> = None;

    let star_world_opt = universe.star().map(|s| s.world_pos);
    for body in &universe.bodies {
        let delta = cam_world_pos - body.world_pos;
        let center_dist = delta.length() as f32;
        let unit_dir = if center_dist > 1e-3 {
            (delta / f64::from(center_dist)).as_vec3()
        } else {
            Vec3::Y
        };
        let agl = center_dist - body.radius_m;

        match &body.kind {
            CelestialKind::RockyPlanet {
                sky_day_rgb,
                atmosphere_height_m,
                ..
            } => {
                if agl < nearest_rocky_agl {
                    nearest_rocky_agl = agl;
                    nearest_rocky_id = Some(body.id);
                }
                if agl < *atmosphere_height_m {
                    let raw_t = (1.0 - (agl / *atmosphere_height_m).clamp(0.0, 1.0)).powf(1.35);
                    let sun_dot = star_world_opt.map_or(0.65, |sw| {
                        let to_star = (sw - body.world_pos).normalize_or_zero().as_vec3();
                        (unit_dir.dot(to_star) * 0.5 + 0.5).clamp(0.18, 1.0)
                    });
                    if raw_t > nearest_atmo_t {
                        nearest_atmo_t = raw_t;
                        nearest_sky_rgb = [
                            sky_day_rgb[0] * sun_dot,
                            sky_day_rgb[1] * sun_dot,
                            sky_day_rgb[2] * sun_dot,
                        ];
                        nearest_entry_id = Some(body.id);
                    }
                }
            }
            CelestialKind::GasGiant {
                halo_rgb,
                atmosphere_height_m,
                ..
            } => {
                if agl < *atmosphere_height_m {
                    let raw_t = (1.0 - (agl / *atmosphere_height_m).clamp(0.0, 1.0)).powf(1.4);
                    if raw_t > nearest_atmo_t {
                        nearest_atmo_t = raw_t;
                        nearest_sky_rgb = *halo_rgb;
                        nearest_entry_id = Some(body.id);
                    }
                }
            }
            CelestialKind::Star { spectral } => {
                let corona_h = body.radius_m * 0.65;
                if agl < corona_h {
                    let raw_t = (1.0 - (agl / corona_h).clamp(0.0, 1.0)).powf(1.5);
                    if raw_t > nearest_atmo_t {
                        nearest_atmo_t = raw_t * 0.72;
                        nearest_sky_rgb = spectral.light_rgb();
                        nearest_entry_id = Some(body.id);
                    }
                }
            }
        }
    }

    universe.active_planet_id = if nearest_rocky_agl < LOD_EXIT_AGL_M * 1.8 {
        nearest_rocky_id
    } else {
        None
    };

    // Smooth space -> planet atmosphere sky transition
    let space_bg = [0.010_f32, 0.014_f32, 0.024_f32];
    clear_color.0 = Color::srgb(
        space_bg[0] + (nearest_sky_rgb[0] - space_bg[0]) * nearest_atmo_t,
        space_bg[1] + (nearest_sky_rgb[1] - space_bg[1]) * nearest_atmo_t,
        space_bg[2] + (nearest_sky_rgb[2] - space_bg[2]) * nearest_atmo_t,
    );

    // 5. Modulate Cloud Shells & Atmospheric Halos dynamically when camera plunges through clouds
    for cloud in &q.cloud_q {
        if let Some(mut mat) = materials.get_mut(&cloud.material) {
            let fade = if nearest_entry_id == Some(cloud.body_id) {
                (1.0 - nearest_atmo_t * 1.45).clamp(0.05, 1.0)
            } else {
                1.0
            };
            mat.base_color = Color::srgba(
                cloud.tint_rgb[0],
                cloud.tint_rgb[1],
                cloud.tint_rgb[2],
                cloud.base_alpha * fade,
            );
        }
    }
    for halo in &q.halo_q {
        if let Some(mut mat) = materials.get_mut(&halo.material) {
            let fade = if nearest_entry_id == Some(halo.body_id) {
                (1.0 - nearest_atmo_t * 1.25).clamp(0.04, 1.0)
            } else {
                1.0
            };
            mat.base_color = Color::srgba(
                halo.halo_rgb[0],
                halo.halo_rgb[1],
                halo.halo_rgb[2],
                0.16 * fade,
            );
        }
    }

    // 6. Seamless Cube-Sphere Quadtree LOD Streaming for Nearest Rocky Planet
    let want_lod_planet = if let Some(pid) = nearest_rocky_id {
        if lod.active_lod_planet == Some(pid) {
            (nearest_rocky_agl < LOD_EXIT_AGL_M).then_some(pid)
        } else {
            (nearest_rocky_agl < LOD_ENTER_AGL_M).then_some(pid)
        }
    } else {
        None
    };

    if lod.active_lod_planet != want_lod_planet {
        for (_, ent) in lod.active_chunks.drain() {
            commands.entity(ent).despawn();
        }
        for entry in lod.rocky_planets.values() {
            if let Ok(mut vis) = q.vis_q.get_mut(entry.orbital_mesh_entity) {
                *vis = Visibility::Visible;
            }
        }
        lod.active_lod_planet = want_lod_planet;
    }

    let Some(pid) = want_lod_planet else {
        sector.sector_active = false;
        lod.last_physics_planet = None;
        return;
    };

    let Some(entry) = lod.rocky_planets.get(&pid).cloned() else {
        return;
    };
    let Some(body_spec) = universe.bodies.iter().find(|b| b.id == pid).cloned() else {
        return;
    };

    let cam_local = cam_world_pos - body_spec.world_pos;
    let config = QuadtreeLodConfig {
        max_depth: if nearest_rocky_agl < 1_600.0 { 6 } else { 5 },
        split_ratio: 0.44,
        patch_grid_res: PATCH_GRID_RES,
    };
    let desired_nodes = select_lod_patches(&entry.terrain, cam_local, config);

    let mut desired_map: HashMap<PatchKey, QuadNode> = HashMap::with_capacity(desired_nodes.len());
    for node in desired_nodes {
        let scale = f32::from(1_u16 << node.depth.min(12));
        let key = PatchKey {
            planet_id: pid,
            face: node.face as u8,
            depth: node.depth,
            qx: (node.uv_min.x * scale).round() as u32,
            qy: (node.uv_min.y * scale).round() as u32,
        };
        desired_map.insert(key, node);
    }

    let desired_keys: HashSet<PatchKey> = desired_map.keys().copied().collect();
    let stale_keys: Vec<PatchKey> = lod
        .active_chunks
        .keys()
        .copied()
        .filter(|k| !desired_keys.contains(k))
        .collect();
    for key in stale_keys {
        if let Some(ent) = lod.active_chunks.remove(&key) {
            commands.entity(ent).despawn();
        }
    }

    let terrain_mat = lod
        .shared_terrain_mat
        .clone()
        .unwrap_or_else(|| materials.add(StandardMaterial::default()));

    let mut missing: Vec<(PatchKey, QuadNode, f32)> = desired_map
        .into_iter()
        .filter(|(k, _)| !lod.active_chunks.contains_key(k))
        .map(|(k, n)| {
            let patch_center = n.center_dir * entry.terrain.radius_m;
            let d2 = patch_center.distance_squared(cam_local.as_vec3());
            (k, n, d2)
        })
        .collect();
    missing.sort_by(|a, b| a.2.total_cmp(&b.2));

    let near_layer = RenderLayers::layer(NEAR_RENDER_LAYER_IDX);
    for (key, node, _) in missing.into_iter().take(MAX_CHUNKS_PER_FRAME) {
        let mesh = meshes.add(build_lod_patch_mesh(&entry.terrain, &node, PATCH_GRID_RES));
        let ent = commands
            .spawn((
                PlanetLodChunk { planet_id: pid },
                ChildOf(entry.root_entity),
                near_layer.clone(),
                Mesh3d(mesh),
                MeshMaterial3d(terrain_mat.clone()),
                Transform::IDENTITY,
            ))
            .id();
        lod.active_chunks.insert(key, ent);
    }

    if let Ok(mut orbital_vis) = q.vis_q.get_mut(entry.orbital_mesh_entity) {
        let hide_orbital = lod.active_chunks.len() >= 18 || nearest_rocky_agl < 3_000.0;
        *orbital_vis = if hide_orbital {
            Visibility::Hidden
        } else {
            Visibility::Visible
        };
    }

    let planet_render = universe.world_to_render(body_spec.world_pos).as_dvec3();
    sector.sector_active = nearest_rocky_agl < 3_200.0;
    if sector.sector_active {
        sector.planet_spec = entry.terrain;
        sector.gravity_well.center = VaneBigPosition::from_anchor_offset(
            VaneCellCoord::new(
                universe.origin_cell[0],
                universe.origin_cell[1],
                universe.origin_cell[2],
            ),
            planet_render,
            VANE_GRID_CELL_EDGE_F64,
        );
        if lod.last_physics_planet == Some(pid) {
            let _ = sector
                .patch_streamer
                .update_for_observer(arena.ship_pos.as_dvec3(), &mut physics);
        } else {
            sector.patch_streamer = PlanetaryPhysicsPatchStreamer::new(
                entry.terrain,
                planet_render,
                PhysicsPatchConfig::default(),
            );
            lod.last_physics_planet = Some(pid);
        }
    }
}

fn cloud_tint_for_biome(biome: PlanetBiome) -> [f32; 3] {
    match biome {
        PlanetBiome::AridCanyon => [0.95, 0.87, 0.78],
        PlanetBiome::OceanicArchipelago => [0.96, 0.98, 1.0],
        PlanetBiome::VolcanicBasalt => [0.68, 0.56, 0.54],
        PlanetBiome::IceMoon => [0.88, 0.96, 1.0],
    }
}

fn biome_vertex_color(
    biome: PlanetBiome,
    height_m: f32,
    amplitude_m: f32,
    normal: Vec3,
    up: Vec3,
) -> [f32; 4] {
    let slope = (1.0 - normal.dot(up).clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let rel = (height_m / amplitude_m.max(1.0)).clamp(-1.0, 1.4);
    let [r, g, b] = match biome {
        PlanetBiome::AridCanyon => {
            if slope > 0.34 {
                [0.44, 0.24, 0.16]
            } else if rel > 0.35 {
                [0.72, 0.42, 0.25]
            } else if rel > -0.15 {
                [0.62, 0.35, 0.20]
            } else {
                [0.34, 0.20, 0.14]
            }
        }
        PlanetBiome::OceanicArchipelago => {
            if rel < 0.04 {
                [0.82, 0.76, 0.56]
            } else if rel < 0.36 && slope < 0.35 {
                [0.24, 0.54, 0.28]
            } else if rel > 0.72 {
                [0.72, 0.74, 0.78]
            } else {
                [0.36, 0.39, 0.34]
            }
        }
        PlanetBiome::VolcanicBasalt => {
            if rel < -0.22 {
                [0.92, 0.26, 0.08]
            } else if slope > 0.30 {
                [0.18, 0.17, 0.19]
            } else {
                [0.26, 0.23, 0.24]
            }
        }
        PlanetBiome::IceMoon => {
            if slope > 0.36 {
                [0.52, 0.66, 0.78]
            } else if rel > 0.42 {
                [0.92, 0.96, 1.0]
            } else {
                [0.74, 0.85, 0.94]
            }
        }
    };
    [r, g, b, 1.0]
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Face grid resolution is small (24)"
)]
fn build_orbital_planet_mesh(terrain: &PlanetTerrainSpec, res: u32) -> Mesh {
    let side = res + 1;
    let total_verts = (side * side * 6) as usize;
    let mut positions = Vec::with_capacity(total_verts);
    let mut normals = Vec::with_capacity(total_verts);
    let mut colors = Vec::with_capacity(total_verts);
    let mut indices = Vec::with_capacity((res * res * 6 * 6) as usize);

    for face in CubeFace::ALL {
        let base_idx = positions.len() as u32;
        for iy in 0..side {
            let v_coord = (iy as f32) / (res as f32);
            for ix in 0..side {
                let u_coord = (ix as f32) / (res as f32);
                let dir = face_uv_to_dir(face, Vec2::new(u_coord, v_coord));
                let height_m = eval_surface_height_m(terrain, dir);
                let radial_m = terrain.radius_m + height_m;
                positions.push((dir * radial_m).to_array());

                // Central finite difference for crisp orbital ridge shading
                let eps = 0.008;
                let dir_right = face_uv_to_dir(face, Vec2::new((u_coord + eps).min(1.0), v_coord));
                let dir_up = face_uv_to_dir(face, Vec2::new(u_coord, (v_coord + eps).min(1.0)));
                let pt_c = dir * radial_m;
                let pt_u =
                    dir_right * (terrain.radius_m + eval_surface_height_m(terrain, dir_right));
                let pt_v = dir_up * (terrain.radius_m + eval_surface_height_m(terrain, dir_up));
                let raw_cross = (pt_u - pt_c).cross(pt_v - pt_c);
                let surf_norm = if raw_cross.dot(dir) >= 0.0 {
                    raw_cross
                } else {
                    -raw_cross
                }
                .normalize_or(dir);
                normals.push(surf_norm.to_array());
                colors.push(biome_vertex_color(
                    terrain.biome,
                    height_m,
                    terrain.amplitude_m,
                    surf_norm,
                    dir,
                ));
            }
        }

        for iy in 0..res {
            for ix in 0..res {
                let i0 = base_idx + iy * side + ix;
                let i1 = i0 + 1;
                let i2 = i0 + side;
                let i3 = i2 + 1;
                let n0 = Vec3::from_array(positions[i0 as usize]);
                let e1 = Vec3::from_array(positions[i1 as usize]) - n0;
                let e2 = Vec3::from_array(positions[i2 as usize]) - n0;
                if e1.cross(e2).dot(n0) >= 0.0 {
                    indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
                } else {
                    indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
                }
            }
        }
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

#[expect(clippy::cast_precision_loss, reason = "Quadtree grid resolution is 17")]
fn build_lod_patch_mesh(terrain: &PlanetTerrainSpec, node: &QuadNode, grid_res: u32) -> Mesh {
    // Include 1 border skirt ring around all 4 edges (grid_res + 2 total rows/cols)
    let total_side = grid_res + 2;
    let mut positions = Vec::with_capacity((total_side * total_side) as usize);
    let mut normals = Vec::with_capacity((total_side * total_side) as usize);
    let mut colors = Vec::with_capacity((total_side * total_side) as usize);
    let mut indices = Vec::with_capacity(((total_side - 1) * (total_side - 1) * 6) as usize);

    let uv_step = node.uv_size / ((grid_res - 1) as f32);
    let eps = (uv_step * 0.35).max(1e-5);

    for iy in 0..total_side {
        let skirt_row = iy == 0 || iy == total_side - 1;
        let cy = iy.clamp(1, grid_res) - 1;
        let v_coord = node.uv_min.y + (cy as f32) * uv_step;
        for ix in 0..total_side {
            let skirt_col = ix == 0 || ix == total_side - 1;
            let cx = ix.clamp(1, grid_res) - 1;
            let u_coord = node.uv_min.x + (cx as f32) * uv_step;

            let dir = face_uv_to_dir(node.face, Vec2::new(u_coord, v_coord));
            let height_m = eval_surface_height_m(terrain, dir);
            let skirt = if skirt_col || skirt_row {
                SKIRT_DROP_M
            } else {
                0.0
            };
            let radial_m = terrain.radius_m + height_m - skirt;
            positions.push((dir * radial_m).to_array());

            let dir_right = face_uv_to_dir(node.face, Vec2::new(u_coord + eps, v_coord));
            let dir_up = face_uv_to_dir(node.face, Vec2::new(u_coord, v_coord + eps));
            let pt_c = dir * (terrain.radius_m + height_m);
            let pt_u = dir_right * (terrain.radius_m + eval_surface_height_m(terrain, dir_right));
            let pt_v = dir_up * (terrain.radius_m + eval_surface_height_m(terrain, dir_up));
            let cross = (pt_u - pt_c).cross(pt_v - pt_c);
            let surf_norm = if cross.dot(dir) >= 0.0 { cross } else { -cross }.normalize_or(dir);
            normals.push(surf_norm.to_array());
            colors.push(biome_vertex_color(
                terrain.biome,
                height_m,
                terrain.amplitude_m,
                surf_norm,
                dir,
            ));
        }
    }

    for iy in 0..(total_side - 1) {
        for ix in 0..(total_side - 1) {
            let i0 = iy * total_side + ix;
            let i1 = i0 + 1;
            let i2 = i0 + total_side;
            let i3 = i2 + 1;
            let n0 = Vec3::from_array(positions[i0 as usize]);
            let e1 = Vec3::from_array(positions[i1 as usize]) - n0;
            let e2 = Vec3::from_array(positions[i2 as usize]) - n0;
            if e1.cross(e2).dot(n0) >= 0.0 {
                indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            } else {
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

#[expect(clippy::cast_precision_loss, reason = "Ring segment count is <= 128")]
fn build_gas_giant_ring_mesh(inner_r: f32, outer_r: f32, segments: u32) -> Mesh {
    let mut positions = Vec::with_capacity(((segments + 1) * 2) as usize);
    let mut normals = Vec::with_capacity(((segments + 1) * 2) as usize);
    let mut uvs = Vec::with_capacity(((segments + 1) * 2) as usize);
    let mut indices = Vec::with_capacity((segments * 6) as usize);

    for i in 0..=segments {
        let t = (i as f32) / (segments as f32);
        let ang = t * std::f32::consts::TAU;
        let c = ang.cos();
        let s = ang.sin();
        positions.push([c * inner_r, 0.0, s * inner_r]);
        positions.push([c * outer_r, 0.0, s * outer_r]);
        normals.push([0.0, 1.0, 0.0]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([0.0, t]);
        uvs.push([1.0, t]);
    }
    for i in 0..segments {
        let b = i * 2;
        indices.extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
    }

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

#[expect(clippy::cast_precision_loss, reason = "Hash residue masked to 16 bits")]
fn value_noise_3d(seed_lo: u32, seed_hi: u32, point: Vec3) -> f32 {
    let cell = point.floor();
    let frac = point - cell;
    let smooth = frac * frac * (Vec3::splat(3.0) - 2.0 * frac);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Noise lattice coordinates are small"
    )]
    let (ix, iy, iz) = (cell.x as i32, cell.y as i32, cell.z as i32);
    let sample = |dx: i32, dy: i32, dz: i32| -> f32 {
        let hash_val = hash3_u32(seed_lo, seed_hi, ix + dx, iy + dy, iz + dz);
        ((hash_val & 0xFFFF) as f32) / 65535.0
    };
    let n000 = sample(0, 0, 0);
    let n100 = sample(1, 0, 0);
    let n010 = sample(0, 1, 0);
    let n110 = sample(1, 1, 0);
    let n001 = sample(0, 0, 1);
    let n101 = sample(1, 0, 1);
    let n011 = sample(0, 1, 1);
    let n111 = sample(1, 1, 1);
    let blend_x00 = n000 + (n100 - n000) * smooth.x;
    let blend_x10 = n010 + (n110 - n010) * smooth.x;
    let blend_x01 = n001 + (n101 - n001) * smooth.x;
    let blend_x11 = n011 + (n111 - n011) * smooth.x;
    let val_y0 = blend_x00 + (blend_x10 - blend_x00) * smooth.y;
    let val_y1 = blend_x01 + (blend_x11 - blend_x01) * smooth.y;
    val_y0 + (val_y1 - val_y0) * smooth.z
}

fn fbm_sphere(seed_lo: u32, seed_hi: u32, dir: Vec3, base_freq: f32) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.52_f32;
    let mut freq = base_freq;
    for octave in 0..4_u32 {
        sum += amp * value_noise_3d(seed_lo.wrapping_add(octave * 131), seed_hi, dir * freq);
        freq *= 2.08;
        amp *= 0.5;
    }
    sum
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Fixed 256x128 cloud image buffer generation"
)]
fn build_cloud_deck_image(seed: u64) -> Image {
    let (w, h) = (320_u32, 160_u32);
    let seed_lo = seed as u32;
    let seed_hi = (seed >> 32) as u32;
    let mut data = vec![0_u8; (w * h * 4) as usize];

    for y in 0..h {
        let phi = ((y as f32) + 0.5) / (h as f32) * std::f32::consts::PI;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        for x in 0..w {
            let theta = ((x as f32) + 0.5) / (w as f32) * std::f32::consts::TAU;
            let dir = Vec3::new(sin_phi * theta.cos(), cos_phi, sin_phi * theta.sin());
            let swirl = fbm_sphere(seed_lo, seed_hi, dir * Vec3::new(1.0, 1.45, 1.0), 3.6);
            let wisps = fbm_sphere(
                seed_lo ^ 0x03DF,
                seed_hi,
                dir + Vec3::splat(swirl * 0.55),
                7.5,
            );
            let density = ((swirl * 0.65 + wisps * 0.45) - 0.42) * 2.55;
            let alpha = (density.clamp(0.0, 1.0) * 255.0) as u8;
            let idx = ((y * w + x) * 4) as usize;
            data[idx] = 250;
            data[idx + 1] = 252;
            data[idx + 2] = 255;
            data[idx + 3] = alpha;
        }
    }

    let mut image = Image::new(
        Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..default()
    });
    image
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Fixed 320x160 gas giant texture generation"
)]
fn build_gas_giant_image(primary: [f32; 3], band: [f32; 3], seed: u64) -> Image {
    let (width, height) = (320_u32, 160_u32);
    let seed_lo = seed as u32;
    let seed_hi = (seed >> 32) as u32;
    let mut data = vec![0_u8; (width * height * 4) as usize];

    for py in 0..height {
        let v_frac = ((py as f32) + 0.5) / (height as f32);
        let phi = v_frac * std::f32::consts::PI;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        for px in 0..width {
            let theta = ((px as f32) + 0.5) / (width as f32) * std::f32::consts::TAU;
            let dir = Vec3::new(sin_phi * theta.cos(), cos_phi, sin_phi * theta.sin());
            let turb = fbm_sphere(seed_lo, seed_hi, dir * Vec3::new(1.0, 4.2, 1.0), 4.5);
            let stripe = ((v_frac * 22.0 + turb * 2.8).sin() * 0.5 + 0.5).powf(0.85);
            let storm = fbm_sphere(seed_lo ^ 0x51A7, seed_hi, dir, 9.0);
            let mix_t = (stripe * 0.78 + storm * 0.22).clamp(0.0, 1.0);
            let ch_r =
                ((primary[0] * (1.0 - mix_t) + band[0] * mix_t) * 255.0).clamp(0.0, 255.0) as u8;
            let ch_g =
                ((primary[1] * (1.0 - mix_t) + band[1] * mix_t) * 255.0).clamp(0.0, 255.0) as u8;
            let ch_b =
                ((primary[2] * (1.0 - mix_t) + band[2] * mix_t) * 255.0).clamp(0.0, 255.0) as u8;
            let idx = ((py * width + px) * 4) as usize;
            data[idx] = ch_r;
            data[idx + 1] = ch_g;
            data[idx + 2] = ch_b;
            data[idx + 3] = 255;
        }
    }

    let mut image = Image::new(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..default()
    });
    image
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Fixed 256x16 radial ring texture"
)]
fn build_planetary_ring_image(seed: u64) -> Image {
    let (w, h) = (256_u32, 16_u32);
    let seed_lo = seed as u32;
    let seed_hi = (seed >> 32) as u32;
    let mut data = vec![0_u8; (w * h * 4) as usize];

    for x in 0..w {
        let u = (x as f32) / (w as f32);
        let edge_fade = (u * 8.0).min(1.0) * ((1.0 - u) * 7.0).min(1.0);
        // Classic Cassini gap around u = 0.56..0.64
        let cassini = if (0.55..=0.63).contains(&u) {
            0.10
        } else {
            1.0
        };
        let noise = value_noise_3d(seed_lo, seed_hi, Vec3::new(u * 42.0, 0.5, 1.0));
        let bands = ((u * 38.0).sin() * 0.5 + 0.5) * 0.45 + 0.55;
        let alpha = (edge_fade * cassini * bands * (0.45 + noise * 0.55)).clamp(0.0, 1.0);
        let lum = (195.0 + noise * 55.0) as u8;
        let a_u8 = (alpha * 225.0) as u8;
        for y in 0..h {
            let idx = ((y * w + x) * 4) as usize;
            data[idx] = lum;
            data[idx + 1] = lum.saturating_sub(8);
            data[idx + 2] = lum.saturating_sub(22);
            data[idx + 3] = a_u8;
        }
    }

    let mut image = Image::new(
        Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..default()
    });
    image
}
