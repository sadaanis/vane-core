//! Native Bevy `0.20.1` vertical slice scene, `oxijolt` physics loop, and `iroh` + `lightyear`
//! client wiring.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use bevy::app::AppExit;
use bevy::log::LogPlugin;
use bevy::prelude::*;
use glam::DVec3;
use leafwing_input_manager::prelude::ActionState;
use lightyear::link::Linked;
use lightyear::prelude::ReplicationReceiver;
use lightyear::prelude::client::{ClientPlugins, RawClient};
use lightyear::prelude::server::{RawServer, ServerPlugins};
use tracing::info;
use vane_audio::VaneAudioPlugin;
use vane_branding::tokens::{ACCENT_HOVER, ACCENT_PRIMARY, BG_CANVAS, BG_SURFACE, TEXT_PRIMARY};
use vane_net::{
    IrohClientLink, IrohEndpointConfig, IrohLightyearPlugin, IrohServerEndpoint, VaneAction,
    VaneProtocolPlugin, default_vane_input_map, extract_normalized_input,
};
use vane_physics::{
    FIXED_PHYSICS_HZ, VaneBigSpacePlugin, VanePhysicsBody, VanePhysicsConfig, VanePhysicsPlugin,
    VanePhysicsSystems, VanePhysicsWorld, VaneTransform, VaneVelocity,
};

/// Runtime startup configuration for the native Vane Client.
#[derive(Debug, Clone)]
pub struct VaneClientConfig {
    /// Run without opening a GPU/window surface (ideal for automated CI verification).
    pub headless: bool,
    /// If `Some(n)`, cleanly exit after stepping `n` update frames.
    pub smoke_frames: Option<u32>,
    /// Native window title when running in windowed mode.
    pub window_title: String,
    /// Boot an embedded loopback `iroh` QUIC + Lightyear peer inside the slice for zero-setup
    /// live verification.
    pub embedded_loopback_peer: bool,
    /// Optional `vane://` deep link supplied on the command line (OS protocol handler).
    pub startup_deep_link: Option<crate::deep_link::VaneDeepLink>,
    /// Launch directly into playable *Vane: Voidbreaker* 6-DoF Kharos Canyon flight mode.
    pub launch_voidbreaker: bool,
}

impl Default for VaneClientConfig {
    fn default() -> Self {
        Self {
            headless: false,
            smoke_frames: None,
            window_title: format!("{} — Native Vertical Slice", vane_branding::PLATFORM_NAME),
            embedded_loopback_peer: true,
            startup_deep_link: None,
            launch_voidbreaker: false,
        }
    }
}

/// Parses `--headless`, `--voidbreaker`, `--smoke-frames <N>`, and `vane://...` CLI arguments
/// into [`VaneClientConfig`].
pub fn parse_client_cli_args(args: &[String]) -> VaneClientConfig {
    let mut cfg = VaneClientConfig::default();
    if args.iter().any(|a| a == "--headless") {
        cfg.headless = true;
    }
    if args.iter().any(|a| a == "--voidbreaker") {
        cfg.launch_voidbreaker = true;
        "Vane: Voidbreaker — Kharos Canyon Sector".clone_into(&mut cfg.window_title);
    }
    if let Some(pair) = args.windows(2).find(|w| w[0] == "--smoke-frames")
        && let Ok(n) = pair[1].parse::<u32>()
    {
        cfg.smoke_frames = Some(n);
    }
    if let Some(uri) = args
        .iter()
        .find(|a| a.starts_with(crate::deep_link::VANE_URI_SCHEME))
        && let Ok(parsed) = crate::deep_link::VaneDeepLink::parse(uri)
    {
        cfg.startup_deep_link = Some(parsed);
    }
    cfg
}

#[derive(Resource, Default)]
struct FrameLimit {
    remaining: Option<u32>,
    elapsed_frames: u32,
}

#[derive(Component)]
struct LocalPlayerHull;

pub(crate) fn resolve_voidbreaker_asset_root() -> String {
    if let Ok(env_dir) = std::env::var("VANE_VOIDBREAKER_DIR")
        && std::path::Path::new(&env_dir).is_dir()
    {
        return env_dir;
    }
    let candidates = [
        "Vane/voidbreaker",
        "../../voidbreaker",
        concat!(env!("CARGO_MANIFEST_DIR"), "/../../voidbreaker"),
    ];
    for candidate in candidates {
        let p = std::path::Path::new(candidate);
        if p.join("spaceship.glb").is_file() {
            return p
                .canonicalize()
                .unwrap_or_else(|_| p.to_path_buf())
                .to_string_lossy()
                .into_owned();
        }
    }
    "assets".to_owned()
}

fn rgb8_to_srgb(c: vane_branding::tokens::Rgb8) -> Color {
    let [r, g, b] = c.to_f32_array();
    Color::srgb(r, g, b)
}

fn spawn_embedded_loopback_server(
    tick_duration: Duration,
    stop_flag: Arc<AtomicBool>,
) -> anyhow::Result<(iroh::EndpointAddr, std::thread::JoinHandle<()>)> {
    let server_ep = IrohServerEndpoint::bind(&IrohEndpointConfig::loopback())?;
    let server_addr = server_ep.local_addr();
    let handle = std::thread::Builder::new()
        .name("vane-loopback-server".to_owned())
        .spawn(move || {
            let mut srv = App::new();
            srv.add_plugins((
                MinimalPlugins,
                bevy::state::app::StatesPlugin,
                ServerPlugins { tick_duration },
                VaneProtocolPlugin,
                IrohLightyearPlugin,
                VanePhysicsPlugin {
                    config: VanePhysicsConfig::default(),
                },
            ));
            srv.world_mut().spawn((RawServer, server_ep, Linked));
            srv.finish();
            srv.cleanup();
            while !stop_flag.load(Ordering::Relaxed) {
                srv.update();
                std::thread::sleep(Duration::from_millis(8));
            }
        })
        .map_err(|err| anyhow::anyhow!("failed spawning loopback server thread: {err}"))?;
    Ok((server_addr, handle))
}

/// Boots and runs the native Project Vane Client vertical slice.
///
/// # Errors
/// Returns an error if the embedded `iroh 1.6` QUIC loopback endpoint fails to bind.
#[expect(
    clippy::too_many_lines,
    reason = "Client app plugin wiring, QUIC loopback connection, and Bevy runner loop"
)]
pub fn run_vane_client(config: VaneClientConfig) -> anyhow::Result<()> {
    let tick_duration = Duration::from_secs_f64(1.0 / FIXED_PHYSICS_HZ);
    let mut app = App::new();

    if config.headless {
        app.add_plugins((
            MinimalPlugins,
            bevy::asset::AssetPlugin::default(),
            bevy::state::app::StatesPlugin,
        ));
    } else {
        app.insert_resource(ClearColor(rgb8_to_srgb(BG_CANVAS)));
        app.add_plugins(
            DefaultPlugins
                .set(AssetPlugin {
                    file_path: resolve_voidbreaker_asset_root(),
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: config.window_title.clone(),
                        resolution: (1280, 720).into(),
                        present_mode: bevy::window::PresentMode::AutoVsync,
                        ..default()
                    }),
                    ..default()
                })
                .disable::<LogPlugin>()
                .disable::<TransformPlugin>(),
        );
    }

    app.insert_resource(Time::<Fixed>::from_hz(FIXED_PHYSICS_HZ))
        .insert_resource(FrameLimit {
            remaining: config.smoke_frames,
            elapsed_frames: 0,
        })
        .add_plugins((
            ClientPlugins { tick_duration },
            VaneProtocolPlugin,
            IrohLightyearPlugin,
            VanePhysicsPlugin {
                config: VanePhysicsConfig::default(),
            },
            VaneBigSpacePlugin {
                is_server_authoritative: false,
            },
            VaneAudioPlugin {
                headless: config.headless,
            },
            crate::main_menu::VaneClientUiPlugin {
                headless: config.headless,
                startup_deep_link: config.startup_deep_link.clone(),
            },
            crate::voidbreaker_sector::VanePlanetSectorPlugin,
            crate::voidbreaker_play::VaneVoidbreakerPlayPlugin {
                headless: config.headless,
            },
            crate::watchdog::VaneWatchdogPlugin,
        ));

    let big_space_root = app
        .world()
        .resource::<vane_physics::AuthoritativeBigSpaceRoot>()
        .root_entity;
    app.world_mut().spawn((
        ChildOf(big_space_root),
        Transform::IDENTITY,
        vane_physics::VaneCellCoord::ZERO,
        vane_physics::VaneFloatingOrigin,
    ));

    if config.launch_voidbreaker {
        app.world_mut()
            .resource_mut::<crate::main_menu::ClientShellState>()
            .mode = crate::main_menu::ClientShellMode::InMatch;
        app.world_mut()
            .resource_mut::<crate::voidbreaker_sector::VoidbreakerSectorState>()
            .sector_active = true;
    }

    let server_stop = Arc::new(AtomicBool::new(false));
    let mut server_thread: Option<std::thread::JoinHandle<()>> = None;

    if config.embedded_loopback_peer {
        let (server_addr, handle) =
            spawn_embedded_loopback_server(tick_duration, Arc::clone(&server_stop))?;
        server_thread = Some(handle);

        let (client_link, link, local_addr, peer_addr, local_id, remote_id) =
            IrohClientLink::connect(&IrohEndpointConfig::loopback(), server_addr)?;
        info!(
            peer_id = client_link.local_peer_u64(),
            alpn = %String::from_utf8_lossy(vane_net::VANE_GAME_ALPN),
            "Connected Vane Client to local iroh QUIC vertical-slice server"
        );
        app.world_mut().spawn((
            RawClient,
            ReplicationReceiver,
            client_link,
            link,
            local_addr,
            peer_addr,
            local_id,
            remote_id,
            Linked,
        ));
    }

    if config.headless {
        app.add_systems(Startup, setup_headless_arena);
    } else {
        app.add_systems(Startup, setup_render_arena);
    }

    app.add_systems(
        FixedUpdate,
        apply_player_input_impulses.before(VanePhysicsSystems::StepSimulation),
    )
    .add_systems(Update, tick_frame_limit);

    if config.headless {
        let target_frames = config.smoke_frames.unwrap_or(60);
        app.finish();
        app.cleanup();
        for _ in 0..target_frames {
            app.update();
        }
        info!(
            frames = target_frames,
            "Vane Client headless vertical-slice smoke run completed cleanly"
        );
    } else {
        app.run();
    }

    // Drop the client Bevy App (and its IrohClientLink) BEFORE joining the embedded loopback
    // server thread so the server's `iroh::Endpoint::close()` never waits on an open client socket.
    drop(app);
    server_stop.store(true, Ordering::Relaxed);
    if let Some(handle) = server_thread {
        let _ = handle.join();
    }

    Ok(())
}

fn setup_headless_arena(mut commands: Commands) {
    commands.spawn((
        VanePhysicsBody::static_box(1, Vec3::new(30.0, 1.0, 30.0)),
        VaneTransform::from_position(DVec3::new(0.0, -1.0, 0.0)),
        VaneVelocity::default(),
    ));
    commands.spawn((
        LocalPlayerHull,
        VanePhysicsBody::dynamic_sphere(100, 0.6),
        VaneTransform::from_position(DVec3::new(-1.5, 2.5, 0.0)),
        VaneVelocity::default(),
        default_vane_input_map(),
        ActionState::<VaneAction>::default(),
    ));
    commands.spawn((
        VanePhysicsBody::dynamic_sphere(101, 0.6),
        VaneTransform::from_position(DVec3::new(1.5, 3.0, 0.0)),
        VaneVelocity::default(),
    ));
}

fn setup_render_arena(
    mut commands: Commands,
    shell: Res<crate::main_menu::ClientShellState>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if shell.mode == crate::main_menu::ClientShellMode::InMatch {
        return;
    }
    // Obsidian metallic floor matching static oxijolt collider.
    let floor_mesh = meshes.add(Cuboid::new(60.0, 2.0, 60.0));
    let floor_mat = materials.add(StandardMaterial {
        base_color: rgb8_to_srgb(BG_SURFACE),
        metallic: 0.35,
        perceptual_roughness: 0.55,
        ..default()
    });
    commands.spawn((
        crate::voidbreaker_play::VerticalSliceBackdrop,
        Mesh3d(floor_mesh),
        MeshMaterial3d(floor_mat),
        Transform::from_xyz(0.0, -1.0, 0.0),
        VanePhysicsBody::static_box(1, Vec3::new(30.0, 1.0, 30.0)),
        VaneTransform::from_position(DVec3::new(0.0, -1.0, 0.0)),
        VaneVelocity::default(),
    ));

    // Player-controlled Teal hull (#14B8A6).
    let hull_mesh = meshes.add(Sphere::new(0.6).mesh().ico(4).expect("ico sphere"));
    let teal_mat = materials.add(StandardMaterial {
        base_color: rgb8_to_srgb(ACCENT_PRIMARY),
        emissive: LinearRgba::new(0.02, 0.18, 0.16, 1.0),
        metallic: 0.2,
        perceptual_roughness: 0.3,
        ..default()
    });
    commands.spawn((
        crate::voidbreaker_play::VerticalSliceBackdrop,
        LocalPlayerHull,
        Mesh3d(hull_mesh.clone()),
        MeshMaterial3d(teal_mat),
        Transform::from_xyz(-1.5, 2.5, 0.0),
        VanePhysicsBody::dynamic_sphere(100, 0.6),
        VaneTransform::from_position(DVec3::new(-1.5, 2.5, 0.0)),
        VaneVelocity::default(),
        default_vane_input_map(),
        ActionState::<VaneAction>::default(),
    ));

    // Companion Cyan hull (#2DD4BF) demonstrating live deterministic oxijolt collision.
    let cyan_mat = materials.add(StandardMaterial {
        base_color: rgb8_to_srgb(ACCENT_HOVER),
        metallic: 0.4,
        perceptual_roughness: 0.25,
        ..default()
    });
    commands.spawn((
        crate::voidbreaker_play::VerticalSliceBackdrop,
        Mesh3d(hull_mesh),
        MeshMaterial3d(cyan_mat),
        Transform::from_xyz(1.5, 3.0, 0.0),
        VanePhysicsBody::dynamic_sphere(101, 0.6),
        VaneTransform::from_position(DVec3::new(1.5, 3.0, 0.0)),
        VaneVelocity {
            linear: Vec3::new(-2.0, 0.0, 0.0),
            angular: Vec3::ZERO,
        },
    ));

    // Studio key light + camera.
    commands.spawn((
        crate::voidbreaker_play::VerticalSliceBackdrop,
        DirectionalLight {
            illuminance: 14_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(8.0, 14.0, 10.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        crate::voidbreaker_play::VerticalSliceBackdrop,
        bevy_egui::PrimaryEguiContext,
        Camera3d::default(),
        Transform::from_xyz(0.0, 6.5, 13.0).looking_at(Vec3::new(0.0, 0.8, 0.0), Vec3::Y),
    ));

    // Crisp minimal aerospace HUD banner.
    commands.spawn((
        crate::voidbreaker_play::VerticalSliceBackdrop,
        Text::new(
            "PROJECT VANE // NATIVE VERTICAL SLICE — BEVY 0.20 + OXIJOLT f64 + IROH QUIC + LIGHTYEAR 0.31\nWASD: Thrust  |  SPACE: Jump  |  SHIFT: Boost",
        ),
        TextFont {
            font_size: FontSize::Px(14.0),
            ..default()
        },
        TextColor(rgb8_to_srgb(TEXT_PRIMARY)),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(14.0),
            left: Val::Px(16.0),
            ..default()
        },
    ));
}

fn apply_player_input_impulses(
    mut physics: ResMut<VanePhysicsWorld>,
    query: Query<(&VanePhysicsBody, &ActionState<VaneAction>), With<LocalPlayerHull>>,
) {
    for (body, action_state) in &query {
        let frame = extract_normalized_input(action_state);
        let boost = if frame.is_pressed(vane_net::input::button_bits::BOOST) {
            1.75
        } else {
            1.0
        };
        let jump = if frame.is_pressed(vane_net::input::button_bits::JUMP) {
            0.35
        } else {
            0.0
        };
        let impulse = Vec3::new(
            frame.move_xy[0] * 0.4 * boost,
            jump,
            -frame.move_xy[1] * 0.4 * boost,
        );
        if impulse.length_squared() > 0.0 {
            let _ = physics.add_impulse(body.logical_id, impulse);
        }
    }
}

fn tick_frame_limit(mut limit: ResMut<FrameLimit>, mut exit: MessageWriter<AppExit>) {
    limit.elapsed_frames += 1;
    if let Some(max_frames) = limit.remaining
        && limit.elapsed_frames >= max_frames
    {
        info!(
            frames = limit.elapsed_frames,
            "Vane Client reached --smoke-frames target; exiting cleanly"
        );
        exit.write(AppExit::Success);
    }
}
