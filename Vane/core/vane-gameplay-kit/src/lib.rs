//! Universal cross-genre subsystems for Project Vane (`vane-gameplay-kit`).
//!
//! Provides host-side Bevy 0.20 + `oxijolt` + `reqwest` implementations for:
//! - Retained Flexbox/Grid HUD (`ui_sandbox`) and 3D diegetic MFDs (`diegetic_ui`) with strict Z clamping
//! - Native 2D sprites, Tiled tilemaps, and `bevy_rapier2d` (`tilemap_2d`)
//! - `bevy-tnua` (`f64`) character controller backend for `oxijolt` (`tnua_oxijolt`)
//! - Pure-Rust deterministic Two-Bone + FABRIK IK (`ik_solver`)
//! - Server-authoritative 250 ms combat hitbox rewind ring buffer (`combat_rewind`)
//! - Gerstner ocean heightfield + multi-point `oxijolt` buoyancy (`water_buoyancy`)
//! - Asynchronous `block-mesh-bgm` greedy voxel meshing + `oxijolt` collider swaps (`voxel_chunks`)
//! - Non-rollback host camera rigs & shake (`camera_rigs`)
//! - Control Plane `/v1/datastores`, `/v1/parties`, and `/v1/matchmake` HTTP client (`platform_client`)
//! - Unified [`GameplayKitHostCallbacks`] implementing [`vane_wasm_host::GuestHostCallbacks`]

pub mod camera_rigs;
pub mod combat_rewind;
pub mod diegetic_ui;
pub mod ik_solver;
pub mod platform_client;
pub mod tilemap_2d;
pub mod tnua_oxijolt;
pub mod ui_sandbox;
pub mod voxel_chunks;
pub mod water_buoyancy;

use bevy::prelude::*;
use glam::{DVec3, Vec2, Vec3};
use vane_physics::VanePhysicsWorld;
use vane_protocol::{AssetHash, CommandRecord};
use vane_wasm_host::{
    GuestHostCallbacks, WitCameraRigMode, WitCasEntry, WitCloudMode, WitLocomotionCmd, WitRayHit,
    WitUiNodeDesc,
};

pub use camera_rigs::{CameraRigTarget, HostCameraRigState, VaneCameraRigPlugin};
pub use combat_rewind::{
    CombatRewindBuffer, CombatRewindHit, DEFAULT_REWIND_CAPACITY, HitboxShape, HitboxSnapshot,
    MAX_COMBAT_REWIND_MS,
};
pub use diegetic_ui::{DiegeticPanel, DiegeticPanelRegistry};
pub use ik_solver::{
    IkTargetEntry, IkTargetRegistry, solve_fabrik, solve_look_at, solve_two_bone_ik,
};
pub use platform_client::{
    DatastoreGetResponse, MatchmakeResult, PartyInfo, PlatformClient, PlatformError,
};
pub use tilemap_2d::{
    MAX_TMX_ATTRS_PER_TAG, MAX_TMX_BYTES, MAX_TMX_START_TAG_BYTES, MAX_TMX_XMLNS_PER_TAG,
    PendingSprite2d, PendingTilemap2d, Scene2dEntity, Scene2dRegistry, Vane2dPlugin,
    validate_tmx_xml_budget,
};
pub use tnua_oxijolt::{
    CharacterLocomotionQueue, TnuaOxijoltCharacter, TnuaOxijoltPlugin, VaneCharacterScheme,
    VaneCharacterSchemeConfig, default_humanoid_tnua_config,
};
pub use ui_sandbox::{
    GuestHudEntity, GuestUiNode, GuestUiRegistry, MAX_GUEST_UI_NODES, color_from_rgba_hex,
    sync_guest_hud_to_bevy_ui,
};
pub use voxel_chunks::{
    ChunkMeshData, PaddedChunkShape, VOXEL_CHUNK_EDGE, VaneVoxel, VaneVoxelPlugin, VoxelChunk,
    VoxelWorld,
};
pub use water_buoyancy::{
    BuoyancyProfile, BuoyancyRegistry, GerstnerWave, SEAWATER_DENSITY_KG_M3, VaneWaterPlugin,
    WaterSurfaceConfig,
};

/// Composite Bevy plugin registering all Phase 11 universal gameplay subsystems.
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneGameplayKitPlugin;

impl Plugin for VaneGameplayKitPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<GuestUiRegistry>()
            .init_resource::<ui_sandbox::GuestUiSyncTracker>()
            .init_resource::<DiegeticPanelRegistry>()
            .init_resource::<IkTargetRegistry>()
            .init_resource::<CombatRewindBuffer>()
            .add_plugins((
                Vane2dPlugin,
                TnuaOxijoltPlugin::default(),
                VaneWaterPlugin,
                VaneVoxelPlugin,
                VaneCameraRigPlugin,
            ))
            .add_systems(Update, sync_guest_hud_to_bevy_ui);
    }
}

/// Self-contained host callback state implementing [`GuestHostCallbacks`] across all WIT interfaces.
pub struct GameplayKitHostCallbacks {
    /// Authoritative simulation tick.
    pub tick: u32,
    /// Elapsed simulation time in seconds (for Gerstner water evaluation).
    pub elapsed_secs: f32,
    /// Player logical entity ID representing the local shooter/caller.
    pub local_player_entity: u64,
    /// Player ID string sent to `/v1/matchmake`.
    pub player_id: String,
    /// Optional synchronized party ID forwarded to `/v1/matchmake`.
    pub party_id: Option<String>,
    /// Deterministic `oxijolt` physics world.
    pub physics: VanePhysicsWorld,
    /// Z-clamped retained guest HUD registry.
    pub ui: GuestUiRegistry,
    /// 3D diegetic UI panels.
    pub diegetic_ui: DiegeticPanelRegistry,
    /// 2D sprite/tilemap registry.
    pub scene_2d: Scene2dRegistry,
    /// Character locomotion queue (`bevy-tnua`).
    pub locomotion: CharacterLocomotionQueue,
    /// Procedural IK effector registry.
    pub ik_targets: IkTargetRegistry,
    /// 250 ms server hitbox rewind buffer.
    pub combat_rewind: CombatRewindBuffer,
    /// Ocean surface configuration (`bevy_water` parity).
    pub water_surface: WaterSurfaceConfig,
    /// Multi-point buoyancy profiles.
    pub buoyancy: BuoyancyRegistry,
    /// Destructible voxel volume manager.
    pub voxels: VoxelWorld,
    /// Non-rollback host camera rig controller.
    pub camera: HostCameraRigState,
    /// Control Plane HTTP client (`/v1/datastores`, `/v1/matchmake`).
    pub platform: PlatformClient,
    /// Recorded validated guest command batches.
    pub recorded_commands: Vec<CommandRecord>,
    /// Preload cell hints.
    pub preload_requests: Vec<[i32; 3]>,
    next_entity_id: u64,
}

impl GameplayKitHostCallbacks {
    /// Creates a new callback state wrapping an active [`VanePhysicsWorld`] and [`PlatformClient`].
    pub fn new(physics: VanePhysicsWorld, platform: PlatformClient) -> Self {
        Self {
            tick: 0,
            elapsed_secs: 0.0,
            local_player_entity: 0,
            player_id: "local-player".to_owned(),
            party_id: None,
            physics,
            ui: GuestUiRegistry::default(),
            diegetic_ui: DiegeticPanelRegistry::default(),
            scene_2d: Scene2dRegistry::default(),
            locomotion: CharacterLocomotionQueue::default(),
            ik_targets: IkTargetRegistry::default(),
            combat_rewind: CombatRewindBuffer::default(),
            water_surface: WaterSurfaceConfig::default(),
            buoyancy: BuoyancyRegistry::default(),
            voxels: VoxelWorld::default(),
            camera: HostCameraRigState::default(),
            platform,
            recorded_commands: Vec::new(),
            preload_requests: Vec::new(),
            next_entity_id: 1,
        }
    }
}

impl GuestHostCallbacks for GameplayKitHostCallbacks {
    fn on_command_batch(&mut self, commands: Vec<CommandRecord>) -> Result<u32, String> {
        let count = u32::try_from(commands.len()).unwrap_or(u32::MAX);
        self.recorded_commands.extend(commands);
        Ok(count)
    }

    fn request_cell_preload(&mut self, cell: [i32; 3]) {
        self.preload_requests.push(cell);
    }

    fn spawn_entity(
        &mut self,
        _mesh: Option<AssetHash>,
        _shader: Option<AssetHash>,
        _pos: [f32; 3],
        _rot: [f32; 4],
        _scale: [f32; 3],
    ) -> u64 {
        let id = self.next_entity_id;
        self.next_entity_id = self.next_entity_id.saturating_add(1);
        id
    }

    fn local_tick(&self) -> u32 {
        self.tick
    }

    fn physics_raycast(
        &mut self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        _layer_mask: u32,
    ) -> Option<WitRayHit> {
        let unit_dir = Vec3::from_array(dir).normalize_or_zero();
        if unit_dir.length_squared() <= 1e-6 || max_dist <= 0.0 || !max_dist.is_finite() {
            return None;
        }
        let hit = self
            .physics
            .cast_ray(
                DVec3::from_array(origin.map(f64::from)),
                unit_dir * max_dist,
            )
            .ok()
            .flatten()?;
        #[allow(clippy::cast_possible_truncation)]
        Some(WitRayHit {
            entity: hit.logical_id.unwrap_or(0),
            point: [hit.point.x as f32, hit.point.y as f32, hit.point.z as f32],
            normal: hit.normal.to_array(),
            fraction: hit.fraction,
        })
    }

    fn physics_apply_impulse(&mut self, entity: u64, impulse: [f32; 3]) {
        let _ = self.physics.add_impulse(entity, Vec3::from_array(impulse));
    }

    fn physics_apply_angular_impulse(&mut self, entity: u64, torque_impulse: [f32; 3]) {
        let _ = self
            .physics
            .add_angular_impulse(entity, Vec3::from_array(torque_impulse));
    }

    fn physics_set_character_velocity(&mut self, entity: u64, vel: [f32; 3], jump: bool) {
        self.locomotion.set_locomotion(
            entity,
            WitLocomotionCmd {
                desired_velocity: vel,
                desired_forward: vel,
                jump,
                crouch: false,
            },
        );
    }

    fn ui_upsert_hud_node(&mut self, desc: WitUiNodeDesc) -> Result<(), String> {
        self.ui.upsert_hud_node(desc)
    }

    fn ui_attach_diegetic_panel(
        &mut self,
        entity: u64,
        root_node_id: u32,
        width_m: f32,
        height_m: f32,
    ) {
        self.diegetic_ui
            .attach_panel(entity, root_node_id, width_m, height_m);
    }

    fn ui_remove_node(&mut self, node_id: u32) {
        self.ui.remove_ui_node(node_id);
    }

    fn scene2d_spawn_sprite(
        &mut self,
        texture: AssetHash,
        shader: Option<AssetHash>,
        pos: [f32; 2],
        size: [f32; 2],
        z_layer: f32,
    ) -> u64 {
        self.scene_2d.spawn_sprite(
            texture,
            shader,
            Vec2::from_array(pos),
            Vec2::from_array(size),
            z_layer,
        )
    }

    fn scene2d_spawn_tilemap(&mut self, tilemap_asset: AssetHash, origin: [f32; 2]) -> u64 {
        self.scene_2d
            .spawn_tilemap(tilemap_asset, Vec2::from_array(origin))
    }

    fn scene2d_apply_impulse(&mut self, entity: u64, impulse: [f32; 2]) {
        self.scene_2d
            .apply_impulse_2d(entity, Vec2::from_array(impulse));
    }

    fn character_set_locomotion(&mut self, entity: u64, cmd: WitLocomotionCmd) {
        self.locomotion.set_locomotion(entity, cmd);
    }

    fn character_set_ik_target(
        &mut self,
        entity: u64,
        bone_slot: u16,
        target_pos: [f32; 3],
        weight: f32,
    ) {
        self.ik_targets
            .set_target(entity, bone_slot, Vec3::from_array(target_pos), weight);
    }

    fn character_combat_rewind_raycast(
        &mut self,
        shooter_player: u64,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        rewind_ms: u16,
    ) -> Option<u64> {
        self.combat_rewind
            .rewind_raycast(
                shooter_player,
                DVec3::from_array(origin.map(f64::from)),
                Vec3::from_array(dir),
                max_dist,
                rewind_ms,
            )
            .map(|hit| hit.entity_id)
    }

    fn water_sample_surface(&self, x: f32, z: f32) -> (f32, [f32; 3]) {
        let (h, n) = self.water_surface.sample_surface(x, z, self.elapsed_secs);
        (h, n.to_array())
    }

    fn water_set_buoyancy_profile(
        &mut self,
        entity: u64,
        density_kg_m3: f32,
        linear_drag: f32,
        angular_drag: f32,
    ) {
        self.buoyancy
            .set_buoyancy_profile(entity, density_kg_m3, linear_drag, angular_drag);
    }

    fn voxel_set_voxel(&mut self, volume_id: u32, x: i32, y: i32, z: i32, material_id: u16) {
        self.voxels.set_voxel(volume_id, x, y, z, material_id);
    }

    fn voxel_carve_sphere(&mut self, volume_id: u32, cx: f32, cy: f32, cz: f32, radius_m: f32) {
        self.voxels.carve_sphere(volume_id, cx, cy, cz, radius_m);
    }

    fn camera_set_rig(
        &mut self,
        mode: WitCameraRigMode,
        target: u64,
        local_offset: [f32; 3],
        fov_deg: f32,
        blend_secs: f32,
    ) {
        self.camera.set_rig(
            mode,
            target,
            Vec3::from_array(local_offset),
            fov_deg,
            blend_secs,
        );
    }

    fn camera_add_shake(&mut self, intensity: f32, duration_secs: f32) {
        self.camera.add_shake(intensity, duration_secs);
    }

    fn platform_datastore_get(&mut self, namespace: &str, key: &str) -> Option<WitCasEntry> {
        PlatformClient::block_on_sync(self.platform.datastore_get(namespace, key))
            .ok()
            .flatten()
    }

    fn platform_datastore_cas_put(
        &mut self,
        namespace: &str,
        key: &str,
        expected_version: u64,
        value: Vec<u8>,
    ) -> Result<u64, String> {
        PlatformClient::block_on_sync(self.platform.datastore_cas_put(
            namespace,
            key,
            expected_version,
            &value,
        ))
    }

    fn platform_request_matchmake(
        &mut self,
        world_id: &str,
        region_hint: Option<&str>,
    ) -> Result<String, String> {
        let player_id = self.player_id.clone();
        let party_id = self.party_id.clone();
        let res = PlatformClient::block_on_sync(self.platform.request_matchmake(
            world_id,
            &player_id,
            party_id.as_deref(),
            None,
            region_hint,
            std::collections::BTreeMap::new(),
        ))?;
        Ok(res.server_endpoint_id)
    }

    fn volumetrics_set_planet_atmosphere(
        &mut self,
        _center: [f32; 3],
        _surface_radius_m: f32,
        _atmosphere_top_m: f32,
        _rayleigh_scale: f32,
        _mie_scale: f32,
    ) {
        // Wired to `vane-volumetrics` render plugin in Phase 12.
    }

    fn volumetrics_set_cloud_layer(
        &mut self,
        _mode: WitCloudMode,
        _altitude_min_m: f32,
        _altitude_max_m: f32,
        _coverage: f32,
        _density: f32,
    ) {
        // Wired to `vane-volumetrics` render plugin in Phase 12.
    }

    fn volumetrics_spawn_local_volume(
        &mut self,
        _pos: [f32; 3],
        _radius_m: f32,
        _temperature_k: f32,
        _smoke_density: f32,
        _lifetime_secs: f32,
    ) {
        // Wired to `vane-volumetrics` render plugin in Phase 12.
    }

    fn volumetrics_carve_smoke_volume(
        &mut self,
        _pos: [f32; 3],
        _velocity: [f32; 3],
        _radius_m: f32,
    ) {
        // Wired to `vane-volumetrics` render plugin in Phase 12.
    }
}
