//! Host callback trait bridging WIT guest calls into Bevy ECS, `oxijolt`, Lightyear, or tests.

use std::collections::BTreeMap;

use vane_protocol::{AssetHash, CommandRecord};

/// Live streaming & rendering budget reading bridged into `vane:game/stream-budget@0.1.0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamBudgetReading {
    /// Resident GPU VRAM used in MiB.
    pub vram_used_mb: u32,
    /// Configured GPU VRAM budget ceiling in MiB.
    pub vram_budget_mb: u32,
    /// Active draw calls this frame.
    pub active_draw_calls: u32,
    /// Maximum draw-call ceiling.
    pub max_draw_calls: u32,
    /// Effective streaming bandwidth in KiB/s.
    pub foveal_bandwidth_kbps: u32,
    /// Pending P0 blocking spawn-critical chunks.
    pub pending_p0_chunks: u32,
}

impl Default for StreamBudgetReading {
    fn default() -> Self {
        Self {
            vram_used_mb: 0,
            vram_budget_mb: 2048,
            active_draw_calls: 0,
            max_draw_calls: 4000,
            foveal_bandwidth_kbps: 0,
            pending_p0_chunks: 0,
        }
    }
}

/// Raycast hit DTO forwarded across `vane:game/physics`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WitRayHit {
    /// Deterministic logical entity identifier hit by the ray.
    pub entity: u64,
    /// World-space contact point `(x, y, z)` in meters.
    pub point: [f32; 3],
    /// Outward surface normal at the hit point.
    pub normal: [f32; 3],
    /// Normalized fraction along the cast segment `[0.0, 1.0]`.
    pub fraction: f32,
}

/// Layout direction for sandboxed guest UI Flexbox containers (`vane:game/ui`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WitUiFlexDirection {
    /// Horizontal left-to-right row layout.
    Row,
    /// Vertical top-to-bottom column layout.
    Column,
}

/// Sanitized descriptor for a sandboxed guest UI node (`vane:game/ui`).
#[derive(Debug, Clone, PartialEq)]
pub struct WitUiNodeDesc {
    /// Unique guest-assigned node identifier.
    pub node_id: u32,
    /// Optional parent node identifier (`None` = root HUD container).
    pub parent_id: Option<u32>,
    /// Flexbox child layout direction.
    pub direction: WitUiFlexDirection,
    /// Logical width and height `(w, h)` in UI points.
    pub size: [f32; 2],
    /// Clamped Z-order layer strictly within `[-MAX_GUEST_UI_Z_ORDER, MAX_GUEST_UI_Z_ORDER]`.
    pub z_order: i32,
    /// Optional UTF-8 display label text.
    pub text: Option<String>,
    /// Packed `0xRRGGBBAA` background or text tint.
    pub rgba_hex: u32,
}

/// High-level character locomotion command forwarded to `vane:game/character`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WitLocomotionCmd {
    /// Desired movement velocity `(x, y, z)` in m/s.
    pub desired_velocity: [f32; 3],
    /// Desired unit-length facing direction.
    pub desired_forward: [f32; 3],
    /// Jump input active this tick.
    pub jump: bool,
    /// Crouch input active this tick.
    pub crouch: bool,
}

/// Host camera rig mode selector (`vane:game/camera`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WitCameraRigMode {
    /// Eyeline first-person camera attached to target head/socket.
    FirstPerson,
    /// Collision-aware spring-arm third-person camera.
    ThirdPersonSpring,
    /// 6-DoF ship cockpit camera with inertia & horizon lag.
    Cockpit6Dof,
    /// Smooth orbital chase camera around planetary/spacecraft target.
    OrbitalChase,
    /// Cinematic or scripted spline-rail camera.
    SplineRail,
}

/// Atomic Compare-And-Swap datastore entry (`vane:game/platform`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WitCasEntry {
    /// Monotonic CAS version tag (`>= 1`).
    pub version: u64,
    /// Stored payload bytes.
    pub value: Vec<u8>,
}

/// Cloud layer projection topology (`vane:game/world-volumetrics`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WitCloudMode {
    /// Flat horizon-extending volumetric cloud slab.
    Planar,
    /// Spherical shell wrapping a procedural cube-sphere planet.
    SphericalShell,
}

/// Normalized host callbacks invoked by WIT guest modules during a simulation tick.
pub trait GuestHostCallbacks: Send {
    /// Receives decoded, aligned, Z-order-clamped commands flushed from `submit-command-buffer`.
    ///
    /// Returns the number of applied commands or an error message surfaced to the guest.
    ///
    /// # Errors
    /// Returns a human-readable error string forwarded across the WIT boundary on rejection.
    fn on_command_batch(&mut self, commands: Vec<CommandRecord>) -> Result<u32, String>;

    /// Returns packed tick event bytes for `read-tick-events`.
    fn read_tick_events(&mut self) -> Vec<u8> {
        Vec::new()
    }

    /// Hints the spatial streaming scheduler to preload a `128 m` cell.
    fn request_cell_preload(&mut self, _cell: [i32; 3]) {}

    /// Spawns a new host entity and returns its opaque entity ID.
    fn spawn_entity(
        &mut self,
        _mesh: Option<AssetHash>,
        _shader: Option<AssetHash>,
        _pos: [f32; 3],
        _rot: [f32; 4],
        _scale: [f32; 3],
    ) -> u64;

    /// Returns the current deterministic simulation tick number.
    fn local_tick(&self) -> u32 {
        0
    }

    /// Queries an entity's authoritative hierarchical floating-origin coordinate
    /// `(cell: [i64; 3], local_m: [f64; 3])` (`vane:space-coord`).
    fn get_big_position(&self, _entity: u64) -> Option<([i64; 3], [f64; 3])> {
        None
    }

    /// Updates an entity's authoritative hierarchical floating-origin coordinate
    /// (`vane:space-coord`).
    fn set_big_position(&mut self, _entity: u64, _cell: [i64; 3], _local: [f64; 3]) {}

    /// Computes the single-precision displacement vector `(target - origin)` in meters
    /// (`vane:space-coord/relative-offset`).
    fn relative_offset(&self, _origin_entity: u64, _target_entity: u64) -> Option<[f32; 3]> {
        None
    }

    /// Server-only quota-enforced KV get (`None` if key absent).
    fn kv_get(&mut self, _scope: &str, _key: &str) -> Option<Vec<u8>> {
        None
    }

    /// Server-only quota-enforced KV put.
    ///
    /// # Errors
    /// Returns an error string if the key/value exceeds limits or storage quota is full.
    fn kv_put(&mut self, _scope: &str, _key: &str, _val: Vec<u8>) -> Result<(), String> {
        Err("storage backend not configured".to_owned())
    }

    /// Server-only quota-enforced KV delete.
    ///
    /// # Errors
    /// Returns an error string if storage deletion fails.
    fn kv_delete(&mut self, _scope: &str, _key: &str) -> Result<(), String> {
        Err("storage backend not configured".to_owned())
    }

    /// Reads the current streaming & rendering budget snapshot for `vane:game/stream-budget`.
    fn read_stream_budget(&self) -> StreamBudgetReading {
        StreamBudgetReading::default()
    }

    /// Casts a ray against physics layers (`vane:game/physics`).
    fn physics_raycast(
        &mut self,
        _origin: [f32; 3],
        _dir: [f32; 3],
        _max_dist: f32,
        _layer_mask: u32,
    ) -> Option<WitRayHit> {
        None
    }

    /// Applies an instantaneous linear impulse in `N*s` (`vane:game/physics`).
    fn physics_apply_impulse(&mut self, _entity: u64, _impulse: [f32; 3]) {}

    /// Applies an instantaneous angular impulse in `N*m*s` (`vane:game/physics`).
    fn physics_apply_angular_impulse(&mut self, _entity: u64, _torque_impulse: [f32; 3]) {}

    /// Sets desired virtual character velocity and jump trigger (`vane:game/physics`).
    fn physics_set_character_velocity(&mut self, _entity: u64, _vel: [f32; 3], _jump: bool) {}

    /// Upserts a sandboxed HUD node whose `z_order` has already been clamped below the host ceiling
    /// (`vane:game/ui`).
    ///
    /// # Errors
    /// Returns an error message if node capacity limits are exceeded or parent hierarchy is invalid.
    fn ui_upsert_hud_node(&mut self, _desc: WitUiNodeDesc) -> Result<(), String> {
        Ok(())
    }

    /// Attaches a sandboxed UI tree as a 3D diegetic panel onto a world entity (`vane:game/ui`).
    fn ui_attach_diegetic_panel(
        &mut self,
        _entity: u64,
        _root_node_id: u32,
        _width_m: f32,
        _height_m: f32,
    ) {
    }

    /// Removes a sandboxed UI node and its subtree (`vane:game/ui`).
    fn ui_remove_node(&mut self, _node_id: u32) {}

    /// Spawns a 2D sprite entity (`vane:game/scene-2d`).
    fn scene2d_spawn_sprite(
        &mut self,
        _texture: AssetHash,
        _shader: Option<AssetHash>,
        _pos: [f32; 2],
        _size: [f32; 2],
        _z_layer: f32,
    ) -> u64 {
        0
    }

    /// Loads a Tiled/chunked tilemap asset (`vane:game/scene-2d`).
    fn scene2d_spawn_tilemap(&mut self, _tilemap_asset: AssetHash, _origin: [f32; 2]) -> u64 {
        0
    }

    /// Applies a 2D rigid-body impulse via `bevy_rapier2d` (`vane:game/scene-2d`).
    fn scene2d_apply_impulse(&mut self, _entity: u64, _impulse: [f32; 2]) {}

    /// Drives a `bevy_tnua` + `oxijolt` character controller (`vane:game/character`).
    fn character_set_locomotion(&mut self, _entity: u64, _cmd: WitLocomotionCmd) {}

    /// Sets a world-space procedural IK effector target (`vane:game/character`).
    fn character_set_ik_target(
        &mut self,
        _entity: u64,
        _bone_slot: u16,
        _target_pos: [f32; 3],
        _weight: f32,
    ) {
    }

    /// Performs a server-authoritative lag-compensated hitbox raycast rewound up to `250 ms`
    /// (`vane:game/character`).
    fn character_combat_rewind_raycast(
        &mut self,
        _shooter_player: u64,
        _origin: [f32; 3],
        _dir: [f32; 3],
        _max_dist: f32,
        _rewind_ms: u16,
    ) -> Option<u64> {
        None
    }

    /// Queries deterministic Gerstner ocean height and surface normal (`vane:game/water`).
    fn water_sample_surface(&self, _x: f32, _z: f32) -> (f32, [f32; 3]) {
        (0.0, [0.0, 1.0, 0.0])
    }

    /// Configures multi-point buoyancy on a dynamic rigid body (`vane:game/water`).
    fn water_set_buoyancy_profile(
        &mut self,
        _entity: u64,
        _density_kg_m3: f32,
        _linear_drag: f32,
        _angular_drag: f32,
    ) {
    }

    /// Edits a single cell inside a destructible voxel volume (`vane:game/voxel`).
    fn voxel_set_voxel(&mut self, _volume_id: u32, _x: i32, _y: i32, _z: i32, _material_id: u16) {}

    /// Carves a spherical destruction crater in a voxel volume (`vane:game/voxel`).
    fn voxel_carve_sphere(
        &mut self,
        _volume_id: u32,
        _cx: f32,
        _cy: f32,
        _cz: f32,
        _radius_m: f32,
    ) {
    }

    /// Configures the local host-managed camera rig (`vane:game/camera`).
    fn camera_set_rig(
        &mut self,
        _mode: WitCameraRigMode,
        _target: u64,
        _local_offset: [f32; 3],
        _fov_deg: f32,
        _blend_secs: f32,
    ) {
    }

    /// Triggers a cosmetic non-rollback camera shake (`vane:game/camera`).
    fn camera_add_shake(&mut self, _intensity: f32, _duration_secs: f32) {}

    /// Reads an atomic Compare-And-Swap datastore record (`vane:game/platform`).
    fn platform_datastore_get(&mut self, _namespace: &str, _key: &str) -> Option<WitCasEntry> {
        None
    }

    /// Performs an atomic Compare-And-Swap datastore write (`vane:game/platform`).
    ///
    /// # Errors
    /// Returns a diagnostic string on network failure, permission denial, or CAS conflict.
    fn platform_datastore_cas_put(
        &mut self,
        _namespace: &str,
        _key: &str,
        _expected_version: u64,
        _value: Vec<u8>,
    ) -> Result<u64, String> {
        Err("platform datastore not connected".to_owned())
    }

    /// Enqueues a player/party into regional Elo matchmaking (`vane:game/platform`).
    ///
    /// # Errors
    /// Returns an error string if the control-plane matchmaking service is unavailable or rejects
    /// the request.
    fn platform_request_matchmake(
        &mut self,
        _world_id: &str,
        _region_hint: Option<&str>,
    ) -> Result<String, String> {
        Err("platform matchmaker not connected".to_owned())
    }

    /// Configures atmospheric scattering for the nearest planetary body (`vane:game/world-volumetrics`).
    fn volumetrics_set_planet_atmosphere(
        &mut self,
        _center: [f32; 3],
        _surface_radius_m: f32,
        _atmosphere_top_m: f32,
        _rayleigh_scale: f32,
        _mie_scale: f32,
    ) {
    }

    /// Configures temporal raymarched cloud layers (`vane:game/world-volumetrics`).
    fn volumetrics_set_cloud_layer(
        &mut self,
        _mode: WitCloudMode,
        _altitude_min_m: f32,
        _altitude_max_m: f32,
        _coverage: f32,
        _density: f32,
    ) {
    }

    /// Spawns a local HDR fire/smoke froxel volume (`vane:game/world-volumetrics`).
    fn volumetrics_spawn_local_volume(
        &mut self,
        _pos: [f32; 3],
        _radius_m: f32,
        _temperature_k: f32,
        _smoke_density: f32,
        _lifetime_secs: f32,
    ) {
    }

    /// Carves a deterministic cavity through active local smoke volumes (`vane:game/world-volumetrics`).
    fn volumetrics_carve_smoke_volume(
        &mut self,
        _pos: [f32; 3],
        _velocity: [f32; 3],
        _radius_m: f32,
    ) {
    }
}

/// Recording no-op host callback implementation used in headless verification and benchmarks.
#[derive(Debug, Default)]
pub struct NullHostCallbacks {
    next_entity_id: u64,
    /// Current tick counter.
    pub tick: u32,
    /// Recorded command batches flushed by the guest.
    pub recorded_commands: Vec<CommandRecord>,
    /// Recorded cell preload requests.
    pub preload_requests: Vec<[i32; 3]>,
    /// In-memory server KV map for tests.
    pub kv_store: BTreeMap<(String, String), Vec<u8>>,
    /// In-memory hierarchical coordinates `(cell, local)` for tests.
    pub big_positions: BTreeMap<u64, ([i64; 3], [f64; 3])>,
}

impl GuestHostCallbacks for NullHostCallbacks {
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
        self.next_entity_id += 1;
        self.next_entity_id
    }

    fn local_tick(&self) -> u32 {
        self.tick
    }

    fn get_big_position(&self, entity: u64) -> Option<([i64; 3], [f64; 3])> {
        self.big_positions.get(&entity).copied()
    }

    fn set_big_position(&mut self, entity: u64, cell: [i64; 3], local: [f64; 3]) {
        self.big_positions.insert(entity, (cell, local));
    }

    fn relative_offset(&self, origin_entity: u64, target_entity: u64) -> Option<[f32; 3]> {
        let (oc, ol) = *self.big_positions.get(&origin_entity)?;
        let (tc, tl) = *self.big_positions.get(&target_entity)?;
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        Some([
            ((tc[0] - oc[0]) as f64 * 2_000.0 + (tl[0] - ol[0])) as f32,
            ((tc[1] - oc[1]) as f64 * 2_000.0 + (tl[1] - ol[1])) as f32,
            ((tc[2] - oc[2]) as f64 * 2_000.0 + (tl[2] - ol[2])) as f32,
        ])
    }

    fn kv_get(&mut self, scope: &str, key: &str) -> Option<Vec<u8>> {
        self.kv_store
            .get(&(scope.to_owned(), key.to_owned()))
            .cloned()
    }

    fn kv_put(&mut self, scope: &str, key: &str, val: Vec<u8>) -> Result<(), String> {
        self.kv_store
            .insert((scope.to_owned(), key.to_owned()), val);
        Ok(())
    }

    fn kv_delete(&mut self, scope: &str, key: &str) -> Result<(), String> {
        self.kv_store.remove(&(scope.to_owned(), key.to_owned()));
        Ok(())
    }
}
