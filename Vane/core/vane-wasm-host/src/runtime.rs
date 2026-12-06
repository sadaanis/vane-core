//! Sandboxed Wasmtime guest instance implementing [`vane_traits::WasmHost`].

use vane_protocol::{AssetHash, CommandBufferDecoder, MAX_GUEST_UI_Z_ORDER};
use vane_traits::{GuestRole, WasmHost, WasmHostError};
use wasmtime::component::{Component, Linker};
use wasmtime::{Store, StoreLimits, Trap};
use wasmtime_wasi::{ResourceTable, WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

use crate::bindings::{client_world, server_world};
use crate::callbacks::{
    GuestHostCallbacks, WitCameraRigMode, WitCloudMode, WitLocomotionCmd, WitUiFlexDirection,
    WitUiNodeDesc,
};
use crate::engine::VaneWasmEngine;
use crate::limits::VaneResourceQuotas;

/// Per-instance host state owned by the Wasmtime [`Store`].
pub struct GuestStoreState {
    limits: StoreLimits,
    wasi: WasiCtx,
    table: ResourceTable,
    role: GuestRole,
    callbacks: Box<dyn GuestHostCallbacks>,
}

impl GuestStoreState {
    fn new(
        role: GuestRole,
        quotas: VaneResourceQuotas,
        callbacks: Box<dyn GuestHostCallbacks>,
    ) -> Self {
        // Locked-down WASI context: zero filesystem preopens, zero network sockets, zero env vars.
        let wasi = WasiCtxBuilder::new().build();
        Self {
            limits: quotas.into_store_limits(),
            wasi,
            table: ResourceTable::new(),
            role,
            callbacks,
        }
    }

    /// Returns a reference to the underlying [`GuestHostCallbacks`].
    pub fn callbacks(&self) -> &dyn GuestHostCallbacks {
        &*self.callbacks
    }

    /// Returns a mutable reference to the underlying [`GuestHostCallbacks`].
    pub fn callbacks_mut(&mut self) -> &mut dyn GuestHostCallbacks {
        &mut *self.callbacks
    }
}

impl WasiView for GuestStoreState {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.wasi,
            table: &mut self.table,
        }
    }
}

macro_rules! impl_shared_host_traits {
    ($mod_root:ident) => {
        impl $mod_root::vane::game::types::Host for GuestStoreState {}

        impl $mod_root::vane::game::world::Host for GuestStoreState {
            fn submit_command_buffer(&mut self, cmd_bytes: Vec<u8>) -> Result<u32, String> {
                let decoded =
                    CommandBufferDecoder::decode_all(&cmd_bytes).map_err(|err| err.to_string())?;
                self.callbacks.on_command_batch(decoded)
            }

            fn read_tick_events(&mut self) -> Vec<u8> {
                self.callbacks.read_tick_events()
            }

            fn request_cell_preload(&mut self, cell_x: i32, cell_y: i32, cell_z: i32) {
                self.callbacks
                    .request_cell_preload([cell_x, cell_y, cell_z]);
            }

            fn spawn_entity(
                &mut self,
                mesh: Option<$mod_root::vane::game::types::AssetHash>,
                shader: Option<$mod_root::vane::game::types::AssetHash>,
                xform: $mod_root::vane::game::types::Transform,
            ) -> u64 {
                self.callbacks.spawn_entity(
                    mesh.map(AssetHash::from_wit_tuple),
                    shader.map(AssetHash::from_wit_tuple),
                    [xform.pos.x, xform.pos.y, xform.pos.z],
                    [xform.rot.x, xform.rot.y, xform.rot.z, xform.rot.w],
                    [xform.scale.x, xform.scale.y, xform.scale.z],
                )
            }
        }

        impl $mod_root::vane::game::physics::Host for GuestStoreState {
            fn raycast(
                &mut self,
                origin: $mod_root::vane::game::types::Vec3,
                dir: $mod_root::vane::game::types::Vec3,
                max_dist: f32,
                layer_mask: u32,
            ) -> Option<$mod_root::vane::game::physics::RayHit> {
                self.callbacks
                    .physics_raycast(
                        [origin.x, origin.y, origin.z],
                        [dir.x, dir.y, dir.z],
                        max_dist,
                        layer_mask,
                    )
                    .map(|hit| $mod_root::vane::game::physics::RayHit {
                        entity: hit.entity,
                        point: $mod_root::vane::game::types::Vec3 {
                            x: hit.point[0],
                            y: hit.point[1],
                            z: hit.point[2],
                        },
                        normal: $mod_root::vane::game::types::Vec3 {
                            x: hit.normal[0],
                            y: hit.normal[1],
                            z: hit.normal[2],
                        },
                        fraction: hit.fraction,
                    })
            }

            fn apply_impulse(&mut self, entity: u64, impulse: $mod_root::vane::game::types::Vec3) {
                self.callbacks
                    .physics_apply_impulse(entity, [impulse.x, impulse.y, impulse.z]);
            }

            fn apply_angular_impulse(
                &mut self,
                entity: u64,
                torque_impulse: $mod_root::vane::game::types::Vec3,
            ) {
                self.callbacks.physics_apply_angular_impulse(
                    entity,
                    [torque_impulse.x, torque_impulse.y, torque_impulse.z],
                );
            }

            fn set_character_velocity(
                &mut self,
                entity: u64,
                vel: $mod_root::vane::game::types::Vec3,
                jump: bool,
            ) {
                self.callbacks
                    .physics_set_character_velocity(entity, [vel.x, vel.y, vel.z], jump);
            }
        }

        impl $mod_root::vane::game::net::Host for GuestStoreState {
            fn send_rpc(
                &mut self,
                _target_player: Option<u64>,
                _ch: $mod_root::vane::game::net::Channel,
                _tag: u16,
                _payload: Vec<u8>,
            ) {
            }

            fn poll_rpcs(&mut self) -> Vec<(u64, u16, Vec<u8>)> {
                Vec::new()
            }

            fn local_tick(&mut self) -> u32 {
                self.callbacks.local_tick()
            }

            fn entity_owner(&mut self, _entity: u64) -> Option<u64> {
                None
            }
        }

        impl $mod_root::vane::game::input::Host for GuestStoreState {
            fn read_input_frame(
                &mut self,
                _player_id: u64,
            ) -> Option<$mod_root::vane::game::input::InputFrame> {
                None
            }
        }

        impl $mod_root::vane::game::space_coord::Host for GuestStoreState {
            fn get_big_position(
                &mut self,
                entity: u64,
            ) -> Option<$mod_root::vane::game::space_coord::BigPosition> {
                self.callbacks
                    .get_big_position(entity)
                    .map(
                        |(cell, local)| $mod_root::vane::game::space_coord::BigPosition {
                            cell_x: cell[0],
                            cell_y: cell[1],
                            cell_z: cell[2],
                            local_x: local[0],
                            local_y: local[1],
                            local_z: local[2],
                        },
                    )
            }

            fn set_big_position(
                &mut self,
                entity: u64,
                pos: $mod_root::vane::game::space_coord::BigPosition,
            ) {
                self.callbacks.set_big_position(
                    entity,
                    [pos.cell_x, pos.cell_y, pos.cell_z],
                    [pos.local_x, pos.local_y, pos.local_z],
                );
            }

            fn relative_offset(
                &mut self,
                origin_entity: u64,
                target_entity: u64,
            ) -> Option<$mod_root::vane::game::types::Vec3> {
                self.callbacks
                    .relative_offset(origin_entity, target_entity)
                    .map(|[x, y, z]| $mod_root::vane::game::types::Vec3 { x, y, z })
            }
        }

        impl $mod_root::vane::game::world_volumetrics::Host for GuestStoreState {
            fn set_planet_atmosphere(
                &mut self,
                center: $mod_root::vane::game::types::Vec3,
                surface_radius_m: f32,
                atmosphere_top_m: f32,
                rayleigh_scale: f32,
                mie_scale: f32,
            ) {
                self.callbacks.volumetrics_set_planet_atmosphere(
                    [center.x, center.y, center.z],
                    surface_radius_m,
                    atmosphere_top_m,
                    rayleigh_scale,
                    mie_scale,
                );
            }

            fn set_cloud_layer(
                &mut self,
                mode: $mod_root::vane::game::world_volumetrics::CloudMode,
                altitude_min_m: f32,
                altitude_max_m: f32,
                coverage: f32,
                density: f32,
            ) {
                let mapped_mode = match mode {
                    $mod_root::vane::game::world_volumetrics::CloudMode::Planar => {
                        WitCloudMode::Planar
                    }
                    $mod_root::vane::game::world_volumetrics::CloudMode::SphericalShell => {
                        WitCloudMode::SphericalShell
                    }
                };
                self.callbacks.volumetrics_set_cloud_layer(
                    mapped_mode,
                    altitude_min_m,
                    altitude_max_m,
                    coverage,
                    density,
                );
            }

            fn spawn_local_volume(
                &mut self,
                pos: $mod_root::vane::game::types::Vec3,
                radius_m: f32,
                temperature_k: f32,
                smoke_density: f32,
                lifetime_secs: f32,
            ) {
                self.callbacks.volumetrics_spawn_local_volume(
                    [pos.x, pos.y, pos.z],
                    radius_m,
                    temperature_k,
                    smoke_density,
                    lifetime_secs,
                );
            }

            fn carve_smoke_volume(
                &mut self,
                pos: $mod_root::vane::game::types::Vec3,
                velocity: $mod_root::vane::game::types::Vec3,
                radius_m: f32,
            ) {
                self.callbacks.volumetrics_carve_smoke_volume(
                    [pos.x, pos.y, pos.z],
                    [velocity.x, velocity.y, velocity.z],
                    radius_m,
                );
            }
        }

        impl $mod_root::vane::game::ui::Host for GuestStoreState {
            fn upsert_hud_node(
                &mut self,
                desc: $mod_root::vane::game::ui::UiNodeDesc,
            ) -> Result<(), String> {
                // Enforce strict Z-order ceiling below host top-camera platform chrome.
                let clamped_z = desc
                    .z_order
                    .clamp(-MAX_GUEST_UI_Z_ORDER, MAX_GUEST_UI_Z_ORDER);
                let direction = match desc.direction {
                    $mod_root::vane::game::ui::FlexDirection::Row => WitUiFlexDirection::Row,
                    $mod_root::vane::game::ui::FlexDirection::Column => WitUiFlexDirection::Column,
                };
                self.callbacks.ui_upsert_hud_node(WitUiNodeDesc {
                    node_id: desc.node_id,
                    parent_id: desc.parent_id,
                    direction,
                    size: [desc.size.x, desc.size.y],
                    z_order: clamped_z,
                    text: desc.text,
                    rgba_hex: desc.rgba_hex,
                })
            }

            fn attach_diegetic_panel(
                &mut self,
                entity: u64,
                root_node_id: u32,
                width_m: f32,
                height_m: f32,
            ) {
                self.callbacks
                    .ui_attach_diegetic_panel(entity, root_node_id, width_m, height_m);
            }

            fn remove_ui_node(&mut self, node_id: u32) {
                self.callbacks.ui_remove_node(node_id);
            }
        }

        impl $mod_root::vane::game::scene_2d::Host for GuestStoreState {
            fn spawn_sprite(
                &mut self,
                texture: $mod_root::vane::game::types::AssetHash,
                shader: Option<$mod_root::vane::game::types::AssetHash>,
                pos: $mod_root::vane::game::types::Vec2,
                size: $mod_root::vane::game::types::Vec2,
                z_layer: f32,
            ) -> u64 {
                self.callbacks.scene2d_spawn_sprite(
                    AssetHash::from_wit_tuple(texture),
                    shader.map(AssetHash::from_wit_tuple),
                    [pos.x, pos.y],
                    [size.x, size.y],
                    z_layer,
                )
            }

            fn spawn_tilemap(
                &mut self,
                tilemap_asset: $mod_root::vane::game::types::AssetHash,
                origin: $mod_root::vane::game::types::Vec2,
            ) -> u64 {
                self.callbacks.scene2d_spawn_tilemap(
                    AssetHash::from_wit_tuple(tilemap_asset),
                    [origin.x, origin.y],
                )
            }

            fn apply_impulse_2d(
                &mut self,
                entity: u64,
                impulse: $mod_root::vane::game::types::Vec2,
            ) {
                self.callbacks
                    .scene2d_apply_impulse(entity, [impulse.x, impulse.y]);
            }
        }

        impl $mod_root::vane::game::character::Host for GuestStoreState {
            fn set_locomotion(
                &mut self,
                entity: u64,
                cmd: $mod_root::vane::game::character::LocomotionCmd,
            ) {
                self.callbacks.character_set_locomotion(
                    entity,
                    WitLocomotionCmd {
                        desired_velocity: [
                            cmd.desired_velocity.x,
                            cmd.desired_velocity.y,
                            cmd.desired_velocity.z,
                        ],
                        desired_forward: [
                            cmd.desired_forward.x,
                            cmd.desired_forward.y,
                            cmd.desired_forward.z,
                        ],
                        jump: cmd.jump,
                        crouch: cmd.crouch,
                    },
                );
            }

            fn set_ik_target(
                &mut self,
                entity: u64,
                bone_slot: u16,
                target_pos: $mod_root::vane::game::types::Vec3,
                weight: f32,
            ) {
                self.callbacks.character_set_ik_target(
                    entity,
                    bone_slot,
                    [target_pos.x, target_pos.y, target_pos.z],
                    weight,
                );
            }

            fn combat_rewind_raycast(
                &mut self,
                shooter_player: u64,
                origin: $mod_root::vane::game::types::Vec3,
                dir: $mod_root::vane::game::types::Vec3,
                max_dist: f32,
                rewind_ms: u16,
            ) -> Option<u64> {
                self.callbacks.character_combat_rewind_raycast(
                    shooter_player,
                    [origin.x, origin.y, origin.z],
                    [dir.x, dir.y, dir.z],
                    max_dist,
                    rewind_ms,
                )
            }
        }

        impl $mod_root::vane::game::water::Host for GuestStoreState {
            fn sample_water_surface(
                &mut self,
                x: f32,
                z: f32,
            ) -> (f32, $mod_root::vane::game::types::Vec3) {
                let (h, n) = self.callbacks.water_sample_surface(x, z);
                (
                    h,
                    $mod_root::vane::game::types::Vec3 {
                        x: n[0],
                        y: n[1],
                        z: n[2],
                    },
                )
            }

            fn set_buoyancy_profile(
                &mut self,
                entity: u64,
                density_kg_m3: f32,
                linear_drag: f32,
                angular_drag: f32,
            ) {
                self.callbacks.water_set_buoyancy_profile(
                    entity,
                    density_kg_m3,
                    linear_drag,
                    angular_drag,
                );
            }
        }

        impl $mod_root::vane::game::voxel::Host for GuestStoreState {
            fn set_voxel(&mut self, volume_id: u32, x: i32, y: i32, z: i32, material_id: u16) {
                self.callbacks
                    .voxel_set_voxel(volume_id, x, y, z, material_id);
            }

            fn carve_sphere(&mut self, volume_id: u32, cx: f32, cy: f32, cz: f32, radius_m: f32) {
                self.callbacks
                    .voxel_carve_sphere(volume_id, cx, cy, cz, radius_m);
            }
        }

        impl $mod_root::vane::game::camera::Host for GuestStoreState {
            fn set_camera_rig(
                &mut self,
                mode: $mod_root::vane::game::camera::CameraRigMode,
                target: u64,
                local_offset: $mod_root::vane::game::types::Vec3,
                fov_deg: f32,
                blend_secs: f32,
            ) {
                let rig = match mode {
                    $mod_root::vane::game::camera::CameraRigMode::FirstPerson => {
                        WitCameraRigMode::FirstPerson
                    }
                    $mod_root::vane::game::camera::CameraRigMode::ThirdPersonSpring => {
                        WitCameraRigMode::ThirdPersonSpring
                    }
                    $mod_root::vane::game::camera::CameraRigMode::Cockpit6dof => {
                        WitCameraRigMode::Cockpit6Dof
                    }
                    $mod_root::vane::game::camera::CameraRigMode::OrbitalChase => {
                        WitCameraRigMode::OrbitalChase
                    }
                    $mod_root::vane::game::camera::CameraRigMode::SplineRail => {
                        WitCameraRigMode::SplineRail
                    }
                };
                self.callbacks.camera_set_rig(
                    rig,
                    target,
                    [local_offset.x, local_offset.y, local_offset.z],
                    fov_deg,
                    blend_secs,
                );
            }

            fn add_camera_shake(&mut self, intensity: f32, duration_secs: f32) {
                self.callbacks.camera_add_shake(intensity, duration_secs);
            }
        }

        impl $mod_root::vane::game::platform::Host for GuestStoreState {
            fn datastore_get(
                &mut self,
                namespace: String,
                key: String,
            ) -> Option<$mod_root::vane::game::platform::CasEntry> {
                self.callbacks
                    .platform_datastore_get(&namespace, &key)
                    .map(|entry| $mod_root::vane::game::platform::CasEntry {
                        version: entry.version,
                        value: entry.value,
                    })
            }

            fn datastore_cas_put(
                &mut self,
                namespace: String,
                key: String,
                expected_version: u64,
                value: Vec<u8>,
            ) -> Result<u64, String> {
                self.callbacks
                    .platform_datastore_cas_put(&namespace, &key, expected_version, value)
            }

            fn request_matchmake(
                &mut self,
                world_id: String,
                region_hint: Option<String>,
            ) -> Result<String, String> {
                self.callbacks
                    .platform_request_matchmake(&world_id, region_hint.as_deref())
            }
        }

        impl $mod_root::vane::game::stream_budget::Host for GuestStoreState {
            fn read_budget_snapshot(
                &mut self,
            ) -> $mod_root::vane::game::stream_budget::BudgetSnapshot {
                let s = self.callbacks.read_stream_budget();
                $mod_root::vane::game::stream_budget::BudgetSnapshot {
                    vram_used_mb: s.vram_used_mb,
                    vram_budget_mb: s.vram_budget_mb,
                    active_draw_calls: s.active_draw_calls,
                    max_draw_calls: s.max_draw_calls,
                    foveal_bandwidth_kbps: s.foveal_bandwidth_kbps,
                    pending_p0_chunks: s.pending_p0_chunks,
                }
            }
        }
    };
}

impl_shared_host_traits!(client_world);
impl_shared_host_traits!(server_world);

// SECURITY BOUNDARY: `storage::Host` is implemented ONLY on `server_world`, never `client_world`.
impl server_world::vane::game::storage::Host for GuestStoreState {
    fn kv_get(&mut self, scope: String, key: String) -> Option<Vec<u8>> {
        if self.role != GuestRole::Server {
            return None;
        }
        self.callbacks.kv_get(&scope, &key)
    }

    fn kv_put(&mut self, scope: String, key: String, val: Vec<u8>) -> Result<(), String> {
        if self.role != GuestRole::Server {
            return Err("storage is forbidden on client guest modules".to_owned());
        }
        self.callbacks.kv_put(&scope, &key, val)
    }

    fn kv_delete(&mut self, scope: String, key: String) -> Result<(), String> {
        if self.role != GuestRole::Server {
            return Err("storage is forbidden on client guest modules".to_owned());
        }
        self.callbacks.kv_delete(&scope, &key)
    }
}

enum BoundInstance {
    Client(client_world::GuestModule),
    Server(server_world::ServerGuestModule),
}

/// Live sandboxed Wasmtime component instance implementing [`WasmHost`].
pub struct WasmtimeGuestHost {
    store: Store<GuestStoreState>,
    instance: BoundInstance,
    max_rollback_bytes: usize,
}

impl WasmtimeGuestHost {
    /// Instantiates a compiled Wasm component under the requested [`GuestRole`] and [`VaneResourceQuotas`].
    ///
    /// # Errors
    /// Returns [`WasmHostError::UnauthorizedCapability`] if a `Client` component imports
    /// server-only `vane:game/storage`, or [`WasmHostError::Runtime`] on link/instantiation failure.
    pub fn instantiate(
        engine: &VaneWasmEngine,
        component: &Component,
        role: GuestRole,
        quotas: VaneResourceQuotas,
        callbacks: Box<dyn GuestHostCallbacks>,
    ) -> Result<Self, WasmHostError> {
        let mut store = Store::new(
            engine.inner(),
            GuestStoreState::new(role, quotas, callbacks),
        );
        store.limiter(|state| &mut state.limits);
        store.epoch_deadline_trap();
        // Generous 250 ms one-shot startup budget for component instantiation.
        store.set_epoch_deadline(250);

        let mut linker = Linker::new(engine.inner());
        wasmtime_wasi::p2::add_to_linker_sync(&mut linker)
            .map_err(|err| WasmHostError::Runtime(format!("wasi linker setup failed: {err}")))?;

        let instance = match role {
            GuestRole::Client => {
                client_world::GuestModule::add_to_linker::<_, wasmtime::component::HasSelf<_>>(
                    &mut linker,
                    |state| state,
                )
                .map_err(|err| WasmHostError::Runtime(err.to_string()))?;

                let inst = client_world::GuestModule::instantiate(&mut store, component, &linker)
                    .map_err(classify_instantiation_error)?;
                BoundInstance::Client(inst)
            }
            GuestRole::Server => {
                server_world::ServerGuestModule::add_to_linker::<_, wasmtime::component::HasSelf<_>>(
                    &mut linker,
                    |state| state,
                )
                .map_err(|err| WasmHostError::Runtime(err.to_string()))?;

                let inst =
                    server_world::ServerGuestModule::instantiate(&mut store, component, &linker)
                        .map_err(classify_instantiation_error)?;
                BoundInstance::Server(inst)
            }
        };

        Ok(Self {
            store,
            instance,
            max_rollback_bytes: quotas.effective_rollback_cap(),
        })
    }

    /// Borrows the store's [`GuestStoreState`] to inspect recorded callbacks or metrics.
    pub fn state(&self) -> &GuestStoreState {
        self.store.data()
    }

    /// Mutably borrows the store's [`GuestStoreState`].
    pub fn state_mut(&mut self) -> &mut GuestStoreState {
        self.store.data_mut()
    }

    fn arm_deadline(&mut self, budget_ms: u64) {
        self.store.set_epoch_deadline(budget_ms.max(1));
    }
}

impl WasmHost for WasmtimeGuestHost {
    fn init(&mut self, world_seed: u64, budget_ms: u64) -> Result<(), WasmHostError> {
        self.arm_deadline(budget_ms);
        let res = match &self.instance {
            BoundInstance::Client(m) => m.call_init(&mut self.store, world_seed),
            BoundInstance::Server(m) => m.call_init(&mut self.store, world_seed),
        };
        res.map_err(|err| classify_call_error(err, budget_ms))
    }

    fn tick(&mut self, tick_index: u32, dt_secs: f32, budget_ms: u64) -> Result<(), WasmHostError> {
        self.arm_deadline(budget_ms);
        let res = match &self.instance {
            BoundInstance::Client(m) => m.call_tick(&mut self.store, tick_index, dt_secs),
            BoundInstance::Server(m) => m.call_tick(&mut self.store, tick_index, dt_secs),
        };
        res.map_err(|err| classify_call_error(err, budget_ms))
    }

    fn save_rollback_state(
        &mut self,
        entity_id: u64,
        budget_ms: u64,
    ) -> Result<Vec<u8>, WasmHostError> {
        self.arm_deadline(budget_ms);
        let bytes = match &self.instance {
            BoundInstance::Client(m) => m.call_save_rollback_state(&mut self.store, entity_id),
            BoundInstance::Server(m) => m.call_save_rollback_state(&mut self.store, entity_id),
        }
        .map_err(|err| classify_call_error(err, budget_ms))?;

        if bytes.len() > self.max_rollback_bytes {
            return Err(WasmHostError::RollbackCapExceeded {
                actual: bytes.len(),
                max: self.max_rollback_bytes,
            });
        }
        Ok(bytes)
    }

    fn load_rollback_state(
        &mut self,
        entity_id: u64,
        bytes: &[u8],
        budget_ms: u64,
    ) -> Result<(), WasmHostError> {
        if bytes.len() > self.max_rollback_bytes {
            return Err(WasmHostError::RollbackCapExceeded {
                actual: bytes.len(),
                max: self.max_rollback_bytes,
            });
        }
        self.arm_deadline(budget_ms);
        let res = match &self.instance {
            BoundInstance::Client(m) => {
                m.call_load_rollback_state(&mut self.store, entity_id, bytes)
            }
            BoundInstance::Server(m) => {
                m.call_load_rollback_state(&mut self.store, entity_id, bytes)
            }
        };
        res.map_err(|err| classify_call_error(err, budget_ms))
    }
}

fn classify_instantiation_error(err: wasmtime::Error) -> WasmHostError {
    let msg = err.to_string();
    if msg.contains("vane:game/storage") || msg.contains("matching implementation of interface") {
        WasmHostError::UnauthorizedCapability(msg)
    } else if msg.contains("memory") && msg.contains("limit") {
        WasmHostError::ResourceLimitExceeded(msg)
    } else {
        WasmHostError::Runtime(msg)
    }
}

fn classify_call_error(err: wasmtime::Error, budget_ms: u64) -> WasmHostError {
    if let Some(trap) = err.downcast_ref::<Trap>()
        && *trap == Trap::Interrupt
    {
        return WasmHostError::EpochInterrupted { budget_ms };
    }
    let msg = err.to_string();
    if msg.contains("epoch") || msg.contains("interrupt") {
        WasmHostError::EpochInterrupted { budget_ms }
    } else if msg.contains("memory") || msg.contains("allocation") || msg.contains("limit") {
        WasmHostError::ResourceLimitExceeded(msg)
    } else {
        WasmHostError::Runtime(msg)
    }
}
