//! Sandboxed Wasmtime guest instance implementing [`vane_traits::WasmHost`].

use vane_protocol::{AssetHash, CommandBufferDecoder, MAX_GUEST_UI_Z_ORDER};
use vane_traits::{GuestRole, WasmHost, WasmHostError};
use wasmtime::component::{Component, Linker};
use wasmtime::{Store, StoreLimits, Trap};
use wasmtime_wasi::{ResourceTable, WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

use crate::bindings::{client_world, server_world};
use crate::callbacks::GuestHostCallbacks;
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
                _origin: $mod_root::vane::game::types::Vec3,
                _dir: $mod_root::vane::game::types::Vec3,
                _max_dist: f32,
                _layer_mask: u32,
            ) -> Option<$mod_root::vane::game::physics::RayHit> {
                None
            }

            fn apply_impulse(
                &mut self,
                _entity: u64,
                _impulse: $mod_root::vane::game::types::Vec3,
            ) {
            }

            fn apply_angular_impulse(
                &mut self,
                _entity: u64,
                _torque_impulse: $mod_root::vane::game::types::Vec3,
            ) {
            }

            fn set_character_velocity(
                &mut self,
                _entity: u64,
                _vel: $mod_root::vane::game::types::Vec3,
                _jump: bool,
            ) {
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
                _center: $mod_root::vane::game::types::Vec3,
                _surface_radius_m: f32,
                _atmosphere_top_m: f32,
                _rayleigh_scale: f32,
                _mie_scale: f32,
            ) {
            }

            fn set_cloud_layer(
                &mut self,
                _mode: $mod_root::vane::game::world_volumetrics::CloudMode,
                _altitude_min_m: f32,
                _altitude_max_m: f32,
                _coverage: f32,
                _density: f32,
            ) {
            }

            fn spawn_local_volume(
                &mut self,
                _pos: $mod_root::vane::game::types::Vec3,
                _radius_m: f32,
                _temperature_k: f32,
                _smoke_density: f32,
                _lifetime_secs: f32,
            ) {
            }

            fn carve_smoke_volume(
                &mut self,
                _pos: $mod_root::vane::game::types::Vec3,
                _velocity: $mod_root::vane::game::types::Vec3,
                _radius_m: f32,
            ) {
            }
        }

        impl $mod_root::vane::game::ui::Host for GuestStoreState {
            fn upsert_hud_node(
                &mut self,
                desc: $mod_root::vane::game::ui::UiNodeDesc,
            ) -> Result<(), String> {
                // Enforce strict Z-order ceiling below host top-camera platform chrome.
                let _clamped_z = desc
                    .z_order
                    .clamp(-MAX_GUEST_UI_Z_ORDER, MAX_GUEST_UI_Z_ORDER);
                Ok(())
            }

            fn attach_diegetic_panel(
                &mut self,
                _entity: u64,
                _root_node_id: u32,
                _width_m: f32,
                _height_m: f32,
            ) {
            }

            fn remove_ui_node(&mut self, _node_id: u32) {}
        }

        impl $mod_root::vane::game::scene_2d::Host for GuestStoreState {
            fn spawn_sprite(
                &mut self,
                _texture: $mod_root::vane::game::types::AssetHash,
                _shader: Option<$mod_root::vane::game::types::AssetHash>,
                _pos: $mod_root::vane::game::types::Vec2,
                _size: $mod_root::vane::game::types::Vec2,
                _z_layer: f32,
            ) -> u64 {
                0
            }

            fn spawn_tilemap(
                &mut self,
                _tilemap_asset: $mod_root::vane::game::types::AssetHash,
                _origin: $mod_root::vane::game::types::Vec2,
            ) -> u64 {
                0
            }

            fn apply_impulse_2d(
                &mut self,
                _entity: u64,
                _impulse: $mod_root::vane::game::types::Vec2,
            ) {
            }
        }

        impl $mod_root::vane::game::character::Host for GuestStoreState {
            fn set_locomotion(
                &mut self,
                _entity: u64,
                _cmd: $mod_root::vane::game::character::LocomotionCmd,
            ) {
            }

            fn set_ik_target(
                &mut self,
                _entity: u64,
                _bone_slot: u16,
                _target_pos: $mod_root::vane::game::types::Vec3,
                _weight: f32,
            ) {
            }

            fn combat_rewind_raycast(
                &mut self,
                _shooter_player: u64,
                _origin: $mod_root::vane::game::types::Vec3,
                _dir: $mod_root::vane::game::types::Vec3,
                _max_dist: f32,
                _rewind_ms: u16,
            ) -> Option<u64> {
                None
            }
        }

        impl $mod_root::vane::game::water::Host for GuestStoreState {
            fn sample_water_surface(
                &mut self,
                _x: f32,
                _z: f32,
            ) -> (f32, $mod_root::vane::game::types::Vec3) {
                (
                    0.0,
                    $mod_root::vane::game::types::Vec3 {
                        x: 0.0,
                        y: 1.0,
                        z: 0.0,
                    },
                )
            }

            fn set_buoyancy_profile(
                &mut self,
                _entity: u64,
                _density_kg_m3: f32,
                _linear_drag: f32,
                _angular_drag: f32,
            ) {
            }
        }

        impl $mod_root::vane::game::voxel::Host for GuestStoreState {
            fn set_voxel(&mut self, _volume_id: u32, _x: i32, _y: i32, _z: i32, _material_id: u16) {
            }

            fn carve_sphere(
                &mut self,
                _volume_id: u32,
                _cx: f32,
                _cy: f32,
                _cz: f32,
                _radius_m: f32,
            ) {
            }
        }

        impl $mod_root::vane::game::camera::Host for GuestStoreState {
            fn set_camera_rig(
                &mut self,
                _mode: $mod_root::vane::game::camera::CameraRigMode,
                _target: u64,
                _local_offset: $mod_root::vane::game::types::Vec3,
                _fov_deg: f32,
                _blend_secs: f32,
            ) {
            }

            fn add_camera_shake(&mut self, _intensity: f32, _duration_secs: f32) {}
        }

        impl $mod_root::vane::game::platform::Host for GuestStoreState {
            fn datastore_get(
                &mut self,
                _namespace: String,
                _key: String,
            ) -> Option<$mod_root::vane::game::platform::CasEntry> {
                None
            }

            fn datastore_cas_put(
                &mut self,
                _namespace: String,
                _key: String,
                _expected_version: u64,
                _value: Vec<u8>,
            ) -> Result<u64, String> {
                Err("platform datastore not connected".to_owned())
            }

            fn request_matchmake(
                &mut self,
                _world_id: String,
                _region_hint: Option<String>,
            ) -> Result<String, String> {
                Err("platform matchmaker not connected".to_owned())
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
