//! Live server-side [`GuestHostCallbacks`] bridging `server.wasm` WIT calls directly into
//! [`RedbWorldStore`] (`vane:game/storage`) and [`PhysicsBubbleRegistry`] (`vane:space-coord`).

use std::sync::{Arc, Mutex};

use glam::{DVec3, Quat};
use vane_physics::{PhysicsBubbleRegistry, VaneBigPosition};
use vane_protocol::{AssetHash, CommandRecord, SaveScope};
use vane_wasm_host::GuestHostCallbacks;

use crate::storage::RedbWorldStore;

/// Live server-side WIT callback bridge enforcing world-scoped `redb` ACID persistence and
/// fixed-anchor `big_space` / `oxijolt` bubble coordinates.
pub struct ServerHostCallbacks {
    world_id: String,
    default_schema_v: u32,
    tick: u32,
    next_entity_id: u64,
    store: Arc<RedbWorldStore>,
    bubbles: Arc<Mutex<PhysicsBubbleRegistry>>,
    recorded_commands: Vec<CommandRecord>,
}

impl ServerHostCallbacks {
    /// Creates a new live server callback adapter bound to `world_id`, `store`, and `bubbles`.
    pub fn new(
        world_id: impl Into<String>,
        default_schema_v: u32,
        store: Arc<RedbWorldStore>,
        bubbles: Arc<Mutex<PhysicsBubbleRegistry>>,
    ) -> Self {
        Self {
            world_id: world_id.into(),
            default_schema_v,
            tick: 0,
            next_entity_id: 10_000,
            store,
            bubbles,
            recorded_commands: Vec::new(),
        }
    }

    /// Updates the current authoritative simulation tick visible to `server.wasm`.
    pub const fn set_tick(&mut self, tick: u32) {
        self.tick = tick;
    }

    fn parse_scope(scope: &str) -> SaveScope {
        if scope.is_empty() || scope == "global" {
            SaveScope::Global
        } else if let Some(player) = scope.strip_prefix("player:") {
            SaveScope::Player(player.to_owned())
        } else {
            SaveScope::Player(scope.to_owned())
        }
    }
}

impl GuestHostCallbacks for ServerHostCallbacks {
    fn on_command_batch(&mut self, commands: Vec<CommandRecord>) -> Result<u32, String> {
        let count = u32::try_from(commands.len()).unwrap_or(u32::MAX);
        self.recorded_commands.extend(commands);
        Ok(count)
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
        let guard = self.bubbles.lock().ok()?;
        let (_, pos, _, _) = guard.read_big_pose(entity).ok()?;
        Some((pos.cell, pos.local.to_array()))
    }

    fn set_big_position(&mut self, entity: u64, cell: [i64; 3], local: [f64; 3]) {
        if let Ok(mut guard) = self.bubbles.lock() {
            let big = VaneBigPosition {
                cell,
                local: DVec3::from_array(local),
            };
            let _ = guard.set_big_pose(entity, big, Quat::IDENTITY);
        }
    }

    fn relative_offset(&self, origin_entity: u64, target_entity: u64) -> Option<[f32; 3]> {
        let guard = self.bubbles.lock().ok()?;
        guard
            .relative_offset_f32(origin_entity, target_entity)
            .map(|v| v.to_array())
    }

    fn kv_get(&mut self, scope: &str, key: &str) -> Option<Vec<u8>> {
        self.store
            .get(&self.world_id, Self::parse_scope(scope), key.as_bytes())
            .ok()
            .flatten()
            .map(|rec| rec.payload)
    }

    fn kv_put(&mut self, scope: &str, key: &str, val: Vec<u8>) -> Result<(), String> {
        self.store
            .put(
                &self.world_id,
                Self::parse_scope(scope),
                key.as_bytes(),
                self.default_schema_v,
                val,
            )
            .map(|_| ())
            .map_err(|err| err.to_string())
    }

    fn kv_delete(&mut self, scope: &str, key: &str) -> Result<(), String> {
        self.store
            .delete(&self.world_id, Self::parse_scope(scope), key.as_bytes())
            .map(|_| ())
            .map_err(|err| err.to_string())
    }
}
