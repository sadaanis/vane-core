//! Host callback trait bridging WIT guest calls into Bevy ECS, `oxijolt`, Lightyear, or tests.

use std::collections::BTreeMap;

use vane_protocol::{AssetHash, CommandRecord};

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
