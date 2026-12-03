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
