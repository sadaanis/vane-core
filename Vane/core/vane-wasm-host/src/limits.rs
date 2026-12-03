//! Hard Wasmtime `StoreLimits` resource quotas preventing runaway guest memory or instance growth.

use wasmtime::{StoreLimits, StoreLimitsBuilder};

/// Default guest linear memory ceiling (`128 MiB`).
pub const DEFAULT_MAX_MEMORY_BYTES: usize = 128 * 1024 * 1024;

/// Default maximum table elements per guest store (`10,000`).
pub const DEFAULT_MAX_TABLE_ELEMENTS: usize = 10_000;

/// Default maximum Component Model instances (`16` — permits WASI shim instantiation).
pub const DEFAULT_MAX_INSTANCES: usize = 16;

/// Default maximum linear memories per guest store (`4`).
pub const DEFAULT_MAX_MEMORIES: usize = 4;

/// Default maximum tables per guest store (`8`).
pub const DEFAULT_MAX_TABLES: usize = 8;

/// Hard per-entity rollback byte ceiling (`16 KiB`).
pub const HARD_MAX_ROLLBACK_BYTES: usize = 16 * 1024;

/// Configurable resource limits enforced by Wasmtime `StoreLimits` and rollback guards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaneResourceQuotas {
    /// Maximum linear memory bytes (`<= 128 MiB`).
    pub max_memory_bytes: usize,
    /// Maximum table elements (`<= 10,000`).
    pub max_table_elements: usize,
    /// Maximum Component Model instances (`16`).
    pub max_instances: usize,
    /// Maximum linear memories (`4`).
    pub max_memories: usize,
    /// Maximum tables (`8`).
    pub max_tables: usize,
    /// Maximum rollback payload per predicted entity (`<= 16 KiB`; `256 B` for Voidbreaker).
    pub max_rollback_bytes_per_entity: usize,
}

impl Default for VaneResourceQuotas {
    fn default() -> Self {
        Self {
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
            max_table_elements: DEFAULT_MAX_TABLE_ELEMENTS,
            max_instances: DEFAULT_MAX_INSTANCES,
            max_memories: DEFAULT_MAX_MEMORIES,
            max_tables: DEFAULT_MAX_TABLES,
            max_rollback_bytes_per_entity: HARD_MAX_ROLLBACK_BYTES,
        }
    }
}

impl VaneResourceQuotas {
    /// Builds Wasmtime [`StoreLimits`] clamped strictly to platform security ceilings.
    pub fn into_store_limits(self) -> StoreLimits {
        let mem = self.max_memory_bytes.min(DEFAULT_MAX_MEMORY_BYTES);
        let elems = self.max_table_elements.min(DEFAULT_MAX_TABLE_ELEMENTS);
        let insts = self.max_instances.clamp(1, DEFAULT_MAX_INSTANCES);
        let mems = self.max_memories.clamp(1, DEFAULT_MAX_MEMORIES);
        let tables = self.max_tables.clamp(1, DEFAULT_MAX_TABLES);

        StoreLimitsBuilder::new()
            .memory_size(mem)
            .table_elements(elems)
            .instances(insts)
            .memories(mems)
            .tables(tables)
            .build()
    }

    /// Returns the effective rollback byte cap, clamped strictly to `<= 16 KiB`.
    pub const fn effective_rollback_cap(self) -> usize {
        if self.max_rollback_bytes_per_entity > HARD_MAX_ROLLBACK_BYTES {
            HARD_MAX_ROLLBACK_BYTES
        } else {
            self.max_rollback_bytes_per_entity
        }
    }
}
