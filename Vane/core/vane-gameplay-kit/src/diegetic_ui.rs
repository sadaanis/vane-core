//! 3D diegetic world-space UI panels bound to simulation entities (e.g., ship cockpit MFDs).

use std::collections::BTreeMap;

use bevy::prelude::*;

/// Host binding attaching a sandboxed [`super::GuestUiRegistry`] subtree to a world entity.
#[derive(Component, Debug, Clone, Copy, PartialEq)]
pub struct DiegeticPanel {
    /// Target deterministic entity ID carrying the panel.
    pub entity: u64,
    /// Root guest UI node ID rendered onto this quad.
    pub root_node_id: u32,
    /// Physical panel width in meters.
    pub width_m: f32,
    /// Physical panel height in meters.
    pub height_m: f32,
}

/// Tracks active 3D diegetic UI panel bindings requested via `vane:game/ui/attach-diegetic-panel`.
#[derive(Resource, Debug, Default, Clone)]
pub struct DiegeticPanelRegistry {
    panels: BTreeMap<u64, DiegeticPanel>,
}

impl DiegeticPanelRegistry {
    /// Attaches or updates a diegetic UI panel for `entity`.
    pub fn attach_panel(&mut self, entity: u64, root_node_id: u32, width_m: f32, height_m: f32) {
        let safe_w = if width_m.is_finite() {
            width_m.clamp(0.05, 100.0)
        } else {
            1.0
        };
        let safe_h = if height_m.is_finite() {
            height_m.clamp(0.05, 100.0)
        } else {
            1.0
        };
        self.panels.insert(
            entity,
            DiegeticPanel {
                entity,
                root_node_id,
                width_m: safe_w,
                height_m: safe_h,
            },
        );
    }

    /// Removes any diegetic panel bound to `entity`.
    pub fn remove_for_entity(&mut self, entity: u64) {
        self.panels.remove(&entity);
    }

    /// Returns the diegetic panel descriptor attached to `entity`, if present.
    pub fn get(&self, entity: u64) -> Option<&DiegeticPanel> {
        self.panels.get(&entity)
    }

    /// Returns the number of active diegetic panel attachments.
    pub fn len(&self) -> usize {
        self.panels.len()
    }

    /// Returns `true` when no diegetic panels are currently registered.
    pub fn is_empty(&self) -> bool {
        self.panels.is_empty()
    }
}
