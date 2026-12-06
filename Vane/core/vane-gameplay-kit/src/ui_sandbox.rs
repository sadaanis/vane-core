//! Retained Flexbox/Grid HUD registry for sandboxed WIT guest modules (`vane:game/ui`).
//!
//! All guest UI node Z-orders are strictly clamped within `[-MAX_GUEST_UI_Z_ORDER, MAX_GUEST_UI_Z_ORDER]`
//! so guest overlays can never cover host platform chrome or the Escape safety menu.

use std::collections::{BTreeMap, BTreeSet};

use bevy::prelude::*;
use vane_protocol::MAX_GUEST_UI_Z_ORDER;
use vane_wasm_host::{WitUiFlexDirection, WitUiNodeDesc};

/// Maximum number of retained guest HUD nodes permitted simultaneously.
pub const MAX_GUEST_UI_NODES: usize = 4_096;

/// Retained host representation of a single guest UI node.
#[derive(Debug, Clone, PartialEq)]
pub struct GuestUiNode {
    /// Guest-assigned unique node identifier.
    pub node_id: u32,
    /// Optional parent node identifier.
    pub parent_id: Option<u32>,
    /// Flexbox child direction.
    pub direction: WitUiFlexDirection,
    /// Logical width and height `(w, h)` in UI points.
    pub size: [f32; 2],
    /// Sanitized Z-order guaranteed within `[-MAX_GUEST_UI_Z_ORDER, MAX_GUEST_UI_Z_ORDER]`.
    pub z_order: i32,
    /// Optional UTF-8 display text.
    pub text: Option<String>,
    /// Packed `0xRRGGBBAA` color tint.
    pub rgba_hex: u32,
}

/// Host-side retained UI tree managed by `vane:game/ui` calls.
#[derive(Resource, Debug, Default, Clone)]
pub struct GuestUiRegistry {
    nodes: BTreeMap<u32, GuestUiNode>,
    revision: u64,
}

impl GuestUiRegistry {
    /// Returns the total number of live guest UI nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns a monotonic revision incremented on every mutation.
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Fetches a retained UI node by ID.
    pub fn get_node(&self, node_id: u32) -> Option<&GuestUiNode> {
        self.nodes.get(&node_id)
    }

    /// Returns an iterator over all retained nodes sorted deterministically by `node_id`.
    pub fn iter(&self) -> impl Iterator<Item = (&u32, &GuestUiNode)> {
        self.nodes.iter()
    }

    /// Inserts or updates a guest HUD node, clamping `z_order` strictly to
    /// `[-MAX_GUEST_UI_Z_ORDER, MAX_GUEST_UI_Z_ORDER]`.
    ///
    /// # Errors
    /// Returns an error if inserting a new node would exceed [`MAX_GUEST_UI_NODES`], if a node
    /// sets itself as its own parent, or if a non-existent parent is referenced.
    pub fn upsert_hud_node(&mut self, desc: WitUiNodeDesc) -> Result<(), String> {
        if desc.parent_id == Some(desc.node_id) {
            return Err(format!("ui node {} cannot parent itself", desc.node_id));
        }
        if let Some(parent_id) = desc.parent_id
            && !self.nodes.contains_key(&parent_id)
        {
            return Err(format!(
                "ui node {} references missing parent {}",
                desc.node_id, parent_id
            ));
        }
        if !self.nodes.contains_key(&desc.node_id) && self.nodes.len() >= MAX_GUEST_UI_NODES {
            return Err(format!(
                "guest ui node limit ({MAX_GUEST_UI_NODES}) exceeded"
            ));
        }

        let clamped_z = desc
            .z_order
            .clamp(-MAX_GUEST_UI_Z_ORDER, MAX_GUEST_UI_Z_ORDER);
        let sanitized_size = [
            if desc.size[0].is_finite() {
                desc.size[0].clamp(0.0, 16_384.0)
            } else {
                0.0
            },
            if desc.size[1].is_finite() {
                desc.size[1].clamp(0.0, 16_384.0)
            } else {
                0.0
            },
        ];

        self.nodes.insert(
            desc.node_id,
            GuestUiNode {
                node_id: desc.node_id,
                parent_id: desc.parent_id,
                direction: desc.direction,
                size: sanitized_size,
                z_order: clamped_z,
                text: desc.text,
                rgba_hex: desc.rgba_hex,
            },
        );
        self.revision = self.revision.saturating_add(1);
        Ok(())
    }

    /// Recursively removes `node_id` and all descendants whose `parent_id` chains back to it.
    pub fn remove_ui_node(&mut self, node_id: u32) {
        if !self.nodes.contains_key(&node_id) {
            return;
        }
        let mut to_remove = BTreeSet::new();
        to_remove.insert(node_id);

        loop {
            let mut added = false;
            for (&id, node) in &self.nodes {
                if !to_remove.contains(&id)
                    && let Some(pid) = node.parent_id
                    && to_remove.contains(&pid)
                {
                    to_remove.insert(id);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }

        for id in to_remove {
            self.nodes.remove(&id);
        }
        self.revision = self.revision.saturating_add(1);
    }

    /// Clears all guest UI nodes (used on world unload or guest swap).
    pub fn clear(&mut self) {
        if !self.nodes.is_empty() {
            self.nodes.clear();
            self.revision = self.revision.saturating_add(1);
        }
    }
}

/// Marker component tagging Bevy UI entities synchronized from [`GuestUiRegistry`].
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuestHudEntity {
    /// Corresponding guest UI node identifier.
    pub node_id: u32,
}

/// Internal Bevy entity synchronization state for [`GuestUiRegistry`].
#[derive(Resource, Debug, Default)]
pub struct GuestUiSyncTracker {
    last_revision: u64,
    spawned: BTreeMap<u32, Entity>,
}

/// Decodes packed `0xRRGGBBAA` into a Bevy [`Color`].
pub fn color_from_rgba_hex(rgba_hex: u32) -> Color {
    let [r, g, b, a] = rgba_hex.to_be_bytes();
    Color::srgba_u8(r, g, b, a)
}

/// Synchronizes [`GuestUiRegistry`] mutations into Bevy UI [`Node`], [`ZIndex`],
/// [`BackgroundColor`], and optional [`Text`] entities.
pub fn sync_guest_hud_to_bevy_ui(
    mut commands: Commands,
    registry: Res<GuestUiRegistry>,
    mut tracker: ResMut<GuestUiSyncTracker>,
) {
    if tracker.last_revision == registry.revision() {
        return;
    }

    for (_, entity) in std::mem::take(&mut tracker.spawned) {
        commands.entity(entity).despawn();
    }

    for (&node_id, node) in registry.iter() {
        let flex_dir = match node.direction {
            WitUiFlexDirection::Row => FlexDirection::Row,
            WitUiFlexDirection::Column => FlexDirection::Column,
        };
        let ui_node = Node {
            width: Val::Px(node.size[0]),
            height: Val::Px(node.size[1]),
            flex_direction: flex_dir,
            ..Default::default()
        };
        let bg = BackgroundColor(color_from_rgba_hex(node.rgba_hex));
        let z = ZIndex(node.z_order);

        let mut ec = commands.spawn((GuestHudEntity { node_id }, ui_node, bg, z));
        if let Some(ref label) = node.text {
            ec.insert(Text::new(label.clone()));
        }
        tracker.spawned.insert(node_id, ec.id());
    }

    for node in registry.iter().map(|(_, n)| n) {
        if let Some(parent_id) = node.parent_id
            && let (Some(&child_ent), Some(&parent_ent)) = (
                tracker.spawned.get(&node.node_id),
                tracker.spawned.get(&parent_id),
            )
        {
            commands.entity(parent_ent).add_child(child_ent);
        }
    }

    tracker.last_revision = registry.revision();
}
