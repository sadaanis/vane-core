//! Scene & ECS MCP tools (`scene_list_entities`, `scene_spawn_entity`, `scene_set_transform`,
//! `scene_delete_entity`) wrapped inside atomic Studio Undo transactions.

use glam::Vec3;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use vane_studio_app::{HierarchyEntityNode, StudioHierarchyState, StudioUndoStack, UndoEntry};

use crate::McpError;

/// Parameters for `scene_spawn_entity`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SpawnEntityArgs {
    /// Human-readable entity name.
    pub name: String,
    /// Kind badge (`"Prop"`, `"Ship"`, `"Terrain128"`, `"Light"`, `"AudioSource"`).
    pub kind_tag: String,
    /// Initial world position `[x, y, z]` in meters.
    pub position_m: [f32; 3],
    /// Optional parent logical ID (`1` = `WorldRoot`).
    pub parent_id: Option<u64>,
}

/// Parameters for `scene_set_transform`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SetTransformArgs {
    /// Logical entity ID to relocate.
    pub logical_id: u64,
    /// New world position `[x, y, z]` in meters.
    pub position_m: [f32; 3],
}

/// Lists all entities currently tracked in [`StudioHierarchyState`].
pub fn scene_list_entities(hierarchy: &StudioHierarchyState) -> Vec<HierarchyEntityNode> {
    hierarchy.nodes.clone()
}

/// Spawns a new entity node in [`StudioHierarchyState`] and records an [`UndoEntry`].
pub fn scene_spawn_entity(
    hierarchy: &mut StudioHierarchyState,
    undo: &mut StudioUndoStack,
    args: &SpawnEntityArgs,
) -> HierarchyEntityNode {
    let next_id = hierarchy
        .nodes
        .iter()
        .map(|n| n.logical_id)
        .max()
        .unwrap_or(0)
        + 1;
    let node = HierarchyEntityNode {
        logical_id: next_id,
        parent_id: args.parent_id.or(Some(1)),
        name: args.name.clone(),
        position_m: Vec3::from_array(args.position_m),
        kind_tag: args.kind_tag.clone(),
    };
    hierarchy.nodes.push(node.clone());
    hierarchy.selected_id = Some(next_id);

    undo.record_entry(UndoEntry {
        target_key: format!("scene.spawn:{next_id}"),
        before_json: json!(null),
        after_json: json!(node),
    });
    node
}

/// Moves an existing entity node and records a reversible [`UndoEntry`].
///
/// # Errors
/// Returns [`McpError::NotFound`] if `args.logical_id` does not exist.
pub fn scene_set_transform(
    hierarchy: &mut StudioHierarchyState,
    undo: &mut StudioUndoStack,
    args: &SetTransformArgs,
) -> Result<(), McpError> {
    let node = hierarchy
        .nodes
        .iter_mut()
        .find(|n| n.logical_id == args.logical_id)
        .ok_or_else(|| McpError::NotFound(format!("entity {} not found", args.logical_id)))?;
    let before = node.position_m;
    let next = Vec3::from_array(args.position_m);
    node.position_m = next;

    undo.record_entry(UndoEntry {
        target_key: format!("entity:{}.position_m", args.logical_id),
        before_json: json!([before.x, before.y, before.z]),
        after_json: json!([next.x, next.y, next.z]),
    });
    Ok(())
}

/// Removes an entity node from [`StudioHierarchyState`] (except root ID `1`).
///
/// # Errors
/// Returns [`McpError::NotFound`] if the entity does not exist or [`McpError::InvalidArgs`] for root `1`.
pub fn scene_delete_entity(
    hierarchy: &mut StudioHierarchyState,
    undo: &mut StudioUndoStack,
    logical_id: u64,
) -> Result<(), McpError> {
    if logical_id == 1 {
        return Err(McpError::InvalidArgs(
            "cannot delete WorldRoot (entity 1)".to_owned(),
        ));
    }
    let idx = hierarchy
        .nodes
        .iter()
        .position(|n| n.logical_id == logical_id)
        .ok_or_else(|| McpError::NotFound(format!("entity {logical_id} not found")))?;
    let removed = hierarchy.nodes.remove(idx);
    undo.record_entry(UndoEntry {
        target_key: format!("scene.delete:{logical_id}"),
        before_json: json!(removed),
        after_json: json!(null),
    });
    Ok(())
}
