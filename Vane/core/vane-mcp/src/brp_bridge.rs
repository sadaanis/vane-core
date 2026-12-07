//! Bevy Remote Protocol (`BRP` JSON-RPC 2.0) Bridge for Studio MCP inspection and mutation
//! across live Bevy `0.20.1` ECS worlds without pulling `bevy_dev_tools`/`bevy_audio`.

use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vane_studio_app::StudioHierarchyState;

/// Canonical JSON-RPC 2.0 request envelope aligned with Bevy Remote Protocol (`BRP`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrpRequest {
    /// Protocol version (`"2.0"`).
    pub jsonrpc: String,
    /// Optional request correlation identifier.
    pub id: u64,
    /// Method name (`"world.query"`/`"bevy/list"`, `"world.get_components"`/`"bevy/get"`,
    /// `"world.spawn_components"`/`"bevy/spawn"`, `"world.insert_components"`/`"bevy/mutate"`,
    /// `"world.destroy_entity"`/`"bevy/destroy"`).
    pub method: String,
    /// Optional JSON parameters object.
    #[serde(default)]
    pub params: Value,
}

/// Canonical JSON-RPC 2.0 response envelope emitted by [`dispatch_brp_json_rpc`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrpResponse {
    /// Protocol version (`"2.0"`).
    pub jsonrpc: String,
    /// Correlated request ID.
    pub id: u64,
    /// Successful result payload when `error` is `None`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    /// Error object when `result` is `None`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<BrpRpcError>,
}

/// JSON-RPC 2.0 error body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrpRpcError {
    /// Standard JSON-RPC error code (`-32601` Method Not Found, `-32602` Invalid Params).
    pub code: i32,
    /// Human-readable error text.
    pub message: String,
}

/// Telemetry resource tracking active Bevy Remote Protocol RPC counts on the Studio `App`.
#[derive(Resource, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BrpBridgeStats {
    /// Total JSON-RPC calls dispatched against this Bevy `World`.
    pub total_requests: u64,
}

/// Registers the pure-Rust Bevy `0.20.1` BRP JSON-RPC bridge onto the Studio `App`
/// (strictly zero `bevy_dev_tools` / zero `bevy_audio` transitive dependencies).
#[derive(Debug, Default, Clone, Copy)]
pub struct BrpBridgePlugin;

impl Plugin for BrpBridgePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<BrpBridgeStats>();
    }
}

/// Dispatches an in-process Bevy Remote Protocol JSON-RPC 2.0 command directly against a live
/// Bevy `World` and [`StudioHierarchyState`].
#[allow(clippy::too_many_lines)]
pub fn dispatch_brp_json_rpc(world: &mut World, req: &BrpRequest) -> BrpResponse {
    if let Some(mut stats) = world.get_resource_mut::<BrpBridgeStats>() {
        stats.total_requests = stats.total_requests.saturating_add(1);
    }

    let ok = |result: Value| BrpResponse {
        jsonrpc: "2.0".to_owned(),
        id: req.id,
        result: Some(result),
        error: None,
    };
    let err = |code: i32, msg: &str| BrpResponse {
        jsonrpc: "2.0".to_owned(),
        id: req.id,
        result: None,
        error: Some(BrpRpcError {
            code,
            message: msg.to_owned(),
        }),
    };

    match req.method.as_str() {
        "bevy/list" | "world.query" => {
            let entities: Vec<Value> = world
                .get_resource::<StudioHierarchyState>()
                .map(|h| {
                    h.nodes
                        .iter()
                        .map(|n| {
                            json!({
                                "entity": n.logical_id,
                                "name": n.name,
                                "kind": n.kind_tag,
                                "position": [n.position_m.x, n.position_m.y, n.position_m.z]
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            let ecs_count = world.entities().len();
            ok(json!({ "entities": entities, "ecs_entity_count": ecs_count }))
        }
        "bevy/get" | "world.get_components" => {
            let Some(entity_id) = req.params.get("entity").and_then(Value::as_u64) else {
                return err(-32602, "missing numeric `entity` parameter");
            };
            let found = world
                .get_resource::<StudioHierarchyState>()
                .and_then(|h| h.nodes.iter().find(|n| n.logical_id == entity_id))
                .map(|n| {
                    json!({
                        "entity": n.logical_id,
                        "name": n.name,
                        "kind": n.kind_tag,
                        "position": [n.position_m.x, n.position_m.y, n.position_m.z],
                        "spatial_cell": n.spatial_cell_coord(),
                    })
                });
            if let Some(payload) = found {
                ok(payload)
            } else {
                err(
                    -32001,
                    &format!("entity {entity_id} not found in Studio hierarchy"),
                )
            }
        }
        "bevy/spawn" | "world.spawn_components" => {
            let name = req
                .params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("BrpEntity")
                .to_owned();
            let kind = req
                .params
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("Prop")
                .to_owned();
            let pos = parse_vec3(req.params.get("position"));
            let _ecs_e = world.spawn_empty().id();
            let next_id = world.get_resource::<StudioHierarchyState>().map_or(1, |h| {
                h.nodes.iter().map(|n| n.logical_id).max().unwrap_or(0) + 1
            });
            if let Some(mut hierarchy) = world.get_resource_mut::<StudioHierarchyState>() {
                hierarchy.nodes.push(vane_studio_app::HierarchyEntityNode {
                    logical_id: next_id,
                    parent_id: Some(1),
                    name,
                    position_m: pos,
                    kind_tag: kind,
                });
            }
            ok(json!({ "entity": next_id }))
        }
        "bevy/mutate" | "world.insert_components" => {
            let Some(entity_id) = req.params.get("entity").and_then(Value::as_u64) else {
                return err(-32602, "missing numeric `entity` parameter");
            };
            let pos = parse_vec3(req.params.get("position"));
            let updated = world
                .get_resource_mut::<StudioHierarchyState>()
                .is_some_and(|mut h| {
                    if let Some(node) = h.nodes.iter_mut().find(|n| n.logical_id == entity_id) {
                        node.position_m = pos;
                        true
                    } else {
                        false
                    }
                });
            if updated {
                ok(json!({ "entity": entity_id, "updated": true }))
            } else {
                err(-32001, &format!("entity {entity_id} not found"))
            }
        }
        "bevy/destroy" | "world.destroy_entity" => {
            let Some(entity_id) = req.params.get("entity").and_then(Value::as_u64) else {
                return err(-32602, "missing numeric `entity` parameter");
            };
            let removed = world
                .get_resource_mut::<StudioHierarchyState>()
                .is_some_and(|mut h| {
                    let before = h.nodes.len();
                    h.nodes.retain(|n| n.logical_id != entity_id);
                    h.nodes.len() < before
                });
            ok(json!({ "removed": removed }))
        }
        other => err(-32601, &format!("unsupported BRP method `{other}`")),
    }
}

fn parse_vec3(val: Option<&Value>) -> glam::Vec3 {
    let Some(arr) = val.and_then(Value::as_array) else {
        return glam::Vec3::ZERO;
    };
    #[allow(clippy::cast_possible_truncation)]
    let x = arr.first().and_then(Value::as_f64).unwrap_or(0.0) as f32;
    #[allow(clippy::cast_possible_truncation)]
    let y = arr.get(1).and_then(Value::as_f64).unwrap_or(0.0) as f32;
    #[allow(clippy::cast_possible_truncation)]
    let z = arr.get(2).and_then(Value::as_f64).unwrap_or(0.0) as f32;
    glam::Vec3::new(x, y, z)
}
