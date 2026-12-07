//! Blender glTF 2.0 round-trip bridge (`bevy_skein 0.7.0`) for Vane VANTAGE & scene import.

use std::collections::BTreeMap;

use bevy::prelude::*;
use bevy_skein::SkeinPlugin;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::TerrainError;

/// Validated `BEVY_skein` / Project Vane custom component map parsed from glTF 2.0 node extras.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VaneGltfComponentSet {
    /// Component type paths mapped to JSON payloads (`"vane::SpawnPoint" -> {...}`).
    pub components: BTreeMap<String, Value>,
}

/// Parses Blender-exported glTF `extras` JSON containing `BEVY_skein` component descriptors.
///
/// # Errors
/// Returns [`TerrainError::InvalidGltfExtras`] if JSON syntax is invalid or does not describe a
/// valid object/component map.
pub fn parse_vane_gltf_extras(extras_json: &str) -> Result<VaneGltfComponentSet, TerrainError> {
    let root: Value = serde_json::from_str(extras_json)
        .map_err(|err| TerrainError::InvalidGltfExtras(format!("json parse error: {err}")))?;
    let obj = root.as_object().ok_or_else(|| {
        TerrainError::InvalidGltfExtras("glTF extras root must be a JSON object".to_owned())
    })?;

    let mut components = BTreeMap::new();
    if let Some(skein_val) = obj.get("BEVY_skein") {
        let skein_arr = skein_val.as_array().ok_or_else(|| {
            TerrainError::InvalidGltfExtras("`BEVY_skein` must be a JSON array".to_owned())
        })?;
        for entry in skein_arr {
            let map = entry.as_object().ok_or_else(|| {
                TerrainError::InvalidGltfExtras(
                    "each `BEVY_skein` entry must be a component map".to_owned(),
                )
            })?;
            for (k, v) in map {
                components.insert(k.clone(), v.clone());
            }
        }
    } else {
        for (k, v) in obj {
            components.insert(k.clone(), v.clone());
        }
    }

    Ok(VaneGltfComponentSet { components })
}

/// Plugin registering `bevy_skein::SkeinPlugin` (without spawning standalone BRP server).
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneBlenderBridgePlugin;

impl Plugin for VaneBlenderBridgePlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<SkeinPlugin>() {
            app.add_plugins(SkeinPlugin { handle_brp: false });
        }
    }
}
