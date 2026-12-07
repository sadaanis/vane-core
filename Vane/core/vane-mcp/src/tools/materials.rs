//! Shader, Material Graph, HDR Lighting Grading & Audio Bus MCP tools strictly gated by
//! `vane-shader-guard`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};
use vane_studio_app::{
    MaterialGraphDoc, StudioAudioMixerState, StudioInspectorState, StudioUndoStack,
    StudioWeslEditorState, UndoEntry,
};

use crate::McpError;

/// Parameters for `shader_validate_and_apply_wgsl`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ApplyWgslArgs {
    /// Target shader WGSL/WESL source text to validate and apply.
    pub wgsl_source: String,
}

/// Parameters for `lighting_set_grading`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SetGradingArgs {
    /// Global exposure offset in EV stops (`[-4.0, 4.0]`).
    pub exposure_ev: f32,
    /// Midtone contrast multiplier (`[0.5, 2.0]`).
    pub midtone_contrast: f32,
    /// Post-tonemap saturation multiplier (`[0.0, 2.0]`).
    pub post_saturation: f32,
}

/// Parameters for `audio_set_bus_gain`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SetAudioBusArgs {
    /// Target bus name (`"Master"`, `"Gameplay"`, `"Music"`, `"SFX"`, `"Voice"`).
    pub bus_name: String,
    /// Gain in dB (`[-60.0, 6.0]`).
    pub gain_db: f32,
}

/// Compiles [`MaterialGraphDoc`] -> `WESL`/`WGSL` validated by `vane-shader-guard`.
///
/// # Errors
/// Returns [`McpError::ShaderGuard`] if generated shader code fails validation.
pub fn shader_compile_material_graph(
    graph: &mut MaterialGraphDoc,
    wesl_editor: &mut StudioWeslEditorState,
    undo: &mut StudioUndoStack,
) -> Result<String, McpError> {
    let before = wesl_editor.source_code.clone();
    let compiled = graph
        .compile_to_wesl()
        .map_err(|err| McpError::ShaderGuard(err.to_string()))?;
    graph.last_compiled_wesl.clone_from(&compiled);
    wesl_editor.source_code.clone_from(&compiled);
    wesl_editor.validate_buffer();
    undo.record_entry(UndoEntry {
        target_key: "shader.material_graph".to_owned(),
        before_json: json!(before),
        after_json: json!(compiled),
    });
    Ok(compiled)
}

/// Validates arbitrary AI-generated `WGSL`/`WESL` via `vane-shader-guard` BEFORE mutating the
/// Studio shader buffer; rejects unbounded loops, excessive texture samples, or syntax errors.
///
/// # Errors
/// Returns [`McpError::ShaderGuard`] if `vane-shader-guard` rejects the shader.
pub fn shader_validate_and_apply_wgsl(
    wesl_editor: &mut StudioWeslEditorState,
    undo: &mut StudioUndoStack,
    args: &ApplyWgslArgs,
) -> Result<(), McpError> {
    validate_untrusted_shader(&args.wgsl_source, ShaderSourceKind::Wgsl)
        .map_err(|err| McpError::ShaderGuard(err.to_string()))?;

    let before = wesl_editor.source_code.clone();
    wesl_editor.source_code.clone_from(&args.wgsl_source);
    wesl_editor.validate_buffer();
    undo.record_entry(UndoEntry {
        target_key: "shader.wesl_editor".to_owned(),
        before_json: json!(before),
        after_json: json!(args.wgsl_source),
    });
    Ok(())
}

/// Updates HDR exposure/contrast/saturation in [`StudioInspectorState`] with Undo support.
pub fn lighting_set_grading(
    inspector: &mut StudioInspectorState,
    undo: &mut StudioUndoStack,
    args: &SetGradingArgs,
) {
    let before = [
        inspector.color_grading.exposure_ev,
        inspector.color_grading.midtone_contrast,
        inspector.color_grading.post_saturation,
    ];
    inspector.color_grading.exposure_ev = args.exposure_ev.clamp(-4.0, 4.0);
    inspector.color_grading.midtone_contrast = args.midtone_contrast.clamp(0.5, 2.0);
    inspector.color_grading.post_saturation = args.post_saturation.clamp(0.0, 2.0);

    undo.record_entry(UndoEntry {
        target_key: "lighting.color_grading".to_owned(),
        before_json: json!(before),
        after_json: json!([
            inspector.color_grading.exposure_ev,
            inspector.color_grading.midtone_contrast,
            inspector.color_grading.post_saturation,
        ]),
    });
}

/// Adjusts a Studio Audio Mixer bus strip (`gain_db`) with Undo support.
///
/// # Errors
/// Returns [`McpError::NotFound`] if `args.bus_name` does not match an active bus strip.
pub fn audio_set_bus_gain(
    mixer: &mut StudioAudioMixerState,
    undo: &mut StudioUndoStack,
    args: &SetAudioBusArgs,
) -> Result<(), McpError> {
    let strip = mixer
        .buses
        .iter_mut()
        .find(|b| b.name.eq_ignore_ascii_case(&args.bus_name))
        .ok_or_else(|| McpError::NotFound(format!("audio bus `{}` not found", args.bus_name)))?;
    let before = strip.gain_db;
    strip.gain_db = args.gain_db.clamp(-60.0, 6.0);
    undo.record_entry(UndoEntry {
        target_key: format!("audio.bus:{}", strip.name),
        before_json: json!(before),
        after_json: json!(strip.gain_db),
    });
    Ok(())
}
