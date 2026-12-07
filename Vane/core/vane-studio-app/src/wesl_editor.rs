//! Inline `WESL` / `WGSL` shader code editor with live `vane-shader-guard` validation diagnostics.

use bevy::prelude::*;
use bevy_egui::egui;
use serde::{Deserialize, Serialize};
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};
use vane_ui_theme::tokens;

/// Live shader diagnostic produced by `vane-shader-guard`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeslDiagnostic {
    /// True when shader passed `naga` parse & `vane-shader-guard` static loop/texture budgets.
    pub is_valid: bool,
    /// Human-readable status or error message.
    pub message: String,
}

/// Inline `WESL` / `WGSL` code editor state resource.
#[derive(Resource, Debug, Clone)]
pub struct StudioWeslEditorState {
    /// Editable shader source buffer.
    pub source_code: String,
    /// Latest validation diagnostic.
    pub diagnostic: WeslDiagnostic,
}

impl Default for StudioWeslEditorState {
    fn default() -> Self {
        let starter = r"@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let teal = vec3<f32>(0.08, 0.72, 0.65);
    return vec4<f32>(teal * (0.5 + 0.5 * uv.y), 1.0);
}
"
        .to_owned();
        let mut state = Self {
            source_code: starter,
            diagnostic: WeslDiagnostic {
                is_valid: true,
                message: "Validated by vane-shader-guard".to_owned(),
            },
        };
        state.validate_buffer();
        state
    }
}

impl StudioWeslEditorState {
    /// Validates `source_code` synchronously against `vane-shader-guard` without crashing.
    pub fn validate_buffer(&mut self) -> bool {
        match validate_untrusted_shader(&self.source_code, ShaderSourceKind::Wgsl) {
            Ok(_) => {
                self.diagnostic = WeslDiagnostic {
                    is_valid: true,
                    message: "vane-shader-guard PASS (zero unbounded loops)".to_owned(),
                };
                true
            }
            Err(err) => {
                self.diagnostic = WeslDiagnostic {
                    is_valid: false,
                    message: format!("Shader Guard Rejected: {err}"),
                };
                false
            }
        }
    }
}

/// Renders the inline WESL code editor and live diagnostic banner.
pub fn render_wesl_editor_ui(ui: &mut egui::Ui, editor: &mut StudioWeslEditorState) {
    let color = if editor.diagnostic.is_valid {
        tokens::COLOR_STATUS_OK
    } else {
        tokens::COLOR_STATUS_ERR
    };
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(&editor.diagnostic.message).color(color));
        if ui.button("Validate").clicked() {
            editor.validate_buffer();
        }
    });
    ui.separator();
    egui::ScrollArea::vertical().show(ui, |ui| {
        if ui
            .add(
                egui::TextEdit::multiline(&mut editor.source_code)
                    .code_editor()
                    .desired_width(f32::INFINITY),
            )
            .changed()
        {
            editor.validate_buffer();
        }
    });
}
