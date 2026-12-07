//! Node-based Material Graph compiling directly to `WESL` / `WGSL` and validated by
//! `vane-shader-guard`.

use std::fmt::Write as _;

use bevy::prelude::*;
use bevy_egui::egui;
use serde::{Deserialize, Serialize};
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};
use vane_ui_theme::tokens;

use crate::StudioError;

/// Semantic node kinds available in [`MaterialGraphDoc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaterialNodeKind {
    /// Constant linear RGB color node.
    ConstantColor,
    /// Scalar constant parameter `[0.0, 1.0]`.
    ScalarParam,
    /// Animated time-sine wave modulator.
    SinePulse,
    /// Linear color lerp / mix.
    MixColor,
    /// PBR surface terminal output node (`albedo`, `metallic`, `roughness`, `emissive`).
    PbrOutput,
}

/// Single node inside [`MaterialGraphDoc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialNode {
    /// Unique integer identifier inside the graph.
    pub id: u32,
    /// Display title.
    pub title: String,
    /// Node semantics.
    pub kind: MaterialNodeKind,
    /// Canvas position `[x, y]`.
    pub canvas_xy: [f32; 2],
    /// Constant RGBA value for color/scalar nodes.
    pub rgba_value: [f32; 4],
}

/// Directed connection from `from_node.from_port` to `to_node.to_port`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaterialLink {
    /// Source node ID.
    pub from_node: u32,
    /// Output port label.
    pub from_port: String,
    /// Destination node ID.
    pub to_node: u32,
    /// Input port label (`"albedo"`, `"roughness"`, `"metallic"`, `"emissive"`).
    pub to_port: String,
}

/// Editable Material Graph document compiled to `WESL` / `WGSL` on change.
#[derive(Resource, Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialGraphDoc {
    /// Material shader name.
    pub material_name: String,
    /// Graph nodes.
    pub nodes: Vec<MaterialNode>,
    /// Directed node links.
    pub links: Vec<MaterialLink>,
    /// Latest compiled `WESL` / `WGSL` output.
    pub last_compiled_wesl: String,
}

impl Default for MaterialGraphDoc {
    fn default() -> Self {
        let doc = Self::default_voidbreaker_hull();
        let compiled = doc.compile_to_wesl().unwrap_or_default();
        Self {
            last_compiled_wesl: compiled,
            ..doc
        }
    }
}

impl MaterialGraphDoc {
    /// Builds a starter Voidbreaker titanium-teal emissive material graph.
    pub fn default_voidbreaker_hull() -> Self {
        Self {
            material_name: "voidbreaker_hull_pbr".to_owned(),
            nodes: vec![
                MaterialNode {
                    id: 1,
                    title: "Hull Albedo".to_owned(),
                    kind: MaterialNodeKind::ConstantColor,
                    canvas_xy: [80.0, 100.0],
                    rgba_value: [0.10, 0.14, 0.19, 1.0],
                },
                MaterialNode {
                    id: 2,
                    title: "Teal Engine Glow".to_owned(),
                    kind: MaterialNodeKind::ConstantColor,
                    canvas_xy: [80.0, 220.0],
                    rgba_value: [0.08, 0.72, 0.65, 1.0],
                },
                MaterialNode {
                    id: 3,
                    title: "Roughness".to_owned(),
                    kind: MaterialNodeKind::ScalarParam,
                    canvas_xy: [80.0, 320.0],
                    rgba_value: [0.32, 0.0, 0.0, 1.0],
                },
                MaterialNode {
                    id: 4,
                    title: "PBR Output".to_owned(),
                    kind: MaterialNodeKind::PbrOutput,
                    canvas_xy: [420.0, 180.0],
                    rgba_value: [1.0; 4],
                },
            ],
            links: vec![
                MaterialLink {
                    from_node: 1,
                    from_port: "rgb".to_owned(),
                    to_node: 4,
                    to_port: "albedo".to_owned(),
                },
                MaterialLink {
                    from_node: 2,
                    from_port: "rgb".to_owned(),
                    to_node: 4,
                    to_port: "emissive".to_owned(),
                },
                MaterialLink {
                    from_node: 3,
                    from_port: "scalar".to_owned(),
                    to_node: 4,
                    to_port: "roughness".to_owned(),
                },
            ],
            last_compiled_wesl: String::new(),
        }
    }

    fn resolve_port_vec3(&self, port: &str, default_rgb: [f32; 3]) -> [f32; 3] {
        for link in &self.links {
            if link.to_port == port
                && let Some(src) = self.nodes.iter().find(|n| n.id == link.from_node)
            {
                return [src.rgba_value[0], src.rgba_value[1], src.rgba_value[2]];
            }
        }
        default_rgb
    }

    fn resolve_port_scalar(&self, port: &str, default_val: f32) -> f32 {
        for link in &self.links {
            if link.to_port == port
                && let Some(src) = self.nodes.iter().find(|n| n.id == link.from_node)
            {
                return src.rgba_value[0].clamp(0.0, 1.0);
            }
        }
        default_val
    }

    /// Compiles the graph into standalone `WGSL`/`WESL` and validates it against
    /// `vane-shader-guard` (bounds/naga check).
    ///
    /// # Errors
    /// Returns [`StudioError::ShaderValidation`] if the generated shader violates guard rules.
    pub fn compile_to_wesl(&self) -> Result<String, StudioError> {
        let albedo = self.resolve_port_vec3("albedo", [0.5, 0.5, 0.5]);
        let emissive = self.resolve_port_vec3("emissive", [0.0, 0.0, 0.0]);
        let roughness = self.resolve_port_scalar("roughness", 0.5);
        let metallic = self.resolve_port_scalar("metallic", 0.85);

        let mut src = String::with_capacity(512);
        let _ = writeln!(
            src,
            "// Auto-generated by Vane VANTAGE Material Graph ({})",
            self.material_name
        );
        let _ = writeln!(src, "struct VaneSurfaceOut {{");
        let _ = writeln!(src, "    albedo: vec3<f32>,");
        let _ = writeln!(src, "    emissive: vec3<f32>,");
        let _ = writeln!(src, "    roughness: f32,");
        let _ = writeln!(src, "    metallic: f32,");
        let _ = writeln!(src, "}}");
        let _ = writeln!(src);
        let _ = writeln!(
            src,
            "fn evaluate_material(uv: vec2<f32>, time_secs: f32) -> VaneSurfaceOut {{"
        );
        let _ = writeln!(
            src,
            "    let pulse = 0.9 + 0.1 * sin(time_secs * 2.0 + uv.x * 3.14159);"
        );
        let _ = writeln!(
            src,
            "    let alb = vec3<f32>({:.4}, {:.4}, {:.4});",
            albedo[0], albedo[1], albedo[2]
        );
        let _ = writeln!(
            src,
            "    let emi = vec3<f32>({:.4}, {:.4}, {:.4}) * pulse;",
            emissive[0], emissive[1], emissive[2]
        );
        let _ = writeln!(
            src,
            "    return VaneSurfaceOut(alb, emi, {roughness:.4}, {metallic:.4});"
        );
        let _ = writeln!(src, "}}");

        validate_untrusted_shader(&src, ShaderSourceKind::Wgsl)
            .map_err(|err| StudioError::ShaderValidation(err.to_string()))?;
        Ok(src)
    }
}

/// Renders the Material Graph summary & live WESL compile button inside an `egui::Ui`.
pub fn render_material_graph_ui(ui: &mut egui::Ui, doc: &mut MaterialGraphDoc) {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(format!("Graph: {}", doc.material_name))
                .strong()
                .color(tokens::COLOR_ACCENT_PRIMARY),
        );
        if ui.button("Compile -> WESL").clicked()
            && let Ok(code) = doc.compile_to_wesl()
        {
            doc.last_compiled_wesl = code;
        }
    });
    ui.separator();
    for node in &mut doc.nodes {
        ui.horizontal(|ui| {
            ui.label(format!("#{} {}", node.id, node.title));
            if matches!(node.kind, MaterialNodeKind::ConstantColor) {
                ui.color_edit_button_rgb(&mut [
                    node.rgba_value[0],
                    node.rgba_value[1],
                    node.rgba_value[2],
                ]);
            } else if matches!(node.kind, MaterialNodeKind::ScalarParam) {
                ui.add(egui::Slider::new(&mut node.rgba_value[0], 0.0..=1.0).text("Value"));
            }
        });
    }
}
