//! Studio Asset Browser scanning project content directories & computing `blake3` CAS digests.

use std::path::Path;

use bevy::prelude::*;
use bevy_egui::egui;
use serde::{Deserialize, Serialize};
use vane_protocol::AssetHash;
use vane_ui_theme::tokens;

/// Recognized Project Vane asset class inside the Asset Browser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StudioAssetKind {
    /// WebAssembly guest module (`.wasm` / `.mbt`).
    WasmModule,
    /// `glTF` 2.0 / `.vrm` geometry & skeleton asset.
    MeshOrVrm,
    /// Compressed `.ktx2` texture or `.cube` 3D LUT.
    TextureOrLut,
    /// Lossless `.flac` / `.opus` audio asset.
    Audio,
    /// `WESL` / `WGSL` shader file.
    Shader,
    /// Unclassified supporting file.
    Other,
}

impl StudioAssetKind {
    /// Classifies an asset from its lowercase file extension.
    #[must_use]
    pub fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("wasm" | "mbt") => Self::WasmModule,
            Some("glb" | "gltf" | "vrm") => Self::MeshOrVrm,
            Some("ktx2" | "png" | "cube") => Self::TextureOrLut,
            Some("flac" | "opus" | "wav" | "ogg") => Self::Audio,
            Some("wesl" | "wgsl") => Self::Shader,
            _ => Self::Other,
        }
    }

    /// Short uppercase tag displayed inside the Asset Browser.
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::WasmModule => "WASM",
            Self::MeshOrVrm => "MESH",
            Self::TextureOrLut => "TEX",
            Self::Audio => "AUDIO",
            Self::Shader => "WESL",
            Self::Other => "FILE",
        }
    }
}

/// Single asset row displayed in the Asset Browser drawer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudioAssetEntry {
    /// Relative path inside the workspace.
    pub relative_path: String,
    /// File size in bytes.
    pub byte_len: u64,
    /// Computed `blake3` CAS digest.
    pub digest: AssetHash,
    /// Classified asset category.
    pub kind: StudioAssetKind,
}

/// Studio Asset Browser resource.
#[derive(Resource, Debug, Clone, Default)]
pub struct StudioAssetsState {
    /// Search filter string.
    pub filter_text: String,
    /// Indexed project assets.
    pub entries: Vec<StudioAssetEntry>,
}

impl StudioAssetsState {
    /// Scans `root_dir` (non-recursively up to 128 files or recursively up to 2 levels) and
    /// computes deterministic `blake3` digests.
    pub fn scan_directory(&mut self, root_dir: &Path) {
        self.entries.clear();
        self.collect_dir(root_dir, root_dir, 0);
        self.entries
            .sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    }

    fn collect_dir(&mut self, root: &Path, dir: &Path, depth: u8) {
        if depth > 2 || self.entries.len() >= 256 {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for item in rd.flatten() {
            let path = item.path();
            if path.is_dir() {
                self.collect_dir(root, &path, depth + 1);
            } else if path.is_file()
                && let Ok(bytes) = std::fs::read(&path)
            {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .to_string_lossy()
                    .into_owned();
                self.entries.push(StudioAssetEntry {
                    relative_path: rel,
                    byte_len: bytes.len() as u64,
                    digest: AssetHash::hash_bytes(&bytes),
                    kind: StudioAssetKind::from_path(&path),
                });
            }
        }
    }
}

/// Renders the Asset Browser drawer inside an `egui::Ui`.
pub fn render_assets_ui(ui: &mut egui::Ui, state: &mut StudioAssetsState) {
    ui.horizontal(|ui| {
        ui.label("Search:");
        ui.text_edit_singleline(&mut state.filter_text);
    });
    ui.separator();
    let needle = state.filter_text.trim().to_ascii_lowercase();
    egui::ScrollArea::vertical().show(ui, |ui| {
        for entry in &state.entries {
            if !needle.is_empty() && !entry.relative_path.to_ascii_lowercase().contains(&needle) {
                continue;
            }
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(entry.kind.badge())
                        .strong()
                        .color(tokens::COLOR_ACCENT_PRIMARY),
                );
                ui.label(&entry.relative_path);
                ui.label(
                    egui::RichText::new(format!("{} B", entry.byte_len))
                        .color(tokens::COLOR_TEXT_MUTED),
                );
            });
        }
    });
}
