//! 4-Step Studio Publish Wizard:
//! `1. Package & Assets -> 2. Shader & Sandbox Preflight -> 3. Ed25519 Manifest Signing -> 4. CAS Upload Plan`.

use bevy::prelude::*;
use bevy_egui::egui;
use ed25519_dalek::SigningKey;
use semver::Version;
use vane_protocol::{
    AssetHash, ManifestBudgets, ManifestPhysics, ModuleArtifact, SpatialGridDesc, WorldManifest,
    WorldModules,
};
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};
use vane_ui_theme::tokens;

use crate::StudioError;

/// Canonical Project Vane Control Plane CAS upload endpoint.
pub const VANE_CAS_UPLOAD_ENDPOINT: &str = "https://vane.sadaani.com/cas/";

/// Four sequential stages inside the Vane VANTAGE Publish Wizard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PublishStep {
    /// Step 1: Collect client/server `.wasm` modules and hash project assets with `blake3`.
    #[default]
    PackageAssets,
    /// Step 2: Validate all WESL/WGSL shaders via `vane-shader-guard` and check sandbox budgets.
    PreflightChecks,
    /// Step 3: Canonical CBOR + `ed25519-dalek` signing of `vane-world.manifest.json`.
    SignManifest,
    /// Step 4: Prepare content-addressed CAS blob upload URLs under `https://vane.sadaani.com/cas/`.
    CasPublish,
}

/// Interactive state for the 4-Step Publish Wizard.
#[derive(Resource, Debug, Clone)]
pub struct PublishWizardState {
    /// Active wizard stage.
    pub step: PublishStep,
    /// World identifier (`UUIDv7` or slug).
    pub world_id: String,
    /// Human-readable world title.
    pub title: String,
    /// World `SemVer` string.
    pub version: Version,
    /// 64-bit deterministic seed.
    pub world_seed: u64,
    /// Signed manifest emitted at Step 3.
    pub signed_manifest: Option<WorldManifest>,
    /// Generated CAS upload URLs emitted at Step 4.
    pub planned_cas_urls: Vec<String>,
}

impl Default for PublishWizardState {
    fn default() -> Self {
        Self {
            step: PublishStep::PackageAssets,
            world_id: "01937000-0000-7000-8000-000000000001".to_owned(),
            title: "Voidbreaker Custom Sector".to_owned(),
            version: Version::new(0, 3, 0),
            world_seed: 0x5641_4E45,
            signed_manifest: None,
            planned_cas_urls: Vec::new(),
        }
    }
}

impl PublishWizardState {
    /// Executes all 4 Publish Wizard stages synchronously and returns the signed
    /// [`WorldManifest`] paired with canonical `https://vane.sadaani.com/cas/` upload targets.
    ///
    /// # Errors
    /// Returns [`StudioError`] if any shader fails `vane-shader-guard` or manifest signing fails.
    pub fn execute_full_publish(
        &mut self,
        client_wasm_bytes: &[u8],
        server_wasm_bytes: &[u8],
        shader_sources: &[&str],
        signing_key: &SigningKey,
    ) -> Result<(WorldManifest, Vec<String>), StudioError> {
        // Step 1: Hash client & server Wasm artifacts with BLAKE3.
        self.step = PublishStep::PackageAssets;
        let client_hash = AssetHash::hash_bytes(client_wasm_bytes);
        let server_hash = AssetHash::hash_bytes(server_wasm_bytes);

        // Step 2: Shader Guard preflight on every authored WESL/WGSL shader.
        self.step = PublishStep::PreflightChecks;
        for src in shader_sources {
            validate_untrusted_shader(src, ShaderSourceKind::Wgsl)
                .map_err(|err| StudioError::ShaderValidation(err.to_string()))?;
        }

        // Step 3: Build & Ed25519-sign canonical `WorldManifest`.
        self.step = PublishStep::SignManifest;
        let mut manifest = WorldManifest {
            schema_version: 1,
            world_id: self.world_id.clone(),
            title: self.title.clone(),
            version: self.version.clone(),
            engine_min_semver: Version::new(0, 3, 0),
            world_seed: self.world_seed,
            mirror_urls: vec![VANE_CAS_UPLOAD_ENDPOINT.to_owned()],
            modules: WorldModules {
                client_wasm: ModuleArtifact {
                    blake3: client_hash,
                    bytes: client_wasm_bytes.len() as u64,
                    wit: "vane:game@0.1.0".to_owned(),
                },
                server_wasm: ModuleArtifact {
                    blake3: server_hash,
                    bytes: server_wasm_bytes.len() as u64,
                    wit: "vane:game@0.1.0".to_owned(),
                },
            },
            physics: ManifestPhysics {
                tick_hz: 60,
                floating_origin_rebase_m: 2000.0,
                double_precision: true,
                max_rollback_bytes_per_entity: 256,
            },
            spatial_grid: SpatialGridDesc {
                cell_size_m: 128.0,
                spawn_cell: [0, 0, 0],
                hlod_root_hash: AssetHash::ZERO,
                cells: Vec::new(),
            },
            budgets: ManifestBudgets {
                max_draw_calls: 4_000,
                max_vram_mb: 4_096,
                max_post_passes: 3,
                max_wasm_memory_mb: 128,
            },
            publisher_pubkey: String::new(),
            signature: String::new(),
        };

        manifest
            .sign(signing_key)
            .map_err(|err| StudioError::Publish(err.to_string()))?;
        manifest
            .verify()
            .map_err(|err| StudioError::Publish(err.to_string()))?;

        // Step 4: Construct CAS upload URLs on canonical `vane.sadaani.com`.
        self.step = PublishStep::CasPublish;
        let cas_urls = vec![
            format!("{VANE_CAS_UPLOAD_ENDPOINT}{client_hash}"),
            format!("{VANE_CAS_UPLOAD_ENDPOINT}{server_hash}"),
        ];
        self.signed_manifest = Some(manifest.clone());
        self.planned_cas_urls.clone_from(&cas_urls);

        Ok((manifest, cas_urls))
    }
}

/// Renders the 4-Step Publish Wizard drawer inside an `egui::Ui`.
pub fn render_publish_wizard_ui(ui: &mut egui::Ui, wiz: &mut PublishWizardState) {
    ui.label(
        egui::RichText::new("Publish Wizard (Ed25519 -> https://vane.sadaani.com/cas/)")
            .strong()
            .color(tokens::COLOR_ACCENT_PRIMARY),
    );
    ui.separator();
    ui.horizontal(|ui| {
        ui.label("World Title:");
        ui.text_edit_singleline(&mut wiz.title);
    });
    ui.label(format!("Current Stage: {:?}", wiz.step));
    if let Some(m) = &wiz.signed_manifest {
        ui.label(
            egui::RichText::new(format!("Signed PubKey: {}", m.publisher_pubkey))
                .color(tokens::COLOR_STATUS_OK)
                .monospace(),
        );
    }
    for url in &wiz.planned_cas_urls {
        ui.label(
            egui::RichText::new(url)
                .monospace()
                .color(tokens::COLOR_TEXT_MUTED),
        );
    }
}
