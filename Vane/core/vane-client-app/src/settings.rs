//! Categorized Settings Panel (Graphics/HDR/3-tier GI, Audio/HRTF, Networking/Swarm/Auth URL,
//! Controls).

use bevy_egui::egui;
use vane_ui_theme::fonts::{heading, mono_metric, muted, title};
use vane_ui_theme::{COLOR_ACCENT_PRIMARY, panel_card, status_badge};

/// 3-tier Global Illumination quality preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GiTierPreset {
    /// Low: Baked probes + SSAO.
    Low,
    /// Balanced: Cascade clipmap `VoxelGI`.
    Balanced,
    /// Ultra: Full dynamic `VoxelGI` + volumetric fog.
    Ultra,
}

/// Active Settings category tab.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SettingsCategory {
    /// Display, HDR, GI tier, and ambient viewport power saving.
    #[default]
    Graphics,
    /// Steam Audio HRTF toggle and master output gain.
    Audio,
    /// P2P Swarm, metered protection, and Control Plane Auth URL.
    Networking,
    /// Flight Assist, sensitivity, and reserved host bindings.
    Controls,
}

/// Persistent client settings resource.
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "User-facing settings UI binds directly to independent egui checkbox toggles"
)]
pub struct ClientSettingsState {
    /// Active settings category.
    pub active_category: SettingsCategory,
    /// Enable native HDR swapchain output when display supports HDR.
    pub hdr_enabled: bool,
    /// 3-tier GI preset.
    pub gi_tier: GiTierPreset,
    /// Pause ambient 3D viewport rendering while browsing menus to save GPU/battery.
    pub pause_ambient_menu_viewport: bool,
    /// Enable Valve Steam Audio HRTF binaural spatialization (off = pure-Rust fallback panner).
    pub steam_audio_hrtf: bool,
    /// Master volume percentage (`0..=100`).
    pub master_volume_pct: u32,
    /// Opt-in P2P room asset swarming (auto-disabled on metered connections).
    pub p2p_swarm_enabled: bool,
    /// Auto-disable P2P swarming on metered networks.
    pub disable_swarm_on_metered: bool,
    /// Control Plane / Auth origin URL (defaults to `https://vane.sadaani.com`).
    pub auth_origin_url: String,
    /// Default Flight Assist ON in *Vane: Voidbreaker* 6-DoF flight.
    pub flight_assist_default: bool,
    /// Mouse look sensitivity multiplier.
    pub mouse_sensitivity: f32,
}

impl Default for ClientSettingsState {
    fn default() -> Self {
        Self {
            active_category: SettingsCategory::Graphics,
            hdr_enabled: true,
            gi_tier: GiTierPreset::Balanced,
            pause_ambient_menu_viewport: false,
            steam_audio_hrtf: true,
            master_volume_pct: 85,
            p2p_swarm_enabled: true,
            disable_swarm_on_metered: true,
            auth_origin_url: vane_branding::CANONICAL_ORIGIN.to_owned(),
            flight_assist_default: true,
            mouse_sensitivity: 1.0,
        }
    }
}

/// Renders the categorized Settings view.
pub fn render_settings_view(ui: &mut egui::Ui, settings: &mut ClientSettingsState) {
    ui.label(title("Settings"));
    ui.label(muted(
        "Native desktop graphics, Steam Audio HRTF acoustics, iroh QUIC networking & controls",
    ));
    ui.add_space(8.0);

    ui.horizontal(|ui| {
        for (cat, label) in [
            (SettingsCategory::Graphics, "Graphics"),
            (SettingsCategory::Audio, "Audio"),
            (SettingsCategory::Networking, "Networking"),
            (SettingsCategory::Controls, "Controls"),
        ] {
            let selected = settings.active_category == cat;
            if ui.selectable_label(selected, label).clicked() {
                settings.active_category = cat;
            }
        }
    });
    ui.add_space(8.0);

    panel_card(ui, |ui| match settings.active_category {
        SettingsCategory::Graphics => {
            ui.label(heading("Graphics & HDR Pipeline"));
            ui.checkbox(
                &mut settings.hdr_enabled,
                "Native HDR Swapchain (PQ / scRGB)",
            );
            ui.checkbox(
                &mut settings.pause_ambient_menu_viewport,
                "Pause ambient 3D viewport in Main Menu (low-GPU mode)",
            );
            ui.horizontal(|ui| {
                ui.label("Global Illumination Tier:");
                ui.selectable_value(&mut settings.gi_tier, GiTierPreset::Low, "Low");
                ui.selectable_value(&mut settings.gi_tier, GiTierPreset::Balanced, "Balanced");
                ui.selectable_value(&mut settings.gi_tier, GiTierPreset::Ultra, "Ultra");
            });
        }
        SettingsCategory::Audio => {
            ui.label(heading("Lock-Free Firewheel + Steam Audio"));
            ui.checkbox(
                &mut settings.steam_audio_hrtf,
                "Steam Audio 4.8 HRTF Binaural & Geometry Occlusion (uncheck for Pure-Rust fallback)",
            );
            ui.horizontal(|ui| {
                ui.label("Master Volume:");
                ui.add(egui::Slider::new(&mut settings.master_volume_pct, 0..=100).suffix("%"));
            });
            ui.horizontal(|ui| {
                ui.label("Master Limiter Ceiling:");
                status_badge(ui, "-0.3 dBFS / -14 LUFS", COLOR_ACCENT_PRIMARY);
            });
        }
        SettingsCategory::Networking => {
            ui.label(heading("iroh QUIC & Control Plane"));
            ui.checkbox(
                &mut settings.p2p_swarm_enabled,
                "Enable opt-in P2P room asset swarming",
            );
            ui.checkbox(
                &mut settings.disable_swarm_on_metered,
                "Auto-disable P2P swarming on metered networks",
            );
            ui.horizontal(|ui| {
                ui.label("Auth / Directory Origin URL:");
                ui.text_edit_singleline(&mut settings.auth_origin_url);
            });
        }
        SettingsCategory::Controls => {
            ui.label(heading("Controls & Host Safety"));
            ui.checkbox(
                &mut settings.flight_assist_default,
                "Enable 6-DoF Flight Assist by default",
            );
            ui.horizontal(|ui| {
                ui.label("Mouse Sensitivity:");
                ui.add(egui::Slider::new(
                    &mut settings.mouse_sensitivity,
                    0.2..=4.0,
                ));
            });
            ui.label(mono_metric(
                "Esc -> Host Top-Camera Escape Drawer (hard-reserved, cannot be hijacked by guest Wasm)",
            ));
        }
    });
}
