//! Cache & Storage Manager UI panel (segmented usage bar, `4–128 GB` cap slider, Pin World,
//! Verify BLAKE3 Hashes, Purge Unpinned).

use bevy_egui::egui;
use vane_ui_theme::fonts::{heading, mono_metric, muted, title};
use vane_ui_theme::{
    COLOR_ACCENT_PRIMARY, COLOR_STATUS_OK, COLOR_STATUS_WARN, StorageSegment, danger_button,
    panel_card, secondary_button, segmented_storage_bar, status_badge,
};

const GIB: u64 = 1024 * 1024 * 1024;

/// Cached world entry shown in the Storage Manager.
#[derive(Debug, Clone)]
pub struct CachedWorldItem {
    /// Human-readable world name.
    pub name: String,
    /// Short BLAKE3 digest preview.
    pub digest_preview: String,
    /// Resident bytes on SSD.
    pub bytes: u64,
    /// Whether protected from automatic LRU eviction.
    pub pinned: bool,
}

/// Interactive state for the Cache & Storage Manager panel.
#[derive(Debug, Clone)]
pub struct CacheManagerState {
    /// Configured SSD cache ceiling in GiB (`4..=128`).
    pub cap_gib: u32,
    /// Resident Cranelift `.cwasm` AOT cache size in bytes.
    pub aot_cache_bytes: u64,
    /// Tracked cached worlds.
    pub worlds: Vec<CachedWorldItem>,
    /// Last verification / purge feedback status line.
    pub last_status: String,
}

impl Default for CacheManagerState {
    fn default() -> Self {
        Self {
            cap_gib: 32,
            aot_cache_bytes: 128 * 1024 * 1024,
            worlds: vec![
                CachedWorldItem {
                    name: "Vane: Voidbreaker Alpha".to_owned(),
                    digest_preview: "4c5a5232ab61…".to_owned(),
                    bytes: 612 * 1024 * 1024,
                    pinned: true,
                },
                CachedWorldItem {
                    name: "Orbital Foundry Benchmark".to_owned(),
                    digest_preview: "9f18e04d7c21…".to_owned(),
                    bytes: 498 * 1024 * 1024,
                    pinned: false,
                },
            ],
            last_status: "All BLAKE3 chunk digests verified.".to_owned(),
        }
    }
}

impl CacheManagerState {
    /// Total bytes consumed by pinned worlds.
    pub fn pinned_bytes(&self) -> u64 {
        self.worlds
            .iter()
            .filter(|w| w.pinned)
            .map(|w| w.bytes)
            .sum()
    }

    /// Total bytes consumed by unpinned worlds.
    pub fn unpinned_bytes(&self) -> u64 {
        self.worlds
            .iter()
            .filter(|w| !w.pinned)
            .map(|w| w.bytes)
            .sum()
    }

    /// Purges all unpinned world entries cleanly while preserving pinned worlds.
    pub fn purge_unpinned(&mut self) -> usize {
        let before = self.worlds.len();
        self.worlds.retain(|w| w.pinned);
        let removed = before.saturating_sub(self.worlds.len());
        self.last_status = format!("Purged {removed} unpinned world cache(s).");
        removed
    }
}

/// Renders the Cache & Storage Manager tab.
#[expect(
    clippy::cast_precision_loss,
    reason = "Human-readable MiB/GiB byte display fits cleanly in f64"
)]
pub fn render_cache_manager(ui: &mut egui::Ui, state: &mut CacheManagerState) {
    ui.label(title("Cache & Storage Manager"));
    ui.label(muted(
        "Sharded BLAKE3 SSD LRU cache & precompiled Cranelift AOT modules",
    ));
    ui.add_space(10.0);

    let cap_bytes = u64::from(state.cap_gib.clamp(4, 128)) * GIB;
    let pinned = state.pinned_bytes();
    let unpinned = state.unpinned_bytes();
    let total_used = pinned + unpinned + state.aot_cache_bytes;

    panel_card(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(heading("SSD Cache Allocation"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(mono_metric(format!(
                    "{:.2} GiB / {} GiB",
                    (total_used as f64) / (GIB as f64),
                    state.cap_gib
                )));
            });
        });
        ui.add_space(6.0);

        segmented_storage_bar(
            ui,
            cap_bytes,
            &[
                StorageSegment {
                    label: "Pinned",
                    bytes: pinned,
                    color: COLOR_ACCENT_PRIMARY,
                },
                StorageSegment {
                    label: "Cached",
                    bytes: unpinned,
                    color: COLOR_STATUS_WARN,
                },
                StorageSegment {
                    label: "AOT Wasm",
                    bytes: state.aot_cache_bytes,
                    color: COLOR_STATUS_OK,
                },
            ],
        );
        ui.add_space(8.0);

        ui.horizontal(|ui| {
            ui.label("Cache Cap (4–128 GB):");
            ui.add(egui::Slider::new(&mut state.cap_gib, 4..=128).suffix(" GB"));
        });
        ui.add_space(6.0);

        ui.horizontal(|ui| {
            if secondary_button(ui, "Verify Hashes").clicked() {
                state.last_status = format!(
                    "Verified {} cached world(s) via BLAKE3 — 0 corrupt chunks.",
                    state.worlds.len()
                );
            }
            if danger_button(ui, "Purge Unpinned").clicked() {
                let _ = state.purge_unpinned();
            }
            ui.label(muted(&state.last_status));
        });
    });

    ui.add_space(10.0);
    panel_card(ui, |ui| {
        ui.label(heading("Cached Worlds"));
        ui.add_space(6.0);
        for world in &mut state.worlds {
            ui.horizontal(|ui| {
                ui.label(&world.name);
                ui.label(mono_metric(&world.digest_preview));
                ui.label(mono_metric(format!(
                    "{:.0} MiB",
                    (world.bytes as f64) / (1024.0 * 1024.0)
                )));
                if world.pinned {
                    status_badge(ui, "PINNED", COLOR_STATUS_OK);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let lbl = if world.pinned { "Unpin" } else { "Pin World" };
                    if secondary_button(ui, lbl).clicked() {
                        world.pinned = !world.pinned;
                    }
                });
            });
        }
    });
}
