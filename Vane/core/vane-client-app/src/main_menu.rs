//! `< 800 ms` cold-boot Vane Client UX Shell (`bevy_egui 0.43.1` + `vane-ui-theme`).
//!
//! Layout structure:
//! - **Left Nav Rail** (`64 px` collapsed / `220 px` expanded): Discover, Server Browser, Library,
//!   Cache & Storage, Settings.
//! - **Top Utility Bar** (`52 px`): `Ctrl+K` instant search palette + `vane://join/<EndpointId>`
//!   quick-join input.
//! - **Main Stage**: renders active tab over a pausable low-GPU ambient 3D viewport.
//! - **Isolated Host Overlays**: 4-Stage Join Overlay, Top-Camera Escape Drawer (`Esc`), and
//!   `wgpu::DeviceLost` Quarantine Modal.

use std::time::Instant;

use bevy::prelude::*;
use bevy_egui::{EguiContexts, EguiPlugin, EguiPrimaryContextPass, egui};
use vane_shader_guard::{DeviceLostEvent, DeviceLostTrap};
use vane_ui_theme::fonts::{heading, mono_metric, muted, title};
use vane_ui_theme::{
    COLOR_ACCENT_PRIMARY, COLOR_BG_ELEVATED, COLOR_BG_SURFACE, COLOR_STATUS_ERR, COLOR_STATUS_OK,
    HAIRLINE_STROKE, apply_vane_theme, keycap_hint, panel_card, primary_button, secondary_button,
    status_badge,
};

use crate::cache_manager::{CacheManagerState, render_cache_manager};
use crate::deep_link::VaneDeepLink;
use crate::discover::{DiscoverExperience, default_discover_catalog, render_discover_view};
use crate::escape_drawer::{
    EscapeDrawerState, GuestInputGate, GuestUiLayerRegistry, intercept_host_escape_input,
    render_escape_drawer, spawn_host_overlay_camera,
};
use crate::join_overlay::{JoinOverlayState, JoinStage, render_join_overlay};
use crate::quarantine_modal::{QuarantineModalState, render_quarantine_modal};
use crate::server_browser::{ServerBrowserEntry, default_server_entries, render_server_browser};
use crate::settings::{ClientSettingsState, render_settings_view};
use crate::voidbreaker_hud::render_voidbreaker_hud;
use crate::voidbreaker_play::VoidbreakerArenaState;
use crate::voidbreaker_sector::VoidbreakerSectorState;
use crate::voidbreaker_universe::UniverseOrigin;

/// Collapsed Left Nav Rail width in logical pixels (`64 px`).
pub const NAV_RAIL_COLLAPSED_PX: f32 = 64.0;

/// Expanded Left Nav Rail width in logical pixels (`220 px`).
pub const NAV_RAIL_EXPANDED_PX: f32 = 220.0;

/// Top Utility Bar height in logical pixels (`52 px`).
pub const TOP_UTILITY_BAR_HEIGHT_PX: f32 = 52.0;

/// Active primary navigation destination inside the Client Shell.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MainMenuTab {
    /// Featured experiences & *Vane: Voidbreaker*.
    #[default]
    Discover,
    /// Tabular authenticated Server Browser.
    ServerBrowser,
    /// Local pinned & recently played Library.
    Library,
    /// SSD Cache & Storage Manager (`4–128 GB` cap, Pin, Verify, Purge).
    CacheStorage,
    /// Categorized Graphics/Audio/Networking/Controls Settings.
    Settings,
}

/// High-level client session lifecycle mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ClientShellMode {
    /// Interactive Main Menu shell (cold-boot target `< 800 ms`).
    #[default]
    MainMenu,
    /// Active 3D multiplayer match (Main Menu hidden; Top-Camera `Esc` drawer armed).
    InMatch,
}

/// Primary state resource driving the Vane Client UX Shell.
#[derive(Resource, Debug, Clone)]
pub struct ClientShellState {
    /// Current session mode (`MainMenu` vs `InMatch`).
    pub mode: ClientShellMode,
    /// Selected left-rail tab.
    pub active_tab: MainMenuTab,
    /// Whether the left navigation rail is expanded (`220 px`) or collapsed (`64 px`).
    pub nav_expanded: bool,
    /// Whether the `Ctrl+K` quick-search command palette is focused/open.
    pub search_palette_open: bool,
    /// Live search query filtering Discover, Server Browser, and Library.
    pub search_query: String,
    /// `vane://join/<EndpointId>` quick-join text box content.
    pub deep_link_input: String,
    /// Validation error message if a pasted `vane://` URI was invalid.
    pub deep_link_error: Option<String>,
    /// Featured catalog cards.
    pub discover_catalog: Vec<DiscoverExperience>,
    /// Tabular server browser rows.
    pub servers: Vec<ServerBrowserEntry>,
    /// Cache & Storage Manager panel state.
    pub cache_manager: CacheManagerState,
    /// Categorized Settings state.
    pub settings: ClientSettingsState,
    /// Cold-boot start timestamp captured when `VaneClientUiPlugin` initializes.
    pub boot_started_at: Instant,
    /// Measured cold-boot duration in milliseconds once interactive Main Menu completes first frame.
    pub cold_boot_ready_ms: Option<u64>,
    /// `true` once the Main Menu shell has completed initialization and is interactive.
    pub main_menu_interactive: bool,
}

impl Default for ClientShellState {
    fn default() -> Self {
        Self {
            mode: ClientShellMode::MainMenu,
            active_tab: MainMenuTab::Discover,
            nav_expanded: true,
            search_palette_open: false,
            search_query: String::new(),
            deep_link_input: String::new(),
            deep_link_error: None,
            discover_catalog: default_discover_catalog(),
            servers: default_server_entries(),
            cache_manager: CacheManagerState::default(),
            settings: ClientSettingsState::default(),
            boot_started_at: Instant::now(),
            cold_boot_ready_ms: None,
            main_menu_interactive: false,
        }
    }
}

impl ClientShellState {
    /// Applies a parsed [`VaneDeepLink`] to shell state & [`JoinOverlayState`].
    pub fn handle_deep_link(&mut self, link: VaneDeepLink, join_overlay: &mut JoinOverlayState) {
        self.deep_link_error = None;
        match link {
            VaneDeepLink::Join { endpoint_id, .. } => {
                join_overlay.begin(endpoint_id);
            }
            VaneDeepLink::World { world_hash } => {
                self.active_tab = MainMenuTab::Library;
                self.search_query = world_hash.to_string();
            }
            VaneDeepLink::Server { address } => {
                self.active_tab = MainMenuTab::ServerBrowser;
                self.search_query = address;
            }
            VaneDeepLink::MarketInstall { pkg_id } => {
                self.active_tab = MainMenuTab::Library;
                self.search_query = pkg_id;
            }
        }
    }

    /// Processes a real or synthetic `wgpu::DeviceLost` fault via `trap`: immediately exits any
    /// active match back to `MainMenu`, persists the offending shader BLAKE3 hash in `redb`, and
    /// opens the host Quarantine Modal.
    ///
    /// # Errors
    /// Returns [`vane_shader_guard::ShaderGuardError`] if `redb` quarantine persistence fails.
    pub fn trigger_device_lost_recovery(
        &mut self,
        trap: &DeviceLostTrap,
        event: &DeviceLostEvent,
        join_overlay: &mut JoinOverlayState,
        quarantine_modal: &mut QuarantineModalState,
    ) -> Result<(), vane_shader_guard::ShaderGuardError> {
        let incident = trap.handle_device_lost(event)?;
        if incident.exit_match_immediately {
            self.mode = ClientShellMode::MainMenu;
            join_overlay.clear();
        }
        if incident.open_quarantine_modal {
            quarantine_modal.open_for_incident(incident);
        }
        Ok(())
    }
}

/// Bevy plugin wiring the Vane Client UX Shell, isolated Top-Camera Escape Menu, Z-order registry,
/// Join Overlay, and Quarantine Modal.
#[derive(Debug, Clone, Default)]
pub struct VaneClientUiPlugin {
    /// When `true`, skips GPU `EguiPlugin` rendering while running all host camera, input-gate,
    /// Z-order ceiling, and cold-boot state systems deterministically in headless CI.
    pub headless: bool,
    /// Optional startup `vane://` deep link passed via CLI args.
    pub startup_deep_link: Option<VaneDeepLink>,
}

impl Plugin for VaneClientUiPlugin {
    fn build(&self, app: &mut App) {
        let mut shell = ClientShellState::default();
        let mut join_overlay = JoinOverlayState::default();
        if let Some(link) = self.startup_deep_link.clone() {
            shell.handle_deep_link(link, &mut join_overlay);
        }

        app.insert_resource(shell)
            .insert_resource(join_overlay)
            .init_resource::<EscapeDrawerState>()
            .init_resource::<GuestInputGate>()
            .init_resource::<GuestUiLayerRegistry>()
            .init_resource::<QuarantineModalState>()
            .add_systems(Startup, spawn_host_overlay_camera)
            .add_systems(PreUpdate, intercept_host_escape_input)
            .add_systems(
                Update,
                (
                    mark_main_menu_interactive,
                    advance_join_overlay,
                    reconcile_host_actions,
                ),
            );

        if !self.headless {
            app.add_plugins(EguiPlugin::default())
                .insert_resource(bevy_egui::EguiGlobalSettings {
                    auto_create_primary_context: false,
                    ..default()
                })
                .add_systems(EguiPrimaryContextPass, render_client_ui_shell);
        }
    }
}

fn mark_main_menu_interactive(mut shell: ResMut<ClientShellState>) {
    if !shell.main_menu_interactive {
        let elapsed_ms = u64::try_from(shell.boot_started_at.elapsed().as_millis()).unwrap_or(0);
        shell.cold_boot_ready_ms = Some(elapsed_ms);
        shell.main_menu_interactive = true;
    }
}

fn advance_join_overlay(
    mut shell: ResMut<ClientShellState>,
    mut join_overlay: ResMut<JoinOverlayState>,
    mut sector: Option<ResMut<VoidbreakerSectorState>>,
) {
    let Some(started_at) = join_overlay.started_at else {
        return;
    };
    let elapsed_ms = started_at.elapsed().as_millis();
    if elapsed_ms >= 850 {
        join_overlay.clear();
        shell.mode = ClientShellMode::InMatch;
        if let Some(ref mut sec) = sector {
            sec.sector_active = true;
        }
    } else if elapsed_ms >= 600 {
        join_overlay.advance(JoinStage::Spawning);
    } else if elapsed_ms >= 380 {
        join_overlay.advance(JoinStage::ValidatingShadersAndWasm);
    } else if elapsed_ms >= 180 {
        join_overlay.advance(JoinStage::FetchingP0SpawnCell);
    }
}

fn reconcile_host_actions(
    mut shell: ResMut<ClientShellState>,
    mut drawer: ResMut<EscapeDrawerState>,
    mut quarantine: ResMut<QuarantineModalState>,
    mut join_overlay: ResMut<JoinOverlayState>,
) {
    if drawer.leave_requested {
        drawer.leave_requested = false;
        shell.mode = ClientShellMode::MainMenu;
        join_overlay.clear();
    }
    if drawer.open_settings_requested {
        drawer.open_settings_requested = false;
        shell.mode = ClientShellMode::MainMenu;
        shell.active_tab = MainMenuTab::Settings;
    }
    if quarantine.return_to_menu_requested {
        quarantine.return_to_menu_requested = false;
        shell.mode = ClientShellMode::MainMenu;
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Unified top-bar, collapsible nav rail, main stage, and host overlay pass in one egui frame"
)]
fn render_client_ui_shell(
    mut contexts: EguiContexts,
    mut shell: ResMut<ClientShellState>,
    mut join_overlay: ResMut<JoinOverlayState>,
    mut escape_drawer: ResMut<EscapeDrawerState>,
    mut quarantine_modal: ResMut<QuarantineModalState>,
    mut arena: Option<ResMut<VoidbreakerArenaState>>,
    sector: Option<Res<VoidbreakerSectorState>>,
    mut universe: Option<ResMut<UniverseOrigin>>,
) {
    let Ok(ctx) = contexts.ctx_mut() else {
        return;
    };
    apply_vane_theme(ctx);

    // Ctrl+K instant search shortcut inside Main Menu.
    if ctx.input(|i| i.modifiers.command && i.key_pressed(egui::Key::K)) {
        shell.search_palette_open = !shell.search_palette_open;
    }

    if shell.mode == ClientShellMode::MainMenu {
        let mut viewport_ui = egui::Ui::new(
            ctx.clone(),
            egui::Id::new("vane_main_menu_viewport"),
            egui::UiBuilder::new()
                .layer_id(egui::LayerId::background())
                .max_rect(ctx.viewport_rect()),
        );

        // 1. Top Utility Bar (52 px)
        egui::Panel::top("vane_top_utility_bar")
            .exact_size(TOP_UTILITY_BAR_HEIGHT_PX)
            .frame(
                egui::Frame::new()
                    .fill(COLOR_BG_SURFACE)
                    .stroke(HAIRLINE_STROKE)
                    .inner_margin(egui::Margin::symmetric(12, 8)),
            )
            .show(&mut viewport_ui, |ui| {
                ui.horizontal_centered(|ui| {
                    let toggle_lbl = if shell.nav_expanded { "<<" } else { ">>" };
                    if secondary_button(ui, toggle_lbl).clicked() {
                        shell.nav_expanded = !shell.nav_expanded;
                    }
                    ui.label(heading(vane_branding::PLATFORM_NAME));
                    ui.separator();

                    // Instant search bar (Ctrl+K)
                    let search_resp = ui.add(
                        egui::TextEdit::singleline(&mut shell.search_query)
                            .desired_width(220.0)
                            .hint_text("Search worlds & servers…"),
                    );
                    if shell.search_palette_open {
                        search_resp.request_focus();
                        shell.search_palette_open = false;
                    }
                    keycap_hint(ui, "Ctrl+K");
                    ui.separator();

                    // vane://join/<EndpointId> paste/join box
                    ui.add(
                        egui::TextEdit::singleline(&mut shell.deep_link_input)
                            .desired_width(240.0)
                            .hint_text("vane://join/<EndpointId>"),
                    );
                    if primary_button(ui, "Connect").clicked() {
                        let raw = shell.deep_link_input.clone();
                        match VaneDeepLink::parse(&raw) {
                            Ok(link) => shell.handle_deep_link(link, &mut join_overlay),
                            Err(err) => shell.deep_link_error = Some(err.to_string()),
                        }
                    }
                    if let Some(err) = &shell.deep_link_error {
                        status_badge(ui, err, COLOR_STATUS_ERR);
                    }
                });
            });

        // 2. Left Nav Rail (64 px collapsed / 220 px expanded)
        let rail_width = if shell.nav_expanded {
            NAV_RAIL_EXPANDED_PX
        } else {
            NAV_RAIL_COLLAPSED_PX
        };
        egui::Panel::left("vane_left_nav_rail")
            .exact_size(rail_width)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(COLOR_BG_SURFACE)
                    .stroke(HAIRLINE_STROKE)
                    .inner_margin(egui::Margin::same(10)),
            )
            .show(&mut viewport_ui, |ui| {
                let nav_items = [
                    (MainMenuTab::Discover, "D", "Discover"),
                    (MainMenuTab::ServerBrowser, "S", "Server Browser"),
                    (MainMenuTab::Library, "L", "Library"),
                    (MainMenuTab::CacheStorage, "C", "Cache & Storage"),
                    (MainMenuTab::Settings, "G", "Settings"),
                ];
                for (tab, short, full) in nav_items {
                    let active = shell.active_tab == tab;
                    let label = if shell.nav_expanded { full } else { short };
                    let btn = egui::Button::new(label)
                        .min_size(egui::vec2(rail_width - 20.0, 34.0))
                        .fill(if active {
                            COLOR_BG_ELEVATED
                        } else {
                            COLOR_BG_SURFACE
                        })
                        .stroke(if active {
                            egui::Stroke::new(1.0, COLOR_ACCENT_PRIMARY)
                        } else {
                            egui::Stroke::NONE
                        });
                    if ui.add(btn).clicked() {
                        shell.active_tab = tab;
                    }
                }
            });

        // 3. Central Stage
        egui::CentralPanel::default().show(&mut viewport_ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                let mut requested_join: Option<String> = None;
                match shell.active_tab {
                    MainMenuTab::Discover => {
                        requested_join =
                            render_discover_view(ui, &shell.discover_catalog, &shell.search_query);
                    }
                    MainMenuTab::ServerBrowser => {
                        requested_join =
                            render_server_browser(ui, &shell.servers, &shell.search_query);
                    }
                    MainMenuTab::Library => {
                        render_library_view(ui, &shell.cache_manager);
                    }
                    MainMenuTab::CacheStorage => {
                        render_cache_manager(ui, &mut shell.cache_manager);
                    }
                    MainMenuTab::Settings => {
                        render_settings_view(ui, &mut shell.settings);
                    }
                }
                if let Some(endpoint) = requested_join {
                    join_overlay.begin(endpoint);
                }
            });
        });
    }

    // 4. Live Voidbreaker Cockpit HUD (during active match when no modal blocks it)
    if shell.mode == ClientShellMode::InMatch
        && !escape_drawer.open
        && quarantine_modal.active_incident.is_none()
        && let (Some(arena_state), Some(sector_state), Some(universe_state)) = (
            arena.as_deref_mut(),
            sector.as_deref(),
            universe.as_deref_mut(),
        )
    {
        render_voidbreaker_hud(ctx, arena_state, sector_state, universe_state);
    }

    // 5. Isolated Host Overlays (always strictly above creator UI layers)
    let _ = render_join_overlay(ctx, &mut join_overlay);
    render_escape_drawer(ctx, &mut escape_drawer);
    render_quarantine_modal(ctx, &mut quarantine_modal);
}

fn render_library_view(ui: &mut egui::Ui, cache: &CacheManagerState) {
    ui.label(title("Library"));
    ui.label(muted(
        "Locally pinned and cached worlds ready for instant warm rejoin",
    ));
    ui.add_space(10.0);
    for world in &cache.worlds {
        panel_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(heading(&world.name));
                ui.label(mono_metric(&world.digest_preview));
                if world.pinned {
                    status_badge(ui, "PINNED", COLOR_STATUS_OK);
                }
            });
        });
        ui.add_space(6.0);
    }
}
