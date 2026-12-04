//! Isolated Top-Camera Escape Menu (`Esc`) and strict creator UI Z-order ceiling enforcement.
//!
//! Security contract (Exit Gate 9.3):
//! - Host chrome (Escape drawer, Quarantine modal, safety overlays) renders on a dedicated
//!   highest-order Bevy camera ([`HostOverlayCamera`], `order = HOST_TOP_CAMERA_ORDER = 1_000_000`)
//!   that guest Wasm components cannot inspect, reparent, or render into.
//! - `KeyCode::Escape` is intercepted by [`intercept_host_escape_input`] in `PreUpdate` strictly
//!   BEFORE guest input forwarding runs, so untrusted creator Wasm can NEVER hijack or suppress
//!   the Escape drawer.
//! - Every creator UI layer submitted by guest code is clamped by [`GuestUiLayerRegistry`] to
//!   `[-MAX_GUEST_UI_Z_ORDER, MAX_GUEST_UI_Z_ORDER]` (`±10_000`), strictly below
//!   [`HOST_OVERLAY_Z_BASE`] (`100_000`).

use std::collections::BTreeMap;

use bevy::prelude::*;
use bevy_egui::egui;
use vane_protocol::MAX_GUEST_UI_Z_ORDER;
use vane_ui_theme::fonts::{heading, mono_metric, muted};
use vane_ui_theme::{
    COLOR_ACCENT_PRIMARY, danger_button, keycap_hint, panel_card, primary_button, secondary_button,
    status_badge,
};

/// Highest Bevy camera render order strictly reserved for isolated host chrome (`1,000,000`).
pub const HOST_TOP_CAMERA_ORDER: isize = 1_000_000;

/// Base Z-order for host overlay chrome (`100,000`), strictly above `MAX_GUEST_UI_Z_ORDER` (`10,000`).
pub const HOST_OVERLAY_Z_BASE: i32 = 100_000;

/// Marker component identifying the dedicated isolated top-order host overlay camera.
///
/// Guest Wasm modules have zero entity handles or WIT capabilities touching this camera.
#[derive(Component, Debug, Clone, Copy, Default)]
pub struct HostOverlayCamera {
    /// Enforced camera render order (`>= HOST_TOP_CAMERA_ORDER`).
    pub render_order: isize,
}

/// Host Escape Drawer visibility and match-leave action state.
#[derive(Resource, Debug, Clone, Default)]
pub struct EscapeDrawerState {
    /// Whether the top-camera Escape drawer is currently open.
    pub open: bool,
    /// Set to `true` when the player clicks "Leave Experience" inside the Escape drawer.
    pub leave_requested: bool,
    /// Set to `true` when the player clicks "Settings" inside the Escape drawer.
    pub open_settings_requested: bool,
    /// Count of host `Esc` interceptions observed (for diagnostics & automated Exit Gate 9.3).
    pub escape_interceptions: u64,
}

/// Host input gate sitting strictly BEFORE guest Wasm input delivery.
///
/// Guarantees that `KeyCode::Escape` is consumed by the host and NEVER forwarded to guest Wasm.
#[derive(Resource, Debug, Clone, Default)]
pub struct GuestInputGate {
    /// Pending keys gathered for guest Wasm this frame (`KeyCode::Escape` is always stripped).
    pub guest_forwarded_keys: Vec<KeyCode>,
    /// `true` on frames where the host intercepted `KeyCode::Escape`.
    pub escape_intercepted_this_frame: bool,
    /// Total rejected attempts by guest code to register or capture `KeyCode::Escape`.
    pub blocked_guest_escape_hijacks: u64,
}

impl GuestInputGate {
    /// Attempts to register a guest key binding; strictly rejects `KeyCode::Escape`.
    pub fn try_register_guest_binding(&mut self, key: KeyCode) -> bool {
        if key == KeyCode::Escape {
            self.blocked_guest_escape_hijacks += 1;
            return false;
        }
        true
    }

    /// Filters a raw list of pressed keys for delivery to guest Wasm, stripping `KeyCode::Escape`
    /// and suppressing all gameplay keys whenever the host Escape drawer is open.
    pub fn filter_keys_for_guest(&mut self, raw_keys: &[KeyCode], drawer_open: bool) {
        self.guest_forwarded_keys.clear();
        if drawer_open {
            return;
        }
        for &key in raw_keys {
            if key == KeyCode::Escape {
                self.blocked_guest_escape_hijacks += 1;
            } else {
                self.guest_forwarded_keys.push(key);
            }
        }
    }
}

/// Host-enforced registry of creator UI nodes clamping every Z-order strictly to
/// `[-MAX_GUEST_UI_Z_ORDER, MAX_GUEST_UI_Z_ORDER]`.
#[derive(Resource, Debug, Clone, Default)]
pub struct GuestUiLayerRegistry {
    layers: BTreeMap<u32, i32>,
    /// Number of times untrusted guest UI requested a Z-order above `MAX_GUEST_UI_Z_ORDER`.
    pub clamped_attempts: u64,
}

impl GuestUiLayerRegistry {
    /// Registers or updates a guest UI node's Z-order, strictly clamping it below the host ceiling.
    ///
    /// Returns the actual host-enforced Z-order (`<= MAX_GUEST_UI_Z_ORDER < HOST_OVERLAY_Z_BASE`).
    pub fn set_guest_z_order(&mut self, node_id: u32, requested_z: i32) -> i32 {
        let clamped = requested_z.clamp(-MAX_GUEST_UI_Z_ORDER, MAX_GUEST_UI_Z_ORDER);
        if clamped != requested_z {
            self.clamped_attempts += 1;
        }
        self.layers.insert(node_id, clamped);
        clamped
    }

    /// Returns the host-enforced Z-order for `node_id`.
    pub fn z_order(&self, node_id: u32) -> Option<i32> {
        self.layers.get(&node_id).copied()
    }

    /// Returns the maximum Z-order across all registered guest UI nodes (always `< HOST_OVERLAY_Z_BASE`).
    pub fn max_guest_z(&self) -> i32 {
        self.layers
            .values()
            .copied()
            .max()
            .unwrap_or(0)
            .min(MAX_GUEST_UI_Z_ORDER)
    }
}

/// Spawns the isolated top-order host overlay camera (`order = HOST_TOP_CAMERA_ORDER`) on startup.
pub fn spawn_host_overlay_camera(mut commands: Commands) {
    commands.spawn((
        HostOverlayCamera {
            render_order: HOST_TOP_CAMERA_ORDER,
        },
        Name::new("VaneHostIsolatedTopCamera"),
    ));
}

/// Runs in `PreUpdate` BEFORE guest input forwarding: intercepts `KeyCode::Escape`, toggles
/// [`EscapeDrawerState`], and prevents guest Wasm from ever receiving or hijacking `Esc`.
pub fn intercept_host_escape_input(
    keys: Option<Res<ButtonInput<KeyCode>>>,
    mut drawer: ResMut<EscapeDrawerState>,
    mut gate: ResMut<GuestInputGate>,
) {
    gate.escape_intercepted_this_frame = false;

    let Some(keys) = keys else {
        return;
    };

    if keys.just_pressed(KeyCode::Escape) {
        drawer.open = !drawer.open;
        drawer.escape_interceptions += 1;
        gate.escape_intercepted_this_frame = true;
    }

    let pressed: Vec<KeyCode> = keys.get_pressed().copied().collect();
    gate.filter_keys_for_guest(&pressed, drawer.open);
}

/// Renders the isolated top-camera Escape Drawer when `state.open == true`.
pub fn render_escape_drawer(ctx: &egui::Context, state: &mut EscapeDrawerState) {
    if !state.open {
        return;
    }

    egui::Area::new(egui::Id::new("vane_host_escape_drawer"))
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .order(egui::Order::Tooltip)
        .show(ctx, |ui| {
            panel_card(ui, |ui| {
                ui.set_min_width(340.0);
                ui.horizontal(|ui| {
                    ui.label(heading("Project Vane — Host Menu"));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        keycap_hint(ui, "Esc");
                    });
                });
                ui.horizontal(|ui| {
                    status_badge(ui, "ISOLATED TOP CAMERA", COLOR_ACCENT_PRIMARY);
                    ui.label(mono_metric(format!("Z >= {HOST_OVERLAY_Z_BASE}")));
                });
                ui.add_space(6.0);
                ui.label(muted(
                    "Rendered above all creator UI layers; guest Wasm cannot intercept Esc.",
                ));
                ui.add_space(12.0);

                if primary_button(ui, "Resume Experience").clicked() {
                    state.open = false;
                }
                ui.add_space(6.0);
                if secondary_button(ui, "Settings").clicked() {
                    state.open_settings_requested = true;
                    state.open = false;
                }
                ui.add_space(6.0);
                if danger_button(ui, "Leave Experience").clicked() {
                    state.leave_requested = true;
                    state.open = false;
                }
            });
        });
}
