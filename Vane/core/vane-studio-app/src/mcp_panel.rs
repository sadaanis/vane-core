//! Vane MCP Server Audit drawer displaying embedded `rmcp` status, permission scopes, and
//! one-click atomic Undo reversal (ready for Phase 15 `vane-mcp` hookup).

use std::collections::VecDeque;

use bevy::prelude::*;
use bevy_egui::egui;
use serde::{Deserialize, Serialize};
use vane_ui_theme::tokens;

use crate::undo_stack::StudioUndoStack;

/// Single audited AI tool invocation recorded for transparent human oversight.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpAuditRecord {
    /// Tool identifier (e.g. `"terrain_sculpt"`, `"shader_apply_wgsl"`, `"playtest_run_scripted"`).
    pub tool_name: String,
    /// Caller / agent identity label.
    pub caller: String,
    /// Brief parameter summary.
    pub summary: String,
    /// True if execution passed sandbox/shader guards.
    pub succeeded: bool,
    /// Label of the matching atomic [`crate::undo_stack::UndoTransaction`], if mutating.
    pub undo_tx_label: Option<String>,
}

/// Studio resource backing the Vane MCP Audit drawer.
#[derive(Resource, Debug, Clone)]
pub struct StudioMcpAuditState {
    /// True when the local Studio MCP server endpoint is accepting connections.
    pub server_enabled: bool,
    /// Configured bind endpoint (localhost-only by default).
    pub endpoint: String,
    /// Bounded audit log of recent MCP tool calls.
    pub records: VecDeque<McpAuditRecord>,
}

impl Default for StudioMcpAuditState {
    fn default() -> Self {
        Self {
            server_enabled: true,
            endpoint: "http://127.0.0.1:15703/mcp".to_owned(),
            records: VecDeque::new(),
        }
    }
}

impl StudioMcpAuditState {
    /// Appends a tool audit record (evicting oldest entries beyond 128).
    pub fn record_call(&mut self, record: McpAuditRecord) {
        if self.records.len() >= 128 {
            self.records.pop_front();
        }
        self.records.push_back(record);
    }
}

/// Renders the Vane MCP Audit drawer inside an `egui::Ui`.
pub fn render_mcp_audit_ui(
    ui: &mut egui::Ui,
    mcp: &mut StudioMcpAuditState,
    undo: &mut StudioUndoStack,
) {
    ui.horizontal(|ui| {
        ui.checkbox(&mut mcp.server_enabled, "MCP Server Enabled");
        ui.label(
            egui::RichText::new(&mcp.endpoint)
                .monospace()
                .color(tokens::COLOR_ACCENT_PRIMARY),
        );
        if ui.button("Undo Last Tx").clicked() {
            let _ = undo.pop_undo();
        }
        ui.label(format!("History: {} tx", undo.undo_len()));
    });
    ui.separator();
    egui::ScrollArea::vertical().show(ui, |ui| {
        for rec in mcp.records.iter().rev() {
            let color = if rec.succeeded {
                tokens::COLOR_STATUS_OK
            } else {
                tokens::COLOR_STATUS_ERR
            };
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(&rec.tool_name).strong().color(color));
                ui.label(&rec.caller);
                ui.label(&rec.summary);
            });
        }
    });
}
