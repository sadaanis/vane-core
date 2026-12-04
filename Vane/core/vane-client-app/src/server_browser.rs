//! Tabular Server Browser displaying status, players, region, transport path (`Direct QUIC` vs
//! `Relay`), streaming asset source (`R2` / `Swarm` / `Host`), and color-coded `tnum` ping.

use bevy_egui::egui;
use vane_ui_theme::fonts::{heading, mono_metric, muted, title};
use vane_ui_theme::{
    COLOR_ACCENT_PRIMARY, COLOR_STATUS_ERR, COLOR_STATUS_OK, COLOR_STATUS_WARN, panel_card,
    ping_badge, primary_button, status_badge,
};

/// Active QUIC transport path to a server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerTransportPath {
    /// Direct hole-punched P2P/server QUIC connection.
    DirectQuic,
    /// Fallback tick-only `relay.vane.sadaani.com` relay.
    Relay,
}

/// Primary asset streaming mirror backing a server's world chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamSourceBadge {
    /// Cloudflare R2 / HTTP/3 CAS mirror (`vane.sadaani.com/cas/`).
    R2,
    /// Opt-in P2P room swarm.
    Swarm,
    /// Direct dedicated server `iroh-blobs` host.
    Host,
}

/// One row in the tabular Server Browser.
#[derive(Debug, Clone)]
pub struct ServerBrowserEntry {
    /// Online/healthy status flag.
    pub online: bool,
    /// Server display name.
    pub name: String,
    /// Current players connected.
    pub players: u16,
    /// Maximum players allowed.
    pub max_players: u16,
    /// Geographic region code (`"EU-West"`, `"US-East"`, `"AP-South"`).
    pub region: String,
    /// Transport connectivity class.
    pub transport: ServerTransportPath,
    /// Streaming asset source class.
    pub stream_source: StreamSourceBadge,
    /// Measured round-trip latency in milliseconds.
    pub ping_ms: u32,
    /// Target `iroh` `EndpointId`.
    pub endpoint_id: String,
}

/// Default initial server list seeded before live directory refresh completes.
pub fn default_server_entries() -> Vec<ServerBrowserEntry> {
    vec![
        ServerBrowserEntry {
            online: true,
            name: "Voidbreaker — Official Orbit Skirmish #1".to_owned(),
            players: 18,
            max_players: 32,
            region: "EU-West".to_owned(),
            transport: ServerTransportPath::DirectQuic,
            stream_source: StreamSourceBadge::R2,
            ping_ms: 28,
            endpoint_id: "voidbreaker-eu-west-01".to_owned(),
        },
        ServerBrowserEntry {
            online: true,
            name: "Community Canyon Racers (Swarm Enabled)".to_owned(),
            players: 11,
            max_players: 16,
            region: "US-East".to_owned(),
            transport: ServerTransportPath::DirectQuic,
            stream_source: StreamSourceBadge::Swarm,
            ping_ms: 84,
            endpoint_id: "canyon-racers-us-02".to_owned(),
        },
        ServerBrowserEntry {
            online: true,
            name: "Self-Hosted Hangar (Symmetric NAT Relay)".to_owned(),
            players: 4,
            max_players: 12,
            region: "AP-South".to_owned(),
            transport: ServerTransportPath::Relay,
            stream_source: StreamSourceBadge::Host,
            ping_ms: 148,
            endpoint_id: "self-hosted-ap-03".to_owned(),
        },
    ]
}

/// Renders the tabular Server Browser and returns `Some(endpoint_id)` if Join is clicked.
pub fn render_server_browser(
    ui: &mut egui::Ui,
    servers: &[ServerBrowserEntry],
    search_filter: &str,
) -> Option<String> {
    let mut join_target = None;
    let query = search_filter.trim().to_ascii_lowercase();

    ui.label(title("Server Browser"));
    ui.label(muted(
        "Live Ed25519-authenticated directory from https://vane.sadaani.com/v1/servers/directory",
    ));
    ui.add_space(10.0);

    panel_card(ui, |ui| {
        egui::Grid::new("vane_server_browser_grid")
            .num_columns(7)
            .striped(true)
            .spacing([14.0, 10.0])
            .show(ui, |ui| {
                ui.label(heading("Status"));
                ui.label(heading("Server"));
                ui.label(heading("Players"));
                ui.label(heading("Region"));
                ui.label(heading("Transport"));
                ui.label(heading("Assets"));
                ui.label(heading("Ping / Action"));
                ui.end_row();

                for entry in servers {
                    if !query.is_empty()
                        && !entry.name.to_ascii_lowercase().contains(&query)
                        && !entry.region.to_ascii_lowercase().contains(&query)
                        && !entry.endpoint_id.to_ascii_lowercase().contains(&query)
                    {
                        continue;
                    }

                    if entry.online {
                        status_badge(ui, "ONLINE", COLOR_STATUS_OK);
                    } else {
                        status_badge(ui, "OFFLINE", COLOR_STATUS_ERR);
                    }

                    ui.label(&entry.name);
                    ui.label(mono_metric(format!(
                        "{:>2}/{:<2}",
                        entry.players, entry.max_players
                    )));
                    ui.label(mono_metric(&entry.region));

                    match entry.transport {
                        ServerTransportPath::DirectQuic => {
                            status_badge(ui, "Direct QUIC", COLOR_STATUS_OK);
                        }
                        ServerTransportPath::Relay => {
                            status_badge(ui, "Relay", COLOR_STATUS_WARN);
                        }
                    }

                    match entry.stream_source {
                        StreamSourceBadge::R2 => status_badge(ui, "R2", COLOR_ACCENT_PRIMARY),
                        StreamSourceBadge::Swarm => status_badge(ui, "Swarm", COLOR_STATUS_OK),
                        StreamSourceBadge::Host => status_badge(ui, "Host", COLOR_STATUS_WARN),
                    }

                    ui.horizontal(|ui| {
                        ping_badge(ui, entry.ping_ms);
                        if primary_button(ui, "Join").clicked() {
                            join_target = Some(entry.endpoint_id.clone());
                        }
                    });
                    ui.end_row();
                }
            });
    });

    join_target
}
