//! Marketplace query & manifest inspection MCP tools (`https://vane.sadaani.com/market`).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use vane_protocol::WorldManifest;

use crate::McpError;

/// Canonical Vane Marketplace URL.
pub const VANE_MARKET_URL: &str = "https://vane.sadaani.com/market";

/// Parameters for `market_search_packages`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MarketSearchArgs {
    /// Substring query matching package ID, title, or tags.
    pub query: String,
}

/// Curated or indexed Vane Marketplace package listing entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarketPackageSummary {
    /// Package ID (`vane://market/install/<pkg_id>`).
    pub pkg_id: String,
    /// Display title.
    pub title: String,
    /// SPDX license identifier (`"MIT"`, `"Apache-2.0"`, `"CC0-1.0"`).
    pub license: String,
    /// Canonical install deep link.
    pub install_uri: String,
}

/// Searches built-in curated Vane SDK & community package descriptors matching `args.query`.
pub fn market_search_packages(args: &MarketSearchArgs) -> Vec<MarketPackageSummary> {
    let all = [
        MarketPackageSummary {
            pkg_id: "starter-kit-vrm-humanoid".to_owned(),
            title: "Vane Starter Kit: VRM 1.0 Humanoid + Active Ragdoll".to_owned(),
            license: "MIT".to_owned(),
            install_uri: "vane://market/install/starter-kit-vrm-humanoid".to_owned(),
        },
        MarketPackageSummary {
            pkg_id: "starter-kit-4wheel-vehicle".to_owned(),
            title: "Vane Starter Kit: 4-Wheel oxijolt Suspension Vehicle".to_owned(),
            license: "MIT".to_owned(),
            install_uri: "vane://market/install/starter-kit-4wheel-vehicle".to_owned(),
        },
        MarketPackageSummary {
            pkg_id: "starter-kit-acoustic-building".to_owned(),
            title: "Vane Starter Kit: Steam Audio Multi-Room Building".to_owned(),
            license: "CC0-1.0".to_owned(),
            install_uri: "vane://market/install/starter-kit-acoustic-building".to_owned(),
        },
    ];
    let needle = args.query.trim().to_ascii_lowercase();
    all.into_iter()
        .filter(|p| {
            needle.is_empty()
                || p.pkg_id.to_ascii_lowercase().contains(&needle)
                || p.title.to_ascii_lowercase().contains(&needle)
        })
        .collect()
}

/// Descriptor resolved when preparing a one-click `vane://market/install/<pkg_id>` install.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MarketInstallDescriptor {
    /// Package ID (`starter-kit-vrm-humanoid`, etc.).
    pub pkg_id: String,
    /// Native OS deep-link launcher URI (`vane://market/install/<pkg_id>`).
    pub install_uri: String,
    /// Marketplace HTTP API fetch endpoint.
    pub api_install_url: String,
}

/// Formats canonical `vane://market/install/<pkg_id>` and API install endpoints for a package.
#[must_use]
pub fn market_install_package_descriptor(
    pkg_id: &str,
    marketplace_base_url: Option<&str>,
) -> MarketInstallDescriptor {
    let base = marketplace_base_url
        .unwrap_or("https://vane.sadaani.com")
        .trim_end_matches('/');
    let clean_id = pkg_id.trim();
    MarketInstallDescriptor {
        pkg_id: clean_id.to_owned(),
        install_uri: format!("vane://market/install/{clean_id}"),
        api_install_url: format!("{base}/api/v1/market/install/{clean_id}"),
    }
}

/// Parses and cryptographically verifies a `vane-world.manifest.json` document.
///
/// # Errors
/// Returns [`McpError::InvalidArgs`] if JSON syntax, budgets, or Ed25519 signature verification fail.
pub fn market_inspect_manifest(manifest_json: &str) -> Result<WorldManifest, McpError> {
    let manifest: WorldManifest = serde_json::from_str(manifest_json)
        .map_err(|err| McpError::InvalidArgs(format!("manifest parse failed: {err}")))?;
    manifest
        .verify()
        .map_err(|err| McpError::InvalidArgs(format!("manifest verification failed: {err}")))?;
    Ok(manifest)
}
