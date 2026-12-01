//! Unified Project Vane & Vane VANTAGE brand identity, design tokens, and embedded vector assets.
//!
//! All native desktop binaries (`Client`, `Server`, `Vane VANTAGE`) and tooling consume
//! these exact tokens so visual presentation stays cohesive across Linux, Windows, and Web.

pub mod tokens;

/// Canonical platform product name.
pub const PLATFORM_NAME: &str = "Project Vane";

/// Official trademark-safe name of the authoring IDE / engine suite.
pub const STUDIO_OFFICIAL_NAME: &str = "Vane VANTAGE";

/// Concise UI display title for the authoring IDE / engine suite.
pub const STUDIO_DISPLAY_NAME: &str = "VANTAGE";

/// Full expansion of the VANTAGE acronym.
pub const STUDIO_ACRONYM: &str = "Vane Authoritative Native Transport & Asset Graphics Engine";

/// Canonical HTTPS origin for Project Vane web portal, APIs, and marketplace.
///
/// Strictly scoped to `vane.sadaani.com` (never bare `sadaani.com`).
pub const CANONICAL_ORIGIN: &str = "https://vane.sadaani.com";

/// Canonical host for the encrypted rate-limited `iroh` NAT traversal relay.
pub const CANONICAL_RELAY_HOST: &str = "relay.vane.sadaani.com";

/// Default URI scheme for deep links (`vane://join/<EndpointId>`, `vane://market/install/<id>`).
pub const URI_SCHEME: &str = "vane";

/// Embedded Project Vane minimalist geometric SVG logo.
pub const VANE_LOGO_SVG: &str = include_str!("../assets/vane-logo.svg");

/// Embedded Vane VANTAGE Studio isometric SVG logo.
pub const VANTAGE_LOGO_SVG: &str = include_str!("../assets/vantage-logo.svg");

/// Embedded raw JSON design tokens mirrored by the `vane.sadaani.com` web portal.
pub const DESIGN_TOKENS_JSON: &str = include_str!("../assets/tokens.json");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_origin_uses_vane_subdomain() {
        assert_eq!(CANONICAL_ORIGIN, "https://vane.sadaani.com");
        assert!(CANONICAL_ORIGIN.starts_with("https://vane."));
        assert_eq!(CANONICAL_RELAY_HOST, "relay.vane.sadaani.com");
    }

    #[test]
    fn studio_naming_matches_vantage_spec() {
        assert_eq!(STUDIO_OFFICIAL_NAME, "Vane VANTAGE");
        assert_eq!(STUDIO_DISPLAY_NAME, "VANTAGE");
    }

    #[test]
    fn embedded_svgs_and_tokens_are_non_empty() {
        assert!(VANE_LOGO_SVG.contains("<svg"));
        assert!(VANTAGE_LOGO_SVG.contains("<svg"));
        assert!(DESIGN_TOKENS_JSON.contains("#0B0F14"));
        assert!(DESIGN_TOKENS_JSON.contains("#14B8A6"));
    }
}
