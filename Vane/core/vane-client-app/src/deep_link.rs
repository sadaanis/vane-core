//! Canonical `vane://` deep-link URI parser shared across Linux and Windows native clients.
//!
//! Supported forms:
//! - `vane://join/<EndpointId>[?relay=<url>&world=<blake3_hex>]`
//! - `vane://world/<blake3_hex>`
//! - `vane://server/<host_or_endpoint_id>`
//! - `vane://market/install/<pkg_id>`

use std::collections::BTreeMap;

use thiserror::Error;
use vane_protocol::AssetHash;

/// Canonical Project Vane URI scheme (`vane://`).
pub const VANE_URI_SCHEME: &str = "vane://";

/// Errors returned when parsing a malformed `vane://` URI.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum DeepLinkError {
    /// URI does not begin with `vane://`.
    #[error("URI must begin with `{VANE_URI_SCHEME}`")]
    InvalidScheme,
    /// Unknown action segment after `vane://`.
    #[error("unknown vane:// action `{0}` (expected `join`, `world`, or `server`)")]
    UnknownAction(String),
    /// Target identifier after the action segment is empty or contains invalid characters.
    #[error("missing or invalid target identifier in vane:// URI")]
    MissingTarget,
    /// World hash query parameter or target is not a valid 64-char hex BLAKE3 digest.
    #[error("invalid BLAKE3 world hash `{0}`")]
    InvalidWorldHash(String),
}

/// Parsed `vane://` deep-link intent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VaneDeepLink {
    /// Join a server/session by `iroh` `EndpointId`, with optional relay URL and world hash.
    Join {
        /// Target server's `iroh` Ed25519 `EndpointId` (hex or base32 string).
        endpoint_id: String,
        /// Optional relay override URL (e.g. `https://relay.vane.sadaani.com`).
        relay_url: Option<String>,
        /// Optional pinned world BLAKE3 digest.
        world_hash: Option<AssetHash>,
    },
    /// Open or pin a specific world manifest by its canonical BLAKE3 digest.
    World {
        /// Canonical 32-byte BLAKE3 manifest digest.
        world_hash: AssetHash,
    },
    /// Focus a server entry by hostname or `EndpointId` in the Server Browser.
    Server {
        /// Hostname or endpoint identifier.
        address: String,
    },
    /// Install a verified `.vanepkg` package from `https://vane.sadaani.com/market`.
    MarketInstall {
        /// Marketplace package identifier.
        pkg_id: String,
    },
}

impl VaneDeepLink {
    /// Parses a `vane://` URI string into a typed [`VaneDeepLink`].
    ///
    /// # Errors
    /// Returns [`DeepLinkError`] if the scheme, action, target, or BLAKE3 world hash is invalid.
    pub fn parse(raw: &str) -> Result<Self, DeepLinkError> {
        let trimmed = raw.trim();
        let rest = trimmed
            .strip_prefix(VANE_URI_SCHEME)
            .ok_or(DeepLinkError::InvalidScheme)?;

        let (path_part, query_part) = match rest.split_once('?') {
            Some((p, q)) => (p, Some(q)),
            None => (rest, None),
        };

        let mut segments = path_part.split('/').filter(|s| !s.is_empty());
        let action = segments
            .next()
            .ok_or(DeepLinkError::MissingTarget)?
            .to_ascii_lowercase();
        let target = segments
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(DeepLinkError::MissingTarget)?;

        let query = parse_query(query_part);

        match action.as_str() {
            "join" => {
                if !is_safe_identifier(target) {
                    return Err(DeepLinkError::MissingTarget);
                }
                let world_hash = match query.get("world") {
                    Some(hex) => Some(
                        hex.parse::<AssetHash>()
                            .map_err(|_| DeepLinkError::InvalidWorldHash(hex.clone()))?,
                    ),
                    None => None,
                };
                let relay_url = query.get("relay").cloned();
                Ok(Self::Join {
                    endpoint_id: target.to_owned(),
                    relay_url,
                    world_hash,
                })
            }
            "world" => {
                let world_hash = target
                    .parse::<AssetHash>()
                    .map_err(|_| DeepLinkError::InvalidWorldHash(target.to_owned()))?;
                Ok(Self::World { world_hash })
            }
            "server" => {
                if !is_safe_identifier(target) {
                    return Err(DeepLinkError::MissingTarget);
                }
                Ok(Self::Server {
                    address: target.to_owned(),
                })
            }
            "market" => {
                if !target.eq_ignore_ascii_case("install") {
                    return Err(DeepLinkError::UnknownAction(format!("market/{target}")));
                }
                let pkg_id = segments
                    .next()
                    .map(str::trim)
                    .filter(|s| is_safe_identifier(s))
                    .ok_or(DeepLinkError::MissingTarget)?;
                Ok(Self::MarketInstall {
                    pkg_id: pkg_id.to_owned(),
                })
            }
            other => Err(DeepLinkError::UnknownAction(other.to_owned())),
        }
    }

    /// Formats a canonical `vane://join/<endpoint_id>` URI.
    pub fn format_join_uri(endpoint_id: &str) -> String {
        format!("{VANE_URI_SCHEME}join/{endpoint_id}")
    }
}

fn parse_query(query: Option<&str>) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let Some(q) = query else {
        return map;
    };
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && !k.is_empty()
            && !v.is_empty()
        {
            map.insert(k.to_ascii_lowercase(), v.to_owned());
        }
    }
    map
}

fn is_safe_identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_vane_join_world_and_server_deep_links() {
        let world_hash = AssetHash::hash_bytes(b"voidbreaker-alpha");
        let uri = format!(
            "vane://join/node123abc?relay=https://relay.vane.sadaani.com&world={world_hash}"
        );
        assert_eq!(
            VaneDeepLink::parse(&uri).expect("valid join URI"),
            VaneDeepLink::Join {
                endpoint_id: "node123abc".to_owned(),
                relay_url: Some("https://relay.vane.sadaani.com".to_owned()),
                world_hash: Some(world_hash),
            }
        );

        let world_uri = format!("vane://world/{world_hash}");
        assert_eq!(
            VaneDeepLink::parse(&world_uri).expect("valid world URI"),
            VaneDeepLink::World { world_hash }
        );

        assert_eq!(
            VaneDeepLink::parse("vane://market/install/starter-kit-vrm-humanoid")
                .expect("valid market install URI"),
            VaneDeepLink::MarketInstall {
                pkg_id: "starter-kit-vrm-humanoid".to_owned(),
            }
        );

        assert!(matches!(
            VaneDeepLink::parse("https://vane.sadaani.com"),
            Err(DeepLinkError::InvalidScheme)
        ));
    }
}
