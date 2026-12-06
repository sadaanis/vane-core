//! Native 2D sprites, chunked tilemaps (`bevy_ecs_tilemap` + `bevy_ecs_tiled`), and 2D
//! deterministic physics (`bevy_rapier2d`) bridged to `vane:game/scene-2d`.

use std::collections::BTreeMap;

use bevy::prelude::*;
use bevy_ecs_tiled::prelude::*;
use bevy_ecs_tilemap::TilemapPlugin;
use bevy_rapier2d::prelude::*;
use glam::Vec2;
use vane_protocol::AssetHash;

/// Maximum permitted raw `.tmx` XML payload size (`16 MiB`).
pub const MAX_TMX_BYTES: usize = 16 * 1024 * 1024;
/// Maximum permitted single XML start tag byte length (`8 KiB`).
pub const MAX_TMX_START_TAG_BYTES: usize = 8_192;
/// Maximum permitted attributes on a single XML start tag (guards quadratic attribute scans).
pub const MAX_TMX_ATTRS_PER_TAG: usize = 128;
/// Maximum permitted `xmlns` namespace declarations on a single XML start tag.
pub const MAX_TMX_XMLNS_PER_TAG: usize = 16;

/// Defense-in-depth single-pass `O(N)` XML tag budget validator run before passing untrusted
/// `.tmx` tilemap bytes into `tiled` / `bevy_ecs_tiled` (`RUSTSEC-2026-0194` & `0195` guard).
///
/// # Errors
/// Returns a descriptive error message if the payload exceeds size, start-tag length,
/// attribute count, or `xmlns` declaration ceilings, or contains an unterminated tag/quote.
pub fn validate_tmx_xml_budget(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() > MAX_TMX_BYTES {
        return Err(format!(
            "tmx payload {} bytes exceeds {} byte limit",
            bytes.len(),
            MAX_TMX_BYTES
        ));
    }

    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] != b'<' {
            i += 1;
            continue;
        }
        // Skip XML comments (`<!-- ... -->`).
        if bytes[i..].starts_with(b"<!--") {
            let Some(end_rel) = bytes[i + 4..].windows(3).position(|w| w == b"-->") else {
                return Err("unterminated xml comment in tmx payload".to_owned());
            };
            i += 4 + end_rel + 3;
            continue;
        }

        let tag_start = i;
        let mut idx = i + 1;
        let mut quote: Option<u8> = None;
        let mut attrs = 0_usize;
        let mut xmlns_count = 0_usize;

        while idx < bytes.len() {
            if idx - tag_start > MAX_TMX_START_TAG_BYTES {
                return Err(format!(
                    "tmx start tag exceeds {MAX_TMX_START_TAG_BYTES} byte limit"
                ));
            }
            let b = bytes[idx];
            if let Some(q) = quote {
                if b == q {
                    quote = None;
                }
                idx += 1;
                continue;
            }
            if b == b'"' || b == b'\'' {
                quote = Some(b);
                idx += 1;
                continue;
            }
            if b == b'=' {
                attrs += 1;
                if attrs > MAX_TMX_ATTRS_PER_TAG {
                    return Err(format!(
                        "tmx start tag exceeds {MAX_TMX_ATTRS_PER_TAG} attributes limit"
                    ));
                }
                if idx >= 5 && &bytes[idx - 5..idx] == b"xmlns"
                    || bytes[tag_start..idx]
                        .windows(6)
                        .last()
                        .is_some_and(|w| w == b"xmlns:")
                {
                    xmlns_count += 1;
                    if xmlns_count > MAX_TMX_XMLNS_PER_TAG {
                        return Err(format!(
                            "tmx start tag exceeds {MAX_TMX_XMLNS_PER_TAG} xmlns declarations"
                        ));
                    }
                }
            } else if b == b'>' {
                break;
            }
            idx += 1;
        }

        if idx >= bytes.len() || quote.is_some() {
            return Err("unterminated xml tag or quote in tmx payload".to_owned());
        }
        i = idx + 1;
    }

    Ok(())
}

/// Spawned 2D sprite descriptor queued by a guest module.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingSprite2d {
    /// Deterministic logical 2D entity identifier.
    pub entity_id: u64,
    /// Content-addressed BLAKE3 texture asset hash.
    pub texture: AssetHash,
    /// Optional validated 2D WESL/WGSL shader hash.
    pub shader: Option<AssetHash>,
    /// World-space 2D coordinates `(x, y)` in pixels/world units.
    pub pos: Vec2,
    /// Sprite quad dimensions `(width, height)`.
    pub size: Vec2,
    /// Explicit depth sorting layer.
    pub z_layer: f32,
}

/// Spawned Tiled tilemap asset descriptor queued by a guest module.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendingTilemap2d {
    /// Deterministic logical 2D entity identifier.
    pub entity_id: u64,
    /// Content-addressed BLAKE3 Tiled `.tmx`/`.tmj` asset hash.
    pub tilemap_asset: AssetHash,
    /// World-space origin offset `(x, y)`.
    pub origin: Vec2,
}

/// Host-side registry buffering `vane:game/scene-2d` commands between ticks and Bevy ECS sync.
#[derive(Resource, Debug, Default, Clone)]
pub struct Scene2dRegistry {
    next_id: u64,
    /// Registered 2D sprite entities mapped by logical ID.
    pub sprites: BTreeMap<u64, PendingSprite2d>,
    /// Registered Tiled tilemap entities mapped by logical ID.
    pub tilemaps: BTreeMap<u64, PendingTilemap2d>,
    /// Queued 2D linear impulses drained onto `Rapier2D` `ExternalImpulse` components.
    pub pending_impulses: Vec<(u64, Vec2)>,
    /// Mapping from logical ID to spawned Bevy `Entity` once materialized.
    pub ecs_entities: BTreeMap<u64, Entity>,
}

impl Scene2dRegistry {
    fn alloc_id(&mut self) -> u64 {
        self.next_id = self.next_id.saturating_add(1);
        self.next_id
    }

    /// Registers a 2D sprite entity and returns its deterministic logical ID.
    pub fn spawn_sprite(
        &mut self,
        texture: AssetHash,
        shader: Option<AssetHash>,
        pos: Vec2,
        size: Vec2,
        z_layer: f32,
    ) -> u64 {
        let entity_id = self.alloc_id();
        self.sprites.insert(
            entity_id,
            PendingSprite2d {
                entity_id,
                texture,
                shader,
                pos,
                size,
                z_layer,
            },
        );
        entity_id
    }

    /// Registers a Tiled tilemap entity and returns its deterministic logical ID.
    pub fn spawn_tilemap(&mut self, tilemap_asset: AssetHash, origin: Vec2) -> u64 {
        let entity_id = self.alloc_id();
        self.tilemaps.insert(
            entity_id,
            PendingTilemap2d {
                entity_id,
                tilemap_asset,
                origin,
            },
        );
        entity_id
    }

    /// Queues an instantaneous 2D physics impulse `(ix, iy)` for the target logical entity.
    pub fn apply_impulse_2d(&mut self, entity: u64, impulse: Vec2) {
        if impulse.x.is_finite() && impulse.y.is_finite() {
            self.pending_impulses.push((entity, impulse));
        }
    }
}

/// Marker component linking a Bevy 2D entity to its logical guest entity ID.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Scene2dEntity {
    /// Deterministic logical 2D entity ID.
    pub logical_id: u64,
}

/// Plugin initializing `bevy_ecs_tilemap`, `bevy_ecs_tiled`, and `bevy_rapier2d` together with
/// [`Scene2dRegistry`] impulse application.
#[derive(Debug, Default, Clone, Copy)]
pub struct Vane2dPlugin;

impl Plugin for Vane2dPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<TilemapPlugin>() {
            app.add_plugins(TilemapPlugin);
        }
        if !app.is_plugin_added::<TiledPlugin>() {
            app.add_plugins(TiledPlugin::default());
        }
        app.add_plugins(RapierPhysicsPlugin::<NoUserData>::pixels_per_meter(100.0))
            .init_resource::<Scene2dRegistry>()
            .add_systems(
                Update,
                (materialize_2d_entities, flush_rapier2d_impulses).chain(),
            );
    }
}

fn materialize_2d_entities(mut commands: Commands, mut registry: ResMut<Scene2dRegistry>) {
    let pending_sprites: Vec<PendingSprite2d> = registry
        .sprites
        .values()
        .filter(|s| !registry.ecs_entities.contains_key(&s.entity_id))
        .cloned()
        .collect();

    for sprite in pending_sprites {
        let half = (sprite.size * 0.5).max(Vec2::splat(1.0));
        let spawned = commands
            .spawn((
                Scene2dEntity {
                    logical_id: sprite.entity_id,
                },
                Transform::from_xyz(sprite.pos.x, sprite.pos.y, sprite.z_layer),
                RigidBody::Dynamic,
                Collider::cuboid(half.x, half.y),
                ExternalImpulse::default(),
            ))
            .id();
        registry.ecs_entities.insert(sprite.entity_id, spawned);
    }
}

fn flush_rapier2d_impulses(
    mut registry: ResMut<Scene2dRegistry>,
    mut impulses: Query<&mut ExternalImpulse>,
) {
    let queued = std::mem::take(&mut registry.pending_impulses);
    for (logical_id, impulse) in queued {
        if let Some(&entity) = registry.ecs_entities.get(&logical_id)
            && let Ok(mut ext) = impulses.get_mut(entity)
        {
            ext.impulse += bevy::math::Vec2::new(impulse.x, impulse.y);
        }
    }
}
