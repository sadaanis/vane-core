//! Server-authoritative 250 ms lag-compensated hitbox rewind ring buffer (`vane-combat`).
//!
//! Never allows clients to rewind beyond [`MAX_COMBAT_REWIND_MS`] (`250 ms`), clamping any larger
//! RTT claim server-side while interpolating moving sphere/capsule hitboxes deterministically.

use std::collections::{BTreeMap, VecDeque};

use bevy::prelude::*;
use glam::{DVec3, Quat, Vec3};

/// Hard server-authoritative ceiling for lag-compensated hitbox rewind (`250 ms`).
pub const MAX_COMBAT_REWIND_MS: u16 = 250;

/// Default number of historical frames retained (`64` ticks covers > `1.0 s` at `60 Hz`).
pub const DEFAULT_REWIND_CAPACITY: usize = 64;

/// Geometric hitbox primitive stored per target entity in a rewind snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HitboxShape {
    /// Bounding sphere hitbox centered at entity `position`.
    Sphere {
        /// Radius in meters.
        radius: f32,
    },
    /// Local Y-axis oriented capsule hitbox centered at entity `position`.
    Capsule {
        /// Cylindrical half-height along local +Y in meters.
        half_height: f32,
        /// Endcap sphere radius in meters.
        radius: f32,
    },
}

/// Authoritative entity hitbox pose recorded at a specific server timestamp.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HitboxSnapshot {
    /// Deterministic logical entity identifier.
    pub entity_id: u64,
    /// Double-precision world-space hitbox center in meters.
    pub position: DVec3,
    /// Unit quaternion orientation.
    pub rotation: Quat,
    /// Primitive collider geometry.
    pub shape: HitboxShape,
}

/// Hit result returned by [`CombatRewindBuffer::rewind_raycast`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CombatRewindHit {
    /// Hit entity identifier.
    pub entity_id: u64,
    /// World-space distance from ray origin in meters.
    pub distance: f32,
    /// Double-precision hit point in world coordinates.
    pub hit_point: DVec3,
    /// Effective clamped rewind applied in milliseconds (`<= 250`).
    pub effective_rewind_ms: u16,
}

#[derive(Debug, Clone)]
struct RewindFrame {
    timestamp_ms: u64,
    entities: BTreeMap<u64, HitboxSnapshot>,
}

/// Ring buffer retaining recent authoritative entity hitbox poses for server lag compensation.
#[derive(Resource, Debug, Clone)]
pub struct CombatRewindBuffer {
    capacity: usize,
    frames: VecDeque<RewindFrame>,
    current_time_ms: u64,
}

impl Default for CombatRewindBuffer {
    fn default() -> Self {
        Self::new(DEFAULT_REWIND_CAPACITY)
    }
}

impl CombatRewindBuffer {
    /// Creates an empty rewind buffer retaining up to `capacity` historical timestamps.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(2),
            frames: VecDeque::with_capacity(capacity.max(2)),
            current_time_ms: 0,
        }
    }

    /// Returns the most recently recorded authoritative server timestamp in milliseconds.
    pub const fn current_time_ms(&self) -> u64 {
        self.current_time_ms
    }

    /// Returns the number of retained frames.
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Returns `true` if no historical frames have been recorded yet.
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Records a monotonic authoritative hitbox snapshot at `timestamp_ms`.
    pub fn record_snapshot<I>(&mut self, timestamp_ms: u64, snapshots: I)
    where
        I: IntoIterator<Item = HitboxSnapshot>,
    {
        let mut map = BTreeMap::new();
        for snap in snapshots {
            map.insert(snap.entity_id, snap);
        }
        self.current_time_ms = timestamp_ms.max(self.current_time_ms);
        if let Some(last) = self.frames.back_mut()
            && last.timestamp_ms == timestamp_ms
        {
            last.entities = map;
            return;
        }
        if self.frames.len() >= self.capacity {
            self.frames.pop_front();
        }
        self.frames.push_back(RewindFrame {
            timestamp_ms,
            entities: map,
        });
    }

    /// Samples interpolated entity poses at `target_time_ms`.
    pub fn sample_at(&self, target_time_ms: u64) -> BTreeMap<u64, HitboxSnapshot> {
        let Some(first) = self.frames.front() else {
            return BTreeMap::new();
        };
        let Some(last) = self.frames.back() else {
            return BTreeMap::new();
        };

        if target_time_ms <= first.timestamp_ms {
            return first.entities.clone();
        }
        if target_time_ms >= last.timestamp_ms {
            return last.entities.clone();
        }

        for pair in self.frames.iter().collect::<Vec<_>>().windows(2) {
            let a = pair[0];
            let b = pair[1];
            if target_time_ms >= a.timestamp_ms && target_time_ms <= b.timestamp_ms {
                let span = b.timestamp_ms.saturating_sub(a.timestamp_ms);
                #[allow(clippy::cast_precision_loss)]
                let alpha = if span == 0 {
                    0.0_f64
                } else {
                    (target_time_ms - a.timestamp_ms) as f64 / span as f64
                };
                #[allow(clippy::cast_possible_truncation)]
                let alpha_f32 = alpha as f32;

                let mut interpolated = BTreeMap::new();
                for (&entity_id, snap_a) in &a.entities {
                    if let Some(snap_b) = b.entities.get(&entity_id) {
                        interpolated.insert(
                            entity_id,
                            HitboxSnapshot {
                                entity_id,
                                position: snap_a.position.lerp(snap_b.position, alpha),
                                rotation: snap_a.rotation.slerp(snap_b.rotation, alpha_f32),
                                shape: snap_b.shape,
                            },
                        );
                    } else {
                        interpolated.insert(entity_id, *snap_a);
                    }
                }
                return interpolated;
            }
        }

        last.entities.clone()
    }

    /// Performs a server-authoritative lag-compensated raycast rewound by `rewind_ms.min(250)` ms.
    pub fn rewind_raycast(
        &self,
        shooter_entity: u64,
        origin: DVec3,
        dir: Vec3,
        max_dist: f32,
        rewind_ms: u16,
    ) -> Option<CombatRewindHit> {
        let effective_rewind_ms = rewind_ms.min(MAX_COMBAT_REWIND_MS);
        let target_time_ms = self
            .current_time_ms
            .saturating_sub(u64::from(effective_rewind_ms));
        let unit_dir = dir.normalize_or_zero();
        if unit_dir.length_squared() <= 1e-6 || max_dist <= 0.0 || !max_dist.is_finite() {
            return None;
        }

        let poses = self.sample_at(target_time_ms);
        let mut best: Option<CombatRewindHit> = None;

        for (&entity_id, snap) in &poses {
            if entity_id == shooter_entity {
                continue;
            }
            let local_origin = (origin - snap.position).as_vec3();
            let dist_opt = match snap.shape {
                HitboxShape::Sphere { radius } => {
                    intersect_ray_sphere(local_origin, unit_dir, max_dist, radius)
                }
                HitboxShape::Capsule {
                    half_height,
                    radius,
                } => {
                    let axis = (snap.rotation * Vec3::Y).normalize_or(Vec3::Y);
                    intersect_ray_capsule(
                        local_origin,
                        unit_dir,
                        max_dist,
                        -axis * half_height,
                        axis * half_height,
                        radius,
                    )
                }
            };

            if let Some(dist) = dist_opt
                && best.is_none_or(|b| dist < b.distance)
            {
                best = Some(CombatRewindHit {
                    entity_id,
                    distance: dist,
                    hit_point: origin + unit_dir.as_dvec3() * f64::from(dist),
                    effective_rewind_ms,
                });
            }
        }

        best
    }
}

fn intersect_ray_sphere(origin: Vec3, unit_dir: Vec3, max_dist: f32, radius: f32) -> Option<f32> {
    if radius <= 0.0 {
        return None;
    }
    let b = origin.dot(unit_dir);
    let c = origin.length_squared() - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let t0 = -b - sqrt_d;
    let t1 = -b + sqrt_d;
    let t = if t0 >= 0.0 {
        t0
    } else if t1 >= 0.0 {
        t1
    } else {
        return None;
    };
    (t <= max_dist).then_some(t)
}

fn intersect_ray_capsule(
    origin: Vec3,
    unit_dir: Vec3,
    max_dist: f32,
    pa: Vec3,
    pb: Vec3,
    radius: f32,
) -> Option<f32> {
    if radius <= 0.0 {
        return None;
    }
    let axis_vec = pb - pa;
    let offset_a = origin - pa;
    let axis_len_sq = axis_vec.dot(axis_vec);
    if axis_len_sq <= 1e-6 {
        return intersect_ray_sphere(origin - (pa + pb) * 0.5, unit_dir, max_dist, radius);
    }

    let axis_dot_dir = axis_vec.dot(unit_dir);
    let axis_dot_offset = axis_vec.dot(offset_a);
    let dir_dot_offset = unit_dir.dot(offset_a);
    let offset_len_sq = offset_a.dot(offset_a);

    let quad_a = axis_len_sq - axis_dot_dir * axis_dot_dir;
    let quad_b = axis_len_sq * dir_dot_offset - axis_dot_offset * axis_dot_dir;
    let quad_c = axis_len_sq * offset_len_sq
        - axis_dot_offset * axis_dot_offset
        - radius * radius * axis_len_sq;

    let mut best_t: Option<f32> = None;

    if quad_a > 1e-6 {
        let disc = quad_b * quad_b - quad_a * quad_c;
        if disc >= 0.0 {
            let hit_t = (-quad_b - disc.sqrt()) / quad_a;
            let axial = axis_dot_offset + hit_t * axis_dot_dir;
            if hit_t >= 0.0 && hit_t <= max_dist && axial >= 0.0 && axial <= axis_len_sq {
                best_t = Some(hit_t);
            }
        }
    }

    for cap_center in [pa, pb] {
        if let Some(t) = intersect_ray_sphere(origin - cap_center, unit_dir, max_dist, radius)
            && best_t.is_none_or(|cur| t < cur)
        {
            best_t = Some(t);
        }
    }

    best_t
}
