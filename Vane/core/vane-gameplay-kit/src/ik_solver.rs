//! Pure-Rust deterministic Two-Bone, FABRIK, and look-at inverse kinematics solvers
//! integrated with `vane:game/character/set-ik-target`.

use std::collections::BTreeMap;

use bevy::prelude::*;
use glam::{Quat, Vec3};

/// Clamped IK target specification queued by guest modules.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IkTargetEntry {
    /// World-space target position `(x, y, z)` in meters.
    pub target_pos: Vec3,
    /// Blend weight in `[0.0, 1.0]`.
    pub weight: f32,
}

/// Registry storing procedural IK targets keyed by `(logical_entity_id, bone_slot)`.
#[derive(Resource, Debug, Default, Clone)]
pub struct IkTargetRegistry {
    targets: BTreeMap<(u64, u16), IkTargetEntry>,
}

impl IkTargetRegistry {
    /// Sets or updates a world-space IK effector target with weight clamped to `[0.0, 1.0]`.
    pub fn set_target(&mut self, entity: u64, bone_slot: u16, target_pos: Vec3, weight: f32) {
        let safe_weight = if weight.is_finite() {
            weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if safe_weight <= 0.0 {
            self.targets.remove(&(entity, bone_slot));
            return;
        }
        self.targets.insert(
            (entity, bone_slot),
            IkTargetEntry {
                target_pos,
                weight: safe_weight,
            },
        );
    }

    /// Queries the active IK target for `(entity, bone_slot)`.
    pub fn get_target(&self, entity: u64, bone_slot: u16) -> Option<IkTargetEntry> {
        self.targets.get(&(entity, bone_slot)).copied()
    }

    /// Returns the total count of active IK targets.
    pub fn len(&self) -> usize {
        self.targets.len()
    }

    /// Returns `true` when no IK targets are active.
    pub fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }
}

/// Analytic deterministic Two-Bone IK solver returning updated `(mid_pos, end_pos)`.
///
/// Uses the law of cosines within `[|L1 - L2| + eps, L1 + L2 - eps]` and aligns the bend plane
/// toward `pole`. Blends smoothly against the original pose via `weight` in `[0.0, 1.0]`.
pub fn solve_two_bone_ik(
    root: Vec3,
    mid: Vec3,
    end: Vec3,
    target: Vec3,
    pole: Vec3,
    weight: f32,
) -> (Vec3, Vec3) {
    let w = weight.clamp(0.0, 1.0);
    if w <= 1e-5 {
        return (mid, end);
    }

    let len1 = (mid - root).length();
    let len2 = (end - mid).length();
    if len1 <= 1e-5 || len2 <= 1e-5 {
        return (mid, end);
    }

    let to_target = target - root;
    let raw_dist = to_target.length();
    let dir = if raw_dist > 1e-5 {
        to_target / raw_dist
    } else {
        (end - root).normalize_or(Vec3::Y)
    };

    let min_reach = (len1 - len2).abs() + 1e-4;
    let max_reach = (len1 + len2 - 1e-4).max(min_reach);
    let dist = raw_dist.clamp(min_reach, max_reach);

    // Distance along `dir` from `root` to the triangle altitude of the elbow/knee.
    let along = ((len1 * len1 - len2 * len2 + dist * dist) / (2.0 * dist)).clamp(-len1, len1);
    let perp_sq = (len1 * len1 - along * along).max(0.0);
    let perp = perp_sq.sqrt();

    let pole_vec = pole - root;
    let mut bend_dir = pole_vec - dir * pole_vec.dot(dir);
    if bend_dir.length_squared() <= 1e-8 {
        // Pick deterministic orthogonal fallback if pole is collinear with target axis.
        let fallback_axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        bend_dir = dir.cross(fallback_axis);
    }
    bend_dir = bend_dir.normalize();

    let solved_mid = root + dir * along + bend_dir * perp;
    let solved_end = solved_mid + ((root + dir * dist) - solved_mid).normalize_or(dir) * len2;

    (mid.lerp(solved_mid, w), end.lerp(solved_end, w))
}

/// Deterministic Forward And Backward Reaching Inverse Kinematics (FABRIK) solver preserving
/// exact inter-joint segment lengths while converging the tip toward `target`.
pub fn solve_fabrik(
    joints: &[Vec3],
    target: Vec3,
    max_iterations: usize,
    tolerance: f32,
    weight: f32,
) -> Vec<Vec3> {
    if joints.len() < 2 {
        return joints.to_vec();
    }
    let w = weight.clamp(0.0, 1.0);
    if w <= 1e-5 {
        return joints.to_vec();
    }

    let root = joints[0];
    let lengths: Vec<f32> = joints
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).length())
        .collect();
    let total_len: f32 = lengths.iter().sum();

    let mut solved = joints.to_vec();
    let last = solved.len() - 1;
    let root_to_target = target - root;
    let target_dist = root_to_target.length();

    if target_dist >= total_len {
        let dir = root_to_target.normalize_or(Vec3::Y);
        for (idx, len) in lengths.iter().enumerate() {
            solved[idx + 1] = solved[idx] + dir * *len;
        }
    } else {
        let tol_sq = tolerance.max(1e-5) * tolerance.max(1e-5);
        for _ in 0..max_iterations.max(1) {
            if solved[last].distance_squared(target) <= tol_sq {
                break;
            }
            // Forward reaching pass: pin tip to target.
            solved[last] = target;
            for i in (0..last).rev() {
                let dir = (solved[i] - solved[i + 1]).normalize_or(Vec3::Y);
                solved[i] = solved[i + 1] + dir * lengths[i];
            }
            // Backward reaching pass: pin root back to anchor.
            solved[0] = root;
            for i in 0..last {
                let dir = (solved[i + 1] - solved[i]).normalize_or(Vec3::Y);
                solved[i + 1] = solved[i] + dir * lengths[i];
            }
        }
    }

    solved
        .into_iter()
        .zip(joints.iter().copied())
        .map(|(ik_pos, orig)| orig.lerp(ik_pos, w))
        .collect()
}

/// Computes a clamped look-at delta rotation aligning `forward` toward `target` around `origin`.
pub fn solve_look_at(
    origin: Vec3,
    forward: Vec3,
    target: Vec3,
    max_angle_rad: f32,
    weight: f32,
) -> Quat {
    let w = weight.clamp(0.0, 1.0);
    if w <= 1e-5 {
        return Quat::IDENTITY;
    }
    let desired = (target - origin).normalize_or_zero();
    let fwd = forward.normalize_or_zero();
    if desired.length_squared() <= 1e-6 || fwd.length_squared() <= 1e-6 {
        return Quat::IDENTITY;
    }

    let raw_rot = Quat::from_rotation_arc(fwd, desired);
    let (axis, angle) = raw_rot.to_axis_angle();
    let clamped_angle = angle.min(max_angle_rad.max(0.0)) * w;
    Quat::from_axis_angle(axis, clamped_angle)
}
