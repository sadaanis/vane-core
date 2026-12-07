//! 3-Zone Angular Cone Scheduler (`0°–20°`, `20°–60°`, `> 60°`) wired into `vane-stream`.

use glam::Vec3;
use serde::{Deserialize, Serialize};
use vane_protocol::{AssetHash, StreamingPriority};
use vane_stream::{FoveaStreamZone, FoveatedPumpReport, StreamRequest, StreamScheduler};
use vane_traits::{AssetProviderError, ByteRange};

/// Foveated angular zone classification relative to predicted camera gaze direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FoveaZone {
    /// Inner `0°–20°` cone: full `1:1` detail and `>= 70%` reserved streaming bandwidth.
    FovealCore,
    /// Mid-peripheral `20°–60°` cone: `2x1` rate shading and `~25%` streaming bandwidth.
    MidPeriphery,
    /// Outer periphery `> 60°`: `2x2`/`4x4` rate shading and `<= 5%` streaming bandwidth.
    OuterPeriphery,
}

impl From<FoveaZone> for FoveaStreamZone {
    fn from(z: FoveaZone) -> Self {
        match z {
            FoveaZone::FovealCore => Self::FovealCore,
            FoveaZone::MidPeriphery => Self::MidPeriphery,
            FoveaZone::OuterPeriphery => Self::OuterPeriphery,
        }
    }
}

/// Bandwidth share policy across the 3 angular zones (`72% / 23% / 5%` default).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FoveaBandwidthBudget {
    /// Minimum bandwidth share reserved for [`FoveaZone::FovealCore`] (`>= 0.70`).
    pub foveal_core_min_share: f32,
    /// Target share for [`FoveaZone::MidPeriphery`] (`~0.25`).
    pub mid_periphery_share: f32,
    /// Strict ceiling share for [`FoveaZone::OuterPeriphery`] (`<= 0.05`).
    pub outer_periphery_max_share: f32,
    /// Inner foveal cone half-angle in degrees (`20.0°`).
    pub foveal_half_angle_deg: f32,
    /// Mid-periphery outer boundary in degrees (`60.0°`).
    pub mid_half_angle_deg: f32,
}

impl Default for FoveaBandwidthBudget {
    fn default() -> Self {
        Self {
            foveal_core_min_share: 0.72,
            mid_periphery_share: 0.23,
            outer_periphery_max_share: 0.05,
            foveal_half_angle_deg: 20.0,
            mid_half_angle_deg: 60.0,
        }
    }
}

/// World-space asset request tracked by [`AngularConeScheduler`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoveaTargetDescriptor {
    /// Content-addressed BLAKE3 digest.
    pub hash: AssetHash,
    /// Optional sub-range (`.ktx2` mip seek range).
    pub range: Option<ByteRange>,
    /// Optional sub-range verification hash.
    pub expected_range_hash: Option<AssetHash>,
    /// Base streaming priority lane (`P0..=P4`).
    pub base_priority: StreamingPriority,
    /// World-space bounding center.
    pub world_pos: Vec3,
    /// World-space bounding radius (shrinks effective angular offset).
    pub bounding_radius_m: f32,
}

/// Classifies spatial streaming targets against the predicted gaze cone and pumps [`StreamScheduler`].
#[derive(Debug, Clone)]
pub struct AngularConeScheduler {
    /// Zone half-angles & bandwidth split configuration.
    pub budget: FoveaBandwidthBudget,
}

impl Default for AngularConeScheduler {
    fn default() -> Self {
        Self::new(FoveaBandwidthBudget::default())
    }
}

impl AngularConeScheduler {
    /// Constructs a scheduler with explicit angular bounds and bandwidth shares.
    #[must_use]
    pub fn new(budget: FoveaBandwidthBudget) -> Self {
        Self { budget }
    }

    /// Classifies an object at `(target_pos, radius_m)` relative to `(camera_pos, gaze_forward)`.
    #[must_use]
    pub fn classify_target(
        &self,
        camera_pos: Vec3,
        gaze_forward: Vec3,
        target_pos: Vec3,
        radius_m: f32,
    ) -> FoveaZone {
        let to_target = target_pos - camera_pos;
        let dist = to_target.length();
        if dist <= radius_m.max(0.01) {
            return FoveaZone::FovealCore;
        }
        let dir = to_target / dist;
        let fwd = gaze_forward.normalize_or_zero();
        let center_angle_deg = dir.dot(fwd).clamp(-1.0, 1.0).acos().to_degrees();
        let angular_radius_deg = (radius_m / dist).clamp(0.0, 1.0).asin().to_degrees();
        let effective_deg = (center_angle_deg - angular_radius_deg).max(0.0);

        if effective_deg <= self.budget.foveal_half_angle_deg {
            FoveaZone::FovealCore
        } else if effective_deg <= self.budget.mid_half_angle_deg {
            FoveaZone::MidPeriphery
        } else {
            FoveaZone::OuterPeriphery
        }
    }

    /// Enqueues a list of candidate targets into `scheduler` classified against `predicted_gaze`.
    pub fn enqueue_targets(
        &self,
        scheduler: &mut StreamScheduler,
        camera_pos: Vec3,
        predicted_gaze: Vec3,
        targets: &[FoveaTargetDescriptor],
    ) {
        for target in targets {
            let zone = self.classify_target(
                camera_pos,
                predicted_gaze,
                target.world_pos,
                target.bounding_radius_m,
            );
            let req = StreamRequest {
                hash: target.hash,
                priority: adjusted_priority(target.base_priority, zone),
                range: target.range,
                expected_range_hash: target.expected_range_hash,
            };
            scheduler.enqueue_with_zone(req, zone.into());
        }
    }

    /// Re-evaluates pending targets with an updated lookahead direction and pumps up to
    /// `budget_bytes` enforcing `>= 70%` foveal reservation.
    ///
    /// # Errors
    /// Propagates any [`AssetProviderError`] from `StreamScheduler::pump_foveated_batch`.
    pub fn update_and_pump(
        &self,
        scheduler: &mut StreamScheduler,
        camera_pos: Vec3,
        predicted_gaze: Vec3,
        tracked: &[FoveaTargetDescriptor],
        budget_bytes: u64,
    ) -> Result<FoveatedPumpReport, AssetProviderError> {
        for target in tracked {
            let zone = self.classify_target(
                camera_pos,
                predicted_gaze,
                target.world_pos,
                target.bounding_radius_m,
            );
            let range_key = target.range.map(|r| (r.start, r.len));
            scheduler.promote_request_zone(target.hash, range_key, zone.into());
        }
        scheduler.pump_foveated_batch(budget_bytes, self.budget.foveal_core_min_share)
    }
}

const fn adjusted_priority(base: StreamingPriority, zone: FoveaZone) -> StreamingPriority {
    if matches!(base, StreamingPriority::P0Spawn) {
        return StreamingPriority::P0Spawn;
    }
    match zone {
        FoveaZone::FovealCore => StreamingPriority::P1Immediate,
        FoveaZone::MidPeriphery => base,
        FoveaZone::OuterPeriphery => StreamingPriority::P4Speculative,
    }
}
