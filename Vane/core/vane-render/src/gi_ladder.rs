//! Three-Tier Global Illumination Ladder (Tier 1 Baked -> Tier 2 `VoxelGI` -> Tier 3 Experimental RT).

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

/// Three-tier scalability ladder for Project Vane lighting & global illumination.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum GiTier {
    /// Tier 1: Zero-runtime-cost Reflection Probes + `IrradianceVolume` + baked lightmaps (`vane-gi-baker`).
    Tier1Baked,
    /// Tier 2A: Pre-voxelized static 3D brick blob + real-time light injection + 6-dir cone tracing.
    #[default]
    Tier2VoxelGiModeA,
    /// Tier 2B: Dynamic nested camera-centered `VoxelGI` clipmaps for fully destructible worlds.
    Tier2VoxelGiModeB,
    /// Tier 3: Experimental hardware ray-traced Solari GI (**disabled by default**).
    Tier3SolariExperimental,
}

/// Active GI ladder configuration controlling default safety gates.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct GiLadderConfig {
    /// Requested user GI preset.
    pub requested_tier: GiTier,
    /// Explicit experimental opt-in required to enable Tier 3 Solari hardware RT.
    pub allow_experimental_solari: bool,
}

impl GiLadderConfig {
    /// Resolves the active GI tier, downgrading `Tier3SolariExperimental` to
    /// [`GiTier::Tier2VoxelGiModeB`] unless `allow_experimental_solari` is explicitly enabled.
    pub const fn resolve_effective_tier(&self) -> GiTier {
        match self.requested_tier {
            GiTier::Tier3SolariExperimental if !self.allow_experimental_solari => {
                GiTier::Tier2VoxelGiModeB
            }
            other => other,
        }
    }
}
