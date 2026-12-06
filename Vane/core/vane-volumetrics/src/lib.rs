//! Planetary atmospheres, Bevy `#26670` volumetric fog energy-conservation patch, temporal
//! raymarched clouds (`vane-clouds`), and HDR froxel blackbody fire/smoke carving
//! (`vane-local-volumes`).

pub mod atmosphere_bind;
pub mod clouds;
pub mod fog_patch_26670;
pub mod local_volumes;

use bevy::prelude::*;
use thiserror::Error;

pub use atmosphere_bind::{ActiveAtmosphereBinding, PlanetaryAtmosphereParams};
pub use clouds::{
    CLOUDS_RAYMARCH_WGSL, CloudRaymarchResult, CloudTopology, GpuCloudsRaymarcher,
    VaneCloudsConfig, validate_clouds_shader,
};
pub use fog_patch_26670::{
    FogPatch26670Status, UPSTREAM_BUG_26670_LINE, VOLUMETRIC_FOG_PATCH_26670_WGSL,
    VolumetricFogPatch26670Plugin, integrate_volumetric_fog_patched,
    integrate_volumetric_fog_upstream_buggy, validate_fog_patch_shader,
};
pub use local_volumes::{
    FROXEL_SMOKE_FIRE_WGSL, LocalFroxelGrid, blackbody_kelvin_to_hdr_rgb, validate_froxel_shader,
};

/// Errors produced by `vane-volumetrics` shader checks or GPU cloud evaluation.
#[derive(Debug, Error)]
pub enum VolumetricsError {
    /// WGSL shader failed `vane-shader-guard` validation.
    #[error("shader guard error: {0}")]
    ShaderGuard(String),
    /// Headless `wgpu 30.0.2` adapter/device/readback error.
    #[error("gpu volumetrics error: {0}")]
    Gpu(String),
}

/// Composite Bevy plugin registering atmosphere bindings, patched `#26670` fog, clouds config, and
/// interactive froxel simulation.
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneVolumetricsPlugin;

impl Plugin for VaneVolumetricsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ActiveAtmosphereBinding>()
            .init_resource::<VaneCloudsConfig>()
            .init_resource::<LocalFroxelGrid>()
            .add_plugins(VolumetricFogPatch26670Plugin)
            .add_systems(Update, step_local_froxels_system);
    }
}

fn step_local_froxels_system(time: Res<Time>, mut grid: ResMut<LocalFroxelGrid>) {
    grid.step(time.delta_secs());
}
