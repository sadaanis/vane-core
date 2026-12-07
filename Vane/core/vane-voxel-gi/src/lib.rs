//! 100% Geometry-Shader-Free WGSL Compute `VoxelGI` for Project Vane:
//! - Mode A (`mode_a_bricks` + `aniso_mips`): Pre-voxelized static 3D brick blobs + real-time
//!   direct light injection + 6-direction anisotropic mips.
//! - Mode B (`mode_b_clipmap` + `cone_trace`): Dynamic `array<atomic<u32>>` clipmaps +
//!   half-res multi-cone tracing + bilateral temporal upsampling.

pub mod aniso_mips;
pub mod cone_trace;
pub mod mode_a_bricks;
pub mod mode_b_clipmap;

use std::sync::mpsc;

use bevy::prelude::*;
use bytemuck::Pod;
use thiserror::Error;
use vane_render::{GiLadderConfig, GiTier};
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};

pub use aniso_mips::{ANISO_MIP_WGSL, AnisoFace, AnisoMipLevel, build_aniso_mip_from_base};
pub use cone_trace::{
    BILATERAL_UPSAMPLE_WGSL, CONE_TRACE_WGSL, ConeProbeQuery, GpuVoxelConeTracer,
};
pub use mode_a_bricks::{INJECT_LIGHTS_WGSL, StaticVoxelBrickBlob};
pub use mode_b_clipmap::{
    GpuAtomicVoxelizer, VOXELIZE_ATOMIC_WGSL, VoxelClipmapCascade, VoxelPrimitive,
};

/// Errors raised by `vane-voxel-gi` voxelization, shader validation, or GPU cone tracing.
#[derive(Debug, Error)]
pub enum VoxelGiError {
    /// Invalid voxel grid dimensions, voxel size, or buffer count mismatch.
    #[error("invalid voxel grid dimensions: {0}")]
    InvalidDimensions(String),
    /// WGSL compute shader failed `vane-shader-guard` validation.
    #[error("voxel-gi shader guard violation: {0}")]
    ShaderGuard(String),
    /// `wgpu` adapter creation, dispatch, or staging buffer readback failure.
    #[error("voxel-gi GPU error: {0}")]
    Gpu(String),
}

/// Validates all 5 `vane-voxel-gi` compute WGSL shaders against `vane-shader-guard`
/// (`inject_lights.wgsl`, `voxelize_atomic.wgsl`, `aniso_mip.wgsl`, `cone_trace.wgsl`,
/// `bilateral_upsample.wgsl`).
///
/// # Errors
/// Returns [`VoxelGiError::ShaderGuard`] if any shader exceeds loop bounds or fails `naga` parse.
pub fn validate_voxel_gi_shaders() -> Result<(), VoxelGiError> {
    let shaders = [
        ("inject_lights.wgsl", INJECT_LIGHTS_WGSL),
        ("voxelize_atomic.wgsl", VOXELIZE_ATOMIC_WGSL),
        ("aniso_mip.wgsl", ANISO_MIP_WGSL),
        ("cone_trace.wgsl", CONE_TRACE_WGSL),
        ("bilateral_upsample.wgsl", BILATERAL_UPSAMPLE_WGSL),
    ];
    for (name, src) in shaders {
        validate_untrusted_shader(src, ShaderSourceKind::Wgsl)
            .map_err(|err| VoxelGiError::ShaderGuard(format!("{name}: {err}")))?;
    }
    Ok(())
}

/// Runtime telemetry tracking the active Tier 2 `VoxelGI` execution mode (`ModeA` vs `ModeB`).
#[derive(Resource, Debug, Clone, PartialEq, Eq)]
pub struct VoxelGiRuntimeState {
    /// Active effective `GiTier` resolved from `vane_render::GiLadderConfig`.
    pub active_tier: GiTier,
    /// Number of nested dynamic Mode B clipmap cascades configured (`>= 1`).
    pub clipmap_cascades: u32,
}

impl Default for VoxelGiRuntimeState {
    fn default() -> Self {
        Self {
            active_tier: GiTier::Tier2VoxelGiModeA,
            clipmap_cascades: 3,
        }
    }
}

fn sync_voxel_gi_tier_system(
    ladder: Option<Res<GiLadderConfig>>,
    mut state: ResMut<VoxelGiRuntimeState>,
) {
    if let Some(cfg) = ladder {
        state.active_tier = cfg.resolve_effective_tier();
    }
}

/// Plugin registering [`VoxelGiRuntimeState`] and validating geometry-shader-free compute shaders.
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneVoxelGiPlugin;

impl Plugin for VaneVoxelGiPlugin {
    fn build(&self, app: &mut App) {
        if let Err(err) = validate_voxel_gi_shaders() {
            tracing::error!("vane-voxel-gi WGSL shader guard check failed: {err}");
        }
        app.init_resource::<VoxelGiRuntimeState>()
            .add_systems(Update, sync_voxel_gi_tier_system);
    }
}

pub(crate) fn create_headless_device() -> Result<(wgpu::Device, wgpu::Queue, String), VoxelGiError>
{
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|err| VoxelGiError::Gpu(err.to_string()))?;

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = rt
        .block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|err| VoxelGiError::Gpu(format!("no GPU adapter for voxel-gi: {err}")))?;
    let adapter_name = adapter.get_info().name;

    let (device, queue) = rt
        .block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vane_voxel_gi_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|err| VoxelGiError::Gpu(format!("request_device failed: {err}")))?;

    Ok((device, queue, adapter_name))
}

pub(crate) fn readback_storage_buffer<T: Pod>(
    device: &wgpu::Device,
    staging_buf: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<T>, VoxelGiError> {
    let slice = staging_buf.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|err| VoxelGiError::Gpu(format!("device poll failed: {err}")))?;
    rx.recv()
        .map_err(|err| VoxelGiError::Gpu(format!("map channel failed: {err}")))?
        .map_err(|err| VoxelGiError::Gpu(format!("buffer map failed: {err}")))?;

    let view = slice
        .get_mapped_range()
        .map_err(|err| VoxelGiError::Gpu(format!("get_mapped_range failed: {err}")))?;
    let values: Vec<T> = bytemuck::cast_slice(&view)
        .iter()
        .take(count)
        .copied()
        .collect();
    drop(view);
    staging_buf.unmap();
    Ok(values)
}
