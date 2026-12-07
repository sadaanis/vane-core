//! Studio-Only Native Offline GI Baker (`vane-gi-baker`):
//! - **Tier 1**: 6-face Reflection Probe cubemap baking, 3D `RGB9E5` `IrradianceVolume` baking,
//!   and external Blender/Unity `.ktx2` asset ingestion.
//! - **Tier 2**: `uvunwrap 0.3.0` `TEXCOORD_1` atlas packing, `obvhs 0.4.0` 8-wide `CWBVH`,
//!   hardware-agnostic WGSL compute hemisphere path tracer (`wgpu 30.0.2`), Intel `oidn 2.5.1`
//!   HDR + albedo/normal AOV denoising, seam dilation, and `.ktx2` BLAKE3 CAS emission.
//!
//! Strictly compiled ONLY into `Linux/Vane VANTAGE` and `Windows/Vane VANTAGE`, zero leakage into
//! client or dedicated server binaries.

pub mod cwbvh;
pub mod denoise_oidn;
pub mod irradiance_grid;
pub mod path_tracer;
pub mod probe_baker;
pub mod seam_dilate;
pub mod uv_atlas;

use glam::Vec3;
use thiserror::Error;
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};

pub use cwbvh::SceneCwbvh;
pub use denoise_oidn::denoise_hdr_lightmap_with_aov;
pub use irradiance_grid::{
    BakedIrradianceVolume, bake_irradiance_volume, pack_rgb9e5, unpack_rgb9e5,
};
pub use path_tracer::{
    BakeInputBuffers, BakeOccluderSphere, GpuLightmapPathTracer, LightmapTexelInput,
    PathTracedBakeOutput, rasterize_atlas_texels,
};
pub use probe_baker::{
    BakedReflectionProbe, ExternalKtx2Asset, bake_reflection_probe, import_external_ktx2_blob,
};
pub use seam_dilate::{EmittedLightmapCas, dilate_lightmap_seams, emit_lightmap_ktx2_cas};
pub use uv_atlas::{LightmapAtlasMesh, pack_lightmap_uv_atlas};

/// Embedded WGSL compute shader for hardware-agnostic hemisphere lightmap path tracing.
pub const LIGHTMAP_PATHTRACE_WGSL: &str = include_str!("shaders/lightmap_pathtrace.wgsl");

/// Errors raised by `vane-gi-baker` atlas unwrapping, path tracing, OIDN denoising, or KTX2 emission.
#[derive(Debug, Error)]
pub enum GiBakerError {
    /// Invalid geometry, UV atlas dimensions, or KTX2 container bytes.
    #[error("invalid baker input: {0}")]
    InvalidInput(String),
    /// Compute shader failed `vane-shader-guard` validation.
    #[error("gi-baker shader guard violation: {0}")]
    ShaderGuard(String),
    /// `wgpu` compute dispatch or buffer readback error.
    #[error("gi-baker GPU error: {0}")]
    Gpu(String),
    /// Intel `OpenImageDenoise` filter failure.
    #[error("OpenImageDenoise error: {0}")]
    Oidn(String),
}

/// Validates `shaders/lightmap_pathtrace.wgsl` against `vane-shader-guard`.
///
/// # Errors
/// Returns [`GiBakerError::ShaderGuard`] if validation fails.
pub fn validate_gi_baker_shaders() -> Result<(), GiBakerError> {
    let _report = validate_untrusted_shader(LIGHTMAP_PATHTRACE_WGSL, ShaderSourceKind::Wgsl)
        .map_err(|err| GiBakerError::ShaderGuard(format!("lightmap_pathtrace.wgsl: {err}")))?;
    Ok(())
}

/// Output summary produced by an end-to-end [`bake_scene_lightmap_e2e`] bake run.
#[derive(Debug, Clone)]
pub struct EndToEndLightmapBake {
    /// Atlas mesh containing non-overlapping `TEXCOORD_1`.
    pub atlas_mesh: LightmapAtlasMesh,
    /// Active GPU adapter executing `lightmap_pathtrace.wgsl`.
    pub adapter_name: String,
    /// Raw noisy Monte Carlo HDR beauty buffer (`alpha = 0.0` in gutters).
    pub raw_beauty_rgba: Vec<[f32; 4]>,
    /// Intel `OpenImageDenoise 2.5.1` denoised HDR beauty buffer prior to seam dilation.
    pub denoised_rgba: Vec<[f32; 4]>,
    /// Seam-dilated final HDR buffer (`gutters filled from chart borders`).
    pub dilated_rgba: Vec<[f32; 4]>,
    /// Packaged KTX2 artifact + `blake3` CAS digest.
    pub ktx2_cas: EmittedLightmapCas,
}

/// Executes the complete Tier 2 lightmap pipeline:
/// `uvunwrap` `TEXCOORD_1` -> rasterize texels & AOVs -> WGSL compute path trace (`wgpu`) ->
/// Intel `oidn 2.5.1` denoise -> seam dilation -> KTX2 CAS emission.
///
/// # Errors
/// Returns [`GiBakerError`] if any stage fails.
pub fn bake_scene_lightmap_e2e(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    albedos: &[[f32; 3]],
    indices: &[u32],
    resolution: u32,
    occluders: &[BakeOccluderSphere],
    sun_dir: Vec3,
) -> Result<EndToEndLightmapBake, GiBakerError> {
    let atlas_mesh = pack_lightmap_uv_atlas(positions, normals, albedos, indices, resolution, 2)?;
    let inputs = rasterize_atlas_texels(&atlas_mesh);
    let gpu_tracer = GpuLightmapPathTracer::new_headless()?;
    let trace_out = gpu_tracer.trace_lightmap(
        &inputs,
        occluders,
        sun_dir,
        Vec3::new(2.2, 2.0, 1.8),
        1.8,
        0.9,
        1,
    )?;

    let denoised_rgba = denoise_hdr_lightmap_with_aov(
        trace_out.width,
        trace_out.height,
        &trace_out.beauty_rgba,
        &inputs.albedo_aov,
        &inputs.normal_aov,
    )?;
    let dilated_rgba = dilate_lightmap_seams(trace_out.width, trace_out.height, &denoised_rgba, 2);
    let ktx2_cas = emit_lightmap_ktx2_cas(trace_out.width, trace_out.height, &dilated_rgba)?;

    Ok(EndToEndLightmapBake {
        atlas_mesh,
        adapter_name: trace_out.adapter_name,
        raw_beauty_rgba: trace_out.beauty_rgba,
        denoised_rgba,
        dilated_rgba,
        ktx2_cas,
    })
}
