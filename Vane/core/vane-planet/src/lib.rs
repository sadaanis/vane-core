//! Procedural 6-face Cube-Sphere Quadtree LOD planets (`vane-planet`), deterministic GPU/CPU
//! terrain evaluation, on-demand 4 km `oxijolt` physics patches, and radial planetary gravity.

pub mod cubesphere;
pub mod galaxy;
pub mod gravity;
pub mod orbital;
pub mod physics_patch;
pub mod quadtree_compute;

use thiserror::Error;

pub use cubesphere::{
    CubeFace, PlanetBiome, PlanetTerrainSpec, PlanetVertex, PropInstanceData, QuadNode,
    QuadtreeLodConfig, eval_planet_vertex, eval_surface_height_m, face_uv_to_dir,
    gradient_noise_3d, hash3_u32, scatter_patch_props, select_lod_patches,
};
pub use galaxy::{
    CAMPAIGN_ANCHOR_COUNT, CampaignAnchorId, GalaxyBodyArchetype, GalaxyBodyBlueprint, GalaxyCoord,
    GalaxySystemBlueprint, SpectralClass, generate_galaxy_system, system_seed_for_index,
};
pub use gravity::{PlanetEnvironmentSample, PlanetGravityWell};
pub use orbital::{
    AU_METERS, EARTH_MASS_KG, OrbitalElements, OrbitalState, SOLAR_GM_KM3_S2, SOLAR_MASS_KG,
    SPEED_OF_LIGHT_MPS, compute_hill_soi_m, evaluate_keplerian_orbit, planetary_surface_frame_quat,
};
pub use physics_patch::{
    PHYSICS_PATCH_ACTIVATION_ALT_M, PHYSICS_PATCH_SIZE_M, PatchKey, PhysicsPatchConfig,
    PlanetaryPhysicsPatchStreamer, build_tangent_patch_mesh,
};
pub use quadtree_compute::{
    CUBESPHERE_LOD_WGSL, CubesphereComputeEvaluator, validate_planet_compute_shader,
};

/// Errors returned by `vane-planet` terrain synthesis, GPU compute, or physics patch streaming.
#[derive(Debug, Error)]
pub enum PlanetError {
    /// `vane-shader-guard` rejected the WGSL compute shader.
    #[error("planet compute shader validation error: {0}")]
    ShaderGuard(String),
    /// `wgpu` headless compute device/pipeline/readback failure.
    #[error("planet gpu compute error: {0}")]
    GpuCompute(String),
    /// Underlying `vane-physics` / `oxijolt` failure while streaming terrain patches.
    #[error("planet physics patch error: {0}")]
    Physics(#[from] vane_physics::PhysicsError),
}
