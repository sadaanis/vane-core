//! Project Vane Tier 1 (`meshopt-pure` LOD0–LOD4 + octahedral impostors + HLOD) and Tier 2
//! Virtualized Meshlet DAG (`64v/124t` + GPU frustum/normal-cone/Hi-Z culling) (`vane-lod`).

pub mod hlod;
pub mod impostor;
pub mod lod_chain;
pub mod mesh_pipeline;
pub mod meshlet_dag;

pub use hlod::{HlodCellProxy, HlodPropInstance, build_cell_hlod_proxy};
pub use impostor::{
    OctahedralImpostorAtlas, OctahedralImpostorConfig, bake_octahedral_impostor, octahedral_decode,
    octahedral_encode,
};
pub use lod_chain::{
    DEFAULT_LOD_DISTANCES_M, DEFAULT_LOD_RATIOS, GeneratedLodChain, GeneratedLodLevel,
    LodChainConfig, LodError, LodMeshData, generate_lod_chain, visibility_range_for_lod,
};
pub use mesh_pipeline::{
    FrustumPlanes, HiZBuffer, MESHLET_MESH_WGSL, MESHLET_TASK_WGSL, MeshRenderTier,
    MeshShaderCapabilities, MeshletCullOutcome, dispatch_gpu_meshlet_culling,
    evaluate_meshlet_culling, select_mesh_render_tier, validate_meshlet_shaders,
};
pub use meshlet_dag::{
    MESHLET_GROUP_TARGET_CLUSTERS, MESHLET_MAX_TRIANGLES, MESHLET_MAX_VERTICES, MeshletDag,
    MeshletGroup, MeshletNode, build_meshlet_dag,
};
