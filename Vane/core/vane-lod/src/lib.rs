//! Project Vane Tier 1 Automated LOD0–LOD4, Octahedral Impostors & HLOD Spatial Proxies (`vane-lod`).
//!
//! Powered by pure-Rust `meshopt-pure 1.3.0` (`#![deny(unsafe_code)]`) and Bevy `0.20`
//! [`bevy::camera::visibility::VisibilityRange`].

pub mod hlod;
pub mod impostor;
pub mod lod_chain;

pub use hlod::{HlodCellProxy, HlodPropInstance, build_cell_hlod_proxy};
pub use impostor::{
    OctahedralImpostorAtlas, OctahedralImpostorConfig, bake_octahedral_impostor, octahedral_decode,
    octahedral_encode,
};
pub use lod_chain::{
    DEFAULT_LOD_DISTANCES_M, DEFAULT_LOD_RATIOS, GeneratedLodChain, GeneratedLodLevel,
    LodChainConfig, LodError, LodMeshData, generate_lod_chain, visibility_range_for_lod,
};
