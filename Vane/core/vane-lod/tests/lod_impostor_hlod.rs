//! Tier 1 `vane-lod` verification suite:
//! - Automated `meshopt-pure 1.3.0` LOD0–LOD4 generation bound to Bevy `0.20` `VisibilityRange`
//! - Octahedral billboard impostor encoding/decoding & headless atlas baking
//! - Spatial cell HLOD proxy generation

use glam::{Quat, Vec3};
use vane_lod::{
    HlodPropInstance, LodChainConfig, LodMeshData, OctahedralImpostorConfig,
    bake_octahedral_impostor, build_cell_hlod_proxy, generate_lod_chain, octahedral_decode,
    octahedral_encode,
};

fn build_uv_sphere(lat_steps: u32, lon_steps: u32, radius: f32) -> LodMeshData {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();

    for lat in 0..=lat_steps {
        #[allow(clippy::cast_precision_loss)]
        let theta = std::f32::consts::PI * (lat as f32) / (lat_steps as f32);
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        for lon in 0..=lon_steps {
            #[allow(clippy::cast_precision_loss)]
            let phi = 2.0 * std::f32::consts::PI * (lon as f32) / (lon_steps as f32);
            let n = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin()).normalize_or_zero();
            positions.push((n * radius).to_array());
            normals.push(n.to_array());
        }
    }

    let stride = lon_steps + 1;
    for lat in 0..lat_steps {
        for lon in 0..lon_steps {
            let a = lat * stride + lon;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, b, b + 1, a + 1]);
        }
    }

    LodMeshData {
        positions,
        normals,
        indices,
    }
}

#[test]
fn tier1_lod0_to_lod4_visibility_ranges_impostor_and_hlod_proxy() {
    // 1. Automated LOD0–LOD4 generation via `meshopt-pure 1.3.0`.
    let sphere = build_uv_sphere(32, 32, 4.0);
    assert_eq!(sphere.triangle_count(), 2048);

    let chain =
        generate_lod_chain(&sphere, &LodChainConfig::default()).expect("generate lod chain");
    assert_eq!(chain.levels.len(), 5);
    assert_eq!(chain.levels[0].mesh.triangle_count(), 2048);
    assert!(
        chain.levels[1].mesh.triangle_count() < chain.levels[0].mesh.triangle_count(),
        "LOD1 must simplify below LOD0"
    );
    assert!(
        chain.levels[2].mesh.triangle_count() <= chain.levels[1].mesh.triangle_count(),
        "LOD2 must not exceed LOD1"
    );
    assert!(
        chain.levels[4].mesh.triangle_count() < chain.levels[0].mesh.triangle_count() / 4,
        "LOD4 must aggressively reduce triangles for distant rendering"
    );

    // Verify Bevy 0.20 VisibilityRange progression across LOD0..=LOD4.
    for pair in chain.levels.windows(2) {
        assert!(
            pair[0].visibility_range.end_margin.end < pair[1].visibility_range.end_margin.end,
            "VisibilityRange bands must monotonically expand from LOD0 to LOD4"
        );
    }

    // 2. Octahedral encoding/decoding precision + headless billboard atlas bake.
    for dir in [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
        Vec3::new(0.4, -0.7, 0.58).normalize(),
    ] {
        let uv = octahedral_encode(dir);
        let decoded = octahedral_decode(uv);
        assert!(
            (dir - decoded).length() < 1e-4,
            "octahedral round-trip drifted for {dir:?}: got {decoded:?}"
        );
    }

    let atlas = bake_octahedral_impostor(
        &chain.levels[2].mesh,
        OctahedralImpostorConfig {
            grid_dim: 4,
            tile_pixels: 16,
            ..OctahedralImpostorConfig::default()
        },
    );
    assert_eq!(atlas.atlas_pixels, 64);
    let covered_pixels = atlas
        .albedo_rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[3] == 255)
        .count();
    assert!(
        covered_pixels > 500,
        "baked octahedral impostor must rasterize visible silhouette coverage across tiles, got {covered_pixels}"
    );

    // 3. Spatial cell HLOD proxy collapses 12 static props into 1 simplified draw call.
    let prop_mesh = build_uv_sphere(12, 12, 2.0);
    let instances: Vec<HlodPropInstance<'_>> = (0..12)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let fi = i as f32;
            HlodPropInstance {
                mesh: &prop_mesh,
                translation: Vec3::new(fi * 10.0, 0.0, (fi * 1.7).sin() * 15.0),
                rotation: Quat::from_rotation_y(fi * 0.4),
                scale: Vec3::ONE,
            }
        })
        .collect();

    let hlod = build_cell_hlod_proxy([10, 0, -4], &instances, 400, 350.0, 4000.0)
        .expect("build cell HLOD");
    assert_eq!(hlod.source_instance_count, 12);
    assert_eq!(hlod.source_triangle_count, 12 * prop_mesh.triangle_count());
    assert!(
        hlod.proxy_mesh.triangle_count() < hlod.source_triangle_count / 2,
        "HLOD proxy must drastically reduce merged cell triangle count ({} -> {})",
        hlod.source_triangle_count,
        hlod.proxy_mesh.triangle_count()
    );
    assert!(hlod.visibility_range.end_margin.end >= 4000.0);
}
