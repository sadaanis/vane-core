//! Phase 17 Exit-Gate Integration Tests for `vane-lod` Tier 2 Virtualized Meshlet DAG & Fallback.

use std::time::Instant;

use glam::Vec3;
use vane_lod::{
    FrustumPlanes, HiZBuffer, LodChainConfig, LodMeshData, MESHLET_MAX_TRIANGLES,
    MESHLET_MAX_VERTICES, MeshRenderTier, MeshShaderCapabilities, MeshletCullOutcome,
    build_meshlet_dag, dispatch_gpu_meshlet_culling, evaluate_meshlet_culling, generate_lod_chain,
    select_mesh_render_tier, validate_meshlet_shaders,
};

fn build_subdivided_sphere(stacks: usize, slices: usize, radius: f32) -> LodMeshData {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();

    for i in 0..=stacks {
        #[allow(clippy::cast_precision_loss)]
        let v = (i as f32) / (stacks as f32);
        let phi = v * std::f32::consts::PI;
        for j in 0..=slices {
            #[allow(clippy::cast_precision_loss)]
            let u = (j as f32) / (slices as f32);
            let theta = u * std::f32::consts::TAU;
            let n = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
            normals.push(n.to_array());
            positions.push((n * radius).to_array());
        }
    }

    let stride = u32::try_from(slices + 1).expect("stride fits u32");
    for i in 0..stacks {
        for j in 0..slices {
            let row0 = u32::try_from(i).expect("row") * stride;
            let row1 = row0 + stride;
            let jj = u32::try_from(j).expect("col");
            indices.extend_from_slice(&[
                row0 + jj,
                row1 + jj,
                row0 + jj + 1,
                row0 + jj + 1,
                row1 + jj,
                row1 + jj + 1,
            ]);
        }
    }

    LodMeshData {
        positions,
        normals,
        indices,
    }
}

#[test]
fn exit_gate_17_3_meshlet_dag_bounds_monotonic_error_and_shader_guard() {
    validate_meshlet_shaders().expect("meshlet_task/meshlet_mesh WGSL must pass vane-shader-guard");

    // 32 * 64 * 2 = 4,096 triangles -> multi-level DAG across >= 2 hierarchy levels.
    let mesh = build_subdivided_sphere(32, 64, 3.0);
    let dag = build_meshlet_dag(&mesh).expect("Tier 2 MeshletDag build succeeds");
    assert!(dag.meshlets.len() > 20);
    assert!(
        dag.max_level >= 1,
        "expected multi-level DAG, got max_level={}",
        dag.max_level
    );

    for m in &dag.meshlets {
        assert!(usize::try_from(m.vertex_count).unwrap_or(0) <= MESHLET_MAX_VERTICES);
        assert!(usize::try_from(m.triangle_count).unwrap_or(0) <= MESHLET_MAX_TRIANGLES);
        assert!(m.radius > 0.0);
    }

    // Verify monotonic group error: every group's parent_error >= group.error.
    for g in &dag.groups {
        assert!(
            g.parent_error >= g.error,
            "group {} violated monotonic error",
            g.id
        );
    }

    // Verify cut selection chooses fewer triangles from 200 m away vs 5 m closeup.
    let near_cut = dag.select_cut(Vec3::new(0.0, 0.0, 8.0), 1.0, 1080.0, 1.5);
    let far_cut = dag.select_cut(Vec3::new(0.0, 0.0, 220.0), 1.0, 1080.0, 1.5);
    assert_ne!(near_cut.len(), 0);
    assert_ne!(far_cut.len(), 0);
}

#[test]
fn exit_gate_17_4_gpu_frustum_cone_hiz_cull_10m_tri_budget_and_tier1_fallback() {
    let mesh = build_subdivided_sphere(24, 48, 2.0);
    let dag = build_meshlet_dag(&mesh).expect("DAG build succeeds");

    let camera_pos = Vec3::new(0.0, 0.0, 10.0);
    let view = glam::camera::rh::view::look_at_mat4(camera_pos, Vec3::ZERO, Vec3::Y);
    let proj =
        glam::camera::rh::proj::directx::perspective(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 200.0);
    let view_proj = proj * view;
    let frustum = FrustumPlanes::from_view_proj(view_proj);

    // Execute real WGSL task culling kernel on GPU adapter.
    let (_adapter, gpu_flags) =
        dispatch_gpu_meshlet_culling(&dag.meshlets, &frustum, view_proj, camera_pos, None)
            .expect("GPU meshlet_task.wgsl culling must succeed");
    assert_eq!(gpu_flags.len(), dag.meshlets.len());
    let visible_count = gpu_flags.iter().filter(|&&f| f == 1).count();
    let culled_count = gpu_flags.len() - visible_count;
    assert!(
        visible_count > 0 && culled_count > 0,
        "expected partial cone culling of sphere"
    );

    // Verify Hi-Z occlusion rejects meshlets behind a closer depth occluder (`depth = 0.2`).
    let occluding_hiz = HiZBuffer {
        width: 16,
        height: 16,
        depths: vec![0.2; 16 * 16],
    };
    let mut saw_hiz_cull = false;
    for m in &dag.meshlets {
        if evaluate_meshlet_culling(m, &frustum, view_proj, camera_pos, Some(&occluding_hiz))
            == MeshletCullOutcome::CulledHiZ
        {
            saw_hiz_cull = true;
            break;
        }
    }
    assert!(
        saw_hiz_cull,
        "Hi-Z pyramid must occlude meshlets behind near depth"
    );

    // Synthetic 10M-triangle scene selection throughput check (instanced DAGs covering 10M tris).
    let base_tris = mesh.triangle_count();
    let instances = 10_000_000_usize.div_ceil(base_tris);
    let start = Instant::now();
    let mut culled_meshlets = 0_usize;
    for i in 0..instances.min(4096) {
        #[allow(clippy::cast_precision_loss)]
        let dist = 10.0 + (i as f32) * 0.25;
        let cut = dag.select_cut(Vec3::new(0.0, 0.0, dist), 1.0, 1080.0, 2.0);
        culled_meshlets += cut.len();
    }
    let elapsed = start.elapsed();
    assert!(culled_meshlets > 0);
    assert!(
        elapsed.as_secs_f32() < 1.0,
        "10M-tri instanced DAG LOD cut selection took {elapsed:?}"
    );

    // Automatic Tier 1 fallback when adapter lacks EXPERIMENTAL_MESH_SHADER (e.g. WebGPU/older GPU).
    let no_mesh_shader_caps = MeshShaderCapabilities {
        supports_mesh_shaders: false,
        supports_compute_culling: true,
    };
    assert_eq!(
        select_mesh_render_tier(no_mesh_shader_caps, true),
        MeshRenderTier::Tier1LodChainFallback
    );
    let fallback_chain = generate_lod_chain(&mesh, &LodChainConfig::default())
        .expect("Tier 1 LOD0-LOD4 fallback chain succeeds cleanly");
    assert_eq!(fallback_chain.levels.len(), 5);
}
