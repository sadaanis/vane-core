//! Phase 16 Exit-Gate Integration Tests for Studio-only `vane-gi-baker`.

use glam::{Vec3, Vec3A};
use ktx2::Reader;
use vane_gi_baker::{
    BakeOccluderSphere, SceneCwbvh, bake_irradiance_volume, bake_reflection_probe,
    bake_scene_lightmap_e2e, emit_lightmap_ktx2_cas, import_external_ktx2_blob,
    pack_lightmap_uv_atlas, pack_rgb9e5, unpack_rgb9e5, validate_gi_baker_shaders,
};

#[test]
fn exit_gate_16_1_shader_guard_tier1_probes_rgb9e5_and_ktx2_import() {
    validate_gi_baker_shaders().expect("lightmap_pathtrace.wgsl must pass vane-shader-guard");

    // Verify RGB9E5 HDR round-trip across wide dynamic range [0.05 .. 48.0].
    for sample in [[0.05_f32, 0.12, 0.25], [1.0, 0.85, 0.72], [12.5, 48.0, 4.2]] {
        let packed = pack_rgb9e5(sample);
        let decoded = unpack_rgb9e5(packed);
        for c in 0..3 {
            let rel_err = (decoded[c] - sample[c]).abs() / sample[c].max(1e-4);
            assert!(
                rel_err < 0.02,
                "RGB9E5 relative error {rel_err} too high for {sample:?}"
            );
        }
    }

    // Tier 1 6-face Reflection Probe + 3D IrradianceVolume.
    let probe = bake_reflection_probe(
        Vec3::new(0.0, 2.0, 0.0),
        16,
        Vec3::new(0.4, 0.9, 0.3),
        Vec3::new(4.0, 3.6, 3.0),
        Vec3::new(0.25, 0.55, 0.95),
        Vec3::new(0.18, 0.14, 0.10),
    );
    assert_eq!(probe.faces_rgba.len(), 6);
    assert_eq!(probe.faces_rgba[0].len(), 16 * 16);

    let vol = bake_irradiance_volume(
        [4, 4, 4],
        Vec3::ZERO,
        2.0,
        Vec3::new(2.0, 1.9, 1.7),
        Vec3::new(0.4, 0.6, 0.9),
        Vec3::new(0.15, 0.12, 0.10),
    )
    .expect("3D IrradianceVolume bakes cleanly");
    assert_eq!(vol.rgb9e5_texels.len(), 64);

    // Emit valid KTX2 and re-import through external Blender/Unity KTX2 importer.
    let ktx = emit_lightmap_ktx2_cas(8, 8, &vec![[0.5, 0.6, 0.7, 1.0]; 64]).expect("emit KTX2 CAS");
    let imported = import_external_ktx2_blob(&ktx.bytes).expect("import external KTX2 blob");
    assert_eq!(imported.width, 8);
    assert_eq!(imported.height, 8);
    assert_eq!(imported.cas_hash, ktx.cas_hash);
}

#[test]
fn exit_gate_16_2_uvunwrap_atlas_and_obvhs_cwbvh_build() {
    // Ground floor + angled reflector wall
    let positions = [
        [-4.0, 0.0, -4.0],
        [4.0, 0.0, -4.0],
        [4.0, 0.0, 4.0],
        [-4.0, 0.0, 4.0],
        [-4.0, 0.0, 4.0],
        [4.0, 0.0, 4.0],
        [4.0, 4.0, 4.0],
        [-4.0, 4.0, 4.0],
    ];
    let normals = [
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
        [0.0, 0.0, -1.0],
    ];
    let albedos = [[0.75_f32, 0.72, 0.68]; 8];
    let indices = [0_u32, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];

    let atlas = pack_lightmap_uv_atlas(&positions, &normals, &albedos, &indices, 64, 2)
        .expect("uvunwrap lightmap atlas succeeds");
    assert_eq!(atlas.indices.len(), indices.len());
    for uv in &atlas.texcoord_1 {
        assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
    }

    let cwbvh = SceneCwbvh::build_from_mesh(&positions, &indices);
    assert_ne!(cwbvh.bvh.nodes.len(), 0);
    let hit = cwbvh.cast_ray(Vec3A::new(0.0, 5.0, 0.0), Vec3A::NEG_Y);
    assert!(hit.is_some(), "CWBVH downward ray must intersect floor");
}

#[test]
fn exit_gate_16_3_gpu_pathtrace_oidn_denoise_seam_dilate_and_cas() {
    let positions = [
        [-4.0, 0.0, -4.0],
        [4.0, 0.0, -4.0],
        [4.0, 0.0, 4.0],
        [-4.0, 0.0, 4.0],
    ];
    let normals = [[0.0, 1.0, 0.0]; 4];
    let albedos = [[0.8, 0.8, 0.8]; 4];
    let indices = [0_u32, 1, 2, 0, 2, 3];

    let occluder = [BakeOccluderSphere {
        center_radius: [0.0, 2.0, 0.0, 1.4],
        albedo: [0.3, 0.3, 0.3, 0.0],
    }];

    let baked = bake_scene_lightmap_e2e(
        &positions,
        &normals,
        &albedos,
        &indices,
        64,
        &occluder,
        Vec3::new(0.2, 0.95, 0.2),
    )
    .expect("End-to-end GPU path trace + OIDN 2.5.1 + seam dilate + KTX2 CAS must succeed");

    assert_ne!(baked.adapter_name, "");

    // Verify all texels are finite and active chart texels are > 0.
    let active_count = baked
        .raw_beauty_rgba
        .iter()
        .filter(|px| px[3] > 0.5)
        .count();
    assert!(
        active_count > 100,
        "active lightmap texels must be populated"
    );
    for px in &baked.denoised_rgba {
        assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
    }

    // Verify high-frequency Monte Carlo spatial noise variance drops after OIDN filtering!
    let raw_laplacian = high_freq_energy(&baked.raw_beauty_rgba, baked.atlas_mesh.atlas_width);
    let oidn_laplacian = high_freq_energy(&baked.denoised_rgba, baked.atlas_mesh.atlas_width);
    assert!(
        oidn_laplacian <= raw_laplacian,
        "Intel OIDN 2.5.1 must smooth noisy path-trace signal (oidn={oidn_laplacian:.5} vs raw={raw_laplacian:.5})"
    );

    // Verify seam dilation filled gutter neighbors from chart edges and emitted valid KTX2.
    let post_dilate_active = baked.dilated_rgba.iter().filter(|px| px[3] > 0.5).count();
    assert!(post_dilate_active >= active_count);
    let reader = Reader::new(&baked.ktx2_cas.bytes).expect("emitted lightmap must parse as KTX2");
    assert_eq!(reader.header().pixel_width, baked.atlas_mesh.atlas_width);
}

fn high_freq_energy(buf: &[[f32; 4]], width: u32) -> f64 {
    let w = width as usize;
    let h = buf.len() / w.max(1);
    let mut energy = 0.0_f64;
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            if buf[i][3] > 0.5 && buf[i - 1][3] > 0.5 && buf[i + 1][3] > 0.5 {
                let diff = (f64::from(buf[i][0])
                    - f64::midpoint(f64::from(buf[i - 1][0]), f64::from(buf[i + 1][0])))
                .abs();
                energy += diff;
            }
        }
    }
    energy
}
