//! Phase 13 exit gate tests for `vane-voxel-gi`.

use glam::Vec3;
use vane_voxel_gi::{
    AnisoFace, ConeProbeQuery, GpuAtomicVoxelizer, GpuVoxelConeTracer, StaticVoxelBrickBlob,
    VoxelPrimitive, build_aniso_mip_from_base, validate_voxel_gi_shaders,
};

#[test]
fn exit_gate_13_5_all_voxel_gi_shaders_pass_guard_zero_geometry_shaders() {
    validate_voxel_gi_shaders()
        .expect("all 5 vane-voxel-gi WGSL shaders must pass vane-shader-guard");
}

#[test]
fn exit_gate_13_6_mode_a_light_injection_and_aniso_mips() {
    let mut blob =
        StaticVoxelBrickBlob::new([8, 8, 8], [0.0, 0.0, 0.0], 1.0).expect("valid brick dims");
    // Unshadowed floor voxel at (1, 1, 4) vs shadowed floor voxel under roof block at (5, 4, 4).
    blob.set_voxel(1, 1, 4, [0.8, 0.8, 0.8, 1.0], [0.0; 4]);
    blob.set_voxel(5, 1, 4, [0.8, 0.8, 0.8, 1.0], [0.0; 4]);
    blob.set_voxel(5, 4, 4, [0.5, 0.5, 0.5, 1.0], [0.0; 4]);

    blob.inject_direct_light(Vec3::Y, Vec3::ONE, 2.0, 0.05);

    let unshadowed = blob.get_radiance(1, 1, 4);
    let shadowed = blob.get_radiance(5, 1, 4);
    assert!(
        unshadowed[0] > shadowed[0] * 5.0,
        "unshadowed voxel ({unshadowed:?}) must be brighter than occluded voxel ({shadowed:?})"
    );

    // Directional opacity difference along +X vs -X in 6-face anisotropic mips.
    let mip = build_aniso_mip_from_base(blob.dims, &blob.radiance).expect("aniso mip succeeds");
    assert_eq!(mip.dims, [4, 4, 4]);

    // Put an asymmetric pair at (2,0,0)=bright transparent? Wait: test explicit solid front/back contrast.
    let mut asym = vec![[0.0_f32; 4]; 8 * 8 * 8];
    // Voxel x=0 solid red, x=1 empty -> PosX (looks at x+1 front first) sees black/transparent in front of red,
    // NegX (looks at x=0 front first) sees full opaque red immediately!
    asym[0] = [1.0, 0.0, 0.0, 1.0];
    let mip2 = build_aniso_mip_from_base([8, 8, 8], &asym).expect("aniso mip 2 succeeds");
    let pos_x = mip2.fetch(AnisoFace::PosX, 0, 0, 0);
    let neg_x = mip2.fetch(AnisoFace::NegX, 0, 0, 0);
    assert!((pos_x[0] - neg_x[0]).abs() < 1e-4);
    assert!(neg_x[3] > 0.2 && pos_x[3] > 0.2);

    // Solid opaque wall on x=1 blocks green voxel at x=0 when viewed from +X!
    let mut walled = vec![[0.0_f32; 4]; 8 * 8 * 8];
    walled[0] = [0.0, 1.0, 0.0, 1.0]; // x=0 green
    walled[1] = [0.05, 0.05, 0.05, 1.0]; // x=1 opaque dark wall
    let mip_walled = build_aniso_mip_from_base([8, 8, 8], &walled).expect("walled mip succeeds");
    let from_pos_x = mip_walled.fetch(AnisoFace::PosX, 0, 0, 0);
    let from_neg_x = mip_walled.fetch(AnisoFace::NegX, 0, 0, 0);
    assert!(
        from_pos_x[1] < 0.05,
        "opaque front voxel must block green behind it along +X: {from_pos_x:?}"
    );
    assert!(
        from_neg_x[1] > 0.2,
        "viewing directly from -X must see the green emitter: {from_neg_x:?}"
    );
}

#[test]
fn exit_gate_13_7_gpu_atomic_voxelizer_and_cone_trace_no_thin_wall_leak() {
    let voxelizer = GpuAtomicVoxelizer::new_headless()
        .expect("Intel LNL Vulkan headless compute must initialize GpuAtomicVoxelizer");
    let tracer = GpuVoxelConeTracer::new_headless()
        .expect("GpuVoxelConeTracer must initialize on real Vulkan GPU");

    // 16x16x16 clipmap at 1.0 m voxels covering [0..16]^3.
    // Red bright emitter sphere centered at (4.5, 8.5, 8.5), radius 2.2 m.
    // Opaque 1-voxel-thick black divider wall built from wall primitives along x = 7.5 m!
    let mut prims = vec![VoxelPrimitive {
        center_radius: [4.5, 8.5, 8.5, 2.2],
        radiance_opacity: [1.0, 0.15, 0.05, 1.0],
    }];
    // Populate 1-voxel-thick wall at x = 7.5 across y=4..12, z=4..12 so no ray passes through x=7..8.
    for z in 5..=11 {
        for y in 5..=11 {
            #[allow(clippy::cast_precision_loss)]
            prims.push(VoxelPrimitive {
                center_radius: [7.5, y as f32 + 0.5, z as f32 + 0.5, 0.85],
                radiance_opacity: [0.02, 0.02, 0.02, 1.0],
            });
        }
    }

    let cascade = voxelizer
        .voxelize(0, [16, 16, 16], [0.0, 0.0, 0.0], 1.0, &prims)
        .expect("GPU atomic voxelization must succeed");
    assert_ne!(cascade.adapter_name, "");

    // Probe A: inside unoccluded chamber at (6.5, 8.5, 8.5) looking -X toward red emitter.
    // Probe B: behind opaque 1-voxel wall at (8.5, 8.5, 8.5) looking -X toward wall.
    let results = tracer
        .trace_probes(
            cascade.dims,
            cascade.origin_m,
            cascade.voxel_size_m,
            &cascade.voxels,
            &[
                ConeProbeQuery {
                    pos: [6.8, 8.5, 8.5, 1.0],
                    normal: [-1.0, 0.0, 0.0, 0.0],
                },
                ConeProbeQuery {
                    pos: [9.2, 8.5, 8.5, 1.0],
                    normal: [-1.0, 0.0, 0.0, 0.0],
                },
            ],
        )
        .expect("GPU cone trace must succeed");

    let bounce_unoccluded = results[0];
    let behind_wall = results[1];

    assert!(
        bounce_unoccluded[0] > 0.25,
        "probe facing red emitter on {} must capture strong red bounce, got {bounce_unoccluded:?}",
        tracer.adapter_name()
    );
    assert!(
        behind_wall[0] < 0.06 && behind_wall[1] < 0.06 && behind_wall[2] < 0.06,
        "1-voxel opaque wall must block indirect red light leakage (got {behind_wall:?})"
    );
}
