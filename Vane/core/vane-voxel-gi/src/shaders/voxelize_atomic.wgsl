// Mode B Geometry-Shader-Free Atomic Compute Voxelizer (`array<atomic<u32>>`)
// Atomically scatters scene primitive radiance/opacity into flat 3D buffer (no GS required).

struct VoxelPrimitive {
    center_radius: vec4<f32>, // xyz = center, w = radius_m (negative = box-like)
    radiance_opacity: vec4<f32>, // rgb = linear radiance/albedo, w = opacity [0, 1]
}

struct VoxelizeUniforms {
    dims: vec4<u32>,         // x, y, z, prim_count
    origin_voxel: vec4<f32>, // xyz = clipmap min corner, w = voxel_size_m
}

@group(0) @binding(0) var<uniform> u_vox: VoxelizeUniforms;
@group(0) @binding(1) var<storage, read> primitives: array<VoxelPrimitive>;
@group(0) @binding(2) var<storage, read_write> atomic_grid: array<atomic<u32>>;

fn pack_rgba8(c: vec4<f32>) -> u32 {
    let q = clamp(c, vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0;
    return u32(q.r) | (u32(q.g) << 8u) | (u32(q.b) << 16u) | (u32(q.a) << 24u);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_vox.dims.x || gid.y >= u_vox.dims.y || gid.z >= u_vox.dims.z) {
        return;
    }
    let idx = gid.x + gid.y * u_vox.dims.x + gid.z * (u_vox.dims.x * u_vox.dims.y);
    if (idx >= arrayLength(&atomic_grid)) {
        return;
    }

    let world_p = u_vox.origin_voxel.xyz + (vec3<f32>(gid) + vec3<f32>(0.5)) * u_vox.origin_voxel.w;
    var best_rad = vec4<f32>(0.0);
    let max_prims = min(u_vox.dims.w, 64u);

    // Constant-bounded loop (max 64 primitives) accepted by `vane-shader-guard`
    for (var i = 0u; i < 64u; i += 1u) {
        if (i >= max_prims) {
            break;
        }
        let prim = primitives[i];
        let rad_abs = abs(prim.center_radius.w);
        let dist = distance(world_p, prim.center_radius.xyz);
        if (dist <= rad_abs) {
            best_rad = max(best_rad, prim.radiance_opacity);
        }
    }

    if (best_rad.a > 0.001) {
        let packed = pack_rgba8(best_rad);
        atomicMax(&atomic_grid[idx], packed);
    }
}
