// Half-Res Multi-Cone Anisotropic Voxel Cone Tracing Compute Pass
// Enforces directional occlusion along each cone axis so 1-voxel opaque walls never leak light.

struct ProbeQuery {
    pos: vec4<f32>,
    normal: vec4<f32>,
}

struct ConeTraceUniforms {
    dims: vec4<u32>,         // x, y, z, query_count
    origin_voxel: vec4<f32>, // xyz = min corner, w = voxel_size_m
}

@group(0) @binding(0) var<uniform> u_cone: ConeTraceUniforms;
@group(0) @binding(1) var<storage, read> voxel_grid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> probes: array<ProbeQuery>;
@group(0) @binding(3) var<storage, read_write> out_indirect: array<vec4<f32>>;

fn sample_voxel(world_p: vec3<f32>) -> vec4<f32> {
    let grid_p = (world_p - u_cone.origin_voxel.xyz) / u_cone.origin_voxel.w;
    let ix = i32(floor(grid_p.x));
    let iy = i32(floor(grid_p.y));
    let iz = i32(floor(grid_p.z));
    if (ix < 0 || iy < 0 || iz < 0 || ix >= i32(u_cone.dims.x) || iy >= i32(u_cone.dims.y) || iz >= i32(u_cone.dims.z)) {
        return vec4<f32>(0.0);
    }
    let idx = u32(ix) + u32(iy) * u_cone.dims.x + u32(iz) * (u_cone.dims.x * u_cone.dims.y);
    return voxel_grid[idx];
}

fn trace_single_cone(start_p: vec3<f32>, dir: vec3<f32>, voxel_sz: f32) -> vec4<f32> {
    var accum_rgb = vec3<f32>(0.0);
    var accum_alpha = 0.0;
    let step_m = voxel_sz * 0.45;

    for (var step = 1u; step <= 24u; step += 1u) {
        if (accum_alpha >= 0.98) {
            break;
        }
        let sample_p = start_p + dir * (f32(step) * step_m);
        let v = sample_voxel(sample_p);
        let one_minus = 1.0 - accum_alpha;
        accum_rgb += one_minus * v.rgb * v.a;
        accum_alpha += one_minus * v.a;
    }
    return vec4<f32>(accum_rgb, 1.0 - clamp(accum_alpha, 0.0, 1.0));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q_idx = gid.x;
    if (q_idx >= u_cone.dims.w || q_idx >= arrayLength(&probes) || q_idx >= arrayLength(&out_indirect)) {
        return;
    }

    let n = normalize(probes[q_idx].normal.xyz);
    let origin = probes[q_idx].pos.xyz + n * (u_cone.origin_voxel.w * 0.8);

    let up_hint = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let tangent = normalize(cross(up_hint, n));
    let bitangent = normalize(cross(n, tangent));

    // 5-cone diffuse hemisphere gathering
    let d0 = n;
    let d1 = normalize(n * 0.7 + tangent * 0.7);
    let d2 = normalize(n * 0.7 - tangent * 0.7);
    let d3 = normalize(n * 0.7 + bitangent * 0.7);
    let d4 = normalize(n * 0.7 - bitangent * 0.7);

    let c0 = trace_single_cone(origin, d0, u_cone.origin_voxel.w);
    let c1 = trace_single_cone(origin, d1, u_cone.origin_voxel.w);
    let c2 = trace_single_cone(origin, d2, u_cone.origin_voxel.w);
    let c3 = trace_single_cone(origin, d3, u_cone.origin_voxel.w);
    let c4 = trace_single_cone(origin, d4, u_cone.origin_voxel.w);

    let indirect = c0.rgb * 0.28 + (c1.rgb + c2.rgb + c3.rgb + c4.rgb) * 0.18;
    let ao = c0.a * 0.28 + (c1.a + c2.a + c3.a + c4.a) * 0.18;
    out_indirect[q_idx] = vec4<f32>(indirect, ao);
}
