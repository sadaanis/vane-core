// Mode A Static Voxel Brick Light Injection Compute Pass
// Zero geometry shaders; statically bounded for `vane-shader-guard`.

struct InjectLightUniforms {
    dims: vec4<u32>,         // x, y, z, total_voxels
    origin_voxel: vec4<f32>, // xyz = origin, w = voxel_size_m
    light_dir: vec4<f32>,    // xyz = direction toward sun, w = intensity
    light_rgb: vec4<f32>,    // rgb = linear HDR color, w = ambient_floor
}

@group(0) @binding(0) var<uniform> u_inj: InjectLightUniforms;
@group(0) @binding(1) var<storage, read> albedo_opacity: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> emissive: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> radiance_out: array<vec4<f32>>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_inj.dims.x || gid.y >= u_inj.dims.y || gid.z >= u_inj.dims.z) {
        return;
    }
    let idx = gid.x + gid.y * u_inj.dims.x + gid.z * (u_inj.dims.x * u_inj.dims.y);
    if (idx >= u_inj.dims.w || idx >= arrayLength(&albedo_opacity) || idx >= arrayLength(&radiance_out)) {
        return;
    }

    let ao = albedo_opacity[idx];
    let emit = emissive[idx].rgb;
    if (ao.a <= 0.001) {
        radiance_out[idx] = vec4<f32>(emit, 0.0);
        return;
    }

    // Coarse voxel shadow ray toward dominant directional light (max 12 bounded steps)
    let start_pos = vec3<f32>(f32(gid.x), f32(gid.y), f32(gid.z)) + vec3<f32>(0.5);
    let step_dir = normalize(u_inj.light_dir.xyz);
    var lit = 1.0;

    for (var s = 1u; s < 13u; s += 1u) {
        let sp = start_pos + step_dir * f32(s);
        let ix = i32(floor(sp.x));
        let iy = i32(floor(sp.y));
        let iz = i32(floor(sp.z));
        if (ix < 0 || iy < 0 || iz < 0 || ix >= i32(u_inj.dims.x) || iy >= i32(u_inj.dims.y) || iz >= i32(u_inj.dims.z)) {
            break;
        }
        let s_idx = u32(ix) + u32(iy) * u_inj.dims.x + u32(iz) * (u_inj.dims.x * u_inj.dims.y);
        if (albedo_opacity[s_idx].a > 0.5) {
            lit = 0.0;
            break;
        }
    }

    let direct = ao.rgb * u_inj.light_rgb.rgb * (u_inj.light_dir.w * lit + u_inj.light_rgb.w);
    radiance_out[idx] = vec4<f32>(direct + emit, ao.a);
}
