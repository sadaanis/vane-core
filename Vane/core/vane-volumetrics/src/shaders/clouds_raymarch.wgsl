// Project Vane Temporal Fly-Through Volumetric Clouds (Planar Slab + Spherical Planet Shell)
// Statically bounded loop counts (24 primary steps x 4 shadow steps) for `vane-shader-guard`.

struct CloudsUniforms {
    width: u32,
    height: u32,
    mode: u32, // 0 = Planar, 1 = SphericalShell
    temporal_frame: u32,
    planet_radius_m: f32,
    altitude_min_m: f32,
    altitude_max_m: f32,
    coverage: f32,
    density_scale: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u_clouds: CloudsUniforms;
@group(0) @binding(1) var<storage, read_write> out_rgba: array<vec4<f32>>;

fn hash3(p_in: vec3<f32>) -> f32 {
    var p = fract(p_in * vec3<f32>(0.1031, 0.1030, 0.0973));
    p += vec3<f32>(dot(p, p.yxz + vec3<f32>(33.33)));
    return fract((p.x + p.y) * p.z);
}

fn value_noise(x: vec3<f32>) -> f32 {
    let i = floor(x);
    let f = fract(x);
    let u = f * f * (vec3<f32>(3.0) - 2.0 * f);

    let n000 = hash3(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash3(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash3(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash3(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash3(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash3(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash3(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash3(i + vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);

    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

fn fbm_cloud(pos: vec3<f32>) -> f32 {
    var sum = 0.0;
    var amp = 0.55;
    var p = pos * 0.0008;
    for (var oct = 0u; oct < 3u; oct += 1u) {
        sum += amp * value_noise(p);
        p *= 2.07;
        amp *= 0.48;
    }
    return sum;
}

fn sample_cloud_density(world_p: vec3<f32>) -> f32 {
    var alt = 0.0;
    if (u_clouds.mode == 0u) {
        alt = world_p.y;
    } else {
        alt = length(world_p) - u_clouds.planet_radius_m;
    }
    let thickness = max(u_clouds.altitude_max_m - u_clouds.altitude_min_m, 100.0);
    let h = clamp((alt - u_clouds.altitude_min_m) / thickness, 0.0, 1.0);
    if (alt < u_clouds.altitude_min_m || alt > u_clouds.altitude_max_m) {
        return 0.0;
    }

    let height_profile = smoothstep(0.0, 0.25, h) * smoothstep(1.0, 0.65, h);
    let base = fbm_cloud(world_p + vec3<f32>(f32(u_clouds.temporal_frame) * 3.5, 0.0, 0.0));
    let shaped = clamp(base * height_profile - (1.0 - u_clouds.coverage), 0.0, 1.0);
    return shaped * u_clouds.density_scale;
}

fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.05);
    return (1.0 - g2) / (12.566371 * pow(denom, 1.5));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_clouds.width || gid.y >= u_clouds.height) {
        return;
    }

    let uv = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(u_clouds.width) * 2.0 - 1.0,
        1.0 - (f32(gid.y) + 0.5) / f32(u_clouds.height) * 2.0,
    );
    let ray_dir = normalize(vec3<f32>(uv.x * 0.9, uv.y * 0.55 + 0.32, -1.0));
    let sun_n = normalize(u_clouds.sun_dir.xyz);
    let phase = mix(henyey_greenstein(dot(ray_dir, sun_n), 0.72), 0.25, 0.35);

    var transmittance = 1.0;
    var light_accum = vec3<f32>(0.0);
    let step_len = 250.0;

    for (var step = 0u; step < 24u; step += 1u) {
        let t = (f32(step) + 0.5) * step_len;
        let sample_p = u_clouds.cam_pos.xyz + ray_dir * t;
        let dens = sample_cloud_density(sample_p);
        if (dens > 0.0005) {
            var sun_od = 0.0;
            for (var s = 0u; s < 4u; s += 1u) {
                sun_od += sample_cloud_density(sample_p + sun_n * (f32(s) + 1.0) * 180.0) * 180.0;
            }
            let sun_trans = max(exp(-sun_od * 0.045), exp(-sun_od * 0.01) * 0.25);
            let sample_att = exp(-dens * step_len * 0.035);
            let sun_rgb = vec3<f32>(3.2, 2.9, 2.5) * sun_trans * phase + vec3<f32>(0.22, 0.28, 0.38);
            light_accum += transmittance * (1.0 - sample_att) * sun_rgb;
            transmittance *= sample_att;
        }
    }

    let out_idx = gid.y * u_clouds.width + gid.x;
    if (out_idx < arrayLength(&out_rgba)) {
        out_rgba[out_idx] = vec4<f32>(light_accum, transmittance);
    }
}
