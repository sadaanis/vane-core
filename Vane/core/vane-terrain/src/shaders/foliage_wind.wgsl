// Project Vane GPU-Instanced Foliage Wind & Player/Vehicle Bender Compute Pass
// Validated statically by `vane-shader-guard`.

struct FoliageWindUniforms {
    time_secs: f32,
    wind_strength: f32,
    wind_dir_x: f32,
    wind_dir_z: f32,
    bender_pos: vec4<f32>,
    bender_params: vec4<f32>, // x = radius_m, y = bend_strength
}

@group(0) @binding(0) var<uniform> u_wind: FoliageWindUniforms;
@group(0) @binding(1) var<storage, read> base_positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_bend_offsets: array<vec4<f32>>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&base_positions) || idx >= arrayLength(&out_bend_offsets)) {
        return;
    }

    let world_p = base_positions[idx].xyz;
    let phase = world_p.x * 0.27 + world_p.z * 0.31 + u_wind.time_secs * 2.4;
    let gust = sin(phase) * 0.65 + cos(phase * 1.9) * 0.35;

    var offset_xz = vec2<f32>(u_wind.wind_dir_x, u_wind.wind_dir_z) * (u_wind.wind_strength * gust);

    let to_inst = world_p.xz - u_wind.bender_pos.xz;
    let dist = length(to_inst);
    let r = max(u_wind.bender_params.x, 0.01);
    if (dist < r) {
        let push = (1.0 - dist / r) * u_wind.bender_params.y;
        let dir = to_inst / max(dist, 0.001);
        offset_xz += dir * push;
    }

    out_bend_offsets[idx] = vec4<f32>(offset_xz.x, 0.0, offset_xz.y, 1.0);
}
