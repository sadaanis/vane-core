// Project Vane Non-Destructive Thermal & Hydraulic Terrain Erosion Compute Pass
// Validated statically by `vane-shader-guard`.

struct ErosionUniforms {
    grid_res: u32,
    talus_limit: f32,
    erosion_rate: f32,
    _pad: f32,
}

@group(0) @binding(0) var<uniform> u_erosion: ErosionUniforms;
@group(0) @binding(1) var<storage, read> height_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> height_out: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let res = u_erosion.grid_res;
    if (gid.x >= res || gid.y >= res || res < 3u) {
        return;
    }
    let idx = gid.y * res + gid.x;
    if (idx >= arrayLength(&height_in) || idx >= arrayLength(&height_out)) {
        return;
    }

    let center_h = height_in[idx];
    if (gid.x == 0u || gid.y == 0u || gid.x + 1u >= res || gid.y + 1u >= res) {
        height_out[idx] = center_h;
        return;
    }

    let n_l = height_in[idx - 1u];
    let n_r = height_in[idx + 1u];
    let n_u = height_in[idx - res];
    let n_d = height_in[idx + res];

    let max_diff = max(max(center_h - n_l, center_h - n_r), max(center_h - n_u, center_h - n_d));
    var delta = 0.0;
    if (max_diff > u_erosion.talus_limit) {
        delta = -(max_diff - u_erosion.talus_limit) * 0.5 * u_erosion.erosion_rate;
    }
    height_out[idx] = center_h + delta;
}
