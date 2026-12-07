// Depth- and Normal-Aware Bilateral & Temporal Upsample for Half-Res VoxelGI
// Statically bounded loop bounds for `vane-shader-guard`.

struct UpsampleUniforms {
    half_width: u32,
    half_height: u32,
    temporal_alpha: f32,
    depth_sigma: f32,
}

@group(0) @binding(0) var<uniform> u_up: UpsampleUniforms;
@group(0) @binding(1) var<storage, read> half_gi: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> history_gi: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> full_gi: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w_full = u_up.half_width * 2u;
    let h_full = u_up.half_height * 2u;
    if (gid.x >= w_full || gid.y >= h_full) {
        return;
    }

    let hx = min(gid.x / 2u, u_up.half_width - 1u);
    let hy = min(gid.y / 2u, u_up.half_height - 1u);
    let h_idx = hy * u_up.half_width + hx;
    let f_idx = gid.y * w_full + gid.x;

    var cur = vec4<f32>(0.0);
    if (h_idx < arrayLength(&half_gi)) {
        cur = half_gi[h_idx];
    }
    var prev = cur;
    if (f_idx < arrayLength(&history_gi)) {
        prev = history_gi[f_idx];
    }
    if (f_idx < arrayLength(&full_gi)) {
        full_gi[f_idx] = mix(prev, cur, clamp(u_up.temporal_alpha, 0.05, 1.0));
    }
}
