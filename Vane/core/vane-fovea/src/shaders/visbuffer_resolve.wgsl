// Phase 17 Visibility-Buffer Periphery Resolve Compute Kernel (`vane-fovea`)
// Unpacks compressed `(meshlet_id << 8) | tri_local_id` tags from the peripheral
// visibility buffer and resolves coarse-rate surface shading outside the 20-deg cone.

struct VisParams {
    screen_size: vec2<u32>,
    periphery_scale: u32,
    foveal_cos_threshold: f32,
};

@group(0) @binding(0) var<uniform> params: VisParams;
@group(0) @binding(1) var<storage, read> vis_ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> shaded_out: array<vec4<f32>>;

fn unpack_meshlet_id(packed: u32) -> u32 {
    return packed >> 8u;
}

fn unpack_tri_id(packed: u32) -> u32 {
    return packed & 0xFFu;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.screen_size.x || gid.y >= params.screen_size.y) {
        return;
    }
    let idx = gid.y * params.screen_size.x + gid.x;
    let packed = vis_ids[idx];
    if (packed == 0u) {
        shaded_out[idx] = vec4<f32>(0.02, 0.03, 0.05, 1.0);
        return;
    }

    let meshlet = unpack_meshlet_id(packed);
    let tri = unpack_tri_id(packed);
    let hash_r = f32((meshlet * 73u + tri * 19u) & 255u) / 255.0;
    let hash_g = f32((meshlet * 37u + tri * 53u) & 255u) / 255.0;
    let hash_b = f32((meshlet * 17u + tri * 97u) & 255u) / 255.0;
    shaded_out[idx] = vec4<f32>(0.2 + 0.6 * hash_r, 0.25 + 0.55 * hash_g, 0.3 + 0.5 * hash_b, 1.0);
}
