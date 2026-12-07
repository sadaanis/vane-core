// Phase 17 Quadview Foveal + Peripheral Composite Compute Kernel (`vane-fovea`)
// Smoothly blends the 1:1 foveal inset (0..20 deg) over the coarse peripheral render target.

struct CompositeUniforms {
    viewport_px: vec2<u32>,
    inset_min_uv: vec2<f32>,
    inset_max_uv: vec2<f32>,
    feather_uv: f32,
    _pad0: u32,
    _pad1: vec2<u32>,
};

@group(0) @binding(0) var<uniform> u: CompositeUniforms;
@group(0) @binding(1) var<storage, read> periphery_rgba: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> foveal_inset_rgba: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> composited_rgba: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.viewport_px.x || gid.y >= u.viewport_px.y) {
        return;
    }
    let idx = gid.y * u.viewport_px.x + gid.x;
    let uv = vec2<f32>(
        (f32(gid.x) + 0.5) / f32(max(u.viewport_px.x, 1u)),
        (f32(gid.y) + 0.5) / f32(max(u.viewport_px.y, 1u)),
    );

    let periph = periphery_rgba[idx];
    let foveal = foveal_inset_rgba[idx];

    let d_left = uv.x - u.inset_min_uv.x;
    let d_right = u.inset_max_uv.x - uv.x;
    let d_bottom = uv.y - u.inset_min_uv.y;
    let d_top = u.inset_max_uv.y - uv.y;
    let edge_dist = min(min(d_left, d_right), min(d_bottom, d_top));
    let blend = clamp(edge_dist / max(u.feather_uv, 1.0e-4), 0.0, 1.0);

    composited_rgba[idx] = mix(periph, foveal, blend);
}
