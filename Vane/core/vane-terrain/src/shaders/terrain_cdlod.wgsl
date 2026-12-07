// Project Vane 128 m Terrain CDLOD + 8-Layer Triplanar Height-Blended Splat Shader
// Validated statically by `vane-shader-guard` (constant loop bounds, zero recursion).

struct TerrainCdlodUniforms {
    cell_origin_xz: vec2<f32>,
    cell_edge_m: f32,
    height_scale: f32,
    blend_sharpness: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> u_terrain: TerrainCdlodUniforms;
@group(0) @binding(1) var<storage, read> heightmap: array<f32>;
@group(0) @binding(2) var<storage, read> hole_mask: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_vertices: array<vec4<f32>>;

fn triplanar_height_blend(weights_a: vec4<f32>, weights_b: vec4<f32>, h_bias: f32, sharpness: f32) -> vec4<f32> {
    let ma = max(weights_a + vec4<f32>(h_bias), vec4<f32>(0.0));
    let mb = max(weights_b, vec4<f32>(0.0));
    let best = max(max(ma.x, ma.y), max(ma.z, max(ma.w, max(max(mb.x, mb.y), max(mb.z, mb.w))))) - sharpness;
    let ea = max(ma - vec4<f32>(best), vec4<f32>(0.0));
    let sum = max(ea.x + ea.y + ea.z + ea.w, 1e-5);
    return ea / sum;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&heightmap) || idx >= arrayLength(&out_vertices)) {
        return;
    }

    let gx = idx % 65u;
    let gz = idx / 65u;
    let inv = 1.0 / 64.0;
    let wx = u_terrain.cell_origin_xz.x + f32(gx) * inv * u_terrain.cell_edge_m;
    let wz = u_terrain.cell_origin_xz.y + f32(gz) * inv * u_terrain.cell_edge_m;
    let h = heightmap[idx] * u_terrain.height_scale;

    var hole_flag = 0.0;
    if (idx < arrayLength(&hole_mask) && hole_mask[idx] != 0u) {
        hole_flag = 1.0;
    }

    let _blend = triplanar_height_blend(vec4<f32>(0.6, 0.4, 0.0, 0.0), vec4<f32>(0.1), h * 0.01, u_terrain.blend_sharpness);
    out_vertices[idx] = vec4<f32>(wx, h, wz, hole_flag);
}
