// Phase 17 Tier 2 Meshlet Unpack & Cluster Shading Kernel (`vane-lod`)
// Pulls surviving meshlet micro-indices (`<= 64` verts, `<= 124` tris) for hardware/compute
// cluster shading and LOD cut visualization.

struct MeshletDrawParams {
    view_proj: mat4x4<f32>,
    meshlet_count: u32,
    _pad0: u32,
    _pad1: vec2<u32>,
};

struct MeshletDesc {
    vertex_offset: u32,
    triangle_offset: u32,
    vertex_count: u32,
    triangle_count: u32,
};

@group(0) @binding(0) var<uniform> params: MeshletDrawParams;
@group(0) @binding(1) var<storage, read> meshlets: array<MeshletDesc>;
@group(0) @binding(2) var<storage, read> visible_flags: array<u32>;
@group(0) @binding(3) var<storage, read_write> drawn_triangles_out: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= params.meshlet_count) {
        return;
    }
    let m = meshlets[id];
    let flag = visible_flags[id];
    drawn_triangles_out[id] = select(0u, m.triangle_count, flag != 0u);
}
