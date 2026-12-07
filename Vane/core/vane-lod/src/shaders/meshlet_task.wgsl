// Phase 17 Tier 2 Meshlet Task Culling & Indirect Draw Kernel (`vane-lod`)
// Performs sphere-frustum, normal-cone backface, and Hi-Z occlusion culling per 64v/124t meshlet.

struct CullUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    meshlet_count: u32,
    hiz_width: u32,
    hiz_height: u32,
    enable_hiz: u32,
};

struct GpuMeshletBounds {
    center_radius: vec4<f32>,
    cone_apex_cutoff: vec4<f32>,
    cone_axis_tri_count: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: CullUniforms;
@group(0) @binding(1) var<storage, read> meshlet_bounds: array<GpuMeshletBounds>;
@group(0) @binding(2) var<storage, read> hiz_depths: array<f32>;
@group(0) @binding(3) var<storage, read_write> visible_flags: array<u32>;

fn frustum_sphere_visible(center: vec3<f32>, radius: f32) -> bool {
    for (var i = 0u; i < 6u; i = i + 1u) {
        let p = u.frustum_planes[i];
        let dist = dot(p.xyz, center) + p.w;
        if (dist < -radius) {
            return false;
        }
    }
    return true;
}

fn cone_backface_culled(
    apex: vec3<f32>,
    axis: vec3<f32>,
    cutoff: f32,
    cam_pos: vec3<f32>,
) -> bool {
    if (cutoff >= 0.999) {
        return false;
    }
    let to_cam = normalize(apex - cam_pos);
    return dot(to_cam, axis) >= cutoff;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= u.meshlet_count) {
        return;
    }
    let b = meshlet_bounds[id];
    let center = b.center_radius.xyz;
    let radius = b.center_radius.w;

    var vis = 1u;
    if (!frustum_sphere_visible(center, radius)) {
        vis = 0u;
    } else if (cone_backface_culled(
        b.cone_apex_cutoff.xyz,
        b.cone_axis_tri_count.xyz,
        b.cone_apex_cutoff.w,
        u.camera_pos.xyz,
    )) {
        vis = 0u;
    } else if (u.enable_hiz != 0u && u.hiz_width > 0u && u.hiz_height > 0u) {
        let clip = u.view_proj * vec4<f32>(center, 1.0);
        if (clip.w > 0.001) {
            let ndc = clip.xyz / clip.w;
            let uv = clamp(ndc.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5), vec2<f32>(0.0), vec2<f32>(0.999));
            let hx = min(u32(uv.x * f32(u.hiz_width)), u.hiz_width - 1u);
            let hy = min(u32(uv.y * f32(u.hiz_height)), u.hiz_height - 1u);
            let hiz_z = hiz_depths[hy * u.hiz_width + hx];
            if (ndc.z > hiz_z + 0.01) {
                vis = 0u;
            }
        }
    }

    visible_flags[id] = vis;
}
