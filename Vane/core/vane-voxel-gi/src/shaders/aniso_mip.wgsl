// 6-Direction Anisotropic Voxel Mipmap Filter (eliminates thin-wall light leaks)
// Computes separate directional opacity + radiance along +X, -X, +Y, -Y, +Z, -Z faces.

struct AnisoMipUniforms {
    src_dims: vec4<u32>,
    dst_dims: vec4<u32>,
    face_index: u32, // 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> u_mip: AnisoMipUniforms;
@group(0) @binding(1) var<storage, read> src_grid: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_grid: array<vec4<f32>>;

fn src_fetch(x: u32, y: u32, z: u32) -> vec4<f32> {
    let sx = min(x, u_mip.src_dims.x - 1u);
    let sy = min(y, u_mip.src_dims.y - 1u);
    let sz = min(z, u_mip.src_dims.z - 1u);
    let idx = sx + sy * u_mip.src_dims.x + sz * (u_mip.src_dims.x * u_mip.src_dims.y);
    return src_grid[idx];
}

fn integrate_pair(front: vec4<f32>, back: vec4<f32>) -> vec4<f32> {
    let alpha = clamp(front.a + (1.0 - front.a) * back.a, 0.0, 1.0);
    let rgb = front.rgb + (1.0 - front.a) * back.rgb;
    return vec4<f32>(rgb, alpha);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_mip.dst_dims.x || gid.y >= u_mip.dst_dims.y || gid.z >= u_mip.dst_dims.z) {
        return;
    }
    let bx = gid.x * 2u;
    let by = gid.y * 2u;
    let bz = gid.z * 2u;

    var accum = vec4<f32>(0.0);
    if (u_mip.face_index == 0u || u_mip.face_index == 1u) {
        for (var oy = 0u; oy < 2u; oy += 1u) {
            for (var oz = 0u; oz < 2u; oz += 1u) {
                let f = select(src_fetch(bx, by + oy, bz + oz), src_fetch(bx + 1u, by + oy, bz + oz), u_mip.face_index == 0u);
                let b = select(src_fetch(bx + 1u, by + oy, bz + oz), src_fetch(bx, by + oy, bz + oz), u_mip.face_index == 0u);
                accum += integrate_pair(f, b);
            }
        }
    } else if (u_mip.face_index == 2u || u_mip.face_index == 3u) {
        for (var ox = 0u; ox < 2u; ox += 1u) {
            for (var oz = 0u; oz < 2u; oz += 1u) {
                let f = select(src_fetch(bx + ox, by, bz + oz), src_fetch(bx + ox, by + 1u, bz + oz), u_mip.face_index == 2u);
                let b = select(src_fetch(bx + ox, by + 1u, bz + oz), src_fetch(bx + ox, by, bz + oz), u_mip.face_index == 2u);
                accum += integrate_pair(f, b);
            }
        }
    } else {
        for (var ox = 0u; ox < 2u; ox += 1u) {
            for (var oy = 0u; oy < 2u; oy += 1u) {
                let f = select(src_fetch(bx + ox, by + oy, bz), src_fetch(bx + ox, by + oy, bz + 1u), u_mip.face_index == 4u);
                let b = select(src_fetch(bx + ox, by + oy, bz + 1u), src_fetch(bx + ox, by + oy, bz), u_mip.face_index == 4u);
                accum += integrate_pair(f, b);
            }
        }
    }

    let out_idx = gid.x + gid.y * u_mip.dst_dims.x + gid.z * (u_mip.dst_dims.x * u_mip.dst_dims.y);
    dst_grid[out_idx] = accum * 0.25;
}
