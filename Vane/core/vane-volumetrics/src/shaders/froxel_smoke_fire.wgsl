// Project Vane Local Froxel Fire & Smoke Advection + Planckian Blackbody Emission Compute Shader
// Validated statically by `vane-shader-guard` (bounded dispatch, zero recursion).

struct FroxelUniforms {
    dims: vec3<u32>,
    dt_secs: f32,
    carve_pos: vec3<f32>,
    carve_radius: f32,
    carve_vel: vec3<f32>,
    cell_size_m: f32,
    grid_origin: vec3<f32>,
    _pad: f32,
}

struct FroxelCell {
    smoke_density: f32,
    temperature_k: f32,
    emit_r: f32,
    emit_g: f32,
    emit_b: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> u_froxel: FroxelUniforms;
@group(0) @binding(1) var<storage, read_write> cells: array<FroxelCell>;

fn blackbody_hdr(temp_k: f32) -> vec3<f32> {
    if (temp_k < 800.0) {
        return vec3<f32>(0.0);
    }
    let norm = clamp((temp_k - 800.0) / 3200.0, 0.0, 2.5);
    let rad = norm * norm * norm * 6.5;
    let r = rad * 1.0;
    let g = rad * smoothstep(0.15, 0.95, norm);
    let b = rad * smoothstep(0.55, 1.35, norm) * 0.72;
    return vec3<f32>(r, g, b);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_froxel.dims.x || gid.y >= u_froxel.dims.y || gid.z >= u_froxel.dims.z) {
        return;
    }
    let idx = gid.x + gid.y * u_froxel.dims.x + gid.z * (u_froxel.dims.x * u_froxel.dims.y);
    if (idx >= arrayLength(&cells)) {
        return;
    }

    var cell = cells[idx];
    let world_p = u_froxel.grid_origin + (vec3<f32>(gid) + vec3<f32>(0.5)) * u_froxel.cell_size_m;

    if (u_froxel.carve_radius > 0.01) {
        let d = distance(world_p, u_froxel.carve_pos);
        if (d < u_froxel.carve_radius) {
            let cut = clamp(1.0 - (d / u_froxel.carve_radius), 0.0, 1.0);
            cell.smoke_density *= max(1.0 - cut * 0.95, 0.02);
        }
    }

    // Exponential radiative fire cooling + slow smoke dissipation
    cell.temperature_k = max(300.0, cell.temperature_k - (cell.temperature_k - 300.0) * min(u_froxel.dt_secs * 1.4, 0.8));
    cell.smoke_density = max(0.0, cell.smoke_density * max(1.0 - u_froxel.dt_secs * 0.12, 0.0));

    let emit = blackbody_hdr(cell.temperature_k);
    cell.emit_r = emit.r;
    cell.emit_g = emit.g;
    cell.emit_b = emit.b;
    cells[idx] = cell;
}
