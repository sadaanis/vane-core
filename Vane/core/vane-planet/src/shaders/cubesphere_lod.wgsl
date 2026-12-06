// Deterministic Cube-Sphere Quadtree LOD height & biome splatmap compute shader.
// Bit-exact u32 lattice hashing + IEEE-754 f32 arithmetic matching `vane_planet::cubesphere`
// and `Vane/voidbreaker` MoonBit noise evaluation (< 2 cm delta across 8-16 km worlds).

struct PatchUniforms {
    face: u32,
    grid_res: u32,
    biome_id: u32,
    seed_lo: u32,
    seed_hi: u32,
    uv_min_x: f32,
    uv_min_y: f32,
    uv_size: f32,
    planet_radius_m: f32,
    amplitude_m: f32,
    noise_freq: f32,
    skirt_depth_m: f32,
};

struct VertexOut {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    height_m: f32,
    norm_x: f32,
    norm_y: f32,
    norm_z: f32,
    biome_primary: f32,
    splat0: f32,
    splat1: f32,
    splat2: f32,
    splat3: f32,
};

@group(0) @binding(0)
var<uniform> params: PatchUniforms;

@group(0) @binding(1)
var<storage, read_write> out_vertices: array<VertexOut>;

fn hash3_u32(seed_lo: u32, seed_hi: u32, x: i32, y: i32, z: i32) -> u32 {
    var h: u32 = seed_lo
        ^ (seed_hi * 0x9E3779B9u)
        ^ (bitcast<u32>(x) * 0x85EBCA6Bu)
        ^ (bitcast<u32>(y) * 0xC2B2AE35u)
        ^ (bitcast<u32>(z) * 0x27D4EB2Fu);
    h = h ^ (h >> 16u);
    h = h * 0x85EBCA6Bu;
    h = h ^ (h >> 13u);
    h = h * 0xC2B2AE35u;
    return h ^ (h >> 16u);
}

fn fade(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn grad_dot(hash: u32, dx: f32, dy: f32, dz: f32) -> f32 {
    let h = hash & 15u;
    switch h {
        case 0u: { return dx + dy; }
        case 1u: { return -dx + dy; }
        case 2u: { return dx - dy; }
        case 3u: { return -dx - dy; }
        case 4u: { return dx + dz; }
        case 5u: { return -dx + dz; }
        case 6u: { return dx - dz; }
        case 7u: { return -dx - dz; }
        case 8u, 12u: { return dy + dz; }
        case 9u, 13u: { return -dy + dz; }
        case 10u, 14u: { return dy - dz; }
        default: { return -dy - dz; }
    }
}

fn gradient_noise_3d(seed_lo: u32, seed_hi: u32, p: vec3<f32>) -> f32 {
    let fx = floor(p.x);
    let fy = floor(p.y);
    let fz = floor(p.z);
    let xi = i32(fx);
    let yi = i32(fy);
    let zi = i32(fz);

    let xf = p.x - fx;
    let yf = p.y - fy;
    let zf = p.z - fz;

    let u = fade(xf);
    let v = fade(yf);
    let w = fade(zf);

    let c000 = grad_dot(hash3_u32(seed_lo, seed_hi, xi, yi, zi), xf, yf, zf);
    let c100 = grad_dot(hash3_u32(seed_lo, seed_hi, xi + 1, yi, zi), xf - 1.0, yf, zf);
    let c010 = grad_dot(hash3_u32(seed_lo, seed_hi, xi, yi + 1, zi), xf, yf - 1.0, zf);
    let c110 = grad_dot(hash3_u32(seed_lo, seed_hi, xi + 1, yi + 1, zi), xf - 1.0, yf - 1.0, zf);
    let c001 = grad_dot(hash3_u32(seed_lo, seed_hi, xi, yi, zi + 1), xf, yf, zf - 1.0);
    let c101 = grad_dot(hash3_u32(seed_lo, seed_hi, xi + 1, yi, zi + 1), xf - 1.0, yf, zf - 1.0);
    let c011 = grad_dot(hash3_u32(seed_lo, seed_hi, xi, yi + 1, zi + 1), xf, yf - 1.0, zf - 1.0);
    let c111 = grad_dot(hash3_u32(seed_lo, seed_hi, xi + 1, yi + 1, zi + 1), xf - 1.0, yf - 1.0, zf - 1.0);

    let x00 = mix(c000, c100, u);
    let x10 = mix(c010, c110, u);
    let x01 = mix(c001, c101, u);
    let x11 = mix(c011, c111, u);

    let y0 = mix(x00, x10, v);
    let y1 = mix(x01, x11, v);
    return mix(y0, y1, w);
}

fn eval_fbm4(seed_lo: u32, seed_hi: u32, dir: vec3<f32>, freq: f32) -> f32 {
    var sum: f32 = 0.0;
    var amp: f32 = 0.5;
    var f: f32 = freq;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        sum = sum + amp * gradient_noise_3d(seed_lo + i * 1013u, seed_hi, dir * f);
        f = f * 2.0;
        amp = amp * 0.5;
    }
    return sum;
}

fn eval_ridged4(seed_lo: u32, seed_hi: u32, dir: vec3<f32>, freq: f32) -> f32 {
    var sum: f32 = 0.0;
    var amp: f32 = 0.5;
    var f: f32 = freq;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let n = gradient_noise_3d(seed_lo + i * 2027u + 17u, seed_hi, dir * f);
        let r = 1.0 - abs(n);
        sum = sum + amp * (r * r);
        f = f * 2.0;
        amp = amp * 0.5;
    }
    return sum;
}

fn eval_height_m(dir: vec3<f32>) -> f32 {
    let base = eval_fbm4(params.seed_lo, params.seed_hi, dir, params.noise_freq);
    let ridge = eval_ridged4(params.seed_lo, params.seed_hi, dir, params.noise_freq * 1.75);

    var h_norm: f32 = 0.0;
    if (params.biome_id == 0u) {
        // AridCanyon: terraced mesas + deep canyon cuts
        let plateau = floor(base * 5.0 + 0.5) * 0.2;
        let canyon = max(0.0, 1.0 - abs(base) * 3.5);
        h_norm = (plateau * 0.55 + ridge * 0.45) - canyon * 0.65;
    } else if (params.biome_id == 1u) {
        // OceanicArchipelago: island chains rising from sea-level (0.0)
        h_norm = base * 0.8 + (ridge - 0.35) * 0.45;
    } else if (params.biome_id == 2u) {
        // VolcanicBasalt: steep ridged basalt spires & calderas
        h_norm = (ridge - 0.4) * 1.25 + base * 0.3;
    } else {
        // IceMoon: smooth icy basins + tectonic ridges
        h_norm = base * 0.4 + max(0.0, ridge - 0.55) * 0.9;
    }
    return h_norm * params.amplitude_m;
}

fn face_uv_to_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let sx = uv.x * 2.0 - 1.0;
    let sy = uv.y * 2.0 - 1.0;
    var p = vec3<f32>(0.0, 0.0, 0.0);
    switch face {
        case 0u: { p = vec3<f32>(1.0, sy, -sx); }
        case 1u: { p = vec3<f32>(-1.0, sy, sx); }
        case 2u: { p = vec3<f32>(sx, 1.0, -sy); }
        case 3u: { p = vec3<f32>(sx, -1.0, sy); }
        case 4u: { p = vec3<f32>(sx, sy, 1.0); }
        default: { p = vec3<f32>(-sx, sy, -1.0); }
    }
    return normalize(p);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.grid_res;
    if (gid.x >= n || gid.y >= n) {
        return;
    }
    let idx = gid.y * n + gid.x;
    let denom = max(f32(n - 1u), 1.0);
    let u = params.uv_min_x + (f32(gid.x) / denom) * params.uv_size;
    let v = params.uv_min_y + (f32(gid.y) / denom) * params.uv_size;

    let dir = face_uv_to_dir(params.face, vec2<f32>(u, v));
    let height_m = eval_height_m(dir);
    let r = params.planet_radius_m + height_m;
    let pos = dir * r;

    // Normalized elevation fraction in [0, 1] for biome splatting
    let elev_frac = clamp((height_m / max(params.amplitude_m, 1.0)) * 0.5 + 0.5, 0.0, 1.0);
    let s0 = clamp(1.0 - elev_frac * 2.0, 0.0, 1.0);
    let s1 = clamp(1.0 - abs(elev_frac - 0.5) * 2.5, 0.0, 1.0);
    let s2 = clamp((elev_frac - 0.55) * 2.2, 0.0, 1.0);
    let s3 = max(0.0, 1.0 - (s0 + s1 + s2));

    out_vertices[idx] = VertexOut(
        pos.x,
        pos.y,
        pos.z,
        height_m,
        dir.x,
        dir.y,
        dir.z,
        elev_frac,
        s0,
        s1,
        s2,
        s3,
    );
}
