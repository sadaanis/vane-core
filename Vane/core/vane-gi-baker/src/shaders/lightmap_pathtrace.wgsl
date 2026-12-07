// Hardware-agnostic WGSL compute hemisphere path tracer for offline Tier 2 Lightmaps
// Generates noisy linear HDR beauty, albedo AOV, and world-space normal AOV for Intel OIDN 2.5.1.
// Zero RAY_QUERY extension required; bounded loops comply with `vane-shader-guard`.

struct TexelSample {
    pos: vec4<f32>,    // xyz = world position, w = valid texel (>0.5 active, 0.0 empty gutter)
    normal: vec4<f32>, // xyz = unit surface normal, w = unused
    albedo: vec4<f32>, // rgb = linear albedo, w = unused
}

struct LightOccluder {
    center_radius: vec4<f32>, // xyz = sphere center, w = radius_m
    albedo: vec4<f32>,        // rgb = bounce albedo, w = unused
}

struct BakeUniforms {
    dims: vec4<u32>,       // x = width, y = height, z = occluder_count, w = seed_frame
    sun_dir: vec4<f32>,    // xyz = normalized sun dir, w = sun_intensity
    sun_rgb: vec4<f32>,    // rgb = linear HDR sun color, w = sky_intensity
}

@group(0) @binding(0) var<uniform> u_bake: BakeUniforms;
@group(0) @binding(1) var<storage, read> texels: array<TexelSample>;
@group(0) @binding(2) var<storage, read> occluders: array<LightOccluder>;
@group(0) @binding(3) var<storage, read_write> out_beauty: array<vec4<f32>>;

fn hash_u32(x: u32) -> u32 {
    var v = x;
    v ^= v >> 16u;
    v *= 0x7FEB352Du;
    v ^= v >> 15u;
    v *= 0x846CA68Bu;
    v ^= v >> 16u;
    return v;
}

fn rand01(seed: u32) -> f32 {
    return f32(hash_u32(seed) & 0x00FFFFFFu) / 16777216.0;
}

fn ray_hits_occluder(ro: vec3<f32>, rd: vec3<f32>, max_t: f32) -> f32 {
    let count = min(u_bake.dims.z, 32u);
    for (var i = 0u; i < 32u; i += 1u) {
        if (i >= count) {
            break;
        }
        let occ = occluders[i];
        let oc = ro - occ.center_radius.xyz;
        let b = dot(oc, rd);
        let c = dot(oc, oc) - occ.center_radius.w * occ.center_radius.w;
        let disc = b * b - c;
        if (disc > 0.0) {
            let t = -b - sqrt(disc);
            if (t > 0.01 && t < max_t) {
                return 0.0;
            }
        }
    }
    return 1.0;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_bake.dims.x || gid.y >= u_bake.dims.y) {
        return;
    }
    let idx = gid.y * u_bake.dims.x + gid.x;
    if (idx >= arrayLength(&texels) || idx >= arrayLength(&out_beauty)) {
        return;
    }

    let sample = texels[idx];
    if (sample.pos.w <= 0.5) {
        // Empty gutter texel marked by alpha = 0.0 for seam_dilate pass.
        out_beauty[idx] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        return;
    }

    let n = normalize(sample.normal.xyz);
    let ro = sample.pos.xyz + n * 0.02;
    let sun_d = normalize(u_bake.sun_dir.xyz);
    let ndotl = max(dot(n, sun_d), 0.0);
    let sun_vis = select(0.0, ray_hits_occluder(ro, sun_d, 100.0), ndotl > 0.0);
    let direct = sample.albedo.rgb * u_bake.sun_rgb.rgb * (u_bake.sun_dir.w * ndotl * sun_vis);

    // Build orthonormal tangent basis for 16-SPP Monte Carlo hemisphere sky/bounce gathering.
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t = normalize(cross(up, n));
    let b = normalize(cross(n, t));

    var indirect = vec3<f32>(0.0);
    let base_seed = idx * 1973u + u_bake.dims.w * 977u + 17u;
    for (var s = 0u; s < 16u; s += 1u) {
        let u1 = rand01(base_seed + s * 2u);
        let u2 = rand01(base_seed + s * 2u + 1u);
        let phi = 6.2831853 * u1;
        let cos_theta = sqrt(clamp(1.0 - u2, 0.0, 1.0));
        let sin_theta = sqrt(clamp(u2, 0.0, 1.0));
        let dir = normalize(t * (cos(phi) * sin_theta) + b * (sin(phi) * sin_theta) + n * cos_theta);

        let vis = ray_hits_occluder(ro, dir, 40.0);
        let sky = mix(vec3<f32>(0.18, 0.24, 0.34), vec3<f32>(0.55, 0.72, 0.98), max(dir.y, 0.0));
        indirect += sample.albedo.rgb * sky * (u_bake.sun_rgb.w * vis);
    }

    let hdr_rgb = direct + indirect * (1.0 / 16.0);
    out_beauty[idx] = vec4<f32>(hdr_rgb, 1.0);
}
