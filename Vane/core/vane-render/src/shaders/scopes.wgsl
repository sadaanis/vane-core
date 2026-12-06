// Project Vane HDR Studio Scopes Compute Shader (Waveform, RGB Parade & 8-Zone False Color)
// Validated statically by `vane-shader-guard` (zero unbounded loops).

struct ScopesUniforms {
    width: u32,
    height: u32,
    sdr_white_nits: f32,
    peak_nits: f32,
}

struct ScopesAccum {
    waveform_bins: array<atomic<u32>, 64>,
    parade_r: array<atomic<u32>, 64>,
    parade_g: array<atomic<u32>, 64>,
    parade_b: array<atomic<u32>, 64>,
    exposure_zones: array<atomic<u32>, 8>,
}

@group(0) @binding(0) var<uniform> u_scopes: ScopesUniforms;
@group(0) @binding(1) var<storage, read> pixels_hdr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> accum: ScopesAccum;

fn map_hdr_to_bin(v: f32) -> u32 {
    // Log2 scale mapping [0.001 .. 16.0] linear scene-referred values into 64 scope bins.
    let clamped = max(v, 0.001);
    let norm = clamp((log2(clamped) + 9.965784) / 13.965784, 0.0, 0.9999);
    return u32(norm * 64.0);
}

fn map_false_color_zone(lum: f32) -> u32 {
    if (lum < 0.015) {
        return 0u; // Black crush
    } else if (lum < 0.12) {
        return 1u; // Deep shadows
    } else if (lum < 0.26) {
        return 2u; // 18% Mid-gray target zone
    } else if (lum < 0.70) {
        return 3u; // Skin / lower mid-highlights
    } else if (lum <= 1.0) {
        return 4u; // SDR diffuse white ceiling (<= 1.0)
    } else if (lum <= 4.0) {
        return 5u; // Specular HDR (1x .. 4x)
    } else if (lum <= 10.0) {
        return 6u; // Intense HDR emissive (4x .. 10x)
    }
    return 7u; // Ultra-bright / >10x sun highlight
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_scopes.width || gid.y >= u_scopes.height) {
        return;
    }
    let idx = gid.y * u_scopes.width + gid.x;
    if (idx >= arrayLength(&pixels_hdr)) {
        return;
    }

    let rgb = max(pixels_hdr[idx].rgb, vec3<f32>(0.0));
    let lum = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));

    let w_bin = map_hdr_to_bin(lum);
    let r_bin = map_hdr_to_bin(rgb.r);
    let g_bin = map_hdr_to_bin(rgb.g);
    let b_bin = map_hdr_to_bin(rgb.b);
    let zone = map_false_color_zone(lum);

    atomicAdd(&accum.waveform_bins[w_bin], 1u);
    atomicAdd(&accum.parade_r[r_bin], 1u);
    atomicAdd(&accum.parade_g[g_bin], 1u);
    atomicAdd(&accum.parade_b[b_bin], 1u);
    atomicAdd(&accum.exposure_zones[zone], 1u);
}
