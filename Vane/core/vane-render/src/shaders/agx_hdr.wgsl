// Project Vane Linear HDR Post-Process Output Shader (AgX SDR fallback / scRGB FP16 / HDR10 PQ)
// Validated statically by `vane-shader-guard` (bounded loops, zero recursion).

struct HdrOutputUniforms {
    mode: u32, // 0 = SDR AgX, 1 = scRGB FP16, 2 = HDR10 ST.2084 PQ, 3 = HLG
    exposure_ev: f32,
    peak_nits: f32,
    sdr_white_nits: f32,
    dither_strength: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> u_out: HdrOutputUniforms;
@group(0) @binding(1) var<storage, read> input_hdr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output_buf: array<vec4<f32>>;

fn rec709_to_rec2020(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.6274039 * c.r + 0.3292830 * c.g + 0.0433131 * c.b,
        0.0690973 * c.r + 0.9195404 * c.g + 0.0113623 * c.b,
        0.0163914 * c.r + 0.0880133 * c.g + 0.8955953 * c.b,
    );
}

fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

fn agx_tonemap_sdr(rgb: vec3<f32>) -> vec3<f32> {
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    let safe_rgb = max(rgb, vec3<f32>(1e-6));
    let log2_c = clamp(log2(safe_rgb), vec3<f32>(min_ev), vec3<f32>(max_ev));
    let t = (log2_c - vec3<f32>(min_ev)) / (max_ev - min_ev);
    let curved = agx_default_contrast_approx(t);
    return clamp(curved, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn pq_oetf(linear_norm: f32) -> f32 {
    let y = clamp(linear_norm, 0.0, 1.0);
    let m1 = 0.1593017578125;
    let m2 = 78.84375;
    let c1 = 0.8359375;
    let c2 = 18.8515625;
    let c3 = 18.6875;
    let ym1 = pow(y, m1);
    return pow((c1 + c2 * ym1) / (1.0 + c3 * ym1), m2);
}

fn hdr_soft_shoulder(rgb: vec3<f32>, max_ratio: f32) -> vec3<f32> {
    let lum = max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5);
    let knee = max_ratio * 0.75;
    if (lum <= knee) {
        return rgb;
    }
    let excess = lum - knee;
    let compressed = knee + (max_ratio - knee) * (excess / (excess + (max_ratio - knee)));
    return rgb * (compressed / lum);
}

fn interleaved_gradient_noise(idx: u32) -> f32 {
    let fx = f32(idx % 4096u);
    let fy = f32((idx / 4096u) % 4096u);
    let dot_v = 0.06711056 * fx + 0.00583715 * fy;
    return fract(52.9829189 * fract(dot_v)) - 0.5;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&input_hdr)) {
        return;
    }

    let hdr_in = max(input_hdr[i].rgb, vec3<f32>(0.0)) * exp2(u_out.exposure_ev);
    let noise = interleaved_gradient_noise(i) * u_out.dither_strength;

    var out_rgb = hdr_in;
    if (u_out.mode == 0u) {
        out_rgb = agx_tonemap_sdr(hdr_in) + vec3<f32>(noise);
    } else if (u_out.mode == 1u) {
        let max_ratio = max(u_out.peak_nits / max(u_out.sdr_white_nits, 80.0), 1.0);
        out_rgb = hdr_soft_shoulder(hdr_in, max_ratio);
    } else if (u_out.mode == 2u) {
        let rec2020 = rec709_to_rec2020(hdr_in);
        let nits_rgb = clamp(rec2020 * max(u_out.sdr_white_nits, 80.0), vec3<f32>(0.0), vec3<f32>(u_out.peak_nits));
        let norm = nits_rgb / 10000.0;
        out_rgb = vec3<f32>(
            pq_oetf(norm.r),
            pq_oetf(norm.g),
            pq_oetf(norm.b),
        ) + vec3<f32>(noise * 0.25);
    }

    output_buf[i] = vec4<f32>(out_rgb, input_hdr[i].a);
}
