//! Phase 12 Exit Gate 12.1 Verification Suite (`vane-render`).
//!
//! Covers:
//! - True HDR swapchain negotiation (`ExtendedSrgbLinear`, `Bt2100Pq`, `Bt2100Hlg`, SDR `AgX` fallback)
//! - Rec.709 <-> Rec.2020 matrix round-trip, SMPTE ST.2084 PQ round-trip (< 1e-4), `AgX` & peak shoulder
//! - Adobe `.cube` 3D LUT parser & trilinear identity RMSE < 1e-4 + FP16 GPU packing
//! - WGSL shader guard validation on `agx_hdr.wgsl` and `scopes.wgsl`
//! - Real headless `wgpu 30.0.2` Intel LNL Vulkan compute execution of `scopes.wgsl` (Waveform, RGB Parade, 8-Zone False-Color Exposure)
//! - GI ladder safety gate (`Tier3SolariExperimental` disabled by default)

use glam::Vec3;
use vane_render::{
    CubeLut3d, GiLadderConfig, GiTier, GpuScopesAnalyzer, HdrOutputMode, VaneColorGradingConfig,
    agx_tonemap_sdr, hdr_peak_shoulder, linear_rec709_to_rec2020, linear_rec2020_to_rec709,
    negotiate_hdr_swapchain, pq_eotf, pq_oetf, validate_render_shaders,
};
use wgpu::{DisplayHdrInfo, DisplayLuminance, SurfaceColorSpace, TextureFormat};

#[test]
fn exit_gate_12_1_hdr_swapchain_negotiation_and_color_science() {
    let hdr_info = DisplayHdrInfo {
        luminance: Some(DisplayLuminance {
            max_nits: Some(1200.0),
            max_full_frame_nits: Some(600.0),
            min_nits: Some(0.005),
            sdr_white_nits: Some(203.0),
        }),
        ..Default::default()
    };

    let full_hdr = [
        (
            TextureFormat::Rgba16Float,
            SurfaceColorSpace::ExtendedSrgbLinear,
        ),
        (TextureFormat::Rgb10a2Unorm, SurfaceColorSpace::Bt2100Pq),
        (TextureFormat::Bgra8UnormSrgb, SurfaceColorSpace::Srgb),
    ];
    let neg_scrgb = negotiate_hdr_swapchain(&full_hdr, Some(&hdr_info), true);
    assert_eq!(neg_scrgb.format, TextureFormat::Rgba16Float);
    assert_eq!(neg_scrgb.color_space, SurfaceColorSpace::ExtendedSrgbLinear);
    assert_eq!(neg_scrgb.output_mode, HdrOutputMode::ScRgbLinearFp16);
    assert!((neg_scrgb.peak_nits - 1200.0).abs() < 1e-3);

    let pq_only = [
        (TextureFormat::Rgb10a2Unorm, SurfaceColorSpace::Bt2100Pq),
        (TextureFormat::Bgra8UnormSrgb, SurfaceColorSpace::Srgb),
    ];
    let neg_pq = negotiate_hdr_swapchain(&pq_only, Some(&hdr_info), true);
    assert_eq!(neg_pq.output_mode, HdrOutputMode::Hdr10Pq);

    let neg_sdr = negotiate_hdr_swapchain(&full_hdr, Some(&hdr_info), false);
    assert_eq!(neg_sdr.output_mode, HdrOutputMode::SdrAgx);
    assert_eq!(neg_sdr.color_space, SurfaceColorSpace::Srgb);

    // Rec.709 <-> Rec.2020 round-trip
    let sample = Vec3::new(0.85, 0.32, 0.14);
    let rt = linear_rec2020_to_rec709(linear_rec709_to_rec2020(sample));
    assert!((rt - sample).length() < 1e-4);

    // ST.2084 PQ round-trip
    for x in [0.001_f32, 0.02, 0.1, 0.5, 0.9] {
        let round = pq_eotf(pq_oetf(x));
        assert!(
            (round - x).abs() < 1e-4,
            "PQ round-trip error for {x}: {round}"
        );
    }

    // AgX SDR keeps bright speculars bounded in [0, 1], while peak shoulder allows HDR > 1.0
    let bright = Vec3::new(8.0, 6.0, 4.0);
    let sdr = agx_tonemap_sdr(bright);
    assert!(sdr.max_element() <= 1.0 && sdr.min_element() >= 0.0);
    let hdr = hdr_peak_shoulder(bright, 1200.0, 203.0);
    assert!(
        hdr.x > 1.0 && hdr.x < bright.x,
        "peak shoulder must compress luminance while preserving HDR > 1.0: {hdr}"
    );
}

#[test]
fn adobe_cube_lut_parse_and_identity_rmse_under_1e_4() {
    let lut_id = CubeLut3d::identity(17).expect("identity LUT");
    let rmse = lut_id.identity_rmse(16);
    assert!(
        rmse < 1e-4,
        "identity .cube LUT RMSE must be < 1e-4, got {rmse}"
    );
    assert_eq!(lut_id.to_rgba16f_bytes().len(), 17 * 17 * 17 * 8);

    let sample_cube = "\
TITLE \"Test Identity 2x2x2\"
LUT_3D_SIZE 2
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
";
    let parsed = CubeLut3d::parse(sample_cube).expect("parse .cube");
    assert_eq!(parsed.title.as_deref(), Some("Test Identity 2x2x2"));
    assert!(parsed.identity_rmse(9) < 1e-5);
}

#[test]
fn gpu_compute_scopes_and_gi_ladder_solari_default_off() {
    validate_render_shaders().expect("agx_hdr.wgsl & scopes.wgsl pass vane-shader-guard");

    let cfg = VaneColorGradingConfig::hdr_cinema_preset(HdrOutputMode::ScRgbLinearFp16);
    let (grading, dither) = cfg.to_bevy_components();
    assert!((grading.highlights.contrast - 0.94).abs() < 1e-5);
    assert_eq!(dither, bevy::render::view::DebandDither::Enabled);

    // Tier 3 Solari MUST be disabled by default and downgrade cleanly to Tier 2 Mode B.
    let mut ladder = GiLadderConfig::default();
    assert!(!ladder.allow_experimental_solari);
    ladder.requested_tier = GiTier::Tier3SolariExperimental;
    assert_eq!(ladder.resolve_effective_tier(), GiTier::Tier2VoxelGiModeB);
    ladder.allow_experimental_solari = true;
    assert_eq!(
        ladder.resolve_effective_tier(),
        GiTier::Tier3SolariExperimental
    );

    // Execute real WGSL compute Scopes on headless wgpu 30.0.2 Intel LNL Vulkan GPU.
    let analyzer = GpuScopesAnalyzer::new_headless().expect("headless wgpu scopes analyzer");
    let width = 16_u32;
    let height = 16_u32;
    let mut frame = Vec::with_capacity((width * height) as usize);
    for i in 0..(width * height) {
        if i < 64 {
            frame.push([0.005, 0.005, 0.005, 1.0]); // Zone 0: Black crush
        } else if i < 128 {
            frame.push([0.18, 0.18, 0.18, 1.0]); // Zone 2: 18% Mid-gray
        } else if i < 192 {
            frame.push([0.9, 0.9, 0.9, 1.0]); // Zone 4: SDR white ceiling
        } else {
            frame.push([6.0, 6.0, 6.0, 1.0]); // Zone 6: HDR specular emissive (4x..10x)
        }
    }

    let report = analyzer
        .analyze_hdr_frame(width, height, &frame, 203.0, 1200.0)
        .expect("run compute scopes");
    assert_eq!(report.total_pixels, 256);
    assert_eq!(report.exposure_zones[0], 64, "64 crushed dark pixels");
    assert_eq!(report.exposure_zones[2], 64, "64 mid-gray pixels");
    assert_eq!(report.exposure_zones[4], 64, "64 SDR white pixels");
    assert_eq!(report.exposure_zones[6], 64, "64 HDR 6x pixels");
    let total_wave: u32 = report.waveform_bins.iter().sum();
    assert_eq!(total_wave, 256);
}
