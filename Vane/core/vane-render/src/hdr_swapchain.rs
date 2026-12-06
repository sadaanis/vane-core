//! `wgpu 30.0.2` True HDR swapchain negotiation and Rec.2020 / ST.2084 PQ / HLG / `AgX` math.

use bevy::prelude::*;
use glam::Vec3;
use serde::{Deserialize, Serialize};
use wgpu::{DisplayHdrInfo, SurfaceColorSpace, TextureFormat};

/// Active display output transfer mode negotiated with the OS monitor/compositor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum HdrOutputMode {
    /// Standard Dynamic Range display with `AgX` filmic tonemapping + sRGB output.
    #[default]
    SdrAgx,
    /// Native scRGB Extended Linear FP16 (`Rgba16Float` + `ExtendedSrgbLinear`).
    ScRgbLinearFp16,
    /// HDR10 SMPTE ST.2084 PQ (`Rgb10a2Unorm` + `Bt2100Pq`).
    Hdr10Pq,
    /// Broadcast Hybrid Log-Gamma (`Rgb10a2Unorm` + `Bt2100Hlg`).
    HdrHlg,
}

/// Linear scene-referred working color primaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum WorkingColorSpace {
    /// Wide-gamut Rec.2020 linear working space (recommended for True HDR).
    #[default]
    LinearRec2020,
    /// Display P3 linear working space.
    LinearDisplayP3,
    /// Classic Rec.709 / linear sRGB primaries.
    LinearRec709,
}

/// Offscreen HDR scene render-target format preset (`Rgba16Float` vs `Rg11b10Ufloat`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum HdrRenderTargetPreset {
    /// High-precision 64-bit `Rgba16Float` (zero color banding on skies & volumetric gradients).
    #[default]
    Rgba16FloatHighPrecision,
    /// Low-bandwidth 32-bit `Rg11b10Ufloat` preset for constrained/integrated GPUs.
    Rg11b10UfloatLowBandwidth,
}

impl HdrRenderTargetPreset {
    /// Returns the corresponding `wgpu::TextureFormat` for scene lighting passes.
    pub const fn texture_format(self) -> TextureFormat {
        match self {
            Self::Rgba16FloatHighPrecision => TextureFormat::Rgba16Float,
            Self::Rg11b10UfloatLowBandwidth => TextureFormat::Rg11b10Ufloat,
        }
    }
}

/// Result of negotiating swapchain format, color space, and display luminance headroom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NegotiatedSwapchain {
    /// Selected surface swapchain texture format.
    pub format: TextureFormat,
    /// Selected surface color space (`ExtendedSrgbLinear`, `Bt2100Pq`, `Bt2100Hlg`, or `Srgb`).
    pub color_space: SurfaceColorSpace,
    /// Active post-process transfer encoding mode matching `(format, color_space)`.
    pub output_mode: HdrOutputMode,
    /// Display peak luminance in nits (`cd/m^2`).
    pub peak_nits: f32,
    /// OS SDR white reference luminance in nits (`cd/m^2`).
    pub sdr_white_nits: f32,
}

/// Live Bevy resource holding the active swapchain & working space negotiation state.
#[derive(Resource, Debug, Clone)]
pub struct HdrPipelineState {
    /// Preferred working primaries.
    pub working_space: WorkingColorSpace,
    /// Selected intermediate scene render-target precision preset.
    pub target_preset: HdrRenderTargetPreset,
    /// Active negotiated swapchain & display headroom.
    pub swapchain: NegotiatedSwapchain,
}

impl Default for HdrPipelineState {
    fn default() -> Self {
        Self {
            working_space: WorkingColorSpace::LinearRec2020,
            target_preset: HdrRenderTargetPreset::Rgba16FloatHighPrecision,
            swapchain: NegotiatedSwapchain {
                format: TextureFormat::Bgra8UnormSrgb,
                color_space: SurfaceColorSpace::Srgb,
                output_mode: HdrOutputMode::SdrAgx,
                peak_nits: 100.0,
                sdr_white_nits: 100.0,
            },
        }
    }
}

/// Negotiates the optimal `(TextureFormat, SurfaceColorSpace)` from `wgpu` surface capabilities
/// and `DisplayHdrInfo`.
///
/// Priority when `prefer_hdr == true`:
/// 1. `(Rgba16Float, ExtendedSrgbLinear)` (scRGB Linear FP16)
/// 2. `(Rgb10a2Unorm, Bt2100Pq)` (HDR10 SMPTE ST.2084 PQ)
/// 3. `(Rgb10a2Unorm, Bt2100Hlg)` (BT.2100 HLG)
/// 4. Clean SDR `AgX` fallback `(Bgra8UnormSrgb/Rgba8UnormSrgb, Srgb)`
pub fn negotiate_hdr_swapchain(
    supported: &[(TextureFormat, SurfaceColorSpace)],
    hdr_info: Option<&DisplayHdrInfo>,
    prefer_hdr: bool,
) -> NegotiatedSwapchain {
    let (lum_peak, lum_sdr) =
        hdr_info
            .and_then(|info| info.luminance)
            .map_or((1000.0_f32, 203.0_f32), |lum| {
                (
                    lum.max_nits.unwrap_or(1000.0).max(100.0),
                    lum.sdr_white_nits.unwrap_or(203.0).clamp(80.0, 400.0),
                )
            });

    if prefer_hdr {
        if supported.contains(&(
            TextureFormat::Rgba16Float,
            SurfaceColorSpace::ExtendedSrgbLinear,
        )) {
            return NegotiatedSwapchain {
                format: TextureFormat::Rgba16Float,
                color_space: SurfaceColorSpace::ExtendedSrgbLinear,
                output_mode: HdrOutputMode::ScRgbLinearFp16,
                peak_nits: lum_peak,
                sdr_white_nits: lum_sdr,
            };
        }
        if supported.contains(&(TextureFormat::Rgb10a2Unorm, SurfaceColorSpace::Bt2100Pq)) {
            return NegotiatedSwapchain {
                format: TextureFormat::Rgb10a2Unorm,
                color_space: SurfaceColorSpace::Bt2100Pq,
                output_mode: HdrOutputMode::Hdr10Pq,
                peak_nits: lum_peak,
                sdr_white_nits: lum_sdr,
            };
        }
        if supported.contains(&(TextureFormat::Rgb10a2Unorm, SurfaceColorSpace::Bt2100Hlg)) {
            return NegotiatedSwapchain {
                format: TextureFormat::Rgb10a2Unorm,
                color_space: SurfaceColorSpace::Bt2100Hlg,
                output_mode: HdrOutputMode::HdrHlg,
                peak_nits: lum_peak,
                sdr_white_nits: lum_sdr,
            };
        }
    }

    let sdr_format =
        if supported.contains(&(TextureFormat::Bgra8UnormSrgb, SurfaceColorSpace::Srgb)) {
            TextureFormat::Bgra8UnormSrgb
        } else if supported.contains(&(TextureFormat::Rgba8UnormSrgb, SurfaceColorSpace::Srgb)) {
            TextureFormat::Rgba8UnormSrgb
        } else {
            supported
                .first()
                .map_or(TextureFormat::Bgra8UnormSrgb, |(fmt, _)| *fmt)
        };

    NegotiatedSwapchain {
        format: sdr_format,
        color_space: SurfaceColorSpace::Srgb,
        output_mode: HdrOutputMode::SdrAgx,
        peak_nits: 100.0,
        sdr_white_nits: 100.0,
    }
}

/// Probes the default high-performance `wgpu 30.0.2` adapter name headlessly.
pub fn probe_default_adapter_name() -> Option<String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .ok()?;
    let adapter = rt
        .block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?;
    Some(adapter.get_info().name)
}

/// Converts linear Rec.709 (linear sRGB) RGB into linear Rec.2020 (BT.2020 / BT.2100) primaries.
pub fn linear_rec709_to_rec2020(c: Vec3) -> Vec3 {
    Vec3::new(
        0.627_403_9 * c.x + 0.329_283 * c.y + 0.043_313_1 * c.z,
        0.069_097_3 * c.x + 0.919_540_4 * c.y + 0.011_362_3 * c.z,
        0.016_391_4 * c.x + 0.088_013_3 * c.y + 0.895_595_3 * c.z,
    )
}

/// Converts linear Rec.2020 RGB back into linear Rec.709 primaries.
pub fn linear_rec2020_to_rec709(c: Vec3) -> Vec3 {
    Vec3::new(
        1.660_491 * c.x - 0.587_641_1 * c.y - 0.072_849_9 * c.z,
        -0.124_550_5 * c.x + 1.132_899_9 * c.y - 0.008_349_4 * c.z,
        -0.018_150_8 * c.x - 0.100_578_9 * c.y + 1.118_729_7 * c.z,
    )
}

/// SMPTE ST.2084 Perceptual Quantizer (PQ) OETF: maps `[0.0, 1.0]` (`0..10_000 nits`) to `[0.0, 1.0]`.
pub fn pq_oetf(linear_norm: f32) -> f32 {
    const M1: f32 = 0.159_301_76;
    const M2: f32 = 78.843_75;
    const C1: f32 = 0.835_937_5;
    const C2: f32 = 18.851_563;
    const C3: f32 = 18.687_5;

    let y = linear_norm.clamp(0.0, 1.0);
    let ym1 = y.powf(M1);
    ((C1 + C2 * ym1) / (1.0 + C3 * ym1)).powf(M2)
}

/// Inverse SMPTE ST.2084 PQ EOTF: decodes `[0.0, 1.0]` PQ signal back to normalized linear `[0.0, 1.0]`.
pub fn pq_eotf(pq: f32) -> f32 {
    const M1: f32 = 0.159_301_76;
    const M2: f32 = 78.843_75;
    const C1: f32 = 0.835_937_5;
    const C2: f32 = 18.851_563;
    const C3: f32 = 18.687_5;

    let e = pq.clamp(0.0, 1.0);
    let ep = e.powf(1.0 / M2);
    let num = (ep - C1).max(0.0);
    let den = (C2 - C3 * ep).max(1e-7);
    (num / den).powf(1.0 / M1)
}

/// ARIB STD-B67 Hybrid Log-Gamma (HLG) OETF: maps relative scene luminance `[0.0, 1.0]` to `[0.0, 1.0]`.
pub fn hlg_oetf(linear: f32) -> f32 {
    const A: f32 = 0.178_832_77;
    const B: f32 = 0.284_668_92;
    const C: f32 = 0.559_910_7;

    let e = linear.max(0.0);
    if e <= 1.0 / 12.0 {
        (3.0 * e).sqrt()
    } else {
        (A * (12.0 * e - B).ln() + C).clamp(0.0, 1.0)
    }
}

/// Polynomial `AgX` contrast curve mapping linear HDR scene RGB cleanly into `[0.0, 1.0]` SDR.
pub fn agx_tonemap_sdr(rgb: Vec3) -> Vec3 {
    const MIN_EV: f32 = -12.473_93;
    const MAX_EV: f32 = 4.026_069;

    let safe = rgb.max(Vec3::splat(1e-6));
    let t = Vec3::new(
        (safe.x.log2().clamp(MIN_EV, MAX_EV) - MIN_EV) / (MAX_EV - MIN_EV),
        (safe.y.log2().clamp(MIN_EV, MAX_EV) - MIN_EV) / (MAX_EV - MIN_EV),
        (safe.z.log2().clamp(MIN_EV, MAX_EV) - MIN_EV) / (MAX_EV - MIN_EV),
    );
    let t2 = t * t;
    let t4 = t2 * t2;
    let curved =
        15.5 * t4 * t2 - 40.14 * t4 * t + 31.96 * t4 - 6.868 * t2 * t + 0.4298 * t2 + 0.1191 * t
            - Vec3::splat(0.00232);
    curved.clamp(Vec3::ZERO, Vec3::ONE)
}

/// Soft-shoulder roll-off protecting saturated highlights against abrupt display clipping above
/// `peak_nits`.
pub fn hdr_peak_shoulder(rgb: Vec3, peak_nits: f32, sdr_white_nits: f32) -> Vec3 {
    let max_ratio = (peak_nits / sdr_white_nits.max(80.0)).max(1.0);
    let lum = rgb.dot(Vec3::new(0.2126, 0.7152, 0.0722)).max(1e-5);
    let knee = max_ratio * 0.75;
    if lum <= knee {
        return rgb;
    }
    let excess = lum - knee;
    let compressed = knee + (max_ratio - knee) * (excess / (excess + (max_ratio - knee)));
    rgb * (compressed / lum)
}
