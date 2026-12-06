//! Native Windows DXGI `IDXGIOutput6` peak luminance & EDR headroom probe.

use vane_render::{
    HdrOutputMode, NegotiatedSwapchain, negotiate_hdr_swapchain, probe_default_adapter_name,
};
use wgpu::{SurfaceColorSpace, TextureFormat};

/// Result of probing the Windows DX12/DXGI monitor HDR metadata and `wgpu::DisplayHdrInfo`.
#[derive(Debug, Clone)]
pub struct WindowsHdrProbeReport {
    /// Active DX12/Vulkan GPU adapter name.
    pub gpu_adapter_name: Option<String>,
    /// Negotiated swapchain format, color space (`ExtendedSrgbLinear` / `Bt2100Pq`), and peak nits.
    pub negotiated: NegotiatedSwapchain,
}

/// Evaluates DXGI `IDXGIOutput6`-compatible `DisplayHdrInfo` (when exposed by a live surface)
/// and selects Windows scRGB FP16 / HDR10 PQ / SDR `AgX` output mode.
pub fn probe_windows_hdr_display(
    hdr_info: Option<&wgpu::DisplayHdrInfo>,
    prefer_hdr: bool,
) -> WindowsHdrProbeReport {
    let gpu_adapter_name = probe_default_adapter_name();

    let has_hdr_nits = hdr_info
        .and_then(|info| info.luminance)
        .and_then(|lum| lum.max_nits)
        .is_some_and(|nits| nits > 200.0);

    let mut supported = vec![(TextureFormat::Bgra8UnormSrgb, SurfaceColorSpace::Srgb)];
    if has_hdr_nits || prefer_hdr {
        supported.insert(
            0,
            (
                TextureFormat::Rgba16Float,
                SurfaceColorSpace::ExtendedSrgbLinear,
            ),
        );
        supported.insert(
            1,
            (TextureFormat::Rgb10a2Unorm, SurfaceColorSpace::Bt2100Pq),
        );
    }

    let negotiated = negotiate_hdr_swapchain(&supported, hdr_info, prefer_hdr);
    WindowsHdrProbeReport {
        gpu_adapter_name,
        negotiated,
    }
}

/// Returns a concise diagnostic string describing the selected Windows display pipeline.
pub fn format_windows_hdr_summary(report: &WindowsHdrProbeReport) -> &'static str {
    match report.negotiated.output_mode {
        HdrOutputMode::ScRgbLinearFp16 => "dxgi-scrgb-fp16",
        HdrOutputMode::Hdr10Pq => "dxgi-hdr10-pq",
        HdrOutputMode::HdrHlg => "dxgi-hdr-hlg",
        HdrOutputMode::SdrAgx => "sdr-agx-srgb",
    }
}
