//! Native Linux Vulkan / Wayland `wp_color_management_v1` HDR capability probe.

use vane_render::{
    HdrOutputMode, NegotiatedSwapchain, negotiate_hdr_swapchain, probe_default_adapter_name,
};
use wgpu::{SurfaceColorSpace, TextureFormat};

/// Result of probing the native Linux Vulkan / Wayland display HDR stack.
#[derive(Debug, Clone)]
pub struct LinuxHdrProbeReport {
    /// Whether `WAYLAND_DISPLAY` is active in the current desktop session.
    pub wayland_session: bool,
    /// Whether HDR WSI / compositor flags (`ENABLE_HDR_WSI` / `KWIN_HDR`) are enabled.
    pub hdr_wsi_requested: bool,
    /// Selected Vulkan/Mesa GPU adapter name (if available).
    pub gpu_adapter_name: Option<String>,
    /// Negotiated swapchain output format & color space.
    pub negotiated: NegotiatedSwapchain,
}

/// Probes native Linux Vulkan/Wayland HDR environment and negotiates an initial swapchain profile.
pub fn probe_linux_hdr_display(prefer_hdr: bool) -> LinuxHdrProbeReport {
    let wayland_session = std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
    let hdr_wsi_requested = std::env::var("ENABLE_HDR_WSI").is_ok_and(|v| v == "1")
        || std::env::var("KWIN_HDR").is_ok_and(|v| v == "1")
        || std::env::var("DXVK_HDR").is_ok_and(|v| v == "1");

    let gpu_adapter_name = probe_default_adapter_name();

    let mut supported = vec![(TextureFormat::Bgra8UnormSrgb, SurfaceColorSpace::Srgb)];
    if hdr_wsi_requested {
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

    let negotiated = negotiate_hdr_swapchain(&supported, None, prefer_hdr && hdr_wsi_requested);
    LinuxHdrProbeReport {
        wayland_session,
        hdr_wsi_requested,
        gpu_adapter_name,
        negotiated,
    }
}

/// Formats a concise one-line diagnostic tag for Linux client startup logs.
pub fn format_hdr_summary(report: &LinuxHdrProbeReport) -> &'static str {
    match report.negotiated.output_mode {
        HdrOutputMode::ScRgbLinearFp16 => "vk-ext-scrgb-fp16",
        HdrOutputMode::Hdr10Pq => "vk-ext-hdr10-pq",
        HdrOutputMode::HdrHlg => "vk-ext-hdr-hlg",
        HdrOutputMode::SdrAgx => "sdr-agx-srgb",
    }
}
