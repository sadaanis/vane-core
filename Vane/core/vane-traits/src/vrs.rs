//! Forward-compatible Variable Rate Shading (VRS) trait hook for `vane-fovea`.
//!
//! Decouples `vane-fovea`'s 3-zone foveated rendering pass from future `wgpu` VRS extensions
//! while running cleanly via multi-resolution / visibility-buffer periphery shading today.

/// Per-tile shading rate granularity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShadingRate {
    /// Full `1x1` pixel shading (Foveal Core `0°–20°`).
    Rate1x1,
    /// Horizontal `2x1` or vertical `1x2` coarse shading (Mid-Periphery `20°–60°`).
    Rate2x1,
    /// `2x2` coarse shading (Outer Periphery `> 60°`).
    Rate2x2,
    /// `4x4` ultra-coarse shading for extreme peripheral slews.
    Rate4x4,
}

/// Hardware VRS capability descriptor reported by the active GPU adapter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VrsCapabilities {
    /// True if Tier-1 per-draw VRS is supported.
    pub supports_per_draw_vrs: bool,
    /// True if Tier-2 screen-space shading-rate image attachments are supported.
    pub supports_attachment_vrs: bool,
    /// Tile size in pixels (typically `8` or `16`) when attachment VRS is available.
    pub tile_size_px: u32,
}

/// Forward-compatible backend hook for hardware Variable Rate Shading in `wgpu`.
pub trait VrsBackend: Send + Sync {
    /// Queries hardware VRS support on the current adapter.
    fn capabilities(&self) -> VrsCapabilities;

    /// Updates the screen-space shading-rate grid (row-major tiles matching `tile_size_px`).
    fn update_rate_image(&mut self, width_tiles: u32, height_tiles: u32, rates: &[ShadingRate]);
}
