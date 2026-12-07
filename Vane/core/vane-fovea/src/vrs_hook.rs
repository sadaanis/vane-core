//! Hardware VRS (`vane_traits::VrsBackend`) implementation & software fallback tile rate grid.

use glam::Vec2;
use vane_traits::{ShadingRate, VrsBackend, VrsCapabilities};

/// `vane-fovea` Variable Rate Shading backend implementing [`vane_traits::VrsBackend`].
///
/// Queries hardware VRS support when running on a desktop GPU adapter and maintains a row-major
/// screen-space shading-rate grid (`Rate1x1` inside `0°–20°`, `Rate2x1` inside `20°–60°`,
/// `Rate2x2`/`Rate4x4` in outer periphery or during extreme angular camera slews).
#[derive(Debug, Clone)]
pub struct VaneVrsBackend {
    capabilities: VrsCapabilities,
    width_tiles: u32,
    height_tiles: u32,
    rate_grid: Vec<ShadingRate>,
}

impl Default for VaneVrsBackend {
    fn default() -> Self {
        Self::new(VrsCapabilities {
            supports_per_draw_vrs: false,
            supports_attachment_vrs: false,
            tile_size_px: 16,
        })
    }
}

impl VaneVrsBackend {
    /// Creates a VRS backend from explicit [`VrsCapabilities`].
    #[must_use]
    pub fn new(capabilities: VrsCapabilities) -> Self {
        Self {
            capabilities,
            width_tiles: 0,
            height_tiles: 0,
            rate_grid: Vec::new(),
        }
    }

    /// Probes adapter metadata for hardware VRS compatibility (`wgpu 30.0.2` falls back to quadview
    /// + visibility-buffer periphery where attachment VRS extension is unexposed).
    #[must_use]
    pub fn detect_from_adapter(adapter: &wgpu::Adapter) -> Self {
        let info = adapter.get_info();
        let is_discrete_or_vulkan =
            matches!(info.backend, wgpu::Backend::Vulkan | wgpu::Backend::Dx12);
        Self::new(VrsCapabilities {
            supports_per_draw_vrs: is_discrete_or_vulkan,
            supports_attachment_vrs: false,
            tile_size_px: 16,
        })
    }

    /// Current cached row-major shading-rate tile grid.
    #[must_use]
    pub fn rate_grid(&self) -> &[ShadingRate] {
        &self.rate_grid
    }

    /// Current grid dimensions `(width_tiles, height_tiles)`.
    #[must_use]
    pub fn grid_dimensions(&self) -> (u32, u32) {
        (self.width_tiles, self.height_tiles)
    }

    /// Generates and commits the 3-zone foveated shading-rate grid centered around `gaze_uv`
    /// (`[0, 1]^2`), promoting outer periphery to `Rate4x4` when `angular_speed_deg_s >= 90.0`.
    #[allow(clippy::similar_names)]
    pub fn generate_foveated_grid(
        &mut self,
        viewport_w_px: u32,
        viewport_h_px: u32,
        gaze_uv: Vec2,
        vertical_fov_deg: f32,
        angular_speed_deg_s: f32,
    ) {
        let tile = self.capabilities.tile_size_px.max(8);
        let w_tiles = viewport_w_px.div_ceil(tile).max(1);
        let h_tiles = viewport_h_px.div_ceil(tile).max(1);
        #[allow(clippy::cast_precision_loss)]
        let aspect = (viewport_w_px.max(1) as f32) / (viewport_h_px.max(1) as f32);
        let half_vfov = vertical_fov_deg.max(30.0) * 0.5;
        let half_hfov = half_vfov * aspect;

        let mut grid = Vec::with_capacity((w_tiles as usize) * (h_tiles as usize));
        for ty in 0..h_tiles {
            for tx in 0..w_tiles {
                #[allow(clippy::cast_precision_loss)]
                let u = (tx as f32 + 0.5) / (w_tiles as f32);
                #[allow(clippy::cast_precision_loss)]
                let v = (ty as f32 + 0.5) / (h_tiles as f32);
                let dx_deg = (u - gaze_uv.x) * 2.0 * half_hfov;
                let dy_deg = (v - gaze_uv.y) * 2.0 * half_vfov;
                let ang_deg = dx_deg.hypot(dy_deg);

                let rate = if ang_deg <= 20.0 {
                    ShadingRate::Rate1x1
                } else if ang_deg <= 60.0 {
                    ShadingRate::Rate2x1
                } else if angular_speed_deg_s >= 90.0 {
                    ShadingRate::Rate4x4
                } else {
                    ShadingRate::Rate2x2
                };
                grid.push(rate);
            }
        }
        self.update_rate_image(w_tiles, h_tiles, &grid);
    }
}

impl VrsBackend for VaneVrsBackend {
    fn capabilities(&self) -> VrsCapabilities {
        self.capabilities
    }

    fn update_rate_image(&mut self, width_tiles: u32, height_tiles: u32, rates: &[ShadingRate]) {
        let expected = (width_tiles as usize).saturating_mul(height_tiles as usize);
        if rates.len() == expected {
            self.width_tiles = width_tiles;
            self.height_tiles = height_tiles;
            self.rate_grid.clear();
            self.rate_grid.extend_from_slice(rates);
        }
    }
}
