//! 8-layer triplanar height-blended PBR terrain splatmap storage and brush painting.

use crate::clipmap::TERRAIN_CELL_EDGE_M;

/// Maximum PBR material layers supported per terrain cell.
pub const TERRAIN_SPLAT_LAYERS: usize = 8;

/// 8-layer weight map matching a [`super::TerrainCell128`] sample grid.
#[derive(Debug, Clone)]
pub struct TerrainSplatCell {
    /// Grid resolution per edge (`grid_res >= 2`).
    pub grid_res: usize,
    /// Normalized per-sample 8-layer weights (`sum == 1.0`).
    pub weights: Vec<[f32; TERRAIN_SPLAT_LAYERS]>,
}

impl TerrainSplatCell {
    /// Creates a splat cell initialized 100% to `base_layer` (`0..8`).
    pub fn new(grid_res: usize, base_layer: usize) -> Self {
        let res = grid_res.max(2);
        let mut init = [0.0_f32; TERRAIN_SPLAT_LAYERS];
        init[base_layer.min(TERRAIN_SPLAT_LAYERS - 1)] = 1.0;
        Self {
            grid_res: res,
            weights: vec![init; res * res],
        }
    }

    /// Reads the normalized 8-layer weights at `(gx, gz)`.
    pub fn get_weights(&self, gx: usize, gz: usize) -> [f32; TERRAIN_SPLAT_LAYERS] {
        let x = gx.min(self.grid_res - 1);
        let z = gz.min(self.grid_res - 1);
        self.weights[z * self.grid_res + x]
    }

    /// Paints `layer` smoothly into a circular brush footprint inside `[0, 128] m` and renormalizes.
    pub fn paint_brush(
        &mut self,
        local_x: f32,
        local_z: f32,
        layer: usize,
        radius_m: f32,
        strength: f32,
    ) {
        if layer >= TERRAIN_SPLAT_LAYERS || radius_m <= 0.0 || strength <= 0.0 {
            return;
        }
        #[allow(clippy::cast_precision_loss)]
        let spacing = TERRAIN_CELL_EDGE_M / ((self.grid_res - 1) as f32);
        let r_sq = radius_m * radius_m;
        let clamped_s = strength.clamp(0.0, 1.0);

        for gz in 0..self.grid_res {
            for gx in 0..self.grid_res {
                #[allow(clippy::cast_precision_loss)]
                let px = (gx as f32) * spacing;
                #[allow(clippy::cast_precision_loss)]
                let pz = (gz as f32) * spacing;
                let dist_sq = (px - local_x).powi(2) + (pz - local_z).powi(2);
                if dist_sq <= r_sq {
                    let falloff = 1.0 - (dist_sq.sqrt() / radius_m);
                    let w = &mut self.weights[gz * self.grid_res + gx];
                    w[layer] += falloff * clamped_s;
                    normalize_weights(w);
                }
            }
        }
    }
}

fn normalize_weights(weights: &mut [f32; TERRAIN_SPLAT_LAYERS]) {
    let sum: f32 = weights.iter().map(|v| v.max(0.0)).sum();
    if sum > 1e-6 {
        for v in weights.iter_mut() {
            *v = v.max(0.0) / sum;
        }
    } else {
        *weights = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    }
}

/// Evaluates sharp height-based PBR splat blending across 8 layers (`crisp pebbles/sand seams`).
pub fn evaluate_height_blend(
    weights: [f32; TERRAIN_SPLAT_LAYERS],
    layer_heights: [f32; TERRAIN_SPLAT_LAYERS],
    depth: f32,
) -> [f32; TERRAIN_SPLAT_LAYERS] {
    let d = depth.max(1e-3);
    let mut scores = [0.0_f32; TERRAIN_SPLAT_LAYERS];
    let mut max_score = f32::NEG_INFINITY;

    for i in 0..TERRAIN_SPLAT_LAYERS {
        let s = if weights[i] > 1e-4 {
            weights[i] + layer_heights[i]
        } else {
            f32::NEG_INFINITY
        };
        scores[i] = s;
        if s > max_score {
            max_score = s;
        }
    }

    let cutoff = max_score - d;
    let mut out = [0.0_f32; TERRAIN_SPLAT_LAYERS];
    for i in 0..TERRAIN_SPLAT_LAYERS {
        out[i] = (scores[i] - cutoff).max(0.0);
    }
    normalize_weights(&mut out);
    out
}
