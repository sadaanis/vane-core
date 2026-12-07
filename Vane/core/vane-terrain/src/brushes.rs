//! Non-destructive terrain stamps, thermal talus relaxation, and particle hydraulic erosion.

use glam::Vec2;

use crate::clipmap::TerrainCell128;

/// Sculpting stamp brush operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TerrainStampKind {
    /// Additive smooth dome raise.
    Raise,
    /// Subtractive smooth depression carve.
    Lower,
    /// Smoothly blends height toward `target_y_m`.
    Flatten {
        /// Target elevation in meters.
        target_y_m: f32,
    },
    /// Exponential crater rim + bowl profile.
    Crater,
}

/// Non-destructive terrain sculpt stamp applied cleanly across `TerrainCell128`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainStamp {
    /// Cell-local brush center `(x, z)` in meters inside `[0, 128]`.
    pub center_xz: Vec2,
    /// Influence radius in meters.
    pub radius_m: f32,
    /// Vertical amplitude or blend strength (`[0, 1]` for Flatten, meters for Raise/Lower/Crater).
    pub strength: f32,
    /// Operation mode.
    pub kind: TerrainStampKind,
}

/// Applies `stamp` smoothly over `cell`.
pub fn apply_stamp(cell: &mut TerrainCell128, stamp: &TerrainStamp) {
    if stamp.radius_m <= 0.0 || !stamp.strength.is_finite() {
        return;
    }
    let spacing = cell.sample_spacing_m();
    let r = stamp.radius_m;

    for gz in 0..cell.grid_res {
        for gx in 0..cell.grid_res {
            #[allow(clippy::cast_precision_loss)]
            let px = (gx as f32) * spacing;
            #[allow(clippy::cast_precision_loss)]
            let pz = (gz as f32) * spacing;
            let dist = Vec2::new(px, pz).distance(stamp.center_xz);
            if dist >= r {
                continue;
            }
            let norm = (dist / r).clamp(0.0, 1.0);
            let smooth = (1.0 - norm * norm).powi(2);
            let cur = cell.get_height(gx, gz);
            let next = match stamp.kind {
                TerrainStampKind::Raise => cur + stamp.strength * smooth,
                TerrainStampKind::Lower => cur - stamp.strength * smooth,
                TerrainStampKind::Flatten { target_y_m } => {
                    let alpha = (stamp.strength * smooth).clamp(0.0, 1.0);
                    cur + (target_y_m - cur) * alpha
                }
                TerrainStampKind::Crater => {
                    let rim = if norm > 0.65 {
                        ((1.0 - norm) / 0.35) * 0.25
                    } else {
                        -((1.0 - (norm / 0.65).powi(2)) * 1.0)
                    };
                    cur + stamp.strength * rim
                }
            };
            cell.set_height(gx, gz, next);
        }
    }
}

/// Relaxes steep slopes exceeding `talus_height_m` per grid step via iterative thermal erosion.
pub fn apply_thermal_erosion(cell: &mut TerrainCell128, talus_height_m: f32, iterations: usize) {
    let res = cell.grid_res;
    if res < 3 {
        return;
    }
    let mut next = cell.heights.clone();
    let talus = talus_height_m.max(0.01);

    for _ in 0..iterations {
        next.copy_from_slice(&cell.heights);
        for gz in 1..(res - 1) {
            for gx in 1..(res - 1) {
                let c = cell.get_height(gx, gz);
                let neighbors = [(gx - 1, gz), (gx + 1, gz), (gx, gz - 1), (gx, gz + 1)];
                let mut total_excess = 0.0_f32;
                let mut max_excess = 0.0_f32;
                let mut diffs = [0.0_f32; 4];

                for (i, &(nx, nz)) in neighbors.iter().enumerate() {
                    let d = c - cell.get_height(nx, nz);
                    if d > talus {
                        let ex = d - talus;
                        diffs[i] = ex;
                        total_excess += ex;
                        if ex > max_excess {
                            max_excess = ex;
                        }
                    }
                }

                if total_excess > 0.0 {
                    let move_amount = 0.4 * max_excess;
                    next[gz * res + gx] -= move_amount;
                    for (i, &(nx, nz)) in neighbors.iter().enumerate() {
                        if diffs[i] > 0.0 {
                            next[nz * res + nx] += move_amount * (diffs[i] / total_excess);
                        }
                    }
                }
            }
        }
        cell.heights.copy_from_slice(&next);
    }
}

/// Simulates `droplets` deterministic raindrop particles carving gullies & depositing sediment.
#[allow(clippy::similar_names)]
pub fn apply_hydraulic_erosion(cell: &mut TerrainCell128, droplets: usize, seed: u64) {
    let res = cell.grid_res;
    if res < 4 {
        return;
    }
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    #[allow(clippy::cast_precision_loss)]
    let max_coord = (res - 2) as f32;

    for _ in 0..droplets {
        let mut px = 1.0 + next_unit_f32(&mut rng) * (max_coord - 1.0);
        let mut pz = 1.0 + next_unit_f32(&mut rng) * (max_coord - 1.0);
        let mut dir_x = 0.0_f32;
        let mut dir_z = 0.0_f32;
        let mut speed = 1.0_f32;
        let mut water = 1.0_f32;
        let mut sediment = 0.0_f32;

        for _ in 0..32 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let gx = (px.floor() as usize).clamp(1, res - 2);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let gz = (pz.floor() as usize).clamp(1, res - 2);

            let h00 = cell.get_height(gx, gz);
            let h10 = cell.get_height(gx + 1, gz);
            let h01 = cell.get_height(gx, gz + 1);
            let h11 = cell.get_height(gx + 1, gz + 1);
            let tx = px - px.floor();
            let tz = pz - pz.floor();

            let grad_x = (h10 - h00) * (1.0 - tz) + (h11 - h01) * tz;
            let grad_z = (h01 - h00) * (1.0 - tx) + (h11 - h10) * tx;

            dir_x = dir_x * 0.25 - grad_x * 0.75;
            dir_z = dir_z * 0.25 - grad_z * 0.75;
            let len = (dir_x * dir_x + dir_z * dir_z).sqrt();
            if len < 1e-5 {
                break;
            }
            dir_x /= len;
            dir_z /= len;

            let old_h = (h00 + (h10 - h00) * tx) * (1.0 - tz) + (h01 + (h11 - h01) * tx) * tz;
            px = (px + dir_x).clamp(1.0, max_coord);
            pz = (pz + dir_z).clamp(1.0, max_coord);

            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let ngx = (px.floor() as usize).clamp(0, res - 1);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let ngz = (pz.floor() as usize).clamp(0, res - 1);
            let new_h = cell.get_height(ngx, ngz);
            let delta_h = new_h - old_h;

            let capacity = ((-delta_h) * speed * water * 4.0).max(0.01);
            if sediment > capacity || delta_h > 0.0 {
                let deposit = if delta_h > 0.0 {
                    delta_h.min(sediment)
                } else {
                    (sediment - capacity) * 0.3
                };
                sediment -= deposit;
                cell.set_height(gx, gz, cell.get_height(gx, gz) + deposit);
            } else {
                let erode = ((capacity - sediment) * 0.25).min(-delta_h.min(0.0) + 0.02);
                sediment += erode;
                cell.set_height(gx, gz, cell.get_height(gx, gz) - erode);
            }

            speed = (speed * speed + (-delta_h).max(0.0) * 4.0).sqrt();
            water *= 0.96;
        }
    }
}

fn next_unit_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    #[allow(clippy::cast_precision_loss)]
    {
        ((z >> 40) as f32) / 16_777_216.0
    }
}
