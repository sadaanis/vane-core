//! Adobe `.cube` 3D LUT parser, trilinear evaluator, identity RMSE validator, and FP16 GPU packer.

use glam::Vec3;
use half::f16;
use thiserror::Error;

/// Errors returned while parsing or constructing a [`CubeLut3d`].
#[derive(Debug, Error)]
pub enum CubeLutError {
    /// `LUT_3D_SIZE` was missing, outside `2..=65`, or non-integer.
    #[error("invalid LUT_3D_SIZE: {0}")]
    InvalidSize(String),
    /// A `DOMAIN_MIN` or `DOMAIN_MAX` line was malformed or inverted.
    #[error("invalid LUT domain: {0}")]
    InvalidDomain(String),
    /// A triplet line could not be parsed or contained non-finite floats.
    #[error("invalid .cube triplet at line {line}: {detail}")]
    InvalidEntry {
        /// 1-based line number in the `.cube` source.
        line: usize,
        /// Parse failure detail.
        detail: String,
    },
    /// Number of parsed RGB triplets did not equal `size^3`.
    #[error("expected {expected} RGB triplets for size {size}, got {actual}")]
    EntryCountMismatch {
        /// Declared cube edge resolution `N`.
        size: usize,
        /// Expected `N^3` count.
        expected: usize,
        /// Observed count.
        actual: usize,
    },
}

/// Parsed 3D Color Lookup Table (`N x N x N`) conforming to the Adobe `.cube` specification.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeLut3d {
    /// Optional `TITLE` metadata string.
    pub title: Option<String>,
    /// Cube lattice edge resolution (`2..=65`).
    pub size: usize,
    /// Normalized input minimum corner (usually `Vec3::ZERO`).
    pub domain_min: Vec3,
    /// Normalized input maximum corner (usually `Vec3::ONE`).
    pub domain_max: Vec3,
    /// Flattened RGB entries ordered with Red varying fastest (`r + g * N + b * N * N`).
    pub data: Vec<Vec3>,
}

impl CubeLut3d {
    /// Generates an exact identity `size x size x size` 3D LUT over `[0.0, 1.0]^3`.
    ///
    /// # Errors
    /// Returns [`CubeLutError::InvalidSize`] if `size` is outside `2..=65`.
    pub fn identity(size: usize) -> Result<Self, CubeLutError> {
        if !(2..=65).contains(&size) {
            return Err(CubeLutError::InvalidSize(format!(
                "{size} must be inside 2..=65"
            )));
        }
        let total = size * size * size;
        let mut data = Vec::with_capacity(total);
        #[allow(clippy::cast_precision_loss)]
        let denom = (size - 1) as f32;

        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    #[allow(clippy::cast_precision_loss)]
                    data.push(Vec3::new(
                        (r as f32) / denom,
                        (g as f32) / denom,
                        (b as f32) / denom,
                    ));
                }
            }
        }

        Ok(Self {
            title: Some("Vane Identity LUT".to_owned()),
            size,
            domain_min: Vec3::ZERO,
            domain_max: Vec3::ONE,
            data,
        })
    }

    /// Parses an Adobe `.cube` 3D LUT file.
    ///
    /// # Errors
    /// Returns [`CubeLutError`] on missing/invalid size, malformed domain, non-finite data, or
    /// mismatched entry count.
    pub fn parse(source: &str) -> Result<Self, CubeLutError> {
        let mut title: Option<String> = None;
        let mut size: Option<usize> = None;
        let mut domain_min = Vec3::ZERO;
        let mut domain_max = Vec3::ONE;
        let mut data = Vec::new();

        for (zero_idx, raw_line) in source.lines().enumerate() {
            let line_no = zero_idx + 1;
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("TITLE") {
                title = Some(rest.trim().trim_matches('"').to_owned());
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("LUT_3D_SIZE") {
                let parsed: usize = rest
                    .trim()
                    .parse()
                    .map_err(|err| CubeLutError::InvalidSize(format!("{err}")))?;
                if !(2..=65).contains(&parsed) {
                    return Err(CubeLutError::InvalidSize(format!(
                        "{parsed} must be inside 2..=65"
                    )));
                }
                size = Some(parsed);
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("DOMAIN_MIN") {
                domain_min = parse_vec3_line(rest, line_no)?;
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("DOMAIN_MAX") {
                domain_max = parse_vec3_line(rest, line_no)?;
                continue;
            }
            if trimmed.starts_with("LUT_1D_SIZE") || trimmed.starts_with("LUT_3D_INPUT_RANGE") {
                continue;
            }

            data.push(parse_vec3_line(trimmed, line_no)?);
        }

        let size =
            size.ok_or_else(|| CubeLutError::InvalidSize("missing LUT_3D_SIZE".to_owned()))?;
        if (domain_max - domain_min).min_element() <= 1e-6 {
            return Err(CubeLutError::InvalidDomain(
                "DOMAIN_MAX must exceed DOMAIN_MIN on all axes".to_owned(),
            ));
        }

        let expected = size * size * size;
        if data.len() != expected {
            return Err(CubeLutError::EntryCountMismatch {
                size,
                expected,
                actual: data.len(),
            });
        }

        Ok(Self {
            title,
            size,
            domain_min,
            domain_max,
            data,
        })
    }

    /// Evaluates trilinearly interpolated output RGB for normalized input `rgb`.
    pub fn sample_trilinear(&self, rgb: Vec3) -> Vec3 {
        let span = self.domain_max - self.domain_min;
        let uvw = ((rgb - self.domain_min) / span).clamp(Vec3::ZERO, Vec3::ONE);
        #[allow(clippy::cast_precision_loss)]
        let max_idx = (self.size - 1) as f32;
        let scaled = uvw * max_idx;

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let x0 = (scaled.x.floor() as usize).min(self.size - 1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let y0 = (scaled.y.floor() as usize).min(self.size - 1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let z0 = (scaled.z.floor() as usize).min(self.size - 1);

        let x1 = (x0 + 1).min(self.size - 1);
        let y1 = (y0 + 1).min(self.size - 1);
        let z1 = (z0 + 1).min(self.size - 1);

        let fx = scaled.x - scaled.x.floor();
        let fy = scaled.y - scaled.y.floor();
        let fz = scaled.z - scaled.z.floor();

        let c000 = self.at(x0, y0, z0);
        let c100 = self.at(x1, y0, z0);
        let c010 = self.at(x0, y1, z0);
        let c110 = self.at(x1, y1, z0);
        let c001 = self.at(x0, y0, z1);
        let c101 = self.at(x1, y0, z1);
        let c011 = self.at(x0, y1, z1);
        let c111 = self.at(x1, y1, z1);

        let lerp_x00 = c000.lerp(c100, fx);
        let lerp_x10 = c010.lerp(c110, fx);
        let lerp_x01 = c001.lerp(c101, fx);
        let lerp_x11 = c011.lerp(c111, fx);

        let lerp_y0 = lerp_x00.lerp(lerp_x10, fy);
        let lerp_y1 = lerp_x01.lerp(lerp_x11, fy);
        lerp_y0.lerp(lerp_y1, fz)
    }

    /// Computes Root-Mean-Square Error against an exact identity transform across
    /// `samples_per_axis^3` points in `[domain_min, domain_max]`.
    pub fn identity_rmse(&self, samples_per_axis: usize) -> f32 {
        let steps = samples_per_axis.max(2);
        let mut sq_sum = 0.0_f64;
        let mut count = 0_usize;
        #[allow(clippy::cast_precision_loss)]
        let denom = (steps - 1) as f32;

        for b in 0..steps {
            for g in 0..steps {
                for r in 0..steps {
                    #[allow(clippy::cast_precision_loss)]
                    let uvw = Vec3::new((r as f32) / denom, (g as f32) / denom, (b as f32) / denom);
                    let input = self.domain_min + uvw * (self.domain_max - self.domain_min);
                    let out = self.sample_trilinear(input);
                    sq_sum += f64::from((out - input).length_squared());
                    count += 3;
                }
            }
        }
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        {
            (sq_sum / (count as f64)).sqrt() as f32
        }
    }

    /// Packs the 3D LUT entries as `Rgba16Float` bytes suitable for GPU 3D texture upload.
    pub fn to_rgba16f_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.data.len() * 8);
        let one = f16::from_f32(1.0).to_le_bytes();
        for c in &self.data {
            out.extend_from_slice(&f16::from_f32(c.x).to_le_bytes());
            out.extend_from_slice(&f16::from_f32(c.y).to_le_bytes());
            out.extend_from_slice(&f16::from_f32(c.z).to_le_bytes());
            out.extend_from_slice(&one);
        }
        out
    }

    fn at(&self, x: usize, y: usize, z: usize) -> Vec3 {
        self.data[x + y * self.size + z * self.size * self.size]
    }
}

fn parse_vec3_line(line: &str, line_no: usize) -> Result<Vec3, CubeLutError> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() != 3 {
        return Err(CubeLutError::InvalidEntry {
            line: line_no,
            detail: format!("expected 3 floats, found {}", parts.len()),
        });
    }
    let x: f32 = parts[0].parse().map_err(|err| CubeLutError::InvalidEntry {
        line: line_no,
        detail: format!("bad R float: {err}"),
    })?;
    let y: f32 = parts[1].parse().map_err(|err| CubeLutError::InvalidEntry {
        line: line_no,
        detail: format!("bad G float: {err}"),
    })?;
    let z: f32 = parts[2].parse().map_err(|err| CubeLutError::InvalidEntry {
        line: line_no,
        detail: format!("bad B float: {err}"),
    })?;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(CubeLutError::InvalidEntry {
            line: line_no,
            detail: "non-finite float in .cube LUT".to_owned(),
        });
    }
    Ok(Vec3::new(x, y, z))
}
