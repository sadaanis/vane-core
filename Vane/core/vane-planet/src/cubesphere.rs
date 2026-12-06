//! Deterministic 6-face Cube-Sphere Quadtree LOD terrain, biome splatting, and prop instancing.
//!
//! All surface height evaluations use bit-exact 32-bit integer lattice hashing and IEEE-754 `f32`
//! operations matching `shaders/cubesphere_lod.wgsl` and `Vane/voidbreaker` `MoonBit` guests.

use glam::{DVec3, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// Canonical Voidbreaker planetary biome archetypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum PlanetBiome {
    /// Terraced mesas & deep rocky canyons.
    AridCanyon = 0,
    /// Rolling island chains rising above sea-level.
    OceanicArchipelago = 1,
    /// Steep ridged basalt spires & calderas.
    VolcanicBasalt = 2,
    /// Smooth cratered ice plains & tectonic fracture ridges.
    IceMoon = 3,
}

impl PlanetBiome {
    /// Returns the numeric shader identifier (`0..=3`).
    pub const fn shader_id(self) -> u32 {
        self as u32
    }

    /// Maps an arbitrary `u64` selector deterministically to one of the 4 biomes.
    pub const fn from_selector(v: u64) -> Self {
        match v % 4 {
            0 => Self::AridCanyon,
            1 => Self::OceanicArchipelago,
            2 => Self::VolcanicBasalt,
            _ => Self::IceMoon,
        }
    }
}

/// Six cube faces of a procedural planet (`+X, -X, +Y, -Y, +Z, -Z`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum CubeFace {
    /// `+X` face.
    PosX = 0,
    /// `-X` face.
    NegX = 1,
    /// `+Y` face.
    PosY = 2,
    /// `-Y` face.
    NegY = 3,
    /// `+Z` face.
    PosZ = 4,
    /// `-Z` face.
    NegZ = 5,
}

impl CubeFace {
    /// All six cube faces in canonical order.
    pub const ALL: [Self; 6] = [
        Self::PosX,
        Self::NegX,
        Self::PosY,
        Self::NegY,
        Self::PosZ,
        Self::NegZ,
    ];

    /// Returns the numeric face index (`0..=5`).
    pub const fn index(self) -> u32 {
        self as u32
    }
}

/// Planetary terrain descriptor shared by CPU quadtree LOD, WGSL compute, and physics patches.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlanetTerrainSpec {
    /// Deterministic 64-bit planetary seed.
    pub seed: u64,
    /// Mean rocky sphere radius in meters (typically `8_000.0..=16_000.0`).
    pub radius_m: f32,
    /// Peak terrain relief amplitude in meters.
    pub amplitude_m: f32,
    /// Primary spatial noise frequency over the unit sphere.
    pub noise_freq: f32,
    /// Planet biome archetype.
    pub biome: PlanetBiome,
}

impl PlanetTerrainSpec {
    /// Returns the canonical 32-bit `(seed_lo, seed_hi)` pair passed to WGSL uniforms.
    #[allow(clippy::cast_possible_truncation)]
    pub const fn seed_words(self) -> (u32, u32) {
        (self.seed as u32, (self.seed >> 32) as u32)
    }
}

/// Single Quadtree LOD node on one cube face.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadNode {
    /// Cube face.
    pub face: CubeFace,
    /// Quadtree subdivision depth (`0` = full cube face).
    pub depth: u8,
    /// Minimum normalized `[u, v]` in `[0.0, 1.0)^2`.
    pub uv_min: Vec2,
    /// Normalized edge size (`1.0 / 2^depth`).
    pub uv_size: f32,
    /// Unit direction at patch center.
    pub center_dir: Vec3,
    /// Approximate world-space geometric error in meters.
    pub geometric_error_m: f32,
}

/// Quadtree LOD subdivision tuning parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadtreeLodConfig {
    /// Maximum subdivision depth (`0..=10`).
    pub max_depth: u8,
    /// Target screen-space geometric error ratio (`chord_m / distance_m` split threshold).
    pub split_ratio: f32,
    /// Vertex grid resolution per leaf patch (`N x N`, e.g. `17` or `33`).
    pub patch_grid_res: u32,
}

impl Default for QuadtreeLodConfig {
    fn default() -> Self {
        Self {
            max_depth: 8,
            split_ratio: 0.42,
            patch_grid_res: 17,
        }
    }
}

/// Evaluated terrain vertex matching `cubesphere_lod.wgsl::VertexOut` layout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanetVertex {
    /// Planet-local 3D position in meters.
    pub position: Vec3,
    /// Signed elevation relative to `radius_m` in meters.
    pub height_m: f32,
    /// Outward radial normal.
    pub normal: Vec3,
    /// Normalized elevation fraction `[0, 1]`.
    pub elev_frac: f32,
    /// 4-channel biome splatmap weights.
    pub splat: [f32; 4],
}

/// Deterministic GPU-instanced surface spire/rock transform on a planet patch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PropInstanceData {
    /// Planet-local world position in meters.
    pub local_position: Vec3,
    /// Surface-aligned orientation.
    pub rotation: Quat,
    /// Non-uniform scale in meters.
    pub scale: Vec3,
    /// Deterministic prop archetype index (`0..4`).
    pub variant: u32,
}

/// Maps a cube face and `(u, v) in [0, 1]^2` to a unit direction with outward CCW winding.
pub fn face_uv_to_dir(face: CubeFace, uv: Vec2) -> Vec3 {
    let sx = uv.x * 2.0 - 1.0;
    let sy = uv.y * 2.0 - 1.0;
    let p = match face {
        CubeFace::PosX => Vec3::new(1.0, sy, -sx),
        CubeFace::NegX => Vec3::new(-1.0, sy, sx),
        CubeFace::PosY => Vec3::new(sx, 1.0, -sy),
        CubeFace::NegY => Vec3::new(sx, -1.0, sy),
        CubeFace::PosZ => Vec3::new(sx, sy, 1.0),
        CubeFace::NegZ => Vec3::new(-sx, sy, -1.0),
    };
    p.normalize()
}

/// Bit-exact `u32` lattice hash matching `cubesphere_lod.wgsl::hash3_u32`.
pub const fn hash3_u32(seed_lo: u32, seed_hi: u32, x: i32, y: i32, z: i32) -> u32 {
    let mut h = seed_lo
        ^ seed_hi.wrapping_mul(0x9E37_79B9)
        ^ x.cast_unsigned().wrapping_mul(0x85EB_CA6B)
        ^ y.cast_unsigned().wrapping_mul(0xC2B2_AE35)
        ^ z.cast_unsigned().wrapping_mul(0x27D4_EB2F);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn grad_dot(hash: u32, dx: f32, dy: f32, dz: f32) -> f32 {
    match hash & 15 {
        0 => dx + dy,
        1 => -dx + dy,
        2 => dx - dy,
        3 => -dx - dy,
        4 => dx + dz,
        5 => -dx + dz,
        6 => dx - dz,
        7 => -dx - dz,
        8 | 12 => dy + dz,
        9 | 13 => -dy + dz,
        10 | 14 => dy - dz,
        _ => -dy - dz,
    }
}

/// Deterministic IEEE-754 `f32` 3D gradient noise matching `cubesphere_lod.wgsl::gradient_noise_3d`.
#[allow(clippy::cast_possible_truncation)]
pub fn gradient_noise_3d(seed_lo: u32, seed_hi: u32, p: Vec3) -> f32 {
    let fx = p.x.floor();
    let fy = p.y.floor();
    let fz = p.z.floor();
    let xi = fx as i32;
    let yi = fy as i32;
    let zi = fz as i32;

    let xf = p.x - fx;
    let yf = p.y - fy;
    let zf = p.z - fz;

    let u = fade(xf);
    let v = fade(yf);
    let w = fade(zf);

    let c000 = grad_dot(hash3_u32(seed_lo, seed_hi, xi, yi, zi), xf, yf, zf);
    let c100 = grad_dot(
        hash3_u32(seed_lo, seed_hi, xi + 1, yi, zi),
        xf - 1.0,
        yf,
        zf,
    );
    let c010 = grad_dot(
        hash3_u32(seed_lo, seed_hi, xi, yi + 1, zi),
        xf,
        yf - 1.0,
        zf,
    );
    let c110 = grad_dot(
        hash3_u32(seed_lo, seed_hi, xi + 1, yi + 1, zi),
        xf - 1.0,
        yf - 1.0,
        zf,
    );
    let c001 = grad_dot(
        hash3_u32(seed_lo, seed_hi, xi, yi, zi + 1),
        xf,
        yf,
        zf - 1.0,
    );
    let c101 = grad_dot(
        hash3_u32(seed_lo, seed_hi, xi + 1, yi, zi + 1),
        xf - 1.0,
        yf,
        zf - 1.0,
    );
    let c011 = grad_dot(
        hash3_u32(seed_lo, seed_hi, xi, yi + 1, zi + 1),
        xf,
        yf - 1.0,
        zf - 1.0,
    );
    let c111 = grad_dot(
        hash3_u32(seed_lo, seed_hi, xi + 1, yi + 1, zi + 1),
        xf - 1.0,
        yf - 1.0,
        zf - 1.0,
    );

    let x00 = mix(c000, c100, u);
    let x10 = mix(c010, c110, u);
    let x01 = mix(c001, c101, u);
    let x11 = mix(c011, c111, u);

    let y0 = mix(x00, x10, v);
    let y1 = mix(x01, x11, v);
    mix(y0, y1, w)
}

fn eval_fbm4(seed_lo: u32, seed_hi: u32, dir: Vec3, freq: f32) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut f = freq;
    for i in 0..4_u32 {
        sum += amp * gradient_noise_3d(seed_lo.wrapping_add(i * 1013), seed_hi, dir * f);
        f *= 2.0;
        amp *= 0.5;
    }
    sum
}

fn eval_ridged4(seed_lo: u32, seed_hi: u32, dir: Vec3, freq: f32) -> f32 {
    let mut sum = 0.0_f32;
    let mut amp = 0.5_f32;
    let mut f = freq;
    for i in 0..4_u32 {
        let n = gradient_noise_3d(seed_lo.wrapping_add(i * 2027 + 17), seed_hi, dir * f);
        let r = 1.0 - n.abs();
        sum += amp * (r * r);
        f *= 2.0;
        amp *= 0.5;
    }
    sum
}

/// Evaluates deterministic terrain height in meters relative to `spec.radius_m` at unit `dir`.
pub fn eval_surface_height_m(spec: &PlanetTerrainSpec, dir: Vec3) -> f32 {
    let unit = dir.normalize();
    let (seed_lo, seed_hi) = spec.seed_words();
    let base = eval_fbm4(seed_lo, seed_hi, unit, spec.noise_freq);
    let ridge = eval_ridged4(seed_lo, seed_hi, unit, spec.noise_freq * 1.75);

    let h_norm = match spec.biome {
        PlanetBiome::AridCanyon => {
            let plateau = (base * 5.0 + 0.5).floor() * 0.2;
            let canyon = (1.0 - base.abs() * 3.5).max(0.0);
            (plateau * 0.55 + ridge * 0.45) - canyon * 0.65
        }
        PlanetBiome::OceanicArchipelago => base * 0.8 + (ridge - 0.35) * 0.45,
        PlanetBiome::VolcanicBasalt => (ridge - 0.4) * 1.25 + base * 0.3,
        PlanetBiome::IceMoon => base * 0.4 + (ridge - 0.55).max(0.0) * 0.9,
    };
    h_norm * spec.amplitude_m
}

/// Evaluates a full [`PlanetVertex`] on the CPU matching `cubesphere_lod.wgsl`.
pub fn eval_planet_vertex(spec: &PlanetTerrainSpec, face: CubeFace, uv: Vec2) -> PlanetVertex {
    let dir = face_uv_to_dir(face, uv);
    let height_m = eval_surface_height_m(spec, dir);
    let r = spec.radius_m + height_m;
    let position = dir * r;
    let elev_frac = ((height_m / spec.amplitude_m.max(1.0)) * 0.5 + 0.5).clamp(0.0, 1.0);
    let s0 = (1.0 - elev_frac * 2.0).clamp(0.0, 1.0);
    let s1 = (1.0 - (elev_frac - 0.5).abs() * 2.5).clamp(0.0, 1.0);
    let s2 = ((elev_frac - 0.55) * 2.2).clamp(0.0, 1.0);
    let s3 = (1.0 - (s0 + s1 + s2)).max(0.0);
    PlanetVertex {
        position,
        height_m,
        normal: dir,
        elev_frac,
        splat: [s0, s1, s2, s3],
    }
}

/// Selects active Cube-Sphere Quadtree leaf patches around `camera_local_pos` (planet-centered, meters).
pub fn select_lod_patches(
    spec: &PlanetTerrainSpec,
    camera_local_pos: DVec3,
    config: QuadtreeLodConfig,
) -> Vec<QuadNode> {
    let mut leaves = Vec::with_capacity(128);
    let cam_dir = if camera_local_pos.length_squared() > 1e-6 {
        camera_local_pos.normalize().as_vec3()
    } else {
        Vec3::Y
    };
    let mut stack = Vec::with_capacity(64);
    for face in CubeFace::ALL {
        stack.push((face, 0_u8, Vec2::ZERO, 1.0_f32));
    }

    while let Some((face, depth, uv_min, uv_size)) = stack.pop() {
        let center_uv = uv_min + Vec2::splat(uv_size * 0.5);
        let center_dir = face_uv_to_dir(face, center_uv);
        // Backface horizon culling on full cube faces / deeper nodes when far from core.
        let horizon_dot = center_dir.dot(cam_dir);
        if depth > 0 && horizon_dot < -0.35 && camera_local_pos.length() > f64::from(spec.radius_m)
        {
            continue;
        }

        // Approximate chord length across the patch on the sphere surface.
        let chord_m = 2.0_f32 * spec.radius_m * uv_size;
        let surface_pt = center_dir.as_dvec3() * f64::from(spec.radius_m);
        let dist_m = (camera_local_pos - surface_pt).length().max(1.0);
        let ratio = f64::from(chord_m) / dist_m;

        if depth < config.max_depth && ratio > f64::from(config.split_ratio) {
            let half = uv_size * 0.5;
            stack.push((face, depth + 1, uv_min, half));
            stack.push((face, depth + 1, uv_min + Vec2::new(half, 0.0), half));
            stack.push((face, depth + 1, uv_min + Vec2::new(0.0, half), half));
            stack.push((face, depth + 1, uv_min + Vec2::new(half, half), half));
        } else {
            #[allow(clippy::cast_precision_loss)]
            let res_f32 = config.patch_grid_res.max(2) as f32;
            leaves.push(QuadNode {
                face,
                depth,
                uv_min,
                uv_size,
                center_dir,
                geometric_error_m: chord_m / res_f32,
            });
        }
    }
    leaves
}

/// Generates deterministic spire/rock GPU prop instances for a subdivided [`QuadNode`].
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn scatter_patch_props(
    spec: &PlanetTerrainSpec,
    node: &QuadNode,
    max_props: usize,
) -> Vec<PropInstanceData> {
    if node.depth < 4 || max_props == 0 {
        return Vec::new();
    }
    let (seed_lo, seed_hi) = spec.seed_words();
    let mut out = Vec::new();
    let grid = 4_u32;
    for gy in 0..grid {
        for gx in 0..grid {
            if out.len() >= max_props {
                return out;
            }
            let ix = (node.uv_min.x * 4096.0) as i32 + gx.cast_signed();
            let iy = (node.uv_min.y * 4096.0) as i32 + gy.cast_signed();
            let h = hash3_u32(seed_lo, seed_hi, ix, iy, node.face.index().cast_signed());
            if (h & 3) != 0 {
                continue;
            }
            let jx = ((h >> 4) & 0xFF) as f32 / 255.0;
            let jy = ((h >> 12) & 0xFF) as f32 / 255.0;
            let u = node.uv_min.x + ((gx as f32 + jx) / grid as f32) * node.uv_size;
            let v = node.uv_min.y + ((gy as f32 + jy) / grid as f32) * node.uv_size;
            let dir = face_uv_to_dir(node.face, Vec2::new(u, v));
            let height_m = eval_surface_height_m(spec, dir);
            // Skip submerged ocean floor on oceanic worlds.
            if spec.biome == PlanetBiome::OceanicArchipelago && height_m < 2.0 {
                continue;
            }
            let pos = dir * (spec.radius_m + height_m);
            let rot = Quat::from_rotation_arc(Vec3::Y, dir);
            let scale_s = 1.5 + (((h >> 20) & 0x3F) as f32 / 63.0) * 6.0;
            out.push(PropInstanceData {
                local_position: pos,
                rotation: rot,
                scale: Vec3::new(scale_s * 0.6, scale_s * 1.6, scale_s * 0.6),
                variant: (h >> 26) & 3,
            });
        }
    }
    out
}
