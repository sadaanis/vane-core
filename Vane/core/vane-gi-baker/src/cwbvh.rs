//! Tier 2 8-wide Compressed Wide BVH (`obvhs 0.4.0` `CWBVH`) acceleration structure builder
//! and closest-hit ray intersection verifier.

use std::time::Duration;

use glam::Vec3A;
use obvhs::BvhBuildParams;
use obvhs::cwbvh::CwBvh;
use obvhs::cwbvh::builder::build_cwbvh_from_tris;
use obvhs::ray::{Ray, RayHit};
use obvhs::triangle::Triangle;

/// Compiled 8-wide Compressed Wide BVH (`CWBVH`) ready for ray intersection queries.
pub struct SceneCwbvh {
    /// Underlying `obvhs::cwbvh::CwBvh`.
    pub bvh: CwBvh,
    /// Ordered triangles indexed cleanly via `bvh.primitive_indices`.
    pub triangles: Vec<Triangle>,
}

impl SceneCwbvh {
    /// Builds an 8-wide `CWBVH` from an indexed triangle list (`positions`, `indices`).
    #[must_use]
    pub fn build_from_mesh(positions: &[[f32; 3]], indices: &[u32]) -> Self {
        let triangles: Vec<Triangle> = indices
            .as_chunks::<3>()
            .0
            .iter()
            .filter_map(|&[i0, i1, i2]| {
                let p0 = positions.get(i0 as usize)?;
                let p1 = positions.get(i1 as usize)?;
                let p2 = positions.get(i2 as usize)?;
                Some(Triangle {
                    v0: (*p0).into(),
                    v1: (*p1).into(),
                    v2: (*p2).into(),
                })
            })
            .collect();

        let mut build_time = Duration::default();
        let bvh =
            build_cwbvh_from_tris(&triangles, BvhBuildParams::medium_build(), &mut build_time);
        Self { bvh, triangles }
    }

    /// Traces an arbitrary ray `(origin, dir)` against the `CWBVH` and returns closest hit `(t, prim_id)`.
    #[must_use]
    pub fn cast_ray(&self, origin: Vec3A, dir: Vec3A) -> Option<(f32, u32)> {
        let ray = Ray::new_inf(
            origin.to_array().into(),
            dir.normalize_or_zero().to_array().into(),
        );
        let mut hit = RayHit::none();
        let hit_any = self.bvh.ray_traverse(ray, &mut hit, |r, id| {
            let tri_idx = self.bvh.primitive_indices[id] as usize;
            intersect_tri_watertight(&self.triangles[tri_idx], r)
        });
        if hit_any {
            Some((hit.t, self.bvh.primitive_indices[hit.primitive_id as usize]))
        } else {
            None
        }
    }
}

/// Möller–Trumbore ray-triangle intersection that avoids `-0.0` false misses on shared seams.
fn intersect_tri_watertight(tri: &Triangle, ray: &Ray) -> f32 {
    let e1 = tri.v1 - tri.v0;
    let e2 = tri.v2 - tri.v0;
    let pvec = ray.direction.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < 1e-12 {
        return f32::INFINITY;
    }
    let inv_det = 1.0 / det;
    let tvec = ray.origin - tri.v0;
    let u = tvec.dot(pvec) * inv_det;
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return f32::INFINITY;
    }
    let qvec = tvec.cross(e1);
    let v = ray.direction.dot(qvec) * inv_det;
    if v < -1e-6 || (u + v) > 1.0 + 1e-6 {
        return f32::INFINITY;
    }
    let t = e2.dot(qvec) * inv_det;
    if t >= ray.tmin && t <= ray.tmax {
        t
    } else {
        f32::INFINITY
    }
}
