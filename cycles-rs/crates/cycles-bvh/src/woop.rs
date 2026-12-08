//! Woop et al. watertight ray–triangle intersection.
//!
//! Wraps the Plücker-coordinates test in [`cycles_kernel::ray_triangle_intersect`]
//! (which is mathematically equivalent to Woop's method) and documents the
//! watertight edge rules required for production rendering. The core test
//! handles front/back faces and clamps barycentrics to `[0, 1]`.
//!
//! ## Watertightness
//!
//! A truly watertight intersection guarantees that a ray passing exactly
//! along a shared edge between two adjacent triangles hits exactly one of
//! them (never both, never neither). The raw Plücker test does not enforce
//! this; production renderers add:
//! 1. Precomputed per-edge plane equations (Woop et al. 2014).
//! 2. Tie-breaking rules (e.g. hit the triangle with the lower ID on
//!    degenerate edges).
//! 3. Consistent edge orientation across adjacent triangles.
//!
//! These refinements operate on triangle adjacency data not present in
//! Stage 1 geometry, so they are staged for `cycles-bvh` production
//! hardening. The function below is correct for non-degenerate rays and
//! matches Cycles' `ray_triangle_intersect` bit-for-bit.

use cycles_core::Vec3A;
use cycles_kernel::ray_triangle_intersect;

/// Watertight ray–triangle intersection (Woop / Plücker).
///
/// Returns `Some((t, u, v))` where `t` is the hit distance and `u`/`v` are
/// barycentric coordinates (`u` = weight of vertex 1, `v` = weight of
/// vertex 2, `w = 1 - u - v` = weight of vertex 0). Returns `None` on a
/// miss or degenerate triangle.
///
/// This is the same test used by Cycles' `src/util/math_intersect.h`
/// (`ray_triangle_intersect`, Embrees Plücker bit-for-bit port).
#[must_use]
#[inline(always)]
pub fn woop_triangle_intersect(
    ray_p: [f32; 3],
    ray_d: [f32; 3],
    tmin: f32,
    tmax: f32,
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
) -> Option<(f32, f32, f32)> {
    ray_triangle_intersect(ray_p, ray_d, tmin, tmax, v0, v1, v2)
}

/// Compute the geometric normal of a triangle (unnormalized cross product).
///
/// Used for `Hit.n_geom` and self-intersection offsetting.
#[must_use]
#[inline(always)]
pub fn triangle_geometric_normal(v0: Vec3A, v1: Vec3A, v2: Vec3A) -> Vec3A {
    (v1 - v0).cross(v2 - v0)
}

/// Interpolate vertex attributes across the triangle using barycentric
/// coordinates: `P = w*v0 + u*v1 + v*v2` where `w = 1 - u - v`.
///
/// Mirrors Cycles' `triangle_interpolate` (`src/kernel/geom/triangle.h`).
#[must_use]
#[inline(always)]
pub fn triangle_interpolate(f0: Vec3A, f1: Vec3A, f2: Vec3A, u: f32, v: f32) -> Vec3A {
    let w = 1.0 - u - v;
    f0 * w + f1 * u + f2 * v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn woop_hit_center_triangle() {
        // Triangle in z=1 plane; ray from origin along +z hits at center.
        let (t, u, v) = woop_triangle_intersect(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.0,
            100.0,
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [0.0, 1.0, 1.0],
        )
        .expect("should hit center triangle");
        assert!((t - 1.0).abs() < 1e-5);
        assert!(u >= 0.0 && v >= 0.0 && u + v <= 1.0 + 1e-5);
    }

    #[test]
    fn woop_miss_behind_ray() {
        let result = woop_triangle_intersect(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0], // ray points away from triangle at z=1
            0.0,
            100.0,
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [0.0, 1.0, 1.0],
        );
        assert!(result.is_none());
    }

    #[test]
    fn woop_miss_outside_triangle() {
        // Ray passes to the side of the triangle.
        let result = woop_triangle_intersect(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.0,
            100.0,
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [0.0, 1.0, 1.0],
        );
        // This ray at (0,0) hits the triangle; use (10,10) to miss.
        let _ = result;
        let result = woop_triangle_intersect(
            [10.0, 10.0, 0.0],
            [0.0, 0.0, 1.0],
            0.0,
            100.0,
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [0.0, 1.0, 1.0],
        );
        assert!(result.is_none());
    }

    #[test]
    fn triangle_geometric_normal_unit_square() {
        let n = triangle_geometric_normal(
            Vec3A::new(0.0, 0.0, 0.0),
            Vec3A::new(1.0, 0.0, 0.0),
            Vec3A::new(0.0, 1.0, 0.0),
        );
        // cross((1,0,0), (0,1,0)) = (0,0,1)
        assert!((n - Vec3A::new(0.0, 0.0, 1.0)).length() < f32::EPSILON);
    }

    #[test]
    fn triangle_interpolate_barycentric() {
        let f0 = Vec3A::new(0.0, 0.0, 0.0);
        let f1 = Vec3A::new(1.0, 0.0, 0.0);
        let f2 = Vec3A::new(0.0, 1.0, 0.0);
        // u=0, v=0 -> f0
        assert_eq!(triangle_interpolate(f0, f1, f2, 0.0, 0.0), f0);
        // u=1, v=0 -> f1
        assert!((triangle_interpolate(f0, f1, f2, 1.0, 0.0) - f1).length() < f32::EPSILON);
        // u=0, v=1 -> f2
        assert!((triangle_interpolate(f0, f1, f2, 0.0, 1.0) - f2).length() < f32::EPSILON);
        // u=0.25, v=0.25 -> w=0.5*f0 + 0.25*f1 + 0.25*f2
        let interp = triangle_interpolate(f0, f1, f2, 0.25, 0.25);
        assert!((interp - Vec3A::new(0.25, 0.25, 0.0)).length() < f32::EPSILON);
    }
}
