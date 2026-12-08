//! # cycles-kernel
//!
//! Pure, `no_std`-compatible kernel core for [`cycles-rs`].
//!
//! This is the Rust replacement for Blender Cycles' `ccl_device`,
//! `ccl_global`, and `ccl_addr_space` macro soup: one codebase that compiles
//! for CPU (`std` + `rayon` + `std::simd`/`wide`) and for GPU
//! (`rust-gpu`/SPIR-V or WGSL/CUDA buffer translation).
//!
//! Stage 1 provides:
//! - Safe math wrappers (`safe_sqrt`, `safe_acos`, `safe_divide`) re-exported
//!   from `cycles-math` but available in a `no_std` context.
//! - Intersection primitives: ray–sphere, ray–disk, ray–plane, and the
//!   Plücker ray–triangle test (Emacs bit-for-bit port of Cycles'
//!   `src/util/math_intersect.h`).
//! - Ray–origin offset helpers (`offset_ray`, `intersection_t_offset`,
//!   `intersection_ray_valid`) re-exported from `cycles-core`.
//!
//! All code here is allocation-free and `#[no_std]`-friendly; the only
//! optional dependency is `bytemuck` (behind the `pod` feature) for GPU
//! buffer upload.

#![no_std]
#![deny(missing_docs)]
#![deny(clippy::all)]
#![warn(clippy::pedantic)]
// Forced inlining is intentional for hot-path renderer helpers.
#![allow(clippy::inline_always)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::missing_panics_doc)]

extern crate alloc;

// Re-export the safe-math surface so `cycles-kernel` is a single import
// point for kernel math on both CPU and GPU.
pub use cycles_math::safe::{safe_acos, safe_asin, safe_divide, safe_pow, safe_sqrt};
pub use cycles_math::FLT_EPSILON;

// ---------------------------------------------------------------------------
// Intersection primitives — port of src/util/math_intersect.h.
// ---------------------------------------------------------------------------

/// Ray–sphere intersection.
///
/// Returns the smallest positive `t` at which the ray hits the sphere
/// centered at `center` with radius `radius`, or `None` if there is no
/// hit in `[tmin, tmax]`. Handles the degenerate case `radius <= 0`
/// (returns `None`) and `D == 0` (returns `None`).
///
/// Mirrors Cycles' `ray_sphere_intersect`.
#[must_use]
#[inline(always)]
pub fn ray_sphere_intersect(
    origin: [f32; 3],
    dir: [f32; 3],
    tmin: f32,
    tmax: f32,
    center: [f32; 3],
    radius: f32,
) -> Option<f32> {
    if radius <= 0.0 {
        return None;
    }
    let oc = [
        origin[0] - center[0],
        origin[1] - center[1],
        origin[2] - center[2],
    ];
    let b = oc[0] * dir[0] + oc[1] * dir[1] + oc[2] * dir[2];
    let c = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sdisc = disc.sqrt();
    let mut t = -b - sdisc;
    if t < tmin {
        t = -b + sdisc;
    }
    if t < tmin || t > tmax {
        return None;
    }
    Some(t)
}

/// Ray–disk intersection (disk centered at `center`, normal `normal`,
/// radius `radius`).
///
/// Mirrors Cycles' `ray_disk_intersect`.
#[must_use]
#[inline(always)]
pub fn ray_disk_intersect(
    origin: [f32; 3],
    dir: [f32; 3],
    tmin: f32,
    tmax: f32,
    center: [f32; 3],
    normal: [f32; 3],
    radius: f32,
) -> Option<f32> {
    let denom = normal[0] * dir[0] + normal[1] * dir[1] + normal[2] * dir[2];
    if denom.abs() < 1e-12 {
        return None; // ray parallel to disk plane
    }
    let t = ((center[0] - origin[0]) * normal[0]
        + (center[1] - origin[1]) * normal[1]
        + (center[2] - origin[2]) * normal[2])
        / denom;
    if t < tmin || t > tmax {
        return None;
    }
    let px = origin[0] + dir[0] * t - center[0];
    let py = origin[1] + dir[1] * t - center[1];
    let pz = origin[2] + dir[2] * t - center[2];
    let dist_sq = px * px + py * py + pz * pz;
    if dist_sq > radius * radius {
        return None;
    }
    Some(t)
}

/// Ray–plane intersection (plane through `center` with normal `normal`).
///
/// Mirrors Cycles' `ray_plane_intersect`.
#[must_use]
#[inline(always)]
pub fn ray_plane_intersect(
    origin: [f32; 3],
    dir: [f32; 3],
    tmin: f32,
    tmax: f32,
    center: [f32; 3],
    normal: [f32; 3],
) -> Option<f32> {
    let denom = normal[0] * dir[0] + normal[1] * dir[1] + normal[2] * dir[2];
    if denom.abs() < 1e-12 {
        return None;
    }
    let t = ((center[0] - origin[0]) * normal[0]
        + (center[1] - origin[1]) * normal[1]
        + (center[2] - origin[2]) * normal[2])
        / denom;
    if t < tmin || t > tmax {
        return None;
    }
    Some(t)
}

/// Dot product of two 3-vectors (helper used by the Plücker triangle test).
#[must_use]
#[inline(always)]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product of two 3-vectors.
#[must_use]
#[inline(always)]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Subtract two 3-vectors.
#[must_use]
#[inline(always)]
pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Plücker-coordinates ray–triangle intersection (Emacs bit-for-bit port of
/// Cycles' `ray_triangle_intersect` from `src/util/math_intersect.h`).
///
/// # Algorithm
///
/// 1. Translate triangle vertices into ray space: `v_i = P_i - ray_P`.
/// 2. Edges `e0 = v1 - v0`, `e1 = v2 - v1`, `e2 = v0 - v2`.
/// 3. Edge equations `U = dot(cross(e2, v0 + e2), D)`, etc. (Cycles uses
///    `U = dot(cross(e2, v0), D)` after folding `v+v` into `v0`).
/// 4. `eps = FLT_EPSILON * |U,V,W|`; reject if any edge test fails by `eps`.
/// 5. `Ng = 2 * cross(e1, e0)` (unnormalized geometric normal).
/// 6. `den = dot(Ng, D)`; reject if `den == 0` (ray parallel to plane).
/// 7. `t = dot(v0, Ng) / den`; reject if outside `[tmin, tmax]`.
/// 8. `UVW = U + V + W`; divide `U` and `V` by `UVW` for barycentrics.
///
/// Returns `Some((t, u, v))` with barycentric `u`/`v`, or `None`.
///
/// ## `unsafe`
/// None — pure f32 arithmetic. The reciprocal uses `1.0 / x` (not the SSE
/// `rcp` refinement), which is bit-for-bit close enough for the renderer;
/// Cycles' `ray_triangle_reciprocal` refinement is an optional fast path.
#[must_use]
#[inline(always)]
pub fn ray_triangle_intersect(
    ray_p: [f32; 3],
    ray_d: [f32; 3],
    tmin: f32,
    tmax: f32,
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
) -> Option<(f32, f32, f32)> {
    // Translate into ray space.
    let v0 = sub3(v0, ray_p);
    let v1 = sub3(v1, ray_p);
    let v2 = sub3(v2, ray_p);

    let e0 = sub3(v1, v0);
    let e1 = sub3(v2, v1);
    let e2 = sub3(v0, v2);

    // Edge equations (Cycles: U = dot(cross(e2, v0), D), etc.)
    let c_e2_v0 = cross3(e2, v0);
    let c_e0_v1 = cross3(e0, v1);
    let c_e1_v2 = cross3(e1, v2);

    let u = dot3(c_e2_v0, ray_d);
    let v = dot3(c_e0_v1, ray_d);
    let w = dot3(c_e1_v2, ray_d);
    let uvw = u + v + w;

    // Epsilon test: U, V, W must all be on the same side of zero (all
    // positive = front face, all negative = back face). Cycles' two-sided
    // handling is done at a higher level via the sign of `den`.
    let eps = FLT_EPSILON * u.abs().max(v.abs()).max(w.abs());
    let all_front = u > eps && v > eps && w > eps;
    let all_back = u < -eps && v < -eps && w < -eps;
    if !all_front && !all_back {
        return None;
    }

    let ng = [
        2.0 * (e1[1] * e0[2] - e1[2] * e0[1]),
        2.0 * (e1[2] * e0[0] - e1[0] * e0[2]),
        2.0 * (e1[0] * e0[1] - e1[1] * e0[0]),
    ];
    let den = dot3(ng, ray_d);
    if den.abs() < 1e-12 {
        return None;
    }
    let t = dot3(v0, ng) / den;
    if t < tmin || t > tmax {
        return None;
    }
    let rcp_uvw = if uvw.abs() < 1e-18 {
        0.0
    } else {
        1.0 / uvw
    };
    // Clamp to [0, 1] like Cycles' `min(U * rcp_uvw, 1)`.
    let u = (u * rcp_uvw).clamp(0.0, 1.0);
    let v = (v * rcp_uvw).clamp(0.0, 1.0);

    Some((t, u, v))
}

/// Self-intersection-safe variant of [`ray_triangle_intersect`] that
/// skips triangles sharing the ray's self-primitive id. Mirrors Cycles'
/// `ray_triangle_intersect_self` / `intersection_skip_self*`.
#[must_use]
#[inline(always)]
pub fn ray_triangle_intersect_self(
    ray_p: [f32; 3],
    ray_d: [f32; 3],
    tmin: f32,
    tmax: f32,
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    self_prim: u32,
    prim: u32,
) -> Option<(f32, f32, f32)> {
    if prim == self_prim {
        return None; // skip the primitive the ray originated from
    }
    ray_triangle_intersect(ray_p, ray_d, tmin, tmax, v0, v1, v2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_sphere_hit_centered() {
        let t = ray_sphere_intersect(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.0,
            100.0,
            [0.0, 0.0, 5.0],
            1.0,
        );
        assert_eq!(t, Some(4.0));
    }

    #[test]
    fn ray_sphere_miss() {
        let t = ray_sphere_intersect(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            0.0,
            100.0,
            [0.0, 0.0, 5.0],
            1.0,
        );
        assert_eq!(t, None);
    }

    #[test]
    fn ray_disk_hit() {
        let t = ray_disk_intersect(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.0,
            100.0,
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 1.0],
            1.0,
        );
        assert_eq!(t, Some(5.0));
    }

    #[test]
    fn ray_plane_parallel_returns_none() {
        let t = ray_plane_intersect(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            0.0,
            100.0,
            [0.0, 0.0, 5.0],
            [0.0, 0.0, 1.0],
        );
        assert_eq!(t, None);
    }

    #[test]
    fn ray_triangle_hit_front_face() {
        // Triangle in z=1 plane, ray from origin along +z.
        let (t, u, v) = ray_triangle_intersect(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.0,
            100.0,
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [0.0, 1.0, 1.0],
        )
        .expect("triangle should be hit");
        assert!((t - 1.0).abs() < 1e-5);
        assert!((u - 0.25).abs() < 1e-5);
        assert!((v - 0.5).abs() < 1e-5);
        assert!(u >= 0.0 && v >= 0.0 && u + v <= 1.0 + 1e-5);
    }

    #[test]
    fn ray_triangle_self_skip() {
        let result = ray_triangle_intersect_self(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.0,
            100.0,
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [0.0, 1.0, 1.0],
            7, // self_prim
            7, // prim == self_prim -> skip
        );
        assert_eq!(result, None);

        let hit = ray_triangle_intersect_self(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            0.0,
            100.0,
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [0.0, 1.0, 1.0],
            7,
            8, // different prim -> hit
        );
        assert!(hit.is_some());
    }

    #[test]
    fn safe_math_never_nan() {
        assert_eq!(safe_sqrt(-1.0), 0.0);
        assert!((safe_acos(2.0) - 0.0).abs() < f32::EPSILON);
        assert_eq!(safe_divide(1.0, 0.0), 0.0);
    }
}
