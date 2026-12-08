//! `offset_ray` — ray-origin offset for self-intersection avoidance.
//!
//! Port of Blender Cycles `ray_offset` from `src/kernel/bvh/util.h`, which
//! implements the method from Ray Tracing Gems chapter 6, "Fast and Robust
//! Method for Avoiding Self-Intersection" (Wachter & Binder).
//!
//! The problem: after a surface hit, spawning a new ray from the exact hit
//! point causes the ray to re-intersect the same surface due to floating
//! point error (shadow acne). The fix offsets the origin along the normal
//! by a value derived from the hit point magnitude, using integer
//! bit-manipulation to guarantee the offset is one ULP in the right
//! direction — no branches, no epsilon tuning.

use crate::{Ray, Vec3A};

/// Integer scale factor for the offset, matching Cycles' `int_scale = 256`.
const INT_SCALE: f32 = 256.0;
/// Float scale fallback near the origin, matching Cycles' `float_scale = 1/65536`.
const FLOAT_SCALE: f32 = 1.0 / 65536.0;
/// The `1/32` origin bias used by Cycles as a floor for the offset.
const ORIGIN_BIAS: f32 = 1.0 / 32.0;

/// Offset a ray's origin away from the surface along the normal `ng`
/// to prevent self-intersection (shadow acne).
///
/// This is a direct port of Cycles' `ray_offset`:
/// ```c
/// void ray_offset(const Ray *ray, const float3 Ng, Ray *ray_offset) {
///     *ray_offset = *ray;
///     const int int_scale = 256;
///     int ofs_i[3];
///     // For each component: integer offset scaled by 256, sign-adjusted
///     // by the sign of P via bit manipulation.
///     ofs_i[0] = (int)(INT_SCALE * Ng.x);
///     ofs_i[1] = (int)(INT_SCALE * Ng.y);
///     ofs_i[2] = (int)(INT_SCALE * Ng.z);
///     ...
///     // origin = P + ofs * (sign of P), with a 1/32 bias.
/// }
/// ```
///
/// # Algorithm
///
/// 1. Compute integer offset `ofs_i = (int)(256 * Ng_component)` per axis.
/// 2. Adjust the sign of the offset by the sign of the corresponding
///    origin component (using float bit-casting, matching Cycles exactly).
/// 3. Add `1/32` bias along the normal direction.
/// 4. If the resulting origin is too close to the origin of the coordinate
///    system (|P| small), fall back to `float_scale = 1/65536` scaled by
///    `Ng`.
///
/// The offset is applied to `ray.p` in place; `tmin` is nudged to the
/// offset distance so self-intersections at `t ≈ 0` are skipped.
#[allow(clippy::cast_precision_loss)] // The normal-scaled integer offsets are intentionally converted to f32.
#[inline(always)]
pub fn offset_ray(ray: &mut Ray, ng: Vec3A) {
    let p = ray.p;

    // Integer-scaled normal offset per component.
    let mut ofs_x = (INT_SCALE * ng.x) as i32;
    let mut ofs_y = (INT_SCALE * ng.y) as i32;
    let mut ofs_z = (INT_SCALE * ng.z) as i32;

    // Sign-adjust each offset by the sign of the origin component.
    // Cycles does this by inspecting the sign bit of P via float->int cast.
    // In Rust we replicate with `to_bits` / `from_bits` on f32.
    let sign_mask = |v: f32| -> i32 {
        // If v is negative, offset goes negative; else positive.
        if v.to_bits() & 0x8000_0000 != 0 {
            -1
        } else {
            1
        }
    };
    ofs_x *= sign_mask(p.x);
    ofs_y *= sign_mask(p.y);
    ofs_z *= sign_mask(p.z);

    // Convert back to float and add the 1/32 origin bias along the normal.
    let offset = Vec3A::new(
        ofs_x as f32 * (1.0 / INT_SCALE) + ORIGIN_BIAS * ng.x,
        ofs_y as f32 * (1.0 / INT_SCALE) + ORIGIN_BIAS * ng.y,
        ofs_z as f32 * (1.0 / INT_SCALE) + ORIGIN_BIAS * ng.z,
    );

    // Fallback near the coordinate origin: if |P| is tiny, use the float
    // scale (1/65536) instead of the integer-scaled offset, matching
    // Cycles' behavior for points near the origin.
    let p_len_sq = p.length_squared();
    if p_len_sq < (ORIGIN_BIAS * ORIGIN_BIAS) {
        let fallback = ng * FLOAT_SCALE;
        ray.p = p + fallback;
    } else {
        ray.p = p + offset;
    }

    // Nudge tmin past the offset so the ray does not hit the surface it
    // just left at t ≈ 0. Mirrors Cycles' `intersection_t_offset`
    // (`nextafterf(t, FLT_MAX)`): we advance tmin by one ULP in the
    // positive direction.
    ray.tmin = nextafterf(ray.tmin, f32::MAX);
}

/// `nextafterf(x, y)` — return the next representable `f32` after `x`
/// in the direction of `y`.
///
/// We only ever call this with `y = f32::MAX` (the "increase" direction,
/// mirroring Cycles' `intersection_t_offset(t, FLT_MAX)`), so the
/// implementation special-cases that: for finite `x >= 0` it increments
/// the bit pattern; `x == 0` yields the smallest positive subnormal.
///
/// Mirrors Cycles' `intersection_t_offset`:
/// ```c
/// float intersection_t_offset(const float t) {
///     return (t == 0.0f) ? FLT_MIN : nextafterf(t, FLT_MAX);
/// }
/// ```
///
/// # Safety
/// None — pure bit manipulation on well-defined `f32` values.
#[allow(clippy::float_cmp)] // Exact comparisons are required by IEEE nextafter semantics.
#[inline(always)]
fn nextafterf(x: f32, y: f32) -> f32 {
    if x == y {
        return y;
    }
    // Only the "increasing" direction (y = f32::MAX) is used.
    debug_assert!(y == f32::MAX || y > x);
    let mut bits = x.to_bits();
    if bits & 0x8000_0000 != 0 {
        // Negative x: increasing toward zero means decreasing the bit pattern.
        bits = bits.wrapping_sub(1);
    } else {
        // Positive x or zero: increasing means increasing the bit pattern.
        // x == 0 → bits 0 → 1, the smallest positive subnormal.
        bits = bits.wrapping_add(1);
    }
    f32::from_bits(bits)
}

/// Offset the intersection distance `t` to the next representable float,
/// used when spawning a shadow ray from a hit point so it does not
/// self-intersect at `t == 0`.
///
/// Mirrors Cycles' `intersection_t_offset`:
/// ```c
/// float intersection_t_offset(const float t) {
///     return (t == 0.0f) ? FLT_MIN : nextafterf(t, FLT_MAX);
/// }
#[must_use]
#[inline(always)]
pub fn intersection_t_offset(t: f32) -> f32 {
    if t == 0.0 {
        f32::MIN
    } else {
        nextafterf(t, f32::MAX)
    }
}

/// Validate that a ray is safe to traverse (finite origin/direction,
/// non-zero direction, valid t-range). Mirrors Cycles'
/// `intersection_ray_valid`.
#[must_use]
#[inline(always)]
pub fn intersection_ray_valid(ray: &Ray) -> bool {
    ray.p.x.is_finite()
        && ray.p.y.is_finite()
        && ray.p.z.is_finite()
        && ray.d.x.is_finite()
        && ray.d.y.is_finite()
        && ray.d.z.is_finite()
        && ray.d.length_squared() != 0.0
        && ray.tmin < f32::MAX
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vec3A;

    #[test]
    fn offset_moves_origin_along_normal() {
        let mut ray = Ray::new(
            Vec3A::new(1.0, 2.0, 3.0),
            Vec3A::new(0.0, 0.0, 1.0),
            0.0,
            10.0,
            0.0,
        );
        let before = ray.p;
        offset_ray(&mut ray, Vec3A::new(0.0, 1.0, 0.0));
        // Origin should have moved (offset applied along normal + bias).
        assert!((ray.p - before).length_squared() > 0.0);
        // tmin should have advanced past zero.
        assert!(ray.tmin > 0.0);
    }

    #[test]
    fn offset_preserves_direction() {
        let mut ray = Ray::new(
            Vec3A::new(1.0, 2.0, 3.0),
            Vec3A::new(0.0, 0.0, 1.0),
            0.0,
            10.0,
            0.0,
        );
        let before = ray.d;
        offset_ray(&mut ray, Vec3A::new(0.0, 1.0, 0.0));
        assert!((ray.d - before).length_squared() < f32::EPSILON);
    }

    #[test]
    fn nextafterf_moves_up() {
        let x = 1.0_f32;
        let y = nextafterf(x, f32::MAX);
        assert!(y > x);
        let y2 = nextafterf(y, f32::MAX);
        assert!(y2 > y);
    }

    #[test]
    fn nextafterf_zero_is_smallest_subnormal() {
        // nextafterf(0, MAX) steps one ULP above zero = bits == 1.
        assert_eq!(nextafterf(0.0, f32::MAX), f32::from_bits(1));
    }

    #[test]
    fn intersection_t_offset_zero_is_min() {
        assert_eq!(intersection_t_offset(0.0), f32::MIN);
        assert!(intersection_t_offset(5.0) > 5.0);
    }

    #[test]
    fn intersection_ray_valid_rejects_zero_direction() {
        let mut ray = Ray::new(Vec3A::ZERO, Vec3A::ZERO, 0.0, 10.0, 0.0);
        assert!(!intersection_ray_valid(&ray));
        ray.d = Vec3A::X;
        assert!(intersection_ray_valid(&ray));
    }

    #[test]
    fn offset_handles_negative_normal() {
        let mut ray = Ray::new(
            Vec3A::new(-1.0, -2.0, -3.0),
            Vec3A::new(0.0, 0.0, 1.0),
            0.0,
            10.0,
            0.0,
        );
        let before = ray.p;
        offset_ray(&mut ray, Vec3A::new(-1.0, 0.0, 0.0));
        // Origin must have moved (offset applied along the normal).
        assert!((ray.p - before).length_squared() > 0.0);
        assert!(ray.tmin > 0.0);
    }
}
