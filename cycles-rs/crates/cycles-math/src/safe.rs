//! Safe math wrappers mirroring Blender Cycles `src/util/math_base.h`:
//! `safe_sqrtf`, `safe_acosf`, `safe_asinf`, `safe_divide`, `safe_powf`,
//! `inversesqrtf`.
//!
//! All functions are `#[inline(always)]` and panic-free: they clamp inputs
//! into valid domains instead of returning `NaN` or raising floating-point
//! exceptions, matching Cycles' production behavior of never producing NaN
//! in the hot path.
//!
//! ## Mapping to C++
//! | Cycles C++ | Rust |
//! |------------|------|
//! | `safe_sqrtf(f)` | [`safe_sqrt`] |
//! | `safe_acosf(f)` | [`safe_acos`] |
//! | `safe_asinf(f)` | [`safe_asin`] |
//! | `safe_divide(a, b)` | [`safe_divide`] |
//! | `safe_powf(x, y)` | [`safe_pow`] |
//! | `inversesqrtf(f)` | [`inverse_sqrt`] |

use crate::FLT_EPSILON;

/// `sqrt(max(f, 0.0))` — never NaN, never negative input.
///
/// Cycles' `safe_sqrtf` clamps the argument to `[0, ∞)` before taking the
/// square root, so `sqrt(-1e-7)` returns `0.0` instead of `NaN`.
#[must_use]
#[inline(always)]
pub fn safe_sqrt(f: f32) -> f32 {
    f.max(0.0).sqrt()
}

/// `acos(clamp(f, -1.0, 1.0))` — domain-safe arc-cosine.
///
/// Cycles' `safe_acosf` clamps to `[-1, 1]` so that rounding error from
/// dot products (e.g. `dot(N, Wi)` slightly > 1) never produces NaN.
#[must_use]
#[inline(always)]
pub fn safe_acos(f: f32) -> f32 {
    f.clamp(-1.0, 1.0).acos()
}

/// `asin(clamp(f, -1.0, 1.0))` — domain-safe arc-sine.
///
/// Mirrors Cycles' `safe_asinf`.
#[must_use]
#[inline(always)]
pub fn safe_asin(f: f32) -> f32 {
    f.clamp(-1.0, 1.0).asin()
}

/// `a / b` returning `0.0` when `b == 0.0`, instead of `inf` / `NaN`.
///
/// Cycles' `safe_divide` is used for safe reciprocal computations where the
/// denominator may legitimately be zero (e.g. normalization of a zero
/// vector).
#[must_use]
#[inline(always)]
pub fn safe_divide(a: f32, b: f32) -> f32 {
    if b.abs() > f32::MIN_POSITIVE {
        a / b
    } else {
        0.0
    }
}

/// `x.powf(y)` with guards:
/// - negative `x` with non-integer `y` returns `0.0` (Cycles clamps to 0)
/// - `x == 0` with `y <= 0` returns `0.0`
///
/// Mirrors Cycles' `safe_powf`, used for roughness-to-exponent conversion
/// and Fresnel falloff where negative bases must not produce NaN.
#[must_use]
#[inline(always)]
pub fn safe_pow(x: f32, y: f32) -> f32 {
    if x < 0.0 && (y - y.round()).abs() > FLT_EPSILON {
        return 0.0;
    }
    if x == 0.0 && y <= 0.0 {
        return 0.0;
    }
    x.powf(y)
}

/// `1.0 / sqrt(f)` guarded against `f <= 0.0`.
///
/// Mirrors Cycles' `inversesqrtf`. Returns `0.0` for non-positive input so
/// normalization of a degenerate vector yields a zero vector instead of NaN.
#[must_use]
#[inline(always)]
pub fn inverse_sqrt(f: f32) -> f32 {
    if f <= 0.0 {
        0.0
    } else {
        1.0 / f.sqrt()
    }
}

/// Clamp a value to `[0, 1]` — alias for readability in color math.
#[must_use]
#[inline(always)]
pub fn saturate(f: f32) -> f32 {
    f.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_sqrt_negative_is_zero() {
        assert_eq!(safe_sqrt(-1.0), 0.0);
        assert!((safe_sqrt(4.0) - 2.0).abs() < f32::EPSILON);
    }

    #[test]
    fn safe_acos_out_of_range_clamps() {
        // dot(N, Wi) can be 1.0000001 due to rounding; must not be NaN.
        assert!((safe_acos(1.000_000_1) - 0.0).abs() < f32::EPSILON);
        assert!((safe_acos(-1.000_000_1) - core::f32::consts::PI).abs() < f32::EPSILON);
        assert!((safe_acos(0.0) - core::f32::consts::FRAC_PI_2).abs() < f32::EPSILON);
    }

    #[test]
    fn safe_divide_by_zero_is_zero() {
        assert_eq!(safe_divide(1.0, 0.0), 0.0);
        assert!((safe_divide(1.0, 2.0) - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn safe_pow_negative_base_non_integer_is_zero() {
        assert_eq!(safe_pow(-1.0, 0.5), 0.0);
        assert!((safe_pow(2.0, 3.0) - 8.0).abs() < f32::EPSILON);
    }

    #[test]
    fn inverse_sqrt_guard() {
        assert_eq!(inverse_sqrt(0.0), 0.0);
        assert_eq!(inverse_sqrt(-1.0), 0.0);
        assert!((inverse_sqrt(4.0) - 0.5).abs() < f32::EPSILON);
    }
}
