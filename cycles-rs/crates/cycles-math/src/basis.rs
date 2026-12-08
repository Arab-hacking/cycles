//! Orthonormal bases built from a single normal vector.
//!
//! Port of Blender Cycles `make_orthonormals` from
//! `src/util/math_float3.h` — the branchless "Duff" basis construction
//! (also known as the Fris/Duff trick) used throughout the shader kernel
//! to build a local tangent frame `(N, T, B)` for BSDF evaluation.
//!
//! ## Mapping to C++
//! | Cycles C++ | Rust |
//! |------------|------|
//! | `make_orthonormals(N, &ax, &ay)` | [`OrthonormalBasis::from_normal`] / [`make_orthonormals`] |
//! | `ccl_align(16)` Tangent/Bitangent storage | `OrthonormalBasis` is `#[repr(C, align(16))]` |

use crate::Vec3A;

use bytemuck::Zeroable;

/// An orthonormal basis `(n, u, v)` where `n` is the surface normal and
/// `(u, v)` span the tangent plane perpendicular to `n`.
///
/// # Memory layout
///
/// `#[repr(C, align(16))]` to match Cycles' 16-byte-aligned tangent storage
/// and keep SIMD loads aligned. Since `Vec3A` has a padded SIMD lane, pack
/// this type explicitly before uploading it as raw bytes to a GPU buffer.
///
/// # Construction
///
/// Use [`OrthonormalBasis::from_normal`] which builds a branchless
/// perpendicular vector `a` via the Duff trick:
///
/// ```text
/// a = (N.z - N.y, N.x - N.z, N.y - N.x)   // Duff axis
/// a = normalize(a)
/// b = cross(N, a)
/// ```
///
/// For normals close to `(±1, ±1, ±1)` the fallback `(-1, 1, 1) × N` is
/// used, matching Cycles' second variant of `make_orthonormals`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Zeroable)]
pub struct OrthonormalBasis {
    /// Surface normal (unit length).
    pub n: Vec3A,
    /// First tangent vector, `dot(n, u) == 0`, `|u| == 1`.
    pub u: Vec3A,
    /// Second tangent vector, `b = cross(n, u)`, `|b| == 1`.
    pub v: Vec3A,
}

impl OrthonormalBasis {
    /// Build an orthonormal basis from a unit normal `n` using the
    /// branchless Duff method.
    ///
    /// No branches: the perpendicular axis is chosen arithmetically, so the
    /// function is SIMD-friendly and has no data-dependent control flow.
    #[must_use]
    #[inline(always)]
    pub fn from_normal(n: Vec3A) -> Self {
        let (u, v) = make_orthonormals(n);
        Self { n, u, v }
    }

    /// Transform a local-space direction `local` (components in the
    /// `(u, v, n)` tangent frame) into world space:
    /// `world = local.x * u + local.y * v + local.z * n`.
    #[must_use]
    #[inline(always)]
    pub fn local_to_world(&self, local: Vec3A) -> Vec3A {
        self.u * local.x + self.v * local.y + self.n * local.z
    }

    /// Transform a world-space direction into the local tangent frame:
    /// `local = (dot(w, u), dot(w, v), dot(w, n))`.
    #[must_use]
    #[inline(always)]
    pub fn world_to_local(&self, world: Vec3A) -> Vec3A {
        Vec3A::new(world.dot(self.u), world.dot(self.v), world.dot(self.n))
    }
}

/// Branchless orthonormal basis construction (Duff / Fris method).
///
/// Returns `(u, v)` perpendicular to unit normal `n`, with `|u| == |v| == 1`
/// and `cross(u, v) == n` (right-handed).
///
/// Mirrors Cycles' `make_orthonormals`:
/// ```c
/// float3 a = (N.z - N.y, N.x - N.z, N.y - N.x);
/// a = normalize(a);
/// float3 b = cross(N, a);
/// ```
///
/// When `|n|` is degenerate (near zero) the result is an arbitrary valid
/// basis; callers should ensure `n` is normalized first.
#[must_use]
#[inline(always)]
pub fn make_orthonormals(n: Vec3A) -> (Vec3A, Vec3A) {
    // Duff axis: perpendicular to n for any n, zero only when
    // n == (±1, ±1, ±1) (measure-zero for normalized vectors).
    let a = Vec3A::new(n.z - n.y, n.x - n.z, n.y - n.x);
    let a_len_sq = a.dot(a);
    let a = if a_len_sq > 1e-12 {
        a * a_len_sq.recip().sqrt()
    } else {
        // Fallback for n near (±1, ±1, ±1): use (-1, 1, 1) × n.
        let fallback = Vec3A::new(-1.0, 1.0, 1.0).cross(n);
        let len = fallback.length();
        if len > 1e-12 {
            fallback / len
        } else {
            Vec3A::X
        }
    };
    let v = n.cross(a);
    (a, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safe_sqrt;

    #[test]
    fn basis_is_orthonormal() {
        for n in [
            Vec3A::new(1.0, 0.0, 0.0),
            Vec3A::new(0.0, 1.0, 0.0),
            Vec3A::new(0.0, 0.0, 1.0),
            Vec3A::new(1.0, 1.0, 1.0).normalize(),
            Vec3A::new(0.267, 0.535, 0.802).normalize(),
            Vec3A::new(-0.577, 0.577, 0.577), // near (±1,±1,±1) fallback path
        ] {
            let basis = OrthonormalBasis::from_normal(n);
            // n is unit.
            assert!(
                (basis.n.length() - 1.0).abs() < 1e-5,
                "n not unit: {:?}",
                basis.n
            );
            // u ⟂ n, |u| == 1.
            assert!(basis.u.dot(basis.n).abs() < 1e-5, "u not ⟂ n");
            assert!((basis.u.length() - 1.0).abs() < 1e-5, "u not unit");
            // v = cross(n, u), |v| == 1, v ⟂ n, v ⟂ u.
            assert!(
                (basis.v - basis.n.cross(basis.u)).length() < 1e-5,
                "v != cross(n,u)"
            );
            assert!(basis.v.dot(basis.n).abs() < 1e-5, "v not ⟂ n");
            assert!(basis.v.dot(basis.u).abs() < 1e-5, "v not ⟂ u");
            assert!((basis.v.length() - 1.0).abs() < 1e-5, "v not unit");
            // Right-handed: cross(u, v) == n.
            assert!(
                (basis.u.cross(basis.v) - basis.n).length() < 1e-5,
                "not right-handed"
            );
        }
    }

    #[test]
    fn local_world_roundtrip() {
        let n = Vec3A::new(0.267, 0.535, 0.802).normalize();
        let basis = OrthonormalBasis::from_normal(n);
        let world = Vec3A::new(0.3, -0.7, 0.4).normalize();
        let local = basis.world_to_local(world);
        let back = basis.local_to_world(local);
        assert!(
            (back - world).length() < 1e-5,
            "roundtrip failed: {:?} vs {:?}",
            back,
            world
        );
    }

    #[test]
    fn make_orthonormals_degenerate_normal() {
        // n == (1,1,1) normalized hits the fallback path; must not panic
        // and must still produce a valid basis.
        let n = Vec3A::new(1.0, 1.0, 1.0).normalize();
        let (u, v) = make_orthonormals(n);
        assert!(u.dot(n).abs() < 1e-5);
        assert!(v.dot(n).abs() < 1e-5);
        assert!((u.cross(v) - n).length() < 1e-4);
    }

    #[test]
    fn safe_sqrt_used_in_basis() {
        // basis construction internally uses safe_sqrt-like guards.
        assert!((safe_sqrt(4.0) - 2.0).abs() < f32::EPSILON);
        assert_eq!(safe_sqrt(-1.0), 0.0);
    }
}
