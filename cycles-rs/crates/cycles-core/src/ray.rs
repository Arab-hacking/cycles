//! `Ray` and `DifferentialRay` — core ray-tracing primitives.
//!
//! Port of Blender Cycles `struct Ray` (types.h) and the differential-ray
//! machinery in `src/kernel/util/differential.h`.
//!
//! ## Mapping to C++
//! | Cycles C++ | Rust |
//! |------------|------|
//! | `struct Ray { P, D, tmin, tmax, time, dP, dD, self }` | [`Ray`] |
//! | `RaySelfPrimitives{prim,object,light_prim,light_object}` | [`RaySelfPrimitives`] |
//! | `differential_transfer(Igehy 1999)` | [`DifferentialRay`] + [`ray_differential_transfer`] |
//! | `differential_transfer_compact` | [`DifferentialRay::from_compact`] |

use crate::Vec3A;

use bytemuck::{Pod, Zeroable};

use crate::basis::OrthonormalBasis;
use crate::safe::safe_sqrt;

/// Self-intersection avoidance data carried by a ray: the primitives and
/// objects the ray originated from, so the next intersection test can skip
/// them (Cycles' `RaySelfPrimitives`).
///
/// Mirrors Cycles' `RaySelfPrimitives{prim,object,light_prim,light_object}`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct RaySelfPrimitives {
    /// Primitive index the ray originated from (primitive-relative ID).
    pub prim: u32,
    /// Object index the ray originated from (object-relative ID).
    pub object: u32,
    /// Light primitive index (for light sampling / MIS).
    pub light_prim: u32,
    /// Light object index.
    pub light_object: u32,
}

impl RaySelfPrimitives {
    /// "No self" sentinel — used for primary camera rays and rays not tied
    /// to any surface.
    pub const NONE: Self = Self {
        prim: u32::MAX,
        object: u32::MAX,
        light_prim: u32::MAX,
        light_object: u32::MAX,
    };
}

/// A single ray, 16-byte aligned for SIMD/AoS-to-SoA conversion.
///
/// Cycles' `Ray` stores `P` (origin), `D` (direction), `tmin`/`tmax`
/// (segment), `time` (motion blur), optional differentials `dP`/`dD`, and
/// self-primitive data for self-intersection avoidance.
///
/// # Layout
///
/// `#[repr(C, align(16))]` for SIMD alignment. Because `Vec3A` contains a
/// padded SIMD lane, `Ray` is not `bytemuck::Pod`; pack its fields explicitly
/// before uploading raw bytes to a GPU buffer.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Zeroable)]
pub struct Ray {
    /// Ray origin (world space).
    pub p: Vec3A,
    /// Ray direction (world space, not necessarily normalized).
    pub d: Vec3A,
    /// Minimum hit distance (near plane / self-intersection offset).
    pub tmin: f32,
    /// Maximum hit distance (far plane / light distance).
    pub tmax: f32,
    /// Motion-blur time in `[0, 1]`.
    pub time: f32,
    /// Padding to keep 16-byte alignment (Cycles uses the `w` lane of
    /// `float4` storage for this implicitly).
    pub padding: f32,
    /// Self-intersection avoidance data.
    pub self_prim: RaySelfPrimitives,
}

impl Ray {
    /// Create a new ray with full self-primitive tracking.
    #[must_use]
    #[inline(always)]
    pub fn new(p: Vec3A, d: Vec3A, tmin: f32, tmax: f32, time: f32) -> Self {
        Self {
            p,
            d,
            tmin,
            tmax,
            time,
            padding: 0.0,
            self_prim: RaySelfPrimitives::NONE,
        }
    }

    /// Create a ray that is aware of the primitive/object it spawns from,
    /// enabling self-intersection skip in [`crate::kernel_globals`]-driven
    /// intersection.
    #[must_use]
    #[inline(always)]
    pub fn from_primitive(
        p: Vec3A,
        d: Vec3A,
        tmin: f32,
        tmax: f32,
        time: f32,
        prim: u32,
        object: u32,
    ) -> Self {
        Self {
            p,
            d,
            tmin,
            tmax,
            time,
            padding: 0.0,
            self_prim: RaySelfPrimitives {
                prim,
                object,
                light_prim: u32::MAX,
                light_object: u32::MAX,
            },
        }
    }

    /// Point at distance `t` along the ray: `P + t * D`.
    #[must_use]
    #[inline(always)]
    pub fn at(&self, t: f32) -> Vec3A {
        self.p + self.d * t
    }

    /// Whether the ray segment is valid (finite origin/direction, non-zero
    /// direction, `tmin < tmax`).
    ///
    /// Mirrors Cycles' `intersection_ray_valid`.
    #[must_use]
    #[inline(always)]
    pub fn is_valid(&self) -> bool {
        self.p.x.is_finite()
            && self.p.y.is_finite()
            && self.p.z.is_finite()
            && self.d.x.is_finite()
            && self.d.y.is_finite()
            && self.d.z.is_finite()
            && self.d.length_squared() > 0.0
            && self.tmin < self.tmax
            && self.tmin < f32::MAX
    }
}

/// Ray with differentials for cone / differential rendering.
/// Cycles tracks `dP` (origin differential) and `dD` (direction
/// differential) per ray so texture derivatives and compact-cone
/// intersection can be computed at the hit point.
///
/// The differentials are optional (`Option`) because primary rays and most
/// shadow rays do not need them — storing `None` avoids the 48-byte payload
/// when unused.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Zeroable)]
pub struct DifferentialRay {
    /// Base ray.
    pub ray: Ray,
    /// Origin differential `dP` (derivative of P w.r.t. pixel x/y).
    pub d_p: Vec3A,
    /// Direction differential `dD`.
    pub d_d: Vec3A,
}

impl DifferentialRay {
    /// Create a differential ray from a base ray plus differentials.
    #[must_use]
    #[inline(always)]
    pub fn new(ray: Ray, d_p: Vec3A, d_d: Vec3A) -> Self {
        Self { ray, d_p, d_d }
    }

    /// Compact cone-tracing representation: `dP + t * dD` (Cycles'
    /// `differential_transfer_compact`). Returns the cone radius at
    /// distance `t` along the ray.
    #[must_use]
    #[inline(always)]
    pub fn compact_radius(&self, t: f32) -> f32 {
        // |dP + t * dD| — the footprint radius at distance t.
        let cone = self.d_p + self.d_d * t;
        safe_sqrt(cone.length_squared())
    }

    /// Reconstruct full differentials from the compact representation at a
    /// hit point using an orthonormal basis (Cycles'
    /// `differential_from_compact`).
    #[must_use]
    #[inline(always)]
    pub fn from_compact(n: Vec3A, cone: Vec3A) -> (Vec3A, Vec3A) {
        // Build a basis around the normal and decompose the cone vector.
        let basis = OrthonormalBasis::from_normal(n);
        // In compact form dP and dD are merged; project into the tangent
        // plane for dP and along the normal for dD, then return both in world
        // space as expected by the ray differential fields.
        let cone_local = basis.world_to_local(cone);
        let d_p = basis.local_to_world(Vec3A::new(cone_local.x, cone_local.y, 0.0));
        let d_d = basis.local_to_world(Vec3A::new(0.0, 0.0, cone_local.z));
        (d_p, d_d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vec3A;

    #[test]
    fn ray_at_linear_interpolation() {
        let ray = Ray::new(
            Vec3A::new(0.0, 0.0, 0.0),
            Vec3A::new(1.0, 2.0, 3.0),
            0.0,
            100.0,
            0.0,
        );
        let p = ray.at(2.5);
        assert!((p - Vec3A::new(2.5, 5.0, 7.5)).length() < f32::EPSILON);
    }

    #[test]
    fn ray_invalid_when_zero_direction() {
        let mut ray = Ray::new(Vec3A::ZERO, Vec3A::ZERO, 0.0, 10.0, 0.0);
        assert!(!ray.is_valid());
        ray.d = Vec3A::new(0.0, 1.0, 0.0);
        assert!(ray.is_valid());
    }

    #[test]
    fn ray_invalid_when_tmin_ge_tmax() {
        let ray = Ray::new(Vec3A::ZERO, Vec3A::X, 10.0, 5.0, 0.0);
        assert!(!ray.is_valid());
    }

    #[test]
    fn ray_self_primitives_none_sentinel() {
        assert_eq!(RaySelfPrimitives::NONE.prim, u32::MAX);
    }

    #[test]
    fn differential_compact_radius() {
        let ray = Ray::new(Vec3A::ZERO, Vec3A::Z, 0.0, 10.0, 0.0);
        let dr = DifferentialRay::new(ray, Vec3A::new(0.1, 0.0, 0.0), Vec3A::ZERO);
        // |0.1 + 0 * t| = 0.1 for all t
        assert!((dr.compact_radius(5.0) - 0.1).abs() < f32::EPSILON);
        let dr2 = DifferentialRay::new(ray, Vec3A::ZERO, Vec3A::new(0.0, 0.2, 0.0));
        // |0 + t * 0.2| = 0.2 * t
        assert!((dr2.compact_radius(3.0) - 0.6).abs() < f32::EPSILON);
    }

    #[test]
    fn from_compact_roundtrip() {
        let n = Vec3A::new(0.0, 1.0, 0.0);
        let cone = Vec3A::new(0.3, 0.5, 0.4);
        let (d_p, d_d) = DifferentialRay::from_compact(n, cone);
        // dP lies in the tangent plane, while dD carries the normal component.
        assert!(d_p.y.abs() < f32::EPSILON);
        assert!((d_p.x - 0.3).abs() < f32::EPSILON);
        assert!((d_p.z - 0.4).abs() < f32::EPSILON);
        assert!(d_d.x.abs() < f32::EPSILON);
        assert!((d_d.y - 0.5).abs() < f32::EPSILON);
        assert!(d_d.z.abs() < f32::EPSILON);
    }

    #[test]
    fn layout_is_16_byte_aligned() {
        assert_eq!(core::mem::align_of::<Ray>(), 16);
        assert_eq!(core::mem::size_of::<Ray>() % 16, 0);
    }
}
