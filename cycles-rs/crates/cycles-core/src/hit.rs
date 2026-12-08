//! `Hit` — the intersection result, analogous to Cycles'
//! `struct Intersection` (types.h).
//!
//! Stores the hit distance `t`, barycentric `u`/`v`, primitive/object
//! indices, primitive type, interpolated UV coordinates, and the geometric
//! / shading normals needed for shading setup.

use crate::{PrimitiveType, RayVisibility, Vec2, Vec3A};

use bytemuck::Zeroable;

/// The result of a ray–primitive intersection test.
///
/// Mirrors Cycles' `Intersection`:
/// ```c
/// struct Intersection {
///     float t, u, v;
///     int prim, object;
///     PrimitiveType type;
/// };
/// ```
///
/// Cycles fills `Intersection{object, prim, type=PRIMITIVE_TRIANGLE, u, v, t}`
/// after `triangle_intersect` passes the visibility test. Here `Hit` is a
/// plain value type (no heap, no pointers) so it can live in `SoA` hit
/// buffers and be passed by value through the wavefront stages.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Zeroable)]
pub struct Hit {
    /// Hit distance along the ray (`t`). `f32::MAX` means "no hit".
    pub t: f32,
    /// Barycentric u (triangle: weight of vertex 1).
    pub u: f32,
    /// Barycentric v (triangle: weight of vertex 2).
    pub v: f32,
    /// Primitive index within the object / mesh.
    pub prim: u32,
    /// Object index within the scene.
    pub object: u32,
    /// Type of primitive hit.
    pub type_: PrimitiveType,
    /// Ray-visibility mask that was active when the hit was recorded.
    pub visibility: RayVisibility,
    /// Geometric unit normal at the hit point.
    pub n_geom: Vec3A,
    /// Shading unit normal at the hit point (may differ from `n_geom` for
    /// smooth-normal meshes).
    pub n_shade: Vec3A,
    /// Interpolated primary texture coordinates at the hit point.
    pub uv: Vec2,
    /// Padding to keep 16-byte alignment.
    _pad: [f32; 2],
}

impl Hit {
    /// "Miss" sentinel — `t == f32::MAX`, used to initialize hit buffers
    /// before intersection traversal.
    pub const NONE: Self = Self {
        t: f32::MAX,
        u: 0.0,
        v: 0.0,
        prim: u32::MAX,
        object: u32::MAX,
        type_: PrimitiveType::PRIMITIVE_NONE,
        visibility: RayVisibility::NONE,
        n_geom: Vec3A::ZERO,
        n_shade: Vec3A::ZERO,
        uv: Vec2::ZERO,
        _pad: [0.0; 2],
    };

    /// Whether this hit represents a real intersection (`t != f32::MAX`).
    #[must_use]
    #[inline(always)]
    pub fn is_hit(&self) -> bool {
        self.t < f32::MAX
    }

    /// Barycentric weight of vertex 0: `w = 1 - u - v`.
    #[must_use]
    #[inline(always)]
    pub fn w(&self) -> f32 {
        1.0 - self.u - self.v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hit_none_is_miss() {
        assert!(!Hit::NONE.is_hit());
        assert_eq!(Hit::NONE.t, f32::MAX);
    }

    #[test]
    fn hit_barycentric_w() {
        let h = Hit {
            t: 5.0,
            u: 0.25,
            v: 0.25,
            prim: 0,
            object: 0,
            type_: PrimitiveType::PRIMITIVE_TRIANGLE,
            visibility: RayVisibility::CAMERA,
            n_geom: Vec3A::Z,
            n_shade: Vec3A::Z,
            uv: Vec2::ZERO,
            _pad: [0.0; 2],
        };
        assert!((h.w() - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn hit_is_16_byte_aligned() {
        assert_eq!(core::mem::align_of::<Hit>(), 16);
        assert_eq!(core::mem::size_of::<Hit>() % 16, 0);
    }
}
