//! `AABB` — axis-aligned bounding box, 16-byte aligned for SIMD loads.
//!
//! Port of Cycles' bounding-box concept used throughout `src/bvh/`. Stored
//! as `Vec3A` min/max so each bound is a single 16-byte SIMD load.

use crate::Vec3A;

use bytemuck::Zeroable;

/// Axis-aligned bounding box, 16-byte aligned.
///
/// `min` and `max` are inclusive bounds. An empty box has `min > max`
/// component-wise and is rejected by intersection tests.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Zeroable)]
pub struct AABB {
    /// Minimum corner of the box.
    pub min: Vec3A,
    /// Maximum corner of the box.
    pub max: Vec3A,
}

impl AABB {
    /// Empty sentinel with inverted bounds.
    pub const EMPTY: Self = Self {
        min: Vec3A::new(f32::MAX, f32::MAX, f32::MAX),
        max: Vec3A::new(f32::MIN, f32::MIN, f32::MIN),
    };

    /// Construct a box from its inclusive minimum and maximum corners.
    #[must_use]
    pub fn new(min: Vec3A, max: Vec3A) -> Self {
        Self { min, max }
    }

    /// Union of two AABBs.
    #[must_use]
    #[inline(always)]
    pub fn union(a: AABB, b: AABB) -> Self {
        Self {
            min: a.min.min(b.min),
            max: a.max.max(b.max),
        }
    }

    /// Union with a point.
    #[inline(always)]
    pub fn grow(&mut self, p: Vec3A) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    /// Surface area of the box (used by SAH builder).
    #[must_use]
    #[inline(always)]
    pub fn surface_area(&self) -> f32 {
        let d = self.max - self.min;
        if d.x <= 0.0 || d.y <= 0.0 || d.z <= 0.0 {
            return 0.0;
        }
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }

    /// Centroid of the box.
    #[must_use]
    #[inline(always)]
    pub fn centroid(&self) -> Vec3A {
        (self.min + self.max) * 0.5
    }

    /// Whether the box is valid (non-empty, finite).
    #[must_use]
    #[inline(always)]
    pub fn is_valid(&self) -> bool {
        self.min.x.is_finite()
            && self.min.y.is_finite()
            && self.min.z.is_finite()
            && self.max.x.is_finite()
            && self.max.y.is_finite()
            && self.max.z.is_finite()
            && self.min.x <= self.max.x
            && self.min.y <= self.max.y
            && self.min.z <= self.max.z
    }

    /// Ray–AABB intersection (slab method). Returns `[tmin, tmax]` of the
    /// intersection interval, or `None` if the ray misses the box.
    ///
    /// Mirrors Cycles' `bvh_intersect_aabb` / slab intersection used in
    /// BVH traversal.
    #[must_use]
    #[inline(always)]
    pub fn ray_intersect(&self, ray: &crate::Ray) -> Option<(f32, f32)> {
        let mut tmin = ray.tmin;
        let mut tmax = ray.tmax;

        for i in 0..3 {
            let inv_d = 1.0 / ray.d[i];
            let mut t1 = (self.min[i] - ray.p[i]) * inv_d;
            let mut t2 = (self.max[i] - ray.p[i]) * inv_d;
            if inv_d < 0.0 {
                core::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmax < tmin {
                return None;
            }
        }
        Some((tmin, tmax))
    }
}

impl Default for AABB {
    fn default() -> Self {
        Self::EMPTY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vec3A;

    #[test]
    fn aabb_union_grows() {
        let a = AABB::new(Vec3A::new(0.0, 0.0, 0.0), Vec3A::new(1.0, 1.0, 1.0));
        let b = AABB::new(Vec3A::new(2.0, 2.0, 2.0), Vec3A::new(3.0, 3.0, 3.0));
        let u = AABB::union(a, b);
        assert_eq!(u.min, Vec3A::new(0.0, 0.0, 0.0));
        assert_eq!(u.max, Vec3A::new(3.0, 3.0, 3.0));
    }

    #[test]
    fn aabb_surface_area() {
        let box1 = AABB::new(Vec3A::new(0.0, 0.0, 0.0), Vec3A::new(1.0, 1.0, 1.0));
        assert!((box1.surface_area() - 6.0).abs() < f32::EPSILON);
        let empty = AABB::EMPTY;
        assert_eq!(empty.surface_area(), 0.0);
    }

    #[test]
    fn aabb_ray_intersect_hit() {
        let box1 = AABB::new(Vec3A::new(-1.0, -1.0, -1.0), Vec3A::new(1.0, 1.0, 1.0));
        let ray = crate::Ray::new(
            Vec3A::new(0.0, 0.0, -5.0),
            Vec3A::new(0.0, 0.0, 1.0),
            0.0,
            100.0,
            0.0,
        );
        let hit = box1.ray_intersect(&ray).expect("should hit");
        assert!((hit.0 - 4.0).abs() < f32::EPSILON);
        assert!((hit.1 - 6.0).abs() < f32::EPSILON);
    }

    #[test]
    fn aabb_ray_intersect_zero_thickness_hit() {
        let flat_box = AABB::new(Vec3A::new(-1.0, -1.0, 0.0), Vec3A::new(1.0, 1.0, 0.0));
        let ray = crate::Ray::new(
            Vec3A::new(0.0, 0.0, -1.0),
            Vec3A::new(0.0, 0.0, 1.0),
            0.0,
            100.0,
            0.0,
        );
        let hit = flat_box.ray_intersect(&ray).expect("should hit flat box");
        assert!((hit.0 - 1.0).abs() < f32::EPSILON);
        assert!((hit.1 - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn aabb_ray_intersect_miss() {
        let box1 = AABB::new(Vec3A::new(-1.0, -1.0, -1.0), Vec3A::new(1.0, 1.0, 1.0));
        let ray = crate::Ray::new(
            Vec3A::new(10.0, 0.0, 0.0),
            Vec3A::new(1.0, 0.0, 0.0),
            0.0,
            100.0,
            0.0,
        );
        assert!(box1.ray_intersect(&ray).is_none());
    }

    #[test]
    fn aabb_is_16_byte_aligned() {
        assert_eq!(core::mem::align_of::<AABB>(), 16);
        assert_eq!(core::mem::size_of::<AABB>() % 16, 0);
    }
}
