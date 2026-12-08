//! # cycles-bvh
//!
//! BVH acceleration structure for [`cycles-rs`] (Stage 2).
//!
//! Implements a 4-wide QBVH with 64-byte cache-line-aligned nodes, SIMD
//! ray traversal (`std::simd::f32x4`), SAH-based top-down building, and
//! Woop watertight triangle intersection. The `AccelStructure` trait
//! abstracts over software QBVH and future hardware backends (`Embree`,
//! `OptiX`, `Vulkan RT`).
//!
//! ## Mapping to C++
//! | Cycles C++ | cycles-bvh Rust |
//! |------------|-----------------|
//! | `src/bvh/bvh.h` / `BVHNode` | `QbvhNode` (64B, 4-wide) |
//! | `src/bvh/bvh_build.cpp` (SAH builder) | `BVH::build` |
//! | `src/kernel/bvh/` traversal | `BVH::intersect` / `traverse` |
//! | `wide::f32x4` SIMD AABB tests | `std::simd::f32x4` slab test |
//! | Woop watertight tri-intersect | `cycles_kernel::ray_triangle_intersect` |
//!
//! ## `unsafe`
//! None in public code. SIMD traversal uses safe `std::simd` operations.

#![no_std]
#![deny(missing_docs)]
#![deny(clippy::all)]
#![warn(clippy::pedantic)]
// Forced inlining is intentional for hot-path renderer helpers.
#![allow(clippy::inline_always)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::missing_panics_doc)]

extern crate alloc;

use alloc::vec::Vec;

pub mod builder;
pub mod traversal;
pub mod woop;

// Re-exports for convenience.
/// Traversal counters useful for profiling.
pub use traversal::TraversalStats;
/// Watertight ray-triangle intersection helper.
pub use woop::woop_triangle_intersect;

use cycles_core::{Hit, PrimitiveRef, QbvhChild, QbvhNode, Ray, Vertex, AABB};
use cycles_math::Vec3A;

/// Trait abstracting an acceleration structure. Object-safe so the
/// wavefront integrator can hold `&dyn AccelStructure` and swap backends
/// (`QBVH`, `Embree`, `OptiX`, `Vulkan RT`) without recompiling.
pub trait AccelStructure {
    /// Intersect a ray with the acceleration structure, returning the
    /// closest hit within `[ray.tmin, ray.tmax]`.
    #[must_use]
    fn intersect(&self, ray: &Ray, globals: &cycles_core::KernelGlobals<'_>) -> Option<Hit>;

    /// Test whether any hit exists (shadow-ray query). Faster than
    /// `intersect` because it can stop at the first hit.
    #[must_use]
    fn intersect_any(&self, ray: &Ray, globals: &cycles_core::KernelGlobals<'_>) -> bool;

    /// Return the scene-space bounding box of all geometry.
    #[must_use]
    fn bounds(&self) -> AABB;
}

/// A reference to a flattened triangle: indices into the global vertex
/// array, plus the object/primitive IDs for hit reporting.
#[derive(Copy, Clone, Debug)]
pub struct TriangleRef {
    /// Indices of the triangle's three vertices.
    pub v: [u32; 3],
    /// Object containing the triangle.
    pub object_id: u32,
    /// Primitive index within the object.
    pub prim_id: u32,
}

/// The QBVH acceleration structure. Owns all nodes and primitive refs;
/// borrows vertex data from the scene (lifetime `'a`).
pub struct BVH<'a> {
    /// QBVH nodes, 64-byte aligned, 4-wide.
    pub nodes: Vec<QbvhNode>,
    /// Primitive references (`object_id`, `prim_id`) indexed by QBVH leaf
    /// child indices.
    pub primitives: Vec<PrimitiveRef>,
    /// Flattened triangle data (vertex indices + object/prim IDs).
    pub triangles: Vec<TriangleRef>,
    /// World-space vertices and attributes (borrowed from scene, indexed by triangle refs).
    pub vertices: &'a [Vertex],
    /// Scene-space bounding box of all geometry.
    pub bounds: AABB,
    /// Quantisation parameters: `scene_min + quantized * scale`.
    pub quant_min: Vec3A,
    /// Quantization scale used to decode child bounds.
    pub quant_scale: Vec3A,
    /// Maximum primitives per leaf before splitting.
    pub max_prims_per_leaf: u32,
}

impl<'a> BVH<'a> {
    /// Build a QBVH from triangles and world-space vertices with attributes.
    #[must_use]
    pub fn build(
        triangles: &[TriangleRef],
        vertices: &'a [Vertex],
        max_prims_per_leaf: u32,
    ) -> Self {
        builder::build(triangles, vertices, max_prims_per_leaf)
    }

    /// Number of QBVH nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Number of primitives.
    #[must_use]
    pub fn primitive_count(&self) -> usize {
        self.primitives.len()
    }
}

impl AccelStructure for BVH<'_> {
    fn intersect(&self, ray: &Ray, _globals: &cycles_core::KernelGlobals<'_>) -> Option<Hit> {
        traversal::intersect(self, ray)
    }

    fn intersect_any(&self, ray: &Ray, _globals: &cycles_core::KernelGlobals<'_>) -> bool {
        traversal::intersect_any(self, ray)
    }

    fn bounds(&self) -> AABB {
        self.bounds
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn bvh_empty() {
        let bvh = BVH::build(&[], &[], 4);
        assert_eq!(bvh.node_count(), 0);
        assert_eq!(bvh.primitive_count(), 0);
        assert_eq!(bvh.bounds.min, AABB::EMPTY.min);
        assert_eq!(bvh.bounds.max, AABB::EMPTY.max);
    }

    #[test]
    fn bvh_single_triangle() {
        let vertices: Vec<Vertex> = vec![
            Vertex::new(Vec3A::new(-1.0, -1.0, 0.0)),
            Vertex::new(Vec3A::new(1.0, -1.0, 0.0)),
            Vertex::new(Vec3A::new(0.0, 1.0, 0.0)),
        ];
        let triangles = vec![TriangleRef {
            v: [0, 1, 2],
            object_id: 0,
            prim_id: 0,
        }];
        let bvh = BVH::build(&triangles, &vertices, 4);
        assert!(bvh.node_count() > 0);
        assert_eq!(bvh.primitive_count(), 1);
        assert!(bvh.bounds().is_valid());
    }

    #[test]
    fn bvh_intersect_hit() {
        let vertices: Vec<Vertex> = vec![
            Vertex::new(Vec3A::new(-1.0, -1.0, 0.0)),
            Vertex::new(Vec3A::new(1.0, -1.0, 0.0)),
            Vertex::new(Vec3A::new(0.0, 1.0, 0.0)),
        ];
        let triangles = vec![TriangleRef {
            v: [0, 1, 2],
            object_id: 0,
            prim_id: 0,
        }];
        let bvh = BVH::build(&triangles, &vertices, 4);

        let ray = Ray::new(
            Vec3A::new(0.0, 0.0, -5.0),
            Vec3A::new(0.0, 0.0, 1.0),
            0.001,
            100.0,
            0.0,
        );
        let globals = cycles_core::KernelGlobals::default();
        let hit = bvh.intersect(&ray, &globals);
        assert!(hit.is_some());
        let hit = hit.unwrap();
        assert!(hit.is_hit());
        assert!((hit.t - 5.0).abs() < 0.1);
    }

    #[test]
    fn bvh_interpolates_normals_and_uvs_at_hit() {
        let vertices = vec![
            Vertex {
                p: Vec3A::new(-1.0, -1.0, 0.0),
                n: Vec3A::X,
                uv: cycles_core::Vec2::new(0.0, 0.0),
            },
            Vertex {
                p: Vec3A::new(1.0, -1.0, 0.0),
                n: Vec3A::Y,
                uv: cycles_core::Vec2::new(1.0, 0.0),
            },
            Vertex {
                p: Vec3A::new(0.0, 1.0, 0.0),
                n: Vec3A::Z,
                uv: cycles_core::Vec2::new(0.0, 1.0),
            },
        ];
        let triangles = vec![TriangleRef {
            v: [0, 1, 2],
            object_id: 0,
            prim_id: 0,
        }];
        let bvh = BVH::build(&triangles, &vertices, 4);
        let ray = Ray::new(
            Vec3A::new(0.0, 0.0, -5.0),
            Vec3A::Z,
            0.001,
            100.0,
            0.0,
        );

        let hit = bvh.intersect(&ray, &cycles_core::KernelGlobals::default()).unwrap();

        assert!((hit.u - 0.25).abs() < 1e-5);
        assert!((hit.v - 0.5).abs() < 1e-5);
        assert!((hit.uv - cycles_core::Vec2::new(0.25, 0.5)).length() < 1e-5);
        let expected_normal = Vec3A::new(0.25, 0.25, 0.5).normalize();
        assert!((hit.n_shade - expected_normal).length() < 1e-5);
        assert_eq!(hit.n_geom, Vec3A::Z);
    }

    #[test]
    fn bvh_intersect_miss() {
        let vertices: Vec<Vertex> = vec![
            Vertex::new(Vec3A::new(-1.0, -1.0, 0.0)),
            Vertex::new(Vec3A::new(1.0, -1.0, 0.0)),
            Vertex::new(Vec3A::new(0.0, 1.0, 0.0)),
        ];
        let triangles = vec![TriangleRef {
            v: [0, 1, 2],
            object_id: 0,
            prim_id: 0,
        }];
        let bvh = BVH::build(&triangles, &vertices, 4);

        let ray = Ray::new(
            Vec3A::new(10.0, 0.0, 0.0),
            Vec3A::new(1.0, 0.0, 0.0),
            0.001,
            100.0,
            0.0,
        );
        let globals = cycles_core::KernelGlobals::default();
        assert!(!bvh.intersect_any(&ray, &globals));
        assert!(bvh.intersect(&ray, &globals).is_none());
    }

    #[test]
    fn accel_structure_is_object_safe() {
        fn takes_dyn(_: &dyn AccelStructure) {}
        let bvh = BVH::build(&[], &[], 4);
        takes_dyn(&bvh);
    }
}
