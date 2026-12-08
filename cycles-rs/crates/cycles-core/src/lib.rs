//! # cycles-core
//!
//! Core ray-tracing data structures for [`cycles-rs`], porting Blender
//! Cycles' `src/kernel/types.h` (`Ray`, `Intersection`, `ShaderData`,
//! `KernelData`, `KernelGlobalsCPU`) and `src/kernel/bvh/util.h`
//! (`ray_offset`) to Rust.
//!
//! ## Design summary
//!
//! - Scalar-only records derive `bytemuck::{Pod, Zeroable}`. Structures that
//!   contain `Vec3A` are `Zeroable` but not `Pod`, since glam does not guarantee
//!   its extra SIMD lane as part of the logical value; pack these for GPU upload.
//! - `Ray` and `DifferentialRay` are flat value types with optional
//!   differentials stored `Option<>` — no heap allocation, no `Arc<Mutex<T>>`.
//! - `Hit` is the Rust analog of Cycles' `Intersection` (`t, u, v, prim,
//!   object, type`).
//! - `ShaderData` is a fixed-size, cache-line-friendly struct holding the
//!   shading state for one path vertex (no heap, `closure` pool is inline
//!   storage of 64 `ShaderClosure` entries).
//! - `KernelGlobals<'a>` holds immutable `&'a [T]` slices for geometry,
//!   BVH, textures, lights, and SVM bytecode — the Rust replacement for
//!   Cycles' `ccl_global KernelGlobals *kg` / `KernelGlobalsCPU`. It is
//!   `Sync` and safe to share across threads after `Scene::update`.
//! - `offset_ray` implements the Wachter-Binder ray-origin offset
//!   (Ray Tracing Gems ch. 6) to eliminate shadow acne.
//!
//! ## `unsafe`
//!
//! None in this crate. `bytemuck::Pod` derives are limited to types whose
//! fields have no padding; records containing `Vec3A` require explicit packing
//! before raw-byte upload.

#![no_std]
#![deny(missing_docs)]
#![deny(clippy::all)]
#![warn(clippy::pedantic)]
// Forced inlining is intentional for hot-path renderer helpers.
#![allow(clippy::inline_always)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::missing_panics_doc)]
#![allow(clippy::cast_possible_truncation)]

extern crate cycles_math;

pub use cycles_math::{
    basis, dual, safe, Mat4, Quat, Spectrum, Vec2, Vec3A, Vec4, FLT_EPSILON, SPECTRUM_CHANNELS,
};

pub mod aabb;
pub mod hit;
pub mod kernel_globals;
pub mod offset;
pub mod qbvh_node;
pub mod ray;
pub mod shader_data;

// Re-exports for convenience.
#[doc(inline)]
pub use aabb::AABB;
#[doc(inline)]
pub use hit::Hit;
#[doc(inline)]
pub use kernel_globals::{
    build_globals, BvhNode, Emission, KernelCamera, KernelGlobals, Light, LightId, MeshId,
    ShaderId, Triangle, Vertex,
};
#[doc(inline)]
pub use offset::{intersection_ray_valid, intersection_t_offset, offset_ray};
#[doc(inline)]
pub use qbvh_node::{PrimitiveRef, QbvhChild, QbvhNode};
#[doc(inline)]
pub use ray::{DifferentialRay, Ray};
#[doc(inline)]
pub use shader_data::ShaderData;

// ---------------------------------------------------------------------------
// PrimitiveType — mirrors Cycles' `enum PrimitiveType` (types.h).
// ---------------------------------------------------------------------------

/// Type of a traced primitive, matching Cycles' `enum PrimitiveType`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Zeroable)]
#[allow(non_camel_case_types)] // Preserve the upstream Cycles identifiers.
pub enum PrimitiveType {
    PRIMITIVE_NONE = 0,
    PRIMITIVE_TRIANGLE = 1,
    PRIMITIVE_QUAD = 2,
    PRIMITIVE_SPHERE = 3,
    PRIMITIVE_DISK = 4,
    PRIMITIVE_BOX = 5,
    PRIMITIVE_POINTCLOUD = 6,
    PRIMITIVE_HAIR = 7,
    PRIMITIVE_CURVE = 8,
    PRIMITIVE_VOLUME = 9,
    PRIMITIVE_BVH = 10,
    PRIMITIVE_INSTANCE = 11,
}

/// Visibility mask for ray-object intersection (mirrors Cycles'
/// `path_ray_visibility` / object visibility flags).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Zeroable)]
#[allow(non_camel_case_types)] // Preserve the upstream Cycles identifiers.
pub enum RayVisibility {
    NONE = 0,
    CAMERA = 1 << 0,
    TRANSMIT = 1 << 1,
    DIFFUSE = 1 << 2,
    GLOSSY = 1 << 3,
    VOLUME_SCATTER = 1 << 4,
    SHADOW_OPAQUE = 1 << 5,
    SHADOW_TRANSPARENT = 1 << 6,
    SHADOW = Self::SHADOW_OPAQUE as u32 | Self::SHADOW_TRANSPARENT as u32,
    RAYCAST = 1 << 7,
}

/// Number of inline closure slots in `ShaderData`, matching Cycles'
/// `MAX_CLOSURE = 64`.
pub const MAX_CLOSURES: usize = 64;

/// Closure weight cutoff — closures below this weight are skipped
/// (Cycles' `CLOSURE_WEIGHT_CUTOFF = 1e-5f`).
pub const CLOSURE_WEIGHT_CUTOFF: f32 = 1e-5;

use bytemuck::Zeroable;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_closures_matches_cycles() {
        assert_eq!(MAX_CLOSURES, 64);
    }

    #[test]
    fn closure_cutoff_matches_cycles() {
        assert!((CLOSURE_WEIGHT_CUTOFF - 1e-5).abs() < f32::EPSILON);
    }
}
