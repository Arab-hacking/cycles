//! # cycles-math
//!
//! Mathematical primitives for [`cycles-rs`].
//!
//! This crate ports the core of Blender Cycles' [`src/util/math*.h`]
//! (and parts of `src/kernel/util/`) to idiomatic, `no_std`-compatible Rust.
//! It is built on [`glam`](https://crates.io/crates/glam) (`Vec3A`, `Mat4`,
//! `Quat`) as the SIMD backbone. `bytemuck::Pod` is derived only for layouts
//! without padding; `Vec3A`-containing types require explicit GPU packing.
//!
//! ## Mapping to Blender Cycles C++
//!
//! | Cycles C++ | cycles-math Rust |
//! |------------|------------------|
//! | `float3` / `ccl_align(16)` | `glam::Vec3A` (16-byte aligned) |
//! | `float4` | `glam::Vec4` |
//! | `float2` | `glam::Vec2` |
//! | `Transform` / `float4x4` | `glam::Mat4` |
//! | `Quaternion` | `glam::Quat` |
//! | `make_orthonormals(N, &ax, &ay)` | [`OrthonormalBasis::from_normal`] (branchless Duff basis) |
//! | `safe_sqrtf`, `safe_acosf`, `safe_divide` | [`safe_sqrt`], [`safe_acos`], [`safe_divide`] |
//! | `dual<T>{val,dx,dy}` | [`Dual1`], [`Dual2`] |
//! | `Spectrum = float3` | [`Spectrum`] (= `Vec3A`, 3 channels) |
//!
//! ## `unsafe`
//!
//! None. This crate is 100 % safe Rust; all math is pure functions over
//! value types. `bytemuck::Pod` derives are used only where the field layout
//! has no padding; glam's `Vec3A` is not `Pod` and needs explicit GPU packing.

#![no_std]
#![deny(missing_docs)]
#![deny(clippy::all)]
#![warn(clippy::pedantic)]
// Forced inlining is intentional for hot-path renderer helpers.
#![allow(clippy::inline_always)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::missing_panics_doc)]

extern crate alloc;

pub mod basis;
pub mod dual;
pub mod safe;

#[doc(inline)]
pub use basis::{make_orthonormals, OrthonormalBasis};
#[doc(inline)]
pub use dual::{Dual1, Dual2};
#[doc(inline)]
pub use safe::{safe_acos, safe_asin, safe_divide, safe_pow, safe_sqrt};

// ---------------------------------------------------------------------------
// Re-exports of glam types with doc comments tying them to Cycles types.
// ---------------------------------------------------------------------------

pub use glam::{Mat4, Quat, Vec2, Vec3A, Vec4};

/// Alias for [`Vec3A`] matching Cycles' [`Spectrum`] typedef
/// (`using Spectrum = float3`, `SPECTRUM_CHANNELS = 3`).
///
/// Cycles stores RGB spectra as 3-component vectors; the fourth `w` lane of
/// `Vec3A` is unused padding kept 16-byte aligned for SIMD loads.
pub type Spectrum = Vec3A;

/// Number of spectral channels used by Cycles (`SPECTRUM_CHANNELS`).
pub const SPECTRUM_CHANNELS: usize = 3;

/// Machine epsilon for `f32`, mirroring `FLT_EPSILON` from Cycles
/// (`src/util/math_base.h`).
pub const FLT_EPSILON: f32 = f32::EPSILON;

/// Small bias used to avoid self-intersection (shadow acne) when offsetting
/// ray origins. Corresponds to the `1/32` origin bias in Cycles' `ray_offset`.
pub const SELF_INTERSECT_BIAS: f32 = 1.0 / 32.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectrum_is_vec3a() {
        let s: Spectrum = Vec3A::new(0.2, 0.5, 0.8);
        assert!((s.x - 0.2).abs() < f32::EPSILON);
        assert!((s.y - 0.5).abs() < f32::EPSILON);
        assert!((s.z - 0.8).abs() < f32::EPSILON);
    }

    #[test]
    fn flt_epsilon_matches_cycles() {
        // Cycles uses FLT_EPSILON == 1.19209290e-07f for float.
        assert!((FLT_EPSILON - 1.192_092_9e-7_f32).abs() < 1e-10);
    }
}
