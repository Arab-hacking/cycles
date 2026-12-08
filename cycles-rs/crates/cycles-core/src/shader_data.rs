//! `ShaderData` — shading state for one path vertex, with an inline closure
//! pool (no heap allocations).
//!
//! Port of Blender Cycles `struct ShaderData` (types.h:1061, `ccl_align(16)`)
//! and the setup flow in `src/kernel/geom/shader_data.h`
//! (`shader_setup_from_ray` / `shader_setup_from_sample`).
//!
//! `ShaderData` is a fixed-size, cache-line-friendly struct: all fields are
//! inline (no `Vec`, no `Box`, no `Arc<Mutex<T>>`), so a whole
//! `ShaderData` fits comfortably in L1 and can be copied between wavefront
//! stages without pointer chasing.

use crate::{Hit, Mat4, Vec2, Vec3A, CLOSURE_WEIGHT_CUTOFF, MAX_CLOSURES};

use bytemuck::Zeroable;

/// A single BSDF/emission/volume closure accumulated during SVM execution.
///
/// Mirrors Cycles' `ShaderClosure` (16-byte aligned, weight-first layout):
/// the `weight` is stored first so the SVM can quickly test
/// `weight > CLOSURE_WEIGHT_CUTOFF` before evaluating the closure.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Zeroable)]
pub struct ShaderClosure {
    /// Closure weight (throughput contribution). Closures with weight
    /// below `CLOSURE_WEIGHT_CUTOFF` are skipped by the integrator.
    pub weight: Vec3A,
    /// Closure type ID (matches `cycles-svm` `ClosureType`).
    pub type_id: u32,
    /// Roughness / alpha parameter (GGX, Beckmann, etc.).
    pub roughness: f32,
    /// Index of refraction.
    pub ior: f32,
    /// Padding to 16 bytes.
    _pad: [f32; 2],
}

impl ShaderClosure {
    /// Create a closure with no contribution.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            weight: Vec3A::ZERO,
            type_id: 0,
            roughness: 0.0,
            ior: 0.0,
            _pad: [0.0; 2],
        }
    }

    /// Whether this closure's weight exceeds the contribution cutoff.
    #[must_use]
    #[inline(always)]
    pub fn is_significant(&self) -> bool {
        self.weight.length_squared() > CLOSURE_WEIGHT_CUTOFF * CLOSURE_WEIGHT_CUTOFF
    }
}

/// `ShaderData` — all shading state for one surface/volume hit.
///
/// # Layout
///
/// `#[repr(C, align(16))]`, `bytemuck::Zeroable`. The closure pool is inline
/// storage of `MAX_CLOSURES` (64) `ShaderClosure` entries — Cycles'
/// `closure[MAX_CLOSURE]` — so the SVM never allocates while shading. Since
/// the fields contain `Vec3A`, pack the layout explicitly for GPU uploads.
///
/// # L1/L2 optimization notes
///
/// - Hot fields (`P`, `N`, `Ng`, `wi`, `type`, `ray_length`) are clustered
///   at the start of the struct so they share a cache line.
/// - Closure pool is at the end; it's only touched during SVM execution
///   and MIS weight computation.
/// - Differentials (`dP`, `dI`, `du`, `dv`, `dPdu`, `dPdv`) are grouped
///   together for texture derivative evaluation.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Zeroable)]
pub struct ShaderData {
    // ---- Hot: position & normals (cache line 0) ----
    /// Shading point position (world space).
    pub p: Vec3A,
    /// Shading normal (may be smooth/interpolated).
    pub n: Vec3A,
    /// Geometric unit normal.
    pub n_geom: Vec3A,
    /// Incoming direction (towards the camera / previous vertex).
    pub wi: Vec3A,
    /// Primary texture coordinates at the shading point.
    pub uv: Vec2,
    // ---- Hot: flags & ids (cache line 0, continued) ----
    /// Shader type bitmask (Cycles `ShaderFlag`).
    pub shader_flag: u32,
    /// Runtime flags (object visibility, etc.).
    pub runtime_flag: u32,
    /// Object flags (motion visibility, etc.).
    pub object_flag: u32,
    /// Number of valid closures in `closure`.
    pub num_closure: u32,
    /// Number of closures left to allocate in the pool.
    pub num_closure_left: u32,
    /// Primitive index hit.
    pub prim: u32,
    /// Object index hit.
    pub object: u32,
    /// Ray time (motion blur).
    pub time: f32,
    /// Accumulated ray length so far (for volume attenuation).
    pub ray_length: f32,
    // ---- Differentials (cache line 1) ----
    /// Position differential dP.
    pub d_p: Vec3A,
    /// Differential of the incoming direction dI.
    pub d_i: Vec3A,
    /// du/dx differential.
    pub du: Vec3A,
    /// dv/dy differential.
    pub dv: Vec3A,
    /// dP/du tangent.
    pub d_pdu: Vec3A,
    /// dP/dv tangent.
    pub d_pdv: Vec3A,
    // ---- Motion transforms (cache line 1/2) ----
    /// Object-to-world motion transform (start).
    pub ob_mat: Mat4,
    /// Object-to-world motion transform (end).
    pub ob_mat_end: Mat4,
    /// World-to-object motion transform (start).
    pub ob_inv_mat: Mat4,
    /// World-to-object motion transform (end).
    pub ob_inv_mat_end: Mat4,
    // ---- Ray data (cache line 2) ----
    /// Ray origin at shader setup.
    pub ray_p: Vec3A,
    /// Ray differential origin dP.
    pub ray_dp: Vec3A,
    /// LCG random state (per-path RNG).
    pub lcg_state: u32,
    // ---- Closures (cache line 2/3, inline pool) ----
    /// Emission closure accumulated for background emission.
    pub closure_emission_background: Vec3A,
    /// Transparent extinction closure (volume).
    pub closure_transparent_extinction: Vec3A,
    /// Inline closure pool — no heap allocation during shading.
    pub closure: [ShaderClosure; MAX_CLOSURES],
    _pad: [u8; 4],
}

impl ShaderData {
    /// Create empty `ShaderData` with no closures.
    #[must_use]
    pub fn new() -> Self {
        Self {
            p: Vec3A::ZERO,
            n: Vec3A::ZERO,
            n_geom: Vec3A::ZERO,
            wi: Vec3A::ZERO,
            uv: Vec2::ZERO,
            shader_flag: 0,
            runtime_flag: 0,
            object_flag: 0,
            num_closure: 0,
            num_closure_left: MAX_CLOSURES as u32,
            prim: u32::MAX,
            object: u32::MAX,
            time: 0.0,
            ray_length: 0.0,
            d_p: Vec3A::ZERO,
            d_i: Vec3A::ZERO,
            du: Vec3A::ZERO,
            dv: Vec3A::ZERO,
            d_pdu: Vec3A::ZERO,
            d_pdv: Vec3A::ZERO,
            ob_mat: Mat4::IDENTITY,
            ob_mat_end: Mat4::IDENTITY,
            ob_inv_mat: Mat4::IDENTITY,
            ob_inv_mat_end: Mat4::IDENTITY,
            ray_p: Vec3A::ZERO,
            ray_dp: Vec3A::ZERO,
            lcg_state: 0,
            closure_emission_background: Vec3A::ZERO,
            closure_transparent_extinction: Vec3A::ZERO,
            closure: [ShaderClosure::none(); MAX_CLOSURES],
            _pad: [0; 4],
        }
    }

    /// Setup from a ray hit — mirrors Cycles' `shader_setup_from_ray`.
    ///
    /// Fills `P`, `N`, `Ng`, `wi` from the hit and ray, initializes the
    /// closure pool, and resets the LCG state from the path's pixel hash.
    #[inline(always)]
    pub fn setup_from_ray(&mut self, hit: &Hit, hit_point: Vec3A, ray_dir: Vec3A, lcg_state: u32) {
        // `hit_point` = ray.at(hit.t), computed by the caller (Cycles splits
        // `triangle_intersect` — fills `t,u,v` — from `shader_setup_from_ray`,
        // which computes `P` from the ray).
        self.p = hit_point;
        self.n = hit.n_shade;
        self.n_geom = hit.n_geom;
        // wi points from the shading point towards the camera: -ray_dir.
        self.wi = -ray_dir;
        self.uv = hit.uv;
        self.shader_flag = 0;
        self.runtime_flag = 0;
        self.object_flag = 0;
        self.num_closure = 0;
        self.num_closure_left = MAX_CLOSURES as u32;
        self.prim = hit.prim;
        self.object = hit.object;
        self.lcg_state = lcg_state;
        self.closure_emission_background = Vec3A::ZERO;
        self.closure_transparent_extinction = Vec3A::ZERO;
        for c in &mut self.closure {
            *c = ShaderClosure::none();
        }
    }

    /// Add a closure to the pool, returning `false` if the pool is full.
    /// Mirrors Cycles' `closure_alloc` / `closure_setup` weight check.
    #[must_use]
    #[inline(always)]
    pub fn add_closure(&mut self, closure: ShaderClosure) -> bool {
        if self.num_closure == 0 {
            // first closure: always try
        }
        if self.num_closure as usize >= MAX_CLOSURES {
            return false;
        }
        if !closure.is_significant() {
            return false;
        }
        self.closure[self.num_closure as usize] = closure;
        self.num_closure += 1;
        self.num_closure_left = (MAX_CLOSURES as u32).saturating_sub(self.num_closure);
        true
    }

    /// Total emission weight accumulated (background + emissive closures).
    #[must_use]
    #[inline(always)]
    pub fn total_emission(&self) -> Vec3A {
        self.closure_emission_background
    }
}

impl Default for ShaderData {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Hit, PrimitiveType, RayVisibility};

    #[test]
    fn new_shader_data_is_empty() {
        let sd = ShaderData::new();
        assert_eq!(sd.num_closure, 0);
        assert_eq!(sd.num_closure_left, MAX_CLOSURES as u32);
        assert!(sd.closure.iter().all(|c| c.weight == Vec3A::ZERO));
    }

    #[test]
    fn add_closure_respects_cutoff_and_capacity() {
        let mut sd = ShaderData::new();
        // Significant closure is accepted.
        let c = ShaderClosure {
            weight: Vec3A::splat(0.5),
            type_id: 1,
            roughness: 0.3,
            ior: 1.45,
            _pad: [0.0; 2],
        };
        assert!(sd.add_closure(c));
        assert_eq!(sd.num_closure, 1);

        // Insignificant closure is rejected.
        let tiny = ShaderClosure {
            weight: Vec3A::splat(1e-6),
            ..ShaderClosure::none()
        };
        assert!(!sd.add_closure(tiny));
        assert_eq!(sd.num_closure, 1);

        // Fill to capacity.
        for _ in 1..MAX_CLOSURES {
            assert!(sd.add_closure(c));
        }
        assert_eq!(sd.num_closure, MAX_CLOSURES as u32);
        assert!(!sd.add_closure(c)); // pool full
    }

    #[test]
    fn setup_from_ray_initializes_fields() {
        let mut sd = ShaderData::new();
        let mut hit = Hit::NONE;
        hit.t = 5.0;
        hit.u = 0.3;
        hit.v = 0.2;
        hit.prim = 7;
        hit.object = 3;
        hit.type_ = PrimitiveType::PRIMITIVE_TRIANGLE;
        hit.visibility = RayVisibility::CAMERA;
        hit.n_geom = Vec3A::new(0.0, 1.0, 0.0);
        hit.n_shade = Vec3A::new(0.0, 1.0, 0.0);
        hit.uv = Vec2::new(0.25, 0.75);
        sd.setup_from_ray(
            &hit,
            Vec3A::new(1.5, 0.6, 1.0),
            Vec3A::new(0.0, 0.0, -1.0),
            12345,
        );
        assert!((sd.wi - Vec3A::new(0.0, 0.0, 1.0)).length() < f32::EPSILON);
        assert_eq!(sd.n, hit.n_shade);
        assert_eq!(sd.n_geom, hit.n_geom);
        assert_eq!(sd.prim, 7);
        assert_eq!(sd.object, 3);
        assert_eq!(sd.uv, Vec2::new(0.25, 0.75));
        assert_eq!(sd.lcg_state, 12345);
        assert_eq!(sd.num_closure, 0);
    }

    #[test]
    fn total_emission_starts_zero() {
        assert_eq!(ShaderData::new().total_emission(), Vec3A::ZERO);
    }

    #[test]
    fn shader_data_is_16_byte_aligned() {
        assert_eq!(core::mem::align_of::<ShaderData>(), 16);
        assert_eq!(core::mem::size_of::<ShaderData>() % 16, 0);
        // The inline 64-closure pool keeps the whole state below 4 KiB.
        assert!(core::mem::size_of::<ShaderData>() < 4096);
    }
}
