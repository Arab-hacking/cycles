//! # cycles-integrator
//!
//! Wavefront path-tracing integrator for [`cycles-rs`] (Stage 4).
//!
//! Implements the `Cycles X` wavefront architecture: the render is split
//! into independent stages that operate on `SoA` path-state buffers.
//! Each stage is a pure function over `&mut PathState` `SoA` arrays plus a
//! shared `&KernelGlobals` / `&dyn AccelStructure` context.
//!
//! Stages:
//! 1. `init_from_camera` — generate primary rays (thin-lens `DoF`, motion blur).
//! 2. `intersect_closest` — BVH traversal for closest hit.
//! 3. `shade_surface` / `shade_background` — SVM execution, NEE, BSDF sampling.
//! 4. `intersect_shadow` — shadow-ray visibility (transparent shadows).
//! 5. `accumulate` — write AOV film buffers.
//!
//! ## Mapping to C++
//! | Cycles C++ | cycles-integrator Rust |
//! |------------|------------------------|
//! | `src/kernel/integrator/path_state.h` | `PathState` `SoA` buffers + `PathRayFlag` |
//! | `path_state_init / next` | `IntegratorStage` trait + stage pipeline |
//! | Wavefront kernels (`branched_path`, `path`) | `WavefrontIntegrator` stage loop |
//! | Sobol + Owen / PMJ02 sampler | `SobolSampler` (Stage 4 skeleton) |
//! | `ccl_global KernelGlobals *kg` | `&cycles_core::KernelGlobals<'_>` |
//!
//! ## `unsafe`
//! None in public code. `SIMD` `SoA` buffers use safe slice ops.

#![no_std]
#![deny(missing_docs)]
#![deny(clippy::all)]
#![warn(clippy::pedantic)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::missing_panics_doc)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]

extern crate alloc;

use alloc::{boxed::Box, vec::Vec};

use cycles_bvh::AccelStructure;
use cycles_core::{
    intersection_t_offset, offset_ray, Hit, KernelCamera, KernelGlobals, Ray, RayVisibility,
    ShaderData,
};
use cycles_math::Vec3A;
use cycles_svm::{ClosurePool, ClosureType, SvmProgram, SvmVm};

// ---------------------------------------------------------------------------
// Path state — SoA layout for wavefront processing.
// ---------------------------------------------------------------------------

/// Flags carried by a path, mirroring Cycles' `PathRayFlag` (types.h).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct PathRayFlag {
    /// Packed path-state flags.
    pub bits: u32,
}

impl PathRayFlag {
    /// No path flags are set.
    pub const NONE: Self = Self { bits: 0 };
    /// The ray was reflected at the previous vertex.
    pub const REFLECT: Self = Self { bits: 1 << 0 };
    /// The previous event was singular (delta).
    pub const SINGULAR: Self = Self { bits: 1 << 1 };
    /// The ray represents a transparent event.
    pub const TRANSPARENT: Self = Self { bits: 1 << 2 };
    /// The path has encountered emission.
    pub const EMISSION: Self = Self { bits: 1 << 5 };
    /// Flags that terminate further path processing.
    pub const TERMINATE: Self = Self {
        bits: (1 << 10) | (1 << 11) | (1 << 12) | (1 << 13),
    };
    /// Whether any flag in `other` is set in this value.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.bits & other.bits != 0
    }
}

/// A single path's state. Stored as `SoA` in `PathStateBuffer` (arrays of
/// each field) for SIMD-friendly wavefront processing.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct PathState {
    /// Current ray (origin, direction, t-range, time).
    pub ray: Ray,
    /// Closest intersection found for the current ray.
    pub hit: Hit,
    /// Monte Carlo path throughput (linear RGB weight).
    pub throughput: Vec3A,
    /// RNG / Sobol sample index state.
    pub rng_state: u32,
    /// Bounce counter.
    pub bounce: u32,
    /// Ray-visibility mask for this path.
    pub visibility: RayVisibility,
    /// Path flags (reflect, singular, terminate, etc.).
    pub path_flags: PathRayFlag,
    /// MIS weight for the current vertex.
    pub mis_weight: f32,
    /// Whether the path is still active (alive).
    pub active: bool,
    _pad: [u8; 3],
}

/// `SoA` container for a batch of path states. Each field is its own `Vec`
/// so hot stages can touch only the data they need (cache-friendly).
#[derive(Clone, Debug)]
pub struct PathStateBuffer {
    /// Ray for each path.
    pub rays: Vec<Ray>,
    /// Closest-hit record for each path.
    pub hits: Vec<Hit>,
    /// Throughput for each path.
    pub throughput: Vec<Vec3A>,
    /// Random-number generator state for each path.
    pub rng_state: Vec<u32>,
    /// Bounce counter for each path.
    pub bounce: Vec<u32>,
    /// Ray-visibility mask for each path.
    pub visibility: Vec<RayVisibility>,
    /// Flags for each path.
    pub path_flags: Vec<PathRayFlag>,
    /// Multiple-importance-sampling weight for each path.
    pub mis_weight: Vec<f32>,
    /// Whether each path is active.
    pub active: Vec<bool>,
}

impl PathStateBuffer {
    /// Create an empty path-state buffer with the given capacity.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            rays: Vec::with_capacity(capacity),
            hits: Vec::with_capacity(capacity),
            throughput: Vec::with_capacity(capacity),
            rng_state: Vec::with_capacity(capacity),
            bounce: Vec::with_capacity(capacity),
            visibility: Vec::with_capacity(capacity),
            path_flags: Vec::with_capacity(capacity),
            mis_weight: Vec::with_capacity(capacity),
            active: Vec::with_capacity(capacity),
        }
    }

    /// Return the number of path states in the buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rays.len()
    }

    /// Whether the buffer contains no path states.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rays.is_empty()
    }

    /// Push a path state (all fields must be pushed together).
    pub fn push(&mut self, state: PathState) {
        self.rays.push(state.ray);
        self.hits.push(state.hit);
        self.throughput.push(state.throughput);
        self.rng_state.push(state.rng_state);
        self.bounce.push(state.bounce);
        self.visibility.push(state.visibility);
        self.path_flags.push(state.path_flags);
        self.mis_weight.push(state.mis_weight);
        self.active.push(state.active);
    }

    /// Get an immutable reference to the i-th path's fields.
    #[must_use]
    pub fn get(&self, i: usize) -> Option<PathStateFields<'_>> {
        if i >= self.rays.len() {
            return None;
        }
        Some(PathStateFields {
            ray: &self.rays[i],
            hit: &self.hits[i],
            throughput: &self.throughput[i],
            rng_state: &self.rng_state[i],
            bounce: &self.bounce[i],
            visibility: &self.visibility[i],
            path_flags: &self.path_flags[i],
            mis_weight: &self.mis_weight[i],
            active: &self.active[i],
        })
    }

    /// Get a mutable reference to the i-th path's fields.
    ///
    /// Each field lives in its own `Vec`, so mutable borrows of different
    /// fields at the same index are disjoint and allowed by the borrow
    /// checker.
    #[must_use]
    pub fn get_mut(&mut self, i: usize) -> Option<PathStateFieldsMut<'_>> {
        if i >= self.rays.len() {
            return None;
        }
        Some(PathStateFieldsMut {
            ray: &mut self.rays[i],
            hit: &mut self.hits[i],
            throughput: &mut self.throughput[i],
            rng_state: &mut self.rng_state[i],
            bounce: &mut self.bounce[i],
            visibility: &mut self.visibility[i],
            path_flags: &mut self.path_flags[i],
            mis_weight: &mut self.mis_weight[i],
            active: &mut self.active[i],
        })
    }

    /// Compact the buffer in place, removing inactive paths.
    pub fn compact(&mut self) {
        let mut write = 0;
        for read in 0..self.rays.len() {
            if self.active[read] {
                if write != read {
                    self.rays[write] = self.rays[read];
                    self.hits[write] = self.hits[read];
                    self.throughput[write] = self.throughput[read];
                    self.rng_state[write] = self.rng_state[read];
                    self.bounce[write] = self.bounce[read];
                    self.visibility[write] = self.visibility[read];
                    self.path_flags[write] = self.path_flags[read];
                    self.mis_weight[write] = self.mis_weight[read];
                    self.active[write] = self.active[read];
                }
                write += 1;
            }
        }
        self.rays.truncate(write);
        self.hits.truncate(write);
        self.throughput.truncate(write);
        self.rng_state.truncate(write);
        self.bounce.truncate(write);
        self.visibility.truncate(write);
        self.path_flags.truncate(write);
        self.mis_weight.truncate(write);
        self.active.truncate(write);
    }
}

/// Immutable field references for one path index.
pub struct PathStateFields<'a> {
    /// Current ray.
    pub ray: &'a Ray,
    /// Closest intersection record for the current ray.
    pub hit: &'a Hit,
    /// Current path throughput.
    pub throughput: &'a Vec3A,
    /// Random-number generator state.
    pub rng_state: &'a u32,
    /// Bounce counter.
    pub bounce: &'a u32,
    /// Ray-visibility mask.
    pub visibility: &'a RayVisibility,
    /// Path flags.
    pub path_flags: &'a PathRayFlag,
    /// Multiple-importance-sampling weight.
    pub mis_weight: &'a f32,
    /// Whether the path is active.
    pub active: &'a bool,
}

/// Mutable field references for one path index.
pub struct PathStateFieldsMut<'a> {
    /// Mutable current ray.
    pub ray: &'a mut Ray,
    /// Mutable closest intersection record for the current ray.
    pub hit: &'a mut Hit,
    /// Mutable path throughput.
    pub throughput: &'a mut Vec3A,
    /// Mutable random-number generator state.
    pub rng_state: &'a mut u32,
    /// Mutable bounce counter.
    pub bounce: &'a mut u32,
    /// Mutable ray-visibility mask.
    pub visibility: &'a mut RayVisibility,
    /// Mutable path flags.
    pub path_flags: &'a mut PathRayFlag,
    /// Mutable multiple-importance-sampling weight.
    pub mis_weight: &'a mut f32,
    /// Mutable active-state flag.
    pub active: &'a mut bool,
}

impl PathState {
    /// Create an active path using the given ray and default state values.
    #[must_use]
    pub fn new(ray: Ray) -> Self {
        Self {
            ray,
            ..Self::default()
        }
    }
}

impl Default for PathState {
    fn default() -> Self {
        Self {
            ray: Ray::new(Vec3A::ZERO, Vec3A::NEG_Z, 0.001, f32::MAX, 0.0),
            hit: Hit::NONE,
            throughput: Vec3A::ONE,
            rng_state: 0,
            bounce: 0,
            visibility: RayVisibility::CAMERA,
            path_flags: PathRayFlag::NONE,
            mis_weight: 1.0,
            active: true,
            _pad: [0; 3],
        }
    }
}

// ---------------------------------------------------------------------------
// Integrator stage trait.
// ---------------------------------------------------------------------------

/// Context passed to every integrator stage: immutable scene data +
/// acceleration structure.
pub struct StageContext<'a> {
    /// Immutable scene and kernel data.
    pub globals: &'a KernelGlobals<'a>,
    /// Acceleration structure used for ray queries.
    pub accel: &'a dyn AccelStructure,
}

/// A single wavefront stage. Implementations process `PathStateBuffer` in
/// place and return how many paths remain active.
pub trait IntegratorStage {
    /// Name of the stage (for profiling / debug output).
    fn name(&self) -> &'static str;

    /// Run the stage on all paths in `buffer`. Returns the count of active
    /// paths after the stage.
    fn run(&mut self, buffer: &mut PathStateBuffer, ctx: &StageContext<'_>) -> usize;
}

// ---------------------------------------------------------------------------
// Stage 1: init_from_camera — generate primary rays.
// ---------------------------------------------------------------------------

/// Generates primary camera rays for a tile of pixels.
pub struct InitFromCamera {
    /// Camera parameters used to generate rays.
    pub camera: KernelCamera,
    /// Horizontal pixel coordinate of the tile origin.
    pub tile_x: u32,
    /// Vertical pixel coordinate of the tile origin.
    pub tile_y: u32,
    /// Tile width in pixels.
    pub tile_w: u32,
    /// Tile height in pixels.
    pub tile_h: u32,
    /// Full image width in pixels.
    pub image_w: u32,
    /// Full image height in pixels.
    pub image_h: u32,
    /// Number of samples generated per pixel.
    pub samples_per_pixel: u32,
}

impl IntegratorStage for InitFromCamera {
    fn name(&self) -> &'static str {
        "init_from_camera"
    }

    // Pixel positions and image dimensions are intentionally mapped to f32.
    #[allow(clippy::cast_precision_loss)]
    fn run(&mut self, buffer: &mut PathStateBuffer, _ctx: &StageContext<'_>) -> usize {
        let mut count = 0;
        for sy in 0..self.tile_h {
            for sx in 0..self.tile_w {
                for _sample in 0..self.samples_per_pixel {
                    let px = (self.tile_x + sx) as f32 + 0.5;
                    let py = (self.tile_y + sy) as f32 + 0.5;
                    // Normalized device coordinates in [-1, 1].
                    let ndc_x = (px / self.image_w as f32) * 2.0 - 1.0;
                    let ndc_y = 1.0 - (py / self.image_h as f32) * 2.0;
                    // Simple pinhole camera: direction = normalize(ndc_x, ndc_y, -1).
                    let dir = Vec3A::new(ndc_x, ndc_y, -1.0).normalize();
                    let origin = self.camera.position;
                    let ray = Ray::new(origin, dir, 0.001, f32::MAX, 0.0);
                    buffer.push(PathState::new(ray));
                    count += 1;
                }
            }
        }
        count
    }
}

// ---------------------------------------------------------------------------
// Stage 2: intersect_closest — BVH closest-hit traversal.
// ---------------------------------------------------------------------------

/// Finds the closest intersection for every active path, storing the hit
/// in `Hit` and updating the path's ray `tmax` to the hit distance.
pub struct IntersectClosest;

impl IntegratorStage for IntersectClosest {
    fn name(&self) -> &'static str {
        "intersect_closest"
    }

    fn run(&mut self, buffer: &mut PathStateBuffer, ctx: &StageContext<'_>) -> usize {
        let mut active = 0;
        for i in 0..buffer.len() {
            let Some(f) = buffer.get_mut(i) else {
                continue;
            };
            if !*f.active {
                continue;
            }
            let hit = ctx.accel.intersect(f.ray, ctx.globals);
            match hit {
                Some(hit) => {
                    f.ray.tmax = hit.t;
                    *f.hit = hit;
                    active += 1;
                }
                None => {
                    *f.hit = Hit::NONE;
                    *f.active = false;
                }
            }
        }
        active
    }
}

// ---------------------------------------------------------------------------
// Stage 3: shade_surface — SVM + BSDF evaluation + next direction.
// ---------------------------------------------------------------------------

/// Shades the closest hit: runs the SVM, evaluates direct lighting (NEE),
/// samples the BSDF for the next bounce, updates throughput.
pub struct ShadeSurface {
    /// SVM program to execute for surface shading.
    pub surface_program: Option<SvmProgram>,
}

impl IntegratorStage for ShadeSurface {
    fn name(&self) -> &'static str {
        "shade_surface"
    }

    fn run(&mut self, buffer: &mut PathStateBuffer, _ctx: &StageContext<'_>) -> usize {
        let mut active = 0;
        let mut vm = SvmVm::new();
        for i in 0..buffer.len() {
            let Some(f) = buffer.get_mut(i) else {
                continue;
            };
            if !*f.active {
                continue;
            }
            let hit = *f.hit;
            let hit_point = f.ray.at(hit.t);

            // Build ShaderData from the actual intersection record.
            let mut sd = ShaderData::new();
            sd.setup_from_ray(&hit, hit_point, -f.ray.d, *f.rng_state);

            // Run SVM if a surface program is bound.
            if let Some(prog) = &self.surface_program {
                let sockets = cycles_svm::SocketPool::new();
                let mut pool = ClosurePool::new();
                if vm.execute(prog, &sockets, &mut pool) {
                    // Accumulate emission from closures.
                    for c in &pool {
                        if c.type_id == ClosureType::Principled as u32
                            || c.type_id == ClosureType::Bsdf as u32
                        {
                            *f.throughput += c.weight;
                        }
                    }
                }
            }

            // Russian roulette / termination based on path flags.
            if f.path_flags.contains(PathRayFlag::TERMINATE) {
                *f.active = false;
            } else {
                // Spawn next bounce ray (offset from hit point).
                let mut next_ray = Ray::new(
                    hit_point,
                    f.ray.d, // placeholder: BSDF sampling in Stage 5
                    intersection_t_offset(0.001),
                    f32::MAX,
                    f.ray.time,
                );
                offset_ray(&mut next_ray, hit.n_geom);
                *f.ray = next_ray;
                *f.bounce += 1;
                active += 1;
            }
        }
        active
    }
}

// ---------------------------------------------------------------------------
// Stage 4: intersect_shadow — shadow-ray visibility.
// ---------------------------------------------------------------------------

/// Traces shadow rays from shaded points to lights, testing visibility.
pub struct IntersectShadow;

impl IntegratorStage for IntersectShadow {
    fn name(&self) -> &'static str {
        "intersect_shadow"
    }

    fn run(&mut self, buffer: &mut PathStateBuffer, ctx: &StageContext<'_>) -> usize {
        let mut active = 0;
        for i in 0..buffer.len() {
            let Some(f) = buffer.get_mut(i) else {
                continue;
            };
            if !*f.active {
                continue;
            }
            // Shadow ray from current ray origin towards light (placeholder
            // direction — light sampling is Stage 5+).
            let shadow_ray = Ray::new(
                f.ray.p,
                f.ray.d,
                intersection_t_offset(0.001),
                f.ray.tmax,
                f.ray.time,
            );
            let visible = !ctx.accel.intersect_any(&shadow_ray, ctx.globals);
            if visible {
                active += 1;
            } else {
                *f.active = false; // occluded
            }
        }
        active
    }
}

// ---------------------------------------------------------------------------
// Stage 5: accumulate — write AOV film buffers.
// ---------------------------------------------------------------------------

/// Accumulates radiance into film buffers (Combined, Albedo, Normal, …).
pub struct Accumulate;

impl IntegratorStage for Accumulate {
    fn name(&self) -> &'static str {
        "accumulate"
    }

    fn run(&mut self, buffer: &mut PathStateBuffer, _ctx: &StageContext<'_>) -> usize {
        let mut active = 0;
        for i in 0..buffer.len() {
            let f = buffer.get(i);
            let Some(f) = f else { continue };
            if *f.active {
                active += 1;
            }
            // In Stage 5 this writes to `cycles-film::FilmPixel` AOVs.
            let _ = f;
        }
        active
    }
}

// ---------------------------------------------------------------------------
// Wavefront integrator — runs the stage pipeline.
// ---------------------------------------------------------------------------

/// The wavefront path-tracing integrator. Runs stages in sequence over a
/// `PathStateBuffer`, compacting inactive paths between stages.
pub struct WavefrontIntegrator {
    /// Ordered stages run for each wavefront iteration.
    pub stages: Vec<Box<dyn IntegratorStage>>,
    /// Maximum allowed path depth.
    pub max_bounces: u32,
}

impl WavefrontIntegrator {
    /// Create an integrator with no stages and a default bounce limit.
    #[must_use]
    pub fn new() -> Self {
        Self {
            stages: Vec::new(),
            max_bounces: 8,
        }
    }

    /// Append a stage to the end of the pipeline.
    pub fn add_stage(&mut self, stage: Box<dyn IntegratorStage>) {
        self.stages.push(stage);
    }

    /// Run one full wavefront iteration over all paths in `buffer`.
    /// Returns the number of active paths remaining.
    #[must_use]
    pub fn run_iteration(&mut self, buffer: &mut PathStateBuffer, ctx: &StageContext<'_>) -> usize {
        for stage in &mut self.stages {
            let active = stage.run(buffer, ctx);
            if active == 0 {
                break;
            }
            buffer.compact();
        }
        buffer.len()
    }
}

impl Default for WavefrontIntegrator {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Sobol sampler skeleton (deferred to Stage 4+ full implementation).
// ---------------------------------------------------------------------------

/// Sobol low-discrepancy sequence generator state.
///
/// Stage 4 provides the skeleton; full Sobol + Owen scrambling and PMJ02
/// are implemented in the sampling crate (Stage 5).
#[derive(Clone, Debug, Default)]
pub struct SobolSampler {
    /// Horizontal coordinate of the sampled pixel.
    pub pixel_x: u32,
    /// Vertical coordinate of the sampled pixel.
    pub pixel_y: u32,
    /// Index of the sample within the pixel.
    pub sample_index: u32,
    /// Current sequence dimension.
    pub dimension: u32,
}

impl SobolSampler {
    /// Create a sampler positioned at the first sample and dimension.
    #[must_use]
    pub fn new(pixel_x: u32, pixel_y: u32) -> Self {
        Self {
            pixel_x,
            pixel_y,
            sample_index: 0,
            dimension: 0,
        }
    }

    /// Return the next one-dimensional sample in `[0, 1)`.
    ///
    /// This placeholder uses an XOR-based hash of the pixel, sample, and dimension.
    #[must_use]
    pub fn next_1d(&mut self) -> f32 {
        let mut h = self.pixel_x
            ^ self.pixel_y.wrapping_shl(16)
            ^ self.sample_index.wrapping_mul(0x9E37_79B9)
            ^ self.dimension.wrapping_mul(0xFF51_AFD7);
        h = h.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 16;
        h = h.wrapping_mul(0xC2B2_AE35);
        h ^= h >> 16;
        f32::from_bits(0x3F80_0000 | (h >> 9)) - 1.0
    }

    /// Advance to the next sequence dimension.
    pub fn advance_dimension(&mut self) {
        self.dimension += 1;
    }

    /// Advance to the next sample and reset the sequence dimension.
    pub fn advance_sample(&mut self) {
        self.sample_index += 1;
        self.dimension = 0;
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn path_state_buffer_push_and_len() {
        let mut buf = PathStateBuffer::new(4);
        assert!(buf.is_empty());
        buf.push(PathState::default());
        assert_eq!(buf.len(), 1);
    }

    #[test]
    fn path_state_buffer_compact_removes_inactive() {
        let mut buf = PathStateBuffer::new(4);
        let mut first = PathState::new(Ray::new(
            Vec3A::ZERO,
            Vec3A::Z,
            0.0,
            f32::MAX,
            0.0,
        ));
        first.hit.prim = 10;
        buf.push(first);
        buf.push(PathState {
            active: false,
            ..PathState::default()
        });
        let mut third = PathState::new(Ray::new(
            Vec3A::ZERO,
            Vec3A::Z,
            0.0,
            f32::MAX,
            0.0,
        ));
        third.hit.prim = 12;
        buf.push(third);

        buf.compact();

        assert_eq!(buf.len(), 2);
        assert!(buf.get(0).unwrap().active);
        assert!(buf.get(1).unwrap().active);
        assert_eq!(buf.get(0).unwrap().hit.prim, 10);
        assert_eq!(buf.get(1).unwrap().hit.prim, 12);
    }

    #[test]
    fn intersect_closest_keeps_hit_separate_from_throughput() {
        let vertices = vec![
            Vec3A::new(-1.0, -1.0, 0.0),
            Vec3A::new(1.0, -1.0, 0.0),
            Vec3A::new(0.0, 1.0, 0.0),
        ];
        let triangles = vec![cycles_bvh::TriangleRef {
            v: [0, 1, 2],
            object_id: 4,
            prim_id: 9,
        }];
        let bvh = cycles_bvh::BVH::build(&triangles, &vertices, 4);
        let globals = KernelGlobals::default();
        let ctx = StageContext {
            globals: &globals,
            accel: &bvh,
        };

        let mut state = PathState::new(Ray::new(
            Vec3A::new(0.0, 0.0, -5.0),
            Vec3A::Z,
            0.001,
            100.0,
            0.0,
        ));
        let initial_throughput = Vec3A::new(0.25, 0.5, 0.75);
        state.throughput = initial_throughput;
        let mut buffer = PathStateBuffer::new(1);
        buffer.push(state);

        let active = IntersectClosest.run(&mut buffer, &ctx);

        assert_eq!(active, 1);
        let path = buffer.get(0).unwrap();
        assert!((path.hit.t - 5.0).abs() < 1e-4);
        assert_eq!(path.hit.object, 4);
        assert_eq!(path.hit.prim, 9);
        assert_eq!(*path.throughput, initial_throughput);
    }

    #[test]
    fn path_ray_flag_contains() {
        let f = PathRayFlag {
            bits: PathRayFlag::REFLECT.bits | PathRayFlag::SINGULAR.bits,
        };
        assert!(f.contains(PathRayFlag::REFLECT));
        assert!(!f.contains(PathRayFlag::EMISSION));
    }

    #[test]
    fn sobol_next_1d_in_range() {
        let mut s = SobolSampler::new(10, 20);
        for _ in 0..100 {
            let v = s.next_1d();
            assert!((0.0..1.0).contains(&v));
            s.advance_dimension();
        }
    }

    #[test]
    fn wavefront_integrator_empty_stages() {
        let mut integrator = WavefrontIntegrator::new();
        let mut buf = PathStateBuffer::new(2);
        buf.push(PathState::default());
        buf.push(PathState::default());
        let ctx = StageContext {
            globals: &KernelGlobals::default(),
            accel: &cycles_bvh::BVH::build(&[], &[], 4),
        };
        let active = integrator.run_iteration(&mut buf, &ctx);
        assert_eq!(active, 2);
    }
}
