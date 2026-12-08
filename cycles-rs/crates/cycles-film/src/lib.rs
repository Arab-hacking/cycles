//! # cycles-film
//!
//! Film buffers and AOVs for [`cycles-rs`] (Stage 5).
//!
//! Implements the film backend:
//! - Progressive `Film` buffer with per-pixel `FilmPixel` AOVs
//! - Sample-count tracking and running-average accumulation
//! - Blackman-Harris pixel reconstruction filter
//! - Denoising pass buffers (noisy/clean albedo + normal)
//! - Tile-based clear/commit for progressive rendering
//!
//! ## Mapping to C++
//! | Cycles C++ | cycles-film Rust |
//! |------------|-----------------|
//! | `src/kernel/film/` (Film, Pass, AOV) | `Film`, `Aov`, `FilmPixel` |
//! | `film_convert_pass` / `film_write_pass` | `Film::add_sample` / `Film::commit` |
//! | Blackman-Harris filter | `blackman_harris_filter` |
//! | `ccl_global KernelFilm *kg` | `&Film` (immutable after `update`) |
//!
//! ## `unsafe`
//! None in public code. All pixel access is bounds-checked.

#![no_std]
#![deny(missing_docs)]
#![deny(clippy::all)]
#![warn(clippy::pedantic)]
// Forced inlining is intentional for hot-path renderer helpers.
#![allow(clippy::inline_always)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::missing_panics_doc)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]

extern crate alloc;

use alloc::{vec, vec::Vec};

use cycles_math::Vec3A;

/// Available arbitrary output variables (AOVs), mirroring Cycles' render
/// passes.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Aov {
    /// Combined radiance after shading.
    Combined,
    /// Surface albedo without lighting.
    Albedo,
    /// Shading normal.
    Normal,
    /// Camera-space hit depth.
    Depth,
    /// Mist or distance-based atmospheric pass.
    Mist,
    /// Normal input for denoising.
    DenoisingNormal,
    /// Albedo input for denoising.
    DenoisingAlbedo,
    /// Number of accumulated samples.
    SampleCount,
}

/// A single film pixel: one `Vec3A` value per enabled AOV plus sample count.
///
/// `#[repr(C, align(16))]` and `bytemuck::Zeroable`. Because `Vec3A` has a
/// padded SIMD lane, pack this pixel explicitly before uploading raw bytes to
/// a GPU denoiser or display buffer.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, bytemuck::Zeroable)]
pub struct FilmPixel {
    /// Accumulated radiance (running sum before dividing by `sample_count`).
    pub combined: Vec3A,
    /// Albedo (surface color, no lighting) for denoising.
    pub albedo: Vec3A,
    /// Shading normal (view-space or world-space) for denoising.
    pub normal: Vec3A,
    /// Depth (distance from camera) for mist / depth pass.
    pub depth: f32,
    /// Number of samples accumulated into this pixel.
    pub sample_count: u32,
    _pad: [u8; 4],
}

impl Default for FilmPixel {
    fn default() -> Self {
        Self {
            combined: Vec3A::ZERO,
            albedo: Vec3A::ZERO,
            normal: Vec3A::ZERO,
            depth: 0.0,
            sample_count: 0,
            _pad: [0; 4],
        }
    }
}

/// Running-average film buffer. Samples are added with `add_sample` and the
/// final image is produced by `commit` (divides accumulated sums by
/// `sample_count` per pixel).
///
/// Buffers are owned by `Film` and can be borrowed as `&[FilmPixel]` for
/// the denoiser or display — matching Cycles' film-pass model without
/// global mutable state.
pub struct Film {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// One `FilmPixel` per pixel, row-major (y * width + x).
    pub pixels: Vec<FilmPixel>,
    /// Denoising albedo buffer (separate pass for OIDN).
    pub denoise_albedo: Vec<Vec3A>,
    /// Denoising normal buffer.
    pub denoise_normal: Vec<Vec3A>,
    /// Whether denoising passes are enabled.
    pub denoising: bool,
}

impl Film {
    /// Create a zeroed film buffer with optional denoising passes.
    #[must_use]
    pub fn new(width: u32, height: u32, denoising: bool) -> Self {
        let npix = (width as usize) * (height as usize);
        Self {
            width,
            height,
            pixels: vec![FilmPixel::default(); npix],
            denoise_albedo: if denoising {
                vec![Vec3A::ZERO; npix]
            } else {
                Vec::new()
            },
            denoise_normal: if denoising {
                vec![Vec3A::ZERO; npix]
            } else {
                Vec::new()
            },
            denoising,
        }
    }

    /// Return the film dimensions as `(width, height)`.
    #[must_use]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Return the number of allocated pixels.
    #[must_use]
    pub fn pixel_count(&self) -> usize {
        self.pixels.len()
    }

    fn index(&self, x: u32, y: u32) -> Option<usize> {
        if x < self.width && y < self.height {
            Some((y as usize) * (self.width as usize) + (x as usize))
        } else {
            None
        }
    }

    /// Add one sample to pixel `(x, y)`. Uses a running sum so the final
    /// average is computed lazily in `commit`.
    ///
    /// Returns `false` if coordinates are out of bounds.
    #[must_use]
    pub fn add_sample(
        &mut self,
        x: u32,
        y: u32,
        combined: Vec3A,
        albedo: Vec3A,
        normal: Vec3A,
        depth: f32,
    ) -> bool {
        let Some(idx) = self.index(x, y) else {
            return false;
        };
        let p = &mut self.pixels[idx];
        p.combined += combined;
        p.albedo += albedo;
        p.normal += normal;
        p.depth += depth;
        p.sample_count += 1;
        if self.denoising {
            self.denoise_albedo[idx] += albedo;
            self.denoise_normal[idx] += normal;
        }
        true
    }

    /// Commit all accumulated samples: divide running sums by
    /// `sample_count` to produce the final image. Call after each
    /// progressive pass (or after all passes for a final image).
    // Converting sample counts to f32 matches the single-precision film data.
    #[allow(clippy::cast_precision_loss)]
    pub fn commit(&mut self) {
        for p in &mut self.pixels {
            if p.sample_count > 0 {
                let inv = 1.0 / p.sample_count as f32;
                p.combined *= inv;
                p.albedo *= inv;
                p.normal *= inv;
                p.depth *= inv;
            }
        }
        if self.denoising {
            for i in 0..self.pixels.len() {
                let sc = self.pixels[i].sample_count;
                if sc > 0 {
                    let inv = 1.0 / sc as f32;
                    self.denoise_albedo[i] *= inv;
                    self.denoise_normal[i] *= inv;
                }
            }
        }
    }

    /// Clear all pixels (running sums and counts) for a new progressive
    /// pass, without reallocating.
    pub fn clear(&mut self) {
        for p in &mut self.pixels {
            *p = FilmPixel::default();
        }
        if self.denoising {
            self.denoise_albedo.fill(Vec3A::ZERO);
            self.denoise_normal.fill(Vec3A::ZERO);
        }
    }

    /// Pixel at `(x, y)` (post-commit average).
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> Option<&FilmPixel> {
        self.index(x, y).map(|i| &self.pixels[i])
    }

    /// Combined pass as a flat slice of `Vec3A` (for display / denoiser).
    #[must_use]
    pub fn combined_pass(&self) -> Vec<Vec3A> {
        self.pixels.iter().map(|p| p.combined).collect()
    }

    /// Denoising input: albedo + normal packed (OIDN expects albedo then
    /// normal per pixel). Returns `(albedo, normal)` slices.
    #[must_use]
    pub fn denoise_passes(&self) -> Option<(&[Vec3A], &[Vec3A])> {
        if self.denoising {
            Some((&self.denoise_albedo, &self.denoise_normal))
        } else {
            None
        }
    }
}

impl Default for Film {
    fn default() -> Self {
        Self::new(1, 1, false)
    }
}

// ---------------------------------------------------------------------------
// Blackman-Harris reconstruction filter.
// ---------------------------------------------------------------------------

/// Blackman-Harris filter weight for a 1D offset `x` in [-1, 1].
///
/// Mirrors Cycles' `filter_filter` / Blackman-Harris used in
/// `src/kernel/film/filter.h`. The 2D weight is `w(x) * w(y)`.
#[must_use]
#[inline(always)]
pub fn blackman_harris_1d(x: f32) -> f32 {
    const A0: f32 = 0.35875;
    const A1: f32 = 0.48829;
    const A2: f32 = 0.14128;
    const A3: f32 = 0.01168;

    let x = x.abs();
    if x >= 1.0 {
        return 0.0;
    }
    let phase = core::f32::consts::PI * x;
    A0 + A1 * phase.cos() + A2 * (2.0 * phase).cos() + A3 * (3.0 * phase).cos()
}

/// Blackman-Harris 2D filter weight at pixel offset `(dx, dy)` in [-1, 1]^2.
#[must_use]
#[inline(always)]
pub fn blackman_harris_2d(dx: f32, dy: f32) -> f32 {
    blackman_harris_1d(dx) * blackman_harris_1d(dy)
}

/// Filter a single pixel's neighborhood (radius 1 pixel) using
/// Blackman-Harris weights. `sample` is a closure `f(dx, dy) -> Vec3A`
/// returning the contribution at offset `(dx, dy)`.
///
/// Returns the filtered value and the sum of weights (for normalization).
#[must_use]
#[inline(always)]
pub fn filter_pixel(sample: impl Fn(f32, f32) -> Vec3A) -> (Vec3A, f32) {
    let mut sum = Vec3A::ZERO;
    let mut wsum = 0.0;
    // 3x3 tap, offsets in {-1, 0, 1}.
    for dy in [-1.0, 0.0, 1.0] {
        for dx in [-1.0, 0.0, 1.0] {
            let w = blackman_harris_2d(dx, dy);
            sum += sample(dx, dy) * w;
            wsum += w;
        }
    }
    (sum, wsum)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn film_new_zeroes() {
        let film = Film::new(4, 4, false);
        assert_eq!(film.width, 4);
        assert_eq!(film.height, 4);
        assert_eq!(film.pixel_count(), 16);
        assert!(film.pixels.iter().all(|p| p.sample_count == 0));
    }

    #[test]
    fn film_add_sample_accumulates() {
        let mut film = Film::new(2, 2, false);
        assert!(film.add_sample(0, 0, Vec3A::ONE, Vec3A::ZERO, Vec3A::ZERO, 1.0));
        assert!(film.add_sample(0, 0, Vec3A::ONE, Vec3A::ZERO, Vec3A::ZERO, 1.0));
        assert!(!film.add_sample(2, 0, Vec3A::ZERO, Vec3A::ZERO, Vec3A::ZERO, 0.0)); // OOB
        let p = film.pixel(0, 0).unwrap();
        assert_eq!(p.sample_count, 2);
        assert!((p.combined - Vec3A::new(2.0, 2.0, 2.0)).length() < f32::EPSILON);
    }

    #[test]
    fn film_compute_average_on_commit() {
        let mut film = Film::new(1, 1, false);
        assert!(film.add_sample(
            0,
            0,
            Vec3A::new(1.0, 2.0, 3.0),
            Vec3A::ZERO,
            Vec3A::ZERO,
            0.0,
        ));
        assert!(film.add_sample(
            0,
            0,
            Vec3A::new(3.0, 2.0, 1.0),
            Vec3A::ZERO,
            Vec3A::ZERO,
            0.0,
        ));
        film.commit();
        let p = film.pixel(0, 0).unwrap();
        assert!((p.combined - Vec3A::new(2.0, 2.0, 2.0)).length() < f32::EPSILON);
        assert_eq!(p.sample_count, 2);
    }

    #[test]
    fn film_clear_resets() {
        let mut film = Film::new(2, 2, true);
        assert!(film.add_sample(0, 0, Vec3A::ONE, Vec3A::ONE, Vec3A::ONE, 1.0));
        film.commit();
        film.clear();
        assert_eq!(film.pixels[0].sample_count, 0);
        assert_eq!(film.denoise_albedo[0], Vec3A::ZERO);
        assert_eq!(film.denoise_normal[0], Vec3A::ZERO);
    }

    #[test]
    fn blackman_harris_1d_properties() {
        // Center weight is max.
        assert!((blackman_harris_1d(0.0) - 1.0).abs() < f32::EPSILON);
        // Zero at and beyond +/-1.
        assert_eq!(blackman_harris_1d(1.0), 0.0);
        assert_eq!(blackman_harris_1d(-1.0), 0.0);
        assert_eq!(blackman_harris_1d(2.0), 0.0);
        // Symmetric.
        assert!((blackman_harris_1d(0.3) - blackman_harris_1d(-0.3)).abs() < f32::EPSILON);
    }

    #[test]
    fn blackman_harris_2d_separable() {
        let w2d = blackman_harris_2d(0.3, 0.4);
        let w1d = blackman_harris_1d(0.3) * blackman_harris_1d(0.4);
        assert!((w2d - w1d).abs() < f32::EPSILON);
    }

    #[test]
    fn filter_pixel_normalizes() {
        let (sum, wsum) = filter_pixel(|_dx, _dy| Vec3A::ONE);
        assert!((wsum - 1.0).abs() < 1e-4);
        assert!((sum - Vec3A::ONE).length() < 1e-4);
    }

    #[test]
    fn film_pixel_is_16_byte_aligned() {
        assert_eq!(core::mem::align_of::<FilmPixel>(), 16);
    }
}
