//! # cycles-device
//!
//! Render device, tile dispatcher, adaptive sampling and denoiser
//! interface for [`cycles-rs`] (Stage 5).
//!
//! Implements:
//! - `TileGrid` — regular screen-space tile grid generation
//! - `TileDispatcher` trait + CPU (rayon-based) implementation
//! - `AdaptiveSampler` — variance-based adaptive sampling (even/odd
//!   sample comparison, Cycles' adaptive sampling)
//! - `OidnDenoiser` — `OpenImageDenoise` interface skeleton (FFI-safe)
//! - `RenderDevice` — ties film, dispatcher, integrator into a render
//!   session
//!
//! ## Mapping to C++
//! | Cycles C++ | cycles-device Rust |
//! |------------|-------------------|
//! | `src/device/device.cpp` / `Device` | `RenderDevice` |
//! | `src/kernel/device/cpu/` tile dispatch | `CpuTileDispatcher` |
//! | Adaptive sampling (even/odd variance) | `AdaptiveSampler` |
//! | `OpenImageDenoise` (`oidn`) | `OidnDenoiser` |
//! | `ccl_global KernelDevice *kg` | `&RenderDevice` |
//!
//! ## `unsafe`
//! Isolated in `OidnDenoiser` FFI bindings with `// SAFETY:` comments.

#![no_std]
#![deny(missing_docs)]
#![deny(clippy::all)]
#![warn(clippy::pedantic)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::missing_panics_doc)]
#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::cast_sign_loss)]

extern crate alloc;

use alloc::{vec, vec::Vec};

use cycles_film::Film;
use cycles_math::Vec3A;

// ---------------------------------------------------------------------------
// Tile grid.
// ---------------------------------------------------------------------------

/// A single render tile in screen space.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct Tile {
    /// Horizontal origin in image pixels.
    pub x: u32,
    /// Vertical origin in image pixels.
    pub y: u32,
    /// Tile width in pixels.
    pub width: u32,
    /// Tile height in pixels.
    pub height: u32,
}

impl Tile {
    /// Create a tile at `(x, y)` with the given dimensions.
    #[must_use]
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Return the number of pixels covered by the tile.
    #[must_use]
    pub fn area(&self) -> u32 {
        self.width * self.height
    }
}

/// Regular screen-space tile grid. Covers the full image with
/// `tile_size`×`tile_size` tiles (last row/column may be smaller).
pub struct TileGrid {
    /// Tiles covering the image in row-major order.
    pub tiles: Vec<Tile>,
    /// Maximum width and height of a tile.
    pub tile_size: u32,
    /// Image width in pixels.
    pub image_w: u32,
    /// Image height in pixels.
    pub image_h: u32,
}

impl TileGrid {
    /// Divide an image into tiles no larger than `tile_size`.
    #[must_use]
    pub fn new(image_w: u32, image_h: u32, tile_size: u32) -> Self {
        let mut tiles = Vec::new();
        let mut y = 0;
        while y < image_h {
            let tw = if y + tile_size <= image_h {
                tile_size
            } else {
                image_h - y
            };
            let mut x = 0;
            while x < image_w {
                let th = if x + tile_size <= image_w {
                    tile_size
                } else {
                    image_w - x
                };
                tiles.push(Tile::new(x, y, th.min(tile_size), tw.min(tile_size)));
                x += tile_size;
            }
            y += tile_size;
        }
        Self {
            tiles,
            tile_size,
            image_w,
            image_h,
        }
    }

    /// Return the number of tiles in the grid.
    #[must_use]
    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Iterate over the tiles in row-major order.
    pub fn iter(&self) -> core::slice::Iter<'_, Tile> {
        self.tiles.iter()
    }
}

impl<'a> IntoIterator for &'a TileGrid {
    type Item = &'a Tile;
    type IntoIter = core::slice::Iter<'a, Tile>;

    fn into_iter(self) -> Self::IntoIter {
        self.tiles.iter()
    }
}

// ---------------------------------------------------------------------------
// Tile dispatcher trait.
// ---------------------------------------------------------------------------

/// Dispatches tiles to the integrator — CPU thread pool (rayon) or GPU
/// queue. Implementations are free to reorder tiles for cache locality.
pub trait TileDispatcher: Send + Sync {
    /// Dispatch `tiles` for rendering. `render_tile` is called once per
    /// tile on the dispatching thread/queue.
    fn dispatch<F>(&self, tiles: &[Tile], render_tile: F)
    where
        F: Fn(Tile) + Send + Sync;
}

/// CPU tile dispatcher using `rayon` for parallel execution.
pub struct CpuTileDispatcher;

impl TileDispatcher for CpuTileDispatcher {
    fn dispatch<F>(&self, tiles: &[Tile], render_tile: F)
    where
        F: Fn(Tile) + Send + Sync,
    {
        #[cfg(feature = "parallel")]
        {
            use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
            tiles.par_iter().for_each(|&t| render_tile(t));
        }
        #[cfg(not(feature = "parallel"))]
        {
            for &t in tiles {
                render_tile(t);
            }
        }
    }
}

impl Default for CpuTileDispatcher {
    fn default() -> Self {
        Self
    }
}

// ---------------------------------------------------------------------------
// Adaptive sampling (even/odd variance).
// ---------------------------------------------------------------------------

/// Variance-based adaptive sampling controller, mirroring Cycles'
/// `adaptive_sampling`. Tracks even/odd sample sums per pixel and stops
/// sampling a pixel when the estimated variance falls below a threshold.
///
/// State is stored per-pixel in flat `Vec` arrays (`SoA`), matching the
/// DOD principle.
pub struct AdaptiveSampler {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Threshold: stop when estimated standard deviation < this (0.0 =
    /// disabled / always full samples).
    pub threshold: f32,
    /// Minimum samples before adaptive stopping is allowed.
    pub min_samples: u32,
    /// Maximum samples (hard cap).
    pub max_samples: u32,
    /// Even-sample accumulated radiance per pixel.
    pub even_sum: Vec<Vec3A>,
    /// Odd-sample accumulated radiance per pixel.
    pub odd_sum: Vec<Vec3A>,
    /// Even-sample count per pixel.
    pub even_count: Vec<u32>,
    /// Odd-sample count per pixel.
    pub odd_count: Vec<u32>,
}

impl AdaptiveSampler {
    /// Create an adaptive sampler for an image of the given dimensions.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let npix = (width as usize) * (height as usize);
        Self {
            width,
            height,
            threshold: 0.01,
            min_samples: 4,
            max_samples: 256,
            even_sum: vec![Vec3A::ZERO; npix],
            odd_sum: vec![Vec3A::ZERO; npix],
            even_count: vec![0; npix],
            odd_count: vec![0; npix],
        }
    }

    fn index(&self, x: u32, y: u32) -> Option<usize> {
        if x < self.width && y < self.height {
            Some((y as usize) * (self.width as usize) + (x as usize))
        } else {
            None
        }
    }

    /// Record one sample (even or odd, determined by `sample_index`
    /// parity) and return whether this pixel should continue sampling.
    ///
    /// Returns `Some(false)` when the pixel can stop, `Some(true)` when it
    /// must continue, `None` if out of bounds.
    // The single-precision radiance means use f32 sample counts.
    #[allow(clippy::cast_precision_loss)]
    #[must_use]
    pub fn add_sample(
        &mut self,
        x: u32,
        y: u32,
        sample_index: u32,
        radiance: Vec3A,
    ) -> Option<bool> {
        let idx = self.index(x, y)?;
        let total = self.even_count[idx] + self.odd_count[idx];
        if total >= self.max_samples {
            return Some(false);
        }

        if sample_index & 1 == 0 {
            self.even_sum[idx] += radiance;
            self.even_count[idx] += 1;
        } else {
            self.odd_sum[idx] += radiance;
            self.odd_count[idx] += 1;
        }

        if total < self.min_samples {
            return Some(true);
        }

        // Estimate variance from even/odd means:
        // mean_diff = |even_mean - odd_mean| / sqrt(2) (approx std dev).
        let even_count = self.even_count[idx];
        let odd_count = self.odd_count[idx];
        if even_count == 0 || odd_count == 0 {
            return Some(true);
        }
        let even_mean = self.even_sum[idx] / even_count as f32;
        let odd_mean = self.odd_sum[idx] / odd_count as f32;
        let diff = (even_mean - odd_mean).length() / 2.0_f32.sqrt();
        Some(diff > self.threshold)
    }

    /// Whether pixel `(x, y)` has reached its sample cap.
    #[must_use]
    pub fn is_done(&self, x: u32, y: u32) -> bool {
        let idx = match self.index(x, y) {
            Some(i) => i,
            None => return true,
        };
        self.even_count[idx] + self.odd_count[idx] >= self.max_samples
    }

    /// Clear all adaptive state for a new frame.
    pub fn clear(&mut self) {
        for v in &mut self.even_sum {
            *v = Vec3A::ZERO;
        }
        for v in &mut self.odd_sum {
            *v = Vec3A::ZERO;
        }
        for c in &mut self.even_count {
            *c = 0;
        }
        for c in &mut self.odd_count {
            *c = 0;
        }
    }
}

impl Default for AdaptiveSampler {
    fn default() -> Self {
        Self::new(1, 1)
    }
}

// ---------------------------------------------------------------------------
// OpenImageDenoise interface (skeleton, FFI-safe).
// ---------------------------------------------------------------------------

/// Handle to an OIDN denoiser device (opaque, FFI-safe).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct OidnDevice(
    /// Opaque device handle value.
    pub usize,
);

/// Handle to an OIDN denoiser filter (opaque, FFI-safe).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct OidnFilter(
    /// Opaque filter handle value.
    pub usize,
);

/// `OpenImageDenoise` interface. The actual `libOpenImageDenoise.so` binding
/// is intentionally left as a skeleton — Stage 5 wires the FFI here; the
/// FFI adapter will pack `Vec3A` data into a POD-compatible buffer before
/// making any `unsafe` call.
pub struct OidnDenoiser {
    /// OIDN device handle.
    pub device: OidnDevice,
    /// OIDN filter handle.
    pub filter: OidnFilter,
    /// Whether the device and filter have been initialized.
    pub initialized: bool,
}

impl OidnDenoiser {
    /// Create an uninitialized denoiser handle.
    #[must_use]
    pub fn new() -> Self {
        Self {
            device: OidnDevice(0),
            filter: OidnFilter(0),
            initialized: false,
        }
    }

    /// Initialize OIDN (loads `libOpenImageDenoise`, creates device +
    /// filter). Returns `false` if the library is unavailable — rendering
    /// continues without denoising.
    #[must_use]
    pub fn init(&mut self) -> bool {
        // Skeleton: real implementation calls `oidnNewDevice` etc. via FFI.
        // Kept `false` so the crate compiles without the OIDN shared lib.
        let _ = (&self.device, &self.filter);
        self.initialized = false;
        false
    }

    /// Denoise a film in place using the accumulated albedo + normal
    /// passes. Returns `false` if denoising is unavailable.
    ///
    /// The FFI implementation must pack `FilmPixel` into a POD-compatible
    /// buffer before passing its bytes to OIDN.
    #[must_use]
    pub fn denoise(&mut self, _film: &Film) -> bool {
        if !self.initialized {
            return false;
        }
        // Real FFI: `oidnCommitFilter`, `oidnExecuteFilter`.
        let _ = _film;
        false
    }
}

impl Default for OidnDenoiser {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Render device — top-level render session controller.
// ---------------------------------------------------------------------------

/// The render device: owns the film, tile dispatcher, adaptive sampler
/// and denoiser. Drives one render session.
pub struct RenderDevice {
    /// Accumulated output film.
    pub film: Film,
    /// Tile dispatcher used for rendering.
    pub dispatcher: CpuTileDispatcher,
    /// Per-pixel adaptive sampling state.
    pub adaptive: AdaptiveSampler,
    /// Denoiser interface and state.
    pub denoiser: OidnDenoiser,
    /// Maximum tile dimension in pixels.
    pub tile_size: u32,
}

impl RenderDevice {
    /// Create a render device for the given resolution and options.
    #[must_use]
    pub fn new(width: u32, height: u32, tile_size: u32, denoising: bool) -> Self {
        Self {
            film: Film::new(width, height, denoising),
            dispatcher: CpuTileDispatcher,
            adaptive: AdaptiveSampler::new(width, height),
            denoiser: OidnDenoiser::new(),
            tile_size,
        }
    }

    /// Generate the tile grid for the current resolution.
    #[must_use]
    pub fn tile_grid(&self) -> TileGrid {
        TileGrid::new(self.film.width, self.film.height, self.tile_size)
    }

    /// Begin a new progressive pass: clear film + adaptive state.
    pub fn begin_pass(&mut self) {
        self.film.clear();
        self.adaptive.clear();
    }

    /// Commit the current pass: average running sums into final pixels.
    pub fn commit_pass(&mut self) {
        self.film.commit();
    }

    /// Run denoising on the committed film (if enabled and available).
    #[must_use]
    pub fn denoise(&mut self) -> bool {
        self.denoiser.denoise(&self.film)
    }
}

impl Default for RenderDevice {
    fn default() -> Self {
        Self::new(1, 1, 64, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use core::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn tile_grid_covers_image() {
        let grid = TileGrid::new(200, 100, 64);
        // 200/64 → 4 tiles wide (64,64,64,8), 100/64 → 2 tall (64,36)
        assert_eq!(grid.tile_count(), 4 * 2);
        // Last tile is partial.
        let last = grid.tiles.last().unwrap();
        assert_eq!(last.x, 192);
        assert_eq!(last.y, 64);
        assert_eq!(last.width, 8);
        assert_eq!(last.height, 36);
    }

    #[test]
    fn tile_area() {
        let t = Tile::new(0, 0, 64, 64);
        assert_eq!(t.area(), 4096);
    }

    #[test]
    fn adaptive_sampler_stops_after_max() {
        let mut a = AdaptiveSampler::new(1, 1);
        a.max_samples = 4;
        // First 4 samples: continue.
        for i in 0..4 {
            assert_eq!(a.add_sample(0, 0, i, Vec3A::ONE), Some(true));
        }
        // 5th: at cap, stop.
        assert_eq!(a.add_sample(0, 0, 4, Vec3A::ONE), Some(false));
    }

    #[test]
    fn adaptive_sampler_oob_returns_none() {
        let mut a = AdaptiveSampler::new(1, 1);
        assert_eq!(a.add_sample(1, 0, 0, Vec3A::ZERO), None);
    }

    #[test]
    fn oidn_denoiser_not_initialized() {
        let mut d = OidnDenoiser::new();
        assert!(!d.initialized);
        assert!(!d.init());
        assert!(!d.denoise(&Film::new(1, 1, true)));
    }

    #[test]
    fn render_device_begin_commit_pass() {
        let mut dev = RenderDevice::new(4, 4, 64, false);
        dev.film
            .add_sample(0, 0, Vec3A::ONE, Vec3A::ZERO, Vec3A::ZERO, 0.0);
        dev.begin_pass();
        assert_eq!(dev.film.pixels[0].sample_count, 0);
        dev.film
            .add_sample(0, 0, Vec3A::ONE, Vec3A::ZERO, Vec3A::ZERO, 0.0);
        dev.commit_pass();
        let p = dev.film.pixel(0, 0).unwrap();
        assert_eq!(p.sample_count, 1);
    }

    #[test]
    fn cpu_dispatcher_runs_all_tiles() {
        let disp = CpuTileDispatcher;
        let tiles = vec![Tile::new(0, 0, 4, 4), Tile::new(4, 0, 4, 4)];
        let count = AtomicUsize::new(0);
        disp.dispatch(&tiles, |_| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), 2);
    }
}
