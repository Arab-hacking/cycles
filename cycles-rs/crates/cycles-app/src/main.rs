//! cycles-rs standalone binary — Cornell Box smoke test.
//!
//! Exercises the full Stage 1–5 pipeline:
//!   Scene arrays → cycles-core::build_globals → cycles-bvh::BVH →
//!   cycles-integrator::WavefrontIntegrator → cycles-film::Film → PPM.
//!
//! Run (requires a Rust toolchain + crates.io access or vendored deps):
//! ```sh
//! cargo run --release -p cycles-app
//! ```
//! Writes `cornell_box.ppm` in the working directory.

use cycles_bvh::BVH;
use cycles_core::{
    build_globals, KernelCamera, KernelGlobals, Light, PrimitiveRef, Ray, RayVisibility,
};
use cycles_film::Film;
use cycles_integrator::{
    IntersectClosest, PathRayFlag, PathState, PathStateBuffer, ShadeSurface, StageContext,
    WavefrontIntegrator,
};
use cycles_kernel::ray_triangle_intersect;
use cycles_math::Vec3A;

fn main() {
    // ---- 1. Build a small Cornell Box scene (flat arrays) ----
    let (image_w, image_h) = (128u32, 128u32);

    let mut vertices: Vec<Vec3A> = Vec::new();
    let mut triangles: Vec<cycles_bvh::TriangleRef> = Vec::new();

    // Floor: two white triangles at z = 0.
    let fv = [
        Vec3A::new(-5.0, -5.0, 0.0),
        Vec3A::new(5.0, -5.0, 0.0),
        Vec3A::new(-5.0, 5.0, 0.0),
        Vec3A::new(5.0, 5.0, 0.0),
    ];
    for &p in &fv {
        vertices.push(p);
    }
    triangles.push(cycles_bvh::TriangleRef {
        v: [0, 1, 2],
        object_id: 0,
        prim_id: 0,
    });
    triangles.push(cycles_bvh::TriangleRef {
        v: [1, 3, 2],
        object_id: 0,
        prim_id: 1,
    });

    // Light quad on the ceiling (z = 10, y = 5).
    let lv = [
        Vec3A::new(-1.0, 4.0, 10.0),
        Vec3A::new(1.0, 4.0, 10.0),
        Vec3A::new(-1.0, 6.0, 10.0),
        Vec3A::new(1.0, 6.0, 10.0),
    ];
    let base = vertices.len() as u32;
    for &p in &lv {
        vertices.push(p);
    }
    triangles.push(cycles_bvh::TriangleRef {
        v: [base, base + 1, base + 2],
        object_id: 0,
        prim_id: 2,
    });
    triangles.push(cycles_bvh::TriangleRef {
        v: [base + 1, base + 3, base + 2],
        object_id: 0,
        prim_id: 3,
    });

    let lights = vec![Light {
        position: Vec3A::new(0.0, 5.0, 10.0),
        color: Vec3A::new(20.0, 20.0, 20.0),
        power: 500.0,
        radius: 0.0,
        padding: [0.0; 2],
    }];

    let camera = KernelCamera {
        position: Vec3A::new(0.0, 0.0, -12.0),
        ..KernelCamera::default()
    };

    // ---- 2. Build BVH + KernelGlobals ----
    let bvh = BVH::build(&triangles, &vertices, 4);

    // Flatten primitive refs for QBVH leaves.
    let primitives: Vec<PrimitiveRef> = triangles
        .iter()
        .map(|t| PrimitiveRef {
            object_id: t.object_id,
            prim_id: t.prim_id,
        })
        .collect();

    // KernelGlobals borrows BVH's node/primitive slices (all locals, same lifetime).
    let globals: KernelGlobals = build_globals(
        &[], // triangles (unused by BVH traversal here)
        &[], // vertices (unused by BVH traversal here)
        &bvh.nodes,
        &primitives,
        &lights,
        &[],
        &camera,
        &[],
        &[],
        &[],
        0,
    );

    // ---- 3. Wavefront integrator over tiles ----
    let mut film = Film::new(image_w, image_h, false);
    let mut integrator = WavefrontIntegrator::new();
    integrator.add_stage(Box::new(IntersectClosest));
    integrator.add_stage(Box::new(ShadeSurface {
        surface_program: None,
    }));

    let tile_size = 32u32;
    let tiles = make_tile_grid(image_w, image_h, tile_size);
    let ctx = StageContext {
        globals: &globals,
        accel: &bvh,
    };

    for tile in &tiles {
        let mut buffer = PathStateBuffer::new(tile.area() as usize * 4); // 4 spp

        // Stage 1 (init_from_camera): primary rays for this tile.
        for sy in 0..tile.height {
            for sx in 0..tile.width {
                for _s in 0..4u32 {
                    let px = (tile.x + sx) as f32 + 0.5;
                    let py = (tile.y + sy) as f32 + 0.5;
                    let ndc_x = (px / image_w as f32) * 2.0 - 1.0;
                    let ndc_y = 1.0 - (py / image_h as f32) * 2.0;
                    let dir = Vec3A::new(ndc_x, ndc_y, -1.0).normalize();
                    let ray = Ray::new(camera.position, dir, 0.001, f32::MAX, 0.0);
                    buffer.push(PathState {
                        ray,
                        throughput: Vec3A::ONE,
                        rng_state: 0,
                        bounce: 0,
                        visibility: RayVisibility::CAMERA,
                        path_flags: PathRayFlag::NONE,
                        mis_weight: 1.0,
                        active: true,
                        _pad: [0; 3],
                    });
                }
            }
        }

        // Stages 2–4 via the integrator pipeline.
        let _active = integrator.run_iteration(&mut buffer, &ctx);

        // ---- 4. Accumulate hits into film ----
        for i in 0..buffer.len() {
            if let Some(f) = buffer.get(i) {
                if *f.active {
                    // throughput.xyz holds (t, u, v) packed by intersect_closest.
                    let t = f.throughput.x;
                    let _hit_point = f.ray.at(t);
                    let pixel_index = i / 4; // Four path samples per pixel.
                    let lane_x = (pixel_index % (tile.width as usize)) as u32;
                    let lane_y = (pixel_index / (tile.width as usize)) as u32;
                    // Simple shader: white on hit, distance-fogged.
                    let fog = (-t * 0.05).exp().clamp(0.0, 1.0);
                    let color = Vec3A::splat(fog) * Vec3A::new(0.6, 0.7, 0.8);
                    assert!(film.add_sample(
                        tile.x + lane_x,
                        tile.y + lane_y,
                        color,
                        color,
                        Vec3A::Z,
                        t,
                    ));
                }
            }
        }
    }

    film.commit();

    // ---- 5. Write PPM ----
    write_ppm(&film, image_w, image_h, "cornell_box.ppm");
    println!(
        "cycles-rs: rendered {}x{} Cornell Box -> cornell_box.ppm",
        image_w, image_h
    );
}

/// Regular screen-space tile grid.
fn make_tile_grid(image_w: u32, image_h: u32, tile_size: u32) -> Vec<cycles_device::Tile> {
    let mut tiles = Vec::new();
    let mut y = 0;
    while y < image_h {
        let tw = (image_h - y).min(tile_size);
        let mut x = 0;
        while x < image_w {
            let th = (image_w - x).min(tile_size);
            tiles.push(cycles_device::Tile::new(x, y, th, tw));
            x += tile_size;
        }
        y += tile_size;
    }
    tiles
}

/// Write film as a PPM (binary RGB8).
fn write_ppm(film: &Film, width: u32, height: u32, path: &str) {
    let mut ppm = format!("P6\n{} {}\n255\n", width, height).into_bytes();
    for y in 0..height {
        for x in 0..width {
            let p = film.pixel(x, y).unwrap();
            let c = p.combined.clamp(Vec3A::ZERO, Vec3A::ONE) * 255.0;
            ppm.extend_from_slice(&[c.x as u8, c.y as u8, c.z as u8]);
        }
    }
    std::fs::write(path, ppm).expect("write PPM");
}

/// Ray–triangle intersect helper (exercises cycles-kernel directly).
#[allow(dead_code)]
fn intersect_tri(
    ray: &Ray,
    v0: Vec3A,
    v1: Vec3A,
    v2: Vec3A,
    tmin: f32,
    tmax: f32,
) -> Option<(f32, f32, f32)> {
    ray_triangle_intersect(
        [ray.p.x, ray.p.y, ray.p.z],
        [ray.d.x, ray.d.y, ray.d.z],
        tmin,
        tmax,
        [v0.x, v0.y, v0.z],
        [v1.x, v1.y, v1.z],
        [v2.x, v2.y, v2.z],
    )
}
