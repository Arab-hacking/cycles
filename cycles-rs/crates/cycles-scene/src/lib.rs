//! # cycles-scene
//!
//! Host-side scene graph compiler for [`cycles-rs`] (Stage 2+).
//!
//! Compiles meshes, shaders, lights, and cameras into flat SoA arrays
//! consumed by `cycles_core::KernelGlobals`. Stage 2 implements the BVH
//! builder and the `Scene::update` compilation pass.
//!
//! The compiled buffers are owned by `Scene`, and `KernelGlobals` borrows
//! them with the lifetime of `&Scene` — no dangling references, no heap
//! aliases in the kernel.

#![no_std]
#![deny(missing_docs)]

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

/// A host-side mesh before compilation to device buffers.
#[derive(Clone, Debug)]
pub struct Mesh {
    /// Mesh name for scene identification.
    pub name: String,
    /// Vertex positions in the mesh's local coordinate system.
    pub vertex_positions: Vec<cycles_math::Vec3A>,
    /// Triangle indices into `vertex_positions`.
    pub triangle_indices: Vec<[u32; 3]>,
}

/// Host-side scene: collection of meshes, lights, and one camera. Owns the
/// compiled device buffers after `compile()` is called.
#[derive(Clone, Debug)]
pub struct Scene {
    /// Meshes included in the scene.
    pub meshes: Vec<Mesh>,
    /// Lights that illuminate the scene.
    pub lights: Vec<cycles_core::Light>,
    /// Camera parameters used to render the scene.
    pub camera: cycles_core::KernelCamera,
    // ---- compiled device buffers (owned, borrowed by KernelGlobals) ----
    compiled_vertices: Vec<cycles_core::Vertex>,
    compiled_triangles: Vec<cycles_core::Triangle>,
    compiled_mesh_transforms: Vec<cycles_math::Mat4>,
    compiled_mesh_inv_transforms: Vec<cycles_math::Mat4>,
    compiled: bool,
}

impl Scene {
    /// Create an empty scene with the default camera.
    #[must_use]
    pub fn new() -> Self {
        Self {
            meshes: Vec::new(),
            lights: Vec::new(),
            camera: cycles_core::KernelCamera::default(),
            compiled_vertices: Vec::new(),
            compiled_triangles: Vec::new(),
            compiled_mesh_transforms: Vec::new(),
            compiled_mesh_inv_transforms: Vec::new(),
            compiled: false,
        }
    }

    /// Compile the scene into flat device buffers (owned here) and build a
    /// `KernelGlobals` borrowing them with the lifetime of `&self`.
    #[must_use]
    pub fn compile(&mut self) -> cycles_core::KernelGlobals<'_> {
        let mut vertices: Vec<cycles_core::Vertex> = Vec::new();
        let mut triangles: Vec<cycles_core::Triangle> = Vec::new();
        let mut vertex_offset: u32 = 0;
        for mesh in &self.meshes {
            for &p in &mesh.vertex_positions {
                vertices.push(cycles_core::Vertex { p });
            }
            for tri in &mesh.triangle_indices {
                triangles.push(cycles_core::Triangle {
                    v: [
                        tri[0] + vertex_offset,
                        tri[1] + vertex_offset,
                        tri[2] + vertex_offset,
                    ],
                    material_index: 0,
                });
            }
            vertex_offset += mesh.vertex_positions.len() as u32;
        }

        let mesh_transforms: Vec<cycles_math::Mat4> = self
            .meshes
            .iter()
            .map(|_| cycles_math::Mat4::IDENTITY)
            .collect();
        let mesh_inv_transforms: Vec<cycles_math::Mat4> = self
            .meshes
            .iter()
            .map(|_| cycles_math::Mat4::IDENTITY)
            .collect();

        self.compiled_vertices = vertices;
        self.compiled_triangles = triangles;
        self.compiled_mesh_transforms = mesh_transforms;
        self.compiled_mesh_inv_transforms = mesh_inv_transforms;
        self.compiled = true;

        cycles_core::build_globals(
            &self.compiled_triangles,
            &self.compiled_vertices,
            &[], // QBVH nodes (Stage 2)
            &[], // primitive refs (Stage 2)
            &self.lights,
            &[], // emissions (Stage 2+)
            &self.camera,
            &[], // SVM bytecode (Stage 3)
            &self.compiled_mesh_transforms,
            &self.compiled_mesh_inv_transforms,
            0, // features
        )
    }

    /// Whether this scene has been compiled into flat buffers.
    #[must_use]
    pub fn is_compiled(&self) -> bool {
        self.compiled
    }
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    #[test]
    fn compile_empty_scene() {
        let mut scene = Scene::new();
        let g = scene.compile();
        assert!(scene.is_compiled());
        assert_eq!(g.triangles.len(), 0);
        assert_eq!(g.vertices.len(), 0);
        assert_eq!(g.light_count(), 0);
    }

    #[test]
    fn compile_single_triangle() {
        let mut scene = Scene::new();
        scene.meshes.push(Mesh {
            name: String::from("triangle"),
            vertex_positions: vec![
                cycles_math::Vec3A::new(-1.0, -1.0, 0.0),
                cycles_math::Vec3A::new(1.0, -1.0, 0.0),
                cycles_math::Vec3A::new(0.0, 1.0, 0.0),
            ],
            triangle_indices: vec![[0, 1, 2]],
        });
        let g = scene.compile();
        assert_eq!(g.vertices.len(), 3);
        assert_eq!(g.triangles.len(), 1);
        assert_eq!(g.triangles[0].v, [0, 1, 2]);
    }
}
