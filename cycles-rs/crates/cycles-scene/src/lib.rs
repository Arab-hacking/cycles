//! # cycles-scene
//!
//! Host-side scene graph compiler for [`cycles-rs`] (Stage 2+).
//!
//! Validates and compiles meshes, lights, and cameras into flat SoA arrays
//! consumed by `cycles_core::KernelGlobals`. Mesh transforms are applied
//! during flattening; the separate `cycles-bvh` crate builds acceleration
//! structures over the compiled geometry.
//!
//! The compiled buffers are owned by `Scene`, and `KernelGlobals` borrows
//! them with the lifetime of `&Scene` — no dangling references, no heap
//! aliases in the kernel.

#![no_std]
#![deny(missing_docs)]

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;

use cycles_math::{Mat4, Vec3A, Vec4};

/// A host-side mesh before compilation to device buffers.
#[derive(Clone, Debug)]
pub struct Mesh {
    /// Mesh name for scene identification.
    pub name: String,
    /// Vertex positions in the mesh's local coordinate system.
    pub vertex_positions: Vec<Vec3A>,
    /// Triangle indices into `vertex_positions`.
    pub triangle_indices: Vec<[u32; 3]>,
    /// Object-to-world transform applied when the scene is compiled.
    pub transform: Mat4,
}

impl Mesh {
    /// Create a mesh with an identity object transform.
    #[must_use]
    pub fn new(
        name: String,
        vertex_positions: Vec<Vec3A>,
        triangle_indices: Vec<[u32; 3]>,
    ) -> Self {
        Self {
            name,
            vertex_positions,
            triangle_indices,
            transform: Mat4::IDENTITY,
        }
    }
}

/// An error detected while flattening a host scene for the renderer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SceneCompileError {
    /// A mesh transform contains NaN or infinity.
    NonFiniteTransform {
        /// Index of the invalid mesh in [`Scene::meshes`].
        mesh_index: usize,
    },
    /// A mesh transform is singular or has a non-finite inverse.
    SingularTransform {
        /// Index of the singular mesh in [`Scene::meshes`].
        mesh_index: usize,
    },
    /// A local or transformed vertex contains NaN or infinity.
    NonFiniteVertex {
        /// Index of the mesh containing the vertex.
        mesh_index: usize,
        /// Index of the vertex within the mesh.
        vertex_index: usize,
    },
    /// A triangle references a vertex outside its mesh's vertex array.
    TriangleIndexOutOfBounds {
        /// Index of the mesh containing the triangle.
        mesh_index: usize,
        /// Index of the triangle within the mesh.
        triangle_index: usize,
        /// Invalid local vertex index.
        vertex_index: u32,
    },
    /// The flattened vertex array cannot be represented with `u32` indices.
    VertexCountOverflow,
}

impl core::fmt::Display for SceneCompileError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NonFiniteTransform { mesh_index } => {
                write!(formatter, "mesh {mesh_index} has a non-finite transform")
            }
            Self::SingularTransform { mesh_index } => {
                write!(formatter, "mesh {mesh_index} has a singular transform")
            }
            Self::NonFiniteVertex {
                mesh_index,
                vertex_index,
            } => write!(
                formatter,
                "vertex {vertex_index} in mesh {mesh_index} is non-finite"
            ),
            Self::TriangleIndexOutOfBounds {
                mesh_index,
                triangle_index,
                vertex_index,
            } => write!(
                formatter,
                "triangle {triangle_index} in mesh {mesh_index} references vertex {vertex_index} out of bounds"
            ),
            Self::VertexCountOverflow => {
                formatter.write_str("flattened scene exceeds the u32 vertex-index limit")
            }
        }
    }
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

    /// Compile the scene into flat device buffers and return a `KernelGlobals`
    /// borrowing them for the lifetime of `&self`.
    ///
    /// Mesh vertices are transformed into world space. Invalid indices,
    /// non-finite data, singular transforms, and `u32` index overflow return
    /// an error instead of panicking or silently producing bad geometry.
    pub fn compile(&mut self) -> Result<cycles_core::KernelGlobals<'_>, SceneCompileError> {
        self.compiled = false;

        let mut vertices: Vec<cycles_core::Vertex> = Vec::new();
        let mut triangles: Vec<cycles_core::Triangle> = Vec::new();
        let mut mesh_transforms = Vec::with_capacity(self.meshes.len());
        let mut mesh_inv_transforms = Vec::with_capacity(self.meshes.len());
        let mut vertex_offset = 0_u32;

        for (mesh_index, mesh) in self.meshes.iter().enumerate() {
            if !matrix_is_finite(mesh.transform) {
                return Err(SceneCompileError::NonFiniteTransform { mesh_index });
            }
            let determinant = mesh.transform.determinant();
            if !determinant.is_finite() || determinant.abs() <= f32::MIN_POSITIVE {
                return Err(SceneCompileError::SingularTransform { mesh_index });
            }
            let inverse_transform = mesh.transform.inverse();
            if !matrix_is_finite(inverse_transform) {
                return Err(SceneCompileError::SingularTransform { mesh_index });
            }

            let mesh_vertex_count = u32::try_from(mesh.vertex_positions.len())
                .map_err(|_| SceneCompileError::VertexCountOverflow)?;
            let next_vertex_offset = vertex_offset
                .checked_add(mesh_vertex_count)
                .ok_or(SceneCompileError::VertexCountOverflow)?;
            mesh_transforms.push(mesh.transform);
            mesh_inv_transforms.push(inverse_transform);

            for (vertex_index, &position) in mesh.vertex_positions.iter().enumerate() {
                if !vec3_is_finite(position) {
                    return Err(SceneCompileError::NonFiniteVertex {
                        mesh_index,
                        vertex_index,
                    });
                }
                let world_position = transform_position(mesh.transform, position).ok_or(
                    SceneCompileError::NonFiniteVertex {
                        mesh_index,
                        vertex_index,
                    },
                )?;
                vertices.push(cycles_core::Vertex { p: world_position });
            }

            for (triangle_index, triangle) in mesh.triangle_indices.iter().enumerate() {
                for &vertex_index in triangle {
                    if vertex_index >= mesh_vertex_count {
                        return Err(SceneCompileError::TriangleIndexOutOfBounds {
                            mesh_index,
                            triangle_index,
                            vertex_index,
                        });
                    }
                }
                triangles.push(cycles_core::Triangle {
                    v: [
                        vertex_offset + triangle[0],
                        vertex_offset + triangle[1],
                        vertex_offset + triangle[2],
                    ],
                    material_index: 0,
                });
            }
            vertex_offset = next_vertex_offset;
        }

        self.compiled_vertices = vertices;
        self.compiled_triangles = triangles;
        self.compiled_mesh_transforms = mesh_transforms;
        self.compiled_mesh_inv_transforms = mesh_inv_transforms;
        self.compiled = true;

        Ok(cycles_core::build_globals(
            &self.compiled_triangles,
            &self.compiled_vertices,
            &[], // QBVH nodes are built by cycles-bvh.
            &[], // Primitive refs are built by cycles-bvh.
            &self.lights,
            &[], // Emissions are compiled from materials.
            &self.camera,
            &[], // SVM bytecode is compiled from materials.
            &self.compiled_mesh_transforms,
            &self.compiled_mesh_inv_transforms,
            0, // features
        ))
    }

    /// Whether this scene has been compiled into flat buffers.
    #[must_use]
    pub fn is_compiled(&self) -> bool {
        self.compiled
    }
}

fn matrix_is_finite(matrix: Mat4) -> bool {
    matrix.to_cols_array().iter().all(|value| value.is_finite())
}

fn vec3_is_finite(value: Vec3A) -> bool {
    value.x.is_finite() && value.y.is_finite() && value.z.is_finite()
}

fn transform_position(transform: Mat4, position: Vec3A) -> Option<Vec3A> {
    let homogeneous = transform * Vec4::new(position.x, position.y, position.z, 1.0);
    if !homogeneous.w.is_finite() || homogeneous.w.abs() <= f32::MIN_POSITIVE {
        return None;
    }

    let inverse_w = 1.0 / homogeneous.w;
    let world_position = Vec3A::new(
        homogeneous.x * inverse_w,
        homogeneous.y * inverse_w,
        homogeneous.z * inverse_w,
    );
    vec3_is_finite(world_position).then_some(world_position)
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
        let g = scene.compile().unwrap();
        assert_eq!(g.triangles.len(), 0);
        assert_eq!(g.vertices.len(), 0);
        assert_eq!(g.light_count(), 0);
        assert!(scene.is_compiled());
    }

    #[test]
    fn compile_single_triangle() {
        let mut scene = Scene::new();
        scene.meshes.push(Mesh::new(
            String::from("triangle"),
            vec![
                Vec3A::new(-1.0, -1.0, 0.0),
                Vec3A::new(1.0, -1.0, 0.0),
                Vec3A::new(0.0, 1.0, 0.0),
            ],
            vec![[0, 1, 2]],
        ));
        let g = scene.compile().unwrap();
        assert_eq!(g.vertices.len(), 3);
        assert_eq!(g.triangles.len(), 1);
        assert_eq!(g.triangles[0].v, [0, 1, 2]);
    }

    #[test]
    fn compile_applies_and_retains_mesh_transform() {
        let transform = Mat4::from_cols(
            Vec4::new(2.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 3.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 4.0, 0.0),
            Vec4::new(5.0, 6.0, 7.0, 1.0),
        );
        let mut mesh = Mesh::new(
            String::from("transformed triangle"),
            vec![
                Vec3A::new(-1.0, -1.0, 0.0),
                Vec3A::new(1.0, -1.0, 0.0),
                Vec3A::new(0.0, 1.0, 0.0),
            ],
            vec![[0, 1, 2]],
        );
        mesh.transform = transform;

        let mut scene = Scene::new();
        scene.meshes.push(mesh);
        scene.meshes.push(Mesh::new(
            String::from("second triangle"),
            vec![
                Vec3A::new(-1.0, -1.0, 0.0),
                Vec3A::new(1.0, -1.0, 0.0),
                Vec3A::new(0.0, 1.0, 0.0),
            ],
            vec![[0, 1, 2]],
        ));
        let globals = scene.compile().unwrap();

        assert_eq!(globals.mesh_transforms.len(), 2);
        assert_eq!(globals.mesh_inv_transforms.len(), 2);
        assert_eq!(globals.vertices.len(), 6);
        assert!((globals.vertices[0].p - Vec3A::new(3.0, 3.0, 7.0)).length() < 1e-5);
        assert_eq!(globals.triangles[0].v, [0, 1, 2]);
        assert_eq!(globals.triangles[1].v, [3, 4, 5]);

        let world = globals.vertices[0].p;
        let local = globals.mesh_inv_transforms[0] * Vec4::new(world.x, world.y, world.z, 1.0);
        assert!(
            (Vec3A::new(local.x, local.y, local.z) - Vec3A::new(-1.0, -1.0, 0.0)).length() < 1e-5
        );
    }

    #[test]
    fn compile_rejects_out_of_range_triangle_indices() {
        let mut scene = Scene::new();
        scene.meshes.push(Mesh::new(
            String::from("invalid triangle"),
            vec![Vec3A::ZERO; 3],
            vec![[0, 1, 3]],
        ));

        let error = scene.compile().unwrap_err();

        assert_eq!(
            error,
            SceneCompileError::TriangleIndexOutOfBounds {
                mesh_index: 0,
                triangle_index: 0,
                vertex_index: 3,
            }
        );
        assert!(!scene.is_compiled());
    }

    #[test]
    fn compile_rejects_singular_mesh_transform() {
        let mut mesh = Mesh::new(String::from("singular"), Vec::new(), Vec::new());
        mesh.transform = Mat4::from_cols(
            Vec4::ZERO,
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        );
        let mut scene = Scene::new();
        scene.meshes.push(mesh);

        assert_eq!(
            scene.compile().unwrap_err(),
            SceneCompileError::SingularTransform { mesh_index: 0 }
        );
    }
}
