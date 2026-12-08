//! `KernelGlobals<'a>` — immutable scene-data container for the kernel.
//!
//! Port of Blender Cycles `KernelGlobalsCPU` / `ThreadKernelGlobalsCPU`
//! (`src/kernel/device/cpu/globals.h`) and the flat `kernel_array<const T>`
//! arrays from `src/kernel/data_arrays.h`.
//!
//! In Cycles, `KernelGlobalsCPU` holds per-thread copies of flat device
//! arrays (`bvh_nodes`, `tri_verts`, `lights`, `svm_nodes`, ...) accessed
//! through `kernel_data_fetch(name, index)` macros, all rooted at the
//! global `ccl_global KernelGlobals *kg` pointer.
//!
//! Here `KernelGlobals<'a>` holds `&'a [T]` slices for every device array.
//! After `Scene::update` compiles the scene into flat `SoA` buffers, a single
//! `KernelGlobals` is handed to the kernel as an immutable context — no
//! `Arc<Mutex<T>>`, no heap, no global mutable state. `KernelGlobals<'a>`
//! is `Sync` and safe to share across rayon threads.

use bytemuck::{Pod, Zeroable};

use crate::{Mat4, PrimitiveRef, QbvhNode, Vec2, Vec3A, MAX_CLOSURES};

/// Typed handles into the flat scene arrays (Cycles `MeshId`, `ShaderId`
/// style). Using `u32` keeps indices 4 bytes and matches GPU buffer
/// addressing.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct MeshId(
    /// Mesh index.
    pub u32,
);

/// Typed handle to a shader in the scene's flat arrays.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct ShaderId(
    /// Shader index.
    pub u32,
);

/// Typed handle to a light in the scene's flat arrays.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Pod, Zeroable)]
pub struct LightId(
    /// Light index.
    pub u32,
);

/// A single flattened triangle: three vertex indices into `vertex_positions`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Triangle {
    /// Indices of the triangle's three vertices.
    pub v: [u32; 3],
    /// Material index used to shade the triangle.
    pub material_index: u32,
}

/// A flattened BVH node (4-wide QBVH ready — see `cycles-bvh` stage 2).
/// 32 bytes: two `AABB` children (each 16 bytes for `min` and `max`
/// `Vec3A`) + bounds.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Zeroable)]
pub struct BvhNode {
    /// Child A (`min.x`, `min.y`, `min.z`, `escape_index_or_primitive_offset`).
    pub child_a_min: Vec3A,
    /// Child A max + count.
    pub child_a_max: Vec3A,
    /// Child B min.
    pub child_b_min: Vec3A,
    /// Child B max.
    pub child_b_max: Vec3A,
}

/// Flattened vertex with world-space position and shading attributes.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Zeroable)]
pub struct Vertex {
    /// Vertex position in world space.
    pub p: Vec3A,
    /// Smooth shading normal in world space; zero means use the geometric normal.
    pub n: Vec3A,
    /// Primary texture coordinates; zero when the mesh has no UV set.
    pub uv: Vec2,
}

impl Vertex {
    /// Create a position-only vertex with no smooth normal or UV coordinates.
    #[must_use]
    pub const fn new(p: Vec3A) -> Self {
        Self {
            p,
            n: Vec3A::ZERO,
            uv: Vec2::ZERO,
        }
    }
}

/// A point light source.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Zeroable)]
pub struct Light {
    /// Light position in world space.
    pub position: Vec3A,
    /// Color (radiance) in linear RGB.
    pub color: Vec3A,
    /// Power (watts) — for area lights `color * power` gives radiance.
    pub power: f32,
    /// Radius for area and spot lights.
    pub radius: f32,
    /// Padding to preserve the 16-byte layout.
    pub padding: [f32; 2],
}

/// Emission shader (background / emissive surface).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Zeroable)]
pub struct Emission {
    /// Emission color in linear RGB.
    pub color: Vec3A,
    /// Emission strength multiplier.
    pub strength: f32,
    /// Padding to preserve the 16-byte layout.
    pub padding: [f32; 3],
}

/// Camera parameters for `init_from_camera` (stage 4).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Zeroable)]
pub struct KernelCamera {
    /// World-to-view matrix.
    pub view_matrix: Mat4,
    /// Projection matrix.
    pub proj_matrix: Mat4,
    /// Camera position (world space).
    pub position: Vec3A,
    /// Padding to preserve the 16-byte layout.
    pub padding: f32,
}

const DEFAULT_KERNEL_CAMERA: KernelCamera = KernelCamera {
    view_matrix: Mat4::IDENTITY,
    proj_matrix: Mat4::IDENTITY,
    position: Vec3A::ZERO,
    padding: 0.0,
};

/// The immutable kernel context. Lifetime `'a` ties it to the scene's
/// compiled buffers, guaranteeing the kernel never sees dangling data.
///
/// # Usage
///
/// ```
/// use cycles_core::KernelGlobals;
///
/// let globals = KernelGlobals::default();
/// // Pass `&globals` to every wavefront stage.
/// assert_eq!(globals.light_count(), 0);
/// ```
#[repr(C)]
#[derive(Clone, Debug)]
pub struct KernelGlobals<'a> {
    /// Flat triangle index buffer.
    pub triangles: &'a [Triangle],
    /// Flat vertex buffer with world-space positions and interpolated attributes.
    pub vertices: &'a [Vertex],
    /// Flattened QBVH nodes (64-byte, 4-wide).
    pub qbvh_nodes: &'a [QbvhNode],
    /// Flat primitive references (`object_id`, `prim_id`) indexed by QBVH leaves.
    pub primitives: &'a [PrimitiveRef],
    /// Point/area/spot lights.
    pub lights: &'a [Light],
    /// Emissive shaders.
    pub emissions: &'a [Emission],
    /// Camera (single for stage 1; array for stereo later).
    pub camera: &'a KernelCamera,
    /// SVM bytecode (flat `Vec<u32>` compiled from shader graphs).
    pub svm_bytecode: &'a [u32],
    /// Per-mesh object-to-world transform, retained for object-space shading.
    /// Compiled vertex positions are already in world space.
    pub mesh_transforms: &'a [Mat4],
    /// Per-mesh inverse transform (world -> object) for object-space shading.
    pub mesh_inv_transforms: &'a [Mat4],
    /// Global scene flags (features enabled, max closures, etc.).
    pub features: u32,
    /// Maximum closures per shader (Cycles `max_closures`).
    pub max_closures: u32,
}

impl Default for KernelGlobals<'_> {
    fn default() -> Self {
        Self {
            triangles: &[],
            vertices: &[],
            qbvh_nodes: &[],
            primitives: &[],
            lights: &[],
            emissions: &[],
            camera: &DEFAULT_KERNEL_CAMERA,
            svm_bytecode: &[],
            mesh_transforms: &[],
            mesh_inv_transforms: &[],
            features: 0,
            max_closures: 64,
        }
    }
}

impl Default for KernelCamera {
    fn default() -> Self {
        Self {
            view_matrix: Mat4::IDENTITY,
            proj_matrix: Mat4::IDENTITY,
            position: Vec3A::ZERO,
            padding: 0.0,
        }
    }
}

impl Default for Light {
    fn default() -> Self {
        Self {
            position: Vec3A::ZERO,
            color: Vec3A::ZERO,
            power: 0.0,
            radius: 0.0,
            padding: [0.0; 2],
        }
    }
}

impl Default for Emission {
    fn default() -> Self {
        Self {
            color: Vec3A::ZERO,
            strength: 0.0,
            padding: [0.0; 3],
        }
    }
}

impl Default for Triangle {
    fn default() -> Self {
        Self {
            v: [u32::MAX; 3],
            material_index: u32::MAX,
        }
    }
}

impl Default for BvhNode {
    fn default() -> Self {
        Self {
            child_a_min: Vec3A::ZERO,
            child_a_max: Vec3A::ZERO,
            child_b_min: Vec3A::ZERO,
            child_b_max: Vec3A::ZERO,
        }
    }
}

impl Default for Vertex {
    fn default() -> Self {
        Self::new(Vec3A::ZERO)
    }
}

impl KernelGlobals<'_> {
    /// `kernel_data_fetch`-style accessor: fetch a triangle by index with
    /// bounds-checking in debug, unchecked in release (matching Cycles'
    /// device-side direct array indexing).
    #[must_use]
    #[inline(always)]
    pub fn triangle(&self, index: u32) -> Option<&Triangle> {
        self.triangles.get(index as usize)
    }

    /// Fetch a vertex by index.
    #[must_use]
    #[inline(always)]
    pub fn vertex(&self, index: u32) -> Option<&Vertex> {
        self.vertices.get(index as usize)
    }

    /// Fetch a light by typed index.
    #[must_use]
    #[inline(always)]
    pub fn light(&self, index: LightId) -> Option<&Light> {
        self.lights.get(index.0 as usize)
    }

    /// Number of lights (Cycles `light_count`).
    #[must_use]
    #[inline(always)]
    pub fn light_count(&self) -> u32 {
        self.lights.len() as u32
    }

    /// Whether the scene contains any emissive geometry/background.
    #[must_use]
    #[inline(always)]
    pub fn has_emission(&self) -> bool {
        !self.emissions.is_empty()
    }
}

/// Build a `KernelGlobals` from compiled scene buffers. This is the host-side
/// entry point called once after `Scene::update` (stage 2+).
#[must_use]
pub fn build_globals<'a>(
    triangles: &'a [Triangle],
    vertices: &'a [Vertex],
    qbvh_nodes: &'a [QbvhNode],
    primitives: &'a [PrimitiveRef],
    lights: &'a [Light],
    emissions: &'a [Emission],
    camera: &'a KernelCamera,
    svm_bytecode: &'a [u32],
    mesh_transforms: &'a [Mat4],
    mesh_inv_transforms: &'a [Mat4],
    features: u32,
) -> KernelGlobals<'a> {
    KernelGlobals {
        triangles,
        vertices,
        qbvh_nodes,
        primitives,
        lights,
        emissions,
        camera,
        svm_bytecode,
        mesh_transforms,
        mesh_inv_transforms,
        features,
        max_closures: MAX_CLOSURES as u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Mat4;

    #[test]
    fn default_globals_are_empty() {
        let g = KernelGlobals::default();
        assert!(g.triangles.is_empty());
        assert!(g.lights.is_empty());
        assert_eq!(g.light_count(), 0);
        assert!(!g.has_emission());
    }

    #[test]
    fn build_globals_wires_slices() {
        let tri = Triangle {
            v: [0, 1, 2],
            material_index: 0,
        };
        let vert = Vertex::new(Vec3A::ZERO);
        let qnode = QbvhNode::EMPTY;
        let prim = PrimitiveRef {
            object_id: 0,
            prim_id: 0,
        };
        let light = Light {
            position: Vec3A::ZERO,
            color: Vec3A::ONE,
            power: 100.0,
            radius: 0.0,
            padding: [0.0; 2],
        };
        let cam = KernelCamera::default();
        let bytes: [u32; 4] = [1, 2, 3, 4];
        let transforms: [Mat4; 1] = [Mat4::IDENTITY];
        let triangles = [tri];
        let vertices = [vert];
        let qnodes = [qnode];
        let primitives = [prim];
        let lights = [light];

        let g = build_globals(
            &triangles,
            &vertices,
            &qnodes,
            &primitives,
            &lights,
            &[],
            &cam,
            &bytes,
            &transforms,
            &transforms,
            0,
        );

        assert_eq!(g.triangles.len(), 1);
        assert_eq!(g.triangles[0].v, [0, 1, 2]);
        assert_eq!(g.qbvh_nodes.len(), 1);
        assert_eq!(g.primitives.len(), 1);
        assert_eq!(g.light_count(), 1);
        assert_eq!(g.lights[0].power, 100.0);
        assert_eq!(g.svm_bytecode, &bytes);
        assert!(g.triangle(0).is_some());
        assert!(g.triangle(1).is_none()); // bounds-checked
    }

    #[test]
    fn kernel_globals_is_sync() {
        fn assert_sync<T: Sync>() {}
        assert_sync::<KernelGlobals<'static>>();
    }
}
