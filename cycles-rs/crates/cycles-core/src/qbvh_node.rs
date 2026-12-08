//! QBVH node layout — 64-byte cache-line-aligned 4-wide BVH node.
//!
//! Each node stores 4 children. Every child is 16 bytes:
//!   - 6 × `u16` quantized `AABB` bounds (`min_x`, `min_y`, `min_z`, `max_x`, `max_y`, `max_z`)
//!   - `u32` child reference: bit 31 = 1 → primitive index, 0 → node index,
//!     `u32::MAX` → empty child
//!
//! Quantization is relative to the scene's AABB (stored in `BVH`, not here)
//! using 16-bit fixed point. This keeps a full node in exactly 64 bytes,
//! matching the cache-line requirement from the design doc.
//!
//! `QbvhNode` and `QbvhChild` are `#[repr(C)]` + `bytemuck::Pod` so they can
//! be uploaded directly to GPU buffers.

use crate::{Vec3A, AABB};

use bytemuck::{Pod, Zeroable};

/// One child of a QBVH node (16 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct QbvhChild {
    /// Quantized minimum x bound.
    pub min_x: u16,
    /// Quantized minimum y bound.
    pub min_y: u16,
    /// Quantized minimum z bound.
    pub min_z: u16,
    /// Quantized maximum x bound.
    pub max_x: u16,
    /// Quantized maximum y bound.
    pub max_y: u16,
    /// Quantized maximum z bound.
    pub max_z: u16,
    /// Child reference. Bit 31 set → primitive index (into `BVH.primitives`),
    /// clear → node index (into `BVH.nodes`). `u32::MAX` → empty child.
    pub index: u32,
}

const _: () = assert!(core::mem::size_of::<QbvhChild>() == 16);

/// QBVH node — 4 children, exactly 64 bytes, 64-byte aligned.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct QbvhNode {
    /// Four child bounds and references.
    pub children: [QbvhChild; 4],
}

const _: () = assert!(core::mem::size_of::<QbvhNode>() == 64);
const _: () = assert!(core::mem::align_of::<QbvhNode>() == 64);

/// Reference to a scene primitive (triangle, sphere, etc.).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct PrimitiveRef {
    /// Object containing the primitive.
    pub object_id: u32,
    /// Primitive index within the object.
    pub prim_id: u32,
}

impl QbvhChild {
    /// Empty child sentinel.
    pub const EMPTY: Self = Self {
        min_x: 0,
        min_y: 0,
        min_z: 0,
        max_x: 0,
        max_y: 0,
        max_z: 0,
        index: u32::MAX,
    };

    /// Whether this child is empty (no subtree / no primitive).
    #[must_use]
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.index == u32::MAX
    }

    /// Whether this child references a primitive (leaf) vs a sub-node.
    #[must_use]
    #[inline(always)]
    pub fn is_leaf(&self) -> bool {
        self.index & 0x8000_0000 != 0
    }

    /// Primitive index (valid when `is_leaf()`).
    #[must_use]
    #[inline(always)]
    pub fn prim_index(&self) -> u32 {
        self.index & 0x7FFF_FFFF
    }

    /// Node index (valid when `!is_leaf()`).
    #[must_use]
    #[inline(always)]
    pub fn node_index(&self) -> u32 {
        self.index & 0x7FFF_FFFF
    }

    /// Make a leaf child pointing to primitive `prim`.
    #[must_use]
    #[inline(always)]
    pub fn leaf(prim: u32) -> Self {
        Self {
            min_x: 0,
            min_y: 0,
            min_z: 0,
            max_x: 0,
            max_y: 0,
            max_z: 0,
            index: 0x8000_0000 | (prim & 0x7FFF_FFFF),
        }
    }

    /// Make an internal child pointing to node `node`.
    #[must_use]
    #[inline(always)]
    pub fn internal(node: u32) -> Self {
        Self {
            min_x: 0,
            min_y: 0,
            min_z: 0,
            max_x: 0,
            max_y: 0,
            max_z: 0,
            index: node & 0x7FFF_FFFF,
        }
    }
}

impl QbvhNode {
    /// All-empty node.
    pub const EMPTY: Self = Self {
        children: [QbvhChild::EMPTY; 4],
    };

    /// Dequantize child `i`'s AABB using scene bounds `scene_min`/`scene_max`
    /// and 16-bit fixed-point scale.
    #[must_use]
    #[inline(always)]
    pub fn child_aabb(&self, i: usize, scene_min: Vec3A, scene_max: Vec3A) -> AABB {
        debug_assert!(i < 4);
        let c = &self.children[i];
        let scale = scene_max - scene_min;
        let to_f = |v: u16| f32::from(v) / 65_535.0;
        AABB::new(
            Vec3A::new(
                scene_min.x + to_f(c.min_x) * scale.x,
                scene_min.y + to_f(c.min_y) * scale.y,
                scene_min.z + to_f(c.min_z) * scale.z,
            ),
            Vec3A::new(
                scene_min.x + to_f(c.max_x) * scale.x,
                scene_min.y + to_f(c.max_y) * scale.y,
                scene_min.z + to_f(c.max_z) * scale.z,
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_layout_is_16_bytes() {
        assert_eq!(core::mem::size_of::<QbvhChild>(), 16);
    }

    #[test]
    fn node_layout_is_64_bytes() {
        assert_eq!(core::mem::size_of::<QbvhNode>(), 64);
        assert_eq!(core::mem::align_of::<QbvhNode>(), 64);
    }

    #[test]
    fn child_leaf_and_internal_flags() {
        let leaf = QbvhChild::leaf(42);
        assert!(leaf.is_leaf());
        assert!(!leaf.is_empty());
        assert_eq!(leaf.prim_index(), 42);

        let internal = QbvhChild::internal(7);
        assert!(!internal.is_leaf());
        assert_eq!(internal.node_index(), 7);

        assert!(QbvhChild::EMPTY.is_empty());
    }

    #[test]
    fn child_dequantize_roundtrip() {
        let scene_min = Vec3A::new(-10.0, -10.0, -10.0);
        let scene_max = Vec3A::new(10.0, 10.0, 10.0);
        let node = QbvhNode::EMPTY;
        // Build a child with known bounds manually.
        let mut child = QbvhChild::EMPTY;
        child.min_x = 0;
        child.min_y = 0;
        child.min_z = 0;
        child.max_x = 65535;
        child.max_y = 65535;
        child.max_z = 65535;
        let mut node = QbvhNode::EMPTY;
        node.children[0] = child;

        let aabb = node.child_aabb(0, scene_min, scene_max);
        assert!((aabb.min - scene_min).length() < f32::EPSILON);
        assert!((aabb.max - scene_max).length() < f32::EPSILON);
    }
}
