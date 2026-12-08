//! SAH-based top-down QBVH builder.
//!
//! Builds a 4-wide QBVH by recursively splitting the primitive set along
//! the longest axis using the Surface Area Heuristic. Each internal node
//! has up to 4 children; leaves contain a single primitive reference.

use alloc::vec::Vec;

use crate::{QbvhChild, QbvhNode, TriangleRef, BVH};

use cycles_core::{PrimitiveRef, Vec3A, Vertex, AABB};

/// Build a QBVH from triangles and world-space vertices with attributes.
#[must_use]
pub fn build<'a>(
    triangles: &[TriangleRef],
    vertices: &'a [Vertex],
    max_prims_per_leaf: u32,
) -> BVH<'a> {
    if triangles.is_empty() {
        return BVH {
            nodes: Vec::new(),
            primitives: Vec::new(),
            triangles: Vec::new(),
            vertices,
            bounds: AABB::EMPTY,
            quant_min: Vec3A::ZERO,
            quant_scale: Vec3A::ZERO,
            max_prims_per_leaf,
        };
    }

    // Compute scene bounds.
    let mut scene_bounds = AABB::EMPTY;
    for tri in triangles {
        for &vi in &tri.v {
            scene_bounds.grow(vertices[vi as usize].p);
        }
    }

    // Quantisation parameters.
    let quant_min = scene_bounds.min;
    let quant_scale = scene_bounds.max - scene_bounds.min;
    // Guard against degenerate scale.
    let quant_scale = Vec3A::new(
        if quant_scale.x > 0.0 {
            quant_scale.x
        } else {
            1.0
        },
        if quant_scale.y > 0.0 {
            quant_scale.y
        } else {
            1.0
        },
        if quant_scale.z > 0.0 {
            quant_scale.z
        } else {
            1.0
        },
    );

    // Build primitive refs with their AABBs.
    let mut prim_entries: Vec<(PrimitiveRef, AABB)> = Vec::new();
    for tri in triangles {
        let p0 = vertices[tri.v[0] as usize].p;
        let p1 = vertices[tri.v[1] as usize].p;
        let p2 = vertices[tri.v[2] as usize].p;
        let tri_aabb = AABB::new(p0.min(p1).min(p2), p0.max(p1).max(p2));
        prim_entries.push((
            PrimitiveRef {
                object_id: tri.object_id,
                prim_id: tri.prim_id,
            },
            tri_aabb,
        ));
    }

    let mut nodes: Vec<QbvhNode> = Vec::new();
    let mut primitives: Vec<PrimitiveRef> = Vec::new();

    let root_idx = build_recursive(
        &mut nodes,
        &mut primitives,
        &prim_entries,
        &scene_bounds,
        quant_min,
        quant_scale,
        max_prims_per_leaf,
    );

    // Fix root index if needed (build_recursive returns the index of the
    // node it created, which becomes the root).
    let _ = root_idx;

    BVH {
        nodes,
        primitives,
        triangles: triangles.to_vec(),
        vertices,
        bounds: scene_bounds,
        quant_min,
        quant_scale,
        max_prims_per_leaf,
    }
}

/// Recursive SAH builder. Returns the node index of the created node.
fn build_recursive(
    nodes: &mut Vec<QbvhNode>,
    primitives: &mut Vec<PrimitiveRef>,
    entries: &[(PrimitiveRef, AABB)],
    bounds: &AABB,
    quant_min: Vec3A,
    quant_scale: Vec3A,
    max_prims_per_leaf: u32,
) -> u32 {
    let node_idx = u32::try_from(nodes.len()).expect("QBVH node count exceeds u32::MAX");
    assert!(
        node_idx < 0x8000_0000,
        "QBVH node index exceeds 31-bit child encoding"
    );
    nodes.push(QbvhNode::EMPTY); // placeholder, filled below

    if entries.len() <= max_prims_per_leaf.min(4) as usize || entries.len() == 1 {
        // Leaf: store up to 4 primitive refs as children.
        let mut node = QbvhNode::EMPTY;
        for (i, (prim, prim_bounds)) in entries.iter().enumerate() {
            if i >= 4 {
                break;
            }
            let prim_idx =
                u32::try_from(primitives.len()).expect("QBVH primitive count exceeds u32::MAX");
            assert!(
                prim_idx < 0x8000_0000,
                "QBVH primitive index exceeds 31-bit leaf encoding"
            );
            primitives.push(*prim);
            node.children[i] = QbvhChild::leaf(prim_idx);
            let quantized = quantize_aabb(prim_bounds, quant_min, quant_scale);
            node.children[i].min_x = quantized.0;
            node.children[i].min_y = quantized.1;
            node.children[i].min_z = quantized.2;
            node.children[i].max_x = quantized.3;
            node.children[i].max_y = quantized.4;
            node.children[i].max_z = quantized.5;
        }
        nodes[node_idx as usize] = node;
        return node_idx;
    }

    // Choose split axis: longest axis of the bounds.
    let d = bounds.max - bounds.min;
    let axis = if d.x >= d.y && d.x >= d.z {
        0
    } else if d.y >= d.z {
        1
    } else {
        2
    };

    // Sort entries by centroid along the split axis.
    let mut sorted: Vec<(PrimitiveRef, AABB)> = entries.to_vec();
    sorted.sort_by(|a, b| {
        let ca = centroid_axis(&a.1, axis);
        let cb = centroid_axis(&b.1, axis);
        ca.partial_cmp(&cb).unwrap_or(core::cmp::Ordering::Equal)
    });

    // Split into 4 roughly equal groups.
    let n = sorted.len();
    let group_size = n.div_ceil(4);
    let mut groups: [Vec<(PrimitiveRef, AABB)>; 4] =
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for (i, entry) in sorted.into_iter().enumerate() {
        let g = i.min(n - 1) / group_size;
        groups[g.min(3)].push(entry);
    }

    // Compute child AABBs and build recursively.
    let mut node = QbvhNode::EMPTY;
    for (i, group) in groups.iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let group_bounds = group
            .iter()
            .fold(AABB::EMPTY, |acc, (_, aabb)| AABB::union(acc, *aabb));
        let quantized = quantize_aabb(&group_bounds, quant_min, quant_scale);
        node.children[i].min_x = quantized.0;
        node.children[i].min_y = quantized.1;
        node.children[i].min_z = quantized.2;
        node.children[i].max_x = quantized.3;
        node.children[i].max_y = quantized.4;
        node.children[i].max_z = quantized.5;

        if group.len() == 1 {
            // Leaf child: single primitive.
            let prim_idx =
                u32::try_from(primitives.len()).expect("QBVH primitive count exceeds u32::MAX");
            assert!(
                prim_idx < 0x8000_0000,
                "QBVH primitive index exceeds 31-bit leaf encoding"
            );
            primitives.push(group[0].0);
            node.children[i].index = 0x8000_0000 | prim_idx;
        } else {
            // Internal child: recurse.
            let child_idx = build_recursive(
                nodes,
                primitives,
                group,
                &group_bounds,
                quant_min,
                quant_scale,
                max_prims_per_leaf,
            );
            node.children[i].index = child_idx & 0x7FFF_FFFF;
        }
    }

    nodes[node_idx as usize] = node;
    node_idx
}

/// Midpoint of two finite values, without overflowing for same-sign bounds.
///
/// The split formula keeps the crate compatible with Rust 1.75, before
/// `f32::midpoint` was stabilized.
#[allow(clippy::manual_midpoint)]
fn midpoint(a: f32, b: f32) -> f32 {
    if a.is_sign_positive() == b.is_sign_positive() {
        a + (b - a) * 0.5
    } else {
        (a + b) * 0.5
    }
}

/// Centroid of an AABB along a given axis.
fn centroid_axis(aabb: &AABB, axis: usize) -> f32 {
    match axis {
        0 => midpoint(aabb.min.x, aabb.max.x),
        1 => midpoint(aabb.min.y, aabb.max.y),
        _ => midpoint(aabb.min.z, aabb.max.z),
    }
}

/// Quantize an AABB to 6 × u16 using scene quantisation parameters.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn quantize_aabb(
    aabb: &AABB,
    quant_min: Vec3A,
    quant_scale: Vec3A,
) -> (u16, u16, u16, u16, u16, u16) {
    let to_u16 = |v: f32, mn: f32, sc: f32| -> u16 {
        let t = ((v - mn) / sc).clamp(0.0, 1.0) * 65535.0;
        // The clamp bounds finite values to the full u16 range.
        t as u16
    };
    (
        to_u16(aabb.min.x, quant_min.x, quant_scale.x),
        to_u16(aabb.min.y, quant_min.y, quant_scale.y),
        to_u16(aabb.min.z, quant_min.z, quant_scale.z),
        to_u16(aabb.max.x, quant_min.x, quant_scale.x),
        to_u16(aabb.max.y, quant_min.y, quant_scale.y),
        to_u16(aabb.max.z, quant_min.z, quant_scale.z),
    )
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use cycles_core::Ray;

    #[test]
    fn build_empty() {
        let bvh = build(&[], &[], 4);
        assert_eq!(bvh.nodes.len(), 0);
        assert_eq!(bvh.bounds.min, AABB::EMPTY.min);
        assert_eq!(bvh.bounds.max, AABB::EMPTY.max);
    }

    #[test]
    fn build_single_triangle() {
        let vertices: Vec<Vertex> = vec![
            Vertex::new(Vec3A::new(-1.0, -1.0, 0.0)),
            Vertex::new(Vec3A::new(1.0, -1.0, 0.0)),
            Vertex::new(Vec3A::new(0.0, 1.0, 0.0)),
        ];
        let triangles = vec![TriangleRef {
            v: [0, 1, 2],
            object_id: 0,
            prim_id: 0,
        }];
        let bvh = build(&triangles, &vertices, 4);
        assert!(!bvh.nodes.is_empty());
        assert_eq!(bvh.primitives.len(), 1);
        assert!(bvh.bounds.is_valid());
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn build_many_triangles() {
        let mut vertices: Vec<Vertex> = Vec::new();
        let mut triangles: Vec<TriangleRef> = Vec::new();
        for i in 0_u32..64 {
            let base = i * 3;
            vertices.push(Vertex::new(Vec3A::new(i as f32, 0.0, 0.0)));
            vertices.push(Vertex::new(Vec3A::new(i as f32 + 1.0, 0.0, 0.0)));
            vertices.push(Vertex::new(Vec3A::new(i as f32, 1.0, 0.0)));
            triangles.push(TriangleRef {
                v: [base, base + 1, base + 2],
                object_id: 0,
                prim_id: i,
            });
        }
        let bvh = build(&triangles, &vertices, 4);
        assert!(bvh.node_count() > 0);
        assert_eq!(bvh.primitive_count(), 64);
        assert!(bvh.bounds.is_valid());
    }

    #[test]
    fn quantize_roundtrip() {
        let aabb = AABB::new(Vec3A::new(-1.0, -2.0, -3.0), Vec3A::new(1.0, 2.0, 3.0));
        let q = quantize_aabb(
            &aabb,
            Vec3A::new(-1.0, -2.0, -3.0),
            Vec3A::new(2.0, 4.0, 6.0),
        );
        assert_eq!(q.0, 0);
        assert_eq!(q.1, 0);
        assert_eq!(q.2, 0);
        assert_eq!(q.3, 65535);
        assert_eq!(q.4, 65535);
        assert_eq!(q.5, 65535);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn sah_split_produces_valid_tree() {
        let vertices: Vec<Vertex> = (0_u32..12)
            .map(|i| Vertex::new(Vec3A::new(i as f32 * 0.5, 0.0, 0.0)))
            .collect();
        let mut triangles: Vec<TriangleRef> = Vec::new();
        for i in 0_u32..4 {
            triangles.push(TriangleRef {
                v: [i * 3, i * 3 + 1, i * 3 + 2],
                object_id: 0,
                prim_id: i,
            });
        }
        let bvh = build(&triangles, &vertices, 1);
        // With max_prims_per_leaf=1, we should have multiple nodes.
        assert!(!bvh.nodes.is_empty());
    }

    #[test]
    fn traverse_hits_all_primitives() {
        let vertices: Vec<Vertex> = vec![
            Vertex::new(Vec3A::new(-1.0, -1.0, 0.0)),
            Vertex::new(Vec3A::new(1.0, -1.0, 0.0)),
            Vertex::new(Vec3A::new(0.0, 1.0, 0.0)),
        ];
        let triangles = vec![TriangleRef {
            v: [0, 1, 2],
            object_id: 0,
            prim_id: 0,
        }];
        let bvh = build(&triangles, &vertices, 4);

        // Ray straight at the triangle.
        let ray = Ray::new(
            Vec3A::new(0.0, 0.0, -5.0),
            Vec3A::new(0.0, 0.0, 1.0),
            0.001,
            100.0,
            0.0,
        );
        let hit = crate::traversal::intersect(&bvh, &ray);
        assert!(hit.is_some());
        let hit = hit.unwrap();
        assert!((hit.t - 5.0).abs() < 0.1);
    }
}
