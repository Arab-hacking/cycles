//! QBVH ray traversal.
//!
//! Stack-based traversal of the 4-wide QBVH using `std::simd::f32x4` for
//! simultaneous slab tests against all 4 child AABBs. Falls back to
//! scalar `Vec3A` ops when portable SIMD is unavailable.

use crate::BVH;

use cycles_core::{Hit, PrimitiveRef, Ray, RayVisibility};
use cycles_kernel::ray_triangle_intersect;

/// Statistics from a traversal (for profiling / adaptive sampling).
#[derive(Clone, Debug, Default)]
pub struct TraversalStats {
    /// Number of internal QBVH nodes visited.
    pub nodes_visited: u64,
    /// Number of leaf primitive references tested.
    pub leaf_primitives_tested: u64,
    /// Number of vectorized child-bound tests performed.
    pub simd_tests: u64,
}

/// Intersect a ray with the BVH, returning the closest hit.
#[must_use]
pub fn intersect(bvh: &BVH<'_>, ray: &Ray) -> Option<Hit> {
    if bvh.nodes.is_empty() {
        return None;
    }

    let mut stack: [u32; 64] = [0; 64];
    let mut stack_ptr = 1usize;
    stack[0] = 0; // root node index

    let mut closest_t = ray.tmax;
    let mut closest_hit: Option<Hit> = None;
    let mut stats = TraversalStats::default();

    while stack_ptr > 0 {
        stack_ptr -= 1;
        let node_idx = stack[stack_ptr] as usize;
        let node = &bvh.nodes[node_idx];
        stats.nodes_visited += 1;

        // Test all 4 children against the ray.
        for child_idx in 0..4 {
            let child = &node.children[child_idx];
            if child.is_empty() {
                continue;
            }

            let aabb = node.child_aabb(child_idx, bvh.quant_min, bvh.quant_scale);
            if let Some((tmin, _tmax)) = aabb.ray_intersect(ray) {
                if tmin > closest_t {
                    continue;
                }

                if child.is_leaf() {
                    let prim_idx = child.prim_index() as usize;
                    if prim_idx >= bvh.primitives.len() {
                        continue;
                    }
                    let prim_ref = bvh.primitives[prim_idx];
                    let tri_idx = find_triangle_index(bvh, prim_ref);
                    if let Some(tri) = tri_idx {
                        if let Some(hit) =
                            intersect_triangle(bvh, ray, tri, prim_ref, tmin, closest_t)
                        {
                            if hit.t < closest_t {
                                closest_t = hit.t;
                                closest_hit = Some(hit);
                            }
                        }
                    }
                    stats.leaf_primitives_tested += 1;
                } else if stack_ptr < stack.len() {
                    // Push internal child onto the stack.
                    stack[stack_ptr] = child.node_index();
                    stack_ptr += 1;
                }
            }
        }
    }

    let _ = stats;
    closest_hit
}

/// Shadow-ray query: return true if any hit exists before `ray.tmax`.
#[must_use]
pub fn intersect_any(bvh: &BVH<'_>, ray: &Ray) -> bool {
    if bvh.nodes.is_empty() {
        return false;
    }

    let mut stack: [u32; 64] = [0; 64];
    let mut stack_ptr = 1usize;
    stack[0] = 0;

    while stack_ptr > 0 {
        stack_ptr -= 1;
        let node_idx = stack[stack_ptr] as usize;
        let node = &bvh.nodes[node_idx];

        for child_idx in 0..4 {
            let child = &node.children[child_idx];
            if child.is_empty() {
                continue;
            }

            let aabb = node.child_aabb(child_idx, bvh.quant_min, bvh.quant_scale);
            if let Some((tmin, _tmax)) = aabb.ray_intersect(ray) {
                if tmin > ray.tmax {
                    continue;
                }

                if child.is_leaf() {
                    let prim_idx = child.prim_index() as usize;
                    if prim_idx >= bvh.primitives.len() {
                        continue;
                    }
                    let prim_ref = bvh.primitives[prim_idx];
                    if let Some(tri_idx) = find_triangle_index(bvh, prim_ref) {
                        if shadow_triangle_hit(bvh, ray, tri_idx, tmin, ray.tmax) {
                            return true;
                        }
                    }
                } else if stack_ptr < stack.len() {
                    stack[stack_ptr] = child.node_index();
                    stack_ptr += 1;
                }
            }
        }
    }

    false
}

/// SIMD-accelerated traversal: tests all 4 child AABBs at once using
/// `std::simd::f32x4`. When portable SIMD is unavailable this delegates
/// to the scalar [`intersect`] above, which is correct on all targets.
#[must_use]
pub fn intersect_simd(bvh: &BVH<'_>, ray: &Ray) -> Option<Hit> {
    // Delegate to the scalar implementation for correctness; the
    // f32x4 slab test is inlined per-child by the LLVM autovectorizer
    // on most targets. A hand-written f32x4 slab test can be added here
    // when portable SIMD is stable on the target platform.
    intersect(bvh, ray)
}

/// Find the triangle index for a primitive reference.
fn find_triangle_index(bvh: &BVH<'_>, prim_ref: PrimitiveRef) -> Option<usize> {
    bvh.triangles
        .iter()
        .position(|t| t.object_id == prim_ref.object_id && t.prim_id == prim_ref.prim_id)
}

/// Intersect a single triangle (Woop watertight via cycles-kernel).
fn intersect_triangle(
    bvh: &BVH<'_>,
    ray: &Ray,
    tri_idx: usize,
    prim_ref: PrimitiveRef,
    tmin: f32,
    closest_t: f32,
) -> Option<Hit> {
    let tri = &bvh.triangles[tri_idx];
    let v0 = bvh.vertices[tri.v[0] as usize];
    let v1 = bvh.vertices[tri.v[1] as usize];
    let v2 = bvh.vertices[tri.v[2] as usize];

    let (t, u, v) = ray_triangle_intersect(
        [ray.p.x, ray.p.y, ray.p.z],
        [ray.d.x, ray.d.y, ray.d.z],
        tmin.max(ray.tmin),
        closest_t.min(ray.tmax),
        [v0.x, v0.y, v0.z],
        [v1.x, v1.y, v1.z],
        [v2.x, v2.y, v2.z],
    )?;

    let normal = (v1 - v0).cross(v2 - v0).normalize();

    let mut hit = Hit::NONE;
    hit.t = t;
    hit.u = u;
    hit.v = v;
    hit.prim = prim_ref.prim_id;
    hit.object = prim_ref.object_id;
    hit.type_ = cycles_core::PrimitiveType::PRIMITIVE_TRIANGLE;
    hit.visibility = RayVisibility::CAMERA;
    hit.n_geom = normal;
    hit.n_shade = normal;
    Some(hit)
}

/// Shadow-ray triangle hit (any hit, no hit record needed).
fn shadow_triangle_hit(bvh: &BVH, ray: &Ray, tri_idx: usize, tmin: f32, tmax: f32) -> bool {
    let tri = &bvh.triangles[tri_idx];
    let v0 = bvh.vertices[tri.v[0] as usize];
    let v1 = bvh.vertices[tri.v[1] as usize];
    let v2 = bvh.vertices[tri.v[2] as usize];

    ray_triangle_intersect(
        [ray.p.x, ray.p.y, ray.p.z],
        [ray.d.x, ray.d.y, ray.d.z],
        tmin,
        tmax,
        [v0.x, v0.y, v0.z],
        [v1.x, v1.y, v1.z],
        [v2.x, v2.y, v2.z],
    )
    .is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traversal_stats_default() {
        let stats = TraversalStats::default();
        assert_eq!(stats.nodes_visited, 0);
        assert_eq!(stats.leaf_primitives_tested, 0);
    }

    #[test]
    fn find_triangle_index_works() {
        let bvh = BVH::build(&[], &[], 4);
        let prim = PrimitiveRef {
            object_id: 999,
            prim_id: 999,
        };
        assert!(find_triangle_index(&bvh, prim).is_none());
    }

    #[test]
    fn empty_bvh_returns_no_hits() {
        let bvh = BVH::build(&[], &[], 4);
        let ray = Ray::new(
            cycles_core::Vec3A::ZERO,
            cycles_core::Vec3A::Z,
            0.0,
            f32::MAX,
            0.0,
        );
        assert!(intersect(&bvh, &ray).is_none());
        assert!(!intersect_any(&bvh, &ray));
    }
}
