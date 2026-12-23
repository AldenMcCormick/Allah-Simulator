use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::frustum::Aabb;

/// 32-byte cache-aligned GPU BVH node (fits 2 nodes per 64-byte GPU cache line!).
///
/// Layout matches `bvh.wgsl`:
/// - `aabb_min.xyz`, `left_or_first` (bitcast `u32`):
///   - If `tri_count > 0`: leaf node; `left_or_first` is the starting index in `triangles`.
///   - If `tri_count == 0`: internal node; `left_or_first` is the left child index,
///     and the right child is stored at `left_or_first + 1` (contiguous child pair!).
/// - `aabb_max.xyz`, `tri_count` (bitcast `u32`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuBvhNode {
    pub aabb_min: [f32; 3],
    pub left_or_first: u32,
    pub aabb_max: [f32; 3],
    pub tri_count: u32,
}

/// 64-byte GPU-aligned triangle optimized for Möller-Trumbore intersection + shading.
///
/// Pre-stores `v0`, `edge1 = v1 - v0`, `edge2 = v2 - v0`, smooth geometric/shading normal,
/// and `material_index` so compute raytracing needs ZERO extra vertex-buffer indirections!
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuTriangle {
    pub v0: [f32; 3],
    pub material_index: u32,
    pub edge1: [f32; 3],
    pub _pad0: u32,
    pub edge2: [f32; 3],
    pub _pad1: u32,
    pub normal: [f32; 3],
    pub _pad2: u32,
}

impl GpuTriangle {
    pub fn from_vertices(v0: Vec3, v1: Vec3, v2: Vec3, normal: Vec3, material_index: u32) -> Self {
        let edge1 = v1 - v0;
        let edge2 = v2 - v0;
        let n = if normal.length_squared() > 1e-8 {
            normal.normalize()
        } else {
            edge1.cross(edge2).normalize_or_zero()
        };
        Self {
            v0: v0.to_array(),
            material_index,
            edge1: edge1.to_array(),
            _pad0: 0,
            edge2: edge2.to_array(),
            _pad1: 0,
            normal: n.to_array(),
            _pad2: 0,
        }
    }

    #[inline]
    pub fn aabb(&self) -> Aabb {
        let v0 = Vec3::from_array(self.v0);
        let v1 = v0 + Vec3::from_array(self.edge1);
        let v2 = v0 + Vec3::from_array(self.edge2);
        let mn = v0.min(v1).min(v2);
        let mx = v0.max(v1).max(v2);
        Aabb::from_min_max(mn, mx)
    }

    #[inline]
    pub fn centroid(&self) -> Vec3 {
        let v0 = Vec3::from_array(self.v0);
        v0 + (Vec3::from_array(self.edge1) + Vec3::from_array(self.edge2)) * (1.0 / 3.0)
    }
}

/// Ray for CPU verification & physics/picking queries.
#[derive(Debug, Clone, Copy)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
    pub t_min: f32,
    pub t_max: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct RayHit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub tri_index: u32,
    pub material_index: u32,
    pub normal: Vec3,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BvhBuildStats {
    pub node_count: usize,
    pub leaf_count: usize,
    pub triangle_count: usize,
    pub max_depth: usize,
}

/// Flattened, cache-friendly SAH BVH ready for direct `wgpu::Buffer` upload.
#[derive(Debug, Clone)]
pub struct GpuBvh {
    pub nodes: Vec<GpuBvhNode>,
    pub triangles: Vec<GpuTriangle>,
    pub stats: BvhBuildStats,
}

impl GpuBvh {
    pub fn empty() -> Self {
        Self {
            nodes: vec![GpuBvhNode {
                aabb_min: [0.0; 3],
                left_or_first: 0,
                aabb_max: [0.0; 3],
                tri_count: 0,
            }],
            triangles: vec![GpuTriangle::from_vertices(
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::ZERO,
                Vec3::Y,
                0,
            )],
            stats: BvhBuildStats::default(),
        }
    }

    /// Reference iterative front-to-back ordered traversal (mirrors `bvh.wgsl` 1:1).
    pub fn trace_closest(&self, ray: Ray) -> Option<RayHit> {
        if self.nodes.is_empty() || self.stats.triangle_count == 0 {
            return None;
        }
        let inv_dir = Vec3::new(
            if ray.direction.x.abs() > 1e-12 {
                1.0 / ray.direction.x
            } else {
                1e12_f32.copysign(ray.direction.x)
            },
            if ray.direction.y.abs() > 1e-12 {
                1.0 / ray.direction.y
            } else {
                1e12_f32.copysign(ray.direction.y)
            },
            if ray.direction.z.abs() > 1e-12 {
                1.0 / ray.direction.z
            } else {
                1e12_f32.copysign(ray.direction.z)
            },
        );

        let mut stack = [0u32; 64];
        let mut stack_ptr = 0usize;
        let mut current = 0u32;
        let mut best_t = ray.t_max;
        let mut best_hit: Option<RayHit> = None;

        // Test root AABB first
        if intersect_aabb(ray.origin, inv_dir, &self.nodes[0], ray.t_min, best_t).is_none() {
            return None;
        }

        loop {
            let node = &self.nodes[current as usize];
            if node.tri_count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.tri_count as usize;
                for idx in first..end {
                    let tri = &self.triangles[idx];
                    if let Some((t, u, v)) = intersect_triangle(ray.origin, ray.direction, tri, ray.t_min, best_t) {
                        best_t = t;
                        best_hit = Some(RayHit {
                            t,
                            u,
                            v,
                            tri_index: idx as u32,
                            material_index: tri.material_index,
                            normal: Vec3::from_array(tri.normal),
                        });
                    }
                }
                if stack_ptr == 0 {
                    break;
                }
                stack_ptr -= 1;
                current = stack[stack_ptr];
            } else {
                let left_idx = node.left_or_first;
                let right_idx = left_idx + 1;
                let hit_l = intersect_aabb(
                    ray.origin,
                    inv_dir,
                    &self.nodes[left_idx as usize],
                    ray.t_min,
                    best_t,
                );
                let hit_r = intersect_aabb(
                    ray.origin,
                    inv_dir,
                    &self.nodes[right_idx as usize],
                    ray.t_min,
                    best_t,
                );

                match (hit_l, hit_r) {
                    (Some(dl), Some(dr)) => {
                        let (near_idx, far_idx) = if dl <= dr {
                            (left_idx, right_idx)
                        } else {
                            (right_idx, left_idx)
                        };
                        if stack_ptr < stack.len() {
                            stack[stack_ptr] = far_idx;
                            stack_ptr += 1;
                        }
                        current = near_idx;
                    }
                    (Some(_), None) => current = left_idx,
                    (None, Some(_)) => current = right_idx,
                    (None, None) => {
                        if stack_ptr == 0 {
                            break;
                        }
                        stack_ptr -= 1;
                        current = stack[stack_ptr];
                    }
                }
            }
        }

        best_hit
    }

    /// Fast early-exit shadow/occlusion ray query.
    pub fn trace_any_hit(&self, ray: Ray) -> bool {
        if self.nodes.is_empty() || self.stats.triangle_count == 0 {
            return false;
        }
        let inv_dir = Vec3::new(
            if ray.direction.x.abs() > 1e-12 {
                1.0 / ray.direction.x
            } else {
                1e12_f32.copysign(ray.direction.x)
            },
            if ray.direction.y.abs() > 1e-12 {
                1.0 / ray.direction.y
            } else {
                1e12_f32.copysign(ray.direction.y)
            },
            if ray.direction.z.abs() > 1e-12 {
                1.0 / ray.direction.z
            } else {
                1e12_f32.copysign(ray.direction.z)
            },
        );
        if intersect_aabb(ray.origin, inv_dir, &self.nodes[0], ray.t_min, ray.t_max).is_none() {
            return false;
        }
        let mut stack = [0u32; 64];
        let mut stack_ptr = 0usize;
        let mut current = 0u32;

        loop {
            let node = &self.nodes[current as usize];
            if node.tri_count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.tri_count as usize;
                for idx in first..end {
                    if intersect_triangle(
                        ray.origin,
                        ray.direction,
                        &self.triangles[idx],
                        ray.t_min,
                        ray.t_max,
                    )
                    .is_some()
                    {
                        return true;
                    }
                }
                if stack_ptr == 0 {
                    break;
                }
                stack_ptr -= 1;
                current = stack[stack_ptr];
            } else {
                let left_idx = node.left_or_first;
                let right_idx = left_idx + 1;
                let hit_l = intersect_aabb(
                    ray.origin,
                    inv_dir,
                    &self.nodes[left_idx as usize],
                    ray.t_min,
                    ray.t_max,
                );
                let hit_r = intersect_aabb(
                    ray.origin,
                    inv_dir,
                    &self.nodes[right_idx as usize],
                    ray.t_min,
                    ray.t_max,
                );
                match (hit_l, hit_r) {
                    (Some(_), Some(_)) => {
                        if stack_ptr < stack.len() {
                            stack[stack_ptr] = right_idx;
                            stack_ptr += 1;
                        }
                        current = left_idx;
                    }
                    (Some(_), None) => current = left_idx,
                    (None, Some(_)) => current = right_idx,
                    (None, None) => {
                        if stack_ptr == 0 {
                            break;
                        }
                        stack_ptr -= 1;
                        current = stack[stack_ptr];
                    }
                }
            }
        }
        false
    }
}

#[inline]
fn intersect_aabb(origin: Vec3, inv_dir: Vec3, node: &GpuBvhNode, t_min: f32, t_max: f32) -> Option<f32> {
    let bmin = Vec3::from_array(node.aabb_min);
    let bmax = Vec3::from_array(node.aabb_max);
    let t0 = (bmin - origin) * inv_dir;
    let t1 = (bmax - origin) * inv_dir;
    let tsmaller = t0.min(t1);
    let tbigger = t0.max(t1);
    let t_enter = tsmaller.x.max(tsmaller.y).max(tsmaller.z).max(t_min);
    let t_exit = tbigger.x.min(tbigger.y).min(tbigger.z).min(t_max);
    if t_exit >= t_enter {
        Some(t_enter)
    } else {
        None
    }
}

#[inline]
pub fn intersect_triangle(
    origin: Vec3,
    direction: Vec3,
    tri: &GpuTriangle,
    t_min: f32,
    t_max: f32,
) -> Option<(f32, f32, f32)> {
    let v0 = Vec3::from_array(tri.v0);
    let e1 = Vec3::from_array(tri.edge1);
    let e2 = Vec3::from_array(tri.edge2);
    let h = direction.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-8 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * direction.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t >= t_min && t <= t_max {
        Some((t, u, v))
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct Bin {
    bounds: Aabb,
    count: u32,
}

impl Default for Bin {
    fn default() -> Self {
        Self {
            bounds: Aabb::EMPTY,
            count: 0,
        }
    }
}

/// High-quality 8-bin Surface Area Heuristic (SAH) BVH builder (Wald 2007).
///
/// Produces tightly packed contiguous child pairs (`left`, `left + 1`) so internal nodes only
/// store a single child index (keeping every `GpuBvhNode` to exactly 32 bytes!).
pub struct BvhBuilder;

impl BvhBuilder {
    const NUM_BINS: usize = 8;
    const MAX_LEAF_TRIS: usize = 4;

    pub fn build(mut triangles: Vec<GpuTriangle>) -> GpuBvh {
        if triangles.is_empty() {
            return GpuBvh::empty();
        }
        let tri_count = triangles.len();
        let mut centroids: Vec<Vec3> = triangles.iter().map(|t| t.centroid()).collect();
        let mut tri_aabbs: Vec<Aabb> = triangles.iter().map(|t| t.aabb()).collect();

        let mut nodes = Vec::with_capacity(tri_count * 2);
        nodes.push(GpuBvhNode {
            aabb_min: [0.0; 3],
            left_or_first: 0,
            aabb_max: [0.0; 3],
            tri_count: tri_count as u32,
        });

        let mut stats = BvhBuildStats {
            node_count: 1,
            leaf_count: 0,
            triangle_count: tri_count,
            max_depth: 0,
        };

        Self::update_bounds(0, &mut nodes, &tri_aabbs);
        Self::subdivide(
            0,
            0,
            &mut nodes,
            &mut triangles,
            &mut centroids,
            &mut tri_aabbs,
            &mut stats,
        );
        stats.node_count = nodes.len();

        GpuBvh {
            nodes,
            triangles,
            stats,
        }
    }

    fn update_bounds(node_idx: usize, nodes: &mut [GpuBvhNode], tri_aabbs: &[Aabb]) {
        let first = nodes[node_idx].left_or_first as usize;
        let count = nodes[node_idx].tri_count as usize;
        let mut bounds = Aabb::EMPTY;
        for aabb in &tri_aabbs[first..first + count] {
            bounds = bounds.union(aabb);
        }
        // Slight epsilon padding prevents flat axis-aligned quads from generating zero-thickness NaN slabs.
        let pad = Vec3::splat(1e-4);
        nodes[node_idx].aabb_min = (bounds.min_vec() - pad).to_array();
        nodes[node_idx].aabb_max = (bounds.max_vec() + pad).to_array();
    }

    fn subdivide(
        node_idx: usize,
        depth: usize,
        nodes: &mut Vec<GpuBvhNode>,
        triangles: &mut [GpuTriangle],
        centroids: &mut [Vec3],
        tri_aabbs: &mut [Aabb],
        stats: &mut BvhBuildStats,
    ) {
        stats.max_depth = stats.max_depth.max(depth);
        let first = nodes[node_idx].left_or_first as usize;
        let count = nodes[node_idx].tri_count as usize;

        if count <= Self::MAX_LEAF_TRIS || depth >= 48 {
            stats.leaf_count += 1;
            return;
        }

        // Compute centroid bounds for binning
        let mut c_bounds = Aabb::EMPTY;
        for c in &centroids[first..first + count] {
            c_bounds.expand_point(*c);
        }

        let parent_aabb = Aabb::from_min_max(
            Vec3::from_array(nodes[node_idx].aabb_min),
            Vec3::from_array(nodes[node_idx].aabb_max),
        );
        let parent_area = parent_aabb.surface_area().max(1e-6);
        let leaf_cost = count as f32;

        let mut best_axis = 0usize;
        let mut best_pos = 0.0f32;
        let mut best_cost = f32::INFINITY;

        for axis in 0..3 {
            let min_c = c_bounds.min[axis];
            let max_c = c_bounds.max[axis];
            let extent = max_c - min_c;
            if extent < 1e-6 {
                continue;
            }

            let mut bins = [Bin::default(); Self::NUM_BINS];
            let scale = (Self::NUM_BINS as f32) / extent;
            for idx in first..first + count {
                let c_val = centroids[idx][axis];
                let bin_idx = (((c_val - min_c) * scale) as usize).min(Self::NUM_BINS - 1);
                bins[bin_idx].count += 1;
                bins[bin_idx].bounds = bins[bin_idx].bounds.union(&tri_aabbs[idx]);
            }

            // Prefix/suffix sweep across NUM_BINS - 1 candidate split planes
            let mut left_areas = [0.0f32; Self::NUM_BINS - 1];
            let mut left_counts = [0u32; Self::NUM_BINS - 1];
            let mut right_areas = [0.0f32; Self::NUM_BINS - 1];
            let mut right_counts = [0u32; Self::NUM_BINS - 1];

            let mut left_box = Aabb::EMPTY;
            let mut left_sum = 0u32;
            let mut right_box = Aabb::EMPTY;
            let mut right_sum = 0u32;

            for i in 0..(Self::NUM_BINS - 1) {
                left_sum += bins[i].count;
                if bins[i].count > 0 {
                    left_box = left_box.union(&bins[i].bounds);
                }
                left_counts[i] = left_sum;
                left_areas[i] = if left_sum > 0 {
                    left_box.surface_area()
                } else {
                    0.0
                };

                let ri = Self::NUM_BINS - 1 - i;
                right_sum += bins[ri].count;
                if bins[ri].count > 0 {
                    right_box = right_box.union(&bins[ri].bounds);
                }
                right_counts[ri - 1] = right_sum;
                right_areas[ri - 1] = if right_sum > 0 {
                    right_box.surface_area()
                } else {
                    0.0
                };
            }

            let inv_scale = extent / (Self::NUM_BINS as f32);
            for i in 0..(Self::NUM_BINS - 1) {
                if left_counts[i] == 0 || right_counts[i] == 0 {
                    continue;
                }
                let cost = 0.5
                    + (left_counts[i] as f32 * left_areas[i]
                        + right_counts[i] as f32 * right_areas[i])
                        / parent_area;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_pos = min_c + (i as f32 + 1.0) * inv_scale;
                }
            }
        }

        if best_cost >= leaf_cost && count <= 16 {
            stats.leaf_count += 1;
            return;
        }

        // Partition primitives in-place
        let mut i = first;
        let mut j = first + count - 1;
        while i <= j {
            if centroids[i][best_axis] < best_pos {
                i += 1;
            } else {
                triangles.swap(i, j);
                centroids.swap(i, j);
                tri_aabbs.swap(i, j);
                if j == 0 {
                    break;
                }
                j -= 1;
            }
        }

        let mut left_count = i - first;
        if left_count == 0 || left_count == count {
            // Fallback: median split when centroids are degenerate
            left_count = count / 2;
        }
        let right_count = count - left_count;

        let left_child_idx = nodes.len();
        let right_child_idx = left_child_idx + 1;

        nodes.push(GpuBvhNode {
            aabb_min: [0.0; 3],
            left_or_first: first as u32,
            aabb_max: [0.0; 3],
            tri_count: left_count as u32,
        });
        nodes.push(GpuBvhNode {
            aabb_min: [0.0; 3],
            left_or_first: (first + left_count) as u32,
            aabb_max: [0.0; 3],
            tri_count: right_count as u32,
        });

        nodes[node_idx].left_or_first = left_child_idx as u32;
        nodes[node_idx].tri_count = 0;

        Self::update_bounds(left_child_idx, nodes, tri_aabbs);
        Self::update_bounds(right_child_idx, nodes, tri_aabbs);

        Self::subdivide(
            left_child_idx,
            depth + 1,
            nodes,
            triangles,
            centroids,
            tri_aabbs,
            stats,
        );
        Self::subdivide(
            right_child_idx,
            depth + 1,
            nodes,
            triangles,
            centroids,
            tri_aabbs,
            stats,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bvh_matches_brute_force_across_hundreds_of_rays() {
        // Build a deterministic grid of 3D triangles
        let mut tris = Vec::new();
        for ix in -3i32..=3 {
            for iy in -2i32..=2 {
                for iz in -3i32..=3 {
                    let base = Vec3::new(ix as f32 * 1.3, iy as f32 * 1.1, iz as f32 * 1.4);
                    tris.push(GpuTriangle::from_vertices(
                        base,
                        base + Vec3::new(0.8, 0.2, 0.1),
                        base + Vec3::new(0.1, 0.9, 0.4),
                        Vec3::ZERO,
                        (ix.abs() + iy.abs()) as u32,
                    ));
                }
            }
        }

        let bvh = BvhBuilder::build(tris.clone());
        assert!(bvh.stats.node_count > 1);
        assert!(bvh.stats.leaf_count > 1);

        // Shoot 400 rays from varied origins/directions and compare against brute force
        let mut hit_count = 0usize;
        for r_idx in 0..400u32 {
            let angle = (r_idx as f32) * 0.713;
            let elev = ((r_idx % 20) as f32 / 20.0) * 2.0 - 1.0;
            let origin = Vec3::new(angle.cos() * 9.0, elev * 4.0, angle.sin() * 9.0);
            let target = Vec3::new((angle * 1.7).sin() * 2.5, (angle * 0.9).cos() * 1.5, 0.0);
            let dir = (target - origin).normalize();
            let ray = Ray {
                origin,
                direction: dir,
                t_min: 1e-4,
                t_max: 100.0,
            };

            let bvh_hit = bvh.trace_closest(ray);
            let mut brute_t = f32::INFINITY;
            for tri in &tris {
                if let Some((t, _, _)) = intersect_triangle(ray.origin, ray.direction, tri, ray.t_min, brute_t.min(ray.t_max)) {
                    brute_t = t;
                }
            }

            if brute_t < f32::INFINITY {
                hit_count += 1;
                let bh = bvh_hit.expect("BVH missed triangle hit by brute force");
                assert!(
                    (bh.t - brute_t).abs() < 1e-4,
                    "BVH t={} != brute t={}",
                    bh.t,
                    brute_t
                );
                assert!(bvh.trace_any_hit(ray));
            } else {
                assert!(bvh_hit.is_none(), "BVH false-positive hit");
                assert!(!bvh.trace_any_hit(ray));
            }
        }
        assert!(hit_count > 150, "expected plenty of ray hits, got {hit_count}");
    }
}
