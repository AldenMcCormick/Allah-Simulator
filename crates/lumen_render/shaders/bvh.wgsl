// GPU SAH BVH Traversal & Moller-Trumbore Ray-Triangle Intersection (32-byte nodes, 64-byte tris).
// Mirrors `lumen_math::bvh` 1:1. Runs in standard WebGPU compute shaders on any compute-capable GPU!

struct GpuBvhNode {
    aabb_min: vec3<f32>,
    left_or_first: u32,
    aabb_max: vec3<f32>,
    tri_count: u32,
};

struct GpuTriangle {
    v0: vec3<f32>,
    material_index: u32,
    edge1: vec3<f32>,
    _pad0: u32,
    edge2: vec3<f32>,
    _pad1: u32,
    normal: vec3<f32>,
    _pad2: u32,
};

struct BvhRayHit {
    hit: bool,
    t: f32,
    material_index: u32,
    normal: vec3<f32>,
    position: vec3<f32>,
};

fn safe_inv_dir(dir: vec3<f32>) -> vec3<f32> {
    let eps = 1e-8;
    return vec3<f32>(
        select(1.0 / dir.x, 1e8 * select(-1.0, 1.0, dir.x >= 0.0), abs(dir.x) < eps),
        select(1.0 / dir.y, 1e8 * select(-1.0, 1.0, dir.y >= 0.0), abs(dir.y) < eps),
        select(1.0 / dir.z, 1e8 * select(-1.0, 1.0, dir.z >= 0.0), abs(dir.z) < eps),
    );
}

fn intersect_aabb_slab(origin: vec3<f32>, inv_dir: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
    let t0 = (bmin - origin) * inv_dir;
    let t1 = (bmax - origin) * inv_dir;
    let tsmaller = min(t0, t1);
    let tbigger = max(t0, t1);
    let t_enter = max(max(tsmaller.x, tsmaller.y), max(tsmaller.z, t_min));
    let t_exit = min(min(tbigger.x, tbigger.y), min(tbigger.z, t_max));
    return select(1e30, t_enter, t_exit >= t_enter);
}

fn intersect_triangle_mt(origin: vec3<f32>, dir: vec3<f32>, tri: GpuTriangle, t_min: f32, t_max: f32) -> f32 {
    let h = cross(dir, tri.edge2);
    let a = dot(tri.edge1, h);
    if (abs(a) < 1e-7) {
        return 1e30;
    }
    let f = 1.0 / a;
    let s = origin - tri.v0;
    let u = f * dot(s, h);
    if (u < 0.0 || u > 1.0) {
        return 1e30;
    }
    let q = cross(s, tri.edge1);
    let v = f * dot(dir, q);
    if (v < 0.0 || (u + v) > 1.0) {
        return 1e30;
    }
    let t = f * dot(tri.edge2, q);
    return select(1e30, t, t >= t_min && t <= t_max);
}
