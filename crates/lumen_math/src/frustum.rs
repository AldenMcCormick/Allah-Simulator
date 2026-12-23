use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};

/// Axis-Aligned Bounding Box in world or local space.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct Aabb {
    pub min: [f32; 3],
    pub _pad0: f32,
    pub max: [f32; 3],
    pub _pad1: f32,
}

impl Default for Aabb {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: [f32::INFINITY; 3],
        _pad0: 0.0,
        max: [f32::NEG_INFINITY; 3],
        _pad1: 0.0,
    };

    #[inline]
    pub fn from_min_max(min: Vec3, max: Vec3) -> Self {
        Self {
            min: min.to_array(),
            _pad0: 0.0,
            max: max.to_array(),
            _pad1: 0.0,
        }
    }

    #[inline]
    pub fn min_vec(&self) -> Vec3 {
        Vec3::from_array(self.min)
    }

    #[inline]
    pub fn max_vec(&self) -> Vec3 {
        Vec3::from_array(self.max)
    }

    #[inline]
    pub fn expand_point(&mut self, p: Vec3) {
        let mn = self.min_vec().min(p);
        let mx = self.max_vec().max(p);
        self.min = mn.to_array();
        self.max = mx.to_array();
    }

    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        Self::from_min_max(
            self.min_vec().min(other.min_vec()),
            self.max_vec().max(other.max_vec()),
        )
    }

    #[inline]
    pub fn center(&self) -> Vec3 {
        0.5 * (self.min_vec() + self.max_vec())
    }

    #[inline]
    pub fn extents(&self) -> Vec3 {
        (self.max_vec() - self.min_vec()).max(Vec3::ZERO)
    }

    #[inline]
    pub fn half_extents(&self) -> Vec3 {
        0.5 * self.extents()
    }

    #[inline]
    pub fn surface_area(&self) -> f32 {
        let e = self.extents();
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }

    /// Transforms an AABB by an arbitrary affine/linear matrix using Arvo's tight method.
    pub fn transform(&self, m: Mat4) -> Self {
        let c = self.center();
        let h = self.half_extents();
        let new_c = m.transform_point3(c);
        let col0 = m.x_axis.truncate().abs();
        let col1 = m.y_axis.truncate().abs();
        let col2 = m.z_axis.truncate().abs();
        let new_h = col0 * h.x + col1 * h.y + col2 * h.z;
        Self::from_min_max(new_c - new_h, new_c + new_h)
    }

    #[inline]
    pub fn bounding_sphere(&self) -> BoundingSphere {
        let c = self.center();
        let r = self.half_extents().length();
        BoundingSphere::new(c, r)
    }
}

/// Bounding sphere packed into a single `vec4<f32>` (`xyz` = center, `w` = radius).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Pod, Zeroable)]
pub struct BoundingSphere {
    pub center_radius: [f32; 4],
}

impl BoundingSphere {
    #[inline]
    pub fn new(center: Vec3, radius: f32) -> Self {
        Self {
            center_radius: [center.x, center.y, center.z, radius],
        }
    }

    #[inline]
    pub fn center(&self) -> Vec3 {
        Vec3::new(
            self.center_radius[0],
            self.center_radius[1],
            self.center_radius[2],
        )
    }

    #[inline]
    pub fn radius(&self) -> f32 {
        self.center_radius[3]
    }
}

/// Plane `dot(normal, p) + d >= 0` defines the inside half-space.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Plane {
    pub normal_d: [f32; 4],
}

impl Plane {
    #[inline]
    pub fn from_vec4_normalized(v: Vec4) -> Self {
        let len = v.truncate().length();
        let inv = if len > 1e-8 { 1.0 / len } else { 1.0 };
        Self {
            normal_d: [v.x * inv, v.y * inv, v.z * inv, v.w * inv],
        }
    }

    #[inline]
    pub fn distance_to_point(&self, p: Vec3) -> f32 {
        self.normal_d[0] * p.x
            + self.normal_d[1] * p.y
            + self.normal_d[2] * p.z
            + self.normal_d[3]
    }

    #[inline]
    pub fn normal(&self) -> Vec3 {
        Vec3::new(self.normal_d[0], self.normal_d[1], self.normal_d[2])
    }
}

/// Six frustum planes extracted directly from a View-Projection matrix.
///
/// Order: `[Left, Right, Bottom, Top, Near, Far]`.
/// Compatible with Reversed-Z infinite far plane (the Far plane reduces to `z >= 0` -> `w >= 0`
/// and cleanly accepts all finite depths in front of the near plane).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Frustum {
    pub planes: [Plane; 6],
}

impl Frustum {
    /// Extracts planes from a Reversed-Z (`[0, 1]` WebGPU NDC, `near -> 1`, `far -> 0`) View-Projection matrix.
    pub fn from_view_proj_reversed_z(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);

        // In WebGPU clip space:
        // -w <= x <= w, -w <= y <= w, 0 <= z <= w
        // Reversed-Z: near plane is z <= w -> (w - z) >= 0; far plane is z >= 0.
        let left = Plane::from_vec4_normalized(r3 + r0);
        let right = Plane::from_vec4_normalized(r3 - r0);
        let bottom = Plane::from_vec4_normalized(r3 + r1);
        let top = Plane::from_vec4_normalized(r3 - r1);
        let near = Plane::from_vec4_normalized(r3 - r2);
        let far = Plane::from_vec4_normalized(r2);

        Self {
            planes: [left, right, bottom, top, near, far],
        }
    }

    #[inline]
    pub fn intersects_sphere(&self, sphere: BoundingSphere) -> bool {
        let c = sphere.center();
        let r = sphere.radius();
        // Test the 5 active planes (left, right, bottom, top, near). For infinite reversed-Z,
        // far plane is degenerate (0,0,0,near) which always evaluates >= 0 for valid points.
        for plane in &self.planes[..5] {
            if plane.distance_to_point(c) < -r {
                return false;
            }
        }
        true
    }

    #[inline]
    pub fn intersects_aabb(&self, aabb: &Aabb) -> bool {
        let c = aabb.center();
        let h = aabb.half_extents();
        for plane in &self.planes[..5] {
            let n = plane.normal();
            let projected_radius = n.abs().dot(h);
            if plane.distance_to_point(c) < -projected_radius {
                return false;
            }
        }
        true
    }
}

/// Projects a world-space AABB into `[0, 1]` screen UV bounds and closest Reversed-Z depth
/// for Hi-Z occlusion culling. Returns `None` if the box crosses the near plane (conservatively visible).
pub fn project_aabb_screen_bounds(aabb: &Aabb, view_proj: Mat4) -> Option<(Vec2, Vec2, f32)> {
    let mn = aabb.min_vec();
    let mx = aabb.max_vec();
    let mut uv_min = Vec2::splat(f32::INFINITY);
    let mut uv_max = Vec2::splat(f32::NEG_INFINITY);
    let mut max_z = 0.0f32; // Reversed-Z: larger Z = closer to camera!

    for xi in 0..2 {
        for yi in 0..2 {
            for zi in 0..2 {
                let p = Vec3::new(
                    if xi == 0 { mn.x } else { mx.x },
                    if yi == 0 { mn.y } else { mx.y },
                    if zi == 0 { mn.z } else { mx.z },
                );
                let clip = view_proj * p.extend(1.0);
                if clip.w <= 1e-4 {
                    return None; // Crosses camera plane: conservatively visible.
                }
                let ndc = clip.truncate() / clip.w;
                let uv = Vec2::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                uv_min = uv_min.min(uv);
                uv_max = uv_max.max(uv);
                max_z = max_z.max(ndc.z);
            }
        }
    }

    Some((
        uv_min.clamp(Vec2::ZERO, Vec2::ONE),
        uv_max.clamp(Vec2::ZERO, Vec2::ONE),
        max_z.clamp(0.0, 1.0),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{CameraProjection, look_at_rh};

    #[test]
    fn frustum_culling_accepts_inside_and_rejects_outside() {
        let view = look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let proj = CameraProjection::new(60f32.to_radians(), 16.0 / 9.0, 0.1)
            .perspective_infinite_reverse_rh();
        let frustum = Frustum::from_view_proj_reversed_z(proj * view);

        assert!(frustum.intersects_sphere(BoundingSphere::new(Vec3::ZERO, 1.0)));
        assert!(!frustum.intersects_sphere(BoundingSphere::new(Vec3::new(0.0, 0.0, 10.0), 1.0)));
        assert!(!frustum.intersects_sphere(BoundingSphere::new(Vec3::new(50.0, 0.0, 0.0), 1.0)));

        let box_inside = Aabb::from_min_max(Vec3::splat(-0.5), Vec3::splat(0.5));
        let box_outside = Aabb::from_min_max(Vec3::new(-40.0, -1.0, -1.0), Vec3::new(-35.0, 1.0, 1.0));
        assert!(frustum.intersects_aabb(&box_inside));
        assert!(!frustum.intersects_aabb(&box_outside));
    }
}
