use glam::{Mat4, Vec2, Vec3, Vec4};

use crate::sampling::halton_2_3;

/// Right-handed look-to view matrix (camera looks along `dir`, `+Y` up, `-Z` forward in view space).
#[inline]
pub fn look_to_rh(eye: Vec3, dir: Vec3, up: Vec3) -> Mat4 {
    let f = dir.normalize_or_zero();
    let s = f.cross(up).normalize_or_zero();
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-eye.dot(s), -eye.dot(u), eye.dot(f), 1.0),
    )
}

/// Right-handed look-at view matrix.
#[inline]
pub fn look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
    look_to_rh(eye, center - eye, up)
}

/// Right-handed orthographic projection mapping view-space `[-near, -far]` to WebGPU NDC `[0, 1]`.
#[inline]
pub fn orthographic_rh(
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
    near: f32,
    far: f32,
) -> Mat4 {
    let rcp_w = 1.0 / (right - left);
    let rcp_h = 1.0 / (top - bottom);
    let rcp_d = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(2.0 * rcp_w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 * rcp_h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, rcp_d, 0.0),
        Vec4::new(
            -(right + left) * rcp_w,
            -(top + bottom) * rcp_h,
            near * rcp_d,
            1.0,
        ),
    )
}

/// Camera projection helper built around **Reversed-Z** (`[0, 1]` WebGPU NDC depth,
/// where near maps to `1.0` and infinity maps to `0.0`).
#[derive(Debug, Clone, Copy)]
pub struct CameraProjection {
    pub fov_y_radians: f32,
    pub aspect: f32,
    pub near: f32,
}

impl CameraProjection {
    pub fn new(fov_y_radians: f32, aspect: f32, near: f32) -> Self {
        Self {
            fov_y_radians,
            aspect: aspect.max(1e-4),
            near: near.max(1e-4),
        }
    }

    /// Right-handed Reversed-Z infinite far plane perspective matrix for WebGPU NDC (`z in [0, 1]`).
    ///
    /// Maps `z_view = -near` -> `z_ndc = 1.0`, `z_view = -inf` -> `z_ndc = 0.0`.
    /// This cancels the hyperbolic 1/z nonlinearity against IEEE-754 float exponent density,
    /// eliminating far-plane Z-fighting without sacrificing near-plane precision.
    pub fn perspective_infinite_reverse_rh(&self) -> Mat4 {
        let f = 1.0 / (0.5 * self.fov_y_radians).tan();
        Mat4::from_cols(
            Vec4::new(f / self.aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, self.near, 0.0),
        )
    }

    /// Returns the sub-pixel TAA jitter offset in NDC units (`[-1/width, 1/width]`, `[-1/height, 1/height]`)
    /// using a 16-phase Halton (2, 3) low-discrepancy sequence.
    pub fn taa_jitter_ndc(frame_index: u64, render_width: u32, render_height: u32) -> Vec2 {
        let sample_idx = ((frame_index % 16) + 1) as u32;
        let h = halton_2_3(sample_idx) - Vec2::splat(0.5);
        Vec2::new(
            (2.0 * h.x) / (render_width.max(1) as f32),
            (2.0 * h.y) / (render_height.max(1) as f32),
        )
    }

    /// Applies sub-pixel jitter in NDC space to a projection matrix for Temporal Anti-Aliasing.
    pub fn jittered_projection(&self, jitter_ndc: Vec2) -> Mat4 {
        let mut p = self.perspective_infinite_reverse_rh();
        // Column 2 (index 2) multiplies z_view (-w_clip); shifting col2.x/y shifts x_ndc/y_ndc.
        p.z_axis.x -= jitter_ndc.x;
        p.z_axis.y -= jitter_ndc.y;
        p
    }
}

/// A single texel-snapped Cascaded Shadow Map split.
#[derive(Debug, Clone, Copy)]
pub struct CascadeSplit {
    pub view_proj: Mat4,
    pub split_near: f32,
    pub split_far: f32,
    pub texel_world_size: f32,
    pub light_radius_uv: f32,
}

/// Computes `cascade_count` practical-split (Zhang et al., logarithmic/uniform blend `lambda`)
/// Cascaded Shadow Map light matrices with **texel-grid snapping** to eliminate shadow shimmering
/// during camera translation.
///
/// Light matrices use standard `[0, 1]` WebGPU depth (`near -> 0`, `far -> 1`) for hardware
/// `CompareFunction::LessEqual` shadow sampling.
pub fn compute_csm_cascades(
    camera_view: Mat4,
    fov_y: f32,
    aspect: f32,
    near: f32,
    max_shadow_distance: f32,
    sun_direction: Vec3,
    cascade_count: usize,
    shadow_map_resolution: u32,
    lambda: f32,
) -> Vec<CascadeSplit> {
    let count = cascade_count.clamp(1, 4);
    let inv_view = camera_view.inverse();
    let light_dir = sun_direction.normalize_or_zero();
    let up = if light_dir.y.abs() > 0.98 {
        Vec3::Z
    } else {
        Vec3::Y
    };

    // Practical split scheme: C_i = lambda * n*(f/n)^(i/m) + (1-lambda)*(n + (f-n)*(i/m))
    let mut splits = Vec::with_capacity(count + 1);
    splits.push(near);
    let ratio = max_shadow_distance / near.max(1e-3);
    for i in 1..=count {
        let p = i as f32 / count as f32;
        let log_split = near * ratio.powf(p);
        let uni_split = near + (max_shadow_distance - near) * p;
        splits.push(lambda * log_split + (1.0 - lambda) * uni_split);
    }

    let tan_half_fov = (0.5 * fov_y).tan();
    let mut cascades = Vec::with_capacity(count);

    for i in 0..count {
        let z_near = splits[i];
        let z_far = splits[i + 1];

        // Compute the 8 frustum corners in view space, then transform to world space.
        let hn = z_near * tan_half_fov;
        let wn = hn * aspect;
        let hf = z_far * tan_half_fov;
        let wf = hf * aspect;

        let view_corners = [
            Vec3::new(-wn, -hn, -z_near),
            Vec3::new(wn, -hn, -z_near),
            Vec3::new(wn, hn, -z_near),
            Vec3::new(-wn, hn, -z_near),
            Vec3::new(-wf, -hf, -z_far),
            Vec3::new(wf, -hf, -z_far),
            Vec3::new(wf, hf, -z_far),
            Vec3::new(-wf, hf, -z_far),
        ];

        let mut world_corners = [Vec3::ZERO; 8];
        let mut center = Vec3::ZERO;
        for (idx, vc) in view_corners.iter().enumerate() {
            let wc = inv_view.transform_point3(*vc);
            world_corners[idx] = wc;
            center += wc;
        }
        center /= 8.0;

        // Use a bounding sphere radius so cascade ortho extents remain rotation-invariant!
        let mut radius = 0.0f32;
        for wc in &world_corners {
            radius = radius.max(wc.distance(center));
        }
        // Quantize radius to reduce subtle extent jitter.
        radius = (radius * 16.0).ceil() / 16.0;

        let res = shadow_map_resolution.max(64) as f32;
        let texel_world_size = (2.0 * radius) / res;

        // Build light view matrix looking along -light_dir (from sun toward scene).
        let light_view_raw = look_to_rh(Vec3::ZERO, -light_dir, up);
        let center_ls = light_view_raw.transform_point3(center);

        // Snap cascade center in light space to exact shadow texel increments.
        let snapped_x = (center_ls.x / texel_world_size).floor() * texel_world_size;
        let snapped_y = (center_ls.y / texel_world_size).floor() * texel_world_size;
        let snapped_center = light_view_raw
            .inverse()
            .transform_point3(Vec3::new(snapped_x, snapped_y, center_ls.z));

        // Pull back the light camera so tall casters behind the camera frustum still cast shadows.
        let z_pullback = radius.max(40.0) * 3.0;
        let light_eye = snapped_center + light_dir * z_pullback;
        let light_view = look_at_rh(light_eye, snapped_center, up);

        let z_depth = z_pullback + radius * 2.0;
        let light_proj = orthographic_rh(-radius, radius, -radius, radius, 0.1, z_depth);
        let view_proj = light_proj * light_view;

        // Angular radius of the sun (~0.53 deg -> tan ~ 0.0046) projected onto cascade UV space
        // for physically-motivated PCSS penumbra sizing.
        let light_radius_uv = (0.35 / (2.0 * radius)).clamp(0.001, 0.05);

        cascades.push(CascadeSplit {
            view_proj,
            split_near: z_near,
            split_far: z_far,
            texel_world_size,
            light_radius_uv,
        });
    }

    cascades
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversed_z_maps_near_to_one_and_far_to_zero() {
        let proj = CameraProjection::new(60f32.to_radians(), 16.0 / 9.0, 0.1);
        let m = proj.perspective_infinite_reverse_rh();

        let p_near = m * Vec4::new(0.0, 0.0, -0.1, 1.0);
        let ndc_near = p_near.z / p_near.w;
        assert!((ndc_near - 1.0).abs() < 1e-6, "near z_ndc = {ndc_near}");

        let p_far = m * Vec4::new(0.0, 0.0, -10_000.0, 1.0);
        let ndc_far = p_far.z / p_far.w;
        assert!(ndc_far > 0.0 && ndc_far < 1e-4, "far z_ndc = {ndc_far}");

        // Verify unprojection roundtrip!
        let inv = m.inverse();
        let test_pt = Vec3::new(3.5, -1.2, -42.0);
        let clip = m * test_pt.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        let recon = inv * ndc.extend(1.0);
        let recon_view = recon.truncate() / recon.w;
        assert!(
            recon_view.distance(test_pt) < 1e-3,
            "roundtrip failed: {recon_view:?} vs {test_pt:?}"
        );
    }

    #[test]
    fn csm_cascades_cover_depth_range_monotonically() {
        let view = look_at_rh(Vec3::new(0.0, 5.0, 10.0), Vec3::ZERO, Vec3::Y);
        let cascades = compute_csm_cascades(
            view,
            60f32.to_radians(),
            16.0 / 9.0,
            0.1,
            120.0,
            Vec3::new(0.4, 0.8, 0.4).normalize(),
            4,
            2048,
            0.75,
        );
        assert_eq!(cascades.len(), 4);
        assert!((cascades[0].split_near - 0.1).abs() < 1e-5);
        assert!((cascades[3].split_far - 120.0).abs() < 1e-3);
        for i in 1..4 {
            assert!(cascades[i].split_far > cascades[i - 1].split_far);
            assert!((cascades[i].split_near - cascades[i - 1].split_far).abs() < 1e-5);
        }
    }
}
