use glam::{Vec2, Vec3};

/// Radical inverse in `base` (Halton quasirandom sequence).
#[inline]
pub fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let bf = base as f32;
    while index > 0 {
        f /= bf;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

/// 2D Halton (base 2, base 3) low-discrepancy sample in `[0, 1)^2`.
#[inline]
pub fn halton_2_3(index: u32) -> Vec2 {
    Vec2::new(halton(index, 2), halton(index, 3))
}

/// Martin Roberts' R2 additive recurrence quasirandom sequence in `[0, 1)^2`.
/// Uses the generalized plastic constant `g = 1.32471795724474602596...`.
#[inline]
pub fn r2_sequence(index: u32) -> Vec2 {
    const A1: f64 = 0.754_877_666_246_692_7;
    const A2: f64 = 0.569_840_290_998_053_2;
    let n = (index as f64) + 1.0;
    Vec2::new(((0.5 + A1 * n).fract()) as f32, ((0.5 + A2 * n).fract()) as f32)
}

/// Jorge Jimenez's Interleaved Gradient Noise (Call of Duty: Advanced Warfare, 2014).
/// Excellent high-frequency spatial distribution for dithering, GTAO, PCSS, and volumetrics.
#[inline]
pub fn interleaved_gradient_noise(pixel: Vec2) -> f32 {
    let magic = Vec3::new(0.067_110_56, 0.005_837_15, 52.982_918_9);
    (magic.z * (pixel.dot(Vec2::new(magic.x, magic.y))).fract()).fract()
}

/// Golden-angle Vogel disk sample for isotropic Poisson-like soft shadow / AO kernels.
#[inline]
pub fn vogel_disk(sample_index: u32, sample_count: u32, phi_offset: f32) -> Vec2 {
    const GOLDEN_ANGLE: f32 = 2.399_963_2;
    let r = ((sample_index as f32 + 0.5) / sample_count.max(1) as f32).sqrt();
    let theta = sample_index as f32 * GOLDEN_ANGLE + phi_offset;
    Vec2::new(r * theta.cos(), r * theta.sin())
}

#[inline]
fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    (bits as f32) * 2.328_306_4e-10
}

#[inline]
fn importance_sample_ggx(xi: Vec2, roughness: f32) -> Vec3 {
    let a = roughness * roughness;
    let phi = 2.0 * std::f32::consts::PI * xi.x;
    let cos_theta = ((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y).max(1e-7)).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    Vec3::new(phi.cos() * sin_theta, phi.sin() * sin_theta, cos_theta)
}

#[inline]
fn geometry_schlick_ggx_ibl(n_dot_v: f32, roughness: f32) -> f32 {
    let k = (roughness * roughness) * 0.5;
    n_dot_v / (n_dot_v * (1.0 - k) + k).max(1e-6)
}

#[inline]
fn geometry_smith_ibl(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    geometry_schlick_ggx_ibl(n_dot_v, roughness) * geometry_schlick_ggx_ibl(n_dot_l, roughness)
}

/// Pre-integrates the 2D Split-Sum GGX BRDF LUT (`x = scale (F0)`, `y = bias (1-F0)`,
/// `z = directional albedo E(mu)` for **Kulla-Conty / Turquin multi-scattering energy compensation**).
///
/// Output layout: `size * size * 4` `f32` values (RGBA), ready for upload to `Rgba16Float` or `Rgba32Float`.
pub fn generate_brdf_lut_f32(size: u32, sample_count: u32) -> Vec<f32> {
    let mut data = vec![0.0f32; (size * size * 4) as usize];
    let inv_samples = 1.0 / sample_count.max(1) as f32;

    for y in 0..size {
        let roughness = ((y as f32 + 0.5) / size as f32).clamp(0.02, 1.0);
        for x in 0..size {
            let n_dot_v = ((x as f32 + 0.5) / size as f32).clamp(1e-4, 1.0);
            let v = Vec3::new((1.0 - n_dot_v * n_dot_v).max(0.0).sqrt(), 0.0, n_dot_v);

            let mut a = 0.0f32;
            let mut b = 0.0f32;
            let mut e_mu = 0.0f32;

            for i in 0..sample_count {
                let xi = Vec2::new(i as f32 * inv_samples, radical_inverse_vdc(i));
                let h = importance_sample_ggx(xi, roughness);
                let l = (2.0 * v.dot(h) * h - v).normalize_or_zero();

                let n_dot_l = l.z.max(0.0);
                let n_dot_h = h.z.max(0.0);
                let v_dot_h = v.dot(h).max(0.0);

                if n_dot_l > 0.0 {
                    let g = geometry_smith_ibl(n_dot_v, n_dot_l, roughness);
                    let g_vis = (g * v_dot_h) / (n_dot_h * n_dot_v).max(1e-6);
                    let fc = (1.0 - v_dot_h).powi(5);
                    a += (1.0 - fc) * g_vis;
                    b += fc * g_vis;
                    e_mu += g_vis;
                }
            }

            let idx = ((y * size + x) * 4) as usize;
            data[idx] = (a * inv_samples).clamp(0.0, 1.0);
            data[idx + 1] = (b * inv_samples).clamp(0.0, 1.0);
            data[idx + 2] = (e_mu * inv_samples).clamp(0.0, 1.0);
            data[idx + 3] = 1.0;
        }
    }

    data
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequences_stay_in_unit_square() {
        for i in 1..64 {
            let h = halton_2_3(i);
            let r = r2_sequence(i);
            assert!((0.0..1.0).contains(&h.x) && (0.0..1.0).contains(&h.y));
            assert!((0.0..1.0).contains(&r.x) && (0.0..1.0).contains(&r.y));
        }
    }

    #[test]
    fn brdf_lut_energy_conservation_bounds() {
        let lut = generate_brdf_lut_f32(16, 64);
        assert_eq!(lut.len(), 16 * 16 * 4);
        for chunk in lut.chunks_exact(4) {
            assert!(chunk[0] >= 0.0 && chunk[0] <= 1.0);
            assert!(chunk[1] >= 0.0 && chunk[1] <= 1.0);
            // Smooth dielectric at grazing/normal angle has scale+bias <= 1.05
            assert!(chunk[0] + chunk[1] <= 1.05);
        }
    }
}
