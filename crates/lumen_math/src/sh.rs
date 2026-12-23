use bytemuck::{Pod, Zeroable};
use glam::Vec3;

/// Order-2 (3-band, 9 coefficients) Spherical Harmonics RGB irradiance representation.
///
/// Used for ultra-fast diffuse sky/ground ambient bounce on low-end GPUs (`Potato`/`Low`/`Medium`)
/// and as the far-field fallback in deferred lighting when screen-space or RT GI misses.
/// Packed as 9 `vec4<f32>` (`rgb` + padding) for 16-byte WGSL uniform alignment.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct ShL2 {
    pub coeffs: [[f32; 4]; 9],
}

impl ShL2 {
    pub const ZERO: Self = Self {
        coeffs: [[0.0; 4]; 9],
    };

    /// Evaluates the 9 real orthonormal SH basis functions `Y_lm(dir)` for a unit direction.
    #[inline]
    pub fn basis(d: Vec3) -> [f32; 9] {
        const C0: f32 = 0.282_094_8; // 1 / (2 * sqrt(pi))
        const C1: f32 = 0.488_602_5; // sqrt(3 / (4 * pi))
        const C2_0: f32 = 1.092_548_4; // sqrt(15 / (4 * pi))
        const C2_1: f32 = 0.315_391_6; // sqrt(5 / (16 * pi))
        const C2_2: f32 = 0.546_274_2; // sqrt(15 / (16 * pi))

        [
            C0,
            C1 * d.y,
            C1 * d.z,
            C1 * d.x,
            C2_0 * d.x * d.y,
            C2_0 * d.y * d.z,
            C2_1 * (3.0 * d.z * d.z - 1.0),
            C2_0 * d.x * d.z,
            C2_2 * (d.x * d.x - d.y * d.y),
        ]
    }

    /// Projects an arbitrary directional radiance function `radiance_fn(dir) -> RGB` onto L2 SH
    /// using stratified Fibonacci-sphere Monte Carlo quadrature, and pre-convolves with the
    /// Ramamoorthi & Hanrahan clamped-cosine irradiance kernel (`A0=pi, A1=2pi/3, A2=pi/4`,
    /// divided by `pi` so evaluation returns normalized diffuse irradiance directly).
    pub fn project_irradiance<F>(sample_count: u32, mut radiance_fn: F) -> Self
    where
        F: FnMut(Vec3) -> Vec3,
    {
        let n = sample_count.max(32);
        let mut accum = [Vec3::ZERO; 9];
        let golden_angle = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());

        for i in 0..n {
            let y = 1.0 - (2.0 * (i as f32 + 0.5)) / (n as f32);
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden_angle * i as f32;
            let dir = Vec3::new(theta.cos() * r, y, theta.sin() * r);

            let rad = radiance_fn(dir);
            let b = Self::basis(dir);
            for k in 0..9 {
                accum[k] += rad * b[k];
            }
        }

        // Solid angle per sample = 4*pi / N.
        // Cosine lobe convolution (normalized by 1/pi for Lambert BRDF):
        // Band 0: 1.0, Band 1: 2/3, Band 2: 1/4.
        let norm = (4.0 * std::f32::consts::PI) / (n as f32);
        let band_weight = [
            1.0,
            2.0 / 3.0,
            2.0 / 3.0,
            2.0 / 3.0,
            0.25,
            0.25,
            0.25,
            0.25,
            0.25,
        ];

        let mut out = Self::ZERO;
        for k in 0..9 {
            let c = accum[k] * (norm * band_weight[k]);
            out.coeffs[k] = [c.x, c.y, c.z, 0.0];
        }
        out
    }

    /// Evaluates diffuse irradiance (already divided by `pi`, ready to multiply by `albedo`)
    /// for surface normal `n`.
    #[inline]
    pub fn evaluate(&self, n: Vec3) -> Vec3 {
        let b = Self::basis(n.normalize_or_zero());
        let mut sum = Vec3::ZERO;
        for k in 0..9 {
            sum += Vec3::new(self.coeffs[k][0], self.coeffs[k][1], self.coeffs[k][2]) * b[k];
        }
        sum.max(Vec3::ZERO)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_radiance_projects_to_exact_constant_irradiance() {
        let constant = Vec3::new(0.8, 0.5, 0.3);
        let sh = ShL2::project_irradiance(512, |_| constant);
        let eval_up = sh.evaluate(Vec3::Y);
        let eval_side = sh.evaluate(Vec3::X);
        assert!(
            eval_up.distance(constant) < 0.03,
            "expected {constant:?}, got {eval_up:?}"
        );
        assert!(
            eval_side.distance(constant) < 0.03,
            "expected {constant:?}, got {eval_side:?}"
        );
    }
}
