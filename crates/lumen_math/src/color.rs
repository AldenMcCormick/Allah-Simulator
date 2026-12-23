use glam::Vec3;
use serde::{Deserialize, Serialize};

/// Physically-based Rayleigh + Mie + Ozone atmospheric scattering parameters.
/// Shared between CPU SH irradiance baking and GPU sky/aerial-perspective shaders.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AtmosphereParams {
    pub sun_direction: Vec3,
    pub sun_intensity: f32,
    pub turbidity: f32,
    pub mie_g: f32,
    pub ground_albedo: Vec3,
}

impl Default for AtmosphereParams {
    fn default() -> Self {
        Self {
            // Dramatic golden-hour sun slicing through colonnade skylight
            sun_direction: Vec3::new(0.58, 0.36, -0.73).normalize(),
            sun_intensity: 22.0,
            turbidity: 2.2,
            mie_g: 0.78,
            ground_albedo: Vec3::new(0.14, 0.12, 0.10),
        }
    }
}

/// Evaluates physically-inspired Rayleigh + Mie + Ozone atmospheric sky radiance
/// along view direction `dir` (unit vector). Matches `atmosphere.wgsl` 1:1.
pub fn evaluate_physical_sky(dir: Vec3, params: &AtmosphereParams, include_sun_disk: bool) -> Vec3 {
    let d = dir.normalize_or_zero();
    let sun = params.sun_direction.normalize_or_zero();

    // Below horizon: smooth bounce approximation from ground albedo illuminated by sun + sky.
    if d.y < 0.0 {
        let sun_elev = sun.y.max(0.0);
        let sky_bounce = Vec3::new(0.28, 0.38, 0.56) * (0.25 + 0.75 * sun_elev);
        let sun_bounce = Vec3::new(1.0, 0.86, 0.68) * sun_elev * 0.6;
        let ground = params.ground_albedo * (sky_bounce + sun_bounce) * (params.sun_intensity * 0.14);
        let horizon_fade = (-d.y * 6.0).clamp(0.0, 1.0);
        let horizon = evaluate_physical_sky(Vec3::new(d.x, 0.005, d.z).normalize(), params, false);
        return horizon.lerp(ground, horizon_fade);
    }

    // Physical scattering coefficients (scaled for single-pass analytical optical depth)
    let beta_r = Vec3::new(5.8e-3, 13.5e-3, 33.1e-3); // Rayleigh (wavelength^-4)
    let beta_m = Vec3::splat(2.1e-3 * params.turbidity); // Mie aerosol
    let beta_o = Vec3::new(0.65e-3, 1.88e-3, 0.085e-3); // Ozone absorption (Chappuis band)

    // Kasten & Young optical airmass approximation
    let cos_zenith = d.y.max(0.015);
    let optical_depth = 1.0 / (cos_zenith + 0.15 * (cos_zenith * 90.0 + 3.885).powf(-1.253));

    let sun_zenith = sun.y.max(-0.08);
    let sun_airmass =
        1.0 / (sun_zenith.max(0.02) + 0.15 * (sun_zenith.max(0.02) * 90.0 + 3.885).powf(-1.253));

    let tau_view = (beta_r * 8.0 + beta_m * 1.8 + beta_o * 4.5) * optical_depth;
    let tau_sun = (beta_r * 8.0 + beta_m * 1.8 + beta_o * 4.5) * sun_airmass;

    let transmittance_view = Vec3::new((-tau_view.x).exp(), (-tau_view.y).exp(), (-tau_view.z).exp());
    let transmittance_sun = Vec3::new((-tau_sun.x).exp(), (-tau_sun.y).exp(), (-tau_sun.z).exp());

    let cos_theta = d.dot(sun);
    let rayleigh_phase = (3.0 / (16.0 * std::f32::consts::PI)) * (1.0 + cos_theta * cos_theta);

    // Cornette-Shanks / Henyey-Greenstein Mie phase function
    let g = params.mie_g.clamp(-0.95, 0.95);
    let g2 = g * g;
    let mie_denom = (1.0 + g2 - 2.0 * g * cos_theta).max(1e-4).powf(1.5);
    let mie_phase = (1.0 / (4.0 * std::f32::consts::PI)) * ((1.0 - g2) / mie_denom);

    let scatter_r = beta_r * rayleigh_phase * 14.0;
    let scatter_m = beta_m * mie_phase * 4.2;

    let in_scatter = (scatter_r + scatter_m)
        * (Vec3::ONE - transmittance_view)
        / (beta_r + beta_m).max(Vec3::splat(1e-5));

    // Multi-scattering ambient floor (prevents black zenith at sunset/twilight)
    let twilight_factor = ((sun.y + 0.12) / 0.25).clamp(0.0, 1.0);
    let multi_scatter = Vec3::new(0.04, 0.065, 0.13) * (1.0 - cos_zenith * 0.45) * twilight_factor;

    let mut color = (in_scatter * transmittance_sun + multi_scatter) * params.sun_intensity * 0.068;

    if include_sun_disk && sun.y > -0.05 {
        let sun_angular_cos = 0.9994; // ~1.98 deg artistic solar corona + sharp limb
        let disk = ((cos_theta - sun_angular_cos) / (1.0 - sun_angular_cos)).clamp(0.0, 1.0);
        let limb = disk * disk * (3.0 - 2.0 * disk);
        color += transmittance_sun * params.sun_intensity * limb * 4.5;
    }

    color.max(Vec3::ZERO)
}

/// Converts color temperature in Kelvin (`1500K..15000K`) to linear sRGB.
/// Useful for physically grounded torches, tungsten lamps, and daylight temperatures.
pub fn kelvin_to_rgb(kelvin: f32) -> Vec3 {
    let t = kelvin.clamp(1000.0, 40000.0) / 100.0;
    let r = if t <= 66.0 {
        1.0
    } else {
        (1.292_936_2 * (t - 60.0).powf(-0.133_204_76)).clamp(0.0, 1.0)
    };
    let g = if t <= 66.0 {
        (0.390_081_58 * t.ln() - 0.631_841_44).clamp(0.0, 1.0)
    } else {
        (1.129_890_9 * (t - 60.0).powf(-0.075_514_85)).clamp(0.0, 1.0)
    };
    let b = if t >= 66.0 {
        1.0
    } else if t <= 19.0 {
        0.0
    } else {
        (0.543_206_8 * (t - 10.0).ln() - 1.196_254_1).clamp(0.0, 1.0)
    };
    // Convert approx sRGB to linear
    Vec3::new(r.powf(2.2), g.powf(2.2), b.powf(2.2))
}

/// Troy Sobotka / Benjamin Wrensch minimal AgX Filmic Tone Mapper (default look).
/// Desaturates extreme emissive highlights gracefully toward white without hue-twisting.
pub fn tonemap_agx(color: Vec3) -> Vec3 {
    let val = color.max(Vec3::splat(1e-6));
    // AgX inset matrix
    let x = Vec3::new(
        0.842_479_06 * val.x + 0.078_433_60 * val.y + 0.079_223_75 * val.z,
        0.042_328_24 * val.x + 0.878_468_64 * val.y + 0.079_166_13 * val.z,
        0.042_375_65 * val.x + 0.078_433_60 * val.y + 0.879_142_97 * val.z,
    )
    .max(Vec3::splat(1e-6));

    // Log2 encoding [-12.47393, 4.026069] -> [0, 1]
    let log2_x = Vec3::new(x.x.log2(), x.y.log2(), x.z.log2());
    let encoded = ((log2_x - Vec3::splat(-12.473_93)) / (4.026_069 - (-12.473_93)))
        .clamp(Vec3::ZERO, Vec3::ONE);

    // 6th-order polynomial sigmoid fit to AgX contrast curve
    let x2 = encoded * encoded;
    let x4 = x2 * x2;
    let curved = 15.5 * x4 * x2 - 40.14 * x4 * encoded + 31.96 * x4 - 6.868 * x2 * encoded
        + 0.4298 * x2
        + 0.1191 * encoded
        - 0.002_32;

    // AgX outset matrix
    let out = Vec3::new(
        1.196_879_0 * curved.x - 0.098_020_88 * curved.y - 0.099_029_75 * curved.z,
        -0.052_896_85 * curved.x + 1.151_903_1 * curved.y - 0.098_961_18 * curved.z,
        -0.052_971_63 * curved.x - 0.098_043_45 * curved.y + 1.151_073_7 * curved.z,
    );
    out.clamp(Vec3::ZERO, Vec3::ONE)
}

/// Krzysztof Narkowicz ACES Filmic tone curve.
pub fn tonemap_aces(x: Vec3) -> Vec3 {
    let x = x.max(Vec3::ZERO);
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    ((x * (a * x + Vec3::splat(b))) / (x * (c * x + Vec3::splat(d)) + Vec3::splat(e)))
        .clamp(Vec3::ZERO, Vec3::ONE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tonemappers_preserve_bounds_and_monotonicity() {
        let low = tonemap_agx(Vec3::splat(0.18));
        let high = tonemap_agx(Vec3::splat(10.0));
        assert!(high.x > low.x && high.x <= 1.0);
        let aces_hi = tonemap_aces(Vec3::splat(100.0));
        assert!(aces_hi.x > 0.9 && aces_hi.x <= 1.0);
    }

    #[test]
    fn physical_sky_is_finite_and_brighter_near_sun() {
        let params = AtmosphereParams::default();
        let toward_sun = evaluate_physical_sky(params.sun_direction, &params, true);
        let away = evaluate_physical_sky(-params.sun_direction.with_y(0.4).normalize(), &params, true);
        assert!(toward_sun.is_finite() && away.is_finite());
        assert!(toward_sun.length() > away.length());
    }
}
