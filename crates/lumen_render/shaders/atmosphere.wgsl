// Physically-Based Rayleigh + Mie + Ozone Atmosphere + Fast Analytical Sky Fallback + Aerial Perspective.

fn evaluate_fast_sky(dir_in: vec3<f32>, sun_dir: vec3<f32>, sun_intensity: f32, include_sun: bool) -> vec3<f32> {
    let d = normalize(dir_in);
    let sun = normalize(sun_dir);
    let elev = clamp(sun.y, -0.1, 1.0);

    let zenith = mix(vec3<f32>(0.05, 0.08, 0.18), vec3<f32>(0.10, 0.26, 0.62), smoothstep(-0.05, 0.55, elev));
    let horizon = mix(vec3<f32>(0.68, 0.32, 0.18), vec3<f32>(0.62, 0.74, 0.88), smoothstep(0.02, 0.60, elev));
    let ground = vec3<f32>(0.09, 0.08, 0.07) * (0.3 + 0.7 * max(elev, 0.0));

    var col = mix(horizon, zenith, pow(clamp(d.y, 0.0, 1.0), 0.45));
    if (d.y < 0.0) {
        col = mix(horizon * 0.5, ground, smoothstep(0.0, -0.25, d.y));
    }

    let cos_theta = max(dot(d, sun), 0.0);
    let sun_glow = pow(cos_theta, 16.0) * vec3<f32>(1.0, 0.62, 0.30) * 0.65;
    col = (col + sun_glow) * (sun_intensity * 0.032);

    if (include_sun && sun.y > -0.05) {
        let disk = smoothstep(0.9992, 0.9997, cos_theta);
        col += vec3<f32>(1.0, 0.85, 0.58) * sun_intensity * disk * 3.5;
    }
    return max(col, vec3<f32>(0.0));
}

fn evaluate_physical_sky(
    dir_in: vec3<f32>,
    sun_dir: vec3<f32>,
    sun_intensity: f32,
    turbidity: f32,
    include_sun: bool,
) -> vec3<f32> {
    let d = normalize(dir_in);
    let sun = normalize(sun_dir);

    let beta_r = vec3<f32>(5.8e-3, 13.5e-3, 33.1e-3);
    let beta_m = vec3<f32>(2.1e-3 * turbidity);
    let beta_o = vec3<f32>(0.65e-3, 1.88e-3, 0.085e-3);

    let view_y = max(d.y, 0.015);
    let optical_depth = 1.0 / (view_y + 0.15 * pow(view_y * 90.0 + 3.885, -1.253));

    let sun_y = max(sun.y, 0.02);
    let sun_airmass = 1.0 / (sun_y + 0.15 * pow(sun_y * 90.0 + 3.885, -1.253));

    let tau_view = (beta_r * 8.0 + beta_m * 1.8 + beta_o * 4.5) * optical_depth;
    let tau_sun = (beta_r * 8.0 + beta_m * 1.8 + beta_o * 4.5) * sun_airmass;

    let trans_view = exp(-tau_view);
    let trans_sun = exp(-tau_sun);

    let cos_theta = dot(d, sun);
    let rayleigh_phase = (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta);

    let g = 0.78;
    let g2 = g * g;
    let mie_denom = pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5);
    let mie_phase = (1.0 / (4.0 * PI)) * ((1.0 - g2) / mie_denom);

    let scatter_r = beta_r * rayleigh_phase * 14.0;
    let scatter_m = beta_m * mie_phase * 4.2;
    let in_scatter = (scatter_r + scatter_m) * (vec3<f32>(1.0) - trans_view) / max(beta_r + beta_m, vec3<f32>(1e-5));

    let twilight = clamp((sun.y + 0.12) / 0.25, 0.0, 1.0);
    let multi_scatter = vec3<f32>(0.04, 0.065, 0.13) * (1.0 - view_y * 0.45) * twilight;

    var color = (in_scatter * trans_sun + multi_scatter) * sun_intensity * 0.068;

    if (d.y < 0.0) {
        let ground_albedo = vec3<f32>(0.08, 0.07, 0.065);
        let sky_bounce = vec3<f32>(0.22, 0.30, 0.46) * (0.25 + 0.75 * max(sun.y, 0.0));
        let sun_bounce = vec3<f32>(1.0, 0.82, 0.60) * max(sun.y, 0.0) * 0.55;
        let ground = ground_albedo * (sky_bounce + sun_bounce) * (sun_intensity * 0.055);
        color = mix(color, ground, clamp(-d.y * 6.0, 0.0, 1.0));
    } else if (include_sun && sun.y > -0.05) {
        let disk = clamp((cos_theta - 0.9994) / (1.0 - 0.9994), 0.0, 1.0);
        let limb = disk * disk * (3.0 - 2.0 * disk);
        color += trans_sun * sun_intensity * limb * 4.5;
    }

    return max(color, vec3<f32>(0.0));
}

fn sample_sky_prefiltered(dir_in: vec3<f32>, roughness: f32, frame: FrameUniform) -> vec3<f32> {
    let sun = frame.sun_dir_intensity.xyz;
    let sun_int = frame.sun_dir_intensity.w;
    let turb = frame.sun_color_turbidity.w;

    // Rough surfaces blur toward zenith/horizon average; smooth surfaces sample sharp sky
    let blurred_dir = normalize(mix(normalize(dir_in), vec3<f32>(dir_in.x, max(dir_in.y, 0.15), dir_in.z), roughness * 0.65));
    var sky = vec3<f32>(0.0);
    if (frame.fx_flags.y == 0u) {
        sky = evaluate_fast_sky(blurred_dir, sun, sun_int, false);
    } else {
        sky = evaluate_physical_sky(blurred_dir, sun, sun_int, turb, false);
    }
    // Blend rough reflections softly into diffuse SH irradiance for seamless energy conservation
    let sh_env = evaluate_sh_l2(dir_in, frame.sh_irradiance);
    return mix(sky, sh_env, roughness * roughness * 0.78);
}

// Analytical Henyey-Greenstein phase function for Volumetric God Rays & Fake Mie Halo
fn henyey_greenstein(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = pow(max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4), 1.5);
    return (1.0 - g2) / (4.0 * PI * denom);
}

// Cheap fake volumetric light shaft + aerial perspective for Potato/Low devices (0 extra passes!)
fn evaluate_fake_volumetric_aerial(
    view_dir: vec3<f32>,
    dist: f32,
    world_y: f32,
    frame: FrameUniform,
) -> vec3<f32> {
    let density = frame.volumetric_params.x * 0.0065;
    let g = clamp(frame.volumetric_params.y, 0.1, 0.92);
    let height_falloff = exp(-max(world_y, 0.0) * 0.16);
    let optical_depth = 1.0 - exp(-dist * density * (0.35 + 0.65 * height_falloff));
    let cos_theta = dot(view_dir, frame.sun_dir_intensity.xyz);
    let phase = henyey_greenstein(cos_theta, g);
    let scatter_tint = mix(vec3<f32>(0.24, 0.34, 0.54), frame.sun_color_turbidity.rgb * 1.35, clamp(phase * 1.4, 0.0, 1.0));
    return scatter_tint * optical_depth * (0.14 + phase * 1.1) * (frame.sun_dir_intensity.w * 0.022);
}
