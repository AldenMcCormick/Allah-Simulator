// Physically-Based Shading: GGX + Height-Correlated Smith-GGX + Kulla-Conty Multiscatter
// Energy Compensation + Clearcoat + Jimenez Multi-Bounce AO + L2 SH Irradiance.

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let f = clamp(1.0 - cos_theta, 0.0, 1.0);
    let f2 = f * f;
    return f0 + (vec3<f32>(1.0) - f0) * (f2 * f2 * f);
}

fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let f = clamp(1.0 - cos_theta, 0.0, 1.0);
    let f2 = f * f;
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * (f2 * f2 * f);
}

fn distribution_ggx(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = (n_dot_h * n_dot_h) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-7);
}

// Heitz (2014) Height-Correlated Smith-GGX Visibility term: V = G / (4 * NdotV * NdotL)
fn visibility_smith_ggx_correlated(n_dot_v: f32, n_dot_l: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let ggx_v = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let ggx_l = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(ggx_v + ggx_l, 1e-6);
}

// Kulla-Conty / Turquin (2019) analytical multi-scattering energy compensation factor.
// Restores lost energy on rough metals (e.g. brushed copper/gold) without extra texture lookups!
fn kulla_conty_multiscatter_factor(f0: vec3<f32>, brdf_e_mu: f32) -> vec3<f32> {
    let e = clamp(brdf_e_mu, 0.05, 1.0);
    return vec3<f32>(1.0) + f0 * ((1.0 - e) / e);
}

// Full direct PBR evaluation (Diffuse + Kulla-Conty GGX Specular + Clearcoat dielectric lobe).
fn evaluate_pbr_direct(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    brdf_e_mu: f32,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-4);
    let h = normalize(v + l);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let alpha = max(roughness * roughness, 0.002);

    let d = distribution_ggx(n_dot_h, alpha);
    let vis = visibility_smith_ggx_correlated(n_dot_v, n_dot_l, alpha);
    let f = fresnel_schlick(v_dot_h, f0);
    let ms = kulla_conty_multiscatter_factor(f0, brdf_e_mu);

    let specular = (d * vis) * f * ms;
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    var color = (kd * albedo * INV_PI + specular) * n_dot_l;

    // Optional Clearcoat dielectric layer (lacquered marble, ceramic, wet stone)
    if (clearcoat > 0.01) {
        let cc_alpha = max(clearcoat_roughness * clearcoat_roughness, 0.002);
        let cc_d = distribution_ggx(n_dot_h, cc_alpha);
        let cc_vis = visibility_smith_ggx_correlated(n_dot_v, n_dot_l, cc_alpha);
        let cc_f = fresnel_schlick(v_dot_h, vec3<f32>(0.04)).x * clearcoat;
        color = color * (1.0 - cc_f) + vec3<f32>(cc_d * cc_vis * cc_f * n_dot_l);
    }

    return color;
}

// Jorge Jimenez (SIGGRAPH 2016) Multi-Bounce AO approximation.
// Prevents colored crevices from darkening to muddy black by simulating inter-reflection.
fn multi_bounce_ao(ao: f32, albedo: vec3<f32>) -> vec3<f32> {
    let a = 2.0404 * albedo - vec3<f32>(0.3324);
    let b = -4.7951 * albedo + vec3<f32>(0.6417);
    let c = 2.7552 * albedo + vec3<f32>(0.6903);
    return max(vec3<f32>(ao), ((ao * a + b) * ao + c) * ao);
}

// Evaluates L2 Spherical Harmonics diffuse irradiance (pre-convolved with cosine kernel / pi).
fn evaluate_sh_l2(n_in: vec3<f32>, coeffs: array<vec4<f32>, 9>) -> vec3<f32> {
    let d = normalize(n_in);
    let b0 = 0.2820948;
    let b1 = 0.4886025 * d.y;
    let b2 = 0.4886025 * d.z;
    let b3 = 0.4886025 * d.x;
    let b4 = 1.0925484 * d.x * d.y;
    let b5 = 1.0925484 * d.y * d.z;
    let b6 = 0.3153916 * (3.0 * d.z * d.z - 1.0);
    let b7 = 1.0925484 * d.x * d.z;
    let b8 = 0.5462742 * (d.x * d.x - d.y * d.y);

    var res = coeffs[0].rgb * b0;
    res += coeffs[1].rgb * b1 + coeffs[2].rgb * b2 + coeffs[3].rgb * b3;
    res += coeffs[4].rgb * b4 + coeffs[5].rgb * b5 + coeffs[6].rgb * b6;
    res += coeffs[7].rgb * b7 + coeffs[8].rgb * b8;
    return max(res, vec3<f32>(0.0));
}

// Smooth inverse-square point light attenuation (Karis / UE4 windowed falloff).
fn point_light_attenuation(dist: f32, radius: f32) -> f32 {
    let d_over_r = dist / max(radius, 0.01);
    let d2 = d_over_r * d_over_r;
    let falloff = clamp(1.0 - d2 * d2, 0.0, 1.0);
    return (falloff * falloff) / (dist * dist + 0.35);
}

// Cheap fake analytical AO for Potato/Low devices (zero extra render pass!):
// combines sky hemisphere accessibility, floor-proximity grounding contact shadow, and procedural cavity.
fn evaluate_fake_analytical_ao(world_pos: vec3<f32>, n: vec3<f32>, cavity: f32, intensity: f32) -> f32 {
    let hemi = clamp(n.y * 0.35 + 0.65, 0.25, 1.0);
    // Objects resting near y=0 gain natural grounded contact occlusion on downward-facing/lower surfaces
    let height_contact = mix(0.62, 1.0, smoothstep(0.0, 0.85, max(world_pos.y, 0.0)));
    let floor_edge = select(1.0, mix(0.76, 1.0, smoothstep(0.0, 1.8, abs(abs(world_pos.x) - 6.8))), world_pos.y < 0.15);
    let raw = clamp(hemi * height_contact * floor_edge * cavity, 0.12, 1.0);
    return clamp(mix(1.0, raw, intensity), 0.05, 1.0);
}
