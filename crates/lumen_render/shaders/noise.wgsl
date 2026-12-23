// Spatiotemporal low-discrepancy noise, PCG32 RNG, IGN, and Vogel disk sampling.

fn interleaved_gradient_noise(pixel: vec2<f32>, frame_index: f32) -> f32 {
    let animated = pixel + 5.588238 * (frame_index % 64.0);
    return fract(52.9829189 * fract(dot(animated, vec2<f32>(0.06711056, 0.00583715))));
}

fn pcg_hash(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rng_init(pixel: vec2<u32>, frame: u32) -> u32 {
    return pcg_hash(pixel.x + pcg_hash(pixel.y + pcg_hash(frame * 1664525u + 1013904223u)));
}

fn rng_next_f32(state: ptr<function, u32>) -> f32 {
    *state = pcg_hash(*state);
    return f32(*state) * 2.3283064365386963e-10;
}

fn vogel_disk_sample(sample_idx: u32, sample_count: u32, phi: f32) -> vec2<f32> {
    let golden_angle = 2.39996323;
    let r = sqrt((f32(sample_idx) + 0.5) / max(f32(sample_count), 1.0));
    let theta = f32(sample_idx) * golden_angle + phi;
    return vec2<f32>(cos(theta), sin(theta)) * r;
}

// Orthonormal basis construction (Duff et al. 2017, branchless Frisvad improvement)
fn build_onb(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let bt = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bt, n);
}

fn sample_cosine_hemisphere(u1: f32, u2: f32, n: vec3<f32>) -> vec3<f32> {
    let r = sqrt(clamp(u1, 0.0, 1.0));
    let phi = TAU * u2;
    let local = vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u1)));
    return normalize(build_onb(n) * local);
}

fn sample_ggx_half_vector(u1: f32, u2: f32, roughness: f32, n: vec3<f32>) -> vec3<f32> {
    let a = max(roughness * roughness, 0.002);
    let a2 = a * a;
    let phi = TAU * u1;
    let cos_theta = sqrt(clamp((1.0 - u2) / max(1.0 + (a2 - 1.0) * u2, 1e-6), 0.0, 1.0));
    let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
    let local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    return normalize(build_onb(n) * local);
}
