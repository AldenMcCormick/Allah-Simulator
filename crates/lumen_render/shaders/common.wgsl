// Shared uniforms, Reversed-Z math, octahedral normal packing, procedural surface detail,
// and color space conversions used across all Lumen Engine shaders.

const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const TAU: f32 = 6.28318530718;

struct FrameUniform {
    view_proj: mat4x4<f32>,
    unjittered_view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,

    camera_pos: vec4<f32>,          // xyz = pos, w = near
    sun_dir_intensity: vec4<f32>,   // xyz = dir toward sun, w = sun intensity
    sun_color_turbidity: vec4<f32>, // xyz = solar transmittance tint, w = turbidity
    resolution_time: vec4<f32>,     // x = render_w, y = render_h, z = time, w = frame_index
    surface_jitter: vec4<f32>,      // x = surface_w, y = surface_h, z = jitter_x, w = jitter_y
    prev_jitter_scale: vec4<f32>,   // x = prev_jx, y = prev_jy, z = render_scale, w = exposure

    cascade_splits: vec4<f32>,
    cascade_texel_sizes: vec4<f32>,
    cascade_light_radii: vec4<f32>,
    cascade_view_proj: array<mat4x4<f32>, 4>,

    sh_irradiance: array<vec4<f32>, 9>,
    point_lights_pos_rad: array<vec4<f32>, 8>,
    point_lights_col_int: array<vec4<f32>, 8>,

    lighting_flags: vec4<u32>, // x=shadow, y=ao, z=gi, w=reflection
    fx_flags: vec4<u32>,       // x=volumetric, y=sky, z=tonemap, w=debug_view
    post_flags: vec4<u32>,     // x=aa, y=multi_bounce_ao, z=point_light_count, w=bitflags

    lighting_params: vec4<f32>,   // x=ao_int, y=ao_rad, z=gi_int, w=refl_int
    volumetric_params: vec4<f32>, // x=density, y=anisotropy, z=steps, w=cascade_count
    post_params: vec4<f32>,       // x=bloom_int, y=bloom_thresh, z=sharpening, w=vignette
    post_params2: vec4<f32>,      // x=chrom_ab, y=rt_spp, z=bvh_nodes, w=bvh_tris
};

struct GpuMaterial {
    base_color_metallic: vec4<f32>,       // rgb = base_color, a = metallic
    emissive_roughness: vec4<f32>,        // rgb = emissive, a = roughness
    clearcoat_params: vec4<f32>,          // x = clearcoat, y = cc_roughness, z = reflectance, w = pattern_scale
    pattern_flags: vec4<u32>,             // x = ProceduralPattern, yzw = reserved
};

struct DrawUniform {
    model: mat4x4<f32>,
    prev_model: mat4x4<f32>,
    normal_matrix_0: vec4<f32>,
    normal_matrix_1: vec4<f32>,
    normal_matrix_2: vec4<f32>,
    material_index: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// --- Octahedral Normal Encoding ---
fn oct_encode(n_in: vec3<f32>) -> vec2<f32> {
    let n = normalize(n_in);
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    var p = n.xy / max(l1, 1e-6);
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sy);
    }
    return p;
}

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let sx = select(-1.0, 1.0, v.x >= 0.0);
        let sy = select(-1.0, 1.0, v.y >= 0.0);
        let ox = v.x;
        v.x = (1.0 - abs(v.y)) * sx;
        v.y = (1.0 - abs(ox)) * sy;
    }
    return normalize(v);
}

// --- Reversed-Z Infinite Projection Helpers ---
fn linearize_reversed_z(depth: f32, near: f32) -> f32 {
    return near / max(depth, 1e-6);
}

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32, inv_vp: mat4x4<f32>) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let world = inv_vp * ndc;
    return world.xyz / max(abs(world.w), 1e-6) * sign(world.w);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// --- Color Space (YCoCg for TAA variance clipping) ---
fn rgb_to_ycocg(rgb: vec3<f32>) -> vec3<f32> {
    let y = dot(rgb, vec3<f32>(0.25, 0.5, 0.25));
    let co = dot(rgb, vec3<f32>(0.5, 0.0, -0.5));
    let cg = dot(rgb, vec3<f32>(-0.25, 0.5, -0.25));
    return vec3<f32>(y, co, cg);
}

fn ycocg_to_rgb(ycocg: vec3<f32>) -> vec3<f32> {
    let y = ycocg.x;
    let co = ycocg.y;
    let cg = ycocg.z;
    return max(vec3<f32>(y + co - cg, y + cg, y - co - cg), vec3<f32>(0.0));
}

// --- Analytical Procedural Micro-Surface Patterns ---
fn hash31(p_in: vec3<f32>) -> f32 {
    var p = fract(p_in * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}

fn value_noise_3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

fn fbm3(p: vec3<f32>) -> f32 {
    var v = 0.0;
    var amp = 0.5;
    var freq = p;
    for (var i = 0u; i < 3u; i++) {
        v += amp * value_noise_3d(freq);
        freq = freq * 2.03 + vec3<f32>(13.1, 7.7, 5.3);
        amp *= 0.5;
    }
    return v;
}

struct ProceduralSurface {
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    cavity: f32,
};

fn evaluate_procedural_material(
    mat: GpuMaterial,
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
) -> ProceduralSurface {
    var out: ProceduralSurface;
    out.albedo = mat.base_color_metallic.rgb;
    out.metallic = mat.base_color_metallic.a;
    out.roughness = clamp(mat.emissive_roughness.a, 0.03, 0.99);
    out.cavity = 1.0;

    let pattern = mat.pattern_flags.x;
    let scale = max(mat.clearcoat_params.w, 0.05);
    let p = world_pos * scale;

    if (pattern == 1u) {
        // Veined Marble
        let n = fbm3(p * 1.4);
        let vein = pow(1.0 - abs(sin((p.x * 1.8 + p.z * 1.3 + n * 4.5) * 1.6)), 6.0);
        let vein_tint = mix(vec3<f32>(0.25, 0.24, 0.22), vec3<f32>(0.88, 0.80, 0.65), step(0.4, luminance(out.albedo)));
        out.albedo = mix(out.albedo, out.albedo * 0.65 + vein_tint * 0.28, vein * 0.7);
        out.roughness = clamp(out.roughness + vein * 0.08 + (n - 0.5) * 0.06, 0.04, 0.95);
    } else if (pattern == 2u) {
        // Travertine Limestone Ashlar
        let n = fbm3(p * 1.8);
        let strata = sin(p.y * 5.2 + n * 3.0) * 0.5 + 0.5;
        let grid = abs(fract(vec2<f32>(p.x + p.z, p.y * 1.2) * 0.45) - 0.5);
        let mortar = smoothstep(0.47, 0.495, max(grid.x, grid.y));
        out.albedo *= mix(0.86, 1.08, strata * 0.6 + n * 0.4);
        out.albedo *= (1.0 - mortar * 0.28);
        out.roughness = clamp(out.roughness + mortar * 0.22 + (n - 0.5) * 0.12, 0.15, 0.98);
        out.cavity = 1.0 - mortar * 0.35;
    } else if (pattern == 3u) {
        // Brushed Metal
        let brush = value_noise_3d(vec3<f32>(p.x * 0.8, p.y * 14.0, p.z * 0.8));
        out.roughness = clamp(out.roughness + (brush - 0.5) * 0.09, 0.04, 0.9);
        out.albedo *= mix(0.95, 1.05, brush);
    } else if (pattern == 4u) {
        // Handcrafted Architectural Plaster
        let n = fbm3(p * 2.2);
        out.albedo *= mix(0.88, 1.09, n);
        out.roughness = clamp(out.roughness + (n - 0.5) * 0.14, 0.25, 0.98);
    } else if (pattern == 5u) {
        // Sanctuary Inlaid Marble Tile Floor
        let tile_uv = fract(p.xz * 0.85);
        let border = min(min(tile_uv.x, 1.0 - tile_uv.x), min(tile_uv.y, 1.0 - tile_uv.y));
        let grout = 1.0 - smoothstep(0.012, 0.024, border);
        let n = fbm3(vec3<f32>(p.x * 1.5, 0.5, p.z * 1.5));
        let vein = pow(1.0 - abs(sin((p.x * 2.1 - p.z * 1.6 + n * 4.2) * 1.3)), 7.0);
        let marble = out.albedo * mix(0.82, 1.25, n) + vec3<f32>(0.22, 0.19, 0.15) * vein * 0.35;
        let brass_grout = vec3<f32>(0.78, 0.60, 0.25);
        out.albedo = mix(marble, brass_grout, grout * 0.65);
        out.metallic = mix(out.metallic, 0.85, grout * 0.65);
        out.roughness = mix(clamp(out.roughness + (n - 0.5) * 0.05 + vein * 0.04, 0.05, 0.5), 0.34, grout);
        out.cavity = 1.0 - grout * 0.25;
    }

    // Subtle curvature/grounding cavity micro-boost
    let up_bias = clamp(world_normal.y * 0.5 + 0.5, 0.0, 1.0);
    out.cavity *= mix(0.92, 1.0, up_bias);
    return out;
}
