// Single-Pass Forward PBR + Clever Cheap Fallbacks ("Potato" / "Low" / Mobile TBDR / WebGL2).
// Uses ZERO storage buffers and ZERO compute shaders so it runs at blazing speed even on
// ancient Android phones, integrated GPUs, and WebGL2 browsers!

#include "common.wgsl"
#include "noise.wgsl"
#include "brdf.wgsl"
#include "atmosphere.wgsl"
#include "shadows_common.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(0) @binding(1) var shadow_map: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var brdf_lut: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;

@group(1) @binding(0) var<uniform> draw_u: DrawUniform;
@group(1) @binding(1) var<uniform> mat_u: GpuMaterial;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) view_depth: f32,
};

@vertex
fn vs_forward(v: VertexIn) -> VertexOut {
    var out: VertexOut;
    let world_pos = draw_u.model * vec4<f32>(v.position, 1.0);
    let view_pos = frame.view * world_pos;
    let nmat = mat3x3<f32>(
        draw_u.normal_matrix_0.xyz,
        draw_u.normal_matrix_1.xyz,
        draw_u.normal_matrix_2.xyz,
    );
    out.clip_pos = frame.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = normalize(nmat * v.normal);
    out.view_depth = -view_pos.z;
    return out;
}

@fragment
fn fs_forward(in: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let to_cam = frame.camera_pos.xyz - in.world_pos;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 1e-5);
    let n_dot_v = max(dot(n, v), 1e-4);

    let surf = evaluate_procedural_material(mat_u, in.world_pos, n);
    let brdf = textureSampleLevel(brdf_lut, linear_sampler, vec2<f32>(n_dot_v, surf.roughness), 0.0);

    // 1) Sun direct lighting + shadow (Analytical Fake Shadow OR 1/2-cascade PCF!)
    let sun_dir = frame.sun_dir_intensity.xyz;
    let sun_rad = frame.sun_color_turbidity.rgb * frame.sun_dir_intensity.w * 0.25;
    let shadow = sample_csm_shadow(
        in.world_pos,
        n,
        in.view_depth,
        in.clip_pos.xy,
        frame,
        shadow_map,
        shadow_sampler,
    );

    var radiance = evaluate_pbr_direct(
        n,
        v,
        sun_dir,
        surf.albedo,
        surf.metallic,
        surf.roughness,
        mat_u.clearcoat_params.x,
        mat_u.clearcoat_params.y,
        brdf.z,
    ) * sun_rad * shadow;

    // 2) Point Lights (warm lanterns & astral crystal accents)
    let light_count = min(frame.post_flags.z, 8u);
    for (var i = 0u; i < light_count; i++) {
        let lp = frame.point_lights_pos_rad[i];
        let lc = frame.point_lights_col_int[i];
        let to_l = lp.xyz - in.world_pos;
        let l_dist = length(to_l);
        if (l_dist < lp.w) {
            let l_dir = to_l / max(l_dist, 1e-4);
            let atten = point_light_attenuation(l_dist, lp.w);
            radiance += evaluate_pbr_direct(
                n,
                v,
                l_dir,
                surf.albedo,
                surf.metallic,
                surf.roughness,
                mat_u.clearcoat_params.x,
                mat_u.clearcoat_params.y,
                brdf.z,
            ) * lc.rgb * lc.w * atten;
        }
    }

    // 3) Ambient Occlusion (Analytical Fake AO with Multi-Bounce color preservation)
    let ao_scalar = select(
        1.0,
        evaluate_fake_analytical_ao(in.world_pos, n, surf.cavity, frame.lighting_params.x),
        frame.lighting_flags.y != 0u,
    );
    let ao_rgb = select(vec3<f32>(ao_scalar), multi_bounce_ao(ao_scalar, surf.albedo), frame.post_flags.y != 0u);

    // 4) Indirect Diffuse GI (L2 SH sky + clever positional terracotta/lapis fake bounce!)
    var sh_irr = evaluate_sh_l2(n, frame.sh_irradiance);
    // Cheap room color-bleed approximation for Potato/Low so the sanctuary feels luminous!
    let terracotta_prox = clamp(1.0 - abs(in.world_pos.x + 9.0) / 14.0, 0.0, 1.0) * clamp(-n.x * 0.5 + 0.5, 0.0, 1.0);
    let lapis_prox = clamp(1.0 - abs(in.world_pos.x - 9.0) / 14.0, 0.0, 1.0) * clamp(n.x * 0.5 + 0.5, 0.0, 1.0);
    sh_irr += (vec3<f32>(0.55, 0.14, 0.06) * terracotta_prox + vec3<f32>(0.08, 0.20, 0.55) * lapis_prox) * 0.28;

    let f0 = mix(vec3<f32>(0.04), surf.albedo, surf.metallic);
    let f_ibl = fresnel_schlick_roughness(n_dot_v, f0, surf.roughness);
    let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - surf.metallic);
    let diffuse_ibl = kd_ibl * surf.albedo * sh_irr * frame.lighting_params.z * ao_rgb;

    // 5) Specular Reflections (Fake Fresnel/MatCap Horizon OR Analytical Sky Split-Sum IBL!)
    let r = reflect(-v, n);
    var spec_env = vec3<f32>(0.0);
    if (frame.lighting_flags.w == 0u) {
        // Ultra-cheap stylized Fresnel horizon + golden zenith fake reflection
        let horiz = smoothstep(-0.15, 0.25, r.y);
        let warm_band = exp(-abs(r.y) * 5.0) * frame.sun_color_turbidity.rgb * 0.7;
        let sky_band = mix(vec3<f32>(0.10, 0.10, 0.12), vec3<f32>(0.35, 0.52, 0.78), horiz);
        let sun_spec = pow(max(dot(r, sun_dir), 0.0), mix(48.0, 4.0, surf.roughness)) * frame.sun_color_turbidity.rgb * 1.4;
        spec_env = (sky_band + warm_band + sun_spec) * (frame.sun_dir_intensity.w * 0.055);
    } else {
        spec_env = sample_sky_prefiltered(r, surf.roughness, frame);
    }
    let ms = kulla_conty_multiscatter_factor(f0, brdf.z);
    let spec_ibl = spec_env * (f0 * brdf.x + vec3<f32>(brdf.y)) * ms * frame.lighting_params.w * mix(0.35, 1.0, ao_scalar);

    // Clearcoat IBL specular on lacquered surfaces
    var cc_ibl = vec3<f32>(0.0);
    if (mat_u.clearcoat_params.x > 0.01) {
        let cc_f = fresnel_schlick_roughness(n_dot_v, vec3<f32>(0.04), mat_u.clearcoat_params.y).x * mat_u.clearcoat_params.x;
        cc_ibl = sample_sky_prefiltered(r, mat_u.clearcoat_params.y, frame) * cc_f * mix(0.4, 1.0, ao_scalar);
    }

    radiance += diffuse_ibl + spec_ibl + cc_ibl + mat_u.emissive_roughness.rgb;

    // 6) Cheap Fake Volumetric Aerial Perspective & Sun-Halo (when volumetric_mode == 1)
    if (frame.fx_flags.x == 1u) {
        let view_dir = -v;
        radiance += evaluate_fake_volumetric_aerial(view_dir, dist, in.world_pos.y, frame);
    }

    // Debug view support in Forward path too
    let dbg = frame.fx_flags.w;
    if (dbg == 1u) {
        return vec4<f32>(surf.albedo, 1.0);
    } else if (dbg == 2u) {
        return vec4<f32>(n * 0.5 + 0.5, 1.0);
    } else if (dbg == 3u) {
        return vec4<f32>(surf.roughness, surf.metallic, mat_u.clearcoat_params.x, 1.0);
    } else if (dbg == 5u) {
        return vec4<f32>(ao_rgb, 1.0);
    }

    return vec4<f32>(radiance, 1.0);
}
