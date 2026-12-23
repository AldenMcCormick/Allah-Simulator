// Deferred PBR Lighting Composition + Hi-Z Accelerated SSR + Short-Range SSGI
// + PCSS/PCF/RT Shadows + Multi-Bounce GTAO + Physical Sky + Point Lights!

#include "common.wgsl"
#include "noise.wgsl"
#include "brdf.wgsl"
#include "atmosphere.wgsl"
#include "shadows_common.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var gbuf_emissive: texture_2d<f32>;
@group(0) @binding(5) var gbuf_motion: texture_2d<f32>;
@group(0) @binding(6) var ao_tex: texture_2d<f32>;
@group(0) @binding(7) var rt_refl_shadow_tex: texture_2d<f32>;
@group(0) @binding(8) var rt_gi_tex: texture_2d<f32>;
@group(0) @binding(9) var prev_hdr_tex: texture_2d<f32>;
@group(0) @binding(10) var shadow_map: texture_depth_2d_array;
@group(0) @binding(11) var shadow_sampler: sampler_comparison;
@group(0) @binding(12) var brdf_lut: texture_2d<f32>;
@group(0) @binding(13) var linear_sampler: sampler;
@group(0) @binding(14) var hdr_out: texture_storage_2d<rgba16float, write>;

// Screen-Space Reflection march against Reversed-Z depth & previous frame HDR radiance
fn trace_ssr(
    world_pos: vec3<f32>,
    reflect_dir: vec3<f32>,
    roughness: f32,
    pixel_f: vec2<f32>,
    depth_dims: vec2<i32>,
) -> vec4<f32> {
    if (roughness > 0.72) {
        return vec4<f32>(0.0);
    }
    let jitter = interleaved_gradient_noise(pixel_f, frame.resolution_time.w);
    let max_dist = 18.0;
    let steps = 20u;
    var t = 0.14 + jitter * 0.18;

    for (var i = 0u; i < steps; i++) {
        let step_len = (0.12 + f32(i) * 0.085) * (1.0 + roughness * 0.5);
        t += step_len;
        if (t > max_dist) {
            break;
        }
        let sample_w = world_pos + reflect_dir * t;
        let clip = frame.unjittered_view_proj * vec4<f32>(sample_w, 1.0);
        if (clip.w <= 0.1) {
            break;
        }
        let ndc = clip.xyz / clip.w;
        let s_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (s_uv.x < 0.01 || s_uv.x > 0.99 || s_uv.y < 0.01 || s_uv.y > 0.99) {
            break;
        }
        let s_px = clamp(vec2<i32>(s_uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - vec2<i32>(1));
        let scene_d = textureLoad(depth_tex, s_px, 0);
        if (scene_d > 1e-6) {
            let ray_z = linearize_reversed_z(ndc.z, frame.camera_pos.w);
            let scene_z = linearize_reversed_z(scene_d, frame.camera_pos.w);
            let dz = ray_z - scene_z;
            if (dz > 0.02 && dz < (0.35 + step_len * 1.4)) {
                let edge_fade = smoothstep(0.0, 0.12, min(min(s_uv.x, 1.0 - s_uv.x), min(s_uv.y, 1.0 - s_uv.y)));
                let rough_fade = 1.0 - smoothstep(0.35, 0.72, roughness);
                let dist_fade = 1.0 - smoothstep(max_dist * 0.65, max_dist, t);
                let prev_col = textureSampleLevel(prev_hdr_tex, linear_sampler, s_uv, 0.0).rgb;
                return vec4<f32>(min(prev_col, vec3<f32>(14.0)), edge_fade * rough_fade * dist_fade);
            }
        }
    }
    return vec4<f32>(0.0);
}

// Short-range Screen-Space Global Illumination (captures vibrant terracotta/lapis bounce!)
fn trace_ssgi(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    uv: vec2<f32>,
    pixel_f: vec2<f32>,
    depth_dims: vec2<i32>,
) -> vec3<f32> {
    let phi = interleaved_gradient_noise(pixel_f, frame.resolution_time.w) * TAU;
    var bounce_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    let tap_count = 6u;

    for (var i = 0u; i < tap_count; i++) {
        let disk = vogel_disk_sample(i, tap_count, phi);
        let s_uv = clamp(uv + disk * 0.11, vec2<f32>(0.01), vec2<f32>(0.99));
        let s_px = clamp(vec2<i32>(s_uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - vec2<i32>(1));
        let s_d = textureLoad(depth_tex, s_px, 0);
        if (s_d <= 1e-6) {
            continue;
        }
        let s_wp = reconstruct_world_pos(s_uv, s_d, frame.inv_view_proj);
        let diff = s_wp - world_pos;
        let dist = length(diff);
        if (dist < 0.08 || dist > 6.5) {
            continue;
        }
        let dir = diff / dist;
        let ndl = max(dot(n, dir), 0.0);
        let s_n = oct_decode(textureLoad(gbuf_normal, s_px, 0).xy);
        let emitter_facing = max(dot(s_n, -dir), 0.15);
        let dist_atten = 1.0 / (1.0 + dist * dist * 0.35);
        let w = ndl * emitter_facing * dist_atten;
        let s_rad = min(textureSampleLevel(prev_hdr_tex, linear_sampler, s_uv, 0.0).rgb, vec3<f32>(8.0));
        bounce_sum += s_rad * w;
        weight_sum += 1.0;
    }

    return bounce_sum / max(weight_sum, 1.0) * 1.45;
}

@compute @workgroup_size(8, 8, 1)
fn cs_deferred_lighting(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hdr_out);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    let px = vec2<i32>(gid.xy);
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
    let depth = textureLoad(depth_tex, px, 0);

    // Sky background (Reversed-Z empty depth == 0.0)
    if (depth <= 1e-6) {
        let far_wp = reconstruct_world_pos(uv, 1e-4, frame.inv_view_proj);
        let ray_dir = normalize(far_wp - frame.camera_pos.xyz);
        var sky = vec3<f32>(0.0);
        if (frame.fx_flags.y == 0u) {
            sky = evaluate_fast_sky(ray_dir, frame.sun_dir_intensity.xyz, frame.sun_dir_intensity.w, true);
        } else {
            sky = evaluate_physical_sky(
                ray_dir,
                frame.sun_dir_intensity.xyz,
                frame.sun_dir_intensity.w,
                frame.sun_color_turbidity.w,
                true,
            );
        }
        textureStore(hdr_out, px, vec4<f32>(sky, 1.0));
        return;
    }

    // Unpack G-Buffer
    let g0 = textureLoad(gbuf_albedo, px, 0);
    let g1 = textureLoad(gbuf_normal, px, 0);
    let g2 = textureLoad(gbuf_emissive, px, 0);
    let motion = textureLoad(gbuf_motion, px, 0).xy;

    let albedo = g0.rgb * g0.rgb; // Decode sqrt perceptual packing
    let metallic = g0.a;
    let n = oct_decode(g1.xy);
    let roughness = clamp(g1.z, 0.03, 0.99);
    let clearcoat = g1.w;
    let emissive = g2.rgb;
    let cavity = g2.a;

    let world_pos = reconstruct_world_pos(uv, depth, frame.inv_view_proj);
    let view_pos = (frame.view * vec4<f32>(world_pos, 1.0)).xyz;
    let view_depth = max(-view_pos.z, 0.05);
    let to_cam = frame.camera_pos.xyz - world_pos;
    let cam_dist = length(to_cam);
    let v = to_cam / max(cam_dist, 1e-5);
    let n_dot_v = max(dot(n, v), 1e-4);

    let brdf = textureSampleLevel(brdf_lut, linear_sampler, vec2<f32>(n_dot_v, roughness), 0.0);

    // 1) Shadow Visibility (RT BVH vs PCSS 4-Cascade vs PCF vs Fake)
    let rt_rs = textureSampleLevel(rt_refl_shadow_tex, linear_sampler, uv, 0.0);
    var shadow = 1.0;
    if (frame.lighting_flags.x == 5u) {
        shadow = clamp(rt_rs.a, 0.0, 1.0);
    } else {
        shadow = sample_csm_shadow(
            world_pos,
            n,
            view_depth,
            vec2<f32>(gid.xy),
            frame,
            shadow_map,
            shadow_sampler,
        );
    }

    // 2) Direct Sun PBR
    let sun_dir = frame.sun_dir_intensity.xyz;
    let sun_rad = frame.sun_color_turbidity.rgb * frame.sun_dir_intensity.w * 0.25;
    var radiance = evaluate_pbr_direct(
        n,
        v,
        sun_dir,
        albedo,
        metallic,
        roughness,
        clearcoat,
        0.06,
        brdf.z,
    ) * sun_rad * shadow;

    // 3) Point Lights
    let light_count = min(frame.post_flags.z, 8u);
    for (var i = 0u; i < light_count; i++) {
        let lp = frame.point_lights_pos_rad[i];
        let lc = frame.point_lights_col_int[i];
        let to_l = lp.xyz - world_pos;
        let l_dist = length(to_l);
        if (l_dist < lp.w) {
            let l_dir = to_l / max(l_dist, 1e-4);
            let atten = point_light_attenuation(l_dist, lp.w);
            radiance += evaluate_pbr_direct(
                n,
                v,
                l_dir,
                albedo,
                metallic,
                roughness,
                clearcoat,
                0.06,
                brdf.z,
            ) * lc.rgb * lc.w * atten;
        }
    }

    // 4) Ambient Occlusion (GTAO / SSAO / Analytical Fake) + Jimenez Multi-Bounce AO
    var ao_scalar = 1.0;
    let ao_mode = frame.lighting_flags.y;
    if (ao_mode == 1u) {
        ao_scalar = evaluate_fake_analytical_ao(world_pos, n, cavity, frame.lighting_params.x);
    } else if (ao_mode >= 2u) {
        let sampled_ao = textureSampleLevel(ao_tex, linear_sampler, uv, 0.0).x;
        ao_scalar = clamp(sampled_ao * mix(1.0, cavity, 0.55), 0.04, 1.0);
    }
    let ao_rgb = select(vec3<f32>(ao_scalar), multi_bounce_ao(ao_scalar, albedo), frame.post_flags.y != 0u);

    // 5) Indirect Diffuse Global Illumination (RT 1-Bounce GI vs SSGI vs L2 SH)
    let sh_irr = evaluate_sh_l2(n, frame.sh_irradiance);
    var gi_irr = sh_irr;
    let gi_mode = frame.lighting_flags.z;
    if (gi_mode == 2u) {
        let rt_gi = textureSampleLevel(rt_gi_tex, linear_sampler, uv, 0.0).rgb;
        gi_irr = mix(sh_irr * 0.35, rt_gi, 0.85) + sh_irr * 0.15;
    } else if (gi_mode == 1u && (frame.post_flags.w & 8u) != 0u) {
        let ssgi = trace_ssgi(world_pos, n, uv, vec2<f32>(gid.xy), vec2<i32>(dims));
        gi_irr = sh_irr * 0.65 + ssgi;
    }

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f_ibl = fresnel_schlick_roughness(n_dot_v, f0, roughness);
    let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);
    let diffuse_indirect = kd_ibl * albedo * gi_irr * frame.lighting_params.z * ao_rgb;

    // 6) Reflections (Compute BVH RT vs Hi-Z SSR vs Sky IBL vs Fake Fresnel MatCap)
    let r = reflect(-v, n);
    var spec_env = sample_sky_prefiltered(r, roughness, frame);
    let refl_mode = frame.lighting_flags.w;
    if (refl_mode == 0u) {
        let horiz = smoothstep(-0.15, 0.25, r.y);
        let warm_band = exp(-abs(r.y) * 5.0) * frame.sun_color_turbidity.rgb * 0.7;
        spec_env = (mix(vec3<f32>(0.10, 0.10, 0.12), vec3<f32>(0.35, 0.52, 0.78), horiz) + warm_band)
            * (frame.sun_dir_intensity.w * 0.055);
    } else if (refl_mode == 2u && (frame.post_flags.w & 8u) != 0u) {
        let ssr = trace_ssr(world_pos, r, roughness, vec2<f32>(gid.xy), vec2<i32>(dims));
        spec_env = mix(spec_env, ssr.rgb, ssr.a);
    } else if (refl_mode == 3u) {
        spec_env = mix(rt_rs.rgb, spec_env, roughness * roughness * 0.35);
    }

    let ms = kulla_conty_multiscatter_factor(f0, brdf.z);
    let spec_indirect = spec_env * (f0 * brdf.x + vec3<f32>(brdf.y)) * ms * frame.lighting_params.w * mix(0.32, 1.0, ao_scalar);

    // Clearcoat specular reflection (polished obsidian floor & lacquered ceramic!)
    var cc_indirect = vec3<f32>(0.0);
    if (clearcoat > 0.01) {
        let cc_f = fresnel_schlick_roughness(n_dot_v, vec3<f32>(0.04), 0.06).x * clearcoat;
        cc_indirect = spec_env * cc_f * mix(0.45, 1.0, ao_scalar);
    }

    radiance += diffuse_indirect + spec_indirect + cc_indirect + emissive;

    // Cheap Fake Aerial Perspective when VolumetricMode == FakeHaloAerial
    if (frame.fx_flags.x == 1u) {
        radiance += evaluate_fake_volumetric_aerial(-v, cam_dist, world_pos.y, frame);
    }

    // Diagnostic Debug Views (1..10)
    let dbg = frame.fx_flags.w;
    if (dbg == 1u) {
        radiance = albedo;
    } else if (dbg == 2u) {
        radiance = n * 0.5 + 0.5;
    } else if (dbg == 3u) {
        radiance = vec3<f32>(roughness, metallic, clearcoat);
    } else if (dbg == 4u) {
        let d_vis = clamp(1.0 - view_depth / 35.0, 0.0, 1.0);
        radiance = vec3<f32>(d_vis * d_vis);
    } else if (dbg == 5u) {
        radiance = ao_rgb;
    } else if (dbg == 6u) {
        radiance = spec_indirect + cc_indirect;
    } else if (dbg == 7u) {
        radiance = gi_irr * 0.65;
    } else if (dbg == 9u) {
        radiance = vec3<f32>(abs(motion.x) * 40.0, abs(motion.y) * 40.0, 0.05);
    } else if (dbg == 10u) {
        let c_idx = select_cascade(view_depth, frame.cascade_splits, u32(max(frame.volumetric_params.w, 1.0)));
        var tint = vec3<f32>(0.2, 0.9, 0.3);
        if (c_idx == 1) { tint = vec3<f32>(0.9, 0.85, 0.2); }
        else if (c_idx == 2) { tint = vec3<f32>(0.95, 0.45, 0.15); }
        else if (c_idx >= 3) { tint = vec3<f32>(0.9, 0.15, 0.35); }
        radiance = mix(radiance * 0.35, tint * (0.25 + 0.75 * shadow), 0.7);
    }

    textureStore(hdr_out, px, vec4<f32>(radiance, 1.0));
}
