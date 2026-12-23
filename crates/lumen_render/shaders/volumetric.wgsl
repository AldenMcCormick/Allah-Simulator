// Volumetric God Rays & Atmospheric Scattering Compute Pass:
// - Mode 3 (TemporalRaymarched): Half-res raymarched volumetric shafts through CSM with
//   Henyey-Greenstein anisotropic forward scattering, Beer-Lambert transmittance, exponential
//   height fog, IGN ray jitter, and temporal reprojection accumulation!
// - Mode 2 (ScreenSpaceGodRays): Fast radial crepuscular light shafts (GPU Gems 3 + IGN).

#include "common.wgsl"
#include "noise.wgsl"
#include "brdf.wgsl"
#include "atmosphere.wgsl"
#include "shadows_common.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var shadow_map: texture_depth_2d_array;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;
@group(0) @binding(4) var hist_vol: texture_2d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var vol_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_volumetric(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_dims = textureDimensions(vol_out);
    if (gid.x >= out_dims.x || gid.y >= out_dims.y) {
        return;
    }

    let mode = frame.fx_flags.x;
    if (mode < 2u) {
        textureStore(vol_out, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let depth_dims = vec2<i32>(textureDimensions(depth_tex));
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(out_dims);
    let d_px = clamp(vec2<i32>(uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - vec2<i32>(1));
    let depth = textureLoad(depth_tex, d_px, 0);

    let jitter = interleaved_gradient_noise(vec2<f32>(gid.xy), frame.resolution_time.w);
    let sun_dir = frame.sun_dir_intensity.xyz;
    let density_scale = frame.volumetric_params.x;
    let g = clamp(frame.volumetric_params.y, 0.1, 0.92);

    var scatter_rgb = vec3<f32>(0.0);
    var transmittance = 1.0;

    if (mode == 2u) {
        // Screen-Space Radial Crepuscular God Rays (fast Medium-tier fallback!)
        let sun_world = frame.camera_pos.xyz + sun_dir * 100.0;
        let sun_clip = frame.unjittered_view_proj * vec4<f32>(sun_world, 1.0);
        if (sun_clip.w > 0.01) {
            let sun_ndc = sun_clip.xy / sun_clip.w;
            let sun_uv = vec2<f32>(sun_ndc.x * 0.5 + 0.5, 0.5 - sun_ndc.y * 0.5);
            let delta = (sun_uv - uv) * 0.85;
            let samples = 20u;
            let step_uv = delta / f32(samples);
            var cur_uv = uv + step_uv * jitter;
            var decay = 1.0;
            var accum = 0.0;

            for (var i = 0u; i < samples; i++) {
                let s_uv = clamp(cur_uv, vec2<f32>(0.001), vec2<f32>(0.999));
                let s_px = clamp(vec2<i32>(s_uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - vec2<i32>(1));
                let s_d = textureLoad(depth_tex, s_px, 0);
                // Sky pixels (Reversed-Z depth == 0) act as unoccluded light sources!
                let is_sky = select(0.0, 1.0, s_d <= 1e-5);
                accum += is_sky * decay;
                decay *= 0.93;
                cur_uv += step_uv;
            }

            let far_wp = reconstruct_world_pos(uv, 1e-4, frame.inv_view_proj);
            let ray_dir = normalize(far_wp - frame.camera_pos.xyz);
            let phase = henyey_greenstein(dot(ray_dir, sun_dir), g);
            let shaft = (accum / f32(samples)) * density_scale * (0.25 + phase * 1.45);
            scatter_rgb = frame.sun_color_turbidity.rgb * shaft * (frame.sun_dir_intensity.w * 0.055);
        }
    } else {
        // Mode 3: Full Temporal Raymarched Volumetric God Rays through Cascaded Shadow Maps!
        let end_wp = select(
            reconstruct_world_pos(uv, depth, frame.inv_view_proj),
            reconstruct_world_pos(uv, 1e-4, frame.inv_view_proj),
            depth <= 1e-6,
        );
        let to_end = end_wp - frame.camera_pos.xyz;
        let raw_dist = length(to_end);
        let ray_dir = to_end / max(raw_dist, 1e-5);
        let max_march = select(min(raw_dist, 36.0), 36.0, depth <= 1e-6);

        let steps = clamp(u32(frame.volumetric_params.z), 8u, 40u);
        let step_len = max_march / f32(steps);
        let cos_theta = dot(ray_dir, sun_dir);
        let phase = henyey_greenstein(cos_theta, g);
        let sun_scatter_color = frame.sun_color_turbidity.rgb * frame.sun_dir_intensity.w * 0.085;
        let ambient_fog_color = evaluate_sh_l2(vec3<f32>(0.0, 1.0, 0.0), frame.sh_irradiance) * 0.015;

        // Sigma extinction & scattering coefficients tuned for dramatic cathedral-style shafts
        let base_sigma = density_scale * 0.014;

        for (var i = 0u; i < steps; i++) {
            let t = (f32(i) + jitter) * step_len;
            let sample_pos = frame.camera_pos.xyz + ray_dir * t;
            // Concentrate warm sanctuary dust shafts inside the colonnade volume
            let h_density = exp(-max(sample_pos.y - 1.0, 0.0) * 0.11);
            let sigma = base_sigma * (0.28 + 0.92 * h_density);

            let view_z = t * max(dot(ray_dir, normalize(frame.view[2].xyz * -1.0)), 0.25);
            let vis = sample_csm_volumetric(sample_pos, view_z, frame, shadow_map, shadow_sampler);

            let step_scatter = (sun_scatter_color * (0.18 + phase * 4.4) * vis + ambient_fog_color) * sigma;
            let step_trans = exp(-sigma * step_len);
            // Energy-conserving analytical integration across step (Sebastien Hillaire, Frostbite)
            let integ = (step_scatter - step_scatter * step_trans) / max(sigma, 1e-5);
            scatter_rgb += transmittance * integ;
            transmittance *= step_trans;
            if (transmittance < 0.08) {
                break;
            }
        }
    }

    var result = vec4<f32>(min(scatter_rgb, vec3<f32>(6.0)), clamp(transmittance, 0.05, 1.0));

    // Temporal accumulation makes 20 jittered steps look as smooth as 160 steps!
    if ((frame.post_flags.w & 8u) != 0u) {
        let reprj_wp = select(
            reconstruct_world_pos(uv, depth, frame.inv_view_proj),
            frame.camera_pos.xyz + normalize(reconstruct_world_pos(uv, 1e-4, frame.inv_view_proj) - frame.camera_pos.xyz) * 28.0,
            depth <= 1e-6,
        );
        let prev_clip = frame.prev_view_proj * vec4<f32>(reprj_wp, 1.0);
        if (prev_clip.w > 0.01) {
            let prev_ndc = prev_clip.xy / prev_clip.w;
            let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            if (prev_uv.x >= 0.0 && prev_uv.x <= 1.0 && prev_uv.y >= 0.0 && prev_uv.y <= 1.0) {
                let hist = textureSampleLevel(hist_vol, linear_sampler, prev_uv, 0.0);
                result = mix(result, hist, 0.82);
            }
        }
    }

    textureStore(vol_out, vec2<i32>(gid.xy), result);
}
