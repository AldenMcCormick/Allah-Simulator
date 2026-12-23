// Ground-Truth Ambient Occlusion (GTAO, Jimenez et al. SIGGRAPH 2016) + SSAO Fallback.
// Integrates screen-space horizon elevation angles per slice with cosine weighting,
// thickness falloff, and IGN temporal slice rotation.

#include "common.wgsl"
#include "noise.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(3) var ao_out: texture_storage_2d<rgba16float, write>;

fn view_pos_from_uv(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let wp = reconstruct_world_pos(uv, depth, frame.inv_view_proj);
    return (frame.view * vec4<f32>(wp, 1.0)).xyz;
}

@compute @workgroup_size(8, 8, 1)
fn cs_gtao(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_dims = textureDimensions(ao_out);
    if (gid.x >= out_dims.x || gid.y >= out_dims.y) {
        return;
    }

    let depth_dims = textureDimensions(depth_tex);
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(out_dims);
    let px = clamp(vec2<i32>(uv * vec2<f32>(depth_dims)), vec2<i32>(0), vec2<i32>(depth_dims) - vec2<i32>(1));
    let depth = textureLoad(depth_tex, px, 0);

    if (depth <= 1e-6) {
        textureStore(ao_out, vec2<i32>(gid.xy), vec4<f32>(1.0, 0.0, 0.0, 1.0));
        return;
    }

    let n_world = oct_decode(textureLoad(gbuf_normal, px, 0).xy);
    let n_view = normalize((frame.view * vec4<f32>(n_world, 0.0)).xyz);
    let pos_v = view_pos_from_uv(uv, depth);
    let view_depth = max(-pos_v.z, 0.05);
    let v = normalize(-pos_v);

    let radius_world = clamp(frame.lighting_params.y, 0.25, 3.5);
    let proj_scale = frame.proj[1][1] * 0.5 * f32(out_dims.y);
    let screen_radius_px = clamp((radius_world * proj_scale) / view_depth, 3.0, 64.0);

    let mode = frame.lighting_flags.y; // 2=SSAO, 3=GTAO_Half, 4=GTAO_Full
    let noise_phi = interleaved_gradient_noise(vec2<f32>(gid.xy), frame.resolution_time.w);
    let noise_step = fract(noise_phi * 13.37 + 0.27);

    var visibility = 0.0;

    if (mode == 2u) {
        // Fast 8-tap hemisphere SSAO
        let inv_dims = 1.0 / vec2<f32>(out_dims);
        var occ = 0.0;
        for (var i = 0u; i < 8u; i++) {
            let disk = vogel_disk_sample(i, 8u, noise_phi * TAU);
            let sample_uv = clamp(uv + disk * screen_radius_px * inv_dims, vec2<f32>(0.001), vec2<f32>(0.999));
            let s_px = clamp(vec2<i32>(sample_uv * vec2<f32>(depth_dims)), vec2<i32>(0), vec2<i32>(depth_dims) - vec2<i32>(1));
            let s_depth = textureLoad(depth_tex, s_px, 0);
            if (s_depth > 1e-6) {
                let s_pos = view_pos_from_uv(sample_uv, s_depth);
                let diff = s_pos - pos_v;
                let dist = length(diff);
                let dir = diff / max(dist, 1e-4);
                let range_check = smoothstep(radius_world * 1.4, radius_world * 0.15, dist);
                let ndot = max(dot(n_view, dir) - 0.12, 0.0);
                occ += ndot * range_check;
            }
        }
        visibility = clamp(1.0 - (occ / 8.0) * 1.65, 0.0, 1.0);
    } else {
        // Full Ground-Truth Ambient Occlusion (horizon-angle slice integration)
        let slice_count = select(3u, 4u, mode == 4u);
        let steps_per_side = select(3u, 4u, mode == 4u);
        let inv_dims = 1.0 / vec2<f32>(out_dims);

        for (var s = 0u; s < slice_count; s++) {
            let angle = ((f32(s) + noise_phi) / f32(slice_count)) * PI;
            let omega = vec2<f32>(cos(angle), sin(angle));
            let dir_v = vec3<f32>(omega.x, -omega.y, 0.0);
            let ortho_dir = dir_v - dot(dir_v, v) * v;
            let axis = normalize(cross(dir_v, v));
            let proj_n = n_view - axis * dot(n_view, axis);
            let proj_n_len = max(length(proj_n), 1e-4);
            let cos_n = clamp(dot(proj_n, v) / proj_n_len, -1.0, 1.0);
            let sign_n = select(-1.0, 1.0, dot(proj_n, ortho_dir) >= 0.0);
            let n_angle = sign_n * acos(cos_n);

            var h_neg = -1.0;
            var h_pos = -1.0;

            for (var step_i = 0u; step_i < steps_per_side; step_i++) {
                let frac = (f32(step_i) + 0.35 + 0.65 * noise_step) / f32(steps_per_side);
                let r_px = max(frac * frac * screen_radius_px, 1.5);
                let uv_off = omega * r_px * inv_dims;

                // Positive side
                let uv_p = clamp(uv + uv_off, vec2<f32>(0.001), vec2<f32>(0.999));
                let px_p = clamp(vec2<i32>(uv_p * vec2<f32>(depth_dims)), vec2<i32>(0), vec2<i32>(depth_dims) - vec2<i32>(1));
                let d_p = textureLoad(depth_tex, px_p, 0);
                if (d_p > 1e-6) {
                    let diff_p = view_pos_from_uv(uv_p, d_p) - pos_v;
                    let dist_p = length(diff_p);
                    let falloff_p = clamp(1.0 - (dist_p / radius_world) * (dist_p / radius_world), 0.0, 1.0);
                    let cos_h = dot(diff_p / max(dist_p, 1e-4), v);
                    h_pos = max(h_pos, mix(-1.0, cos_h, falloff_p));
                }

                // Negative side
                let uv_m = clamp(uv - uv_off, vec2<f32>(0.001), vec2<f32>(0.999));
                let px_m = clamp(vec2<i32>(uv_m * vec2<f32>(depth_dims)), vec2<i32>(0), vec2<i32>(depth_dims) - vec2<i32>(1));
                let d_m = textureLoad(depth_tex, px_m, 0);
                if (d_m > 1e-6) {
                    let diff_m = view_pos_from_uv(uv_m, d_m) - pos_v;
                    let dist_m = length(diff_m);
                    let falloff_m = clamp(1.0 - (dist_m / radius_world) * (dist_m / radius_world), 0.0, 1.0);
                    let cos_h = dot(diff_m / max(dist_m, 1e-4), v);
                    h_neg = max(h_neg, mix(-1.0, cos_h, falloff_m));
                }
            }

            let h1 = n_angle + max(-acos(clamp(h_neg, -1.0, 1.0)) - n_angle, -0.5 * PI);
            let h2 = n_angle + min(acos(clamp(h_pos, -1.0, 1.0)) - n_angle, 0.5 * PI);

            let arc1 = -cos(2.0 * h1 - n_angle) + cos_n + 2.0 * h1 * sin(n_angle);
            let arc2 = -cos(2.0 * h2 - n_angle) + cos_n + 2.0 * h2 * sin(n_angle);
            visibility += proj_n_len * 0.25 * (arc1 + arc2);
        }
        visibility = clamp(visibility / f32(slice_count), 0.0, 1.0);
    }

    let ao_final = pow(clamp(visibility, 0.02, 1.0), max(frame.lighting_params.x, 0.1));
    // Store AO in .x, linear view depth in .y for edge-aware bilateral denoise
    textureStore(ao_out, vec2<i32>(gid.xy), vec4<f32>(ao_final, view_depth, 0.0, 1.0));
}
