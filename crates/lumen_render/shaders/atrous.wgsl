// SVGF-Inspired Edge-Stopping À-Trous Wavelet Denoiser for RT Reflections, RT Shadows & RT GI.
// Preserves crisp geometric normal & depth edges while rapidly converging 1-SPP raytracing!

#include "common.wgsl"

struct AtrousParams {
    step_size: i32,
    is_gi: u32,
    temporal_blend: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(0) @binding(1) var<uniform> atrous: AtrousParams;
@group(0) @binding(2) var depth_tex: texture_depth_2d;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var gbuf_motion: texture_2d<f32>;
@group(0) @binding(5) var src_signal: texture_2d<f32>;
@group(0) @binding(6) var hist_signal: texture_2d<f32>;
@group(0) @binding(7) var dst_signal: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(dst_signal));
    if (i32(gid.x) >= dims.x || i32(gid.y) >= dims.y) {
        return;
    }

    let p = vec2<i32>(gid.xy);
    let depth_dims = vec2<i32>(textureDimensions(depth_tex));
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
    let g_px = clamp(vec2<i32>(uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - vec2<i32>(1));
    let center_d = textureLoad(depth_tex, g_px, 0);
    let center_val = textureLoad(src_signal, p, 0);

    if (center_d <= 1e-6) {
        textureStore(dst_signal, p, center_val);
        return;
    }

    let center_z = linearize_reversed_z(center_d, frame.camera_pos.w);
    let center_nr = textureLoad(gbuf_normal, g_px, 0);
    let center_n = oct_decode(center_nr.xy);
    let center_rough = clamp(center_nr.z, 0.02, 1.0);
    let center_cc = center_nr.w;
    let eff_rough = select(center_rough, min(center_rough, 0.10), center_cc > 0.45);
    let center_luma = luminance(center_val.rgb);

    // 3x3 B3-spline À-Trous kernel weights
    let kernel = array<f32, 3>(1.0, 2.0 / 3.0, 1.0 / 6.0);
    let step_i = max(atrous.step_size, 1);

    // Mirror-smooth surfaces (roughness < 0.08) have near-zero reflection ray variance;
    // preserve razor-sharp mirror reflections while still denoising soft shadows (.a) and GI!
    let spec_blur_scale = select(smoothstep(0.05, 0.28, eff_rough), 1.0, atrous.is_gi != 0u);

    var sum_rgb = center_val.rgb;
    var sum_w_rgb = 1.0;
    var sum_a = center_val.a;
    var sum_w_a = 1.0;

    let sigma_n = select(48.0, 18.0, atrous.is_gi != 0u);
    let sigma_l = select(1.8, 4.5, atrous.is_gi != 0u);

    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            let q = clamp(p + vec2<i32>(dx, dy) * step_i, vec2<i32>(0), dims - vec2<i32>(1));
            let q_uv = (vec2<f32>(q) + 0.5) / vec2<f32>(dims);
            let q_gpx = clamp(vec2<i32>(q_uv * vec2<f32>(depth_dims)), vec2<i32>(0), depth_dims - vec2<i32>(1));
            let q_d = textureLoad(depth_tex, q_gpx, 0);
            if (q_d <= 1e-6) {
                continue;
            }

            let q_z = linearize_reversed_z(q_d, frame.camera_pos.w);
            let q_nr = textureLoad(gbuf_normal, q_gpx, 0);
            let q_n = oct_decode(q_nr.xy);
            let q_val = textureLoad(src_signal, q, 0);

            let w_z = exp(-abs(center_z - q_z) / max(center_z * 0.07, 0.02));
            let w_n = pow(max(dot(center_n, q_n), 0.0), sigma_n);
            let w_l = exp(-abs(center_luma - luminance(q_val.rgb)) / sigma_l);
            let k_w = kernel[abs(dx)] * kernel[abs(dy)];
            let w_geom = k_w * w_z * w_n;
            let w_rgb = w_geom * w_l * spec_blur_scale;

            sum_rgb += q_val.rgb * w_rgb;
            sum_w_rgb += w_rgb;
            sum_a += q_val.a * w_geom;
            sum_w_a += w_geom;
        }
    }

    var filtered = vec4<f32>(
        sum_rgb / max(sum_w_rgb, 1e-4),
        sum_a / max(sum_w_a, 1e-4),
    );

    // Optional temporal accumulation on the first step using exact motion vectors!
    if (atrous.temporal_blend > 0.0 && (frame.post_flags.w & 8u) != 0u) {
        let motion = textureLoad(gbuf_motion, g_px, 0).xy;
        let prev_uv = uv + motion;
        if (prev_uv.x >= 0.0 && prev_uv.x <= 1.0 && prev_uv.y >= 0.0 && prev_uv.y <= 1.0) {
            let prev_p = clamp(vec2<i32>(prev_uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
            let hist = textureLoad(hist_signal, prev_p, 0);
            // Softly clamp history deviation to prevent trailing ghosting on animated centerpiece
            let clamp_hi = filtered * 1.8 + vec4<f32>(0.25);
            let clamp_lo = filtered * 0.35 - vec4<f32>(0.05);
            let clamped_hist = clamp(hist, max(clamp_lo, vec4<f32>(0.0)), clamp_hi);
            filtered = mix(filtered, clamped_hist, atrous.temporal_blend);
        }
    }

    textureStore(dst_signal, p, filtered);
}
