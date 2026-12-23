// Temporal Anti-Aliasing (TAA):
// - Closest-depth 3x3 velocity dilation (prevents thin-edge ghosting!)
// - 5-tap Catmull-Rom sharp history sampling (prevents TAA blur!)
// - 3x3 YCoCg variance clipping (Salvi 2016)

#include "common.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(0) @binding(1) var curr_hdr: texture_2d<f32>;
@group(0) @binding(2) var hist_hdr: texture_2d<f32>;
@group(0) @binding(3) var depth_tex: texture_depth_2d;
@group(0) @binding(4) var motion_tex: texture_2d<f32>;
@group(0) @binding(5) var linear_sampler: sampler;
@group(0) @binding(6) var taa_out: texture_storage_2d<rgba16float, write>;

// 5-tap Catmull-Rom bicubic filter (Jorge Jimenez / Filmic SMAA)
fn sample_catmull_rom(tex: texture_2d<f32>, uv: vec2<f32>, tex_size: vec2<f32>) -> vec3<f32> {
    let sample_pos = uv * tex_size;
    let tex_pos1 = floor(sample_pos - 0.5) + 0.5;
    let f = sample_pos - tex_pos1;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);

    let w12 = w1 + w2;
    let offset12 = w2 / max(w12, vec2<f32>(1e-5));

    let inv_size = 1.0 / tex_size;
    let tc0 = clamp((tex_pos1 - 1.0) * inv_size, vec2<f32>(0.0), vec2<f32>(1.0));
    let tc3 = clamp((tex_pos1 + 2.0) * inv_size, vec2<f32>(0.0), vec2<f32>(1.0));
    let tc12 = clamp((tex_pos1 + offset12) * inv_size, vec2<f32>(0.0), vec2<f32>(1.0));

    var result = vec3<f32>(0.0);
    result += textureSampleLevel(tex, linear_sampler, vec2<f32>(tc12.x, tc0.y), 0.0).rgb * (w12.x * w0.y);
    result += textureSampleLevel(tex, linear_sampler, vec2<f32>(tc0.x, tc12.y), 0.0).rgb * (w0.x * w12.y);
    result += textureSampleLevel(tex, linear_sampler, vec2<f32>(tc12.x, tc12.y), 0.0).rgb * (w12.x * w12.y);
    result += textureSampleLevel(tex, linear_sampler, vec2<f32>(tc3.x, tc12.y), 0.0).rgb * (w3.x * w12.y);
    result += textureSampleLevel(tex, linear_sampler, vec2<f32>(tc12.x, tc3.y), 0.0).rgb * (w12.x * w3.y);
    return max(result, vec3<f32>(0.0));
}

fn karis_tonemap_luma(c: vec3<f32>) -> vec3<f32> {
    return c / (1.0 + luminance(c));
}

fn karis_untonemap_luma(c: vec3<f32>) -> vec3<f32> {
    return c / max(1.0 - luminance(c), 1e-3);
}

@compute @workgroup_size(8, 8, 1)
fn cs_taa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(taa_out));
    if (i32(gid.x) >= dims.x || i32(gid.y) >= dims.y) {
        return;
    }

    let p = vec2<i32>(gid.xy);
    let curr_raw = textureLoad(curr_hdr, p, 0).rgb;

    // Pass-through when TAA is disabled or on first frame / resize reset
    if (frame.post_flags.x != 2u || (frame.post_flags.w & 8u) == 0u || frame.fx_flags.w != 0u) {
        textureStore(taa_out, p, vec4<f32>(curr_raw, 1.0));
        return;
    }

    // 1) Closest-depth velocity dilation (Reversed-Z: largest depth = closest to camera)
    var best_d = -1.0;
    var best_p = p;
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);

    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = clamp(p + vec2<i32>(dx, dy), vec2<i32>(0), dims - vec2<i32>(1));
            let d = textureLoad(depth_tex, q, 0);
            if (d > best_d) {
                best_d = d;
                best_p = q;
            }
            let c_tm = rgb_to_ycocg(karis_tonemap_luma(textureLoad(curr_hdr, q, 0).rgb));
            m1 += c_tm;
            m2 += c_tm * c_tm;
        }
    }

    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
    let motion = textureLoad(motion_tex, best_p, 0).xy;
    let prev_uv = uv + motion;

    if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
        textureStore(taa_out, p, vec4<f32>(curr_raw, 1.0));
        return;
    }

    // 2) Variance clipping in YCoCg space
    let mean = m1 / 9.0;
    let variance = max(m2 / 9.0 - mean * mean, vec3<f32>(0.0));
    let stddev = sqrt(variance);
    let gamma = 1.25;
    let box_min = mean - stddev * gamma;
    let box_max = mean + stddev * gamma;

    let hist_raw = sample_catmull_rom(hist_hdr, prev_uv, vec2<f32>(dims));
    let hist_ycocg = clamp(rgb_to_ycocg(karis_tonemap_luma(hist_raw)), box_min, box_max);
    let curr_ycocg = rgb_to_ycocg(karis_tonemap_luma(curr_raw));

    // Adaptive blend weight: slightly higher current weight under rapid motion
    let speed = length(motion * vec2<f32>(dims));
    let alpha = clamp(mix(0.08, 0.24, clamp(speed * 0.12, 0.0, 1.0)), 0.06, 0.30);

    let resolved_tm = ycocg_to_rgb(mix(hist_ycocg, curr_ycocg, alpha));
    let resolved = max(karis_untonemap_luma(resolved_tm), vec3<f32>(0.0));
    textureStore(taa_out, p, vec4<f32>(resolved, 1.0));
}
