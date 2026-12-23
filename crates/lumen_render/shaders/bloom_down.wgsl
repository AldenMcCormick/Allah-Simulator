// Call of Duty: Advanced Warfare 13-Tap Downsample with Karis Average (firefly suppression!).

#include "common.wgsl"

struct BloomParams {
    threshold: f32,
    is_first_mip: u32,
    filter_radius: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: BloomParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var dst_tex: texture_storage_2d<rgba16float, write>;

fn karis_weight(c: vec3<f32>) -> f32 {
    return 1.0 / (1.0 + max(luminance(c), 0.0));
}

fn soft_threshold(c: vec3<f32>, thresh: f32) -> vec3<f32> {
    let br = max(c.r, max(c.g, c.b));
    let knee = thresh * 0.5 + 1e-4;
    let soft = clamp(br - thresh + knee, 0.0, 2.0 * knee);
    let contrib = max(br - thresh, (soft * soft) / (4.0 * knee)) / max(br, 1e-5);
    return max(c * contrib, vec3<f32>(0.0));
}

@compute @workgroup_size(8, 8, 1)
fn cs_bloom_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(dst_tex);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) {
        return;
    }

    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dst_dims);
    let src_dims = vec2<f32>(textureDimensions(src_tex));
    let d = 1.0 / max(src_dims, vec2<f32>(1.0));

    let a = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-2.0, 2.0) * d, 0.0).rgb;
    let b = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(0.0, 2.0) * d, 0.0).rgb;
    let c = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(2.0, 2.0) * d, 0.0).rgb;
    let e = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-2.0, 0.0) * d, 0.0).rgb;
    let f = textureSampleLevel(src_tex, linear_sampler, uv, 0.0).rgb;
    let g = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(2.0, 0.0) * d, 0.0).rgb;
    let h = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-2.0, -2.0) * d, 0.0).rgb;
    let i = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(0.0, -2.0) * d, 0.0).rgb;
    let j = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(2.0, -2.0) * d, 0.0).rgb;

    let k = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-1.0, 1.0) * d, 0.0).rgb;
    let l = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(1.0, 1.0) * d, 0.0).rgb;
    let m = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-1.0, -1.0) * d, 0.0).rgb;
    let n = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(1.0, -1.0) * d, 0.0).rgb;

    var out_col = vec3<f32>(0.0);
    if (params.is_first_mip != 0u) {
        let g0 = soft_threshold((a + b + e + f) * 0.25, params.threshold);
        let g1 = soft_threshold((b + c + f + g) * 0.25, params.threshold);
        let g2 = soft_threshold((e + f + h + i) * 0.25, params.threshold);
        let g3 = soft_threshold((f + g + i + j) * 0.25, params.threshold);
        let g4 = soft_threshold((k + l + m + n) * 0.25, params.threshold);

        let w0 = karis_weight(g0) * 0.125;
        let w1 = karis_weight(g1) * 0.125;
        let w2 = karis_weight(g2) * 0.125;
        let w3 = karis_weight(g3) * 0.125;
        let w4 = karis_weight(g4) * 0.5;
        out_col = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-4);
    } else {
        out_col = f * 0.125;
        out_col += (a + c + h + j) * 0.03125;
        out_col += (b + e + g + i) * 0.0625;
        out_col += (k + l + m + n) * 0.125;
    }

    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(max(out_col, vec3<f32>(0.0)), 1.0));
}
