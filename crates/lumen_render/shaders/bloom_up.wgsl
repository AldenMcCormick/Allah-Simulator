// 9-Tap Tent Filter Dual-Kawase Bloom Upsample (energy-conserving additive blend).

struct BloomUpParams {
    filter_radius: f32,
    blend_weight: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: BloomUpParams;
@group(0) @binding(1) var low_mip: texture_2d<f32>;
@group(0) @binding(2) var high_mip: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var dst_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_bloom_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(dst_tex);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) {
        return;
    }

    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dst_dims);
    let low_dims = vec2<f32>(textureDimensions(low_mip));
    let d = params.filter_radius / max(low_dims, vec2<f32>(1.0));

    let a = textureSampleLevel(low_mip, linear_sampler, uv + vec2<f32>(-d.x, d.y), 0.0).rgb;
    let b = textureSampleLevel(low_mip, linear_sampler, uv + vec2<f32>(0.0, d.y), 0.0).rgb;
    let c = textureSampleLevel(low_mip, linear_sampler, uv + vec2<f32>(d.x, d.y), 0.0).rgb;
    let e = textureSampleLevel(low_mip, linear_sampler, uv + vec2<f32>(-d.x, 0.0), 0.0).rgb;
    let f = textureSampleLevel(low_mip, linear_sampler, uv, 0.0).rgb;
    let g = textureSampleLevel(low_mip, linear_sampler, uv + vec2<f32>(d.x, 0.0), 0.0).rgb;
    let h = textureSampleLevel(low_mip, linear_sampler, uv + vec2<f32>(-d.x, -d.y), 0.0).rgb;
    let i = textureSampleLevel(low_mip, linear_sampler, uv + vec2<f32>(0.0, -d.y), 0.0).rgb;
    let j = textureSampleLevel(low_mip, linear_sampler, uv + vec2<f32>(d.x, -d.y), 0.0).rgb;

    let tent = (f * 4.0 + (b + e + g + i) * 2.0 + (a + c + h + j)) * (1.0 / 16.0);
    let high = textureLoad(high_mip, vec2<i32>(gid.xy), 0).rgb;
    let blended = high + tent * params.blend_weight;
    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(blended, 1.0));
}
