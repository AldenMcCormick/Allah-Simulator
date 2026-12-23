// Depth-Aware Separable Bilateral Denoise for GTAO / SSAO.

struct BlurParams {
    direction: vec2<i32>,
    _pad: vec2<i32>,
};

@group(0) @binding(0) var<uniform> blur: BlurParams;
@group(0) @binding(1) var src_ao: texture_2d<f32>;
@group(0) @binding(2) var dst_ao: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_gtao_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<i32>(textureDimensions(dst_ao));
    if (i32(gid.x) >= dims.x || i32(gid.y) >= dims.y) {
        return;
    }

    let center = textureLoad(src_ao, vec2<i32>(gid.xy), 0);
    let center_ao = center.x;
    let center_z = max(center.y, 0.01);

    let weights = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    var sum_ao = center_ao * weights[0];
    var sum_w = weights[0];

    for (var i = 1; i < 5; i++) {
        let off = blur.direction * i;
        let p_pos = clamp(vec2<i32>(gid.xy) + off, vec2<i32>(0), dims - vec2<i32>(1));
        let p_neg = clamp(vec2<i32>(gid.xy) - off, vec2<i32>(0), dims - vec2<i32>(1));

        let s_pos = textureLoad(src_ao, p_pos, 0);
        let s_neg = textureLoad(src_ao, p_neg, 0);

        let dz_pos = abs(s_pos.y - center_z) / center_z;
        let dz_neg = abs(s_neg.y - center_z) / center_z;

        let w_pos = weights[i] * exp(-dz_pos * 18.0);
        let w_neg = weights[i] * exp(-dz_neg * 18.0);

        sum_ao += s_pos.x * w_pos + s_neg.x * w_neg;
        sum_w += w_pos + w_neg;
    }

    let out_ao = sum_ao / max(sum_w, 1e-4);
    textureStore(dst_ao, vec2<i32>(gid.xy), vec4<f32>(out_ao, center.y, 0.0, 1.0));
}
