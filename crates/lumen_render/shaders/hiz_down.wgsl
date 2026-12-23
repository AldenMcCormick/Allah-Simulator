// Compute Hi-Z 2x2 Conservative Min-Depth Downsample (Reversed-Z).

@group(0) @binding(0) var src_mip: texture_2d<f32>;
@group(0) @binding(1) var dst_down_mip: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(dst_down_mip);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) {
        return;
    }
    let src_dims = vec2<i32>(textureDimensions(src_mip));
    let base = vec2<i32>(gid.xy) * 2;
    let p00 = clamp(base, vec2<i32>(0), src_dims - vec2<i32>(1));
    let p10 = clamp(base + vec2<i32>(1, 0), vec2<i32>(0), src_dims - vec2<i32>(1));
    let p01 = clamp(base + vec2<i32>(0, 1), vec2<i32>(0), src_dims - vec2<i32>(1));
    let p11 = clamp(base + vec2<i32>(1, 1), vec2<i32>(0), src_dims - vec2<i32>(1));

    let d00 = textureLoad(src_mip, p00, 0).x;
    let d10 = textureLoad(src_mip, p10, 0).x;
    let d01 = textureLoad(src_mip, p01, 0).x;
    let d11 = textureLoad(src_mip, p11, 0).x;

    let min_d = min(min(d00, d10), min(d01, d11));
    textureStore(dst_down_mip, vec2<i32>(gid.xy), vec4<f32>(min_d, 0.0, 0.0, 0.0));
}
