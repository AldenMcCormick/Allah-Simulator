// Compute Hi-Z Mip 0 Copy from Depth32Float (Reversed-Z).

@group(0) @binding(0) var src_depth: texture_depth_2d;
@group(0) @binding(1) var dst_mip: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(dst_mip);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) {
        return;
    }
    let src_dims = textureDimensions(src_depth);
    let src_p = min(gid.xy, src_dims - vec2<u32>(1u));
    let d = textureLoad(src_depth, vec2<i32>(src_p), 0);
    textureStore(dst_mip, vec2<i32>(gid.xy), vec4<f32>(d, 0.0, 0.0, 0.0));
}
