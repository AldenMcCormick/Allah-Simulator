// GPU Compute Frustum + Hi-Z Occlusion Culling -> DrawIndexedIndirectArgs.
// Eliminates invisible geometry on the GPU before vertex shading!

struct CullUniform {
    view_proj: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    params: vec4<u32>, // x = instance_count, y = hi_z_enabled, z = hiz_mip_count, w = hiz_width
    hiz_dims: vec4<f32>, // xy = hiz base dims
};

struct CullInstance {
    aabb_min: vec4<f32>, // xyz = min, w = index_count
    aabb_max: vec4<f32>, // xyz = max, w = first_index
    sphere: vec4<f32>,   // xyz = center, w = radius
    draw_meta: vec4<u32>, // x = base_vertex, y = first_instance, z = flags, w = pad
};

struct DrawIndexedIndirect {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> cull_u: CullUniform;
@group(0) @binding(1) var<storage, read> instances: array<CullInstance>;
@group(0) @binding(2) var<storage, read_write> indirect_args: array<DrawIndexedIndirect>;
@group(0) @binding(3) var hiz_tex: texture_2d<f32>;

@compute @workgroup_size(64, 1, 1)
fn cs_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= cull_u.params.x) {
        return;
    }

    let inst = instances[idx];
    let center = inst.sphere.xyz;
    let radius = inst.sphere.w;

    // 1) Frustum sphere culling against 5 active Reversed-Z planes (L, R, B, T, Near)
    var visible = true;
    for (var p = 0u; p < 5u; p++) {
        let plane = cull_u.frustum_planes[p];
        if (dot(plane.xyz, center) + plane.w < -radius) {
            visible = false;
            break;
        }
    }

    // 2) Conservative Hi-Z Occlusion Culling (previous frame's Reversed-Z min-depth pyramid)
    if (visible && cull_u.params.y != 0u && cull_u.params.z > 0u) {
        let mn = inst.aabb_min.xyz;
        let mx = inst.aabb_max.xyz;
        var uv_min = vec2<f32>(1.0);
        var uv_max = vec2<f32>(0.0);
        var max_z = 0.0;
        var crosses_near = false;

        for (var i = 0u; i < 8u; i++) {
            let corner = vec3<f32>(
                select(mn.x, mx.x, (i & 1u) != 0u),
                select(mn.y, mx.y, (i & 2u) != 0u),
                select(mn.z, mx.z, (i & 4u) != 0u),
            );
            let clip = cull_u.view_proj * vec4<f32>(corner, 1.0);
            if (clip.w <= 0.15) {
                crosses_near = true;
                break;
            }
            let ndc = clip.xyz / clip.w;
            let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            uv_min = min(uv_min, uv);
            uv_max = max(uv_max, uv);
            max_z = max(max_z, ndc.z);
        }

        if (!crosses_near) {
            uv_min = clamp(uv_min, vec2<f32>(0.0), vec2<f32>(1.0));
            uv_max = clamp(uv_max, vec2<f32>(0.0), vec2<f32>(1.0));
            let rect_px = (uv_max - uv_min) * cull_u.hiz_dims.xy;
            let max_dim = max(rect_px.x, rect_px.y);
            let mip = clamp(i32(ceil(log2(max(max_dim, 1.0)))), 0, i32(cull_u.params.z) - 1);
            let mip_dims = vec2<i32>(textureDimensions(hiz_tex, mip));
            let p0 = clamp(vec2<i32>(uv_min * vec2<f32>(mip_dims)), vec2<i32>(0), mip_dims - vec2<i32>(1));
            let p1 = clamp(vec2<i32>(uv_max * vec2<f32>(mip_dims)), vec2<i32>(0), mip_dims - vec2<i32>(1));

            let d00 = textureLoad(hiz_tex, p0, mip).x;
            let d10 = textureLoad(hiz_tex, vec2<i32>(p1.x, p0.y), mip).x;
            let d01 = textureLoad(hiz_tex, vec2<i32>(p0.x, p1.y), mip).x;
            let d11 = textureLoad(hiz_tex, p1, mip).x;
            // In Reversed-Z, smaller depth = farther away. Min across footprint is farthest occluder!
            let farthest_occluder = min(min(d00, d10), min(d01, d11));
            if (max_z + 0.002 < farthest_occluder) {
                visible = false;
            }
        }
    }

    var cmd: DrawIndexedIndirect;
    cmd.index_count = u32(inst.aabb_min.w);
    cmd.instance_count = select(0u, 1u, visible);
    cmd.first_index = u32(inst.aabb_max.w);
    cmd.base_vertex = i32(inst.draw_meta.x);
    cmd.first_instance = 0u;
    indirect_args[idx] = cmd;
}
