// Deferred G-Buffer + Exact Per-Pixel Motion Vectors pass.
// Compact 4-RT layout:
// - RT0 (Rgba8Unorm):  sqrt(albedo.rgb) (perceptual gamma-2 packing!), metallic
// - RT1 (Rgba16Float): oct_normal.xy, roughness, clearcoat
// - RT2 (Rgba16Float): emissive.rgb, procedural_cavity
// - RT3 (Rg16Float):   motion_vector.xy (prev_uv - curr_uv for TAA & SVGF temporal reprojection)

#include "common.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(0) @binding(1) var<storage, read> materials: array<GpuMaterial>;
@group(1) @binding(0) var<uniform> draw_u: DrawUniform;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) curr_unjittered_clip: vec4<f32>,
    @location(3) prev_unjittered_clip: vec4<f32>,
};

@vertex
fn vs_gbuffer(v: VertexIn) -> VertexOut {
    var out: VertexOut;
    let world_pos = draw_u.model * vec4<f32>(v.position, 1.0);
    let prev_world_pos = draw_u.prev_model * vec4<f32>(v.position, 1.0);

    let nmat = mat3x3<f32>(
        draw_u.normal_matrix_0.xyz,
        draw_u.normal_matrix_1.xyz,
        draw_u.normal_matrix_2.xyz,
    );

    out.clip_pos = frame.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = normalize(nmat * v.normal);
    out.curr_unjittered_clip = frame.unjittered_view_proj * world_pos;
    out.prev_unjittered_clip = frame.prev_view_proj * prev_world_pos;
    return out;
}

struct GBufferOut {
    @location(0) albedo_metallic: vec4<f32>,
    @location(1) normal_rough_cc: vec4<f32>,
    @location(2) emissive_cavity: vec4<f32>,
    @location(3) motion: vec2<f32>,
};

@fragment
fn fs_gbuffer(in: VertexOut) -> GBufferOut {
    let mat = materials[draw_u.material_index];
    let n = normalize(in.world_normal);
    let surf = evaluate_procedural_material(mat, in.world_pos, n);

    let curr_ndc = in.curr_unjittered_clip.xy / max(abs(in.curr_unjittered_clip.w), 1e-6);
    let prev_ndc = in.prev_unjittered_clip.xy / max(abs(in.prev_unjittered_clip.w), 1e-6);
    let curr_uv = vec2<f32>(curr_ndc.x * 0.5 + 0.5, 0.5 - curr_ndc.y * 0.5);
    let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);

    var out: GBufferOut;
    out.albedo_metallic = vec4<f32>(sqrt(clamp(surf.albedo, vec3<f32>(0.0), vec3<f32>(1.0))), surf.metallic);
    out.normal_rough_cc = vec4<f32>(oct_encode(n), surf.roughness, mat.clearcoat_params.x);
    out.emissive_cavity = vec4<f32>(mat.emissive_roughness.rgb, surf.cavity);
    out.motion = prev_uv - curr_uv;
    return out;
}
