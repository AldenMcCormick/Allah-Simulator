// Depth-only Cascaded Shadow Map vertex pass (lightweight & zero fragment overhead).

#include "common.wgsl"

struct ShadowCascadeUniform {
    light_view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> cascade: ShadowCascadeUniform;
@group(1) @binding(0) var<uniform> draw_u: DrawUniform;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

@vertex
fn vs_shadow(v: VertexIn) -> @builtin(position) vec4<f32> {
    let world_pos = draw_u.model * vec4<f32>(v.position, 1.0);
    return cascade.light_view_proj * world_pos;
}
