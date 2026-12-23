// Fullscreen Sky Pass for Forward / Potato / WebGL2 mode (draws at Reversed-Z depth = 0.0).

#include "common.wgsl"
#include "brdf.wgsl"
#include "atmosphere.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniform;

struct SkyVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyVsOut {
    let x = select(-1.0, 3.0, vid == 1u);
    let y = select(-1.0, 3.0, vid == 2u);
    var out: SkyVsOut;
    // Depth = 0.0 in Reversed-Z -> only passes where nothing was drawn!
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_sky(in: SkyVsOut) -> @location(0) vec4<f32> {
    let far_wp = reconstruct_world_pos(in.uv, 1e-4, frame.inv_view_proj);
    let dir = normalize(far_wp - frame.camera_pos.xyz);
    var sky = vec3<f32>(0.0);
    if (frame.fx_flags.y == 0u) {
        sky = evaluate_fast_sky(dir, frame.sun_dir_intensity.xyz, frame.sun_dir_intensity.w, true);
    } else {
        sky = evaluate_physical_sky(
            dir,
            frame.sun_dir_intensity.xyz,
            frame.sun_dir_intensity.w,
            frame.sun_color_turbidity.w,
            true,
        );
    }
    return vec4<f32>(sky, 1.0);
}
