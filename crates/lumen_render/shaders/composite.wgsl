// Final Cinematic Post-Processing & Swapchain Composite Pass:
// - Composes HDR + Volumetric God Rays + Bloom
// - Optional Chromatic Aberration (lens edge dispersion)
// - Exposure -> AgX / ACES / PBR Neutral / Reinhard Tone Mapping
// - RCAS (Robust Contrast-Adaptive Sharpening) for crisp DRS/TAA output
// - FXAA 3.11 edge anti-aliasing when AA mode == FXAA
// - Subtle optical Vignette + Interleaved Gradient Noise 8-bit sRGB Dithering!
// Works identically on both WebGPU AND WebGL2 (zero storage buffers / compute deps!).

#include "common.wgsl"
#include "noise.wgsl"
#include "tonemap.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var vol_tex: texture_2d<f32>;
@group(0) @binding(3) var bloom_tex: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;

struct FullscreenOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_composite(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    let x = select(-1.0, 3.0, vid == 1u);
    let y = select(-1.0, 3.0, vid == 2u);
    var out: FullscreenOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

fn sample_composed_hdr(uv: vec2<f32>) -> vec3<f32> {
    let safe_uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    var hdr = textureSampleLevel(hdr_tex, linear_sampler, safe_uv, 0.0).rgb;

    // Debug view 8 = Volumetrics isolated
    if (frame.fx_flags.w == 8u) {
        return textureSampleLevel(vol_tex, linear_sampler, safe_uv, 0.0).rgb * 2.5;
    }
    if (frame.fx_flags.w != 0u) {
        return hdr;
    }

    // Apply Volumetric God Rays & Transmittance (Screen-Space or Temporal Raymarched)
    if (frame.fx_flags.x >= 2u) {
        let vol = textureSampleLevel(vol_tex, linear_sampler, safe_uv, 0.0);
        hdr = hdr * vol.a + vol.rgb;
    }

    // Add Karis / Dual-Kawase Bloom
    if ((frame.post_flags.w & 2u) != 0u && frame.post_params.x > 0.001) {
        let bloom = textureSampleLevel(bloom_tex, linear_sampler, safe_uv, 0.0).rgb;
        hdr += bloom * frame.post_params.x;
    }

    return hdr;
}

fn sample_tonemapped(uv: vec2<f32>) -> vec3<f32> {
    let exposure = max(frame.prev_jitter_scale.w, 0.05);
    let hdr = sample_composed_hdr(uv);
    if (frame.fx_flags.w != 0u && frame.fx_flags.w != 6u && frame.fx_flags.w != 7u && frame.fx_flags.w != 8u) {
        return clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return apply_tonemap(hdr * exposure, frame.fx_flags.z);
}

@fragment
fn fs_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let texel = 1.0 / max(frame.surface_jitter.xy, vec2<f32>(1.0));

    // 1) Optional subtle Chromatic Aberration at viewport corners
    var ldr = vec3<f32>(0.0);
    let ca = frame.post_params2.x;
    if (ca > 0.0001 && frame.fx_flags.w == 0u) {
        let dir = uv - vec2<f32>(0.5);
        let shift = dir * dot(dir, dir) * ca * 4.0;
        ldr = vec3<f32>(
            sample_tonemapped(uv + shift).r,
            sample_tonemapped(uv).g,
            sample_tonemapped(uv - shift).b,
        );
    } else {
        ldr = sample_tonemapped(uv);
    }

    // 2) FXAA 3.11 Lightweight Edge Anti-Aliasing (when aa_mode == 1)
    if (frame.post_flags.x == 1u && frame.fx_flags.w == 0u) {
        let nw = sample_tonemapped(uv + vec2<f32>(-texel.x, -texel.y));
        let ne = sample_tonemapped(uv + vec2<f32>(texel.x, -texel.y));
        let sw = sample_tonemapped(uv + vec2<f32>(-texel.x, texel.y));
        let se = sample_tonemapped(uv + vec2<f32>(texel.x, texel.y));

        let luma_m = luminance(ldr);
        let luma_nw = luminance(nw);
        let luma_ne = luminance(ne);
        let luma_sw = luminance(sw);
        let luma_se = luminance(se);

        let luma_min = min(luma_m, min(min(luma_nw, luma_ne), min(luma_sw, luma_se)));
        let luma_max = max(luma_m, max(max(luma_nw, luma_ne), max(luma_sw, luma_se)));
        let contrast = luma_max - luma_min;

        if (contrast >= max(0.0312, luma_max * 0.125)) {
            var dir = vec2<f32>(
                -((luma_nw + luma_ne) - (luma_sw + luma_se)),
                (luma_nw + luma_sw) - (luma_ne + luma_se),
            );
            let dir_reduce = max((luma_nw + luma_ne + luma_sw + luma_se) * 0.03125, 1.0 / 128.0);
            let rcp_dir = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_reduce);
            dir = clamp(dir * rcp_dir, vec2<f32>(-6.0), vec2<f32>(6.0)) * texel;

            let rgb_a = 0.5 * (
                sample_tonemapped(uv + dir * (1.0 / 3.0 - 0.5))
                + sample_tonemapped(uv + dir * (2.0 / 3.0 - 0.5))
            );
            let rgb_b = rgb_a * 0.5 + 0.25 * (
                sample_tonemapped(uv + dir * -0.5)
                + sample_tonemapped(uv + dir * 0.5)
            );
            let luma_b = luminance(rgb_b);
            ldr = select(rgb_b, rgb_a, luma_b < luma_min || luma_b > luma_max);
        }
    }

    // 3) RCAS (Robust Contrast-Adaptive Sharpening, AMD FSR1-inspired) for crisp TAA/DRS!
    let sharp = frame.post_params.z;
    if (sharp > 0.01 && frame.fx_flags.w == 0u) {
        let n_c = sample_tonemapped(uv + vec2<f32>(0.0, -texel.y));
        let s_c = sample_tonemapped(uv + vec2<f32>(0.0, texel.y));
        let w_c = sample_tonemapped(uv + vec2<f32>(-texel.x, 0.0));
        let e_c = sample_tonemapped(uv + vec2<f32>(texel.x, 0.0));

        let min_c = min(ldr, min(min(n_c, s_c), min(w_c, e_c)));
        let max_c = max(ldr, max(max(n_c, s_c), max(w_c, e_c)));
        let amp = clamp(min(min_c, vec3<f32>(1.0) - max_c) / max(max_c, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0));
        let weight = -sqrt(amp) * (sharp * 0.18);
        let sharpened = (ldr + (n_c + s_c + w_c + e_c) * weight) / max(vec3<f32>(1.0) + 4.0 * weight, vec3<f32>(1e-4));
        ldr = clamp(sharpened, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 4) Subtle Cinematic Vignette
    let vig_strength = frame.post_params.w;
    if (vig_strength > 0.001 && frame.fx_flags.w == 0u) {
        let d = (uv - vec2<f32>(0.5)) * vec2<f32>(1.35, 1.0);
        let vig = clamp(1.0 - dot(d, d) * vig_strength * 1.4, 0.25, 1.0);
        ldr *= vig;
    }

    // 5) Interleaved Gradient Noise Triangular Dithering (eliminates 8-bit sRGB banding!)
    if ((frame.post_flags.w & 1u) != 0u) {
        let ign = interleaved_gradient_noise(in.pos.xy, frame.resolution_time.w) - 0.5;
        ldr = clamp(ldr + vec3<f32>(ign / 255.0), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    return vec4<f32>(ldr, 1.0);
}
