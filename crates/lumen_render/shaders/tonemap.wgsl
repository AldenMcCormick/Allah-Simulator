// Filmic Tone Mapping Suite:
// - 0: AgX (Troy Sobotka — Blender 4+ gold standard, preserves vivid highlight hue integrity)
// - 1: ACES Filmic (Narkowicz)
// - 2: Khronos PBR Neutral (faithful albedo & saturation preservation)
// - 3: Extended Reinhard

fn tonemap_agx(color_in: vec3<f32>) -> vec3<f32> {
    let val = max(color_in, vec3<f32>(1e-6));
    let m_in = mat3x3<f32>(
        vec3<f32>(0.84247906, 0.04232824, 0.04237565),
        vec3<f32>(0.07843360, 0.87846864, 0.07843360),
        vec3<f32>(0.07922375, 0.07916613, 0.87914297),
    );
    let x = max(m_in * val, vec3<f32>(1e-6));
    let log2_x = clamp((log2(x) - vec3<f32>(-12.47393)) / (4.026069 - (-12.47393)), vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = log2_x * log2_x;
    let x4 = x2 * x2;
    let curved = 15.5 * x4 * x2 - 40.14 * x4 * log2_x + 31.96 * x4
        - 6.868 * x2 * log2_x + 0.4298 * x2 + 0.1191 * log2_x - 0.00232;

    let m_out = mat3x3<f32>(
        vec3<f32>(1.19687900, -0.05289685, -0.05297163),
        vec3<f32>(-0.09802088, 1.15190312, -0.09804345),
        vec3<f32>(-0.09902975, -0.09896118, 1.15107368),
    );
    var out = clamp(m_out * curved, vec3<f32>(0.0), vec3<f32>(1.0));
    // Subtle punchy AgX look (contrast + gentle saturation boost) in AgX display space
    let luma = luminance(out);
    out = clamp(mix(vec3<f32>(luma), out, 1.12), vec3<f32>(0.0), vec3<f32>(1.0));
    // AgX polynomial outputs ~2.2-encoded display values; convert back to linear for sRGB swapchain!
    return pow(out, vec3<f32>(2.2));
}

fn tonemap_aces(x_in: vec3<f32>) -> vec3<f32> {
    let x = max(x_in, vec3<f32>(0.0));
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_pbr_neutral(color_in: vec3<f32>) -> vec3<f32> {
    var color = max(color_in, vec3<f32>(0.0));
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    let x = min(color.r, min(color.g, color.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    color -= vec3<f32>(offset);
    let peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) {
        return color;
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color *= new_peak / max(peak, 1e-6);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return clamp(mix(color, vec3<f32>(new_peak), g), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_reinhard_extended(x_in: vec3<f32>) -> vec3<f32> {
    let x = max(x_in, vec3<f32>(0.0));
    let white_sq = 16.0;
    return clamp((x * (vec3<f32>(1.0) + x / white_sq)) / (vec3<f32>(1.0) + x), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn apply_tonemap(hdr: vec3<f32>, mode: u32) -> vec3<f32> {
    if (mode == 0u) {
        return tonemap_agx(hdr);
    } else if (mode == 1u) {
        return tonemap_aces(hdr);
    } else if (mode == 2u) {
        return tonemap_pbr_neutral(hdr);
    }
    return tonemap_reinhard_extended(hdr);
}
