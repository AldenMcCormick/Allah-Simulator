// Shadow Evaluation Suite:
// - Mode 0: Off
// - Mode 1: FakeAnalytical (zero shadow-map pass! Ground contact + directional height-field darkening for Potato)
// - Mode 2: PCF 1-Cascade (2x2 hardware comparison)
// - Mode 3: PCF 2-Cascade (5-tap IGN rotated)
// - Mode 4: PCSS 4-Cascade (Blocker search + contact-hardening Poisson penumbra + cascade blend)
// - Mode 5: RayTraced BVH (supplied from RT pass, with CSM fallback for volumetrics)

fn select_cascade(view_depth: f32, splits: vec4<f32>, cascade_count: u32) -> i32 {
    let max_c = i32(max(cascade_count, 1u)) - 1;
    if (view_depth < splits.x || max_c == 0) { return 0; }
    if (view_depth < splits.y || max_c == 1) { return 1; }
    if (view_depth < splits.z || max_c == 2) { return 2; }
    return min(3, max_c);
}

fn cascade_coords(world_pos: vec3<f32>, normal: vec3<f32>, cascade_idx: i32, frame: FrameUniform) -> vec3<f32> {
    let texel = frame.cascade_texel_sizes[cascade_idx];
    // Normal-offset bias eliminates shadow acne cleanly without peter-panning!
    let sun_dir = frame.sun_dir_intensity.xyz;
    let slope = clamp(1.0 - max(dot(normal, sun_dir), 0.0), 0.0, 1.0);
    let biased_pos = world_pos + normal * (texel * (1.2 + 2.2 * slope)) + sun_dir * (texel * 0.5);
    let clip = frame.cascade_view_proj[cascade_idx] * vec4<f32>(biased_pos, 1.0);
    let ndc = clip.xyz / max(clip.w, 1e-6);
    return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

// Cheap zero-shadow-map fake directional shadow for Potato mode
fn evaluate_fake_analytical_shadow(world_pos: vec3<f32>, normal: vec3<f32>, sun_dir: vec3<f32>) -> f32 {
    let ndl = dot(normal, sun_dir);
    let self_lit = smoothstep(-0.08, 0.20, ndl);
    // Project a subtle architectural slat/colonnade dapple onto the floor so Potato mode still has rich contrast!
    let floor_mask = 1.0 - smoothstep(0.05, 1.2, abs(world_pos.y));
    let sun_shift = world_pos.xz - sun_dir.xz * (9.6 / max(sun_dir.y, 0.25));
    let in_hall = step(abs(sun_shift.x), 7.2) * step(abs(sun_shift.y + 0.5), 10.5);
    let slat_pattern = 0.5 + 0.5 * cos((sun_shift.y + 9.6) * (TAU / 2.25));
    let oculus_open = 1.0 - smoothstep(0.9, 2.2, abs(sun_shift.y + 1.5));
    let fake_roof = mix(1.0, clamp(0.32 + 0.68 * max(slat_pattern, oculus_open), 0.25, 1.0), floor_mask * in_hall);
    return self_lit * fake_roof;
}

fn sample_csm_shadow(
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    view_depth: f32,
    pixel_coord: vec2<f32>,
    frame: FrameUniform,
    shadow_map: texture_depth_2d_array,
    shadow_sampler: sampler_comparison,
) -> f32 {
    let mode = frame.lighting_flags.x;
    if (mode == 0u) {
        return 1.0;
    }
    if (mode == 1u) {
        return evaluate_fake_analytical_shadow(world_pos, normal, frame.sun_dir_intensity.xyz);
    }

    let cascade_count = u32(max(frame.volumetric_params.w, 1.0));
    let c_idx = select_cascade(view_depth, frame.cascade_splits, cascade_count);
    let coords = cascade_coords(world_pos, normal, c_idx, frame);

    let in_bounds = coords.x >= 0.002 && coords.x <= 0.998
        && coords.y >= 0.002 && coords.y <= 0.998
        && coords.z >= 0.0 && coords.z <= 1.0;

    let safe_uv = clamp(coords.xy, vec2<f32>(0.002), vec2<f32>(0.998));
    let safe_z = clamp(coords.z - 0.0006, 0.0, 1.0);

    let dims = vec2<f32>(textureDimensions(shadow_map));
    let inv_res = 1.0 / max(dims, vec2<f32>(1.0));

    var vis = 1.0;

    if (mode == 2u) {
        // 1-Cascade lightweight 2x2 hardware PCF
        vis = textureSampleCompareLevel(shadow_map, shadow_sampler, safe_uv, c_idx, safe_z);
    } else if (mode == 3u) {
        // 2-Cascade 5-tap IGN-rotated PCF
        let phi = interleaved_gradient_noise(pixel_coord, frame.resolution_time.w) * TAU;
        var sum = textureSampleCompareLevel(shadow_map, shadow_sampler, safe_uv, c_idx, safe_z);
        for (var i = 0u; i < 4u; i++) {
            let offset = vogel_disk_sample(i, 4u, phi) * inv_res * 1.85;
            sum += textureSampleCompareLevel(shadow_map, shadow_sampler, safe_uv + offset, c_idx, safe_z);
        }
        vis = sum * 0.2;
    } else {
        // Mode 4 (PCSS 4-Cascade) or Mode 5 volumetric/fallback:
        // Contact-hardening PCSS with IGN-rotated Vogel disk blocker estimation + 12-tap filter!
        let phi = interleaved_gradient_noise(pixel_coord, frame.resolution_time.w) * TAU;
        let light_r = frame.cascade_light_radii[c_idx];

        // 1) Blocker search using raw depth loads for realistic contact hardening
        var blocker_sum = 0.0;
        var blocker_count = 0.0;
        let search_r = light_r * 1.4;
        for (var i = 0u; i < 6u; i++) {
            let off_uv = vogel_disk_sample(i, 6u, phi) * search_r;
            let sample_px = vec2<i32>(clamp(safe_uv + off_uv, vec2<f32>(0.0), vec2<f32>(0.999)) * dims);
            let occ_z = textureLoad(shadow_map, sample_px, c_idx, 0);
            if (occ_z < safe_z) {
                blocker_sum += occ_z;
                blocker_count += 1.0;
            }
        }

        var filter_radius = inv_res.x * 1.6;
        if (blocker_count > 0.5) {
            let avg_blocker = blocker_sum / blocker_count;
            let penumbra = clamp((safe_z - avg_blocker) / max(avg_blocker, 0.02), 0.0, 1.0);
            filter_radius = clamp(penumbra * light_r * 3.8 + inv_res.x * 1.2, inv_res.x * 1.1, light_r * 2.2);
        }

        // 2) 12-tap Vogel disk PCF with dynamic penumbra radius
        var sum = 0.0;
        for (var i = 0u; i < 12u; i++) {
            let offset = vogel_disk_sample(i, 12u, phi + 1.17) * filter_radius;
            sum += textureSampleCompareLevel(shadow_map, shadow_sampler, safe_uv + offset, c_idx, safe_z);
        }
        vis = sum / 12.0;
    }

    return select(1.0, vis, in_bounds);
}

// Fast single-tap shadow lookup for volumetric raymarching steps
fn sample_csm_volumetric(
    world_pos: vec3<f32>,
    view_depth: f32,
    frame: FrameUniform,
    shadow_map: texture_depth_2d_array,
    shadow_sampler: sampler_comparison,
) -> f32 {
    let cascade_count = u32(max(frame.volumetric_params.w, 1.0));
    let c_idx = select_cascade(view_depth, frame.cascade_splits, cascade_count);
    let clip = frame.cascade_view_proj[c_idx] * vec4<f32>(world_pos, 1.0);
    let ndc = clip.xyz / max(clip.w, 1e-6);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let in_bounds = uv.x >= 0.002 && uv.x <= 0.998 && uv.y >= 0.002 && uv.y <= 0.998 && ndc.z >= 0.0 && ndc.z <= 1.0;
    let vis = textureSampleCompareLevel(
        shadow_map,
        shadow_sampler,
        clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998)),
        c_idx,
        clamp(ndc.z - 0.001, 0.0, 1.0),
    );
    return select(1.0, vis, in_bounds);
}
