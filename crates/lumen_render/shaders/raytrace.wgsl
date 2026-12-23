// Compute-Shader SAH BVH Hybrid Raytracing Pass!
// Runs on EVERY WebGPU compute-capable device (no vendor-specific hardware RT required):
// 1) Ray-Traced Soft Sun Shadows (angular cone sampling + any-hit early exit)
// 2) Ray-Traced Glossy/Mirror Reflections (GGX importance sampling + direct/sky shading at hit)
// 3) Ray-Traced 1-Bounce Diffuse Global Illumination (cosine-weighted hemisphere -> true color bleeding!)

#include "common.wgsl"
#include "noise.wgsl"
#include "brdf.wgsl"
#include "atmosphere.wgsl"
#include "bvh.wgsl"

@group(0) @binding(0) var<uniform> frame: FrameUniform;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var gbuf_albedo: texture_2d<f32>;
@group(0) @binding(3) var gbuf_normal: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(5) var<storage, read> bvh_nodes: array<GpuBvhNode>;
@group(0) @binding(6) var<storage, read> bvh_tris: array<GpuTriangle>;
@group(0) @binding(7) var rt_refl_shadow_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var rt_gi_out: texture_storage_2d<rgba16float, write>;

fn bvh_trace_any_hit(origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32) -> bool {
    let node_count = u32(frame.post_params2.z);
    if (node_count == 0u) {
        return false;
    }
    let inv_dir = safe_inv_dir(dir);
    let root = bvh_nodes[0];
    if (intersect_aabb_slab(origin, inv_dir, root.aabb_min, root.aabb_max, t_min, t_max) >= 1e29) {
        return false;
    }

    var stack: array<u32, 32>;
    var sp = 0u;
    var curr = 0u;

    for (var iter = 0u; iter < 192u; iter++) {
        let node = bvh_nodes[curr];
        if (node.tri_count > 0u) {
            let first = node.left_or_first;
            let end = first + node.tri_count;
            for (var ti = first; ti < end; ti++) {
                let t = intersect_triangle_mt(origin, dir, bvh_tris[ti], t_min, t_max);
                if (t < 1e29) {
                    return true;
                }
            }
            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            curr = stack[sp];
        } else {
            let left_idx = node.left_or_first;
            let right_idx = left_idx + 1u;
            let nl = bvh_nodes[left_idx];
            let nr = bvh_nodes[right_idx];
            let dl = intersect_aabb_slab(origin, inv_dir, nl.aabb_min, nl.aabb_max, t_min, t_max);
            let dr = intersect_aabb_slab(origin, inv_dir, nr.aabb_min, nr.aabb_max, t_min, t_max);

            let hit_l = dl < 1e29;
            let hit_r = dr < 1e29;
            if (hit_l && hit_r) {
                let near_idx = select(right_idx, left_idx, dl <= dr);
                let far_idx = select(left_idx, right_idx, dl <= dr);
                if (sp < 32u) {
                    stack[sp] = far_idx;
                    sp += 1u;
                }
                curr = near_idx;
            } else if (hit_l) {
                curr = left_idx;
            } else if (hit_r) {
                curr = right_idx;
            } else {
                if (sp == 0u) {
                    break;
                }
                sp -= 1u;
                curr = stack[sp];
            }
        }
    }
    return false;
}

fn bvh_trace_closest(origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32) -> BvhRayHit {
    var result: BvhRayHit;
    result.hit = false;
    result.t = t_max;
    result.material_index = 0u;
    result.normal = vec3<f32>(0.0, 1.0, 0.0);
    result.position = origin;

    let node_count = u32(frame.post_params2.z);
    if (node_count == 0u) {
        return result;
    }
    let inv_dir = safe_inv_dir(dir);
    let root = bvh_nodes[0];
    if (intersect_aabb_slab(origin, inv_dir, root.aabb_min, root.aabb_max, t_min, t_max) >= 1e29) {
        return result;
    }

    var stack: array<u32, 32>;
    var sp = 0u;
    var curr = 0u;
    var best_t = t_max;

    for (var iter = 0u; iter < 224u; iter++) {
        let node = bvh_nodes[curr];
        if (node.tri_count > 0u) {
            let first = node.left_or_first;
            let end = first + node.tri_count;
            for (var ti = first; ti < end; ti++) {
                let tri = bvh_tris[ti];
                let t = intersect_triangle_mt(origin, dir, tri, t_min, best_t);
                if (t < best_t) {
                    best_t = t;
                    result.hit = true;
                    result.t = t;
                    result.material_index = tri.material_index;
                    result.normal = tri.normal;
                }
            }
            if (sp == 0u) {
                break;
            }
            sp -= 1u;
            curr = stack[sp];
        } else {
            let left_idx = node.left_or_first;
            let right_idx = left_idx + 1u;
            let nl = bvh_nodes[left_idx];
            let nr = bvh_nodes[right_idx];
            let dl = intersect_aabb_slab(origin, inv_dir, nl.aabb_min, nl.aabb_max, t_min, best_t);
            let dr = intersect_aabb_slab(origin, inv_dir, nr.aabb_min, nr.aabb_max, t_min, best_t);

            let hit_l = dl < best_t;
            let hit_r = dr < best_t;
            if (hit_l && hit_r) {
                let near_idx = select(right_idx, left_idx, dl <= dr);
                let far_idx = select(left_idx, right_idx, dl <= dr);
                if (sp < 32u) {
                    stack[sp] = far_idx;
                    sp += 1u;
                }
                curr = near_idx;
            } else if (hit_l) {
                curr = left_idx;
            } else if (hit_r) {
                curr = right_idx;
            } else {
                if (sp == 0u) {
                    break;
                }
                sp -= 1u;
                curr = stack[sp];
            }
        }
    }

    if (result.hit) {
        result.position = origin + dir * result.t;
        if (dot(result.normal, dir) > 0.0) {
            result.normal = -result.normal;
        }
    }
    return result;
}

// Shades a secondary RT hit point (for RT Reflections and 1-Bounce RT Diffuse GI).
fn shade_secondary_hit(hit: BvhRayHit, incoming_dir: vec3<f32>) -> vec3<f32> {
    let mat = materials[hit.material_index];
    let n = normalize(hit.normal);
    let surf = evaluate_procedural_material(mat, hit.position, n);
    let v = -incoming_dir;

    let sun_dir = frame.sun_dir_intensity.xyz;
    let sun_rad = frame.sun_color_turbidity.rgb * frame.sun_dir_intensity.w * 0.25;
    let ndl = max(dot(n, sun_dir), 0.0);

    var sun_vis = 0.0;
    if (ndl > 0.0) {
        let shadow_origin = hit.position + n * 0.035;
        sun_vis = select(1.0, 0.0, bvh_trace_any_hit(shadow_origin, sun_dir, 0.01, 60.0));
    }

    var direct = evaluate_pbr_direct(
        n,
        v,
        sun_dir,
        surf.albedo,
        surf.metallic,
        surf.roughness,
        mat.clearcoat_params.x,
        mat.clearcoat_params.y,
        0.9,
    ) * sun_rad * sun_vis;

    // Point lights contribute to secondary reflections & GI bounce too!
    let light_count = min(frame.post_flags.z, 8u);
    for (var i = 0u; i < light_count; i++) {
        let lp = frame.point_lights_pos_rad[i];
        let lc = frame.point_lights_col_int[i];
        let to_l = lp.xyz - hit.position;
        let l_dist = length(to_l);
        if (l_dist < lp.w) {
            let l_dir = to_l / max(l_dist, 1e-4);
            let atten = point_light_attenuation(l_dist, lp.w);
            let l_ndl = max(dot(n, l_dir), 0.0);
            direct += (surf.albedo * INV_PI * (1.0 - surf.metallic) * l_ndl) * lc.rgb * lc.w * atten;
        }
    }

    // Approximate multi-bounce floor with L2 SH irradiance so bounced shadows stay rich
    let ambient = surf.albedo * (1.0 - surf.metallic * 0.7) * evaluate_sh_l2(n, frame.sh_irradiance) * 0.55;
    return direct + ambient + mat.emissive_roughness.rgb;
}

@compute @workgroup_size(8, 8, 1)
fn cs_raytrace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_dims = textureDimensions(rt_refl_shadow_out);
    if (gid.x >= out_dims.x || gid.y >= out_dims.y) {
        return;
    }

    let depth_dims = textureDimensions(depth_tex);
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(out_dims);
    let px = clamp(vec2<i32>(uv * vec2<f32>(depth_dims)), vec2<i32>(0), vec2<i32>(depth_dims) - vec2<i32>(1));
    let depth = textureLoad(depth_tex, px, 0);

    if (depth <= 1e-6) {
        textureStore(rt_refl_shadow_out, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(rt_gi_out, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }

    let world_pos = reconstruct_world_pos(uv, depth, frame.inv_view_proj);
    let g_nr = textureLoad(gbuf_normal, px, 0);
    let n = oct_decode(g_nr.xy);
    let roughness = clamp(g_nr.z, 0.03, 0.99);
    let clearcoat = g_nr.w;
    let v = normalize(frame.camera_pos.xyz - world_pos);
    let ray_origin = world_pos + n * 0.032;

    var rng = rng_init(gid.xy, u32(frame.resolution_time.w));
    let spp = max(u32(frame.post_params2.y), 1u);

    // 1) Ray-Traced Soft Sun Shadows (angular sun radius = 0.018 rad for natural penumbras!)
    var shadow_vis = 1.0;
    if (frame.lighting_flags.x == 5u) {
        let sun_dir = frame.sun_dir_intensity.xyz;
        if (dot(n, sun_dir) <= 0.0) {
            shadow_vis = 0.0;
        } else {
            let sun_onb = build_onb(sun_dir);
            var sum_vis = 0.0;
            for (var s = 0u; s < spp; s++) {
                let u1 = rng_next_f32(&rng);
                let u2 = rng_next_f32(&rng);
                let r = sqrt(u1) * 0.022;
                let theta = TAU * u2;
                let jitter_dir = normalize(sun_onb * vec3<f32>(r * cos(theta), r * sin(theta), 1.0));
                let occluded = bvh_trace_any_hit(ray_origin, jitter_dir, 0.01, 80.0);
                sum_vis += select(1.0, 0.0, occluded);
            }
            shadow_vis = sum_vis / f32(spp);
        }
    }

    // 2) Ray-Traced Glossy / Mirror Reflections
    var refl_radiance = vec3<f32>(0.0);
    if (frame.lighting_flags.w == 3u) {
        let eff_rough = select(roughness, min(roughness, 0.08), clearcoat > 0.45);
        for (var s = 0u; s < spp; s++) {
            let u1 = rng_next_f32(&rng);
            let u2 = rng_next_f32(&rng);
            // Clamp GGX tail slightly to suppress fireflies in 1 SPP real-time RT
            let h = sample_ggx_half_vector(u1, u2 * 0.85, eff_rough, n);
            let r_dir = reflect(-v, h);
            if (dot(r_dir, n) > 0.01) {
                let hit = bvh_trace_closest(ray_origin, normalize(r_dir), 0.015, 65.0);
                if (hit.hit) {
                    refl_radiance += shade_secondary_hit(hit, normalize(r_dir));
                } else {
                    refl_radiance += sample_sky_prefiltered(r_dir, eff_rough * 0.4, frame);
                }
            } else {
                refl_radiance += sample_sky_prefiltered(reflect(-v, n), eff_rough, frame);
            }
        }
        refl_radiance = min(refl_radiance / f32(spp), vec3<f32>(18.0));
    }

    // 3) Ray-Traced 1-Bounce Diffuse Global Illumination (true crimson/cobalt color bleed!)
    var gi_radiance = vec3<f32>(0.0);
    if (frame.lighting_flags.z == 2u) {
        for (var s = 0u; s < spp; s++) {
            let u1 = rng_next_f32(&rng);
            let u2 = rng_next_f32(&rng);
            let bounce_dir = sample_cosine_hemisphere(u1, u2, n);
            let hit = bvh_trace_closest(ray_origin, bounce_dir, 0.02, 28.0);
            if (hit.hit) {
                gi_radiance += shade_secondary_hit(hit, bounce_dir);
            } else {
                gi_radiance += sample_sky_prefiltered(bounce_dir, 0.85, frame);
            }
        }
        gi_radiance = min(gi_radiance / f32(spp), vec3<f32>(10.0));
    }

    textureStore(rt_refl_shadow_out, vec2<i32>(gid.xy), vec4<f32>(refl_radiance, shadow_vis));
    textureStore(rt_gi_out, vec2<i32>(gid.xy), vec4<f32>(gi_radiance, 1.0));
}
