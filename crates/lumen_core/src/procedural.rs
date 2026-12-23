use std::f32::consts::{PI, TAU};

use glam::{Quat, Vec2, Vec3};
use lumen_math::kelvin_to_rgb;

use crate::scene::{Material, Mesh, PointLight, ProceduralPattern, Scene, Transform, Vertex};

/// Creates a beveled/clean axis-aligned box centered at the origin with outward normals and UVs.
pub fn create_box(name: &str, half_extents: Vec3) -> Mesh {
    let hx = half_extents.x;
    let hy = half_extents.y;
    let hz = half_extents.z;

    let faces: [([Vec3; 4], Vec3, Vec3); 6] = [
        // +Z
        (
            [
                Vec3::new(-hx, -hy, hz),
                Vec3::new(hx, -hy, hz),
                Vec3::new(hx, hy, hz),
                Vec3::new(-hx, hy, hz),
            ],
            Vec3::Z,
            Vec3::X,
        ),
        // -Z
        (
            [
                Vec3::new(hx, -hy, -hz),
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(-hx, hy, -hz),
                Vec3::new(hx, hy, -hz),
            ],
            Vec3::NEG_Z,
            Vec3::NEG_X,
        ),
        // +X
        (
            [
                Vec3::new(hx, -hy, hz),
                Vec3::new(hx, -hy, -hz),
                Vec3::new(hx, hy, -hz),
                Vec3::new(hx, hy, hz),
            ],
            Vec3::X,
            Vec3::NEG_Z,
        ),
        // -X
        (
            [
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(-hx, -hy, hz),
                Vec3::new(-hx, hy, hz),
                Vec3::new(-hx, hy, -hz),
            ],
            Vec3::NEG_X,
            Vec3::Z,
        ),
        // +Y
        (
            [
                Vec3::new(-hx, hy, hz),
                Vec3::new(hx, hy, hz),
                Vec3::new(hx, hy, -hz),
                Vec3::new(-hx, hy, -hz),
            ],
            Vec3::Y,
            Vec3::X,
        ),
        // -Y
        (
            [
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(hx, -hy, -hz),
                Vec3::new(hx, -hy, hz),
                Vec3::new(-hx, -hy, hz),
            ],
            Vec3::NEG_Y,
            Vec3::X,
        ),
    ];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (corners, n, t) in faces {
        let base = vertices.len() as u32;
        let uvs = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
        ];
        for i in 0..4 {
            vertices.push(Vertex::new(corners[i], n, t, uvs[i]));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Mesh::new(name, vertices, indices)
}

/// Smooth UV sphere with exact analytic normals and tangents.
pub fn create_uv_sphere(name: &str, radius: f32, stacks: u32, slices: u32) -> Mesh {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for i in 0..=stacks {
        let v = i as f32 / stacks as f32;
        let phi = v * PI;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();

        for j in 0..=slices {
            let u = j as f32 / slices as f32;
            let theta = u * TAU;
            let sin_theta = theta.sin();
            let cos_theta = theta.cos();

            let n = Vec3::new(sin_phi * cos_theta, cos_phi, sin_phi * sin_theta);
            let t = Vec3::new(-sin_theta, 0.0, cos_theta).normalize_or_zero();
            vertices.push(Vertex::new(n * radius, n, t, Vec2::new(u, v)));
        }
    }

    let stride = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = i * stride + j;
            let b = a + stride;
            indices.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
        }
    }
    Mesh::new(name, vertices, indices)
}

/// Fluted classical architectural column with tapered entasis and base/capital flares.
pub fn create_fluted_column(name: &str, radius: f32, height: f32, segments: u32, flutes: u32) -> Mesh {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let rings = 12u32;

    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let y = (v - 0.5) * height;
        // Subtle classical entasis taper + capital/base moldings
        let entasis = 1.0 - 0.09 * v + 0.025 * (v * PI).sin();
        let cap_flare = if v < 0.08 || v > 0.92 { 1.18 } else { 1.0 };
        let flute_mask = ((v - 0.08) * 14.0).clamp(0.0, 1.0) * ((0.92 - v) * 14.0).clamp(0.0, 1.0);

        for s in 0..=segments {
            let u = s as f32 / segments as f32;
            let theta = u * TAU;
            let flute = (theta * flutes as f32).cos();
            let local_r = radius * entasis * cap_flare * (1.0 - 0.055 * flute_mask * flute.max(0.0));
            let pos = Vec3::new(theta.cos() * local_r, y, theta.sin() * local_r);
            let n_angle_offset = 0.16 * flute_mask * (theta * flutes as f32).sin();
            let n = Vec3::new((theta + n_angle_offset).cos(), 0.0, (theta + n_angle_offset).sin())
                .normalize();
            let t = Vec3::new(-theta.sin(), 0.0, theta.cos());
            vertices.push(Vertex::new(pos, n, t, Vec2::new(u * 2.0, v * 4.0)));
        }
    }

    let stride = segments + 1;
    for r in 0..rings {
        for s in 0..segments {
            let a = r * stride + s;
            let b = a + stride;
            indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
        }
    }

    // Add top and bottom caps
    for &(cap_y, normal_y, flip) in &[(height * 0.5, 1.0f32, false), (-height * 0.5, -1.0f32, true)] {
        let center_idx = vertices.len() as u32;
        let n = Vec3::new(0.0, normal_y, 0.0);
        vertices.push(Vertex::new(Vec3::new(0.0, cap_y, 0.0), n, Vec3::X, Vec2::splat(0.5)));
        let cap_r = radius * 1.18;
        for s in 0..=segments {
            let theta = (s as f32 / segments as f32) * TAU;
            vertices.push(Vertex::new(
                Vec3::new(theta.cos() * cap_r, cap_y, theta.sin() * cap_r),
                n,
                Vec3::X,
                Vec2::new(0.5 + 0.5 * theta.cos(), 0.5 + 0.5 * theta.sin()),
            ));
        }
        for s in 0..segments {
            if flip {
                indices.extend_from_slice(&[center_idx, center_idx + 1 + s, center_idx + 2 + s]);
            } else {
                indices.extend_from_slice(&[center_idx, center_idx + 2 + s, center_idx + 1 + s]);
            }
        }
    }

    Mesh::new(name, vertices, indices)
}

/// Faceted geometric icosahedron (flat-shaded crisp facets for striking specular highlights & reflections).
pub fn create_faceted_icosahedron(name: &str, radius: f32) -> Mesh {
    let phi = (1.0 + 5.0f32.sqrt()) * 0.5;
    let raw_verts = [
        Vec3::new(-1.0, phi, 0.0),
        Vec3::new(1.0, phi, 0.0),
        Vec3::new(-1.0, -phi, 0.0),
        Vec3::new(1.0, -phi, 0.0),
        Vec3::new(0.0, -1.0, phi),
        Vec3::new(0.0, 1.0, phi),
        Vec3::new(0.0, -1.0, -phi),
        Vec3::new(0.0, 1.0, -phi),
        Vec3::new(phi, 0.0, -1.0),
        Vec3::new(phi, 0.0, 1.0),
        Vec3::new(-phi, 0.0, -1.0),
        Vec3::new(-phi, 0.0, 1.0),
    ]
    .map(|v| v.normalize() * radius);

    let faces: [[usize; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];

    let mut vertices = Vec::with_capacity(60);
    let mut indices = Vec::with_capacity(60);
    for f in faces {
        let v0 = raw_verts[f[0]];
        let v1 = raw_verts[f[1]];
        let v2 = raw_verts[f[2]];
        let n = (v1 - v0).cross(v2 - v0).normalize();
        let t = (v1 - v0).normalize();
        let base = vertices.len() as u32;
        vertices.push(Vertex::new(v0, n, t, Vec2::new(0.0, 0.0)));
        vertices.push(Vertex::new(v1, n, t, Vec2::new(1.0, 0.0)));
        vertices.push(Vertex::new(v2, n, t, Vec2::new(0.5, 1.0)));
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    Mesh::new(name, vertices, indices)
}

/// Smooth (p=2, q=3) parametric Torus Knot for anisotropic/metallic specular stress testing.
pub fn create_torus_knot(
    name: &str,
    major_radius: f32,
    tube_radius: f32,
    tubular_segments: u32,
    radial_segments: u32,
) -> Mesh {
    let p = 2.0f32;
    let q = 3.0f32;
    let sample_center = |t: f32| -> Vec3 {
        let r = major_radius * (2.0 + (q * t).cos()) * 0.45;
        Vec3::new(r * (p * t).cos(), major_radius * 0.45 * (q * t).sin(), r * (p * t).sin())
    };

    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for i in 0..=tubular_segments {
        let u = i as f32 / tubular_segments as f32;
        let t = u * TAU;
        let c = sample_center(t);
        let c_next = sample_center(t + 0.004);
        let tangent = (c_next - c).normalize();
        let approx_up = if tangent.y.abs() > 0.92 { Vec3::X } else { Vec3::Y };
        let normal_frame = tangent.cross(approx_up).normalize();
        let binormal = tangent.cross(normal_frame).normalize();

        for j in 0..=radial_segments {
            let v = j as f32 / radial_segments as f32;
            let phi = v * TAU;
            let n = (normal_frame * phi.cos() + binormal * phi.sin()).normalize();
            let pos = c + n * tube_radius;
            vertices.push(Vertex::new(pos, n, tangent, Vec2::new(u * 6.0, v)));
        }
    }

    let stride = radial_segments + 1;
    for i in 0..tubular_segments {
        for j in 0..radial_segments {
            let a = i * stride + j;
            let b = a + stride;
            indices.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
        }
    }
    Mesh::new(name, vertices, indices)
}

/// Builds **"The Solar Sanctuary"** — an architectural lighting benchmark & showcase scene
/// explicitly engineered to stress-test and flaunt:
/// - Volumetric God Rays / Crepuscular Shafts (slatted pergola roof & tall colonnade)
/// - BVH Ray-Traced Reflections & Hi-Z SSR (polished obsidian marble floor + mirror monolith)
/// - BVH 1-Bounce GI & SSGI color bleeding (crimson terracotta vs lapis cobalt bounce walls)
/// - GTAO + Multi-Bounce AO vs Fake AO (stepped altar plinths, fluted columns, recessed alcoves)
/// - Kulla-Conty PBR & Clearcoat (foreground roughness/metallic calibration sphere arcade)
/// - Bloom, Auto-Exposure & AgX filmic highlight roll-off (emissive amber & cyan lanterns)
pub fn build_solar_sanctuary_scene() -> Scene {
    let mut scene = Scene::default();

    // --- Materials ---
    let mat_floor_marble = scene.add_material(Material {
        name: "Polished Obsidian Marble".into(),
        base_color: Vec3::new(0.09, 0.10, 0.12),
        metallic: 0.02,
        roughness: 0.11,
        clearcoat: 0.85,
        clearcoat_roughness: 0.05,
        pattern: ProceduralPattern::SanctuaryTile,
        pattern_scale: 0.45,
        ..Default::default()
    });

    let mat_travertine = scene.add_material(Material {
        name: "Sunlit Travertine Limestone".into(),
        base_color: Vec3::new(0.76, 0.71, 0.63),
        metallic: 0.0,
        roughness: 0.62,
        pattern: ProceduralPattern::TravertineStone,
        pattern_scale: 0.85,
        ..Default::default()
    });

    let mat_terracotta = scene.add_material(Material {
        name: "Terracotta Bounce Wall".into(),
        base_color: Vec3::new(0.76, 0.21, 0.11),
        metallic: 0.0,
        roughness: 0.72,
        pattern: ProceduralPattern::Plaster,
        pattern_scale: 1.4,
        ..Default::default()
    });

    let mat_lapis = scene.add_material(Material {
        name: "Lapis Cobalt Bounce Wall".into(),
        base_color: Vec3::new(0.11, 0.26, 0.68),
        metallic: 0.0,
        roughness: 0.65,
        pattern: ProceduralPattern::Plaster,
        pattern_scale: 1.4,
        ..Default::default()
    });

    let mat_gold = scene.add_material(Material {
        name: "Burnished Gold".into(),
        base_color: Vec3::new(0.98, 0.77, 0.34),
        metallic: 1.0,
        roughness: 0.16,
        pattern: ProceduralPattern::BrushedMetal,
        pattern_scale: 3.0,
        ..Default::default()
    });

    let mat_copper = scene.add_material(Material {
        name: "Brushed Copper".into(),
        base_color: Vec3::new(0.95, 0.56, 0.42),
        metallic: 1.0,
        roughness: 0.28,
        pattern: ProceduralPattern::BrushedMetal,
        pattern_scale: 4.0,
        ..Default::default()
    });

    let mat_chrome_mirror = scene.add_material(Material {
        name: "Mirror Chrome Monolith".into(),
        base_color: Vec3::new(0.95, 0.96, 0.98),
        metallic: 1.0,
        roughness: 0.04,
        ..Default::default()
    });

    let mat_white_marble = scene.add_material(Material {
        name: "White Veined Marble".into(),
        base_color: Vec3::new(0.86, 0.85, 0.82),
        metallic: 0.0,
        roughness: 0.22,
        clearcoat: 0.5,
        clearcoat_roughness: 0.08,
        pattern: ProceduralPattern::VeinedMarble,
        pattern_scale: 0.7,
        ..Default::default()
    });

    let mat_emissive_amber = scene.add_material(Material {
        name: "Solar Lantern Core".into(),
        base_color: Vec3::new(1.0, 0.78, 0.42),
        emissive: Vec3::new(14.0, 7.2, 2.2),
        roughness: 0.15,
        ..Default::default()
    });

    let mat_emissive_cyan = scene.add_material(Material {
        name: "Astral Crystal Core".into(),
        base_color: Vec3::new(0.45, 0.88, 1.0),
        emissive: Vec3::new(2.2, 9.5, 14.0),
        roughness: 0.12,
        ..Default::default()
    });

    let mat_clearcoat_emerald = scene.add_material(Material {
        name: "Lacquered Jade Ceramic".into(),
        base_color: Vec3::new(0.06, 0.34, 0.24),
        metallic: 0.0,
        roughness: 0.32,
        clearcoat: 1.0,
        clearcoat_roughness: 0.04,
        ..Default::default()
    });

    // --- Meshes ---
    let mesh_floor = scene.add_mesh(create_box("FloorSlab", Vec3::new(18.0, 0.35, 18.0)));
    let mesh_brass_strip = scene.add_mesh(create_box("BrassInlay", Vec3::new(0.22, 0.02, 13.0)));
    let mesh_column = scene.add_mesh(create_fluted_column("FlutedColumn", 0.56, 7.6, 20, 12));
    let mesh_column_plinth = scene.add_mesh(create_box("ColumnPlinth", Vec3::new(0.82, 0.32, 0.82)));
    let mesh_lintel = scene.add_mesh(create_box("LintelBeam", Vec3::new(0.75, 0.55, 13.5)));
    let mesh_roof_slat = scene.add_mesh(create_box("RoofSlat", Vec3::new(7.4, 0.26, 0.42)));
    let mesh_bounce_wall = scene.add_mesh(create_box("BounceWall", Vec3::new(0.35, 3.8, 7.2)));
    let mesh_back_wall = scene.add_mesh(create_box("BackWall", Vec3::new(7.8, 4.1, 0.45)));
    let mesh_back_pier = scene.add_mesh(create_box("BackPier", Vec3::new(0.85, 4.1, 0.9)));
    let mesh_altar_step1 = scene.add_mesh(create_box("AltarStep1", Vec3::new(3.2, 0.22, 3.2)));
    let mesh_altar_step2 = scene.add_mesh(create_box("AltarStep2", Vec3::new(2.2, 0.24, 2.2)));
    let mesh_pedestal = scene.add_mesh(create_box("Pedestal", Vec3::new(0.85, 0.72, 0.85)));
    let mesh_mirror_slab = scene.add_mesh(create_box("MirrorMonolith", Vec3::new(1.5, 2.7, 0.16)));
    let mesh_icosahedron = scene.add_mesh(create_faceted_icosahedron("SolarArtifact", 1.15));
    let mesh_torus_knot = scene.add_mesh(create_torus_knot("CopperKnot", 0.95, 0.16, 48, 12));
    let mesh_sphere = scene.add_mesh(create_uv_sphere("CalibrationSphere", 0.58, 18, 28));
    let mesh_lantern = scene.add_mesh(create_faceted_icosahedron("LanternCrystal", 0.34));

    // --- Floor & Brass Inlays ---
    scene.add_instance(
        "SanctuaryFloor",
        mesh_floor,
        mat_floor_marble,
        Transform::from_translation(Vec3::new(0.0, -0.35, 0.0)),
    );
    for &x in &[-2.8f32, 2.8] {
        scene.add_instance(
            "BrassRunner",
            mesh_brass_strip,
            mat_gold,
            Transform::from_translation(Vec3::new(x, 0.01, -0.5)),
        );
    }

    // --- Colonnade (2 rows of 5 fluted limestone pillars + lintel beams) ---
    for &side in &[-1.0f32, 1.0] {
        let x = side * 6.8;
        for i in 0..5 {
            let z = -10.0 + i as f32 * 4.8;
            scene.add_instance(
                format!("ColumnPlinth_{side}_{i}"),
                mesh_column_plinth,
                mat_travertine,
                Transform::from_translation(Vec3::new(x, 0.32, z)),
            );
            scene.add_instance(
                format!("Column_{side}_{i}"),
                mesh_column,
                mat_travertine,
                Transform::from_translation(Vec3::new(x, 4.44, z)),
            );
            scene.add_instance(
                format!("ColumnCapital_{side}_{i}"),
                mesh_column_plinth,
                mat_travertine,
                Transform::from_translation(Vec3::new(x, 8.32, z)),
            );
        }
        scene.add_instance(
            format!("Lintel_{side}"),
            mesh_lintel,
            mat_travertine,
            Transform::from_translation(Vec3::new(x, 9.15, -0.4)),
        );
    }

    // --- Slatted Pergola Roof (carves crisp diagonal Volumetric God Rays!) ---
    for i in 0..9 {
        let z = -9.6 + i as f32 * 2.25;
        // Leave an open central oculus gap around z = -1.5 so a hero shaft spotlights the altar
        if (z + 1.5).abs() < 1.1 {
            continue;
        }
        scene.add_instance(
            format!("RoofSlat_{i}"),
            mesh_roof_slat,
            mat_travertine,
            Transform::from_translation(Vec3::new(0.0, 9.65, z)),
        );
    }

    // --- Color-Bleed GI Bounce Walls (Terracotta Left, Lapis Right) + Recessed Back Apse ---
    scene.add_instance(
        "TerracottaWall",
        mesh_bounce_wall,
        mat_terracotta,
        Transform::from_translation(Vec3::new(-9.2, 3.8, -2.5)),
    );
    scene.add_instance(
        "LapisWall",
        mesh_bounce_wall,
        mat_lapis,
        Transform::from_translation(Vec3::new(9.2, 3.8, -2.5)),
    );
    scene.add_instance(
        "BackApseWall",
        mesh_back_wall,
        mat_travertine,
        Transform::from_translation(Vec3::new(0.0, 4.1, -11.4)),
    );
    for &x in &[-4.4f32, 4.4] {
        scene.add_instance(
            "BackPier",
            mesh_back_pier,
            mat_white_marble,
            Transform::from_translation(Vec3::new(x, 4.1, -10.6)),
        );
    }

    // --- Reflective Mirror Monolith angled toward the centerpiece ---
    scene.add_instance(
        "MirrorMonolith",
        mesh_mirror_slab,
        mat_chrome_mirror,
        Transform {
            translation: Vec3::new(-4.1, 2.7, -5.8),
            rotation: Quat::from_rotation_y(0.55),
            scale: Vec3::ONE,
        },
    );

    // --- Stepped Altar + Dynamic Sculptural Centerpiece ---
    scene.add_instance(
        "AltarStep1",
        mesh_altar_step1,
        mat_white_marble,
        Transform::from_translation(Vec3::new(0.0, 0.22, -1.5)),
    );
    scene.add_instance(
        "AltarStep2",
        mesh_altar_step2,
        mat_travertine,
        Transform::from_translation(Vec3::new(0.0, 0.68, -1.5)),
    );
    scene.add_instance(
        "CenterPedestal",
        mesh_pedestal,
        mat_floor_marble,
        Transform::from_translation(Vec3::new(0.0, 1.64, -1.5)),
    );

    let hero_idx = scene.add_instance(
        "SolarIcosahedron",
        mesh_icosahedron,
        mat_gold,
        Transform::from_translation(Vec3::new(0.0, 3.85, -1.5)),
    );
    scene.instances[hero_idx].dynamic = true;
    scene.instances[hero_idx].anim_spin = Vec3::new(0.22, 0.45, 0.12);
    scene.instances[hero_idx].anim_bob_amp = 0.24;
    scene.instances[hero_idx].anim_bob_speed = 1.4;

    let knot_idx = scene.add_instance(
        "CopperTorusKnot",
        mesh_torus_knot,
        mat_copper,
        Transform::from_translation(Vec3::new(4.0, 2.55, -4.8)),
    );
    scene.instances[knot_idx].dynamic = true;
    scene.instances[knot_idx].anim_spin = Vec3::new(0.15, -0.52, 0.25);
    scene.instances[knot_idx].anim_bob_amp = 0.14;
    scene.instances[knot_idx].anim_bob_speed = 1.9;

    // --- Floating Emissive Lanterns (Bloom + AgX highlight roll-off + point lights) ---
    let lantern_positions = [
        (Vec3::new(-4.8, 3.4, -1.5), mat_emissive_amber, kelvin_to_rgb(2700.0), 18.0),
        (Vec3::new(4.8, 3.4, -1.5), mat_emissive_cyan, Vec3::new(0.35, 0.78, 1.0), 18.0),
        (Vec3::new(0.0, 5.4, -8.8), mat_emissive_amber, kelvin_to_rgb(3100.0), 22.0),
    ];
    for (idx, &(pos, mat, light_col, intensity)) in lantern_positions.iter().enumerate() {
        let li = scene.add_instance(
            format!("Lantern_{idx}"),
            mesh_lantern,
            mat,
            Transform::from_translation(pos),
        );
        scene.instances[li].dynamic = true;
        scene.instances[li].anim_spin = Vec3::new(0.0, 0.8, 0.0);
        scene.instances[li].anim_bob_amp = 0.18;
        scene.instances[li].anim_bob_speed = 1.8 + idx as f32 * 0.4;
        scene.instances[li].casts_shadow = false;

        scene.point_lights.push(PointLight {
            position: pos,
            color: light_col,
            intensity,
            radius: 13.0,
        });
    }

    // --- Foreground PBR Material Calibration Arcade (Roughness/Metallic/Clearcoat row) ---
    let calibration_mats = [
        mat_chrome_mirror,
        mat_gold,
        mat_copper,
        mat_clearcoat_emerald,
        mat_white_marble,
        mat_terracotta,
    ];
    for (i, &mat_id) in calibration_mats.iter().enumerate() {
        let x = -4.5 + i as f32 * 1.8;
        let z = 4.2;
        scene.add_instance(
            format!("CalibrationSphere_{i}"),
            mesh_sphere,
            mat_id,
            Transform::from_translation(Vec3::new(x, 0.58, z)),
        );
    }

    scene.rebuild_bvh();
    scene
}
