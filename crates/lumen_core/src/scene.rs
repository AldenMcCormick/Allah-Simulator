use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec2, Vec3};
use lumen_math::{Aabb, BoundingSphere, BvhBuilder, GpuBvh, GpuTriangle};
use serde::{Deserialize, Serialize};

pub type MeshId = usize;
pub type MaterialId = usize;

/// Compact 48-byte GPU vertex layout (position + smooth normal + tangent with handedness + UV).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 4],
    pub uv: [f32; 2],
}

impl Vertex {
    pub fn new(pos: Vec3, normal: Vec3, tangent: Vec3, uv: Vec2) -> Self {
        Self {
            position: pos.to_array(),
            normal: normal.normalize_or_zero().to_array(),
            tangent: [tangent.x, tangent.y, tangent.z, 1.0],
            uv: uv.to_array(),
        }
    }
}

/// Procedural surface micro-detail / architectural pattern evaluated analytically in shaders
/// so materials look rich and sharp at any zoom level without megabytes of texture downloads.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProceduralPattern {
    Solid = 0,
    /// Veined dark/light marble with subtle roughness variation & micro-relief.
    VeinedMarble = 1,
    /// Architectural travertine / ashlar limestone blocks with mortar micro-crevices.
    TravertineStone = 2,
    /// Fine brushed anisotropic metal sheen.
    BrushedMetal = 3,
    /// Warm architectural plaster with subtle handcrafted stucco micro-normals.
    Plaster = 4,
    /// Geometric inlaid floor tile pattern with metallic grout lines.
    SanctuaryTile = 5,
}

/// Physically-based material parameters (Metallic-Roughness + Clearcoat + Emissive + Procedural detail).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    pub base_color: Vec3,
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: Vec3,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub reflectance: f32,
    pub pattern: ProceduralPattern,
    pub pattern_scale: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "Default".into(),
            base_color: Vec3::splat(0.75),
            metallic: 0.0,
            roughness: 0.45,
            emissive: Vec3::ZERO,
            clearcoat: 0.0,
            clearcoat_roughness: 0.1,
            reflectance: 0.5,
            pattern: ProceduralPattern::Solid,
            pattern_scale: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Mesh {
    pub name: String,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub local_aabb: Aabb,
}

impl Mesh {
    pub fn new(name: impl Into<String>, vertices: Vec<Vertex>, indices: Vec<u32>) -> Self {
        let mut aabb = Aabb::EMPTY;
        for v in &vertices {
            aabb.expand_point(Vec3::from_array(v.position));
        }
        Self {
            name: name.into(),
            vertices,
            indices,
            local_aabb: aabb,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Transform {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    pub fn from_translation(t: Vec3) -> Self {
        Self {
            translation: t,
            ..Default::default()
        }
    }

    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.translation)
    }
}

#[derive(Debug, Clone)]
pub struct SceneInstance {
    pub name: String,
    pub mesh_id: MeshId,
    pub material_id: MaterialId,
    pub transform: Transform,
    pub prev_model: Mat4,
    pub model: Mat4,
    pub world_aabb: Aabb,
    pub world_sphere: BoundingSphere,
    pub casts_shadow: bool,
    pub dynamic: bool,
    pub anim_spin: Vec3,
    pub anim_bob_amp: f32,
    pub anim_bob_speed: f32,
    pub base_translation: Vec3,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PointLight {
    pub position: Vec3,
    pub color: Vec3,
    pub intensity: f32,
    pub radius: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DirectionalSun {
    /// Azimuth in degrees `[0, 360)`.
    pub azimuth_deg: f32,
    /// Elevation in degrees `[-5, 89]`.
    pub elevation_deg: f32,
    pub intensity: f32,
    pub turbidity: f32,
    pub animate_day_cycle: bool,
}

impl Default for DirectionalSun {
    fn default() -> Self {
        Self {
            // Golden-hour sun angled forward-right to carve dramatic God Rays through the slatted roof!
            azimuth_deg: 28.0,
            elevation_deg: 22.0,
            intensity: 26.0,
            turbidity: 2.4,
            animate_day_cycle: false,
        }
    }
}

impl DirectionalSun {
    pub fn direction(&self) -> Vec3 {
        let az = self.azimuth_deg.to_radians();
        let el = self.elevation_deg.clamp(-5.0, 89.0).to_radians();
        Vec3::new(el.cos() * az.sin(), el.sin(), -el.cos() * az.cos()).normalize()
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CameraState {
    pub position: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_y_deg: f32,
    pub near: f32,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 4.2, 13.8),
            target: Vec3::new(0.0, 2.3, -1.5),
            up: Vec3::Y,
            fov_y_deg: 55.0,
            near: 0.1,
        }
    }
}

impl CameraState {
    pub fn view_matrix(&self) -> Mat4 {
        lumen_math::look_at_rh(self.position, self.target, self.up)
    }

    pub fn forward(&self) -> Vec3 {
        (self.target - self.position).normalize_or_zero()
    }
}

/// Damped orbit + WASD free-fly + touch-gesture camera controller (PC & Android friendly).
#[derive(Debug, Clone)]
pub struct CameraController {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
    pub desired_yaw: f32,
    pub desired_pitch: f32,
    pub desired_distance: f32,
    pub desired_target: Vec3,
    pub auto_orbit: bool,
    pub move_input: Vec3, // x=right, y=up, z=forward
}

impl Default for CameraController {
    fn default() -> Self {
        Self {
            yaw: 0.16,
            pitch: 0.16,
            distance: 15.2,
            target: Vec3::new(0.0, 2.4, -1.0),
            desired_yaw: 0.16,
            desired_pitch: 0.16,
            desired_distance: 15.2,
            desired_target: Vec3::new(0.0, 2.4, -1.0),
            auto_orbit: false,
            move_input: Vec3::ZERO,
        }
    }
}

impl CameraController {
    pub fn orbit_delta(&mut self, dx: f32, dy: f32) {
        self.desired_yaw -= dx * 0.0055;
        self.desired_pitch = (self.desired_pitch + dy * 0.0045).clamp(-0.35, 1.38);
    }

    pub fn pan_delta(&mut self, dx: f32, dy: f32) {
        let forward = Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos()).normalize_or_zero();
        let right = forward.cross(Vec3::Y).normalize_or_zero();
        let scale = self.distance * 0.0018;
        self.desired_target -= right * (dx * scale);
        self.desired_target.y = (self.desired_target.y + dy * scale).clamp(0.4, 12.0);
    }

    pub fn zoom_delta(&mut self, delta: f32) {
        self.desired_distance = (self.desired_distance * (1.0 - delta * 0.1)).clamp(2.5, 40.0);
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn update(&mut self, dt: f32, camera: &mut CameraState) {
        if self.auto_orbit {
            self.desired_yaw += dt * 0.14;
        }

        if self.move_input.length_squared() > 1e-4 {
            let forward = Vec3::new(
                -self.yaw.sin() * self.pitch.cos(),
                -self.pitch.sin(),
                -self.yaw.cos() * self.pitch.cos(),
            )
            .normalize_or_zero();
            let right = forward.cross(Vec3::Y).normalize_or_zero();
            let speed = 7.5 * dt;
            self.desired_target += (right * self.move_input.x
                + Vec3::Y * self.move_input.y
                + forward * self.move_input.z)
                * speed;
            self.desired_target.y = self.desired_target.y.clamp(0.5, 16.0);
        }

        // Critically-damped exponential smoothing
        let smooth = 1.0 - (-12.0 * dt.clamp(0.0, 0.1)).exp();
        self.yaw += (self.desired_yaw - self.yaw) * smooth;
        self.pitch += (self.desired_pitch - self.pitch) * smooth;
        self.distance += (self.desired_distance - self.distance) * smooth;
        self.target = self.target.lerp(self.desired_target, smooth);

        let offset = Vec3::new(
            self.distance * self.pitch.cos() * self.yaw.sin(),
            self.distance * self.pitch.sin(),
            self.distance * self.pitch.cos() * self.yaw.cos(),
        );
        camera.target = self.target;
        camera.position = (self.target + offset).max(Vec3::new(-100.0, 0.35, -100.0));
    }
}

/// Complete scene container decoupled from any GPU backend.
pub struct Scene {
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
    pub instances: Vec<SceneInstance>,
    pub point_lights: Vec<PointLight>,
    pub sun: DirectionalSun,
    pub camera: CameraState,
    pub camera_controller: CameraController,
    pub elapsed_time: f32,
    pub bvh: GpuBvh,
    pub bvh_dirty: bool,
    pub static_dirty: bool,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            meshes: Vec::new(),
            materials: Vec::new(),
            instances: Vec::new(),
            point_lights: Vec::new(),
            sun: DirectionalSun::default(),
            camera: CameraState::default(),
            camera_controller: CameraController::default(),
            elapsed_time: 0.0,
            bvh: GpuBvh::empty(),
            bvh_dirty: true,
            static_dirty: true,
        }
    }
}

impl Scene {
    pub fn add_mesh(&mut self, mesh: Mesh) -> MeshId {
        let id = self.meshes.len();
        self.meshes.push(mesh);
        self.static_dirty = true;
        self.bvh_dirty = true;
        id
    }

    pub fn add_material(&mut self, mat: Material) -> MaterialId {
        let id = self.materials.len();
        self.materials.push(mat);
        id
    }

    pub fn add_instance(
        &mut self,
        name: impl Into<String>,
        mesh_id: MeshId,
        material_id: MaterialId,
        transform: Transform,
    ) -> usize {
        let model = transform.matrix();
        let local_aabb = self.meshes[mesh_id].local_aabb;
        let world_aabb = local_aabb.transform(model);
        let world_sphere = world_aabb.bounding_sphere();
        let id = self.instances.len();
        self.instances.push(SceneInstance {
            name: name.into(),
            mesh_id,
            material_id,
            base_translation: transform.translation,
            transform,
            prev_model: model,
            model,
            world_aabb,
            world_sphere,
            casts_shadow: true,
            dynamic: false,
            anim_spin: Vec3::ZERO,
            anim_bob_amp: 0.0,
            anim_bob_speed: 0.0,
        });
        self.bvh_dirty = true;
        id
    }

    pub fn update(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.1);
        self.elapsed_time += dt;
        self.camera_controller.update(dt, &mut self.camera);

        if self.sun.animate_day_cycle {
            self.sun.azimuth_deg = (self.sun.azimuth_deg + dt * 6.0) % 360.0;
            self.sun.elevation_deg = 12.0 + 38.0 * (0.5 + 0.5 * (self.elapsed_time * 0.18).sin());
        }

        let t = self.elapsed_time;
        for inst in &mut self.instances {
            inst.prev_model = inst.model;
            if inst.dynamic {
                if inst.anim_spin.length_squared() > 0.0 {
                    let dq = Quat::from_euler(
                        glam::EulerRot::YXZ,
                        inst.anim_spin.y * dt,
                        inst.anim_spin.x * dt,
                        inst.anim_spin.z * dt,
                    );
                    inst.transform.rotation = (dq * inst.transform.rotation).normalize();
                }
                if inst.anim_bob_amp > 0.0 {
                    inst.transform.translation.y =
                        inst.base_translation.y + (t * inst.anim_bob_speed).sin() * inst.anim_bob_amp;
                }
                inst.model = inst.transform.matrix();
                let local_aabb = self.meshes[inst.mesh_id].local_aabb;
                inst.world_aabb = local_aabb.transform(inst.model);
                inst.world_sphere = inst.world_aabb.bounding_sphere();
            }
        }
    }

    /// Rebuilds the world-space SAH BVH for GPU compute raytracing (shadows, reflections, 1-bounce GI).
    pub fn rebuild_bvh(&mut self) {
        let mut tris = Vec::new();
        for inst in &self.instances {
            let mesh = &self.meshes[inst.mesh_id];
            let m = inst.model;
            let normal_mat = m.inverse().transpose();
            for tri in mesh.indices.chunks_exact(3) {
                let v0 = m.transform_point3(Vec3::from_array(mesh.vertices[tri[0] as usize].position));
                let v1 = m.transform_point3(Vec3::from_array(mesh.vertices[tri[1] as usize].position));
                let v2 = m.transform_point3(Vec3::from_array(mesh.vertices[tri[2] as usize].position));
                let n0 = Vec3::from_array(mesh.vertices[tri[0] as usize].normal);
                let n1 = Vec3::from_array(mesh.vertices[tri[1] as usize].normal);
                let n2 = Vec3::from_array(mesh.vertices[tri[2] as usize].normal);
                let avg_n = normal_mat
                    .transform_vector3((n0 + n1 + n2).normalize_or_zero())
                    .normalize_or_zero();
                tris.push(GpuTriangle::from_vertices(
                    v0,
                    v1,
                    v2,
                    avg_n,
                    inst.material_id as u32,
                ));
            }
        }
        self.bvh = BvhBuilder::build(tris);
        self.bvh_dirty = false;
    }

    pub fn total_triangles(&self) -> u32 {
        self.instances
            .iter()
            .map(|inst| (self.meshes[inst.mesh_id].indices.len() / 3) as u32)
            .sum()
    }
}
