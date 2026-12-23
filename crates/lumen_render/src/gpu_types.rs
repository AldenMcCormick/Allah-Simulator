use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec4};
use lumen_core::{
    AntiAliasingMode, AoMode, BloomMode, DebugView, GiMode, GraphicsConfig, Material,
    ReflectionMode, ShadowMode, SkyMode, TonemapMode, VolumetricMode,
};

/// 16-byte aligned FrameUniform matching `common.wgsl` byte-for-byte.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct FrameUniform {
    pub view_proj: [[f32; 4]; 4],
    pub unjittered_view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],

    pub camera_pos: [f32; 4],
    pub sun_dir_intensity: [f32; 4],
    pub sun_color_turbidity: [f32; 4],
    pub resolution_time: [f32; 4],
    pub surface_jitter: [f32; 4],
    pub prev_jitter_scale: [f32; 4],

    pub cascade_splits: [f32; 4],
    pub cascade_texel_sizes: [f32; 4],
    pub cascade_light_radii: [f32; 4],
    pub cascade_view_proj: [[[f32; 4]; 4]; 4],

    pub sh_irradiance: [[f32; 4]; 9],
    pub point_lights_pos_rad: [[f32; 4]; 8],
    pub point_lights_col_int: [[f32; 4]; 8],

    pub lighting_flags: [u32; 4],
    pub fx_flags: [u32; 4],
    pub post_flags: [u32; 4],

    pub lighting_params: [f32; 4],
    pub volumetric_params: [f32; 4],
    pub post_params: [f32; 4],
    pub post_params2: [f32; 4],
}

impl Default for FrameUniform {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// 64-byte GPU material record matching `GpuMaterial` in `common.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuMaterial {
    pub base_color_metallic: [f32; 4],
    pub emissive_roughness: [f32; 4],
    pub clearcoat_params: [f32; 4],
    pub pattern_flags: [u32; 4],
}

impl From<&Material> for GpuMaterial {
    fn from(m: &Material) -> Self {
        Self {
            base_color_metallic: [m.base_color.x, m.base_color.y, m.base_color.z, m.metallic],
            emissive_roughness: [m.emissive.x, m.emissive.y, m.emissive.z, m.roughness],
            clearcoat_params: [
                m.clearcoat,
                m.clearcoat_roughness,
                m.reflectance,
                m.pattern_scale,
            ],
            pattern_flags: [m.pattern as u32, 0, 0, 0],
        }
    }
}

/// Per-instance draw uniform padded to 256 bytes (minimum dynamic uniform buffer alignment in WebGPU/WebGL2!).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DrawUniformPadded {
    pub model: [[f32; 4]; 4],
    pub prev_model: [[f32; 4]; 4],
    pub normal_matrix_0: [f32; 4],
    pub normal_matrix_1: [f32; 4],
    pub normal_matrix_2: [f32; 4],
    pub material_index: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub _align_pad: [u32; 16], // 192 + 64 = 256 bytes exact!
}

impl DrawUniformPadded {
    pub fn from_transforms(model: Mat4, prev_model: Mat4, material_index: u32) -> Self {
        let normal_mat = model.inverse().transpose();
        Self {
            model: model.to_cols_array_2d(),
            prev_model: prev_model.to_cols_array_2d(),
            normal_matrix_0: normal_mat.x_axis.to_array(),
            normal_matrix_1: normal_mat.y_axis.to_array(),
            normal_matrix_2: normal_mat.z_axis.to_array(),
            material_index,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
            _align_pad: [0; 16],
        }
    }
}

/// 256-byte padded `GpuMaterial` for WebGL2/Forward dynamic uniform binding!
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuMaterialPadded {
    pub mat: GpuMaterial,
    pub _align_pad: [u32; 48], // 64 + 192 = 256 bytes exact!
}

impl From<&Material> for GpuMaterialPadded {
    fn from(m: &Material) -> Self {
        Self {
            mat: GpuMaterial::from(m),
            _align_pad: [0; 48],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ShadowCascadeUniform {
    pub light_view_proj: [[f32; 4]; 4],
    pub _align_pad: [u32; 48], // 256 bytes for dynamic offset
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CullUniform {
    pub view_proj: [[f32; 4]; 4],
    pub frustum_planes: [[f32; 4]; 6],
    pub params: [u32; 4],
    pub hiz_dims: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CullInstance {
    pub aabb_min: [f32; 4],
    pub aabb_max: [f32; 4],
    pub sphere: [f32; 4],
    pub draw_meta: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DrawIndexedIndirectArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BlurParams {
    pub direction: [i32; 2],
    pub _pad: [i32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct AtrousParams {
    pub step_size: i32,
    pub is_gi: u32,
    pub temporal_blend: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BloomDownParams {
    pub threshold: f32,
    pub is_first_mip: u32,
    pub filter_radius: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct BloomUpParams {
    pub filter_radius: f32,
    pub blend_weight: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

pub fn encode_shadow_mode(m: ShadowMode) -> u32 {
    match m {
        ShadowMode::Off => 0,
        ShadowMode::FakeAnalytical => 1,
        ShadowMode::Pcf1Cascade => 2,
        ShadowMode::Pcf2Cascade => 3,
        ShadowMode::Pcss4Cascade => 4,
        ShadowMode::RayTracedBvh => 5,
    }
}

pub fn encode_ao_mode(m: AoMode) -> u32 {
    match m {
        AoMode::Off => 0,
        AoMode::FakeAnalytical => 1,
        AoMode::SsaoHalfRes => 2,
        AoMode::GtaoHalfRes => 3,
        AoMode::GtaoFullRes => 4,
    }
}

pub fn encode_gi_mode(m: GiMode) -> u32 {
    match m {
        GiMode::FakeShHemisphere => 0,
        GiMode::Ssgi => 1,
        GiMode::RayTracedBvh1Bounce => 2,
    }
}

pub fn encode_reflection_mode(m: ReflectionMode) -> u32 {
    match m {
        ReflectionMode::FakeFresnelMatCap => 0,
        ReflectionMode::AnalyticalSkyIbl => 1,
        ReflectionMode::SsrHiZ => 2,
        ReflectionMode::RayTracedBvh => 3,
    }
}

pub fn encode_volumetric_mode(m: VolumetricMode) -> u32 {
    match m {
        VolumetricMode::Off => 0,
        VolumetricMode::FakeHaloAerial => 1,
        VolumetricMode::ScreenSpaceGodRays => 2,
        VolumetricMode::TemporalRaymarched => 3,
    }
}

pub fn encode_sky_mode(m: SkyMode) -> u32 {
    match m {
        SkyMode::FastAnalytical => 0,
        SkyMode::PhysicalRayleighMie => 1,
    }
}

pub fn encode_tonemap_mode(m: TonemapMode) -> u32 {
    match m {
        TonemapMode::AgX => 0,
        TonemapMode::AcesFilmic => 1,
        TonemapMode::PbrNeutral => 2,
        TonemapMode::Reinhard => 3,
    }
}

pub fn encode_aa_mode(m: AntiAliasingMode) -> u32 {
    match m {
        AntiAliasingMode::None => 0,
        AntiAliasingMode::Fxaa => 1,
        AntiAliasingMode::Taa => 2,
    }
}

pub fn encode_debug_view(d: DebugView) -> u32 {
    match d {
        DebugView::Final => 0,
        DebugView::Albedo => 1,
        DebugView::Normals => 2,
        DebugView::RoughnessMetallic => 3,
        DebugView::Depth => 4,
        DebugView::AmbientOcclusion => 5,
        DebugView::Reflections => 6,
        DebugView::IndirectGi => 7,
        DebugView::Volumetrics => 8,
        DebugView::MotionVectors => 9,
        DebugView::ShadowCascades => 10,
    }
}

pub fn encode_post_bitflags(cfg: &GraphicsConfig, has_history: bool) -> u32 {
    let mut bits = 0u32;
    if cfg.dithering {
        bits |= 1;
    }
    if cfg.bloom_mode != BloomMode::Off {
        bits |= 2;
    }
    if cfg.uses_raytracing() {
        bits |= 4;
    }
    if has_history {
        bits |= 8;
    }
    bits
}

#[allow(dead_code)]
fn _assert_pod_sizes() {
    let _ = Vec4::ZERO;
    assert_eq!(std::mem::size_of::<DrawUniformPadded>(), 256);
    assert_eq!(std::mem::size_of::<GpuMaterialPadded>(), 256);
    assert_eq!(std::mem::size_of::<ShadowCascadeUniform>(), 256);
    assert_eq!(std::mem::size_of::<GpuMaterial>(), 64);
    assert_eq!(std::mem::size_of::<FrameUniform>() % 16, 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_struct_alignments_match_wgsl() {
        _assert_pod_sizes();
    }
}
