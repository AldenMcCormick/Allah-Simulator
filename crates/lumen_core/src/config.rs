use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QualityPreset {
    /// Ultra-low power / ancient phones / WebGL2: Forward pass + all clever analytical fakes.
    Potato,
    /// Entry-level Android/integrated GPU: Forward + 1-cascade PCF + Fake AO/GI + Sun Halo + FXAA.
    Low,
    /// Mid-range mobile / laptop: Forward/Deferred hybrid, 2-cascade PCF, Half-Res SSAO, Screen-Space God Rays, FXAA.
    Medium,
    /// Desktop sweet-spot: Deferred G-Buffer, 4-cascade PCSS, Half-Res GTAO + Multi-Bounce, Hi-Z SSR + SSGI, Temporal Volumetric God Rays, TAA + RCAS.
    High,
    /// Maximum rasterization quality: Full-Res GTAO, high-step Temporal Volumetrics, 4-cascade 2048px PCSS, Hi-Z SSR + SSGI, Karis Bloom, TAA + RCAS.
    Ultra,
    /// Hybrid Compute SAH-BVH Raytracing: RT Soft Shadows + RT Reflections + 1-Bounce RT Diffuse GI + SVGF À-Trous Denoiser + Temporal Volumetrics + TAA.
    RayTraced,
    /// User customized individual settings.
    Custom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PipelinePath {
    Auto,
    /// Single-pass tile-friendly forward PBR (ideal for Adreno/Mali/Apple TBDR & WebGL2).
    Forward,
    /// Compact 3-RT Deferred G-Buffer + Motion Vectors (enables GTAO, SSR, SSGI, BVH RT, TAA).
    Deferred,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShadowMode {
    Off,
    /// Zero-shadow-map fake: analytical ground contact occlusion + directional height-field darkening.
    FakeAnalytical,
    /// Single cascade 2x2 hardware PCF.
    Pcf1Cascade,
    /// Two cascades 5-tap IGN-rotated PCF.
    Pcf2Cascade,
    /// Four texel-snapped cascades with Percentage-Closer Soft Shadows (contact hardening!).
    Pcss4Cascade,
    /// Compute-shader SAH BVH ray-traced soft shadows + temporal SVGF denoising.
    RayTracedBvh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AoMode {
    Off,
    /// Zero-pass fake AO: hemisphere sky visibility + procedural crease/ground contact darkening.
    FakeAnalytical,
    /// Half-resolution 8-tap hemisphere SSAO + bilateral blur.
    SsaoHalfRes,
    /// Half-resolution Ground-Truth Ambient Occlusion (horizon-based) + bilateral upsample.
    GtaoHalfRes,
    /// Full-resolution GTAO + edge-aware bilateral denoise.
    GtaoFullRes,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GiMode {
    /// L2 Spherical Harmonics sky irradiance + fake hemisphere ground color bounce (super fast!).
    FakeShHemisphere,
    /// Screen-Space Global Illumination (short-range color bleed bounce) + SH far-field fallback.
    Ssgi,
    /// Compute-shader SAH BVH 1-bounce diffuse Global Illumination + SVGF À-Trous denoiser.
    RayTracedBvh1Bounce,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReflectionMode {
    /// Ultra-cheap Fresnel horizon & MatCap-like stylized specular reflection fake.
    FakeFresnelMatCap,
    /// Physically-based split-sum GGX + Kulla-Conty sky IBL.
    AnalyticalSkyIbl,
    /// Hierarchical-Z accelerated stochastic Screen-Space Reflections + Sky IBL fallback.
    SsrHiZ,
    /// Compute-shader SAH BVH ray-traced glossy/mirror reflections + SVGF À-Trous denoiser.
    RayTracedBvh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VolumetricMode {
    Off,
    /// Zero extra pass: analytical Mie sun-halo + exponential aerial perspective glow.
    FakeHaloAerial,
    /// Half-res occluded sun-disk radial crepuscular God Rays (GPU Gems 3 + IGN jitter).
    ScreenSpaceGodRays,
    /// Temporal raymarched volumetric light shafts through CSM/BVH with Henyey-Greenstein phase.
    TemporalRaymarched,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkyMode {
    /// 3-band analytical gradient + Mie sun halo (~5 ALU ops).
    FastAnalytical,
    /// Physical Rayleigh + Mie + Ozone atmospheric scattering with solar limb darkening.
    PhysicalRayleighMie,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AntiAliasingMode {
    None,
    /// FXAA 3.11 Quality edge-luma anti-aliasing.
    Fxaa,
    /// Temporal Anti-Aliasing with Halton jitter, motion vectors, YCoCg variance clipping, and Catmull-Rom.
    Taa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BloomMode {
    Off,
    /// Cheap 2-level glow blur.
    Fast2Mip,
    /// Firefly-free Karis-weighted 13-tap downsample + 9-tap tent upsample dual-Kawase bloom.
    KarisDualKawase,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TonemapMode {
    /// Troy Sobotka AgX — modern cinematic filmic gold standard (clean saturated highlights).
    AgX,
    /// Narkowicz ACES Filmic.
    AcesFilmic,
    /// Khronos PBR Neutral (faithful material color preservation).
    PbrNeutral,
    /// Extended luminance-preserving Reinhard.
    Reinhard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DebugView {
    Final,
    Albedo,
    Normals,
    RoughnessMetallic,
    Depth,
    AmbientOcclusion,
    Reflections,
    IndirectGi,
    Volumetrics,
    MotionVectors,
    ShadowCascades,
}

/// Complete, runtime-modifiable graphics configuration spanning Potato to Compute Ray-Traced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphicsConfig {
    pub preset: QualityPreset,
    pub pipeline_path: PipelinePath,

    // Lighting & Shadows
    pub shadow_mode: ShadowMode,
    pub shadow_resolution: u32,
    pub ao_mode: AoMode,
    pub ao_intensity: f32,
    pub ao_radius: f32,
    pub multi_bounce_ao: bool,
    pub gi_mode: GiMode,
    pub gi_intensity: f32,
    pub reflection_mode: ReflectionMode,
    pub reflection_intensity: f32,

    // Atmosphere & Volumetrics
    pub sky_mode: SkyMode,
    pub volumetric_mode: VolumetricMode,
    pub volumetric_density: f32,
    pub volumetric_anisotropy: f32,
    pub volumetric_steps: u32,

    // Raytracing & Culling
    pub gpu_culling: bool,
    pub hi_z_occlusion: bool,
    pub rt_denoiser_iterations: u32,
    pub rt_samples_per_pixel: u32,

    // Post-Processing & AA
    pub aa_mode: AntiAliasingMode,
    pub bloom_mode: BloomMode,
    pub bloom_intensity: f32,
    pub bloom_threshold: f32,
    pub tonemap_mode: TonemapMode,
    pub exposure: f32,
    pub auto_exposure: bool,
    pub sharpening: f32,
    pub vignette: f32,
    pub chromatic_aberration: f32,
    pub dithering: bool,

    // Resolution & Dynamic Resolution Scaling
    pub render_scale: f32,
    pub drs_enabled: bool,
    pub drs_target_fps: f32,
    pub drs_min_scale: f32,
    pub drs_max_scale: f32,

    // Inspection
    pub debug_view: DebugView,
}

impl Default for GraphicsConfig {
    fn default() -> Self {
        Self::from_preset(QualityPreset::High)
    }
}

impl GraphicsConfig {
    pub fn from_preset(preset: QualityPreset) -> Self {
        match preset {
            QualityPreset::Potato => Self {
                preset,
                pipeline_path: PipelinePath::Forward,
                shadow_mode: ShadowMode::FakeAnalytical,
                shadow_resolution: 512,
                ao_mode: AoMode::FakeAnalytical,
                ao_intensity: 0.9,
                ao_radius: 1.0,
                multi_bounce_ao: true,
                gi_mode: GiMode::FakeShHemisphere,
                gi_intensity: 1.0,
                reflection_mode: ReflectionMode::FakeFresnelMatCap,
                reflection_intensity: 0.95,
                sky_mode: SkyMode::FastAnalytical,
                volumetric_mode: VolumetricMode::FakeHaloAerial,
                volumetric_density: 0.45,
                volumetric_anisotropy: 0.72,
                volumetric_steps: 8,
                gpu_culling: false,
                hi_z_occlusion: false,
                rt_denoiser_iterations: 0,
                rt_samples_per_pixel: 1,
                aa_mode: AntiAliasingMode::None,
                bloom_mode: BloomMode::Off,
                bloom_intensity: 0.0,
                bloom_threshold: 1.2,
                tonemap_mode: TonemapMode::AgX,
                exposure: 1.05,
                auto_exposure: false,
                sharpening: 0.25,
                vignette: 0.18,
                chromatic_aberration: 0.0,
                dithering: true,
                render_scale: 0.65,
                drs_enabled: true,
                drs_target_fps: 60.0,
                drs_min_scale: 0.40,
                drs_max_scale: 0.75,
                debug_view: DebugView::Final,
            },
            QualityPreset::Low => Self {
                preset,
                pipeline_path: PipelinePath::Forward,
                shadow_mode: ShadowMode::Pcf1Cascade,
                shadow_resolution: 1024,
                ao_mode: AoMode::FakeAnalytical,
                ao_intensity: 1.0,
                ao_radius: 1.1,
                multi_bounce_ao: true,
                gi_mode: GiMode::FakeShHemisphere,
                gi_intensity: 1.0,
                reflection_mode: ReflectionMode::AnalyticalSkyIbl,
                reflection_intensity: 1.0,
                sky_mode: SkyMode::PhysicalRayleighMie,
                volumetric_mode: VolumetricMode::FakeHaloAerial,
                volumetric_density: 0.55,
                volumetric_anisotropy: 0.74,
                volumetric_steps: 10,
                gpu_culling: false,
                hi_z_occlusion: false,
                rt_denoiser_iterations: 0,
                rt_samples_per_pixel: 1,
                aa_mode: AntiAliasingMode::Fxaa,
                bloom_mode: BloomMode::Fast2Mip,
                bloom_intensity: 0.22,
                bloom_threshold: 1.05,
                tonemap_mode: TonemapMode::AgX,
                exposure: 1.05,
                auto_exposure: false,
                sharpening: 0.2,
                vignette: 0.20,
                chromatic_aberration: 0.0,
                dithering: true,
                render_scale: 0.80,
                drs_enabled: true,
                drs_target_fps: 60.0,
                drs_min_scale: 0.50,
                drs_max_scale: 0.90,
                debug_view: DebugView::Final,
            },
            QualityPreset::Medium => Self {
                preset,
                pipeline_path: PipelinePath::Deferred,
                shadow_mode: ShadowMode::Pcf2Cascade,
                shadow_resolution: 1024,
                ao_mode: AoMode::SsaoHalfRes,
                ao_intensity: 1.1,
                ao_radius: 1.25,
                multi_bounce_ao: true,
                gi_mode: GiMode::FakeShHemisphere,
                gi_intensity: 1.0,
                reflection_mode: ReflectionMode::AnalyticalSkyIbl,
                reflection_intensity: 1.0,
                sky_mode: SkyMode::PhysicalRayleighMie,
                volumetric_mode: VolumetricMode::ScreenSpaceGodRays,
                volumetric_density: 0.65,
                volumetric_anisotropy: 0.76,
                volumetric_steps: 14,
                gpu_culling: true,
                hi_z_occlusion: false,
                rt_denoiser_iterations: 1,
                rt_samples_per_pixel: 1,
                aa_mode: AntiAliasingMode::Fxaa,
                bloom_mode: BloomMode::KarisDualKawase,
                bloom_intensity: 0.28,
                bloom_threshold: 1.0,
                tonemap_mode: TonemapMode::AgX,
                exposure: 1.05,
                auto_exposure: true,
                sharpening: 0.22,
                vignette: 0.22,
                chromatic_aberration: 0.0015,
                dithering: true,
                render_scale: 0.90,
                drs_enabled: true,
                drs_target_fps: 60.0,
                drs_min_scale: 0.60,
                drs_max_scale: 1.0,
                debug_view: DebugView::Final,
            },
            QualityPreset::High | QualityPreset::Custom => Self {
                preset,
                pipeline_path: PipelinePath::Deferred,
                shadow_mode: ShadowMode::Pcss4Cascade,
                shadow_resolution: 1024,
                ao_mode: AoMode::GtaoHalfRes,
                ao_intensity: 1.15,
                ao_radius: 1.4,
                multi_bounce_ao: true,
                gi_mode: GiMode::Ssgi,
                gi_intensity: 1.05,
                reflection_mode: ReflectionMode::SsrHiZ,
                reflection_intensity: 1.0,
                sky_mode: SkyMode::PhysicalRayleighMie,
                volumetric_mode: VolumetricMode::TemporalRaymarched,
                volumetric_density: 0.72,
                volumetric_anisotropy: 0.78,
                volumetric_steps: 20,
                gpu_culling: true,
                hi_z_occlusion: true,
                rt_denoiser_iterations: 2,
                rt_samples_per_pixel: 1,
                aa_mode: AntiAliasingMode::Taa,
                bloom_mode: BloomMode::KarisDualKawase,
                bloom_intensity: 0.30,
                bloom_threshold: 0.95,
                tonemap_mode: TonemapMode::AgX,
                exposure: 1.05,
                auto_exposure: true,
                sharpening: 0.30,
                vignette: 0.22,
                chromatic_aberration: 0.002,
                dithering: true,
                render_scale: 1.0,
                drs_enabled: false,
                drs_target_fps: 60.0,
                drs_min_scale: 0.65,
                drs_max_scale: 1.0,
                debug_view: DebugView::Final,
            },
            QualityPreset::Ultra => Self {
                preset,
                pipeline_path: PipelinePath::Deferred,
                shadow_mode: ShadowMode::Pcss4Cascade,
                shadow_resolution: 2048,
                ao_mode: AoMode::GtaoFullRes,
                ao_intensity: 1.2,
                ao_radius: 1.5,
                multi_bounce_ao: true,
                gi_mode: GiMode::Ssgi,
                gi_intensity: 1.1,
                reflection_mode: ReflectionMode::SsrHiZ,
                reflection_intensity: 1.05,
                sky_mode: SkyMode::PhysicalRayleighMie,
                volumetric_mode: VolumetricMode::TemporalRaymarched,
                volumetric_density: 0.80,
                volumetric_anisotropy: 0.80,
                volumetric_steps: 32,
                gpu_culling: true,
                hi_z_occlusion: true,
                rt_denoiser_iterations: 3,
                rt_samples_per_pixel: 1,
                aa_mode: AntiAliasingMode::Taa,
                bloom_mode: BloomMode::KarisDualKawase,
                bloom_intensity: 0.32,
                bloom_threshold: 0.92,
                tonemap_mode: TonemapMode::AgX,
                exposure: 1.05,
                auto_exposure: true,
                sharpening: 0.35,
                vignette: 0.24,
                chromatic_aberration: 0.0022,
                dithering: true,
                render_scale: 1.0,
                drs_enabled: false,
                drs_target_fps: 60.0,
                drs_min_scale: 0.70,
                drs_max_scale: 1.0,
                debug_view: DebugView::Final,
            },
            QualityPreset::RayTraced => Self {
                preset,
                pipeline_path: PipelinePath::Deferred,
                shadow_mode: ShadowMode::RayTracedBvh,
                shadow_resolution: 1024,
                ao_mode: AoMode::GtaoFullRes,
                ao_intensity: 1.1,
                ao_radius: 1.4,
                multi_bounce_ao: true,
                gi_mode: GiMode::RayTracedBvh1Bounce,
                gi_intensity: 1.25,
                reflection_mode: ReflectionMode::RayTracedBvh,
                reflection_intensity: 1.1,
                sky_mode: SkyMode::PhysicalRayleighMie,
                volumetric_mode: VolumetricMode::TemporalRaymarched,
                volumetric_density: 0.82,
                volumetric_anisotropy: 0.80,
                volumetric_steps: 28,
                gpu_culling: true,
                hi_z_occlusion: true,
                rt_denoiser_iterations: 3,
                rt_samples_per_pixel: 1,
                aa_mode: AntiAliasingMode::Taa,
                bloom_mode: BloomMode::KarisDualKawase,
                bloom_intensity: 0.32,
                bloom_threshold: 0.90,
                tonemap_mode: TonemapMode::AgX,
                exposure: 1.05,
                auto_exposure: true,
                sharpening: 0.30,
                vignette: 0.22,
                chromatic_aberration: 0.002,
                dithering: true,
                render_scale: 1.0,
                drs_enabled: false,
                drs_target_fps: 60.0,
                drs_min_scale: 0.55,
                drs_max_scale: 1.0,
                debug_view: DebugView::Final,
            },
        }
    }

    pub fn cascade_count(&self) -> usize {
        match self.shadow_mode {
            ShadowMode::Off | ShadowMode::FakeAnalytical => 0,
            ShadowMode::Pcf1Cascade => 1,
            ShadowMode::Pcf2Cascade => 2,
            ShadowMode::Pcss4Cascade => 4,
            // RayTraced mode still renders a lightweight 2-cascade shadow map for fast volumetric God Rays!
            ShadowMode::RayTracedBvh => 2,
        }
    }

    pub fn uses_raytracing(&self) -> bool {
        self.shadow_mode == ShadowMode::RayTracedBvh
            || self.gi_mode == GiMode::RayTracedBvh1Bounce
            || self.reflection_mode == ReflectionMode::RayTracedBvh
    }
}
