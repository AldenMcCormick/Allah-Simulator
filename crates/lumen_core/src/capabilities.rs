use serde::{Deserialize, Serialize};

use crate::config::{
    AntiAliasingMode, AoMode, BloomMode, GiMode, GraphicsConfig, PipelinePath, QualityPreset,
    ReflectionMode, ShadowMode, SkyMode, VolumetricMode,
};

/// Broad hardware performance classification inferred from GPU adapter limits & backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HardwareTier {
    /// WebGL2 / GLES3 / software / ancient mobile GPUs without compute shaders.
    Potato,
    /// Entry-level Android/mobile GPUs (Adreno 5xx/61x, Mali-G5x, low bandwidth).
    MobileLow,
    /// Modern mid-range mobile or thin-and-light integrated GPUs (Apple A14+, Adreno 7xx, Intel Iris).
    MobileMid,
    /// Mainstream desktop GPUs (RTX 2060/3060, RX 6600, Apple M1/M2).
    DesktopMid,
    /// High-end desktop GPUs (RTX 3080/4070+, RX 7800+, Apple M2/M3 Max).
    DesktopHigh,
    /// Enthusiast desktop GPUs capable of full compute BVH hybrid raytracing at high resolution.
    Enthusiast,
}

/// Probed capabilities of the active `wgpu::Adapter` and `wgpu::Device`.
/// Drives automatic fallback selection so the engine runs cleanly on EVERY device.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceCapabilities {
    pub adapter_name: String,
    pub backend_name: String,
    pub device_type: String,
    pub is_software: bool,
    pub is_mobile_like: bool,
    pub supports_compute: bool,
    pub supports_storage_buffers_in_frag: bool,
    pub supports_storage_textures: bool,
    pub supports_hdr_render_targets: bool,
    pub supports_float32_filterable: bool,
    pub supports_indirect_draw: bool,
    pub supports_timestamp_query: bool,
    pub max_texture_dimension_2d: u32,
    pub max_storage_buffers_per_stage: u32,
    pub max_compute_workgroup_size_x: u32,
    pub recommended_tier: HardwareTier,
    pub recommended_preset: QualityPreset,
}

impl Default for DeviceCapabilities {
    fn default() -> Self {
        Self {
            adapter_name: "Unknown GPU".into(),
            backend_name: "WebGPU".into(),
            device_type: "Other".into(),
            is_software: false,
            is_mobile_like: false,
            supports_compute: true,
            supports_storage_buffers_in_frag: true,
            supports_storage_textures: true,
            supports_hdr_render_targets: true,
            supports_float32_filterable: false,
            supports_indirect_draw: true,
            supports_timestamp_query: false,
            max_texture_dimension_2d: 8192,
            max_storage_buffers_per_stage: 8,
            max_compute_workgroup_size_x: 256,
            recommended_tier: HardwareTier::DesktopMid,
            recommended_preset: QualityPreset::High,
        }
    }
}

impl DeviceCapabilities {
    /// Classifies hardware tier and recommended quality preset from probed limits and names.
    pub fn classify(&mut self) {
        let lower = self.adapter_name.to_lowercase();
        let is_mobile_gpu = lower.contains("adreno")
            || lower.contains("mali")
            || lower.contains("powervr")
            || lower.contains("immortalis")
            || lower.contains("apple a")
            || lower.contains("xclipse");
        let is_integrated = lower.contains("intel")
            || lower.contains("uhd")
            || lower.contains("vega")
            || lower.contains("radeon graphics")
            || lower.contains("apple m");
        let is_high_discrete = lower.contains("rtx 40")
            || lower.contains("rtx 50")
            || lower.contains("rtx 308")
            || lower.contains("rtx 309")
            || lower.contains("rx 79")
            || lower.contains("rx 78")
            || lower.contains("rx 8")
            || lower.contains("rx 9");

        self.is_mobile_like = is_mobile_gpu;

        self.recommended_tier = if !self.supports_compute || self.backend_name.contains("Gl") {
            HardwareTier::Potato
        } else if self.is_software {
            HardwareTier::MobileLow
        } else if is_mobile_gpu {
            if self.max_texture_dimension_2d >= 8192 && self.max_storage_buffers_per_stage >= 8 {
                HardwareTier::MobileMid
            } else {
                HardwareTier::MobileLow
            }
        } else if is_high_discrete {
            HardwareTier::Enthusiast
        } else if self.device_type == "DiscreteGpu" {
            HardwareTier::DesktopHigh
        } else if is_integrated {
            HardwareTier::DesktopMid
        } else {
            HardwareTier::MobileMid
        };

        self.recommended_preset = match self.recommended_tier {
            HardwareTier::Potato => QualityPreset::Potato,
            HardwareTier::MobileLow => QualityPreset::Low,
            HardwareTier::MobileMid => QualityPreset::Medium,
            HardwareTier::DesktopMid => QualityPreset::High,
            HardwareTier::DesktopHigh => QualityPreset::Ultra,
            HardwareTier::Enthusiast => QualityPreset::RayTraced,
        };
    }

    /// Clamps a user-requested `GraphicsConfig` to features actually executable by this device.
    /// Returns `(clamped_config, warnings)` so the UI can transparently inform the user of fallbacks.
    pub fn sanitize_config(&self, requested: &GraphicsConfig) -> (GraphicsConfig, Vec<String>) {
        let mut cfg = requested.clone();
        let mut notes = Vec::new();

        // Clamp shadow resolution to supported texture limits
        let max_shadow = self.max_texture_dimension_2d.min(4096);
        if cfg.shadow_resolution > max_shadow {
            cfg.shadow_resolution = max_shadow;
            notes.push(format!("Shadow map clamped to {max_shadow}px for GPU limit"));
        }

        // If compute shaders or storage textures are unavailable (e.g. WebGL2 / GLES3 downlevel),
        // gracefully fall back to the single-pass Forward + Fake Graphics pipeline.
        if !self.supports_compute || !self.supports_storage_textures {
            if cfg.pipeline_path == PipelinePath::Deferred {
                cfg.pipeline_path = PipelinePath::Forward;
                notes.push("Switched to Forward path (compute/MRT downlevel device)".into());
            }
            if cfg.shadow_mode == ShadowMode::RayTracedBvh {
                cfg.shadow_mode = ShadowMode::Pcf2Cascade;
                notes.push("RT Shadows fell back to 2-Cascade PCF (no compute)".into());
            }
            if cfg.gi_mode == GiMode::RayTracedBvh1Bounce || cfg.gi_mode == GiMode::Ssgi {
                cfg.gi_mode = GiMode::FakeShHemisphere;
                notes.push("GI fell back to SH L2 Hemisphere Bounce (no compute)".into());
            }
            if cfg.reflection_mode == ReflectionMode::RayTracedBvh
                || cfg.reflection_mode == ReflectionMode::SsrHiZ
            {
                cfg.reflection_mode = ReflectionMode::AnalyticalSkyIbl;
                notes.push("Reflections fell back to Analytical Sky IBL (no compute)".into());
            }
            if cfg.ao_mode == AoMode::GtaoFullRes || cfg.ao_mode == AoMode::GtaoHalfRes {
                cfg.ao_mode = AoMode::FakeAnalytical;
                notes.push("GTAO fell back to Analytical Cavity Fake AO (no compute)".into());
            }
            if cfg.volumetric_mode == VolumetricMode::TemporalRaymarched {
                cfg.volumetric_mode = VolumetricMode::FakeHaloAerial;
                notes.push("Volumetrics fell back to Analytical Mie Halo (no compute)".into());
            }
            if cfg.aa_mode == AntiAliasingMode::Taa {
                cfg.aa_mode = AntiAliasingMode::Fxaa;
                notes.push("TAA fell back to FXAA (no compute)".into());
            }
            cfg.gpu_culling = false;
            cfg.hi_z_occlusion = false;
        }

        if !self.supports_indirect_draw {
            cfg.gpu_culling = false;
        }

        // Resolve Auto pipeline path: Deferred when using Deferred-dependent features, else Forward
        if cfg.pipeline_path == PipelinePath::Auto {
            let needs_deferred = matches!(
                cfg.ao_mode,
                AoMode::SsaoHalfRes | AoMode::GtaoHalfRes | AoMode::GtaoFullRes
            ) || matches!(
                cfg.reflection_mode,
                ReflectionMode::SsrHiZ | ReflectionMode::RayTracedBvh
            ) || matches!(
                cfg.gi_mode,
                GiMode::Ssgi | GiMode::RayTracedBvh1Bounce
            ) || cfg.shadow_mode == ShadowMode::RayTracedBvh
                || cfg.volumetric_mode == VolumetricMode::TemporalRaymarched
                || cfg.aa_mode == AntiAliasingMode::Taa;

            cfg.pipeline_path = if needs_deferred && self.supports_compute {
                PipelinePath::Deferred
            } else {
                PipelinePath::Forward
            };
        }

        // Forward path automatically upgrades/degrades incompatible screen-space compute effects cleanly
        if cfg.pipeline_path == PipelinePath::Forward {
            if cfg.shadow_mode == ShadowMode::RayTracedBvh {
                cfg.shadow_mode = ShadowMode::Pcf2Cascade;
            }
            if cfg.gi_mode != GiMode::FakeShHemisphere {
                cfg.gi_mode = GiMode::FakeShHemisphere;
            }
            if matches!(
                cfg.reflection_mode,
                ReflectionMode::SsrHiZ | ReflectionMode::RayTracedBvh
            ) {
                cfg.reflection_mode = ReflectionMode::AnalyticalSkyIbl;
            }
            if matches!(
                cfg.ao_mode,
                AoMode::SsaoHalfRes | AoMode::GtaoHalfRes | AoMode::GtaoFullRes
            ) {
                cfg.ao_mode = AoMode::FakeAnalytical;
            }
            if cfg.volumetric_mode == VolumetricMode::TemporalRaymarched {
                cfg.volumetric_mode = VolumetricMode::ScreenSpaceGodRays;
            }
            if cfg.aa_mode == AntiAliasingMode::Taa {
                cfg.aa_mode = AntiAliasingMode::Fxaa;
            }
            if cfg.sky_mode == SkyMode::PhysicalRayleighMie && self.recommended_tier == HardwareTier::Potato {
                // Allow explicit user override, only clamp on hard capability failures
            }
        }

        if cfg.bloom_mode == BloomMode::KarisDualKawase && !self.supports_hdr_render_targets {
            cfg.bloom_mode = BloomMode::Fast2Mip;
        }

        cfg.render_scale = cfg.render_scale.clamp(0.35, 1.0);
        cfg.drs_min_scale = cfg.drs_min_scale.clamp(0.35, 1.0);
        cfg.drs_max_scale = cfg.drs_max_scale.clamp(cfg.drs_min_scale, 1.0);
        cfg.volumetric_steps = cfg.volumetric_steps.clamp(6, 48);
        cfg.rt_denoiser_iterations = cfg.rt_denoiser_iterations.clamp(0, 4);
        cfg.rt_samples_per_pixel = cfg.rt_samples_per_pixel.clamp(1, 4);

        (cfg, notes)
    }
}
