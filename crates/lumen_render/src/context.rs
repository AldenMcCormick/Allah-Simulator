use lumen_core::DeviceCapabilities;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ContextError {
    #[error("Failed to create wgpu surface: {0}")]
    Surface(#[from] wgpu::CreateSurfaceError),
    #[error("No compatible GPU adapter found (WebGPU / Vulkan / DX12 / Metal / GL)")]
    NoAdapter,
    #[error("Failed to request GPU device: {0}")]
    Device(#[from] wgpu::RequestDeviceError),
}

/// Cross-platform `wgpu` GPU context supporting:
/// - Native PC (Vulkan / DX12 / Metal)
/// - Android (Vulkan / GLES3)
/// - WebAssembly (WebGPU primary + automatic WebGL2 fallback!)
/// - Headless offscreen testing (no window required!)
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface: Option<wgpu::Surface<'static>>,
    pub surface_config: Option<wgpu::SurfaceConfiguration>,
    pub surface_format: wgpu::TextureFormat,
    pub capabilities: DeviceCapabilities,
}

impl GpuContext {
    /// Initializes GPU context attached to a live window/canvas surface.
    pub async fn new_with_surface(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<Self, ContextError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(target)?;

        let adapter = Self::pick_adapter(&instance, Some(&surface)).await?;
        let (device, queue, capabilities) = Self::request_device_and_probe(&adapter).await?;

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| f.has_srgb_suffix())
            .or_else(|| surface_caps.formats.first().copied())
            .unwrap_or(wgpu::TextureFormat::Bgra8UnormSrgb);

        let present_mode = if surface_caps
            .present_modes
            .contains(&wgpu::PresentMode::Mailbox)
        {
            wgpu::PresentMode::Mailbox
        } else if surface_caps
            .present_modes
            .contains(&wgpu::PresentMode::Fifo)
        {
            wgpu::PresentMode::Fifo
        } else {
            surface_caps
                .present_modes
                .first()
                .copied()
                .unwrap_or(wgpu::PresentMode::AutoVsync)
        };

        let alpha_mode = surface_caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            surface: Some(surface),
            surface_config: Some(config),
            surface_format,
            capabilities,
        })
    }

    /// Initializes a headless GPU context for offscreen rendering, benchmarks, and CI screenshot verification.
    pub async fn new_headless() -> Result<Self, ContextError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = Self::pick_adapter(&instance, None).await?;
        let (device, queue, capabilities) = Self::request_device_and_probe(&adapter).await?;

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            surface: None,
            surface_config: None,
            surface_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            capabilities,
        })
    }

    async fn pick_adapter(
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'static>>,
    ) -> Result<wgpu::Adapter, ContextError> {
        // First try HighPerformance hardware GPU
        if let Ok(adapter) = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
        {
            return Ok(adapter);
        }

        // Next try LowPower (integrated / mobile GPU)
        if let Ok(adapter) = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
        {
            return Ok(adapter);
        }

        // Finally fall back to software adapter (SwiftShader / Lavapipe / WARP)
        instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface,
                force_fallback_adapter: true,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|_| ContextError::NoAdapter)
    }

    async fn request_device_and_probe(
        adapter: &wgpu::Adapter,
    ) -> Result<(wgpu::Device, wgpu::Queue, DeviceCapabilities), ContextError> {
        let info = adapter.get_info();
        let adapter_limits = adapter.limits();
        let adapter_features = adapter.features();
        let downlevel = adapter.get_downlevel_capabilities();

        let supports_compute = downlevel
            .flags
            .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
            && adapter_limits.max_compute_workgroup_size_x >= 64
            && adapter_limits.max_storage_buffers_per_shader_stage >= 4;

        let hdr_features = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba16Float);
        let supports_hdr_render_targets = hdr_features
            .allowed_usages
            .contains(wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
        let supports_storage_textures = supports_compute
            && hdr_features
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING)
            && adapter
                .get_texture_format_features(wgpu::TextureFormat::R32Float)
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING);

        let mut required_features = wgpu::Features::empty();
        if adapter_features.contains(wgpu::Features::FLOAT32_FILTERABLE) {
            required_features |= wgpu::Features::FLOAT32_FILTERABLE;
        }

        let required_limits = if supports_compute {
            wgpu::Limits::default().using_resolution(adapter_limits.clone())
        } else {
            wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter_limits.clone())
        };

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Lumen GPU Device"),
                required_features,
                required_limits,
                default_queue: wgpu::QueueDescriptor {
                    label: Some("Lumen Default Queue"),
                },
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await?;

        let mut caps = DeviceCapabilities {
            adapter_name: info.name.clone(),
            backend_name: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            is_software: info.device_type == wgpu::DeviceType::Cpu,
            is_mobile_like: false,
            supports_compute,
            supports_storage_buffers_in_frag: adapter_limits.max_storage_buffers_per_shader_stage
                >= 4,
            supports_storage_textures,
            supports_hdr_render_targets,
            supports_float32_filterable: required_features
                .contains(wgpu::Features::FLOAT32_FILTERABLE),
            supports_indirect_draw: downlevel
                .flags
                .contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION)
                && supports_compute,
            supports_timestamp_query: adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY),
            max_texture_dimension_2d: adapter_limits.max_texture_dimension_2d,
            max_storage_buffers_per_stage: adapter_limits.max_storage_buffers_per_shader_stage,
            max_compute_workgroup_size_x: adapter_limits.max_compute_workgroup_size_x,
            ..Default::default()
        };
        caps.classify();

        log::info!(
            "Lumen GPU initialized: {} ({:?}, {:?}) | compute={} | storage_tex={} | tier={:?} | preset={:?}",
            caps.adapter_name,
            info.backend,
            info.device_type,
            caps.supports_compute,
            caps.supports_storage_textures,
            caps.recommended_tier,
            caps.recommended_preset
        );

        Ok((device, queue, caps))
    }

    pub fn resize_surface(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if let (Some(surface), Some(cfg)) = (&self.surface, &mut self.surface_config) {
            cfg.width = width;
            cfg.height = height;
            surface.configure(&self.device, cfg);
        }
    }
}
