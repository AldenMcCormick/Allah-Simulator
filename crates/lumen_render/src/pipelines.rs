use lumen_core::{DeviceCapabilities, Vertex};

use crate::shader::{ShaderError, ShaderLibrary};

/// All render & compute pipelines plus their explicit bind group layouts.
/// Compute/Deferred pipelines are built only when the device supports compute & storage textures,
/// keeping WebGL2/Potato startup instant and error-free!
pub struct PipelineBank {
    // Shared samplers
    pub linear_sampler: wgpu::Sampler,
    pub shadow_sampler: wgpu::Sampler,

    // Always-available layouts & pipelines (PC, Android, WebGPU, WebGL2)
    pub shadow_cascade_bgl: wgpu::BindGroupLayout,
    pub draw_dynamic_bgl: wgpu::BindGroupLayout,
    pub forward_frame_bgl: wgpu::BindGroupLayout,
    pub forward_draw_mat_bgl: wgpu::BindGroupLayout,
    pub sky_bgl: wgpu::BindGroupLayout,
    pub composite_bgl: wgpu::BindGroupLayout,

    pub shadow_pipeline: wgpu::RenderPipeline,
    pub forward_pipeline: wgpu::RenderPipeline,
    pub sky_pipeline: wgpu::RenderPipeline,
    pub composite_pipeline: wgpu::RenderPipeline,

    // Compute + Deferred + Raytracing pipelines (WebGPU, Vulkan, DX12, Metal)
    pub compute_bank: Option<ComputePipelineBank>,
}

pub struct ComputePipelineBank {
    pub gbuffer_frame_bgl: wgpu::BindGroupLayout,
    pub gbuffer_pipeline: wgpu::RenderPipeline,

    pub cull_bgl: wgpu::BindGroupLayout,
    pub cull_pipeline: wgpu::ComputePipeline,

    pub hiz_copy_bgl: wgpu::BindGroupLayout,
    pub hiz_copy_pipeline: wgpu::ComputePipeline,

    pub hiz_down_bgl: wgpu::BindGroupLayout,
    pub hiz_down_pipeline: wgpu::ComputePipeline,

    pub gtao_bgl: wgpu::BindGroupLayout,
    pub gtao_pipeline: wgpu::ComputePipeline,

    pub gtao_blur_bgl: wgpu::BindGroupLayout,
    pub gtao_blur_pipeline: wgpu::ComputePipeline,

    pub raytrace_bgl: wgpu::BindGroupLayout,
    pub raytrace_pipeline: wgpu::ComputePipeline,

    pub atrous_bgl: wgpu::BindGroupLayout,
    pub atrous_pipeline: wgpu::ComputePipeline,

    pub deferred_lighting_bgl: wgpu::BindGroupLayout,
    pub deferred_lighting_pipeline: wgpu::ComputePipeline,

    pub volumetric_bgl: wgpu::BindGroupLayout,
    pub volumetric_pipeline: wgpu::ComputePipeline,

    pub taa_bgl: wgpu::BindGroupLayout,
    pub taa_pipeline: wgpu::ComputePipeline,

    pub bloom_down_bgl: wgpu::BindGroupLayout,
    pub bloom_down_pipeline: wgpu::ComputePipeline,

    pub bloom_up_bgl: wgpu::BindGroupLayout,
    pub bloom_up_pipeline: wgpu::ComputePipeline,
}

fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x4,
        3 => Float32x2,
    ];
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

fn bgl_uniform(binding: u32, vis: wgpu::ShaderStages, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, vis: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_tex2d(binding: u32, vis: wgpu::ShaderStages, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_depth2d(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_depth_array(binding: u32, vis: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Depth,
            view_dimension: wgpu::TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    }
}

fn bgl_storage_tex(
    binding: u32,
    vis: wgpu::ShaderStages,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn bgl_sampler(
    binding: u32,
    vis: wgpu::ShaderStages,
    ty: wgpu::SamplerBindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: vis,
        ty: wgpu::BindingType::Sampler(ty),
        count: None,
    }
}

impl PipelineBank {
    pub fn new(
        device: &wgpu::Device,
        shaders: &ShaderLibrary,
        surface_format: wgpu::TextureFormat,
        hdr_format: wgpu::TextureFormat,
        caps: &DeviceCapabilities,
    ) -> Result<Self, ShaderError> {
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("LinearClampSampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ShadowComparisonSampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let v_only = wgpu::ShaderStages::VERTEX;
        let f_only = wgpu::ShaderStages::FRAGMENT;

        // 1) Shadow Map Pipeline
        let shadow_cascade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ShadowCascadeBGL"),
            entries: &[bgl_uniform(0, v_only, true)],
        });
        let draw_dynamic_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DrawDynamicBGL"),
            entries: &[bgl_uniform(0, vf, true)],
        });
        let shadow_mod = shaders.create_module(device, "shadow.wgsl")?;
        let shadow_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ShadowPL"),
            bind_group_layouts: &[Some(&shadow_cascade_bgl), Some(&draw_dynamic_bgl)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ShadowPipeline"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState {
                module: &shadow_mod,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: &[Some(vertex_layout())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front), // Front-face culling reduces shadow acne!
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        // 2) Forward Single-Pass PBR Pipeline (Potato / Low / WebGL2 safe — 0 storage buffers!)
        let forward_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ForwardFrameBGL"),
            entries: &[
                bgl_uniform(0, vf, false),
                bgl_depth_array(1, f_only),
                bgl_sampler(2, f_only, wgpu::SamplerBindingType::Comparison),
                bgl_tex2d(3, f_only, true),
                bgl_sampler(4, f_only, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let forward_draw_mat_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ForwardDrawMatBGL"),
                entries: &[bgl_uniform(0, vf, true), bgl_uniform(1, f_only, true)],
            });
        let forward_mod = shaders.create_module(device, "forward.wgsl")?;
        let forward_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ForwardPL"),
            bind_group_layouts: &[Some(&forward_frame_bgl), Some(&forward_draw_mat_bgl)],
            immediate_size: 0,
        });
        let forward_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ForwardPipeline"),
            layout: Some(&forward_pl),
            vertex: wgpu::VertexState {
                module: &forward_mod,
                entry_point: Some("vs_forward"),
                compilation_options: Default::default(),
                buffers: &[Some(vertex_layout())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                // Reversed-Z! Near=1.0, Far=0.0
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &forward_mod,
                entry_point: Some("fs_forward"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // 3) Fullscreen Sky Pipeline (Forward mode)
        let sky_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SkyBGL"),
            entries: &[bgl_uniform(0, vf, false)],
        });
        let sky_mod = shaders.create_module(device, "sky.wgsl")?;
        let sky_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SkyPL"),
            bind_group_layouts: &[Some(&sky_bgl)],
            immediate_size: 0,
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("SkyPipeline"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState {
                module: &sky_mod,
                entry_point: Some("vs_sky"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &sky_mod,
                entry_point: Some("fs_sky"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: hdr_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // 4) Final Composite Swapchain Pipeline
        let composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CompositeBGL"),
            entries: &[
                bgl_uniform(0, vf, false),
                bgl_tex2d(1, f_only, true),
                bgl_tex2d(2, f_only, true),
                bgl_tex2d(3, f_only, true),
                bgl_sampler(4, f_only, wgpu::SamplerBindingType::Filtering),
            ],
        });
        let comp_mod = shaders.create_module(device, "composite.wgsl")?;
        let comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("CompositePL"),
            bind_group_layouts: &[Some(&composite_bgl)],
            immediate_size: 0,
        });
        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CompositePipeline"),
            layout: Some(&comp_pl),
            vertex: wgpu::VertexState {
                module: &comp_mod,
                entry_point: Some("vs_composite"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &comp_mod,
                entry_point: Some("fs_composite"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // 5) Compute + Deferred + Hybrid RT Pipelines (WebGPU / Vulkan / DX12 / Metal)
        let compute_bank = if caps.supports_compute && caps.supports_storage_textures {
            Some(Self::build_compute_bank(
                device,
                shaders,
                &draw_dynamic_bgl,
            )?)
        } else {
            None
        };

        Ok(Self {
            linear_sampler,
            shadow_sampler,
            shadow_cascade_bgl,
            draw_dynamic_bgl,
            forward_frame_bgl,
            forward_draw_mat_bgl,
            sky_bgl,
            composite_bgl,
            shadow_pipeline,
            forward_pipeline,
            sky_pipeline,
            composite_pipeline,
            compute_bank,
        })
    }

    fn build_compute_bank(
        device: &wgpu::Device,
        shaders: &ShaderLibrary,
        draw_dynamic_bgl: &wgpu::BindGroupLayout,
    ) -> Result<ComputePipelineBank, ShaderError> {
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let f_only = wgpu::ShaderStages::FRAGMENT;
        let c = wgpu::ShaderStages::COMPUTE;

        // G-Buffer
        let gbuffer_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GBufferFrameBGL"),
            entries: &[bgl_uniform(0, vf, false), bgl_storage(1, f_only, true)],
        });
        let gbuf_mod = shaders.create_module(device, "gbuffer.wgsl")?;
        let gbuf_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GBufferPL"),
            bind_group_layouts: &[Some(&gbuffer_frame_bgl), Some(draw_dynamic_bgl)],
            immediate_size: 0,
        });
        let gbuffer_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("GBufferPipeline"),
            layout: Some(&gbuf_pl),
            vertex: wgpu::VertexState {
                module: &gbuf_mod,
                entry_point: Some("vs_gbuffer"),
                compilation_options: Default::default(),
                buffers: &[Some(vertex_layout())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &gbuf_mod,
                entry_point: Some("fs_gbuffer"),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rg16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        });

        // GPU Frustum + Hi-Z Culling
        let cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("CullBGL"),
            entries: &[
                bgl_uniform(0, c, false),
                bgl_storage(1, c, true),
                bgl_storage(2, c, false),
                bgl_tex2d(3, c, false),
            ],
        });
        let cull_pipeline = create_compute(device, shaders, "cull.wgsl", "cs_cull", &cull_bgl)?;

        // Hi-Z Copy & Downsample
        let hiz_copy_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HiZCopyBGL"),
            entries: &[
                bgl_depth2d(0, c),
                bgl_storage_tex(1, c, wgpu::TextureFormat::R32Float),
            ],
        });
        let hiz_copy_pipeline =
            create_compute(device, shaders, "hiz_copy.wgsl", "cs_hiz_copy", &hiz_copy_bgl)?;

        let hiz_down_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HiZDownBGL"),
            entries: &[
                bgl_tex2d(0, c, false),
                bgl_storage_tex(1, c, wgpu::TextureFormat::R32Float),
            ],
        });
        let hiz_down_pipeline = create_compute(
            device,
            shaders,
            "hiz_down.wgsl",
            "cs_hiz_downsample",
            &hiz_down_bgl,
        )?;

        // GTAO + Bilateral Blur
        let gtao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GtaoBGL"),
            entries: &[
                bgl_uniform(0, c, false),
                bgl_depth2d(1, c),
                bgl_tex2d(2, c, false),
                bgl_storage_tex(3, c, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let gtao_pipeline = create_compute(device, shaders, "gtao.wgsl", "cs_gtao", &gtao_bgl)?;

        let gtao_blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GtaoBlurBGL"),
            entries: &[
                bgl_uniform(0, c, false),
                bgl_tex2d(1, c, false),
                bgl_storage_tex(2, c, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let gtao_blur_pipeline = create_compute(
            device,
            shaders,
            "gtao_blur.wgsl",
            "cs_gtao_blur",
            &gtao_blur_bgl,
        )?;

        // Compute SAH-BVH Hybrid Raytracing
        let raytrace_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("RaytraceBGL"),
            entries: &[
                bgl_uniform(0, c, false),
                bgl_depth2d(1, c),
                bgl_tex2d(2, c, false),
                bgl_tex2d(3, c, false),
                bgl_storage(4, c, true),
                bgl_storage(5, c, true),
                bgl_storage(6, c, true),
                bgl_storage_tex(7, c, wgpu::TextureFormat::Rgba16Float),
                bgl_storage_tex(8, c, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let raytrace_pipeline = create_compute(
            device,
            shaders,
            "raytrace.wgsl",
            "cs_raytrace",
            &raytrace_bgl,
        )?;

        // SVGF À-Trous Denoiser
        let atrous_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("AtrousBGL"),
            entries: &[
                bgl_uniform(0, c, false),
                bgl_uniform(1, c, false),
                bgl_depth2d(2, c),
                bgl_tex2d(3, c, false),
                bgl_tex2d(4, c, false),
                bgl_tex2d(5, c, false),
                bgl_tex2d(6, c, false),
                bgl_storage_tex(7, c, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let atrous_pipeline =
            create_compute(device, shaders, "atrous.wgsl", "cs_atrous", &atrous_bgl)?;

        // Deferred Lighting
        let deferred_lighting_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("DeferredLightingBGL"),
                entries: &[
                    bgl_uniform(0, c, false),
                    bgl_depth2d(1, c),
                    bgl_tex2d(2, c, false),
                    bgl_tex2d(3, c, false),
                    bgl_tex2d(4, c, false),
                    bgl_tex2d(5, c, false),
                    bgl_tex2d(6, c, true),
                    bgl_tex2d(7, c, true),
                    bgl_tex2d(8, c, true),
                    bgl_tex2d(9, c, true),
                    bgl_depth_array(10, c),
                    bgl_sampler(11, c, wgpu::SamplerBindingType::Comparison),
                    bgl_tex2d(12, c, true),
                    bgl_sampler(13, c, wgpu::SamplerBindingType::Filtering),
                    bgl_storage_tex(14, c, wgpu::TextureFormat::Rgba16Float),
                ],
            });
        let deferred_lighting_pipeline = create_compute(
            device,
            shaders,
            "deferred_lighting.wgsl",
            "cs_deferred_lighting",
            &deferred_lighting_bgl,
        )?;

        // Volumetric God Rays
        let volumetric_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VolumetricBGL"),
            entries: &[
                bgl_uniform(0, c, false),
                bgl_depth2d(1, c),
                bgl_depth_array(2, c),
                bgl_sampler(3, c, wgpu::SamplerBindingType::Comparison),
                bgl_tex2d(4, c, true),
                bgl_sampler(5, c, wgpu::SamplerBindingType::Filtering),
                bgl_storage_tex(6, c, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let volumetric_pipeline = create_compute(
            device,
            shaders,
            "volumetric.wgsl",
            "cs_volumetric",
            &volumetric_bgl,
        )?;

        // TAA
        let taa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("TaaBGL"),
            entries: &[
                bgl_uniform(0, c, false),
                bgl_tex2d(1, c, false),
                bgl_tex2d(2, c, true),
                bgl_depth2d(3, c),
                bgl_tex2d(4, c, false),
                bgl_sampler(5, c, wgpu::SamplerBindingType::Filtering),
                bgl_storage_tex(6, c, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let taa_pipeline = create_compute(device, shaders, "taa.wgsl", "cs_taa", &taa_bgl)?;

        // Bloom Downsample & Upsample
        let bloom_down_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("BloomDownBGL"),
            entries: &[
                bgl_uniform(0, c, false),
                bgl_tex2d(1, c, true),
                bgl_sampler(2, c, wgpu::SamplerBindingType::Filtering),
                bgl_storage_tex(3, c, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let bloom_down_pipeline = create_compute(
            device,
            shaders,
            "bloom_down.wgsl",
            "cs_bloom_down",
            &bloom_down_bgl,
        )?;

        let bloom_up_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("BloomUpBGL"),
            entries: &[
                bgl_uniform(0, c, false),
                bgl_tex2d(1, c, true),
                bgl_tex2d(2, c, false),
                bgl_sampler(3, c, wgpu::SamplerBindingType::Filtering),
                bgl_storage_tex(4, c, wgpu::TextureFormat::Rgba16Float),
            ],
        });
        let bloom_up_pipeline = create_compute(
            device,
            shaders,
            "bloom_up.wgsl",
            "cs_bloom_up",
            &bloom_up_bgl,
        )?;

        Ok(ComputePipelineBank {
            gbuffer_frame_bgl,
            gbuffer_pipeline,
            cull_bgl,
            cull_pipeline,
            hiz_copy_bgl,
            hiz_copy_pipeline,
            hiz_down_bgl,
            hiz_down_pipeline,
            gtao_bgl,
            gtao_pipeline,
            gtao_blur_bgl,
            gtao_blur_pipeline,
            raytrace_bgl,
            raytrace_pipeline,
            atrous_bgl,
            atrous_pipeline,
            deferred_lighting_bgl,
            deferred_lighting_pipeline,
            volumetric_bgl,
            volumetric_pipeline,
            taa_bgl,
            taa_pipeline,
            bloom_down_bgl,
            bloom_down_pipeline,
            bloom_up_bgl,
            bloom_up_pipeline,
        })
    }
}

fn create_compute(
    device: &wgpu::Device,
    shaders: &ShaderLibrary,
    file: &str,
    entry: &str,
    bgl: &wgpu::BindGroupLayout,
) -> Result<wgpu::ComputePipeline, ShaderError> {
    let module = shaders.create_module(device, file)?;
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(file),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    Ok(
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(file),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        }),
    )
}
