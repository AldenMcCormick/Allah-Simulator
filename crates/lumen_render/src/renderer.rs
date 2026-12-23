use bytemuck::Zeroable;
use glam::{Mat4, Vec2, Vec3};
use lumen_core::{
    AntiAliasingMode, AoMode, BloomMode, DeviceCapabilities, DynamicResolutionController,
    FrameStats, GraphicsConfig, PassCategory, PassDesc, PipelinePath, QualityPreset, RenderGraph,
    Scene, VolumetricMode,
};
use lumen_math::{
    AtmosphereParams, CameraProjection, Frustum, ShL2, camera::compute_csm_cascades,
    evaluate_physical_sky,
};
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::{
    context::GpuContext,
    gpu_types::{
        AtrousParams, BloomDownParams, BloomUpParams, BlurParams, CullInstance, CullUniform,
        DrawIndexedIndirectArgs, DrawUniformPadded, FrameUniform, GpuMaterial, GpuMaterialPadded,
        ShadowCascadeUniform, encode_aa_mode, encode_ao_mode, encode_debug_view, encode_gi_mode,
        encode_post_bitflags, encode_reflection_mode, encode_shadow_mode, encode_sky_mode,
        encode_tonemap_mode, encode_volumetric_mode,
    },
    pipelines::PipelineBank,
    resources::{BLOOM_MIPS, RenderTargets, ShadowResources, Texture2D, create_brdf_lut_texture},
    shader::{ShaderError, ShaderLibrary},
};

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("Shader error: {0}")]
    Shader(#[from] ShaderError),
    #[error("Surface error: {0}")]
    Surface(String),
}

#[derive(Debug, Clone, Copy)]
struct MeshRange {
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
}

struct SceneGpuBuffers {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    mesh_ranges: Vec<MeshRange>,
    draw_uniform_buffer: wgpu::Buffer,
    material_uniform_buffer: wgpu::Buffer,
    material_storage_buffer: Option<wgpu::Buffer>,
    cull_instance_buffer: Option<wgpu::Buffer>,
    indirect_buffer: Option<wgpu::Buffer>,
    bvh_nodes_buffer: Option<wgpu::Buffer>,
    bvh_tris_buffer: Option<wgpu::Buffer>,
    instance_capacity: usize,
    material_capacity: usize,
    bvh_node_count: u32,
    bvh_tri_count: u32,
}

/// The main Lumen cross-platform rendering engine.
///
/// Orchestrates both the high-end Compute/Deferred/Hybrid-RT pipeline and the
/// zero-storage-buffer Forward/Potato/WebGL2 fallback pipeline behind one clean API.
pub struct LumenRenderer {
    pub ctx: GpuContext,
    shaders: ShaderLibrary,
    pipelines: PipelineBank,
    targets: RenderTargets,
    shadows: ShadowResources,
    brdf_lut: Texture2D,

    // Persistent uniform buffers
    frame_uniform_buf: wgpu::Buffer,
    shadow_cascade_buf: wgpu::Buffer,
    cull_uniform_buf: wgpu::Buffer,
    blur_h_buf: wgpu::Buffer,
    blur_v_buf: wgpu::Buffer,
    atrous_param_bufs: Vec<wgpu::Buffer>,
    bloom_down_bufs: Vec<wgpu::Buffer>,
    bloom_up_bufs: Vec<wgpu::Buffer>,

    scene_gpu: Option<SceneGpuBuffers>,

    // Runtime configuration & state
    requested_config: GraphicsConfig,
    active_config: GraphicsConfig,
    fallback_notes: Vec<String>,
    drs: DynamicResolutionController,
    stats: FrameStats,

    surface_width: u32,
    surface_height: u32,
    frame_index: u64,
    has_history: bool,
    prev_unjittered_vp: Mat4,
    prev_jitter: Vec2,
    history_parity: usize,

    // Cached SH sky irradiance (recomputed only when sun changes)
    cached_sun_key: [f32; 4],
    cached_sh: ShL2,
    cached_sun_color: Vec3,
    smoothed_exposure: f32,
}

impl LumenRenderer {
    pub fn new(ctx: GpuContext, width: u32, height: u32) -> Result<Self, RenderError> {
        let w = width.max(1);
        let h = height.max(1);
        let shaders = ShaderLibrary::new();

        let requested_config = GraphicsConfig::from_preset(ctx.capabilities.recommended_preset);
        let (active_config, fallback_notes) = ctx.capabilities.sanitize_config(&requested_config);

        let render_w = ((w as f32) * active_config.render_scale).round().max(1.0) as u32;
        let render_h = ((h as f32) * active_config.render_scale).round().max(1.0) as u32;

        let targets = RenderTargets::new(&ctx.device, &ctx.queue, render_w, render_h, &ctx.capabilities);
        let shadows = ShadowResources::new(&ctx.device, active_config.shadow_resolution);
        let brdf_lut = create_brdf_lut_texture(&ctx.device, &ctx.queue);

        let pipelines = PipelineBank::new(
            &ctx.device,
            &shaders,
            ctx.surface_format,
            targets.hdr_format,
            &ctx.capabilities,
        )?;

        let frame_uniform_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("FrameUniformBuffer"),
            contents: bytemuck::bytes_of(&FrameUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let shadow_cascade_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ShadowCascadeBuffer"),
            contents: bytemuck::cast_slice(&[ShadowCascadeUniform::zeroed(); 4]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let cull_uniform_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("CullUniformBuffer"),
            contents: bytemuck::bytes_of(&CullUniform::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let blur_h_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BlurHParams"),
            contents: bytemuck::bytes_of(&BlurParams {
                direction: [1, 0],
                _pad: [0, 0],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let blur_v_buf = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BlurVParams"),
            contents: bytemuck::bytes_of(&BlurParams {
                direction: [0, 1],
                _pad: [0, 0],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        // Pre-allocate À-Trous step buffers for up to 4 steps x 2 signal types (refl+gi)
        let mut atrous_param_bufs = Vec::with_capacity(8);
        for is_gi in 0..2u32 {
            for step_i in 0..4u32 {
                let params = AtrousParams {
                    step_size: 1 << step_i,
                    is_gi,
                    temporal_blend: if step_i == 0 { 0.84 } else { 0.0 },
                    _pad: 0,
                };
                atrous_param_bufs.push(ctx.device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("AtrousParams"),
                        contents: bytemuck::bytes_of(&params),
                        usage: wgpu::BufferUsages::UNIFORM,
                    },
                ));
            }
        }

        let mut bloom_down_bufs = Vec::with_capacity(BLOOM_MIPS);
        let mut bloom_up_bufs = Vec::with_capacity(BLOOM_MIPS);
        for mip in 0..BLOOM_MIPS {
            bloom_down_bufs.push(ctx.device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("BloomDownParams"),
                    contents: bytemuck::bytes_of(&BloomDownParams {
                        threshold: active_config.bloom_threshold,
                        is_first_mip: u32::from(mip == 0),
                        filter_radius: 1.0,
                        _pad: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                },
            ));
            bloom_up_bufs.push(ctx.device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some("BloomUpParams"),
                    contents: bytemuck::bytes_of(&BloomUpParams {
                        filter_radius: 1.15,
                        blend_weight: 0.85,
                        _pad0: 0,
                        _pad1: 0,
                    }),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                },
            ));
        }

        let mut drs = DynamicResolutionController::default();
        drs.update(1.0 / 60.0, &active_config);

        Ok(Self {
            ctx,
            shaders,
            pipelines,
            targets,
            shadows,
            brdf_lut,
            frame_uniform_buf,
            shadow_cascade_buf,
            cull_uniform_buf,
            blur_h_buf,
            blur_v_buf,
            atrous_param_bufs,
            bloom_down_bufs,
            bloom_up_bufs,
            scene_gpu: None,
            requested_config,
            active_config,
            fallback_notes,
            drs,
            stats: FrameStats::default(),
            surface_width: w,
            surface_height: h,
            frame_index: 0,
            has_history: false,
            prev_unjittered_vp: Mat4::IDENTITY,
            prev_jitter: Vec2::ZERO,
            history_parity: 0,
            cached_sun_key: [f32::NAN; 4],
            cached_sh: ShL2::ZERO,
            cached_sun_color: Vec3::ONE,
            smoothed_exposure: 1.05,
        })
    }

    pub fn capabilities(&self) -> &DeviceCapabilities {
        &self.ctx.capabilities
    }

    pub fn shader_library(&self) -> &ShaderLibrary {
        &self.shaders
    }

    pub fn config(&self) -> &GraphicsConfig {
        &self.active_config
    }

    pub fn requested_config(&self) -> &GraphicsConfig {
        &self.requested_config
    }

    pub fn stats(&self) -> &FrameStats {
        &self.stats
    }

    pub fn set_preset(&mut self, preset: QualityPreset) {
        self.set_config(GraphicsConfig::from_preset(preset));
    }

    pub fn set_config(&mut self, config: GraphicsConfig) {
        let prev_shadow_res = self.active_config.shadow_resolution;
        let prev_scale = self.active_config.render_scale;
        let prev_path = self.active_config.pipeline_path;

        self.requested_config = config;
        let (sanitized, notes) = self.ctx.capabilities.sanitize_config(&self.requested_config);
        self.active_config = sanitized;
        self.fallback_notes = notes;

        if self.active_config.shadow_resolution != prev_shadow_res {
            self.shadows =
                ShadowResources::new(&self.ctx.device, self.active_config.shadow_resolution);
        }
        if (self.active_config.render_scale - prev_scale).abs() > 1e-3
            || self.active_config.pipeline_path != prev_path
        {
            self.reallocate_render_targets(self.active_config.render_scale);
        }
        // Refresh bloom threshold uniform on mip 0
        self.ctx.queue.write_buffer(
            &self.bloom_down_bufs[0],
            0,
            bytemuck::bytes_of(&BloomDownParams {
                threshold: self.active_config.bloom_threshold,
                is_first_mip: 1,
                filter_radius: 1.0,
                _pad: 0,
            }),
        );
        self.has_history = false;
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_width = width;
        self.surface_height = height;
        self.ctx.resize_surface(width, height);
        let scale = if self.active_config.drs_enabled {
            self.drs.current_scale()
        } else {
            self.active_config.render_scale
        };
        self.reallocate_render_targets(scale);
    }

    fn reallocate_render_targets(&mut self, scale: f32) {
        let rw = ((self.surface_width as f32) * scale).round().max(1.0) as u32;
        let rh = ((self.surface_height as f32) * scale).round().max(1.0) as u32;
        if rw != self.targets.width || rh != self.targets.height {
            self.targets = RenderTargets::new(
                &self.ctx.device,
                &self.ctx.queue,
                rw,
                rh,
                &self.ctx.capabilities,
            );
            self.has_history = false;
        }
    }

    /// Uploads static geometry, materials, per-instance transforms, and SAH BVH to the GPU.
    fn sync_scene(&mut self, scene: &mut Scene) {
        let supports_compute = self.pipelines.compute_bank.is_some();

        // Rebuild static geometry & BVH when dirty or first frame
        let needs_rebuild = self.scene_gpu.is_none() || scene.static_dirty;
        if needs_rebuild {
            let mut all_vertices = Vec::new();
            let mut all_indices = Vec::new();
            let mut mesh_ranges = Vec::with_capacity(scene.meshes.len());

            for mesh in &scene.meshes {
                let base_vertex = all_vertices.len() as i32;
                let first_index = all_indices.len() as u32;
                all_vertices.extend_from_slice(&mesh.vertices);
                all_indices.extend_from_slice(&mesh.indices);
                mesh_ranges.push(MeshRange {
                    first_index,
                    index_count: mesh.indices.len() as u32,
                    base_vertex,
                });
            }

            if all_vertices.is_empty() {
                all_vertices.push(lumen_core::Vertex::new(
                    Vec3::ZERO,
                    Vec3::Y,
                    Vec3::X,
                    Vec2::ZERO,
                ));
                all_indices.extend_from_slice(&[0, 0, 0]);
            }

            let vertex_buffer =
                self.ctx
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("MergedVertexBuffer"),
                        contents: bytemuck::cast_slice(&all_vertices),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
            let index_buffer =
                self.ctx
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("MergedIndexBuffer"),
                        contents: bytemuck::cast_slice(&all_indices),
                        usage: wgpu::BufferUsages::INDEX,
                    });

            let inst_cap = scene.instances.len().max(1);
            let mat_cap = scene.materials.len().max(1);

            let draw_uniform_buffer = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("DrawUniformDynamicBuffer"),
                size: (inst_cap * std::mem::size_of::<DrawUniformPadded>()) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let material_uniform_buffer = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("MaterialUniformDynamicBuffer"),
                size: (mat_cap * std::mem::size_of::<GpuMaterialPadded>()) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let (material_storage_buffer, cull_instance_buffer, indirect_buffer) =
                if supports_compute {
                    let mat_s = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("MaterialStorageBuffer"),
                        size: (mat_cap * std::mem::size_of::<GpuMaterial>()) as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let cull_s = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("CullInstanceBuffer"),
                        size: (inst_cap * std::mem::size_of::<CullInstance>()) as u64,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let ind_s = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("IndirectDrawArgsBuffer"),
                        size: (inst_cap * std::mem::size_of::<DrawIndexedIndirectArgs>()) as u64,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::INDIRECT
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    (Some(mat_s), Some(cull_s), Some(ind_s))
                } else {
                    (None, None, None)
                };

            self.scene_gpu = Some(SceneGpuBuffers {
                vertex_buffer,
                index_buffer,
                mesh_ranges,
                draw_uniform_buffer,
                material_uniform_buffer,
                material_storage_buffer,
                cull_instance_buffer,
                indirect_buffer,
                bvh_nodes_buffer: None,
                bvh_tris_buffer: None,
                instance_capacity: inst_cap,
                material_capacity: mat_cap,
                bvh_node_count: 0,
                bvh_tri_count: 0,
            });
            scene.static_dirty = false;
            scene.bvh_dirty = true;
        }

        // Rebuild & upload SAH BVH when dirty (or every 3 frames when RT is active & dynamic objects move!)
        let rt_active = self.active_config.uses_raytracing() && supports_compute;
        let dynamic_bvh_tick = rt_active && (self.frame_index % 3 == 0);
        if (scene.bvh_dirty || dynamic_bvh_tick) && supports_compute {
            scene.rebuild_bvh();
            if let Some(gpu) = &mut self.scene_gpu {
                gpu.bvh_node_count = scene.bvh.nodes.len() as u32;
                gpu.bvh_tri_count = scene.bvh.triangles.len() as u32;
                gpu.bvh_nodes_buffer = Some(self.ctx.device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("BvhNodesBuffer"),
                        contents: bytemuck::cast_slice(&scene.bvh.nodes),
                        usage: wgpu::BufferUsages::STORAGE,
                    },
                ));
                gpu.bvh_tris_buffer = Some(self.ctx.device.create_buffer_init(
                    &wgpu::util::BufferInitDescriptor {
                        label: Some("BvhTrianglesBuffer"),
                        contents: bytemuck::cast_slice(&scene.bvh.triangles),
                        usage: wgpu::BufferUsages::STORAGE,
                    },
                ));
            }
        }

        // Ensure BVH buffers exist on compute devices even before RT mode is toggled on
        if supports_compute {
            if let Some(gpu) = &mut self.scene_gpu {
                if gpu.bvh_nodes_buffer.is_none() {
                    if scene.bvh.nodes.is_empty() {
                        scene.rebuild_bvh();
                    }
                    gpu.bvh_node_count = scene.bvh.nodes.len() as u32;
                    gpu.bvh_tri_count = scene.bvh.triangles.len() as u32;
                    gpu.bvh_nodes_buffer = Some(self.ctx.device.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("BvhNodesBuffer"),
                            contents: bytemuck::cast_slice(&scene.bvh.nodes),
                            usage: wgpu::BufferUsages::STORAGE,
                        },
                    ));
                    gpu.bvh_tris_buffer = Some(self.ctx.device.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("BvhTrianglesBuffer"),
                            contents: bytemuck::cast_slice(&scene.bvh.triangles),
                            usage: wgpu::BufferUsages::STORAGE,
                        },
                    ));
                }
            }
        }

        // Upload per-frame instance transforms, materials, and culling bounds
        if let Some(gpu) = &self.scene_gpu {
            let draw_data: Vec<DrawUniformPadded> = scene
                .instances
                .iter()
                .take(gpu.instance_capacity)
                .map(|inst| {
                    DrawUniformPadded::from_transforms(
                        inst.model,
                        inst.prev_model,
                        inst.material_id as u32,
                    )
                })
                .collect();
            if !draw_data.is_empty() {
                self.ctx
                    .queue
                    .write_buffer(&gpu.draw_uniform_buffer, 0, bytemuck::cast_slice(&draw_data));
            }

            let mat_padded: Vec<GpuMaterialPadded> = scene
                .materials
                .iter()
                .take(gpu.material_capacity)
                .map(GpuMaterialPadded::from)
                .collect();
            if !mat_padded.is_empty() {
                self.ctx.queue.write_buffer(
                    &gpu.material_uniform_buffer,
                    0,
                    bytemuck::cast_slice(&mat_padded),
                );
            }

            if let Some(mat_storage) = &gpu.material_storage_buffer {
                let mat_tight: Vec<GpuMaterial> = scene
                    .materials
                    .iter()
                    .take(gpu.material_capacity)
                    .map(GpuMaterial::from)
                    .collect();
                if !mat_tight.is_empty() {
                    self.ctx
                        .queue
                        .write_buffer(mat_storage, 0, bytemuck::cast_slice(&mat_tight));
                }
            }

            if let Some(cull_buf) = &gpu.cull_instance_buffer {
                let cull_insts: Vec<CullInstance> = scene
                    .instances
                    .iter()
                    .take(gpu.instance_capacity)
                    .enumerate()
                    .map(|(idx, inst)| {
                        let range = gpu.mesh_ranges[inst.mesh_id];
                        CullInstance {
                            aabb_min: [
                                inst.world_aabb.min[0],
                                inst.world_aabb.min[1],
                                inst.world_aabb.min[2],
                                range.index_count as f32,
                            ],
                            aabb_max: [
                                inst.world_aabb.max[0],
                                inst.world_aabb.max[1],
                                inst.world_aabb.max[2],
                                range.first_index as f32,
                            ],
                            sphere: inst.world_sphere.center_radius,
                            draw_meta: [range.base_vertex as u32, idx as u32, 0, 0],
                        }
                    })
                    .collect();
                if !cull_insts.is_empty() {
                    self.ctx
                        .queue
                        .write_buffer(cull_buf, 0, bytemuck::cast_slice(&cull_insts));
                }
            }
        }
    }

    fn update_atmosphere_sh(&mut self, scene: &Scene) {
        let sun_dir = scene.sun.direction();
        let key = [
            sun_dir.x,
            sun_dir.y,
            sun_dir.z,
            scene.sun.intensity + scene.sun.turbidity * 100.0,
        ];
        let changed = key
            .iter()
            .zip(self.cached_sun_key.iter())
            .any(|(a, b)| (a - b).abs() > 1e-3 || b.is_nan());

        if changed {
            let params = AtmosphereParams {
                sun_direction: sun_dir,
                sun_intensity: scene.sun.intensity,
                turbidity: scene.sun.turbidity,
                ..Default::default()
            };
            self.cached_sh = ShL2::project_irradiance(128, |dir| {
                evaluate_physical_sky(dir, &params, false)
            });

            // Compute physical solar transmittance tint directly from sun airmass
            let sun_y = sun_dir.y.max(0.02);
            let airmass = 1.0 / (sun_y + 0.15 * (sun_y * 90.0 + 3.885).powf(-1.253));
            let beta = Vec3::new(5.8e-3, 13.5e-3, 33.1e-3) * 8.0
                + Vec3::splat(2.1e-3 * scene.sun.turbidity) * 1.8
                + Vec3::new(0.65e-3, 1.88e-3, 0.085e-3) * 4.5;
            let tau = beta * airmass;
            let trans = Vec3::new((-tau.x).exp(), (-tau.y).exp(), (-tau.z).exp());
            let elev_fade = ((sun_dir.y + 0.06) / 0.16).clamp(0.0, 1.0);
            self.cached_sun_color = (trans * elev_fade).max(Vec3::splat(0.02));
            self.cached_sun_key = key;
        }
    }

    fn build_render_graph(&self, use_deferred: bool) -> RenderGraph {
        let cfg = &self.active_config;
        let mut g = RenderGraph::new();

        if use_deferred {
            g.add_pass(
                PassDesc::new("GpuFrustumHiZCull", PassCategory::Culling)
                    .write("indirect_args")
                    .enabled(cfg.gpu_culling),
            );
            g.add_pass(
                PassDesc::new("CascadedShadowMaps", PassCategory::Shadow)
                    .write("csm_depth")
                    .enabled(cfg.cascade_count() > 0),
            );
            g.add_pass(
                PassDesc::new("DeferredGBuffer", PassCategory::Geometry)
                    .read("indirect_args")
                    .write("gbuffer")
                    .write("scene_depth"),
            );
            g.add_pass(
                PassDesc::new("HiZDepthPyramid", PassCategory::DepthPyramid)
                    .read("scene_depth")
                    .write("hiz_pyramid")
                    .enabled(cfg.hi_z_occlusion),
            );
            g.add_pass(
                PassDesc::new("GtaoBilateral", PassCategory::ScreenSpace)
                    .read("gbuffer")
                    .read("scene_depth")
                    .write("ao_tex")
                    .enabled(matches!(
                        cfg.ao_mode,
                        AoMode::SsaoHalfRes | AoMode::GtaoHalfRes | AoMode::GtaoFullRes
                    )),
            );
            g.add_pass(
                PassDesc::new("BvhHybridRaytrace", PassCategory::RayTracing)
                    .read("gbuffer")
                    .read("scene_depth")
                    .write("rt_raw")
                    .enabled(cfg.uses_raytracing()),
            );
            g.add_pass(
                PassDesc::new("SvgfAtrousDenoise", PassCategory::RayTracing)
                    .read("rt_raw")
                    .read("gbuffer")
                    .write("rt_denoised")
                    .enabled(cfg.uses_raytracing() && cfg.rt_denoiser_iterations > 0),
            );
            g.add_pass(
                PassDesc::new("DeferredPbrLighting", PassCategory::Lighting)
                    .read("gbuffer")
                    .read("scene_depth")
                    .read("hiz_pyramid")
                    .read("csm_depth")
                    .read("ao_tex")
                    .read("rt_denoised")
                    .read("rt_raw")
                    .write("hdr_lit"),
            );
            g.add_pass(
                PassDesc::new("VolumetricGodRays", PassCategory::Volumetric)
                    .read("scene_depth")
                    .read("csm_depth")
                    .write("vol_tex")
                    .enabled(matches!(
                        cfg.volumetric_mode,
                        VolumetricMode::ScreenSpaceGodRays | VolumetricMode::TemporalRaymarched
                    )),
            );
            g.add_pass(
                PassDesc::new("TemporalAA", PassCategory::PostProcess)
                    .read("hdr_lit")
                    .read("gbuffer")
                    .write("hdr_resolved")
                    .enabled(cfg.aa_mode == AntiAliasingMode::Taa),
            );
            g.add_pass(
                PassDesc::new("KarisDualKawaseBloom", PassCategory::PostProcess)
                    .read("hdr_resolved")
                    .read("hdr_lit")
                    .write("bloom_tex")
                    .enabled(cfg.bloom_mode != BloomMode::Off),
            );
            g.add_pass(
                PassDesc::new("SwapchainComposite", PassCategory::PostProcess)
                    .read("hdr_resolved")
                    .read("hdr_lit")
                    .read("vol_tex")
                    .read("bloom_tex")
                    .write("swapchain")
                    .output(),
            );
        } else {
            g.add_pass(
                PassDesc::new("CascadedShadowMaps", PassCategory::Shadow)
                    .write("csm_depth")
                    .enabled(cfg.cascade_count() > 0),
            );
            g.add_pass(
                PassDesc::new("ForwardSinglePassPbr", PassCategory::Geometry)
                    .read("csm_depth")
                    .write("hdr_forward")
                    .write("scene_depth"),
            );
            g.add_pass(
                PassDesc::new("FullscreenSky", PassCategory::Lighting)
                    .read("scene_depth")
                    .write("hdr_forward"),
            );
            g.add_pass(
                PassDesc::new("SwapchainComposite", PassCategory::PostProcess)
                    .read("hdr_forward")
                    .write("swapchain")
                    .output(),
            );
        }

        g
    }

    /// Renders one complete frame to the active window/canvas surface.
    pub fn render_to_surface(&mut self, scene: &mut Scene, dt: f32) -> Result<(), RenderError> {
        // Dynamic Resolution Scaling update
        let drs_scale = self.drs.update(dt, &self.active_config);
        if self.active_config.drs_enabled {
            self.reallocate_render_targets(drs_scale);
        }

        let Some(surface) = &self.ctx.surface else {
            return Ok(());
        };
        let frame_tex = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.ctx
                    .resize_surface(self.surface_width, self.surface_height);
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(RenderError::Surface("Surface validation failed".into()));
            }
        };

        let target_view = frame_tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.render_into_view(scene, &target_view, dt);
        self.ctx.queue.present(frame_tex);
        Ok(())
    }

    /// Renders a frame to an offscreen RGBA8 buffer (for automated native tests & visual screenshots!).
    pub fn render_to_rgba8(
        &mut self,
        scene: &mut Scene,
        width: u32,
        height: u32,
        warmup_frames: u32,
    ) -> Vec<u8> {
        let w = width.max(64);
        let h = height.max(64);
        self.surface_width = w;
        self.surface_height = h;
        self.reallocate_render_targets(self.active_config.render_scale);

        let offscreen = Texture2D::new(
            &self.ctx.device,
            "HeadlessOutput",
            w,
            h,
            self.ctx.surface_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );

        let total = warmup_frames.max(1);
        for _ in 0..total {
            scene.update(1.0 / 60.0);
            self.render_into_view(scene, &offscreen.view, 1.0 / 60.0);
        }

        let bytes_per_pixel = 4u32;
        let unpadded_row = w * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = unpadded_row.div_ceil(align) * align;

        let readback = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("HeadlessReadback"),
            size: (padded_row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder =
            self.ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("ReadbackEncoder"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &offscreen.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.ctx.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.ctx.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();

        let mapped = slice.get_mapped_range().expect("map readback buffer");
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            let src_start = (y * padded_row) as usize;
            let dst_start = (y * unpadded_row) as usize;
            pixels[dst_start..dst_start + unpadded_row as usize]
                .copy_from_slice(&mapped[src_start..src_start + unpadded_row as usize]);
        }
        drop(mapped);
        readback.unmap();
        pixels
    }

    fn render_into_view(&mut self, scene: &mut Scene, output_view: &wgpu::TextureView, dt: f32) {
        self.sync_scene(scene);
        self.update_atmosphere_sh(scene);

        let use_deferred = self.active_config.pipeline_path == PipelinePath::Deferred
            && self.pipelines.compute_bank.is_some()
            && self.targets.compute_targets.is_some();

        let render_w = self.targets.width;
        let render_h = self.targets.height;
        let aspect = (render_w as f32) / (render_h.max(1) as f32);

        let proj_helper = CameraProjection::new(
            scene.camera.fov_y_deg.to_radians(),
            aspect,
            scene.camera.near,
        );
        let view = scene.camera.view_matrix();
        let unjittered_proj = proj_helper.perspective_infinite_reverse_rh();
        let unjittered_vp = unjittered_proj * view;

        let taa_active = use_deferred && self.active_config.aa_mode == AntiAliasingMode::Taa;
        let jitter = if taa_active {
            CameraProjection::taa_jitter_ndc(self.frame_index, render_w, render_h)
        } else {
            Vec2::ZERO
        };
        let proj = if taa_active {
            proj_helper.jittered_projection(jitter)
        } else {
            unjittered_proj
        };
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();
        let prev_vp = if self.has_history {
            self.prev_unjittered_vp
        } else {
            unjittered_vp
        };

        // Compute texel-snapped Cascaded Shadow Maps
        let cascade_count = self.active_config.cascade_count();
        let cascades = compute_csm_cascades(
            view,
            scene.camera.fov_y_deg.to_radians(),
            aspect,
            scene.camera.near,
            65.0,
            scene.sun.direction(),
            cascade_count.max(1),
            self.shadows.resolution,
            0.75,
        );

        let mut cascade_splits = [65.0f32; 4];
        let mut cascade_texels = [0.05f32; 4];
        let mut cascade_radii = [0.008f32; 4];
        let mut cascade_vps = [Mat4::IDENTITY.to_cols_array_2d(); 4];
        let mut cascade_uniforms = [ShadowCascadeUniform::zeroed(); 4];

        for (i, c) in cascades.iter().enumerate().take(4) {
            cascade_splits[i] = c.split_far;
            cascade_texels[i] = c.texel_world_size;
            cascade_radii[i] = c.light_radius_uv;
            cascade_vps[i] = c.view_proj.to_cols_array_2d();
            cascade_uniforms[i].light_view_proj = c.view_proj.to_cols_array_2d();
        }
        self.ctx
            .queue
            .write_buffer(&self.shadow_cascade_buf, 0, bytemuck::cast_slice(&cascade_uniforms));

        // Physically-grounded auto-exposure adaptation (keeps both sunset and noon balanced!)
        let sun_elev = scene.sun.direction().y.clamp(-0.05, 1.0);
        let auto_ev = 1.38 - 0.52 * sun_elev.clamp(0.0, 1.0).powf(0.55);
        let target_ev = if self.active_config.auto_exposure {
            auto_ev * self.active_config.exposure
        } else {
            self.active_config.exposure
        };
        let adapt = 1.0 - (-3.5 * dt.clamp(0.001, 0.1)).exp();
        self.smoothed_exposure += (target_ev - self.smoothed_exposure) * adapt;

        // Pack point lights
        let mut pl_pos = [[0.0f32; 4]; 8];
        let mut pl_col = [[0.0f32; 4]; 8];
        let pl_count = scene.point_lights.len().min(8);
        for (i, pl) in scene.point_lights.iter().take(8).enumerate() {
            pl_pos[i] = [pl.position.x, pl.position.y, pl.position.z, pl.radius];
            pl_col[i] = [pl.color.x, pl.color.y, pl.color.z, pl.intensity];
        }

        let (bvh_nodes, bvh_tris) = self
            .scene_gpu
            .as_ref()
            .map(|g| (g.bvh_node_count, g.bvh_tri_count))
            .unwrap_or((0, 0));

        let sun_dir = scene.sun.direction();
        let frame_u = FrameUniform {
            view_proj: view_proj.to_cols_array_2d(),
            unjittered_view_proj: unjittered_vp.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            prev_view_proj: prev_vp.to_cols_array_2d(),
            view: view.to_cols_array_2d(),
            proj: proj.to_cols_array_2d(),
            camera_pos: [
                scene.camera.position.x,
                scene.camera.position.y,
                scene.camera.position.z,
                scene.camera.near,
            ],
            sun_dir_intensity: [sun_dir.x, sun_dir.y, sun_dir.z, scene.sun.intensity],
            sun_color_turbidity: [
                self.cached_sun_color.x,
                self.cached_sun_color.y,
                self.cached_sun_color.z,
                scene.sun.turbidity,
            ],
            resolution_time: [
                render_w as f32,
                render_h as f32,
                scene.elapsed_time,
                self.frame_index as f32,
            ],
            surface_jitter: [
                self.surface_width as f32,
                self.surface_height as f32,
                jitter.x,
                jitter.y,
            ],
            prev_jitter_scale: [
                self.prev_jitter.x,
                self.prev_jitter.y,
                (render_w as f32) / (self.surface_width.max(1) as f32),
                self.smoothed_exposure,
            ],
            cascade_splits,
            cascade_texel_sizes: cascade_texels,
            cascade_light_radii: cascade_radii,
            cascade_view_proj: cascade_vps,
            sh_irradiance: self.cached_sh.coeffs,
            point_lights_pos_rad: pl_pos,
            point_lights_col_int: pl_col,
            lighting_flags: [
                encode_shadow_mode(self.active_config.shadow_mode),
                encode_ao_mode(self.active_config.ao_mode),
                encode_gi_mode(self.active_config.gi_mode),
                encode_reflection_mode(self.active_config.reflection_mode),
            ],
            fx_flags: [
                encode_volumetric_mode(self.active_config.volumetric_mode),
                encode_sky_mode(self.active_config.sky_mode),
                encode_tonemap_mode(self.active_config.tonemap_mode),
                encode_debug_view(self.active_config.debug_view),
            ],
            post_flags: [
                encode_aa_mode(self.active_config.aa_mode),
                u32::from(self.active_config.multi_bounce_ao),
                pl_count as u32,
                encode_post_bitflags(&self.active_config, self.has_history),
            ],
            lighting_params: [
                self.active_config.ao_intensity,
                self.active_config.ao_radius,
                self.active_config.gi_intensity,
                self.active_config.reflection_intensity,
            ],
            volumetric_params: [
                self.active_config.volumetric_density,
                self.active_config.volumetric_anisotropy,
                self.active_config.volumetric_steps as f32,
                cascade_count.max(1) as f32,
            ],
            post_params: [
                self.active_config.bloom_intensity,
                self.active_config.bloom_threshold,
                self.active_config.sharpening,
                self.active_config.vignette,
            ],
            post_params2: [
                self.active_config.chromatic_aberration,
                self.active_config.rt_samples_per_pixel as f32,
                bvh_nodes as f32,
                bvh_tris as f32,
            ],
        };
        self.ctx
            .queue
            .write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&frame_u));

        // Compile Frame RenderGraph for telemetry & scheduling visibility
        let graph = self.build_render_graph(use_deferred);
        let active_passes = graph
            .compile()
            .map(|c| c.ordered_passes)
            .unwrap_or_default();

        // CPU Frustum Culling (always computed for stats & Forward/fallback draw loops)
        let frustum = Frustum::from_view_proj_reversed_z(unjittered_vp);
        let visible_indices: Vec<usize> = scene
            .instances
            .iter()
            .enumerate()
            .filter(|(_, inst)| frustum.intersects_sphere(inst.world_sphere))
            .map(|(i, _)| i)
            .collect();

        let mut encoder =
            self.ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("LumenFrameEncoder"),
                });

        let gpu = self.scene_gpu.as_ref().unwrap();
        let draw_stride = std::mem::size_of::<DrawUniformPadded>() as u32;
        let mat_stride = std::mem::size_of::<GpuMaterialPadded>() as u32;
        let cascade_stride = std::mem::size_of::<ShadowCascadeUniform>() as u32;

        // Shared BindGroups for draw & shadow passes
        let shadow_cascade_bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ShadowCascadeBG"),
                layout: &self.pipelines.shadow_cascade_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.shadow_cascade_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<ShadowCascadeUniform>() as u64),
                    }),
                }],
            });

        let draw_dyn_bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("DrawDynBG"),
                layout: &self.pipelines.draw_dynamic_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &gpu.draw_uniform_buffer,
                        offset: 0,
                        size: wgpu::BufferSize::new(std::mem::size_of::<DrawUniformPadded>() as u64),
                    }),
                }],
            });

        // === PASS 1: Cascaded Shadow Maps (0, 1, 2, or 4 cascades) ===
        for c_idx in 0..cascade_count {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ShadowCascadePass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.shadows.layer_views[c_idx],
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipelines.shadow_pipeline);
            pass.set_bind_group(0, &shadow_cascade_bg, &[c_idx as u32 * cascade_stride]);
            pass.set_vertex_buffer(0, gpu.vertex_buffer.slice(..));
            pass.set_index_buffer(gpu.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            for (idx, inst) in scene.instances.iter().enumerate() {
                if !inst.casts_shadow {
                    continue;
                }
                let range = gpu.mesh_ranges[inst.mesh_id];
                pass.set_bind_group(1, &draw_dyn_bg, &[idx as u32 * draw_stride]);
                pass.draw_indexed(
                    range.first_index..(range.first_index + range.index_count),
                    range.base_vertex,
                    0..1,
                );
            }
        }

        if use_deferred {
            let cb = self.pipelines.compute_bank.as_ref().unwrap();
            let ct = self.targets.compute_targets.as_ref().unwrap();
            let curr_hist = self.history_parity;
            let prev_hist = 1 - self.history_parity;

            // === PASS 2: GPU Compute Frustum + Hi-Z Occlusion Culling ===
            let use_gpu_cull = self.active_config.gpu_culling
                && gpu.cull_instance_buffer.is_some()
                && gpu.indirect_buffer.is_some();
            if use_gpu_cull {
                let mut planes = [[0.0f32; 4]; 6];
                for i in 0..6 {
                    planes[i] = frustum.planes[i].normal_d;
                }
                let cull_u = CullUniform {
                    view_proj: prev_vp.to_cols_array_2d(),
                    frustum_planes: planes,
                    params: [
                        scene.instances.len() as u32,
                        u32::from(self.active_config.hi_z_occlusion && self.has_history),
                        ct.hiz.mip_count,
                        ct.hiz.width,
                    ],
                    hiz_dims: [ct.hiz.width as f32, ct.hiz.height as f32, 0.0, 0.0],
                };
                self.ctx
                    .queue
                    .write_buffer(&self.cull_uniform_buf, 0, bytemuck::bytes_of(&cull_u));

                let cull_bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("CullBG"),
                        layout: &cb.cull_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.cull_uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: gpu
                                    .cull_instance_buffer
                                    .as_ref()
                                    .unwrap()
                                    .as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: gpu
                                    .indirect_buffer
                                    .as_ref()
                                    .unwrap()
                                    .as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(&ct.hiz.full_view),
                            },
                        ],
                    });
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("GpuCullPass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&cb.cull_pipeline);
                cpass.set_bind_group(0, &cull_bg, &[]);
                cpass.dispatch_workgroups((scene.instances.len() as u32).div_ceil(64).max(1), 1, 1);
            }

            // === PASS 3: Deferred G-Buffer + Motion Vectors (Reversed-Z clear = 0.0) ===
            let gbuf_frame_bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("GBufferFrameBG"),
                    layout: &cb.gbuffer_frame_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.frame_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: gpu
                                .material_storage_buffer
                                .as_ref()
                                .unwrap()
                                .as_entire_binding(),
                        },
                    ],
                });

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("DeferredGBufferPass"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &ct.gbuf_albedo.view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &ct.gbuf_normal.view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &ct.gbuf_emissive.view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &ct.gbuf_motion.view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.targets.depth.view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0), // Reversed-Z far = 0.0!
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&cb.gbuffer_pipeline);
                pass.set_bind_group(0, &gbuf_frame_bg, &[]);
                pass.set_vertex_buffer(0, gpu.vertex_buffer.slice(..));
                pass.set_index_buffer(gpu.index_buffer.slice(..), wgpu::IndexFormat::Uint32);

                if use_gpu_cull {
                    let ind_buf = gpu.indirect_buffer.as_ref().unwrap();
                    let arg_stride = std::mem::size_of::<DrawIndexedIndirectArgs>() as u64;
                    for idx in 0..scene.instances.len() {
                        pass.set_bind_group(1, &draw_dyn_bg, &[idx as u32 * draw_stride]);
                        pass.draw_indexed_indirect(ind_buf, idx as u64 * arg_stride);
                    }
                } else {
                    for &idx in &visible_indices {
                        let inst = &scene.instances[idx];
                        let range = gpu.mesh_ranges[inst.mesh_id];
                        pass.set_bind_group(1, &draw_dyn_bg, &[idx as u32 * draw_stride]);
                        pass.draw_indexed(
                            range.first_index..(range.first_index + range.index_count),
                            range.base_vertex,
                            0..1,
                        );
                    }
                }
            }

            // === PASS 4: Hi-Z Depth Pyramid ===
            if self.active_config.hi_z_occlusion {
                let copy_bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("HiZCopyBG"),
                        layout: &cb.hiz_copy_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.targets.depth.view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&ct.hiz.mip_views[0]),
                            },
                        ],
                    });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("HiZCopyPass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&cb.hiz_copy_pipeline);
                    cpass.set_bind_group(0, &copy_bg, &[]);
                    cpass.dispatch_workgroups(ct.hiz.width.div_ceil(8), ct.hiz.height.div_ceil(8), 1);
                }

                let mut mw = ct.hiz.width;
                let mut mh = ct.hiz.height;
                for mip in 1..(ct.hiz.mip_count as usize) {
                    mw = (mw / 2).max(1);
                    mh = (mh / 2).max(1);
                    let down_bg = self
                        .ctx
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("HiZDownBG"),
                            layout: &cb.hiz_down_bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.hiz.mip_views[mip - 1],
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.hiz.mip_views[mip],
                                    ),
                                },
                            ],
                        });
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("HiZDownPass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&cb.hiz_down_pipeline);
                    cpass.set_bind_group(0, &down_bg, &[]);
                    cpass.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
                }
            }

            // === PASS 5: GTAO / SSAO + Separable Edge-Aware Bilateral Denoise ===
            let ao_view_for_lighting = if matches!(
                self.active_config.ao_mode,
                AoMode::SsaoHalfRes | AoMode::GtaoHalfRes | AoMode::GtaoFullRes
            ) {
                let gtao_bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("GtaoBG"),
                        layout: &cb.gtao_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.frame_uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.targets.depth.view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(&ct.gbuf_normal.view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(&ct.ao_ping[0].view),
                            },
                        ],
                    });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("GtaoPass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&cb.gtao_pipeline);
                    cpass.set_bind_group(0, &gtao_bg, &[]);
                    cpass.dispatch_workgroups(
                        ct.ao_ping[0].width.div_ceil(8),
                        ct.ao_ping[0].height.div_ceil(8),
                        1,
                    );
                }

                // Horizontal bilateral blur -> ao_ping[1]
                let blur_h_bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("GtaoBlurHBG"),
                        layout: &cb.gtao_blur_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.blur_h_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&ct.ao_ping[0].view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(&ct.ao_ping[1].view),
                            },
                        ],
                    });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("GtaoBlurH"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&cb.gtao_blur_pipeline);
                    cpass.set_bind_group(0, &blur_h_bg, &[]);
                    cpass.dispatch_workgroups(
                        ct.ao_ping[1].width.div_ceil(8),
                        ct.ao_ping[1].height.div_ceil(8),
                        1,
                    );
                }

                // Vertical bilateral blur -> ao_ping[0]
                let blur_v_bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("GtaoBlurVBG"),
                        layout: &cb.gtao_blur_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.blur_v_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&ct.ao_ping[1].view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(&ct.ao_ping[0].view),
                            },
                        ],
                    });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("GtaoBlurV"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&cb.gtao_blur_pipeline);
                    cpass.set_bind_group(0, &blur_v_bg, &[]);
                    cpass.dispatch_workgroups(
                        ct.ao_ping[0].width.div_ceil(8),
                        ct.ao_ping[0].height.div_ceil(8),
                        1,
                    );
                }
                &ct.ao_ping[0].view
            } else {
                &self.targets.dummy_white.view
            };

            // === PASS 6: Compute SAH-BVH Hybrid Raytracing + SVGF À-Trous Denoiser ===
            let (rt_refl_view, rt_gi_view) = if self.active_config.uses_raytracing() {
                let rt_w = ct.rt_refl_ping[0].width;
                let rt_h = ct.rt_refl_ping[0].height;
                let rt_bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("RaytraceBG"),
                        layout: &cb.raytrace_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.frame_uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.targets.depth.view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(&ct.gbuf_albedo.view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(&ct.gbuf_normal.view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: gpu
                                    .material_storage_buffer
                                    .as_ref()
                                    .unwrap()
                                    .as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: gpu
                                    .bvh_nodes_buffer
                                    .as_ref()
                                    .unwrap()
                                    .as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: gpu
                                    .bvh_tris_buffer
                                    .as_ref()
                                    .unwrap()
                                    .as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 7,
                                resource: wgpu::BindingResource::TextureView(
                                    &ct.rt_refl_ping[0].view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 8,
                                resource: wgpu::BindingResource::TextureView(
                                    &ct.rt_gi_ping[0].view,
                                ),
                            },
                        ],
                    });
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("BvhRaytracePass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&cb.raytrace_pipeline);
                    cpass.set_bind_group(0, &rt_bg, &[]);
                    cpass.dispatch_workgroups(rt_w.div_ceil(8), rt_h.div_ceil(8), 1);
                }

                // Multi-step À-Trous edge-stopping wavelet denoise (temporal reprojection on step 0)
                let iters = (self.active_config.rt_denoiser_iterations as usize).min(4);
                let mut refl_src = 0usize;
                let mut gi_src = 0usize;

                for step_i in 0..iters {
                    let refl_dst = 1 - refl_src;
                    let refl_bg = self
                        .ctx
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("AtrousReflBG"),
                            layout: &cb.atrous_bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: self.frame_uniform_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: self.atrous_param_bufs[step_i].as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::TextureView(
                                        &self.targets.depth.view,
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.gbuf_normal.view,
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.gbuf_motion.view,
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.rt_refl_ping[refl_src].view,
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 6,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.rt_refl_hist.view,
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 7,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.rt_refl_ping[refl_dst].view,
                                    ),
                                },
                            ],
                        });
                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("AtrousReflPass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&cb.atrous_pipeline);
                        cpass.set_bind_group(0, &refl_bg, &[]);
                        cpass.dispatch_workgroups(rt_w.div_ceil(8), rt_h.div_ceil(8), 1);
                    }
                    refl_src = refl_dst;

                    let gi_dst = 1 - gi_src;
                    let gi_bg = self
                        .ctx
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("AtrousGiBG"),
                            layout: &cb.atrous_bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: self.frame_uniform_buf.as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: self.atrous_param_bufs[4 + step_i].as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::TextureView(
                                        &self.targets.depth.view,
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.gbuf_normal.view,
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 4,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.gbuf_motion.view,
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 5,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.rt_gi_ping[gi_src].view,
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 6,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.rt_gi_hist.view,
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 7,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.rt_gi_ping[gi_dst].view,
                                    ),
                                },
                            ],
                        });
                    {
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("AtrousGiPass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&cb.atrous_pipeline);
                        cpass.set_bind_group(0, &gi_bg, &[]);
                        cpass.dispatch_workgroups(rt_w.div_ceil(8), rt_h.div_ceil(8), 1);
                    }
                    gi_src = gi_dst;
                }

                // Persist denoised RT buffers into dedicated temporal history for next frame!
                let rt_extent = wgpu::Extent3d {
                    width: rt_w,
                    height: rt_h,
                    depth_or_array_layers: 1,
                };
                encoder.copy_texture_to_texture(
                    ct.rt_refl_ping[refl_src].texture.as_image_copy(),
                    ct.rt_refl_hist.texture.as_image_copy(),
                    rt_extent,
                );
                encoder.copy_texture_to_texture(
                    ct.rt_gi_ping[gi_src].texture.as_image_copy(),
                    ct.rt_gi_hist.texture.as_image_copy(),
                    rt_extent,
                );

                (&ct.rt_refl_ping[refl_src].view, &ct.rt_gi_ping[gi_src].view)
            } else {
                (&self.targets.dummy_white.view, &self.targets.dummy_black.view)
            };

            // === PASS 7: Deferred PBR Lighting + Hi-Z SSR + SSGI + Sky ===
            let lighting_bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("DeferredLightingBG"),
                    layout: &cb.deferred_lighting_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.frame_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.targets.depth.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&ct.gbuf_albedo.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&ct.gbuf_normal.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&ct.gbuf_emissive.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&ct.gbuf_motion.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(ao_view_for_lighting),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(rt_refl_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: wgpu::BindingResource::TextureView(rt_gi_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: wgpu::BindingResource::TextureView(
                                &ct.taa_history[prev_hist].view,
                            ),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: wgpu::BindingResource::TextureView(&self.shadows.array_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: wgpu::BindingResource::Sampler(&self.pipelines.shadow_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 12,
                            resource: wgpu::BindingResource::TextureView(&self.brdf_lut.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 13,
                            resource: wgpu::BindingResource::Sampler(&self.pipelines.linear_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 14,
                            resource: wgpu::BindingResource::TextureView(&ct.hdr_storage.view),
                        },
                    ],
                });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("DeferredLightingPass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&cb.deferred_lighting_pipeline);
                cpass.set_bind_group(0, &lighting_bg, &[]);
                cpass.dispatch_workgroups(render_w.div_ceil(8), render_h.div_ceil(8), 1);
            }

            // === PASS 8: Volumetric God Rays ===
            let vol_view = if matches!(
                self.active_config.volumetric_mode,
                VolumetricMode::ScreenSpaceGodRays | VolumetricMode::TemporalRaymarched
            ) {
                let vol_bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("VolumetricBG"),
                        layout: &cb.volumetric_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.frame_uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.targets.depth.view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.shadows.array_view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::Sampler(
                                    &self.pipelines.shadow_sampler,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(
                                    &ct.vol_ping[prev_hist].view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::Sampler(
                                    &self.pipelines.linear_sampler,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: wgpu::BindingResource::TextureView(
                                    &ct.vol_ping[curr_hist].view,
                                ),
                            },
                        ],
                    });
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("VolumetricGodRaysPass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&cb.volumetric_pipeline);
                cpass.set_bind_group(0, &vol_bg, &[]);
                cpass.dispatch_workgroups(
                    ct.vol_ping[curr_hist].width.div_ceil(8),
                    ct.vol_ping[curr_hist].height.div_ceil(8),
                    1,
                );
                &ct.vol_ping[curr_hist].view
            } else {
                &self.targets.dummy_black.view
            };

            // === PASS 9: TAA Resolve (always updates taa_history[curr_hist] for SSR/SSGI feedback!) ===
            {
                let taa_bg = self
                    .ctx
                    .device
                    .create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("TaaBG"),
                        layout: &cb.taa_bgl,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: self.frame_uniform_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: wgpu::BindingResource::TextureView(&ct.hdr_storage.view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::TextureView(
                                    &ct.taa_history[prev_hist].view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: wgpu::BindingResource::TextureView(
                                    &self.targets.depth.view,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(&ct.gbuf_motion.view),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::Sampler(
                                    &self.pipelines.linear_sampler,
                                ),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: wgpu::BindingResource::TextureView(
                                    &ct.taa_history[curr_hist].view,
                                ),
                            },
                        ],
                    });
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("TaaResolvePass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&cb.taa_pipeline);
                cpass.set_bind_group(0, &taa_bg, &[]);
                cpass.dispatch_workgroups(render_w.div_ceil(8), render_h.div_ceil(8), 1);
            }

            let resolved_hdr_view = &ct.taa_history[curr_hist].view;

            // === PASS 10: Karis-Weighted Dual-Kawase Bloom ===
            let bloom_view = if self.active_config.bloom_mode != BloomMode::Off {
                let mips = match self.active_config.bloom_mode {
                    BloomMode::Fast2Mip => 2usize,
                    BloomMode::KarisDualKawase => BLOOM_MIPS,
                    BloomMode::Off => 0,
                };
                for m in 0..mips {
                    let src_view = if m == 0 {
                        resolved_hdr_view
                    } else {
                        &ct.bloom_down[m - 1].view
                    };
                    let bd_bg = self
                        .ctx
                        .device
                        .create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("BloomDownBG"),
                            layout: &cb.bloom_down_bgl,
                            entries: &[
                                wgpu::BindGroupEntry {
                                    binding: 0,
                                    resource: self.bloom_down_bufs[m].as_entire_binding(),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 1,
                                    resource: wgpu::BindingResource::TextureView(src_view),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 2,
                                    resource: wgpu::BindingResource::Sampler(
                                        &self.pipelines.linear_sampler,
                                    ),
                                },
                                wgpu::BindGroupEntry {
                                    binding: 3,
                                    resource: wgpu::BindingResource::TextureView(
                                        &ct.bloom_down[m].view,
                                    ),
                                },
                            ],
                        });
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("BloomDownPass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&cb.bloom_down_pipeline);
                    cpass.set_bind_group(0, &bd_bg, &[]);
                    cpass.dispatch_workgroups(
                        ct.bloom_down[m].width.div_ceil(8),
                        ct.bloom_down[m].height.div_ceil(8),
                        1,
                    );
                }

                // Upsample pyramid from coarsest mip back up to mip 0
                if mips >= 2 {
                    for m in (0..(mips - 1)).rev() {
                        let low_view = if m == mips - 2 {
                            &ct.bloom_down[m + 1].view
                        } else {
                            &ct.bloom_up[m + 1].view
                        };
                        let bu_bg = self
                            .ctx
                            .device
                            .create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("BloomUpBG"),
                                layout: &cb.bloom_up_bgl,
                                entries: &[
                                    wgpu::BindGroupEntry {
                                        binding: 0,
                                        resource: self.bloom_up_bufs[m].as_entire_binding(),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 1,
                                        resource: wgpu::BindingResource::TextureView(low_view),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 2,
                                        resource: wgpu::BindingResource::TextureView(
                                            &ct.bloom_down[m].view,
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 3,
                                        resource: wgpu::BindingResource::Sampler(
                                            &self.pipelines.linear_sampler,
                                        ),
                                    },
                                    wgpu::BindGroupEntry {
                                        binding: 4,
                                        resource: wgpu::BindingResource::TextureView(
                                            &ct.bloom_up[m].view,
                                        ),
                                    },
                                ],
                            });
                        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("BloomUpPass"),
                            timestamp_writes: None,
                        });
                        cpass.set_pipeline(&cb.bloom_up_pipeline);
                        cpass.set_bind_group(0, &bu_bg, &[]);
                        cpass.dispatch_workgroups(
                            ct.bloom_up[m].width.div_ceil(8),
                            ct.bloom_up[m].height.div_ceil(8),
                            1,
                        );
                    }
                    &ct.bloom_up[0].view
                } else {
                    &ct.bloom_down[0].view
                }
            } else {
                &self.targets.dummy_black.view
            };

            // === PASS 11: Final Swapchain Composite ===
            self.encode_composite_pass(
                &mut encoder,
                output_view,
                resolved_hdr_view,
                vol_view,
                bloom_view,
            );
        } else {
            // === FORWARD / POTATO / LOW / WEBGL2 SINGLE-PASS PATH ===
            let fwd_frame_bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ForwardFrameBG"),
                    layout: &self.pipelines.forward_frame_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.frame_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&self.shadows.array_view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.pipelines.shadow_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&self.brdf_lut.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&self.pipelines.linear_sampler),
                        },
                    ],
                });

            let fwd_draw_mat_bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ForwardDrawMatBG"),
                    layout: &self.pipelines.forward_draw_mat_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &gpu.draw_uniform_buffer,
                                offset: 0,
                                size: wgpu::BufferSize::new(
                                    std::mem::size_of::<DrawUniformPadded>() as u64,
                                ),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &gpu.material_uniform_buffer,
                                offset: 0,
                                size: wgpu::BufferSize::new(
                                    std::mem::size_of::<GpuMaterialPadded>() as u64,
                                ),
                            }),
                        },
                    ],
                });

            let sky_bg = self
                .ctx
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("SkyBG"),
                    layout: &self.pipelines.sky_bgl,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.frame_uniform_buf.as_entire_binding(),
                    }],
                });

            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ForwardPbrAndSkyPass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.hdr_main.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.targets.depth.view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });

                pass.set_pipeline(&self.pipelines.forward_pipeline);
                pass.set_bind_group(0, &fwd_frame_bg, &[]);
                pass.set_vertex_buffer(0, gpu.vertex_buffer.slice(..));
                pass.set_index_buffer(gpu.index_buffer.slice(..), wgpu::IndexFormat::Uint32);

                for &idx in &visible_indices {
                    let inst = &scene.instances[idx];
                    let range = gpu.mesh_ranges[inst.mesh_id];
                    pass.set_bind_group(
                        1,
                        &fwd_draw_mat_bg,
                        &[
                            idx as u32 * draw_stride,
                            inst.material_id as u32 * mat_stride,
                        ],
                    );
                    pass.draw_indexed(
                        range.first_index..(range.first_index + range.index_count),
                        range.base_vertex,
                        0..1,
                    );
                }

                // Draw sky in the exact same tile-memory render pass (optimal for mobile TBDR GPUs!)
                pass.set_pipeline(&self.pipelines.sky_pipeline);
                pass.set_bind_group(0, &sky_bg, &[]);
                pass.draw(0..3, 0..1);
            }

            self.encode_composite_pass(
                &mut encoder,
                output_view,
                &self.targets.hdr_main.view,
                &self.targets.dummy_black.view,
                &self.targets.dummy_black.view,
            );
        }

        self.ctx.queue.submit(Some(encoder.finish()));

        // Advance temporal state & update telemetry
        self.prev_unjittered_vp = unjittered_vp;
        self.prev_jitter = jitter;
        self.has_history = true;
        self.history_parity = 1 - self.history_parity;
        self.frame_index += 1;

        self.stats = FrameStats {
            frame_index: self.frame_index,
            fps: self.drs.fps(),
            frame_time_ms: self.drs.ema_frame_ms(),
            cpu_submit_ms: dt * 1000.0,
            surface_width: self.surface_width,
            surface_height: self.surface_height,
            render_width: render_w,
            render_height: render_h,
            render_scale: (render_w as f32) / (self.surface_width.max(1) as f32),
            total_instances: scene.instances.len() as u32,
            visible_instances: visible_indices.len() as u32,
            total_triangles: scene.total_triangles(),
            bvh_nodes,
            bvh_triangles: bvh_tris,
            active_passes,
            fallback_notes: self.fallback_notes.clone(),
            computed_exposure: self.smoothed_exposure,
        };
    }

    fn encode_composite_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
        hdr_view: &wgpu::TextureView,
        vol_view: &wgpu::TextureView,
        bloom_view: &wgpu::TextureView,
    ) {
        let comp_bg = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("CompositeBG"),
                layout: &self.pipelines.composite_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.frame_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(hdr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(vol_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(bloom_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&self.pipelines.linear_sampler),
                    },
                ],
            });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("SwapchainCompositePass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipelines.composite_pipeline);
        pass.set_bind_group(0, &comp_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}
