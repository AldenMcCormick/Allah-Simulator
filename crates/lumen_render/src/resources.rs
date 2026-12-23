use lumen_core::DeviceCapabilities;
use lumen_math::generate_brdf_lut_f32;

pub const BLOOM_MIPS: usize = 5;
pub const MAX_CASCADES: u32 = 4;

/// A 2D GPU texture bundled with its default `TextureView`.
pub struct Texture2D {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
}

impl Texture2D {
    pub fn new(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            width: w,
            height: h,
            format,
        }
    }
}

/// Hi-Z `R32Float` Mip Pyramid (Conservative Reversed-Z min-depth).
pub struct HiZPyramid {
    pub texture: wgpu::Texture,
    pub full_view: wgpu::TextureView,
    pub mip_views: Vec<wgpu::TextureView>,
    pub width: u32,
    pub height: u32,
    pub mip_count: u32,
}

impl HiZPyramid {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let mip_count = ((w.max(h) as f32).log2().floor() as u32 + 1).clamp(1, 10);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("HiZPyramid"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });
        let full_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mip_views = (0..mip_count)
            .map(|mip| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("HiZMipView"),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        Self {
            texture,
            full_view,
            mip_views,
            width: w,
            height: h,
            mip_count,
        }
    }
}

/// Cascaded Shadow Map 2D Array (`Depth32Float`, 4 layers).
pub struct ShadowResources {
    pub texture: wgpu::Texture,
    pub array_view: wgpu::TextureView,
    pub layer_views: Vec<wgpu::TextureView>,
    pub resolution: u32,
}

impl ShadowResources {
    pub fn new(device: &wgpu::Device, resolution: u32) -> Self {
        let res = resolution.clamp(256, 4096);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ShadowMapArray"),
            size: wgpu::Extent3d {
                width: res,
                height: res,
                depth_or_array_layers: MAX_CASCADES,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
        });
        let array_view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("ShadowArrayView"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let layer_views = (0..MAX_CASCADES)
            .map(|layer| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("ShadowLayerView"),
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        Self {
            texture,
            array_view,
            layer_views,
            resolution: res,
        }
    }
}

/// Resolution-dependent render targets for both Deferred/Compute and Forward/WebGL2 paths.
pub struct RenderTargets {
    pub width: u32,
    pub height: u32,
    pub hdr_format: wgpu::TextureFormat,
    pub depth: Texture2D,
    pub hdr_main: Texture2D,

    // Deferred + Compute targets (allocated when compute & storage textures are supported)
    pub compute_targets: Option<ComputeTargets>,

    // 1x1 black/white dummy textures for cleanly disabling optional passes (volumetrics, bloom, AO)
    pub dummy_black: Texture2D,
    pub dummy_white: Texture2D,
}

pub struct ComputeTargets {
    pub gbuf_albedo: Texture2D,
    pub gbuf_normal: Texture2D,
    pub gbuf_emissive: Texture2D,
    pub gbuf_motion: Texture2D,
    pub hdr_storage: Texture2D,
    pub taa_history: [Texture2D; 2],
    pub hiz: HiZPyramid,
    pub ao_ping: [Texture2D; 2],
    pub rt_refl_ping: [Texture2D; 2],
    pub rt_refl_hist: Texture2D,
    pub rt_gi_ping: [Texture2D; 2],
    pub rt_gi_hist: Texture2D,
    pub vol_ping: [Texture2D; 2],
    pub bloom_down: Vec<Texture2D>,
    pub bloom_up: Vec<Texture2D>,
}

impl RenderTargets {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        caps: &DeviceCapabilities,
    ) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let hdr_format = if caps.supports_hdr_render_targets {
            wgpu::TextureFormat::Rgba16Float
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };

        let depth = Texture2D::new(
            device,
            "SceneDepthReversedZ",
            w,
            h,
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );

        let hdr_usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let hdr_main = Texture2D::new(device, "HdrMainForward", w, h, hdr_format, hdr_usage);

        let compute_targets = if caps.supports_compute && caps.supports_storage_textures {
            let rw = wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST;
            let rt_g =
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;

            let half_w = (w / 2).max(1);
            let half_h = (h / 2).max(1);

            let mut bloom_down = Vec::with_capacity(BLOOM_MIPS);
            let mut bloom_up = Vec::with_capacity(BLOOM_MIPS);
            let mut bw = half_w;
            let mut bh = half_h;
            for _ in 0..BLOOM_MIPS {
                bloom_down.push(Texture2D::new(
                    device,
                    "BloomDownMip",
                    bw,
                    bh,
                    wgpu::TextureFormat::Rgba16Float,
                    rw,
                ));
                bloom_up.push(Texture2D::new(
                    device,
                    "BloomUpMip",
                    bw,
                    bh,
                    wgpu::TextureFormat::Rgba16Float,
                    rw,
                ));
                bw = (bw / 2).max(1);
                bh = (bh / 2).max(1);
            }

            Some(ComputeTargets {
                gbuf_albedo: Texture2D::new(
                    device,
                    "GBufAlbedoMetallic",
                    w,
                    h,
                    wgpu::TextureFormat::Rgba8Unorm,
                    rt_g,
                ),
                gbuf_normal: Texture2D::new(
                    device,
                    "GBufNormalRoughCC",
                    w,
                    h,
                    wgpu::TextureFormat::Rgba16Float,
                    rt_g,
                ),
                gbuf_emissive: Texture2D::new(
                    device,
                    "GBufEmissiveCavity",
                    w,
                    h,
                    wgpu::TextureFormat::Rgba16Float,
                    rt_g,
                ),
                gbuf_motion: Texture2D::new(
                    device,
                    "GBufMotionVectors",
                    w,
                    h,
                    wgpu::TextureFormat::Rg16Float,
                    rt_g,
                ),
                hdr_storage: Texture2D::new(
                    device,
                    "HdrDeferredOut",
                    w,
                    h,
                    wgpu::TextureFormat::Rgba16Float,
                    rw,
                ),
                taa_history: [
                    Texture2D::new(
                        device,
                        "TaaHistoryA",
                        w,
                        h,
                        wgpu::TextureFormat::Rgba16Float,
                        rw,
                    ),
                    Texture2D::new(
                        device,
                        "TaaHistoryB",
                        w,
                        h,
                        wgpu::TextureFormat::Rgba16Float,
                        rw,
                    ),
                ],
                hiz: HiZPyramid::new(device, w, h),
                ao_ping: [
                    Texture2D::new(device, "AoA", w, h, wgpu::TextureFormat::Rgba16Float, rw),
                    Texture2D::new(device, "AoB", w, h, wgpu::TextureFormat::Rgba16Float, rw),
                ],
                rt_refl_ping: [
                    Texture2D::new(
                        device,
                        "RtReflShadowA",
                        w,
                        h,
                        wgpu::TextureFormat::Rgba16Float,
                        rw,
                    ),
                    Texture2D::new(
                        device,
                        "RtReflShadowB",
                        w,
                        h,
                        wgpu::TextureFormat::Rgba16Float,
                        rw,
                    ),
                ],
                rt_refl_hist: Texture2D::new(
                    device,
                    "RtReflShadowHistory",
                    w,
                    h,
                    wgpu::TextureFormat::Rgba16Float,
                    rw,
                ),
                rt_gi_ping: [
                    Texture2D::new(
                        device,
                        "RtGiA",
                        w,
                        h,
                        wgpu::TextureFormat::Rgba16Float,
                        rw,
                    ),
                    Texture2D::new(
                        device,
                        "RtGiB",
                        w,
                        h,
                        wgpu::TextureFormat::Rgba16Float,
                        rw,
                    ),
                ],
                rt_gi_hist: Texture2D::new(
                    device,
                    "RtGiHistory",
                    w,
                    h,
                    wgpu::TextureFormat::Rgba16Float,
                    rw,
                ),
                vol_ping: [
                    Texture2D::new(
                        device,
                        "VolA",
                        half_w,
                        half_h,
                        wgpu::TextureFormat::Rgba16Float,
                        rw,
                    ),
                    Texture2D::new(
                        device,
                        "VolB",
                        half_w,
                        half_h,
                        wgpu::TextureFormat::Rgba16Float,
                        rw,
                    ),
                ],
                bloom_down,
                bloom_up,
            })
        } else {
            None
        };

        let dummy_black = create_1x1_rgba8(device, queue, "DummyBlack", [0, 0, 0, 255]);
        let dummy_white = create_1x1_rgba8(device, queue, "DummyWhite", [255, 255, 255, 255]);

        Self {
            width: w,
            height: h,
            hdr_format,
            depth,
            hdr_main,
            compute_targets,
            dummy_black,
            dummy_white,
        }
    }
}

fn create_1x1_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    pixel: [u8; 4],
) -> Texture2D {
    let tex = Texture2D::new(
        device,
        label,
        1,
        1,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixel,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    tex
}

/// Generates & uploads the 64x64 Kulla-Conty Split-Sum GGX BRDF LUT (`Rgba8Unorm` for universal
/// linear filtering across WebGL2 & WebGPU without requiring `FLOAT32_FILTERABLE`).
pub fn create_brdf_lut_texture(device: &wgpu::Device, queue: &wgpu::Queue) -> Texture2D {
    let size = 64u32;
    let f32_data = generate_brdf_lut_f32(size, 64);
    let mut u8_data = Vec::with_capacity(f32_data.len());
    for v in f32_data {
        u8_data.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
    }

    let tex = Texture2D::new(
        device,
        "BrdfKullaContyLut",
        size,
        size,
        wgpu::TextureFormat::Rgba8Unorm,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &u8_data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size * 4),
            rows_per_image: Some(size),
        },
        wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
    );
    tex
}
