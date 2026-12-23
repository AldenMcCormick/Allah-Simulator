//! `lumen_core` — Extensible engine framework: capability detection, multi-tier graphics config,
//! dynamic resolution scaling, declarative frame RenderGraph, scene graph, and procedural showcase.

pub mod capabilities;
pub mod config;
pub mod drs;
pub mod procedural;
pub mod render_graph;
pub mod scene;

pub use capabilities::{DeviceCapabilities, HardwareTier};
pub use config::{
    AntiAliasingMode, AoMode, BloomMode, DebugView, GiMode, GraphicsConfig, PipelinePath,
    QualityPreset, ReflectionMode, ShadowMode, SkyMode, TonemapMode, VolumetricMode,
};
pub use drs::{DynamicResolutionController, FrameStats};
pub use procedural::build_solar_sanctuary_scene;
pub use render_graph::{CompiledGraph, PassCategory, PassDesc, RenderGraph, RenderGraphError};
pub use scene::{
    CameraController, CameraState, DirectionalSun, Material, MaterialId, Mesh, MeshId, PointLight,
    ProceduralPattern, Scene, SceneInstance, Transform, Vertex,
};
