//! `lumen_render` — Multi-tier WebGPU/Vulkan/DX12/Metal/WebGL2 rendering backend for Lumen Engine.

pub mod context;
pub mod gpu_types;
pub mod pipelines;
pub mod renderer;
pub mod resources;
pub mod shader;

pub use context::{ContextError, GpuContext};
pub use renderer::{LumenRenderer, RenderError};
pub use shader::{ShaderError, ShaderLibrary};
