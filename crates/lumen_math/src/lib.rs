//! `lumen_math` — High-precision, GPU-aligned rendering mathematics for Lumen Engine.
//!
//! Includes Reversed-Z infinite projections, Gribb-Hartmann frustum culling,
//! binned SAH BVH construction for WebGPU compute raytracing, octahedral normal
//! encoding, L2 Spherical Harmonics, Halton/R2 quasirandom sequences, Kulla-Conty
//! BRDF LUT integration, and physically-based atmospheric & tone-mapping color math.

pub mod bvh;
pub mod camera;
pub mod color;
pub mod encoding;
pub mod frustum;
pub mod sampling;
pub mod sh;

pub use bvh::{BvhBuildStats, BvhBuilder, GpuBvh, GpuBvhNode, GpuTriangle, Ray, RayHit};
pub use camera::{CascadeSplit, CameraProjection, look_at_rh, look_to_rh, orthographic_rh};
pub use color::{AtmosphereParams, evaluate_physical_sky, kelvin_to_rgb, tonemap_aces, tonemap_agx};
pub use encoding::{morton3d_encode, oct_decode, oct_encode, pack_snorm2x16, unpack_snorm2x16};
pub use frustum::{Aabb, BoundingSphere, Frustum, Plane};
pub use sampling::{
    generate_brdf_lut_f32, halton, halton_2_3, interleaved_gradient_noise, r2_sequence, vogel_disk,
};
pub use sh::ShL2;
