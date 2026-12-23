# Lumen Engine

A cross-platform, optimization-first **Rust + WebGPU (`wgpu`)** 3D rendering framework engineered for **beautiful physically-based lighting** and **universal device scalability** — running seamlessly from ancient Android phones & WebGL2 browsers all the way up to desktop GPUs running **Compute SAH-BVH Hybrid Raytracing**.

---

## Key Capabilities & Cutting-Edge Techniques

- **Dual Rendering Architecture**:
  - **Deferred G-Buffer + Compute Path** (`Medium` → `RayTraced`): Compact 4-RT G-Buffer (perceptual `sqrt` albedo, **Octahedral unit normals**, roughness/clearcoat, emissive/cavity, and exact per-pixel motion vectors) with **Reversed-Z infinite far plane** depth.
  - **Single-Pass Mobile Forward Path** (`Potato` / `Low` / `WebGL2`): Uses **zero storage buffers** and **zero compute shaders**, keeping everything in tile memory on mobile TBDR GPUs (Adreno, Mali, Apple Silicon) and running smoothly on WebGL2 downlevel devices.
- **Shadows (Real + Cheap Fallbacks)**:
  - **Compute SAH-BVH Ray-Traced Soft Shadows** (angular sun cone sampling + `any_hit` early exit — works on every WebGPU compute GPU with no vendor RT extensions!).
  - **4-Cascade Texel-Snapped CSM + PCSS** (blocker search + contact-hardening IGN-rotated Vogel disk).
  - **2-Cascade & 1-Cascade PCF** (`Medium` / `Low`).
  - **Zero-Pass Analytical Fake Shadow** (`Potato`).
- **Ambient Occlusion**:
  - **Jimenez GTAO** (horizon-angle slice integration) + **Depth-Aware Separable Bilateral Denoise** + **Multi-Bounce AO** (color-preserving cubic polynomial).
  - **Half-Res SSAO** (`Medium`) and **Zero-Pass Analytical Cavity + Ground-Contact Fake AO** (`Potato` / `Low`).
- **Global Illumination & Reflections**:
  - **Compute SAH-BVH Ray-Traced Reflections** (GGX importance sampling) & **1-Bounce RT Diffuse GI** (true colored wall bounce) denoised with an **SVGF-inspired Temporal + À-Trous Edge-Stopping Wavelet Denoiser**.
  - **Hi-Z Screen-Space Reflections (SSR)** + **Short-Range SSGI** (`High` / `Ultra`).
  - **L2 Spherical Harmonics Sky Irradiance** + **Fake Fresnel/Horizon Reflections** + **Kulla-Conty Split-Sum PBR IBL** (`Potato` → `Medium`).
- **Volumetric God Rays & Atmosphere**:
  - **Temporal Raymarched Volumetric Light Shafts** (Henyey-Greenstein anisotropic forward scattering + Frostbite energy-conserving integration + IGN jitter + temporal accumulation).
  - **Screen-Space Radial Crepuscular God Rays** (`Medium`) & **Zero-Pass Analytical Mie Halo + Aerial Perspective** (`Potato` / `Low`).
  - **Physical Rayleigh + Mie + Ozone Atmospheric Sky** & **Fast 3-Band Analytical Sky**.
- **Optimization & Post-Processing**:
  - **GPU Compute Frustum + Hi-Z Occlusion Culling** (`draw_indexed_indirect`), **Dynamic Resolution Scaling (DRS)** with hysteresis damping, **TAA** (closest-depth velocity dilation, 5-tap Catmull-Rom history, YCoCg variance clipping), **FXAA 3.11**, **Karis-Weighted 13-Tap Dual-Kawase Bloom**, **AgX / ACES / Khronos PBR Neutral / Reinhard Tone Mapping**, **RCAS Sharpening**, and **IGN Dithering**.
- **Extensible Framework**:
  - Declarative DAG [`RenderGraph`](crates/lumen_core/src/render_graph.rs) with topological dependency sorting & dead-pass culling.
  - Strict automated `naga` WGSL validation covering all 17 shader entry points in `cargo test`.

---

## Workspace Layout

| Crate | Purpose |
|---|---|
| `crates/lumen_math` | Reversed-Z projections, Gribb-Hartmann frustum, 8-bin SAH BVH builder, octahedral packing, L2 SH, Halton/R2/IGN, Kulla-Conty BRDF LUT, AgX/ACES & physical sky math |
| `crates/lumen_core` | Capability detection & graceful fallback clamping, 6-tier `GraphicsConfig`, DRS controller, declarative `RenderGraph`, scene graph, procedural meshes & **The Solar Sanctuary** showcase |
| `crates/lumen_render` | Cross-platform `wgpu` context, WGSL `#include` preprocessor, Deferred/Forward/Compute-RT pipelines & `LumenRenderer` |
| `crates/lumen_app` | Native PC (Linux/Windows/macOS) + Android (`android-game-activity`) host + `--headless-render` offscreen verifier |
| `crates/lumen_web` + `web/` | WebAssembly (`WebGPU` + automatic `WebGL2` fallback) host & responsive touch/desktop Graphics Suite UI |

---

## Running & Building

### 1. Run Unit Tests & Strict WGSL Shader Validation
```bash
cargo test --workspace
```

### 2. Run Native Desktop (PC — Vulkan / DX12 / Metal)
```bash
cargo run --release -p lumen_app
```
Controls: Drag to orbit, Right-drag to pan, Scroll to zoom, `WASD`/`QE` to move, `1`–`6` to switch presets (`Potato` → `RayTraced`), `V` to cycle debug views, `G` to toggle auto-orbit, `T` to toggle sun cycle, `R` to reset camera.

### 3. Headless Offscreen Verification (renders PNGs for `Potato`, `High`, `RayTraced`)
```bash
cargo run --release -p lumen_app -- --headless-render ./screenshots
```

### 4. Run in Browser (PC & Android Chrome / WebGPU + WebGL2 fallback)
```bash
cargo build --release --target wasm32-unknown-unknown -p lumen_web
wasm-bindgen --target web --out-dir web/pkg target/wasm32-unknown-unknown/release/lumen_web.wasm
python3 -m http.server 8080 --directory web
```
Then open `http://localhost:8080` on PC or Android Chrome.

### 5. Build Native Android Shared Library (`arm64-v8a`)
```bash
cargo ndk -t arm64-v8a -o android/app/src/main/jniLibs build --release -p lumen_app --lib
```
`lumen_app` exports `android_main` wired to `winit`'s `android-game-activity` with multi-touch orbit & pinch-zoom.
