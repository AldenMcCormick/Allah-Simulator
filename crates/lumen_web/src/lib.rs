//! `lumen_web` — WebAssembly bridge exposing Lumen Engine to PC and Android mobile browsers
//! via WebGPU (primary) with automatic WebGL2 downlevel fallback.

#[cfg(target_arch = "wasm32")]
mod wasm_host {
    use glam::Vec3;
    use lumen_core::{GraphicsConfig, QualityPreset, Scene, build_solar_sanctuary_scene};
    use lumen_render::{GpuContext, LumenRenderer};
    use wasm_bindgen::JsCast;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    pub struct LumenWebEngine {
        renderer: LumenRenderer,
        scene: Scene,
    }

    #[wasm_bindgen]
    impl LumenWebEngine {
        /// Initializes the WebGPU (or automatic WebGL2 fallback) engine bound to `<canvas id="...">`.
        pub async fn create(canvas_id: &str) -> Result<LumenWebEngine, JsValue> {
            console_error_panic_hook::set_once();
            let _ = console_log::init_with_level(log::Level::Info);

            let window = web_sys::window().ok_or_else(|| JsValue::from_str("No window"))?;
            let document = window
                .document()
                .ok_or_else(|| JsValue::from_str("No document"))?;
            let canvas = document
                .get_element_by_id(canvas_id)
                .ok_or_else(|| JsValue::from_str(&format!("Canvas #{canvas_id} not found")))?
                .dyn_into::<web_sys::HtmlCanvasElement>()
                .map_err(|_| JsValue::from_str("Element is not an HTMLCanvasElement"))?;

            let width = canvas.width().max(320);
            let height = canvas.height().max(240);

            let ctx = GpuContext::new_with_surface(
                wgpu::SurfaceTarget::Canvas(canvas),
                width,
                height,
            )
            .await
            .map_err(|e| JsValue::from_str(&format!("GPU init failed: {e}")))?;

            let renderer = LumenRenderer::new(ctx, width, height)
                .map_err(|e| JsValue::from_str(&format!("Renderer init failed: {e}")))?;
            let scene = build_solar_sanctuary_scene();

            Ok(Self { renderer, scene })
        }

        pub fn resize(&mut self, width: u32, height: u32) {
            self.renderer.resize(width, height);
        }

        pub fn step(&mut self, dt_seconds: f32) -> Result<(), JsValue> {
            let dt = dt_seconds.clamp(0.0005, 0.1);
            self.scene.update(dt);
            self.renderer
                .render_to_surface(&mut self.scene, dt)
                .map_err(|e| JsValue::from_str(&format!("Render error: {e}")))
        }

        pub fn set_preset(&mut self, preset_name: &str) {
            let preset = match preset_name {
                "Potato" => QualityPreset::Potato,
                "Low" => QualityPreset::Low,
                "Medium" => QualityPreset::Medium,
                "High" => QualityPreset::High,
                "Ultra" => QualityPreset::Ultra,
                "RayTraced" => QualityPreset::RayTraced,
                _ => QualityPreset::High,
            };
            self.renderer.set_preset(preset);
        }

        pub fn set_config_json(&mut self, json: &str) -> Result<(), JsValue> {
            let cfg: GraphicsConfig = serde_json::from_str(json)
                .map_err(|e| JsValue::from_str(&format!("Invalid config JSON: {e}")))?;
            self.renderer.set_config(cfg);
            Ok(())
        }

        pub fn get_config_json(&self) -> String {
            serde_json::to_string(self.renderer.config()).unwrap_or_else(|_| "{}".into())
        }

        pub fn get_capabilities_json(&self) -> String {
            serde_json::to_string(self.renderer.capabilities()).unwrap_or_else(|_| "{}".into())
        }

        pub fn get_stats_json(&self) -> String {
            serde_json::to_string(self.renderer.stats()).unwrap_or_else(|_| "{}".into())
        }

        pub fn get_sun_json(&self) -> String {
            serde_json::to_string(&self.scene.sun).unwrap_or_else(|_| "{}".into())
        }

        pub fn set_sun(
            &mut self,
            azimuth_deg: f32,
            elevation_deg: f32,
            intensity: f32,
            turbidity: f32,
            animate_day_cycle: bool,
        ) {
            self.scene.sun.azimuth_deg = azimuth_deg;
            self.scene.sun.elevation_deg = elevation_deg;
            self.scene.sun.intensity = intensity;
            self.scene.sun.turbidity = turbidity;
            self.scene.sun.animate_day_cycle = animate_day_cycle;
        }

        pub fn orbit(&mut self, dx: f32, dy: f32) {
            self.scene.camera_controller.orbit_delta(dx, dy);
        }

        pub fn pan(&mut self, dx: f32, dy: f32) {
            self.scene.camera_controller.pan_delta(dx, dy);
        }

        pub fn zoom(&mut self, delta: f32) {
            self.scene.camera_controller.zoom_delta(delta);
        }

        pub fn set_move_input(&mut self, x: f32, y: f32, z: f32) {
            self.scene.camera_controller.move_input = Vec3::new(x, y, z);
        }

        pub fn set_auto_orbit(&mut self, enabled: bool) {
            self.scene.camera_controller.auto_orbit = enabled;
        }

        pub fn reset_camera(&mut self) {
            self.scene.camera_controller.reset();
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use wasm_host::LumenWebEngine;
