use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use glam::Vec3;
use lumen_core::{DebugView, QualityPreset, Scene, build_solar_sanctuary_scene};
use lumen_render::{GpuContext, LumenRenderer};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalPosition;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

pub struct LumenApp {
    window: Option<Arc<Window>>,
    renderer: Option<LumenRenderer>,
    scene: Scene,
    last_frame: Instant,
    mouse_left: bool,
    mouse_right: bool,
    last_cursor: Option<PhysicalPosition<f64>>,
    touches: HashMap<u64, PhysicalPosition<f64>>,
    last_pinch_dist: Option<f32>,
    keys_down: [bool; 6], // W, S, A, D, Q, E
    debug_idx: usize,
}

impl Default for LumenApp {
    fn default() -> Self {
        Self {
            window: None,
            renderer: None,
            scene: build_solar_sanctuary_scene(),
            last_frame: Instant::now(),
            mouse_left: false,
            mouse_right: false,
            last_cursor: None,
            touches: HashMap::new(),
            last_pinch_dist: None,
            keys_down: [false; 6],
            debug_idx: 0,
        }
    }
}

impl LumenApp {
    fn sync_move_input(&mut self) {
        let forward = (self.keys_down[0] as i32 - self.keys_down[1] as i32) as f32;
        let right = (self.keys_down[3] as i32 - self.keys_down[2] as i32) as f32;
        let up = (self.keys_down[5] as i32 - self.keys_down[4] as i32) as f32;
        self.scene.camera_controller.move_input = Vec3::new(right, up, forward);
    }

    fn cycle_debug_view(&mut self) {
        const VIEWS: [DebugView; 11] = [
            DebugView::Final,
            DebugView::Albedo,
            DebugView::Normals,
            DebugView::RoughnessMetallic,
            DebugView::Depth,
            DebugView::AmbientOcclusion,
            DebugView::Reflections,
            DebugView::IndirectGi,
            DebugView::Volumetrics,
            DebugView::MotionVectors,
            DebugView::ShadowCascades,
        ];
        self.debug_idx = (self.debug_idx + 1) % VIEWS.len();
        if let Some(r) = &mut self.renderer {
            let mut cfg = r.requested_config().clone();
            cfg.debug_view = VIEWS[self.debug_idx];
            r.set_config(cfg);
            log::info!("Debug View -> {:?}", VIEWS[self.debug_idx]);
        }
    }

    fn apply_preset(&mut self, preset: QualityPreset) {
        if let Some(r) = &mut self.renderer {
            r.set_preset(preset);
            log::info!(
                "Quality Preset -> {:?} (active path: {:?})",
                preset,
                r.config().pipeline_path
            );
        }
    }
}

impl ApplicationHandler for LumenApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Lumen Engine — Solar Sanctuary (Keys 1-6: Presets, V: Debug, G: Orbit, T: Sun)")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let size = window.inner_size();
        let ctx = pollster::block_on(GpuContext::new_with_surface(
            window.clone(),
            size.width,
            size.height,
        ))
        .expect("init wgpu context");
        let renderer = LumenRenderer::new(ctx, size.width, size.height).expect("init renderer");
        self.window = Some(window);
        self.renderer = Some(renderer);
        self.last_frame = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(r) = &mut self.renderer {
                    r.resize(size.width, size.height);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.mouse_left = pressed,
                    MouseButton::Right | MouseButton::Middle => self.mouse_right = pressed,
                    _ => {}
                }
                if !pressed {
                    self.last_cursor = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(prev) = self.last_cursor {
                    let dx = (position.x - prev.x) as f32;
                    let dy = (position.y - prev.y) as f32;
                    if self.mouse_left {
                        self.scene.camera_controller.orbit_delta(dx, dy);
                    } else if self.mouse_right {
                        self.scene.camera_controller.pan_delta(dx, dy);
                    }
                }
                if self.mouse_left || self.mouse_right {
                    self.last_cursor = Some(position);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.02,
                };
                self.scene.camera_controller.zoom_delta(y);
            }
            // First-class Android / touchscreen multi-touch orbit & pinch-zoom
            WindowEvent::Touch(touch) => match touch.phase {
                TouchPhase::Started => {
                    self.touches.insert(touch.id, touch.location);
                    self.last_pinch_dist = None;
                }
                TouchPhase::Moved => {
                    let prev = self.touches.insert(touch.id, touch.location);
                    if self.touches.len() == 1 {
                        if let Some(p) = prev {
                            self.scene.camera_controller.orbit_delta(
                                (touch.location.x - p.x) as f32,
                                (touch.location.y - p.y) as f32,
                            );
                        }
                    } else if self.touches.len() == 2 {
                        let pts: Vec<_> = self.touches.values().copied().collect();
                        let dx = (pts[0].x - pts[1].x) as f32;
                        let dy = (pts[0].y - pts[1].y) as f32;
                        let dist = (dx * dx + dy * dy).sqrt();
                        if let Some(prev_d) = self.last_pinch_dist {
                            self.scene.camera_controller.zoom_delta((dist - prev_d) * 0.03);
                        }
                        self.last_pinch_dist = Some(dist);
                    }
                }
                TouchPhase::Ended | TouchPhase::Cancelled => {
                    self.touches.remove(&touch.id);
                    self.last_pinch_dist = None;
                }
            },
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::KeyW => {
                            self.keys_down[0] = pressed;
                            self.sync_move_input();
                        }
                        KeyCode::KeyS => {
                            self.keys_down[1] = pressed;
                            self.sync_move_input();
                        }
                        KeyCode::KeyA => {
                            self.keys_down[2] = pressed;
                            self.sync_move_input();
                        }
                        KeyCode::KeyD => {
                            self.keys_down[3] = pressed;
                            self.sync_move_input();
                        }
                        KeyCode::KeyQ => {
                            self.keys_down[4] = pressed;
                            self.sync_move_input();
                        }
                        KeyCode::KeyE => {
                            self.keys_down[5] = pressed;
                            self.sync_move_input();
                        }
                        KeyCode::Digit1 if pressed => self.apply_preset(QualityPreset::Potato),
                        KeyCode::Digit2 if pressed => self.apply_preset(QualityPreset::Low),
                        KeyCode::Digit3 if pressed => self.apply_preset(QualityPreset::Medium),
                        KeyCode::Digit4 if pressed => self.apply_preset(QualityPreset::High),
                        KeyCode::Digit5 if pressed => self.apply_preset(QualityPreset::Ultra),
                        KeyCode::Digit6 if pressed => self.apply_preset(QualityPreset::RayTraced),
                        KeyCode::KeyV if pressed => self.cycle_debug_view(),
                        KeyCode::KeyG if pressed => {
                            self.scene.camera_controller.auto_orbit =
                                !self.scene.camera_controller.auto_orbit;
                        }
                        KeyCode::KeyT if pressed => {
                            self.scene.sun.animate_day_cycle = !self.scene.sun.animate_day_cycle;
                        }
                        KeyCode::KeyR if pressed => self.scene.camera_controller.reset(),
                        KeyCode::KeyF if pressed => {
                            if let Some(r) = &self.renderer {
                                let s = r.stats();
                                log::info!(
                                    "Stats: {:.1} FPS ({:.2}ms) | {}x{} (scale {:.2}) | vis {}/{} | passes={:?}",
                                    s.fps,
                                    s.frame_time_ms,
                                    s.render_width,
                                    s.render_height,
                                    s.render_scale,
                                    s.visible_instances,
                                    s.total_instances,
                                    s.active_passes
                                );
                            }
                        }
                        KeyCode::Escape if pressed => event_loop.exit(),
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().clamp(0.0005, 0.1);
                self.last_frame = now;
                self.scene.update(dt);
                if let Some(r) = &mut self.renderer {
                    let _ = r.render_to_surface(&mut self.scene, dt);
                }
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

/// Runs native desktop windowed mode.
pub fn run_desktop() {
    let event_loop = EventLoop::new().expect("create event loop");
    let mut app = LumenApp::default();
    event_loop.run_app(&mut app).expect("run app");
}

/// Native Android GameActivity entry point (`cargo-ndk` / Android Studio ready!).
#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
pub fn android_main(android_app: winit::platform::android::activity::AndroidApp) {
    use winit::platform::android::EventLoopBuilderExtAndroid;

    android_logger::init_once(
        android_logger::Config::default().with_max_level(log::LevelFilter::Info),
    );
    let event_loop = EventLoop::builder()
        .with_android_app(android_app)
        .build()
        .expect("create Android event loop");
    let mut app = LumenApp::default();
    event_loop.run_app(&mut app).expect("run Android app");
}

/// Renders headless offscreen verification PNGs for `Potato`, `High`, and `RayTraced` presets.
pub fn render_headless_verification(out_dir: &Path, width: u32, height: u32) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let ctx = pollster::block_on(GpuContext::new_headless()).map_err(|e| e.to_string())?;
    log::info!("Headless GPU adapter: {} ({})", ctx.capabilities.adapter_name, ctx.capabilities.backend_name);

    let mut renderer = LumenRenderer::new(ctx, width, height).map_err(|e| e.to_string())?;
    let mut scene = build_solar_sanctuary_scene();

    let presets = [
        ("potato", QualityPreset::Potato),
        ("high", QualityPreset::High),
        ("raytraced", QualityPreset::RayTraced),
    ];

    for (name, preset) in presets {
        renderer.set_preset(preset);
        let rgba = renderer.render_to_rgba8(&mut scene, width, height, 6);
        let path = out_dir.join(format!("sanctuary_{name}.png"));
        save_png(&path, width, height, &rgba)?;
        log::info!(
            "Saved {:?} | active passes: {:?}",
            path,
            renderer.stats().active_passes
        );
    }
    Ok(())
}

fn save_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let w = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(w, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgba).map_err(|e| e.to_string())?;
    Ok(())
}
