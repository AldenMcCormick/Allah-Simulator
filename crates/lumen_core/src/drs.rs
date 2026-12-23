use serde::{Deserialize, Serialize};

use crate::config::GraphicsConfig;

/// Real-time telemetry exported to HUD / Web UI / profilers.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FrameStats {
    pub frame_index: u64,
    pub fps: f32,
    pub frame_time_ms: f32,
    pub cpu_submit_ms: f32,
    pub surface_width: u32,
    pub surface_height: u32,
    pub render_width: u32,
    pub render_height: u32,
    pub render_scale: f32,
    pub total_instances: u32,
    pub visible_instances: u32,
    pub total_triangles: u32,
    pub bvh_nodes: u32,
    pub bvh_triangles: u32,
    pub active_passes: Vec<String>,
    pub fallback_notes: Vec<String>,
    pub computed_exposure: f32,
}

/// Smooth hysteresis-damped Dynamic Resolution Scaling (DRS) controller.
///
/// Prevents thermal-throttling stutter on mobile phones and weak laptops by
/// scaling internal render resolution without rapid ping-ponging or texture churn.
#[derive(Debug, Clone)]
pub struct DynamicResolutionController {
    ema_frame_ms: f32,
    current_scale: f32,
    cooldown_frames: u32,
    history_ms: [f32; 60],
    history_cursor: usize,
}

impl Default for DynamicResolutionController {
    fn default() -> Self {
        Self {
            ema_frame_ms: 16.67,
            current_scale: 1.0,
            cooldown_frames: 0,
            history_ms: [16.67; 60],
            history_cursor: 0,
        }
    }
}

impl DynamicResolutionController {
    pub fn current_scale(&self) -> f32 {
        self.current_scale
    }

    pub fn ema_frame_ms(&self) -> f32 {
        self.ema_frame_ms
    }

    pub fn fps(&self) -> f32 {
        if self.ema_frame_ms > 0.05 {
            1000.0 / self.ema_frame_ms
        } else {
            0.0
        }
    }

    pub fn frame_history(&self) -> &[f32; 60] {
        &self.history_ms
    }

    /// Updates frame timing and computes the next internal render scale `[min_scale, max_scale]`.
    pub fn update(&mut self, dt_seconds: f32, config: &GraphicsConfig) -> f32 {
        let dt_ms = (dt_seconds * 1000.0).clamp(0.5, 250.0);
        self.history_ms[self.history_cursor] = dt_ms;
        self.history_cursor = (self.history_cursor + 1) % self.history_ms.len();

        // Exponential moving average with faster reaction to slow frames than fast frames
        let alpha = if dt_ms > self.ema_frame_ms { 0.14 } else { 0.06 };
        self.ema_frame_ms = self.ema_frame_ms * (1.0 - alpha) + dt_ms * alpha;

        if !config.drs_enabled {
            self.current_scale = config.render_scale.clamp(0.35, 1.0);
            return self.current_scale;
        }

        if self.cooldown_frames > 0 {
            self.cooldown_frames -= 1;
            return self.current_scale;
        }

        let target_ms = 1000.0 / config.drs_target_fps.clamp(24.0, 240.0);
        // Deadband hysteresis: scale down above +8% budget, scale up below -15% budget
        let upper_bound = target_ms * 1.08;
        let lower_bound = target_ms * 0.85;

        if self.ema_frame_ms > upper_bound {
            // Drop scale proportional to overshoot, quantized to 0.05 increments
            let ratio = (target_ms / self.ema_frame_ms).sqrt().clamp(0.85, 0.96);
            let next = (self.current_scale * ratio).max(config.drs_min_scale);
            let snapped = (next * 20.0).floor() / 20.0;
            if (snapped - self.current_scale).abs() >= 0.04 {
                self.current_scale = snapped.clamp(config.drs_min_scale, config.drs_max_scale);
                self.cooldown_frames = 12;
            }
        } else if self.ema_frame_ms < lower_bound && self.current_scale < config.drs_max_scale {
            let next = (self.current_scale + 0.05).min(config.drs_max_scale);
            let snapped = (next * 20.0).round() / 20.0;
            if (snapped - self.current_scale).abs() >= 0.04 {
                self.current_scale = snapped.clamp(config.drs_min_scale, config.drs_max_scale);
                self.cooldown_frames = 20;
            }
        }

        self.current_scale = self
            .current_scale
            .clamp(config.drs_min_scale, config.drs_max_scale);
        self.current_scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drs_scales_down_under_load_and_recovers_when_fast() {
        let mut cfg = GraphicsConfig::default();
        cfg.drs_enabled = true;
        cfg.drs_target_fps = 60.0;
        cfg.drs_min_scale = 0.5;
        cfg.drs_max_scale = 1.0;

        let mut drs = DynamicResolutionController::default();
        for _ in 0..80 {
            drs.update(0.030, &cfg); // 30ms -> 33fps
        }
        assert!(
            drs.current_scale() < 0.85,
            "DRS should scale down under 33fps load, got {}",
            drs.current_scale()
        );

        let low_scale = drs.current_scale();
        for _ in 0..160 {
            drs.update(0.008, &cfg); // 8ms -> 125fps
        }
        assert!(
            drs.current_scale() > low_scale,
            "DRS should recover when headroom returns"
        );
    }
}
