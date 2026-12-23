import init, { LumenWebEngine } from "./pkg/lumen_web.js";

const canvas = document.getElementById("lumen-canvas");
const bootOverlay = document.getElementById("boot-overlay");
const bootStatus = document.getElementById("boot-status");
const panel = document.getElementById("control-panel");
const fallbackBanner = document.getElementById("fallback-banner");
const sparkCanvas = document.getElementById("fps-spark");
const sparkCtx = sparkCanvas ? sparkCanvas.getContext("2d") : null;

let engine = null;
let currentConfig = null;
const fpsHistory = new Array(38).fill(60);

const SELECT_FIELDS = [
  "pipeline_path",
  "shadow_mode",
  "ao_mode",
  "gi_mode",
  "reflection_mode",
  "sky_mode",
  "volumetric_mode",
  "aa_mode",
  "bloom_mode",
  "tonemap_mode",
  "debug_view",
];

const NUM_SELECT_FIELDS = ["shadow_resolution"];

const FLOAT_SLIDERS = [
  { id: "render_scale", fmt: (v) => `${Math.round(v * 100)}%` },
  { id: "drs_target_fps", fmt: (v) => `${Math.round(v)}` },
  { id: "ao_intensity", fmt: (v) => Number(v).toFixed(2) },
  { id: "volumetric_density", fmt: (v) => Number(v).toFixed(2) },
  { id: "volumetric_anisotropy", fmt: (v) => Number(v).toFixed(2) },
  { id: "bloom_intensity", fmt: (v) => Number(v).toFixed(2) },
  { id: "exposure", fmt: (v) => Number(v).toFixed(2) },
  { id: "sharpening", fmt: (v) => Number(v).toFixed(2) },
];

const INT_SLIDERS = [{ id: "rt_denoiser_iterations", fmt: (v) => `${Math.round(v)}` }];

const CHECK_FIELDS = [
  "drs_enabled",
  "gpu_culling",
  "hi_z_occlusion",
  "multi_bounce_ao",
  "auto_exposure",
];

function sizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(320, Math.floor(window.innerWidth * dpr));
  const h = Math.max(240, Math.floor(window.innerHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    if (engine) {
      engine.resize(w, h);
    }
  }
}

function syncUiFromConfig(cfg) {
  currentConfig = cfg;
  for (const btn of document.querySelectorAll(".preset-btn")) {
    btn.classList.toggle("active", btn.dataset.preset === cfg.preset);
  }
  for (const k of SELECT_FIELDS) {
    const el = document.getElementById(`cfg-${k}`);
    if (el) el.value = cfg[k];
  }
  for (const k of NUM_SELECT_FIELDS) {
    const el = document.getElementById(`cfg-${k}`);
    if (el) el.value = String(cfg[k]);
  }
  for (const { id, fmt } of [...FLOAT_SLIDERS, ...INT_SLIDERS]) {
    const el = document.getElementById(`cfg-${id}`);
    const valEl = document.getElementById(`val-${id}`);
    if (el) el.value = String(cfg[id]);
    if (valEl) valEl.textContent = fmt(cfg[id]);
  }
  for (const k of CHECK_FIELDS) {
    const el = document.getElementById(`cfg-${k}`);
    if (el) el.checked = Boolean(cfg[k]);
  }
}

function pushConfigChange(patch) {
  if (!engine || !currentConfig) return;
  const next = { ...currentConfig, ...patch, preset: "Custom" };
  try {
    engine.set_config_json(JSON.stringify(next));
    syncUiFromConfig(JSON.parse(engine.get_config_json()));
  } catch (err) {
    console.error("Failed to apply config:", err);
  }
}

function bindControls() {
  // Collapse drawer on narrow phones initially so the scene shines immediately
  if (window.innerWidth < 720) {
    panel.classList.add("collapsed");
  }

  document.getElementById("btn-toggle-panel").addEventListener("click", () => {
    panel.classList.toggle("collapsed");
  });
  document.getElementById("btn-close-panel").addEventListener("click", () => {
    panel.classList.add("collapsed");
  });
  document.getElementById("btn-reset-cam").addEventListener("click", () => {
    if (engine) engine.reset_camera();
  });

  // Preset buttons
  for (const btn of document.querySelectorAll(".preset-btn")) {
    btn.addEventListener("click", () => {
      if (!engine) return;
      engine.set_preset(btn.dataset.preset);
      syncUiFromConfig(JSON.parse(engine.get_config_json()));
    });
  }

  for (const k of SELECT_FIELDS) {
    const el = document.getElementById(`cfg-${k}`);
    if (el) {
      el.addEventListener("change", () => pushConfigChange({ [k]: el.value }));
    }
  }
  for (const k of NUM_SELECT_FIELDS) {
    const el = document.getElementById(`cfg-${k}`);
    if (el) {
      el.addEventListener("change", () => pushConfigChange({ [k]: parseInt(el.value, 10) }));
    }
  }
  for (const { id, fmt } of FLOAT_SLIDERS) {
    const el = document.getElementById(`cfg-${id}`);
    const valEl = document.getElementById(`val-${id}`);
    if (el) {
      el.addEventListener("input", () => {
        const v = parseFloat(el.value);
        if (valEl) valEl.textContent = fmt(v);
        pushConfigChange({ [id]: v });
      });
    }
  }
  for (const { id, fmt } of INT_SLIDERS) {
    const el = document.getElementById(`cfg-${id}`);
    const valEl = document.getElementById(`val-${id}`);
    if (el) {
      el.addEventListener("input", () => {
        const v = parseInt(el.value, 10);
        if (valEl) valEl.textContent = fmt(v);
        pushConfigChange({ [id]: v });
      });
    }
  }
  for (const k of CHECK_FIELDS) {
    const el = document.getElementById(`cfg-${k}`);
    if (el) {
      el.addEventListener("change", () => pushConfigChange({ [k]: el.checked }));
    }
  }

  // Sun controls
  const sunAz = document.getElementById("sun-azimuth");
  const sunEl = document.getElementById("sun-elevation");
  const sunAnim = document.getElementById("sun-animate");
  const updateSun = () => {
    if (!engine) return;
    const az = parseFloat(sunAz.value);
    const el = parseFloat(sunEl.value);
    document.getElementById("val-sun_az").textContent = `${Math.round(az)}°`;
    document.getElementById("val-sun_el").textContent = `${Math.round(el)}°`;
    engine.set_sun(az, el, 24.0, 2.3, sunAnim.checked);
  };
  sunAz.addEventListener("input", updateSun);
  sunEl.addEventListener("input", updateSun);
  sunAnim.addEventListener("change", updateSun);

  document.getElementById("cam-auto-orbit").addEventListener("change", (e) => {
    if (engine) engine.set_auto_orbit(e.target.checked);
  });

  // Pointer & Multi-Touch Camera Controls (PC Mouse + Android Touch!)
  const activePointers = new Map();
  let lastPinchDist = null;

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: e.button });
    lastPinchDist = null;
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!engine || !activePointers.has(e.pointerId)) return;
    const prev = activePointers.get(e.pointerId);
    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY, button: prev.button });

    if (activePointers.size === 1) {
      if (prev.button === 2 || prev.button === 1 || e.shiftKey) {
        engine.pan(dx, dy);
      } else {
        engine.orbit(dx, dy);
      }
    } else if (activePointers.size === 2) {
      const pts = [...activePointers.values()];
      const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      if (lastPinchDist !== null) {
        engine.zoom((dist - lastPinchDist) * 0.035);
      }
      lastPinchDist = dist;
    }
  });
  const endPointer = (e) => {
    activePointers.delete(e.pointerId);
    lastPinchDist = null;
  };
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      if (engine) engine.zoom(-Math.sign(e.deltaY) * 1.1);
    },
    { passive: false }
  );

  // Keyboard shortcuts & WASD fly movement
  const keys = new Set();
  const syncKeys = () => {
    if (!engine) return;
    const f = (keys.has("KeyW") ? 1 : 0) - (keys.has("KeyS") ? 1 : 0);
    const r = (keys.has("KeyD") ? 1 : 0) - (keys.has("KeyA") ? 1 : 0);
    const u = (keys.has("KeyE") ? 1 : 0) - (keys.has("KeyQ") ? 1 : 0);
    engine.set_move_input(r, u, f);
  };
  const presetKeys = {
    Digit1: "Potato",
    Digit2: "Low",
    Digit3: "Medium",
    Digit4: "High",
    Digit5: "Ultra",
    Digit6: "RayTraced",
  };
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (presetKeys[e.code] && engine) {
      engine.set_preset(presetKeys[e.code]);
      syncUiFromConfig(JSON.parse(engine.get_config_json()));
      return;
    }
    if (e.code === "KeyR" && engine) {
      engine.reset_camera();
      return;
    }
    keys.add(e.code);
    syncKeys();
  });
  window.addEventListener("keyup", (e) => {
    keys.delete(e.code);
    syncKeys();
  });
}

function drawSparkline(fps) {
  if (!sparkCtx) return;
  fpsHistory.push(Math.min(120, Math.max(0, fps)));
  if (fpsHistory.length > 38) fpsHistory.shift();

  const w = sparkCanvas.width;
  const h = sparkCanvas.height;
  sparkCtx.clearRect(0, 0, w, h);
  sparkCtx.strokeStyle = "#ebb95c";
  sparkCtx.lineWidth = 1.5;
  sparkCtx.beginPath();
  for (let i = 0; i < fpsHistory.length; i++) {
    const x = (i / (fpsHistory.length - 1)) * w;
    const y = h - (fpsHistory[i] / 120) * (h - 3) - 1.5;
    if (i === 0) sparkCtx.moveTo(x, y);
    else sparkCtx.lineTo(x, y);
  }
  sparkCtx.stroke();
}

async function boot() {
  try {
    sizeCanvas();
    window.addEventListener("resize", sizeCanvas);
    bindControls();

    bootStatus.textContent = "Loading WebAssembly module…";
    await init();

    bootStatus.textContent = "Requesting WebGPU / WebGL2 adapter…";
    engine = await LumenWebEngine.create("lumen-canvas");

    const caps = JSON.parse(engine.get_capabilities_json());
    document.getElementById("backend-badge").textContent = caps.backend_name || "WebGPU";
    document.getElementById("tier-badge").textContent = caps.recommended_tier || "Auto";
    document.getElementById("adapter-name").textContent =
      `${caps.adapter_name || "GPU"} · ${caps.device_type || ""}`;

    syncUiFromConfig(JSON.parse(engine.get_config_json()));
    bootOverlay.classList.add("hidden");

    // Expose engine hook for debugging / automated inspection
    window.__lumenEngine = engine;

    let lastTs = performance.now();
    let lastHudUpdate = 0;

    function tick(now) {
      const dt = Math.min(0.1, Math.max(0.001, (now - lastTs) / 1000));
      lastTs = now;

      try {
        engine.step(dt);
      } catch (err) {
        console.error("Frame error:", err);
      }

      if (now - lastHudUpdate > 160) {
        lastHudUpdate = now;
        const stats = JSON.parse(engine.get_stats_json());
        document.getElementById("stat-fps").textContent = stats.fps.toFixed(0);
        document.getElementById("stat-ms").textContent = `${stats.frame_time_ms.toFixed(1)} ms`;
        document.getElementById("stat-res").textContent =
          `${stats.render_width}×${stats.render_height} (${Math.round(stats.render_scale * 100)}%)`;
        document.getElementById("stat-tris").textContent =
          `${(stats.total_triangles / 1000).toFixed(1)}k · ${stats.bvh_nodes}n`;
        drawSparkline(stats.fps);

        const listEl = document.getElementById("render-graph-list");
        if (listEl && stats.active_passes) {
          listEl.innerHTML = stats.active_passes
            .map((p) => `<span class="pass-chip">${p}</span>`)
            .join("");
        }

        if (stats.fallback_notes && stats.fallback_notes.length > 0) {
          fallbackBanner.textContent = stats.fallback_notes.join(" · ");
          fallbackBanner.classList.remove("hidden");
        } else {
          fallbackBanner.classList.add("hidden");
        }
      }

      requestAnimationFrame(tick);
    }

    requestAnimationFrame(tick);
  } catch (err) {
    console.error("Lumen boot error:", err);
    bootStatus.textContent = `Initialization failed: ${err}`;
  }
}

boot();
