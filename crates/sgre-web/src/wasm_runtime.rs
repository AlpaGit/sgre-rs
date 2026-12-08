//! `wasm-bindgen` entry points for `sgre-web` (WebGPU + WebGL2 fallback, 60 Hz fixed-step loop,
//! WebAudio PCM rendering, HTML5 `<video>` synchronization, and IndexedDB/localStorage saves).

use std::sync::Arc;

use js_sys::{Array, Map, Object, Reflect, Uint8Array};
use m2_host::{Host, HostConfig};
use m2_render::{Renderer, RendererConfig};
use wasm_bindgen::prelude::*;
use web_sys::{DedicatedWorkerGlobalScope, File, HtmlCanvasElement, OffscreenCanvas};

use crate::audio::WebAudioBridge;
use crate::input::WebInputState;
use crate::save_store::{SharedWebSaveStore, WebSaveStore};
use crate::seed::{MAX_WEB_SURFACE_DIM, clamp_surface_dims, extract_seed_from_exe_bytes};
use crate::video::{
    MovieDirective, MovieTracker, decrypt_mkv_chunk_in_place, derive_mkv_key_bytes,
    directives_to_json,
};
use crate::wasm_vfs::WebArchiveProvider;

const FIXED_STEP_MS: f64 = 1000.0 / 60.0;
const MAX_STEPS_PER_FRAME: u32 = 4;
/// Bounded VFS RAM cache for 32-bit WebAssembly (48 MiB).
const WEB_VFS_CACHE_BYTES: usize = 48 * 1024 * 1024;
/// Bounded GPU texture cache for browser tabs / mobile GPUs (192 MiB).
const WEB_VRAM_BUDGET_BYTES: usize = 192 * 1024 * 1024;

/// Posts a structured message to the main thread when running inside a dedicated Web Worker.
fn post_worker_message(msg: &Object) {
    if let Ok(scope) = js_sys::global().dyn_into::<DedicatedWorkerGlobalScope>() {
        let _ = scope.post_message(msg);
    }
}

/// Posts a boot progress update (`{ type: "progress", stage, pct, text }`) from inside the Worker.
pub(crate) fn post_worker_progress(stage: &str, pct: u32, text: &str) {
    let obj = Object::new();
    let _ = Reflect::set(
        &obj,
        &JsValue::from_str("type"),
        &JsValue::from_str("progress"),
    );
    let _ = Reflect::set(&obj, &JsValue::from_str("stage"), &JsValue::from_str(stage));
    let _ = Reflect::set(
        &obj,
        &JsValue::from_str("pct"),
        &JsValue::from_f64(f64::from(pct)),
    );
    let _ = Reflect::set(&obj, &JsValue::from_str("text"), &JsValue::from_str(text));
    post_worker_message(&obj);
}

/// Installs a lightweight panic hook that logs panics to `console.error` AND notifies the main
/// thread (`{ type: "error", message }`) so a panic inside an `async fn` never hangs a Promise.
#[wasm_bindgen]
pub fn init_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let msg = format!("[sgre-web panic] {info}");
        web_sys::console::error_1(&JsValue::from_str(&msg));
        let obj = Object::new();
        let _ = Reflect::set(
            &obj,
            &JsValue::from_str("type"),
            &JsValue::from_str("error"),
        );
        let _ = Reflect::set(
            &obj,
            &JsValue::from_str("message"),
            &JsValue::from_str(&msg),
        );
        post_worker_message(&obj);
    }));
}

/// Extracts the archive decryption seed in read-only mode from `sgre_steam.exe` bytes.
#[wasm_bindgen]
pub fn extract_seed_from_exe(exe_bytes: &[u8]) -> Result<String, JsValue> {
    extract_seed_from_exe_bytes(exe_bytes).map_err(|e| JsValue::from_str(&e.to_string()))
}

/// Derives the 4096-byte cyclic XOR key for an encrypted `movie/*.webm` file.
#[wasm_bindgen]
pub fn derive_mkv_key(seed: &str, filename: &str) -> Vec<u8> {
    derive_mkv_key_bytes(seed, filename).to_vec()
}

/// Decrypts `chunk` in place at `file_offset` using a 4096-byte key returned by `derive_mkv_key`.
#[wasm_bindgen]
pub fn decrypt_mkv_chunk(key: &[u8], file_offset: f64, chunk: &mut [u8]) -> Result<(), JsValue> {
    if !file_offset.is_finite() || file_offset < 0.0 {
        return Err(JsValue::from_str(
            "file_offset must be a non-negative integer",
        ));
    }
    if !decrypt_mkv_chunk_in_place(key, file_offset as u64, chunk) {
        return Err(JsValue::from_str("MKV key must be exactly 4096 bytes"));
    }
    Ok(())
}

/// Live WebAssembly runtime owning `wgpu::Surface`, `m2_render::Renderer`, `m2_host::Host`,
/// `WebAudioBridge`, `WebInputState`, `MovieTracker`, and `SharedWebSaveStore`.
#[wasm_bindgen]
pub struct WasmRuntime {
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    backend_info: String,
    host: Host,
    audio: WebAudioBridge,
    input: WebInputState,
    movies: MovieTracker,
    saves: SharedWebSaveStore,
    accumulator_ms: f64,
    // Reused per-frame directive buffer and JSON output scratch to avoid steady-state churn.
    directives_scratch: Vec<MovieDirective>,
    json_scratch: String,
}

#[wasm_bindgen]
impl WasmRuntime {
    /// Initializes the runtime targeting an `OffscreenCanvas` inside a dedicated Web Worker.
    ///
    /// - `local_files`: JS `Map<string, File>` for local folder mode (may be empty).
    /// - `http_ranges`: JS `Map<string, { url: string, size: number }>` for HTTP Range 206 streaming.
    /// - `preloaded`: JS `Map<string, Uint8Array>` for small pre-fetched buffers (`*_info.psb.m`, etc.).
    #[wasm_bindgen]
    #[allow(clippy::too_many_arguments)]
    pub async fn create_offscreen(
        canvas: OffscreenCanvas,
        width: u32,
        height: u32,
        seed: String,
        language: String,
        audio_sample_rate: u32,
        local_files: &Map,
        http_ranges: &Map,
        preloaded: &Map,
        initial_saves_json: &str,
        force_webgl2: bool,
    ) -> Result<WasmRuntime, JsValue> {
        init_panic_hook();
        let target = wgpu::SurfaceTarget::OffscreenCanvas(canvas);
        Self::create_with_target(
            target,
            width,
            height,
            seed,
            language,
            audio_sample_rate,
            local_files,
            http_ranges,
            preloaded,
            initial_saves_json,
            force_webgl2,
        )
        .await
    }

    /// Initializes the runtime targeting a main-thread `HTMLCanvasElement` (fallback when running
    /// with preloaded archives outside a Worker).
    #[wasm_bindgen]
    #[allow(clippy::too_many_arguments)]
    pub async fn create_canvas(
        canvas: HtmlCanvasElement,
        width: u32,
        height: u32,
        seed: String,
        language: String,
        audio_sample_rate: u32,
        local_files: &Map,
        http_ranges: &Map,
        preloaded: &Map,
        initial_saves_json: &str,
        force_webgl2: bool,
    ) -> Result<WasmRuntime, JsValue> {
        init_panic_hook();
        let target = wgpu::SurfaceTarget::Canvas(canvas);
        Self::create_with_target(
            target,
            width,
            height,
            seed,
            language,
            audio_sample_rate,
            local_files,
            http_ranges,
            preloaded,
            initial_saves_json,
            force_webgl2,
        )
        .await
    }

    /// Returns a human-readable summary of the active GPU backend and texture compression mode
    /// (for example `"WebGPU (BC7)"` or `"WebGL2 (RGBA8)"`).
    #[wasm_bindgen]
    pub fn backend_info(&self) -> String {
        self.backend_info.clone()
    }

    /// Returns the actual mixer sample rate in Hz.
    #[wasm_bindgen]
    pub fn audio_sample_rate(&self) -> u32 {
        self.audio.sample_rate()
    }

    /// Resizes the `wgpu` swapchain surface when the viewport or `devicePixelRatio` changes.
    #[wasm_bindgen]
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        let max_dim = self
            .renderer
            .device()
            .limits()
            .max_texture_dimension_2d
            .min(MAX_WEB_SURFACE_DIM);
        let (width, height) = clamp_surface_dims(width, height, max_dim);
        if self.surface_config.width == width && self.surface_config.height == height {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface
            .configure(self.renderer.device(), &self.surface_config);
    }

    /// Handles a DOM `KeyboardEvent.code` key press or release.
    #[wasm_bindgen]
    pub fn on_key_code(&mut self, code: &str, pressed: bool) {
        self.input.on_key_code(code, pressed);
    }

    /// Updates cursor position from physical canvas pixels.
    #[wasm_bindgen]
    pub fn on_mouse_move(&mut self, px: f32, py: f32) {
        self.input.on_mouse_move(
            px,
            py,
            self.surface_config.width,
            self.surface_config.height,
        );
    }

    /// Updates mouse button state (`0` = left, `1` = middle, `2` = right).
    #[wasm_bindgen]
    pub fn on_mouse_button(&mut self, button: u32, pressed: bool) {
        self.input.on_mouse_button(button, pressed);
    }

    /// Accumulates mouse wheel scroll delta in lines (positive = up).
    #[wasm_bindgen]
    pub fn on_mouse_wheel(&mut self, delta_lines: f32) {
        self.input.on_mouse_wheel(delta_lines);
    }

    /// Updates Gamepad API button bitmask and stick axes.
    #[wasm_bindgen]
    pub fn on_gamepad_state(&mut self, buttons: u32, lx: f32, ly: f32, rx: f32, ry: f32) {
        self.input.on_gamepad_state(buttons, lx, ly, rx, ry);
    }

    /// Injects a single-finger touch tap at physical canvas coordinates `(px, py)`.
    #[wasm_bindgen]
    pub fn on_touch_tap(&mut self, px: f32, py: f32) {
        self.input.on_touch_tap(
            px,
            py,
            self.surface_config.width,
            self.surface_config.height,
        );
    }

    /// Injects a two-finger touch tap (Back / Cancel).
    #[wasm_bindgen]
    pub fn on_touch_two_finger(&mut self) {
        self.input.on_touch_two_finger();
    }

    /// Injects an upward touch swipe (Backlog).
    #[wasm_bindgen]
    pub fn on_touch_swipe_up(&mut self) {
        self.input.on_touch_swipe_up();
    }

    /// Injects a downward touch swipe (System Menu).
    #[wasm_bindgen]
    pub fn on_touch_swipe_down(&mut self) {
        self.input.on_touch_swipe_down();
    }

    /// Sets or clears a virtual HUD button bitmask (`m2_host::key::*`).
    #[wasm_bindgen]
    pub fn set_virtual_button(&mut self, key_mask: u32, pressed: bool) {
        self.input.set_virtual_button(key_mask, pressed);
    }

    /// Clears all held inputs (called on tab blur / visibility hidden).
    #[wasm_bindgen]
    pub fn clear_held_inputs(&mut self) {
        self.input.clear_held();
    }

    /// Sets the web UI user volume (`0.0..=1.0`).
    #[wasm_bindgen]
    pub fn set_user_volume(&mut self, volume: f32) {
        self.audio.set_user_volume(volume);
    }

    /// Sets the web UI mute flag.
    #[wasm_bindgen]
    pub fn set_user_muted(&mut self, muted: bool) {
        self.audio.set_user_muted(muted);
    }

    /// Renders interleaved stereo `f32` PCM (`[L0, R0, ...]`) into `out` for WebAudio.
    #[wasm_bindgen]
    pub fn render_audio_f32(&mut self, out: &mut [f32]) {
        self.audio.render_interleaved_f32(out);
    }

    /// Uploads a decoded RGBA8 video frame from the main-thread `<video>` element into `m2-render`.
    #[wasm_bindgen]
    pub fn upload_movie_rgba8(
        &mut self,
        movie_id: f64,
        movie_path: &str,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), JsValue> {
        let id = movie_id.max(0.0) as u64;
        let path_opt = (!movie_path.is_empty()).then_some(movie_path);
        self.renderer
            .upload_movie_rgba8(id, path_opt, width, height, rgba)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Feeds playback clock state from the main-thread `<video>` element back into `Host`.
    #[wasm_bindgen]
    pub fn sync_movie_state(
        &mut self,
        movie_id: f64,
        elapsed_ms: f64,
        duration_ms: f64,
        playing: bool,
        finished: bool,
    ) {
        let id = movie_id.max(0.0) as u64;
        self.host
            .sync_movie_state(id, elapsed_ms, duration_ms, playing, finished);
    }

    /// Releases GPU textures owned by a stopped or finished movie.
    #[wasm_bindgen]
    pub fn remove_movie(&mut self, movie_id: f64) {
        let id = movie_id.max(0.0) as u64;
        self.renderer.remove_movie(id);
    }

    /// Drains pending IndexedDB / `localStorage` save ops as a JSON array.
    #[wasm_bindgen]
    pub fn drain_save_ops_json(&self) -> String {
        self.saves.drain_dirty_ops_json()
    }

    /// Exports all saves as a deterministic JSON backup string.
    #[wasm_bindgen]
    pub fn export_saves_json(&self) -> String {
        self.saves.export_json()
    }

    /// Imports saves from a JSON backup string, returning the number of imported entries.
    #[wasm_bindgen]
    pub fn import_saves_json(&self, json: &str) -> Result<u32, JsValue> {
        self.saves
            .import_json(json, true)
            .map(|n| n as u32)
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Advances the fixed 60 Hz simulation accumulator by `dt_ms` (clamped to 100 ms), synchronizes
    /// audio and movie directives, and composites one frame to the canvas.
    ///
    /// Returns a compact JSON object containing `exit`, `saves_dirty`, `draw_calls`, `vram_mib`,
    /// `voices`, and `movies` directives for the main-thread `<video>` controller.
    #[wasm_bindgen]
    pub fn tick_and_render(&mut self, dt_ms: f64) -> Result<String, JsValue> {
        let clamped_dt = if dt_ms.is_finite() && dt_ms > 0.0 {
            dt_ms.min(100.0)
        } else {
            FIXED_STEP_MS
        };
        self.accumulator_ms += clamped_dt;

        let mut steps = 0u32;
        while self.accumulator_ms >= FIXED_STEP_MS && steps < MAX_STEPS_PER_FRAME {
            let fi = self.input.take_frame_input();
            self.host
                .step(fi)
                .map_err(|e| JsValue::from_str(&format!("host step failed: {e}")))?;
            self.audio.sync_with_host(&mut self.host);
            self.accumulator_ms -= FIXED_STEP_MS;
            steps += 1;
        }
        // Prevent spiral of death if a tab paused for long.
        if self.accumulator_ms > FIXED_STEP_MS * 4.0 {
            self.accumulator_ms = 0.0;
        }

        {
            let sc = self.host.scene().borrow();
            self.movies.diff_scene(&sc, &mut self.directives_scratch);
        }
        for dir in &self.directives_scratch {
            if let MovieDirective::Stop { id } = dir {
                self.renderer.remove_movie(*id);
            }
        }

        let mut draw_calls = 0usize;
        match self.surface.get_current_texture() {
            Ok(frame) => {
                let view = frame
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                let stats = {
                    let sc = self.host.scene().borrow();
                    let mut vfs = self.host.vfs().borrow_mut();
                    self.renderer.render_scene(
                        &sc,
                        &mut vfs,
                        &view,
                        self.surface_config.width,
                        self.surface_config.height,
                    )
                };
                draw_calls = stats.draw_calls;
                frame.present();
            }
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface
                    .configure(self.renderer.device(), &self.surface_config);
            }
            Err(wgpu::SurfaceError::Timeout) => {}
            Err(e) => {
                return Err(JsValue::from_str(&format!("wgpu surface error: {e}")));
            }
        }

        let exit = self.host.exit_requested();
        let saves_dirty = self.saves.has_dirty_ops();
        let vram_mib = self.renderer.vram_used_bytes() / (1024 * 1024);
        let voices = self.audio.active_voice_count();

        self.json_scratch.clear();
        use std::fmt::Write;
        let _ = write!(
            self.json_scratch,
            "{{\"exit\":{exit},\"saves_dirty\":{saves_dirty},\"draw_calls\":{draw_calls},\"vram_mib\":{vram_mib},\"voices\":{voices},\"movies\":"
        );
        directives_to_json(&self.directives_scratch, &mut self.json_scratch);
        self.json_scratch.push('}');
        Ok(self.json_scratch.clone())
    }
}

impl WasmRuntime {
    #[allow(clippy::too_many_arguments)]
    async fn create_with_target(
        target: wgpu::SurfaceTarget<'static>,
        width: u32,
        height: u32,
        seed: String,
        language: String,
        audio_sample_rate: u32,
        local_files: &Map,
        http_ranges: &Map,
        preloaded: &Map,
        initial_saves_json: &str,
        force_webgl2: bool,
    ) -> Result<Self, JsValue> {
        let width = width.max(1);
        let height = height.max(1);

        // When `force_webgl2` is requested (for example after a WebGPU watchdog timeout or
        // adapter error), instantiate the GL backend directly without touching `navigator.gpu`.
        let instance = if force_webgl2 {
            wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::GL,
                ..Default::default()
            })
        } else {
            wgpu::util::new_instance_with_webgpu_detection(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL,
                ..Default::default()
            })
            .await
        };

        let surface = instance.create_surface(target).map_err(|e| {
            JsValue::from_str(&format!("failed to create wgpu canvas surface: {e}"))
        })?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| {
                JsValue::from_str(if force_webgl2 {
                    "no compatible WebGL2 graphics adapter available"
                } else {
                    "no compatible WebGPU or WebGL2 graphics adapter available"
                })
            })?;

        let adapter_info = adapter.get_info();
        let mut features = wgpu::Features::empty();
        if adapter
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        {
            features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
        }

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("sgre_web_device"),
                    required_features: features,
                    required_limits: wgpu::Limits::downlevel_webgl2_defaults()
                        .using_resolution(adapter.limits()),
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                },
                None,
            )
            .await
            .map_err(|e| JsValue::from_str(&format!("failed to request GPU device: {e}")))?;

        let caps = surface.get_capabilities(&adapter);
        if caps.formats.is_empty() {
            return Err(JsValue::from_str(
                "surface reported zero supported texture formats",
            ));
        }
        // Prefer non-sRGB format to match M2LIB D3D11 gamma-space blending.
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes[0]
        };

        let max_dim = device
            .limits()
            .max_texture_dimension_2d
            .min(MAX_WEB_SURFACE_DIM);
        let (surf_w, surf_h) = clamp_surface_dims(width, height, max_dim);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: surf_w,
            height: surf_h,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: Vec::new(),
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let renderer = Renderer::new(
            device,
            queue,
            RendererConfig {
                target_format: format,
                vram_budget_bytes: WEB_VRAM_BUDGET_BYTES,
            },
        );

        let backend_name = match adapter_info.backend {
            wgpu::Backend::BrowserWebGpu => "WebGPU",
            wgpu::Backend::Gl => "WebGL2",
            other => match other {
                wgpu::Backend::Vulkan => "Vulkan",
                wgpu::Backend::Metal => "Metal",
                wgpu::Backend::Dx12 => "DX12",
                _ => "GPU",
            },
        };
        let tex_mode = if renderer.supports_bc7() {
            "BC7"
        } else {
            "RGBA8"
        };
        let backend_info = format!("{backend_name} ({tex_mode})");

        post_worker_progress("boot", 98, "Demarrage [1/5] provider VFS...");
        let provider = build_archive_provider(local_files, http_ranges, preloaded)?;

        post_worker_progress("boot", 98, "Demarrage [2/5] sauvegardes locales...");
        let mut raw_store = WebSaveStore::new();
        if !initial_saves_json.trim().is_empty() {
            let _ = raw_store.import_json(initial_saves_json, false);
        }
        let saves = SharedWebSaveStore::new(raw_store);

        let mut host_cfg = HostConfig::new(seed);
        host_cfg.steam_os = true;
        host_cfg.language = if language.is_empty() {
            String::from("en")
        } else {
            language
        };
        host_cfg.external_movie_clock = true;
        host_cfg.vfs_cache_limit_bytes = WEB_VFS_CACHE_BYTES;

        post_worker_progress("boot", 98, "Demarrage [3/5] initialisation VM Squirrel...");
        let mut host = Host::new(host_cfg, Box::new(provider), Box::new(saves.share()));

        post_worker_progress("boot", 98, "Demarrage [4/5] execution script/main.nut...");
        host.boot()
            .map_err(|e| JsValue::from_str(&format!("failed to boot script/main.nut: {e}")))?;

        post_worker_progress("boot", 99, "Demarrage [5/5] synchronisation audio...");
        let mut audio = WebAudioBridge::new(audio_sample_rate);
        audio.sync_with_host(&mut host);

        Ok(Self {
            surface,
            surface_config,
            renderer,
            backend_info,
            host,
            audio,
            input: WebInputState::new(),
            movies: MovieTracker::new(),
            saves,
            accumulator_ms: 0.0,
            directives_scratch: Vec::with_capacity(4),
            json_scratch: String::with_capacity(256),
        })
    }
}

fn build_archive_provider(
    local_files: &Map,
    http_ranges: &Map,
    preloaded: &Map,
) -> Result<WebArchiveProvider, JsValue> {
    let mut provider = WebArchiveProvider::new();

    // 1. Register local `File` handles (zero bytes loaded up front).
    let local_iter = js_sys::try_iter(local_files)?
        .ok_or_else(|| JsValue::from_str("local_files must be iterable"))?;
    for entry in local_iter {
        let pair: Array = entry?.into();
        let Some(path) = pair.get(0).as_string() else {
            continue;
        };
        if let Ok(file) = pair.get(1).dyn_into::<File>() {
            provider.insert_local_file(&path, file);
        }
    }

    // 2. Register HTTP Range 206 streaming archives (`{ url, size }`).
    let http_iter = js_sys::try_iter(http_ranges)?
        .ok_or_else(|| JsValue::from_str("http_ranges must be iterable"))?;
    for entry in http_iter {
        let pair: Array = entry?.into();
        let Some(path) = pair.get(0).as_string() else {
            continue;
        };
        let meta = pair.get(1);
        let url_val = Reflect::get(&meta, &JsValue::from_str("url"))?;
        let size_val = Reflect::get(&meta, &JsValue::from_str("size"))?;
        let primed = Reflect::get(&meta, &JsValue::from_str("primed"))
            .ok()
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if let (Some(url), Some(size)) = (url_val.as_string(), size_val.as_f64()) {
            provider.insert_http_range(&path, url, size.max(0.0) as u64, primed);
        }
    }

    // 3. Register preloaded small buffers (override local/HTTP handles for instant O(1) reads).
    let preload_iter = js_sys::try_iter(preloaded)?
        .ok_or_else(|| JsValue::from_str("preloaded must be iterable"))?;
    for entry in preload_iter {
        let pair: Array = entry?.into();
        let Some(path) = pair.get(0).as_string() else {
            continue;
        };
        if let Ok(arr) = pair.get(1).dyn_into::<Uint8Array>() {
            let mut vec = vec![0u8; arr.byte_length() as usize];
            arr.copy_to(&mut vec);
            provider.insert_preloaded(&path, Arc::from(vec.into_boxed_slice()));
        }
    }

    Ok(provider)
}
