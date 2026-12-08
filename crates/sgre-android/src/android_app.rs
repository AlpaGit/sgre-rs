//! Android `NativeActivity` entry point (`android_main`), `winit` + `wgpu` 24 lifecycle,
//! data-source selection, and 60 Hz game loop.
//!
//! Data source resolution order (zero personal domains or decryption keys hardcoded in repo):
//! 1. Local `<files>/wind3d11data/` containing `script_info.psb.m` + seed in `sgre_key.txt` or
//!    `sgre_steam.exe`.
//! 2. Remote pack URL from `<files>/pack_url.txt` (first non-empty line), streamed via HTTP 206
//!    Range + 512 MiB LRU disk cache in `<cacheDir>/sgre-pack/`.
//! 3. Optional compile-time `SGRE_PACK_URL` (`option_env!("SGRE_PACK_URL")`), empty by default.
//!
//! Persistent saves live in `<internal_data_path>/saves` and survive in-place APK updates signed
//! with the same key.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use m2_host::{ArchiveProvider, FsArchiveProvider, Host, HostConfig, key};
use m2_render::{DEFAULT_VRAM_BUDGET_BYTES, Renderer, RendererConfig};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, TouchPhase as WinitTouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, KeyCode, NamedKey, PhysicalKey};
use winit::platform::android::EventLoopBuilderExtAndroid;
use winit::platform::android::activity::AndroidApp;
use winit::window::{Window, WindowAttributes, WindowId};

use crate::audio::AudioBridge;
use crate::http_vfs::{HttpPackClient, HttpRangeArchiveProvider, spawn_apk_update_check};
use crate::input::{TouchInputState, TouchPhase};
use crate::save_store::FileSaveStore;
use crate::video::{VideoManager, VideoSourceBackend};

const FIXED_STEP_SECS: f64 = 1.0 / 60.0;
const FIXED_STEP_MS: f64 = 1000.0 / 60.0;
/// Current APK `versionCode` used for non-blocking `version.json` update checks.
const APK_VERSION_CODE: u32 = 1;
/// Mobile VRAM cache budget (192 MiB) to stay comfortable on 4-6 GB Android devices.
const ANDROID_VRAM_BUDGET_BYTES: usize = 192 * 1024 * 1024;
/// Mobile VFS RAM buffer cache budget (32 MiB).
const ANDROID_VFS_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// Entry point invoked by `android-activity` (`NativeActivity`) from `libsgre_android.so`.
#[unsafe(no_mangle)]
pub fn android_main(app: AndroidApp) {
    android_logger::init_once(
        android_logger::Config::default()
            .with_tag("sgre")
            .with_max_level(log::LevelFilter::Info),
    );
    std::panic::set_hook(Box::new(|info| {
        log::error!("sgre-android panic: {info}");
    }));

    if let Err(err) = run(app) {
        tracing::error!("sgre-android exited with error: {err:#}");
    }
}

enum SelectedSource {
    Local {
        data_dir: PathBuf,
        seed: String,
    },
    Remote {
        pack_url: String,
        cache_dir: PathBuf,
    },
}

fn run(app: AndroidApp) -> Result<()> {
    let internal_files = app.internal_data_path();
    let external_files = app.external_data_path();

    // Saves strictly live in `internal_data_path()/saves` so they survive in-place APK upgrades
    // signed by the same keystore without requiring external storage permissions.
    let save_dir = internal_files
        .as_deref()
        .or(external_files.as_deref())
        .context("Android app internal_data_path is unavailable")?
        .join("saves");

    // Android's `cacheDir` is `<app_data>/cache`, sibling to `internal_data_path()` (`files`).
    let cache_dir = resolve_cache_dir(internal_files.as_deref(), external_files.as_deref());

    let source = select_data_source(
        external_files.as_deref(),
        internal_files.as_deref(),
        cache_dir,
    )?;

    if let SelectedSource::Remote { pack_url, .. } = &source {
        spawn_apk_update_check(pack_url, APK_VERSION_CODE);
    }

    let event_loop = EventLoop::builder()
        .with_android_app(app)
        .build()
        .context("failed to build Android winit event loop")?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut handler = AndroidAppHandler::new(source, save_dir)?;
    event_loop
        .run_app(&mut handler)
        .context("Android winit event loop failed")?;

    if let Some(err) = handler.fatal_err {
        return Err(err);
    }
    Ok(())
}

fn resolve_cache_dir(internal_files: Option<&Path>, external_files: Option<&Path>) -> PathBuf {
    if let Some(internal) = internal_files {
        if let Some(app_root) = internal.parent() {
            let candidate = app_root.join("cache").join("sgre-pack");
            if std::fs::create_dir_all(&candidate).is_ok() {
                return candidate;
            }
        }
        return internal.join("sgre-pack-cache");
    }
    if let Some(ext) = external_files {
        return ext.join("sgre-pack-cache");
    }
    std::env::temp_dir().join("sgre-pack")
}

fn select_data_source(
    external_files: Option<&Path>,
    internal_files: Option<&Path>,
    cache_dir: PathBuf,
) -> Result<SelectedSource> {
    let search_dirs: Vec<&Path> = [external_files, internal_files]
        .into_iter()
        .flatten()
        .collect();

    // 1. Check local `wind3d11data/` containing `script_info.psb.m`.
    for dir in &search_dirs {
        let data_dir = dir.join("wind3d11data");
        if data_dir.join("script_info.psb.m").is_file()
            && let Some(seed) = read_local_seed(dir)
        {
            tracing::info!(path = %data_dir.display(), "using local wind3d11data");
            return Ok(SelectedSource::Local { data_dir, seed });
        }
    }

    // 2. Check user-provided `files/pack_url.txt`.
    for dir in &search_dirs {
        let url_file = dir.join("pack_url.txt");
        if let Some(url) = read_first_non_empty_line(&url_file) {
            tracing::info!(%url, cache = %cache_dir.display(), "using pack_url.txt");
            return Ok(SelectedSource::Remote {
                pack_url: url,
                cache_dir,
            });
        }
    }

    // 3. Check optional compile-time `SGRE_PACK_URL` (empty by default in repo builds).
    if let Some(url) = option_env!("SGRE_PACK_URL")
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        tracing::info!(%url, cache = %cache_dir.display(), "using SGRE_PACK_URL");
        return Ok(SelectedSource::Remote {
            pack_url: url.to_owned(),
            cache_dir,
        });
    }

    bail!(
        "No SGRE data source configured: place pack_url.txt or wind3d11data/ in app files dir, \
         or build with SGRE_PACK_URL"
    )
}

fn read_first_non_empty_line(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    text.lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))
        .map(str::to_owned)
}

fn read_local_seed(base_dir: &Path) -> Option<String> {
    if let Some(seed) = read_first_non_empty_line(&base_dir.join("sgre_key.txt")) {
        return Some(seed);
    }
    let exe = base_dir.join("sgre_steam.exe");
    let bytes = std::fs::read(&exe).ok()?;
    let needle = b"-outputlog\0";
    let idx = bytes.windows(needle.len()).position(|w| w == needle)?;
    let mut pos = idx + needle.len();
    while pos < bytes.len() && bytes[pos] == 0 {
        pos += 1;
    }
    let end = bytes[pos..].iter().position(|&b| b == 0).map(|o| pos + o)?;
    let seed = std::str::from_utf8(&bytes[pos..end]).ok()?;
    (!seed.is_empty()).then(|| seed.to_owned())
}

struct GpuSurface {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
}

struct AndroidAppHandler {
    instance: wgpu::Instance,
    window: Option<Arc<Window>>,
    surface: Option<GpuSurface>,
    format: Option<wgpu::TextureFormat>,
    renderer: Option<Renderer>,
    host: Host,
    audio: AudioBridge,
    video: VideoManager,
    input: TouchInputState,
    last_frame: Option<Instant>,
    accumulator: f64,
    fatal_err: Option<anyhow::Error>,
}

impl AndroidAppHandler {
    fn new(source: SelectedSource, save_dir: PathBuf) -> Result<Self> {
        let (seed, provider, video_backend): (
            String,
            Box<dyn ArchiveProvider>,
            VideoSourceBackend,
        ) = match source {
            SelectedSource::Local { data_dir, seed } => (
                seed.clone(),
                Box::new(FsArchiveProvider::new(&data_dir)),
                VideoSourceBackend::Local {
                    data_root: data_dir,
                    seed,
                },
            ),
            SelectedSource::Remote {
                pack_url,
                cache_dir,
            } => {
                let client = HttpPackClient::connect_default(&pack_url, cache_dir)?;
                let seed = client.seed().to_owned();
                let provider = Box::new(HttpRangeArchiveProvider::new(Arc::clone(&client)));
                (seed, provider, VideoSourceBackend::Remote(client))
            }
        };

        let audio = AudioBridge::new(true);
        let video = VideoManager::new(video_backend);

        let mut host_cfg = HostConfig::new(seed);
        host_cfg.steam_os = true;
        host_cfg.language = String::from("en");
        host_cfg.external_movie_clock = video.is_hardware_mediacodec_active();
        host_cfg.vfs_cache_limit_bytes = ANDROID_VFS_CACHE_BYTES;

        let store = Box::new(FileSaveStore::new(&save_dir));
        let mut host = Host::new(host_cfg, provider, store);
        host.boot().context("failed to boot script/main.nut")?;

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });

        Ok(Self {
            instance,
            window: None,
            surface: None,
            format: None,
            renderer: None,
            host,
            audio,
            video,
            input: TouchInputState::new(),
            last_frame: None,
            accumulator: 0.0,
            fatal_err: None,
        })
    }

    fn init_or_recreate_surface(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let window = match &self.window {
            Some(win) => Arc::clone(win),
            None => {
                let attrs = WindowAttributes::default().with_title("STEINS;GATE RE:BOOT");
                let win = Arc::new(
                    event_loop
                        .create_window(attrs)
                        .context("failed to create Android window")?,
                );
                self.window = Some(Arc::clone(&win));
                win
            }
        };

        let surface = self
            .instance
            .create_surface(Arc::clone(&window))
            .context("failed to create Android wgpu surface")?;

        if self.renderer.is_none() {
            let adapter =
                pollster::block_on(self.instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                }))
                .context("no compatible Android Vulkan/GLES GPU adapter found")?;

            let mut features = wgpu::Features::empty();
            if adapter
                .features()
                .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
            {
                features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
            }

            let (device, queue) = pollster::block_on(
                adapter.request_device(
                    &wgpu::DeviceDescriptor {
                        label: Some("sgre_android_device"),
                        required_features: features,
                        required_limits: wgpu::Limits::downlevel_webgl2_defaults()
                            .using_resolution(adapter.limits()),
                        memory_hints: wgpu::MemoryHints::MemoryUsage,
                    },
                    None,
                ),
            )
            .context("failed to request Android wgpu device")?;

            let caps = surface.get_capabilities(&adapter);
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| !f.is_srgb())
                .unwrap_or(caps.formats[0]);

            let renderer = Renderer::new(
                device,
                queue,
                RendererConfig {
                    target_format: format,
                    vram_budget_bytes: ANDROID_VRAM_BUDGET_BYTES.min(DEFAULT_VRAM_BUDGET_BYTES),
                },
            );
            tracing::info!(
                ?format,
                supports_bc7 = renderer.supports_bc7(),
                "Android wgpu renderer ready"
            );
            self.format = Some(format);
            self.renderer = Some(renderer);
        }

        let (Some(renderer), Some(format)) = (&self.renderer, self.format) else {
            bail!("renderer not initialized");
        };

        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: Vec::new(),
            desired_maximum_frame_latency: 2,
        };
        surface.configure(renderer.device(), &config);
        self.surface = Some(GpuSurface { surface, config });
        self.last_frame = Some(Instant::now());
        self.accumulator = 0.0;
        window.request_redraw();
        Ok(())
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if let (Some(renderer), Some(gs)) = (&self.renderer, &mut self.surface) {
            gs.config.width = width;
            gs.config.height = height;
            gs.surface.configure(renderer.device(), &gs.config);
        }
    }

    fn tick_and_render(&mut self) -> bool {
        let (Some(renderer), Some(gs)) = (&mut self.renderer, &mut self.surface) else {
            return true;
        };

        let now = Instant::now();
        let dt = self
            .last_frame
            .replace(now)
            .map_or(FIXED_STEP_SECS, |prev| {
                now.duration_since(prev)
                    .min(Duration::from_millis(100))
                    .as_secs_f64()
            });
        self.accumulator += dt;

        let mut steps = 0u32;
        while self.accumulator >= FIXED_STEP_SECS && steps < 4 {
            let fi = self.input.take_frame_input();
            if let Err(err) = self.host.step(fi) {
                tracing::error!(%err, "host step failed");
                return false;
            }
            self.audio.sync_with_host(&mut self.host);
            self.video.update(
                &mut self.host,
                renderer,
                Some(&mut self.audio),
                FIXED_STEP_MS,
            );
            self.accumulator -= FIXED_STEP_SECS;
            steps += 1;
        }

        if self.host.exit_requested() {
            return false;
        }

        let frame = match gs.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gs.surface.configure(renderer.device(), &gs.config);
                return true;
            }
            Err(wgpu::SurfaceError::Timeout) => return true,
            Err(wgpu::SurfaceError::OutOfMemory | wgpu::SurfaceError::Other) => return false,
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        {
            let sc = self.host.scene().borrow();
            let mut vfs = self.host.vfs().borrow_mut();
            renderer.render_scene(&sc, &mut vfs, &view, gs.config.width, gs.config.height);
        }
        frame.present();
        true
    }
}

impl ApplicationHandler for AndroidAppHandler {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.audio.resume();
        self.video.set_paused(false);
        if let Err(err) = self.init_or_recreate_surface(event_loop) {
            tracing::error!("resumed failed: {err:#}");
            self.fatal_err = Some(err);
            event_loop.exit();
        }
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        // Drop wgpu surface cleanly before Android destroys ANativeWindow.
        self.surface = None;
        self.last_frame = None;
        self.accumulator = 0.0;
        self.input.clear_held();
        self.video.set_paused(true);
        self.audio.pause();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => {
                if let Some(renderer) = &mut self.renderer {
                    self.video.stop_all(renderer, Some(&self.audio));
                }
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                self.resize(size.width, size.height);
            }
            WindowEvent::Focused(false) => {
                self.input.clear_held();
            }
            WindowEvent::Touch(touch) => {
                let phase = match touch.phase {
                    WinitTouchPhase::Started => TouchPhase::Started,
                    WinitTouchPhase::Moved => TouchPhase::Moved,
                    WinitTouchPhase::Ended => TouchPhase::Ended,
                    WinitTouchPhase::Cancelled => TouchPhase::Cancelled,
                };
                if let Some(gs) = &self.surface {
                    self.input.on_touch(
                        touch.id,
                        phase,
                        touch.location.x as f32,
                        touch.location.y as f32,
                        gs.config.width,
                        gs.config.height,
                    );
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(gs) = &self.surface {
                    self.input.on_cursor_moved(
                        position.x as f32,
                        position.y as f32,
                        gs.config.width,
                        gs.config.height,
                    );
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let idx = match button {
                    MouseButton::Left => Some(0),
                    MouseButton::Right => Some(1),
                    MouseButton::Middle => Some(2),
                    _ => None,
                };
                if let Some(idx) = idx {
                    self.input
                        .set_mouse_button(idx, state == ElementState::Pressed);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if matches!(
                    event.logical_key,
                    Key::Named(NamedKey::BrowserBack | NamedKey::GoBack)
                ) {
                    if pressed && !event.repeat {
                        self.input.on_android_back();
                    }
                    return;
                }
                if let PhysicalKey::Code(code) = event.physical_key {
                    let bit = map_keycode(code);
                    self.input.set_key_bit(bit, pressed);
                }
            }
            WindowEvent::RedrawRequested => {
                if !self.tick_and_render() {
                    if let Some(renderer) = &mut self.renderer {
                        self.video.stop_all(renderer, Some(&self.audio));
                    }
                    event_loop.exit();
                } else if let Some(win) = &self.window {
                    win.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if self.surface.is_some()
            && let Some(win) = &self.window
        {
            win.request_redraw();
        }
    }
}

fn map_keycode(code: KeyCode) -> u32 {
    match code {
        KeyCode::Enter | KeyCode::KeyZ | KeyCode::Space => key::A,
        KeyCode::Escape | KeyCode::KeyX | KeyCode::Backspace => key::B,
        KeyCode::ArrowUp | KeyCode::KeyW => key::UP,
        KeyCode::ArrowDown | KeyCode::KeyS => key::DOWN,
        KeyCode::ArrowLeft | KeyCode::KeyA => key::LEFT,
        KeyCode::ArrowRight | KeyCode::KeyD => key::RIGHT,
        KeyCode::Tab | KeyCode::ControlRight => key::R,
        KeyCode::KeyB | KeyCode::PageUp => key::L,
        KeyCode::KeyM | KeyCode::KeyI => key::START,
        KeyCode::KeyC => key::Y,
        _ => 0,
    }
}
