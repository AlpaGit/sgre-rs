//! Interactive `winit` + `wgpu` + `cpal` + WebM desktop PC application.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use m2_host::{FsArchiveProvider, Host, HostConfig};
use m2_render::{DEFAULT_VRAM_BUDGET_BYTES, Renderer, RendererConfig};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::PhysicalKey;
use winit::window::{Fullscreen, Window, WindowAttributes, WindowId};

use crate::audio::AudioBridge;
use crate::input::InputState;
use crate::save_store::FileSaveStore;
use crate::video::VideoManager;

const FIXED_STEP_SECS: f64 = 1.0 / 60.0;
const FIXED_STEP_MS: f64 = 1000.0 / 60.0;

struct InteractiveState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
    host: Host,
    audio: AudioBridge,
    video: VideoManager,
    input: InputState,
    last_frame: Instant,
    accumulator: f64,
    frames_rendered: u32,
    max_frames: Option<u32>,
}

impl InteractiveState {
    fn new(
        window: Arc<Window>,
        game_dir: &std::path::Path,
        save_dir: &std::path::Path,
        seed: &str,
        language: &str,
        max_frames: Option<u32>,
    ) -> Result<Self> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let surface = instance
            .create_surface(Arc::clone(&window))
            .context("failed to create wgpu window surface")?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .context("no compatible GPU adapter found")?;

        let mut features = wgpu::Features::empty();
        if adapter
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC)
        {
            features |= wgpu::Features::TEXTURE_COMPRESSION_BC;
        }

        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("sgre_app_device"),
                required_features: features,
                required_limits:
                    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .context("failed to request wgpu device")?;

        let caps = surface.get_capabilities(&adapter);
        // Prefer non-sRGB format to match M2LIB D3D11 gamma-space blending 1:1.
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

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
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
                vram_budget_bytes: DEFAULT_VRAM_BUDGET_BYTES,
            },
        );

        let data_dir = game_dir.join("wind3d11data");
        let audio = AudioBridge::new(true);
        let video = VideoManager::new(&data_dir, seed);

        let mut host_cfg = HostConfig::new(seed);
        host_cfg.steam_os = true;
        host_cfg.language = language.to_owned();
        host_cfg.external_movie_clock = video.is_available();

        let provider = Box::new(FsArchiveProvider::new(&data_dir));
        let store = Box::new(FileSaveStore::new(save_dir));
        let mut host = Host::new(host_cfg, provider, store);
        host.boot().context("failed to boot script/main.nut")?;

        Ok(Self {
            window,
            surface,
            surface_config,
            renderer,
            host,
            audio,
            video,
            input: InputState::new(),
            last_frame: Instant::now(),
            accumulator: 0.0,
            frames_rendered: 0,
            max_frames,
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface
            .configure(self.renderer.device(), &self.surface_config);
    }

    fn toggle_fullscreen(&self) {
        if self.window.fullscreen().is_some() {
            self.window.set_fullscreen(None);
        } else {
            self.window
                .set_fullscreen(Some(Fullscreen::Borderless(None)));
        }
    }

    fn tick_and_render(&mut self) -> bool {
        let now = Instant::now();
        let dt = now
            .duration_since(self.last_frame)
            .min(Duration::from_millis(100))
            .as_secs_f64();
        self.last_frame = now;
        self.accumulator += dt;

        let mut steps = 0u32;
        while self.accumulator >= FIXED_STEP_SECS && steps < 4 {
            let fi = self.input.take_frame_input();
            if let Err(e) = self.host.step(fi) {
                tracing::error!("host step failed: {e}");
                return false;
            }
            self.audio.sync_with_host(&mut self.host);
            self.video.update(
                &mut self.host,
                &mut self.renderer,
                Some(&mut self.audio),
                FIXED_STEP_MS,
            );
            self.accumulator -= FIXED_STEP_SECS;
            steps += 1;
        }

        if self.host.exit_requested() {
            return false;
        }

        let frame = match self.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface
                    .configure(self.renderer.device(), &self.surface_config);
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
            self.renderer.render_scene(
                &sc,
                &mut vfs,
                &view,
                self.surface_config.width,
                self.surface_config.height,
            );
        }
        frame.present();

        self.frames_rendered += 1;
        if let Some(limit) = self.max_frames {
            if self.frames_rendered >= limit {
                return false;
            }
        }
        true
    }
}

struct SgreAppHandler {
    game_dir: PathBuf,
    save_dir: PathBuf,
    seed: String,
    language: String,
    max_frames: Option<u32>,
    state: Option<InteractiveState>,
    init_err: Option<anyhow::Error>,
}

impl ApplicationHandler for SgreAppHandler {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("STEINS;GATE RE:BOOT (sgre-rs)")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        match event_loop.create_window(attrs) {
            Ok(win) => {
                let win = Arc::new(win);
                match InteractiveState::new(
                    win,
                    &self.game_dir,
                    &self.save_dir,
                    &self.seed,
                    &self.language,
                    self.max_frames,
                ) {
                    Ok(st) => self.state = Some(st),
                    Err(e) => {
                        self.init_err = Some(e);
                        event_loop.exit();
                    }
                }
            }
            Err(e) => {
                self.init_err = Some(anyhow::anyhow!("failed to create window: {e}"));
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(st) = self.state.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => {
                st.video.stop_all(&mut st.renderer, Some(&st.audio));
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                st.resize(new_size.width, new_size.height);
            }
            WindowEvent::Focused(false) => {
                st.input.clear_held();
            }
            WindowEvent::ModifiersChanged(mods) => {
                st.input.set_modifiers(mods.state());
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if st.input.on_key(code, event.state) {
                        st.toggle_fullscreen();
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                st.input.on_cursor_moved(
                    position.x as f32,
                    position.y as f32,
                    st.surface_config.width,
                    st.surface_config.height,
                );
            }
            WindowEvent::MouseInput { state, button, .. } => {
                st.input.on_mouse_button(button, state);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                st.input.on_mouse_wheel(delta);
            }
            WindowEvent::RedrawRequested => {
                if !st.tick_and_render() {
                    st.video.stop_all(&mut st.renderer, Some(&st.audio));
                    event_loop.exit();
                } else {
                    st.window.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(st) = &self.state {
            st.window.request_redraw();
        }
    }
}

/// Launches the interactive windowed desktop runtime.
///
/// # Errors
/// Returns an error if window creation, GPU init, or game boot fails.
pub fn run_interactive(
    game_dir: PathBuf,
    save_dir: PathBuf,
    seed: String,
    language: String,
    max_frames: Option<u32>,
) -> Result<()> {
    let event_loop = EventLoop::new().context("failed to create winit event loop")?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut handler = SgreAppHandler {
        game_dir,
        save_dir,
        seed,
        language,
        max_frames,
        state: None,
        init_err: None,
    };
    event_loop
        .run_app(&mut handler)
        .context("winit event loop failed")?;
    if let Some(err) = handler.init_err {
        return Err(err);
    }
    Ok(())
}
