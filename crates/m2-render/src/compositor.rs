//! Main M2LIB 2D scene compositor and offscreen headless capture renderer.

use std::collections::HashMap;

use m2_host::motion_runtime::{evaluate_emote_draw_list, evaluate_motion_draw_list};
use m2_host::{LayerKind, LayerNode, MotionNode, MovieNode, SceneGraph, TextNode, Vfs};
use m2_motion::{DrawList, DrawPrimitive, MaskOp};

use crate::error::{RenderError, Result};
use crate::pipeline::{
    DynamicMeshBuffers, GpuVertex, PipelineSet, STENCIL_FORMAT, SpritePipelineKind, StencilMode,
    TextureSwizzle,
};
use crate::text::{TextQuadBatchItem, TextRenderer, unpack_argb_opaque_default};
use crate::texture::{DEFAULT_VRAM_BUDGET_BYTES, GpuTextureCache};
use crate::viewport::{VIRTUAL_HEIGHT, VIRTUAL_WIDTH, ViewportRect};

/// Configuration for [`Renderer`].
#[derive(Debug, Copy, Clone)]
pub struct RendererConfig {
    /// Target color texture format (should be non-sRGB such as `Rgba8Unorm` or `Bgra8Unorm` to
    /// match M2LIB D3D11 gamma-space blending).
    pub target_format: wgpu::TextureFormat,
    /// Maximum VRAM budget for the LRU PSB image & motion atlas texture cache in bytes.
    pub vram_budget_bytes: usize,
}

impl Default for RendererConfig {
    fn default() -> Self {
        Self {
            target_format: wgpu::TextureFormat::Rgba8Unorm,
            vram_budget_bytes: DEFAULT_VRAM_BUDGET_BYTES,
        }
    }
}

/// Statistics returned after each rendered frame for profiling/telemetry.
#[derive(Debug, Copy, Clone, Default)]
pub struct FrameStats {
    pub draw_calls: usize,
    pub vertices: usize,
    pub triangles: usize,
    pub vram_used_bytes: usize,
}

/// One queued GPU draw call emitted during scene traversal.
struct DrawBatch {
    pipeline: SpritePipelineKind,
    stencil: StencilMode,
    stencil_ref: u32,
    tex_id: u64,
    bind_group: wgpu::BindGroup,
    clip_rect: Option<[f32; 4]>,
    index_start: u32,
    index_count: u32,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum ChildKind {
    Layer = 0,
    Movie = 1,
    Motion = 2,
    Emote = 3,
    Text = 4,
}

#[derive(Debug, Copy, Clone)]
struct SceneChild {
    /// Root sorting bucket: `Screen` (`0`) renders behind main UI `LayerFolder` (`1`).
    root_bucket: u8,
    /// `SQAffineLayer` depth (`sub_14005a3e0`): larger Z renders further back (drawn first).
    z_sort: f32,
    priority: i32,
    kind: ChildKind,
    id: u64,
}

/// Accumulated 2D world transform, opacity, tint, and clip state while walking `SceneGraph`.
///
/// `Copy` because all fields are compact primitives.
#[derive(Debug, Copy, Clone)]
struct WorldState {
    /// 2x3 row-major affine matrix `[a, b, tx, c, d, ty]`.
    mat: [f32; 6],
    opacity: f32,
    color: [f32; 3],
    clip: Option<[f32; 4]>,
}

impl Default for WorldState {
    fn default() -> Self {
        Self {
            mat: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            opacity: 1.0,
            color: [1.0, 1.0, 1.0],
            clip: None,
        }
    }
}

impl WorldState {
    #[inline]
    fn transform_point(&self, x: f32, y: f32) -> [f32; 2] {
        [
            self.mat[0] * x + self.mat[1] * y + self.mat[2],
            self.mat[3] * x + self.mat[4] * y + self.mat[5],
        ]
    }

    #[inline]
    fn approx_scale(&self) -> [f32; 2] {
        let sx = self.mat[0].hypot(self.mat[3]);
        let sy = self.mat[1].hypot(self.mat[4]);
        [
            if self.mat[0] < 0.0 { -sx } else { sx },
            if self.mat[4] < 0.0 { -sy } else { sy },
        ]
    }
}

struct StencilTarget {
    width: u32,
    height: u32,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[cfg(not(target_arch = "wasm32"))]
struct OffscreenTarget {
    width: u32,
    height: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    staging: wgpu::Buffer,
    padded_bytes_per_row: u32,
}

/// Portable pure-Rust `wgpu` renderer for M2LIB visual novels (PC, WASM, Android).
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: PipelineSet,
    buffers: DynamicMeshBuffers,
    textures: GpuTextureCache,
    text: TextRenderer,
    frame_counter: u64,
    // Reusable per-frame geometry & batch pools (zero steady-state heap allocations).
    vertices: Vec<GpuVertex>,
    indices: Vec<u32>,
    batches: Vec<DrawBatch>,
    motion_draw_list: DrawList,
    text_quads: Vec<TextQuadBatchItem>,
    // Reusable scene tree adjacency map.
    children_map: HashMap<Option<u64>, Vec<SceneChild>>,
    // Cached depth-stencil attachment matching render target size.
    stencil_target: Option<StencilTarget>,
    // Cached offscreen RGBA8 capture target & readback buffer.
    #[cfg(not(target_arch = "wasm32"))]
    offscreen: Option<OffscreenTarget>,
}

impl Renderer {
    /// Creates a [`Renderer`] from an existing `wgpu::Device` and `wgpu::Queue`.
    ///
    /// Inspects `device.features()` to automatically enable zero-copy `BC7` GPU texture uploads
    /// when `Features::TEXTURE_COMPRESSION_BC` is enabled, or transparent software RGBA8 fallback
    /// otherwise.
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, config: RendererConfig) -> Self {
        let supports_bc7 = device
            .features()
            .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
        let pipelines = PipelineSet::new(&device, config.target_format);
        let buffers = DynamicMeshBuffers::new(&device);
        let textures = GpuTextureCache::new(
            &device,
            &queue,
            &pipelines.sprite_bgl,
            &pipelines.sampler_linear,
            supports_bc7,
            config.vram_budget_bytes,
        );
        let text = TextRenderer::new(&device, &pipelines.sprite_bgl, &pipelines.sampler_linear);

        tracing::info!(
            format = ?config.target_format,
            supports_bc7,
            vram_budget_mib = config.vram_budget_bytes / (1024 * 1024),
            "m2-render initialized"
        );

        Self {
            device,
            queue,
            pipelines,
            buffers,
            textures,
            text,
            frame_counter: 0,
            vertices: Vec::with_capacity(4096),
            indices: Vec::with_capacity(12288),
            batches: Vec::with_capacity(256),
            motion_draw_list: DrawList::with_capacity(4096, 12288, 256),
            text_quads: Vec::with_capacity(512),
            children_map: HashMap::with_capacity(128),
            stencil_target: None,
            #[cfg(not(target_arch = "wasm32"))]
            offscreen: None,
        }
    }

    /// Creates a headless offscreen [`Renderer`] using `wgpu` without creating any OS window.
    ///
    /// Suitable for automated visual verification, CI rendering, and thumbnail generation.
    ///
    /// # Errors
    /// Returns an error if no compatible GPU/software adapter or logical device can be created.
    pub async fn new_headless(vram_budget_bytes: usize) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .or(instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                })
                .await)
            .ok_or(RenderError::NoAdapter)?;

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
                    label: Some("m2_render_headless_device"),
                    required_features: features,
                    required_limits: wgpu::Limits::downlevel_webgl2_defaults()
                        .using_resolution(adapter.limits()),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await?;

        Ok(Self::new(
            device,
            queue,
            RendererConfig {
                target_format: wgpu::TextureFormat::Rgba8Unorm,
                vram_budget_bytes,
            },
        ))
    }

    /// Returns whether zero-copy hardware `BC7` uploads are active on this device.
    #[inline]
    pub const fn supports_bc7(&self) -> bool {
        self.textures.supports_bc7()
    }

    /// Returns the shared `wgpu::Device`.
    #[inline]
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Returns the shared `wgpu::Queue`.
    #[inline]
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Returns the current estimated VRAM bytes used by cached PSB/motion textures.
    #[inline]
    pub const fn vram_used_bytes(&self) -> usize {
        self.textures.vram_used_bytes()
    }

    /// Uploads a YUV420p video frame (3 `R8Unorm` planes decoded in WGSL) for `movie_id`.
    ///
    /// # Errors
    /// Returns [`RenderError::InvalidDimensions`] if dimensions are zero, odd, or planes are too short.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_movie_yuv420(
        &mut self,
        movie_id: u64,
        movie_path: Option<&str>,
        width: u32,
        height: u32,
        y_plane: &[u8],
        u_plane: &[u8],
        v_plane: &[u8],
    ) -> Result<()> {
        self.textures.upload_movie_yuv420(
            movie_id,
            movie_path,
            width,
            height,
            y_plane,
            u_plane,
            v_plane,
            &self.device,
            &self.queue,
            &self.pipelines.video_bgl,
            &self.pipelines.sampler_linear,
        )
    }

    /// Uploads a native 2-plane NV12 video frame (`R8Unorm` Y + `Rg8Unorm` interleaved UV decoded
    /// in WGSL) for `movie_id`, avoiding CPU UV deinterleaving on Android MediaCodec hardware paths.
    ///
    /// # Errors
    /// Returns [`RenderError::InvalidDimensions`] if dimensions are zero, odd, or planes are too short.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_movie_nv12(
        &mut self,
        movie_id: u64,
        movie_path: Option<&str>,
        width: u32,
        height: u32,
        y_plane: &[u8],
        uv_plane: &[u8],
    ) -> Result<()> {
        self.textures.upload_movie_nv12(
            movie_id,
            movie_path,
            width,
            height,
            y_plane,
            uv_plane,
            &self.device,
            &self.queue,
            &self.pipelines.video_nv12_bgl,
            &self.pipelines.sampler_linear,
        )
    }

    /// Uploads an RGBA8 video frame for `movie_id` (fallback path for decoders outputting RGBA8).
    ///
    /// # Errors
    /// Returns [`RenderError::InvalidDimensions`] if dimensions or buffer length are invalid.
    pub fn upload_movie_rgba8(
        &mut self,
        movie_id: u64,
        movie_path: Option<&str>,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<()> {
        self.textures.upload_movie_rgba8(
            movie_id,
            movie_path,
            width,
            height,
            rgba,
            &self.device,
            &self.queue,
            &self.pipelines.sprite_bgl,
            &self.pipelines.sampler_linear,
        )
    }

    /// Releases GPU textures owned by a finished/stopped movie.
    pub fn remove_movie(&mut self, movie_id: u64) {
        self.textures.remove_movie(movie_id);
    }

    /// Preloads a motion/E-mote PSB's texture atlases directly from raw bytes under `key`.
    ///
    /// # Errors
    /// Propagates PSB parsing or texture upload failures.
    pub fn preload_motion_bytes(&mut self, key: &str, psb_bytes: &[u8]) -> Result<()> {
        let frame = self.frame_counter;
        self.textures.load_motion_atlases_from_bytes(
            key,
            psb_bytes,
            &self.device,
            &self.queue,
            &self.pipelines.sprite_bgl,
            &self.pipelines.sampler_linear,
            frame,
        )
    }

    /// Composites the entire `scene` onto `target_view` (`surface_w x surface_h`), preserving the
    /// virtual aspect ratio (typically `1920x1080`) with black letterbox/pillarbox bars.
    pub fn render_scene(
        &mut self,
        scene: &SceneGraph,
        vfs: &mut Vfs,
        target_view: &wgpu::TextureView,
        surface_w: u32,
        surface_h: u32,
    ) -> FrameStats {
        let surface_w = surface_w.max(1);
        let surface_h = surface_h.max(1);
        let virtual_w = if scene.width > 0 {
            scene.width as f32
        } else {
            VIRTUAL_WIDTH
        };
        let virtual_h = if scene.height > 0 {
            scene.height as f32
        } else {
            VIRTUAL_HEIGHT
        };

        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();

        self.build_scene_batches(scene, vfs, virtual_w, virtual_h);
        self.submit_batches(target_view, surface_w, surface_h, virtual_w, virtual_h)
    }

    /// Renders `scene` into an internal offscreen `width x height` `Rgba8Unorm` texture and reads
    /// back tightly packed RGBA8 pixels (`width * height * 4` bytes) with zero OS window creation.
    ///
    /// # Errors
    /// Returns an error if dimensions are zero or GPU buffer readback fails.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_scene_to_rgba8(
        &mut self,
        scene: &SceneGraph,
        vfs: &mut Vfs,
        width: u32,
        height: u32,
        out_rgba: &mut Vec<u8>,
    ) -> Result<FrameStats> {
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions(
                "offscreen capture dimensions must be non-zero",
            ));
        }
        let virtual_w = if scene.width > 0 {
            scene.width as f32
        } else {
            VIRTUAL_WIDTH
        };
        let virtual_h = if scene.height > 0 {
            scene.height as f32
        } else {
            VIRTUAL_HEIGHT
        };

        self.ensure_offscreen_target(width, height);
        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();
        self.build_scene_batches(scene, vfs, virtual_w, virtual_h);

        self.submit_and_readback_offscreen(width, height, virtual_w, virtual_h, out_rgba)
    }

    /// Renders `scene` into the offscreen GPU render target and waits for GPU completion WITHOUT
    /// copying pixels back to CPU memory (useful for measuring true live interactive GPU frame
    /// time / FPS without synchronous PCIe readback overhead).
    ///
    /// # Errors
    /// Returns an error if `width` or `height` is zero.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn render_scene_offscreen_gpu(
        &mut self,
        scene: &SceneGraph,
        vfs: &mut Vfs,
        width: u32,
        height: u32,
    ) -> Result<FrameStats> {
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions(
                "offscreen dimensions must be non-zero",
            ));
        }
        let virtual_w = if scene.width > 0 {
            scene.width as f32
        } else {
            VIRTUAL_WIDTH
        };
        let virtual_h = if scene.height > 0 {
            scene.height as f32
        } else {
            VIRTUAL_HEIGHT
        };

        self.ensure_offscreen_target(width, height);
        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();
        self.build_scene_batches(scene, vfs, virtual_w, virtual_h);

        self.submit_offscreen_gpu_only(width, height, virtual_w, virtual_h)
    }

    /// Renders a pre-evaluated [`DrawList`] (for example a standalone E-mote rig with custom
    /// Velvety physics) over an optional PSB background image to an offscreen RGBA8 buffer.
    ///
    /// # Errors
    /// Returns an error if dimensions are zero or GPU readback fails.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn render_draw_list_to_rgba8(
        &mut self,
        atlas_key: &str,
        draw_list: &DrawList,
        background_image_path: Option<&str>,
        vfs: &mut Vfs,
        width: u32,
        height: u32,
        out_rgba: &mut Vec<u8>,
    ) -> Result<FrameStats> {
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions(
                "offscreen capture dimensions must be non-zero",
            ));
        }
        self.ensure_offscreen_target(width, height);
        self.build_draw_list_batches(
            atlas_key,
            draw_list,
            background_image_path,
            vfs,
            width,
            height,
        );
        self.submit_and_readback_offscreen(width, height, width as f32, height as f32, out_rgba)
    }

    /// Renders a pre-evaluated [`DrawList`] over an optional PSB background image to the offscreen
    /// GPU render target and waits for GPU completion WITHOUT CPU readback.
    ///
    /// # Errors
    /// Returns an error if dimensions are zero.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub fn render_draw_list_offscreen_gpu(
        &mut self,
        atlas_key: &str,
        draw_list: &DrawList,
        background_image_path: Option<&str>,
        vfs: &mut Vfs,
        width: u32,
        height: u32,
    ) -> Result<FrameStats> {
        if width == 0 || height == 0 {
            return Err(RenderError::InvalidDimensions(
                "offscreen dimensions must be non-zero",
            ));
        }
        self.ensure_offscreen_target(width, height);
        self.build_draw_list_batches(
            atlas_key,
            draw_list,
            background_image_path,
            vfs,
            width,
            height,
        );
        self.submit_offscreen_gpu_only(width, height, width as f32, height as f32)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn build_draw_list_batches(
        &mut self,
        atlas_key: &str,
        draw_list: &DrawList,
        background_image_path: Option<&str>,
        vfs: &mut Vfs,
        width: u32,
        height: u32,
    ) {
        self.frame_counter = self.frame_counter.wrapping_add(1);
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();

        let world = WorldState::default();
        if let Some(bg_path) = background_image_path {
            let frame = self.frame_counter;
            let bg_dims = self
                .textures
                .get_or_load_psb_image(
                    bg_path,
                    vfs,
                    &self.device,
                    &self.queue,
                    &self.pipelines.sprite_bgl,
                    &self.pipelines.sampler_linear,
                    frame,
                )
                .map(|img| (img.width as f32, img.height as f32));
            let (bg_scale, bg_tx, bg_ty) = match bg_dims {
                Some((bw, bh)) if bw > 0.0 && bh > 0.0 => {
                    let s = ((width as f32) / bw).max((height as f32) / bh);
                    (
                        s,
                        ((width as f32) - bw * s) * 0.5,
                        ((height as f32) - bh * s) * 0.5,
                    )
                }
                _ => (1.0, 0.0, 0.0),
            };
            let bg_world = WorldState {
                mat: [bg_scale, 0.0, bg_tx, 0.0, bg_scale, bg_ty],
                ..world
            };
            let fake_layer = LayerNode {
                id: 0,
                kind: LayerKind::Picture,
                owner_id: None,
                priority: 0,
                visible: true,
                x: 0.0,
                y: 0.0,
                origin_x: 0.0,
                origin_y: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                z_pos: 0.0,
                offset_z: 0.0,
                origin_z: 0.0,
                link_layer_id: None,
                width: width as f32,
                height: height as f32,
                scale_x: 1.0,
                scale_y: 1.0,
                angle_deg: 0.0,
                opacity: 1.0,
                color: 0xFFFF_FFFF,
                blend_mode: 0,
                smoothing: true,
                clip_rect: None,
                base_clip_rect: None,
                src_rect: None,
                fill_color: None,
                resource_path: Some(bg_path.to_owned()),
                movie_id: None,
            };
            self.emit_picture_layer(&fake_layer, bg_world, vfs);
        }

        let mut stencil_gen = 0u32;
        self.emit_draw_list_commands(
            atlas_key,
            draw_list,
            world,
            1.0,
            [1.0, 1.0, 1.0],
            &mut stencil_gen,
            vfs,
        );
    }

    fn build_scene_batches(
        &mut self,
        scene: &SceneGraph,
        vfs: &mut Vfs,
        virtual_w: f32,
        virtual_h: f32,
    ) {
        // Clear inner vecs while keeping allocated capacities in `children_map`.
        for list in self.children_map.values_mut() {
            list.clear();
        }

        let resolve_parent = |owner: Option<u64>| -> Option<u64> {
            owner.filter(|pid| scene.layers.contains_key(pid))
        };

        for l in scene.layers.values() {
            let p = resolve_parent(l.owner_id);
            let root_bucket = if p.is_none() && l.kind == LayerKind::Screen {
                0
            } else {
                1
            };
            let z_sort = if l.kind == LayerKind::AffineLayer {
                scene.layer_sort_z(l.id)
            } else {
                0.0
            };
            self.children_map.entry(p).or_default().push(SceneChild {
                root_bucket,
                z_sort,
                priority: l.priority,
                kind: ChildKind::Layer,
                id: l.id,
            });
        }
        for mv in scene.movies.values() {
            let p = resolve_parent(mv.layer_id.or(mv.owner_id));
            self.children_map.entry(p).or_default().push(SceneChild {
                root_bucket: 1,
                z_sort: 0.0,
                priority: mv.priority,
                kind: ChildKind::Movie,
                id: mv.id,
            });
        }
        for m in scene.motions.values() {
            let p = resolve_parent(m.layer_id.or(m.owner_id));
            self.children_map.entry(p).or_default().push(SceneChild {
                root_bucket: 1,
                z_sort: 0.0,
                priority: m.priority,
                kind: ChildKind::Motion,
                id: m.id,
            });
        }
        for e in scene.emotes.values() {
            let p = resolve_parent(e.layer_id.or(e.owner_id));
            self.children_map.entry(p).or_default().push(SceneChild {
                root_bucket: 1,
                z_sort: 0.0,
                priority: e.priority,
                kind: ChildKind::Emote,
                id: e.id,
            });
        }
        for t in scene.text_nodes.values() {
            let p = resolve_parent(t.layer_id.or(t.owner_id));
            self.children_map.entry(p).or_default().push(SceneChild {
                root_bucket: 1,
                z_sort: 0.0,
                priority: t.priority,
                kind: ChildKind::Text,
                id: t.id,
            });
        }

        // Verified `sub_14005a3e0`: `AffineLayer` siblings sort by descending `z_sort` (larger Z
        // is further back and drawn earlier), then ascending `priority`/`order`.
        for list in self.children_map.values_mut() {
            list.sort_unstable_by(|a, b| {
                a.root_bucket
                    .cmp(&b.root_bucket)
                    .then_with(|| b.z_sort.total_cmp(&a.z_sort))
                    .then_with(|| a.priority.cmp(&b.priority))
                    .then_with(|| a.kind.cmp(&b.kind))
                    .then_with(|| a.id.cmp(&b.id))
            });
        }

        // Verified `sub_1404c62f0` / `MVirtualScreenDriver::slot_4` (`0x1404fb4b0`):
        // M2LIB's orthographic projection is centered at `(0, 0)` spanning `[-w/2, +w/2] x [-h/2, +h/2]`.
        let root_world = WorldState {
            mat: [1.0, 0.0, virtual_w * 0.5, 0.0, 1.0, virtual_h * 0.5],
            opacity: 1.0,
            color: [1.0, 1.0, 1.0],
            clip: None,
        };
        let mut stencil_gen = 0u32;
        self.walk_children(None, root_world, scene, vfs, &mut stencil_gen, 0);
    }

    fn walk_children(
        &mut self,
        parent_id: Option<u64>,
        world: WorldState,
        scene: &SceneGraph,
        vfs: &mut Vfs,
        stencil_gen: &mut u32,
        depth: u8,
    ) {
        if depth >= 32 {
            return;
        }
        // Snapshot the small child slice for this parent so recursive calls can borrow `self` cleanly.
        let children: Vec<SceneChild> = match self.children_map.get(&parent_id) {
            Some(list) if !list.is_empty() => list.clone(),
            _ => return,
        };

        for child in children {
            match child.kind {
                ChildKind::Layer => {
                    let Some(layer) = scene.layers.get(&child.id) else {
                        continue;
                    };
                    if !layer.visible || layer.opacity <= 0.0 {
                        continue;
                    }
                    let child_world = compose_layer_world(world, layer);
                    if child_world.opacity <= 0.0 {
                        continue;
                    }

                    match layer.kind {
                        LayerKind::Screen => {
                            if let Some(bg) = layer.fill_color {
                                let rgba = unpack_m2_rgba(bg, child_world.opacity);
                                if rgba[3] > 0.0 {
                                    self.emit_solid_quad(
                                        child_world,
                                        -layer.width * 0.5,
                                        -layer.height * 0.5,
                                        layer.width,
                                        layer.height,
                                        rgba,
                                        SpritePipelineKind::Normal,
                                        0,
                                    );
                                }
                            }
                        }
                        LayerKind::FillRect => {
                            // Verified `MFillRect::slot_4` (`0x14004e3b0`): color is `0xRR_GG_BB_AA`,
                            // and `color == 0` skips drawing.
                            let c = layer.fill_color.unwrap_or(0);
                            if c != 0 {
                                let mut rgba = unpack_m2_rgba(c, child_world.opacity);
                                rgba[0] *= child_world.color[0];
                                rgba[1] *= child_world.color[1];
                                rgba[2] *= child_world.color[2];
                                let (pk, premul) =
                                    SpritePipelineKind::from_layer_blend(layer.blend_mode);
                                self.emit_solid_quad(
                                    child_world,
                                    layer.x,
                                    layer.y,
                                    layer.width,
                                    layer.height,
                                    rgba,
                                    pk,
                                    premul,
                                );
                            }
                        }
                        LayerKind::LayerRawTex | LayerKind::RawTex => {
                            if let Some(mid) = layer.movie_id {
                                if let Some(mv) = scene.movies.get(&mid) {
                                    self.emit_raw_tex_movie(layer, mv, child_world);
                                }
                            }
                        }
                        LayerKind::Picture | LayerKind::LayerPicture | LayerKind::LayerRaster => {
                            self.emit_picture_layer(layer, child_world, vfs);
                        }
                        _ => {}
                    }

                    self.walk_children(
                        Some(layer.id),
                        child_world,
                        scene,
                        vfs,
                        stencil_gen,
                        depth + 1,
                    );
                }
                ChildKind::Movie => {
                    let Some(mv) = scene.movies.get(&child.id) else {
                        continue;
                    };
                    self.emit_movie_node(mv, world);
                }
                ChildKind::Motion => {
                    let Some(m) = scene.motions.get(&child.id) else {
                        continue;
                    };
                    self.emit_motion_node(m, world, vfs, stencil_gen);
                }
                ChildKind::Emote => {
                    let Some(e) = scene.emotes.get(&child.id) else {
                        continue;
                    };
                    self.emit_emote_node(e, world, vfs, stencil_gen);
                }
                ChildKind::Text => {
                    let Some(t) = scene.text_nodes.get(&child.id) else {
                        continue;
                    };
                    self.emit_text_node(t, world, scene, vfs);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_solid_quad(
        &mut self,
        world: WorldState,
        x0: f32,
        y0: f32,
        w: f32,
        h: f32,
        rgba: [f32; 4],
        pipeline: SpritePipelineKind,
        premul: u32,
    ) {
        if w <= 0.0 || h <= 0.0 || rgba[3] <= 0.0 {
            return;
        }
        let p0 = world.transform_point(x0, y0);
        let p1 = world.transform_point(x0 + w, y0);
        let p2 = world.transform_point(x0 + w, y0 + h);
        let p3 = world.transform_point(x0, y0 + h);
        let flags = [TextureSwizzle::Rgba as u32, premul];
        let add = [0.0; 4];
        let verts = [
            GpuVertex {
                pos: p0,
                uv: [0.0, 0.0],
                color_mul: rgba,
                color_add: add,
                flags,
            },
            GpuVertex {
                pos: p1,
                uv: [1.0, 0.0],
                color_mul: rgba,
                color_add: add,
                flags,
            },
            GpuVertex {
                pos: p2,
                uv: [1.0, 1.0],
                color_mul: rgba,
                color_add: add,
                flags,
            },
            GpuVertex {
                pos: p3,
                uv: [0.0, 1.0],
                color_mul: rgba,
                color_add: add,
                flags,
            },
        ];
        let tex_id = self.textures.white_tex.id;
        let bg = self.textures.white_tex.bind_group.clone();
        self.push_quad_batch(
            pipeline,
            StencilMode::Always,
            0,
            tex_id,
            bg,
            world.clip,
            verts,
        );
    }

    fn emit_picture_layer(&mut self, layer: &LayerNode, world: WorldState, vfs: &mut Vfs) {
        let Some(ref res_path) = layer.resource_path else {
            return;
        };
        if res_path.is_empty() {
            return;
        }
        let frame = self.frame_counter;
        let Some(img) = self.textures.get_or_load_psb_image(
            res_path,
            vfs,
            &self.device,
            &self.queue,
            &self.pipelines.sprite_bgl,
            &self.pipelines.sampler_linear,
            frame,
        ) else {
            return;
        };

        let img_w = img.width as f32;
        let img_h = img.height as f32;
        let img_ox = img.origin_x as f32;
        let img_oy = img.origin_y as f32;

        struct TileSnapshot {
            left: i32,
            top: i32,
            width: u32,
            height: u32,
            tex_w: u32,
            tex_h: u32,
            tex_id: u64,
            swizzle: TextureSwizzle,
            bg: wgpu::BindGroup,
        }
        // Collect lightweight tile descriptors so we release the immutable borrow on `self.textures`.
        let tiles: Vec<TileSnapshot> = img
            .tiles
            .iter()
            .map(|t| TileSnapshot {
                left: t.left,
                top: t.top,
                width: t.width,
                height: t.height,
                tex_w: t.texture.width,
                tex_h: t.texture.height,
                tex_id: t.texture.id,
                swizzle: t.texture.swizzle,
                bg: t.texture.bind_group.clone(),
            })
            .collect();

        let (pipeline, premul) = SpritePipelineKind::from_layer_blend(layer.blend_mode);
        let mut rgba = unpack_argb_opaque_default(layer.color, world.opacity);
        rgba[0] *= world.color[0];
        rgba[1] *= world.color[1];
        rgba[2] *= world.color[2];
        if rgba[3] <= 0.0 {
            return;
        }

        let [src_l, src_t, src_w, src_h] = match layer.src_rect {
            Some([l, t, w, h]) if w > 0.0 && h > 0.0 => [l, t, w, h],
            _ => [0.0, 0.0, img_w, img_h],
        };
        let src_r = (src_l + src_w).min(img_w);
        let src_b = (src_t + src_h).min(img_h);

        for t in tiles {
            let tl = t.left as f32;
            let tt = t.top as f32;
            let tr = tl + (t.width as f32);
            let tb = tt + (t.height as f32);

            let il = tl.max(src_l);
            let it = tt.max(src_t);
            let ir = tr.min(src_r);
            let ib = tb.min(src_b);
            if il >= ir || it >= ib {
                continue;
            }

            let inv_tw = 1.0 / (t.tex_w.max(1) as f32);
            let inv_th = 1.0 / (t.tex_h.max(1) as f32);
            let u0 = ((il - tl) * inv_tw).clamp(0.0, 1.0);
            let v0 = ((it - tt) * inv_th).clamp(0.0, 1.0);
            let u1 = ((ir - tl) * inv_tw).clamp(0.0, 1.0);
            let v1 = ((ib - tt) * inv_th).clamp(0.0, 1.0);

            let x0 = layer.x + (il - src_l) - img_ox;
            let y0 = layer.y + (it - src_t) - img_oy;
            let x1 = layer.x + (ir - src_l) - img_ox;
            let y1 = layer.y + (ib - src_t) - img_oy;

            let p0 = world.transform_point(x0, y0);
            let p1 = world.transform_point(x1, y0);
            let p2 = world.transform_point(x1, y1);
            let p3 = world.transform_point(x0, y1);

            let flags = [t.swizzle as u32, premul];
            let add = [0.0; 4];
            let verts = [
                GpuVertex {
                    pos: p0,
                    uv: [u0, v0],
                    color_mul: rgba,
                    color_add: add,
                    flags,
                },
                GpuVertex {
                    pos: p1,
                    uv: [u1, v0],
                    color_mul: rgba,
                    color_add: add,
                    flags,
                },
                GpuVertex {
                    pos: p2,
                    uv: [u1, v1],
                    color_mul: rgba,
                    color_add: add,
                    flags,
                },
                GpuVertex {
                    pos: p3,
                    uv: [u0, v1],
                    color_mul: rgba,
                    color_add: add,
                    flags,
                },
            ];
            self.push_quad_batch(
                pipeline,
                StencilMode::Always,
                0,
                t.tex_id,
                t.bg,
                world.clip,
                verts,
            );
        }
    }

    fn emit_raw_tex_movie(&mut self, layer: &LayerNode, mv: &MovieNode, world: WorldState) {
        if world.opacity <= 0.0 {
            return;
        }
        let Some(tex) = self.textures.movie_texture(mv.id, &mv.path) else {
            return;
        };
        let pipeline = tex.pipeline_kind();
        let tex_id = tex.id();
        let bg = tex.bind_group();
        let (tw, th) = tex.dimensions();
        let w = if layer.width > 0.0 {
            layer.width
        } else {
            tw as f32
        };
        let h = if layer.height > 0.0 {
            layer.height
        } else {
            th as f32
        };

        let p0 = world.transform_point(layer.x, layer.y);
        let p1 = world.transform_point(layer.x + w, layer.y);
        let p2 = world.transform_point(layer.x + w, layer.y + h);
        let p3 = world.transform_point(layer.x, layer.y + h);
        let rgba = [
            world.color[0],
            world.color[1],
            world.color[2],
            world.opacity,
        ];
        let flags = [TextureSwizzle::Rgba as u32, 0];
        let add = [0.0; 4];
        let verts = [
            GpuVertex {
                pos: p0,
                uv: [0.0, 0.0],
                color_mul: rgba,
                color_add: add,
                flags,
            },
            GpuVertex {
                pos: p1,
                uv: [1.0, 0.0],
                color_mul: rgba,
                color_add: add,
                flags,
            },
            GpuVertex {
                pos: p2,
                uv: [1.0, 1.0],
                color_mul: rgba,
                color_add: add,
                flags,
            },
            GpuVertex {
                pos: p3,
                uv: [0.0, 1.0],
                color_mul: rgba,
                color_add: add,
                flags,
            },
        ];
        self.push_quad_batch(
            pipeline,
            StencilMode::Always,
            0,
            tex_id,
            bg,
            world.clip,
            verts,
        );
    }

    fn emit_movie_node(&mut self, mv: &MovieNode, world: WorldState) {
        // Offscreen `MovieDecoder` instances (`owner_id.is_none()` or bound via `drawTo`) do not
        // draw directly onto the screen; their frames render through the target `LayerRawTex`.
        if mv.drawn_to_layer
            || mv.owner_id.is_none()
            || !mv.visible
            || mv.opacity <= 0.0
            || (!mv.playing && mv.elapsed_ms <= 0.0)
        {
            return;
        }
        let Some(tex) = self.textures.movie_texture(mv.id, &mv.path) else {
            return;
        };
        let pipeline = tex.pipeline_kind();
        let tex_id = tex.id();
        let bg = tex.bind_group();
        let (tw, th) = tex.dimensions();
        let w = if mv.width > 0 {
            mv.width as f32
        } else {
            tw as f32
        };
        let h = if mv.height > 0 {
            mv.height as f32
        } else {
            th as f32
        };

        let local_mat = affine_2d(-mv.x, -mv.y, 0.0, 0.0, mv.scale_x, mv.scale_y, mv.rot);
        let mv_world = WorldState {
            mat: mul_2x3(world.mat, local_mat),
            opacity: (world.opacity * normalize_opacity(mv.opacity)).clamp(0.0, 1.0),
            color: world.color,
            clip: world.clip,
        };
        if mv_world.opacity <= 0.0 {
            return;
        }

        let p0 = mv_world.transform_point(0.0, 0.0);
        let p1 = mv_world.transform_point(w, 0.0);
        let p2 = mv_world.transform_point(w, h);
        let p3 = mv_world.transform_point(0.0, h);
        let rgba = [
            mv_world.color[0],
            mv_world.color[1],
            mv_world.color[2],
            mv_world.opacity,
        ];
        let flags = [TextureSwizzle::Rgba as u32, 0];
        let add = [0.0; 4];
        let verts = [
            GpuVertex {
                pos: p0,
                uv: [0.0, 0.0],
                color_mul: rgba,
                color_add: add,
                flags,
            },
            GpuVertex {
                pos: p1,
                uv: [1.0, 0.0],
                color_mul: rgba,
                color_add: add,
                flags,
            },
            GpuVertex {
                pos: p2,
                uv: [1.0, 1.0],
                color_mul: rgba,
                color_add: add,
                flags,
            },
            GpuVertex {
                pos: p3,
                uv: [0.0, 1.0],
                color_mul: rgba,
                color_add: add,
                flags,
            },
        ];
        self.push_quad_batch(
            pipeline,
            StencilMode::Always,
            0,
            tex_id,
            bg,
            mv_world.clip,
            verts,
        );
    }

    fn emit_motion_node(
        &mut self,
        node: &MotionNode,
        world: WorldState,
        vfs: &mut Vfs,
        stencil_gen: &mut u32,
    ) {
        // Nested child proxies created by `MotionLayerGetter::getMotion()` are already evaluated
        // inside their parent `MotionNode`'s nested `LayerType::Motion` hierarchy.
        if node.parent_motion_id.is_some()
            || !node.visible
            || node.opacity <= 0.0
            || node.resource_path.is_empty()
        {
            return;
        }
        let mut draw_list = std::mem::take(&mut self.motion_draw_list);
        let evaluated = evaluate_motion_draw_list(node, [0.0, 0.0], &mut draw_list);
        if evaluated && !draw_list.is_empty() {
            let eff_opa = (world.opacity * normalize_opacity(node.opacity)).clamp(0.0, 1.0);
            if eff_opa > 0.0 {
                self.emit_draw_list_commands(
                    &node.resource_path,
                    &draw_list,
                    world,
                    eff_opa,
                    world.color,
                    stencil_gen,
                    vfs,
                );
            }
        }
        self.motion_draw_list = draw_list;
    }

    fn emit_emote_node(
        &mut self,
        node: &m2_host::EmoteNode,
        world: WorldState,
        vfs: &mut Vfs,
        stencil_gen: &mut u32,
    ) {
        if !node.visible || node.opacity <= 0.0 || node.resource_path.is_empty() {
            return;
        }
        let mut draw_list = std::mem::take(&mut self.motion_draw_list);
        let evaluated = evaluate_emote_draw_list(node, [0.0, 0.0], &mut draw_list);
        if evaluated && !draw_list.is_empty() {
            let em_tint = unpack_argb_opaque_default(node.color, normalize_opacity(node.opacity));
            let eff_opa = (world.opacity * em_tint[3]).clamp(0.0, 1.0);
            let tint = [
                world.color[0] * em_tint[0],
                world.color[1] * em_tint[1],
                world.color[2] * em_tint[2],
            ];
            if eff_opa > 0.0 {
                self.emit_draw_list_commands(
                    &node.resource_path,
                    &draw_list,
                    world,
                    eff_opa,
                    tint,
                    stencil_gen,
                    vfs,
                );
            }
        }
        self.motion_draw_list = draw_list;
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_draw_list_commands(
        &mut self,
        resource_path: &str,
        draw_list: &DrawList,
        world: WorldState,
        eff_opacity: f32,
        tint_rgb: [f32; 3],
        stencil_gen: &mut u32,
        vfs: &mut Vfs,
    ) {
        let frame = self.frame_counter;
        let Some(cached) = self.textures.get_or_load_motion_atlases(
            resource_path,
            vfs,
            &self.device,
            &self.queue,
            &self.pipelines.sprite_bgl,
            &self.pipelines.sampler_linear,
            frame,
        ) else {
            return;
        };

        // Snapshot small atlas table (typically 1-8 entries) to release borrow on `self.textures`.
        let atlas_refs: Vec<(u64, TextureSwizzle, wgpu::BindGroup)> = cached
            .atlases
            .iter()
            .map(|a| (a.id, a.swizzle, a.bind_group.clone()))
            .collect();

        #[derive(Copy, Clone, PartialEq, Eq)]
        enum StencilScope {
            WriteMaskOnly,
            WriteColorAndMask,
            TestMask,
        }
        const MAX_STENCIL_DEPTH: usize = 16;
        let mut stencil_stack = [(StencilScope::WriteMaskOnly, 0u32); MAX_STENCIL_DEPTH];
        let mut stencil_depth = 0usize;

        let src_verts = draw_list.vertices();
        let src_indices = draw_list.indices();

        for cmd in draw_list.commands() {
            if cmd.primitive == DrawPrimitive::StateOnly {
                match cmd.mask_op {
                    MaskOp::PushMask => {
                        *stencil_gen = (*stencil_gen).saturating_add(1).min(255);
                        if stencil_depth < MAX_STENCIL_DEPTH {
                            stencil_stack[stencil_depth] =
                                (StencilScope::WriteMaskOnly, *stencil_gen);
                            stencil_depth += 1;
                        }
                    }
                    MaskOp::PushColorMask => {
                        *stencil_gen = (*stencil_gen).saturating_add(1).min(255);
                        if stencil_depth < MAX_STENCIL_DEPTH {
                            stencil_stack[stencil_depth] =
                                (StencilScope::WriteColorAndMask, *stencil_gen);
                            stencil_depth += 1;
                        }
                    }
                    MaskOp::UseMask => {
                        if stencil_depth > 0 {
                            stencil_stack[stencil_depth - 1].0 = StencilScope::TestMask;
                        }
                    }
                    MaskOp::PopMask => {
                        stencil_depth = stencil_depth.saturating_sub(1);
                    }
                    MaskOp::None => {}
                }
                continue;
            }
            if cmd.index_count == 0 {
                continue;
            }
            let Some((tex_id, swizzle, bg)) = atlas_refs.get(cmd.atlas_index) else {
                continue;
            };

            let (pipeline, premul, stencil_mode, sref) = match cmd.mask_op {
                MaskOp::PushMask => {
                    *stencil_gen = (*stencil_gen).saturating_add(1).min(255);
                    if stencil_depth < MAX_STENCIL_DEPTH {
                        stencil_stack[stencil_depth] = (StencilScope::WriteMaskOnly, *stencil_gen);
                        stencil_depth += 1;
                    }
                    (
                        SpritePipelineKind::MaskWrite,
                        0,
                        StencilMode::WriteReplace,
                        *stencil_gen,
                    )
                }
                MaskOp::PushColorMask => {
                    *stencil_gen = (*stencil_gen).saturating_add(1).min(255);
                    if stencil_depth < MAX_STENCIL_DEPTH {
                        stencil_stack[stencil_depth] =
                            (StencilScope::WriteColorAndMask, *stencil_gen);
                        stencil_depth += 1;
                    }
                    let (pk, pm) = SpritePipelineKind::from_blend(cmd.blend);
                    (pk, pm, StencilMode::WriteReplace, *stencil_gen)
                }
                MaskOp::UseMask => {
                    let (pk, pm) = SpritePipelineKind::from_blend(cmd.blend);
                    if stencil_depth > 0 {
                        stencil_stack[stencil_depth - 1].0 = StencilScope::TestMask;
                        (
                            pk,
                            pm,
                            StencilMode::TestMask,
                            stencil_stack[stencil_depth - 1].1,
                        )
                    } else {
                        (pk, pm, StencilMode::Always, 0)
                    }
                }
                MaskOp::None | MaskOp::PopMask => {
                    if stencil_depth > 0 {
                        let (scope, ref_val) = stencil_stack[stencil_depth - 1];
                        match scope {
                            StencilScope::WriteMaskOnly => (
                                SpritePipelineKind::MaskWrite,
                                0,
                                StencilMode::WriteReplace,
                                ref_val,
                            ),
                            StencilScope::WriteColorAndMask => {
                                let (pk, pm) = SpritePipelineKind::from_blend(cmd.blend);
                                (pk, pm, StencilMode::WriteReplace, ref_val)
                            }
                            StencilScope::TestMask => {
                                let (pk, pm) = SpritePipelineKind::from_blend(cmd.blend);
                                (pk, pm, StencilMode::TestMask, ref_val)
                            }
                        }
                    } else {
                        let (pk, pm) = SpritePipelineKind::from_blend(cmd.blend);
                        (pk, pm, StencilMode::Always, 0)
                    }
                }
            };

            let cmd_clip = cmd.clip_rect.map(|r| {
                let p0 = world.transform_point(r.left, r.top);
                let p1 = world.transform_point(r.right, r.bottom);
                let l = p0[0].min(p1[0]);
                let t = p0[1].min(p1[1]);
                [
                    l,
                    t,
                    (p0[0].max(p1[0]) - l).max(0.0),
                    (p0[1].max(p1[1]) - t).max(0.0),
                ]
            });
            let eff_clip = intersect_opt_rects(world.clip, cmd_clip);

            let v_start_src = cmd.vertex_start as usize;
            let v_end_src = v_start_src + (cmd.vertex_count as usize);
            let i_start_src = cmd.index_start as usize;
            let i_end_src = i_start_src + (cmd.index_count as usize);
            if v_end_src > src_verts.len() || i_end_src > src_indices.len() {
                continue;
            }

            let dst_v_base = self.vertices.len() as u32;
            let dst_i_start = self.indices.len() as u32;
            let flags = [*swizzle as u32, premul];
            let (wipe_scale, color_add) = match (pipeline, cmd.mask_wipe) {
                (SpritePipelineKind::MaskWrite, Some([scale, offset])) => (
                    Some(scale),
                    [cmd.color_add[0], cmd.color_add[1], cmd.color_add[2], offset],
                ),
                _ => (None, cmd.color_add),
            };

            self.vertices.reserve(cmd.vertex_count as usize);
            for v in &src_verts[v_start_src..v_end_src] {
                let pos = world.transform_point(v.pos[0], v.pos[1]);
                let alpha_mul = match wipe_scale {
                    Some(scale) => scale,
                    None => (v.color[3] * eff_opacity).clamp(0.0, 1.0),
                };
                let color_mul = [
                    v.color[0] * tint_rgb[0],
                    v.color[1] * tint_rgb[1],
                    v.color[2] * tint_rgb[2],
                    alpha_mul,
                ];
                self.vertices.push(GpuVertex {
                    pos,
                    uv: v.uv,
                    color_mul,
                    color_add,
                    flags,
                });
            }

            self.indices.reserve(cmd.index_count as usize);
            for &src_idx in &src_indices[i_start_src..i_end_src] {
                let rel = src_idx.saturating_sub(cmd.vertex_start);
                self.indices.push(dst_v_base + rel);
            }

            self.push_or_merge_batch(
                pipeline,
                stencil_mode,
                sref,
                *tex_id,
                bg.clone(),
                eff_clip,
                dst_i_start,
                cmd.index_count,
            );
        }
    }

    fn emit_text_node(
        &mut self,
        node: &TextNode,
        world: WorldState,
        scene: &SceneGraph,
        vfs: &mut Vfs,
    ) {
        if !node.visible || node.opacity <= 0.0 || node.runs.is_empty() {
            return;
        }
        let eff_opa = (world.opacity * normalize_opacity(node.opacity)).clamp(0.0, 1.0);
        if eff_opa <= 0.0 {
            return;
        }
        let origin = world.transform_point(0.0, 0.0);
        let scale = world.approx_scale();
        let node_clip = node.clip_rect.map(|[l, t, w, h]| {
            let bx = origin[0] + (node.x - node.offset_x + l) * scale[0];
            let by = origin[1] + (node.y - node.offset_y + t) * scale[1];
            [bx, by, w * scale[0].abs(), h * scale[1].abs()]
        });
        let eff_clip = intersect_opt_rects(world.clip, node_clip);

        self.text_quads.clear();
        self.text.emit_text_node(
            node,
            origin,
            scale,
            eff_opa,
            &scene.font_registry,
            vfs,
            &self.device,
            &self.queue,
            &self.pipelines.sprite_bgl,
            &self.pipelines.sampler_linear,
            &mut self.text_quads,
        );

        let quads = std::mem::take(&mut self.text_quads);
        for item in &quads {
            self.push_quad_batch(
                SpritePipelineKind::Normal,
                StencilMode::Always,
                0,
                item.tex_id,
                item.bind_group.clone(),
                eff_clip,
                item.verts,
            );
        }
        self.text_quads = quads;
        self.text_quads.clear();
    }

    #[allow(clippy::too_many_arguments)]
    fn push_quad_batch(
        &mut self,
        pipeline: SpritePipelineKind,
        stencil: StencilMode,
        stencil_ref: u32,
        tex_id: u64,
        bind_group: wgpu::BindGroup,
        clip_rect: Option<[f32; 4]>,
        verts: [GpuVertex; 4],
    ) {
        let vbase = self.vertices.len() as u32;
        let istart = self.indices.len() as u32;
        self.vertices.extend_from_slice(&verts);
        self.indices
            .extend_from_slice(&[vbase, vbase + 1, vbase + 2, vbase, vbase + 2, vbase + 3]);
        self.push_or_merge_batch(
            pipeline,
            stencil,
            stencil_ref,
            tex_id,
            bind_group,
            clip_rect,
            istart,
            6,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn push_or_merge_batch(
        &mut self,
        pipeline: SpritePipelineKind,
        stencil: StencilMode,
        stencil_ref: u32,
        tex_id: u64,
        bind_group: wgpu::BindGroup,
        clip_rect: Option<[f32; 4]>,
        index_start: u32,
        index_count: u32,
    ) {
        if let Some(last) = self.batches.last_mut() {
            if last.pipeline == pipeline
                && last.stencil == stencil
                && last.stencil_ref == stencil_ref
                && last.clip_rect == clip_rect
                && last.tex_id == tex_id
                && last.index_start + last.index_count == index_start
            {
                last.index_count += index_count;
                return;
            }
        }
        self.batches.push(DrawBatch {
            pipeline,
            stencil,
            stencil_ref,
            tex_id,
            bind_group,
            clip_rect,
            index_start,
            index_count,
        });
    }

    fn ensure_stencil_target(&mut self, width: u32, height: u32) {
        let needs_create = match &self.stencil_target {
            Some(st) => st.width != width || st.height != height,
            None => true,
        };
        if needs_create {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("m2_stencil_target"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: STENCIL_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.stencil_target = Some(StencilTarget {
                width,
                height,
                _texture: texture,
                view,
            });
        }
    }

    fn submit_batches(
        &mut self,
        target_view: &wgpu::TextureView,
        surface_w: u32,
        surface_h: u32,
        virtual_w: f32,
        virtual_h: f32,
    ) -> FrameStats {
        self.ensure_stencil_target(surface_w, surface_h);
        self.pipelines
            .write_globals(&self.queue, virtual_w, virtual_h);
        self.buffers
            .upload(&self.device, &self.queue, &self.vertices, &self.indices);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("m2_render_encoder"),
            });
        self.encode_render_pass(
            &mut encoder,
            target_view,
            surface_w,
            surface_h,
            virtual_w,
            virtual_h,
        );
        self.queue.submit(std::iter::once(encoder.finish()));

        FrameStats {
            draw_calls: self.batches.len(),
            vertices: self.vertices.len(),
            triangles: self.indices.len() / 3,
            vram_used_bytes: self.textures.vram_used_bytes(),
        }
    }

    fn encode_render_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        surface_w: u32,
        surface_h: u32,
        virtual_w: f32,
        virtual_h: f32,
    ) {
        let Some(stencil) = &self.stencil_target else {
            return;
        };
        let vp = ViewportRect::fit_aspect(surface_w, surface_h, virtual_w, virtual_h);
        let full_scissor = vp.as_surface_scissor(surface_w, surface_h);

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("m2_main_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &stencil.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0),
                    store: wgpu::StoreOp::Discard,
                }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        if self.batches.is_empty() || full_scissor[2] == 0 || full_scissor[3] == 0 {
            return;
        }

        pass.set_viewport(vp.x, vp.y, vp.width, vp.height, 0.0, 1.0);
        pass.set_bind_group(0, &self.pipelines.globals_bg, &[]);
        pass.set_vertex_buffer(0, self.buffers.vertex_buffer().slice(..));
        pass.set_index_buffer(
            self.buffers.index_buffer().slice(..),
            wgpu::IndexFormat::Uint32,
        );

        let mut cur_pipeline: Option<(SpritePipelineKind, StencilMode)> = None;
        let mut cur_sref: Option<u32> = None;
        let mut cur_scissor: Option<[u32; 4]> = None;

        for batch in &self.batches {
            let sc = match batch.clip_rect {
                Some(clip) => {
                    match vp.virtual_scissor_to_surface(
                        clip, surface_w, surface_h, virtual_w, virtual_h,
                    ) {
                        Some(r) => r,
                        None => continue,
                    }
                }
                None => full_scissor,
            };
            if cur_scissor != Some(sc) {
                pass.set_scissor_rect(sc[0], sc[1], sc[2], sc[3]);
                cur_scissor = Some(sc);
            }
            let pkey = (batch.pipeline, batch.stencil);
            if cur_pipeline != Some(pkey) {
                pass.set_pipeline(self.pipelines.select(batch.pipeline, batch.stencil));
                cur_pipeline = Some(pkey);
            }
            if cur_sref != Some(batch.stencil_ref) {
                pass.set_stencil_reference(batch.stencil_ref);
                cur_sref = Some(batch.stencil_ref);
            }
            pass.set_bind_group(1, &batch.bind_group, &[]);
            pass.draw_indexed(
                batch.index_start..batch.index_start + batch.index_count,
                0,
                0..1,
            );
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ensure_offscreen_target(&mut self, width: u32, height: u32) {
        let needs_create = match &self.offscreen {
            Some(o) => o.width != width || o.height != height,
            None => true,
        };
        if !needs_create {
            return;
        }
        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded = unpadded.div_ceil(align) * align;

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("m2_offscreen_rgba8"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.pipelines.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("m2_offscreen_readback"),
            size: u64::from(padded) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.offscreen = Some(OffscreenTarget {
            width,
            height,
            texture,
            view,
            staging,
            padded_bytes_per_row: padded,
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn submit_offscreen_gpu_only(
        &mut self,
        width: u32,
        height: u32,
        virtual_w: f32,
        virtual_h: f32,
    ) -> Result<FrameStats> {
        self.ensure_stencil_target(width, height);
        self.pipelines
            .write_globals(&self.queue, virtual_w, virtual_h);
        self.buffers
            .upload(&self.device, &self.queue, &self.vertices, &self.indices);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("m2_offscreen_gpu_only_encoder"),
            });
        {
            let Some(off) = &self.offscreen else {
                return Err(RenderError::InvalidDimensions("offscreen target missing"));
            };
            self.encode_render_pass(&mut encoder, &off.view, width, height, virtual_w, virtual_h);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        self.device.poll(wgpu::Maintain::Wait);

        Ok(FrameStats {
            draw_calls: self.batches.len(),
            vertices: self.vertices.len(),
            triangles: self.indices.len() / 3,
            vram_used_bytes: self.textures.vram_used_bytes(),
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn submit_and_readback_offscreen(
        &mut self,
        width: u32,
        height: u32,
        virtual_w: f32,
        virtual_h: f32,
        out_rgba: &mut Vec<u8>,
    ) -> Result<FrameStats> {
        self.ensure_stencil_target(width, height);
        self.pipelines
            .write_globals(&self.queue, virtual_w, virtual_h);
        self.buffers
            .upload(&self.device, &self.queue, &self.vertices, &self.indices);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("m2_offscreen_encoder"),
            });

        {
            let Some(off) = &self.offscreen else {
                return Err(RenderError::InvalidDimensions("offscreen target missing"));
            };
            self.encode_render_pass(&mut encoder, &off.view, width, height, virtual_w, virtual_h);
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &off.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &off.staging,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(off.padded_bytes_per_row),
                        rows_per_image: Some(height),
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }

        self.queue.submit(std::iter::once(encoder.finish()));

        let Some(off) = &self.offscreen else {
            return Err(RenderError::InvalidDimensions("offscreen target missing"));
        };
        let slice = off.staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(RenderError::BufferMap(e.to_string())),
            Err(e) => return Err(RenderError::BufferMap(e.to_string())),
        }

        let mapped = slice.get_mapped_range();
        let row_bytes = (width as usize) * 4;
        let padded_row = off.padded_bytes_per_row as usize;
        let is_bgra = matches!(
            self.pipelines.target_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );

        out_rgba.clear();
        out_rgba.resize(row_bytes * (height as usize), 0);
        for y in 0..(height as usize) {
            let src = &mapped[y * padded_row..y * padded_row + row_bytes];
            let dst = &mut out_rgba[y * row_bytes..(y + 1) * row_bytes];
            dst.copy_from_slice(src);
            if is_bgra {
                for px in dst.chunks_exact_mut(4) {
                    px.swap(0, 2);
                }
            }
        }
        drop(mapped);
        off.staging.unmap();

        Ok(FrameStats {
            draw_calls: self.batches.len(),
            vertices: self.vertices.len(),
            triangles: self.indices.len() / 3,
            vram_used_bytes: self.textures.vram_used_bytes(),
        })
    }
}

/// Normalizes an M2LIB opacity value that may be in `[0.0, 1.0]` (default / unit tests) or
/// `[0.0, 255.0]` (`FillRect` `0x14004e470`, `LayerRawTex` `0x1404fa150`, Squirrel scripts).
#[inline]
fn normalize_opacity(o: f32) -> f32 {
    if o <= 0.0 {
        0.0
    } else if o <= 1.0 {
        o
    } else {
        (o / 255.0).clamp(0.0, 1.0)
    }
}

/// Unpacks M2LIB `0xRR_GG_BB_AA` color (`MFillRect::slot_4` @ `0x14004e3b0`) multiplied by
/// normalized `opacity` in `0.0..=1.0`.
#[inline]
fn unpack_m2_rgba(rgba: u32, opacity: f32) -> [f32; 4] {
    let r = ((rgba >> 24) & 0xFF) as f32 / 255.0;
    let g = ((rgba >> 16) & 0xFF) as f32 / 255.0;
    let b = ((rgba >> 8) & 0xFF) as f32 / 255.0;
    let a = (rgba & 0xFF) as f32 / 255.0;
    [r, g, b, (a * opacity).clamp(0.0, 1.0)]
}

/// Composes a `LayerNode`'s local transform, opacity, tint, and clip onto `parent`.
///
/// Matches `M2DCameraLocator::slot_4` (`sgre_steam.exe` `0x1404f6c50`):
/// `translate(-center) -> scale -> rotate -> translate(+center) -> translate(-offset)`.
fn compose_layer_world(parent: WorldState, layer: &LayerNode) -> WorldState {
    // `M2DCameraLocator` translates by `(-offset_x, -offset_y)`; `AffineLayer` additionally
    // translates its subtree by `(xpos, ypos)`.
    let (tx, ty) = if layer.kind == LayerKind::AffineLayer {
        (layer.x - layer.offset_x, layer.y - layer.offset_y)
    } else {
        (-layer.offset_x, -layer.offset_y)
    };
    let local_mat = affine_2d(
        tx,
        ty,
        layer.origin_x,
        layer.origin_y,
        layer.scale_x,
        layer.scale_y,
        layer.angle_deg,
    );
    let mat = mul_2x3(parent.mat, local_mat);
    let opacity = (parent.opacity * normalize_opacity(layer.opacity)).clamp(0.0, 1.0);
    // Container layers only propagate tint to children when non-white (and never override with Screen bg).
    let color = if layer.kind == LayerKind::Screen || layer.kind == LayerKind::FillRect {
        parent.color
    } else {
        let c = unpack_argb_opaque_default(layer.color, 1.0);
        [
            parent.color[0] * c[0],
            parent.color[1] * c[1],
            parent.color[2] * c[2],
        ]
    };

    let mut clip = parent.clip;
    for [cl, ct, cw, ch] in [layer.base_clip_rect, layer.clip_rect]
        .into_iter()
        .flatten()
    {
        if cw > 0.0 && ch > 0.0 {
            let p0 = [
                mat[0] * cl + mat[1] * ct + mat[2],
                mat[3] * cl + mat[4] * ct + mat[5],
            ];
            let p1 = [
                mat[0] * (cl + cw) + mat[1] * (ct + ch) + mat[2],
                mat[3] * (cl + cw) + mat[4] * (ct + ch) + mat[5],
            ];
            let l = p0[0].min(p1[0]);
            let t = p0[1].min(p1[1]);
            let rect = [
                l,
                t,
                (p0[0].max(p1[0]) - l).max(0.0),
                (p0[1].max(p1[1]) - t).max(0.0),
            ];
            clip = intersect_opt_rects(clip, Some(rect));
        }
    }

    WorldState {
        mat,
        opacity,
        color,
        clip,
    }
}

/// Builds a 2x3 row-major affine matrix matching `M2DCameraLocator::slot_4` (`0x1404f6c50`):
/// `p' = R(angle) * S(scale) * (p - origin) + origin + (tx, ty)`.
#[inline]
fn affine_2d(
    tx: f32,
    ty: f32,
    origin_x: f32,
    origin_y: f32,
    scale_x: f32,
    scale_y: f32,
    angle_deg: f32,
) -> [f32; 6] {
    let (s, c) = if angle_deg.abs() > 1e-6 {
        angle_deg.to_radians().sin_cos()
    } else {
        (0.0, 1.0)
    };
    let a = c * scale_x;
    let b = -s * scale_y;
    let d = s * scale_x;
    let e = c * scale_y;
    let rx = tx + origin_x - (a * origin_x + b * origin_y);
    let ry = ty + origin_y - (d * origin_x + e * origin_y);
    [a, b, rx, d, e, ry]
}

/// Multiplies two 2x3 row-major affine matrices `p * c`.
#[inline]
fn mul_2x3(p: [f32; 6], c: [f32; 6]) -> [f32; 6] {
    [
        p[0] * c[0] + p[1] * c[3],
        p[0] * c[1] + p[1] * c[4],
        p[0] * c[2] + p[1] * c[5] + p[2],
        p[3] * c[0] + p[4] * c[3],
        p[3] * c[1] + p[4] * c[4],
        p[3] * c[2] + p[4] * c[5] + p[5],
    ]
}

fn intersect_opt_rects(a: Option<[f32; 4]>, b: Option<[f32; 4]>) -> Option<[f32; 4]> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some([ax, ay, aw, ah]), Some([bx, by, bw, bh])) => {
            let l = ax.max(bx);
            let t = ay.max(by);
            let r = (ax + aw).min(bx + bw);
            let bot = (ay + ah).min(by + bh);
            Some([l, t, (r - l).max(0.0), (bot - t).max(0.0)])
        }
    }
}
