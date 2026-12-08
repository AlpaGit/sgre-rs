//! Bounded LRU GPU texture cache supporting zero-copy BC7 (`Bc7RgbaUnorm`), software RGBA8
//! fallback for adapters without BC7, compact `R8Unorm` for `L8`/`A8`, and YUV420p video surfaces.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use m2_archive::PsbRef;
use m2_host::Vfs;
use m2_media::{PsbImageSet, TextureSurface, TileFormat, for_each_motion_atlas};

use crate::error::{RenderError, Result};
use crate::pipeline::{SpritePipelineKind, TextureSwizzle};

static NEXT_TEXTURE_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub fn next_texture_id() -> u64 {
    NEXT_TEXTURE_ID.fetch_add(1, Ordering::Relaxed)
}

/// Default GPU texture cache budget: 256 MiB VRAM.
pub const DEFAULT_VRAM_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Uploaded GPU texture surface with its pre-built bind group and swizzle mode.
pub struct GpuTexture {
    _texture: wgpu::Texture,
    /// Unique identifier used for O(1) draw batch merging without raw pointer comparisons.
    pub id: u64,
    /// Pre-built `wgpu::BindGroup` (cheap internal refcount clone in `wgpu`).
    pub bind_group: wgpu::BindGroup,
    pub width: u32,
    pub height: u32,
    pub swizzle: TextureSwizzle,
    pub vram_bytes: usize,
}

/// One placed GPU texture tile belonging to a cached PSB v4 image.
pub struct CachedPsbTile {
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
    pub texture: GpuTexture,
}

/// Cached PSB v4 tiled image (`image/*.psb`) resident on the GPU.
pub struct CachedPsbImage {
    pub width: u32,
    pub height: u32,
    pub origin_x: i32,
    pub origin_y: i32,
    pub tiles: Vec<CachedPsbTile>,
    pub vram_bytes: usize,
    pub last_used_frame: u64,
}

/// Cached set of GPU texture atlases for one PSB v4 motion/E-mote file.
pub struct CachedMotionAtlases {
    pub atlases: Vec<GpuTexture>,
    pub vram_bytes: usize,
    pub last_used_frame: u64,
}

/// Active GPU texture backing a `MovieNode` (3-plane YUV420p, 2-plane NV12, or single RGBA8).
pub enum MovieGpuTexture {
    Yuv420 {
        id: u64,
        tex_y: wgpu::Texture,
        tex_u: wgpu::Texture,
        tex_v: wgpu::Texture,
        bind_group: wgpu::BindGroup,
        width: u32,
        height: u32,
    },
    Nv12 {
        id: u64,
        tex_y: wgpu::Texture,
        tex_uv: wgpu::Texture,
        bind_group: wgpu::BindGroup,
        width: u32,
        height: u32,
    },
    Rgba8 {
        id: u64,
        texture: wgpu::Texture,
        bind_group: wgpu::BindGroup,
        width: u32,
        height: u32,
    },
}

impl MovieGpuTexture {
    #[inline]
    pub fn id(&self) -> u64 {
        match self {
            Self::Yuv420 { id, .. } | Self::Nv12 { id, .. } | Self::Rgba8 { id, .. } => *id,
        }
    }

    #[inline]
    pub fn pipeline_kind(&self) -> SpritePipelineKind {
        match self {
            Self::Yuv420 { .. } => SpritePipelineKind::VideoYuv,
            Self::Nv12 { .. } => SpritePipelineKind::VideoNv12,
            Self::Rgba8 { .. } => SpritePipelineKind::Normal,
        }
    }

    #[inline]
    pub fn bind_group(&self) -> wgpu::BindGroup {
        match self {
            Self::Yuv420 { bind_group, .. }
            | Self::Nv12 { bind_group, .. }
            | Self::Rgba8 { bind_group, .. } => bind_group.clone(),
        }
    }

    #[inline]
    pub fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Yuv420 { width, height, .. }
            | Self::Nv12 { width, height, .. }
            | Self::Rgba8 { width, height, .. } => (*width, *height),
        }
    }
}

/// Bounded LRU cache of PSB images, motion atlases, bitmap font atlases, and live video textures.
pub struct GpuTextureCache {
    supports_bc7: bool,
    vram_budget: usize,
    vram_used: usize,
    /// Shared 1x1 opaque white texture used for `FillRect` and solid-color quads.
    pub white_tex: GpuTexture,
    psb_images: HashMap<String, CachedPsbImage>,
    motion_atlases: HashMap<String, CachedMotionAtlases>,
    /// Live movie textures keyed by `MovieNode::id`, with normalized path alias map (zero duplicate GPU uploads).
    movie_textures: HashMap<u64, MovieGpuTexture>,
    movie_path_to_id: HashMap<String, u64>,
    /// Reusable scratch buffer for BC7 software fallback on non-BC adapters (zero steady-state alloc).
    scratch_rgba: Vec<u8>,
    /// Reusable scratch buffer for row padding when `bytes_per_row` is unaligned (rare on Po2 tiles).
    scratch_upload: Vec<u8>,
}

impl GpuTextureCache {
    /// Creates a new texture cache with `vram_budget` bytes and a 1x1 white fallback texture.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sprite_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        supports_bc7: bool,
        vram_budget: usize,
    ) -> Self {
        let white_tex = create_rgba8_texture(
            device,
            queue,
            sprite_bgl,
            sampler,
            "m2_white_1x1",
            1,
            1,
            &[255, 255, 255, 255],
        );
        Self {
            supports_bc7,
            vram_budget: vram_budget.max(16 * 1024 * 1024),
            vram_used: 0,
            white_tex,
            psb_images: HashMap::new(),
            motion_atlases: HashMap::new(),
            movie_textures: HashMap::new(),
            movie_path_to_id: HashMap::new(),
            scratch_rgba: Vec::new(),
            scratch_upload: Vec::new(),
        }
    }

    /// Returns whether the GPU adapter uploads BC7 natively (`Bc7RgbaUnorm`) without CPU decode.
    #[inline]
    pub const fn supports_bc7(&self) -> bool {
        self.supports_bc7
    }

    /// Returns total estimated VRAM bytes currently tracked in the LRU cache.
    #[inline]
    pub const fn vram_used_bytes(&self) -> usize {
        self.vram_used
    }

    /// Resolves and caches a PSB v4 tiled image (`image/*.psb`) from `vfs`.
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_load_psb_image(
        &mut self,
        path: &str,
        vfs: &mut Vfs,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sprite_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        frame: u64,
    ) -> Option<&CachedPsbImage> {
        let key = normalize_key(path);
        if let Some(entry) = self.psb_images.get_mut(&key) {
            entry.last_used_frame = frame;
            return self.psb_images.get(&key);
        }

        let bytes = vfs.read_file(path).ok()?;
        let img_set = PsbImageSet::parse_bytes(&bytes).ok()?;
        let img = img_set.first()?;

        let mut tiles = Vec::with_capacity(img.tiles().len());
        let mut total_bytes = 0usize;
        for tile in img.tiles() {
            let gpu_tex = upload_texture_surface(
                device,
                queue,
                sprite_bgl,
                sampler,
                self.supports_bc7,
                &tile.surface,
                path,
                &mut self.scratch_rgba,
                &mut self.scratch_upload,
            )
            .ok()?;
            total_bytes += gpu_tex.vram_bytes;
            tiles.push(CachedPsbTile {
                left: tile.left,
                top: tile.top,
                width: tile.width,
                height: tile.height,
                texture: gpu_tex,
            });
        }

        self.vram_used += total_bytes;
        self.psb_images.insert(
            key.clone(),
            CachedPsbImage {
                width: img.width,
                height: img.height,
                origin_x: img.origin_x,
                origin_y: img.origin_y,
                tiles,
                vram_bytes: total_bytes,
                last_used_frame: frame,
            },
        );
        self.evict_if_needed(frame);
        self.psb_images.get(&key)
    }

    /// Resolves and caches all texture atlases of a PSB v4 motion or E-mote rig from `vfs`.
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_load_motion_atlases(
        &mut self,
        path: &str,
        vfs: &mut Vfs,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sprite_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        frame: u64,
    ) -> Option<&CachedMotionAtlases> {
        let key = normalize_key(path);
        if let Some(entry) = self.motion_atlases.get_mut(&key) {
            entry.last_used_frame = frame;
            return self.motion_atlases.get(&key);
        }

        let bytes = vfs.read_file(path).ok()?;
        self.load_motion_atlases_from_bytes(
            &key, &bytes, device, queue, sprite_bgl, sampler, frame,
        )
        .ok()?;
        self.motion_atlases.get(&key)
    }

    /// Explicitly uploads motion/E-mote atlases from raw PSB bytes (useful for direct E-mote
    /// rendering without a `Vfs` lookup).
    #[allow(clippy::too_many_arguments)]
    pub fn load_motion_atlases_from_bytes(
        &mut self,
        key: &str,
        psb_bytes: &[u8],
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sprite_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        frame: u64,
    ) -> Result<()> {
        let norm = normalize_key(key);
        if let Some(entry) = self.motion_atlases.get_mut(&norm) {
            entry.last_used_frame = frame;
            return Ok(());
        }
        let psb = PsbRef::parse(psb_bytes)?;
        let mut atlases = Vec::new();
        let mut total_bytes = 0usize;
        let supports_bc7 = self.supports_bc7;
        let scratch_rgba = &mut self.scratch_rgba;
        let scratch_upload = &mut self.scratch_upload;
        for_each_motion_atlas(psb, |_name, surface| {
            let gpu_tex = upload_texture_surface(
                device,
                queue,
                sprite_bgl,
                sampler,
                supports_bc7,
                &surface,
                &norm,
                scratch_rgba,
                scratch_upload,
            )
            .map_err(|_| m2_media::Error::InvalidImage("GPU texture upload failed"))?;
            total_bytes += gpu_tex.vram_bytes;
            atlases.push(gpu_tex);
            Ok(())
        })?;

        self.vram_used += total_bytes;
        self.motion_atlases.insert(
            norm,
            CachedMotionAtlases {
                atlases,
                vram_bytes: total_bytes,
                last_used_frame: frame,
            },
        );
        self.evict_if_needed(frame);
        Ok(())
    }

    /// Uploads a YUV420p video frame (3 `R8Unorm` planes: `Y` WxH, `U` (W/2)x(H/2), `V` (W/2)x(H/2))
    /// for `movie_id` (and optional `movie_path` alias), updating textures in-place when size matches.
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
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        video_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> Result<()> {
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
            return Err(RenderError::InvalidDimensions(
                "YUV420p dimensions must be non-zero multiples of 2",
            ));
        }
        let cw = width / 2;
        let ch = height / 2;
        if y_plane.len() < (width as usize) * (height as usize)
            || u_plane.len() < (cw as usize) * (ch as usize)
            || v_plane.len() < (cw as usize) * (ch as usize)
        {
            return Err(RenderError::InvalidDimensions(
                "YUV420p plane slice shorter than width*height",
            ));
        }

        let needs_create = match self.movie_textures.get(&movie_id) {
            Some(MovieGpuTexture::Yuv420 {
                width: w,
                height: h,
                ..
            }) => *w != width || *h != height,
            _ => true,
        };

        if needs_create {
            let tex = create_yuv420_movie_texture(device, video_bgl, sampler, width, height);
            self.movie_textures.insert(movie_id, tex);
        }

        if let Some(MovieGpuTexture::Yuv420 {
            tex_y,
            tex_u,
            tex_v,
            ..
        }) = self.movie_textures.get(&movie_id)
        {
            write_r8_plane(queue, tex_y, width, height, y_plane);
            write_r8_plane(queue, tex_u, cw, ch, u_plane);
            write_r8_plane(queue, tex_v, cw, ch, v_plane);
        }

        if let Some(p) = movie_path {
            self.movie_path_to_id.insert(normalize_key(p), movie_id);
        }
        Ok(())
    }

    /// Uploads a native 2-plane NV12 video frame (`R8Unorm` Y `W x H` + `Rg8Unorm` interleaved UV
    /// `(W/2) x (H/2)`, row pitch `W`) for `movie_id`, updating textures in-place when size matches.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_movie_nv12(
        &mut self,
        movie_id: u64,
        movie_path: Option<&str>,
        width: u32,
        height: u32,
        y_plane: &[u8],
        uv_plane: &[u8],
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        video_nv12_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> Result<()> {
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
            return Err(RenderError::InvalidDimensions(
                "NV12 dimensions must be non-zero multiples of 2",
            ));
        }
        let cw = width / 2;
        let ch = height / 2;
        if y_plane.len() < (width as usize) * (height as usize)
            || uv_plane.len() < (width as usize) * (ch as usize)
        {
            return Err(RenderError::InvalidDimensions(
                "NV12 plane slice shorter than width*height",
            ));
        }

        let needs_create = match self.movie_textures.get(&movie_id) {
            Some(MovieGpuTexture::Nv12 {
                width: w,
                height: h,
                ..
            }) => *w != width || *h != height,
            _ => true,
        };

        if needs_create {
            let tex = create_nv12_movie_texture(device, video_nv12_bgl, sampler, width, height);
            self.movie_textures.insert(movie_id, tex);
        }

        if let Some(MovieGpuTexture::Nv12 { tex_y, tex_uv, .. }) =
            self.movie_textures.get(&movie_id)
        {
            write_r8_plane(queue, tex_y, width, height, y_plane);
            write_rg8_plane(queue, tex_uv, cw, ch, uv_plane);
        }

        if let Some(p) = movie_path {
            self.movie_path_to_id.insert(normalize_key(p), movie_id);
        }
        Ok(())
    }

    /// Uploads an RGBA8 video frame for `movie_id` (and optional `movie_path`), updating in-place.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_movie_rgba8(
        &mut self,
        movie_id: u64,
        movie_path: Option<&str>,
        width: u32,
        height: u32,
        rgba: &[u8],
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sprite_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> Result<()> {
        if width == 0 || height == 0 || rgba.len() < (width as usize) * (height as usize) * 4 {
            return Err(RenderError::InvalidDimensions(
                "RGBA8 video frame dimensions or buffer length invalid",
            ));
        }
        let needs_create = match self.movie_textures.get(&movie_id) {
            Some(MovieGpuTexture::Rgba8 {
                width: w,
                height: h,
                ..
            }) => *w != width || *h != height,
            _ => true,
        };
        if needs_create {
            let tex = create_rgba8_movie_texture(device, sprite_bgl, sampler, width, height);
            self.movie_textures.insert(movie_id, tex);
        }
        if let Some(MovieGpuTexture::Rgba8 { texture, .. }) = self.movie_textures.get(&movie_id) {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &rgba[..(width as usize) * (height as usize) * 4],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
        if let Some(p) = movie_path {
            self.movie_path_to_id.insert(normalize_key(p), movie_id);
        }
        Ok(())
    }

    /// Looks up the active GPU texture for a `MovieNode` by ID or fallback normalized path.
    pub fn movie_texture(&self, movie_id: u64, path: &str) -> Option<&MovieGpuTexture> {
        if let Some(t) = self.movie_textures.get(&movie_id) {
            return Some(t);
        }
        if !path.is_empty() {
            let norm = normalize_key(path);
            if let Some(&mapped_id) = self.movie_path_to_id.get(&norm) {
                if let Some(t) = self.movie_textures.get(&mapped_id) {
                    return Some(t);
                }
            }
        }
        None
    }

    /// Releases GPU textures belonging to a stopped/finished movie.
    pub fn remove_movie(&mut self, movie_id: u64) {
        self.movie_textures.remove(&movie_id);
        self.movie_path_to_id.retain(|_, &mut id| id != movie_id);
    }

    /// Evicts least-recently-used PSB image or motion atlas entries from prior frames when VRAM
    /// usage exceeds `vram_budget`.
    fn evict_if_needed(&mut self, current_frame: u64) {
        while self.vram_used > self.vram_budget {
            let oldest_img = self
                .psb_images
                .iter()
                .filter(|(_, v)| v.last_used_frame < current_frame)
                .min_by_key(|(_, v)| v.last_used_frame)
                .map(|(k, v)| (k.clone(), v.last_used_frame));

            let oldest_mot = self
                .motion_atlases
                .iter()
                .filter(|(_, v)| v.last_used_frame < current_frame)
                .min_by_key(|(_, v)| v.last_used_frame)
                .map(|(k, v)| (k.clone(), v.last_used_frame));

            match (oldest_img, oldest_mot) {
                (Some((ik, ifr)), Some((mk, mfr))) => {
                    if ifr <= mfr {
                        if let Some(ev) = self.psb_images.remove(&ik) {
                            self.vram_used = self.vram_used.saturating_sub(ev.vram_bytes);
                        }
                    } else if let Some(ev) = self.motion_atlases.remove(&mk) {
                        self.vram_used = self.vram_used.saturating_sub(ev.vram_bytes);
                    }
                }
                (Some((ik, _)), None) => {
                    if let Some(ev) = self.psb_images.remove(&ik) {
                        self.vram_used = self.vram_used.saturating_sub(ev.vram_bytes);
                    }
                }
                (None, Some((mk, _))) => {
                    if let Some(ev) = self.motion_atlases.remove(&mk) {
                        self.vram_used = self.vram_used.saturating_sub(ev.vram_bytes);
                    }
                }
                (None, None) => break,
            }
        }
    }
}

/// Uploads one zero-copy [`TextureSurface`] directly to `wgpu` (`Bc7RgbaUnorm`, `R8Unorm`, or
/// `Rgba8Unorm`), falling back transparently to software BC7 decode on adapters without BC7.
#[allow(clippy::too_many_arguments)]
pub fn upload_texture_surface(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sprite_bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    supports_bc7: bool,
    surface: &TextureSurface<'_>,
    label: &str,
    scratch_rgba: &mut Vec<u8>,
    _scratch_upload: &mut Vec<u8>,
) -> Result<GpuTexture> {
    let width = surface.width.max(1);
    let height = surface.height.max(1);

    match surface.format {
        TileFormat::Bc7 if supports_bc7 && width % 4 == 0 && height % 4 == 0 => {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bc7RgbaUnorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let bytes_per_row = (width / 4) * 16;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                surface.raw_bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height / 4),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            let bind_group = create_sprite_bind_group(device, sprite_bgl, &texture, sampler, label);
            Ok(GpuTexture {
                _texture: texture,
                id: next_texture_id(),
                bind_group,
                width,
                height,
                swizzle: TextureSwizzle::Rgba,
                vram_bytes: surface.raw_bytes.len(),
            })
        }
        TileFormat::Bc7 => {
            // Transparent software BC7 -> RGBA8 fallback on WebGL2/Android adapters without BC7.
            surface.decode_full_rgba8_into(scratch_rgba)?;
            Ok(create_rgba8_texture(
                device,
                queue,
                sprite_bgl,
                sampler,
                label,
                width,
                height,
                scratch_rgba,
            ))
        }
        TileFormat::L8 | TileFormat::A8 => {
            let swizzle = if surface.format == TileFormat::L8 {
                TextureSwizzle::L8
            } else {
                TextureSwizzle::A8
            };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            write_r8_plane(queue, &texture, width, height, surface.raw_bytes);
            let bind_group = create_sprite_bind_group(device, sprite_bgl, &texture, sampler, label);
            Ok(GpuTexture {
                _texture: texture,
                id: next_texture_id(),
                bind_group,
                width,
                height,
                swizzle,
                vram_bytes: surface.raw_bytes.len(),
            })
        }
        TileFormat::Rgba8 => Ok(create_rgba8_texture(
            device,
            queue,
            sprite_bgl,
            sampler,
            label,
            width,
            height,
            surface.raw_bytes,
        )),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn create_rgba8_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    sprite_bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    label: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> GpuTexture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let bind_group = create_sprite_bind_group(device, sprite_bgl, &texture, sampler, label);
    GpuTexture {
        _texture: texture,
        id: next_texture_id(),
        bind_group,
        width,
        height,
        swizzle: TextureSwizzle::Rgba,
        vram_bytes: (width as usize) * (height as usize) * 4,
    }
}

fn create_yuv420_movie_texture(
    device: &wgpu::Device,
    video_bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
) -> MovieGpuTexture {
    let make_r8 = |label: &str, w: u32, h: u32| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    };
    let cw = (width / 2).max(1);
    let ch = (height / 2).max(1);
    let tex_y = make_r8("m2_movie_y", width, height);
    let tex_u = make_r8("m2_movie_u", cw, ch);
    let tex_v = make_r8("m2_movie_v", cw, ch);
    let vy = tex_y.create_view(&wgpu::TextureViewDescriptor::default());
    let vu = tex_u.create_view(&wgpu::TextureViewDescriptor::default());
    let vv = tex_v.create_view(&wgpu::TextureViewDescriptor::default());

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("m2_movie_yuv_bg"),
        layout: video_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&vy),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&vu),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&vv),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });

    MovieGpuTexture::Yuv420 {
        id: next_texture_id(),
        tex_y,
        tex_u,
        tex_v,
        bind_group,
        width,
        height,
    }
}

fn create_nv12_movie_texture(
    device: &wgpu::Device,
    video_nv12_bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
) -> MovieGpuTexture {
    let cw = (width / 2).max(1);
    let ch = (height / 2).max(1);
    let tex_y = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("m2_movie_nv12_y"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let tex_uv = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("m2_movie_nv12_uv"),
        size: wgpu::Extent3d {
            width: cw,
            height: ch,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rg8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let vy = tex_y.create_view(&wgpu::TextureViewDescriptor::default());
    let vuv = tex_uv.create_view(&wgpu::TextureViewDescriptor::default());

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("m2_movie_nv12_bg"),
        layout: video_nv12_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&vy),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&vuv),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });

    MovieGpuTexture::Nv12 {
        id: next_texture_id(),
        tex_y,
        tex_uv,
        bind_group,
        width,
        height,
    }
}

fn create_rgba8_movie_texture(
    device: &wgpu::Device,
    sprite_bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
) -> MovieGpuTexture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("m2_movie_rgba8"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let bind_group =
        create_sprite_bind_group(device, sprite_bgl, &texture, sampler, "m2_movie_rgba8_bg");
    MovieGpuTexture::Rgba8 {
        id: next_texture_id(),
        texture,
        bind_group,
        width,
        height,
    }
}

fn write_r8_plane(queue: &wgpu::Queue, texture: &wgpu::Texture, w: u32, h: u32, data: &[u8]) {
    let needed = (w as usize) * (h as usize);
    let slice = &data[..needed.min(data.len())];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        slice,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
}

fn write_rg8_plane(queue: &wgpu::Queue, texture: &wgpu::Texture, w: u32, h: u32, data: &[u8]) {
    let bytes_per_row = w * 2;
    let needed = (bytes_per_row as usize) * (h as usize);
    let slice = &data[..needed.min(data.len())];
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        slice,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
}

pub fn create_sprite_bind_group(
    device: &wgpu::Device,
    sprite_bgl: &wgpu::BindGroupLayout,
    texture: &wgpu::Texture,
    sampler: &wgpu::Sampler,
    label: &str,
) -> wgpu::BindGroup {
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: sprite_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// Normalizes a VFS resource path to lowercase forward-slash form for cache keying.
pub fn normalize_key(path: &str) -> String {
    path.trim()
        .trim_start_matches("./")
        .replace('\\', "/")
        .to_ascii_lowercase()
}
