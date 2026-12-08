//! GPU text renderer supporting both M2LIB PSB v4 bitmap fonts (`textfont12`/`textfont24` `A8`)
//! and pure-Rust `fontdue` OTF/TTF vector fonts packed into a shared `R8Unorm` glyph atlas.

use std::collections::HashMap;
use std::sync::Arc;

use m2_host::{FontRegistry, TextNode, Vfs};
use m2_media::font::{BitmapFont, FontResource};

use crate::pipeline::{GpuVertex, TextureSwizzle};
use crate::texture::{
    GpuTexture, create_sprite_bind_group, next_texture_id, normalize_key, upload_texture_surface,
};

/// Dynamic `fontdue` glyph atlas dimensions (`2048 x 2048` `R8Unorm` = 4 MiB VRAM).
const GLYPH_ATLAS_SIZE: u32 = 2048;
/// 1-pixel gutter between shelf-packed glyphs to prevent bilinear filtering bleed.
const GLYPH_PAD: u32 = 1;

/// Cached PSB v4 bitmap font on the GPU.
struct CachedBitmapFont {
    /// Shared raw PSB bytes from `FontRegistry`/`Vfs` for zero-copy trie glyph lookup.
    bytes: Arc<[u8]>,
    max_height: f32,
    atlases: Vec<GpuTexture>,
}

/// Cached `fontdue::Font` parsed once from raw OTF/TTF bytes.
struct CachedVectorFont {
    id: u32,
    font: fontdue::Font,
}

/// Packed glyph metrics & UV rectangle inside the shared `R8Unorm` vector glyph atlas.
///
/// `Copy` because all fields are compact scalars.
#[derive(Debug, Copy, Clone)]
struct AtlasGlyph {
    u0: f32,
    v0: f32,
    u1: f32,
    v1: f32,
    width: f32,
    height: f32,
    xmin: f32,
    ymin: f32,
    advance: f32,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
struct GlyphCacheKey {
    font_id: u32,
    ch: char,
    /// Quantized pixel size in tenths of a pixel (e.g. `28.5px` -> `285`).
    px_tenths: u16,
}

/// Output quad emitted by [`TextRenderer::emit_text_node`] for batching into the main compositor.
pub struct TextQuadBatchItem {
    pub tex_id: u64,
    pub bind_group: wgpu::BindGroup,
    pub swizzle: TextureSwizzle,
    pub verts: [GpuVertex; 4],
}

/// Manages PSB bitmap font GPU atlases and the dynamic `fontdue` OTF/TTF `R8Unorm` glyph atlas.
pub struct TextRenderer {
    bitmap_fonts: HashMap<String, CachedBitmapFont>,
    vector_fonts: HashMap<String, CachedVectorFont>,
    next_vector_font_id: u32,
    fallback_vector_key: Option<String>,
    // Shared shelf-packed `R8Unorm` glyph atlas for all vector fonts.
    atlas_tex: wgpu::Texture,
    atlas_id: u64,
    atlas_bg: wgpu::BindGroup,
    shelf_x: u32,
    shelf_y: u32,
    shelf_h: u32,
    glyph_cache: HashMap<GlyphCacheKey, AtlasGlyph>,
    scratch_rgba: Vec<u8>,
    scratch_upload: Vec<u8>,
}

impl TextRenderer {
    /// Creates a new [`TextRenderer`] with an empty `2048 x 2048` `R8Unorm` vector glyph atlas.
    pub fn new(
        device: &wgpu::Device,
        sprite_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> Self {
        let atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("m2_vector_glyph_atlas_r8"),
            size: wgpu::Extent3d {
                width: GLYPH_ATLAS_SIZE,
                height: GLYPH_ATLAS_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let atlas_bg = create_sprite_bind_group(
            device,
            sprite_bgl,
            &atlas_tex,
            sampler,
            "m2_vector_glyph_atlas_bg",
        );

        Self {
            bitmap_fonts: HashMap::new(),
            vector_fonts: HashMap::new(),
            next_vector_font_id: 1,
            fallback_vector_key: None,
            atlas_tex,
            atlas_id: next_texture_id(),
            atlas_bg,
            shelf_x: GLYPH_PAD,
            shelf_y: GLYPH_PAD,
            shelf_h: 0,
            glyph_cache: HashMap::new(),
            scratch_rgba: Vec::new(),
            scratch_upload: Vec::new(),
        }
    }

    /// Ensures a font identified by `font_name` is loaded from `registry` or `vfs` (and ensures
    /// a fallback vector/bitmap font is available if possible).
    #[allow(clippy::too_many_arguments)]
    fn ensure_font(
        &mut self,
        font_name: &str,
        registry: &FontRegistry,
        vfs: &mut Vfs,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sprite_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> Option<String> {
        let key = normalize_key(font_name);
        if !key.is_empty()
            && (self.bitmap_fonts.contains_key(&key) || self.vector_fonts.contains_key(&key))
        {
            return Some(key);
        }

        // 1. Try FontRegistry raw bytes first (zero VFS read).
        if let Some(bytes) = registry.raw_bytes(font_name) {
            if self.register_font_bytes(&key, bytes, device, queue, sprite_bgl, sampler) {
                return Some(key);
            }
        }

        // 2. Try direct VFS paths for the requested font and standard SGRE font assets.
        let candidates = [
            font_name.to_owned(),
            format!("font/{font_name}"),
            format!("font/{font_name}.psb"),
            format!("font/{font_name}.otf"),
            format!("font/{font_name}.ttf"),
            String::from("font/textfont24.psb"),
            String::from("font/textfont12.psb"),
        ];
        for cand in candidates {
            if cand.is_empty() {
                continue;
            }
            let ckey = normalize_key(&cand);
            if self.bitmap_fonts.contains_key(&ckey) || self.vector_fonts.contains_key(&ckey) {
                return Some(ckey);
            }
            if let Ok(bytes) = vfs.read_file(&cand) {
                if self.register_font_bytes(&ckey, bytes, device, queue, sprite_bgl, sampler) {
                    return Some(ckey);
                }
            }
        }

        // 3. Fall back to any already-loaded vector or bitmap font.
        if let Some(fb) = &self.fallback_vector_key {
            return Some(fb.clone());
        }
        self.bitmap_fonts.keys().next().cloned()
    }

    fn register_font_bytes(
        &mut self,
        key: &str,
        bytes: Arc<[u8]>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sprite_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) -> bool {
        let norm = if key.is_empty() {
            String::from("__default__")
        } else {
            key.to_owned()
        };
        match FontResource::parse(&bytes) {
            Ok(FontResource::Bitmap(bf)) => {
                let mut atlases = Vec::with_capacity(bf.atlases().len());
                for surface in bf.atlases() {
                    let Ok(gpu_tex) = upload_texture_surface(
                        device,
                        queue,
                        sprite_bgl,
                        sampler,
                        false,
                        surface,
                        &norm,
                        &mut self.scratch_rgba,
                        &mut self.scratch_upload,
                    ) else {
                        return false;
                    };
                    atlases.push(gpu_tex);
                }
                let max_height = bf.max_height.max(1) as f32;
                self.bitmap_fonts.insert(
                    norm,
                    CachedBitmapFont {
                        bytes,
                        max_height,
                        atlases,
                    },
                );
                true
            }
            Ok(FontResource::Vector(vf)) => {
                let Ok(font) =
                    fontdue::Font::from_bytes(vf.bytes, fontdue::FontSettings::default())
                else {
                    return false;
                };
                let id = self.next_vector_font_id;
                self.next_vector_font_id = self.next_vector_font_id.saturating_add(1);
                if self.fallback_vector_key.is_none() {
                    self.fallback_vector_key = Some(norm.clone());
                }
                self.vector_fonts
                    .insert(norm, CachedVectorFont { id, font });
                true
            }
            Err(_) => false,
        }
    }

    /// Ensures a vector fallback font from `font/` (e.g. an OTF/TTF in `font_body.bin`) is loaded
    /// in case a bitmap font lacks certain Unicode glyphs.
    fn ensure_vector_fallback(
        &mut self,
        vfs: &mut Vfs,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sprite_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
    ) {
        if self.fallback_vector_key.is_some() {
            return;
        }
        // Scan mounted `font/` archive entries once for the first valid OTF/TTF vector font.
        let candidates = vfs.list_entries("font/");
        for path in candidates {
            if let Ok(bytes) = vfs.read_file(&path) {
                if matches!(FontResource::parse(&bytes), Ok(FontResource::Vector(_))) {
                    let key = normalize_key(&path);
                    if self.register_font_bytes(&key, bytes, device, queue, sprite_bgl, sampler) {
                        return;
                    }
                }
            }
        }
    }

    /// Emits positioned glyph quads for `node` into `out_quads` (shadow, edge/outline, ruby, and
    /// main text runs), respecting `visible_chars`, `opacity`, and ancestor world transform.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_text_node(
        &mut self,
        node: &TextNode,
        world_origin: [f32; 2],
        world_scale: [f32; 2],
        world_opacity: f32,
        registry: &FontRegistry,
        vfs: &mut Vfs,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sprite_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        out_quads: &mut Vec<TextQuadBatchItem>,
    ) {
        if !node.visible || world_opacity <= 0.0 || node.runs.is_empty() || node.visible_chars == 0
        {
            return;
        }

        let Some(font_key) = self.ensure_font(
            &node.font_name,
            registry,
            vfs,
            device,
            queue,
            sprite_bgl,
            sampler,
        ) else {
            return;
        };
        self.ensure_vector_fallback(vfs, device, queue, sprite_bgl, sampler);

        // Verified `M2DCameraLocator::slot_4` (`0x1404f6c50`): `setOffset(ox, oy)` translates
        // camera by `(-ox, -oy)` while `setCoord`/`setLeft`/`setTop` sets local `(x, y)`.
        let sx = world_scale[0] * node.scale_x;
        let sy = world_scale[1] * node.scale_y;
        let base_x = world_origin[0] + (node.x - node.offset_x) * world_scale[0];
        let base_y = world_origin[1] + (node.y - node.offset_y) * world_scale[1];

        let has_shadow = (node.shadow_color >> 24) > 0
            && (node.shadow_offset[0].abs() > 0.01 || node.shadow_offset[1].abs() > 0.01);
        let shadow_rgba = unpack_argb_strict(node.shadow_color, world_opacity);

        let has_edge = node.edge_width > 0.01;
        let edge_rgba = unpack_argb_opaque_default(node.edge_color, world_opacity);

        for run in &node.runs {
            if run.char_start >= node.visible_chars {
                break;
            }
            let max_chars = (node.visible_chars - run.char_start).min(run.char_count);
            if max_chars == 0 {
                continue;
            }

            let run_px_size = (node.font_size * run.font_scale * sy.abs()).max(6.0);
            let run_color =
                unpack_argb_opaque_default(run.color.unwrap_or(node.color), world_opacity);
            let rx = base_x + run.x * sx;
            let ry = base_y + run.y * sy;
            let spacing = node.letter_spacing * sx;

            // Optional shadow pass
            if has_shadow {
                self.emit_string(
                    &font_key,
                    &run.text,
                    max_chars,
                    rx + node.shadow_offset[0] * sx,
                    ry + node.shadow_offset[1] * sy,
                    run_px_size,
                    spacing,
                    shadow_rgba,
                    queue,
                    out_quads,
                );
            }

            // Optional outline/edge pass (8 cardinal+diagonal offsets)
            if has_edge {
                let e = (node.edge_width * sx.abs()).clamp(0.5, 6.0);
                let d = e * std::f32::consts::FRAC_1_SQRT_2;
                let offsets = [
                    (-e, 0.0),
                    (e, 0.0),
                    (0.0, -e),
                    (0.0, e),
                    (-d, -d),
                    (d, -d),
                    (-d, d),
                    (d, d),
                ];
                for (ox, oy) in offsets {
                    self.emit_string(
                        &font_key,
                        &run.text,
                        max_chars,
                        rx + ox,
                        ry + oy,
                        run_px_size,
                        spacing,
                        edge_rgba,
                        queue,
                        out_quads,
                    );
                }
            }

            // Main glyph pass
            self.emit_string(
                &font_key,
                &run.text,
                max_chars,
                rx,
                ry,
                run_px_size,
                spacing,
                run_color,
                queue,
                out_quads,
            );

            // Optional ruby (furigana) centered above the base run
            if let Some(ruby) = &run.ruby {
                let ruby_chars = ruby.chars().count();
                if ruby_chars > 0 {
                    let ruby_px = (run_px_size * 0.45).max(8.0);
                    let ruby_w = self.measure_width(&font_key, ruby, ruby_px, 0.0);
                    let ruby_x = rx + (run.width * sx - ruby_w) * 0.5;
                    let ruby_y = ry - ruby_px * 1.05;
                    if has_shadow {
                        self.emit_string(
                            &font_key,
                            ruby,
                            ruby_chars,
                            ruby_x + node.shadow_offset[0] * 0.5 * sx,
                            ruby_y + node.shadow_offset[1] * 0.5 * sy,
                            ruby_px,
                            0.0,
                            shadow_rgba,
                            queue,
                            out_quads,
                        );
                    }
                    self.emit_string(
                        &font_key, ruby, ruby_chars, ruby_x, ruby_y, ruby_px, 0.0, run_color,
                        queue, out_quads,
                    );
                }
            }
        }
    }

    fn measure_width(&self, font_key: &str, text: &str, px_size: f32, spacing: f32) -> f32 {
        let mut w = 0.0f32;
        if let Some(vf) = self.vector_fonts.get(font_key) {
            for ch in text.chars() {
                w += vf.font.metrics(ch, px_size).advance_width + spacing;
            }
            return w;
        }
        if let Some(bf) = self.bitmap_fonts.get(font_key) {
            let scale = px_size / bf.max_height.max(1.0);
            if let Ok(parsed) = BitmapFont::parse_bytes(&bf.bytes) {
                for ch in text.chars() {
                    let adv = parsed.glyph(ch).ok().flatten().map_or(px_size * 0.6, |g| {
                        (if g.width > 0.0 { g.width } else { g.w }) * scale
                    });
                    w += adv + spacing;
                }
                return w;
            }
        }
        (text.chars().count() as f32) * (px_size * 0.6 + spacing)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_string(
        &mut self,
        font_key: &str,
        text: &str,
        max_chars: usize,
        start_x: f32,
        top_y: f32,
        px_size: f32,
        spacing: f32,
        color: [f32; 4],
        queue: &wgpu::Queue,
        out_quads: &mut Vec<TextQuadBatchItem>,
    ) {
        let mut pen_x = start_x;
        for ch in text.chars().take(max_chars) {
            if ch == '\t' {
                pen_x += px_size * 2.0 + spacing;
                continue;
            }
            if ch == ' ' || ch == '\u{3000}' {
                let adv = if ch == '\u{3000}' {
                    px_size
                } else {
                    self.space_advance(font_key, px_size)
                };
                pen_x += adv + spacing;
                continue;
            }

            // 1. Vector font path (`fontdue`)
            if self.vector_fonts.contains_key(font_key) {
                if let Some(adv) = self
                    .emit_vector_char(font_key, ch, pen_x, top_y, px_size, color, queue, out_quads)
                {
                    pen_x += adv + spacing;
                    continue;
                }
            }

            // 2. PSB bitmap font path (`textfont12`/`textfont24`)
            if let Some(adv) =
                self.emit_bitmap_char(font_key, ch, pen_x, top_y, px_size, color, out_quads)
            {
                pen_x += adv + spacing;
                continue;
            }

            // 3. Fallback to vector font if bitmap font didn't contain this glyph
            if let Some(fb_key) = self.fallback_vector_key.clone() {
                if let Some(adv) = self
                    .emit_vector_char(&fb_key, ch, pen_x, top_y, px_size, color, queue, out_quads)
                {
                    pen_x += adv + spacing;
                    continue;
                }
            }

            pen_x += (if ch.is_ascii() {
                px_size * 0.55
            } else {
                px_size
            }) + spacing;
        }
    }

    fn space_advance(&self, font_key: &str, px_size: f32) -> f32 {
        if let Some(vf) = self.vector_fonts.get(font_key) {
            return vf
                .font
                .metrics(' ', px_size)
                .advance_width
                .max(px_size * 0.25);
        }
        if let Some(bf) = self.bitmap_fonts.get(font_key) {
            let scale = px_size / bf.max_height.max(1.0);
            if let Ok(parsed) = BitmapFont::parse_bytes(&bf.bytes) {
                if let Ok(Some(g)) = parsed.glyph(' ') {
                    let adv = if g.width > 0.0 { g.width } else { g.w };
                    if adv > 0.0 {
                        return adv * scale;
                    }
                }
            }
        }
        px_size * 0.35
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_bitmap_char(
        &self,
        font_key: &str,
        ch: char,
        pen_x: f32,
        top_y: f32,
        px_size: f32,
        color: [f32; 4],
        out_quads: &mut Vec<TextQuadBatchItem>,
    ) -> Option<f32> {
        let bf = self.bitmap_fonts.get(font_key)?;
        let parsed = BitmapFont::parse_bytes(&bf.bytes).ok()?;
        let gm = parsed.glyph(ch).ok()??;
        let atlas = bf.atlases.get(gm.atlas_id as usize)?;
        let scale = px_size / bf.max_height.max(1.0);
        let adv = (if gm.width > 0.0 { gm.width } else { gm.w }) * scale;
        if gm.w <= 0.0 || gm.h <= 0.0 {
            return Some(adv.max(px_size * 0.35));
        }

        let uv = gm.uv_rect(atlas.width, atlas.height);
        let qw = gm.w * scale;
        let qh = gm.h * scale;
        // Verified `MPSBFont` (`sgre_steam.exe` `0x1404c1dc0`, `0x1404c24f0`, `0x1404c2b00`):
        // - Horizontal origin is `pen_x` (no horizontal `a` bearing); advance is `gm.width * scale`.
        // - `gm.a` is vertical ascent above the baseline (`top = baseline_y - gm.a * scale`).
        let qx = pen_x;
        let baseline_y = top_y + bf.max_height * 0.85 * scale;
        let qy = baseline_y - gm.a * scale;

        out_quads.push(TextQuadBatchItem {
            tex_id: atlas.id,
            bind_group: atlas.bind_group.clone(),
            swizzle: atlas.swizzle,
            verts: make_glyph_quad(qx, qy, qw, qh, uv, color, atlas.swizzle),
        });
        Some(adv)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_vector_char(
        &mut self,
        font_key: &str,
        ch: char,
        pen_x: f32,
        top_y: f32,
        px_size: f32,
        color: [f32; 4],
        queue: &wgpu::Queue,
        out_quads: &mut Vec<TextQuadBatchItem>,
    ) -> Option<f32> {
        let (font_id, ascent) = {
            let vf = self.vector_fonts.get(font_key)?;
            let asc = vf
                .font
                .horizontal_line_metrics(px_size)
                .map_or(px_size * 0.85, |m| m.ascent);
            (vf.id, asc)
        };

        let px_tenths = (px_size * 10.0).round().clamp(10.0, u16::MAX as f32) as u16;
        let cache_key = GlyphCacheKey {
            font_id,
            ch,
            px_tenths,
        };

        let glyph = if let Some(&cached) = self.glyph_cache.get(&cache_key) {
            cached
        } else {
            let (metrics, bitmap) = {
                let vf = self.vector_fonts.get(font_key)?;
                vf.font.rasterize(ch, px_size)
            };
            let packed = self.pack_vector_glyph(metrics, &bitmap, queue);
            self.glyph_cache.insert(cache_key, packed);
            packed
        };

        if glyph.width > 0.0 && glyph.height > 0.0 {
            let qx = (pen_x + glyph.xmin).round();
            let baseline_y = top_y + ascent;
            let qy = (baseline_y - (glyph.ymin + glyph.height)).round();
            out_quads.push(TextQuadBatchItem {
                tex_id: self.atlas_id,
                bind_group: self.atlas_bg.clone(),
                swizzle: TextureSwizzle::A8,
                verts: make_glyph_quad(
                    qx,
                    qy,
                    glyph.width,
                    glyph.height,
                    [glyph.u0, glyph.v0, glyph.u1, glyph.v1],
                    color,
                    TextureSwizzle::A8,
                ),
            });
        }
        Some(glyph.advance)
    }

    fn pack_vector_glyph(
        &mut self,
        metrics: fontdue::Metrics,
        bitmap: &[u8],
        queue: &wgpu::Queue,
    ) -> AtlasGlyph {
        let gw = metrics.width as u32;
        let gh = metrics.height as u32;
        if gw == 0 || gh == 0 || bitmap.len() < (gw as usize) * (gh as usize) {
            return AtlasGlyph {
                u0: 0.0,
                v0: 0.0,
                u1: 0.0,
                v1: 0.0,
                width: 0.0,
                height: 0.0,
                xmin: metrics.xmin as f32,
                ymin: metrics.ymin as f32,
                advance: metrics.advance_width,
            };
        }

        if self.shelf_x + gw + GLYPH_PAD > GLYPH_ATLAS_SIZE {
            self.shelf_x = GLYPH_PAD;
            self.shelf_y += self.shelf_h + GLYPH_PAD;
            self.shelf_h = 0;
        }
        if self.shelf_y + gh + GLYPH_PAD > GLYPH_ATLAS_SIZE {
            // Atlas full: reset shelves and cache cleanly.
            self.glyph_cache.clear();
            self.shelf_x = GLYPH_PAD;
            self.shelf_y = GLYPH_PAD;
            self.shelf_h = 0;
        }

        let ax = self.shelf_x;
        let ay = self.shelf_y;
        self.shelf_x += gw + GLYPH_PAD;
        self.shelf_h = self.shelf_h.max(gh);

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.atlas_tex,
                mip_level: 0,
                origin: wgpu::Origin3d { x: ax, y: ay, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &bitmap[..(gw as usize) * (gh as usize)],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(gw),
                rows_per_image: Some(gh),
            },
            wgpu::Extent3d {
                width: gw,
                height: gh,
                depth_or_array_layers: 1,
            },
        );

        let inv = 1.0 / (GLYPH_ATLAS_SIZE as f32);
        AtlasGlyph {
            u0: (ax as f32) * inv,
            v0: (ay as f32) * inv,
            u1: ((ax + gw) as f32) * inv,
            v1: ((ay + gh) as f32) * inv,
            width: gw as f32,
            height: gh as f32,
            xmin: metrics.xmin as f32,
            ymin: metrics.ymin as f32,
            advance: metrics.advance_width,
        }
    }
}

fn make_glyph_quad(
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    uv: [f32; 4],
    color: [f32; 4],
    swizzle: TextureSwizzle,
) -> [GpuVertex; 4] {
    let flags = [swizzle as u32, 0];
    let add = [0.0; 4];
    [
        GpuVertex {
            pos: [x, y],
            uv: [uv[0], uv[1]],
            color_mul: color,
            color_add: add,
            flags,
        },
        GpuVertex {
            pos: [x + w, y],
            uv: [uv[2], uv[1]],
            color_mul: color,
            color_add: add,
            flags,
        },
        GpuVertex {
            pos: [x + w, y + h],
            uv: [uv[2], uv[3]],
            color_mul: color,
            color_add: add,
            flags,
        },
        GpuVertex {
            pos: [x, y + h],
            uv: [uv[0], uv[3]],
            color_mul: color,
            color_add: add,
            flags,
        },
    ]
}

/// Unpacks an M2LIB ARGB/RGB color (`0xAA_RR_GG_BB`), treating alpha byte `0` as opaque (`1.0`)
/// because M2LIB Squirrel scripts pass 24-bit `0xRRGGBB` colors alongside separate `opacity`.
#[inline]
pub fn unpack_argb_opaque_default(c: u32, opacity: f32) -> [f32; 4] {
    let raw_a = (c >> 24) & 0xff;
    let a = if raw_a == 0 {
        1.0
    } else {
        (raw_a as f32) / 255.0
    };
    [
        ((c >> 16) & 0xff) as f32 / 255.0,
        ((c >> 8) & 0xff) as f32 / 255.0,
        (c & 0xff) as f32 / 255.0,
        (a * opacity).clamp(0.0, 1.0),
    ]
}

/// Unpacks an explicit ARGB color (`0xAA_RR_GG_BB`) honoring alpha `0` as transparent.
#[inline]
pub fn unpack_argb_strict(c: u32, opacity: f32) -> [f32; 4] {
    [
        ((c >> 16) & 0xff) as f32 / 255.0,
        ((c >> 8) & 0xff) as f32 / 255.0,
        (c & 0xff) as f32 / 255.0,
        (((c >> 24) & 0xff) as f32 / 255.0 * opacity).clamp(0.0, 1.0),
    ]
}
