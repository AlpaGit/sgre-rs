//! PSB v4 tiled image (`image_body.bin`) and texture atlas (`motion_body.bin`) loader.
//!
//! M2LIB stores images as PSB v4 (`id = "image"`) containing `imageList` entries, each composed
//! of one or more power-of-2 texture tiles (`BC7`, `L8`, `A8`, or `RGBA8`) referenced via PSB
//! resource chunks. Motion rigs (`id = "motion"`) use the exact same texture surface schema under
//! `source.<name>.texture`.
//!
//! Two output paths are provided:
//! - **GPU-native zero-copy path**: [`PsbImage::tiles`] and [`TextureSurface::raw_bytes`] expose
//!   the raw compressed/single-channel tile bytes directly from the PSB buffer for upload to
//!   `wgpu::TextureFormat::Bc7RgbaUnorm` / `R8Unorm` / `Rgba8Unorm`.
//! - **Software RGBA8 fallback**: [`PsbImage::decode_rgba8`] and
//!   [`TextureSurface::decode_rgba8_into`] decode `BC7` blocks purely in Rust (stack-allocated
//!   4x4 block buffer, clipping out-of-bounds padded blocks) and composite tiles into a caller-owned
//!   RGBA8 canvas buffer.

use m2_archive::{ObjectRef, PsbRef, ValueRef};

use crate::error::{Error, Result};

/// Pixel format of an M2LIB PSB texture tile or atlas.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum TileFormat {
    /// Direct3D BC7 (BPTC) block compression: 16 bytes per 4x4 texel block.
    Bc7,
    /// 8-bit luminance (grayscale), 1 byte per pixel; expands to `[L, L, L, 255]` in RGBA8.
    L8,
    /// 8-bit alpha mask, 1 byte per pixel; expands to `[255, 255, 255, A]` in RGBA8.
    A8,
    /// Uncompressed 32-bit RGBA8, 4 bytes per pixel.
    Rgba8,
}

impl TileFormat {
    /// Parses an M2LIB PSB texture `type` string (for example `"BC7"`, `"L8"`, `"A8"`).
    ///
    /// # Errors
    /// Returns [`Error::UnknownTextureFormat`] if `s` is not a recognised format name.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "BC7" => Ok(Self::Bc7),
            "L8" => Ok(Self::L8),
            "A8" => Ok(Self::A8),
            "RGBA8" | "RGBA8888" => Ok(Self::Rgba8),
            other => Err(Error::UnknownTextureFormat(other.to_owned())),
        }
    }

    /// Returns `true` for 4x4 block-compressed formats (`BC7`).
    #[inline]
    pub const fn is_block_compressed(self) -> bool {
        matches!(self, Self::Bc7)
    }

    /// Computes the exact byte length required for a `width x height` texture of this format.
    pub fn expected_byte_len(self, width: u32, height: u32) -> Option<usize> {
        let w = usize::try_from(width).ok()?;
        let h = usize::try_from(height).ok()?;
        match self {
            Self::Bc7 => {
                let bx = w.checked_add(3)? / 4;
                let by = h.checked_add(3)? / 4;
                bx.checked_mul(by)?.checked_mul(16)
            }
            Self::L8 | Self::A8 => w.checked_mul(h),
            Self::Rgba8 => w.checked_mul(h)?.checked_mul(4),
        }
    }

    /// Returns the bytes per row (or per block-row for `BC7`) for GPU texture uploads.
    pub fn bytes_per_row(self, width: u32) -> Option<u32> {
        match self {
            Self::Bc7 => width.checked_add(3)?.checked_div(4)?.checked_mul(16),
            Self::L8 | Self::A8 => Some(width),
            Self::Rgba8 => width.checked_mul(4),
        }
    }
}

/// Identifies which PSB chunk table holds a texture's raw bytes.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum ChunkRef {
    /// Standard PSB resource chunk (`chunks[idx]`).
    Chunk(u32),
    /// PSB v4 extra resource chunk (`extra_chunks[idx]`).
    ExtraChunk(u32),
}

impl ChunkRef {
    /// Resolves the referenced byte slice inside `psb` without copying.
    ///
    /// # Errors
    /// Propagates any out-of-bounds PSB chunk error.
    pub fn resolve(self, psb: PsbRef<'_>) -> Result<&[u8]> {
        match self {
            Self::Chunk(idx) => Ok(psb.get_chunk(idx)?),
            Self::ExtraChunk(idx) => Ok(psb.get_extra_chunk(idx)?),
        }
    }
}

/// Zero-copy view over a single PSB texture surface (`width`, `height`, `type`, `pixel`).
///
/// Shared by tiled images (`image_body.bin`), motion atlases (`motion_body.bin`), and bitmap font
/// atlases (`font_body.bin`).
///
/// `Copy` because all fields are primitives and one borrowed byte slice into the PSB buffer.
#[derive(Debug, Copy, Clone)]
pub struct TextureSurface<'a> {
    /// Allocated texture width in pixels (usually power-of-2 or multiple of 4).
    pub width: u32,
    /// Allocated texture height in pixels.
    pub height: u32,
    /// Active (unpadded) content width in pixels (`<= width` in valid assets).
    pub truncated_width: u32,
    /// Active (unpadded) content height in pixels (`<= height` in valid assets).
    pub truncated_height: u32,
    /// Pixel / block-compression format.
    pub format: TileFormat,
    /// Source chunk index inside the parent PSB.
    pub chunk: ChunkRef,
    /// Borrowed raw pixel bytes ready for direct GPU upload or CPU decoding.
    pub raw_bytes: &'a [u8],
}

impl<'a> TextureSurface<'a> {
    /// Parses and validates a PSB texture object (`{ width, height, type, pixel, ... }`).
    ///
    /// # Errors
    /// Returns an error if required fields are missing, the format is unknown, the chunk index is
    /// out of bounds, or the raw byte length does not match `format` and `width x height`.
    pub fn from_psb_object(obj: ObjectRef<'a>) -> Result<Self> {
        let width =
            get_u32(obj, "width")?.ok_or(Error::InvalidImage("texture surface missing `width`"))?;
        let height = get_u32(obj, "height")?
            .ok_or(Error::InvalidImage("texture surface missing `height`"))?;
        let truncated_width = get_u32(obj, "truncated_width")?.unwrap_or(width);
        let truncated_height = get_u32(obj, "truncated_height")?.unwrap_or(height);

        let format_str = obj
            .get("type")?
            .and_then(|v| v.as_str())
            .ok_or(Error::InvalidImage("texture surface missing `type`"))?;
        let format = TileFormat::parse(format_str)?;

        let pixel_val = obj
            .get("pixel")?
            .ok_or(Error::InvalidImage("texture surface missing `pixel`"))?;
        let (chunk, raw_bytes) = match pixel_val {
            ValueRef::Resource(idx) => (ChunkRef::Chunk(idx), obj.psb().get_chunk(idx)?),
            ValueRef::ExtraResource(idx) => {
                (ChunkRef::ExtraChunk(idx), obj.psb().get_extra_chunk(idx)?)
            }
            _ => {
                return Err(Error::InvalidImage(
                    "texture surface `pixel` is not a resource chunk",
                ));
            }
        };

        let expected = format
            .expected_byte_len(width, height)
            .ok_or(Error::InvalidImage("texture dimensions overflow"))?;
        if raw_bytes.len() != expected {
            return Err(Error::TextureDataSizeMismatch {
                format,
                width,
                height,
                expected,
                actual: raw_bytes.len(),
            });
        }

        Ok(Self {
            width,
            height,
            truncated_width,
            truncated_height,
            format,
            chunk,
            raw_bytes,
        })
    }

    /// Returns the raw texture bytes without copying (GPU-native path).
    #[inline]
    pub const fn raw_bytes(&self) -> &'a [u8] {
        self.raw_bytes
    }

    /// Decodes the active area (`truncated_width x truncated_height`, clamped to `width x height`)
    /// into `out` as tightly packed RGBA8 (`4` bytes per pixel), reusing `out`'s allocation.
    ///
    /// # Errors
    /// Returns an error if the output size overflows or BC7 decoding fails.
    pub fn decode_rgba8_into(&self, out: &mut Vec<u8>) -> Result<()> {
        let out_w = self.truncated_width.min(self.width);
        let out_h = self.truncated_height.min(self.height);
        self.decode_region_rgba8_into(out_w, out_h, out)
    }

    /// Decodes the full `width x height` surface into `out` as tightly packed RGBA8, reusing
    /// `out`'s allocation.
    ///
    /// # Errors
    /// Returns an error if the output size overflows or BC7 decoding fails.
    pub fn decode_full_rgba8_into(&self, out: &mut Vec<u8>) -> Result<()> {
        self.decode_region_rgba8_into(self.width, self.height, out)
    }

    fn decode_region_rgba8_into(&self, out_w: u32, out_h: u32, out: &mut Vec<u8>) -> Result<()> {
        let byte_len = rgba8_canvas_len(out_w, out_h)?;
        out.clear();
        out.resize(byte_len, 0);
        blit_surface_rgba8(self, 0, 0, out_w, out_h, out)
    }
}

/// One placed texture tile belonging to a [`PsbImage`].
///
/// `Copy` because all fields are primitives plus a zero-copy [`TextureSurface`].
#[derive(Debug, Copy, Clone)]
pub struct ImageTile<'a> {
    /// X placement on the logical image canvas (in pixels).
    pub left: i32,
    /// Y placement on the logical image canvas (in pixels).
    pub top: i32,
    /// Placed tile width on the logical canvas (in pixels).
    pub width: u32,
    /// Placed tile height on the logical canvas (in pixels).
    pub height: u32,
    /// Underlying texture surface containing format and raw bytes.
    pub surface: TextureSurface<'a>,
}

impl<'a> ImageTile<'a> {
    /// Returns the tile's pixel format.
    #[inline]
    pub const fn format(&self) -> TileFormat {
        self.surface.format
    }

    /// Returns the tile's PSB chunk reference.
    #[inline]
    pub const fn chunk(&self) -> ChunkRef {
        self.surface.chunk
    }

    /// Returns the raw texture bytes for direct GPU upload.
    #[inline]
    pub const fn raw_bytes(&self) -> &'a [u8] {
        self.surface.raw_bytes
    }
}

/// Logical image entry from a PSB v4 `imageList` (such as a CG, background, UI element, or mask).
#[derive(Debug)]
pub struct PsbImage<'a> {
    /// Image label recorded in the PSB (empty string if omitted).
    pub label: &'a str,
    /// Logical canvas width in pixels.
    pub width: u32,
    /// Logical canvas height in pixels.
    pub height: u32,
    /// Optional origin X offset in pixels (0 when not present in PSB).
    pub origin_x: i32,
    /// Optional origin Y offset in pixels (0 when not present in PSB).
    pub origin_y: i32,
    // Small vector (typically 1-4 tiles) built once when parsing the PSB image header.
    tiles: Vec<ImageTile<'a>>,
}

impl<'a> PsbImage<'a> {
    /// Returns the slice of raw texture tiles for direct GPU upload (zero CPU decoding).
    #[inline]
    pub fn tiles(&self) -> &[ImageTile<'a>] {
        &self.tiles
    }

    /// Decodes and composites all tiles onto a single tightly packed RGBA8 canvas of size
    /// `self.width * self.height * 4`, reusing `out`'s buffer.
    ///
    /// Out-of-bounds padded regions on power-of-2 tiles are clipped before decoding (including
    /// skipping entire BC7 blocks that fall completely outside the logical canvas).
    ///
    /// # Errors
    /// Returns an error if the canvas byte size overflows or BC7 decoding fails.
    pub fn decode_rgba8(&self, out: &mut Vec<u8>) -> Result<()> {
        let byte_len = rgba8_canvas_len(self.width, self.height)?;
        out.clear();
        out.resize(byte_len, 0);
        if self.width == 0 || self.height == 0 {
            return Ok(());
        }
        for tile in &self.tiles {
            blit_surface_rgba8(
                &tile.surface,
                tile.left,
                tile.top,
                self.width,
                self.height,
                out,
            )?;
        }
        Ok(())
    }

    /// Constructs a [`PsbImage`] directly from tiles (useful for programmatic assembly and tests).
    pub fn from_parts(
        label: &'a str,
        width: u32,
        height: u32,
        origin_x: i32,
        origin_y: i32,
        tiles: Vec<ImageTile<'a>>,
    ) -> Self {
        Self {
            label,
            width,
            height,
            origin_x,
            origin_y,
            tiles,
        }
    }
}

/// Parsed PSB v4 `id = "image"` document containing zero or more [`PsbImage`] entries.
#[derive(Debug)]
pub struct PsbImageSet<'a> {
    /// Document-level label string.
    pub label: &'a str,
    // Built once on parse; typically 0 (placeholder) or 1 image per file in `image_body.bin`.
    images: Vec<PsbImage<'a>>,
}

impl<'a> PsbImageSet<'a> {
    /// Parses a PSB v4 `image` document from raw PSB bytes.
    ///
    /// # Errors
    /// Returns an error if the PSB is invalid, `id` is not `"image"`, or any tile is malformed.
    pub fn parse_bytes(data: &'a [u8]) -> Result<Self> {
        let psb = PsbRef::parse(data)?;
        Self::parse(psb)
    }

    /// Parses a PSB v4 `image` document from an already-parsed [`PsbRef`].
    ///
    /// # Errors
    /// Returns an error if `id` is not `"image"`, `imageList` is missing, or any tile is malformed.
    pub fn parse(psb: PsbRef<'a>) -> Result<Self> {
        let root = psb.root_object()?;
        let id = root.get("id")?.and_then(|v| v.as_str());
        if id != Some("image") {
            return Err(Error::InvalidImage("PSB root `id` is not `image`"));
        }
        let label = root.get("label")?.and_then(|v| v.as_str()).unwrap_or("");
        let list = root
            .get("imageList")?
            .and_then(|v| v.as_list())
            .ok_or(Error::InvalidImage("missing or non-list `imageList`"))?;

        // Pre-sized to `imageList.len()` (0 or 1 in SGRE) once at parse time.
        let mut images = Vec::with_capacity(list.len());
        for item in list.iter() {
            let img_obj = item?
                .as_object()
                .ok_or(Error::InvalidImage("`imageList` entry is not an object"))?;
            images.push(parse_psb_image(img_obj)?);
        }

        Ok(Self { label, images })
    }

    /// Returns all parsed images in `imageList`.
    #[inline]
    pub fn images(&self) -> &[PsbImage<'a>] {
        &self.images
    }

    /// Returns the first image in `imageList`, if any.
    #[inline]
    pub fn first(&self) -> Option<&PsbImage<'a>> {
        self.images.first()
    }
}

/// Named texture atlas extracted from a PSB v4 motion rig (`motion_body.bin`).
#[derive(Debug)]
pub struct MotionAtlas<'a> {
    /// Source key inside the motion PSB's `source` table (for example `"tex#000"` or `"#mask"`).
    pub name: String,
    /// Zero-copy texture surface view.
    pub surface: TextureSurface<'a>,
}

/// Visits every texture atlas in a PSB v4 motion document (`id = "motion"`) without allocating a
/// `String` per entry.
///
/// # Errors
/// Returns an error if the PSB is not a motion document or any texture surface is malformed.
pub fn for_each_motion_atlas<'a, F>(psb: PsbRef<'a>, mut f: F) -> Result<()>
where
    F: FnMut(&str, TextureSurface<'a>) -> Result<()>,
{
    let root = psb.root_object()?;
    let id = root.get("id")?.and_then(|v| v.as_str());
    if id != Some("motion") {
        return Err(Error::InvalidImage("PSB root `id` is not `motion`"));
    }
    let Some(source) = root.get("source")?.and_then(|v| v.as_object()) else {
        return Ok(());
    };
    let mut name_buf = String::new();
    for slot in 0..source.len() {
        let Some((name_id, val)) = source.entry_by_slot(slot)? else {
            continue;
        };
        let Some(entry_obj) = val.as_object() else {
            continue;
        };
        let Some(tex_obj) = entry_obj.get("texture")?.and_then(|v| v.as_object()) else {
            continue;
        };
        psb.resolve_name_into(name_id, &mut name_buf)?;
        let surface = TextureSurface::from_psb_object(tex_obj)?;
        f(&name_buf, surface)?;
    }
    Ok(())
}

/// Parses and returns all texture atlases from a PSB v4 motion document (`id = "motion"`).
///
/// For zero-allocation iteration, prefer [`for_each_motion_atlas`].
///
/// # Errors
/// Returns an error if the PSB is not a motion document or any texture surface is malformed.
pub fn parse_motion_atlases(psb: PsbRef<'_>) -> Result<Vec<MotionAtlas<'_>>> {
    // Allocates one Vec of atlases (typically 1-8 per motion rig) for callers needing random access.
    let mut atlases = Vec::new();
    for_each_motion_atlas(psb, |name, surface| {
        atlases.push(MotionAtlas {
            name: name.to_owned(),
            surface,
        });
        Ok(())
    })?;
    Ok(atlases)
}

fn parse_psb_image<'a>(img_obj: ObjectRef<'a>) -> Result<PsbImage<'a>> {
    let label = img_obj.get("label")?.and_then(|v| v.as_str()).unwrap_or("");
    let width = get_u32(img_obj, "width")?.ok_or(Error::InvalidImage("image missing `width`"))?;
    let height =
        get_u32(img_obj, "height")?.ok_or(Error::InvalidImage("image missing `height`"))?;
    let origin_x = get_i32(img_obj, "originX")?.unwrap_or(0);
    let origin_y = get_i32(img_obj, "originY")?.unwrap_or(0);

    let tex_list = img_obj
        .get("texture")?
        .and_then(|v| v.as_list())
        .ok_or(Error::InvalidImage("image missing `texture` tile list"))?;

    // Pre-sized to tile count (typically 1-4) once at parse time.
    let mut tiles = Vec::with_capacity(tex_list.len());
    for item in tex_list.iter() {
        let tile_obj = item?
            .as_object()
            .ok_or(Error::InvalidImage("texture tile entry is not an object"))?;
        let left = get_i32(tile_obj, "left")?.unwrap_or(0);
        let top = get_i32(tile_obj, "top")?.unwrap_or(0);
        let surface_obj = tile_obj
            .get("image")?
            .and_then(|v| v.as_object())
            .ok_or(Error::InvalidImage("texture tile missing `image` surface"))?;
        let surface = TextureSurface::from_psb_object(surface_obj)?;
        let tile_w = get_u32(tile_obj, "width")?.unwrap_or(surface.width);
        let tile_h = get_u32(tile_obj, "height")?.unwrap_or(surface.height);

        tiles.push(ImageTile {
            left,
            top,
            width: tile_w,
            height: tile_h,
            surface,
        });
    }

    Ok(PsbImage {
        label,
        width,
        height,
        origin_x,
        origin_y,
        tiles,
    })
}

fn rgba8_canvas_len(width: u32, height: u32) -> Result<usize> {
    usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .and_then(|px| px.checked_mul(4))
        .ok_or(Error::InvalidImage("RGBA8 canvas size overflow"))
}

/// Blits one [`TextureSurface`] placed at `(dst_left, dst_top)` onto an RGBA8 canvas of
/// `(canvas_w, canvas_h)`, clipping to the visible intersection with zero heap allocation.
fn blit_surface_rgba8(
    surface: &TextureSurface<'_>,
    dst_left: i32,
    dst_top: i32,
    canvas_w: u32,
    canvas_h: u32,
    out: &mut [u8],
) -> Result<()> {
    let cw = i64::from(canvas_w);
    let ch = i64::from(canvas_h);
    let dl = i64::from(dst_left);
    let dt = i64::from(dst_top);
    let sw = i64::from(surface.width);
    let sh = i64::from(surface.height);

    // Compute visible intersection in canvas coordinates.
    let dst_x0 = dl.max(0);
    let dst_y0 = dt.max(0);
    let dst_x1 = (dl + sw).min(cw);
    let dst_y1 = (dt + sh).min(ch);
    if dst_x0 >= dst_x1 || dst_y0 >= dst_y1 {
        return Ok(());
    }

    let src_x0 = (dst_x0 - dl) as usize;
    let src_y0 = (dst_y0 - dt) as usize;
    let src_x1 = (dst_x1 - dl) as usize;
    let src_y1 = (dst_y1 - dt) as usize;
    let dst_x0_u = dst_x0 as usize;
    let dst_y0_u = dst_y0 as usize;
    let canvas_stride = (canvas_w as usize) * 4;
    let src_w = surface.width as usize;

    match surface.format {
        TileFormat::Bc7 => {
            let blocks_x = src_w.div_ceil(4);
            let start_bx = src_x0 / 4;
            let end_bx = src_x1.div_ceil(4);
            let start_by = src_y0 / 4;
            let end_by = src_y1.div_ceil(4);

            // Stack-allocated 4x4 decoded BGRA block buffer: zero heap allocations per tile/block.
            let mut block_bgra = [0u32; 16];

            for by in start_by..end_by {
                let block_sy0 = by * 4;
                let row_start = src_y0.saturating_sub(block_sy0);
                let row_end = (src_y1 - block_sy0).min(4);

                for bx in start_bx..end_bx {
                    let block_idx = by * blocks_x + bx;
                    let byte_off = block_idx * 16;
                    let block_bytes = surface
                        .raw_bytes
                        .get(byte_off..byte_off + 16)
                        .ok_or(Error::InvalidImage("BC7 block out of bounds"))?;
                    texture2ddecoder::decode_bc7_block(block_bytes, &mut block_bgra);

                    let block_sx0 = bx * 4;
                    let col_start = src_x0.saturating_sub(block_sx0);
                    let col_end = (src_x1 - block_sx0).min(4);

                    for py in row_start..row_end {
                        let dy = dst_y0_u + (block_sy0 + py - src_y0);
                        let dx = dst_x0_u + (block_sx0 + col_start - src_x0);
                        let dst_row_off = dy * canvas_stride + dx * 4;
                        let src_row_off = py * 4;

                        for px in col_start..col_end {
                            // `texture2ddecoder::color` packs `[b, g, r, a]` as little-endian u32.
                            let [b, g, r, a] = block_bgra[src_row_off + px].to_le_bytes();
                            let off = dst_row_off + (px - col_start) * 4;
                            out[off] = r;
                            out[off + 1] = g;
                            out[off + 2] = b;
                            out[off + 3] = a;
                        }
                    }
                }
            }
        }
        TileFormat::L8 => {
            let copy_w = src_x1 - src_x0;
            for row in 0..(src_y1 - src_y0) {
                let src_row = &surface.raw_bytes[(src_y0 + row) * src_w + src_x0..][..copy_w];
                let dst_off = (dst_y0_u + row) * canvas_stride + dst_x0_u * 4;
                let dst_row = &mut out[dst_off..dst_off + copy_w * 4];
                for (dst_px, &lum) in dst_row.chunks_exact_mut(4).zip(src_row) {
                    dst_px[0] = lum;
                    dst_px[1] = lum;
                    dst_px[2] = lum;
                    dst_px[3] = 255;
                }
            }
        }
        TileFormat::A8 => {
            let copy_w = src_x1 - src_x0;
            for row in 0..(src_y1 - src_y0) {
                let src_row = &surface.raw_bytes[(src_y0 + row) * src_w + src_x0..][..copy_w];
                let dst_off = (dst_y0_u + row) * canvas_stride + dst_x0_u * 4;
                let dst_row = &mut out[dst_off..dst_off + copy_w * 4];
                for (dst_px, &alpha) in dst_row.chunks_exact_mut(4).zip(src_row) {
                    dst_px[0] = 255;
                    dst_px[1] = 255;
                    dst_px[2] = 255;
                    dst_px[3] = alpha;
                }
            }
        }
        TileFormat::Rgba8 => {
            let copy_bytes = (src_x1 - src_x0) * 4;
            let src_stride = src_w * 4;
            for row in 0..(src_y1 - src_y0) {
                let src_off = (src_y0 + row) * src_stride + src_x0 * 4;
                let dst_off = (dst_y0_u + row) * canvas_stride + dst_x0_u * 4;
                out[dst_off..dst_off + copy_bytes]
                    .copy_from_slice(&surface.raw_bytes[src_off..src_off + copy_bytes]);
            }
        }
    }

    Ok(())
}

/// Reads a numeric PSB field (Int, Float, or Double) as `u32`, truncating exact floats used by M2
/// (such as `2048f` for tile dimensions).
fn get_u32(obj: ObjectRef<'_>, key: &str) -> Result<Option<u32>> {
    let Some(val) = obj.get(key)? else {
        return Ok(None);
    };
    match val {
        ValueRef::Int(v) => u32::try_from(v)
            .map(Some)
            .map_err(|_| Error::InvalidImage("negative or overflowing u32 field")),
        ValueRef::Float(f) if f.is_finite() && f >= 0.0 && f <= u32::MAX as f32 => {
            Ok(Some(f.round() as u32))
        }
        ValueRef::Double(d) if d.is_finite() && d >= 0.0 && d <= u32::MAX as f64 => {
            Ok(Some(d.round() as u32))
        }
        _ => Err(Error::InvalidImage("expected non-negative numeric field")),
    }
}

/// Reads a numeric PSB field (Int, Float, or Double) as `i32`.
fn get_i32(obj: ObjectRef<'_>, key: &str) -> Result<Option<i32>> {
    let Some(val) = obj.get(key)? else {
        return Ok(None);
    };
    match val {
        ValueRef::Int(v) => i32::try_from(v)
            .map(Some)
            .map_err(|_| Error::InvalidImage("overflowing i32 field")),
        ValueRef::Float(f) if f.is_finite() && f >= i32::MIN as f32 && f <= i32::MAX as f32 => {
            Ok(Some(f.round() as i32))
        }
        ValueRef::Double(d) if d.is_finite() && d >= i32::MIN as f64 && d <= i32::MAX as f64 => {
            Ok(Some(d.round() as i32))
        }
        _ => Err(Error::InvalidImage("expected numeric field")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_bc7_mode6_solid_block(r: u8, g: u8, b: u8, a: u8) -> [u8; 16] {
        // BC7 Mode 6: bit 0..=6 = 0b1000000 (6 zero bits then 1), then 7-bit endpoints R0,R1,G0,G1,B0,B1,A0,A1,
        // p0, p1, and 63 bits of zero indices (selecting endpoint 0 everywhere).
        let mut bits: u128 = 1u128 << 6;
        let mut pos = 7u32;
        let mut push = |val: u8, n: u32| {
            bits |= u128::from(val) << pos;
            pos += n;
        };
        let r7 = r >> 1;
        let g7 = g >> 1;
        let b7 = b >> 1;
        let a7 = a >> 1;
        let p0 = r & 1; // works cleanly when r,g,b,a share LSB
        push(r7, 7);
        push(r7, 7);
        push(g7, 7);
        push(g7, 7);
        push(b7, 7);
        push(b7, 7);
        push(a7, 7);
        push(a7, 7);
        push(p0, 1);
        push(p0, 1);
        bits.to_le_bytes()
    }

    #[test]
    fn tile_assembly_l8_a8_and_bc7_with_logical_cropping() {
        // 1. L8 tile (4x4) placed at (0, 0) + A8 tile (4x4) placed at (4, 0), cropped to logical 6x3.
        let l8_bytes: [u8; 16] = [
            10, 20, 30, 40, // row 0
            50, 60, 70, 80, // row 1
            90, 100, 110, 120, // row 2
            130, 140, 150, 160, // row 3 (cropped out!)
        ];
        let a8_bytes: [u8; 16] = [
            11, 22, 33, 44, // row 0 (cols 2,3 cropped out!)
            55, 66, 77, 88, // row 1
            99, 111, 122, 133, // row 2
            144, 155, 166, 177, // row 3 (cropped out!)
        ];
        let tile_l8 = ImageTile {
            left: 0,
            top: 0,
            width: 4,
            height: 4,
            surface: TextureSurface {
                width: 4,
                height: 4,
                truncated_width: 4,
                truncated_height: 4,
                format: TileFormat::L8,
                chunk: ChunkRef::Chunk(0),
                raw_bytes: &l8_bytes,
            },
        };
        let tile_a8 = ImageTile {
            left: 4,
            top: 0,
            width: 4,
            height: 4,
            surface: TextureSurface {
                width: 4,
                height: 4,
                truncated_width: 4,
                truncated_height: 4,
                format: TileFormat::A8,
                chunk: ChunkRef::Chunk(1),
                raw_bytes: &a8_bytes,
            },
        };
        let img = PsbImage::from_parts("mixed", 6, 3, 0, 0, vec![tile_l8, tile_a8]);
        let mut rgba = Vec::new();
        img.decode_rgba8(&mut rgba).unwrap();
        assert_eq!(rgba.len(), 6 * 3 * 4);

        // Pixel (2, 1) from L8 tile = 70
        let off_l8 = (6 + 2) * 4;
        assert_eq!(&rgba[off_l8..off_l8 + 4], &[70, 70, 70, 255]);
        // Pixel (5, 2) from A8 tile = a8[2*4 + 1] = 111
        let off_a8 = (2 * 6 + 5) * 4;
        assert_eq!(&rgba[off_a8..off_a8 + 4], &[255, 255, 255, 111]);

        // 2. BC7 8x8 tile (4 blocks) cropped to logical 5x6, verifying R/G/B/A channel order (not BGRA!).
        let block_tl = make_bc7_mode6_solid_block(0xfe, 0x20, 0x40, 0xc0);
        let block_tr = make_bc7_mode6_solid_block(0x10, 0xee, 0x30, 0x80);
        let block_bl = make_bc7_mode6_solid_block(0x20, 0x30, 0xf0, 0xfe);
        let block_br = make_bc7_mode6_solid_block(0xaa, 0xbb, 0xcc, 0xdd);
        let mut bc7_data = Vec::with_capacity(64);
        bc7_data.extend_from_slice(&block_tl);
        bc7_data.extend_from_slice(&block_tr);
        bc7_data.extend_from_slice(&block_bl);
        bc7_data.extend_from_slice(&block_br);

        let tile_bc7 = ImageTile {
            left: 0,
            top: 0,
            width: 8,
            height: 8,
            surface: TextureSurface {
                width: 8,
                height: 8,
                truncated_width: 8,
                truncated_height: 8,
                format: TileFormat::Bc7,
                chunk: ChunkRef::Chunk(0),
                raw_bytes: &bc7_data,
            },
        };
        let bc7_img = PsbImage::from_parts("bc7_crop", 5, 6, 0, 0, vec![tile_bc7]);
        bc7_img.decode_rgba8(&mut rgba).unwrap();
        assert_eq!(rgba.len(), 5 * 6 * 4);

        // Top-left (0, 0): R=0xfe, G=0x20, B=0x40, A=0xc0 (proves R and B are NOT swapped!)
        assert_eq!(&rgba[0..4], &[0xfe, 0x20, 0x40, 0xc0]);
        // Top-right visible column (4, 0) from block_tr: R=0x10, G=0xee, B=0x30, A=0x80
        let off_tr = 4 * 4;
        assert_eq!(&rgba[off_tr..off_tr + 4], &[0x10, 0xee, 0x30, 0x80]);
        // Bottom-left visible row (1, 5) from block_bl: R=0x20, G=0x30, B=0xf0, A=0xfe
        let off_bl = (5 * 5 + 1) * 4;
        assert_eq!(&rgba[off_bl..off_bl + 4], &[0x20, 0x30, 0xf0, 0xfe]);
        // Bottom-right visible corner (4, 5) from block_br (exact values within 1 bit due to shared p-bit)
        let off_br = (5 * 5 + 4) * 4;
        assert!((rgba[off_br] as i16 - 0xaa).abs() <= 1);
        assert!((rgba[off_br + 1] as i16 - 0xbb).abs() <= 1);
        assert!((rgba[off_br + 2] as i16 - 0xcc).abs() <= 1);
        assert!((rgba[off_br + 3] as i16 - 0xdd).abs() <= 1);
    }
}
