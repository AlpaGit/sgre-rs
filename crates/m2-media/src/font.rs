//! Vector font (OTF/TTF) and PSB v4 bitmap font (`textfont12` / `textfont24`) loaders.
//!
//! In `font_body.bin` (12 entries):
//! - 10 entries are raw OpenType (`OTTO`) or TrueType (`\x00\x01\x00\x00`) vector font files.
//! - 2 entries (`textfont12` and `textfont24`) are PSB v4 documents (`id = "font"`) containing:
//!   - `source`: list of texture atlases (1 `A8` atlas: 1024x1024 for `textfont12`, 2048x2048 for
//!     `textfont24`).
//!   - `code`: object mapping UTF-8 character strings (4,059 glyphs) to glyph metrics and atlas
//!     rectangles (`x`, `y`, `w`, `h`, `width`, `height`, `a`, `b`, `d`, `id`).
//!
//! [`BitmapFont`] borrows directly from the PSB buffer and resolves glyphs via the PSB's
//! compressed double-array trie with zero per-glyph heap allocation.

use m2_archive::{MAGIC_PSB, ObjectRef, PsbRef, ValueRef};

use crate::error::{Error, Result};
use crate::image::TextureSurface;

/// Four-byte OpenType CFF sfnt header signature (`"OTTO"`).
pub const MAGIC_OTF: [u8; 4] = *b"OTTO";
/// Four-byte TrueType sfnt header signature (`0x00010000`).
pub const MAGIC_TTF: [u8; 4] = [0x00, 0x01, 0x00, 0x00];
/// Alternate Apple TrueType sfnt signature (`"true"`).
pub const MAGIC_TRUE: [u8; 4] = *b"true";

/// Outline format of a vector font resource.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum VectorFontFormat {
    /// OpenType CFF (`OTTO`).
    OpenType,
    /// TrueType (`\x00\x01\x00\x00` or `true`).
    TrueType,
}

/// Zero-copy view over a raw OTF or TTF vector font file.
///
/// `Copy` because it consists of a format tag and one borrowed byte slice.
#[derive(Debug, Copy, Clone)]
pub struct VectorFont<'a> {
    /// Detected outline container format.
    pub format: VectorFontFormat,
    /// Raw sfnt bytes ready to pass to a font rasteriser (such as `fontdue` or `swash`).
    pub bytes: &'a [u8],
}

impl<'a> VectorFont<'a> {
    /// Validates the 4-byte sfnt header of `data` and returns a zero-copy [`VectorFont`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidFont`] if `data` is shorter than 12 bytes (sfnt offset table) or
    /// does not start with a recognised OTF/TTF magic signature.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.len() < 12 {
            return Err(Error::InvalidFont(
                "vector font shorter than 12-byte sfnt header",
            ));
        }
        let magic = [data[0], data[1], data[2], data[3]];
        let format = match magic {
            MAGIC_OTF => VectorFontFormat::OpenType,
            MAGIC_TTF | MAGIC_TRUE => VectorFontFormat::TrueType,
            _ => {
                return Err(Error::InvalidFont(
                    "unrecognised vector font sfnt signature",
                ));
            }
        };
        Ok(Self {
            format,
            bytes: data,
        })
    }
}

/// Atlas coordinates and layout metrics for one glyph in a [`BitmapFont`].
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct GlyphMetrics {
    /// Index into [`BitmapFont::atlases`] (`id` in PSB).
    pub atlas_id: u32,
    /// Left pixel coordinate of the glyph bitmap inside the atlas (`x`).
    pub x: f32,
    /// Top pixel coordinate of the glyph bitmap inside the atlas (`y`).
    pub y: f32,
    /// Pixel width of the glyph bitmap inside the atlas (`w`).
    pub w: f32,
    /// Pixel height of the glyph bitmap inside the atlas (`h`).
    pub h: f32,
    /// Logical horizontal advance / glyph cell width (`width`).
    pub width: f32,
    /// Logical glyph cell height (`height`).
    pub height: f32,
    /// M2 vertical offset / ascent parameter (`a`).
    pub a: f32,
    /// M2 baseline metric (`b`).
    pub b: f32,
    /// M2 descent / total vertical extent metric (`d`).
    pub d: f32,
}

impl GlyphMetrics {
    /// Computes normalized `[u0, v0, u1, v1]` texture coordinates for an atlas of
    /// `(atlas_width, atlas_height)` pixels.
    #[inline]
    pub fn uv_rect(&self, atlas_width: u32, atlas_height: u32) -> [f32; 4] {
        let inv_w = if atlas_width > 0 {
            1.0 / (atlas_width as f32)
        } else {
            0.0
        };
        let inv_h = if atlas_height > 0 {
            1.0 / (atlas_height as f32)
        } else {
            0.0
        };
        [
            self.x * inv_w,
            self.y * inv_h,
            (self.x + self.w) * inv_w,
            (self.y + self.h) * inv_h,
        ]
    }
}

/// Zero-copy PSB v4 bitmap font (`textfont12`, `textfont24`).
///
/// Glyph lookups query the PSB's compressed double-array trie directly without materialising a
/// `HashMap` over all 4,059 glyphs.
#[derive(Debug)]
pub struct BitmapFont<'a> {
    /// Font project label recorded in the PSB.
    pub label: &'a str,
    /// Minimum glyph width in pixels (`minWidth`).
    pub min_width: u32,
    /// Maximum glyph width in pixels (`maxWidth`).
    pub max_width: u32,
    /// Minimum glyph height in pixels (`minHeight`).
    pub min_height: u32,
    /// Maximum glyph height in pixels (`maxHeight`).
    pub max_height: u32,
    code_obj: ObjectRef<'a>,
    // Typically 1 `A8` atlas surface, parsed once at load time.
    atlases: Vec<TextureSurface<'a>>,
}

impl<'a> BitmapFont<'a> {
    /// Parses a PSB v4 bitmap font from raw PSB bytes.
    ///
    /// # Errors
    /// Returns an error if the PSB is invalid, `id` is not `"font"`, or any atlas surface is
    /// malformed.
    pub fn parse_bytes(data: &'a [u8]) -> Result<Self> {
        let psb = PsbRef::parse(data)?;
        Self::parse(psb)
    }

    /// Parses a PSB v4 bitmap font from an already-parsed [`PsbRef`].
    ///
    /// # Errors
    /// Returns an error if `id` is not `"font"`, `code` or `source` is missing, or any atlas
    /// surface is invalid.
    pub fn parse(psb: PsbRef<'a>) -> Result<Self> {
        let root = psb.root_object()?;
        let id = root.get("id")?.and_then(|v| v.as_str());
        if id != Some("font") {
            return Err(Error::InvalidFont("PSB root `id` is not `font`"));
        }

        let label = root.get("label")?.and_then(|v| v.as_str()).unwrap_or("");
        let min_width = get_u32(root, "minWidth")?.unwrap_or(0);
        let max_width = get_u32(root, "maxWidth")?.unwrap_or(0);
        let min_height = get_u32(root, "minHeight")?.unwrap_or(0);
        let max_height = get_u32(root, "maxHeight")?.unwrap_or(0);

        let code_obj = root
            .get("code")?
            .and_then(|v| v.as_object())
            .ok_or(Error::InvalidFont("bitmap font missing `code` glyph table"))?;

        let source_list =
            root.get("source")?
                .and_then(|v| v.as_list())
                .ok_or(Error::InvalidFont(
                    "bitmap font missing `source` atlas list",
                ))?;

        // Pre-sized to atlas count (1 for `textfont12` and `textfont24`) once at load time.
        let mut atlases = Vec::with_capacity(source_list.len());
        for item in source_list.iter() {
            let atlas_obj = item?
                .as_object()
                .ok_or(Error::InvalidFont("font `source` entry is not an object"))?;
            atlases.push(TextureSurface::from_psb_object(atlas_obj)?);
        }

        Ok(Self {
            label,
            min_width,
            max_width,
            min_height,
            max_height,
            code_obj,
            atlases,
        })
    }

    /// Returns the number of glyphs in the `code` table.
    #[inline]
    pub fn glyph_count(&self) -> usize {
        self.code_obj.len()
    }

    /// Returns the font's texture atlases (typically one `A8` atlas).
    #[inline]
    pub fn atlases(&self) -> &[TextureSurface<'a>] {
        &self.atlases
    }

    /// Looks up a glyph by Unicode scalar value with zero heap allocation.
    ///
    /// # Errors
    /// Returns an error if the matched glyph object in the PSB is malformed.
    pub fn glyph(&self, ch: char) -> Result<Option<GlyphMetrics>> {
        let mut utf8 = [0u8; 4];
        let key = ch.encode_utf8(&mut utf8);
        self.glyph_by_str(key)
    }

    /// Looks up a glyph by its exact UTF-8 key string in `code` with zero heap allocation.
    ///
    /// # Errors
    /// Returns an error if the matched glyph object in the PSB is malformed.
    pub fn glyph_by_str(&self, key: &str) -> Result<Option<GlyphMetrics>> {
        let Some(val) = self.code_obj.get(key)? else {
            return Ok(None);
        };
        let obj = val
            .as_object()
            .ok_or(Error::InvalidFont("glyph entry in `code` is not an object"))?;
        parse_glyph_metrics(obj).map(Some)
    }

    /// Iterates over every `(glyph_key, GlyphMetrics)` reusing one key buffer (zero per-glyph
    /// heap allocation).
    ///
    /// # Errors
    /// Propagates any PSB decoding or callback error.
    pub fn for_each_glyph<F>(&self, mut f: F) -> Result<()>
    where
        F: FnMut(&str, GlyphMetrics) -> Result<()>,
    {
        let psb = self.code_obj.psb();
        let mut key_buf = String::new();
        for slot in 0..self.code_obj.len() {
            let Some((name_id, val)) = self.code_obj.entry_by_slot(slot)? else {
                continue;
            };
            psb.resolve_name_into(name_id, &mut key_buf)?;
            let obj = val
                .as_object()
                .ok_or(Error::InvalidFont("glyph entry in `code` is not an object"))?;
            let metrics = parse_glyph_metrics(obj)?;
            f(&key_buf, metrics)?;
        }
        Ok(())
    }
}

/// Either a vector font (OTF/TTF) or a PSB v4 bitmap font from `font_body.bin`.
#[derive(Debug)]
pub enum FontResource<'a> {
    /// Vector OpenType / TrueType font.
    Vector(VectorFont<'a>),
    /// PSB v4 bitmap font with `A8` atlas and glyph metrics table (boxed once at load time so
    /// the enum stays compact alongside the 24-byte [`VectorFont`] variant).
    Bitmap(Box<BitmapFont<'a>>),
}

impl<'a> FontResource<'a> {
    /// Auto-detects and parses a decompressed entry from `font_body.bin`.
    ///
    /// # Errors
    /// Returns an error if the bytes are neither a valid PSB v4 bitmap font nor a valid OTF/TTF.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.starts_with(&MAGIC_PSB) {
            // Single allocation at font load time to keep `FontResource` small on the stack.
            Ok(Self::Bitmap(Box::new(BitmapFont::parse_bytes(data)?)))
        } else {
            Ok(Self::Vector(VectorFont::parse(data)?))
        }
    }
}

fn parse_glyph_metrics(obj: ObjectRef<'_>) -> Result<GlyphMetrics> {
    Ok(GlyphMetrics {
        atlas_id: get_u32(obj, "id")?.unwrap_or(0),
        x: get_f32(obj, "x")?.ok_or(Error::InvalidFont("glyph missing `x`"))?,
        y: get_f32(obj, "y")?.ok_or(Error::InvalidFont("glyph missing `y`"))?,
        w: get_f32(obj, "w")?.ok_or(Error::InvalidFont("glyph missing `w`"))?,
        h: get_f32(obj, "h")?.ok_or(Error::InvalidFont("glyph missing `h`"))?,
        width: get_f32(obj, "width")?.unwrap_or(0.0),
        height: get_f32(obj, "height")?.unwrap_or(0.0),
        a: get_f32(obj, "a")?.unwrap_or(0.0),
        b: get_f32(obj, "b")?.unwrap_or(0.0),
        d: get_f32(obj, "d")?.unwrap_or(0.0),
    })
}

fn get_f32(obj: ObjectRef<'_>, key: &str) -> Result<Option<f32>> {
    let Some(val) = obj.get(key)? else {
        return Ok(None);
    };
    match val {
        ValueRef::Int(v) => Ok(Some(v as f32)),
        ValueRef::Float(f) if f.is_finite() => Ok(Some(f)),
        ValueRef::Double(d) if d.is_finite() => Ok(Some(d as f32)),
        _ => Err(Error::InvalidFont("expected numeric glyph metric")),
    }
}

fn get_u32(obj: ObjectRef<'_>, key: &str) -> Result<Option<u32>> {
    let Some(val) = obj.get(key)? else {
        return Ok(None);
    };
    match val {
        ValueRef::Int(v) => u32::try_from(v)
            .map(Some)
            .map_err(|_| Error::InvalidFont("negative or overflowing u32 font field")),
        ValueRef::Float(f) if f.is_finite() && f >= 0.0 && f <= u32::MAX as f32 => {
            Ok(Some(f.round() as u32))
        }
        _ => Err(Error::InvalidFont(
            "expected non-negative numeric font field",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_font_detects_otf_ttf_and_rejects_garbage() {
        let otf = [b'O', b'T', b'T', b'O', 0, 12, 0, 0, 0, 0, 0, 0];
        let vf = VectorFont::parse(&otf).unwrap();
        assert_eq!(vf.format, VectorFontFormat::OpenType);
        assert_eq!(vf.bytes.len(), 12);

        let ttf = [0x00, 0x01, 0x00, 0x00, 0, 12, 0, 0, 0, 0, 0, 0];
        let vf2 = VectorFont::parse(&ttf).unwrap();
        assert_eq!(vf2.format, VectorFontFormat::TrueType);

        assert!(VectorFont::parse(b"short").is_err());
        assert!(VectorFont::parse(b"NOPE12345678").is_err());
    }

    #[test]
    fn glyph_uv_rect_computes_normalized_bounds() {
        let g = GlyphMetrics {
            atlas_id: 0,
            x: 64.0,
            y: 128.0,
            w: 16.0,
            h: 24.0,
            width: 16.0,
            height: 24.0,
            a: -2.0,
            b: 20.0,
            d: 22.0,
        };
        let uv = g.uv_rect(1024, 1024);
        assert!((uv[0] - 0.0625).abs() < 1e-6);
        assert!((uv[1] - 0.125).abs() < 1e-6);
        assert!((uv[2] - 0.078125).abs() < 1e-6);
        assert!((uv[3] - 0.1484375).abs() < 1e-6);
    }
}
