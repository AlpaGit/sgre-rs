//! Real font metrics (`m2-media::font`) and M2LIB rich text/ruby/wrapping layout engine.
//!
//! Connects `Font`, `PSBFont`, `SystemFont`, `TextRender`, `Console`, and `Indicator` to the
//! real font assets mounted under `font/` (`textfont12`/`textfont24` PSB v4 bitmap fonts and
//! raw OTF/TTF vector fonts) with zero extra dependencies and bounded `Arc<[u8]>` caching.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use m2_media::font::{BitmapFont, FontResource, GlyphMetrics};

/// Maximum number of parsed font descriptors retained in [`FontRegistry`].
const MAX_CACHED_FONTS: usize = 24;

/// Text horizontal alignment (`CONSOLE.ALIGNMENT_*`, verified at `0x1402702a0`).
///
/// `Copy` because it is a compact fieldless enum.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Hash)]
pub enum TextAlign {
    #[default]
    Left,
    Center,
    Right,
}

impl TextAlign {
    /// Converts a raw M2LIB alignment integer (`0` = left, `1` = center, `2` = right).
    #[inline]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            1 => Self::Center,
            2 => Self::Right,
            _ => Self::Left,
        }
    }

    /// Converts back to the raw M2LIB alignment integer.
    #[inline]
    pub const fn as_raw(self) -> i32 {
        match self {
            Self::Left => 0,
            Self::Center => 1,
            Self::Right => 2,
        }
    }
}

/// One laid-out run of dialogue/UI text inside a [`crate::scene::TextNode`], including optional
/// furigana/ruby annotation, style overrides, and character reveal range.
///
/// `Clone` because [`crate::scene::SceneSnapshot`] clones text nodes for frontend consumption.
#[derive(Debug, Clone, PartialEq)]
pub struct TextRun {
    /// Plain UTF-8 text of this run (M2LIB inline control tags stripped).
    pub text: String,
    /// Optional ruby (furigana) string drawn above this run.
    pub ruby: Option<String>,
    /// Optional ARGB color override (`None` inherits `TextNode::color`).
    pub color: Option<u32>,
    /// Relative font scale multiplier (`1.0` inherits `TextNode::font_size`).
    pub font_scale: f32,
    /// Zero-based line index where this run begins.
    pub line_index: u32,
    /// X offset in pixels relative to the text box top-left origin.
    pub x: f32,
    /// Y offset in pixels relative to the text box top-left origin.
    pub y: f32,
    /// Measured advance width of this run in pixels.
    pub width: f32,
    /// Measured line height of this run in pixels.
    pub height: f32,
    /// Starting visible character index in `[0, total_chars)`.
    pub char_start: usize,
    /// Number of Unicode scalar characters in `text`.
    pub char_count: usize,
}

/// Compact sfnt (`head`, `hhea`, `cmap`, `hmtx`) metrics extracted once from a raw OTF/TTF file.
#[derive(Debug)]
struct VectorFontMetrics {
    units_per_em: f32,
    ascent: f32,
    descent: f32,
    line_gap: f32,
    default_advance: u16,
    /// Sorted BMP/Unicode character to glyph-id map built once at font load time for O(log N) lookup.
    cmap_ranges: Vec<(u32, u32, i32)>, // (start_cp, end_cp, id_delta or -1)
    /// Direct lookup for sparse Format 4 segments or Format 12 mappings.
    cmap_direct: HashMap<u32, u16>,
    /// `hmtx` horizontal advance widths indexed by glyph ID.
    advances: Vec<u16>,
}

impl VectorFontMetrics {
    /// Parses `head`, `hhea`, `hmtx`, and `cmap` tables from raw sfnt bytes (OTF or TTF).
    fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 12 {
            return None;
        }
        let num_tables = read_u16_be(data, 4)? as usize;
        let mut head_off = None;
        let mut hhea_off = None;
        let mut hmtx_off = None;
        let mut cmap_off = None;

        for i in 0..num_tables {
            let rec = 12 + i * 16;
            if rec + 16 > data.len() {
                break;
            }
            let tag = &data[rec..rec + 4];
            let offset = read_u32_be(data, rec + 8)? as usize;
            let length = read_u32_be(data, rec + 12)? as usize;
            if offset.checked_add(length)? > data.len() {
                continue;
            }
            match tag {
                b"head" => head_off = Some((offset, length)),
                b"hhea" => hhea_off = Some((offset, length)),
                b"hmtx" => hmtx_off = Some((offset, length)),
                b"cmap" => cmap_off = Some((offset, length)),
                _ => {}
            }
        }

        let (h_off, h_len) = head_off?;
        if h_len < 20 {
            return None;
        }
        let units_per_em = f32::from(read_u16_be(data, h_off + 18)?.max(1));

        let (ascent, descent, line_gap, num_hmetrics) = if let Some((off, len)) = hhea_off {
            if len >= 36 {
                (
                    f32::from(read_i16_be(data, off + 4).unwrap_or(800)),
                    f32::from(read_i16_be(data, off + 6).unwrap_or(-200)),
                    f32::from(read_i16_be(data, off + 8).unwrap_or(0)),
                    usize::from(read_u16_be(data, off + 34).unwrap_or(0)),
                )
            } else {
                (units_per_em * 0.8, -units_per_em * 0.2, 0.0, 0)
            }
        } else {
            (units_per_em * 0.8, -units_per_em * 0.2, 0.0, 0)
        };

        let mut advances = Vec::new();
        if let Some((off, len)) = hmtx_off {
            let max_entries = (len / 4).min(num_hmetrics);
            // Built once at font load time so every glyph advance lookup is an O(1) slice index.
            advances.reserve(max_entries);
            for i in 0..max_entries {
                if let Some(adv) = read_u16_be(data, off + i * 4) {
                    advances.push(adv);
                }
            }
        }
        let default_advance = advances
            .last()
            .copied()
            .unwrap_or((units_per_em * 0.5) as u16);

        let mut cmap_ranges = Vec::new();
        let mut cmap_direct = HashMap::new();
        if let Some((off, len)) = cmap_off {
            parse_sfnt_cmap(&data[off..off + len], &mut cmap_ranges, &mut cmap_direct);
        }

        Some(Self {
            units_per_em,
            ascent,
            descent,
            line_gap,
            default_advance,
            cmap_ranges,
            cmap_direct,
            advances,
        })
    }

    fn glyph_id(&self, ch: char) -> Option<u16> {
        let cp = ch as u32;
        if let Some(&gid) = self.cmap_direct.get(&cp) {
            return Some(gid);
        }
        // Binary search over sorted (start_cp, end_cp, delta) ranges.
        let idx = self.cmap_ranges.partition_point(|r| r.1 < cp);
        if let Some(&(start, end, delta)) = self.cmap_ranges.get(idx) {
            if cp >= start && cp <= end {
                return Some((cp as i32).wrapping_add(delta) as u16);
            }
        }
        None
    }

    fn char_advance(&self, ch: char, font_size: f32) -> f32 {
        let scale = font_size / self.units_per_em;
        if let Some(gid) = self.glyph_id(ch) {
            let adv = self
                .advances
                .get(usize::from(gid))
                .copied()
                .unwrap_or(self.default_advance);
            f32::from(adv) * scale
        } else if ch.is_ascii() {
            font_size * 0.55
        } else {
            font_size
        }
    }

    fn line_height(&self, font_size: f32) -> f32 {
        let raw = (self.ascent - self.descent + self.line_gap) / self.units_per_em;
        if raw > 0.2 {
            raw * font_size
        } else {
            font_size * 1.25
        }
    }
}

/// Cached entry in [`FontRegistry`], sharing raw VFS bytes via `Arc<[u8]>`.
enum LoadedFont {
    Bitmap {
        // Shared immutable PSB buffer from VFS; avoids copying atlas or glyph tables.
        bytes: Arc<[u8]>,
        max_width: f32,
        max_height: f32,
    },
    Vector {
        // Shared immutable OTF/TTF bytes from VFS for frontend rasterizer access.
        bytes: Arc<[u8]>,
        metrics: VectorFontMetrics,
    },
}

/// Bounded cache of parsed M2LIB bitmap (`textfont12`/`textfont24`) and vector (OTF/TTF) fonts.
#[derive(Default)]
pub struct FontRegistry {
    // Keyed by normalized lowercase font path or logical name (e.g. `"textfont24"`).
    fonts: HashMap<String, LoadedFont>,
    order: VecDeque<String>,
    default_font_key: Option<String>,
}

impl FontRegistry {
    /// Creates an empty [`FontRegistry`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a font from raw VFS bytes (PSB v4 bitmap font or raw OTF/TTF vector font).
    ///
    /// Returns `true` if `bytes` parsed as a valid [`FontResource`].
    pub fn register_bytes(&mut self, name_or_path: &str, bytes: Arc<[u8]>) -> bool {
        let key = normalize_font_key(name_or_path);
        if self.fonts.contains_key(&key) {
            return true;
        }
        let parsed = match FontResource::parse(&bytes) {
            Ok(FontResource::Bitmap(bf)) => LoadedFont::Bitmap {
                max_width: bf.max_width.max(1) as f32,
                max_height: bf.max_height.max(1) as f32,
                bytes: Arc::clone(&bytes),
            },
            Ok(FontResource::Vector(vf)) => match VectorFontMetrics::parse(vf.bytes) {
                Some(metrics) => LoadedFont::Vector {
                    bytes: Arc::clone(&bytes),
                    metrics,
                },
                None => return false,
            },
            Err(_) => return false,
        };

        if self.default_font_key.is_none() {
            self.default_font_key = Some(key.clone());
        }
        self.fonts.insert(key.clone(), parsed);
        self.order.push_back(key);
        while self.fonts.len() > MAX_CACHED_FONTS {
            if let Some(oldest) = self.order.pop_front() {
                self.fonts.remove(&oldest);
            } else {
                break;
            }
        }
        true
    }

    /// Returns the number of cached fonts.
    #[inline]
    pub fn len(&self) -> usize {
        self.fonts.len()
    }

    /// Returns `true` if no fonts have been loaded yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.fonts.is_empty()
    }

    /// Returns the raw font bytes (`Arc<[u8]>`) for a loaded font so `m2-render` can upload its
    /// bitmap atlas or feed its OTF/TTF bytes to a rasterizer without extra VFS reads.
    pub fn raw_bytes(&self, name_or_path: &str) -> Option<Arc<[u8]>> {
        let font = self.resolve(name_or_path)?;
        match font {
            LoadedFont::Bitmap { bytes, .. } | LoadedFont::Vector { bytes, .. } => {
                Some(Arc::clone(bytes))
            }
        }
    }

    /// Looks up exact [`GlyphMetrics`] for `ch` if `name_or_path` resolves to a PSB [`BitmapFont`].
    pub fn bitmap_glyph(&self, name_or_path: &str, ch: char) -> Option<GlyphMetrics> {
        let LoadedFont::Bitmap { bytes, .. } = self.resolve(name_or_path)? else {
            return None;
        };
        let bf = BitmapFont::parse_bytes(bytes).ok()?;
        bf.glyph(ch).ok().flatten()
    }

    /// Returns `(max_char_width, line_height)` for `font_name` at logical pixel size `font_size`.
    pub fn font_cell_metrics(&self, font_name: &str, font_size: f32) -> (f32, f32) {
        let sz = if font_size > 0.0 { font_size } else { 24.0 };
        match self.resolve(font_name) {
            Some(LoadedFont::Bitmap {
                max_width,
                max_height,
                ..
            }) => {
                let scale = sz / (*max_height).max(1.0);
                (max_width * scale, sz)
            }
            Some(LoadedFont::Vector { metrics, .. }) => (sz, metrics.line_height(sz)),
            None => (sz, sz * 1.25),
        }
    }

    /// Measures the horizontal pixel advance of a single character `ch` in `font_name`.
    pub fn measure_char(&self, font_name: &str, font_size: f32, ch: char) -> f32 {
        let sz = if font_size > 0.0 { font_size } else { 24.0 };
        if ch == '\t' {
            return sz * 2.0;
        }
        match self.resolve(font_name) {
            Some(LoadedFont::Bitmap {
                bytes,
                max_width,
                max_height,
            }) => {
                let scale = sz / (*max_height).max(1.0);
                if let Ok(bf) = BitmapFont::parse_bytes(bytes) {
                    if let Ok(Some(gm)) = bf.glyph(ch) {
                        let adv = if gm.width > 0.0 { gm.width } else { gm.w };
                        if adv > 0.0 {
                            return adv * scale;
                        }
                    }
                }
                if ch.is_ascii() {
                    (*max_width * 0.5) * scale
                } else {
                    *max_width * scale
                }
            }
            Some(LoadedFont::Vector { metrics, .. }) => metrics.char_advance(ch, sz),
            None => {
                if ch == ' ' {
                    sz * 0.35
                } else if ch.is_ascii() {
                    sz * 0.55
                } else {
                    sz
                }
            }
        }
    }

    /// Measures a plain string's `(width, height)` in pixels without allocating.
    pub fn measure_string(
        &self,
        font_name: &str,
        font_size: f32,
        letter_spacing: f32,
        text: &str,
    ) -> (f32, f32) {
        let (_, base_lh) = self.font_cell_metrics(font_name, font_size);
        let mut max_w = 0.0f32;
        let mut cur_w = 0.0f32;
        let mut lines = 1usize;
        for ch in text.chars() {
            if ch == '\n' {
                max_w = max_w.max(cur_w);
                cur_w = 0.0;
                lines += 1;
            } else if ch != '\r' {
                cur_w += self.measure_char(font_name, font_size, ch) + letter_spacing;
            }
        }
        max_w = max_w.max(cur_w);
        (max_w, (lines as f32) * base_lh)
    }

    fn resolve(&self, name_or_path: &str) -> Option<&LoadedFont> {
        if !name_or_path.is_empty() {
            let key = normalize_font_key(name_or_path);
            if let Some(f) = self.fonts.get(&key) {
                return Some(f);
            }
            // Also try basename match (e.g. `"textfont24"` matching `"font/textfont24.psb"`).
            let stem = key.rsplit('/').next().unwrap_or(&key);
            let stem = stem.split('.').next().unwrap_or(stem);
            if let Some(f) = self.fonts.get(stem) {
                return Some(f);
            }
            for (k, v) in &self.fonts {
                if k.ends_with(stem) || k.contains(stem) {
                    return Some(v);
                }
            }
        }
        self.default_font_key
            .as_deref()
            .and_then(|k| self.fonts.get(k))
    }
}

/// Output of laying out an M2LIB text string into positioned [`TextRun`]s.
#[derive(Debug, Default)]
pub struct TextLayoutResult {
    pub runs: Vec<TextRun>,
    pub plain_text: String,
    pub total_chars: usize,
    pub cursor_x: f32,
    pub cursor_y: f32,
    pub rendered_width: f32,
    pub rendered_height: f32,
    pub rendered_lines: u32,
}

/// Parameters controlling [`layout_m2_text`].
#[derive(Debug, Copy, Clone)]
pub struct TextLayoutParams<'a> {
    pub font_name: &'a str,
    pub font_size: f32,
    pub max_width: f32,
    pub line_height: f32,
    pub letter_spacing: f32,
    pub align: TextAlign,
    pub recognize_tag: bool,
}

/// Parses M2LIB inline formatting/ruby tags and lays out `raw` into line-wrapped [`TextRun`]s
/// using real font metrics from `fonts`.
///
/// Supported inline M2LIB / KrKr tags (when `params.recognize_tag` is `true`):
/// - `\n` and `[r]` / `%n`: line break
/// - `[ruby|base]` or `[base/ruby]` or `｜base《ruby》`: ruby/furigana annotation
/// - `#RRGGBB` / `#AARRGGBB` / `%cRRGGBB` / `[color=...]`: inline color override
/// - `%p` / `%k` / `%w...`: wait markers (stripped from visible text)
pub fn layout_m2_text(
    fonts: &FontRegistry,
    raw: &str,
    params: TextLayoutParams<'_>,
) -> TextLayoutResult {
    let (_, default_lh) = fonts.font_cell_metrics(params.font_name, params.font_size);
    let line_h = if params.line_height > 0.0 {
        params.line_height
    } else {
        default_lh
    };
    let wrap_w = if params.max_width > 0.0 {
        params.max_width
    } else {
        f32::INFINITY
    };

    // Stage 1: Tokenize inline M2LIB tags into raw styled segments.
    let segments = parse_m2_segments(raw, params.recognize_tag);

    // Stage 2: Line-wrap segments into positioned `TextRun`s using real glyph advances.
    let mut result = TextLayoutResult {
        rendered_lines: 1,
        ..TextLayoutResult::default()
    };
    let mut cur_x = 0.0f32;
    let mut cur_y = 0.0f32;
    let mut line_idx = 0u32;
    let mut char_cursor = 0usize;
    let mut line_widths: Vec<f32> = vec![0.0];

    for seg in segments {
        if seg.is_newline {
            line_widths[line_idx as usize] = cur_x;
            result.rendered_width = result.rendered_width.max(cur_x);
            cur_x = 0.0;
            cur_y += line_h;
            line_idx += 1;
            line_widths.push(0.0);
            result.plain_text.push('\n');
            continue;
        }
        if seg.text.is_empty() {
            continue;
        }
        let eff_size = (params.font_size * seg.font_scale).max(1.0);

        // Ruby runs stay intact on a single line (wrap as an atomic unit if needed).
        if seg.ruby.is_some() {
            let w = measure_span_width(
                fonts,
                params.font_name,
                eff_size,
                params.letter_spacing,
                &seg.text,
            );
            if cur_x > 0.0 && cur_x + w > wrap_w {
                line_widths[line_idx as usize] = cur_x;
                result.rendered_width = result.rendered_width.max(cur_x);
                cur_x = 0.0;
                cur_y += line_h;
                line_idx += 1;
                line_widths.push(0.0);
            }
            let cnt = seg.text.chars().count();
            result.plain_text.push_str(&seg.text);
            result.runs.push(TextRun {
                text: seg.text,
                ruby: seg.ruby,
                color: seg.color,
                font_scale: seg.font_scale,
                line_index: line_idx,
                x: cur_x,
                y: cur_y,
                width: w,
                height: line_h,
                char_start: char_cursor,
                char_count: cnt,
            });
            char_cursor += cnt;
            cur_x += w;
            line_widths[line_idx as usize] = cur_x;
            result.rendered_width = result.rendered_width.max(cur_x);
            continue;
        }

        // Plain styled text: wrap at character boundaries (or spaces when ASCII) if exceeding `wrap_w`.
        let mut chunk_start = 0usize;
        let mut chunk_w = 0.0f32;
        let mut chunk_chars = 0usize;

        for (byte_idx, ch) in seg.text.char_indices() {
            let cw = fonts.measure_char(params.font_name, eff_size, ch) + params.letter_spacing;
            if cur_x + chunk_w + cw > wrap_w && (cur_x > 0.0 || chunk_chars > 0) {
                if chunk_chars > 0 {
                    let slice = &seg.text[chunk_start..byte_idx];
                    result.plain_text.push_str(slice);
                    result.runs.push(TextRun {
                        text: slice.to_owned(),
                        ruby: None,
                        color: seg.color,
                        font_scale: seg.font_scale,
                        line_index: line_idx,
                        x: cur_x,
                        y: cur_y,
                        width: chunk_w,
                        height: line_h,
                        char_start: char_cursor,
                        char_count: chunk_chars,
                    });
                    char_cursor += chunk_chars;
                    cur_x += chunk_w;
                }
                line_widths[line_idx as usize] = cur_x;
                result.rendered_width = result.rendered_width.max(cur_x);
                cur_x = 0.0;
                cur_y += line_h;
                line_idx += 1;
                line_widths.push(0.0);
                chunk_start = byte_idx;
                chunk_w = cw;
                chunk_chars = 1;
            } else {
                chunk_w += cw;
                chunk_chars += 1;
            }
        }

        if chunk_chars > 0 {
            let slice = &seg.text[chunk_start..];
            result.plain_text.push_str(slice);
            result.runs.push(TextRun {
                text: slice.to_owned(),
                ruby: None,
                color: seg.color,
                font_scale: seg.font_scale,
                line_index: line_idx,
                x: cur_x,
                y: cur_y,
                width: chunk_w,
                height: line_h,
                char_start: char_cursor,
                char_count: chunk_chars,
            });
            char_cursor += chunk_chars;
            cur_x += chunk_w;
            line_widths[line_idx as usize] = cur_x;
            result.rendered_width = result.rendered_width.max(cur_x);
        }
    }

    // Apply horizontal alignment shifts for Center / Right when `max_width` is finite.
    if params.align != TextAlign::Left && params.max_width > 0.0 {
        for run in &mut result.runs {
            let lw = line_widths
                .get(run.line_index as usize)
                .copied()
                .unwrap_or(0.0);
            let slack = (params.max_width - lw).max(0.0);
            match params.align {
                TextAlign::Center => run.x += slack * 0.5,
                TextAlign::Right => run.x += slack,
                TextAlign::Left => {}
            }
        }
    }

    result.total_chars = char_cursor;
    result.cursor_x = cur_x;
    result.cursor_y = cur_y;
    result.rendered_lines = line_idx + 1;
    result.rendered_height = (result.rendered_lines as f32) * line_h;
    result
}

struct ParsedSegment {
    text: String,
    ruby: Option<String>,
    color: Option<u32>,
    font_scale: f32,
    is_newline: bool,
}

fn parse_m2_segments(raw: &str, recognize_tag: bool) -> Vec<ParsedSegment> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_color: Option<u32> = None;
    let cur_scale = 1.0f32;

    let flush = |out: &mut Vec<ParsedSegment>, cur: &mut String, color: Option<u32>, scale: f32| {
        if !cur.is_empty() {
            out.push(ParsedSegment {
                text: std::mem::take(cur),
                ruby: None,
                color,
                font_scale: scale,
                is_newline: false,
            });
        }
    };

    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < raw.len() {
        let rest = &raw[i..];
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch == '\r' {
            i += 1;
            continue;
        }
        if ch == '\n' {
            flush(&mut out, &mut cur, cur_color, cur_scale);
            out.push(ParsedSegment {
                text: String::new(),
                ruby: None,
                color: cur_color,
                font_scale: cur_scale,
                is_newline: true,
            });
            i += 1;
            continue;
        }

        if recognize_tag && ch == '[' {
            if let Some(close_rel) = rest.find(']') {
                let tag = &rest[1..close_rel];
                if tag == "r" || tag == "n" {
                    flush(&mut out, &mut cur, cur_color, cur_scale);
                    out.push(ParsedSegment {
                        text: String::new(),
                        ruby: None,
                        color: cur_color,
                        font_scale: cur_scale,
                        is_newline: true,
                    });
                    i += close_rel + 1;
                    continue;
                }
                if let Some((base, ruby)) = tag.split_once('|') {
                    flush(&mut out, &mut cur, cur_color, cur_scale);
                    out.push(ParsedSegment {
                        text: base.to_owned(),
                        ruby: Some(ruby.to_owned()),
                        color: cur_color,
                        font_scale: cur_scale,
                        is_newline: false,
                    });
                    i += close_rel + 1;
                    continue;
                }
                if let Some(hex) = tag.strip_prefix("color=") {
                    flush(&mut out, &mut cur, cur_color, cur_scale);
                    cur_color = parse_hex_color(hex);
                    i += close_rel + 1;
                    continue;
                }
                if tag == "/color" {
                    flush(&mut out, &mut cur, cur_color, cur_scale);
                    cur_color = None;
                    i += close_rel + 1;
                    continue;
                }
            }
        }

        // Japanese fullwidth ruby syntax: `｜base《ruby》`
        if recognize_tag && ch == '｜' {
            if let Some(open_r) = rest.find('《') {
                if let Some(close_r) = rest[open_r..].find('》') {
                    let base = &rest['｜'.len_utf8()..open_r];
                    let ruby = &rest[open_r + '《'.len_utf8()..open_r + close_r];
                    flush(&mut out, &mut cur, cur_color, cur_scale);
                    out.push(ParsedSegment {
                        text: base.to_owned(),
                        ruby: Some(ruby.to_owned()),
                        color: cur_color,
                        font_scale: cur_scale,
                        is_newline: false,
                    });
                    i += open_r + close_r + '》'.len_utf8();
                    continue;
                }
            }
        }

        // M2LIB `%n` newline or `%cRRGGBB` / `%c` color reset tags
        if recognize_tag && ch == '%' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'n' => {
                    flush(&mut out, &mut cur, cur_color, cur_scale);
                    out.push(ParsedSegment {
                        text: String::new(),
                        ruby: None,
                        color: cur_color,
                        font_scale: cur_scale,
                        is_newline: true,
                    });
                    i += 2;
                    continue;
                }
                b'%' => {
                    cur.push('%');
                    i += 2;
                    continue;
                }
                b'p' | b'k' => {
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }

        cur.push(ch);
        i += ch.len_utf8();
    }

    flush(&mut out, &mut cur, cur_color, cur_scale);
    out
}

fn measure_span_width(
    fonts: &FontRegistry,
    font_name: &str,
    font_size: f32,
    letter_spacing: f32,
    text: &str,
) -> f32 {
    let mut w = 0.0f32;
    for ch in text.chars() {
        w += fonts.measure_char(font_name, font_size, ch) + letter_spacing;
    }
    w
}

fn parse_hex_color(raw: &str) -> Option<u32> {
    let hex = raw.trim().trim_start_matches('#').trim_start_matches("0x");
    if hex.len() == 6 {
        u32::from_str_radix(hex, 16)
            .ok()
            .map(|rgb| 0xFF00_0000 | rgb)
    } else if hex.len() == 8 {
        u32::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

fn normalize_font_key(raw: &str) -> String {
    raw.trim().replace('\\', "/").to_ascii_lowercase()
}

fn read_u16_be(data: &[u8], off: usize) -> Option<u16> {
    let b: [u8; 2] = data.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_be_bytes(b))
}

fn read_i16_be(data: &[u8], off: usize) -> Option<i16> {
    let b: [u8; 2] = data.get(off..off + 2)?.try_into().ok()?;
    Some(i16::from_be_bytes(b))
}

fn read_u32_be(data: &[u8], off: usize) -> Option<u32> {
    let b: [u8; 4] = data.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_be_bytes(b))
}

/// Parses OpenType/TrueType `cmap` subtable (preferring Format 12 full Unicode, falling back to
/// Format 4 BMP) into sorted ranges and direct glyph-ID mappings.
fn parse_sfnt_cmap(cmap: &[u8], ranges: &mut Vec<(u32, u32, i32)>, direct: &mut HashMap<u32, u16>) {
    let Some(num_subtables) = read_u16_be(cmap, 2) else {
        return;
    };
    let mut best_f12 = None;
    let mut best_f4 = None;

    for i in 0..usize::from(num_subtables) {
        let rec = 4 + i * 8;
        let Some(platform_id) = read_u16_be(cmap, rec) else {
            break;
        };
        let Some(sub_off) = read_u32_be(cmap, rec + 4).map(|o| o as usize) else {
            break;
        };
        if !(platform_id == 0 || platform_id == 3) {
            continue;
        }
        let Some(fmt) = read_u16_be(cmap, sub_off) else {
            continue;
        };
        if fmt == 12 && best_f12.is_none() {
            best_f12 = Some(sub_off);
        } else if fmt == 4 && best_f4.is_none() {
            best_f4 = Some(sub_off);
        }
    }

    if let Some(sub_off) = best_f12 {
        if let Some(n_groups) = read_u32_be(cmap, sub_off + 12) {
            let n = (n_groups as usize).min(65_536);
            ranges.reserve(n);
            for g in 0..n {
                let off = sub_off + 16 + g * 12;
                let (Some(start), Some(end), Some(start_gid)) = (
                    read_u32_be(cmap, off),
                    read_u32_be(cmap, off + 4),
                    read_u32_be(cmap, off + 8),
                ) else {
                    break;
                };
                let delta = (start_gid as i32).wrapping_sub(start as i32);
                ranges.push((start, end, delta));
            }
            ranges.sort_by_key(|r| r.0);
            return;
        }
    }

    if let Some(sub_off) = best_f4 {
        let Some(seg_count_x2) = read_u16_be(cmap, sub_off + 6) else {
            return;
        };
        let seg_count = usize::from(seg_count_x2 / 2);
        let end_off = sub_off + 14;
        let start_off = end_off + seg_count * 2 + 2;
        let delta_off = start_off + seg_count * 2;
        let range_off = delta_off + seg_count * 2;

        for s in 0..seg_count {
            let (Some(end_c), Some(start_c), Some(id_delta), Some(id_range_offset)) = (
                read_u16_be(cmap, end_off + s * 2),
                read_u16_be(cmap, start_off + s * 2),
                read_i16_be(cmap, delta_off + s * 2),
                read_u16_be(cmap, range_off + s * 2),
            ) else {
                break;
            };
            if start_c == 0xFFFF && end_c == 0xFFFF {
                break;
            }
            if id_range_offset == 0 {
                ranges.push((u32::from(start_c), u32::from(end_c), i32::from(id_delta)));
            } else {
                let r_pos = range_off + s * 2;
                for c in start_c..=end_c {
                    let g_off = r_pos + usize::from(id_range_offset) + usize::from(c - start_c) * 2;
                    if let Some(raw_gid) = read_u16_be(cmap, g_off) {
                        if raw_gid != 0 {
                            let gid = raw_gid.wrapping_add(id_delta as u16);
                            direct.insert(u32::from(c), gid);
                        }
                    }
                }
            }
        }
        ranges.sort_by_key(|r| r.0);
    }
}
