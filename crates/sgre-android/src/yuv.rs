//! Tightly packed NV12 and planar YUV420p (I420) frame unpacking for Android `AMediaCodec`
//! output buffers, plus PCM stereo mixdown helpers.
//!
//! Hardware Android decoders (Adreno/Mali/Exynos/MediaTek Codec2) almost universally emit
//! semi-planar NV12 (`COLOR_FormatYUV420SemiPlanar` / `COLOR_FormatYUV420Flexible`).
//! [`pack_nv12_contiguous`] copies `Y` and interleaved `UV` using contiguous `copy_from_slice`
//! (NEON `memcpy`, zero scalar per-byte deinterleaving on uncached DMA buffers) directly into
//! a recycled [`Nv12Frame`] uploaded to `m2-render`'s native 2-plane `R8Unorm` + `Rg8Unorm`
//! pipeline (`Renderer::upload_movie_nv12`).
//!
//! Planar I420 decoders fall back cleanly to [`unpack_i420_to_i420`] +
//! `Renderer::upload_movie_yuv420`.

/// One decoded NV12 video frame (`Y` `W x H` + interleaved `UV` `(W/2)*2 x (H/2)`).
#[derive(Debug, Default)]
pub struct Nv12Frame {
    pub width: u32,
    pub height: u32,
    pub pts_us: i64,
    pub y: Vec<u8>,
    pub uv: Vec<u8>,
}

impl Nv12Frame {
    /// Ensures `y` and `uv` hold exact tightly packed NV12 byte counts, reusing capacity.
    pub fn prepare(&mut self, width: u32, height: u32) {
        let w = width & !1;
        let h = height & !1;
        let y_len = (w as usize).saturating_mul(h as usize);
        let uv_len = (w as usize).saturating_mul((h / 2) as usize);
        self.width = w;
        self.height = h;
        if self.y.len() != y_len {
            self.y.resize(y_len, 16);
        }
        if self.uv.len() != uv_len {
            self.uv.resize(uv_len, 128);
        }
    }
}

/// One decoded planar YUV420p (I420) video frame with 3 tightly packed planes (`Y`, `U`, `V`).
#[derive(Debug, Default)]
pub struct Yuv420Frame {
    pub width: u32,
    pub height: u32,
    pub pts_us: i64,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

impl Yuv420Frame {
    /// Ensures `y`, `u`, and `v` hold exact byte counts for `(width, height)`, reusing capacity.
    pub fn prepare(&mut self, width: u32, height: u32) {
        let w = width & !1;
        let h = height & !1;
        let y_len = (w as usize).saturating_mul(h as usize);
        let uv_len = ((w / 2) as usize).saturating_mul((h / 2) as usize);
        self.width = w;
        self.height = h;
        if self.y.len() != y_len {
            self.y.resize(y_len, 16);
        }
        if self.u.len() != uv_len {
            self.u.resize(uv_len, 128);
        }
        if self.v.len() != uv_len {
            self.v.resize(uv_len, 128);
        }
    }
}

/// Recycled decoded video frame passed between the MediaNDK decoder thread and `m2-render`.
#[derive(Debug)]
pub enum VideoFrame {
    /// Native 2-plane NV12 (`R8Unorm` Y + `Rg8Unorm` UV), zero CPU UV deinterleaving.
    Nv12(Nv12Frame),
    /// Planar 3-plane I420 fallback (`R8Unorm` Y, U, V).
    I420(Yuv420Frame),
}

impl Default for VideoFrame {
    fn default() -> Self {
        Self::Nv12(Nv12Frame::default())
    }
}

impl VideoFrame {
    #[inline]
    pub const fn pts_us(&self) -> i64 {
        match self {
            Self::Nv12(f) => f.pts_us,
            Self::I420(f) => f.pts_us,
        }
    }

    #[inline]
    pub fn set_pts_us(&mut self, pts_us: i64) {
        match self {
            Self::Nv12(f) => f.pts_us = pts_us,
            Self::I420(f) => f.pts_us = pts_us,
        }
    }

    /// Borrows this recycled slot as an [`Nv12Frame`], converting in-place only on format change.
    pub fn as_nv12_mut(&mut self) -> &mut Nv12Frame {
        if !matches!(self, Self::Nv12(_)) {
            *self = Self::Nv12(Nv12Frame::default());
        }
        match self {
            Self::Nv12(f) => f,
            // INVARIANT: Just ensured `self` is `Self::Nv12`.
            Self::I420(_) => unreachable!(),
        }
    }

    /// Borrows this recycled slot as a [`Yuv420Frame`], converting in-place only on format change.
    pub fn as_i420_mut(&mut self) -> &mut Yuv420Frame {
        if !matches!(self, Self::I420(_)) {
            *self = Self::I420(Yuv420Frame::default());
        }
        match self {
            Self::I420(f) => f,
            // INVARIANT: Just ensured `self` is `Self::I420`.
            Self::Nv12(_) => unreachable!(),
        }
    }
}

/// Hardware decoder output surface geometry (stride, slice height, visible crop rectangle).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceLayout {
    pub y_stride: usize,
    pub slice_height: usize,
    pub uv_stride: usize,
    pub crop_left: usize,
    pub crop_top: usize,
    pub crop_width: usize,
    pub crop_height: usize,
}

/// Copies a contiguous NV12 (`Y` followed at `y_stride * slice_height` by interleaved `UV`)
/// hardware output buffer into a tightly packed [`Nv12Frame`] using only contiguous `copy_from_slice`
/// (single memcpy per plane when unstrided/uncropped, row-by-row memcpy otherwise).
///
/// Falls back to `fallback_slice_height` if the decoder reports an aligned `slice-height` larger
/// than the actual output buffer size.
pub fn pack_nv12_contiguous(
    src: &[u8],
    layout: SurfaceLayout,
    fallback_slice_height: usize,
    dst: &mut Nv12Frame,
) -> bool {
    let crop_left = layout.crop_left & !1;
    let crop_top = layout.crop_top & !1;
    let width = layout.crop_width & !1;
    let height = layout.crop_height & !1;
    if width == 0 || height == 0 || layout.y_stride < crop_left + width {
        return false;
    }
    let uv_h = height / 2;
    let uv_top = crop_top / 2;
    if layout.uv_stride < crop_left + width {
        return false;
    }

    let uv_needed = (uv_top + uv_h - 1)
        .checked_mul(layout.uv_stride)
        .and_then(|o| o.checked_add(crop_left + width));
    let Some(uv_needed) = uv_needed else {
        return false;
    };

    let primary_slice_h = layout.slice_height.max(crop_top + height);
    let uv_offset = match layout.y_stride.checked_mul(primary_slice_h) {
        Some(off) if off.saturating_add(uv_needed) <= src.len() => off,
        _ => {
            let fb = fallback_slice_height.max(crop_top + height);
            match layout.y_stride.checked_mul(fb) {
                Some(off) if off.saturating_add(uv_needed) <= src.len() => off,
                _ => return false,
            }
        }
    };

    dst.prepare(width as u32, height as u32);

    if crop_left == 0 && layout.y_stride == width {
        let start = crop_top * width;
        dst.y.copy_from_slice(&src[start..start + width * height]);
    } else {
        for row in 0..height {
            let src_off = (crop_top + row) * layout.y_stride + crop_left;
            let dst_off = row * width;
            dst.y[dst_off..dst_off + width].copy_from_slice(&src[src_off..src_off + width]);
        }
    }

    if crop_left == 0 && layout.uv_stride == width {
        let start = uv_offset + uv_top * width;
        dst.uv.copy_from_slice(&src[start..start + width * uv_h]);
    } else {
        for row in 0..uv_h {
            let src_off = uv_offset + (uv_top + row) * layout.uv_stride + crop_left;
            let dst_off = row * width;
            dst.uv[dst_off..dst_off + width].copy_from_slice(&src[src_off..src_off + width]);
        }
    }
    true
}

/// Unpacks a contiguous NV12 (semi-planar `Y` then interleaved `UV`) hardware output buffer into
/// tightly packed planar YUV420p (`Y`, `U`, `V`).
pub fn unpack_nv12_to_i420(
    src: &[u8],
    layout: SurfaceLayout,
    fallback_slice_height: usize,
    dst: &mut Yuv420Frame,
) -> bool {
    let crop_left = layout.crop_left & !1;
    let crop_top = layout.crop_top & !1;
    let width = layout.crop_width & !1;
    let height = layout.crop_height & !1;
    if width == 0 || height == 0 || layout.y_stride < crop_left + width {
        return false;
    }
    let uv_w = width / 2;
    let uv_h = height / 2;
    let uv_top = crop_top / 2;
    if layout.uv_stride < crop_left + width {
        return false;
    }

    let uv_needed = (uv_top + uv_h - 1)
        .checked_mul(layout.uv_stride)
        .and_then(|o| o.checked_add(crop_left + width));
    let Some(uv_needed) = uv_needed else {
        return false;
    };

    let primary_slice_h = layout.slice_height.max(crop_top + height);
    let uv_offset = match layout.y_stride.checked_mul(primary_slice_h) {
        Some(off) if off.saturating_add(uv_needed) <= src.len() => off,
        _ => {
            let fb = fallback_slice_height.max(crop_top + height);
            match layout.y_stride.checked_mul(fb) {
                Some(off) if off.saturating_add(uv_needed) <= src.len() => off,
                _ => return false,
            }
        }
    };

    dst.prepare(width as u32, height as u32);

    if crop_left == 0 && layout.y_stride == width {
        let start = crop_top * width;
        dst.y.copy_from_slice(&src[start..start + width * height]);
    } else {
        for row in 0..height {
            let src_off = (crop_top + row) * layout.y_stride + crop_left;
            let dst_off = row * width;
            dst.y[dst_off..dst_off + width].copy_from_slice(&src[src_off..src_off + width]);
        }
    }

    for row in 0..uv_h {
        let src_row = uv_offset + (uv_top + row) * layout.uv_stride + crop_left;
        let dst_row = row * uv_w;
        let pairs = &src[src_row..src_row + width];
        for col in 0..uv_w {
            dst.u[dst_row + col] = pairs[col * 2];
            dst.v[dst_row + col] = pairs[col * 2 + 1];
        }
    }
    true
}

/// Unpacks a contiguous planar I420 (`Y`, `U`, `V`) hardware output buffer into tightly packed
/// planar YUV420p (`Y`, `U`, `V`).
pub fn unpack_i420_to_i420(
    src: &[u8],
    layout: SurfaceLayout,
    fallback_slice_height: usize,
    dst: &mut Yuv420Frame,
) -> bool {
    let crop_left = layout.crop_left & !1;
    let crop_top = layout.crop_top & !1;
    let width = layout.crop_width & !1;
    let height = layout.crop_height & !1;
    if width == 0 || height == 0 || layout.y_stride < crop_left + width {
        return false;
    }
    let uv_w = width / 2;
    let uv_h = height / 2;
    let uv_left = crop_left / 2;
    let uv_top = crop_top / 2;
    let uv_stride = layout.uv_stride.max(uv_left + uv_w);

    let compute_offsets = |slice_h: usize| -> Option<(usize, usize, usize)> {
        let u_off = layout.y_stride.checked_mul(slice_h)?;
        let uv_slice_h = slice_h.div_ceil(2);
        let plane_bytes = uv_stride.checked_mul(uv_slice_h)?;
        let v_off = u_off.checked_add(plane_bytes)?;
        let total = v_off.checked_add(
            (uv_top + uv_h - 1)
                .checked_mul(uv_stride)?
                .checked_add(uv_left + uv_w)?,
        )?;
        Some((u_off, v_off, total))
    };

    let primary_slice_h = layout.slice_height.max(crop_top + height);
    let (u_off, v_off) = match compute_offsets(primary_slice_h) {
        Some((u, v, total)) if total <= src.len() => (u, v),
        _ => {
            let fb = fallback_slice_height.max(crop_top + height);
            match compute_offsets(fb) {
                Some((u, v, total)) if total <= src.len() => (u, v),
                _ => return false,
            }
        }
    };

    dst.prepare(width as u32, height as u32);

    for row in 0..height {
        let src_off = (crop_top + row) * layout.y_stride + crop_left;
        let dst_off = row * width;
        dst.y[dst_off..dst_off + width].copy_from_slice(&src[src_off..src_off + width]);
    }
    for row in 0..uv_h {
        let u_row = u_off + (uv_top + row) * uv_stride + uv_left;
        let v_row = v_off + (uv_top + row) * uv_stride + uv_left;
        let dst_row = row * uv_w;
        dst.u[dst_row..dst_row + uv_w].copy_from_slice(&src[u_row..u_row + uv_w]);
        dst.v[dst_row..dst_row + uv_w].copy_from_slice(&src[v_row..v_row + uv_w]);
    }
    true
}

/// Converts little-endian signed 16-bit PCM (`channels >= 1`) into interleaved stereo `f32` in
/// `out` (cleared first, capacity reused).
pub fn mixdown_i16_le_to_stereo(raw: &[u8], channels: u16, out: &mut Vec<f32>) {
    out.clear();
    let ch = usize::from(channels.max(1));
    let frame_bytes = ch * 2;
    let frames = raw.len() / frame_bytes;
    out.reserve(frames * 2);
    const INV_32768: f32 = 1.0 / 32768.0;

    for frame in raw.chunks_exact(frame_bytes) {
        let l = f32::from(i16::from_le_bytes([frame[0], frame[1]])) * INV_32768;
        let r = if ch == 1 {
            l
        } else {
            f32::from(i16::from_le_bytes([frame[2], frame[3]])) * INV_32768
        };
        out.push(l);
        out.push(r);
    }
}

/// Converts little-endian `f32` PCM (`channels >= 1`) into interleaved stereo `f32` in `out`
/// (cleared first, capacity reused).
pub fn mixdown_f32_le_to_stereo(raw: &[u8], channels: u16, out: &mut Vec<f32>) {
    out.clear();
    let ch = usize::from(channels.max(1));
    let frame_bytes = ch * 4;
    let frames = raw.len() / frame_bytes;
    out.reserve(frames * 2);

    for frame in raw.chunks_exact(frame_bytes) {
        let l = f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
        let r = if ch == 1 {
            l
        } else {
            f32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]])
        };
        out.push(l);
        out.push(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_nv12_contiguous_handles_stride_slice_height_crop_and_fallback() {
        // 8x6 surface, stride=12, slice_height=8, crop (2,2) 4x4.
        let stride = 12usize;
        let slice_h = 8usize;
        let mut raw = vec![0u8; stride * slice_h + stride * (slice_h / 2)];
        for r in 0..6 {
            for c in 0..8 {
                raw[r * stride + c] = (r * 10 + c) as u8;
            }
        }
        let uv_base = stride * slice_h;
        for r in 0..3 {
            for c in 0..4 {
                raw[uv_base + r * stride + c * 2] = (100 + r * 10 + c) as u8;
                raw[uv_base + r * stride + c * 2 + 1] = (200 + r * 10 + c) as u8;
            }
        }

        let layout = SurfaceLayout {
            y_stride: stride,
            slice_height: slice_h,
            uv_stride: stride,
            crop_left: 2,
            crop_top: 2,
            crop_width: 4,
            crop_height: 4,
        };
        let mut frame = Nv12Frame::default();
        assert!(pack_nv12_contiguous(&raw, layout, 6, &mut frame));
        assert_eq!((frame.width, frame.height), (4, 4));
        assert_eq!(
            frame.y,
            [
                22, 23, 24, 25, 32, 33, 34, 35, 42, 43, 44, 45, 52, 53, 54, 55
            ]
        );
        assert_eq!(frame.uv, [111, 211, 112, 212, 121, 221, 122, 222]);

        // Unstrided fast path with overstated slice_height quirk.
        let tight_w = 4usize;
        let tight_h = 4usize;
        let mut tight = vec![0u8; tight_w * tight_h + tight_w * (tight_h / 2)];
        tight[..tight_w * tight_h].fill(77);
        tight[tight_w * tight_h..].fill(144);
        let tight_layout = SurfaceLayout {
            y_stride: tight_w,
            slice_height: 32,
            uv_stride: tight_w,
            crop_left: 0,
            crop_top: 0,
            crop_width: tight_w,
            crop_height: tight_h,
        };
        assert!(pack_nv12_contiguous(
            &tight,
            tight_layout,
            tight_h,
            &mut frame
        ));
        assert!(frame.y.iter().all(|&b| b == 77));
        assert!(frame.uv.iter().all(|&b| b == 144));
    }

    #[test]
    fn unpack_nv12_deinterleaves_uv_with_stride_and_crop() {
        let stride = 12usize;
        let slice_h = 8usize;
        let mut raw = vec![0u8; stride * slice_h + stride * (slice_h / 2)];
        for r in 0..6 {
            for c in 0..8 {
                raw[r * stride + c] = (r * 10 + c) as u8;
            }
        }
        let uv_base = stride * slice_h;
        for r in 0..3 {
            for c in 0..4 {
                raw[uv_base + r * stride + c * 2] = (100 + r * 10 + c) as u8;
                raw[uv_base + r * stride + c * 2 + 1] = (200 + r * 10 + c) as u8;
            }
        }

        let layout = SurfaceLayout {
            y_stride: stride,
            slice_height: slice_h,
            uv_stride: stride,
            crop_left: 2,
            crop_top: 2,
            crop_width: 4,
            crop_height: 4,
        };
        let mut frame = Yuv420Frame::default();
        assert!(unpack_nv12_to_i420(&raw, layout, 6, &mut frame));
        assert_eq!((frame.width, frame.height), (4, 4));
        assert_eq!(
            frame.y,
            [
                22, 23, 24, 25, 32, 33, 34, 35, 42, 43, 44, 45, 52, 53, 54, 55
            ]
        );
        assert_eq!(frame.u, [111, 112, 121, 122]);
        assert_eq!(frame.v, [211, 212, 221, 222]);
    }

    #[test]
    fn unpack_i420_handles_fallback_slice_height() {
        let y_stride = 8usize;
        let actual_h = 4usize;
        let uv_stride = 4usize;
        let mut raw = vec![0u8; y_stride * actual_h + 2 * uv_stride * (actual_h / 2)];
        raw[..y_stride * actual_h].fill(40);
        let u_base = y_stride * actual_h;
        let v_base = u_base + uv_stride * (actual_h / 2);
        raw[u_base..v_base].fill(90);
        raw[v_base..].fill(180);

        let layout = SurfaceLayout {
            y_stride,
            slice_height: 16, // Overstated slice-height quirk.
            uv_stride,
            crop_left: 0,
            crop_top: 0,
            crop_width: 4,
            crop_height: 4,
        };
        let mut frame = Yuv420Frame::default();
        assert!(unpack_i420_to_i420(&raw, layout, actual_h, &mut frame));
        assert!(frame.y.iter().all(|&b| b == 40));
        assert!(frame.u.iter().all(|&b| b == 90));
        assert!(frame.v.iter().all(|&b| b == 180));
    }

    #[test]
    fn mixdown_pcm_converts_mono_and_stereo() {
        let mut out = Vec::new();
        let mut mono_i16 = Vec::new();
        mono_i16.extend_from_slice(&16384i16.to_le_bytes());
        mixdown_i16_le_to_stereo(&mono_i16, 1, &mut out);
        assert_eq!(out.len(), 2);
        assert!((out[0] - 0.5).abs() < 1e-4);
        assert!((out[1] - 0.5).abs() < 1e-4);

        let mut stereo_f32 = Vec::new();
        stereo_f32.extend_from_slice(&0.25f32.to_le_bytes());
        stereo_f32.extend_from_slice(&(-0.75f32).to_le_bytes());
        mixdown_f32_le_to_stereo(&stereo_f32, 2, &mut out);
        assert_eq!(out, [0.25, -0.75]);
    }
}
