//! Zero-allocation streaming MS-ADPCM / PCM16 decoder and cubic Hermite resampler over shared
//! `Arc<[u8]>` archive buffers.
//!
//! Unlike a borrowed decoder, [`OwnedAudioStream`] holds an `Arc<[u8]>` plus byte range so active
//! voices are `Send + 'static` (required by `cpal` / AAudio / WebAudio callbacks) with zero
//! `unsafe`, zero full-track decompression, and zero heap allocations during rendering (all
//! MS-ADPCM block buffers and staging buffers are pre-allocated once per voice slot).

use std::ops::Range;
use std::sync::Arc;

use m2_media::{AudioCodec, LoopRange, WaveFormat};

use crate::dsp::hermite4;

/// Standard 16-entry MS-ADPCM step-size adaptation table (identical to `m2-media`).
const ADAPTATION_TABLE: [i64; 16] = [
    230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230,
];

/// Scale factor converting signed 16-bit PCM samples (`-32768..=32767`) to normalized `f32`.
const I16_TO_F32_SCALE: f32 = 1.0 / 32768.0;

/// Default capacity (in `i16` samples) of the reusable MS-ADPCM single-block decode buffer per
/// voice slot (2048 `i16` = 4 KiB; standard SGRE stereo 512-sample blocks use 1024 `i16`).
pub const DEFAULT_ADPCM_BLOCK_CAP: usize = 2048;

/// Number of decoded stereo frames buffered per staging refill (256 frames = 2 KiB).
pub const STAGING_FRAMES: usize = 256;

/// Streaming block-by-block decoder over a shared `Arc<[u8]>` payload.
///
/// Produces bit-identical samples to [`m2_media::AudioStream`] while keeping the decoded block
/// buffer externally owned so a voice slot reuses the same memory across its lifetime.
pub struct OwnedAudioStream {
    buffer: Arc<[u8]>,
    data_range: Range<usize>,
    format: WaveFormat,
    total_frames: u64,
    loop_range: Option<LoopRange>,
    looping: bool,
    current_frame: u64,
    cached_block_idx: Option<usize>,
    cached_block_frames: usize,
}

impl OwnedAudioStream {
    /// Constructs a new streaming decoder borrowing a slice range inside `buffer`.
    pub fn new(
        buffer: Arc<[u8]>,
        data_range: Range<usize>,
        format: WaveFormat,
        loop_range: Option<LoopRange>,
        looping: bool,
    ) -> Self {
        let data = &buffer[data_range.clone()];
        let total_frames = format.total_frames(data);
        let clamped_loop = loop_range.and_then(|lr| {
            let end = lr.end_frame.min(total_frames);
            (lr.start_frame < end).then_some(LoopRange {
                start_frame: lr.start_frame,
                end_frame: end,
            })
        });
        Self {
            buffer,
            data_range,
            format,
            total_frames,
            loop_range: clamped_loop,
            looping,
            current_frame: 0,
            cached_block_idx: None,
            cached_block_frames: 0,
        }
    }

    /// Returns the required minimum `block_buf` length in `i16` samples for this stream.
    #[inline]
    pub fn required_block_buf_len(&self) -> usize {
        match self.format.codec {
            AudioCodec::Pcm16 => 0,
            AudioCodec::MsAdpcm {
                samples_per_block, ..
            } => usize::from(samples_per_block) * usize::from(self.format.channels),
        }
    }

    /// Returns the underlying [`WaveFormat`].
    #[inline]
    pub const fn format(&self) -> &WaveFormat {
        &self.format
    }

    /// Returns total decodable sample frames.
    #[inline]
    pub const fn total_frames(&self) -> u64 {
        self.total_frames
    }

    /// Returns the current frame cursor inside the source stream.
    #[inline]
    pub const fn position_frames(&self) -> u64 {
        self.current_frame
    }

    /// Returns the active loop range, if any.
    #[inline]
    pub const fn loop_range(&self) -> Option<LoopRange> {
        self.loop_range
    }

    /// Enables or disables looping.
    #[inline]
    pub fn set_looping(&mut self, looping: bool) {
        self.looping = looping;
    }

    /// Returns `true` if looping is enabled and a valid loop range is present.
    #[inline]
    pub const fn is_looping(&self) -> bool {
        self.looping && self.loop_range.is_some()
    }

    /// Seeks in O(1) to the exact sample frame `frame` (clamped to `0..=total_frames`).
    #[inline]
    pub fn seek(&mut self, frame: u64) {
        self.current_frame = frame.min(self.total_frames);
    }

    /// Decodes up to `out_stereo.len() / 2` stereo frames into `out_stereo` using the caller's
    /// pre-allocated `block_buf` (zero heap allocations). Mono sources are duplicated to L and R.
    pub fn read_stereo_f32(&mut self, out_stereo: &mut [f32], block_buf: &mut [i16]) -> usize {
        let max_frames = out_stereo.len() / 2;
        let mut frames_written = 0usize;

        while frames_written < max_frames {
            let stop_frame = self.next_stop_frame();
            if self.current_frame >= stop_frame {
                if !self.try_wrap_loop() {
                    break;
                }
                continue;
            }

            let avail = (stop_frame - self.current_frame) as usize;
            let want = (max_frames - frames_written).min(avail);
            let dst = &mut out_stereo[frames_written * 2..(frames_written + want) * 2];
            let got = if self.format.channels == 2 {
                self.decode_contiguous_stereo(dst, want, block_buf)
            } else {
                self.decode_contiguous_mono_to_stereo(dst, want, block_buf)
            };
            if got == 0 {
                break;
            }
            self.current_frame += got as u64;
            frames_written += got;
        }

        frames_written
    }

    #[inline]
    fn encoded_data(&self) -> &[u8] {
        &self.buffer[self.data_range.clone()]
    }

    #[inline]
    fn next_stop_frame(&self) -> u64 {
        if self.looping
            && let Some(lr) = self.loop_range
        {
            return lr.end_frame;
        }
        self.total_frames
    }

    #[inline]
    fn try_wrap_loop(&mut self) -> bool {
        if self.looping
            && let Some(lr) = self.loop_range
            && self.current_frame >= lr.end_frame
        {
            self.current_frame = lr.start_frame;
            return true;
        }
        false
    }

    fn decode_contiguous_stereo(
        &mut self,
        dst: &mut [f32],
        want_frames: usize,
        block_buf: &mut [i16],
    ) -> usize {
        match self.format.codec {
            AudioCodec::Pcm16 => {
                let data = self.encoded_data();
                let byte_start = (self.current_frame as usize) * 4;
                let avail_frames = data.len().saturating_sub(byte_start) / 4;
                let n = want_frames.min(avail_frames);
                let src = &data[byte_start..byte_start + n * 4];
                for (out_s, bytes) in dst[..n * 2].iter_mut().zip(src.chunks_exact(2)) {
                    let s = i16::from_le_bytes([bytes[0], bytes[1]]);
                    *out_s = f32::from(s) * I16_TO_F32_SCALE;
                }
                n
            }
            AudioCodec::MsAdpcm {
                samples_per_block, ..
            } => {
                let spb = usize::from(samples_per_block);
                let block_idx = (self.current_frame as usize) / spb;
                let offset = (self.current_frame as usize) % spb;
                let block_frames = self.ensure_adpcm_block(block_idx, block_buf);
                if offset >= block_frames {
                    return 0;
                }
                let n = want_frames.min(block_frames - offset);
                let src = &block_buf[offset * 2..(offset + n) * 2];
                for (out_s, &s) in dst[..n * 2].iter_mut().zip(src) {
                    *out_s = f32::from(s) * I16_TO_F32_SCALE;
                }
                n
            }
        }
    }

    fn decode_contiguous_mono_to_stereo(
        &mut self,
        dst_stereo: &mut [f32],
        want_frames: usize,
        block_buf: &mut [i16],
    ) -> usize {
        match self.format.codec {
            AudioCodec::Pcm16 => {
                let data = self.encoded_data();
                let byte_start = (self.current_frame as usize) * 2;
                let avail_frames = data.len().saturating_sub(byte_start) / 2;
                let n = want_frames.min(avail_frames);
                let src = &data[byte_start..byte_start + n * 2];
                for (pair, bytes) in dst_stereo[..n * 2]
                    .chunks_exact_mut(2)
                    .zip(src.chunks_exact(2))
                {
                    let s = f32::from(i16::from_le_bytes([bytes[0], bytes[1]])) * I16_TO_F32_SCALE;
                    pair[0] = s;
                    pair[1] = s;
                }
                n
            }
            AudioCodec::MsAdpcm {
                samples_per_block, ..
            } => {
                let spb = usize::from(samples_per_block);
                let block_idx = (self.current_frame as usize) / spb;
                let offset = (self.current_frame as usize) % spb;
                let block_frames = self.ensure_adpcm_block(block_idx, block_buf);
                if offset >= block_frames {
                    return 0;
                }
                let n = want_frames.min(block_frames - offset);
                let src = &block_buf[offset..offset + n];
                for (pair, &s16) in dst_stereo[..n * 2].chunks_exact_mut(2).zip(src) {
                    let s = f32::from(s16) * I16_TO_F32_SCALE;
                    pair[0] = s;
                    pair[1] = s;
                }
                n
            }
        }
    }

    fn ensure_adpcm_block(&mut self, block_idx: usize, block_buf: &mut [i16]) -> usize {
        if self.cached_block_idx == Some(block_idx) {
            return self.cached_block_frames;
        }
        let AudioCodec::MsAdpcm {
            block_align,
            samples_per_block,
            coef_count,
            coefs,
        } = self.format.codec
        else {
            return 0;
        };

        let ba = usize::from(block_align);
        let spb = usize::from(samples_per_block);
        let channels = usize::from(self.format.channels);
        if block_buf.len() < spb * channels {
            return 0;
        }

        let data = self.encoded_data();
        let start = block_idx.saturating_mul(ba);
        if start >= data.len() {
            self.cached_block_idx = Some(block_idx);
            self.cached_block_frames = 0;
            return 0;
        }
        let end = (start + ba).min(data.len());
        let block = &data[start..end];
        let coef_slice = &coefs[..usize::from(coef_count)];

        let decoded_frames = if channels == 1 {
            decode_ms_adpcm_mono_block(block, spb, coef_slice, block_buf)
        } else {
            decode_ms_adpcm_stereo_block(block, spb, coef_slice, block_buf)
        };

        self.cached_block_idx = Some(block_idx);
        self.cached_block_frames = decoded_frames;
        decoded_frames
    }
}

/// 4-frame sliding cubic Hermite resampler with a zero-overhead 1:1 unity fast path.
///
/// Uses `f64` fractional phase accumulation so looping BGM tracks never suffer float drift.
/// Because the underlying stream wraps seamlessly at loop boundaries, the 4-frame interpolation
/// window spans `[loop_end - 2, loop_end - 1, loop_start, loop_start + 1]` cleanly with no click.
pub struct ResamplerState {
    hist: [[f32; 2]; 4],
    /// Number of real source frames still sitting in `hist[1..]` before true EOF.
    /// `0` means the source stream has completely finished.
    valid_ahead: u8,
    eof: bool,
    frac: f64,
    src_pos: usize,
    src_len: usize,
}

impl ResamplerState {
    /// Creates an unprimed resampler state.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            hist: [[0.0; 2]; 4],
            valid_ahead: 0,
            eof: true,
            frac: 0.0,
            src_pos: 0,
            src_len: 0,
        }
    }

    /// Primes the 4-frame Hermite history window from a frame producer closure.
    ///
    /// `fill` writes interleaved stereo frames into `staging` and returns the number of frames
    /// written (0 indicates EOF).
    pub fn prime<F>(&mut self, staging: &mut [f32], mut fill: F)
    where
        F: FnMut(&mut [f32]) -> usize,
    {
        self.hist = [[0.0; 2]; 4];
        self.valid_ahead = 0;
        self.eof = false;
        self.frac = 0.0;
        self.src_pos = 0;
        self.src_len = 0;

        let Some(f1) = self.pull_frame(staging, &mut fill) else {
            self.eof = true;
            return;
        };
        // Duplicate first sample into y0 so startup slope is well-behaved.
        self.hist[0] = f1;
        self.hist[1] = f1;
        self.valid_ahead = 1;

        if let Some(f2) = self.pull_frame(staging, &mut fill) {
            self.hist[2] = f2;
            self.valid_ahead = 2;
            if let Some(f3) = self.pull_frame(staging, &mut fill) {
                self.hist[3] = f3;
                self.valid_ahead = 3;
            }
        }
    }

    /// Returns `true` when all source frames have been consumed and emitted.
    #[inline]
    pub const fn is_finished(&self) -> bool {
        self.valid_ahead == 0
    }

    /// Produces the next stereo frame at playback rate `step` (`source_rate / out_rate * pitch`).
    ///
    /// Returns `None` once the source stream reaches EOF and drains its final sample.
    #[inline(always)]
    pub fn next_frame<F>(&mut self, step: f64, staging: &mut [f32], mut fill: F) -> Option<[f32; 2]>
    where
        F: FnMut(&mut [f32]) -> usize,
    {
        if self.valid_ahead == 0 {
            return None;
        }

        let out = if self.frac == 0.0 {
            self.hist[1]
        } else {
            let t = self.frac as f32;
            [
                hermite4(
                    self.hist[0][0],
                    self.hist[1][0],
                    self.hist[2][0],
                    self.hist[3][0],
                    t,
                ),
                hermite4(
                    self.hist[0][1],
                    self.hist[1][1],
                    self.hist[2][1],
                    self.hist[3][1],
                    t,
                ),
            ]
        };

        self.frac += step;
        let adv = self.frac as usize;
        if adv > 0 {
            self.frac -= adv as f64;
            for _ in 0..adv {
                self.shift_one(staging, &mut fill);
                if self.valid_ahead == 0 {
                    break;
                }
            }
        }

        Some(out)
    }

    /// Unity-rate (1:1) fast path when `source_rate == output_rate`, `pitch == 1.0`, and
    /// `frac == 0.0`. Still maintains `hist[0..4]` so changing pitch later is click-free.
    #[inline(always)]
    pub fn next_frame_unity<F>(&mut self, staging: &mut [f32], mut fill: F) -> Option<[f32; 2]>
    where
        F: FnMut(&mut [f32]) -> usize,
    {
        if self.valid_ahead == 0 {
            return None;
        }
        let out = self.hist[1];
        self.shift_one(staging, &mut fill);
        Some(out)
    }

    /// Returns `true` if `step` is effectively `1.0` and fractional phase is `0.0`.
    #[inline]
    pub fn is_unity(&self, step: f64) -> bool {
        (step - 1.0).abs() < 1e-9 && self.frac == 0.0
    }

    #[inline(always)]
    fn shift_one<F>(&mut self, staging: &mut [f32], fill: &mut F)
    where
        F: FnMut(&mut [f32]) -> usize,
    {
        self.hist[0] = self.hist[1];
        self.hist[1] = self.hist[2];
        self.hist[2] = self.hist[3];

        if let Some(next) = self.pull_frame(staging, fill) {
            self.hist[3] = next;
        } else {
            self.hist[3] = [0.0, 0.0];
            self.valid_ahead = self.valid_ahead.saturating_sub(1);
        }
    }

    #[inline(always)]
    fn pull_frame<F>(&mut self, staging: &mut [f32], fill: &mut F) -> Option<[f32; 2]>
    where
        F: FnMut(&mut [f32]) -> usize,
    {
        if self.src_pos < self.src_len {
            let idx = self.src_pos * 2;
            self.src_pos += 1;
            return Some([staging[idx], staging[idx + 1]]);
        }
        if self.eof {
            return None;
        }
        let got = fill(staging);
        if got == 0 {
            self.eof = true;
            self.src_pos = 0;
            self.src_len = 0;
            return None;
        }
        self.src_pos = 1;
        self.src_len = got;
        Some([staging[0], staging[1]])
    }
}

#[inline(always)]
fn expand_nibble(
    nibble: u8,
    coef1: i32,
    coef2: i32,
    delta: &mut i32,
    samp1: &mut i32,
    samp2: &mut i32,
) -> i16 {
    let signed_nibble = if nibble >= 8 {
        i32::from(nibble) - 16
    } else {
        i32::from(nibble)
    };
    let pred = ((*samp1 * coef1 + *samp2 * coef2) / 256)
        .saturating_add(signed_nibble.saturating_mul(*delta));
    let clamped = pred.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
    *samp2 = *samp1;
    *samp1 = clamped;
    let next_delta = (ADAPTATION_TABLE[usize::from(nibble & 0x0f)] * i64::from(*delta)) >> 8;
    *delta = next_delta.clamp(16, i64::from(i32::MAX / 768)) as i32;
    clamped as i16
}

fn decode_ms_adpcm_mono_block(
    block: &[u8],
    samples_per_block: usize,
    coefs: &[(i16, i16)],
    out: &mut [i16],
) -> usize {
    if block.len() < 7 || coefs.is_empty() || out.len() < 2 {
        return 0;
    }
    let pred_idx = usize::from(block[0]).min(coefs.len() - 1);
    let (c1, c2) = coefs[pred_idx];
    let coef1 = i32::from(c1);
    let coef2 = i32::from(c2);

    let mut delta = i32::from(read_i16_le(block, 1));
    let mut samp1 = i32::from(read_i16_le(block, 3));
    let mut samp2 = i32::from(read_i16_le(block, 5));

    out[0] = samp2 as i16;
    out[1] = samp1 as i16;
    let mut written = 2usize;
    let max_out = samples_per_block.min(out.len());

    for &byte in &block[7..] {
        if written >= max_out {
            break;
        }
        out[written] = expand_nibble(byte >> 4, coef1, coef2, &mut delta, &mut samp1, &mut samp2);
        written += 1;
        if written >= max_out {
            break;
        }
        out[written] = expand_nibble(
            byte & 0x0f,
            coef1,
            coef2,
            &mut delta,
            &mut samp1,
            &mut samp2,
        );
        written += 1;
    }

    written
}

fn decode_ms_adpcm_stereo_block(
    block: &[u8],
    samples_per_block: usize,
    coefs: &[(i16, i16)],
    out: &mut [i16],
) -> usize {
    if block.len() < 14 || coefs.is_empty() || out.len() < 4 {
        return 0;
    }
    let p0 = usize::from(block[0]).min(coefs.len() - 1);
    let p1 = usize::from(block[1]).min(coefs.len() - 1);
    let (c1_l, c2_l) = (i32::from(coefs[p0].0), i32::from(coefs[p0].1));
    let (c1_r, c2_r) = (i32::from(coefs[p1].0), i32::from(coefs[p1].1));

    let mut delta_l = i32::from(read_i16_le(block, 2));
    let mut delta_r = i32::from(read_i16_le(block, 4));
    let mut samp1_l = i32::from(read_i16_le(block, 6));
    let mut samp1_r = i32::from(read_i16_le(block, 8));
    let mut samp2_l = i32::from(read_i16_le(block, 10));
    let mut samp2_r = i32::from(read_i16_le(block, 12));

    out[0] = samp2_l as i16;
    out[1] = samp2_r as i16;
    out[2] = samp1_l as i16;
    out[3] = samp1_r as i16;
    let mut frames = 2usize;
    let max_frames = samples_per_block.min(out.len() / 2);

    for &byte in &block[14..] {
        if frames >= max_frames {
            break;
        }
        let l = expand_nibble(
            byte >> 4,
            c1_l,
            c2_l,
            &mut delta_l,
            &mut samp1_l,
            &mut samp2_l,
        );
        let r = expand_nibble(
            byte & 0x0f,
            c1_r,
            c2_r,
            &mut delta_r,
            &mut samp1_r,
            &mut samp2_r,
        );
        out[frames * 2] = l;
        out[frames * 2 + 1] = r;
        frames += 1;
    }

    frames
}

#[inline]
fn read_i16_le(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use m2_media::{AudioStream, WAVE_FORMAT_MS_ADPCM};

    const STD_COEFS: [(i16, i16); 7] = [
        (256, 0),
        (512, -256),
        (0, 0),
        (192, 64),
        (240, 0),
        (460, -208),
        (392, -232),
    ];

    #[test]
    fn owned_stream_matches_m2_media_bit_for_bit() {
        let mut fmt_bytes = Vec::with_capacity(50);
        fmt_bytes.extend_from_slice(&WAVE_FORMAT_MS_ADPCM.to_le_bytes());
        fmt_bytes.extend_from_slice(&2u16.to_le_bytes()); // stereo
        fmt_bytes.extend_from_slice(&48_000u32.to_le_bytes());
        fmt_bytes.extend_from_slice(&48_000u32.to_le_bytes());
        fmt_bytes.extend_from_slice(&16u16.to_le_bytes()); // block_align = 14 + 2
        fmt_bytes.extend_from_slice(&4u16.to_le_bytes());
        fmt_bytes.extend_from_slice(&32u16.to_le_bytes());
        fmt_bytes.extend_from_slice(&4u16.to_le_bytes()); // samples_per_block
        fmt_bytes.extend_from_slice(&7u16.to_le_bytes());
        for &(c1, c2) in &STD_COEFS {
            fmt_bytes.extend_from_slice(&c1.to_le_bytes());
            fmt_bytes.extend_from_slice(&c2.to_le_bytes());
        }
        let fmt = WaveFormat::parse(&fmt_bytes).unwrap();

        let mut data = Vec::new();
        // Block 0
        data.extend_from_slice(&[0, 2]);
        data.extend_from_slice(&100i16.to_le_bytes());
        data.extend_from_slice(&200i16.to_le_bytes());
        data.extend_from_slice(&1000i16.to_le_bytes());
        data.extend_from_slice(&(-500i16).to_le_bytes());
        data.extend_from_slice(&500i16.to_le_bytes());
        data.extend_from_slice(&(-250i16).to_le_bytes());
        data.extend_from_slice(&[0x2f, 0x03]);
        // Block 1
        data.extend_from_slice(&[1, 3]);
        data.extend_from_slice(&150i16.to_le_bytes());
        data.extend_from_slice(&120i16.to_le_bytes());
        data.extend_from_slice(&(-800i16).to_le_bytes());
        data.extend_from_slice(&900i16.to_le_bytes());
        data.extend_from_slice(&(-400i16).to_le_bytes());
        data.extend_from_slice(&450i16.to_le_bytes());
        data.extend_from_slice(&[0x4a, 0x71]);

        let lr = Some(LoopRange {
            start_frame: 2,
            end_frame: 7,
        });
        let mut reference = AudioStream::new(fmt, &data, lr, true);
        let shared: Arc<[u8]> = Arc::from(data.clone());
        let mut owned = OwnedAudioStream::new(shared, 0..data.len(), fmt, lr, true);
        let mut block_buf = vec![0i16; owned.required_block_buf_len()];

        let mut ref_out = [0.0f32; 40];
        let mut own_out = [0.0f32; 40];
        assert_eq!(reference.read_stereo_f32(&mut ref_out), 20);
        assert_eq!(owned.read_stereo_f32(&mut own_out, &mut block_buf), 20);
        assert_eq!(ref_out, own_out);
    }
}
