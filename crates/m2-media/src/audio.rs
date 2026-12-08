//! PSB v3 `sound_archive` parser and streaming MS-ADPCM / PCM 16-bit audio decoder.
//!
//! Verified against `proton/sound` (672 entries) and `proton/voice` (14,475 entries):
//! - Entries with `id = "sound"` are archive index manifests (4 in `proton/sound`).
//! - Entries with `id = "sound_archive"` store one or more named tracks under `voice.<name>`
//!   (for example `syssearc` holds 6 UI sound effects), each with `channelList[0].archData`
//!   containing `fmt` (`WAVEFORMATEX` / `ADPCMWAVEFORMAT`), `data` (encoded bytes), and an
//!   optional `loop` list `[start_frame, length_frames]`.
//! - All `proton/sound` and `proton/voice` tracks use exclusively 16-bit PCM (`0x0001`) or
//!   4-bit MS-ADPCM (`0x0002`, 50-byte `ADPCMWAVEFORMAT` with 7 standard predictor coefficient
//!   pairs, 512 samples/block). Legacy Windows `sound` archives also contain xWMA (`0x0161`),
//!   which is explicitly rejected with [`UnsupportedCodec::Xwma`].
//!
//! [`AudioStream`] decodes strictly block-by-block into a tiny reusable buffer (at most one
//! MS-ADPCM block, 2 KiB for stereo 512-sample blocks), supports O(1) sample-accurate seeking
//! and seamless mid-buffer looping, and provides RMS amplitude computation for E-mote lip-sync.

use m2_archive::{ObjectRef, PsbRef};

use crate::error::{Error, Result, UnsupportedCodec};

/// WAVE format tag for uncompressed signed 16-bit little-endian PCM.
pub const WAVE_FORMAT_PCM: u16 = 0x0001;
/// WAVE format tag for 4-bit Microsoft ADPCM.
pub const WAVE_FORMAT_MS_ADPCM: u16 = 0x0002;
/// WAVE format tag for Windows xWMA (unsupported; use `proton/` archives).
pub const WAVE_FORMAT_XWMA: u16 = 0x0161;

/// Maximum number of MS-ADPCM predictor coefficient pairs supported without heap allocation.
/// Standard MS-ADPCM uses 7 pairs.
pub const MAX_ADPCM_COEFS: usize = 16;

/// Standard 16-entry MS-ADPCM step-size adaptation table (Microsoft Multimedia specification).
const ADAPTATION_TABLE: [i64; 16] = [
    230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230,
];

/// Scale factor converting signed 16-bit PCM samples (`-32768..=32767`) to normalized `f32`.
const I16_TO_F32_SCALE: f32 = 1.0 / 32768.0;

/// Decoded audio codec parameters parsed from `archData.fmt`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum AudioCodec {
    /// Signed 16-bit little-endian interleaved PCM (`wFormatTag = 0x0001`).
    Pcm16,
    /// 4-bit Microsoft ADPCM (`wFormatTag = 0x0002`, `ADPCMWAVEFORMAT`).
    MsAdpcm {
        /// Encoded byte length of one self-contained ADPCM block (`nBlockAlign`).
        block_align: u16,
        /// Number of decoded sample frames per full block (`wSamplesPerBlock`).
        samples_per_block: u16,
        /// Number of valid predictor pairs in `coefs` (`wNumCoef`, typically 7).
        coef_count: u8,
        /// Fixed-size table of `(coef1, coef2)` predictor pairs (avoids heap allocation).
        coefs: [(i16, i16); MAX_ADPCM_COEFS],
    },
}

/// Parsed `WAVEFORMATEX` / `ADPCMWAVEFORMAT` audio header.
///
/// `Copy` because all fields including the MS-ADPCM coefficient table are fixed-size value types.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct WaveFormat {
    /// Number of interleaved audio channels (`1` = mono, `2` = stereo).
    pub channels: u16,
    /// Playback sample rate in Hz.
    pub sample_rate: u32,
    /// Nominal average bytes per second recorded in the header.
    pub avg_bytes_per_sec: u32,
    /// Byte alignment per frame (PCM) or per block (MS-ADPCM).
    pub block_align: u16,
    /// Bits per sample (`16` for PCM, `4` for MS-ADPCM).
    pub bits_per_sample: u16,
    /// Codec-specific decoding parameters.
    pub codec: AudioCodec,
}

impl WaveFormat {
    /// Parses a `WAVEFORMATEX` (16+ bytes) or `ADPCMWAVEFORMAT` (50+ bytes) chunk.
    ///
    /// # Errors
    /// Returns [`Error::UnsupportedCodec`] for xWMA (`0x0161`) or unknown format tags, and
    /// [`Error::InvalidAudioFormat`] if the header is truncated or internally inconsistent.
    pub fn parse(fmt: &[u8]) -> Result<Self> {
        if fmt.len() < 16 {
            return Err(Error::InvalidAudioFormat(
                "WAVEFORMATEX shorter than 16 bytes",
            ));
        }
        let format_tag = read_u16_le(fmt, 0);
        let channels = read_u16_le(fmt, 2);
        let sample_rate = read_u32_le(fmt, 4);
        let avg_bytes_per_sec = read_u32_le(fmt, 8);
        let block_align = read_u16_le(fmt, 12);
        let bits_per_sample = read_u16_le(fmt, 14);

        match format_tag {
            WAVE_FORMAT_XWMA => return Err(Error::UnsupportedCodec(UnsupportedCodec::Xwma)),
            WAVE_FORMAT_PCM | WAVE_FORMAT_MS_ADPCM => {}
            other => return Err(Error::UnsupportedCodec(UnsupportedCodec::Unknown(other))),
        }

        if channels != 1 && channels != 2 {
            return Err(Error::InvalidAudioFormat(
                "only mono (1) and stereo (2) channels are supported",
            ));
        }
        if sample_rate == 0 {
            return Err(Error::InvalidAudioFormat("sample rate must be non-zero"));
        }

        let codec = match format_tag {
            WAVE_FORMAT_PCM => {
                if bits_per_sample != 16 {
                    return Err(Error::InvalidAudioFormat(
                        "only 16-bit PCM is supported for format tag 0x0001",
                    ));
                }
                let expected_align = channels * 2;
                if block_align != expected_align {
                    return Err(Error::InvalidAudioFormat(
                        "PCM16 nBlockAlign does not match channels * 2",
                    ));
                }
                AudioCodec::Pcm16
            }
            WAVE_FORMAT_MS_ADPCM => {
                if bits_per_sample != 4 {
                    return Err(Error::InvalidAudioFormat(
                        "MS-ADPCM requires wBitsPerSample == 4",
                    ));
                }
                if fmt.len() < 22 {
                    return Err(Error::InvalidAudioFormat(
                        "ADPCMWAVEFORMAT shorter than 22 bytes",
                    ));
                }
                let cb_size = usize::from(read_u16_le(fmt, 16));
                let samples_per_block = read_u16_le(fmt, 18);
                let num_coef = usize::from(read_u16_le(fmt, 20));
                if samples_per_block < 2 {
                    return Err(Error::InvalidAudioFormat(
                        "MS-ADPCM wSamplesPerBlock must be at least 2",
                    ));
                }
                if num_coef == 0 || num_coef > MAX_ADPCM_COEFS {
                    return Err(Error::InvalidAudioFormat(
                        "MS-ADPCM wNumCoef must be in 1..=16",
                    ));
                }
                let required_extra = 4 + num_coef * 4;
                if cb_size < required_extra || fmt.len() < 18 + required_extra {
                    return Err(Error::InvalidAudioFormat(
                        "ADPCMWAVEFORMAT truncated before coefficient table",
                    ));
                }
                let header_bytes = usize::from(channels) * 7;
                let nibbles = usize::from(samples_per_block - 2) * usize::from(channels);
                let min_block_align = header_bytes + nibbles.div_ceil(2);
                if usize::from(block_align) < min_block_align {
                    return Err(Error::InvalidAudioFormat(
                        "MS-ADPCM nBlockAlign too small for wSamplesPerBlock",
                    ));
                }

                let mut coefs = [(0i16, 0i16); MAX_ADPCM_COEFS];
                for (i, slot) in coefs.iter_mut().take(num_coef).enumerate() {
                    let off = 22 + i * 4;
                    let c1 = read_i16_le(fmt, off);
                    let c2 = read_i16_le(fmt, off + 2);
                    *slot = (c1, c2);
                }

                AudioCodec::MsAdpcm {
                    block_align,
                    samples_per_block,
                    coef_count: num_coef as u8,
                    coefs,
                }
            }
            _ => unreachable!("validated above"),
        };

        Ok(Self {
            channels,
            sample_rate,
            avg_bytes_per_sec,
            block_align,
            bits_per_sample,
            codec,
        })
    }

    /// Computes the total number of decodable sample frames contained in `data`.
    pub fn total_frames(&self, data: &[u8]) -> u64 {
        match self.codec {
            AudioCodec::Pcm16 => (data.len() / usize::from(self.block_align)) as u64,
            AudioCodec::MsAdpcm {
                block_align,
                samples_per_block,
                ..
            } => {
                let ba = usize::from(block_align);
                let spb = usize::from(samples_per_block);
                let full_blocks = data.len() / ba;
                let rem = data.len() % ba;
                let header_bytes = usize::from(self.channels) * 7;
                let partial_frames = if rem >= header_bytes {
                    let nibble_frames = ((rem - header_bytes) * 2) / usize::from(self.channels);
                    (2 + nibble_frames).min(spb)
                } else {
                    0
                };
                (full_blocks as u64) * (spb as u64) + (partial_frames as u64)
            }
        }
    }
}

/// Inclusive-start, exclusive-end sample-frame loop range (`start_frame < end_frame`).
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct LoopRange {
    /// First sample frame of the loop body.
    pub start_frame: u64,
    /// Frame position at which playback wraps back to [`Self::start_frame`].
    pub end_frame: u64,
}

/// Loop mode declared in `voice.<name>.loop`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum LoopMode {
    /// Non-looping one-shot track (`loop = 0`).
    None,
    /// Full-track loop (`loop = 1`, `0..total_frames`).
    WholeTrack,
    /// Explicit intro + loop range (`loop = 2`, `start..end`).
    Range(LoopRange),
}

/// Classification of a PSB stored in `sound` / `voice` archives.
#[derive(Debug, Copy, Clone)]
pub enum SoundPsb<'a> {
    /// Playable `id = "sound_archive"` containing one or more voices.
    Archive(SoundArchive<'a>),
    /// Manifest entry (`id = "sound"`) listing child archive names under `archive`.
    Manifest(ObjectRef<'a>),
}

impl<'a> SoundPsb<'a> {
    /// Parses a PSB v3 buffer as either a [`SoundArchive`] or a sound manifest.
    ///
    /// # Errors
    /// Returns an error if the PSB is invalid or has an unrecognised root `id`.
    pub fn parse(psb: PsbRef<'a>) -> Result<Self> {
        let root = psb.root_object()?;
        match root.get("id")?.and_then(|v| v.as_str()) {
            Some("sound_archive") => Ok(Self::Archive(SoundArchive::from_root(root)?)),
            Some("sound") => Ok(Self::Manifest(root)),
            _ => Err(Error::InvalidSoundArchive(
                "PSB root `id` is neither `sound_archive` nor `sound`",
            )),
        }
    }

    /// Parses raw PSB bytes as either a [`SoundArchive`] or a sound manifest.
    ///
    /// # Errors
    /// Propagates PSB parsing or sound archive structure errors.
    pub fn parse_bytes(data: &'a [u8]) -> Result<Self> {
        Self::parse(PsbRef::parse(data)?)
    }
}

/// Zero-copy view over a PSB v3 `id = "sound_archive"` buffer.
///
/// `Copy` because it only wraps the borrowed PSB `voice` object view.
#[derive(Debug, Copy, Clone)]
pub struct SoundArchive<'a> {
    voice_obj: ObjectRef<'a>,
}

impl<'a> SoundArchive<'a> {
    /// Parses a PSB v3 `sound_archive` from raw bytes.
    ///
    /// # Errors
    /// Returns an error if the PSB is malformed, `id` is not `"sound_archive"`, or `voice` is
    /// missing.
    pub fn parse_bytes(data: &'a [u8]) -> Result<Self> {
        let psb = PsbRef::parse(data)?;
        Self::parse(psb)
    }

    /// Parses a PSB v3 `sound_archive` from an already-parsed [`PsbRef`].
    ///
    /// # Errors
    /// Returns an error if `id` is not `"sound_archive"` or `voice` is missing.
    pub fn parse(psb: PsbRef<'a>) -> Result<Self> {
        let root = psb.root_object()?;
        let id = root.get("id")?.and_then(|v| v.as_str());
        if id != Some("sound_archive") {
            return Err(Error::InvalidSoundArchive(
                "PSB root `id` is not `sound_archive`",
            ));
        }
        Self::from_root(root)
    }

    fn from_root(root: ObjectRef<'a>) -> Result<Self> {
        let voice_obj =
            root.get("voice")?
                .and_then(|v| v.as_object())
                .ok_or(Error::InvalidSoundArchive(
                    "missing or non-object `voice` table",
                ))?;
        Ok(Self { voice_obj })
    }

    /// Returns the number of named voices stored in this archive (usually 1; up to 6 in `syssearc`).
    #[inline]
    pub fn voice_count(&self) -> usize {
        self.voice_obj.len()
    }

    /// Looks up a voice by name with zero heap allocation.
    ///
    /// # Errors
    /// Returns an error if the matched voice has an invalid header or unsupported codec (such as
    /// [`UnsupportedCodec::Xwma`]).
    pub fn get_voice(&self, name: &str) -> Result<Option<SoundVoice<'a>>> {
        let Some(val) = self.voice_obj.get(name)? else {
            return Ok(None);
        };
        let obj = val
            .as_object()
            .ok_or(Error::InvalidSoundArchive("voice entry is not an object"))?;
        parse_sound_voice(obj).map(Some)
    }

    /// Returns the first voice in this archive, if any.
    ///
    /// # Errors
    /// Returns an error if the voice entry is malformed or uses an unsupported codec.
    pub fn first_voice(&self) -> Result<Option<SoundVoice<'a>>> {
        let Some((_, val)) = self.voice_obj.entry_by_slot(0)? else {
            return Ok(None);
        };
        let obj = val
            .as_object()
            .ok_or(Error::InvalidSoundArchive("voice entry is not an object"))?;
        parse_sound_voice(obj).map(Some)
    }

    /// Visits every `(name, SoundVoice)` in the archive, reusing one key buffer (zero per-voice
    /// heap allocation).
    ///
    /// # Errors
    /// Propagates any PSB parsing, codec, or callback error.
    pub fn for_each_voice<F>(&self, mut f: F) -> Result<()>
    where
        F: FnMut(&str, SoundVoice<'a>) -> Result<()>,
    {
        let psb = self.voice_obj.psb();
        let mut key_buf = String::new();
        for slot in 0..self.voice_obj.len() {
            let Some((name_id, val)) = self.voice_obj.entry_by_slot(slot)? else {
                continue;
            };
            psb.resolve_name_into(name_id, &mut key_buf)?;
            let obj = val
                .as_object()
                .ok_or(Error::InvalidSoundArchive("voice entry is not an object"))?;
            let voice = parse_sound_voice(obj)?;
            f(&key_buf, voice)?;
        }
        Ok(())
    }
}

/// Zero-copy metadata and borrowed encoded payload for one playable voice inside a [`SoundArchive`].
///
/// `Copy` because all fields are primitives and borrowed slices into the PSB buffer.
#[derive(Debug, Copy, Clone)]
pub struct SoundVoice<'a> {
    /// Parsed `WAVEFORMATEX` / `ADPCMWAVEFORMAT` stream parameters.
    pub format: WaveFormat,
    /// Borrowed encoded audio bytes (`archData.data`).
    pub data: &'a [u8],
    /// Total number of decodable sample frames.
    pub total_frames: u64,
    /// Declared loop mode (`None`, `WholeTrack`, or `Range`).
    pub loop_mode: LoopMode,
    /// Effective sample-frame loop range, if looping metadata is present.
    pub loop_range: Option<LoopRange>,
    /// Optional original source path recorded in `voice.<name>.file`.
    pub source_file: Option<&'a str>,
}

impl<'a> SoundVoice<'a> {
    /// Returns the track duration in seconds (for one full non-looped pass).
    #[inline]
    pub fn duration_secs(&self) -> f64 {
        (self.total_frames as f64) / f64::from(self.format.sample_rate)
    }

    /// Creates a streaming block-by-block [`AudioStream`] borrowing this voice's encoded bytes.
    ///
    /// When `looping` is `true` and [`Self::loop_range`] is `Some`, playback seamlessly wraps from
    /// `loop_range.end_frame` back to `loop_range.start_frame`.
    pub fn stream(&self, looping: bool) -> AudioStream<'a> {
        AudioStream::new(self.format, self.data, self.loop_range, looping)
    }
}

/// Streaming block-by-block decoder for 4-bit MS-ADPCM and 16-bit PCM audio.
///
/// Never decodes an entire track into memory: for MS-ADPCM it keeps at most one decoded block
/// (`samples_per_block * channels` `i16` samples, 2 KiB for standard stereo 512-sample blocks),
/// and for PCM 16-bit it performs zero heap allocations.
pub struct AudioStream<'a> {
    format: WaveFormat,
    data: &'a [u8],
    total_frames: u64,
    loop_range: Option<LoopRange>,
    looping: bool,
    current_frame: u64,
    // Reused single-block PCM cache for MS-ADPCM (`samples_per_block * channels`, e.g. 1024 i16s =
    // 2 KiB); empty for PCM16. Avoids decoding the whole track or re-decoding per tiny read.
    block_buf: Vec<i16>,
    cached_block_idx: Option<usize>,
    cached_block_frames: usize,
}

impl<'a> AudioStream<'a> {
    /// Constructs a streaming decoder over raw encoded bytes `data`.
    pub fn new(
        format: WaveFormat,
        data: &'a [u8],
        loop_range: Option<LoopRange>,
        looping: bool,
    ) -> Self {
        let total_frames = format.total_frames(data);
        let clamped_loop = loop_range.and_then(|lr| {
            let end = lr.end_frame.min(total_frames);
            if lr.start_frame < end {
                Some(LoopRange {
                    start_frame: lr.start_frame,
                    end_frame: end,
                })
            } else {
                None
            }
        });

        let block_buf = match format.codec {
            AudioCodec::Pcm16 => Vec::new(),
            AudioCodec::MsAdpcm {
                samples_per_block, ..
            } => {
                // Single-block reusable cache allocated once at stream creation.
                vec![0i16; usize::from(samples_per_block) * usize::from(format.channels)]
            }
        };

        Self {
            format,
            data,
            total_frames,
            loop_range: clamped_loop,
            looping,
            current_frame: 0,
            block_buf,
            cached_block_idx: None,
            cached_block_frames: 0,
        }
    }

    /// Returns the underlying [`WaveFormat`].
    #[inline]
    pub const fn format(&self) -> &WaveFormat {
        &self.format
    }

    /// Returns the total number of decodable sample frames in the stream.
    #[inline]
    pub const fn total_frames(&self) -> u64 {
        self.total_frames
    }

    /// Returns the current playback cursor in sample frames.
    #[inline]
    pub const fn position_frames(&self) -> u64 {
        self.current_frame
    }

    /// Returns the clamped loop range, if any.
    #[inline]
    pub const fn loop_range(&self) -> Option<LoopRange> {
        self.loop_range
    }

    /// Enables or disables automatic looping at [`Self::loop_range`].
    #[inline]
    pub fn set_looping(&mut self, looping: bool) {
        self.looping = looping;
    }

    /// Returns whether looping is currently active (both enabled and a valid loop range exists).
    #[inline]
    pub const fn is_looping(&self) -> bool {
        self.looping && self.loop_range.is_some()
    }

    /// Seeks in O(1) to the exact sample frame `frame` (clamped to `0..=total_frames`).
    pub fn seek(&mut self, frame: u64) {
        self.current_frame = frame.min(self.total_frames);
    }

    /// Decodes interleaved `f32` samples (in native channel count: 1 for mono, 2 for stereo) into
    /// `out`, returning the number of **frames** written (`out` length is rounded down to a
    /// multiple of `format.channels`).
    ///
    /// Performs zero heap allocations and wraps seamlessly on [`LoopRange`] boundaries when
    /// looping is enabled.
    pub fn read_f32(&mut self, out: &mut [f32]) -> usize {
        let ch = usize::from(self.format.channels);
        let max_frames = out.len() / ch;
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
            let dst = &mut out[frames_written * ch..(frames_written + want) * ch];
            let got = self.decode_contiguous_native(dst, want);
            if got == 0 {
                break;
            }
            self.current_frame += got as u64;
            frames_written += got;
        }

        frames_written
    }

    /// Decodes interleaved **stereo** `f32` samples (`[L, R, L, R, ...]`) into `out_stereo`,
    /// duplicating mono streams across both channels. Returns the number of **frames** written.
    ///
    /// Performs zero heap allocations.
    pub fn read_stereo_f32(&mut self, out_stereo: &mut [f32]) -> usize {
        if self.format.channels == 2 {
            return self.read_f32(out_stereo);
        }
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
            let got = self.decode_contiguous_mono_to_stereo(dst, want);
            if got == 0 {
                break;
            }
            self.current_frame += got as u64;
            frames_written += got;
        }

        frames_written
    }

    /// Convenience helper for E-mote voice lip-sync: decodes native `f32` samples into `out` and
    /// returns `(frames_written, rms_amplitude)` in a single pass with zero allocation.
    pub fn read_f32_with_rms(&mut self, out: &mut [f32]) -> (usize, f32) {
        let frames = self.read_f32(out);
        let sample_count = frames * usize::from(self.format.channels);
        let rms = compute_rms(&out[..sample_count]);
        (frames, rms)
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

    fn decode_contiguous_native(&mut self, dst: &mut [f32], want_frames: usize) -> usize {
        let ch = usize::from(self.format.channels);
        match self.format.codec {
            AudioCodec::Pcm16 => {
                let frame_bytes = ch * 2;
                let byte_start = (self.current_frame as usize) * frame_bytes;
                let avail_frames = self
                    .data
                    .len()
                    .saturating_sub(byte_start)
                    .checked_div(frame_bytes)
                    .unwrap_or(0);
                let n = want_frames.min(avail_frames);
                let src = &self.data[byte_start..byte_start + n * frame_bytes];
                for (out_s, bytes) in dst[..n * ch].iter_mut().zip(src.chunks_exact(2)) {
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
                let block_frames = self.ensure_adpcm_block(block_idx);
                if offset >= block_frames {
                    return 0;
                }
                let n = want_frames.min(block_frames - offset);
                let src = &self.block_buf[offset * ch..(offset + n) * ch];
                for (out_s, &s) in dst[..n * ch].iter_mut().zip(src) {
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
    ) -> usize {
        match self.format.codec {
            AudioCodec::Pcm16 => {
                let byte_start = (self.current_frame as usize) * 2;
                let avail_frames = self.data.len().saturating_sub(byte_start) / 2;
                let n = want_frames.min(avail_frames);
                let src = &self.data[byte_start..byte_start + n * 2];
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
                let block_frames = self.ensure_adpcm_block(block_idx);
                if offset >= block_frames {
                    return 0;
                }
                let n = want_frames.min(block_frames - offset);
                let src = &self.block_buf[offset..offset + n];
                for (pair, &s16) in dst_stereo[..n * 2].chunks_exact_mut(2).zip(src) {
                    let s = f32::from(s16) * I16_TO_F32_SCALE;
                    pair[0] = s;
                    pair[1] = s;
                }
                n
            }
        }
    }

    /// Decodes MS-ADPCM block `block_idx` into `self.block_buf` if not already cached, returning
    /// the number of valid decoded frames in the block.
    fn ensure_adpcm_block(&mut self, block_idx: usize) -> usize {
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
        let start = block_idx.saturating_mul(ba);
        if start >= self.data.len() {
            self.cached_block_idx = Some(block_idx);
            self.cached_block_frames = 0;
            return 0;
        }
        let end = (start + ba).min(self.data.len());
        let block = &self.data[start..end];
        let coef_slice = &coefs[..usize::from(coef_count)];

        let decoded_frames = if self.format.channels == 1 {
            decode_ms_adpcm_mono_block(block, spb, coef_slice, &mut self.block_buf)
        } else {
            decode_ms_adpcm_stereo_block(block, spb, coef_slice, &mut self.block_buf)
        };

        self.cached_block_idx = Some(block_idx);
        self.cached_block_frames = decoded_frames;
        decoded_frames
    }
}

/// Computes the root-mean-square (RMS) amplitude of a decoded `f32` PCM buffer (for E-mote
/// voice lip-sync). Returns `0.0` for an empty slice.
#[inline]
pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for &s in samples {
        let v = f64::from(s);
        sum_sq += v * v;
    }
    (sum_sq / (samples.len() as f64)).sqrt() as f32
}

/// Computes the peak absolute amplitude of a decoded `f32` PCM buffer. Returns `0.0` if empty.
#[inline]
pub fn compute_peak(samples: &[f32]) -> f32 {
    let mut peak = 0.0f32;
    for &s in samples {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
    }
    peak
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
    if block.len() < 7 || coefs.is_empty() {
        return 0;
    }
    let pred_idx = usize::from(block[0]).min(coefs.len() - 1);
    let (c1, c2) = coefs[pred_idx];
    let coef1 = i32::from(c1);
    let coef2 = i32::from(c2);

    let mut delta = i32::from(read_i16_le(block, 1));
    let mut samp1 = i32::from(read_i16_le(block, 3));
    let mut samp2 = i32::from(read_i16_le(block, 5));

    // MS-ADPCM emits `iSamp2` first (older sample), then `iSamp1` (newer sample).
    out[0] = samp2 as i16;
    out[1] = samp1 as i16;
    let mut written = 2usize;

    for &byte in &block[7..] {
        if written >= samples_per_block {
            break;
        }
        out[written] = expand_nibble(byte >> 4, coef1, coef2, &mut delta, &mut samp1, &mut samp2);
        written += 1;
        if written >= samples_per_block {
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
    if block.len() < 14 || coefs.is_empty() {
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

    for &byte in &block[14..] {
        if frames >= samples_per_block {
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

fn parse_sound_voice<'a>(voice_obj: ObjectRef<'a>) -> Result<SoundVoice<'a>> {
    let psb = voice_obj.psb();
    let channels = voice_obj
        .get("channelList")?
        .and_then(|v| v.as_list())
        .ok_or(Error::InvalidSoundArchive(
            "voice entry missing `channelList`",
        ))?;
    let first_ch = channels
        .get(0)?
        .and_then(|v| v.as_object())
        .ok_or(Error::InvalidSoundArchive("voice `channelList` is empty"))?;
    let arch = first_ch
        .get("archData")?
        .and_then(|v| v.as_object())
        .ok_or(Error::InvalidSoundArchive(
            "channel entry missing `archData`",
        ))?;

    let fmt_idx =
        arch.get("fmt")?
            .and_then(|v| v.as_resource())
            .ok_or(Error::InvalidSoundArchive(
                "`archData.fmt` missing or not a resource chunk",
            ))?;
    let data_idx =
        arch.get("data")?
            .and_then(|v| v.as_resource())
            .ok_or(Error::InvalidSoundArchive(
                "`archData.data` missing or not a resource chunk",
            ))?;

    let fmt_bytes = psb.get_chunk(fmt_idx)?;
    let data = psb.get_chunk(data_idx)?;
    let format = WaveFormat::parse(fmt_bytes)?;
    let total_frames = format.total_frames(data);

    let loop_flag = voice_obj.get("loop")?.and_then(|v| v.as_i64()).unwrap_or(0);
    let loopstr = voice_obj.get("loopstr")?.and_then(|v| v.as_str());
    let source_file = voice_obj.get("file")?.and_then(|v| v.as_str());

    // Prefer `archData.loop = [start_frame, length_frames]` over `loopstr` because real SGRE
    // assets contain typos in `loopstr` (e.g. `sgse108l`, `sgse377l`) while `archData.loop` is
    // exact.
    let arch_loop = if let Some(list) = arch.get("loop")?.and_then(|v| v.as_list()) {
        if list.len() >= 2 {
            let start = list.get(0)?.and_then(|v| v.as_u64());
            let len = list.get(1)?.and_then(|v| v.as_u64());
            match (start, len) {
                (Some(s), Some(l)) if l > 0 => {
                    let end = s.saturating_add(l).min(total_frames);
                    if s < end {
                        Some(LoopRange {
                            start_frame: s,
                            end_frame: end,
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        }
    } else {
        None
    };

    let (loop_mode, loop_range) = match loop_flag {
        1 => {
            let range = arch_loop.or((total_frames > 0).then_some(LoopRange {
                start_frame: 0,
                end_frame: total_frames,
            }));
            (LoopMode::WholeTrack, range)
        }
        2 => {
            let range = arch_loop.or_else(|| parse_loopstr(loopstr, total_frames));
            match range {
                Some(r) => (LoopMode::Range(r), Some(r)),
                None => (LoopMode::None, None),
            }
        }
        _ => (LoopMode::None, None),
    };

    Ok(SoundVoice {
        format,
        data,
        total_frames,
        loop_mode,
        loop_range,
        source_file,
    })
}

fn parse_loopstr(loopstr: Option<&str>, total_frames: u64) -> Option<LoopRange> {
    let s = loopstr?.strip_prefix("range:")?;
    let (a, b) = s.split_once(',')?;
    let start: u64 = a.trim().parse().ok()?;
    let end: u64 = b.trim().parse::<u64>().ok()?.min(total_frames);
    if start < end {
        Some(LoopRange {
            start_frame: start,
            end_frame: end,
        })
    } else {
        None
    }
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_i16_le(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    const STD_COEFS: [(i16, i16); 7] = [
        (256, 0),
        (512, -256),
        (0, 0),
        (192, 64),
        (240, 0),
        (460, -208),
        (392, -232),
    ];

    fn build_adpcm_fmt(channels: u16, sample_rate: u32, samples_per_block: u16) -> Vec<u8> {
        let header_bytes = channels * 7;
        let nibble_bytes = ((samples_per_block - 2) * channels).div_ceil(2);
        let block_align = header_bytes + nibble_bytes;
        let mut fmt = Vec::with_capacity(50);
        fmt.extend_from_slice(&WAVE_FORMAT_MS_ADPCM.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&sample_rate.to_le_bytes());
        fmt.extend_from_slice(
            &(sample_rate * u32::from(block_align) / u32::from(samples_per_block)).to_le_bytes(),
        );
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&4u16.to_le_bytes());
        fmt.extend_from_slice(&32u16.to_le_bytes()); // cbSize
        fmt.extend_from_slice(&samples_per_block.to_le_bytes());
        fmt.extend_from_slice(&7u16.to_le_bytes());
        for &(c1, c2) in &STD_COEFS {
            fmt.extend_from_slice(&c1.to_le_bytes());
            fmt.extend_from_slice(&c2.to_le_bytes());
        }
        assert_eq!(fmt.len(), 50);
        fmt
    }

    fn build_pcm16_fmt(channels: u16, sample_rate: u32) -> Vec<u8> {
        let block_align = channels * 2;
        let mut fmt = Vec::with_capacity(16);
        fmt.extend_from_slice(&WAVE_FORMAT_PCM.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&sample_rate.to_le_bytes());
        fmt.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        fmt.extend_from_slice(&block_align.to_le_bytes());
        fmt.extend_from_slice(&16u16.to_le_bytes());
        fmt
    }

    #[test]
    fn wave_format_rejects_xwma_with_clear_error() {
        let mut fmt = build_pcm16_fmt(2, 48_000);
        fmt[0..2].copy_from_slice(&WAVE_FORMAT_XWMA.to_le_bytes());
        let err = WaveFormat::parse(&fmt).unwrap_err();
        assert!(matches!(
            err,
            Error::UnsupportedCodec(UnsupportedCodec::Xwma)
        ));
        assert!(err.to_string().contains("proton/"));
    }

    #[test]
    fn ms_adpcm_mono_multi_block_seek_and_loop() {
        // 6 samples/block: header=7B, 4 nibbles=2B -> block_align=9B. Build 2 blocks (12 frames).
        let fmt_bytes = build_adpcm_fmt(1, 48_000, 6);
        let fmt = WaveFormat::parse(&fmt_bytes).unwrap();
        assert_eq!(fmt.block_align, 9);

        // Block 0: predictor 0 (coef1=256, coef2=0 -> pred=samp1), delta=100, samp1=1000, samp2=500.
        // Nibbles: +1 (0x1), -1 (0xf), +2 (0x2), 0 (0x0) -> bytes [0x1f, 0x20]
        let mut data = Vec::new();
        data.push(0); // predictor 0
        data.extend_from_slice(&100i16.to_le_bytes());
        data.extend_from_slice(&1000i16.to_le_bytes());
        data.extend_from_slice(&500i16.to_le_bytes());
        data.extend_from_slice(&[0x1f, 0x20]);

        // Block 1: predictor 0, delta=200, samp1=-2000, samp2=-1000.
        // Nibbles: 0, 0, +1, -2 (0xe) -> bytes [0x00, 0x1e]
        data.push(0);
        data.extend_from_slice(&200i16.to_le_bytes());
        data.extend_from_slice(&(-2000i16).to_le_bytes());
        data.extend_from_slice(&(-1000i16).to_le_bytes());
        data.extend_from_slice(&[0x00, 0x1e]);

        // Expected decoded i16 sequence for Block 0:
        // [0] = 500, [1] = 1000
        // nib 1 (+1): pred = 1000 + 1*100 = 1100, delta = (230*100)>>8 = 89
        // nib 15 (-1): pred = 1100 - 1*89 = 1011, delta = (230*89)>>8 = 79
        // nib 2 (+2): pred = 1011 + 2*79 = 1169, delta = (230*79)>>8 = 70
        // nib 0 (0): pred = 1169 + 0 = 1169, delta = (230*70)>>8 = 62
        let expected_b0: [i16; 6] = [500, 1000, 1100, 1011, 1169, 1169];
        // Block 1:
        // [6] = -1000, [7] = -2000
        // nib 0: -2000, delta=(230*200)>>8=179
        // nib 0: -2000, delta=(230*179)>>8=160
        // nib 1: -2000 + 160 = -1840, delta=(230*160)>>8=143
        // nib 14 (-2): -1840 - 2*143 = -2126
        let expected_b1: [i16; 6] = [-1000, -2000, -2000, -2000, -1840, -2126];
        let mut expected_all = Vec::new();
        expected_all.extend_from_slice(&expected_b0);
        expected_all.extend_from_slice(&expected_b1);

        // Stream non-looped in odd 5-frame chunks.
        let mut stream = AudioStream::new(fmt, &data, None, false);
        assert_eq!(stream.total_frames(), 12);
        let mut out = Vec::new();
        let mut chunk = [0.0f32; 5];
        loop {
            let n = stream.read_f32(&mut chunk);
            if n == 0 {
                break;
            }
            out.extend_from_slice(&chunk[..n]);
        }
        assert_eq!(out.len(), 12);
        for (i, (&actual, &exp)) in out.iter().zip(&expected_all).enumerate() {
            assert!(
                (actual - f32::from(exp) / 32768.0).abs() < 1e-6,
                "frame {i}: actual={actual}, expected={exp}"
            );
        }
        assert!(compute_rms(&out) > 0.01);

        // Seek into the middle of block 1 (frame 8) and verify mono->stereo upmix.
        stream.seek(8);
        let mut stereo = [0.0f32; 8]; // 4 frames
        let n = stream.read_stereo_f32(&mut stereo);
        assert_eq!(n, 4);
        for f in 0..4 {
            let exp = f32::from(expected_all[8 + f]) / 32768.0;
            assert!((stereo[f * 2] - exp).abs() < 1e-6);
            assert!((stereo[f * 2 + 1] - exp).abs() < 1e-6);
        }

        // Loop over [4, 10) across a single 14-frame read: 0..4 (intro), 4..10, 4..8.
        let mut looped = AudioStream::new(
            fmt,
            &data,
            Some(LoopRange {
                start_frame: 4,
                end_frame: 10,
            }),
            true,
        );
        let mut buf = [0.0f32; 14];
        let got = looped.read_f32(&mut buf);
        assert_eq!(got, 14);
        let expected_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 4, 5, 6, 7];
        for (i, &idx) in expected_indices.iter().enumerate() {
            let exp = f32::from(expected_all[idx]) / 32768.0;
            assert!((buf[i] - exp).abs() < 1e-6, "looped idx {i} -> frame {idx}");
        }
        assert_eq!(looped.position_frames(), 8);
    }

    #[test]
    fn ms_adpcm_stereo_and_pcm16_streaming() {
        // Stereo MS-ADPCM: 4 samples/block -> header=14B, 2 frames * 1 byte/frame = 2B -> 16B/block.
        let fmt_bytes = build_adpcm_fmt(2, 48_000, 4);
        let fmt = WaveFormat::parse(&fmt_bytes).unwrap();
        assert_eq!(fmt.block_align, 16);

        let mut block = Vec::new();
        block.extend_from_slice(&[0, 2]); // L uses coef 0 (256,0), R uses coef 2 (0,0)
        block.extend_from_slice(&100i16.to_le_bytes()); // delta L
        block.extend_from_slice(&200i16.to_le_bytes()); // delta R
        block.extend_from_slice(&1000i16.to_le_bytes()); // samp1 L
        block.extend_from_slice(&(-500i16).to_le_bytes()); // samp1 R
        block.extend_from_slice(&500i16.to_le_bytes()); // samp2 L
        block.extend_from_slice(&(-250i16).to_le_bytes()); // samp2 R
        // Frame 2: L nibble +2, R nibble -1 (0xf) -> 0x2f
        // Frame 3: L nibble 0, R nibble +3 -> 0x03
        block.extend_from_slice(&[0x2f, 0x03]);

        let mut stream = AudioStream::new(fmt, &block, None, false);
        let mut out = [0.0f32; 8];
        let (frames, rms) = stream.read_f32_with_rms(&mut out);
        assert_eq!(frames, 4);
        assert!(rms > 0.0);
        let expected_lr: [(i16, i16); 4] = [
            (500, -250),
            (1000, -500),
            (1200, -200), // L: 1000 + 2*100; R: 0 + (-1)*200
            (1200, 537),  // L: 1200 + 0; R: delta=(230*200)>>8=179 -> 0 + 3*179 = 537
        ];
        for (f, &(el, er)) in expected_lr.iter().enumerate() {
            assert!((out[f * 2] - f32::from(el) / 32768.0).abs() < 1e-6);
            assert!((out[f * 2 + 1] - f32::from(er) / 32768.0).abs() < 1e-6);
        }

        // PCM 16-bit stereo with loop.
        let pcm_fmt = WaveFormat::parse(&build_pcm16_fmt(2, 44_100)).unwrap();
        let pcm_samples: [i16; 8] = [1000, -1000, 2000, -2000, 3000, -3000, 4000, -4000];
        let mut pcm_bytes = Vec::with_capacity(16);
        for &s in &pcm_samples {
            pcm_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let mut pcm_stream = AudioStream::new(
            pcm_fmt,
            &pcm_bytes,
            Some(LoopRange {
                start_frame: 1,
                end_frame: 3,
            }),
            true,
        );
        let mut pcm_out = [0.0f32; 12]; // 6 frames: 0, 1, 2, 1, 2, 1
        assert_eq!(pcm_stream.read_f32(&mut pcm_out), 6);
        let expected_frames = [0usize, 1, 2, 1, 2, 1];
        for (i, &ef) in expected_frames.iter().enumerate() {
            assert!((pcm_out[i * 2] - f32::from(pcm_samples[ef * 2]) / 32768.0).abs() < 1e-6);
            assert!(
                (pcm_out[i * 2 + 1] - f32::from(pcm_samples[ef * 2 + 1]) / 32768.0).abs() < 1e-6
            );
        }
    }
}
