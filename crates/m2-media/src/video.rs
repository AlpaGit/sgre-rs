//! Pure-Rust WebM / Matroska streaming demuxer over [`MkvDecryptReader`] (or any `Read + Seek`).
//!
//! All 85 `movie/*.webm` files in SGRE are XOR-encrypted standard WebM containers containing
//! VP9 1920x1080 video (25 with 48 kHz stereo Opus audio, 60 silent). [`WebmDemuxer`] extracts
//! track metadata (codec IDs, dimensions, frame rate, Opus `CodecPrivate` / `OpusHead`, duration)
//! and streams demuxed packets into a reusable [`WebmPacket`] buffer to feed downstream platform
//! decoders (WebCodecs, MediaCodec, or libvpx/dav1d/opus).

use std::io::{Read, Seek};

use m2_archive::MkvDecryptReader;
use matroska_demuxer::{Frame, MatroskaFile, TrackType};

use crate::error::{Error, Result};

/// Metadata for a WebM video track (typically `V_VP9`).
#[derive(Debug, PartialEq)]
pub struct VideoTrackInfo {
    /// Matroska 1-based track number.
    pub track_number: u64,
    /// Codec identifier string (for example `"V_VP9"`).
    pub codec_id: String,
    /// Pixel width of the encoded video frames.
    pub width: u32,
    /// Pixel height of the encoded video frames.
    pub height: u32,
    /// Nominal frame duration in nanoseconds, if declared in `DefaultDuration`.
    pub default_duration_ns: Option<u64>,
    /// Derived nominal frames per second (`1e9 / default_duration_ns`), if known.
    pub fps: Option<f64>,
    /// Optional codec-specific initialization data (`CodecPrivate`).
    pub codec_private: Vec<u8>,
}

/// Metadata for a WebM audio track (typically `A_OPUS`).
#[derive(Debug, PartialEq)]
pub struct AudioTrackInfo {
    /// Matroska 1-based track number.
    pub track_number: u64,
    /// Codec identifier string (for example `"A_OPUS"`).
    pub codec_id: String,
    /// Sampling frequency in Hz (for example `48000.0`).
    pub sample_rate: f64,
    /// Channel count (for example `2` for stereo).
    pub channels: u32,
    /// Optional bit depth per sample.
    pub bit_depth: Option<u32>,
    /// Optional codec delay in nanoseconds (`CodecDelay`).
    pub codec_delay_ns: Option<u64>,
    /// Optional seek pre-roll in nanoseconds (`SeekPreRoll`).
    pub seek_pre_roll_ns: Option<u64>,
    /// Codec-specific initialization data (`CodecPrivate`, 19-byte `OpusHead` for Opus).
    pub codec_private: Vec<u8>,
}

/// Kind of track that owns a demuxed [`WebmPacket`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum WebmTrackKind {
    /// Primary video track.
    Video,
    /// Primary audio track.
    Audio,
    /// Any other track (for example subtitles or auxiliary tracks).
    #[default]
    Other,
}

/// Reusable container for one demuxed WebM packet (one VP9 frame or one Opus packet).
///
/// Pass the same `WebmPacket` repeatedly to [`WebmDemuxer::next_packet_into`] to avoid per-frame
/// heap allocations.
#[derive(Debug, Default)]
pub struct WebmPacket {
    /// Matroska track number this packet belongs to.
    pub track_number: u64,
    /// Classified track kind ([`WebmTrackKind::Video`], [`WebmTrackKind::Audio`], or `Other`).
    pub kind: WebmTrackKind,
    /// Presentation timestamp in nanoseconds.
    pub timestamp_ns: u64,
    /// Optional packet duration in nanoseconds.
    pub duration_ns: Option<u64>,
    /// Whether the container marked this packet as a keyframe.
    pub is_keyframe: bool,
    /// Whether the frame should be decoded without being displayed (VP9 alt-ref frames).
    pub is_invisible: bool,
    /// Encoded codec payload bytes (reused across calls to `next_packet_into`).
    pub data: Vec<u8>,
}

/// Streaming Matroska / WebM demuxer wrapping `matroska-demuxer`.
pub struct WebmDemuxer<R: Read + Seek> {
    file: MatroskaFile<R>,
    timestamp_scale_ns: u64,
    duration_secs: Option<f64>,
    video_track: Option<VideoTrackInfo>,
    audio_track: Option<AudioTrackInfo>,
    // Reused scratch `Frame` for `MatroskaFile::next_frame`; its internal `Vec<u8>` is swapped
    // with `WebmPacket::data` so steady-state demuxing allocates zero bytes per packet.
    frame_scratch: Frame,
}

impl<R: Read + Seek> WebmDemuxer<MkvDecryptReader<R>> {
    /// Opens an M2LIB XOR-encrypted `movie/*.webm` stream by wrapping `inner` in
    /// [`MkvDecryptReader`].
    ///
    /// # Errors
    /// Returns an error if the decrypted stream is not a valid Matroska/WebM container.
    pub fn open_encrypted(inner: R, seed: &str, filename: &str) -> Result<Self> {
        let reader = MkvDecryptReader::from_seed(inner, seed, filename);
        Self::open(reader)
    }
}

impl<R: Read + Seek> WebmDemuxer<R> {
    /// Opens a plain (or already-wrapped) Matroska/WebM `Read + Seek` stream and extracts track
    /// metadata.
    ///
    /// # Errors
    /// Returns an error if the container header or track table is malformed.
    pub fn open(reader: R) -> Result<Self> {
        let file = MatroskaFile::open(reader)?;
        let timestamp_scale_ns = file.info().timestamp_scale().get();
        let duration_secs = file
            .info()
            .duration()
            .map(|ticks| ticks * (timestamp_scale_ns as f64) * 1e-9);

        let mut video_track = None;
        let mut audio_track = None;

        for track in file.tracks() {
            match track.track_type() {
                TrackType::Video if video_track.is_none() => {
                    let Some(v) = track.video() else {
                        return Err(Error::InvalidVideo(
                            "video track missing Matroska video settings",
                        ));
                    };
                    let width = u32::try_from(v.pixel_width().get())
                        .map_err(|_| Error::InvalidVideo("video pixel_width exceeds u32"))?;
                    let height = u32::try_from(v.pixel_height().get())
                        .map_err(|_| Error::InvalidVideo("video pixel_height exceeds u32"))?;
                    let default_duration_ns = track.default_duration().map(|d| d.get());
                    let fps = default_duration_ns.map(|ns| 1_000_000_000.0 / (ns as f64));
                    // Track metadata is owned once at open time so callers can inspect it while
                    // mutably borrowing the demuxer to read packets.
                    video_track = Some(VideoTrackInfo {
                        track_number: track.track_number().get(),
                        codec_id: track.codec_id().to_owned(),
                        width,
                        height,
                        default_duration_ns,
                        fps,
                        codec_private: track
                            .codec_private()
                            .map(<[u8]>::to_vec)
                            .unwrap_or_default(),
                    });
                }
                TrackType::Audio if audio_track.is_none() => {
                    let Some(a) = track.audio() else {
                        return Err(Error::InvalidVideo(
                            "audio track missing Matroska audio settings",
                        ));
                    };
                    let channels = u32::try_from(a.channels().get())
                        .map_err(|_| Error::InvalidVideo("audio channels exceeds u32"))?;
                    let bit_depth = match a.bit_depth() {
                        Some(bd) => Some(
                            u32::try_from(bd.get())
                                .map_err(|_| Error::InvalidVideo("audio bit_depth exceeds u32"))?,
                        ),
                        None => None,
                    };
                    // Owned once at open time (OpusHead `codec_private` is 19 bytes).
                    audio_track = Some(AudioTrackInfo {
                        track_number: track.track_number().get(),
                        codec_id: track.codec_id().to_owned(),
                        sample_rate: a.sampling_frequency(),
                        channels,
                        bit_depth,
                        codec_delay_ns: track.codec_delay(),
                        seek_pre_roll_ns: track.seek_pre_roll(),
                        codec_private: track
                            .codec_private()
                            .map(<[u8]>::to_vec)
                            .unwrap_or_default(),
                    });
                }
                _ => {}
            }
        }

        Ok(Self {
            file,
            timestamp_scale_ns,
            duration_secs,
            video_track,
            audio_track,
            frame_scratch: Frame::default(),
        })
    }

    /// Returns the Matroska `TimestampScale` in nanoseconds per tick (typically `1_000_000` = 1 ms).
    #[inline]
    pub const fn timestamp_scale_ns(&self) -> u64 {
        self.timestamp_scale_ns
    }

    /// Returns the total container duration in seconds, if present in the segment header.
    #[inline]
    pub const fn duration_secs(&self) -> Option<f64> {
        self.duration_secs
    }

    /// Returns metadata for the primary video track, if present.
    #[inline]
    pub fn video_track(&self) -> Option<&VideoTrackInfo> {
        self.video_track.as_ref()
    }

    /// Returns metadata for the primary audio track, if present (`None` for silent videos).
    #[inline]
    pub fn audio_track(&self) -> Option<&AudioTrackInfo> {
        self.audio_track.as_ref()
    }

    /// Seeks to the nearest cue / cluster at or before `timestamp_ns` nanoseconds.
    ///
    /// # Errors
    /// Propagates any underlying seek or Matroska demux error.
    pub fn seek_ns(&mut self, timestamp_ns: u64) -> Result<()> {
        let ticks = timestamp_ns / self.timestamp_scale_ns.max(1);
        self.file.seek(ticks)?;
        Ok(())
    }

    /// Reads the next demuxed packet into `packet`, reusing `packet.data`'s allocation so
    /// steady-state demuxing allocates zero bytes per frame.
    ///
    /// Returns `Ok(true)` if a packet was read, or `Ok(false)` at end of stream.
    ///
    /// # Errors
    /// Propagates any Matroska demuxing or underlying I/O error.
    pub fn next_packet_into(&mut self, packet: &mut WebmPacket) -> Result<bool> {
        // Move caller's Vec capacity into `frame_scratch` so `next_frame` fills it directly.
        std::mem::swap(&mut self.frame_scratch.data, &mut packet.data);
        let has_frame = self.file.next_frame(&mut self.frame_scratch)?;
        std::mem::swap(&mut self.frame_scratch.data, &mut packet.data);

        if !has_frame {
            packet.data.clear();
            return Ok(false);
        }

        let track_number = self.frame_scratch.track;
        packet.track_number = track_number;
        packet.kind = if self
            .video_track
            .as_ref()
            .is_some_and(|v| v.track_number == track_number)
        {
            WebmTrackKind::Video
        } else if self
            .audio_track
            .as_ref()
            .is_some_and(|a| a.track_number == track_number)
        {
            WebmTrackKind::Audio
        } else {
            WebmTrackKind::Other
        };
        packet.timestamp_ns = self
            .frame_scratch
            .timestamp
            .saturating_mul(self.timestamp_scale_ns);
        packet.duration_ns = self
            .frame_scratch
            .duration
            .map(|d| d.saturating_mul(self.timestamp_scale_ns));
        packet.is_keyframe = self.frame_scratch.is_keyframe.unwrap_or(false);
        packet.is_invisible = self.frame_scratch.is_invisible;

        Ok(true)
    }

    /// Returns a lazy iterator yielding owned [`WebmPacket`]s.
    ///
    /// For zero-allocation playback loops, prefer [`Self::next_packet_into`] with one reused
    /// [`WebmPacket`].
    #[inline]
    pub fn packets(&mut self) -> WebmPacketIter<'_, R> {
        WebmPacketIter { demuxer: self }
    }
}

/// Iterator over demuxed [`WebmPacket`]s from a [`WebmDemuxer`].
pub struct WebmPacketIter<'a, R: Read + Seek> {
    demuxer: &'a mut WebmDemuxer<R>,
}

impl<R: Read + Seek> Iterator for WebmPacketIter<'_, R> {
    type Item = Result<WebmPacket>;

    fn next(&mut self) -> Option<Self::Item> {
        // Allocates one packet per yielded item for the convenience `Iterator` API; hot loops
        // should use `WebmDemuxer::next_packet_into`.
        let mut packet = WebmPacket::default();
        match self.demuxer.next_packet_into(&mut packet) {
            Ok(true) => Some(Ok(packet)),
            Ok(false) => None,
            Err(e) => Some(Err(e)),
        }
    }
}
