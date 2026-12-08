//! Portable M2LIB media decoders built on top of `m2-archive`.
//!
//! 100% pure Rust (PC desktop, `wasm32-unknown-unknown`, `aarch64-linux-android`, zero C
//! dependencies):
//! - [`image`]: PSB v4 tiled image (`image_body.bin`) and motion atlas (`motion_body.bin`) loader
//!   with zero-copy raw GPU tile access (`BC7`, `L8`, `A8`, `RGBA8`) and software RGBA8 decoding.
//! - [`audio`]: PSB v3 `sound_archive` parser (`proton/sound`, `proton/voice`) and streaming
//!   block-by-block MS-ADPCM 4-bit + PCM 16-bit decoder with O(1) seek, seamless loop wrapping,
//!   xWMA detection, and E-mote lip-sync RMS computation.
//! - [`font`]: Vector font (OTF/TTF) validator and zero-copy PSB v4 bitmap font loader
//!   (`textfont12`, `textfont24`).
//! - [`video`]: Streaming Matroska/WebM demuxer over [`m2_archive::MkvDecryptReader`] exposing
//!   VP9 video and Opus audio tracks and reusable packet buffers.

pub mod audio;
pub mod error;
pub mod font;
pub mod image;
pub mod video;

pub use audio::{
    AudioCodec, AudioStream, LoopMode, LoopRange, SoundArchive, SoundPsb, SoundVoice,
    WAVE_FORMAT_MS_ADPCM, WAVE_FORMAT_PCM, WAVE_FORMAT_XWMA, WaveFormat, compute_peak, compute_rms,
};
pub use error::{Error, Result, UnsupportedCodec};
pub use font::{
    BitmapFont, FontResource, GlyphMetrics, MAGIC_OTF, MAGIC_TRUE, MAGIC_TTF, VectorFont,
    VectorFontFormat,
};
pub use image::{
    ChunkRef, ImageTile, MotionAtlas, PsbImage, PsbImageSet, TextureSurface, TileFormat,
    for_each_motion_atlas, parse_motion_atlases,
};
pub use video::{
    AudioTrackInfo, VideoTrackInfo, WebmDemuxer, WebmPacket, WebmPacketIter, WebmTrackKind,
};
