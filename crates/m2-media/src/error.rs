use thiserror::Error;

use crate::image::TileFormat;

/// Result type alias for `m2-media` operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Unsupported audio codec identifier encountered in a `sound_archive` PSB.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum UnsupportedCodec {
    /// Windows xWMA (`0x0161`), used only in legacy non-`proton/` archives.
    Xwma,
    /// Any other unrecognised `WAVEFORMATEX::wFormatTag`.
    Unknown(u16),
}

impl std::fmt::Display for UnsupportedCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Xwma => write!(
                f,
                "xWMA (0x0161) is not supported; use the `proton/sound` or `proton/voice` archive instead"
            ),
            Self::Unknown(tag) => write!(f, "unknown WAVE format tag 0x{tag:04x}"),
        }
    }
}

/// Errors returned by `m2-media` parsers and decoders.
#[derive(Debug, Error)]
pub enum Error {
    /// Underlying archive or PSB parsing error from `m2-archive`.
    #[error(transparent)]
    Archive(#[from] m2_archive::Error),

    /// PSB image or motion atlas structure is missing required fields or has invalid types.
    #[error("invalid PSB image structure: {0}")]
    InvalidImage(&'static str),

    /// Texture surface declares an unrecognised pixel format string.
    #[error("unknown PSB texture format: {0}")]
    UnknownTextureFormat(String),

    /// Raw pixel chunk byte length does not match the declared texture dimensions and format.
    #[error(
        "texture data size mismatch for {format:?} ({width}x{height}): expected {expected} bytes, got {actual} bytes"
    )]
    TextureDataSizeMismatch {
        format: TileFormat,
        width: u32,
        height: u32,
        expected: usize,
        actual: usize,
    },

    /// Audio `sound_archive` PSB structure is invalid or not a sound archive.
    #[error("invalid PSB sound archive: {0}")]
    InvalidSoundArchive(&'static str),

    /// Requested voice key was not found inside a `sound_archive`.
    #[error("sound voice not found: {0}")]
    VoiceNotFound(String),

    /// Audio stream uses an unsupported WAVE codec.
    #[error("unsupported audio codec: {0}")]
    UnsupportedCodec(UnsupportedCodec),

    /// `WAVEFORMATEX` / `ADPCMWAVEFORMAT` header is truncated or inconsistent.
    #[error("invalid audio format header: {0}")]
    InvalidAudioFormat(&'static str),

    /// Font resource is neither a valid OTF/TTF nor a valid PSB v4 bitmap font.
    #[error("invalid font resource: {0}")]
    InvalidFont(&'static str),

    /// Matroska / WebM container demuxing error.
    #[error("WebM demux error: {0}")]
    VideoDemux(#[from] matroska_demuxer::DemuxError),

    /// WebM container metadata is malformed or out of range.
    #[error("invalid WebM metadata: {0}")]
    InvalidVideo(&'static str),

    /// Underlying I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
