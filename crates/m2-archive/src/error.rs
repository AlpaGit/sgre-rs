use thiserror::Error;

/// Result type alias for `m2-archive` operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors returned by `m2-archive` parsers, decoders, and archive readers.
#[derive(Debug, Error)]
pub enum Error {
    /// Input ended before the expected header or structure was complete.
    #[error("unexpected end of input: {0}")]
    UnexpectedEof(&'static str),

    /// Magic bytes did not match the expected container or PSB signature.
    #[error("invalid magic bytes: expected {expected}, found {found:?}")]
    InvalidMagic {
        expected: &'static str,
        found: [u8; 4],
    },

    /// PSB format version is not supported.
    #[error("unsupported PSB version: {0}")]
    UnsupportedPsbVersion(u16),

    /// Unsupported PSB flags (for example, encrypted PSB header or body).
    #[error("unsupported PSB flags: 0x{0:04x}")]
    UnsupportedPsbFlags(u16),

    /// PSB binary structure is malformed or contains out-of-bounds offsets.
    #[error("malformed PSB data: {0}")]
    InvalidPsb(&'static str),

    /// Unknown or unexpected PSB value tag byte.
    #[error("invalid PSB value tag: 0x{0:02x}")]
    InvalidPsbTag(u8),

    /// UTF-8 decoding failed for a PSB name or string.
    #[error("invalid UTF-8 in PSB string: {0}")]
    InvalidUtf8(#[from] std::str::Utf8Error),

    /// Decompression of an `mzs\0` (Zstd) payload failed.
    #[error("zstd decompression failed: {0}")]
    Zstd(String),

    /// Decompression of an `mdf\0` (zlib) payload failed.
    #[error("zlib decompression failed: {0}")]
    Zlib(std::io::Error),

    /// Decompressed size did not match the 32-bit size recorded in the header.
    #[error("decompressed size mismatch: expected {expected} bytes, got {actual} bytes")]
    DecompressedSizeMismatch { expected: usize, actual: usize },

    /// Requested archive entry was not found in `file_info`.
    #[error("archive entry not found: {0}")]
    EntryNotFound(String),

    /// Archive `*_info.psb.m` structure is missing required fields or has wrong types.
    #[error("invalid archive index: {0}")]
    InvalidArchiveIndex(&'static str),

    /// Underlying I/O error while reading or seeking an archive or media stream.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
