//! Read-only seed extraction from `sgre_steam.exe` bytes and archive byte-range helpers.
//!
//! Never hardcodes any decryption key. Mirrors `sgre_steam.exe` (`0x140048590`), where the
//! archive seed immediately follows the NUL-terminated `"-outputlog\0"` marker string.

use thiserror::Error;

/// Maximum single archive slice read permitted in one request (256 MiB safety cap).
pub const MAX_SLICE_BYTES: u64 = 256 * 1024 * 1024;

/// Default chunk size (4 MiB) used for streaming WebM decryption outside WASM linear memory.
pub const DEFAULT_STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Errors returned while locating the decryption seed or planning archive byte-range reads.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SeedError {
    #[error("could not locate -outputlog marker in executable bytes")]
    MarkerNotFound,
    #[error("unterminated archive seed after -outputlog marker")]
    UnterminatedSeed,
    #[error("invalid UTF-8 archive seed bytes")]
    InvalidUtf8,
    #[error("extracted archive seed is empty")]
    EmptySeed,
    #[error("invalid byte slice range offset={offset} size={size} for total_size={total_size}")]
    InvalidRange {
        offset: u64,
        size: u64,
        total_size: u64,
    },
    #[error("slice size {size} exceeds maximum allowed single-entry read ({MAX_SLICE_BYTES})")]
    SliceTooLarge { size: u64 },
}

/// Extracts the archive decryption seed from read-only `sgre_steam.exe` bytes.
///
/// Verified against `sgre_steam.exe` (`0x140048590`): the seed immediately follows
/// `"-outputlog\0"` (skipping any padding NUL bytes) up to the next NUL byte.
///
/// # Errors
/// Returns [`SeedError`] if the marker is missing, unterminated, non-UTF-8, or empty.
pub fn extract_seed_from_exe_bytes(bytes: &[u8]) -> Result<String, SeedError> {
    const NEEDLE: &[u8] = b"-outputlog\0";

    let idx = bytes
        .windows(NEEDLE.len())
        .position(|w| w == NEEDLE)
        .ok_or(SeedError::MarkerNotFound)?;

    let mut pos = idx + NEEDLE.len();
    while pos < bytes.len() && bytes[pos] == 0 {
        pos += 1;
    }

    let end = bytes[pos..]
        .iter()
        .position(|&b| b == 0)
        .map(|off| pos + off)
        .ok_or(SeedError::UnterminatedSeed)?;

    let seed = std::str::from_utf8(&bytes[pos..end]).map_err(|_| SeedError::InvalidUtf8)?;
    if seed.is_empty() {
        return Err(SeedError::EmptySeed);
    }
    // Owned String so the caller can drop the multi-megabyte executable buffer immediately.
    Ok(seed.to_owned())
}

/// Validated byte range for a single on-demand `File.slice()` or HTTP `Range: bytes=start-end` read.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ByteSliceSpec {
    /// Inclusive starting byte offset.
    pub start: u64,
    /// Exclusive ending byte offset (`start + len`).
    pub end_exclusive: u64,
}

impl ByteSliceSpec {
    /// Validates `(offset, size)` against a backing file/object of `total_size` bytes.
    ///
    /// # Errors
    /// Returns [`SeedError::SliceTooLarge`] or [`SeedError::InvalidRange`] on out-of-bounds input.
    pub fn checked(offset: u64, size: u64, total_size: u64) -> Result<Self, SeedError> {
        if size > MAX_SLICE_BYTES {
            return Err(SeedError::SliceTooLarge { size });
        }
        let end_exclusive = offset.checked_add(size).ok_or(SeedError::InvalidRange {
            offset,
            size,
            total_size,
        })?;
        if end_exclusive > total_size {
            return Err(SeedError::InvalidRange {
                offset,
                size,
                total_size,
            });
        }
        Ok(Self {
            start: offset,
            end_exclusive,
        })
    }

    /// Length of the byte slice.
    #[inline]
    pub const fn len(self) -> u64 {
        self.end_exclusive - self.start
    }

    /// Returns `true` if the byte slice is empty.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.start == self.end_exclusive
    }

    /// Formats the HTTP `Range` request header value (RFC 9110 inclusive end byte).
    ///
    /// Returns `None` for an empty slice because HTTP `Range` headers require at least 1 byte.
    pub fn http_range_header(self) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let end_inclusive = self.end_exclusive - 1;
        // Single formatted header string passed to XMLHttpRequest::set_request_header.
        Some(format!("bytes={}-{end_inclusive}", self.start))
    }

    /// Splits a large range into bounded sequential chunks (for example streaming WebM decryption).
    pub fn chunks(self, chunk_size: u64) -> Vec<ByteSliceSpec> {
        let step = chunk_size.max(1);
        let total = self.len();
        if total == 0 {
            return Vec::new();
        }
        let count = total.div_ceil(step) as usize;
        // Preallocated once to exact chunk count.
        let mut out = Vec::with_capacity(count);
        let mut cursor = self.start;
        while cursor < self.end_exclusive {
            let next = cursor.saturating_add(step).min(self.end_exclusive);
            out.push(ByteSliceSpec {
                start: cursor,
                end_exclusive: next,
            });
            cursor = next;
        }
        out
    }
}

/// Normalizes a relative game data path (`\` to `/`, lowercase, strips leading `./`, `/`, or
/// `wind3d11data/`).
pub fn normalize_web_data_path(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len());
    let mut prev_slash = false;
    for ch in raw.chars() {
        let c = if ch == '\\' {
            '/'
        } else {
            ch.to_ascii_lowercase()
        };
        if c == '/' {
            if !s.is_empty() && !prev_slash {
                s.push('/');
            }
            prev_slash = true;
        } else {
            s.push(c);
            prev_slash = false;
        }
    }
    let trimmed = s.strip_prefix("./").unwrap_or(&s);
    let stripped = trimmed.strip_prefix("wind3d11data/").unwrap_or(trimmed);
    if stripped.len() == s.len() {
        s
    } else {
        // Allocates only when a prefix was actually removed.
        stripped.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_seed_finds_marker_with_padding() {
        let mut fake_exe = Vec::new();
        fake_exe.extend_from_slice(b"MZ\x90\x00header_data");
        fake_exe.extend_from_slice(b"-outputlog\0\0\0\0TestArchiveSeed_42\0trailing");
        assert_eq!(
            extract_seed_from_exe_bytes(&fake_exe),
            Ok(String::from("TestArchiveSeed_42"))
        );
    }

    #[test]
    fn extract_seed_rejects_missing_or_empty_or_invalid_utf8() {
        assert_eq!(
            extract_seed_from_exe_bytes(b"no marker here"),
            Err(SeedError::MarkerNotFound)
        );
        assert_eq!(
            extract_seed_from_exe_bytes(b"-outputlog\0\0\0"),
            Err(SeedError::UnterminatedSeed)
        );
        assert_eq!(
            extract_seed_from_exe_bytes(b"-outputlog\0\xff\xfe\0"),
            Err(SeedError::InvalidUtf8)
        );
    }

    #[test]
    fn byte_slice_spec_handles_64bit_offsets_and_http_range() {
        // Simulates reading an entry past 2 GiB in `image_body.bin` (2.26 GiB).
        let total_size = 2_256_039_796u64;
        let offset = 2_200_000_000u64;
        let size = 131_072u64;
        let spec = ByteSliceSpec::checked(offset, size, total_size).expect("valid 64-bit slice");
        assert_eq!(spec.len(), size);
        assert_eq!(
            spec.http_range_header().as_deref(),
            Some("bytes=2200000000-2200131071")
        );

        assert!(ByteSliceSpec::checked(total_size - 10, 20, total_size).is_err());
        assert!(ByteSliceSpec::checked(0, MAX_SLICE_BYTES + 1, u64::MAX).is_err());

        let empty = ByteSliceSpec::checked(100, 0, total_size).expect("empty slice");
        assert!(empty.is_empty());
        assert_eq!(empty.http_range_header(), None);
        assert!(empty.chunks(4096).is_empty());
    }

    #[test]
    fn byte_slice_chunks_cover_exact_range() {
        let spec = ByteSliceSpec::checked(100, 10_000, 20_000).expect("valid range");
        let chunks = spec.chunks(4096);
        assert_eq!(chunks.len(), 3);
        assert_eq!(
            chunks[0],
            ByteSliceSpec {
                start: 100,
                end_exclusive: 4196
            }
        );
        assert_eq!(
            chunks[1],
            ByteSliceSpec {
                start: 4196,
                end_exclusive: 8292
            }
        );
        assert_eq!(
            chunks[2],
            ByteSliceSpec {
                start: 8292,
                end_exclusive: 10_100
            }
        );
    }

    #[test]
    fn normalize_web_data_path_strips_wind3d11data_and_slashes() {
        assert_eq!(
            normalize_web_data_path(r"SGRE\wind3d11data\proton\sound_info.psb.m"),
            "sgre/wind3d11data/proton/sound_info.psb.m"
        );
        assert_eq!(
            normalize_web_data_path("./wind3d11data\\Image_Body.BIN"),
            "image_body.bin"
        );
        assert_eq!(
            normalize_web_data_path("/proton//voice_info.psb.m"),
            "proton/voice_info.psb.m"
        );
    }
}
