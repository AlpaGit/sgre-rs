//! Read-only seed extraction from `sgre_steam.exe` bytes and archive byte-range helpers.
//!
//! Never hardcodes any decryption key. Mirrors `sgre_steam.exe` (`0x140048590`), where the
//! archive seed immediately follows the NUL-terminated `"-outputlog\0"` marker string.

use thiserror::Error;

/// Maximum single archive slice read permitted in one request (256 MiB safety cap).
pub const MAX_SLICE_BYTES: u64 = 256 * 1024 * 1024;

/// Default chunk size (4 MiB) used for streaming WebM decryption outside WASM linear memory.
pub const DEFAULT_STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Size threshold (256 MiB) at or above which an HTTP Range archive is primed with a zero-body
/// `HEAD` request before its first `Range` request so cold CDN edges establish `BYPASS` and
/// return `206 Partial Content` instead of streaming a multi-gigabyte `200 OK`.
pub const LARGE_HTTP_RANGE_PRIME_BYTES: u64 = 256 * 1024 * 1024;

/// Size threshold (16 MiB) above which a `200 OK` response to a partial HTTP `Range` request is
/// rejected (after at most one `HEAD` + retry) rather than consuming the full archive body.
pub const LARGE_HTTP_200_REJECT_BYTES: u64 = 16 * 1024 * 1024;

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

/// Returns `true` if a remote HTTP archive of `total_size` bytes should be primed with a `HEAD`
/// request before issuing its first `Range` read.
#[inline]
pub const fn should_prime_http_range(total_size: u64) -> bool {
    total_size >= LARGE_HTTP_RANGE_PRIME_BYTES
}

/// Decision computed from an HTTP response to a `Range: bytes=start-end` archive slice request.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum HttpRangeDecision {
    /// `206 Partial Content` matching the requested slice.
    AcceptPartial,
    /// `200 OK` acceptable because the archive is small or the request covers the full file.
    AcceptFullFallback,
    /// `200 OK` returned for a partial slice of a large archive on the first attempt: issue a
    /// `HEAD` request to prime the CDN edge and retry the `Range` request once.
    RetryAfterHead,
    /// Unrecoverable HTTP range violation or error status.
    Reject(&'static str),
}

/// Parses an RFC 9110 `Content-Range` byte-range header (`"bytes <start>-<end>/<total|*>"`),
/// returning `(start, end_inclusive)`.
pub fn parse_content_range_bounds(header: &str) -> Option<(u64, u64)> {
    let trimmed = header.trim();
    let rest = trimmed.get(..6)?;
    if !rest.eq_ignore_ascii_case("bytes ") {
        return None;
    }
    let range_and_total = trimmed[6..].trim();
    let (range_part, _total_part) = range_and_total.split_once('/')?;
    let (start_s, end_s) = range_part.trim().split_once('-')?;
    let start: u64 = start_s.trim().parse().ok()?;
    let end: u64 = end_s.trim().parse().ok()?;
    if end < start {
        return None;
    }
    Some((start, end))
}

/// Classifies an HTTP status and optional `Content-Range` header for a requested `ByteSliceSpec`.
pub fn classify_http_range_response(
    status: u16,
    content_range: Option<&str>,
    spec: ByteSliceSpec,
    total_size: u64,
    already_retried: bool,
) -> HttpRangeDecision {
    if spec.is_empty() {
        return HttpRangeDecision::AcceptPartial;
    }
    match status {
        206 => {
            if let Some(hdr) = content_range {
                match parse_content_range_bounds(hdr) {
                    Some((start, end_inclusive))
                        if start == spec.start && end_inclusive >= spec.end_exclusive - 1 => {}
                    _ => {
                        return HttpRangeDecision::Reject(
                            "HTTP 206 Content-Range does not match requested byte slice",
                        );
                    }
                }
            }
            HttpRangeDecision::AcceptPartial
        }
        200 => {
            let is_large_partial =
                total_size > spec.len() && total_size > LARGE_HTTP_200_REJECT_BYTES;
            if is_large_partial {
                if already_retried {
                    HttpRangeDecision::Reject(
                        "server ignored Range and returned 200 OK for a large archive after HEAD retry",
                    )
                } else {
                    HttpRangeDecision::RetryAfterHead
                }
            } else {
                HttpRangeDecision::AcceptFullFallback
            }
        }
        _ => HttpRangeDecision::Reject("unexpected HTTP status for Range request"),
    }
}

/// Maximum browser swapchain edge length in physical pixels (the virtual scene is `1920x1080`).
pub const MAX_WEB_SURFACE_DIM: u32 = 2560;

/// Clamps swapchain `(width, height)` to `[1, max_dim]` while preserving aspect ratio when scaled.
pub fn clamp_surface_dims(width: u32, height: u32, max_dim: u32) -> (u32, u32) {
    let cap = max_dim.max(1);
    let w = width.max(1);
    let h = height.max(1);
    let largest = w.max(h);
    if largest <= cap {
        return (w, h);
    }
    let scale = (cap as f64) / (largest as f64);
    let nw = ((w as f64) * scale).round().clamp(1.0, cap as f64) as u32;
    let nh = ((h as f64) * scale).round().clamp(1.0, cap as f64) as u32;
    (nw, nh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_surface_dims_preserves_aspect_and_respects_bounds() {
        assert_eq!(clamp_surface_dims(0, 0, 2560), (1, 1));
        assert_eq!(clamp_surface_dims(1920, 1080, 2560), (1920, 1080));
        assert_eq!(clamp_surface_dims(3840, 2160, 2560), (2560, 1440));
        assert_eq!(clamp_surface_dims(2560, 1440, 2048), (2048, 1152));
        assert_eq!(clamp_surface_dims(1440, 3200, 2560), (1152, 2560));
    }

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

    #[test]
    fn http_range_priming_and_200_guard_work() {
        assert!(!should_prime_http_range(91_942_866)); // font_body.bin (~92 MB)
        assert!(should_prime_http_range(LARGE_HTTP_RANGE_PRIME_BYTES));
        assert!(should_prime_http_range(2_256_039_796)); // image_body.bin (2.26 GB)

        assert_eq!(
            parse_content_range_bounds("bytes 100-199/2256039796"),
            Some((100, 199))
        );
        assert_eq!(parse_content_range_bounds("bytes 0-511/*"), Some((0, 511)));
        assert_eq!(parse_content_range_bounds("bytes 200-100/500"), None);
        assert_eq!(parse_content_range_bounds("items 0-10/20"), None);

        let big_total = 2_256_039_796u64;
        let slice = ByteSliceSpec::checked(1024, 4096, big_total).expect("valid slice");

        // 206 with matching Content-Range (or absent under CORS) succeeds.
        assert_eq!(
            classify_http_range_response(
                206,
                Some("bytes 1024-5119/2256039796"),
                slice,
                big_total,
                false
            ),
            HttpRangeDecision::AcceptPartial
        );
        assert_eq!(
            classify_http_range_response(206, None, slice, big_total, false),
            HttpRangeDecision::AcceptPartial
        );
        // 206 with mismatched Content-Range is rejected.
        assert!(matches!(
            classify_http_range_response(
                206,
                Some("bytes 0-4095/2256039796"),
                slice,
                big_total,
                false
            ),
            HttpRangeDecision::Reject(_)
        ));

        // 200 OK on a large archive triggers HEAD + retry once, then rejects.
        assert_eq!(
            classify_http_range_response(200, None, slice, big_total, false),
            HttpRangeDecision::RetryAfterHead
        );
        assert!(matches!(
            classify_http_range_response(200, None, slice, big_total, true),
            HttpRangeDecision::Reject(_)
        ));

        // 200 OK on a small file (<= 16 MiB) is allowed as fallback.
        let small_total = 2 * 1024 * 1024u64;
        let small_slice = ByteSliceSpec::checked(0, 4096, small_total).expect("valid small slice");
        assert_eq!(
            classify_http_range_response(200, None, small_slice, small_total, false),
            HttpRangeDecision::AcceptFullFallback
        );
    }
}
