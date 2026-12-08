//! M2LIB key derivation (MD5 + MT19937) and `mzs\0` / `mdf\0` decryption + decompression.
//!
//! Verified against `sgre_steam.exe`:
//! - `sub_140048590` -> `sub_1404d8570(key, 0x83)` (131-byte cyclic key for `mzs\0`/`mdf\0`)
//! - `sub_1400f6740` -> `sub_1400f62b0(path, key, 0x1000, out)` (4096-byte cyclic key for WebM)
//! - `sub_1400f6ba0`: basename extraction after last `/` or `\`, ASCII lowercased.

use std::io::{self, Read};

use flate2::read::ZlibDecoder;
use ruzstd::decoding::{BlockDecodingStrategy, FrameDecoder, errors::FrameDecoderError};

use crate::error::{Error, Result};

/// Cyclic XOR key length used by M2LIB `mzs\0` / `mdf\0` files (`0x83`, `sub_140048590`).
pub const M2_KEY_LEN: usize = 0x83;

/// Cyclic XOR key length used by `MkvFileReader` for `movie/*.webm` (`0x1000`, `sub_1400f6740`).
pub const MKV_KEY_LEN: usize = 0x1000;

/// Magic header for Zstd-compressed M2LIB containers.
pub const MAGIC_MZS: [u8; 4] = *b"mzs\0";

/// Magic header for zlib-compressed M2LIB containers.
pub const MAGIC_MDF: [u8; 4] = *b"mdf\0";

/// Cap initial reservation so a corrupt 4 GiB header fails during decoding instead of OOMing first.
const INITIAL_RESERVE_CAP: usize = 64 * 1024 * 1024;

/// Container kind detected from the leading bytes of an M2LIB resource.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum M2Format {
    /// `"mzs\0"` + `u32 LE` uncompressed size + XOR-encrypted Zstd stream.
    Mzs { uncompressed_size: u32 },
    /// `"mdf\0"` + `u32 LE` uncompressed size + XOR-encrypted zlib stream.
    Mdf { uncompressed_size: u32 },
    /// Unwrapped payload (for example, raw `"PSB\0"` in `sound` / `voice` archives).
    Raw,
}

/// Inspects the leading bytes of `data` to determine whether it is `mzs\0`, `mdf\0`, or raw.
///
/// # Errors
/// Returns [`Error::UnexpectedEof`] if `data` starts with `mzs\0` or `mdf\0` but is shorter than
/// the 8-byte container header.
pub fn inspect_format(data: &[u8]) -> Result<M2Format> {
    if data.len() < 4 {
        return Ok(M2Format::Raw);
    }
    let magic = [data[0], data[1], data[2], data[3]];
    if magic == MAGIC_MZS {
        if data.len() < 8 {
            return Err(Error::UnexpectedEof("mzs header"));
        }
        let uncompressed_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        Ok(M2Format::Mzs { uncompressed_size })
    } else if magic == MAGIC_MDF {
        if data.len() < 8 {
            return Err(Error::UnexpectedEof("mdf header"));
        }
        let uncompressed_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        Ok(M2Format::Mdf { uncompressed_size })
    } else {
        Ok(M2Format::Raw)
    }
}

/// Extracts the basename after the last `/` or `\` (`sub_1400f6ba0`).
#[inline]
pub(crate) fn basename(path: &str) -> &str {
    match path.rfind(['/', '\\']) {
        Some(pos) => &path[pos + 1..],
        None => path,
    }
}

/// Derives `out.len()` key bytes using M2LIB's MD5 + MT19937 KDF (`sub_1400f62b0`) without
/// heap allocation.
///
/// Computes `MD5(seed + basename(filename).to_ascii_lowercase())`, interprets the 16-byte digest
/// as 4 little-endian `u32` words, seeds MT19937 via `init_by_array`, and writes little-endian
/// output bytes (twisting before tempering).
pub fn derive_key_into(seed: &str, filename: &str, out: &mut [u8]) {
    if out.is_empty() {
        return;
    }
    let digest = md5_seed_basename(seed, filename);
    let init_key = [
        u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]),
        u32::from_le_bytes([digest[4], digest[5], digest[6], digest[7]]),
        u32::from_le_bytes([digest[8], digest[9], digest[10], digest[11]]),
        u32::from_le_bytes([digest[12], digest[13], digest[14], digest[15]]),
    ];
    let mut mt = Mt19937::from_array(&init_key);
    mt.fill_bytes(out);
}

/// Derives a key of `len` bytes using M2LIB's MD5 + MT19937 KDF (`sub_1400f62b0`).
pub fn derive_key(seed: &str, filename: &str, len: usize) -> Vec<u8> {
    // Allocates the returned key buffer once; callers that want zero allocation can use
    // `derive_key_into` with a fixed stack array or reused slice.
    let mut out = vec![0u8; len];
    derive_key_into(seed, filename, &mut out);
    out
}

/// Reusable decoder for M2LIB `mzs\0` (Zstd), `mdf\0` (zlib), and unwrapped payloads.
///
/// Reuses the internal `ruzstd::decoding::FrameDecoder` window and scratch buffers across calls
/// so repeated archive reads avoid allocating Zstd decoder state.
pub struct MzsDecoder {
    frame_decoder: FrameDecoder,
}

impl Default for MzsDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MzsDecoder {
    /// Creates a new decoder without allocating internal Zstd buffers until the first `mzs\0` call.
    pub fn new() -> Self {
        Self {
            frame_decoder: FrameDecoder::new(),
        }
    }

    /// Decrypts (when `seed` is non-empty) and decompresses `data` into `out`.
    ///
    /// - `"mzs\0"`: reads the 8-byte header, streams payload `[8..]` through cyclic 131-byte XOR
    ///   (if `!seed.is_empty()`) and Zstd decompression into `out`, verifying exact output length.
    /// - `"mdf\0"`: reads the 8-byte header, streams payload `[8..]` through cyclic 131-byte XOR
    ///   (if `!seed.is_empty()`) and zlib decompression into `out`, verifying exact output length.
    /// - Raw data: copies `data` into `out`.
    ///
    /// `out` is always cleared first and its existing capacity is reused.
    ///
    /// # Errors
    /// Returns an error if the container header is truncated, decompression fails, or the
    /// decompressed byte count does not match the header's uncompressed size.
    pub fn decompress(
        &mut self,
        data: &[u8],
        seed: &str,
        filename: &str,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        out.clear();
        match inspect_format(data)? {
            M2Format::Raw => {
                out.extend_from_slice(data);
                Ok(())
            }
            M2Format::Mzs { uncompressed_size } => {
                let expected = uncompressed_size as usize;
                let mut key = [0u8; M2_KEY_LEN];
                let key_slice: &[u8] = if seed.is_empty() {
                    &[]
                } else {
                    derive_key_into(seed, filename, &mut key);
                    &key
                };
                self.decode_zstd(&data[8..], key_slice, expected, out)
            }
            M2Format::Mdf { uncompressed_size } => {
                let expected = uncompressed_size as usize;
                let mut key = [0u8; M2_KEY_LEN];
                let key_slice: &[u8] = if seed.is_empty() {
                    &[]
                } else {
                    derive_key_into(seed, filename, &mut key);
                    &key
                };
                decode_zlib(&data[8..], key_slice, expected, out)
            }
        }
    }

    fn decode_zstd(
        &mut self,
        payload: &[u8],
        key: &[u8],
        expected: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        if expected == 0 && payload.is_empty() {
            return Ok(());
        }
        out.reserve(expected.min(INITIAL_RESERVE_CAP));

        let mut reader = XorSliceReader::new(payload, key);
        while !reader.is_empty() {
            match self.frame_decoder.reset(&mut reader) {
                Ok(()) => {}
                Err(FrameDecoderError::ReadFrameHeaderError(
                    ruzstd::decoding::errors::ReadFrameHeaderError::SkipFrame { length, .. },
                )) => {
                    reader.skip(length as usize)?;
                    continue;
                }
                Err(err) => return Err(Error::Zstd(err.to_string())),
            }

            loop {
                self.frame_decoder
                    .decode_blocks(&mut reader, BlockDecodingStrategy::UptoBytes(1024 * 1024))
                    .map_err(|err| Error::Zstd(err.to_string()))?;

                let drainable = self.frame_decoder.can_collect();
                if out.len().saturating_add(drainable) > expected {
                    return Err(Error::DecompressedSizeMismatch {
                        expected,
                        actual: out.len().saturating_add(drainable),
                    });
                }

                self.frame_decoder
                    .collect_to_writer(&mut *out)
                    .map_err(|err| Error::Zstd(err.to_string()))?;

                if self.frame_decoder.is_finished() {
                    break;
                }
            }
        }

        if out.len() != expected {
            return Err(Error::DecompressedSizeMismatch {
                expected,
                actual: out.len(),
            });
        }
        Ok(())
    }
}

/// One-shot convenience wrapper around [`MzsDecoder::decompress`].
///
/// For decompressing multiple entries, prefer keeping a single [`MzsDecoder`] to reuse its Zstd
/// internal buffers across calls.
///
/// # Errors
/// Returns an error if the container header is truncated, decompression fails, or the
/// decompressed byte count does not match the header's uncompressed size.
pub fn decompress_m2(data: &[u8], seed: &str, filename: &str, out: &mut Vec<u8>) -> Result<()> {
    let mut decoder = MzsDecoder::new();
    decoder.decompress(data, seed, filename, out)
}

fn decode_zlib(payload: &[u8], key: &[u8], expected: usize, out: &mut Vec<u8>) -> Result<()> {
    out.reserve(expected.min(INITIAL_RESERVE_CAP));
    let reader = XorSliceReader::new(payload, key);
    let mut decoder = ZlibDecoder::new(reader).take((expected as u64).saturating_add(1));
    decoder.read_to_end(out).map_err(Error::Zlib)?;
    if out.len() != expected {
        return Err(Error::DecompressedSizeMismatch {
            expected,
            actual: out.len(),
        });
    }
    Ok(())
}

/// Zero-allocation streaming XOR adapter over an encrypted payload slice.
struct XorSliceReader<'a> {
    data: &'a [u8],
    key: &'a [u8],
    pos: usize,
    key_pos: usize,
}

impl<'a> XorSliceReader<'a> {
    #[inline]
    fn new(data: &'a [u8], key: &'a [u8]) -> Self {
        Self {
            data,
            key,
            pos: 0,
            key_pos: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn skip(&mut self, n: usize) -> Result<()> {
        let next = self
            .pos
            .checked_add(n)
            .filter(|&p| p <= self.data.len())
            .ok_or(Error::UnexpectedEof("zstd skip frame"))?;
        self.pos = next;
        if !self.key.is_empty() {
            self.key_pos = next % self.key.len();
        }
        Ok(())
    }
}

impl Read for XorSliceReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let rem = &self.data[self.pos..];
        let n = rem.len().min(buf.len());
        if n == 0 {
            return Ok(0);
        }

        let dst = &mut buf[..n];
        let src = &rem[..n];
        if self.key.is_empty() {
            dst.copy_from_slice(src);
        } else {
            let key_len = self.key.len();
            let mut k = self.key_pos;
            let mut offset = 0;
            while offset < n {
                let chunk = (n - offset).min(key_len - k);
                let d = &mut dst[offset..offset + chunk];
                let s = &src[offset..offset + chunk];
                let key_chunk = &self.key[k..k + chunk];
                for ((out_byte, &in_byte), &key_byte) in d.iter_mut().zip(s).zip(key_chunk) {
                    *out_byte = in_byte ^ key_byte;
                }
                offset += chunk;
                k += chunk;
                if k == key_len {
                    k = 0;
                }
            }
            self.key_pos = k;
        }
        self.pos += n;
        Ok(n)
    }
}

// ---------------------------------------------------------------------------
// Minimal RFC 1321 MD5 (zero external dependencies, zero heap allocations)
// ---------------------------------------------------------------------------

const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9,
    14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15,
    21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

struct Md5 {
    state: [u32; 4],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Md5 {
    fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        self.total_len = self.total_len.wrapping_add(input.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(input.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&input[..take]);
            self.buf_len += take;
            input = &input[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while input.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&input[..64]);
            self.compress(&block);
            input = &input[64..];
        }
        if !input.is_empty() {
            self.buf[..input.len()].copy_from_slice(input);
            self.buf_len = input.len();
        }
    }

    fn update_ascii_lowercase(&mut self, input: &[u8]) {
        let mut chunk = [0u8; 64];
        for part in input.chunks(64) {
            for (dst, &b) in chunk.iter_mut().zip(part) {
                *dst = b.to_ascii_lowercase();
            }
            self.update(&chunk[..part.len()]);
        }
    }

    fn finalize(mut self) -> [u8; 16] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_le_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 16];
        for (chunk, word) in out.chunks_exact_mut(4).zip(self.state) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut m = [0u32; 16];
        for (word, bytes) in m.iter_mut().zip(block.chunks_exact(4)) {
            *word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
        let [mut a, mut b, mut c, mut d] = self.state;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | (!b & d), i),
                16..=31 => ((d & b) | (!d & c), (5 * i + 1) & 15),
                32..=47 => (b ^ c ^ d, (3 * i + 5) & 15),
                _ => (c ^ (b | !d), (7 * i) & 15),
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(MD5_K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(MD5_S[i]));
            a = temp;
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
    }
}

pub(crate) fn md5_seed_basename(seed: &str, filename: &str) -> [u8; 16] {
    let mut hasher = Md5::new();
    hasher.update(seed.as_bytes());
    hasher.update_ascii_lowercase(basename(filename).as_bytes());
    hasher.finalize()
}

// ---------------------------------------------------------------------------
// Standard MT19937 (`mt19937ar.c`, matches `sub_1400f62b0`)
// ---------------------------------------------------------------------------

const MT_N: usize = 624;
const MT_M: usize = 397;
const MT_MATRIX_A: u32 = 0x9908_b0df;
const MT_UPPER_MASK: u32 = 0x8000_0000;
const MT_LOWER_MASK: u32 = 0x7fff_ffff;

struct Mt19937 {
    mt: [u32; MT_N],
    index: usize,
}

impl Mt19937 {
    fn from_seed(seed: u32) -> Self {
        let mut mt = [0u32; MT_N];
        mt[0] = seed;
        for i in 1..MT_N {
            let prev = mt[i - 1];
            mt[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { mt, index: MT_N }
    }

    fn from_array(init_key: &[u32]) -> Self {
        let mut rng = Self::from_seed(19_650_218);
        let mut i = 1usize;
        let mut j = 0usize;
        let key_len = init_key.len();
        if key_len > 0 {
            for _ in 0..MT_N.max(key_len) {
                let prev = rng.mt[i - 1];
                rng.mt[i] = (rng.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1_664_525))
                    .wrapping_add(init_key[j])
                    .wrapping_add(j as u32);
                i += 1;
                j += 1;
                if i >= MT_N {
                    rng.mt[0] = rng.mt[MT_N - 1];
                    i = 1;
                }
                if j >= key_len {
                    j = 0;
                }
            }
        }
        for _ in 0..(MT_N - 1) {
            let prev = rng.mt[i - 1];
            rng.mt[i] = (rng.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1_566_083_941))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= MT_N {
                rng.mt[0] = rng.mt[MT_N - 1];
                i = 1;
            }
        }
        rng.mt[0] = 0x8000_0000;
        rng.index = MT_N;
        rng
    }

    fn twist(&mut self) {
        for kk in 0..(MT_N - MT_M) {
            let y = (self.mt[kk] & MT_UPPER_MASK) | (self.mt[kk + 1] & MT_LOWER_MASK);
            self.mt[kk] = self.mt[kk + MT_M] ^ (y >> 1) ^ if y & 1 != 0 { MT_MATRIX_A } else { 0 };
        }
        for kk in (MT_N - MT_M)..(MT_N - 1) {
            let y = (self.mt[kk] & MT_UPPER_MASK) | (self.mt[kk + 1] & MT_LOWER_MASK);
            self.mt[kk] =
                self.mt[kk - (MT_N - MT_M)] ^ (y >> 1) ^ if y & 1 != 0 { MT_MATRIX_A } else { 0 };
        }
        let y = (self.mt[MT_N - 1] & MT_UPPER_MASK) | (self.mt[0] & MT_LOWER_MASK);
        self.mt[MT_N - 1] = self.mt[MT_M - 1] ^ (y >> 1) ^ if y & 1 != 0 { MT_MATRIX_A } else { 0 };
        self.index = 0;
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        if self.index >= MT_N {
            self.twist();
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    fn fill_bytes(&mut self, out: &mut [u8]) {
        let mut chunks = out.chunks_exact_mut(4);
        for chunk in &mut chunks {
            chunk.copy_from_slice(&self.next_u32().to_le_bytes());
        }
        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let bytes = self.next_u32().to_le_bytes();
            rem.copy_from_slice(&bytes[..rem.len()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    #[test]
    fn md5_rfc1321_vectors() {
        let cases = [
            ("", "d41d8cd98f00b204e9800998ecf8427e"),
            ("a", "0cc175b9c0f1b6a831c399e269772661"),
            ("abc", "900150983cd24fb0d6963f7d28e17f72"),
            ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
            (
                "abcdefghijklmnopqrstuvwxyz",
                "c3fcd3d76192e4007dfb496cca67e13b",
            ),
            (
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
                "d174ab98d277d9f5a5611c2c9f419d9f",
            ),
            (
                "12345678901234567890123456789012345678901234567890123456789012345678901234567890",
                "57edf4a22be3c955ac49da2e2107b67a",
            ),
        ];
        for (input, expected) in cases {
            let mut hasher = Md5::new();
            hasher.update(input.as_bytes());
            assert_eq!(hex(&hasher.finalize()), expected, "input={input:?}");
        }
    }

    #[test]
    fn mt19937_init_by_array_reference_vector() {
        let mut mt = Mt19937::from_array(&[0x123, 0x234, 0x345, 0x456]);
        assert_eq!(mt.next_u32(), 1_067_595_299);
        assert_eq!(mt.next_u32(), 955_945_823);
        assert_eq!(mt.next_u32(), 477_289_528);
        assert_eq!(mt.next_u32(), 4_107_218_783);
        assert_eq!(mt.next_u32(), 4_228_976_476);
    }

    #[test]
    fn basename_and_case_folding() {
        assert_eq!(basename("a/b/File.PSB.m"), "File.PSB.m");
        assert_eq!(basename(r"a\b\File.PSB.m"), "File.PSB.m");
        assert_eq!(basename("plain.webm"), "plain.webm");

        let k1 = derive_key("TestSeed", "dir/sub/FILE.WEBM", 32);
        let k2 = derive_key("TestSeed", r"other\file.webm", 32);
        let k3 = derive_key("TestSeed", "file.webm", 32);
        assert_eq!(k1, k2);
        assert_eq!(k2, k3);
    }

    #[test]
    fn mdf_roundtrip_encrypted_and_unencrypted() {
        use flate2::Compression;
        use flate2::write::ZlibEncoder;
        use std::io::Write;

        let plain = b"Hello M2LIB mdf container! ".repeat(64);
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&plain).unwrap();
        let compressed = encoder.finish().unwrap();

        let seed = "SyntheticSeed123";
        let filename = "path/to/Test.dat.m";
        let key = derive_key(seed, filename, M2_KEY_LEN);

        let mut encrypted = Vec::with_capacity(8 + compressed.len());
        encrypted.extend_from_slice(&MAGIC_MDF);
        encrypted.extend_from_slice(&(plain.len() as u32).to_le_bytes());
        for (i, &b) in compressed.iter().enumerate() {
            encrypted.push(b ^ key[i % M2_KEY_LEN]);
        }

        let mut out = Vec::new();
        decompress_m2(&encrypted, seed, filename, &mut out).unwrap();
        assert_eq!(out, plain);

        // Unencrypted mdf (empty seed)
        let mut unencrypted = Vec::with_capacity(8 + compressed.len());
        unencrypted.extend_from_slice(&MAGIC_MDF);
        unencrypted.extend_from_slice(&(plain.len() as u32).to_le_bytes());
        unencrypted.extend_from_slice(&compressed);
        decompress_m2(&unencrypted, "", filename, &mut out).unwrap();
        assert_eq!(out, plain);
    }

    #[test]
    fn mzs_raw_block_roundtrip_encrypted() {
        // Minimal valid Zstd frame: magic (4B) + FHD (Single_Segment, FCS=1B: 0x20) + FCS (len)
        // + 3-byte Raw block header (Last=1, Type=Raw(0), Size=len) + raw payload.
        let plain = b"Synthetic M2LIB Zstd payload for unit test!";
        let len = plain.len();
        let mut zstd_frame = Vec::new();
        zstd_frame.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
        zstd_frame.push(0x20); // Single_Segment_Flag = 1, FCS_Field_Size = 1 byte
        zstd_frame.push(len as u8);
        let block_hdr = ((len as u32) << 3) | 1; // Last_Block = 1, Block_Type = 0 (Raw)
        zstd_frame.push((block_hdr & 0xff) as u8);
        zstd_frame.push(((block_hdr >> 8) & 0xff) as u8);
        zstd_frame.push(((block_hdr >> 16) & 0xff) as u8);
        zstd_frame.extend_from_slice(plain);

        let seed = "UnitTestSeed";
        let filename = "script/main.nut.m";
        let key = derive_key(seed, filename, M2_KEY_LEN);

        let mut container = Vec::with_capacity(8 + zstd_frame.len());
        container.extend_from_slice(&MAGIC_MZS);
        container.extend_from_slice(&(len as u32).to_le_bytes());
        for (i, &b) in zstd_frame.iter().enumerate() {
            container.push(b ^ key[i % M2_KEY_LEN]);
        }

        let mut decoder = MzsDecoder::new();
        let mut out = Vec::new();
        decoder
            .decompress(&container, seed, filename, &mut out)
            .unwrap();
        assert_eq!(out, plain);

        // Reuse the same decoder and buffer for a raw pass-through payload.
        let raw = b"PSB\0raw_payload";
        decoder.decompress(raw, seed, filename, &mut out).unwrap();
        assert_eq!(out, raw);
    }
}
