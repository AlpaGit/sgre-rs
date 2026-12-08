//! Streaming decryption for M2LIB encrypted WebM/Matroska videos (`movie/*.webm`).
//!
//! Verified against `sgre_steam.exe`:
//! - `MkvFileReader` (`sub_1400f6740`, `sub_1400f62b0`, `0x1400f6a70`): derives a `0x1000`
//!   (4096-byte) key from `seed + basename(filename).to_ascii_lowercase()` and XORs file bytes
//!   in place at `file_offset % 4096` with no header, enabling O(1) random seeking.

use std::io::{self, Read, Seek, SeekFrom};

use crate::crypto::{MKV_KEY_LEN, derive_key_into};

const KEY_MASK: usize = MKV_KEY_LEN - 1;

/// Precomputed 4096-byte cyclic XOR key for an M2LIB encrypted WebM stream.
#[derive(Debug)]
pub struct MkvDecryptKey {
    key: [u8; MKV_KEY_LEN],
}

impl MkvDecryptKey {
    /// Derives the 4096-byte stream key for `filename` using `seed` (`sub_1400f62b0`).
    ///
    /// Only the basename after the last `/` or `\`, ASCII-lowercased, is used.
    pub fn new(seed: &str, filename: &str) -> Self {
        let mut key = [0u8; MKV_KEY_LEN];
        derive_key_into(seed, filename, &mut key);
        Self { key }
    }

    /// Returns the raw 4096-byte derived key.
    #[inline]
    pub fn as_bytes(&self) -> &[u8; MKV_KEY_LEN] {
        &self.key
    }

    /// XOR-decrypts (or encrypts) `buf` in place as bytes read starting at `file_offset`.
    ///
    /// Processes contiguous runs within the 4096-byte key ring without per-byte modulo or
    /// heap allocation.
    pub fn decrypt_at(&self, file_offset: u64, buf: &mut [u8]) {
        if buf.is_empty() {
            return;
        }
        let mut key_pos = (file_offset as usize) & KEY_MASK;
        let mut remaining = buf;
        while !remaining.is_empty() {
            let chunk_len = remaining.len().min(MKV_KEY_LEN - key_pos);
            let (head, tail) = remaining.split_at_mut(chunk_len);
            let key_slice = &self.key[key_pos..key_pos + chunk_len];
            for (b, &k) in head.iter_mut().zip(key_slice) {
                *b ^= k;
            }
            remaining = tail;
            key_pos = (key_pos + chunk_len) & KEY_MASK;
        }
    }
}

/// Streaming `Read + Seek` wrapper that transparently decrypts an M2LIB encrypted WebM file.
#[derive(Debug)]
pub struct MkvDecryptReader<R> {
    inner: R,
    key: MkvDecryptKey,
    pos: u64,
}

impl<R> MkvDecryptReader<R> {
    /// Wraps `inner` assuming its current stream position is byte 0.
    pub fn new(inner: R, key: MkvDecryptKey) -> Self {
        Self { inner, key, pos: 0 }
    }

    /// Wraps `inner` starting at an explicit stream offset `pos`.
    pub fn new_at(inner: R, key: MkvDecryptKey, pos: u64) -> Self {
        Self { inner, key, pos }
    }

    /// Convenience constructor deriving [`MkvDecryptKey`] from `seed` and `filename`.
    pub fn from_seed(inner: R, seed: &str, filename: &str) -> Self {
        Self::new(inner, MkvDecryptKey::new(seed, filename))
    }

    /// Returns the current tracked byte offset in the stream.
    #[inline]
    pub fn position(&self) -> u64 {
        self.pos
    }

    /// Returns a shared reference to the decryption key.
    #[inline]
    pub fn key(&self) -> &MkvDecryptKey {
        &self.key
    }

    /// Returns a shared reference to the underlying reader.
    #[inline]
    pub fn inner(&self) -> &R {
        &self.inner
    }

    /// Returns a mutable reference to the underlying reader.
    ///
    /// Callers that seek `inner` directly must keep [`Self::position`] consistent or seek through
    /// [`MkvDecryptReader`] itself.
    #[inline]
    pub fn inner_mut(&mut self) -> &mut R {
        &mut self.inner
    }

    /// Consumes the wrapper and returns the underlying reader.
    #[inline]
    pub fn into_inner(self) -> R {
        self.inner
    }
}

impl<R: Read> Read for MkvDecryptReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.key.decrypt_at(self.pos, &mut buf[..n]);
            self.pos = self.pos.saturating_add(n as u64);
        }
        Ok(n)
    }
}

impl<R: Seek> Seek for MkvDecryptReader<R> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let new_pos = self.inner.seek(pos)?;
        self.pos = new_pos;
        Ok(new_pos)
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Read, Seek, SeekFrom};

    use super::*;

    #[test]
    fn decrypt_streaming_and_random_seeks_across_key_boundaries() {
        let key = MkvDecryptKey::new("VideoSeed", "movie/Opening_EN.webm");

        // 10_000 bytes spans more than two full 4096-byte key wraps.
        let plain: Vec<u8> = (0..10_000u32)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xff) as u8)
            .collect();
        let mut encrypted = plain.clone();
        key.decrypt_at(0, &mut encrypted);
        assert_ne!(encrypted, plain);

        let mut reader = MkvDecryptReader::new(Cursor::new(encrypted), key);

        // Sequential chunked read with odd chunk sizes across 4096-byte boundaries.
        let mut full = Vec::new();
        let mut chunk = [0u8; 777];
        loop {
            let n = reader.read(&mut chunk).unwrap();
            if n == 0 {
                break;
            }
            full.extend_from_slice(&chunk[..n]);
        }
        assert_eq!(full, plain);
        assert_eq!(reader.position(), plain.len() as u64);

        // Random seeks (Start, Current, End) straddling 4096 and 8192 boundaries.
        let probes: &[(SeekFrom, usize, usize)] = &[
            (SeekFrom::Start(0), 0, 16),
            (SeekFrom::Start(4090), 4090, 24),
            (SeekFrom::Start(8191), 8191, 13),
            (SeekFrom::End(-500), 9500, 500),
            (SeekFrom::Start(4096), 4096, 4096),
        ];
        let mut buf = vec![0u8; 4096];
        for &(seek_pos, expected_offset, len) in probes {
            let actual = reader.seek(seek_pos).unwrap();
            assert_eq!(actual, expected_offset as u64);
            let slice = &mut buf[..len];
            reader.read_exact(slice).unwrap();
            assert_eq!(slice, &plain[expected_offset..expected_offset + len]);
        }

        // Relative backward seek via SeekFrom::Current.
        let cur = reader.seek(SeekFrom::Current(-100)).unwrap();
        let expected_start = (4096 + 4096 - 100) as usize;
        assert_eq!(cur, expected_start as u64);
        let mut small = [0u8; 64];
        reader.read_exact(&mut small).unwrap();
        assert_eq!(&small[..], &plain[expected_start..expected_start + 64]);
    }
}
