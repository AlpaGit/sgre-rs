//! M2LIB `*_info.psb.m` + `*_body.bin` archive index and direct-seek reader.
//!
//! Verified against `sgre_steam.exe`:
//! - `sub_1404d6530`: loads `file_info` (`name -> [offset, size]`) and `expire_suffix_list`
//!   from `*_info.psb.m`.
//! - `ArchiveIndex` keeps only the single decompressed PSB buffer in memory and queries `file_info`
//!   directly via zero-copy trie + binary search (no per-entry `HashMap` or `String` allocations).
//! - `ArchiveReader<R>` seeks directly to `(offset, size)` in `*_body.bin` so multi-gigabyte
//!   archives such as `image_body.bin` (2.26 GiB) never need to be loaded into memory.

use std::borrow::Cow;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::crypto::{MAGIC_MDF, MAGIC_MZS, MzsDecoder};
use crate::error::{Error, Result};
use crate::psb::{ObjectRef, PsbRef, ValueRef};

/// Byte location of an entry inside a `*_body.bin` archive payload.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct EntryInfo {
    /// Byte offset from the start of `*_body.bin`.
    pub offset: u64,
    /// Byte length of the stored entry (compressed `mzs\0`/`mdf\0` or raw).
    pub size: u64,
}

/// Parsed `*_info.psb.m` archive index backed by a single decompressed PSB buffer.
///
/// Lookups run directly on the PSB's compressed name trie and sorted key array with zero
/// per-entry heap allocations.
pub struct ArchiveIndex {
    // Single owned buffer for the decompressed `*_info.psb.m` PSB payload; borrows cannot outlive
    // the caller's temporary input buffer.
    psb_data: Box<[u8]>,
    // Typically 0 or 1 short suffix (such as `".m"`), materialized once at load time.
    expire_suffixes: Vec<String>,
    entry_count: usize,
}

impl ArchiveIndex {
    /// Decompresses (if wrapped in `mzs\0`/`mdf\0`) and parses a `*_info.psb.m` index buffer.
    ///
    /// # Errors
    /// Returns an error if decompression fails, the PSB is malformed, or `file_info` is missing
    /// or not an object.
    pub fn parse(info_bytes: &[u8], seed: &str, info_filename: &str) -> Result<Self> {
        let mut decoder = MzsDecoder::new();
        Self::parse_with_decoder(&mut decoder, info_bytes, seed, info_filename)
    }

    /// Like [`Self::parse`], reusing an existing [`MzsDecoder`].
    ///
    /// # Errors
    /// Returns an error if decompression fails, the PSB is malformed, or `file_info` is missing
    /// or not an object.
    pub fn parse_with_decoder(
        decoder: &mut MzsDecoder,
        info_bytes: &[u8],
        seed: &str,
        info_filename: &str,
    ) -> Result<Self> {
        // Allocates one buffer sized to the decompressed index PSB, shrunk to fit as Box<[u8]>.
        let mut buf = Vec::new();
        decoder.decompress(info_bytes, seed, info_filename, &mut buf)?;
        let psb_data = buf.into_boxed_slice();

        let psb = PsbRef::parse(&psb_data)?;
        let root = psb.root_object()?;

        let entry_count = match root.get("file_info")? {
            Some(ValueRef::Object(file_info)) => file_info.len(),
            Some(ValueRef::Null) => 0,
            _ => {
                return Err(Error::InvalidArchiveIndex(
                    "missing or non-object `file_info`",
                ));
            }
        };

        let mut expire_suffixes = Vec::new();
        if let Some(list) = root.get("expire_suffix_list")?.and_then(|v| v.as_list()) {
            expire_suffixes.reserve(list.len());
            for item in list.iter() {
                let value = item?;
                let suffix = value.as_str().ok_or(Error::InvalidArchiveIndex(
                    "non-string element in `expire_suffix_list`",
                ))?;
                expire_suffixes.push(suffix.to_owned());
            }
        }

        Ok(Self {
            psb_data,
            expire_suffixes,
            entry_count,
        })
    }

    /// Returns a zero-copy [`PsbRef`] view over the underlying index PSB.
    pub fn psb(&self) -> PsbRef<'_> {
        // INVARIANT: `self.psb_data` was validated by `PsbRef::parse` in `parse_with_decoder`.
        PsbRef::parse(&self.psb_data).expect("validated ArchiveIndex PSB")
    }

    /// Returns the number of entries recorded in `file_info`.
    #[inline]
    pub fn len(&self) -> usize {
        self.entry_count
    }

    /// Returns `true` if `file_info` has no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entry_count == 0
    }

    /// Returns the suffixes from `expire_suffix_list` (typically `[".m"]`).
    #[inline]
    pub fn expire_suffixes(&self) -> &[String] {
        &self.expire_suffixes
    }

    /// Looks up an entry's `(offset, size)` in `file_info` with zero heap allocation.
    ///
    /// # Errors
    /// Returns an error if the matched `file_info` value is not a 2-element integer list.
    pub fn get(&self, name: &str) -> Result<Option<EntryInfo>> {
        let Some(file_info) = self.file_info_object()? else {
            return Ok(None);
        };
        let Some(val) = file_info.get(name)? else {
            return Ok(None);
        };
        parse_entry_info(val).map(Some)
    }

    /// Writes the decryption filename for `entry_name` into `out` without allocating if `out`
    /// has sufficient capacity.
    ///
    /// Appends the first suffix in `expire_suffix_list` (for example `".psb.m"`, `".scn.m"`,
    /// `".nut.m"`) unless `entry_name` already ends with `".m"` or one of the listed suffixes.
    pub fn decrypt_name_into(&self, entry_name: &str, out: &mut String) {
        out.clear();
        out.push_str(entry_name);
        if let Some(first) = self.expire_suffixes.first()
            && !entry_name.ends_with(".m")
            && !self
                .expire_suffixes
                .iter()
                .any(|s| entry_name.ends_with(s.as_str()))
        {
            out.push_str(first);
        }
    }

    /// Resolves the decryption filename for `entry_name`, borrowing `entry_name` when no suffix
    /// needs to be appended.
    pub fn decrypt_name<'a>(&self, entry_name: &'a str) -> Cow<'a, str> {
        if let Some(first) = self.expire_suffixes.first()
            && !entry_name.ends_with(".m")
            && !self
                .expire_suffixes
                .iter()
                .any(|s| entry_name.ends_with(s.as_str()))
        {
            // Allocates only when a suffix must be appended.
            let mut owned = String::with_capacity(entry_name.len() + first.len());
            owned.push_str(entry_name);
            owned.push_str(first);
            return Cow::Owned(owned);
        }
        Cow::Borrowed(entry_name)
    }

    /// Iterates over all `(name, EntryInfo)` entries using one reused `String` key buffer
    /// (zero per-entry heap allocations).
    ///
    /// # Errors
    /// Propagates any PSB decoding error or error returned by `f`.
    pub fn for_each_entry<F>(&self, mut f: F) -> Result<()>
    where
        F: FnMut(&str, EntryInfo) -> Result<()>,
    {
        let Some(file_info) = self.file_info_object()? else {
            return Ok(());
        };
        file_info.for_each_entry(|name, val| {
            let info = parse_entry_info(val)?;
            f(name, info)
        })
    }

    /// Returns an iterator yielding `(String, EntryInfo)` pairs.
    ///
    /// For large archives (such as `voice` with 14k entries), prefer [`Self::for_each_entry`].
    pub fn iter(&self) -> ArchiveEntryIter<'_> {
        // INVARIANT: `file_info` was validated in `parse_with_decoder`.
        let file_info = self
            .file_info_object()
            .expect("validated ArchiveIndex file_info");
        ArchiveEntryIter { file_info, slot: 0 }
    }

    fn file_info_object(&self) -> Result<Option<ObjectRef<'_>>> {
        let psb = self.psb();
        let root = psb.root_object()?;
        match root.get("file_info")? {
            Some(ValueRef::Object(obj)) => Ok(Some(obj)),
            Some(ValueRef::Null) => Ok(None),
            _ => Err(Error::InvalidArchiveIndex(
                "missing or non-object `file_info`",
            )),
        }
    }
}

/// Lazy iterator over `(String, EntryInfo)` pairs in an [`ArchiveIndex`].
pub struct ArchiveEntryIter<'a> {
    file_info: Option<ObjectRef<'a>>,
    slot: usize,
}

impl Iterator for ArchiveEntryIter<'_> {
    type Item = Result<(String, EntryInfo)>;

    fn next(&mut self) -> Option<Self::Item> {
        let file_info = self.file_info?;
        if self.slot >= file_info.len() {
            return None;
        }
        let slot = self.slot;
        self.slot += 1;
        match file_info.entry_by_slot(slot) {
            Ok(Some((name_id, val))) => {
                let name = match file_info.psb().resolve_name(name_id) {
                    Ok(n) => n,
                    Err(e) => return Some(Err(e)),
                };
                let info = match parse_entry_info(val) {
                    Ok(i) => i,
                    Err(e) => return Some(Err(e)),
                };
                Some(Ok((name, info)))
            }
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self
            .file_info
            .map_or(0, |fi| fi.len().saturating_sub(self.slot));
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ArchiveEntryIter<'_> {}

fn parse_entry_info(val: ValueRef<'_>) -> Result<EntryInfo> {
    let list = val
        .as_list()
        .ok_or(Error::InvalidArchiveIndex("file_info entry is not a list"))?;
    if list.len() < 2 {
        return Err(Error::InvalidArchiveIndex(
            "file_info entry has fewer than 2 elements",
        ));
    }
    let offset = list
        .get(0)?
        .and_then(|v| v.as_u64())
        .ok_or(Error::InvalidArchiveIndex("file_info offset is not u64"))?;
    let size = list
        .get(1)?
        .and_then(|v| v.as_u64())
        .ok_or(Error::InvalidArchiveIndex("file_info size is not u64"))?;
    Ok(EntryInfo { offset, size })
}

/// Direct-seek reader for a paired `*_info.psb.m` index and `*_body.bin` stream.
///
/// Never loads `*_body.bin` into memory; keeps reusable decompression and scratch buffers so
/// repeated entry reads avoid redundant allocations.
pub struct ArchiveReader<R> {
    index: ArchiveIndex,
    body: R,
    // Owned seed string because `ArchiveReader` is a long-lived handle independent of callers.
    seed: String,
    decoder: MzsDecoder,
    // Reused buffer for compressed `mzs\0`/`mdf\0` slices read from `body`.
    raw_scratch: Vec<u8>,
    // Reused buffer for resolving `entry_name + suffix` without allocating per read.
    name_scratch: String,
}

impl ArchiveReader<File> {
    /// Opens a `*_info.psb.m` index file and pairs it with a `*_body.bin` file handle.
    ///
    /// Only the small `*_info.psb.m` file is read into memory; `*_body.bin` is kept open for
    /// direct seeks.
    ///
    /// # Errors
    /// Returns an error if either file cannot be opened/read or the index PSB is invalid.
    pub fn open_file(
        info_path: impl AsRef<Path>,
        body_path: impl AsRef<Path>,
        seed: impl Into<String>,
    ) -> Result<Self> {
        let info_path = info_path.as_ref();
        let seed = seed.into();
        let info_filename = info_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or(Error::InvalidArchiveIndex("non-UTF-8 info filename"))?;

        let info_bytes = std::fs::read(info_path)?;
        let mut decoder = MzsDecoder::new();
        let index =
            ArchiveIndex::parse_with_decoder(&mut decoder, &info_bytes, &seed, info_filename)?;
        let body = File::open(body_path)?;

        Ok(Self {
            index,
            body,
            seed,
            decoder,
            raw_scratch: Vec::new(),
            name_scratch: String::new(),
        })
    }
}

impl<R> ArchiveReader<R> {
    /// Constructs a reader from a pre-parsed [`ArchiveIndex`] and any `Read + Seek` body source.
    pub fn new(index: ArchiveIndex, body: R, seed: impl Into<String>) -> Self {
        Self {
            index,
            body,
            seed: seed.into(),
            decoder: MzsDecoder::new(),
            raw_scratch: Vec::new(),
            name_scratch: String::new(),
        }
    }

    /// Returns a shared reference to the parsed [`ArchiveIndex`].
    #[inline]
    pub fn index(&self) -> &ArchiveIndex {
        &self.index
    }

    /// Consumes the reader and returns the underlying body source.
    #[inline]
    pub fn into_inner(self) -> R {
        self.body
    }
}

impl<R: Read + Seek> ArchiveReader<R> {
    /// Reads the raw stored bytes of `entry` from `*_body.bin` into `out` without decrypting or
    /// decompressing.
    ///
    /// # Errors
    /// Returns an error if seeking or reading fails or `entry.size` exceeds `usize::MAX`.
    pub fn read_raw_entry_into(&mut self, entry: EntryInfo, out: &mut Vec<u8>) -> Result<()> {
        let size = usize::try_from(entry.size)
            .map_err(|_| Error::InvalidArchiveIndex("entry size exceeds address space"))?;
        out.clear();
        if size == 0 {
            return Ok(());
        }
        out.resize(size, 0);
        self.body.seek(SeekFrom::Start(entry.offset))?;
        self.body.read_exact(out)?;
        Ok(())
    }

    /// Looks up `name` in the index and reads its raw stored bytes into `out`.
    ///
    /// # Errors
    /// Returns [`Error::EntryNotFound`] if `name` is not present, or an I/O / index error.
    pub fn read_raw_into(&mut self, name: &str, out: &mut Vec<u8>) -> Result<()> {
        let entry = self
            .index
            .get(name)?
            .ok_or_else(|| Error::EntryNotFound(name.to_owned()))?;
        self.read_raw_entry_into(entry, out)
    }

    /// Looks up `name` in the index, reads its stored bytes from `*_body.bin`, and transparently
    /// decrypts + decompresses `mzs\0` / `mdf\0` entries into `out`.
    ///
    /// Unwrapped entries (such as raw `PSB\0` audio in `sound` / `voice` archives) are read
    /// directly into `out` with zero extra buffer copy.
    ///
    /// # Errors
    /// Returns [`Error::EntryNotFound`] if `name` is not present, or an I/O / decoding error.
    pub fn read_entry_into(&mut self, name: &str, out: &mut Vec<u8>) -> Result<()> {
        let entry = self
            .index
            .get(name)?
            .ok_or_else(|| Error::EntryNotFound(name.to_owned()))?;
        self.read_entry_by_info_into(name, entry, out)
    }

    /// Reads and transparently decrypts + decompresses an already-resolved [`EntryInfo`] into
    /// `out`, avoiding a second `file_info` lookup during batch iteration.
    ///
    /// # Errors
    /// Returns an I/O or decompression error.
    pub fn read_entry_by_info_into(
        &mut self,
        name: &str,
        entry: EntryInfo,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let size = usize::try_from(entry.size)
            .map_err(|_| Error::InvalidArchiveIndex("entry size exceeds address space"))?;
        out.clear();
        if size == 0 {
            return Ok(());
        }

        self.body.seek(SeekFrom::Start(entry.offset))?;
        if size < 4 {
            out.resize(size, 0);
            self.body.read_exact(out)?;
            return Ok(());
        }

        let mut magic = [0u8; 4];
        self.body.read_exact(&mut magic)?;

        if magic == MAGIC_MZS || magic == MAGIC_MDF {
            self.raw_scratch.resize(size, 0);
            self.raw_scratch[..4].copy_from_slice(&magic);
            self.body.read_exact(&mut self.raw_scratch[4..])?;

            self.index.decrypt_name_into(name, &mut self.name_scratch);
            self.decoder
                .decompress(&self.raw_scratch, &self.seed, &self.name_scratch, out)
        } else {
            // Raw entry (e.g. plain PSB\0 audio): read straight into `out` without an extra copy.
            out.resize(size, 0);
            out[..4].copy_from_slice(&magic);
            self.body.read_exact(&mut out[4..])?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    use super::*;
    use crate::crypto::{M2_KEY_LEN, MAGIC_MDF, derive_key};
    use crate::psb::MAGIC_PSB;

    fn write_int_array(out: &mut Vec<u8>, values: &[u32]) {
        out.push(0x10);
        out.extend_from_slice(&(values.len() as u32).to_le_bytes());
        out.push(0x10);
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn build_minimal_info_psb(
        entries: &[(&str, u64, u64)],
        suffix: &str,
        null_file_info: bool,
    ) -> Vec<u8> {
        let mut names: Vec<&str> = vec!["expire_suffix_list", "file_info"];
        for &(name, _, _) in entries {
            names.push(name);
        }

        // Build simple double-array trie
        #[derive(Default)]
        struct Node {
            children: Vec<(u8, usize)>,
            leaf_id: Option<u32>,
        }
        let mut nodes = vec![Node::default()];
        for (id, name) in names.iter().enumerate() {
            let mut cur = 0usize;
            for b in name.bytes().chain(core::iter::once(0u8)) {
                if let Some(&(_, next)) = nodes[cur].children.iter().find(|&&(c, _)| c == b) {
                    cur = next;
                } else {
                    let next = nodes.len();
                    nodes.push(Node::default());
                    nodes[cur].children.push((b, next));
                    cur = next;
                }
            }
            nodes[cur].leaf_id = Some(id as u32);
        }
        let mut tree = vec![0u32];
        let mut parents = vec![0u32];
        let mut used = vec![true];
        let mut tails = vec![0u32; names.len()];
        let mut slot_of = vec![0usize; nodes.len()];
        let mut q = std::collections::VecDeque::from([0usize]);
        while let Some(nid) = q.pop_front() {
            let slot = slot_of[nid];
            if let Some(lid) = nodes[nid].leaf_id {
                tree[slot] = lid;
                tails[lid as usize] = slot as u32;
                continue;
            }
            if nodes[nid].children.is_empty() {
                continue;
            }
            let mut base = 1usize;
            'find_base: loop {
                for &(b, _) in &nodes[nid].children {
                    let t = base + usize::from(b);
                    if t < used.len() && used[t] {
                        base += 1;
                        continue 'find_base;
                    }
                }
                break;
            }
            tree[slot] = base as u32;
            for &(b, cnid) in &nodes[nid].children {
                let t = base + usize::from(b);
                if t >= used.len() {
                    used.resize(t + 1, false);
                    tree.resize(t + 1, 0);
                    parents.resize(t + 1, 0);
                }
                used[t] = true;
                parents[t] = slot as u32;
                slot_of[cnid] = t;
                q.push_back(cnid);
            }
        }

        let mut buf = vec![0u8; 0x2c];
        buf[0..4].copy_from_slice(&MAGIC_PSB);
        buf[4..6].copy_from_slice(&3u16.to_le_bytes());

        let names_off = buf.len() as u32;
        write_int_array(&mut buf, &tree);
        write_int_array(&mut buf, &parents);
        write_int_array(&mut buf, &tails);

        let str_off = buf.len() as u32;
        write_int_array(&mut buf, &[0]);
        let str_data = buf.len() as u32;
        buf.extend_from_slice(suffix.as_bytes());
        buf.push(0);

        let mut root_vals = Vec::new();
        let mut root_offsets = Vec::new();

        // 0: expire_suffix_list = [suffix]
        root_offsets.push(root_vals.len() as u32);
        root_vals.push(0x20);
        write_int_array(&mut root_vals, &[0]);
        root_vals.push(0x15);
        root_vals.push(0);

        // 1: file_info
        root_offsets.push(root_vals.len() as u32);
        if null_file_info {
            root_vals.push(0x01);
        } else {
            root_vals.push(0x21);
            let fi_keys: Vec<u32> = (0..entries.len()).map(|i| (i + 2) as u32).collect();
            let mut fi_vals = Vec::new();
            let mut fi_offsets = Vec::new();
            for &(_, off, sz) in entries {
                fi_offsets.push(fi_vals.len() as u32);
                fi_vals.push(0x20);
                let mut item_bytes = Vec::new();
                let mut item_offs = Vec::new();
                for v in [off, sz] {
                    item_offs.push(item_bytes.len() as u32);
                    item_bytes.push(0x0c);
                    item_bytes.extend_from_slice(&(v as i64).to_le_bytes());
                }
                write_int_array(&mut fi_vals, &item_offs);
                fi_vals.extend_from_slice(&item_bytes);
            }
            write_int_array(&mut root_vals, &fi_keys);
            write_int_array(&mut root_vals, &fi_offsets);
            root_vals.extend_from_slice(&fi_vals);
        }

        let entries_off = buf.len() as u32;
        buf.push(0x21);
        write_int_array(&mut buf, &[0, 1]);
        write_int_array(&mut buf, &root_offsets);
        buf.extend_from_slice(&root_vals);

        buf[0x08..0x0c].copy_from_slice(&names_off.to_le_bytes());
        buf[0x0c..0x10].copy_from_slice(&names_off.to_le_bytes());
        buf[0x10..0x14].copy_from_slice(&str_off.to_le_bytes());
        buf[0x14..0x18].copy_from_slice(&str_data.to_le_bytes());
        buf[0x24..0x28].copy_from_slice(&entries_off.to_le_bytes());
        buf
    }

    #[test]
    fn archive_reader_reads_encrypted_mdf_and_raw_entries_and_empty_index() {
        let seed = "ArchiveUnitSeed";

        // Build an encrypted mdf entry for "dir/hello" -> decrypted with "dir/hello.psb.m"
        let plain_a = b"Hello from encrypted mdf entry!";
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(plain_a).unwrap();
        let compressed_a = enc.finish().unwrap();
        let key_a = derive_key(seed, "dir/hello.psb.m", M2_KEY_LEN);
        let mut entry_a = Vec::with_capacity(8 + compressed_a.len());
        entry_a.extend_from_slice(&MAGIC_MDF);
        entry_a.extend_from_slice(&(plain_a.len() as u32).to_le_bytes());
        for (i, &b) in compressed_a.iter().enumerate() {
            entry_a.push(b ^ key_a[i % M2_KEY_LEN]);
        }

        // Build a raw unwrapped entry for "already.m" (already ends with .m)
        let entry_b = b"PSB\0raw_uncompressed_bytes";

        let mut body = Vec::new();
        let off_a = body.len() as u64;
        body.extend_from_slice(&entry_a);
        let off_b = body.len() as u64;
        body.extend_from_slice(entry_b);

        let info_psb = build_minimal_info_psb(
            &[
                ("dir/hello", off_a, entry_a.len() as u64),
                ("already.m", off_b, entry_b.len() as u64),
            ],
            ".psb.m",
            false,
        );
        let index = ArchiveIndex::parse(&info_psb, seed, "test_info.psb.m").unwrap();
        assert_eq!(index.len(), 2);
        assert_eq!(index.decrypt_name("dir/hello"), "dir/hello.psb.m");
        assert_eq!(index.decrypt_name("already.m"), "already.m");

        let mut reader = ArchiveReader::new(index, Cursor::new(body), seed);
        let mut out = Vec::new();
        reader.read_entry_into("dir/hello", &mut out).unwrap();
        assert_eq!(out, plain_a);

        reader.read_entry_into("already.m", &mut out).unwrap();
        assert_eq!(out, entry_b);

        assert!(matches!(
            reader.read_entry_into("missing", &mut out),
            Err(Error::EntryNotFound(_))
        ));

        // Empty archive with `file_info: null` (like `map_info.psb.m`)
        let empty_psb = build_minimal_info_psb(&[], ".psb.m", true);
        let empty_idx = ArchiveIndex::parse(&empty_psb, seed, "map_info.psb.m").unwrap();
        assert!(empty_idx.is_empty());
        assert_eq!(empty_idx.get("anything").unwrap(), None);
        assert_eq!(empty_idx.iter().count(), 0);
    }
}
