//! Portable virtual filesystem (VFS) over M2LIB `*_info.psb.m` / `*_body.bin` archives
//! and loose data files (such as `movie/*.webm`).
//!
//! Verified against `sgre_steam.exe`:
//! - `sub_140048590`: mounts `"script/"` from `"script_info.psb.m"` + `"script_body.bin"`.
//! - `System.mountArchive` (`0x140286c50`): mounts additional archives (`config`, `scenario`,
//!   `image`, `motion`, `font`, `sound`/`proton/sound`, `voice`/`proton/voice`, `map`).
//! - Decrypted buffers are shared via [`Arc<[u8]>`] with a bounded cache so repeated lookups
//!   (such as `PSBObject` / `PSBValue` / `Resource`) never duplicate large PSB payloads.

use std::collections::{HashMap, VecDeque};
use std::io::{Cursor, Read, Seek};
use std::sync::Arc;

use m2_archive::{ArchiveIndex, ArchiveReader};

use crate::error::{HostError, Result};

/// Portable seekable byte stream returned by [`ArchiveProvider::open_raw_stream`].
///
/// Allows desktop/Android frontends to stream multi-hundred-MB loose files (such as
/// `movie/*.webm`) directly from disk without buffering them into RAM, while WASM and in-memory
/// tests provide a [`Cursor<Arc<[u8]>>`].
pub trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

/// Default upper bound (64 MiB) for the in-memory VFS file cache.
pub const DEFAULT_CACHE_LIMIT_BYTES: usize = 64 * 1024 * 1024;

/// A single mounted M2LIB archive source capable of random-access entry reads.
pub trait MountedArchiveSource {
    /// Returns the parsed `*_info.psb.m` index.
    fn index(&self) -> &ArchiveIndex;

    /// Reads and transparently decrypts/decompresses `entry_name` into `out`.
    ///
    /// # Errors
    /// Returns an error if the entry is missing, corrupted, or I/O fails.
    fn read_entry_into(&mut self, entry_name: &str, out: &mut Vec<u8>) -> Result<()>;
}

/// Platform-independent storage backend for opening M2LIB archives and reading loose files.
///
/// Desktop/Android use [`FsArchiveProvider`]; WASM and unit tests use [`MemoryArchiveProvider`]
/// or a custom implementation backed by fetched/bundled buffers.
pub trait ArchiveProvider {
    /// Opens an archive pair `(info_path, body_path)` relative to the game data root using `seed`.
    ///
    /// # Errors
    /// Returns an error if either file is missing or the index cannot be decrypted/parsed.
    fn open_archive(
        &self,
        info_path: &str,
        body_path: &str,
        seed: &str,
    ) -> Result<Box<dyn MountedArchiveSource>>;

    /// Reads a loose (unarchived) file relative to the game data root, returning `Ok(None)` if absent.
    ///
    /// # Errors
    /// Returns an error on unexpected I/O failure.
    fn read_raw_file(&self, rel_path: &str) -> Result<Option<Arc<[u8]>>>;

    /// Returns `true` if a loose file exists at `rel_path` relative to the game data root.
    fn exists_raw_file(&self, rel_path: &str) -> bool;

    /// Returns the byte length of a loose file if it exists.
    fn raw_file_size(&self, rel_path: &str) -> Option<u64>;

    /// Opens a loose (unarchived) file as a seekable stream, returning `Ok(None)` if absent.
    ///
    /// Defaults to wrapping [`Self::read_raw_file`] in a [`Cursor`]; filesystem providers override
    /// this to open a direct [`std::fs::File`] handle without buffering the whole file in RAM.
    ///
    /// # Errors
    /// Returns an error on unexpected I/O failure.
    fn open_raw_stream(&self, rel_path: &str) -> Result<Option<Box<dyn ReadSeek>>> {
        match self.read_raw_file(rel_path)? {
            Some(bytes) => Ok(Some(Box::new(Cursor::new(bytes)))),
            None => Ok(None),
        }
    }

    /// Returns the local filesystem root directory backing this provider, if any.
    #[cfg(not(target_arch = "wasm32"))]
    fn archive_root(&self) -> Option<&std::path::Path> {
        None
    }
}

/// In-memory archive source backed by [`ArchiveReader<Cursor<Arc<[u8]>>>`].
pub struct MemoryArchiveSource {
    reader: ArchiveReader<Cursor<Arc<[u8]>>>,
}

impl MemoryArchiveSource {
    /// Creates an in-memory archive source from raw `*_info.psb.m` and `*_body.bin` buffers.
    ///
    /// # Errors
    /// Returns an error if the index cannot be decrypted or parsed.
    pub fn new(
        info_bytes: &[u8],
        info_filename: &str,
        body_bytes: Arc<[u8]>,
        seed: &str,
    ) -> Result<Self> {
        let index = ArchiveIndex::parse(info_bytes, seed, info_filename)?;
        let reader = ArchiveReader::new(index, Cursor::new(body_bytes), seed);
        Ok(Self { reader })
    }
}

impl MountedArchiveSource for MemoryArchiveSource {
    #[inline]
    fn index(&self) -> &ArchiveIndex {
        self.reader.index()
    }

    fn read_entry_into(&mut self, entry_name: &str, out: &mut Vec<u8>) -> Result<()> {
        self.reader.read_entry_into(entry_name, out)?;
        Ok(())
    }
}

/// Portable in-memory [`ArchiveProvider`] for unit tests, WASM, and bundled data.
#[derive(Default)]
pub struct MemoryArchiveProvider {
    // Shared immutable byte slices keyed by normalized relative path.
    files: HashMap<String, Arc<[u8]>>,
}

impl MemoryArchiveProvider {
    /// Creates an empty in-memory provider.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a file at `rel_path` (normalized to lowercase forward-slash).
    pub fn insert(&mut self, rel_path: &str, data: impl Into<Arc<[u8]>>) {
        self.files.insert(normalize_rel_path(rel_path), data.into());
    }
}

impl ArchiveProvider for MemoryArchiveProvider {
    fn open_archive(
        &self,
        info_path: &str,
        body_path: &str,
        seed: &str,
    ) -> Result<Box<dyn MountedArchiveSource>> {
        let info_key = normalize_rel_path(info_path);
        let body_key = normalize_rel_path(body_path);
        let info_bytes = self
            .files
            .get(&info_key)
            .ok_or_else(|| HostError::FileNotFound(info_path.to_owned()))?;
        let body_bytes = self
            .files
            .get(&body_key)
            .ok_or_else(|| HostError::FileNotFound(body_path.to_owned()))?;
        let info_filename = info_key.rsplit('/').next().unwrap_or(&info_key);
        let src =
            MemoryArchiveSource::new(info_bytes, info_filename, Arc::clone(body_bytes), seed)?;
        Ok(Box::new(src))
    }

    fn read_raw_file(&self, rel_path: &str) -> Result<Option<Arc<[u8]>>> {
        Ok(self
            .files
            .get(&normalize_rel_path(rel_path))
            .map(Arc::clone))
    }

    fn exists_raw_file(&self, rel_path: &str) -> bool {
        self.files.contains_key(&normalize_rel_path(rel_path))
    }

    fn raw_file_size(&self, rel_path: &str) -> Option<u64> {
        self.files
            .get(&normalize_rel_path(rel_path))
            .map(|b| b.len() as u64)
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod fs_provider {
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use m2_archive::ArchiveReader;

    use super::{ArchiveProvider, MountedArchiveSource, ReadSeek, normalize_rel_path};
    use crate::error::Result;

    /// Direct-seek file archive source wrapping [`ArchiveReader<File>`].
    pub struct FsArchiveSource {
        reader: ArchiveReader<File>,
    }

    impl MountedArchiveSource for FsArchiveSource {
        #[inline]
        fn index(&self) -> &m2_archive::ArchiveIndex {
            self.reader.index()
        }

        fn read_entry_into(&mut self, entry_name: &str, out: &mut Vec<u8>) -> Result<()> {
            self.reader.read_entry_into(entry_name, out)?;
            Ok(())
        }
    }

    /// Local filesystem [`ArchiveProvider`] rooted at the game data directory (e.g.
    /// `<SGRE_DIR>/wind3d11data`).
    ///
    /// Never modifies files on disk; multi-gigabyte `*_body.bin` archives are accessed via direct
    /// seeks without loading them into RAM.
    pub struct FsArchiveProvider {
        // Owned root path for resolving relative archive and loose-file paths.
        data_root: PathBuf,
    }

    impl FsArchiveProvider {
        /// Creates a provider rooted at `data_root`.
        pub fn new(data_root: impl AsRef<Path>) -> Self {
            Self {
                data_root: data_root.as_ref().to_path_buf(),
            }
        }

        /// Returns the configured data root directory.
        #[inline]
        pub fn data_root(&self) -> &Path {
            &self.data_root
        }

        fn resolve_path(&self, rel_path: &str) -> PathBuf {
            let norm = normalize_rel_path(rel_path);
            let mut out = self.data_root.clone();
            for part in norm.split('/') {
                if !part.is_empty() && part != "." && part != ".." {
                    out.push(part);
                }
            }
            out
        }
    }

    impl ArchiveProvider for FsArchiveProvider {
        fn open_archive(
            &self,
            info_path: &str,
            body_path: &str,
            seed: &str,
        ) -> Result<Box<dyn MountedArchiveSource>> {
            let info = self.resolve_path(info_path);
            let body = self.resolve_path(body_path);
            let reader = ArchiveReader::open_file(&info, &body, seed)?;
            Ok(Box::new(FsArchiveSource { reader }))
        }

        fn read_raw_file(&self, rel_path: &str) -> Result<Option<Arc<[u8]>>> {
            let path = self.resolve_path(rel_path);
            if !path.is_file() {
                return Ok(None);
            }
            let bytes = std::fs::read(path)?;
            Ok(Some(Arc::from(bytes.into_boxed_slice())))
        }

        fn exists_raw_file(&self, rel_path: &str) -> bool {
            self.resolve_path(rel_path).is_file()
        }

        fn raw_file_size(&self, rel_path: &str) -> Option<u64> {
            std::fs::metadata(self.resolve_path(rel_path))
                .ok()
                .filter(|m| m.is_file())
                .map(|m| m.len())
        }

        fn open_raw_stream(&self, rel_path: &str) -> Result<Option<Box<dyn ReadSeek>>> {
            let path = self.resolve_path(rel_path);
            if !path.is_file() {
                return Ok(None);
            }
            let file = File::open(path)?;
            Ok(Some(Box::new(file)))
        }

        fn archive_root(&self) -> Option<&Path> {
            Some(&self.data_root)
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use fs_provider::FsArchiveProvider;

struct MountedArchive {
    /// Normalized mount prefix ending with `'/'` (or empty string for root).
    mount_prefix: String,
    /// Original archive info path (used for logging and unmounting).
    info_path: String,
    /// Priority (higher mounts take precedence when paths overlap).
    priority: i32,
    /// Precomputed stripped extensions derived from `expire_suffix_list` (e.g. `".psb.m"` -> `".psb"`).
    stripped_exts: Vec<String>,
    source: Box<dyn MountedArchiveSource>,
}

/// Summary of a mounted archive for inspection and diagnostics.
#[derive(Debug, Clone)]
pub struct MountInfo {
    pub mount_prefix: String,
    pub info_path: String,
    pub entry_count: usize,
    pub priority: i32,
}

/// Virtual filesystem mounting M2LIB archives with zero-copy [`Arc<[u8]>`] sharing and bounded caching.
pub struct Vfs {
    provider: Box<dyn ArchiveProvider>,
    // Owned decryption seed string supplied by host configuration (never hardcoded in library).
    seed: String,
    mounts: Vec<MountedArchive>,
    // Bounded FIFO cache of decrypted buffers shared via Arc<[u8]> to avoid copying PSB payloads.
    cache: HashMap<String, Arc<[u8]>>,
    cache_order: VecDeque<String>,
    cache_bytes: usize,
    cache_limit: usize,
    // Reused scratch buffer for reading entries before freezing into Arc<[u8]>.
    read_scratch: Vec<u8>,
}

impl Vfs {
    /// Creates a new VFS backed by `provider` and decryption `seed`.
    pub fn new(provider: Box<dyn ArchiveProvider>, seed: impl Into<String>) -> Self {
        Self {
            provider,
            seed: seed.into(),
            mounts: Vec::new(),
            cache: HashMap::new(),
            cache_order: VecDeque::new(),
            cache_bytes: 0,
            cache_limit: DEFAULT_CACHE_LIMIT_BYTES,
            read_scratch: Vec::new(),
        }
    }

    /// Returns the configured decryption seed.
    #[inline]
    pub fn seed(&self) -> &str {
        &self.seed
    }

    /// Returns the configured cache byte limit.
    #[inline]
    pub fn cache_limit(&self) -> usize {
        self.cache_limit
    }

    /// Sets the maximum total bytes retained in the decoded buffer cache.
    pub fn set_cache_limit(&mut self, limit_bytes: usize) {
        self.cache_limit = limit_bytes;
        self.evict_to_budget();
    }

    /// Clears all cached file buffers without unmounting archives.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.cache_order.clear();
        self.cache_bytes = 0;
    }

    /// Mounts an M2LIB archive pair at `mount_path` (e.g. `"script/"`, `"config"`, `"sound/"`).
    ///
    /// # Errors
    /// Returns an error if the archive cannot be opened or its index is invalid.
    pub fn mount_archive(
        &mut self,
        mount_path: &str,
        info_path: &str,
        body_path: &str,
        priority: i32,
    ) -> Result<usize> {
        let prefix = normalize_mount_prefix(mount_path);
        let source = self
            .provider
            .open_archive(info_path, body_path, &self.seed)?;
        let entry_count = source.index().len();

        let mut stripped_exts = Vec::new();
        for suffix in source.index().expire_suffixes() {
            if let Some(stem) = suffix.strip_suffix(".m") {
                if !stem.is_empty() && !stripped_exts.iter().any(|s| s == stem) {
                    stripped_exts.push(stem.to_owned());
                }
            }
            if !suffix.is_empty() && !stripped_exts.iter().any(|s| s == suffix) {
                stripped_exts.push(suffix.clone());
            }
        }

        // Remove any previous mount with identical prefix + info_path to avoid duplicates.
        self.mounts
            .retain(|m| !(m.mount_prefix == prefix && m.info_path == info_path));
        self.mounts.push(MountedArchive {
            mount_prefix: prefix,
            info_path: info_path.to_owned(),
            priority,
            stripped_exts,
            source,
        });
        // Keep higher-priority mounts first; later mounts of equal priority override earlier ones.
        self.mounts.sort_by_key(|b| std::cmp::Reverse(b.priority));
        Ok(entry_count)
    }

    /// Unmounts archives matching `mount_path` (or `info_path`). Returns number removed.
    pub fn unmount_archive(&mut self, mount_path: &str) -> usize {
        let prefix = normalize_mount_prefix(mount_path);
        let before = self.mounts.len();
        self.mounts
            .retain(|m| m.mount_prefix != prefix && m.info_path != mount_path);
        let removed = before - self.mounts.len();
        if removed > 0 {
            self.clear_cache();
        }
        removed
    }

    /// Lists all currently mounted archives.
    pub fn mounts(&self) -> Vec<MountInfo> {
        self.mounts
            .iter()
            .map(|m| MountInfo {
                mount_prefix: m.mount_prefix.clone(),
                info_path: m.info_path.clone(),
                entry_count: m.source.index().len(),
                priority: m.priority,
            })
            .collect()
    }

    /// Checks whether a virtual path exists in any mounted archive or loose data directory.
    pub fn exists(&self, virtual_path: &str) -> bool {
        let norm = normalize_rel_path(virtual_path);
        if self.resolve_in_mounts(&norm).is_some() {
            return true;
        }
        self.provider.exists_raw_file(&norm)
    }

    /// Checks whether a loose file exists directly under the data root (bypassing mounted archives).
    pub fn exists_raw(&self, rel_path: &str) -> bool {
        self.provider.exists_raw_file(&normalize_rel_path(rel_path))
    }

    /// Opens a loose (unarchived) file relative to the data root as a seekable stream
    /// (for example `movie/*.webm`), returning `Ok(None)` if absent.
    ///
    /// # Errors
    /// Returns an error on unexpected I/O failure.
    pub fn open_raw_stream(&self, rel_path: &str) -> Result<Option<Box<dyn ReadSeek>>> {
        self.provider.open_raw_stream(&normalize_rel_path(rel_path))
    }

    /// Returns the local filesystem archive data root directory if backed by [`FsArchiveProvider`].
    #[cfg(not(target_arch = "wasm32"))]
    #[inline]
    pub fn archive_root(&self) -> Option<&std::path::Path> {
        self.provider.archive_root()
    }

    /// Returns the stored size of a virtual file if known.
    pub fn file_size(&self, virtual_path: &str) -> Option<u64> {
        let norm = normalize_rel_path(virtual_path);
        if let Some((mount_idx, entry_name)) = self.resolve_in_mounts(&norm) {
            if let Ok(Some(info)) = self.mounts[mount_idx].source.index().get(&entry_name) {
                return Some(info.size);
            }
        }
        self.provider.raw_file_size(&norm)
    }

    /// Reads a virtual file into a shared immutable [`Arc<[u8]>`], using the bounded cache.
    ///
    /// # Errors
    /// Returns [`HostError::FileNotFound`] if the file does not exist in any mounted archive or
    /// loose data directory.
    pub fn read_file(&mut self, virtual_path: &str) -> Result<Arc<[u8]>> {
        let norm = normalize_rel_path(virtual_path);
        if let Some(cached) = self.cache.get(&norm) {
            return Ok(Arc::clone(cached));
        }

        if let Some((mount_idx, entry_name)) = self.resolve_in_mounts(&norm) {
            self.read_scratch.clear();
            self.mounts[mount_idx]
                .source
                .read_entry_into(&entry_name, &mut self.read_scratch)?;
            let arc: Arc<[u8]> = Arc::from(self.read_scratch.as_slice());
            self.insert_cache(norm, Arc::clone(&arc));
            return Ok(arc);
        }

        if let Some(raw) = self.provider.read_raw_file(&norm)? {
            self.insert_cache(norm, Arc::clone(&raw));
            return Ok(raw);
        }

        Err(HostError::FileNotFound(virtual_path.to_owned()))
    }

    /// Lists entry names matching an optional prefix inside mounted archives.
    pub fn list_entries(&self, folder_prefix: &str) -> Vec<String> {
        let norm = normalize_mount_prefix(folder_prefix);
        let mut out = Vec::new();
        for mount in &self.mounts {
            if !norm.is_empty()
                && !mount.mount_prefix.starts_with(&norm)
                && !norm.starts_with(&mount.mount_prefix)
            {
                continue;
            }
            let _ = mount.source.index().for_each_entry(|name, _| {
                let full = format!("{}{}", mount.mount_prefix, name);
                if norm.is_empty() || full.starts_with(&norm) {
                    out.push(full);
                }
                Ok(())
            });
        }
        out
    }

    fn resolve_in_mounts(&self, norm_path: &str) -> Option<(usize, String)> {
        for (idx, mount) in self.mounts.iter().enumerate() {
            let Some(rel) = strip_mount_prefix(norm_path, &mount.mount_prefix) else {
                continue;
            };
            if let Some(entry_name) = lookup_entry_in_index(mount, rel) {
                return Some((idx, entry_name));
            }
        }
        None
    }

    fn insert_cache(&mut self, key: String, data: Arc<[u8]>) {
        if self.cache_limit == 0 || data.len() > self.cache_limit {
            return;
        }
        if let Some(prev) = self.cache.insert(key.clone(), Arc::clone(&data)) {
            self.cache_bytes = self.cache_bytes.saturating_sub(prev.len());
        }
        self.cache_bytes = self.cache_bytes.saturating_add(data.len());
        self.cache_order.push_back(key);
        self.evict_to_budget();
    }

    fn evict_to_budget(&mut self) {
        while self.cache_bytes > self.cache_limit {
            let Some(oldest) = self.cache_order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.cache.remove(&oldest) {
                self.cache_bytes = self.cache_bytes.saturating_sub(evicted.len());
            }
        }
    }
}

fn lookup_entry_in_index(mount: &MountedArchive, rel: &str) -> Option<String> {
    let index = mount.source.index();
    // 1. Exact match
    if matches!(index.get(rel), Ok(Some(_))) {
        return Some(rel.to_owned());
    }
    // 2. Strip known archive suffix stems (e.g. `.nut`, `.psb`, `.scn`, `.ks`, `.pimg`, `.m`)
    for ext in &mount.stripped_exts {
        if let Some(stripped) = strip_suffix_ascii_icase(rel, ext) {
            if matches!(index.get(stripped), Ok(Some(_))) {
                return Some(stripped.to_owned());
            }
        }
    }
    // 3. Common M2 extension fallbacks (.psb, .nut, .scn, .ks, .pimg, .m, .txt)
    for ext in [
        ".psb.m", ".nut.m", ".scn.m", ".ks.m", ".psb", ".nut", ".scn", ".ks", ".pimg", ".m",
    ] {
        if let Some(stripped) = strip_suffix_ascii_icase(rel, ext) {
            if matches!(index.get(stripped), Ok(Some(_))) {
                return Some(stripped.to_owned());
            }
        }
    }
    // 4. Try appending `.m` (e.g. `config/license.txt` -> `license.txt.m`)
    let with_m = format!("{rel}.m");
    if matches!(index.get(&with_m), Ok(Some(_))) {
        return Some(with_m);
    }
    // 5. Lowercase fallback for exact / stripped
    let lower = rel.to_ascii_lowercase();
    if lower != rel {
        if matches!(index.get(&lower), Ok(Some(_))) {
            return Some(lower);
        }
        for ext in &mount.stripped_exts {
            if let Some(stripped) = lower.strip_suffix(&ext.to_ascii_lowercase()) {
                if matches!(index.get(stripped), Ok(Some(_))) {
                    return Some(stripped.to_owned());
                }
            }
        }
    }
    None
}

fn strip_suffix_ascii_icase<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    if s.len() < suffix.len() {
        return None;
    }
    let split = s.len() - suffix.len();
    if !s.is_char_boundary(split) {
        return None;
    }
    if s[split..].eq_ignore_ascii_case(suffix) {
        Some(&s[..split])
    } else {
        None
    }
}

fn strip_mount_prefix<'a>(norm_path: &'a str, mount_prefix: &str) -> Option<&'a str> {
    if mount_prefix.is_empty() {
        return Some(norm_path);
    }
    if norm_path.len() < mount_prefix.len() {
        return None;
    }
    if !norm_path.is_char_boundary(mount_prefix.len()) {
        return None;
    }
    if norm_path[..mount_prefix.len()].eq_ignore_ascii_case(mount_prefix) {
        Some(&norm_path[mount_prefix.len()..])
    } else {
        None
    }
}

/// Normalizes a virtual or relative path: replaces `\` with `/`, collapses leading `./` or `/`.
pub fn normalize_rel_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    let mut prev_slash = false;
    for ch in path.chars() {
        let c = if ch == '\\' { '/' } else { ch };
        if c == '/' {
            if !out.is_empty() && !prev_slash {
                out.push('/');
            }
            prev_slash = true;
        } else {
            out.push(c);
            prev_slash = false;
        }
    }
    if let Some(stripped) = out.strip_prefix("./") {
        return stripped.to_owned();
    }
    out
}

/// Normalizes a mount prefix to either `""` (root) or `"prefix/"`.
pub fn normalize_mount_prefix(mount_path: &str) -> String {
    let mut norm = normalize_rel_path(mount_path);
    while norm.ends_with('/') {
        norm.pop();
    }
    if norm.is_empty() || norm == "." {
        String::new()
    } else {
        norm.push('/');
        norm
    }
}
