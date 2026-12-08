//! Persistent content-addressed LRU disk cache + bounded RAM cache for streamed pack data.
//!
//! Layout under `<cache_root>` (typically `<cacheDir>/sgre-pack/`):
//! - `manifest.json`: last fetched manifest for offline fallback.
//! - `archives/<sanitized_archive>/<sha256>/info.bin`: `*_info.psb.m` index.
//! - `archives/<sanitized_archive>/<sha256>/r_<offset>_<len>.bin`: cached HTTP Range slice.
//!
//! When `manifest.json` updates an archive's `sha256`, [`PackCache::reconcile_manifest`] removes
//! stale `<old_sha256>` directories immediately while preserving unchanged archives. Range blocks
//! are bounded by a configurable disk LRU budget (default 512 MiB) and a small RAM LRU cache
//! (default 16 MiB).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use crate::manifest::{MANIFEST_FILENAME, PackManifest};

/// Default disk cache budget (512 MiB) for streamed archive ranges on mobile devices.
pub const DEFAULT_DISK_CACHE_BYTES: u64 = 512 * 1024 * 1024;
/// Default in-memory range cache budget (16 MiB) for hot archive blocks.
pub const DEFAULT_RAM_CACHE_BYTES: usize = 16 * 1024 * 1024;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Cache key identifying an immutable byte range inside a specific archive revision.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RangeCacheKey {
    pub archive: String,
    pub sha256: String,
    pub offset: u64,
    pub len: usize,
}

struct DiskEntry {
    path: PathBuf,
    size: u64,
    last_used: u64,
}

struct RamEntry {
    data: Arc<[u8]>,
    last_used: u64,
}

/// Persistent LRU disk cache + bounded RAM cache for streamed M2LIB archives.
pub struct PackCache {
    root: PathBuf,
    max_disk_bytes: u64,
    max_ram_bytes: usize,
    tick: u64,
    disk_bytes: u64,
    disk_entries: HashMap<PathBuf, DiskEntry>,
    ram_bytes: usize,
    ram_entries: HashMap<RangeCacheKey, RamEntry>,
}

impl PackCache {
    /// Opens (or initializes) a [`PackCache`] at `root`, scanning any existing cached range files
    /// so LRU eviction respects pre-existing disk usage immediately.
    pub fn open(root: impl AsRef<Path>, max_disk_bytes: u64, max_ram_bytes: usize) -> Self {
        let root = root.as_ref().to_path_buf();
        let mut cache = Self {
            root,
            max_disk_bytes,
            max_ram_bytes,
            tick: 1,
            disk_bytes: 0,
            disk_entries: HashMap::new(),
            ram_bytes: 0,
            ram_entries: HashMap::new(),
        };
        cache.scan_existing_disk_entries();
        cache.evict_disk_to_budget();
        cache
    }

    /// Returns the cache root directory.
    #[inline]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Returns the current tracked disk cache size in bytes (range blocks).
    #[inline]
    pub const fn disk_bytes(&self) -> u64 {
        self.disk_bytes
    }

    /// Returns the current RAM cache size in bytes.
    #[inline]
    pub const fn ram_bytes(&self) -> usize {
        self.ram_bytes
    }

    /// Reads the last cached `manifest.json` text for offline fallback.
    pub fn read_manifest(&self) -> Option<String> {
        fs::read_to_string(self.root.join(MANIFEST_FILENAME)).ok()
    }

    /// Atomically persists the latest `manifest.json` text.
    pub fn write_manifest(&self, json: &str) {
        let dest = self.root.join(MANIFEST_FILENAME);
        if let Err(err) = write_atomic(&dest, json.as_bytes(), true) {
            tracing::warn!(%err, path = %dest.display(), "failed to persist manifest.json");
        }
    }

    /// Invalidates cached archive directories whose `sha256` no longer matches `manifest`.
    ///
    /// Returns the number of stale archive revision directories removed.
    pub fn reconcile_manifest(&mut self, manifest: &PackManifest) -> usize {
        let archives_dir = self.root.join("archives");
        let Ok(archive_dirs) = fs::read_dir(&archives_dir) else {
            return 0;
        };

        // Map sanitized archive directory name -> expected sha256.
        let mut expected: HashMap<String, &str> = HashMap::with_capacity(manifest.archives.len());
        for (name, entry) in &manifest.archives {
            expected.insert(sanitize_segment(name), entry.sha256.as_str());
        }

        let mut purged_dirs = 0usize;
        let mut removed_prefixes: Vec<PathBuf> = Vec::new();

        for entry in archive_dirs.flatten() {
            let arc_path = entry.path();
            if !arc_path.is_dir() {
                continue;
            }
            let Some(arc_name) = arc_path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let wanted_sha = expected.get(arc_name).copied();

            let Ok(rev_dirs) = fs::read_dir(&arc_path) else {
                continue;
            };
            for rev in rev_dirs.flatten() {
                let rev_path = rev.path();
                let rev_name = rev_path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let keep = wanted_sha.is_some_and(|sha| sanitize_segment(sha) == rev_name);
                if !keep {
                    if let Err(err) = fs::remove_dir_all(&rev_path) {
                        tracing::warn!(
                            %err,
                            path = %rev_path.display(),
                            "failed to remove stale archive cache revision"
                        );
                    } else {
                        purged_dirs += 1;
                        removed_prefixes.push(rev_path);
                    }
                }
            }
        }

        if !removed_prefixes.is_empty() {
            // Drop evicted disk index entries and stale RAM entries.
            self.disk_entries.retain(|path, entry| {
                let removed = removed_prefixes.iter().any(|pref| path.starts_with(pref));
                if removed {
                    self.disk_bytes = self.disk_bytes.saturating_sub(entry.size);
                }
                !removed
            });
            let valid_shas: HashSet<(&str, &str)> = manifest
                .archives
                .iter()
                .map(|(k, v)| (k.as_str(), v.sha256.as_str()))
                .collect();
            self.ram_entries.retain(|key, entry| {
                let keep = valid_shas.contains(&(key.archive.as_str(), key.sha256.as_str()));
                if !keep {
                    self.ram_bytes = self.ram_bytes.saturating_sub(entry.data.len());
                }
                keep
            });
        }

        purged_dirs
    }

    /// Reads a cached `*_info.psb.m` buffer if present and matching `expected_size` (when non-zero).
    pub fn get_info(&self, archive: &str, sha256: &str, expected_size: u64) -> Option<Vec<u8>> {
        let path = self.info_path(archive, sha256);
        let bytes = fs::read(&path).ok()?;
        if expected_size > 0 && bytes.len() as u64 != expected_size {
            tracing::warn!(
                path = %path.display(),
                got = bytes.len(),
                expected = expected_size,
                "ignoring cached archive info with unexpected size"
            );
            return None;
        }
        Some(bytes)
    }

    /// Persists a `*_info.psb.m` buffer atomically under `(archive, sha256)`.
    pub fn put_info(&self, archive: &str, sha256: &str, bytes: &[u8]) {
        let path = self.info_path(archive, sha256);
        if let Err(err) = write_atomic(&path, bytes, false) {
            tracing::warn!(%err, path = %path.display(), "failed to cache archive info");
        }
    }

    /// Looks up a cached archive range in RAM first, then on disk, updating LRU timestamps on hit.
    pub fn get_range(&mut self, key: &RangeCacheKey) -> Option<Arc<[u8]>> {
        let now = self.next_tick();
        if let Some(ram) = self.ram_entries.get_mut(key) {
            ram.last_used = now;
            return Some(Arc::clone(&ram.data));
        }

        let path = self.range_path(key);
        let bytes = fs::read(&path).ok()?;
        if bytes.len() != key.len {
            tracing::warn!(
                path = %path.display(),
                got = bytes.len(),
                expected = key.len,
                "ignoring truncated cached range file"
            );
            let _ = fs::remove_file(&path);
            if let Some(old) = self.disk_entries.remove(&path) {
                self.disk_bytes = self.disk_bytes.saturating_sub(old.size);
            }
            return None;
        }

        let size = bytes.len() as u64;
        if let Some(entry) = self.disk_entries.get_mut(&path) {
            entry.last_used = now;
        } else {
            self.disk_bytes = self.disk_bytes.saturating_add(size);
            self.disk_entries.insert(
                path,
                DiskEntry {
                    path: self.range_path(key),
                    size,
                    last_used: now,
                },
            );
        }

        let arc: Arc<[u8]> = Arc::from(bytes.into_boxed_slice());
        self.insert_ram(key.clone(), Arc::clone(&arc), now);
        Some(arc)
    }

    /// Inserts a fetched archive range into both RAM and persistent LRU disk cache.
    pub fn put_range(&mut self, key: RangeCacheKey, data: Arc<[u8]>) {
        let now = self.next_tick();
        let size = data.len() as u64;

        if self.max_disk_bytes > 0 && size <= self.max_disk_bytes {
            let path = self.range_path(&key);
            if let Err(err) = write_atomic(&path, &data, false) {
                tracing::warn!(%err, path = %path.display(), "failed to write range cache entry");
            } else {
                if let Some(prev) = self.disk_entries.insert(
                    path.clone(),
                    DiskEntry {
                        path,
                        size,
                        last_used: now,
                    },
                ) {
                    self.disk_bytes = self.disk_bytes.saturating_sub(prev.size);
                }
                self.disk_bytes = self.disk_bytes.saturating_add(size);
                self.evict_disk_to_budget();
            }
        }

        self.insert_ram(key, data, now);
    }

    fn insert_ram(&mut self, key: RangeCacheKey, data: Arc<[u8]>, now: u64) {
        if self.max_ram_bytes == 0 || data.len() > self.max_ram_bytes {
            return;
        }
        if let Some(prev) = self.ram_entries.insert(
            key,
            RamEntry {
                data,
                last_used: now,
            },
        ) {
            self.ram_bytes = self.ram_bytes.saturating_sub(prev.data.len());
        }
        self.ram_bytes = self
            .ram_entries
            .values()
            .map(|e| e.data.len())
            .sum::<usize>();
        self.evict_ram_to_budget();
    }

    fn evict_ram_to_budget(&mut self) {
        while self.ram_bytes > self.max_ram_bytes {
            let oldest = self
                .ram_entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone());
            let Some(key) = oldest else {
                break;
            };
            if let Some(evicted) = self.ram_entries.remove(&key) {
                self.ram_bytes = self.ram_bytes.saturating_sub(evicted.data.len());
            }
        }
    }

    fn evict_disk_to_budget(&mut self) {
        while self.disk_bytes > self.max_disk_bytes {
            let oldest = self
                .disk_entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone());
            let Some(path) = oldest else {
                break;
            };
            if let Some(evicted) = self.disk_entries.remove(&path) {
                self.disk_bytes = self.disk_bytes.saturating_sub(evicted.size);
                let _ = fs::remove_file(&evicted.path);
            }
        }
    }

    fn scan_existing_disk_entries(&mut self) {
        let archives_dir = self.root.join("archives");
        let Ok(archive_dirs) = fs::read_dir(archives_dir) else {
            return;
        };
        let mut found: Vec<(PathBuf, u64, u64)> = Vec::new();
        for arc in archive_dirs.flatten() {
            let Ok(revs) = fs::read_dir(arc.path()) else {
                continue;
            };
            for rev in revs.flatten() {
                let Ok(files) = fs::read_dir(rev.path()) else {
                    continue;
                };
                for file in files.flatten() {
                    let path = file.path();
                    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if !name.starts_with("r_") || !name.ends_with(".bin") {
                        continue;
                    }
                    let Ok(meta) = file.metadata() else {
                        continue;
                    };
                    if !meta.is_file() {
                        continue;
                    }
                    let mtime_ms = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map_or(0, |d| d.as_millis() as u64);
                    found.push((path, meta.len(), mtime_ms));
                }
            }
        }
        // Preserve relative recency from file mtimes on startup.
        found.sort_by_key(|(_, _, mtime)| *mtime);
        for (path, size, _) in found {
            let seq = self.next_tick();
            self.disk_bytes = self.disk_bytes.saturating_add(size);
            self.disk_entries.insert(
                path.clone(),
                DiskEntry {
                    path,
                    size,
                    last_used: seq,
                },
            );
        }
    }

    fn info_path(&self, archive: &str, sha256: &str) -> PathBuf {
        self.root
            .join("archives")
            .join(sanitize_segment(archive))
            .join(sanitize_segment(sha256))
            .join("info.bin")
    }

    fn range_path(&self, key: &RangeCacheKey) -> PathBuf {
        self.root
            .join("archives")
            .join(sanitize_segment(&key.archive))
            .join(sanitize_segment(&key.sha256))
            .join(format!("r_{}_{}.bin", key.offset, key.len))
    }

    #[inline]
    fn next_tick(&mut self) -> u64 {
        let t = self.tick;
        self.tick = self.tick.saturating_add(1);
        t
    }
}

fn sanitize_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().max(1));
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("default");
    }
    out
}

fn write_atomic(dest: &Path, bytes: &[u8], replace_existing: bool) -> std::io::Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let name = dest.file_name().and_then(|s| s.to_str()).unwrap_or("entry");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dest.with_file_name(format!(".{name}.{seq}.tmp"));
    let write_res = (|| -> std::io::Result<()> {
        let mut file = File::create(&tmp)?;
        file.write_all(bytes)?;
        file.flush()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, dest) {
        if dest.is_file() {
            if replace_existing {
                let _ = fs::remove_file(dest);
                if fs::rename(&tmp, dest).is_ok() {
                    return Ok(());
                }
            } else {
                let _ = fs::remove_file(&tmp);
                return Ok(());
            }
        }
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::manifest::ArchiveManifestEntry;

    fn temp_dir(label: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sgre-android-cache-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn disk_and_ram_lru_evict_oldest_entries() {
        let dir = temp_dir("lru");
        // Disk budget = 20 bytes, RAM budget = 10 bytes.
        let mut cache = PackCache::open(&dir, 20, 10);

        let k1 = RangeCacheKey {
            archive: "image".into(),
            sha256: "aaa".into(),
            offset: 0,
            len: 8,
        };
        let k2 = RangeCacheKey {
            archive: "image".into(),
            sha256: "aaa".into(),
            offset: 8,
            len: 8,
        };
        let k3 = RangeCacheKey {
            archive: "image".into(),
            sha256: "aaa".into(),
            offset: 16,
            len: 8,
        };

        cache.put_range(k1.clone(), Arc::from(&[1u8; 8][..]));
        cache.put_range(k2.clone(), Arc::from(&[2u8; 8][..]));
        // Touch k1 so k2 becomes least-recently used on disk.
        assert_eq!(cache.get_range(&k1).unwrap().as_ref(), &[1u8; 8]);
        assert!(cache.ram_bytes() <= 10);

        // Inserting k3 (8 bytes -> 24 > 20) must evict k2 from disk while keeping k1 and k3.
        cache.put_range(k3.clone(), Arc::from(&[3u8; 8][..]));
        assert_eq!(cache.disk_bytes(), 16);
        assert!(cache.get_range(&k1).is_some());
        assert!(cache.get_range(&k3).is_some());
        assert!(cache.get_range(&k2).is_none());

        // Reopening cache from disk preserves k1 and k3.
        let mut reopened = PackCache::open(&dir, 20, 10);
        assert_eq!(reopened.disk_bytes(), 16);
        assert_eq!(reopened.get_range(&k1).unwrap().as_ref(), &[1u8; 8]);
        assert_eq!(reopened.get_range(&k3).unwrap().as_ref(), &[3u8; 8]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reconcile_manifest_invalidates_changed_archive_and_keeps_unchanged() {
        let dir = temp_dir("reconcile");
        let mut cache = PackCache::open(&dir, 1024, 1024);

        let k_script = RangeCacheKey {
            archive: "script".into(),
            sha256: "old_script".into(),
            offset: 0,
            len: 4,
        };
        let k_image = RangeCacheKey {
            archive: "image".into(),
            sha256: "same_image".into(),
            offset: 0,
            len: 4,
        };
        cache.put_range(k_script.clone(), Arc::from(&b"old!"[..]));
        cache.put_range(k_image.clone(), Arc::from(&b"img!"[..]));
        cache.put_info("script", "old_script", b"old_info");

        let mut archives = BTreeMap::new();
        archives.insert(
            "script".into(),
            ArchiveManifestEntry {
                info: "script_info.psb.m".into(),
                body: "script_body.bin".into(),
                info_size: 10,
                body_size: 100,
                sha256: "new_script".into(),
            },
        );
        archives.insert(
            "image".into(),
            ArchiveManifestEntry {
                info: "image_info.psb.m".into(),
                body: "image_body.bin".into(),
                info_size: 10,
                body_size: 100,
                sha256: "same_image".into(),
            },
        );
        let manifest = PackManifest {
            version: "v2".into(),
            seed: "seed".into(),
            archives,
            movies: BTreeMap::new(),
        };

        let purged = cache.reconcile_manifest(&manifest);
        assert_eq!(purged, 1);
        assert!(cache.get_range(&k_script).is_none());
        assert!(cache.get_info("script", "old_script", 0).is_none());
        assert_eq!(cache.get_range(&k_image).unwrap().as_ref(), b"img!");

        let _ = fs::remove_dir_all(&dir);
    }
}
