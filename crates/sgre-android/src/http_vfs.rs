//! Pure-Rust HTTP 206 Range streaming [`m2_host::ArchiveProvider`] + sliding-window HTTP Range
//! reader for Android WebM playback (`ureq` 3 + `rustls` + `webpki-roots`, zero OpenSSL).
//!
//! Never downloads multi-gigabyte `*_body.bin` archives wholesale: each archive entry fetch issues
//! a single `Range: bytes=<offset>-<end>` request against `<pack_url>/<body>?v=<sha256>`, backed
//! by [`PackCache`] (bounded RAM + persistent LRU disk cache with automatic per-archive `sha256`
//! invalidation).

use std::collections::HashSet;
use std::io::Read as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail, ensure};
use m2_archive::{ArchiveIndex, MAGIC_MDF, MAGIC_MZS, MzsDecoder};
use m2_host::{ArchiveProvider, HostError, MountedArchiveSource, Result as HostResult};
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

use crate::cache::{DEFAULT_DISK_CACHE_BYTES, DEFAULT_RAM_CACHE_BYTES, PackCache, RangeCacheKey};
use crate::manifest::{
    ApkVersionInfo, MANIFEST_FILENAME, PackManifest, normalize_base_url, version_json_url,
    versioned_url,
};

/// Upper bound on `manifest.json` or `*_info.psb.m` download size (32 MiB).
const MAX_META_BYTES: u64 = 32 * 1024 * 1024;
/// Upper bound on a single archive entry Range download (256 MiB).
const MAX_ENTRY_BYTES: usize = 256 * 1024 * 1024;
/// Archive size threshold (256 MiB) above which a lightweight `HEAD` request is sent once
/// before the first `Range` request so cold CDN edge PoPs populate object metadata and serve
/// `206 Partial Content` immediately instead of bypassing to a full `200 OK`.
const CDN_WARMUP_THRESHOLD_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum archive size (16 MiB) for which a full-object `200 OK` on `offset == 0` may ever be
/// accepted as a fallback. Larger archives strictly require `206 Partial Content`.
const MAX_FULL_200_ARCHIVE_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum allowed `Content-Length` slack (64 KiB) above requested `len` before rejecting `200 OK`.
const MAX_200_CONTENT_LEN_SLACK: u64 = 65_536;
/// Retry backoff schedule (ms) for transient mobile network errors / 5xx responses.
const RANGE_RETRY_BACKOFFS_MS: [Option<u64>; 3] = [Some(100), Some(300), None];
/// Header prefix cached in RAM for WebM streaming (256 KiB covers EBML + Tracks + early clusters).
const STREAM_HEADER_CACHE_BYTES: usize = 256 * 1024;
/// Tail suffix cached in RAM for WebM streaming (64 KiB covers Matroska `Cues` / `SeekHead` at EOF).
const STREAM_TAIL_CACHE_BYTES: usize = 64 * 1024;
/// Fixed circular read-ahead ring buffer capacity (4 MiB) kept ahead of `AMediaExtractor`.
const STREAM_RING_CAPACITY_BYTES: usize = 4 * 1024 * 1024;
/// Chunk size (1 MiB) fetched per HTTP 206 Range request by the background read-ahead thread.
const STREAM_READAHEAD_CHUNK_BYTES: usize = 1024 * 1024;
/// Look-behind retention (64 KiB) behind consumer cursor inside the ring buffer for small re-reads.
const STREAM_LOOKBEHIND_BYTES: u64 = 64 * 1024;
/// Chunk size when reading HTTP response bodies so cancellation is prompt.
const STREAM_READ_CHUNK_BYTES: usize = 32 * 1024;

/// Builds a shared `ureq::Agent` configured with `rustls` (`ring` + `webpki-roots`, no OpenSSL).
pub fn build_http_agent(recv_body_timeout: Duration) -> ureq::Agent {
    #[allow(
        deprecated,
        reason = "ring avoids aws-lc-sys CMake/NASM build requirements on Windows and Android"
    )]
    let _ = rustls::crypto::ring::default_provider().install_default();
    let tls = TlsConfig::builder()
        .provider(TlsProvider::Rustls)
        .root_certs(RootCerts::WebPki)
        .build();
    let config = ureq::Agent::config_builder()
        .tls_config(tls)
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_recv_body(Some(recv_body_timeout))
        .max_idle_connections_per_host(6)
        .build();
    ureq::Agent::new_with_config(config)
}

/// Resolved remote movie metadata from `/pack/manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteMovieSpec {
    pub url: String,
    pub size: u64,
    pub decrypted: bool,
    pub sha256: String,
}

/// Shared pack client state reused across mounted archives and movie streaming.
pub struct HttpPackClient {
    base_url: String,
    agent: ureq::Agent,
    manifest: PackManifest,
    cache: Mutex<PackCache>,
    // Tracks large-archive URLs already primed with a lightweight `HEAD` request so each
    // multi-hundred-MiB archive only pays one 0-byte warmup probe per session.
    warmed_urls: Mutex<HashSet<String>>,
}

impl HttpPackClient {
    /// Initializes an [`HttpPackClient`] against `pack_url` with persistent LRU disk caching in
    /// `cache_dir`.
    ///
    /// Fetches `<pack_url>/manifest.json` with `Cache-Control: no-cache`, reconciles cached
    /// archive hashes on disk (automatically invalidating updated archives), and falls back to
    /// the last cached `manifest.json` if offline.
    ///
    /// # Errors
    /// Returns an error if `pack_url` is not HTTP(S) or if neither the server nor the disk cache
    /// can supply a valid `manifest.json`.
    pub fn connect(
        pack_url: &str,
        cache_dir: PathBuf,
        max_disk_bytes: u64,
        max_ram_bytes: usize,
    ) -> Result<Arc<Self>> {
        let base_url = normalize_base_url(pack_url);
        ensure!(
            base_url.starts_with("http://") || base_url.starts_with("https://"),
            "pack URL must start with http:// or https://: {pack_url:?}"
        );
        let agent = build_http_agent(Duration::from_secs(90));
        let mut cache = PackCache::open(cache_dir, max_disk_bytes, max_ram_bytes);

        let manifest_url = format!("{base_url}{MANIFEST_FILENAME}");
        let manifest = match fetch_text(&agent, &manifest_url, true) {
            Ok(text) => {
                let parsed = PackManifest::parse(&text)
                    .with_context(|| format!("failed to parse {manifest_url}"))?;
                cache.write_manifest(&text);
                let purged = cache.reconcile_manifest(&parsed);
                tracing::info!(
                    version = %parsed.version,
                    archives = parsed.archives.len(),
                    movies = parsed.movies.len(),
                    purged_stale_archives = purged,
                    "remote pack manifest loaded"
                );
                parsed
            }
            Err(net_err) => {
                if let Some(cached) = cache.read_manifest()
                    && let Ok(parsed) = PackManifest::parse(&cached)
                {
                    tracing::warn!(
                        %net_err,
                        version = %parsed.version,
                        "offline fallback: using cached pack manifest"
                    );
                    parsed
                } else {
                    return Err(net_err).context("failed to fetch remote pack manifest");
                }
            }
        };

        Ok(Arc::new(Self {
            base_url,
            agent,
            manifest,
            cache: Mutex::new(cache),
            warmed_urls: Mutex::new(HashSet::new()),
        }))
    }

    /// Connects with default mobile cache budgets (512 MiB disk LRU, 16 MiB RAM LRU).
    ///
    /// # Errors
    /// Propagates connection or manifest parsing failures.
    pub fn connect_default(pack_url: &str, cache_dir: PathBuf) -> Result<Arc<Self>> {
        Self::connect(
            pack_url,
            cache_dir,
            DEFAULT_DISK_CACHE_BYTES,
            DEFAULT_RAM_CACHE_BYTES,
        )
    }

    /// Returns the parsed [`PackManifest`].
    #[inline]
    pub fn manifest(&self) -> &PackManifest {
        &self.manifest
    }

    /// Returns the archive decryption seed delivered by `manifest.json`.
    #[inline]
    pub fn seed(&self) -> &str {
        &self.manifest.seed
    }

    /// Returns the normalized base URL ending with `'/'`.
    #[inline]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Resolves a movie path (`"movie/sg_titlebg.webm"` or `"sg_titlebg.webm"`) to its cache-busted
    /// HTTP URL and metadata.
    pub fn resolve_movie(&self, rel_path: &str) -> Option<RemoteMovieSpec> {
        let entry = self.manifest.find_movie(rel_path)?;
        Some(RemoteMovieSpec {
            url: versioned_url(&self.base_url, &entry.path, &entry.sha256),
            size: entry.size,
            decrypted: entry.decrypted,
            sha256: entry.sha256.clone(),
        })
    }

    /// Fetches or reads from cache an archive's `*_info.psb.m` bytes.
    fn load_archive_info(
        &self,
        archive_key: &str,
        info_rel_path: &str,
        expected_size: u64,
        sha256: &str,
    ) -> HostResult<Vec<u8>> {
        {
            let guard = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(cached) = guard.get_info(archive_key, sha256, expected_size) {
                return Ok(cached);
            }
        }

        let url = versioned_url(&self.base_url, info_rel_path, sha256);
        let bytes = fetch_full(&self.agent, &url, MAX_META_BYTES)
            .map_err(|e| HostError::Io(std::io::Error::other(e.to_string())))?;
        if expected_size > 0 && bytes.len() as u64 != expected_size {
            return Err(HostError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!(
                    "{url}: received {} bytes, expected {expected_size}",
                    bytes.len()
                ),
            )));
        }

        {
            let guard = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            guard.put_info(archive_key, sha256, &bytes);
        }
        Ok(bytes)
    }

    /// Fetches or reads from LRU cache a single exact byte range `[offset..offset+len)` of an
    /// archive's `*_body.bin` using HTTP `206 Partial Content`.
    fn load_archive_range(
        &self,
        archive_key: &str,
        body_rel_path: &str,
        body_size: u64,
        sha256: &str,
        offset: u64,
        len: usize,
    ) -> HostResult<Arc<[u8]>> {
        if len == 0 {
            return Ok(Arc::from(&[][..]));
        }
        if len > MAX_ENTRY_BYTES {
            return Err(HostError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("archive range {len} exceeds maximum entry size"),
            )));
        }

        let cache_key = RangeCacheKey {
            archive: archive_key.to_owned(),
            sha256: sha256.to_owned(),
            offset,
            len,
        };
        {
            let mut guard = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(hit) = guard.get_range(&cache_key) {
                return Ok(hit);
            }
        }

        let url = versioned_url(&self.base_url, body_rel_path, sha256);
        if body_size >= CDN_WARMUP_THRESHOLD_BYTES {
            self.ensure_cdn_warmed(&url);
        }
        let mut buf = Vec::with_capacity(len);
        fetch_range_with_retry(&self.agent, &url, offset, len, body_size, &mut buf, None)
            .map_err(|e| HostError::Io(std::io::Error::other(e.to_string())))?;
        if buf.len() != len {
            return Err(HostError::Io(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!("{url}: range {offset}+{len} returned {} bytes", buf.len()),
            )));
        }

        let arc: Arc<[u8]> = Arc::from(buf.into_boxed_slice());
        {
            let mut guard = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            guard.put_range(cache_key, Arc::clone(&arc));
        }
        Ok(arc)
    }

    /// Sends a single lightweight `HEAD` probe (0 body bytes) before the first `Range` request on
    /// large archives (`>= 256 MiB`) so cold CDN PoPs answer with `206 Partial Content` on the
    /// first range read instead of returning `200 OK` (`BYPASS`).
    fn ensure_cdn_warmed(&self, url: &str) {
        {
            let guard = self.warmed_urls.lock().unwrap_or_else(|p| p.into_inner());
            if guard.contains(url) {
                return;
            }
        }
        match send_head_probe(&self.agent, url) {
            Ok(status) => {
                tracing::debug!(%url, status, "primed large archive URL with HEAD before Range");
                let mut guard = self.warmed_urls.lock().unwrap_or_else(|p| p.into_inner());
                guard.insert(url.to_owned());
            }
            Err(err) => {
                tracing::warn!(%url, %err, "HEAD warmup probe failed; continuing to Range request");
            }
        }
    }
}

/// [`m2_host::ArchiveProvider`] backed by HTTP 206 Range requests and [`PackCache`].
pub struct HttpRangeArchiveProvider {
    client: Arc<HttpPackClient>,
}

impl HttpRangeArchiveProvider {
    /// Wraps a connected [`HttpPackClient`] as an [`ArchiveProvider`].
    pub fn new(client: Arc<HttpPackClient>) -> Self {
        Self { client }
    }

    /// Returns a shared handle to the underlying [`HttpPackClient`].
    pub fn client(&self) -> &Arc<HttpPackClient> {
        &self.client
    }
}

impl ArchiveProvider for HttpRangeArchiveProvider {
    fn open_archive(
        &self,
        info_path: &str,
        body_path: &str,
        seed: &str,
    ) -> HostResult<Box<dyn MountedArchiveSource>> {
        let Some((archive_key, entry)) = self.client.manifest.find_archive(info_path, body_path)
        else {
            return Err(HostError::FileNotFound(info_path.to_owned()));
        };

        let info_bytes = self.client.load_archive_info(
            archive_key,
            &entry.info,
            entry.info_size,
            &entry.sha256,
        )?;
        let info_filename = entry.info.rsplit('/').next().unwrap_or(&entry.info);
        let index = ArchiveIndex::parse(&info_bytes, seed, info_filename)?;

        Ok(Box::new(HttpRangeArchiveSource {
            client: Arc::clone(&self.client),
            archive_key: archive_key.to_owned(),
            body_rel_path: entry.body.clone(),
            body_size: entry.body_size,
            sha256: entry.sha256.clone(),
            seed: seed.to_owned(),
            index,
            decoder: MzsDecoder::new(),
            name_scratch: String::new(),
        }))
    }

    fn read_raw_file(&self, rel_path: &str) -> HostResult<Option<Arc<[u8]>>> {
        // Loose movies are streamed directly via MediaNDK/HttpRangeStream, never loaded whole
        // into RAM through `read_raw_file`.
        if self.client.manifest.find_movie(rel_path).is_some() {
            return Ok(None);
        }
        Ok(None)
    }

    fn exists_raw_file(&self, rel_path: &str) -> bool {
        self.client.manifest.find_movie(rel_path).is_some()
    }

    fn raw_file_size(&self, rel_path: &str) -> Option<u64> {
        self.client.manifest.find_movie(rel_path).map(|m| m.size)
    }
}

/// Single mounted M2LIB archive backed by HTTP 206 Range + [`PackCache`].
struct HttpRangeArchiveSource {
    client: Arc<HttpPackClient>,
    archive_key: String,
    body_rel_path: String,
    body_size: u64,
    sha256: String,
    seed: String,
    index: ArchiveIndex,
    decoder: MzsDecoder,
    name_scratch: String,
}

impl MountedArchiveSource for HttpRangeArchiveSource {
    #[inline]
    fn index(&self) -> &ArchiveIndex {
        &self.index
    }

    fn read_entry_into(&mut self, entry_name: &str, out: &mut Vec<u8>) -> HostResult<()> {
        let entry = self
            .index
            .get(entry_name)?
            .ok_or_else(|| m2_archive::Error::EntryNotFound(entry_name.to_owned()))?;
        let size = usize::try_from(entry.size)
            .map_err(|_| m2_archive::Error::InvalidArchiveIndex("entry size exceeds usize"))?;
        out.clear();
        if size == 0 {
            return Ok(());
        }

        // Fetch exact stored slice in a single HTTP 206 Range request (or cache hit).
        let raw = self.client.load_archive_range(
            &self.archive_key,
            &self.body_rel_path,
            self.body_size,
            &self.sha256,
            entry.offset,
            size,
        )?;

        if raw.len() >= 4 && (raw[..4] == MAGIC_MZS || raw[..4] == MAGIC_MDF) {
            self.index
                .decrypt_name_into(entry_name, &mut self.name_scratch);
            self.decoder
                .decompress(&raw, &self.seed, &self.name_scratch, out)?;
        } else {
            out.extend_from_slice(&raw);
        }
        Ok(())
    }
}

/// Non-blocking background check against `<site_root>/version.json`.
///
/// Logs if a newer APK version is published; never blocks startup or surfaces fatal errors.
pub fn spawn_apk_update_check(pack_url: &str, current_version_code: u32) {
    let Some(url) = version_json_url(pack_url) else {
        return;
    };
    let _ = std::thread::Builder::new()
        .name("apk-update-check".into())
        .spawn(move || {
            let agent = build_http_agent(Duration::from_secs(10));
            match fetch_text(&agent, &url, true) {
                Ok(text) => match serde_json::from_str::<ApkVersionInfo>(&text) {
                    Ok(info) => {
                        if info.version_code > current_version_code {
                            tracing::info!(
                                current = current_version_code,
                                latest = info.version_code,
                                version = %info.version,
                                apk_url = info.apk_url.as_deref().unwrap_or(""),
                                "newer SGRE Android APK available"
                            );
                        } else {
                            tracing::debug!(
                                current = current_version_code,
                                latest = info.version_code,
                                "SGRE Android APK is up to date"
                            );
                        }
                    }
                    Err(err) => {
                        tracing::debug!(%err, %url, "ignoring unparseable version.json");
                    }
                },
                Err(err) => {
                    tracing::debug!(%err, %url, "APK update check skipped");
                }
            }
        });
}

// ============================================================================
// Thread-safe async read-ahead HTTP Range reader (backs Android AMediaDataSource)
// ============================================================================

struct RingState {
    /// Fixed circular buffer allocated once (`STREAM_RING_CAPACITY_BYTES`).
    buf: Vec<u8>,
    /// Absolute file offset of the oldest valid byte in `buf`.
    base_offset: u64,
    /// Number of valid contiguous bytes buffered starting at `base_offset` (`0..=buf.len()`).
    len: usize,
    /// Furthest file offset consumed by `read_at` in the current sequential run.
    consumer_offset: u64,
    /// Pending seek target when `read_at` jumps outside `[base_offset, base_offset + len)`.
    seek_request: Option<u64>,
    /// Monotonic generation incremented on every seek to discard stale in-flight fetches.
    seek_gen: u64,
    /// True once the background fetcher reached `total_size` for the current position.
    eof: bool,
    /// Fatal error encountered by the background fetcher after retries.
    fatal_err: Option<String>,
    /// True once `close()` or `Drop` has been requested.
    closed: bool,
}

impl RingState {
    fn new(capacity: usize, initial_offset: u64) -> Self {
        Self {
            // Allocated once for the lifetime of the stream; reused as a circular ring buffer.
            buf: vec![0u8; capacity],
            base_offset: initial_offset,
            len: 0,
            consumer_offset: initial_offset,
            seek_request: None,
            seek_gen: 0,
            eof: false,
            fatal_err: None,
            closed: false,
        }
    }

    #[inline]
    fn end_offset(&self) -> u64 {
        self.base_offset.saturating_add(self.len as u64)
    }

    fn read_from_ring(&self, file_offset: u64, dst: &mut [u8]) -> usize {
        let end = self.end_offset();
        if file_offset < self.base_offset || file_offset >= end || dst.is_empty() {
            return 0;
        }
        let avail = (end - file_offset) as usize;
        let n = dst.len().min(avail);
        let cap = self.buf.len();
        let pos = (file_offset as usize) % cap;
        let first = (cap - pos).min(n);
        dst[..first].copy_from_slice(&self.buf[pos..pos + first]);
        if first < n {
            dst[first..n].copy_from_slice(&self.buf[..n - first]);
        }
        n
    }

    fn append_to_ring(&mut self, file_offset: u64, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        let cap = self.buf.len();
        debug_assert!(src.len() <= cap - self.len);
        let pos = (file_offset as usize) % cap;
        let first = (cap - pos).min(src.len());
        self.buf[pos..pos + first].copy_from_slice(&src[..first]);
        if first < src.len() {
            self.buf[..src.len() - first].copy_from_slice(&src[first..]);
        }
        self.len += src.len();
    }

    /// Reclaims bytes already consumed by `read_at` (retaining `STREAM_LOOKBEHIND_BYTES`) so the
    /// read-ahead thread can keep filling up to 4 MiB ahead without memmove.
    fn trim_consumed(&mut self) {
        let keep_from = self.consumer_offset.saturating_sub(STREAM_LOOKBEHIND_BYTES);
        if keep_from > self.base_offset {
            let drop_bytes = (keep_from - self.base_offset).min(self.len as u64) as usize;
            self.base_offset = self.base_offset.saturating_add(drop_bytes as u64);
            self.len -= drop_bytes;
        }
    }
}

/// Thread-safe random-access HTTP(S) Range reader with:
/// - Lock-free 256 KiB header cache (`[0..header.len())`) for WebM EBML/Tracks probing and loops,
/// - Lock-free 64 KiB tail cache (`[tail_start..total_size)`) for Matroska `Cues` at EOF,
/// - Dedicated async read-ahead thread keeping up to 4 MiB prefetched ahead of `AMediaExtractor`
///   in 1 MiB HTTP Range chunks so decoding never stalls on network round trips.
pub struct HttpRangeStream {
    total_size: u64,
    header: Vec<u8>,
    tail_start: u64,
    tail: Vec<u8>,
    ring: Arc<(Mutex<RingState>, Condvar)>,
    closed: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl HttpRangeStream {
    /// Probes `url` with `Range: bytes=0-262143` (and caches the last 64 KiB for Matroska `Cues`),
    /// then spawns the background 4 MiB read-ahead worker starting right after the cached header.
    ///
    /// # Errors
    /// Returns an error if the request fails, is cancelled, or the server does not support HTTP
    /// byte ranges.
    pub fn open(url: impl Into<String>, cancel: Arc<AtomicBool>) -> Result<Self> {
        let url = url.into();
        ensure!(!url.is_empty() && !url.contains('\0'), "invalid movie URL");
        if cancel.load(Ordering::Acquire) {
            bail!("cancelled");
        }

        let agent = build_http_agent(Duration::from_secs(30));
        let range_end = (STREAM_HEADER_CACHE_BYTES - 1) as u64;
        let mut head_retried = false;
        let (total_size, header) = loop {
            let resp = agent
                .get(&url)
                .header("Range", format!("bytes=0-{range_end}"))
                .header("Accept-Encoding", "identity")
                .call()
                .with_context(|| format!("HTTP Range probe failed for {url}"))?;

            let status = resp.status().as_u16();
            match status {
                206 => {
                    let cr = resp
                        .headers()
                        .get("content-range")
                        .and_then(|v| v.to_str().ok())
                        .context("206 response missing Content-Range")?;
                    let total = parse_content_range_total(cr)
                        .with_context(|| format!("invalid Content-Range: {cr:?}"))?;
                    let expect = (total as usize).min(STREAM_HEADER_CACHE_BYTES);
                    let mut header = Vec::with_capacity(expect);
                    read_body_cancellable(resp.into_body(), &mut header, expect, Some(&cancel))?;
                    break (total, header);
                }
                200 => {
                    let content_len = parse_content_length(&resp);
                    if let Some(len) = content_len
                        && len <= STREAM_HEADER_CACHE_BYTES as u64
                    {
                        let mut header = Vec::with_capacity(len as usize);
                        read_body_cancellable(
                            resp.into_body(),
                            &mut header,
                            len as usize,
                            Some(&cancel),
                        )?;
                        break (header.len() as u64, header);
                    }
                    // Drop the 200 response immediately without reading the body, prime with
                    // HEAD once to clear cold CDN BYPASS, then retry Range.
                    drop(resp);
                    if !head_retried {
                        head_retried = true;
                        let _ = send_head_probe(&agent, &url);
                        continue;
                    }
                    bail!("server returned 200 OK instead of 206 Partial Content for {url}");
                }
                other => bail!("HTTP {other} for {url}"),
            }
        };

        // Cache the trailing 64 KiB (Matroska `Cues` / `SeekHead`) so WebM probing never blocks
        // or interrupts the sequential read-ahead ring.
        let header_len = header.len() as u64;
        let (tail_start, tail) = if total_size > header_len && !cancel.load(Ordering::Acquire) {
            let tail_len = (total_size - header_len).min(STREAM_TAIL_CACHE_BYTES as u64) as usize;
            let start = total_size - tail_len as u64;
            let mut tail_buf = Vec::with_capacity(tail_len);
            match fetch_range_with_retry(
                &agent,
                &url,
                start,
                tail_len,
                total_size,
                &mut tail_buf,
                Some(&cancel),
            ) {
                Ok(()) if tail_buf.len() == tail_len => (start, tail_buf),
                Ok(_) | Err(_) => (total_size, Vec::new()),
            }
        } else {
            (total_size, Vec::new())
        };

        let needs_worker = total_size > header_len && header_len < tail_start;
        let ring_cap = if needs_worker {
            STREAM_RING_CAPACITY_BYTES
        } else {
            0
        };
        let ring = Arc::new((
            Mutex::new(RingState::new(ring_cap, header_len)),
            Condvar::new(),
        ));

        let worker = if needs_worker {
            let bg_ring = Arc::clone(&ring);
            let bg_cancel = Arc::clone(&cancel);
            let bg_url = url;
            Some(
                std::thread::Builder::new()
                    .name("http-readahead".into())
                    .spawn(move || {
                        run_readahead_worker(agent, bg_url, total_size, bg_ring, bg_cancel);
                    })
                    .context("failed to spawn HTTP read-ahead thread")?,
            )
        } else {
            None
        };

        Ok(Self {
            total_size,
            header,
            tail_start,
            tail,
            ring,
            closed: cancel,
            worker,
        })
    }

    #[inline]
    pub const fn total_size(&self) -> u64 {
        self.total_size
    }

    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        let (lock, cvar) = &*self.ring;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        cvar.notify_all();
    }

    #[inline]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Reads up to `dst.len()` bytes starting at `offset` (returns `Ok(0)` at EOF).
    ///
    /// # Errors
    /// Returns an error if closed or an HTTP Range fetch fails after retries.
    pub fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize> {
        if self.is_closed() {
            bail!("stream closed");
        }
        if dst.is_empty() || offset >= self.total_size {
            return Ok(0);
        }

        let target = dst.len().min((self.total_size - offset) as usize);
        let mut written = 0usize;

        // Fast path 1 (lock-free): serve prefix from immutable 256 KiB header cache.
        let header_len = self.header.len() as u64;
        if offset < header_len {
            let start = offset as usize;
            let n = target.min(self.header.len() - start);
            dst[..n].copy_from_slice(&self.header[start..start + n]);
            written += n;
            if written == target {
                return Ok(written);
            }
        }

        // Fast path 2 (lock-free): serve suffix from immutable 64 KiB Matroska `Cues` tail cache.
        let cur_after_hdr = offset + written as u64;
        if !self.tail.is_empty() && cur_after_hdr >= self.tail_start {
            let rel = (cur_after_hdr - self.tail_start) as usize;
            if rel < self.tail.len() {
                let n = (target - written).min(self.tail.len() - rel);
                dst[written..written + n].copy_from_slice(&self.tail[rel..rel + n]);
                written += n;
                if written == target {
                    return Ok(written);
                }
            }
        }

        // Fast path 3: consume from async 4 MiB circular read-ahead ring (waiting only on cache miss/seek).
        let (lock, cvar) = &*self.ring;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        while written < target {
            if state.closed || self.is_closed() {
                bail!("stream closed");
            }
            let cur_off = offset + written as u64;

            // Check tail cache again in case a read crossed into `[tail_start..total_size)`.
            if !self.tail.is_empty() && cur_off >= self.tail_start {
                let rel = (cur_off - self.tail_start) as usize;
                let n = (target - written).min(self.tail.len().saturating_sub(rel));
                if n > 0 {
                    dst[written..written + n].copy_from_slice(&self.tail[rel..rel + n]);
                    written += n;
                    continue;
                }
            }

            let copied = state.read_from_ring(cur_off, &mut dst[written..target]);
            if copied > 0 {
                written += copied;
                let new_cursor = cur_off + copied as u64;
                if new_cursor > state.consumer_offset {
                    state.consumer_offset = new_cursor;
                }
                state.trim_consumed();
                cvar.notify_all();
                continue;
            }

            if let Some(err) = &state.fatal_err {
                bail!("{err}");
            }

            // If `cur_off` is outside the ring's active window (backward seek or forward jump past
            // buffered bytes), redirect the background read-ahead thread immediately.
            let ring_end = state.end_offset();
            let waiting_on_next_chunk = cur_off == ring_end && !state.eof;
            if !waiting_on_next_chunk {
                if cur_off >= self.total_size {
                    break;
                }
                state.base_offset = cur_off;
                state.len = 0;
                state.consumer_offset = cur_off;
                state.seek_request = Some(cur_off);
                state.seek_gen = state.seek_gen.wrapping_add(1);
                state.eof = false;
                state.fatal_err = None;
                cvar.notify_all();
            }

            state = cvar.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        Ok(written)
    }
}

impl Drop for HttpRangeStream {
    fn drop(&mut self) {
        self.close();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn run_readahead_worker(
    agent: ureq::Agent,
    url: String,
    total_size: u64,
    ring: Arc<(Mutex<RingState>, Condvar)>,
    cancel: Arc<AtomicBool>,
) {
    // Reused 1 MiB download buffer (allocated once for the worker thread's lifetime).
    let mut chunk_buf = Vec::with_capacity(STREAM_READAHEAD_CHUNK_BYTES);
    let (lock, cvar) = &*ring;

    loop {
        let (fetch_off, fetch_len, my_gen) = {
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.closed || cancel.load(Ordering::Acquire) {
                    return;
                }
                if let Some(target) = state.seek_request.take() {
                    state.base_offset = target;
                    state.len = 0;
                    state.eof = false;
                    state.fatal_err = None;
                }
                state.trim_consumed();

                let next_off = state.end_offset();
                if next_off >= total_size {
                    state.eof = true;
                    cvar.notify_all();
                    state = cvar.wait(state).unwrap_or_else(|e| e.into_inner());
                    continue;
                }

                let free_space = state.buf.len().saturating_sub(state.len);
                // Keep fetching 1 MiB chunks whenever at least 1 MiB is free (or ring is empty).
                if free_space < STREAM_READAHEAD_CHUNK_BYTES && state.len > 0 {
                    state = cvar.wait(state).unwrap_or_else(|e| e.into_inner());
                    continue;
                }

                let avail = (total_size - next_off) as usize;
                let want = free_space.min(STREAM_READAHEAD_CHUNK_BYTES).min(avail);
                if want == 0 {
                    state = cvar.wait(state).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                break (next_off, want, state.seek_gen);
            }
        };

        chunk_buf.clear();
        let res = fetch_range_with_retry(
            &agent,
            &url,
            fetch_off,
            fetch_len,
            total_size,
            &mut chunk_buf,
            Some(&cancel),
        );

        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed || cancel.load(Ordering::Acquire) {
            return;
        }
        // Discard stale fetch if a seek arrived while the HTTP request was in flight.
        if state.seek_gen != my_gen {
            continue;
        }
        match res {
            Ok(()) if !chunk_buf.is_empty() => {
                // Re-trim in case consumer advanced while fetching, then append if it fits.
                state.trim_consumed();
                let free = state.buf.len().saturating_sub(state.len);
                let to_copy = chunk_buf.len().min(free);
                if to_copy > 0 && state.end_offset() == fetch_off {
                    state.append_to_ring(fetch_off, &chunk_buf[..to_copy]);
                }
                cvar.notify_all();
            }
            Ok(()) => {
                state.eof = true;
                cvar.notify_all();
            }
            Err(err) => {
                tracing::warn!(%err, fetch_off, fetch_len, "HTTP read-ahead fetch failed");
                state.fatal_err = Some(err.to_string());
                cvar.notify_all();
                // Wait for a seek or close before retrying.
                drop(cvar.wait(state).unwrap_or_else(|e| e.into_inner()));
            }
        }
    }
}

/// Downloads a remote URL to an unlinked temporary file (fallback on Android API 26-27 where
/// `AMediaDataSource` is absent or when HTTP Range is unavailable).
#[cfg_attr(not(target_os = "android"), allow(dead_code))]
pub fn download_url_to_temp_file(url: &str, cancel: &AtomicBool) -> Result<(std::fs::File, u64)> {
    use std::io::{Seek as _, SeekFrom, Write as _};

    let agent = build_http_agent(Duration::from_secs(60));
    let resp = agent
        .get(url)
        .header("Accept-Encoding", "identity")
        .call()
        .with_context(|| format!("HTTP GET failed for {url}"))?;
    let status = resp.status().as_u16();
    ensure!((200..300).contains(&status), "HTTP {status} for {url}");

    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!("sgre-movie-{pid}-{nanos}.webm"));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)?;
    #[cfg(unix)]
    let _ = std::fs::remove_file(&path);

    let mut reader = resp.into_body().into_reader();
    let mut chunk = [0u8; STREAM_READ_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        if cancel.load(Ordering::Acquire) {
            #[cfg(not(unix))]
            {
                drop(file);
                let _ = std::fs::remove_file(&path);
            }
            bail!("cancelled");
        }
        let n = reader.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        file.write_all(&chunk[..n])?;
        total += n as u64;
    }
    file.flush()?;
    file.seek(SeekFrom::Start(0))?;
    Ok((file, total))
}

fn fetch_text(agent: &ureq::Agent, url: &str, no_cache: bool) -> Result<String> {
    let mut req = agent.get(url);
    if no_cache {
        req = req.header("Cache-Control", "no-cache");
    }
    let resp = req.call().map_err(|e| anyhow!("{url}: {e}"))?;
    let status = resp.status().as_u16();
    ensure!((200..300).contains(&status), "{url}: HTTP {status}");
    let mut buf = Vec::new();
    resp.into_body()
        .into_reader()
        .take(MAX_META_BYTES)
        .read_to_end(&mut buf)?;
    String::from_utf8(buf).map_err(|_| anyhow!("{url} is not valid UTF-8"))
}

fn fetch_full(agent: &ureq::Agent, url: &str, max_bytes: u64) -> Result<Vec<u8>> {
    let mut last_err = None;
    for backoff_ms in RANGE_RETRY_BACKOFFS_MS {
        match agent.get(url).call() {
            Ok(resp) => {
                let status = resp.status().as_u16();
                if (200..300).contains(&status) {
                    let mut buf = Vec::new();
                    resp.into_body()
                        .into_reader()
                        .take(max_bytes)
                        .read_to_end(&mut buf)?;
                    return Ok(buf);
                } else if matches!(status, 502..=504) && backoff_ms.is_some() {
                    last_err = Some(anyhow!("{url}: transient HTTP {status}"));
                } else {
                    bail!("{url}: HTTP {status}");
                }
            }
            Err(err) => {
                last_err = Some(anyhow!("{url}: {err}"));
            }
        }
        if let Some(ms) = backoff_ms {
            std::thread::sleep(Duration::from_millis(ms));
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("failed to fetch {url}")))
}

fn send_head_probe(agent: &ureq::Agent, url: &str) -> Result<u16> {
    let resp = agent
        .head(url)
        .header("Accept-Encoding", "identity")
        .call()
        .map_err(|e| anyhow!("{url}: HEAD probe failed: {e}"))?;
    let status = resp.status().as_u16();
    drop(resp);
    Ok(status)
}

fn parse_content_length<B>(resp: &ureq::http::Response<B>) -> Option<u64> {
    resp.headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
}

fn fetch_range_with_retry(
    agent: &ureq::Agent,
    url: &str,
    offset: u64,
    len: usize,
    total_size: u64,
    out: &mut Vec<u8>,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    let end = offset + (len as u64).saturating_sub(1);
    let range_hdr = format!("bytes={offset}-{end}");
    let mut last_err = None;
    let mut head_retried = false;
    let mut attempt = 0usize;

    while attempt < RANGE_RETRY_BACKOFFS_MS.len() {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            bail!("cancelled");
        }
        let backoff_ms = RANGE_RETRY_BACKOFFS_MS[attempt];
        let attempt_err = match agent
            .get(url)
            .header("Range", &range_hdr)
            .header("Accept-Encoding", "identity")
            .call()
        {
            Ok(resp) => {
                let status = resp.status().as_u16();
                if status == 206 {
                    out.clear();
                    match read_body_cancellable(resp.into_body(), out, len, cancel) {
                        Ok(()) => return Ok(()),
                        Err(e) => e,
                    }
                } else if status == 200 {
                    let content_len = parse_content_length(&resp);
                    let is_partial = (len as u64) < total_size || offset > 0;
                    let oversized_200 = content_len.is_some_and(|cl| {
                        cl > (len as u64).saturating_add(MAX_200_CONTENT_LEN_SLACK)
                    }) || total_size > MAX_FULL_200_ARCHIVE_BYTES;

                    if !is_partial && !oversized_200 {
                        out.clear();
                        match read_body_cancellable(resp.into_body(), out, len, cancel) {
                            Ok(()) => return Ok(()),
                            Err(e) => e,
                        }
                    } else {
                        // Never drain a multi-hundred-MiB 200 OK body on mobile networks: drop
                        // the response immediately, prime the CDN with a 0-byte HEAD, and retry
                        // the Range request once.
                        drop(resp);
                        if !head_retried {
                            head_retried = true;
                            tracing::warn!(
                                %url,
                                range = %range_hdr,
                                ?content_len,
                                total_size,
                                "received 200 OK instead of 206 Partial Content; priming with HEAD and retrying Range"
                            );
                            let _ = send_head_probe(agent, url);
                            continue;
                        }
                        bail!(
                            "{url}: server returned 200 OK (Content-Length={content_len:?}) instead of 206 Partial Content for Range {range_hdr} after HEAD prime"
                        );
                    }
                } else if matches!(status, 502..=504) && backoff_ms.is_some() {
                    anyhow!("{url}: transient HTTP {status} for Range {range_hdr}")
                } else {
                    bail!("{url}: unexpected HTTP {status} for Range {range_hdr}");
                }
            }
            Err(err) => anyhow!("{url}: {err}"),
        };

        attempt += 1;
        let Some(ms) = backoff_ms else {
            return Err(attempt_err);
        };
        last_err = Some(attempt_err);
        if !sleep_cancellable(ms, cancel) {
            bail!("cancelled");
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("{url}: failed Range {range_hdr}")))
}

fn read_body_cancellable(
    body: ureq::Body,
    out: &mut Vec<u8>,
    max_bytes: usize,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    let mut reader = body.into_reader();
    let mut tmp = [0u8; STREAM_READ_CHUNK_BYTES];
    while out.len() < max_bytes {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            bail!("cancelled");
        }
        let want = (max_bytes - out.len()).min(tmp.len());
        let n = reader.read(&mut tmp[..want])?;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&tmp[..n]);
    }
    Ok(())
}

fn sleep_cancellable(total_ms: u64, cancel: Option<&AtomicBool>) -> bool {
    let mut rem = total_ms;
    while rem > 0 {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return false;
        }
        let step = rem.min(10);
        std::thread::sleep(Duration::from_millis(step));
        rem -= step;
    }
    !cancel.is_some_and(|c| c.load(Ordering::Acquire))
}

/// Parses the total byte length from a `Content-Range: bytes start-end/total` header.
pub fn parse_content_range_total(header: &str) -> Option<u64> {
    let (_, total) = header.trim().rsplit_once('/')?;
    let total = total.trim();
    if total == "*" {
        return None;
    }
    total.parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;

    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use m2_archive::{M2_KEY_LEN, MAGIC_MDF, MAGIC_PSB, derive_key};
    use m2_host::Vfs;

    use super::*;

    fn write_int_array(out: &mut Vec<u8>, values: &[u32]) {
        out.push(0x10);
        out.extend_from_slice(&(values.len() as u32).to_le_bytes());
        out.push(0x10);
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn build_minimal_info_psb(entries: &[(&str, u64, u64)], suffix: &str) -> Vec<u8> {
        let mut names: Vec<&str> = vec!["expire_suffix_list", "file_info"];
        for &(name, _, _) in entries {
            names.push(name);
        }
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
        root_offsets.push(root_vals.len() as u32);
        root_vals.push(0x20);
        write_int_array(&mut root_vals, &[0]);
        root_vals.push(0x15);
        root_vals.push(0);

        root_offsets.push(root_vals.len() as u32);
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

    struct RangeTestServer {
        base_url: String,
        hits: Arc<AtomicUsize>,
        seen_paths: Arc<Mutex<Vec<String>>>,
        stop: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl RangeTestServer {
        fn start(files: HashMap<String, Vec<u8>>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            listener.set_nonblocking(true).unwrap();
            let hits = Arc::new(AtomicUsize::new(0));
            let seen_paths = Arc::new(Mutex::new(Vec::new()));
            let stop = Arc::new(AtomicBool::new(false));

            let bg_hits = Arc::clone(&hits);
            let bg_seen = Arc::clone(&seen_paths);
            let bg_stop = Arc::clone(&stop);
            let handle = std::thread::spawn(move || {
                while !bg_stop.load(Ordering::Relaxed) {
                    let Ok((mut stream, _)) = listener.accept() else {
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    };
                    stream.set_nonblocking(false).unwrap();
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut req_line = String::new();
                    if reader.read_line(&mut req_line).is_err() {
                        continue;
                    }
                    let full_path = req_line.split_whitespace().nth(1).unwrap_or("/").to_owned();
                    let route_path = full_path
                        .split_once('?')
                        .map_or(full_path.as_str(), |(p, _)| p)
                        .to_owned();
                    let mut range: Option<(usize, usize)> = None;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                        if let Some((k, v)) = line.trim().split_once(':')
                            && k.eq_ignore_ascii_case("range")
                            && let Some(spec) = v.trim().strip_prefix("bytes=")
                            && let Some((s, e)) = spec.split_once('-')
                        {
                            range = Some((s.parse().unwrap_or(0), e.parse().unwrap_or(0)));
                        }
                    }
                    bg_hits.fetch_add(1, Ordering::SeqCst);
                    bg_seen.lock().unwrap().push(full_path);

                    match files.get(&route_path) {
                        Some(data) => {
                            if let Some((s, e)) = range {
                                let end = e.min(data.len().saturating_sub(1));
                                let slice = &data[s..=end];
                                let hdr = format!(
                                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    data.len(),
                                    slice.len()
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(slice);
                            } else {
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    data.len()
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(data);
                            }
                        }
                        None => {
                            let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                        }
                    }
                }
            });

            Self {
                base_url: format!("http://{addr}/pack/"),
                hits,
                seen_paths,
                stop,
                handle: Some(handle),
            }
        }

        fn shutdown(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    impl Drop for RangeTestServer {
        fn drop(&mut self) {
            self.shutdown();
        }
    }

    fn make_encrypted_mdf(seed: &str, name: &str, plain: &[u8]) -> Vec<u8> {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(plain).unwrap();
        let comp = enc.finish().unwrap();
        let key = derive_key(seed, name, M2_KEY_LEN);
        let mut out = Vec::with_capacity(8 + comp.len());
        out.extend_from_slice(&MAGIC_MDF);
        out.extend_from_slice(&(plain.len() as u32).to_le_bytes());
        for (i, &b) in comp.iter().enumerate() {
            out.push(b ^ key[i % M2_KEY_LEN]);
        }
        out
    }

    #[test]
    fn http_range_provider_streams_decrypts_caches_and_invalidates_on_update() {
        let seed = "AndroidHttpSeed";
        let plain_v1 = b"SGRE Android HTTP 206 Range Entry v1!";
        let raw_psb = b"PSB\0unencrypted_sound_entry";
        let mdf_v1 = make_encrypted_mdf(seed, "main.nut.m", plain_v1);

        // Pad body with 1024 bytes of dummy data to prove only exact entry ranges are fetched.
        let mut body_v1 = vec![0xAAu8; 1024];
        let off_a = body_v1.len() as u64;
        body_v1.extend_from_slice(&mdf_v1);
        let off_b = body_v1.len() as u64;
        body_v1.extend_from_slice(raw_psb);

        let info_v1 = build_minimal_info_psb(
            &[
                ("main", off_a, mdf_v1.len() as u64),
                ("sound.m", off_b, raw_psb.len() as u64),
            ],
            ".nut.m",
        );

        let manifest_v1 = format!(
            r#"{{
                "version": "111111111111",
                "seed": "{seed}",
                "archives": {{
                    "script": {{
                        "info": "script_info.psb.m",
                        "body": "script_body.bin",
                        "info_size": {},
                        "body_size": {},
                        "sha256": "hash_v1"
                    }}
                }},
                "movies": {{
                    "movie/sg_titlebg.webm": {{
                        "path": "movie/sg_titlebg.webm",
                        "decrypted": true,
                        "size": 4096,
                        "sha256": "mv_hash"
                    }}
                }}
            }}"#,
            info_v1.len(),
            body_v1.len()
        );

        let mut files = HashMap::new();
        files.insert("/pack/manifest.json".into(), manifest_v1.into_bytes());
        files.insert("/pack/script_info.psb.m".into(), info_v1);
        files.insert("/pack/script_body.bin".into(), body_v1);

        let mut srv1 = RangeTestServer::start(files);
        let cache_dir =
            std::env::temp_dir().join(format!("sgre-http-vfs-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);

        // 1. Cold run: fetches manifest, info, and exact ranges with ?v=hash_v1.
        let client = HttpPackClient::connect_default(&srv1.base_url, cache_dir.clone()).unwrap();
        let provider = HttpRangeArchiveProvider::new(Arc::clone(&client));
        assert!(provider.exists_raw_file("movie/sg_titlebg.webm"));
        assert_eq!(provider.raw_file_size("movie/sg_titlebg.webm"), Some(4096));
        let mv = client.resolve_movie("sg_titlebg.webm").unwrap();
        assert!(mv.url.ends_with("/pack/movie/sg_titlebg.webm?v=mv_hash"));

        let mut vfs = Vfs::new(Box::new(provider), client.seed());
        vfs.mount_archive("script/", "script_info.psb.m", "script_body.bin", 1)
            .unwrap();
        assert_eq!(vfs.read_file("script/main.nut").unwrap().as_ref(), plain_v1);
        assert_eq!(vfs.read_file("script/sound.m").unwrap().as_ref(), raw_psb);
        assert_eq!(srv1.hits.load(Ordering::SeqCst), 4);
        assert!(
            srv1.seen_paths
                .lock()
                .unwrap()
                .iter()
                .any(|p| p == "/pack/script_body.bin?v=hash_v1")
        );

        // 2. Offline run after server shutdown: serves entirely from disk cache!
        let old_url = srv1.base_url.clone();
        srv1.shutdown();
        let offline_client = HttpPackClient::connect_default(&old_url, cache_dir.clone()).unwrap();
        let mut offline_vfs = Vfs::new(
            Box::new(HttpRangeArchiveProvider::new(Arc::clone(&offline_client))),
            offline_client.seed(),
        );
        offline_vfs
            .mount_archive("script/", "script_info.psb.m", "script_body.bin", 1)
            .unwrap();
        assert_eq!(
            offline_vfs.read_file("script/main.nut").unwrap().as_ref(),
            plain_v1
        );

        // 3. Server updates script sha256 -> cache invalidates automatically and loads v2!
        let plain_v2 = b"SGRE Android Updated Script v2!!";
        let mdf_v2 = make_encrypted_mdf(seed, "main.nut.m", plain_v2);
        let info_v2 = build_minimal_info_psb(&[("main", 0, mdf_v2.len() as u64)], ".nut.m");
        let manifest_v2 = format!(
            r#"{{
                "version": "222222222222",
                "seed": "{seed}",
                "archives": {{
                    "script": {{
                        "info": "script_info.psb.m",
                        "body": "script_body.bin",
                        "info_size": {},
                        "body_size": {},
                        "sha256": "hash_v2"
                    }}
                }},
                "movies": {{}}
            }}"#,
            info_v2.len(),
            mdf_v2.len()
        );
        let mut files2 = HashMap::new();
        files2.insert("/pack/manifest.json".into(), manifest_v2.into_bytes());
        files2.insert("/pack/script_info.psb.m".into(), info_v2);
        files2.insert("/pack/script_body.bin".into(), mdf_v2);
        let srv2 = RangeTestServer::start(files2);

        let updated_client =
            HttpPackClient::connect_default(&srv2.base_url, cache_dir.clone()).unwrap();
        let mut updated_vfs = Vfs::new(
            Box::new(HttpRangeArchiveProvider::new(Arc::clone(&updated_client))),
            updated_client.seed(),
        );
        updated_vfs
            .mount_archive("script/", "script_info.psb.m", "script_body.bin", 1)
            .unwrap();
        assert_eq!(
            updated_vfs.read_file("script/main.nut").unwrap().as_ref(),
            plain_v2
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn http_range_stream_async_readahead_tail_seeks_and_clean_shutdown() {
        // 5.5 MiB synthetic WebM payload (> 4 MiB ring so circular wrap-around is exercised).
        let total = 5 * 1024 * 1024 + 512 * 1024;
        let payload: Vec<u8> = (0..total).map(|i| ((i * 31) % 251) as u8).collect();
        let mut files = HashMap::new();
        files.insert("/pack/movie/test.webm".into(), payload.clone());
        let srv = RangeTestServer::start(files);

        let cancel = Arc::new(AtomicBool::new(false));
        let stream =
            HttpRangeStream::open(format!("{}movie/test.webm", srv.base_url), cancel).unwrap();
        assert_eq!(stream.total_size(), total as u64);

        // 1. Header [0..256 KiB) and tail Cues [total-64 KiB..total) hit RAM immediately.
        let mut hdr_buf = vec![0u8; 64];
        assert_eq!(stream.read_at(100, &mut hdr_buf).unwrap(), 64);
        assert_eq!(hdr_buf, payload[100..164]);

        let tail_off = (total - 1024) as u64;
        let mut tail_buf = vec![0u8; 1024];
        assert_eq!(stream.read_at(tail_off, &mut tail_buf).unwrap(), 1024);
        assert_eq!(tail_buf, payload[total - 1024..total]);

        // 2. Sequential read across > 4.5 MiB (wraps around the 4 MiB circular ring).
        let mut seq_buf = vec![0u8; 256 * 1024];
        let mut pos = STREAM_HEADER_CACHE_BYTES;
        while pos + seq_buf.len() <= total - STREAM_TAIL_CACHE_BYTES {
            let n = stream.read_at(pos as u64, &mut seq_buf).unwrap();
            assert_eq!(n, seq_buf.len());
            assert_eq!(seq_buf, payload[pos..pos + n], "mismatch at offset {pos}");
            pos += n;
        }

        // 3. Backward seek well outside the current ring window.
        let back_off = STREAM_HEADER_CACHE_BYTES + 123_456;
        let mut seek_buf = vec![0u8; 4096];
        assert_eq!(
            stream.read_at(back_off as u64, &mut seek_buf).unwrap(),
            4096
        );
        assert_eq!(seek_buf, payload[back_off..back_off + 4096]);

        // 4. Forward seek past the ring window.
        let fwd_off = 4 * 1024 * 1024 + 77_777;
        assert_eq!(stream.read_at(fwd_off as u64, &mut seek_buf).unwrap(), 4096);
        assert_eq!(seek_buf, payload[fwd_off..fwd_off + 4096]);

        // 5. Explicit close + drop must join the background read-ahead thread promptly.
        stream.close();
        assert!(stream.read_at(0, &mut hdr_buf).is_err());
        drop(stream);
    }

    #[test]
    fn range_200_cold_cdn_drops_body_sends_head_and_retries_206() {
        let target_payload = b"PSB\0exact_range_slice_after_head_prime!";
        let offset = 4096u64;
        let fake_total_size = 2 * 1024 * 1024 * 1024u64; // 2 GiB

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let methods = Arc::new(Mutex::new(Vec::<String>::new()));
        let bg_methods = Arc::clone(&methods);

        let server = std::thread::spawn(move || {
            let mut primed = false;
            // Expect exactly 3 requests: GET (cold 200) -> HEAD (primes) -> GET (206).
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                reader.read_line(&mut req_line).unwrap();
                let method = req_line.split_whitespace().next().unwrap_or("").to_owned();
                let mut range_seen = false;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if line.to_ascii_lowercase().starts_with("range:") {
                        range_seen = true;
                    }
                }
                bg_methods.lock().unwrap().push(method.clone());

                match method.as_str() {
                    "HEAD" => {
                        primed = true;
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\n\
                             Content-Length: {fake_total_size}\r\n\
                             Accept-Ranges: bytes\r\n\
                             Connection: close\r\n\r\n"
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                    }
                    "GET" if !primed => {
                        // Cold CDN BYPASS: return 200 OK claiming a 2 GiB body and write NO body
                        // bytes (only headers). If the client tried to drain the body, it would
                        // stall or fail; dropping the response closes the socket immediately.
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\n\
                             Content-Length: {fake_total_size}\r\n\
                             Connection: close\r\n\r\n"
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.flush();
                    }
                    "GET" => {
                        assert!(range_seen, "retried GET must still send Range header");
                        let end = offset + target_payload.len() as u64 - 1;
                        let hdr = format!(
                            "HTTP/1.1 206 Partial Content\r\n\
                             Content-Range: bytes {offset}-{end}/{fake_total_size}\r\n\
                             Content-Length: {}\r\n\
                             Connection: close\r\n\r\n",
                            target_payload.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(target_payload);
                    }
                    other => panic!("unexpected method {other}"),
                }
            }
        });

        let agent = build_http_agent(Duration::from_secs(5));
        let url = format!("http://{addr}/pack/image_body.bin?v=cold");
        let mut out = Vec::new();
        fetch_range_with_retry(
            &agent,
            &url,
            offset,
            target_payload.len(),
            fake_total_size,
            &mut out,
            None,
        )
        .unwrap();
        assert_eq!(out, target_payload);
        server.join().unwrap();
        assert_eq!(*methods.lock().unwrap(), vec!["GET", "HEAD", "GET"]);

        // Second check: if the server keeps returning 200 OK even after HEAD, fail cleanly
        // without trying to read the 200 body.
        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr2 = listener2.local_addr().unwrap();
        let methods2 = Arc::new(Mutex::new(Vec::<String>::new()));
        let bg_methods2 = Arc::clone(&methods2);
        let server2 = std::thread::spawn(move || {
            for _ in 0..3 {
                let (mut stream, _) = listener2.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                reader.read_line(&mut req_line).unwrap();
                let method = req_line.split_whitespace().next().unwrap_or("").to_owned();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                }
                bg_methods2.lock().unwrap().push(method);
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {fake_total_size}\r\nConnection: close\r\n\r\n"
                );
                let _ = stream.write_all(hdr.as_bytes());
            }
        });

        let url2 = format!("http://{addr2}/pack/image_body.bin?v=broken");
        let err = fetch_range_with_retry(&agent, &url2, 0, 64, fake_total_size, &mut out, None)
            .unwrap_err();
        assert!(
            err.to_string().contains("200 OK"),
            "expected clear 200 OK error, got: {err}"
        );
        server2.join().unwrap();
        assert_eq!(*methods2.lock().unwrap(), vec!["GET", "HEAD", "GET"]);
    }

    #[test]
    fn large_archive_primes_with_single_head_before_first_range() {
        let seed = "LargeWarmupSeed";
        let entry1 = b"PSB\0first_large_archive_entry";
        let entry2 = b"PSB\0second_large_archive_entry";
        let fake_body_size = 600 * 1024 * 1024u64; // 600 MiB (>= 256 MiB warmup threshold)

        let info = build_minimal_info_psb(
            &[
                ("a.m", 0, entry1.len() as u64),
                ("b.m", 1024, entry2.len() as u64),
            ],
            ".psb.m",
        );
        let manifest = format!(
            r#"{{
                "version": "warmup000001",
                "seed": "{seed}",
                "archives": {{
                    "image": {{
                        "info": "image_info.psb.m",
                        "body": "image_body.bin",
                        "info_size": {},
                        "body_size": {fake_body_size},
                        "sha256": "big_sha"
                    }}
                }},
                "movies": {{}}
            }}"#,
            info.len()
        );

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let body_methods = Arc::new(Mutex::new(Vec::<String>::new()));
        let bg_body_methods = Arc::clone(&body_methods);
        let stop = Arc::new(AtomicBool::new(false));
        let bg_stop = Arc::clone(&stop);
        listener.set_nonblocking(true).unwrap();

        let server = std::thread::spawn(move || {
            while !bg_stop.load(Ordering::Relaxed) {
                let Ok((mut stream, _)) = listener.accept() else {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).is_err() {
                    continue;
                }
                let mut parts = req_line.split_whitespace();
                let method = parts.next().unwrap_or("").to_owned();
                let full_path = parts.next().unwrap_or("/").to_owned();
                let route = full_path
                    .split_once('?')
                    .map_or(full_path.as_str(), |(p, _)| p);
                let mut range_start = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some((k, v)) = line.trim().split_once(':')
                        && k.eq_ignore_ascii_case("range")
                        && let Some(spec) = v.trim().strip_prefix("bytes=")
                        && let Some((s, _)) = spec.split_once('-')
                    {
                        range_start = s.parse::<u64>().ok();
                    }
                }

                match route {
                    "/pack/manifest.json" => {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            manifest.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(manifest.as_bytes());
                    }
                    "/pack/image_info.psb.m" => {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            info.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&info);
                    }
                    "/pack/image_body.bin" => {
                        bg_body_methods.lock().unwrap().push(method.clone());
                        if method == "HEAD" {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {fake_body_size}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n"
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                        } else {
                            let (off, payload): (u64, &[u8]) = match range_start {
                                Some(0) => (0, entry1),
                                Some(1024) => (1024, entry2),
                                other => panic!("unexpected range_start: {other:?}"),
                            };
                            let end = off + payload.len() as u64 - 1;
                            let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {off}-{end}/{fake_body_size}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                payload.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(payload);
                        }
                    }
                    _ => {
                        let _ = stream.write_all(
                            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                    }
                }
            }
        });

        let cache_dir =
            std::env::temp_dir().join(format!("sgre-http-warmup-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);

        let base_url = format!("http://{addr}/pack/");
        let client = HttpPackClient::connect_default(&base_url, cache_dir.clone()).unwrap();
        let mut vfs = Vfs::new(Box::new(HttpRangeArchiveProvider::new(client)), seed);
        vfs.mount_archive("image/", "image_info.psb.m", "image_body.bin", 1)
            .unwrap();

        assert_eq!(vfs.read_file("image/a.m").unwrap().as_ref(), entry1);
        assert_eq!(vfs.read_file("image/b.m").unwrap().as_ref(), entry2);

        stop.store(true, Ordering::Relaxed);
        server.join().unwrap();
        let _ = std::fs::remove_dir_all(&cache_dir);

        // Exactly one HEAD before the first Range GET, then direct Range GET for the second entry.
        assert_eq!(*body_methods.lock().unwrap(), vec!["HEAD", "GET", "GET"]);
    }
}
