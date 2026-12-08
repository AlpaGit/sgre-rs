//! On-demand byte-range [`ArchiveProvider`] for WebAssembly.
//!
//! Never loads multi-gigabyte `*_body.bin` archives (`image_body.bin` = 2.26 GB,
//! `proton/voice_body.bin` = 1.59 GB, `motion_body.bin` = 933 MB) into 32-bit WASM linear memory.
//! Instead, each archive entry is read on demand in a single bounded slice operation:
//! - **Preloaded**: tiny `*_info.psb.m` indices and small archives (`script`, `config`, `map`).
//! - **Local Folder mode**: `web_sys::File::slice_with_f64_and_f64` + `web_sys::FileReaderSync`
//!   inside the dedicated Web Worker (zero-copy `File` handle, handles offsets > 2 GiB).
//! - **HTTP Streaming mode**: synchronous `XMLHttpRequest` (`Range: bytes=start-end`,
//!   `responseType = "arraybuffer"`) inside the dedicated Web Worker (standard in Workers,
//!   backed by the browser HTTP cache with versioned URLs).

use std::cell::Cell;
use std::collections::HashMap;
use std::io::{self, Read, Seek, SeekFrom};
use std::rc::Rc;
use std::sync::Arc;

use js_sys::{ArrayBuffer, Uint8Array};
use m2_archive::{ArchiveIndex, MAGIC_MDF, MAGIC_MZS, MzsDecoder};
use m2_host::{ArchiveProvider, HostError, MountedArchiveSource, ReadSeek, Result as HostResult};
use web_sys::{File, FileReaderSync, XmlHttpRequest, XmlHttpRequestResponseType};

use crate::seed::{
    ByteSliceSpec, HttpRangeDecision, classify_http_range_response, normalize_web_data_path,
    should_prime_http_range,
};

/// Window size (64 KiB) for sequential `ReadSeek` over loose local or HTTP files.
const STREAM_WINDOW_BYTES: usize = 64 * 1024;

/// Backing storage for a single file exposed to the WASM VFS.
///
/// Cloning is O(1): either an `Arc` refcount bump, a JS `File` handle clone, or a URL `String`.
#[derive(Clone)]
pub enum WebBacking {
    /// Small file already resident in WASM memory (e.g. `*_info.psb.m`, `script_body.bin`).
    Preloaded(Arc<[u8]>),
    /// Local user-selected `File` handle read by exact byte slices via `FileReaderSync`.
    LocalFile { file: File, size: u64 },
    /// Remote same-origin or CORS pack file read on demand via HTTP `Range: bytes=start-end`.
    /// `primed` tracks whether a zero-body `HEAD` request has already warmed CDN edge caches.
    HttpRange {
        url: String,
        size: u64,
        primed: Rc<Cell<bool>>,
    },
}

impl WebBacking {
    #[inline]
    pub fn len(&self) -> u64 {
        match self {
            Self::Preloaded(bytes) => bytes.len() as u64,
            Self::LocalFile { size, .. } | Self::HttpRange { size, .. } => *size,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads the exact byte slice `[spec.start, spec.end_exclusive)` into `dst`, resizing `dst`
    /// to `spec.len()`.
    fn read_slice_into(
        &self,
        spec: ByteSliceSpec,
        reader_sync: &mut Option<FileReaderSync>,
        dst: &mut Vec<u8>,
    ) -> io::Result<()> {
        let len = usize::try_from(spec.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "slice exceeds usize"))?;
        dst.clear();
        if len == 0 {
            return Ok(());
        }
        match self {
            Self::Preloaded(bytes) => {
                let start = usize::try_from(spec.start).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "offset exceeds usize")
                })?;
                let end = start
                    .checked_add(len)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflow"))?;
                let slice = bytes
                    .get(start..end)
                    .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
                dst.extend_from_slice(slice);
                Ok(())
            }
            Self::LocalFile { file, .. } => {
                let sync = match reader_sync {
                    Some(existing) => existing,
                    None => {
                        let created = FileReaderSync::new().map_err(|e| {
                            io::Error::other(format!(
                                "FileReaderSync unavailable (must run inside a Web Worker): {e:?}"
                            ))
                        })?;
                        reader_sync.insert(created)
                    }
                };
                // `f64` preserves exact integer offsets up to 2^53 (9 PB), safely covering >2 GiB files.
                let blob = file
                    .slice_with_f64_and_f64(spec.start as f64, spec.end_exclusive as f64)
                    .map_err(|e| io::Error::other(format!("File.slice failed: {e:?}")))?;
                let ab: ArrayBuffer = sync
                    .read_as_array_buffer(&blob)
                    .map_err(|e| io::Error::other(format!("FileReaderSync read failed: {e:?}")))?;
                let view = Uint8Array::new(&ab);
                let got = view.byte_length() as usize;
                if got < len {
                    return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
                }
                dst.resize(len, 0);
                if got == len {
                    view.copy_to(dst);
                } else {
                    view.subarray(0, len as u32).copy_to(dst);
                }
                Ok(())
            }
            Self::HttpRange { url, size, primed } => {
                if !primed.get() && should_prime_http_range(*size) {
                    let _ = send_http_head(url);
                    primed.set(true);
                }
                read_http_range_into(url, *size, spec, primed, dst)
            }
        }
    }
}

fn send_http_head(url: &str) -> io::Result<u16> {
    let xhr = XmlHttpRequest::new()
        .map_err(|e| io::Error::other(format!("XmlHttpRequest::new failed: {e:?}")))?;
    xhr.open_with_async("HEAD", url, false)
        .map_err(|e| io::Error::other(format!("XHR HEAD open({url}) failed: {e:?}")))?;
    xhr.send()
        .map_err(|e| io::Error::other(format!("XHR HEAD send({url}) failed: {e:?}")))?;
    xhr.status()
        .map_err(|e| io::Error::other(format!("XHR HEAD status failed: {e:?}")))
}

fn read_http_range_into(
    url: &str,
    total_size: u64,
    spec: ByteSliceSpec,
    primed: &Cell<bool>,
    dst: &mut Vec<u8>,
) -> io::Result<()> {
    let Some(range_header) = spec.http_range_header() else {
        dst.clear();
        return Ok(());
    };
    let len = usize::try_from(spec.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "slice exceeds usize"))?;

    for attempt in 0u8..2 {
        let short_name = url.rsplit('/').next().unwrap_or(url);
        let short_name = short_name.split('?').next().unwrap_or(short_name);
        crate::wasm_runtime::post_worker_progress(
            "boot",
            98,
            &format!("Lecture reseau {short_name} ({range_header})..."),
        );
        let xhr = XmlHttpRequest::new()
            .map_err(|e| io::Error::other(format!("XmlHttpRequest::new failed: {e:?}")))?;
        xhr.open_with_async("GET", url, false)
            .map_err(|e| io::Error::other(format!("XHR open({url}) failed: {e:?}")))?;
        xhr.set_response_type(XmlHttpRequestResponseType::Arraybuffer);
        xhr.set_request_header("Range", &range_header)
            .map_err(|e| io::Error::other(format!("XHR set Range header failed: {e:?}")))?;
        xhr.send()
            .map_err(|e| io::Error::other(format!("XHR send({url}) failed: {e:?}")))?;

        let status = xhr
            .status()
            .map_err(|e| io::Error::other(format!("XHR status failed: {e:?}")))?;
        let content_range = xhr.get_response_header("Content-Range").ok().flatten();

        match classify_http_range_response(
            status,
            content_range.as_deref(),
            spec,
            total_size,
            attempt > 0,
        ) {
            HttpRangeDecision::AcceptPartial => {
                let resp = xhr
                    .response()
                    .map_err(|e| io::Error::other(format!("XHR response failed: {e:?}")))?;
                let ab = ArrayBuffer::from(resp);
                let view = Uint8Array::new(&ab);
                let got = view.byte_length() as usize;
                if got < len {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("HTTP 206 short read for '{url}': expected {len}, got {got}"),
                    ));
                }
                dst.resize(len, 0);
                if got == len {
                    view.copy_to(dst);
                } else {
                    view.subarray(0, len as u32).copy_to(dst);
                }
                return Ok(());
            }
            HttpRangeDecision::AcceptFullFallback => {
                // Acceptable only for small files (<= 16 MiB) or full-file requests.
                let resp = xhr
                    .response()
                    .map_err(|e| io::Error::other(format!("XHR response failed: {e:?}")))?;
                let ab = ArrayBuffer::from(resp);
                let view = Uint8Array::new(&ab);
                let got = view.byte_length() as usize;
                let start = usize::try_from(spec.start).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "offset exceeds usize")
                })?;
                let end = start
                    .checked_add(len)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflow"))?;
                if end > got {
                    return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
                }
                dst.resize(len, 0);
                view.subarray(start as u32, end as u32).copy_to(dst);
                return Ok(());
            }
            HttpRangeDecision::RetryAfterHead => {
                // Cold CDN edge returned 200 OK instead of 206 Partial Content for a large
                // archive: do not consume the body; prime with HEAD and retry Range once.
                let _ = send_http_head(url);
                primed.set(true);
            }
            HttpRangeDecision::Reject(reason) => {
                return Err(io::Error::other(format!(
                    "HTTP range request for '{url}' ({range_header}, status={status}): {reason}"
                )));
            }
        }
    }

    Err(io::Error::other(format!(
        "HTTP range request for '{url}' ({range_header}) failed after retry"
    )))
}

/// On-demand archive source that reads each entry in a single slice/range operation without ever
/// loading the surrounding `*_body.bin` into WASM memory.
pub struct WebArchiveSource {
    index: ArchiveIndex,
    backing: WebBacking,
    seed: String,
    decoder: MzsDecoder,
    reader_sync: Option<FileReaderSync>,
    // Reused scratch buffer for compressed `mzs\0` / `mdf\0` entry payloads.
    raw_scratch: Vec<u8>,
    // Reused scratch string for `entry_name + suffix` key derivation.
    name_scratch: String,
}

impl MountedArchiveSource for WebArchiveSource {
    #[inline]
    fn index(&self) -> &ArchiveIndex {
        &self.index
    }

    fn read_entry_into(&mut self, entry_name: &str, out: &mut Vec<u8>) -> HostResult<()> {
        let entry = self
            .index
            .get(entry_name)?
            .ok_or_else(|| HostError::FileNotFound(entry_name.to_owned()))?;
        out.clear();
        if entry.size == 0 {
            return Ok(());
        }
        let spec =
            ByteSliceSpec::checked(entry.offset, entry.size, self.backing.len()).map_err(|e| {
                HostError::Io(io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
            })?;

        self.backing
            .read_slice_into(spec, &mut self.reader_sync, &mut self.raw_scratch)?;

        if self.raw_scratch.len() >= 4 {
            let magic = [
                self.raw_scratch[0],
                self.raw_scratch[1],
                self.raw_scratch[2],
                self.raw_scratch[3],
            ];
            if magic == MAGIC_MZS || magic == MAGIC_MDF {
                self.index
                    .decrypt_name_into(entry_name, &mut self.name_scratch);
                self.decoder
                    .decompress(&self.raw_scratch, &self.seed, &self.name_scratch, out)?;
                return Ok(());
            }
        }

        // Unwrapped entry (e.g. plain `PSB\0` audio): copy directly into `out`.
        out.extend_from_slice(&self.raw_scratch);
        Ok(())
    }
}

/// Buffered `Read + Seek` stream over a [`WebBacking`] (used for loose files via `open_raw_stream`).
struct WebRangeReadSeek {
    backing: WebBacking,
    reader_sync: Option<FileReaderSync>,
    pos: u64,
    buf: Vec<u8>,
    buf_start: u64,
    buf_len: usize,
}

impl WebRangeReadSeek {
    fn new(backing: WebBacking) -> Self {
        Self {
            backing,
            reader_sync: None,
            pos: 0,
            buf: Vec::new(),
            buf_start: 0,
            buf_len: 0,
        }
    }
}

impl Read for WebRangeReadSeek {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let total = self.backing.len();
        if self.pos >= total {
            return Ok(0);
        }

        let buf_end = self.buf_start.saturating_add(self.buf_len as u64);
        if self.pos < self.buf_start || self.pos >= buf_end {
            let remaining = total - self.pos;
            let want = remaining
                .min(STREAM_WINDOW_BYTES as u64)
                .max(out.len() as u64)
                .min(remaining);
            let spec = ByteSliceSpec::checked(self.pos, want, total)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
            self.backing
                .read_slice_into(spec, &mut self.reader_sync, &mut self.buf)?;
            self.buf_start = self.pos;
            self.buf_len = self.buf.len();
        }

        let off = (self.pos - self.buf_start) as usize;
        let avail = self.buf_len.saturating_sub(off);
        let n = avail.min(out.len());
        out[..n].copy_from_slice(&self.buf[off..off + n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for WebRangeReadSeek {
    fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
        let total = self.backing.len() as i128;
        let target: i128 = match style {
            SeekFrom::Start(n) => i128::from(n),
            SeekFrom::Current(d) => i128::from(self.pos) + i128::from(d),
            SeekFrom::End(d) => total + i128::from(d),
        };
        if target < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "seek before start of stream",
            ));
        }
        self.pos = target as u64;
        Ok(self.pos)
    }
}

/// Hybrid WebAssembly [`ArchiveProvider`] unifying preloaded small files, local `File` handles,
/// and HTTP Range 206 streaming archives.
#[derive(Default)]
pub struct WebArchiveProvider {
    entries: HashMap<String, WebBacking>,
}

impl WebArchiveProvider {
    /// Creates an empty provider.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a preloaded file buffer (used for small `*_info.psb.m` and bootstrap archives).
    pub fn insert_preloaded(&mut self, rel_path: &str, data: Arc<[u8]>) {
        self.entries.insert(
            normalize_web_data_path(rel_path),
            WebBacking::Preloaded(data),
        );
    }

    /// Registers a local user-selected `File` handle for on-demand slice reads.
    pub fn insert_local_file(&mut self, rel_path: &str, file: File) {
        let size = file.size().max(0.0) as u64;
        self.entries.insert(
            normalize_web_data_path(rel_path),
            WebBacking::LocalFile { file, size },
        );
    }

    /// Registers a remote HTTP pack file for on-demand `Range: bytes=start-end` streaming.
    pub fn insert_http_range(&mut self, rel_path: &str, url: String, size: u64, primed: bool) {
        self.entries.insert(
            normalize_web_data_path(rel_path),
            WebBacking::HttpRange {
                url,
                size,
                primed: Rc::new(Cell::new(primed)),
            },
        );
    }

    fn lookup(&self, rel_path: &str) -> Option<&WebBacking> {
        let key = normalize_web_data_path(rel_path);
        self.entries.get(&key)
    }
}

impl ArchiveProvider for WebArchiveProvider {
    fn open_archive(
        &self,
        info_path: &str,
        body_path: &str,
        seed: &str,
    ) -> HostResult<Box<dyn MountedArchiveSource>> {
        let info_backing = self
            .lookup(info_path)
            .ok_or_else(|| HostError::FileNotFound(info_path.to_owned()))?;
        let body_backing = self
            .lookup(body_path)
            .ok_or_else(|| HostError::FileNotFound(body_path.to_owned()))?;

        let info_len = info_backing.len();
        let spec = ByteSliceSpec::checked(0, info_len, info_len).map_err(|e| {
            HostError::Io(io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
        })?;
        let mut info_bytes = Vec::new();
        let mut reader_sync = None;
        info_backing.read_slice_into(spec, &mut reader_sync, &mut info_bytes)?;

        let norm_info = normalize_web_data_path(info_path);
        let info_filename = norm_info.rsplit('/').next().unwrap_or(&norm_info);
        let mut decoder = MzsDecoder::new();
        let index =
            ArchiveIndex::parse_with_decoder(&mut decoder, &info_bytes, seed, info_filename)?;

        Ok(Box::new(WebArchiveSource {
            index,
            backing: body_backing.clone(),
            seed: seed.to_owned(),
            decoder,
            reader_sync,
            raw_scratch: Vec::new(),
            name_scratch: String::new(),
        }))
    }

    fn read_raw_file(&self, rel_path: &str) -> HostResult<Option<Arc<[u8]>>> {
        let Some(backing) = self.lookup(rel_path) else {
            return Ok(None);
        };
        if let WebBacking::Preloaded(bytes) = backing {
            return Ok(Some(Arc::clone(bytes)));
        }
        let size = backing.len();
        let spec = ByteSliceSpec::checked(0, size, size).map_err(|e| {
            HostError::Io(io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
        })?;
        let mut buf = Vec::new();
        let mut reader_sync = None;
        backing.read_slice_into(spec, &mut reader_sync, &mut buf)?;
        Ok(Some(Arc::from(buf.into_boxed_slice())))
    }

    fn exists_raw_file(&self, rel_path: &str) -> bool {
        self.lookup(rel_path).is_some()
    }

    fn raw_file_size(&self, rel_path: &str) -> Option<u64> {
        self.lookup(rel_path).map(WebBacking::len)
    }

    fn open_raw_stream(&self, rel_path: &str) -> HostResult<Option<Box<dyn ReadSeek>>> {
        let Some(backing) = self.lookup(rel_path) else {
            return Ok(None);
        };
        Ok(Some(Box::new(WebRangeReadSeek::new(backing.clone()))))
    }
}
