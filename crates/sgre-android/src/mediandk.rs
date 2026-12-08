//! Hardware-accelerated Android WebM (VP9 + Opus) decoder via pure C FFI against
//! `libmediandk.so`.
//!
//! Links only API 21 symbols (`AMediaExtractor`, `AMediaCodec`, `AMediaFormat`) with plain C
//! string format keys so linking against NDK API 26 (`min_sdk = 26`) requires zero Java/JNI
//! overhead. On Android API 28+ (Android 9 through 16+), dynamically resolves `AMediaDataSource_*`
//! and `AMediaExtractor_setDataSourceCustom` via `libc::dlsym` to stream:
//! - Remote decrypted WebM files (`<pack_url>/<movie_path>?v=<sha256>`) over HTTP 206 Range via
//!   [`HttpRangeStream`].
//! - Local encrypted `movie/*.webm` files on-the-fly via [`MkvDecryptKey`] without writing any
//!   decrypted bytes to disk.
//!
//! On API 26-27 (or servers without HTTP Range support), falls back cleanly to streaming into an
//! unlinked temp file passed to `AMediaExtractor_setDataSourceFd`.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs::File;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::os::fd::AsRawFd as _;
use std::path::PathBuf;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use m2_archive::MkvDecryptKey;
use m2_audio::PcmRingProducer;

use crate::http_vfs::{HttpRangeStream, download_url_to_temp_file};
use crate::yuv::{
    SurfaceLayout, Yuv420Frame, mixdown_f32_le_to_stereo, mixdown_i16_le_to_stereo,
    unpack_i420_to_i420, unpack_nv12_to_i420,
};

type MediaStatus = i32;
const AMEDIA_OK: MediaStatus = 0;

const AMEDIAEXTRACTOR_SAMPLE_FLAG_SYNC: u32 = 1;
const AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC: c_int = 0;

const AMEDIACODEC_BUFFER_FLAG_KEY_FRAME: u32 = 1;
const AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM: u32 = 4;

const AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED: isize = -3;
const AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED: isize = -2;
const AMEDIACODEC_INFO_TRY_AGAIN_LATER: isize = -1;

/// 2 MiB minimum input buffer size for 1080p VP9 keyframes on MediaTek/Qualcomm Codec2 decoders.
const MIN_VIDEO_MAX_INPUT_SIZE: i32 = 2 * 1024 * 1024;

// Android MediaCodecInfo.CodecCapabilities color formats.
const COLOR_FORMAT_YUV420_PLANAR: i32 = 19;
const COLOR_FORMAT_YUV420_PACKED_PLANAR: i32 = 20;
const COLOR_FORMAT_YUV420_SEMI_PLANAR: i32 = 21;
const COLOR_FORMAT_YUV420_FLEXIBLE: i32 = 2_135_033_992; // 0x7F420888

// Android AudioFormat PCM encodings.
const ENCODING_PCM_16BIT: i32 = 2;
const ENCODING_PCM_FLOAT: i32 = 4;

#[repr(C)]
struct AMediaExtractor {
    _private: [u8; 0],
}

#[repr(C)]
struct AMediaDataSource {
    _private: [u8; 0],
}

#[repr(C)]
struct AMediaCodec {
    _private: [u8; 0],
}

#[repr(C)]
struct AMediaFormat {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Default)]
struct AMediaCodecBufferInfo {
    offset: i32,
    size: i32,
    presentation_time_us: i64,
    flags: u32,
}

#[link(name = "mediandk")]
unsafe extern "C" {
    fn AMediaExtractor_new() -> *mut AMediaExtractor;
    fn AMediaExtractor_delete(ex: *mut AMediaExtractor) -> MediaStatus;
    fn AMediaExtractor_setDataSourceFd(
        ex: *mut AMediaExtractor,
        fd: c_int,
        offset: libc::off64_t,
        length: libc::off64_t,
    ) -> MediaStatus;
    fn AMediaExtractor_getTrackCount(ex: *mut AMediaExtractor) -> usize;
    fn AMediaExtractor_getTrackFormat(ex: *mut AMediaExtractor, idx: usize) -> *mut AMediaFormat;
    fn AMediaExtractor_selectTrack(ex: *mut AMediaExtractor, idx: usize) -> MediaStatus;
    fn AMediaExtractor_readSampleData(
        ex: *mut AMediaExtractor,
        buffer: *mut u8,
        capacity: usize,
    ) -> libc::ssize_t;
    fn AMediaExtractor_getSampleFlags(ex: *mut AMediaExtractor) -> u32;
    fn AMediaExtractor_getSampleTrackIndex(ex: *mut AMediaExtractor) -> c_int;
    fn AMediaExtractor_getSampleTime(ex: *mut AMediaExtractor) -> i64;
    fn AMediaExtractor_advance(ex: *mut AMediaExtractor) -> bool;
    fn AMediaExtractor_seekTo(
        ex: *mut AMediaExtractor,
        seek_pos_us: i64,
        mode: c_int,
    ) -> MediaStatus;

    fn AMediaCodec_createDecoderByType(mime_type: *const c_char) -> *mut AMediaCodec;
    fn AMediaCodec_delete(codec: *mut AMediaCodec) -> MediaStatus;
    fn AMediaCodec_configure(
        codec: *mut AMediaCodec,
        format: *const AMediaFormat,
        surface: *mut c_void,
        crypto: *mut c_void,
        flags: u32,
    ) -> MediaStatus;
    fn AMediaCodec_start(codec: *mut AMediaCodec) -> MediaStatus;
    fn AMediaCodec_stop(codec: *mut AMediaCodec) -> MediaStatus;
    fn AMediaCodec_flush(codec: *mut AMediaCodec) -> MediaStatus;
    fn AMediaCodec_getInputBuffer(
        codec: *mut AMediaCodec,
        idx: usize,
        out_size: *mut usize,
    ) -> *mut u8;
    fn AMediaCodec_getOutputBuffer(
        codec: *mut AMediaCodec,
        idx: usize,
        out_size: *mut usize,
    ) -> *mut u8;
    fn AMediaCodec_dequeueInputBuffer(codec: *mut AMediaCodec, timeout_us: i64) -> libc::ssize_t;
    fn AMediaCodec_queueInputBuffer(
        codec: *mut AMediaCodec,
        idx: usize,
        offset: libc::off_t,
        size: usize,
        time: u64,
        flags: u32,
    ) -> MediaStatus;
    fn AMediaCodec_dequeueOutputBuffer(
        codec: *mut AMediaCodec,
        info: *mut AMediaCodecBufferInfo,
        timeout_us: i64,
    ) -> libc::ssize_t;
    fn AMediaCodec_getOutputFormat(codec: *mut AMediaCodec) -> *mut AMediaFormat;
    fn AMediaCodec_releaseOutputBuffer(
        codec: *mut AMediaCodec,
        idx: usize,
        render: bool,
    ) -> MediaStatus;

    fn AMediaFormat_delete(fmt: *mut AMediaFormat) -> MediaStatus;
    fn AMediaFormat_getInt32(fmt: *mut AMediaFormat, name: *const c_char, out: *mut i32) -> bool;
    fn AMediaFormat_getInt64(fmt: *mut AMediaFormat, name: *const c_char, out: *mut i64) -> bool;
    fn AMediaFormat_getString(
        fmt: *mut AMediaFormat,
        name: *const c_char,
        out: *mut *const c_char,
    ) -> bool;
    fn AMediaFormat_setInt32(fmt: *mut AMediaFormat, name: *const c_char, value: i32);
}

// --- Runtime-resolved API 28+ AMediaDataSource symbols ---

type AMediaDataSourceReadAt =
    unsafe extern "C" fn(*mut c_void, libc::off64_t, *mut c_void, usize) -> libc::ssize_t;
type AMediaDataSourceGetSize = unsafe extern "C" fn(*mut c_void) -> libc::ssize_t;
type AMediaDataSourceClose = unsafe extern "C" fn(*mut c_void);

#[derive(Clone, Copy)]
struct DataSourceApi {
    new: unsafe extern "C" fn() -> *mut AMediaDataSource,
    delete: unsafe extern "C" fn(*mut AMediaDataSource),
    set_userdata: unsafe extern "C" fn(*mut AMediaDataSource, *mut c_void),
    set_read_at: unsafe extern "C" fn(*mut AMediaDataSource, AMediaDataSourceReadAt),
    set_get_size: unsafe extern "C" fn(*mut AMediaDataSource, AMediaDataSourceGetSize),
    set_close: unsafe extern "C" fn(*mut AMediaDataSource, AMediaDataSourceClose),
    set_data_source_custom:
        unsafe extern "C" fn(*mut AMediaExtractor, *mut AMediaDataSource) -> MediaStatus,
}

fn data_source_api() -> Option<&'static DataSourceApi> {
    static API: OnceLock<Option<DataSourceApi>> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: `libmediandk.so` is already linked; dlopen handle stays alive for process life.
        unsafe {
            let handle = libc::dlopen(c"libmediandk.so".as_ptr(), libc::RTLD_LAZY);
            let lookup = |sym: &CStr| -> *mut c_void {
                let p = if !handle.is_null() {
                    libc::dlsym(handle, sym.as_ptr())
                } else {
                    ptr::null_mut()
                };
                if !p.is_null() {
                    p
                } else {
                    libc::dlsym(libc::RTLD_DEFAULT, sym.as_ptr())
                }
            };

            let p_new = lookup(c"AMediaDataSource_new");
            let p_delete = lookup(c"AMediaDataSource_delete");
            let p_set_userdata = lookup(c"AMediaDataSource_setUserdata");
            let p_set_read_at = lookup(c"AMediaDataSource_setReadAt");
            let p_set_get_size = lookup(c"AMediaDataSource_setGetSize");
            let p_set_close = lookup(c"AMediaDataSource_setClose");
            let p_set_custom = lookup(c"AMediaExtractor_setDataSourceCustom");

            if p_new.is_null()
                || p_delete.is_null()
                || p_set_userdata.is_null()
                || p_set_read_at.is_null()
                || p_set_get_size.is_null()
                || p_set_close.is_null()
                || p_set_custom.is_null()
            {
                return None;
            }

            Some(DataSourceApi {
                new: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn() -> *mut AMediaDataSource,
                >(p_new),
                delete: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut AMediaDataSource),
                >(p_delete),
                set_userdata: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut AMediaDataSource, *mut c_void),
                >(p_set_userdata),
                set_read_at: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut AMediaDataSource, AMediaDataSourceReadAt),
                >(p_set_read_at),
                set_get_size: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut AMediaDataSource, AMediaDataSourceGetSize),
                >(p_set_get_size),
                set_close: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut AMediaDataSource, AMediaDataSourceClose),
                >(p_set_close),
                set_data_source_custom: std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(
                        *mut AMediaExtractor,
                        *mut AMediaDataSource,
                    ) -> MediaStatus,
                >(p_set_custom),
            })
        }
    })
    .as_ref()
}

/// Polymorphic byte source backing `AMediaDataSource`.
enum CustomStream {
    Http(HttpRangeStream),
    LocalEncrypted {
        file: Mutex<File>,
        // Boxed so the enum does not bloat the HTTP variant by 4 KiB.
        key: Box<MkvDecryptKey>,
        size: u64,
        closed: Arc<AtomicBool>,
    },
}

impl CustomStream {
    fn total_size(&self) -> u64 {
        match self {
            Self::Http(h) => h.total_size(),
            Self::LocalEncrypted { size, .. } => *size,
        }
    }

    fn close(&self) {
        match self {
            Self::Http(h) => h.close(),
            Self::LocalEncrypted { closed, .. } => closed.store(true, Ordering::Release),
        }
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<usize> {
        match self {
            Self::Http(h) => h.read_at(offset, dst),
            Self::LocalEncrypted {
                file,
                key,
                size,
                closed,
            } => {
                if closed.load(Ordering::Acquire) {
                    bail!("closed");
                }
                if offset >= *size || dst.is_empty() {
                    return Ok(0);
                }
                let want = dst.len().min((*size - offset) as usize);
                let mut f = file.lock().unwrap_or_else(|e| e.into_inner());
                f.seek(SeekFrom::Start(offset))?;
                let mut total = 0usize;
                while total < want {
                    let n = f.read(&mut dst[total..want])?;
                    if n == 0 {
                        break;
                    }
                    key.decrypt_at(offset + total as u64, &mut dst[total..total + n]);
                    total += n;
                }
                Ok(total)
            }
        }
    }
}

unsafe extern "C" fn ds_read_at(
    userdata: *mut c_void,
    offset: libc::off64_t,
    buffer: *mut c_void,
    size: usize,
) -> libc::ssize_t {
    if size == 0 {
        return 0;
    }
    if userdata.is_null() || buffer.is_null() || offset < 0 {
        return -1;
    }
    // SAFETY: `userdata` is a valid `CustomStream` kept alive until after `AMediaExtractor_delete`.
    let stream = unsafe { &*(userdata as *const CustomStream) };
    // SAFETY: `buffer` is writable for `size` bytes per NDK `AMediaDataSourceReadAt` contract.
    let dst = unsafe { std::slice::from_raw_parts_mut(buffer.cast::<u8>(), size) };
    match stream.read_at(offset as u64, dst) {
        Ok(0) => -1,
        Ok(n) => libc::ssize_t::try_from(n).unwrap_or(-1),
        Err(_) => -1,
    }
}

unsafe extern "C" fn ds_get_size(userdata: *mut c_void) -> libc::ssize_t {
    if userdata.is_null() {
        return -1;
    }
    // SAFETY: `userdata` is a valid `CustomStream`.
    let stream = unsafe { &*(userdata as *const CustomStream) };
    libc::ssize_t::try_from(stream.total_size()).unwrap_or(-1)
}

unsafe extern "C" fn ds_close(userdata: *mut c_void) {
    if userdata.is_null() {
        return;
    }
    // SAFETY: `userdata` is a valid `CustomStream`.
    let stream = unsafe { &*(userdata as *const CustomStream) };
    stream.close();
}

struct CustomDataSourceGuard {
    api: &'static DataSourceApi,
    ds: NonNull<AMediaDataSource>,
    stream: *mut CustomStream,
}

impl CustomDataSourceGuard {
    fn new(api: &'static DataSourceApi, stream: CustomStream) -> Result<Self> {
        // SAFETY: Allocates empty `AMediaDataSource`.
        let ds_ptr = unsafe { (api.new)() };
        let ds = NonNull::new(ds_ptr).ok_or_else(|| anyhow!("AMediaDataSource_new failed"))?;
        let raw_stream = Box::into_raw(Box::new(stream));
        // SAFETY: Valid `AMediaDataSource*` and stable boxed `CustomStream` pointer.
        unsafe {
            (api.set_userdata)(ds.as_ptr(), raw_stream.cast());
            (api.set_read_at)(ds.as_ptr(), ds_read_at);
            (api.set_get_size)(ds.as_ptr(), ds_get_size);
            (api.set_close)(ds.as_ptr(), ds_close);
        }
        Ok(Self {
            api,
            ds,
            stream: raw_stream,
        })
    }

    fn as_ptr(&self) -> *mut AMediaDataSource {
        self.ds.as_ptr()
    }
}

impl Drop for CustomDataSourceGuard {
    fn drop(&mut self) {
        // SAFETY: `ExtractorGuard` is declared before `CustomDataSourceGuard` and drops first.
        unsafe {
            (&*self.stream).close();
            (self.api.delete)(self.ds.as_ptr());
            drop(Box::from_raw(self.stream));
        }
    }
}

struct FormatGuard(NonNull<AMediaFormat>);

impl FormatGuard {
    fn from_raw(ptr: *mut AMediaFormat) -> Option<Self> {
        NonNull::new(ptr).map(Self)
    }

    fn as_ptr(&self) -> *mut AMediaFormat {
        self.0.as_ptr()
    }

    fn get_i32(&self, key: &CStr) -> Option<i32> {
        let mut out = 0i32;
        // SAFETY: Valid `AMediaFormat*` and NUL-terminated key.
        unsafe { AMediaFormat_getInt32(self.as_ptr(), key.as_ptr(), &mut out) }.then_some(out)
    }

    fn get_i64(&self, key: &CStr) -> Option<i64> {
        let mut out = 0i64;
        // SAFETY: Valid `AMediaFormat*` and NUL-terminated key.
        unsafe { AMediaFormat_getInt64(self.as_ptr(), key.as_ptr(), &mut out) }.then_some(out)
    }

    fn set_i32(&self, key: &CStr, value: i32) {
        // SAFETY: Valid `AMediaFormat*` and NUL-terminated key.
        unsafe { AMediaFormat_setInt32(self.as_ptr(), key.as_ptr(), value) };
    }

    fn get_string(&self, key: &CStr) -> Option<String> {
        let mut out: *const c_char = ptr::null();
        // SAFETY: Valid `AMediaFormat*` and NUL-terminated key.
        let ok = unsafe { AMediaFormat_getString(self.as_ptr(), key.as_ptr(), &mut out) };
        if !ok || out.is_null() {
            return None;
        }
        // SAFETY: Valid C string owned by `AMediaFormat`.
        Some(
            unsafe { CStr::from_ptr(out) }
                .to_string_lossy()
                .into_owned(),
        )
    }
}

impl Drop for FormatGuard {
    fn drop(&mut self) {
        // SAFETY: Owned `AMediaFormat*`.
        unsafe {
            let _ = AMediaFormat_delete(self.as_ptr());
        }
    }
}

struct ExtractorGuard(NonNull<AMediaExtractor>);

impl ExtractorGuard {
    fn new() -> Result<Self> {
        // SAFETY: Allocates `AMediaExtractor`.
        let ptr = unsafe { AMediaExtractor_new() };
        NonNull::new(ptr)
            .map(Self)
            .ok_or_else(|| anyhow!("AMediaExtractor_new failed"))
    }

    fn as_ptr(&self) -> *mut AMediaExtractor {
        self.0.as_ptr()
    }
}

impl Drop for ExtractorGuard {
    fn drop(&mut self) {
        // SAFETY: Owned `AMediaExtractor*`.
        unsafe {
            let _ = AMediaExtractor_delete(self.as_ptr());
        }
    }
}

struct CodecGuard {
    ptr: NonNull<AMediaCodec>,
    started: bool,
}

impl CodecGuard {
    fn create_decoder(mime: &str) -> Result<Self> {
        let c_mime = CString::new(mime)?;
        // SAFETY: `c_mime` is NUL-terminated.
        let ptr = unsafe { AMediaCodec_createDecoderByType(c_mime.as_ptr()) };
        NonNull::new(ptr)
            .map(|ptr| Self {
                ptr,
                started: false,
            })
            .ok_or_else(|| anyhow!("no Android MediaCodec decoder for {mime}"))
    }

    fn as_ptr(&self) -> *mut AMediaCodec {
        self.ptr.as_ptr()
    }

    fn start(&mut self) -> Result<()> {
        // SAFETY: Configured `AMediaCodec*`.
        check_status("AMediaCodec_start", unsafe {
            AMediaCodec_start(self.as_ptr())
        })?;
        self.started = true;
        Ok(())
    }
}

impl Drop for CodecGuard {
    fn drop(&mut self) {
        // SAFETY: Stop if started, then delete codec to release hardware session.
        unsafe {
            if self.started {
                let _ = AMediaCodec_stop(self.as_ptr());
            }
            let _ = AMediaCodec_delete(self.as_ptr());
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct VideoOutputFormat {
    height: usize,
    stride: usize,
    slice_height: usize,
    crop_left: usize,
    crop_top: usize,
    crop_width: usize,
    crop_height: usize,
    color_format: i32,
}

impl VideoOutputFormat {
    fn from_media_format(fmt: &FormatGuard) -> Self {
        let width = fmt.get_i32(c"width").unwrap_or(0).max(0) as usize;
        let height = fmt.get_i32(c"height").unwrap_or(0).max(0) as usize;
        let stride = fmt
            .get_i32(c"stride")
            .filter(|&v| v > 0)
            .map_or(width, |v| v as usize)
            .max(width);
        let slice_height = fmt
            .get_i32(c"slice-height")
            .filter(|&v| v > 0)
            .map_or(height, |v| v as usize)
            .max(height);

        let crop_left = fmt.get_i32(c"crop-left").unwrap_or(0).max(0) as usize;
        let crop_top = fmt.get_i32(c"crop-top").unwrap_or(0).max(0) as usize;
        let crop_width = match fmt.get_i32(c"crop-right") {
            Some(right) if right >= crop_left as i32 => (right as usize - crop_left + 1).min(width),
            _ => width.saturating_sub(crop_left),
        };
        let crop_height = match fmt.get_i32(c"crop-bottom") {
            Some(bottom) if bottom >= crop_top as i32 => {
                (bottom as usize - crop_top + 1).min(height)
            }
            _ => height.saturating_sub(crop_top),
        };
        let color_format = fmt
            .get_i32(c"color-format")
            .unwrap_or(COLOR_FORMAT_YUV420_SEMI_PLANAR);

        Self {
            height,
            stride,
            slice_height,
            crop_left,
            crop_top,
            crop_width: crop_width & !1,
            crop_height: crop_height & !1,
            color_format,
        }
    }

    fn is_planar_i420(&self) -> bool {
        matches!(
            self.color_format,
            COLOR_FORMAT_YUV420_PLANAR | COLOR_FORMAT_YUV420_PACKED_PLANAR
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct AudioOutputFormat {
    channels: u16,
    pcm_encoding: i32,
}

/// Source descriptor for opening a WebM video on Android `libmediandk.so`.
pub enum AndroidMovieSource {
    /// Decrypted WebM served over HTTP(S) (`<pack_url>/<movie_path>?v=<sha256>`).
    Url(String),
    /// Local encrypted SGRE `movie/*.webm` file decrypted on the fly via `MkvDecryptKey`.
    LocalEncrypted {
        path: PathBuf,
        seed: String,
        rel_name: String,
    },
}

/// Event emitted from the background MediaNDK decoder thread to the main render loop.
pub enum DecoderEvent {
    Frame {
        frame: Yuv420Frame,
        duration_ms: f64,
    },
    Looped,
    Ended,
    Failed(String),
}

/// Running background `AMediaExtractor` + `AMediaCodec` VP9/Opus decoder thread.
pub struct AndroidMovieWorker {
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    events_rx: Option<Receiver<DecoderEvent>>,
    recycle_tx: SyncSender<Yuv420Frame>,
    handle: Option<JoinHandle<()>>,
}

impl AndroidMovieWorker {
    /// Spawns a background MediaNDK decoder for `source`.
    ///
    /// Decoded stereo `f32` PCM samples from Opus tracks are pushed directly into
    /// `audio_producer` (48 kHz stereo); decoded video frames arrive on [`Self::try_recv`].
    pub fn spawn(
        source: AndroidMovieSource,
        looping: bool,
        audio_producer: Option<PcmRingProducer>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let (events_tx, events_rx) = mpsc::sync_channel::<DecoderEvent>(4);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<Yuv420Frame>(4);

        let bg_stop = Arc::clone(&stop);
        let bg_paused = Arc::clone(&paused);
        let handle = thread::Builder::new()
            .name("mediandk-vp9".into())
            .spawn(move || {
                if let Err(err) = run_decoder_loop(
                    source,
                    looping,
                    audio_producer,
                    bg_stop,
                    bg_paused,
                    &events_tx,
                    &recycle_rx,
                ) {
                    tracing::warn!(%err, "Android MediaNDK movie playback failed");
                    let _ = events_tx.send(DecoderEvent::Failed(err.to_string()));
                }
            })
            .ok();

        Self {
            stop,
            paused,
            events_rx: Some(events_rx),
            recycle_tx,
            handle,
        }
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Release);
    }

    pub fn try_recv(&self) -> Result<DecoderEvent, TryRecvError> {
        match &self.events_rx {
            Some(rx) => rx.try_recv(),
            None => Err(TryRecvError::Disconnected),
        }
    }

    /// Returns a previously consumed [`Yuv420Frame`] buffer back to the decoder thread for reuse.
    pub fn recycle(&self, frame: Yuv420Frame) {
        let _ = self.recycle_tx.try_send(frame);
    }
}

impl Drop for AndroidMovieWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        // Drop receiver first so any blocked `events_tx.send` unblocks immediately.
        self.events_rx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct MediaNdkSession {
    // Field drop order is safety-critical:
    // 1. codecs stop/delete, 2. extractor deletes, 3. custom data source frees, 4. temp file closes.
    video_codec: CodecGuard,
    audio_codec: Option<CodecGuard>,
    extractor: ExtractorGuard,
    _custom_source: Option<CustomDataSourceGuard>,
    _temp_file: Option<File>,
    video_track: usize,
    audio_track: Option<usize>,
    video_fmt: VideoOutputFormat,
    audio_fmt: AudioOutputFormat,
    duration_ms: f64,
    extractor_eof: bool,
    video_eos_in: bool,
    audio_eos_in: bool,
    video_eos_out: bool,
    audio_eos_out: bool,
}

impl MediaNdkSession {
    fn open(
        source: &AndroidMovieSource,
        decode_audio: bool,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self> {
        let (extractor, custom_source, temp_file) = open_extractor(source, cancel)?;

        // SAFETY: Valid `AMediaExtractor*`.
        let track_count = unsafe { AMediaExtractor_getTrackCount(extractor.as_ptr()) };
        let mut video_track: Option<(usize, String)> = None;
        let mut audio_track: Option<(usize, String)> = None;

        for idx in 0..track_count {
            // SAFETY: `idx < track_count`.
            let Some(fmt) = FormatGuard::from_raw(unsafe {
                AMediaExtractor_getTrackFormat(extractor.as_ptr(), idx)
            }) else {
                continue;
            };
            if let Some(mime) = fmt.get_string(c"mime") {
                if mime.starts_with("video/") && video_track.is_none() {
                    video_track = Some((idx, mime));
                } else if mime.starts_with("audio/") && audio_track.is_none() {
                    audio_track = Some((idx, mime));
                }
            }
        }

        let (v_idx, v_mime) = video_track.ok_or_else(|| anyhow!("no video track in WebM"))?;
        // SAFETY: Valid track index.
        check_status("AMediaExtractor_selectTrack(video)", unsafe {
            AMediaExtractor_selectTrack(extractor.as_ptr(), v_idx)
        })?;
        let video_codec = configure_and_start_video_codec(&extractor, v_idx, &v_mime)?;

        // SAFETY: Valid track index.
        let initial_vfmt = FormatGuard::from_raw(unsafe {
            AMediaExtractor_getTrackFormat(extractor.as_ptr(), v_idx)
        })
        .ok_or_else(|| anyhow!("AMediaExtractor_getTrackFormat(video) returned null"))?;
        let duration_ms = initial_vfmt
            .get_i64(c"durationUs")
            .filter(|&us| us > 0)
            .map_or(0.0, |us| (us as f64) / 1000.0);
        let video_fmt = VideoOutputFormat::from_media_format(&initial_vfmt);

        let mut audio_codec = None;
        let mut selected_audio_track = None;
        let mut audio_fmt = AudioOutputFormat {
            channels: 2,
            pcm_encoding: ENCODING_PCM_16BIT,
        };

        if decode_audio && let Some((a_idx, a_mime)) = audio_track {
            // SAFETY: Valid audio track index.
            if let Some(a_fmt_guard) = FormatGuard::from_raw(unsafe {
                AMediaExtractor_getTrackFormat(extractor.as_ptr(), a_idx)
            }) {
                let channels = a_fmt_guard
                    .get_i32(c"channel-count")
                    .unwrap_or(2)
                    .clamp(1, 8) as u16;
                let pcm_encoding = a_fmt_guard
                    .get_i32(c"pcm-encoding")
                    .unwrap_or(ENCODING_PCM_16BIT);
                if let Ok(mut codec) = CodecGuard::create_decoder(&a_mime) {
                    // SAFETY: Valid codec and format pointers.
                    let cfg = unsafe {
                        AMediaCodec_configure(
                            codec.as_ptr(),
                            a_fmt_guard.as_ptr(),
                            ptr::null_mut(),
                            ptr::null_mut(),
                            0,
                        )
                    };
                    if cfg == AMEDIA_OK && codec.start().is_ok() {
                        // SAFETY: Valid audio track index.
                        let sel = unsafe { AMediaExtractor_selectTrack(extractor.as_ptr(), a_idx) };
                        if sel == AMEDIA_OK {
                            audio_codec = Some(codec);
                            selected_audio_track = Some(a_idx);
                            audio_fmt = AudioOutputFormat {
                                channels,
                                pcm_encoding,
                            };
                        }
                    }
                }
            }
        }

        let has_audio = audio_codec.is_some();
        tracing::info!(
            video_mime = %v_mime,
            width = video_fmt.crop_width,
            height = video_fmt.crop_height,
            duration_ms,
            has_audio,
            "Android MediaNDK WebM decoder opened"
        );

        Ok(Self {
            video_codec,
            audio_codec,
            extractor,
            _custom_source: custom_source,
            _temp_file: temp_file,
            video_track: v_idx,
            audio_track: selected_audio_track,
            video_fmt,
            audio_fmt,
            duration_ms,
            extractor_eof: false,
            video_eos_in: false,
            audio_eos_in: !has_audio,
            video_eos_out: false,
            audio_eos_out: !has_audio,
        })
    }

    fn seek_start(&mut self) -> Result<()> {
        // SAFETY: Valid extractor and started codecs.
        check_status("AMediaExtractor_seekTo", unsafe {
            AMediaExtractor_seekTo(
                self.extractor.as_ptr(),
                0,
                AMEDIAEXTRACTOR_SEEK_PREVIOUS_SYNC,
            )
        })?;
        check_status("AMediaCodec_flush(video)", unsafe {
            AMediaCodec_flush(self.video_codec.as_ptr())
        })?;
        if let Some(audio) = &self.audio_codec {
            check_status("AMediaCodec_flush(audio)", unsafe {
                AMediaCodec_flush(audio.as_ptr())
            })?;
        }
        let has_audio = self.audio_codec.is_some();
        self.extractor_eof = false;
        self.video_eos_in = false;
        self.audio_eos_in = !has_audio;
        self.video_eos_out = false;
        self.audio_eos_out = !has_audio;
        Ok(())
    }

    fn feed_inputs(&mut self) -> Result<()> {
        for _ in 0..4 {
            if self.extractor_eof {
                break;
            }
            // SAFETY: Valid `AMediaExtractor*`.
            let track = unsafe { AMediaExtractor_getSampleTrackIndex(self.extractor.as_ptr()) };
            if track < 0 {
                self.extractor_eof = true;
                break;
            }
            let track_usize = track as usize;
            let codec_ptr = if track_usize == self.video_track {
                self.video_codec.as_ptr()
            } else if Some(track_usize) == self.audio_track {
                match &self.audio_codec {
                    Some(c) => c.as_ptr(),
                    None => {
                        // SAFETY: Valid extractor.
                        unsafe { AMediaExtractor_advance(self.extractor.as_ptr()) };
                        continue;
                    }
                }
            } else {
                // SAFETY: Valid extractor.
                unsafe { AMediaExtractor_advance(self.extractor.as_ptr()) };
                continue;
            };

            // SAFETY: Non-blocking input dequeue.
            let in_idx = unsafe { AMediaCodec_dequeueInputBuffer(codec_ptr, 0) };
            if in_idx < 0 {
                break;
            }
            let mut buf_cap = 0usize;
            // SAFETY: `in_idx >= 0` was just dequeued.
            let buf_ptr =
                unsafe { AMediaCodec_getInputBuffer(codec_ptr, in_idx as usize, &mut buf_cap) };
            if buf_ptr.is_null() || buf_cap == 0 {
                bail!("AMediaCodec_getInputBuffer returned null");
            }
            // SAFETY: `buf_ptr` is writable for `buf_cap` bytes.
            let read = unsafe {
                AMediaExtractor_readSampleData(self.extractor.as_ptr(), buf_ptr, buf_cap)
            };
            if read < 0 {
                bail!("AMediaExtractor_readSampleData failed (read={read}, cap={buf_cap})");
            }
            // SAFETY: Valid extractor sample state.
            let pts_us = unsafe { AMediaExtractor_getSampleTime(self.extractor.as_ptr()) }.max(0);
            let sample_flags = unsafe { AMediaExtractor_getSampleFlags(self.extractor.as_ptr()) };
            let codec_flags = if (sample_flags & AMEDIAEXTRACTOR_SAMPLE_FLAG_SYNC) != 0 {
                AMEDIACODEC_BUFFER_FLAG_KEY_FRAME
            } else {
                0
            };
            // SAFETY: `in_idx` holds `read` bytes.
            check_status("AMediaCodec_queueInputBuffer", unsafe {
                AMediaCodec_queueInputBuffer(
                    codec_ptr,
                    in_idx as usize,
                    0,
                    read as usize,
                    pts_us as u64,
                    codec_flags,
                )
            })?;
            // SAFETY: Valid extractor.
            unsafe { AMediaExtractor_advance(self.extractor.as_ptr()) };
        }

        if self.extractor_eof {
            if !self.video_eos_in {
                // SAFETY: Valid video codec.
                let idx = unsafe { AMediaCodec_dequeueInputBuffer(self.video_codec.as_ptr(), 0) };
                if idx >= 0 {
                    check_status("AMediaCodec_queueInputBuffer(video eos)", unsafe {
                        AMediaCodec_queueInputBuffer(
                            self.video_codec.as_ptr(),
                            idx as usize,
                            0,
                            0,
                            0,
                            AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
                        )
                    })?;
                    self.video_eos_in = true;
                }
            }
            if !self.audio_eos_in
                && let Some(audio) = &self.audio_codec
            {
                // SAFETY: Valid audio codec.
                let idx = unsafe { AMediaCodec_dequeueInputBuffer(audio.as_ptr(), 0) };
                if idx >= 0 {
                    check_status("AMediaCodec_queueInputBuffer(audio eos)", unsafe {
                        AMediaCodec_queueInputBuffer(
                            audio.as_ptr(),
                            idx as usize,
                            0,
                            0,
                            0,
                            AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM,
                        )
                    })?;
                    self.audio_eos_in = true;
                }
            }
        }
        Ok(())
    }

    fn drain_video(&mut self, frame_out: &mut Yuv420Frame, timeout_us: i64) -> Result<bool> {
        let mut info = AMediaCodecBufferInfo::default();
        // SAFETY: Valid started video codec.
        let status = unsafe {
            AMediaCodec_dequeueOutputBuffer(self.video_codec.as_ptr(), &mut info, timeout_us)
        };
        match status {
            AMEDIACODEC_INFO_TRY_AGAIN_LATER | AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED => Ok(false),
            AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED => {
                // SAFETY: Valid video codec.
                if let Some(fmt) = FormatGuard::from_raw(unsafe {
                    AMediaCodec_getOutputFormat(self.video_codec.as_ptr())
                }) {
                    self.video_fmt = VideoOutputFormat::from_media_format(&fmt);
                }
                Ok(false)
            }
            idx if idx >= 0 => {
                let mut produced = false;
                let eos = (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                if info.size > 0 {
                    let mut buf_size = 0usize;
                    // SAFETY: `idx` was just dequeued.
                    let buf_ptr = unsafe {
                        AMediaCodec_getOutputBuffer(
                            self.video_codec.as_ptr(),
                            idx as usize,
                            &mut buf_size,
                        )
                    };
                    if !buf_ptr.is_null() {
                        let start = usize::try_from(info.offset).unwrap_or(0);
                        let len = usize::try_from(info.size).unwrap_or(0);
                        if start.saturating_add(len) <= buf_size {
                            // SAFETY: Slice lies inside the dequeued output buffer.
                            let raw =
                                unsafe { std::slice::from_raw_parts(buf_ptr.add(start), len) };
                            let vfmt = self.video_fmt;
                            let tight_h = vfmt.crop_top + vfmt.crop_height;
                            let ok = if vfmt.is_planar_i420() {
                                let layout = SurfaceLayout {
                                    y_stride: vfmt.stride,
                                    slice_height: vfmt.slice_height,
                                    uv_stride: vfmt.stride.div_ceil(2),
                                    crop_left: vfmt.crop_left,
                                    crop_top: vfmt.crop_top,
                                    crop_width: vfmt.crop_width,
                                    crop_height: vfmt.crop_height,
                                };
                                unpack_i420_to_i420(raw, layout, vfmt.height, frame_out)
                                    || unpack_i420_to_i420(raw, layout, tight_h, frame_out)
                            } else {
                                let layout = SurfaceLayout {
                                    y_stride: vfmt.stride,
                                    slice_height: vfmt.slice_height,
                                    uv_stride: vfmt.stride,
                                    crop_left: vfmt.crop_left,
                                    crop_top: vfmt.crop_top,
                                    crop_width: vfmt.crop_width,
                                    crop_height: vfmt.crop_height,
                                };
                                unpack_nv12_to_i420(raw, layout, vfmt.height, frame_out)
                                    || unpack_nv12_to_i420(raw, layout, tight_h, frame_out)
                            };
                            if ok {
                                frame_out.pts_us = info.presentation_time_us;
                                produced = true;
                            }
                        }
                    }
                }
                // SAFETY: Release every dequeued output buffer.
                unsafe {
                    let _ = AMediaCodec_releaseOutputBuffer(
                        self.video_codec.as_ptr(),
                        idx as usize,
                        false,
                    );
                }
                if eos {
                    self.video_eos_out = true;
                }
                Ok(produced)
            }
            err => bail!("AMediaCodec_dequeueOutputBuffer(video) failed: {err}"),
        }
    }

    fn drain_audio(&mut self, audio_out: &mut Vec<f32>, timeout_us: i64) -> Result<bool> {
        let Some(audio) = &self.audio_codec else {
            self.audio_eos_out = true;
            return Ok(false);
        };
        let mut info = AMediaCodecBufferInfo::default();
        // SAFETY: Valid started audio codec.
        let status =
            unsafe { AMediaCodec_dequeueOutputBuffer(audio.as_ptr(), &mut info, timeout_us) };
        match status {
            AMEDIACODEC_INFO_TRY_AGAIN_LATER | AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED => Ok(false),
            AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED => {
                // SAFETY: Valid audio codec.
                if let Some(fmt) =
                    FormatGuard::from_raw(unsafe { AMediaCodec_getOutputFormat(audio.as_ptr()) })
                {
                    if let Some(ch) = fmt.get_i32(c"channel-count").filter(|&c| c > 0) {
                        self.audio_fmt.channels = ch.min(8) as u16;
                    }
                    if let Some(enc) = fmt.get_i32(c"pcm-encoding") {
                        self.audio_fmt.pcm_encoding = enc;
                    }
                }
                Ok(false)
            }
            idx if idx >= 0 => {
                let mut produced = false;
                let eos = (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) != 0;
                if info.size > 0 {
                    let mut buf_size = 0usize;
                    // SAFETY: `idx` was just dequeued.
                    let buf_ptr = unsafe {
                        AMediaCodec_getOutputBuffer(audio.as_ptr(), idx as usize, &mut buf_size)
                    };
                    if !buf_ptr.is_null() {
                        let start = usize::try_from(info.offset).unwrap_or(0);
                        let len = usize::try_from(info.size).unwrap_or(0);
                        if start.saturating_add(len) <= buf_size {
                            // SAFETY: Slice lies inside the dequeued output buffer.
                            let raw =
                                unsafe { std::slice::from_raw_parts(buf_ptr.add(start), len) };
                            if self.audio_fmt.pcm_encoding == ENCODING_PCM_FLOAT {
                                mixdown_f32_le_to_stereo(raw, self.audio_fmt.channels, audio_out);
                            } else {
                                mixdown_i16_le_to_stereo(raw, self.audio_fmt.channels, audio_out);
                            }
                            produced = !audio_out.is_empty();
                        }
                    }
                }
                // SAFETY: Release every dequeued output buffer.
                unsafe {
                    let _ = AMediaCodec_releaseOutputBuffer(audio.as_ptr(), idx as usize, false);
                }
                if eos {
                    self.audio_eos_out = true;
                }
                Ok(produced)
            }
            err => bail!("AMediaCodec_dequeueOutputBuffer(audio) failed: {err}"),
        }
    }
}

fn run_decoder_loop(
    source: AndroidMovieSource,
    looping: bool,
    mut audio_producer: Option<PcmRingProducer>,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    events_tx: &SyncSender<DecoderEvent>,
    recycle_rx: &Receiver<Yuv420Frame>,
) -> Result<()> {
    let mut session = MediaNdkSession::open(&source, audio_producer.is_some(), Arc::clone(&stop))?;
    let mut audio_scratch = Vec::<f32>::with_capacity(4096);

    while !stop.load(Ordering::Acquire) {
        if paused.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(16));
            continue;
        }

        if session.video_eos_out && session.audio_eos_out {
            if looping {
                session.seek_start()?;
                if events_tx.send(DecoderEvent::Looped).is_err() {
                    break;
                }
                continue;
            }
            let _ = events_tx.send(DecoderEvent::Ended);
            break;
        }

        session.feed_inputs()?;

        // Drain audio first so Opus PCM never starves behind video decoding.
        if !session.audio_eos_out
            && session.drain_audio(&mut audio_scratch, 0)?
            && let Some(prod) = audio_producer.as_mut()
        {
            let mut offset = 0usize;
            while offset < audio_scratch.len() && !stop.load(Ordering::Acquire) {
                if paused.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                }
                let pushed_frames = prod.push_interleaved_f32(&audio_scratch[offset..]);
                offset += pushed_frames * 2;
                if pushed_frames == 0 {
                    thread::sleep(Duration::from_millis(4));
                }
            }
        }

        if !session.video_eos_out {
            let mut frame = recycle_rx.try_recv().unwrap_or_default();
            let timeout_us = if session.audio_eos_out { 4_000 } else { 2_000 };
            if session.drain_video(&mut frame, timeout_us)? {
                let evt = DecoderEvent::Frame {
                    frame,
                    duration_ms: session.duration_ms,
                };
                if events_tx.send(evt).is_err() {
                    break;
                }
            }
        } else if !session.audio_eos_out
            && session.drain_audio(&mut audio_scratch, 4_000)?
            && let Some(prod) = audio_producer.as_mut()
        {
            let mut offset = 0usize;
            while offset < audio_scratch.len() && !stop.load(Ordering::Acquire) {
                let pushed_frames = prod.push_interleaved_f32(&audio_scratch[offset..]);
                offset += pushed_frames * 2;
                if pushed_frames == 0 {
                    thread::sleep(Duration::from_millis(4));
                }
            }
        }
    }
    Ok(())
}

fn open_extractor(
    source: &AndroidMovieSource,
    cancel: Arc<AtomicBool>,
) -> Result<(ExtractorGuard, Option<CustomDataSourceGuard>, Option<File>)> {
    match source {
        AndroidMovieSource::Url(url) => {
            if let Some(api) = data_source_api() {
                match HttpRangeStream::open(url.clone(), Arc::clone(&cancel)) {
                    Ok(stream) => {
                        let guard = CustomDataSourceGuard::new(api, CustomStream::Http(stream))?;
                        let extractor = ExtractorGuard::new()?;
                        // SAFETY: Valid pointers; drop `extractor` before `guard` on error.
                        let status = unsafe {
                            (api.set_data_source_custom)(extractor.as_ptr(), guard.as_ptr())
                        };
                        if status == AMEDIA_OK {
                            return Ok((extractor, Some(guard), None));
                        }
                        drop(extractor);
                        drop(guard);
                    }
                    Err(err) => {
                        tracing::warn!(%err, "HttpRangeStream open failed; trying temp-file fallback");
                    }
                }
            }

            let (file, len) = download_url_to_temp_file(url, &cancel)?;
            let len_i64 = i64::try_from(len)?;
            let extractor = ExtractorGuard::new()?;
            // SAFETY: `file` stays open in returned tuple.
            check_status("AMediaExtractor_setDataSourceFd(url fallback)", unsafe {
                AMediaExtractor_setDataSourceFd(extractor.as_ptr(), file.as_raw_fd(), 0, len_i64)
            })?;
            Ok((extractor, None, Some(file)))
        }
        AndroidMovieSource::LocalEncrypted {
            path,
            seed,
            rel_name,
        } => {
            let api = data_source_api()
                .ok_or_else(|| anyhow!("AMediaDataSource unavailable for local encrypted WebM"))?;
            let file = File::open(path)?;
            let size = file.metadata()?.len();
            let key = Box::new(MkvDecryptKey::new(seed, rel_name));
            let stream = CustomStream::LocalEncrypted {
                file: Mutex::new(file),
                key,
                size,
                closed: cancel,
            };
            let guard = CustomDataSourceGuard::new(api, stream)?;
            let extractor = ExtractorGuard::new()?;
            // SAFETY: Valid extractor and custom data source pointers.
            let status =
                unsafe { (api.set_data_source_custom)(extractor.as_ptr(), guard.as_ptr()) };
            if status != AMEDIA_OK {
                drop(extractor);
                drop(guard);
                bail!("AMediaExtractor_setDataSourceCustom failed: {status}");
            }
            Ok((extractor, Some(guard), None))
        }
    }
}

fn configure_and_start_video_codec(
    extractor: &ExtractorGuard,
    track_idx: usize,
    mime: &str,
) -> Result<CodecGuard> {
    let attempts = [
        Some(COLOR_FORMAT_YUV420_FLEXIBLE),
        None,
        Some(COLOR_FORMAT_YUV420_SEMI_PLANAR),
        Some(COLOR_FORMAT_YUV420_PLANAR),
    ];
    let mut last_err = anyhow!("AMediaCodec_configure(video) failed");
    for color_fmt in attempts {
        let mut codec = CodecGuard::create_decoder(mime)?;
        // SAFETY: Valid extractor and track index.
        let fmt = FormatGuard::from_raw(unsafe {
            AMediaExtractor_getTrackFormat(extractor.as_ptr(), track_idx)
        })
        .ok_or_else(|| anyhow!("AMediaExtractor_getTrackFormat returned null"))?;
        let max_input = fmt
            .get_i32(c"max-input-size")
            .unwrap_or(0)
            .max(MIN_VIDEO_MAX_INPUT_SIZE);
        fmt.set_i32(c"max-input-size", max_input);
        if let Some(cf) = color_fmt {
            fmt.set_i32(c"color-format", cf);
        }
        // SAFETY: ByteBuffer mode (`surface = null`, `crypto = null`).
        let status = unsafe {
            AMediaCodec_configure(
                codec.as_ptr(),
                fmt.as_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            )
        };
        if status != AMEDIA_OK {
            last_err = anyhow!("AMediaCodec_configure(video) status {status}");
            continue;
        }
        match codec.start() {
            Ok(()) => return Ok(codec),
            Err(err) => last_err = err,
        }
    }
    Err(last_err)
}

fn check_status(context: &'static str, status: MediaStatus) -> Result<()> {
    if status == AMEDIA_OK {
        Ok(())
    } else {
        bail!("{context}: media_status_t {status}")
    }
}
