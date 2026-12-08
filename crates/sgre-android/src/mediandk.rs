//! Hardware-accelerated Android WebM (VP9 + Opus) decoder via pure C FFI against
//! `libmediandk.so`.
//!
//! Links only API 21 symbols (`AMediaExtractor`, `AMediaCodec`, `AMediaFormat`) with plain C
//! string format keys so linking against NDK API 26 (`min_sdk = 26`) requires zero Java/JNI
//! overhead. On Android API 28+ (Android 9 through 16+), dynamically resolves `AMediaDataSource_*`
//! and `AMediaExtractor_setDataSourceCustom` via `libc::dlsym` to stream:
//! - Remote decrypted WebM files (`<pack_url>/<movie_path>?v=<sha256>`) over async 4 MiB ring
//!   HTTP 206 Range read-ahead via [`HttpRangeStream`].
//! - Local encrypted `movie/*.webm` files on-the-fly via [`MkvDecryptKey`] without writing any
//!   decrypted bytes to disk.
//!
//! Output frames stay in native NV12 (`VideoFrame::Nv12`, contiguous NEON `memcpy` with zero CPU
//! UV deinterleaving) whenever the hardware decoder outputs semi-planar/flexible YUV420, falling
//! back cleanly to planar I420 (`VideoFrame::I420`) if needed. Audio and video drains are fully
//! decoupled so neither blocks the other, backed by a recycled 10-frame anti-jitter pool.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs::File;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::os::fd::AsRawFd as _;
use std::path::PathBuf;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use m2_archive::MkvDecryptKey;
use m2_audio::PcmRingProducer;

use crate::http_vfs::{HttpRangeStream, download_url_to_temp_file};
use crate::yuv::{
    SurfaceLayout, VideoFrame, mixdown_f32_le_to_stereo, mixdown_i16_le_to_stereo,
    pack_nv12_contiguous, unpack_i420_to_i420,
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
/// Anti-jitter video frame queue capacity (10 recycled frames ~= 166 ms cushion at 60 fps).
const FRAME_POOL_CAPACITY: usize = 10;
/// Maximum input packets pumped into MediaCodec per loop iteration to keep HW pipelines saturated.
const FEED_BURST_PACKETS: usize = 8;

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

// --- Runtime-resolved API 28+ AMediaDataSource and codec diagnostic symbols ---

type AMediaDataSourceReadAt =
    unsafe extern "C" fn(*mut c_void, libc::off64_t, *mut c_void, usize) -> libc::ssize_t;
type AMediaDataSourceGetSize = unsafe extern "C" fn(*mut c_void) -> libc::ssize_t;
type AMediaDataSourceClose = unsafe extern "C" fn(*mut c_void);
type AMediaCodecGetName = unsafe extern "C" fn(*mut AMediaCodec, *mut *mut c_char) -> MediaStatus;
type AMediaCodecReleaseName = unsafe extern "C" fn(*mut AMediaCodec, *mut c_char);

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
    codec_get_name: Option<(AMediaCodecGetName, AMediaCodecReleaseName)>,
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

            let p_get_name = lookup(c"AMediaCodec_getName");
            let p_rel_name = lookup(c"AMediaCodec_releaseName");
            let codec_get_name = if !p_get_name.is_null() && !p_rel_name.is_null() {
                Some((
                    std::mem::transmute::<*mut c_void, AMediaCodecGetName>(p_get_name),
                    std::mem::transmute::<*mut c_void, AMediaCodecReleaseName>(p_rel_name),
                ))
            } else {
                None
            };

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
                codec_get_name,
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

    fn name(&self) -> Option<String> {
        let (get_name, rel_name) = data_source_api()?.codec_get_name?;
        let mut raw: *mut c_char = ptr::null_mut();
        // SAFETY: Valid `AMediaCodec*`; `raw` is released via `AMediaCodec_releaseName`.
        unsafe {
            if get_name(self.as_ptr(), &mut raw) != AMEDIA_OK || raw.is_null() {
                return None;
            }
            let out = CStr::from_ptr(raw).to_string_lossy().into_owned();
            rel_name(self.as_ptr(), raw);
            Some(out)
        }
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
    Frame { frame: VideoFrame, duration_ms: f64 },
    Looped,
    Ended,
    Failed(String),
}

/// Running background `AMediaExtractor` + `AMediaCodec` VP9/Opus decoder thread.
pub struct AndroidMovieWorker {
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    events_rx: Option<Receiver<DecoderEvent>>,
    recycle_tx: SyncSender<VideoFrame>,
    handle: Option<JoinHandle<()>>,
}

impl AndroidMovieWorker {
    /// Spawns a background MediaNDK decoder for `source` with a recycled 10-frame anti-jitter pool.
    ///
    /// Decoded stereo `f32` PCM samples from Opus tracks are pushed directly into
    /// `audio_producer` (48 kHz stereo); decoded NV12/I420 frames arrive on [`Self::try_recv`].
    pub fn spawn(
        source: AndroidMovieSource,
        looping: bool,
        audio_producer: Option<PcmRingProducer>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let paused = Arc::new(AtomicBool::new(false));
        let (events_tx, events_rx) = mpsc::sync_channel::<DecoderEvent>(FRAME_POOL_CAPACITY);
        let (recycle_tx, recycle_rx) = mpsc::sync_channel::<VideoFrame>(FRAME_POOL_CAPACITY + 2);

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

    /// Returns a previously consumed [`VideoFrame`] buffer back to the decoder thread for reuse.
    pub fn recycle(&self, frame: VideoFrame) {
        let _ = self.recycle_tx.try_send(frame);
    }
}

impl Drop for AndroidMovieWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        // Drop receiver first so any pending channel send unblocks immediately.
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
        let codec_name = video_codec.name();
        tracing::info!(
            video_mime = %v_mime,
            codec_name = codec_name.as_deref().unwrap_or("unknown"),
            width = video_fmt.crop_width,
            height = video_fmt.crop_height,
            color_format = video_fmt.color_format,
            nv12_fast_path = !video_fmt.is_planar_i420(),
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

    fn feed_inputs(&mut self) -> Result<bool> {
        let mut fed_any = false;
        for _ in 0..FEED_BURST_PACKETS {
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
            fed_any = true;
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
                    fed_any = true;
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
                    fed_any = true;
                }
            }
        }
        Ok(fed_any)
    }

    fn drain_video(&mut self, frame_out: &mut VideoFrame, timeout_us: i64) -> Result<bool> {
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
                                let dst = frame_out.as_i420_mut();
                                unpack_i420_to_i420(raw, layout, vfmt.height, dst)
                                    || unpack_i420_to_i420(raw, layout, tight_h, dst)
                            } else {
                                // Native NV12 fast path: contiguous NEON memcpy, zero UV deinterleaving.
                                let layout = SurfaceLayout {
                                    y_stride: vfmt.stride,
                                    slice_height: vfmt.slice_height,
                                    uv_stride: vfmt.stride,
                                    crop_left: vfmt.crop_left,
                                    crop_top: vfmt.crop_top,
                                    crop_width: vfmt.crop_width,
                                    crop_height: vfmt.crop_height,
                                };
                                let dst = frame_out.as_nv12_mut();
                                pack_nv12_contiguous(raw, layout, vfmt.height, dst)
                                    || pack_nv12_contiguous(raw, layout, tight_h, dst)
                            };
                            if ok {
                                frame_out.set_pts_us(info.presentation_time_us);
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
    recycle_rx: &Receiver<VideoFrame>,
) -> Result<()> {
    let mut session = MediaNdkSession::open(&source, audio_producer.is_some(), Arc::clone(&stop))?;
    // Reused audio PCM scratch + non-blocking backlog cursor so audio never stalls video decoding.
    let mut pending_audio = Vec::<f32>::with_capacity(8192);
    let mut pending_audio_offset = 0usize;
    // Non-blocking video event slot so a full video queue never starves audio output.
    let mut pending_video_evt: Option<DecoderEvent> = None;

    while !stop.load(Ordering::Acquire) {
        if paused.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(16));
            continue;
        }

        let mut progressed = false;

        // 1. Flush any pending video event without blocking audio.
        if let Some(evt) = pending_video_evt.take() {
            match events_tx.try_send(evt) {
                Ok(()) => progressed = true,
                Err(TrySendError::Full(evt)) => {
                    pending_video_evt = Some(evt);
                }
                Err(TrySendError::Disconnected(_)) => break,
            }
        }

        // 2. Flush any pending audio tail into the lock-free PCM ring without sleeping.
        if pending_audio_offset < pending_audio.len()
            && let Some(prod) = audio_producer.as_mut()
        {
            let pushed = prod.push_interleaved_f32(&pending_audio[pending_audio_offset..]);
            if pushed > 0 {
                pending_audio_offset += pushed * 2;
                progressed = true;
            }
            if pending_audio_offset >= pending_audio.len() {
                pending_audio.clear();
                pending_audio_offset = 0;
            }
        }

        // 3. Handle end-of-stream once pending video/audio backlogs are drained.
        if session.video_eos_out
            && session.audio_eos_out
            && pending_video_evt.is_none()
            && pending_audio_offset >= pending_audio.len()
        {
            if looping {
                session.seek_start()?;
                pending_audio.clear();
                pending_audio_offset = 0;
                pending_video_evt = Some(DecoderEvent::Looped);
                continue;
            }
            let _ = events_tx.send(DecoderEvent::Ended);
            break;
        }

        // 4. Keep hardware decoder input queues saturated (up to 8 packets per pump).
        if session.feed_inputs()? {
            progressed = true;
        }

        // 5. Drain all immediately available audio buffers (non-blocking) whenever ring has room.
        if !session.audio_eos_out && pending_audio_offset >= pending_audio.len() {
            for _ in 0..8 {
                if !session.drain_audio(&mut pending_audio, 0)? {
                    break;
                }
                progressed = true;
                if let Some(prod) = audio_producer.as_mut() {
                    let pushed = prod.push_interleaved_f32(&pending_audio);
                    let pushed_samples = pushed * 2;
                    if pushed_samples >= pending_audio.len() {
                        pending_audio.clear();
                        pending_audio_offset = 0;
                    } else {
                        pending_audio_offset = pushed_samples;
                        // Audio ring is temporarily full; stop draining audio and continue video.
                        break;
                    }
                } else {
                    pending_audio.clear();
                    pending_audio_offset = 0;
                }
            }
        }

        // 6. Drain video output whenever our non-blocking video slot is free.
        if !session.video_eos_out && pending_video_evt.is_none() {
            let mut frame = recycle_rx.try_recv().unwrap_or_default();
            // Non-blocking poll when other work progressed, brief 1 ms wait when idle.
            let timeout_us = if progressed { 0 } else { 1_000 };
            if session.drain_video(&mut frame, timeout_us)? {
                let evt = DecoderEvent::Frame {
                    frame,
                    duration_ms: session.duration_ms,
                };
                match events_tx.try_send(evt) {
                    Ok(()) => {}
                    Err(TrySendError::Full(evt)) => {
                        pending_video_evt = Some(evt);
                    }
                    Err(TrySendError::Disconnected(_)) => break,
                }
            }
        } else if !progressed {
            // Video queue full and audio ring full/idle: short sleep avoids busy-spinning CPU.
            thread::sleep(Duration::from_millis(2));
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

/// Configures and starts the Android hardware video decoder with real-time priority (`priority=0`)
/// and high-speed operating rate (`operating-rate=120`) for smooth 1080p60 VP9 decoding, falling
/// back gracefully if a device driver rejects real-time hints or flexible color formats.
fn configure_and_start_video_codec(
    extractor: &ExtractorGuard,
    track_idx: usize,
    mime: &str,
) -> Result<CodecGuard> {
    let attempts = [
        (Some(COLOR_FORMAT_YUV420_FLEXIBLE), true),
        (Some(COLOR_FORMAT_YUV420_SEMI_PLANAR), true),
        (None, true),
        (Some(COLOR_FORMAT_YUV420_FLEXIBLE), false),
        (None, false),
        (Some(COLOR_FORMAT_YUV420_SEMI_PLANAR), false),
        (Some(COLOR_FORMAT_YUV420_PLANAR), false),
    ];
    let mut last_err = anyhow!("AMediaCodec_configure(video) failed");
    for (color_fmt, realtime_hints) in attempts {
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
        if realtime_hints {
            // Request real-time hardware scheduling (priority 0) and 120 fps operating headroom.
            fmt.set_i32(c"priority", 0);
            fmt.set_i32(c"operating-rate", 120);
        }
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
