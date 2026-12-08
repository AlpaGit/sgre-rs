//! Streaming encrypted WebM VP9 + Opus playback via `MkvDecryptReader` -> in-memory `ffmpeg` pipes.
//!
//! Zero decrypted data is ever written to disk. Video frames decode directly to YUV420p and
//! upload to 3 `R8Unorm` planes in `m2-render`, while Opus audio tracks decode to 48 kHz stereo
//! `f32` PCM pushed directly into `m2-audio`'s wait-free `PcmRingProducer`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use m2_archive::MkvDecryptReader;
use m2_audio::{ExternalStreamId, PcmRingProducer};
use m2_host::Host;
use m2_media::WebmDemuxer;
use m2_render::Renderer;

use crate::audio::AudioBridge;

/// Checks once whether `ffmpeg` is executable on `PATH`.
pub fn is_ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

struct ProbedWebm {
    width: u32,
    height: u32,
    fps: f64,
    duration_ms: f64,
    has_audio: bool,
}

fn probe_encrypted_webm(file_path: &Path, seed: &str, rel_name: &str) -> Option<ProbedWebm> {
    let file = File::open(file_path).ok()?;
    let demux = WebmDemuxer::open_encrypted(file, seed, rel_name).ok()?;
    let v = demux.video_track()?;
    let fps = v.fps.unwrap_or(30.0).clamp(1.0, 120.0);
    let duration_ms = demux.duration_secs().unwrap_or(0.0) * 1000.0;
    Some(ProbedWebm {
        width: v.width,
        height: v.height,
        fps,
        duration_ms,
        has_audio: demux.audio_track().is_some(),
    })
}

/// Active background `ffmpeg` video decoder streaming YUV420p frames from `MkvDecryptReader`.
struct VideoWorker {
    stop: Arc<AtomicBool>,
    child: Child,
    frames_rx: Option<Receiver<Vec<u8>>>,
    feeder: Option<JoinHandle<()>>,
    reader: Option<JoinHandle<()>>,
}

impl VideoWorker {
    fn spawn(
        file_path: PathBuf,
        seed: String,
        rel_name: String,
        width: u32,
        height: u32,
    ) -> Option<Self> {
        let mut child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-an",
                "-sn",
                "-dn",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "pipe:1",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;

        let mut stdin = child.stdin.take()?;
        let mut stdout = child.stdout.take()?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_feed = Arc::clone(&stop);
        let stop_read = Arc::clone(&stop);

        // Feeder thread: decrypts WebM on the fly in 64 KiB chunks into ffmpeg stdin.
        let feeder = thread::spawn(move || {
            let Ok(file) = File::open(&file_path) else {
                return;
            };
            let mut dec = MkvDecryptReader::from_seed(file, &seed, &rel_name);
            let mut buf = vec![0u8; 64 * 1024];
            while !stop_feed.load(Ordering::Relaxed) {
                match dec.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if stdin.write_all(&buf[..n]).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = stdin.flush();
        });

        let frame_bytes = (width as usize) * (height as usize) * 3 / 2;
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(4);

        // Reader thread: reads exact YUV420p frames from ffmpeg stdout into bounded channel.
        let reader = thread::spawn(move || {
            while !stop_read.load(Ordering::Relaxed) {
                let mut frame = vec![0u8; frame_bytes];
                if read_exact_or_eof(&mut stdout, &mut frame) {
                    if tx.send(frame).is_err() {
                        break;
                    }
                } else {
                    break;
                }
            }
        });

        Some(Self {
            stop,
            child,
            frames_rx: Some(rx),
            feeder: Some(feeder),
            reader: Some(reader),
        })
    }
}

impl Drop for VideoWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // Drop receiver first so a blocked `tx.send` in the reader thread unblocks immediately.
        self.frames_rx.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
        if let Some(h) = self.feeder.take() {
            let _ = h.join();
        }
    }
}

/// Active background `ffmpeg` audio decoder streaming 48 kHz stereo `f32` PCM into `m2-audio`.
struct AudioWorker {
    stop: Arc<AtomicBool>,
    child: Child,
    stream_id: ExternalStreamId,
    feeder: Option<JoinHandle<()>>,
    reader: Option<JoinHandle<()>>,
}

impl AudioWorker {
    fn spawn(
        file_path: PathBuf,
        seed: String,
        rel_name: String,
        stream_id: ExternalStreamId,
        producer: PcmRingProducer,
    ) -> Option<Self> {
        let mut child = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-vn",
                "-sn",
                "-dn",
                "-f",
                "f32le",
                "-ac",
                "2",
                "-ar",
                "48000",
                "pipe:1",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;

        let mut stdin = child.stdin.take()?;
        let mut stdout = child.stdout.take()?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_feed = Arc::clone(&stop);
        let stop_read = Arc::clone(&stop);

        let feeder = thread::spawn(move || {
            let Ok(file) = File::open(&file_path) else {
                return;
            };
            let mut dec = MkvDecryptReader::from_seed(file, &seed, &rel_name);
            let mut buf = vec![0u8; 64 * 1024];
            while !stop_feed.load(Ordering::Relaxed) {
                match dec.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        if stdin.write_all(&buf[..n]).is_err() {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            let _ = stdin.flush();
        });

        let reader = thread::spawn(move || {
            // 1024 stereo f32 frames = 8192 bytes per chunk.
            let mut raw = vec![0u8; 1024 * 2 * 4];
            let mut samples = vec![0.0f32; 1024 * 2];
            while !stop_read.load(Ordering::Relaxed) {
                let n = match stdout.read(&mut raw) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
                let usable_bytes = n - (n % 8);
                let sample_count = usable_bytes / 4;
                for (i, chunk) in raw[..usable_bytes].chunks_exact(4).enumerate() {
                    samples[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
                let mut offset = 0usize;
                while offset < sample_count && !stop_read.load(Ordering::Relaxed) {
                    let pushed_frames =
                        producer.push_interleaved_f32(&samples[offset..sample_count]);
                    offset += pushed_frames * 2;
                    if pushed_frames == 0 {
                        thread::sleep(Duration::from_millis(4));
                    }
                }
            }
        });

        Some(Self {
            stop,
            child,
            stream_id,
            feeder: Some(feeder),
            reader: Some(reader),
        })
    }
}

impl Drop for AudioWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(h) = self.reader.take() {
            let _ = h.join();
        }
        if let Some(h) = self.feeder.take() {
            let _ = h.join();
        }
    }
}

struct ActiveMovie {
    path: String,
    file_path: PathBuf,
    width: u32,
    height: u32,
    fps: f64,
    duration_ms: f64,
    has_audio: bool,
    looping: bool,
    elapsed_ms: f64,
    decoded_frames: u64,
    finished: bool,
    video: Option<VideoWorker>,
    audio: Option<AudioWorker>,
}

/// Manages active encrypted WebM video/audio playback synchronized with [`Host`] and [`Renderer`].
pub struct VideoManager {
    ffmpeg_available: bool,
    data_root: PathBuf,
    seed: String,
    active: HashMap<u64, ActiveMovie>,
}

impl VideoManager {
    /// Creates a new [`VideoManager`] rooted at `<game_dir>/wind3d11data`.
    pub fn new(data_root: impl AsRef<Path>, seed: impl Into<String>) -> Self {
        let ffmpeg_available = is_ffmpeg_available();
        tracing::info!(ffmpeg_available, "VideoManager initialized");
        Self {
            ffmpeg_available,
            data_root: data_root.as_ref().to_path_buf(),
            seed: seed.into(),
            active: HashMap::new(),
        }
    }

    /// Returns `true` if `ffmpeg` is available on `PATH` for real VP9/Opus playback.
    #[inline]
    pub const fn is_available(&self) -> bool {
        self.ffmpeg_available
    }

    /// Synchronizes active `MovieNode`s with background `ffmpeg` decoders, uploads new YUV420p
    /// frames into `renderer`, and feeds playback clock state back into `host`.
    pub fn update(
        &mut self,
        host: &mut Host,
        renderer: &mut Renderer,
        mut audio: Option<&mut AudioBridge>,
        dt_ms: f64,
    ) {
        if !self.ffmpeg_available {
            return;
        }

        // Snapshot current movie list from `SceneGraph` to avoid holding a `RefCell` borrow.
        let movies: Vec<(u64, String, bool, bool, bool)> = {
            let sc = host.scene().borrow();
            sc.movies
                .values()
                .map(|m| (m.id, m.path.clone(), m.playing, m.paused, m.looping))
                .collect()
        };

        // Remove decoders for movies that were removed or stopped.
        let live_ids: Vec<u64> = movies
            .iter()
            .filter(|(_, _, playing, _, _)| *playing)
            .map(|(id, _, _, _, _)| *id)
            .collect();
        let stale: Vec<u64> = self
            .active
            .keys()
            .copied()
            .filter(|id| !live_ids.contains(id))
            .collect();
        for id in stale {
            if let Some(am) = self.active.remove(&id) {
                if let (Some(aw), Some(ab)) = (&am.audio, audio.as_deref()) {
                    ab.remove_movie_audio_stream(aw.stream_id);
                }
            }
            renderer.remove_movie(id);
        }

        // Start or advance active movies.
        for (id, path, playing, paused, looping) in movies {
            if !playing || path.is_empty() {
                continue;
            }

            let needs_start = match self.active.get(&id) {
                Some(am) => am.path != path,
                None => true,
            };

            if needs_start {
                if let Some(prev) = self.active.remove(&id) {
                    if let (Some(aw), Some(ab)) = (&prev.audio, audio.as_deref()) {
                        ab.remove_movie_audio_stream(aw.stream_id);
                    }
                }
                if let Some(am) = self.start_movie(&path, looping, audio.as_deref_mut()) {
                    self.active.insert(id, am);
                } else {
                    // Missing/unreadable movie file: finish immediately so scripts never stall.
                    host.sync_movie_state(id, 0.0, 0.0, false, true);
                    continue;
                }
            }

            let Some(am) = self.active.get_mut(&id) else {
                continue;
            };
            am.looping = looping;
            if paused {
                continue;
            }

            am.elapsed_ms += dt_ms;
            let target_frame = ((am.elapsed_ms * am.fps) / 1000.0).floor() as u64 + 1;
            let mut latest_frame: Option<Vec<u8>> = None;
            let mut hit_eof = false;

            if let Some(worker) = &am.video {
                if let Some(rx) = &worker.frames_rx {
                    while am.decoded_frames < target_frame {
                        match rx.try_recv() {
                            Ok(frame) => {
                                am.decoded_frames += 1;
                                latest_frame = Some(frame);
                            }
                            Err(TryRecvError::Empty) => break,
                            Err(TryRecvError::Disconnected) => {
                                hit_eof = true;
                                break;
                            }
                        }
                    }
                }
            }

            if let Some(frame) = latest_frame {
                upload_yuv420_packed(renderer, id, &am.path, am.width, am.height, &frame);
            }

            if hit_eof {
                if am.looping {
                    let p = am.path.clone();
                    let w = am.width;
                    let h = am.height;
                    let fp = am.file_path.clone();
                    let has_audio = am.has_audio;
                    if let (Some(aw), Some(ab)) = (am.audio.take(), audio.as_deref()) {
                        ab.remove_movie_audio_stream(aw.stream_id);
                    }
                    am.video = VideoWorker::spawn(fp.clone(), self.seed.clone(), p.clone(), w, h);
                    if has_audio {
                        if let Some(ab) = audio.as_deref_mut() {
                            if let Some((sid, prod)) = ab.create_movie_audio_stream() {
                                am.audio = AudioWorker::spawn(fp, self.seed.clone(), p, sid, prod);
                            }
                        }
                    }
                    am.elapsed_ms = 0.0;
                    am.decoded_frames = 0;
                    am.finished = false;
                } else {
                    am.finished = true;
                }
            }

            host.sync_movie_state(id, am.elapsed_ms, am.duration_ms, !am.finished, am.finished);
        }
    }

    /// Blocks briefly in headless capture mode to decode at least `target_frames` of the active
    /// movie `movie_id` and upload the frame into `renderer` (so title screen captures always show
    /// a real vivid video frame rather than frame 0).
    pub fn decode_frames_blocking(
        &mut self,
        movie_id: u64,
        target_frames: u64,
        renderer: &mut Renderer,
        timeout: Duration,
    ) -> bool {
        let Some(am) = self.active.get_mut(&movie_id) else {
            return false;
        };
        let deadline = Instant::now() + timeout;
        let mut latest_frame: Option<Vec<u8>> = None;
        if let Some(worker) = &am.video {
            if let Some(rx) = &worker.frames_rx {
                while am.decoded_frames < target_frames {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        break;
                    }
                    match rx.recv_timeout(remaining) {
                        Ok(frame) => {
                            am.decoded_frames += 1;
                            latest_frame = Some(frame);
                        }
                        Err(_) => break,
                    }
                }
            }
        }
        if let Some(frame) = latest_frame {
            upload_yuv420_packed(renderer, movie_id, &am.path, am.width, am.height, &frame);
            return true;
        }
        am.decoded_frames > 0
    }

    /// Immediately stops all active movie decoders (called on exit or before fast-forwarding
    /// non-title movies in headless capture mode).
    pub fn stop_all(&mut self, renderer: &mut Renderer, audio: Option<&AudioBridge>) {
        for (id, am) in self.active.drain() {
            if let (Some(aw), Some(ab)) = (am.audio, audio) {
                ab.remove_movie_audio_stream(aw.stream_id);
            }
            renderer.remove_movie(id);
        }
    }

    fn start_movie(
        &self,
        rel_path: &str,
        looping: bool,
        audio: Option<&mut AudioBridge>,
    ) -> Option<ActiveMovie> {
        let file_path = self.resolve_movie_file(rel_path)?;
        let probed = probe_encrypted_webm(&file_path, &self.seed, rel_path)?;
        tracing::info!(
            path = rel_path,
            width = probed.width,
            height = probed.height,
            fps = probed.fps,
            duration_ms = probed.duration_ms,
            has_audio = probed.has_audio,
            looping,
            "starting encrypted WebM playback"
        );
        let video = VideoWorker::spawn(
            file_path.clone(),
            self.seed.clone(),
            rel_path.to_owned(),
            probed.width,
            probed.height,
        )?;
        let audio_worker = if probed.has_audio {
            audio.and_then(|ab| {
                let (sid, prod) = ab.create_movie_audio_stream()?;
                AudioWorker::spawn(
                    file_path.clone(),
                    self.seed.clone(),
                    rel_path.to_owned(),
                    sid,
                    prod,
                )
            })
        } else {
            None
        };
        Some(ActiveMovie {
            path: rel_path.to_owned(),
            file_path,
            width: probed.width,
            height: probed.height,
            fps: probed.fps,
            duration_ms: probed.duration_ms,
            has_audio: probed.has_audio,
            looping,
            elapsed_ms: 0.0,
            decoded_frames: 0,
            finished: false,
            video: Some(video),
            audio: audio_worker,
        })
    }

    fn resolve_movie_file(&self, rel_path: &str) -> Option<PathBuf> {
        let norm = rel_path.trim().trim_start_matches("./").replace('\\', "/");
        let direct = self.data_root.join(&norm);
        if direct.is_file() {
            return Some(direct);
        }
        let with_movie = self.data_root.join("movie").join(&norm);
        if with_movie.is_file() {
            return Some(with_movie);
        }
        None
    }
}

fn upload_yuv420_packed(
    renderer: &mut Renderer,
    movie_id: u64,
    path: &str,
    width: u32,
    height: u32,
    packed: &[u8],
) {
    let y_len = (width as usize) * (height as usize);
    let uv_len = ((width / 2) as usize) * ((height / 2) as usize);
    if packed.len() < y_len + uv_len * 2 {
        return;
    }
    let y = &packed[..y_len];
    let u = &packed[y_len..y_len + uv_len];
    let v = &packed[y_len + uv_len..y_len + uv_len * 2];
    if let Err(e) = renderer.upload_movie_yuv420(movie_id, Some(path), width, height, y, u, v) {
        tracing::warn!("YUV420p upload failed for '{path}': {e}");
    }
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> bool {
    let mut read_so_far = 0usize;
    while read_so_far < buf.len() {
        match r.read(&mut buf[read_so_far..]) {
            Ok(0) => return false,
            Ok(n) => read_so_far += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
    true
}
