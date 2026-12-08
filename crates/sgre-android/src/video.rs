//! WebM VP9/Opus video playback coordinator synchronized with [`m2_host::Host`],
//! [`m2_render::Renderer`], and [`crate::audio::AudioBridge`].
//!
//! On Android (`target_os = "android"`), drives hardware `libmediandk.so` (`AMediaExtractor` +
//! `AMediaCodec` `video/x-vnd.on2.vp9` + `audio/opus`) streaming directly from either the remote
//! HTTP pack (`<pack_url>/<movie_path>?v=<sha256>`) via async 4 MiB ring read-ahead or local
//! encrypted `movie/*.webm`.
//!
//! Video frames upload via native 2-plane GPU NV12 (`Renderer::upload_movie_nv12`) with zero CPU
//! UV deinterleaving (falling back to 3-plane I420 if a decoder outputs planar YUV420p). The
//! playback clock starts only once the first decoded frame arrives so TLS/HTTP handshake latency
//! never causes an initial frame skip burst.

#[cfg(target_os = "android")]
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(target_os = "android")]
use m2_audio::{DEFAULT_SAMPLE_RATE, ExternalStreamId};
use m2_host::Host;
use m2_render::Renderer;

use crate::audio::AudioBridge;
use crate::http_vfs::HttpPackClient;

#[cfg(target_os = "android")]
use crate::mediandk::{AndroidMovieSource, AndroidMovieWorker, DecoderEvent};
#[cfg(target_os = "android")]
use crate::yuv::VideoFrame;

/// Maximum lag (ms) before re-anchoring the video presentation clock to the latest decoded PTS so
/// a transient stall resumes smoothly instead of fast-forwarding a burst of frames.
#[cfg(target_os = "android")]
const MAX_CLOCK_DRIFT_MS: f64 = 150.0;

/// Source backend used by [`VideoManager`] to resolve `movie/*.webm` paths.
pub enum VideoSourceBackend {
    /// Remote HTTP(S) pack serving decrypted WebM files.
    Remote(Arc<HttpPackClient>),
    /// Local `wind3d11data/` directory containing encrypted `movie/*.webm` files.
    Local { data_root: PathBuf, seed: String },
}

#[cfg(target_os = "android")]
struct ActiveMovie {
    path: String,
    looping: bool,
    /// Becomes `true` only once the first decoded frame has arrived (prevents startup skip jump).
    clock_started: bool,
    /// First decoded frame's presentation timestamp in microseconds (zero reference for pacing).
    first_pts_us: Option<i64>,
    elapsed_ms: f64,
    duration_ms: f64,
    finished: bool,
    pending_frame: Option<VideoFrame>,
    audio_stream_id: Option<ExternalStreamId>,
    worker: AndroidMovieWorker,
}

/// Manages active WebM movie decoders across the Android lifecycle.
pub struct VideoManager {
    #[cfg_attr(not(target_os = "android"), allow(dead_code))]
    backend: VideoSourceBackend,
    #[cfg(target_os = "android")]
    active: HashMap<u64, ActiveMovie>,
    #[cfg(target_os = "android")]
    paused: bool,
}

impl VideoManager {
    /// Creates a new [`VideoManager`] backed by either the remote HTTP pack or local disk.
    pub fn new(backend: VideoSourceBackend) -> Self {
        Self {
            backend,
            #[cfg(target_os = "android")]
            active: HashMap::new(),
            #[cfg(target_os = "android")]
            paused: false,
        }
    }

    /// Returns `true` when Android hardware `MediaCodec` VP9/Opus decoding is compiled and active.
    #[inline]
    pub const fn is_hardware_mediacodec_active(&self) -> bool {
        cfg!(target_os = "android")
    }

    /// Pauses or resumes all active hardware movie decoders (for Android `Suspended` / `Resumed`).
    pub fn set_paused(&mut self, paused: bool) {
        #[cfg(target_os = "android")]
        {
            self.paused = paused;
            for am in self.active.values() {
                am.worker.set_paused(paused);
            }
        }
        #[cfg(not(target_os = "android"))]
        let _ = paused;
    }

    /// Synchronizes active `MovieNode`s in `host` with hardware decoders, uploads due NV12/I420
    /// frames into `renderer`, and updates movie playback clocks in `host`.
    pub fn update(
        &mut self,
        host: &mut Host,
        renderer: &mut Renderer,
        audio: Option<&mut AudioBridge>,
        dt_ms: f64,
    ) {
        #[cfg(target_os = "android")]
        self.update_android(host, renderer, audio, dt_ms);

        #[cfg(not(target_os = "android"))]
        {
            let _ = (host, renderer, audio, dt_ms);
        }
    }

    /// Stops all active movie decoders and releases their GPU textures and audio rings.
    pub fn stop_all(&mut self, renderer: &mut Renderer, audio: Option<&AudioBridge>) {
        #[cfg(target_os = "android")]
        {
            for (id, am) in self.active.drain() {
                if let (Some(sid), Some(ab)) = (am.audio_stream_id, audio) {
                    ab.remove_movie_audio_stream(sid);
                }
                renderer.remove_movie(id);
            }
        }
        #[cfg(not(target_os = "android"))]
        let _ = (renderer, audio);
    }

    #[cfg(target_os = "android")]
    fn update_android(
        &mut self,
        host: &mut Host,
        renderer: &mut Renderer,
        mut audio: Option<&mut AudioBridge>,
        dt_ms: f64,
    ) {
        let movies: Vec<(u64, String, bool, bool, bool)> = {
            let sc = host.scene().borrow();
            sc.movies
                .values()
                .map(|m| (m.id, m.path.clone(), m.playing, m.paused, m.looping))
                .collect()
        };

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
            if let Some(am) = self.active.remove(&id)
                && let (Some(sid), Some(ab)) = (am.audio_stream_id, audio.as_deref())
            {
                ab.remove_movie_audio_stream(sid);
            }
            renderer.remove_movie(id);
        }

        for (id, path, playing, paused, looping) in movies {
            if !playing || path.is_empty() {
                continue;
            }

            let needs_start = match self.active.get(&id) {
                Some(am) => am.path != path,
                None => true,
            };
            if needs_start {
                if let Some(prev) = self.active.remove(&id)
                    && let (Some(sid), Some(ab)) = (prev.audio_stream_id, audio.as_deref())
                {
                    ab.remove_movie_audio_stream(sid);
                }
                if let Some(am) = self.start_movie(&path, looping, audio.as_deref_mut()) {
                    self.active.insert(id, am);
                } else {
                    // Missing movie: finish cleanly so scripts never hang.
                    host.sync_movie_state(id, 0.0, 0.0, false, true);
                    continue;
                }
            }

            let Some(am) = self.active.get_mut(&id) else {
                continue;
            };
            am.looping = looping;
            let effective_paused = self.paused || paused;
            am.worker.set_paused(effective_paused);
            if effective_paused {
                continue;
            }

            // Advance the presentation clock ONLY after the first decoded video frame has arrived
            // so initial TLS/HTTP/MediaCodec warmup never causes a 500 ms jump.
            if am.clock_started {
                am.elapsed_ms += dt_ms;
            }
            let elapsed_us = (am.elapsed_ms * 1000.0) as i64;
            let mut latest_due: Option<VideoFrame> = None;

            // Check any buffered lookahead frame first.
            if let (Some(first_pts), Some(pf)) = (am.first_pts_us, am.pending_frame.as_ref()) {
                let rel_pts = pf.pts_us().saturating_sub(first_pts);
                if rel_pts <= elapsed_us {
                    latest_due = am.pending_frame.take();
                }
            }

            // Drain newly decoded frames up to the current presentation clock.
            if am.pending_frame.is_none() {
                loop {
                    match am.worker.try_recv() {
                        Ok(DecoderEvent::Frame { frame, duration_ms }) => {
                            if duration_ms > 0.0 {
                                am.duration_ms = duration_ms;
                            }
                            if !am.clock_started {
                                am.clock_started = true;
                                am.first_pts_us = Some(frame.pts_us());
                                am.elapsed_ms = 0.0;
                                latest_due = Some(frame);
                                break;
                            }
                            let first_pts = am.first_pts_us.unwrap_or(0);
                            let rel_pts = frame.pts_us().saturating_sub(first_pts);
                            if rel_pts <= elapsed_us {
                                if let Some(prev) = latest_due.replace(frame) {
                                    am.worker.recycle(prev);
                                }
                            } else {
                                am.pending_frame = Some(frame);
                                break;
                            }
                        }
                        Ok(DecoderEvent::Looped) => {
                            am.elapsed_ms = 0.0;
                            am.clock_started = false;
                            am.first_pts_us = None;
                            if let Some(pf) = am.pending_frame.take() {
                                am.worker.recycle(pf);
                            }
                            if let (Some(sid), Some(ab)) = (am.audio_stream_id, audio.as_deref()) {
                                ab.clear_movie_audio_stream(sid);
                            }
                            break;
                        }
                        Ok(DecoderEvent::Ended) => {
                            am.finished = true;
                            break;
                        }
                        Ok(DecoderEvent::Failed(reason)) => {
                            tracing::warn!(
                                path = %am.path,
                                %reason,
                                "ending movie cleanly after decode error"
                            );
                            am.finished = true;
                            break;
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            am.finished = true;
                            break;
                        }
                    }
                }
            }

            if let Some(frame) = latest_due {
                // Smooth catch-up: if the decoder temporarily fell behind by > 150 ms and no
                // future frame is queued yet, gently re-anchor the clock to the arrived frame's
                // PTS so playback stays smooth instead of skipping a burst of frames.
                if am.pending_frame.is_none()
                    && let Some(first_pts) = am.first_pts_us
                {
                    let rel_ms = (frame.pts_us().saturating_sub(first_pts) as f64) / 1000.0;
                    if am.elapsed_ms - rel_ms > MAX_CLOCK_DRIFT_MS {
                        am.elapsed_ms = rel_ms;
                    }
                }

                let upload_res = match &frame {
                    VideoFrame::Nv12(f) => renderer.upload_movie_nv12(
                        id,
                        Some(&am.path),
                        f.width,
                        f.height,
                        &f.y,
                        &f.uv,
                    ),
                    VideoFrame::I420(f) => renderer.upload_movie_yuv420(
                        id,
                        Some(&am.path),
                        f.width,
                        f.height,
                        &f.y,
                        &f.u,
                        &f.v,
                    ),
                };
                if let Err(err) = upload_res {
                    tracing::warn!(%err, path = %am.path, "movie GPU upload failed");
                }
                am.worker.recycle(frame);
            }

            host.sync_movie_state(id, am.elapsed_ms, am.duration_ms, !am.finished, am.finished);
        }
    }

    #[cfg(target_os = "android")]
    fn start_movie(
        &self,
        rel_path: &str,
        looping: bool,
        audio: Option<&mut AudioBridge>,
    ) -> Option<ActiveMovie> {
        let source = match &self.backend {
            VideoSourceBackend::Remote(client) => {
                let spec = client.resolve_movie(rel_path)?;
                tracing::info!(
                    path = rel_path,
                    url = %spec.url,
                    size = spec.size,
                    looping,
                    "starting Android MediaNDK remote WebM stream"
                );
                AndroidMovieSource::Url(spec.url)
            }
            VideoSourceBackend::Local { data_root, seed } => {
                let norm = rel_path.trim().trim_start_matches("./").replace('\\', "/");
                let direct = data_root.join(&norm);
                let path = if direct.is_file() {
                    direct
                } else {
                    let with_movie = data_root.join("movie").join(&norm);
                    if with_movie.is_file() {
                        with_movie
                    } else {
                        return None;
                    }
                };
                tracing::info!(
                    path = rel_path,
                    looping,
                    "starting Android MediaNDK local WebM"
                );
                AndroidMovieSource::LocalEncrypted {
                    path,
                    seed: seed.clone(),
                    rel_name: rel_path.to_owned(),
                }
            }
        };

        let (audio_stream_id, producer) = match audio {
            Some(ab) => match ab.create_movie_audio_stream(DEFAULT_SAMPLE_RATE) {
                Some((sid, prod)) => (Some(sid), Some(prod)),
                None => (None, None),
            },
            None => (None, None),
        };

        let worker = AndroidMovieWorker::spawn(source, looping, producer);
        worker.set_paused(self.paused);
        Some(ActiveMovie {
            path: rel_path.to_owned(),
            looping,
            clock_started: false,
            first_pts_us: None,
            elapsed_ms: 0.0,
            duration_ms: 0.0,
            finished: false,
            pending_frame: None,
            audio_stream_id,
            worker,
        })
    }
}
