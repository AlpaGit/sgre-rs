//! Real-time Android AAudio (`libaaudio.so`, API 26+) audio output and `Host` <-> `m2-audio`
//! command / RMS lip-sync bridge.
//!
//! Links directly against Android's C AAudio NDK API (`min_sdk = 26`) with zero C++ (`oboe` /
//! `libc++_shared.so`) and zero JNI overhead. On non-Android targets (desktop unit tests), keeps
//! the portable `AudioController` active without opening an OS audio device.

use std::collections::HashMap;

use m2_audio::{
    AudioController, AudioEngine, DEFAULT_SAMPLE_RATE, ExternalStreamConfig, ExternalStreamId,
    LoopBehavior, MixerConfig, PcmRingProducer, PlayOptions,
};
use m2_host::{Host, SoundCommand};

#[cfg(target_os = "android")]
use aaudio_backend::AAudioOutput;

/// Owns the real-time AAudio output stream and bridges M2LIB `Sound` commands + voice RMS levels.
pub struct AudioBridge {
    controller: AudioController,
    #[cfg(target_os = "android")]
    stream: Option<AAudioOutput>,
    sample_rate: u32,
    paused: bool,
    /// Tracks active voice handles and whether they are character dialogue voices for lip-sync.
    active_handles: HashMap<i32, bool>,
}

impl AudioBridge {
    /// Initializes `m2-audio` and opens a low-latency stereo AAudio output stream on Android.
    ///
    /// If AAudio cannot be opened, continues muted so gameplay never fails.
    pub fn new(enable_output: bool) -> Self {
        #[cfg(target_os = "android")]
        if enable_output {
            match AAudioOutput::open() {
                Ok((stream, sample_rate, controller)) => {
                    return Self {
                        controller,
                        stream: Some(stream),
                        sample_rate,
                        paused: false,
                        active_handles: HashMap::new(),
                    };
                }
                Err(err) => {
                    tracing::warn!(%err, "AAudio output unavailable; continuing muted");
                }
            }
        }
        #[cfg(not(target_os = "android"))]
        let _ = enable_output;

        let cfg = MixerConfig {
            sample_rate: DEFAULT_SAMPLE_RATE,
            ..MixerConfig::default()
        };
        // INVARIANT: `DEFAULT_SAMPLE_RATE` (48_000 Hz) with default mixer settings is always valid.
        let (controller, _unused_renderer) =
            AudioEngine::create(cfg).expect("valid default sample rate");
        Self {
            controller,
            #[cfg(target_os = "android")]
            stream: None,
            sample_rate: DEFAULT_SAMPLE_RATE,
            paused: false,
            active_handles: HashMap::new(),
        }
    }

    /// Returns the active output sample rate in Hz.
    #[inline]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Pauses AAudio playback when the Android activity enters `Suspended`.
    pub fn pause(&mut self) {
        if self.paused {
            return;
        }
        #[cfg(target_os = "android")]
        if let Some(stream) = &self.stream {
            if let Err(err) = stream.pause() {
                tracing::warn!(%err, "failed to pause AAudio stream");
                return;
            }
        }
        self.paused = true;
    }

    /// Resumes AAudio playback when the Android activity returns to `Resumed`.
    pub fn resume(&mut self) {
        if !self.paused {
            return;
        }
        #[cfg(target_os = "android")]
        if let Some(stream) = &self.stream {
            if let Err(err) = stream.resume() {
                tracing::warn!(%err, "failed to resume AAudio stream");
                return;
            }
        }
        self.paused = false;
    }

    /// Creates a lock-free external stereo PCM ring stream for WebM Opus audio at `sample_rate`.
    pub fn create_movie_audio_stream(
        &mut self,
        sample_rate: u32,
    ) -> Option<(ExternalStreamId, PcmRingProducer)> {
        let rate = sample_rate.clamp(8_000, 192_000);
        let cfg = ExternalStreamConfig {
            sample_rate: rate,
            capacity_frames: rate as usize, // 1 second ring buffer
            volume: 1.0,
            group: None,
        };
        self.controller.create_external_stream(cfg).ok()
    }

    /// Clears buffered movie audio frames (e.g. when looping a video).
    pub fn clear_movie_audio_stream(&self, id: ExternalStreamId) {
        let _ = self.controller.clear_external_stream(id);
    }

    /// Unregisters a finished movie audio stream from the mixer.
    pub fn remove_movie_audio_stream(&self, id: ExternalStreamId) {
        let _ = self.controller.remove_external_stream(id);
    }

    /// Drains pending `SoundCommand`s from `host`, loads sound/voice PSB archives on demand,
    /// dispatches playback commands to `m2-audio`, and feeds live voice RMS back into `host`.
    pub fn sync_with_host(&mut self, host: &mut Host) {
        self.controller.poll();

        let cmds = host.drain_sound_commands();
        for cmd in cmds {
            self.apply_command(host, cmd);
        }

        let mut max_lip_rms = 0.0f32;
        let mut finished = Vec::new();
        for (&handle, &is_voice) in &self.active_handles {
            if self.controller.is_voice_playing(handle) {
                let rms = self.controller.voice_rms(handle);
                host.set_voice_level(handle, rms);
                if is_voice {
                    max_lip_rms = max_lip_rms.max(rms);
                }
            } else if !self.controller.is_voice_paused(handle) {
                finished.push(handle);
            }
        }
        for h in finished {
            self.active_handles.remove(&h);
            host.set_voice_level(h, 0.0);
        }
        host.set_lip_sync_level(max_lip_rms);
    }

    fn apply_command(&mut self, host: &Host, cmd: SoundCommand) {
        match cmd.kind {
            "loadArchive" => {
                self.ensure_archive_loaded(host, &cmd.archive);
            }
            "unloadArchive" => {
                self.controller.unload_archive(&cmd.archive);
            }
            "playVoice" => {
                let archive = if cmd.archive.is_empty() {
                    self.resolve_archive_for_label(host, &cmd.label)
                } else {
                    Some(cmd.archive.clone())
                };
                if let Some(arc_name) = archive
                    && self.ensure_archive_loaded(host, &arc_name)
                {
                    let opts = PlayOptions {
                        group: cmd.group,
                        volume: cmd.volume,
                        pitch: cmd.pitch,
                        pan: cmd.pan,
                        loop_behavior: if cmd.looping {
                            LoopBehavior::Loop
                        } else {
                            LoopBehavior::FromMetadata
                        },
                        fade_in_ms: cmd.fade_ms,
                        ..PlayOptions::default()
                    };
                    if self
                        .controller
                        .play_voice_with_handle(cmd.handle, &arc_name, &cmd.label, opts)
                        .is_ok()
                    {
                        let is_voice = arc_name.to_ascii_lowercase().contains("voice")
                            || cmd.label.to_ascii_lowercase().starts_with("vo");
                        self.active_handles.insert(cmd.handle, is_voice);
                    }
                }
            }
            "stopVoice" => {
                let _ = self.controller.stop_voice(cmd.handle);
                self.active_handles.remove(&cmd.handle);
            }
            "pauseVoice" => {
                let _ = self.controller.pause_voice(cmd.handle);
            }
            "resumeVoice" => {
                let _ = self.controller.resume_voice(cmd.handle);
            }
            "setVoiceVolume" => {
                let _ = self.controller.set_voice_volume(cmd.handle, cmd.volume);
            }
            "animateVoiceVolume" => {
                let _ = self
                    .controller
                    .fade_volume(cmd.handle, cmd.volume, cmd.fade_ms);
            }
            "setVoicePitch" | "animateVoicePitch" => {
                let _ = self.controller.set_voice_pitch(cmd.handle, cmd.pitch);
            }
            "setVoicePan" | "animateVoicePan" => {
                let _ = self.controller.set_voice_pan(cmd.handle, cmd.pan);
            }
            "setVoiceGroup" => {
                let _ = self.controller.set_voice_group(cmd.handle, cmd.group);
            }
            "setGroupVolume" | "animateGroupVolume" => {
                let _ = self.controller.set_group_volume(cmd.group, cmd.volume);
            }
            "stopGroup" => {
                let _ = self.controller.stop_group(cmd.group);
            }
            "pauseGroup" => {
                let _ = self.controller.pause_group(cmd.group);
            }
            "resumeGroup" => {
                let _ = self.controller.resume_group(cmd.group);
            }
            "setArchiveVolume" | "animateArchiveVolume" => {
                let _ = self.controller.set_archive_volume(&cmd.archive, cmd.volume);
            }
            "stopArchive" => {
                let _ = self.controller.stop_archive(&cmd.archive);
            }
            "setMasterVolume" | "animateMasterVolume" => {
                let _ = self.controller.set_master_volume(cmd.volume);
            }
            "setMute" => {
                let _ = self.controller.set_mute(cmd.volume <= 0.0);
            }
            "stopAll" => {
                let _ = self.controller.stop_all();
                self.active_handles.clear();
            }
            _ => {}
        }
    }

    fn ensure_archive_loaded(&mut self, host: &Host, archive: &str) -> bool {
        if archive.is_empty() {
            return false;
        }
        if self.controller.is_archive_loaded(archive) {
            return true;
        }
        let candidates = [
            archive.to_owned(),
            format!("sound/{archive}"),
            format!("sound/{archive}.psb"),
            format!("voice/{archive}"),
            format!("voice/{archive}.psb"),
        ];
        for path in candidates {
            if let Ok(bytes) = host.read_vfs_file(&path)
                && self.controller.load_psb_archive(archive, bytes).is_ok()
            {
                tracing::debug!(archive, path, "loaded sound archive into m2-audio");
                return true;
            }
        }
        false
    }

    fn resolve_archive_for_label(&mut self, host: &Host, label: &str) -> Option<String> {
        // First search already-loaded sound banks (e.g. `syssearc` containing `cursor`, `ok`,
        // `cancel`, `gamestart`, `error`, `page`) matching M2LIB's single-argument `playVoice`.
        if let Some(arc) = self.controller.find_archive_for_label(label) {
            return Some(arc.to_owned());
        }
        let candidates = [
            format!("sound/{label}"),
            format!("voice/{label}"),
            label.to_owned(),
        ];
        for path in candidates {
            if let Ok(bytes) = host.read_vfs_file(&path)
                && self.controller.load_psb_archive(&path, bytes).is_ok()
            {
                return Some(path);
            }
        }
        None
    }
}

#[cfg(target_os = "android")]
mod aaudio_backend {
    use std::ffi::c_void;
    use std::ptr::{self, NonNull};
    use std::sync::atomic::{AtomicBool, Ordering};

    use anyhow::{Result, bail};
    use m2_audio::{AudioController, AudioEngine, AudioRenderer, MixerConfig};

    type AAudioResult = i32;
    const AAUDIO_OK: AAudioResult = 0;
    const AAUDIO_DIRECTION_OUTPUT: i32 = 0;
    const AAUDIO_FORMAT_PCM_I16: i32 = 1;
    const AAUDIO_FORMAT_PCM_FLOAT: i32 = 2;
    const AAUDIO_SHARING_MODE_SHARED: i32 = 1;
    const AAUDIO_PERFORMANCE_MODE_LOW_LATENCY: i32 = 12;
    const AAUDIO_CALLBACK_RESULT_CONTINUE: i32 = 0;

    /// Scratch stereo frames rendered per chunk when converting `f32` -> `i16` or mono.
    const SCRATCH_FRAMES: usize = 1024;

    #[repr(C)]
    struct AAudioStreamBuilder {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct AAudioStream {
        _private: [u8; 0],
    }

    type AAudioDataCallback =
        unsafe extern "C" fn(*mut AAudioStream, *mut c_void, *mut c_void, i32) -> i32;
    type AAudioErrorCallback = unsafe extern "C" fn(*mut AAudioStream, *mut c_void, AAudioResult);

    #[link(name = "aaudio")]
    unsafe extern "C" {
        fn AAudio_createStreamBuilder(builder: *mut *mut AAudioStreamBuilder) -> AAudioResult;
        fn AAudioStreamBuilder_delete(builder: *mut AAudioStreamBuilder) -> AAudioResult;
        fn AAudioStreamBuilder_setDirection(builder: *mut AAudioStreamBuilder, direction: i32);
        fn AAudioStreamBuilder_setSharingMode(builder: *mut AAudioStreamBuilder, sharing_mode: i32);
        fn AAudioStreamBuilder_setPerformanceMode(
            builder: *mut AAudioStreamBuilder,
            performance_mode: i32,
        );
        fn AAudioStreamBuilder_setFormat(builder: *mut AAudioStreamBuilder, format: i32);
        fn AAudioStreamBuilder_setChannelCount(builder: *mut AAudioStreamBuilder, count: i32);
        fn AAudioStreamBuilder_setSampleRate(builder: *mut AAudioStreamBuilder, sample_rate: i32);
        fn AAudioStreamBuilder_setDataCallback(
            builder: *mut AAudioStreamBuilder,
            callback: AAudioDataCallback,
            user_data: *mut c_void,
        );
        fn AAudioStreamBuilder_setErrorCallback(
            builder: *mut AAudioStreamBuilder,
            callback: AAudioErrorCallback,
            user_data: *mut c_void,
        );
        fn AAudioStreamBuilder_openStream(
            builder: *mut AAudioStreamBuilder,
            stream: *mut *mut AAudioStream,
        ) -> AAudioResult;
        fn AAudioStream_getSampleRate(stream: *mut AAudioStream) -> i32;
        fn AAudioStream_getChannelCount(stream: *mut AAudioStream) -> i32;
        fn AAudioStream_getFormat(stream: *mut AAudioStream) -> i32;
        fn AAudioStream_requestStart(stream: *mut AAudioStream) -> AAudioResult;
        fn AAudioStream_requestPause(stream: *mut AAudioStream) -> AAudioResult;
        fn AAudioStream_requestStop(stream: *mut AAudioStream) -> AAudioResult;
        fn AAudioStream_close(stream: *mut AAudioStream) -> AAudioResult;
    }

    struct CallbackState {
        renderer: Option<AudioRenderer>,
        format: i32,
        channels: usize,
        // Pre-allocated once before stream start; reused on every real-time callback.
        stereo_scratch: Vec<f32>,
        disconnected: AtomicBool,
    }

    unsafe extern "C" fn data_callback(
        _stream: *mut AAudioStream,
        user_data: *mut c_void,
        audio_data: *mut c_void,
        num_frames: i32,
    ) -> i32 {
        if user_data.is_null() || audio_data.is_null() || num_frames <= 0 {
            return AAUDIO_CALLBACK_RESULT_CONTINUE;
        }
        // SAFETY: `CallbackState` is exclusively accessed by AAudio's serialized real-time callback
        // thread once `requestStart` has been called, and stays alive until after `AAudioStream_close`.
        let state = unsafe { &mut *(user_data as *mut CallbackState) };
        let Some(renderer) = state.renderer.as_mut() else {
            return AAUDIO_CALLBACK_RESULT_CONTINUE;
        };
        let frames = num_frames as usize;
        let channels = state.channels.max(1);

        match state.format {
            AAUDIO_FORMAT_PCM_FLOAT => {
                // SAFETY: `audio_data` holds `frames * channels` `f32` samples per AAudio contract.
                let out = unsafe {
                    std::slice::from_raw_parts_mut(audio_data.cast::<f32>(), frames * channels)
                };
                if channels == 2 {
                    renderer.render_interleaved_f32(out);
                } else {
                    for chunk in out.chunks_mut(channels * SCRATCH_FRAMES) {
                        let n = chunk.len() / channels;
                        let stereo = &mut state.stereo_scratch[..n * 2];
                        renderer.render_interleaved_f32(stereo);
                        for (dst, lr) in
                            chunk.chunks_exact_mut(channels).zip(stereo.chunks_exact(2))
                        {
                            if channels == 1 {
                                dst[0] = 0.5 * (lr[0] + lr[1]);
                            } else {
                                dst[0] = lr[0];
                                dst[1] = lr[1];
                                dst[2..].fill(0.0);
                            }
                        }
                    }
                }
            }
            AAUDIO_FORMAT_PCM_I16 => {
                // SAFETY: `audio_data` holds `frames * channels` `i16` samples per AAudio contract.
                let out = unsafe {
                    std::slice::from_raw_parts_mut(audio_data.cast::<i16>(), frames * channels)
                };
                for chunk in out.chunks_mut(channels * SCRATCH_FRAMES) {
                    let n = chunk.len() / channels;
                    let stereo = &mut state.stereo_scratch[..n * 2];
                    renderer.render_interleaved_f32(stereo);
                    for (dst, lr) in chunk.chunks_exact_mut(channels).zip(stereo.chunks_exact(2)) {
                        let l = (lr[0].clamp(-1.0, 1.0) * 32767.0) as i16;
                        let r = (lr[1].clamp(-1.0, 1.0) * 32767.0) as i16;
                        if channels == 1 {
                            dst[0] = ((i32::from(l) + i32::from(r)) / 2) as i16;
                        } else {
                            dst[0] = l;
                            dst[1] = r;
                            dst[2..].fill(0);
                        }
                    }
                }
            }
            _ => {}
        }

        AAUDIO_CALLBACK_RESULT_CONTINUE
    }

    unsafe extern "C" fn error_callback(
        _stream: *mut AAudioStream,
        user_data: *mut c_void,
        error: AAudioResult,
    ) {
        if !user_data.is_null() {
            // SAFETY: Valid `CallbackState` pointer; `AtomicBool` store is signal-safe.
            let state = unsafe { &*(user_data as *const CallbackState) };
            state.disconnected.store(true, Ordering::Release);
        }
        tracing::warn!(error, "AAudio stream error callback triggered");
    }

    pub struct AAudioOutput {
        stream: NonNull<AAudioStream>,
        state: *mut CallbackState,
    }

    impl AAudioOutput {
        /// Opens a shared low-latency stereo AAudio stream (trying 48 kHz then 44.1 kHz,
        /// `PCM_FLOAT` then `PCM_I16`).
        pub fn open() -> Result<(Self, u32, AudioController)> {
            let candidates = [
                (AAUDIO_FORMAT_PCM_FLOAT, 48_000),
                (AAUDIO_FORMAT_PCM_FLOAT, 44_100),
                (AAUDIO_FORMAT_PCM_I16, 48_000),
                (AAUDIO_FORMAT_PCM_I16, 44_100),
                (AAUDIO_FORMAT_PCM_FLOAT, 0),
            ];
            let mut last_err = anyhow::anyhow!("no AAudio configuration succeeded");
            for (fmt, rate) in candidates {
                match Self::try_open(fmt, rate) {
                    Ok(ok) => return Ok(ok),
                    Err(err) => last_err = err,
                }
            }
            Err(last_err)
        }

        fn try_open(
            requested_format: i32,
            requested_rate: i32,
        ) -> Result<(Self, u32, AudioController)> {
            let mut builder: *mut AAudioStreamBuilder = ptr::null_mut();
            // SAFETY: Allocates an `AAudioStreamBuilder`.
            let rc = unsafe { AAudio_createStreamBuilder(&mut builder) };
            if rc != AAUDIO_OK || builder.is_null() {
                bail!("AAudio_createStreamBuilder failed: {rc}");
            }

            let state_ptr = Box::into_raw(Box::new(CallbackState {
                renderer: None,
                format: requested_format,
                channels: 2,
                stereo_scratch: vec![0.0f32; SCRATCH_FRAMES * 2],
                disconnected: AtomicBool::new(false),
            }));

            let mut stream_ptr: *mut AAudioStream = ptr::null_mut();
            // SAFETY: Valid `builder` and stable `state_ptr`.
            let open_rc = unsafe {
                AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_OUTPUT);
                AAudioStreamBuilder_setSharingMode(builder, AAUDIO_SHARING_MODE_SHARED);
                AAudioStreamBuilder_setPerformanceMode(
                    builder,
                    AAUDIO_PERFORMANCE_MODE_LOW_LATENCY,
                );
                AAudioStreamBuilder_setFormat(builder, requested_format);
                AAudioStreamBuilder_setChannelCount(builder, 2);
                if requested_rate > 0 {
                    AAudioStreamBuilder_setSampleRate(builder, requested_rate);
                }
                AAudioStreamBuilder_setDataCallback(builder, data_callback, state_ptr.cast());
                AAudioStreamBuilder_setErrorCallback(builder, error_callback, state_ptr.cast());
                let res = AAudioStreamBuilder_openStream(builder, &mut stream_ptr);
                let _ = AAudioStreamBuilder_delete(builder);
                res
            };

            if open_rc != AAUDIO_OK || stream_ptr.is_null() {
                // SAFETY: Stream did not open, so callback never fired.
                unsafe { drop(Box::from_raw(state_ptr)) };
                bail!("AAudioStreamBuilder_openStream failed: {open_rc}");
            }

            // SAFETY: `stream_ptr` is open and not yet started, so we exclusively own `state_ptr`.
            let (sample_rate, channels, actual_format) = unsafe {
                let sr = AAudioStream_getSampleRate(stream_ptr).clamp(8_000, 192_000) as u32;
                let ch = AAudioStream_getChannelCount(stream_ptr).max(1) as usize;
                let fmt = AAudioStream_getFormat(stream_ptr);
                (sr, ch, fmt)
            };

            let (controller, renderer) = AudioEngine::create(MixerConfig {
                sample_rate,
                ..MixerConfig::default()
            })?;

            // SAFETY: Stream has not started yet; publish `renderer`, `format`, `channels`
            // before calling `AAudioStream_requestStart`.
            unsafe {
                let st = &mut *state_ptr;
                st.renderer = Some(renderer);
                st.format = actual_format;
                st.channels = channels;
            }

            // SAFETY: Starts AAudio real-time callback thread.
            let start_rc = unsafe { AAudioStream_requestStart(stream_ptr) };
            if start_rc != AAUDIO_OK {
                unsafe {
                    let _ = AAudioStream_close(stream_ptr);
                    drop(Box::from_raw(state_ptr));
                }
                bail!("AAudioStream_requestStart failed: {start_rc}");
            }

            tracing::info!(
                sample_rate,
                channels,
                format = actual_format,
                "Android AAudio stream started"
            );

            // INVARIANT: `stream_ptr` was checked non-null above.
            let stream = NonNull::new(stream_ptr).expect("non-null AAudioStream");
            Ok((
                Self {
                    stream,
                    state: state_ptr,
                },
                sample_rate,
                controller,
            ))
        }

        pub fn pause(&self) -> Result<()> {
            // SAFETY: Valid open `AAudioStream*`.
            let rc = unsafe { AAudioStream_requestPause(self.stream.as_ptr()) };
            if rc == AAUDIO_OK {
                Ok(())
            } else {
                bail!("AAudioStream_requestPause failed: {rc}")
            }
        }

        pub fn resume(&self) -> Result<()> {
            // SAFETY: Valid open `AAudioStream*`.
            let rc = unsafe { AAudioStream_requestStart(self.stream.as_ptr()) };
            if rc == AAUDIO_OK {
                Ok(())
            } else {
                bail!("AAudioStream_requestStart failed: {rc}")
            }
        }
    }

    impl Drop for AAudioOutput {
        fn drop(&mut self) {
            // SAFETY: Stop and close stream BEFORE freeing `CallbackState` so the AAudio callback
            // thread has exited completely.
            unsafe {
                let _ = AAudioStream_requestStop(self.stream.as_ptr());
                let _ = AAudioStream_close(self.stream.as_ptr());
                drop(Box::from_raw(self.state));
            }
        }
    }
}
