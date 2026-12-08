//! Real-time `cpal` 48 kHz stereo audio output and `Host` <-> `m2-audio` command/RMS bridge.

use std::collections::HashMap;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use m2_audio::{
    AudioController, AudioEngine, AudioRenderer, DEFAULT_SAMPLE_RATE, ExternalStreamConfig,
    ExternalStreamId, LoopBehavior, MixerConfig, PcmRingProducer, PlayOptions,
};
use m2_host::{Host, SoundCommand};

/// Owns the real-time `cpal` output stream and bridges M2LIB `Sound` commands + voice RMS levels.
pub struct AudioBridge {
    controller: AudioController,
    _stream: Option<cpal::Stream>,
    /// Tracks active voice handles and whether they are character dialogue voices for lip-sync.
    active_handles: HashMap<i32, bool>,
}

impl AudioBridge {
    /// Initializes `m2-audio` and opens a non-blocking 48 kHz stereo `cpal` output stream.
    ///
    /// If no OS audio device is available (e.g. headless CI), keeps the `AudioController` alive
    /// without a stream so the game still runs cleanly.
    pub fn new(enable_output: bool) -> Self {
        let (stream, sample_rate) = if enable_output {
            match open_cpal_output() {
                Ok((s, _sr, ctrl)) => {
                    return Self {
                        controller: ctrl,
                        _stream: Some(s),
                        active_handles: HashMap::new(),
                    };
                }
                Err(e) => {
                    tracing::warn!("audio output unavailable ({e}); continuing muted");
                    (None, DEFAULT_SAMPLE_RATE)
                }
            }
        } else {
            (None, DEFAULT_SAMPLE_RATE)
        };

        let cfg = MixerConfig {
            sample_rate,
            ..MixerConfig::default()
        };
        // INVARIANT: `DEFAULT_SAMPLE_RATE` (48_000 Hz) with default mixer settings is always valid.
        let (controller, _unused_renderer) =
            AudioEngine::create(cfg).expect("valid default sample rate");
        Self {
            controller,
            _stream: stream,
            active_handles: HashMap::new(),
        }
    }

    /// Creates a lock-free external stereo PCM ring stream for WebM/Opus video audio.
    pub fn create_movie_audio_stream(&mut self) -> Option<(ExternalStreamId, PcmRingProducer)> {
        let cfg = ExternalStreamConfig {
            sample_rate: DEFAULT_SAMPLE_RATE,
            capacity_frames: 48_000, // 1 second ring buffer
            volume: 1.0,
            group: None,
        };
        self.controller.create_external_stream(cfg).ok()
    }

    /// Removes a finished movie audio stream from the mixer.
    pub fn remove_movie_audio_stream(&self, id: ExternalStreamId) {
        let _ = self.controller.remove_external_stream(id);
    }

    /// Drains all pending `SoundCommand`s from `host`, loads sound/voice PSB archives from `Vfs`
    /// on demand, dispatches playback commands to `m2-audio`, and feeds live voice RMS levels back
    /// into `host` for E-mote lip-sync.
    pub fn sync_with_host(&mut self, host: &mut Host) {
        self.controller.poll();

        let cmds = host.drain_sound_commands();
        for cmd in cmds {
            self.apply_command(host, cmd);
        }

        // Feed live RMS telemetry from the lock-free audio thread back to `Host` / E-mote lip-sync.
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
                if let Some(arc_name) = archive {
                    if self.ensure_archive_loaded(host, &arc_name) {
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
            if let Ok(bytes) = host.read_vfs_file(&path) {
                if self.controller.load_psb_archive(archive, bytes).is_ok() {
                    tracing::debug!(archive, path, "loaded sound archive into m2-audio");
                    return true;
                }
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
            if let Ok(bytes) = host.read_vfs_file(&path) {
                if self.controller.load_psb_archive(&path, bytes).is_ok() {
                    return Some(path);
                }
            }
        }
        None
    }
}

fn open_cpal_output() -> anyhow::Result<(cpal::Stream, u32, AudioController)> {
    let cpal_host = cpal::default_host();
    let device = cpal_host
        .default_output_device()
        .ok_or_else(|| anyhow::anyhow!("no default audio output device"))?;
    let default_cfg = device.default_output_config()?;
    let sample_rate = default_cfg.sample_rate().0.clamp(8_000, 192_000);
    let channels = usize::from(default_cfg.channels().max(1));
    let sample_format = default_cfg.sample_format();
    let stream_cfg: cpal::StreamConfig = default_cfg.into();

    let (controller, renderer) = AudioEngine::create(MixerConfig {
        sample_rate,
        ..MixerConfig::default()
    })?;

    let err_fn = |err: cpal::StreamError| {
        tracing::warn!("cpal stream error: {err}");
    };

    let stream = match sample_format {
        cpal::SampleFormat::F32 => {
            build_f32_stream(&device, &stream_cfg, channels, renderer, err_fn)?
        }
        cpal::SampleFormat::I16 => {
            build_i16_stream(&device, &stream_cfg, channels, renderer, err_fn)?
        }
        cpal::SampleFormat::U16 => {
            build_u16_stream(&device, &stream_cfg, channels, renderer, err_fn)?
        }
        other => anyhow::bail!("unsupported cpal sample format: {other:?}"),
    };
    stream.play()?;
    tracing::info!(
        sample_rate,
        channels,
        ?sample_format,
        "cpal audio stream started"
    );
    Ok((stream, sample_rate, controller))
}

fn build_f32_stream<E>(
    device: &cpal::Device,
    cfg: &cpal::StreamConfig,
    channels: usize,
    mut renderer: AudioRenderer,
    err_fn: E,
) -> anyhow::Result<cpal::Stream>
where
    E: FnMut(cpal::StreamError) + Send + 'static,
{
    let mut stereo_buf = Vec::<f32>::new();
    let stream = device.build_output_stream(
        cfg,
        move |data: &mut [f32], _| {
            if channels == 2 {
                renderer.render_interleaved_f32(data);
            } else {
                let frames = data.len() / channels;
                if stereo_buf.len() < frames * 2 {
                    stereo_buf.resize(frames * 2, 0.0);
                }
                renderer.render_interleaved_f32(&mut stereo_buf[..frames * 2]);
                for f in 0..frames {
                    let l = stereo_buf[f * 2];
                    let r = stereo_buf[f * 2 + 1];
                    if channels == 1 {
                        data[f] = 0.5 * (l + r);
                    } else {
                        data[f * channels] = l;
                        data[f * channels + 1] = r;
                        for ch in 2..channels {
                            data[f * channels + ch] = 0.0;
                        }
                    }
                }
            }
        },
        err_fn,
        None,
    )?;
    Ok(stream)
}

fn build_i16_stream<E>(
    device: &cpal::Device,
    cfg: &cpal::StreamConfig,
    channels: usize,
    mut renderer: AudioRenderer,
    err_fn: E,
) -> anyhow::Result<cpal::Stream>
where
    E: FnMut(cpal::StreamError) + Send + 'static,
{
    let mut stereo_buf = Vec::<f32>::new();
    let stream = device.build_output_stream(
        cfg,
        move |data: &mut [i16], _| {
            let frames = data.len() / channels;
            if stereo_buf.len() < frames * 2 {
                stereo_buf.resize(frames * 2, 0.0);
            }
            renderer.render_interleaved_f32(&mut stereo_buf[..frames * 2]);
            for f in 0..frames {
                let l = (stereo_buf[f * 2].clamp(-1.0, 1.0) * 32767.0) as i16;
                let r = (stereo_buf[f * 2 + 1].clamp(-1.0, 1.0) * 32767.0) as i16;
                if channels == 1 {
                    data[f] = ((i32::from(l) + i32::from(r)) / 2) as i16;
                } else {
                    data[f * channels] = l;
                    data[f * channels + 1] = r;
                    for ch in 2..channels {
                        data[f * channels + ch] = 0;
                    }
                }
            }
        },
        err_fn,
        None,
    )?;
    Ok(stream)
}

fn build_u16_stream<E>(
    device: &cpal::Device,
    cfg: &cpal::StreamConfig,
    channels: usize,
    mut renderer: AudioRenderer,
    err_fn: E,
) -> anyhow::Result<cpal::Stream>
where
    E: FnMut(cpal::StreamError) + Send + 'static,
{
    let mut stereo_buf = Vec::<f32>::new();
    let stream = device.build_output_stream(
        cfg,
        move |data: &mut [u16], _| {
            let frames = data.len() / channels;
            if stereo_buf.len() < frames * 2 {
                stereo_buf.resize(frames * 2, 0.0);
            }
            renderer.render_interleaved_f32(&mut stereo_buf[..frames * 2]);
            for f in 0..frames {
                let l = ((stereo_buf[f * 2].clamp(-1.0, 1.0) * 0.5 + 0.5) * 65535.0) as u16;
                let r = ((stereo_buf[f * 2 + 1].clamp(-1.0, 1.0) * 0.5 + 0.5) * 65535.0) as u16;
                if channels == 1 {
                    data[f] = ((u32::from(l) + u32::from(r)) / 2) as u16;
                } else {
                    data[f * channels] = l;
                    data[f * channels + 1] = r;
                    for ch in 2..channels {
                        data[f * channels + ch] = 32768;
                    }
                }
            }
        },
        err_fn,
        None,
    )?;
    Ok(stream)
}
