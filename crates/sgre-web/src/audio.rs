//! Single-threaded `m2-audio::AudioMixer` bridge for WebAudio (`AudioWorkletNode` / fallback).
//!
//! Consumes `Host::drain_sound_commands()`, lazily loads PSB v3 `sound` / `voice` archives from
//! the VFS, mixes stereo 48 kHz `f32` PCM with zero heap allocations inside
//! [`WebAudioBridge::render_interleaved_f32`], and feeds live voice RMS levels back into `Host`
//! for E-mote lip-sync.

use std::collections::HashMap;

use m2_audio::{
    ArchiveCacheConfig, AudioMixer, DEFAULT_SAMPLE_RATE, LoopBehavior, MixerConfig, PlayOptions,
};
use m2_host::{Host, SoundCommand};

/// Bounded LRU archive cache limit for WebAssembly audio (24 MiB of encoded MS-ADPCM/PCM PSB).
const WEB_AUDIO_CACHE_BYTES: usize = 24 * 1024 * 1024;

/// Direct single-threaded `Host` <-> `m2-audio::AudioMixer` bridge for WebAudio output.
pub struct WebAudioBridge {
    mixer: AudioMixer,
    /// Maps active voice handles to whether they are character dialogue voices (lip-sync source).
    active_handles: HashMap<i32, bool>,
    /// Reusable scratch list for finished handles to keep `sync_with_host` allocation-free.
    finished_scratch: Vec<i32>,
    game_master_volume: f32,
    game_muted: bool,
    user_volume: f32,
    user_muted: bool,
}

impl WebAudioBridge {
    /// Creates a new [`WebAudioBridge`] configured for `sample_rate` Hz (clamped to valid range,
    /// defaulting to 48 kHz).
    pub fn new(sample_rate: u32) -> Self {
        let clamped_sr = if sample_rate == 0 {
            DEFAULT_SAMPLE_RATE
        } else {
            sample_rate.clamp(m2_audio::MIN_SAMPLE_RATE, m2_audio::MAX_SAMPLE_RATE)
        };
        let cfg = MixerConfig {
            sample_rate: clamped_sr,
            archive_cache: ArchiveCacheConfig {
                max_archives: 64,
                max_bytes: WEB_AUDIO_CACHE_BYTES,
            },
            ..MixerConfig::default()
        };
        // INVARIANT: `clamped_sr` is clamped inside `MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE`.
        let mixer = AudioMixer::new(cfg).expect("clamped sample rate is valid");
        Self {
            mixer,
            active_handles: HashMap::with_capacity(32),
            finished_scratch: Vec::with_capacity(16),
            game_master_volume: 1.0,
            game_muted: false,
            user_volume: 1.0,
            user_muted: false,
        }
    }

    /// Returns the configured mixer sample rate in Hz.
    #[inline]
    pub const fn sample_rate(&self) -> u32 {
        self.mixer.sample_rate()
    }

    /// Sets the web UI user volume (`0.0..=1.0`), multiplied with the game's master volume.
    pub fn set_user_volume(&mut self, volume: f32) {
        self.user_volume = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.apply_effective_master();
    }

    /// Sets the web UI mute switch, combined with the game's mute state.
    pub fn set_user_muted(&mut self, muted: bool) {
        self.user_muted = muted;
        self.apply_effective_master();
    }

    /// Returns the number of currently active voices in the mixer.
    #[inline]
    pub fn active_voice_count(&self) -> usize {
        self.mixer.active_voice_count()
    }

    /// Drains all queued `SoundCommand`s from `host` and feeds live voice RMS levels back into
    /// `host` for `Sound::getLevel` and E-mote lip-sync.
    pub fn sync_with_host(&mut self, host: &mut Host) {
        let cmds = host.drain_sound_commands();
        for cmd in cmds {
            self.apply_command(host, cmd);
        }

        let mut max_lip_rms = 0.0f32;
        self.finished_scratch.clear();
        for (&handle, &is_voice) in &self.active_handles {
            if self.mixer.is_voice_playing(handle) {
                let rms = self.mixer.voice_rms(handle);
                host.set_voice_level(handle, rms);
                if is_voice {
                    max_lip_rms = max_lip_rms.max(rms);
                }
            } else if !self.mixer.is_voice_paused(handle) {
                self.finished_scratch.push(handle);
            }
        }
        for &h in &self.finished_scratch {
            self.active_handles.remove(&h);
            host.set_voice_level(h, 0.0);
        }
        host.set_lip_sync_level(max_lip_rms);
    }

    /// Renders interleaved stereo `f32` PCM (`[L0, R0, L1, R1, ...]`) into `out` with zero heap
    /// allocations.
    #[inline]
    pub fn render_interleaved_f32(&mut self, out: &mut [f32]) {
        self.mixer.render_interleaved_f32(out);
    }

    fn apply_effective_master(&mut self) {
        self.mixer
            .set_master_volume(self.game_master_volume * self.user_volume);
        self.mixer.set_mute(self.game_muted || self.user_muted);
    }

    fn apply_command(&mut self, host: &Host, cmd: SoundCommand) {
        match cmd.kind {
            "loadArchive" => {
                self.ensure_archive_loaded(host, &cmd.archive);
            }
            "unloadArchive" => {
                self.mixer.unload_archive(&cmd.archive);
            }
            "playVoice" => {
                let archive = if cmd.archive.is_empty() {
                    self.resolve_archive_for_label(host, &cmd.label)
                } else {
                    Some(cmd.archive)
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
                        .mixer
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
                self.mixer.stop_voice(cmd.handle);
                self.active_handles.remove(&cmd.handle);
            }
            "pauseVoice" => {
                self.mixer.pause_voice(cmd.handle);
            }
            "resumeVoice" => {
                self.mixer.resume_voice(cmd.handle);
            }
            "setVoiceVolume" => {
                self.mixer.set_voice_volume(cmd.handle, cmd.volume);
            }
            "animateVoiceVolume" => {
                self.mixer.fade_volume(cmd.handle, cmd.volume, cmd.fade_ms);
            }
            "setVoicePitch" | "animateVoicePitch" => {
                self.mixer.set_voice_pitch(cmd.handle, cmd.pitch);
            }
            "setVoicePan" | "animateVoicePan" => {
                self.mixer.set_voice_pan(cmd.handle, cmd.pan);
            }
            "setVoiceGroup" => {
                self.mixer.set_voice_group(cmd.handle, cmd.group);
            }
            "setGroupVolume" | "animateGroupVolume" => {
                self.mixer.set_group_volume(cmd.group, cmd.volume);
            }
            "stopGroup" => {
                self.mixer.stop_group(cmd.group);
            }
            "pauseGroup" => {
                self.mixer.pause_group(cmd.group);
            }
            "resumeGroup" => {
                self.mixer.resume_group(cmd.group);
            }
            "setArchiveVolume" | "animateArchiveVolume" => {
                self.mixer.set_archive_volume(&cmd.archive, cmd.volume);
            }
            "stopArchive" => {
                self.mixer.stop_archive(&cmd.archive);
            }
            "setMasterVolume" | "animateMasterVolume" => {
                self.game_master_volume = cmd.volume.clamp(0.0, 4.0);
                self.apply_effective_master();
            }
            "setMute" => {
                self.game_muted = cmd.volume <= 0.0;
                self.apply_effective_master();
            }
            "stopAll" => {
                self.mixer.stop_all();
                self.active_handles.clear();
            }
            _ => {}
        }
    }

    fn ensure_archive_loaded(&mut self, host: &Host, archive: &str) -> bool {
        if archive.is_empty() {
            return false;
        }
        if self.mixer.is_archive_loaded(archive) {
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
                && self.mixer.load_psb_archive(archive, bytes).is_ok()
            {
                tracing::debug!(archive, path, "loaded sound archive into WebAudioBridge");
                return true;
            }
        }
        false
    }

    fn resolve_archive_for_label(&mut self, host: &Host, label: &str) -> Option<String> {
        // First search already-loaded sound banks (e.g. `syssearc` containing `cursor`, `ok`,
        // `cancel`, `gamestart`, `error`, `page`) matching M2LIB's single-argument `playVoice`.
        if let Some(arc) = self.mixer.find_archive_for_label(label) {
            return Some(arc.to_owned());
        }
        let candidates = [
            format!("sound/{label}"),
            format!("voice/{label}"),
            label.to_owned(),
        ];
        for path in candidates {
            if let Ok(bytes) = host.read_vfs_file(&path)
                && self.mixer.load_psb_archive(&path, bytes).is_ok()
            {
                return Some(path);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn web_audio_bridge_renders_silence_and_clamps_volume() {
        let mut bridge = WebAudioBridge::new(48_000);
        assert_eq!(bridge.sample_rate(), 48_000);
        assert_eq!(bridge.active_voice_count(), 0);
        bridge.set_user_volume(0.75);
        bridge.set_user_muted(false);

        let mut buf = [1.0f32; 256];
        bridge.render_interleaved_f32(&mut buf);
        assert!(buf.iter().all(|&s| s == 0.0));
    }
}
