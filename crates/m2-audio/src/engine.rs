//! Lock-free, real-time-safe controller/renderer split (`AudioEngine`, `AudioController`,
//! `AudioRenderer`) ready for OS audio callbacks (`cpal`, AAudio) and portable to
//! `wasm32-unknown-unknown` (no `std::thread` dependency).
//!
//! Architecture:
//! - [`AudioController`] stays on the main/game thread: parses PSB archives, owns the bounded LRU
//!   [`ArchiveCache`], tracks logical group/archive volumes, sends compact [`AudioCommand`] values
//!   over a bounded non-blocking channel, and reads live RMS/playing telemetry from lock-free
//!   atomics.
//! - [`AudioRenderer`] is `Send + 'static` and moves into the OS audio callback closure: drains
//!   pending commands with wait-free `try_recv()`, mixes with zero heap allocations, publishes
//!   atomic RMS telemetry, and returns finished `Arc<LoadedSoundArchive>` references back to the
//!   controller so deallocation happens off the audio thread.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};

use crate::archive::{ArchiveCache, ArchiveCacheConfig, ArchiveId, LoadedSoundArchive};
use crate::dsp::sanitize_volume;
use crate::error::{AudioError, Result};
use crate::external::{
    ExternalStreamConfig, ExternalStreamId, PcmRingConsumer, PcmRingProducer, create_pcm_ring,
};
use crate::mixer::{AudioMixer, MixerConfig, PlayOptions, SlotTelemetry};

/// Default bounded command queue capacity between [`AudioController`] and [`AudioRenderer`].
pub const DEFAULT_COMMAND_QUEUE_CAPACITY: usize = 512;

/// Atomic snapshot slot for one voice inside [`TelemetryTable`].
struct AtomicVoiceTelemetry {
    handle: AtomicI32,
    group: AtomicI32,
    rms_bits: AtomicU32,
    playing: AtomicBool,
    paused: AtomicBool,
}

impl AtomicVoiceTelemetry {
    fn new() -> Self {
        Self {
            handle: AtomicI32::new(0),
            group: AtomicI32::new(0),
            rms_bits: AtomicU32::new(0.0f32.to_bits()),
            playing: AtomicBool::new(false),
            paused: AtomicBool::new(false),
        }
    }
}

struct TelemetryTable {
    // Fixed-size array allocated once at engine creation; shared lock-free with the audio thread.
    slots: Box<[AtomicVoiceTelemetry]>,
    master_rms_bits: AtomicU32,
}

impl TelemetryTable {
    fn new(max_voices: usize) -> Self {
        let mut vec = Vec::with_capacity(max_voices);
        for _ in 0..max_voices {
            vec.push(AtomicVoiceTelemetry::new());
        }
        Self {
            slots: vec.into_boxed_slice(),
            master_rms_bits: AtomicU32::new(0.0f32.to_bits()),
        }
    }

    fn publish(&self, scratch: &[SlotTelemetry], master_rms: f32) {
        for (src, dst) in scratch.iter().zip(self.slots.iter()) {
            dst.handle.store(src.handle, Ordering::Relaxed);
            dst.group.store(src.group, Ordering::Relaxed);
            dst.rms_bits.store(src.rms.to_bits(), Ordering::Relaxed);
            dst.playing.store(src.playing, Ordering::Relaxed);
            dst.paused.store(src.paused, Ordering::Relaxed);
        }
        self.master_rms_bits
            .store(master_rms.to_bits(), Ordering::Relaxed);
    }

    fn voice_rms(&self, handle: i32) -> f32 {
        if handle == 0 {
            return 0.0;
        }
        for slot in self.slots.iter() {
            if slot.handle.load(Ordering::Relaxed) == handle && slot.playing.load(Ordering::Relaxed)
            {
                return f32::from_bits(slot.rms_bits.load(Ordering::Relaxed));
            }
        }
        0.0
    }

    fn group_rms(&self, group: i32) -> f32 {
        let mut sum_sq = 0.0f64;
        for slot in self.slots.iter() {
            if slot.playing.load(Ordering::Relaxed) && slot.group.load(Ordering::Relaxed) == group {
                let r = f64::from(f32::from_bits(slot.rms_bits.load(Ordering::Relaxed)));
                sum_sq += r * r;
            }
        }
        sum_sq.sqrt() as f32
    }

    fn is_voice_playing(&self, handle: i32) -> bool {
        if handle == 0 {
            return false;
        }
        self.slots.iter().any(|slot| {
            slot.handle.load(Ordering::Relaxed) == handle && slot.playing.load(Ordering::Relaxed)
        })
    }

    fn is_voice_paused(&self, handle: i32) -> bool {
        if handle == 0 {
            return false;
        }
        self.slots.iter().any(|slot| {
            slot.handle.load(Ordering::Relaxed) == handle && slot.paused.load(Ordering::Relaxed)
        })
    }

    fn active_voice_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| {
                slot.playing.load(Ordering::Relaxed) || slot.paused.load(Ordering::Relaxed)
            })
            .count()
    }

    fn master_rms(&self) -> f32 {
        f32::from_bits(self.master_rms_bits.load(Ordering::Relaxed))
    }
}

/// Compact control-plane commands sent from [`AudioController`] to [`AudioRenderer`].
///
/// Contains zero `String`s and requires zero hash lookups on the audio thread.
enum AudioCommand {
    Play {
        handle: i32,
        archive_id: ArchiveId,
        archive: Arc<LoadedSoundArchive>,
        track_index: usize,
        options: PlayOptions,
        group_volume: f32,
        archive_volume: f32,
    },
    StopVoice(i32),
    PauseVoice(i32),
    ResumeVoice(i32),
    SetVoiceVolume {
        handle: i32,
        volume: f32,
    },
    FadeVolume {
        handle: i32,
        target: f32,
        duration_ms: f32,
    },
    FadeOutAndStop {
        handle: i32,
        duration_ms: f32,
    },
    SetVoicePitch {
        handle: i32,
        pitch: f32,
    },
    SetVoicePan {
        handle: i32,
        pan: f32,
    },
    SetVoiceGroup {
        handle: i32,
        group: i32,
        group_volume: f32,
    },
    SetVoiceLooping {
        handle: i32,
        looping: bool,
    },
    SetGroupVolume {
        group: i32,
        volume: f32,
    },
    StopGroup(i32),
    PauseGroup(i32),
    ResumeGroup(i32),
    SetArchiveVolume {
        archive_id: ArchiveId,
        volume: f32,
    },
    StopArchive(ArchiveId),
    PauseArchive(ArchiveId),
    ResumeArchive(ArchiveId),
    SetMasterVolume(f32),
    SetMute(bool),
    StopAll,
    PauseAll,
    ResumeAll,
    AddExternalStream {
        id: ExternalStreamId,
        sample_rate: u32,
        group: Option<i32>,
        group_volume: f32,
        consumer: PcmRingConsumer,
    },
    ClearExternalStream(ExternalStreamId),
    RemoveExternalStream(ExternalStreamId),
}

/// Factory creating a paired ([`AudioController`], [`AudioRenderer`]) for thread-safe audio output.
pub struct AudioEngine;

impl AudioEngine {
    /// Creates a new `(AudioController, AudioRenderer)` pair with default command queue capacity.
    ///
    /// Move [`AudioRenderer`] into the OS audio callback (`cpal` / AAudio / WebAudio) and keep
    /// [`AudioController`] on the main game thread.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] if `config.sample_rate` is invalid.
    pub fn create(config: MixerConfig) -> Result<(AudioController, AudioRenderer)> {
        Self::create_with_queue_capacity(config, DEFAULT_COMMAND_QUEUE_CAPACITY)
    }

    /// Creates a new `(AudioController, AudioRenderer)` pair with a custom bounded command queue
    /// capacity.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] if `config.sample_rate` is invalid.
    pub fn create_with_queue_capacity(
        config: MixerConfig,
        queue_capacity: usize,
    ) -> Result<(AudioController, AudioRenderer)> {
        let cap = queue_capacity.max(16);
        let max_voices = config.max_voices.max(1);

        // The renderer owns no ArchiveCache entries; archives are cached on the controller.
        let rt_config = MixerConfig {
            max_voices,
            archive_cache: ArchiveCacheConfig {
                max_archives: 0,
                max_bytes: 0,
            },
            ..config
        };
        let mixer = AudioMixer::new(rt_config)?;

        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<AudioCommand>(cap);
        let (recycle_tx, recycle_rx) =
            mpsc::sync_channel::<Arc<LoadedSoundArchive>>(max_voices.saturating_mul(2).max(64));
        let telemetry = Arc::new(TelemetryTable::new(max_voices));
        // Pre-allocated scratch slice reused by the renderer to snapshot voice slots each block.
        let telemetry_scratch = vec![SlotTelemetry::default(); max_voices].into_boxed_slice();

        let controller = AudioController {
            sample_rate: config.sample_rate,
            archives: ArchiveCache::new(config.archive_cache),
            next_handle: 1,
            next_external_id: 1,
            master_volume: 1.0,
            muted: false,
            group_volumes: HashMap::new(),
            archive_volumes: HashMap::new(),
            cmd_tx,
            recycle_rx,
            telemetry: Arc::clone(&telemetry),
        };

        let renderer = AudioRenderer {
            mixer,
            cmd_rx,
            recycle_tx,
            telemetry,
            telemetry_scratch,
        };

        Ok((controller, renderer))
    }
}

/// Main-thread handle for loading archives, controlling playback, and reading lock-free RMS levels.
pub struct AudioController {
    sample_rate: u32,
    archives: ArchiveCache,
    next_handle: i32,
    next_external_id: u32,
    master_volume: f32,
    muted: bool,
    group_volumes: HashMap<i32, f32>,
    archive_volumes: HashMap<ArchiveId, f32>,
    cmd_tx: SyncSender<AudioCommand>,
    recycle_rx: Receiver<Arc<LoadedSoundArchive>>,
    telemetry: Arc<TelemetryTable>,
}

impl AudioController {
    /// Returns the configured output sample rate in Hz.
    #[inline]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Reclaims and drops finished `Arc<LoadedSoundArchive>` references returned by the audio
    /// thread. Call once per game frame (for example in the main update loop) so memory
    /// deallocation happens off the audio thread.
    pub fn poll(&self) {
        while self.recycle_rx.try_recv().is_ok() {}
    }

    /// Inserts an already-parsed [`LoadedSoundArchive`] into the bounded LRU cache.
    pub fn load_archive(&mut self, archive: Arc<LoadedSoundArchive>) -> ArchiveId {
        self.archives.insert(archive)
    }

    /// Parses raw PSB v3 `id = "sound_archive"` bytes on the main thread and caches the result.
    ///
    /// # Errors
    /// Propagates PSB parsing, codec validation, or empty-archive errors.
    pub fn load_psb_archive(
        &mut self,
        name: impl Into<String>,
        psb_bytes: impl Into<Arc<[u8]>>,
    ) -> Result<ArchiveId> {
        let loaded = LoadedSoundArchive::from_psb_bytes(name, psb_bytes)?;
        Ok(self.load_archive(loaded))
    }

    /// Unloads archive `name` from the main-thread LRU cache. Active voices finish cleanly.
    pub fn unload_archive(&mut self, name: &str) -> bool {
        self.archives.remove(name)
    }

    /// Returns `true` if `name` is currently resident in the LRU cache.
    #[inline]
    pub fn is_archive_loaded(&self, name: &str) -> bool {
        self.archives.contains(name)
    }

    /// Searches loaded archives for a track matching `label` and returns the owning archive name.
    #[inline]
    pub fn find_archive_for_label(&self, label: &str) -> Option<&str> {
        self.archives.find_archive_for_label(label)
    }

    /// Starts playing `label` from loaded archive `archive`, returning a new `handle: i32`.
    ///
    /// # Errors
    /// Returns [`AudioError::ArchiveNotLoaded`], [`AudioError::VoiceNotFound`], or
    /// [`AudioError::CommandQueueUnavailable`].
    pub fn play_voice(&mut self, archive: &str, label: &str, options: PlayOptions) -> Result<i32> {
        let handle = self.alloc_handle();
        self.play_voice_with_handle(handle, archive, label, options)?;
        Ok(handle)
    }

    /// Starts playing `label` from loaded archive `archive` with a caller-supplied `handle: i32`.
    ///
    /// # Errors
    /// Returns [`AudioError::ArchiveNotLoaded`], [`AudioError::VoiceNotFound`], or
    /// [`AudioError::CommandQueueUnavailable`].
    pub fn play_voice_with_handle(
        &mut self,
        handle: i32,
        archive: &str,
        label: &str,
        options: PlayOptions,
    ) -> Result<()> {
        self.poll();
        let (archive_id, arc) = self
            .archives
            .get_touch(archive)
            .ok_or_else(|| AudioError::ArchiveNotLoaded(archive.to_owned()))?;
        let track_index = arc
            .find_track_index(label)
            .ok_or_else(|| AudioError::VoiceNotFound {
                archive: archive.to_owned(),
                label: label.to_owned(),
            })?;
        let group_volume = self.group_volume(options.group);
        let archive_volume = self
            .archive_volumes
            .get(&archive_id)
            .copied()
            .unwrap_or(1.0);

        self.send(AudioCommand::Play {
            handle,
            archive_id,
            archive: arc,
            track_index,
            options,
            group_volume,
            archive_volume,
        })
    }

    /// Stops voice `handle` immediately.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn stop_voice(&self, handle: i32) -> Result<()> {
        self.send(AudioCommand::StopVoice(handle))
    }

    /// Pauses voice `handle`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn pause_voice(&self, handle: i32) -> Result<()> {
        self.send(AudioCommand::PauseVoice(handle))
    }

    /// Resumes voice `handle`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn resume_voice(&self, handle: i32) -> Result<()> {
        self.send(AudioCommand::ResumeVoice(handle))
    }

    /// Sets voice `handle` linear volume with the default declick ramp.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn set_voice_volume(&self, handle: i32, volume: f32) -> Result<()> {
        self.send(AudioCommand::SetVoiceVolume { handle, volume })
    }

    /// Smoothly ramps voice `handle` linear volume to `target` over `duration_ms` milliseconds.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn fade_volume(&self, handle: i32, target: f32, duration_ms: f32) -> Result<()> {
        self.send(AudioCommand::FadeVolume {
            handle,
            target,
            duration_ms,
        })
    }

    /// Smoothly fades voice `handle` to silence over `duration_ms` milliseconds and stops it.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn fade_out_and_stop(&self, handle: i32, duration_ms: f32) -> Result<()> {
        self.send(AudioCommand::FadeOutAndStop {
            handle,
            duration_ms,
        })
    }

    /// Sets voice `handle` playback pitch multiplier (`0.25..=4.0`).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn set_voice_pitch(&self, handle: i32, pitch: f32) -> Result<()> {
        self.send(AudioCommand::SetVoicePitch { handle, pitch })
    }

    /// Sets voice `handle` equal-power stereo pan (`-1.0..=1.0`).
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn set_voice_pan(&self, handle: i32, pan: f32) -> Result<()> {
        self.send(AudioCommand::SetVoicePan { handle, pan })
    }

    /// Reassigns voice `handle` to `group`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn set_voice_group(&self, handle: i32, group: i32) -> Result<()> {
        let group_volume = self.group_volume(group);
        self.send(AudioCommand::SetVoiceGroup {
            handle,
            group,
            group_volume,
        })
    }

    /// Enables or disables looping on voice `handle`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn set_voice_looping(&self, handle: i32, looping: bool) -> Result<()> {
        self.send(AudioCommand::SetVoiceLooping { handle, looping })
    }

    /// Sets linear volume for sound `group`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn set_group_volume(&mut self, group: i32, volume: f32) -> Result<()> {
        let v = sanitize_volume(volume);
        self.group_volumes.insert(group, v);
        self.send(AudioCommand::SetGroupVolume { group, volume: v })
    }

    /// Returns the configured linear volume of sound `group` (default `1.0`).
    #[inline]
    pub fn group_volume(&self, group: i32) -> f32 {
        self.group_volumes.get(&group).copied().unwrap_or(1.0)
    }

    /// Stops all voices in `group`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn stop_group(&self, group: i32) -> Result<()> {
        self.send(AudioCommand::StopGroup(group))
    }

    /// Pauses all voices in `group`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn pause_group(&self, group: i32) -> Result<()> {
        self.send(AudioCommand::PauseGroup(group))
    }

    /// Resumes all voices in `group`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn resume_group(&self, group: i32) -> Result<()> {
        self.send(AudioCommand::ResumeGroup(group))
    }

    /// Sets linear volume for `archive_name`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn set_archive_volume(&mut self, archive_name: &str, volume: f32) -> Result<()> {
        let id = self.archives.intern_name(archive_name);
        let v = sanitize_volume(volume);
        self.archive_volumes.insert(id, v);
        self.send(AudioCommand::SetArchiveVolume {
            archive_id: id,
            volume: v,
        })
    }

    /// Returns the configured linear volume of `archive_name` (default `1.0`).
    #[inline]
    pub fn archive_volume(&self, archive_name: &str) -> f32 {
        self.archives
            .lookup_id(archive_name)
            .and_then(|id| self.archive_volumes.get(&id).copied())
            .unwrap_or(1.0)
    }

    /// Stops all voices originating from `archive_name`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn stop_archive(&self, archive_name: &str) -> Result<()> {
        if let Some(id) = self.archives.lookup_id(archive_name) {
            return self.send(AudioCommand::StopArchive(id));
        }
        Ok(())
    }

    /// Pauses all voices originating from `archive_name`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn pause_archive(&self, archive_name: &str) -> Result<()> {
        if let Some(id) = self.archives.lookup_id(archive_name) {
            return self.send(AudioCommand::PauseArchive(id));
        }
        Ok(())
    }

    /// Resumes all voices originating from `archive_name`.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn resume_archive(&self, archive_name: &str) -> Result<()> {
        if let Some(id) = self.archives.lookup_id(archive_name) {
            return self.send(AudioCommand::ResumeArchive(id));
        }
        Ok(())
    }

    /// Sets global master linear volume.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn set_master_volume(&mut self, volume: f32) -> Result<()> {
        let v = sanitize_volume(volume);
        self.master_volume = v;
        self.send(AudioCommand::SetMasterVolume(v))
    }

    /// Returns the configured global master linear volume.
    #[inline]
    pub const fn master_volume(&self) -> f32 {
        self.master_volume
    }

    /// Enables or disables global mute.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn set_mute(&mut self, muted: bool) -> Result<()> {
        self.muted = muted;
        self.send(AudioCommand::SetMute(muted))
    }

    /// Returns `true` if global mute is enabled.
    #[inline]
    pub const fn is_muted(&self) -> bool {
        self.muted
    }

    /// Stops all voices.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn stop_all(&self) -> Result<()> {
        self.send(AudioCommand::StopAll)
    }

    /// Pauses all voices.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn pause_all(&self) -> Result<()> {
        self.send(AudioCommand::PauseAll)
    }

    /// Resumes all paused voices.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn resume_all(&self) -> Result<()> {
        self.send(AudioCommand::ResumeAll)
    }

    /// Creates a lock-free external PCM stream (e.g. WebM Opus audio) and registers it with the
    /// audio renderer.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] or [`AudioError::CommandQueueUnavailable`].
    pub fn create_external_stream(
        &mut self,
        config: ExternalStreamConfig,
    ) -> Result<(ExternalStreamId, PcmRingProducer)> {
        let (producer, consumer) = create_pcm_ring(config)?;
        let id = ExternalStreamId(self.next_external_id);
        self.next_external_id = self.next_external_id.saturating_add(1).max(1);
        let group_volume = config.group.map_or(1.0, |g| self.group_volume(g));
        self.send(AudioCommand::AddExternalStream {
            id,
            sample_rate: config.sample_rate,
            group: config.group,
            group_volume,
            consumer,
        })?;
        Ok((id, producer))
    }

    /// Clears all buffered frames of an external PCM stream on the audio thread.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn clear_external_stream(&self, id: ExternalStreamId) -> Result<()> {
        self.send(AudioCommand::ClearExternalStream(id))
    }

    /// Unregisters an external PCM stream from the audio renderer.
    ///
    /// # Errors
    /// Returns [`AudioError::CommandQueueUnavailable`] if the command channel is full or closed.
    pub fn remove_external_stream(&self, id: ExternalStreamId) -> Result<()> {
        self.send(AudioCommand::RemoveExternalStream(id))
    }

    /// Lock-free read of the latest rendered RMS amplitude for `handle` (E-mote lip-sync).
    #[inline]
    pub fn voice_rms(&self, handle: i32) -> f32 {
        self.telemetry.voice_rms(handle)
    }

    /// Lock-free read of the latest rendered RMS amplitude for sound `group`.
    #[inline]
    pub fn group_rms(&self, group: i32) -> f32 {
        self.telemetry.group_rms(group)
    }

    /// Lock-free read of the latest post-limiter master RMS amplitude.
    #[inline]
    pub fn master_rms(&self) -> f32 {
        self.telemetry.master_rms()
    }

    /// Lock-free query returning whether `handle` was playing on the latest rendered block.
    #[inline]
    pub fn is_voice_playing(&self, handle: i32) -> bool {
        self.telemetry.is_voice_playing(handle)
    }

    /// Lock-free query returning whether `handle` is currently paused.
    #[inline]
    pub fn is_voice_paused(&self, handle: i32) -> bool {
        self.telemetry.is_voice_paused(handle)
    }

    /// Lock-free query returning the number of active voice slots on the latest rendered block.
    #[inline]
    pub fn active_voice_count(&self) -> usize {
        self.telemetry.active_voice_count()
    }

    fn alloc_handle(&mut self) -> i32 {
        let h = self.next_handle;
        self.next_handle = if self.next_handle == i32::MAX {
            1
        } else {
            self.next_handle + 1
        };
        h
    }

    #[inline]
    fn send(&self, cmd: AudioCommand) -> Result<()> {
        self.cmd_tx
            .try_send(cmd)
            .map_err(|_| AudioError::CommandQueueUnavailable)
    }
}

/// Real-time audio callback half owned by the OS audio stream (`cpal`, AAudio, WebAudio).
///
/// `Send + 'static`, performs zero heap allocations and zero blocking locks during
/// [`Self::render_interleaved_f32`].
pub struct AudioRenderer {
    mixer: AudioMixer,
    cmd_rx: Receiver<AudioCommand>,
    recycle_tx: SyncSender<Arc<LoadedSoundArchive>>,
    telemetry: Arc<TelemetryTable>,
    telemetry_scratch: Box<[SlotTelemetry]>,
}

impl AudioRenderer {
    /// Returns the configured output sample rate in Hz.
    #[inline]
    pub const fn sample_rate(&self) -> u32 {
        self.mixer.sample_rate()
    }

    /// Drains pending non-blocking commands, renders stereo interleaved `f32` frames into `out`,
    /// and publishes lock-free RMS telemetry.
    ///
    /// Designed to be called directly inside `cpal::Device::build_output_stream` (or AAudio /
    /// WebAudio callbacks).
    pub fn render_interleaved_f32(&mut self, out: &mut [f32]) {
        self.drain_commands();
        let recycle = &self.recycle_tx;
        self.mixer
            .render_interleaved_f32_with_reclaim(out, &mut |arc| {
                let _ = recycle.try_send(arc);
            });
        self.mixer.write_telemetry(&mut self.telemetry_scratch);
        self.telemetry
            .publish(&self.telemetry_scratch, self.mixer.master_rms());
    }

    fn drain_commands(&mut self) {
        while let Ok(cmd) = self.cmd_rx.try_recv() {
            self.apply_command(cmd);
        }
    }

    fn apply_command(&mut self, cmd: AudioCommand) {
        let recycle = &self.recycle_tx;
        match cmd {
            AudioCommand::Play {
                handle,
                archive_id,
                archive,
                track_index,
                options,
                group_volume,
                archive_volume,
            } => {
                if let Ok(Some(evicted)) = self.mixer.start_resolved_voice(
                    handle,
                    archive_id,
                    archive,
                    track_index,
                    options,
                    group_volume,
                    archive_volume,
                ) {
                    let _ = recycle.try_send(evicted);
                }
            }
            AudioCommand::StopVoice(h) => {
                if let Some(arc) = self.mixer.stop_voice_reclaim(h) {
                    let _ = recycle.try_send(arc);
                }
            }
            AudioCommand::PauseVoice(h) => self.mixer.pause_voice(h),
            AudioCommand::ResumeVoice(h) => self.mixer.resume_voice(h),
            AudioCommand::SetVoiceVolume { handle, volume } => {
                self.mixer.set_voice_volume(handle, volume);
            }
            AudioCommand::FadeVolume {
                handle,
                target,
                duration_ms,
            } => {
                self.mixer.fade_volume(handle, target, duration_ms);
            }
            AudioCommand::FadeOutAndStop {
                handle,
                duration_ms,
            } => {
                if let Some(arc) = self.mixer.fade_out_and_stop_reclaim(handle, duration_ms) {
                    let _ = recycle.try_send(arc);
                }
            }
            AudioCommand::SetVoicePitch { handle, pitch } => {
                self.mixer.set_voice_pitch(handle, pitch);
            }
            AudioCommand::SetVoicePan { handle, pan } => {
                self.mixer.set_voice_pan(handle, pan);
            }
            AudioCommand::SetVoiceGroup {
                handle,
                group,
                group_volume,
            } => {
                self.mixer
                    .set_voice_group_with_vol(handle, group, group_volume);
            }
            AudioCommand::SetVoiceLooping { handle, looping } => {
                self.mixer.set_voice_looping(handle, looping);
            }
            AudioCommand::SetGroupVolume { group, volume } => {
                self.mixer.apply_group_volume_to_slots(group, volume);
            }
            AudioCommand::StopGroup(g) => {
                self.mixer.stop_group_reclaim(g, &mut |arc| {
                    let _ = recycle.try_send(arc);
                });
            }
            AudioCommand::PauseGroup(g) => self.mixer.pause_group(g),
            AudioCommand::ResumeGroup(g) => self.mixer.resume_group(g),
            AudioCommand::SetArchiveVolume { archive_id, volume } => {
                self.mixer.apply_archive_volume_to_slots(archive_id, volume);
            }
            AudioCommand::StopArchive(id) => {
                self.mixer.stop_archive_by_id(id, &mut |arc| {
                    let _ = recycle.try_send(arc);
                });
            }
            AudioCommand::PauseArchive(id) => self.mixer.pause_archive_by_id(id),
            AudioCommand::ResumeArchive(id) => self.mixer.resume_archive_by_id(id),
            AudioCommand::SetMasterVolume(v) => self.mixer.set_master_volume(v),
            AudioCommand::SetMute(m) => self.mixer.set_mute(m),
            AudioCommand::StopAll => {
                self.mixer.stop_all_reclaim(&mut |arc| {
                    let _ = recycle.try_send(arc);
                });
            }
            AudioCommand::PauseAll => self.mixer.pause_all(),
            AudioCommand::ResumeAll => self.mixer.resume_all(),
            AudioCommand::AddExternalStream {
                id,
                sample_rate,
                group,
                group_volume,
                consumer,
            } => {
                let _ = self.mixer.attach_external_stream(
                    id,
                    sample_rate,
                    group,
                    group_volume,
                    consumer,
                );
            }
            AudioCommand::ClearExternalStream(id) => self.mixer.clear_external_stream(id),
            AudioCommand::RemoveExternalStream(id) => {
                let _ = self.mixer.remove_external_stream(id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_controller_renderer_roundtrip_and_lock_free_telemetry() {
        let (mut controller, mut renderer) = AudioEngine::create(MixerConfig {
            sample_rate: 48_000,
            default_ramp_ms: 0.0,
            ..MixerConfig::default()
        })
        .unwrap();

        // Ensure AudioRenderer is strictly Send + 'static (required for cpal / AAudio callbacks).
        fn assert_send_static<T: Send + 'static>() {}
        assert_send_static::<AudioRenderer>();

        let samples = vec![16_384i16; 4096 * 2];
        let arc =
            LoadedSoundArchive::from_pcm16_samples("bgm_arc", "main", 2, 48_000, &samples, None)
                .unwrap();
        controller.load_archive(arc);
        controller.set_group_volume(2, 0.5).unwrap();

        let h = controller
            .play_voice("bgm_arc", "main", PlayOptions::default().with_group(2))
            .unwrap();

        let mut out = [0.0f32; 512 * 2];
        renderer.render_interleaved_f32(&mut out);

        assert!(controller.is_voice_playing(h));
        assert_eq!(controller.active_voice_count(), 1);
        assert!(controller.voice_rms(h) > 0.1);
        assert!((controller.group_rms(2) - controller.voice_rms(h)).abs() < 1e-5);
        assert!(controller.master_rms() > 0.1);

        // External PCM video stream via controller.
        let (ext_id, prod) = controller
            .create_external_stream(ExternalStreamConfig {
                sample_rate: 44_100, // exercises resampling path 44.1 kHz -> 48 kHz
                capacity_frames: 2048,
                volume: 0.5,
                group: None,
            })
            .unwrap();
        assert_eq!(prod.push_mono_f32(&[0.4f32; 1024]), 1024);

        controller.stop_voice(h).unwrap();
        renderer.render_interleaved_f32(&mut out);
        controller.poll();

        assert!(!controller.is_voice_playing(h));
        assert_eq!(controller.active_voice_count(), 0);
        assert!(
            prod.rms() > 0.1,
            "resampled external stream RMS should be non-zero"
        );

        controller.remove_external_stream(ext_id).unwrap();
        renderer.render_interleaved_f32(&mut out);
        assert!(out.iter().all(|&s| s == 0.0));
    }
}
