//! Core real-time stereo audio mixer (`AudioMixer`).
//!
//! Designed for both direct single-threaded use (WASM, deterministic tests, offline rendering)
//! and wrapping inside [`crate::AudioRenderer`] for multi-threaded OS audio callbacks (`cpal`,
//! AAudio). Performs strictly zero heap allocations inside [`AudioMixer::render_interleaved_f32`].

use std::collections::HashMap;
use std::sync::Arc;

use m2_media::{LoopMode, LoopRange};

use crate::archive::{ArchiveCache, ArchiveCacheConfig, ArchiveId, LoadedSoundArchive};
use crate::dsp::{
    LinearRamp, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE, equal_power_pan_gains, ms_to_frames,
    sanitize_duration_ms, sanitize_pitch, sanitize_volume, soft_limit,
};
use crate::error::{AudioError, Result};
use crate::external::{
    ExternalStreamConfig, ExternalStreamId, ExternalStreamSlot, PcmRingConsumer, PcmRingProducer,
    create_pcm_ring,
};
use crate::stream::{DEFAULT_ADPCM_BLOCK_CAP, OwnedAudioStream, ResamplerState, STAGING_FRAMES};

/// Default mixer output sample rate in Hz (matches SGRE BGM/SE/voice and Opus).
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;
/// Default number of concurrent voice slots pre-allocated in the voice pool.
pub const DEFAULT_MAX_VOICES: usize = 64;
/// Default number of concurrent external PCM stream slots (e.g. WebM video audio).
pub const DEFAULT_MAX_EXTERNAL_STREAMS: usize = 4;
/// Default click-free parameter ramp duration in milliseconds.
pub const DEFAULT_RAMP_MS: f32 = 8.0;

/// Configuration for [`AudioMixer`] and [`crate::AudioEngine`].
#[derive(Debug, Clone, Copy)]
pub struct MixerConfig {
    /// Output stereo sample rate in Hz (default `48_000`; supports `8_000..=384_000`).
    pub sample_rate: u32,
    /// Fixed pre-allocated concurrent voice pool capacity (default `64`).
    pub max_voices: usize,
    /// Fixed pre-allocated external PCM stream capacity (default `4`).
    pub max_external_streams: usize,
    /// Default linear declick ramp duration in milliseconds for volume, mute, and pan changes
    /// (default `8.0` ms). Set to `0.0` for immediate step transitions.
    pub default_ramp_ms: f32,
    /// When `true` (default), starting a new voice when all slots are busy steals the
    /// lowest-priority (oldest on tie) active voice whose priority is `<=` the new voice.
    /// When `false`, returns [`AudioError::NoFreeVoiceSlot`].
    pub steal_voices: bool,
    /// Bounded LRU cache limits for loaded PSB sound archives.
    pub archive_cache: ArchiveCacheConfig,
}

impl Default for MixerConfig {
    fn default() -> Self {
        Self {
            sample_rate: DEFAULT_SAMPLE_RATE,
            max_voices: DEFAULT_MAX_VOICES,
            max_external_streams: DEFAULT_MAX_EXTERNAL_STREAMS,
            default_ramp_ms: DEFAULT_RAMP_MS,
            steal_voices: true,
            archive_cache: ArchiveCacheConfig::default(),
        }
    }
}

/// Looping policy for a newly started voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoopBehavior {
    /// Follow the archive's `loop` metadata (`LoopMode::WholeTrack` and `LoopMode::Range` loop
    /// using `archData.loop`; `LoopMode::None` plays once).
    #[default]
    FromMetadata,
    /// Force looping: use the archive's `loop_range` if present, otherwise loop the full track.
    Loop,
    /// Force one-shot playback regardless of archive loop metadata.
    OneShot,
}

/// Playback parameters passed when starting a voice.
#[derive(Debug, Clone, Copy)]
pub struct PlayOptions {
    /// M2LIB logical group ID (e.g. BGM, SE, Voice, System). Default `0`.
    pub group: i32,
    /// Initial voice volume (`0.0..=4.0`, default `1.0`).
    pub volume: f32,
    /// Playback pitch multiplier (`0.25..=4.0`, default `1.0`).
    pub pitch: f32,
    /// Equal-power stereo pan (`-1.0` = hard left, `0.0` = center, `+1.0` = hard right).
    pub pan: f32,
    /// Voice priority used when stealing slots (higher values are protected). Default `0`.
    pub priority: i32,
    /// Looping policy (default [`LoopBehavior::FromMetadata`]).
    pub loop_behavior: LoopBehavior,
    /// Optional fade-in duration in milliseconds (`0.0` starts immediately at `volume`).
    pub fade_in_ms: f32,
    /// Optional starting sample frame inside the track (`0` starts at the beginning).
    pub start_frame: u64,
}

impl Default for PlayOptions {
    fn default() -> Self {
        Self {
            group: 0,
            volume: 1.0,
            pitch: 1.0,
            pan: 0.0,
            priority: 0,
            loop_behavior: LoopBehavior::FromMetadata,
            fade_in_ms: 0.0,
            start_frame: 0,
        }
    }
}

impl PlayOptions {
    /// Sets the voice group ID.
    #[inline]
    pub const fn with_group(mut self, group: i32) -> Self {
        self.group = group;
        self
    }

    /// Sets the initial linear volume.
    #[inline]
    pub const fn with_volume(mut self, volume: f32) -> Self {
        self.volume = volume;
        self
    }

    /// Sets the playback pitch multiplier (`0.25..=4.0`).
    #[inline]
    pub const fn with_pitch(mut self, pitch: f32) -> Self {
        self.pitch = pitch;
        self
    }

    /// Sets the equal-power stereo pan (`-1.0..=1.0`).
    #[inline]
    pub const fn with_pan(mut self, pan: f32) -> Self {
        self.pan = pan;
        self
    }

    /// Sets explicit looping (`true` = [`LoopBehavior::Loop`], `false` = [`LoopBehavior::OneShot`]).
    #[inline]
    pub const fn with_looping(mut self, looping: bool) -> Self {
        self.loop_behavior = if looping {
            LoopBehavior::Loop
        } else {
            LoopBehavior::OneShot
        };
        self
    }

    /// Sets a linear fade-in duration in milliseconds.
    #[inline]
    pub const fn with_fade_in_ms(mut self, fade_in_ms: f32) -> Self {
        self.fade_in_ms = fade_in_ms;
        self
    }

    /// Sets voice stealing priority.
    #[inline]
    pub const fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }
}

/// Snapshot of a single voice slot's telemetry published for lock-free reads.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SlotTelemetry {
    pub(crate) handle: i32,
    pub(crate) group: i32,
    pub(crate) rms: f32,
    pub(crate) playing: bool,
    pub(crate) paused: bool,
}

/// Active state of a running voice inside a pre-allocated [`VoiceSlot`].
struct ActiveVoice {
    handle: i32,
    archive_id: ArchiveId,
    // Holds the owning archive alive while this voice plays so cache eviction never breaks playback.
    archive_ref: Arc<LoadedSoundArchive>,
    group: i32,
    priority: i32,
    start_order: u64,
    paused: bool,
    pitch: f32,
    group_volume: f32,
    archive_volume: f32,
    voice_vol: LinearRamp,
    bus_gain: LinearRamp,
    pan_l: LinearRamp,
    pan_r: LinearRamp,
    stream: OwnedAudioStream,
    resampler: ResamplerState,
    last_rms: f32,
}

/// Pre-allocated voice slot keeping reusable MS-ADPCM and staging buffers across voice lifetimes.
struct VoiceSlot {
    active: Option<ActiveVoice>,
    // Pre-allocated once in `AudioMixer::new`; reused by every MS-ADPCM voice placed in this slot.
    adpcm_block_buf: Vec<i16>,
    // Pre-allocated staging buffer for decoded stereo source frames (2 KiB).
    staging_buf: [f32; STAGING_FRAMES * 2],
}

impl VoiceSlot {
    fn new() -> Self {
        Self {
            active: None,
            // 2048 i16 = 4 KiB per slot (standard SGRE stereo 512-sample blocks use 1024 i16).
            adpcm_block_buf: vec![0i16; DEFAULT_ADPCM_BLOCK_CAP],
            staging_buf: [0.0; STAGING_FRAMES * 2],
        }
    }

    fn clear_and_take_archive(&mut self) -> Option<Arc<LoadedSoundArchive>> {
        self.active.take().map(|v| v.archive_ref)
    }
}

/// Pure-Rust real-time stereo audio mixer for M2LIB visual novels.
///
/// Supports concurrent streaming MS-ADPCM/PCM16 voices, exact sample-accurate looping, cubic
/// Hermite resampling with pitch control, click-free hierarchical volume ramping, equal-power
/// stereo panning, per-voice/per-group/master RMS metering, external PCM stream mixing (for WebM
/// Opus audio), and transparent soft limiting.
pub struct AudioMixer {
    config: MixerConfig,
    default_ramp_frames: u64,
    archives: ArchiveCache,
    next_handle: i32,
    next_external_id: u32,
    start_clock: u64,
    master_volume: f32,
    muted: bool,
    master_rms: f32,
    // Control-plane volume tables (never queried inside `render_interleaved_f32`).
    group_volumes: HashMap<i32, f32>,
    archive_volumes: HashMap<ArchiveId, f32>,
    // Fixed-size pre-allocated pools (never resized after construction).
    voices: Vec<VoiceSlot>,
    external_streams: Vec<Option<ExternalStreamSlot>>,
}

impl AudioMixer {
    /// Creates a new [`AudioMixer`] with pre-allocated voice and external stream pools.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] if `config.sample_rate` is outside
    /// `8_000..=384_000` Hz.
    pub fn new(config: MixerConfig) -> Result<Self> {
        if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&config.sample_rate) {
            return Err(AudioError::InvalidSampleRate(config.sample_rate));
        }
        let max_voices = config.max_voices.max(1);
        let max_external = config.max_external_streams;

        // Pre-allocate voice slots once so `render_interleaved_f32` performs zero allocations.
        let mut voices = Vec::with_capacity(max_voices);
        for _ in 0..max_voices {
            voices.push(VoiceSlot::new());
        }

        // Pre-allocate external stream slots once.
        let mut external_streams = Vec::with_capacity(max_external);
        for _ in 0..max_external {
            external_streams.push(None);
        }

        let default_ramp_frames = ms_to_frames(config.default_ramp_ms, config.sample_rate);

        Ok(Self {
            config: MixerConfig {
                max_voices,
                ..config
            },
            default_ramp_frames,
            archives: ArchiveCache::new(config.archive_cache),
            next_handle: 1,
            next_external_id: 1,
            start_clock: 0,
            master_volume: 1.0,
            muted: false,
            master_rms: 0.0,
            group_volumes: HashMap::new(),
            archive_volumes: HashMap::new(),
            voices,
            external_streams,
        })
    }

    /// Returns the configured output sample rate in Hz.
    #[inline]
    pub const fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    /// Returns the maximum number of concurrent voices supported by this mixer.
    #[inline]
    pub const fn max_voices(&self) -> usize {
        self.config.max_voices
    }

    /// Loads an already-parsed [`LoadedSoundArchive`] into the bounded LRU cache.
    pub fn load_archive(&mut self, archive: Arc<LoadedSoundArchive>) -> ArchiveId {
        self.archives.insert(archive)
    }

    /// Parses raw PSB v3 `id = "sound_archive"` bytes and inserts the archive into the LRU cache.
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

    /// Removes `name` from the archive cache. Currently playing voices from this archive continue
    /// cleanly until stopped, then release the underlying buffer automatically.
    pub fn unload_archive(&mut self, name: &str) -> bool {
        self.archives.remove(name)
    }

    /// Returns `true` if archive `name` is currently resident in the cache.
    #[inline]
    pub fn is_archive_loaded(&self, name: &str) -> bool {
        self.archives.contains(name)
    }

    /// Searches loaded archives for a track matching `label` and returns the owning archive name.
    #[inline]
    pub fn find_archive_for_label(&self, label: &str) -> Option<&str> {
        self.archives.find_archive_for_label(label)
    }

    /// Returns the number of archives currently resident in the LRU cache.
    #[inline]
    pub fn loaded_archive_count(&self) -> usize {
        self.archives.len()
    }

    /// Returns the total encoded PSB bytes currently held in the LRU cache.
    #[inline]
    pub fn loaded_archive_bytes(&self) -> usize {
        self.archives.total_bytes()
    }

    /// Starts playing `label` (or the first voice if `label` is empty) from loaded archive
    /// `archive` and returns its newly assigned `handle: i32`.
    ///
    /// # Errors
    /// Returns [`AudioError::ArchiveNotLoaded`], [`AudioError::VoiceNotFound`], or
    /// [`AudioError::NoFreeVoiceSlot`].
    pub fn play_voice(&mut self, archive: &str, label: &str, options: PlayOptions) -> Result<i32> {
        let (archive_id, arc) = self
            .archives
            .get_touch(archive)
            .ok_or_else(|| AudioError::ArchiveNotLoaded(archive.to_owned()))?;
        let track_idx = arc
            .find_track_index(label)
            .ok_or_else(|| AudioError::VoiceNotFound {
                archive: archive.to_owned(),
                label: label.to_owned(),
            })?;
        let handle = self.alloc_handle();
        let group_vol = self.group_volume(options.group);
        let archive_vol = self.archive_volume_by_id(archive_id);
        self.start_resolved_voice(
            handle,
            archive_id,
            arc,
            track_idx,
            options,
            group_vol,
            archive_vol,
        )?;
        Ok(handle)
    }

    /// Starts playing `label` from loaded archive `archive` using a caller-supplied `handle: i32`
    /// (for direct 1:1 synchronization with `m2-host::scene::SoundVoice::handle`).
    ///
    /// If `handle` is already active, it is replaced cleanly.
    ///
    /// # Errors
    /// Returns [`AudioError::ArchiveNotLoaded`], [`AudioError::VoiceNotFound`], or
    /// [`AudioError::NoFreeVoiceSlot`].
    pub fn play_voice_with_handle(
        &mut self,
        handle: i32,
        archive: &str,
        label: &str,
        options: PlayOptions,
    ) -> Result<()> {
        let (archive_id, arc) = self
            .archives
            .get_touch(archive)
            .ok_or_else(|| AudioError::ArchiveNotLoaded(archive.to_owned()))?;
        let track_idx = arc
            .find_track_index(label)
            .ok_or_else(|| AudioError::VoiceNotFound {
                archive: archive.to_owned(),
                label: label.to_owned(),
            })?;
        let group_vol = self.group_volume(options.group);
        let archive_vol = self.archive_volume_by_id(archive_id);
        self.start_resolved_voice(
            handle,
            archive_id,
            arc,
            track_idx,
            options,
            group_vol,
            archive_vol,
        )?;
        Ok(())
    }

    /// Internal entry point shared with [`crate::AudioRenderer`] that starts a pre-resolved track
    /// without consulting `ArchiveCache` or `HashMap`s.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_resolved_voice(
        &mut self,
        handle: i32,
        archive_id: ArchiveId,
        archive: Arc<LoadedSoundArchive>,
        track_index: usize,
        options: PlayOptions,
        group_volume: f32,
        archive_volume: f32,
    ) -> Result<Option<Arc<LoadedSoundArchive>>> {
        let Some(track) = archive.tracks().get(track_index) else {
            return Err(AudioError::VoiceNotFound {
                archive: archive.name().to_owned(),
                label: String::new(),
            });
        };

        let slot_idx = self.acquire_slot(handle, options.priority)?;
        let evicted = self.voices[slot_idx].clear_and_take_archive();

        let (loop_range, looping) = resolve_loop(
            track.loop_mode(),
            track.loop_range(),
            track.total_frames(),
            options.loop_behavior,
        );

        let mut stream = OwnedAudioStream::new(
            Arc::clone(archive.buffer()),
            track.data_range(),
            *track.format(),
            loop_range,
            looping,
        );
        if options.start_frame > 0 {
            stream.seek(options.start_frame);
        }

        let eff_master = self.effective_master_gain();
        let bus = eff_master * sanitize_volume(group_volume) * sanitize_volume(archive_volume);
        let (pl, pr) = equal_power_pan_gains(options.pan);
        self.start_clock = self.start_clock.wrapping_add(1);
        let start_order = self.start_clock;

        let needed = stream.required_block_buf_len();
        let slot = &mut self.voices[slot_idx];
        if slot.adpcm_block_buf.len() < needed {
            // Only grows for unusually large (>2048 sample) custom MS-ADPCM blocks, never in RT render.
            slot.adpcm_block_buf.resize(needed, 0);
        }

        let mut resampler = ResamplerState::empty();
        resampler.prime(&mut slot.staging_buf, |dst| {
            stream.read_stereo_f32(dst, &mut slot.adpcm_block_buf)
        });

        let target_vol = sanitize_volume(options.volume);
        let fade_in_frames = ms_to_frames(options.fade_in_ms, self.config.sample_rate);
        let mut voice_vol = if fade_in_frames > 0 {
            LinearRamp::constant(0.0)
        } else {
            LinearRamp::constant(target_vol)
        };
        if fade_in_frames > 0 {
            voice_vol.ramp_to(target_vol, fade_in_frames, false);
        }

        slot.active = Some(ActiveVoice {
            handle,
            archive_id,
            archive_ref: archive,
            group: options.group,
            priority: options.priority,
            start_order,
            paused: false,
            pitch: sanitize_pitch(options.pitch),
            group_volume: sanitize_volume(group_volume),
            archive_volume: sanitize_volume(archive_volume),
            voice_vol,
            bus_gain: LinearRamp::constant(bus),
            pan_l: LinearRamp::constant(pl),
            pan_r: LinearRamp::constant(pr),
            stream,
            resampler,
            last_rms: 0.0,
        });

        Ok(evicted)
    }

    /// Stops a voice immediately and frees its slot.
    pub fn stop_voice(&mut self, handle: i32) {
        let _ = self.stop_voice_reclaim(handle);
    }

    pub(crate) fn stop_voice_reclaim(&mut self, handle: i32) -> Option<Arc<LoadedSoundArchive>> {
        for slot in &mut self.voices {
            if slot.active.as_ref().is_some_and(|v| v.handle == handle) {
                return slot.clear_and_take_archive();
            }
        }
        None
    }

    /// Pauses a voice, freezing its playback cursor immediately.
    pub fn pause_voice(&mut self, handle: i32) {
        if let Some(v) = self.find_voice_mut(handle) {
            v.paused = true;
            v.last_rms = 0.0;
        }
    }

    /// Resumes a paused voice from its exact paused frame with a smooth anti-click ramp.
    pub fn resume_voice(&mut self, handle: i32) {
        let ramp = self.default_ramp_frames;
        let master = self.effective_master_gain();
        if let Some(v) = self.find_voice_mut(handle)
            && v.paused
        {
            v.paused = false;
            let target_bus = master * v.group_volume * v.archive_volume;
            v.bus_gain.set_immediate(0.0);
            v.bus_gain.ramp_to(target_bus, ramp, false);
        }
    }

    /// Sets a voice's linear volume using the default click-free ramp duration.
    pub fn set_voice_volume(&mut self, handle: i32, volume: f32) {
        let vol = sanitize_volume(volume);
        let ramp = self.default_ramp_frames;
        if let Some(v) = self.find_voice_mut(handle) {
            v.voice_vol.ramp_to(vol, ramp, false);
        }
    }

    /// Smoothly ramps a voice's linear volume from its current level to `target` over
    /// `duration_ms` milliseconds.
    pub fn fade_volume(&mut self, handle: i32, target: f32, duration_ms: f32) {
        let vol = sanitize_volume(target);
        let frames = ms_to_frames(duration_ms, self.config.sample_rate);
        if let Some(v) = self.find_voice_mut(handle) {
            v.voice_vol.ramp_to(vol, frames, false);
        }
    }

    /// Smoothly fades a voice to silence over `duration_ms` milliseconds and automatically stops
    /// and releases its slot once the fade reaches zero.
    pub fn fade_out_and_stop(&mut self, handle: i32, duration_ms: f32) {
        let _ = self.fade_out_and_stop_reclaim(handle, duration_ms);
    }

    pub(crate) fn fade_out_and_stop_reclaim(
        &mut self,
        handle: i32,
        duration_ms: f32,
    ) -> Option<Arc<LoadedSoundArchive>> {
        let ms = sanitize_duration_ms(duration_ms);
        if ms == 0.0 {
            return self.stop_voice_reclaim(handle);
        }
        let frames = ms_to_frames(ms, self.config.sample_rate);
        if let Some(v) = self.find_voice_mut(handle) {
            v.voice_vol.ramp_to(0.0, frames, true);
        }
        None
    }

    /// Sets a voice's pitch multiplier (`0.25..=4.0`).
    pub fn set_voice_pitch(&mut self, handle: i32, pitch: f32) {
        let p = sanitize_pitch(pitch);
        if let Some(v) = self.find_voice_mut(handle) {
            v.pitch = p;
        }
    }

    /// Sets a voice's equal-power stereo pan (`-1.0..=1.0`) with click-free ramping.
    pub fn set_voice_pan(&mut self, handle: i32, pan: f32) {
        let (pl, pr) = equal_power_pan_gains(pan);
        let ramp = self.default_ramp_frames;
        if let Some(v) = self.find_voice_mut(handle) {
            v.pan_l.ramp_to(pl, ramp, false);
            v.pan_r.ramp_to(pr, ramp, false);
        }
    }

    /// Reassigns an active voice to `group`, smoothly updating its effective bus gain.
    pub fn set_voice_group(&mut self, handle: i32, group: i32) {
        let group_vol = self.group_volume(group);
        self.set_voice_group_with_vol(handle, group, group_vol);
    }

    pub(crate) fn set_voice_group_with_vol(&mut self, handle: i32, group: i32, group_vol: f32) {
        let ramp = self.default_ramp_frames;
        let master = self.effective_master_gain();
        let gv = sanitize_volume(group_vol);
        if let Some(v) = self.find_voice_mut(handle) {
            v.group = group;
            v.group_volume = gv;
            let target_bus = master * v.group_volume * v.archive_volume;
            v.bus_gain.ramp_to(target_bus, ramp, false);
        }
    }

    /// Enables or disables looping on an active voice.
    pub fn set_voice_looping(&mut self, handle: i32, looping: bool) {
        if let Some(v) = self.find_voice_mut(handle) {
            v.stream.set_looping(looping);
        }
    }

    /// Sets the linear volume of sound group `group`, smoothly ramping all active voices in it.
    pub fn set_group_volume(&mut self, group: i32, volume: f32) {
        let vol = sanitize_volume(volume);
        self.group_volumes.insert(group, vol);
        self.apply_group_volume_to_slots(group, vol);
    }

    pub(crate) fn apply_group_volume_to_slots(&mut self, group: i32, volume: f32) {
        let vol = sanitize_volume(volume);
        let ramp = self.default_ramp_frames;
        let master = self.effective_master_gain();
        for slot in &mut self.voices {
            if let Some(v) = slot.active.as_mut()
                && v.group == group
            {
                v.group_volume = vol;
                let target_bus = master * v.group_volume * v.archive_volume;
                v.bus_gain.ramp_to(target_bus, ramp, false);
            }
        }
        for ext in self.external_streams.iter_mut().flatten() {
            if ext.group == Some(group) {
                ext.group_volume = vol;
            }
        }
    }

    /// Returns the configured linear volume of sound group `group` (defaults to `1.0`).
    #[inline]
    pub fn group_volume(&self, group: i32) -> f32 {
        self.group_volumes.get(&group).copied().unwrap_or(1.0)
    }

    /// Stops all voices belonging to `group`.
    pub fn stop_group(&mut self, group: i32) {
        self.stop_group_reclaim(group, &mut |_| {});
    }

    pub(crate) fn stop_group_reclaim<F>(&mut self, group: i32, mut on_drop: F)
    where
        F: FnMut(Arc<LoadedSoundArchive>),
    {
        for slot in &mut self.voices {
            if slot.active.as_ref().is_some_and(|v| v.group == group)
                && let Some(arc) = slot.clear_and_take_archive()
            {
                on_drop(arc);
            }
        }
    }

    /// Pauses all voices belonging to `group`.
    pub fn pause_group(&mut self, group: i32) {
        for slot in &mut self.voices {
            if let Some(v) = slot.active.as_mut()
                && v.group == group
            {
                v.paused = true;
                v.last_rms = 0.0;
            }
        }
    }

    /// Resumes all paused voices belonging to `group`.
    pub fn resume_group(&mut self, group: i32) {
        let ramp = self.default_ramp_frames;
        let master = self.effective_master_gain();
        for slot in &mut self.voices {
            if let Some(v) = slot.active.as_mut()
                && v.group == group
                && v.paused
            {
                v.paused = false;
                let target_bus = master * v.group_volume * v.archive_volume;
                v.bus_gain.set_immediate(0.0);
                v.bus_gain.ramp_to(target_bus, ramp, false);
            }
        }
    }

    /// Sets the linear volume of archive `archive_name`, smoothly ramping all active voices from it.
    pub fn set_archive_volume(&mut self, archive_name: &str, volume: f32) {
        let id = self.archives.intern_name(archive_name);
        let vol = sanitize_volume(volume);
        self.archive_volumes.insert(id, vol);
        self.apply_archive_volume_to_slots(id, vol);
    }

    pub(crate) fn apply_archive_volume_to_slots(&mut self, archive_id: ArchiveId, volume: f32) {
        let vol = sanitize_volume(volume);
        let ramp = self.default_ramp_frames;
        let master = self.effective_master_gain();
        for slot in &mut self.voices {
            if let Some(v) = slot.active.as_mut()
                && v.archive_id == archive_id
            {
                v.archive_volume = vol;
                let target_bus = master * v.group_volume * v.archive_volume;
                v.bus_gain.ramp_to(target_bus, ramp, false);
            }
        }
    }

    /// Returns the configured linear volume of archive `archive_name` (defaults to `1.0`).
    #[inline]
    pub fn archive_volume(&self, archive_name: &str) -> f32 {
        self.archives
            .lookup_id(archive_name)
            .map_or(1.0, |id| self.archive_volume_by_id(id))
    }

    #[inline]
    fn archive_volume_by_id(&self, id: ArchiveId) -> f32 {
        self.archive_volumes.get(&id).copied().unwrap_or(1.0)
    }

    /// Stops all active voices originating from `archive_name`.
    pub fn stop_archive(&mut self, archive_name: &str) {
        if let Some(id) = self.archives.lookup_id(archive_name) {
            self.stop_archive_by_id(id, &mut |_| {});
        }
    }

    pub(crate) fn stop_archive_by_id<F>(&mut self, archive_id: ArchiveId, mut on_drop: F)
    where
        F: FnMut(Arc<LoadedSoundArchive>),
    {
        for slot in &mut self.voices {
            if slot
                .active
                .as_ref()
                .is_some_and(|v| v.archive_id == archive_id)
                && let Some(arc) = slot.clear_and_take_archive()
            {
                on_drop(arc);
            }
        }
    }

    /// Pauses all active voices originating from `archive_name`.
    pub fn pause_archive(&mut self, archive_name: &str) {
        if let Some(id) = self.archives.lookup_id(archive_name) {
            self.pause_archive_by_id(id);
        }
    }

    pub(crate) fn pause_archive_by_id(&mut self, archive_id: ArchiveId) {
        for slot in &mut self.voices {
            if let Some(v) = slot.active.as_mut()
                && v.archive_id == archive_id
            {
                v.paused = true;
                v.last_rms = 0.0;
            }
        }
    }

    /// Resumes all paused voices originating from `archive_name`.
    pub fn resume_archive(&mut self, archive_name: &str) {
        if let Some(id) = self.archives.lookup_id(archive_name) {
            self.resume_archive_by_id(id);
        }
    }

    pub(crate) fn resume_archive_by_id(&mut self, archive_id: ArchiveId) {
        let ramp = self.default_ramp_frames;
        let master = self.effective_master_gain();
        for slot in &mut self.voices {
            if let Some(v) = slot.active.as_mut()
                && v.archive_id == archive_id
                && v.paused
            {
                v.paused = false;
                let target_bus = master * v.group_volume * v.archive_volume;
                v.bus_gain.set_immediate(0.0);
                v.bus_gain.ramp_to(target_bus, ramp, false);
            }
        }
    }

    /// Sets the global master linear volume (`0.0..=4.0`), smoothly ramping all active voices.
    pub fn set_master_volume(&mut self, volume: f32) {
        self.master_volume = sanitize_volume(volume);
        self.refresh_all_bus_gains();
    }

    /// Returns the configured global master linear volume.
    #[inline]
    pub const fn master_volume(&self) -> f32 {
        self.master_volume
    }

    /// Enables or disables global mute, smoothly ramping all active voices to/from silence.
    pub fn set_mute(&mut self, muted: bool) {
        if self.muted != muted {
            self.muted = muted;
            self.refresh_all_bus_gains();
        }
    }

    /// Returns `true` if global mute is enabled.
    #[inline]
    pub const fn is_muted(&self) -> bool {
        self.muted
    }

    /// Stops all active voices immediately.
    pub fn stop_all(&mut self) {
        self.stop_all_reclaim(&mut |_| {});
    }

    pub(crate) fn stop_all_reclaim<F>(&mut self, mut on_drop: F)
    where
        F: FnMut(Arc<LoadedSoundArchive>),
    {
        for slot in &mut self.voices {
            if let Some(arc) = slot.clear_and_take_archive() {
                on_drop(arc);
            }
        }
    }

    /// Pauses all active voices immediately.
    pub fn pause_all(&mut self) {
        for slot in &mut self.voices {
            if let Some(v) = slot.active.as_mut() {
                v.paused = true;
                v.last_rms = 0.0;
            }
        }
    }

    /// Resumes all paused voices with a smooth anti-click ramp.
    pub fn resume_all(&mut self) {
        let ramp = self.default_ramp_frames;
        let master = self.effective_master_gain();
        for slot in &mut self.voices {
            if let Some(v) = slot.active.as_mut()
                && v.paused
            {
                v.paused = false;
                let target_bus = master * v.group_volume * v.archive_volume;
                v.bus_gain.set_immediate(0.0);
                v.bus_gain.ramp_to(target_bus, ramp, false);
            }
        }
    }

    /// Registers a new external stereo `f32` PCM stream (e.g. WebM Opus audio) and returns its
    /// [`ExternalStreamId`] and wait-free [`PcmRingProducer`].
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] or [`AudioError::NoFreeExternalStreamSlot`].
    pub fn create_external_stream(
        &mut self,
        config: ExternalStreamConfig,
    ) -> Result<(ExternalStreamId, PcmRingProducer)> {
        let (producer, consumer) = create_pcm_ring(config)?;
        let id = ExternalStreamId(self.next_external_id);
        self.next_external_id = self.next_external_id.saturating_add(1).max(1);
        let group_vol = config.group.map_or(1.0, |g| self.group_volume(g));
        self.attach_external_stream(id, config.sample_rate, config.group, group_vol, consumer)?;
        Ok((id, producer))
    }

    pub(crate) fn attach_external_stream(
        &mut self,
        id: ExternalStreamId,
        sample_rate: u32,
        group: Option<i32>,
        group_volume: f32,
        consumer: PcmRingConsumer,
    ) -> Result<()> {
        let master = self.effective_master_gain();
        let Some(slot) = self.external_streams.iter_mut().find(|s| s.is_none()) else {
            return Err(AudioError::NoFreeExternalStreamSlot(
                self.external_streams.len(),
            ));
        };
        *slot = Some(ExternalStreamSlot::new(
            id,
            sample_rate,
            group,
            sanitize_volume(group_volume),
            master,
            consumer,
        ));
        Ok(())
    }

    /// Updates the linear volume of an external PCM stream.
    pub fn set_external_stream_volume(&mut self, id: ExternalStreamId, volume: f32) {
        if let Some(ext) = self.find_external_mut(id) {
            ext.consumer.set_volume(volume);
        }
    }

    /// Pauses or resumes an external PCM stream.
    pub fn set_external_stream_paused(&mut self, id: ExternalStreamId, paused: bool) {
        if let Some(ext) = self.find_external_mut(id) {
            ext.consumer.set_paused(paused);
        }
    }

    /// Discards all buffered frames currently queued in an external PCM stream.
    pub fn clear_external_stream(&mut self, id: ExternalStreamId) {
        if let Some(ext) = self.find_external_mut(id) {
            ext.clear();
        }
    }

    /// Unregisters an external PCM stream and frees its slot.
    pub fn remove_external_stream(&mut self, id: ExternalStreamId) -> bool {
        for slot in &mut self.external_streams {
            if slot.as_ref().is_some_and(|e| e.id == id) {
                *slot = None;
                return true;
            }
        }
        false
    }

    /// Returns the latest rendered RMS amplitude of an external PCM stream (`0.0` if absent).
    #[inline]
    pub fn external_stream_rms(&self, id: ExternalStreamId) -> f32 {
        self.external_streams
            .iter()
            .flatten()
            .find(|e| e.id == id)
            .map_or(0.0, |e| e.consumer.rms())
    }

    /// Returns `true` if `handle` is currently active and not paused.
    #[inline]
    pub fn is_voice_playing(&self, handle: i32) -> bool {
        self.find_voice(handle).is_some_and(|v| !v.paused)
    }

    /// Returns `true` if `handle` is currently active and paused.
    #[inline]
    pub fn is_voice_paused(&self, handle: i32) -> bool {
        self.find_voice(handle).is_some_and(|v| v.paused)
    }

    /// Returns `true` if `handle` exists (playing or paused).
    #[inline]
    pub fn is_voice_active(&self, handle: i32) -> bool {
        self.find_voice(handle).is_some()
    }

    /// Returns the number of currently active voice slots (playing or paused).
    #[inline]
    pub fn active_voice_count(&self) -> usize {
        self.voices.iter().filter(|s| s.active.is_some()).count()
    }

    /// Returns the current source stream cursor in sample frames for `handle`, if active.
    #[inline]
    pub fn voice_position_frames(&self, handle: i32) -> Option<u64> {
        self.find_voice(handle).map(|v| v.stream.position_frames())
    }

    /// Returns the latest rendered RMS amplitude for voice `handle` (for E-mote `mouthControl`
    /// lip-sync and `Sound::getLevel`). Returns `0.0` if inactive or paused.
    #[inline]
    pub fn voice_rms(&self, handle: i32) -> f32 {
        self.find_voice(handle).map_or(0.0, |v| v.last_rms)
    }

    /// Returns the latest rendered combined RMS amplitude across all active voices in `group`.
    pub fn group_rms(&self, group: i32) -> f32 {
        let mut sum_sq = 0.0f64;
        for slot in &self.voices {
            if let Some(v) = slot.active.as_ref()
                && v.group == group
                && !v.paused
            {
                let r = f64::from(v.last_rms);
                sum_sq += r * r;
            }
        }
        for ext in self.external_streams.iter().flatten() {
            if ext.group == Some(group) && !ext.consumer.is_paused() {
                let r = f64::from(ext.consumer.rms());
                sum_sq += r * r;
            }
        }
        sum_sq.sqrt() as f32
    }

    /// Returns the latest rendered post-limiter master stereo RMS amplitude.
    #[inline]
    pub const fn master_rms(&self) -> f32 {
        self.master_rms
    }

    /// Renders interleaved stereo `f32` audio (`[L0, R0, L1, R1, ...]`) into `out`.
    ///
    /// Performs **zero heap allocations**, **zero blocking locks**, and guarantees every output
    /// sample is finite and bounded within `[-1.0, 1.0]`.
    pub fn render_interleaved_f32(&mut self, out: &mut [f32]) {
        self.render_interleaved_f32_with_reclaim(out, &mut |_| {});
    }

    /// Internal render entry point that passes finished `Arc<LoadedSoundArchive>` references to
    /// `on_reclaim` so [`crate::AudioRenderer`] can drop them off the audio thread.
    pub(crate) fn render_interleaved_f32_with_reclaim<F>(
        &mut self,
        out: &mut [f32],
        on_reclaim: &mut F,
    ) where
        F: FnMut(Arc<LoadedSoundArchive>),
    {
        out.fill(0.0);
        let frames = out.len() / 2;
        if frames == 0 {
            self.master_rms = 0.0;
            return;
        }
        let stereo_out = &mut out[..frames * 2];
        let out_rate = self.config.sample_rate;
        let out_rate_f64 = f64::from(out_rate);

        // 1. Mix all active voices.
        for slot in &mut self.voices {
            let Some(v) = slot.active.as_mut() else {
                continue;
            };
            if v.paused {
                v.last_rms = 0.0;
                continue;
            }

            let step =
                (f64::from(v.stream.format().sample_rate) / out_rate_f64) * f64::from(v.pitch);
            let is_unity = v.resampler.is_unity(step);
            let is_ramping = v.voice_vol.is_ramping()
                || v.bus_gain.is_ramping()
                || v.pan_l.is_ramping()
                || v.pan_r.is_ramping()
                || v.voice_vol.stop_on_complete();

            let mut sum_sq = 0.0f64;
            let mut finished = false;

            if !is_ramping {
                let gl = v.voice_vol.current() * v.bus_gain.current() * v.pan_l.current();
                let gr = v.voice_vol.current() * v.bus_gain.current() * v.pan_r.current();

                if is_unity {
                    for frame_idx in 0..frames {
                        let Some([sl, sr]) =
                            v.resampler.next_frame_unity(&mut slot.staging_buf, |dst| {
                                v.stream.read_stereo_f32(dst, &mut slot.adpcm_block_buf)
                            })
                        else {
                            finished = true;
                            break;
                        };
                        let l = sl * gl;
                        let r = sr * gr;
                        let dst = frame_idx * 2;
                        stereo_out[dst] += l;
                        stereo_out[dst + 1] += r;
                        sum_sq += f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r);
                    }
                } else {
                    for frame_idx in 0..frames {
                        let Some([sl, sr]) =
                            v.resampler.next_frame(step, &mut slot.staging_buf, |dst| {
                                v.stream.read_stereo_f32(dst, &mut slot.adpcm_block_buf)
                            })
                        else {
                            finished = true;
                            break;
                        };
                        let l = sl * gl;
                        let r = sr * gr;
                        let dst = frame_idx * 2;
                        stereo_out[dst] += l;
                        stereo_out[dst + 1] += r;
                        sum_sq += f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r);
                    }
                }
            } else {
                for frame_idx in 0..frames {
                    let next_sample = if is_unity {
                        v.resampler.next_frame_unity(&mut slot.staging_buf, |dst| {
                            v.stream.read_stereo_f32(dst, &mut slot.adpcm_block_buf)
                        })
                    } else {
                        v.resampler.next_frame(step, &mut slot.staging_buf, |dst| {
                            v.stream.read_stereo_f32(dst, &mut slot.adpcm_block_buf)
                        })
                    };
                    let Some([sl, sr]) = next_sample else {
                        finished = true;
                        break;
                    };

                    let (vv, stop_now) = v.voice_vol.next_frame();
                    let (bg, _) = v.bus_gain.next_frame();
                    let (pl, _) = v.pan_l.next_frame();
                    let (pr, _) = v.pan_r.next_frame();
                    let base = vv * bg;
                    let l = sl * (base * pl);
                    let r = sr * (base * pr);
                    let dst = frame_idx * 2;
                    stereo_out[dst] += l;
                    stereo_out[dst + 1] += r;
                    sum_sq += f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r);

                    if stop_now {
                        finished = true;
                        break;
                    }
                }
            }

            if finished || v.resampler.is_finished() {
                if let Some(arc) = slot.clear_and_take_archive() {
                    on_reclaim(arc);
                }
            } else {
                v.last_rms = (sum_sq / ((frames * 2) as f64)).sqrt() as f32;
            }
        }

        // 2. Mix external PCM streams (WebM Opus audio).
        let master_gain = self.effective_master_gain();
        let ramp = self.default_ramp_frames;
        for ext in self.external_streams.iter_mut().flatten() {
            ext.mix_into(stereo_out, out_rate, master_gain, ramp);
        }

        // 3. Final soft limiter + master RMS measurement in one linear pass.
        let mut master_sq = 0.0f64;
        for sample in stereo_out.iter_mut() {
            let limited = soft_limit(*sample);
            *sample = limited;
            master_sq += f64::from(limited) * f64::from(limited);
        }
        self.master_rms = (master_sq / (stereo_out.len() as f64)).sqrt() as f32;
    }

    /// Snapshots per-slot telemetry into `dst` (zero allocation).
    pub(crate) fn write_telemetry(&self, dst: &mut [SlotTelemetry]) {
        for (slot, out) in self.voices.iter().zip(dst.iter_mut()) {
            if let Some(v) = slot.active.as_ref() {
                *out = SlotTelemetry {
                    handle: v.handle,
                    group: v.group,
                    rms: if v.paused { 0.0 } else { v.last_rms },
                    playing: !v.paused,
                    paused: v.paused,
                };
            } else {
                *out = SlotTelemetry::default();
            }
        }
    }

    #[inline]
    fn effective_master_gain(&self) -> f32 {
        if self.muted { 0.0 } else { self.master_volume }
    }

    fn refresh_all_bus_gains(&mut self) {
        let master = self.effective_master_gain();
        let ramp = self.default_ramp_frames;
        for slot in &mut self.voices {
            if let Some(v) = slot.active.as_mut() {
                let target_bus = master * v.group_volume * v.archive_volume;
                v.bus_gain.ramp_to(target_bus, ramp, false);
            }
        }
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

    fn acquire_slot(&self, handle: i32, new_priority: i32) -> Result<usize> {
        // 1. Replace existing voice with the exact same handle if present.
        if let Some(idx) = self
            .voices
            .iter()
            .position(|s| s.active.as_ref().is_some_and(|v| v.handle == handle))
        {
            return Ok(idx);
        }
        // 2. Prefer any free slot.
        if let Some(idx) = self.voices.iter().position(|s| s.active.is_none()) {
            return Ok(idx);
        }
        // 3. Optionally steal the lowest-priority (oldest on tie) slot with priority <= new_priority.
        if self.config.steal_voices {
            let victim = self
                .voices
                .iter()
                .enumerate()
                .filter_map(|(idx, s)| {
                    let v = s.active.as_ref()?;
                    (v.priority <= new_priority).then_some((idx, v.priority, v.start_order))
                })
                .min_by_key(|&(_, prio, order)| (prio, order))
                .map(|(idx, _, _)| idx);
            if let Some(idx) = victim {
                return Ok(idx);
            }
        }
        Err(AudioError::NoFreeVoiceSlot(self.voices.len()))
    }

    #[inline]
    fn find_voice(&self, handle: i32) -> Option<&ActiveVoice> {
        self.voices
            .iter()
            .filter_map(|s| s.active.as_ref())
            .find(|v| v.handle == handle)
    }

    #[inline]
    fn find_voice_mut(&mut self, handle: i32) -> Option<&mut ActiveVoice> {
        self.voices
            .iter_mut()
            .filter_map(|s| s.active.as_mut())
            .find(|v| v.handle == handle)
    }

    #[inline]
    fn find_external_mut(&mut self, id: ExternalStreamId) -> Option<&mut ExternalStreamSlot> {
        self.external_streams
            .iter_mut()
            .flatten()
            .find(|e| e.id == id)
    }
}

fn resolve_loop(
    mode: LoopMode,
    metadata_range: Option<LoopRange>,
    total_frames: u64,
    behavior: LoopBehavior,
) -> (Option<LoopRange>, bool) {
    match behavior {
        LoopBehavior::OneShot => (metadata_range, false),
        LoopBehavior::Loop => {
            let range = metadata_range.or((total_frames > 0).then_some(LoopRange {
                start_frame: 0,
                end_frame: total_frames,
            }));
            (range, range.is_some())
        }
        LoopBehavior::FromMetadata => match mode {
            LoopMode::None => (None, false),
            LoopMode::WholeTrack | LoopMode::Range(_) => (metadata_range, metadata_range.is_some()),
        },
    }
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{PI, SQRT_2};

    use m2_media::compute_rms;

    use super::*;
    use crate::archive::ArchiveCacheConfig;

    fn sine_pcm16(
        channels: u16,
        sample_rate: u32,
        freq_hz: f32,
        amplitude: f32,
        frames: usize,
    ) -> Vec<i16> {
        let mut out = Vec::with_capacity(frames * usize::from(channels));
        for i in 0..frames {
            let phase = 2.0 * PI * freq_hz * (i as f32) / (sample_rate as f32);
            let s = (phase.sin() * amplitude * 32767.0).round() as i16;
            out.push(s);
            if channels == 2 {
                out.push(s);
            }
        }
        out
    }

    fn const_pcm16(channels: u16, value: i16, frames: usize) -> Vec<i16> {
        vec![value; frames * usize::from(channels)]
    }

    #[test]
    fn hierarchical_volume_mute_and_multi_voice_mix() {
        let mut mixer = AudioMixer::new(MixerConfig {
            sample_rate: 48_000,
            default_ramp_ms: 0.0,
            ..MixerConfig::default()
        })
        .unwrap();

        // Two constant DC tracks at 0.5 amplitude (16384 / 32768 = 0.5).
        let a1 = LoadedSoundArchive::from_pcm16_samples(
            "arc_a",
            "tone",
            2,
            48_000,
            &const_pcm16(2, 16_384, 4096),
            None,
        )
        .unwrap();
        let a2 = LoadedSoundArchive::from_pcm16_samples(
            "arc_b",
            "tone",
            2,
            48_000,
            &const_pcm16(2, 16_384, 4096),
            None,
        )
        .unwrap();
        mixer.load_archive(a1);
        mixer.load_archive(a2);

        mixer.set_master_volume(0.8);
        mixer.set_group_volume(1, 0.5);
        mixer.set_archive_volume("arc_a", 0.5);

        let h1 = mixer
            .play_voice(
                "arc_a",
                "tone",
                PlayOptions::default().with_group(1).with_volume(0.5),
            )
            .unwrap();
        let h2 = mixer
            .play_voice(
                "arc_b",
                "tone",
                PlayOptions::default().with_group(2).with_volume(0.25),
            )
            .unwrap();

        let mut buf = [0.0f32; 512];
        mixer.render_interleaved_f32(&mut buf);

        let center = 1.0 / SQRT_2;
        // h1: 0.5 * 0.8 (master) * 0.5 (group) * 0.5 (archive) * 0.5 (voice) * center
        let expected_h1 = 0.5 * 0.8 * 0.5 * 0.5 * 0.5 * center;
        // h2: 0.5 * 0.8 (master) * 1.0 (group) * 1.0 (archive) * 0.25 (voice) * center
        let expected_h2 = 0.5 * 0.8 * 0.25 * center;
        let expected_sum = expected_h1 + expected_h2;

        for &s in &buf {
            assert!(
                (s - expected_sum).abs() < 1e-4,
                "expected {expected_sum}, got {s}"
            );
        }

        // Mute suppresses output cleanly to 0.0.
        mixer.set_mute(true);
        mixer.render_interleaved_f32(&mut buf);
        assert!(buf.iter().all(|&s| s == 0.0));
        assert_eq!(mixer.master_rms(), 0.0);

        // Unmute restores signal.
        mixer.set_mute(false);
        mixer.render_interleaved_f32(&mut buf);
        assert!((buf[0] - expected_sum).abs() < 1e-4);

        // Stopping group 1 leaves only h2.
        mixer.stop_group(1);
        assert!(!mixer.is_voice_playing(h1));
        assert!(mixer.is_voice_playing(h2));
        mixer.render_interleaved_f32(&mut buf);
        assert!((buf[0] - expected_h2).abs() < 1e-4);
    }

    #[test]
    fn pause_and_resume_preserve_position_without_clicks() {
        let mut mixer = AudioMixer::new(MixerConfig {
            sample_rate: 48_000,
            default_ramp_ms: 5.0,
            ..MixerConfig::default()
        })
        .unwrap();

        let samples = sine_pcm16(1, 48_000, 440.0, 0.5, 48_000);
        let arc =
            LoadedSoundArchive::from_pcm16_samples("voice_arc", "line1", 1, 48_000, &samples, None)
                .unwrap();
        mixer.load_archive(arc);

        let h = mixer
            .play_voice("voice_arc", "line1", PlayOptions::default())
            .unwrap();

        let mut buf = [0.0f32; 512];
        mixer.render_interleaved_f32(&mut buf);
        assert!(mixer.voice_rms(h) > 0.1);

        mixer.pause_voice(h);
        let pos_paused = mixer.voice_position_frames(h).unwrap();
        assert!(mixer.is_voice_paused(h));
        assert!(!mixer.is_voice_playing(h));

        mixer.render_interleaved_f32(&mut buf);
        assert!(buf.iter().all(|&s| s == 0.0));
        assert_eq!(mixer.voice_rms(h), 0.0);
        assert_eq!(mixer.voice_position_frames(h).unwrap(), pos_paused);

        // Resume ramps smoothly from 0 without a sharp click.
        mixer.resume_voice(h);
        assert!(mixer.is_voice_playing(h));
        let mut resumed = [0.0f32; 1024];
        mixer.render_interleaved_f32(&mut resumed);
        assert!(mixer.voice_position_frames(h).unwrap() > pos_paused);
        assert!(
            resumed[0].abs() < 0.02,
            "resume clicked at sample 0: {}",
            resumed[0]
        );
        assert!(mixer.voice_rms(h) > 0.05);
    }

    #[test]
    fn fade_in_and_fade_out_and_stop_are_click_free() {
        let mut mixer = AudioMixer::new(MixerConfig {
            sample_rate: 48_000,
            default_ramp_ms: 8.0,
            ..MixerConfig::default()
        })
        .unwrap();

        // Constant 0.8 DC signal makes inter-sample click detection maximally sensitive.
        let dc = const_pcm16(2, 26_214, 48_000);
        let arc =
            LoadedSoundArchive::from_pcm16_samples("bgm", "dc", 2, 48_000, &dc, None).unwrap();
        mixer.load_archive(arc);

        // Fade in over 10 ms (480 frames).
        let h = mixer
            .play_voice("bgm", "dc", PlayOptions::default().with_fade_in_ms(10.0))
            .unwrap();

        let mut in_buf = vec![0.0f32; 960 * 2]; // 20 ms
        mixer.render_interleaved_f32(&mut in_buf);

        let mut max_delta = 0.0f32;
        for f in 1..960 {
            let d = (in_buf[f * 2] - in_buf[(f - 1) * 2]).abs();
            if d > max_delta {
                max_delta = d;
            }
        }
        assert!(
            max_delta < 0.005,
            "fade-in discontinuity detected: max_delta={max_delta}"
        );
        // Should reach steady full level by the second half.
        let expected_steady = (26_214.0 / 32_768.0) / SQRT_2;
        assert!((in_buf[959 * 2] - expected_steady).abs() < 1e-3);

        // Now fade out and stop over 10 ms (480 frames).
        mixer.fade_out_and_stop(h, 10.0);
        let mut out_buf = vec![0.0f32; 600 * 2];
        mixer.render_interleaved_f32(&mut out_buf);

        // Voice must have automatically stopped and freed its slot.
        assert!(!mixer.is_voice_active(h));
        assert_eq!(mixer.active_voice_count(), 0);

        // Check continuity from last sample of in_buf through out_buf.
        let mut prev = in_buf[959 * 2];
        let mut max_out_delta = 0.0f32;
        for f in 0..600 {
            let cur = out_buf[f * 2];
            let d = (cur - prev).abs();
            if d > max_out_delta {
                max_out_delta = d;
            }
            prev = cur;
        }
        assert!(
            max_out_delta < 0.005,
            "fade-out discontinuity detected: max_out_delta={max_out_delta}"
        );
        // After frame 480, output must be strictly zero.
        assert!(out_buf[485 * 2..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn equal_power_panning_left_center_right() {
        let mut mixer = AudioMixer::new(MixerConfig {
            sample_rate: 48_000,
            default_ramp_ms: 0.0,
            ..MixerConfig::default()
        })
        .unwrap();

        let mono = sine_pcm16(1, 48_000, 1000.0, 0.5, 4800);
        let arc =
            LoadedSoundArchive::from_pcm16_samples("se", "beep", 1, 48_000, &mono, None).unwrap();
        mixer.load_archive(arc);

        let measure = |pan: f32, m: &mut AudioMixer| -> (f32, f32) {
            let h = m
                .play_voice("se", "beep", PlayOptions::default().with_pan(pan))
                .unwrap();
            let mut buf = [0.0f32; 960 * 2];
            m.render_interleaved_f32(&mut buf);
            m.stop_voice(h);
            let mut l_sq = 0.0f64;
            let mut r_sq = 0.0f64;
            for f in 0..960 {
                l_sq += f64::from(buf[f * 2]).powi(2);
                r_sq += f64::from(buf[f * 2 + 1]).powi(2);
            }
            ((l_sq / 960.0).sqrt() as f32, (r_sq / 960.0).sqrt() as f32)
        };

        let (ll, lr) = measure(-1.0, &mut mixer);
        let (cl, cr) = measure(0.0, &mut mixer);
        let (rl, rr) = measure(1.0, &mut mixer);

        assert!(ll > 0.3 && lr == 0.0, "hard left failed: ({ll}, {lr})");
        assert!(rl == 0.0 && rr > 0.3, "hard right failed: ({rl}, {rr})");
        assert!((cl - cr).abs() < 1e-5, "center imbalanced: ({cl}, {cr})");
        // Total power L^2 + R^2 must be conserved across pan positions.
        let p_left = ll * ll + lr * lr;
        let p_center = cl * cl + cr * cr;
        let p_right = rl * rl + rr * rr;
        assert!((p_left - p_center).abs() < 1e-4);
        assert!((p_right - p_center).abs() < 1e-4);
    }

    #[test]
    fn resampling_47999_to_48000_and_pitch_half_and_double() {
        // 1. Resample 47999 Hz -> 48000 Hz preserving frequency and smoothness.
        let src_rate = 47_999u32;
        let freq = 440.0f32;
        let sine = sine_pcm16(2, src_rate, freq, 0.5, src_rate as usize);
        let arc = LoadedSoundArchive::from_pcm16_samples(
            "bgm03_sim",
            "bgm",
            2,
            src_rate,
            &sine,
            Some(LoopRange {
                start_frame: 1000,
                end_frame: 40_000,
            }),
        )
        .unwrap();

        let mut mixer = AudioMixer::new(MixerConfig {
            sample_rate: 48_000,
            default_ramp_ms: 0.0,
            ..MixerConfig::default()
        })
        .unwrap();
        mixer.load_archive(arc);

        let h = mixer
            .play_voice(
                "bgm03_sim",
                "bgm",
                PlayOptions::default().with_looping(false),
            )
            .unwrap();
        let mut out = vec![0.0f32; 48_000 * 2]; // 1 second at 48 kHz
        mixer.render_interleaved_f32(&mut out);

        // Count rising zero-crossings on left channel over 1.0 s -> must match ~440 Hz.
        let mut crossings = 0usize;
        let mut max_step = 0.0f32;
        for f in 1..48_000 {
            let prev = out[(f - 1) * 2];
            let cur = out[f * 2];
            if prev <= 0.0 && cur > 0.0 {
                crossings += 1;
            }
            let d = (cur - prev).abs();
            if d > max_step {
                max_step = d;
            }
        }
        assert!(
            (439..=441).contains(&crossings),
            "expected ~440 crossings for 47999->48000 resampling, got {crossings}"
        );
        assert!(max_step < 0.05, "unexpected resampling spike: {max_step}");
        mixer.stop_voice(h);

        // 2. Pitch = 2.0 doubles perceived frequency (~880 Hz) and halves duration.
        let short_sine = sine_pcm16(1, 48_000, 440.0, 0.5, 4_800); // 100 ms source
        let short_arc = LoadedSoundArchive::from_pcm16_samples(
            "pitch_test",
            "tone",
            1,
            48_000,
            &short_sine,
            None,
        )
        .unwrap();
        mixer.load_archive(short_arc);

        let h_fast = mixer
            .play_voice("pitch_test", "tone", PlayOptions::default().with_pitch(2.0))
            .unwrap();
        let mut fast_buf = vec![0.0f32; 3_000 * 2]; // 62.5 ms (> 50 ms pitched duration)
        mixer.render_interleaved_f32(&mut fast_buf);
        assert!(
            !mixer.is_voice_active(h_fast),
            "pitch=2.0 should finish within 50 ms"
        );
        // Zero-crossings in the active 50 ms should be ~44 (880 Hz * 0.05 s = 44).
        let fast_crossings = (1..2400)
            .filter(|&f| fast_buf[(f - 1) * 2] <= 0.0 && fast_buf[f * 2] > 0.0)
            .count();
        assert!(
            (42..=46).contains(&fast_crossings),
            "expected ~44 crossings at pitch=2.0, got {fast_crossings}"
        );

        // 3. Pitch = 0.5 halves perceived frequency (~220 Hz) and doubles duration (~200 ms).
        let h_slow = mixer
            .play_voice("pitch_test", "tone", PlayOptions::default().with_pitch(0.5))
            .unwrap();
        let mut slow_buf = vec![0.0f32; 4_800 * 2]; // 100 ms (halfway through 200 ms)
        mixer.render_interleaved_f32(&mut slow_buf);
        assert!(
            mixer.is_voice_playing(h_slow),
            "pitch=0.5 should still be playing at 100 ms"
        );
        let slow_crossings = (1..4800)
            .filter(|&f| slow_buf[(f - 1) * 2] <= 0.0 && slow_buf[f * 2] > 0.0)
            .count();
        assert!(
            (21..=23).contains(&slow_crossings),
            "expected ~22 crossings at pitch=0.5 over 100 ms, got {slow_crossings}"
        );
    }

    #[test]
    fn exact_rms_and_external_pcm_video_stream() {
        let mut mixer = AudioMixer::new(MixerConfig {
            sample_rate: 48_000,
            default_ramp_ms: 0.0,
            ..MixerConfig::default()
        })
        .unwrap();

        // Single voice: voice_rms, group_rms, master_rms, and compute_rms(&out) must all agree.
        let sine = sine_pcm16(2, 48_000, 1000.0, 0.6, 4800);
        let arc = LoadedSoundArchive::from_pcm16_samples("v", "s", 2, 48_000, &sine, None).unwrap();
        mixer.load_archive(arc);
        let h = mixer
            .play_voice("v", "s", PlayOptions::default().with_group(3))
            .unwrap();

        let mut out = [0.0f32; 960 * 2];
        mixer.render_interleaved_f32(&mut out);
        let measured = compute_rms(&out);
        assert!((mixer.voice_rms(h) - measured).abs() < 1e-5);
        assert!((mixer.group_rms(3) - measured).abs() < 1e-5);
        assert!((mixer.master_rms() - measured).abs() < 1e-5);
        mixer.stop_voice(h);

        // External stereo PCM stream (e.g. WebM Opus 48 kHz video audio).
        let (ext_id, producer) = mixer
            .create_external_stream(ExternalStreamConfig {
                sample_rate: 48_000,
                capacity_frames: 2048,
                volume: 0.5,
                group: Some(7),
            })
            .unwrap();

        let mut video_frames = vec![0.0f32; 512 * 2];
        for i in 0..512 {
            let s = (2.0 * PI * 440.0 * (i as f32) / 48_000.0).sin() * 0.8;
            video_frames[i * 2] = s;
            video_frames[i * 2 + 1] = s;
        }
        assert_eq!(producer.push_interleaved_f32(&video_frames), 512);
        assert_eq!(producer.buffered_frames(), 512);

        let mut ext_out = [0.0f32; 512 * 2];
        mixer.render_interleaved_f32(&mut ext_out);
        assert_eq!(producer.buffered_frames(), 0);
        let ext_rms = compute_rms(&ext_out);
        // Sine amp 0.8 * volume 0.5 = 0.4 -> RMS = 0.4 / sqrt(2) ~= 0.2828.
        assert!((ext_rms - (0.4 / SQRT_2)).abs() < 0.01);
        assert!((mixer.external_stream_rms(ext_id) - ext_rms).abs() < 1e-5);
        assert!((producer.rms() - ext_rms).abs() < 1e-5);
        assert!((mixer.group_rms(7) - ext_rms).abs() < 1e-5);

        // Underrun produces clean silence without error.
        mixer.render_interleaved_f32(&mut ext_out);
        assert!(ext_out.iter().all(|&s| s == 0.0));
        assert!(mixer.remove_external_stream(ext_id));
    }

    #[test]
    fn archive_lru_eviction_does_not_interrupt_playing_voice() {
        let mut mixer = AudioMixer::new(MixerConfig {
            sample_rate: 48_000,
            default_ramp_ms: 0.0,
            archive_cache: ArchiveCacheConfig {
                max_archives: 2,
                max_bytes: 1024 * 1024,
            },
            ..MixerConfig::default()
        })
        .unwrap();

        for name in ["a1", "a2"] {
            let arc = LoadedSoundArchive::from_pcm16_samples(
                name,
                "t",
                1,
                48_000,
                &const_pcm16(1, 16_000, 4096),
                None,
            )
            .unwrap();
            mixer.load_archive(arc);
        }
        let h1 = mixer.play_voice("a1", "t", PlayOptions::default()).unwrap();

        // Loading a3 evicts the least-recently-used archive (a2 since a1 was just touched).
        let a3 = LoadedSoundArchive::from_pcm16_samples(
            "a3",
            "t",
            1,
            48_000,
            &const_pcm16(1, 16_000, 4096),
            None,
        )
        .unwrap();
        mixer.load_archive(a3);
        assert_eq!(mixer.loaded_archive_count(), 2);
        assert!(mixer.is_archive_loaded("a1"));
        assert!(!mixer.is_archive_loaded("a2"));

        // Explicitly unloading a1 while h1 is playing must NOT interrupt h1.
        assert!(mixer.unload_archive("a1"));
        assert!(!mixer.is_archive_loaded("a1"));
        let mut buf = [0.0f32; 512];
        mixer.render_interleaved_f32(&mut buf);
        assert!(mixer.is_voice_playing(h1));
        assert!(mixer.voice_rms(h1) > 0.2);
    }

    #[test]
    fn soft_limiter_protects_dense_polyphonic_mix() {
        let mut mixer = AudioMixer::new(MixerConfig {
            sample_rate: 48_000,
            default_ramp_ms: 0.0,
            ..MixerConfig::default()
        })
        .unwrap();

        let loud = const_pcm16(2, 32_000, 1024);
        let arc =
            LoadedSoundArchive::from_pcm16_samples("loud", "t", 2, 48_000, &loud, None).unwrap();
        mixer.load_archive(arc);

        for _ in 0..10 {
            mixer
                .play_voice("loud", "t", PlayOptions::default().with_volume(1.0))
                .unwrap();
        }

        let mut buf = [0.0f32; 512];
        mixer.render_interleaved_f32(&mut buf);
        assert!(
            buf.iter()
                .all(|&s| s.is_finite() && (-1.0..=1.0).contains(&s))
        );
        assert!(buf[0] > 0.95 && buf[0] <= 1.0);
    }

    #[test]
    fn find_archive_for_label_resolves_loaded_sound_bank() {
        let mut mixer = AudioMixer::new(MixerConfig::default()).unwrap();
        let pcm = const_pcm16(2, 4_000, 128);
        let arc =
            LoadedSoundArchive::from_pcm16_samples("syssearc", "cursor", 2, 48_000, &pcm, None)
                .unwrap();
        mixer.load_archive(arc);

        assert_eq!(mixer.find_archive_for_label("cursor"), Some("syssearc"));
        assert_eq!(mixer.find_archive_for_label("nonexistent"), None);
        assert_eq!(mixer.find_archive_for_label(""), None);
    }
}
