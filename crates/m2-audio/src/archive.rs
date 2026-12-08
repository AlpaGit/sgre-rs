//! Loaded PSB v3 sound archives and bounded LRU archive cache.
//!
//! Parsing happens once when an archive is loaded (off the real-time audio thread). Each track
//! stores only its [`WaveFormat`], loop metadata, and a zero-copy byte range inside the shared
//! `Arc<[u8]>` PSB buffer. Active voices retain an [`Arc`] clone of the archive so unloading or
//! LRU eviction never interrupts playing voices.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use m2_media::{AudioCodec, LoopMode, LoopRange, SoundArchive, WAVE_FORMAT_PCM, WaveFormat};

use crate::dsp::{MAX_SAMPLE_RATE, MIN_SAMPLE_RATE};
use crate::error::{AudioError, Result};

/// Compact interned identifier for a sound archive name, avoiding string comparisons or hash
/// lookups on the real-time audio path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArchiveId(pub(crate) u32);

impl ArchiveId {
    /// Sentinel identifier used for voices not associated with a named archive.
    pub const NONE: Self = Self(0);

    /// Returns the raw numeric identifier.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Pre-indexed metadata and zero-copy byte range for one playable track inside a
/// [`LoadedSoundArchive`].
#[derive(Debug, Clone)]
pub struct TrackEntry {
    // Owned label string built once at archive load time so callers can look up tracks by name.
    label: String,
    format: WaveFormat,
    data_start: usize,
    data_len: usize,
    total_frames: u64,
    loop_mode: LoopMode,
    loop_range: Option<LoopRange>,
}

impl TrackEntry {
    /// Returns the voice label declared in the archive (`voice.<label>`).
    #[inline]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Returns the parsed WAVE/ADPCM format header.
    #[inline]
    pub const fn format(&self) -> &WaveFormat {
        &self.format
    }

    /// Returns the byte range of encoded audio samples inside the archive's buffer.
    #[inline]
    pub const fn data_range(&self) -> Range<usize> {
        self.data_start..(self.data_start + self.data_len)
    }

    /// Returns the total number of decodable sample frames.
    #[inline]
    pub const fn total_frames(&self) -> u64 {
        self.total_frames
    }

    /// Returns the archive's declared loop mode.
    #[inline]
    pub const fn loop_mode(&self) -> LoopMode {
        self.loop_mode
    }

    /// Returns the archive's sample-frame loop range, if any.
    #[inline]
    pub const fn loop_range(&self) -> Option<LoopRange> {
        self.loop_range
    }

    /// Returns one non-looped pass duration in seconds.
    #[inline]
    pub fn duration_secs(&self) -> f64 {
        (self.total_frames as f64) / f64::from(self.format.sample_rate)
    }
}

/// Immutable, thread-safe parsed sound archive backed by a shared `Arc<[u8]>` buffer.
#[derive(Debug)]
pub struct LoadedSoundArchive {
    // Archive name allocated once at load time for cache indexing and error messages.
    name: String,
    // Shared across threads and active voices so encoded audio is never duplicated.
    psb_bytes: Arc<[u8]>,
    // Typically 1 to 6 entries (e.g. `syssearc` has 6); linear scan beats hashing in size and speed.
    tracks: Vec<TrackEntry>,
}

impl LoadedSoundArchive {
    /// Parses a PSB v3 `id = "sound_archive"` buffer (`proton/sound`, `proton/voice`) into a
    /// shared [`LoadedSoundArchive`].
    ///
    /// # Errors
    /// Returns an error if the PSB is invalid, uses an unsupported codec (such as xWMA), or
    /// contains zero playable voices.
    pub fn from_psb_bytes(
        name: impl Into<String>,
        psb_bytes: impl Into<Arc<[u8]>>,
    ) -> Result<Arc<Self>> {
        let name = name.into();
        let psb_bytes: Arc<[u8]> = psb_bytes.into();
        let parsed = SoundArchive::parse_bytes(&psb_bytes)?;

        let base_addr = psb_bytes.as_ptr().addr();
        let buf_len = psb_bytes.len();

        // Pre-allocated to the exact number of voices in the archive.
        let mut tracks = Vec::with_capacity(parsed.voice_count());
        let mut bounds_err = false;

        parsed.for_each_voice(|label, voice| {
            let start_addr = voice.data.as_ptr().addr();
            let data_len = voice.data.len();
            let Some(rel_start) = start_addr.checked_sub(base_addr) else {
                bounds_err = true;
                return Ok(());
            };
            let Some(rel_end) = rel_start.checked_add(data_len) else {
                bounds_err = true;
                return Ok(());
            };
            if rel_end > buf_len {
                bounds_err = true;
                return Ok(());
            }
            tracks.push(TrackEntry {
                label: label.to_owned(),
                format: voice.format,
                data_start: rel_start,
                data_len,
                total_frames: voice.total_frames,
                loop_mode: voice.loop_mode,
                loop_range: voice.loop_range,
            });
            Ok(())
        })?;

        if bounds_err {
            return Err(AudioError::InvalidTrackBounds(name));
        }
        if tracks.is_empty() {
            return Err(AudioError::EmptyArchive(name));
        }

        Ok(Arc::new(Self {
            name,
            psb_bytes,
            tracks,
        }))
    }

    /// Builds a single-track [`LoadedSoundArchive`] from raw encoded bytes (PCM16 or MS-ADPCM)
    /// and a [`WaveFormat`]. Useful for procedural audio, custom streams, and deterministic tests.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidSampleRate`] if `format.sample_rate` is outside
    /// `8_000..=384_000` Hz.
    pub fn from_raw_encoded(
        name: impl Into<String>,
        label: impl Into<String>,
        format: WaveFormat,
        encoded_bytes: impl Into<Arc<[u8]>>,
        loop_range: Option<LoopRange>,
    ) -> Result<Arc<Self>> {
        if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&format.sample_rate) {
            return Err(AudioError::InvalidSampleRate(format.sample_rate));
        }
        let name = name.into();
        let psb_bytes: Arc<[u8]> = encoded_bytes.into();
        let total_frames = format.total_frames(&psb_bytes);
        let clamped_loop = loop_range.and_then(|lr| {
            let end = lr.end_frame.min(total_frames);
            (lr.start_frame < end).then_some(LoopRange {
                start_frame: lr.start_frame,
                end_frame: end,
            })
        });
        let loop_mode = match clamped_loop {
            Some(r) if r.start_frame == 0 && r.end_frame == total_frames => LoopMode::WholeTrack,
            Some(r) => LoopMode::Range(r),
            None => LoopMode::None,
        };

        let entry = TrackEntry {
            label: label.into(),
            format,
            data_start: 0,
            data_len: psb_bytes.len(),
            total_frames,
            loop_mode,
            loop_range: clamped_loop,
        };

        Ok(Arc::new(Self {
            name,
            psb_bytes,
            tracks: vec![entry],
        }))
    }

    /// Convenience constructor wrapping interleaved signed 16-bit PCM samples (`channels` = 1 or 2).
    ///
    /// # Errors
    /// Returns an error if `channels` is not 1 or 2, or `sample_rate` is invalid.
    pub fn from_pcm16_samples(
        name: impl Into<String>,
        label: impl Into<String>,
        channels: u16,
        sample_rate: u32,
        samples: &[i16],
        loop_range: Option<LoopRange>,
    ) -> Result<Arc<Self>> {
        if channels != 1 && channels != 2 {
            return Err(AudioError::Media(m2_media::Error::InvalidAudioFormat(
                "only mono (1) and stereo (2) channels are supported",
            )));
        }
        if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&sample_rate) {
            return Err(AudioError::InvalidSampleRate(sample_rate));
        }
        let block_align = channels * 2;
        let format = WaveFormat {
            channels,
            sample_rate,
            avg_bytes_per_sec: sample_rate.saturating_mul(u32::from(block_align)),
            block_align,
            bits_per_sample: 16,
            codec: AudioCodec::Pcm16,
        };
        // Packed once into little-endian bytes so the streaming decoder reads it directly.
        let mut raw = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        Self::from_raw_encoded(name, label, format, raw, loop_range)
    }

    /// Returns the archive's logical name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the underlying shared buffer size in bytes.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.psb_bytes.len()
    }

    /// Returns the shared raw buffer.
    #[inline]
    pub(crate) fn buffer(&self) -> &Arc<[u8]> {
        &self.psb_bytes
    }

    /// Returns all indexed tracks in archive order.
    #[inline]
    pub fn tracks(&self) -> &[TrackEntry] {
        &self.tracks
    }

    /// Returns the first track in the archive, if any.
    #[inline]
    pub fn first_track(&self) -> Option<&TrackEntry> {
        self.tracks.first()
    }

    /// Looks up a track by label. An empty `label` resolves to the first track in the archive.
    pub fn find_track_index(&self, label: &str) -> Option<usize> {
        if label.is_empty() {
            return (!self.tracks.is_empty()).then_some(0);
        }
        self.tracks.iter().position(|t| t.label == label)
    }

    /// Looks up a track by label (or first track when `label` is empty).
    #[inline]
    pub fn get_track(&self, label: &str) -> Option<&TrackEntry> {
        let idx = self.find_track_index(label)?;
        self.tracks.get(idx)
    }
}

/// Configuration for the bounded LRU [`ArchiveCache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchiveCacheConfig {
    /// Maximum number of resident archives before LRU eviction (default `128`).
    pub max_archives: usize,
    /// Maximum total resident PSB bytes before LRU eviction (default `64 MiB`).
    pub max_bytes: usize,
}

impl Default for ArchiveCacheConfig {
    fn default() -> Self {
        Self {
            max_archives: 128,
            max_bytes: 64 * 1024 * 1024,
        }
    }
}

struct CachedArchive {
    id: ArchiveId,
    archive: Arc<LoadedSoundArchive>,
    last_used: u64,
}

/// Bounded LRU cache of loaded [`LoadedSoundArchive`] instances plus archive-name interning.
///
/// Always manipulated on the control plane (never on the real-time audio callback).
pub struct ArchiveCache {
    config: ArchiveCacheConfig,
    // Interns archive names to compact u32 IDs so RT voice slots never hold Strings.
    name_to_id: HashMap<String, ArchiveId>,
    next_id: u32,
    entries: HashMap<String, CachedArchive>,
    total_bytes: usize,
    clock: u64,
}

impl ArchiveCache {
    /// Creates a new empty cache with the given bounds.
    pub fn new(config: ArchiveCacheConfig) -> Self {
        Self {
            config,
            name_to_id: HashMap::new(),
            next_id: 1,
            entries: HashMap::new(),
            total_bytes: 0,
            clock: 0,
        }
    }

    /// Interns `name` to a stable [`ArchiveId`].
    pub fn intern_name(&mut self, name: &str) -> ArchiveId {
        if let Some(&id) = self.name_to_id.get(name) {
            return id;
        }
        let id = ArchiveId(self.next_id);
        self.next_id = self.next_id.saturating_add(1).max(1);
        // Allocated once per distinct archive name over the session lifetime.
        self.name_to_id.insert(name.to_owned(), id);
        id
    }

    /// Looks up an already-interned [`ArchiveId`] without allocating.
    #[inline]
    pub fn lookup_id(&self, name: &str) -> Option<ArchiveId> {
        self.name_to_id.get(name).copied()
    }

    /// Inserts or replaces a loaded archive and evicts least-recently-used entries if bounds are
    /// exceeded. Returns its interned [`ArchiveId`].
    pub fn insert(&mut self, archive: Arc<LoadedSoundArchive>) -> ArchiveId {
        let name = archive.name().to_owned();
        let id = self.intern_name(&name);
        let bytes = archive.byte_len();
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;

        if let Some(prev) = self.entries.insert(
            name,
            CachedArchive {
                id,
                archive,
                last_used: stamp,
            },
        ) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.archive.byte_len());
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.evict_if_needed(id);
        id
    }

    /// Looks up a loaded archive by name and updates its LRU timestamp.
    pub fn get_touch(&mut self, name: &str) -> Option<(ArchiveId, Arc<LoadedSoundArchive>)> {
        let entry = self.entries.get_mut(name)?;
        self.clock = self.clock.wrapping_add(1);
        entry.last_used = self.clock;
        Some((entry.id, Arc::clone(&entry.archive)))
    }

    /// Looks up a loaded archive without modifying LRU order.
    pub fn get(&self, name: &str) -> Option<(ArchiveId, &Arc<LoadedSoundArchive>)> {
        let entry = self.entries.get(name)?;
        Some((entry.id, &entry.archive))
    }

    /// Returns `true` if `name` is currently resident in the cache.
    #[inline]
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Searches currently resident archives for a track matching `label` (used when Squirrel calls
    /// `Sound.playVoice(label)` without an archive name, e.g. `"cursor"` / `"ok"` inside loaded
    /// `"syssearc"`). Returns the most recently used matching archive name (ties broken
    /// deterministically by archive name).
    pub fn find_archive_for_label(&self, label: &str) -> Option<&str> {
        if label.is_empty() {
            return None;
        }
        let mut best: Option<(&str, u64)> = None;
        for (name, entry) in &self.entries {
            if entry.archive.find_track_index(label).is_some() {
                let better = match best {
                    None => true,
                    Some((best_name, best_stamp)) => {
                        entry.last_used > best_stamp
                            || (entry.last_used == best_stamp && name.as_str() < best_name)
                    }
                };
                if better {
                    best = Some((name.as_str(), entry.last_used));
                }
            }
        }
        best.map(|(name, _)| name)
    }

    /// Removes `name` from the cache. Returns `true` if it was present.
    pub fn remove(&mut self, name: &str) -> bool {
        if let Some(removed) = self.entries.remove(name) {
            self.total_bytes = self.total_bytes.saturating_sub(removed.archive.byte_len());
            return true;
        }
        false
    }

    /// Clears all resident archives from the cache.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    /// Returns the number of currently resident archives.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no archives are currently cached.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the total encoded PSB bytes currently held in the cache.
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    fn evict_if_needed(&mut self, keep_id: ArchiveId) {
        let max_archives = self.config.max_archives.max(1);
        let max_bytes = self.config.max_bytes;

        while self.entries.len() > max_archives
            || (max_bytes > 0 && self.total_bytes > max_bytes && self.entries.len() > 1)
        {
            let victim_key = self
                .entries
                .iter()
                .filter(|(_, entry)| entry.id != keep_id)
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, _)| k.clone());

            let Some(key) = victim_key else {
                break;
            };
            if let Some(removed) = self.entries.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.archive.byte_len());
            }
        }
    }
}

/// Ensures `WAVE_FORMAT_PCM` is kept linked cleanly with `m2-media` constants.
#[allow(dead_code)]
const _PCM_TAG_CHECK: u16 = WAVE_FORMAT_PCM;
