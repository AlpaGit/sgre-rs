//! Error types for `m2-audio`.

use thiserror::Error;

/// Errors returned by [`crate::AudioMixer`], [`crate::LoadedSoundArchive`], and
/// [`crate::AudioController`].
#[derive(Debug, Error)]
pub enum AudioError {
    /// Output or stream sample rate is outside the supported range (`8_000..=384_000` Hz).
    #[error("invalid sample rate: {0} Hz (expected 8000..=384000)")]
    InvalidSampleRate(u32),

    /// Underlying PSB or WAVE media decoding error from `m2-media`.
    #[error("media error: {0}")]
    Media(#[from] m2_media::Error),

    /// Requested archive name is not currently loaded in the cache.
    #[error("sound archive `{0}` is not loaded")]
    ArchiveNotLoaded(String),

    /// Requested voice label does not exist inside the loaded archive.
    #[error("voice label `{label}` not found in archive `{archive}`")]
    VoiceNotFound {
        /// Archive name that was queried.
        archive: String,
        /// Voice label that was not found.
        label: String,
    },

    /// Sound archive PSB contained zero playable voice entries.
    #[error("sound archive `{0}` contains no playable voices")]
    EmptyArchive(String),

    /// Voice data slice fell outside its owning PSB buffer (malformed slice bounds).
    #[error("invalid voice byte range inside sound archive `{0}`")]
    InvalidTrackBounds(String),

    /// Voice pool is full and no lower-priority or stealable slot was available.
    #[error("no free voice slots available (max {0})")]
    NoFreeVoiceSlot(usize),

    /// External PCM stream pool is full.
    #[error("no free external stream slots available (max {0})")]
    NoFreeExternalStreamSlot(usize),

    /// Command queue between `AudioController` and `AudioRenderer` is full or disconnected.
    #[error("audio command queue is full or disconnected")]
    CommandQueueUnavailable,
}

/// Convenience result alias for `m2-audio`.
pub type Result<T> = std::result::Result<T, AudioError>;
