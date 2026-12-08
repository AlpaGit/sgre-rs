//! Pure-Rust, portable real-time audio mixer for M2LIB visual novels (PC desktop,
//! `wasm32-unknown-unknown`, `aarch64-linux-android`).
//!
//! Zero C dependencies, zero OS audio backend coupling, zero `unsafe`, and zero heap allocations
//! inside `render_interleaved_f32`.
//!
//! ## Usage modes
//! - **Single-threaded / WASM / deterministic tests**: construct [`AudioMixer`] directly, load
//!   PSB v3 sound archives (`proton/sound`, `proton/voice`), play voices, and call
//!   [`AudioMixer::render_interleaved_f32`].
//! - **OS audio callback (`cpal` / AAudio)**: call [`AudioEngine::create`] to obtain a paired
//!   ([`AudioController`], [`AudioRenderer`]). Keep [`AudioController`] on the main thread (PSB
//!   parsing, bounded LRU archive cache, non-blocking commands, lock-free RMS telemetry) and move
//!   [`AudioRenderer`] (`Send + 'static`) into the audio output callback.
//! - **WebM / Opus video audio**: call `create_external_stream` on either [`AudioMixer`] or
//!   [`AudioController`] to obtain a wait-free [`PcmRingProducer`] for mixing decoded movie audio
//!   into the same stereo output stream.

#![forbid(unsafe_code)]

pub mod archive;
pub mod dsp;
pub mod engine;
pub mod error;
pub mod external;
pub mod mixer;
pub mod stream;

pub use archive::{ArchiveCache, ArchiveCacheConfig, ArchiveId, LoadedSoundArchive, TrackEntry};
pub use dsp::{
    MAX_PITCH, MAX_SAMPLE_RATE, MAX_VOLUME, MIN_PITCH, MIN_SAMPLE_RATE, SOFT_LIMIT_KNEE,
    equal_power_pan_gains, soft_limit,
};
pub use engine::{AudioController, AudioEngine, AudioRenderer, DEFAULT_COMMAND_QUEUE_CAPACITY};
pub use error::{AudioError, Result};
pub use external::{
    DEFAULT_EXTERNAL_RING_FRAMES, ExternalStreamConfig, ExternalStreamId, PcmRingProducer,
};
pub use mixer::{
    AudioMixer, DEFAULT_MAX_EXTERNAL_STREAMS, DEFAULT_MAX_VOICES, DEFAULT_RAMP_MS,
    DEFAULT_SAMPLE_RATE, LoopBehavior, MixerConfig, PlayOptions,
};
pub use stream::OwnedAudioStream;
