//! Error types for `m2-motion`.

use thiserror::Error;

/// Result alias for `m2-motion` operations.
pub type Result<T> = core::result::Result<T, Error>;

/// Errors produced while parsing or evaluating M2LIB PSB v4 motion documents.
#[derive(Debug, Error)]
pub enum Error {
    /// Underlying archive / PSB binary decoding error.
    #[error("PSB error: {0}")]
    Archive(#[from] m2_archive::Error),

    /// Underlying media surface / texture descriptor error.
    #[error("media error: {0}")]
    Media(#[from] m2_media::Error),

    /// Structural or schema violation inside a motion PSB document.
    #[error("invalid motion PSB: {0}")]
    InvalidMotion(&'static str),

    /// Requested character/object name does not exist in the motion document.
    #[error("unknown character/object `{0}`")]
    UnknownChara(String),

    /// Requested motion name does not exist under the selected character/object.
    #[error("unknown motion `{motion}` for character `{chara}`")]
    UnknownMotion {
        /// Character/object name.
        chara: String,
        /// Motion name.
        motion: String,
    },
}
