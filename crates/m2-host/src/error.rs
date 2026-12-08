//! Error types for the portable `m2-host` M2LIB runtime.

use thiserror::Error;

/// Errors returned by [`crate::Host`], [`crate::vfs::Vfs`], and native M2LIB subsystems.
#[derive(Debug, Error)]
pub enum HostError {
    /// Underlying archive decryption, decompression, or PSB parsing failure.
    #[error("archive error: {0}")]
    Archive(#[from] m2_archive::Error),

    /// Squirrel 2.2.4 VM bytecode or runtime error.
    #[error("squirrel vm error: {0}")]
    Vm(#[from] m2_squirrel::VmError),

    /// I/O error from an [`crate::vfs::ArchiveProvider`] or [`crate::backup::SaveStore`].
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),

    /// Requested virtual file was not found in any mounted archive or loose data directory.
    #[error("virtual file not found: {0}")]
    FileNotFound(String),

    /// Expression evaluation error in `eval` / `evalstring`.
    #[error("eval error: {0}")]
    Eval(String),

    /// Invalid host state or malformed structured data.
    #[error("host error: {0}")]
    Other(String),
}

/// Convenience result alias for `m2-host`.
pub type Result<T> = std::result::Result<T, HostError>;
