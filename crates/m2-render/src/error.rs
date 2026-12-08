//! Error types for `m2-render`.

use thiserror::Error;

/// Result alias for `m2-render` operations.
pub type Result<T> = std::result::Result<T, RenderError>;

/// Errors returned by [`crate::Renderer`] initialization, asset upload, or offscreen capture.
#[derive(Debug, Error)]
pub enum RenderError {
    /// Failed to obtain a compatible `wgpu` adapter.
    #[error("no compatible wgpu adapter found")]
    NoAdapter,

    /// Failed to request a `wgpu` logical device and queue.
    #[error("failed to request wgpu device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),

    /// Failed to parse or decode an M2LIB media asset.
    #[error("media decode error: {0}")]
    Media(#[from] m2_media::Error),

    /// Failed to parse a PSB archive structure.
    #[error("PSB error: {0}")]
    Archive(#[from] m2_archive::Error),

    /// Offscreen capture buffer map failed.
    #[error("failed to map GPU readback buffer: {0}")]
    BufferMap(String),

    /// Invalid dimensions supplied for a render target, texture, or video frame.
    #[error("invalid dimensions: {0}")]
    InvalidDimensions(&'static str),
}
