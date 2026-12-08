//! Portable pure-Rust `wgpu` 2D compositor, E-mote mesh renderer, bitmap/vector text engine,
//! and YUV420p video renderer for M2LIB visual novels (`m2-render`).
//!
//! Compiles cleanly on desktop PC (`x86_64-pc-windows-msvc`), WebAssembly
//! (`wasm32-unknown-unknown`), and Android (`aarch64-linux-android`) with zero `winit`, `cpal`,
//! or C dependencies.

#![forbid(unsafe_code)]

pub mod compositor;
pub mod error;
pub mod pipeline;
pub mod text;
pub mod texture;
pub mod viewport;

pub use crate::compositor::{FrameStats, Renderer, RendererConfig};
pub use crate::error::{RenderError, Result};
pub use crate::pipeline::{STENCIL_FORMAT, TextureSwizzle};
pub use crate::texture::DEFAULT_VRAM_BUDGET_BYTES;
pub use crate::viewport::{
    VIRTUAL_HEIGHT, VIRTUAL_WIDTH, ViewportRect, window_to_virtual, window_to_virtual_size,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewport_letterbox_pillarbox_and_mouse_roundtrip() {
        // 16:9 exact match (1920x1080)
        let vp_1080 = ViewportRect::fit_aspect(1920, 1080, 1920.0, 1080.0);
        assert_eq!(vp_1080.x, 0.0);
        assert_eq!(vp_1080.y, 0.0);
        assert!((vp_1080.width - 1920.0).abs() < 1e-3);
        assert!((vp_1080.height - 1080.0).abs() < 1e-3);

        // Ultrawide 2560x1080 -> pillarbox (320px black bars left & right)
        let vp_ultra = ViewportRect::fit_aspect(2560, 1080, 1920.0, 1080.0);
        assert!((vp_ultra.x - 320.0).abs() < 1e-3);
        assert_eq!(vp_ultra.y, 0.0);
        assert!((vp_ultra.width - 1920.0).abs() < 1e-3);
        assert!((vp_ultra.height - 1080.0).abs() < 1e-3);
        let (vx, vy) = window_to_virtual(320.0 + 960.0, 540.0, 2560, 1080);
        assert!((vx - 960.0).abs() < 1e-3);
        assert!((vy - 540.0).abs() < 1e-3);

        // 4:3 (1600x1200) -> letterbox (150px black bars top & bottom)
        let vp_43 = ViewportRect::fit_aspect(1600, 1200, 1920.0, 1080.0);
        assert_eq!(vp_43.x, 0.0);
        assert!((vp_43.y - 150.0).abs() < 1e-3);
        assert!((vp_43.width - 1600.0).abs() < 1e-3);
        assert!((vp_43.height - 900.0).abs() < 1e-3);
        let (vx2, vy2) = window_to_virtual(800.0, 600.0, 1600, 1200);
        assert!((vx2 - 960.0).abs() < 1e-3);
        assert!((vy2 - 540.0).abs() < 1e-3);
    }

    #[test]
    fn scissor_clamps_to_viewport_bounds() {
        let vp = ViewportRect::fit_aspect(2560, 1080, 1920.0, 1080.0);
        // Clip extending outside left edge clamps to pillarbox start x=320.
        let sc = vp
            .virtual_scissor_to_surface([-100.0, 100.0, 300.0, 200.0], 2560, 1080, 1920.0, 1080.0)
            .expect("non-empty scissor");
        assert_eq!(sc, [320, 100, 200, 200]);

        // Completely off-screen clip returns None.
        assert!(
            vp.virtual_scissor_to_surface([-500.0, 0.0, 100.0, 100.0], 2560, 1080, 1920.0, 1080.0)
                .is_none()
        );
    }
}
