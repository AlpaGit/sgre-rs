//! Aspect-ratio-preserving 16:9 viewport math and window-to-virtual coordinate conversion.

/// Default M2LIB virtual screen width (`1920`).
pub const VIRTUAL_WIDTH: f32 = 1920.0;
/// Default M2LIB virtual screen height (`1080`).
pub const VIRTUAL_HEIGHT: f32 = 1080.0;

/// Active letterboxed/pillarboxed viewport rectangle in physical surface pixels.
///
/// `Copy` because it consists of four `f32` scalars.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct ViewportRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl ViewportRect {
    /// Computes the largest centered rectangle inside `(surface_w, surface_h)` matching the
    /// aspect ratio of `(virtual_w, virtual_h)`.
    pub fn fit_aspect(surface_w: u32, surface_h: u32, virtual_w: f32, virtual_h: f32) -> Self {
        let sw = surface_w.max(1) as f32;
        let sh = surface_h.max(1) as f32;
        let vw = virtual_w.max(1.0);
        let vh = virtual_h.max(1.0);
        let target_aspect = vw / vh;
        let surface_aspect = sw / sh;

        if surface_aspect > target_aspect {
            // Pillarbox: full height, centered horizontally.
            let h = sh;
            let w = (h * target_aspect).min(sw);
            let x = (sw - w) * 0.5;
            Self {
                x,
                y: 0.0,
                width: w,
                height: h,
            }
        } else {
            // Letterbox: full width, centered vertically.
            let w = sw;
            let h = (w / target_aspect).min(sh);
            let y = (sh - h) * 0.5;
            Self {
                x: 0.0,
                y,
                width: w,
                height: h,
            }
        }
    }

    /// Maps a virtual-space scissor rectangle `[left, top, width, height]` into clamped integer
    /// surface pixel coordinates `[x, y, w, h]` intersected with this viewport.
    ///
    /// Returns `None` if the clipped rectangle is empty.
    pub fn virtual_scissor_to_surface(
        self,
        clip: [f32; 4],
        surface_w: u32,
        surface_h: u32,
        virtual_w: f32,
        virtual_h: f32,
    ) -> Option<[u32; 4]> {
        let sx = self.width / virtual_w.max(1.0);
        let sy = self.height / virtual_h.max(1.0);

        let vp_x0 = self.x.floor().max(0.0);
        let vp_y0 = self.y.floor().max(0.0);
        let vp_x1 = (self.x + self.width).ceil().min(surface_w as f32);
        let vp_y1 = (self.y + self.height).ceil().min(surface_h as f32);

        let x0 = (self.x + clip[0] * sx).floor().clamp(vp_x0, vp_x1);
        let y0 = (self.y + clip[1] * sy).floor().clamp(vp_y0, vp_y1);
        let x1 = (self.x + (clip[0] + clip[2]) * sx)
            .ceil()
            .clamp(vp_x0, vp_x1);
        let y1 = (self.y + (clip[1] + clip[3]) * sy)
            .ceil()
            .clamp(vp_y0, vp_y1);

        let w = (x1 - x0) as u32;
        let h = (y1 - y0) as u32;
        if w == 0 || h == 0 {
            None
        } else {
            Some([x0 as u32, y0 as u32, w, h])
        }
    }

    /// Returns the full viewport clamped to integer surface pixels `[x, y, w, h]`.
    pub fn as_surface_scissor(self, surface_w: u32, surface_h: u32) -> [u32; 4] {
        let x0 = self.x.floor().clamp(0.0, surface_w as f32) as u32;
        let y0 = self.y.floor().clamp(0.0, surface_h as f32) as u32;
        let x1 = (self.x + self.width)
            .ceil()
            .clamp(x0 as f32, surface_w as f32) as u32;
        let y1 = (self.y + self.height)
            .ceil()
            .clamp(y0 as f32, surface_h as f32) as u32;
        [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)]
    }
}

/// Converts a physical window/touch coordinate `(x, y)` on a `surface_w x surface_h` surface
/// into virtual `1920x1080` M2LIB screen coordinates.
pub fn window_to_virtual(x: f32, y: f32, surface_w: u32, surface_h: u32) -> (f32, f32) {
    window_to_virtual_size(x, y, surface_w, surface_h, VIRTUAL_WIDTH, VIRTUAL_HEIGHT)
}

/// Converts a physical window/touch coordinate `(x, y)` into virtual `(virtual_w, virtual_h)`
/// coordinates accounting for aspect-ratio letterbox/pillarbox margins.
pub fn window_to_virtual_size(
    x: f32,
    y: f32,
    surface_w: u32,
    surface_h: u32,
    virtual_w: f32,
    virtual_h: f32,
) -> (f32, f32) {
    let vp = ViewportRect::fit_aspect(surface_w, surface_h, virtual_w, virtual_h);
    let vx = (x - vp.x) * (virtual_w / vp.width.max(1.0));
    let vy = (y - vp.y) * (virtual_h / vp.height.max(1.0));
    (vx, vy)
}
