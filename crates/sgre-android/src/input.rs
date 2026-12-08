//! Portable touch, Android Back button, and gamepad/keyboard input mapper to M2LIB [`FrameInput`].
//!
//! Coordinate conversion maps physical screen coordinates into the `1920x1080` virtual screen
//! using [`m2_render::window_to_virtual`] so taps land accurately on letterboxed/pillarboxed
//! phone screens.
//!
//! Gesture rules:
//! - Single-finger tap: positions virtual cursor `(1920x1080)` and pulses left mouse click +
//!   `key::A` + `key::TOUCH`, allowing direct clicks on `NEW GAME`, `QUICK SAVE`, `SYSTEM`,
//!   `AUTO`, `SKIP`, `PHONE` and dialogue advance.
//! - Single-finger drag: smoothly moves the virtual cursor for hover/highlight without triggering
//!   a click on release.
//! - Two-finger tap or Android Back button: pulses `key::B` (cancel / back / system menu).

use std::collections::VecDeque;

use m2_host::{FrameInput, key};
use m2_render::window_to_virtual;

/// Maximum virtual-pixel travel from touch-down to touch-up still considered a tap.
const TAP_SLOP_VIRTUAL_PX: f32 = 28.0;

/// Portable touch phase mirroring `winit::event::TouchPhase` so input logic stays testable on PC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchPhase {
    Started,
    Moved,
    Ended,
    Cancelled,
}

#[derive(Debug, Clone, Copy)]
struct ActivePointer {
    id: u64,
    start_x: f32,
    start_y: f32,
    cur_x: f32,
    cur_y: f32,
}

/// One-frame queued synthetic pulse (tap click or back button).
#[derive(Debug, Clone, Copy, Default)]
struct QueuedPulse {
    keys: u32,
    mouse_buttons: u32,
    pos: Option<(f32, f32)>,
}

/// Stateful Android touch + Back + hardware key mapper producing per-frame [`FrameInput`].
#[derive(Debug, Default)]
pub struct TouchInputState {
    held_keys: u32,
    mouse_x: f32,
    mouse_y: f32,
    held_mouse_buttons: u32,
    // Small fixed-size active finger list (typically 0..=2 pointers; avoids HashMap overhead).
    pointers: Vec<ActivePointer>,
    gesture_two_finger: bool,
    gesture_dragged: bool,
    gesture_had_hover_frame: bool,
    pulses: VecDeque<QueuedPulse>,
}

impl TouchInputState {
    /// Creates a fresh [`TouchInputState`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Handles a touch event in physical surface pixels.
    pub fn on_touch(
        &mut self,
        id: u64,
        phase: TouchPhase,
        px: f32,
        py: f32,
        surface_w: u32,
        surface_h: u32,
    ) {
        let (vx, vy) = window_to_virtual(px, py, surface_w, surface_h);
        match phase {
            TouchPhase::Started => {
                if self.pointers.is_empty() {
                    self.gesture_two_finger = false;
                    self.gesture_dragged = false;
                    self.gesture_had_hover_frame = false;
                    self.mouse_x = vx;
                    self.mouse_y = vy;
                } else {
                    self.gesture_two_finger = true;
                }
                if let Some(p) = self.pointers.iter_mut().find(|p| p.id == id) {
                    p.cur_x = vx;
                    p.cur_y = vy;
                } else {
                    self.pointers.push(ActivePointer {
                        id,
                        start_x: vx,
                        start_y: vy,
                        cur_x: vx,
                        cur_y: vy,
                    });
                }
            }
            TouchPhase::Moved => {
                if let Some(p) = self.pointers.iter_mut().find(|p| p.id == id) {
                    p.cur_x = vx;
                    p.cur_y = vy;
                    let dx = vx - p.start_x;
                    let dy = vy - p.start_y;
                    if dx.hypot(dy) > TAP_SLOP_VIRTUAL_PX {
                        self.gesture_dragged = true;
                    }
                }
                if self.pointers.first().is_some_and(|p| p.id == id) {
                    self.mouse_x = vx;
                    self.mouse_y = vy;
                }
            }
            TouchPhase::Ended => {
                let ended_pos = self
                    .pointers
                    .iter()
                    .find(|p| p.id == id)
                    .map_or((vx, vy), |p| {
                        let dx = vx - p.start_x;
                        let dy = vy - p.start_y;
                        if dx.hypot(dy) > TAP_SLOP_VIRTUAL_PX {
                            self.gesture_dragged = true;
                        }
                        (vx, vy)
                    });
                self.pointers.retain(|p| p.id != id);

                // Commit gesture once the last finger lifts.
                if self.pointers.is_empty() {
                    if self.gesture_two_finger {
                        self.pulse_back();
                    } else if !self.gesture_dragged {
                        self.mouse_x = ended_pos.0;
                        self.mouse_y = ended_pos.1;
                        // If touch started and ended within the same tick, emit one hover frame
                        // first so M2LIB UI hit-testing focuses the tapped button before clicking.
                        if !self.gesture_had_hover_frame {
                            self.pulses.push_back(QueuedPulse {
                                keys: 0,
                                mouse_buttons: 0,
                                pos: Some(ended_pos),
                            });
                        }
                        self.pulses.push_back(QueuedPulse {
                            keys: key::A | key::TOUCH,
                            mouse_buttons: 1u32 << 0,
                            pos: Some(ended_pos),
                        });
                    }
                    self.gesture_two_finger = false;
                    self.gesture_dragged = false;
                    self.gesture_had_hover_frame = false;
                }
            }
            TouchPhase::Cancelled => {
                self.pointers.retain(|p| p.id != id);
                if self.pointers.is_empty() {
                    self.gesture_two_finger = false;
                    self.gesture_dragged = false;
                    self.gesture_had_hover_frame = false;
                }
            }
        }
    }

    /// Triggers an Android Back button / edge-swipe Back pulse (`key::B` + right-click).
    pub fn on_android_back(&mut self) {
        self.pulse_back();
    }

    /// Sets or clears a digital M2LIB key bit from an external keyboard or gamepad.
    pub fn set_key_bit(&mut self, bit: u32, pressed: bool) {
        if bit == 0 {
            return;
        }
        if pressed {
            self.held_keys |= bit;
        } else {
            self.held_keys &= !bit;
        }
    }

    /// Updates cursor from an external mouse / trackpad in physical surface pixels.
    pub fn on_cursor_moved(&mut self, px: f32, py: f32, surface_w: u32, surface_h: u32) {
        let (vx, vy) = window_to_virtual(px, py, surface_w, surface_h);
        self.mouse_x = vx;
        self.mouse_y = vy;
    }

    /// Updates a mouse button bit (`0` = left, `1` = right, `2` = middle).
    pub fn set_mouse_button(&mut self, button_index: u32, pressed: bool) {
        let bit = 1u32 << button_index;
        if pressed {
            self.held_mouse_buttons |= bit;
        } else {
            self.held_mouse_buttons &= !bit;
        }
    }

    /// Clears held keys, touches, and queued pulses on Android `Suspended` / focus loss.
    pub fn clear_held(&mut self) {
        self.held_keys = 0;
        self.held_mouse_buttons = 0;
        self.pointers.clear();
        self.gesture_two_finger = false;
        self.gesture_dragged = false;
        self.gesture_had_hover_frame = false;
        self.pulses.clear();
    }

    /// Snapshots [`FrameInput`] for the next 60 Hz `Host::step`.
    pub fn take_frame_input(&mut self) -> FrameInput {
        if !self.pointers.is_empty() {
            self.gesture_had_hover_frame = true;
        }
        let pulse = self.pulses.pop_front().unwrap_or_default();
        if let Some((px, py)) = pulse.pos {
            self.mouse_x = px;
            self.mouse_y = py;
        }
        let touch = self
            .pointers
            .first()
            .map(|p| (p.cur_x, p.cur_y))
            .or(pulse.pos);

        FrameInput {
            keys: self.held_keys | pulse.keys,
            stick_x: 0.0,
            stick_y: 0.0,
            rstick_x: 0.0,
            rstick_y: 0.0,
            mouse_x: self.mouse_x,
            mouse_y: self.mouse_y,
            mouse_buttons: self.held_mouse_buttons | pulse.mouse_buttons,
            mouse_wheel: 0.0,
            touch,
        }
    }

    fn pulse_back(&mut self) {
        self.pulses.push_back(QueuedPulse {
            keys: key::B,
            mouse_buttons: 1u32 << 1,
            pos: None,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_finger_tap_positions_cursor_and_clicks_then_releases() {
        let mut input = TouchInputState::new();
        // Ultrawide phone 2400x1080 -> 16:9 viewport is 1920x1080 centered at x=240.
        // Center of screen is physical (1200, 540) -> virtual (960, 540).
        input.on_touch(1, TouchPhase::Started, 1200.0, 540.0, 2400, 1080);
        let f1 = input.take_frame_input();
        assert!((f1.mouse_x - 960.0).abs() < 1e-2);
        assert!((f1.mouse_y - 540.0).abs() < 1e-2);
        assert_eq!(f1.mouse_buttons, 0);
        assert_eq!(f1.keys, 0);

        input.on_touch(1, TouchPhase::Ended, 1202.0, 541.0, 2400, 1080);
        let f2 = input.take_frame_input();
        assert_eq!(f2.mouse_buttons, 1);
        assert_eq!(f2.keys, key::A | key::TOUCH);

        let f3 = input.take_frame_input();
        assert_eq!(f3.mouse_buttons, 0);
        assert_eq!(f3.keys, 0);
    }

    #[test]
    fn same_frame_tap_emits_hover_then_click() {
        let mut input = TouchInputState::new();
        input.on_touch(1, TouchPhase::Started, 960.0, 540.0, 1920, 1080);
        input.on_touch(1, TouchPhase::Ended, 960.0, 540.0, 1920, 1080);

        let f1 = input.take_frame_input();
        assert_eq!(f1.mouse_buttons, 0);
        assert!((f1.mouse_x - 960.0).abs() < 1e-2);

        let f2 = input.take_frame_input();
        assert_eq!(f2.mouse_buttons, 1);
        assert_eq!(f2.keys, key::A | key::TOUCH);
    }

    #[test]
    fn single_finger_drag_moves_cursor_without_clicking() {
        let mut input = TouchInputState::new();
        input.on_touch(1, TouchPhase::Started, 200.0, 200.0, 1920, 1080);
        let _ = input.take_frame_input();
        input.on_touch(1, TouchPhase::Moved, 500.0, 400.0, 1920, 1080);
        let f_move = input.take_frame_input();
        assert!((f_move.mouse_x - 500.0).abs() < 1e-2);
        assert!((f_move.mouse_y - 400.0).abs() < 1e-2);
        assert_eq!(f_move.mouse_buttons, 0);

        input.on_touch(1, TouchPhase::Ended, 500.0, 400.0, 1920, 1080);
        let f_end = input.take_frame_input();
        assert_eq!(f_end.mouse_buttons, 0);
        assert_eq!(f_end.keys, 0);
    }

    #[test]
    fn two_finger_tap_and_android_back_pulse_key_b() {
        let mut input = TouchInputState::new();
        input.on_touch(1, TouchPhase::Started, 400.0, 400.0, 1920, 1080);
        input.on_touch(2, TouchPhase::Started, 700.0, 400.0, 1920, 1080);
        let _ = input.take_frame_input();
        input.on_touch(2, TouchPhase::Ended, 700.0, 400.0, 1920, 1080);
        input.on_touch(1, TouchPhase::Ended, 400.0, 400.0, 1920, 1080);

        let f_back = input.take_frame_input();
        assert_eq!(f_back.keys, key::B);
        assert_eq!(f_back.mouse_buttons, 1 << 1);

        let f_next = input.take_frame_input();
        assert_eq!(f_next.keys, 0);
        assert_eq!(f_next.mouse_buttons, 0);

        input.on_android_back();
        let f_sys = input.take_frame_input();
        assert_eq!(f_sys.keys, key::B);
    }
}
