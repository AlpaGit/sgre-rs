//! Browser keyboard, mouse, Gamepad API, and touch gesture mapping to M2LIB `FrameInput`.

use m2_host::{FrameInput, key};
use m2_render::window_to_virtual;

/// Number of 60 Hz frames a one-shot touch gesture pulse stays asserted so Squirrel edge detection
/// (`keys_pressed()`) reliably observes it.
const TOUCH_PULSE_FRAMES: u8 = 2;

/// Analog stick deadzone for Gamepad API axes.
const GAMEPAD_DEADZONE: f32 = 0.22;

/// Stateful browser input collector producing deterministic 60 Hz [`FrameInput`] snapshots.
#[derive(Debug, Default)]
pub struct WebInputState {
    keyboard_keys: u32,
    gamepad_keys: u32,
    virtual_keys: u32,
    pulse_keys: u32,
    pulse_frames_left: u8,
    stick_x: f32,
    stick_y: f32,
    rstick_x: f32,
    rstick_y: f32,
    mouse_x: f32,
    mouse_y: f32,
    mouse_buttons: u32,
    mouse_wheel: f32,
    touch_point: Option<(f32, f32)>,
    touch_click_frames_left: u8,
}

impl WebInputState {
    /// Creates an empty input state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Maps a DOM `KeyboardEvent.code` string to an M2LIB [`key`] bitmask.
    pub fn map_dom_key_code(code: &str) -> u32 {
        match code {
            "Enter" | "NumpadEnter" | "KeyZ" | "Space" => key::A,
            "Escape" | "KeyX" | "Backspace" => key::B,
            "ArrowUp" | "KeyW" => key::UP,
            "ArrowDown" | "KeyS" => key::DOWN,
            "ArrowLeft" | "KeyA" => key::LEFT,
            "ArrowRight" | "KeyD" => key::RIGHT,
            "Tab" | "ControlRight" => key::R,
            "KeyB" | "PageUp" => key::L,
            "KeyM" | "KeyI" => key::START,
            "KeyC" => key::Y,
            "KeyV" => key::X,
            "ShiftLeft" | "ShiftRight" => key::SELECT,
            _ => 0,
        }
    }

    /// Processes a DOM `keydown` or `keyup` event by `KeyboardEvent.code`.
    pub fn on_key_code(&mut self, code: &str, pressed: bool) {
        let bit = Self::map_dom_key_code(code);
        if bit != 0 {
            if pressed {
                self.keyboard_keys |= bit;
            } else {
                self.keyboard_keys &= !bit;
            }
        }
    }

    /// Updates cursor coordinates from canvas physical pixels to virtual `1920x1080` coordinates.
    pub fn on_mouse_move(&mut self, px: f32, py: f32, surface_w: u32, surface_h: u32) {
        let (vx, vy) = window_to_virtual(px, py, surface_w, surface_h);
        self.mouse_x = vx;
        self.mouse_y = vy;
    }

    /// Updates mouse button state (`0` = left, `1` = middle, `2` = right in DOM `MouseEvent.button`).
    pub fn on_mouse_button(&mut self, dom_button: u32, pressed: bool) {
        let bit = match dom_button {
            0 => 1u32 << 0, // Left
            2 => 1u32 << 1, // Right
            1 => 1u32 << 2, // Middle
            _ => 0,
        };
        if bit != 0 {
            if pressed {
                self.mouse_buttons |= bit;
            } else {
                self.mouse_buttons &= !bit;
            }
        }
    }

    /// Accumulates vertical mouse wheel delta (positive = scroll up, matching `sgre-app`).
    pub fn on_mouse_wheel(&mut self, delta_lines: f32) {
        if delta_lines.is_finite() {
            self.mouse_wheel += delta_lines;
        }
    }

    /// Updates Gamepad API standard-mapping button bitmask and analog sticks.
    ///
    /// Standard W3C Gamepad button indices:
    /// `0` = A/Cross, `1` = B/Circle, `2` = X/Square, `3` = Y/Triangle,
    /// `4` = LB, `5` = RB, `6` = LT, `7` = RT, `8` = Select/Back, `9` = Start,
    /// `10` = L3, `11` = R3, `12` = Up, `13` = Down, `14` = Left, `15` = Right, `16` = Home.
    pub fn on_gamepad_state(&mut self, w3c_buttons: u32, lx: f32, ly: f32, rx: f32, ry: f32) {
        let mut mask = 0u32;
        if (w3c_buttons & (1 << 0)) != 0 {
            mask |= key::A;
        }
        if (w3c_buttons & (1 << 1)) != 0 {
            mask |= key::B;
        }
        if (w3c_buttons & (1 << 2)) != 0 {
            mask |= key::X;
        }
        if (w3c_buttons & (1 << 3)) != 0 {
            mask |= key::Y;
        }
        if (w3c_buttons & (1 << 4)) != 0 {
            mask |= key::L;
        }
        if (w3c_buttons & (1 << 5)) != 0 {
            mask |= key::R;
        }
        if (w3c_buttons & (1 << 6)) != 0 {
            mask |= key::L2;
        }
        if (w3c_buttons & (1 << 7)) != 0 {
            mask |= key::R2;
        }
        if (w3c_buttons & (1 << 8)) != 0 {
            mask |= key::SELECT;
        }
        if (w3c_buttons & (1 << 9)) != 0 {
            mask |= key::START;
        }
        if (w3c_buttons & (1 << 10)) != 0 {
            mask |= key::L3;
        }
        if (w3c_buttons & (1 << 11)) != 0 {
            mask |= key::R3;
        }
        if (w3c_buttons & (1 << 12)) != 0 {
            mask |= key::UP;
        }
        if (w3c_buttons & (1 << 13)) != 0 {
            mask |= key::DOWN;
        }
        if (w3c_buttons & (1 << 14)) != 0 {
            mask |= key::LEFT;
        }
        if (w3c_buttons & (1 << 15)) != 0 {
            mask |= key::RIGHT;
        }
        if (w3c_buttons & (1 << 16)) != 0 {
            mask |= key::HOME;
        }

        self.stick_x = apply_deadzone(lx);
        self.stick_y = apply_deadzone(ly);
        self.rstick_x = apply_deadzone(rx);
        self.rstick_y = apply_deadzone(ry);

        if self.stick_x < -0.5 {
            mask |= key::LEFT;
        } else if self.stick_x > 0.5 {
            mask |= key::RIGHT;
        }
        if self.stick_y < -0.5 {
            mask |= key::UP;
        } else if self.stick_y > 0.5 {
            mask |= key::DOWN;
        }

        self.gamepad_keys = mask;
    }

    /// Records a single-finger touch tap at physical canvas pixels `(px, py)`:
    /// moves virtual pointer there, asserts touch + left click + `key::A` pulse.
    pub fn on_touch_tap(&mut self, px: f32, py: f32, surface_w: u32, surface_h: u32) {
        let (vx, vy) = window_to_virtual(px, py, surface_w, surface_h);
        self.mouse_x = vx;
        self.mouse_y = vy;
        self.touch_point = Some((vx, vy));
        self.touch_click_frames_left = TOUCH_PULSE_FRAMES;
        self.trigger_pulse(key::A | key::TOUCH);
    }

    /// Records a two-finger tap (Cancel / Back / Menu).
    pub fn on_touch_two_finger(&mut self) {
        self.trigger_pulse(key::B);
    }

    /// Records an upward touch swipe (Backlog).
    pub fn on_touch_swipe_up(&mut self) {
        self.trigger_pulse(key::L);
    }

    /// Records a downward touch swipe (System Menu).
    pub fn on_touch_swipe_down(&mut self) {
        self.trigger_pulse(key::START);
    }

    /// Sets or clears an on-screen virtual button bitmask (mobile HUD overlay).
    pub fn set_virtual_button(&mut self, key_mask: u32, pressed: bool) {
        if pressed {
            self.virtual_keys |= key_mask;
        } else {
            self.virtual_keys &= !key_mask;
        }
    }

    /// Clears all held keys/buttons on window blur or visibility loss so inputs never stick.
    pub fn clear_held(&mut self) {
        self.keyboard_keys = 0;
        self.gamepad_keys = 0;
        self.virtual_keys = 0;
        self.pulse_keys = 0;
        self.pulse_frames_left = 0;
        self.stick_x = 0.0;
        self.stick_y = 0.0;
        self.rstick_x = 0.0;
        self.rstick_y = 0.0;
        self.mouse_buttons = 0;
        self.mouse_wheel = 0.0;
        self.touch_point = None;
        self.touch_click_frames_left = 0;
    }

    /// Produces the [`FrameInput`] for the next 60 Hz `Host::step` and advances one-shot pulses.
    pub fn take_frame_input(&mut self) -> FrameInput {
        let keys = self.keyboard_keys | self.gamepad_keys | self.virtual_keys | self.pulse_keys;
        let wheel = self.mouse_wheel;
        self.mouse_wheel = 0.0;

        let mut mouse_buttons = self.mouse_buttons;
        let touch = if self.touch_click_frames_left > 0 {
            mouse_buttons |= 1u32 << 0;
            self.touch_click_frames_left -= 1;
            let pt = self.touch_point;
            if self.touch_click_frames_left == 0 {
                self.touch_point = None;
            }
            pt
        } else {
            None
        };

        if self.pulse_frames_left > 0 {
            self.pulse_frames_left -= 1;
            if self.pulse_frames_left == 0 {
                self.pulse_keys = 0;
            }
        }

        FrameInput {
            keys,
            stick_x: self.stick_x,
            stick_y: self.stick_y,
            rstick_x: self.rstick_x,
            rstick_y: self.rstick_y,
            mouse_x: self.mouse_x,
            mouse_y: self.mouse_y,
            mouse_buttons,
            mouse_wheel: wheel,
            touch,
        }
    }

    fn trigger_pulse(&mut self, bits: u32) {
        self.pulse_keys |= bits;
        self.pulse_frames_left = TOUCH_PULSE_FRAMES;
    }
}

#[inline]
fn apply_deadzone(v: f32) -> f32 {
    if !v.is_finite() || v.abs() < GAMEPAD_DEADZONE {
        0.0
    } else {
        v.clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyboard_mouse_and_clear_held_work() {
        let mut input = WebInputState::new();
        input.on_key_code("Enter", true);
        input.on_key_code("ArrowDown", true);
        input.on_mouse_move(1280.0, 540.0, 2560, 1080); // center of ultrawide -> (960, 540)
        input.on_mouse_button(2, true); // DOM right button -> bit 1
        input.on_mouse_wheel(1.5);

        let f1 = input.take_frame_input();
        assert_eq!(f1.keys, key::A | key::DOWN);
        assert!((f1.mouse_x - 960.0).abs() < 1e-2);
        assert!((f1.mouse_y - 540.0).abs() < 1e-2);
        assert_eq!(f1.mouse_buttons, 1 << 1);
        assert!((f1.mouse_wheel - 1.5).abs() < 1e-5);

        // Wheel resets after one frame; held keys stay pressed.
        let f2 = input.take_frame_input();
        assert_eq!(f2.mouse_wheel, 0.0);
        assert_eq!(f2.keys, key::A | key::DOWN);

        input.clear_held();
        let f3 = input.take_frame_input();
        assert_eq!(f3.keys, 0);
        assert_eq!(f3.mouse_buttons, 0);
    }

    #[test]
    fn gamepad_buttons_and_stick_deadzone_map_correctly() {
        let mut input = WebInputState::new();
        // Button 0 (A) + Button 4 (L) + stick right (0.8) + small Y noise (0.1)
        input.on_gamepad_state((1 << 0) | (1 << 4), 0.8, 0.1, 0.0, -0.9);
        let f = input.take_frame_input();
        assert_eq!(f.keys, key::A | key::L | key::RIGHT);
        assert!((f.stick_x - 0.8).abs() < 1e-5);
        assert_eq!(f.stick_y, 0.0);
        assert!((f.rstick_y + 0.9).abs() < 1e-5);
    }

    #[test]
    fn touch_gestures_pulse_then_release_automatically() {
        let mut input = WebInputState::new();
        input.on_touch_tap(960.0, 540.0, 1920, 1080);
        let f1 = input.take_frame_input();
        assert_ne!(f1.keys & key::A, 0);
        assert_ne!(f1.mouse_buttons & 1, 0);
        assert_eq!(f1.touch, Some((960.0, 540.0)));

        let f2 = input.take_frame_input();
        assert_ne!(f2.keys & key::A, 0);

        let f3 = input.take_frame_input();
        assert_eq!(f3.keys, 0);
        assert_eq!(f3.mouse_buttons, 0);
        assert_eq!(f3.touch, None);

        input.on_touch_two_finger();
        assert_eq!(input.take_frame_input().keys, key::B);
        let _ = input.take_frame_input();
        assert_eq!(input.take_frame_input().keys, 0);

        input.on_touch_swipe_up();
        assert_eq!(input.take_frame_input().keys, key::L);
    }
}
