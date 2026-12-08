//! PC keyboard and mouse input mapping to M2LIB `FrameInput` / `key::*` bitmasks.

use m2_host::{FrameInput, key};
use m2_render::window_to_virtual;
use winit::event::{ElementState, MouseButton, MouseScrollDelta};
use winit::keyboard::{KeyCode, ModifiersState};

/// Stateful PC keyboard + mouse tracker producing per-frame [`FrameInput`].
#[derive(Debug, Default)]
pub struct InputState {
    keys: u32,
    mouse_x: f32,
    mouse_y: f32,
    mouse_buttons: u32,
    mouse_wheel: f32,
    modifiers: ModifiersState,
}

impl InputState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_modifiers(&mut self, modifiers: ModifiersState) {
        self.modifiers = modifiers;
    }

    /// Processes a keyboard event. Returns `true` if the user requested a fullscreen toggle
    /// (`F11` or `Alt+Enter`).
    pub fn on_key(&mut self, code: KeyCode, state: ElementState) -> bool {
        let pressed = state == ElementState::Pressed;
        if pressed && (code == KeyCode::F11 || (code == KeyCode::Enter && self.modifiers.alt_key()))
        {
            return true;
        }

        let bit = match code {
            KeyCode::Enter | KeyCode::KeyZ | KeyCode::Space => key::A,
            KeyCode::Escape | KeyCode::KeyX | KeyCode::Backspace => key::B,
            KeyCode::ArrowUp | KeyCode::KeyW => key::UP,
            KeyCode::ArrowDown | KeyCode::KeyS => key::DOWN,
            KeyCode::ArrowLeft | KeyCode::KeyA => key::LEFT,
            KeyCode::ArrowRight | KeyCode::KeyD => key::RIGHT,
            KeyCode::Tab | KeyCode::ControlRight => key::R,
            KeyCode::KeyB | KeyCode::PageUp => key::L,
            KeyCode::KeyM | KeyCode::KeyI => key::START,
            KeyCode::KeyC => key::Y,
            _ => 0,
        };

        if bit != 0 {
            if pressed {
                self.keys |= bit;
            } else {
                self.keys &= !bit;
            }
        }
        false
    }

    /// Updates cursor position from physical window coordinates to virtual `1920x1080` pixels.
    pub fn on_cursor_moved(&mut self, px: f32, py: f32, surface_w: u32, surface_h: u32) {
        let (vx, vy) = window_to_virtual(px, py, surface_w, surface_h);
        self.mouse_x = vx;
        self.mouse_y = vy;
    }

    pub fn on_mouse_button(&mut self, button: MouseButton, state: ElementState) {
        let bit = match button {
            MouseButton::Left => 1u32 << 0,
            MouseButton::Right => 1u32 << 1,
            MouseButton::Middle => 1u32 << 2,
            _ => 0,
        };
        if bit != 0 {
            if state == ElementState::Pressed {
                self.mouse_buttons |= bit;
            } else {
                self.mouse_buttons &= !bit;
            }
        }
    }

    pub fn on_mouse_wheel(&mut self, delta: MouseScrollDelta) {
        match delta {
            MouseScrollDelta::LineDelta(_, y) => self.mouse_wheel += y,
            MouseScrollDelta::PixelDelta(pos) => self.mouse_wheel += (pos.y as f32) / 60.0,
        }
    }

    /// Clears held keys on window focus loss so inputs never stick.
    pub fn clear_held(&mut self) {
        self.keys = 0;
        self.mouse_buttons = 0;
        self.mouse_wheel = 0.0;
    }

    /// Snapshots [`FrameInput`] for the next `Host::step` and resets one-shot wheel delta.
    pub fn take_frame_input(&mut self) -> FrameInput {
        let wheel = self.mouse_wheel;
        self.mouse_wheel = 0.0;
        FrameInput {
            keys: self.keys,
            stick_x: 0.0,
            stick_y: 0.0,
            rstick_x: 0.0,
            rstick_y: 0.0,
            mouse_x: self.mouse_x,
            mouse_y: self.mouse_y,
            mouse_buttons: self.mouse_buttons,
            mouse_wheel: wheel,
            touch: None,
        }
    }
}
