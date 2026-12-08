//! Time-based M2LIB tween animation engine (`animateOffset`, `animateOpacity`, `animateCoord`,
//! `animateZoom`, `animateScale`, `animateAngleDeg`, `animateColor`, `animateVariable`,
//! `stopAnime`, `getAnimating`).
//!
//! Verified against `sgre_steam.exe`:
//! - `LayerBase::animateOffset` (`0x140231410` -> `0x14022e2f0` -> `0x1404f5fc0`):
//!   duration is specified in 60 Hz ticks (scaled to ms internally when variable-frame is enabled),
//!   with an optional acceleration/easing integer (`0` = linear, `> 0` = ease-in, `< 0` = ease-out).
//! - `Motion::animateVariable` (`0x1402799f0` -> `0x1402734d0`) and `Motion::getAnimating`
//!   (`0x140281c90`).
//!
//! All active tweens live in a single flat [`Vec<ActiveTween>`] updated in-place every frame with
//! zero per-frame heap allocations.

use crate::scene::{LayerNode, MotionNode, MovieNode, SoundState, TextNode};

/// Identifies which property of which scene or audio object a tween animates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TweenTarget {
    LayerOffset(u64),
    LayerCoord(u64),
    LayerCenter(u64),
    LayerScale(u64),
    LayerAngleDeg(u64),
    LayerOpacity(u64),
    LayerColor(u64),
    MotionCoord(u64),
    MotionPosition(u64),
    MotionZoom(u64),
    MotionSlant(u64),
    MotionAngleDeg(u64),
    MotionOpacity(u64),
    MotionColorFilter(u64),
    MotionColorWeight(u64),
    MotionEmissiveColor(u64),
    MotionVariable { id: u64, key: String },
    TextOpacity(u64),
    MovieOpacity(u64),
    SoundVoiceVolume(i32),
    SoundVoicePitch(i32),
    SoundVoicePan(i32),
    SoundGroupVolume(i32),
    SoundArchiveVolume(String),
    SoundMasterVolume,
}

impl TweenTarget {
    /// Returns the scene object ID associated with this tween target, if any.
    #[inline]
    pub fn object_id(&self) -> Option<u64> {
        match *self {
            Self::LayerOffset(id)
            | Self::LayerCoord(id)
            | Self::LayerCenter(id)
            | Self::LayerScale(id)
            | Self::LayerAngleDeg(id)
            | Self::LayerOpacity(id)
            | Self::LayerColor(id)
            | Self::MotionCoord(id)
            | Self::MotionPosition(id)
            | Self::MotionZoom(id)
            | Self::MotionSlant(id)
            | Self::MotionAngleDeg(id)
            | Self::MotionOpacity(id)
            | Self::MotionColorFilter(id)
            | Self::MotionColorWeight(id)
            | Self::MotionEmissiveColor(id)
            | Self::MotionVariable { id, .. }
            | Self::TextOpacity(id)
            | Self::MovieOpacity(id) => Some(id),
            Self::SoundVoiceVolume(_)
            | Self::SoundVoicePitch(_)
            | Self::SoundVoicePan(_)
            | Self::SoundGroupVolume(_)
            | Self::SoundArchiveVolume(_)
            | Self::SoundMasterVolume => None,
        }
    }
}

/// Interpolated scalar, vector, or ARGB color payload for an [`ActiveTween`].
///
/// `Copy` because all variants hold at most four `f32` or one `u32`.
#[derive(Debug, Copy, Clone)]
pub enum TweenValue {
    F1(f32),
    F2([f32; 2]),
    F3([f32; 3]),
    Color(u32),
}

impl TweenValue {
    #[inline]
    fn lerp(self, other: Self, t: f32) -> Self {
        match (self, other) {
            (Self::F1(a), Self::F1(b)) => Self::F1(a + (b - a) * t),
            (Self::F2(a), Self::F2(b)) => {
                Self::F2([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t])
            }
            (Self::F3(a), Self::F3(b)) => Self::F3([
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]),
            (Self::Color(a), Self::Color(b)) => Self::Color(lerp_argb(a, b, t)),
            _ => other,
        }
    }
}

/// A single active tween animation tracked by [`TweenManager`].
#[derive(Debug, Clone)]
pub struct ActiveTween {
    pub target: TweenTarget,
    pub start: TweenValue,
    pub end: TweenValue,
    pub elapsed_ticks: f32,
    pub duration_ticks: f32,
    pub delay_ticks: f32,
    /// M2LIB acceleration/easing parameter (`0` = linear, `> 0` = ease-in, `< 0` = ease-out).
    pub accel: i32,
}

/// Evaluates M2LIB easing curve for normalized progress `u in [0.0, 1.0]` (`0x1404f5fc0`).
#[inline]
pub fn evaluate_easing(u: f32, accel: i32) -> f32 {
    let t = u.clamp(0.0, 1.0);
    if accel == 0 {
        t
    } else if accel > 0 {
        // Ease-in: slower start, accelerates toward target.
        let p = 1.0 + (accel.min(8) as f32);
        t.powf(p)
    } else {
        // Ease-out: faster start, decelerates toward target.
        let p = 1.0 + ((-accel).min(8) as f32);
        1.0 - (1.0 - t).powf(p)
    }
}

/// Linearly interpolates two packed `0xAA_RR_GG_BB` colors per channel.
#[inline]
fn lerp_argb(a: u32, b: u32, t: f32) -> u32 {
    let ch = |shift: u32| -> u32 {
        let ca = ((a >> shift) & 0xFF) as f32;
        let cb = ((b >> shift) & 0xFF) as f32;
        (ca + (cb - ca) * t).round().clamp(0.0, 255.0) as u32
    };
    (ch(24) << 24) | (ch(16) << 16) | (ch(8) << 8) | ch(0)
}

/// Manages all active property tweens with zero per-frame allocations in steady state.
#[derive(Debug, Default)]
pub struct TweenManager {
    active: Vec<ActiveTween>,
}

impl TweenManager {
    /// Creates an empty [`TweenManager`].
    pub fn new() -> Self {
        Self { active: Vec::new() }
    }

    /// Returns the number of currently active tweens.
    #[inline]
    pub fn len(&self) -> usize {
        self.active.len()
    }

    /// Returns `true` if no tweens are currently running.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Schedules or replaces a tween targeting `target`.
    ///
    /// If an existing tween already animates the same `target`, it is replaced in-place (matching
    /// M2LIB overwrite semantics and avoiding duplicate tweens).
    pub fn push_or_replace(
        &mut self,
        target: TweenTarget,
        start: TweenValue,
        end: TweenValue,
        duration_ticks: f32,
        delay_ticks: f32,
        accel: i32,
    ) {
        let entry = ActiveTween {
            target,
            start,
            end,
            elapsed_ticks: 0.0,
            duration_ticks: duration_ticks.max(0.0),
            delay_ticks: delay_ticks.max(0.0),
            accel,
        };
        if let Some(existing) = self.active.iter_mut().find(|t| t.target == entry.target) {
            *existing = entry;
        } else {
            self.active.push(entry);
        }
    }

    /// Cancels all active tweens belonging to scene object `object_id` (`stopAnime`).
    pub fn stop_object(&mut self, object_id: u64) {
        self.active
            .retain(|t| t.target.object_id() != Some(object_id));
    }

    /// Returns `true` if any active tween currently animates scene object `object_id`
    /// (`getAnimating` / `isAnimating`).
    #[inline]
    pub fn is_object_animating(&self, object_id: u64) -> bool {
        self.active
            .iter()
            .any(|t| t.target.object_id() == Some(object_id))
    }

    /// Advances all active tweens by `dt_ticks` (in 60 Hz frame units), mutating the target
    /// scene/audio nodes in-place and removing completed tweens without allocating.
    pub fn advance(
        &mut self,
        dt_ticks: f32,
        layers: &mut std::collections::BTreeMap<u64, LayerNode>,
        motions: &mut std::collections::BTreeMap<u64, MotionNode>,
        text_nodes: &mut std::collections::BTreeMap<u64, TextNode>,
        movies: &mut std::collections::BTreeMap<u64, MovieNode>,
        sound: &mut SoundState,
    ) {
        let mut idx = 0usize;
        while idx < self.active.len() {
            let tw = &mut self.active[idx];
            tw.elapsed_ticks += dt_ticks;

            if tw.elapsed_ticks < tw.delay_ticks {
                idx += 1;
                continue;
            }

            let active_elapsed = tw.elapsed_ticks - tw.delay_ticks;
            let (val, finished) =
                if tw.duration_ticks <= f32::EPSILON || active_elapsed >= tw.duration_ticks {
                    (tw.end, true)
                } else {
                    let u = (active_elapsed / tw.duration_ticks).clamp(0.0, 1.0);
                    let eased = evaluate_easing(u, tw.accel);
                    (tw.start.lerp(tw.end, eased), false)
                };

            apply_tween_value(&tw.target, val, layers, motions, text_nodes, movies, sound);

            if finished {
                self.active.swap_remove(idx);
            } else {
                idx += 1;
            }
        }
    }
}

/// Applies an interpolated [`TweenValue`] directly to its target node in the [`SceneGraph`].
pub fn apply_tween_value(
    target: &TweenTarget,
    value: TweenValue,
    layers: &mut std::collections::BTreeMap<u64, LayerNode>,
    motions: &mut std::collections::BTreeMap<u64, MotionNode>,
    text_nodes: &mut std::collections::BTreeMap<u64, TextNode>,
    movies: &mut std::collections::BTreeMap<u64, MovieNode>,
    sound: &mut SoundState,
) {
    match (target, value) {
        (TweenTarget::LayerOffset(id), TweenValue::F2([x, y])) => {
            if let Some(node) = layers.get_mut(id) {
                node.offset_x = x;
                node.offset_y = y;
                node.x = x;
                node.y = y;
            }
        }
        (TweenTarget::LayerCoord(id), TweenValue::F2([x, y])) => {
            if let Some(node) = layers.get_mut(id) {
                node.x = x;
                node.y = y;
                node.offset_x = x;
                node.offset_y = y;
            }
        }
        (TweenTarget::LayerCenter(id), TweenValue::F2([cx, cy])) => {
            if let Some(node) = layers.get_mut(id) {
                node.origin_x = cx;
                node.origin_y = cy;
            }
        }
        (TweenTarget::LayerScale(id), TweenValue::F2([sx, sy])) => {
            if let Some(node) = layers.get_mut(id) {
                node.scale_x = sx;
                node.scale_y = sy;
            }
        }
        (TweenTarget::LayerAngleDeg(id), TweenValue::F1(deg)) => {
            if let Some(node) = layers.get_mut(id) {
                node.angle_deg = deg;
            }
        }
        (TweenTarget::LayerOpacity(id), TweenValue::F1(opa)) => {
            if let Some(node) = layers.get_mut(id) {
                node.opacity = opa;
            }
        }
        (TweenTarget::LayerColor(id), TweenValue::Color(c)) => {
            if let Some(node) = layers.get_mut(id) {
                node.color = c;
                if node.fill_color.is_some() {
                    node.fill_color = Some(c);
                }
            }
        }
        (TweenTarget::MotionCoord(id), TweenValue::F2([x, y])) => {
            if let Some(m) = motions.get_mut(id) {
                m.x = x;
                m.y = y;
                m.eval_rev = m.eval_rev.wrapping_add(1);
            }
        }
        (TweenTarget::MotionPosition(id), TweenValue::F3([x, y, z])) => {
            if let Some(m) = motions.get_mut(id) {
                m.x = x;
                m.y = y;
                m.z = z;
                m.eval_rev = m.eval_rev.wrapping_add(1);
            }
        }
        (TweenTarget::MotionZoom(id), TweenValue::F2([zx, zy])) => {
            if let Some(m) = motions.get_mut(id) {
                m.zoom_x = zx;
                m.zoom_y = zy;
                m.eval_rev = m.eval_rev.wrapping_add(1);
            }
        }
        (TweenTarget::MotionSlant(id), TweenValue::F2([sx, sy])) => {
            if let Some(m) = motions.get_mut(id) {
                m.slant_x = sx;
                m.slant_y = sy;
                m.eval_rev = m.eval_rev.wrapping_add(1);
            }
        }
        (TweenTarget::MotionAngleDeg(id), TweenValue::F1(deg)) => {
            if let Some(m) = motions.get_mut(id) {
                m.angle_deg = deg;
                m.eval_rev = m.eval_rev.wrapping_add(1);
            }
        }
        (TweenTarget::MotionOpacity(id), TweenValue::F1(opa)) => {
            if let Some(m) = motions.get_mut(id) {
                m.opacity = opa;
                m.eval_rev = m.eval_rev.wrapping_add(1);
            }
        }
        (TweenTarget::MotionColorFilter(id), TweenValue::Color(c)) => {
            if let Some(m) = motions.get_mut(id) {
                m.color_filter = c;
            }
        }
        (TweenTarget::MotionColorWeight(id), TweenValue::F1(w)) => {
            if let Some(m) = motions.get_mut(id) {
                m.color_weight = w;
            }
        }
        (TweenTarget::MotionEmissiveColor(id), TweenValue::Color(c)) => {
            if let Some(m) = motions.get_mut(id) {
                m.emissive_color = c;
            }
        }
        (TweenTarget::MotionVariable { id, key }, TweenValue::F1(v)) => {
            if let Some(m) = motions.get_mut(id) {
                if let Some(slot) = m.variables.get_mut(key) {
                    *slot = v;
                } else {
                    m.variables.insert(key.clone(), v);
                }
                m.eval_rev = m.eval_rev.wrapping_add(1);
            }
        }
        (TweenTarget::TextOpacity(id), TweenValue::F1(opa)) => {
            if let Some(t) = text_nodes.get_mut(id) {
                t.opacity = opa;
            }
        }
        (TweenTarget::MovieOpacity(id), TweenValue::F1(opa)) => {
            if let Some(mv) = movies.get_mut(id) {
                mv.opacity = opa;
            }
        }
        (TweenTarget::SoundVoiceVolume(h), TweenValue::F1(vol)) => {
            if let Some(v) = sound.voices.get_mut(h) {
                v.volume = vol;
            }
        }
        (TweenTarget::SoundVoicePitch(h), TweenValue::F1(pitch)) => {
            if let Some(v) = sound.voices.get_mut(h) {
                v.pitch = pitch;
            }
        }
        (TweenTarget::SoundVoicePan(h), TweenValue::F1(pan)) => {
            if let Some(v) = sound.voices.get_mut(h) {
                v.pan = pan;
            }
        }
        (TweenTarget::SoundGroupVolume(g), TweenValue::F1(vol)) => {
            sound.group_volumes.insert(*g, vol);
        }
        (TweenTarget::SoundArchiveVolume(name), TweenValue::F1(vol)) => {
            if let Some(slot) = sound.archive_volumes.get_mut(name) {
                *slot = vol;
            } else {
                sound.archive_volumes.insert(name.clone(), vol);
            }
        }
        (TweenTarget::SoundMasterVolume, TweenValue::F1(vol)) => {
            sound.master_volume = vol;
        }
        _ => {}
    }
}
