//! Real-time audio DSP primitives: equal-power panning, cubic Hermite interpolation,
//! click-free linear parameter ramps, and transparent soft limiting.

use std::f32::consts::{FRAC_PI_4, SQRT_2};

/// Minimum allowed sample rate in Hz.
pub const MIN_SAMPLE_RATE: u32 = 8_000;
/// Maximum allowed sample rate in Hz.
pub const MAX_SAMPLE_RATE: u32 = 384_000;
/// Minimum supported playback pitch multiplier.
pub const MIN_PITCH: f32 = 0.25;
/// Maximum supported playback pitch multiplier.
pub const MAX_PITCH: f32 = 4.0;
/// Maximum allowed linear gain per level (allows gentle boost while rejecting extreme values).
pub const MAX_VOLUME: f32 = 4.0;
/// Soft-limiter linear pass-through threshold (`|x| <= SOFT_LIMIT_KNEE` is bit-exact).
pub const SOFT_LIMIT_KNEE: f32 = 0.9;

/// Sanitizes a linear volume parameter into `0.0..=MAX_VOLUME`, turning non-finite values into `0.0`.
#[inline]
pub fn sanitize_volume(volume: f32) -> f32 {
    if !volume.is_finite() {
        return 0.0;
    }
    volume.clamp(0.0, MAX_VOLUME)
}

/// Sanitizes a playback pitch multiplier into `MIN_PITCH..=MAX_PITCH`, defaulting non-finite values to `1.0`.
#[inline]
pub fn sanitize_pitch(pitch: f32) -> f32 {
    if !pitch.is_finite() {
        return 1.0;
    }
    pitch.clamp(MIN_PITCH, MAX_PITCH)
}

/// Sanitizes a stereo pan value into `-1.0..=1.0`, defaulting non-finite values to `0.0`.
#[inline]
pub fn sanitize_pan(pan: f32) -> f32 {
    if !pan.is_finite() {
        return 0.0;
    }
    pan.clamp(-1.0, 1.0)
}

/// Sanitizes a duration in milliseconds, turning negative or non-finite values into `0.0`.
#[inline]
pub fn sanitize_duration_ms(duration_ms: f32) -> f32 {
    if !duration_ms.is_finite() || duration_ms <= 0.0 {
        return 0.0;
    }
    duration_ms
}

/// Converts a duration in milliseconds to an integer frame count at `sample_rate` Hz.
#[inline]
pub fn ms_to_frames(duration_ms: f32, sample_rate: u32) -> u64 {
    let ms = sanitize_duration_ms(duration_ms);
    if ms == 0.0 {
        return 0;
    }
    let frames = (f64::from(ms) * 0.001 * f64::from(sample_rate)).round();
    if frames <= 1.0 { 1 } else { frames as u64 }
}

/// Computes equal-power stereo pan gains `(left, right)` for `pan` in `-1.0..=1.0`.
///
/// Satisfies `left^2 + right^2 == 1.0` across the entire range:
/// - `pan = -1.0`: `(1.0, 0.0)`
/// - `pan =  0.0`: `(1/sqrt(2), 1/sqrt(2))` (~0.7071)
/// - `pan = +1.0`: `(0.0, 1.0)`
#[inline]
pub fn equal_power_pan_gains(pan: f32) -> (f32, f32) {
    let p = sanitize_pan(pan);
    if p <= -1.0 {
        return (1.0, 0.0);
    }
    if p >= 1.0 {
        return (0.0, 1.0);
    }
    if p == 0.0 {
        let center = 1.0 / SQRT_2;
        return (center, center);
    }
    let angle = (p + 1.0) * FRAC_PI_4;
    (angle.cos(), angle.sin())
}

/// 4-point Catmull-Rom cubic Hermite interpolation at `t` in `[0.0, 1.0]` between `y1` and `y2`.
///
/// Exact at `t = 0.0` (`y1`) and `t = 1.0` (`y2`), and C1-continuous across segment boundaries.
#[inline(always)]
pub fn hermite4(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * t + c2) * t + c1) * t + c0
}

/// Transparent C1-continuous soft limiter mapping `(-inf, +inf)` smoothly into `[-1.0, 1.0]`.
///
/// Samples with `|x| <= SOFT_LIMIT_KNEE` (`0.9`) pass through untouched. Above the knee, a
/// rational soft knee smoothly compresses peaks toward `1.0` with unity slope at the knee and zero
/// transcendental calls. Non-finite inputs (`NaN`, `Inf`) are replaced with `0.0`.
#[inline(always)]
pub fn soft_limit(x: f32) -> f32 {
    const HEADROOM: f32 = 1.0 - SOFT_LIMIT_KNEE;
    const INV_HEADROOM: f32 = 1.0 / HEADROOM;

    if !x.is_finite() {
        return 0.0;
    }
    let a = x.abs();
    if a <= SOFT_LIMIT_KNEE {
        return x;
    }
    let excess = (a - SOFT_LIMIT_KNEE) * INV_HEADROOM;
    let limited = SOFT_LIMIT_KNEE + HEADROOM * (excess / (1.0 + excess));
    limited.copysign(x).clamp(-1.0, 1.0)
}

/// Per-sample linear ramp for click-free gain, volume, and pan transitions.
///
/// `Copy` so it lives inline in voice slots with zero heap allocation.
#[derive(Debug, Clone, Copy)]
pub struct LinearRamp {
    current: f32,
    target: f32,
    step: f32,
    remaining_frames: u64,
    stop_on_complete: bool,
}

impl LinearRamp {
    /// Creates a steady ramp holding `value`.
    #[inline]
    pub const fn constant(value: f32) -> Self {
        Self {
            current: value,
            target: value,
            step: 0.0,
            remaining_frames: 0,
            stop_on_complete: false,
        }
    }

    /// Returns the current ramp value.
    #[inline]
    pub const fn current(&self) -> f32 {
        self.current
    }

    /// Returns the target ramp value.
    #[inline]
    pub const fn target(&self) -> f32 {
        self.target
    }

    /// Returns `true` if the ramp is actively interpolating toward [`Self::target`].
    #[inline]
    pub const fn is_ramping(&self) -> bool {
        self.remaining_frames > 0
    }

    /// Returns `true` if reaching the target should stop the owning voice.
    #[inline]
    pub const fn stop_on_complete(&self) -> bool {
        self.stop_on_complete
    }

    /// Immediately jumps to `value` with no transition.
    #[inline]
    pub fn set_immediate(&mut self, value: f32) {
        self.current = value;
        self.target = value;
        self.step = 0.0;
        self.remaining_frames = 0;
        self.stop_on_complete = false;
    }

    /// Starts a linear ramp from the current value to `target` over `frames` frames.
    ///
    /// If `frames == 0`, jumps immediately to `target`.
    #[inline]
    pub fn ramp_to(&mut self, target: f32, frames: u64, stop_on_complete: bool) {
        self.target = target;
        self.stop_on_complete = stop_on_complete;
        if frames == 0 || (self.current - target).abs() < 1e-7 {
            self.current = target;
            self.step = 0.0;
            self.remaining_frames = 0;
            return;
        }
        self.step = ((f64::from(target) - f64::from(self.current)) / (frames as f64)) as f32;
        self.remaining_frames = frames;
    }

    /// Advances the ramp by one output frame and returns the value to apply for this frame.
    ///
    /// Returns `(value, completed_stop)` where `completed_stop` is `true` on the exact frame a
    /// `fade_out_and_stop` ramp finishes.
    #[inline(always)]
    pub fn next_frame(&mut self) -> (f32, bool) {
        if self.remaining_frames == 0 {
            return (self.current, self.stop_on_complete);
        }
        self.remaining_frames -= 1;
        if self.remaining_frames == 0 {
            self.current = self.target;
            self.step = 0.0;
            return (self.current, self.stop_on_complete);
        }
        self.current += self.step;
        (self.current, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_power_pan_conserves_energy() {
        let (l, r) = equal_power_pan_gains(-1.0);
        assert_eq!((l, r), (1.0, 0.0));

        let (l, r) = equal_power_pan_gains(1.0);
        assert_eq!((l, r), (0.0, 1.0));

        let (l, r) = equal_power_pan_gains(0.0);
        assert!((l - r).abs() < 1e-6);
        assert!((l * l + r * r - 1.0).abs() < 1e-6);

        for step in -20..=20 {
            let p = (step as f32) / 20.0;
            let (gl, gr) = equal_power_pan_gains(p);
            assert!((gl * gl + gr * gr - 1.0).abs() < 1e-5, "pan={p}");
            assert!((0.0..=1.0).contains(&gl));
            assert!((0.0..=1.0).contains(&gr));
        }
    }

    #[test]
    fn soft_limiter_is_linear_below_knee_and_bounded_above() {
        for x in [-0.9f32, -0.5, -0.1, 0.0, 0.1, 0.5, 0.9] {
            assert_eq!(soft_limit(x), x);
        }
        assert_eq!(soft_limit(f32::NAN), 0.0);
        assert_eq!(soft_limit(f32::INFINITY), 0.0);
        assert_eq!(soft_limit(f32::NEG_INFINITY), 0.0);

        let mut prev = soft_limit(0.9);
        for i in 1..=200 {
            let x = 0.9 + (i as f32) * 0.05;
            let y = soft_limit(x);
            assert!(y.is_finite());
            assert!(y > prev && y <= 1.0, "non-monotonic or OOB at x={x}: y={y}");
            assert!((soft_limit(-x) + y).abs() < 1e-6);
            prev = y;
        }
        assert!(soft_limit(1e10) <= 1.0);
    }

    #[test]
    fn hermite4_exact_on_endpoints_and_linear_ramp() {
        assert_eq!(hermite4(0.0, 1.0, 2.0, 3.0, 0.0), 1.0);
        assert_eq!(hermite4(0.0, 1.0, 2.0, 3.0, 1.0), 2.0);
        for i in 0..=10 {
            let t = (i as f32) * 0.1;
            let v = hermite4(0.0, 1.0, 2.0, 3.0, t);
            assert!((v - (1.0 + t)).abs() < 1e-6);
        }
    }
}
