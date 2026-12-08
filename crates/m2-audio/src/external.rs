//! Lock-free, zero-`unsafe` external stereo PCM stream injection for video (WebM/Opus) audio.
//!
//! Uses an SPSC ring buffer backed by `Box<[AtomicU32]>` storing `f32::to_bits()`. On x86-64,
//! ARM64, and WASM32, relaxed `AtomicU32` loads/stores compile to plain memory loads/stores with
//! zero locks, zero `unsafe`, and zero heap allocations after construction.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use crate::dsp::{LinearRamp, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE, hermite4, sanitize_volume};
use crate::error::{AudioError, Result};
use crate::stream::STAGING_FRAMES;

/// Default capacity of an external PCM ring buffer in stereo frames (~341 ms at 48 kHz).
pub const DEFAULT_EXTERNAL_RING_FRAMES: usize = 16_384;
/// Minimum ring buffer capacity in stereo frames.
const MIN_EXTERNAL_RING_FRAMES: usize = 256;

/// Opaque identifier of a registered external PCM stream (e.g. a playing WebM movie audio track).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExternalStreamId(pub(crate) u32);

impl ExternalStreamId {
    /// Returns the raw numeric identifier.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Configuration for an external interleaved stereo `f32` PCM stream (for example Opus output
/// from a WebM video decoder).
#[derive(Debug, Clone, Copy)]
pub struct ExternalStreamConfig {
    /// Source sample rate in Hz (e.g. `48_000` for Opus). Resampled automatically if it differs
    /// from the mixer's output sample rate.
    pub sample_rate: u32,
    /// Ring buffer capacity in stereo frames (rounded up to the next power of two, minimum 256).
    pub capacity_frames: usize,
    /// Initial linear volume (`0.0..=4.0`, default `1.0`).
    pub volume: f32,
    /// Optional M2LIB sound group ID whose group volume also scales this stream.
    pub group: Option<i32>,
}

impl Default for ExternalStreamConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            capacity_frames: DEFAULT_EXTERNAL_RING_FRAMES,
            volume: 1.0,
            group: None,
        }
    }
}

struct PcmRingShared {
    // Power-of-two capacity in stereo frames; buffer stores `capacity_frames * 2` f32 bit patterns.
    capacity_frames: usize,
    mask: usize,
    // Allocated once at stream creation and shared between producer thread and audio callback.
    samples: Box<[AtomicU32]>,
    head_frames: AtomicUsize,
    tail_frames: AtomicUsize,
    volume_bits: AtomicU32,
    paused: AtomicBool,
    rms_bits: AtomicU32,
}

impl PcmRingShared {
    fn new(capacity_frames: usize, initial_volume: f32) -> Self {
        let cap = capacity_frames
            .max(MIN_EXTERNAL_RING_FRAMES)
            .next_power_of_two();
        // Allocated once at stream creation; never resized.
        let mut vec = Vec::with_capacity(cap * 2);
        for _ in 0..(cap * 2) {
            vec.push(AtomicU32::new(0));
        }
        Self {
            capacity_frames: cap,
            mask: cap - 1,
            samples: vec.into_boxed_slice(),
            head_frames: AtomicUsize::new(0),
            tail_frames: AtomicUsize::new(0),
            volume_bits: AtomicU32::new(sanitize_volume(initial_volume).to_bits()),
            paused: AtomicBool::new(false),
            rms_bits: AtomicU32::new(0.0f32.to_bits()),
        }
    }

    #[inline]
    fn volume(&self) -> f32 {
        f32::from_bits(self.volume_bits.load(Ordering::Relaxed))
    }

    #[inline]
    fn set_volume(&self, volume: f32) {
        self.volume_bits
            .store(sanitize_volume(volume).to_bits(), Ordering::Relaxed);
    }

    #[inline]
    fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    #[inline]
    fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }

    #[inline]
    fn rms(&self) -> f32 {
        f32::from_bits(self.rms_bits.load(Ordering::Relaxed))
    }

    #[inline]
    fn set_rms(&self, rms: f32) {
        self.rms_bits.store(rms.to_bits(), Ordering::Relaxed);
    }
}

/// Producer handle for pushing decoded stereo (or mono) `f32` PCM frames into the mixer from a
/// video decoder or main thread.
///
/// Wait-free and lock-free: never blocks the audio thread or allocates on push.
pub struct PcmRingProducer {
    shared: Arc<PcmRingShared>,
}

impl PcmRingProducer {
    /// Returns the ring buffer capacity in stereo frames.
    #[inline]
    pub fn capacity_frames(&self) -> usize {
        self.shared.capacity_frames
    }

    /// Returns the number of buffered stereo frames currently waiting to be rendered.
    #[inline]
    pub fn buffered_frames(&self) -> usize {
        let head = self.shared.head_frames.load(Ordering::Acquire);
        let tail = self.shared.tail_frames.load(Ordering::Relaxed);
        tail.wrapping_sub(head)
    }

    /// Returns the number of free stereo frames that can be pushed without dropping.
    #[inline]
    pub fn available_write_frames(&self) -> usize {
        self.shared
            .capacity_frames
            .saturating_sub(self.buffered_frames())
    }

    /// Pushes interleaved stereo `f32` frames (`[L0, R0, L1, R1, ...]`) into the ring buffer.
    ///
    /// Returns the number of **frames** accepted (may be less than `interleaved_stereo.len() / 2`
    /// if the ring buffer is full). Non-finite samples are sanitized to `0.0`.
    pub fn push_interleaved_f32(&self, interleaved_stereo: &[f32]) -> usize {
        let input_frames = interleaved_stereo.len() / 2;
        if input_frames == 0 {
            return 0;
        }
        let head = self.shared.head_frames.load(Ordering::Acquire);
        let tail = self.shared.tail_frames.load(Ordering::Relaxed);
        let used = tail.wrapping_sub(head);
        let free = self.shared.capacity_frames.saturating_sub(used);
        let to_write = input_frames.min(free);
        if to_write == 0 {
            return 0;
        }

        let mask = self.shared.mask;
        for i in 0..to_write {
            let slot = (tail.wrapping_add(i) & mask) * 2;
            let l = interleaved_stereo[i * 2];
            let r = interleaved_stereo[i * 2 + 1];
            let l_clean = if l.is_finite() { l } else { 0.0 };
            let r_clean = if r.is_finite() { r } else { 0.0 };
            self.shared.samples[slot].store(l_clean.to_bits(), Ordering::Relaxed);
            self.shared.samples[slot + 1].store(r_clean.to_bits(), Ordering::Relaxed);
        }

        self.shared
            .tail_frames
            .store(tail.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    /// Pushes mono `f32` frames, duplicating each sample to both left and right channels.
    ///
    /// Returns the number of frames accepted.
    pub fn push_mono_f32(&self, mono: &[f32]) -> usize {
        if mono.is_empty() {
            return 0;
        }
        let head = self.shared.head_frames.load(Ordering::Acquire);
        let tail = self.shared.tail_frames.load(Ordering::Relaxed);
        let used = tail.wrapping_sub(head);
        let free = self.shared.capacity_frames.saturating_sub(used);
        let to_write = mono.len().min(free);
        if to_write == 0 {
            return 0;
        }

        let mask = self.shared.mask;
        for (i, &s) in mono.iter().take(to_write).enumerate() {
            let slot = (tail.wrapping_add(i) & mask) * 2;
            let clean = if s.is_finite() { s } else { 0.0 };
            let bits = clean.to_bits();
            self.shared.samples[slot].store(bits, Ordering::Relaxed);
            self.shared.samples[slot + 1].store(bits, Ordering::Relaxed);
        }

        self.shared
            .tail_frames
            .store(tail.wrapping_add(to_write), Ordering::Release);
        to_write
    }

    /// Updates the stream's linear volume atomically (takes effect smoothly on the next audio block).
    #[inline]
    pub fn set_volume(&self, volume: f32) {
        self.shared.set_volume(volume);
    }

    /// Returns the current target linear volume of this stream.
    #[inline]
    pub fn volume(&self) -> f32 {
        self.shared.volume()
    }

    /// Pauses or resumes rendering of this external stream atomically.
    #[inline]
    pub fn set_paused(&self, paused: bool) {
        self.shared.set_paused(paused);
    }

    /// Returns whether this external stream is paused.
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.shared.is_paused()
    }

    /// Returns the latest rendered RMS amplitude of this external stream.
    #[inline]
    pub fn rms(&self) -> f32 {
        self.shared.rms()
    }
}

/// Consumer half of an external PCM stream owned by the audio mixer / renderer.
pub(crate) struct PcmRingConsumer {
    shared: Arc<PcmRingShared>,
}

impl PcmRingConsumer {
    #[inline]
    fn available_read_frames(&self) -> usize {
        let tail = self.shared.tail_frames.load(Ordering::Acquire);
        let head = self.shared.head_frames.load(Ordering::Relaxed);
        tail.wrapping_sub(head)
    }

    fn pop_stereo_f32(&self, out_stereo: &mut [f32]) -> usize {
        let max_frames = out_stereo.len() / 2;
        if max_frames == 0 {
            return 0;
        }
        let tail = self.shared.tail_frames.load(Ordering::Acquire);
        let head = self.shared.head_frames.load(Ordering::Relaxed);
        let avail = tail.wrapping_sub(head);
        let to_read = max_frames.min(avail);
        if to_read == 0 {
            return 0;
        }

        let mask = self.shared.mask;
        for i in 0..to_read {
            let slot = (head.wrapping_add(i) & mask) * 2;
            out_stereo[i * 2] = f32::from_bits(self.shared.samples[slot].load(Ordering::Relaxed));
            out_stereo[i * 2 + 1] =
                f32::from_bits(self.shared.samples[slot + 1].load(Ordering::Relaxed));
        }

        self.shared
            .head_frames
            .store(head.wrapping_add(to_read), Ordering::Release);
        to_read
    }

    fn pop_one_frame(&self) -> Option<[f32; 2]> {
        let tail = self.shared.tail_frames.load(Ordering::Acquire);
        let head = self.shared.head_frames.load(Ordering::Relaxed);
        if tail == head {
            return None;
        }
        let slot = (head & self.shared.mask) * 2;
        let l = f32::from_bits(self.shared.samples[slot].load(Ordering::Relaxed));
        let r = f32::from_bits(self.shared.samples[slot + 1].load(Ordering::Relaxed));
        self.shared
            .head_frames
            .store(head.wrapping_add(1), Ordering::Release);
        Some([l, r])
    }

    /// Drops all currently queued frames (consumer-only, race-free).
    pub(crate) fn clear(&self) {
        let tail = self.shared.tail_frames.load(Ordering::Acquire);
        self.shared.head_frames.store(tail, Ordering::Release);
    }

    #[inline]
    pub(crate) fn volume(&self) -> f32 {
        self.shared.volume()
    }

    #[inline]
    pub(crate) fn set_volume(&self, volume: f32) {
        self.shared.set_volume(volume);
    }

    #[inline]
    pub(crate) fn is_paused(&self) -> bool {
        self.shared.is_paused()
    }

    #[inline]
    pub(crate) fn set_paused(&self, paused: bool) {
        self.shared.set_paused(paused);
    }

    #[inline]
    pub(crate) fn rms(&self) -> f32 {
        self.shared.rms()
    }

    #[inline]
    pub(crate) fn set_rms(&self, rms: f32) {
        self.shared.set_rms(rms);
    }
}

/// Creates a connected `(PcmRingProducer, PcmRingConsumer)` pair.
pub(crate) fn create_pcm_ring(
    config: ExternalStreamConfig,
) -> Result<(PcmRingProducer, PcmRingConsumer)> {
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&config.sample_rate) {
        return Err(AudioError::InvalidSampleRate(config.sample_rate));
    }
    let shared = Arc::new(PcmRingShared::new(config.capacity_frames, config.volume));
    Ok((
        PcmRingProducer {
            shared: Arc::clone(&shared),
        },
        PcmRingConsumer { shared },
    ))
}

/// Active external PCM stream slot inside [`crate::AudioMixer`].
pub(crate) struct ExternalStreamSlot {
    pub(crate) id: ExternalStreamId,
    pub(crate) sample_rate: u32,
    pub(crate) group: Option<i32>,
    pub(crate) group_volume: f32,
    pub(crate) consumer: PcmRingConsumer,
    gain_ramp: LinearRamp,
    // Live resampling state for when `sample_rate != output_sample_rate`.
    hist: [[f32; 2]; 4],
    primed_count: u8,
    frac: f64,
    // Pre-allocated staging buffer for 1:1 batch reads (zero alloc on RT thread).
    staging: [f32; STAGING_FRAMES * 2],
}

impl ExternalStreamSlot {
    pub(crate) fn new(
        id: ExternalStreamId,
        sample_rate: u32,
        group: Option<i32>,
        group_volume: f32,
        initial_master_gain: f32,
        consumer: PcmRingConsumer,
    ) -> Self {
        let initial_gain = consumer.volume() * group_volume * initial_master_gain;
        Self {
            id,
            sample_rate,
            group,
            group_volume,
            consumer,
            gain_ramp: LinearRamp::constant(initial_gain),
            hist: [[0.0; 2]; 4],
            primed_count: 0,
            frac: 0.0,
            staging: [0.0; STAGING_FRAMES * 2],
        }
    }

    pub(crate) fn clear(&mut self) {
        self.consumer.clear();
        self.hist = [[0.0; 2]; 4];
        self.primed_count = 0;
        self.frac = 0.0;
    }

    /// Mixes up to `out_stereo.len() / 2` stereo frames into `out_stereo` with zero allocations.
    pub(crate) fn mix_into(
        &mut self,
        out_stereo: &mut [f32],
        output_sample_rate: u32,
        master_gain: f32,
        default_ramp_frames: u64,
    ) -> f32 {
        let total_frames = out_stereo.len() / 2;
        if total_frames == 0 {
            return 0.0;
        }

        if self.consumer.is_paused() {
            self.gain_ramp.set_immediate(0.0);
            self.consumer.set_rms(0.0);
            return 0.0;
        }

        let target_gain = self.consumer.volume() * self.group_volume * master_gain;
        if (target_gain - self.gain_ramp.target()).abs() > 1e-6 {
            self.gain_ramp
                .ramp_to(target_gain, default_ramp_frames, false);
        }

        let mut sum_sq = 0.0f64;

        if self.sample_rate == output_sample_rate {
            // Zero-overhead 1:1 batch mixing path.
            let mut offset = 0usize;
            while offset < total_frames {
                let want = (total_frames - offset).min(STAGING_FRAMES);
                let got = self.consumer.pop_stereo_f32(&mut self.staging[..want * 2]);
                if got == 0 {
                    // Underrun: advance ramp over remaining silence cleanly.
                    if self.gain_ramp.is_ramping() {
                        for _ in offset..total_frames {
                            let _ = self.gain_ramp.next_frame();
                        }
                    }
                    break;
                }

                if !self.gain_ramp.is_ramping() {
                    let g = self.gain_ramp.current();
                    if g > 0.0 {
                        for i in 0..got {
                            let l = self.staging[i * 2] * g;
                            let r = self.staging[i * 2 + 1] * g;
                            let dst = (offset + i) * 2;
                            out_stereo[dst] += l;
                            out_stereo[dst + 1] += r;
                            sum_sq += f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r);
                        }
                    }
                } else {
                    for i in 0..got {
                        let (g, _) = self.gain_ramp.next_frame();
                        let l = self.staging[i * 2] * g;
                        let r = self.staging[i * 2 + 1] * g;
                        let dst = (offset + i) * 2;
                        out_stereo[dst] += l;
                        out_stereo[dst + 1] += r;
                        sum_sq += f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r);
                    }
                }
                offset += got;
                if got < want {
                    break;
                }
            }
        } else {
            // Resampling path for non-matching output rates (e.g. 48 kHz Opus -> 44.1 kHz output).
            let step = f64::from(self.sample_rate) / f64::from(output_sample_rate);
            for frame_idx in 0..total_frames {
                let Some([sl, sr]) = self.next_resampled_frame(step) else {
                    if self.gain_ramp.is_ramping() {
                        for _ in frame_idx..total_frames {
                            let _ = self.gain_ramp.next_frame();
                        }
                    }
                    break;
                };
                let (g, _) = self.gain_ramp.next_frame();
                let l = sl * g;
                let r = sr * g;
                let dst = frame_idx * 2;
                out_stereo[dst] += l;
                out_stereo[dst + 1] += r;
                sum_sq += f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r);
            }
        }

        let rms = (sum_sq / ((total_frames * 2) as f64)).sqrt() as f32;
        self.consumer.set_rms(rms);
        rms
    }

    fn next_resampled_frame(&mut self, step: f64) -> Option<[f32; 2]> {
        while self.primed_count < 3 {
            let next = self.consumer.pop_one_frame()?;
            match self.primed_count {
                0 => {
                    self.hist[0] = next;
                    self.hist[1] = next;
                }
                1 => self.hist[2] = next,
                _ => self.hist[3] = next,
            }
            self.primed_count += 1;
        }

        let t = self.frac as f32;
        let out = if self.frac == 0.0 {
            self.hist[1]
        } else {
            [
                hermite4(
                    self.hist[0][0],
                    self.hist[1][0],
                    self.hist[2][0],
                    self.hist[3][0],
                    t,
                ),
                hermite4(
                    self.hist[0][1],
                    self.hist[1][1],
                    self.hist[2][1],
                    self.hist[3][1],
                    t,
                ),
            ]
        };

        let next_frac = self.frac + step;
        let adv = next_frac as usize;
        if adv > self.consumer.available_read_frames() {
            // Wait until enough frames are buffered before advancing further.
            return None;
        }
        self.frac = next_frac - (adv as f64);
        for _ in 0..adv {
            if let Some(next) = self.consumer.pop_one_frame() {
                self.hist[0] = self.hist[1];
                self.hist[1] = self.hist[2];
                self.hist[2] = self.hist[3];
                self.hist[3] = next;
            }
        }
        Some(out)
    }
}
