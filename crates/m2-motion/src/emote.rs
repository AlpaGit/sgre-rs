//! E-mote 3.03 live dynamics engine: differential timeline mixing, timed variable transitions,
//! 2D variable clamping, automatic blink, eye/eyebrow graph controllers, and lip-sync.
//!
//! Semantics verified against `sgre_steam.exe`:
//! - `sub_1402afef0`: `TIMELINE_PLAY_PARALLEL = 1`, `TIMELINE_PLAY_DIFFERENCE = 2`, `playTimeline`,
//!   `stopTimeline`, `setTimelineBlendRatio`, `fadeInTimeline`, `fadeOutTimeline`, `skip`
//! - `sub_1402cda80` & `sub_1402cddc0`: main + differential timeline stepping, looping (`loopBegin`
//!   / `loopEnd`), and fade-out auto-stop
//! - `sub_1402bbd60` & `sub_1402ce2a0`: additive weighted differential timeline mixing
//! - `sub_1402d8010` & `sub_1402d8180`: timed variable transition interpolation
//! - `sub_14053ba60`: E-mote power & Penner easing function
//! - `sub_1402ce4b0`: 2D LR/UD variable clamping (`SmoothSquareToDisk` & `RadialDisk`)
//! - `sub_1402d6ae0` & `sub_1402d6970`: PCG32 automatic blink automaton and eye range suppression
//! - `sub_1402d6460` & `sub_1402f9440`: eyebrow/eye transition graph interpolation
//! - `sub_1402d7690`: mouth shape & lip-sync talk level controller
//!
//! All variable tables, transition slots, and active timeline buffers are indexed by compact `u32`
//! IDs so steady-state `step()` performs **zero heap allocations**.

use core::f32::consts::{FRAC_PI_2, PI};
use std::collections::HashMap;

use crate::model::{
    BlinkParamDef, ClampType, ControlGraphDef, EmoteMetadata, EmoteTimelineKeyframe, MotionData,
    normalize_emote_label,
};

/// Compact index into [`EmoteRuntime`]'s flat variable table.
///
/// `Copy` because it is a single `u32` index.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub(crate) struct VarId(pub u32);

/// Playback flags for E-mote timelines (`play_timeline`, matching `0x1402afef0`).
///
/// `Copy` because it is a compact `u32` bitmask.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Hash)]
pub struct TimelinePlayFlags(u32);

impl TimelinePlayFlags {
    /// Play as a primary (main) timeline, stopping any currently playing non-parallel main
    /// timelines unless the timeline itself has `diff == true`.
    pub const NONE: Self = Self(0);
    /// `TIMELINE_PLAY_PARALLEL` (`1`): run alongside other active timelines without stopping them.
    pub const PARALLEL: Self = Self(1 << 0);
    /// `TIMELINE_PLAY_DIFFERENCE` (`2`): force differential additive mixing even if `diff == false`.
    pub const DIFFERENCE: Self = Self(1 << 1);

    /// Combines two flag sets.
    #[inline]
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if all bits in `flag` are set.
    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Returns the raw flag bitmask.
    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

/// Deterministic PCG32 pseudo-random generator matching `sgre_steam.exe` (`0x1402d6ae0`).
///
/// `Copy` because it holds two `u64` state words.
#[derive(Debug, Copy, Clone)]
pub(crate) struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    /// Creates a new seeded PCG32 generator.
    #[inline]
    pub fn new(seed: u64) -> Self {
        let mut rng = Self {
            state: 0,
            inc: (seed << 1) | 1,
        };
        let _ = rng.next_u32();
        rng.state = rng
            .state
            .wrapping_add(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x853c_49e6_748f_ea9b);
        let _ = rng.next_u32();
        rng
    }

    /// Generates the next 32-bit pseudo-random integer (`0x1402d6ae0`).
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(self.inc | 1);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Generates a uniform `f32` in `[0.0, 1.0)` matching `0x1402d6ae0` (`(raw >> 8) * 2^-24`).
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) * (1.0 / 16_777_216.0)
    }

    /// Generates a uniform `f32` in `[min, max]`.
    #[inline]
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        if max <= min {
            return min;
        }
        min + self.next_f32() * (max - min)
    }
}

/// Evaluates E-mote's exact easing function (`sub_14053ba60` in `sgre_steam.exe`).
///
/// - `t <= 0.0` returns `0.0`; `t >= 1.0` returns `1.0`.
/// - `easing == 0.0` is linear.
/// - `easing < 100.0`: negative values ease out (`t.powf(1.0 / (1.0 - e))`), positive values ease
///   in (`t.powf(1.0 + e)`).
/// - `easing >= 101.0`: standard Penner easing codes (Sine, Quad, Cubic, Quart, Quint, Expo, Circ).
#[inline]
pub fn evaluate_emote_easing(easing: f32, t: f32) -> f32 {
    if !t.is_finite() || t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    if !easing.is_finite() || easing == 0.0 {
        return t;
    }
    if easing < 100.0 {
        if easing < 0.0 {
            let denom = 1.0 - easing;
            if denom > f32::EPSILON {
                t.powf(1.0 / denom)
            } else {
                t
            }
        } else {
            t.powf(1.0 + easing)
        }
    } else {
        let code = easing.round() as i32;
        match code {
            // Sine In / Out / InOut
            101 => 1.0 - (t * FRAC_PI_2).cos(),
            102 => (t * FRAC_PI_2).sin(),
            103 => 0.5 * (1.0 - (t * PI).cos()),
            // Quad In / Out / InOut
            104 => t * t,
            105 => 1.0 - (1.0 - t) * (1.0 - t),
            106 => {
                if t < 0.5 {
                    2.0 * t * t
                } else {
                    let u = -2.0 * t + 2.0;
                    1.0 - 0.5 * u * u
                }
            }
            // Cubic In / Out / InOut
            107 => t * t * t,
            108 => {
                let u = 1.0 - t;
                1.0 - u * u * u
            }
            109 => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    let u = -2.0 * t + 2.0;
                    1.0 - 0.5 * u * u * u
                }
            }
            // Quart In / Out / InOut
            110 => t * t * t * t,
            111 => {
                let u = 1.0 - t;
                1.0 - u * u * u * u
            }
            112 => {
                if t < 0.5 {
                    8.0 * t * t * t * t
                } else {
                    let u = -2.0 * t + 2.0;
                    1.0 - 0.5 * u * u * u * u
                }
            }
            // Quint In / Out / InOut
            113 => t * t * t * t * t,
            114 => {
                let u = 1.0 - t;
                1.0 - u * u * u * u * u
            }
            115 => {
                if t < 0.5 {
                    16.0 * t * t * t * t * t
                } else {
                    let u = -2.0 * t + 2.0;
                    1.0 - 0.5 * u * u * u * u * u
                }
            }
            // Expo In / Out / InOut
            116 => 2.0f32.powf(10.0 * (t - 1.0)),
            117 => 1.0 - 2.0f32.powf(-10.0 * t),
            118 => {
                if t < 0.5 {
                    0.5 * 2.0f32.powf(20.0 * t - 10.0)
                } else {
                    1.0 - 0.5 * 2.0f32.powf(-20.0 * t + 10.0)
                }
            }
            // Circ In / Out / InOut
            119 => 1.0 - (1.0 - t * t).max(0.0).sqrt(),
            120 => (1.0 - (t - 1.0) * (t - 1.0)).max(0.0).sqrt(),
            121 => {
                if t < 0.5 {
                    0.5 * (1.0 - (1.0 - 4.0 * t * t).max(0.0).sqrt())
                } else {
                    let u = -2.0 * t + 2.0;
                    0.5 * ((1.0 - u * u).max(0.0).sqrt() + 1.0)
                }
            }
            _ => t,
        }
    }
}

/// Applies E-mote's exact 2D LR/UD clamp (`sub_1402ce4b0`) to `(lr, ud)` in `[min, max]`.
#[inline]
pub fn apply_clamp_2d(lr: f32, ud: f32, min: f32, max: f32, clamp_type: ClampType) -> (f32, f32) {
    let half = 0.5 * (max - min);
    if !half.is_finite() || half <= f32::EPSILON {
        return (lr, ud);
    }
    let mid = 0.5 * (max + min);
    let nx = ((lr - mid) / half).clamp(-1.0, 1.0);
    let ny = ((ud - mid) / half).clamp(-1.0, 1.0);

    let (ox, oy) = match clamp_type {
        ClampType::SmoothSquareToDisk => {
            let ax = nx.abs();
            let ay = ny.abs();
            if ax <= f32::EPSILON || ay <= f32::EPSILON {
                (nx, ny)
            } else {
                // Exact formula from `sub_1402ce4b0`:
                // k = min(|nx/ny|, |ny/nx|), inv = 1 / sqrt(1 + k^2),
                // (px, py) = (nx * inv, ny * inv), r = hypot(px, py),
                // w = 1 - cos(k * PI/2), scale = 1 + w * (sin(r * PI/2)/r - 1).
                let k = (ax / ay).min(ay / ax);
                let inv = 1.0 / (1.0 + k * k).sqrt();
                let px = nx * inv;
                let py = ny * inv;
                let r = px.hypot(py);
                if r <= f32::EPSILON {
                    (0.0, 0.0)
                } else {
                    let w = 1.0 - (k * FRAC_PI_2).cos();
                    let radial = (r * FRAC_PI_2).sin() / r;
                    let scale = 1.0 + w * (radial - 1.0);
                    (px * scale, py * scale)
                }
            }
        }
        ClampType::RadialDisk => {
            let r = nx.hypot(ny);
            if r > 1.0 { (nx / r, ny / r) } else { (nx, ny) }
        }
        ClampType::Unknown(_) => (nx, ny),
    };

    (mid + ox * half, mid + oy * half)
}

/// Scalar timed transition slot (`sub_1402d8010`, `sub_1402d8180`).
///
/// `Copy` because all fields are primitives.
#[derive(Debug, Copy, Clone, Default)]
pub(crate) struct ScalarTransition {
    pub current: f32,
    pub start: f32,
    pub target: f32,
    pub elapsed: f32,
    pub duration: f32,
    pub easing: f32,
    pub active: bool,
}

impl ScalarTransition {
    #[inline]
    pub const fn new(initial: f32) -> Self {
        Self {
            current: initial,
            start: initial,
            target: initial,
            elapsed: 0.0,
            duration: 0.0,
            easing: 0.0,
            active: false,
        }
    }

    /// Starts a timed transition toward `target` over `duration` frames (snaps immediately if
    /// `duration <= 0.0`).
    #[inline]
    pub fn set(&mut self, target: f32, duration: f32, easing: f32) {
        if !target.is_finite() {
            return;
        }
        if duration <= 0.0 || !duration.is_finite() {
            self.current = target;
            self.start = target;
            self.target = target;
            self.elapsed = 0.0;
            self.duration = 0.0;
            self.easing = 0.0;
            self.active = false;
        } else {
            self.start = self.current;
            self.target = target;
            self.elapsed = 0.0;
            self.duration = duration;
            self.easing = easing;
            self.active = true;
        }
    }

    /// Advances the transition by `dt` frames. Returns `true` if the transition completed on this
    /// step.
    #[inline]
    pub fn step(&mut self, dt: f32) -> bool {
        if !self.active {
            return false;
        }
        self.elapsed += dt;
        if self.elapsed >= self.duration || self.duration <= f32::EPSILON {
            self.current = self.target;
            self.active = false;
            return true;
        }
        let u = (self.elapsed / self.duration).clamp(0.0, 1.0);
        let e = evaluate_emote_easing(self.easing, u);
        self.current = self.start + (self.target - self.start) * e;
        false
    }

    /// Snaps immediately to `target`.
    #[inline]
    pub fn skip(&mut self) {
        if self.active {
            self.current = self.target;
            self.elapsed = self.duration;
            self.active = false;
        }
    }
}

/// Maximum number of path segments in a `ControlGraph` transition (fixed stack buffer, zero
/// allocation).
const MAX_GRAPH_PATH_SEGS: usize = 8;

/// One continuous linear segment `[a, b]` along a `ControlGraph` path.
#[derive(Debug, Copy, Clone, Default)]
struct GraphPathSeg {
    a: f32,
    b: f32,
    len: f32,
}

/// Graph-based variable transition (`sub_1402f9440`, used by `eyeControl` and `eyebrowControl`).
#[derive(Debug, Copy, Clone)]
struct GraphTransition {
    current: f32,
    target: f32,
    elapsed: f32,
    duration: f32,
    easing: f32,
    active: bool,
    seg_count: u8,
    total_len: f32,
    segs: [GraphPathSeg; MAX_GRAPH_PATH_SEGS],
}

impl GraphTransition {
    const fn new(initial: f32) -> Self {
        Self {
            current: initial,
            target: initial,
            elapsed: 0.0,
            duration: 0.0,
            easing: 0.0,
            active: false,
            seg_count: 0,
            total_len: 0.0,
            segs: [GraphPathSeg {
                a: 0.0,
                b: 0.0,
                len: 0.0,
            }; MAX_GRAPH_PATH_SEGS],
        }
    }

    fn set(&mut self, graph: &ControlGraphDef, target: f32, duration: f32, easing: f32) {
        if !target.is_finite() {
            return;
        }
        if duration <= 0.0 || !duration.is_finite() || (target - self.current).abs() <= 1e-5 {
            self.current = target;
            self.target = target;
            self.elapsed = 0.0;
            self.duration = 0.0;
            self.easing = 0.0;
            self.active = false;
            self.seg_count = 0;
            self.total_len = 0.0;
            return;
        }
        let from = self.current;
        let (segs, count, total_len) = plan_graph_path(graph, from, target);
        self.target = target;
        self.elapsed = 0.0;
        self.duration = duration;
        self.easing = easing;
        self.active = true;
        self.segs = segs;
        self.seg_count = count;
        self.total_len = total_len;
    }

    fn step(&mut self, dt: f32) {
        if !self.active {
            return;
        }
        self.elapsed += dt;
        if self.elapsed >= self.duration || self.duration <= f32::EPSILON {
            self.current = self.target;
            self.active = false;
            return;
        }
        let u = (self.elapsed / self.duration).clamp(0.0, 1.0);
        let e = evaluate_emote_easing(self.easing, u);
        if self.seg_count == 0 || self.total_len <= f32::EPSILON {
            // Instant portal jump at midpoint when zero-distance connected.
            self.current = if e < 0.5 { self.segs[0].a } else { self.target };
            return;
        }
        let mut dist = e * self.total_len;
        for seg in &self.segs[..self.seg_count as usize] {
            if dist <= seg.len || seg.len <= f32::EPSILON {
                let f = if seg.len > f32::EPSILON {
                    (dist / seg.len).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                self.current = seg.a + (seg.b - seg.a) * f;
                return;
            }
            dist -= seg.len;
        }
        self.current = self.target;
    }

    fn skip(&mut self) {
        if self.active {
            self.current = self.target;
            self.elapsed = self.duration;
            self.active = false;
        }
    }
}

/// Finds a shortest path along `ControlGraphDef` (`edges` + zero-cost `nodes` portals) from
/// `start` to `goal` using fixed-size stack scratch arrays (zero heap allocations).
fn plan_graph_path(
    graph: &ControlGraphDef,
    start: f32,
    goal: f32,
) -> ([GraphPathSeg; MAX_GRAPH_PATH_SEGS], u8, f32) {
    let mut out = [GraphPathSeg::default(); MAX_GRAPH_PATH_SEGS];
    let direct_fallback = || {
        let mut s = [GraphPathSeg::default(); MAX_GRAPH_PATH_SEGS];
        let len = (goal - start).abs();
        s[0] = GraphPathSeg {
            a: start,
            b: goal,
            len,
        };
        (s, 1u8, len)
    };

    if graph.edges.is_empty() {
        return direct_fallback();
    }

    let edge_contains = |e: [f32; 2], v: f32| -> bool {
        let lo = e[0].min(e[1]) - 1e-4;
        let hi = e[0].max(e[1]) + 1e-4;
        v >= lo && v <= hi
    };

    // Fast path: start and goal lie on the same continuous edge.
    for &e in &graph.edges {
        if edge_contains(e, start) && edge_contains(e, goal) {
            return direct_fallback();
        }
    }

    // Build compact waypoint list on the stack: [start, goal, ...portal values...].
    const MAX_WP: usize = 48;
    let mut wp = [0.0f32; MAX_WP];
    let mut wp_len = 2usize;
    wp[0] = start;
    wp[1] = goal;
    for group in &graph.nodes {
        for &v in group {
            if wp_len < MAX_WP && !wp[..wp_len].iter().any(|&x| (x - v).abs() <= 1e-4) {
                wp[wp_len] = v;
                wp_len += 1;
            }
        }
    }

    // Dijkstra over at most 48 waypoints.
    let mut dist = [f32::INFINITY; MAX_WP];
    let mut prev = [u8::MAX; MAX_WP];
    let mut visited = [false; MAX_WP];
    dist[0] = 0.0;

    for _ in 0..wp_len {
        let mut best_u = usize::MAX;
        let mut best_d = f32::INFINITY;
        for i in 0..wp_len {
            if !visited[i] && dist[i] < best_d {
                best_d = dist[i];
                best_u = i;
            }
        }
        if best_u == usize::MAX || best_u == 1 {
            break;
        }
        visited[best_u] = true;
        let vu = wp[best_u];

        for v_idx in 0..wp_len {
            if visited[v_idx] {
                continue;
            }
            let vv = wp[v_idx];
            // Check zero-cost portal group first.
            let portal = graph.nodes.iter().any(|group| {
                group.iter().any(|&x| (x - vu).abs() <= 1e-4)
                    && group.iter().any(|&x| (x - vv).abs() <= 1e-4)
            });
            let cost = if portal {
                0.0
            } else if graph
                .edges
                .iter()
                .any(|&e| edge_contains(e, vu) && edge_contains(e, vv))
            {
                (vv - vu).abs()
            } else {
                continue;
            };
            let nd = best_d + cost;
            if nd < dist[v_idx] {
                dist[v_idx] = nd;
                prev[v_idx] = best_u as u8;
            }
        }
    }

    if !dist[1].is_finite() {
        return direct_fallback();
    }

    // Reconstruct path from `0` to `1`.
    let mut chain = [0usize; MAX_WP];
    let mut chain_len = 0usize;
    let mut cur = 1usize;
    while cur != 0 && chain_len < MAX_WP {
        chain[chain_len] = cur;
        chain_len += 1;
        let p = prev[cur];
        if p == u8::MAX {
            return direct_fallback();
        }
        cur = p as usize;
    }
    if chain_len >= MAX_WP {
        return direct_fallback();
    }
    chain[chain_len] = 0;
    chain_len += 1;
    chain[..chain_len].reverse();

    let mut seg_count = 0usize;
    let mut total_len = 0.0f32;
    for w in chain[..chain_len].windows(2) {
        let a = wp[w[0]];
        let b = wp[w[1]];
        // Portal jump: don't interpolate continuously across disconnected portal values.
        let is_portal = graph.nodes.iter().any(|group| {
            group.iter().any(|&x| (x - a).abs() <= 1e-4)
                && group.iter().any(|&x| (x - b).abs() <= 1e-4)
        }) && !graph
            .edges
            .iter()
            .any(|&e| edge_contains(e, a) && edge_contains(e, b));
        if is_portal {
            continue;
        }
        let len = (b - a).abs();
        if len > 1e-5 && seg_count < MAX_GRAPH_PATH_SEGS {
            out[seg_count] = GraphPathSeg { a, b, len };
            seg_count += 1;
            total_len += len;
        }
    }
    if seg_count == 0 {
        // Pure zero-cost portal jump.
        out[0] = GraphPathSeg {
            a: start,
            b: goal,
            len: 0.0,
        };
        return (out, 0, 0.0);
    }
    (out, seg_count as u8, total_len)
}

/// Runtime state for one `eyeControl` instance (`sub_1402d6ae0`, `sub_1402d6970`).
#[derive(Debug)]
struct EyeControlRuntime {
    def_idx: usize,
    var_main: Option<VarId>,
    var_l: Option<VarId>,
    var_r: Option<VarId>,
    var_b: Option<VarId>,
    begin_frame: f32,
    end_frame: f32,
    trans_main: GraphTransition,
    trans_l: GraphTransition,
    trans_r: GraphTransition,
    // Active blink timing parameters (60 Hz frames).
    interval_min: f32,
    interval_max: f32,
    close_frames: f32,
    hold_frames: f32,
    open_frames: f32,
    blink_enabled: bool,
    blinking: bool,
    blink_timer: f32,
    blink_target: f32,
    blink_ratio: f32,
    last_preset_idx: Option<i32>,
}

impl EyeControlRuntime {
    fn apply_blink_param(&mut self, param: &BlinkParamDef, rng: &mut Pcg32) {
        self.interval_min = param.interval_min_frames;
        self.interval_max = param.interval_max_frames;
        self.close_frames = param.close_frames;
        self.hold_frames = param.hold_frames;
        self.open_frames = param.open_frames;
        self.blinking = false;
        self.blink_timer = 0.0;
        self.blink_ratio = 0.0;
        self.blink_target = rng.range_f32(self.interval_min, self.interval_max);
    }

    /// Steps transitions and the automatic blink state machine (`sub_1402d6ae0`).
    fn step(&mut self, dt: f32, rng: &mut Pcg32) {
        self.trans_main.step(dt);
        self.trans_l.step(dt);
        self.trans_r.step(dt);

        if self.blinking {
            self.blink_timer += dt;
            let total = self.close_frames + self.hold_frames + self.open_frames;
            if total <= f32::EPSILON {
                self.blink_ratio = 0.0;
                self.blinking = false;
                self.blink_timer = 0.0;
                self.blink_target = rng.range_f32(self.interval_min, self.interval_max);
                return;
            }
            let clamped = self.blink_timer.min(total);
            self.blink_ratio = if clamped < self.close_frames && self.close_frames > f32::EPSILON {
                (clamped / self.close_frames).clamp(0.0, 1.0)
            } else if clamped <= self.close_frames + self.hold_frames {
                1.0
            } else if self.open_frames > f32::EPSILON {
                ((total - clamped) / self.open_frames).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if self.blink_timer >= self.blink_target {
                self.blinking = false;
                self.blink_timer = 0.0;
                self.blink_target = rng.range_f32(self.interval_min, self.interval_max);
            }
            return;
        }

        self.blink_ratio = 0.0;
        if !self.blink_enabled {
            return;
        }
        let total = self.close_frames + self.hold_frames + self.open_frames;
        if (self.interval_min + self.interval_max) <= f32::EPSILON || total <= f32::EPSILON {
            return;
        }
        self.blink_timer += dt;
        if self.blink_timer >= self.blink_target {
            self.blinking = true;
            self.blink_timer = 0.0;
            self.blink_target = total;
        }
    }

    /// Applies blink overlay to an eye openness value (`sub_1402d6970`).
    ///
    /// Automatically suppresses blink whenever `val` is outside `[min(begin, end), max(begin, end)]`
    /// or already at `end_frame` (closed eyes).
    #[inline]
    fn apply_blink_to_value(&self, val: f32) -> f32 {
        if !self.blink_enabled || self.blink_ratio <= 0.0 {
            return val;
        }
        let lo = self.begin_frame.min(self.end_frame);
        let hi = self.begin_frame.max(self.end_frame);
        if val < lo || val > hi {
            return val;
        }
        val + (self.end_frame - val) * self.blink_ratio
    }
}

/// Runtime state for one `eyebrowControl` instance (`sub_1402d6460`).
#[derive(Debug)]
struct EyebrowControlRuntime {
    def_idx: usize,
    var: VarId,
    trans: GraphTransition,
}

/// Runtime state for one `mouthControl` instance (`sub_1402d7690`).
#[derive(Debug)]
struct MouthControlRuntime {
    var_shape: Option<VarId>,
    var_talk: Option<VarId>,
    /// Mapped `[min, max]` parameter range of `talk_label` (derived from `MotionData::parameters`).
    talk_range: [f32; 2],
    /// Smoothed RMS mouth openness in `[0.0, 1.0]` driven by `set_mouth_level`.
    rms_target: f32,
    rms_current: f32,
    /// `true` when caller has driven `set_mouth_level` to a non-zero target or active lip-sync.
    rms_active: bool,
}

/// Resolved `clampControl` entry using compact `VarId` indices.
#[derive(Debug, Copy, Clone)]
struct ResolvedClamp {
    var_lr: VarId,
    var_ud: VarId,
    min: f32,
    max: f32,
    clamp_type: ClampType,
}

/// Resolved selector option using compact `VarId`.
#[derive(Debug)]
struct ResolvedSelectorOption {
    target_var: VarId,
    off_value: f32,
    on_value: f32,
    immediate: bool,
    ranges: Vec<[i32; 2]>,
}

/// Resolved selector controller using compact `VarId`.
#[derive(Debug)]
struct ResolvedSelector {
    input_var: VarId,
    options: Vec<ResolvedSelectorOption>,
}

/// Resolved track inside an E-mote timeline (pre-resolved `VarId` at init).
#[derive(Debug, Copy, Clone)]
struct ResolvedTimelineTrack {
    var_id: VarId,
    kf_start: u32,
    kf_len: u32,
}

/// Per-track live state for an active differential timeline.
#[derive(Debug, Copy, Clone, Default)]
struct DiffTrackState {
    var_id: u32,
    has_value: bool,
    trans: ScalarTransition,
}

/// One active timeline playback slot (`main` or `diff`, `sub_1402cda80`).
#[derive(Debug)]
struct ActiveTimeline {
    active: bool,
    timeline_idx: usize,
    is_diff: bool,
    time: f32,
    prev_time: f32,
    first_step: bool,
    blend_ratio: ScalarTransition,
    auto_stop_on_fade: bool,
    /// Pre-allocated per-track transition buffer for differential timelines (reused across plays).
    diff_tracks: Vec<DiffTrackState>,
}

impl ActiveTimeline {
    fn new_empty() -> Self {
        Self {
            active: false,
            timeline_idx: 0,
            is_diff: false,
            time: 0.0,
            prev_time: -1.0,
            first_step: true,
            blend_ratio: ScalarTransition::new(1.0),
            auto_stop_on_fade: false,
            diff_tracks: Vec::new(),
        }
    }
}

/// Maximum concurrent active E-mote timelines (main + diff).
const MAX_ACTIVE_TIMELINES: usize = 32;

/// Complete runtime state for E-mote 3.03 live dynamics (timelines, transitions, clamping,
/// selectors, blink, eye/eyebrow/mouth automata).
#[derive(Debug)]
pub(crate) struct EmoteRuntime {
    /// Name -> `VarId` lookup (built once at init; only inserts if caller sets an ad-hoc unknown
    /// variable name).
    var_names: HashMap<String, VarId>,
    /// Base variable values (after transitions & main timelines, before diff timelines & clamping).
    base_vars: Vec<f32>,
    /// Per-variable timed transitions (`transitionControl` + timed `set_variable_timed`).
    transitions: Vec<ScalarTransition>,
    /// Bitset/flags indicating variables in `immediateControl` / `instantVariableList` that snap
    /// immediately rather than easing.
    is_immediate: Vec<bool>,
    /// Final effective variable values (base + diff timelines + blink overlay + clamp + selectors),
    /// read directly by `MotionPlayer::evaluate` in O(1).
    effective_vars: Vec<f32>,
    /// Pre-resolved `VarId` for every `ParameterDef` in `MotionData::parameters` (1-to-1).
    param_var_ids: Vec<VarId>,
    /// Pre-resolved `VarId` for every `VariableTrack` in `MotionData::variable_tracks` (1-to-1).
    motion_track_var_ids: Vec<VarId>,
    /// Pre-resolved `VarId` tracks for all `EmoteDynamics::timeline_tracks` (1-to-1).
    timeline_tracks: Vec<ResolvedTimelineTrack>,
    /// Normalized label -> timeline index lookup (built once at init).
    timeline_lookup: HashMap<String, usize>,
    /// Pre-allocated active timeline slots (zero allocation during steady-state playback).
    active_timelines: Vec<ActiveTimeline>,
    /// Pre-resolved 2D variable clamps (`clampControl`).
    clamps: Vec<ResolvedClamp>,
    /// Pre-resolved selector controllers (`selectorControl` + `customSelectorList`).
    selectors: Vec<ResolvedSelector>,
    /// `eyeControl` runtimes.
    eyes: Vec<EyeControlRuntime>,
    /// `eyebrowControl` runtimes.
    eyebrows: Vec<EyebrowControlRuntime>,
    /// `mouthControl` runtimes.
    mouths: Vec<MouthControlRuntime>,
    /// Global blink enable override (`set_blink_enabled`).
    global_blink_enabled: bool,
    /// Deterministic PRNG for blink intervals (`sub_1402d6ae0`).
    rng: Pcg32,
}

impl EmoteRuntime {
    /// Builds a pre-indexed [`EmoteRuntime`] for `data` and its `emote` metadata.
    pub fn new(data: &MotionData, emote: &EmoteMetadata) -> Self {
        let mut var_names: HashMap<String, VarId> = HashMap::new();
        let mut intern = |name: &str| -> VarId {
            if let Some(&id) = var_names.get(name) {
                id
            } else {
                let id = VarId(var_names.len() as u32);
                var_names.insert(name.to_owned(), id);
                id
            }
        };

        // Intern all variables referenced anywhere in `MotionData` and `EmoteMetadata` once at load.
        let mut param_var_ids = Vec::with_capacity(data.parameters.len());
        for p in &data.parameters {
            param_var_ids.push(intern(&p.id));
        }
        let mut motion_track_var_ids = Vec::with_capacity(data.variable_tracks.len());
        for t in &data.variable_tracks {
            motion_track_var_ids.push(intern(&t.name));
        }
        for v in &emote.variables {
            let _ = intern(&v.label);
        }
        for sel in &emote.selectors {
            let _ = intern(&sel.input_var);
            for opt in &sel.options {
                if !opt.target_var.is_empty() {
                    let _ = intern(&opt.target_var);
                }
            }
        }
        let dyn_def = &emote.dynamics;
        for name in &dyn_def.transitions {
            let _ = intern(name);
        }
        for name in &dyn_def.immediate_vars {
            let _ = intern(name);
        }
        for c in &dyn_def.clamps {
            let _ = intern(&c.var_lr);
            let _ = intern(&c.var_ud);
        }
        for e in &dyn_def.eye_controls {
            if !e.label.is_empty() {
                let _ = intern(&e.label);
            }
            if !e.var_l.is_empty() {
                let _ = intern(&e.var_l);
            }
            if !e.var_r.is_empty() {
                let _ = intern(&e.var_r);
            }
            if !e.var_b.is_empty() {
                let _ = intern(&e.var_b);
            }
        }
        for eb in &dyn_def.eyebrow_controls {
            if !eb.label.is_empty() {
                let _ = intern(&eb.label);
            }
        }
        for m in &dyn_def.mouth_controls {
            if !m.label.is_empty() {
                let _ = intern(&m.label);
            }
            if !m.talk_label.is_empty() {
                let _ = intern(&m.talk_label);
            }
        }
        for t in &dyn_def.timeline_tracks {
            let _ = intern(&t.label);
        }
        // Also intern Velvety speedVariables so Velvety reads them in O(1).
        for s in &dyn_def.velvety_strings {
            for v in &s.speed_variables {
                let _ = intern(v);
            }
        }
        for j in &dyn_def.velvety_jellies {
            for v in &j.speed_variables {
                let _ = intern(v);
            }
        }
        for b in &dyn_def.velvety_blooms {
            for v in &b.speed_variables {
                let _ = intern(v);
            }
        }
        for c in &dyn_def.velvety_catenaries {
            for v in &c.speed_variables {
                let _ = intern(v);
            }
        }

        let var_count = var_names.len();
        let base_vars = vec![0.0f32; var_count];
        let transitions = vec![ScalarTransition::new(0.0); var_count];
        let mut is_immediate = vec![false; var_count];
        for name in &dyn_def.immediate_vars {
            if let Some(&id) = var_names.get(name.as_str()) {
                is_immediate[id.0 as usize] = true;
            }
        }
        let effective_vars = vec![0.0f32; var_count];

        // Pre-resolve timeline tracks and timeline name lookup.
        let mut timeline_tracks = Vec::with_capacity(dyn_def.timeline_tracks.len());
        for t in &dyn_def.timeline_tracks {
            let var_id = var_names[t.label.as_str()];
            timeline_tracks.push(ResolvedTimelineTrack {
                var_id,
                kf_start: t.keyframes.start,
                kf_len: t.keyframes.len,
            });
        }
        let mut timeline_lookup = HashMap::with_capacity(emote.timelines.len() * 2);
        for (idx, tl) in emote.timelines.iter().enumerate() {
            timeline_lookup.entry(tl.label.clone()).or_insert(idx);
            if let Some(span) = dyn_def.timeline_spans.get(idx) {
                timeline_lookup
                    .entry(span.normalized_label.clone())
                    .or_insert(idx);
            }
        }

        let mut clamps = Vec::with_capacity(dyn_def.clamps.len());
        for c in &dyn_def.clamps {
            if let (Some(&var_lr), Some(&var_ud)) = (
                var_names.get(c.var_lr.as_str()),
                var_names.get(c.var_ud.as_str()),
            ) {
                clamps.push(ResolvedClamp {
                    var_lr,
                    var_ud,
                    min: c.min,
                    max: c.max,
                    clamp_type: c.clamp_type,
                });
            }
        }

        let mut selectors = Vec::with_capacity(emote.selectors.len());
        for sel in &emote.selectors {
            if let Some(&input_var) = var_names.get(sel.input_var.as_str()) {
                let mut options = Vec::with_capacity(sel.options.len());
                for opt in &sel.options {
                    if let Some(&target_var) = var_names.get(opt.target_var.as_str()) {
                        let ranges = opt.ranges.iter().map(|r| [r.lower, r.upper]).collect();
                        options.push(ResolvedSelectorOption {
                            target_var,
                            off_value: opt.off_value,
                            on_value: opt.on_value,
                            immediate: opt.immediate,
                            ranges,
                        });
                    }
                }
                selectors.push(ResolvedSelector { input_var, options });
            }
        }

        let mut rng = Pcg32::new(0x5EED_E307_A11C_0001);

        let mut eyes = Vec::with_capacity(dyn_def.eye_controls.len());
        for (def_idx, ec) in dyn_def.eye_controls.iter().enumerate() {
            let matched_param = dyn_def
                .blink_params
                .iter()
                .find(|bp| !ec.parameter_id.is_empty() && bp.id == ec.parameter_id);
            let (interval_min, interval_max, close_frames, hold_frames, open_frames) =
                if let Some(bp) = matched_param {
                    (
                        bp.interval_min_frames,
                        bp.interval_max_frames,
                        bp.close_frames,
                        bp.hold_frames,
                        bp.open_frames,
                    )
                } else {
                    let fc = ec.blink_frame_count.max(0.0);
                    (
                        ec.blink_interval_min.max(0.0),
                        ec.blink_interval_max.max(0.0),
                        fc * 0.4,
                        fc * 0.2,
                        fc * 0.4,
                    )
                };
            let blink_target = rng.range_f32(interval_min, interval_max);
            eyes.push(EyeControlRuntime {
                def_idx,
                var_main: var_names.get(ec.label.as_str()).copied(),
                var_l: var_names.get(ec.var_l.as_str()).copied(),
                var_r: var_names.get(ec.var_r.as_str()).copied(),
                var_b: var_names.get(ec.var_b.as_str()).copied(),
                begin_frame: ec.begin_frame,
                end_frame: ec.end_frame,
                trans_main: GraphTransition::new(ec.begin_frame),
                trans_l: GraphTransition::new(ec.begin_frame),
                trans_r: GraphTransition::new(ec.begin_frame),
                interval_min,
                interval_max,
                close_frames,
                hold_frames,
                open_frames,
                blink_enabled: ec.blink_enabled,
                blinking: false,
                blink_timer: 0.0,
                blink_target,
                blink_ratio: 0.0,
                last_preset_idx: None,
            });
        }

        let mut eyebrows = Vec::with_capacity(dyn_def.eyebrow_controls.len());
        for (def_idx, eb) in dyn_def.eyebrow_controls.iter().enumerate() {
            if let Some(&var) = var_names.get(eb.label.as_str()) {
                eyebrows.push(EyebrowControlRuntime {
                    def_idx,
                    var,
                    trans: GraphTransition::new(eb.begin_frame),
                });
            }
        }

        let mut mouths = Vec::with_capacity(dyn_def.mouth_controls.len());
        for mc in &dyn_def.mouth_controls {
            let talk_range = data
                .parameters
                .iter()
                .find(|p| p.enabled && p.id == mc.talk_label)
                .map_or([0.0, 1.0], |p| [p.range_begin, p.range_end]);
            mouths.push(MouthControlRuntime {
                var_shape: var_names.get(mc.label.as_str()).copied(),
                var_talk: var_names.get(mc.talk_label.as_str()).copied(),
                talk_range,
                rms_target: 0.0,
                rms_current: 0.0,
                rms_active: false,
            });
        }

        let max_diff_tracks = dyn_def
            .timeline_spans
            .iter()
            .map(|s| s.tracks.len as usize)
            .max()
            .unwrap_or(0);
        let mut active_timelines = Vec::with_capacity(MAX_ACTIVE_TIMELINES);
        for _ in 0..MAX_ACTIVE_TIMELINES {
            let mut slot = ActiveTimeline::new_empty();
            slot.diff_tracks.reserve(max_diff_tracks);
            active_timelines.push(slot);
        }

        let mut rt = Self {
            var_names,
            base_vars,
            transitions,
            is_immediate,
            effective_vars,
            param_var_ids,
            motion_track_var_ids,
            timeline_tracks,
            timeline_lookup,
            active_timelines,
            clamps,
            selectors,
            eyes,
            eyebrows,
            mouths,
            global_blink_enabled: true,
            rng,
        };

        // Initialize eye/eyebrow/mouth initial begin_frames and selector neutral state (`sub_1402d8810`).
        for (i, ec) in dyn_def.eye_controls.iter().enumerate() {
            if let Some(id) = rt.eyes[i].var_main {
                rt.set_base_immediate(id, ec.begin_frame);
            }
            if let Some(id) = rt.eyes[i].var_l {
                rt.set_base_immediate(id, ec.begin_frame);
            }
            if let Some(id) = rt.eyes[i].var_r {
                rt.set_base_immediate(id, ec.begin_frame);
            }
        }
        for (i, eb) in dyn_def.eyebrow_controls.iter().enumerate() {
            let id = rt.eyebrows[i].var;
            rt.set_base_immediate(id, eb.begin_frame);
        }
        for (i, mc) in dyn_def.mouth_controls.iter().enumerate() {
            if let Some(id) = rt.mouths[i].var_shape {
                rt.set_base_immediate(id, mc.begin_frame);
            }
        }
        rt.recompute_effective(emote);
        rt
    }

    #[inline]
    pub fn find_var(&self, name: &str) -> Option<VarId> {
        self.var_names.get(name).copied()
    }

    fn intern_var(&mut self, name: &str) -> VarId {
        if let Some(&id) = self.var_names.get(name) {
            return id;
        }
        let id = VarId(self.base_vars.len() as u32);
        // Only allocates when caller sets an ad-hoc variable not declared in metadata/motion.
        self.var_names.insert(name.to_owned(), id);
        self.base_vars.push(0.0);
        self.transitions.push(ScalarTransition::new(0.0));
        self.is_immediate.push(false);
        self.effective_vars.push(0.0);
        id
    }

    #[inline]
    fn set_base_immediate(&mut self, id: VarId, value: f32) {
        let idx = id.0 as usize;
        self.base_vars[idx] = value;
        self.transitions[idx].set(value, 0.0, 0.0);
    }

    /// Reads the current effective value of `param_idx` in O(1) with zero hashing.
    #[inline]
    pub fn param_value(&self, param_idx: usize) -> f32 {
        match self.param_var_ids.get(param_idx) {
            Some(&id) => self.effective_vars[id.0 as usize],
            None => 0.0,
        }
    }

    /// Reads the current effective value of a `VarId` in O(1).
    #[inline]
    pub fn var_value(&self, id: VarId) -> f32 {
        self.effective_vars
            .get(id.0 as usize)
            .copied()
            .unwrap_or(0.0)
    }

    /// Reads the current effective value by variable name.
    #[inline]
    pub fn get_variable(&self, name: &str) -> f32 {
        match self.var_names.get(name) {
            Some(&id) => self.effective_vars[id.0 as usize],
            None => 0.0,
        }
    }

    /// Writes a motion-level animated variable track directly by pre-resolved track index.
    #[inline]
    pub fn set_motion_track_value(&mut self, track_global_idx: usize, value: f32) {
        if let Some(&id) = self.motion_track_var_ids.get(track_global_idx) {
            let idx = id.0 as usize;
            self.base_vars[idx] = value;
            self.effective_vars[idx] = value;
            self.transitions[idx].set(value, 0.0, 0.0);
        }
    }

    /// Sets a variable with an optional timed transition (`duration_frames`, `easing`).
    ///
    /// Routes through `eyeControl` / `eyebrowControl` graph transitions, respects `immediateControl`
    /// / `instantVariableList`, and updates selectors & effective values immediately when
    /// `duration_frames <= 0.0`.
    pub fn set_variable_timed(
        &mut self,
        emote: &EmoteMetadata,
        name: &str,
        value: f32,
        duration_frames: f32,
        easing: f32,
    ) {
        let id = self.intern_var(name);
        if self.set_var_id_timed(emote, id, value, duration_frames, easing) {
            self.recompute_effective(emote);
        }
    }

    /// Returns `true` if the variable snapped immediately (requiring `effective_vars` refresh).
    fn set_var_id_timed(
        &mut self,
        emote: &EmoteMetadata,
        id: VarId,
        value: f32,
        duration_frames: f32,
        easing: f32,
    ) -> bool {
        if !value.is_finite() {
            return false;
        }
        let idx = id.0 as usize;
        let eff_dur = if self.is_immediate.get(idx).copied().unwrap_or(false) {
            0.0
        } else {
            duration_frames.max(0.0)
        };

        // Route through `eyeControl` graph transitions (`sub_1402d0dc0` -> `eyeControl`).
        for ec in &mut self.eyes {
            let def = &emote.dynamics.eye_controls[ec.def_idx];
            if ec.var_main == Some(id) {
                ec.trans_main.set(&def.graph, value, eff_dur, easing);
                if eff_dur <= 0.0 {
                    self.base_vars[idx] = ec.trans_main.current;
                    self.transitions[idx].set(ec.trans_main.current, 0.0, 0.0);
                    return true;
                }
                return false;
            }
            if ec.var_l == Some(id) {
                ec.trans_l.set(&def.graph, value, eff_dur, easing);
                if eff_dur <= 0.0 {
                    self.base_vars[idx] = ec.trans_l.current;
                    self.transitions[idx].set(ec.trans_l.current, 0.0, 0.0);
                    return true;
                }
                return false;
            }
            if ec.var_r == Some(id) {
                ec.trans_r.set(&def.graph, value, eff_dur, easing);
                if eff_dur <= 0.0 {
                    self.base_vars[idx] = ec.trans_r.current;
                    self.transitions[idx].set(ec.trans_r.current, 0.0, 0.0);
                    return true;
                }
                return false;
            }
            if ec.var_b == Some(id) {
                self.base_vars[idx] = value;
                self.transitions[idx].set(value, 0.0, 0.0);
                let preset_i = value.round() as i32;
                if ec.last_preset_idx != Some(preset_i) {
                    ec.last_preset_idx = Some(preset_i);
                    if preset_i >= 0
                        && let Some(bp) = emote.dynamics.blink_params.get(preset_i as usize)
                    {
                        ec.apply_blink_param(bp, &mut self.rng);
                    }
                }
                return true;
            }
        }

        // Route through `eyebrowControl` graph transitions (`sub_1402d6460`).
        for eb in &mut self.eyebrows {
            if eb.var == id {
                let def = &emote.dynamics.eyebrow_controls[eb.def_idx];
                eb.trans.set(&def.graph, value, eff_dur, easing);
                if eff_dur <= 0.0 {
                    self.base_vars[idx] = eb.trans.current;
                    self.transitions[idx].set(eb.trans.current, 0.0, 0.0);
                    return true;
                }
                return false;
            }
        }

        // Route mouth shape (`label`, integer selector) immediately (`sub_1402d7690`).
        for mc in &self.mouths {
            if mc.var_shape == Some(id) {
                let snapped = value.trunc();
                self.base_vars[idx] = snapped;
                self.transitions[idx].set(snapped, 0.0, 0.0);
                return true;
            }
        }

        // Standard scalar variable transition (`transitionControl` or direct).
        self.transitions[idx].set(value, eff_dur, easing);
        if eff_dur <= 0.0 {
            self.base_vars[idx] = value;
            return true;
        }
        false
    }

    /// Resets all variables to `0.0` and re-applies neutral selectors.
    pub fn clear_variables(&mut self, emote: &EmoteMetadata) {
        for v in &mut self.base_vars {
            *v = 0.0;
        }
        for t in &mut self.transitions {
            *t = ScalarTransition::new(0.0);
        }
        for ec in &mut self.eyes {
            let def = &emote.dynamics.eye_controls[ec.def_idx];
            ec.trans_main = GraphTransition::new(def.begin_frame);
            ec.trans_l = GraphTransition::new(def.begin_frame);
            ec.trans_r = GraphTransition::new(def.begin_frame);
            ec.last_preset_idx = None;
            if let Some(id) = ec.var_main {
                self.base_vars[id.0 as usize] = def.begin_frame;
            }
            if let Some(id) = ec.var_l {
                self.base_vars[id.0 as usize] = def.begin_frame;
            }
            if let Some(id) = ec.var_r {
                self.base_vars[id.0 as usize] = def.begin_frame;
            }
        }
        for eb in &mut self.eyebrows {
            let def = &emote.dynamics.eyebrow_controls[eb.def_idx];
            eb.trans = GraphTransition::new(def.begin_frame);
            self.base_vars[eb.var.0 as usize] = def.begin_frame;
        }
        for mc in &mut self.mouths {
            mc.rms_target = 0.0;
            mc.rms_current = 0.0;
            mc.rms_active = false;
        }
        self.recompute_effective(emote);
    }

    /// Sets the deterministic RNG seed for automatic blink intervals.
    pub fn set_rng_seed(&mut self, seed: u64) {
        self.rng = Pcg32::new(seed);
        for ec in &mut self.eyes {
            ec.blinking = false;
            ec.blink_timer = 0.0;
            ec.blink_ratio = 0.0;
            ec.blink_target = self.rng.range_f32(ec.interval_min, ec.interval_max);
        }
    }

    /// Enables or disables automatic eye blinking (`setBlinkEnabled`, `0x1402b2ef0`).
    pub fn set_blink_enabled(&mut self, enabled: bool) {
        self.global_blink_enabled = enabled;
        for ec in &mut self.eyes {
            ec.blink_enabled = enabled;
            if !enabled {
                ec.blinking = false;
                ec.blink_ratio = 0.0;
            }
        }
    }

    /// Returns whether automatic eye blinking is enabled.
    #[inline]
    pub fn blink_enabled(&self) -> bool {
        self.global_blink_enabled
    }

    /// Sets the target audio RMS lip-sync level in `[0.0, 1.0]`.
    pub fn set_mouth_level(&mut self, level: f32) {
        let clamped = if level.is_finite() {
            level.clamp(0.0, 1.0)
        } else {
            0.0
        };
        for mc in &mut self.mouths {
            mc.rms_target = clamped;
            if clamped > 0.0 {
                mc.rms_active = true;
            }
        }
    }

    /// Returns the current smoothed lip-sync level in `[0.0, 1.0]`.
    #[inline]
    pub fn mouth_level(&self) -> f32 {
        self.mouths.first().map_or(0.0, |m| m.rms_current)
    }

    /// Looks up a timeline index by exact or fullwidth-normalized label (`sub_1402d32f0`).
    pub fn find_timeline(&self, name: &str) -> Option<usize> {
        if let Some(&idx) = self.timeline_lookup.get(name) {
            return Some(idx);
        }
        let norm = normalize_emote_label(name);
        self.timeline_lookup.get(&norm).copied()
    }

    /// Starts playing an E-mote timeline (`playTimeline`, `sub_1402ccc90`).
    ///
    /// Returns `true` if the timeline exists and was started.
    pub fn play_timeline(
        &mut self,
        emote: &EmoteMetadata,
        name: &str,
        flags: TimelinePlayFlags,
    ) -> bool {
        let Some(tl_idx) = self.find_timeline(name) else {
            return false;
        };
        let tl_def = &emote.timelines[tl_idx];
        let is_diff = tl_def.diff || flags.contains(TimelinePlayFlags::DIFFERENCE);

        // Non-parallel main timelines stop any existing main timelines (`sub_1402ccc90`).
        if !is_diff && !flags.contains(TimelinePlayFlags::PARALLEL) {
            for slot in &mut self.active_timelines {
                if slot.active && !slot.is_diff {
                    slot.active = false;
                }
            }
        }

        // Reuse existing slot if the same timeline is already active, else take first free slot.
        let slot_idx = self
            .active_timelines
            .iter()
            .position(|s| s.active && s.timeline_idx == tl_idx)
            .or_else(|| self.active_timelines.iter().position(|s| !s.active));

        let Some(slot_idx) = slot_idx else {
            return false;
        };

        let span = &emote.dynamics.timeline_spans[tl_idx];
        let track_range = span.tracks.as_range();
        let slot = &mut self.active_timelines[slot_idx];
        slot.active = true;
        slot.timeline_idx = tl_idx;
        slot.is_diff = is_diff;
        slot.time = 0.0;
        slot.prev_time = -1.0;
        slot.first_step = true;
        slot.blend_ratio = ScalarTransition::new(1.0);
        slot.auto_stop_on_fade = false;

        if is_diff {
            slot.diff_tracks.clear();
            for tr in &self.timeline_tracks[track_range] {
                slot.diff_tracks.push(DiffTrackState {
                    var_id: tr.var_id.0,
                    has_value: false,
                    trans: ScalarTransition::new(0.0),
                });
            }
        }

        // Apply frame-0 keyframes immediately so static pose timelines (`last_time < 0`) take
        // effect even before the next `advance()`.
        self.apply_timeline_initial_frame(emote, slot_idx);
        self.recompute_effective(emote);
        true
    }

    /// Stops an active timeline by name (`stopTimeline`, `sub_1402d2ab0`).
    pub fn stop_timeline(&mut self, emote: &EmoteMetadata, name: &str) -> bool {
        let Some(tl_idx) = self.find_timeline(name) else {
            return false;
        };
        let mut stopped = false;
        for slot in &mut self.active_timelines {
            if slot.active && slot.timeline_idx == tl_idx {
                slot.active = false;
                stopped = true;
            }
        }
        if stopped {
            self.recompute_effective(emote);
        }
        stopped
    }

    /// Stops every active E-mote timeline.
    pub fn stop_all_timelines(&mut self, emote: &EmoteMetadata) {
        for slot in &mut self.active_timelines {
            slot.active = false;
        }
        self.recompute_effective(emote);
    }

    /// Returns `true` if the named timeline is currently playing.
    pub fn is_timeline_playing(&self, name: &str) -> bool {
        let Some(tl_idx) = self.find_timeline(name) else {
            return false;
        };
        self.active_timelines
            .iter()
            .any(|s| s.active && s.timeline_idx == tl_idx)
    }

    /// Sets or transitions the blend ratio of an active differential timeline
    /// (`setTimelineBlendRatio`, `sub_1402cf300`).
    pub fn set_timeline_blend_ratio(
        &mut self,
        emote: &EmoteMetadata,
        name: &str,
        ratio: f32,
        duration_frames: f32,
        easing: f32,
    ) -> bool {
        let Some(tl_idx) = self.find_timeline(name) else {
            return false;
        };
        let clamped = if ratio.is_finite() {
            ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut found = false;
        for slot in &mut self.active_timelines {
            if slot.active && slot.timeline_idx == tl_idx {
                slot.blend_ratio.set(clamped, duration_frames, easing);
                slot.auto_stop_on_fade = false;
                found = true;
            }
        }
        if found && duration_frames <= 0.0 {
            self.recompute_effective(emote);
        }
        found
    }

    /// Returns the current blend ratio of an active timeline, or `0.0` if inactive.
    pub fn timeline_blend_ratio(&self, name: &str) -> f32 {
        let Some(tl_idx) = self.find_timeline(name) else {
            return 0.0;
        };
        self.active_timelines
            .iter()
            .find(|s| s.active && s.timeline_idx == tl_idx)
            .map_or(0.0, |s| s.blend_ratio.current)
    }

    /// Starts (if not already running) and fades in a differential timeline from `0.0` to `1.0`
    /// (`fadeInTimeline`, `sub_1402c0140`).
    pub fn fade_in_timeline(
        &mut self,
        emote: &EmoteMetadata,
        name: &str,
        duration_frames: f32,
        easing: f32,
    ) -> bool {
        let Some(tl_idx) = self.find_timeline(name) else {
            return false;
        };
        if !self
            .active_timelines
            .iter()
            .any(|s| s.active && s.timeline_idx == tl_idx)
        {
            if !self.play_timeline(
                emote,
                name,
                TimelinePlayFlags::PARALLEL.with(TimelinePlayFlags::DIFFERENCE),
            ) {
                return false;
            }
            for slot in &mut self.active_timelines {
                if slot.active && slot.timeline_idx == tl_idx {
                    slot.blend_ratio = ScalarTransition::new(0.0);
                }
            }
        }
        for slot in &mut self.active_timelines {
            if slot.active && slot.timeline_idx == tl_idx {
                slot.blend_ratio.set(1.0, duration_frames, easing);
                slot.auto_stop_on_fade = false;
            }
        }
        if duration_frames <= 0.0 {
            self.recompute_effective(emote);
        }
        true
    }

    /// Fades an active timeline out to `0.0` and stops it automatically on completion
    /// (`fadeOutTimeline`, `sub_1402c03b0`).
    pub fn fade_out_timeline(
        &mut self,
        emote: &EmoteMetadata,
        name: &str,
        duration_frames: f32,
        easing: f32,
    ) -> bool {
        let Some(tl_idx) = self.find_timeline(name) else {
            return false;
        };
        let mut found = false;
        for slot in &mut self.active_timelines {
            if slot.active && slot.timeline_idx == tl_idx {
                if duration_frames <= 0.0 {
                    slot.active = false;
                } else {
                    slot.blend_ratio.set(0.0, duration_frames, easing);
                    slot.auto_stop_on_fade = true;
                }
                found = true;
            }
        }
        if found && duration_frames <= 0.0 {
            self.recompute_effective(emote);
        }
        found
    }

    /// Snaps all active transitions, graph interpolations, and timeline fades immediately
    /// (`skip`, `sub_1402d1890`).
    pub fn skip(&mut self, emote: &EmoteMetadata) {
        for (idx, tr) in self.transitions.iter_mut().enumerate() {
            tr.skip();
            self.base_vars[idx] = tr.current;
        }
        for ec in &mut self.eyes {
            ec.trans_main.skip();
            ec.trans_l.skip();
            ec.trans_r.skip();
            if let Some(id) = ec.var_main {
                self.base_vars[id.0 as usize] = ec.trans_main.current;
            }
            if let Some(id) = ec.var_l {
                self.base_vars[id.0 as usize] = ec.trans_l.current;
            }
            if let Some(id) = ec.var_r {
                self.base_vars[id.0 as usize] = ec.trans_r.current;
            }
        }
        for eb in &mut self.eyebrows {
            eb.trans.skip();
            self.base_vars[eb.var.0 as usize] = eb.trans.current;
        }
        for mc in &mut self.mouths {
            mc.rms_current = mc.rms_target;
        }
        for slot in &mut self.active_timelines {
            if !slot.active {
                continue;
            }
            slot.blend_ratio.skip();
            if slot.auto_stop_on_fade {
                slot.active = false;
                continue;
            }
            for dt in &mut slot.diff_tracks {
                dt.trans.skip();
            }
        }
        self.recompute_effective(emote);
    }

    /// Advances all E-mote dynamics by `dt_frames` (in 60 Hz frame units) using stable `<= 1.0`
    /// frame sub-steps (`sub_1402d36f0`). Performs **zero heap allocations**.
    pub fn step(&mut self, emote: &EmoteMetadata, dt_frames: f32) {
        if !dt_frames.is_finite() || dt_frames <= 0.0 {
            return;
        }
        let mut remaining = dt_frames.min(600.0);
        while remaining > 0.0 {
            let sub_dt = remaining.min(1.0);
            remaining -= sub_dt;
            self.step_sub(emote, sub_dt);
        }
    }

    fn step_sub(&mut self, emote: &EmoteMetadata, dt: f32) {
        // 1. Step active timelines (main & diff) (`sub_1402cda80`).
        for slot_idx in 0..self.active_timelines.len() {
            if !self.active_timelines[slot_idx].active {
                continue;
            }
            self.step_timeline_slot(emote, slot_idx, dt);
        }

        // 2. Step scalar variable transitions (`sub_1402d8010`).
        for (idx, tr) in self.transitions.iter_mut().enumerate() {
            if tr.active {
                tr.step(dt);
                self.base_vars[idx] = tr.current;
            }
        }

        // 3. Step eye controls & automatic blink (`sub_1402d6ae0`).
        for ec in &mut self.eyes {
            ec.step(dt, &mut self.rng);
            if let Some(id) = ec.var_main {
                self.base_vars[id.0 as usize] = ec.trans_main.current;
            }
            if let Some(id) = ec.var_l {
                self.base_vars[id.0 as usize] = ec.trans_l.current;
            }
            if let Some(id) = ec.var_r {
                self.base_vars[id.0 as usize] = ec.trans_r.current;
            }
        }

        // 4. Step eyebrow controls (`sub_1402d6460`).
        for eb in &mut self.eyebrows {
            eb.trans.step(dt);
            self.base_vars[eb.var.0 as usize] = eb.trans.current;
        }

        // 5. Step mouth RMS smoothing (`sub_1402d7690` + audio lip-sync).
        for mc in &mut self.mouths {
            if mc.rms_active {
                // Fast attack (0.45/frame), smooth release (0.25/frame) at 60 Hz.
                let alpha = if mc.rms_target > mc.rms_current {
                    (1.0 - (-0.6 * dt).exp()).clamp(0.0, 1.0)
                } else {
                    (1.0 - (-0.3 * dt).exp()).clamp(0.0, 1.0)
                };
                mc.rms_current += (mc.rms_target - mc.rms_current) * alpha;
                if mc.rms_target <= 0.0 && mc.rms_current < 1e-3 {
                    mc.rms_current = 0.0;
                    mc.rms_active = false;
                }
            }
        }

        // 6. Combine base + diff timelines + blink + mouth RMS + clamp + selectors.
        self.recompute_effective(emote);
    }

    fn apply_timeline_initial_frame(&mut self, emote: &EmoteMetadata, slot_idx: usize) {
        let tl_idx = self.active_timelines[slot_idx].timeline_idx;
        let is_diff = self.active_timelines[slot_idx].is_diff;
        let last_time = emote.timelines[tl_idx].last_time;
        let span = &emote.dynamics.timeline_spans[tl_idx];
        let track_start = span.tracks.start as usize;
        let track_len = span.tracks.len as usize;
        let kfs_all = &emote.dynamics.timeline_keyframes;

        for rel in 0..track_len {
            let tr = self.timeline_tracks[track_start + rel];
            let kfs = &kfs_all[tr.kf_start as usize..(tr.kf_start + tr.kf_len) as usize];
            if kfs.is_empty() {
                continue;
            }
            if is_diff {
                // Static pose diff timeline or frame-0 keyframe.
                if let Some(kf0) = kfs.first()
                    && kf0.time <= 0.0
                {
                    let dtr = &mut self.active_timelines[slot_idx].diff_tracks[rel];
                    if kf0.empty {
                        dtr.has_value = false;
                    } else {
                        dtr.has_value = true;
                        dtr.trans.set(kf0.value, 0.0, 0.0);
                        // Queue transition toward keyframe 1 if present.
                        if let Some(kf1) = kfs.get(1)
                            && !kf1.empty
                            && kf1.time > kf0.time
                        {
                            let dur = (kf1.time - kf0.time).max(0.0);
                            dtr.trans.set(kf1.value, dur, kf0.easing);
                        }
                    }
                }
            } else if let Some(kf0) = kfs.first()
                && kf0.time <= 0.0
                && !kf0.empty
            {
                let var_id = tr.var_id;
                self.set_var_id_timed(emote, var_id, kf0.value, 0.0, 0.0);
                if let Some(kf1) = kfs.get(1)
                    && !kf1.empty
                    && kf1.time > kf0.time
                {
                    let dur = (kf1.time - kf0.time - 1.0).max(0.0);
                    self.set_var_id_timed(emote, var_id, kf1.value, dur, kf0.easing);
                }
            }
        }

        // Static pose main timeline (`last_time < 0.0`) finishes immediately after applying frame 0
        // (differential static timelines remain active until stopped/faded out).
        if !is_diff && last_time < 0.0 {
            self.active_timelines[slot_idx].active = false;
        }
    }

    fn step_timeline_slot(&mut self, emote: &EmoteMetadata, slot_idx: usize, dt: f32) {
        let tl_idx = self.active_timelines[slot_idx].timeline_idx;
        let is_diff = self.active_timelines[slot_idx].is_diff;
        let tl_def = &emote.timelines[tl_idx];
        let span = &emote.dynamics.timeline_spans[tl_idx];

        // Step blend_ratio fade transition.
        if self.active_timelines[slot_idx].blend_ratio.active {
            let done = self.active_timelines[slot_idx].blend_ratio.step(dt);
            if done && self.active_timelines[slot_idx].auto_stop_on_fade {
                self.active_timelines[slot_idx].active = false;
                return;
            }
        }

        // Static differential timeline (`last_time < 0.0`): stays active with constant values.
        if tl_def.last_time < 0.0 {
            return;
        }

        let prev_time = self.active_timelines[slot_idx].time;
        let mut next_time = prev_time + dt;
        let mut wrapped = false;

        let loop_begin = span.loop_begin;
        let loop_end = if span.loop_end > loop_begin {
            span.loop_end
        } else {
            tl_def.last_time
        };

        if loop_begin >= 0.0 && loop_end > loop_begin {
            if next_time >= loop_end {
                let loop_span = (loop_end - loop_begin).max(f32::EPSILON);
                next_time = loop_begin + (next_time - loop_begin).rem_euclid(loop_span);
                wrapped = true;
            }
        } else if next_time >= tl_def.last_time {
            next_time = tl_def.last_time;
        }

        let track_start = span.tracks.start as usize;
        let track_len = span.tracks.len as usize;
        let kfs_all = &emote.dynamics.timeline_keyframes;

        if is_diff {
            // Advance per-track transitions and trigger any crossed keyframes (`sub_1402cddc0`).
            for rel in 0..track_len {
                let tr = self.timeline_tracks[track_start + rel];
                let kfs = &kfs_all[tr.kf_start as usize..(tr.kf_start + tr.kf_len) as usize];
                let dtr = &mut self.active_timelines[slot_idx].diff_tracks[rel];
                if dtr.has_value && dtr.trans.active {
                    dtr.trans.step(dt);
                }
                if kfs.is_empty() {
                    continue;
                }
                if wrapped {
                    apply_diff_track_at_time(kfs, next_time, dtr);
                } else {
                    trigger_diff_track_span(kfs, prev_time, next_time, dtr);
                }
            }
        } else {
            // Main timeline: trigger crossed keyframes onto base variables (`sub_1402cda80`).
            for rel in 0..track_len {
                let tr = self.timeline_tracks[track_start + rel];
                let kfs = &kfs_all[tr.kf_start as usize..(tr.kf_start + tr.kf_len) as usize];
                if kfs.is_empty() {
                    continue;
                }
                if wrapped {
                    if let Some(sample) = sample_main_keyframe_at_time(kfs, next_time) {
                        self.set_var_id_timed(emote, tr.var_id, sample.current, 0.0, 0.0);
                        if let Some(next) = sample.next {
                            self.set_var_id_timed(
                                emote,
                                tr.var_id,
                                next.value,
                                next.duration,
                                next.easing,
                            );
                        }
                    }
                } else {
                    for (ki, kf) in kfs.iter().enumerate() {
                        if kf.time > prev_time && kf.time <= next_time && !kf.empty {
                            self.set_var_id_timed(emote, tr.var_id, kf.value, 0.0, 0.0);
                            if let Some(next_kf) = kfs.get(ki + 1)
                                && !next_kf.empty
                                && next_kf.time > kf.time
                            {
                                let dur = (next_kf.time - kf.time - 1.0).max(0.0);
                                self.set_var_id_timed(
                                    emote,
                                    tr.var_id,
                                    next_kf.value,
                                    dur,
                                    kf.easing,
                                );
                            }
                        }
                    }
                }
            }
        }

        self.active_timelines[slot_idx].prev_time = prev_time;
        self.active_timelines[slot_idx].time = next_time;
        self.active_timelines[slot_idx].first_step = false;

        // Non-looping timelines stop at `last_time` (main timelines stop immediately; diff
        // timelines stay held at their final value unless faded out or explicitly stopped).
        if !is_diff && loop_begin < 0.0 && next_time >= tl_def.last_time {
            self.active_timelines[slot_idx].active = false;
        }
    }

    /// Recomputes `effective_vars` from `base_vars`, active diff timelines, blink overlay, mouth
    /// RMS lip-sync, 2D `clampControl`, and `selectorControl` (`sub_1402bbd60`, `sub_1402ce2a0`,
    /// `sub_1402d6970`, `sub_1402ce4b0`, `sub_1402d8c20`). Zero heap allocations.
    pub fn recompute_effective(&mut self, _emote: &EmoteMetadata) {
        // 1. Copy base variables.
        self.effective_vars.copy_from_slice(&self.base_vars);

        // 2. Mix active differential timelines additively (`effective += track * blend_ratio`,
        //    `sub_1402bbd60` + `sub_1402ce2a0`).
        for slot in &self.active_timelines {
            if !slot.active || !slot.is_diff {
                continue;
            }
            let ratio = slot.blend_ratio.current;
            if ratio <= 0.0 {
                continue;
            }
            for dtr in &slot.diff_tracks {
                if dtr.has_value {
                    let idx = dtr.var_id as usize;
                    if let Some(dst) = self.effective_vars.get_mut(idx) {
                        *dst += dtr.trans.current * ratio;
                    }
                }
            }
        }

        // 3. Overlay automatic blink onto eye openness variables (`sub_1402d6970`).
        for ec in &self.eyes {
            if !ec.blink_enabled || ec.blink_ratio <= 0.0 {
                continue;
            }
            if let Some(id) = ec.var_main {
                let idx = id.0 as usize;
                self.effective_vars[idx] = ec.apply_blink_to_value(self.effective_vars[idx]);
            }
            if let Some(id) = ec.var_l {
                let idx = id.0 as usize;
                self.effective_vars[idx] = ec.apply_blink_to_value(self.effective_vars[idx]);
            }
            if let Some(id) = ec.var_r {
                let idx = id.0 as usize;
                self.effective_vars[idx] = ec.apply_blink_to_value(self.effective_vars[idx]);
            }
        }

        // 4. Overlay audio RMS lip-sync onto `mouthControl.talkLabel` without breaking timeline
        //    lip-sync (takes max magnitude along the talk range when RMS is active).
        for mc in &self.mouths {
            if mc.rms_active
                && let Some(id) = mc.var_talk
            {
                let idx = id.0 as usize;
                let rms_val = mc.talk_range[0]
                    + (mc.talk_range[1] - mc.talk_range[0]) * mc.rms_current.clamp(0.0, 1.0);
                let cur = self.effective_vars[idx];
                self.effective_vars[idx] = if mc.talk_range[1] >= mc.talk_range[0] {
                    cur.max(rms_val)
                } else {
                    cur.min(rms_val)
                };
            }
        }

        // 5. Apply paired 2D LR/UD clamps (`sub_1402ce4b0`).
        for c in &self.clamps {
            let lr_idx = c.var_lr.0 as usize;
            let ud_idx = c.var_ud.0 as usize;
            let (clamped_lr, clamped_ud) = apply_clamp_2d(
                self.effective_vars[lr_idx],
                self.effective_vars[ud_idx],
                c.min,
                c.max,
                c.clamp_type,
            );
            self.effective_vars[lr_idx] = clamped_lr;
            self.effective_vars[ud_idx] = clamped_ud;
        }

        // 6. Apply selector controllers (`selectorControl` + `customSelectorList`, `sub_1402d8c20`).
        for sel in &self.selectors {
            let val = self.effective_vars[sel.input_var.0 as usize].round() as i32;
            for opt in &sel.options {
                let matched = opt.ranges.iter().any(|r| r[0] <= val && val <= r[1]);
                let out = if matched { opt.on_value } else { opt.off_value };
                let _ = opt.immediate;
                self.effective_vars[opt.target_var.0 as usize] = out;
            }
        }
    }
}

fn apply_diff_track_at_time(kfs: &[EmoteTimelineKeyframe], time: f32, dtr: &mut DiffTrackState) {
    let idx = kfs.partition_point(|k| k.time <= time);
    if idx == 0 {
        dtr.has_value = false;
        return;
    }
    let kf = kfs[idx - 1];
    if kf.empty {
        dtr.has_value = false;
        return;
    }
    dtr.has_value = true;
    if let Some(next_kf) = kfs.get(idx)
        && !next_kf.empty
        && next_kf.time > kf.time
    {
        let dur = next_kf.time - kf.time;
        let elapsed = (time - kf.time).clamp(0.0, dur);
        let u = (elapsed / dur).clamp(0.0, 1.0);
        let e = evaluate_emote_easing(kf.easing, u);
        let cur = kf.value + (next_kf.value - kf.value) * e;
        dtr.trans = ScalarTransition {
            current: cur,
            start: kf.value,
            target: next_kf.value,
            elapsed,
            duration: dur,
            easing: kf.easing,
            active: elapsed < dur,
        };
    } else {
        dtr.trans.set(kf.value, 0.0, 0.0);
    }
}

fn trigger_diff_track_span(
    kfs: &[EmoteTimelineKeyframe],
    prev_time: f32,
    next_time: f32,
    dtr: &mut DiffTrackState,
) {
    for (ki, kf) in kfs.iter().enumerate() {
        if kf.time > prev_time && kf.time <= next_time {
            if kf.empty {
                dtr.has_value = false;
            } else {
                dtr.has_value = true;
                dtr.trans.set(kf.value, 0.0, 0.0);
                if let Some(next_kf) = kfs.get(ki + 1)
                    && !next_kf.empty
                    && next_kf.time > kf.time
                {
                    let dur = (next_kf.time - kf.time).max(0.0);
                    dtr.trans.set(next_kf.value, dur, kf.easing);
                }
            }
        }
    }
}

struct MainKeyframeNext {
    value: f32,
    duration: f32,
    easing: f32,
}

struct MainKeyframeSample {
    current: f32,
    next: Option<MainKeyframeNext>,
}

fn sample_main_keyframe_at_time(
    kfs: &[EmoteTimelineKeyframe],
    time: f32,
) -> Option<MainKeyframeSample> {
    let idx = kfs.partition_point(|k| k.time <= time);
    if idx == 0 {
        return None;
    }
    let kf = kfs[idx - 1];
    if kf.empty {
        return None;
    }
    if let Some(next_kf) = kfs.get(idx)
        && !next_kf.empty
        && next_kf.time > kf.time
    {
        let span = next_kf.time - kf.time;
        let u = ((time - kf.time) / span).clamp(0.0, 1.0);
        let cur = kf.value + (next_kf.value - kf.value) * evaluate_emote_easing(kf.easing, u);
        let rem_dur = (next_kf.time - time - 1.0).max(0.0);
        Some(MainKeyframeSample {
            current: cur,
            next: Some(MainKeyframeNext {
                value: next_kf.value,
                duration: rem_dur,
                easing: kf.easing,
            }),
        })
    } else {
        Some(MainKeyframeSample {
            current: kf.value,
            next: None,
        })
    }
}
