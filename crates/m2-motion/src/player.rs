//! Timeline evaluator, layer hierarchy solver, bicubic Bezier FFD deformer, and
//! [`MotionPlayer`] state machine for M2LIB `MMotion` and E-mote 3.03 rigs.
//!
//! Verified against `sgre_steam.exe`:
//! - `sub_14050cea0`: keyframe bracketing, `ti` quantization, per-channel easing, opacity/color
//!   interpolation, and Bezier patch blending
//! - `sub_14050d7b0` & `sub_14050ffb0`: `transformOrder` 2x2 matrix composition, `inheritMask`
//!   propagation, 2x color modulation (`>> 7`), and `LayerType::Clip` scissor intersection
//! - `sub_140529480`: shortest-arc vs linear degree angle interpolation (`360.0` / `180.0`)
//! - `sub_140529790`: curved chord-space translation path (`content.cp`)
//! - `sub_1405295c0`: 256-step packed RGBA color interpolation
//! - `sub_140516b70`: `parameterize` variable-to-frame mapping (`discretization`, clamp, scale)
//! - `sub_140521fe0`, `sub_140526ec0`, `sub_1405273b0`, `sub_140555ab0`, `sub_14053f9e0`: 4x4
//!   bicubic Bezier FFD lattice projection (`M_patch^{-1}` + Bernstein tensor evaluation)
//! - `sub_140525830`: `LayerType::Shape` marker/hit-test geometry (`point`, `circle`, `rect`, `quad`)
//!
//! All scratch state is kept inside reusable `Vec` pools on [`MotionPlayer`] so steady-state
//! `advance` + `evaluate` calls perform **zero heap allocations**.

use core::f32::consts::PI;
use std::collections::{BTreeMap, HashMap};

use crate::draw::{BlendMode, DrawList, MaskOp, Rect2D, Vertex2D};
use crate::emote::{EmoteRuntime, TimelinePlayFlags};
use crate::error::{Error, Result};
use crate::model::{
    CoordPath, Keyframe, KeyframeKind, LayerDef, LayerType, MotionData, MotionDef, MotionKind,
    ShapeType, StencilType, TransformOp, inherit_mask,
};
use crate::velvety::VelvetyRuntime;

/// Degree-to-radian conversion constant (`*(float*)0x1405ff3f4` in `sub_14050ffb0`).
const DEG_TO_RAD: f32 = PI / 180.0;

/// Maximum nested `LayerType::Motion` recursion depth to guard against cyclic motion references.
const MAX_NESTED_DEPTH: usize = 16;

/// Maximum stacked ancestor FFD patches active simultaneously during evaluation.
const MAX_FFD_STACK: usize = 8;

/// Playback flags accepted by [`MotionPlayer::play`] (matching M2LIB constants at `0x1405fb100`).
///
/// `Copy` because it is a compact `u32` bitmask.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Hash)]
pub struct PlayFlags(u32);

impl PlayFlags {
    /// Default playback: restart from frame 0, honour the motion's authored `loopTime`.
    pub const NONE: Self = Self(0);
    /// Force restart even if the same motion is already playing (`FORCE`).
    pub const FORCE: Self = Self(1 << 0);
    /// Loop continuously even if the motion's `loopTime` is negative (loops back to 0).
    pub const LOOP: Self = Self(1 << 1);
    /// Play once and stop at `lastTime` even if the motion's `loopTime >= 0`.
    pub const ONCE: Self = Self(1 << 2);
    /// Start paused at frame 0 (requires manual `set_frame` or `set_playing(true)`).
    pub const PAUSED: Self = Self(1 << 3);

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

/// Per-layer runtime override set through [`MotionLayerSetter`].
///
/// `Copy` because all fields are compact primitives.
#[derive(Debug, Copy, Clone, PartialEq)]
struct LayerOverride {
    visible: bool,
    branch_visible: bool,
    coord_offset: [f32; 2],
    flip_xor: [bool; 2],
    angle_offset_deg: f32,
    zoom_mul: [f32; 2],
    slant_offset: [f32; 2],
    opacity_mul: f32,
    color_mul: [f32; 4],
    color_add: [f32; 4],
}

impl Default for LayerOverride {
    fn default() -> Self {
        Self {
            visible: true,
            branch_visible: true,
            coord_offset: [0.0, 0.0],
            flip_xor: [false, false],
            angle_offset_deg: 0.0,
            zoom_mul: [1.0, 1.0],
            slant_offset: [0.0, 0.0],
            opacity_mul: 1.0,
            color_mul: [1.0, 1.0, 1.0, 1.0],
            color_add: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Active 4x4 bicubic Bezier FFD lattice in world space (`sub_140526ec0`, `sub_1405273b0`).
///
/// `Copy` because it consists of a 2x3 inverse matrix and 16 world-space 2D control points.
#[derive(Debug, Copy, Clone)]
struct ActiveFfd {
    /// Inverse domain matrix mapping world `(x, y)` back into `[0, 1] x [0, 1]` patch space.
    inv_domain: [f32; 6],
    /// 4x4 bicubic Bezier control points transformed into world space.
    world_cp: [[f32; 2]; 16],
}

impl ActiveFfd {
    /// Constructs an [`ActiveFfd`] from a 2x3 domain matrix and normalized `[0, 1]` patch points.
    /// Returns `None` if the domain matrix is singular (near-zero determinant).
    fn from_domain(domain: [f32; 6], patch: &[[f32; 2]; 16]) -> Option<Self> {
        let inv_domain = invert_2x3(domain)?;
        let mut world_cp = [[0.0f32; 2]; 16];
        for (dst, &[bx, by]) in world_cp.iter_mut().zip(patch.iter()) {
            dst[0] = domain[0] * bx + domain[1] * by + domain[2];
            dst[1] = domain[3] * bx + domain[4] * by + domain[5];
        }
        Some(Self {
            inv_domain,
            world_cp,
        })
    }

    /// Deforms a world-space point `[wx, wy]` through this 4x4 bicubic Bezier surface
    /// (`sub_140555ab0` -> `sub_14053f9e0`).
    #[inline]
    fn deform_point(&self, p: [f32; 2]) -> [f32; 2] {
        let u = self.inv_domain[0] * p[0] + self.inv_domain[1] * p[1] + self.inv_domain[2];
        let v = self.inv_domain[3] * p[0] + self.inv_domain[4] * p[1] + self.inv_domain[5];
        if !u.is_finite() || !v.is_finite() {
            return p;
        }
        let bu = bernstein3(u);
        let bv = bernstein3(v);
        let mut ox = 0.0f32;
        let mut oy = 0.0f32;
        for (j, &bvj) in bv.iter().enumerate() {
            let row = j * 4;
            let mut rx = 0.0f32;
            let mut ry = 0.0f32;
            for (i, &bui) in bu.iter().enumerate() {
                let cp = self.world_cp[row + i];
                rx += bui * cp[0];
                ry += bui * cp[1];
            }
            ox += bvj * rx;
            oy += bvj * ry;
        }
        if ox.is_finite() && oy.is_finite() {
            [ox, oy]
        } else {
            p
        }
    }
}

/// Cached per-layer evaluated state for one frame (stored in flat scratch pool on [`MotionPlayer`]).
///
/// `Copy` so resetting or copying slots is a plain bitwise move.
#[derive(Debug, Copy, Clone)]
struct EvalLayerState {
    active: bool,
    visible: bool,
    branch_visible: bool,
    /// Evaluated local parameters (retained for partial `inheritMask` and `MotionLayerGetter`).
    flip: [bool; 2],
    angle_deg: f32,
    zoom: [f32; 2],
    slant: [f32; 2],
    /// Evaluated world 2x2 linear matrix `[m00, m01, m10, m11]`.
    mat: [f32; 4],
    /// Evaluated world position `[x, y, z]`.
    pos: [f32; 3],
    /// Effective opacity in `[0.0, 255.0]`.
    opacity: f32,
    /// Inherited color tint (`0xRR_GG_BB_AA`, 2x color modulation where `0x80` = 1.0).
    color_tint: u32,
    /// Extra additive color from `MotionLayerSetter`.
    color_add: [f32; 4],
    /// Extra multiplicative color from `MotionLayerSetter`.
    color_mul: [f32; 4],
    /// Active scissor clip rect inherited from ancestor `LayerType::Clip` layers.
    clip_rect: Option<Rect2D>,
    /// Index into `MotionPlayer::ffd_pool` if this layer provides an FFD patch to children.
    child_ffd_idx: Option<u16>,
    /// Computed screen-space AABB for `get_layer_bounds` / `MotionLayerGetter::bounds`.
    bounds: Option<Rect2D>,
}

impl Default for EvalLayerState {
    fn default() -> Self {
        Self {
            active: false,
            visible: false,
            branch_visible: false,
            flip: [false, false],
            angle_deg: 0.0,
            zoom: [1.0, 1.0],
            slant: [0.0, 0.0],
            mat: [1.0, 0.0, 0.0, 1.0],
            pos: [0.0, 0.0, 0.0],
            opacity: 255.0,
            color_tint: 0x8080_80ff,
            color_add: [0.0; 4],
            color_mul: [1.0; 4],
            clip_rect: None,
            child_ffd_idx: None,
            bounds: None,
        }
    }
}

/// Interpolated keyframe sample for one layer at the current evaluation time.
#[derive(Debug, Copy, Clone)]
struct SampledFrame {
    icon_idx: Option<u32>,
    nested_motion_idx: Option<u32>,
    nested_time_offset: f32,
    keyframe_start_time: f32,
    origin: [f32; 2],
    coord: [f32; 3],
    flip: [bool; 2],
    angle_deg: f32,
    zoom: [f32; 2],
    slant: [f32; 2],
    opacity: f32,
    colors: [u32; 4],
    uniform_color: bool,
    color_weight: u32,
    blend: BlendMode,
    raw_bm: u16,
    bezier_patch: Option<[[f32; 2]; 16]>,
    mask_wipe: Option<[f32; 2]>,
}

/// Parent transform/style context passed down when recursing into a nested [`LayerType::Motion`].
#[derive(Copy, Clone)]
struct ParentContext {
    mat: [f32; 4],
    pos: [f32; 3],
    opacity: f32,
    color_tint: u32,
    color_mul: [f32; 4],
    color_add: [f32; 4],
    clip_rect: Option<Rect2D>,
    ffd_count: usize,
    ffd_indices: [u16; MAX_FFD_STACK],
}

impl ParentContext {
    fn root(scale: f32, mirror: bool) -> Self {
        let sx = if mirror { -scale } else { scale };
        Self {
            mat: [sx, 0.0, 0.0, scale],
            pos: [0.0, 0.0, 0.0],
            opacity: 255.0,
            color_tint: 0x8080_80ff,
            color_mul: [1.0; 4],
            color_add: [0.0; 4],
            clip_rect: None,
            ffd_count: 0,
            ffd_indices: [0; MAX_FFD_STACK],
        }
    }
}

/// Evaluation pass depth controlling how much work `eval_motion_recursive` performs.
///
/// `Copy` because it is a fieldless enum.
#[derive(Copy, Clone, PartialEq, Eq)]
enum EvalMode {
    /// Emit geometry into `DrawList`, compute bounds, apply FFD, and record Velvety anchors.
    FullDraw,
    /// Compute world transforms and layer bounds (skipping `DrawList` emission).
    BoundsOnly,
    /// Compute world transforms and record Velvety anchors only (skipping vertex loops & FFD).
    AnchorsOnly,
}

/// Scratch entry recording per-layer sampled draw data between Pass 1 (forward transform
/// evaluation) and Pass 2 (reverse priority draw emission, `sgre_steam.exe` `sub_14050bf90`).
///
/// `Copy` because all fields are compact primitives reused inside `MotionPlayer::draw_scratch`.
#[derive(Debug, Copy, Clone)]
struct EvalDrawSlot {
    active: bool,
    layer_time: f32,
    sample: SampledFrame,
    /// Relative index of the nearest ancestor mask owner (`StencilComposite` or `Obj(WriteMask)`)
    /// in this motion, if any.
    stencil_parent: Option<u16>,
    /// Direct child `StencilComposite(UseMask)` layer clipped to this `Motion` layer's silhouette.
    use_mask_child: Option<u16>,
    ffd_count: u8,
    ffd_indices: [u16; MAX_FFD_STACK],
}

impl Default for EvalDrawSlot {
    fn default() -> Self {
        Self {
            active: false,
            layer_time: 0.0,
            sample: SampledFrame {
                icon_idx: None,
                nested_motion_idx: None,
                nested_time_offset: 0.0,
                keyframe_start_time: 0.0,
                origin: [0.0, 0.0],
                coord: [0.0, 0.0, 0.0],
                flip: [false, false],
                angle_deg: 0.0,
                zoom: [1.0, 1.0],
                slant: [0.0, 0.0],
                opacity: 255.0,
                colors: [0x8080_80ff; 4],
                uniform_color: true,
                color_weight: 0x8080_80ff,
                blend: BlendMode::Normal,
                raw_bm: 0x10,
                bezier_patch: None,
                mask_wipe: None,
            },
            stencil_parent: None,
            use_mask_child: None,
            ffd_count: 0,
            ffd_indices: [0; MAX_FFD_STACK],
        }
    }
}

/// Runtime override applied to a nested [`LayerType::Motion`] layer inside [`MotionPlayer`].
///
/// Mirrors `sgre_steam.exe` `MotionLayerGetter::getMotion()` (`0x140277d30`), where scripts mutate
/// variables, clip selection, playback frame, or visibility directly on a nested child motion.
///
/// `Clone` because `m2-host` stores per-child overrides on `MotionNode` for `SceneSnapshot`.
#[derive(Debug, Clone)]
pub struct ChildMotionOverride {
    /// Optional replacement `(chara_name, motion_name)` set via `setChara` / `play` on the child.
    pub motion_override: Option<(String, String)>,
    /// Optional explicit frame override when the script explicitly stepped or played the child.
    pub frame_override: Option<f32>,
    /// Child visibility (defaults to `true`).
    pub visible: bool,
    /// Child opacity multiplier in `[0.0, 1.0]` (defaults to `1.0`).
    pub opacity: f32,
    /// Scoped runtime variables local to this nested motion and its descendants.
    pub variables: BTreeMap<String, f32>,
}

impl Default for ChildMotionOverride {
    fn default() -> Self {
        Self {
            motion_override: None,
            frame_override: None,
            visible: true,
            opacity: 1.0,
            variables: BTreeMap::new(),
        }
    }
}

/// Runtime player and evaluator for a parsed [`MotionData`] document (both standard 2D motions
/// and E-mote 3.03 rigs).
///
/// Borrows `&'a MotionData` with zero cloning and reuses all internal scratch buffers across
/// frames so steady-state `advance` + `evaluate` incurs **zero heap allocations**.
#[derive(Debug)]
pub struct MotionPlayer<'a> {
    data: &'a MotionData,
    chara_idx: Option<u32>,
    motion_idx: Option<u32>,
    frame: f32,
    speed: f32,
    playing: bool,
    looping: bool,
    root_scale: f32,
    root_mirror: bool,
    root_offset: [f32; 2],
    // Shared variable table for standard (non-E-mote) motions.
    variables: HashMap<String, f32>,
    // True once any `"layer::var"` scoped key has been inserted into `variables`.
    has_scoped_variables: bool,
    // Optional borrowed map of nested child motion overrides keyed by `LayerDef::label` (zero copy).
    child_overrides: Option<&'a BTreeMap<String, ChildMotionOverride>>,
    // Active nested `LayerType::Motion` label stack during `eval_motion_recursive` (zero alloc).
    active_child_stack: [Option<&'a str>; MAX_NESTED_DEPTH],
    active_child_depth: usize,
    // Phase-2 E-mote 3.03 live dynamics engine (`Some` iff `data.emote.is_some()`).
    emote_rt: Option<EmoteRuntime>,
    // Phase-2 Velvety physics & traveling wind engine (`Some` iff rig declares Velvety modules).
    velvety_rt: Option<VelvetyRuntime>,
    // Per-layer overrides for the currently selected root motion (resized only on `play`).
    overrides: Vec<LayerOverride>,
    // Fast label -> root-layer-index map rebuilt only when the active root motion changes.
    layer_label_index: HashMap<&'a str, usize>,
    // Reusable scratch buffer holding evaluated layer states across the root & nested motions.
    eval_pool: Vec<EvalLayerState>,
    // Reusable scratch buffer holding per-layer draw descriptors for Pass 2 reverse emission.
    draw_scratch: Vec<EvalDrawSlot>,
    // Number of root-motion layers evaluated in the last `evaluate()` call (`eval_pool[..root_eval_len]`).
    root_eval_len: usize,
    // Reusable scratch pool of active world-space FFD lattices for the current frame.
    ffd_pool: Vec<ActiveFfd>,
}

impl<'a> MotionPlayer<'a> {
    /// Creates a new [`MotionPlayer`] bound to `data`.
    ///
    /// For [`MotionKind::Emote`] rigs, automatically selects `metadata.base.chara` and
    /// `metadata.base.motion` (with `metadata.scale` and `metadata.mirror`), initializes E-mote
    /// live dynamics (timelines, transitions, clamping, selectors, blink/eye/eyebrow/mouth
    /// automata) and Velvety physics so the character is immediately ready for playback.
    pub fn new(data: &'a MotionData) -> Self {
        let (emote_rt, velvety_rt) = match &data.emote {
            Some(emote) => {
                let ert = EmoteRuntime::new(data, emote);
                let vrt = VelvetyRuntime::new(data, emote, &ert);
                (Some(ert), vrt)
            }
            None => (None, None),
        };

        let mut player = Self {
            data,
            chara_idx: None,
            motion_idx: None,
            frame: 0.0,
            speed: 1.0,
            playing: false,
            looping: false,
            root_scale: 1.0,
            root_mirror: false,
            root_offset: [0.0, 0.0],
            variables: HashMap::new(),
            has_scoped_variables: false,
            child_overrides: None,
            active_child_stack: [None; MAX_NESTED_DEPTH],
            active_child_depth: 0,
            emote_rt,
            velvety_rt,
            overrides: Vec::new(),
            layer_label_index: HashMap::new(),
            eval_pool: Vec::new(),
            draw_scratch: Vec::new(),
            root_eval_len: 0,
            ffd_pool: Vec::new(),
        };

        if let Some(emote) = &data.emote {
            player.root_scale = if emote.scale > 0.0 { emote.scale } else { 1.0 };
            player.root_mirror = emote.mirror;
            if !emote.base_chara.is_empty() && player.set_chara(&emote.base_chara).is_ok() {
                // Keep the structural E-mote base motion (`タイムライン構造`) parked at frame 0:
                // E-mote animation is driven by `timelineControl`, variables, automata, and
                // Velvety physics, whereas advancing the structural timeline clock can hit an
                // authored `Empty` end marker (e.g. `t = 200` on `フェイリスac_イベント衣装`).
                let _ = player.play(&emote.base_motion, PlayFlags::PAUSED);
            }
        }

        player
    }

    /// Returns the underlying [`MotionData`].
    #[inline]
    pub fn data(&self) -> &'a MotionData {
        self.data
    }

    /// Returns whether the bound document is an E-mote 3.03 rig.
    #[inline]
    pub fn is_emote(&self) -> bool {
        self.data.kind == MotionKind::Emote
    }

    /// Selects the active character / UI object by name (resets active motion selection).
    ///
    /// # Errors
    /// Returns [`Error::UnknownChara`] if `chara_name` does not exist in `MotionData::charas`.
    pub fn set_chara(&mut self, chara_name: &str) -> Result<()> {
        let idx = self
            .data
            .find_chara(chara_name)
            .ok_or_else(|| Error::UnknownChara(chara_name.to_owned()))?;
        self.chara_idx = Some(idx);
        self.motion_idx = None;
        self.frame = 0.0;
        self.playing = false;
        self.overrides.clear();
        self.layer_label_index.clear();
        self.root_eval_len = 0;
        Ok(())
    }

    /// Returns the currently selected character/object name, if any.
    #[inline]
    pub fn chara_name(&self) -> Option<&'a str> {
        self.chara_idx
            .and_then(|i| self.data.charas.get(i as usize))
            .map(|c| c.name.as_str())
    }

    /// Starts playing `motion_name` under the currently selected character/object.
    ///
    /// # Errors
    /// Returns [`Error::UnknownChara`] if no character is selected, or [`Error::UnknownMotion`] if
    /// `motion_name` is not found under the selected character.
    pub fn play(&mut self, motion_name: &str, flags: PlayFlags) -> Result<()> {
        let chara_idx = self
            .chara_idx
            .ok_or_else(|| Error::UnknownChara(String::from("<none>")))?;
        let motion_idx = self
            .data
            .find_motion(chara_idx, motion_name)
            .ok_or_else(|| Error::UnknownMotion {
                chara: self.data.charas[chara_idx as usize].name.clone(),
                motion: motion_name.to_owned(),
            })?;

        let same_motion = self.motion_idx == Some(motion_idx);
        if same_motion && !flags.contains(PlayFlags::FORCE) && self.playing {
            return Ok(());
        }

        let mdef = &self.data.motions[motion_idx as usize];
        self.motion_idx = Some(motion_idx);
        self.frame = 0.0;
        self.playing = !flags.contains(PlayFlags::PAUSED);
        self.looping = if flags.contains(PlayFlags::ONCE) {
            false
        } else if flags.contains(PlayFlags::LOOP) {
            true
        } else {
            mdef.loop_time >= 0.0
        };

        let layer_count = mdef.layers.len as usize;
        self.overrides.clear();
        self.overrides.resize(layer_count, LayerOverride::default());

        self.layer_label_index.clear();
        self.layer_label_index.reserve(layer_count);
        for (i, layer) in self.data.motion_layers(motion_idx).iter().enumerate() {
            // First occurrence wins for duplicate labels (matches M2LIB linear search).
            self.layer_label_index
                .entry(layer.label.as_str())
                .or_insert(i);
        }
        self.root_eval_len = 0;
        Ok(())
    }

    /// Convenience helper combining [`Self::set_chara`] and [`Self::play`].
    ///
    /// # Errors
    /// Propagates [`Error::UnknownChara`] or [`Error::UnknownMotion`].
    pub fn play_chara(
        &mut self,
        chara_name: &str,
        motion_name: &str,
        flags: PlayFlags,
    ) -> Result<()> {
        self.set_chara(chara_name)?;
        self.play(motion_name, flags)
    }

    /// Returns the active motion name, if any.
    #[inline]
    pub fn motion_name(&self) -> Option<&'a str> {
        self.motion_idx
            .and_then(|i| self.data.motions.get(i as usize))
            .map(|m| m.name.as_str())
    }

    /// Returns the active [`MotionDef`], if any.
    #[inline]
    pub fn current_motion(&self) -> Option<&'a MotionDef> {
        self.motion_idx
            .and_then(|i| self.data.motions.get(i as usize))
    }

    /// Returns the current timeline position in 60 Hz frame units.
    #[inline]
    pub fn frame(&self) -> f32 {
        self.frame
    }

    /// Sets the current timeline position directly in 60 Hz frame units.
    #[inline]
    pub fn set_frame(&mut self, frame: f32) {
        if let Some(mdef) = self.current_motion() {
            if mdef.last_time > 0.0 {
                self.frame = frame.clamp(0.0, mdef.last_time);
            } else {
                self.frame = frame.max(0.0);
            }
        } else {
            self.frame = frame.max(0.0);
        }
    }

    /// Returns `true` if the player is currently advancing playback.
    #[inline]
    pub fn is_playing(&self) -> bool {
        self.playing
    }

    /// Pauses or resumes playback.
    #[inline]
    pub fn set_playing(&mut self, playing: bool) {
        self.playing = playing;
    }

    /// Returns `true` if playback is configured to loop.
    #[inline]
    pub fn is_looping(&self) -> bool {
        self.looping
    }

    /// Enables or disables looping.
    #[inline]
    pub fn set_looping(&mut self, looping: bool) {
        self.looping = looping;
    }

    /// Returns the playback speed multiplier (`1.0` = 60 Hz real time).
    #[inline]
    pub fn speed(&self) -> f32 {
        self.speed
    }

    /// Sets the playback speed multiplier (`1.0` = 60 Hz real time).
    #[inline]
    pub fn set_speed(&mut self, speed: f32) {
        self.speed = speed;
    }

    /// Sets the root world translation offset applied to the motion origin.
    #[inline]
    pub fn set_position(&mut self, x: f32, y: f32) {
        self.root_offset = [x, y];
    }

    /// Sets the root uniform scale factor.
    #[inline]
    pub fn set_scale(&mut self, scale: f32) {
        self.root_scale = scale;
    }

    /// Sets horizontal mirroring on the root transform.
    #[inline]
    pub fn set_mirror(&mut self, mirror: bool) {
        self.root_mirror = mirror;
    }

    /// Advances playback by `dt_frames` (in 60 Hz frame units, scaled by [`Self::speed`]).
    ///
    /// For [`MotionKind::Emote`] rigs, steps E-mote live dynamics (active main & differential
    /// timelines, timed variable transitions, eye/eyebrow/mouth automata, automatic blink,
    /// clamping, selectors) and Velvety physics + traveling wind with fixed `<= 1.0` frame
    /// sub-stepping and **zero heap allocations**.
    pub fn advance(&mut self, dt_frames: f32) {
        if let Some(motion_idx) = self.motion_idx
            && self.playing
        {
            let mdef = &self.data.motions[motion_idx as usize];
            let next = self.frame + dt_frames * self.speed;
            let last = mdef.last_time;

            if last <= 0.0 {
                self.frame = 0.0;
                if !self.looping {
                    self.playing = false;
                }
            } else if next >= last {
                if self.looping {
                    let loop_start = if mdef.loop_time >= 0.0 && mdef.loop_time < last {
                        mdef.loop_time
                    } else {
                        0.0
                    };
                    let span = (last - loop_start).max(f32::EPSILON);
                    self.frame = loop_start + (next - loop_start).rem_euclid(span);
                } else {
                    self.frame = last;
                    self.playing = false;
                }
            } else if next < 0.0 {
                if self.looping {
                    let loop_start = if mdef.loop_time >= 0.0 && mdef.loop_time < last {
                        mdef.loop_time
                    } else {
                        0.0
                    };
                    let span = (last - loop_start).max(f32::EPSILON);
                    self.frame = loop_start + (next - loop_start).rem_euclid(span);
                } else {
                    self.frame = 0.0;
                    self.playing = false;
                }
            } else {
                self.frame = next;
            }
        }

        // Step Phase-2 E-mote live dynamics and Velvety physics in synchronized `<= 1.0` frame
        // sub-steps even when the structural root motion (`タイムライン構造`, `last_time == 0`) is
        // stationary.
        let scaled_dt = dt_frames * self.speed.max(0.0);
        if scaled_dt.is_finite()
            && scaled_dt > 0.0
            && let Some(emote) = &self.data.emote
        {
            let mut remaining = scaled_dt.min(600.0);
            while remaining > 0.0 {
                let sub_dt = remaining.min(1.0);
                remaining -= sub_dt;
                if let Some(rt) = &mut self.emote_rt {
                    rt.step(emote, sub_dt);
                }
                if self.velvety_rt.is_some() {
                    self.refresh_velvety_anchors();
                    if let (Some(vrt), Some(ert)) = (&mut self.velvety_rt, &self.emote_rt) {
                        vrt.step(emote, ert, sub_dt);
                    }
                }
            }
        }
    }

    /// Sets a named runtime variable immediately (duration `0.0`).
    ///
    /// On E-mote rigs, updates selectors, 2D clamps, and eye/eyebrow/mouth controllers
    /// immediately. Updating already-present variables performs zero heap allocation.
    pub fn set_variable(&mut self, name: &str, value: f32) {
        self.set_variable_timed(name, value, 0.0, 0.0);
    }

    /// Sets a named runtime variable with a timed E-mote transition (`duration_frames` in 60 Hz
    /// frames and E-mote `easing` parameter from `sub_14053ba60`).
    ///
    /// Variables listed in `immediateControl` / `instantVariableList` snap immediately regardless
    /// of `duration_frames`. On non-E-mote motions, sets the variable immediately.
    pub fn set_variable_timed(
        &mut self,
        name: &str,
        value: f32,
        duration_frames: f32,
        easing: f32,
    ) {
        if let (Some(emote), Some(rt)) = (&self.data.emote, &mut self.emote_rt) {
            rt.set_variable_timed(emote, name, value, duration_frames, easing);
        } else {
            self.set_variable_raw(name, value);
        }
    }

    /// Sets multiple named variables together with a shared transition `duration_frames` and
    /// `easing`.
    pub fn set_variables(&mut self, vars: &[(&str, f32)], duration_frames: f32, easing: f32) {
        for &(name, value) in vars {
            self.set_variable_timed(name, value, duration_frames, easing);
        }
    }

    /// Returns the current effective value of variable `name`, or `0.0` if unset (`sub_14051bf10`).
    #[inline]
    pub fn get_variable(&self, name: &str) -> f32 {
        if let Some(rt) = &self.emote_rt {
            rt.get_variable(name)
        } else {
            self.variables.get(name).copied().unwrap_or(0.0)
        }
    }

    /// Clears all runtime variables back to their default `0.0` state (re-initializing any E-mote
    /// selector targets to their neutral `0` state) while preserving capacity.
    #[inline]
    pub fn clear_variables(&mut self) {
        if let (Some(emote), Some(rt)) = (&self.data.emote, &mut self.emote_rt) {
            rt.clear_variables(emote);
        } else {
            self.variables.clear();
        }
    }

    /// Starts playing a named E-mote timeline (`playTimeline`, `sub_1402ccc90`).
    ///
    /// Returns `true` if the rig is an E-mote rig and `name` matched a timeline in
    /// `metadata.timelineControl` (with fullwidth ASCII normalization per `sub_1402d32f0`).
    pub fn play_timeline(&mut self, name: &str, flags: TimelinePlayFlags) -> bool {
        if let (Some(emote), Some(rt)) = (&self.data.emote, &mut self.emote_rt) {
            rt.play_timeline(emote, name, flags)
        } else {
            false
        }
    }

    /// Starts playing a differential E-mote timeline additively in parallel with existing timelines.
    pub fn start_diff_timeline(&mut self, name: &str) -> bool {
        self.play_timeline(
            name,
            TimelinePlayFlags::PARALLEL.with(TimelinePlayFlags::DIFFERENCE),
        )
    }

    /// Stops an active E-mote timeline by name (`stopTimeline`, `sub_1402d2ab0`).
    pub fn stop_timeline(&mut self, name: &str) -> bool {
        if let (Some(emote), Some(rt)) = (&self.data.emote, &mut self.emote_rt) {
            rt.stop_timeline(emote, name)
        } else {
            false
        }
    }

    /// Stops an active differential E-mote timeline by name.
    #[inline]
    pub fn stop_diff_timeline(&mut self, name: &str) -> bool {
        self.stop_timeline(name)
    }

    /// Stops every currently active E-mote timeline.
    pub fn stop_all_timelines(&mut self) {
        if let (Some(emote), Some(rt)) = (&self.data.emote, &mut self.emote_rt) {
            rt.stop_all_timelines(emote);
        }
    }

    /// Returns `true` if the named E-mote timeline is currently active.
    #[inline]
    pub fn is_timeline_playing(&self, name: &str) -> bool {
        self.emote_rt
            .as_ref()
            .is_some_and(|rt| rt.is_timeline_playing(name))
    }

    /// Sets or transitions the blend ratio (`[0.0, 1.0]`) of an active E-mote timeline
    /// (`setTimelineBlendRatio`, `sub_1402cf300`).
    pub fn set_timeline_blend_ratio(
        &mut self,
        name: &str,
        ratio: f32,
        duration_frames: f32,
        easing: f32,
    ) -> bool {
        if let (Some(emote), Some(rt)) = (&self.data.emote, &mut self.emote_rt) {
            rt.set_timeline_blend_ratio(emote, name, ratio, duration_frames, easing)
        } else {
            false
        }
    }

    /// Returns the current blend ratio of an active E-mote timeline, or `0.0` if inactive.
    #[inline]
    pub fn timeline_blend_ratio(&self, name: &str) -> f32 {
        self.emote_rt
            .as_ref()
            .map_or(0.0, |rt| rt.timeline_blend_ratio(name))
    }

    /// Starts (if inactive) and fades in a differential E-mote timeline from `0.0` to `1.0`
    /// (`fadeInTimeline`, `sub_1402c0140`).
    pub fn fade_in_timeline(&mut self, name: &str, duration_frames: f32, easing: f32) -> bool {
        if let (Some(emote), Some(rt)) = (&self.data.emote, &mut self.emote_rt) {
            rt.fade_in_timeline(emote, name, duration_frames, easing)
        } else {
            false
        }
    }

    /// Fades an active E-mote timeline out to `0.0` and stops it automatically on completion
    /// (`fadeOutTimeline`, `sub_1402c03b0`).
    pub fn fade_out_timeline(&mut self, name: &str, duration_frames: f32, easing: f32) -> bool {
        if let (Some(emote), Some(rt)) = (&self.data.emote, &mut self.emote_rt) {
            rt.fade_out_timeline(emote, name, duration_frames, easing)
        } else {
            false
        }
    }

    /// Enables or disables automatic eye blinking (`setBlinkEnabled`, `0x1402b2ef0`).
    pub fn set_blink_enabled(&mut self, enabled: bool) {
        if let Some(rt) = &mut self.emote_rt {
            rt.set_blink_enabled(enabled);
        }
    }

    /// Returns whether automatic eye blinking is enabled.
    #[inline]
    pub fn blink_enabled(&self) -> bool {
        self.emote_rt.as_ref().is_some_and(|rt| rt.blink_enabled())
    }

    /// Sets the deterministic PRNG seed for automatic eye blinking and traveling wind gusts.
    pub fn set_rng_seed(&mut self, seed: u64) {
        if let Some(rt) = &mut self.emote_rt {
            rt.set_rng_seed(seed);
        }
        if let Some(vrt) = &mut self.velvety_rt {
            vrt.set_rng_seed(seed);
        }
    }

    /// Drives live audio RMS lip-sync in `[0.0, 1.0]` (`mouthControl.talkLabel`).
    ///
    /// Compatible with timeline-driven mouth animations: when set to `0.0` and decayed, timeline
    /// lip-sync passes through undisturbed.
    pub fn set_mouth_level(&mut self, level: f32) {
        if let Some(rt) = &mut self.emote_rt {
            rt.set_mouth_level(level);
        }
    }

    /// Returns the current smoothed audio lip-sync level in `[0.0, 1.0]`.
    #[inline]
    pub fn mouth_level(&self) -> f32 {
        self.emote_rt.as_ref().map_or(0.0, |rt| rt.mouth_level())
    }

    /// Starts the traveling wind gust generator for Velvety physics
    /// (`startWind`, `sub_1402d23e0`).
    pub fn set_wind(&mut self, start: f32, goal: f32, speed: f32, pow_min: f32, pow_max: f32) {
        if let Some(vrt) = &mut self.velvety_rt {
            vrt.set_wind(start, goal, speed, pow_min, pow_max);
        }
    }

    /// Stops spawning new wind gusts (`stopWind`, `sub_1402b3b50`).
    pub fn stop_wind(&mut self) {
        if let Some(vrt) = &mut self.velvety_rt {
            vrt.stop_wind();
        }
    }

    /// Snaps all active E-mote variable transitions and timeline fades immediately and resets all
    /// Velvety physics bodies to zero-velocity rest pose (`skip`, `sub_1402d1890`).
    pub fn skip_physics(&mut self) {
        if let (Some(emote), Some(rt)) = (&self.data.emote, &mut self.emote_rt) {
            rt.skip(emote);
        }
        if let Some(vrt) = &mut self.velvety_rt {
            vrt.skip();
        }
    }

    /// Attaches borrowed per-layer [`ChildMotionOverride`] state for nested [`LayerType::Motion`]
    /// layers (zero copies, zero allocations).
    #[inline]
    pub fn set_child_overrides(&mut self, overrides: &'a BTreeMap<String, ChildMotionOverride>) {
        self.child_overrides = if overrides.is_empty() {
            None
        } else {
            Some(overrides)
        };
    }

    #[inline]
    fn set_variable_raw(&mut self, name: &str, value: f32) {
        if name.contains("::") {
            self.has_scoped_variables = true;
        }
        if let Some(slot) = self.variables.get_mut(name) {
            *slot = value;
        } else {
            // Allocates key once on first insertion; subsequent updates reuse the existing entry.
            self.variables.insert(name.to_owned(), value);
        }
    }

    /// Returns a [`MotionLayerSetter`] handle for mutating overrides on layer `label`.
    pub fn layer_setter(&mut self, label: &str) -> Option<MotionLayerSetter<'_>> {
        let idx = *self.layer_label_index.get(label)?;
        self.overrides
            .get_mut(idx)
            .map(|ov| MotionLayerSetter { ov })
    }

    /// Returns a [`MotionLayerGetter`] view over the last evaluated state of layer `label`.
    pub fn layer_getter(&self, label: &str) -> Option<MotionLayerGetter<'_>> {
        let idx = *self.layer_label_index.get(label)?;
        let ov = self.overrides.get(idx)?;
        let state = if idx < self.root_eval_len {
            self.eval_pool.get(idx)
        } else {
            None
        };
        Some(MotionLayerGetter { ov, state })
    }

    /// Returns the evaluated world position `[x, y]` of layer/marker `label` from the most recent
    /// [`Self::evaluate`] pass (or evaluates transforms on the fly if not yet evaluated).
    pub fn get_marker_position(&mut self, label: &str) -> Option<[f32; 2]> {
        let idx = *self.layer_label_index.get(label)?;
        if self.root_eval_len == 0 {
            self.evaluate_transforms_only();
        }
        let st = self.eval_pool.get(idx)?;
        if !st.active {
            return None;
        }
        Some([st.pos[0], st.pos[1]])
    }

    /// Returns the evaluated world-space bounding box of layer `label` (sprite, mesh, shape, or
    /// clip rect) for UI hit-testing.
    pub fn get_layer_bounds(&mut self, label: &str) -> Option<Rect2D> {
        let idx = *self.layer_label_index.get(label)?;
        if self.root_eval_len == 0 {
            self.evaluate_transforms_only();
        }
        let st = self.eval_pool.get(idx)?;
        if !st.active {
            return None;
        }
        st.bounds
    }

    /// Evaluates the active motion hierarchy at the current frame and variables, populating
    /// `draw_list` in exact Z-order.
    ///
    /// `draw_list` is cleared at the start while preserving its capacities, so repeated calls in
    /// steady state allocate **zero bytes**.
    pub fn evaluate(&mut self, draw_list: &mut DrawList) {
        draw_list.clear();
        let Some(motion_idx) = self.motion_idx else {
            self.root_eval_len = 0;
            return;
        };

        self.eval_pool.clear();
        self.draw_scratch.clear();
        self.ffd_pool.clear();

        let mut root_ctx = ParentContext::root(self.root_scale, self.root_mirror);
        root_ctx.pos[0] = self.root_offset[0];
        root_ctx.pos[1] = self.root_offset[1];

        let root_time = self.effective_motion_time(motion_idx, self.frame);
        let root_len = self.data.motions[motion_idx as usize].layers.len as usize;
        self.root_eval_len = root_len;

        self.eval_motion_recursive(
            motion_idx,
            root_time,
            self.frame,
            root_ctx,
            true,
            0,
            EvalMode::FullDraw,
            Some(draw_list),
        );
        draw_list.sort_by_z_back_to_front();
    }

    /// Evaluates layer transforms and bounds without emitting vertices into a [`DrawList`].
    fn evaluate_transforms_only(&mut self) {
        let Some(motion_idx) = self.motion_idx else {
            self.root_eval_len = 0;
            return;
        };
        self.eval_pool.clear();
        self.draw_scratch.clear();
        self.ffd_pool.clear();
        let mut root_ctx = ParentContext::root(self.root_scale, self.root_mirror);
        root_ctx.pos[0] = self.root_offset[0];
        root_ctx.pos[1] = self.root_offset[1];
        let root_time = self.effective_motion_time(motion_idx, self.frame);
        self.root_eval_len = self.data.motions[motion_idx as usize].layers.len as usize;
        self.eval_motion_recursive(
            motion_idx,
            root_time,
            self.frame,
            root_ctx,
            true,
            0,
            EvalMode::BoundsOnly,
            None,
        );
    }

    /// Lightweight transform-only pass capturing kinematic anchors for Velvety physics without
    /// running vertex emission, FFD deformation, or bounds loops.
    fn refresh_velvety_anchors(&mut self) {
        let Some(motion_idx) = self.motion_idx else {
            return;
        };
        self.eval_pool.clear();
        self.draw_scratch.clear();
        self.ffd_pool.clear();
        let mut root_ctx = ParentContext::root(self.root_scale, self.root_mirror);
        root_ctx.pos[0] = self.root_offset[0];
        root_ctx.pos[1] = self.root_offset[1];
        let root_time = self.effective_motion_time(motion_idx, self.frame);
        self.root_eval_len = self.data.motions[motion_idx as usize].layers.len as usize;
        self.eval_motion_recursive(
            motion_idx,
            root_time,
            self.frame,
            root_ctx,
            true,
            0,
            EvalMode::AnchorsOnly,
            None,
        );
    }

    /// Evaluates motion-level variable tracks (`motion.variable`) into `self.variables` (or
    /// `self.emote_rt`) for the given time.
    fn apply_motion_variable_tracks(&mut self, motion_idx: u32, time: f32) {
        let mdef = &self.data.motions[motion_idx as usize];
        if mdef.variable_tracks.is_empty() {
            return;
        }
        let start = mdef.variable_tracks.start as usize;
        let tracks = &self.data.variable_tracks[mdef.variable_tracks.as_range()];
        if let Some(rt) = &mut self.emote_rt {
            for (rel, track) in tracks.iter().enumerate() {
                let kfs = &self.data.variable_keyframes[track.keyframes.as_range()];
                if let Some(val) = sample_variable_track(kfs, time) {
                    rt.set_motion_track_value(start + rel, val);
                }
            }
        } else {
            for track in tracks {
                let kfs = &self.data.variable_keyframes[track.keyframes.as_range()];
                if let Some(val) = sample_variable_track(kfs, time) {
                    self.set_variable_raw(track.name.as_str(), val);
                }
            }
        }
    }

    #[inline]
    fn parameter_var_value(&self, motion_idx: u32, param_rel: usize) -> f32 {
        let mdef = &self.data.motions[motion_idx as usize];
        if let Some(rt) = &self.emote_rt {
            rt.param_value(mdef.parameters.start as usize + param_rel)
        } else if let Some(param) = self.data.motion_parameters(motion_idx).get(param_rel) {
            // Check active nested child motion overrides and `"layer::var"` scoped variables from
            // innermost to outermost before falling back to root-level variables.
            for idx in (0..self.active_child_depth).rev() {
                if let Some(label) = self.active_child_stack[idx] {
                    if let Some(ov) = self.child_overrides.and_then(|m| m.get(label))
                        && let Some(&v) = ov.variables.get(param.id.as_str())
                    {
                        return v;
                    }
                    if self.has_scoped_variables {
                        for (k, &v) in &self.variables {
                            if let Some((prefix, suffix)) = k.split_once("::")
                                && prefix == label
                                && suffix == param.id.as_str()
                            {
                                return v;
                            }
                        }
                    }
                }
            }
            self.variables.get(&param.id).copied().unwrap_or(0.0)
        } else {
            0.0
        }
    }

    #[inline]
    fn effective_motion_time(&self, motion_idx: u32, fallback_time: f32) -> f32 {
        let mdef = &self.data.motions[motion_idx as usize];
        if let Some(p_idx) = mdef.parameterize {
            let params = self.data.motion_parameters(motion_idx);
            if let Some(param) = params.get(p_idx as usize) {
                return param.evaluate(self.parameter_var_value(motion_idx, p_idx as usize));
            }
        }
        fallback_time
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_motion_recursive(
        &mut self,
        motion_idx: u32,
        motion_time: f32,
        clock_time: f32,
        parent_ctx: ParentContext,
        is_root: bool,
        depth: usize,
        mode: EvalMode,
        mut draw_list: Option<&mut DrawList>,
    ) {
        if depth >= MAX_NESTED_DEPTH {
            return;
        }

        self.apply_motion_variable_tracks(motion_idx, motion_time);

        let mdef = &self.data.motions[motion_idx as usize];
        let motion_is_param = mdef.parameterize.is_some();
        let layer_global_start = mdef.layers.start as usize;
        let layers = self.data.motion_layers(motion_idx);
        let params = self.data.motion_parameters(motion_idx);
        let layer_count = layers.len();
        if layer_count == 0 {
            return;
        }

        let eval_base = self.eval_pool.len();
        self.eval_pool
            .resize(eval_base + layer_count, EvalLayerState::default());
        let draw_base = self.draw_scratch.len();
        self.draw_scratch
            .resize(draw_base + layer_count, EvalDrawSlot::default());

        let mut i = 0usize;
        while i < layer_count {
            let layer = &layers[i];

            // Determine parent visibility/state (either a sibling/ancestor inside this motion or
            // `parent_ctx` for top-level layers).
            let parent_state = if layer.parent_rel >= 0 {
                let p_idx = eval_base + layer.parent_rel as usize;
                let ps = self.eval_pool[p_idx];
                if !ps.active || !ps.branch_visible {
                    // Entire subtree is inactive or hidden: skip in O(1).
                    i = (layer.subtree_end_rel as usize).max(i + 1);
                    continue;
                }
                Some(ps)
            } else {
                None
            };

            let ov = if is_root {
                self.overrides.get(i).copied().unwrap_or_default()
            } else {
                LayerOverride::default()
            };

            if !ov.branch_visible {
                i = (layer.subtree_end_rel as usize).max(i + 1);
                continue;
            }

            // Compute this layer's sample time: parameterized layer reads `params[p_idx]`,
            // otherwise uses `motion_time`.
            let layer_time = match layer.parameterize {
                Some(p_idx) => match params.get(p_idx as usize) {
                    Some(param) => {
                        param.evaluate(self.parameter_var_value(motion_idx, p_idx as usize))
                    }
                    None => motion_time,
                },
                None => motion_time,
            };

            let kfs = self.data.layer_keyframes(layer);
            let Some(sample) = sample_layer_keyframes(
                self.data,
                layer,
                kfs,
                layer_time,
                if layer.parameterize.is_none() {
                    mdef.last_time
                } else {
                    0.0
                },
            ) else {
                // When a `StencilComposite` mask layer transitions to an `Empty` keyframe (e.g.
                // `MSGWIN/show` `[00] ベースグラデ` at `t=60..88` after wipe-in), or a `Layout`
                // grouping folder has `Empty` keyframes (`motion/config.psb` `group_bg`,
                // `group_page`, `layout`), it acts as an identity passthrough container so active
                // children still evaluate and draw.
                if matches!(
                    layer.layer_type,
                    LayerType::StencilComposite | LayerType::Layout
                ) {
                    let (
                        p_mat,
                        p_pos,
                        p_opa,
                        p_tint,
                        p_cmul,
                        p_cadd,
                        p_clip,
                        p_flip,
                        p_angle,
                        p_zoom,
                        p_slant,
                    ) = if let Some(ps) = parent_state {
                        (
                            ps.mat,
                            ps.pos,
                            ps.opacity,
                            ps.color_tint,
                            ps.color_mul,
                            ps.color_add,
                            ps.clip_rect,
                            ps.flip,
                            ps.angle_deg,
                            ps.zoom,
                            ps.slant,
                        )
                    } else {
                        (
                            parent_ctx.mat,
                            parent_ctx.pos,
                            parent_ctx.opacity,
                            parent_ctx.color_tint,
                            parent_ctx.color_mul,
                            parent_ctx.color_add,
                            parent_ctx.clip_rect,
                            [false, false],
                            0.0,
                            [1.0, 1.0],
                            [0.0, 0.0],
                        )
                    };
                    self.eval_pool[eval_base + i] = EvalLayerState {
                        active: true,
                        visible: false,
                        branch_visible: true,
                        flip: p_flip,
                        angle_deg: p_angle,
                        zoom: p_zoom,
                        slant: p_slant,
                        mat: p_mat,
                        pos: p_pos,
                        opacity: p_opa,
                        color_tint: p_tint,
                        color_add: p_cadd,
                        color_mul: p_cmul,
                        clip_rect: p_clip,
                        child_ffd_idx: None,
                        bounds: None,
                    };
                    i += 1;
                    continue;
                }
                // Empty keyframe span hides this layer and its subtree.
                i = (layer.subtree_end_rel as usize).max(i + 1);
                continue;
            };

            // Combine local values with `MotionLayerSetter` overrides (`sub_14050d7b0`).
            let local_flip = [
                sample.flip[0] ^ ov.flip_xor[0],
                sample.flip[1] ^ ov.flip_xor[1],
            ];
            let local_angle = sample.angle_deg + ov.angle_offset_deg;
            let local_zoom = [
                sample.zoom[0] * ov.zoom_mul[0],
                sample.zoom[1] * ov.zoom_mul[1],
            ];
            let local_slant = [
                sample.slant[0] + ov.slant_offset[0],
                sample.slant[1] + ov.slant_offset[1],
            ];
            let local_coord = [
                sample.coord[0] + ov.coord_offset[0],
                sample.coord[1] + ov.coord_offset[1],
                sample.coord[2],
            ];
            let local_opa = (sample.opacity * ov.opacity_mul).clamp(0.0, 255.0);

            // Resolve transform ancestor (skipping ancestors with `IGNORE_PARENT_TRANSFORM`, `sub_14050d7b0`).
            let (
                p_mat,
                p_pos,
                p_opa,
                p_tint,
                p_cmul,
                p_cadd,
                p_clip,
                p_flip,
                p_angle,
                p_zoom,
                p_slant,
            ) = if let Some(ps) = parent_state {
                let mut anc_idx = layer.parent_rel;
                while anc_idx >= 0
                    && (layers[anc_idx as usize].inherit_mask
                        & inherit_mask::IGNORE_PARENT_TRANSFORM)
                        != 0
                {
                    anc_idx = layers[anc_idx as usize].parent_rel;
                }
                if anc_idx >= 0 {
                    let anc = self.eval_pool[eval_base + anc_idx as usize];
                    (
                        anc.mat,
                        anc.pos,
                        anc.opacity,
                        anc.color_tint,
                        anc.color_mul,
                        anc.color_add,
                        ps.clip_rect,
                        anc.flip,
                        anc.angle_deg,
                        anc.zoom,
                        anc.slant,
                    )
                } else {
                    (
                        parent_ctx.mat,
                        parent_ctx.pos,
                        parent_ctx.opacity,
                        parent_ctx.color_tint,
                        parent_ctx.color_mul,
                        parent_ctx.color_add,
                        parent_ctx.clip_rect,
                        [false, false],
                        0.0,
                        [1.0, 1.0],
                        [0.0, 0.0],
                    )
                }
            } else {
                (
                    parent_ctx.mat,
                    parent_ctx.pos,
                    parent_ctx.opacity,
                    parent_ctx.color_tint,
                    parent_ctx.color_mul,
                    parent_ctx.color_add,
                    parent_ctx.clip_rect,
                    [false, false],
                    0.0,
                    [1.0, 1.0],
                    [0.0, 0.0],
                )
            };

            // World position: `parent_pos + parent_mat * local_coord` (`sub_14050d7b0`).
            let world_pos = [
                p_pos[0] + p_mat[0] * local_coord[0] + p_mat[1] * local_coord[1],
                p_pos[1] + p_mat[2] * local_coord[0] + p_mat[3] * local_coord[1],
                p_pos[2] + local_coord[2],
            ];

            // World opacity (`inherit_mask::OPACITY`).
            let world_opa = if (layer.inherit_mask & inherit_mask::OPACITY) != 0 {
                (p_opa * local_opa) / 255.0
            } else {
                (parent_ctx.opacity * local_opa) / 255.0
            };

            // World color tint (`inherit_mask::COLOR` + `has_color_modifier`, `sub_14050d7b0`).
            let mut world_tint = if (layer.inherit_mask & inherit_mask::COLOR) != 0 {
                p_tint
            } else {
                0x8080_80ff
            };
            if layer.has_color_modifier {
                world_tint = multiply_m2_color_2x(world_tint, sample.color_weight);
            }

            let world_cmul = [
                p_cmul[0] * ov.color_mul[0],
                p_cmul[1] * ov.color_mul[1],
                p_cmul[2] * ov.color_mul[2],
                p_cmul[3] * ov.color_mul[3],
            ];
            let world_cadd = [
                p_cadd[0] + ov.color_add[0],
                p_cadd[1] + ov.color_add[1],
                p_cadd[2] + ov.color_add[2],
                p_cadd[3] + ov.color_add[3],
            ];

            // World 2x2 matrix (`sub_14050d7b0` + `sub_14050ffb0`).
            let im = layer.inherit_mask;
            let (world_mat, world_flip, world_angle, world_zoom, world_slant) =
                if (im & inherit_mask::ALL_TRANSFORM) == inherit_mask::ALL_TRANSFORM {
                    let local_mat = build_local_2x2(
                        layer.transform_order,
                        local_flip,
                        local_angle,
                        local_zoom,
                        local_slant,
                    );
                    (
                        mul_2x2(p_mat, local_mat),
                        [local_flip[0] ^ p_flip[0], local_flip[1] ^ p_flip[1]],
                        local_angle + p_angle,
                        [local_zoom[0] * p_zoom[0], local_zoom[1] * p_zoom[1]],
                        [local_slant[0] + p_slant[0], local_slant[1] + p_slant[1]],
                    )
                } else {
                    let wf = [
                        if (im & inherit_mask::FLIP_X) != 0 {
                            local_flip[0] ^ p_flip[0]
                        } else {
                            local_flip[0]
                        },
                        if (im & inherit_mask::FLIP_Y) != 0 {
                            local_flip[1] ^ p_flip[1]
                        } else {
                            local_flip[1]
                        },
                    ];
                    let wa = if (im & inherit_mask::ANGLE) != 0 {
                        local_angle + p_angle
                    } else {
                        local_angle
                    };
                    let wz = [
                        if (im & inherit_mask::ZOOM_X) != 0 {
                            local_zoom[0] * p_zoom[0]
                        } else {
                            local_zoom[0]
                        },
                        if (im & inherit_mask::ZOOM_Y) != 0 {
                            local_zoom[1] * p_zoom[1]
                        } else {
                            local_zoom[1]
                        },
                    ];
                    let ws = [
                        if (im & inherit_mask::SLANT_X) != 0 {
                            local_slant[0] + p_slant[0]
                        } else {
                            local_slant[0]
                        },
                        if (im & inherit_mask::SLANT_Y) != 0 {
                            local_slant[1] + p_slant[1]
                        } else {
                            local_slant[1]
                        },
                    ];
                    let m = build_local_2x2(layer.transform_order, wf, wa, wz, ws);
                    (m, wf, wa, wz, ws)
                };

            // LayerType::Clip computes an axis-aligned scissor rect from `[-16, +16]^2`
            // (`sub_14050d7b0` lines 109-160).
            let mut active_clip = p_clip;
            let mut computed_bounds: Option<Rect2D> = None;

            if layer.layer_type == LayerType::Clip && ov.visible {
                let clip_r = compute_box_bounds(
                    world_mat,
                    world_pos,
                    sample.origin,
                    -16.0,
                    -16.0,
                    16.0,
                    16.0,
                );
                computed_bounds = Some(clip_r);
                active_clip = match p_clip {
                    Some(prev) => prev.intersect(clip_r),
                    None => Some(clip_r),
                };
            } else if layer.layer_type == LayerType::Shape {
                computed_bounds = Some(compute_shape_bounds(
                    layer.shape,
                    world_mat,
                    world_pos,
                    world_zoom,
                    sample.origin,
                ));
            }

            // Record kinematic anchor for Velvety physics in O(1) when this layer is tracked.
            let global_layer_idx = layer_global_start + i;
            if let Some(vrt) = &mut self.velvety_rt {
                vrt.record_layer_anchor(global_layer_idx, [world_pos[0], world_pos[1]], world_mat);
            }

            // Collect active FFD Bezier patches from ancestors (from root downward) plus self.
            let mut ffd_indices = [0u16; MAX_FFD_STACK];
            let mut ffd_count = 0usize;
            let mut child_ffd_idx: Option<u16> = None;

            if mode != EvalMode::AnchorsOnly {
                if (layer.inherit_mask & inherit_mask::BLOCK_MESH_TRANSFORM) == 0 {
                    for &idx in &parent_ctx.ffd_indices[..parent_ctx.ffd_count] {
                        if ffd_count < MAX_FFD_STACK {
                            ffd_indices[ffd_count] = idx;
                            ffd_count += 1;
                        }
                    }
                    // Walk local motion ancestors from oldest to immediate parent.
                    let mut local_anc = [0u16; MAX_FFD_STACK];
                    let mut local_anc_len = 0usize;
                    let mut cur = layer.parent_rel;
                    while cur >= 0 && local_anc_len < MAX_FFD_STACK {
                        let st = self.eval_pool[eval_base + cur as usize];
                        if let Some(fidx) = st.child_ffd_idx {
                            local_anc[local_anc_len] = fidx;
                            local_anc_len += 1;
                        }
                        cur = layers[cur as usize].parent_rel;
                    }
                    for k in (0..local_anc_len).rev() {
                        if ffd_count < MAX_FFD_STACK {
                            ffd_indices[ffd_count] = local_anc[k];
                            ffd_count += 1;
                        }
                    }
                }

                // Compute icon domain once if either an authored keyframe FFD or a Velvety FFD
                // patch applies to this layer (`sub_140528050`).
                let authored_patch = if layer.mesh_transform {
                    sample.bezier_patch
                } else {
                    None
                };
                let velvety_patch = self
                    .velvety_rt
                    .as_ref()
                    .and_then(|vrt| vrt.patch_for_layer(global_layer_idx))
                    .copied();

                if (authored_patch.is_some() || velvety_patch.is_some())
                    && let Some(icon_idx) = sample.icon_idx
                    && let Some(icon) = self.data.icons.get(icon_idx as usize)
                    && icon.width > 0.0
                    && icon.height > 0.0
                {
                    let total_ox = icon.origin_x + sample.origin[0];
                    let total_oy = icon.origin_y + sample.origin[1];
                    let base_x = world_pos[0] - (world_mat[0] * total_ox + world_mat[1] * total_oy);
                    let base_y = world_pos[1] - (world_mat[2] * total_ox + world_mat[3] * total_oy);
                    let domain = [
                        world_mat[0] * icon.width,
                        world_mat[1] * icon.height,
                        base_x,
                        world_mat[2] * icon.width,
                        world_mat[3] * icon.height,
                        base_y,
                    ];

                    if let Some(patch) = authored_patch
                        && let Some(ffd) = ActiveFfd::from_domain(domain, &patch)
                        && self.ffd_pool.len() < u16::MAX as usize
                    {
                        let idx = self.ffd_pool.len() as u16;
                        self.ffd_pool.push(ffd);
                        if ffd_count < MAX_FFD_STACK {
                            ffd_indices[ffd_count] = idx;
                            ffd_count += 1;
                        }
                        // `meshSyncChildMask & 8 != 0` propagates FFD to children (`sub_140521fe0`).
                        if (layer.mesh_sync_child_mask & 8) != 0 {
                            child_ffd_idx = Some(idx);
                        }
                    }

                    if let Some(vpatch) = velvety_patch
                        && let Some(ffd) = ActiveFfd::from_domain(domain, &vpatch)
                        && self.ffd_pool.len() < u16::MAX as usize
                    {
                        let idx = self.ffd_pool.len() as u16;
                        self.ffd_pool.push(ffd);
                        if ffd_count < MAX_FFD_STACK {
                            ffd_indices[ffd_count] = idx;
                            ffd_count += 1;
                        }
                        if child_ffd_idx.is_none() && (layer.mesh_sync_child_mask & 8) != 0 {
                            child_ffd_idx = Some(idx);
                        }
                    }
                }
            }

            let tint_alpha_zero = (world_tint & 0xff) == 0;
            let self_visible = ov.visible && world_opa > 0.0 && !tint_alpha_zero;

            // Store evaluated state for children and queries (`MotionLayerGetter`, `get_marker_position`, `get_layer_bounds`).
            self.eval_pool[eval_base + i] = EvalLayerState {
                active: true,
                visible: self_visible,
                branch_visible: true,
                flip: world_flip,
                angle_deg: world_angle,
                zoom: world_zoom,
                slant: world_slant,
                mat: world_mat,
                pos: world_pos,
                opacity: world_opa,
                color_tint: world_tint,
                color_add: world_cadd,
                color_mul: world_cmul,
                clip_rect: active_clip,
                child_ffd_idx,
                bounds: computed_bounds,
            };

            // Find nearest active ancestor mask owner (`StencilComposite` or `Obj(WriteMask)`) in
            // this motion (`sub_14050bf90` `field_3f0`). An inactive (`Empty`) `StencilComposite`
            // acts as an unmasked passthrough container.
            let mut stencil_parent: Option<u16> = None;
            let mut sp_cur = layer.parent_rel;
            while sp_cur >= 0 {
                let sp_idx = sp_cur as usize;
                let sp_layer = &layers[sp_idx];
                let is_mask_owner = sp_layer.layer_type == LayerType::StencilComposite
                    || (sp_layer.layer_type == LayerType::Obj
                        && sp_layer.stencil_type == StencilType::WriteMask);
                if is_mask_owner {
                    if self.draw_scratch[draw_base + sp_idx].active {
                        stencil_parent = u16::try_from(sp_idx).ok();
                    }
                    break;
                }
                sp_cur = sp_layer.parent_rel;
            }

            // Stage per-layer draw/recursion data for Pass 2 back-to-front emission (`sub_14050bf90`).
            if self_visible
                && matches!(
                    layer.layer_type,
                    LayerType::Obj | LayerType::StencilComposite | LayerType::Motion
                )
            {
                self.draw_scratch[draw_base + i] = EvalDrawSlot {
                    active: true,
                    layer_time,
                    sample,
                    stencil_parent,
                    use_mask_child: None,
                    ffd_count: ffd_count as u8,
                    ffd_indices,
                };
            }

            i += 1;
        }

        // Link active `StencilComposite(UseMask)` layers directly under a `LayerType::Motion`
        // parent (e.g. E-mote `all_parts/タイムライン構造 [0] 全体構造` -> `[1] stencil(UseMask)`)
        // so the parent draws color+stencil and its `UseMask` child clips strictly to the parent's
        // pixel-perfect alpha silhouette.
        for idx in 0..layer_count {
            let l = &layers[idx];
            if l.layer_type == LayerType::StencilComposite
                && l.stencil_type == StencilType::UseMask
                && self.draw_scratch[draw_base + idx].active
                && l.parent_rel >= 0
            {
                let p = l.parent_rel as usize;
                if layers[p].layer_type == LayerType::Motion
                    && self.draw_scratch[draw_base + p].active
                    && self.draw_scratch[draw_base + p].use_mask_child.is_none()
                {
                    self.draw_scratch[draw_base + p].use_mask_child = u16::try_from(idx).ok();
                    self.draw_scratch[draw_base + idx].stencil_parent = u16::try_from(p).ok();
                }
            }
        }

        // Pass 2 (`sgre_steam.exe` `sub_14050bf90` @ `0x14050bf90` / `sub_14050c680`):
        // Iterates `motion.priority` in REVERSE (`(len - 1)..=0`), matching `field_220[v5 - v7 - 1]`
        // in `sub_14050bf90`. For equal Z, this preserves exact M2LIB traversal order (parents
        // before children when `priority = [N-1..0]`); final cross-subtree depth ordering is then
        // resolved by `DrawList::sort_by_z_back_to_front` using `world_pos[2]` (`field_28`).
        let priority_order = self.data.motion_priority_order(motion_idx, motion_time);
        let order_len = priority_order.map_or(layer_count, <[u32]>::len);

        let resolve_order_idx = |pos: usize| -> Option<usize> {
            let rev = order_len - 1 - pos;
            match priority_order {
                Some(ord) => {
                    let idx = ord[rev] as usize;
                    (idx < layer_count).then_some(idx)
                }
                None => Some(rev),
            }
        };

        for pos in 0..order_len {
            let Some(i) = resolve_order_idx(pos) else {
                continue;
            };
            let slot = self.draw_scratch[draw_base + i];
            if !slot.active || slot.stencil_parent.is_some() {
                continue;
            }
            let st = self.eval_pool[eval_base + i];
            if !st.active || !st.visible {
                continue;
            }
            let layer = &layers[i];

            if layer.layer_type == LayerType::StencilComposite {
                if layer.stencil_type == StencilType::WriteMask {
                    // UI wipe mask (`MSGWIN/show`, `name/wipe_S_show`, `titlelogo/show`):
                    // Open stencil-only write scope (`PushMask`), draw mask icon without color,
                    // switch to stencil test (`UseMask`), draw active descendants, then `PopMask`.
                    let has_mask_icon = mode != EvalMode::AnchorsOnly
                        && slot
                            .sample
                            .icon_idx
                            .and_then(|idx| self.data.icons.get(idx as usize))
                            .and_then(|ic| self.data.atlases.get(ic.atlas_index as usize))
                            .is_some_and(|a| a.width > 0 && a.height > 0);
                    if has_mask_icon
                        && let Some(icon_idx) = slot.sample.icon_idx
                        && let Some(icon) = self.data.icons.get(icon_idx as usize)
                        && let Some(atlas) = self.data.atlases.get(icon.atlas_index as usize)
                    {
                        if let Some(dl) = draw_list.as_deref_mut() {
                            dl.push_mask_op(MaskOp::PushMask);
                        }
                        let bounds = emit_icon_geometry(
                            self.data,
                            icon,
                            atlas.width,
                            atlas.height,
                            layer,
                            &slot.sample,
                            st.mat,
                            st.pos,
                            st.opacity,
                            st.color_tint,
                            st.color_mul,
                            st.color_add,
                            MaskOp::None,
                            st.clip_rect,
                            &self.ffd_pool,
                            &slot.ffd_indices[..slot.ffd_count as usize],
                            draw_list.as_deref_mut(),
                        );
                        self.eval_pool[eval_base + i].bounds = bounds;
                        if let Some(dl) = draw_list.as_deref_mut() {
                            dl.set_last_mask_wipe(slot.sample.mask_wipe);
                            dl.push_mask_op(MaskOp::UseMask);
                        }
                        let parent_u16 = i as u16;
                        for cpos in 0..order_len {
                            let Some(ci) = resolve_order_idx(cpos) else {
                                continue;
                            };
                            let cslot = self.draw_scratch[draw_base + ci];
                            if !cslot.active || cslot.stencil_parent != Some(parent_u16) {
                                continue;
                            }
                            self.emit_single_layer_draw(
                                layers,
                                eval_base,
                                ci,
                                cslot,
                                MaskOp::None,
                                motion_is_param,
                                clock_time,
                                depth,
                                mode,
                                draw_list.as_deref_mut(),
                            );
                        }
                        if let Some(dl) = draw_list.as_deref_mut() {
                            dl.push_mask_op(MaskOp::PopMask);
                        }
                    }
                } else {
                    // Non-WriteMask `StencilComposite` container whose parent was not a `Motion`:
                    // emit active descendants in back-to-front order.
                    let parent_u16 = i as u16;
                    for cpos in 0..order_len {
                        let Some(ci) = resolve_order_idx(cpos) else {
                            continue;
                        };
                        let cslot = self.draw_scratch[draw_base + ci];
                        if !cslot.active || cslot.stencil_parent != Some(parent_u16) {
                            continue;
                        }
                        self.emit_single_layer_draw(
                            layers,
                            eval_base,
                            ci,
                            cslot,
                            MaskOp::None,
                            motion_is_param,
                            clock_time,
                            depth,
                            mode,
                            draw_list.as_deref_mut(),
                        );
                    }
                }
                continue;
            }

            if layer.layer_type == LayerType::Obj && layer.stencil_type == StencilType::WriteMask {
                // Visible E-mote sprite that also writes stencil for its children (e.g.
                // `body_parts/全身変形基礎 [22, 105, 129]` sleeve/arm shadows).
                if let Some(dl) = draw_list.as_deref_mut() {
                    dl.push_mask_op(MaskOp::PushColorMask);
                }
                self.emit_single_layer_draw(
                    layers,
                    eval_base,
                    i,
                    slot,
                    MaskOp::None,
                    motion_is_param,
                    clock_time,
                    depth,
                    mode,
                    draw_list.as_deref_mut(),
                );
                if let Some(dl) = draw_list.as_deref_mut() {
                    dl.push_mask_op(MaskOp::UseMask);
                }
                let parent_u16 = i as u16;
                for cpos in 0..order_len {
                    let Some(ci) = resolve_order_idx(cpos) else {
                        continue;
                    };
                    let cslot = self.draw_scratch[draw_base + ci];
                    if !cslot.active || cslot.stencil_parent != Some(parent_u16) {
                        continue;
                    }
                    self.emit_single_layer_draw(
                        layers,
                        eval_base,
                        ci,
                        cslot,
                        MaskOp::None,
                        motion_is_param,
                        clock_time,
                        depth,
                        mode,
                        draw_list.as_deref_mut(),
                    );
                }
                if let Some(dl) = draw_list.as_deref_mut() {
                    dl.push_mask_op(MaskOp::PopMask);
                }
                continue;
            }

            if let Some(mask_child_u16) = slot.use_mask_child {
                // E-mote parent-alpha silhouette clip (`all_parts/タイムライン構造 [0] 全体構造`
                // -> `[1] stencil(UseMask)`): draw the parent motion in color + stencil write
                // (Z-sorted internally), then switch to `UseMask` and draw the child halftone /
                // shading layers strictly inside the silhouette. If the `UseMask` child emits no
                // commands on this frame (e.g. inactive `all_parts/全体構造 [10]/[35]` or
                // `head_parts/頭部全体変形 [19]`), unwrap the empty scope so outer Z-sorting can
                // freely interleave submotions (e.g. back hair behind shirt collar).
                let push_idx = draw_list.as_deref().map(|dl| dl.commands().len());
                if let Some(dl) = draw_list.as_deref_mut() {
                    dl.push_mask_op(MaskOp::PushColorMask);
                }
                let body_start = draw_list.as_deref().map_or(0, |dl| dl.commands().len());
                self.emit_single_layer_draw(
                    layers,
                    eval_base,
                    i,
                    slot,
                    MaskOp::None,
                    motion_is_param,
                    clock_time,
                    depth,
                    mode,
                    draw_list.as_deref_mut(),
                );
                let use_idx = draw_list.as_deref().map(|dl| dl.commands().len());
                if let Some(dl) = draw_list.as_deref_mut() {
                    dl.push_mask_op(MaskOp::UseMask);
                }
                let masked_start = draw_list.as_deref().map_or(0, |dl| dl.commands().len());
                for cpos in 0..order_len {
                    let Some(ci) = resolve_order_idx(cpos) else {
                        continue;
                    };
                    let cslot = self.draw_scratch[draw_base + ci];
                    if !cslot.active || cslot.stencil_parent != Some(mask_child_u16) {
                        continue;
                    }
                    self.emit_single_layer_draw(
                        layers,
                        eval_base,
                        ci,
                        cslot,
                        MaskOp::None,
                        motion_is_param,
                        clock_time,
                        depth,
                        mode,
                        draw_list.as_deref_mut(),
                    );
                }
                if let Some(dl) = draw_list.as_deref_mut() {
                    let end = dl.commands().len();
                    if end > masked_start
                        && let Some(ui) = use_idx
                    {
                        // Non-empty `UseMask` section: sort body and masked sections independently
                        // around `UseMask`, then close with `PopMask`.
                        dl.sort_subslice_by_z_back_to_front(body_start, ui);
                        dl.sort_subslice_by_z_back_to_front(masked_start, end);
                        dl.push_mask_op(MaskOp::PopMask);
                    } else if let (Some(pi), Some(ui)) = (push_idx, use_idx) {
                        // Empty `UseMask` section: remove `UseMask` and `PushColorMask` so outer
                        // Z-sorting interleaves this motion's commands freely with siblings.
                        dl.remove_state_only_at(ui);
                        dl.remove_state_only_at(pi);
                    }
                }
                continue;
            }

            self.emit_single_layer_draw(
                layers,
                eval_base,
                i,
                slot,
                MaskOp::None,
                motion_is_param,
                clock_time,
                depth,
                mode,
                draw_list.as_deref_mut(),
            );
        }

        // Release nested scratch slices back to the caller while preserving root `eval_pool`
        // entries for `MotionLayerGetter` / `get_layer_bounds` / `get_marker_position`.
        self.draw_scratch.truncate(draw_base);
        if !is_root {
            self.eval_pool.truncate(eval_base);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_single_layer_draw(
        &mut self,
        layers: &'a [LayerDef],
        eval_base: usize,
        i: usize,
        slot: EvalDrawSlot,
        effective_mask_op: MaskOp,
        parent_is_param: bool,
        clock_time: f32,
        depth: usize,
        mode: EvalMode,
        mut draw_list: Option<&mut DrawList>,
    ) {
        let st = self.eval_pool[eval_base + i];
        if !st.active || !st.visible {
            return;
        }
        let layer = &layers[i];

        if mode != EvalMode::AnchorsOnly
            && layer.layer_type == LayerType::Obj
            && let Some(icon_idx) = slot.sample.icon_idx
            && let Some(icon) = self.data.icons.get(icon_idx as usize)
            && let Some(atlas) = self.data.atlases.get(icon.atlas_index as usize)
            && atlas.width > 0
            && atlas.height > 0
        {
            let bounds = emit_icon_geometry(
                self.data,
                icon,
                atlas.width,
                atlas.height,
                layer,
                &slot.sample,
                st.mat,
                st.pos,
                st.opacity,
                st.color_tint,
                st.color_mul,
                st.color_add,
                effective_mask_op,
                st.clip_rect,
                &self.ffd_pool,
                &slot.ffd_indices[..slot.ffd_count as usize],
                draw_list.as_deref_mut(),
            );
            self.eval_pool[eval_base + i].bounds = bounds;
        }

        if layer.layer_type == LayerType::Motion
            && let Some(authored_child_idx) = slot.sample.nested_motion_idx
        {
            let child_ov = self
                .child_overrides
                .and_then(|m| m.get(layer.label.as_str()));
            if let Some(ov) = child_ov
                && (!ov.visible || ov.opacity <= 0.0)
            {
                return;
            }
            let child_motion_idx = child_ov
                .and_then(|ov| ov.motion_override.as_ref())
                .and_then(|(cname, mname)| {
                    self.data
                        .find_chara(cname)
                        .and_then(|ci| self.data.find_motion(ci, mname))
                })
                .unwrap_or(authored_child_idx);

            let child_mdef = &self.data.motions[child_motion_idx as usize];
            // When the parent motion/layer is parameterized (e.g. `MSGWIN/name_on` -> `namewin`
            // -> `name_show`), `slot.layer_time` is a selector index rather than elapsed time;
            // propagate the ancestor's running `clock_time` so non-parameterized sub-animations
            // (`name/wipe_S_show`, `MSGWIN/wait`) animate instead of freezing at `t = 0`.
            let raw_child_clock = if let Some(explicit_frame) =
                child_ov.and_then(|ov| ov.frame_override)
            {
                explicit_frame
            } else if parent_is_param || layer.parameterize.is_some() {
                clock_time + slot.sample.nested_time_offset
            } else {
                (slot.layer_time - slot.sample.keyframe_start_time) + slot.sample.nested_time_offset
            };
            let wrapped_child_time = wrap_child_motion_time(child_mdef, raw_child_clock);

            // Push ancestor layout labels (e.g. `lay01` for `lay01::select`, `lay01::active`) and
            // this nested motion label (`bt_newgame`, `tg1`) BEFORE resolving `effective_motion_time`
            // so parameterized child motions read their scoped variables.
            let saved_depth = self.active_child_depth;
            let mut anc_labels: [&str; 8] = [""; 8];
            let mut anc_count = 0usize;
            let mut p_rel = layer.parent_rel;
            while p_rel >= 0 && anc_count < anc_labels.len() {
                let pl = &layers[p_rel as usize];
                if !pl.label.is_empty() {
                    anc_labels[anc_count] = pl.label.as_str();
                    anc_count += 1;
                }
                p_rel = pl.parent_rel;
            }
            for lbl in anc_labels[..anc_count].iter().rev() {
                if self.active_child_depth < MAX_NESTED_DEPTH {
                    self.active_child_stack[self.active_child_depth] = Some(*lbl);
                    self.active_child_depth += 1;
                }
            }
            if self.active_child_depth < MAX_NESTED_DEPTH {
                self.active_child_stack[self.active_child_depth] = Some(layer.label.as_str());
                self.active_child_depth += 1;
            }

            let child_time = self.effective_motion_time(child_motion_idx, wrapped_child_time);
            let child_clock = if child_mdef.parameterize.is_some() {
                raw_child_clock.max(0.0)
            } else {
                wrapped_child_time
            };

            let child_opa = match child_ov {
                Some(ov) => st.opacity * ov.opacity.clamp(0.0, 1.0),
                None => st.opacity,
            };
            let child_ctx = ParentContext {
                mat: st.mat,
                pos: st.pos,
                opacity: child_opa,
                color_tint: st.color_tint,
                color_mul: st.color_mul,
                color_add: st.color_add,
                clip_rect: st.clip_rect,
                ffd_count: slot.ffd_count as usize,
                ffd_indices: slot.ffd_indices,
            };
            self.eval_motion_recursive(
                child_motion_idx,
                child_time,
                child_clock,
                child_ctx,
                false,
                depth + 1,
                mode,
                draw_list,
            );
            for slot_idx in saved_depth..self.active_child_depth {
                self.active_child_stack[slot_idx] = None;
            }
            self.active_child_depth = saved_depth;
        }
    }
}

/// Mutable handle for per-layer runtime overrides (`SQMotionLayerSetter` @ `0x14027ef50`).
pub struct MotionLayerSetter<'p> {
    ov: &'p mut LayerOverride,
}

impl MotionLayerSetter<'_> {
    /// Sets self visibility (children remain visible unless `set_branch_visible(false)` is used).
    #[inline]
    pub fn set_visible(&mut self, visible: bool) -> &mut Self {
        self.ov.visible = visible;
        self
    }

    /// Sets visibility for this layer and its entire descendant subtree.
    #[inline]
    pub fn set_branch_visible(&mut self, visible: bool) -> &mut Self {
        self.ov.branch_visible = visible;
        self
    }

    /// Sets an additive `(x, y)` coordinate offset on this layer.
    #[inline]
    pub fn set_coord(&mut self, x: f32, y: f32) -> &mut Self {
        self.ov.coord_offset = [x, y];
        self
    }

    /// Sets the X coordinate offset (`setLeft`).
    #[inline]
    pub fn set_left(&mut self, x: f32) -> &mut Self {
        self.ov.coord_offset[0] = x;
        self
    }

    /// Sets the Y coordinate offset (`setTop`).
    #[inline]
    pub fn set_top(&mut self, y: f32) -> &mut Self {
        self.ov.coord_offset[1] = y;
        self
    }

    /// Sets horizontal and vertical flip XOR flags (`setFlip`).
    #[inline]
    pub fn set_flip(&mut self, fx: bool, fy: bool) -> &mut Self {
        self.ov.flip_xor = [fx, fy];
        self
    }

    /// Sets horizontal flip XOR flag (`setFlipX`).
    #[inline]
    pub fn set_flip_x(&mut self, fx: bool) -> &mut Self {
        self.ov.flip_xor[0] = fx;
        self
    }

    /// Sets vertical flip XOR flag (`setFlipY`).
    #[inline]
    pub fn set_flip_y(&mut self, fy: bool) -> &mut Self {
        self.ov.flip_xor[1] = fy;
        self
    }

    /// Sets multiplicative `(zx, zy)` scale overrides.
    #[inline]
    pub fn set_zoom(&mut self, zx: f32, zy: f32) -> &mut Self {
        self.ov.zoom_mul = [zx, zy];
        self
    }

    /// Sets additive `(sx, sy)` shear/slant overrides.
    #[inline]
    pub fn set_slant(&mut self, sx: f32, sy: f32) -> &mut Self {
        self.ov.slant_offset = [sx, sy];
        self
    }

    /// Sets additive rotation offset in degrees (`setAngleDeg`).
    #[inline]
    pub fn set_angle_deg(&mut self, deg: f32) -> &mut Self {
        self.ov.angle_offset_deg = deg;
        self
    }

    /// Sets additive rotation offset in radians (`setAngleRad`).
    #[inline]
    pub fn set_angle_rad(&mut self, rad: f32) -> &mut Self {
        self.ov.angle_offset_deg = rad / DEG_TO_RAD;
        self
    }

    /// Sets multiplicative opacity factor in `[0.0, 1.0]` (matching M2LIB `opacity / 255.0`).
    #[inline]
    pub fn set_opacity(&mut self, opacity_0_to_1: f32) -> &mut Self {
        self.ov.opacity_mul = opacity_0_to_1.clamp(0.0, 1.0);
        self
    }

    /// Sets multiplicative RGBA color override (`[1.0; 4]` is neutral).
    #[inline]
    pub fn set_color_multiply(&mut self, rgba: [f32; 4]) -> &mut Self {
        self.ov.color_mul = rgba;
        self
    }

    /// Sets additive RGBA color offset (`[0.0; 4]` is neutral).
    #[inline]
    pub fn set_color_add(&mut self, rgba: [f32; 4]) -> &mut Self {
        self.ov.color_add = rgba;
        self
    }

    /// Resets all overrides on this layer back to defaults.
    #[inline]
    pub fn reset(&mut self) -> &mut Self {
        *self.ov = LayerOverride::default();
        self
    }
}

/// Read-only view over a layer's overrides and last evaluated transform (`SQMotionLayerGetter` @
/// `0x14027e0c0`).
pub struct MotionLayerGetter<'p> {
    ov: &'p LayerOverride,
    state: Option<&'p EvalLayerState>,
}

impl MotionLayerGetter<'_> {
    /// Returns the layer's self visibility override (`getVisible`).
    #[inline]
    pub fn visible(&self) -> bool {
        self.ov.visible
    }

    /// Returns the layer's branch visibility override (`getBranchVisible`).
    #[inline]
    pub fn branch_visible(&self) -> bool {
        self.ov.branch_visible
    }

    /// Returns `true` if the layer was active and visible during the last evaluation (`getLayerVisible`).
    #[inline]
    pub fn layer_visible(&self) -> bool {
        self.state.is_some_and(|s| s.active && s.visible)
    }

    /// Returns the evaluated world X coordinate (`getLeft`).
    #[inline]
    pub fn left(&self) -> f32 {
        self.state.map_or(self.ov.coord_offset[0], |s| s.pos[0])
    }

    /// Returns the evaluated world Y coordinate (`getTop`).
    #[inline]
    pub fn top(&self) -> f32 {
        self.state.map_or(self.ov.coord_offset[1], |s| s.pos[1])
    }

    /// Returns the evaluated horizontal flip flag (`getFlipX`).
    #[inline]
    pub fn flip_x(&self) -> bool {
        self.state.map_or(self.ov.flip_xor[0], |s| s.flip[0])
    }

    /// Returns the evaluated vertical flip flag (`getFlipY`).
    #[inline]
    pub fn flip_y(&self) -> bool {
        self.state.map_or(self.ov.flip_xor[1], |s| s.flip[1])
    }

    /// Returns the evaluated X scale (`getZoomX`).
    #[inline]
    pub fn zoom_x(&self) -> f32 {
        self.state.map_or(self.ov.zoom_mul[0], |s| s.zoom[0])
    }

    /// Returns the evaluated Y scale (`getZoomY`).
    #[inline]
    pub fn zoom_y(&self) -> f32 {
        self.state.map_or(self.ov.zoom_mul[1], |s| s.zoom[1])
    }

    /// Returns the evaluated X slant (`getSlantX`).
    #[inline]
    pub fn slant_x(&self) -> f32 {
        self.state.map_or(self.ov.slant_offset[0], |s| s.slant[0])
    }

    /// Returns the evaluated Y slant (`getSlantY`).
    #[inline]
    pub fn slant_y(&self) -> f32 {
        self.state.map_or(self.ov.slant_offset[1], |s| s.slant[1])
    }

    /// Returns the evaluated rotation angle in degrees (`getAngleDeg`).
    #[inline]
    pub fn angle_deg(&self) -> f32 {
        self.state.map_or(self.ov.angle_offset_deg, |s| s.angle_deg)
    }

    /// Returns the evaluated rotation angle in radians (`getAngleRad`).
    #[inline]
    pub fn angle_rad(&self) -> f32 {
        self.angle_deg() * DEG_TO_RAD
    }

    /// Returns the evaluated opacity normalized to `[0.0, 1.0]` (`getOpacity`).
    #[inline]
    pub fn opacity(&self) -> f32 {
        self.state
            .map_or(self.ov.opacity_mul, |s| s.opacity / 255.0)
    }

    /// Returns the evaluated world-space bounding box of this layer, if any.
    #[inline]
    pub fn bounds(&self) -> Option<Rect2D> {
        self.state.and_then(|s| s.bounds)
    }
}

/// Samples a layer's sorted keyframe list at `time` (`sub_14050cea0`).
fn sample_layer_keyframes(
    data: &MotionData,
    layer: &LayerDef,
    kfs: &[Keyframe],
    time: f32,
    motion_last_time: f32,
) -> Option<SampledFrame> {
    if kfs.is_empty() {
        return None;
    }
    if time < kfs[0].time {
        return None;
    }
    let pos = kfs.partition_point(|k| k.time <= time);
    let mut i0 = pos.saturating_sub(1);
    let mut k0 = &kfs[i0];
    if matches!(k0.kind, KeyframeKind::Empty) {
        // Verified `sgre_steam.exe` `sub_14050f200` (`min(frame, lastTime - 1.0)`): M2LIB places
        // a sentinel `Empty` keyframe at `t == lastTime` on non-looping clips. When a finished
        // clip sits at `time >= lastTime`, hold the immediately preceding active keyframe instead
        // of vanishing into the end sentinel.
        if motion_last_time > 0.0
            && i0 > 0
            && i0 + 1 == kfs.len()
            && (k0.time - motion_last_time).abs() <= 1e-3
            && time >= motion_last_time
            && !matches!(kfs[i0 - 1].kind, KeyframeKind::Empty)
        {
            i0 -= 1;
            k0 = &kfs[i0];
        } else {
            return None;
        }
    }

    let can_interp = matches!(k0.kind, KeyframeKind::Interpolated)
        && i0 + 1 < kfs.len()
        && !matches!(kfs[i0 + 1].kind, KeyframeKind::Empty);

    if !can_interp {
        let bp = k0
            .bezier_patch_idx
            .and_then(|idx| data.bezier_patches.get(idx as usize).copied());
        return Some(SampledFrame {
            icon_idx: k0.icon_idx,
            nested_motion_idx: k0.nested_motion.map(|r| r.motion_idx),
            nested_time_offset: k0.nested_ctrl.time_offset,
            keyframe_start_time: k0.time,
            origin: k0.origin,
            coord: k0.coord,
            flip: k0.flip,
            angle_deg: k0.angle_deg,
            zoom: k0.zoom,
            slant: k0.slant,
            opacity: k0.opacity,
            colors: k0.colors,
            uniform_color: k0.uniform_color,
            color_weight: k0.color_weight,
            blend: k0.blend,
            raw_bm: k0.raw_bm,
            bezier_patch: bp,
            mask_wipe: k0
                .stencil_wipe
                .map(|w| compute_mask_wipe(w.reverse, w.rate, w.softness)),
        });
    }

    let k1 = &kfs[i0 + 1];
    let dt = k1.time - k0.time;
    if dt <= f32::EPSILON {
        let bp = k0
            .bezier_patch_idx
            .and_then(|idx| data.bezier_patches.get(idx as usize).copied());
        return Some(SampledFrame {
            icon_idx: k0.icon_idx,
            nested_motion_idx: k0.nested_motion.map(|r| r.motion_idx),
            nested_time_offset: k0.nested_ctrl.time_offset,
            keyframe_start_time: k0.time,
            origin: k0.origin,
            coord: k0.coord,
            flip: k0.flip,
            angle_deg: k0.angle_deg,
            zoom: k0.zoom,
            slant: k0.slant,
            opacity: k0.opacity,
            colors: k0.colors,
            uniform_color: k0.uniform_color,
            color_weight: k0.color_weight,
            blend: k0.blend,
            raw_bm: k0.raw_bm,
            bezier_patch: bp,
            mask_wipe: k0
                .stencil_wipe
                .map(|w| compute_mask_wipe(w.reverse, w.rate, w.softness)),
        });
    }

    let mut elapsed = time - k0.time;
    if k0.time_interval > 0 {
        let ti = k0.time_interval as f32;
        elapsed = (elapsed / ti).trunc() * ti;
    }
    let raw_t = (elapsed / dt).clamp(0.0, 1.0);

    // Coord (`sub_140529790`).
    let u_coord = data.evaluate_easing(k0.curves.coord, raw_t);
    let coord = if let Some(cp_idx) = k0.coord_path_idx
        && let Some(path) = data.coord_paths.get(cp_idx as usize)
    {
        let [px, py] = evaluate_coord_path(path, u_coord);
        let dx = k1.coord[0] - k0.coord[0];
        let dy = k1.coord[1] - k0.coord[1];
        [
            k0.coord[0] + dx * px - dy * py,
            k0.coord[1] + dy * px + dx * py,
            lerp(k0.coord[2], k1.coord[2], u_coord),
        ]
    } else {
        [
            lerp(k0.coord[0], k1.coord[0], u_coord),
            lerp(k0.coord[1], k1.coord[1], u_coord),
            lerp(k0.coord[2], k1.coord[2], u_coord),
        ]
    };

    // Angle (`sub_140529480`, degrees).
    let u_angle = data.evaluate_easing(k0.curves.angle, raw_t);
    let angle_deg =
        interpolate_angle_deg(k0.angle_deg, k1.angle_deg, u_angle, layer.rotate_transition);

    // Zoom & slant (`sub_1405299a0`).
    let u_zoom = data.evaluate_easing(k0.curves.zoom, raw_t);
    let zoom = [
        lerp(k0.zoom[0], k1.zoom[0], u_zoom),
        lerp(k0.zoom[1], k1.zoom[1], u_zoom),
    ];
    let u_slant = data.evaluate_easing(k0.curves.slant, raw_t);
    let slant = [
        lerp(k0.slant[0], k1.slant[0], u_slant),
        lerp(k0.slant[1], k1.slant[1], u_slant),
    ];

    // Opacity (linear in `sub_14050cea0`).
    let opacity = lerp(k0.opacity, k1.opacity, raw_t).clamp(0.0, 255.0);

    // Packed colors (`sub_1405295c0`).
    let u_color = data.evaluate_easing(k0.curves.color, raw_t);
    let uniform_color = k0.uniform_color && k1.uniform_color;
    let colors = if uniform_color {
        let c = lerp_packed_color(k0.colors[0], k1.colors[0], u_color);
        [c; 4]
    } else {
        [
            lerp_packed_color(k0.colors[0], k1.colors[0], u_color),
            lerp_packed_color(k0.colors[1], k1.colors[1], u_color),
            lerp_packed_color(k0.colors[2], k1.colors[2], u_color),
            lerp_packed_color(k0.colors[3], k1.colors[3], u_color),
        ]
    };
    let color_weight = if layer.has_color_modifier {
        lerp_packed_color(k0.color_weight, k1.color_weight, u_color)
    } else {
        k0.color_weight
    };

    // 4x4 Bezier FFD patch (`sub_140555c00`).
    let bezier_patch = if layer.mesh_transform {
        match (k0.bezier_patch_idx, k1.bezier_patch_idx) {
            (Some(i0), Some(i1)) => {
                let p0 = data.bezier_patches[i0 as usize];
                let p1 = data.bezier_patches[i1 as usize];
                Some(lerp_bezier_patch(&p0, &p1, raw_t))
            }
            (Some(i0), None) => {
                let p0 = data.bezier_patches[i0 as usize];
                Some(lerp_bezier_patch(&p0, &IDENTITY_BEZIER_PATCH, raw_t))
            }
            (None, Some(i1)) => {
                let p1 = data.bezier_patches[i1 as usize];
                Some(lerp_bezier_patch(&IDENTITY_BEZIER_PATCH, &p1, raw_t))
            }
            (None, None) => None,
        }
    } else {
        None
    };

    // Stencil wipe (`content.stc`, `sgre_steam.exe` `sub_14050cea0`).
    let mask_wipe = k0.stencil_wipe.map(|w0| {
        let (rate, softness) = match k1.stencil_wipe {
            Some(w1) => {
                let u_wipe = data.evaluate_easing(w0.curve, raw_t);
                (
                    lerp(w0.rate, w1.rate, u_wipe),
                    lerp(w0.softness, w1.softness, u_wipe),
                )
            }
            None => (w0.rate, w0.softness),
        };
        compute_mask_wipe(w0.reverse, rate, softness)
    });

    Some(SampledFrame {
        icon_idx: k0.icon_idx,
        nested_motion_idx: k0.nested_motion.map(|r| r.motion_idx),
        nested_time_offset: k0.nested_ctrl.time_offset,
        keyframe_start_time: k0.time,
        origin: k0.origin,
        coord,
        flip: k0.flip,
        angle_deg,
        zoom,
        slant,
        opacity,
        colors,
        uniform_color,
        color_weight,
        blend: k0.blend,
        raw_bm: k0.raw_bm,
        bezier_patch,
        mask_wipe,
    })
}

/// Computes the stencil wipe `[alpha_scale, alpha_offset]` remap matching `sgre_steam.exe`
/// `sub_14050cea0` (`0x1405bef9c=1.0`, `0x1406024a0=1024.0`, `0x140653c84=1023.0`) and
/// `sub_14050bf90`.
///
/// The mask fragment shader evaluates `clamp(tex.a * scale + offset, 0.0, 1.0)`:
/// - `reverse == false`: `tex.a * slope + offset`
/// - `reverse == true`: `(1.0 - tex.a) * slope + offset = tex.a * (-slope) + (slope + offset)`
#[inline]
fn compute_mask_wipe(reverse: bool, rate: f32, softness: f32) -> [f32; 2] {
    let slope = 1024.0 / (softness * 1023.0 + 1.0);
    let offset = 1.0 - (slope + 1.0) * rate;
    if reverse {
        [-slope, slope + offset]
    } else {
        [slope, offset]
    }
}

/// Emits geometry for one sprite or pre-triangulated mesh icon directly into `draw_list` (when
/// provided) and returns its world-space bounding rectangle.
#[allow(clippy::too_many_arguments)]
fn emit_icon_geometry(
    data: &MotionData,
    icon: &crate::model::IconDef,
    atlas_w: u32,
    atlas_h: u32,
    layer: &LayerDef,
    sample: &SampledFrame,
    world_mat: [f32; 4],
    world_pos: [f32; 3],
    world_opa: f32,
    world_tint: u32,
    world_cmul: [f32; 4],
    world_cadd: [f32; 4],
    mask_op: MaskOp,
    clip_rect: Option<Rect2D>,
    ffd_pool: &[ActiveFfd],
    ffd_chain: &[u16],
    draw_list: Option<&mut DrawList>,
) -> Option<Rect2D> {
    let inv_aw = 1.0 / (atlas_w as f32);
    let inv_ah = 1.0 / (atlas_h as f32);
    let opa_norm = (world_opa / 255.0).clamp(0.0, 1.0);
    let is_2x = BlendMode::raw_uses_2x_color(sample.raw_bm);

    // Precompute uniform vertex color (used by meshes and uniform quads).
    let tint_rgba = unpack_m2_color(world_tint, true);
    let corner_rgba = |c: u32| -> [f32; 4] {
        let base = unpack_m2_color(c, is_2x);
        [
            base[0] * tint_rgba[0] * world_cmul[0],
            base[1] * tint_rgba[1] * world_cmul[1],
            base[2] * tint_rgba[2] * world_cmul[2],
            (base[3] * tint_rgba[3] * world_cmul[3] * opa_norm).clamp(0.0, 1.0),
        ]
    };

    let apply_ffd = |mut p: [f32; 2]| -> [f32; 2] {
        for &fidx in ffd_chain {
            p = ffd_pool[fidx as usize].deform_point(p);
        }
        p
    };

    // Path A: Icon carries a pre-triangulated 2D mesh (`extra_chunks` vertices + tristrip + meshMatrix).
    if let Some(icon_mesh) = icon.mesh {
        let src_verts = &data.mesh_vertices[icon_mesh.vertices.as_range()];
        let src_indices = &data.mesh_indices[icon_mesh.indices.as_range()];
        if src_verts.is_empty() || src_indices.is_empty() {
            return None;
        }
        let color = corner_rgba(sample.colors[0]);
        let mm = icon_mesh.matrix;
        let ox = sample.origin[0];
        let oy = sample.origin[1];
        let min_px = icon.left;
        let max_px = icon.left + icon.width;
        let min_py = icon.top;
        let max_py = icon.top + icon.height;

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        if let Some(dl) = draw_list {
            let (vstart, istart) = dl.begin_mesh();
            let verts_out = dl.vertices_mut();
            verts_out.reserve(src_verts.len());
            for &[vx, vy] in src_verts {
                let local_x = mm[0] * vx + mm[1] * vy + mm[2];
                let local_y = mm[3] * vx + mm[4] * vy + mm[5];

                let sx = local_x - ox;
                let sy = local_y - oy;
                let wx = world_pos[0] + world_mat[0] * sx + world_mat[1] * sy;
                let wy = world_pos[1] + world_mat[2] * sx + world_mat[3] * sy;
                let pos = apply_ffd([wx, wy]);

                min_x = min_x.min(pos[0]);
                min_y = min_y.min(pos[1]);
                max_x = max_x.max(pos[0]);
                max_y = max_y.max(pos[1]);

                let px = (icon.left + local_x + icon.origin_x).clamp(min_px, max_px);
                let py = (icon.top + local_y + icon.origin_y).clamp(min_py, max_py);
                let u = (px * inv_aw).clamp(0.0, 1.0);
                let v = (py * inv_ah).clamp(0.0, 1.0);

                verts_out.push(Vertex2D {
                    pos,
                    uv: [u, v],
                    color,
                });
            }

            let indices_out = dl.indices_mut();
            indices_out.reserve(src_indices.len());
            for &idx in src_indices {
                indices_out.push(vstart + idx);
            }
            dl.finish_mesh(
                vstart,
                istart,
                icon.atlas_index as usize,
                sample.blend,
                world_cadd,
                mask_op,
                clip_rect,
            );
            dl.set_last_z(world_pos[2]);
        } else {
            for &[vx, vy] in src_verts {
                let local_x = mm[0] * vx + mm[1] * vy + mm[2];
                let local_y = mm[3] * vx + mm[4] * vy + mm[5];
                let sx = local_x - ox;
                let sy = local_y - oy;
                let pos = apply_ffd([
                    world_pos[0] + world_mat[0] * sx + world_mat[1] * sy,
                    world_pos[1] + world_mat[2] * sx + world_mat[3] * sy,
                ]);
                min_x = min_x.min(pos[0]);
                min_y = min_y.min(pos[1]);
                max_x = max_x.max(pos[0]);
                max_y = max_y.max(pos[1]);
            }
        }

        return if min_x <= max_x && min_y <= max_y {
            Some(Rect2D::new(min_x, min_y, max_x, max_y))
        } else {
            None
        };
    }

    if icon.width <= 0.0 || icon.height <= 0.0 {
        return None;
    }

    let total_ox = icon.origin_x + sample.origin[0];
    let total_oy = icon.origin_y + sample.origin[1];
    let u0 = (icon.left * inv_aw).clamp(0.0, 1.0);
    let v0 = (icon.top * inv_ah).clamp(0.0, 1.0);
    let u1 = ((icon.left + icon.width) * inv_aw).clamp(0.0, 1.0);
    let v1 = ((icon.top + icon.height) * inv_ah).clamp(0.0, 1.0);

    // Path B: Subdivided grid when deformed by an FFD lattice without an explicit `IconMesh`.
    if !ffd_chain.is_empty() {
        let div = usize::from(layer.mesh_division.clamp(2, 16));
        let cols = div + 1;
        let rows = div + 1;
        let inv_div = 1.0 / (div as f32);
        let color = corner_rgba(sample.colors[0]);

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        if let Some(dl) = draw_list {
            let (vstart, istart) = dl.begin_mesh();
            let verts_out = dl.vertices_mut();
            verts_out.reserve(cols * rows);
            for r in 0..rows {
                let gy = (r as f32) * inv_div;
                let ly = gy * icon.height - total_oy;
                let v = lerp(v0, v1, gy);
                for c in 0..cols {
                    let gx = (c as f32) * inv_div;
                    let lx = gx * icon.width - total_ox;
                    let u = lerp(u0, u1, gx);
                    let pos = apply_ffd([
                        world_pos[0] + world_mat[0] * lx + world_mat[1] * ly,
                        world_pos[1] + world_mat[2] * lx + world_mat[3] * ly,
                    ]);
                    min_x = min_x.min(pos[0]);
                    min_y = min_y.min(pos[1]);
                    max_x = max_x.max(pos[0]);
                    max_y = max_y.max(pos[1]);
                    verts_out.push(Vertex2D {
                        pos,
                        uv: [u, v],
                        color,
                    });
                }
            }
            let indices_out = dl.indices_mut();
            indices_out.reserve(div * div * 6);
            for r in 0..div {
                for c in 0..div {
                    let a = vstart + (r * cols + c) as u32;
                    let b = a + 1;
                    let d = a + cols as u32;
                    let e = d + 1;
                    indices_out.extend_from_slice(&[a, b, e, a, e, d]);
                }
            }
            dl.finish_mesh(
                vstart,
                istart,
                icon.atlas_index as usize,
                sample.blend,
                world_cadd,
                mask_op,
                clip_rect,
            );
            dl.set_last_z(world_pos[2]);
        } else {
            for r in 0..rows {
                let ly = ((r as f32) * inv_div) * icon.height - total_oy;
                for c in 0..cols {
                    let lx = ((c as f32) * inv_div) * icon.width - total_ox;
                    let pos = apply_ffd([
                        world_pos[0] + world_mat[0] * lx + world_mat[1] * ly,
                        world_pos[1] + world_mat[2] * lx + world_mat[3] * ly,
                    ]);
                    min_x = min_x.min(pos[0]);
                    min_y = min_y.min(pos[1]);
                    max_x = max_x.max(pos[0]);
                    max_y = max_y.max(pos[1]);
                }
            }
        }
        return Some(Rect2D::new(min_x, min_y, max_x, max_y));
    }

    // Path C: Standard 4-vertex quad (TL, TR, BR, BL).
    let x0 = -total_ox;
    let y0 = -total_oy;
    let x1 = icon.width - total_ox;
    let y1 = icon.height - total_oy;

    let xform = |lx: f32, ly: f32| -> [f32; 2] {
        [
            world_pos[0] + world_mat[0] * lx + world_mat[1] * ly,
            world_pos[1] + world_mat[2] * lx + world_mat[3] * ly,
        ]
    };

    let p0 = xform(x0, y0);
    let p1 = xform(x1, y0);
    let p2 = xform(x1, y1);
    let p3 = xform(x0, y1);

    let min_x = p0[0].min(p1[0]).min(p2[0]).min(p3[0]);
    let min_y = p0[1].min(p1[1]).min(p2[1]).min(p3[1]);
    let max_x = p0[0].max(p1[0]).max(p2[0]).max(p3[0]);
    let max_y = p0[1].max(p1[1]).max(p2[1]).max(p3[1]);

    if let Some(dl) = draw_list {
        let (c0, c1, c2, c3) = if sample.uniform_color {
            let c = corner_rgba(sample.colors[0]);
            (c, c, c, c)
        } else {
            (
                corner_rgba(sample.colors[0]),
                corner_rgba(sample.colors[1]),
                corner_rgba(sample.colors[2]),
                corner_rgba(sample.colors[3]),
            )
        };
        let quad = [
            Vertex2D {
                pos: p0,
                uv: [u0, v0],
                color: c0,
            },
            Vertex2D {
                pos: p1,
                uv: [u1, v0],
                color: c1,
            },
            Vertex2D {
                pos: p2,
                uv: [u1, v1],
                color: c2,
            },
            Vertex2D {
                pos: p3,
                uv: [u0, v1],
                color: c3,
            },
        ];
        dl.push_quad(
            quad,
            icon.atlas_index as usize,
            sample.blend,
            world_cadd,
            mask_op,
            clip_rect,
        );
        dl.set_last_z(world_pos[2]);
    }

    Some(Rect2D::new(min_x, min_y, max_x, max_y))
}

/// Uniform identity 4x4 bicubic Bezier grid over `[0, 1] x [0, 1]`.
const IDENTITY_BEZIER_PATCH: [[f32; 2]; 16] = [
    [0.0, 0.0],
    [1.0 / 3.0, 0.0],
    [2.0 / 3.0, 0.0],
    [1.0, 0.0],
    [0.0, 1.0 / 3.0],
    [1.0 / 3.0, 1.0 / 3.0],
    [2.0 / 3.0, 1.0 / 3.0],
    [1.0, 1.0 / 3.0],
    [0.0, 2.0 / 3.0],
    [1.0 / 3.0, 2.0 / 3.0],
    [2.0 / 3.0, 2.0 / 3.0],
    [1.0, 2.0 / 3.0],
    [0.0, 1.0],
    [1.0 / 3.0, 1.0],
    [2.0 / 3.0, 1.0],
    [1.0, 1.0],
];

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_bezier_patch(a: &[[f32; 2]; 16], b: &[[f32; 2]; 16], t: f32) -> [[f32; 2]; 16] {
    let mut out = [[0.0f32; 2]; 16];
    for i in 0..16 {
        out[i][0] = lerp(a[i][0], b[i][0], t);
        out[i][1] = lerp(a[i][1], b[i][1], t);
    }
    out
}

/// Evaluates cubic Bernstein basis `[B0(t), B1(t), B2(t), B3(t)]`.
#[inline]
fn bernstein3(t: f32) -> [f32; 4] {
    let omt = 1.0 - t;
    let omt2 = omt * omt;
    let t2 = t * t;
    [omt2 * omt, 3.0 * t * omt2, 3.0 * t2 * omt, t2 * t]
}

/// Exact M2LIB angle interpolation in degrees (`sub_140529480`).
#[inline]
fn interpolate_angle_deg(a0: f32, a1: f32, t: f32, rotate_transition: u8) -> f32 {
    if (a0 - a1).abs() <= f32::EPSILON {
        return a0;
    }
    if rotate_transition == 1 {
        return lerp(a0, a1, t).rem_euclid(360.0);
    }
    let mut target = a1;
    if a1 > a0 {
        if a1 - a0 > 180.0 {
            target -= 360.0;
        }
    } else if a0 - a1 > 180.0 {
        target += 360.0;
    }
    let mut res = lerp(a0, target, t);
    if res < 0.0 {
        res += 360.0;
    } else if res >= 360.0 {
        res -= 360.0;
    }
    res
}

/// Evaluates a curved 2D Bezier translation path (`content.cp`) in chord-space `[px, py]`.
fn evaluate_coord_path(path: &CoordPath, t: f32) -> [f32; 2] {
    let tc = t.clamp(0.0, 1.0);
    let seg_count = path.t.len().saturating_sub(1);
    if seg_count == 0 {
        return [tc, 0.0];
    }
    let mut seg = seg_count - 1;
    for i in 0..seg_count {
        if tc <= path.t[i + 1] {
            seg = i;
            break;
        }
    }
    let t0 = path.t[seg];
    let t1 = path.t[seg + 1];
    let local_t = if (t1 - t0).abs() > f32::EPSILON {
        ((tc - t0) / (t1 - t0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let base = seg * 3;
    if base + 3 >= path.x.len() || base + 3 >= path.y.len() {
        return [tc, 0.0];
    }
    let b = bernstein3(local_t);
    let px = b[0] * path.x[base]
        + b[1] * path.x[base + 1]
        + b[2] * path.x[base + 2]
        + b[3] * path.x[base + 3];
    let py = b[0] * path.y[base]
        + b[1] * path.y[base + 1]
        + b[2] * path.y[base + 2]
        + b[3] * path.y[base + 3];
    [px, py]
}

/// Exact M2LIB packed 32-bit color interpolation (`sub_1405295c0`, 256-step fixed point).
#[inline]
fn lerp_packed_color(c0: u32, c1: u32, t: f32) -> u32 {
    if c0 == c1 {
        return c0;
    }
    let w1 = (t.clamp(0.0, 1.0) * 256.0) as u32;
    let w0 = 256 - w1;
    let ch = |shift: u32| -> u32 {
        let a = (c0 >> shift) & 0xff;
        let b = (c1 >> shift) & 0xff;
        ((a * w0 + b * w1) >> 8).min(255)
    };
    (ch(24) << 24) | (ch(16) << 16) | (ch(8) << 8) | ch(0)
}

/// Exact M2LIB 2x color multiplication (`sub_14050d7b0` lines 22-35):
/// RGB channels multiply with `>> 7` (128 = 1.0), A channel multiplies with `/ 255`.
#[inline]
fn multiply_m2_color_2x(c1: u32, c2: u32) -> u32 {
    if c1 == 0x8080_80ff {
        return c2;
    }
    if c2 == 0x8080_80ff {
        return c1;
    }
    let r = (((c1 >> 24) * (c2 >> 24)) >> 7).min(255);
    let g = ((((c1 >> 16) & 0xff) * ((c2 >> 16) & 0xff)) >> 7).min(255);
    let b = ((((c1 >> 8) & 0xff) * ((c2 >> 8) & 0xff)) >> 7).min(255);
    let a = (((c1 & 0xff) * (c2 & 0xff)) / 255).min(255);
    (r << 24) | (g << 16) | (b << 8) | a
}

/// Unpacks an M2LIB `0xRR_GG_BB_AA` integer into normalized RGBA floats.
/// When `is_2x` is `true`, RGB uses `/ 128.0` (so `0x80` = `1.0`, `0xff` ~= `1.992`).
#[inline]
fn unpack_m2_color(c: u32, is_2x: bool) -> [f32; 4] {
    let rgb_div = if is_2x { 1.0 / 128.0 } else { 1.0 / 255.0 };
    [
        ((c >> 24) & 0xff) as f32 * rgb_div,
        ((c >> 16) & 0xff) as f32 * rgb_div,
        ((c >> 8) & 0xff) as f32 * rgb_div,
        (c & 0xff) as f32 / 255.0,
    ]
}

/// Composes a local 2x2 linear matrix `[m00, m01, m10, m11]` in `transformOrder` (`sub_14050ffb0`).
#[inline]
fn build_local_2x2(
    order: [TransformOp; 4],
    flip: [bool; 2],
    angle_deg: f32,
    zoom: [f32; 2],
    slant: [f32; 2],
) -> [f32; 4] {
    let mut m = [1.0f32, 0.0, 0.0, 1.0];
    for op in order {
        let op_m = match op {
            TransformOp::Flip => [
                if flip[0] { -1.0 } else { 1.0 },
                0.0,
                0.0,
                if flip[1] { -1.0 } else { 1.0 },
            ],
            TransformOp::Rotate => {
                let rad = angle_deg * DEG_TO_RAD;
                let (s, c) = rad.sin_cos();
                [c, -s, s, c]
            }
            TransformOp::Zoom => [zoom[0], 0.0, 0.0, zoom[1]],
            TransformOp::Slant => [1.0, slant[0], slant[1], 1.0],
        };
        m = mul_2x2(op_m, m);
    }
    m
}

/// Multiplies two row-major 2x2 matrices `a * b`.
#[inline]
fn mul_2x2(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}

/// Inverts a row-major 2x3 affine matrix `[a, b, tx, c, d, ty]` (`sub_1405273b0`).
#[inline]
fn invert_2x3(m: [f32; 6]) -> Option<[f32; 6]> {
    let det = m[0] * m[4] - m[1] * m[3];
    if !det.is_finite() || det.abs() <= 1e-6 {
        return None;
    }
    let inv = 1.0 / det;
    let a = m[4] * inv;
    let b = -m[1] * inv;
    let c = -m[3] * inv;
    let d = m[0] * inv;
    let tx = (m[1] * m[5] - m[4] * m[2]) * inv;
    let ty = (m[3] * m[2] - m[0] * m[5]) * inv;
    Some([a, b, tx, c, d, ty])
}

fn compute_box_bounds(
    mat: [f32; 4],
    pos: [f32; 3],
    origin: [f32; 2],
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
) -> Rect2D {
    let corners = [
        [x0 - origin[0], y0 - origin[1]],
        [x1 - origin[0], y0 - origin[1]],
        [x1 - origin[0], y1 - origin[1]],
        [x0 - origin[0], y1 - origin[1]],
    ];
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for [lx, ly] in corners {
        let wx = pos[0] + mat[0] * lx + mat[1] * ly;
        let wy = pos[1] + mat[2] * lx + mat[3] * ly;
        min_x = min_x.min(wx);
        min_y = min_y.min(wy);
        max_x = max_x.max(wx);
        max_y = max_y.max(wy);
    }
    Rect2D::new(min_x, min_y, max_x, max_y)
}

/// Computes exact bounds for `LayerType::Shape` (`sub_140525830`).
fn compute_shape_bounds(
    shape: ShapeType,
    mat: [f32; 4],
    pos: [f32; 3],
    zoom: [f32; 2],
    origin: [f32; 2],
) -> Rect2D {
    match shape {
        ShapeType::Point => Rect2D::new(pos[0], pos[1], pos[0], pos[1]),
        ShapeType::Circle => {
            let r = (zoom[0] * 8.0).abs();
            Rect2D::new(pos[0] - r, pos[1] - r, pos[0] + r, pos[1] + r)
        }
        ShapeType::Rect => {
            let hw = (zoom[0] * 8.0).abs();
            let hh = (zoom[1] * 8.0).abs();
            Rect2D::new(pos[0] - hw, pos[1] - hh, pos[0] + hw, pos[1] + hh)
        }
        ShapeType::Quad | ShapeType::Unknown(_) => {
            compute_box_bounds(mat, pos, origin, -8.0, -8.0, 8.0, 8.0)
        }
    }
}

fn wrap_child_motion_time(mdef: &MotionDef, raw_time: f32) -> f32 {
    if mdef.last_time <= 0.0 {
        return 0.0;
    }
    if raw_time < 0.0 {
        return 0.0;
    }
    if raw_time >= mdef.last_time {
        if mdef.loop_time >= 0.0 && mdef.loop_time < mdef.last_time {
            let span = (mdef.last_time - mdef.loop_time).max(f32::EPSILON);
            mdef.loop_time + (raw_time - mdef.loop_time).rem_euclid(span)
        } else {
            mdef.last_time
        }
    } else {
        raw_time
    }
}

fn sample_variable_track(kfs: &[crate::model::VariableKeyframe], time: f32) -> Option<f32> {
    if kfs.is_empty() || time < kfs[0].time {
        return None;
    }
    let pos = kfs.partition_point(|k| k.time <= time);
    let i0 = pos.saturating_sub(1);
    let k0 = kfs[i0];
    if matches!(k0.kind, KeyframeKind::Empty) {
        return None;
    }
    if matches!(k0.kind, KeyframeKind::Interpolated)
        && i0 + 1 < kfs.len()
        && !matches!(kfs[i0 + 1].kind, KeyframeKind::Empty)
    {
        let k1 = kfs[i0 + 1];
        let dt = k1.time - k0.time;
        if dt > f32::EPSILON {
            let t = ((time - k0.time) / dt).clamp(0.0, 1.0);
            return Some(lerp(k0.value, k1.value, t));
        }
    }
    Some(k0.value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw::DrawPrimitive;
    use crate::model::{
        AtlasRef, CharaDef, EasingCurve, IconDef, KeyframeCurves, MotionDef, NestedMotionRef,
        ParameterDef, RangeU32, ScreenSize, SplineKnot, SplineSegment,
    };
    use m2_media::{ChunkRef, TileFormat};

    fn make_synthetic_motion() -> MotionData {
        // 1 atlas (256x256), 1 icon (64x32 at (32, 16), origin (32, 16)), 1 easing curve,
        // 1 parent layout layer rotating/translating + 1 child sprite layer + 1 marker shape layer.
        let mut chara_index = HashMap::new();
        chara_index.insert("ui".to_owned(), 0);

        let kf_parent_0 = Keyframe {
            time: 0.0,
            kind: KeyframeKind::Interpolated,
            mask: 0x02 | 0x10 | 0x400,
            icon_idx: None,
            nested_motion: None,
            nested_ctrl: Default::default(),
            origin: [0.0, 0.0],
            coord: [100.0, 200.0, 0.0],
            flip: [false, false],
            angle_deg: 350.0,
            zoom: [1.0, 1.0],
            slant: [0.0, 0.0],
            opacity: 255.0,
            colors: [0x8080_80ff; 4],
            uniform_color: true,
            color_weight: 0x8080_80ff,
            blend: BlendMode::Normal,
            raw_bm: 0x10,
            time_interval: 0,
            curves: KeyframeCurves::LINEAR,
            bezier_patch_idx: None,
            coord_path_idx: None,
            stencil_wipe: None,
        };
        let kf_parent_1 = Keyframe {
            time: 10.0,
            kind: KeyframeKind::Step,
            mask: 0x02 | 0x10 | 0x400,
            coord: [200.0, 200.0, 0.0],
            angle_deg: 10.0, // shortest arc from 350 -> 10 passes through 0 deg!
            opacity: 127.5,
            ..kf_parent_0
        };

        let kf_sprite = Keyframe {
            time: 0.0,
            kind: KeyframeKind::Step,
            mask: 0x02 | 0x20000,
            icon_idx: Some(0),
            nested_motion: None,
            nested_ctrl: Default::default(),
            origin: [0.0, 0.0],
            coord: [10.0, 0.0, 0.0],
            flip: [false, false],
            angle_deg: 0.0,
            zoom: [2.0, 1.0],
            slant: [0.0, 0.0],
            opacity: 255.0,
            colors: [0x8080_80ff; 4],
            uniform_color: true,
            color_weight: 0x8080_80ff,
            blend: BlendMode::Add,
            raw_bm: 0x11,
            time_interval: 0,
            curves: KeyframeCurves::LINEAR,
            bezier_patch_idx: None,
            coord_path_idx: None,
            stencil_wipe: None,
        };

        let kf_marker = Keyframe {
            time: 0.0,
            kind: KeyframeKind::Step,
            mask: 0x02,
            icon_idx: None,
            coord: [0.0, 50.0, 0.0],
            zoom: [1.0, 1.0],
            blend: BlendMode::Normal,
            raw_bm: 0x10,
            ..kf_sprite
        };

        MotionData {
            label: "synthetic".to_owned(),
            spec: "win".to_owned(),
            version: 3.03,
            kind: MotionKind::Standard,
            screen_size: ScreenSize::default(),
            emote: None,
            atlases: vec![AtlasRef {
                name: "tex".to_owned(),
                width: 256,
                height: 256,
                truncated_width: 256,
                truncated_height: 256,
                format: TileFormat::Bc7,
                chunk: ChunkRef::Chunk(0),
                media_index: 0,
            }],
            icons: vec![IconDef {
                atlas_index: 0,
                left: 32.0,
                top: 16.0,
                width: 64.0,
                height: 32.0,
                origin_x: 32.0,
                origin_y: 16.0,
                resolution: 1.0,
                attr: 0,
                mesh: None,
            }],
            mesh_vertices: Vec::new(),
            mesh_indices: Vec::new(),
            spline_knots: vec![
                SplineKnot {
                    x: 0.0,
                    y: 0.0,
                    p: 0.0,
                },
                SplineKnot {
                    x: 0.5,
                    y: 0.25,
                    p: 3.0,
                },
                SplineKnot {
                    x: 1.0,
                    y: 1.0,
                    p: 0.0,
                },
            ],
            spline_segments: vec![SplineSegment {
                knots: RangeU32::new(0, 3),
            }],
            easing_curves: vec![EasingCurve {
                segments: RangeU32::new(0, 1),
            }],
            bezier_patches: Vec::new(),
            coord_paths: Vec::new(),
            charas: vec![CharaDef {
                name: "ui".to_owned(),
                motions: RangeU32::new(0, 1),
            }],
            motions: vec![MotionDef {
                name: "show".to_owned(),
                last_time: 10.0,
                loop_time: 0.0,
                bounds: None,
                parameterize: None,
                layers: RangeU32::new(0, 3),
                parameters: RangeU32::new(0, 1),
                variable_tracks: RangeU32::EMPTY,
                priority: RangeU32::EMPTY,
            }],
            layers: vec![
                LayerDef {
                    label: "root".to_owned(),
                    uid: None,
                    layer_type: LayerType::Layout,
                    stencil_type: StencilType::None,
                    shape: ShapeType::Point,
                    parent_rel: -1,
                    subtree_end_rel: 3,
                    inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
                    transform_order: TransformOp::DEFAULT_ORDER,
                    rotate_transition: 0,
                    parameterize: None,
                    has_color_modifier: false,
                    mesh_transform: false,
                    mesh_sync_child_mask: 0,
                    mesh_division: 0,
                    mesh_combine: false,
                    keyframes: RangeU32::new(0, 2),
                },
                LayerDef {
                    label: "sprite".to_owned(),
                    uid: None,
                    layer_type: LayerType::Obj,
                    stencil_type: StencilType::None,
                    shape: ShapeType::Point,
                    parent_rel: 0,
                    subtree_end_rel: 2,
                    inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
                    transform_order: TransformOp::DEFAULT_ORDER,
                    rotate_transition: 0,
                    parameterize: None,
                    has_color_modifier: false,
                    mesh_transform: false,
                    mesh_sync_child_mask: 0,
                    mesh_division: 0,
                    mesh_combine: false,
                    keyframes: RangeU32::new(2, 1),
                },
                LayerDef {
                    label: "hit_area".to_owned(),
                    uid: None,
                    layer_type: LayerType::Shape,
                    stencil_type: StencilType::None,
                    shape: ShapeType::Rect,
                    parent_rel: 0,
                    subtree_end_rel: 3,
                    inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
                    transform_order: TransformOp::DEFAULT_ORDER,
                    rotate_transition: 0,
                    parameterize: None,
                    has_color_modifier: false,
                    mesh_transform: false,
                    mesh_sync_child_mask: 0,
                    mesh_division: 0,
                    mesh_combine: false,
                    keyframes: RangeU32::new(3, 1),
                },
            ],
            keyframes: vec![kf_parent_0, kf_parent_1, kf_sprite, kf_marker],
            parameters: vec![ParameterDef {
                id: "head_LR".to_owned(),
                range_begin: -100.0,
                range_end: 100.0,
                division: 200.0,
                discretization: false,
                enabled: true,
            }],
            variable_tracks: Vec::new(),
            variable_keyframes: Vec::new(),
            priority_keyframes: Vec::new(),
            priority_indices: Vec::new(),
            chara_index,
        }
    }

    #[test]
    fn keyframe_interpolation_hierarchy_blend_and_zero_alloc_draw_list() {
        let data = make_synthetic_motion();
        let mut player = MotionPlayer::new(&data);
        player.play_chara("ui", "show", PlayFlags::NONE).unwrap();
        assert!(player.is_playing());
        assert!(player.is_looping());

        // Advance halfway: parent coord=(150, 200), shortest-arc angle(350 -> 10) = 0 deg, opacity = 191.25.
        player.advance(5.0);
        assert!((player.frame() - 5.0).abs() < 1e-4);

        let mut draw_list = DrawList::with_capacity(16, 24, 4);
        player.evaluate(&mut draw_list);

        assert_eq!(draw_list.commands().len(), 1);
        let cmd = draw_list.commands()[0];
        assert_eq!(cmd.blend, BlendMode::Add);
        assert_eq!(cmd.atlas_index, 0);
        assert_eq!(cmd.vertex_count, 4);
        assert_eq!(cmd.index_count, 6);

        // Sprite local coord (10, 0) + parent (150, 200) at 0 deg = center (160, 200);
        // icon 64x32 scaled by zoom (2, 1) -> width 128, height 32 -> x in [96, 224], y in [184, 216].
        let bounds = player.get_layer_bounds("sprite").unwrap();
        assert!((bounds.left - 96.0).abs() < 1e-3);
        assert!((bounds.right - 224.0).abs() < 1e-3);
        assert!((bounds.top - 184.0).abs() < 1e-3);
        assert!((bounds.bottom - 216.0).abs() < 1e-3);

        // Verify inherited opacity (~0.75).
        let alpha = draw_list.vertices()[0].color[3];
        assert!((alpha - 0.75).abs() < 0.01);

        // Verify marker position and shape hit-test bounds.
        let marker_pos = player.get_marker_position("hit_area").unwrap();
        assert!((marker_pos[0] - 150.0).abs() < 1e-3);
        assert!((marker_pos[1] - 250.0).abs() < 1e-3);
        let hit_bounds = player.get_layer_bounds("hit_area").unwrap();
        assert!(hit_bounds.contains_point(150.0, 250.0));

        // Verify MotionLayerSetter / MotionLayerGetter overrides.
        player
            .layer_setter("sprite")
            .unwrap()
            .set_coord(20.0, -10.0)
            .set_opacity(0.5)
            .set_color_add([0.2, 0.0, 0.0, 0.0]);

        let caps_before = draw_list.capacities();
        let vptr_before = draw_list.vertices().as_ptr();
        let iptr_before = draw_list.indices().as_ptr();
        let cptr_before = draw_list.commands().as_ptr();

        // Evaluate 100 more frames: DrawList must NOT reallocate (same capacities & buffer pointers).
        for _ in 0..100 {
            player.advance(0.25);
            player.evaluate(&mut draw_list);
        }
        assert_eq!(draw_list.capacities(), caps_before);
        assert_eq!(draw_list.vertices().as_ptr(), vptr_before);
        assert_eq!(draw_list.indices().as_ptr(), iptr_before);
        assert_eq!(draw_list.commands().as_ptr(), cptr_before);
        assert_eq!(draw_list.commands()[0].color_add, [0.2, 0.0, 0.0, 0.0]);

        let getter = player.layer_getter("sprite").unwrap();
        assert!(getter.visible());
        assert!(getter.layer_visible());
    }

    #[test]
    fn spline_easing_parameter_mapping_and_blend_modes() {
        let data = make_synthetic_motion();
        // Cubic spline knot checks: endpoints exact, midpoint exact.
        assert!((data.evaluate_easing(0, 0.0) - 0.0).abs() < 1e-5);
        assert!((data.evaluate_easing(0, 0.5) - 0.25).abs() < 1e-5);
        assert!((data.evaluate_easing(0, 1.0) - 1.0).abs() < 1e-5);
        assert!((data.evaluate_easing(u32::MAX, 0.37) - 0.37).abs() < 1e-6);

        // Parameter mapping matches `sub_140516b70`.
        let p = &data.parameters[0];
        assert!((p.evaluate(-100.0) - 0.0).abs() < 1e-5);
        assert!((p.evaluate(0.0) - 100.0).abs() < 1e-5);
        assert!((p.evaluate(100.0) - 200.0).abs() < 1e-5);
        assert!((p.evaluate(500.0) - 200.0).abs() < 1e-5);

        // Blend mode decoding matches M2LIB `bm` values observed across all 137 SGRE files.
        assert_eq!(BlendMode::from_raw(0), BlendMode::Normal);
        assert_eq!(BlendMode::from_raw(16), BlendMode::Normal);
        assert_eq!(BlendMode::from_raw(1), BlendMode::Add);
        assert_eq!(BlendMode::from_raw(17), BlendMode::Add);
        assert_eq!(BlendMode::from_raw(3), BlendMode::Multiply);
        assert_eq!(BlendMode::from_raw(19), BlendMode::Multiply);
        assert_eq!(BlendMode::from_raw(4), BlendMode::Screen);
        assert_eq!(BlendMode::from_raw(20), BlendMode::Screen);
        assert_eq!(BlendMode::from_raw(272), BlendMode::Normal);
        assert_eq!(BlendMode::from_raw(274), BlendMode::Multiply);
        assert_eq!(BlendMode::from_raw(280), BlendMode::Screen);
        assert_eq!(BlendMode::from_raw(0x0999), BlendMode::Unknown(0x0999));
    }

    #[test]
    fn bezier_ffd_and_nested_motion_parameterized_evaluation() {
        // Test 4x4 bicubic Bezier FFD deformation (`ActiveFfd`) on a known translated/stretched grid.
        let mut shifted_patch = IDENTITY_BEZIER_PATCH;
        for pt in &mut shifted_patch {
            pt[0] += 0.25; // uniform +0.25 shift in patch domain (= +25 px on a 100px icon)
            pt[1] *= 2.0; // 2x vertical stretch
        }
        let domain = [100.0, 0.0, 0.0, 0.0, 100.0, 0.0];
        let ffd = ActiveFfd::from_domain(domain, &shifted_patch).unwrap();
        let deformed = ffd.deform_point([50.0, 50.0]);
        assert!((deformed[0] - 75.0).abs() < 1e-3);
        assert!((deformed[1] - 100.0).abs() < 1e-3);

        // Build a parent motion containing a `LayerType::Motion` child layer referencing a
        // parameterized child motion driven by variable `"pose_x"`.
        let mut data = make_synthetic_motion();
        // Add a second motion `"child_pose"` under chara 0 (`"ui"`).
        data.parameters.push(ParameterDef {
            id: "pose_x".to_owned(),
            range_begin: -10.0,
            range_end: 10.0,
            division: 20.0,
            discretization: false,
            enabled: true,
        });
        let child_kf0 = Keyframe {
            time: 0.0,
            kind: KeyframeKind::Interpolated,
            coord: [-100.0, 0.0, 0.0],
            icon_idx: Some(0),
            ..data.keyframes[2]
        };
        let child_kf1 = Keyframe {
            time: 20.0,
            kind: KeyframeKind::Step,
            coord: [100.0, 0.0, 0.0],
            icon_idx: Some(0),
            ..data.keyframes[2]
        };
        let kf_start = data.keyframes.len() as u32;
        data.keyframes.push(child_kf0);
        data.keyframes.push(child_kf1);

        let child_layer_start = data.layers.len() as u32;
        data.layers.push(LayerDef {
            label: "child_sprite".to_owned(),
            uid: None,
            layer_type: LayerType::Obj,
            stencil_type: StencilType::None,
            shape: ShapeType::Point,
            parent_rel: -1,
            subtree_end_rel: 1,
            inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
            transform_order: TransformOp::DEFAULT_ORDER,
            rotate_transition: 0,
            parameterize: Some(0),
            has_color_modifier: false,
            mesh_transform: false,
            mesh_sync_child_mask: 0,
            mesh_division: 0,
            mesh_combine: false,
            keyframes: RangeU32::new(kf_start, 2),
        });

        let child_motion_idx = data.motions.len() as u32;
        data.motions.push(MotionDef {
            name: "child_pose".to_owned(),
            last_time: 20.0,
            loop_time: -1.0,
            bounds: None,
            parameterize: None,
            layers: RangeU32::new(child_layer_start, 1),
            parameters: RangeU32::new(1, 1),
            variable_tracks: RangeU32::EMPTY,
            priority: RangeU32::EMPTY,
        });

        // Add parent motion `"host"` with a single `LayerType::Motion` pointing to `child_pose`.
        let host_kf_start = data.keyframes.len() as u32;
        data.keyframes.push(Keyframe {
            time: 0.0,
            kind: KeyframeKind::Step,
            icon_idx: None,
            nested_motion: Some(crate::model::NestedMotionRef {
                chara_idx: 0,
                motion_idx: child_motion_idx,
            }),
            coord: [500.0, 300.0, 0.0],
            zoom: [1.0, 1.0],
            ..data.keyframes[2]
        });
        let host_layer_start = data.layers.len() as u32;
        data.layers.push(LayerDef {
            label: "nested".to_owned(),
            uid: None,
            layer_type: LayerType::Motion,
            stencil_type: StencilType::None,
            shape: ShapeType::Point,
            parent_rel: -1,
            subtree_end_rel: 1,
            inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
            transform_order: TransformOp::DEFAULT_ORDER,
            rotate_transition: 0,
            parameterize: None,
            has_color_modifier: false,
            mesh_transform: false,
            mesh_sync_child_mask: 0,
            mesh_division: 0,
            mesh_combine: false,
            keyframes: RangeU32::new(host_kf_start, 1),
        });
        data.motions.push(MotionDef {
            name: "host".to_owned(),
            last_time: 10.0,
            loop_time: -1.0,
            bounds: None,
            parameterize: None,
            layers: RangeU32::new(host_layer_start, 1),
            parameters: RangeU32::EMPTY,
            variable_tracks: RangeU32::EMPTY,
            priority: RangeU32::EMPTY,
        });
        data.charas[0].motions = RangeU32::new(0, 3);

        let mut player = MotionPlayer::new(&data);
        player.play_chara("ui", "host", PlayFlags::NONE).unwrap();
        let mut dl = DrawList::new();

        // At `pose_x = 0.0` -> param frame = 10.0 -> child coord = (0, 0) -> world center (500, 300).
        player.set_variable("pose_x", 0.0);
        player.evaluate(&mut dl);
        assert_eq!(dl.commands().len(), 1);
        let cx0 = 0.5 * (dl.vertices()[0].pos[0] + dl.vertices()[2].pos[0]);
        assert!((cx0 - 500.0).abs() < 1e-3);

        // At `pose_x = 10.0` -> param frame = 20.0 -> child coord = (+100, 0) -> world center (600, 300).
        player.set_variable("pose_x", 10.0);
        player.evaluate(&mut dl);
        let cx1 = 0.5 * (dl.vertices()[0].pos[0] + dl.vertices()[2].pos[0]);
        assert!((cx1 - 600.0).abs() < 1e-3);
    }

    #[test]
    fn emote_selector_control_updates_fade_targets_and_resets() {
        use crate::model::{
            EmoteMetadata, EmoteSelectorControl, EmoteSelectorOption, EmoteSelectorRange,
            VelvetyInventory,
        };

        let mut data = make_synthetic_motion();
        data.kind = MotionKind::Emote;
        data.emote = Some(EmoteMetadata {
            version: 1.0,
            format: "emote".to_owned(),
            base_chara: "ui".to_owned(),
            base_motion: "show".to_owned(),
            scale: 1.0,
            mirror: false,
            variables: Vec::new(),
            timelines: Vec::new(),
            selectors: vec![EmoteSelectorControl {
                input_var: "face_eye".to_owned(),
                min_value: 0,
                max_value: 20,
                options: vec![
                    EmoteSelectorOption {
                        target_var: "fade_eye_a".to_owned(),
                        off_value: 0.0,
                        on_value: 100.0,
                        immediate: false,
                        ranges: vec![
                            EmoteSelectorRange { lower: 0, upper: 0 },
                            EmoteSelectorRange {
                                lower: 20,
                                upper: 20,
                            },
                        ],
                    },
                    EmoteSelectorOption {
                        target_var: "fade_eye_b".to_owned(),
                        off_value: 0.0,
                        on_value: 100.0,
                        immediate: true,
                        ranges: vec![EmoteSelectorRange {
                            lower: 10,
                            upper: 19,
                        }],
                    },
                ],
            }],
            blink_param_count: 0,
            mouth_control_count: 0,
            eye_control_count: 0,
            eyebrow_control_count: 0,
            hair_control_count: 0,
            bust_control_count: 0,
            parts_control_count: 0,
            velvety: VelvetyInventory::default(),
            dynamics: crate::model::EmoteDynamics::default(),
        });

        let mut player = MotionPlayer::new(&data);
        // Constructor initializes selectors at 0 (`sub_1402d8810`).
        assert_eq!(player.get_variable("fade_eye_a"), 100.0);
        assert_eq!(player.get_variable("fade_eye_b"), 0.0);

        // Switching `face_eye` to 15 activates option B and turns off option A.
        player.set_variable("face_eye", 15.0);
        assert_eq!(player.get_variable("fade_eye_a"), 0.0);
        assert_eq!(player.get_variable("fade_eye_b"), 100.0);

        // Merged second range `[20, 20]` re-activates option A.
        player.set_variable("face_eye", 20.0);
        assert_eq!(player.get_variable("fade_eye_a"), 100.0);
        assert_eq!(player.get_variable("fade_eye_b"), 0.0);

        // `clear_variables()` restores neutral `0` selector state.
        player.clear_variables();
        assert_eq!(player.get_variable("fade_eye_a"), 100.0);
        assert_eq!(player.get_variable("fade_eye_b"), 0.0);
    }

    fn make_synthetic_emote_data() -> MotionData {
        use crate::model::{
            BlinkParamDef, ClampControlDef, ClampType, ControlGraphDef, EmoteDynamics,
            EmoteMetadata, EmoteTimelineDef, EmoteTimelineKeyframe, EmoteTimelineSpan,
            EmoteTimelineTrack, EyeControlDef, EyebrowControlDef, MouthControlDef, VelvetyBloomDef,
            VelvetyCatenaryDef, VelvetyCommonParams, VelvetyInventory, VelvetyJellyDef,
            VelvetyJellyTress, VelvetyStretchDef, VelvetyStringDef, VelvetyStringTress,
            VelvetySynchronizeDef,
        };

        let mut data = make_synthetic_motion();
        data.kind = MotionKind::Emote;

        // Add `head_LR` parameter driving a sprite layer horizontally so Velvety physics sees
        // real kinematic anchor motion when `head_LR` changes.
        data.parameters.push(ParameterDef {
            id: "head_LR".to_owned(),
            range_begin: -100.0,
            range_end: 100.0,
            division: 200.0,
            discretization: false,
            enabled: true,
        });
        data.parameters.push(ParameterDef {
            id: "face_talk".to_owned(),
            range_begin: 0.0,
            range_end: 10.0,
            division: 10.0,
            discretization: false,
            enabled: true,
        });

        let head_param_rel = 0u16;
        let head_param_start = (data.parameters.len() - 2) as u32;
        let base_kf = Keyframe {
            time: 0.0,
            kind: KeyframeKind::Interpolated,
            coord: [-200.0, 0.0, 0.0],
            icon_idx: Some(0),
            ..data.keyframes[2]
        };
        let end_kf = Keyframe {
            time: 200.0,
            kind: KeyframeKind::Step,
            coord: [200.0, 0.0, 0.0],
            icon_idx: Some(0),
            ..data.keyframes[2]
        };
        let kf_start = data.keyframes.len() as u32;
        data.keyframes.push(base_kf);
        data.keyframes.push(end_kf);

        let layer_start = data.layers.len() as u32;
        let uids = [
            "uid-hair-string",
            "uid-hair-sync",
            "uid-chest-jelly",
            "uid-skirt-bloom",
            "uid-cord-catenary",
            "uid-band-stretch",
        ];
        for (idx, uid) in uids.iter().enumerate() {
            data.layers.push(LayerDef {
                label: format!("part_{idx}"),
                uid: Some((*uid).to_owned()),
                layer_type: LayerType::Obj,
                stencil_type: StencilType::None,
                shape: ShapeType::Point,
                parent_rel: -1,
                subtree_end_rel: (idx + 1) as u32,
                inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
                transform_order: TransformOp::DEFAULT_ORDER,
                rotate_transition: 0,
                parameterize: Some(head_param_rel),
                has_color_modifier: false,
                mesh_transform: false,
                mesh_sync_child_mask: 0,
                mesh_division: 4,
                mesh_combine: false,
                keyframes: RangeU32::new(kf_start, 2),
            });
        }

        let emote_motion_idx = data.motions.len() as u32;
        data.motions.push(MotionDef {
            name: "emote_base".to_owned(),
            last_time: 0.0,
            loop_time: -1.0,
            bounds: None,
            parameterize: None,
            layers: RangeU32::new(layer_start, uids.len() as u32),
            parameters: RangeU32::new(head_param_start, 2),
            variable_tracks: RangeU32::EMPTY,
            priority: RangeU32::EMPTY,
        });
        data.charas[0].motions = RangeU32::new(0, emote_motion_idx + 1);

        // Timeline keyframes:
        // 0: Main timeline "main_pose": head_LR = 20 at t=0
        // 1: Static diff timeline "diff_tilt": head_LR = +30 at t=0
        // 2: Looping diff timeline "diff_sway": head_LR oscillates 0 -> 40 -> 0 over 0..20 (loops 0..20)
        // 3: Diff talk timeline "diff_talk": face_talk = 5 at t=0
        let timeline_keyframes = vec![
            // tl 0 track 0
            EmoteTimelineKeyframe {
                time: 0.0,
                empty: false,
                value: 20.0,
                easing: 0.0,
            },
            // tl 1 track 0
            EmoteTimelineKeyframe {
                time: 0.0,
                empty: false,
                value: 30.0,
                easing: 0.0,
            },
            // tl 2 track 0
            EmoteTimelineKeyframe {
                time: 0.0,
                empty: false,
                value: 0.0,
                easing: 0.0,
            },
            EmoteTimelineKeyframe {
                time: 10.0,
                empty: false,
                value: 40.0,
                easing: 0.0,
            },
            EmoteTimelineKeyframe {
                time: 20.0,
                empty: false,
                value: 0.0,
                easing: 0.0,
            },
            // tl 3 track 0
            EmoteTimelineKeyframe {
                time: 0.0,
                empty: false,
                value: 5.0,
                easing: 0.0,
            },
        ];
        let timeline_tracks = vec![
            EmoteTimelineTrack {
                label: "head_LR".to_owned(),
                keyframes: RangeU32::new(0, 1),
            },
            EmoteTimelineTrack {
                label: "head_LR".to_owned(),
                keyframes: RangeU32::new(1, 1),
            },
            EmoteTimelineTrack {
                label: "head_LR".to_owned(),
                keyframes: RangeU32::new(2, 3),
            },
            EmoteTimelineTrack {
                label: "face_talk".to_owned(),
                keyframes: RangeU32::new(5, 1),
            },
        ];
        let timelines = vec![
            EmoteTimelineDef {
                label: "main_pose".to_owned(),
                diff: false,
                last_time: -1.0,
                loop_time: -1.0,
            },
            EmoteTimelineDef {
                label: "diff_tilt".to_owned(),
                diff: true,
                last_time: -1.0,
                loop_time: -1.0,
            },
            EmoteTimelineDef {
                label: "diff_sway".to_owned(),
                diff: true,
                last_time: 20.0,
                loop_time: 0.0,
            },
            EmoteTimelineDef {
                label: "diff_talk".to_owned(),
                diff: true,
                last_time: -1.0,
                loop_time: -1.0,
            },
        ];
        let timeline_spans = vec![
            EmoteTimelineSpan {
                loop_begin: -1.0,
                loop_end: -1.0,
                tracks: RangeU32::new(0, 1),
                normalized_label: "main_pose".to_owned(),
            },
            EmoteTimelineSpan {
                loop_begin: -1.0,
                loop_end: -1.0,
                tracks: RangeU32::new(1, 1),
                normalized_label: "diff_tilt".to_owned(),
            },
            EmoteTimelineSpan {
                loop_begin: 0.0,
                loop_end: 20.0,
                tracks: RangeU32::new(2, 1),
                normalized_label: "diff_sway".to_owned(),
            },
            EmoteTimelineSpan {
                loop_begin: -1.0,
                loop_end: -1.0,
                tracks: RangeU32::new(3, 1),
                normalized_label: "diff_talk".to_owned(),
            },
        ];

        let dynamics = EmoteDynamics {
            timeline_spans,
            timeline_tracks,
            timeline_keyframes,
            transitions: vec![
                "head_LR".to_owned(),
                "head_UD".to_owned(),
                "body_LR".to_owned(),
                "body_UD".to_owned(),
            ],
            clamps: vec![
                ClampControlDef {
                    label: "head".to_owned(),
                    var_lr: "head_LR".to_owned(),
                    var_ud: "head_UD".to_owned(),
                    min: -100.0,
                    max: 100.0,
                    clamp_type: ClampType::SmoothSquareToDisk,
                },
                ClampControlDef {
                    label: "body".to_owned(),
                    var_lr: "body_LR".to_owned(),
                    var_ud: "body_UD".to_owned(),
                    min: -100.0,
                    max: 100.0,
                    clamp_type: ClampType::RadialDisk,
                },
            ],
            immediate_vars: vec!["face_tears".to_owned()],
            blink_params: vec![
                BlinkParamDef {
                    id: "empty".to_owned(),
                    label: "none".to_owned(),
                    interval_min_frames: 0.0,
                    interval_max_frames: 0.0,
                    close_frames: 0.0,
                    hold_frames: 0.0,
                    open_frames: 0.0,
                },
                BlinkParamDef {
                    id: "fast".to_owned(),
                    label: "fast".to_owned(),
                    interval_min_frames: 10.0,
                    interval_max_frames: 20.0,
                    close_frames: 3.0,
                    hold_frames: 2.0,
                    open_frames: 3.0,
                },
            ],
            eye_controls: vec![EyeControlDef {
                label: "face_eye_open".to_owned(),
                var_l: "face_eye_open_l".to_owned(),
                var_r: "face_eye_open_r".to_owned(),
                var_b: "face_eye_blink".to_owned(),
                begin_frame: 0.0,
                end_frame: 10.0,
                blink_enabled: true,
                parameter_id: "fast".to_owned(),
                blink_interval_min: 10.0,
                blink_interval_max: 20.0,
                blink_frame_count: 8.0,
                graph: ControlGraphDef {
                    edges: vec![[-10.0, 20.0], [50.0, 50.0]],
                    nodes: vec![vec![5.0, 50.0]],
                },
            }],
            eyebrow_controls: vec![EyebrowControlDef {
                label: "face_eyebrow".to_owned(),
                begin_frame: 0.0,
                graph: ControlGraphDef {
                    edges: vec![[0.0, 10.0], [20.0, 30.0]],
                    nodes: vec![vec![10.0, 20.0]],
                },
            }],
            mouth_controls: vec![MouthControlDef {
                label: "face_mouth".to_owned(),
                talk_label: "face_talk".to_owned(),
                begin_frame: 0.0,
            }],
            stereovision_vars: Vec::new(),
            velvety_common: Some(VelvetyCommonParams {
                ppm: 500.0,
                max_depth: 1,
                reference_layer: "move_LR".to_owned(),
            }),
            velvety_parts_tree: Vec::new(),
            velvety_strings: vec![VelvetyStringDef {
                uid: "uid-hair-string".to_owned(),
                ppm: 500.0,
                size_h: 0.2,
                size_v: 0.4,
                origin_x: 0.5,
                origin_y: 0.0,
                gravity: 9.8,
                elastic: 6.0,
                friction_top: 6.0,
                friction_bottom: 6.0,
                straightness: 0.5,
                sensitivity: 1.0,
                speed: 1.0,
                coord_scale_h: 1.0,
                coord_scale_v: 1.0,
                default_rot: 0.0,
                default_rot_as_gravity: true,
                vertical_lock: true,
                num_per_meter: 10.0,
                sub_step: 1,
                speed_variables: Vec::new(),
                tresses: vec![VelvetyStringTress {
                    top_x: 0.5,
                    top_y: 0.0,
                    bottom_x: 0.5,
                    bottom_y: 1.0,
                }],
            }],
            velvety_jellies: vec![VelvetyJellyDef {
                uid: "uid-chest-jelly".to_owned(),
                ppm: 500.0,
                size_h: 0.25,
                size_v: 0.25,
                elastic_h: 6.0,
                elastic_v: 6.0,
                friction: 6.0,
                sensitivity: 1.0,
                speed: 1.0,
                stretch_factor: 0.5,
                tilt_factor: 0.5,
                limit_length_ratio: 2.0,
                weight: 1.0,
                coord_scale_h: 1.0,
                coord_scale_v: 1.0,
                sub_step: 2,
                speed_variables: Vec::new(),
                fixes: vec![[0.5, 0.0]],
                tresses: vec![VelvetyJellyTress {
                    x: 0.5,
                    y: 0.5,
                    r: 0.3,
                }],
            }],
            velvety_blooms: vec![VelvetyBloomDef {
                uid: "uid-skirt-bloom".to_owned(),
                ppm: 500.0,
                size_h: 0.3,
                size_v: 0.4,
                center_x: 0.5,
                center_y: 0.2,
                elastic: 6.0,
                friction: 6.0,
                limit_length_ratio: 2.0,
                pitch_weight: 0.5,
                rotate_weight: 0.5,
                trapezium_weight: 0.5,
                twist_weight: 0.5,
                speed: 1.0,
                coord_scale_h: 1.0,
                coord_scale_v: 1.0,
                sub_step: 1,
                speed_variables: Vec::new(),
            }],
            velvety_catenaries: vec![VelvetyCatenaryDef {
                uid: "uid-cord-catenary".to_owned(),
                ppm: 500.0,
                size_h: 0.5,
                size_v: 0.3,
                gravity: 9.8,
                gravity_direction_deg: 90.0,
                elastic: 6.0,
                friction_top: 6.0,
                friction_bottom: 6.0,
                length_ratio: 1.5,
                bottom_ratio: 0.5,
                speed: 1.0,
                coord_scale_h: 1.0,
                coord_scale_v: 1.0,
                sub_step: 1,
                speed_variables: Vec::new(),
                fixes: vec![[0.1, 0.4], [0.9, 0.4]],
                points: Vec::new(),
            }],
            velvety_stretches: vec![VelvetyStretchDef {
                uid: "uid-band-stretch".to_owned(),
                ppm: 500.0,
                size_h: 0.3,
                size_v: 0.3,
                origin_x: 0.5,
                origin_y: 0.5,
                fixes: vec![[0.0, 0.5]],
            }],
            velvety_syncs: vec![VelvetySynchronizeDef {
                uid: "uid-hair-sync".to_owned(),
                source_uid: "uid-hair-string".to_owned(),
                weight: 0.5,
                weight_horizontal: 1.0,
                weight_vertical: 1.0,
                flip_horizontal: true,
                flip_vertical: false,
            }],
        };

        data.emote = Some(EmoteMetadata {
            version: 1.0,
            format: "emote".to_owned(),
            base_chara: "ui".to_owned(),
            base_motion: "emote_base".to_owned(),
            scale: 1.0,
            mirror: false,
            variables: Vec::new(),
            timelines,
            selectors: Vec::new(),
            blink_param_count: 2,
            mouth_control_count: 1,
            eye_control_count: 1,
            eyebrow_control_count: 1,
            hair_control_count: 0,
            bust_control_count: 0,
            parts_control_count: 0,
            velvety: VelvetyInventory {
                has_common_params: true,
                catenary_count: 1,
                jelly_count: 1,
                stretch_count: 1,
                string_count: 1,
                bloom_count: 1,
                wind_count: 0,
                sync_count: 1,
            },
            dynamics,
        });
        data
    }

    #[test]
    fn emote_diff_timelines_mixing_fade_and_loop() {
        let data = make_synthetic_emote_data();
        let mut player = MotionPlayer::new(&data);

        // Main timeline sets `head_LR = 20`.
        assert!(player.play_timeline("main_pose", TimelinePlayFlags::NONE));
        assert!((player.get_variable("head_LR") - 20.0).abs() < 1e-3);

        // Fade in static diff timeline (`+30`) over 10 frames: halfway -> +15 -> total 35.
        assert!(player.fade_in_timeline("diff_tilt", 10.0, 0.0));
        assert!(player.is_timeline_playing("diff_tilt"));
        player.advance(5.0);
        assert!((player.timeline_blend_ratio("diff_tilt") - 0.5).abs() < 1e-3);
        assert!((player.get_variable("head_LR") - 35.0).abs() < 1e-2);
        player.advance(5.0);
        assert!((player.get_variable("head_LR") - 50.0).abs() < 1e-2);

        // Layer a second looping diff timeline (`0 -> 40 -> 0` over 20 frames) at ratio 0.5.
        assert!(player.start_diff_timeline("diff_sway"));
        assert!(player.set_timeline_blend_ratio("diff_sway", 0.5, 0.0, 0.0));
        player.advance(10.0);
        // At t=10: `diff_sway = 40`, ratio 0.5 => +20 on top of 50 = 70.
        assert!((player.get_variable("head_LR") - 70.0).abs() < 1.0);
        // Advance 20 more frames: loops cleanly back to t=10 -> still ~70!
        player.advance(20.0);
        assert!(player.is_timeline_playing("diff_sway"));
        assert!((player.get_variable("head_LR") - 70.0).abs() < 1.5);

        // Fade out `diff_tilt` over 4 frames: stops automatically on completion.
        assert!(player.fade_out_timeline("diff_tilt", 4.0, 0.0));
        player.advance(4.0);
        assert!(!player.is_timeline_playing("diff_tilt"));
        assert!(player.stop_diff_timeline("diff_sway"));
        assert!((player.get_variable("head_LR") - 20.0).abs() < 1e-2);
    }

    #[test]
    fn emote_timed_transitions_immediate_and_clamps() {
        let data = make_synthetic_emote_data();
        let mut player = MotionPlayer::new(&data);

        // Timed transition with quadratic ease-in (`easing = 1.0` => t^2): at t=0.5 -> 25% of 80 = 20.
        player.set_variable_timed("head_LR", 80.0, 10.0, 1.0);
        player.advance(5.0);
        assert!((player.get_variable("head_LR") - 20.0).abs() < 1e-2);
        player.advance(5.0);
        assert!((player.get_variable("head_LR") - 80.0).abs() < 1e-2);

        // `immediateControl` variable snaps immediately despite non-zero duration.
        player.set_variable_timed("face_tears", 10.0, 20.0, 0.0);
        assert!((player.get_variable("face_tears") - 10.0).abs() < 1e-5);

        // `ClampType::SmoothSquareToDisk` on `(head_LR, head_UD)`: corner `(100, 100)` maps
        // strictly inside the disk (`r <= 100`), while axial `(100, 0)` stays `100`.
        player.set_variables(&[("head_LR", 100.0), ("head_UD", 100.0)], 0.0, 0.0);
        let hlr = player.get_variable("head_LR");
        let hud = player.get_variable("head_UD");
        assert!((hlr - hud).abs() < 1e-3);
        assert!(hlr.hypot(hud) <= 100.01 && hlr < 75.0);

        player.set_variables(&[("head_LR", 100.0), ("head_UD", 0.0)], 0.0, 0.0);
        assert!((player.get_variable("head_LR") - 100.0).abs() < 1e-3);

        // `ClampType::RadialDisk` on `(body_LR, body_UD)`: `(100, 100)` clamps to `(70.71, 70.71)`.
        player.set_variables(&[("body_LR", 100.0), ("body_UD", 100.0)], 0.0, 0.0);
        let blr = player.get_variable("body_LR");
        let bud = player.get_variable("body_UD");
        assert!((blr.hypot(bud) - 100.0).abs() < 1e-2);
    }

    #[test]
    fn emote_blink_automaton_suppression_and_graph_transitions() {
        let data = make_synthetic_emote_data();
        let mut p1 = MotionPlayer::new(&data);
        let mut p2 = MotionPlayer::new(&data);
        p1.set_rng_seed(42);
        p2.set_rng_seed(42);

        // Two players with identical seeds must blink on identical frames and reach closed=10.
        let mut saw_blink_peak = false;
        let mut returned_open = false;
        for _ in 0..60 {
            p1.advance(1.0);
            p2.advance(1.0);
            let v1 = p1.get_variable("face_eye_open");
            let v2 = p2.get_variable("face_eye_open");
            assert!((v1 - v2).abs() < 1e-6);
            if v1 > 9.0 {
                saw_blink_peak = true;
            }
            if saw_blink_peak && v1 < 0.5 {
                returned_open = true;
            }
        }
        assert!(saw_blink_peak, "seeded blink should close eyes to endFrame");
        assert!(returned_open, "blink should reopen eyes after holdTime");

        // Suppression: when eyes are in special expression outside `[0, 10]` (e.g. `50`), blink
        // must not overwrite `face_eye_open`.
        p1.set_variable("face_eye_open", 50.0);
        for _ in 0..60 {
            p1.advance(1.0);
            assert!((p1.get_variable("face_eye_open") - 50.0).abs() < 1e-4);
        }

        // Disabling blink stops all automatic blink modulation.
        p1.set_variable("face_eye_open", 0.0);
        p1.set_blink_enabled(false);
        assert!(!p1.blink_enabled());
        for _ in 0..60 {
            p1.advance(1.0);
            assert!((p1.get_variable("face_eye_open") - 0.0).abs() < 1e-5);
        }

        // `eyebrowControl` graph transition from `0` to `30` via portal `(10 <-> 20)`:
        // total continuous distance = |10 - 0| + |30 - 20| = 20, never passing through gap `(10, 20)`.
        p1.set_variable_timed("face_eyebrow", 30.0, 20.0, 0.0);
        for _ in 0..20 {
            p1.advance(1.0);
            let eb = p1.get_variable("face_eyebrow");
            assert!(
                eb <= 10.01 || eb >= 19.99,
                "eyebrow graph must portal across (10, 20), got {eb}"
            );
        }
        assert!((p1.get_variable("face_eyebrow") - 30.0).abs() < 1e-3);
    }

    #[test]
    fn emote_mouth_lip_sync_and_timeline_compatibility() {
        let data = make_synthetic_emote_data();
        let mut player = MotionPlayer::new(&data);

        // RMS level 0.8 drives `face_talk` smoothly toward `8.0` (mapped to talk_range `[0, 10]`).
        player.set_mouth_level(0.8);
        for _ in 0..15 {
            player.advance(1.0);
        }
        assert!(player.mouth_level() > 0.75);
        assert!(player.get_variable("face_talk") > 7.5);

        // Timeline `diff_talk` (`face_talk = 5.0`) remains compatible: when RMS decays to 0,
        // timeline value `5.0` shines through cleanly.
        assert!(player.start_diff_timeline("diff_talk"));
        player.set_mouth_level(0.0);
        for _ in 0..40 {
            player.advance(1.0);
        }
        assert!(player.mouth_level() < 0.01);
        assert!((player.get_variable("face_talk") - 5.0).abs() < 0.1);
    }

    #[test]
    fn velvety_physics_impulse_wind_sync_skip_and_stability() {
        let data = make_synthetic_emote_data();
        let mut player = MotionPlayer::new(&data);
        let mut dl_rest = DrawList::new();
        let mut dl_dyn = DrawList::new();

        // Warm up rest pose (captures initial anchor with zero impulse).
        player.advance(1.0);
        player.evaluate(&mut dl_rest);
        assert_eq!(dl_rest.commands().len(), 6);

        // Sudden head movement triggers inertial physics deformation across all 6 Velvety parts.
        player.set_variable("head_LR", 90.0);
        player.advance(1.0);
        player.evaluate(&mut dl_dyn);
        let mut dl_kin_only = DrawList::new();
        // Compare against skipped (purely kinematic, rest-pose physics) at the same `head_LR = 90`.
        let mut player_kin = MotionPlayer::new(&data);
        player_kin.set_variable("head_LR", 90.0);
        player_kin.skip_physics();
        player_kin.evaluate(&mut dl_kin_only);

        // With active Velvety FFD, layers subdivide into deformed grids (more vertices than plain
        // 4-vertex quads) and show real non-zero displacement.
        assert!(
            dl_dyn.vertices().len() > dl_kin_only.vertices().len(),
            "Velvety FFD should deform target parts (dyn={} verts vs kin={} verts)",
            dl_dyn.vertices().len(),
            dl_kin_only.vertices().len()
        );
        for v in dl_dyn.vertices() {
            assert!(v.pos[0].is_finite() && v.pos[1].is_finite());
            assert!(v.uv[0] >= 0.0 && v.uv[0] <= 1.0 && v.uv[1] >= 0.0 && v.uv[1] <= 1.0);
        }

        // `skip_physics()` immediately resets all velocities and deformations back to exact rest.
        player.skip_physics();
        player.evaluate(&mut dl_dyn);
        assert_eq!(dl_dyn.vertices().len(), dl_kin_only.vertices().len());

        // Traveling wind deforms hair even while the character stays completely stationary.
        player.advance(1.0); // initialize anchor at rest
        player.set_wind(-2.0, 2.0, 3.0, 1.5, 2.5);
        for _ in 0..20 {
            player.advance(1.0);
        }
        player.evaluate(&mut dl_dyn);
        assert!(
            dl_dyn.vertices().len() > dl_kin_only.vertices().len(),
            "traveling wind should deform Velvety hair/cloth layers"
        );

        // Stress test: extreme `dt` and rapid pose teleports must produce zero NaN/Inf.
        player.stop_wind();
        for step in 0..20 {
            player.set_variable("head_LR", if step % 2 == 0 { -100.0 } else { 100.0 });
            player.advance(15.0);
            player.evaluate(&mut dl_dyn);
            for v in dl_dyn.vertices() {
                assert!(v.pos[0].is_finite() && v.pos[1].is_finite());
                assert!(v.uv[0].is_finite() && v.uv[1].is_finite());
            }
        }
    }

    #[test]
    fn z_depth_sorting_and_empty_stencil_end_sentinel() {
        let mut data = make_synthetic_motion();

        // Build a motion with:
        // [0] front Obj at z = 20.0 (t=0..10, Empty sentinel at t=10 == last_time)
        // [1] StencilComposite WriteMask (active t=0..5, Empty at t=5..10)
        // [2] child Obj of [1] at z = 5.0 (active t=0..10, Empty sentinel at t=10)
        let make_kf = |time: f32, kind: KeyframeKind, z: f32, icon_idx: Option<u32>| Keyframe {
            time,
            kind,
            mask: 0,
            icon_idx,
            nested_motion: None,
            nested_ctrl: crate::model::NestedMotionCtrl::default(),
            origin: [0.0, 0.0],
            coord: [0.0, 0.0, z],
            flip: [false, false],
            angle_deg: 0.0,
            zoom: [1.0, 1.0],
            slant: [0.0, 0.0],
            opacity: 255.0,
            colors: [0x8080_80ff; 4],
            uniform_color: true,
            color_weight: 0x8080_80ff,
            blend: BlendMode::Normal,
            raw_bm: 0x10,
            time_interval: 0,
            curves: KeyframeCurves::LINEAR,
            bezier_patch_idx: None,
            coord_path_idx: None,
            stencil_wipe: None,
        };
        let kf_start = data.keyframes.len() as u32;
        // Layer 0 keyframes: [0]=t0 Step z=20, [1]=t10 Empty
        data.keyframes
            .push(make_kf(0.0, KeyframeKind::Step, 20.0, Some(0)));
        data.keyframes
            .push(make_kf(10.0, KeyframeKind::Empty, 20.0, None));
        // Layer 1 (StencilComposite WriteMask) keyframes: [2]=t0 Step, [3]=t5 Empty, [4]=t10 Empty
        data.keyframes
            .push(make_kf(0.0, KeyframeKind::Step, 5.0, Some(0)));
        data.keyframes
            .push(make_kf(5.0, KeyframeKind::Empty, 5.0, None));
        data.keyframes
            .push(make_kf(10.0, KeyframeKind::Empty, 5.0, None));
        // Layer 2 (child Obj) keyframes: [5]=t0 Interpolated z=5, [6]=t10 Empty
        data.keyframes
            .push(make_kf(0.0, KeyframeKind::Interpolated, 5.0, Some(0)));
        data.keyframes
            .push(make_kf(10.0, KeyframeKind::Empty, 5.0, None));

        let layer_start = data.layers.len() as u32;
        data.layers.push(LayerDef {
            label: "front_obj".to_owned(),
            uid: None,
            layer_type: LayerType::Obj,
            stencil_type: StencilType::None,
            shape: ShapeType::Point,
            parent_rel: -1,
            subtree_end_rel: 1,
            inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
            transform_order: TransformOp::DEFAULT_ORDER,
            rotate_transition: 0,
            parameterize: None,
            has_color_modifier: false,
            mesh_transform: false,
            mesh_sync_child_mask: 0,
            mesh_division: 0,
            mesh_combine: false,
            keyframes: RangeU32::new(kf_start, 2),
        });
        data.layers.push(LayerDef {
            label: "wipe_mask".to_owned(),
            uid: None,
            layer_type: LayerType::StencilComposite,
            stencil_type: StencilType::WriteMask,
            shape: ShapeType::Point,
            parent_rel: -1,
            subtree_end_rel: 3,
            inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
            transform_order: TransformOp::DEFAULT_ORDER,
            rotate_transition: 0,
            parameterize: None,
            has_color_modifier: false,
            mesh_transform: false,
            mesh_sync_child_mask: 0,
            mesh_division: 0,
            mesh_combine: false,
            keyframes: RangeU32::new(kf_start + 2, 3),
        });
        data.layers.push(LayerDef {
            label: "back_window".to_owned(),
            uid: None,
            layer_type: LayerType::Obj,
            stencil_type: StencilType::None,
            shape: ShapeType::Point,
            parent_rel: 1,
            subtree_end_rel: 3,
            inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
            transform_order: TransformOp::DEFAULT_ORDER,
            rotate_transition: 0,
            parameterize: None,
            has_color_modifier: false,
            mesh_transform: false,
            mesh_sync_child_mask: 0,
            mesh_division: 0,
            mesh_combine: false,
            keyframes: RangeU32::new(kf_start + 5, 2),
        });

        let midx = data.motions.len() as u32;
        data.motions.push(MotionDef {
            name: "z_and_stencil".to_owned(),
            last_time: 10.0,
            loop_time: -1.0,
            bounds: None,
            parameterize: None,
            layers: RangeU32::new(layer_start, 3),
            parameters: RangeU32::EMPTY,
            variable_tracks: RangeU32::EMPTY,
            priority: RangeU32::EMPTY,
        });
        data.charas[0].motions = RangeU32::new(0, midx + 1);

        let mut player = MotionPlayer::new(&data);
        player
            .play_chara("ui", "z_and_stencil", PlayFlags::NONE)
            .unwrap();
        let mut dl = DrawList::new();

        // Verify `KeyframeKind` raw encoding matches `sgre_steam.exe` `sub_1405156c0`
        // (`0 = Empty`, `2 = Step/Static`, `3 = Interpolated`).
        assert_eq!(KeyframeKind::from_raw(0), KeyframeKind::Empty);
        assert_eq!(KeyframeKind::from_raw(2), KeyframeKind::Step);
        assert_eq!(KeyframeKind::from_raw(3), KeyframeKind::Interpolated);
        assert_eq!(KeyframeKind::Step.raw(), 2);
        assert_eq!(KeyframeKind::Interpolated.raw(), 3);

        // At t = 2.0: stencil mask is active (`StateOnly(PushMask)` -> mask_geom ->
        // `StateOnly(UseMask)` -> child_geom -> `StateOnly(PopMask)` at z=5),
        // followed by `front_obj` at z=20 (sorted back-to-front by ascending Z).
        player.set_frame(2.0);
        player.evaluate(&mut dl);
        let cmds = dl.commands();
        assert_eq!(cmds.len(), 6);
        assert_eq!(cmds[0].primitive, DrawPrimitive::StateOnly);
        assert_eq!(cmds[0].mask_op, MaskOp::PushMask);
        assert_eq!(cmds[1].primitive, DrawPrimitive::Quad);
        assert_eq!(cmds[2].primitive, DrawPrimitive::StateOnly);
        assert_eq!(cmds[2].mask_op, MaskOp::UseMask);
        assert_eq!(cmds[3].primitive, DrawPrimitive::Quad);
        assert_eq!(cmds[4].primitive, DrawPrimitive::StateOnly);
        assert_eq!(cmds[4].mask_op, MaskOp::PopMask);
        assert_eq!(cmds[5].primitive, DrawPrimitive::Quad);
        assert_eq!(cmds[5].mask_op, MaskOp::None);
        assert!(cmds[3].z < cmds[5].z);

        // At t = 10.0 (`last_time`): stencil mask is `Empty` (passthrough), both `back_window`
        // (z=5) and `front_obj` (z=20) hold their final active keyframes before the end sentinel
        // and draw unmasked in ascending Z order.
        player.set_frame(10.0);
        player.evaluate(&mut dl);
        let cmds = dl.commands();
        assert_eq!(cmds.len(), 2);
        assert_eq!(cmds[0].mask_op, MaskOp::None);
        assert_eq!(cmds[1].mask_op, MaskOp::None);
        assert!((cmds[0].z - 5.0).abs() < 1e-3);
        assert!((cmds[1].z - 20.0).abs() < 1e-3);
    }

    #[test]
    fn parameterized_parent_propagates_clock_to_child_animation() {
        let mut data = make_synthetic_motion();
        let icon_idx = 0u32;
        let make_kf = |time: f32,
                       kind: KeyframeKind,
                       icon: Option<u32>,
                       nested: Option<NestedMotionRef>,
                       opa: f32| Keyframe {
            time,
            kind,
            mask: 0,
            icon_idx: icon,
            nested_motion: nested,
            nested_ctrl: crate::model::NestedMotionCtrl::default(),
            origin: [0.0, 0.0],
            coord: [0.0, 0.0, 0.0],
            flip: [false, false],
            angle_deg: 0.0,
            zoom: [1.0, 1.0],
            slant: [0.0, 0.0],
            opacity: opa,
            colors: [0x8080_80ff; 4],
            uniform_color: true,
            color_weight: 0x8080_80ff,
            blend: BlendMode::Normal,
            raw_bm: 0x10,
            time_interval: 0,
            curves: KeyframeCurves::LINEAR,
            bezier_patch_idx: None,
            coord_path_idx: None,
            stencil_wipe: None,
        };

        // Child animation `child_fade` (`last_time=30`): fades opacity 255 -> 0 across t=10..20.
        let child_m_idx = data.motions.len() as u32;
        let c_kf_start = data.keyframes.len() as u32;
        data.keyframes.push(make_kf(
            0.0,
            KeyframeKind::Step,
            Some(icon_idx),
            None,
            255.0,
        ));
        data.keyframes.push(make_kf(
            10.0,
            KeyframeKind::Interpolated,
            Some(icon_idx),
            None,
            255.0,
        ));
        data.keyframes
            .push(make_kf(20.0, KeyframeKind::Step, Some(icon_idx), None, 0.0));
        data.keyframes
            .push(make_kf(30.0, KeyframeKind::Empty, None, None, 255.0));
        let c_layer_start = data.layers.len() as u32;
        data.layers.push(LayerDef {
            label: "flash".to_owned(),
            uid: None,
            layer_type: LayerType::Obj,
            stencil_type: StencilType::None,
            shape: ShapeType::Point,
            parent_rel: -1,
            subtree_end_rel: 1,
            inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
            transform_order: TransformOp::DEFAULT_ORDER,
            rotate_transition: 0,
            parameterize: None,
            has_color_modifier: false,
            mesh_transform: false,
            mesh_sync_child_mask: 0,
            mesh_division: 0,
            mesh_combine: false,
            keyframes: RangeU32::new(c_kf_start, 4),
        });
        data.motions.push(MotionDef {
            name: "child_fade".to_owned(),
            last_time: 30.0,
            loop_time: -1.0,
            bounds: None,
            parameterize: None,
            layers: RangeU32::new(c_layer_start, 1),
            parameters: RangeU32::EMPTY,
            variable_tracks: RangeU32::EMPTY,
            priority: RangeU32::EMPTY,
        });

        // Parameterized selector `selector` (`param = "vis"`, `0=Empty`, `1=child_fade`).
        let sel_m_idx = data.motions.len() as u32;
        let sel_p_start = data.parameters.len() as u32;
        data.parameters.push(ParameterDef {
            id: "vis".to_owned(),
            range_begin: 0.0,
            range_end: 1.0,
            division: 1.0,
            discretization: true,
            enabled: true,
        });
        let s_kf_start = data.keyframes.len() as u32;
        data.keyframes
            .push(make_kf(0.0, KeyframeKind::Empty, None, None, 255.0));
        data.keyframes.push(make_kf(
            1.0,
            KeyframeKind::Step,
            None,
            Some(NestedMotionRef {
                chara_idx: 0,
                motion_idx: child_m_idx,
            }),
            255.0,
        ));
        data.keyframes
            .push(make_kf(2.0, KeyframeKind::Empty, None, None, 255.0));
        let s_layer_start = data.layers.len() as u32;
        data.layers.push(LayerDef {
            label: "sel_layer".to_owned(),
            uid: None,
            layer_type: LayerType::Motion,
            stencil_type: StencilType::None,
            shape: ShapeType::Point,
            parent_rel: -1,
            subtree_end_rel: 1,
            inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
            transform_order: TransformOp::DEFAULT_ORDER,
            rotate_transition: 0,
            parameterize: None,
            has_color_modifier: false,
            mesh_transform: false,
            mesh_sync_child_mask: 0,
            mesh_division: 0,
            mesh_combine: false,
            keyframes: RangeU32::new(s_kf_start, 3),
        });
        data.motions.push(MotionDef {
            name: "selector".to_owned(),
            last_time: 2.0,
            loop_time: -1.0,
            bounds: None,
            parameterize: Some(0),
            layers: RangeU32::new(s_layer_start, 1),
            parameters: RangeU32::new(sel_p_start, 1),
            variable_tracks: RangeU32::EMPTY,
            priority: RangeU32::EMPTY,
        });

        // Root `host_anim` (`last_time=60`): activates `selector` at t=20.
        let root_m_idx = data.motions.len() as u32;
        let r_kf_start = data.keyframes.len() as u32;
        data.keyframes
            .push(make_kf(0.0, KeyframeKind::Empty, None, None, 255.0));
        data.keyframes.push(make_kf(
            20.0,
            KeyframeKind::Step,
            None,
            Some(NestedMotionRef {
                chara_idx: 0,
                motion_idx: sel_m_idx,
            }),
            255.0,
        ));
        data.keyframes
            .push(make_kf(60.0, KeyframeKind::Empty, None, None, 255.0));
        let r_layer_start = data.layers.len() as u32;
        data.layers.push(LayerDef {
            label: "sel_host".to_owned(),
            uid: None,
            layer_type: LayerType::Motion,
            stencil_type: StencilType::None,
            shape: ShapeType::Point,
            parent_rel: -1,
            subtree_end_rel: 1,
            inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
            transform_order: TransformOp::DEFAULT_ORDER,
            rotate_transition: 0,
            parameterize: None,
            has_color_modifier: false,
            mesh_transform: false,
            mesh_sync_child_mask: 0,
            mesh_division: 0,
            mesh_combine: false,
            keyframes: RangeU32::new(r_kf_start, 3),
        });
        data.motions.push(MotionDef {
            name: "host_anim".to_owned(),
            last_time: 60.0,
            loop_time: -1.0,
            bounds: None,
            parameterize: None,
            layers: RangeU32::new(r_layer_start, 1),
            parameters: RangeU32::EMPTY,
            variable_tracks: RangeU32::EMPTY,
            priority: RangeU32::EMPTY,
        });
        data.charas[0].motions = RangeU32::new(0, root_m_idx + 1);

        let mut player = MotionPlayer::new(&data);
        player.set_variable("vis", 1.0);
        player
            .play_chara("ui", "host_anim", PlayFlags::NONE)
            .unwrap();
        let mut dl = DrawList::new();

        // At root t=25 -> child_clock = 5.0: flash is opaque (opa=255 -> alpha=1.0).
        player.set_frame(25.0);
        player.evaluate(&mut dl);
        assert_eq!(dl.commands().len(), 1);
        assert!((dl.vertices()[0].color[3] - 1.0).abs() < 1e-3);

        // At root t=35 -> child_clock = 15.0: midpoint of interpolated fade (alpha ~0.5).
        player.set_frame(35.0);
        player.evaluate(&mut dl);
        assert_eq!(dl.commands().len(), 1);
        assert!((dl.vertices()[0].color[3] - 0.5).abs() < 0.05);

        // At root t=45 -> child_clock = 25.0: flash has faded to 0 and is skipped.
        player.set_frame(45.0);
        player.evaluate(&mut dl);
        assert!(dl.is_empty());
    }

    #[test]
    fn stencil_wipe_computes_slope_offset_and_reverse() {
        let mut data = make_synthetic_motion();
        let make_wipe_kf =
            |time: f32,
             kind: KeyframeKind,
             icon_idx: Option<u32>,
             wipe: Option<crate::model::StencilWipe>| Keyframe {
                time,
                kind,
                mask: if wipe.is_some() { 1 << 29 } else { 0 },
                icon_idx,
                nested_motion: None,
                nested_ctrl: crate::model::NestedMotionCtrl::default(),
                origin: [0.0, 0.0],
                coord: [0.0, 0.0, 0.0],
                flip: [false, false],
                angle_deg: 0.0,
                zoom: [1.0, 1.0],
                slant: [0.0, 0.0],
                opacity: 255.0,
                colors: [0x8080_80ff; 4],
                uniform_color: true,
                color_weight: 0x8080_80ff,
                blend: BlendMode::Normal,
                raw_bm: 0x10,
                time_interval: 0,
                curves: KeyframeCurves::LINEAR,
                bezier_patch_idx: None,
                coord_path_idx: None,
                stencil_wipe: wipe,
            };

        let kf_start = data.keyframes.len() as u32;
        // Reverse wipe (`01_warning::show`): wrt 1.0 -> 0.0 across t=0..15, wsf=0.1.
        data.keyframes.push(make_wipe_kf(
            0.0,
            KeyframeKind::Interpolated,
            Some(0),
            Some(crate::model::StencilWipe {
                reverse: true,
                rate: 1.0,
                softness: 0.1,
                curve: u32::MAX,
            }),
        ));
        data.keyframes.push(make_wipe_kf(
            15.0,
            KeyframeKind::Step,
            Some(0),
            Some(crate::model::StencilWipe {
                reverse: true,
                rate: 0.0,
                softness: 0.1,
                curve: u32::MAX,
            }),
        ));
        // Child sprite masked by the wipe layer.
        data.keyframes
            .push(make_wipe_kf(0.0, KeyframeKind::Step, Some(0), None));

        let layer_start = data.layers.len() as u32;
        data.layers.push(LayerDef {
            label: "mask".to_owned(),
            uid: None,
            layer_type: LayerType::StencilComposite,
            stencil_type: StencilType::WriteMask,
            shape: ShapeType::Point,
            parent_rel: -1,
            subtree_end_rel: 2,
            inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
            transform_order: TransformOp::DEFAULT_ORDER,
            rotate_transition: 0,
            parameterize: None,
            has_color_modifier: false,
            mesh_transform: false,
            mesh_sync_child_mask: 0,
            mesh_division: 0,
            mesh_combine: false,
            keyframes: RangeU32::new(kf_start, 2),
        });
        data.layers.push(LayerDef {
            label: "content".to_owned(),
            uid: None,
            layer_type: LayerType::Obj,
            stencil_type: StencilType::None,
            shape: ShapeType::Point,
            parent_rel: 0,
            subtree_end_rel: 2,
            inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
            transform_order: TransformOp::DEFAULT_ORDER,
            rotate_transition: 0,
            parameterize: None,
            has_color_modifier: false,
            mesh_transform: false,
            mesh_sync_child_mask: 0,
            mesh_division: 0,
            mesh_combine: false,
            keyframes: RangeU32::new(kf_start + 2, 1),
        });
        let midx = data.motions.len() as u32;
        data.motions.push(MotionDef {
            name: "wipe_test".to_owned(),
            last_time: 30.0,
            loop_time: -1.0,
            bounds: None,
            parameterize: None,
            layers: RangeU32::new(layer_start, 2),
            parameters: RangeU32::EMPTY,
            variable_tracks: RangeU32::EMPTY,
            priority: RangeU32::EMPTY,
        });
        data.charas[0].motions = RangeU32::new(0, midx + 1);

        let mut player = MotionPlayer::new(&data);
        player
            .play_chara("ui", "wipe_test", PlayFlags::NONE)
            .unwrap();
        let mut dl = DrawList::new();

        // At t = 0.0 (wrt = 1.0): every tex.a in [0, 1] evaluates <= 0.0 (fully hidden).
        player.set_frame(0.0);
        player.evaluate(&mut dl);
        let [s0, o0] = dl.commands()[1].mask_wipe.expect("mask_wipe at t=0");
        assert!((0.0f32 * s0 + o0).clamp(0.0, 1.0) <= 1e-4);
        assert!((1.0f32 * s0 + o0).clamp(0.0, 1.0) <= 1e-4);

        // At t = 15.0 (wrt = 0.0): every tex.a in [0, 1] evaluates == 1.0 (fully revealed, zero hole).
        player.set_frame(15.0);
        player.evaluate(&mut dl);
        let [s1, o1] = dl.commands()[1].mask_wipe.expect("mask_wipe at t=15");
        assert!((0.0f32 * s1 + o1).clamp(0.0, 1.0) >= 0.999);
        assert!((1.0f32 * s1 + o1).clamp(0.0, 1.0) >= 0.999);
    }

    #[test]
    fn child_motion_override_propagates_scoped_variables() {
        let mut data = make_synthetic_motion();
        let p_start = data.parameters.len() as u32;
        data.parameters.push(ParameterDef {
            id: "select".to_owned(),
            range_begin: 0.0,
            range_end: 2.0,
            division: 2.0,
            discretization: false,
            enabled: true,
        });

        let kf_start = data.keyframes.len() as u32;
        // Parameterized child clip shifts X from 0 (select=0) to 200 (select=2).
        data.keyframes.push(Keyframe {
            time: 0.0,
            kind: KeyframeKind::Interpolated,
            coord: [0.0, 0.0, 0.0],
            icon_idx: Some(0),
            ..data.keyframes[2]
        });
        data.keyframes.push(Keyframe {
            time: 2.0,
            kind: KeyframeKind::Step,
            coord: [200.0, 0.0, 0.0],
            icon_idx: Some(0),
            ..data.keyframes[2]
        });
        let child_layer_start = data.layers.len() as u32;
        data.layers.push(LayerDef {
            label: "btn_sprite".to_owned(),
            uid: None,
            layer_type: LayerType::Obj,
            stencil_type: StencilType::None,
            shape: ShapeType::Point,
            parent_rel: -1,
            subtree_end_rel: 1,
            inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
            transform_order: TransformOp::DEFAULT_ORDER,
            rotate_transition: 0,
            parameterize: Some(0),
            has_color_modifier: false,
            mesh_transform: false,
            mesh_sync_child_mask: 0,
            mesh_division: 0,
            mesh_combine: false,
            keyframes: RangeU32::new(kf_start, 2),
        });
        let child_m_idx = data.motions.len() as u32;
        data.motions.push(MotionDef {
            name: "btn_select".to_owned(),
            last_time: 2.0,
            loop_time: -1.0,
            bounds: None,
            parameterize: None,
            layers: RangeU32::new(child_layer_start, 1),
            parameters: RangeU32::new(p_start, 1),
            variable_tracks: RangeU32::EMPTY,
            priority: RangeU32::EMPTY,
        });

        // Root menu has two sibling button layers referencing the same `btn_select` clip.
        let r_kf_start = data.keyframes.len() as u32;
        data.keyframes.push(Keyframe {
            time: 0.0,
            kind: KeyframeKind::Step,
            icon_idx: None,
            nested_motion: Some(NestedMotionRef {
                chara_idx: 0,
                motion_idx: child_m_idx,
            }),
            coord: [0.0, 0.0, 0.0],
            zoom: [1.0, 1.0],
            ..data.keyframes[2]
        });
        data.keyframes.push(Keyframe {
            time: 0.0,
            kind: KeyframeKind::Step,
            icon_idx: None,
            nested_motion: Some(NestedMotionRef {
                chara_idx: 0,
                motion_idx: child_m_idx,
            }),
            coord: [0.0, 100.0, 0.0],
            zoom: [1.0, 1.0],
            ..data.keyframes[2]
        });
        let r_layer_start = data.layers.len() as u32;
        for (idx, lbl) in ["btn_a", "btn_b"].iter().enumerate() {
            data.layers.push(LayerDef {
                label: (*lbl).to_owned(),
                uid: None,
                layer_type: LayerType::Motion,
                stencil_type: StencilType::None,
                shape: ShapeType::Point,
                parent_rel: -1,
                subtree_end_rel: (idx + 1) as u32,
                inherit_mask: inherit_mask::ALL_TRANSFORM | inherit_mask::OPACITY,
                transform_order: TransformOp::DEFAULT_ORDER,
                rotate_transition: 0,
                parameterize: None,
                has_color_modifier: false,
                mesh_transform: false,
                mesh_sync_child_mask: 0,
                mesh_division: 0,
                mesh_combine: false,
                keyframes: RangeU32::new(r_kf_start + idx as u32, 1),
            });
        }
        let root_m_idx = data.motions.len() as u32;
        data.motions.push(MotionDef {
            name: "menu".to_owned(),
            last_time: 10.0,
            loop_time: -1.0,
            bounds: None,
            parameterize: None,
            layers: RangeU32::new(r_layer_start, 2),
            parameters: RangeU32::EMPTY,
            variable_tracks: RangeU32::EMPTY,
            priority: RangeU32::EMPTY,
        });
        data.charas[0].motions = RangeU32::new(0, root_m_idx + 1);

        let mut overrides = BTreeMap::new();
        let mut ov_b = ChildMotionOverride::default();
        ov_b.variables.insert("select".to_owned(), 2.0);
        overrides.insert("btn_b".to_owned(), ov_b);

        let mut player = MotionPlayer::new(&data);
        player.play_chara("ui", "menu", PlayFlags::NONE).unwrap();
        player.set_child_overrides(&overrides);
        let mut dl = DrawList::new();
        player.evaluate(&mut dl);
        assert_eq!(dl.commands().len(), 2);

        // `btn_b` (drawn first in reverse layer order) is shifted by +200 X; `btn_a` stays at 0.
        let b_cx = 0.5 * (dl.vertices()[0].pos[0] + dl.vertices()[2].pos[0]);
        let a_cx = 0.5 * (dl.vertices()[4].pos[0] + dl.vertices()[6].pos[0]);
        assert!(
            (b_cx - 200.0).abs() < 1.0,
            "expected btn_b at x=200, got {b_cx}"
        );
        assert!(a_cx.abs() < 1.0, "expected btn_a at x=0, got {a_cx}");
    }
}
