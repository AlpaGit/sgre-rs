//! Compact, flat, GPU-independent data model for M2LIB PSB v4 `motion` documents.
//!
//! All variable-size arrays (icons, mesh vertices/indices, easing spline knots, Bezier FFD
//! patches, layers, keyframes, parameters, and variables) are stored in contiguous `Vec` pools on
//! [`MotionData`] and referenced via `u32` ranges (`RangeU32`). This avoids pointer-chasing trees,
//! minimizes heap allocations during parsing, and keeps hot per-frame evaluation cache-friendly.

use std::collections::HashMap;

use m2_media::{ChunkRef, TileFormat};

use crate::draw::{BlendMode, Rect2D};

/// Compact half-open `[start, start + len)` slice index into a flat pool on [`MotionData`].
///
/// `Copy` because it is two `u32` indices.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Hash)]
pub struct RangeU32 {
    /// Start element index.
    pub start: u32,
    /// Number of elements.
    pub len: u32,
}

impl RangeU32 {
    /// Empty range at index 0.
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    /// Creates a new `RangeU32`.
    #[inline]
    pub const fn new(start: u32, len: u32) -> Self {
        Self { start, len }
    }

    /// Converts to a `usize` slice range.
    #[inline]
    pub const fn as_range(self) -> core::ops::Range<usize> {
        let s = self.start as usize;
        s..(s + self.len as usize)
    }

    /// Returns `true` if `len == 0`.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// High-level classification of a PSB v4 `motion` file.
///
/// `Copy` because it is a fieldless enum.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum MotionKind {
    /// Standard M2LIB 2D animation (UI screens, dialogs, cellphone, animated BG/CG, effects).
    Standard,
    /// E-mote 3.03 character rig containing a non-null `metadata` object (`format = "emote"`).
    Emote,
}

/// Logical screen canvas dimensions stored in PSB `screenSize`.
///
/// `Copy` because it consists of four `f32` scalars.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct ScreenSize {
    /// Canvas width in pixels.
    pub width: f32,
    /// Canvas height in pixels.
    pub height: f32,
    /// Origin X offset in pixels.
    pub origin_x: f32,
    /// Origin Y offset in pixels.
    pub origin_y: f32,
}

impl Default for ScreenSize {
    fn default() -> Self {
        Self {
            width: 1920.0,
            height: 1080.0,
            origin_x: 0.0,
            origin_y: 0.0,
        }
    }
}

/// Lightweight texture atlas descriptor parsed from `source.<name>.texture` without decoding or
/// copying any `BC7`/`L8`/`A8` pixel payload.
///
/// `media_index` matches the 0-based order visited by [`m2_media::for_each_motion_atlas`], so a
/// `wgpu` host can load textures lazily on demand.
#[derive(Debug)]
pub struct AtlasRef {
    /// Source name inside PSB `source` (for example `"tex#000"`, `"tex"`, `"#mask"`).
    pub name: String,
    /// Allocated texture width in pixels.
    pub width: u32,
    /// Allocated texture height in pixels.
    pub height: u32,
    /// Active (unpadded) width in pixels.
    pub truncated_width: u32,
    /// Active (unpadded) height in pixels.
    pub truncated_height: u32,
    /// Pixel / compression format (`BC7`, `L8`, `A8`, `RGBA8`).
    pub format: TileFormat,
    /// PSB chunk table reference holding raw texture bytes.
    pub chunk: ChunkRef,
    /// Zero-based index corresponding to `m2_media::for_each_motion_atlas` enumeration order.
    pub media_index: usize,
}

/// Pre-triangulated 2D mesh geometry parsed from `icon.mesh` (`extra_chunks` `vertices`,
/// `tristrip`, and `meshMatrix`, verified in `sub_140527b40` and `sub_140503a6a`).
///
/// Triangle strips are expanded once at parse time into clean triangle-list indices (skipping
/// degenerate triangles and preserving consistent winding).
///
/// `Copy` because it contains only slice ranges and a 6-float affine matrix.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct IconMesh {
    /// Slice into [`MotionData::mesh_vertices`] (normalized `[0, 1]` part coordinates).
    pub vertices: RangeU32,
    /// Slice into [`MotionData::mesh_indices`] (triangle-list indices relative to `0..vertices.len`).
    pub indices: RangeU32,
    /// 2x3 row-major affine matrix `[m00, m01, tx, m10, m11, ty]` mapping normalized mesh vertices
    /// to icon-local pixel coordinates relative to `(origin_x, origin_y)` (`sub_140527b40`).
    pub matrix: [f32; 6],
}

/// Sprite/part icon definition inside a texture atlas (`source.<src>.icon.<name>`).
#[derive(Debug)]
pub struct IconDef {
    /// Index into [`MotionData::atlases`].
    pub atlas_index: u32,
    /// Left X offset on the atlas texture in pixels.
    pub left: f32,
    /// Top Y offset on the atlas texture in pixels.
    pub top: f32,
    /// Icon width in pixels.
    pub width: f32,
    /// Icon height in pixels.
    pub height: f32,
    /// Pivot X offset in pixels relative to the icon's top-left corner.
    pub origin_x: f32,
    /// Pivot Y offset in pixels relative to the icon's top-left corner.
    pub origin_y: f32,
    /// Icon resolution scale factor (defaults to `1.0` when omitted, `sub_140518540`).
    pub resolution: f32,
    /// Raw M2LIB icon attribute flags (`attr`).
    pub attr: u32,
    /// Optional pre-triangulated 2D mesh parsed from PSB v4 `extra_chunks`.
    pub mesh: Option<IconMesh>,
}

/// Single knot of an M2LIB natural cubic spline easing curve (`sub_1405059e0`, `sub_14051db70`).
///
/// `Copy` because it is three `f32` values.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct SplineKnot {
    /// Input parameter `x` in `[0.0, 1.0]`.
    pub x: f32,
    /// Output parameter `y`.
    pub y: f32,
    /// Precomputed second derivative `p` (`y''`) at this knot.
    pub p: f32,
}

/// One piecewise spline segment belonging to an [`EasingCurve`].
///
/// `Copy` because it is a compact range into [`MotionData::spline_knots`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct SplineSegment {
    /// Range of [`SplineKnot`] entries in [`MotionData::spline_knots`].
    pub knots: RangeU32,
}

/// Reusable easing curve entry from root `easing` list (`sub_1405059e0`).
///
/// `Copy` because it is a compact range into [`MotionData::spline_segments`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct EasingCurve {
    /// Range of [`SplineSegment`] entries in [`MotionData::spline_segments`].
    pub segments: RangeU32,
}

/// Curved 2D translation path (`content.cp`, evaluated in `sub_140529790`).
///
/// Maps normalized progress `t in [0, 1]` to chord-space `(px, py)` where `(0, 0)` is the start
/// keyframe position and `(1, 0)` is the end keyframe position.
#[derive(Debug)]
pub struct CoordPath {
    /// Segment parameter breakpoints `t` (monotonically increasing from `0.0` to `1.0`).
    pub t: Vec<f32>,
    /// X control coordinates (cubic Bezier segments: `3 * seg_count + 1` points).
    pub x: Vec<f32>,
    /// Y control coordinates (cubic Bezier segments: `3 * seg_count + 1` points).
    pub y: Vec<f32>,
}

/// M2LIB layer type (`layer.type`, verified in `sub_140515910` and string table `0x1405fb280`).
///
/// `Copy` because it is a small enum.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum LayerType {
    /// `0` (`LAYER_TYPE_OBJ`): Drawable sprite or mesh layer.
    Obj,
    /// `1` (`LAYER_TYPE_SHAPE`): Marker / hit-test shape (`point`, `circle`, `rect`, `quad`).
    Shape,
    /// `2` (`LAYER_TYPE_LAYOUT`): Group / folder / null container layer.
    Layout,
    /// `3` (`LAYER_TYPE_MOTION`): Nested child motion playback layer (`src` = chara, `icon` = motion).
    Motion,
    /// `4` (`LAYER_TYPE_PARTICLE`): Particle emitter layer.
    Particle,
    /// `5` (`LAYER_TYPE_CAMERA`): Camera layer.
    Camera,
    /// `6` (`LAYER_TYPE_MODEL`): External 3D model layer.
    Model,
    /// `7` (`LAYER_TYPE_CLIP`): Axis-aligned scissor clip rect layer (`[-16, 16]` scaled).
    Clip,
    /// `8` (`LAYER_TYPE_TEXT`): Text placeholder layer.
    Text,
    /// `9` (`LAYER_TYPE_ANCHOR`): Anchor point layer.
    Anchor,
    /// `12` (`0x0c`): Stencil composite mask layer (`stencilCompositeMaskLayerList`).
    StencilComposite,
    /// Unknown/future layer type preserved verbatim.
    Unknown(i32),
}

impl LayerType {
    /// Converts a raw M2LIB `layer.type` integer into [`LayerType`].
    #[inline]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::Obj,
            1 => Self::Shape,
            2 => Self::Layout,
            3 => Self::Motion,
            4 => Self::Particle,
            5 => Self::Camera,
            6 => Self::Model,
            7 => Self::Clip,
            8 => Self::Text,
            9 => Self::Anchor,
            12 => Self::StencilComposite,
            other => Self::Unknown(other),
        }
    }

    /// Returns the raw integer value for reporting/diagnostics.
    #[inline]
    pub const fn raw(self) -> i32 {
        match self {
            Self::Obj => 0,
            Self::Shape => 1,
            Self::Layout => 2,
            Self::Motion => 3,
            Self::Particle => 4,
            Self::Camera => 5,
            Self::Model => 6,
            Self::Clip => 7,
            Self::Text => 8,
            Self::Anchor => 9,
            Self::StencilComposite => 12,
            Self::Unknown(v) => v,
        }
    }
}

/// Marker / hit-test shape variant for [`LayerType::Shape`] (`sub_140525830`).
///
/// `Copy` because it is a small enum.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum ShapeType {
    /// `0` (`SHAPE_TYPE_POINT`): Single 2D point marker.
    Point,
    /// `1` (`SHAPE_TYPE_CIRCLE`): Circle of radius `zoom_x * 8.0`.
    Circle,
    /// `2` (`SHAPE_TYPE_RECT`): Axis-aligned box `[-zoom_x * 8, +zoom_x * 8] x [-zoom_y * 8, +zoom_y * 8]`.
    Rect,
    /// `3` (`SHAPE_TYPE_QUAD`): Oriented 2D quad `[-8, +8] x [-8, +8]` transformed by layer matrix.
    Quad,
    /// Unknown shape value preserved verbatim.
    Unknown(i32),
}

impl ShapeType {
    /// Converts a raw `layer.shape` integer into [`ShapeType`].
    #[inline]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::Point,
            1 => Self::Circle,
            2 => Self::Rect,
            3 => Self::Quad,
            other => Self::Unknown(other),
        }
    }
}

/// Stencil behavior on a layer (`layer.stencilType`, `sub_140515910`).
///
/// `Copy` because it is a small enum.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum StencilType {
    /// `0`: Normal layer, no stencil role.
    None,
    /// `1`: Writes mask geometry into the stencil buffer (`PushMask`).
    WriteMask,
    /// `5`: Draws clipped by the active stencil mask (`UseMask`).
    UseMask,
    /// Unknown stencil type preserved verbatim.
    Unknown(i32),
}

impl StencilType {
    /// Converts a raw `layer.stencilType` integer into [`StencilType`].
    #[inline]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::None,
            1 => Self::WriteMask,
            5 => Self::UseMask,
            other => Self::Unknown(other),
        }
    }
}

/// One step in a layer's 2x2 local transform order (`layer.transformOrder`, `sub_14050ffb0`).
///
/// `Copy` because it is a fieldless enum.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum TransformOp {
    /// `0`: Flip (`fx`, `fy`).
    Flip,
    /// `1`: Rotation (`angle` in degrees).
    Rotate,
    /// `2`: Zoom/scale (`zx`, `zy`).
    Zoom,
    /// `3`: Slant/shear (`sx`, `sy`).
    Slant,
}

impl TransformOp {
    /// Standard default M2LIB order (`[0, 3, 2, 1]`): Flip, then Slant, then Zoom, then Rotate.
    pub const DEFAULT_ORDER: [Self; 4] = [Self::Flip, Self::Slant, Self::Zoom, Self::Rotate];

    /// Converts a raw `transformOrder` integer into [`TransformOp`].
    #[inline]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::Flip,
            1 => Self::Rotate,
            2 => Self::Zoom,
            3 => Self::Slant,
            _ => Self::Flip,
        }
    }
}

/// Interpolation mode of a keyframe (`frame.type`, verified in `sub_1405156c0`).
///
/// `Copy` because it is a small enum.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum KeyframeKind {
    /// `0`: Empty / invisible span (layer does not render until the next non-empty keyframe).
    Empty,
    /// `3`: Interpolated keyframe (linear or eased via `ccc`/`acc`/`zcc`/`scc`/`occ` cubic spline;
    /// verified in `sgre_steam.exe` `sub_1405156c0`: `type == 3` sets `is_interpolated = 1`).
    Interpolated,
    /// `2`: Step/hold keyframe (holds value until next keyframe with no interpolation;
    /// verified in `sgre_steam.exe` `sub_1405156c0`: `type == 2` sets `is_interpolated = 0`).
    Step,
    /// Unknown raw keyframe type preserved verbatim.
    Unknown(i32),
}

impl KeyframeKind {
    /// Converts a raw `frame.type` integer into [`KeyframeKind`] (`sgre_steam.exe` `sub_1405156c0`).
    #[inline]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::Empty,
            2 => Self::Step,
            3 => Self::Interpolated,
            other => Self::Unknown(other),
        }
    }

    /// Returns the raw integer code.
    #[inline]
    pub const fn raw(self) -> i32 {
        match self {
            Self::Empty => 0,
            Self::Step => 2,
            Self::Interpolated => 3,
            Self::Unknown(v) => v,
        }
    }
}

/// Resolved target of a [`LayerType::Motion`] keyframe (`src` = chara, `icon` = motion).
///
/// `Copy` because it is two `u32` indices into [`MotionData::charas`] and [`MotionData::motions`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct NestedMotionRef {
    /// Index into [`MotionData::charas`].
    pub chara_idx: u32,
    /// Global index into [`MotionData::motions`].
    pub motion_idx: u32,
}

/// Playback control attached to a [`LayerType::Motion`] keyframe (`content.motion`, `sub_1405140a0`).
///
/// `Copy` because all fields are scalars.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct NestedMotionCtrl {
    /// Raw playback flags (`content.motion.flags`).
    pub flags: u32,
    /// Time offset added to the nested motion clock (`content.motion.timeOffset`).
    pub time_offset: f32,
}

impl Default for NestedMotionCtrl {
    fn default() -> Self {
        Self {
            flags: 0,
            time_offset: 0.0,
        }
    }
}

/// Per-channel easing curve indices into [`MotionData::easing_curves`] (`u32::MAX` = linear).
///
/// `Copy` because it is five compact `u32` indices.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct KeyframeCurves {
    /// Translation curve index (`ccc`), or `u32::MAX` for linear.
    pub coord: u32,
    /// Rotation curve index (`acc`), or `u32::MAX` for linear.
    pub angle: u32,
    /// Scale curve index (`zcc`), or `u32::MAX` for linear.
    pub zoom: u32,
    /// Shear/slant curve index (`scc`), or `u32::MAX` for linear.
    pub slant: u32,
    /// Opacity/color curve index (`occ`), or `u32::MAX` for linear.
    pub color: u32,
}

impl KeyframeCurves {
    /// Linear interpolation on every channel.
    pub const LINEAR: Self = Self {
        coord: u32::MAX,
        angle: u32::MAX,
        zoom: u32::MAX,
        slant: u32::MAX,
        color: u32::MAX,
    };
}

/// Stencil wipe parameters parsed from `content.stc` on [`LayerType::StencilComposite`]
/// when `content.mask & 0x2000_0000 != 0` (`sgre_steam.exe` `sub_1405140a0`, `sub_14050cea0`,
/// `sub_14050bf90`).
///
/// `Copy` because all fields are compact scalars.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct StencilWipe {
    /// Reverse wipe rule direction (`stc.wrv != 0`, flips sampled rule alpha `a` to `1.0 - a`).
    pub reverse: bool,
    /// Wipe progress rate in `[0.0, 1.0]` (`stc.wrt`: `0.0` = fully revealed, `1.0` = fully hidden).
    pub rate: f32,
    /// Wipe softness in `[0.0, 1.0]` (`stc.wsf`: `0.0` = sharp edge `slope = 1024.0`, `1.0` = soft).
    pub softness: f32,
    /// Easing curve index into [`MotionData::easing_curves`] (`stc.wcc`), or `u32::MAX` for linear.
    pub curve: u32,
}

/// Evaluated keyframe snapshot parsed from one `frameList` entry (`sub_1405140a0`).
#[derive(Debug)]
pub struct Keyframe {
    /// Keyframe timestamp in 60 Hz frame units (or parameter space when parameterized).
    pub time: f32,
    /// Keyframe interpolation mode (`Empty`, `Interpolated`, `Step`).
    pub kind: KeyframeKind,
    /// Raw `content.mask` bitfield.
    pub mask: u32,
    /// Resolved icon index into [`MotionData::icons`] for sprite/stencil layers.
    pub icon_idx: Option<u32>,
    /// Resolved nested motion reference for [`LayerType::Motion`] layers.
    pub nested_motion: Option<NestedMotionRef>,
    /// Nested motion playback controls (`content.motion`).
    pub nested_ctrl: NestedMotionCtrl,
    /// Origin offset `(ox, oy)` in pixels.
    pub origin: [f32; 2],
    /// Local position `[x, y, z]`.
    pub coord: [f32; 3],
    /// Horizontal / vertical flip flags (`fx`, `fy`).
    pub flip: [bool; 2],
    /// Rotation angle in **degrees** (`sub_14050ffb0` multiplies by `PI / 180.0`).
    pub angle_deg: f32,
    /// Scale `[zx, zy]`.
    pub zoom: [f32; 2],
    /// Shear/slant `[sx, sy]`.
    pub slant: [f32; 2],
    /// Opacity in `[0.0, 255.0]` (`content.opa`, default `255.0`).
    pub opacity: f32,
    /// Four corner colors packed as `0xRR_GG_BB_AA` (uniform when all 4 are identical).
    pub colors: [u32; 4],
    /// Whether all 4 corner colors are identical (fast path).
    pub uniform_color: bool,
    /// Color weight/modifier (`content.cw`, default `0x808080ff`).
    pub color_weight: u32,
    /// Decoded blend mode.
    pub blend: BlendMode,
    /// Raw `content.bm` value (default `0x10`).
    pub raw_bm: u16,
    /// Optional time quantization interval (`content.ti`).
    pub time_interval: u32,
    /// Per-channel cubic spline easing curve indices.
    pub curves: KeyframeCurves,
    /// Optional index into [`MotionData::bezier_patches`] for 4x4 bicubic Bezier FFD (`content.mesh.bp`).
    pub bezier_patch_idx: Option<u32>,
    /// Optional index into [`MotionData::coord_paths`] for curved translation (`content.cp`).
    pub coord_path_idx: Option<u32>,
    /// Optional stencil wipe parameters (`content.stc`, bit 29 `0x2000_0000`).
    pub stencil_wipe: Option<StencilWipe>,
}

/// Bitmask constants for `layer.inheritMask` (`sub_14050d7b0`).
pub mod inherit_mask {
    /// Inherit horizontal flip (`fx`).
    pub const FLIP_X: u32 = 1 << 2;
    /// Inherit vertical flip (`fy`).
    pub const FLIP_Y: u32 = 1 << 3;
    /// Inherit rotation (`angle`).
    pub const ANGLE: u32 = 1 << 4;
    /// Inherit X scale (`zx`).
    pub const ZOOM_X: u32 = 1 << 5;
    /// Inherit Y scale (`zy`).
    pub const ZOOM_Y: u32 = 1 << 6;
    /// Inherit X slant (`sx`).
    pub const SLANT_X: u32 = 1 << 7;
    /// Inherit Y slant (`sy`).
    pub const SLANT_Y: u32 = 1 << 8;
    /// Inherit color tint (`color_weight` / modifier).
    pub const COLOR: u32 = 1 << 9;
    /// Inherit opacity (`opa`).
    pub const OPACITY: u32 = 1 << 10;
    /// All 2x2 transform bits (`0x1fc`).
    pub const ALL_TRANSFORM: u32 = 0x1fc;
    /// Ignore parent layout coordinate transform (`0x400000`).
    pub const IGNORE_PARENT_TRANSFORM: u32 = 0x400000;
    /// Do NOT inherit ancestor Bezier FFD mesh deformation (`0x2000000`, `sub_140521fe0`).
    pub const BLOCK_MESH_TRANSFORM: u32 = 0x2000000;
}

/// Flat pre-order layer node inside [`MotionData::layers`].
#[derive(Debug)]
pub struct LayerDef {
    /// Layer label (used for `MotionLayerSetter`, `MotionLayerGetter`, markers, and bounds).
    pub label: String,
    /// Optional unique identifier string (`layer.uid`, used by E-mote rigs).
    pub uid: Option<String>,
    /// Layer kind (`Obj`, `Shape`, `Layout`, `Motion`, `Clip`, `StencilComposite`, ...).
    pub layer_type: LayerType,
    /// Stencil masking role (`None`, `WriteMask`, `UseMask`).
    pub stencil_type: StencilType,
    /// Shape subtype for [`LayerType::Shape`] layers.
    pub shape: ShapeType,
    /// Index of the parent layer relative to this motion's `layers.start`, or `-1` for top-level.
    pub parent_rel: i32,
    /// Exclusive end index (relative to `motion.layers.start`) of this layer's entire subtree.
    /// Allows skipping an invisible branch in O(1) without recursion.
    pub subtree_end_rel: u32,
    /// Inheritance bitmask (`inherit_mask::*`).
    pub inherit_mask: u32,
    /// Order in which Flip/Slant/Zoom/Rotate compose into the local 2x2 matrix (`sub_14050ffb0`).
    pub transform_order: [TransformOp; 4],
    /// Angle interpolation mode (`0` = shortest arc, `1` = linear, `sub_140529480`).
    pub rotate_transition: u8,
    /// Optional index into the owning motion's `parameters` slice (`layer.parameterize`).
    pub parameterize: Option<u16>,
    /// Whether `hasColorModifier` is enabled (`sub_140515910`).
    pub has_color_modifier: bool,
    /// Whether this layer carries a 4x4 bicubic Bezier FFD mesh (`meshTransform == 1`).
    pub mesh_transform: bool,
    /// Bitmask controlling how mesh deformation propagates to children (`meshSyncChildMask`).
    pub mesh_sync_child_mask: u32,
    /// Subdivision count for grid meshes when no pre-triangulated `IconMesh` is present.
    pub mesh_division: u16,
    /// Whether this layer combines with parent mesh deformation (`meshCombine`).
    pub mesh_combine: bool,
    /// Range of keyframes in [`MotionData::keyframes`] sorted by ascending `time`.
    pub keyframes: RangeU32,
}

/// Variable-driven timeline parameter (`motion.parameter[i]`, verified in `sub_140516b70`).
#[derive(Debug)]
pub struct ParameterDef {
    /// Variable identifier string (e.g. `"head_LR"`, `"head_UD"`, `"face_eye_open_l"`, `"face_talk"`).
    pub id: String,
    /// Start of the variable input range (`rangeBegin`).
    pub range_begin: f32,
    /// End of the variable input range (`rangeEnd`).
    pub range_end: f32,
    /// Output timeline span (`division`): variable maps linearly to `[0.0, division]`.
    pub division: f32,
    /// If `true`, truncates the variable value to an integer before mapping (`sub_140516b70`).
    pub discretization: bool,
    /// Whether this parameter is enabled (`enabled != 0`).
    pub enabled: bool,
}

impl ParameterDef {
    /// Evaluates the exact M2LIB parameter-to-frame mapping verified in `sub_140516b70`.
    #[inline]
    pub fn evaluate(&self, raw_value: f32) -> f32 {
        if !self.enabled || self.range_begin == self.range_end || self.division <= 0.0 {
            return 0.0;
        }
        let v = if self.discretization {
            raw_value.trunc()
        } else {
            raw_value
        };
        let lo = self.range_begin.min(self.range_end);
        let hi = self.range_begin.max(self.range_end);
        let clamped = v.clamp(lo, hi);
        (clamped - self.range_begin) * self.division / (self.range_end - self.range_begin)
    }
}

/// Single keyframe on a motion-level variable track (`motion.variable[i].frameList`).
///
/// `Copy` because it is three scalars.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct VariableKeyframe {
    /// Timestamp in 60 Hz frame units.
    pub time: f32,
    /// Keyframe type (`Empty`, `Interpolated`, `Step`).
    pub kind: KeyframeKind,
    /// Variable float value at this keyframe.
    pub value: f32,
}

/// Motion-level animated variable track (`motion.variable[i]`, `sub_14050f9b0`).
#[derive(Debug)]
pub struct VariableTrack {
    /// Full variable name (`scope + label` when `scope` is non-empty, else `label`).
    pub name: String,
    /// Slice into [`MotionData::variable_keyframes`].
    pub keyframes: RangeU32,
}

/// One dynamic layer-order keyframe on a [`MotionDef`] (`motion.priority`, verified at
/// `sgre_steam.exe` `0x14051cfb0` and `0x14050b910`).
///
/// Each entry stores a front-to-back permutation of local layer indices (`0..motion.layers.len`).
/// At draw time (`sub_14050bf90`), M2LIB iterates this list in **reverse** (back-to-front).
///
/// `Copy` because it is a timestamp and a compact range.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct PriorityKeyframe {
    /// Timestamp in 60 Hz frame units.
    pub time: f32,
    /// Slice into [`MotionData::priority_indices`].
    pub order: RangeU32,
}

/// One named animation timeline under a [`CharaDef`].
#[derive(Debug)]
pub struct MotionDef {
    /// Motion name (for example `"show"`, `"normal"`, `"hide"`, `"タイムライン構造"`).
    pub name: String,
    /// Duration in 60 Hz frame units (`lastTime`).
    pub last_time: f32,
    /// Loop restart frame (`loopTime`, negative means non-looping).
    pub loop_time: f32,
    /// Static author-defined bounding box (`bounds`), if present.
    pub bounds: Option<Rect2D>,
    /// Optional motion-level `parameterize` index into `parameters`.
    pub parameterize: Option<u16>,
    /// Range of [`LayerDef`] nodes in [`MotionData::layers`] (pre-order tree traversal).
    pub layers: RangeU32,
    /// Range of [`ParameterDef`] entries in [`MotionData::parameters`].
    pub parameters: RangeU32,
    /// Range of [`VariableTrack`] entries in [`MotionData::variable_tracks`].
    pub variable_tracks: RangeU32,
    /// Range of [`PriorityKeyframe`] entries in [`MotionData::priority_keyframes`] (`motion.priority`).
    pub priority: RangeU32,
}

/// One named character / UI object group inside PSB `object`.
#[derive(Debug)]
pub struct CharaDef {
    /// Character or UI object name (for example `"SELECT1"`, `"MSGWIN"`, `"all_parts"`).
    pub name: String,
    /// Range of [`MotionDef`] entries in [`MotionData::motions`].
    pub motions: RangeU32,
}

/// Named preset keyframe inside an E-mote `metadata.variableList` entry (`sub_1402c95b0`).
#[derive(Debug)]
pub struct EmoteVariablePreset {
    /// Preset label (e.g. `"通常"`, `"右"`, `"左"`).
    pub label: String,
    /// Variable numeric value (`frame`).
    pub value: f32,
}

/// E-mote pose/expression variable declaration from `metadata.variableList`.
#[derive(Debug)]
pub struct EmoteVariableDef {
    /// Variable identifier (e.g. `"head_LR"`, `"head_UD"`, `"face_eye_open"`, `"face_talk"`).
    pub label: String,
    /// Named preset values for this variable.
    pub presets: Vec<EmoteVariablePreset>,
}

/// E-mote timeline descriptor from `metadata.timelineControl`.
#[derive(Debug)]
pub struct EmoteTimelineDef {
    /// Timeline name (e.g. `"表情_平常a"`, `"表情_笑"`).
    pub label: String,
    /// Whether this timeline is differential (`diff != 0`).
    pub diff: bool,
    /// Duration in frames (`-1.0` for static pose timelines).
    pub last_time: f32,
    /// Loop start frame (`-1.0` when non-looping).
    pub loop_time: f32,
}

/// Inclusive integer range `[lower, upper]` inside an [`EmoteSelectorOption`] (`sub_1402c82e0`).
///
/// `Copy` because it is two `i32` bounds.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct EmoteSelectorRange {
    /// Inclusive lower bound (`lower`, defaults to option index).
    pub lower: i32,
    /// Inclusive upper bound (`upper`, defaults to option index).
    pub upper: i32,
}

/// One target fade/switch variable bound inside an [`EmoteSelectorControl`]
/// (`sub_1402c82e0`, `sub_1402d8c20`).
#[derive(Debug)]
pub struct EmoteSelectorOption {
    /// Target motion variable name (e.g. `"fade_eye_type_a"`, `"fade_mouth_0"`).
    pub target_var: String,
    /// Value assigned when the selector input is outside all `ranges` (`offValue`).
    pub off_value: f32,
    /// Value assigned when the selector input matches any `[lower, upper]` range (`onValue`).
    pub on_value: f32,
    /// Whether transitions apply immediately without fade interpolation (`imm`).
    pub immediate: bool,
    /// Active inclusive `[lower, upper]` ranges (merged when multiple options share a `label`).
    pub ranges: Vec<EmoteSelectorRange>,
}

/// E-mote selector controller (`metadata.selectorControl` and `metadata.customSelectorList`,
/// verified in `sub_1402c82e0`, `sub_1402bc5a0`, and `sub_1402d8c20`).
///
/// Maps an integer-valued selector variable (e.g. `face_mouth`, `face_eye`, `pose_*`) to one or
/// more `fade_*` target variables controlling part visibility.
#[derive(Debug)]
pub struct EmoteSelectorControl {
    /// Selector input variable name (`label`).
    pub input_var: String,
    /// Minimum option lower bound.
    pub min_value: i32,
    /// Maximum option upper bound.
    pub max_value: i32,
    /// Target variable options evaluated when `input_var` changes.
    pub options: Vec<EmoteSelectorOption>,
}

/// Inventory of Phase-2 E-mote Velvety physics modules declared in `metadata`.
///
/// Phase 1 parses and reports these counts cleanly so Phase 2 physics solvers can attach directly
/// without re-parsing the PSB.
///
/// `Copy` because all fields are `u16` counts and booleans.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct VelvetyInventory {
    /// Whether `velvetyCommonParams` is present.
    pub has_common_params: bool,
    /// Number of `velvetyCatenaryControl` entries.
    pub catenary_count: u16,
    /// Number of `velvetyJellyControl` entries.
    pub jelly_count: u16,
    /// Number of `velvetyStretchControl` entries.
    pub stretch_count: u16,
    /// Number of `velvetyStringControl` entries.
    pub string_count: u16,
    /// Number of `velvetyBloomControl` entries.
    pub bloom_count: u16,
    /// Number of `velvetyEmbedWindControl` entries.
    pub wind_count: u16,
    /// Number of `velvetySynchronizeControl` entries.
    pub sync_count: u16,
}

/// Inclusive loop and track range companion to [`EmoteTimelineDef`] (`sub_1402c54a0`).
///
/// Stored 1-to-1 with [`EmoteMetadata::timelines`] inside [`EmoteDynamics::timeline_spans`].
#[derive(Debug)]
pub struct EmoteTimelineSpan {
    /// Loop restart frame (`loopBegin`, `< 0.0` when non-looping).
    pub loop_begin: f32,
    /// Loop end frame (`loopEnd`, `<= loop_begin` when non-looping).
    pub loop_end: f32,
    /// Range of [`EmoteTimelineTrack`] entries in [`EmoteDynamics::timeline_tracks`].
    pub tracks: RangeU32,
    /// Label normalized with fullwidth ASCII folded to halfwidth (`sub_1402d32f0`).
    pub normalized_label: String,
}

/// One variable track inside an E-mote timeline (`timelineControl[i].variableList[j]`).
#[derive(Debug)]
pub struct EmoteTimelineTrack {
    /// Target E-mote variable name (e.g. `"head_LR"`, `"face_eye_open"`, `"face_mouth"`).
    pub label: String,
    /// Range of [`EmoteTimelineKeyframe`] entries in [`EmoteDynamics::timeline_keyframes`].
    pub keyframes: RangeU32,
}

/// One keyframe on an [`EmoteTimelineTrack`] (`sub_1402c54a0`).
///
/// `Copy` because all fields are compact scalars.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct EmoteTimelineKeyframe {
    /// Timestamp in 60 Hz frame units.
    pub time: f32,
    /// `true` when raw `frame.type == 0` (empty/release keyframe).
    pub empty: bool,
    /// Target variable value (`content.value`).
    pub value: f32,
    /// E-mote easing parameter (`content.easing`, evaluated by `sub_14053ba60`).
    pub easing: f32,
}

/// Mapping mode for an E-mote 2D variable clamp (`clampControl[i].type`, `sub_1402ce4b0`).
///
/// `Copy` because it is a compact enum.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum ClampType {
    /// `0`: Smooth square-to-disk mapping preserving diagonal corners smoothly.
    SmoothSquareToDisk,
    /// `1`: Hard radial disk clamp (`r > 1 => (x, y) /= r`).
    RadialDisk,
    /// Unknown clamp mode preserved verbatim.
    Unknown(i32),
}

impl ClampType {
    /// Converts a raw `clampControl.type` integer into [`ClampType`].
    #[inline]
    pub const fn from_raw(raw: i32) -> Self {
        match raw {
            0 => Self::SmoothSquareToDisk,
            1 => Self::RadialDisk,
            other => Self::Unknown(other),
        }
    }
}

/// Paired LR/UD 2D variable clamp (`metadata.clampControl`, `sub_1402c2f90`, `sub_1402ce4b0`).
#[derive(Debug)]
pub struct ClampControlDef {
    /// Human-readable clamp label (e.g. `"頭"`, `"瞳"`, `"身体"`).
    pub label: String,
    /// Horizontal variable name (`var_lr`, e.g. `"head_LR"`).
    pub var_lr: String,
    /// Vertical variable name (`var_ud`, e.g. `"head_UD"`).
    pub var_ud: String,
    /// Minimum coordinate value (typically `-100.0`).
    pub min: f32,
    /// Maximum coordinate value (typically `100.0`).
    pub max: f32,
    /// Clamp algorithm (`SmoothSquareToDisk` or `RadialDisk`).
    pub clamp_type: ClampType,
}

/// Automatic eye-blink timing preset (`metadata.blinkParameter`, `sub_1402c16b0`).
///
/// PSB stores durations in seconds; parser multiplies by `60.0` into 60 Hz frame units to match
/// `sub_1402c16b0`.
#[derive(Debug)]
pub struct BlinkParamDef {
    /// Preset identifier referenced by `eyeControl.parameter` (e.g. `"empty"`, `"標準"`, `"速多"`).
    pub id: String,
    /// Display label.
    pub label: String,
    /// Minimum wait between blinks in 60 Hz frames.
    pub interval_min_frames: f32,
    /// Maximum wait between blinks in 60 Hz frames.
    pub interval_max_frames: f32,
    /// Eye-closing ramp duration in 60 Hz frames.
    pub close_frames: f32,
    /// Eyes-held-closed duration in 60 Hz frames.
    pub hold_frames: f32,
    /// Eye-opening ramp duration in 60 Hz frames.
    pub open_frames: f32,
}

/// Continuous interval / portal transition graph used by `eyeControl` and `eyebrowControl`
/// (`sub_1402c3960`, `sub_1402c4980`, `sub_1402f9440`).
#[derive(Debug, Default)]
pub struct ControlGraphDef {
    /// Continuous numeric segments `[a, b]` along which a variable may slide smoothly.
    pub edges: Vec<[f32; 2]>,
    /// Portal node sets: values in the same group are mutually connected at zero distance.
    pub nodes: Vec<Vec<f32>>,
}

/// Eye openness & automatic blink controller (`metadata.eyeControl`, `sub_1402c3960`,
/// `sub_1402d6ae0`, `sub_1402d6970`).
#[derive(Debug)]
pub struct EyeControlDef {
    /// Primary eye variable (`label`, e.g. `"face_eye_open"`).
    pub label: String,
    /// Left-eye override variable (`varL`, e.g. `"face_eye_open_l"`).
    pub var_l: String,
    /// Right-eye override variable (`varR`, e.g. `"face_eye_open_r"`).
    pub var_r: String,
    /// Blink preset selector variable (`varB`, e.g. `"face_eye_blink"`).
    pub var_b: String,
    /// Neutral open frame (`beginFrame`, typically `0.0`).
    pub begin_frame: f32,
    /// Fully closed blink frame (`endFrame`, typically `10.0`).
    pub end_frame: f32,
    /// Default blink enabled flag (`blinkEnabled`).
    pub blink_enabled: bool,
    /// Default `blinkParameter` preset ID (`parameter`, e.g. `"標準"`).
    pub parameter_id: String,
    /// Fallback minimum blink interval in 60 Hz frames (`blinkIntervalMin`).
    pub blink_interval_min: f32,
    /// Fallback maximum blink interval in 60 Hz frames (`blinkIntervalMax`).
    pub blink_interval_max: f32,
    /// Fallback total blink cycle frame count (`blinkFrameCount`).
    pub blink_frame_count: f32,
    /// Transition graph (`edge` + `node`).
    pub graph: ControlGraphDef,
}

/// Eyebrow / facial sub-part graph controller (`metadata.eyebrowControl`, `sub_1402c4980`,
/// `sub_1402d6460`).
#[derive(Debug)]
pub struct EyebrowControlDef {
    /// Driven variable name (`label`, e.g. `"face_eyebrow"`, `"face_eyebrow_sp"`).
    pub label: String,
    /// Neutral/initial frame (`beginFrame`).
    pub begin_frame: f32,
    /// Transition graph (`edge` + `node`).
    pub graph: ControlGraphDef,
}

/// Mouth shape & lip-sync controller (`metadata.mouthControl`, `sub_1402c65d0`, `sub_1402d7690`).
#[derive(Debug)]
pub struct MouthControlDef {
    /// Mouth shape selector variable (`label`, e.g. `"face_mouth"`).
    pub label: String,
    /// Lip-sync openness variable (`talkLabel`, e.g. `"face_talk"`).
    pub talk_label: String,
    /// Initial mouth shape frame (`beginFrame`).
    pub begin_frame: f32,
}

/// Shared Velvety physics parameters (`metadata.velvetyCommonParams`, `sub_1402e6e30`).
#[derive(Debug)]
pub struct VelvetyCommonParams {
    /// Pixels per meter (`ppm`, typically ~1500 px/m).
    pub ppm: f32,
    /// Maximum physics dependency depth (`velvetyPartsMaxDepth`, default `1`).
    pub max_depth: u32,
    /// Reference layer name for inertial character translation (`velvetyReferenceLayerName`,
    /// defaults to `"move_LR"` in `sub_1402e6e30`).
    pub reference_layer: String,
}

/// Dependency tree node in `metadata.velvetyPartsTree` (`sub_1402f66a0`, `sub_1402f69f0`).
#[derive(Debug)]
pub struct VelvetyPartNode {
    /// Primary layer `uid` owning this Velvety controller.
    pub uid: String,
    /// Human-readable part label.
    pub label: String,
    /// Author-defined evaluation order hint.
    pub index: u32,
    /// Upstream controller UIDs that must evaluate before this node.
    pub src_uids: Vec<String>,
    /// Destination layer UIDs receiving this controller's output 4x4 Bezier FFD patch.
    pub dst_uids: Vec<String>,
}

/// One hair/cloth strand anchor pair inside [`VelvetyStringDef`].
///
/// `Copy` because it is four `f32` normalized patch coordinates.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct VelvetyStringTress {
    /// Top (pinned) normalized X coordinate in `[0, 1]`.
    pub top_x: f32,
    /// Top (pinned) normalized Y coordinate in `[0, 1]`.
    pub top_y: f32,
    /// Bottom (free tip) normalized X coordinate in `[0, 1]`.
    pub bottom_x: f32,
    /// Bottom (free tip) normalized Y coordinate in `[0, 1]`.
    pub bottom_y: f32,
}

/// Strand/hair/cloth chain physics controller (`metadata.velvetyStringControl`, `sub_1402ed670`,
/// `sub_1402f3c60`).
#[derive(Debug)]
pub struct VelvetyStringDef {
    /// Target layer UID.
    pub uid: String,
    /// Pixels per meter.
    pub ppm: f32,
    /// Part physical width in meters (`sizeH`).
    pub size_h: f32,
    /// Part physical height in meters (`sizeV`).
    pub size_v: f32,
    /// Normalized anchor origin X (`originX`).
    pub origin_x: f32,
    /// Normalized anchor origin Y (`originY`).
    pub origin_y: f32,
    /// Gravity acceleration in m/s^2 (`gravity`, default `9.8`).
    pub gravity: f32,
    /// Restoring spring elasticity (`elastic`).
    pub elastic: f32,
    /// Damping near the pinned top (`frictionTop`).
    pub friction_top: f32,
    /// Damping near the free bottom (`frictionBottom`).
    pub friction_bottom: f32,
    /// Straightness restoring bias in `[0, 1]` (`straightness`).
    pub straightness: f32,
    /// Response sensitivity multiplier (`sensitivity`).
    pub sensitivity: f32,
    /// Simulation speed multiplier (`speed`).
    pub speed: f32,
    /// Horizontal inertial coupling scale (`coordScaleH`).
    pub coord_scale_h: f32,
    /// Vertical inertial coupling scale (`coordScaleV`).
    pub coord_scale_v: f32,
    /// Default gravity angle in radians (`defaultRot`).
    pub default_rot: f32,
    /// Whether `defaultRot` defines the local rest direction (`defaultRotAsGravity`).
    pub default_rot_as_gravity: bool,
    /// Whether vertical stretch is locked (`verticalLock`).
    pub vertical_lock: bool,
    /// Segment density per meter (`numPerMeter`).
    pub num_per_meter: f32,
    /// Internal physics sub-step count (`subStep`).
    pub sub_step: u8,
    /// Speed multiplier variable names (`speedVariables`, e.g. `speed_physics`, `speed_string`).
    pub speed_variables: Vec<String>,
    /// Strand definitions along the part (`tresses`).
    pub tresses: Vec<VelvetyStringTress>,
}

/// One soft-body spring bob inside [`VelvetyJellyDef`].
///
/// `Copy` because it is three `f32` scalars.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct VelvetyJellyTress {
    /// Normalized center X in `[0, 1]`.
    pub x: f32,
    /// Normalized center Y in `[0, 1]`.
    pub y: f32,
    /// Influence radius in normalized patch coordinates (`r`).
    pub r: f32,
}

/// Soft-body elastic jiggle controller (`metadata.velvetyJellyControl`, `sub_1402eb260`,
/// `sub_1402f3510`).
#[derive(Debug)]
pub struct VelvetyJellyDef {
    /// Target layer UID.
    pub uid: String,
    /// Pixels per meter.
    pub ppm: f32,
    /// Part physical width in meters (`sizeH`).
    pub size_h: f32,
    /// Part physical height in meters (`sizeV`).
    pub size_v: f32,
    /// Horizontal elasticity (`elasticH`).
    pub elastic_h: f32,
    /// Vertical elasticity (`elasticV`).
    pub elastic_v: f32,
    /// Damping coefficient (`friction`).
    pub friction: f32,
    /// Inertial sensitivity (`sensitivity`).
    pub sensitivity: f32,
    /// Simulation speed (`speed`).
    pub speed: f32,
    /// Deformation stretch factor (`stretchFactor`).
    pub stretch_factor: f32,
    /// Deformation tilt factor (`tiltFactor`).
    pub tilt_factor: f32,
    /// Displacement limit ratio (`limitLengthRatio`).
    pub limit_length_ratio: f32,
    /// Overall blend weight (`weight`).
    pub weight: f32,
    /// Horizontal inertial coupling (`coordScaleH`).
    pub coord_scale_h: f32,
    /// Vertical inertial coupling (`coordScaleV`).
    pub coord_scale_v: f32,
    /// Sub-step count (`subStep`).
    pub sub_step: u8,
    /// Speed multiplier variable names (`speedVariables`).
    pub speed_variables: Vec<String>,
    /// Pinned anchor points (`fixes`).
    pub fixes: Vec<[f32; 2]>,
    /// Soft-body bobs (`tresses`).
    pub tresses: Vec<VelvetyJellyTress>,
}

/// Skirt/cloth radial flare & sway controller (`metadata.velvetyBloomControl`, `sub_1402e7270`,
/// `sub_1402f2cc0`).
#[derive(Debug)]
pub struct VelvetyBloomDef {
    /// Target layer UID.
    pub uid: String,
    /// Pixels per meter.
    pub ppm: f32,
    /// Part physical width in meters (`sizeH`).
    pub size_h: f32,
    /// Part physical height in meters (`sizeV`).
    pub size_v: f32,
    /// Pivot center X in normalized patch space (`centerX`).
    pub center_x: f32,
    /// Pivot center Y in normalized patch space (`centerY`).
    pub center_y: f32,
    /// Restoring elasticity (`elastic`).
    pub elastic: f32,
    /// Damping coefficient (`friction`).
    pub friction: f32,
    /// Maximum displacement ratio (`limitLengthRatio`).
    pub limit_length_ratio: f32,
    /// Pitch deformation weight (`pitchWeight`).
    pub pitch_weight: f32,
    /// Rotation deformation weight (`rotateWeight`).
    pub rotate_weight: f32,
    /// Trapezoidal flare weight (`trapeziumWeight`).
    pub trapezium_weight: f32,
    /// Twist deformation weight (`twistWeight`).
    pub twist_weight: f32,
    /// Simulation speed (`speed`).
    pub speed: f32,
    /// Horizontal inertial coupling (`coordScaleH`).
    pub coord_scale_h: f32,
    /// Vertical inertial coupling (`coordScaleV`).
    pub coord_scale_v: f32,
    /// Sub-step count (`subStep`).
    pub sub_step: u8,
    /// Speed multiplier variable names (`speedVariables`).
    pub speed_variables: Vec<String>,
}

/// Two-endpoint hanging catenary chain controller (`metadata.velvetyCatenaryControl`,
/// `sub_1402e8170`, `sub_1402f30f0`).
#[derive(Debug)]
pub struct VelvetyCatenaryDef {
    /// Target layer UID.
    pub uid: String,
    /// Pixels per meter.
    pub ppm: f32,
    /// Part physical width in meters (`sizeH`).
    pub size_h: f32,
    /// Part physical height in meters (`sizeV`).
    pub size_v: f32,
    /// Gravity acceleration in m/s^2 (`gravity`).
    pub gravity: f32,
    /// Gravity angle in degrees (`gravityDirection`, typically `90.0` = downward).
    pub gravity_direction_deg: f32,
    /// Restoring elasticity (`elastic`).
    pub elastic: f32,
    /// Damping at top/ends (`frictionTop`).
    pub friction_top: f32,
    /// Damping at bottom sag (`frictionBottom`).
    pub friction_bottom: f32,
    /// Chain slack ratio (`lengthRatio`).
    pub length_ratio: f32,
    /// Sag midpoint ratio (`bottomRatio`).
    pub bottom_ratio: f32,
    /// Simulation speed (`speed`).
    pub speed: f32,
    /// Horizontal inertial coupling (`coordScaleH`).
    pub coord_scale_h: f32,
    /// Vertical inertial coupling (`coordScaleV`).
    pub coord_scale_v: f32,
    /// Sub-step count (`subStep`).
    pub sub_step: u8,
    /// Speed multiplier variable names (`speedVariables`).
    pub speed_variables: Vec<String>,
    /// Pinned endpoint positions (`fixes`, typically 2 points).
    pub fixes: Vec<[f32; 2]>,
    /// Rest curve sample points (`points`).
    pub points: Vec<[f32; 2]>,
}

/// Elastic anchor stretch controller (`metadata.velvetyStretchControl`, `sub_1402ecc80`,
/// `sub_1402f3930`).
#[derive(Debug)]
pub struct VelvetyStretchDef {
    /// Target layer UID.
    pub uid: String,
    /// Pixels per meter.
    pub ppm: f32,
    /// Part physical width in meters (`sizeH`).
    pub size_h: f32,
    /// Part physical height in meters (`sizeV`).
    pub size_v: f32,
    /// Origin X in normalized patch space (`originX`).
    pub origin_x: f32,
    /// Origin Y in normalized patch space (`originY`).
    pub origin_y: f32,
    /// Pinned anchor points (`fixes`).
    pub fixes: Vec<[f32; 2]>,
}

/// Slave FFD synchronization controller (`metadata.velvetySynchronizeControl`, `sub_1402ee910`,
/// `sub_1402f4090`, `sub_140319040`).
///
/// Mirrors/scales the 4x4 Bezier FFD patch generated by `source_uid` onto `uid` (commonly used
/// for cast hair shadows and paired ribbons).
#[derive(Debug)]
pub struct VelvetySynchronizeDef {
    /// Target layer UID.
    pub uid: String,
    /// Upstream Velvety layer UID whose FFD patch is copied (`sourceUid`).
    pub source_uid: String,
    /// Overall blend weight toward identity (`weight`).
    pub weight: f32,
    /// Horizontal deformation weight (`weightHorizontal`).
    pub weight_horizontal: f32,
    /// Vertical deformation weight (`weightVertical`).
    pub weight_vertical: f32,
    /// Flip control lattice horizontally (`flipHorizontal`, `sub_140319040`).
    pub flip_horizontal: bool,
    /// Flip control lattice vertically (`flipVertical`, `sub_140319040`).
    pub flip_vertical: bool,
}

/// Phase-2 parsed E-mote 3.03 live-dynamics definitions (timelines, transitions, clamping,
/// expression automata, and Velvety physics controllers).
#[derive(Debug, Default)]
pub struct EmoteDynamics {
    /// 1-to-1 companion metadata for [`EmoteMetadata::timelines`] (loop spans & track ranges).
    pub timeline_spans: Vec<EmoteTimelineSpan>,
    /// Flat pool of all E-mote timeline variable tracks.
    pub timeline_tracks: Vec<EmoteTimelineTrack>,
    /// Flat pool of all E-mote timeline keyframes.
    pub timeline_keyframes: Vec<EmoteTimelineKeyframe>,
    /// Enabled timed-transition variable names (`metadata.transitionControl`).
    pub transitions: Vec<String>,
    /// Enabled 2D LR/UD variable clamps (`metadata.clampControl`).
    pub clamps: Vec<ClampControlDef>,
    /// Immediate/instant variable names (`immediateControl` + `instantVariableList`).
    pub immediate_vars: Vec<String>,
    /// Blink timing presets (`metadata.blinkParameter`, converted to 60 Hz frames).
    pub blink_params: Vec<BlinkParamDef>,
    /// Enabled eye & blink controllers (`metadata.eyeControl`).
    pub eye_controls: Vec<EyeControlDef>,
    /// Enabled eyebrow/part graph controllers (`metadata.eyebrowControl`).
    pub eyebrow_controls: Vec<EyebrowControlDef>,
    /// Enabled mouth & lip-sync controllers (`metadata.mouthControl`).
    pub mouth_controls: Vec<MouthControlDef>,
    /// Stereovision-matched variable names (`metadata.stereovisionControl.variableMatchList`).
    pub stereovision_vars: Vec<String>,
    /// Shared Velvety physics parameters (`metadata.velvetyCommonParams`).
    pub velvety_common: Option<VelvetyCommonParams>,
    /// Velvety dependency tree (`metadata.velvetyPartsTree`).
    pub velvety_parts_tree: Vec<VelvetyPartNode>,
    /// Strand/hair/cloth chain physics controllers (`velvetyStringControl`).
    pub velvety_strings: Vec<VelvetyStringDef>,
    /// Soft-body elastic jiggle controllers (`velvetyJellyControl`).
    pub velvety_jellies: Vec<VelvetyJellyDef>,
    /// Skirt/cloth radial bloom controllers (`velvetyBloomControl`).
    pub velvety_blooms: Vec<VelvetyBloomDef>,
    /// Two-endpoint hanging catenary controllers (`velvetyCatenaryControl`).
    pub velvety_catenaries: Vec<VelvetyCatenaryDef>,
    /// Elastic stretch controllers (`velvetyStretchControl`).
    pub velvety_stretches: Vec<VelvetyStretchDef>,
    /// Synchronized FFD follower controllers (`velvetySynchronizeControl`).
    pub velvety_syncs: Vec<VelvetySynchronizeDef>,
}

/// Normalizes fullwidth ASCII (`U+FF01..=U+FF5E` and `U+3000`) to halfwidth ASCII, matching
/// `sub_1402d32f0` in `sgre_steam.exe` for E-mote timeline name lookups.
pub fn normalize_emote_label(label: &str) -> String {
    let mut out = String::with_capacity(label.len());
    for ch in label.chars() {
        let code = ch as u32;
        if (0xFF01..=0xFF5E).contains(&code) {
            if let Some(hw) = char::from_u32(code - 0xFEE0) {
                out.push(hw);
                continue;
            }
        } else if code == 0x3000 {
            out.push(' ');
            continue;
        }
        out.push(ch);
    }
    out
}

/// Parsed E-mote 3.03 rig metadata (`root.metadata`, verified in `sub_1402c7c80`).
#[derive(Debug)]
pub struct EmoteMetadata {
    /// Metadata schema version (`metadata.version`, typically `1.0`).
    pub version: f32,
    /// Format identifier (`metadata.format`, typically `"emote"`).
    pub format: String,
    /// Root rig character/object name (`metadata.base.chara`, e.g. `"all_parts"`).
    pub base_chara: String,
    /// Root rig motion name (`metadata.base.motion`, e.g. `"タイムライン構造"`).
    pub base_motion: String,
    /// Default rig scale (`metadata.scale`, typically `1.0`).
    pub scale: f32,
    /// Default horizontal mirror flag (`metadata.mirror`).
    pub mirror: bool,
    /// Declared E-mote pose/expression variables (`metadata.variableList`).
    pub variables: Vec<EmoteVariableDef>,
    /// Declared E-mote expression/action timelines (`metadata.timelineControl`).
    pub timelines: Vec<EmoteTimelineDef>,
    /// Active selector controllers (`metadata.selectorControl` + `metadata.customSelectorList`,
    /// verified in `sub_1402c82e0` and `sub_1402bc5a0`).
    pub selectors: Vec<EmoteSelectorControl>,
    /// Number of `blinkParameter` entries (automatic eye-blink controller metadata).
    pub blink_param_count: u16,
    /// Number of `mouthControl` entries (lip-sync controller metadata).
    pub mouth_control_count: u16,
    /// Number of `eyeControl` entries.
    pub eye_control_count: u16,
    /// Number of `eyebrowControl` entries.
    pub eyebrow_control_count: u16,
    /// Number of `hairControl` entries.
    pub hair_control_count: u16,
    /// Number of `bustControl` entries.
    pub bust_control_count: u16,
    /// Number of `partsControl` entries.
    pub parts_control_count: u16,
    /// Phase-2 Velvety physics modules declared on this rig.
    pub velvety: VelvetyInventory,
    /// Full Phase-2 live dynamics (timelines, transitions, clamping, automata, Velvety physics).
    pub dynamics: EmoteDynamics,
}

/// Complete, parsed, GPU-independent M2LIB PSB v4 motion document.
///
/// Owns all parsed structural data in flat contiguous pools so [`crate::MotionPlayer`] instances
/// can borrow `&MotionData` with zero cloning and zero per-frame allocations. Texture payloads
/// (`BC7`/`L8`/`A8`) are never decoded or copied here; use [`Self::atlases`] alongside `m2-media`
/// to upload textures on demand.
#[derive(Debug)]
pub struct MotionData {
    /// Document label (`root.label`).
    pub label: String,
    /// PSB format specification string (`root.spec`, e.g. `"win"`).
    pub spec: String,
    /// Motion format version (`root.version`, e.g. `3.03`).
    pub version: f32,
    /// Standard 2D motion vs E-mote 3.03 character rig.
    pub kind: MotionKind,
    /// Logical screen size and origin.
    pub screen_size: ScreenSize,
    /// Optional E-mote 3.03 rig metadata (`Some` iff `kind == MotionKind::Emote`).
    pub emote: Option<EmoteMetadata>,
    /// Lightweight texture atlas descriptors (no pixel bytes decoded or copied).
    pub atlases: Vec<AtlasRef>,
    /// Flat pool of all sprite/part icons across all atlases.
    pub icons: Vec<IconDef>,
    /// Flat pool of normalized 2D mesh vertices parsed from `extra_chunks` (`vertices`).
    pub mesh_vertices: Vec<[f32; 2]>,
    /// Flat pool of pre-expanded triangle-list mesh indices parsed from `extra_chunks` (`tristrip`).
    pub mesh_indices: Vec<u32>,
    /// Flat pool of cubic spline knots for all easing curves.
    pub spline_knots: Vec<SplineKnot>,
    /// Flat pool of spline segments for all easing curves.
    pub spline_segments: Vec<SplineSegment>,
    /// Indexed easing curves matching `root.easing[idx]`.
    pub easing_curves: Vec<EasingCurve>,
    /// Flat pool of 4x4 bicubic Bezier FFD control grids (`16` 2D control points each).
    pub bezier_patches: Vec<[[f32; 2]; 16]>,
    /// Flat pool of curved 2D translation paths (`content.cp`).
    pub coord_paths: Vec<CoordPath>,
    /// All character/object definitions (`root.object`).
    pub charas: Vec<CharaDef>,
    /// Flat pool of all motions across all characters.
    pub motions: Vec<MotionDef>,
    /// Flat pool of all layers across all motions (in pre-order traversal).
    pub layers: Vec<LayerDef>,
    /// Flat pool of all keyframes across all layers.
    pub keyframes: Vec<Keyframe>,
    /// Flat pool of all motion parameters (`motion.parameter`).
    pub parameters: Vec<ParameterDef>,
    /// Flat pool of all motion variable tracks (`motion.variable`).
    pub variable_tracks: Vec<VariableTrack>,
    /// Flat pool of all variable track keyframes.
    pub variable_keyframes: Vec<VariableKeyframe>,
    /// Flat pool of all dynamic layer-priority keyframes (`motion.priority`, `0x14051cfb0`).
    pub priority_keyframes: Vec<PriorityKeyframe>,
    /// Flat pool of layer index permutations referenced by [`Self::priority_keyframes`].
    pub priority_indices: Vec<u32>,
    // Lookup map built once at load time for O(1) `find_chara(name)` without linear scans.
    pub(crate) chara_index: HashMap<String, u32>,
}

impl MotionData {
    /// Returns the character/object index for `name`, if present.
    #[inline]
    pub fn find_chara(&self, name: &str) -> Option<u32> {
        self.chara_index.get(name).copied()
    }

    /// Returns the global motion index in [`Self::motions`] for `(chara_idx, motion_name)`.
    pub fn find_motion(&self, chara_idx: u32, motion_name: &str) -> Option<u32> {
        let chara = self.charas.get(chara_idx as usize)?;
        let range = chara.motions.as_range();
        for (offset, motion) in self.motions[range.clone()].iter().enumerate() {
            if motion.name == motion_name {
                return Some(chara.motions.start + offset as u32);
            }
        }
        None
    }

    /// Returns the slice of motions belonging to `chara_idx`.
    #[inline]
    pub fn chara_motions(&self, chara_idx: u32) -> &[MotionDef] {
        self.charas
            .get(chara_idx as usize)
            .map(|c| &self.motions[c.motions.as_range()])
            .unwrap_or(&[])
    }

    /// Returns the slice of layers belonging to `motion_idx`.
    #[inline]
    pub fn motion_layers(&self, motion_idx: u32) -> &[LayerDef] {
        self.motions
            .get(motion_idx as usize)
            .map(|m| &self.layers[m.layers.as_range()])
            .unwrap_or(&[])
    }

    /// Returns the slice of parameters belonging to `motion_idx`.
    #[inline]
    pub fn motion_parameters(&self, motion_idx: u32) -> &[ParameterDef] {
        self.motions
            .get(motion_idx as usize)
            .map(|m| &self.parameters[m.parameters.as_range()])
            .unwrap_or(&[])
    }

    /// Returns the slice of keyframes belonging to `layer`.
    #[inline]
    pub fn layer_keyframes(&self, layer: &LayerDef) -> &[Keyframe] {
        &self.keyframes[layer.keyframes.as_range()]
    }

    /// Returns the active front-to-back layer index permutation for `motion_idx` at `time`
    /// (`motion.priority`, `sgre_steam.exe` `0x14050b910`), or `None` to use `[0..layers.len]`.
    #[inline]
    pub fn motion_priority_order(&self, motion_idx: u32, time: f32) -> Option<&[u32]> {
        let mdef = self.motions.get(motion_idx as usize)?;
        let kfs = &self.priority_keyframes[mdef.priority.as_range()];
        if kfs.is_empty() {
            return None;
        }
        // Pick the latest keyframe with `kf.time <= time` (`sub_14050b910`).
        let mut chosen = kfs[0];
        for &kf in kfs {
            if kf.time <= time {
                chosen = kf;
            } else {
                break;
            }
        }
        let slice = &self.priority_indices[chosen.order.as_range()];
        if slice.is_empty() { None } else { Some(slice) }
    }

    /// Evaluates easing curve `curve_idx` at `t in [0.0, 1.0]` using M2LIB's exact natural cubic
    /// spline formula (`sub_14051db70`).
    ///
    /// Returns `t` unchanged if `curve_idx == u32::MAX` or out of bounds.
    #[inline]
    pub fn evaluate_easing(&self, curve_idx: u32, t: f32) -> f32 {
        if curve_idx == u32::MAX {
            return t;
        }
        let Some(curve) = self.easing_curves.get(curve_idx as usize) else {
            return t;
        };
        let segments = &self.spline_segments[curve.segments.as_range()];
        if segments.is_empty() {
            return t;
        }
        let tc = t.clamp(0.0, 1.0);
        // Pick segment containing `tc`.
        let mut seg = segments[segments.len() - 1];
        for &candidate in segments {
            let knots = &self.spline_knots[candidate.knots.as_range()];
            if let Some(last) = knots.last()
                && tc <= last.x
            {
                seg = candidate;
                break;
            }
        }
        let knots = &self.spline_knots[seg.knots.as_range()];
        if knots.len() < 2 {
            return knots.first().map_or(tc, |k| k.y);
        }
        // Locate knot interval `knots[i].x <= tc <= knots[i+1].x`.
        let mut idx = knots.len() - 2;
        for i in 0..(knots.len() - 1) {
            if tc <= knots[i + 1].x {
                idx = i;
                break;
            }
        }
        let k0 = knots[idx];
        let k1 = knots[idx + 1];
        let h = k1.x - k0.x;
        if h.abs() <= f32::EPSILON {
            return k0.y;
        }
        let b = (tc - k0.x) / h;
        let a = 1.0 - b;
        // Exact natural cubic spline formula from `sub_14051db70` (`*(float*)0x1405e0190 == 6.0`).
        a * k0.y + b * k1.y + ((a * a * a - a) * k0.p + (b * b * b - b) * k1.p) * (h * h) / 6.0
    }
}
