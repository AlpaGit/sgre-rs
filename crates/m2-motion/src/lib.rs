//! Portable, GPU-independent M2LIB `MMotion` 2D and E-mote 3.03 runtime.
//!
//! 100% pure Rust (PC desktop, `wasm32-unknown-unknown`, `aarch64-linux-android`, zero `wgpu` or
//! C dependencies):
//! - [`model`] & [`parse`]: Flat, cache-friendly PSB v4 `motion` parser covering both standard
//!   UI/BG/CG animations ([`MotionKind::Standard`]) and E-mote 3.03 character rigs
//!   ([`MotionKind::Emote`]), including `extra_chunks` pre-triangulated 2D meshes (`vertices`,
//!   `tristrip`, `meshMatrix`) and full Phase-2 E-mote dynamics metadata without decoding any
//!   `BC7`/`L8`/`A8` texture bytes.
//! - [`emote`]: E-mote 3.03 live dynamics engine (main + differential timeline mixing, timed
//!   variable transitions, 2D LR/UD clamping, deterministic PCG32 automatic blink, eye/eyebrow
//!   graph controllers, and audio RMS lip-sync).
//! - [`velvety`]: E-mote 3.03 Velvety physics solvers (`String`, `Jelly`, `Bloom`, `Catenary`,
//!   `Stretch`, `Synchronize`) and 128-slot traveling wind simulation outputting 4x4 Bezier FFD
//!   deformations.
//! - [`player`]: [`MotionPlayer`] timeline evaluator with 60 Hz clock, nested child motions,
//!   natural cubic spline easing curves, 4x4 bicubic Bezier FFD mesh deformation, variable-driven
//!   `parameterize` timelines (E-mote poses/expressions), [`MotionLayerSetter`] /
//!   [`MotionLayerGetter`], and UI hit-test marker/bounds queries.
//! - [`draw`]: Reusable [`DrawList`] emitting Z-ordered quads and meshes into flat contiguous
//!   vertex/index buffers with zero per-frame allocations in steady state.

pub mod draw;
pub mod emote;
pub mod error;
pub mod model;
pub mod parse;
pub mod player;
pub mod velvety;

pub use draw::{BlendMode, DrawCommand, DrawList, DrawPrimitive, MaskOp, Rect2D, Vertex2D};
pub use emote::{TimelinePlayFlags, apply_clamp_2d, evaluate_emote_easing};
pub use error::{Error, Result};
pub use model::{
    AtlasRef, BlinkParamDef, CharaDef, ClampControlDef, ClampType, ControlGraphDef, CoordPath,
    EasingCurve, EmoteDynamics, EmoteMetadata, EmoteSelectorControl, EmoteSelectorOption,
    EmoteSelectorRange, EmoteTimelineDef, EmoteTimelineKeyframe, EmoteTimelineSpan,
    EmoteTimelineTrack, EmoteVariableDef, EmoteVariablePreset, EyeControlDef, EyebrowControlDef,
    IconDef, IconMesh, Keyframe, KeyframeCurves, KeyframeKind, LayerDef, LayerType, MotionData,
    MotionDef, MotionKind, MouthControlDef, NestedMotionCtrl, NestedMotionRef, ParameterDef,
    RangeU32, ScreenSize, ShapeType, SplineKnot, SplineSegment, StencilType, StencilWipe,
    TransformOp, VariableKeyframe, VariableTrack, VelvetyBloomDef, VelvetyCatenaryDef,
    VelvetyCommonParams, VelvetyInventory, VelvetyJellyDef, VelvetyJellyTress, VelvetyPartNode,
    VelvetyStretchDef, VelvetyStringDef, VelvetyStringTress, VelvetySynchronizeDef, inherit_mask,
    normalize_emote_label,
};
pub use player::{
    ChildMotionOverride, MotionLayerGetter, MotionLayerSetter, MotionPlayer, PlayFlags,
};
