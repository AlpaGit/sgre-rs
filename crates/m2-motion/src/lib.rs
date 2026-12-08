//! Portable, GPU-independent M2LIB `MMotion` 2D and E-mote 3.03 runtime.
//!
//! 100% pure Rust (PC desktop, `wasm32-unknown-unknown`, `aarch64-linux-android`, zero `wgpu` or
//! C dependencies):
//! - [`model`] & [`parse`]: Flat, cache-friendly PSB v4 `motion` parser covering both standard
//!   UI/BG/CG animations ([`MotionKind::Standard`]) and E-mote 3.03 character rigs
//!   ([`MotionKind::Emote`]), including `extra_chunks` pre-triangulated 2D meshes (`vertices`,
//!   `tristrip`, `meshMatrix`) without decoding any `BC7`/`L8`/`A8` texture bytes.
//! - [`player`]: [`MotionPlayer`] timeline evaluator with 60 Hz clock, nested child motions,
//!   natural cubic spline easing curves, 4x4 bicubic Bezier FFD mesh deformation, variable-driven
//!   `parameterize` timelines (E-mote poses/expressions), [`MotionLayerSetter`] /
//!   [`MotionLayerGetter`], and UI hit-test marker/bounds queries.
//! - [`draw`]: Reusable [`DrawList`] emitting Z-ordered quads and meshes into flat contiguous
//!   vertex/index buffers with zero per-frame allocations in steady state.

pub mod draw;
pub mod error;
pub mod model;
pub mod parse;
pub mod player;

pub use draw::{BlendMode, DrawCommand, DrawList, DrawPrimitive, MaskOp, Rect2D, Vertex2D};
pub use error::{Error, Result};
pub use model::{
    AtlasRef, CharaDef, CoordPath, EasingCurve, EmoteMetadata, EmoteSelectorControl,
    EmoteSelectorOption, EmoteSelectorRange, EmoteTimelineDef, EmoteVariableDef,
    EmoteVariablePreset, IconDef, IconMesh, Keyframe, KeyframeCurves, KeyframeKind, LayerDef,
    LayerType, MotionData, MotionDef, MotionKind, NestedMotionCtrl, NestedMotionRef, ParameterDef,
    RangeU32, ScreenSize, ShapeType, SplineKnot, SplineSegment, StencilType, TransformOp,
    VariableKeyframe, VariableTrack, VelvetyInventory, inherit_mask,
};
pub use player::{MotionLayerGetter, MotionLayerSetter, MotionPlayer, PlayFlags};
