//! Headless M2LIB scene graph, audio/video/text trackers, tween engine, font metrics,
//! motion evaluation bridge, and input state.
//!
//! All native M2LIB visual, motion, E-mote, text, sound, and movie classes mutate this shared
//! [`SceneGraph`], exposing a complete, GPU-independent [`SceneSnapshot`] and direct `m2-motion`
//! [`m2_motion::DrawList`] evaluation for `wgpu` rendering frontends (`m2-render`, `sgre-app`)
//! and real audio mixers (`m2-audio`).

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use m2_motion::{ChildMotionOverride, DrawList, MotionData};

use crate::font_metrics::{FontRegistry, TextAlign, TextRun};
use crate::motion_runtime::{
    MotionDataCache, MotionLayerOverride, evaluate_emote_draw_list, evaluate_motion_draw_list,
};
use crate::tween::{TweenManager, TweenTarget, TweenValue, apply_tween_value};

/// Verified M2LIB `Input` / `KEY` bitmask constants (`sgre_steam.exe` `0x140240be0`).
pub mod key {
    pub const A: u32 = 0x0000_0001;
    pub const B: u32 = 0x0000_0002;
    pub const SELECT: u32 = 0x0000_0004;
    pub const START: u32 = 0x0000_0008;
    pub const RIGHT: u32 = 0x0000_0010;
    pub const LEFT: u32 = 0x0000_0020;
    pub const UP: u32 = 0x0000_0040;
    pub const DOWN: u32 = 0x0000_0080;
    pub const R: u32 = 0x0000_0100;
    pub const L: u32 = 0x0000_0200;
    pub const X: u32 = 0x0000_0400;
    pub const Y: u32 = 0x0000_0800;
    pub const TOUCH: u32 = 0x0000_1000;
    pub const HOME: u32 = 0x0000_2000;
    pub const C: u32 = 0x0000_4000;
    pub const Z: u32 = 0x0000_8000;
    pub const L2: u32 = 0x0001_0000;
    pub const R2: u32 = 0x0002_0000;
    pub const L3: u32 = 0x0004_0000;
    pub const R3: u32 = 0x0008_0000;
    pub const BACK: u32 = 0x0010_0000;
    pub const R_RIGHT: u32 = 0x0020_0000;
    pub const R_LEFT: u32 = 0x0040_0000;
    pub const R_UP: u32 = 0x0080_0000;
    pub const R_DOWN: u32 = 0x0100_0000;
    pub const DIRECTION: u32 = 0x0000_00F0;
    pub const R_DIRECTION: u32 = 0x01E0_0000;
    pub const BUTTON: u32 = 0x1E1F_FF0F;
    pub const ALL: u32 = 0x1FFF_FFFF;
}

/// Per-frame user input injected into [`crate::Host::step`].
///
/// `Copy` because all fields are compact input scalars.
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameInput {
    /// Held digital key bitmask using [`key`] constants.
    pub keys: u32,
    /// Left analog stick X in `-1.0..=1.0`.
    pub stick_x: f32,
    /// Left analog stick Y in `-1.0..=1.0`.
    pub stick_y: f32,
    /// Right analog stick X in `-1.0..=1.0`.
    pub rstick_x: f32,
    /// Right analog stick Y in `-1.0..=1.0`.
    pub rstick_y: f32,
    /// Mouse X coordinate in screen pixels.
    pub mouse_x: f32,
    /// Mouse Y coordinate in screen pixels.
    pub mouse_y: f32,
    /// Mouse buttons bitmask (bit 0 = left, bit 1 = right, bit 2 = middle).
    pub mouse_buttons: u32,
    /// Mouse wheel delta for this frame.
    pub mouse_wheel: f32,
    /// Optional touch point `(x, y)` in screen pixels.
    pub touch: Option<(f32, f32)>,
}

/// Stateful edge-detecting input tracker updated once per frame.
#[derive(Debug, Clone, Default)]
pub struct InputRuntime {
    pub cur: FrameInput,
    pub prev_keys: u32,
    pub prev_mouse_buttons: u32,
    pub prev_mouse_x: f32,
    pub prev_mouse_y: f32,
    pub connected: bool,
    pub controller_type: i32,
    pub transfer_analog_to_digital: bool,
    pub transfer_right_analog_to_digital: bool,
    pub analog_press_sensitivity: f32,
    pub analog_dead_zone: f32,
    pub touch_enabled: bool,
}

impl InputRuntime {
    pub fn new() -> Self {
        Self {
            connected: true,
            controller_type: 0, // XBOX
            analog_press_sensitivity: 0.5,
            analog_dead_zone: 0.2,
            touch_enabled: true,
            ..Self::default()
        }
    }

    /// Advances input state with a new frame snapshot, updating rising/falling edges.
    pub fn update(&mut self, next: FrameInput) {
        self.prev_keys = self.cur.keys;
        self.prev_mouse_buttons = self.cur.mouse_buttons;
        self.prev_mouse_x = self.cur.mouse_x;
        self.prev_mouse_y = self.cur.mouse_y;
        self.cur = next;
    }

    #[inline]
    pub fn keys_held(&self) -> u32 {
        self.cur.keys
    }

    #[inline]
    pub fn keys_pressed(&self) -> u32 {
        self.cur.keys & !self.prev_keys
    }

    #[inline]
    pub fn keys_released(&self) -> u32 {
        !self.cur.keys & self.prev_keys
    }

    #[inline]
    pub fn mouse_pressed(&self) -> u32 {
        self.cur.mouse_buttons & !self.prev_mouse_buttons
    }

    #[inline]
    pub fn mouse_released(&self) -> u32 {
        !self.cur.mouse_buttons & self.prev_mouse_buttons
    }
}

/// Kind of visual node recorded in the headless [`SceneGraph`].
///
/// `Copy` because it is a compact fieldless enum.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum LayerKind {
    Screen,
    Layer,
    AffineLayer,
    LayerView,
    LayerFolder,
    LayerProxy,
    Picture,
    LayerPicture,
    LayerRaster,
    RawTex,
    LayerRawTex,
    FillRect,
    Captured,
    LayerCaptured,
    DrawObject,
}

/// A visual layer/drawable node tracked in the [`SceneGraph`] with full M2LIB transform,
/// hierarchy, clip, and blend state for `m2-render`.
///
/// `Clone` because [`SceneSnapshot`] captures immutable per-frame snapshots of all layers.
#[derive(Debug, Clone)]
pub struct LayerNode {
    pub id: u64,
    pub kind: LayerKind,
    pub owner_id: Option<u64>,
    pub priority: i32,
    pub visible: bool,
    pub x: f32,
    pub y: f32,
    pub origin_x: f32,
    pub origin_y: f32,
    pub offset_x: f32,
    pub offset_y: f32,
    /// `AffineLayer` Z depth (`setZpos` / `setDepth` @ `0x14005d9f0`), `offsetz`, `originz`, and
    /// linked parent layer (`setLink`) used for Z-order sorting (`sub_14005a3e0`).
    pub z_pos: f32,
    pub offset_z: f32,
    pub origin_z: f32,
    pub link_layer_id: Option<u64>,
    pub width: f32,
    pub height: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub angle_deg: f32,
    pub opacity: f32,
    pub color: u32,
    pub blend_mode: i32,
    pub smoothing: bool,
    /// Optional local scissor clip rect `[left, top, width, height]` (`setClip`).
    pub clip_rect: Option<[f32; 4]>,
    /// Optional base scissor clip rect `[left, top, width, height]` (`setBaseClip`).
    pub base_clip_rect: Option<[f32; 4]>,
    /// Optional source sub-rectangle `[left, top, width, height]` (`assignImageRange`).
    pub src_rect: Option<[f32; 4]>,
    /// Solid fill color (`0xRR_GG_BB_AA` per `MFillRect::slot_4` @ `0x14004e3b0`) for `FillRect`
    /// or screen background color.
    pub fill_color: Option<u32>,
    /// VFS path to the backing image/texture resource (if any).
    pub resource_path: Option<String>,
    /// Optional [`MovieNode::id`] bound to this `RawTex`/`LayerRawTex` via
    /// `MovieDecoder::drawTo` (`sgre_steam.exe` `0x14008a610`).
    pub movie_id: Option<u64>,
}

/// Metadata extracted from a real M2LIB `motion/*.psb` PSB file.
#[derive(Debug, Clone, Default)]
pub struct MotionResourceMeta {
    pub path: String,
    pub chara_names: Vec<String>,
    /// Maps `chara_name` to `(motion_name -> clip metadata)`.
    pub chara_motions: BTreeMap<String, BTreeMap<String, MotionClipMeta>>,
    pub screen_width: u32,
    pub screen_height: u32,
}

/// Per-layer metadata extracted from a motion PSB (`label`, `type`, `shape`, initial rect).
///
/// `Copy` because all fields are compact primitives.
#[derive(Debug, Clone, Copy)]
pub struct MotionLayerMeta {
    /// M2LIB `MOTION.LAYER_TYPE_*` (`0` = OBJ, `1` = SHAPE, `2` = LAYOUT, `3` = MOTION, ...).
    pub layer_type: i32,
    /// M2LIB `MOTION.SHAPE_TYPE_*` (`0` = POINT, `1` = CIRCLE, `2` = RECT, `3` = QUAD).
    pub shape_type: i32,
    pub left: f32,
    pub top: f32,
    pub width: f32,
    pub height: f32,
}

impl Default for MotionLayerMeta {
    fn default() -> Self {
        Self {
            layer_type: 0,
            shape_type: 2,
            left: 0.0,
            top: 0.0,
            width: 1280.0,
            height: 240.0,
        }
    }
}

/// Per-clip timing & layer metadata extracted from a motion PSB.
#[derive(Debug, Clone, Default)]
pub struct MotionClipMeta {
    pub last_time: f32,
    pub loop_time: f32,
    pub layer_names: Vec<String>,
    pub layers: BTreeMap<String, MotionLayerMeta>,
}

/// Live state of an M2LIB `Motion` instance, linked to its owning layer, resolved VFS
/// `resource_path`, cached `Arc<m2_motion::MotionData>`, and per-layer overrides.
///
/// `Clone` because [`SceneSnapshot`] snapshots active motions (`data` is `Arc`-cloned with zero
/// payload copy).
#[derive(Debug, Clone)]
pub struct MotionNode {
    pub id: u64,
    pub owner_id: Option<u64>,
    pub layer_id: Option<u64>,
    pub resource_path: String,
    /// Shared parsed [`MotionData`] from [`MotionDataCache`] (zero copy across clones).
    pub data: Option<Arc<MotionData>>,
    pub chara: String,
    pub motion: String,
    pub visible: bool,
    pub playing: bool,
    pub paused: bool,
    pub tick_count: f32,
    pub speed: f32,
    pub last_time: f32,
    pub loop_time: f32,
    pub priority: i32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub zoom_x: f32,
    pub zoom_y: f32,
    pub flip_x: bool,
    pub flip_y: bool,
    pub slant_x: f32,
    pub slant_y: f32,
    pub angle_deg: f32,
    pub opacity: f32,
    pub color_filter: u32,
    pub color_weight: f32,
    pub emissive_color: u32,
    pub variables: BTreeMap<String, f32>,
    pub layer_names: Vec<String>,
    /// Per-layer overrides applied by Squirrel `MotionLayerSetter` handles.
    pub layer_overrides: BTreeMap<String, MotionLayerOverride>,
    /// Live state of nested child proxy motions obtained via `MotionLayerGetter::getMotion()`,
    /// keyed by the parent layer label (`"newgame"`, `"continue"`, etc.) so `m2-motion` evaluates
    /// live child variables, clip overrides, and visibility with zero allocations.
    pub child_overrides: BTreeMap<String, ChildMotionOverride>,
    /// When this node is a nested child proxy returned by `MotionLayerGetter::getMotion()`,
    /// holds the owning parent [`MotionNode::id`] so renderers avoid drawing it a second time at
    /// root `(0, 0)`.
    pub parent_motion_id: Option<u64>,
    /// Layer name inside `parent_motion_id` when this node is a nested child proxy.
    pub parent_layer_name: Option<String>,
    /// True once script explicitly called `setChara` / `play` / `setMotion` on this child proxy.
    pub child_clip_overridden: bool,
    /// True once script explicitly called `play` / `setTickCount` / `progress` on this child proxy.
    pub child_time_overridden: bool,
    /// Monotonic revision bumped whenever transform/time/variables/overrides mutate.
    pub eval_rev: u64,
}

impl MotionNode {
    /// Evaluates this motion node into `draw_list` at local origin `(0, 0)`.
    ///
    /// Use [`Self::evaluate_draw_list_with_offset`] or [`SceneGraph::evaluate_motion_draw_list`]
    /// to include the parent layer's world offset.
    pub fn evaluate_draw_list(&self, draw_list: &mut DrawList) -> bool {
        evaluate_motion_draw_list(self, [0.0, 0.0], draw_list)
    }

    /// Evaluates this motion node into `draw_list` with an explicit parent world offset.
    pub fn evaluate_draw_list_with_offset(
        &self,
        parent_offset: [f32; 2],
        draw_list: &mut DrawList,
    ) -> bool {
        evaluate_motion_draw_list(self, parent_offset, draw_list)
    }
}

/// Live state of an E-mote (`Emote`) rig instance, linked to its owning layer and parsed
/// `Arc<m2_motion::MotionData>`.
///
/// `Clone` because [`SceneSnapshot`] snapshots active E-mote characters (`data` is `Arc`-cloned).
#[derive(Debug, Clone)]
pub struct EmoteNode {
    pub id: u64,
    pub owner_id: Option<u64>,
    pub layer_id: Option<u64>,
    pub priority: i32,
    pub resource_path: String,
    /// Shared parsed E-mote [`MotionData`] from [`MotionDataCache`].
    pub data: Option<Arc<MotionData>>,
    pub visible: bool,
    pub playing: bool,
    pub paused: bool,
    pub tick_count: f32,
    pub x: f32,
    pub y: f32,
    pub offset_x: f32,
    pub offset_y: f32,
    pub scale: f32,
    pub rot: f32,
    pub speed: f32,
    pub opacity: f32,
    pub color: u32,
    pub mirror: bool,
    /// Live lip-sync RMS level in `0.0..=1.0` injected via [`crate::Host::set_lip_sync_level`].
    pub lip_sync_level: f32,
    pub active_timelines: Vec<String>,
    pub main_timelines: Vec<String>,
    pub diff_timelines: Vec<String>,
    pub variables: BTreeMap<String, f32>,
}

impl EmoteNode {
    /// Evaluates this E-mote rig into `draw_list` at local origin `(0, 0)`.
    pub fn evaluate_draw_list(&self, draw_list: &mut DrawList) -> bool {
        evaluate_emote_draw_list(self, [0.0, 0.0], draw_list)
    }

    /// Evaluates this E-mote rig into `draw_list` with an explicit parent world offset.
    pub fn evaluate_draw_list_with_offset(
        &self,
        parent_offset: [f32; 2],
        draw_list: &mut DrawList,
    ) -> bool {
        evaluate_emote_draw_list(self, parent_offset, draw_list)
    }
}

/// Live state of a `Console`, `TextRender`, or `Indicator` text node with complete styling,
/// font metrics, laid-out runs/rubies, and typewriter reveal counts for `m2-render`.
///
/// `Clone` because [`SceneSnapshot`] captures immutable per-frame snapshots of all text boxes.
#[derive(Debug, Clone)]
pub struct TextNode {
    pub id: u64,
    pub kind: &'static str,
    pub owner_id: Option<u64>,
    pub layer_id: Option<u64>,
    pub priority: i32,
    pub visible: bool,
    pub x: f32,
    pub y: f32,
    pub offset_x: f32,
    pub offset_y: f32,
    pub width: f32,
    pub height: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub rot: f32,
    pub opacity: f32,
    pub font_name: String,
    pub font_size: f32,
    pub color: u32,
    pub edge_color: u32,
    pub edge_width: f32,
    pub shadow_color: u32,
    pub shadow_offset: [f32; 2],
    pub line_height: f32,
    pub letter_spacing: f32,
    pub align: TextAlign,
    pub vertical: bool,
    pub clip_rect: Option<[f32; 4]>,
    pub text: String,
    pub runs: Vec<TextRun>,
    pub total_chars: usize,
    pub visible_chars: usize,
    pub char_speed: f32,
    pub time_scale: f32,
    pub cursor_x: f32,
    pub cursor_y: f32,
    pub rendered_width: f32,
    pub rendered_height: f32,
    pub rendered_lines: u32,
    pub running: bool,
}

impl TextNode {
    /// Creates a new [`TextNode`] with sensible M2LIB defaults.
    pub fn new(id: u64, kind: &'static str, owner_id: Option<u64>) -> Self {
        Self {
            id,
            kind,
            owner_id,
            layer_id: owner_id,
            priority: 0,
            visible: true,
            x: 0.0,
            y: 0.0,
            offset_x: 0.0,
            offset_y: 0.0,
            width: 1280.0,
            height: 240.0,
            scale_x: 1.0,
            scale_y: 1.0,
            rot: 0.0,
            opacity: 1.0,
            font_name: String::from("font/textfont24.psb"),
            font_size: 28.0,
            color: 0xFFFF_FFFF,
            edge_color: 0xFF00_0000,
            edge_width: 0.0,
            shadow_color: 0x8000_0000,
            shadow_offset: [2.0, 2.0],
            line_height: 36.0,
            letter_spacing: 0.0,
            align: TextAlign::Left,
            vertical: false,
            clip_rect: None,
            text: String::new(),
            runs: Vec::new(),
            total_chars: 0,
            visible_chars: 0,
            char_speed: 1.0,
            time_scale: 1.0,
            cursor_x: 0.0,
            cursor_y: 0.0,
            rendered_width: 0.0,
            rendered_height: 0.0,
            rendered_lines: 1,
            running: false,
        }
    }
}

/// Active voice/BGM/SE playback state recorded by `Sound`.
#[derive(Debug, Clone)]
pub struct SoundVoice {
    pub handle: i32,
    pub archive: String,
    pub label: String,
    pub group: i32,
    pub volume: f32,
    pub pitch: f32,
    pub pan: f32,
    pub playing: bool,
    pub paused: bool,
    pub looping: bool,
    /// Real-time audio RMS level in `0.0..=1.0` fed back by `m2-audio` via
    /// [`crate::Host::set_voice_level`].
    pub level: f32,
}

/// Audio command emitted by M2LIB `Sound` calls for consumption by `m2-audio` via
/// [`crate::Host::drain_sound_commands`].
#[derive(Debug, Clone)]
pub struct SoundCommand {
    pub kind: &'static str,
    pub handle: i32,
    pub group: i32,
    pub archive: String,
    pub label: String,
    pub volume: f32,
    pub pitch: f32,
    pub pan: f32,
    pub fade_ms: f32,
    pub looping: bool,
}

/// Aggregated audio state recorded by `Sound`.
#[derive(Debug, Clone)]
pub struct SoundState {
    pub next_handle: i32,
    pub master_volume: f32,
    pub muted: bool,
    pub last_voice_level: f32,
    pub loaded_archives: BTreeMap<String, bool>,
    pub group_volumes: BTreeMap<i32, f32>,
    pub archive_volumes: BTreeMap<String, f32>,
    pub voices: BTreeMap<i32, SoundVoice>,
    pub command_log: Vec<SoundCommand>,
}

impl Default for SoundState {
    fn default() -> Self {
        Self {
            next_handle: 1,
            master_volume: 1.0,
            muted: false,
            last_voice_level: 0.0,
            loaded_archives: BTreeMap::new(),
            group_volumes: BTreeMap::new(),
            archive_volumes: BTreeMap::new(),
            voices: BTreeMap::new(),
            command_log: Vec::new(),
        }
    }
}

/// Live state of a `MovieDecoder` / `Movie` / `DrawMovie` / `LayerMovie` instance.
#[derive(Debug, Clone)]
pub struct MovieNode {
    pub id: u64,
    pub owner_id: Option<u64>,
    pub layer_id: Option<u64>,
    pub priority: i32,
    pub resource_path: String,
    pub path: String,
    pub playing: bool,
    pub paused: bool,
    pub looping: bool,
    pub elapsed_ms: f64,
    pub duration_ms: f64,
    pub volume: f32,
    pub x: f32,
    pub y: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub rot: f32,
    pub width: u32,
    pub height: u32,
    pub use_alpha: bool,
    pub visible: bool,
    pub opacity: f32,
    /// `true` once `MovieDecoder::drawTo(target)` (`0x14008a610`) has blitted this movie into a
    /// `RawTex`/`LayerRawTex` layer, meaning it renders through that layer rather than standalone.
    pub drawn_to_layer: bool,
}

/// Discrete event emitted during [`crate::Host::boot`] or [`crate::Host::step`].
#[derive(Debug, Clone)]
pub enum HostEvent {
    ArchiveMounted {
        mount_path: String,
        info_path: String,
        entries: usize,
    },
    MotionPlayed {
        id: u64,
        chara: String,
        motion: String,
    },
    EmoteLoaded {
        id: u64,
        path: String,
    },
    TextRendered {
        id: u64,
        kind: &'static str,
        text: String,
    },
    SoundPlayed {
        handle: i32,
        archive: String,
        label: String,
        looping: bool,
    },
    MovieStarted {
        id: u64,
        path: String,
    },
    MovieFinished {
        id: u64,
        path: String,
    },
    ExitRequested,
}

/// Immutable snapshot of the headless scene, audio, video, and dialogue state.
#[derive(Debug, Clone)]
pub struct SceneSnapshot {
    pub frame: u64,
    pub width: u32,
    pub height: u32,
    pub layers: Vec<LayerNode>,
    pub motions: Vec<MotionNode>,
    pub emotes: Vec<EmoteNode>,
    pub text_nodes: Vec<TextNode>,
    pub active_voices: Vec<SoundVoice>,
    pub movies: Vec<MovieNode>,
    pub dialogue_log: Vec<String>,
    pub events: Vec<HostEvent>,
    pub exit_requested: bool,
}

/// Mutable headless runtime state mutated by all M2LIB native classes.
pub struct SceneGraph {
    next_id: u64,
    pub frame: u64,
    pub width: u32,
    pub height: u32,
    pub variable_frame: bool,
    pub interval: i32,
    pub fullscreen: bool,
    pub scale_mode: i32,
    pub mask_mode: i32,
    pub language: String,
    pub country: String,
    pub steam_os: bool,
    pub steam_deck: bool,
    pub exit_requested: bool,
    pub input: InputRuntime,
    pub layers: BTreeMap<u64, LayerNode>,
    /// Motion resource metadata registered per layer (`layer_id` -> `chara_name` -> meta).
    pub layer_motion_resources: HashMap<u64, BTreeMap<String, MotionResourceMeta>>,
    /// Global fallback motion resource registry by chara name.
    pub global_motion_resources: BTreeMap<String, MotionResourceMeta>,
    /// Parsed [`MotionData`] registered per layer (`layer_id` -> `chara_name` -> `(path, Arc<MotionData>)`).
    pub layer_motion_data: HashMap<u64, BTreeMap<String, (String, Arc<MotionData>)>>,
    /// Global fallback parsed [`MotionData`] by chara name.
    pub global_motion_data: BTreeMap<String, (String, Arc<MotionData>)>,
    /// Bounded cache of parsed [`MotionData`] documents keyed by normalized VFS path.
    pub motion_cache: MotionDataCache,
    /// Bounded cache of loaded bitmap/vector fonts (`m2-media::font`) for layout & metrics.
    pub font_registry: FontRegistry,
    pub motions: BTreeMap<u64, MotionNode>,
    pub emotes: BTreeMap<u64, EmoteNode>,
    pub text_nodes: BTreeMap<u64, TextNode>,
    pub sound: SoundState,
    pub movies: BTreeMap<u64, MovieNode>,
    pub tweens: TweenManager,
    pub dialogue_log: Vec<String>,
    pub print_log: Vec<String>,
    pub events: Vec<HostEvent>,
    /// Default synthetic movie duration in ms when running headless (`external_movie_clock == false`).
    pub headless_movie_duration_ms: f64,
    /// When `true`, `advance_frame` does not auto-advance or auto-finish movies; the frontend
    /// drives movie clocks via [`crate::Host::sync_movie_state`].
    pub external_movie_clock: bool,
    /// Current lip-sync RMS level in `0.0..=1.0` applied to active E-mote characters.
    pub lip_sync_level: f32,
}

impl SceneGraph {
    /// Creates a new headless scene graph at the given resolution (default `1920x1080`).
    pub fn new(width: u32, height: u32, language: String, steam_os: bool) -> Self {
        Self {
            next_id: 1,
            frame: 0,
            width,
            height,
            variable_frame: true,
            interval: 1,
            fullscreen: false,
            scale_mode: 0,
            mask_mode: 0,
            language,
            country: String::from("US"),
            steam_os,
            steam_deck: false,
            exit_requested: false,
            input: InputRuntime::new(),
            layers: BTreeMap::new(),
            layer_motion_resources: HashMap::new(),
            global_motion_resources: BTreeMap::new(),
            layer_motion_data: HashMap::new(),
            global_motion_data: BTreeMap::new(),
            motion_cache: MotionDataCache::new(),
            font_registry: FontRegistry::new(),
            motions: BTreeMap::new(),
            emotes: BTreeMap::new(),
            text_nodes: BTreeMap::new(),
            sound: SoundState::default(),
            movies: BTreeMap::new(),
            tweens: TweenManager::new(),
            dialogue_log: Vec::new(),
            print_log: Vec::new(),
            events: Vec::new(),
            headless_movie_duration_ms: 100.0,
            external_movie_clock: false,
            lip_sync_level: 0.0,
        }
    }

    #[inline]
    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Creates a new visual layer node and returns its unique ID.
    pub fn create_layer(&mut self, kind: LayerKind, owner_id: Option<u64>) -> u64 {
        let id = self.alloc_id();
        self.layers.insert(
            id,
            LayerNode {
                id,
                kind,
                owner_id,
                priority: 0,
                visible: true,
                x: 0.0,
                y: 0.0,
                origin_x: 0.0,
                origin_y: 0.0,
                offset_x: 0.0,
                offset_y: 0.0,
                z_pos: 0.0,
                offset_z: 0.0,
                origin_z: 0.0,
                link_layer_id: None,
                width: self.width as f32,
                height: self.height as f32,
                scale_x: 1.0,
                scale_y: 1.0,
                angle_deg: 0.0,
                opacity: 1.0,
                color: 0xFFFF_FFFF,
                blend_mode: 0,
                smoothing: true,
                clip_rect: None,
                base_clip_rect: None,
                src_rect: None,
                // `MFillRect` constructor (`0x14004e2f0`) initializes color to `0` (transparent).
                fill_color: if kind == LayerKind::FillRect {
                    Some(0)
                } else {
                    None
                },
                resource_path: None,
                movie_id: None,
            },
        );
        id
    }

    /// Walks up the `link_layer_id` chain to compute `SQAffineLayer::getCalczpos` (`0x14005a090`).
    pub fn layer_calc_zpos(&self, layer_id: u64) -> f32 {
        let mut sum = 0.0f32;
        let mut cur = Some(layer_id);
        let mut guard = 0u8;
        while let Some(id) = cur {
            if guard >= 32 {
                break;
            }
            guard += 1;
            let Some(node) = self.layers.get(&id) else {
                break;
            };
            sum += node.z_pos;
            cur = node.link_layer_id;
        }
        sum
    }

    /// Computes the total Z-sort key (`getCalczpos + offsetz + originz`) used by `sub_14005a3e0`.
    /// Larger values render further back (drawn earlier).
    pub fn layer_sort_z(&self, layer_id: u64) -> f32 {
        let Some(node) = self.layers.get(&layer_id) else {
            return 0.0;
        };
        self.layer_calc_zpos(layer_id) + node.offset_z + node.origin_z
    }

    /// Walks up the `owner_id` chain from `layer_id` to accumulate its world `(x, y)` translation.
    pub fn layer_world_offset(&self, layer_id: Option<u64>) -> [f32; 2] {
        let mut ox = 0.0f32;
        let mut oy = 0.0f32;
        let mut cur = layer_id;
        let mut guard = 0u8;
        while let Some(id) = cur {
            if guard >= 32 {
                break;
            }
            guard += 1;
            let Some(node) = self.layers.get(&id) else {
                break;
            };
            ox += node.x;
            oy += node.y;
            cur = node.owner_id;
        }
        [ox, oy]
    }

    /// Looks up the resolved `(resource_path, Arc<MotionData>)` for `chara` on `layer_id` (falling
    /// back to global motion resources).
    pub fn resolve_motion_data(
        &self,
        layer_id: Option<u64>,
        chara: &str,
    ) -> Option<(String, Arc<MotionData>)> {
        if let Some(lid) = layer_id {
            if let Some(map) = self.layer_motion_data.get(&lid) {
                if let Some((p, d)) = map.get(chara) {
                    return Some((p.clone(), Arc::clone(d)));
                }
            }
        }
        if let Some((p, d)) = self.global_motion_data.get(chara) {
            return Some((p.clone(), Arc::clone(d)));
        }
        None
    }

    /// Evaluates `MotionNode` `id` into `draw_list`, including its owning layer's world offset.
    pub fn evaluate_motion_draw_list(&self, id: u64, draw_list: &mut DrawList) -> bool {
        let Some(node) = self.motions.get(&id) else {
            draw_list.clear();
            return false;
        };
        let parent_offset = self.layer_world_offset(node.layer_id.or(node.owner_id));
        evaluate_motion_draw_list(node, parent_offset, draw_list)
    }

    /// Evaluates `EmoteNode` `id` into `draw_list`, including its owning layer's world offset.
    pub fn evaluate_emote_draw_list(&self, id: u64, draw_list: &mut DrawList) -> bool {
        let Some(node) = self.emotes.get(&id) else {
            draw_list.clear();
            return false;
        };
        let parent_offset = self.layer_world_offset(node.layer_id.or(node.owner_id));
        evaluate_emote_draw_list(node, parent_offset, draw_list)
    }

    /// Starts (or immediately applies when `duration_ticks <= 0 && delay_ticks <= 0`) a tween.
    pub fn start_tween(
        &mut self,
        target: TweenTarget,
        start: TweenValue,
        end: TweenValue,
        duration_ticks: f32,
        delay_ticks: f32,
        accel: i32,
    ) {
        if duration_ticks <= 0.0 && delay_ticks <= 0.0 {
            apply_tween_value(
                &target,
                end,
                &mut self.layers,
                &mut self.motions,
                &mut self.text_nodes,
                &mut self.movies,
                &mut self.sound,
            );
            return;
        }
        self.tweens
            .push_or_replace(target, start, end, duration_ticks, delay_ticks, accel);
    }

    /// Stops all active tweens targeting `object_id`.
    #[inline]
    pub fn stop_tweens(&mut self, object_id: u64) {
        self.tweens.stop_object(object_id);
    }

    /// Returns `true` if any active tween currently targets `object_id`.
    #[inline]
    pub fn is_animating(&self, object_id: u64) -> bool {
        self.tweens.is_object_animating(object_id)
    }

    /// Records a printed or rendered text fragment in the dialogue log if non-empty.
    pub fn record_text(&mut self, id: u64, kind: &'static str, text: &str) {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            self.dialogue_log.push(trimmed.to_owned());
            self.events.push(HostEvent::TextRendered {
                id,
                kind,
                text: trimmed.to_owned(),
            });
        }
    }

    /// Drains all queued audio commands since the previous call so `m2-audio` processes each once.
    pub fn drain_sound_commands(&mut self) -> Vec<SoundCommand> {
        std::mem::take(&mut self.sound.command_log)
    }

    /// Drains all discrete host events since the previous call.
    pub fn drain_events(&mut self) -> Vec<HostEvent> {
        std::mem::take(&mut self.events)
    }

    /// Synchronizes a [`MovieNode`] with the real external WebM decoder clock.
    pub fn sync_movie_state(
        &mut self,
        id: u64,
        elapsed_ms: f64,
        duration_ms: f64,
        playing: bool,
        finished: bool,
    ) {
        let mut emit_finished: Option<String> = None;
        if let Some(movie) = self.movies.get_mut(&id) {
            let was_playing = movie.playing;
            movie.elapsed_ms = elapsed_ms.max(0.0);
            if duration_ms > 0.0 {
                movie.duration_ms = duration_ms;
            }
            if finished {
                movie.playing = false;
                if was_playing {
                    emit_finished = Some(movie.path.clone());
                }
            } else if playing {
                movie.playing = true;
            }
        }
        if let Some(path) = emit_finished {
            self.events.push(HostEvent::MovieFinished { id, path });
        }
    }

    /// Updates the real-time RMS audio level for an active voice handle (`m2-audio` feedback).
    pub fn set_voice_level(&mut self, handle: i32, rms: f32) {
        let clamped = rms.clamp(0.0, 1.0);
        if let Some(v) = self.sound.voices.get_mut(&handle) {
            v.level = clamped;
        }
        self.sound.last_voice_level = clamped;
    }

    /// Updates the global lip-sync RMS level and propagates it to active E-mote characters.
    pub fn set_lip_sync_level(&mut self, rms: f32) {
        let clamped = rms.clamp(0.0, 1.0);
        self.lip_sync_level = clamped;
        for emote in self.emotes.values_mut() {
            emote.lip_sync_level = clamped;
        }
    }

    /// Synchronizes a nested child proxy `MotionNode` (`parent_motion_id.is_some()`) into its
    /// parent's [`MotionNode::child_overrides`] entry so `m2-motion` and `m2-render` immediately
    /// reflect live child variables, clip overrides, visibility, and playback frame.
    pub fn sync_child_motion_to_parent(&mut self, child_id: u64) {
        let Some(child) = self.motions.get(&child_id) else {
            return;
        };
        let (Some(parent_id), Some(layer_name)) =
            (child.parent_motion_id, child.parent_layer_name.as_deref())
        else {
            return;
        };
        if parent_id == child_id {
            return;
        }
        let visible = child.visible;
        let opacity = if child.opacity > 1.0 {
            (child.opacity / 255.0).clamp(0.0, 1.0)
        } else {
            child.opacity.clamp(0.0, 1.0)
        };
        let motion_override =
            if child.child_clip_overridden && !child.chara.is_empty() && !child.motion.is_empty() {
                // Cloned only when script explicitly switched the nested child's clip.
                Some((child.chara.clone(), child.motion.clone()))
            } else {
                None
            };
        let frame_override = child.child_time_overridden.then_some(child.tick_count);
        // Snapshot child proxy layer name and variables so we can mutably borrow the parent node.
        let layer_key = layer_name.to_owned();
        let child_vars: Vec<(String, f32)> = child
            .variables
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();

        if let Some(parent) = self.motions.get_mut(&parent_id) {
            let entry = parent.child_overrides.entry(layer_key).or_default();
            entry.visible = visible;
            entry.opacity = opacity;
            entry.motion_override = motion_override;
            entry.frame_override = frame_override;
            for (k, v) in child_vars {
                if let Some(slot) = entry.variables.get_mut(&k) {
                    *slot = v;
                } else {
                    entry.variables.insert(k, v);
                }
            }
            parent.eval_rev = parent.eval_rev.wrapping_add(1);
        }
    }

    /// Synchronizes all active child proxy motions into their parent [`MotionNode::child_overrides`]
    /// using a stack-allocated ID list for common menu sizes (zero heap allocation up to 32 children).
    fn sync_all_child_motions(&mut self) {
        let mut stack_ids = [0u64; 32];
        let mut count = 0usize;
        let mut overflow: Vec<u64> = Vec::new();
        for m in self.motions.values() {
            if m.parent_motion_id.is_some() {
                if count < stack_ids.len() {
                    stack_ids[count] = m.id;
                    count += 1;
                } else {
                    overflow.push(m.id);
                }
            }
        }
        for &cid in &stack_ids[..count] {
            self.sync_child_motion_to_parent(cid);
        }
        for cid in overflow {
            self.sync_child_motion_to_parent(cid);
        }
    }

    /// Advances all active tweens, playing motions, E-motes, movies (unless external clock is
    /// enabled), and text animations by one 60 Hz frame (`dt_ticks`, `dt_ms`).
    pub fn advance_frame(&mut self, dt_ticks: f32, dt_ms: f64) {
        self.frame += 1;

        // 1. Advance property tweens in-place (zero allocations).
        self.tweens.advance(
            dt_ticks,
            &mut self.layers,
            &mut self.motions,
            &mut self.text_nodes,
            &mut self.movies,
            &mut self.sound,
        );

        // 2. Advance playing motions.
        for motion in self.motions.values_mut() {
            if motion.playing && !motion.paused {
                motion.tick_count += dt_ticks * motion.speed;
                motion.eval_rev = motion.eval_rev.wrapping_add(1);
                if motion.loop_time >= 0.0 && motion.last_time > 0.0 {
                    if motion.tick_count >= motion.last_time {
                        let span = (motion.last_time - motion.loop_time).max(1.0);
                        motion.tick_count =
                            motion.loop_time + ((motion.tick_count - motion.loop_time) % span);
                    }
                } else if motion.last_time > 0.0 && motion.tick_count >= motion.last_time {
                    motion.tick_count = motion.last_time;
                    motion.playing = false;
                } else if motion.last_time <= 0.0 && motion.tick_count >= 1.0 {
                    // Unbound/stub motion finishes cleanly after 1 frame so wait loops advance.
                    motion.playing = false;
                }
            }
        }

        // Propagate tweened variables and playing child proxy frames into their parent motions.
        self.sync_all_child_motions();

        // 3. Advance active E-mote rigs.
        for emote in self.emotes.values_mut() {
            if emote.playing && !emote.paused {
                emote.tick_count += dt_ticks * emote.speed;
            }
        }

        // 4. Advance synthetic headless movies when not driven by an external WebM clock.
        if !self.external_movie_clock {
            let mut finished_movies = Vec::new();
            for movie in self.movies.values_mut() {
                if movie.playing && !movie.paused {
                    movie.elapsed_ms += dt_ms;
                    if movie.duration_ms > 0.0 && movie.elapsed_ms >= movie.duration_ms {
                        if movie.looping {
                            movie.elapsed_ms %= movie.duration_ms;
                        } else {
                            movie.elapsed_ms = movie.duration_ms;
                            movie.playing = false;
                            finished_movies.push((movie.id, movie.path.clone()));
                        }
                    }
                }
            }
            for (id, path) in finished_movies {
                self.events.push(HostEvent::MovieFinished { id, path });
            }
        }

        // 5. Advance Console/Indicator progressive typewriter reveal.
        for tb in self.text_nodes.values_mut() {
            if tb.running {
                if tb.visible_chars < tb.total_chars {
                    let step = (tb.char_speed * tb.time_scale * dt_ticks).max(1.0).round() as usize;
                    tb.visible_chars = (tb.visible_chars + step).min(tb.total_chars);
                }
                if tb.visible_chars >= tb.total_chars {
                    tb.running = false;
                }
            }
        }
    }

    /// Builds an immutable [`SceneSnapshot`] of the current state.
    pub fn snapshot(&self) -> SceneSnapshot {
        SceneSnapshot {
            frame: self.frame,
            width: self.width,
            height: self.height,
            layers: self.layers.values().cloned().collect(),
            motions: self.motions.values().cloned().collect(),
            emotes: self.emotes.values().cloned().collect(),
            text_nodes: self.text_nodes.values().cloned().collect(),
            active_voices: self
                .sound
                .voices
                .values()
                .filter(|v| v.playing)
                .cloned()
                .collect(),
            movies: self.movies.values().cloned().collect(),
            dialogue_log: self.dialogue_log.clone(),
            events: self.events.clone(),
            exit_requested: self.exit_requested,
        }
    }
}
