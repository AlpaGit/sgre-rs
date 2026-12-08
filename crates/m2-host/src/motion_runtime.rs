//! Bridge between [`m2_motion`] (`MotionData`, `MotionPlayer`, `DrawList`) and [`crate::scene::SceneGraph`].
//!
//! Provides:
//! - Bounded `Arc<MotionData>` parsing cache ([`MotionDataCache`]) with zero redundant PSB parses.
//! - Serializable [`MotionLayerOverride`] state mutated by Squirrel `MotionLayerSetter` instances
//!   and applied directly into [`m2_motion::MotionPlayer`] on evaluation.
//! - Real evaluated transforms, bounds, marker positions, and exact `sgre_steam.exe`
//!   (`0x140274ef0`, `0x140275e30`, `0x1402750b0`) hit-testing (`contains`, `containsArea`,
//!   `getShape`, `getRect`, `getMarkerPosition`, `Motion::contains`).
//! - Direct `evaluate_draw_list` helpers so `m2-render` can evaluate any `MotionNode` or
//!   `EmoteNode` into a reusable [`m2_motion::DrawList`] with zero copies.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

use m2_motion::{DrawList, LayerType, MotionData, MotionPlayer, PlayFlags, Rect2D, ShapeType};

use crate::scene::{EmoteNode, MotionNode};

/// Maximum number of parsed [`MotionData`] documents retained in [`MotionDataCache`].
const MAX_CACHED_MOTIONS: usize = 64;

/// Bounded FIFO cache of parsed `Arc<MotionData>` documents keyed by normalized VFS path.
#[derive(Default)]
pub struct MotionDataCache {
    // Shared immutable parsed motion/E-mote trees across all live MotionNode / EmoteNode instances.
    entries: HashMap<String, Arc<MotionData>>,
    order: VecDeque<String>,
}

impl MotionDataCache {
    /// Creates an empty [`MotionDataCache`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a cached [`Arc<MotionData>`] for `path`, or parses `bytes` once and inserts it.
    pub fn get_or_parse(&mut self, path: &str, bytes: &[u8]) -> Option<Arc<MotionData>> {
        let key = normalize_motion_key(path);
        if let Some(existing) = self.entries.get(&key) {
            return Some(Arc::clone(existing));
        }
        let parsed = match MotionData::parse_bytes(bytes) {
            Ok(d) => Arc::new(d),
            Err(e) => {
                tracing::debug!("m2_motion parse skipped for '{path}': {e}");
                return None;
            }
        };
        self.entries.insert(key.clone(), Arc::clone(&parsed));
        self.order.push_back(key);
        while self.entries.len() > MAX_CACHED_MOTIONS {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
        Some(parsed)
    }

    /// Returns the cached [`Arc<MotionData>`] for `path` if present.
    pub fn get(&self, path: &str) -> Option<Arc<MotionData>> {
        let key = normalize_motion_key(path);
        self.entries.get(&key).map(Arc::clone)
    }

    /// Returns the number of cached parsed motion documents.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the cache is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Runtime per-layer override set via Squirrel `MotionLayerSetter` (`0x14027ef50`).
///
/// `Copy` because all fields are small primitive scalars and arrays.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct MotionLayerOverride {
    pub visible: bool,
    pub branch_visible: bool,
    pub coord_offset: [f32; 2],
    pub flip_xor: [bool; 2],
    pub zoom_mul: [f32; 2],
    pub slant_offset: [f32; 2],
    pub angle_offset_deg: f32,
    pub opacity_mul: f32,
    pub color_mul: [f32; 4],
    pub color_add: [f32; 4],
}

impl Default for MotionLayerOverride {
    fn default() -> Self {
        Self {
            visible: true,
            branch_visible: true,
            coord_offset: [0.0, 0.0],
            flip_xor: [false, false],
            zoom_mul: [1.0, 1.0],
            slant_offset: [0.0, 0.0],
            angle_offset_deg: 0.0,
            opacity_mul: 1.0,
            color_mul: [1.0, 1.0, 1.0, 1.0],
            color_add: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// Evaluated world-space transform, visibility, and hit-test bounds for one motion layer.
///
/// `Copy` because all fields are compact primitives.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct EvaluatedLayerState {
    pub layer_type: LayerType,
    pub shape_type: ShapeType,
    pub visible: bool,
    pub branch_visible: bool,
    pub layer_visible: bool,
    pub x: f32,
    pub y: f32,
    pub flip_x: bool,
    pub flip_y: bool,
    pub zoom_x: f32,
    pub zoom_y: f32,
    pub slant_x: f32,
    pub slant_y: f32,
    pub angle_deg: f32,
    pub opacity: f32,
    pub bounds: Option<Rect2D>,
}

/// Builds a configured [`MotionPlayer`] borrowing `node.data` and `node.child_overrides` with all
/// runtime state (`chara`, `motion`, `tick_count`, `x`/`y`, `zoom`, `flip`, `variables`,
/// `layer_overrides`, `child_overrides`).
pub fn build_motion_player<'a>(
    data: &'a MotionData,
    node: &'a MotionNode,
    parent_offset: [f32; 2],
) -> Option<MotionPlayer<'a>> {
    let mut player = MotionPlayer::new(data);
    let chara_name = if !node.chara.is_empty() {
        node.chara.as_str()
    } else {
        data.charas.first()?.name.as_str()
    };
    if player.set_chara(chara_name).is_err() {
        return None;
    }

    // An unplayed `Motion` (`motion == ""`) has no active clip and must not draw (e.g. `topmenu`
    // fade overlays created on a layer before `play("fade")` is called).
    if node.motion.is_empty() {
        return None;
    }
    let motion_name = node.motion.as_str();
    if player.play(motion_name, PlayFlags::FORCE).is_err() {
        return None;
    }

    // M2LIB non-looping motions author a sentinel `KeyframeKind::Empty` at `t == last_time`
    // (for example `topmenu::show_org` has `last_time = 85` with `t = 85: Empty`). Evaluating
    // at `(last_time - 0.001).max(0.0)` holds the final visible frame once playback reaches the end.
    let eval_frame = if let Some(mdef) = player.current_motion() {
        if mdef.last_time > 0.0 && node.tick_count >= mdef.last_time {
            (mdef.last_time - 0.001).max(0.0)
        } else {
            node.tick_count.max(0.0)
        }
    } else {
        node.tick_count.max(0.0)
    };
    player.set_frame(eval_frame);
    player.set_speed(node.speed);
    player.set_playing(node.playing && !node.paused);
    player.set_position(node.x + parent_offset[0], node.y + parent_offset[1]);
    player.set_scale(node.zoom_x);
    player.set_mirror(node.flip_x);

    for (k, &v) in &node.variables {
        player.set_variable(k, v);
    }
    if !node.child_overrides.is_empty() {
        player.set_child_overrides(&node.child_overrides);
    }
    for (label, ov) in &node.layer_overrides {
        if let Some(mut setter) = player.layer_setter(label) {
            setter
                .set_visible(ov.visible)
                .set_branch_visible(ov.branch_visible)
                .set_coord(ov.coord_offset[0], ov.coord_offset[1])
                .set_flip(ov.flip_xor[0], ov.flip_xor[1])
                .set_zoom(ov.zoom_mul[0], ov.zoom_mul[1])
                .set_slant(ov.slant_offset[0], ov.slant_offset[1])
                .set_angle_deg(ov.angle_offset_deg)
                .set_opacity(ov.opacity_mul)
                .set_color_multiply(ov.color_mul)
                .set_color_add(ov.color_add);
        }
    }

    Some(player)
}

/// Evaluates `node` directly into a reusable [`DrawList`] for GPU rendering (`m2-render`).
///
/// Returns `true` if the motion had parsed [`MotionData`] and was evaluated.
pub fn evaluate_motion_draw_list(
    node: &MotionNode,
    parent_offset: [f32; 2],
    draw_list: &mut DrawList,
) -> bool {
    let Some(data) = node.data.as_deref() else {
        draw_list.clear();
        return false;
    };
    let Some(mut player) = build_motion_player(data, node, parent_offset) else {
        draw_list.clear();
        return false;
    };
    player.evaluate(draw_list);
    true
}

/// Evaluates an [`EmoteNode`] directly into a reusable [`DrawList`] for GPU rendering (`m2-render`).
///
/// Returns `true` if the E-mote rig had parsed [`MotionData`] and was evaluated.
pub fn evaluate_emote_draw_list(
    node: &EmoteNode,
    parent_offset: [f32; 2],
    draw_list: &mut DrawList,
) -> bool {
    let Some(data) = node.data.as_deref() else {
        draw_list.clear();
        return false;
    };
    let mut player = MotionPlayer::new(data);
    player.set_position(
        node.x + node.offset_x + parent_offset[0],
        node.y + node.offset_y + parent_offset[1],
    );
    if node.scale > 0.0 {
        // Combine E-mote metadata base scale with runtime scale.
        let base_scale = data
            .emote
            .as_ref()
            .map_or(1.0, |e| if e.scale > 0.0 { e.scale } else { 1.0 });
        player.set_scale(base_scale * node.scale);
    }
    player.set_mirror(node.mirror);
    // M2LIB non-looping motions author a sentinel `KeyframeKind::Empty` at `t == last_time`
    // (for example `topmenu::show_org` has `last_time = 85` with `t = 85: Empty`). Evaluating
    // at `(last_time - 0.001).max(0.0)` holds the final visible frame once playback reaches the end.
    let eval_frame = if let Some(mdef) = player.current_motion() {
        if mdef.last_time > 0.0 && node.tick_count >= mdef.last_time {
            (mdef.last_time - 0.001).max(0.0)
        } else {
            node.tick_count.max(0.0)
        }
    } else {
        node.tick_count.max(0.0)
    };
    player.set_frame(eval_frame);
    player.set_speed(node.speed);
    for (k, &v) in &node.variables {
        player.set_variable(k, v);
    }
    if node.lip_sync_level > 0.0 {
        player.set_variable("face_talk", (node.lip_sync_level * 30.0).clamp(0.0, 30.0));
    }
    player.evaluate(draw_list);
    true
}

/// Evaluates the current state of `layer_name` inside `node` (transform, visibility, shape, bounds).
pub fn evaluate_motion_layer(
    node: &MotionNode,
    parent_offset: [f32; 2],
    layer_name: &str,
) -> Option<EvaluatedLayerState> {
    let data = node.data.as_deref()?;
    let mut player = build_motion_player(data, node, parent_offset)?;
    // Trigger transform-only evaluation via `get_marker_position` / `get_layer_bounds`.
    let marker = player.get_marker_position(layer_name);
    let bounds = player.get_layer_bounds(layer_name);
    let getter = player.layer_getter(layer_name)?;
    let (layer_type, shape_type) = find_root_layer_def(&player, layer_name)
        .map_or((LayerType::Obj, ShapeType::Rect), |ld| {
            (ld.layer_type, ld.shape)
        });

    let pos = marker.unwrap_or([getter.left(), getter.top()]);
    Some(EvaluatedLayerState {
        layer_type,
        shape_type,
        visible: getter.visible(),
        branch_visible: getter.branch_visible(),
        layer_visible: getter.layer_visible(),
        x: pos[0],
        y: pos[1],
        flip_x: getter.flip_x(),
        flip_y: getter.flip_y(),
        zoom_x: getter.zoom_x(),
        zoom_y: getter.zoom_y(),
        slant_x: getter.slant_x(),
        slant_y: getter.slant_y(),
        angle_deg: getter.angle_deg(),
        opacity: getter.opacity(),
        bounds,
    })
}

/// Computes the union world-space bounding box of all active layers in `node`.
pub fn evaluate_motion_bounds(node: &MotionNode, parent_offset: [f32; 2]) -> Option<Rect2D> {
    let data = node.data.as_deref()?;
    let mut player = build_motion_player(data, node, parent_offset)?;
    let mdef = player.current_motion()?;
    let m_idx = data
        .find_chara(player.chara_name()?)
        .and_then(|ci| data.find_motion(ci, &mdef.name))?;
    let mut union: Option<Rect2D> = None;
    for ld in data.motion_layers(m_idx) {
        if let Some(b) = player.get_layer_bounds(&ld.label) {
            union = Some(match union {
                Some(u) => Rect2D::new(
                    u.left.min(b.left),
                    u.top.min(b.top),
                    u.right.max(b.right),
                    u.bottom.max(b.bottom),
                ),
                None => b,
            });
        }
    }
    union
}

/// Tests whether `(px, py)` hits layer `layer_name` inside `node`, reproducing `sgre_steam.exe`
/// `MotionLayerGetter::contains` (`0x140274ef0` -> `0x140275e30`).
pub fn motion_layer_contains(
    node: &MotionNode,
    parent_offset: [f32; 2],
    layer_name: &str,
    px: f32,
    py: f32,
    child_motion: Option<&MotionNode>,
) -> bool {
    let Some(data) = node.data.as_deref() else {
        return false;
    };
    let Some(mut player) = build_motion_player(data, node, parent_offset) else {
        return false;
    };
    let Some((m_idx, layer_idx)) = find_root_layer_index(&player, data, layer_name) else {
        return false;
    };
    // Ensure transform evaluation has populated all root layer states.
    let _ = player.get_marker_position(layer_name);
    layer_index_contains(
        data,
        &mut player,
        m_idx,
        layer_idx,
        [px, py],
        child_motion,
        0,
    )
}

/// Tests whether `(px, py)` hits a named sub-area `area_name` under `layer_name`, reproducing
/// `sgre_steam.exe` `MotionLayerGetter::containsArea` (`0x1402750b0`).
pub fn motion_layer_contains_area(
    node: &MotionNode,
    parent_offset: [f32; 2],
    layer_name: &str,
    area_name: &str,
    px: f32,
    py: f32,
    child_motion: Option<&MotionNode>,
) -> bool {
    if area_name.is_empty() {
        return motion_layer_contains(node, parent_offset, layer_name, px, py, child_motion);
    }
    let Some(data) = node.data.as_deref() else {
        return false;
    };
    let Some(mut player) = build_motion_player(data, node, parent_offset) else {
        return false;
    };
    let Some((m_idx, layer_idx)) = find_root_layer_index(&player, data, layer_name) else {
        return false;
    };
    let _ = player.get_marker_position(layer_name);
    let layers = data.motion_layers(m_idx);
    let ld = &layers[layer_idx];

    match ld.layer_type {
        LayerType::Motion => {
            // Check explicit script child motion if attached via `getMotion()`, or the authored
            // nested motion referenced by this layer's keyframe at the current tick.
            // Verified `sgre_steam.exe` `sub_1402750b0` -> `sub_140517df0` -> `sub_140519f20`:
            // searches recursively through all descendant nested motions (`topmenu` -> `newgame`
            // -> `bt_newgame::disable` -> `select` -> `bt_newgame::select` -> `area`).
            let layer_pos = player.get_marker_position(layer_name).unwrap_or([0.0, 0.0]);
            if let Some(cm) = child_motion {
                if !cm.visible || cm.opacity <= 0.0 {
                    return false;
                }
                if let Some(cm_data) = cm.data.as_deref()
                    && !cm.chara.is_empty()
                    && !cm.motion.is_empty()
                    && let Some(ci) = cm_data.find_chara(&cm.chara)
                    && let Some(cm_idx) = cm_data.find_motion(ci, &cm.motion)
                {
                    return nested_motion_contains_area(
                        cm_data,
                        cm_idx,
                        layer_pos,
                        &cm.variables,
                        cm.tick_count,
                        area_name,
                        px,
                        py,
                        1,
                    );
                }
            }
            let child_vars = node
                .child_overrides
                .get(layer_name)
                .map(|ov| &ov.variables)
                .unwrap_or(&node.variables);
            if let Some((nested_idx, child_time)) =
                active_nested_motion(data, m_idx, ld, player.frame(), &node.variables)
            {
                return nested_motion_contains_area(
                    data, nested_idx, layer_pos, child_vars, child_time, area_name, px, py, 1,
                );
            }
            false
        }
        LayerType::Layout => {
            // Search descendant layers inside `[layer_idx + 1 .. subtree_end_rel]` for `area_name`.
            let end = (ld.subtree_end_rel as usize).min(layers.len());
            for (child_idx, child) in layers.iter().enumerate().take(end).skip(layer_idx + 1) {
                if child.label == area_name {
                    return layer_index_contains(
                        data,
                        &mut player,
                        m_idx,
                        child_idx,
                        [px, py],
                        None,
                        1,
                    );
                }
                if child.layer_type == LayerType::Motion {
                    let cpos = player
                        .get_marker_position(&child.label)
                        .unwrap_or([0.0, 0.0]);
                    let child_vars = node
                        .child_overrides
                        .get(&child.label)
                        .map(|ov| &ov.variables)
                        .unwrap_or(&node.variables);
                    if let Some((nested_idx, child_time)) =
                        active_nested_motion(data, m_idx, child, player.frame(), &node.variables)
                    {
                        if nested_motion_contains_area(
                            data, nested_idx, cpos, child_vars, child_time, area_name, px, py, 1,
                        ) {
                            return true;
                        }
                    }
                }
            }
            false
        }
        _ => {
            if ld.label == area_name {
                layer_index_contains(
                    data,
                    &mut player,
                    m_idx,
                    layer_idx,
                    [px, py],
                    child_motion,
                    0,
                )
            } else {
                false
            }
        }
    }
}

/// Tests whether `(px, py)` hits any active visible layer/shape in `node` (`Motion::contains`).
pub fn motion_contains(node: &MotionNode, parent_offset: [f32; 2], px: f32, py: f32) -> bool {
    if !node.visible || node.opacity <= 0.0 {
        return false;
    }
    let Some(data) = node.data.as_deref() else {
        return false;
    };
    let Some(mut player) = build_motion_player(data, node, parent_offset) else {
        return false;
    };
    let Some(chara_name) = player.chara_name() else {
        return false;
    };
    let Some(motion_name) = player.motion_name() else {
        return false;
    };
    let Some(cidx) = data.find_chara(chara_name) else {
        return false;
    };
    let Some(m_idx) = data.find_motion(cidx, motion_name) else {
        return false;
    };
    let layers = data.motion_layers(m_idx);
    if let Some(first) = layers.first() {
        let _ = player.get_marker_position(&first.label);
    }
    for idx in 0..layers.len() {
        if layer_index_contains(data, &mut player, m_idx, idx, [px, py], None, 0) {
            return true;
        }
    }
    false
}

/// Evaluates the screen-space hit-test rectangle of `layer_name` (or its nested/child hit area)
/// for convenient UI inspection and tests.
pub fn evaluated_layer_rect(
    node: &MotionNode,
    parent_offset: [f32; 2],
    layer_name: &str,
) -> Option<Rect2D> {
    let data = node.data.as_deref()?;
    let mut player = build_motion_player(data, node, parent_offset)?;
    let (m_idx, layer_idx) = find_root_layer_index(&player, data, layer_name)?;
    let _ = player.get_marker_position(layer_name);
    let layers = data.motion_layers(m_idx);
    let ld = &layers[layer_idx];
    if let Some(b) = player.get_layer_bounds(layer_name) {
        if b.right > b.left && b.bottom > b.top {
            return Some(b);
        }
    }
    // For Layout layers, compute the union of active child bounds.
    if ld.layer_type == LayerType::Layout {
        let end = (ld.subtree_end_rel as usize).min(layers.len());
        let mut union: Option<Rect2D> = None;
        for child in layers.iter().take(end).skip(layer_idx + 1) {
            if let Some(b) = player.get_layer_bounds(&child.label) {
                union = Some(match union {
                    Some(u) => Rect2D::new(
                        u.left.min(b.left),
                        u.top.min(b.top),
                        u.right.max(b.right),
                        u.bottom.max(b.bottom),
                    ),
                    None => b,
                });
            }
        }
        return union;
    }
    // For Motion layers, compute the union of nested motion bounds at this layer's evaluated position.
    if ld.layer_type == LayerType::Motion {
        let lpos = player.get_marker_position(layer_name).unwrap_or([0.0, 0.0]);
        let child_vars = node
            .child_overrides
            .get(layer_name)
            .map(|ov| &ov.variables)
            .unwrap_or(&node.variables);
        if let Some((nested_idx, child_time)) =
            active_nested_motion(data, m_idx, ld, player.frame(), &node.variables)
        {
            return nested_motion_union_bounds(data, nested_idx, lpos, child_vars, child_time, 1);
        }
    }
    None
}

/// Exact point-in-shape check matching `sgre_steam.exe` `0x140275e30`.
pub fn point_in_shape(shape: ShapeType, bounds: Rect2D, px: f32, py: f32) -> bool {
    match shape {
        ShapeType::Point => false,
        ShapeType::Circle => {
            let cx = 0.5 * (bounds.left + bounds.right);
            let cy = 0.5 * (bounds.top + bounds.bottom);
            let rx = 0.5 * (bounds.right - bounds.left);
            let ry = 0.5 * (bounds.bottom - bounds.top);
            let r = rx.max(ry);
            if r <= 0.0 {
                return false;
            }
            let dx = px - cx;
            let dy = py - cy;
            dx * dx + dy * dy <= r * r
        }
        ShapeType::Rect | ShapeType::Quad | ShapeType::Unknown(_) => {
            px >= bounds.left && px < bounds.right && py >= bounds.top && py < bounds.bottom
        }
    }
}

fn layer_index_contains(
    data: &MotionData,
    player: &mut MotionPlayer<'_>,
    m_idx: u32,
    layer_idx: usize,
    point: [f32; 2],
    child_motion: Option<&MotionNode>,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let [px, py] = point;
    let layers = data.motion_layers(m_idx);
    let Some(ld) = layers.get(layer_idx) else {
        return false;
    };
    let getter = player.layer_getter(&ld.label);
    if let Some(g) = getter {
        if !g.visible() || !g.branch_visible() {
            return false;
        }
    }

    match ld.layer_type {
        LayerType::Shape => {
            let Some(bounds) = player.get_layer_bounds(&ld.label) else {
                return false;
            };
            point_in_shape(ld.shape, bounds, px, py)
        }
        LayerType::Obj | LayerType::StencilComposite => {
            let Some(bounds) = player.get_layer_bounds(&ld.label) else {
                return false;
            };
            px >= bounds.left && px < bounds.right && py >= bounds.top && py < bounds.bottom
        }
        LayerType::Layout => {
            let end = (ld.subtree_end_rel as usize).min(layers.len());
            for c_idx in (layer_idx + 1)..end {
                if layer_index_contains(data, player, m_idx, c_idx, point, None, depth + 1) {
                    return true;
                }
            }
            false
        }
        LayerType::Motion => {
            let lpos = player.get_marker_position(&ld.label).unwrap_or([0.0, 0.0]);
            if let Some(cm) = child_motion {
                if cm.data.is_some() && !cm.chara.is_empty() {
                    return motion_contains(cm, lpos, px, py);
                }
            }
            let frame = player.frame();
            let empty_vars = BTreeMap::new();
            if let Some((nested_idx, child_time)) =
                active_nested_motion(data, m_idx, ld, frame, &empty_vars)
            {
                return nested_motion_contains_any(
                    data,
                    nested_idx,
                    lpos,
                    &empty_vars,
                    child_time,
                    px,
                    py,
                    depth + 1,
                );
            }
            false
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn nested_motion_contains_area(
    data: &MotionData,
    motion_idx: u32,
    world_offset: [f32; 2],
    variables: &BTreeMap<String, f32>,
    tick_count: f32,
    area_name: &str,
    px: f32,
    py: f32,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let Some((chara_name, motion_name)) = find_chara_motion_names(data, motion_idx) else {
        return false;
    };
    let mut sub = MotionPlayer::new(data);
    if sub
        .play_chara(chara_name, motion_name, PlayFlags::FORCE)
        .is_err()
    {
        return false;
    }
    let eval_frame = if let Some(mdef) = data.motions.get(motion_idx as usize) {
        if mdef.last_time > 0.0 && tick_count >= mdef.last_time {
            (mdef.last_time - 0.001).max(0.0)
        } else {
            tick_count.max(0.0)
        }
    } else {
        tick_count.max(0.0)
    };
    sub.set_position(world_offset[0], world_offset[1]);
    sub.set_frame(eval_frame);
    for (k, &v) in variables {
        sub.set_variable(k, v);
    }

    let motion_time = effective_nested_motion_time(data, motion_idx, sub.frame(), variables);
    let layers = data.motion_layers(motion_idx);
    if let Some(first) = layers.first() {
        let _ = sub.get_marker_position(&first.label);
    }
    for (idx, ld) in layers.iter().enumerate() {
        if ld.label == area_name {
            return layer_index_contains(
                data,
                &mut sub,
                motion_idx,
                idx,
                [px, py],
                None,
                depth + 1,
            );
        }
        if ld.layer_type == LayerType::Motion {
            let cpos = sub.get_marker_position(&ld.label).unwrap_or(world_offset);
            if let Some((grand_idx, grand_time)) =
                active_nested_motion(data, motion_idx, ld, motion_time, variables)
            {
                if nested_motion_contains_area(
                    data,
                    grand_idx,
                    cpos,
                    variables,
                    grand_time,
                    area_name,
                    px,
                    py,
                    depth + 1,
                ) {
                    return true;
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn nested_motion_contains_any(
    data: &MotionData,
    motion_idx: u32,
    world_offset: [f32; 2],
    variables: &BTreeMap<String, f32>,
    tick_count: f32,
    px: f32,
    py: f32,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let Some((chara_name, motion_name)) = find_chara_motion_names(data, motion_idx) else {
        return false;
    };
    let mut sub = MotionPlayer::new(data);
    if sub
        .play_chara(chara_name, motion_name, PlayFlags::FORCE)
        .is_err()
    {
        return false;
    }
    let eval_frame = if let Some(mdef) = data.motions.get(motion_idx as usize) {
        if mdef.last_time > 0.0 && tick_count >= mdef.last_time {
            (mdef.last_time - 0.001).max(0.0)
        } else {
            tick_count.max(0.0)
        }
    } else {
        tick_count.max(0.0)
    };
    sub.set_position(world_offset[0], world_offset[1]);
    sub.set_frame(eval_frame);
    for (k, &v) in variables {
        sub.set_variable(k, v);
    }
    let layers = data.motion_layers(motion_idx);
    if let Some(first) = layers.first() {
        let _ = sub.get_marker_position(&first.label);
    }
    for idx in 0..layers.len() {
        if layer_index_contains(data, &mut sub, motion_idx, idx, [px, py], None, depth + 1) {
            return true;
        }
    }
    false
}

fn nested_motion_union_bounds(
    data: &MotionData,
    motion_idx: u32,
    world_offset: [f32; 2],
    variables: &BTreeMap<String, f32>,
    tick_count: f32,
    depth: usize,
) -> Option<Rect2D> {
    if depth > 8 {
        return None;
    }
    let (chara_name, motion_name) = find_chara_motion_names(data, motion_idx)?;
    let mut sub = MotionPlayer::new(data);
    sub.play_chara(chara_name, motion_name, PlayFlags::FORCE)
        .ok()?;
    let eval_frame = if let Some(mdef) = data.motions.get(motion_idx as usize) {
        if mdef.last_time > 0.0 && tick_count >= mdef.last_time {
            (mdef.last_time - 0.001).max(0.0)
        } else {
            tick_count.max(0.0)
        }
    } else {
        tick_count.max(0.0)
    };
    sub.set_position(world_offset[0], world_offset[1]);
    sub.set_frame(eval_frame);
    for (k, &v) in variables {
        sub.set_variable(k, v);
    }
    let motion_time = effective_nested_motion_time(data, motion_idx, sub.frame(), variables);
    let mut union: Option<Rect2D> = None;
    let mut merge = |b: Rect2D| {
        union = Some(match union {
            Some(u) => Rect2D::new(
                u.left.min(b.left),
                u.top.min(b.top),
                u.right.max(b.right),
                u.bottom.max(b.bottom),
            ),
            None => b,
        });
    };
    for ld in data.motion_layers(motion_idx) {
        if let Some(b) = sub.get_layer_bounds(&ld.label) {
            merge(b);
        }
        if ld.layer_type == LayerType::Motion {
            let cpos = sub.get_marker_position(&ld.label).unwrap_or(world_offset);
            if let Some((grand_idx, grand_time)) =
                active_nested_motion(data, motion_idx, ld, motion_time, variables)
            {
                if let Some(gb) = nested_motion_union_bounds(
                    data,
                    grand_idx,
                    cpos,
                    variables,
                    grand_time,
                    depth + 1,
                ) {
                    merge(gb);
                }
            }
        }
    }
    union
}

fn effective_nested_motion_time(
    data: &MotionData,
    motion_idx: u32,
    fallback_time: f32,
    variables: &BTreeMap<String, f32>,
) -> f32 {
    if let Some(mdef) = data.motions.get(motion_idx as usize)
        && let Some(p_idx) = mdef.parameterize
        && let Some(param) = data.motion_parameters(motion_idx).get(p_idx as usize)
    {
        let v = variables.get(param.id.as_str()).copied().unwrap_or(0.0);
        return param.evaluate(v);
    }
    fallback_time
}

fn active_nested_motion(
    data: &MotionData,
    motion_idx: u32,
    ld: &m2_motion::LayerDef,
    fallback_frame: f32,
    variables: &BTreeMap<String, f32>,
) -> Option<(u32, f32)> {
    let frame = if let Some(p_idx) = ld.parameterize
        && let Some(param) = data.motion_parameters(motion_idx).get(p_idx as usize)
    {
        let v = variables.get(param.id.as_str()).copied().unwrap_or(0.0);
        param.evaluate(v)
    } else {
        fallback_frame
    };
    let kfs = data.layer_keyframes(ld);
    if kfs.is_empty() {
        return None;
    }
    let pos = kfs.partition_point(|k| k.time <= frame);
    let idx = pos.saturating_sub(1);
    let kf = if kfs.get(idx).and_then(|k| k.nested_motion).is_some() {
        kfs.get(idx)
    } else if idx > 0 && kfs.get(idx - 1).and_then(|k| k.nested_motion).is_some() {
        kfs.get(idx - 1)
    } else {
        kfs.iter().find(|k| k.nested_motion.is_some())
    }?;
    let nm = kf.nested_motion?;
    let child_time = ((frame - kf.time) + kf.nested_ctrl.time_offset).max(0.0);
    Some((nm.motion_idx, child_time))
}

fn find_chara_motion_names(data: &MotionData, motion_idx: u32) -> Option<(&str, &str)> {
    let mdef = data.motions.get(motion_idx as usize)?;
    for c in &data.charas {
        let start = c.motions.start;
        let end = start + c.motions.len;
        if motion_idx >= start && motion_idx < end {
            return Some((c.name.as_str(), mdef.name.as_str()));
        }
    }
    None
}

fn find_root_layer_def<'a>(
    player: &MotionPlayer<'a>,
    layer_name: &str,
) -> Option<&'a m2_motion::LayerDef> {
    let data = player.data();
    let (_, idx) = find_root_layer_index(player, data, layer_name)?;
    let cidx = data.find_chara(player.chara_name()?)?;
    let midx = data.find_motion(cidx, player.motion_name()?)?;
    data.motion_layers(midx).get(idx)
}

fn find_root_layer_index(
    player: &MotionPlayer<'_>,
    data: &MotionData,
    layer_name: &str,
) -> Option<(u32, usize)> {
    let cidx = data.find_chara(player.chara_name()?)?;
    let midx = data.find_motion(cidx, player.motion_name()?)?;
    let layers = data.motion_layers(midx);
    let idx = layers.iter().position(|l| l.label == layer_name)?;
    Some((midx, idx))
}

fn normalize_motion_key(path: &str) -> String {
    path.trim().replace('\\', "/").to_ascii_lowercase()
}
