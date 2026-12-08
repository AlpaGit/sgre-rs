//! High-speed, zero-decode parser for M2LIB PSB v4 `id = "motion"` documents (both standard 2D
//! motions and E-mote 3.03 character rigs).
//!
//! Verified against `sgre_steam.exe`:
//! - `sub_140515910`: layer initialization (`type`, `stencilType`, `inheritMask`, `transformOrder`,
//!   `parameterize`, `meshTransform`, `meshDivision`, `meshSyncChildMask`, `meshCombine`, `shape`)
//! - `sub_1405156c0` & `sub_1405140a0`: keyframe header (`time`, `type`) and `content.mask`-gated
//!   property decoding (`src`, `icon`, `ox`, `oy`, `coord`, `fx`, `fy`, `angle`, `zx`, `zy`, `sx`,
//!   `sy`, `opa`, `bm`, `color`, `cw`, `ccc`, `acc`, `zcc`, `scc`, `occ`, `ti`, `cp`, `mesh.bp`,
//!   `motion`)
//! - `sub_140527b40`: `extra_chunks` mesh geometry (`vertices`, `tristrip`, `meshMatrix`)
//! - `sub_1405059e0`: natural cubic spline easing table (`root.easing`)
//! - `sub_140516b70`: motion parameter table (`motion.parameter`)
//! - `sub_14050f9b0`: motion variable tracks (`motion.variable`)
//! - `sub_140518540`: `sourceIconRenameMap` resolution
//! - `sub_1402c7c80` & `sub_1402c95b0`: E-mote 3.03 `metadata` schema

use std::collections::HashMap;

use m2_archive::{ObjectRef, PsbRef, ValueRef};
use m2_media::{ChunkRef, TileFormat};

use crate::draw::{BlendMode, Rect2D};
use crate::error::{Error, Result};
use crate::model::{
    AtlasRef, BlinkParamDef, CharaDef, ClampControlDef, ClampType, ControlGraphDef, CoordPath,
    EasingCurve, EmoteDynamics, EmoteMetadata, EmoteSelectorControl, EmoteSelectorOption,
    EmoteSelectorRange, EmoteTimelineDef, EmoteTimelineKeyframe, EmoteTimelineSpan,
    EmoteTimelineTrack, EmoteVariableDef, EmoteVariablePreset, EyeControlDef, EyebrowControlDef,
    IconDef, IconMesh, Keyframe, KeyframeCurves, KeyframeKind, LayerDef, LayerType, MotionData,
    MotionDef, MotionKind, MouthControlDef, NestedMotionCtrl, NestedMotionRef, ParameterDef,
    PriorityKeyframe, RangeU32, ScreenSize, ShapeType, SplineKnot, SplineSegment, StencilType,
    TransformOp, VariableKeyframe, VariableTrack, VelvetyBloomDef, VelvetyCatenaryDef,
    VelvetyCommonParams, VelvetyInventory, VelvetyJellyDef, VelvetyJellyTress, VelvetyPartNode,
    VelvetyStretchDef, VelvetyStringDef, VelvetyStringTress, VelvetySynchronizeDef,
    normalize_emote_label,
};

/// Pre-resolved PSB name trie IDs for hot fields so object lookups run as O(log N) binary searches
/// with zero trie traversal per keyframe or layer.
///
/// `Copy` because all fields are `Option<u32>`.
#[derive(Copy, Clone)]
struct NameIds {
    // Common
    label: Option<u32>,
    uid: Option<u32>,
    r#type: Option<u32>,
    time: Option<u32>,
    content: Option<u32>,
    mask: Option<u32>,
    frame_list: Option<u32>,
    children: Option<u32>,
    // Layer
    parameterize: Option<u32>,
    inherit_mask: Option<u32>,
    transform_order: Option<u32>,
    has_color_modifier: Option<u32>,
    stencil_type: Option<u32>,
    rotate_transition: Option<u32>,
    mesh_transform: Option<u32>,
    mesh_sync_child_mask: Option<u32>,
    mesh_division: Option<u32>,
    mesh_combine: Option<u32>,
    shape: Option<u32>,
    // Frame content
    src: Option<u32>,
    icon: Option<u32>,
    ox: Option<u32>,
    oy: Option<u32>,
    coord: Option<u32>,
    opa: Option<u32>,
    bm: Option<u32>,
    color: Option<u32>,
    cw: Option<u32>,
    fx: Option<u32>,
    fy: Option<u32>,
    angle: Option<u32>,
    zx: Option<u32>,
    zy: Option<u32>,
    sx: Option<u32>,
    sy: Option<u32>,
    ti: Option<u32>,
    ccc: Option<u32>,
    acc: Option<u32>,
    zcc: Option<u32>,
    scc: Option<u32>,
    occ: Option<u32>,
    cp: Option<u32>,
    mesh: Option<u32>,
    bp: Option<u32>,
    motion: Option<u32>,
    flags: Option<u32>,
    time_offset: Option<u32>,
    stc: Option<u32>,
    wrv: Option<u32>,
    wrt: Option<u32>,
    wsf: Option<u32>,
    wcc: Option<u32>,
    // Icon & mesh
    left: Option<u32>,
    top: Option<u32>,
    right: Option<u32>,
    bottom: Option<u32>,
    width: Option<u32>,
    height: Option<u32>,
    origin_x: Option<u32>,
    origin_y: Option<u32>,
    resolution: Option<u32>,
    attr: Option<u32>,
    vertices: Option<u32>,
    tristrip: Option<u32>,
    mesh_matrix: Option<u32>,
    // Easing / coord path
    x: Option<u32>,
    y: Option<u32>,
    p: Option<u32>,
    t: Option<u32>,
    // Motion / parameter / variable
    last_time: Option<u32>,
    loop_time: Option<u32>,
    bounds: Option<u32>,
    layer: Option<u32>,
    parameter: Option<u32>,
    variable: Option<u32>,
    priority: Option<u32>,
    id: Option<u32>,
    discretization: Option<u32>,
    range_begin: Option<u32>,
    range_end: Option<u32>,
    division: Option<u32>,
    enabled: Option<u32>,
    scope: Option<u32>,
    value: Option<u32>,
}

impl NameIds {
    fn resolve(psb: PsbRef<'_>) -> Self {
        let f = |k: &str| psb.find_name_id(k);
        Self {
            label: f("label"),
            uid: f("uid"),
            r#type: f("type"),
            time: f("time"),
            content: f("content"),
            mask: f("mask"),
            frame_list: f("frameList"),
            children: f("children"),
            parameterize: f("parameterize"),
            inherit_mask: f("inheritMask"),
            transform_order: f("transformOrder"),
            has_color_modifier: f("hasColorModifier"),
            stencil_type: f("stencilType"),
            rotate_transition: f("rotateTransition"),
            mesh_transform: f("meshTransform"),
            mesh_sync_child_mask: f("meshSyncChildMask"),
            mesh_division: f("meshDivision"),
            mesh_combine: f("meshCombine"),
            shape: f("shape"),
            src: f("src"),
            icon: f("icon"),
            ox: f("ox"),
            oy: f("oy"),
            coord: f("coord"),
            opa: f("opa"),
            bm: f("bm"),
            color: f("color"),
            cw: f("cw"),
            fx: f("fx"),
            fy: f("fy"),
            angle: f("angle"),
            zx: f("zx"),
            zy: f("zy"),
            sx: f("sx"),
            sy: f("sy"),
            ti: f("ti"),
            ccc: f("ccc"),
            acc: f("acc"),
            zcc: f("zcc"),
            scc: f("scc"),
            occ: f("occ"),
            cp: f("cp"),
            mesh: f("mesh"),
            bp: f("bp"),
            motion: f("motion"),
            flags: f("flags"),
            time_offset: f("timeOffset"),
            stc: f("stc"),
            wrv: f("wrv"),
            wrt: f("wrt"),
            wsf: f("wsf"),
            wcc: f("wcc"),
            left: f("left"),
            top: f("top"),
            right: f("right"),
            bottom: f("bottom"),
            width: f("width"),
            height: f("height"),
            origin_x: f("originX"),
            origin_y: f("originY"),
            resolution: f("resolution"),
            attr: f("attr"),
            vertices: f("vertices"),
            tristrip: f("tristrip"),
            mesh_matrix: f("meshMatrix"),
            x: f("x"),
            y: f("y"),
            p: f("p"),
            t: f("t"),
            last_time: f("lastTime"),
            loop_time: f("loopTime"),
            bounds: f("bounds"),
            layer: f("layer"),
            parameter: f("parameter"),
            variable: f("variable"),
            priority: f("priority"),
            id: f("id"),
            discretization: f("discretization"),
            range_begin: f("rangeBegin"),
            range_end: f("rangeEnd"),
            division: f("division"),
            enabled: f("enabled"),
            scope: f("scope"),
            value: f("value"),
        }
    }
}

impl MotionData {
    /// Parses a PSB v4 `motion` document from raw PSB bytes without decoding any texture pixels.
    ///
    /// # Errors
    /// Returns an error if the PSB header is invalid, root `id` is not `"motion"`, or any
    /// texture descriptor, mesh chunk, or layer tree is malformed.
    pub fn parse_bytes(data: &[u8]) -> Result<Self> {
        let psb = PsbRef::parse(data)?;
        Self::parse(psb)
    }

    /// Parses a PSB v4 `motion` document from an already-parsed [`PsbRef`] without decoding any
    /// texture pixels.
    ///
    /// # Errors
    /// Returns an error if root `id` is not `"motion"` or required motion structures are invalid.
    pub fn parse(psb: PsbRef<'_>) -> Result<Self> {
        let root = psb.root_object()?;
        let id = root.get("id")?.and_then(|v| v.as_str());
        if id != Some("motion") {
            return Err(Error::InvalidMotion("PSB root `id` is not `motion`"));
        }

        let ids = NameIds::resolve(psb);

        let label = get_str(root, ids.label)?.unwrap_or("").to_owned();
        let spec = root
            .get("spec")?
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();
        let version = root.get("version")?.and_then(val_to_f32).unwrap_or(0.0);

        let screen_size = match root.get("screenSize")?.and_then(|v| v.as_object()) {
            Some(obj) => ScreenSize {
                width: get_f32(obj, ids.width)?.unwrap_or(1920.0),
                height: get_f32(obj, ids.height)?.unwrap_or(1080.0),
                origin_x: get_f32(obj, ids.origin_x)?.unwrap_or(0.0),
                origin_y: get_f32(obj, ids.origin_y)?.unwrap_or(0.0),
            },
            None => ScreenSize::default(),
        };

        // 1. Parse optional E-mote 3.03 metadata.
        let emote = match root.get("metadata")? {
            Some(ValueRef::Object(meta_obj)) => Some(parse_emote_metadata(meta_obj)?),
            _ => None,
        };
        let kind = if emote.is_some() {
            MotionKind::Emote
        } else {
            MotionKind::Standard
        };

        // 2. Parse `sourceIconRenameMap` (`"src/icon" -> ["new_src", "new_icon"]`, `sub_140518540`).
        // Built temporarily at parse time so runtime lookups are resolved to direct `u32` indices.
        let mut rename_map: HashMap<String, String> = HashMap::new();
        if let Some(ValueRef::Object(rm)) = root.get("sourceIconRenameMap")? {
            let mut key_buf = String::new();
            for slot in 0..rm.len() {
                let Some((name_id, val)) = rm.entry_by_slot(slot)? else {
                    continue;
                };
                if let ValueRef::List(pair) = val
                    && let (Some(ValueRef::String(ns)), Some(ValueRef::String(ni))) =
                        (pair.get(0)?, pair.get(1)?)
                {
                    psb.resolve_name_into(name_id, &mut key_buf)?;
                    let mut target = String::with_capacity(ns.len() + 1 + ni.len());
                    target.push_str(ns);
                    target.push('/');
                    target.push_str(ni);
                    rename_map.insert(key_buf.clone(), target);
                }
            }
        }

        // 3. Parse `source` (lightweight AtlasRef descriptors + IconDef + extra_chunks meshes).
        let mut atlases: Vec<AtlasRef> = Vec::new();
        let mut icons: Vec<IconDef> = Vec::new();
        let mut mesh_vertices: Vec<[f32; 2]> = Vec::new();
        let mut mesh_indices: Vec<u32> = Vec::new();
        // Temporary `"src/icon" -> icon_idx` map used only during parsing.
        let mut icon_lookup: HashMap<String, u32> = HashMap::new();

        if let Some(ValueRef::Object(source_obj)) = root.get("source")? {
            atlases.reserve(source_obj.len());
            let mut src_name_buf = String::new();
            let mut icon_name_buf = String::new();
            let mut media_index = 0usize;

            for slot in 0..source_obj.len() {
                let Some((src_name_id, src_val)) = source_obj.entry_by_slot(slot)? else {
                    continue;
                };
                let Some(entry_obj) = src_val.as_object() else {
                    continue;
                };
                psb.resolve_name_into(src_name_id, &mut src_name_buf)?;

                let atlas_idx =
                    if let Some(tex_obj) = entry_obj.get("texture")?.and_then(|v| v.as_object()) {
                        let atlas = parse_atlas_ref(&src_name_buf, tex_obj, &ids, media_index)?;
                        let idx = atlases.len() as u32;
                        atlases.push(atlas);
                        media_index += 1;
                        idx
                    } else {
                        u32::MAX
                    };

                if let Some(icon_map) = get_obj(entry_obj, ids.icon)? {
                    icons.reserve(icon_map.len());
                    icon_lookup.reserve(icon_map.len());
                    for islot in 0..icon_map.len() {
                        let Some((icon_name_id, icon_val)) = icon_map.entry_by_slot(islot)? else {
                            continue;
                        };
                        let Some(icon_obj) = icon_val.as_object() else {
                            continue;
                        };
                        psb.resolve_name_into(icon_name_id, &mut icon_name_buf)?;

                        let icon_def = parse_icon_def(
                            psb,
                            icon_obj,
                            atlas_idx,
                            &ids,
                            &mut mesh_vertices,
                            &mut mesh_indices,
                        )?;
                        let idx = icons.len() as u32;
                        icons.push(icon_def);

                        let mut full_key =
                            String::with_capacity(src_name_buf.len() + 1 + icon_name_buf.len());
                        full_key.push_str(&src_name_buf);
                        full_key.push('/');
                        full_key.push_str(&icon_name_buf);
                        icon_lookup.insert(full_key, idx);
                    }
                }
            }
        }

        // 4. Parse `root.easing` natural cubic spline curves (`sub_1405059e0`).
        let mut spline_knots: Vec<SplineKnot> = Vec::new();
        let mut spline_segments: Vec<SplineSegment> = Vec::new();
        let mut easing_curves: Vec<EasingCurve> = Vec::new();
        if let Some(ValueRef::List(easing_list)) = root.get("easing")? {
            easing_curves.reserve(easing_list.len());
            for item in easing_list.iter() {
                let seg_start = spline_segments.len() as u32;
                if let ValueRef::List(seg_list) = item? {
                    for seg_item in seg_list.iter() {
                        if let ValueRef::Object(seg_obj) = seg_item? {
                            let knot_start = spline_knots.len() as u32;
                            if let (
                                Some(ValueRef::List(xs)),
                                Some(ValueRef::List(ys)),
                                Some(ValueRef::List(ps)),
                            ) = (
                                get_val(seg_obj, ids.x)?,
                                get_val(seg_obj, ids.y)?,
                                get_val(seg_obj, ids.p)?,
                            ) {
                                let count = xs.len().min(ys.len()).min(ps.len());
                                spline_knots.reserve(count);
                                for k in 0..count {
                                    let x = xs.get(k)?.and_then(val_to_f32).unwrap_or(0.0);
                                    let y = ys.get(k)?.and_then(val_to_f32).unwrap_or(0.0);
                                    let p = ps.get(k)?.and_then(val_to_f32).unwrap_or(0.0);
                                    spline_knots.push(SplineKnot { x, y, p });
                                }
                            }
                            let knot_len = (spline_knots.len() as u32) - knot_start;
                            spline_segments.push(SplineSegment {
                                knots: RangeU32::new(knot_start, knot_len),
                            });
                        }
                    }
                }
                let seg_len = (spline_segments.len() as u32) - seg_start;
                easing_curves.push(EasingCurve {
                    segments: RangeU32::new(seg_start, seg_len),
                });
            }
        }

        // 5. Two-pass `root.object` parsing so nested `LayerType::Motion` references resolve to
        // direct `(chara_idx, motion_idx)` pairs without runtime string lookups.
        let mut charas: Vec<CharaDef> = Vec::new();
        let mut motions: Vec<MotionDef> = Vec::new();
        let mut layers: Vec<LayerDef> = Vec::new();
        let mut keyframes: Vec<Keyframe> = Vec::new();
        let mut parameters: Vec<ParameterDef> = Vec::new();
        let mut variable_tracks: Vec<VariableTrack> = Vec::new();
        let mut variable_keyframes: Vec<VariableKeyframe> = Vec::new();
        let mut priority_keyframes: Vec<PriorityKeyframe> = Vec::new();
        let mut priority_indices: Vec<u32> = Vec::new();
        let mut bezier_patches: Vec<[[f32; 2]; 16]> = Vec::new();
        let mut coord_paths: Vec<CoordPath> = Vec::new();
        let mut chara_index: HashMap<String, u32> = HashMap::new();

        if let Some(ValueRef::Object(objects_obj)) = root.get("object")? {
            charas.reserve(objects_obj.len());
            chara_index.reserve(objects_obj.len());

            // Temporary flat list of `(chara_idx, motion_obj)` plus lookup map for nested motions.
            let mut motion_objs: Vec<ObjectRef<'_>> = Vec::new();
            let mut motion_lookup: HashMap<String, NestedMotionRef> = HashMap::new();
            let mut chara_name_buf = String::new();
            let mut motion_name_buf = String::new();

            // Pass 1: register all charas and motions.
            for cslot in 0..objects_obj.len() {
                let Some((cname_id, cval)) = objects_obj.entry_by_slot(cslot)? else {
                    continue;
                };
                let Some(cobj) = cval.as_object() else {
                    continue;
                };
                psb.resolve_name_into(cname_id, &mut chara_name_buf)?;
                let chara_idx = charas.len() as u32;
                let motion_start = motions.len() as u32;

                if let Some(mot_map) = get_obj(cobj, ids.motion)? {
                    motions.reserve(mot_map.len());
                    motion_objs.reserve(mot_map.len());
                    for mslot in 0..mot_map.len() {
                        let Some((mname_id, mval)) = mot_map.entry_by_slot(mslot)? else {
                            continue;
                        };
                        let Some(mobj) = mval.as_object() else {
                            continue;
                        };
                        psb.resolve_name_into(mname_id, &mut motion_name_buf)?;
                        let motion_idx = motions.len() as u32;

                        let mut full_key =
                            String::with_capacity(chara_name_buf.len() + 1 + motion_name_buf.len());
                        full_key.push_str(&chara_name_buf);
                        full_key.push('/');
                        full_key.push_str(&motion_name_buf);
                        motion_lookup.insert(
                            full_key,
                            NestedMotionRef {
                                chara_idx,
                                motion_idx,
                            },
                        );

                        motions.push(MotionDef {
                            name: motion_name_buf.clone(),
                            last_time: 0.0,
                            loop_time: -1.0,
                            bounds: None,
                            parameterize: None,
                            layers: RangeU32::EMPTY,
                            parameters: RangeU32::EMPTY,
                            variable_tracks: RangeU32::EMPTY,
                            priority: RangeU32::EMPTY,
                        });
                        motion_objs.push(mobj);
                    }
                }

                let motion_len = (motions.len() as u32) - motion_start;
                let chara_name = chara_name_buf.clone();
                chara_index.insert(chara_name.clone(), chara_idx);
                charas.push(CharaDef {
                    name: chara_name,
                    motions: RangeU32::new(motion_start, motion_len),
                });
            }

            // Pass 2: parse parameters, variable tracks, layers, and keyframes for each motion.
            let mut key_scratch = String::with_capacity(64);
            for (m_idx, &mobj) in motion_objs.iter().enumerate() {
                let last_time = get_f32(mobj, ids.last_time)?.unwrap_or(0.0);
                let loop_time = get_f32(mobj, ids.loop_time)?.unwrap_or(-1.0);
                let parameterize =
                    get_i64(mobj, ids.parameterize)?.and_then(|v| u16::try_from(v).ok());
                let bounds = match get_obj(mobj, ids.bounds)? {
                    Some(bobj) => Some(Rect2D::new(
                        get_f32(bobj, ids.left)?.unwrap_or(0.0),
                        get_f32(bobj, ids.top)?.unwrap_or(0.0),
                        get_f32(bobj, ids.right)?.unwrap_or(0.0),
                        get_f32(bobj, ids.bottom)?.unwrap_or(0.0),
                    )),
                    None => None,
                };

                // Parameters (`motion.parameter`, `sub_140516b70`).
                let param_start = parameters.len() as u32;
                if let Some(ValueRef::List(plist)) = get_val(mobj, ids.parameter)? {
                    parameters.reserve(plist.len());
                    for item in plist.iter() {
                        if let ValueRef::Object(pobj) = item? {
                            let pid = get_str(pobj, ids.id)?.unwrap_or("").to_owned();
                            let range_begin = get_f32(pobj, ids.range_begin)?.unwrap_or(0.0);
                            let range_end = get_f32(pobj, ids.range_end)?.unwrap_or(0.0);
                            let division = get_f32(pobj, ids.division)?.unwrap_or(0.0);
                            let discretization =
                                get_bool_or_int(pobj, ids.discretization)?.unwrap_or(false);
                            let enabled = get_bool_or_int(pobj, ids.enabled)?.unwrap_or(true);
                            parameters.push(ParameterDef {
                                id: pid,
                                range_begin,
                                range_end,
                                division,
                                discretization,
                                enabled,
                            });
                        }
                    }
                }
                let param_len = (parameters.len() as u32) - param_start;

                // Variable tracks (`motion.variable`, `sub_14050f9b0`).
                let var_start = variable_tracks.len() as u32;
                if let Some(ValueRef::List(vlist)) = get_val(mobj, ids.variable)? {
                    variable_tracks.reserve(vlist.len());
                    for item in vlist.iter() {
                        if let ValueRef::Object(vobj) = item? {
                            let vlabel = get_str(vobj, ids.label)?.unwrap_or("");
                            let vscope = get_str(vobj, ids.scope)?.unwrap_or("");
                            let name = if vscope.is_empty() {
                                vlabel.to_owned()
                            } else {
                                let mut s = String::with_capacity(vscope.len() + 1 + vlabel.len());
                                s.push_str(vscope);
                                s.push(':');
                                s.push_str(vlabel);
                                s
                            };
                            let vkf_start = variable_keyframes.len() as u32;
                            if let Some(ValueRef::List(flist)) = get_val(vobj, ids.frame_list)? {
                                variable_keyframes.reserve(flist.len());
                                for fitem in flist.iter() {
                                    if let ValueRef::Object(fobj) = fitem? {
                                        let time = get_f32(fobj, ids.time)?.unwrap_or(0.0);
                                        let kind = KeyframeKind::from_raw(
                                            get_i64(fobj, ids.r#type)?.unwrap_or(0) as i32,
                                        );
                                        let val = match get_val(fobj, ids.content)? {
                                            Some(ValueRef::Object(cobj)) => {
                                                get_f32(cobj, ids.value)?.unwrap_or(0.0)
                                            }
                                            Some(other) => val_to_f32(other).unwrap_or(0.0),
                                            None => 0.0,
                                        };
                                        variable_keyframes.push(VariableKeyframe {
                                            time,
                                            kind,
                                            value: val,
                                        });
                                    }
                                }
                            }
                            let vkf_len = (variable_keyframes.len() as u32) - vkf_start;
                            variable_tracks.push(VariableTrack {
                                name,
                                keyframes: RangeU32::new(vkf_start, vkf_len),
                            });
                        }
                    }
                }
                let var_len = (variable_tracks.len() as u32) - var_start;

                // Layers (`motion.layer` recursive tree flattened into pre-order).
                let layer_start = layers.len() as u32;
                let mut ctx = LayerParseCtx {
                    ids: &ids,
                    icon_lookup: &icon_lookup,
                    rename_map: &rename_map,
                    motion_lookup: &motion_lookup,
                    layers: &mut layers,
                    keyframes: &mut keyframes,
                    bezier_patches: &mut bezier_patches,
                    coord_paths: &mut coord_paths,
                    key_scratch: &mut key_scratch,
                    motion_layer_base: layer_start,
                };
                if let Some(ValueRef::List(llist)) = get_val(mobj, ids.layer)? {
                    for litem in llist.iter() {
                        if let ValueRef::Object(lobj) = litem? {
                            parse_layer_recursive(lobj, -1, &mut ctx)?;
                        }
                    }
                }
                let layer_len = (layers.len() as u32) - layer_start;

                // Dynamic layer priority track (`motion.priority`, `sgre_steam.exe` `0x14051cfb0`).
                let prio_start = priority_keyframes.len() as u32;
                if let Some(ValueRef::List(plist)) = get_val(mobj, ids.priority)? {
                    priority_keyframes.reserve(plist.len());
                    for pitem in plist.iter() {
                        if let ValueRef::Object(pobj) = pitem? {
                            let time = get_f32(pobj, ids.time)?.unwrap_or(0.0);
                            let idx_start = priority_indices.len() as u32;
                            if let Some(ValueRef::List(clist)) = get_val(pobj, ids.content)? {
                                priority_indices.reserve(clist.len());
                                for citem in clist.iter() {
                                    if let Some(v) = val_to_i32(citem?)
                                        && let Ok(u) = u32::try_from(v)
                                    {
                                        priority_indices.push(u);
                                    }
                                }
                            }
                            let idx_len = (priority_indices.len() as u32) - idx_start;
                            if idx_len > 0 {
                                priority_keyframes.push(PriorityKeyframe {
                                    time,
                                    order: RangeU32::new(idx_start, idx_len),
                                });
                            }
                        }
                    }
                }
                let prio_len = (priority_keyframes.len() as u32) - prio_start;

                let mdef = &mut motions[m_idx];
                mdef.last_time = last_time;
                mdef.loop_time = loop_time;
                mdef.bounds = bounds;
                mdef.parameterize = parameterize;
                mdef.layers = RangeU32::new(layer_start, layer_len);
                mdef.parameters = RangeU32::new(param_start, param_len);
                mdef.variable_tracks = RangeU32::new(var_start, var_len);
                mdef.priority = RangeU32::new(prio_start, prio_len);
            }
        }

        Ok(Self {
            label,
            spec,
            version,
            kind,
            screen_size,
            emote,
            atlases,
            icons,
            mesh_vertices,
            mesh_indices,
            spline_knots,
            spline_segments,
            easing_curves,
            bezier_patches,
            coord_paths,
            charas,
            motions,
            layers,
            keyframes,
            parameters,
            variable_tracks,
            variable_keyframes,
            priority_keyframes,
            priority_indices,
            chara_index,
        })
    }
}

struct LayerParseCtx<'a> {
    ids: &'a NameIds,
    icon_lookup: &'a HashMap<String, u32>,
    rename_map: &'a HashMap<String, String>,
    motion_lookup: &'a HashMap<String, NestedMotionRef>,
    layers: &'a mut Vec<LayerDef>,
    keyframes: &'a mut Vec<Keyframe>,
    bezier_patches: &'a mut Vec<[[f32; 2]; 16]>,
    coord_paths: &'a mut Vec<CoordPath>,
    key_scratch: &'a mut String,
    motion_layer_base: u32,
}

fn parse_layer_recursive(
    lobj: ObjectRef<'_>,
    parent_rel: i32,
    ctx: &mut LayerParseCtx<'_>,
) -> Result<()> {
    let ids = ctx.ids;
    let my_global_idx = ctx.layers.len();
    let my_rel = (my_global_idx as u32 - ctx.motion_layer_base) as i32;

    let label = get_str(lobj, ids.label)?.unwrap_or("").to_owned();
    let uid = get_str(lobj, ids.uid)?
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let raw_type = get_i64(lobj, ids.r#type)?.unwrap_or(0) as i32;
    let layer_type = LayerType::from_raw(raw_type);
    let stencil_type = StencilType::from_raw(get_i64(lobj, ids.stencil_type)?.unwrap_or(0) as i32);
    let shape = ShapeType::from_raw(get_i64(lobj, ids.shape)?.unwrap_or(0) as i32);
    let inherit_mask = get_i64(lobj, ids.inherit_mask)?.unwrap_or(0) as u32;
    let rotate_transition = get_i64(lobj, ids.rotate_transition)?.unwrap_or(0) as u8;
    let parameterize = get_i64(lobj, ids.parameterize)?.and_then(|v| u16::try_from(v).ok());
    let has_color_modifier = get_bool_or_int(lobj, ids.has_color_modifier)?.unwrap_or(false);
    let mesh_transform = get_i64(lobj, ids.mesh_transform)?.unwrap_or(0) != 0;
    let mesh_sync_child_mask = get_i64(lobj, ids.mesh_sync_child_mask)?.unwrap_or(0) as u32;
    let mesh_division = get_i64(lobj, ids.mesh_division)?.unwrap_or(0).clamp(0, 64) as u16;
    let mesh_combine = get_bool_or_int(lobj, ids.mesh_combine)?.unwrap_or(false);

    let transform_order = match get_val(lobj, ids.transform_order)? {
        Some(ValueRef::List(list)) if list.len() >= 4 => [
            TransformOp::from_raw(list.get(0)?.and_then(|v| v.as_i64()).unwrap_or(0) as i32),
            TransformOp::from_raw(list.get(1)?.and_then(|v| v.as_i64()).unwrap_or(3) as i32),
            TransformOp::from_raw(list.get(2)?.and_then(|v| v.as_i64()).unwrap_or(2) as i32),
            TransformOp::from_raw(list.get(3)?.and_then(|v| v.as_i64()).unwrap_or(1) as i32),
        ],
        _ => TransformOp::DEFAULT_ORDER,
    };

    // Parse keyframes (`layer.frameList`, `sub_1405156c0` + `sub_1405140a0`).
    let kf_start = ctx.keyframes.len() as u32;
    if let Some(ValueRef::List(flist)) = get_val(lobj, ids.frame_list)? {
        ctx.keyframes.reserve(flist.len());
        for fitem in flist.iter() {
            if let ValueRef::Object(fobj) = fitem? {
                let kf = parse_keyframe(fobj, layer_type, ctx)?;
                ctx.keyframes.push(kf);
            }
        }
    }
    let kf_len = (ctx.keyframes.len() as u32) - kf_start;

    ctx.layers.push(LayerDef {
        label,
        uid,
        layer_type,
        stencil_type,
        shape,
        parent_rel,
        subtree_end_rel: 0, // patched after visiting children
        inherit_mask,
        transform_order,
        rotate_transition,
        parameterize,
        has_color_modifier,
        mesh_transform,
        mesh_sync_child_mask,
        mesh_division,
        mesh_combine,
        keyframes: RangeU32::new(kf_start, kf_len),
    });

    if let Some(ValueRef::List(clist)) = get_val(lobj, ids.children)? {
        for citem in clist.iter() {
            if let ValueRef::Object(cobj) = citem? {
                parse_layer_recursive(cobj, my_rel, ctx)?;
            }
        }
    }

    let subtree_end_rel = (ctx.layers.len() as u32) - ctx.motion_layer_base;
    ctx.layers[my_global_idx].subtree_end_rel = subtree_end_rel;
    Ok(())
}

fn parse_keyframe(
    fobj: ObjectRef<'_>,
    layer_type: LayerType,
    ctx: &mut LayerParseCtx<'_>,
) -> Result<Keyframe> {
    let ids = ctx.ids;
    let time = get_f32(fobj, ids.time)?.unwrap_or(0.0);
    let raw_kind = get_i64(fobj, ids.r#type)?.unwrap_or(0) as i32;
    let kind = KeyframeKind::from_raw(raw_kind);

    let mut kf = Keyframe {
        time,
        kind,
        mask: 0,
        icon_idx: None,
        nested_motion: None,
        nested_ctrl: NestedMotionCtrl::default(),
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
        stencil_wipe: None,
    };

    if matches!(kind, KeyframeKind::Empty) {
        return Ok(kf);
    }

    let Some(cobj) = get_obj(fobj, ids.content)? else {
        return Ok(kf);
    };
    let mask = get_i64(cobj, ids.mask)?.unwrap_or(0) as u32;
    kf.mask = mask;

    // Layers 0 (Obj), 3 (Motion), 6 (Model), 11, 12 (StencilComposite) read `src` and `icon`
    // (`((1 << layer_type) & 0x1849) != 0` in `sub_1405140a0`).
    let has_src_icon = matches!(
        layer_type,
        LayerType::Obj | LayerType::Motion | LayerType::Model | LayerType::StencilComposite
    );
    if has_src_icon {
        let src = get_str(cobj, ids.src)?.unwrap_or("");
        let icon = get_str(cobj, ids.icon)?.unwrap_or("");
        if !src.is_empty() || !icon.is_empty() {
            ctx.key_scratch.clear();
            ctx.key_scratch.push_str(src);
            ctx.key_scratch.push('/');
            ctx.key_scratch.push_str(icon);

            if layer_type == LayerType::Motion {
                kf.nested_motion = ctx.motion_lookup.get(ctx.key_scratch.as_str()).copied();
            } else {
                let lookup_key = ctx
                    .rename_map
                    .get(ctx.key_scratch.as_str())
                    .map_or(ctx.key_scratch.as_str(), String::as_str);
                kf.icon_idx = ctx.icon_lookup.get(lookup_key).copied();
            }
        }
    }

    // Bit 0 (`0x01`): origin offset `ox`, `oy`.
    if (mask & 0x01) != 0 {
        kf.origin[0] = get_f32(cobj, ids.ox)?.unwrap_or(0.0);
        kf.origin[1] = get_f32(cobj, ids.oy)?.unwrap_or(0.0);
    }

    // Bit 1 (`0x02`): position `coord: [x, y, z]`.
    if (mask & 0x02) != 0
        && let Some(ValueRef::List(cl)) = get_val(cobj, ids.coord)?
    {
        if let Some(v) = cl.get(0)? {
            kf.coord[0] = val_to_f32(v).unwrap_or(0.0);
        }
        if let Some(v) = cl.get(1)? {
            kf.coord[1] = val_to_f32(v).unwrap_or(0.0);
        }
        if let Some(v) = cl.get(2)? {
            kf.coord[2] = val_to_f32(v).unwrap_or(0.0);
        }
    }

    // Bits 9, 10, 17, 30 (`0x4002_0600`): `opa`, `bm`, `color`.
    if (mask & 0x4002_0600) != 0 {
        if (mask & (1 << 10)) != 0 {
            kf.opacity = get_f32(cobj, ids.opa)?.unwrap_or(255.0).clamp(0.0, 255.0);
        }
        if (mask & (1 << 17)) != 0 {
            let raw_bm = get_i64(cobj, ids.bm)?.unwrap_or(0x10) as u16;
            kf.raw_bm = raw_bm;
            kf.blend = BlendMode::from_raw(raw_bm);
        }
        if (mask & (1 << 9)) == 0 {
            if !BlendMode::raw_uses_2x_color(kf.raw_bm) {
                kf.colors = [0xffff_ffff; 4];
            }
        } else if let Some(cval) = get_val(cobj, ids.color)? {
            match cval {
                ValueRef::List(clist) if clist.len() >= 4 => {
                    // `sub_1405140a0` swaps elements 2 and 3 to match quad winding (TL, TR, BR, BL).
                    let c0 = clist
                        .get(0)?
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0x8080_80ff) as u32;
                    let c1 = clist
                        .get(1)?
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0x8080_80ff) as u32;
                    let c2 = clist
                        .get(2)?
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0x8080_80ff) as u32;
                    let c3 = clist
                        .get(3)?
                        .and_then(|v| v.as_i64())
                        .unwrap_or(0x8080_80ff) as u32;
                    kf.colors = [c0, c1, c3, c2];
                    kf.uniform_color = c0 == c1 && c1 == c2 && c2 == c3;
                }
                ValueRef::Int(v) => {
                    let c = v as u32;
                    kf.colors = [c; 4];
                    kf.uniform_color = true;
                }
                _ => {}
            }
        }
    }

    // Bit 31 (`0x8000_0000`): color weight `cw`.
    if (mask & 0x8000_0000) != 0
        && let Some(v) = get_i64(cobj, ids.cw)?
    {
        kf.color_weight = v as u32;
    }

    // Bits 2..8 (`0x1fc`): `fx`, `fy`, `angle`, `zx`, `zy`, `sx`, `sy`.
    if (mask & 0x1fc) != 0 {
        if (mask & 0x0c) != 0 {
            kf.flip[0] = get_bool_or_int(cobj, ids.fx)?.unwrap_or(false);
            kf.flip[1] = get_bool_or_int(cobj, ids.fy)?.unwrap_or(false);
        }
        if (mask & 0x10) != 0 {
            kf.angle_deg = get_f32(cobj, ids.angle)?.unwrap_or(0.0);
        }
        if (mask & 0x60) != 0 {
            kf.zoom[0] = get_f32(cobj, ids.zx)?.unwrap_or(1.0);
            kf.zoom[1] = get_f32(cobj, ids.zy)?.unwrap_or(1.0);
        }
        if (mask & 0x180) != 0 {
            kf.slant[0] = get_f32(cobj, ids.sx)?.unwrap_or(0.0);
            kf.slant[1] = get_f32(cobj, ids.sy)?.unwrap_or(0.0);
        }
    }

    // Bit 26 (`0x400_0000`): time quantization interval `ti`.
    if (mask & (1 << 26)) != 0
        && let Some(ti) = get_i64(cobj, ids.ti)?
    {
        kf.time_interval = ti.max(0) as u32;
    }

    // Bits 11..15 (`0xf800`): easing curve indices `ccc`, `acc`, `zcc`, `scc`, `occ`.
    if (mask & 0xf800) != 0 {
        if (mask & (1 << 11)) != 0
            && let Some(i) = get_i64(cobj, ids.ccc)?
        {
            kf.curves.coord = i as u32;
        }
        if (mask & (1 << 12)) != 0
            && let Some(i) = get_i64(cobj, ids.acc)?
        {
            kf.curves.angle = i as u32;
        }
        if (mask & (1 << 13)) != 0
            && let Some(i) = get_i64(cobj, ids.zcc)?
        {
            kf.curves.zoom = i as u32;
        }
        if (mask & (1 << 14)) != 0
            && let Some(i) = get_i64(cobj, ids.scc)?
        {
            kf.curves.slant = i as u32;
        }
        if (mask & (1 << 15)) != 0
            && let Some(i) = get_i64(cobj, ids.occ)?
        {
            kf.curves.color = i as u32;
        }
    }

    // Bit 16 (`0x10000`): curved translation path `cp`.
    if (mask & (1 << 16)) != 0
        && let Some(cp_obj) = get_obj(cobj, ids.cp)?
        && let Some(path) = parse_coord_path(cp_obj, ids)?
    {
        let idx = ctx.coord_paths.len() as u32;
        ctx.coord_paths.push(path);
        kf.coord_path_idx = Some(idx);
    }

    // Bit 19 (`0x80000`): nested motion control `motion`.
    if (mask & (1 << 19)) != 0
        && let Some(mobj) = get_obj(cobj, ids.motion)?
    {
        let mmask = get_i64(mobj, ids.mask)?.unwrap_or(0) as u32;
        if (mmask & 1) != 0 {
            kf.nested_ctrl.flags = get_i64(mobj, ids.flags)?.unwrap_or(0) as u32;
        }
        kf.nested_ctrl.time_offset = get_f32(mobj, ids.time_offset)?.unwrap_or(0.0);
    }

    // Bit 25 (`0x200_0000`): 4x4 bicubic Bezier FFD control points `mesh.bp` (`sub_1405140a0`).
    if (mask & (1 << 25)) != 0
        && let Some(mobj) = get_obj(cobj, ids.mesh)?
        && let Some(ValueRef::List(bplist)) = get_val(mobj, ids.bp)?
        && bplist.len() >= 32
    {
        let mut grid = [[0.0f32; 2]; 16];
        for (i, pt) in grid.iter_mut().enumerate() {
            pt[0] = bplist.get(i * 2)?.and_then(val_to_f32).unwrap_or(0.0);
            pt[1] = bplist.get(i * 2 + 1)?.and_then(val_to_f32).unwrap_or(0.0);
        }
        let idx = ctx.bezier_patches.len() as u32;
        ctx.bezier_patches.push(grid);
        kf.bezier_patch_idx = Some(idx);
    }

    // Bit 29 (`0x2000_0000`): stencil composite wipe parameters `content.stc`
    // (`sgre_steam.exe` `sub_1405140a0`).
    if layer_type == LayerType::StencilComposite
        && (mask & (1 << 29)) != 0
        && let Some(stc_obj) = get_obj(cobj, ids.stc)?
    {
        let reverse = get_bool_or_int(stc_obj, ids.wrv)?.unwrap_or(false);
        let rate = get_f32(stc_obj, ids.wrt)?.unwrap_or(0.0);
        let softness = get_f32(stc_obj, ids.wsf)?.unwrap_or(0.0);
        let curve = get_i64(stc_obj, ids.wcc)?.map_or(u32::MAX, |i| i as u32);
        kf.stencil_wipe = Some(crate::model::StencilWipe {
            reverse,
            rate,
            softness,
            curve,
        });
    }

    Ok(kf)
}

fn parse_atlas_ref(
    name: &str,
    tex_obj: ObjectRef<'_>,
    ids: &NameIds,
    media_index: usize,
) -> Result<AtlasRef> {
    let width = get_u32(tex_obj, ids.width)?
        .ok_or(Error::InvalidMotion("atlas texture missing `width`"))?;
    let height = get_u32(tex_obj, ids.height)?
        .ok_or(Error::InvalidMotion("atlas texture missing `height`"))?;
    let truncated_width = tex_obj
        .get("truncated_width")?
        .and_then(val_to_u32)
        .unwrap_or(width);
    let truncated_height = tex_obj
        .get("truncated_height")?
        .and_then(val_to_u32)
        .unwrap_or(height);

    let format_str = get_str(tex_obj, ids.r#type)?
        .ok_or(Error::InvalidMotion("atlas texture missing `type`"))?;
    let format = TileFormat::parse(format_str)?;

    let chunk = match tex_obj
        .get("pixel")?
        .ok_or(Error::InvalidMotion("atlas texture missing `pixel`"))?
    {
        ValueRef::Resource(idx) => ChunkRef::Chunk(idx),
        ValueRef::ExtraResource(idx) => ChunkRef::ExtraChunk(idx),
        _ => {
            return Err(Error::InvalidMotion(
                "atlas texture `pixel` is not a resource chunk",
            ));
        }
    };

    Ok(AtlasRef {
        name: name.to_owned(),
        width,
        height,
        truncated_width,
        truncated_height,
        format,
        chunk,
        media_index,
    })
}

fn parse_icon_def(
    psb: PsbRef<'_>,
    icon_obj: ObjectRef<'_>,
    atlas_index: u32,
    ids: &NameIds,
    mesh_vertices: &mut Vec<[f32; 2]>,
    mesh_indices: &mut Vec<u32>,
) -> Result<IconDef> {
    let left = get_f32(icon_obj, ids.left)?.unwrap_or(0.0);
    let top = get_f32(icon_obj, ids.top)?.unwrap_or(0.0);
    let width = get_f32(icon_obj, ids.width)?.unwrap_or(0.0);
    let height = get_f32(icon_obj, ids.height)?.unwrap_or(0.0);
    let origin_x = get_f32(icon_obj, ids.origin_x)?.unwrap_or(0.0);
    let origin_y = get_f32(icon_obj, ids.origin_y)?.unwrap_or(0.0);
    let resolution = get_f32(icon_obj, ids.resolution)?.unwrap_or(1.0);
    let attr = get_i64(icon_obj, ids.attr)?.unwrap_or(0) as u32;

    let mesh = match get_obj(icon_obj, ids.mesh)? {
        Some(mobj) => parse_icon_mesh(psb, mobj, ids, mesh_vertices, mesh_indices)?,
        None => None,
    };

    Ok(IconDef {
        atlas_index,
        left,
        top,
        width,
        height,
        origin_x,
        origin_y,
        resolution,
        attr,
        mesh,
    })
}

/// Parses `icon.mesh` (`vertices`, `tristrip`, `meshMatrix`) from PSB v4 `extra_chunks`
/// (`sub_140527b40` and `sub_140503a6a`) and expands triangle strips into triangle-list indices.
fn parse_icon_mesh(
    psb: PsbRef<'_>,
    mobj: ObjectRef<'_>,
    ids: &NameIds,
    mesh_vertices: &mut Vec<[f32; 2]>,
    mesh_indices: &mut Vec<u32>,
) -> Result<Option<IconMesh>> {
    let Some(vbytes) = get_chunk_bytes(psb, mobj, ids.vertices)? else {
        return Ok(None);
    };
    let Some(tbytes) = get_chunk_bytes(psb, mobj, ids.tristrip)? else {
        return Ok(None);
    };
    if vbytes.len() < 8 || tbytes.len() < 12 {
        return Ok(None);
    }

    let vert_start = mesh_vertices.len() as u32;
    let vert_count = vbytes.len() / 8;
    mesh_vertices.reserve(vert_count);
    for pair in vbytes.chunks_exact(8) {
        let x = f32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]);
        let y = f32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]);
        mesh_vertices.push([x, y]);
    }

    // Expand `tristrip` (`u32` LE indices) into triangle list, skipping degenerate triangles and
    // alternating winding on odd triangles.
    let idx_start = mesh_indices.len() as u32;
    let strip_len = tbytes.len() / 4;
    if strip_len >= 3 {
        mesh_indices.reserve((strip_len - 2) * 3);
        let read_idx = |k: usize| -> u32 {
            let o = k * 4;
            u32::from_le_bytes([tbytes[o], tbytes[o + 1], tbytes[o + 2], tbytes[o + 3]])
        };
        let vcount_u32 = vert_count as u32;
        let mut i0 = read_idx(0);
        let mut i1 = read_idx(1);
        for k in 2..strip_len {
            let i2 = read_idx(k);
            if i0 < vcount_u32
                && i1 < vcount_u32
                && i2 < vcount_u32
                && i0 != i1
                && i1 != i2
                && i0 != i2
            {
                if (k & 1) == 0 {
                    mesh_indices.push(i0);
                    mesh_indices.push(i1);
                    mesh_indices.push(i2);
                } else {
                    mesh_indices.push(i0);
                    mesh_indices.push(i2);
                    mesh_indices.push(i1);
                }
            }
            i0 = i1;
            i1 = i2;
        }
    }
    let idx_len = (mesh_indices.len() as u32) - idx_start;
    if idx_len == 0 {
        mesh_vertices.truncate(vert_start as usize);
        return Ok(None);
    }

    // `meshMatrix` is 6 LE f32s stored in column-major order `[m00, m10, m01, m11, tx, ty]`
    // transposed into row-major `[m00, m01, tx, m10, m11, ty]` in `sub_140527b40`.
    let matrix = match get_chunk_bytes(psb, mobj, ids.mesh_matrix)? {
        Some(mb) if mb.len() >= 24 => {
            let f = |i: usize| {
                let o = i * 4;
                f32::from_le_bytes([mb[o], mb[o + 1], mb[o + 2], mb[o + 3]])
            };
            [f(0), f(2), f(4), f(1), f(3), f(5)]
        }
        _ => [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    };

    Ok(Some(IconMesh {
        vertices: RangeU32::new(vert_start, vert_count as u32),
        indices: RangeU32::new(idx_start, idx_len),
        matrix,
    }))
}

fn parse_coord_path(cp_obj: ObjectRef<'_>, ids: &NameIds) -> Result<Option<CoordPath>> {
    let (Some(ValueRef::List(tl)), Some(ValueRef::List(xl)), Some(ValueRef::List(yl))) = (
        get_val(cp_obj, ids.t)?,
        get_val(cp_obj, ids.x)?,
        get_val(cp_obj, ids.y)?,
    ) else {
        return Ok(None);
    };
    if tl.len() < 2 || xl.len() < 4 || yl.len() < 4 {
        return Ok(None);
    }
    let mut t = Vec::with_capacity(tl.len());
    for item in tl.iter() {
        t.push(val_to_f32(item?).unwrap_or(0.0));
    }
    let mut x = Vec::with_capacity(xl.len());
    for item in xl.iter() {
        x.push(val_to_f32(item?).unwrap_or(0.0));
    }
    let mut y = Vec::with_capacity(yl.len());
    for item in yl.iter() {
        y.push(val_to_f32(item?).unwrap_or(0.0));
    }
    Ok(Some(CoordPath { t, x, y }))
}

fn parse_emote_metadata(meta: ObjectRef<'_>) -> Result<EmoteMetadata> {
    let version = meta.get("version")?.and_then(val_to_f32).unwrap_or(1.0);
    let format = meta
        .get("format")?
        .and_then(|v| v.as_str())
        .unwrap_or("emote")
        .to_owned();
    let (base_chara, base_motion) = match meta.get("base")?.and_then(|v| v.as_object()) {
        Some(base) => (
            base.get("chara")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned(),
            base.get("motion")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned(),
        ),
        None => (String::new(), String::new()),
    };
    let scale = meta.get("scale")?.and_then(val_to_f32).unwrap_or(1.0);
    let mirror = meta.get("mirror")?.and_then(val_to_bool).unwrap_or(false);

    // `variableList` (`sub_1402c95b0`).
    let mut variables = Vec::new();
    if let Some(ValueRef::List(vlist)) = meta.get("variableList")? {
        variables.reserve(vlist.len());
        for item in vlist.iter() {
            if let ValueRef::Object(vobj) = item? {
                let label = vobj
                    .get("label")?
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let mut presets = Vec::new();
                if let Some(ValueRef::List(fl)) = vobj.get("frameList")? {
                    presets.reserve(fl.len());
                    for fitem in fl.iter() {
                        if let ValueRef::Object(fobj) = fitem? {
                            let plabel = fobj
                                .get("label")?
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_owned();
                            let value = fobj.get("frame")?.and_then(val_to_f32).unwrap_or(0.0);
                            presets.push(EmoteVariablePreset {
                                label: plabel,
                                value,
                            });
                        }
                    }
                }
                variables.push(EmoteVariableDef { label, presets });
            }
        }
    }

    // `timelineControl` (`sub_1402c5d80`, `sub_1402c54a0`).
    let mut timelines = Vec::new();
    let mut dynamics = EmoteDynamics::default();
    if let Some(ValueRef::List(tlist)) = meta.get("timelineControl")? {
        timelines.reserve(tlist.len());
        dynamics.timeline_spans.reserve(tlist.len());
        for item in tlist.iter() {
            if let ValueRef::Object(tobj) = item? {
                let label = tobj
                    .get("label")?
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned();
                let diff = tobj.get("diff")?.and_then(val_to_bool).unwrap_or(false);
                let last_time = tobj.get("lastTime")?.and_then(val_to_f32).unwrap_or(-1.0);
                let loop_begin = tobj.get("loopBegin")?.and_then(val_to_f32).unwrap_or(-1.0);
                let loop_end = tobj.get("loopEnd")?.and_then(val_to_f32).unwrap_or(-1.0);
                let loop_time = tobj
                    .get("loopTime")?
                    .and_then(val_to_f32)
                    .unwrap_or(loop_begin);

                let track_start = dynamics.timeline_tracks.len() as u32;
                if let Some(ValueRef::List(vlist)) = tobj.get("variableList")? {
                    dynamics.timeline_tracks.reserve(vlist.len());
                    for vitem in vlist.iter() {
                        let ValueRef::Object(vobj) = vitem? else {
                            continue;
                        };
                        let vlabel = vobj.get("label")?.and_then(|v| v.as_str()).unwrap_or("");
                        let kf_start = dynamics.timeline_keyframes.len() as u32;
                        if let Some(ValueRef::List(flist)) = vobj.get("frameList")? {
                            dynamics.timeline_keyframes.reserve(flist.len());
                            for fitem in flist.iter() {
                                let ValueRef::Object(fobj) = fitem? else {
                                    continue;
                                };
                                let time = fobj.get("time")?.and_then(val_to_f32).unwrap_or(0.0);
                                let ftype = fobj.get("type")?.and_then(val_to_i32).unwrap_or(0);
                                let (empty, value, easing) = if ftype == 0 {
                                    (true, 0.0, 0.0)
                                } else if let Some(ValueRef::Object(cobj)) = fobj.get("content")? {
                                    (
                                        false,
                                        cobj.get("value")?.and_then(val_to_f32).unwrap_or(0.0),
                                        cobj.get("easing")?.and_then(val_to_f32).unwrap_or(0.0),
                                    )
                                } else {
                                    (false, 0.0, 0.0)
                                };
                                dynamics.timeline_keyframes.push(EmoteTimelineKeyframe {
                                    time,
                                    empty,
                                    value,
                                    easing,
                                });
                            }
                        }
                        let kf_len = (dynamics.timeline_keyframes.len() as u32) - kf_start;
                        dynamics.timeline_tracks.push(EmoteTimelineTrack {
                            label: vlabel.to_owned(),
                            keyframes: RangeU32::new(kf_start, kf_len),
                        });
                    }
                }
                let track_len = (dynamics.timeline_tracks.len() as u32) - track_start;
                let normalized_label = normalize_emote_label(&label);
                dynamics.timeline_spans.push(EmoteTimelineSpan {
                    loop_begin,
                    loop_end,
                    tracks: RangeU32::new(track_start, track_len),
                    normalized_label,
                });
                timelines.push(EmoteTimelineDef {
                    label,
                    diff,
                    last_time,
                    loop_time,
                });
            }
        }
    }

    // `selectorControl` (`sub_1402c82e0`) and `customSelectorList` (`sub_1402bc5a0`).
    let mut selectors = Vec::new();
    parse_emote_selector_list(meta, "selectorControl", &mut selectors)?;
    parse_emote_selector_list(meta, "customSelectorList", &mut selectors)?;

    // Phase-2 live dynamics controllers (`sub_1402c7c80` & `sub_1402e6e30`).
    parse_emote_dynamics(meta, &mut dynamics)?;

    let list_count = |key: &str| -> Result<u16> {
        Ok(match meta.get(key)? {
            Some(ValueRef::List(l)) => l.len().min(u16::MAX as usize) as u16,
            _ => 0,
        })
    };

    let velvety = VelvetyInventory {
        has_common_params: matches!(meta.get("velvetyCommonParams")?, Some(ValueRef::Object(_))),
        catenary_count: list_count("velvetyCatenaryControl")?,
        jelly_count: list_count("velvetyJellyControl")?,
        stretch_count: list_count("velvetyStretchControl")?,
        string_count: list_count("velvetyStringControl")?,
        bloom_count: list_count("velvetyBloomControl")?,
        wind_count: list_count("velvetyEmbedWindControl")?,
        sync_count: list_count("velvetySynchronizeControl")?,
    };

    Ok(EmoteMetadata {
        version,
        format,
        base_chara,
        base_motion,
        scale,
        mirror,
        variables,
        timelines,
        selectors,
        blink_param_count: list_count("blinkParameter")?,
        mouth_control_count: list_count("mouthControl")?,
        eye_control_count: list_count("eyeControl")?,
        eyebrow_control_count: list_count("eyebrowControl")?,
        hair_control_count: list_count("hairControl")?,
        bust_control_count: list_count("bustControl")?,
        parts_control_count: list_count("partsControl")?,
        velvety,
        dynamics,
    })
}

fn parse_emote_dynamics(meta: ObjectRef<'_>, out: &mut EmoteDynamics) -> Result<()> {
    // `transitionControl` (`sub_1402c91d0`).
    if let Some(ValueRef::List(list)) = meta.get("transitionControl")? {
        out.transitions.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            if !obj.get("enabled")?.and_then(val_to_bool).unwrap_or(false) {
                continue;
            }
            if let Some(label) = obj.get("label")?.and_then(|v| v.as_str())
                && !label.is_empty()
            {
                out.transitions.push(label.to_owned());
            }
        }
    }

    // `clampControl` (`sub_1402c2f90`).
    if let Some(ValueRef::List(list)) = meta.get("clampControl")? {
        out.clamps.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            if !obj.get("enabled")?.and_then(val_to_bool).unwrap_or(false) {
                continue;
            }
            let var_lr = obj
                .get("var_lr")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            let var_ud = obj
                .get("var_ud")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            if var_lr.is_empty() || var_ud.is_empty() {
                continue;
            }
            out.clamps.push(ClampControlDef {
                label: obj
                    .get("label")?
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned(),
                var_lr,
                var_ud,
                min: obj.get("min")?.and_then(val_to_f32).unwrap_or(-100.0),
                max: obj.get("max")?.and_then(val_to_f32).unwrap_or(100.0),
                clamp_type: ClampType::from_raw(obj.get("type")?.and_then(val_to_i32).unwrap_or(0)),
            });
        }
    }

    // `immediateControl` + `instantVariableList`.
    if let Some(ValueRef::List(list)) = meta.get("immediateControl")? {
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            if !obj.get("enabled")?.and_then(val_to_bool).unwrap_or(false) {
                continue;
            }
            if let Some(label) = obj.get("label")?.and_then(|v| v.as_str())
                && !label.is_empty()
                && !out.immediate_vars.iter().any(|s| s == label)
            {
                out.immediate_vars.push(label.to_owned());
            }
        }
    }
    if let Some(ValueRef::List(list)) = meta.get("instantVariableList")? {
        for item in list.iter() {
            if let ValueRef::String(label) = item?
                && !label.is_empty()
                && !out.immediate_vars.iter().any(|s| s == label)
            {
                out.immediate_vars.push(label.to_owned());
            }
        }
    }

    // `blinkParameter` (`sub_1402c16b0`, converts seconds -> 60 Hz frames via `* 60.0`).
    if let Some(ValueRef::List(list)) = meta.get("blinkParameter")? {
        out.blink_params.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            let id = obj
                .get("id")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            let label = obj
                .get("label")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            out.blink_params.push(BlinkParamDef {
                id,
                label,
                interval_min_frames: obj
                    .get("intervalMin")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.0)
                    .max(0.0)
                    * 60.0,
                interval_max_frames: obj
                    .get("intervalMax")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.0)
                    .max(0.0)
                    * 60.0,
                close_frames: obj
                    .get("closeTime")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.0)
                    .max(0.0)
                    * 60.0,
                hold_frames: obj
                    .get("holdTime")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.0)
                    .max(0.0)
                    * 60.0,
                open_frames: obj
                    .get("openTime")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.0)
                    .max(0.0)
                    * 60.0,
            });
        }
    }

    // `eyeControl` (`sub_1402c3960`).
    if let Some(ValueRef::List(list)) = meta.get("eyeControl")? {
        out.eye_controls.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            if !obj.get("enabled")?.and_then(val_to_bool).unwrap_or(false) {
                continue;
            }
            out.eye_controls.push(EyeControlDef {
                label: obj
                    .get("label")?
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned(),
                var_l: obj
                    .get("varL")?
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned(),
                var_r: obj
                    .get("varR")?
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned(),
                var_b: obj
                    .get("varB")?
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned(),
                begin_frame: obj.get("beginFrame")?.and_then(val_to_f32).unwrap_or(0.0),
                end_frame: obj.get("endFrame")?.and_then(val_to_f32).unwrap_or(10.0),
                blink_enabled: obj
                    .get("blinkEnabled")?
                    .and_then(val_to_bool)
                    .unwrap_or(true),
                parameter_id: obj
                    .get("parameter")?
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned(),
                blink_interval_min: obj
                    .get("blinkIntervalMin")?
                    .and_then(val_to_f32)
                    .unwrap_or(30.0),
                blink_interval_max: obj
                    .get("blinkIntervalMax")?
                    .and_then(val_to_f32)
                    .unwrap_or(180.0),
                blink_frame_count: obj
                    .get("blinkFrameCount")?
                    .and_then(val_to_f32)
                    .unwrap_or(16.0),
                graph: parse_control_graph(obj)?,
            });
        }
    }

    // `eyebrowControl` (`sub_1402c4980`).
    if let Some(ValueRef::List(list)) = meta.get("eyebrowControl")? {
        out.eyebrow_controls.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            if !obj.get("enabled")?.and_then(val_to_bool).unwrap_or(false) {
                continue;
            }
            out.eyebrow_controls.push(EyebrowControlDef {
                label: obj
                    .get("label")?
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned(),
                begin_frame: obj.get("beginFrame")?.and_then(val_to_f32).unwrap_or(0.0),
                graph: parse_control_graph(obj)?,
            });
        }
    }

    // `mouthControl` (`sub_1402c65d0`).
    if let Some(ValueRef::List(list)) = meta.get("mouthControl")? {
        out.mouth_controls.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            if !obj.get("enabled")?.and_then(val_to_bool).unwrap_or(false) {
                continue;
            }
            out.mouth_controls.push(MouthControlDef {
                label: obj
                    .get("label")?
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned(),
                talk_label: obj
                    .get("talkLabel")?
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_owned(),
                begin_frame: obj.get("beginFrame")?.and_then(val_to_f32).unwrap_or(0.0),
            });
        }
    }

    // `stereovisionControl` (`sub_1402c8da0`).
    if let Some(ValueRef::Object(sobj)) = meta.get("stereovisionControl")?
        && let Some(ValueRef::List(vlist)) = sobj.get("variableMatchList")?
    {
        out.stereovision_vars.reserve(vlist.len());
        for item in vlist.iter() {
            if let ValueRef::String(s) = item? {
                out.stereovision_vars.push(s.to_owned());
            }
        }
    }

    // `velvetyCommonParams` (`sub_1402e6e30`).
    let default_ppm = if let Some(ValueRef::Object(vobj)) = meta.get("velvetyCommonParams")? {
        let ppm = vobj
            .get("ppm")?
            .and_then(val_to_f32)
            .unwrap_or(1500.0)
            .max(1.0);
        let max_depth = vobj
            .get("velvetyPartsMaxDepth")?
            .and_then(val_to_u32)
            .or_else(|| {
                meta.get("velvetyPartsMaxDepth")
                    .ok()
                    .flatten()
                    .and_then(val_to_u32)
            })
            .unwrap_or(1);
        let reference_layer = vobj
            .get("velvetyReferenceLayerName")?
            .and_then(|v| v.as_str())
            .unwrap_or("move_LR")
            .to_owned();
        out.velvety_common = Some(VelvetyCommonParams {
            ppm,
            max_depth,
            reference_layer,
        });
        ppm
    } else {
        1500.0
    };

    // `velvetyPartsTree` (`sub_1402f66a0`).
    if let Some(ValueRef::List(list)) = meta.get("velvetyPartsTree")? {
        out.velvety_parts_tree.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            let uid = obj
                .get("uid")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            if uid.is_empty() {
                continue;
            }
            let label = obj
                .get("label")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            let index = obj.get("index")?.and_then(val_to_u32).unwrap_or(0);
            let src_uids = parse_string_list(obj, "srcUids")?;
            let mut dst_uids = parse_string_list(obj, "dstUids")?;
            // Include recursive `children` UIDs if not already in `dstUids`.
            collect_velvety_children_uids(obj, &mut dst_uids)?;
            out.velvety_parts_tree.push(VelvetyPartNode {
                uid,
                label,
                index,
                src_uids,
                dst_uids,
            });
        }
    }

    // `velvetyStringControl` (`sub_1402ed670`).
    if let Some(ValueRef::List(list)) = meta.get("velvetyStringControl")? {
        out.velvety_strings.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            let uid = obj
                .get("uid")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            if uid.is_empty() {
                continue;
            }
            let mut tresses = Vec::new();
            if let Some(ValueRef::List(tlist)) = obj.get("tresses")? {
                tresses.reserve(tlist.len());
                for titem in tlist.iter() {
                    if let ValueRef::Object(tobj) = titem? {
                        tresses.push(VelvetyStringTress {
                            top_x: tobj.get("topXRate")?.and_then(val_to_f32).unwrap_or(0.5),
                            top_y: tobj.get("topYRate")?.and_then(val_to_f32).unwrap_or(0.0),
                            bottom_x: tobj.get("bottomXRate")?.and_then(val_to_f32).unwrap_or(0.5),
                            bottom_y: tobj.get("bottomYRate")?.and_then(val_to_f32).unwrap_or(1.0),
                        });
                    }
                }
            }
            out.velvety_strings.push(VelvetyStringDef {
                uid,
                ppm: obj
                    .get("ppm")?
                    .and_then(val_to_f32)
                    .unwrap_or(default_ppm)
                    .max(1.0),
                size_h: obj
                    .get("sizeH")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.2)
                    .max(0.01),
                size_v: obj
                    .get("sizeV")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.4)
                    .max(0.01),
                origin_x: obj.get("originX")?.and_then(val_to_f32).unwrap_or(0.5),
                origin_y: obj.get("originY")?.and_then(val_to_f32).unwrap_or(0.5),
                gravity: obj.get("gravity")?.and_then(val_to_f32).unwrap_or(9.8),
                elastic: obj.get("elastic")?.and_then(val_to_f32).unwrap_or(6.0),
                friction_top: obj.get("frictionTop")?.and_then(val_to_f32).unwrap_or(6.0),
                friction_bottom: obj
                    .get("frictionBottom")?
                    .and_then(val_to_f32)
                    .unwrap_or(6.0),
                straightness: obj
                    .get("straightness")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.5)
                    .clamp(0.0, 1.0),
                sensitivity: obj.get("sensitivity")?.and_then(val_to_f32).unwrap_or(1.0),
                speed: obj.get("speed")?.and_then(val_to_f32).unwrap_or(1.0),
                coord_scale_h: obj.get("coordScaleH")?.and_then(val_to_f32).unwrap_or(0.5),
                coord_scale_v: obj.get("coordScaleV")?.and_then(val_to_f32).unwrap_or(1.0),
                default_rot: obj.get("defaultRot")?.and_then(val_to_f32).unwrap_or(0.0),
                default_rot_as_gravity: obj
                    .get("defaultRotAsGravity")?
                    .and_then(val_to_bool)
                    .unwrap_or(true),
                vertical_lock: obj
                    .get("verticalLock")?
                    .and_then(val_to_bool)
                    .unwrap_or(true),
                num_per_meter: obj
                    .get("numPerMeter")?
                    .and_then(val_to_f32)
                    .unwrap_or(10.0)
                    .max(1.0),
                sub_step: obj
                    .get("subStep")?
                    .and_then(val_to_u32)
                    .unwrap_or(1)
                    .clamp(1, 8) as u8,
                speed_variables: parse_string_list(obj, "speedVariables")?,
                tresses,
            });
        }
    }

    // `velvetyJellyControl` (`sub_1402eb260`).
    if let Some(ValueRef::List(list)) = meta.get("velvetyJellyControl")? {
        out.velvety_jellies.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            let uid = obj
                .get("uid")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            if uid.is_empty() {
                continue;
            }
            let mut tresses = Vec::new();
            if let Some(ValueRef::List(tlist)) = obj.get("tresses")? {
                tresses.reserve(tlist.len());
                for titem in tlist.iter() {
                    if let ValueRef::Object(tobj) = titem? {
                        tresses.push(VelvetyJellyTress {
                            x: tobj.get("x")?.and_then(val_to_f32).unwrap_or(0.5),
                            y: tobj.get("y")?.and_then(val_to_f32).unwrap_or(0.5),
                            r: tobj
                                .get("r")?
                                .and_then(val_to_f32)
                                .unwrap_or(0.25)
                                .max(0.02),
                        });
                    }
                }
            }
            out.velvety_jellies.push(VelvetyJellyDef {
                uid,
                ppm: obj
                    .get("ppm")?
                    .and_then(val_to_f32)
                    .unwrap_or(default_ppm)
                    .max(1.0),
                size_h: obj
                    .get("sizeH")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.3)
                    .max(0.01),
                size_v: obj
                    .get("sizeV")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.3)
                    .max(0.01),
                elastic_h: obj.get("elasticH")?.and_then(val_to_f32).unwrap_or(6.0),
                elastic_v: obj.get("elasticV")?.and_then(val_to_f32).unwrap_or(6.0),
                friction: obj.get("friction")?.and_then(val_to_f32).unwrap_or(8.0),
                sensitivity: obj.get("sensitivity")?.and_then(val_to_f32).unwrap_or(1.0),
                speed: obj.get("speed")?.and_then(val_to_f32).unwrap_or(1.0),
                stretch_factor: obj
                    .get("stretchFactor")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.5),
                tilt_factor: obj.get("tiltFactor")?.and_then(val_to_f32).unwrap_or(0.5),
                limit_length_ratio: obj
                    .get("limitLengthRatio")?
                    .and_then(val_to_f32)
                    .unwrap_or(2.0)
                    .max(0.1),
                weight: obj.get("weight")?.and_then(val_to_f32).unwrap_or(1.0),
                coord_scale_h: obj.get("coordScaleH")?.and_then(val_to_f32).unwrap_or(1.0),
                coord_scale_v: obj.get("coordScaleV")?.and_then(val_to_f32).unwrap_or(1.0),
                sub_step: obj
                    .get("subStep")?
                    .and_then(val_to_u32)
                    .unwrap_or(2)
                    .clamp(1, 8) as u8,
                speed_variables: parse_string_list(obj, "speedVariables")?,
                fixes: parse_xy_object_list(obj, "fixes")?,
                tresses,
            });
        }
    }

    // `velvetyBloomControl` (`sub_1402e7270`).
    if let Some(ValueRef::List(list)) = meta.get("velvetyBloomControl")? {
        out.velvety_blooms.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            let uid = obj
                .get("uid")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            if uid.is_empty() {
                continue;
            }
            out.velvety_blooms.push(VelvetyBloomDef {
                uid,
                ppm: obj
                    .get("ppm")?
                    .and_then(val_to_f32)
                    .unwrap_or(default_ppm)
                    .max(1.0),
                size_h: obj
                    .get("sizeH")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.3)
                    .max(0.01),
                size_v: obj
                    .get("sizeV")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.3)
                    .max(0.01),
                center_x: obj.get("centerX")?.and_then(val_to_f32).unwrap_or(0.5),
                center_y: obj.get("centerY")?.and_then(val_to_f32).unwrap_or(0.5),
                elastic: obj.get("elastic")?.and_then(val_to_f32).unwrap_or(6.0),
                friction: obj.get("friction")?.and_then(val_to_f32).unwrap_or(6.0),
                limit_length_ratio: obj
                    .get("limitLengthRatio")?
                    .and_then(val_to_f32)
                    .unwrap_or(2.0)
                    .max(0.1),
                pitch_weight: obj.get("pitchWeight")?.and_then(val_to_f32).unwrap_or(0.5),
                rotate_weight: obj.get("rotateWeight")?.and_then(val_to_f32).unwrap_or(0.5),
                trapezium_weight: obj
                    .get("trapeziumWeight")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.5),
                twist_weight: obj.get("twistWeight")?.and_then(val_to_f32).unwrap_or(0.5),
                speed: obj.get("speed")?.and_then(val_to_f32).unwrap_or(1.0),
                coord_scale_h: obj.get("coordScaleH")?.and_then(val_to_f32).unwrap_or(1.0),
                coord_scale_v: obj.get("coordScaleV")?.and_then(val_to_f32).unwrap_or(1.0),
                sub_step: obj
                    .get("subStep")?
                    .and_then(val_to_u32)
                    .unwrap_or(1)
                    .clamp(1, 8) as u8,
                speed_variables: parse_string_list(obj, "speedVariables")?,
            });
        }
    }

    // `velvetyCatenaryControl` (`sub_1402e8170`).
    if let Some(ValueRef::List(list)) = meta.get("velvetyCatenaryControl")? {
        out.velvety_catenaries.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            let uid = obj
                .get("uid")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            if uid.is_empty() {
                continue;
            }
            let mut points = Vec::new();
            if let Some(ValueRef::List(plist)) = obj.get("points")? {
                let pairs = plist.len() / 2;
                points.reserve(pairs);
                for k in 0..pairs {
                    let x = plist.get(k * 2)?.and_then(val_to_f32).unwrap_or(0.0);
                    let y = plist.get(k * 2 + 1)?.and_then(val_to_f32).unwrap_or(0.0);
                    points.push([x, y]);
                }
            }
            out.velvety_catenaries.push(VelvetyCatenaryDef {
                uid,
                ppm: obj
                    .get("ppm")?
                    .and_then(val_to_f32)
                    .unwrap_or(default_ppm)
                    .max(1.0),
                size_h: obj
                    .get("sizeH")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.5)
                    .max(0.01),
                size_v: obj
                    .get("sizeV")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.5)
                    .max(0.01),
                gravity: obj.get("gravity")?.and_then(val_to_f32).unwrap_or(9.8),
                gravity_direction_deg: obj
                    .get("gravityDirection")?
                    .and_then(val_to_f32)
                    .unwrap_or(90.0),
                elastic: obj.get("elastic")?.and_then(val_to_f32).unwrap_or(6.0),
                friction_top: obj.get("frictionTop")?.and_then(val_to_f32).unwrap_or(6.0),
                friction_bottom: obj
                    .get("frictionBottom")?
                    .and_then(val_to_f32)
                    .unwrap_or(6.0),
                length_ratio: obj.get("lengthRatio")?.and_then(val_to_f32).unwrap_or(1.5),
                bottom_ratio: obj.get("bottomRatio")?.and_then(val_to_f32).unwrap_or(0.5),
                speed: obj.get("speed")?.and_then(val_to_f32).unwrap_or(1.0),
                coord_scale_h: obj.get("coordScaleH")?.and_then(val_to_f32).unwrap_or(1.0),
                coord_scale_v: obj.get("coordScaleV")?.and_then(val_to_f32).unwrap_or(1.0),
                sub_step: obj
                    .get("subStep")?
                    .and_then(val_to_u32)
                    .unwrap_or(1)
                    .clamp(1, 8) as u8,
                speed_variables: parse_string_list(obj, "speedVariables")?,
                fixes: parse_xy_object_list(obj, "fixes")?,
                points,
            });
        }
    }

    // `velvetyStretchControl` (`sub_1402ecc80`).
    if let Some(ValueRef::List(list)) = meta.get("velvetyStretchControl")? {
        out.velvety_stretches.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            let uid = obj
                .get("uid")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            if uid.is_empty() {
                continue;
            }
            out.velvety_stretches.push(VelvetyStretchDef {
                uid,
                ppm: obj
                    .get("ppm")?
                    .and_then(val_to_f32)
                    .unwrap_or(default_ppm)
                    .max(1.0),
                size_h: obj
                    .get("sizeH")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.5)
                    .max(0.01),
                size_v: obj
                    .get("sizeV")?
                    .and_then(val_to_f32)
                    .unwrap_or(0.5)
                    .max(0.01),
                origin_x: obj.get("originX")?.and_then(val_to_f32).unwrap_or(0.5),
                origin_y: obj.get("originY")?.and_then(val_to_f32).unwrap_or(0.5),
                fixes: parse_xy_object_list(obj, "fixes")?,
            });
        }
    }

    // `velvetySynchronizeControl` (`sub_1402ee910`, `sub_140319040`).
    if let Some(ValueRef::List(list)) = meta.get("velvetySynchronizeControl")? {
        out.velvety_syncs.reserve(list.len());
        for item in list.iter() {
            let ValueRef::Object(obj) = item? else {
                continue;
            };
            let uid = obj
                .get("uid")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            let source_uid = obj
                .get("sourceUid")?
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            if uid.is_empty() || source_uid.is_empty() {
                continue;
            }
            out.velvety_syncs.push(VelvetySynchronizeDef {
                uid,
                source_uid,
                weight: obj.get("weight")?.and_then(val_to_f32).unwrap_or(1.0),
                weight_horizontal: obj
                    .get("weightHorizontal")?
                    .and_then(val_to_f32)
                    .unwrap_or(1.0),
                weight_vertical: obj
                    .get("weightVertical")?
                    .and_then(val_to_f32)
                    .unwrap_or(1.0),
                flip_horizontal: obj
                    .get("flipHorizontal")?
                    .and_then(val_to_bool)
                    .unwrap_or(false),
                flip_vertical: obj
                    .get("flipVertical")?
                    .and_then(val_to_bool)
                    .unwrap_or(false),
            });
        }
    }

    Ok(())
}

fn parse_control_graph(obj: ObjectRef<'_>) -> Result<ControlGraphDef> {
    let mut graph = ControlGraphDef::default();
    if let Some(ValueRef::List(elist)) = obj.get("edge")? {
        graph.edges.reserve(elist.len());
        for item in elist.iter() {
            if let ValueRef::List(pair) = item?
                && pair.len() >= 2
            {
                let a = pair.get(0)?.and_then(val_to_f32).unwrap_or(0.0);
                let b = pair.get(1)?.and_then(val_to_f32).unwrap_or(0.0);
                graph.edges.push([a, b]);
            }
        }
    }
    if let Some(ValueRef::List(nlist)) = obj.get("node")? {
        graph.nodes.reserve(nlist.len());
        for item in nlist.iter() {
            if let ValueRef::List(group) = item? {
                let mut vals = Vec::with_capacity(group.len());
                for v in group.iter() {
                    if let Some(f) = val_to_f32(v?) {
                        vals.push(f);
                    }
                }
                if vals.len() >= 2 {
                    graph.nodes.push(vals);
                }
            }
        }
    }
    Ok(graph)
}

fn parse_string_list(obj: ObjectRef<'_>, key: &str) -> Result<Vec<String>> {
    let Some(ValueRef::List(list)) = obj.get(key)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(list.len());
    for item in list.iter() {
        if let ValueRef::String(s) = item?
            && !s.is_empty()
        {
            out.push(s.to_owned());
        }
    }
    Ok(out)
}

fn collect_velvety_children_uids(obj: ObjectRef<'_>, dst_uids: &mut Vec<String>) -> Result<()> {
    let Some(ValueRef::List(children)) = obj.get("children")? else {
        return Ok(());
    };
    for child in children.iter() {
        let ValueRef::Object(cobj) = child? else {
            continue;
        };
        if let Some(uid) = cobj.get("uid")?.and_then(|v| v.as_str())
            && !uid.is_empty()
            && !dst_uids.iter().any(|u| u == uid)
        {
            dst_uids.push(uid.to_owned());
        }
        collect_velvety_children_uids(cobj, dst_uids)?;
    }
    Ok(())
}

fn parse_xy_object_list(obj: ObjectRef<'_>, key: &str) -> Result<Vec<[f32; 2]>> {
    let Some(ValueRef::List(list)) = obj.get(key)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(list.len());
    for item in list.iter() {
        if let ValueRef::Object(pt) = item? {
            let x = pt.get("x")?.and_then(val_to_f32).unwrap_or(0.5);
            let y = pt.get("y")?.and_then(val_to_f32).unwrap_or(0.5);
            out.push([x, y]);
        }
    }
    Ok(out)
}

fn parse_emote_selector_list(
    meta: ObjectRef<'_>,
    key: &str,
    out: &mut Vec<EmoteSelectorControl>,
) -> Result<()> {
    let Some(ValueRef::List(slist)) = meta.get(key)? else {
        return Ok(());
    };
    out.reserve(slist.len());
    for item in slist.iter() {
        let ValueRef::Object(sobj) = item? else {
            continue;
        };
        if !sobj.get("enabled")?.and_then(val_to_bool).unwrap_or(false) {
            continue;
        }
        let input_var = sobj
            .get("label")?
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_owned();
        let mut options: Vec<EmoteSelectorOption> = Vec::new();
        let mut min_value = i32::MAX;
        let mut max_value = i32::MIN;

        if let Some(ValueRef::List(olist)) = sobj.get("optionList")? {
            options.reserve(olist.len());
            for (opt_idx, oitem) in olist.iter().enumerate() {
                let ValueRef::Object(oobj) = oitem? else {
                    continue;
                };
                let target_var = oobj.get("label")?.and_then(|v| v.as_str()).unwrap_or("");
                let idx_i32 = opt_idx as i32;
                let lower = oobj.get("lower")?.and_then(val_to_i32).unwrap_or(idx_i32);
                let upper = oobj.get("upper")?.and_then(val_to_i32).unwrap_or(idx_i32);
                min_value = min_value.min(lower);
                max_value = max_value.max(upper);
                let range = EmoteSelectorRange { lower, upper };

                if let Some(existing) = options.iter_mut().find(|o| o.target_var == target_var) {
                    existing.ranges.push(range);
                } else {
                    let off_value = oobj.get("offValue")?.and_then(val_to_f32).unwrap_or(0.0);
                    let on_value = oobj.get("onValue")?.and_then(val_to_f32).unwrap_or(0.0);
                    let immediate = oobj.get("imm")?.and_then(val_to_bool).unwrap_or(false);
                    options.push(EmoteSelectorOption {
                        target_var: target_var.to_owned(),
                        off_value,
                        on_value,
                        immediate,
                        ranges: vec![range],
                    });
                }
            }
        }

        out.push(EmoteSelectorControl {
            input_var,
            min_value,
            max_value,
            options,
        });
    }
    Ok(())
}

#[inline]
fn get_val<'a>(obj: ObjectRef<'a>, id: Option<u32>) -> Result<Option<ValueRef<'a>>> {
    match id {
        Some(name_id) => Ok(obj.get_by_name_id(name_id)?),
        None => Ok(None),
    }
}

#[inline]
fn get_obj<'a>(obj: ObjectRef<'a>, id: Option<u32>) -> Result<Option<ObjectRef<'a>>> {
    Ok(get_val(obj, id)?.and_then(|v| v.as_object()))
}

#[inline]
fn get_str<'a>(obj: ObjectRef<'a>, id: Option<u32>) -> Result<Option<&'a str>> {
    Ok(get_val(obj, id)?.and_then(|v| v.as_str()))
}

#[inline]
fn get_i64(obj: ObjectRef<'_>, id: Option<u32>) -> Result<Option<i64>> {
    Ok(get_val(obj, id)?.and_then(|v| match v {
        ValueRef::Int(i) => Some(i),
        ValueRef::Bool(b) => Some(i64::from(b)),
        _ => None,
    }))
}

#[inline]
fn get_u32(obj: ObjectRef<'_>, id: Option<u32>) -> Result<Option<u32>> {
    Ok(get_val(obj, id)?.and_then(val_to_u32))
}

#[inline]
fn get_f32(obj: ObjectRef<'_>, id: Option<u32>) -> Result<Option<f32>> {
    Ok(get_val(obj, id)?.and_then(val_to_f32))
}

#[inline]
fn get_bool_or_int(obj: ObjectRef<'_>, id: Option<u32>) -> Result<Option<bool>> {
    Ok(get_val(obj, id)?.and_then(val_to_bool))
}

#[inline]
fn get_chunk_bytes<'a>(
    psb: PsbRef<'a>,
    obj: ObjectRef<'a>,
    id: Option<u32>,
) -> Result<Option<&'a [u8]>> {
    match get_val(obj, id)? {
        Some(ValueRef::ExtraResource(idx)) => Ok(Some(psb.get_extra_chunk(idx)?)),
        Some(ValueRef::Resource(idx)) => Ok(Some(psb.get_chunk(idx)?)),
        _ => Ok(None),
    }
}

#[inline]
fn val_to_f32(v: ValueRef<'_>) -> Option<f32> {
    match v {
        ValueRef::Float(f) => Some(f),
        ValueRef::Double(d) => Some(d as f32),
        ValueRef::Int(i) => Some(i as f32),
        _ => None,
    }
}

#[inline]
fn val_to_u32(v: ValueRef<'_>) -> Option<u32> {
    match v {
        ValueRef::Int(i) => u32::try_from(i).ok(),
        ValueRef::Float(f) if f.is_finite() && f >= 0.0 && f <= u32::MAX as f32 => {
            Some(f.round() as u32)
        }
        ValueRef::Double(d) if d.is_finite() && d >= 0.0 && d <= u32::MAX as f64 => {
            Some(d.round() as u32)
        }
        _ => None,
    }
}

#[inline]
fn val_to_i32(v: ValueRef<'_>) -> Option<i32> {
    match v {
        ValueRef::Int(i) => i32::try_from(i).ok(),
        ValueRef::Float(f) if f.is_finite() => Some(f.round() as i32),
        ValueRef::Double(d) if d.is_finite() => Some(d.round() as i32),
        _ => None,
    }
}

#[inline]
fn val_to_bool(v: ValueRef<'_>) -> Option<bool> {
    match v {
        ValueRef::Bool(b) => Some(b),
        ValueRef::Int(i) => Some(i != 0),
        _ => None,
    }
}
