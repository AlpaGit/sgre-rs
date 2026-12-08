//! M2LIB `Motion` (`0x1402799f0`), `MotionLayerSetter` (`0x14027ef50`),
//! `MotionLayerGetter` (`0x14027e0c0`), and `Emote` (`0x1402afef0`) native classes.
//!
//! Loads real PSB motion/E-mote metadata (character names, motion clips, `lastTime`, `loopTime`,
//! layer names, screen size) via `m2-archive::PsbRef` and records all active timelines, variables,
//! and playback state in the headless [`SceneGraph`].

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::{Rc, Weak};
use std::sync::Arc;

use m2_archive::{PsbRef, ValueRef};
use m2_motion::{MotionPlayer, ShapeType};
use m2_squirrel::{ClassRef, NativeClassBuilder, SqClass, SqString, Table, Value, Vm};

use crate::motion_runtime::{
    MotionLayerOverride, evaluate_motion_bounds, evaluate_motion_layer, evaluated_layer_rect,
    motion_contains, motion_layer_contains, motion_layer_contains_area,
};
use crate::native::graphics::layer_id_of;
use crate::psb_bridge::{PsbObjectData, PsbValueData};
use crate::scene::{
    EmoteNode, HostEvent, MotionClipMeta, MotionLayerMeta, MotionNode, MotionResourceMeta,
    SceneGraph,
};
use crate::tween::{TweenTarget, TweenValue};
use crate::vfs::Vfs;

/// Parses real M2LIB motion PSB metadata (`motion/*.psb`) without copying the PSB buffer.
pub fn parse_motion_psb_meta(bytes: &[u8], path: &str) -> Option<MotionResourceMeta> {
    let psb = PsbRef::parse(bytes).ok()?;
    let root = psb.root_object().ok()?;

    let mut meta = MotionResourceMeta {
        path: path.to_owned(),
        screen_width: 1920,
        screen_height: 1080,
        ..MotionResourceMeta::default()
    };

    if let Ok(Some(ValueRef::Object(md))) = root.get("metadata") {
        if let Ok(Some(w)) = md.get("screenWidth").map(|o| o.and_then(|v| v.as_u64())) {
            if w > 0 {
                meta.screen_width = w as u32;
            }
        }
        if let Ok(Some(h)) = md.get("screenHeight").map(|o| o.and_then(|v| v.as_u64())) {
            if h > 0 {
                meta.screen_height = h as u32;
            }
        }
    }

    // M2LIB motion PSB stores characters under `objectChildren` or `object`.
    let objects_opt = root
        .get("objectChildren")
        .ok()
        .flatten()
        .and_then(|v| v.as_object())
        .or_else(|| {
            root.get("object")
                .ok()
                .flatten()
                .and_then(|v| v.as_object())
        });

    if let Some(objects) = objects_opt {
        let _ = objects.for_each_entry(|chara_name, chara_val| {
            meta.chara_names.push(chara_name.to_owned());
            let mut clips = BTreeMap::new();
            if let Some(chara_obj) = chara_val.as_object() {
                if let Ok(Some(ValueRef::Object(motions))) = chara_obj.get("motion") {
                    let _ = motions.for_each_entry(|mname, mval| {
                        let mut clip = MotionClipMeta {
                            last_time: 60.0,
                            loop_time: -1.0,
                            layer_names: Vec::new(),
                            layers: BTreeMap::new(),
                        };
                        if let Some(mobj) = mval.as_object() {
                            if let Ok(Some(lt)) = mobj.get("lastTime") {
                                if let Some(v) =
                                    lt.as_f64().or_else(|| lt.as_i64().map(|i| i as f64))
                                {
                                    clip.last_time = v as f32;
                                }
                            }
                            if let Ok(Some(lo)) = mobj.get("loopTime") {
                                if let Some(v) =
                                    lo.as_f64().or_else(|| lo.as_i64().map(|i| i as f64))
                                {
                                    clip.loop_time = v as f32;
                                }
                            }
                            if let Ok(Some(ValueRef::List(layers))) = mobj.get("layer") {
                                collect_motion_layers(layers, 0, &mut clip);
                            }
                        }
                        clips.insert(mname.to_owned(), clip);
                        Ok(())
                    });
                }
            }
            meta.chara_motions.insert(chara_name.to_owned(), clips);
            Ok(())
        });
    }

    Some(meta)
}

struct MotionHandle {
    id: u64,
    scene: Weak<RefCell<SceneGraph>>,
    flip_x: bool,
    flip_y: bool,
    slant_x: f32,
    slant_y: f32,
    color_weight: f32,
    emissive: i32,
    ignore_ambient: bool,
    ambient_factor: f32,
    mesh_div: f32,
    indep_inherit: bool,
    coordinate: i32,
    transform_order: i32,
    event_enabled: bool,
}

impl Drop for MotionHandle {
    fn drop(&mut self) {
        if let Some(sc) = self.scene.upgrade()
            && let Ok(mut sg) = sc.try_borrow_mut()
        {
            sg.motions.remove(&self.id);
            sg.stop_tweens(self.id);
        }
    }
}

struct SetterGetterState {
    motion_id: Option<u64>,
    layer_name: String,
    layer_type: i32,
    shape_type: i32,
    parent_layer_id: Option<u64>,
    sub_motion: Option<Value>,
    visible: bool,
    branch_visible: bool,
    left: f32,
    top: f32,
    width: f32,
    height: f32,
    flip_x: bool,
    flip_y: bool,
    zoom_x: f32,
    zoom_y: f32,
    slant_x: f32,
    slant_y: f32,
    angle_deg: f32,
    opacity: f32,
}

impl Default for SetterGetterState {
    fn default() -> Self {
        Self {
            motion_id: None,
            layer_name: String::new(),
            layer_type: 0,
            shape_type: 2,
            parent_layer_id: None,
            sub_motion: None,
            visible: true,
            branch_visible: true,
            left: 0.0,
            top: 0.0,
            width: 1280.0,
            height: 240.0,
            flip_x: false,
            flip_y: false,
            zoom_x: 1.0,
            zoom_y: 1.0,
            slant_x: 0.0,
            slant_y: 0.0,
            angle_deg: 0.0,
            opacity: 1.0,
        }
    }
}

struct EmoteHandle {
    id: u64,
    scene: Weak<RefCell<SceneGraph>>,
    owner_val: Value,
    queuing: bool,
    mesh_div: f32,
    velvety_limit: f32,
    hair_scale: f32,
    parts_scale: f32,
    bust_scale: f32,
    mirror: bool,
    blink_enabled: bool,
}

impl Drop for EmoteHandle {
    fn drop(&mut self) {
        if let Some(sc) = self.scene.upgrade()
            && let Ok(mut sg) = sc.try_borrow_mut()
        {
            sg.emotes.remove(&self.id);
            sg.stop_tweens(self.id);
        }
    }
}

/// Registers `Motion`, `MotionLayerSetter`, `MotionLayerGetter`, `Emote`, `MOTION`, and `EMOTE`.
pub fn register_motion_classes(vm: &mut Vm, scene: Rc<RefCell<SceneGraph>>, vfs: Rc<RefCell<Vfs>>) {
    // 1. `MOTION` constant table (`0x1402799f0`)
    let m_const = Table::with_capacity_ref(32);
    {
        let mut t = m_const.borrow_mut();
        t.insert_str("FORCE", Value::Int(0));
        t.insert_str("CHAIN", Value::Int(1));
        t.insert_str("AS_CAN", Value::Int(2));
        t.insert_str("JOIN", Value::Int(3));
        t.insert_str("STEALTH", Value::Int(4));
        t.insert_str("DELAY1", Value::Int(16));
        t.insert_str("DELAY2", Value::Int(32));
        t.insert_str("TRANFORM_FLIP", Value::Int(0));
        t.insert_str("TRANFORM_ZOOM", Value::Int(1));
        t.insert_str("TRANFORM_SLANT", Value::Int(2));
        t.insert_str("TRANFORM_ANGLE", Value::Int(3));
        // Verified at `sgre_steam.exe` `0x14027db8c..0x14027dc9a`:
        // OBJ=0, SHAPE=1, LAYOUT=2, MOTION=3, PARTICLE=4, CAMERA=5.
        t.insert_str("LAYER_TYPE_OBJ", Value::Int(0));
        t.insert_str("LAYER_TYPE_SHAPE", Value::Int(1));
        t.insert_str("LAYER_TYPE_LAYOUT", Value::Int(2));
        t.insert_str("LAYER_TYPE_MOTION", Value::Int(3));
        t.insert_str("LAYER_TYPE_PARTICLE", Value::Int(4));
        t.insert_str("LAYER_TYPE_CAMERA", Value::Int(5));
        t.insert_str("LAYER_TYPE_MODEL", Value::Int(6));
        t.insert_str("LAYER_TYPE_CLIP", Value::Int(7));
        t.insert_str("LAYER_TYPE_TEXT", Value::Int(8));
        t.insert_str("LAYER_TYPE_ANCHOR", Value::Int(9));
        t.insert_str("COORDINATE_RECUTANGULAR_XY", Value::Int(0));
        t.insert_str("COORDINATE_RECUTANGULAR_XZ", Value::Int(1));
        t.insert_str("SHAPE_TYPE_POINT", Value::Int(0));
        t.insert_str("SHAPE_TYPE_CIRCLE", Value::Int(1));
        t.insert_str("SHAPE_TYPE_RECT", Value::Int(2));
        t.insert_str("SHAPE_TYPE_QUAD", Value::Int(3));
        t.insert_str("COLOR_FILTER_NONE", Value::Int(0));
        t.insert_str("COLOR_FILTER_BLEND", Value::Int(1));
        t.insert_str("COLOR_FILTER_ADD", Value::Int(2));
        t.insert_str("COLOR_FILTER_SUBTRACT", Value::Int(3));
        t.insert_str("COLOR_FILTER_NEGATE", Value::Int(4));
        t.insert_str("BACK", Value::Int(0));
        t.insert_str("FORE", Value::Int(1));
        t.insert_str("APPEND", Value::Int(2));
        t.insert_str("INSERT", Value::Int(3));
    }
    vm.const_table()
        .borrow_mut()
        .insert_str("MOTION", Value::Table(Rc::clone(&m_const)));
    vm.set_global("MOTION", Value::Table(m_const));

    // 2. `EMOTE` constant table (`0x1402afef0`)
    let e_const = Table::with_capacity_ref(16);
    {
        let mut t = e_const.borrow_mut();
        t.insert_str("MOTION_PLAY_PARALLEL", Value::Int(1));
        t.insert_str("MOTION_PLAY_DIFFERENCE", Value::Int(2));
        t.insert_str("TIMELINE_PLAY_PARALLEL", Value::Int(1));
        t.insert_str("TIMELINE_PLAY_DIFFERENCE", Value::Int(2));
        t.insert_str("COORDINATE_SYSTEM_MODE_PIXELS", Value::Int(0));
        t.insert_str("COORDINATE_SYSTEM_MODE_METERS", Value::Int(1));
        t.insert_str("TRANSFORM_ALIGNMENT_ORIGIN", Value::Int(0));
        t.insert_str("TRANSFORM_ALIGNMENT_TOP", Value::Int(1));
        t.insert_str("TRANSFORM_ALIGNMENT_BOTTOM", Value::Int(2));
        t.insert_str("TRANSFORM_ALIGNMENT_CENTER", Value::Int(3));
        t.insert_str("TRANSFORM_ALIGNMENT_BUST", Value::Int(4));
        t.insert_str("TRANSFORM_ALIGNMENT_MOUTH", Value::Int(5));
        t.insert_str("TRANSFORM_ALIGNMENT_EYE", Value::Int(6));
    }
    vm.const_table()
        .borrow_mut()
        .insert_str("EMOTE", Value::Table(Rc::clone(&e_const)));
    vm.set_global("EMOTE", Value::Table(e_const));

    let motion_cls_slot: Rc<RefCell<Option<ClassRef>>> = Rc::new(RefCell::new(None));
    let setter_cls = build_setter_class(Rc::clone(&scene));
    let getter_cls = build_getter_class(Rc::clone(&scene), Rc::clone(&motion_cls_slot));
    let motion_cls = build_motion_class(
        Rc::clone(&scene),
        Rc::clone(&vfs),
        Rc::clone(&setter_cls),
        Rc::clone(&getter_cls),
        motion_cls_slot,
    );
    let emote_cls = build_emote_class(scene, vfs);

    vm.register_class("MotionLayerSetter", setter_cls);
    vm.register_class("MotionLayerGetter", getter_cls);
    vm.register_class("Motion", motion_cls);
    vm.register_class("Emote", emote_cls);
}

fn update_override(
    this: &Value,
    scene: &Rc<RefCell<SceneGraph>>,
    f_state: impl FnOnce(&mut SetterGetterState),
    f_ov: impl FnOnce(&mut MotionLayerOverride),
) {
    let binding = this.as_instance().and_then(|i| {
        let mut g = i.borrow_mut();
        let st = g.userdata_mut::<SetterGetterState>()?;
        f_state(st);
        st.motion_id.map(|mid| (mid, st.layer_name.clone()))
    });
    if let Some((mid, lname)) = binding {
        if !lname.is_empty() {
            if let Some(m) = scene.borrow_mut().motions.get_mut(&mid) {
                let ov = m.layer_overrides.entry(lname).or_default();
                f_ov(ov);
                m.eval_rev = m.eval_rev.wrapping_add(1);
            }
        }
    }
}

fn eval_getter_state(
    this: &Value,
    scene: &Rc<RefCell<SceneGraph>>,
) -> Option<crate::motion_runtime::EvaluatedLayerState> {
    let (mid, lname) = this.as_instance().and_then(|i| {
        let g = i.borrow();
        let st = g.userdata_ref::<SetterGetterState>()?;
        Some((st.motion_id?, st.layer_name.clone()))
    })?;
    let sg = scene.borrow();
    let m = sg.motions.get(&mid)?;
    let parent_off = sg.layer_world_offset(m.layer_id.or(m.owner_id));
    evaluate_motion_layer(m, parent_off, &lname)
}

fn build_setter_class(scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let s = || Rc::clone(&scene);
    NativeClassBuilder::new()
        .userdata(SetterGetterState::default)
        .method("constructor", |_, _| Ok(Value::Null))
        .method("setVisible", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                update_override(args.this(vm), &sc, |st| st.visible = b, |ov| ov.visible = b);
                Ok(Value::Null)
            }
        })
        .method("getVisible", |vm, args| {
            Ok(Value::Bool(sg_get(args.this(vm), |s| s.visible, true)))
        })
        .method("setBranchVisible", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| st.branch_visible = b,
                    |ov| ov.branch_visible = b,
                );
                Ok(Value::Null)
            }
        })
        .method("getBranchVisible", |vm, args| {
            Ok(Value::Bool(sg_get(
                args.this(vm),
                |s| s.branch_visible,
                true,
            )))
        })
        .method("setCoord", {
            let sc = s();
            move |vm, args| {
                let x = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let y = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| {
                        st.left = x;
                        st.top = y;
                    },
                    |ov| ov.coord_offset = [x, y],
                );
                Ok(Value::Null)
            }
        })
        .method("setLeft", {
            let sc = s();
            move |vm, args| {
                let x = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| st.left = x,
                    |ov| ov.coord_offset[0] = x,
                );
                Ok(Value::Null)
            }
        })
        .method("getLeft", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.left, 0.0)))
        })
        .method("setTop", {
            let sc = s();
            move |vm, args| {
                let y = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| st.top = y,
                    |ov| ov.coord_offset[1] = y,
                );
                Ok(Value::Null)
            }
        })
        .method("getTop", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.top, 0.0)))
        })
        .method("setFlip", {
            let sc = s();
            move |vm, args| {
                let fx = args.bool(vm, 0);
                let fy = args.bool(vm, 1);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| {
                        st.flip_x = fx;
                        st.flip_y = fy;
                    },
                    |ov| ov.flip_xor = [fx, fy],
                );
                Ok(Value::Null)
            }
        })
        .method("setFlipX", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| st.flip_x = b,
                    |ov| ov.flip_xor[0] = b,
                );
                Ok(Value::Null)
            }
        })
        .method("setFlipY", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| st.flip_y = b,
                    |ov| ov.flip_xor[1] = b,
                );
                Ok(Value::Null)
            }
        })
        .method("getFlipX", |vm, args| {
            Ok(Value::Bool(sg_get(args.this(vm), |s| s.flip_x, false)))
        })
        .method("getFlipY", |vm, args| {
            Ok(Value::Bool(sg_get(args.this(vm), |s| s.flip_y, false)))
        })
        .method("setZoom", {
            let sc = s();
            move |vm, args| {
                let zx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let zy = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(zx);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| {
                        st.zoom_x = zx;
                        st.zoom_y = zy;
                    },
                    |ov| ov.zoom_mul = [zx, zy],
                );
                Ok(Value::Null)
            }
        })
        .method("setZoomX", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| st.zoom_x = v,
                    |ov| ov.zoom_mul[0] = v,
                );
                Ok(Value::Null)
            }
        })
        .method("setZoomY", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| st.zoom_y = v,
                    |ov| ov.zoom_mul[1] = v,
                );
                Ok(Value::Null)
            }
        })
        .method("getZoomX", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.zoom_x, 1.0)))
        })
        .method("getZoomY", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.zoom_y, 1.0)))
        })
        .method("setSlant", {
            let sc = s();
            move |vm, args| {
                let sx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let sy = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| {
                        st.slant_x = sx;
                        st.slant_y = sy;
                    },
                    |ov| ov.slant_offset = [sx, sy],
                );
                Ok(Value::Null)
            }
        })
        .method("setSlantX", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| st.slant_x = v,
                    |ov| ov.slant_offset[0] = v,
                );
                Ok(Value::Null)
            }
        })
        .method("setSlantY", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| st.slant_y = v,
                    |ov| ov.slant_offset[1] = v,
                );
                Ok(Value::Null)
            }
        })
        .method("getSlantX", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.slant_x, 0.0)))
        })
        .method("getSlantY", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.slant_y, 0.0)))
        })
        .method("setAngleDeg", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| st.angle_deg = v,
                    |ov| ov.angle_offset_deg = v,
                );
                Ok(Value::Null)
            }
        })
        .method("setAngleRad", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0)
                    .to_degrees();
                update_override(
                    args.this(vm),
                    &sc,
                    |st| st.angle_deg = v,
                    |ov| ov.angle_offset_deg = v,
                );
                Ok(Value::Null)
            }
        })
        .method("getAngleDeg", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.angle_deg, 0.0)))
        })
        .method("getAngleRad", |vm, args| {
            Ok(Value::Float(sg_get(
                args.this(vm),
                |s| s.angle_deg.to_radians(),
                0.0,
            )))
        })
        .method("setOpacity", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                update_override(
                    args.this(vm),
                    &sc,
                    |st| st.opacity = v,
                    |ov| ov.opacity_mul = v.clamp(0.0, 1.0),
                );
                Ok(Value::Null)
            }
        })
        .method("getOpacity", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.opacity, 1.0)))
        })
        .method("setColorFilter", {
            let sc = s();
            move |vm, args| {
                let c = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_i32)
                    .unwrap_or(-1) as u32;
                let rgba = argb_to_f32_rgba(c);
                update_override(args.this(vm), &sc, |_| {}, |ov| ov.color_mul = rgba);
                Ok(Value::Null)
            }
        })
        .method("setColorAdd", {
            let sc = s();
            move |vm, args| {
                let c = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0) as u32;
                let rgba = argb_to_f32_rgba(c);
                update_override(args.this(vm), &sc, |_| {}, |ov| ov.color_add = rgba);
                Ok(Value::Null)
            }
        })
        .method("reset", {
            let sc = s();
            move |vm, args| {
                update_override(
                    args.this(vm),
                    &sc,
                    |st| {
                        st.visible = true;
                        st.branch_visible = true;
                        st.left = 0.0;
                        st.top = 0.0;
                        st.flip_x = false;
                        st.flip_y = false;
                        st.zoom_x = 1.0;
                        st.zoom_y = 1.0;
                        st.slant_x = 0.0;
                        st.slant_y = 0.0;
                        st.angle_deg = 0.0;
                        st.opacity = 1.0;
                    },
                    |ov| *ov = MotionLayerOverride::default(),
                );
                Ok(Value::Null)
            }
        })
        .build()
}

fn argb_to_f32_rgba(argb: u32) -> [f32; 4] {
    [
        (((argb >> 16) & 0xFF) as f32) / 255.0,
        (((argb >> 8) & 0xFF) as f32) / 255.0,
        ((argb & 0xFF) as f32) / 255.0,
        (((argb >> 24) & 0xFF) as f32) / 255.0,
    ]
}

struct MotionNodeInit {
    id: u64,
    layer_id: Option<u64>,
    resource_path: String,
    data: Option<Arc<m2_motion::MotionData>>,
    chara: String,
    motion: String,
    last_time: f32,
    loop_time: f32,
    layer_names: Vec<String>,
}

fn new_motion_node(init: MotionNodeInit) -> MotionNode {
    MotionNode {
        id: init.id,
        owner_id: init.layer_id,
        layer_id: init.layer_id,
        resource_path: init.resource_path,
        data: init.data,
        chara: init.chara,
        motion: init.motion,
        visible: true,
        playing: false,
        paused: false,
        tick_count: 0.0,
        speed: 1.0,
        last_time: init.last_time,
        loop_time: init.loop_time,
        priority: 0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
        zoom_x: 1.0,
        zoom_y: 1.0,
        flip_x: false,
        flip_y: false,
        slant_x: 0.0,
        slant_y: 0.0,
        angle_deg: 0.0,
        opacity: 1.0,
        color_filter: 0xFFFF_FFFF,
        color_weight: 0.0,
        emissive_color: 0,
        variables: BTreeMap::new(),
        layer_names: init.layer_names,
        layer_overrides: BTreeMap::new(),
        child_overrides: BTreeMap::new(),
        parent_motion_id: None,
        parent_layer_name: None,
        child_clip_overridden: false,
        child_time_overridden: false,
        eval_rev: 0,
    }
}

fn create_child_motion_instance(
    mcls: &ClassRef,
    scene: &Rc<RefCell<SceneGraph>>,
    parent_layer_id: Option<u64>,
    parent_motion_id: Option<u64>,
    layer_name: &str,
) -> Value {
    let inst = SqClass::create_instance(mcls);
    let mut sg = scene.borrow_mut();

    // Reuse an existing proxy `MotionNode` for `(parent_motion_id, layer_name)` so repeated
    // `getLayerGetter(name).getMotion()` calls never leak duplicate scene nodes.
    let existing_id = parent_motion_id.and_then(|pmid| {
        sg.motions
            .values()
            .find(|m| {
                m.parent_motion_id == Some(pmid)
                    && m.parent_layer_name.as_deref() == Some(layer_name)
            })
            .map(|m| m.id)
    });

    let id = if let Some(eid) = existing_id {
        eid
    } else {
        let id = sg.alloc_id();

        // If the parent motion has real `MotionData` and a nested `LayerType::Motion` keyframe on
        // `layer_name`, pre-bind this child `Motion` to that nested character/motion clip.
        let mut chara = String::new();
        let mut motion = String::new();
        let mut resource_path = String::new();
        let mut data: Option<Arc<m2_motion::MotionData>> = None;
        let mut last_time = 0.0f32;
        let mut loop_time = -1.0f32;
        let mut layer_names = Vec::new();

        if let Some(pmid) = parent_motion_id {
            if let Some(pm) = sg.motions.get(&pmid) {
                resource_path = pm.resource_path.clone();
                data = pm.data.as_ref().map(Arc::clone);
                if let Some(ref md) = pm.data {
                    if let Some(ci) = md.find_chara(&pm.chara) {
                        if let Some(mi) = md.find_motion(ci, &pm.motion) {
                            if let Some(ld) =
                                md.motion_layers(mi).iter().find(|l| l.label == layer_name)
                            {
                                let kfs = md.layer_keyframes(ld);
                                if let Some(nm) = kfs.iter().find_map(|k| k.nested_motion) {
                                    if let Some(ch) = md.charas.get(nm.chara_idx as usize) {
                                        chara = ch.name.clone();
                                    }
                                    if let Some(mdef) = md.motions.get(nm.motion_idx as usize) {
                                        motion = mdef.name.clone();
                                        last_time = mdef.last_time;
                                        loop_time = mdef.loop_time;
                                        layer_names = md
                                            .motion_layers(nm.motion_idx)
                                            .iter()
                                            .filter(|l| l.parent_rel < 0)
                                            .map(|l| l.label.clone())
                                            .collect();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut node = new_motion_node(MotionNodeInit {
            id,
            layer_id: parent_layer_id,
            resource_path,
            data,
            chara,
            motion,
            last_time,
            loop_time,
            layer_names,
        });
        node.parent_motion_id = parent_motion_id;
        node.parent_layer_name = Some(layer_name.to_owned());
        sg.motions.insert(id, node);
        id
    };
    drop(sg);
    inst.borrow_mut().set_userdata(MotionHandle {
        id,
        scene: Rc::downgrade(scene),
        flip_x: false,
        flip_y: false,
        slant_x: 0.0,
        slant_y: 0.0,
        color_weight: 0.0,
        emissive: 0,
        ignore_ambient: false,
        ambient_factor: 1.0,
        mesh_div: 1.0,
        indep_inherit: false,
        coordinate: 0,
        transform_order: 0,
        event_enabled: true,
    });
    Value::Instance(inst)
}

fn build_getter_class(
    scene: Rc<RefCell<SceneGraph>>,
    motion_cls_slot: Rc<RefCell<Option<ClassRef>>>,
) -> ClassRef {
    let s = || Rc::clone(&scene);
    NativeClassBuilder::new()
        .userdata(SetterGetterState::default)
        .method("constructor", |_, _| Ok(Value::Null))
        .method("getVisible", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc)
                    .map_or_else(|| sg_get(args.this(vm), |s| s.visible, true), |e| e.visible);
                Ok(Value::Bool(v))
            }
        })
        .method("getBranchVisible", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc).map_or_else(
                    || sg_get(args.this(vm), |s| s.branch_visible, true),
                    |e| e.branch_visible,
                );
                Ok(Value::Bool(v))
            }
        })
        .method("getLayerVisible", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc).map_or_else(
                    || sg_get(args.this(vm), |s| s.visible, true),
                    |e| e.layer_visible,
                );
                Ok(Value::Bool(v))
            }
        })
        .method("getLeft", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc)
                    .map_or_else(|| sg_get(args.this(vm), |s| s.left, 0.0), |e| e.x);
                Ok(Value::Float(v))
            }
        })
        .method("getTop", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc)
                    .map_or_else(|| sg_get(args.this(vm), |s| s.top, 0.0), |e| e.y);
                Ok(Value::Float(v))
            }
        })
        .method("getFlipX", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc)
                    .map_or_else(|| sg_get(args.this(vm), |s| s.flip_x, false), |e| e.flip_x);
                Ok(Value::Bool(v))
            }
        })
        .method("getFlipY", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc)
                    .map_or_else(|| sg_get(args.this(vm), |s| s.flip_y, false), |e| e.flip_y);
                Ok(Value::Bool(v))
            }
        })
        .method("getZoomX", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc)
                    .map_or_else(|| sg_get(args.this(vm), |s| s.zoom_x, 1.0), |e| e.zoom_x);
                Ok(Value::Float(v))
            }
        })
        .method("getZoomY", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc)
                    .map_or_else(|| sg_get(args.this(vm), |s| s.zoom_y, 1.0), |e| e.zoom_y);
                Ok(Value::Float(v))
            }
        })
        .method("getSlantX", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc)
                    .map_or_else(|| sg_get(args.this(vm), |s| s.slant_x, 0.0), |e| e.slant_x);
                Ok(Value::Float(v))
            }
        })
        .method("getSlantY", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc)
                    .map_or_else(|| sg_get(args.this(vm), |s| s.slant_y, 0.0), |e| e.slant_y);
                Ok(Value::Float(v))
            }
        })
        .method("getAngleDeg", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc).map_or_else(
                    || sg_get(args.this(vm), |s| s.angle_deg, 0.0),
                    |e| e.angle_deg,
                );
                Ok(Value::Float(v))
            }
        })
        .method("getAngleRad", {
            let sc = s();
            move |vm, args| {
                let deg = eval_getter_state(args.this(vm), &sc).map_or_else(
                    || sg_get(args.this(vm), |s| s.angle_deg, 0.0),
                    |e| e.angle_deg,
                );
                Ok(Value::Float(deg.to_radians()))
            }
        })
        .method("getOpacity", {
            let sc = s();
            move |vm, args| {
                let v = eval_getter_state(args.this(vm), &sc)
                    .map_or_else(|| sg_get(args.this(vm), |s| s.opacity, 1.0), |e| e.opacity);
                Ok(Value::Float(v))
            }
        })
        .method("getMotion", {
            let sc = s();
            move |vm, args| {
                let Some(inst) = args.this(vm).as_instance().cloned() else {
                    return Ok(Value::Null);
                };
                let existing = inst
                    .borrow()
                    .userdata_ref::<SetterGetterState>()
                    .and_then(|s| s.sub_motion.clone());
                if let Some(v) = existing {
                    return Ok(v);
                }
                let (layer_type, parent_lid, parent_mid, lname) = inst
                    .borrow()
                    .userdata_ref::<SetterGetterState>()
                    .map(|s| {
                        (
                            s.layer_type,
                            s.parent_layer_id,
                            s.motion_id,
                            s.layer_name.clone(),
                        )
                    })
                    .unwrap_or((0, None, None, String::new()));
                if layer_type != 3 {
                    return Ok(Value::Null);
                }
                if let Some(mcls) = motion_cls_slot.borrow().as_ref() {
                    let mv =
                        create_child_motion_instance(mcls, &sc, parent_lid, parent_mid, &lname);
                    if let Some(st) = inst.borrow_mut().userdata_mut::<SetterGetterState>() {
                        st.sub_motion = Some(mv.clone());
                    }
                    return Ok(mv);
                }
                Ok(Value::Null)
            }
        })
        // Verified at `sgre_steam.exe` `0x140278180`: returns shape table with `type` and bounds.
        .method("getShape", {
            let sc = s();
            move |vm, args| {
                let (fallback_st, fb_l, fb_t, fb_w, fb_h, mid, lname) = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow().userdata_ref::<SetterGetterState>().map(|s| {
                            (
                                s.shape_type,
                                s.left,
                                s.top,
                                s.width,
                                s.height,
                                s.motion_id,
                                s.layer_name.clone(),
                            )
                        })
                    })
                    .unwrap_or((2, 0.0, 0.0, 1280.0, 240.0, None, String::new()));

                let eval = eval_getter_state(args.this(vm), &sc);
                let live_rect = mid.and_then(|id| {
                    let sg = sc.borrow();
                    let m = sg.motions.get(&id)?;
                    let poff = sg.layer_world_offset(m.layer_id.or(m.owner_id));
                    evaluated_layer_rect(m, poff, &lname)
                });

                let shape_type = eval.map_or(fallback_st, |e| match e.shape_type {
                    ShapeType::Point => 0,
                    ShapeType::Circle => 1,
                    ShapeType::Rect => 2,
                    ShapeType::Quad => 3,
                    ShapeType::Unknown(raw) => raw,
                });
                let (left, top, right, bottom) = if let Some(b) = live_rect {
                    (b.left, b.top, b.right, b.bottom)
                } else if let Some(e) = eval {
                    if let Some(b) = e.bounds {
                        (b.left, b.top, b.right, b.bottom)
                    } else {
                        (e.x, e.y, e.x + fb_w, e.y + fb_h)
                    }
                } else {
                    (fb_l, fb_t, fb_l + fb_w, fb_t + fb_h)
                };
                let width = (right - left).max(0.0);
                let height = (bottom - top).max(0.0);

                let t = Table::with_capacity_ref(10);
                {
                    let mut m = t.borrow_mut();
                    m.insert_str("type", Value::Int(shape_type));
                    m.insert_str("x", Value::Float(eval.map_or(left, |e| e.x)));
                    m.insert_str("y", Value::Float(eval.map_or(top, |e| e.y)));
                    m.insert_str("left", Value::Float(left));
                    m.insert_str("top", Value::Float(top));
                    m.insert_str("right", Value::Float(right));
                    m.insert_str("bottom", Value::Float(bottom));
                    m.insert_str("width", Value::Float(width));
                    m.insert_str("height", Value::Float(height));
                    m.insert_str("radius", Value::Float(0.5 * width.max(height)));
                }
                Ok(Value::Table(t))
            }
        })
        .method("getRect", {
            let sc = s();
            move |vm, args| {
                let (fb_l, fb_t, fb_w, fb_h, mid, lname) = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow().userdata_ref::<SetterGetterState>().map(|s| {
                            (
                                s.left,
                                s.top,
                                s.width,
                                s.height,
                                s.motion_id,
                                s.layer_name.clone(),
                            )
                        })
                    })
                    .unwrap_or((0.0, 0.0, 0.0, 0.0, None, String::new()));

                let (left, top, right, bottom) = mid
                    .and_then(|id| {
                        let sg = sc.borrow();
                        let m = sg.motions.get(&id)?;
                        let poff = sg.layer_world_offset(m.layer_id.or(m.owner_id));
                        evaluated_layer_rect(m, poff, &lname)
                            .map(|b| (b.left, b.top, b.right, b.bottom))
                    })
                    .unwrap_or((fb_l, fb_t, fb_l + fb_w, fb_t + fb_h));

                let t = Table::with_capacity_ref(6);
                {
                    let mut m = t.borrow_mut();
                    m.insert_str("left", Value::Float(left));
                    m.insert_str("top", Value::Float(top));
                    m.insert_str("right", Value::Float(right));
                    m.insert_str("bottom", Value::Float(bottom));
                    m.insert_str("width", Value::Float((right - left).max(0.0)));
                    m.insert_str("height", Value::Float((bottom - top).max(0.0)));
                }
                Ok(Value::Table(t))
            }
        })
        .method("getPosition", {
            let sc = s();
            move |vm, args| {
                let (x, y) = eval_getter_state(args.this(vm), &sc)
                    .map(|e| (e.x, e.y))
                    .unwrap_or_else(|| {
                        args.this(vm)
                            .as_instance()
                            .and_then(|i| {
                                i.borrow()
                                    .userdata_ref::<SetterGetterState>()
                                    .map(|s| (s.left, s.top))
                            })
                            .unwrap_or((0.0, 0.0))
                    });
                let t = Table::new_ref();
                {
                    let mut m = t.borrow_mut();
                    m.insert_str("x", Value::Float(x));
                    m.insert_str("y", Value::Float(y));
                    m.insert_str("z", Value::Float(0.0));
                }
                Ok(Value::Table(t))
            }
        })
        .method("getMarkerPosition", {
            let sc = s();
            move |vm, args| {
                let (x, y) = eval_getter_state(args.this(vm), &sc)
                    .map(|e| (e.x, e.y))
                    .unwrap_or_else(|| {
                        args.this(vm)
                            .as_instance()
                            .and_then(|i| {
                                i.borrow()
                                    .userdata_ref::<SetterGetterState>()
                                    .map(|s| (s.left, s.top))
                            })
                            .unwrap_or((0.0, 0.0))
                    });
                let t = Table::new_ref();
                {
                    let mut m = t.borrow_mut();
                    m.insert_str("x", Value::Float(x));
                    m.insert_str("y", Value::Float(y));
                    m.insert_str("z", Value::Float(0.0));
                }
                Ok(Value::Table(t))
            }
        })
        .method("getType", |vm, args| {
            let ty = sg_get(args.this(vm), |s| s.layer_type, 0);
            Ok(Value::Int(ty))
        })
        .method("getChildren", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        // Verified against `sgre_steam.exe` `0x140274ef0` -> `0x140275e30`.
        .method("contains", {
            let sc = s();
            move |vm, args| {
                let px = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let py = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let info = args.this(vm).as_instance().and_then(|i| {
                    let g = i.borrow();
                    let st = g.userdata_ref::<SetterGetterState>()?;
                    let sub_mid = st.sub_motion.as_ref().and_then(motion_id);
                    Some((st.motion_id?, st.layer_name.clone(), sub_mid))
                });
                let hit = if let Some((mid, lname, sub_mid)) = info {
                    let sg = sc.borrow();
                    if let Some(m) = sg.motions.get(&mid) {
                        let poff = sg.layer_world_offset(m.layer_id.or(m.owner_id));
                        let child_m = sub_mid.and_then(|cid| sg.motions.get(&cid));
                        motion_layer_contains(m, poff, &lname, px, py, child_m)
                    } else {
                        false
                    }
                } else {
                    false
                };
                Ok(Value::Bool(hit))
            }
        })
        // Verified against `sgre_steam.exe` `0x1402750b0`.
        .method("containsArea", {
            let sc = s();
            move |vm, args| {
                let px = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let py = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let area = args.get(vm, 2).and_then(Value::as_str).unwrap_or("");
                let info = args.this(vm).as_instance().and_then(|i| {
                    let g = i.borrow();
                    let st = g.userdata_ref::<SetterGetterState>()?;
                    let sub_mid = st.sub_motion.as_ref().and_then(motion_id);
                    Some((st.motion_id?, st.layer_name.clone(), sub_mid))
                });
                let hit = if let Some((mid, lname, sub_mid)) = info {
                    let sg = sc.borrow();
                    if let Some(m) = sg.motions.get(&mid) {
                        let poff = sg.layer_world_offset(m.layer_id.or(m.owner_id));
                        let child_m = sub_mid.and_then(|cid| sg.motions.get(&cid));
                        motion_layer_contains_area(m, poff, &lname, area, px, py, child_m)
                    } else {
                        false
                    }
                } else {
                    false
                };
                Ok(Value::Bool(hit))
            }
        })
        .build()
}

fn build_motion_class(
    scene: Rc<RefCell<SceneGraph>>,
    vfs: Rc<RefCell<Vfs>>,
    setter_cls: ClassRef,
    getter_cls: ClassRef,
    motion_cls_slot: Rc<RefCell<Option<ClassRef>>>,
) -> ClassRef {
    let s = || Rc::clone(&scene);
    let cls_for_layer_motion = Rc::clone(&motion_cls_slot);

    let cls = NativeClassBuilder::new()
        .method("constructor", {
            let sc = s();
            move |vm, args| {
                // `Motion(layer, chara?, motion?)`
                let layer_id = args.get(vm, 0).and_then(layer_id_of);
                let chara = args
                    .get(vm, 1)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let motion = args
                    .get(vm, 2)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let mut sg = sc.borrow_mut();
                let id = sg.alloc_id();
                let (last_time, loop_time, layer_names) =
                    lookup_clip_meta(&sg, layer_id, &chara, &motion);
                let (resource_path, data) = sg
                    .resolve_motion_data(layer_id, &chara)
                    .map_or((String::new(), None), |(p, d)| (p, Some(d)));
                sg.motions.insert(
                    id,
                    new_motion_node(MotionNodeInit {
                        id,
                        layer_id,
                        resource_path,
                        data,
                        chara,
                        motion,
                        last_time,
                        loop_time,
                        layer_names,
                    }),
                );
                drop(sg);
                if let Some(inst) = args.this(vm).as_instance().cloned() {
                    inst.borrow_mut().set_userdata(MotionHandle {
                        id,
                        scene: Rc::downgrade(&sc),
                        flip_x: false,
                        flip_y: false,
                        slant_x: 0.0,
                        slant_y: 0.0,
                        color_weight: 0.0,
                        emissive: 0,
                        ignore_ambient: false,
                        ambient_factor: 1.0,
                        mesh_div: 1.0,
                        indep_inherit: false,
                        coordinate: 0,
                        transform_order: 0,
                        event_enabled: true,
                    });
                }
                Ok(Value::Null)
            }
        })
        .method("setVariable", {
            let sc = s();
            move |vm, args| {
                let key = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let val = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    if let Some(m) = sg.motions.get_mut(&id) {
                        m.variables.insert(key, val);
                        m.eval_rev = m.eval_rev.wrapping_add(1);
                    }
                    sg.sync_child_motion_to_parent(id);
                }
                Ok(Value::Null)
            }
        })
        .method("getVariable", {
            let sc = s();
            move |vm, args| {
                let key = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                let v = motion_id(args.this(vm))
                    .and_then(|id| {
                        sc.borrow()
                            .motions
                            .get(&id)
                            .and_then(|m| m.variables.get(key).copied())
                    })
                    .unwrap_or(0.0);
                Ok(Value::Float(v))
            }
        })
        .method("getVariableKeys", {
            let sc = s();
            move |vm, args| {
                let keys: Vec<Value> = motion_id(args.this(vm))
                    .and_then(|id| {
                        sc.borrow()
                            .motions
                            .get(&id)
                            .map(|m| m.variables.keys().map(|k| Value::string(k)).collect())
                    })
                    .unwrap_or_default();
                Ok(Value::Array(Rc::new(RefCell::new(keys))))
            }
        })
        .method("setChara", {
            let sc = s();
            move |vm, args| {
                let chara = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let lid = sg.motions.get(&id).and_then(|m| m.layer_id);
                    let mname = sg
                        .motions
                        .get(&id)
                        .map(|m| m.motion.clone())
                        .unwrap_or_default();
                    let (lt, lo, lnames) = lookup_clip_meta(&sg, lid, &chara, &mname);
                    let resolved = sg.resolve_motion_data(lid, &chara);
                    if let Some(m) = sg.motions.get_mut(&id) {
                        m.chara = chara;
                        m.last_time = lt;
                        m.loop_time = lo;
                        m.layer_names = lnames;
                        if let Some((path, data)) = resolved {
                            m.resource_path = path;
                            m.data = Some(data);
                        }
                        if m.parent_motion_id.is_some() {
                            m.child_clip_overridden = true;
                        }
                        m.eval_rev = m.eval_rev.wrapping_add(1);
                    }
                    sg.sync_child_motion_to_parent(id);
                }
                Ok(Value::Null)
            }
        })
        .method("getChara", {
            let sc = s();
            move |vm, args| {
                let c = motion_id(args.this(vm))
                    .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.chara.clone()))
                    .unwrap_or_default();
                Ok(Value::String(SqString::from_string(c)))
            }
        })
        .method("setStealthChara", |_, _| Ok(Value::Null))
        .method("getStealthChara", |_, _| Ok(Value::string("")))
        .method("play", {
            let sc = s();
            move |vm, args| {
                let opt_motion = args.get(vm, 0).and_then(Value::as_str).map(str::to_owned);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let (lid, chara, cur_m) = sg
                        .motions
                        .get(&id)
                        .map(|m| (m.layer_id, m.chara.clone(), m.motion.clone()))
                        .unwrap_or((None, String::new(), String::new()));
                    let mname = opt_motion.unwrap_or(cur_m);
                    let (lt, lo, lnames) = lookup_clip_meta(&sg, lid, &chara, &mname);
                    let resolved = if sg.motions.get(&id).is_some_and(|m| m.data.is_none()) {
                        sg.resolve_motion_data(lid, &chara)
                    } else {
                        None
                    };
                    if let Some(m) = sg.motions.get_mut(&id) {
                        m.motion = mname.clone();
                        m.last_time = lt;
                        m.loop_time = lo;
                        m.layer_names = lnames;
                        if let Some((path, data)) = resolved {
                            m.resource_path = path;
                            m.data = Some(data);
                        }
                        m.tick_count = 0.0;
                        m.playing = true;
                        m.paused = false;
                        if m.parent_motion_id.is_some() {
                            m.child_clip_overridden = true;
                            m.child_time_overridden = true;
                        }
                        m.eval_rev = m.eval_rev.wrapping_add(1);
                    }
                    sg.sync_child_motion_to_parent(id);
                    sg.events.push(HostEvent::MotionPlayed {
                        id,
                        chara,
                        motion: mname,
                    });
                }
                Ok(Value::Null)
            }
        })
        .method("stop", {
            let sc = s();
            move |vm, args| {
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.playing = false;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("skipToSync", {
            let sc = s();
            move |vm, args| {
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.tick_count = m.last_time;
                        if m.loop_time < 0.0 {
                            m.playing = false;
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getPlaying", {
            let sc = s();
            move |vm, args| {
                let p = motion_id(args.this(vm))
                    .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.playing))
                    .unwrap_or(false);
                Ok(Value::Bool(p))
            }
        })
        .method("getAllPlaying", {
            let sc = s();
            move |vm, args| {
                let p = motion_id(args.this(vm))
                    .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.playing))
                    .unwrap_or(false);
                Ok(Value::Bool(p))
            }
        })
        .method("setMotion", {
            let sc = s();
            move |vm, args| {
                let mname = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let (lid, chara) = sg
                        .motions
                        .get(&id)
                        .map(|m| (m.layer_id, m.chara.clone()))
                        .unwrap_or((None, String::new()));
                    let (lt, lo, lnames) = lookup_clip_meta(&sg, lid, &chara, &mname);
                    if let Some(m) = sg.motions.get_mut(&id) {
                        m.motion = mname;
                        m.last_time = lt;
                        m.loop_time = lo;
                        m.layer_names = lnames;
                        if m.parent_motion_id.is_some() {
                            m.child_clip_overridden = true;
                        }
                        m.eval_rev = m.eval_rev.wrapping_add(1);
                    }
                    sg.sync_child_motion_to_parent(id);
                }
                Ok(Value::Null)
            }
        })
        .method("getMotion", {
            let sc = s();
            move |vm, args| {
                let m = motion_id(args.this(vm))
                    .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.motion.clone()))
                    .unwrap_or_default();
                Ok(Value::String(SqString::from_string(m)))
            }
        })
        .method("setStealthMotion", |_, _| Ok(Value::Null))
        .method("getStealthMotion", |_, _| Ok(Value::string("")))
        .method("setTickCount", {
            let sc = s();
            move |vm, args| {
                let t = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    if let Some(m) = sg.motions.get_mut(&id) {
                        m.tick_count = t;
                        if m.parent_motion_id.is_some() {
                            m.child_time_overridden = true;
                        }
                        m.eval_rev = m.eval_rev.wrapping_add(1);
                    }
                    sg.sync_child_motion_to_parent(id);
                }
                Ok(Value::Null)
            }
        })
        .method("getTickCount", {
            let sc = s();
            move |vm, args| {
                let t = motion_id(args.this(vm))
                    .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.tick_count))
                    .unwrap_or(0.0);
                Ok(Value::Float(t))
            }
        })
        .method("progress", {
            let sc = s();
            move |vm, args| {
                let dt = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    if let Some(m) = sg.motions.get_mut(&id) {
                        m.tick_count += dt * m.speed;
                        if m.parent_motion_id.is_some() {
                            m.child_time_overridden = true;
                        }
                        m.eval_rev = m.eval_rev.wrapping_add(1);
                    }
                    sg.sync_child_motion_to_parent(id);
                }
                Ok(Value::Null)
            }
        })
        .method("setVisible", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    if let Some(m) = sg.motions.get_mut(&id) {
                        m.visible = b;
                        m.eval_rev = m.eval_rev.wrapping_add(1);
                    }
                    sg.sync_child_motion_to_parent(id);
                }
                Ok(Value::Null)
            }
        })
        .method("getVisible", {
            let sc = s();
            move |vm, args| {
                let v = motion_id(args.this(vm))
                    .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.visible))
                    .unwrap_or(true);
                Ok(Value::Bool(v))
            }
        })
        .method("clear", {
            let sc = s();
            move |vm, args| {
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.playing = false;
                        m.motion.clear();
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("pause", {
            let sc = s();
            move |vm, args| {
                let b = if args.is_empty() {
                    true
                } else {
                    args.bool(vm, 0)
                };
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.paused = b;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setPriority", {
            let sc = s();
            move |vm, args| {
                let p = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.priority = p;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getPriority", {
            let sc = s();
            move |vm, args| {
                let p = motion_id(args.this(vm))
                    .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.priority))
                    .unwrap_or(0);
                Ok(Value::Int(p))
            }
        })
        .method("setSpeed", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.speed = v;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getSpeed", {
            let sc = s();
            move |vm, args| {
                let v = motion_id(args.this(vm))
                    .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.speed))
                    .unwrap_or(1.0);
                Ok(Value::Float(v))
            }
        })
        .method("setCoord", {
            let sc = s();
            move |vm, args| {
                let x = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let y = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.x = x;
                        m.y = y;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setCoord3", {
            let sc = s();
            move |vm, args| {
                let x = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let y = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let z = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.x = x;
                        m.y = y;
                        m.z = z;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setPosition", {
            let sc = s();
            move |vm, args| {
                let x = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let y = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let z = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.x = x;
                        m.y = y;
                        m.z = z;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getPosition", {
            let sc = s();
            move |vm, args| {
                let (x, y, z) = motion_id(args.this(vm))
                    .and_then(|id| sc.borrow().motions.get(&id).map(|m| (m.x, m.y, m.z)))
                    .unwrap_or((0.0, 0.0, 0.0));
                let tbl = Table::new_ref();
                {
                    let mut t = tbl.borrow_mut();
                    t.insert_str("x", Value::Float(x));
                    t.insert_str("y", Value::Float(y));
                    t.insert_str("z", Value::Float(z));
                }
                Ok(Value::Table(tbl))
            }
        })
        .method("setLeft", {
            let sc = s();
            move |vm, args| {
                let x = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.x = x;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getLeft", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.x))
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("setTop", {
            let sc = s();
            move |vm, args| {
                let y = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.y = y;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getTop", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.y))
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("setZ", {
            let sc = s();
            move |vm, args| {
                let z = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.z = z;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getZ", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.z))
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("getBoundsTop", {
            let sc = s();
            move |vm, args| {
                let v = motion_id(args.this(vm))
                    .and_then(|id| {
                        let sg = sc.borrow();
                        let m = sg.motions.get(&id)?;
                        let poff = sg.layer_world_offset(m.layer_id.or(m.owner_id));
                        evaluate_motion_bounds(m, poff).map(|b| b.top)
                    })
                    .unwrap_or(0.0);
                Ok(Value::Float(v))
            }
        })
        .method("getBoundsBottom", {
            let sc = s();
            move |vm, args| {
                let v = motion_id(args.this(vm))
                    .and_then(|id| {
                        let sg = sc.borrow();
                        let m = sg.motions.get(&id)?;
                        let poff = sg.layer_world_offset(m.layer_id.or(m.owner_id));
                        evaluate_motion_bounds(m, poff).map(|b| b.bottom)
                    })
                    .unwrap_or(1080.0);
                Ok(Value::Float(v))
            }
        })
        .method("getBoundsLeft", {
            let sc = s();
            move |vm, args| {
                let v = motion_id(args.this(vm))
                    .and_then(|id| {
                        let sg = sc.borrow();
                        let m = sg.motions.get(&id)?;
                        let poff = sg.layer_world_offset(m.layer_id.or(m.owner_id));
                        evaluate_motion_bounds(m, poff).map(|b| b.left)
                    })
                    .unwrap_or(0.0);
                Ok(Value::Float(v))
            }
        })
        .method("getBoundsRight", {
            let sc = s();
            move |vm, args| {
                let v = motion_id(args.this(vm))
                    .and_then(|id| {
                        let sg = sc.borrow();
                        let m = sg.motions.get(&id)?;
                        let poff = sg.layer_world_offset(m.layer_id.or(m.owner_id));
                        evaluate_motion_bounds(m, poff).map(|b| b.right)
                    })
                    .unwrap_or(1920.0);
                Ok(Value::Float(v))
            }
        })
        .method("setFlip", {
            let sc = s();
            move |vm, args| {
                let fx = args.bool(vm, 0);
                let fy = args.bool(vm, 1);
                mh_mut(args.this(vm), |h| {
                    h.flip_x = fx;
                    h.flip_y = fy;
                });
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.flip_x = fx;
                        m.flip_y = fy;
                        m.eval_rev = m.eval_rev.wrapping_add(1);
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setFlipX", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                mh_mut(args.this(vm), |h| h.flip_x = b);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.flip_x = b;
                        m.eval_rev = m.eval_rev.wrapping_add(1);
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setFlipY", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                mh_mut(args.this(vm), |h| h.flip_y = b);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.flip_y = b;
                        m.eval_rev = m.eval_rev.wrapping_add(1);
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getFlipX", |vm, args| {
            Ok(Value::Bool(mh_get(args.this(vm), |h| h.flip_x, false)))
        })
        .method("getFlipY", |vm, args| {
            Ok(Value::Bool(mh_get(args.this(vm), |h| h.flip_y, false)))
        })
        .method("setZoom", {
            let sc = s();
            move |vm, args| {
                let zx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let zy = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(zx);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.zoom_x = zx;
                        m.zoom_y = zy;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setZoomX", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.zoom_x = v;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setZoomY", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.zoom_y = v;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getZoomX", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.zoom_x))
                        .unwrap_or(1.0),
                ))
            }
        })
        .method("getZoomY", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.zoom_y))
                        .unwrap_or(1.0),
                ))
            }
        })
        .method("setSlant", {
            let sc = s();
            move |vm, args| {
                let sx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let sy = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                mh_mut(args.this(vm), |h| {
                    h.slant_x = sx;
                    h.slant_y = sy;
                });
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.slant_x = sx;
                        m.slant_y = sy;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setSlantX", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                mh_mut(args.this(vm), |h| h.slant_x = v);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.slant_x = v;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setSlantY", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                mh_mut(args.this(vm), |h| h.slant_y = v);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.slant_y = v;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getSlantX", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.slant_x))
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("getSlantY", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.slant_y))
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("setAngleDeg", {
            let sc = s();
            move |vm, args| {
                let d = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.angle_deg = d;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setAngleRad", {
            let sc = s();
            move |vm, args| {
                let r = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.angle_deg = r.to_degrees();
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getAngleDeg", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.angle_deg))
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("getAngleRad", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| {
                            sc.borrow()
                                .motions
                                .get(&id)
                                .map(|m| m.angle_deg.to_radians())
                        })
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("setOpacity", {
            let sc = s();
            move |vm, args| {
                let o = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    if let Some(m) = sg.motions.get_mut(&id) {
                        m.opacity = o;
                        m.eval_rev = m.eval_rev.wrapping_add(1);
                    }
                    sg.sync_child_motion_to_parent(id);
                }
                Ok(Value::Null)
            }
        })
        .method("getOpacity", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.opacity))
                        .unwrap_or(1.0),
                ))
            }
        })
        .method("setColorFilter", {
            let sc = s();
            move |vm, args| {
                let c = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_i32)
                    .unwrap_or(-1) as u32;
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.color_filter = c;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setColorWeight", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                mh_mut(args.this(vm), |h| h.color_weight = v);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.color_weight = v;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getColorWeight", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.color_weight))
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("setEmissiveColor", {
            let sc = s();
            move |vm, args| {
                let v = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                mh_mut(args.this(vm), |h| h.emissive = v);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.emissive_color = v as u32;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getEmissiveColor", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(
                    motion_id(args.this(vm))
                        .and_then(|id| {
                            sc.borrow()
                                .motions
                                .get(&id)
                                .map(|m| m.emissive_color as i32)
                        })
                        .unwrap_or(0),
                ))
            }
        })
        .method("setIgnoreAmbient", |vm, args| {
            let b = args.bool(vm, 0);
            mh_mut(args.this(vm), |h| h.ignore_ambient = b);
            Ok(Value::Null)
        })
        .method("getIgnoreAmbient", |vm, args| {
            Ok(Value::Bool(mh_get(
                args.this(vm),
                |h| h.ignore_ambient,
                false,
            )))
        })
        .method("setAmbientFactor", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            mh_mut(args.this(vm), |h| h.ambient_factor = v);
            Ok(Value::Null)
        })
        .method("getAmbientFactor", |vm, args| {
            Ok(Value::Float(mh_get(
                args.this(vm),
                |h| h.ambient_factor,
                1.0,
            )))
        })
        .method("setMeshDivisionRatio", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            mh_mut(args.this(vm), |h| h.mesh_div = v);
            Ok(Value::Null)
        })
        .method("getMeshDivisionRatio", |vm, args| {
            Ok(Value::Float(mh_get(args.this(vm), |h| h.mesh_div, 1.0)))
        })
        .method("animateCoord", {
            let sc = s();
            move |vm, args| {
                let x = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let y = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let ticks = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 4)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.motions.get(&id).map_or([0.0, 0.0], |m| [m.x, m.y]);
                    sg.start_tween(
                        TweenTarget::MotionCoord(id),
                        TweenValue::F2(start),
                        TweenValue::F2([x, y]),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("animatePosition", {
            let sc = s();
            move |vm, args| {
                let x = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let y = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let z = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let ticks = args
                    .get(vm, 3)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 4).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 5)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg
                        .motions
                        .get(&id)
                        .map_or([0.0, 0.0, 0.0], |m| [m.x, m.y, m.z]);
                    sg.start_tween(
                        TweenTarget::MotionPosition(id),
                        TweenValue::F3(start),
                        TweenValue::F3([x, y, z]),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("animateZoom", {
            let sc = s();
            move |vm, args| {
                let zx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let zy = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(zx);
                let ticks = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 4)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg
                        .motions
                        .get(&id)
                        .map_or([1.0, 1.0], |m| [m.zoom_x, m.zoom_y]);
                    sg.start_tween(
                        TweenTarget::MotionZoom(id),
                        TweenValue::F2(start),
                        TweenValue::F2([zx, zy]),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("animateSlant", {
            let sc = s();
            move |vm, args| {
                let sx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let sy = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let ticks = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 4)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg
                        .motions
                        .get(&id)
                        .map_or([0.0, 0.0], |m| [m.slant_x, m.slant_y]);
                    sg.start_tween(
                        TweenTarget::MotionSlant(id),
                        TweenValue::F2(start),
                        TweenValue::F2([sx, sy]),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("animateAngleRad", {
            let sc = s();
            move |vm, args| {
                let deg = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0)
                    .to_degrees();
                let ticks = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 2).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 3)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.motions.get(&id).map_or(0.0, |m| m.angle_deg);
                    sg.start_tween(
                        TweenTarget::MotionAngleDeg(id),
                        TweenValue::F1(start),
                        TweenValue::F1(deg),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("animateAngleDeg", {
            let sc = s();
            move |vm, args| {
                let deg = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let ticks = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 2).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 3)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.motions.get(&id).map_or(0.0, |m| m.angle_deg);
                    sg.start_tween(
                        TweenTarget::MotionAngleDeg(id),
                        TweenValue::F1(start),
                        TweenValue::F1(deg),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("animateOpacity", {
            let sc = s();
            move |vm, args| {
                let opa = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let ticks = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 2).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 3)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.motions.get(&id).map_or(1.0, |m| m.opacity);
                    sg.start_tween(
                        TweenTarget::MotionOpacity(id),
                        TweenValue::F1(start),
                        TweenValue::F1(opa),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("animateColorFilter", {
            let sc = s();
            move |vm, args| {
                let color = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_i32)
                    .unwrap_or(-1) as u32;
                let ticks = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 2).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 3)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.motions.get(&id).map_or(0xFFFF_FFFF, |m| m.color_filter);
                    sg.start_tween(
                        TweenTarget::MotionColorFilter(id),
                        TweenValue::Color(start),
                        TweenValue::Color(color),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("animateColorWeight", {
            let sc = s();
            move |vm, args| {
                let w = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let ticks = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 2).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 3)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.motions.get(&id).map_or(0.0, |m| m.color_weight);
                    sg.start_tween(
                        TweenTarget::MotionColorWeight(id),
                        TweenValue::F1(start),
                        TweenValue::F1(w),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("animateEmissiveColor", {
            let sc = s();
            move |vm, args| {
                let c = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0) as u32;
                let ticks = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 2).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 3)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.motions.get(&id).map_or(0, |m| m.emissive_color);
                    sg.start_tween(
                        TweenTarget::MotionEmissiveColor(id),
                        TweenValue::Color(start),
                        TweenValue::Color(c),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        // Verified at `sgre_steam.exe` `0x1402734d0`: `animateVariable(key, val, time_ticks, accel?)`.
        .method("animateVariable", {
            let sc = s();
            move |vm, args| {
                let key = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let val = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let ticks = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 4)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = motion_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg
                        .motions
                        .get(&id)
                        .and_then(|m| m.variables.get(&key).copied())
                        .unwrap_or(0.0);
                    sg.start_tween(
                        TweenTarget::MotionVariable { id, key },
                        TweenValue::F1(start),
                        TweenValue::F1(val),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("stopAnime", {
            let sc = s();
            move |vm, args| {
                if let Some(id) = motion_id(args.this(vm)) {
                    sc.borrow_mut().stop_tweens(id);
                }
                Ok(Value::Null)
            }
        })
        .method("stopAnimate", {
            let sc = s();
            move |vm, args| {
                if let Some(id) = motion_id(args.this(vm)) {
                    sc.borrow_mut().stop_tweens(id);
                }
                Ok(Value::Null)
            }
        })
        // Verified at `sgre_steam.exe` `0x140281c90`.
        .method("getAnimating", {
            let sc = s();
            move |vm, args| {
                let a = motion_id(args.this(vm)).is_some_and(|id| sc.borrow().is_animating(id));
                Ok(Value::Bool(a))
            }
        })
        .method("isAnimating", {
            let sc = s();
            move |vm, args| {
                let a = motion_id(args.this(vm)).is_some_and(|id| sc.borrow().is_animating(id));
                Ok(Value::Bool(a))
            }
        })
        .method("getModified", |_, _| Ok(Value::Bool(false)))
        .method("getLastTime", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.last_time))
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("getLoopTime", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    motion_id(args.this(vm))
                        .and_then(|id| sc.borrow().motions.get(&id).map(|m| m.loop_time))
                        .unwrap_or(-1.0),
                ))
            }
        })
        .method("contains", {
            let sc = s();
            move |vm, args| {
                let px = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let py = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let hit = motion_id(args.this(vm)).is_some_and(|id| {
                    let sg = sc.borrow();
                    sg.motions.get(&id).is_some_and(|m| {
                        let poff = sg.layer_world_offset(m.layer_id.or(m.owner_id));
                        motion_contains(m, poff, px, py)
                    })
                });
                Ok(Value::Bool(hit))
            }
        })
        .method("getMarkerPosition", {
            let sc = s();
            move |vm, args| {
                let label = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                let (x, y) = motion_id(args.this(vm))
                    .and_then(|id| {
                        let sg = sc.borrow();
                        let m = sg.motions.get(&id)?;
                        let poff = sg.layer_world_offset(m.layer_id.or(m.owner_id));
                        evaluate_motion_layer(m, poff, label).map(|e| (e.x, e.y))
                    })
                    .unwrap_or((0.0, 0.0));
                let tbl = Table::new_ref();
                {
                    let mut t = tbl.borrow_mut();
                    t.insert_str("x", Value::Float(x));
                    t.insert_str("y", Value::Float(y));
                    t.insert_str("z", Value::Float(0.0));
                }
                Ok(Value::Table(tbl))
            }
        })
        .method("getLayerNames", {
            let sc = s();
            move |vm, args| {
                let names: Vec<Value> = motion_id(args.this(vm))
                    .and_then(|id| {
                        sc.borrow()
                            .motions
                            .get(&id)
                            .map(|m| m.layer_names.iter().map(|n| Value::string(n)).collect())
                    })
                    .unwrap_or_default();
                Ok(Value::Array(Rc::new(RefCell::new(names))))
            }
        })
        .method("getLayerMotion", {
            let sc = s();
            move |vm, args| {
                let lname = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                let parent_mid = motion_id(args.this(vm));
                let parent_lid =
                    parent_mid.and_then(|id| sc.borrow().motions.get(&id).and_then(|m| m.layer_id));
                if let Some(mcls) = cls_for_layer_motion.borrow().as_ref() {
                    return Ok(create_child_motion_instance(
                        mcls, &sc, parent_lid, parent_mid, lname,
                    ));
                }
                Ok(Value::Null)
            }
        })
        .method("getLayerSetter", {
            let sc = s();
            move |vm, args| {
                let layer_name = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let mid = motion_id(args.this(vm));
                let existing_ov = mid.and_then(|id| {
                    sc.borrow()
                        .motions
                        .get(&id)
                        .and_then(|m| m.layer_overrides.get(&layer_name).copied())
                });
                let inst = SqClass::create_instance(&setter_cls);
                if let Some(st) = inst.borrow_mut().userdata_mut::<SetterGetterState>() {
                    st.motion_id = mid;
                    st.layer_name = layer_name;
                    if let Some(ov) = existing_ov {
                        st.visible = ov.visible;
                        st.branch_visible = ov.branch_visible;
                        st.left = ov.coord_offset[0];
                        st.top = ov.coord_offset[1];
                        st.flip_x = ov.flip_xor[0];
                        st.flip_y = ov.flip_xor[1];
                        st.zoom_x = ov.zoom_mul[0];
                        st.zoom_y = ov.zoom_mul[1];
                        st.slant_x = ov.slant_offset[0];
                        st.slant_y = ov.slant_offset[1];
                        st.angle_deg = ov.angle_offset_deg;
                        st.opacity = ov.opacity_mul;
                    }
                }
                Ok(Value::Instance(inst))
            }
        })
        .method("getLayerGetter", {
            let sc = s();
            move |vm, args| {
                let layer_name = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let mid = motion_id(args.this(vm));
                let (parent_lid, meta_opt) = mid
                    .map(|id| {
                        let sg = sc.borrow();
                        if let Some(m) = sg.motions.get(&id) {
                            (
                                m.layer_id,
                                lookup_layer_meta(
                                    &sg,
                                    m.layer_id,
                                    &m.chara,
                                    &m.motion,
                                    &layer_name,
                                ),
                            )
                        } else {
                            (None, None)
                        }
                    })
                    .unwrap_or((None, None));
                let inst = SqClass::create_instance(&getter_cls);
                if let Some(st) = inst.borrow_mut().userdata_mut::<SetterGetterState>() {
                    st.motion_id = mid;
                    st.layer_name = layer_name;
                    st.parent_layer_id = parent_lid;
                    if let Some(lm) = meta_opt {
                        st.layer_type = lm.layer_type;
                        st.shape_type = lm.shape_type;
                        st.left = lm.left;
                        st.top = lm.top;
                        st.width = lm.width;
                        st.height = lm.height;
                    }
                }
                Ok(Value::Instance(inst))
            }
        })
        .method("getSyncWaiting", |_, _| Ok(Value::Bool(false)))
        .method("releaseSyncWait", |_, _| Ok(Value::Null))
        .method("getCameraAlive", |_, _| Ok(Value::Bool(false)))
        .method("getCameraOffset", |_, _| Ok(Value::Null))
        .method("getCameraPosition", |_, _| Ok(Value::Null))
        .method("getCameraTarget", |_, _| Ok(Value::Null))
        .method("getCameraFOV", |_, _| Ok(Value::Float(45.0)))
        .method("setIndependentLayerInherit", |vm, args| {
            let b = args.bool(vm, 0);
            mh_mut(args.this(vm), |h| h.indep_inherit = b);
            Ok(Value::Null)
        })
        .method("getIndependentLayerInherit", |vm, args| {
            Ok(Value::Bool(mh_get(
                args.this(vm),
                |h| h.indep_inherit,
                false,
            )))
        })
        .method("setCoordinate", |vm, args| {
            let v = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            mh_mut(args.this(vm), |h| h.coordinate = v);
            Ok(Value::Null)
        })
        .method("getCoordinate", |vm, args| {
            Ok(Value::Int(mh_get(args.this(vm), |h| h.coordinate, 0)))
        })
        .method("setDefaultTransformOrder", |_, _| Ok(Value::Null))
        .method("getDefaultTransformOrder", |_, _| Ok(Value::Int(0)))
        .method("setTransformOrder", |vm, args| {
            let v = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            mh_mut(args.this(vm), |h| h.transform_order = v);
            Ok(Value::Null)
        })
        .method("getTransformOrder", |vm, args| {
            Ok(Value::Int(mh_get(args.this(vm), |h| h.transform_order, 0)))
        })
        .method("extractScreenSizeFromArchive", {
            let vfs_c = Rc::clone(&vfs);
            move |vm, args| {
                let (mut w, mut h) = (1920i32, 1080i32);
                if let Some(arg0) = args.get(vm, 0).cloned() {
                    if let Some(path) = arg0.as_str() {
                        if let Ok(bytes) = vfs_c.borrow_mut().read_file(path) {
                            if let Some(meta) = parse_motion_psb_meta(&bytes, path) {
                                w = meta.screen_width as i32;
                                h = meta.screen_height as i32;
                            }
                        }
                    } else if let Some(inst) = arg0.as_instance() {
                        let g = inst.borrow();
                        if let Some(po) = g.userdata_ref::<PsbObjectData>() {
                            if let Some(meta) = parse_motion_psb_meta(&po.bytes, &po.path) {
                                w = meta.screen_width as i32;
                                h = meta.screen_height as i32;
                            }
                        }
                    }
                }
                let tbl = Table::new_ref();
                tbl.borrow_mut().insert_str("width", Value::Int(w));
                tbl.borrow_mut().insert_str("height", Value::Int(h));
                Ok(Value::Table(tbl))
            }
        })
        .method("extractStereovisionProfileFromArchive", |_, _| {
            Ok(Value::Null)
        })
        .method("modifyRoot", |_, _| Ok(Value::Null))
        .method("setEventEnabled", |vm, args| {
            let b = args.bool(vm, 0);
            mh_mut(args.this(vm), |h| h.event_enabled = b);
            Ok(Value::Null)
        })
        .method("getEventEnabled", |vm, args| {
            Ok(Value::Bool(mh_get(
                args.this(vm),
                |h| h.event_enabled,
                true,
            )))
        })
        .method("registerAlternateTexture", |_, _| Ok(Value::Null))
        .method("unregisterAlternateTexture", |_, _| Ok(Value::Null))
        .method("releaseAllAlternateTextures", |_, _| Ok(Value::Null))
        .method("setDefaultMultiThread", |_, _| Ok(Value::Null))
        .method("getDefaultMultiThread", |_, _| Ok(Value::Bool(false)))
        .method("getAllocedMemorySize", |_, _| Ok(Value::Int(0)))
        .build();

    *motion_cls_slot.borrow_mut() = Some(Rc::clone(&cls));
    cls
}

fn build_emote_class(scene: Rc<RefCell<SceneGraph>>, vfs: Rc<RefCell<Vfs>>) -> ClassRef {
    let s = || Rc::clone(&scene);
    NativeClassBuilder::new()
        .method("constructor", {
            let sc = s();
            let vfs_c = Rc::clone(&vfs);
            move |vm, args| {
                // Inspect owner layer + PSB (path or PSBObject) to parse `m2_motion::MotionData`
                // and discover main/diff timelines.
                let owner_arg = (0..args.len())
                    .find_map(|i| args.get(vm, i).filter(|v| layer_id_of(v).is_some()))
                    .cloned();
                let owner_id = owner_arg.as_ref().and_then(layer_id_of);
                let mut res_path = String::new();
                let mut raw_bytes: Option<Arc<[u8]>> = None;
                let mut main_tls = Vec::new();
                let mut diff_tls = Vec::new();
                for idx in 0..args.len() {
                    if let Some(v) = args.get(vm, idx) {
                        if let Some(p) = v.as_str() {
                            res_path = p.to_owned();
                            if let Ok(bytes) = vfs_c.borrow_mut().read_file(p) {
                                extract_emote_timelines(&bytes, &mut main_tls, &mut diff_tls);
                                raw_bytes = Some(bytes);
                            }
                            break;
                        } else if let Some(inst) = v.as_instance() {
                            let g = inst.borrow();
                            if let Some(po) = g.userdata_ref::<PsbObjectData>() {
                                res_path = po.path.clone();
                                extract_emote_timelines(&po.bytes, &mut main_tls, &mut diff_tls);
                                raw_bytes = Some(Arc::clone(&po.bytes));
                                break;
                            } else if let Some(pv) = g.userdata_ref::<PsbValueData>() {
                                extract_emote_timelines(&pv.bytes, &mut main_tls, &mut diff_tls);
                                raw_bytes = Some(Arc::clone(&pv.bytes));
                                break;
                            }
                        }
                    }
                }
                let mut sg = sc.borrow_mut();
                let data = raw_bytes
                    .as_deref()
                    .and_then(|b| sg.motion_cache.get_or_parse(&res_path, b));
                let lip_sync = sg.lip_sync_level;
                let id = sg.alloc_id();
                sg.emotes.insert(
                    id,
                    EmoteNode {
                        id,
                        owner_id,
                        layer_id: owner_id,
                        priority: 0,
                        resource_path: res_path.clone(),
                        data,
                        visible: true,
                        playing: false,
                        paused: false,
                        tick_count: 0.0,
                        x: 0.0,
                        y: 0.0,
                        offset_x: 0.0,
                        offset_y: 0.0,
                        scale: 1.0,
                        rot: 0.0,
                        speed: 1.0,
                        opacity: 1.0,
                        color: 0xFFFF_FFFF,
                        mirror: false,
                        lip_sync_level: lip_sync,
                        active_timelines: Vec::new(),
                        main_timelines: main_tls,
                        diff_timelines: diff_tls,
                        variables: BTreeMap::new(),
                    },
                );
                if !res_path.is_empty() {
                    sg.events
                        .push(HostEvent::EmoteLoaded { id, path: res_path });
                }
                drop(sg);
                if let Some(inst) = args.this(vm).as_instance().cloned() {
                    inst.borrow_mut().set_userdata(EmoteHandle {
                        id,
                        scene: Rc::downgrade(&sc),
                        owner_val: owner_arg.unwrap_or(Value::Null),
                        queuing: false,
                        mesh_div: 1.0,
                        velvety_limit: 0.0,
                        hair_scale: 1.0,
                        parts_scale: 1.0,
                        bust_scale: 1.0,
                        mirror: false,
                        blink_enabled: true,
                    });
                }
                Ok(Value::Null)
            }
        })
        .method("setOwner", {
            let sc = s();
            move |vm, args| {
                let owner = args.get_or_null(vm, 0).clone();
                let oid = layer_id_of(&owner);
                if let Some(inst) = args.this(vm).as_instance().cloned() {
                    let mut g = inst.borrow_mut();
                    if let Some(h) = g.userdata_mut::<EmoteHandle>() {
                        h.owner_val = owner;
                        if let Some(e) = sc.borrow_mut().emotes.get_mut(&h.id) {
                            e.owner_id = oid;
                            e.layer_id = oid;
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getOwner", |vm, args| {
            let owner = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<EmoteHandle>()
                        .map(|h| h.owner_val.clone())
                })
                .unwrap_or(Value::Null);
            Ok(owner)
        })
        .method("setPriority", {
            let sc = s();
            move |vm, args| {
                let p = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.priority = p;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getPriority", {
            let sc = s();
            move |vm, args| {
                let p = emote_id(args.this(vm))
                    .and_then(|id| sc.borrow().emotes.get(&id).map(|e| e.priority))
                    .unwrap_or(0);
                Ok(Value::Int(p))
            }
        })
        .method("setOffset", {
            let sc = s();
            move |vm, args| {
                let x = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let y = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.offset_x = x;
                        e.offset_y = y;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setOpacity", {
            let sc = s();
            move |vm, args| {
                let o = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.opacity = o;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getOpacity", {
            let sc = s();
            move |vm, args| {
                let o = emote_id(args.this(vm))
                    .and_then(|id| sc.borrow().emotes.get(&id).map(|e| e.opacity))
                    .unwrap_or(1.0);
                Ok(Value::Float(o))
            }
        })
        .method("setSpeed", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.speed = v;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getSpeed", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    emote_id(args.this(vm))
                        .and_then(|id| sc.borrow().emotes.get(&id).map(|e| e.speed))
                        .unwrap_or(1.0),
                ))
            }
        })
        .method("setCoord", {
            let sc = s();
            move |vm, args| {
                let x = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let y = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.x = x;
                        e.y = y;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getLeft", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    emote_id(args.this(vm))
                        .and_then(|id| sc.borrow().emotes.get(&id).map(|e| e.x))
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("getTop", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    emote_id(args.this(vm))
                        .and_then(|id| sc.borrow().emotes.get(&id).map(|e| e.y))
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("setScale", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.scale = v;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getScale", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    emote_id(args.this(vm))
                        .and_then(|id| sc.borrow().emotes.get(&id).map(|e| e.scale))
                        .unwrap_or(1.0),
                ))
            }
        })
        .method("setRot", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.rot = v;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getRot", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(
                    emote_id(args.this(vm))
                        .and_then(|id| sc.borrow().emotes.get(&id).map(|e| e.rot))
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("setColor", {
            let sc = s();
            move |vm, args| {
                let c = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_i32)
                    .unwrap_or(-1) as u32;
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.color = c;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getColor", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(
                    emote_id(args.this(vm))
                        .and_then(|id| sc.borrow().emotes.get(&id).map(|e| e.color as i32))
                        .unwrap_or(-1),
                ))
            }
        })
        .method("setVariable", {
            let sc = s();
            move |vm, args| {
                let k = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let v = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.variables.insert(k, v);
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getVariable", {
            let sc = s();
            move |vm, args| {
                let k = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                Ok(Value::Float(
                    emote_id(args.this(vm))
                        .and_then(|id| {
                            sc.borrow()
                                .emotes
                                .get(&id)
                                .and_then(|e| e.variables.get(k).copied())
                        })
                        .unwrap_or(0.0),
                ))
            }
        })
        .method("setQueuing", |vm, args| {
            let b = args.bool(vm, 0);
            eh_mut(args.this(vm), |h| h.queuing = b);
            Ok(Value::Null)
        })
        .method("getQueuing", |vm, args| {
            Ok(Value::Bool(eh_get(args.this(vm), |h| h.queuing, false)))
        })
        .method("setMeshDivisionRatio", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            eh_mut(args.this(vm), |h| h.mesh_div = v);
            Ok(Value::Null)
        })
        .method("getMeshDivisionRatio", |vm, args| {
            Ok(Value::Float(eh_get(args.this(vm), |h| h.mesh_div, 1.0)))
        })
        .method("setVelvetyTranslateLimitVelocity", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            eh_mut(args.this(vm), |h| h.velvety_limit = v);
            Ok(Value::Null)
        })
        .method("getVelvetyTranslateLimitVelocity", |vm, args| {
            Ok(Value::Float(eh_get(
                args.this(vm),
                |h| h.velvety_limit,
                0.0,
            )))
        })
        .method("startWind", |_, _| Ok(Value::Null))
        .method("stopWind", |_, _| Ok(Value::Null))
        .method("setHairScale", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            eh_mut(args.this(vm), |h| h.hair_scale = v);
            Ok(Value::Null)
        })
        .method("getHairScale", |vm, args| {
            Ok(Value::Float(eh_get(args.this(vm), |h| h.hair_scale, 1.0)))
        })
        .method("setPartsScale", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            eh_mut(args.this(vm), |h| h.parts_scale = v);
            Ok(Value::Null)
        })
        .method("getPartsScale", |vm, args| {
            Ok(Value::Float(eh_get(args.this(vm), |h| h.parts_scale, 1.0)))
        })
        .method("setBustScale", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            eh_mut(args.this(vm), |h| h.bust_scale = v);
            Ok(Value::Null)
        })
        .method("getBustScale", |vm, args| {
            Ok(Value::Float(eh_get(args.this(vm), |h| h.bust_scale, 1.0)))
        })
        .method("setMirror", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                eh_mut(args.this(vm), |h| h.mirror = b);
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.mirror = b;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getMirror", |vm, args| {
            Ok(Value::Bool(eh_get(args.this(vm), |h| h.mirror, false)))
        })
        .method("setBlinkEnabled", |vm, args| {
            let b = args.bool(vm, 0);
            eh_mut(args.this(vm), |h| h.blink_enabled = b);
            Ok(Value::Null)
        })
        .method("getBlinkEnabled", |vm, args| {
            Ok(Value::Bool(eh_get(
                args.this(vm),
                |h| h.blink_enabled,
                true,
            )))
        })
        .method("skip", |_, _| Ok(Value::Null))
        .method("pass", |_, _| Ok(Value::Null))
        .method("setVisible", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.visible = b;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getVisible", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Bool(
                    emote_id(args.this(vm))
                        .and_then(|id| sc.borrow().emotes.get(&id).map(|e| e.visible))
                        .unwrap_or(true),
                ))
            }
        })
        .method("pause", {
            let sc = s();
            move |vm, args| {
                let b = if args.is_empty() {
                    true
                } else {
                    args.bool(vm, 0)
                };
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.paused = b;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("clear", |_, _| Ok(Value::Null))
        .method("setRoundRobin", |_, _| Ok(Value::Null))
        .method("contains", {
            let sc = s();
            move |vm, args| {
                let px = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let py = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let hit = emote_id(args.this(vm)).is_some_and(|id| {
                    let sg = sc.borrow();
                    let Some(e) = sg.emotes.get(&id) else {
                        return false;
                    };
                    if !e.visible || e.opacity <= 0.0 {
                        return false;
                    }
                    let Some(data) = e.data.as_deref() else {
                        return false;
                    };
                    let poff = sg.layer_world_offset(e.layer_id.or(e.owner_id));
                    let mut p = MotionPlayer::new(data);
                    p.set_position(e.x + e.offset_x + poff[0], e.y + e.offset_y + poff[1]);
                    p.set_mirror(e.mirror);
                    for (k, &v) in &e.variables {
                        p.set_variable(k, v);
                    }
                    let mut dl = m2_motion::DrawList::new();
                    p.evaluate(&mut dl);
                    let mut min_x = f32::INFINITY;
                    let mut min_y = f32::INFINITY;
                    let mut max_x = f32::NEG_INFINITY;
                    let mut max_y = f32::NEG_INFINITY;
                    for v in dl.vertices() {
                        min_x = min_x.min(v.pos[0]);
                        min_y = min_y.min(v.pos[1]);
                        max_x = max_x.max(v.pos[0]);
                        max_y = max_y.max(v.pos[1]);
                    }
                    min_x <= max_x && px >= min_x && px < max_x && py >= min_y && py < max_y
                });
                Ok(Value::Bool(hit))
            }
        })
        .method("hitTest", {
            let sc = s();
            move |vm, args| {
                let px = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let py = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let hit = emote_id(args.this(vm)).is_some_and(|id| {
                    let sg = sc.borrow();
                    let Some(e) = sg.emotes.get(&id) else {
                        return false;
                    };
                    let Some(data) = e.data.as_deref() else {
                        return false;
                    };
                    let poff = sg.layer_world_offset(e.layer_id.or(e.owner_id));
                    let mut p = MotionPlayer::new(data);
                    p.set_position(e.x + e.offset_x + poff[0], e.y + e.offset_y + poff[1]);
                    p.set_mirror(e.mirror);
                    let mut dl = m2_motion::DrawList::new();
                    p.evaluate(&mut dl);
                    let mut min_x = f32::INFINITY;
                    let mut min_y = f32::INFINITY;
                    let mut max_x = f32::NEG_INFINITY;
                    let mut max_y = f32::NEG_INFINITY;
                    for v in dl.vertices() {
                        min_x = min_x.min(v.pos[0]);
                        min_y = min_y.min(v.pos[1]);
                        max_x = max_x.max(v.pos[0]);
                        max_y = max_y.max(v.pos[1]);
                    }
                    min_x <= max_x && px >= min_x && px < max_x && py >= min_y && py < max_y
                });
                Ok(Value::Bool(hit))
            }
        })
        .method("getMarkerPosition", {
            let sc = s();
            move |vm, args| {
                let label = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                let (x, y) = emote_id(args.this(vm))
                    .and_then(|id| {
                        let sg = sc.borrow();
                        let e = sg.emotes.get(&id)?;
                        let data = e.data.as_deref()?;
                        let poff = sg.layer_world_offset(e.layer_id.or(e.owner_id));
                        let mut p = MotionPlayer::new(data);
                        p.set_position(e.x + e.offset_x + poff[0], e.y + e.offset_y + poff[1]);
                        p.set_mirror(e.mirror);
                        for (k, &v) in &e.variables {
                            p.set_variable(k, v);
                        }
                        p.get_marker_position(label).map(|pos| (pos[0], pos[1]))
                    })
                    .unwrap_or((0.0, 0.0));
                let t = Table::new_ref();
                t.borrow_mut().insert_str("x", Value::Float(x));
                t.borrow_mut().insert_str("y", Value::Float(y));
                Ok(Value::Table(t))
            }
        })
        .method("playTimeline", {
            let sc = s();
            move |vm, args| {
                let label = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.playing = true;
                        if !label.is_empty() && !e.active_timelines.contains(&label) {
                            e.active_timelines.push(label);
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("stopTimeline", {
            let sc = s();
            move |vm, args| {
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        if let Some(lbl) = args.get(vm, 0).and_then(Value::as_str) {
                            e.active_timelines.retain(|t| t != lbl);
                        } else {
                            e.active_timelines.clear();
                        }
                        if e.active_timelines.is_empty() {
                            e.playing = false;
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getTimelinePlaying", |_, _| Ok(Value::Bool(false)))
        .method("setTimelineBlendRatio", |_, _| Ok(Value::Null))
        .method("getTimelineBlendRatio", |_, _| Ok(Value::Float(1.0)))
        .method("fadeInTimeline", |_, _| Ok(Value::Null))
        .method("fadeOutTimeline", |_, _| Ok(Value::Null))
        .method("getLoopTimeline", |_, _| Ok(Value::Bool(false)))
        .method("getPlayingTimelineInfoList", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("getMainTimelineLabelList", {
            let sc = s();
            move |vm, args| {
                let arr: Vec<Value> = emote_id(args.this(vm))
                    .and_then(|id| {
                        sc.borrow()
                            .emotes
                            .get(&id)
                            .map(|e| e.main_timelines.iter().map(|s| Value::string(s)).collect())
                    })
                    .unwrap_or_default();
                Ok(Value::Array(Rc::new(RefCell::new(arr))))
            }
        })
        .method("getDiffTimelineLabelList", {
            let sc = s();
            move |vm, args| {
                let arr: Vec<Value> = emote_id(args.this(vm))
                    .and_then(|id| {
                        sc.borrow()
                            .emotes
                            .get(&id)
                            .map(|e| e.diff_timelines.iter().map(|s| Value::string(s)).collect())
                    })
                    .unwrap_or_default();
                Ok(Value::Array(Rc::new(RefCell::new(arr))))
            }
        })
        .method("playMotion", {
            let sc = s();
            move |vm, args| {
                let label = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                if let Some(id) = emote_id(args.this(vm)) {
                    if let Some(e) = sc.borrow_mut().emotes.get_mut(&id) {
                        e.playing = true;
                        if !label.is_empty() && !e.active_timelines.contains(&label) {
                            e.active_timelines.push(label);
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("stopMotion", |_, _| Ok(Value::Null))
        .method("getMotionPlaying", |_, _| Ok(Value::Bool(false)))
        .method("setMotionBlendRatio", |_, _| Ok(Value::Null))
        .method("getMotionBlendRatio", |_, _| Ok(Value::Float(1.0)))
        .method("fadeInMotion", |_, _| Ok(Value::Null))
        .method("fadeOutMotion", |_, _| Ok(Value::Null))
        .method("getLoopMotion", |_, _| Ok(Value::Bool(false)))
        .method("getPlayingMotionInfoList", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("getMainMotionLabelList", {
            let sc = s();
            move |vm, args| {
                let arr: Vec<Value> = emote_id(args.this(vm))
                    .and_then(|id| {
                        sc.borrow()
                            .emotes
                            .get(&id)
                            .map(|e| e.main_timelines.iter().map(|s| Value::string(s)).collect())
                    })
                    .unwrap_or_default();
                Ok(Value::Array(Rc::new(RefCell::new(arr))))
            }
        })
        .method("getDiffMotionLabelList", {
            let sc = s();
            move |vm, args| {
                let arr: Vec<Value> = emote_id(args.this(vm))
                    .and_then(|id| {
                        sc.borrow()
                            .emotes
                            .get(&id)
                            .map(|e| e.diff_timelines.iter().map(|s| Value::string(s)).collect())
                    })
                    .unwrap_or_default();
                Ok(Value::Array(Rc::new(RefCell::new(arr))))
            }
        })
        .method("assignState", |_, _| Ok(Value::Null))
        .method("getAnimating", |_, _| Ok(Value::Bool(false)))
        .method("startRecordAPILog", |_, _| Ok(Value::Null))
        .method("stopRecordAPILog", |_, _| Ok(Value::Null))
        .method("getRecordingAPILog", |_, _| Ok(Value::Bool(false)))
        .method("startReplayAPILog", |_, _| Ok(Value::Null))
        .method("stopReplayAPILog", |_, _| Ok(Value::Null))
        .method("getReplayingAPILog", |_, _| Ok(Value::Bool(false)))
        .method("clearAPILog", |_, _| Ok(Value::Null))
        .method("setAPILog", |_, _| Ok(Value::Null))
        .method("getAPILog", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("describeMeshChainStructure", |_, _| Ok(Value::Null))
        .method("configureCoordinateSystem", |_, _| Ok(Value::Null))
        .build()
}

fn extract_emote_timelines(bytes: &[u8], main_out: &mut Vec<String>, diff_out: &mut Vec<String>) {
    let Ok(psb) = PsbRef::parse(bytes) else {
        return;
    };
    let Ok(root) = psb.root_object() else {
        return;
    };
    if let Ok(Some(ValueRef::Object(objs))) = root.get("objectChildren") {
        let _ = objs.for_each_entry(|_, cval| {
            if let Some(cobj) = cval.as_object() {
                if let Ok(Some(ValueRef::Object(motions))) = cobj.get("motion") {
                    let _ = motions.for_each_entry(|name, _| {
                        if name.starts_with("diff_") {
                            diff_out.push(name.to_owned());
                        } else {
                            main_out.push(name.to_owned());
                        }
                        Ok(())
                    });
                }
            }
            Ok(())
        });
    }
}

fn psb_val_f32(v: ValueRef<'_>) -> Option<f32> {
    v.as_f64()
        .map(|f| f as f32)
        .or_else(|| v.as_i64().map(|i| i as f32))
}

/// Recursively collects layer names (top-level only for `getLayerNames`), types, shape types,
/// and initial bounding boxes from a PSB `layer` / `children` list.
fn collect_motion_layers(layers: m2_archive::ListRef<'_>, depth: usize, clip: &mut MotionClipMeta) {
    for item in layers.iter().flatten() {
        let Some(lobj) = item.as_object() else {
            continue;
        };
        if let Ok(Some(ValueRef::String(lbl))) = lobj.get("label") {
            let layer_type = lobj
                .get("type")
                .ok()
                .flatten()
                .and_then(|v| v.as_i64())
                .unwrap_or(0) as i32;
            let shape_type = lobj
                .get("shape")
                .ok()
                .flatten()
                .and_then(|v| v.as_i64())
                .unwrap_or(2) as i32;
            let mut left = 0.0f32;
            let mut top = 0.0f32;
            let mut width = 1280.0f32;
            let mut height = 240.0f32;
            if let Ok(Some(ValueRef::List(flist))) = lobj.get("frameList") {
                for fitem in flist.iter().flatten() {
                    if let Some(fobj) = fitem.as_object() {
                        if let Ok(Some(ValueRef::Object(cobj))) = fobj.get("content") {
                            if let Ok(Some(ValueRef::List(coord))) = cobj.get("coord") {
                                if let Ok(Some(x)) = coord.get(0) {
                                    left = psb_val_f32(x).unwrap_or(left);
                                }
                                if let Ok(Some(y)) = coord.get(1) {
                                    top = psb_val_f32(y).unwrap_or(top);
                                }
                            }
                            if let Ok(Some(ValueRef::List(sz))) = cobj.get("size") {
                                if let Ok(Some(w)) = sz.get(0) {
                                    width = psb_val_f32(w).unwrap_or(width).abs().max(1.0);
                                }
                                if let Ok(Some(h)) = sz.get(1) {
                                    height = psb_val_f32(h).unwrap_or(height).abs().max(1.0);
                                }
                            } else if let Ok(Some(ValueRef::List(zm))) = cobj.get("zoom") {
                                if let Ok(Some(w)) = zm.get(0) {
                                    let zv = psb_val_f32(w).unwrap_or(0.0).abs();
                                    if zv > 16.0 {
                                        width = zv;
                                    }
                                }
                                if let Ok(Some(h)) = zm.get(1) {
                                    let zv = psb_val_f32(h).unwrap_or(0.0).abs();
                                    if zv > 16.0 {
                                        height = zv;
                                    }
                                }
                            }
                            break;
                        }
                    }
                }
            }
            if depth == 0 && !clip.layer_names.iter().any(|n| n == lbl) {
                clip.layer_names.push(lbl.to_owned());
            }
            clip.layers.insert(
                lbl.to_owned(),
                MotionLayerMeta {
                    layer_type,
                    shape_type,
                    left,
                    top,
                    width,
                    height,
                },
            );
        }
        if let Ok(Some(ValueRef::List(children))) = lobj.get("children") {
            collect_motion_layers(children, depth + 1, clip);
        }
    }
}

fn lookup_clip_meta(
    sg: &SceneGraph,
    layer_id: Option<u64>,
    chara: &str,
    motion: &str,
) -> (f32, f32, Vec<String>) {
    let res = layer_id
        .and_then(|lid| sg.layer_motion_resources.get(&lid))
        .and_then(|map| map.get(chara))
        .or_else(|| sg.global_motion_resources.get(chara));
    if let Some(meta) = res {
        if let Some(clips) = meta.chara_motions.get(chara) {
            if let Some(clip) = clips.get(motion) {
                return (clip.last_time, clip.loop_time, clip.layer_names.clone());
            }
        }
    }
    (0.0, -1.0, Vec::new())
}

fn lookup_layer_meta(
    sg: &SceneGraph,
    layer_id: Option<u64>,
    chara: &str,
    motion: &str,
    layer_name: &str,
) -> Option<MotionLayerMeta> {
    let res = layer_id
        .and_then(|lid| sg.layer_motion_resources.get(&lid))
        .and_then(|map| map.get(chara))
        .or_else(|| sg.global_motion_resources.get(chara));
    if let Some(meta) = res {
        if let Some(clips) = meta.chara_motions.get(chara) {
            if let Some(clip) = clips.get(motion) {
                if let Some(&lm) = clip.layers.get(layer_name) {
                    return Some(lm);
                }
            }
            // Fall back to any clip of the same character (e.g. before `play()` sets clip name).
            for clip in clips.values() {
                if let Some(&lm) = clip.layers.get(layer_name) {
                    return Some(lm);
                }
            }
        }
    }
    // Fall back across registered resources on the same layer or globally (e.g. nested motions).
    if let Some(lid) = layer_id {
        if let Some(map) = sg.layer_motion_resources.get(&lid) {
            for meta in map.values() {
                for clips in meta.chara_motions.values() {
                    for clip in clips.values() {
                        if let Some(&lm) = clip.layers.get(layer_name) {
                            return Some(lm);
                        }
                    }
                }
            }
        }
    }
    None
}

fn motion_id(val: &Value) -> Option<u64> {
    val.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<MotionHandle>().map(|h| h.id))
}

fn mh_mut(val: &Value, f: impl FnOnce(&mut MotionHandle)) {
    if let Some(i) = val.as_instance() {
        if let Some(h) = i.borrow_mut().userdata_mut::<MotionHandle>() {
            f(h);
        }
    }
}

fn mh_get<T: Copy>(val: &Value, f: impl FnOnce(&MotionHandle) -> T, default: T) -> T {
    val.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<MotionHandle>().map(f))
        .unwrap_or(default)
}

fn emote_id(val: &Value) -> Option<u64> {
    val.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<EmoteHandle>().map(|h| h.id))
}

fn eh_mut(val: &Value, f: impl FnOnce(&mut EmoteHandle)) {
    if let Some(i) = val.as_instance() {
        if let Some(h) = i.borrow_mut().userdata_mut::<EmoteHandle>() {
            f(h);
        }
    }
}

fn eh_get<T: Copy>(val: &Value, f: impl FnOnce(&EmoteHandle) -> T, default: T) -> T {
    val.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<EmoteHandle>().map(f))
        .unwrap_or(default)
}

fn sg_get<T: Copy>(val: &Value, f: impl FnOnce(&SetterGetterState) -> T, default: T) -> T {
    val.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<SetterGetterState>().map(f))
        .unwrap_or(default)
}
