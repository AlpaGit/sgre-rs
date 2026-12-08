//! M2LIB `Motion` (`0x1402799f0`), `MotionLayerSetter` (`0x14027ef50`),
//! `MotionLayerGetter` (`0x14027e0c0`), and `Emote` (`0x1402afef0`) native classes.
//!
//! Loads real PSB motion/E-mote metadata (character names, motion clips, `lastTime`, `loopTime`,
//! layer names, screen size) via `m2-archive::PsbRef` and records all active timelines, variables,
//! and playback state in the headless [`SceneGraph`].

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use m2_archive::{PsbRef, ValueRef};
use m2_squirrel::{ClassRef, NativeClassBuilder, SqClass, SqString, Table, Value, Vm};

use crate::native::graphics::layer_id_of;
use crate::psb_bridge::{PsbObjectData, PsbValueData};
use crate::scene::{
    EmoteNode, HostEvent, MotionClipMeta, MotionLayerMeta, MotionNode, MotionResourceMeta,
    SceneGraph,
};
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

struct SetterGetterState {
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
    queuing: bool,
    mesh_div: f32,
    velvety_limit: f32,
    hair_scale: f32,
    parts_scale: f32,
    bust_scale: f32,
    mirror: bool,
    blink_enabled: bool,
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
    let setter_cls = build_setter_class();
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

fn build_setter_class() -> ClassRef {
    NativeClassBuilder::new()
        .userdata(SetterGetterState::default)
        .method("constructor", |_, _| Ok(Value::Null))
        .method("setVisible", |vm, args| {
            let b = args.bool(vm, 0);
            sg_mut(args.this(vm), |s| s.visible = b);
            Ok(Value::Null)
        })
        .method("getVisible", |vm, args| {
            Ok(Value::Bool(sg_get(args.this(vm), |s| s.visible, true)))
        })
        .method("setBranchVisible", |vm, args| {
            let b = args.bool(vm, 0);
            sg_mut(args.this(vm), |s| s.branch_visible = b);
            Ok(Value::Null)
        })
        .method("getBranchVisible", |vm, args| {
            Ok(Value::Bool(sg_get(
                args.this(vm),
                |s| s.branch_visible,
                true,
            )))
        })
        .method("setCoord", |vm, args| {
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let y = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            sg_mut(args.this(vm), |s| {
                s.left = x;
                s.top = y;
            });
            Ok(Value::Null)
        })
        .method("setLeft", |vm, args| {
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            sg_mut(args.this(vm), |s| s.left = x);
            Ok(Value::Null)
        })
        .method("getLeft", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.left, 0.0)))
        })
        .method("setTop", |vm, args| {
            let y = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            sg_mut(args.this(vm), |s| s.top = y);
            Ok(Value::Null)
        })
        .method("getTop", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.top, 0.0)))
        })
        .method("setFlip", |vm, args| {
            let fx = args.bool(vm, 0);
            let fy = args.bool(vm, 1);
            sg_mut(args.this(vm), |s| {
                s.flip_x = fx;
                s.flip_y = fy;
            });
            Ok(Value::Null)
        })
        .method("setFlipX", |vm, args| {
            let b = args.bool(vm, 0);
            sg_mut(args.this(vm), |s| s.flip_x = b);
            Ok(Value::Null)
        })
        .method("setFlipY", |vm, args| {
            let b = args.bool(vm, 0);
            sg_mut(args.this(vm), |s| s.flip_y = b);
            Ok(Value::Null)
        })
        .method("getFlipX", |vm, args| {
            Ok(Value::Bool(sg_get(args.this(vm), |s| s.flip_x, false)))
        })
        .method("getFlipY", |vm, args| {
            Ok(Value::Bool(sg_get(args.this(vm), |s| s.flip_y, false)))
        })
        .method("setZoom", |vm, args| {
            let zx = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            let zy = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(zx);
            sg_mut(args.this(vm), |s| {
                s.zoom_x = zx;
                s.zoom_y = zy;
            });
            Ok(Value::Null)
        })
        .method("setZoomX", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            sg_mut(args.this(vm), |s| s.zoom_x = v);
            Ok(Value::Null)
        })
        .method("setZoomY", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            sg_mut(args.this(vm), |s| s.zoom_y = v);
            Ok(Value::Null)
        })
        .method("getZoomX", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.zoom_x, 1.0)))
        })
        .method("getZoomY", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.zoom_y, 1.0)))
        })
        .method("setSlant", |vm, args| {
            let sx = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let sy = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            sg_mut(args.this(vm), |s| {
                s.slant_x = sx;
                s.slant_y = sy;
            });
            Ok(Value::Null)
        })
        .method("setSlantX", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            sg_mut(args.this(vm), |s| s.slant_x = v);
            Ok(Value::Null)
        })
        .method("setSlantY", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            sg_mut(args.this(vm), |s| s.slant_y = v);
            Ok(Value::Null)
        })
        .method("getSlantX", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.slant_x, 0.0)))
        })
        .method("getSlantY", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.slant_y, 0.0)))
        })
        .method("setAngleDeg", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            sg_mut(args.this(vm), |s| s.angle_deg = v);
            Ok(Value::Null)
        })
        .method("setAngleRad", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            sg_mut(args.this(vm), |s| s.angle_deg = v.to_degrees());
            Ok(Value::Null)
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
        .method("setOpacity", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            sg_mut(args.this(vm), |s| s.opacity = v);
            Ok(Value::Null)
        })
        .method("getOpacity", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.opacity, 1.0)))
        })
        .build()
}

fn create_child_motion_instance(
    mcls: &ClassRef,
    scene: &Rc<RefCell<SceneGraph>>,
    parent_layer_id: Option<u64>,
) -> Value {
    let inst = SqClass::create_instance(mcls);
    let mut sg = scene.borrow_mut();
    let id = sg.alloc_id();
    sg.motions.insert(
        id,
        MotionNode {
            id,
            layer_id: parent_layer_id,
            chara: String::new(),
            motion: String::new(),
            visible: true,
            playing: false,
            paused: false,
            tick_count: 0.0,
            speed: 1.0,
            last_time: 0.0,
            loop_time: -1.0,
            priority: 0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
            zoom_x: 1.0,
            zoom_y: 1.0,
            angle_deg: 0.0,
            opacity: 1.0,
            variables: BTreeMap::new(),
            layer_names: Vec::new(),
        },
    );
    drop(sg);
    inst.borrow_mut().set_userdata(MotionHandle {
        id,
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
    NativeClassBuilder::new()
        .userdata(SetterGetterState::default)
        .method("constructor", |_, _| Ok(Value::Null))
        .method("getVisible", |vm, args| {
            Ok(Value::Bool(sg_get(args.this(vm), |s| s.visible, true)))
        })
        .method("getBranchVisible", |vm, args| {
            Ok(Value::Bool(sg_get(
                args.this(vm),
                |s| s.branch_visible,
                true,
            )))
        })
        .method("getLayerVisible", |vm, args| {
            Ok(Value::Bool(sg_get(args.this(vm), |s| s.visible, true)))
        })
        .method("getLeft", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.left, 0.0)))
        })
        .method("getTop", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.top, 0.0)))
        })
        .method("getFlipX", |vm, args| {
            Ok(Value::Bool(sg_get(args.this(vm), |s| s.flip_x, false)))
        })
        .method("getFlipY", |vm, args| {
            Ok(Value::Bool(sg_get(args.this(vm), |s| s.flip_y, false)))
        })
        .method("getZoomX", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.zoom_x, 1.0)))
        })
        .method("getZoomY", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.zoom_y, 1.0)))
        })
        .method("getSlantX", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.slant_x, 0.0)))
        })
        .method("getSlantY", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.slant_y, 0.0)))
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
        .method("getOpacity", |vm, args| {
            Ok(Value::Float(sg_get(args.this(vm), |s| s.opacity, 1.0)))
        })
        .method("getMotion", move |vm, args| {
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
            let (layer_type, parent_lid) = inst
                .borrow()
                .userdata_ref::<SetterGetterState>()
                .map(|s| (s.layer_type, s.parent_layer_id))
                .unwrap_or((0, None));
            if layer_type != 3 {
                return Ok(Value::Null);
            }
            if let Some(mcls) = motion_cls_slot.borrow().as_ref() {
                let mv = create_child_motion_instance(mcls, &scene, parent_lid);
                if let Some(st) = inst.borrow_mut().userdata_mut::<SetterGetterState>() {
                    st.sub_motion = Some(mv.clone());
                }
                return Ok(mv);
            }
            Ok(Value::Null)
        })
        // Verified at `sgre_steam.exe` `0x140278180`: returns shape table with `type` and bounds.
        .method("getShape", |vm, args| {
            let (shape_type, left, top, width, height) = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<SetterGetterState>()
                        .map(|s| (s.shape_type, s.left, s.top, s.width, s.height))
                })
                .unwrap_or((2, 0.0, 0.0, 1280.0, 240.0));
            let t = Table::with_capacity_ref(7);
            {
                let mut m = t.borrow_mut();
                m.insert_str("type", Value::Int(shape_type));
                m.insert_str("x", Value::Float(left));
                m.insert_str("y", Value::Float(top));
                m.insert_str("left", Value::Float(left));
                m.insert_str("top", Value::Float(top));
                m.insert_str("right", Value::Float(left + width));
                m.insert_str("bottom", Value::Float(top + height));
                m.insert_str("width", Value::Float(width));
                m.insert_str("height", Value::Float(height));
            }
            Ok(Value::Table(t))
        })
        .method("getPosition", |vm, args| {
            let (x, y) = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<SetterGetterState>()
                        .map(|s| (s.left, s.top))
                })
                .unwrap_or((0.0, 0.0));
            let t = Table::new_ref();
            {
                let mut m = t.borrow_mut();
                m.insert_str("x", Value::Float(x));
                m.insert_str("y", Value::Float(y));
                m.insert_str("z", Value::Float(0.0));
            }
            Ok(Value::Table(t))
        })
        .method("getType", |vm, args| {
            let ty = sg_get(args.this(vm), |s| s.layer_type, 0);
            Ok(Value::Int(ty))
        })
        .method("getChildren", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("contains", |_, _| Ok(Value::Bool(false)))
        .method("containsArea", |_, _| Ok(Value::Bool(false)))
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
                sg.motions.insert(
                    id,
                    MotionNode {
                        id,
                        layer_id,
                        chara,
                        motion,
                        visible: true,
                        playing: false,
                        paused: false,
                        tick_count: 0.0,
                        speed: 1.0,
                        last_time,
                        loop_time,
                        priority: 0,
                        x: 0.0,
                        y: 0.0,
                        z: 0.0,
                        zoom_x: 1.0,
                        zoom_y: 1.0,
                        angle_deg: 0.0,
                        opacity: 1.0,
                        variables: BTreeMap::new(),
                        layer_names,
                    },
                );
                drop(sg);
                if let Some(inst) = args.this(vm).as_instance().cloned() {
                    inst.borrow_mut().set_userdata(MotionHandle {
                        id,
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
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.variables.insert(key, val);
                    }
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
                    if let Some(m) = sg.motions.get_mut(&id) {
                        m.chara = chara;
                        m.last_time = lt;
                        m.loop_time = lo;
                        m.layer_names = lnames;
                    }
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
                    if let Some(m) = sg.motions.get_mut(&id) {
                        m.motion = mname.clone();
                        m.last_time = lt;
                        m.loop_time = lo;
                        m.layer_names = lnames;
                        m.tick_count = 0.0;
                        m.playing = true;
                        m.paused = false;
                    }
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
                    }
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
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.tick_count = t;
                    }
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
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.tick_count += dt * m.speed;
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setVisible", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                if let Some(id) = motion_id(args.this(vm)) {
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.visible = b;
                    }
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
        .method("getBoundsTop", |_, _| Ok(Value::Float(0.0)))
        .method("getBoundsBottom", |_, _| Ok(Value::Float(1080.0)))
        .method("getBoundsLeft", |_, _| Ok(Value::Float(0.0)))
        .method("getBoundsRight", |_, _| Ok(Value::Float(1920.0)))
        .method("setFlip", |vm, args| {
            let fx = args.bool(vm, 0);
            let fy = args.bool(vm, 1);
            mh_mut(args.this(vm), |h| {
                h.flip_x = fx;
                h.flip_y = fy;
            });
            Ok(Value::Null)
        })
        .method("setFlipX", |vm, args| {
            let b = args.bool(vm, 0);
            mh_mut(args.this(vm), |h| h.flip_x = b);
            Ok(Value::Null)
        })
        .method("setFlipY", |vm, args| {
            let b = args.bool(vm, 0);
            mh_mut(args.this(vm), |h| h.flip_y = b);
            Ok(Value::Null)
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
        .method("setSlant", |vm, args| {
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
            Ok(Value::Null)
        })
        .method("setSlantX", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            mh_mut(args.this(vm), |h| h.slant_x = v);
            Ok(Value::Null)
        })
        .method("setSlantY", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            mh_mut(args.this(vm), |h| h.slant_y = v);
            Ok(Value::Null)
        })
        .method("getSlantX", |vm, args| {
            Ok(Value::Float(mh_get(args.this(vm), |h| h.slant_x, 0.0)))
        })
        .method("getSlantY", |vm, args| {
            Ok(Value::Float(mh_get(args.this(vm), |h| h.slant_y, 0.0)))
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
                    if let Some(m) = sc.borrow_mut().motions.get_mut(&id) {
                        m.opacity = o;
                    }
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
        .method("setColorFilter", |_, _| Ok(Value::Null))
        .method("setColorWeight", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            mh_mut(args.this(vm), |h| h.color_weight = v);
            Ok(Value::Null)
        })
        .method("getColorWeight", |vm, args| {
            Ok(Value::Float(mh_get(args.this(vm), |h| h.color_weight, 0.0)))
        })
        .method("setEmissiveColor", |vm, args| {
            let v = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            mh_mut(args.this(vm), |h| h.emissive = v);
            Ok(Value::Null)
        })
        .method("getEmissiveColor", |vm, args| {
            Ok(Value::Int(mh_get(args.this(vm), |h| h.emissive, 0)))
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
        .method("animateCoord", |_, _| Ok(Value::Null))
        .method("animatePosition", |_, _| Ok(Value::Null))
        .method("animateZoom", |_, _| Ok(Value::Null))
        .method("animateSlant", |_, _| Ok(Value::Null))
        .method("animateAngleRad", |_, _| Ok(Value::Null))
        .method("animateAngleDeg", |_, _| Ok(Value::Null))
        .method("animateOpacity", |_, _| Ok(Value::Null))
        .method("animateColorFilter", |_, _| Ok(Value::Null))
        .method("animateColorWeight", |_, _| Ok(Value::Null))
        .method("animateEmissiveColor", |_, _| Ok(Value::Null))
        .method("animateVariable", |_, _| Ok(Value::Null))
        .method("stopAnime", |_, _| Ok(Value::Null))
        .method("getAnimating", |_, _| Ok(Value::Bool(false)))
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
        .method("contains", |_, _| Ok(Value::Bool(false)))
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
            move |_, _| {
                if let Some(mcls) = cls_for_layer_motion.borrow().as_ref() {
                    let inst = SqClass::create_instance(mcls);
                    let mut sg = sc.borrow_mut();
                    let id = sg.alloc_id();
                    sg.motions.insert(
                        id,
                        MotionNode {
                            id,
                            layer_id: None,
                            chara: String::new(),
                            motion: String::new(),
                            visible: true,
                            playing: false,
                            paused: false,
                            tick_count: 0.0,
                            speed: 1.0,
                            last_time: 0.0,
                            loop_time: -1.0,
                            priority: 0,
                            x: 0.0,
                            y: 0.0,
                            z: 0.0,
                            zoom_x: 1.0,
                            zoom_y: 1.0,
                            angle_deg: 0.0,
                            opacity: 1.0,
                            variables: BTreeMap::new(),
                            layer_names: Vec::new(),
                        },
                    );
                    drop(sg);
                    inst.borrow_mut().set_userdata(MotionHandle {
                        id,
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
                    return Ok(Value::Instance(inst));
                }
                Ok(Value::Null)
            }
        })
        .method("getLayerSetter", move |_, _| {
            Ok(Value::Instance(SqClass::create_instance(&setter_cls)))
        })
        .method("getLayerGetter", {
            let sc = s();
            move |vm, args| {
                let layer_name = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                let (parent_lid, meta_opt) = motion_id(args.this(vm))
                    .map(|id| {
                        let sg = sc.borrow();
                        if let Some(m) = sg.motions.get(&id) {
                            (
                                m.layer_id,
                                lookup_layer_meta(&sg, m.layer_id, &m.chara, &m.motion, layer_name),
                            )
                        } else {
                            (None, None)
                        }
                    })
                    .unwrap_or((None, None));
                let inst = SqClass::create_instance(&getter_cls);
                if let Some(st) = inst.borrow_mut().userdata_mut::<SetterGetterState>() {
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
                // Inspect PSB if passed as path or PSBObject to discover main/diff timelines.
                let mut res_path = String::new();
                let mut main_tls = Vec::new();
                let mut diff_tls = Vec::new();
                for idx in 0..args.len() {
                    if let Some(v) = args.get(vm, idx) {
                        if let Some(p) = v.as_str() {
                            res_path = p.to_owned();
                            if let Ok(bytes) = vfs_c.borrow_mut().read_file(p) {
                                extract_emote_timelines(&bytes, &mut main_tls, &mut diff_tls);
                            }
                            break;
                        } else if let Some(inst) = v.as_instance() {
                            let g = inst.borrow();
                            if let Some(po) = g.userdata_ref::<PsbObjectData>() {
                                res_path = po.path.clone();
                                extract_emote_timelines(&po.bytes, &mut main_tls, &mut diff_tls);
                                break;
                            } else if let Some(pv) = g.userdata_ref::<PsbValueData>() {
                                extract_emote_timelines(&pv.bytes, &mut main_tls, &mut diff_tls);
                                break;
                            }
                        }
                    }
                }
                let mut sg = sc.borrow_mut();
                let id = sg.alloc_id();
                sg.emotes.insert(
                    id,
                    EmoteNode {
                        id,
                        resource_path: res_path.clone(),
                        visible: true,
                        playing: false,
                        paused: false,
                        x: 0.0,
                        y: 0.0,
                        scale: 1.0,
                        rot: 0.0,
                        speed: 1.0,
                        color: 0xFFFF_FFFF,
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
        .method("setMirror", |vm, args| {
            let b = args.bool(vm, 0);
            eh_mut(args.this(vm), |h| h.mirror = b);
            Ok(Value::Null)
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
        .method("contains", |_, _| Ok(Value::Bool(false)))
        .method("hitTest", |_, _| Ok(Value::Bool(false)))
        .method("getMarkerPosition", |_, _| {
            let t = Table::new_ref();
            t.borrow_mut().insert_str("x", Value::Float(0.0));
            t.borrow_mut().insert_str("y", Value::Float(0.0));
            Ok(Value::Table(t))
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

fn sg_mut(val: &Value, f: impl FnOnce(&mut SetterGetterState)) {
    if let Some(i) = val.as_instance() {
        if let Some(s) = i.borrow_mut().userdata_mut::<SetterGetterState>() {
            f(s);
        }
    }
}

fn sg_get<T: Copy>(val: &Value, f: impl FnOnce(&SetterGetterState) -> T, default: T) -> T {
    val.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<SetterGetterState>().map(f))
        .unwrap_or(default)
}
