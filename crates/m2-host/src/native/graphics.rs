//! M2LIB visual scene classes (`Screen`, `ScreenProjection`, `LayerBase`, `MotionLayerBase`,
//! `Layer`, `LayerView`, `LayerFolder`, `LayerProxy`, `Image`, `Picture`, `LayerPicture`,
//! `LayerRaster`, `RawImage`, `RawImageEx`, `RawTex`, `LayerRawTex`, `FillRect`, `Capture`,
//! `Captured`, `LayerCaptured`, `DrawObject`, `LayerDraw`, `NativeTextureRef`,
//! `VertexModulator`, `RasterVertexModulator`, `DistortionVertexModulator`, `Jpeg`, `Png`, `Blend2D`).
//!
//! All layer/drawable instances register into the shared headless [`SceneGraph`].

use std::cell::RefCell;
use std::rc::{Rc, Weak};
use std::sync::Arc;

use m2_archive::PsbRef;
use m2_squirrel::{ClassRef, NativeClassBuilder, SqClass, SqString, Table, Value, Vm, VmError};

use crate::motion_runtime::motion_contains;
use crate::native::motion::parse_motion_psb_meta;
use crate::psb_bridge::{BinaryData, PsbClasses, PsbObjectData, PsbValueData};
use crate::scene::{LayerKind, LayerNode, SceneGraph};
use crate::tween::{TweenTarget, TweenValue};
use crate::vfs::Vfs;

/// Extra transform/link state attached lazily to `AffineLayer` (`SQAffineLayer`, `0x14005a520`).
#[derive(Debug, Clone, Default)]
pub struct AffineState {
    pub props: std::collections::HashMap<&'static str, f32>,
    pub bools: std::collections::HashMap<&'static str, bool>,
    pub link: Value,
}

/// Userdata stored in every `LayerBase`-derived or drawable Squirrel instance.
#[derive(Debug)]
pub struct LayerHandle {
    pub id: u64,
    scene: Weak<RefCell<SceneGraph>>,
    pub owner_val: Value,
    pub width: f32,
    pub height: f32,
    pub offset_x: f32,
    pub offset_y: f32,
    pub scale_x: f32,
    pub scale_y: f32,
    pub angle_deg: f32,
    pub smoothing: bool,
    pub visible: bool,
    pub opacity: f32,
    pub color: u32,
    pub blend_mode: i32,
    pub priority: i32,
    pub raster: f32,
    pub raster_cycle: f32,
    pub raster_lines: f32,
    pub raster_time: f32,
    pub motion_int_align: bool,
    pub motion_mask_clip: bool,
    pub resource_path: Option<String>,
    /// Populated on `AffineLayer` instances; `None` for ordinary layers to avoid HashMap overhead.
    pub affine: Option<Box<AffineState>>,
}

impl Drop for LayerHandle {
    fn drop(&mut self) {
        if let Some(sc) = self.scene.upgrade()
            && let Ok(mut sg) = sc.try_borrow_mut()
        {
            sg.layers.remove(&self.id);
            sg.layer_motion_resources.remove(&self.id);
            sg.layer_motion_data.remove(&self.id);
            sg.stop_tweens(self.id);
        }
    }
}

impl LayerHandle {
    fn new(id: u64, scene: Weak<RefCell<SceneGraph>>, width: f32, height: f32) -> Self {
        Self {
            id,
            scene,
            owner_val: Value::Null,
            width,
            height,
            offset_x: 0.0,
            offset_y: 0.0,
            scale_x: 1.0,
            scale_y: 1.0,
            angle_deg: 0.0,
            smoothing: true,
            visible: true,
            opacity: 1.0,
            color: 0xFFFF_FFFF,
            blend_mode: 0,
            priority: 0,
            raster: 0.0,
            raster_cycle: 0.0,
            raster_lines: 0.0,
            raster_time: 0.0,
            motion_int_align: false,
            motion_mask_clip: false,
            resource_path: None,
            affine: None,
        }
    }

    fn affine_mut(&mut self) -> &mut AffineState {
        self.affine
            .get_or_insert_with(|| Box::new(AffineState::default()))
    }
}

/// Extracts the `LayerHandle::id` if `val` is a layer-like instance.
pub fn layer_id_of(val: &Value) -> Option<u64> {
    val.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.id))
}

/// Registers all M2LIB graphics/layer classes into `vm`.
pub fn register_graphics_classes(
    vm: &mut Vm,
    scene: Rc<RefCell<SceneGraph>>,
    vfs: Rc<RefCell<Vfs>>,
    psb_classes: PsbClasses,
    raw_tex_hooks: Rc<RefCell<Vec<(u64, Value)>>>,
) {
    // 1. `LayerBase` (`0x140231410`)
    let layer_base_cls = build_layer_base_class(Rc::clone(&scene));
    // 2. `MotionLayerBase` (`0x140233830`) derived from `LayerBase`
    let motion_layer_base_cls = NativeClassBuilder::derived(Rc::clone(&layer_base_cls))
        .method("constructor", {
            let sc = Rc::clone(&scene);
            move |vm, args| init_layer_instance(vm, &args, &sc, LayerKind::Layer)
        })
        .build();

    // 3. `Layer` (`0x1402305d0`) derived from `MotionLayerBase`, and `AffineLayer` (`0x14005a520`,
    // RTTI `DerivedClass<SQAffineLayer, SQLayer>`) derived from `Layer`.
    let layer_cls = build_layer_class(
        Rc::clone(&motion_layer_base_cls),
        Rc::clone(&scene),
        Rc::clone(&vfs),
    );
    let affine_layer_cls = build_affine_layer_class(Rc::clone(&layer_cls), Rc::clone(&scene));

    // 4. `LayerFolder` (`0x14026bb10`) derived from `LayerBase`
    let layer_folder_cls = NativeClassBuilder::derived(Rc::clone(&layer_base_cls))
        .method("constructor", {
            let sc = Rc::clone(&scene);
            move |vm, args| init_layer_instance(vm, &args, &sc, LayerKind::LayerFolder)
        })
        .method("clear", |_, _| Ok(Value::Null))
        .build();

    // 5. `LayerProxy` (`0x140293d40`) derived from `LayerBase`
    let layer_proxy_cls = NativeClassBuilder::derived(Rc::clone(&layer_base_cls))
        .method("constructor", {
            let sc = Rc::clone(&scene);
            move |vm, args| init_layer_instance(vm, &args, &sc, LayerKind::LayerProxy)
        })
        .build();

    // 6. `LayerView` (`0x140232ac0`) derived from `LayerBase`
    let layer_view_cls = build_layer_view_class(Rc::clone(&layer_base_cls), Rc::clone(&scene));

    // 7. `Screen` (`0x140246110`)
    let screen_cls = build_screen_class(Rc::clone(&scene));

    // 8. `ScreenProjection` (`0x140246620`) & `ScreenProjectionCA` (`0x140062a70`)
    let proj_cls = build_screen_projection_class(Rc::clone(&layer_base_cls), Rc::clone(&scene));
    let proj_ca_cls = NativeClassBuilder::derived(Rc::clone(&proj_cls))
        .method("setRMesh", |_, _| Ok(Value::Null))
        .method("setGMesh", |_, _| Ok(Value::Null))
        .method("setBMesh", |_, _| Ok(Value::Null))
        .build();

    // 9. `Image` (`0x14026b110`) + `IMAGE` enum
    let image_cls = build_image_class(Rc::clone(&vfs));
    let img_enum = Table::new_ref();
    {
        let mut t = img_enum.borrow_mut();
        t.insert_str("GRAYSCALE_METHOD_INT_NTSC", Value::Int(0));
        t.insert_str("GRAYSCALE_METHOD_NTSC", Value::Int(1));
        t.insert_str("GRAYSCALE_METHOD_ITU", Value::Int(2));
    }
    vm.const_table()
        .borrow_mut()
        .insert_str("IMAGE", Value::Table(Rc::clone(&img_enum)));
    vm.set_global("IMAGE", Value::Table(img_enum));

    // 10. `Picture` (`0x140290a40`), `LayerPicture` (`0x140051530`), `LayerRaster` (`0x140053dc0`)
    let picture_cls = build_picture_class(Rc::clone(&layer_base_cls), Rc::clone(&scene));
    let layer_picture_cls =
        build_layer_picture_class(Rc::clone(&layer_base_cls), Rc::clone(&scene));
    let layer_raster_cls =
        build_layer_raster_class(Rc::clone(&layer_picture_cls), Rc::clone(&scene));

    // 11. `RawImage` (`0x1402392e0`), `RawImageEx` (`0x140061410`), `RawTex` (`0x140292b00`), `LayerRawTex` (`0x14005e3f0`)
    let raw_image_cls = build_raw_image_class(psb_classes.clone());
    let raw_image_ex_cls = NativeClassBuilder::derived(Rc::clone(&raw_image_cls))
        .method("setTextArea", |_, _| Ok(Value::Null))
        .method("setTextColor", |_, _| Ok(Value::Null))
        .method("setTextShadow", |_, _| Ok(Value::Null))
        .method("setTextEdge", |_, _| Ok(Value::Null))
        .method("drawText", |_, _| Ok(Value::Null))
        .method("drawTextAlign", |_, _| Ok(Value::Null))
        .method("drawBlend2D", |_, _| Ok(Value::Null))
        .build();
    let raw_tex_cls = build_raw_tex_class(
        Rc::clone(&layer_base_cls),
        Rc::clone(&scene),
        Rc::clone(&raw_tex_hooks),
    );
    let layer_raw_tex_cls =
        build_layer_raw_tex_class(Rc::clone(&raw_tex_cls), Rc::clone(&scene), raw_tex_hooks);

    // 12. `FillRect` (`0x14004f0a0`), `Capture` (`0x14028eec0`), `Captured` (`0x14028f400`), `LayerCaptured` (`0x140063430`)
    let fill_rect_cls = build_fill_rect_class(Rc::clone(&layer_base_cls), Rc::clone(&scene));
    let capture_cls = build_capture_class(Rc::clone(&layer_base_cls), Rc::clone(&scene));
    let captured_cls = build_captured_class(Rc::clone(&layer_base_cls), Rc::clone(&scene));
    let layer_captured_cls = NativeClassBuilder::derived(Rc::clone(&captured_cls))
        .method("setRot", {
            let sc = Rc::clone(&scene);
            move |vm, args| {
                let deg = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.angle_deg = deg;
                    n.angle_deg = deg;
                });
                Ok(Value::Null)
            }
        })
        .method("setPrimaryScale", {
            let sc = Rc::clone(&scene);
            move |vm, args| {
                let s = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.scale_x = s;
                    h.scale_y = s;
                    n.scale_x = s;
                    n.scale_y = s;
                });
                Ok(Value::Null)
            }
        })
        .build();

    // 13. `DrawObject` (`0x14005f8c0`), `LayerDraw`, `NativeTextureRef` (`0x14029e3d0`), Modulators, Image decoders, Blend2D
    let draw_obj_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .build();
    let layer_draw_cls = NativeClassBuilder::derived(Rc::clone(&layer_base_cls))
        .method("constructor", {
            let sc = Rc::clone(&scene);
            move |vm, args| init_layer_instance(vm, &args, &sc, LayerKind::DrawObject)
        })
        .method("setRot", {
            let sc = Rc::clone(&scene);
            move |vm, args| {
                let deg = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.angle_deg = deg;
                    n.angle_deg = deg;
                });
                Ok(Value::Null)
            }
        })
        .method("setPrimaryScale", {
            let sc = Rc::clone(&scene);
            move |vm, args| {
                let s = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.scale_x = s;
                    h.scale_y = s;
                    n.scale_x = s;
                    n.scale_y = s;
                });
                Ok(Value::Null)
            }
        })
        .method("setOpacity", {
            let sc = Rc::clone(&scene);
            move |vm, args| {
                let o = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.opacity = o;
                    n.opacity = o;
                });
                Ok(Value::Null)
            }
        })
        .method("getOpacity", {
            let sc = Rc::clone(&scene);
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.opacity,
                    1.0,
                )))
            }
        })
        .build();
    let native_tex_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("getSize", |_, _| {
            let t = Table::new_ref();
            t.borrow_mut().insert_str("width", Value::Int(1920));
            t.borrow_mut().insert_str("height", Value::Int(1080));
            Ok(Value::Table(t))
        })
        .method("getActiveBounds", |_, _| {
            let t = Table::new_ref();
            {
                let mut m = t.borrow_mut();
                m.insert_str("left", Value::Int(0));
                m.insert_str("top", Value::Int(0));
                m.insert_str("width", Value::Int(1920));
                m.insert_str("height", Value::Int(1080));
            }
            Ok(Value::Table(t))
        })
        .method("setSmoothing", |_, _| Ok(Value::Null))
        .build();
    let vm_base_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .build();
    let raster_vm_cls = NativeClassBuilder::derived(Rc::clone(&vm_base_cls))
        .method("setRange", |_, _| Ok(Value::Null))
        .method("setCycleFrame", |_, _| Ok(Value::Null))
        .method("getCycleFrame", |_, _| Ok(Value::Float(0.0)))
        .method("setCycleLines", |_, _| Ok(Value::Null))
        .method("getCycleLines", |_, _| Ok(Value::Float(0.0)))
        .method("setAmplitude", |_, _| Ok(Value::Null))
        .method("getAmplitude", |_, _| Ok(Value::Float(0.0)))
        .build();
    let dist_vm_cls = NativeClassBuilder::derived(Rc::clone(&vm_base_cls))
        .method("setRange", |_, _| Ok(Value::Null))
        .method("setCycleFrame", |_, _| Ok(Value::Null))
        .method("setCycleFrameX", |_, _| Ok(Value::Null))
        .method("setCycleFrameY", |_, _| Ok(Value::Null))
        .method("getCycleFrameX", |_, _| Ok(Value::Float(0.0)))
        .method("getCycleFrameY", |_, _| Ok(Value::Float(0.0)))
        .method("setCycleLines", |_, _| Ok(Value::Null))
        .method("setCycleLinesX", |_, _| Ok(Value::Null))
        .method("setCycleLinesY", |_, _| Ok(Value::Null))
        .method("getCycleLinesX", |_, _| Ok(Value::Float(0.0)))
        .method("getCycleLinesY", |_, _| Ok(Value::Float(0.0)))
        .method("setAmplitude", |_, _| Ok(Value::Null))
        .method("setAmplitudeX", |_, _| Ok(Value::Null))
        .method("setAmplitudeY", |_, _| Ok(Value::Null))
        .method("getAmplitudeX", |_, _| Ok(Value::Float(0.0)))
        .method("getAmplitudeY", |_, _| Ok(Value::Float(0.0)))
        .build();

    let jpeg_cls = NativeClassBuilder::new()
        .method("encode", {
            let psb_c = psb_classes.clone();
            move |_, _| Ok(psb_c.wrap_binary(std::sync::Arc::from([] as [u8; 0])))
        })
        .method("decode", {
            let ri = Rc::clone(&raw_image_cls);
            move |_, _| Ok(Value::Instance(SqClass::create_instance(&ri)))
        })
        .method("isGrayscale", |_, _| Ok(Value::Bool(false)))
        .build();
    let jpeg_dec_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("getRunning", |_, _| Ok(Value::Bool(false)))
        .method("getResult", {
            let ri = Rc::clone(&raw_image_cls);
            move |_, _| Ok(Value::Instance(SqClass::create_instance(&ri)))
        })
        .build();
    let png_cls = NativeClassBuilder::new()
        .method("decode", {
            let ri = Rc::clone(&raw_image_cls);
            move |_, _| Ok(Value::Instance(SqClass::create_instance(&ri)))
        })
        .build();
    let png_dec_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("getRunning", |_, _| Ok(Value::Bool(false)))
        .method("getResult", {
            let ri = Rc::clone(&raw_image_cls);
            move |_, _| Ok(Value::Instance(SqClass::create_instance(&ri)))
        })
        .build();
    let blend2d_cls = NativeClassBuilder::new()
        .method("addFont", |_, _| Ok(Value::Bool(true)))
        .method("drawToRawImage", |_, _| Ok(Value::Bool(true)))
        .method("drawToRawTex", |_, _| Ok(Value::Bool(true)))
        .build();

    vm.register_class("LayerBase", layer_base_cls);
    vm.register_class("MotionLayerBase", motion_layer_base_cls);
    vm.register_class("Layer", layer_cls);
    vm.register_class("AffineLayer", affine_layer_cls);
    vm.register_class("LayerView", layer_view_cls);
    vm.register_class("LayerFolder", layer_folder_cls);
    vm.register_class("LayerProxy", layer_proxy_cls);
    vm.register_class("Screen", screen_cls);
    vm.register_class("ScreenProjection", proj_cls);
    vm.register_class("ScreenProjectionCA", proj_ca_cls);
    vm.register_class("Image", image_cls);
    vm.register_class("Picture", picture_cls);
    vm.register_class("LayerPicture", layer_picture_cls);
    vm.register_class("LayerRaster", layer_raster_cls);
    vm.register_class("RawImage", raw_image_cls);
    vm.register_class("RawImageEx", raw_image_ex_cls);
    vm.register_class("RawTex", raw_tex_cls);
    vm.register_class("LayerRawTex", layer_raw_tex_cls);
    vm.register_class("FillRect", fill_rect_cls);
    vm.register_class("Capture", capture_cls);
    vm.register_class("Captured", captured_cls);
    vm.register_class("LayerCaptured", layer_captured_cls);
    vm.register_class("DrawObject", draw_obj_cls);
    vm.register_class("LayerDraw", layer_draw_cls);
    vm.register_class("NativeTextureRef", native_tex_cls);
    vm.register_class("VertexModulator", vm_base_cls);
    vm.register_class("RasterVertexModulator", raster_vm_cls);
    vm.register_class("DistortionVertexModulator", dist_vm_cls);
    vm.register_class("Jpeg", jpeg_cls);
    vm.register_class("JpegDecoder", jpeg_dec_cls);
    vm.register_class("Png", png_cls);
    vm.register_class("PngDecoder", png_dec_cls);
    vm.register_class("Blend2D", blend2d_cls);
}

fn with_layer_mut(
    _vm: &Vm,
    this: &Value,
    scene: &Rc<RefCell<SceneGraph>>,
    f: impl FnOnce(&mut LayerHandle, &mut LayerNode),
) {
    if let Some(inst) = this.as_instance() {
        let mut g = inst.borrow_mut();
        if let Some(h) = g.userdata_mut::<LayerHandle>() {
            if let Some(node) = scene.borrow_mut().layers.get_mut(&h.id) {
                f(h, node);
            }
        }
    }
}

fn read_layer_f32(
    this: &Value,
    scene: &Rc<RefCell<SceneGraph>>,
    f: impl FnOnce(&LayerNode) -> f32,
    default: f32,
) -> f32 {
    layer_id_of(this)
        .and_then(|id| scene.borrow().layers.get(&id).map(f))
        .unwrap_or(default)
}

fn read_layer_i32(
    this: &Value,
    scene: &Rc<RefCell<SceneGraph>>,
    f: impl FnOnce(&LayerNode) -> i32,
    default: i32,
) -> i32 {
    layer_id_of(this)
        .and_then(|id| scene.borrow().layers.get(&id).map(f))
        .unwrap_or(default)
}

fn read_layer_bool(
    this: &Value,
    scene: &Rc<RefCell<SceneGraph>>,
    f: impl FnOnce(&LayerNode) -> bool,
    default: bool,
) -> bool {
    layer_id_of(this)
        .and_then(|id| scene.borrow().layers.get(&id).map(f))
        .unwrap_or(default)
}

fn layer_contains_point(scene: &SceneGraph, id: u64, px: f32, py: f32) -> bool {
    let Some(node) = scene.layers.get(&id) else {
        return false;
    };
    if !node.visible || node.opacity <= 0.0 {
        return false;
    }
    let world_off = scene.layer_world_offset(node.owner_id);
    // Check any active motions owned by this layer first.
    for m in scene.motions.values() {
        if m.layer_id == Some(id) || m.owner_id == Some(id) {
            let moff = [world_off[0] + node.x, world_off[1] + node.y];
            if motion_contains(m, moff, px, py) {
                return true;
            }
        }
    }
    // Transform `(px, py)` into layer-local space and check `[0..width, 0..height]`.
    if node.width <= 0.0 || node.height <= 0.0 {
        return false;
    }
    let sx = if node.scale_x.abs() > 1e-6 {
        node.scale_x
    } else {
        return false;
    };
    let sy = if node.scale_y.abs() > 1e-6 {
        node.scale_y
    } else {
        return false;
    };
    let dx = px - (world_off[0] + node.x + node.offset_x);
    let dy = py - (world_off[1] + node.y + node.offset_y);
    let rad = -node.angle_deg.to_radians();
    let (s, c) = rad.sin_cos();
    let rx = dx * c - dy * s;
    let ry = dx * s + dy * c;
    let lx = rx / sx + node.origin_x;
    let ly = ry / sy + node.origin_y;
    lx >= 0.0 && lx < node.width && ly >= 0.0 && ly < node.height
}

fn init_layer_instance(
    vm: &mut Vm,
    args: &m2_squirrel::NativeArgs,
    scene: &Rc<RefCell<SceneGraph>>,
    kind: LayerKind,
) -> Result<Value, VmError> {
    let owner_arg = (0..args.len())
        .find_map(|i| args.get(vm, i).filter(|v| layer_id_of(v).is_some()))
        .cloned();
    let owner_id = owner_arg.as_ref().and_then(layer_id_of);
    let mut sg = scene.borrow_mut();
    let w = sg.width as f32;
    let h = sg.height as f32;
    let id = sg.create_layer(kind, owner_id);
    drop(sg);
    if let Some(inst) = args.this(vm).as_instance().cloned() {
        let mut hdl = LayerHandle::new(id, Rc::downgrade(scene), w, h);
        if let Some(o) = owner_arg {
            hdl.owner_val = o;
        }
        inst.borrow_mut().set_userdata(hdl);
    }
    Ok(Value::Null)
}

fn build_layer_base_class(scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let s = || Rc::clone(&scene);
    NativeClassBuilder::new()
        .method("constructor", {
            let sc = s();
            move |vm, args| init_layer_instance(vm, &args, &sc, LayerKind::Layer)
        })
        .method("setOwner", {
            let sc = s();
            move |vm, args| {
                let owner = args.get_or_null(vm, 0).clone();
                let oid = layer_id_of(&owner);
                if let Some(inst) = args.this(vm).as_instance().cloned() {
                    let mut g = inst.borrow_mut();
                    if let Some(h) = g.userdata_mut::<LayerHandle>() {
                        h.owner_val = owner;
                        if let Some(node) = sc.borrow_mut().layers.get_mut(&h.id) {
                            node.owner_id = oid;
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
                        .userdata_ref::<LayerHandle>()
                        .map(|h| h.owner_val.clone())
                })
                .unwrap_or(Value::Null);
            Ok(owner)
        })
        .method("setPriority", {
            let sc = s();
            move |vm, args| {
                let p = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(h) = inst.borrow_mut().userdata_mut::<LayerHandle>() {
                        h.priority = p;
                        if let Some(node) = sc.borrow_mut().layers.get_mut(&h.id) {
                            node.priority = p;
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getPriority", |vm, args| {
            let p = args
                .this(vm)
                .as_instance()
                .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.priority))
                .unwrap_or(0);
            Ok(Value::Int(p))
        })
        .method("setSmoothing", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.smoothing = b;
                    n.smoothing = b;
                });
                Ok(Value::Null)
            }
        })
        .method("getSmoothing", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Bool(read_layer_bool(
                    args.this(vm),
                    &sc,
                    |n| n.smoothing,
                    true,
                )))
            }
        })
        .method("setVisible", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.visible = b;
                    n.visible = b;
                });
                Ok(Value::Null)
            }
        })
        .method("getVisible", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Bool(read_layer_bool(
                    args.this(vm),
                    &sc,
                    |n| n.visible,
                    true,
                )))
            }
        })
        .method("stopAnime", {
            let sc = s();
            move |vm, args| {
                if let Some(id) = layer_id_of(args.this(vm)) {
                    sc.borrow_mut().stop_tweens(id);
                }
                Ok(Value::Null)
            }
        })
        .method("stopAnimate", {
            let sc = s();
            move |vm, args| {
                if let Some(id) = layer_id_of(args.this(vm)) {
                    sc.borrow_mut().stop_tweens(id);
                }
                Ok(Value::Null)
            }
        })
        .method("getAnimating", {
            let sc = s();
            move |vm, args| {
                let a = layer_id_of(args.this(vm)).is_some_and(|id| sc.borrow().is_animating(id));
                Ok(Value::Bool(a))
            }
        })
        .method("isAnimating", {
            let sc = s();
            move |vm, args| {
                let a = layer_id_of(args.this(vm)).is_some_and(|id| sc.borrow().is_animating(id));
                Ok(Value::Bool(a))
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
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.offset_x = x;
                    h.offset_y = y;
                    n.offset_x = x;
                    n.offset_y = y;
                });
                Ok(Value::Null)
            }
        })
        .method("getOffsetX", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.offset_x,
                    0.0,
                )))
            }
        })
        .method("getOffsetY", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.offset_y,
                    0.0,
                )))
            }
        })
        .method("setCenter", {
            let sc = s();
            move |vm, args| {
                let cx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let cy = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.origin_x = cx;
                    n.origin_y = cy;
                });
                Ok(Value::Null)
            }
        })
        .method("getCenterX", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.origin_x,
                    0.0,
                )))
            }
        })
        .method("getCenterY", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.origin_y,
                    0.0,
                )))
            }
        })
        .method("setScale", {
            let sc = s();
            move |vm, args| {
                let sx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let sy = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(sx);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.scale_x = sx;
                    h.scale_y = sy;
                    n.scale_x = sx;
                    n.scale_y = sy;
                });
                Ok(Value::Null)
            }
        })
        .method("getScaleX", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.scale_x,
                    1.0,
                )))
            }
        })
        .method("getScaleY", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.scale_y,
                    1.0,
                )))
            }
        })
        .method("setZoom", {
            let sc = s();
            move |vm, args| {
                let sx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let sy = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(sx);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.scale_x = sx;
                    h.scale_y = sy;
                    n.scale_x = sx;
                    n.scale_y = sy;
                });
                Ok(Value::Null)
            }
        })
        .method("setAngleDeg", {
            let sc = s();
            move |vm, args| {
                let deg = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.angle_deg = deg;
                    n.angle_deg = deg;
                });
                Ok(Value::Null)
            }
        })
        .method("setAngleRad", {
            let sc = s();
            move |vm, args| {
                let rad = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let deg = rad.to_degrees();
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.angle_deg = deg;
                    n.angle_deg = deg;
                });
                Ok(Value::Null)
            }
        })
        .method("getAngleDeg", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.angle_deg,
                    0.0,
                )))
            }
        })
        .method("getAngleRad", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.angle_deg.to_radians(),
                    0.0,
                )))
            }
        })
        .method("animateOffset", {
            let sc = s();
            move |vm, args| {
                // `animateOffset(x, y, time_ticks, accel?, delay?)` (`0x140231410` -> `0x1404f5fc0`)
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg
                        .layers
                        .get(&id)
                        .map_or([0.0, 0.0], |n| [n.offset_x, n.offset_y]);
                    sg.start_tween(
                        TweenTarget::LayerOffset(id),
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
        .method("animateCenter", {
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg
                        .layers
                        .get(&id)
                        .map_or([0.0, 0.0], |n| [n.origin_x, n.origin_y]);
                    sg.start_tween(
                        TweenTarget::LayerCenter(id),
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
        .method("animateScale", {
            let sc = s();
            move |vm, args| {
                let sx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let sy = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(sx);
                let ticks = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 4)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg
                        .layers
                        .get(&id)
                        .map_or([1.0, 1.0], |n| [n.scale_x, n.scale_y]);
                    sg.start_tween(
                        TweenTarget::LayerScale(id),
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
        .method("animateZoom", {
            let sc = s();
            move |vm, args| {
                let sx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let sy = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(sx);
                let ticks = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
                let delay = args
                    .get(vm, 4)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg
                        .layers
                        .get(&id)
                        .map_or([1.0, 1.0], |n| [n.scale_x, n.scale_y]);
                    sg.start_tween(
                        TweenTarget::LayerScale(id),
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.layers.get(&id).map_or(0.0, |n| n.angle_deg);
                    sg.start_tween(
                        TweenTarget::LayerAngleDeg(id),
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.layers.get(&id).map_or(0.0, |n| n.angle_deg);
                    sg.start_tween(
                        TweenTarget::LayerAngleDeg(id),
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
        .method("animateAngle", {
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.layers.get(&id).map_or(0.0, |n| n.angle_deg);
                    sg.start_tween(
                        TweenTarget::LayerAngleDeg(id),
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
        .method("setBaseClip", {
            let sc = s();
            move |vm, args| {
                let l = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let t = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let w = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let h = args
                    .get(vm, 3)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.base_clip_rect = Some([l, t, w, h]);
                });
                Ok(Value::Null)
            }
        })
        .method("resetBaseClip", {
            let sc = s();
            move |vm, args| {
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.base_clip_rect = None;
                });
                Ok(Value::Null)
            }
        })
        .method("setClip", {
            let sc = s();
            move |vm, args| {
                let l = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let t = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let w = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let h = args
                    .get(vm, 3)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.clip_rect = Some([l, t, w, h]);
                });
                Ok(Value::Null)
            }
        })
        .method("resetClip", {
            let sc = s();
            move |vm, args| {
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.clip_rect = None;
                });
                Ok(Value::Null)
            }
        })
        .method("convertWorldToLocal", {
            let sc = s();
            move |vm, args| {
                let wx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let wy = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let (lx, ly) = if let Some(id) = layer_id_of(args.this(vm)) {
                    let sg = sc.borrow();
                    if let Some(n) = sg.layers.get(&id) {
                        let poff = sg.layer_world_offset(n.owner_id);
                        let dx = wx - (poff[0] + n.x);
                        let dy = wy - (poff[1] + n.y);
                        let rad = -n.angle_deg.to_radians();
                        let (s, c) = rad.sin_cos();
                        let rx = dx * c - dy * s;
                        let ry = dx * s + dy * c;
                        let sx = if n.scale_x.abs() > 1e-6 {
                            n.scale_x
                        } else {
                            1.0
                        };
                        let sy = if n.scale_y.abs() > 1e-6 {
                            n.scale_y
                        } else {
                            1.0
                        };
                        (rx / sx + n.origin_x, ry / sy + n.origin_y)
                    } else {
                        (wx, wy)
                    }
                } else {
                    (wx, wy)
                };
                let tbl = Table::new_ref();
                tbl.borrow_mut().insert_str("x", Value::Float(lx));
                tbl.borrow_mut().insert_str("y", Value::Float(ly));
                Ok(Value::Table(tbl))
            }
        })
        .method("convertLocalToWorld", {
            let sc = s();
            move |vm, args| {
                let lx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let ly = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let (wx, wy) = if let Some(id) = layer_id_of(args.this(vm)) {
                    let sg = sc.borrow();
                    if let Some(n) = sg.layers.get(&id) {
                        let poff = sg.layer_world_offset(n.owner_id);
                        let sx = (lx - n.origin_x) * n.scale_x;
                        let sy = (ly - n.origin_y) * n.scale_y;
                        let rad = n.angle_deg.to_radians();
                        let (s, c) = rad.sin_cos();
                        let rx = sx * c - sy * s;
                        let ry = sx * s + sy * c;
                        (poff[0] + n.x + rx, poff[1] + n.y + ry)
                    } else {
                        (lx, ly)
                    }
                } else {
                    (lx, ly)
                };
                let tbl = Table::new_ref();
                tbl.borrow_mut().insert_str("x", Value::Float(wx));
                tbl.borrow_mut().insert_str("y", Value::Float(wy));
                Ok(Value::Table(tbl))
            }
        })
        .build()
}

fn build_layer_class(
    base: ClassRef,
    scene: Rc<RefCell<SceneGraph>>,
    vfs: Rc<RefCell<Vfs>>,
) -> ClassRef {
    let s_reg = Rc::clone(&scene);
    let v_reg = Rc::clone(&vfs);
    let s_unreg = Rc::clone(&scene);
    let s_list = Rc::clone(&scene);
    let s_ren = Rc::clone(&scene);
    let s_rem = Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("registerMotionResource", move |vm, args| {
            // `layer.registerMotionResource(psb_or_path, ...)` parses real PSB metadata AND
            // caches `Arc<m2_motion::MotionData>` for real playback, DrawList, and hit-testing.
            let lid = layer_id_of(args.this(vm)).unwrap_or(0);
            let arg0 = args.get_or_null(vm, 0).clone();
            let raw_pair: Option<(String, Arc<[u8]>)> = if let Some(path) = arg0.as_str() {
                v_reg
                    .borrow_mut()
                    .read_file(path)
                    .ok()
                    .map(|bytes| (path.to_owned(), bytes))
            } else if let Some(inst) = arg0.as_instance() {
                let g = inst.borrow();
                if let Some(po) = g.userdata_ref::<PsbObjectData>() {
                    Some((po.path.clone(), Arc::clone(&po.bytes)))
                } else if let Some(pv) = g.userdata_ref::<PsbValueData>() {
                    Some((String::from("<psb>"), Arc::clone(&pv.bytes)))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((path, bytes)) = raw_pair {
                let parsed_meta = parse_motion_psb_meta(&bytes, &path);
                let mut sg = s_reg.borrow_mut();
                let parsed_data = sg.motion_cache.get_or_parse(&path, &bytes);
                if let Some(meta) = parsed_meta {
                    for cname in &meta.chara_names {
                        sg.layer_motion_resources
                            .entry(lid)
                            .or_default()
                            .insert(cname.clone(), meta.clone());
                        sg.global_motion_resources
                            .insert(cname.clone(), meta.clone());
                        if let Some(ref mdata) = parsed_data {
                            sg.layer_motion_data
                                .entry(lid)
                                .or_default()
                                .insert(cname.clone(), (path.clone(), Arc::clone(mdata)));
                            sg.global_motion_data
                                .insert(cname.clone(), (path.clone(), Arc::clone(mdata)));
                        }
                    }
                    if !meta.path.is_empty() {
                        sg.layer_motion_resources
                            .entry(lid)
                            .or_default()
                            .insert(meta.path.clone(), meta.clone());
                        if let Some(ref mdata) = parsed_data {
                            sg.layer_motion_data
                                .entry(lid)
                                .or_default()
                                .insert(meta.path.clone(), (path.clone(), Arc::clone(mdata)));
                        }
                    }
                } else if let Some(ref mdata) = parsed_data {
                    for ch in &mdata.charas {
                        sg.layer_motion_data
                            .entry(lid)
                            .or_default()
                            .insert(ch.name.clone(), (path.clone(), Arc::clone(mdata)));
                        sg.global_motion_data
                            .insert(ch.name.clone(), (path.clone(), Arc::clone(mdata)));
                    }
                }
            }
            Ok(Value::Bool(true))
        })
        .method("unregisterMotionResource", move |vm, args| {
            let lid = layer_id_of(args.this(vm)).unwrap_or(0);
            if let Some(name) = args.get(vm, 0).and_then(Value::as_str) {
                let mut sg = s_unreg.borrow_mut();
                if let Some(map) = sg.layer_motion_resources.get_mut(&lid) {
                    map.remove(name);
                }
                if let Some(map) = sg.layer_motion_data.get_mut(&lid) {
                    map.remove(name);
                }
            }
            Ok(Value::Null)
        })
        .method("getMotionCharaNameList", move |vm, args| {
            let lid = layer_id_of(args.this(vm)).unwrap_or(0);
            let sg = s_list.borrow();
            let mut names: Vec<Value> = Vec::new();
            if let Some(map) = sg.layer_motion_resources.get(&lid) {
                for k in map.keys() {
                    names.push(Value::string(k));
                }
            }
            Ok(Value::Array(Rc::new(RefCell::new(names))))
        })
        .method("renameMotionChara", move |vm, args| {
            let lid = layer_id_of(args.this(vm)).unwrap_or(0);
            let from = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let to = args
                .get(vm, 1)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let mut sg = s_ren.borrow_mut();
            if let Some(map) = sg.layer_motion_resources.get_mut(&lid) {
                if let Some(meta) = map.remove(&from) {
                    map.insert(to.clone(), meta.clone());
                    sg.global_motion_resources.insert(to.clone(), meta);
                }
            }
            if let Some(map) = sg.layer_motion_data.get_mut(&lid) {
                if let Some(entry) = map.remove(&from) {
                    map.insert(to.clone(), entry.clone());
                    sg.global_motion_data.insert(to, entry);
                }
            }
            Ok(Value::Null)
        })
        .method("removeMotionChara", move |vm, args| {
            let lid = layer_id_of(args.this(vm)).unwrap_or(0);
            if let Some(name) = args.get(vm, 0).and_then(Value::as_str) {
                let mut sg = s_rem.borrow_mut();
                if let Some(map) = sg.layer_motion_resources.get_mut(&lid) {
                    map.remove(name);
                }
                if let Some(map) = sg.layer_motion_data.get_mut(&lid) {
                    map.remove(name);
                }
            }
            Ok(Value::Null)
        })
        .method("registerMotionSourceIconImage", |_, _| Ok(Value::Null))
        .method("unregisterMotionSourceIconImage", |_, _| Ok(Value::Null))
        .method("unregisterMotionSourceIcon", |_, _| Ok(Value::Null))
        .method("findIconRealSource", |_, _| Ok(Value::Null))
        .method("findMotionSourceIconRenameInfo", |_, _| Ok(Value::Null))
        .method("registerMotionSourceIconImageTex", |_, _| Ok(Value::Null))
        .method("replaceMotionSourceIcon", |_, _| Ok(Value::Null))
        .method("getMotionReferenceProjectFileList", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("setMotionCoordAlignmentToInteger", |vm, args| {
            let b = args.bool(vm, 0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.motion_int_align = b;
                }
            }
            Ok(Value::Null)
        })
        .method("getMotionCoordAlignmentToInteger", |vm, args| {
            Ok(Value::Bool(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.motion_int_align)
                    })
                    .unwrap_or(false),
            ))
        })
        .method("setMotionMaskRegionClipping", |vm, args| {
            let b = args.bool(vm, 0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.motion_mask_clip = b;
                }
            }
            Ok(Value::Null)
        })
        .method("getMotionMaskRegionClipping", |vm, args| {
            Ok(Value::Bool(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.motion_mask_clip)
                    })
                    .unwrap_or(false),
            ))
        })
        .method("setObjectClip", |_, _| Ok(Value::Null))
        .method("resetObjectClip", |_, _| Ok(Value::Null))
        .build()
}

/// Builds `AffineLayer` (`sgre_steam.exe` `0x14005a520`, RTTI `DerivedClass<SQAffineLayer, SQLayer>`).
fn build_affine_layer_class(base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let sc_ctor = Rc::clone(&scene);
    let mut al = NativeClassBuilder::derived(base).method("constructor", move |vm, args| {
        init_layer_instance(vm, &args, &sc_ctor, LayerKind::AffineLayer)
    });
    for (getter, setter, key) in [
        ("getXpos", "setXpos", "xpos"),
        ("getYpos", "setYpos", "ypos"),
        ("getZpos", "setZpos", "zpos"),
        ("getRotate", "setRotate", "rotate"),
        ("getZoomx", "setZoomx", "zoomx"),
        ("getZoomy", "setZoomy", "zoomy"),
        ("getSlantx", "setSlantx", "slantx"),
        ("getSlanty", "setSlanty", "slanty"),
        ("getOffsetx", "setOffsetx", "offsetx"),
        ("getOffsety", "setOffsety", "offsety"),
        ("getOffsetz", "setOffsetz", "offsetz"),
        ("getCenterx", "setCenterx", "centerx"),
        ("getCentery", "setCentery", "centery"),
        ("getRcenterx", "setRcenterx", "rcenterx"),
        ("getRcentery", "setRcentery", "rcentery"),
        ("getZcenterx", "setZcenterx", "zcenterx"),
        ("getZcentery", "setZcentery", "zcentery"),
        ("getOriginx", "setOriginx", "originx"),
        ("getOriginy", "setOriginy", "originy"),
        ("getOriginz", "setOriginz", "originz"),
        ("getOrder", "setOrder", "order"),
        ("getBaseScale", "setBaseScale", "basescale"),
        ("getImagex", "setImagex", "imagex"),
        ("getImagey", "setImagey", "imagey"),
        ("getImagerotate", "setImagerotate", "imagerotate"),
        ("getImagezoom", "setImagezoom", "imagezoom"),
        ("getLeft", "setLeft", "left"),
        ("getTop", "setTop", "top"),
        ("getDepth", "setDepth", "depth"),
    ] {
        let default_v = if matches!(key, "zoomx" | "zoomy" | "basescale" | "imagezoom") {
            100.0
        } else {
            0.0
        };
        let sc_set = Rc::clone(&scene);
        al = al
            .method(getter, move |vm, args| {
                let v = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .and_then(|h| h.affine.as_deref())
                            .and_then(|d| d.props.get(key).copied())
                    })
                    .unwrap_or(default_v);
                Ok(Value::Float(v))
            })
            .method(setter, move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                if let Some(i) = args.this(vm).as_instance() {
                    if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                        h.affine_mut().props.insert(key, v);
                        if let Some(node) = sc_set.borrow_mut().layers.get_mut(&h.id) {
                            match key {
                                "xpos" | "left" => node.x = v,
                                "ypos" | "top" => node.y = v,
                                "offsetx" => node.offset_x = v,
                                "offsety" => node.offset_y = v,
                                "zpos" | "depth" => node.z_pos = v,
                                "offsetz" => node.offset_z = v,
                                "originz" => node.origin_z = v,
                                "originx" | "centerx" => node.origin_x = v,
                                "originy" | "centery" => node.origin_y = v,
                                "zoomx" => {
                                    let sign = if node.scale_x < 0.0 { -1.0 } else { 1.0 };
                                    node.scale_x = sign * (v / 100.0);
                                }
                                "zoomy" => {
                                    let sign = if node.scale_y < 0.0 { -1.0 } else { 1.0 };
                                    node.scale_y = sign * (v / 100.0);
                                }
                                "rotate" => node.angle_deg = v,
                                "order" => node.priority = v as i32,
                                _ => {}
                            }
                        }
                    }
                }
                Ok(Value::Null)
            });
    }
    for (getter, setter, key) in [
        ("getFlipx", "setFlipx", "flipx"),
        ("getFlipy", "setFlipy", "flipy"),
        ("getAbsoluteBase", "setAbsoluteBase", "absbase"),
    ] {
        let sc_b = Rc::clone(&scene);
        al = al
            .method(getter, move |vm, args| {
                let b = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .and_then(|h| h.affine.as_deref())
                            .and_then(|d| d.bools.get(key).copied())
                    })
                    .unwrap_or(false);
                Ok(Value::Bool(b))
            })
            .method(setter, move |vm, args| {
                let b = args.bool(vm, 0);
                if let Some(i) = args.this(vm).as_instance() {
                    if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                        h.affine_mut().bools.insert(key, b);
                        if let Some(node) = sc_b.borrow_mut().layers.get_mut(&h.id) {
                            match key {
                                "flipx" => {
                                    node.scale_x = if b {
                                        -node.scale_x.abs()
                                    } else {
                                        node.scale_x.abs()
                                    };
                                }
                                "flipy" => {
                                    node.scale_y = if b {
                                        -node.scale_y.abs()
                                    } else {
                                        node.scale_y.abs()
                                    };
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Ok(Value::Null)
            });
    }
    let sc_zcalc = Rc::clone(&scene);
    let sc_link = Rc::clone(&scene);
    let sc_zoom = Rc::clone(&scene);
    let sc_c1 = Rc::clone(&scene);
    let sc_c2 = Rc::clone(&scene);
    al.method("getCalczpos", move |vm, args| {
        let z = layer_id_of(args.this(vm)).map_or(0.0, |id| sc_zcalc.borrow().layer_calc_zpos(id));
        Ok(Value::Float(z))
    })
    .method("setZoom", move |vm, args| {
        let zx = args
            .get(vm, 0)
            .and_then(Value::to_numeric_f32)
            .unwrap_or(100.0);
        let zy = args
            .get(vm, 1)
            .and_then(Value::to_numeric_f32)
            .unwrap_or(zx);
        if let Some(i) = args.this(vm).as_instance() {
            if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                let a = h.affine_mut();
                a.props.insert("zoomx", zx);
                a.props.insert("zoomy", zy);
                if let Some(node) = sc_zoom.borrow_mut().layers.get_mut(&h.id) {
                    node.scale_x = zx / 100.0;
                    node.scale_y = zy / 100.0;
                }
            }
        }
        Ok(Value::Null)
    })
    .method("getLink", |vm, args| {
        let l = args
            .this(vm)
            .as_instance()
            .and_then(|i| {
                i.borrow()
                    .userdata_ref::<LayerHandle>()
                    .and_then(|h| h.affine.as_deref())
                    .map(|d| d.link.clone())
            })
            .unwrap_or(Value::Null);
        Ok(l)
    })
    .method("setLink", move |vm, args| {
        let l = args.get_or_null(vm, 0).clone();
        let link_id = layer_id_of(&l);
        if let Some(i) = args.this(vm).as_instance() {
            if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                h.affine_mut().link = l;
                if let Some(node) = sc_link.borrow_mut().layers.get_mut(&h.id) {
                    node.link_layer_id = link_id;
                }
            }
        }
        Ok(Value::Null)
    })
    .method("assignLink", |_, _| Ok(Value::Null))
    .method("assign", |_, _| Ok(Value::Null))
    .method("calcMatrix", |_, _| Ok(Value::Null))
    .method("calcImageMatrix", |_, _| Ok(Value::Null))
    .method("updateAffine", |_, _| Ok(Value::Null))
    .method("contains", move |vm, args| {
        let x = args
            .get(vm, 0)
            .and_then(Value::to_numeric_f32)
            .unwrap_or(0.0);
        let y = args
            .get(vm, 1)
            .and_then(Value::to_numeric_f32)
            .unwrap_or(0.0);
        let hit = layer_id_of(args.this(vm))
            .is_some_and(|id| layer_contains_point(&sc_c1.borrow(), id, x, y));
        Ok(Value::Bool(hit))
    })
    .method("containsShape", move |vm, args| {
        let x = args
            .get(vm, 0)
            .and_then(Value::to_numeric_f32)
            .unwrap_or(0.0);
        let y = args
            .get(vm, 1)
            .and_then(Value::to_numeric_f32)
            .unwrap_or(0.0);
        let hit = layer_id_of(args.this(vm))
            .is_some_and(|id| layer_contains_point(&sc_c2.borrow(), id, x, y));
        Ok(Value::Bool(hit))
    })
    .build()
}

fn build_layer_view_class(base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let s = || Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", {
            let sc = s();
            move |vm, args| init_layer_instance(vm, &args, &sc, LayerKind::LayerView)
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
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.x = x;
                    n.y = y;
                });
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
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.x = x;
                });
                Ok(Value::Null)
            }
        })
        .method("getLeft", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.x,
                    0.0,
                )))
            }
        })
        .method("setTop", {
            let sc = s();
            move |vm, args| {
                let y = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.y = y;
                });
                Ok(Value::Null)
            }
        })
        .method("getTop", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.y,
                    0.0,
                )))
            }
        })
        .method("setRight", |_, _| Ok(Value::Null))
        .method("getRight", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.x + n.width,
                    1920.0,
                )))
            }
        })
        .method("setBottom", |_, _| Ok(Value::Null))
        .method("getBottom", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.y + n.height,
                    1080.0,
                )))
            }
        })
        .method("setSize", {
            let sc = s();
            move |vm, args| {
                let w = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1920.0);
                let h = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1080.0);
                with_layer_mut(vm, args.this(vm), &sc, |hdl, n| {
                    hdl.width = w;
                    hdl.height = h;
                    n.width = w;
                    n.height = h;
                });
                Ok(Value::Null)
            }
        })
        .method("setWidth", {
            let sc = s();
            move |vm, args| {
                let w = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1920.0);
                with_layer_mut(vm, args.this(vm), &sc, |hdl, n| {
                    hdl.width = w;
                    n.width = w;
                });
                Ok(Value::Null)
            }
        })
        .method("getWidth", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.width,
                    1920.0,
                )))
            }
        })
        .method("setHeight", {
            let sc = s();
            move |vm, args| {
                let h = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1080.0);
                with_layer_mut(vm, args.this(vm), &sc, |hdl, n| {
                    hdl.height = h;
                    n.height = h;
                });
                Ok(Value::Null)
            }
        })
        .method("getHeight", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.height,
                    1080.0,
                )))
            }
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.layers.get(&id).map_or([0.0, 0.0], |n| [n.x, n.y]);
                    sg.start_tween(
                        TweenTarget::LayerCoord(id),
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
        .build()
}

fn build_screen_class(scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let sc_ctor = Rc::clone(&scene);
    let sc_bounds = Rc::clone(&scene);
    let sc_vis = Rc::clone(&scene);
    let sc_gvis = Rc::clone(&scene);
    let sc_bg = Rc::clone(&scene);
    NativeClassBuilder::new()
        .method("constructor", move |vm, args| {
            let mut sg = sc_ctor.borrow_mut();
            let w = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(sg.width as f32);
            let h = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(sg.height as f32);
            let prepend = args.bool(vm, 2);
            let id = sg.create_layer(LayerKind::Screen, None);
            if let Some(node) = sg.layers.get_mut(&id) {
                node.width = w;
                node.height = h;
                // Verified `sub_14023b710` (`Screen(w, h, front)`): truthy 3rd arg calls
                // `sub_1404c0e10` to insert the screen at the head of the root task list (behind
                // existing root screens/layers).
                if prepend {
                    node.priority = -1000;
                }
            }
            drop(sg);
            if let Some(inst) = args.this(vm).as_instance().cloned() {
                inst.borrow_mut()
                    .set_userdata(LayerHandle::new(id, Rc::downgrade(&sc_ctor), w, h));
            }
            Ok(Value::Null)
        })
        .method("getBounds", move |vm, args| {
            let (w, h) = layer_id_of(args.this(vm))
                .and_then(|id| {
                    sc_bounds
                        .borrow()
                        .layers
                        .get(&id)
                        .map(|n| (n.width as i32, n.height as i32))
                })
                .unwrap_or_else(|| {
                    let sg = sc_bounds.borrow();
                    (sg.width as i32, sg.height as i32)
                });
            let tbl = Table::new_ref();
            {
                let mut t = tbl.borrow_mut();
                t.insert_str("left", Value::Int(0));
                t.insert_str("top", Value::Int(0));
                t.insert_str("right", Value::Int(w));
                t.insert_str("bottom", Value::Int(h));
                t.insert_str("width", Value::Int(w));
                t.insert_str("height", Value::Int(h));
            }
            Ok(Value::Table(tbl))
        })
        .method("setVisible", move |vm, args| {
            let b = args.bool(vm, 0);
            with_layer_mut(vm, args.this(vm), &sc_vis, |h, n| {
                h.visible = b;
                n.visible = b;
            });
            Ok(Value::Null)
        })
        .method("getVisible", move |vm, args| {
            Ok(Value::Bool(read_layer_bool(
                args.this(vm),
                &sc_gvis,
                |n| n.visible,
                true,
            )))
        })
        .method("setBackgroundColor", move |vm, args| {
            let c = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0) as u32;
            with_layer_mut(vm, args.this(vm), &sc_bg, |h, n| {
                h.color = c;
                n.color = c;
                n.fill_color = Some(c);
            });
            Ok(Value::Null)
        })
        .build()
}

fn build_screen_projection_class(layer_base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let sc = Rc::clone(&scene);
    NativeClassBuilder::derived(layer_base)
        .method("constructor", move |vm, args| {
            let mut sg = sc.borrow_mut();
            let w = sg.width as f32;
            let h = sg.height as f32;
            let id = sg.create_layer(LayerKind::Screen, None);
            drop(sg);
            if let Some(inst) = args.this(vm).as_instance().cloned() {
                inst.borrow_mut()
                    .set_userdata(LayerHandle::new(id, Rc::downgrade(&sc), w, h));
            }
            Ok(Value::Null)
        })
        .method("getWidth", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.width as i32)
                    })
                    .unwrap_or(1920),
            ))
        })
        .method("getHeight", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.height as i32)
                    })
                    .unwrap_or(1080),
            ))
        })
        .build()
}

/// Minimal image dimension metadata read from real PSB image headers (`image/*.psb`).
struct ImageMeta {
    valid: bool,
    width: i32,
    height: i32,
    path: String,
}

fn extract_psb_image_dims(bytes: &[u8]) -> Option<(i32, i32)> {
    if let Ok(set) = m2_media::image::PsbImageSet::parse_bytes(bytes) {
        if let Some(img) = set.images().first() {
            return Some((img.width as i32, img.height as i32));
        }
    }
    let psb = PsbRef::parse(bytes).ok()?;
    let root = psb.root_object().ok()?;
    let w = root.get("width").ok().flatten().and_then(|v| v.as_i64())?;
    let h = root.get("height").ok().flatten().and_then(|v| v.as_i64())?;
    Some((w as i32, h as i32))
}

fn build_image_class(vfs: Rc<RefCell<Vfs>>) -> ClassRef {
    NativeClassBuilder::new()
        .userdata(|| ImageMeta {
            valid: true,
            width: 1920,
            height: 1080,
            path: String::new(),
        })
        .method("constructor", move |vm, args| {
            let arg0 = args.get(vm, 0).cloned();
            let (valid, w, h, path) = match arg0 {
                Some(Value::String(s)) => {
                    let p = s.as_str().to_owned();
                    match vfs.borrow_mut().read_file(&p) {
                        Ok(bytes) => {
                            let (w, h) = extract_psb_image_dims(&bytes).unwrap_or((1920, 1080));
                            (true, w, h, p)
                        }
                        Err(_) => (false, 0, 0, p),
                    }
                }
                Some(Value::Instance(ref inst)) => {
                    let g = inst.borrow();
                    if let Some(po) = g.userdata_ref::<PsbObjectData>() {
                        let (w, h) = extract_psb_image_dims(&po.bytes).unwrap_or((1920, 1080));
                        (true, w, h, po.path.clone())
                    } else {
                        (true, 1920, 1080, String::new())
                    }
                }
                _ => (true, 1920, 1080, String::new()),
            };
            if let Some(inst) = args.this(vm).as_instance().cloned() {
                inst.borrow_mut().set_userdata(ImageMeta {
                    valid,
                    width: w,
                    height: h,
                    path,
                });
            }
            Ok(Value::Null)
        })
        .method("getValid", |vm, args| {
            Ok(Value::Bool(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<ImageMeta>().map(|m| m.valid))
                    .unwrap_or(false),
            ))
        })
        .method("getWidth", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<ImageMeta>().map(|m| m.width))
                    .unwrap_or(0),
            ))
        })
        .method("getHeight", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<ImageMeta>().map(|m| m.height))
                    .unwrap_or(0),
            ))
        })
        .method("reset", |_, _| Ok(Value::Null))
        .method("grayscale", |_, _| Ok(Value::Null))
        .method("negate", |_, _| Ok(Value::Null))
        .method("adjustLevel", |_, _| Ok(Value::Null))
        .method("adjustGamma", |_, _| Ok(Value::Null))
        .build()
}

fn attach_image_meta_from_args(
    vm: &Vm,
    args: &m2_squirrel::NativeArgs,
    scene: &Rc<RefCell<SceneGraph>>,
) {
    let dims = (0..args.len()).find_map(|i| {
        let img = args.get(vm, i)?.as_instance()?;
        img.borrow()
            .userdata_ref::<ImageMeta>()
            .map(|m| (m.width as f32, m.height as f32, m.path.clone()))
    });
    if let Some((w, h, p)) = dims {
        with_layer_mut(vm, args.this(vm), scene, |hdl, node| {
            hdl.width = w;
            hdl.height = h;
            hdl.resource_path = Some(p.clone());
            node.width = w;
            node.height = h;
            node.resource_path = Some(p);
        });
    }
}

fn build_picture_class(base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let s = || Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", {
            let sc = s();
            move |vm, args| {
                init_layer_instance(vm, &args, &sc, LayerKind::Picture)?;
                attach_image_meta_from_args(vm, &args, &sc);
                Ok(Value::Null)
            }
        })
        .method("getWidth", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(
                    read_layer_f32(args.this(vm), &sc, |n| n.width, 1920.0) as i32,
                ))
            }
        })
        .method("getHeight", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(
                    read_layer_f32(args.this(vm), &sc, |n| n.height, 1080.0) as i32,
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
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.opacity = o;
                    n.opacity = o;
                });
                Ok(Value::Null)
            }
        })
        .method("getOpacity", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.opacity,
                    1.0,
                )))
            }
        })
        .method("animateOpacity", {
            let sc = s();
            move |vm, args| {
                let target = args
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.layers.get(&id).map_or(1.0, |n| n.opacity);
                    sg.start_tween(
                        TweenTarget::LayerOpacity(id),
                        TweenValue::F1(start),
                        TweenValue::F1(target),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("clearImageRange", {
            let sc = s();
            move |vm, args| {
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.src_rect = None;
                });
                Ok(Value::Null)
            }
        })
        .method("assignImageRange", {
            let sc = s();
            move |vm, args| {
                let l = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let t = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let w = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let h = args
                    .get(vm, 3)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.src_rect = Some([l, t, w, h]);
                });
                Ok(Value::Null)
            }
        })
        .method("registerVertexModulator", |_, _| Ok(Value::Null))
        .method("unregisterVertexModulator", |_, _| Ok(Value::Null))
        .method("setMeshSize", |_, _| Ok(Value::Null))
        .method("getMeshSize", |_, _| Ok(Value::Int(1)))
        .build()
}

fn build_layer_picture_class(base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let s = || Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", {
            let sc = s();
            move |vm, args| {
                init_layer_instance(vm, &args, &sc, LayerKind::LayerPicture)?;
                attach_image_meta_from_args(vm, &args, &sc);
                Ok(Value::Null)
            }
        })
        .method("setRot", {
            let sc = s();
            move |vm, args| {
                let deg = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.angle_deg = deg;
                    n.angle_deg = deg;
                });
                Ok(Value::Null)
            }
        })
        .method("setPrimaryScale", {
            let sc = s();
            move |vm, args| {
                let s = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.scale_x = s;
                    h.scale_y = s;
                    n.scale_x = s;
                    n.scale_y = s;
                });
                Ok(Value::Null)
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
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.x = x;
                    n.y = y;
                });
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
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.x = x;
                });
                Ok(Value::Null)
            }
        })
        .method("getLeft", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.x,
                    0.0,
                )))
            }
        })
        .method("setTop", {
            let sc = s();
            move |vm, args| {
                let y = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.y = y;
                });
                Ok(Value::Null)
            }
        })
        .method("getTop", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.y,
                    0.0,
                )))
            }
        })
        .method("getWidth", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(
                    read_layer_f32(args.this(vm), &sc, |n| n.width, 1920.0) as i32,
                ))
            }
        })
        .method("getHeight", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(
                    read_layer_f32(args.this(vm), &sc, |n| n.height, 1080.0) as i32,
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
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.opacity = o;
                    n.opacity = o;
                });
                Ok(Value::Null)
            }
        })
        .method("getOpacity", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.opacity,
                    1.0,
                )))
            }
        })
        .method("animateOpacity", {
            let sc = s();
            move |vm, args| {
                let target = args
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.layers.get(&id).map_or(1.0, |n| n.opacity);
                    sg.start_tween(
                        TweenTarget::LayerOpacity(id),
                        TweenValue::F1(start),
                        TweenValue::F1(target),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("setBlendMode", {
            let sc = s();
            move |vm, args| {
                let m = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.blend_mode = m;
                    n.blend_mode = m;
                });
                Ok(Value::Null)
            }
        })
        .method("getBlendMode", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(read_layer_i32(
                    args.this(vm),
                    &sc,
                    |n| n.blend_mode,
                    0,
                )))
            }
        })
        .method("setMeshSize", |_, _| Ok(Value::Null))
        .method("registerVertexModulator", |_, _| Ok(Value::Null))
        .method("unregisterVertexModulator", |_, _| Ok(Value::Null))
        .method("clearImageRange", {
            let sc = s();
            move |vm, args| {
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.src_rect = None;
                });
                Ok(Value::Null)
            }
        })
        .method("assignImageRange", {
            let sc = s();
            move |vm, args| {
                let l = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let t = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let w = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let h = args
                    .get(vm, 3)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.src_rect = Some([l, t, w, h]);
                });
                Ok(Value::Null)
            }
        })
        .method("contains", {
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
                let hit = layer_id_of(args.this(vm))
                    .is_some_and(|id| layer_contains_point(&sc.borrow(), id, x, y));
                Ok(Value::Bool(hit))
            }
        })
        .build()
}

fn build_layer_raster_class(base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let sc = Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", move |vm, args| {
            init_layer_instance(vm, &args, &sc, LayerKind::LayerRaster)
        })
        .method("getRaster", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.raster))
                    .unwrap_or(0.0),
            ))
        })
        .method("setRaster", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.raster = v;
                }
            }
            Ok(Value::Null)
        })
        .method("getRasterCycle", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.raster_cycle)
                    })
                    .unwrap_or(0.0),
            ))
        })
        .method("setRasterCycle", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.raster_cycle = v;
                }
            }
            Ok(Value::Null)
        })
        .method("getRasterLines", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.raster_lines)
                    })
                    .unwrap_or(0.0),
            ))
        })
        .method("setRasterLines", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.raster_lines = v;
                }
            }
            Ok(Value::Null)
        })
        .method("getRasterTime", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.raster_time)
                    })
                    .unwrap_or(0.0),
            ))
        })
        .method("setRasterTime", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.raster_time = v;
                }
            }
            Ok(Value::Null)
        })
        .build()
}

struct RawImageState {
    width: i32,
    height: i32,
    updated: bool,
}

fn build_raw_image_class(psb_classes: PsbClasses) -> ClassRef {
    NativeClassBuilder::new()
        .userdata(|| RawImageState {
            width: 256,
            height: 256,
            updated: false,
        })
        .method("constructor", |vm, args| {
            let w = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(256);
            let h = args
                .get(vm, 1)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(256);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(st) = i.borrow_mut().userdata_mut::<RawImageState>() {
                    st.width = w.max(1);
                    st.height = h.max(1);
                }
            }
            Ok(Value::Null)
        })
        .method("getWidth", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<RawImageState>().map(|s| s.width))
                    .unwrap_or(256),
            ))
        })
        .method("getHeight", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<RawImageState>().map(|s| s.height))
                    .unwrap_or(256),
            ))
        })
        .method("getUpdate", |vm, args| {
            Ok(Value::Bool(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<RawImageState>()
                            .map(|s| s.updated)
                    })
                    .unwrap_or(false),
            ))
        })
        .method("clearUpdate", |vm, args| {
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(s) = i.borrow_mut().userdata_mut::<RawImageState>() {
                    s.updated = false;
                }
            }
            Ok(Value::Null)
        })
        .method("fill", |_, _| Ok(Value::Null))
        .method("trim", |_, _| Ok(Value::Null))
        .method("copy", |_, _| Ok(Value::Null))
        .method("copyOver", |_, _| Ok(Value::Null))
        .method("stretchCopy", |_, _| Ok(Value::Null))
        .method("boxBlur", |_, _| Ok(Value::Null))
        .method("grayscale", |_, _| Ok(Value::Null))
        .method("adjustGamma", |_, _| Ok(Value::Null))
        .method("adjustSShape", |_, _| Ok(Value::Null))
        .method("adjustLevel", |_, _| Ok(Value::Null))
        .method("negate", |_, _| Ok(Value::Null))
        .method("fillAlpha", |_, _| Ok(Value::Null))
        .method("store", {
            let psb_c = psb_classes.clone();
            move |_, _| Ok(psb_c.wrap_binary(std::sync::Arc::from([] as [u8; 0])))
        })
        .method("restore", |vm, args| {
            let _ = args
                .get(vm, 0)
                .and_then(Value::as_instance)
                .map(|i| i.borrow().userdata_ref::<BinaryData>().is_some());
            Ok(Value::Bool(true))
        })
        .method("oozeColor", |_, _| Ok(Value::Null))
        .method("createPSBObject", |_, _| Ok(Value::Null))
        .build()
}

fn build_raw_tex_class(
    base: ClassRef,
    scene: Rc<RefCell<SceneGraph>>,
    raw_tex_hooks: Rc<RefCell<Vec<(u64, Value)>>>,
) -> ClassRef {
    let s = || Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", {
            let sc = s();
            let hooks = raw_tex_hooks;
            move |vm, args| {
                let res = init_layer_instance(vm, &args, &sc, LayerKind::RawTex)?;
                if let Some(id) = layer_id_of(args.this(vm)) {
                    hooks.borrow_mut().push((id, args.this(vm).make_weakref()));
                }
                Ok(res)
            }
        })
        .method("getWidth", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(
                    read_layer_f32(args.this(vm), &sc, |n| n.width, 256.0) as i32,
                ))
            }
        })
        .method("getHeight", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(
                    read_layer_f32(args.this(vm), &sc, |n| n.height, 256.0) as i32,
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
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.opacity = o;
                    n.opacity = o;
                });
                Ok(Value::Null)
            }
        })
        .method("getOpacity", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.opacity,
                    1.0,
                )))
            }
        })
        .method("restore", |_, _| Ok(Value::Bool(true)))
        .method("restoreBackground", |_, _| Ok(Value::Bool(true)))
        .method("getRunning", |_, _| Ok(Value::Bool(false)))
        .method("animateOpacity", {
            let sc = s();
            move |vm, args| {
                let target = args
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.layers.get(&id).map_or(1.0, |n| n.opacity);
                    sg.start_tween(
                        TweenTarget::LayerOpacity(id),
                        TweenValue::F1(start),
                        TweenValue::F1(target),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("animateColor", {
            let sc = s();
            move |vm, args| {
                let target = args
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.layers.get(&id).map_or(0xFFFF_FFFF, |n| n.color);
                    sg.start_tween(
                        TweenTarget::LayerColor(id),
                        TweenValue::Color(start),
                        TweenValue::Color(target),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("setColor", {
            let sc = s();
            move |vm, args| {
                let c = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_i32)
                    .unwrap_or(-1) as u32;
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.color = c;
                    n.color = c;
                });
                Ok(Value::Null)
            }
        })
        .method("getColor", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(read_layer_i32(
                    args.this(vm),
                    &sc,
                    |n| n.color as i32,
                    -1,
                )))
            }
        })
        .build()
}

fn build_layer_raw_tex_class(
    base: ClassRef,
    scene: Rc<RefCell<SceneGraph>>,
    raw_tex_hooks: Rc<RefCell<Vec<(u64, Value)>>>,
) -> ClassRef {
    let s = || Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", {
            let sc = s();
            let hooks = raw_tex_hooks;
            move |vm, args| {
                let res = init_layer_instance(vm, &args, &sc, LayerKind::LayerRawTex)?;
                if let Some(id) = layer_id_of(args.this(vm)) {
                    hooks.borrow_mut().push((id, args.this(vm).make_weakref()));
                }
                Ok(res)
            }
        })
        .method("setRot", {
            let sc = s();
            move |vm, args| {
                let deg = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.angle_deg = deg;
                    n.angle_deg = deg;
                });
                Ok(Value::Null)
            }
        })
        .method("setPrimaryScale", {
            let sc = s();
            move |vm, args| {
                let s = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.scale_x = s;
                    h.scale_y = s;
                    n.scale_x = s;
                    n.scale_y = s;
                });
                Ok(Value::Null)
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
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.x = x;
                    n.y = y;
                });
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
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.x = x;
                });
                Ok(Value::Null)
            }
        })
        .method("getLeft", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.x,
                    0.0,
                )))
            }
        })
        .method("setTop", {
            let sc = s();
            move |vm, args| {
                let y = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.y = y;
                });
                Ok(Value::Null)
            }
        })
        .method("getTop", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.y,
                    0.0,
                )))
            }
        })
        .method("generateNoise", |_, _| Ok(Value::Null))
        .method("drawBlend2D", |_, _| Ok(Value::Null))
        .build()
}

fn build_fill_rect_class(base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let s = || Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", {
            let sc = s();
            move |vm, args| init_layer_instance(vm, &args, &sc, LayerKind::FillRect)
        })
        .method("setRot", {
            let sc = s();
            move |vm, args| {
                let deg = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.angle_deg = deg;
                    n.angle_deg = deg;
                });
                Ok(Value::Null)
            }
        })
        .method("setPrimaryScale", {
            let sc = s();
            move |vm, args| {
                let s = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.scale_x = s;
                    h.scale_y = s;
                    n.scale_x = s;
                    n.scale_y = s;
                });
                Ok(Value::Null)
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
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.x = x;
                    n.y = y;
                });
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
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.x = x;
                });
                Ok(Value::Null)
            }
        })
        .method("getLeft", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.x,
                    0.0,
                )))
            }
        })
        .method("setTop", {
            let sc = s();
            move |vm, args| {
                let y = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |_, n| {
                    n.y = y;
                });
                Ok(Value::Null)
            }
        })
        .method("getTop", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.y,
                    0.0,
                )))
            }
        })
        .method("setSize", {
            let sc = s();
            move |vm, args| {
                let w = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let h = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |hdl, n| {
                    hdl.width = w;
                    hdl.height = h;
                    n.width = w;
                    n.height = h;
                });
                Ok(Value::Null)
            }
        })
        .method("setWidth", {
            let sc = s();
            move |vm, args| {
                let w = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |hdl, n| {
                    hdl.width = w;
                    n.width = w;
                });
                Ok(Value::Null)
            }
        })
        .method("getWidth", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.width,
                    0.0,
                )))
            }
        })
        .method("setHeight", {
            let sc = s();
            move |vm, args| {
                let h = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                with_layer_mut(vm, args.this(vm), &sc, |hdl, n| {
                    hdl.height = h;
                    n.height = h;
                });
                Ok(Value::Null)
            }
        })
        .method("getHeight", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.height,
                    0.0,
                )))
            }
        })
        .method("setColor", {
            let sc = s();
            move |vm, args| {
                let c = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_i32)
                    .unwrap_or(-1) as u32;
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.color = c;
                    n.color = c;
                    n.fill_color = Some(c);
                });
                Ok(Value::Null)
            }
        })
        .method("getColor", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(read_layer_i32(
                    args.this(vm),
                    &sc,
                    |n| n.color as i32,
                    -1,
                )))
            }
        })
        .method("setOpacity", {
            let sc = s();
            move |vm, args| {
                let o = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.opacity = o;
                    n.opacity = o;
                });
                Ok(Value::Null)
            }
        })
        .method("getOpacity", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.opacity,
                    1.0,
                )))
            }
        })
        .method("animateOpacity", {
            let sc = s();
            move |vm, args| {
                let target = args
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.layers.get(&id).map_or(1.0, |n| n.opacity);
                    sg.start_tween(
                        TweenTarget::LayerOpacity(id),
                        TweenValue::F1(start),
                        TweenValue::F1(target),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("animateColor", {
            let sc = s();
            move |vm, args| {
                let target = args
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.layers.get(&id).map_or(0xFFFF_FFFF, |n| n.color);
                    sg.start_tween(
                        TweenTarget::LayerColor(id),
                        TweenValue::Color(start),
                        TweenValue::Color(target),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("setBlendMode", {
            let sc = s();
            move |vm, args| {
                let m = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.blend_mode = m;
                    n.blend_mode = m;
                });
                Ok(Value::Null)
            }
        })
        .method("getBlendMode", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(read_layer_i32(
                    args.this(vm),
                    &sc,
                    |n| n.blend_mode,
                    0,
                )))
            }
        })
        .build()
}

fn build_capture_class(layer_base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let sc = Rc::clone(&scene);
    NativeClassBuilder::derived(layer_base)
        .method("constructor", move |vm, args| {
            let mut sg = sc.borrow_mut();
            let w = sg.width as f32;
            let h = sg.height as f32;
            let id = sg.create_layer(LayerKind::Captured, None);
            drop(sg);
            if let Some(inst) = args.this(vm).as_instance().cloned() {
                inst.borrow_mut()
                    .set_userdata(LayerHandle::new(id, Rc::downgrade(&sc), w, h));
            }
            Ok(Value::Null)
        })
        .method("getWidth", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.width as i32)
                    })
                    .unwrap_or(1920),
            ))
        })
        .method("getHeight", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.height as i32)
                    })
                    .unwrap_or(1080),
            ))
        })
        .method("setOffset", |_, _| Ok(Value::Null))
        .method("storeThumbnail", |_, _| Ok(Value::Bool(true)))
        .build()
}

fn build_captured_class(base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let s = || Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", {
            let sc = s();
            move |vm, args| init_layer_instance(vm, &args, &sc, LayerKind::Captured)
        })
        .method("getWidth", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(
                    read_layer_f32(args.this(vm), &sc, |n| n.width, 1920.0) as i32,
                ))
            }
        })
        .method("getHeight", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Int(
                    read_layer_f32(args.this(vm), &sc, |n| n.height, 1080.0) as i32,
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
                with_layer_mut(vm, args.this(vm), &sc, |h, n| {
                    h.opacity = o;
                    n.opacity = o;
                });
                Ok(Value::Null)
            }
        })
        .method("getOpacity", {
            let sc = s();
            move |vm, args| {
                Ok(Value::Float(read_layer_f32(
                    args.this(vm),
                    &sc,
                    |n| n.opacity,
                    1.0,
                )))
            }
        })
        .method("setOpacityMap", |_, _| Ok(Value::Null))
        .method("setOpacityMapRaw", |_, _| Ok(Value::Null))
        .method("resetOpacityMap", |_, _| Ok(Value::Null))
        .method("setOpacityMapSmoothing", |_, _| Ok(Value::Null))
        .method("getOpacityMapSmoothing", |_, _| Ok(Value::Bool(true)))
        .method("setOpacityMapRepeat", |_, _| Ok(Value::Null))
        .method("animateOpacity", {
            let sc = s();
            move |vm, args| {
                let target = args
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
                if let Some(id) = layer_id_of(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.layers.get(&id).map_or(1.0, |n| n.opacity);
                    sg.start_tween(
                        TweenTarget::LayerOpacity(id),
                        TweenValue::F1(start),
                        TweenValue::F1(target),
                        ticks,
                        delay,
                        accel,
                    );
                }
                Ok(Value::Null)
            }
        })
        .build()
}

/// Ensures `SqString` stays accessible for any string helpers.
#[allow(dead_code)]
fn _keep_sq_string(_: SqString) {}
