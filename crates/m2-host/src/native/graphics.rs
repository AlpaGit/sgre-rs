//! M2LIB visual scene classes (`Screen`, `ScreenProjection`, `LayerBase`, `MotionLayerBase`,
//! `Layer`, `LayerView`, `LayerFolder`, `LayerProxy`, `Image`, `Picture`, `LayerPicture`,
//! `LayerRaster`, `RawImage`, `RawImageEx`, `RawTex`, `LayerRawTex`, `FillRect`, `Capture`,
//! `Captured`, `LayerCaptured`, `DrawObject`, `LayerDraw`, `NativeTextureRef`,
//! `VertexModulator`, `RasterVertexModulator`, `DistortionVertexModulator`, `Jpeg`, `Png`, `Blend2D`).
//!
//! All layer/drawable instances register into the shared headless [`SceneGraph`].

use std::cell::RefCell;
use std::rc::Rc;

use m2_archive::PsbRef;
use m2_squirrel::{ClassRef, NativeClassBuilder, SqClass, SqString, Table, Value, Vm, VmError};

use crate::native::motion::parse_motion_psb_meta;
use crate::psb_bridge::{BinaryData, PsbClasses, PsbObjectData, PsbValueData};
use crate::scene::{LayerKind, SceneGraph};
use crate::vfs::Vfs;

/// Extra transform/link state attached lazily to `AffineLayer` (`SQAffineLayer`, `0x14005a520`).
#[derive(Debug, Clone, Default)]
pub struct AffineState {
    pub props: std::collections::HashMap<&'static str, f32>,
    pub bools: std::collections::HashMap<&'static str, bool>,
    pub link: Value,
}

/// Userdata stored in every `LayerBase`-derived or drawable Squirrel instance.
#[derive(Debug, Clone)]
pub struct LayerHandle {
    pub id: u64,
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

impl LayerHandle {
    fn new(id: u64, width: f32, height: f32) -> Self {
        Self {
            id,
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
    let raw_tex_cls = build_raw_tex_class(Rc::clone(&layer_base_cls), Rc::clone(&scene));
    let layer_raw_tex_cls = NativeClassBuilder::derived(Rc::clone(&raw_tex_cls))
        .method("setRot", |_, _| Ok(Value::Null))
        .method("setPrimaryScale", |_, _| Ok(Value::Null))
        .method("setCoord", |_, _| Ok(Value::Null))
        .method("setLeft", |_, _| Ok(Value::Null))
        .method("getLeft", |_, _| Ok(Value::Float(0.0)))
        .method("setTop", |_, _| Ok(Value::Null))
        .method("getTop", |_, _| Ok(Value::Float(0.0)))
        .method("generateNoise", |_, _| Ok(Value::Null))
        .method("drawBlend2D", |_, _| Ok(Value::Null))
        .build();

    // 12. `FillRect` (`0x14004f0a0`), `Capture` (`0x14028eec0`), `Captured` (`0x14028f400`), `LayerCaptured` (`0x140063430`)
    let fill_rect_cls = build_fill_rect_class(Rc::clone(&layer_base_cls), Rc::clone(&scene));
    let capture_cls = build_capture_class(Rc::clone(&layer_base_cls), Rc::clone(&scene));
    let captured_cls = build_captured_class(Rc::clone(&layer_base_cls), Rc::clone(&scene));
    let layer_captured_cls = NativeClassBuilder::derived(Rc::clone(&captured_cls))
        .method("setRot", |_, _| Ok(Value::Null))
        .method("setPrimaryScale", |_, _| Ok(Value::Null))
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
        .method("setRot", |_, _| Ok(Value::Null))
        .method("setPrimaryScale", |_, _| Ok(Value::Null))
        .method("setOpacity", |_, _| Ok(Value::Null))
        .method("getOpacity", |_, _| Ok(Value::Float(1.0)))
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

fn init_layer_instance(
    vm: &mut Vm,
    args: &m2_squirrel::NativeArgs,
    scene: &Rc<RefCell<SceneGraph>>,
    kind: LayerKind,
) -> Result<Value, VmError> {
    let owner_arg = args.get(vm, 0).cloned();
    let owner_id = owner_arg.as_ref().and_then(layer_id_of);
    let mut sg = scene.borrow_mut();
    let w = sg.width as f32;
    let h = sg.height as f32;
    let id = sg.create_layer(kind, owner_id);
    drop(sg);
    if let Some(inst) = args.this(vm).as_instance().cloned() {
        let mut hdl = LayerHandle::new(id, w, h);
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
        .method("setSmoothing", |vm, args| {
            let b = args.bool(vm, 0);
            if let Some(inst) = args.this(vm).as_instance() {
                if let Some(h) = inst.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.smoothing = b;
                }
            }
            Ok(Value::Null)
        })
        .method("getSmoothing", |vm, args| {
            let b = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<LayerHandle>()
                        .map(|h| h.smoothing)
                })
                .unwrap_or(true);
            Ok(Value::Bool(b))
        })
        .method("setVisible", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(h) = inst.borrow_mut().userdata_mut::<LayerHandle>() {
                        h.visible = b;
                        if let Some(node) = sc.borrow_mut().layers.get_mut(&h.id) {
                            node.visible = b;
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getVisible", |vm, args| {
            let b = args
                .this(vm)
                .as_instance()
                .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.visible))
                .unwrap_or(true);
            Ok(Value::Bool(b))
        })
        .method("stopAnime", |_, _| Ok(Value::Null))
        .method("getAnimating", |_, _| Ok(Value::Bool(false)))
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
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(h) = inst.borrow_mut().userdata_mut::<LayerHandle>() {
                        h.offset_x = x;
                        h.offset_y = y;
                        if let Some(node) = sc.borrow_mut().layers.get_mut(&h.id) {
                            node.x = x;
                            node.y = y;
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getOffsetX", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.offset_x))
                    .unwrap_or(0.0),
            ))
        })
        .method("getOffsetY", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.offset_y))
                    .unwrap_or(0.0),
            ))
        })
        .method("setCenter", |_, _| Ok(Value::Null))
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
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(h) = inst.borrow_mut().userdata_mut::<LayerHandle>() {
                        h.scale_x = sx;
                        h.scale_y = sy;
                        if let Some(node) = sc.borrow_mut().layers.get_mut(&h.id) {
                            node.scale_x = sx;
                            node.scale_y = sy;
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getScaleX", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.scale_x))
                    .unwrap_or(1.0),
            ))
        })
        .method("getScaleY", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.scale_y))
                    .unwrap_or(1.0),
            ))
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
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(h) = inst.borrow_mut().userdata_mut::<LayerHandle>() {
                        h.scale_x = sx;
                        h.scale_y = sy;
                        if let Some(node) = sc.borrow_mut().layers.get_mut(&h.id) {
                            node.scale_x = sx;
                            node.scale_y = sy;
                        }
                    }
                }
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
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(h) = inst.borrow_mut().userdata_mut::<LayerHandle>() {
                        h.angle_deg = deg;
                        if let Some(node) = sc.borrow_mut().layers.get_mut(&h.id) {
                            node.angle_deg = deg;
                        }
                    }
                }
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
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(h) = inst.borrow_mut().userdata_mut::<LayerHandle>() {
                        h.angle_deg = deg;
                        if let Some(node) = sc.borrow_mut().layers.get_mut(&h.id) {
                            node.angle_deg = deg;
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getAngleDeg", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.angle_deg)
                    })
                    .unwrap_or(0.0),
            ))
        })
        .method("getAngleRad", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.angle_deg.to_radians())
                    })
                    .unwrap_or(0.0),
            ))
        })
        .method("animateOffset", |_, _| Ok(Value::Null))
        .method("animateCenter", |_, _| Ok(Value::Null))
        .method("animateScale", |_, _| Ok(Value::Null))
        .method("animateAngleDeg", |_, _| Ok(Value::Null))
        .method("animateAngleRad", |_, _| Ok(Value::Null))
        .method("setBaseClip", |_, _| Ok(Value::Null))
        .method("resetBaseClip", |_, _| Ok(Value::Null))
        .method("setClip", |_, _| Ok(Value::Null))
        .method("resetClip", |_, _| Ok(Value::Null))
        .method("convertWorldToLocal", |vm, args| {
            let tbl = Table::new_ref();
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let y = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            tbl.borrow_mut().insert_str("x", Value::Float(x));
            tbl.borrow_mut().insert_str("y", Value::Float(y));
            Ok(Value::Table(tbl))
        })
        .method("convertLocalToWorld", |vm, args| {
            let tbl = Table::new_ref();
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let y = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            tbl.borrow_mut().insert_str("x", Value::Float(x));
            tbl.borrow_mut().insert_str("y", Value::Float(y));
            Ok(Value::Table(tbl))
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
            // `layer.registerMotionResource(psb_or_path, ...)` — parses real PSB chara/motion metadata!
            let lid = layer_id_of(args.this(vm)).unwrap_or(0);
            let arg0 = args.get_or_null(vm, 0).clone();
            let parsed = if let Some(path) = arg0.as_str() {
                v_reg
                    .borrow_mut()
                    .read_file(path)
                    .ok()
                    .and_then(|bytes| parse_motion_psb_meta(&bytes, path))
            } else if let Some(inst) = arg0.as_instance() {
                let g = inst.borrow();
                if let Some(po) = g.userdata_ref::<PsbObjectData>() {
                    parse_motion_psb_meta(&po.bytes, &po.path)
                } else if let Some(pv) = g.userdata_ref::<PsbValueData>() {
                    parse_motion_psb_meta(&pv.bytes, "<psb>")
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(meta) = parsed {
                let mut sg = s_reg.borrow_mut();
                for cname in &meta.chara_names {
                    sg.layer_motion_resources
                        .entry(lid)
                        .or_default()
                        .insert(cname.clone(), meta.clone());
                    sg.global_motion_resources
                        .insert(cname.clone(), meta.clone());
                }
                if !meta.path.is_empty() {
                    sg.layer_motion_resources
                        .entry(lid)
                        .or_default()
                        .insert(meta.path.clone(), meta.clone());
                }
            }
            Ok(Value::Bool(true))
        })
        .method("unregisterMotionResource", move |vm, args| {
            let lid = layer_id_of(args.this(vm)).unwrap_or(0);
            if let Some(name) = args.get(vm, 0).and_then(Value::as_str) {
                if let Some(map) = s_unreg.borrow_mut().layer_motion_resources.get_mut(&lid) {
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
                    sg.global_motion_resources.insert(to, meta);
                }
            }
            Ok(Value::Null)
        })
        .method("removeMotionChara", move |vm, args| {
            let lid = layer_id_of(args.this(vm)).unwrap_or(0);
            if let Some(name) = args.get(vm, 0).and_then(Value::as_str) {
                if let Some(map) = s_rem.borrow_mut().layer_motion_resources.get_mut(&lid) {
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
        init_layer_instance(vm, &args, &sc_ctor, LayerKind::Layer)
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
                    }
                }
                Ok(Value::Null)
            });
    }
    al.method("getCalczpos", |_, _| Ok(Value::Float(0.0)))
        .method("setZoom", |vm, args| {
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
        .method("setLink", |vm, args| {
            let l = args.get_or_null(vm, 0).clone();
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.affine_mut().link = l;
                }
            }
            Ok(Value::Null)
        })
        .method("assignLink", |_, _| Ok(Value::Null))
        .method("assign", |_, _| Ok(Value::Null))
        .method("calcMatrix", |_, _| Ok(Value::Null))
        .method("calcImageMatrix", |_, _| Ok(Value::Null))
        .method("updateAffine", |_, _| Ok(Value::Null))
        .method("contains", |_, _| Ok(Value::Bool(false)))
        .method("containsShape", |_, _| Ok(Value::Bool(false)))
        .build()
}

fn build_layer_view_class(base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let sc = Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", move |vm, args| {
            init_layer_instance(vm, &args, &sc, LayerKind::LayerView)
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
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.offset_x = x;
                    h.offset_y = y;
                }
            }
            Ok(Value::Null)
        })
        .method("setLeft", |vm, args| {
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.offset_x = x;
                }
            }
            Ok(Value::Null)
        })
        .method("getLeft", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.offset_x))
                    .unwrap_or(0.0),
            ))
        })
        .method("setTop", |vm, args| {
            let y = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.offset_y = y;
                }
            }
            Ok(Value::Null)
        })
        .method("getTop", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.offset_y))
                    .unwrap_or(0.0),
            ))
        })
        .method("setRight", |_, _| Ok(Value::Null))
        .method("getRight", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.offset_x + h.width)
                    })
                    .unwrap_or(1920.0),
            ))
        })
        .method("setBottom", |_, _| Ok(Value::Null))
        .method("getBottom", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.offset_y + h.height)
                    })
                    .unwrap_or(1080.0),
            ))
        })
        .method("setSize", |vm, args| {
            let w = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1920.0);
            let h = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1080.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(hdl) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    hdl.width = w;
                    hdl.height = h;
                }
            }
            Ok(Value::Null)
        })
        .method("setWidth", |vm, args| {
            let w = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1920.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(hdl) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    hdl.width = w;
                }
            }
            Ok(Value::Null)
        })
        .method("getWidth", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.width))
                    .unwrap_or(1920.0),
            ))
        })
        .method("setHeight", |vm, args| {
            let h = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1080.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(hdl) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    hdl.height = h;
                }
            }
            Ok(Value::Null)
        })
        .method("getHeight", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.height))
                    .unwrap_or(1080.0),
            ))
        })
        .method("animateCoord", |_, _| Ok(Value::Null))
        .build()
}

fn build_screen_class(scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let sc_ctor = Rc::clone(&scene);
    let sc_bounds = Rc::clone(&scene);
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
            let id = sg.create_layer(LayerKind::Screen, None);
            if let Some(node) = sg.layers.get_mut(&id) {
                node.width = w;
                node.height = h;
            }
            drop(sg);
            if let Some(inst) = args.this(vm).as_instance().cloned() {
                inst.borrow_mut().set_userdata(LayerHandle::new(id, w, h));
            }
            Ok(Value::Null)
        })
        .method("getBounds", move |vm, args| {
            let (w, h) = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<LayerHandle>()
                        .map(|hdl| (hdl.width as i32, hdl.height as i32))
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
        .method("setVisible", |vm, args| {
            let b = args.bool(vm, 0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.visible = b;
                }
            }
            Ok(Value::Null)
        })
        .method("getVisible", |vm, args| {
            Ok(Value::Bool(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.visible))
                    .unwrap_or(true),
            ))
        })
        .method("setBackgroundColor", |_, _| Ok(Value::Null))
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
                inst.borrow_mut().set_userdata(LayerHandle::new(id, w, h));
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

fn build_picture_class(base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let sc = Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", move |vm, args| {
            init_layer_instance(vm, &args, &sc, LayerKind::Picture)?;
            if let Some(img) = args.get(vm, 0).and_then(Value::as_instance).cloned() {
                let dims = img
                    .borrow()
                    .userdata_ref::<ImageMeta>()
                    .map(|m| (m.width as f32, m.height as f32, m.path.clone()));
                if let (Some((w, h, p)), Some(this_i)) =
                    (dims, args.this(vm).as_instance().cloned())
                {
                    if let Some(hdl) = this_i.borrow_mut().userdata_mut::<LayerHandle>() {
                        hdl.width = w;
                        hdl.height = h;
                        hdl.resource_path = Some(p);
                    }
                }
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
        .method("setOpacity", |vm, args| {
            let o = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.opacity = o;
                }
            }
            Ok(Value::Null)
        })
        .method("getOpacity", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.opacity))
                    .unwrap_or(1.0),
            ))
        })
        .method("animateOpacity", |_, _| Ok(Value::Null))
        .method("clearImageRange", |_, _| Ok(Value::Null))
        .method("assignImageRange", |_, _| Ok(Value::Null))
        .method("registerVertexModulator", |_, _| Ok(Value::Null))
        .method("unregisterVertexModulator", |_, _| Ok(Value::Null))
        .method("setMeshSize", |_, _| Ok(Value::Null))
        .method("getMeshSize", |_, _| Ok(Value::Int(1)))
        .build()
}

fn build_layer_picture_class(base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let sc = Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", move |vm, args| {
            init_layer_instance(vm, &args, &sc, LayerKind::LayerPicture)
        })
        .method("setRot", |_, _| Ok(Value::Null))
        .method("setPrimaryScale", |_, _| Ok(Value::Null))
        .method("setCoord", |vm, args| {
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let y = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.offset_x = x;
                    h.offset_y = y;
                }
            }
            Ok(Value::Null)
        })
        .method("setLeft", |vm, args| {
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.offset_x = x;
                }
            }
            Ok(Value::Null)
        })
        .method("getLeft", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.offset_x))
                    .unwrap_or(0.0),
            ))
        })
        .method("setTop", |vm, args| {
            let y = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.offset_y = y;
                }
            }
            Ok(Value::Null)
        })
        .method("getTop", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.offset_y))
                    .unwrap_or(0.0),
            ))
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
        .method("setOpacity", |vm, args| {
            let o = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.opacity = o;
                }
            }
            Ok(Value::Null)
        })
        .method("getOpacity", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.opacity))
                    .unwrap_or(1.0),
            ))
        })
        .method("setBlendMode", |vm, args| {
            let m = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.blend_mode = m;
                }
            }
            Ok(Value::Null)
        })
        .method("getBlendMode", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.blend_mode)
                    })
                    .unwrap_or(0),
            ))
        })
        .method("setMeshSize", |_, _| Ok(Value::Null))
        .method("registerVertexModulator", |_, _| Ok(Value::Null))
        .method("unregisterVertexModulator", |_, _| Ok(Value::Null))
        .method("clearImageRange", |_, _| Ok(Value::Null))
        .method("assignImageRange", |_, _| Ok(Value::Null))
        .method("contains", |_, _| Ok(Value::Bool(false)))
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

fn build_raw_tex_class(base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let sc = Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", move |vm, args| {
            init_layer_instance(vm, &args, &sc, LayerKind::RawTex)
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
                    .unwrap_or(256),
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
                    .unwrap_or(256),
            ))
        })
        .method("setOpacity", |vm, args| {
            let o = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.opacity = o;
                }
            }
            Ok(Value::Null)
        })
        .method("getOpacity", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.opacity))
                    .unwrap_or(1.0),
            ))
        })
        .method("restore", |_, _| Ok(Value::Bool(true)))
        .method("restoreBackground", |_, _| Ok(Value::Bool(true)))
        .method("getRunning", |_, _| Ok(Value::Bool(false)))
        .method("animateOpacity", |_, _| Ok(Value::Null))
        .method("animateColor", |_, _| Ok(Value::Null))
        .method("setColor", |vm, args| {
            let c = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(-1) as u32;
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.color = c;
                }
            }
            Ok(Value::Null)
        })
        .build()
}

fn build_fill_rect_class(base: ClassRef, scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let sc = Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", move |vm, args| {
            init_layer_instance(vm, &args, &sc, LayerKind::FillRect)
        })
        .method("setRot", |_, _| Ok(Value::Null))
        .method("setPrimaryScale", |_, _| Ok(Value::Null))
        .method("setCoord", |vm, args| {
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let y = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.offset_x = x;
                    h.offset_y = y;
                }
            }
            Ok(Value::Null)
        })
        .method("setLeft", |vm, args| {
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.offset_x = x;
                }
            }
            Ok(Value::Null)
        })
        .method("getLeft", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.offset_x))
                    .unwrap_or(0.0),
            ))
        })
        .method("setTop", |vm, args| {
            let y = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.offset_y = y;
                }
            }
            Ok(Value::Null)
        })
        .method("getTop", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.offset_y))
                    .unwrap_or(0.0),
            ))
        })
        .method("setSize", |vm, args| {
            let w = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let h = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(hdl) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    hdl.width = w;
                    hdl.height = h;
                }
            }
            Ok(Value::Null)
        })
        .method("setWidth", |vm, args| {
            let w = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(hdl) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    hdl.width = w;
                }
            }
            Ok(Value::Null)
        })
        .method("getWidth", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.width))
                    .unwrap_or(0.0),
            ))
        })
        .method("setHeight", |vm, args| {
            let h = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(hdl) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    hdl.height = h;
                }
            }
            Ok(Value::Null)
        })
        .method("getHeight", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.height))
                    .unwrap_or(0.0),
            ))
        })
        .method("setColor", |vm, args| {
            let c = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(-1) as u32;
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.color = c;
                }
            }
            Ok(Value::Null)
        })
        .method("getColor", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.color as i32)
                    })
                    .unwrap_or(-1),
            ))
        })
        .method("setOpacity", |vm, args| {
            let o = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.opacity = o;
                }
            }
            Ok(Value::Null)
        })
        .method("getOpacity", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.opacity))
                    .unwrap_or(1.0),
            ))
        })
        .method("setBlendMode", |vm, args| {
            let m = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.blend_mode = m;
                }
            }
            Ok(Value::Null)
        })
        .method("getBlendMode", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<LayerHandle>()
                            .map(|h| h.blend_mode)
                    })
                    .unwrap_or(0),
            ))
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
                inst.borrow_mut().set_userdata(LayerHandle::new(id, w, h));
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
    let sc = Rc::clone(&scene);
    NativeClassBuilder::derived(base)
        .method("constructor", move |vm, args| {
            init_layer_instance(vm, &args, &sc, LayerKind::Captured)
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
        .method("setOpacity", |vm, args| {
            let o = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(h) = i.borrow_mut().userdata_mut::<LayerHandle>() {
                    h.opacity = o;
                }
            }
            Ok(Value::Null)
        })
        .method("getOpacity", |vm, args| {
            Ok(Value::Float(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<LayerHandle>().map(|h| h.opacity))
                    .unwrap_or(1.0),
            ))
        })
        .method("setOpacityMap", |_, _| Ok(Value::Null))
        .method("setOpacityMapRaw", |_, _| Ok(Value::Null))
        .method("resetOpacityMap", |_, _| Ok(Value::Null))
        .method("setOpacityMapSmoothing", |_, _| Ok(Value::Null))
        .method("getOpacityMapSmoothing", |_, _| Ok(Value::Bool(true)))
        .method("setOpacityMapRepeat", |_, _| Ok(Value::Null))
        .method("animateOpacity", |_, _| Ok(Value::Null))
        .build()
}

/// Ensures `SqString` stays accessible for any string helpers.
#[allow(dead_code)]
fn _keep_sq_string(_: SqString) {}
