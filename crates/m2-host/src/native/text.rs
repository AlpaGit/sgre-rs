//! M2LIB text & font classes (`Font`, `PSBFont`, `SystemFont`, `Console`, `Indicator`,
//! `TextRender`).
//!
//! Connects text measurement, line wrapping, ruby tags, and progressive typewriter reveal
//! (`calcShowCount` @ `0x14002ee60`, `getRenderBounds` @ `0x14003c5c0`, `setStyle` @ `0x14003dee0`)
//! to real fonts loaded from `font/` via [`m2_media::font`] (`FontRegistry`), capturing all
//! rich styling and laid-out [`crate::TextRun`]s into [`SceneGraph::text_nodes`].

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use m2_squirrel::{NativeClassBuilder, SqString, Table, Value, Vm};

use crate::font_metrics::{TextAlign, TextLayoutParams, layout_m2_text};
use crate::native::graphics::layer_id_of;
use crate::psb_bridge::{BinaryData, PsbObjectData};
use crate::scene::{SceneGraph, TextNode};
use crate::tween::{TweenTarget, TweenValue};
use crate::vfs::Vfs;

/// Userdata stored on `Font`, `PSBFont`, and `SystemFont` instances.
#[derive(Debug, Clone)]
struct FontHandle {
    name: String,
    size: f32,
}

struct TextBoxState {
    id: u64,
    scene: Weak<RefCell<SceneGraph>>,
    kind: &'static str,
    owner_val: Value,
    font_name: String,
    font_size: f32,
    font_scale_x: f32,
    font_scale_y: f32,
    font_color: i32,
    recognize_tag: bool,
    space_x: f32,
    space_y: f32,
    font_speed: f32,
    scroll_speed: f32,
    opacity: f32,
    alignment: i32,
    draw_at_int: bool,
    erase_left_end_space: bool,
    warn_overflow: bool,
    prohibition_width: f32,
    vertical: bool,
    time_scale: f32,
    char_delay: f32,
    clip_mode: i32,
    pages: Vec<String>,
    raw_text: String,
    visible: bool,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}

impl Drop for TextBoxState {
    fn drop(&mut self) {
        if let Some(sc) = self.scene.upgrade()
            && let Ok(mut sg) = sc.try_borrow_mut()
        {
            sg.text_nodes.remove(&self.id);
            sg.stop_tweens(self.id);
        }
    }
}

impl TextBoxState {
    fn new(
        id: u64,
        scene: Weak<RefCell<SceneGraph>>,
        kind: &'static str,
        owner_val: Value,
    ) -> Self {
        Self {
            id,
            scene,
            kind,
            owner_val,
            font_name: String::from("font/textfont24.psb"),
            font_size: 28.0,
            font_scale_x: 1.0,
            font_scale_y: 1.0,
            font_color: -1,
            recognize_tag: true,
            space_x: 0.0,
            space_y: 0.0,
            font_speed: 1.0,
            scroll_speed: 1.0,
            opacity: 1.0,
            alignment: 0,
            draw_at_int: true,
            erase_left_end_space: false,
            warn_overflow: false,
            prohibition_width: 0.0,
            vertical: false,
            time_scale: 1.0,
            char_delay: 1.0,
            clip_mode: 0,
            pages: Vec::new(),
            raw_text: String::new(),
            visible: true,
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 240.0,
        }
    }
}

/// Ensures at least one real font from `font/` (preferring `font_name`, falling back to
/// `font/textfont24.psb` or `font/textfont12.psb`) is registered in [`SceneGraph::font_registry`].
fn ensure_font_loaded(sg: &mut SceneGraph, vfs: &Rc<RefCell<Vfs>>, requested: &str) {
    if !requested.is_empty() && sg.font_registry.raw_bytes(requested).is_some() {
        return;
    }
    let candidates: Vec<String> = if requested.is_empty() {
        vec![
            String::from("font/textfont24.psb"),
            String::from("font/textfont12.psb"),
        ]
    } else {
        vec![
            requested.to_owned(),
            format!("font/{requested}"),
            format!("font/{requested}.psb"),
            format!("font/{requested}.otf"),
            format!("font/{requested}.ttf"),
            String::from("font/textfont24.psb"),
            String::from("font/textfont12.psb"),
        ]
    };
    let mut vf = vfs.borrow_mut();
    for path in candidates {
        if sg.font_registry.raw_bytes(&path).is_some() {
            return;
        }
        if let Ok(bytes) = vf.read_file(&path) {
            if sg.font_registry.register_bytes(&path, bytes) {
                if !requested.is_empty() && path != requested {
                    if let Some(raw) = sg.font_registry.raw_bytes(&path) {
                        sg.font_registry.register_bytes(requested, raw);
                    }
                }
                return;
            }
        }
    }
}

/// Re-lays out `tb.raw_text` using real font metrics from `sg.font_registry` and updates `TextNode`.
fn relayout_text_node(
    sg: &mut SceneGraph,
    vfs: &Rc<RefCell<Vfs>>,
    tb: &TextBoxState,
    reset_reveal_to_zero: bool,
) -> String {
    ensure_font_loaded(sg, vfs, &tb.font_name);
    let eff_size = (tb.font_size * tb.font_scale_y).max(1.0);
    let (_, base_lh) = sg.font_registry.font_cell_metrics(&tb.font_name, eff_size);
    let line_height = (base_lh + tb.space_y).max(1.0);
    let layout = layout_m2_text(
        &sg.font_registry,
        &tb.raw_text,
        TextLayoutParams {
            font_name: &tb.font_name,
            font_size: eff_size,
            max_width: tb.width,
            line_height,
            letter_spacing: tb.space_x,
            align: TextAlign::from_raw(tb.alignment),
            recognize_tag: tb.recognize_tag,
        },
    );
    let plain = layout.plain_text.clone();
    if let Some(node) = sg.text_nodes.get_mut(&tb.id) {
        node.font_name = tb.font_name.clone();
        node.font_size = eff_size;
        node.color = tb.font_color as u32;
        node.line_height = line_height;
        node.letter_spacing = tb.space_x;
        node.align = TextAlign::from_raw(tb.alignment);
        node.vertical = tb.vertical;
        node.text = layout.plain_text;
        node.runs = layout.runs;
        node.total_chars = layout.total_chars;
        node.cursor_x = layout.cursor_x;
        node.cursor_y = layout.cursor_y;
        node.rendered_width = layout.rendered_width;
        node.rendered_height = layout.rendered_height;
        node.rendered_lines = layout.rendered_lines;
        node.char_speed = tb.font_speed;
        node.time_scale = tb.time_scale;
        if reset_reveal_to_zero {
            node.visible_chars = 0;
            node.running = node.total_chars > 0 && tb.font_speed > 0.0;
        } else {
            node.visible_chars = node.visible_chars.min(node.total_chars);
        }
    }
    plain
}

/// Registers `Font`, `PSBFont`, `SystemFont`, `Console`, `Indicator`, `TextRender`, and `CONSOLE`.
pub fn register_text_classes(vm: &mut Vm, scene: Rc<RefCell<SceneGraph>>, vfs: Rc<RefCell<Vfs>>) {
    // `CONSOLE` alignment enum (`0x1402702a0`).
    let console_enum = Table::new_ref();
    {
        let mut ct = console_enum.borrow_mut();
        ct.insert_str("ALIGNMENT_LEFT", Value::Int(0));
        ct.insert_str("ALIGNMENT_CENTER", Value::Int(1));
        ct.insert_str("ALIGNMENT_RIGHT", Value::Int(2));
    }
    vm.const_table()
        .borrow_mut()
        .insert_str("CONSOLE", Value::Table(Rc::clone(&console_enum)));
    vm.set_global("CONSOLE", Value::Table(console_enum));

    // `Font`, `PSBFont`, `SystemFont` (`0x14026c610`, `0x14026c8e0`, `0x14026cbb0`)
    let font_cls = build_font_class(Rc::clone(&scene), Rc::clone(&vfs));
    let psb_font_cls = NativeClassBuilder::derived(Rc::clone(&font_cls))
        .method("constructor", {
            let sc = Rc::clone(&scene);
            let vf = Rc::clone(&vfs);
            move |vm, args| init_font_instance(vm, &args, &sc, &vf)
        })
        .build();
    let sys_font_cls = NativeClassBuilder::derived(Rc::clone(&font_cls))
        .method("constructor", {
            let sc = Rc::clone(&scene);
            let vf = Rc::clone(&vfs);
            move |vm, args| init_font_instance(vm, &args, &sc, &vf)
        })
        .method("ready", |_, _| Ok(Value::Bool(true)))
        .build();

    vm.register_class("Font", font_cls);
    vm.register_class("PSBFont", psb_font_cls);
    vm.register_class("SystemFont", sys_font_cls);

    // `Console` (`0x1402702a0`)
    let console_cls = build_console_class(Rc::clone(&scene), Rc::clone(&vfs), "Console");
    vm.register_class("Console", console_cls);

    // `Indicator` (`0x14026d860`)
    let indicator_cls = build_console_class(Rc::clone(&scene), Rc::clone(&vfs), "Indicator");
    vm.register_class("Indicator", indicator_cls);

    // `TextRender` (`0x14003ce20`)
    let text_render_cls = build_text_render_class(scene, vfs);
    vm.register_class("TextRender", text_render_cls);
}

fn init_font_instance(
    vm: &mut Vm,
    args: &m2_squirrel::NativeArgs,
    scene: &Rc<RefCell<SceneGraph>>,
    vfs: &Rc<RefCell<Vfs>>,
) -> Result<Value, m2_squirrel::VmError> {
    let mut name = String::from("font/textfont24.psb");
    let mut size = 24.0f32;
    let mut loaded_from_obj = false;

    for i in 0..args.len() {
        let Some(v) = args.get(vm, i) else { continue };
        if let Some(s) = v.as_str() {
            if !s.is_empty() {
                name = s.to_owned();
            }
        } else if let Some(n) = v.to_numeric_f32() {
            if n > 0.0 {
                size = n;
            }
        } else if let Some(inst) = v.as_instance() {
            let g = inst.borrow();
            if let Some(po) = g.userdata_ref::<PsbObjectData>() {
                name = po.path.clone();
                scene
                    .borrow_mut()
                    .font_registry
                    .register_bytes(&name, std::sync::Arc::clone(&po.bytes));
                loaded_from_obj = true;
            } else if let Some(bin) = g.userdata_ref::<BinaryData>() {
                scene
                    .borrow_mut()
                    .font_registry
                    .register_bytes(&name, std::sync::Arc::clone(&bin.bytes));
                loaded_from_obj = true;
            }
        }
    }

    if !loaded_from_obj {
        let mut sg = scene.borrow_mut();
        ensure_font_loaded(&mut sg, vfs, &name);
    }

    if let Some(inst) = args.this(vm).as_instance().cloned() {
        inst.borrow_mut().set_userdata(FontHandle { name, size });
    }
    Ok(Value::Null)
}

fn build_font_class(
    scene: Rc<RefCell<SceneGraph>>,
    vfs: Rc<RefCell<Vfs>>,
) -> m2_squirrel::ClassRef {
    let s = || Rc::clone(&scene);
    let v = || Rc::clone(&vfs);
    NativeClassBuilder::new()
        .userdata(|| FontHandle {
            name: String::from("font/textfont24.psb"),
            size: 24.0,
        })
        .method("constructor", {
            let sc = s();
            let vf = v();
            move |vm, args| init_font_instance(vm, &args, &sc, &vf)
        })
        .method("getTextWidth", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                let text = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                let (name, size) = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<FontHandle>()
                            .map(|f| (f.name.clone(), f.size))
                    })
                    .unwrap_or_else(|| (String::from("font/textfont24.psb"), 24.0));
                let mut sg = sc.borrow_mut();
                ensure_font_loaded(&mut sg, &vf, &name);
                let (w, _) = sg.font_registry.measure_string(&name, size, 0.0, text);
                Ok(Value::Float(w))
            }
        })
        .method("getMaxSizeX", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                let (name, size) = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<FontHandle>()
                            .map(|f| (f.name.clone(), f.size))
                    })
                    .unwrap_or_else(|| (String::from("font/textfont24.psb"), 24.0));
                let mut sg = sc.borrow_mut();
                ensure_font_loaded(&mut sg, &vf, &name);
                let (mw, _) = sg.font_registry.font_cell_metrics(&name, size);
                Ok(Value::Float(mw))
            }
        })
        .method("getMaxSizeY", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                let (name, size) = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<FontHandle>()
                            .map(|f| (f.name.clone(), f.size))
                    })
                    .unwrap_or_else(|| (String::from("font/textfont24.psb"), 24.0));
                let mut sg = sc.borrow_mut();
                ensure_font_loaded(&mut sg, &vf, &name);
                let (_, mh) = sg.font_registry.font_cell_metrics(&name, size);
                Ok(Value::Float(mh))
            }
        })
        .build()
}

fn build_console_class(
    scene: Rc<RefCell<SceneGraph>>,
    vfs: Rc<RefCell<Vfs>>,
    kind: &'static str,
) -> m2_squirrel::ClassRef {
    let s = || Rc::clone(&scene);
    let v = || Rc::clone(&vfs);
    NativeClassBuilder::new()
        .method("constructor", {
            let sc = s();
            move |vm, args| {
                let owner_arg = (0..args.len())
                    .find_map(|i| args.get(vm, i).filter(|v| layer_id_of(v).is_some()))
                    .cloned();
                let owner_id = owner_arg.as_ref().and_then(layer_id_of);
                let font_info = (0..args.len()).find_map(|i| {
                    args.get(vm, i)?.as_instance().and_then(|inst| {
                        inst.borrow()
                            .userdata_ref::<FontHandle>()
                            .map(|f| (f.name.clone(), f.size))
                    })
                });
                let mut sg = sc.borrow_mut();
                let id = sg.alloc_id();
                let mut node = TextNode::new(id, kind, owner_id);
                let mut tb = TextBoxState::new(
                    id,
                    Rc::downgrade(&sc),
                    kind,
                    owner_arg.unwrap_or(Value::Null),
                );
                if let Some((fname, fsize)) = font_info {
                    tb.font_name = fname.clone();
                    tb.font_size = fsize;
                    node.font_name = fname;
                    node.font_size = fsize;
                }
                sg.text_nodes.insert(id, node);
                drop(sg);
                if let Some(inst) = args.this(vm).as_instance().cloned() {
                    inst.borrow_mut().set_userdata(tb);
                }
                Ok(Value::Null)
            }
        })
        .method("setOwner", {
            let sc = s();
            move |vm, args| {
                let owner = args.get_or_null(vm, 0).clone();
                let oid = layer_id_of(&owner);
                tb_mut(args.this(vm), |tb| {
                    tb.owner_val = owner;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                        n.owner_id = oid;
                        n.layer_id = oid;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getOwner", |vm, args| {
            let owner = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<TextBoxState>()
                        .map(|t| t.owner_val.clone())
                })
                .unwrap_or(Value::Null);
            Ok(owner)
        })
        .method("setPriority", {
            let sc = s();
            move |vm, args| {
                let p = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                tb_mut(args.this(vm), |tb| {
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                        n.priority = p;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getPriority", {
            let sc = s();
            move |vm, args| {
                let p = tb_id(args.this(vm))
                    .and_then(|id| sc.borrow().text_nodes.get(&id).map(|n| n.priority))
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
                tb_mut(args.this(vm), |tb| {
                    tb.x = x;
                    tb.y = y;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                        n.offset_x = x;
                        n.offset_y = y;
                        n.x = x;
                        n.y = y;
                    }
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
                tb_mut(args.this(vm), |tb| {
                    tb.x = x;
                    tb.y = y;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                        n.x = x;
                        n.y = y;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("setSize", {
            let sc = s();
            move |vm, args| {
                let w = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1280.0);
                let h = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(240.0);
                tb_mut(args.this(vm), |tb| {
                    tb.width = w;
                    tb.height = h;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                        n.width = w;
                        n.height = h;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("print", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                let text = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(tb) = inst.borrow_mut().userdata_mut::<TextBoxState>() {
                        tb.raw_text.push_str(&text);
                        let mut sg = sc.borrow_mut();
                        relayout_text_node(&mut sg, &vf, tb, false);
                        if let Some(node) = sg.text_nodes.get_mut(&tb.id) {
                            node.visible_chars = node.total_chars;
                            node.running = false;
                        }
                        sg.record_text(tb.id, tb.kind, &text);
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("clear", {
            let sc = s();
            move |vm, args| {
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(tb) = inst.borrow_mut().userdata_mut::<TextBoxState>() {
                        tb.raw_text.clear();
                        if let Some(node) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                            node.text.clear();
                            node.runs.clear();
                            node.total_chars = 0;
                            node.visible_chars = 0;
                            node.cursor_x = 0.0;
                            node.cursor_y = 0.0;
                            node.rendered_width = 0.0;
                            node.rendered_height = 0.0;
                            node.rendered_lines = 1;
                            node.running = false;
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("makeEmpty", {
            let sc = s();
            move |vm, args| {
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(tb) = inst.borrow_mut().userdata_mut::<TextBoxState>() {
                        tb.raw_text.clear();
                        if let Some(node) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                            node.text.clear();
                            node.runs.clear();
                            node.total_chars = 0;
                            node.visible_chars = 0;
                            node.cursor_x = 0.0;
                            node.cursor_y = 0.0;
                            node.rendered_width = 0.0;
                            node.rendered_height = 0.0;
                            node.rendered_lines = 1;
                            node.running = false;
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("getEmpty", |vm, args| {
            Ok(Value::Bool(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<TextBoxState>()
                            .map(|t| t.raw_text.is_empty())
                    })
                    .unwrap_or(true),
            ))
        })
        .method("getRunning", {
            let sc = s();
            move |vm, args| {
                let r = tb_id(args.this(vm))
                    .and_then(|id| sc.borrow().text_nodes.get(&id).map(|n| n.running))
                    .unwrap_or(false);
                Ok(Value::Bool(r))
            }
        })
        .method("setProhibitionString", |_, _| Ok(Value::Null))
        .method("getCursorX", {
            let sc = s();
            move |vm, args| {
                let x = tb_id(args.this(vm))
                    .and_then(|id| sc.borrow().text_nodes.get(&id).map(|n| n.cursor_x))
                    .unwrap_or(0.0);
                Ok(Value::Float(x))
            }
        })
        .method("getCursorY", {
            let sc = s();
            move |vm, args| {
                let y = tb_id(args.this(vm))
                    .and_then(|id| sc.borrow().text_nodes.get(&id).map(|n| n.cursor_y))
                    .unwrap_or(0.0);
                Ok(Value::Float(y))
            }
        })
        .method("getDrawnWidth", {
            let sc = s();
            move |vm, args| {
                let w = tb_id(args.this(vm))
                    .and_then(|id| sc.borrow().text_nodes.get(&id).map(|n| n.rendered_width))
                    .unwrap_or(0.0);
                Ok(Value::Float(w))
            }
        })
        .method("getDrawnHeight", {
            let sc = s();
            move |vm, args| {
                let h = tb_id(args.this(vm))
                    .and_then(|id| sc.borrow().text_nodes.get(&id).map(|n| n.rendered_height))
                    .unwrap_or(32.0);
                Ok(Value::Float(h))
            }
        })
        .method("getTextWidth", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                let text = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                let (fname, fsize, sp_x) = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow().userdata_ref::<TextBoxState>().map(|t| {
                            (
                                t.font_name.clone(),
                                (t.font_size * t.font_scale_x).max(1.0),
                                t.space_x,
                            )
                        })
                    })
                    .unwrap_or_else(|| (String::from("font/textfont24.psb"), 28.0, 0.0));
                let mut sg = sc.borrow_mut();
                ensure_font_loaded(&mut sg, &vf, &fname);
                let (w, _) = sg.font_registry.measure_string(&fname, fsize, sp_x, text);
                Ok(Value::Float(w))
            }
        })
        .method("setFontScale", {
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
                tb_mut(args.this(vm), |t| {
                    t.font_scale_x = sx;
                    t.font_scale_y = sy;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.font_size = (t.font_size * sy).max(1.0);
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("setFontScaleX", |vm, args| {
            let sx = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            tb_mut(args.this(vm), |t| t.font_scale_x = sx);
            Ok(Value::Null)
        })
        .method("setFontScaleY", |vm, args| {
            let sy = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            tb_mut(args.this(vm), |t| t.font_scale_y = sy);
            Ok(Value::Null)
        })
        .method("getFontScale", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.font_scale_x, 1.0)))
        })
        .method("getFontScaleX", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.font_scale_x, 1.0)))
        })
        .method("getFontScaleY", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.font_scale_y, 1.0)))
        })
        .method("getFontMaxSizeX", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                let (fname, fsize) = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<TextBoxState>()
                            .map(|t| (t.font_name.clone(), (t.font_size * t.font_scale_x).max(1.0)))
                    })
                    .unwrap_or_else(|| (String::from("font/textfont24.psb"), 28.0));
                let mut sg = sc.borrow_mut();
                ensure_font_loaded(&mut sg, &vf, &fname);
                let (mw, _) = sg.font_registry.font_cell_metrics(&fname, fsize);
                Ok(Value::Float(mw))
            }
        })
        .method("getFontMaxSizeY", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                let (fname, fsize) = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<TextBoxState>()
                            .map(|t| (t.font_name.clone(), (t.font_size * t.font_scale_y).max(1.0)))
                    })
                    .unwrap_or_else(|| (String::from("font/textfont24.psb"), 28.0));
                let mut sg = sc.borrow_mut();
                ensure_font_loaded(&mut sg, &vf, &fname);
                let (_, mh) = sg.font_registry.font_cell_metrics(&fname, fsize);
                Ok(Value::Float(mh))
            }
        })
        .method("setFontColor", {
            let sc = s();
            move |vm, args| {
                let c = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_i32)
                    .unwrap_or(-1);
                tb_mut(args.this(vm), |t| {
                    t.font_color = c;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.color = c as u32;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getFontColor", |vm, args| {
            Ok(Value::Int(tb_get(args.this(vm), |t| t.font_color, -1)))
        })
        .method("setRecognizeTag", |vm, args| {
            let b = args.bool(vm, 0);
            tb_mut(args.this(vm), |t| t.recognize_tag = b);
            Ok(Value::Null)
        })
        .method("getRecognizeTag", |vm, args| {
            Ok(Value::Bool(tb_get(
                args.this(vm),
                |t| t.recognize_tag,
                true,
            )))
        })
        .method("setSpace", {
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
                tb_mut(args.this(vm), |t| {
                    t.space_x = sx;
                    t.space_y = sy;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.letter_spacing = sx;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("setSpaceX", {
            let sc = s();
            move |vm, args| {
                let sx = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                tb_mut(args.this(vm), |t| {
                    t.space_x = sx;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.letter_spacing = sx;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getSpaceX", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.space_x, 0.0)))
        })
        .method("setSpaceY", |vm, args| {
            let sy = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            tb_mut(args.this(vm), |t| t.space_y = sy);
            Ok(Value::Null)
        })
        .method("getSpaceY", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.space_y, 0.0)))
        })
        .method("setFontSpeed", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                tb_mut(args.this(vm), |t| {
                    t.font_speed = v;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.char_speed = v;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getFontSpeed", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.font_speed, 1.0)))
        })
        .method("setScrollSpeed", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            tb_mut(args.this(vm), |t| t.scroll_speed = v);
            Ok(Value::Null)
        })
        .method("getScrollSpeed", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.scroll_speed, 1.0)))
        })
        .method("setEraseLeftEndSpace", |vm, args| {
            let b = args.bool(vm, 0);
            tb_mut(args.this(vm), |t| t.erase_left_end_space = b);
            Ok(Value::Null)
        })
        .method("getEraseLeftEndSpace", |vm, args| {
            Ok(Value::Bool(tb_get(
                args.this(vm),
                |t| t.erase_left_end_space,
                false,
            )))
        })
        .method("setWarnOverflow", |vm, args| {
            let b = args.bool(vm, 0);
            tb_mut(args.this(vm), |t| t.warn_overflow = b);
            Ok(Value::Null)
        })
        .method("getWarnOverflow", |vm, args| {
            Ok(Value::Bool(tb_get(
                args.this(vm),
                |t| t.warn_overflow,
                false,
            )))
        })
        .method("setDrawAtIntegerCoord", |vm, args| {
            let b = args.bool(vm, 0);
            tb_mut(args.this(vm), |t| t.draw_at_int = b);
            Ok(Value::Null)
        })
        .method("getDrawAtIntegerCoord", |vm, args| {
            Ok(Value::Bool(tb_get(args.this(vm), |t| t.draw_at_int, true)))
        })
        .method("setProhibitionWidth", |vm, args| {
            let w = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            tb_mut(args.this(vm), |t| t.prohibition_width = w);
            Ok(Value::Null)
        })
        .method("getProhibitionWidth", |vm, args| {
            Ok(Value::Float(tb_get(
                args.this(vm),
                |t| t.prohibition_width,
                0.0,
            )))
        })
        .method("setOpacity", {
            let sc = s();
            move |vm, args| {
                let o = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                tb_mut(args.this(vm), |t| {
                    t.opacity = o;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.opacity = o;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getOpacity", {
            let sc = s();
            move |vm, args| {
                let o = tb_id(args.this(vm))
                    .and_then(|id| sc.borrow().text_nodes.get(&id).map(|n| n.opacity))
                    .unwrap_or(1.0);
                Ok(Value::Float(o))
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
                if let Some(id) = tb_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.text_nodes.get(&id).map_or(1.0, |n| n.opacity);
                    sg.start_tween(
                        TweenTarget::TextOpacity(id),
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
        .method("stopAnime", {
            let sc = s();
            move |vm, args| {
                if let Some(id) = tb_id(args.this(vm)) {
                    sc.borrow_mut().stop_tweens(id);
                }
                Ok(Value::Null)
            }
        })
        .method("getAnimating", {
            let sc = s();
            move |vm, args| {
                let a = tb_id(args.this(vm)).is_some_and(|id| sc.borrow().is_animating(id));
                Ok(Value::Bool(a))
            }
        })
        .method("setAlignment", {
            let sc = s();
            move |vm, args| {
                let a = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                tb_mut(args.this(vm), |t| {
                    t.alignment = a;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.align = TextAlign::from_raw(a);
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getAlignment", |vm, args| {
            Ok(Value::Int(tb_get(args.this(vm), |t| t.alignment, 0)))
        })
        .method("storePage", |vm, args| {
            tb_mut(args.this(vm), |t| {
                let s = t.raw_text.clone();
                t.pages.push(s);
            });
            Ok(Value::Null)
        })
        .method("restorePage", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                let idx = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0) as usize;
                tb_mut(args.this(vm), |t| {
                    if let Some(p) = t.pages.get(idx).cloned() {
                        t.raw_text = p;
                        let mut sg = sc.borrow_mut();
                        relayout_text_node(&mut sg, &vf, t, false);
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getPageCount", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<TextBoxState>()
                            .map(|t| t.pages.len() as i32)
                    })
                    .unwrap_or(0),
            ))
        })
        .method("examine", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                let text = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                let (fname, fsize, max_w, sp_x, sp_y, align, rec) = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow().userdata_ref::<TextBoxState>().map(|t| {
                            (
                                t.font_name.clone(),
                                (t.font_size * t.font_scale_y).max(1.0),
                                t.width,
                                t.space_x,
                                t.space_y,
                                TextAlign::from_raw(t.alignment),
                                t.recognize_tag,
                            )
                        })
                    })
                    .unwrap_or_else(|| {
                        (
                            String::from("font/textfont24.psb"),
                            28.0,
                            1280.0,
                            0.0,
                            0.0,
                            TextAlign::Left,
                            true,
                        )
                    });
                let mut sg = sc.borrow_mut();
                ensure_font_loaded(&mut sg, &vf, &fname);
                let (_, base_lh) = sg.font_registry.font_cell_metrics(&fname, fsize);
                let layout = layout_m2_text(
                    &sg.font_registry,
                    text,
                    TextLayoutParams {
                        font_name: &fname,
                        font_size: fsize,
                        max_width: max_w,
                        line_height: (base_lh + sp_y).max(1.0),
                        letter_spacing: sp_x,
                        align,
                        recognize_tag: rec,
                    },
                );
                let tbl = Table::new_ref();
                {
                    let mut t = tbl.borrow_mut();
                    t.insert_str("width", Value::Float(layout.rendered_width));
                    t.insert_str("height", Value::Float(layout.rendered_height));
                    t.insert_str("lines", Value::Int(layout.rendered_lines as i32));
                }
                Ok(Value::Table(tbl))
            }
        })
        .method("push", |_, _| Ok(Value::Null))
        .method("pop", |_, _| Ok(Value::Null))
        .method("setVisible", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                tb_mut(args.this(vm), |t| {
                    t.visible = b;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.visible = b;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getVisible", |vm, args| {
            Ok(Value::Bool(tb_get(args.this(vm), |t| t.visible, true)))
        })
        .build()
}

fn apply_style_table(
    tbl: &Table,
    tb: &mut TextBoxState,
    sg: &mut SceneGraph,
    vfs: &Rc<RefCell<Vfs>>,
) {
    if let Some(fname_val) = tbl
        .raw_get_str("font")
        .or_else(|| tbl.raw_get_str("fontName"))
        .or_else(|| tbl.raw_get_str("face"))
    {
        if let Some(fname) = fname_val.as_str() {
            if !fname.is_empty() {
                tb.font_name = fname.to_owned();
                ensure_font_loaded(sg, vfs, &tb.font_name);
            }
        }
    }
    if let Some(sz) = tbl
        .raw_get_str("fontSize")
        .or_else(|| tbl.raw_get_str("size"))
        .as_ref()
        .and_then(Value::to_numeric_f32)
    {
        if sz > 0.0 {
            tb.font_size = sz;
        }
    }
    if let Some(c) = tbl
        .raw_get_str("color")
        .or_else(|| tbl.raw_get_str("fontColor"))
        .as_ref()
        .and_then(Value::to_numeric_i32)
    {
        tb.font_color = c;
    }
    if let Some(sp) = tbl
        .raw_get_str("letterSpacing")
        .or_else(|| tbl.raw_get_str("pitchX"))
        .or_else(|| tbl.raw_get_str("spaceX"))
        .as_ref()
        .and_then(Value::to_numeric_f32)
    {
        tb.space_x = sp;
    }
    if let Some(sy) = tbl
        .raw_get_str("lineSpacing")
        .or_else(|| tbl.raw_get_str("pitchY"))
        .or_else(|| tbl.raw_get_str("spaceY"))
        .as_ref()
        .and_then(Value::to_numeric_f32)
    {
        tb.space_y = sy;
    }
    if let Some(a) = tbl
        .raw_get_str("align")
        .or_else(|| tbl.raw_get_str("alignment"))
        .as_ref()
        .and_then(Value::to_numeric_i32)
    {
        tb.alignment = a;
    }
    if let Some(d) = tbl
        .raw_get_str("delay")
        .or_else(|| tbl.raw_get_str("charDelay"))
        .as_ref()
        .and_then(Value::to_numeric_f32)
    {
        tb.char_delay = d.max(0.0);
    }

    if let Some(node) = sg.text_nodes.get_mut(&tb.id) {
        node.font_name = tb.font_name.clone();
        node.font_size = (tb.font_size * tb.font_scale_y).max(1.0);
        node.color = tb.font_color as u32;
        node.letter_spacing = tb.space_x;
        node.align = TextAlign::from_raw(tb.alignment);

        if let Some(lh) = tbl
            .raw_get_str("lineHeight")
            .or_else(|| tbl.raw_get_str("linePitch"))
            .as_ref()
            .and_then(Value::to_numeric_f32)
        {
            if lh > 0.0 {
                node.line_height = lh;
            }
        }
        if let Some(ec) = tbl
            .raw_get_str("edgeColor")
            .or_else(|| tbl.raw_get_str("outlineColor"))
            .as_ref()
            .and_then(Value::to_numeric_i32)
        {
            node.edge_color = ec as u32;
        }
        if let Some(ew) = tbl
            .raw_get_str("edgeWidth")
            .or_else(|| tbl.raw_get_str("edge"))
            .as_ref()
            .and_then(Value::to_numeric_f32)
        {
            node.edge_width = ew.max(0.0);
        }
        if let Some(sc) = tbl
            .raw_get_str("shadowColor")
            .as_ref()
            .and_then(Value::to_numeric_i32)
        {
            node.shadow_color = sc as u32;
        }
        if let Some(sx) = tbl
            .raw_get_str("shadowOffsetX")
            .or_else(|| tbl.raw_get_str("shadowX"))
            .as_ref()
            .and_then(Value::to_numeric_f32)
        {
            node.shadow_offset[0] = sx;
        }
        if let Some(sy) = tbl
            .raw_get_str("shadowOffsetY")
            .or_else(|| tbl.raw_get_str("shadowY"))
            .as_ref()
            .and_then(Value::to_numeric_f32)
        {
            node.shadow_offset[1] = sy;
        }
    }
}

fn build_text_render_class(
    scene: Rc<RefCell<SceneGraph>>,
    vfs: Rc<RefCell<Vfs>>,
) -> m2_squirrel::ClassRef {
    let s = || Rc::clone(&scene);
    let v = || Rc::clone(&vfs);
    NativeClassBuilder::new()
        .method("constructor", {
            let sc = s();
            move |vm, args| {
                let owner_arg = (0..args.len())
                    .find_map(|i| args.get(vm, i).filter(|v| layer_id_of(v).is_some()))
                    .cloned();
                let owner_id = owner_arg.as_ref().and_then(layer_id_of);
                let mut sg = sc.borrow_mut();
                let id = sg.alloc_id();
                sg.text_nodes
                    .insert(id, TextNode::new(id, "TextRender", owner_id));
                drop(sg);
                if let Some(inst) = args.this(vm).as_instance().cloned() {
                    inst.borrow_mut().set_userdata(TextBoxState::new(
                        id,
                        Rc::downgrade(&sc),
                        "TextRender",
                        owner_arg.unwrap_or(Value::Null),
                    ));
                }
                Ok(Value::Null)
            }
        })
        .method("setOwner", {
            let sc = s();
            move |vm, args| {
                let owner = args.get_or_null(vm, 0).clone();
                let oid = layer_id_of(&owner);
                tb_mut(args.this(vm), |tb| {
                    tb.owner_val = owner;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                        n.owner_id = oid;
                        n.layer_id = oid;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getOwner", |vm, args| {
            let owner = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<TextBoxState>()
                        .map(|t| t.owner_val.clone())
                })
                .unwrap_or(Value::Null);
            Ok(owner)
        })
        .method("setPriority", {
            let sc = s();
            move |vm, args| {
                let p = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                tb_mut(args.this(vm), |tb| {
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                        n.priority = p;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getPriority", {
            let sc = s();
            move |vm, args| {
                let p = tb_id(args.this(vm))
                    .and_then(|id| sc.borrow().text_nodes.get(&id).map(|n| n.priority))
                    .unwrap_or(0);
                Ok(Value::Int(p))
            }
        })
        .method("render", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                let text = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(tb) = inst.borrow_mut().userdata_mut::<TextBoxState>() {
                        tb.raw_text.push_str(&text);
                        let mut sg = sc.borrow_mut();
                        let plain = relayout_text_node(&mut sg, &vf, tb, false);
                        if let Some(n) = sg.text_nodes.get_mut(&tb.id) {
                            if n.visible_chars == 0 && n.total_chars > 0 {
                                n.visible_chars = n.total_chars;
                            }
                        }
                        sg.record_text(tb.id, "TextRender", &plain);
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("renderFile", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                let path = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                if let Ok(bytes) = vf.borrow_mut().read_file(path) {
                    if let Ok(text) = std::str::from_utf8(&bytes) {
                        if let Some(inst) = args.this(vm).as_instance() {
                            if let Some(tb) = inst.borrow_mut().userdata_mut::<TextBoxState>() {
                                tb.raw_text.push_str(text);
                                let mut sg = sc.borrow_mut();
                                let plain = relayout_text_node(&mut sg, &vf, tb, false);
                                sg.record_text(tb.id, "TextRender", &plain);
                            }
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("clear", {
            let sc = s();
            move |vm, args| {
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(tb) = inst.borrow_mut().userdata_mut::<TextBoxState>() {
                        tb.raw_text.clear();
                        if let Some(node) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                            node.text.clear();
                            node.runs.clear();
                            node.total_chars = 0;
                            node.visible_chars = 0;
                            node.cursor_x = 0.0;
                            node.cursor_y = 0.0;
                            node.rendered_width = 0.0;
                            node.rendered_height = 0.0;
                            node.rendered_lines = 1;
                            node.running = false;
                        }
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("done", |_, _| Ok(Value::Null))
        .method("doneToImage", |_, _| Ok(Value::Null))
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
                tb_mut(args.this(vm), |tb| {
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                        n.offset_x = x;
                        n.offset_y = y;
                    }
                });
                Ok(Value::Null)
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
                tb_mut(args.this(vm), |tb| {
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                        n.scale_x = sx;
                        n.scale_y = sy;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("setRot", {
            let sc = s();
            move |vm, args| {
                let r = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                tb_mut(args.this(vm), |tb| {
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                        n.rot = r;
                    }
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
                tb_mut(args.this(vm), |tb| {
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                        n.scale_x = s;
                        n.scale_y = s;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("setVisible", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                tb_mut(args.this(vm), |t| {
                    t.visible = b;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.visible = b;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getVisible", |vm, args| {
            Ok(Value::Bool(tb_get(args.this(vm), |t| t.visible, true)))
        })
        .method("setOpacity", {
            let sc = s();
            move |vm, args| {
                let o = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                tb_mut(args.this(vm), |t| {
                    t.opacity = o;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.opacity = o;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getOpacity", {
            let sc = s();
            move |vm, args| {
                let o = tb_id(args.this(vm))
                    .and_then(|id| sc.borrow().text_nodes.get(&id).map(|n| n.opacity))
                    .unwrap_or(1.0);
                Ok(Value::Float(o))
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
                if let Some(id) = tb_id(args.this(vm)) {
                    let mut sg = sc.borrow_mut();
                    let start = sg.text_nodes.get(&id).map_or(1.0, |n| n.opacity);
                    sg.start_tween(
                        TweenTarget::TextOpacity(id),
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
        .method("stopAnime", {
            let sc = s();
            move |vm, args| {
                if let Some(id) = tb_id(args.this(vm)) {
                    sc.borrow_mut().stop_tweens(id);
                }
                Ok(Value::Null)
            }
        })
        .method("getAnimating", {
            let sc = s();
            move |vm, args| {
                let a = tb_id(args.this(vm)).is_some_and(|id| sc.borrow().is_animating(id));
                Ok(Value::Bool(a))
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
                tb_mut(args.this(vm), |t| {
                    t.x = x;
                    t.y = y;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.x = x;
                        n.y = y;
                    }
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
                tb_mut(args.this(vm), |t| {
                    t.x = x;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.x = x;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getLeft", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.x, 0.0)))
        })
        .method("setTop", {
            let sc = s();
            move |vm, args| {
                let y = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                tb_mut(args.this(vm), |t| {
                    t.y = y;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.y = y;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getTop", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.y, 0.0)))
        })
        .method("getWidth", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.width, 1280.0)))
        })
        .method("getHeight", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.height, 240.0)))
        })
        .method("setOption", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                if let Some(tbl) = args.get(vm, 0).and_then(Value::as_table).cloned() {
                    tb_mut(args.this(vm), |tb| {
                        apply_style_table(&tbl.borrow(), tb, &mut sc.borrow_mut(), &vf);
                    });
                }
                Ok(Value::Null)
            }
        })
        .method("setDefault", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                if let Some(tbl) = args.get(vm, 0).and_then(Value::as_table).cloned() {
                    tb_mut(args.this(vm), |tb| {
                        apply_style_table(&tbl.borrow(), tb, &mut sc.borrow_mut(), &vf);
                    });
                }
                Ok(Value::Null)
            }
        })
        .method("setRenderSize", {
            let sc = s();
            move |vm, args| {
                let w = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1280.0);
                let h = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(240.0);
                tb_mut(args.this(vm), |t| {
                    t.width = w;
                    t.height = h;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.width = w;
                        n.height = h;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getVertical", |vm, args| {
            Ok(Value::Bool(tb_get(args.this(vm), |t| t.vertical, false)))
        })
        .method("setVertical", {
            let sc = s();
            move |vm, args| {
                let b = args.bool(vm, 0);
                tb_mut(args.this(vm), |t| {
                    t.vertical = b;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.vertical = b;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getTimeScale", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.time_scale, 1.0)))
        })
        .method("setTimeScale", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                tb_mut(args.this(vm), |t| {
                    t.time_scale = v;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.time_scale = v;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getFontScale", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.font_scale_x, 1.0)))
        })
        .method("setFontScale", {
            let sc = s();
            move |vm, args| {
                let v = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                tb_mut(args.this(vm), |t| {
                    t.font_scale_x = v;
                    t.font_scale_y = v;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.font_size = (t.font_size * v).max(1.0);
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("clearFont", |_, _| Ok(Value::Null))
        .method("setFont", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                let arg0 = args.get(vm, 0).cloned();
                let arg1 = args.get(vm, 1).cloned();
                tb_mut(args.this(vm), |tb| {
                    let mut sg = sc.borrow_mut();
                    match arg0.as_ref() {
                        Some(Value::String(s)) if !s.as_str().is_empty() => {
                            tb.font_name = s.as_str().to_owned();
                            if let Some(sz) = arg1.as_ref().and_then(Value::to_numeric_f32) {
                                if sz > 0.0 {
                                    tb.font_size = sz;
                                }
                            }
                            ensure_font_loaded(&mut sg, &vf, &tb.font_name);
                        }
                        Some(Value::Table(tbl)) => {
                            apply_style_table(&tbl.borrow(), tb, &mut sg, &vf);
                        }
                        Some(Value::Instance(inst)) => {
                            if let Some(fh) = inst.borrow().userdata_ref::<FontHandle>() {
                                tb.font_name = fh.name.clone();
                                tb.font_size = fh.size;
                                ensure_font_loaded(&mut sg, &vf, &tb.font_name);
                            }
                        }
                        _ => {}
                    }
                    if let Some(n) = sg.text_nodes.get_mut(&tb.id) {
                        n.font_name = tb.font_name.clone();
                        n.font_size = (tb.font_size * tb.font_scale_y).max(1.0);
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("setStyle", {
            let sc = s();
            let vf = v();
            move |vm, args| {
                // `setStyle(name_or_table, table?)` (`0x14003dee0`)
                let tbl = args
                    .get(vm, 0)
                    .and_then(Value::as_table)
                    .or_else(|| args.get(vm, 1).and_then(Value::as_table))
                    .cloned();
                if let Some(tbl) = tbl {
                    tb_mut(args.this(vm), |tb| {
                        apply_style_table(&tbl.borrow(), tb, &mut sc.borrow_mut(), &vf);
                    });
                }
                Ok(Value::Null)
            }
        })
        .method("resetFont", |vm, args| {
            tb_mut(args.this(vm), |t| {
                t.font_name = String::from("font/textfont24.psb");
                t.font_size = 28.0;
            });
            Ok(Value::Null)
        })
        .method("resetStyle", {
            let sc = s();
            move |vm, args| {
                tb_mut(args.this(vm), |t| {
                    t.font_color = -1;
                    t.space_x = 0.0;
                    t.space_y = 0.0;
                    t.alignment = 0;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.color = 0xFFFF_FFFF;
                        n.edge_width = 0.0;
                        n.letter_spacing = 0.0;
                        n.align = TextAlign::Left;
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getRenderOver", {
            let sc = s();
            move |vm, args| {
                let over = tb_id(args.this(vm))
                    .and_then(|id| {
                        sc.borrow()
                            .text_nodes
                            .get(&id)
                            .map(|n| n.rendered_height > n.height)
                    })
                    .unwrap_or(false);
                Ok(Value::Bool(over))
            }
        })
        .method("getRenderLines", {
            let sc = s();
            move |vm, args| {
                let lines = tb_id(args.this(vm))
                    .and_then(|id| {
                        sc.borrow()
                            .text_nodes
                            .get(&id)
                            .map(|n| n.rendered_lines as i32)
                    })
                    .unwrap_or(1);
                Ok(Value::Int(lines))
            }
        })
        .method("getRenderCount", {
            let sc = s();
            move |vm, args| {
                let cnt = tb_id(args.this(vm))
                    .and_then(|id| {
                        sc.borrow()
                            .text_nodes
                            .get(&id)
                            .map(|n| n.total_chars as i32)
                    })
                    .unwrap_or(0);
                Ok(Value::Int(cnt))
            }
        })
        .method("getRenderDelay", {
            let sc = s();
            move |vm, args| {
                let (cnt, delay, scale) = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        let g = i.borrow();
                        let tb = g.userdata_ref::<TextBoxState>()?;
                        let total = sc
                            .borrow()
                            .text_nodes
                            .get(&tb.id)
                            .map_or(0, |n| n.total_chars);
                        Some((total, tb.char_delay, tb.time_scale))
                    })
                    .unwrap_or((0, 0.0, 1.0));
                let total_delay = if cnt > 0 && delay > 0.0 && scale > 0.0 {
                    ((cnt.saturating_sub(1)) as f32) * delay * scale
                } else {
                    0.0
                };
                Ok(Value::Float(total_delay))
            }
        })
        .method("getRenderCurX", {
            let sc = s();
            move |vm, args| {
                let x = tb_id(args.this(vm))
                    .and_then(|id| sc.borrow().text_nodes.get(&id).map(|n| n.cursor_x))
                    .unwrap_or(0.0);
                Ok(Value::Float(x))
            }
        })
        .method("getRenderCurY", {
            let sc = s();
            move |vm, args| {
                let y = tb_id(args.this(vm))
                    .and_then(|id| sc.borrow().text_nodes.get(&id).map(|n| n.cursor_y))
                    .unwrap_or(0.0);
                Ok(Value::Float(y))
            }
        })
        // Verified at `sgre_steam.exe` `0x14003c5c0`: returns `{left, top, right, bottom, width, height}`.
        .method("getRenderBounds", {
            let sc = s();
            move |vm, args| {
                let (w, h) = tb_id(args.this(vm))
                    .and_then(|id| {
                        sc.borrow()
                            .text_nodes
                            .get(&id)
                            .map(|n| (n.rendered_width, n.rendered_height))
                    })
                    .unwrap_or((0.0, 0.0));
                let tbl = Table::with_capacity_ref(6);
                {
                    let mut t = tbl.borrow_mut();
                    t.insert_str("left", Value::Float(0.0));
                    t.insert_str("top", Value::Float(0.0));
                    t.insert_str("right", Value::Float(w));
                    t.insert_str("bottom", Value::Float(h));
                    t.insert_str("width", Value::Float(w));
                    t.insert_str("height", Value::Float(h));
                }
                Ok(Value::Table(tbl))
            }
        })
        .method("getMaxScrollOffset", {
            let sc = s();
            move |vm, args| {
                let off = tb_id(args.this(vm))
                    .and_then(|id| {
                        sc.borrow()
                            .text_nodes
                            .get(&id)
                            .map(|n| (n.rendered_height - n.height).max(0.0))
                    })
                    .unwrap_or(0.0);
                Ok(Value::Float(off))
            }
        })
        .method("getMaxScrollLine", |_, _| Ok(Value::Int(0)))
        .method("getKeyWait", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("calcLineOffset", {
            let sc = s();
            move |vm, args| {
                let line = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let lh = tb_id(args.this(vm))
                    .and_then(|id| sc.borrow().text_nodes.get(&id).map(|n| n.line_height))
                    .unwrap_or(36.0);
                Ok(Value::Float((line.max(0) as f32) * lh))
            }
        })
        // Verified at `sgre_steam.exe` `0x14002ee60`: returns visible char count for elapsed time.
        .method("calcShowCount", {
            let sc = s();
            move |vm, args| {
                let elapsed = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(f32::INFINITY);
                let (total, delay, scale) = args
                    .this(vm)
                    .as_instance()
                    .and_then(|i| {
                        let g = i.borrow();
                        let tb = g.userdata_ref::<TextBoxState>()?;
                        let total = sc
                            .borrow()
                            .text_nodes
                            .get(&tb.id)
                            .map_or(0, |n| n.total_chars);
                        Some((total, tb.char_delay, tb.time_scale))
                    })
                    .unwrap_or((0, 1.0, 1.0));
                let count = if total == 0 {
                    0
                } else if !elapsed.is_finite() || delay <= 0.0 || scale <= 0.0 {
                    total
                } else if elapsed < 0.0 {
                    0
                } else {
                    let step = delay * scale;
                    (((elapsed / step).floor() as usize) + 1).min(total)
                };
                Ok(Value::Int(count as i32))
            }
        })
        .method("getCharacters", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("getLinkInfo", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("setShowCount", {
            let sc = s();
            move |vm, args| {
                let raw = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_i32)
                    .unwrap_or(-1);
                if let Some(id) = tb_id(args.this(vm)) {
                    if let Some(node) = sc.borrow_mut().text_nodes.get_mut(&id) {
                        node.visible_chars = if raw < 0 {
                            node.total_chars
                        } else {
                            (raw as usize).min(node.total_chars)
                        };
                    }
                }
                Ok(Value::Null)
            }
        })
        .method("setOffsetPos", |_, _| Ok(Value::Null))
        .method("setOffsetLine", |_, _| Ok(Value::Null))
        .method("setClipMode", {
            let sc = s();
            move |vm, args| {
                let m = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                tb_mut(args.this(vm), |t| {
                    t.clip_mode = m;
                    if let Some(n) = sc.borrow_mut().text_nodes.get_mut(&t.id) {
                        n.clip_rect = if m != 0 {
                            Some([0.0, 0.0, n.width, n.height])
                        } else {
                            None
                        };
                    }
                });
                Ok(Value::Null)
            }
        })
        .method("getClipMode", |vm, args| {
            Ok(Value::Int(tb_get(args.this(vm), |t| t.clip_mode, 0)))
        })
        .method("setClipOffset", |_, _| Ok(Value::Null))
        .method("escape", |vm, args| {
            let s = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
            Ok(Value::String(SqString::new(s)))
        })
        .build()
}

fn tb_id(val: &Value) -> Option<u64> {
    val.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<TextBoxState>().map(|t| t.id))
}

fn tb_mut(val: &Value, f: impl FnOnce(&mut TextBoxState)) {
    if let Some(i) = val.as_instance() {
        if let Some(tb) = i.borrow_mut().userdata_mut::<TextBoxState>() {
            f(tb);
        }
    }
}

fn tb_get<T: Copy>(val: &Value, f: impl FnOnce(&TextBoxState) -> T, default: T) -> T {
    val.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<TextBoxState>().map(f))
        .unwrap_or(default)
}
