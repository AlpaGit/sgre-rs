//! M2LIB text & font classes (`Font`, `PSBFont`, `SystemFont`, `Console`, `Indicator`,
//! `TextRender`).
//!
//! Captures all dialogue, message-box, and console text printed or rendered by SGRE scripts
//! directly into [`SceneGraph::text_nodes`] and [`SceneGraph::dialogue_log`].

use std::cell::RefCell;
use std::rc::Rc;

use m2_squirrel::{NativeClassBuilder, SqString, Table, Value, Vm};

use crate::scene::{SceneGraph, TextNode};

struct TextBoxState {
    id: u64,
    kind: &'static str,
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
    clip_mode: i32,
    pages: Vec<String>,
    text: String,
    visible: bool,
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}

impl TextBoxState {
    fn new(id: u64, kind: &'static str) -> Self {
        Self {
            id,
            kind,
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
            clip_mode: 0,
            pages: Vec::new(),
            text: String::new(),
            visible: true,
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 240.0,
        }
    }
}

/// Registers `Font`, `PSBFont`, `SystemFont`, `Console`, `Indicator`, `TextRender`, and `CONSOLE`.
pub fn register_text_classes(vm: &mut Vm, scene: Rc<RefCell<SceneGraph>>) {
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
    let font_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .build();
    let psb_font_cls = NativeClassBuilder::derived(Rc::clone(&font_cls))
        .method("constructor", |_, _| Ok(Value::Null))
        .build();
    let sys_font_cls = NativeClassBuilder::derived(Rc::clone(&font_cls))
        .method("constructor", |_, _| Ok(Value::Null))
        .method("ready", |_, _| Ok(Value::Bool(true)))
        .build();

    vm.register_class("Font", font_cls);
    vm.register_class("PSBFont", psb_font_cls);
    vm.register_class("SystemFont", sys_font_cls);

    // `Console` (`0x1402702a0`)
    let console_cls = build_console_class(Rc::clone(&scene), "Console");
    vm.register_class("Console", console_cls);

    // `Indicator` (`0x14026d860`)
    let indicator_cls = build_console_class(Rc::clone(&scene), "Indicator");
    vm.register_class("Indicator", indicator_cls);

    // `TextRender` (`0x14003ce20`)
    let text_render_cls = build_text_render_class(scene);
    vm.register_class("TextRender", text_render_cls);
}

fn build_console_class(
    scene: Rc<RefCell<SceneGraph>>,
    kind: &'static str,
) -> m2_squirrel::ClassRef {
    let s = || Rc::clone(&scene);
    NativeClassBuilder::new()
        .method("constructor", {
            let sc = s();
            move |vm, args| {
                let mut sg = sc.borrow_mut();
                let id = sg.alloc_id();
                sg.text_nodes.insert(
                    id,
                    TextNode {
                        id,
                        kind,
                        visible: true,
                        x: 0.0,
                        y: 0.0,
                        width: 1280.0,
                        height: 240.0,
                        opacity: 1.0,
                        text: String::new(),
                        running: false,
                    },
                );
                drop(sg);
                if let Some(inst) = args.this(vm).as_instance().cloned() {
                    inst.borrow_mut().set_userdata(TextBoxState::new(id, kind));
                }
                Ok(Value::Null)
            }
        })
        .method("print", {
            let sc = s();
            move |vm, args| {
                let text = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                if let Some(inst) = args.this(vm).as_instance() {
                    if let Some(tb) = inst.borrow_mut().userdata_mut::<TextBoxState>() {
                        tb.text.push_str(&text);
                        let mut sg = sc.borrow_mut();
                        if let Some(node) = sg.text_nodes.get_mut(&tb.id) {
                            node.text = tb.text.clone();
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
                        tb.text.clear();
                        if let Some(node) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                            node.text.clear();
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
                        tb.text.clear();
                        if let Some(node) = sc.borrow_mut().text_nodes.get_mut(&tb.id) {
                            node.text.clear();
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
                            .map(|t| t.text.is_empty())
                    })
                    .unwrap_or(true),
            ))
        })
        .method("getRunning", |_, _| Ok(Value::Bool(false)))
        .method("setProhibitionString", |_, _| Ok(Value::Null))
        .method("getCursorX", |_, _| Ok(Value::Float(0.0)))
        .method("getCursorY", |_, _| Ok(Value::Float(0.0)))
        .method("getDrawnWidth", |vm, args| {
            let chars = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<TextBoxState>()
                        .map(|t| (t.text.chars().count() as f32) * 24.0)
                })
                .unwrap_or(0.0);
            Ok(Value::Float(chars))
        })
        .method("getDrawnHeight", |_, _| Ok(Value::Float(32.0)))
        .method("setFontScale", |vm, args| {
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
            });
            Ok(Value::Null)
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
        .method("getFontMaxSizeX", |_, _| Ok(Value::Float(32.0)))
        .method("getFontMaxSizeY", |_, _| Ok(Value::Float(32.0)))
        .method("setFontColor", |vm, args| {
            let c = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(-1);
            tb_mut(args.this(vm), |t| t.font_color = c);
            Ok(Value::Null)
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
        .method("setSpace", |vm, args| {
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
            });
            Ok(Value::Null)
        })
        .method("setSpaceX", |vm, args| {
            let sx = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            tb_mut(args.this(vm), |t| t.space_x = sx);
            Ok(Value::Null)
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
        .method("setFontSpeed", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            tb_mut(args.this(vm), |t| t.font_speed = v);
            Ok(Value::Null)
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
        .method("setOpacity", |vm, args| {
            let o = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            tb_mut(args.this(vm), |t| t.opacity = o);
            Ok(Value::Null)
        })
        .method("getOpacity", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.opacity, 1.0)))
        })
        .method("animateOpacity", |_, _| Ok(Value::Null))
        .method("setAlignment", |vm, args| {
            let a = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            tb_mut(args.this(vm), |t| t.alignment = a);
            Ok(Value::Null)
        })
        .method("getAlignment", |vm, args| {
            Ok(Value::Int(tb_get(args.this(vm), |t| t.alignment, 0)))
        })
        .method("storePage", |vm, args| {
            tb_mut(args.this(vm), |t| {
                let s = t.text.clone();
                t.pages.push(s);
            });
            Ok(Value::Null)
        })
        .method("restorePage", |vm, args| {
            let idx = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0) as usize;
            tb_mut(args.this(vm), |t| {
                if let Some(p) = t.pages.get(idx).cloned() {
                    t.text = p;
                }
            });
            Ok(Value::Null)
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
        .method("examine", |vm, args| {
            let s = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
            let tbl = Table::new_ref();
            {
                let mut t = tbl.borrow_mut();
                t.insert_str("width", Value::Float((s.chars().count() as f32) * 24.0));
                t.insert_str("height", Value::Float(32.0));
            }
            Ok(Value::Table(tbl))
        })
        .method("push", |_, _| Ok(Value::Null))
        .method("pop", |_, _| Ok(Value::Null))
        .method("setVisible", |vm, args| {
            let b = args.bool(vm, 0);
            tb_mut(args.this(vm), |t| t.visible = b);
            Ok(Value::Null)
        })
        .method("getVisible", |vm, args| {
            Ok(Value::Bool(tb_get(args.this(vm), |t| t.visible, true)))
        })
        .build()
}

fn build_text_render_class(scene: Rc<RefCell<SceneGraph>>) -> m2_squirrel::ClassRef {
    let sc_ctor = Rc::clone(&scene);
    let sc_ren = Rc::clone(&scene);
    let sc_clr = Rc::clone(&scene);
    NativeClassBuilder::new()
        .method("constructor", move |vm, args| {
            let mut sg = sc_ctor.borrow_mut();
            let id = sg.alloc_id();
            sg.text_nodes.insert(
                id,
                TextNode {
                    id,
                    kind: "TextRender",
                    visible: true,
                    x: 0.0,
                    y: 0.0,
                    width: 1280.0,
                    height: 240.0,
                    opacity: 1.0,
                    text: String::new(),
                    running: false,
                },
            );
            drop(sg);
            if let Some(inst) = args.this(vm).as_instance().cloned() {
                inst.borrow_mut()
                    .set_userdata(TextBoxState::new(id, "TextRender"));
            }
            Ok(Value::Null)
        })
        .method("render", move |vm, args| {
            let text = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if let Some(inst) = args.this(vm).as_instance() {
                if let Some(tb) = inst.borrow_mut().userdata_mut::<TextBoxState>() {
                    tb.text.push_str(&text);
                    let mut sg = sc_ren.borrow_mut();
                    if let Some(node) = sg.text_nodes.get_mut(&tb.id) {
                        node.text = tb.text.clone();
                    }
                    sg.record_text(tb.id, "TextRender", &text);
                }
            }
            Ok(Value::Null)
        })
        .method("renderFile", |_, _| Ok(Value::Null))
        .method("clear", move |vm, args| {
            if let Some(inst) = args.this(vm).as_instance() {
                if let Some(tb) = inst.borrow_mut().userdata_mut::<TextBoxState>() {
                    tb.text.clear();
                    if let Some(node) = sc_clr.borrow_mut().text_nodes.get_mut(&tb.id) {
                        node.text.clear();
                    }
                }
            }
            Ok(Value::Null)
        })
        .method("done", |_, _| Ok(Value::Null))
        .method("doneToImage", |_, _| Ok(Value::Null))
        .method("setOffset", |_, _| Ok(Value::Null))
        .method("setScale", |_, _| Ok(Value::Null))
        .method("setRot", |_, _| Ok(Value::Null))
        .method("setPrimaryScale", |_, _| Ok(Value::Null))
        .method("setVisible", |vm, args| {
            let b = args.bool(vm, 0);
            tb_mut(args.this(vm), |t| t.visible = b);
            Ok(Value::Null)
        })
        .method("getVisible", |vm, args| {
            Ok(Value::Bool(tb_get(args.this(vm), |t| t.visible, true)))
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
            tb_mut(args.this(vm), |t| {
                t.x = x;
                t.y = y;
            });
            Ok(Value::Null)
        })
        .method("setLeft", |vm, args| {
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            tb_mut(args.this(vm), |t| t.x = x);
            Ok(Value::Null)
        })
        .method("getLeft", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.x, 0.0)))
        })
        .method("setTop", |vm, args| {
            let y = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            tb_mut(args.this(vm), |t| t.y = y);
            Ok(Value::Null)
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
        .method("setOption", |_, _| Ok(Value::Null))
        .method("setDefault", |_, _| Ok(Value::Null))
        .method("setRenderSize", |vm, args| {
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
            });
            Ok(Value::Null)
        })
        .method("getVertical", |vm, args| {
            Ok(Value::Bool(tb_get(args.this(vm), |t| t.vertical, false)))
        })
        .method("setVertical", |vm, args| {
            let b = args.bool(vm, 0);
            tb_mut(args.this(vm), |t| t.vertical = b);
            Ok(Value::Null)
        })
        .method("getTimeScale", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.time_scale, 1.0)))
        })
        .method("setTimeScale", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            tb_mut(args.this(vm), |t| t.time_scale = v);
            Ok(Value::Null)
        })
        .method("getFontScale", |vm, args| {
            Ok(Value::Float(tb_get(args.this(vm), |t| t.font_scale_x, 1.0)))
        })
        .method("setFontScale", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            tb_mut(args.this(vm), |t| {
                t.font_scale_x = v;
                t.font_scale_y = v;
            });
            Ok(Value::Null)
        })
        .method("clearFont", |_, _| Ok(Value::Null))
        .method("setFont", |_, _| Ok(Value::Null))
        .method("setStyle", |_, _| Ok(Value::Null))
        .method("resetFont", |_, _| Ok(Value::Null))
        .method("resetStyle", |_, _| Ok(Value::Null))
        .method("getRenderOver", |_, _| Ok(Value::Bool(false)))
        .method("getRenderLines", |vm, args| {
            let lines = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<TextBoxState>()
                        .map(|t| t.text.lines().count().max(1) as i32)
                })
                .unwrap_or(1);
            Ok(Value::Int(lines))
        })
        .method("getRenderCount", |vm, args| {
            let cnt = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<TextBoxState>()
                        .map(|t| t.text.chars().count() as i32)
                })
                .unwrap_or(0);
            Ok(Value::Int(cnt))
        })
        .method("getRenderDelay", |_, _| Ok(Value::Float(0.0)))
        .method("getRenderCurX", |_, _| Ok(Value::Float(0.0)))
        .method("getRenderCurY", |_, _| Ok(Value::Float(0.0)))
        .method("getRenderBounds", |vm, args| {
            let w = tb_get(args.this(vm), |t| t.width, 1280.0);
            let h = tb_get(args.this(vm), |t| t.height, 240.0);
            let tbl = Table::new_ref();
            {
                let mut t = tbl.borrow_mut();
                t.insert_str("left", Value::Float(0.0));
                t.insert_str("top", Value::Float(0.0));
                t.insert_str("width", Value::Float(w));
                t.insert_str("height", Value::Float(h));
            }
            Ok(Value::Table(tbl))
        })
        .method("getMaxScrollOffset", |_, _| Ok(Value::Float(0.0)))
        .method("getMaxScrollLine", |_, _| Ok(Value::Int(0)))
        .method("getKeyWait", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("calcLineOffset", |_, _| Ok(Value::Float(0.0)))
        .method("calcShowCount", |vm, args| {
            let cnt = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<TextBoxState>()
                        .map(|t| t.text.chars().count() as i32)
                })
                .unwrap_or(0);
            Ok(Value::Int(cnt))
        })
        .method("getCharacters", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("getLinkInfo", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("setShowCount", |_, _| Ok(Value::Null))
        .method("setOffsetPos", |_, _| Ok(Value::Null))
        .method("setOffsetLine", |_, _| Ok(Value::Null))
        .method("setClipMode", |vm, args| {
            let m = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            tb_mut(args.this(vm), |t| t.clip_mode = m);
            Ok(Value::Null)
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
