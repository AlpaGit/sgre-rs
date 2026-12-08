//! Master registration for all M2LIB native classes and globals verified against
//! `sgre_steam.exe` (`0x140045390`, `0x14023b5b0`, `0x140286c50`).

pub mod graphics;
pub mod input;
pub mod media;
pub mod motion;
pub mod platform;
pub mod text;

use std::cell::RefCell;
use std::rc::Rc;

use m2_archive::PsbRef;
use m2_squirrel::{NativeClassBuilder, SqClass, SqString, Table, Value, Vm, VmError};

use crate::psb_bridge::PsbClasses;
use crate::scene::{HostEvent, SceneGraph};
use crate::scheduler::Scheduler;
use crate::vfs::Vfs;

/// Registers the M2LIB root `Object` base class (`sgre_steam.exe` `0x140226aa0`) with
/// automatic `getXxx`/`setXxx` property dispatch (`0x1402294e0`, `0x1402296f0`),
/// `hasSetProp` (`0x140229a10`), `setDelegate`/`getDelegate`, and `notify`/`notifyAll`.
pub fn register_object_class(vm: &mut Vm, sched: Rc<RefCell<Scheduler>>) -> m2_squirrel::ClassRef {
    fn capitalize_prefix(prefix: &str, key: &str) -> String {
        let mut out = String::with_capacity(prefix.len() + key.len());
        out.push_str(prefix);
        let mut chars = key.chars();
        if let Some(first) = chars.next() {
            out.push(first.to_ascii_uppercase());
            out.push_str(chars.as_str());
        }
        out
    }

    let get_depth = Rc::new(std::cell::Cell::new(0u32));
    let get_impl = {
        let get_depth = Rc::clone(&get_depth);
        move |vm: &mut Vm, args: m2_squirrel::NativeArgs| -> Result<Value, VmError> {
            let cur_depth = get_depth.get();
            if cur_depth >= 12 {
                return Err(vm.throw_null());
            }
            struct DepthGuard(Rc<std::cell::Cell<u32>>);
            impl Drop for DepthGuard {
                fn drop(&mut self) {
                    self.0.set(self.0.get().saturating_sub(1));
                }
            }
            get_depth.set(cur_depth + 1);
            let _guard = DepthGuard(Rc::clone(&get_depth));

            let this_val = args.this(vm).clone();
            let key_val = args.get_or_null(vm, 0).clone();
            let Some(key_str) = key_val.as_str() else {
                return Err(vm.throw_null());
            };
            if key_str.is_empty() {
                return Err(vm.throw_null());
            }
            // 1. Try `get` + Capitalized(key) on `this` without triggering `_get` again.
            let getter_key = Value::string(&capitalize_prefix("get", key_str));
            if let Ok(Some(getter)) = vm.raw_get(&this_val, &getter_key) {
                match vm.call_value(&getter, this_val.clone(), &[]) {
                    Ok(res) => return Ok(res),
                    Err(e) => {
                        tracing::debug!(
                            "Object::_get getter '{}' failed: {e}",
                            getter_key.default_to_string()
                        );
                    }
                }
            }
            // 2. Fall back to `Object.setDelegate(delegate)` if attached (dereferencing WeakRef).
            let delegate = this_val
                .as_instance()
                .and_then(|i| i.borrow().object_delegate.clone())
                .map(|d| d.real_val());
            if let Some(del) = delegate {
                if !matches!(del, Value::Null) {
                    if let Some(val) = vm.get_property(&del, &key_val)? {
                        // Bind delegate as `env` when forwarding a Squirrel or native closure
                        // (`sgre_steam.exe` `0x1402294e0`: `(type - 0x8000100) & 0xfffffeff == 0`).
                        match &val {
                            Value::Closure(c) if c.env.is_none() => {
                                return Ok(Value::Closure(c.bind_env(del)));
                            }
                            Value::NativeClosure(nc) if nc.env.is_none() => {
                                return Ok(Value::NativeClosure(nc.bind_env(del)));
                            }
                            _ => return Ok(val),
                        }
                    }
                }
            }
            Err(vm.throw_null())
        }
    };

    let set_depth = Rc::new(std::cell::Cell::new(0u32));
    let set_impl = {
        let set_depth = Rc::clone(&set_depth);
        move |vm: &mut Vm, args: m2_squirrel::NativeArgs| -> Result<Value, VmError> {
            let cur_depth = set_depth.get();
            if cur_depth >= 12 {
                return Err(vm.throw_null());
            }
            struct DepthGuard(Rc<std::cell::Cell<u32>>);
            impl Drop for DepthGuard {
                fn drop(&mut self) {
                    self.0.set(self.0.get().saturating_sub(1));
                }
            }
            set_depth.set(cur_depth + 1);
            let _guard = DepthGuard(Rc::clone(&set_depth));

            let this_val = args.this(vm).clone();
            let key_val = args.get_or_null(vm, 0).clone();
            let new_val = args.get_or_null(vm, 1).clone();
            let Some(key_str) = key_val.as_str() else {
                return Err(vm.throw_null());
            };
            if key_str.is_empty() {
                return Err(vm.throw_null());
            }
            let setter_key = Value::string(&capitalize_prefix("set", key_str));
            if let Ok(Some(setter)) = vm.raw_get(&this_val, &setter_key) {
                if vm
                    .call_value(&setter, this_val.clone(), std::slice::from_ref(&new_val))
                    .is_ok()
                {
                    return Ok(new_val);
                }
            }
            let delegate = this_val
                .as_instance()
                .and_then(|i| i.borrow().object_delegate.clone())
                .map(|d| d.real_val());
            if let Some(del) = delegate {
                if !matches!(del, Value::Null)
                    && vm.set_slot(&del, &key_val, new_val.clone()).is_ok()
                {
                    return Ok(new_val);
                }
            }
            Err(vm.throw_null())
        }
    };

    let get_fn = Rc::new(get_impl);
    let set_fn = Rc::new(set_impl);
    let get_fn2 = Rc::clone(&get_fn);
    let set_fn2 = Rc::clone(&set_fn);
    let s_notify = Rc::clone(&sched);
    let s_notify_all = Rc::clone(&sched);
    let obj_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("destructor", |_, _| Ok(Value::Null))
        .method("notify", move |vm, args| {
            let target = args.this(vm).clone();
            s_notify.borrow_mut().notify_value(&target);
            Ok(Value::Null)
        })
        .method("notifyAll", move |vm, args| {
            let target = args.this(vm).clone();
            s_notify_all.borrow_mut().notify_value(&target);
            Ok(Value::Null)
        })
        .method("hasSetProp", |vm, args| {
            let this_val = args.this(vm).clone();
            let Some(key_str) = args.get(vm, 0).and_then(Value::as_str) else {
                return Ok(Value::Bool(false));
            };
            if key_str.is_empty() {
                return Ok(Value::Bool(false));
            }
            let setter_key = Value::string(&capitalize_prefix("set", key_str));
            if matches!(vm.raw_get(&this_val, &setter_key), Ok(Some(_))) {
                return Ok(Value::Bool(true));
            }
            let raw_key = Value::string(key_str);
            Ok(Value::Bool(matches!(
                vm.raw_get(&this_val, &raw_key),
                Ok(Some(_))
            )))
        })
        .method("setDelegate", |vm, args| {
            let del = args.get_or_null(vm, 0).clone();
            if let Some(inst) = args.this(vm).as_instance().cloned() {
                inst.borrow_mut().object_delegate = if matches!(del, Value::Null) {
                    None
                } else {
                    Some(del)
                };
            }
            Ok(Value::Null)
        })
        .method("getDelegate", |vm, args| {
            let del = args
                .this(vm)
                .as_instance()
                .and_then(|i| i.borrow().object_delegate.clone())
                .unwrap_or(Value::Null);
            Ok(del)
        })
        .method("_get", move |vm, args| get_fn(vm, args))
        .method("get", move |vm, args| get_fn2(vm, args))
        .method("_set", move |vm, args| set_fn(vm, args))
        .method("set", move |vm, args| set_fn2(vm, args))
        .build();

    vm.register_class("Object", Rc::clone(&obj_cls));
    obj_cls
}

/// Attaches M2LIB `Object` inheritance (`_get`/`_set` property accessors, `notify`, `setDelegate`)
/// to every unlocked native class currently registered in the VM root table.
pub fn attach_object_base_to_native_classes(vm: &Vm, object_cls: &m2_squirrel::ClassRef) {
    let root = vm.root_table();
    let classes: Vec<m2_squirrel::ClassRef> = root
        .borrow()
        .iter()
        .filter_map(|(k, v)| {
            let name = k.as_str()?;
            if name == "Object" || name == "regexp" {
                return None;
            }
            v.as_class().cloned()
        })
        .collect();
    for cls in classes {
        if !Rc::ptr_eq(&cls, object_cls) {
            cls.borrow_mut().inherit_missing_from(object_cls);
        }
    }
}

/// Registers all M2LIB core globals (`0x140045390`), `System`, `SysInfo`, `Resource`, `FileInfo`,
/// and utility classes (`Random`, `Region`, `BitFlag`, `PitchRoll`, `AffineMatrix`, `AffineLayer`,
/// `HitCheckManager`), then delegates to graphics, text, motion, input, media, and platform modules.
pub fn register_all_natives(
    vm: &mut Vm,
    scene: Rc<RefCell<SceneGraph>>,
    vfs: Rc<RefCell<Vfs>>,
    psb_classes: PsbClasses,
    raw_tex_hooks: Rc<RefCell<Vec<(u64, Value)>>>,
) {
    register_platform_globals(vm, Rc::clone(&scene), Rc::clone(&vfs));
    register_system_class(vm, Rc::clone(&scene), Rc::clone(&vfs));
    register_resource_class(vm, Rc::clone(&vfs), psb_classes.clone());
    register_file_info_class(vm, Rc::clone(&vfs));
    register_sysinfo_class(vm);
    register_utility_classes(vm);

    graphics::register_graphics_classes(
        vm,
        Rc::clone(&scene),
        Rc::clone(&vfs),
        psb_classes,
        raw_tex_hooks,
    );
    text::register_text_classes(vm, Rc::clone(&scene), Rc::clone(&vfs));
    motion::register_motion_classes(vm, Rc::clone(&scene), Rc::clone(&vfs));
    input::register_input_classes(vm, Rc::clone(&scene));
    media::register_media_classes(vm, Rc::clone(&scene));
    platform::register_platform_stubs(vm, scene);

    // Attach `LayerBase` methods to all native layer-derived classes without overwriting their
    // specialized methods (matches `sgre_steam.exe` inheritance hierarchy).
    if let Some(Value::Class(layer_base)) = vm.get_global("LayerBase") {
        for name in [
            "Console",
            "Indicator",
            "Emote",
            "Movie",
            "DrawMovie",
            "LayerMovie",
            "Screen",
        ] {
            if let Some(Value::Class(cls)) = vm.get_global(name) {
                cls.borrow_mut().inherit_missing_from(&layer_base);
            }
        }
    }
}

/// Registers platform constants and global helper functions verified at `0x140045390`.
fn register_platform_globals(vm: &mut Vm, scene: Rc<RefCell<SceneGraph>>, vfs: Rc<RefCell<Vfs>>) {
    vm.set_global("TARGET", Value::string("WIND3D11"));
    vm.set_global("ARCHIVE_INFO_EXT", Value::string(".psb.m"));
    vm.set_global("ARCHIVE_BODY_EXT", Value::string(".bin"));

    vm.register_fn("calcPitch", |vm, args| {
        let a = args
            .get(vm, 0)
            .and_then(Value::to_numeric_f32)
            .unwrap_or(0.0);
        let b = args
            .get(vm, 1)
            .and_then(Value::to_numeric_f32)
            .unwrap_or(1.0);
        Ok(Value::Float(if b == 0.0 { 1.0 } else { a / b }))
    });
    vm.register_fn("ARGB2RGBA", |vm, args| {
        let c = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0) as u32;
        let rgba = ((c & 0x00FF_FFFF) << 8) | ((c >> 24) & 0xFF);
        Ok(Value::Int(rgba as i32))
    });
    vm.register_fn("RGBA2ARGB", |vm, args| {
        let c = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0) as u32;
        let argb = ((c & 0xFF) << 24) | ((c >> 8) & 0x00FF_FFFF);
        Ok(Value::Int(argb as i32))
    });
    vm.register_fn("getReadedTextCount", |_, _| Ok(Value::Int(0)));
    {
        let sc = Rc::clone(&scene);
        vm.register_fn("GetSystemTickCount", move |_, _| {
            Ok(Value::Int((sc.borrow().frame * 16) as i32))
        });
    }
    vm.register_fn("removeCR", |vm, args| {
        let s = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
        Ok(Value::String(SqString::from_string(s.replace('\r', ""))))
    });
    vm.register_fn("countCR", |vm, args| {
        let s = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
        Ok(Value::Int(s.bytes().filter(|&b| b == b'\n').count() as i32))
    });
    vm.register_fn("isDownloadTitle", |_, _| Ok(Value::Bool(true)));
    vm.register_fn("messageBox", |_, _| Ok(Value::Int(0)));
    vm.register_fn("initScreenShot", |_, _| Ok(Value::Null));
    vm.register_fn("setRecordEnable", |_, _| Ok(Value::Null));
    vm.register_fn("setRecordType", |_, _| Ok(Value::Null));
    vm.register_fn("initInputPad", |_, _| Ok(Value::Null));
    vm.register_fn("initDLC", |_, _| Ok(Value::Null));
    vm.register_fn("funcKeyPressed", |_, _| Ok(Value::Bool(false)));
    vm.register_fn("altEnterPressed", |_, _| Ok(Value::Bool(false)));
    vm.register_fn("showMemoryInfo", |_, _| Ok(Value::Null));
    vm.register_fn("debughook", |_, _| Ok(Value::Null));
    // Verified `sgre_steam.exe` `0x14004bc50`: returns `g_140966000` (initialized to `1` in `.data`
    // with no writers), so `KEY_OK = KEY.A` (`Enter`/`Space`/`Z`) and `KEY_CANCEL = KEY.B` (`Esc`/`Back`/`X`).
    vm.register_fn("isCircleButtonOK", |_, _| Ok(Value::Bool(true)));
    vm.register_fn("cuthan", |vm, args| {
        let s = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
        Ok(Value::string(s))
    });
    vm.register_fn("cut_nonascii", |vm, args| {
        let s = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
        let out: String = s.chars().filter(char::is_ascii).collect();
        Ok(Value::String(SqString::from_string(out)))
    });
    vm.register_fn("isActive", |_, _| Ok(Value::Bool(true)));
    vm.register_fn("SetSpecialKey", |_, _| Ok(Value::Null));
    vm.register_fn("SetScaleWithFullscreen", |_, _| Ok(Value::Null));
    vm.register_fn("InitScaleMode", |_, _| Ok(Value::Null));
    vm.register_fn("SetDefaultScaleMode", |_, _| Ok(Value::Null));
    vm.register_fn("GetDefaultScaleMode", |_, _| Ok(Value::Int(0)));
    vm.register_fn("getWMChar", |_, _| Ok(Value::string("")));
    vm.register_fn("getDownKey", |_, _| Ok(Value::Int(0)));
    vm.register_fn("checkScaleMode", |_, _| Ok(Value::Bool(true)));
    vm.register_fn("checkSetScaleMode", |_, _| Ok(Value::Bool(true)));
    {
        let sc = Rc::clone(&scene);
        vm.register_fn("setScaleMode", move |vm, args| {
            sc.borrow_mut().scale_mode =
                args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            Ok(Value::Null)
        });
    }
    {
        let sc = Rc::clone(&scene);
        vm.register_fn("getScaleMode", move |_, _| {
            Ok(Value::Int(sc.borrow().scale_mode))
        });
    }
    vm.register_fn("setScaleModeValue", |_, _| Ok(Value::Int(0)));
    vm.register_fn("resetScaleModeValue", |_, _| Ok(Value::Int(0)));
    vm.register_fn("isScaleMode_SizeDirect", |_, _| Ok(Value::Bool(false)));
    {
        let sc = Rc::clone(&scene);
        vm.register_fn("setFullScreen", move |vm, args| {
            sc.borrow_mut().fullscreen = args.bool(vm, 0);
            Ok(Value::Null)
        });
    }
    {
        let sc = Rc::clone(&scene);
        vm.register_fn("getFullScreen", move |_, _| {
            Ok(Value::Bool(sc.borrow().fullscreen))
        });
    }
    vm.register_fn("setConfigMode", |_, _| Ok(Value::Null));
    vm.register_fn("setResolutionChanging", |_, _| Ok(Value::Null));
    vm.register_fn("getResolutionChanging", |_, _| Ok(Value::Bool(false)));
    vm.register_fn("entryRequestScreenCallback", |_, _| Ok(Value::Null));
    vm.register_fn("entryRequestFinishCallback", |_, _| Ok(Value::Null));
    vm.register_fn("entryResolutionChangeCallback", |_, _| Ok(Value::Null));
    vm.register_fn("entryChangePauseCallback", |_, _| Ok(Value::Null));
    vm.register_fn("loadFullScreen", |_, _| Ok(Value::Null));
    {
        let sc = Rc::clone(&scene);
        vm.register_fn("reqExitGame", move |_, _| {
            let mut sg = sc.borrow_mut();
            sg.exit_requested = true;
            sg.events.push(HostEvent::ExitRequested);
            Ok(Value::Null)
        });
    }
    {
        let sc = Rc::clone(&scene);
        vm.register_fn("isSteamOS", move |_, _| {
            Ok(Value::Bool(sc.borrow().steam_os))
        });
    }
    {
        let sc = Rc::clone(&scene);
        vm.register_fn("isSteamDeck", move |_, _| {
            Ok(Value::Bool(sc.borrow().steam_deck))
        });
    }
    {
        let vf = Rc::clone(&vfs);
        vm.register_fn("isExistFile", move |vm, args| {
            let path = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
            Ok(Value::Bool(vf.borrow().exists(path)))
        });
    }
    vm.register_fn("parseCSV", |vm, args| {
        let src = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
        Ok(parse_csv_to_sq(src))
    });
    vm.register_fn("parseJSON", |vm, args| {
        let src = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
        Ok(parse_json_to_sq(src))
    });
    vm.register_fn("SystemInputText", |_, _| Ok(Value::string("")));
    vm.register_fn("SetMouseShow", |_, _| Ok(Value::Null));
    vm.register_fn("SetMouseCursor", |_, _| Ok(Value::Null));
    vm.register_fn("printCallStack", |_, _| Ok(Value::Null));
    vm.register_fn("notifyAllExceptions", |_, _| Ok(Value::Null));
}

/// Registers `System` (`0x140286c50`) and its consttable enums (`SystemDrawLatency`,
/// `SystemConsoleRegion`, `SYSTEM`, `TIMERALERTFLAG`).
fn register_system_class(vm: &mut Vm, scene: Rc<RefCell<SceneGraph>>, vfs: Rc<RefCell<Vfs>>) {
    // Enums in consttable (`0x140286c50`).
    let lat = Table::new_ref();
    {
        let mut t = lat.borrow_mut();
        t.insert_str("MODE_0V", Value::Int(0));
        t.insert_str("MODE_1V", Value::Int(1));
        t.insert_str("MODE_2V", Value::Int(2));
    }
    vm.const_table()
        .borrow_mut()
        .insert_str("SystemDrawLatency", Value::Table(Rc::clone(&lat)));
    vm.set_global("SystemDrawLatency", Value::Table(lat));

    let reg = Table::new_ref();
    {
        let mut t = reg.borrow_mut();
        t.insert_str("JAPAN", Value::Int(0));
        t.insert_str("USA", Value::Int(1));
        t.insert_str("EUROPE", Value::Int(2));
        t.insert_str("ASIA", Value::Int(3));
        t.insert_str("OTHER", Value::Int(4));
    }
    vm.const_table()
        .borrow_mut()
        .insert_str("SystemConsoleRegion", Value::Table(Rc::clone(&reg)));
    vm.set_global("SystemConsoleRegion", Value::Table(reg));

    let sys_e = Table::new_ref();
    {
        let mut t = sys_e.borrow_mut();
        t.insert_str("MASK_MODE_STENCIL", Value::Int(0));
        t.insert_str("MASK_MODE_ALPHA", Value::Int(1));
    }
    vm.const_table()
        .borrow_mut()
        .insert_str("SYSTEM", Value::Table(Rc::clone(&sys_e)));
    vm.set_global("SYSTEM", Value::Table(sys_e));

    let timer_e = Table::new_ref();
    {
        let mut t = timer_e.borrow_mut();
        t.insert_str("SNOOZE", Value::Int(1));
        t.insert_str("DAILY", Value::Int(2));
        t.insert_str("WEEKLY_ALL", Value::Int(0x7F00));
        t.insert_str("SUNDAY", Value::Int(0x100));
        t.insert_str("MONDAY", Value::Int(0x200));
        t.insert_str("TUESDAY", Value::Int(0x400));
        t.insert_str("WEDNESDAY", Value::Int(0x800));
        t.insert_str("THURSDAY", Value::Int(0x1000));
        t.insert_str("FRIDAY", Value::Int(0x2000));
        t.insert_str("SATURDAY", Value::Int(0x4000));
    }
    vm.const_table()
        .borrow_mut()
        .insert_str("TIMERALERTFLAG", Value::Table(Rc::clone(&timer_e)));
    vm.set_global("TIMERALERTFLAG", Value::Table(timer_e));

    let s = || Rc::clone(&scene);
    let v = || Rc::clone(&vfs);

    let system_cls = NativeClassBuilder::new()
        // Verified at `sgre_steam.exe` `0x140b06dd0` (`M_SPEC = win`): loads `spec_win.nut` /
        // `rsc_spec_win.nut` so `movieExt` and `movieExtDec` resolve to `.webm`.
        .method("getSpec", |_, _| Ok(Value::string("win")))
        .method("inform", |_, _| Ok(Value::Null))
        .method("setDebugMenuActive", |_, _| Ok(Value::Null))
        .method("getDebugMenuActive", |_, _| Ok(Value::Bool(false)))
        .method("setVariableFrame", {
            let sc = s();
            move |vm, args| {
                sc.borrow_mut().variable_frame = args.bool(vm, 0);
                Ok(Value::Null)
            }
        })
        .method("getVariableFrame", {
            let sc = s();
            move |_, _| Ok(Value::Bool(sc.borrow().variable_frame))
        })
        .method("setVerbose", |_, _| Ok(Value::Null))
        .method("getVerbose", |_, _| Ok(Value::Bool(false)))
        .method("setResourceMeter", |_, _| Ok(Value::Null))
        .method("getResourceMeter", |_, _| Ok(Value::Bool(false)))
        .method("setInterval", {
            let sc = s();
            move |vm, args| {
                sc.borrow_mut().interval =
                    args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(1);
                Ok(Value::Null)
            }
        })
        .method("getInterval", {
            let sc = s();
            move |_, _| Ok(Value::Int(sc.borrow().interval))
        })
        .method("setBgMargin", |_, _| Ok(Value::Null))
        .method("getBgMargin", |_, _| Ok(Value::Int(0)))
        .method("getPassedFrame", {
            let sc = s();
            move |_, _| Ok(Value::Int(sc.borrow().interval.max(1)))
        })
        .method("getUsedFrame", |_, _| Ok(Value::Int(1)))
        .method("getElapsedFrame", |_, _| Ok(Value::Float(1.0)))
        .method("getDisplayDebugRevision", |_, _| Ok(Value::Bool(false)))
        .method("getDebugBuild", |_, _| Ok(Value::Bool(false)))
        .method("getCpuLoad", |_, _| Ok(Value::Float(0.1)))
        .method("getGpuLoad", |_, _| Ok(Value::Float(0.1)))
        .method("getFps", |_, _| Ok(Value::Float(60.0)))
        .method("getTotalGameLoopCount", {
            let sc = s();
            move |_, _| Ok(Value::Int(sc.borrow().frame as i32))
        })
        .method("getSqHeapLoad", |_, _| Ok(Value::Float(0.1)))
        .method("getLog", |_, _| Ok(Value::string("")))
        .method("getErrLog", |_, _| Ok(Value::string("")))
        .method("getScreenBounds", {
            let sc = s();
            move |_, _| {
                let sg = sc.borrow();
                let tbl = Table::new_ref();
                {
                    let mut t = tbl.borrow_mut();
                    t.insert_str("left", Value::Int(0));
                    t.insert_str("top", Value::Int(0));
                    t.insert_str("right", Value::Int(sg.width as i32));
                    t.insert_str("bottom", Value::Int(sg.height as i32));
                    t.insert_str("width", Value::Int(sg.width as i32));
                    t.insert_str("height", Value::Int(sg.height as i32));
                }
                Ok(Value::Table(tbl))
            }
        })
        .method("getSafeScreenBounds", {
            let sc = s();
            move |_, _| {
                let sg = sc.borrow();
                let tbl = Table::new_ref();
                {
                    let mut t = tbl.borrow_mut();
                    t.insert_str("left", Value::Int(0));
                    t.insert_str("top", Value::Int(0));
                    t.insert_str("right", Value::Int(sg.width as i32));
                    t.insert_str("bottom", Value::Int(sg.height as i32));
                    t.insert_str("width", Value::Int(sg.width as i32));
                    t.insert_str("height", Value::Int(sg.height as i32));
                }
                Ok(Value::Table(tbl))
            }
        })
        .method("setDrawSafeScreenBounds", |_, _| Ok(Value::Null))
        .method("getDrawSafeScreenBounds", |_, _| Ok(Value::Bool(false)))
        .method("setSafeScreenRatio", |_, _| Ok(Value::Null))
        .method("getSafeScreenRatio", |_, _| Ok(Value::Float(1.0)))
        .method("getScreenScale", |_, _| Ok(Value::Float(1.0)))
        .method("setDrawTearingTestGauge", |_, _| Ok(Value::Null))
        .method("getDrawTearingTestGauge", |_, _| Ok(Value::Bool(false)))
        .method("getOutputResolution", {
            let sc = s();
            move |_, _| {
                let sg = sc.borrow();
                let tbl = Table::new_ref();
                tbl.borrow_mut()
                    .insert_str("width", Value::Int(sg.width as i32));
                tbl.borrow_mut()
                    .insert_str("height", Value::Int(sg.height as i32));
                Ok(Value::Table(tbl))
            }
        })
        .method("getInterlace", |_, _| Ok(Value::Bool(false)))
        .method("getUseHardwareScaler", |_, _| Ok(Value::Bool(false)))
        .method("getPal50Hz", |_, _| Ok(Value::Bool(false)))
        .method("getStereo3DAvailable", |_, _| Ok(Value::Bool(false)))
        .method("setStereo3DMode", |_, _| Ok(Value::Null))
        .method("getStereo3DMode", |_, _| Ok(Value::Int(0)))
        .method("getStereo3DDisplaySize", |_, _| Ok(Value::Float(0.0)))
        .method("setDrawLatency", |_, _| Ok(Value::Null))
        .method("getDrawLatency", |_, _| Ok(Value::Int(0)))
        .method("getConsoleRegion", |_, _| Ok(Value::Int(1))) // USA
        .method("mountArchive", {
            let vf = v();
            let sc = s();
            move |vm, args| {
                // `System.mountArchive(mount_path, info_path, body_path, priority?)`
                let mount_path = args.str(vm, 0)?.to_owned();
                let info_path = args.str(vm, 1)?.to_owned();
                let body_path = args.str(vm, 2)?.to_owned();
                let priority = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
                match vf
                    .borrow_mut()
                    .mount_archive(&mount_path, &info_path, &body_path, priority)
                {
                    Ok(entries) => {
                        tracing::info!(
                            "mounted archive '{mount_path}' <- '{info_path}' ({entries} entries)"
                        );
                        sc.borrow_mut().events.push(HostEvent::ArchiveMounted {
                            mount_path,
                            info_path,
                            entries,
                        });
                        Ok(Value::Bool(true))
                    }
                    Err(e) => {
                        tracing::warn!("mountArchive('{mount_path}', '{info_path}') failed: {e}");
                        Ok(Value::Bool(false))
                    }
                }
            }
        })
        .method("unmountArchive", {
            let vf = v();
            move |vm, args| {
                let mount_path = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                let removed = vf.borrow_mut().unmount_archive(mount_path);
                Ok(Value::Bool(removed > 0))
            }
        })
        .method("isExistentFile", {
            let vf = v();
            move |vm, args| {
                let path = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                Ok(Value::Bool(vf.borrow().exists(path)))
            }
        })
        .method("isExistentFileRaw", {
            let vf = v();
            move |vm, args| {
                let path = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                Ok(Value::Bool(vf.borrow().exists_raw(path)))
            }
        })
        .method("setPSBTexAutoExtract", |_, _| Ok(Value::Null))
        .method("getPSBTexAutoExtract", |_, _| Ok(Value::Bool(false)))
        // Verified at `sgre_steam.exe` `0x140284fe0`: returns `{sec, min, hour, mday, mon, year, wday, yday}`.
        .method("getLocalDateTime", |_, _| {
            let tbl = Table::new_ref();
            {
                let mut t = tbl.borrow_mut();
                t.insert_str("sec", Value::Int(0));
                t.insert_str("min", Value::Int(0));
                t.insert_str("hour", Value::Int(12));
                t.insert_str("mday", Value::Int(1));
                t.insert_str("mon", Value::Int(1));
                t.insert_str("year", Value::Int(2026));
                t.insert_str("wday", Value::Int(4));
                t.insert_str("yday", Value::Int(0));
            }
            Ok(Value::Table(tbl))
        })
        .method("getSystemSecond", {
            let sc = s();
            move |_, _| Ok(Value::Int((sc.borrow().frame / 60) as i32))
        })
        .method("getSystemMilliSecond", {
            let sc = s();
            move |_, _| Ok(Value::Int((sc.borrow().frame * 16) as i32))
        })
        .method("setMaskMode", {
            let sc = s();
            move |vm, args| {
                sc.borrow_mut().mask_mode =
                    args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                Ok(Value::Null)
            }
        })
        .method("getMaskMode", {
            let sc = s();
            move |_, _| Ok(Value::Int(sc.borrow().mask_mode))
        })
        .method("getDpi", |_, _| Ok(Value::Float(96.0)))
        .method("getUuid", |_, _| Ok(Value::string("sgre-rs-headless")))
        .method("getCountWake", |_, _| Ok(Value::Int(0)))
        .method("getAvailMemoryKB", |_, _| Ok(Value::Int(2_097_152)))
        .method("getUsedMemoryKB", |_, _| Ok(Value::Int(65_536)))
        .method("getTotalMemoryKB", |_, _| Ok(Value::Int(4_194_304)))
        .method("getPhysicalMemoryKB", |_, _| Ok(Value::Int(4_194_304)))
        .method("setResourceCacheLimitSize", {
            let vf = v();
            move |vm, args| {
                if let Some(bytes) = args.get(vm, 0).and_then(Value::to_numeric_i32) {
                    vf.borrow_mut().set_cache_limit(bytes.max(0) as usize);
                }
                Ok(Value::Null)
            }
        })
        .method("getResourceCacheLimitSize", {
            let vf = v();
            move |_, _| Ok(Value::Int(vf.borrow().cache_limit() as i32))
        })
        .method("getResourceState", |_, _| Ok(Value::Int(0)))
        .method("prefetchResource", |_, _| Ok(Value::Bool(true)))
        .method("clearResourceCache", {
            let vf = v();
            move |_, _| {
                vf.borrow_mut().clear_cache();
                Ok(Value::Null)
            }
        })
        .method("getResourceLoadingEntryList", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("getResourceActiveEntryList", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("getResourceCacheEntryList", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("exit", {
            let sc = s();
            move |_, _| {
                let mut sg = sc.borrow_mut();
                sg.exit_requested = true;
                sg.events.push(HostEvent::ExitRequested);
                Ok(Value::Null)
            }
        })
        .method("terminate", {
            let sc = s();
            move |_, _| {
                let mut sg = sc.borrow_mut();
                sg.exit_requested = true;
                sg.events.push(HostEvent::ExitRequested);
                Ok(Value::Null)
            }
        })
        .method("setTimerAlertByTime", |_, _| Ok(Value::Null))
        .method("setTimerAlertBySecond", |_, _| Ok(Value::Null))
        .method("clearTimerAlert", |_, _| Ok(Value::Null))
        .method("clearTimerAlertFired", |_, _| Ok(Value::Null))
        .method("getTimerAlertFired", |_, _| Ok(Value::Bool(false)))
        .method("getTimerAlertLastFired", |_, _| Ok(Value::Null))
        .method("execApp", |_, _| Ok(Value::Bool(false)))
        .method("openBrowser", |_, _| Ok(Value::Bool(false)))
        .method("isSupportLocale", |_, _| Ok(Value::Bool(true)))
        .method("getCountryString", {
            let sc = s();
            move |_, _| Ok(Value::String(SqString::new(&sc.borrow().country)))
        })
        .method("getCountryInt", |_, _| Ok(Value::Int(1)))
        .method("getLanguageString", {
            let sc = s();
            move |_, _| Ok(Value::String(SqString::new(&sc.borrow().language)))
        })
        .method("getLanguageInt", {
            let sc = s();
            move |_, _| {
                let code = match sc.borrow().language.as_str() {
                    "ja" | "jp" | "japanese" => 0,
                    "en" | "english" => 1,
                    "zh-Hans" | "schinese" => 2,
                    "zh-Hant" | "tchinese" => 3,
                    "fr" | "french" => 4,
                    _ => 1,
                };
                Ok(Value::Int(code))
            }
        })
        .method("getTimeZoneString", |_, _| Ok(Value::string("UTC")))
        .method("getTimeZoneMinute", |_, _| Ok(Value::Int(0)))
        .method("isBackground", |_, _| Ok(Value::Bool(false)))
        .build();

    vm.register_class("System", system_cls);
}

/// Registers `Resource` (`0x14024c820`): loads PSB objects, Binary blobs, or raw files via VFS.
fn register_resource_class(vm: &mut Vm, vfs: Rc<RefCell<Vfs>>, psb_classes: PsbClasses) {
    struct ResourceStore {
        entries: std::collections::HashMap<String, Value>,
    }

    let load_impl = |vfs: &Rc<RefCell<Vfs>>,
                     psb_c: &PsbClasses,
                     inst_val: &Value,
                     path: &str,
                     as_binary: bool|
     -> Value {
        let Ok(bytes) = vfs.borrow_mut().read_file(path) else {
            tracing::debug!("Resource load miss: '{path}'");
            return Value::Null;
        };
        let loaded = if as_binary || !bytes.starts_with(b"PSB\0") {
            psb_c.wrap_binary(bytes)
        } else if PsbRef::parse(&bytes).is_ok() {
            psb_c.wrap_psb_object(bytes, path.to_owned())
        } else {
            psb_c.wrap_binary(bytes)
        };
        if let Some(inst) = inst_val.as_instance() {
            if let Some(store) = inst.borrow_mut().userdata_mut::<ResourceStore>() {
                store.entries.insert(path.to_owned(), loaded.clone());
            }
        }
        loaded
    };

    let v1 = Rc::clone(&vfs);
    let p1 = psb_classes.clone();
    let v2 = Rc::clone(&vfs);
    let p2 = psb_classes.clone();
    let v3 = Rc::clone(&vfs);
    let p3 = psb_classes.clone();
    let v4 = Rc::clone(&vfs);
    let p4 = psb_classes.clone();
    let v5 = Rc::clone(&vfs);
    let p5 = psb_classes.clone();
    let v6 = Rc::clone(&vfs);
    let p6 = psb_classes.clone();
    let v7 = Rc::clone(&vfs);
    let p7 = psb_classes.clone();
    let v8 = Rc::clone(&vfs);
    let p8 = psb_classes.clone();
    let v9 = Rc::clone(&vfs);
    let p9 = psb_classes;

    let res_cls = NativeClassBuilder::new()
        .userdata(|| ResourceStore {
            entries: std::collections::HashMap::new(),
        })
        .method("constructor", |_, _| Ok(Value::Null))
        .method("prefetch", move |vm, args| {
            let path = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let this = args.this(vm).clone();
            let loaded = load_impl(&v1, &p1, &this, &path, false);
            Ok(Value::Bool(!matches!(loaded, Value::Null)))
        })
        .method("prefetchBinary", move |vm, args| {
            let path = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let this = args.this(vm).clone();
            let loaded = load_impl(&v2, &p2, &this, &path, true);
            Ok(Value::Bool(!matches!(loaded, Value::Null)))
        })
        .method("prefetchRaw", move |vm, args| {
            let path = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let this = args.this(vm).clone();
            let loaded = load_impl(&v3, &p3, &this, &path, false);
            Ok(Value::Bool(!matches!(loaded, Value::Null)))
        })
        .method("prefetchRawBinary", move |vm, args| {
            let path = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let this = args.this(vm).clone();
            let loaded = load_impl(&v4, &p4, &this, &path, true);
            Ok(Value::Bool(!matches!(loaded, Value::Null)))
        })
        .method("load", move |vm, args| {
            let path = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let this = args.this(vm).clone();
            Ok(load_impl(&v5, &p5, &this, &path, false))
        })
        .method("loadBinary", move |vm, args| {
            let path = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let this = args.this(vm).clone();
            Ok(load_impl(&v6, &p6, &this, &path, true))
        })
        .method("loadRaw", move |vm, args| {
            let path = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let this = args.this(vm).clone();
            Ok(load_impl(&v7, &p7, &this, &path, false))
        })
        .method("loadRawBinary", move |vm, args| {
            let path = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let this = args.this(vm).clone();
            Ok(load_impl(&v8, &p8, &this, &path, true))
        })
        .method("unload", |vm, args| {
            let path = args.get(vm, 0).and_then(Value::as_str).map(str::to_owned);
            if let Some(inst) = args.this(vm).as_instance() {
                if let Some(store) = inst.borrow_mut().userdata_mut::<ResourceStore>() {
                    if let Some(p) = path {
                        store.entries.remove(&p);
                    } else {
                        store.entries.clear();
                    }
                }
            }
            Ok(Value::Null)
        })
        .method("getWaiting", |_, _| Ok(Value::Bool(false)))
        .method("getLoading", |_, _| Ok(Value::Bool(false)))
        .method("find", move |vm, args| {
            let path = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let this = args.this(vm).clone();
            if let Some(inst) = this.as_instance() {
                if let Some(found) = inst
                    .borrow()
                    .userdata_ref::<ResourceStore>()
                    .and_then(|s| s.entries.get(&path).cloned())
                {
                    return Ok(found);
                }
            }
            Ok(load_impl(&v9, &p9, &this, &path, false))
        })
        .method("exec", |_, _| Ok(Value::Null))
        .build();

    vm.register_class("Resource", res_cls);
}

/// Registers `FileInfo` (`0x14029a6d0`) and `ROOT_DIR_ID`.
fn register_file_info_class(vm: &mut Vm, vfs: Rc<RefCell<Vfs>>) {
    let dir_id = Table::new_ref();
    {
        let mut t = dir_id.borrow_mut();
        t.insert_str("ALL", Value::Int(0));
        t.insert_str("INTERNAL_DATA", Value::Int(1));
        t.insert_str("EXTERNAL_DATA", Value::Int(2));
        t.insert_str("WEB_DATA", Value::Int(3));
    }
    vm.const_table()
        .borrow_mut()
        .insert_str("ROOT_DIR_ID", Value::Table(Rc::clone(&dir_id)));
    vm.set_global("ROOT_DIR_ID", Value::Table(dir_id));

    #[derive(Default, Clone)]
    struct FileInfoState {
        folder: bool,
        name: String,
        path: String,
        exist: bool,
        size: i32,
        last_modified: i32,
        md5: String,
    }

    let cls_slot: Rc<RefCell<Option<m2_squirrel::ClassRef>>> = Rc::new(RefCell::new(None));
    let cls_list = Rc::clone(&cls_slot);
    let v_stat = Rc::clone(&vfs);
    let v_list = Rc::clone(&vfs);

    let fi_cls = NativeClassBuilder::new()
        .userdata(FileInfoState::default)
        .method("constructor", |vm, args| {
            if let Some(p) = args.get(vm, 0).and_then(Value::as_str).map(str::to_owned) {
                if let Some(i) = args.this(vm).as_instance() {
                    if let Some(st) = i.borrow_mut().userdata_mut::<FileInfoState>() {
                        st.name = p.rsplit('/').next().unwrap_or(&p).to_owned();
                        st.path = p;
                    }
                }
            }
            Ok(Value::Null)
        })
        .method("setFolder", |vm, args| {
            let b = args.bool(vm, 0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(s) = i.borrow_mut().userdata_mut::<FileInfoState>() {
                    s.folder = b;
                }
            }
            Ok(Value::Null)
        })
        .method("getFolder", |vm, args| {
            Ok(Value::Bool(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<FileInfoState>().map(|s| s.folder))
                    .unwrap_or(false),
            ))
        })
        .method("setName", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(s) = i.borrow_mut().userdata_mut::<FileInfoState>() {
                    s.name = v;
                }
            }
            Ok(Value::Null)
        })
        .method("getName", |vm, args| {
            Ok(Value::String(SqString::from_string(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<FileInfoState>()
                            .map(|s| s.name.clone())
                    })
                    .unwrap_or_default(),
            )))
        })
        .method("setPath", |vm, args| {
            let v = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(s) = i.borrow_mut().userdata_mut::<FileInfoState>() {
                    s.path = v;
                }
            }
            Ok(Value::Null)
        })
        .method("getPath", |vm, args| {
            Ok(Value::String(SqString::from_string(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<FileInfoState>()
                            .map(|s| s.path.clone())
                    })
                    .unwrap_or_default(),
            )))
        })
        .method("setExist", |vm, args| {
            let b = args.bool(vm, 0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(s) = i.borrow_mut().userdata_mut::<FileInfoState>() {
                    s.exist = b;
                }
            }
            Ok(Value::Null)
        })
        .method("getExist", |vm, args| {
            Ok(Value::Bool(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<FileInfoState>().map(|s| s.exist))
                    .unwrap_or(false),
            ))
        })
        .method("setSize", |vm, args| {
            let v = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(s) = i.borrow_mut().userdata_mut::<FileInfoState>() {
                    s.size = v;
                }
            }
            Ok(Value::Null)
        })
        .method("getSize", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| i.borrow().userdata_ref::<FileInfoState>().map(|s| s.size))
                    .unwrap_or(0),
            ))
        })
        .method("setLastModified", |vm, args| {
            let v = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(s) = i.borrow_mut().userdata_mut::<FileInfoState>() {
                    s.last_modified = v;
                }
            }
            Ok(Value::Null)
        })
        .method("getLastModified", |vm, args| {
            Ok(Value::Int(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<FileInfoState>()
                            .map(|s| s.last_modified)
                    })
                    .unwrap_or(0),
            ))
        })
        .method("getMD5", |vm, args| {
            Ok(Value::String(SqString::from_string(
                args.this(vm)
                    .as_instance()
                    .and_then(|i| {
                        i.borrow()
                            .userdata_ref::<FileInfoState>()
                            .map(|s| s.md5.clone())
                    })
                    .unwrap_or_default(),
            )))
        })
        .method("fetchStat", move |vm, args| {
            if let Some(i) = args.this(vm).as_instance() {
                let mut g = i.borrow_mut();
                if let Some(s) = g.userdata_mut::<FileInfoState>() {
                    let vf = v_stat.borrow();
                    s.exist = vf.exists(&s.path);
                    s.size = vf.file_size(&s.path).unwrap_or(0) as i32;
                }
            }
            Ok(Value::Bool(true))
        })
        .method("getFileList", move |vm, args| {
            let prefix = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
            let entries = v_list.borrow().list_entries(prefix);
            let arr: Vec<Value> = if let Some(cls) = cls_list.borrow().as_ref() {
                entries
                    .into_iter()
                    .map(|p| {
                        let inst = SqClass::create_instance(cls);
                        let name = p.rsplit('/').next().unwrap_or(&p).to_owned();
                        inst.borrow_mut().set_userdata(FileInfoState {
                            folder: false,
                            name,
                            path: p,
                            exist: true,
                            size: 0,
                            last_modified: 0,
                            md5: String::new(),
                        });
                        Value::Instance(inst)
                    })
                    .collect()
            } else {
                Vec::new()
            };
            Ok(Value::Array(Rc::new(RefCell::new(arr))))
        })
        .method("calcMD5", |_, _| Ok(Value::string("")))
        .method("deleteFile", |_, _| Ok(Value::Bool(false)))
        .build();

    *cls_slot.borrow_mut() = Some(Rc::clone(&fi_cls));
    vm.register_class("FileInfo", fi_cls);
}

/// Registers `SysInfo` (`0x14029d400`).
fn register_sysinfo_class(vm: &mut Vm) {
    let cls = NativeClassBuilder::new()
        // Verified at `sgre_steam.exe` `0x140b06dd0` (`M_SPEC = win`): loads `spec_win.nut` /
        // `rsc_spec_win.nut` so `movieExt` and `movieExtDec` resolve to `.webm`.
        .method("getSpec", |_, _| Ok(Value::string("win")))
        .method("getVersion1", |_, _| Ok(Value::Int(1)))
        .method("getVersion2", |_, _| Ok(Value::Int(0)))
        .method("getVersion3", |_, _| Ok(Value::Int(0)))
        .method("getVersion4", |_, _| Ok(Value::Int(0)))
        .method("getMacType1", |_, _| Ok(Value::Int(0)))
        .method("getMacType2", |_, _| Ok(Value::Int(0)))
        .method("getMacType3", |_, _| Ok(Value::Int(0)))
        .method("getMacType4", |_, _| Ok(Value::Int(0)))
        .method("getSystemEnv", |_, _| Ok(Value::string("")))
        .method("getSystemEnvAll", |_, _| Ok(Value::Table(Table::new_ref())))
        .method("getGraphicEnv", |_, _| Ok(Value::string("")))
        .method("getGraphicEnvAll", |_, _| {
            Ok(Value::Table(Table::new_ref()))
        })
        .build();
    vm.register_class("SysInfo", cls);
}

/// Registers math/geometry/utility classes (`Random`, `Region`, `BitFlag`, `PitchRoll`,
/// `AffineMatrix`, `AffineLayer`, `HitCheckManager`).
fn register_utility_classes(vm: &mut Vm) {
    // `Random` (`0x140060410`)
    struct Lcg(u32);
    let random_cls = NativeClassBuilder::new()
        .userdata(|| Lcg(1))
        .method("constructor", |vm, args| {
            let seed = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(1) as u32;
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(r) = i.borrow_mut().userdata_mut::<Lcg>() {
                    r.0 = seed;
                }
            }
            Ok(Value::Null)
        })
        .method("random", |vm, args| {
            let next = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow_mut().userdata_mut::<Lcg>().map(|r| {
                        r.0 = r.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (r.0 >> 8) as f32 / ((1u32 << 24) as f32)
                    })
                })
                .unwrap_or(0.0);
            Ok(Value::Float(next))
        })
        .method("intrandom", |vm, args| {
            let max = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(0x7FFF);
            let next = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow_mut().userdata_mut::<Lcg>().map(|r| {
                        r.0 = r.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        let raw = (r.0 >> 1) as i32;
                        if max > 0 { raw % max } else { raw }
                    })
                })
                .unwrap_or(0);
            Ok(Value::Int(next))
        })
        .build();

    // `BitFlag` (`0x14004c570`)
    let bitflag_cls = NativeClassBuilder::new()
        .userdata(Vec::<bool>::new)
        .method("constructor", |vm, args| {
            let sz = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(0)
                .max(0) as usize;
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(v) = i.borrow_mut().userdata_mut::<Vec<bool>>() {
                    v.resize(sz, false);
                }
            }
            Ok(Value::Null)
        })
        .method("set", |vm, args| {
            let idx = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(0)
                .max(0) as usize;
            let val = if args.len() >= 2 {
                args.bool(vm, 1)
            } else {
                true
            };
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(v) = i.borrow_mut().userdata_mut::<Vec<bool>>() {
                    if idx >= v.len() {
                        v.resize(idx + 1, false);
                    }
                    v[idx] = val;
                }
            }
            Ok(Value::Null)
        })
        .method("get", |vm, args| {
            let idx = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(-1);
            let val = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<Vec<bool>>()
                        .and_then(|v| v.get(idx as usize).copied())
                })
                .unwrap_or(false);
            Ok(Value::Bool(val))
        })
        .method("find", |vm, args| {
            let target = if args.is_empty() {
                true
            } else {
                args.bool(vm, 0)
            };
            let pos = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<Vec<bool>>()
                        .and_then(|v| v.iter().position(|&b| b == target).map(|p| p as i32))
                })
                .unwrap_or(-1);
            Ok(Value::Int(pos))
        })
        .build();

    // `Region` (`0x14004ced0`)
    let region_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("set", |_, _| Ok(Value::Null))
        .method("include", |_, _| Ok(Value::Null))
        .method("exclude", |_, _| Ok(Value::Null))
        .method("offset", |_, _| Ok(Value::Null))
        .method("getCount", |_, _| Ok(Value::Int(0)))
        .method("getRect", |_, _| Ok(Value::Null))
        .build();

    // `PitchRoll` (`0x14004c9e0`)
    let pr_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("reset", |_, _| Ok(Value::Null))
        .method("update", |_, _| Ok(Value::Null))
        .method("getRoll", |_, _| Ok(Value::Float(0.0)))
        .method("getPitch", |_, _| Ok(Value::Float(0.0)))
        .build();

    // `AffineMatrix` (`0x140056030`)
    #[derive(Clone, Copy)]
    struct Mat2D([f32; 6]); // [a, b, c, d, tx, ty]
    impl Default for Mat2D {
        fn default() -> Self {
            Self([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        }
    }
    let affine_mat_cls = NativeClassBuilder::new()
        .userdata(Mat2D::default)
        .method("constructor", |_, _| Ok(Value::Null))
        .method("isIdentity", |vm, args| {
            let id = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<Mat2D>()
                        .map(|m| m.0 == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
                })
                .unwrap_or(true);
            Ok(Value::Bool(id))
        })
        .method("copy", |_, _| Ok(Value::Null))
        .method("reset", |vm, args| {
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(m) = i.borrow_mut().userdata_mut::<Mat2D>() {
                    *m = Mat2D::default();
                }
            }
            Ok(Value::Null)
        })
        .method("initPerspective", |_, _| Ok(Value::Null))
        .method("translate", |vm, args| {
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let y = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(m) = i.borrow_mut().userdata_mut::<Mat2D>() {
                    m.0[4] += x;
                    m.0[5] += y;
                }
            }
            Ok(Value::Null)
        })
        .method("translateInteger", |_, _| Ok(Value::Null))
        .method("flipx", |_, _| Ok(Value::Null))
        .method("flipy", |_, _| Ok(Value::Null))
        .method("rotate", |_, _| Ok(Value::Null))
        .method("scale", |vm, args| {
            let sx = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(1.0);
            let sy = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(sx);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(m) = i.borrow_mut().userdata_mut::<Mat2D>() {
                    m.0[0] *= sx;
                    m.0[3] *= sy;
                }
            }
            Ok(Value::Null)
        })
        .method("slant", |_, _| Ok(Value::Null))
        .method("multiply", |_, _| Ok(Value::Null))
        .method("transformX", |vm, args| {
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let y = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let res = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<Mat2D>()
                        .map(|m| m.0[0] * x + m.0[2] * y + m.0[4])
                })
                .unwrap_or(x);
            Ok(Value::Float(res))
        })
        .method("transformY", |vm, args| {
            let x = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let y = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let res = args
                .this(vm)
                .as_instance()
                .and_then(|i| {
                    i.borrow()
                        .userdata_ref::<Mat2D>()
                        .map(|m| m.0[1] * x + m.0[3] * y + m.0[5])
                })
                .unwrap_or(y);
            Ok(Value::Float(res))
        })
        .method("transformAreaX", |vm, args| {
            Ok(Value::Float(
                args.get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0),
            ))
        })
        .method("transformAreaY", |vm, args| {
            Ok(Value::Float(
                args.get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0),
            ))
        })
        .method("print", |_, _| Ok(Value::Null))
        .build();

    // `HitCheckManager` (`0x140072c30`, `updateObjectBounds` @ `0x140073310`, `findObjectsInRange` @ `0x140072680`)
    #[derive(Default)]
    struct HitCheckState {
        // Maps registered integer object ID to `[left, top, right, bottom]` world bounds.
        bounds: std::collections::BTreeMap<i32, [f32; 4]>,
    }

    fn extract_rect_table(val: Option<&Value>) -> Option<[f32; 4]> {
        let tbl = val?.as_table()?.borrow();
        let left = tbl
            .raw_get_str("left")
            .as_ref()
            .and_then(Value::to_numeric_f32)
            .unwrap_or(0.0);
        let top = tbl
            .raw_get_str("top")
            .as_ref()
            .and_then(Value::to_numeric_f32)
            .unwrap_or(0.0);
        let right = tbl
            .raw_get_str("right")
            .as_ref()
            .and_then(Value::to_numeric_f32)
            .unwrap_or_else(|| {
                left + tbl
                    .raw_get_str("width")
                    .as_ref()
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0)
            });
        let bottom = tbl
            .raw_get_str("bottom")
            .as_ref()
            .and_then(Value::to_numeric_f32)
            .unwrap_or_else(|| {
                top + tbl
                    .raw_get_str("height")
                    .as_ref()
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0)
            });
        Some([left, top, right, bottom])
    }

    let hit_cls = NativeClassBuilder::new()
        .userdata(HitCheckState::default)
        .method("constructor", |_, _| Ok(Value::Null))
        .method("registerObject", |vm, args| {
            let id = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            let rect = extract_rect_table(args.get(vm, 1)).unwrap_or([0.0; 4]);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(st) = i.borrow_mut().userdata_mut::<HitCheckState>() {
                    st.bounds.insert(id, rect);
                }
            }
            Ok(Value::Null)
        })
        .method("unregisterObject", |vm, args| {
            let id = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            if let Some(i) = args.this(vm).as_instance() {
                if let Some(st) = i.borrow_mut().userdata_mut::<HitCheckState>() {
                    st.bounds.remove(&id);
                }
            }
            Ok(Value::Null)
        })
        .method("updateObjectBounds", |vm, args| {
            let id = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            if let Some(rect) = extract_rect_table(args.get(vm, 1)) {
                if let Some(i) = args.this(vm).as_instance() {
                    if let Some(st) = i.borrow_mut().userdata_mut::<HitCheckState>() {
                        st.bounds.insert(id, rect);
                    }
                }
            }
            Ok(Value::Null)
        })
        .method("findObjectsInRange", |vm, args| {
            let mut hits = Vec::new();
            if let Some(q) = extract_rect_table(args.get(vm, 0)) {
                if let Some(i) = args.this(vm).as_instance() {
                    if let Some(st) = i.borrow().userdata_ref::<HitCheckState>() {
                        for (&id, b) in &st.bounds {
                            if b[0] <= q[2] && b[2] >= q[0] && b[1] <= q[3] && b[3] >= q[1] {
                                hits.push(Value::Int(id));
                            }
                        }
                    }
                }
            }
            Ok(Value::Array(Rc::new(RefCell::new(hits))))
        })
        .build();

    vm.register_class("Random", random_cls);
    vm.register_class("BitFlag", bitflag_cls);
    vm.register_class("Region", region_cls);
    vm.register_class("PitchRoll", pr_cls);
    vm.register_class("AffineMatrix", affine_mat_cls);
    vm.register_class("HitCheckManager", hit_cls);
}

fn parse_csv_to_sq(src: &str) -> Value {
    let mut rows = Vec::new();
    for line in src.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let cols: Vec<Value> = line.split(',').map(|c| Value::string(c.trim())).collect();
        rows.push(Value::Array(Rc::new(RefCell::new(cols))));
    }
    Value::Array(Rc::new(RefCell::new(rows)))
}

fn parse_json_to_sq(src: &str) -> Value {
    let bytes = src.as_bytes();
    let mut pos = 0usize;
    parse_json_val(bytes, &mut pos).unwrap_or(Value::Null)
}

fn parse_json_val(b: &[u8], pos: &mut usize) -> Option<Value> {
    while *pos < b.len() && b[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    let ch = *b.get(*pos)?;
    match ch {
        b'"' => parse_json_str(b, pos).map(|s| Value::String(SqString::from_string(s))),
        b'[' => {
            *pos += 1;
            let mut arr = Vec::new();
            loop {
                while *pos < b.len() && b[*pos].is_ascii_whitespace() {
                    *pos += 1;
                }
                if b.get(*pos) == Some(&b']') {
                    *pos += 1;
                    break;
                }
                arr.push(parse_json_val(b, pos)?);
                while *pos < b.len() && b[*pos].is_ascii_whitespace() {
                    *pos += 1;
                }
                if b.get(*pos) == Some(&b',') {
                    *pos += 1;
                } else {
                    if b.get(*pos) == Some(&b']') {
                        *pos += 1;
                    }
                    break;
                }
            }
            Some(Value::Array(Rc::new(RefCell::new(arr))))
        }
        b'{' => {
            *pos += 1;
            let tbl = Table::new_ref();
            loop {
                while *pos < b.len() && b[*pos].is_ascii_whitespace() {
                    *pos += 1;
                }
                if b.get(*pos) == Some(&b'}') {
                    *pos += 1;
                    break;
                }
                let key = parse_json_str(b, pos)?;
                while *pos < b.len() && b[*pos].is_ascii_whitespace() {
                    *pos += 1;
                }
                if b.get(*pos) != Some(&b':') {
                    return None;
                }
                *pos += 1;
                let val = parse_json_val(b, pos)?;
                tbl.borrow_mut().insert_str(&key, val);
                while *pos < b.len() && b[*pos].is_ascii_whitespace() {
                    *pos += 1;
                }
                if b.get(*pos) == Some(&b',') {
                    *pos += 1;
                } else {
                    if b.get(*pos) == Some(&b'}') {
                        *pos += 1;
                    }
                    break;
                }
            }
            Some(Value::Table(tbl))
        }
        b't' if b[*pos..].starts_with(b"true") => {
            *pos += 4;
            Some(Value::Bool(true))
        }
        b'f' if b[*pos..].starts_with(b"false") => {
            *pos += 5;
            Some(Value::Bool(false))
        }
        b'n' if b[*pos..].starts_with(b"null") => {
            *pos += 4;
            Some(Value::Null)
        }
        b'-' | b'0'..=b'9' => {
            let start = *pos;
            while *pos < b.len()
                && (b[*pos].is_ascii_digit() || matches!(b[*pos], b'-' | b'+' | b'.' | b'e' | b'E'))
            {
                *pos += 1;
            }
            let s = std::str::from_utf8(&b[start..*pos]).ok()?;
            if let Ok(i) = s.parse::<i32>() {
                Some(Value::Int(i))
            } else if let Ok(f) = s.parse::<f32>() {
                Some(Value::Float(f))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn parse_json_str(b: &[u8], pos: &mut usize) -> Option<String> {
    if b.get(*pos) != Some(&b'"') {
        return None;
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < b.len() {
        let ch = b[*pos];
        if ch == b'"' {
            *pos += 1;
            return Some(out);
        }
        if ch == b'\\' && *pos + 1 < b.len() {
            *pos += 1;
            match b[*pos] {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                other => out.push(other as char),
            }
            *pos += 1;
        } else {
            let rest = std::str::from_utf8(&b[*pos..]).ok()?;
            let c = rest.chars().next()?;
            out.push(c);
            *pos += c.len_utf8();
        }
    }
    None
}

/// Keeps `VmError` imported for consistent signatures across native modules.
#[allow(dead_code)]
fn _keep_vm_error(_: VmError) {}
