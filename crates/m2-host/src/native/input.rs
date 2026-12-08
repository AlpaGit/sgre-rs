//! M2LIB `InputHub` (`0x140242c00`) and `Input` (`0x140240be0`) native classes, plus
//! verified `KEY` and `ControllerType` constant tables.

use std::cell::RefCell;
use std::rc::Rc;

use m2_squirrel::{ClassRef, NativeClassBuilder, SqClass, Table, Value, Vm};

use crate::scene::{SceneGraph, key};

/// Registers `InputHub`, `Input`, `KEY`, and `ControllerType` into `vm`.
pub fn register_input_classes(vm: &mut Vm, scene: Rc<RefCell<SceneGraph>>) {
    // 1. `KEY` constant table (`0x140240be0`).
    let key_tbl = Table::with_capacity_ref(32);
    {
        let mut kt = key_tbl.borrow_mut();
        kt.insert_str("UP", Value::Int(key::UP as i32));
        kt.insert_str("DOWN", Value::Int(key::DOWN as i32));
        kt.insert_str("LEFT", Value::Int(key::LEFT as i32));
        kt.insert_str("RIGHT", Value::Int(key::RIGHT as i32));
        kt.insert_str("A", Value::Int(key::A as i32));
        kt.insert_str("B", Value::Int(key::B as i32));
        kt.insert_str("C", Value::Int(key::C as i32));
        kt.insert_str("R", Value::Int(key::R as i32));
        kt.insert_str("L", Value::Int(key::L as i32));
        kt.insert_str("R2", Value::Int(key::R2 as i32));
        kt.insert_str("L2", Value::Int(key::L2 as i32));
        kt.insert_str("R3", Value::Int(key::R3 as i32));
        kt.insert_str("L3", Value::Int(key::L3 as i32));
        kt.insert_str("X", Value::Int(key::X as i32));
        kt.insert_str("Y", Value::Int(key::Y as i32));
        kt.insert_str("Z", Value::Int(key::Z as i32));
        kt.insert_str("SELECT", Value::Int(key::SELECT as i32));
        kt.insert_str("START", Value::Int(key::START as i32));
        kt.insert_str("BACK", Value::Int(key::BACK as i32));
        kt.insert_str("TOUCH", Value::Int(key::TOUCH as i32));
        kt.insert_str("HOME", Value::Int(key::HOME as i32));
        kt.insert_str("R_UP", Value::Int(key::R_UP as i32));
        kt.insert_str("R_DOWN", Value::Int(key::R_DOWN as i32));
        kt.insert_str("R_LEFT", Value::Int(key::R_LEFT as i32));
        kt.insert_str("R_RIGHT", Value::Int(key::R_RIGHT as i32));
        kt.insert_str("DIRECTION", Value::Int(key::DIRECTION as i32));
        kt.insert_str("R_DIRECTION", Value::Int(key::R_DIRECTION as i32));
        kt.insert_str("BUTTON", Value::Int(key::BUTTON as i32));
        kt.insert_str("ALL", Value::Int(key::ALL as i32));
    }
    vm.const_table()
        .borrow_mut()
        .insert_str("KEY", Value::Table(Rc::clone(&key_tbl)));
    vm.set_global("KEY", Value::Table(key_tbl));

    // 2. `ControllerType` constant table (`0x140240be0`).
    let ctrl_tbl = Table::with_capacity_ref(8);
    {
        let mut ct = ctrl_tbl.borrow_mut();
        ct.insert_str("XBOX", Value::Int(0));
        ct.insert_str("STEAM", Value::Int(1));
        ct.insert_str("PS4", Value::Int(2));
        ct.insert_str("PS5", Value::Int(3));
        ct.insert_str("SWITCH", Value::Int(4));
        ct.insert_str("GENERIC", Value::Int(5));
        ct.insert_str("UNKNOWN", Value::Int(6));
    }
    vm.const_table()
        .borrow_mut()
        .insert_str("ControllerType", Value::Table(Rc::clone(&ctrl_tbl)));
    vm.set_global("ControllerType", Value::Table(ctrl_tbl));

    // 3. `Input` class (`0x140240be0`).
    let input_cls = build_input_class(Rc::clone(&scene));
    vm.register_class("Input", Rc::clone(&input_cls));

    // 4. `InputHub` class (`0x140242c00`).
    let s1 = Rc::clone(&scene);
    let s2 = Rc::clone(&scene);
    let s3 = Rc::clone(&scene);
    let s4 = Rc::clone(&scene);
    let s5 = Rc::clone(&scene);
    let s6 = Rc::clone(&scene);
    let s7 = Rc::clone(&scene);
    let s8 = Rc::clone(&scene);
    let input_inst_slot: Rc<RefCell<Option<Value>>> = Rc::new(RefCell::new(None));
    let hub_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("getInputNum", |_, _| Ok(Value::Int(1)))
        .method("inputAt", move |vm, args| {
            let idx = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
            if idx != 0 {
                return Ok(Value::Null);
            }
            let mut slot = input_inst_slot.borrow_mut();
            if slot.is_none() {
                *slot = Some(Value::Instance(SqClass::create_instance(&input_cls)));
            }
            Ok(slot.clone().unwrap_or(Value::Null))
        })
        .method("setTransferAnalogToDigital", move |vm, args| {
            s1.borrow_mut().input.transfer_analog_to_digital = args.bool(vm, 0);
            Ok(Value::Null)
        })
        .method("getTransferAnalogToDigital", move |_, _| {
            Ok(Value::Bool(s2.borrow().input.transfer_analog_to_digital))
        })
        .method("setTransferRightAnalogToDigital", move |vm, args| {
            s3.borrow_mut().input.transfer_right_analog_to_digital = args.bool(vm, 0);
            Ok(Value::Null)
        })
        .method("getTransferRightAnalogToDigital", move |_, _| {
            Ok(Value::Bool(
                s4.borrow().input.transfer_right_analog_to_digital,
            ))
        })
        .method("setAnalogPressSensitivity", move |vm, args| {
            s5.borrow_mut().input.analog_press_sensitivity = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.5);
            Ok(Value::Null)
        })
        .method("getAnalogPressSensitivity", move |_, _| {
            Ok(Value::Float(s6.borrow().input.analog_press_sensitivity))
        })
        .method("setAnalogToDigitalDeadZone", move |vm, args| {
            s7.borrow_mut().input.analog_dead_zone = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.2);
            Ok(Value::Null)
        })
        .method("getAnalogToDigitalDeadZone", move |_, _| {
            Ok(Value::Float(s8.borrow().input.analog_dead_zone))
        })
        .method("enableFrontTouchPad", |_, _| Ok(Value::Null))
        .method("ClearKeyConv", |_, _| Ok(Value::Null))
        .method("DefaultKeyConv", |_, _| Ok(Value::Null))
        .method("AddKeyConv", |_, _| Ok(Value::Null))
        .build();
    vm.register_class("InputHub", hub_cls);
}

fn build_input_class(scene: Rc<RefCell<SceneGraph>>) -> ClassRef {
    let s_key = Rc::clone(&scene);
    let s_kp = Rc::clone(&scene);
    let s_kr = Rc::clone(&scene);
    let s_combo = Rc::clone(&scene);
    let s_stick = Rc::clone(&scene);
    let s_ax = Rc::clone(&scene);
    let s_ay = Rc::clone(&scene);
    let s_aa = Rc::clone(&scene);
    let s_rax = Rc::clone(&scene);
    let s_ray = Rc::clone(&scene);
    let s_raa = Rc::clone(&scene);
    let s_tx = Rc::clone(&scene);
    let s_ty = Rc::clone(&scene);
    let s_conn = Rc::clone(&scene);
    let s_tpe = Rc::clone(&scene);
    let s_tpg = Rc::clone(&scene);
    let s_ct = Rc::clone(&scene);
    let s_mpos = Rc::clone(&scene);
    let s_mmov = Rc::clone(&scene);
    let s_mbtn = Rc::clone(&scene);
    let s_mbtnp = Rc::clone(&scene);
    let s_mbtnr = Rc::clone(&scene);
    let s_mwhl = Rc::clone(&scene);
    let s_smpos = Rc::clone(&scene);

    NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("key", move |vm, args| {
            let mask = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0) as u32;
            let held = s_key.borrow().input.keys_held();
            if args.is_empty() {
                Ok(Value::Int(held as i32))
            } else {
                Ok(Value::Int((held & mask) as i32))
            }
        })
        .method("keyPressed", move |vm, args| {
            let mask = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0) as u32;
            let pressed = s_kp.borrow().input.keys_pressed();
            if args.is_empty() {
                Ok(Value::Int(pressed as i32))
            } else {
                Ok(Value::Int((pressed & mask) as i32))
            }
        })
        .method("keyReleased", move |vm, args| {
            let mask = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0) as u32;
            let released = s_kr.borrow().input.keys_released();
            if args.is_empty() {
                Ok(Value::Int(released as i32))
            } else {
                Ok(Value::Int((released & mask) as i32))
            }
        })
        .method("isComboKeyPressed", move |vm, args| {
            let m1 = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0) as u32;
            let m2 = args.get(vm, 1).and_then(Value::to_numeric_i32).unwrap_or(0) as u32;
            let sg = s_combo.borrow();
            let ok = (sg.input.keys_held() & m1) == m1 && (sg.input.keys_pressed() & m2) != 0;
            Ok(Value::Bool(ok))
        })
        .method("getStick", move |_, _| {
            let sg = s_stick.borrow();
            let tbl = Table::new_ref();
            {
                let mut t = tbl.borrow_mut();
                t.insert_str("x", Value::Float(sg.input.cur.stick_x));
                t.insert_str("y", Value::Float(sg.input.cur.stick_y));
            }
            Ok(Value::Table(tbl))
        })
        .method("getAnalogStickX", move |_, _| {
            Ok(Value::Float(s_ax.borrow().input.cur.stick_x))
        })
        .method("getAnalogStickY", move |_, _| {
            Ok(Value::Float(s_ay.borrow().input.cur.stick_y))
        })
        .method("getAnalogStickAngle", move |_, _| {
            let sg = s_aa.borrow();
            Ok(Value::Float(
                sg.input.cur.stick_y.atan2(sg.input.cur.stick_x),
            ))
        })
        .method("getRightAnalogStickX", move |_, _| {
            Ok(Value::Float(s_rax.borrow().input.cur.rstick_x))
        })
        .method("getRightAnalogStickY", move |_, _| {
            Ok(Value::Float(s_ray.borrow().input.cur.rstick_y))
        })
        .method("getRightAnalogStickAngle", move |_, _| {
            let sg = s_raa.borrow();
            Ok(Value::Float(
                sg.input.cur.rstick_y.atan2(sg.input.cur.rstick_x),
            ))
        })
        .method("getTouchPointX", move |_, _| {
            Ok(Value::Float(
                s_tx.borrow().input.cur.touch.map_or(0.0, |(x, _)| x),
            ))
        })
        .method("getTouchPointY", move |_, _| {
            Ok(Value::Float(
                s_ty.borrow().input.cur.touch.map_or(0.0, |(_, y)| y),
            ))
        })
        .method("setKeyRepeat", |_, _| Ok(Value::Null))
        .method("rumble", |_, _| Ok(Value::Null))
        .method("getConnected", move |_, _| {
            Ok(Value::Bool(s_conn.borrow().input.connected))
        })
        .method("disconnect", |_, _| Ok(Value::Null))
        .method("setTouchPadEnabled", move |vm, args| {
            s_tpe.borrow_mut().input.touch_enabled = args.bool(vm, 0);
            Ok(Value::Null)
        })
        .method("getTouchPadEnabled", move |_, _| {
            Ok(Value::Bool(s_tpg.borrow().input.touch_enabled))
        })
        .method("setEnableSoftKeyPad", |_, _| Ok(Value::Null))
        .method("getControllerType", move |_, _| {
            Ok(Value::Int(s_ct.borrow().input.controller_type))
        })
        .method("getHorizonRad", |_, _| Ok(Value::Float(0.0)))
        .method("getHorizonDeg", |_, _| Ok(Value::Float(0.0)))
        .method("getBoundsAlignTouchPoint", |_, _| Ok(Value::Null))
        .method("setAccelerometerEnabled", |_, _| Ok(Value::Null))
        .method("getAccelerometerEnabled", |_, _| Ok(Value::Bool(false)))
        .method("getAccelerometerX", |_, _| Ok(Value::Float(0.0)))
        .method("getAccelerometerY", |_, _| Ok(Value::Float(0.0)))
        .method("getAccelerometerZ", |_, _| Ok(Value::Float(0.0)))
        // Verified `sgre_steam.exe` `sub_1404f47e0` + `script/motionpanel.nut` (`MOUSE_WIDTH = 960`,
        // `MOUSE_HEIGHT = 540`): returns centered normalized coordinates in `[-1.0, +1.0]` where
        // `(0, 0)` is screen center, matching `x = pos.x * ::MOUSE_WIDTH; y = pos.y * ::MOUSE_HEIGHT`.
        .method("getMousePos", move |_, _| {
            let sg = s_mpos.borrow();
            let half_w = (if sg.width > 0 { sg.width } else { 1920 } as f32) * 0.5;
            let half_h = (if sg.height > 0 { sg.height } else { 1080 } as f32) * 0.5;
            let nx = (sg.input.cur.mouse_x / half_w) - 1.0;
            let ny = (sg.input.cur.mouse_y / half_h) - 1.0;
            let tbl = Table::new_ref();
            {
                let mut t = tbl.borrow_mut();
                t.insert_str("x", Value::Float(nx));
                t.insert_str("y", Value::Float(ny));
            }
            Ok(Value::Table(tbl))
        })
        .method("getMouseMove", move |_, _| {
            let sg = s_mmov.borrow();
            let half_w = (if sg.width > 0 { sg.width } else { 1920 } as f32) * 0.5;
            let half_h = (if sg.height > 0 { sg.height } else { 1080 } as f32) * 0.5;
            let tbl = Table::new_ref();
            {
                let mut t = tbl.borrow_mut();
                t.insert_str(
                    "x",
                    Value::Float((sg.input.cur.mouse_x - sg.input.prev_mouse_x) / half_w),
                );
                t.insert_str(
                    "y",
                    Value::Float((sg.input.cur.mouse_y - sg.input.prev_mouse_y) / half_h),
                );
            }
            Ok(Value::Table(tbl))
        })
        .method("getMouseButton", move |vm, args| {
            let mask = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(-1) as u32;
            let b = s_mbtn.borrow().input.cur.mouse_buttons;
            Ok(Value::Int((b & mask) as i32))
        })
        .method("getMouseButtonPressed", move |vm, args| {
            let mask = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(-1) as u32;
            let b = s_mbtnp.borrow().input.mouse_pressed();
            Ok(Value::Int((b & mask) as i32))
        })
        .method("getMouseButtonReleased", move |vm, args| {
            let mask = args
                .get(vm, 0)
                .and_then(Value::to_numeric_i32)
                .unwrap_or(-1) as u32;
            let b = s_mbtnr.borrow().input.mouse_released();
            Ok(Value::Int((b & mask) as i32))
        })
        .method("getMouseWheel", move |_, _| {
            Ok(Value::Float(s_mwhl.borrow().input.cur.mouse_wheel))
        })
        .method("setMousePos", move |vm, args| {
            let mut sg = s_smpos.borrow_mut();
            let half_w = (if sg.width > 0 { sg.width } else { 1920 } as f32) * 0.5;
            let half_h = (if sg.height > 0 { sg.height } else { 1080 } as f32) * 0.5;
            let nx = args
                .get(vm, 0)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            let ny = args
                .get(vm, 1)
                .and_then(Value::to_numeric_f32)
                .unwrap_or(0.0);
            sg.input.cur.mouse_x = (nx + 1.0) * half_w;
            sg.input.cur.mouse_y = (ny + 1.0) * half_h;
            Ok(Value::Null)
        })
        .method("isMouseEnter", |_, _| Ok(Value::Bool(true)))
        .method("getMouseLeaved", |_, _| Ok(Value::Bool(false)))
        .method("getMouseEntered", |_, _| Ok(Value::Bool(false)))
        .build()
}
