//! Clean headless stubs for platform/storefront services (`Steam`, `SteamController`,
//! `MedalSystem`, `Leaderboard`, `OnlineHelp`, `EditDialog`, `MovieDialog`).
//!
//! Verified against `sgre_steam.exe` (`0x140399610`, `0x140399cd0`, `0x140294b00`,
//! `0x1402981a0`, `0x140243870`, `0x14029bb20`, `0x14029c6b0`).

use std::cell::RefCell;
use std::rc::Rc;

use m2_squirrel::{NativeClassBuilder, SqString, Table, Value, Vm};

use crate::scene::SceneGraph;

/// Registers platform service stub classes into `vm`.
pub fn register_platform_stubs(vm: &mut Vm, scene: Rc<RefCell<SceneGraph>>) {
    // 1. `Steam` (`0x140399610`)
    let s_lang = Rc::clone(&scene);
    let steam_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("GetLanguage", move |_, _| {
            let lang = match s_lang.borrow().language.as_str() {
                "ja" | "jp" | "japanese" => "japanese",
                "zh-Hans" | "schinese" => "schinese",
                "zh-Hant" | "tchinese" => "tchinese",
                "fr" | "french" => "french",
                _ => "english",
            };
            Ok(Value::string(lang))
        })
        .method("GetUserName", |_, _| Ok(Value::string("Okabe")))
        .method("InitInput", |_, _| Ok(Value::Bool(false)))
        .method("ShutdownInput", |_, _| Ok(Value::Null))
        .method("GetControllerNum", |_, _| Ok(Value::Int(0)))
        .method("InputTranslateActionOrigin", |_, _| Ok(Value::Int(0)))
        .method("InputGetActionOrigin", |_, _| Ok(Value::Int(0)))
        .build();
    vm.register_class("Steam", steam_cls);

    // 2. `SteamController` (`0x140399cd0`)
    let steam_ctrl_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("activateActionSet", |_, _| Ok(Value::Null))
        .method("activateActionSetLayer", |_, _| Ok(Value::Null))
        .method("deactivateActionSetLayer", |_, _| Ok(Value::Null))
        .method("deactivateAllActionSetLayers", |_, _| Ok(Value::Null))
        .method("getDigitalActionHandle", |_, _| Ok(Value::Int(0)))
        .method("getDigitalActionState", |_, _| Ok(Value::Bool(false)))
        .method("getDigitalActionActive", |_, _| Ok(Value::Bool(false)))
        .method("getStringForDigitalActionName", |_, _| {
            Ok(Value::string(""))
        })
        .method("getDigitalActionOrigins", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("getAnalogActionHandle", |_, _| Ok(Value::Int(0)))
        .method("getAnalogActionData", |_, _| {
            let tbl = Table::new_ref();
            {
                let mut t = tbl.borrow_mut();
                t.insert_str("x", Value::Float(0.0));
                t.insert_str("y", Value::Float(0.0));
                t.insert_str("active", Value::Bool(false));
            }
            Ok(Value::Table(tbl))
        })
        .method("getStringForAnalogActionName", |_, _| Ok(Value::string("")))
        .method("getAnalogActionOrigins", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("stopAnalogActionMomentum", |_, _| Ok(Value::Null))
        .method("entryActions", |_, _| Ok(Value::Null))
        .method("getState", |_, _| Ok(Value::Int(0)))
        .method("getPressed", |_, _| Ok(Value::Int(0)))
        .method("getReleased", |_, _| Ok(Value::Int(0)))
        .method("triggerVibration", |_, _| Ok(Value::Null))
        .method("getInputType", |_, _| Ok(Value::Int(0)))
        .method("showBindingPanel", |_, _| Ok(Value::Bool(false)))
        .method("isConnected", |_, _| Ok(Value::Bool(false)))
        .method("getGamepadIndex", |_, _| Ok(Value::Int(-1)))
        .method("getActionOrigin", |_, _| Ok(Value::Int(0)))
        .build();
    vm.register_class("SteamController", steam_ctrl_cls);

    // 3. `MedalSystem` (`0x140294b00`)
    let medal_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("isAvailable", |_, _| Ok(Value::Bool(false)))
        .method("init", |_, _| Ok(Value::Bool(true)))
        .method("getInitialized", |_, _| Ok(Value::Bool(true)))
        .method("exit", |_, _| Ok(Value::Null))
        .method("install", |_, _| Ok(Value::Bool(true)))
        .method("checkRequiredSize", |_, _| Ok(Value::Bool(true)))
        .method("getRequiredSize", |_, _| Ok(Value::Int(0)))
        .method("getRunning", |_, _| Ok(Value::Bool(false)))
        .method("initGetStatus", |_, _| Ok(Value::Int(0)))
        .method("give", |_, _| Ok(Value::Bool(true)))
        .method("getLastGiveResult", |_, _| Ok(Value::Bool(true)))
        .method("setGameMode", |_, _| Ok(Value::Null))
        .method("setPresence", |_, _| Ok(Value::Null))
        .method("setContext", |_, _| Ok(Value::Null))
        .method("setAward", |_, _| Ok(Value::Null))
        .method("showProfile", |_, _| Ok(Value::Null))
        .method("setNotifyPosition", |_, _| Ok(Value::Null))
        .method("checkMedal", |_, _| Ok(Value::Bool(false)))
        .method("clearMedal", |_, _| Ok(Value::Null))
        .build();
    vm.register_class("MedalSystem", medal_cls);

    // 4. `Leaderboard` (`0x1402981a0`)
    let lb_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("isAvailable", |_, _| Ok(Value::Bool(false)))
        .method("init", |_, _| Ok(Value::Bool(true)))
        .method("initAsync", |_, _| Ok(Value::Bool(true)))
        .method("cancelInitAsync", |_, _| Ok(Value::Null))
        .method("exit", |_, _| Ok(Value::Null))
        .method("cancel", |_, _| Ok(Value::Null))
        .method("getInitialized", |_, _| Ok(Value::Bool(true)))
        .method("getRunning", |_, _| Ok(Value::Bool(false)))
        .method("isConnect", |_, _| Ok(Value::Bool(false)))
        .method("startRecordRanking", |_, _| Ok(Value::Bool(false)))
        .method("getRecordRankingResult", |_, _| Ok(Value::Int(0)))
        .method("startRecordAttachmentData", |_, _| Ok(Value::Bool(false)))
        .method("getRecordAttachmentDataResult", |_, _| Ok(Value::Int(0)))
        .method("startReadRanking", |_, _| Ok(Value::Bool(false)))
        .method("startReadFriendsRanking", |_, _| Ok(Value::Bool(false)))
        .method("startReadMyRanking", |_, _| Ok(Value::Bool(false)))
        .method("startReadMyNearRanking", |_, _| Ok(Value::Bool(false)))
        .method("getReadResult", |_, _| {
            Ok(Value::Array(Rc::new(RefCell::new(Vec::new()))))
        })
        .method("startDownloadAttachmentData", |_, _| Ok(Value::Bool(false)))
        .method("getDownloadResult", |_, _| Ok(Value::Null))
        .method("showPlayerProfile", |_, _| Ok(Value::Null))
        .method("isAttachmentDataDownloadable", |_, _| {
            Ok(Value::Bool(false))
        })
        .build();
    vm.register_class("Leaderboard", lb_cls);

    // 5. `OnlineHelp` (`0x140243870`)
    let help_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("show", |_, _| Ok(Value::Bool(false)))
        .build();
    vm.register_class("OnlineHelp", help_cls);

    // 6. `EditDialog` (`0x14029bb20`)
    let edit_cls = NativeClassBuilder::new()
        .userdata(String::new)
        .method("constructor", |_, _| Ok(Value::Null))
        .method("init", |_, _| Ok(Value::Bool(true)))
        .method("cancel", |_, _| Ok(Value::Null))
        .method("close", |_, _| Ok(Value::Null))
        .method("getRunning", |_, _| Ok(Value::Bool(false)))
        .method("start", |_, _| Ok(Value::Bool(true)))
        .method("setText", |vm, args| {
            let text = args
                .get(vm, 0)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if let Some(inst) = args.this(vm).as_instance() {
                if let Some(s) = inst.borrow_mut().userdata_mut::<String>() {
                    *s = text;
                }
            }
            Ok(Value::Null)
        })
        .method("getText", |vm, args| {
            let text = args
                .this(vm)
                .as_instance()
                .and_then(|i| i.borrow().userdata_ref::<String>().cloned())
                .unwrap_or_default();
            Ok(Value::String(SqString::from_string(text)))
        })
        .method("setTextMaxLength", |_, _| Ok(Value::Null))
        .method("isShowing", |_, _| Ok(Value::Bool(false)))
        .method("isCanceled", |_, _| Ok(Value::Bool(false)))
        .method("isModified", |_, _| Ok(Value::Bool(false)))
        .build();
    vm.register_class("EditDialog", edit_cls);

    // 7. `MovieDialog` (`0x14029c6b0`)
    let mdlg_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("init", |_, _| Ok(Value::Bool(true)))
        .method("cancel", |_, _| Ok(Value::Null))
        .method("close", |_, _| Ok(Value::Null))
        .method("getRunning", |_, _| Ok(Value::Bool(false)))
        .method("start", |_, _| Ok(Value::Bool(true)))
        .method("isShowing", |_, _| Ok(Value::Bool(false)))
        .method("isCanceled", |_, _| Ok(Value::Bool(false)))
        .build();
    vm.register_class("MovieDialog", mdlg_cls);
}
