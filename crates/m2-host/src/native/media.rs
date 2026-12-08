//! M2LIB `Sound` (`0x140386fa0`), `MovieDecoder` (`0x14008a720`), `Movie` (`0x140385d20`),
//! `DrawMovie` (`0x140074a10`), and `LayerMovie` (`0x140073ab0`) native classes.
//!
//! Records all audio commands (BGM/SE/voice/fades/volume/mute) into [`SceneGraph::sound`] for
//! `m2-audio` consumption via [`crate::Host::drain_sound_commands`], and tracks movie hierarchy,
//! transforms, opacity tweens, and playback state (supporting both headless timers and external
//! WebM clocks via [`crate::Host::sync_movie_state`]).

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use m2_squirrel::{NativeClassBuilder, Value, Vm};

use crate::native::graphics::layer_id_of;
use crate::scene::{HostEvent, MovieNode, SceneGraph, SoundCommand, SoundVoice};
use crate::tween::{TweenTarget, TweenValue};

/// Userdata handle stored in `MovieDecoder` / `Movie` / `DrawMovie` / `LayerMovie` instances.
struct MovieHandle {
    id: u64,
    scene: Weak<RefCell<SceneGraph>>,
    owner_val: Value,
}

impl Drop for MovieHandle {
    fn drop(&mut self) {
        if let Some(sc) = self.scene.upgrade()
            && let Ok(mut sg) = sc.try_borrow_mut()
        {
            sg.movies.remove(&self.id);
            sg.stop_tweens(self.id);
        }
    }
}

/// Registers `Sound`, `MovieDecoder`, `Movie`, `DrawMovie`, and `LayerMovie` into `vm`.
pub fn register_media_classes(vm: &mut Vm, scene: Rc<RefCell<SceneGraph>>) {
    register_sound_class(vm, Rc::clone(&scene));
    register_movie_classes(vm, scene);
}

fn push_sound_cmd(sg: &mut SceneGraph, cmd: SoundCommand) {
    sg.sound.command_log.push(cmd);
}

fn register_sound_class(vm: &mut Vm, scene: Rc<RefCell<SceneGraph>>) {
    let s = || Rc::clone(&scene);

    let sound_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .method("setLoudnessVolumeEnabled", |_, _| Ok(Value::Null))
        .method("getLoudnessVolumeEnabled", |_, _| Ok(Value::Bool(false)))
        .method("setLimitUniqInArchive", |_, _| Ok(Value::Null))
        .method("getLimitUniqInArchive", |_, _| Ok(Value::Bool(false)))
        .method("load", {
            let sc = s();
            move |vm, args| {
                let name = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let mut sg = sc.borrow_mut();
                sg.sound.loaded_archives.insert(name.clone(), true);
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "loadArchive",
                        handle: 0,
                        group: 0,
                        archive: name,
                        label: String::new(),
                        volume: 1.0,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Bool(true))
            }
        })
        .method("unload", {
            let sc = s();
            move |vm, args| {
                if let Some(name) = args.get(vm, 0).and_then(Value::as_str) {
                    let mut sg = sc.borrow_mut();
                    sg.sound.loaded_archives.remove(name);
                    push_sound_cmd(
                        &mut sg,
                        SoundCommand {
                            kind: "unloadArchive",
                            handle: 0,
                            group: 0,
                            archive: name.to_owned(),
                            label: String::new(),
                            volume: 1.0,
                            pitch: 1.0,
                            pan: 0.0,
                            fade_ms: 0.0,
                            looping: false,
                        },
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("getLoading", |_, _| Ok(Value::Bool(false)))
        .method("getLoaded", {
            let sc = s();
            move |vm, args| {
                let loaded = args.get(vm, 0).and_then(Value::as_str).is_none_or(|n| {
                    sc.borrow()
                        .sound
                        .loaded_archives
                        .get(n)
                        .copied()
                        .unwrap_or(true)
                });
                Ok(Value::Bool(loaded))
            }
        })
        .method("loadArchive", {
            let sc = s();
            move |vm, args| {
                let name = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let mut sg = sc.borrow_mut();
                sg.sound.loaded_archives.insert(name.clone(), true);
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "loadArchive",
                        handle: 0,
                        group: 0,
                        archive: name,
                        label: String::new(),
                        volume: 1.0,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Bool(true))
            }
        })
        .method("unloadArchive", {
            let sc = s();
            move |vm, args| {
                if let Some(name) = args.get(vm, 0).and_then(Value::as_str) {
                    let mut sg = sc.borrow_mut();
                    sg.sound.loaded_archives.remove(name);
                    push_sound_cmd(
                        &mut sg,
                        SoundCommand {
                            kind: "unloadArchive",
                            handle: 0,
                            group: 0,
                            archive: name.to_owned(),
                            label: String::new(),
                            volume: 1.0,
                            pitch: 1.0,
                            pan: 0.0,
                            fade_ms: 0.0,
                            looping: false,
                        },
                    );
                }
                Ok(Value::Null)
            }
        })
        .method("getArchiveLoading", |_, _| Ok(Value::Bool(false)))
        .method("getArchiveLoaded", {
            let sc = s();
            move |vm, args| {
                let loaded = args.get(vm, 0).and_then(Value::as_str).is_none_or(|n| {
                    sc.borrow()
                        .sound
                        .loaded_archives
                        .get(n)
                        .copied()
                        .unwrap_or(true)
                });
                Ok(Value::Bool(loaded))
            }
        })
        .method("playVoice", {
            let sc = s();
            move |vm, args| {
                // M2LIB `Sound.playVoice(archive_or_label, label_or_opts?, ...)`
                let a0 = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let a1 = args.get(vm, 1).and_then(Value::as_str).map(str::to_owned);
                let (archive, label) = match a1 {
                    Some(lbl) => (a0, lbl),
                    None => (String::new(), a0),
                };
                let looping = args.get(vm, 2).is_some_and(Value::is_truthy);
                let mut sg = sc.borrow_mut();
                let handle = sg.sound.next_handle;
                sg.sound.next_handle += 1;
                sg.sound.voices.insert(
                    handle,
                    SoundVoice {
                        handle,
                        archive: archive.clone(),
                        label: label.clone(),
                        group: 0,
                        volume: 1.0,
                        pitch: 1.0,
                        pan: 0.0,
                        playing: true,
                        paused: false,
                        looping,
                        level: 0.0,
                    },
                );
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "playVoice",
                        handle,
                        group: 0,
                        archive: archive.clone(),
                        label: label.clone(),
                        volume: 1.0,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping,
                    },
                );
                sg.events.push(HostEvent::SoundPlayed {
                    handle,
                    archive,
                    label,
                    looping,
                });
                Ok(Value::Int(handle))
            }
        })
        .method("getVoicePronounceId", |vm, args| {
            Ok(Value::Int(
                args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0),
            ))
        })
        .method("getVoicePlaying", {
            let sc = s();
            move |vm, args| {
                let h = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let playing = sc
                    .borrow()
                    .sound
                    .voices
                    .get(&h)
                    .is_some_and(|v| v.playing && !v.paused);
                Ok(Value::Bool(playing))
            }
        })
        .method("stopVoice", {
            let sc = s();
            move |vm, args| {
                let h = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                if let Some(v) = sg.sound.voices.get_mut(&h) {
                    v.playing = false;
                }
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "stopVoice",
                        handle: h,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: 0.0,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("pauseVoice", {
            let sc = s();
            move |vm, args| {
                let h = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                if let Some(v) = sg.sound.voices.get_mut(&h) {
                    v.paused = true;
                }
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "pauseVoice",
                        handle: h,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: 1.0,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("resumeVoice", {
            let sc = s();
            move |vm, args| {
                let h = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                if let Some(v) = sg.sound.voices.get_mut(&h) {
                    v.paused = false;
                }
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "resumeVoice",
                        handle: h,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: 1.0,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("setVoiceVolume", {
            let sc = s();
            move |vm, args| {
                let h = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let vol = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let mut sg = sc.borrow_mut();
                if let Some(v) = sg.sound.voices.get_mut(&h) {
                    v.volume = vol;
                }
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "setVoiceVolume",
                        handle: h,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: vol,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("setVoicePitch", {
            let sc = s();
            move |vm, args| {
                let h = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let p = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let mut sg = sc.borrow_mut();
                if let Some(v) = sg.sound.voices.get_mut(&h) {
                    v.pitch = p;
                }
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "setVoicePitch",
                        handle: h,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: 1.0,
                        pitch: p,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("setVoicePan", {
            let sc = s();
            move |vm, args| {
                let h = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let p = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let mut sg = sc.borrow_mut();
                if let Some(v) = sg.sound.voices.get_mut(&h) {
                    v.pan = p;
                }
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "setVoicePan",
                        handle: h,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: 1.0,
                        pitch: 1.0,
                        pan: p,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("setVoicePriority", |_, _| Ok(Value::Null))
        .method("setVoiceGroup", {
            let sc = s();
            move |vm, args| {
                let h = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let g = args.get(vm, 1).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                if let Some(v) = sg.sound.voices.get_mut(&h) {
                    v.group = g;
                }
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "setVoiceGroup",
                        handle: h,
                        group: g,
                        archive: String::new(),
                        label: String::new(),
                        volume: 1.0,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("setVoiceUniq", |_, _| Ok(Value::Null))
        .method("setVoiceSourcePan", |_, _| Ok(Value::Null))
        .method("setGroupVolume", {
            let sc = s();
            move |vm, args| {
                let g = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let vol = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let mut sg = sc.borrow_mut();
                sg.sound.group_volumes.insert(g, vol);
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "setGroupVolume",
                        handle: 0,
                        group: g,
                        archive: String::new(),
                        label: String::new(),
                        volume: vol,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("getGroupVolume", {
            let sc = s();
            move |vm, args| {
                let g = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let vol = sc
                    .borrow()
                    .sound
                    .group_volumes
                    .get(&g)
                    .copied()
                    .unwrap_or(1.0);
                Ok(Value::Float(vol))
            }
        })
        .method("stopGroup", {
            let sc = s();
            move |vm, args| {
                let g = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                for v in sg.sound.voices.values_mut() {
                    if v.group == g {
                        v.playing = false;
                    }
                }
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "stopGroup",
                        handle: 0,
                        group: g,
                        archive: String::new(),
                        label: String::new(),
                        volume: 0.0,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("pauseGroup", {
            let sc = s();
            move |vm, args| {
                let g = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                for v in sg.sound.voices.values_mut() {
                    if v.group == g {
                        v.paused = true;
                    }
                }
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "pauseGroup",
                        handle: 0,
                        group: g,
                        archive: String::new(),
                        label: String::new(),
                        volume: 1.0,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("resumeGroup", {
            let sc = s();
            move |vm, args| {
                let g = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                for v in sg.sound.voices.values_mut() {
                    if v.group == g {
                        v.paused = false;
                    }
                }
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "resumeGroup",
                        handle: 0,
                        group: g,
                        archive: String::new(),
                        label: String::new(),
                        volume: 1.0,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("setArchiveVolume", {
            let sc = s();
            move |vm, args| {
                let a = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let vol = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let mut sg = sc.borrow_mut();
                sg.sound.archive_volumes.insert(a.clone(), vol);
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "setArchiveVolume",
                        handle: 0,
                        group: 0,
                        archive: a,
                        label: String::new(),
                        volume: vol,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("getArchiveVolume", {
            let sc = s();
            move |vm, args| {
                let a = args.get(vm, 0).and_then(Value::as_str).unwrap_or("");
                let vol = sc
                    .borrow()
                    .sound
                    .archive_volumes
                    .get(a)
                    .copied()
                    .unwrap_or(1.0);
                Ok(Value::Float(vol))
            }
        })
        .method("stopArchive", {
            let sc = s();
            move |vm, args| {
                let a = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let mut sg = sc.borrow_mut();
                for v in sg.sound.voices.values_mut() {
                    if v.archive == a {
                        v.playing = false;
                    }
                }
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "stopArchive",
                        handle: 0,
                        group: 0,
                        archive: a,
                        label: String::new(),
                        volume: 0.0,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("pauseArchive", |_, _| Ok(Value::Null))
        .method("resumeArchive", |_, _| Ok(Value::Null))
        .method("setMasterVolume", {
            let sc = s();
            move |vm, args| {
                let vol = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let mut sg = sc.borrow_mut();
                sg.sound.master_volume = vol;
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "setMasterVolume",
                        handle: 0,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: vol,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("getMasterVolume", {
            let sc = s();
            move |_, _| Ok(Value::Float(sc.borrow().sound.master_volume))
        })
        .method("setMute", {
            let sc = s();
            move |vm, args| {
                let muted = args.bool(vm, 0);
                let mut sg = sc.borrow_mut();
                sg.sound.muted = muted;
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "setMute",
                        handle: 0,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: if muted { 0.0 } else { 1.0 },
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("getMute", {
            let sc = s();
            move |_, _| Ok(Value::Bool(sc.borrow().sound.muted))
        })
        .method("stopAll", {
            let sc = s();
            move |_, _| {
                let mut sg = sc.borrow_mut();
                for v in sg.sound.voices.values_mut() {
                    v.playing = false;
                }
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "stopAll",
                        handle: 0,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: 0.0,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: 0.0,
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("pauseAll", |_, _| Ok(Value::Null))
        .method("resumeAll", |_, _| Ok(Value::Null))
        .method("animateVoiceVolume", {
            let sc = s();
            move |vm, args| {
                let h = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let vol = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let ticks = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                let start = sg.sound.voices.get(&h).map_or(1.0, |v| v.volume);
                sg.start_tween(
                    TweenTarget::SoundVoiceVolume(h),
                    TweenValue::F1(start),
                    TweenValue::F1(vol),
                    ticks,
                    0.0,
                    accel,
                );
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "animateVoiceVolume",
                        handle: h,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: vol,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: ticks * (1000.0 / 60.0),
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("animateVoicePitch", {
            let sc = s();
            move |vm, args| {
                let h = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let pitch = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let ticks = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                let start = sg.sound.voices.get(&h).map_or(1.0, |v| v.pitch);
                sg.start_tween(
                    TweenTarget::SoundVoicePitch(h),
                    TweenValue::F1(start),
                    TweenValue::F1(pitch),
                    ticks,
                    0.0,
                    accel,
                );
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "animateVoicePitch",
                        handle: h,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: 1.0,
                        pitch,
                        pan: 0.0,
                        fade_ms: ticks * (1000.0 / 60.0),
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("animateVoicePan", {
            let sc = s();
            move |vm, args| {
                let h = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let pan = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let ticks = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                let start = sg.sound.voices.get(&h).map_or(0.0, |v| v.pan);
                sg.start_tween(
                    TweenTarget::SoundVoicePan(h),
                    TweenValue::F1(start),
                    TweenValue::F1(pan),
                    ticks,
                    0.0,
                    accel,
                );
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "animateVoicePan",
                        handle: h,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: 1.0,
                        pitch: 1.0,
                        pan,
                        fade_ms: ticks * (1000.0 / 60.0),
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("animateGroupVolume", {
            let sc = s();
            move |vm, args| {
                let g = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                let vol = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let ticks = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                let start = sg.sound.group_volumes.get(&g).copied().unwrap_or(1.0);
                sg.start_tween(
                    TweenTarget::SoundGroupVolume(g),
                    TweenValue::F1(start),
                    TweenValue::F1(vol),
                    ticks,
                    0.0,
                    accel,
                );
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "animateGroupVolume",
                        handle: 0,
                        group: g,
                        archive: String::new(),
                        label: String::new(),
                        volume: vol,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: ticks * (1000.0 / 60.0),
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("animateArchiveVolume", {
            let sc = s();
            move |vm, args| {
                let a = args
                    .get(vm, 0)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let vol = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let ticks = args
                    .get(vm, 2)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 3).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                let start = sg.sound.archive_volumes.get(&a).copied().unwrap_or(1.0);
                sg.start_tween(
                    TweenTarget::SoundArchiveVolume(a.clone()),
                    TweenValue::F1(start),
                    TweenValue::F1(vol),
                    ticks,
                    0.0,
                    accel,
                );
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "animateArchiveVolume",
                        handle: 0,
                        group: 0,
                        archive: a,
                        label: String::new(),
                        volume: vol,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: ticks * (1000.0 / 60.0),
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("animateMasterVolume", {
            let sc = s();
            move |vm, args| {
                let vol = args
                    .get(vm, 0)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(1.0);
                let ticks = args
                    .get(vm, 1)
                    .and_then(Value::to_numeric_f32)
                    .unwrap_or(0.0);
                let accel = args.get(vm, 2).and_then(Value::to_numeric_i32).unwrap_or(0);
                let mut sg = sc.borrow_mut();
                let start = sg.sound.master_volume;
                sg.start_tween(
                    TweenTarget::SoundMasterVolume,
                    TweenValue::F1(start),
                    TweenValue::F1(vol),
                    ticks,
                    0.0,
                    accel,
                );
                push_sound_cmd(
                    &mut sg,
                    SoundCommand {
                        kind: "animateMasterVolume",
                        handle: 0,
                        group: 0,
                        archive: String::new(),
                        label: String::new(),
                        volume: vol,
                        pitch: 1.0,
                        pan: 0.0,
                        fade_ms: ticks * (1000.0 / 60.0),
                        looping: false,
                    },
                );
                Ok(Value::Null)
            }
        })
        .method("connectResourceCache", |_, _| Ok(Value::Null))
        .method("disconnectResourceCache", |_, _| Ok(Value::Null))
        .build();

    vm.register_class("Sound", sound_cls);
}

fn register_movie_classes(vm: &mut Vm, scene: Rc<RefCell<SceneGraph>>) {
    for class_name in ["MovieDecoder", "Movie", "DrawMovie", "LayerMovie"] {
        let s = || Rc::clone(&scene);
        let cls = NativeClassBuilder::new()
            .method("constructor", {
                let sc = s();
                move |vm, args| {
                    let owner_arg = (0..args.len())
                        .find_map(|i| args.get(vm, i).filter(|v| layer_id_of(v).is_some()))
                        .cloned();
                    let owner_id = owner_arg.as_ref().and_then(layer_id_of);
                    let path = (0..args.len())
                        .find_map(|i| {
                            args.get(vm, i)
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                        })
                        .unwrap_or("")
                        .to_owned();
                    let mut sg = sc.borrow_mut();
                    let id = sg.alloc_id();
                    let dur = sg.headless_movie_duration_ms;
                    let w = sg.width;
                    let h = sg.height;
                    sg.movies.insert(
                        id,
                        MovieNode {
                            id,
                            owner_id,
                            layer_id: owner_id,
                            priority: 0,
                            resource_path: path.clone(),
                            path,
                            playing: false,
                            paused: false,
                            looping: false,
                            elapsed_ms: 0.0,
                            duration_ms: dur,
                            volume: 1.0,
                            x: 0.0,
                            y: 0.0,
                            scale_x: 1.0,
                            scale_y: 1.0,
                            rot: 0.0,
                            width: w,
                            height: h,
                            use_alpha: false,
                            visible: true,
                            opacity: 1.0,
                            drawn_to_layer: false,
                        },
                    );
                    if let Some(inst) = args.this(vm).as_instance().cloned() {
                        inst.borrow_mut().set_userdata(MovieHandle {
                            id,
                            scene: Rc::downgrade(&sc),
                            owner_val: owner_arg.unwrap_or(Value::Null),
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
                        if let Some(h) = g.userdata_mut::<MovieHandle>() {
                            h.owner_val = owner;
                            if let Some(m) = sc.borrow_mut().movies.get_mut(&h.id) {
                                m.owner_id = oid;
                                m.layer_id = oid;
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
                            .userdata_ref::<MovieHandle>()
                            .map(|h| h.owner_val.clone())
                    })
                    .unwrap_or(Value::Null);
                Ok(owner)
            })
            .method("setPriority", {
                let sc = s();
                move |vm, args| {
                    let p = args.get(vm, 0).and_then(Value::to_numeric_i32).unwrap_or(0);
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.priority = p;
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("getPriority", {
                let sc = s();
                move |vm, args| {
                    let p = movie_id(args.this(vm))
                        .and_then(|id| sc.borrow().movies.get(&id).map(|m| m.priority))
                        .unwrap_or(0);
                    Ok(Value::Int(p))
                }
            })
            .method("open", {
                let sc = s();
                move |vm, args| {
                    let path = args
                        .get(vm, 0)
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    if let Some(id) = movie_id(args.this(vm)) {
                        let mut sg = sc.borrow_mut();
                        if let Some(m) = sg.movies.get_mut(&id) {
                            m.resource_path = path.clone();
                            m.path = path;
                            m.elapsed_ms = 0.0;
                            m.playing = false;
                        }
                    }
                    Ok(Value::Bool(true))
                }
            })
            .method("play", {
                let sc = s();
                move |vm, args| {
                    let arg0 = args.get(vm, 0).cloned();
                    let opt_path = match arg0.as_ref() {
                        Some(Value::String(s)) => Some(s.as_str().to_owned()),
                        Some(v @ Value::Instance(_)) => {
                            if let Some(mid) = movie_id(v) {
                                sc.borrow().movies.get(&mid).map(|m| m.path.clone())
                            } else {
                                vm.value_to_string(v)
                                    .ok()
                                    .filter(|s| !s.starts_with("(instance"))
                            }
                        }
                        _ => None,
                    };
                    let looping = args
                        .get(vm, 1)
                        .or_else(|| {
                            if opt_path.is_none() {
                                args.get(vm, 0)
                            } else {
                                None
                            }
                        })
                        .is_some_and(Value::is_truthy);
                    if let Some(id) = movie_id(args.this(vm)) {
                        let mut sg = sc.borrow_mut();
                        let started_path = if let Some(m) = sg.movies.get_mut(&id) {
                            if let Some(p) = opt_path {
                                if !p.is_empty() {
                                    m.resource_path = p.clone();
                                    m.path = p;
                                }
                            }
                            m.playing = true;
                            m.paused = false;
                            m.looping = looping;
                            m.elapsed_ms = 0.0;
                            Some(m.path.clone())
                        } else {
                            None
                        };
                        if let Some(path) = started_path {
                            sg.events.push(HostEvent::MovieStarted { id, path });
                        }
                    }
                    Ok(Value::Bool(true))
                }
            })
            .method("stop", {
                let sc = s();
                move |vm, args| {
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.playing = false;
                            m.paused = false;
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("pause", {
                let sc = s();
                move |vm, args| {
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.paused = true;
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("unpause", {
                let sc = s();
                move |vm, args| {
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.paused = false;
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("getPlaying", {
                let sc = s();
                move |vm, args| {
                    let p = movie_id(args.this(vm))
                        .and_then(|id| sc.borrow().movies.get(&id).map(|m| m.playing))
                        .unwrap_or(false);
                    Ok(Value::Bool(p))
                }
            })
            // Verified at `sgre_steam.exe` `0x14004bd30`: `DrawMovie::getPlayStart` unconditionally
            // returns `true`.
            .method("getPlayStart", |_, _| Ok(Value::Bool(true)))
            .method("getVideoAvailable", |_, _| Ok(Value::Bool(true)))
            .method("getAudioAvailable", |_, _| Ok(Value::Bool(true)))
            .method("getWidth", {
                let sc = s();
                move |vm, args| {
                    let w = movie_id(args.this(vm))
                        .and_then(|id| sc.borrow().movies.get(&id).map(|m| m.width as i32))
                        .unwrap_or(1920);
                    Ok(Value::Int(w))
                }
            })
            .method("getHeight", {
                let sc = s();
                move |vm, args| {
                    let h = movie_id(args.this(vm))
                        .and_then(|id| sc.borrow().movies.get(&id).map(|m| m.height as i32))
                        .unwrap_or(1080);
                    Ok(Value::Int(h))
                }
            })
            .method("getDuration", {
                let sc = s();
                move |vm, args| {
                    let d = movie_id(args.this(vm))
                        .and_then(|id| sc.borrow().movies.get(&id).map(|m| m.duration_ms as f32))
                        .unwrap_or(100.0);
                    Ok(Value::Float(d))
                }
            })
            .method("getTotalTime", {
                let sc = s();
                move |vm, args| {
                    let d = movie_id(args.this(vm))
                        .and_then(|id| sc.borrow().movies.get(&id).map(|m| m.duration_ms as f32))
                        .unwrap_or(100.0);
                    Ok(Value::Float(d))
                }
            })
            .method("getPosition", {
                let sc = s();
                move |vm, args| {
                    let p = movie_id(args.this(vm))
                        .and_then(|id| sc.borrow().movies.get(&id).map(|m| m.elapsed_ms as f32))
                        .unwrap_or(0.0);
                    Ok(Value::Float(p))
                }
            })
            .method("getCurrentTime", {
                let sc = s();
                move |vm, args| {
                    let p = movie_id(args.this(vm))
                        .and_then(|id| sc.borrow().movies.get(&id).map(|m| m.elapsed_ms as f32))
                        .unwrap_or(0.0);
                    Ok(Value::Float(p))
                }
            })
            .method("setPosition", {
                let sc = s();
                move |vm, args| {
                    let pos = args
                        .get(vm, 0)
                        .and_then(Value::to_numeric_f32)
                        .unwrap_or(0.0);
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.elapsed_ms = f64::from(pos);
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("seek", {
                let sc = s();
                move |vm, args| {
                    let pos = args
                        .get(vm, 0)
                        .and_then(Value::to_numeric_f32)
                        .unwrap_or(0.0);
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.elapsed_ms = f64::from(pos);
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("getLoop", {
                let sc = s();
                move |vm, args| {
                    let l = movie_id(args.this(vm))
                        .and_then(|id| sc.borrow().movies.get(&id).map(|m| m.looping))
                        .unwrap_or(false);
                    Ok(Value::Bool(l))
                }
            })
            .method("setLoop", {
                let sc = s();
                move |vm, args| {
                    let l = args.bool(vm, 0);
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.looping = l;
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("getVolume", {
                let sc = s();
                move |vm, args| {
                    let v = movie_id(args.this(vm))
                        .and_then(|id| sc.borrow().movies.get(&id).map(|m| m.volume))
                        .unwrap_or(1.0);
                    Ok(Value::Float(v))
                }
            })
            .method("setVolume", {
                let sc = s();
                move |vm, args| {
                    let v = args
                        .get(vm, 0)
                        .and_then(Value::to_numeric_f32)
                        .unwrap_or(1.0);
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.volume = v;
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("setUseAlpha", {
                let sc = s();
                move |vm, args| {
                    let b = args.bool(vm, 0);
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.use_alpha = b;
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("setSpecialAlpha", |_, _| Ok(Value::Null))
            .method("setVisible", {
                let sc = s();
                move |vm, args| {
                    let b = args.bool(vm, 0);
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.visible = b;
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("getVisible", {
                let sc = s();
                move |vm, args| {
                    let v = movie_id(args.this(vm))
                        .and_then(|id| sc.borrow().movies.get(&id).map(|m| m.visible))
                        .unwrap_or(true);
                    Ok(Value::Bool(v))
                }
            })
            .method("setOpacity", {
                let sc = s();
                move |vm, args| {
                    let o = args
                        .get(vm, 0)
                        .and_then(Value::to_numeric_f32)
                        .unwrap_or(1.0);
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.opacity = o;
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("getOpacity", {
                let sc = s();
                move |vm, args| {
                    let o = movie_id(args.this(vm))
                        .and_then(|id| sc.borrow().movies.get(&id).map(|m| m.opacity))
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
                    if let Some(id) = movie_id(args.this(vm)) {
                        let mut sg = sc.borrow_mut();
                        let start = sg.movies.get(&id).map_or(1.0, |m| m.opacity);
                        sg.start_tween(
                            TweenTarget::MovieOpacity(id),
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
                    if let Some(id) = movie_id(args.this(vm)) {
                        sc.borrow_mut().stop_tweens(id);
                    }
                    Ok(Value::Null)
                }
            })
            .method("getAnimating", {
                let sc = s();
                move |vm, args| {
                    let a = movie_id(args.this(vm)).is_some_and(|id| sc.borrow().is_animating(id));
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
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.x = x;
                            m.y = y;
                        }
                    }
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
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.scale_x = sx;
                            m.scale_y = sy;
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("setRot", {
                let sc = s();
                move |vm, args| {
                    let rot = args
                        .get(vm, 0)
                        .and_then(Value::to_numeric_f32)
                        .unwrap_or(0.0);
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.rot = rot;
                        }
                    }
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
                    if let Some(id) = movie_id(args.this(vm)) {
                        if let Some(m) = sc.borrow_mut().movies.get_mut(&id) {
                            m.scale_x = s;
                            m.scale_y = s;
                        }
                    }
                    Ok(Value::Null)
                }
            })
            .method("setBackground", |_, _| Ok(Value::Null))
            .method("getBackground", |_, _| Ok(Value::Bool(false)))
            .method("drawTo", {
                // Verified `sub_14008a610`: accepts a `RawTex` or `LayerRawTex` and blits the
                // current decoded movie frame into that layer's texture.
                let sc = s();
                move |vm, args| {
                    if let (Some(mid), Some(target_lid)) = (
                        movie_id(args.this(vm)),
                        args.get(vm, 0).and_then(layer_id_of),
                    ) {
                        let mut sg = sc.borrow_mut();
                        if let Some(layer) = sg.layers.get_mut(&target_lid) {
                            layer.movie_id = Some(mid);
                        }
                        if let Some(mv) = sg.movies.get_mut(&mid) {
                            mv.drawn_to_layer = true;
                        }
                    }
                    Ok(Value::Bool(true))
                }
            })
            .build();
        vm.register_class(class_name, cls);
    }
}

fn movie_id(val: &Value) -> Option<u64> {
    val.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<MovieHandle>().map(|h| h.id))
}
