//! Portable headless M2LIB / E-mote / Squirrel 2.2.4 host runtime (`m2-host`).
//!
//! Bridges [`m2_archive`], [`m2_media`], [`m2_motion`], and [`m2_squirrel`] to execute real M2LIB
//! visual novel scripts (targeting STEINS;GATE RE:BOOT / `SGRE`) across desktop PC, WebAssembly
//! (`wasm32-unknown-unknown`), and Android (`aarch64-linux-android`) with zero GPU (`wgpu`)
//! dependency.
//!
//! # Architecture
//! - [`vfs`]: Virtual filesystem over `*_info.psb.m` / `*_body.bin` archives via [`ArchiveProvider`]
//!   with zero-copy `Arc<[u8]>` sharing, bounded caching, and seekable streaming for loose files.
//! - [`psb_bridge`]: Zero-copy `PSBObject`, `PSBValue`, `PSBFile`, `Binary`, and `convertPSBValue`.
//! - [`eval`]: Lightweight Squirrel expression evaluator for `@ ...` strings in `config/init.psb`.
//! - [`scheduler`]: Cooperative `Thread` / `fork` / `exec` / `wait` / `notify` / `system` runtime.
//! - [`backup`]: Binary `Struct` / `StructValue` / `StructRaw` and `BackupManager` / `BackupSegment`
//!   backed by portable [`SaveStore`].
//! - [`tween`]: Real 60 Hz time-based tween animation engine (`animateOffset`, `animateOpacity`,
//!   `animateCoord`, `animateZoom`, `animateAngleDeg`, `animateColor`, `animateVariable`, etc.).
//! - [`motion_runtime`]: Bounded `Arc<m2_motion::MotionData>` cache, `MotionLayerSetter` overrides,
//!   real `MotionPlayer` hit-testing (`contains`/`containsArea`), and `DrawList` evaluation.
//! - [`font_metrics`]: Real `m2-media::font` bitmap & OTF/TTF font metrics and M2LIB ruby/text layout.
//! - [`scene`]: GPU-independent [`SceneGraph`] and [`SceneSnapshot`] recording layers, motions,
//!   E-mote rigs, text/dialogue, audio, video, and inputs.
//! - [`native`]: M2LIB native classes and globals verified against `sgre_steam.exe`.

pub mod backup;
pub mod error;
pub mod eval;
pub mod font_metrics;
pub mod motion_runtime;
pub mod native;
pub mod psb_bridge;
pub mod scene;
pub mod scheduler;
pub mod tween;
pub mod vfs;

use std::cell::{RefCell, RefMut};
use std::rc::Rc;
use std::sync::Arc;

use m2_squirrel::{Value, Vm};

pub use crate::backup::{MemorySaveStore, SaveStore};
pub use crate::error::{HostError, Result};
pub use crate::font_metrics::{
    FontRegistry, TextAlign, TextLayoutParams, TextLayoutResult, TextRun,
};
pub use crate::motion_runtime::{EvaluatedLayerState, MotionDataCache, MotionLayerOverride};
pub use crate::scene::{
    EmoteNode, FrameInput, HostEvent, LayerKind, LayerNode, MotionNode, MovieNode, SceneGraph,
    SceneSnapshot, SoundCommand, SoundVoice, TextNode, key,
};
pub use crate::scheduler::{Scheduler, THREAD_DEFAULT_PRIORITY, ThreadId, ThreadStatus};
pub use crate::tween::{ActiveTween, TweenManager, TweenTarget, TweenValue};
#[cfg(not(target_arch = "wasm32"))]
pub use crate::vfs::FsArchiveProvider;
pub use crate::vfs::{
    ArchiveProvider, MemoryArchiveProvider, MountInfo, MountedArchiveSource, ReadSeek, Vfs,
};

/// Nominal frame duration in milliseconds at 60 Hz (`sgre_steam.exe` `0x14023bce0`).
const FRAME_MS_60HZ: f64 = 1000.0 / 60.0;

/// Configuration for initializing a [`Host`] runtime.
///
/// The decryption `seed` is always supplied by the caller and never hardcoded in `m2-host`.
#[derive(Debug, Clone)]
pub struct HostConfig {
    /// Archive decryption seed string (required to mount encrypted `*_info.psb.m` / `*_body.bin`).
    pub seed: String,
    /// Virtual screen width in pixels (default `1920`).
    pub width: u32,
    /// Virtual screen height in pixels (default `1080`).
    pub height: u32,
    /// System UI/text language reported by `getSystemLanguage` / `System.getLanguage` (default `"en"`).
    pub language: String,
    /// Whether `isSteamOS()` returns `true` (default `true` so `init.nut` mounts `proton/sound`
    /// and `proton/voice` using pure MS-ADPCM/PCM audio).
    pub steam_os: bool,
    /// Synthetic movie duration in milliseconds for headless playback (default `100.0` ms,
    /// about 6 frames at 60 Hz, so scripts awaiting movie completion progress cleanly when
    /// `external_movie_clock` is `false`).
    pub headless_movie_duration_ms: f64,
    /// When `true`, movie playback clocks are driven externally by a real WebM decoder calling
    /// [`Host::sync_movie_state`] instead of the synthetic headless timer (default `false`).
    pub external_movie_clock: bool,
    /// Optional command-line arguments passed to `script/main.nut`.
    pub script_args: Vec<String>,
    /// Optional cache size limit in bytes for the VFS (default `64 MiB`).
    pub vfs_cache_limit_bytes: usize,
}

impl HostConfig {
    /// Creates a [`HostConfig`] with sensible 1080p headless defaults for the given decryption `seed`.
    pub fn new(seed: impl Into<String>) -> Self {
        Self {
            seed: seed.into(),
            width: 1920,
            height: 1080,
            language: String::from("en"),
            steam_os: true,
            headless_movie_duration_ms: 100.0,
            external_movie_clock: false,
            script_args: Vec::new(),
            vfs_cache_limit_bytes: crate::vfs::DEFAULT_CACHE_LIMIT_BYTES,
        }
    }
}

/// Complete headless M2LIB host runtime owning the Squirrel VM, VFS, scheduler, save store,
/// and scene graph.
pub struct Host {
    vm: Vm,
    vfs: Rc<RefCell<Vfs>>,
    scene: Rc<RefCell<SceneGraph>>,
    scheduler: Rc<RefCell<Scheduler>>,
    save_store: Rc<RefCell<Box<dyn SaveStore>>>,
    /// Weak references to live `RawTex`/`LayerRawTex` Squirrel instances for per-frame
    /// `onProcess()` dispatch (`sgre_steam.exe` `0x14005df00` / `0x140291d90`).
    raw_tex_hooks: Rc<RefCell<Vec<(u64, Value)>>>,
    script_args: Vec<String>,
    booted: bool,
    root_thread_id: Option<ThreadId>,
}

impl Host {
    /// Constructs a new [`Host`] with all M2LIB native classes, globals, scheduler, PSB bridge,
    /// backup manager, and expression evaluator registered in the Squirrel VM.
    pub fn new(
        config: HostConfig,
        archive_provider: Box<dyn ArchiveProvider>,
        save_store: Box<dyn SaveStore>,
    ) -> Self {
        let mut vfs_inner = Vfs::new(archive_provider, config.seed);
        vfs_inner.set_cache_limit(config.vfs_cache_limit_bytes);
        let vfs = Rc::new(RefCell::new(vfs_inner));

        let mut scene_inner = SceneGraph::new(
            config.width,
            config.height,
            config.language,
            config.steam_os,
        );
        scene_inner.headless_movie_duration_ms = config.headless_movie_duration_ms;
        scene_inner.external_movie_clock = config.external_movie_clock;
        let scene = Rc::new(RefCell::new(scene_inner));

        let scheduler = Rc::new(RefCell::new(Scheduler::new()));
        let save_store_rc: Rc<RefCell<Box<dyn SaveStore>>> = Rc::new(RefCell::new(save_store));
        let raw_tex_hooks: Rc<RefCell<Vec<(u64, Value)>>> = Rc::new(RefCell::new(Vec::new()));

        let mut vm = Vm::new();

        // Capture Squirrel `print(...)` / `errprint(...)` output into the headless scene log.
        {
            let sc = Rc::clone(&scene);
            vm.set_print_handler(move |text| {
                let trimmed = text.trim_end_matches(['\r', '\n']);
                if !trimmed.is_empty() {
                    tracing::debug!(target: "m2_host::sq", "{trimmed}");
                }
                sc.borrow_mut().print_log.push(text.to_owned());
            });
        }

        // Register subsystems in dependency order matching `sgre_steam.exe` (`0x140045390` / `0x14023b5b0`).
        eval::register_eval_builtins(&mut vm);
        let object_cls = native::register_object_class(&mut vm, Rc::clone(&scheduler));
        let psb_classes = psb_bridge::register_psb_classes(&mut vm, Rc::clone(&vfs));
        scheduler::register_scheduler(&mut vm, Rc::clone(&scheduler));
        backup::register_backup_classes(&mut vm, Rc::clone(&save_store_rc), psb_classes.clone());
        native::register_all_natives(
            &mut vm,
            Rc::clone(&scene),
            Rc::clone(&vfs),
            psb_classes,
            Rc::clone(&raw_tex_hooks),
        );
        native::attach_object_base_to_native_classes(&vm, &object_cls);

        Self {
            vm,
            vfs,
            scene,
            scheduler,
            save_store: save_store_rc,
            raw_tex_hooks,
            script_args: config.script_args,
            booted: false,
            root_thread_id: None,
        }
    }

    /// Mounts the bootstrap `script/` archive (`script_info.psb.m` + `script_body.bin`) and starts
    /// `script/main.nut` on the cooperative scheduler, reproducing `sgre_steam.exe` `sub_140048590`.
    ///
    /// Executes the initial boot tick so `main.nut` starts running immediately.
    ///
    /// # Errors
    /// Returns an error if the script archive cannot be mounted or spawning `script/main.nut` fails.
    pub fn boot(&mut self) -> Result<SceneSnapshot> {
        if !self.booted {
            self.vfs.borrow_mut().mount_archive(
                "script/",
                "script_info.psb.m",
                "script_body.bin",
                1,
            )?;
            let args: Vec<Value> = self
                .script_args
                .iter()
                .map(|s| Value::string(s.as_str()))
                .collect();
            let tid = self
                .scheduler
                .borrow_mut()
                .spawn_script("script/main.nut", args)?;
            self.root_thread_id = Some(tid);
            self.booted = true;
        }
        self.step(FrameInput::default())
    }

    /// Boots an arbitrary script path already available in the mounted VFS (useful for unit tests
    /// or alternate entry points).
    ///
    /// # Errors
    /// Returns an error if spawning or stepping the script fails.
    pub fn boot_script(&mut self, script_path: &str, args: Vec<Value>) -> Result<SceneSnapshot> {
        let tid = self
            .scheduler
            .borrow_mut()
            .spawn_script(script_path, args)?;
        self.root_thread_id = Some(tid);
        self.booted = true;
        self.step(FrameInput::default())
    }

    /// Advances the host runtime by one 60 Hz frame with the supplied user [`FrameInput`].
    ///
    /// Updates edge-triggered input state, advances tweens, playing motions, E-motes, and headless
    /// movies, ticks the cooperative Squirrel thread scheduler, and returns a [`SceneSnapshot`].
    ///
    /// # Errors
    /// Returns an error if the Squirrel VM encounters an unrecoverable host failure.
    pub fn step(&mut self, input: FrameInput) -> Result<SceneSnapshot> {
        {
            let mut sc = self.scene.borrow_mut();
            sc.input.update(input);
            sc.advance_frame(1.0, FRAME_MS_60HZ);
        }
        Scheduler::step(&self.scheduler, &mut self.vm, &self.vfs, 1)?;
        self.dispatch_raw_tex_on_process();
        Ok(self.scene.borrow().snapshot())
    }

    /// Dispatches per-frame `onProcess()` callbacks on live `RawTex` and `LayerRawTex` Squirrel
    /// instances (`sgre_steam.exe` `MyMRawTex::slot_6` @ `0x14005df00`, `0x140291d90`), enabling
    /// scripts like `LayerMovieDecoder.onProcess()` to call `MovieDecoder.drawTo(this)` every frame.
    fn dispatch_raw_tex_on_process(&mut self) {
        let live: Vec<Value> = {
            let sc = self.scene.borrow();
            let mut hooks = self.raw_tex_hooks.borrow_mut();
            let mut out = Vec::new();
            hooks.retain(|(id, weak)| {
                if !sc.layers.contains_key(id) {
                    return false;
                }
                let real = weak.real_val();
                if matches!(real, Value::Null) {
                    return false;
                }
                out.push(real);
                true
            });
            out
        };
        if live.is_empty() {
            return;
        }
        let key = Value::string("onProcess");
        for inst in live {
            if let Ok(Some(func)) = self.vm.get_property(&inst, &key)
                && matches!(func, Value::Closure(_) | Value::NativeClosure(_))
            {
                if let Err(e) = self.vm.call_value(&func, inst, &[]) {
                    tracing::debug!("RawTex::onProcess failed: {e}");
                }
            }
        }
    }

    /// Returns a snapshot of the current headless scene graph without advancing a frame.
    pub fn snapshot(&self) -> SceneSnapshot {
        self.scene.borrow().snapshot()
    }

    /// Reads a virtual file from the mounted VFS into a shared immutable [`Arc<[u8]>`].
    ///
    /// # Errors
    /// Returns [`HostError::FileNotFound`] if the file does not exist in any mounted archive or
    /// loose data directory.
    pub fn read_vfs_file(&self, path: &str) -> Result<Arc<[u8]>> {
        self.vfs.borrow_mut().read_file(path)
    }

    /// Opens a loose (unarchived) file relative to the data root as a portable seekable stream
    /// (such as `movie/*.webm`), returning `Ok(None)` if absent.
    ///
    /// # Errors
    /// Returns an error on unexpected I/O failure.
    pub fn open_raw_stream(&self, rel_path: &str) -> Result<Option<Box<dyn ReadSeek>>> {
        self.vfs.borrow().open_raw_stream(rel_path)
    }

    /// Returns the local filesystem data root directory if backed by [`FsArchiveProvider`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn archive_root(&self) -> Option<std::path::PathBuf> {
        self.vfs
            .borrow()
            .archive_root()
            .map(std::path::Path::to_path_buf)
    }

    /// Drains all queued audio commands emitted by `Sound` since the previous call so `m2-audio`
    /// consumes each command exactly once.
    pub fn drain_sound_commands(&mut self) -> Vec<SoundCommand> {
        self.scene.borrow_mut().drain_sound_commands()
    }

    /// Drains all discrete [`HostEvent`]s emitted since the previous call.
    pub fn drain_events(&mut self) -> Vec<HostEvent> {
        self.scene.borrow_mut().drain_events()
    }

    /// Feeds real external WebM playback state back into [`SceneGraph::movies`].
    pub fn sync_movie_state(
        &mut self,
        id: u64,
        elapsed_ms: f64,
        duration_ms: f64,
        playing: bool,
        finished: bool,
    ) {
        self.scene
            .borrow_mut()
            .sync_movie_state(id, elapsed_ms, duration_ms, playing, finished);
    }

    /// Feeds real-time voice RMS amplitude (`0.0..=1.0`) from `m2-audio` for a voice handle.
    pub fn set_voice_level(&mut self, handle: i32, rms: f32) {
        self.scene.borrow_mut().set_voice_level(handle, rms);
    }

    /// Feeds real-time lip-sync RMS amplitude (`0.0..=1.0`) into active E-mote characters.
    pub fn set_lip_sync_level(&mut self, rms: f32) {
        self.scene.borrow_mut().set_lip_sync_level(rms);
    }

    /// Returns the number of active (non-finished) cooperative Squirrel threads.
    pub fn active_thread_count(&self) -> usize {
        self.scheduler.borrow().active_thread_count()
    }

    /// Returns the current global scheduler tick (`getCurrentTick()`).
    pub fn current_tick(&self) -> i32 {
        self.scheduler.borrow().current_tick()
    }

    /// Returns the list of currently mounted archives in the VFS.
    pub fn mounted_archives(&self) -> Vec<MountInfo> {
        self.vfs.borrow().mounts()
    }

    /// Returns captured Squirrel `print()` / `errprint()` output lines.
    pub fn print_log(&self) -> Vec<String> {
        self.scene.borrow().print_log.clone()
    }

    /// Returns captured dialogue / rendered text entries.
    pub fn dialogue_log(&self) -> Vec<String> {
        self.scene.borrow().dialogue_log.clone()
    }

    /// Returns any runtime errors recorded from Squirrel threads.
    pub fn thread_errors(&self) -> Vec<String> {
        self.scheduler.borrow().thread_errors.clone()
    }

    /// Returns active thread labels and statuses for diagnostics.
    pub fn thread_summaries(&self) -> Vec<(u64, ThreadStatus, String)> {
        self.scheduler.borrow().thread_summaries()
    }

    /// Returns active thread stack traces for diagnostics.
    pub fn thread_traces(&mut self) -> Vec<(u64, ThreadStatus, String, Vec<String>)> {
        self.scheduler.borrow().thread_traces(&mut self.vm)
    }

    /// Reads a global variable from the Squirrel root table.
    pub fn vm_global(&self, name: &str) -> Option<Value> {
        self.vm.get_global(name)
    }

    /// Provides mutable access to the underlying Squirrel VM (e.g. for custom host bindings or tests).
    pub fn vm_mut(&mut self) -> &mut Vm {
        &mut self.vm
    }

    /// Provides shared access to the VFS for inspecting or manually mounting archives.
    pub fn vfs(&self) -> &Rc<RefCell<Vfs>> {
        &self.vfs
    }

    /// Provides shared access to the headless [`SceneGraph`].
    pub fn scene(&self) -> &Rc<RefCell<SceneGraph>> {
        &self.scene
    }

    /// Provides mutable borrowed access to the headless [`SceneGraph`].
    pub fn scene_mut(&mut self) -> RefMut<'_, SceneGraph> {
        self.scene.borrow_mut()
    }

    /// Provides shared access to the [`SaveStore`].
    pub fn save_store(&self) -> &Rc<RefCell<Box<dyn SaveStore>>> {
        &self.save_store
    }

    /// Returns whether the game requested application exit (`System.exit()`).
    pub fn exit_requested(&self) -> bool {
        self.scene.borrow().exit_requested
    }
}
