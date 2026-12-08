//! Android APK runtime for STEINS;GATE RE:BOOT (`sgre-android`).
//!
//! Portable modules (`manifest`, `cache`, `http_vfs`, `save_store`, `input`, `yuv`, `audio`,
//! `video`) compile and run unit tests on native desktop targets as well as
//! `aarch64-linux-android`. Android-only `NativeActivity` entry point (`android_main`) and
//! `libmediandk.so` hardware VP9/Opus bindings are cleanly gated behind `#[cfg(target_os = "android")]`.

pub mod audio;
pub mod cache;
pub mod http_vfs;
pub mod input;
pub mod manifest;
pub mod save_store;
pub mod video;
pub mod yuv;

#[cfg(target_os = "android")]
mod android_app;
#[cfg(target_os = "android")]
mod mediandk;

#[cfg(target_os = "android")]
pub use android_app::android_main;
