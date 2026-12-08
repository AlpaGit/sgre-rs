//! WebAssembly runtime (`sgre-web`) for STEINS;GATE RE:BOOT (`SGRE`).
//!
//! Portable pure-Rust modules ([`audio`], [`input`], [`save_store`], [`seed`], [`video`]) compile
//! and run unit tests on both native targets and `wasm32-unknown-unknown`. Browser bindings
//! ([`wasm_vfs`], [`wasm_runtime`]) are compiled on `wasm32` and expose the `wasm-bindgen` API
//! consumed by `web/worker.js` and `web/app.js`.

#![forbid(unsafe_code)]

pub mod audio;
pub mod input;
pub mod save_store;
pub mod seed;
pub mod video;

#[cfg(target_arch = "wasm32")]
pub mod wasm_runtime;
#[cfg(target_arch = "wasm32")]
pub mod wasm_vfs;

pub use crate::audio::WebAudioBridge;
pub use crate::input::WebInputState;
pub use crate::save_store::{
    SAVE_EXPORT_FORMAT, SaveImportError, SaveOp, SharedWebSaveStore, WebSaveStore,
};
pub use crate::seed::{
    ByteSliceSpec, DEFAULT_STREAM_CHUNK_BYTES, HttpRangeDecision, LARGE_HTTP_200_REJECT_BYTES,
    LARGE_HTTP_RANGE_PRIME_BYTES, MAX_SLICE_BYTES, SeedError, classify_http_range_response,
    extract_seed_from_exe_bytes, normalize_web_data_path, parse_content_range_bounds,
    should_prime_http_range,
};
pub use crate::video::{
    MovieDirective, MovieTracker, decrypt_mkv_chunk_in_place, derive_mkv_key_bytes,
    directives_to_json,
};
