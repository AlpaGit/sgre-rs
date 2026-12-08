//! Portable WebM movie directive diffing and streaming chunk decryption helpers.
//!
//! In the browser, hardware VP9 + Opus decoding is performed by an offscreen `<video>` element on
//! the main thread. This module diffs `SceneGraph::movies` each frame into compact directives
//! (`Start`, `Update`, `Stop`) and provides chunk-wise [`MkvDecryptKey`] decryption so multi-100MB
//! `.webm` files never occupy WASM linear memory all at once.

use std::collections::HashMap;

use m2_archive::{MKV_KEY_LEN, MkvDecryptKey};
use m2_host::SceneGraph;

use crate::save_store::push_json_string;

/// Tracked state of a movie node synchronized with the browser `<video>` manager.
#[derive(Debug, Clone, PartialEq)]
struct TrackedMovie {
    path: String,
    paused: bool,
    looping: bool,
    volume: f32,
}

/// Command sent from the WASM runtime to the browser `<video>` manager.
#[derive(Debug, Clone, PartialEq)]
pub enum MovieDirective {
    Start {
        id: u64,
        path: String,
        looping: bool,
        volume: f32,
    },
    Update {
        id: u64,
        paused: bool,
        looping: bool,
        volume: f32,
    },
    Stop {
        id: u64,
    },
}

/// Diffs `SceneGraph::movies` across frames to emit minimal browser `<video>` directives.
#[derive(Debug, Default)]
pub struct MovieTracker {
    active: HashMap<u64, TrackedMovie>,
    // Reused scratch buffer for stale movie IDs to avoid per-frame allocations.
    stale_ids: Vec<u64>,
}

impl MovieTracker {
    /// Creates an empty [`MovieTracker`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Computes all [`MovieDirective`]s needed to synchronize the browser `<video>` elements with
    /// `scene.movies`.
    pub fn diff_scene(&mut self, scene: &SceneGraph, out: &mut Vec<MovieDirective>) {
        out.clear();
        self.stale_ids.clear();

        for &id in self.active.keys() {
            let still_playing = scene
                .movies
                .get(&id)
                .is_some_and(|m| m.playing && !m.path.is_empty());
            if !still_playing {
                self.stale_ids.push(id);
            }
        }
        // Sort stale IDs for deterministic directive ordering.
        self.stale_ids.sort_unstable();
        for &id in &self.stale_ids {
            self.active.remove(&id);
            out.push(MovieDirective::Stop { id });
        }

        for mv in scene.movies.values() {
            if !mv.playing || mv.path.is_empty() {
                continue;
            }
            let vol = mv.volume.clamp(0.0, 1.0);
            match self.active.get_mut(&mv.id) {
                Some(prev) if prev.path == mv.path => {
                    if prev.paused != mv.paused
                        || prev.looping != mv.looping
                        || (prev.volume - vol).abs() > 0.005
                    {
                        prev.paused = mv.paused;
                        prev.looping = mv.looping;
                        prev.volume = vol;
                        out.push(MovieDirective::Update {
                            id: mv.id,
                            paused: mv.paused,
                            looping: mv.looping,
                            volume: vol,
                        });
                    }
                }
                _ => {
                    self.active.insert(
                        mv.id,
                        TrackedMovie {
                            path: mv.path.clone(),
                            paused: mv.paused,
                            looping: mv.looping,
                            volume: vol,
                        },
                    );
                    out.push(MovieDirective::Start {
                        id: mv.id,
                        path: mv.path.clone(),
                        looping: mv.looping,
                        volume: vol,
                    });
                }
            }
        }
    }

    /// Returns the number of currently tracked playing movies.
    #[inline]
    pub fn active_count(&self) -> usize {
        self.active.len()
    }
}

/// Serializes a slice of [`MovieDirective`]s into compact JSON for the browser worker bridge.
pub fn directives_to_json(directives: &[MovieDirective], out: &mut String) {
    out.push('[');
    for (idx, d) in directives.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        match d {
            MovieDirective::Start {
                id,
                path,
                looping,
                volume,
            } => {
                use std::fmt::Write;
                let _ = write!(out, "{{\"op\":\"start\",\"id\":{id},\"path\":");
                push_json_string(out, path);
                let _ = write!(out, ",\"loop\":{looping},\"volume\":{volume:.4}}}");
            }
            MovieDirective::Update {
                id,
                paused,
                looping,
                volume,
            } => {
                use std::fmt::Write;
                let _ = write!(
                    out,
                    "{{\"op\":\"update\",\"id\":{id},\"paused\":{paused},\"loop\":{looping},\"volume\":{volume:.4}}}"
                );
            }
            MovieDirective::Stop { id } => {
                use std::fmt::Write;
                let _ = write!(out, "{{\"op\":\"stop\",\"id\":{id}}}");
            }
        }
    }
    out.push(']');
}

/// Derives the 4096-byte cyclic XOR key for an encrypted `movie/*.webm` file.
pub fn derive_mkv_key_bytes(seed: &str, filename: &str) -> [u8; MKV_KEY_LEN] {
    *MkvDecryptKey::new(seed, filename).as_bytes()
}

/// Decrypts `chunk` in place using a pre-derived 4096-byte key starting at `file_offset`.
///
/// Returns `false` if `key.len() != MKV_KEY_LEN`.
pub fn decrypt_mkv_chunk_in_place(key: &[u8], file_offset: u64, chunk: &mut [u8]) -> bool {
    if key.len() != MKV_KEY_LEN {
        return false;
    }
    let key_mask = MKV_KEY_LEN - 1;
    let mut key_pos = (file_offset as usize) & key_mask;
    let mut remaining = chunk;
    while !remaining.is_empty() {
        let n = remaining.len().min(MKV_KEY_LEN - key_pos);
        let (head, tail) = remaining.split_at_mut(n);
        let ks = &key[key_pos..key_pos + n];
        for (b, &k) in head.iter_mut().zip(ks) {
            *b ^= k;
        }
        remaining = tail;
        key_pos = (key_pos + n) & key_mask;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use m2_host::MovieNode;

    #[test]
    fn chunk_decryption_matches_mkv_decrypt_key() {
        let seed = "UnitTestSeed";
        let name = "movie/sg_titlebg.webm";
        let key_bytes = derive_mkv_key_bytes(seed, name);
        let ref_key = MkvDecryptKey::new(seed, name);

        let plain: Vec<u8> = (0..10_000u32).map(|i| (i * 19 + 3) as u8).collect();
        let mut enc = plain.clone();
        ref_key.decrypt_at(0, &mut enc);

        // Decrypt in two misaligned chunks straddling 4096-byte ring boundaries.
        assert!(decrypt_mkv_chunk_in_place(&key_bytes, 0, &mut enc[..5003]));
        assert!(decrypt_mkv_chunk_in_place(
            &key_bytes,
            5003,
            &mut enc[5003..]
        ));
        assert_eq!(enc, plain);
        assert!(!decrypt_mkv_chunk_in_place(&[0u8; 16], 0, &mut enc));
    }

    #[test]
    fn movie_tracker_emits_start_update_and_stop() {
        let mut scene = SceneGraph::new(1920, 1080, String::from("en"), true);
        let mut tracker = MovieTracker::new();
        let mut dirs = Vec::new();

        scene.movies.insert(
            7,
            MovieNode {
                id: 7,
                owner_id: Some(1),
                layer_id: None,
                priority: 0,
                resource_path: String::from("movie/sg_titlebg.webm"),
                path: String::from("movie/sg_titlebg.webm"),
                playing: true,
                paused: false,
                looping: true,
                elapsed_ms: 0.0,
                duration_ms: 0.0,
                volume: 0.8,
                x: 0.0,
                y: 0.0,
                scale_x: 1.0,
                scale_y: 1.0,
                rot: 0.0,
                width: 1920,
                height: 1080,
                use_alpha: false,
                visible: true,
                opacity: 1.0,
                drawn_to_layer: false,
            },
        );

        tracker.diff_scene(&scene, &mut dirs);
        assert_eq!(
            dirs,
            vec![MovieDirective::Start {
                id: 7,
                path: String::from("movie/sg_titlebg.webm"),
                looping: true,
                volume: 0.8,
            }]
        );

        // Steady frame emits nothing.
        tracker.diff_scene(&scene, &mut dirs);
        assert!(dirs.is_empty());

        // Pause emits Update.
        scene.movies.get_mut(&7).unwrap().paused = true;
        tracker.diff_scene(&scene, &mut dirs);
        assert_eq!(
            dirs,
            vec![MovieDirective::Update {
                id: 7,
                paused: true,
                looping: true,
                volume: 0.8,
            }]
        );

        // Stop emits Stop.
        scene.movies.get_mut(&7).unwrap().playing = false;
        tracker.diff_scene(&scene, &mut dirs);
        assert_eq!(dirs, vec![MovieDirective::Stop { id: 7 }]);
        assert_eq!(tracker.active_count(), 0);
    }
}
