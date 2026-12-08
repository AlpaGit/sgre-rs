# sgre-rs

Open-source pure-Rust multiplatform runtime (PC, Web/WASM, Android) for M2LIB / E-mote 3.03 / Squirrel 2.2.4 visual novels, targeting **STEINS;GATE RE:BOOT** (`SGRE`).

> **Note:** This repository contains engine code only. It does **not** include any game assets, scripts, fonts, audio, video, proprietary binaries, or decryption keys. Running the runtime or the local integration tests requires your own legally purchased Steam copy of STEINS;GATE RE:BOOT.

## Workspace layout

| Crate | Purpose | Targets |
| --- | --- | --- |
| `m2-archive` | M2 archive crypto (`mzs\0` / `mdf\0`), seekable WebM stream decryptor (`MkvDecryptReader`), zero-copy PSB v2-v4 reader, `*_info.psb.m` / `*_body.bin` archive reader | PC, WASM, Android |
| `m2-squirrel` | Squirrel 2.2.4 bytecode loader, disassembler, VM, cooperative thread state, metamethods, and stdlib | PC, WASM, Android |
| `m2-media` | Pure-Rust PSB v4 tiled image decoder (`BC7`, `L8`, `A8`), streaming MS-ADPCM and PCM audio decoder with sample-accurate loops and RMS lip-sync, OTF/TTF and PSB bitmap fonts, WebM demuxer | PC, WASM, Android |
| `m2-motion` | Pure-Rust 2D `MMotion` engine and full E-mote 3.03 rig evaluator (hierarchical transforms, bicubic 4x4 Bezier FFD meshes, differential timelines, blinking, lip-sync, traveling wind, all 6 Velvety physics solvers, reusable `DrawList`) | PC, WASM, Android |
| `m2-audio` | Pure-Rust 48 kHz real-time streaming audio mixer (`#![forbid(unsafe_code)]`, 64 voices, Hermite resampling, sample-accurate loops, anti-click fades, lock-free RMS telemetry, SPSC external PCM stream for WebM/Opus audio) | PC, WASM, Android |
| `m2-host` | Portable headless M2LIB host runtime (VFS, PSB bridge, `@` expression evaluator, cooperative scheduler, binary save/backup store, 60 Hz tweens, live `m2-motion` hit-testing, `m2-media` font metrics, native classes, scene graph) | PC, WASM, Android |
| `m2-render` | Portable `wgpu` 24 compositor (`#![forbid(unsafe_code)]`, direct hardware BC7 with software RGBA8 fallback, `L8`/`A8` `R8Unorm`, 256 MiB VRAM LRU cache, stencil masks, 4 blend modes, YUV420p video shader, bitmap + OTF/TTF text with ruby/edge/shadow, offscreen capture) | PC, WASM, Android |
| `sgre-app` | Playable PC desktop application (`winit` + `wgpu` + `cpal` + streaming WebM VP9/Opus via `ffmpeg` + atomic disk saves + keyboard/mouse input + headless `--capture-dir` mode) | PC |

## Current status

- **Milestone 1 (Complete):** `m2-archive`, `m2-squirrel`, and `m2-media` decode and validate all real SGRE archives, 72 compiled scripts, 769 images, 672 sounds, 200+ voice samples, 12 fonts, and 85 WebM videos.
- **Milestone 2 (Complete):** `m2-motion` (Phase 1 + Phase 2 live E-mote 3.03 dynamics and Velvety physics) and `m2-host` run the real `script/main.nut` through title screen, New Game, prologue movies, autosave, and prologue dialogue with zero Squirrel exceptions.
- **Milestone 3 (Playable PC complete, Web & Android next):** `m2-audio`, `m2-render`, and `sgre-app` render and play STEINS;GATE RE:BOOT end-to-end on PC in 1080p with real audio, streaming WebM video, E-mote characters, dialogue rendering, disk saves, and mouse/keyboard input.

## Running on PC

```sh
# Auto-detects Steam install or uses SGRE_DIR / --game-dir
./x.sh run --release -p sgre-app

# Explicit game directory and save directory
./x.sh run --release -p sgre-app -- --game-dir "/path/to/SGRE" --save-dir "./saves"

# Headless 1080p verification capture (no window opened)
./x.sh run --release -p sgre-app -- --capture-dir target/captures
```

Controls:
- `Enter` / `Z` / `Space`: OK (A)
- `Escape` / `X` / `Backspace`: Cancel (B)
- Arrow keys / `WASD`: D-Pad
- `Tab` / `Right Ctrl`: Skip (R), `B` / `PageUp`: Backlog (L), `M` / `I`: Menu (Start), `C`: Phone (Y)
- `F11` / `Alt+Enter`: Fullscreen
- Mouse: hover, click, and wheel mapped to 1920x1080 virtual coordinates

## Building and testing

On Windows (Git Bash), use `./x.sh` so Cargo resolves the MSVC toolchain and Android NDK cleanly:

```sh
./x.sh fmt --check
./x.sh clippy --workspace --all-targets -- -D warnings
./x.sh test --workspace
```

Cross-compilation checks for all 7 portable crates:

```sh
./x.sh clippy -p m2-archive -p m2-squirrel -p m2-media -p m2-motion -p m2-audio -p m2-host -p m2-render --target wasm32-unknown-unknown -- -D warnings
./x.sh clippy -p m2-archive -p m2-squirrel -p m2-media -p m2-motion -p m2-audio -p m2-host -p m2-render --target aarch64-linux-android -- -D warnings
```

### Local integration tests (optional)

Integration tests against a local Steam installation skip cleanly when `SGRE_DIR` is unset. To run them against your own copy (read-only, never modifying or executing the game binary):

```sh
SGRE_DIR="/path/to/STEINS;GATE REBOOT" ./x.sh test --workspace
```

## License

ISC License. See [LICENSE](LICENSE).
