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
| `m2-render` | Portable `wgpu` 24 compositor (`#![forbid(unsafe_code)]`, direct hardware BC7 with software RGBA8 fallback, `L8`/`A8` `R8Unorm`, 256 MiB VRAM LRU cache, 16-level alpha-tested stencil masks, 4 blend modes, YUV420p video shader, bitmap + OTF/TTF text with ruby/edge/shadow, offscreen capture) | PC, WASM, Android |
| `sgre-app` | Playable PC desktop application (`winit` + `wgpu` + `cpal` + streaming WebM VP9/Opus via `ffmpeg` + atomic disk saves + keyboard/mouse input + headless `--capture-dir` mode) | PC |
| `sgre-web` | WebAssembly frontend (`wasm-bindgen` + WebGPU/WebGL2 + WebAudio + `<video>` WebM + IndexedDB saves + Worker `FileReaderSync` local folder mode or HTTP 206 Range streaming mode) | Web/WASM |
| `sgre-android` | Native Android `arm64-v8a` APK (`android-activity` + `wgpu` Vulkan/GLES + direct `libaaudio.so` + hardware `libmediandk.so` VP9/Opus + HTTPS 206 Range streaming with 512 MiB disk LRU cache + touch controls) | Android |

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

## Building for Web (WebAssembly)

```sh
./web/build.sh
python -m http.server 8080 --directory web
```

Open `http://localhost:8080/` and pick your local Steam `SGRE` folder (runs 100% locally in the browser with sliced Worker reads), or host a private `/pack/manifest.json` alongside `web/` for direct HTTP 206 Range streaming.

## Building for Android (APK)

Requires the Android SDK (`build-tools`, platform), NDK, JDK, and `rustup target add aarch64-linux-android`:

```sh
# Optional: extract launcher icon from your local Steam copy and/or configure a private streaming pack URL
SGRE_GAME_DIR="/path/to/SGRE" bash android/build.sh
# Outputs target/android/sgre.apk (arm64-v8a, 16 KiB aligned, signed)
```

## Building and testing the workspace

On Windows (Git Bash), use `./x.sh` so Cargo resolves the MSVC toolchain and Android NDK cleanly:

```sh
./x.sh fmt --check
./x.sh clippy --workspace --all-targets -- -D warnings
./x.sh test --workspace
```

Cross-compilation checks:

```sh
./x.sh clippy -p m2-archive -p m2-squirrel -p m2-media -p m2-motion -p m2-audio -p m2-host -p m2-render -p sgre-web --target wasm32-unknown-unknown -- -D warnings
./x.sh clippy -p m2-archive -p m2-squirrel -p m2-media -p m2-motion -p m2-audio -p m2-host -p m2-render -p sgre-android --target aarch64-linux-android -- -D warnings
```

### Local integration tests (optional)

Integration tests against a local Steam installation skip cleanly when `SGRE_DIR` is unset. To run them against your own copy (read-only, never modifying or executing the game binary):

```sh
SGRE_DIR="/path/to/STEINS;GATE REBOOT" ./x.sh test --workspace
```

## License

ISC License. See [LICENSE](LICENSE).
