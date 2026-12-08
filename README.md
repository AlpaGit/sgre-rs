# sgre-rs

Open-source pure-Rust multiplatform runtime (PC, Web/WASM, Android) for M2LIB / E-mote 3.03 / Squirrel 2.2.4 visual novels, targeting **STEINS;GATE RE:BOOT** (`SGRE`).

> **Note:** This repository contains engine code only. It does **not** include any game assets, scripts, fonts, audio, video, proprietary binaries, or decryption keys. Running the runtime or the local integration tests requires your own legally purchased Steam copy of STEINS;GATE RE:BOOT.

## Workspace layout

| Crate | Purpose | Targets |
| --- | --- | --- |
| `m2-archive` | M2 archive crypto (`mzs\0` / `mdf\0`), seekable WebM stream decryptor (`MkvDecryptReader`), zero-copy PSB v2-v4 reader, `*_info.psb.m` / `*_body.bin` archive reader | PC, WASM, Android |
| `m2-squirrel` | Squirrel 2.2.4 bytecode loader, disassembler, VM, cooperative thread state, metamethods, and stdlib | PC, WASM, Android |
| `m2-media` | Pure-Rust PSB v4 tiled image decoder (`BC7`, `L8`, `A8`), streaming MS-ADPCM and PCM audio decoder with sample-accurate loops and RMS lip-sync, OTF/TTF and PSB bitmap fonts, WebM demuxer | PC, WASM, Android |
| `m2-motion` | Pure-Rust 2D `MMotion` engine and E-mote 3.03 rig evaluator (hierarchical transforms, bicubic 4x4 Bezier FFD meshes, selectors, stencil/clip masks, reusable `DrawList`) | PC, WASM, Android |
| `m2-host` | Portable headless M2LIB host runtime (VFS, PSB bridge, `@` expression evaluator, cooperative scheduler, binary save/backup store, native classes, scene graph) | PC, WASM, Android |

## Current status

- **Milestone 1 (Complete):** `m2-archive`, `m2-squirrel`, and `m2-media` decode and validate all real SGRE archives, 72 compiled scripts, 769 images, 672 sounds, 200+ voice samples, 12 fonts, and 85 WebM videos.
- **Milestone 2 (Complete):** `m2-motion` parses and evaluates all 137 files in `motion_body.bin` (97 UI/BG/CG motions and 40 E-mote 3.03 rigs), and `m2-host` boots the real `script/main.nut` to the title screen, starts a new game, plays the prologue movies, autosaves, and renders the opening prologue dialogue lines with zero Squirrel exceptions.
- **Milestone 3 (In progress):** Real-time 48 kHz audio mixer (`m2-audio`), E-mote 3.03 live dynamics (Velvety physics, blinking, lip-sync, differential timelines), interactive `m2-host` upgrades, and `wgpu` rendering frontend (`m2-render` / `sgre-app`) for PC, WebAssembly, and Android.

## Building and testing

On Windows (Git Bash), use `./x.sh` so Cargo resolves the MSVC toolchain and Android NDK cleanly:

```sh
./x.sh fmt --check
./x.sh clippy --workspace --all-targets -- -D warnings
./x.sh test --workspace
```

On Linux or macOS, standard `cargo` commands work directly:

```sh
cargo test --workspace
```

Cross-compilation checks for portable crates:

```sh
./x.sh clippy -p m2-archive -p m2-squirrel -p m2-media -p m2-motion -p m2-host --target wasm32-unknown-unknown -- -D warnings
./x.sh clippy -p m2-archive -p m2-squirrel -p m2-media -p m2-motion -p m2-host --target aarch64-linux-android -- -D warnings
```

### Local integration tests (optional)

Integration tests against a local Steam installation skip cleanly when `SGRE_DIR` is unset. To run them against your own copy (read-only, never modifying or executing the game binary):

```sh
SGRE_DIR="/path/to/STEINS;GATE REBOOT" ./x.sh test --workspace
```

## License

ISC License. See [LICENSE](LICENSE).
