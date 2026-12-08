# sgre-rs

Open-source Rust multiplatform runtime (PC, Web/WASM, Android) for M2LIB / E-mote / Squirrel 2.2.4 visual novels, targeting STEINS;GATE RE:BOOT (`SGRE`).

## Ground truth & rules

- `sgre_steam.exe` (x64, `M2LIB_SPEC_WIND3D11`, `Squirrel 2.2.4 stable`) and the real game files (`SGRE_DIR`, e.g. `G:\SteamLibrary\steamapps\common\SGRE`) are ground truth. Document binary addresses (`0x140...`) whenever reverse-engineering engine behavior.
- Never commit copyrighted game assets, translated script texts, icons, proprietary binaries, or personal hosting info. Integration tests read the user's local Steam copy via `SGRE_DIR` and skip cleanly when unset.
- Never execute `sgre_steam.exe` or modify files inside `SGRE_DIR`.
- Always build/test on Windows through Git Bash `./x.sh` (e.g. `./x.sh test --workspace`, `./x.sh clippy --workspace --all-targets -- -D warnings`, `./x.sh fmt --check`).
- Always check `wasm32-unknown-unknown` and `aarch64-linux-android` targets for portable crates (`m2-archive`, `m2-squirrel`, `m2-media`, `m2-host`).
- Write the most efficient code possible (disk, memory, CPU) from the first version: zero-copy parsing where practical, reusable scratch buffers, bounded caches, no unnecessary allocations in hot loops.

## Verified engine facts (`sgre_steam.exe`)

- **Archive encryption (`mzs\0` / `mdf\0`)**:
  - `sub_140048590` -> `sub_1404d8570(key, 0x83)` (key length `131` bytes).
  - Header: 4-byte magic `"mzs\0"` (Zstd) or `"mdf\0"` (zlib) + `u32 LE` uncompressed size.
  - KDF: `MD5(global_key + basename.to_ascii_lowercase())` -> 4 `u32 LE` -> MT19937 `init_by_array` -> 131 bytes (LE u32 words, twist before tempering).
  - Payload `[8..]` XORed cyclically with `key[i % 131]`, then decompressed to exact `uncomp_size`.
  - `*_info.psb.m` is an `mzs\0`-wrapped PSB v3 with `file_info: { name -> [offset, size] }` and `expire_suffix_list`. Entry key in `*_body.bin` uses `name + suffix` unless `name` already ends with `.m`.
- **Video encryption (`movie/*.webm`, 85 files)**:
  - `MkvFileReader` (`sub_1400f6740`, `sub_1400f62b0`, `0x1400f6a70`): same KDF (`MD5(global_key + basename.to_ascii_lowercase())` -> MT19937) generating `0x1000` (4096) bytes, XORed in place at `file_offset % 4096` (no header, instant seek).
  - All 85 decrypted files are standard Matroska/WebM (`1A 45 DF A3`), VP9 1920x1080 (25 with Opus 48 kHz stereo, 60 silent).
- **Scripts (`script_body.bin`, 72 `.nut.m` files)**:
  - Compiled Squirrel 2.2.4 bytecode (`0xFAFA`, `"RIQS"`, `sizeof(SQChar) = 1` UTF-8, 32-bit `SQInteger`, 32-bit `SQFloat`, `"PART"`/`"TAIL"`), 3 902 functions, 140 726 instructions, 59 distinct opcodes.
- **Audio**:
  - `proton/sound` (672 entries) and `proton/voice` (14 475 entries) are plain PSB v3 (`id='sound_archive'`) using exclusively MS-ADPCM (`0x0002`, 4-bit) and PCM (`0x0001`, 16-bit) — zero xWMA!
- **Images (`image_body.bin`, 769 entries) & Motions (`motion_body.bin`, 137 entries)**:
  - PSB v4 (`chunks` + `extra_chunks`), tiled power-of-2 textures in `BC7`, `L8`, `A8`.
