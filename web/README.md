# STEINS;GATE RE:BOOT Web Runtime (`sgre-web`)

Pure-Rust WebAssembly port of `sgre-rs` running M2LIB, E-mote, Squirrel 2.2.4, `m2-render` (WebGPU with automatic WebGL2 fallback), and `m2-audio` (48 kHz stereo WebAudio) directly in modern browsers (Chrome, Edge, Firefox, Safari).

Zero game assets, keys, or proprietary binaries are bundled in this repository.

## Build

Prerequisites:
- `rustup target add wasm32-unknown-unknown`
- `wasm-bindgen-cli` matching the workspace `wasm-bindgen` version (`cargo install wasm-bindgen-cli`)
- Optional: `wasm-opt` (from Binaryen) for smaller `.wasm` size

```sh
./web/build.sh
```

This compiles `crates/sgre-web` in `--release` mode and generates `web/pkg/` (gitignored).

## Run Locally (Local Steam Folder Mode)

Serve `web/` over any static HTTP server (ES modules and Web Workers require HTTP, not `file://`):

```sh
python -m http.server 8080 --directory web
```

Open `http://localhost:8080/`, select your local Steam `SGRE` folder (`showDirectoryPicker` on Chromium or directory input fallback on Firefox/Safari), and play 100% locally in your browser.

Memory architecture:
- Multi-gigabyte `*_body.bin` archives (`image_body.bin` 2.26 GB, `proton/voice_body.bin` 1.59 GB, `motion_body.bin` 933 MB) are **never** loaded into WASM memory.
- The WASM runtime runs in a dedicated Web Worker (`web/worker.js`) rendering onto an `OffscreenCanvas` and reading only the exact requested entry slices on demand via `File.slice()` + `FileReaderSync`.
- Encrypted `movie/*.webm` files are stream-decrypted in 4 MiB chunks into a browser `Blob` and decoded natively with hardware VP9/Opus via HTML5 `<video>`.
- Saves persist locally in IndexedDB (with `localStorage` fallback) and can be exported/imported as JSON.

## Self-Hosted Streaming Mode (`/pack/manifest.json`)

If you host a private pack on your own server under `/pack/` (or pass `?pack=<url>`), `app.js` detects `/pack/manifest.json` (`cache: "no-cache"`) automatically and switches to Streaming mode:

```json
{
  "version": "short-sha256",
  "seed": "optional-archive-seed-on-private-host-only",
  "archives": {
    "script": { "info": "script_info.psb.m", "body": "script_body.bin", "body_size": 615424, "sha256": "..." },
    "config": { "info": "config_info.psb.m", "body": "config_body.bin", "body_size": 423445, "sha256": "..." },
    "font": { "info": "font_info.psb.m", "body": "font_body.bin", "body_size": 91942866, "sha256": "..." },
    "image": { "info": "image_info.psb.m", "body": "image_body.bin", "body_size": 2256039796, "sha256": "..." },
    "motion": { "info": "motion_info.psb.m", "body": "motion_body.bin", "body_size": 932684513, "sha256": "..." },
    "scenario": { "info": "scenario_info.psb.m", "body": "scenario_body.bin", "body_size": 26243290, "sha256": "..." },
    "proton/sound": { "info": "proton/sound_info.psb.m", "body": "proton/sound_body.bin", "body_size": 755212753, "sha256": "..." },
    "proton/voice": { "info": "proton/voice_info.psb.m", "body": "proton/voice_body.bin", "body_size": 1592930312, "sha256": "..." }
  },
  "movies": {
    "movie/sg_titlebg.webm": { "path": "movie/sg_titlebg.webm", "decrypted": true, "size": 234734338 }
  }
}
```

How streaming works:
- Small archives (`<= 32 MiB`, including `*_info.psb.m`, `script`, `config`, `scenario`) are preloaded once and cached with `?v=<sha256>` in the Cache API.
- Large archives (`image`, `motion`, `font`, `proton/sound`, `proton/voice`) are streamed entry-by-entry on demand via HTTP `Range: bytes=start-end` (HTTP 206).
- Movies marked `"decrypted": true` stream directly into HTML5 `<video>` via native HTTP 206 byte-range requests.
- If `/sgre.apk` responds HTTP 200 to `HEAD /sgre.apk`, a discrete Android APK download button appears on the launch screen.
- All assets and scripts are self-contained with zero external CDN dependencies, so `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` work cleanly without blocked subresources.
