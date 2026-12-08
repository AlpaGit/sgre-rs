// Dedicated ES Module Web Worker running the Rust/WASM sgre-web engine on an OffscreenCanvas.
// Uses FileReaderSync for multi-GB local files and synchronous Range XHR for HTTP 206 streaming,
// keeping 32-bit WASM memory lean and the main UI thread 100% responsive.

import initWasm, {
  WasmRuntime,
  decrypt_mkv_chunk,
  derive_mkv_key,
  extract_seed_from_exe,
  init_panic_hook,
} from "./pkg/sgre_web.js";

const STREAM_DECRYPT_CHUNK = 4 * 1024 * 1024; // 4 MiB chunk for encrypted WebM -> Blob

self.addEventListener("error", (ev) => {
  const msg = ev.message || (ev.error && String(ev.error)) || "Erreur interne Worker";
  self.postMessage({ type: "error", message: msg });
});

self.addEventListener("unhandledrejection", (ev) => {
  const reason = ev.reason;
  const msg =
    reason && typeof reason === "object" && reason.message
      ? reason.message
      : String(reason || "Promise rejetee dans le Worker");
  self.postMessage({ type: "error", message: msg });
});

let wasmReady = false;
let runtime = null;
let running = false;
let lastTimestamp = 0;
let rafHandle = null;
let audioPort = null;

// Lightweight FPS / telemetry accumulator
let telemetryFrames = 0;
let telemetryLastTime = 0;

async function ensureWasm() {
  if (!wasmReady) {
    await initWasm();
    init_panic_hook();
    wasmReady = true;
  }
}

function scheduleNextFrame() {
  if (!running) return;
  if (typeof self.requestAnimationFrame === "function") {
    rafHandle = self.requestAnimationFrame(onFrame);
  } else {
    rafHandle = self.setTimeout(() => onFrame(performance.now()), 16);
  }
}

function cancelNextFrame() {
  if (rafHandle === null) return;
  if (typeof self.cancelAnimationFrame === "function") {
    self.cancelAnimationFrame(rafHandle);
  } else {
    self.clearTimeout(rafHandle);
  }
  rafHandle = null;
}

function onFrame(now) {
  if (!running || !runtime) return;

  const dtMs = lastTimestamp > 0 ? Math.min(Math.max(now - lastTimestamp, 0), 100) : 16.6667;
  lastTimestamp = now;

  try {
    const statusJson = runtime.tick_and_render(dtMs);
    const status = JSON.parse(statusJson);

    if (status.movies && status.movies.length > 0) {
      self.postMessage({ type: "movies", directives: status.movies });
    }

    if (status.saves_dirty) {
      const opsJson = runtime.drain_save_ops_json();
      self.postMessage({ type: "save-ops", opsJson });
    }

    telemetryFrames += 1;
    if (now - telemetryLastTime >= 500) {
      const fps = Math.round((telemetryFrames * 1000) / Math.max(now - telemetryLastTime, 1));
      telemetryFrames = 0;
      telemetryLastTime = now;
      self.postMessage({
        type: "telemetry",
        fps,
        drawCalls: status.draw_calls,
        vramMib: status.vram_mib,
        voices: status.voices,
      });
    }

    if (status.exit) {
      stopRuntime();
      self.postMessage({ type: "exited" });
      return;
    }
  } catch (err) {
    stopRuntime();
    self.postMessage({ type: "error", message: String(err) });
    return;
  }

  scheduleNextFrame();
}

function stopRuntime(closeAudioPort = true) {
  running = false;
  cancelNextFrame();
  if (runtime) {
    try {
      const opsJson = runtime.drain_save_ops_json();
      if (opsJson && opsJson !== "[]") {
        self.postMessage({ type: "save-ops", opsJson });
      }
      runtime.free();
    } catch (_) {
      // Ignore double-free on error teardown.
    }
    runtime = null;
  }
  if (closeAudioPort && audioPort) {
    try {
      audioPort.close();
    } catch (_) {}
    audioPort = null;
  }
}

function renderAudioChunk(frames) {
  const sampleCount = Math.max(256, frames | 0) * 2;
  const buf = new Float32Array(sampleCount);
  if (runtime) {
    runtime.render_audio_f32(buf);
  }
  return buf;
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (!msg) return;

  try {
    switch (msg.type) {
      case "init-wasm": {
        await ensureWasm();
        self.postMessage({ type: "wasm-ready" });
        break;
      }

      case "extract-seed": {
        await ensureWasm();
        const reader = new FileReaderSync();
        const ab = reader.readAsArrayBuffer(msg.file);
        const seed = extract_seed_from_exe(new Uint8Array(ab));
        self.postMessage({ type: "seed-result", requestId: msg.requestId, seed });
        break;
      }

      case "decrypt-mkv-blob": {
        await ensureWasm();
        const key = derive_mkv_key(msg.seed, msg.relPath);
        const file = msg.file;
        const total = file.size;
        const reader = new FileReaderSync();
        const parts = [];
        let offset = 0;
        // Stream-decrypt in 4 MiB slices so a 274 MB WebM never consumes 274 MB of WASM heap.
        while (offset < total) {
          const end = Math.min(offset + STREAM_DECRYPT_CHUNK, total);
          const ab = reader.readAsArrayBuffer(file.slice(offset, end));
          const chunk = new Uint8Array(ab);
          decrypt_mkv_chunk(key, offset, chunk);
          parts.push(chunk);
          offset = end;
        }
        const blob = new Blob(parts, { type: "video/webm" });
        self.postMessage({
          type: "mkv-blob-result",
          requestId: msg.requestId,
          movieId: msg.movieId,
          blob,
        });
        break;
      }

      case "boot": {
        const forceWebgl2 = Boolean(msg.forceWebgl2);
        self.postMessage({
          type: "progress",
          stage: "wasm",
          pct: 93,
          text: "Chargement du module WebAssembly...",
        });
        await ensureWasm();
        // Keep the AudioWorklet MessagePort established right before `boot` alive.
        stopRuntime(false);

        const localFiles = msg.localFiles instanceof Map ? msg.localFiles : new Map();
        const httpRanges = msg.httpRanges instanceof Map ? msg.httpRanges : new Map();
        const preloaded = msg.preloaded instanceof Map ? msg.preloaded : new Map();

        self.postMessage({
          type: "progress",
          stage: "gpu",
          pct: 95,
          text: forceWebgl2
            ? "Initialisation GPU (WebGL2)..."
            : "Initialisation GPU (WebGPU / WebGL2)...",
        });
        runtime = await WasmRuntime.create_offscreen(
          msg.canvas,
          msg.width,
          msg.height,
          msg.seed,
          msg.language,
          msg.sampleRate,
          localFiles,
          httpRanges,
          preloaded,
          msg.initialSavesJson || "",
          forceWebgl2
        );

        runtime.set_user_volume(typeof msg.volume === "number" ? msg.volume : 0.85);
        runtime.set_user_muted(Boolean(msg.muted));

        const backendInfo = runtime.backend_info();
        const actualSampleRate = runtime.audio_sample_rate();

        running = true;
        lastTimestamp = performance.now();
        telemetryLastTime = lastTimestamp;
        telemetryFrames = 0;

        self.postMessage({ type: "ready", backendInfo, sampleRate: actualSampleRate });
        scheduleNextFrame();
        break;
      }

      case "audio-port": {
        audioPort = msg.port;
        audioPort.onmessage = (aEv) => {
          const req = aEv.data;
          if (!req || req.type !== "need") return;
          const pcm = renderAudioChunk(req.frames || 2048);
          audioPort.postMessage({ type: "pcm", buffer: pcm.buffer }, [pcm.buffer]);
        };
        break;
      }

      case "audio-pull": {
        const pcm = renderAudioChunk(msg.frames || 2048);
        self.postMessage({ type: "audio-pcm", buffer: pcm.buffer }, [pcm.buffer]);
        break;
      }

      case "resize": {
        if (runtime) runtime.resize(msg.width, msg.height);
        break;
      }

      case "key": {
        if (runtime) runtime.on_key_code(msg.code, msg.pressed);
        break;
      }

      case "mouse-move": {
        if (runtime) runtime.on_mouse_move(msg.x, msg.y);
        break;
      }

      case "mouse-button": {
        if (runtime) runtime.on_mouse_button(msg.button, msg.pressed);
        break;
      }

      case "mouse-wheel": {
        if (runtime) runtime.on_mouse_wheel(msg.delta);
        break;
      }

      case "gamepad": {
        if (runtime) {
          runtime.on_gamepad_state(msg.buttons, msg.lx, msg.ly, msg.rx, msg.ry);
        }
        break;
      }

      case "touch-tap": {
        if (runtime) runtime.on_touch_tap(msg.x, msg.y);
        break;
      }

      case "touch-two": {
        if (runtime) runtime.on_touch_two_finger();
        break;
      }

      case "touch-swipe-up": {
        if (runtime) runtime.on_touch_swipe_up();
        break;
      }

      case "touch-swipe-down": {
        if (runtime) runtime.on_touch_swipe_down();
        break;
      }

      case "vbtn": {
        if (runtime) runtime.set_virtual_button(msg.mask, msg.pressed);
        break;
      }

      case "blur": {
        if (runtime) runtime.clear_held_inputs();
        break;
      }

      case "volume": {
        if (runtime) runtime.set_user_volume(msg.volume);
        break;
      }

      case "mute": {
        if (runtime) runtime.set_user_muted(msg.muted);
        break;
      }

      case "movie-frame": {
        if (runtime) {
          if (msg.rgbaBuffer) {
            runtime.upload_movie_rgba8(
              msg.id,
              msg.path || "",
              msg.width,
              msg.height,
              new Uint8Array(msg.rgbaBuffer)
            );
          }
          runtime.sync_movie_state(
            msg.id,
            msg.elapsedMs,
            msg.durationMs,
            msg.playing,
            msg.finished
          );
        }
        break;
      }

      case "movie-state": {
        if (runtime) {
          runtime.sync_movie_state(
            msg.id,
            msg.elapsedMs,
            msg.durationMs,
            msg.playing,
            msg.finished
          );
        }
        break;
      }

      case "movie-remove": {
        if (runtime) runtime.remove_movie(msg.id);
        break;
      }

      case "export-saves": {
        const json = runtime ? runtime.export_saves_json() : "";
        self.postMessage({ type: "export-saves-result", requestId: msg.requestId, json });
        break;
      }

      case "import-saves": {
        if (!runtime) {
          self.postMessage({
            type: "import-saves-result",
            requestId: msg.requestId,
            error: "Runtime non demarre",
          });
          break;
        }
        const count = runtime.import_saves_json(msg.json);
        const opsJson = runtime.drain_save_ops_json();
        self.postMessage({ type: "save-ops", opsJson });
        self.postMessage({ type: "import-saves-result", requestId: msg.requestId, count });
        break;
      }

      case "stop": {
        stopRuntime();
        self.postMessage({ type: "stopped" });
        break;
      }

      default:
        break;
    }
  } catch (err) {
    if (msg.requestId !== undefined) {
      self.postMessage({
        type: "request-error",
        requestId: msg.requestId,
        message: String(err),
      });
    } else {
      self.postMessage({ type: "error", message: String(err) });
    }
  }
};
