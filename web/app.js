// STEINS;GATE RE:BOOT Web Runtime Controller (sgre-rs)
// Coordinates:
// - Hosted streaming pack detection (/pack/manifest.json or ?pack=<url>) + auto-updates + APK check
// - Local Steam folder picker (showDirectoryPicker + webkitdirectory fallback), 100% local
// - Dedicated Worker (OffscreenCanvas + FileReaderSync / HTTP 206 Range + WASM Host/Renderer/Mixer)
// - WebAudio AudioWorkletNode (direct Worker->Worklet MessagePort) + ScriptProcessorNode fallback
// - Hardware HTML5 <video> WebM playback (direct HTTP 206 when decrypted, streaming MKV decrypt locally)
// - IndexedDB + localStorage persistent saves with JSON export/import
// - Full keyboard, mouse, Gamepad API, and mobile touch gesture support

const SAVE_FORMAT = "sgre-web-saves-v1";
const IDB_NAME = "sgre-web-saves";
const IDB_STORE = "blobs";
const LS_SAVE_KEY = "sgre-web-saves-v1-fallback";
const LS_PREFS_KEY = "sgre-web-prefs-v1";
const PACK_CACHE_NAME = "sgre-pack-v1";
const PRELOAD_BODY_MAX_BYTES = 32 * 1024 * 1024; // Preload <= 32 MiB archives (script, config, scenario)
const LARGE_ARCHIVE_PRIME_BYTES = 256 * 1024 * 1024; // Prime >= 256 MiB archives with HEAD before Range
const UPDATE_CHECK_INTERVAL_MS = 5 * 60 * 1000;
const VIDEO_CAPTURE_MAX_W = 1280;
const VIDEO_CAPTURE_MAX_H = 720;
const MAX_CANVAS_W = 2560;
const MAX_CANVAS_H = 1440;
const BOOT_GPU_TIMEOUT_MS = 10000;
const BOOT_FALLBACK_TIMEOUT_MS = 15000;

// ============================================================================
// DOM elements
// ============================================================================

const el = {
  updateBanner: document.getElementById("update-banner"),
  updateBannerText: document.getElementById("update-banner-text"),
  updateReloadBtn: document.getElementById("update-reload-btn"),
  updateDismissBtn: document.getElementById("update-dismiss-btn"),

  launcher: document.getElementById("launcher"),
  probePanel: document.getElementById("probe-panel"),
  streamingPanel: document.getElementById("streaming-panel"),
  localPanel: document.getElementById("local-panel"),

  streamVersionBadge: document.getElementById("stream-version-badge"),
  streamSeedRow: document.getElementById("stream-seed-row"),
  streamSeedInput: document.getElementById("stream-seed-input"),
  streamLangSelect: document.getElementById("stream-lang-select"),
  streamPlayBtn: document.getElementById("stream-play-btn"),
  apkDownloadBtn: document.getElementById("apk-download-btn"),
  switchToLocalBtn: document.getElementById("switch-to-local-btn"),

  switchToStreamBtn: document.getElementById("switch-to-stream-btn"),
  pickDirBtn: document.getElementById("pick-dir-btn"),
  pickFallbackBtn: document.getElementById("pick-fallback-btn"),
  dirInputFallback: document.getElementById("dir-input-fallback"),
  localSummary: document.getElementById("local-summary"),
  summaryArchives: document.getElementById("summary-archives"),
  summaryMovies: document.getElementById("summary-movies"),
  summarySeed: document.getElementById("summary-seed"),
  localSeedInput: document.getElementById("local-seed-input"),
  localLangSelect: document.getElementById("local-lang-select"),
  localPlayBtn: document.getElementById("local-play-btn"),

  statusBox: document.getElementById("status-box"),
  statusText: document.getElementById("status-text"),
  statusPct: document.getElementById("status-pct"),
  statusBar: document.getElementById("status-bar"),
  errorBox: document.getElementById("error-box"),

  launcherExportSaves: document.getElementById("launcher-export-saves"),
  launcherImportSaves: document.getElementById("launcher-import-saves"),
  saveImportInput: document.getElementById("save-import-input"),

  stage: document.getElementById("stage"),
  gameCanvas: document.getElementById("game-canvas"),
  hudBar: document.getElementById("hud-bar"),
  hudTelemetry: document.getElementById("hud-telemetry"),
  hudMuteBtn: document.getElementById("hud-mute-btn"),
  iconVolOn: document.getElementById("icon-vol-on"),
  iconVolOff: document.getElementById("icon-vol-off"),
  hudVolume: document.getElementById("hud-volume"),
  hudTouchToggle: document.getElementById("hud-touch-toggle"),
  hudExportSaves: document.getElementById("hud-export-saves"),
  hudImportSaves: document.getElementById("hud-import-saves"),
  hudFullscreenBtn: document.getElementById("hud-fullscreen-btn"),
  hudExitBtn: document.getElementById("hud-exit-btn"),
  touchHud: document.getElementById("touch-hud"),
  stageToast: document.getElementById("stage-toast"),
  videoSink: document.getElementById("video-sink"),
};

// ============================================================================
// Application state
// ============================================================================

const state = {
  mode: "local", // "streaming" | "local"
  packBaseUrl: "/pack",
  packManifest: null,
  packVersion: null,
  updateTimer: null,

  // Local folder state (zero bytes loaded for multi-GB files)
  localFiles: new Map(), // normalized data relPath -> File
  localExeFile: null,
  localExtractedSeed: "",

  // Active session state
  worker: null,
  running: false,
  booting: false,
  bootStage: "",
  bootPct: 92,
  bootForceWebgl2: false,
  bootWatchdogTimer: null,
  bootSession: null,
  backendInfo: "",
  activeSeed: "",
  pendingRequests: new Map(),
  nextRequestId: 1,

  // Preferences
  volume: 0.85,
  muted: false,
  language: "en",

  // Audio state
  audioCtx: null,
  workletNode: null,
  scriptNode: null,
  scriptRingL: null,
  scriptRingR: null,
  scriptReadPos: 0,
  scriptWritePos: 0,
  scriptAvailable: 0,
  scriptPullPending: false,

  // Video state: movieId -> { video, path, objectUrl, canvas, ctx, lastTime, finishedSent, baseVolume }
  activeMovies: new Map(),
  videoPool: [],
  videoRafId: null,

  // Gamepad polling
  gamepadRafId: null,
  lastGamepadSig: "",

  // Resize observer
  resizeObserver: null,
  canvasWidth: 1280,
  canvasHeight: 720,
  toastTimer: null,
};

// ============================================================================
// Utilities & Preferences
// ============================================================================

function loadPrefs() {
  try {
    const raw = localStorage.getItem(LS_PREFS_KEY);
    if (!raw) return;
    const p = JSON.parse(raw);
    if (typeof p.volume === "number" && Number.isFinite(p.volume)) {
      state.volume = Math.max(0, Math.min(1, p.volume));
    }
    if (typeof p.muted === "boolean") state.muted = p.muted;
    if (p.language === "en" || p.language === "ja") state.language = p.language;
  } catch (_) {}
}

function savePrefs() {
  try {
    localStorage.setItem(
      LS_PREFS_KEY,
      JSON.stringify({
        volume: state.volume,
        muted: state.muted,
        language: state.language,
      })
    );
  } catch (_) {}
}

function normalizeDataPath(raw) {
  let s = String(raw || "")
    .replace(/\\/g, "/")
    .replace(/\/+/g, "/")
    .replace(/^\/+/, "")
    .replace(/^\.\//, "");
  const lower = s.toLowerCase();
  const idx = lower.indexOf("wind3d11data/");
  if (idx >= 0) {
    return lower.slice(idx + "wind3d11data/".length);
  }
  return lower;
}

function resolvePackBaseUrl() {
  const params = new URLSearchParams(window.location.search);
  const custom = params.get("pack");
  if (custom) {
    try {
      const parsed = new URL(custom, window.location.href);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return parsed.href.replace(/\/+$/, "");
      }
    } catch (_) {}
  }
  return new URL("./pack", window.location.href).href.replace(/\/+$/, "");
}

function buildVersionedUrl(baseUrl, relPath, versionTag) {
  const cleanRel = String(relPath).replace(/^\/+/, "");
  const url = new URL(`${baseUrl}/${cleanRel}`, window.location.href);
  if (versionTag) {
    url.searchParams.set("v", String(versionTag));
  }
  return url.href;
}

function isCrossOriginUrl(url) {
  try {
    return new URL(url, window.location.href).origin !== window.location.origin;
  } catch (_) {
    return false;
  }
}

function setStatus(text, pct = null) {
  el.statusBox.classList.remove("hidden");
  el.statusText.textContent = text;
  if (typeof pct === "number" && Number.isFinite(pct)) {
    const clamped = Math.max(0, Math.min(100, Math.round(pct)));
    el.statusPct.textContent = `${clamped}%`;
    el.statusBar.style.width = `${clamped}%`;
  } else {
    el.statusPct.textContent = "";
    el.statusBar.style.width = "35%";
  }
}

function clearStatus() {
  el.statusBox.classList.add("hidden");
}

function showError(msg) {
  el.errorBox.textContent = msg;
  el.errorBox.classList.remove("hidden");
}

function clearError() {
  el.errorBox.classList.add("hidden");
  el.errorBox.textContent = "";
}

function showStageToast(text) {
  el.stageToast.textContent = text;
  el.stageToast.classList.remove("hidden");
  if (state.toastTimer) clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => {
    el.stageToast.classList.add("hidden");
  }, 2600);
}

// ============================================================================
// Persistent Save Store (IndexedDB primary + localStorage fallback)
// ============================================================================

function openSavesDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB unavailable"));
      return;
    }
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE, { keyPath: "key" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error("IndexedDB open error"));
  });
}

async function loadAllSavedEntries() {
  try {
    const db = await openSavesDb();
    const entries = await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).getAll();
      req.onsuccess = () => resolve(req.result || []);
      req.onerror = () => reject(req.error);
    });
    db.close();
    return entries.map((e) => ({
      segment: e.segment,
      file_id: e.file_id,
      data_b64: e.data_b64,
    }));
  } catch (_) {
    try {
      const raw = localStorage.getItem(LS_SAVE_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed.entries) ? parsed.entries : [];
    } catch (_) {
      return [];
    }
  }
}

async function exportSavesFromBrowserStorage() {
  const entries = await loadAllSavedEntries();
  return JSON.stringify({ format: SAVE_FORMAT, entries });
}

async function applySaveOpsToBrowserStorage(opsJson) {
  let ops;
  try {
    ops = JSON.parse(opsJson);
  } catch (_) {
    return;
  }
  if (!Array.isArray(ops) || ops.length === 0) return;

  try {
    const db = await openSavesDb();
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      const store = tx.objectStore(IDB_STORE);
      for (const op of ops) {
        const key = `${op.segment}\u0000${op.file_id}`;
        if (op.op === "put") {
          store.put({
            key,
            segment: op.segment,
            file_id: op.file_id,
            data_b64: op.data_b64,
          });
        } else if (op.op === "delete") {
          store.delete(key);
        }
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch (_) {
    // Fallback to localStorage
    try {
      const existing = await loadAllSavedEntries();
      const map = new Map();
      for (const e of existing) {
        map.set(`${e.segment}\u0000${e.file_id}`, e);
      }
      for (const op of ops) {
        const key = `${op.segment}\u0000${op.file_id}`;
        if (op.op === "put") {
          map.set(key, {
            segment: op.segment,
            file_id: op.file_id,
            data_b64: op.data_b64,
          });
        } else if (op.op === "delete") {
          map.delete(key);
        }
      }
      localStorage.setItem(
        LS_SAVE_KEY,
        JSON.stringify({ format: SAVE_FORMAT, entries: Array.from(map.values()) })
      );
    } catch (_) {}
  }
}

async function importSavesIntoBrowserStorage(jsonText) {
  const parsed = JSON.parse(jsonText);
  if (!parsed || parsed.format !== SAVE_FORMAT || !Array.isArray(parsed.entries)) {
    throw new Error(`Format de sauvegarde invalide (attendu ${SAVE_FORMAT})`);
  }
  const ops = parsed.entries.map((e) => ({
    op: "put",
    segment: String(e.segment || ""),
    file_id: String(e.file_id || ""),
    data_b64: String(e.data_b64 || ""),
  }));
  await applySaveOpsToBrowserStorage(JSON.stringify(ops));
  return ops.length;
}

function downloadJsonFile(filename, jsonText) {
  const blob = new Blob([jsonText], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ============================================================================
// Worker RPC & Lifecycle
// ============================================================================

function ensureWorker() {
  if (state.worker) return state.worker;
  const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.onmessage = handleWorkerMessage;
  worker.onerror = (ev) => {
    const msg = ev.message || "Erreur inattendue dans le Web Worker";
    if (state.booting) {
      handleBootFailure(msg, false);
      return;
    }
    if (state.running) {
      teardownSession();
    }
    clearStatus();
    showError(msg);
  };
  worker.onmessageerror = () => {
    const msg = "Erreur de serialisation entre le thread principal et le Web Worker";
    if (state.booting) {
      handleBootFailure(msg, false);
      return;
    }
    if (state.running) {
      teardownSession();
    }
    clearStatus();
    showError(msg);
  };
  state.worker = worker;
  return worker;
}

function terminateWorker(reason = "Worker termine") {
  if (state.worker) {
    try {
      state.worker.terminate();
    } catch (_) {}
    state.worker = null;
  }
  for (const [, entry] of state.pendingRequests) {
    entry.reject(new Error(reason));
  }
  state.pendingRequests.clear();
}

function clearBootWatchdog() {
  if (state.bootWatchdogTimer !== null) {
    clearTimeout(state.bootWatchdogTimer);
    state.bootWatchdogTimer = null;
  }
}

function connectAudioWorkletToWorker(worker) {
  if (!state.workletNode || !worker) return;
  try {
    const channel = new MessageChannel();
    state.workletNode.port.postMessage({ type: "connect", port: channel.port1 }, [channel.port1]);
    worker.postMessage({ type: "audio-port", port: channel.port2 }, [channel.port2]);
  } catch (err) {
    console.warn("[sgre-web] failed to attach AudioWorklet port to Worker:", err);
  }
}

function workerRequest(payload, transfer = []) {
  const worker = ensureWorker();
  const requestId = state.nextRequestId++;
  return new Promise((resolve, reject) => {
    state.pendingRequests.set(requestId, { resolve, reject });
    worker.postMessage({ ...payload, requestId }, transfer);
  });
}

function resolvePending(requestId, value) {
  const entry = state.pendingRequests.get(requestId);
  if (!entry) return;
  state.pendingRequests.delete(requestId);
  entry.resolve(value);
}

function rejectPending(requestId, message) {
  const entry = state.pendingRequests.get(requestId);
  if (!entry) return;
  state.pendingRequests.delete(requestId);
  entry.reject(new Error(message));
}

function handleWorkerMessage(ev) {
  const msg = ev.data;
  if (!msg) return;

  switch (msg.type) {
    case "seed-result":
      resolvePending(msg.requestId, msg.seed);
      break;

    case "mkv-blob-result":
      resolvePending(msg.requestId, msg.blob);
      break;

    case "export-saves-result":
      resolvePending(msg.requestId, msg.json);
      break;

    case "import-saves-result":
      if (msg.error) {
        rejectPending(msg.requestId, msg.error);
      } else {
        resolvePending(msg.requestId, msg.count);
      }
      break;

    case "request-error":
      rejectPending(msg.requestId, msg.message);
      break;

    case "progress": {
      if (state.booting) {
        const prevStage = state.bootStage;
        if (msg.stage) state.bootStage = msg.stage;
        if (typeof msg.pct === "number") state.bootPct = msg.pct;
        if (msg.text) state.bootText = msg.text;
        setStatus(msg.text || "Initialisation...", msg.pct);
        // Once GPU init completes and we first enter `script/main.nut` (98%), extend the watchdog
        // once so script/archive boot has a full 15s window without triggering the 10s GPU fallback.
        if (msg.stage === "boot" && prevStage !== "boot") {
          armBootWatchdog(BOOT_FALLBACK_TIMEOUT_MS);
        }
      }
      break;
    }

    case "ready": {
      clearBootWatchdog();
      state.booting = false;
      state.bootSession = null;
      state.running = true;
      state.backendInfo = msg.backendInfo || "GPU";
      clearStatus();
      el.launcher.classList.add("hidden");
      el.stage.classList.remove("hidden");
      el.hudTelemetry.textContent = state.backendInfo;
      el.gameCanvas.focus();
      setupCanvasResizeObserver();
      startGamepadLoop();
      startVideoLoop();
      break;
    }

    case "telemetry": {
      el.hudTelemetry.textContent = `${state.backendInfo} | ${msg.fps} FPS | ${msg.vramMib} MiB`;
      break;
    }

    case "movies": {
      if (Array.isArray(msg.directives)) {
        for (const dir of msg.directives) {
          handleMovieDirective(dir);
        }
      }
      break;
    }

    case "save-ops": {
      if (msg.opsJson && msg.opsJson !== "[]") {
        applySaveOpsToBrowserStorage(msg.opsJson);
      }
      break;
    }

    case "audio-pcm": {
      // Fallback ScriptProcessorNode PCM feed
      state.scriptPullPending = false;
      if (msg.buffer && state.scriptRingL && state.scriptRingR) {
        const interleaved = new Float32Array(msg.buffer);
        const frames = (interleaved.length / 2) | 0;
        const cap = state.scriptRingL.length;
        const toWrite = Math.min(frames, cap - state.scriptAvailable);
        let w = state.scriptWritePos;
        for (let i = 0; i < toWrite; i++) {
          state.scriptRingL[w] = interleaved[i * 2];
          state.scriptRingR[w] = interleaved[i * 2 + 1];
          w = (w + 1) & (cap - 1);
        }
        state.scriptWritePos = w;
        state.scriptAvailable += toWrite;
      }
      break;
    }

    case "exited": {
      teardownSession();
      break;
    }

    case "error": {
      if (state.booting) {
        handleBootFailure(msg.message || "Erreur d'execution WASM", false);
        break;
      }
      teardownSession();
      clearStatus();
      showError(msg.message || "Erreur d'execution WASM");
      break;
    }

    default:
      break;
  }
}

// ============================================================================
// WebAudio (AudioWorkletNode direct port + ScriptProcessorNode fallback)
// ============================================================================

function primeMediaElementsFromGesture() {
  // Create/resume AudioContext synchronously inside the user click gesture before any `await`,
  // so strict browsers (Brave, Safari) never drop user-activation for audio or `<video>`.
  if (!state.audioCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) {
      try {
        state.audioCtx = new AudioCtx({ sampleRate: 48000, latencyHint: "interactive" });
      } catch (_) {}
    }
  }
  if (state.audioCtx && state.audioCtx.state === "suspended") {
    state.audioCtx.resume().catch(() => {});
  }
  // Pre-allocate a small pool of gesture-unlocked `<video>` elements reused across movies.
  while (state.videoPool.length < 2) {
    const v = document.createElement("video");
    v.playsInline = true;
    v.preload = "auto";
    v.muted = state.muted;
    el.videoSink.appendChild(v);
    try {
      v.load();
    } catch (_) {}
    state.videoPool.push(v);
  }
}

function acquireVideoElement() {
  while (state.videoPool.length > 0) {
    const v = state.videoPool.pop();
    if (v && v.isConnected) {
      return v;
    }
  }
  const v = document.createElement("video");
  v.playsInline = true;
  v.preload = "auto";
  el.videoSink.appendChild(v);
  return v;
}

function releaseVideoElement(video) {
  try {
    video.onended = null;
    video.pause();
    video.removeAttribute("src");
    video.removeAttribute("crossorigin");
    video.load();
  } catch (_) {}
  if (state.videoPool.length < 2 && video.isConnected) {
    state.videoPool.push(video);
  } else {
    try {
      video.remove();
    } catch (_) {}
  }
}

async function initWebAudio() {
  // Tear down any previous audio nodes while preserving the gesture-primed AudioContext.
  if (state.workletNode) {
    try {
      state.workletNode.disconnect();
    } catch (_) {}
    state.workletNode = null;
  }
  if (state.scriptNode) {
    try {
      state.scriptNode.disconnect();
    } catch (_) {}
    state.scriptNode = null;
  }

  let audioCtx = state.audioCtx;
  if (!audioCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      return 48000;
    }
    audioCtx = new AudioCtx({ sampleRate: 48000, latencyHint: "interactive" });
    state.audioCtx = audioCtx;
  }
  if (audioCtx.state === "suspended") {
    // Never block launch indefinitely if the browser defers AudioContext resume.
    await Promise.race([
      audioCtx.resume().catch(() => {}),
      new Promise((resolve) => setTimeout(resolve, 500)),
    ]);
  }

  const worker = ensureWorker();

  if (audioCtx.audioWorklet && typeof AudioWorkletNode !== "undefined") {
    try {
      await audioCtx.audioWorklet.addModule(new URL("./audio-worklet.js", import.meta.url));
      const workletNode = new AudioWorkletNode(audioCtx, "sgre-pcm-processor", {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2],
      });
      workletNode.connect(audioCtx.destination);
      state.workletNode = workletNode;
      connectAudioWorkletToWorker(worker);
      return Math.round(audioCtx.sampleRate || 48000);
    } catch (err) {
      console.warn("[sgre-web] AudioWorklet unavailable, falling back to ScriptProcessorNode:", err);
    }
  }

  // Fallback for non-secure HTTP LAN contexts where AudioWorklet is unavailable
  if (typeof audioCtx.createScriptProcessor === "function") {
    const RING = 16384;
    state.scriptRingL = new Float32Array(RING);
    state.scriptRingR = new Float32Array(RING);
    state.scriptReadPos = 0;
    state.scriptWritePos = 0;
    state.scriptAvailable = 0;
    state.scriptPullPending = false;

    const node = audioCtx.createScriptProcessor(2048, 0, 2);
    node.onaudioprocess = (ev) => {
      const outL = ev.outputBuffer.getChannelData(0);
      const outR = ev.outputBuffer.getChannelData(1);
      const n = outL.length;
      const take = Math.min(n, state.scriptAvailable);
      let r = state.scriptReadPos;
      for (let i = 0; i < take; i++) {
        outL[i] = state.scriptRingL[r];
        outR[i] = state.scriptRingR[r];
        r = (r + 1) & (RING - 1);
      }
      for (let i = take; i < n; i++) {
        outL[i] = 0;
        outR[i] = 0;
      }
      state.scriptReadPos = r;
      state.scriptAvailable -= take;

      if (state.scriptAvailable < 4096 && !state.scriptPullPending && state.worker && state.running) {
        state.scriptPullPending = true;
        state.worker.postMessage({ type: "audio-pull", frames: 2048 });
      }
    };
    node.connect(audioCtx.destination);
    state.scriptNode = node;
  }

  return Math.round(audioCtx.sampleRate || 48000);
}

function closeWebAudio() {
  if (state.workletNode) {
    try {
      state.workletNode.disconnect();
    } catch (_) {}
    state.workletNode = null;
  }
  if (state.scriptNode) {
    try {
      state.scriptNode.disconnect();
    } catch (_) {}
    state.scriptNode = null;
  }
  if (state.audioCtx) {
    try {
      state.audioCtx.close();
    } catch (_) {}
    state.audioCtx = null;
  }
}

// ============================================================================
// HTML5 <video> Hardware VP9/Opus Playback & Frame Upload
// ============================================================================

function findMovieEntryInManifest(relPath) {
  if (!state.packManifest || !state.packManifest.movies) return null;
  const norm = normalizeDataPath(relPath);
  const candidates = [norm, norm.startsWith("movie/") ? norm : `movie/${norm}`];
  for (const key of candidates) {
    if (Object.prototype.hasOwnProperty.call(state.packManifest.movies, key)) {
      return state.packManifest.movies[key];
    }
  }
  // Case-insensitive lookup fallback
  for (const [k, v] of Object.entries(state.packManifest.movies)) {
    const kn = normalizeDataPath(k);
    if (kn === norm || kn === `movie/${norm}`) {
      return v;
    }
  }
  return null;
}

function findLocalMovieFile(relPath) {
  const norm = normalizeDataPath(relPath);
  return state.localFiles.get(norm) || state.localFiles.get(`movie/${norm}`) || null;
}

async function handleMovieDirective(dir) {
  if (dir.op === "stop") {
    stopMovie(dir.id);
    return;
  }

  if (dir.op === "update") {
    const entry = state.activeMovies.get(dir.id);
    if (!entry) return;
    entry.baseVolume = typeof dir.volume === "number" ? dir.volume : 1.0;
    entry.userPaused = Boolean(dir.paused);
    entry.video.loop = Boolean(dir.loop);
    entry.video.volume = state.muted ? 0 : Math.max(0, Math.min(1, entry.baseVolume * state.volume));
    entry.video.muted = state.muted || entry.autoplayMuted;
    if (dir.paused && !entry.video.paused) {
      entry.video.pause();
    } else if (!dir.paused && entry.video.paused && !entry.video.ended) {
      entry.video.play().catch(() => {});
    }
    return;
  }

  if (dir.op === "start") {
    stopMovie(dir.id);

    const video = acquireVideoElement();
    video.playsInline = true;
    video.preload = "auto";
    video.loop = Boolean(dir.loop);
    const baseVolume = typeof dir.volume === "number" ? dir.volume : 1.0;
    video.volume = state.muted ? 0 : Math.max(0, Math.min(1, baseVolume * state.volume));
    video.muted = state.muted;

    const entry = {
      id: dir.id,
      path: dir.path,
      video,
      objectUrl: null,
      canvas: null,
      ctx: null,
      lastTime: -1,
      finishedSent: false,
      baseVolume,
      aborted: false,
      starting: true,
      autoplayMuted: false,
      userPaused: false,
    };
    state.activeMovies.set(dir.id, entry);

    video.onended = () => {
      if (entry.aborted || video.loop) return;
      entry.finishedSent = true;
      const durMs = Number.isFinite(video.duration) ? video.duration * 1000 : 0;
      if (state.worker) {
        state.worker.postMessage({
          type: "movie-state",
          id: dir.id,
          elapsedMs: durMs,
          durationMs: durMs,
          playing: false,
          finished: true,
        });
      }
    };

    try {
      let srcUrl = null;

      if (state.mode === "streaming") {
        const meta = findMovieEntryInManifest(dir.path);
        if (meta && meta.path) {
          const url = buildVersionedUrl(
            state.packBaseUrl,
            meta.path,
            meta.sha256 || state.packVersion
          );
          if (meta.decrypted === true) {
            if (isCrossOriginUrl(url)) {
              video.crossOrigin = "anonymous";
            }
            srcUrl = url;
          } else {
            // Encrypted remote video: fetch and decrypt in 4 MiB streaming chunks inside Worker.
            const resp = await fetch(url, { mode: isCrossOriginUrl(url) ? "cors" : "same-origin" });
            if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${dir.path}`);
            const encBlob = await resp.blob();
            const encFile = new File([encBlob], dir.path);
            const decBlob = await workerRequest({
              type: "decrypt-mkv-blob",
              movieId: dir.id,
              relPath: dir.path,
              seed: state.activeSeed,
              file: encFile,
            });
            if (entry.aborted) return;
            entry.objectUrl = URL.createObjectURL(decBlob);
            srcUrl = entry.objectUrl;
          }
        }
      } else {
        const localFile = findLocalMovieFile(dir.path);
        if (localFile) {
          const decBlob = await workerRequest({
            type: "decrypt-mkv-blob",
            movieId: dir.id,
            relPath: dir.path,
            seed: state.activeSeed,
            file: localFile,
          });
          if (entry.aborted) return;
          entry.objectUrl = URL.createObjectURL(decBlob);
          srcUrl = entry.objectUrl;
        }
      }

      if (!srcUrl) {
        // Movie missing: finish immediately so Squirrel scripts awaiting movie end never stall.
        if (state.worker) {
          state.worker.postMessage({
            type: "movie-state",
            id: dir.id,
            elapsedMs: 0,
            durationMs: 0,
            playing: false,
            finished: true,
          });
        }
        stopMovie(dir.id);
        return;
      }

      if (entry.aborted) return;
      video.src = srcUrl;
      try {
        await video.play();
      } catch (playErr) {
        if (!entry.aborted && !video.muted && playErr && playErr.name === "NotAllowedError") {
          // Browser autoplay policy blocked unmuted playback outside the gesture window:
          // start muted instead of aborting the video, and unmute on the next user gesture.
          video.muted = true;
          entry.autoplayMuted = true;
          await video.play();
        } else {
          throw playErr;
        }
      } finally {
        entry.starting = false;
      }
    } catch (err) {
      entry.starting = false;
      console.warn(`[sgre-web] movie playback fallback finish for '${dir.path}':`, err);
      if (!entry.aborted && state.worker) {
        state.worker.postMessage({
          type: "movie-state",
          id: dir.id,
          elapsedMs: 0,
          durationMs: 0,
          playing: false,
          finished: true,
        });
      }
      stopMovie(dir.id);
    }
  }
}

function stopMovie(id) {
  const entry = state.activeMovies.get(id);
  if (!entry) return;
  entry.aborted = true;
  state.activeMovies.delete(id);
  releaseVideoElement(entry.video);
  if (entry.objectUrl) {
    URL.revokeObjectURL(entry.objectUrl);
  }
}

function stopAllMovies() {
  for (const id of Array.from(state.activeMovies.keys())) {
    stopMovie(id);
  }
}

function startVideoLoop() {
  if (state.videoRafId !== null) cancelAnimationFrame(state.videoRafId);
  const pump = () => {
    if (!state.running) {
      state.videoRafId = null;
      return;
    }
    for (const entry of state.activeMovies.values()) {
      const v = entry.video;
      if (v.readyState < 2 || v.videoWidth === 0 || v.videoHeight === 0) continue;

      const curMs = v.currentTime * 1000;
      const durMs = Number.isFinite(v.duration) ? v.duration * 1000 : 0;
      const finished = !v.loop && (v.ended || entry.finishedSent);
      // Never report `playing: false` while startup/buffering is in progress so MovieTracker
      // does not prematurely abort the `<video>` before `play()` resolves.
      const playing = !finished && (entry.starting || !entry.userPaused);

      if (Math.abs(v.currentTime - entry.lastTime) > 0.001) {
        entry.lastTime = v.currentTime;
        const scale = Math.min(
          1,
          VIDEO_CAPTURE_MAX_W / v.videoWidth,
          VIDEO_CAPTURE_MAX_H / v.videoHeight
        );
        const cw = Math.max(2, (Math.round(v.videoWidth * scale) & ~1));
        const ch = Math.max(2, (Math.round(v.videoHeight * scale) & ~1));
        if (!entry.canvas || entry.canvas.width !== cw || entry.canvas.height !== ch) {
          entry.canvas = document.createElement("canvas");
          entry.canvas.width = cw;
          entry.canvas.height = ch;
          entry.ctx = entry.canvas.getContext("2d", { willReadFrequently: true });
        }
        if (entry.ctx && state.worker) {
          entry.ctx.drawImage(v, 0, 0, cw, ch);
          const imgData = entry.ctx.getImageData(0, 0, cw, ch);
          const buf = imgData.data.buffer;
          state.worker.postMessage(
            {
              type: "movie-frame",
              id: entry.id,
              path: entry.path,
              width: cw,
              height: ch,
              rgbaBuffer: buf,
              elapsedMs: curMs,
              durationMs: durMs,
              playing,
              finished,
            },
            [buf]
          );
        }
      } else if (state.worker) {
        state.worker.postMessage({
          type: "movie-state",
          id: entry.id,
          elapsedMs: curMs,
          durationMs: durMs,
          playing,
          finished,
        });
      }
    }
    state.videoRafId = requestAnimationFrame(pump);
  };
  state.videoRafId = requestAnimationFrame(pump);
}

function updateMovieVolumes() {
  for (const entry of state.activeMovies.values()) {
    entry.autoplayMuted = false;
    entry.video.muted = state.muted;
    entry.video.volume = state.muted
      ? 0
      : Math.max(0, Math.min(1, entry.baseVolume * state.volume));
  }
}

function unlockMediaAudio() {
  if (state.audioCtx && state.audioCtx.state === "suspended") {
    state.audioCtx.resume().catch(() => {});
  }
  for (const entry of state.activeMovies.values()) {
    if (entry.autoplayMuted) {
      entry.autoplayMuted = false;
      entry.video.muted = state.muted;
      entry.video.volume = state.muted
        ? 0
        : Math.max(0, Math.min(1, entry.baseVolume * state.volume));
    }
    if (!entry.userPaused && entry.video.paused && !entry.video.ended && entry.video.src) {
      entry.video.play().catch(() => {});
    }
  }
}

// ============================================================================
// Streaming Pack Detection, Cache API Preload & Auto-Update
// ============================================================================

async function probeHostedPack() {
  state.packBaseUrl = resolvePackBaseUrl();
  const manifestUrl = `${state.packBaseUrl}/manifest.json`;
  try {
    const resp = await fetch(manifestUrl, {
      cache: "no-cache",
      mode: isCrossOriginUrl(manifestUrl) ? "cors" : "same-origin",
    });
    if (resp.ok) {
      const manifest = await resp.json();
      if (manifest && manifest.archives && typeof manifest.archives === "object") {
        state.packManifest = manifest;
        state.packVersion = manifest.version || "dev";
        state.mode = "streaming";
        el.streamVersionBadge.textContent = `v${state.packVersion}`;
        if (!manifest.seed) {
          el.streamSeedRow.classList.remove("hidden");
        } else {
          el.streamSeedRow.classList.add("hidden");
        }
        el.switchToStreamBtn.classList.remove("hidden");
        showPanel("streaming");
        probeAndroidApk();
        startAutoUpdatePolling();
        return;
      }
    }
  } catch (_) {
    // 404 or offline: fall back silently to Local Steam Folder mode.
  }

  state.mode = "local";
  showPanel("local");
}

async function probeAndroidApk() {
  try {
    const resp = await fetch("/sgre.apk", { method: "HEAD", cache: "no-cache" });
    if (resp.ok) {
      el.apkDownloadBtn.classList.remove("hidden");
    }
  } catch (_) {}
}

function startAutoUpdatePolling() {
  if (state.updateTimer) clearInterval(state.updateTimer);
  const check = async () => {
    if (!state.packVersion) return;
    const manifestUrl = `${state.packBaseUrl}/manifest.json`;
    try {
      const resp = await fetch(manifestUrl, {
        cache: "no-cache",
        mode: isCrossOriginUrl(manifestUrl) ? "cors" : "same-origin",
      });
      if (!resp.ok) return;
      const latest = await resp.json();
      if (latest && latest.version && latest.version !== state.packVersion) {
        el.updateBannerText.textContent = `Nouvelle version du pack disponible (${latest.version}).`;
        el.updateBanner.classList.remove("hidden");
      }
    } catch (_) {}
  };
  state.updateTimer = setInterval(check, UPDATE_CHECK_INTERVAL_MS);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") {
      check();
    }
  });
}

async function fetchWithPackCache(url, cacheObj) {
  if (cacheObj) {
    try {
      const hit = await cacheObj.match(url);
      if (hit && hit.ok) {
        return new Uint8Array(await hit.arrayBuffer());
      }
    } catch (_) {}
  }
  const resp = await fetch(url, {
    mode: isCrossOriginUrl(url) ? "cors" : "same-origin",
  });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} lors du chargement de ${url}`);
  }
  if (cacheObj) {
    try {
      await cacheObj.put(url, resp.clone());
    } catch (_) {}
  }
  return new Uint8Array(await resp.arrayBuffer());
}

async function pruneStalePackCache(cacheObj, activeUrls) {
  if (!cacheObj) return;
  try {
    const keys = await cacheObj.keys();
    for (const req of keys) {
      if (!activeUrls.has(req.url)) {
        await cacheObj.delete(req);
      }
    }
  } catch (_) {}
}

async function prepareStreamingSession() {
  const manifest = state.packManifest;
  const seed = (manifest.seed || el.streamSeedInput.value || "").trim();
  if (!seed) {
    throw new Error("Veuillez saisir la graine d'archive requise pour ce pack.");
  }

  let cacheObj = null;
  if (typeof caches !== "undefined") {
    try {
      cacheObj = await caches.open(PACK_CACHE_NAME);
    } catch (_) {}
  }

  const preloaded = new Map();
  const httpRanges = new Map();
  const activeUrls = new Set();
  const toFetch = [];

  for (const [, entry] of Object.entries(manifest.archives || {})) {
    if (!entry || !entry.info || !entry.body) continue;
    const ver = entry.sha256 || manifest.version || "";
    const infoNorm = normalizeDataPath(entry.info);
    const bodyNorm = normalizeDataPath(entry.body);
    const infoUrl = buildVersionedUrl(state.packBaseUrl, entry.info, ver);
    const bodyUrl = buildVersionedUrl(state.packBaseUrl, entry.body, ver);

    activeUrls.add(infoUrl);
    toFetch.push({ key: infoNorm, url: infoUrl });

    const bodySize = Number(entry.body_size || 0);
    if (bodySize === 0) {
      preloaded.set(bodyNorm, new Uint8Array(0));
    } else if (bodySize <= PRELOAD_BODY_MAX_BYTES) {
      activeUrls.add(bodyUrl);
      toFetch.push({ key: bodyNorm, url: bodyUrl });
    } else {
      // Large archives (image, motion, font, proton/sound, proton/voice): HTTP Range 206 on demand!
      httpRanges.set(bodyNorm, { url: bodyUrl, size: bodySize, primed: false });
    }
  }

  // Register manifest movies in `httpRanges` so `WebArchiveProvider::exists_raw_file` and
  // `raw_file_size` report them present to Squirrel (`getLangExistentMovieFile`, e.g.
  // `movie/sg_titlebg.webm`, `movie/op.webm`, `movie/prologue01_en.webm`). Marked `primed: true`
  // so boot skips HEAD priming on movies (HTML5 `<video>` streams them directly via HTTP 206).
  for (const [key, entry] of Object.entries(manifest.movies || {})) {
    if (!entry || !entry.path) continue;
    const ver = entry.sha256 || manifest.version || "";
    const movieNorm = normalizeDataPath(entry.path || key);
    const movieUrl = buildVersionedUrl(state.packBaseUrl, entry.path, ver);
    httpRanges.set(movieNorm, {
      url: movieUrl,
      size: Number(entry.size || 0),
      primed: true,
    });
  }

  // Prime large (>= 256 MiB) remote archives in parallel with zero-body HEAD requests so cold CDN
  // edges record BYPASS and serve 206 Partial Content from the very first Range request.
  const primePromise = Promise.allSettled(
    Array.from(httpRanges.values())
      .filter((meta) => !meta.primed && meta.size >= LARGE_ARCHIVE_PRIME_BYTES)
      .map(async (meta) => {
        const resp = await fetch(meta.url, {
          method: "HEAD",
          mode: isCrossOriginUrl(meta.url) ? "cors" : "same-origin",
        });
        if (resp.ok) {
          meta.primed = true;
        }
      })
  );

  let done = 0;
  const total = Math.max(toFetch.length, 1);
  for (const item of toFetch) {
    setStatus(`Prechargement (${done + 1}/${total}) : ${item.key}`, (done / total) * 80);
    const bytes = await fetchWithPackCache(item.url, cacheObj);
    preloaded.set(item.key, bytes);
    done += 1;
  }

  await primePromise;
  pruneStalePackCache(cacheObj, activeUrls);

  return {
    seed,
    language: el.streamLangSelect.value,
    localFiles: new Map(),
    httpRanges,
    preloaded,
  };
}

// ============================================================================
// Local Steam Folder Selection (showDirectoryPicker + webkitdirectory fallback)
// ============================================================================

async function collectFromDirectoryHandle(dirHandle, prefix = "", outList = []) {
  for await (const [name, handle] of dirHandle.entries()) {
    const rel = prefix ? `${prefix}/${name}` : name;
    if (handle.kind === "file") {
      const file = await handle.getFile();
      outList.push({ relPath: rel, file });
    } else if (handle.kind === "directory") {
      const low = name.toLowerCase();
      // Only descend into relevant game folders to avoid scanning unrelated directories.
      if (
        prefix === "" &&
        low !== "wind3d11data" &&
        low !== "proton" &&
        low !== "movie"
      ) {
        continue;
      }
      await collectFromDirectoryHandle(handle, rel, outList);
    }
  }
  return outList;
}

async function ingestLocalFileList(entries) {
  clearError();
  state.localFiles.clear();
  state.localExeFile = null;
  state.localExtractedSeed = "";

  let archiveInfoCount = 0;
  let movieCount = 0;

  for (const { relPath, file } of entries) {
    const normSlash = String(relPath).replace(/\\/g, "/");
    const lower = normSlash.toLowerCase();
    const base = lower.split("/").pop();

    if (base === "sgre_steam.exe") {
      state.localExeFile = file;
      continue;
    }

    // Keep files inside wind3d11data/ (or directly selected wind3d11data/ root)
    let dataRel = null;
    const wdIdx = lower.indexOf("wind3d11data/");
    if (wdIdx >= 0) {
      dataRel = lower.slice(wdIdx + "wind3d11data/".length);
    } else if (
      lower.endsWith("_info.psb.m") ||
      lower.endsWith("_body.bin") ||
      lower.endsWith(".webm")
    ) {
      // User may have selected wind3d11data/ directly (strip first directory component from webkitRelativePath)
      const parts = lower.split("/");
      dataRel = parts.length > 1 && !["proton", "movie"].includes(parts[0])
        ? parts.slice(1).join("/")
        : lower;
    }

    if (!dataRel) continue;
    state.localFiles.set(dataRel, file);
    if (dataRel.endsWith("_info.psb.m")) archiveInfoCount += 1;
    if (dataRel.endsWith(".webm")) movieCount += 1;
  }

  el.localSummary.classList.remove("hidden");
  el.summaryArchives.textContent = String(archiveInfoCount);
  el.summaryMovies.textContent = String(movieCount);

  if (archiveInfoCount === 0 || !state.localFiles.has("script_info.psb.m")) {
    el.summarySeed.textContent = "Dossier incomplet";
    el.summarySeed.className = "summary-v warn";
    el.localPlayBtn.disabled = true;
    showError(
      "Aucun fichier wind3d11data/script_info.psb.m detecte. Selectionnez le dossier Steam SGRE."
    );
    return;
  }

  if (state.localExeFile) {
    el.summarySeed.textContent = "Extraction...";
    el.summarySeed.className = "summary-v";
    try {
      const seed = await workerRequest({
        type: "extract-seed",
        file: state.localExeFile,
      });
      state.localExtractedSeed = seed;
      el.summarySeed.textContent = "Extraite (lecture seule)";
      el.summarySeed.className = "summary-v ok";
    } catch (err) {
      el.summarySeed.textContent = "Echec auto (saisie manuelle)";
      el.summarySeed.className = "summary-v warn";
      showError(`Impossible d'extraire la graine de sgre_steam.exe : ${err.message}`);
    }
  } else {
    el.summarySeed.textContent = "sgre_steam.exe absent";
    el.summarySeed.className = "summary-v warn";
  }

  updateLocalPlayButton();
}

function updateLocalPlayButton() {
  const hasScript = state.localFiles.has("script_info.psb.m") && state.localFiles.has("script_body.bin");
  const hasSeed = Boolean(state.localExtractedSeed || el.localSeedInput.value.trim());
  el.localPlayBtn.disabled = !(hasScript && hasSeed);
}

async function prepareLocalSession() {
  const seed = (state.localExtractedSeed || el.localSeedInput.value || "").trim();
  if (!seed) {
    throw new Error("Graine d'archive manquante (selectionnez sgre_steam.exe ou saisissez-la).");
  }

  // Preload only tiny indices (*_info.psb.m) and bootstrap script/config (< 2 MiB total).
  // All large *_body.bin files (up to 2.26 GB) remain zero-copy File handles read by FileReaderSync.
  const preloaded = new Map();
  const smallKeys = [];
  for (const [key, file] of state.localFiles.entries()) {
    if (
      key.endsWith("_info.psb.m") ||
      key === "script_body.bin" ||
      key === "config_body.bin" ||
      key === "map_body.bin"
    ) {
      if (file.size <= 4 * 1024 * 1024) {
        smallKeys.push([key, file]);
      }
    }
  }

  let idx = 0;
  for (const [key, file] of smallKeys) {
    setStatus(`Lecture des index locaux (${idx + 1}/${smallKeys.length})...`, (idx / Math.max(smallKeys.length, 1)) * 60);
    const ab = await file.arrayBuffer();
    preloaded.set(key, new Uint8Array(ab));
    idx += 1;
  }

  return {
    seed,
    language: el.localLangSelect.value,
    localFiles: state.localFiles,
    httpRanges: new Map(),
    preloaded,
  };
}

// ============================================================================
// Launch & Teardown
// ============================================================================

function recreateFreshCanvas() {
  const fresh = document.createElement("canvas");
  fresh.id = "game-canvas";
  fresh.className = "game-canvas";
  fresh.tabIndex = 0;
  el.gameCanvas.replaceWith(fresh);
  el.gameCanvas = fresh;
  attachCanvasInputListeners(fresh);
  return fresh;
}

function computeCanvasPhysicalSize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  let w = Math.max(1, Math.round(window.innerWidth * dpr));
  let h = Math.max(1, Math.round(window.innerHeight * dpr));
  // Cap physical swapchain at 2560x1440 (virtual scene is 1920x1080) to stay well within mobile
  // and WebGL2 `MAX_TEXTURE_SIZE` limits without sacrificing sharpness.
  if (w > MAX_CANVAS_W || h > MAX_CANVAS_H) {
    const scale = Math.min(MAX_CANVAS_W / w, MAX_CANVAS_H / h);
    w = Math.max(1, Math.round(w * scale));
    h = Math.max(1, Math.round(h * scale));
  }
  return { width: w, height: h };
}

function armBootWatchdog(timeoutMs) {
  clearBootWatchdog();
  state.bootWatchdogTimer = setTimeout(() => {
    state.bootWatchdogTimer = null;
    if (!state.booting) return;
    const secs = Math.round(timeoutMs / 1000);
    handleBootFailure(`Delai depasse (${secs} s) a l'etape ${state.bootPct}%`, true);
  }, timeoutMs);
}

function startBootAttempt(forceWebgl2) {
  const boot = state.bootSession;
  if (!boot) return;
  const { session, sampleRate, initialSavesJson } = boot;

  state.booting = true;
  state.bootForceWebgl2 = forceWebgl2;
  state.bootStage = "wasm";
  state.bootPct = 92;

  const canvas = recreateFreshCanvas();
  const { width, height } = computeCanvasPhysicalSize();
  state.canvasWidth = width;
  state.canvasHeight = height;
  canvas.width = width;
  canvas.height = height;

  const offscreen = canvas.transferControlToOffscreen();
  const worker = ensureWorker();
  connectAudioWorkletToWorker(worker);

  armBootWatchdog(forceWebgl2 ? BOOT_FALLBACK_TIMEOUT_MS : BOOT_GPU_TIMEOUT_MS);

  // Do not transfer `session.preloaded` ArrayBuffers on attempt 1 so a WebGPU -> WebGL2 fallback
  // still has all preloaded archive indices intact without re-fetching them over the network.
  worker.postMessage(
    {
      type: "boot",
      canvas: offscreen,
      width,
      height,
      seed: session.seed,
      language: session.language,
      sampleRate,
      localFiles: session.localFiles,
      httpRanges: session.httpRanges,
      preloaded: session.preloaded,
      initialSavesJson,
      volume: state.volume,
      muted: state.muted,
      forceWebgl2,
    },
    [offscreen]
  );
}

function handleBootFailure(reason, isTimeout) {
  clearBootWatchdog();
  const stage = state.bootStage || "init";
  const pct = state.bootPct || 92;

  // Automatic fallback from WebGPU to WebGL2 if GPU init fails or times out on the first attempt.
  const canFallbackToWebgl2 =
    !state.bootForceWebgl2 &&
    state.bootSession !== null &&
    (stage === "gpu" || (isTimeout && stage !== "boot"));

  if (canFallbackToWebgl2) {
    console.warn(`[sgre-web] GPU boot failed/timed out at ${pct}% (${stage}): ${reason}; falling back to WebGL2`);
    terminateWorker("Bascule WebGPU -> WebGL2");
    setStatus("WebGPU lent ou indisponible, bascule automatique sur WebGL2...", 94);
    try {
      startBootAttempt(true);
    } catch (err) {
      state.booting = false;
      state.bootSession = null;
      teardownSession();
      clearStatus();
      showError(`Echec bascule WebGL2 (etape ${pct}%) : ${err && err.message ? err.message : String(err)}`);
    }
    return;
  }

  state.booting = false;
  state.bootSession = null;
  if (isTimeout) {
    terminateWorker("Timeout demarrage");
  }
  teardownSession();
  clearStatus();
  const stageLabel =
    state.bootText ||
    (stage === "wasm"
      ? "93% WASM"
      : stage === "gpu"
        ? "95% GPU"
        : stage === "boot"
          ? "98% script/main.nut"
          : `${pct}%`);
  showError(`Echec du demarrage (${stageLabel}) : ${reason}`);
}

function setupCanvasResizeObserver() {
  if (state.resizeObserver) state.resizeObserver.disconnect();
  const notifyResize = () => {
    if (!state.running || !state.worker) return;
    const { width, height } = computeCanvasPhysicalSize();
    if (width !== state.canvasWidth || height !== state.canvasHeight) {
      state.canvasWidth = width;
      state.canvasHeight = height;
      state.worker.postMessage({ type: "resize", width, height });
    }
  };
  state.resizeObserver = new ResizeObserver(notifyResize);
  state.resizeObserver.observe(el.stage);
  window.addEventListener("resize", notifyResize);
}

async function launchGame(mode) {
  clearError();
  if (typeof HTMLCanvasElement.prototype.transferControlToOffscreen !== "function") {
    showError(
      "Votre navigateur ne supporte pas OffscreenCanvas (requis pour lire les archives multi-Go sans saturer la RAM). Utilisez Chrome, Edge, Firefox ou Safari recent."
    );
    return;
  }

  state.mode = mode;
  el.streamPlayBtn.disabled = true;
  el.localPlayBtn.disabled = true;

  try {
    // Unlock AudioContext and pre-allocate `<video>` elements synchronously inside the user
    // click gesture before any `await` so Brave/Safari allow unmuted video & audio playback.
    primeMediaElementsFromGesture();
    setStatus("Initialisation WebAudio 48 kHz...", 10);
    const sampleRate = await initWebAudio();

    const session =
      mode === "streaming" ? await prepareStreamingSession() : await prepareLocalSession();

    state.activeSeed = session.seed;
    state.language = session.language;
    savePrefs();

    setStatus("Chargement des sauvegardes locales...", 84);
    const initialSavesJson = await exportSavesFromBrowserStorage();

    setStatus("Initialisation WebGPU / WebGL2 et demarrage de script/main.nut...", 92);
    state.bootSession = { session, sampleRate, initialSavesJson };
    const params = new URLSearchParams(window.location.search);
    const forceWebgl2 = params.get("webgl2") === "1" || params.get("forceWebgl2") === "1";
    startBootAttempt(forceWebgl2);
  } catch (err) {
    clearBootWatchdog();
    state.booting = false;
    state.bootSession = null;
    closeWebAudio();
    clearStatus();
    showError(err && err.message ? err.message : String(err));
    el.streamPlayBtn.disabled = false;
    updateLocalPlayButton();
  }
}

function teardownSession() {
  clearBootWatchdog();
  state.booting = false;
  state.bootSession = null;
  state.running = false;
  if (state.videoRafId !== null) {
    cancelAnimationFrame(state.videoRafId);
    state.videoRafId = null;
  }
  if (state.gamepadRafId !== null) {
    cancelAnimationFrame(state.gamepadRafId);
    state.gamepadRafId = null;
  }
  if (state.resizeObserver) {
    state.resizeObserver.disconnect();
    state.resizeObserver = null;
  }
  stopAllMovies();
  closeWebAudio();
  if (state.worker) {
    state.worker.postMessage({ type: "stop" });
  }
  if (document.fullscreenElement) {
    document.exitFullscreen().catch(() => {});
  }
  el.stage.classList.add("hidden");
  el.launcher.classList.remove("hidden");
  el.streamPlayBtn.disabled = false;
  updateLocalPlayButton();
}

// ============================================================================
// Input Handling (Keyboard, Mouse, Touch Gestures, Mobile HUD, Gamepad API)
// ============================================================================

function toCanvasPhysicalPoint(clientX, clientY) {
  const rect = el.gameCanvas.getBoundingClientRect();
  const sx = rect.width > 0 ? state.canvasWidth / rect.width : 1;
  const sy = rect.height > 0 ? state.canvasHeight / rect.height : 1;
  return {
    x: (clientX - rect.left) * sx,
    y: (clientY - rect.top) * sy,
  };
}

function attachCanvasInputListeners(canvas) {
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener("pointermove", (e) => {
    if (!state.running || !state.worker || e.pointerType === "touch") return;
    const pt = toCanvasPhysicalPoint(e.clientX, e.clientY);
    state.worker.postMessage({ type: "mouse-move", x: pt.x, y: pt.y });
  });

  canvas.addEventListener("pointerdown", (e) => {
    if (!state.running || !state.worker || e.pointerType === "touch") return;
    unlockMediaAudio();
    canvas.focus();
    const pt = toCanvasPhysicalPoint(e.clientX, e.clientY);
    state.worker.postMessage({ type: "mouse-move", x: pt.x, y: pt.y });
    state.worker.postMessage({ type: "mouse-button", button: e.button, pressed: true });
  });

  canvas.addEventListener("pointerup", (e) => {
    if (!state.running || !state.worker || e.pointerType === "touch") return;
    state.worker.postMessage({ type: "mouse-button", button: e.button, pressed: false });
  });

  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!state.running || !state.worker) return;
      e.preventDefault();
      // Positive delta_lines = scroll up, matching sgre-app convention.
      const lines = e.deltaMode === 1 ? -e.deltaY : -e.deltaY / 60;
      state.worker.postMessage({ type: "mouse-wheel", delta: lines });
    },
    { passive: false }
  );

  // Touch gesture recognizer:
  // - 1-finger tap -> OK + virtual cursor
  // - 2-finger tap -> Back / Cancel
  // - Swipe up (>55px) -> Backlog
  // - Swipe down (>55px) -> Menu
  let touchStartCount = 0;
  let touchStartX = 0;
  let touchStartY = 0;
  let touchMoved = false;

  canvas.addEventListener(
    "touchstart",
    (e) => {
      if (!state.running) return;
      e.preventDefault();
      unlockMediaAudio();
      if (e.touches.length > touchStartCount) {
        touchStartCount = e.touches.length;
      }
      if (e.touches.length === 1) {
        touchStartX = e.touches[0].clientX;
        touchStartY = e.touches[0].clientY;
        touchMoved = false;
      }
    },
    { passive: false }
  );

  canvas.addEventListener(
    "touchmove",
    (e) => {
      if (!state.running || e.touches.length !== 1) return;
      e.preventDefault();
      const dx = e.touches[0].clientX - touchStartX;
      const dy = e.touches[0].clientY - touchStartY;
      if (Math.hypot(dx, dy) > 16) {
        touchMoved = true;
      }
    },
    { passive: false }
  );

  canvas.addEventListener(
    "touchend",
    (e) => {
      if (!state.running || !state.worker) return;
      e.preventDefault();
      if (e.touches.length > 0) return;

      if (touchStartCount >= 2) {
        state.worker.postMessage({ type: "touch-two" });
      } else if (e.changedTouches.length > 0) {
        const t = e.changedTouches[0];
        const dy = t.clientY - touchStartY;
        const dx = t.clientX - touchStartX;
        if (touchMoved && Math.abs(dy) > 55 && Math.abs(dy) > Math.abs(dx)) {
          if (dy < 0) {
            state.worker.postMessage({ type: "touch-swipe-up" });
          } else {
            state.worker.postMessage({ type: "touch-swipe-down" });
          }
        } else {
          const pt = toCanvasPhysicalPoint(t.clientX, t.clientY);
          state.worker.postMessage({ type: "touch-tap", x: pt.x, y: pt.y });
        }
      }
      touchStartCount = 0;
      touchMoved = false;
    },
    { passive: false }
  );
}

const PREVENT_KEYS = new Set([
  "Enter",
  "NumpadEnter",
  "Space",
  "ArrowUp",
  "ArrowDown",
  "ArrowLeft",
  "ArrowRight",
  "Tab",
  "Backspace",
  "PageUp",
]);

window.addEventListener("keydown", (e) => {
  if (!state.running || !state.worker) return;
  unlockMediaAudio();
  if (e.code === "F11" || (e.code === "Enter" && e.altKey)) {
    e.preventDefault();
    toggleFullscreen();
    return;
  }
  if (PREVENT_KEYS.has(e.code)) {
    e.preventDefault();
  }
  state.worker.postMessage({ type: "key", code: e.code, pressed: true });
});

window.addEventListener("keyup", (e) => {
  if (!state.running || !state.worker) return;
  state.worker.postMessage({ type: "key", code: e.code, pressed: false });
});

window.addEventListener("blur", () => {
  if (state.running && state.worker) {
    state.worker.postMessage({ type: "blur" });
  }
});

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden" && state.running && state.worker) {
    state.worker.postMessage({ type: "blur" });
  }
});

function startGamepadLoop() {
  if (state.gamepadRafId !== null) cancelAnimationFrame(state.gamepadRafId);
  const poll = () => {
    if (!state.running) {
      state.gamepadRafId = null;
      return;
    }
    if (typeof navigator.getGamepads === "function" && state.worker) {
      const pads = navigator.getGamepads();
      let buttons = 0;
      let lx = 0;
      let ly = 0;
      let rx = 0;
      let ry = 0;
      for (const pad of pads) {
        if (!pad || !pad.connected) continue;
        const count = Math.min(pad.buttons.length, 17);
        for (let i = 0; i < count; i++) {
          if (pad.buttons[i] && pad.buttons[i].pressed) {
            buttons |= 1 << i;
          }
        }
        lx = pad.axes[0] || 0;
        ly = pad.axes[1] || 0;
        rx = pad.axes[2] || 0;
        ry = pad.axes[3] || 0;
        break;
      }
      const sig = `${buttons}:${lx.toFixed(2)}:${ly.toFixed(2)}:${rx.toFixed(2)}:${ry.toFixed(2)}`;
      if (sig !== state.lastGamepadSig) {
        state.lastGamepadSig = sig;
        state.worker.postMessage({ type: "gamepad", buttons, lx, ly, rx, ry });
      }
    }
    state.gamepadRafId = requestAnimationFrame(poll);
  };
  state.gamepadRafId = requestAnimationFrame(poll);
}

// ============================================================================
// UI Wiring
// ============================================================================

function showPanel(which) {
  el.probePanel.classList.add("hidden");
  el.streamingPanel.classList.toggle("hidden", which !== "streaming");
  el.localPanel.classList.toggle("hidden", which !== "local");
}

function toggleFullscreen() {
  if (document.fullscreenElement) {
    document.exitFullscreen().catch(() => {});
  } else {
    el.stage.requestFullscreen().catch(() => {});
  }
}

function syncAudioUi() {
  el.hudVolume.value = String(state.volume);
  el.iconVolOn.classList.toggle("hidden", state.muted || state.volume === 0);
  el.iconVolOff.classList.toggle("hidden", !(state.muted || state.volume === 0));
  if (state.worker) {
    state.worker.postMessage({ type: "volume", volume: state.volume });
    state.worker.postMessage({ type: "mute", muted: state.muted });
  }
  updateMovieVolumes();
}

async function handleExportSaves() {
  try {
    let json;
    if (state.running && state.worker) {
      json = await workerRequest({ type: "export-saves" });
    } else {
      json = await exportSavesFromBrowserStorage();
    }
    const stamp = new Date().toISOString().slice(0, 10).replace(/-/g, "");
    downloadJsonFile(`sgre-saves-${stamp}.json`, json);
    if (state.running) {
      showStageToast("Sauvegardes exportees.");
    }
  } catch (err) {
    showError(`Export impossible : ${err.message}`);
  }
}

async function handleImportSavesFile(file) {
  if (!file) return;
  try {
    const text = await file.text();
    let count = 0;
    if (state.running && state.worker) {
      count = await workerRequest({ type: "import-saves", json: text });
      showStageToast(`${count} entree(s) de sauvegarde importee(s).`);
    } else {
      count = await importSavesIntoBrowserStorage(text);
      setStatus(`${count} entree(s) de sauvegarde importee(s) dans le navigateur.`, 100);
      setTimeout(clearStatus, 2500);
    }
  } catch (err) {
    if (state.running) {
      showStageToast(`Import invalide : ${err.message}`);
    } else {
      showError(`Import invalide : ${err.message}`);
    }
  } finally {
    el.saveImportInput.value = "";
  }
}

function bindEvents() {
  el.updateReloadBtn.addEventListener("click", () => window.location.reload());
  el.updateDismissBtn.addEventListener("click", () => el.updateBanner.classList.add("hidden"));

  el.switchToLocalBtn.addEventListener("click", () => {
    clearError();
    showPanel("local");
  });
  el.switchToStreamBtn.addEventListener("click", () => {
    clearError();
    showPanel("streaming");
  });

  el.streamPlayBtn.addEventListener("click", () => launchGame("streaming"));
  el.localPlayBtn.addEventListener("click", () => launchGame("local"));

  el.pickDirBtn.addEventListener("click", async () => {
    clearError();
    if (typeof window.showDirectoryPicker === "function") {
      try {
        const handle = await window.showDirectoryPicker({ mode: "read" });
        setStatus("Analyse du dossier local...", 25);
        const list = await collectFromDirectoryHandle(handle);
        clearStatus();
        await ingestLocalFileList(list);
      } catch (err) {
        clearStatus();
        if (err && err.name !== "AbortError") {
          showError(`Acces dossier refuse : ${err.message}`);
        }
      }
    } else {
      el.dirInputFallback.click();
    }
  });

  el.pickFallbackBtn.addEventListener("click", () => {
    clearError();
    el.dirInputFallback.click();
  });

  el.dirInputFallback.addEventListener("change", async () => {
    const files = Array.from(el.dirInputFallback.files || []);
    if (files.length === 0) return;
    const entries = files.map((file) => ({
      relPath: file.webkitRelativePath || file.name,
      file,
    }));
    await ingestLocalFileList(entries);
  });

  el.localSeedInput.addEventListener("input", updateLocalPlayButton);

  el.launcherExportSaves.addEventListener("click", handleExportSaves);
  el.launcherImportSaves.addEventListener("click", () => el.saveImportInput.click());
  el.hudExportSaves.addEventListener("click", handleExportSaves);
  el.hudImportSaves.addEventListener("click", () => el.saveImportInput.click());
  el.saveImportInput.addEventListener("change", () => {
    handleImportSavesFile(el.saveImportInput.files && el.saveImportInput.files[0]);
  });

  el.hudVolume.addEventListener("input", () => {
    state.volume = Number(el.hudVolume.value);
    if (state.volume > 0 && state.muted) state.muted = false;
    syncAudioUi();
    savePrefs();
  });

  el.hudMuteBtn.addEventListener("click", () => {
    state.muted = !state.muted;
    syncAudioUi();
    savePrefs();
  });

  el.hudTouchToggle.addEventListener("click", () => {
    el.touchHud.classList.toggle("force-show");
  });

  el.hudFullscreenBtn.addEventListener("click", toggleFullscreen);
  el.hudExitBtn.addEventListener("click", teardownSession);

  // Discrete mobile virtual HUD buttons
  for (const btn of el.touchHud.querySelectorAll(".touch-pill")) {
    const mask = Number(btn.getAttribute("data-mask") || 0);
    const press = (e) => {
      e.preventDefault();
      if (state.running && state.worker && mask) {
        state.worker.postMessage({ type: "vbtn", mask, pressed: true });
      }
    };
    const release = (e) => {
      e.preventDefault();
      if (state.running && state.worker && mask) {
        state.worker.postMessage({ type: "vbtn", mask, pressed: false });
      }
    };
    btn.addEventListener("pointerdown", press);
    btn.addEventListener("pointerup", release);
    btn.addEventListener("pointercancel", release);
    btn.addEventListener("pointerleave", release);
  }
}

// ============================================================================
// Bootstrap
// ============================================================================

async function main() {
  loadPrefs();
  el.streamLangSelect.value = state.language;
  el.localLangSelect.value = state.language;
  syncAudioUi();
  bindEvents();

  if (typeof window.showDirectoryPicker !== "function") {
    el.pickFallbackBtn.classList.add("hidden");
  }

  await probeHostedPack();
}

main();
