// Dedicated AudioWorkletProcessor streaming 48 kHz stereo f32 PCM from sgre-web's m2-audio mixer.
// Zero allocations inside process(); receives interleaved Float32Array chunks over a direct
// MessagePort connected to worker.js.

const RING_FRAMES = 16384; // ~341 ms at 48 kHz
const LOW_WATER_FRAMES = 4096;
const REQUEST_FRAMES = 2048;

class SgrePcmProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ringL = new Float32Array(RING_FRAMES);
    this.ringR = new Float32Array(RING_FRAMES);
    this.readPos = 0;
    this.writePos = 0;
    this.available = 0;
    this.inFlight = false;
    this.workerPort = null;

    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;
      if (msg.type === "connect" && msg.port) {
        if (this.workerPort) {
          try {
            this.workerPort.close();
          } catch (_) {}
        }
        this.inFlight = false;
        this.workerPort = msg.port;
        this.workerPort.onmessage = (wEv) => this.handleWorkerMessage(wEv.data);
        this.requestMore();
      } else if (msg.type === "pcm") {
        this.handleWorkerMessage(msg);
      } else if (msg.type === "reset") {
        this.readPos = 0;
        this.writePos = 0;
        this.available = 0;
        this.inFlight = false;
      }
    };
  }

  handleWorkerMessage(msg) {
    if (!msg || msg.type !== "pcm" || !msg.buffer) return;
    this.inFlight = false;
    const interleaved = new Float32Array(msg.buffer);
    const frames = (interleaved.length / 2) | 0;
    const space = RING_FRAMES - this.available;
    const toWrite = frames < space ? frames : space;
    let w = this.writePos;
    for (let i = 0; i < toWrite; i++) {
      this.ringL[w] = interleaved[i * 2];
      this.ringR[w] = interleaved[i * 2 + 1];
      w = (w + 1) & (RING_FRAMES - 1);
    }
    this.writePos = w;
    this.available += toWrite;

    if (this.available < LOW_WATER_FRAMES) {
      this.requestMore();
    }
  }

  requestMore() {
    if (this.inFlight || !this.workerPort) return;
    this.inFlight = true;
    this.workerPort.postMessage({ type: "need", frames: REQUEST_FRAMES });
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const outL = out[0];
    const outR = out.length > 1 ? out[1] : null;
    const n = outL.length;

    if (this.available >= n) {
      let r = this.readPos;
      if (outR) {
        for (let i = 0; i < n; i++) {
          outL[i] = this.ringL[r];
          outR[i] = this.ringR[r];
          r = (r + 1) & (RING_FRAMES - 1);
        }
      } else {
        for (let i = 0; i < n; i++) {
          outL[i] = 0.5 * (this.ringL[r] + this.ringR[r]);
          r = (r + 1) & (RING_FRAMES - 1);
        }
      }
      this.readPos = r;
      this.available -= n;
    } else {
      let r = this.readPos;
      const avail = this.available;
      for (let i = 0; i < avail; i++) {
        outL[i] = this.ringL[r];
        if (outR) outR[i] = this.ringR[r];
        r = (r + 1) & (RING_FRAMES - 1);
      }
      for (let i = avail; i < n; i++) {
        outL[i] = 0;
        if (outR) outR[i] = 0;
      }
      this.readPos = r;
      this.available = 0;
    }

    if (this.available < LOW_WATER_FRAMES) {
      this.requestMore();
    }
    return true;
  }
}

registerProcessor("sgre-pcm-processor", SgrePcmProcessor);
