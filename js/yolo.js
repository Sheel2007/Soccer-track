// Football-trained YOLO models (ONNX, run locally with onnxruntime-web on the GPU when available).
//
// Models in /models (converted from martinjolif's Hugging Face models, AGPL-3.0, trained on
// CC-BY-4.0 broadcast footage):
//   football-player.onnx  YOLO11m  1280×736  classes: ball, goalkeeper, player, referee
//   football-ball.onnx    YOLO11n  1280×736  class: ball
//   football-pitch.onnx   YOLOv8x-pose 640×384  32 pitch landmarks (see PITCH_KEYPOINTS)
const ORT_VERSION = '1.20.1';
const ORT_BASE = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;

export const PLAYER_CLASSES = ['ball', 'goalkeeper', 'player', 'referee'];

const SPECS = {
  player: { url: 'models/football-player.onnx', w: 1280, h: 736 },
  ball: { url: 'models/football-ball.onnx', w: 1280, h: 736 },
  // The WebGPU backend returns garbage for this YOLOv8-pose graph (a Concat node fails to compile;
  // seen with onnxruntime-web 1.20.1 and 1.22.0). Multi-threaded WebAssembly is correct, ~1 s per
  // frame on an M-series Mac.
  pitch: { url: 'models/football-pitch.onnx', w: 640, h: 384, backends: ['wasm'] },
};

let ortPromise = null;
function getOrt() {
  ortPromise ||= import(`${ORT_BASE}ort.webgpu.min.mjs`).then((ort) => {
    ort.env.wasm.wasmPaths = ORT_BASE;
    ort.env.logLevel = 'error'; // hide routine 'node assigned to CPU' warnings
    // Threads need cross-origin isolation (serve.py sends the headers).
    if (self.crossOriginIsolated) ort.env.wasm.numThreads = Math.min(8, navigator.hardwareConcurrency || 4);
    return ort;
  });
  return ortPromise;
}

const sessions = new Map();
/** Load (once) and return a model runner. */
export function getModel(name) {
  if (sessions.has(name)) return sessions.get(name);
  const spec = SPECS[name];
  const p = (async () => {
    const ort = await getOrt();
    let session, backend;
    for (const ep of spec.backends || ['webgpu', 'wasm']) {
      try {
        session = await ort.InferenceSession.create(spec.url, { executionProviders: [ep], graphOptimizationLevel: 'all' });
        backend = ep;
        break;
      } catch (e) {
        console.warn(`${name}: ${ep} backend failed`, e);
      }
    }
    if (!session) throw new Error(`Could not load ${spec.url}`);
    return { ort, session, spec, backend, input: session.inputNames[0], output: session.outputNames[0] };
  })();
  sessions.set(name, p);
  p.catch(() => sessions.delete(name));
  return p;
}

const lbCanvas = document.createElement('canvas');
const lbCtx = lbCanvas.getContext('2d', { willReadFrequently: true });

/**
 * Letterbox src (or the region rect = [sx, sy, sw, sh] of it) into the model input; returns the
 * tensor plus the mapping back to source pixels.
 */
function letterbox(m, src, W, H, rect) {
  const { w, h } = m.spec;
  const [sx, sy, sw, sh] = rect || [0, 0, W, H];
  const s = Math.min(w / sw, h / sh);
  const nw = Math.round(sw * s), nh = Math.round(sh * s);
  const px = Math.floor((w - nw) / 2) - sx * s, py = Math.floor((h - nh) / 2) - sy * s;
  lbCanvas.width = w; lbCanvas.height = h;
  lbCtx.fillStyle = 'rgb(114,114,114)';
  lbCtx.fillRect(0, 0, w, h);
  lbCtx.imageSmoothingQuality = 'high';
  lbCtx.drawImage(src, sx, sy, sw, sh, px + sx * s, py + sy * s, nw, nh);
  const d = lbCtx.getImageData(0, 0, w, h).data;
  const n = w * h, f = new Float32Array(3 * n);
  for (let i = 0, j = 0; j < n; i += 4, j++) {
    f[j] = d[i] / 255; f[n + j] = d[i + 1] / 255; f[2 * n + j] = d[i + 2] / 255;
  }
  return { tensor: new m.ort.Tensor('float32', f, [1, 3, h, w]), s, px, py };
}

async function run(m, src, W, H, rect) {
  const lb = letterbox(m, src, W, H, rect);
  const out = await m.session.run({ [m.input]: lb.tensor });
  const t = out[m.output];
  return { data: t.data, rows: t.dims[1], n: t.dims[2], ...lb };
}

function nms(boxes, thr = 0.5) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of boxes) {
    if (keep.every((k) => iou(k, b) < thr)) keep.push(b);
  }
  return keep;
}
function iou(a, b) {
  const iw = Math.max(0, Math.min(a.x + a.w / 2, b.x + b.w / 2) - Math.max(a.x - a.w / 2, b.x - b.w / 2));
  const ih = Math.max(0, Math.min(a.y + a.h / 2, b.y + b.h / 2) - Math.max(a.y - a.h / 2, b.y - b.h / 2));
  const inter = iw * ih;
  return inter / (a.w * a.h + b.w * b.h - inter + 1e-9);
}

/**
 * Run a detection model. Returns boxes in source pixels: [{x, y, w, h, score, label}].
 * @param threshold per-class minimum score (number, or {label: score})
 * @param rect optional source region [sx, sy, sw, sh] to run on (boxes still come back in source pixels)
 */
export async function detect(name, src, W, H, { threshold = 0.25, labels = ['ball'], maxDet = 200, rect = null } = {}) {
  const m = await getModel(name);
  const r = await run(m, src, W, H, rect);
  const nc = r.rows - 4, out = [];
  const thr = (l) => (typeof threshold === 'number' ? threshold : threshold[l] ?? 0.25);
  for (let i = 0; i < r.n; i++) {
    let best = 0, c = 0;
    for (let k = 0; k < nc; k++) { const v = r.data[(4 + k) * r.n + i]; if (v > best) { best = v; c = k; } }
    const label = labels[c];
    if (best < thr(label)) continue;
    const cx = r.data[i], cy = r.data[r.n + i], w = r.data[2 * r.n + i], h = r.data[3 * r.n + i];
    out.push({ x: (cx - r.px) / r.s, y: (cy - r.py) / r.s, w: w / r.s, h: h / r.s, score: best, label });
  }
  // Class-aware NMS (a ball inside a player box must survive).
  const byLabel = new Map();
  for (const b of out) { if (!byLabel.has(b.label)) byLabel.set(b.label, []); byLabel.get(b.label).push(b); }
  return [...byLabel.values()].flatMap((list) => nms(list, 0.5)).slice(0, maxDet);
}

/**
 * Pitch landmarks: the most confident pitch instance's 32 keypoints in source pixels,
 * [{i, x, y, v}] with v the visibility score (only v ≥ minVis returned).
 */
export async function pitchKeypoints(src, W, H, minVis = 0.5) {
  const m = await getModel('pitch');
  const r = await run(m, src, W, H);
  let j = 0;
  for (let i = 1; i < r.n; i++) if (r.data[4 * r.n + i] > r.data[4 * r.n + j]) j = i;
  if (r.data[4 * r.n + j] < 0.3) return [];
  const kps = [];
  for (let k = 0; k < 32; k++) {
    const x = r.data[(5 + 3 * k) * r.n + j], y = r.data[(6 + 3 * k) * r.n + j], v = r.data[(7 + 3 * k) * r.n + j];
    if (v >= minVis) kps.push({ i: k, x: (x - r.px) / r.s, y: (y - r.py) / r.s, v });
  }
  return kps;
}

/** Pitch position (metres; x along the length, y from the far touchline) of each landmark. */
export const PITCH_KEYPOINTS = (() => {
  const L = 105, Wd = 68, c = Wd / 2;
  const box = 20.16, six = 9.16, bd = 16.5, sd = 5.5, spot = 11, r = 9.15;
  return [
    [0, 0], [0, c - box], [0, c - six], [0, c + six], [0, c + box], [0, Wd], // 1-6
    [sd, c - six], [sd, c + six], [spot, c], // 7-9
    [bd, c - box], [bd, c - six], [bd, c + six], [bd, c + box], // 10-13
    [L / 2, 0], [L / 2, c - r], [L / 2, c + r], [L / 2, Wd], // 14-17 halfway line
    [L - bd, c - box], [L - bd, c - six], [L - bd, c + six], [L - bd, c + box], // 18-21
    [L - spot, c], [L - sd, c - six], [L - sd, c + six], // 22-24
    [L, 0], [L, c - box], [L, c - six], [L, c + six], [L, c + box], [L, Wd], // 25-30
    [L / 2 - r, c], [L / 2 + r, c], // 31-32 centre circle on the long axis
  ];
})();

/** True when the football models can be fetched from this server. */
export async function footballModelsAvailable() {
  try {
    const r = await fetch(SPECS.player.url, { method: 'HEAD' });
    return r.ok;
  } catch {
    return false;
  }
}
