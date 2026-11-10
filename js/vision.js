// Loads MediaPipe Tasks Vision models (all inference runs locally in the browser).
const TASKS_VERSION = '0.10.14';
const BUNDLE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}/vision_bundle.mjs`;
const WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VERSION}/wasm`;

export const MODELS = {
  poseLite: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
  poseFull: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',
  detLite0: 'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite',
  detLite2: 'https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float16/1/efficientdet_lite2.tflite',
};

let visionPromise = null;
async function getVision() {
  if (!visionPromise) {
    visionPromise = (async () => {
      const mod = await import(BUNDLE);
      const fileset = await mod.FilesetResolver.forVisionTasks(WASM);
      return { mod, fileset };
    })();
  }
  return visionPromise;
}

const cache = new Map();

async function withDelegate(factory) {
  try {
    return await factory('GPU');
  } catch (e) {
    console.warn('GPU delegate failed, falling back to CPU', e);
    return factory('CPU');
  }
}

/** Object detector in IMAGE mode (no timestamp constraints, so it can run on crops too). */
export async function getDetector({ model = 'detLite0', categories, maxResults = 40, threshold = 0.25 } = {}) {
  const key = `det:${model}:${categories}:${maxResults}:${threshold}`;
  if (cache.has(key)) return cache.get(key);
  const p = (async () => {
    const { mod, fileset } = await getVision();
    return withDelegate((delegate) =>
      mod.ObjectDetector.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODELS[model], delegate },
        runningMode: 'IMAGE',
        maxResults,
        scoreThreshold: threshold,
        categoryAllowlist: categories,
      })
    );
  })();
  cache.set(key, p);
  return p;
}

/** Pose landmarker in VIDEO mode. Caller supplies monotonic timestamps via PoseRunner. */
export async function getPose({ model = 'poseLite', numPoses = 1 } = {}) {
  const key = `pose:${model}:${numPoses}`;
  if (cache.has(key)) return cache.get(key);
  const p = (async () => {
    const { mod, fileset } = await getVision();
    const lm = await withDelegate((delegate) =>
      mod.PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODELS[model], delegate },
        runningMode: 'VIDEO',
        numPoses,
        minPoseDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5,
      })
    );
    let last = 0;
    return {
      detect(source) {
        const ts = Math.max(last + 1, performance.now());
        last = ts;
        return lm.detectForVideo(source, ts);
      },
    };
  })();
  cache.set(key, p);
  return p;
}

export const POSE_EDGES = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [27, 29], [29, 31], [27, 31], [24, 26], [26, 28], [28, 30], [30, 32], [28, 32],
];

const cropCanvas = document.createElement('canvas');
cropCanvas.width = cropCanvas.height = 320;
const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });

/**
 * Detect the ball. Runs the full frame first; if nothing is found and we have a
 * recent position, re-runs on an upscaled crop around it (small balls are often
 * missed at full-frame resolution).
 */
export function detectBall(detector, source, srcW, srcH, last, cropSize) {
  const full = detector.detect(source).detections
    .filter((d) => d.categories[0].categoryName === 'sports ball')
    .map((d) => toBox(d, 0, 0, 1));
  const best = pickBall(full, last);
  if (best || !last) return best;
  return detectBallInCrop(detector, source, srcW, srcH, last, cropSize);
}

/** Ball search on an upscaled crop centred on the last known position. */
export function detectBallInCrop(detector, source, srcW, srcH, last, cropSize) {
  const size = cropSize || Math.max(160, Math.min(srcW, srcH) * 0.35);
  const sx = clamp(last.x - size / 2, 0, Math.max(0, srcW - size));
  const sy = clamp(last.y - size / 2, 0, Math.max(0, srcH - size));
  cropCtx.drawImage(source, sx, sy, size, size, 0, 0, 320, 320);
  const s = size / 320;
  const crop = detector.detect(cropCanvas).detections
    .filter((d) => d.categories[0].categoryName === 'sports ball')
    .map((d) => toBox(d, sx, sy, s));
  return pickBall(crop, last);
}

function pickBall(list, last) {
  if (!list.length) return null;
  if (!last) return list.sort((a, b) => b.score - a.score)[0];
  return list
    .map((b) => ({ b, cost: Math.hypot(b.x - last.x, b.y - last.y) / (1 + 4 * b.score) }))
    .sort((a, b) => a.cost - b.cost)[0].b;
}

export function toBox(d, ox, oy, s) {
  const bb = d.boundingBox;
  const w = bb.width * s, h = bb.height * s;
  const x0 = ox + bb.originX * s, y0 = oy + bb.originY * s;
  return { x: x0 + w / 2, y: y0 + h / 2, w, h, score: d.categories[0].score, label: d.categories[0].categoryName };
}

export const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
