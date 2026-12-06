// Offline clip analysis: samples frames, detects players + ball, tracks IDs, samples jersey colours.
import { getDetector, toBox } from './vision.js?v=15';
import { Tracker } from './tracker.js?v=15';
import { CameraTracker } from './camera.js?v=15';
import { getModel, detect, pitchKeypoints, PLAYER_CLASSES } from './yolo.js?v=15';
import { homographyFromKeypoints, fitDisagreement } from './pitchmap.js?v=15';
import { trackBall, ballColourFrom } from './ball.js?v=15';
import { bandThumb, scoreChanges } from './scoreboard.js?v=15';
import { relinkTracks } from './relink.js?v=15';

function seek(video, t) {
  return new Promise((resolve) => {
    const done = () => { video.removeEventListener('seeked', done); resolve(); };
    video.addEventListener('seeked', done);
    video.currentTime = t;
  });
}

function nms(boxes, thr = 0.5) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of boxes) {
    if (keep.every((k) => overlap(k, b) < thr)) keep.push(b);
  }
  return keep;
}

// Intersection over the smaller box: merges tile-split duplicates of one person.
function overlap(a, b) {
  const iw = Math.max(0, Math.min(a.x + a.w / 2, b.x + b.w / 2) - Math.max(a.x - a.w / 2, b.x - b.w / 2));
  const ih = Math.max(0, Math.min(a.y + a.h / 2, b.y + b.h / 2) - Math.max(a.y - a.h / 2, b.y - b.h / 2));
  return (iw * ih) / Math.min(a.w * a.h, b.w * b.h);
}

const tileCanvas = document.createElement('canvas');
const tileCtx = tileCanvas.getContext('2d');

function detectTiled(det, src, W, H, tiled) {
  const out = [];
  const run = (sx, sy, sw, sh) => {
    tileCanvas.width = Math.round(sw);
    tileCanvas.height = Math.round(sh);
    tileCtx.drawImage(src, sx, sy, sw, sh, 0, 0, tileCanvas.width, tileCanvas.height);
    for (const d of det.detect(tileCanvas).detections) out.push(toBox(d, sx, sy, sw / tileCanvas.width));
  };
  if (!tiled) {
    for (const d of det.detect(src).detections) out.push(toBox(d, 0, 0, 1));
    return out;
  }
  // 3×2 overlapping tiles + the full frame (catches large / close players split by tile seams).
  const tw = W * 0.4, th = H * 0.6;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 2; j++) run(i * (W - tw) / 2, j * (H - th), tw, th);
  for (const d of det.detect(src).detections) out.push(toBox(d, 0, 0, 1));
  return out;
}

const isGrass = (R, G, B) => G > R + 8 && G > B + 4;

/** Share of grass-coloured pixels in a rectangle (sampled on a coarse grid). */
function grassShare(img, W, H, x0, y0, x1, y1) {
  x0 = Math.max(0, Math.round(x0)); y0 = Math.max(0, Math.round(y0));
  x1 = Math.min(W - 1, Math.round(x1)); y1 = Math.min(H - 1, Math.round(y1));
  if (x1 <= x0 || y1 <= y0) return 0;
  const step = Math.max(1, Math.round(Math.max(x1 - x0, y1 - y0) / 14));
  let g = 0, n = 0;
  for (let y = y0; y <= y1; y += step) {
    for (let x = x0; x <= x1; x += step) {
      const i = (y * W + x) * 4;
      if (isGrass(img[i], img[i + 1], img[i + 2])) g++;
      n++;
    }
  }
  return n ? g / n : 0;
}

/** People whose feet are not on grass are crowd, bench or staff behind the boards. */
function onGrass(img, W, H, p) {
  const fy = p.y + p.h / 2;
  if (grassShare(img, W, H, p.x - p.w * 0.9, fy - p.h * 0.05, p.x + p.w * 0.9, fy + p.h * 0.25) < 0.3) return false;
  // Stewards and ball kids stand on the grass verge, but with ad boards right beside their bodies.
  const top = p.y - p.h * 0.3, bot = p.y + p.h * 0.1;
  const side = Math.max(
    grassShare(img, W, H, p.x - p.w * 1.6, top, p.x - p.w * 0.6, bot),
    grassShare(img, W, H, p.x + p.w * 0.6, top, p.x + p.w * 1.6, bot),
  );
  return side >= 0.25;
}

/**
 * Wide (main camera) shot test, after the rule broadcast tracking pipelines use: keep a frame only
 * if most of it is grass and it shows many small players. Close-ups, celebrations, low-angle
 * replays, crowd, bench and line-up shots fail; analysing them only produces wrong positions, so
 * they are skipped.
 */
/** Longest time (s) between two pitch-landmark fits within a shot. */
const PITCH_MAX_S = 4;

// grass: share of frame; playerHeight: median height / frame height. players: people needed to
// enter / stay in the wide view. In a close-up the detector misses the (huge) players and only
// boxes a few legs and boots, which look like small players; the main camera always shows many.
export const WIDE_SHOT = { grass: 0.4, playerHeight: 0.16, players: 6, playersStay: 4 };

/** Grass in HSV: green hue, some saturation, not too dark. */
function isGrassHsv(r, g, b) {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
  if (mx < 35 || mx !== g || mx === mn) return false;
  if ((mx - mn) / mx < 0.12) return false;
  const hue = 60 * (2 + (b - r) / (mx - mn));
  return hue >= 65 && hue <= 170;
}

/** Share of the frame that is grass (sampled on a ~100-column grid). */
export function grassFraction(img, W, H) {
  const step = Math.max(1, Math.round(W / 100));
  let g = 0, n = 0;
  for (let y = step >> 1; y < H; y += step) {
    for (let x = step >> 1; x < W; x += step) {
      const i = (y * W + x) * 4;
      if (isGrassHsv(img[i], img[i + 1], img[i + 2])) g++;
      n++;
    }
  }
  return n ? g / n : 0;
}

/** Mean colour (Lab) of the grass, sampled on a coarse grid; null if there is hardly any. */
function grassLab(img, W, H) {
  const step = Math.max(1, Math.round(W / 60));
  const sum = [0, 0, 0];
  let n = 0;
  for (let y = step >> 1; y < H; y += step) {
    for (let x = step >> 1; x < W; x += step) {
      const i = (y * W + x) * 4;
      if (!isGrassHsv(img[i], img[i + 1], img[i + 2])) continue;
      sum[0] += img[i]; sum[1] += img[i + 1]; sum[2] += img[i + 2]; n++;
    }
  }
  return n >= 20 ? rgbToLab(sum.map((v) => v / n)).map(r1) : null;
}

/** Median person height over frame height (null with no people). */
function playerScale(persons, H) {
  if (!persons.length) return null;
  const hs = persons.map((p) => p.h).sort((a, b) => a - b);
  return hs[hs.length >> 1] / H;
}

/**
 * Classic ball finder for wide shots, where the ball is a few pixels across and the neural
 * detector barely fires: local luminance peaks that are bright, near-white, compact (not part
 * of a pitch line) and surrounded by grass. Returns candidates with a 0–1 quality.
 */
const DIRS16 = Array.from({ length: 16 }, (_, k) => [Math.cos((k * Math.PI) / 8), Math.sin((k * Math.PI) / 8)]);
const DIRS = Array.from({ length: 8 }, (_, k) => [Math.cos((k * Math.PI) / 8), Math.sin((k * Math.PI) / 8)]);

export function findBallBlobs(img, W, H, refH, persons) {
  const R = Math.max(3, Math.round(refH * 0.16));
  const Ri = Math.max(2, Math.round(R * 0.6));
  const ringOff = (rad) => Array.from({ length: 12 }, (_, k) => {
    const a = (k / 12) * Math.PI * 2;
    return [Math.round(Math.cos(a) * rad), Math.round(Math.sin(a) * rad)];
  });
  const outer = ringOff(R), inner = ringOff(Ri);
  const L = (x, y) => { const i = (y * W + x) * 4; return 0.299 * img[i] + 0.587 * img[i + 1] + 0.114 * img[i + 2]; };
  const Lmax = (fx, fy) => {
    const cx = Math.min(W - 2, Math.max(1, Math.round(fx))), cy = Math.min(H - 2, Math.max(1, Math.round(fy)));
    let m = 0;
    for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++) m = Math.max(m, L(cx + k, cy + j));
    return m;
  };
  const out = [];
  for (let y = R + 2; y < H - R - 2; y++) {
    for (let x = R + 2; x < W - R - 2; x++) {
      const i = (y * W + x) * 4;
      const r = img[i], g = img[i + 1], b = img[i + 2];
      const l = 0.299 * r + 0.587 * g + 0.114 * b;
      if (l < 120 || Math.max(r, g, b) - Math.min(r, g, b) > 70) continue; // bright and near-white
      if (l < L(x - 1, y) || l < L(x + 1, y) || l < L(x, y - 1) || l < L(x, y + 1) || l < L(x - 1, y - 1) || l < L(x + 1, y + 1)) continue;
      const ring = outer.map(([dx, dy]) => L(x + dx, y + dy)).sort((p, q) => p - q);
      const bg = ring[6];
      const contrast = l - bg;
      if (contrast < 55) continue;
      const half = bg + contrast * 0.5;
      // Pitch lines and kit stripes stay bright away from the peak; a ball does not.
      if (outer.filter(([dx, dy]) => Lmax(x + dx, y + dy) > half).length >= 2) continue;
      if (inner.filter(([dx, dy]) => L(x + dx, y + dy) > half).length >= 4) continue;
      // Aliased lines flicker pixel to pixel, so sample the brightest pixel of each 3×3 patch.
      const lineThr = bg + contrast * 0.3;
      if (DIRS.some(([ux, uy]) => [R - 1, R + 1].every((d) =>
        Lmax(x + ux * d, y + uy * d) > lineThr && Lmax(x - ux * d, y - uy * d) > lineThr))) continue;
      // Goal posts, line ends and net: a bright streak leaving the blob in one direction.
      if (DIRS16.some(([ux, uy]) => [R + 1, 2 * R, 3 * R].every((d) => Lmax(x + ux * d, y + uy * d) > lineThr))) continue;
      let grass = 0;
      for (const [dx, dy] of outer) { const j = ((y + dy) * W + x + dx) * 4; if (isGrass(img[j], img[j + 1], img[j + 2])) grass++; }
      if (grass < 7) continue;
      // Inside a player's body (shorts, socks, numbers) unless it is down at the feet.
      const body = persons.some((p) => Math.abs(x - p.x) < p.w * 0.5 && y > p.y - p.h / 2 && y < p.y + p.h * 0.3);
      if (body) continue;
      const atFeet = persons.some((p) => Math.abs(x - p.x) < p.w * 0.7 && y >= p.y + p.h * 0.3 && y < p.y + p.h * 0.6);
      // White socks and boots: a leg (no grass) runs straight up from the blob. A ball at a
      // player's feet sits beside the boot, with grass above it on at least one side.
      if (atFeet) {
        const g = (dx, dy) => { const j = (Math.min(H - 1, Math.max(0, y + dy)) * W + Math.min(W - 1, Math.max(0, x + dx))) * 4; return isGrass(img[j], img[j + 1], img[j + 2]); };
        if (!g(0, -R) && !g(0, -2 * R) && !g(-R, -R) && !g(R, -R)) continue;
      }
      // Pitch edge: grass below but ad boards / goal frame above.
      // Also catches kit of far-away players too small to be detected: shorts have a shirt above
      // and legs below, a ball has grass on both sides.
      if (!atFeet) {
        const grassRow = (yy) => {
          if (yy < 0 || yy >= H) return 0;
          let n = 0;
          for (const dx of [-R, 0, R]) {
            const j = (yy * W + Math.min(W - 1, Math.max(0, x + dx))) * 4;
            if (isGrass(img[j], img[j + 1], img[j + 2])) n++;
          }
          return n;
        };
        if (grassRow(y - 2 * R) < 2 || grassRow(y - R) < 2 || grassRow(y + R) < 2) continue;
      }
      // The ball is nearly always within a few strides of someone.
      let nearest = Infinity;
      for (const p of persons) nearest = Math.min(nearest, Math.hypot(x - p.x, y - (p.y + p.h / 2)) / p.h);
      const isolation = nearest < 3 ? 1 : nearest < 6 ? 0.75 : 0.5;
      // Broadcast cameras keep the ball near the middle of the frame.
      const centre = 1 - 0.45 * ((x - W / 2) / (W / 2)) ** 2;
      const q = Math.min(0.9, (contrast / 120) * (grass / 12) * (atFeet ? 0.7 : 1) * isolation * centre);
      out.push({ x, y, w: R * 0.8, h: R * 0.8, q });
    }
  }
  // Keep the strongest peak in each neighbourhood.
  out.sort((a, b) => b.q - a.q);
  const keep = [];
  for (const c of out) if (keep.every((k) => Math.hypot(k.x - c.x, k.y - c.y) > R * 1.5)) keep.push(c);
  return keep.slice(0, 25);
}

/** Lookup table over RGB (6 bits a channel): true where the colour is within maxD of col (Lab). */
function colourLut(col, maxD) {
  const lut = new Uint8Array(1 << 18);
  for (let r = 0; r < 64; r++) for (let g = 0; g < 64; g++) for (let b = 0; b < 64; b++) {
    const [L, A, B] = rgbToLab([r * 4 + 2, g * 4 + 2, b * 4 + 2]);
    if (Math.sqrt(0.35 * (L - col[0]) ** 2 + (A - col[1]) ** 2 + (B - col[2]) ** 2) < maxD) lut[(r << 12) | (g << 6) | b] = 1;
  }
  return lut;
}
/** Max Lab distance from the learned ball colour for a pixel to count as ball coloured. */
const BALL_PIXEL_DIST = 18;

/**
 * Once the ball's colour is known (a yellow winter ball, say), compact blobs of that colour in
 * grass are ball candidates too: the detector misses a blurred or half-hidden ball now and then.
 */
function findColourBlobs(img, W, H, refH, lut, persons) {
  const step = Math.max(1, Math.round(W / 960));
  const gw = Math.floor(W / step), gh = Math.floor(H / step);
  const mask = new Uint8Array(gw * gh);
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      const i = (y * step * W + x * step) * 4;
      if (lut[((img[i] >> 2) << 12) | ((img[i + 1] >> 2) << 6) | (img[i + 2] >> 2)]) mask[y * gw + x] = 1;
    }
  }
  const D = 0.17 * refH; // ball diameter, px
  const Ds = D / step;
  const out = [];
  const stack = [];
  for (let s0 = 0; s0 < mask.length; s0++) {
    if (mask[s0] !== 1) continue;
    let n = 0, sx = 0, sy = 0, x0 = Infinity, x1 = -1, y0 = Infinity, y1 = -1;
    mask[s0] = 2;
    stack.push(s0);
    while (stack.length) {
      const k = stack.pop();
      const x = k % gw, y = (k - x) / gw;
      n++; sx += x; sy += y;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (x > 0 && mask[k - 1] === 1) { mask[k - 1] = 2; stack.push(k - 1); }
      if (x < gw - 1 && mask[k + 1] === 1) { mask[k + 1] = 2; stack.push(k + 1); }
      if (y > 0 && mask[k - gw] === 1) { mask[k - gw] = 2; stack.push(k - gw); }
      if (y < gh - 1 && mask[k + gw] === 1) { mask[k + gw] = 2; stack.push(k + gw); }
    }
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    // Ball sized, round and solid (kit, hi-vis vests and ad lettering are bigger or ragged).
    if (n < Math.max(1, 0.15 * Ds * Ds) || n > 1.5 * Ds * Ds + 2) continue;
    if (Math.max(bw, bh) > 2.2 * Ds + 1 || n / (bw * bh) < 0.45 || Math.max(bw, bh) / Math.min(bw, bh) > 2.5) continue;
    const x = (sx / n + 0.5) * step, y = (sy / n + 0.5) * step;
    // On the pitch: mostly grass around it (the crowd and ad boards are not).
    const R = Math.max(3, D * 0.9);
    let grass = 0;
    for (let a = 0; a < 12; a++) {
      const px = Math.round(x + R * Math.cos((a * Math.PI) / 6)), py = Math.round(y + R * Math.sin((a * Math.PI) / 6));
      if (px < 0 || py < 0 || px >= W || py >= H) continue;
      const j = (py * W + px) * 4;
      if (isGrass(img[j], img[j + 1], img[j + 2])) grass++;
    }
    if (grass < 6) continue;
    // Not on a player's shirt or shorts (boots at the feet are left to the tracker).
    if (persons.some((p) => Math.abs(x - p.x) < p.w * 0.5 && y > p.y - p.h / 2 && y < p.y + p.h * 0.3)) continue;
    // Not a sock or boot under a kit of the same colour (a keeper in the ball's colour):
    // a ball has grass above it, a sock has shorts and shirt.
    const cx = (sx / n) | 0;
    let above = 0, seen = 0;
    for (let yy = Math.max(0, Math.round(y0 - 4 * Ds)); yy < y0 - 0.5 * Ds; yy++) {
      for (let xx = Math.max(0, Math.round(cx - Ds)); xx <= Math.min(gw - 1, cx + Ds); xx++) {
        seen++;
        if (mask[yy * gw + xx]) above++;
      }
    }
    if (seen && above / seen > 0.12) continue;
    out.push({ x, y, w: Math.max(3, D * 0.8), h: Math.max(3, D * 0.8), q: 0.45, byColour: true });
  }
  return out.slice(0, 8);
}

/**
 * @returns {Promise<{frames, players}>}
 * frames: [{t, p:[[id,x,y,w,h]], b:[x,y,w,h]|null, cam:[Dx,Dy], seg, mh, np}] in source video pixels.
 * players: {id: {color:[r,g,b], lab:[L,a,b], n}}
 */
/** Seconds of recent frames the live ball preview is tracked over. */
const PREVIEW_S = 3;

export async function analyzeVideo(video, { fps, model, tiled, onProgress, isCancelled, pitchMaxS = PITCH_MAX_S }) {
  // 'football': football-trained YOLO models (players/referee/ball, ball, pitch landmarks).
  // Otherwise the general MediaPipe detector plus the classic ball finder.
  const football = model === 'football';
  const det = football ? null : await getDetector({ model, categories: ['person', 'sports ball'], maxResults: 100, threshold: 0.1 });
  // One at a time: parallel loads race while the WebAssembly runtime initialises.
  if (football) for (const n of ['player', 'ball', 'pitch']) await getModel(n);
  const autoCalibs = []; // pitch homographies from detected landmarks, every 2 s and after cuts
  let pitchRef = null, pitchRetry = 0, pitchFails = 0; // camera at the last fit; no try before; failures in a row
  const roleVotes = new Map(); // track id → {player, goalkeeper, referee}
  const W = video.videoWidth, H = video.videoHeight;
  const work = document.createElement('canvas');
  work.width = W;
  work.height = H;
  const wctx = work.getContext('2d', { willReadFrequently: true });
  const tracker = new Tracker({ maxMissed: Math.round(fps * 0.8), minHits: 2 });
  const frames = [];
  const ballCands = [];
  const colorSamples = new Map();
  const dur = video.duration;
  const step = 1 / fps;
  const started = performance.now();
  let refH = H * 0.08;
  // The ball's colour, learned from confident detections as the clip goes (see findColourBlobs).
  const colourSamples = [], grassSamples = [];
  let ballLut = null;
  const camera = new CameraTracker(W, H);
  let wasSkipped = false, wasSkippedPitch = false;
  let skipped = 0;
  const thumbs = [];
  let lastThumbT = -Infinity;
  // Shot index: a new one at every camera cut and wherever the wide view starts or stops, so
  // nothing (tracks, ball path, pan) is ever carried across a change of view.
  let shot = 0, prevWide = true;
  // A frame outside the wide view: kept on the timeline, but with nobody and no ball in it.
  const skipFrame = (t, cam, grass) => {
    wasSkipped = wasSkippedPitch = true;
    skipped++;
    if (prevWide) shot++;
    prevWide = false;
    cam.seg = shot;
    ballCands.push({ cands: [], refH, seg: cam.seg, cam: [cam.cam[0], cam.cam[1]] });
    frames.push({ t: +t.toFixed(3), p: [], b: null, cam: [r1(cam.cam[0]), r1(cam.cam[1])], seg: cam.seg, mh: r1(refH), np: 0, wide: false, g: +grass.toFixed(2) });
    const frac = Math.min(1, (t + step) / dur);
    const el = (performance.now() - started) / 1000;
    onProgress?.(frac, el / frac - el, frames.at(-1));
  };

  // Time spent per stage (ms), reported with the result.
  const prof = { seek: 0, frame: 0, players: 0, ball: 0, pitch: 0, rest: 0 };
  let lapT = performance.now();
  const lap = (k) => { const n = performance.now(); prof[k] += n - lapT; lapT = n; };

  for (let t = 0; t < dur; t += step) {
    if (isCancelled()) break;
    lap('rest');
    await seek(video, Math.min(t, dur - 0.01));
    lap('seek');
    wctx.drawImage(video, 0, 0, W, H);
    const cam = camera.push(work);
    // A cut (replay, close-up) breaks every track: positions on both sides are unrelated.
    if (cam.cut) { tracker.reset(); shot++; }
    const img = wctx.getImageData(0, 0, W, H).data;
    // Once a second, the top of the picture for reading the on-screen score (see scoreboard.js).
    if (t - lastThumbT >= 1 - 1e-6) { lastThumbT = t; thumbs.push({ t: +t.toFixed(3), ...bandThumb(img, W, H) }); }
    const minH = H * 0.025;
    // Only the wide main-camera view is analysed (see WIDE_SHOT).
    const grass = grassFraction(img, W, H);
    lap('frame');
    if (grass < WIDE_SHOT.grass) {
      skipFrame(t, cam, grass);
      continue;
    }
    let dets, persons;
    if (football) {
      dets = await detect('player', work, W, H, { labels: PLAYER_CLASSES, threshold: { player: 0.3, goalkeeper: 0.3, referee: 0.3, ball: 0.05 } });
      persons = dets.filter((d) => d.label !== 'ball' && d.h > minH);
    } else {
      dets = detectTiled(det, work, W, H, tiled);
      persons = nms(dets.filter((d) => d.label === 'person' && d.score >= 0.3 && d.h > minH && d.h > d.w * 0.9))
        .filter((p) => onGrass(img, W, H, p));
    }
    lap('players');
    const scale = playerScale(persons, H);
    if (persons.length < (prevWide && !cam.cut ? WIDE_SHOT.playersStay : WIDE_SHOT.players) || scale > WIDE_SHOT.playerHeight) {
      skipFrame(t, cam, grass);
      continue;
    }
    if (wasSkipped) tracker.reset(); // back from a close-up: positions on both sides are unrelated
    wasSkipped = false;
    if (!prevWide) shot++;
    prevWide = true;
    cam.seg = shot;
    if (persons.length >= 3) refH = scale * H;
    if (football) {
      // The dedicated ball model sees small, blurred balls the player model misses.
      for (const d of await detect('ball', work, W, H, { labels: ['ball'], threshold: 0.05, maxDet: 15 })) dets.push(d);
      lap('ball');
    }
    // Pitch landmarks at the start of each shot, then again once the camera has panned or zoomed
    // noticeably (the pan is followed in between, see pitchmap.js), and at least every PITCH_MAX_S.
    const since = pitchRef ? t - pitchRef.t : Infinity;
    const moved = pitchRef && ((since >= 1.5 - 1e-6 && Math.hypot(cam.cam[0] - pitchRef.cam[0], cam.cam[1] - pitchRef.cam[1]) > W * 0.3)
      || (since >= 1 - 1e-6 && Math.abs(refH / pitchRef.refH - 1) > 0.15));
    if (cam.cut || wasSkippedPitch) { pitchRetry = 0; pitchFails = 0; } // new view: look at once
    if (football && t >= pitchRetry && (cam.cut || wasSkippedPitch || !pitchRef || pitchRef.seg !== cam.seg || moved || since >= pitchMaxS - 1e-6)) {
      wasSkippedPitch = false;
      const hc = homographyFromKeypoints(await pitchKeypoints(work, W, H), W, H);
      const k = hc && { t: +t.toFixed(3), seg: cam.seg, cam: [cam.cam[0], cam.cam[1]], H: hc.H, Hinv: hc.Hinv, n: hc.n, err: +hc.err.toFixed(2) };
      // Two fits of the same shot that disagree (camera not zooming): keep the better supported.
      const prev = autoCalibs.at(-1);
      let accept = !!k;
      if (k && pitchRef && prev && prev.seg === k.seg && Math.abs(refH / pitchRef.refH - 1) < 0.15 && fitDisagreement(prev, k, W, H) > 5) {
        const better = k.n > prev.n || (k.n === prev.n && k.err < prev.err);
        if (better) autoCalibs.pop();
        else { accept = false; pitchRef.t = t; } // keep the earlier fit; look again later
      }
      // No trustworthy fit here (too few landmarks in view): try again, less often each time.
      if (!k) pitchRetry = t + Math.min(4, 0.5 * 2 ** pitchFails++) - 1e-6;
      else pitchFails = 0;
      if (k && accept) {
        autoCalibs.push(k);
        pitchRef = { t, seg: cam.seg, cam: [cam.cam[0], cam.cam[1]], refH };
      }
      lap('pitch');
    }

    // Ball candidates: bright compact blobs, boosted where the neural detector agrees.
    // The best physically consistent path is chosen after the pass (linkBall).
    let cands = findBallBlobs(img, W, H, refH, persons);
    if (football) {
      // Ball model and the player model's ball class first; classic blobs only fill in, weakly.
      const mc = [];
      for (const d of dets) {
        if (d.label !== 'ball' || d.w > refH * 0.8) continue;
        const near = mc.find((c) => Math.hypot(c.x - d.x, c.y - d.y) < Math.max(d.w, 4));
        if (near) near.q = Math.min(0.97, Math.max(near.q, d.score) + 0.1);
        else mc.push({ x: d.x, y: d.y, w: Math.max(3, d.w), h: Math.max(3, d.h), q: Math.min(0.95, d.score), model: true });
      }
      for (const c of cands) if (!mc.some((m) => Math.hypot(m.x - c.x, m.y - c.y) < refH * 0.3)) mc.push({ ...c, q: c.q * 0.35 });
      cands = mc.sort((a, b) => b.q - a.q).slice(0, 25);
    } else {
      for (const d of dets) {
        if (d.label !== 'sports ball' || d.w > refH * 0.6 || d.h > refH * 0.6) continue;
        const near = cands.find((c) => Math.hypot(c.x - d.x, c.y - d.y) < Math.max(d.w, d.h, 4));
        if (near) near.q = Math.min(0.95, near.q + d.score);
      }
    }
    const grassCol = grassLab(img, W, H);
    if (ballLut) {
      for (const b of findColourBlobs(img, W, H, refH, ballLut, persons)) {
        if (!cands.some((c) => Math.hypot(c.x - b.x, c.y - b.y) < refH * 0.3)) cands.push(b);
      }
    }
    for (const c of cands) {
      c.u = c.x - cam.cam[0];
      c.v = c.y - cam.cam[1];
      c.lab = centreLab(img, W, H, c); // the ball's colour is learned over the clip (ball.js)
    }
    if (!ballLut) {
      if (grassCol && grassSamples.length < 500) grassSamples.push(grassCol);
      for (const c of cands) {
        if (!c.lab || c.q < 0.5 || !(c.model || !football)) continue;
        const inPerson = persons.some((p) => Math.abs(c.x - p.x) < p.w * 0.6 && c.y > p.y - p.h / 2 && c.y < p.y + p.h * 0.8);
        if (!inPerson) colourSamples.push(c.lab);
      }
      if (colourSamples.length >= 12 && colourSamples.length % 4 === 0) {
        const col = ballColourFrom(colourSamples.slice(-200), grassSamples);
        if (col) ballLut = colourLut(col, BALL_PIXEL_DIST);
      }
    }
    for (const p of persons) p.col = jerseyColor(img, W, H, p);
    const tracked = tracker.update(persons, cam.cam);
    // Players' feet (pan-free) for the ball tracker: the ball is often hidden at someone's feet.
    const feet = tracked.map((p) => ({ id: p.id, h: p.h, u: p.x - cam.cam[0], v: p.y + p.h / 2 - cam.cam[1] }));
    ballCands.push({ cands, refH, seg: cam.seg, cam: [cam.cam[0], cam.cam[1]], players: feet, grass: grassCol });
    for (const tr of tracked) {
      if (tr.label && tr.label !== 'person') {
        const v = roleVotes.get(tr.id) || {};
        v[tr.label] = (v[tr.label] || 0) + 1;
        roleVotes.set(tr.id, v);
      }
      const c = tr.col;
      if (!c) continue;
      const list = colorSamples.get(tr.id) || [];
      if (list.length < 300) list.push(c);
      colorSamples.set(tr.id, list);
    }
    // Live preview: the tracker run over the last few seconds (the most confident detection of a
    // single frame is often a boot or the penalty spot). The final path is chosen after the pass.
    const recent = [];
    for (let k = ballCands.length - 1; k >= 0 && recent.length < Math.round(PREVIEW_S * fps) && ballCands[k].seg === cam.seg; k--) recent.unshift(ballCands[k]);
    const best = recent.length >= 3 ? trackBall(recent, step, W).at(-1) : null;
    frames.push({
      t: +t.toFixed(3),
      p: tracked.map((p) => [p.id, r1(p.x), r1(p.y), r1(p.w), r1(p.h)]),
      b: best ? [r1(best.x), r1(best.y), r1(best.w), r1(best.h)] : null, // live preview only
      cam: [r1(cam.cam[0]), r1(cam.cam[1])], // cumulative pan (see camera.js)
      seg: cam.seg, // shot index: increments at each cut
      mh: r1(refH), // median player height (close-ups have huge players)
      np: persons.length,
      wide: true,
      g: +grass.toFixed(2),
    });
    const frac = Math.min(1, (t + step) / dur);
    const el = (performance.now() - started) / 1000;
    onProgress?.(frac, el / frac - el, frames.at(-1));
  }

  const path = trackBall(ballCands, step, W);
  frames.forEach((f, i) => {
    const b = path[i];
    f.b = b ? [r1(b.x), r1(b.y), r1(b.w), r1(b.h)] : null;
    // Position inferred, not seen: between detections (blurred) or at the feet of the player
    // hiding it.
    if (b?.interp || b?.hidden) f.bi = 1;
    else delete f.bi;
  });

  // Drop very short-lived IDs (detector noise).
  const counts = new Map();
  for (const f of frames) for (const p of f.p) counts.set(p[0], (counts.get(p[0]) || 0) + 1);
  const minFrames = Math.max(3, Math.round(fps * 0.5));
  for (const f of frames) f.p = f.p.filter((p) => counts.get(p[0]) >= minFrames);
  const players = {};
  for (const [id, n] of counts) {
    if (n < minFrames) continue;
    const s = colorSamples.get(id);
    const lab = s && s.length ? [0, 1, 2].map((k) => median(s.map((c) => c[k]))) : null;
    const votes = roleVotes.get(id);
    const role = votes ? Object.entries(votes).sort((a, b) => b[1] - a[1])[0][0] : null;
    players[id] = { n, lab, color: lab ? labToRgb(lab) : null, team: lab ? 0 : 2, name: '', ...(role ? { role } : {}) };
  }
  for (const k in prof) prof[k] = Math.round(prof[k]);
  const score = scoreChanges(thumbs, W);
  // Join pieces of the same player's track within a shot; IDs become 1, 2, 3...
  const linked = relinkTracks(frames, players);
  return { frames, players: linked.players, ballCands, autoCalibs, skipped, prof, score };
}

const r1 = (v) => Math.round(v * 10) / 10;

/** Colour (Lab) at the middle of a detection: per-channel median of the central pixels. */
function centreLab(img, W, H, c) {
  const r = Math.max(1, Math.floor(c.w * 0.2));
  const cx = Math.round(c.x), cy = Math.round(c.y);
  const ch = [[], [], []];
  for (let y = Math.max(0, cy - r); y <= Math.min(H - 1, cy + r); y++) {
    for (let x = Math.max(0, cx - r); x <= Math.min(W - 1, cx + r); x++) {
      const i = (y * W + x) * 4;
      ch[0].push(img[i]); ch[1].push(img[i + 1]); ch[2].push(img[i + 2]);
    }
  }
  if (!ch[0].length) return null;
  return rgbToLab(ch.map(median)).map(r1);
}
const median = (a) => { const s = [...a].sort((p, q) => p - q); return s[s.length >> 1]; };

/** Mean Lab colour of the chest, ignoring grass (incl. pixels blended with it) and skin. */
function jerseyColor(img, W, H, b) {
  const x0 = Math.max(0, Math.round(b.x - b.w * 0.25)), x1 = Math.min(W - 1, Math.round(b.x + b.w * 0.25));
  // Chest to waist: above this is head and neck, below are shorts.
  const y0 = Math.max(0, Math.round(b.y - b.h * 0.24)), y1 = Math.min(H - 1, Math.round(b.y + b.h * 0.03));
  const stepPx = Math.max(1, Math.round((x1 - x0) / 12));
  const s = [0, 0, 0];
  let n = 0;
  for (let y = y0; y <= y1; y += stepPx) {
    for (let x = x0; x <= x1; x += stepPx) {
      const i = (y * W + x) * 4;
      const R = img[i], G = img[i + 1], B = img[i + 2];
      if (isGrass(R, G, B) || (G >= R && G > B + 15)) continue;
      const lab = rgbToLab([R, G, B]);
      if (lab[0] > 40 && lab[1] > 4 && lab[1] < 28 && lab[2] > 10 && lab[2] < 38) continue; // skin
      s[0] += lab[0]; s[1] += lab[1]; s[2] += lab[2]; n++;
    }
  }
  return n >= 4 ? s.map((v) => v / n) : null;
}

// ---------- colour space ----------
const lin = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
const unlin = (v) => 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055);
const fLab = (t) => (t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116);
const fInv = (t) => (t ** 3 > 216 / 24389 ? t ** 3 : (116 * t - 16) / (24389 / 27));

export function rgbToLab([R, G, B]) {
  const r = lin(R), g = lin(G), b = lin(B);
  const x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047;
  const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  const z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883;
  const fx = fLab(x), fy = fLab(y), fz = fLab(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

export function labToRgb([L, a, b]) {
  const fy = (L + 16) / 116, fx = fy + a / 500, fz = fy - b / 200;
  const x = fInv(fx) * 0.95047, y = fInv(fy), z = fInv(fz) * 1.08883;
  const r = 3.2406 * x - 1.5372 * y - 0.4986 * z;
  const g = -0.9689 * x + 1.8758 * y + 0.0415 * z;
  const bb = 0.0557 * x - 0.204 * y + 1.057 * z;
  return [r, g, bb].map((v) => Math.round(Math.max(0, Math.min(255, unlin(Math.max(0, v))))));
}

// Lightness matters less than hue: shadows and broadcast grading shift L a lot.
const dLab = (p, q) => Math.sqrt(0.35 * (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2);

/**
 * Split players into two teams by jersey colour, robust to referees and goalkeepers.
 * Trimmed 2-means: players far from both centres do not pull the centres, and each player's
 * error is capped, so a lone referee can never claim a whole cluster. Every pair of the most-seen
 * players is tried as a starting point and the split with the lowest capped error wins.
 * Players far from their team's colour become "other" (team 2).
 */
export function clusterTeams(players) {
  const all = Object.keys(players);
  // Referees (from the football model) never belong to a team.
  const ids = all.filter((id) => players[id].n >= 3 && (players[id].lab || players[id].color) && players[id].role !== 'referee');
  for (const id of all) if (!ids.includes(id)) players[id].team = 2;
  if (ids.length < 2) return;
  const pts = ids.map((id) => players[id].lab || rgbToLab(players[id].color)); // older projects only stored RGB
  const wts = ids.map((id) => Math.sqrt(players[id].n));
  const CAP = 25;
  const seeds = ids.map((_, i) => i).sort((a, b) => wts[b] - wts[a]).slice(0, 14);
  let best = null;
  for (let a = 0; a < seeds.length; a++) {
    for (let b = a + 1; b < seeds.length; b++) {
      let c = [pts[seeds[a]], pts[seeds[b]]];
      if (dLab(c[0], c[1]) < 15) continue;
      let assign = [];
      for (let it = 0; it < 15; it++) {
        assign = pts.map((p) => (dLab(p, c[0]) <= dLab(p, c[1]) ? 0 : 1));
        c = [0, 1].map((k) => {
          let sum = [0, 0, 0], w = 0;
          pts.forEach((p, i) => {
            if (assign[i] !== k || dLab(p, c[k]) > CAP) return;
            sum = sum.map((v, j) => v + p[j] * wts[i]);
            w += wts[i];
          });
          return w ? sum.map((v) => v / w) : c[k];
        });
      }
      const err = pts.reduce((e, p, i) => e + wts[i] * Math.min(CAP, dLab(p, c[assign[i]])) ** 2, 0);
      if (!best || err < best.err) best = { err, c, assign };
    }
  }
  if (!best) return;
  const dist = pts.map((p, i) => dLab(p, best.c[best.assign[i]]));
  const limit = [0, 1].map((k) => {
    const d = dist.filter((_, i) => best.assign[i] === k).sort((x, y) => x - y);
    return Math.max(20, 2.5 * (d[d.length >> 1] || 0));
  });
  ids.forEach((id, i) => {
    const k = best.assign[i];
    players[id].team = dist[i] > limit[k] ? 2 : k;
  });
  // Display colour: same hue as the team centre but vivid (broadcast footage is washed out).
  // Near-neutral kits (white, black, grey) keep their own colour.
  return best.c.map(([L, a, b]) => {
    const C = Math.hypot(a, b);
    const lab = C > 8 ? [Math.min(70, Math.max(45, L)), (a / C) * 60, (b / C) * 60] : [L, a, b];
    return '#' + labToRgb(lab).map((v) => v.toString(16).padStart(2, '0')).join('');
  });
}
