// Offline clip analysis: samples frames, detects players + ball, tracks IDs, samples jersey colours.
import { getDetector, toBox } from './vision.js';
import { Tracker } from './tracker.js';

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
 * Classic ball finder for wide shots, where the ball is a few pixels across and the neural
 * detector barely fires: local luminance peaks that are bright, near-white, compact (not part
 * of a pitch line) and surrounded by grass. Returns candidates with a 0–1 quality.
 */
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
      let grass = 0;
      for (const [dx, dy] of outer) { const j = ((y + dy) * W + x + dx) * 4; if (isGrass(img[j], img[j + 1], img[j + 2])) grass++; }
      if (grass < 7) continue;
      // Inside a player's body (shorts, socks, numbers) unless it is down at the feet.
      const body = persons.some((p) => Math.abs(x - p.x) < p.w * 0.5 && y > p.y - p.h / 2 && y < p.y + p.h * 0.3);
      if (body) continue;
      const atFeet = persons.some((p) => Math.abs(x - p.x) < p.w * 0.7 && y >= p.y + p.h * 0.3 && y < p.y + p.h * 0.6);
      // Pitch edge: grass below but ad boards / goal frame above.
      if (!atFeet) {
        let above = 0;
        for (const dx of [-R, 0, R]) {
          const yy = y - 2 * R;
          if (yy < 0) continue;
          const j = (yy * W + Math.min(W - 1, Math.max(0, x + dx))) * 4;
          if (isGrass(img[j], img[j + 1], img[j + 2])) above++;
        }
        if (above < 2) continue;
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

/**
 * @returns {Promise<{frames, players}>}
 * frames: [{t, p:[[id,x,y,w,h]], b:[x,y,w,h]|null}] in source video pixels.
 * players: {id: {color:[r,g,b], lab:[L,a,b], n}}
 */
export async function analyzeVideo(video, { fps, model, tiled, onProgress, isCancelled }) {
  const det = await getDetector({ model, categories: ['person', 'sports ball'], maxResults: 100, threshold: 0.1 });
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

  for (let t = 0; t < dur; t += step) {
    if (isCancelled()) break;
    await seek(video, Math.min(t, dur - 0.01));
    wctx.drawImage(video, 0, 0, W, H);
    const img = wctx.getImageData(0, 0, W, H).data;
    const dets = detectTiled(det, work, W, H, tiled);
    const minH = H * 0.025;
    const persons = nms(dets.filter((d) => d.label === 'person' && d.score >= 0.3 && d.h > minH && d.h > d.w * 0.9))
      .filter((p) => onGrass(img, W, H, p));
    if (persons.length >= 3) {
      const hs = persons.map((p) => p.h).sort((a, b) => a - b);
      refH = hs[hs.length >> 1];
    }

    // Ball candidates: bright compact blobs, boosted where the neural detector agrees.
    // The best physically consistent path is chosen after the pass (linkBall).
    const cands = findBallBlobs(img, W, H, refH, persons);
    for (const d of dets) {
      if (d.label !== 'sports ball' || d.w > refH * 0.6 || d.h > refH * 0.6) continue;
      const near = cands.find((c) => Math.hypot(c.x - d.x, c.y - d.y) < Math.max(d.w, d.h, 4));
      if (near) near.q = Math.min(0.95, near.q + d.score);
    }
    ballCands.push({ cands, refH });

    for (const p of persons) p.col = jerseyColor(img, W, H, p);
    const tracked = tracker.update(persons);
    for (const tr of tracked) {
      const c = tr.col;
      if (!c) continue;
      const list = colorSamples.get(tr.id) || [];
      if (list.length < 300) list.push(c);
      colorSamples.set(tr.id, list);
    }
    const best = cands.reduce((a, c) => (!a || c.q > a.q ? c : a), null);
    frames.push({
      t: +t.toFixed(3),
      p: tracked.map((p) => [p.id, r1(p.x), r1(p.y), r1(p.w), r1(p.h)]),
      b: best && best.q > 0.35 ? [r1(best.x), r1(best.y), r1(best.w), r1(best.h)] : null, // live preview only
    });
    const frac = Math.min(1, (t + step) / dur);
    const el = (performance.now() - started) / 1000;
    onProgress?.(frac, el / frac - el, frames.at(-1));
  }

  const path = linkBall(ballCands, step);
  frames.forEach((f, i) => {
    const b = path[i];
    f.b = b ? [r1(b.x), r1(b.y), r1(b.w), r1(b.h)] : null;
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
    players[id] = { n, lab, color: lab ? labToRgb(lab) : null, team: lab ? 0 : 2, name: '' };
  }
  return { frames, players, ballCands };
}

/**
 * Pick one ball position per frame (or none) so the path is both confident and physically
 * plausible. Dynamic programming over candidates: a frame without a ball costs a fixed amount,
 * a candidate costs -ln(quality), moving faster than a kicked ball is forbidden, and starting a
 * new chain (a jump) costs extra. Lone false positives are therefore skipped.
 */
export function linkBall(frames, dt) {
  const NONE = -Math.log(0.15);
  const RESTART = 2.2;
  const MAX_GAP = Math.max(2, Math.round(0.6 / dt));
  const n = frames.length;
  const best = new Array(n).fill(Infinity);
  const bestFrom = new Array(n).fill(null); // null = no ball in this frame, else candidate
  for (let i = 0; i < n; i++) {
    const prevBest = i ? best[i - 1] : 0;
    for (const c of frames[i].cands) {
      const em = -Math.log(Math.max(0.01, c.q));
      c.cost = em + prevBest + RESTART;
      c.back = null;
      // Ball speed limit: ~20 player heights per second (≈36 m/s) plus camera pan.
      const maxStep = frames[i].refH * 20 * dt;
      for (let g = 1; g <= MAX_GAP && i - g >= 0; g++) {
        for (const p of frames[i - g].cands) {
          const d = Math.hypot(c.x - p.x, c.y - p.y);
          const lim = maxStep * g;
          if (d > lim) continue;
          const cost = p.cost + em + 1.5 * (d / lim) ** 2 + (g - 1) * NONE;
          if (cost < c.cost) { c.cost = cost; c.back = p; c.backFrame = i - g; }
        }
      }
    }
    best[i] = prevBest + NONE;
    bestFrom[i] = null;
    for (const c of frames[i].cands) if (c.cost < best[i]) { best[i] = c.cost; bestFrom[i] = c; }
  }
  const out = new Array(n).fill(null);
  let i = n - 1;
  while (i >= 0) {
    let c = bestFrom[i];
    if (!c) { i--; continue; }
    // Follow a chain backwards until it was (re)started.
    for (;;) {
      out[i] = c;
      if (!c.back) { i--; break; }
      i = c.backFrame;
      c = c.back;
    }
  }
  return out;
}

const r1 = (v) => Math.round(v * 10) / 10;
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
  const ids = all.filter((id) => players[id].n >= 3 && (players[id].lab || players[id].color));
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
