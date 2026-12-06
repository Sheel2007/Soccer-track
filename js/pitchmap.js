// Image ↔ pitch mapping that follows the camera.
//
// Each sampled frame stores the cumulative camera pan (frame.cam) and a shot index (frame.seg)
// that increments at every cut. A calibration made at one moment is shifted by the pan since
// then, so it stays valid for the whole shot. Without a calibration an approximate mapping is
// estimated from how player height changes with depth (perspective), good enough for a board view.
import { applyH, invertH, PITCH, solveHomography, fitHomography } from './homography.js?v=15';
import { PITCH_KEYPOINTS } from './yolo.js?v=15';

export const PLAYER_HEIGHT_M = 1.8;

/** Camera state at time t: interpolated pan within a shot, plus the shot index. */
export function camAt(project, t) {
  const fr = project.frames;
  if (!fr?.length || !fr[0].cam) return { cam: [0, 0], seg: 0 };
  let lo = 0, hi = fr.length - 1;
  if (t <= fr[0].t) return { cam: fr[0].cam, seg: fr[0].seg };
  if (t >= fr[hi].t) return { cam: fr[hi].cam, seg: fr[hi].seg };
  while (hi - lo > 1) {
    const m = (lo + hi) >> 1;
    if (fr[m].t <= t) lo = m; else hi = m;
  }
  const a = fr[lo], b = fr[hi];
  if (a.seg !== b.seg) return t - a.t < b.t - t ? { cam: a.cam, seg: a.seg } : { cam: b.cam, seg: b.seg };
  const k = (t - a.t) / (b.t - a.t);
  return { cam: [a.cam[0] + (b.cam[0] - a.cam[0]) * k, a.cam[1] + (b.cam[1] - a.cam[1]) * k], seg: a.seg };
}

const translate = (dx, dy) => [1, 0, dx, 0, 1, dy, 0, 0, 1];
function mul(A, B) {
  const C = new Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) C[r * 3 + c] = A[r * 3] * B[c] + A[r * 3 + 1] * B[3 + c] + A[r * 3 + 2] * B[6 + c];
  return C;
}

/** All user calibrations (one per shot). Older projects stored a single `calib`. */
export function calibrations(project) {
  if (!project.calibs) project.calibs = project.calib ? [{ ...project.calib, seg: project.calib.seg ?? 0 }] : [];
  return project.calibs;
}

/**
 * Homography pair valid at time t, or null.
 * @param approx also return the estimated (uncalibrated) mapping when there is no calibration
 * @returns {{H, Hinv, approx:boolean}|null}
 */
export function calibAt(project, t, approx = false) {
  const { cam, seg } = camAt(project, t);
  const user = calibrations(project).find((k) => (k.seg ?? 0) === seg);
  if (user) return fromCalib(user, cam);
  const auto = autoAt(project, t, seg, cam);
  if (auto && (!auto.approx || approx)) return auto;
  return approx ? fromCalib(approxCalib(project, seg), cam) : null;
}

/** A stored calibration moved to the current camera pan. */
function fromCalib(c, cam) {
  if (c.model) {
    // Camera model: rotate the camera by the tracked pan instead of shifting the picture.
    const m = c.model;
    const p = poseAt(m, cam);
    return { ...camHomography(p.phi, p.tau, m.f, m.W, m.H), approx: true };
  }
  // Point now at p was at p - cam + c.cam when the calibration was made.
  const base = c.cam || [0, 0];
  const dx = base[0] - cam[0], dy = base[1] - cam[1];
  return {
    H: mul(c.H, translate(dx, dy)),
    Hinv: mul(translate(-dx, -dy), c.Hinv),
    approx: !!c.approx,
  };
}

// ---------- automatic calibration from detected pitch landmarks ----------

/**
 * Homography from detected pitch landmarks (RANSAC over 4-point fits, then least squares on the
 * inliers). kps: [{i, x, y}] in source pixels. Returns {H (image → pitch), Hinv, n, err} or null.
 */
export function homographyFromKeypoints(kps, W, Himg = (W * 9) / 16) {
  if (kps.length < 4) return null;
  const img = kps.map((k) => [k.x, k.y]), pit = kps.map((k) => PITCH_KEYPOINTS[k.i]);
  const thr = W * 0.02;
  const reproj = (G, i) => { const p = applyH(G, pit[i]); return Math.hypot(p[0] - img[i][0], p[1] - img[i][1]); };
  const collinear = (ids) => {
    for (let a = 0; a < 4; a++) for (let b = a + 1; b < 4; b++) for (let c = b + 1; c < 4; c++) {
      const [p, q, r] = [pit[ids[a]], pit[ids[b]], pit[ids[c]]];
      if (Math.abs((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])) < 20) return true;
    }
    return false;
  };
  const n = kps.length;
  const combos = [];
  if (n <= 12) {
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) for (let c = b + 1; c < n; c++) for (let d = c + 1; d < n; d++) combos.push([a, b, c, d]);
  } else {
    for (let k = 0; k < 600; k++) {
      const s = new Set();
      while (s.size < 4) s.add(Math.floor(Math.random() * n));
      combos.push([...s]);
    }
  }
  let best = null;
  for (const ids of combos) {
    if (collinear(ids)) continue;
    const G = solveHomography(ids.map((i) => pit[i]), ids.map((i) => img[i]));
    if (!G) continue;
    const inl = [];
    let err = 0;
    for (let i = 0; i < n; i++) { const e = reproj(G, i); if (e < thr) { inl.push(i); err += e; } }
    if (!best || inl.length > best.inl.length || (inl.length === best.inl.length && err < best.err)) best = { inl, err };
  }
  if (!best || best.inl.length < 5) return null;
  const G = fitHomography(best.inl.map((i) => pit[i]), best.inl.map((i) => img[i]));
  const H = G && invertH(G);
  if (!H) return null;
  const err = best.inl.reduce((s, i) => s + reproj(G, i), 0) / best.inl.length;
  // With few landmarks a loose fit can still be badly wrong (mirrored, tilted): require a tight
  // fit and a view that looks like the main camera (left→right along the pitch, bottom = near
  // touchline, the middle of the picture on or near the pitch).
  if (err > Math.max(3, W * MAX_FIT_ERR)) return null;
  if (!mainCameraView(H, W, Himg)) return null;
  return { H, Hinv: G, n: best.inl.length, err };
}

/** Mean reprojection error allowed for a landmark fit, as a share of frame width. */
const MAX_FIT_ERR = 0.007;

function mainCameraView(H, W, Himg) {
  const P = (x, y) => applyH(H, [x * W, y * Himg]);
  const bl = P(0.3, 0.85), br = P(0.7, 0.85), mid = P(0.5, 0.55);
  if (![bl, br, mid].every(([x, y]) => Number.isFinite(x) && Number.isFinite(y) && x > -20 && x < PITCH.length + 20 && y > -20 && y < PITCH.width + 25)) return false;
  return br[0] > bl[0] && bl[1] > mid[1] && br[1] > mid[1];
}

/**
 * Median distance (m) between where two landmark fits put the same image points, the older one
 * moved by the camera pan in between. Large = at least one of them is wrong (or the camera zoomed).
 */
export function fitDisagreement(a, b, W, Himg) {
  const Ha = normH(mulH(a.H, translate(a.cam[0] - b.cam[0], a.cam[1] - b.cam[1])));
  const ds = [];
  for (const x of [0.2, 0.5, 0.8]) for (const y of [0.45, 0.65, 0.85]) {
    const p = applyH(Ha, [x * W, y * Himg]), q = applyH(b.H, [x * W, y * Himg]);
    ds.push(Math.hypot(p[0] - q[0], p[1] - q[1]));
  }
  ds.sort((p, q) => p - q);
  return ds[ds.length >> 1];
}

const mulH = (A, B) => mul(A, B);
const normH = (H) => H.map((v) => v / H[8]);

/**
 * Calibration at time t from the automatic keyframes of this shot. Each keyframe is shifted by
 * the camera pan since it was taken. Between two keyframes the mapping is either a blend of the
 * two or one keyframe alone, whichever keeps the tracked players on the pitch over that stretch:
 * a landmark fit is sometimes wrong (few landmarks, a zoom the pan shift does not follow), and
 * blending towards a wrong fit drags the whole stretch off the pitch.
 */
function autoAt(project, t, seg, cam) {
  const plan = autoPlan(project, seg);
  if (!plan) return null;
  const { ks, choice } = plan;
  let i = 0;
  while (i < ks.length && ks[i].t <= t) i++;
  const o = choice[i];
  if (o.approx) return { approx: true, ...fromCalib(approxCalib(project, seg), cam) };
  const H = o.H(t, cam);
  const Hinv = H && invertH(H);
  return Hinv ? { H, Hinv, approx: false, auto: true } : null;
}

const shiftedH = (k, cam) => normH(mulH(k.H, translate(k.cam[0] - cam[0], k.cam[1] - cam[1])));

/**
 * Blend of two mappings with weight w on b: the pitch positions of four image points are blended
 * and a homography refitted through them (blending the matrices themselves can pass through a
 * degenerate one and throw points hundreds of metres away).
 */
function blendH(Ha, Hb, w, W, Himg) {
  const img = [[0.1 * W, 0.5 * Himg], [0.9 * W, 0.5 * Himg], [0.9 * W, 0.95 * Himg], [0.1 * W, 0.95 * Himg]];
  const pit = img.map((q) => {
    const pa = applyH(Ha, q), pb = applyH(Hb, q);
    return [pa[0] + (pb[0] - pa[0]) * w, pa[1] + (pb[1] - pa[1]) * w];
  });
  return solveHomography(img, pit) || (w < 0.5 ? Ha : Hb);
}

const autoCache = new WeakMap();
const PICK_WINDOW_S = 12; // keyframes this far from a stretch may stand in for its own two

/**
 * Height (m) a player box implies under mapping H: the box height in pixels times the ground
 * scale across the picture at the feet. About 2 m when H is right (boxes have some margin).
 * The landmark model sometimes labels the goal area as the penalty area (and the "D" as the
 * centre circle) on close views near a goal; such a fit is self-consistent but about three
 * times too large, and players come out 4 m tall.
 */
function impliedHeight(H, x, y, h) {
  const a = applyH(H, [x - h / 2, y + h / 2]), b = applyH(H, [x + h / 2, y + h / 2]);
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}
const HEIGHT_OK = [1.3, 2.9]; // median implied height of a trustworthy fit
const HEIGHT_PLAUSIBLE = [1, 3.4]; // one player under a usable mapping

function autoPlan(project, seg) {
  let c = autoCache.get(project);
  if (!c || c.autoCalibs !== project.autoCalibs || c.frames !== project.frames) {
    c = { autoCalibs: project.autoCalibs, frames: project.frames, segs: new Map() };
    autoCache.set(project, c);
  }
  if (c.segs.has(seg)) return c.segs.get(seg);
  const frames = project.frames.filter((f) => f.seg === seg && f.p?.length);
  // Keyframes whose scale fits the players around them.
  const ks = (project.autoCalibs || []).filter((k) => {
    if (k.seg !== seg) return false;
    const hs = [];
    for (const f of frames) {
      if (Math.abs(f.t - k.t) > 0.5) continue;
      const H = shiftedH(k, f.cam || [0, 0]);
      for (const [, x, y, , h] of f.p) hs.push(impliedHeight(H, x, y, h));
    }
    if (hs.length < 3) return true;
    hs.sort((a, b) => a - b);
    const m = hs[hs.length >> 1];
    return m >= HEIGHT_OK[0] && m <= HEIGHT_OK[1];
  }).sort((a, b) => a.t - b.t);
  let plan = null;
  if (ks.length) {
    const W = project.W, Himg = project.H || (W * 9) / 16;
    // Players a mapping puts off the pitch (with a margin for the run-off) or at an impossible size.
    const bad = (fs, o) => {
      let n = 0;
      for (const f of fs) {
        const cam = f.cam || [0, 0];
        const H = o.approx ? fromCalib(approxCalib(project, seg), cam).H : o.H(f.t, cam);
        for (const [, x, y, , h] of f.p) {
          const [mx, my] = H ? applyH(H, [x, y + h / 2]) : [NaN, NaN];
          const ih = H ? impliedHeight(H, x, y, h) : NaN;
          if (!(mx > -4 && mx < PITCH.length + 4 && my > -4 && my < PITCH.width + 4)) n++;
          else if (!(ih >= HEIGHT_PLAUSIBLE[0] && ih <= HEIGHT_PLAUSIBLE[1])) n++;
        }
      }
      return n;
    };
    const single = (k) => ({ H: (t, cam) => shiftedH(k, cam) });
    const choice = [];
    for (let i = 0; i <= ks.length; i++) {
      const a = ks[i - 1], b = ks[i];
      const t0 = a ? a.t : -Infinity, t1 = b ? b.t : Infinity;
      const fs = frames.filter((f) => f.t >= t0 && f.t < t1);
      const opts = [];
      if (a && b) opts.push({ H: (t, cam) => blendH(shiftedH(a, cam), shiftedH(b, cam), (t - a.t) / (b.t - a.t), W, Himg) });
      else opts.push(single(a || b));
      // Other keyframes of the shot close to this stretch, each on its own.
      for (const k of ks) {
        if (k === (a || b) && !(a && b)) continue;
        const gap = Math.max(0, t0 - k.t, k.t - t1);
        if (gap <= PICK_WINDOW_S) opts.push(single(k));
      }
      opts.push({ approx: true }); // estimate from player sizes (see approxCalib)
      let best = opts[0];
      if (fs.length) {
        const pts = fs.reduce((s, f) => s + f.p.length, 0);
        let bestBad = bad(fs, opts[0]);
        // Another option must clearly beat the default (blend of the two nearest, or the nearest).
        const defaultBad = bestBad;
        for (const o of opts.slice(1)) {
          // The rough size-based estimate only when the landmark fits are clearly wrong here.
          if (o.approx && defaultBad < 0.25 * pts) continue;
          const n = bad(fs, o);
          if (n < bestBad - Math.max(2, 0.03 * pts)) { best = o; bestBad = n; }
        }
      }
      choice.push(best);
    }
    plan = { ks, choice };
  }
  c.segs.set(seg, plan);
  return plan;
}

const approxCache = new WeakMap();

// ---------- broadcast camera model ----------
// Main broadcast camera: level with the halfway line, behind the near touchline, looking across.
// Pitch coords: X along the length (0..105), Y across (0 = far touchline, 68 = near), Z up.
const CAM_BACK = 35; // m behind the near touchline
const CAM_UP = 22; // m above the pitch

function camBasis(phi, tau) {
  const d = [Math.sin(phi) * Math.cos(tau), -Math.cos(phi) * Math.cos(tau), -Math.sin(tau)];
  const r = [Math.cos(phi), Math.sin(phi), 0];
  const u = [d[1] * r[2] - d[2] * r[1], d[2] * r[0] - d[0] * r[2], d[0] * r[1] - d[1] * r[0]];
  return { d, r, u };
}
const C0 = [PITCH.length / 2, PITCH.width + CAM_BACK, CAM_UP];

/** Ground homography (image → pitch metres) for a camera with pan phi, tilt tau, focal f (px). */
function camHomography(phi, tau, f, W, H) {
  const C = C0;
  const { d, r, u } = camBasis(phi, tau);
  // pitch (X,Y,1) → camera-relative vector v = (X - Cx, Y - Cy, -Cz)
  const M = [1, 0, -C[0], 0, 1, -C[1], 0, 0, -C[2]];
  const R = [...r, ...u, ...d];
  const A = [f, 0, W / 2, 0, -f, H / 2, 0, 0, 1];
  const G = mul(A, mul(R, M)); // pitch → image
  return { H: invertH(G), Hinv: G };
}

/** Pan/tilt of the camera at a frame, from the fitted pose at the shot's first frame. */
const poseAt = (m, cam) => ({ phi: m.phi - Math.atan((cam[0] - m.cam0[0]) / m.f), tau: m.tau - Math.atan((cam[1] - m.cam0[1]) / m.f) });

/**
 * How badly a camera explains the players (mean, ~0.03 for a good fit): each player's pixel
 * height should match 1.8 m at the ground point under their feet, and they should be on the pitch.
 * obs: [{x, y (feet), h, dx, dy (pan since the shot's first frame)}]
 */
function heightLoss(sample, phi0, tau0, f, W, H) {
  const C = C0;
  let e = 0;
  for (const o of sample) {
    const phi = phi0 - Math.atan(o.dx / f), tau = tau0 - Math.atan(o.dy / f);
    const { d, r, u } = camBasis(phi, tau);
    const a = (o.x - W / 2) / f, b = (o.y - H / 2) / f;
    const ray = [d[0] + a * r[0] - b * u[0], d[1] + a * r[1] - b * u[1], d[2] + a * r[2] - b * u[2]];
    if (ray[2] >= -1e-3) { e += 4; continue; } // feet above the horizon
    const s = -C[2] / ray[2];
    const X = C[0] + s * ray[0], Y = C[1] + s * ray[1];
    // Head 1.8 m above the feet, projected back into the image.
    const v = [X - C[0], Y - C[1], PLAYER_HEIGHT_M - C[2]];
    const zc = v[0] * d[0] + v[1] * d[1] + v[2] * d[2];
    const yc = v[0] * u[0] + v[1] * u[1] + v[2] * u[2];
    const yHead = H / 2 - (f * yc) / zc;
    const hp = o.y - yHead;
    const rel = hp > 0.5 ? Math.log(hp / o.h) : 3;
    e += Math.min(1, rel * rel);
    const out = Math.max(0, -2 - X, X - PITCH.length - 2, -2 - Y, Y - PITCH.width - 2);
    if (out > 0) e += Math.min(2, 0.02 * out * out + 0.2);
  }
  return e / sample.length;
}

const subsample = (arr, n) => (arr.length > n ? arr.filter((_, i) => i % Math.ceil(arr.length / n) === 0) : arr);

/**
 * Fit tilt and focal length of the shot's first frame from the players. Pan is not observable
 * from player sizes, so the shot is assumed to start looking at the middle of the pitch; later
 * pans from the camera tracker rotate the camera from there.
 */
function fitCameraModel(obs, W, H) {
  if (obs.length < 15) return null;
  const sample = subsample(obs, 500);
  const loss = (phi0, tau0, f) => heightLoss(sample, phi0, tau0, f, W, H);
  let best = { e: Infinity };
  const deg = Math.PI / 180;
  for (const phi of [0]) {
    for (let tau = 3; tau <= 45; tau += 2) {
      for (let k = 0; k < 14; k++) {
        const f = W * 0.7 * Math.pow(1.2, k);
        const e = loss(phi * deg, tau * deg, f);
        if (e < best.e) best = { e, phi: phi * deg, tau: tau * deg, f };
      }
    }
  }
  // Local refinement.
  let step = [1.5 * deg, 1 * deg, 0.1];
  for (let it = 0; it < 40; it++) {
    let improved = false;
    for (const [i, sgn] of [[1, 1], [1, -1], [2, 1], [2, -1]]) {
      const c = { ...best };
      if (i === 0) c.phi += sgn * step[0];
      else if (i === 1) c.tau += sgn * step[1];
      else c.f *= 1 + sgn * step[2];
      c.e = loss(c.phi, c.tau, c.f);
      if (c.e < best.e) { best = c; improved = true; }
    }
    if (!improved) step = step.map((v) => v / 2);
  }
  return best;
}

/**
 * Estimated mapping for one shot when the user has not calibrated it: a fitted broadcast camera
 * (see fitCameraModel). Falls back to spreading the picture over the pitch when there are too few
 * players. Positions are approximate (good for shape and which part of the pitch, not exact metres).
 */
function approxCalib(project, seg) {
  let bySeg = approxCache.get(project);
  if (!bySeg || bySeg.frames !== project.frames) {
    bySeg = { frames: project.frames, segs: new Map() };
    approxCache.set(project, bySeg);
  }
  if (bySeg.segs.has(seg)) return bySeg.segs.get(seg);
  const { W, H } = project;
  const obs = [];
  let cam0 = null;
  for (const f of project.frames) {
    if ((f.seg ?? 0) !== seg) continue;
    cam0 ??= f.cam || [0, 0];
    const cam = f.cam || [0, 0];
    // Feet and height of every detection; the fit is robust to individual bad boxes.
    for (const [, x, y, , h] of f.p) obs.push({ x, y: y + h / 2, h, dx: cam[0] - cam0[0], dy: cam[1] - cam0[1] });
  }
  const m = fitCameraModel(obs, W, H);
  let c;
  if (m && m.e < 0.25) {
    c = { model: { ...m, cam0: cam0 || [0, 0], W, H }, cam: cam0 || [0, 0], seg, approx: true };
    const h = camHomography(m.phi, m.tau, m.f, W, H);
    c.H = h.H; c.Hinv = h.Hinv;
  } else {
    const Hm = [PITCH.length / W, 0, 0, 0, PITCH.width / H, 0, 0, 0, 1];
    c = { H: Hm, Hinv: invertH(Hm), cam: cam0 || [0, 0], seg, approx: true };
  }
  bySeg.segs.set(seg, c);
  return c;
}

/** Fitted camera parameters of a shot (for debugging / display), or null. */
export function cameraModel(project, seg = 0) {
  return approxCalib(project, seg).model || null;
}

/**
 * Mapper for many points: map(t, x, y) → [mx, my] in metres, or null.
 * `calibrated` is true only when every shot that has players also has a user calibration.
 */
export function makeMapper(project, { approx = true } = {}) {
  const cache = new Map();
  const at = (t) => {
    const key = Math.round(t * 1000);
    if (!cache.has(key)) cache.set(key, calibAt(project, t, approx));
    return cache.get(key);
  };
  const segs = new Set(project.frames.filter((f) => f.p.length).map((f) => f.seg ?? 0));
  const cal = new Set([...calibrations(project), ...(project.autoCalibs || [])].map((c) => c.seg ?? 0));
  const calibrated = cal.size > 0 && [...segs].every((s) => cal.has(s));
  return {
    calibrated,
    anyCalibration: cal.size > 0,
    map(t, x, y) {
      const c = at(t);
      return c ? applyH(c.H, [x, y]) : null;
    },
    isApprox(t) {
      const c = at(t);
      return !c || c.approx;
    },
  };
}
