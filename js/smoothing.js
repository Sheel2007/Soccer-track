// Offline clean-up of tracked boxes before they are shown or turned into pitch positions.
//
// Detector boxes on broadcast footage are noisy: the same player's box height can swing by 2×
// between frames (legs merged with the grass, an arm included or not). The feet point (box bottom)
// is what maps a player onto the pitch, so that noise becomes metres of jitter on the board.
// Here each track is cleaned in the camera's pan-free frame, so camera motion is not smoothed away:
//   1. a robust height per track (upper quartile over a sliding window; boxes are more often
//      truncated than too tall),
//   2. feet = head + robust height when the box is clearly truncated, else the box bottom,
//   3. Gaussian smoothing over time of x, feet and size, never across a camera cut or a long gap.

const HEIGHT_WIN = 0.8; // s, half-window for the robust height
const SIGMA_POS = 0.18; // s, position smoothing
const SIGMA_SIZE = 0.35; // s, size smoothing
const MAX_GAP = 0.6; // s, a longer gap splits a track into separate runs

function quantile(arr, q) {
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.round((s.length - 1) * q)))];
}

function gauss(run, key, sigma) {
  const out = new Array(run.length);
  for (let i = 0; i < run.length; i++) {
    let s = 0, w = 0;
    for (let j = i; j >= 0 && run[i].t - run[j].t <= 3 * sigma; j--) {
      const k = Math.exp(-(((run[i].t - run[j].t) / sigma) ** 2) / 2);
      s += run[j][key] * k; w += k;
    }
    for (let j = i + 1; j < run.length && run[j].t - run[i].t <= 3 * sigma; j++) {
      const k = Math.exp(-(((run[j].t - run[i].t) / sigma) ** 2) / 2);
      s += run[j][key] * k; w += k;
    }
    out[i] = s / w;
  }
  return out;
}

/**
 * @param series [{t, x, y, w, h}] one track, in time order (screen pixels)
 * @param camOf t → {cam:[dx,dy], seg}
 * @returns new series with cleaned x, y, w, h (screen pixels) and the raw box kept as `raw`
 */
export function cleanTrack(series, camOf) {
  if (series.length < 2) return series;
  // Pan-free coordinates and runs.
  const pts = series.map((p) => {
    const c = camOf(p.t);
    return { ...p, seg: c.seg, cx: c.cam[0], cy: c.cam[1], u: p.x - c.cam[0], top: p.y - p.h / 2 - c.cam[1], bot: p.y + p.h / 2 - c.cam[1] };
  });
  const runs = [];
  let run = [pts[0]];
  for (let i = 1; i < pts.length; i++) {
    if (pts[i].seg !== pts[i - 1].seg || pts[i].t - pts[i - 1].t > MAX_GAP) { runs.push(run); run = []; }
    run.push(pts[i]);
  }
  runs.push(run);

  const out = [];
  for (const r of runs) {
    // 1. robust height
    for (const p of r) {
      const hs = r.filter((q) => Math.abs(q.t - p.t) <= HEIGHT_WIN).map((q) => q.h);
      p.rh = hs.length >= 3 ? quantile(hs, 0.75) : p.h;
    }
    // 2. feet: a short box has lost its legs (far more common than losing the head)
    for (const p of r) p.feet = p.h < p.rh * 0.85 ? p.top + p.rh : p.bot;
    // 3. smoothing
    const u = gauss(r, 'u', SIGMA_POS), feet = gauss(r, 'feet', SIGMA_POS);
    const h = gauss(r, 'rh', SIGMA_SIZE), w = gauss(r, 'w', SIGMA_SIZE);
    r.forEach((p, i) => {
      const fy = feet[i] + p.cy;
      out.push({ t: p.t, x: u[i] + p.cx, y: fy - h[i] / 2, w: w[i], h: h[i], raw: [p.x, p.y, p.w, p.h] });
    });
  }
  return out;
}

/** Light smoothing of the ball path (pan-free), keeping sharp changes of direction mostly intact. */
export function cleanBall(series, camOf, sigma = 0.06) {
  if (series.length < 3) return series;
  const pts = series.map((b) => { const c = camOf(b.t); return { ...b, seg: c.seg, cx: c.cam[0], cy: c.cam[1], u: b.x - c.cam[0], v: b.y - c.cam[1] }; });
  const out = [];
  let run = [pts[0]];
  const flush = () => {
    const u = gauss(run, 'u', sigma), v = gauss(run, 'v', sigma);
    run.forEach((p, i) => out.push({ t: p.t, x: u[i] + p.cx, y: v[i] + p.cy, w: p.w, h: p.h }));
  };
  for (let i = 1; i < pts.length; i++) {
    if (pts[i].seg !== pts[i - 1].seg || pts[i].t - pts[i - 1].t > 0.35) { flush(); run = []; }
    run.push(pts[i]);
  }
  flush();
  return out;
}
