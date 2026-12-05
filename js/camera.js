// Camera motion between sampled frames: global image translation (pan/tilt) and hard cuts.
// Broadcast cameras mostly pan, which moves the whole picture sideways. Tracking that motion lets
// positions be expressed in a pan-free frame, so a single pitch calibration works for the whole shot.

const COARSE_W = 160;
const FINE_W = 320;

function grayCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return { c, ctx: c.getContext('2d', { willReadFrequently: true }), w, h };
}

function toGray(g, src) {
  g.ctx.drawImage(src, 0, 0, g.w, g.h);
  const d = g.ctx.getImageData(0, 0, g.w, g.h).data;
  const out = new Float32Array(g.w * g.h);
  for (let i = 0, j = 0; j < out.length; i += 4, j++) out[j] = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
  return out;
}

/** Mean absolute difference between cur and prev displaced by (dx, dy): cur(x, y) ≈ prev(x - dx, y - dy). */
function sad(prev, cur, w, h, dx, dy, margin, step) {
  let s = 0, n = 0;
  for (let y = margin; y < h - margin; y += step) {
    const py = y - dy;
    for (let x = margin; x < w - margin; x += step) {
      s += Math.abs(cur[y * w + x] - prev[py * w + (x - dx)]);
      n++;
    }
  }
  return s / n;
}

/** Sub-pixel offset of a minimum from three samples (parabola fit). */
const parabola = (a, b, c) => {
  const den = a - 2 * b + c;
  return den > 1e-6 ? Math.max(-0.5, Math.min(0.5, (a - c) / (2 * den))) : 0;
};

function search(prev, cur, w, h, cx, cy, rx, ry, step) {
  const margin = Math.max(Math.abs(cx) + rx, Math.abs(cy) + ry) + 1;
  let best = { dx: cx, dy: cy, e: Infinity };
  for (let dy = cy - ry; dy <= cy + ry; dy++) {
    for (let dx = cx - rx; dx <= cx + rx; dx++) {
      const e = sad(prev, cur, w, h, dx, dy, margin, step);
      if (e < best.e) best = { dx, dy, e };
    }
  }
  const f = (dx, dy) => sad(prev, cur, w, h, dx, dy, margin, step);
  const sx = parabola(f(best.dx - 1, best.dy), best.e, f(best.dx + 1, best.dy));
  const sy = parabola(f(best.dx, best.dy - 1), best.e, f(best.dx, best.dy + 1));
  return { dx: best.dx + sx, dy: best.dy + sy, e: best.e };
}

export class CameraTracker {
  constructor(W, H) {
    this.W = W;
    this.coarse = grayCanvas(COARSE_W, Math.max(32, Math.round((H * COARSE_W) / W)));
    this.fine = grayCanvas(FINE_W, Math.max(64, Math.round((H * FINE_W) / W)));
    this.prev = null;
    this.D = [0, 0]; // cumulative content displacement in source pixels
    this.seg = 0;
  }

  /**
   * Feed the next sampled frame. Returns {cam:[Dx,Dy], seg, cut}.
   * A point fixed on the pitch keeps the same (x - Dx, y - Dy) within a segment (until a cut).
   */
  push(src) {
    const c = toGray(this.coarse, src);
    const f = toGray(this.fine, src);
    let cut = false;
    if (this.prev) {
      const { coarse: g, fine: gf } = this;
      const a = search(this.prev.c, c, g.w, g.h, 0, 0, 12, 6, 2);
      // Big residual even at the best shift: the picture changed (replay, close-up, new camera).
      if (a.e > 28) {
        cut = true;
        this.seg++;
      } else {
        const k = gf.w / g.w;
        const b = search(this.prev.f, f, gf.w, gf.h, Math.round(a.dx * k), Math.round(a.dy * k), 2, 2, 2);
        const s = this.W / gf.w;
        this.D[0] += b.dx * s;
        this.D[1] += b.dy * s;
      }
    }
    this.prev = { c, f };
    return { cam: [this.D[0], this.D[1]], seg: this.seg, cut };
  }
}
