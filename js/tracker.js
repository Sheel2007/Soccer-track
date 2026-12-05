// Multi-object tracker: greedy IoU + centre-distance association with constant-velocity prediction.
// Camera motion is cancelled: predictions move with the pan (see camera.js), and velocities are
// measured in pan-free pixels, so a fast pan neither breaks tracks nor reads as players running.

function iou(a, b) {
  const ax0 = a.x - a.w / 2, ay0 = a.y - a.h / 2, ax1 = a.x + a.w / 2, ay1 = a.y + a.h / 2;
  const bx0 = b.x - b.w / 2, by0 = b.y - b.h / 2, bx1 = b.x + b.w / 2, by1 = b.y + b.h / 2;
  const iw = Math.max(0, Math.min(ax1, bx1) - Math.max(ax0, bx0));
  const ih = Math.max(0, Math.min(ay1, by1) - Math.max(ay0, by0));
  const inter = iw * ih;
  return inter / (a.w * a.h + b.w * b.h - inter + 1e-9);
}

const colDist = (p, q) => Math.sqrt(0.35 * (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2);

export class Tracker {
  constructor({ maxMissed = 8, minHits = 2 } = {}) {
    this.tracks = [];
    this.nextId = 1;
    this.maxMissed = maxMissed;
    this.minHits = minHits;
  }

  /** Forget all tracks (after a camera cut); IDs keep counting up. */
  reset() {
    this.tracks = [];
    this.cam = null;
  }

  /**
   * @param dets detections in screen pixels
   * @param cam cumulative camera displacement [Dx, Dy] of this frame (pitch point: x - Dx fixed)
   */
  update(dets, cam = null) {
    // Camera displacement since the previous frame.
    const dx = cam && this.cam ? cam[0] - this.cam[0] : 0, dy = cam && this.cam ? cam[1] - this.cam[1] : 0;
    if (cam) this.cam = [cam[0], cam[1]];
    // Predict.
    for (const t of this.tracks) {
      t.pred = { x: t.box.x + dx + t.vx, y: t.box.y + dy + t.vy, w: t.box.w, h: t.box.h };
    }
    const pairs = [];
    this.tracks.forEach((t, ti) =>
      dets.forEach((d, di) => {
        const ov = iou(t.pred, d);
        const dist = Math.hypot(t.pred.x - d.x, t.pred.y - d.y) / Math.max(t.box.h, d.h);
        const sizeRatio = Math.max(d.h / t.box.h, t.box.h / d.h);
        // Shirt colour (Lab) stops IDs jumping between players of different teams.
        const cd = t.col && d.col ? colDist(t.col, d.col) : 0;
        if ((ov > 0.1 || dist < 0.6) && sizeRatio < 1.8 && cd < 30) pairs.push({ ti, di, score: ov - 0.5 * dist - 0.01 * cd });
      })
    );
    pairs.sort((a, b) => b.score - a.score);
    const usedT = new Set(), usedD = new Set();
    for (const p of pairs) {
      if (usedT.has(p.ti) || usedD.has(p.di)) continue;
      usedT.add(p.ti);
      usedD.add(p.di);
      const t = this.tracks[p.ti], d = dets[p.di];
      t.vx = 0.6 * t.vx + 0.4 * (d.x - t.box.x - dx);
      t.vy = 0.6 * t.vy + 0.4 * (d.y - t.box.y - dy);
      t.box = { ...d };
      if (d.col) t.col = t.col ? t.col.map((v, j) => 0.8 * v + 0.2 * d.col[j]) : d.col;
      t.missed = 0;
      t.hits++;
      t.det = p.di;
    }
    this.tracks.forEach((t, ti) => {
      if (!usedT.has(ti)) {
        t.missed++;
        t.box = { ...t.pred };
        t.det = -1;
      }
    });
    dets.forEach((d, di) => {
      if (!usedD.has(di)) this.tracks.push({ id: this.nextId++, box: { ...d }, col: d.col || null, vx: 0, vy: 0, missed: 0, hits: 1, det: di });
    });
    this.tracks = this.tracks.filter((t) => t.missed <= this.maxMissed);
    // Report only confirmed, currently-seen tracks (short gaps are interpolated at playback time).
    return this.tracks.filter((t) => t.hits >= this.minHits && t.missed === 0).map((t) => ({ id: t.id, ...t.box, det: t.det }));
  }
}
