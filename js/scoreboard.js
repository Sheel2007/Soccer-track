// Score changes read from the broadcaster's on-screen scoreboard.
//
// Broadcast footage carries a score bug (team names, score, clock) at a fixed place on screen.
// Once a second a small grey copy of the top of the picture is kept; after the analysis the
// scoreboard is found as the part of that band that stays the same whatever the camera shows, and
// a score change is a small patch inside it (a digit) that changes once and then stays changed.
// The clock changes too, but every second or two: patches next to it are ignored. Nothing is
// read as text, so it works for any broadcaster's design, and it gives up (returns null) when no
// scoreboard is found.

/** Share of the picture height kept (from the top). */
export const BAND = 0.15;
/** Downscale factor of the kept copy. */
const DS = 4;

/**
 * Grey copy of the top band of an RGBA image, DS times smaller.
 * @returns {{w:number, h:number, g:Uint8Array}}
 */
export function bandThumb(img, W, H) {
  const w = Math.floor(W / DS), h = Math.floor((H * BAND) / DS);
  const g = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let dy = 0; dy < DS; dy++) {
        let i = ((y * DS + dy) * W + x * DS) * 4;
        for (let dx = 0; dx < DS; dx++, i += 4) s += img[i] * 0.3 + img[i + 1] * 0.59 + img[i + 2] * 0.11;
      }
      g[y * w + x] = s / (DS * DS);
    }
  }
  return { w, h, g };
}

const SAME = 22; // grey levels: a pixel unchanged
const CHANGED = 35; // grey levels: a pixel clearly changed

/**
 * @param thumbs [{t, w, h, g}] in time order (about one a second)
 * @returns {{box:[x0,y0,x1,y1] (source pixels), changes:[{t, side:'left'|'right'|null}]}|null}
 */
export function scoreChanges(thumbs, W) {
  if (thumbs.length < 30) return null;
  const { w, h } = thumbs[0];
  const N = w * h;
  // 1. Per-pixel median over up to 200 thumbs spread over the clip.
  const pick = [];
  const step = Math.max(1, thumbs.length / 200);
  for (let k = 0; k < thumbs.length; k += step) pick.push(thumbs[Math.floor(k)].g);
  const med = new Uint8Array(N);
  const col = new Uint8Array(pick.length);
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < pick.length; k++) col[k] = pick[k][i];
    col.sort();
    med[i] = col[col.length >> 1];
  }
  // 2. Pixels that match their median in most thumbs: on-screen graphics.
  const match = new Uint16Array(N);
  for (const g of pick) for (let i = 0; i < N; i++) if (Math.abs(g[i] - med[i]) < SAME) match[i]++;
  const stat = new Uint8Array(N);
  for (let i = 0; i < N; i++) stat[i] = match[i] >= 0.6 * pick.length ? 1 : 0;
  // Close small gaps (letters, digits) so the scoreboard is one piece.
  const closed = dilateX(stat, w, h, 1);
  // 3. Largest such piece in the band: the scoreboard (logos are smaller).
  const box = largestBox(closed, w, h);
  if (!box) return null;
  const [x0, y0, x1, y1] = box;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
  if (bw < w * 0.08 || bw > w * 0.7 || bh < 4) return null;
  const inBox = [];
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) inBox.push(y * w + x);
  const statIn = inBox.filter((i) => stat[i]);
  if (statIn.length < 40) return null;
  // 4. Thumbs where the scoreboard is on screen (not a replay wipe, a "GOAL" banner, a close-up
  // without graphics).
  const present = thumbs.filter((th) => {
    let m = 0;
    for (const i of statIn) if (Math.abs(th.g[i] - med[i]) < SAME) m++;
    return m >= 0.85 * statIn.length;
  });
  if (present.length < 20) return null;
  // 5. How often each pixel changes between consecutive sightings: the clock changes all the time.
  const freq = new Float32Array(N);
  for (let k = 1; k < present.length; k++) {
    const a = present[k - 1].g, b = present[k].g;
    for (const i of inBox) if (Math.abs(a[i] - b[i]) > CHANGED) freq[i]++;
  }
  for (const i of inBox) freq[i] /= present.length - 1;
  const busy = new Uint8Array(N);
  for (const i of inBox) if (freq[i] > 0.12) busy[i] = 1;
  // A digit is about 0.6 of the bar's height wide; anything within ~3 digits of the clock's busy
  // seconds belongs to the clock (its minutes change less often).
  const digitW = Math.max(2, Math.round(bh * 0.45));
  const clock = dilateX(busy, w, h, Math.round(digitW * 3));
  // 6. Changes that stay: pixels that differ from the sighting before, after an old look that
  // held and with the next three sightings agreeing with the new look, forming a small compact
  // patch (a digit, not a banner).
  const changes = [];
  // Only pixels that rarely change: semi-transparent parts show the picture behind them and
  // change at every cut.
  const quiet = inBox.filter((i) => !clock[i] && freq[i] < 0.04);
  const diffSet = (a, b) => quiet.filter((i) => Math.abs(a[i] - b[i]) > CHANGED);
  const same = (g1, g2, i) => Math.abs(g1[i] - g2[i]) < CHANGED;
  for (let k = 2; k < present.length - 3; k++) {
    const before = present[k - 1].g, now = present[k].g;
    // Pixels that changed and stayed changed, after an old look that held. A one-off flicker
    // (the picture showing through an edge for one sighting) drops out here rather than spoiling
    // the patch's shape or the next comparison.
    const d = diffSet(before, now).filter((i) =>
      same(present[k - 2].g, before, i) && [1, 2, 3].every((j) => same(present[k + j].g, now, i)));
    if (d.length < 5) continue;
    // Compact: within about two digits.
    let cx0 = Infinity, cx1 = -1, cy0 = Infinity, cy1 = -1;
    for (const i of d) { const x = i % w, y = (i / w) | 0; cx0 = Math.min(cx0, x); cx1 = Math.max(cx1, x); cy0 = Math.min(cy0, y); cy1 = Math.max(cy1, y); }
    if (cx1 - cx0 + 1 > digitW * 2.5 || cy1 - cy0 + 1 > bh * 1.2) continue;
    if (cy1 - cy0 + 1 < Math.max(3, bh * 0.15) || cx1 - cx0 + 1 < 2) continue; // a digit, not an edge flicker
    const cx = (cx0 + cx1) / 2;
    changes.push({ t: present[k].t, tPrev: present[k - 1].t, cx, side: null });
  }
  // 7. Which team: the two score digits sit either side of the middle of the scoreboard's
  // still part, clock excluded.
  let sx0 = Infinity, sx1 = -1;
  for (const i of statIn) if (!clock[i]) { const x = i % w; sx0 = Math.min(sx0, x); sx1 = Math.max(sx1, x); }
  const mid = (sx0 + sx1) / 2;
  for (const c of changes) {
    c.side = c.cx < mid ? 'left' : 'right';
    delete c.cx;
  }
  const s = W / w;
  return { box: [x0 * s, y0 * s, (x1 + 1) * s, (y1 + 1) * s], changes };
}

function dilate(m, w, h, r) {
  return dilateY(dilateX(m, w, h, r), w, h, r);
}
function dilateX(m, w, h, r) {
  const o = new Uint8Array(m.length);
  for (let y = 0; y < h; y++) {
    let last = -1e9;
    for (let x = 0; x < w; x++) { if (m[y * w + x]) last = x; if (x - last <= r) o[y * w + x] = 1; }
    last = 1e9;
    for (let x = w - 1; x >= 0; x--) { if (m[y * w + x]) last = x; if (last - x <= r) o[y * w + x] = 1; }
  }
  return o;
}
function dilateY(m, w, h, r) {
  const o = new Uint8Array(m.length);
  for (let x = 0; x < w; x++) {
    let last = -1e9;
    for (let y = 0; y < h; y++) { if (m[y * w + x]) last = y; if (y - last <= r) o[y * w + x] = 1; }
    last = 1e9;
    for (let y = h - 1; y >= 0; y--) { if (m[y * w + x]) last = y; if (last - y <= r) o[y * w + x] = 1; }
  }
  return o;
}

/** Bounding box [x0,y0,x1,y1] of the largest 4-connected piece of mask m, or null. */
function largestBox(m, w, h) {
  const seen = new Uint8Array(m.length);
  let best = null, bestN = 0;
  const stack = [];
  for (let s = 0; s < m.length; s++) {
    if (!m[s] || seen[s]) continue;
    let n = 0, x0 = w, x1 = -1, y0 = h, y1 = -1;
    seen[s] = 1;
    stack.push(s);
    while (stack.length) {
      const k = stack.pop();
      const x = k % w, y = (k - x) / w;
      n++;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      for (const j of [x > 0 ? k - 1 : -1, x < w - 1 ? k + 1 : -1, y > 0 ? k - w : -1, y < h - 1 ? k + w : -1]) {
        if (j >= 0 && m[j] && !seen[j]) { seen[j] = 1; stack.push(j); }
      }
    }
    if (n > bestN) { bestN = n; best = [x0, y0, x1, y1]; }
  }
  return best;
}
