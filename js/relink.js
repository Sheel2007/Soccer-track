// Joining broken tracks of the same player, and short IDs.
//
// Within one camera shot the tracker loses a player whenever he is hidden behind another for more
// than a moment, or the detector misses him for a few frames, and he comes back under a new ID.
// After the analysis those pieces are joined: a track that starts shortly after another one ended
// in the same shot, close to where that player would have run to, in the same kit colour, is the
// same player. Across cuts nothing is joined: in edited footage (highlights, replays) the next
// shot is another moment of the match, and without shirt numbers nobody can be recognised.
// Last, IDs are renumbered 1, 2, 3... in order of first appearance.

const MAX_GAP_S = 3; // longest disappearance bridged
const RUN = 4.5; // player heights per second a player may cover while unseen (about 8 m/s)
const KIT = 22; // Lab distance: same kit

const colDist = (p, q) => Math.sqrt(0.35 * (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2);

/**
 * @param frames [{t, seg, cam:[dx,dy], p:[[id,x,y,w,h]]}] (ids rewritten in place)
 * @param players {id: {n, lab, ...}} (rewritten: merged and renumbered)
 * @returns {{players, joined:number}}
 */
export function relinkTracks(frames, players) {
  // Each track's first and last sightings, in pan-free pixels (feet).
  const tr = new Map();
  frames.forEach((f, i) => {
    const cam = f.cam || [0, 0];
    for (const [id, x, y, , h] of f.p) {
      const s = { i, t: f.t, u: x - cam[0], v: y + h / 2 - cam[1], h };
      let r = tr.get(id);
      if (!r) { r = { id, seg: f.seg, pts: [] }; tr.set(id, r); }
      r.pts.push(s);
    }
  });
  const ends = [];
  for (const r of tr.values()) {
    const p = r.pts;
    r.first = p[0];
    r.last = p.at(-1);
    r.h = p.reduce((s, q) => s + q.h, 0) / p.length;
    // Velocity over the last / first half second.
    const vel = (a, b) => (b.t > a.t ? [(b.u - a.u) / (b.t - a.t), (b.v - a.v) / (b.t - a.t)] : [0, 0]);
    const tail = p.filter((q) => q.t >= r.last.t - 0.5);
    r.vEnd = vel(tail[0], r.last);
    r.lab = players[r.id]?.lab;
    ends.push(r);
  }
  // Candidate joins: A ends, B starts later in the same shot.
  const cand = [];
  for (const a of ends) {
    for (const b of ends) {
      if (a === b || a.seg !== b.seg) continue;
      const gap = b.first.t - a.last.t;
      if (gap <= 0 || gap > MAX_GAP_S) continue;
      if (a.lab && b.lab && colDist(a.lab, b.lab) > KIT) continue;
      const h = (a.h + b.h) / 2;
      // Where A would be by now, with its speed capped and fading (players change direction).
      const k = Math.min(gap, 1);
      const sp = Math.hypot(...a.vEnd), cap = (RUN * h) / Math.max(sp, 1e-9);
      const vx = a.vEnd[0] * Math.min(1, cap), vy = a.vEnd[1] * Math.min(1, cap);
      const px = a.last.u + vx * k, py = a.last.v + vy * k;
      const d = Math.hypot(b.first.u - px, b.first.v - py) / h;
      const allowed = 0.6 + RUN * 0.35 * gap;
      if (d > allowed) continue;
      cand.push({ a, b, cost: d / allowed + gap / MAX_GAP_S + (a.lab && b.lab ? colDist(a.lab, b.lab) / KIT : 0.5) });
    }
  }
  cand.sort((p, q) => p.cost - q.cost);
  const next = new Map(), prev = new Map();
  for (const c of cand) {
    if (next.has(c.a.id) || prev.has(c.b.id)) continue;
    next.set(c.a.id, c.b.id);
    prev.set(c.b.id, c.a.id);
  }
  // Chains → the ID of their first piece.
  const root = new Map();
  for (const r of ends) {
    if (prev.has(r.id)) continue;
    let id = r.id;
    while (id != null) { root.set(id, r.id); id = next.get(id); }
  }
  // Renumber by first appearance.
  const order = [...new Set([...tr.values()].sort((p, q) => p.first.i - q.first.i).map((r) => root.get(r.id) ?? r.id))];
  const num = new Map(order.map((id, k) => [id, k + 1]));
  const newId = (id) => num.get(root.get(id) ?? id) ?? id;
  for (const f of frames) for (const p of f.p) p[0] = newId(p[0]);
  const out = {};
  for (const [id, pl] of Object.entries(players)) {
    const n = newId(+id);
    const o = out[n];
    if (!o) out[n] = { ...pl };
    else {
      // Keep the colour and role seen longest.
      const keep = pl.n > o.n ? { ...pl } : o;
      keep.n = o.n + pl.n;
      out[n] = keep;
    }
  }
  return { players: out, joined: next.size };
}
