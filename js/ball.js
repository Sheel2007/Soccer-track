// Ball tracking over a whole clip, run once detection has seen every frame.
//
//   1. cleanCandidates: drop candidates that cannot be the match ball: far bigger than the ball is
//      elsewhere in the clip, fixed on screen while the camera pans (score bug, channel logo), or
//      fixed on the pitch with nobody near them for a long time (penalty spot, centre spot).
//   2. linkBall: one state per frame by dynamic programming (Viterbi). A state is either a detection
//      ("the ball is here") or a player ("the ball is at this player's feet, hidden by boots and
//      legs"). In low-resolution footage the ball spends much of its time merged with the feet of
//      whoever has it, while boots elsewhere look just like it; the held state lets the path stay
//      with the player in possession instead of jumping to a look-alike.
//      Cost = detector doubt + motion surprise (+ a small price per held frame). Detections in open
//      grass, away from every player, are nearly always the ball: a path that ignores one pays.
//      After a fast ball (shot, clearance) vanishes it may simply have left the picture or gone
//      into the net, so being unseen then is cheap.
//   3. pruneBallChains: drop short excursions the ball could not have made.
//   4. fillBallGaps: short remaining gaps filled by straight-line interpolation in pan-free pixels.
//
// Distances scale with refH, the median player height in pixels: it follows the camera's zoom.
// Costs that accrue per frame are expressed per 0.1 s, so the sampling rate does not change the
// balance between them.

/** Ball speed limit: ~20 player heights per second (≈36 m/s). */
const MAX_SPEED = 20;
/** Typical deviation from the predicted position: ~6 player heights per second. */
const SLOW_SPEED = 6;
const P_SLOW = 0.85;
const NONE = -Math.log(0.3); // per 0.1 s without the ball
const RESTART = 4; // starting a new chain (a jump to somewhere the ball could not have gone)
const EDGE_COST = 0.8; // extra cost at the left/right edge of the picture (0 at the centre)
const HOLD = 0.6; // per 0.1 s with the ball hidden at a player's feet
const HIDE_S = 2.5; // hidden at someone's feet for longer than this without being seen: doubtful
const HIDE_LONG = 1.5; // per 0.1 s hidden after HIDE_S (more than not having the ball at all)
const SEEN_Q = 0.3; // a detection at the feet at least this confident shows the ball is there
const BOOT = 0.3; // per 0.1 s: a detection at someone's feet may be a boot
const HOLD_ENTER = 0.3; // the ball reaching a player's feet
const RELEASE = 0.2; // the ball leaving a player's feet
const SWITCH = 2.0; // the ball passing between two players' feet without being seen
const NEAR_WEIGHT = 0.5; // weight of an unexplained reachable detection near other players
const OPEN_WEIGHT = 1; // weight of an unexplained open-grass detection
const GONE = 0.6; // per 0.1 s unseen after a fast ball
const GONE_S = 1.5; // longest the ball can stay "gone" (out of view, in the net) before it is just lost
const FAST = 5; // player heights per second: a shot, clearance or long pass
const HOLD_RESTART = 4; // the ball first seen as hidden at someone's feet (no track leading there)
const FEET_REACH = 0.5; // a ball this many player heights from the feet is at the feet

/**
 * @param frames [{cands:[{x,y,w,h,q,u,v}], refH, seg, cam:[dx,dy], players?:[{id,u,v,h}]}] (mutated);
 *   players: tracked people with their feet (bottom centre) in pan-free pixels
 */
export function cleanCandidates(frames, dt = 0.1, ballCol = null) {
  // Ball size relative to players, from confident detections.
  const ratios = [];
  for (const f of frames) for (const c of f.cands) if (c.q >= 0.5 && c.model) ratios.push(c.w / f.refH);
  ratios.sort((a, b) => a - b);
  const r0 = ratios.length >= 5 ? ratios[ratios.length >> 1] : null;
  for (const f of frames) {
    if (r0) f.cands = f.cands.filter((c) => c.w / f.refH < r0 * 2.2);
  }
  // Screen-fixed objects: the same screen spot in many frames although the camera moved.
  const SW = Math.max(2, Math.round(2 / dt));
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    f.cands = f.cands.filter((c) => {
      let fixed = 0;
      for (let j = Math.max(0, i - SW); j <= Math.min(frames.length - 1, i + SW); j++) {
        const g = frames[j];
        if (j === i || g.seg !== f.seg || !g.cam || !f.cam) continue;
        if (Math.hypot(g.cam[0] - f.cam[0], g.cam[1] - f.cam[1]) < 15) continue; // camera did not move: proves nothing
        if (g.cands.some((d) => Math.abs(d.x - c.x) < 3 && Math.abs(d.y - c.y) < 3)) fixed++;
      }
      return fixed < 0.6 / dt;
    });
  }
  dropPitchMarks(frames, dt, ballCol);
  return frames;
}

/**
 * Pitch marks (penalty and centre spots, line crossings) look like a ball to the detector. They
 * stay put on the pitch, and nobody is near them for long stretches. A ball can also lie still,
 * but rarely for a second or more with no player close by.
 */
function dropPitchMarks(frames, dt, ballCol) {
  const LINK = Math.max(1, Math.round(0.4 / dt)); // frames a mark may go undetected
  const MIN_SPAN = 1.0; // seconds
  const MARK_EXTENT = 2.5; // seconds
  // Runs of near-identical pan-free positions, followed frame to frame.
  const runs = [];
  const open = [];
  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const tol = Math.max(3, 0.12 * f.refH);
    for (const c of f.cands) {
      let best = null, bd = Infinity;
      for (const r of open) {
        const last = r.items.at(-1);
        if (r.seg !== f.seg || i - last.i > LINK || last.i === i) continue;
        const d = Math.hypot(c.u - last.c.u, c.v - last.c.v);
        if (d < tol && d < bd) { bd = d; best = r; }
      }
      if (best) best.items.push({ i, c });
      else { const r = { seg: f.seg, items: [{ i, c }] }; open.push(r); runs.push(r); }
    }
    // retire runs that can no longer be extended
    for (let k = open.length - 1; k >= 0; k--) if (i - open[k].items.at(-1).i > LINK) open.splice(k, 1);
  }
  // A mark is often seen in several separate stretches (players walk over it, the detector
  // misses it now and then): runs that stay put at the same spot of the pitch in the same shot
  // are judged together.
  const still = runs.filter((r) => {
    const a = r.items[0], b = r.items.at(-1);
    r.h = frames[a.i].refH;
    r.u = r.items.reduce((s, x) => s + x.c.u, 0) / r.items.length;
    r.v = r.items.reduce((s, x) => s + x.c.v, 0) / r.items.length;
    r.span = (b.i - a.i + 1) * dt;
    // else it moved: a rolling ball. Camera compensation drifts a few pixels a second.
    return r.items.length >= 2 && Math.hypot(b.c.u - a.c.u, b.c.v - a.c.v) <= (0.5 + 0.2 * r.span) * r.h;
  });
  const groups = [];
  for (const r of still) {
    // Compared with the group's latest run: camera compensation drifts a little over seconds.
    const g = groups.find((g) => g.seg === r.seg && Math.hypot(g.u - r.u, g.v - r.v) < 0.35 * r.h);
    if (g) { g.runs.push(r); g.u = r.u; g.v = r.v; }
    else groups.push({ seg: r.seg, u: r.u, v: r.v, runs: [r] });
  }
  // Nobody near it most of the time.
  const lonely = (runs) => {
    if (runs.reduce((s, r) => s + r.span, 0) < MIN_SPAN) return false;
    let near = 0, seen = 0;
    for (const r of runs) {
      for (const { i, c } of r.items) {
        const ps = frames[i].players;
        if (!ps) continue;
        seen++;
        if (ps.some((p) => Math.hypot(p.u - c.u, p.v - 0.2 * p.h - c.v) < 0.6 * p.h)) near++;
      }
    }
    return seen > 0 && near <= 0.7 * seen;
  };
  for (const g of groups) {
    // Judged as a group only when it keeps reappearing over a long stretch: a ball can rest in
    // the net or by the corner flag for a while, a mark stays for good.
    const first = Math.min(...g.runs.map((r) => r.items[0].i)), last = Math.max(...g.runs.map((r) => r.items.at(-1).i));
    // In the ball's own colour (a yellow ball; spots and lines are white): a ball placed for a
    // corner or free kick, waiting for the kick with nobody close.
    if (ballCol) {
      const items = g.runs.flatMap((r) => r.items);
      // Seen by the detector, not only by colour (a steward's vest is found by colour alone).
      if (items.filter((x) => !x.c.byColour && x.c.lab && dLab(x.c.lab, ballCol) <= BALL_COLOUR.match * 1.5).length >= 0.5 * items.length) continue;
    }
    const all = (last - first) * dt >= MARK_EXTENT && lonely(g.runs);
    // Found by colour alone and still for a second or more: a steward's hi-vis vest or a
    // sitting photographer, not the ball (a resting ball is still found by the detector).
    const items = g.runs.flatMap((r) => r.items);
    const byColour = items.filter((x) => x.c.byColour).length >= 0.5 * items.length;
    const still = byColour && g.runs.reduce((s, r) => s + r.span, 0) >= MIN_SPAN;
    for (const r of g.runs) if (all || still || lonely([r])) for (const { c } of r.items) c.mark = true;
  }
  for (const f of frames) f.cands = f.cands.filter((c) => !c.mark);
}

/** Motion cost of moving d pan-free pixels away from the predicted spot, given the reach. */
function motionCost(d, reach) {
  const s = reach * (SLOW_SPEED / MAX_SPEED);
  const kappa = (2 * s * s) / (reach * reach); // uniform density relative to the Gaussian peak
  const p = P_SLOW * Math.exp(-(d * d) / (2 * s * s)) + (1 - P_SLOW) * kappa;
  return -Math.log(p) + Math.log(P_SLOW + (1 - P_SLOW) * kappa);
}

/**
 * Pick one state per frame so the path is both confident and physically plausible.
 * @returns array (per frame) of a chosen candidate, a held position {x,y,u,v,w,h,held:true}, or null
 */
export function linkBall(frames, dt, W = 0) {
  const MAX_GAP = Math.max(2, Math.round(0.6 / dt));
  const k = dt / 0.1; // per-frame costs are given per 0.1 s
  const n = frames.length;
  const best = new Array(n).fill(Infinity);
  const bestFrom = new Array(n).fill(null);
  // "Gone": unseen right after a fast ball (shot, clearance, long pass): it flew out of view, into
  // the net, or is blurred beyond recognition. Cheaper than a ball lost for no reason.
  let gone = Infinity, goneFrom = null;
  const states = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = frames[i];
    const prevBest = i ? best[i - 1] : 0;
    const segStart = !i || frames[i - 1].seg !== f.seg;
    // A confident detection in open grass, away from every player, is rarely anything but the
    // ball. Any state that does not explain it (held elsewhere, lost, another detection) pays.
    let ignoreAll = 0;
    for (const c of f.cands) {
      c.open = !(f.players || []).some((p) => Math.abs(c.u - p.u) < 0.5 * p.h && c.v > p.v - 1.2 * p.h && c.v < p.v + 0.3 * p.h);
      c.ign = c.open ? -Math.log(1 - Math.min(0.9, c.q)) * k * OPEN_WEIGHT : 0;
      ignoreAll += c.ign;
    }
    f.ignoreAll = ignoreAll;
    for (const c of f.cands) {
      // Broadcast cameras follow the ball: it is rarely at the very edge of the picture.
      const edge = W ? EDGE_COST * ((c.x - W / 2) / (W / 2)) ** 2 : 0;
      c.em = (-Math.log(Math.max(0.01, c.q)) + edge) * k;
      // At someone's feet a boot looks just like the ball: a detection there is worth about as
      // much as the ball being hidden there, so who has the ball is decided by where it came from.
      c.feet = (f.players || []).some((p) => Math.hypot(c.u - p.u, c.v - (p.v - 0.2 * p.h)) < 0.45 * p.h);
      if (c.feet) c.em += BOOT * k;
      c.em += ignoreAll - c.ign;
      c.cost = c.em + prevBest + (segStart ? 0 : RESTART);
      c.back = null;
      c.fi = i;
    }
    // Held states, one per player: the ball at that player's feet. Seen there (a detection close to
    // the feet) or hidden by boots and legs (a fixed price).
    const held = (f.players || []).map((p) => {
      const s = { id: p.id, h: p.h, held: true, fi: i, u: p.u, v: p.v - 0.2 * p.h, em: HOLD * k + ignoreAll, c: null, hid: 0 };
      for (const c of f.cands) {
        if (Math.hypot(c.u - s.u, c.v - s.v) < 0.45 * p.h && (!s.c || c.q > s.c.q)) s.c = c;
      }
      if (s.c) { s.u = s.c.u; s.v = s.c.v; s.em = Math.min(s.em, s.c.em); }
      // Hidden for hid frames in a row: a dribbler hides the ball for a moment, nobody for long.
      // A faint detection at the feet (boot, sock) does not count as seeing the ball.
      s.seen = !!s.c && s.c.q >= SEEN_Q;
      s.emAt = (hid) => (s.seen ? s.em : Math.min(s.c ? s.c.em : Infinity, (hid * dt <= HIDE_S + 1e-6 ? HOLD : HIDE_LONG) * k + ignoreAll));
      // Starting at someone's feet without having seen the ball get there: as good as long hidden.
      s.hid = s.seen ? 0 : Infinity;
      s.em = s.emAt(s.hid);
      s.cost = s.em + prevBest + (segStart ? 0 : HOLD_RESTART);
      s.back = null;
      return s;
    });
    for (let g = 1; g <= MAX_GAP && i - g >= 0; g++) {
      if (frames[i - g].seg !== f.seg) break; // never link across a camera cut
      const reach = Math.max(f.refH, frames[i - g].refH) * MAX_SPEED * dt * g;
      // Frames skipped over: the ball unseen there, and their open-grass detections unexplained.
      let gapCost = (g - 1) * NONE * k;
      for (let j = i - g + 1; j < i; j++) gapCost += frames[j].ignoreAll;
      for (const p of states[i - g]) {
        // A held ball sits somewhere around the feet: allow for that when it leaves them.
        const pr = p.held ? reach + FEET_REACH * p.h : reach;
        let pu = p.u, pv = p.v;
        if (!p.held && p.back) {
          // Constant velocity; just off someone's feet, the kick's direction from the feet.
          const kk = (g / (p.fi - p.back.fi));
          pu += (p.u - p.back.u) * kk;
          pv += (p.v - p.back.v) * kk;
        }
        for (const c of f.cands) {
          const dc = Math.hypot(c.u - p.u, c.v - p.v);
          if (dc > pr) continue;
          const cost = p.cost + c.em + motionCost(p.held ? Math.max(0, dc - FEET_REACH * p.h) : Math.hypot(c.u - pu, c.v - pv), reach) + gapCost + (p.held ? RELEASE : 0);
          if (cost < c.cost) { c.cost = cost; c.back = p; }
        }
        if (g > 2) continue;
        for (const s of held) {
          const d = Math.hypot(s.u - pu, s.v - pv);
          let cost;
          if (p.held && p.id === s.id) {
            cost = 0; // the same player keeps it
          } else if (p.held) {
            // Taken by a player right next to the last one (tackle, short pass between feet).
            if (d > 1.0 * s.h) continue;
            cost = SWITCH + (d / s.h) ** 2;
          } else {
            // A visible ball arriving at someone's feet (from the frame just before: skipping a
            // detection must not hide where the ball was heading).
            if (g !== 1) continue;
            const r = FEET_REACH * s.h + s.h * SLOW_SPEED * dt * g;
            if (d > r) continue;
            cost = HOLD_ENTER + (d / r) ** 2;
          }
          // Hidden here, so any detection the ball could have reached instead (near other players:
          // open-grass ones are already counted) is a false one.
          for (const c of f.cands) {
            if (c.open || c === s.c || Math.hypot(c.u - pu, c.v - pv) > pr || Math.hypot(c.u - s.u, c.v - s.v) < 0.45 * s.h) continue;
            cost += -Math.log(1 - Math.min(0.9, c.q)) * k * NEAR_WEIGHT;
          }
          // Time since the ball was last seen: passing between feet unseen does not reset it.
          const hid = s.seen ? 0 : (p.held ? p.hid : p.q >= SEEN_Q ? 0 : Infinity) + g;
          cost += p.cost + s.emAt(hid) + gapCost;
          if (cost < s.cost) { s.cost = cost; s.back = p; s.hid = hid; }
        }
      }
    }
    states[i] = [...f.cands, ...held];
    best[i] = prevBest + NONE * k + ignoreAll;
    bestFrom[i] = null;
    if (segStart) gone = Infinity;
    else {
      gone += GONE * k + ignoreAll;
      // Gone is cheaper than any state that has the ball, so it must not last: once a shot is over
      // the ball comes back into play and has to be found again.
      if (goneFrom && (i - goneFrom.fi) * dt > GONE_S + 1e-6) gone = Infinity;
      // Fast here or one step before (a shot slows down in the net, or the last sighting is short).
      const speed = (a) => (a.back && !a.back.held ? Math.hypot(a.u - a.back.u, a.v - a.back.v) / ((a.fi - a.back.fi) * dt * frames[a.fi].refH) : 0);
      for (const c of frames[i - 1].cands) {
        if (!c.back || c.back.held) continue;
        if (Math.max(speed(c), speed(c.back)) >= FAST && c.cost + GONE * k + ignoreAll < gone) { gone = c.cost + GONE * k + ignoreAll; goneFrom = c; }
      }
      if (gone < best[i]) { best[i] = gone; bestFrom[i] = { gone: goneFrom }; }
    }
    for (const s of states[i]) if (s.cost < best[i]) { best[i] = s.cost; bestFrom[i] = s; }
  }
  const out = new Array(n).fill(null);
  let i = n - 1;
  while (i >= 0) {
    let c = bestFrom[i];
    if (!c) { i--; continue; }
    if (c.gone) c = c.gone;
    // Follow a chain backwards until it was (re)started.
    for (;;) {
      out[c.fi] = c;
      if (!c.back) { i = c.fi - 1; break; }
      c = c.back;
    }
  }
  // Held states → the detection at the feet, or the feet themselves (flagged held).
  for (let j = 0; j < n; j++) {
    const s = out[j];
    if (!s?.held) continue;
    if (s.c) { out[j] = { ...s.c, held: true, holder: s.id }; continue; }
    const cam = frames[j].cam || [0, 0];
    const r = Math.max(3, 0.12 * s.h);
    out[j] = { x: s.u + cam[0], y: s.v + cam[1], u: s.u, v: s.v, w: r, h: r, q: 0, held: true, hidden: true, holder: s.id };
  }
  return out;
}

/** How far (px) the ball can move between two sampled frames. */
const reach = (frames, a, b, dt) => Math.max(frames[a].refH, frames[b].refH) * MAX_SPEED * dt * Math.max(1, b - a);
const dist = (p, q) => Math.hypot(p.u - q.u, p.v - q.v);

/**
 * Drop ball chains the ball could not have reached: a run of detections, shorter than the chains
 * either side of it, that is an impossible jump from both while those two agree with each other
 * (e.g. a white boot picked up while the real ball was hidden in a crowd of players).
 */
export function pruneBallChains(path, frames, dt) {
  const out = path.slice();
  for (let pass = 0; pass < 4; pass++) {
    const chains = [];
    for (let i = 0; i < out.length; i++) {
      if (!out[i]) continue;
      const last = chains.at(-1);
      // A chain continues across short gaps within the same shot.
      if (last && i - last.j <= Math.round(0.6 / dt) && frames[i].seg === frames[last.j].seg && dist(out[i], out[last.j]) <= reach(frames, last.j, i, dt)) last.j = i;
      else chains.push({ i, j: i });
    }
    let changed = false;
    for (let c = 1; c < chains.length - 1; c++) {
      const A = chains[c - 1], C = chains[c], B = chains[c + 1];
      const ok = (a, b) => frames[a].seg === frames[b].seg && dist(out[a], out[b]) <= reach(frames, a, b, dt);
      const len = (x) => x.j - x.i + 1;
      if (len(C) < len(A) && len(C) < len(B) && !ok(A.j, C.i) && !ok(C.j, B.i) && ok(A.j, B.i)) {
        for (let k = C.i; k <= C.j; k++) out[k] = null;
        changed = true;
        c++;
      }
    }
    if (!changed) break;
  }
  return out;
}

/**
 * Fill gaps of up to maxGap seconds between two path points of the same shot by straight-line
 * motion in pan-free pixels (positions on screen follow the camera). Filled entries get interp.
 */
export function fillBallGaps(path, frames, dt, maxGap = 1.0) {
  const out = path.slice();
  let last = -1;
  for (let i = 0; i < out.length; i++) {
    if (!out[i]) continue;
    const g = i - last;
    if (last >= 0 && g > 1 && g * dt <= maxGap + 1e-6) {
      const a = out[last], b = out[i];
      let sameShot = true;
      for (let k = last + 1; k <= i; k++) if (frames[k].seg !== frames[last].seg || !frames[k].cam) sameShot = false;
      if (sameShot && dist(a, b) <= reach(frames, last, i, dt)) {
        for (let k = last + 1; k < i; k++) {
          const s = (k - last) / g;
          const u = a.u + (b.u - a.u) * s, v = a.v + (b.v - a.v) * s;
          const cam = frames[k].cam;
          out[k] = { x: u + cam[0], y: v + cam[1], u, v, w: a.w + (b.w - a.w) * s, h: a.h + (b.h - a.h) * s, q: 0, interp: true };
        }
      }
    }
    last = i;
  }
  return out;
}

/**
 * Whole pipeline. W = frame width.
 * @returns per frame {x,y,w,h, interp?, held?, hidden?, holder?} or null. held: at a player's feet
 *   (holder = that player's id); hidden: not seen there, placed at the feet.
 */
/**
 * The person detector misses a player now and then: carry each tracked player across short
 * gaps (straight line between sightings) so a boot there is not taken for a ball in open grass.
 */
function fillPlayerGaps(frames, dt) {
  const GAP = Math.max(1, Math.round(0.4 / dt));
  const last = new Map(); // id -> [frame index, player]
  for (let i = 0; i < frames.length; i++) {
    const ps = frames[i].players;
    if (!ps) continue;
    const add = [];
    for (const p of ps) {
      const prev = last.get(p.id);
      if (prev && i - prev[0] > 1 && i - prev[0] <= GAP + 1 && frames[prev[0]].seg === frames[i].seg) {
        const [j, q] = prev;
        for (let m = j + 1; m < i; m++) {
          const a = (m - j) / (i - j);
          add.push([m, { id: p.id, u: q.u + a * (p.u - q.u), v: q.v + a * (p.v - q.v), h: q.h + a * (p.h - q.h), ghost: true }]);
        }
      }
      last.set(p.id, [i, p]);
    }
    put(add);
  }
  function put(add) {
    for (const [m, g] of add) {
      const f = frames[m];
      if (f.players && !f.players.some((p) => p.id === g.id)) f.players = [...f.players, g];
    }
  }
}

// Lightness matters less than hue: shadows and motion blur shift L a lot.
const dLab = (p, q) => Math.sqrt(0.35 * (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2);
const BALL_COLOUR = {
  minChroma: 25, // a white ball looks like pitch marks, socks and boots: colour tells nothing then
  minFromGrass: 35, // a small ball's centre is blended with grass in low resolution: not its colour
  match: 18, // Lab distance of a matching colour (scale of the boost)
  mismatch: 35, // further than this from the ball colour: not the ball
};

/**
 * The match ball's colour, learned from the clip: the commonest colour among confident detections
 * in open grass (boots and socks are at players' feet). Returns Lab or null.
 */
export function learnBallColour(frames) {
  const pts = [];
  for (const f of frames) {
    for (const c of f.cands) {
      if (!c.lab || !c.model || c.q < 0.5) continue;
      const open = !(f.players || []).some((p) => Math.abs(c.u - p.u) < 0.5 * p.h && c.v > p.v - 1.2 * p.h && c.v < p.v + 0.3 * p.h);
      if (open) pts.push(c.lab);
    }
  }
  return ballColourFrom(pts, frames.map((f) => f.grass).filter(Boolean));
}

/**
 * The commonest colour among ball samples (Lab), if it is common enough and clearly not grass.
 * @param pts Lab colours of confident ball detections in open grass; grass: Lab grass colours
 */
export function ballColourFrom(pts, grass) {
  if (pts.length < 8 || !grass.length) return null;
  let best = null, bestN = 0;
  for (const p of pts) {
    const n = pts.filter((q) => dLab(p, q) < 12).length;
    if (n > bestN) { bestN = n; best = p; }
  }
  if (bestN < Math.max(8, 0.25 * pts.length)) return null;
  const near = pts.filter((q) => dLab(best, q) < 12);
  const col = [0, 1, 2].map((k) => near.reduce((s, q) => s + q[k], 0) / near.length);
  // Only a colour that stands out from the grass identifies the ball.
  const g = [0, 1, 2].map((k) => grass.map((x) => x[k]).sort((a, b) => a - b)[grass.length >> 1]);
  if (dLab(col, g) < BALL_COLOUR.minFromGrass || Math.hypot(col[1], col[2]) < BALL_COLOUR.minChroma) return null;
  return col;
}

/**
 * A coloured ball (yellow winter ball, orange snow ball) is told apart by colour: detections of
 * that colour are more believable, white spots and boots less. Detections without colour are left.
 */
function applyBallColour(frames, col) {
  if (!col || Math.hypot(col[1], col[2]) < BALL_COLOUR.minChroma) return;
  for (const f of frames) {
    for (const c of f.cands) {
      if (!c.lab || c.byColour) continue; // found by its colour in the first place
      const d = dLab(c.lab, col);
      if (d > BALL_COLOUR.mismatch) c.q *= 0.4;
      else c.q += (1 - c.q) * 0.75 * Math.exp(-((d / BALL_COLOUR.match) ** 2));
    }
  }
}

export function trackBall(input, dt, W = 0) {
  // Work on copies: the linker annotates candidates (cost, back pointers).
  const frames = input.map((f) => ({ ...f, cands: f.cands.map((c) => ({ ...c })) }));
  fillPlayerGaps(frames, dt);
  // The ball's colour first: it also tells a ball waiting for a set piece from a pitch mark.
  const col = learnBallColour(frames);
  cleanCandidates(frames, dt, col);
  applyBallColour(frames, col);
  const path = pruneBallChains(linkBall(frames, dt, W), frames, dt);
  return fillBallGaps(path, frames, dt);
}
