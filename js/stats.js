// Turns tracked boxes into positions (metres), per-player metrics, possession and passes.
import { PITCH } from './homography.js?v=10';
import { makeMapper, calibAt, PLAYER_HEIGHT_M } from './pitchmap.js?v=10';
import { applyH } from './homography.js?v=10';
import { cleanTrack, cleanBall } from './smoothing.js?v=10';

export { PLAYER_HEIGHT_M };

/** Ball within this many player heights of a player's feet = in reach (~1 m). */
const REACH = 0.55;
/** Control must hold this long (s) before a player is given the ball. */
const CONTROL_S = 0.3;
/** After this long (s) with nobody controlling the ball, possession time stops counting. */
const LOOSE_S = 3;

/** Build per-id time series and ball series from frames. */
export function buildSeries(frames) {
  const players = new Map();
  const ball = [];
  for (const f of frames) {
    for (const [id, x, y, w, h] of f.p) {
      if (!players.has(id)) players.set(id, []);
      players.get(id).push({ t: f.t, x, y, w, h });
    }
    if (f.b) ball.push({ t: f.t, x: f.b[0], y: f.b[1], w: f.b[2], h: f.b[3] });
  }
  // Remove detector jitter (see smoothing.js). Frames are sampled, so every t has its camera state.
  const cams = new Map(frames.map((f) => [f.t, { cam: f.cam || [0, 0], seg: f.seg ?? 0 }]));
  const camOf = (t) => cams.get(t) || { cam: [0, 0], seg: 0 };
  for (const [id, s] of players) players.set(id, cleanTrack(s, camOf));
  return { players, ball: cleanBall(ball, camOf) };
}

/** Binary-search a time series and interpolate across gaps up to maxGap seconds. */
export function sampleAt(series, t, maxGap, tol) {
  if (!series?.length) return null;
  let lo = 0, hi = series.length - 1;
  if (t < series[0].t - tol || t > series[hi].t + tol) return null;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (series[mid].t <= t) lo = mid; else hi = mid;
  }
  const a = series[lo], b = series[hi];
  if (t <= a.t) return a.t - t <= tol ? a : null;
  if (t >= b.t) return t - b.t <= tol ? b : null;
  if (b.t - a.t > maxGap) {
    if (t - a.t <= tol) return a;
    if (b.t - t <= tol) return b;
    return null;
  }
  const k = (t - a.t) / (b.t - a.t);
  const lerp = (p, q) => p + (q - p) * k;
  const out = { t, x: lerp(a.x, b.x), y: lerp(a.y, b.y), w: lerp(a.w, b.w), h: lerp(a.h, b.h) };
  if (a.mx != null && b.mx != null) { out.mx = lerp(a.mx, b.mx); out.my = lerp(a.my, b.my); }
  return out;
}

/** With a calibration, people whose feet fall well outside the pitch (crowd, bench) are ignored. */
export function onPitchFilter(project, margin = 3) {
  return (t, x, y) => {
    const c = calibAt(project, t);
    if (!c) return true;
    const [mx, my] = applyH(c.H, [x, y]);
    return mx > -margin && mx < PITCH.length + margin && my > -margin && my < PITCH.width + margin;
  };
}

export function computeStats(project) {
  const { players } = project;
  const onPitch = onPitchFilter(project);
  const frames = project.frames.map((f) => ({ ...f, p: f.p.filter(([, x, y, , h]) => onPitch(f.t, x, y + h / 2)) }));
  const fps = project.sampleFps || 10;
  const series = buildSeries(frames);
  const mapper = makeMapper(project);
  // Board positions (metres; approximate where a shot is not calibrated).
  for (const s of series.players.values()) for (const p of s) [p.mx, p.my] = mapper.map(p.t, p.x, p.y + p.h / 2) || [null, null];
  for (const b of series.ball) [b.mx, b.my] = mapper.map(b.t, b.x, b.y) || [null, null];
  const toPitch = { calibrated: mapper.calibrated };
  const teamOf = (id) => players[id]?.team ?? 0;
  const result = {};

  for (const [id, s] of series.players) {
    if (!players[id]) continue;
    // Positions in metres (feet). Without calibration, displacement uses player height as a ruler.
    // Metric distances need a real calibration; elsewhere player height is the ruler, measured
    // in pan-free pixels so camera motion is not counted as running.
    const pos = s.map((p) => {
      const cam = frameCam(project, p.t);
      return { t: p.t, mx: p.mx, my: p.my, real: !mapper.isApprox(p.t), seg: cam.seg, px: p.x - cam.cam[0], py: p.y + p.h / 2 - cam.cam[1], mpp: PLAYER_HEIGHT_M / p.h };
    });
    const sm = smooth(pos, 2);
    let dist = 0, top = 0, sprints = 0, sprintRun = 0, inSprint = false, highIntensity = 0;
    const speeds = [];
    for (let i = 1; i < sm.length; i++) {
      const a = sm[i - 1], b = sm[i];
      const dt = b.t - a.t;
      if (dt <= 0 || dt > 0.6 || a.seg !== b.seg) { sprintRun = 0; inSprint = false; continue; }
      const d = a.real && b.real
        ? Math.hypot(b.mx - a.mx, b.my - a.my)
        : Math.hypot(b.px - a.px, b.py - a.py) * (a.mpp + b.mpp) / 2;
      const v = d / dt;
      if (v > 11) continue; // ID-switch / jitter guard (faster than any footballer)
      dist += d;
      speeds.push(v);
      if (v > 5.5) highIntensity += d;
      if (v >= 7) {
        sprintRun += dt;
        if (sprintRun >= 1 && !inSprint) { sprints++; inSprint = true; }
      } else { sprintRun = 0; inSprint = false; }
    }
    // Top speed: highest 3-sample rolling mean (suppresses single-frame spikes).
    for (let i = 2; i < speeds.length; i++) top = Math.max(top, (speeds[i] + speeds[i - 1] + speeds[i - 2]) / 3);
    const present = s.length / fps;
    result[id] = {
      id: +id, team: teamOf(id), present, distance: dist, topSpeed: top, sprints, highIntensity,
      touches: 0, passes: 0, passesCompleted: 0, received: 0, interceptions: 0, pressureSec: 0, possessionSec: 0,
      heat: pos.filter((p) => p.mx != null).map((p) => [p.mx, p.my]),
    };
  }

  // Possession (the rule broadcast-tracking pipelines use): the nearest player within reach of
  // the ball (about half a body height from the feet, ~1 m) takes control once that has held for
  // CONTROL_S. Inferred ball positions (ball hidden in a crowd) count too.
  const spells = [];
  const pressureStep = 1 / fps;
  const confirmN = Math.max(2, Math.round(CONTROL_S * fps));
  let cur = null, pending = null, pendingN = 0, pendingT0 = 0;
  // Team possession: a team keeps the ball from the moment one of its players controls it until an
  // opponent does. Not counted: frames outside the wide view, and loose-ball spells longer than
  // LOOSE_S (ball out of play, or lost by the tracker).
  const teamPoss = [0, 0];
  let possTeam = null, lastControl = -Infinity;
  for (const f of frames) {
    let holder = null;
    if (f.b) {
      const [bx, by] = f.b;
      let best = null, bestD = Infinity;
      for (const [id, x, y, w, h] of f.p) {
        if (!result[id] || teamOf(id) === 2) continue;
        const fy = y + h / 2;
        const d = Math.hypot(bx - x, by - fy) / h; // in player-heights
        if (d < bestD) { bestD = d; best = id; }
      }
      holder = bestD < REACH ? best : null;
    }
    if (holder !== null) {
      if (pending === holder) pendingN++; else { pending = holder; pendingN = 1; pendingT0 = f.t; }
      if (pendingN >= confirmN && (!cur || cur.id !== holder)) {
        cur = { id: holder, t0: pendingT0, t1: f.t };
        spells.push(cur);
      } else if (cur && cur.id === holder) cur.t1 = f.t;
    }
    const controlling = cur && cur.id === holder;
    if (controlling) { possTeam = teamOf(holder); lastControl = f.t; }
    if (possTeam !== null && f.wide !== false && f.t - lastControl <= LOOSE_S) teamPoss[possTeam] += 1 / fps;
    // Pressure on the ball carrier: opponents within ~2 player heights (~3.5 m).
    if (controlling) {
      const carrier = f.p.find((p) => p[0] === holder);
      if (carrier) {
        for (const [id, x, y, w, h] of f.p) {
          if (!result[id] || teamOf(id) === teamOf(holder) || teamOf(id) === 2) continue;
          if (Math.hypot(x - carrier[1], y - carrier[2]) / ((h + carrier[4]) / 2) < 2) result[id].pressureSec += pressureStep;
        }
      }
    }
  }

  const passes = [];
  for (let i = 0; i < spells.length; i++) {
    const s = spells[i];
    const r = result[s.id];
    r.touches++;
    const dur = Math.max(1 / fps, s.t1 - s.t0 + 1 / fps);
    r.possessionSec += dur;
    const n = spells[i + 1];
    if (n && n.t0 - s.t1 <= 4) {
      const same = teamOf(n.id) === teamOf(s.id);
      r.passes++;
      if (same) { r.passesCompleted++; result[n.id].received++; } else result[n.id].interceptions++;
      passes.push({ from: s.id, to: n.id, t0: s.t1, t1: n.t0, completed: same });
    }
  }

  // Normalised 0–100 radar metrics relative to the best tracked outfield player in this clip.
  const outfield = Object.values(result).filter((r) => r.team !== 2 && r.present >= 3);
  const per90 = (r, v) => (r.present > 0 ? v / r.present : 0);
  const maxOf = (f) => Math.max(1e-9, ...outfield.map(f));
  const mx = {
    topSpeed: maxOf((r) => r.topSpeed),
    distance: maxOf((r) => per90(r, r.distance)),
    sprints: maxOf((r) => per90(r, r.sprints)),
    touches: maxOf((r) => per90(r, r.touches)),
    pressure: maxOf((r) => per90(r, r.pressureSec)),
  };
  for (const r of Object.values(result)) {
    r.passAcc = r.passes ? r.passesCompleted / r.passes : null;
    r.radar = {
      'Top speed': clamp100(r.topSpeed / mx.topSpeed),
      Distance: clamp100(per90(r, r.distance) / mx.distance),
      Sprints: clamp100(per90(r, r.sprints) / mx.sprints),
      Touches: clamp100(per90(r, r.touches) / mx.touches),
      'Pass acc.': r.passAcc === null ? 0 : Math.round(r.passAcc * 100),
      Pressure: clamp100(per90(r, r.pressureSec) / mx.pressure),
    };
    const vals = Object.values(r.radar);
    const reliability = Math.min(1, r.present / 20);
    r.rating = +(5 + (vals.reduce((a, b) => a + b, 0) / vals.length / 100) * 4.5 * reliability).toFixed(1);
  }

  const team = [0, 1].map((k) => {
    const rs = Object.values(result).filter((r) => r.team === k);
    const p = passes.filter((x) => teamOf(x.from) === k);
    return {
      players: rs.length,
      possession: teamPoss[0] + teamPoss[1] ? teamPoss[k] / (teamPoss[0] + teamPoss[1]) : null,
      passes: p.length,
      completed: p.filter((x) => x.completed).length,
      distance: rs.reduce((a, r) => a + r.distance, 0),
      sprints: rs.reduce((a, r) => a + r.sprints, 0),
      topSpeed: Math.max(0, ...rs.map((r) => r.topSpeed)),
    };
  });

  return { players: result, spells, passes, team, calibrated: toPitch.calibrated, series, frames };
}

const clamp100 = (v) => Math.max(0, Math.min(100, Math.round(v * 100)));

function smooth(pos, k) {
  return pos.map((p, i) => {
    let mx = 0, my = 0, px = 0, py = 0, mpp = 0, n = 0;
    for (let j = Math.max(0, i - k); j <= Math.min(pos.length - 1, i + k); j++) {
      if (Math.abs(pos[j].t - p.t) > 0.6 || pos[j].seg !== p.seg) continue;
      mx += pos[j].mx; my += pos[j].my; px += pos[j].px; py += pos[j].py; mpp += pos[j].mpp; n++;
    }
    return { t: p.t, mx: mx / n, my: my / n, px: px / n, py: py / n, mpp: mpp / n, real: p.real, seg: p.seg };
  });
}

/** Plain-language summary written from the numbers (template-based, no cloud model). */
export function playerRead(r, name, stats) {
  const kmh = (r.topSpeed * 3.6).toFixed(1);
  const lines = [];
  const approx = stats.calibrated ? '' : ' (estimated – calibrate the pitch for exact metres)';
  lines.push(`${name} was tracked for ${Math.round(r.present)} s, covering ${Math.round(r.distance)} m${approx} with a top speed of ${kmh} km/h.`);
  const strengths = Object.entries(r.radar).filter(([, v]) => v >= 75).map(([k]) => k.toLowerCase());
  const weak = Object.entries(r.radar).filter(([k, v]) => v <= 30 && k !== 'Pass acc.').map(([k]) => k.toLowerCase());
  if (strengths.length) lines.push(`Stood out for ${strengths.join(', ')} relative to the other players in this clip.`);
  if (r.passes) {
    const acc = Math.round(r.passAcc * 100);
    lines.push(`Completed ${r.passesCompleted} of ${r.passes} detected passes (${acc}%).` + (acc < 60 ? ' Work on body shape and scanning before receiving.' : ''));
  } else if (r.touches) lines.push(`Had ${r.touches} touch${r.touches > 1 ? 'es' : ''} on the ball but no detected passes.`);
  if (r.sprints >= 3) lines.push(`Made ${r.sprints} sprints – good intensity; check recovery positioning after each.`);
  if (weak.length) lines.push(`Low ${weak.join(', ')} in this sample – review whether that was role-driven or a coaching point.`);
  if (r.present < 15) lines.push('Short tracking window: treat these numbers as indicative only.');
  return lines.join(' ');
}

const camCache = new WeakMap();
/** Camera state of the sampled frame at time t (frames are sampled, so t matches exactly). */
function frameCam(project, t) {
  let m = camCache.get(project.frames);
  if (!m) {
    m = new Map(project.frames.map((f) => [f.t, { cam: f.cam || [0, 0], seg: f.seg ?? 0 }]));
    camCache.set(project.frames, m);
  }
  return m.get(t) || { cam: [0, 0], seg: 0 };
}
