// Match events: automatic detection (goals, shots, highlight moments) plus manual tagging, and the
// counters built from them.
import { applyH, PITCH } from './homography.js?v=15';
import { calibAt } from './pitchmap.js?v=15';

export const EVENT_TYPES = {
  goal: { label: 'Goal', icon: '⚽' },
  shot: { label: 'Shot', icon: '🎯' },
  onTarget: { label: 'Shot on target', icon: '🥅' },
  save: { label: 'Save', icon: '🧤' },
  corner: { label: 'Corner', icon: '⛳' },
  freeKick: { label: 'Free kick', icon: '🦶' },
  foul: { label: 'Foul', icon: '⚠️' },
  offside: { label: 'Offside', icon: '🚩' },
  yellow: { label: 'Yellow card', icon: '🟨' },
  red: { label: 'Red card', icon: '🟥' },
  highlight: { label: 'Possible goal / big chance', icon: '❗' },
};

const GOAL_Y0 = PITCH.width / 2 - 3.66, GOAL_Y1 = PITCH.width / 2 + 3.66;

/** Which team attacks the goal at x = 0 (left) or x = 105 (right). */
function attackerOf(project, rightGoal) {
  const homeRight = project.homeAttacksRight !== false;
  return rightGoal === homeRight ? 0 : 1;
}

/**
 * Detect events from tracking. Returns [{key, t, type, team, conf, auto:true, why}].
 * - Calibrated shots: ball pitch position and speed.
 *   Shot: ball ≥ 14 m/s heading at a goal from within 40 m, projected to cross the goal line near it.
 *   Goal: ball seen inside the goal mouth, or a shot on target followed by the ball vanishing.
 * - Any footage: broadcast pattern after a goal or big chance: play near a goal, then a camera cut
 *   to close-ups / replays lasting several seconds.
 */
export function detectEvents(project, stats) {
  const out = [];
  if (!stats) return out;
  const ball = [];
  for (const b of stats.series.ball) {
    const cal = calibAt(project, b.t);
    if (!cal) continue;
    const [mx, my] = applyH(cal.H, [b.x, b.y]);
    ball.push({ t: b.t, mx, my });
  }

  // ---- shots and goals (calibrated) ----
  let lastShotT = -1e9;
  for (let i = 1; i < ball.length; i++) {
    const a = ball[i - 1], b = ball[i];
    const dt = b.t - a.t;
    if (dt <= 0 || dt > 0.35) continue;
    const vx = (b.mx - a.mx) / dt, vy = (b.my - a.my) / dt;
    const speed = Math.hypot(vx, vy);
    if (speed < 14 || speed > 45 || b.t - lastShotT < 2) continue;
    const right = vx > 0;
    const gx = right ? PITCH.length : 0;
    const distToGoal = Math.abs(gx - a.mx);
    if (distToGoal > 40 || Math.abs(vx) < speed * 0.5) continue;
    const crossY = a.my + vy * ((gx - a.mx) / vx);
    if (crossY < GOAL_Y0 - 9 || crossY > GOAL_Y1 + 9) continue;
    lastShotT = b.t;
    const onTarget = crossY > GOAL_Y0 - 0.5 && crossY < GOAL_Y1 + 0.5;
    out.push({
      t: a.t, type: onTarget ? 'onTarget' : 'shot', team: attackerOf(project, right), conf: 0.6,
      why: `ball ${(speed * 3.6).toFixed(0)} km/h toward goal from ${distToGoal.toFixed(0)} m`,
      right,
    });
  }
  const inMouth = (p) => p.my > GOAL_Y0 - 0.6 && p.my < GOAL_Y1 + 0.6 && (p.mx < 0.2 || p.mx > PITCH.length - 0.2) && p.mx > -3.5 && p.mx < PITCH.length + 3.5;
  let lastGoalT = -1e9;
  for (let i = 0; i < ball.length; i++) {
    const p = ball[i];
    if (!inMouth(p) || p.t - lastGoalT < 10) continue;
    const nxt = ball[i + 1];
    const confirmed = nxt && nxt.t - p.t < 0.6 && inMouth(nxt);
    const vanished = !nxt || nxt.t - p.t > 1.2;
    if (!confirmed && !vanished) continue;
    // The ball must arrive from the pitch at shooting pace; a "ball" that sits on the goal line
    // (post base, net) is a false detection.
    const right = p.mx > PITCH.length / 2;
    const prev = ball.filter((b) => b.t < p.t && b.t >= p.t - 1.5 && (right ? b.mx < PITCH.length - 2 : b.mx > 2)).at(-1);
    if (!prev) continue;
    const pace = Math.hypot(p.mx - prev.mx, p.my - prev.my) / (p.t - prev.t);
    if (pace < 6) continue;
    lastGoalT = p.t;
    out.push({ t: p.t, type: 'goal', team: attackerOf(project, p.mx > PITCH.length / 2), conf: confirmed ? 0.8 : 0.55, why: confirmed ? 'ball inside the goal' : 'ball reached the goal mouth, then disappeared' });
  }
  // A shot on target whose ball is never seen again in play, with a cut soon after: likely goal.
  for (const s of out.filter((e) => e.type === 'onTarget')) {
    if (out.some((e) => e.type === 'goal' && Math.abs(e.t - s.t) < 4)) continue;
    const after = ball.filter((b) => b.t > s.t && b.t < s.t + 3);
    const cut = project.frames.some((f, i) => i && f.t > s.t && f.t < s.t + 6 && f.seg !== project.frames[i - 1].seg);
    if (after.length <= 1 && cut) out.push({ t: s.t + 0.5, type: 'goal', team: s.team, conf: 0.45, why: 'shot on target, ball lost, then a camera cut' });
  }

  // ---- broadcast pattern (works without calibration) ----
  out.push(...detectHighlights(project, stats));

  // ---- the on-screen score (broadcast footage) ----
  if (project.score?.changes) scoreGoals(project, out);

  for (const e of out) {
    e.auto = true;
    e.key = `${e.type}@${e.t.toFixed(1)}`;
    delete e.right;
  }
  return out.sort((a, b) => a.t - b.t);
}

/** Seconds before a score change in which the goal itself is looked for. */
const SCORE_LOOKBACK = 60;

/**
 * When the scoreboard was read (see scoreboard.js), it decides which goals count: each score
 * change is one goal, placed at the latest goal, shot on target or near-goal moment before the
 * change (the score updates after the celebration and replays), and goals the tracking found
 * without a score change (offside, fouls, a ball beside the post that looked in) become
 * "possible goal" moments instead.
 */
function scoreGoals(project, out) {
  const teamOf = (side) => (side === 'left' ? 0 : side === 'right' ? 1 : null);
  const used = new Set();
  const goals = [];
  for (const c of project.score.changes) {
    const team = teamOf(c.side);
    // The score was last seen unchanged at tPrev: the goal came before the new score showed.
    const end = c.t, start = (c.tPrev ?? c.t) - SCORE_LOOKBACK;
    const rank = { goal: 3, onTarget: 2, highlight: 1 };
    let best = null;
    for (const e of out) {
      if (!rank[e.type] || used.has(e) || e.t < start || e.t > end) continue;
      if (team != null && e.team !== team && e.type !== 'highlight') continue;
      // Prefer the strongest kind, then the latest.
      if (!best || rank[e.type] > rank[best.type] || (rank[e.type] === rank[best.type] && e.t > best.t)) best = e;
    }
    if (best) used.add(best);
    goals.push({
      t: best ? best.t : c.tPrev ?? c.t, type: 'goal', team: team ?? best?.team ?? 0, conf: best ? 0.9 : 0.7,
      why: best ? `score changed on the scoreboard; ${best.why}` : 'score changed on the scoreboard',
    });
  }
  for (let i = out.length - 1; i >= 0; i--) {
    const e = out[i];
    if (e.type === 'goal' && !used.has(e)) {
      out[i] = { ...e, type: 'highlight', conf: 0.4, why: `${e.why}, but the score did not change (offside or foul?)` };
    } else if (used.has(e) && (e.type === 'highlight' || e.type === 'goal')) out.splice(i, 1); // now a goal
  }
  out.push(...goals);
}

function detectHighlights(project, stats) {
  const fr = project.frames;
  if (!fr.length || fr[0].seg == null) return [];
  const wide = fr.map((f) => f.mh).filter((v) => v > 0).sort((a, b) => a - b);
  const typicalH = wide[Math.floor(wide.length * 0.3)] || project.H * 0.08;
  const isClose = (f) => f.np < 4 || f.mh > typicalH * 2.2;
  const out = [];
  let lastT = -1e9;
  for (let i = 1; i < fr.length; i++) {
    if (fr[i].seg === fr[i - 1].seg) continue; // only at cuts
    const t = fr[i].t;
    if (t - lastT < 20) continue;
    // What follows the cut: close-ups and/or more cuts (replays) for a few seconds.
    const next = fr.filter((f) => f.t >= t && f.t < t + 8);
    const closeShare = next.filter(isClose).length / Math.max(1, next.length);
    const cuts = next.filter((f, k) => k && f.seg !== next[k - 1].seg).length;
    if (closeShare < 0.5 && cuts < 2) continue;
    // What preceded it: the ball (or the players) near one end of the pitch.
    const before = stats.series.ball.filter((b) => b.t > t - 4 && b.t < t && b.mx != null);
    const xs = before.length ? before.map((b) => b.mx) : stats.series.players.size
      ? [...stats.series.players.values()].flatMap((s) => s.filter((p) => p.t > t - 3 && p.t < t && p.mx != null).map((p) => p.mx))
      : [];
    if (!xs.length) continue;
    const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
    if (mean > 30 && mean < PITCH.length - 30) continue; // play was in midfield
    lastT = t;
    const right = mean > PITCH.length / 2;
    out.push({ t: Math.max(0, t - 1), type: 'highlight', team: attackerOf(project, right), conf: 0.35, why: `play near a goal, then ${cuts >= 2 ? 'replays' : 'close-ups'} after a camera cut` });
  }
  return out;
}

/**
 * Event list shown to the user: manual events plus auto events that were not dismissed and that
 * do not duplicate a manual event of the same kind within 4 s.
 */
export function mergedEvents(project, auto) {
  const manual = (project.events || []).map((e) => ({ ...e, auto: false }));
  const dismissed = new Set(project.dismissedEvents || []);
  const keep = (auto || []).filter((a) => !dismissed.has(a.key) && !manual.some((m) => m.type === a.type && Math.abs(m.t - a.t) < 4));
  return [...manual, ...keep].sort((a, b) => a.t - b.t);
}

/** Per-team counts of each event type up to time t (Infinity = whole clip). */
export function countEvents(events, t = Infinity) {
  const c = [{}, {}];
  for (const e of events) {
    if (e.t > t || (e.team !== 0 && e.team !== 1) || e.type === 'highlight') continue;
    c[e.team][e.type] = (c[e.team][e.type] || 0) + 1;
    // A goal or a shot on target is also a shot; a goal is also on target.
    if (e.type === 'onTarget' || e.type === 'goal') c[e.team].shotsTotal = (c[e.team].shotsTotal || 0) + 1;
    if (e.type === 'goal') c[e.team].onTargetTotal = (c[e.team].onTargetTotal || 0) + 1;
  }
  for (const k of [0, 1]) {
    c[k].shotsTotal = (c[k].shotsTotal || 0) + (c[k].shot || 0);
    c[k].onTargetTotal = (c[k].onTargetTotal || 0) + (c[k].onTarget || 0);
  }
  return c;
}
