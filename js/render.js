// Draws the broadcast view: video, tracking overlays, telestration and the minipitch.
import { applyH, PITCH } from './homography.js?v=15';
import { sampleAt, PLAYER_HEIGHT_M } from './stats.js?v=15';
import { calibAt } from './pitchmap.js?v=15';
import { rgba } from './util.js?v=15';

const TEAM_OTHER = '#c9d1d9';

export function teamColor(S, team) {
  return team === 2 ? TEAM_OTHER : S.project.teams[team].color;
}

/** Players and ball visible at time t (interpolated across short gaps). */
export function snapshot(S, t) {
  const out = { t, players: [], ball: null, cal: S.project ? calibAt(S.project, t) : null };
  const st = S.stats;
  if (!st) return out;
  const fps = S.project.sampleFps || 10;
  const tol = 0.6 / fps;
  for (const [id, ser] of st.series.players) {
    const pl = S.project.players[id];
    if (!pl) continue;
    const s = sampleAt(ser, t, 1.0, tol);
    if (s) out.players.push({ id: +id, x: s.x, y: s.y, w: s.w, h: s.h, fx: s.x, fy: s.y + s.h / 2, mx: s.mx, my: s.my, team: pl.team });
  }
  out.ball = sampleAt(st.series.ball, t, 0.8, tol);
  return out;
}

export function pxPerMetre(snap, x, y, fallback) {
  let best = null, bd = Infinity;
  for (const p of snap.players) {
    const d = Math.hypot(p.fx - x, p.fy - y);
    if (d < bd) { bd = d; best = p; }
  }
  return best ? best.h / PLAYER_HEIGHT_M : fallback;
}

/** Ground distance in metres between two image points. */
export function groundDistance(S, snap, a, b) {
  if (snap.cal) {
    const pa = applyH(snap.cal.H, a), pb = applyH(snap.cal.H, b);
    return { m: Math.hypot(pa[0] - pb[0], pa[1] - pb[1]), approx: false };
  }
  const ppm = pxPerMetre(snap, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, null);
  if (!ppm) return null;
  return { m: Math.hypot(a[0] - b[0], a[1] - b[1]) / ppm, approx: true };
}

const toImg = (cal, p) => applyH(cal.Hinv, p);

/**
 * Render one frame.
 * @param cam mutable camera state {cx, cy, z} (smoothed between calls)
 */
export function renderFrame(ctx, S, t, opts, cam) {
  const { W, H } = S.project;
  const snap = snapshot(S, t);
  const sel = S.selected;
  const spot = S.spotlight != null ? snap.players.find((p) => p.id === S.spotlight) : null;

  // Camera follow (1.5× zoom on the spotlight player).
  const tz = spot ? 1.5 : 1;
  const tcx = spot ? spot.x : W / 2, tcy = spot ? spot.y : H / 2;
  if (cam.z == null) Object.assign(cam, { cx: tcx, cy: tcy, z: tz });
  const k = opts.instant ? 1 : 0.15;
  cam.z += (tz - cam.z) * k;
  cam.cx += (tcx - cam.cx) * k;
  cam.cy += (tcy - cam.cy) * k;
  const hw = W / (2 * cam.z), hh = H / (2 * cam.z);
  cam.cx = Math.max(hw, Math.min(W - hw, cam.cx));
  cam.cy = Math.max(hh, Math.min(H - hh, cam.cy));

  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, W, H);
  ctx.translate(W / 2, H / 2);
  ctx.scale(cam.z, cam.z);
  ctx.translate(-cam.cx, -cam.cy);
  ctx.drawImage(S.video, 0, 0, W, H);

  const lw = Math.max(2, W / 640);
  const font = Math.max(12, Math.round(W / 90));

  if (opts.calibPreview && snap.cal) drawPitchLines(ctx, snap.cal, lw);
  if (S.liveFrame) drawLive(ctx, S.liveFrame, lw, font);

  if (S.stats) {
    if (opts.shape) drawShapes(ctx, S, snap);
    if (opts.offside) drawOffside(ctx, S, snap, lw, font);
    if (opts.ball && snap.ball) drawBall(ctx, S, t, snap.ball, lw);
    if (opts.boxes) drawPlayers(ctx, S, snap, lw, font);
    else if (sel != null) drawPlayers(ctx, S, { players: snap.players.filter((p) => p.id === sel) }, lw, font);
    if (opts.pass && sel != null) drawPredictPass(ctx, S, snap, sel, lw, font);
  }

  for (const a of S.project.annotations) {
    const alpha = annAlpha(a, t);
    if (alpha > 0) drawAnnotation(ctx, S, snap, a, lw, font, alpha);
  }
  if (S.draft) drawAnnotation(ctx, S, snap, S.draft, lw, font, 1);

  if (spot) {
    ctx.fillStyle = 'rgba(0,0,0,.55)';
    ctx.beginPath();
    ctx.rect(0, 0, W, H);
    ctx.ellipse(spot.x, spot.y, spot.w * 1.6, spot.h * 0.85, 0, 0, Math.PI * 2);
    ctx.fill('evenodd');
    drawFootRing(ctx, spot.fx, spot.fy, spot.w, '#ffd23f', lw * 1.6, t);
  }

  if (S.calibClicks?.length) {
    ctx.fillStyle = '#ffd23f';
    S.calibClicks.forEach(([x, y], i) => {
      ctx.beginPath(); ctx.arc(x, y, lw * 4, 0, Math.PI * 2); ctx.fill();
      label(ctx, String(i + 1), x + lw * 6, y - lw * 6, font, '#ffd23f', '#000');
    });
  }
  ctx.restore();

  if (opts.mini && S.stats) {
    const mw = Math.round(W * 0.24), mh = Math.round((mw * PITCH.width) / PITCH.length);
    drawMiniPitch(ctx, S, snap, W - mw - W * 0.015, H - mh - W * 0.015, mw, mh, t);
  }
  if (opts.hud && S.project) drawVideoHud(ctx, S, opts.hud(t), W, H);
  return snap;
}

/** Broadcast-style score bug (top-left) and a goal banner. */
function drawVideoHud(ctx, S, info, W, H) {
  const fs = Math.max(12, Math.round(H / 32));
  const pad = fs * 0.45;
  ctx.save();
  ctx.font = `800 ${fs}px Inter, system-ui, sans-serif`;
  ctx.textBaseline = 'middle';
  const [t0, t1] = S.project.teams;
  const parts = [
    { text: t0.name.slice(0, 3).toUpperCase(), bar: t0.color },
    { text: `${info.score[0]}-${info.score[1]}`, score: true },
    { text: t1.name.slice(0, 3).toUpperCase(), bar: t1.color },
    { text: info.clock, clock: true },
  ];
  let x = W * 0.02;
  const y = H * 0.035;
  const h = fs * 1.6;
  for (const p of parts) {
    const w = ctx.measureText(p.text).width + pad * 2;
    ctx.fillStyle = p.score ? '#f4f6f8' : p.clock ? 'rgba(45,212,191,.92)' : 'rgba(6,10,16,.85)';
    ctx.fillRect(x, y, w, h);
    if (p.bar) { ctx.fillStyle = p.bar; ctx.fillRect(x, y + h - fs * 0.18, w, fs * 0.18); }
    ctx.fillStyle = p.score ? '#06101a' : p.clock ? '#04211d' : '#fff';
    ctx.fillText(p.text, x + pad, y + h / 2);
    x += w;
  }
  if (info.banner) {
    const bs = Math.round(H / 9);
    ctx.font = `900 ${bs}px Inter, system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.fillStyle = 'rgba(6,10,16,.6)';
    ctx.fillRect(0, H / 2 - bs * 0.75, W, bs * 1.5);
    ctx.fillStyle = info.banner.color || '#ffd23f';
    ctx.fillText(info.banner.text, W / 2, H / 2);
  }
  ctx.restore();
}

function annAlpha(a, t) {
  if (a.t1 === -1) return 1;
  if (t < a.t0 - 0.05 || t > a.t1 + 0.25) return 0;
  return Math.min(1, (t - a.t0 + 0.05) / 0.15, (a.t1 + 0.25 - t) / 0.25);
}

function drawLive(ctx, f, lw, font) {
  ctx.lineWidth = lw;
  for (const [id, x, y, w, h] of f.p) {
    ctx.strokeStyle = '#2dd4bf';
    ctx.strokeRect(x - w / 2, y - h / 2, w, h);
    label(ctx, '#' + id, x - w / 2, y - h / 2 - 3, font * 0.8, '#2dd4bf', '#000');
  }
  if (f.b) {
    ctx.strokeStyle = '#ffd23f';
    ctx.beginPath(); ctx.arc(f.b[0], f.b[1], Math.max(f.b[2], 6), 0, Math.PI * 2); ctx.stroke();
  }
}

function drawPlayers(ctx, S, snap, lw, font) {
  for (const p of snap.players) {
    const c = teamColor(S, p.team);
    const isSel = p.id === S.selected;
    ctx.lineWidth = isSel ? lw * 2 : lw;
    ctx.strokeStyle = c;
    ctx.beginPath();
    ctx.ellipse(p.fx, p.fy, p.w * 0.55, p.w * 0.18, 0, 0, Math.PI * 2);
    ctx.stroke();
    const name = S.project.players[p.id]?.name;
    label(ctx, name || String(p.id), p.x, p.y - p.h / 2 - 4, font * (isSel ? 1 : 0.8), '#fff', rgba(c, 0.85), true);
  }
}

export function drawFootRing(ctx, x, y, w, color, lw, t) {
  const pulse = 1 + 0.08 * Math.sin(t * 6);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.shadowColor = color;
  ctx.shadowBlur = lw * 4;
  ctx.beginPath();
  ctx.ellipse(x, y, w * 0.9 * pulse, w * 0.3 * pulse, 0, 0, Math.PI * 2);
  ctx.stroke();
  ctx.globalAlpha = 0.25;
  ctx.fillStyle = color;
  ctx.fill();
  ctx.restore();
}

function drawBall(ctx, S, t, b, lw) {
  ctx.strokeStyle = '#ffd23f';
  ctx.lineWidth = lw;
  ctx.beginPath();
  ctx.arc(b.x, b.y, Math.max(b.w, b.h) / 2 + lw * 2, 0, Math.PI * 2);
  ctx.stroke();
}

function hull(pts) {
  if (pts.length < 3) return pts;
  pts = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const p of pts) { while (lower.length >= 2 && cross(lower.at(-2), lower.at(-1), p) <= 0) lower.pop(); lower.push(p); }
  for (const p of pts.slice().reverse()) { while (upper.length >= 2 && cross(upper.at(-2), upper.at(-1), p) <= 0) upper.pop(); upper.push(p); }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

function drawShapes(ctx, S, snap) {
  for (const k of [0, 1]) {
    const pts = snap.players.filter((p) => p.team === k).map((p) => [p.fx, p.fy]);
    if (pts.length < 3) continue;
    const h = hull(pts);
    const c = teamColor(S, k);
    ctx.fillStyle = rgba(c, 0.14);
    ctx.strokeStyle = rgba(c, 0.8);
    ctx.lineWidth = 2;
    ctx.setLineDash([8, 6]);
    ctx.beginPath();
    h.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

/** Team currently in possession (nearest player within reach of the ball), or null. */
export function possessionTeam(snap) {
  if (!snap.ball) return null;
  let best = null, bd = Infinity;
  for (const p of snap.players) {
    if (p.team === 2) continue;
    const d = Math.hypot(p.fx - snap.ball.x, p.fy - snap.ball.y) / p.h;
    if (d < bd) { bd = d; best = p; }
  }
  return best && bd < 0.8 ? best.team : null;
}

export function offsideX(S, snap, team) {
  if (!snap.cal) return null;
  const xs = snap.players.filter((p) => p.team === team).map((p) => applyH(snap.cal.H, [p.fx, p.fy])[0]);
  if (xs.length < 2) return null;
  const homeRight = S.project.homeAttacksRight;
  const defendsLeft = team === 0 ? homeRight : !homeRight;
  xs.sort((a, b) => (defendsLeft ? a - b : b - a));
  return xs[1]; // second-deepest defender (goalkeeper usually deepest)
}

function drawOffside(ctx, S, snap, lw, font) {
  if (!snap.cal) return;
  const poss = possessionTeam(snap);
  const defending = poss === null ? [0, 1] : [1 - poss];
  for (const k of defending) {
    const x = offsideX(S, snap, k);
    if (x == null) continue;
    const a = toImg(snap.cal, [x, 0]), b = toImg(snap.cal, [x, PITCH.width]);
    ctx.strokeStyle = teamColor(S, k);
    ctx.lineWidth = lw * 1.5;
    ctx.setLineDash([14, 8]);
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    ctx.setLineDash([]);
    label(ctx, `${S.project.teams[k].name} offside line`, a[0] + (b[0] - a[0]) * 0.1, a[1] + (b[1] - a[1]) * 0.1, font * 0.8, '#000', teamColor(S, k));
  }
}

/** Top-3 passing options for a player: distance + lane clearance from opponents. */
export function predictPasses(S, snap, selId) {
  const me = snap.players.find((p) => p.id === selId);
  if (!me || me.team === 2) return [];
  const tp = { calibrated: !!snap.cal };
  const toM = (p) => (tp.calibrated ? applyH(snap.cal.H, [p.fx, p.fy]) : [p.fx / (p.h / PLAYER_HEIGHT_M), p.fy / (p.h / PLAYER_HEIGHT_M)]);
  const m = toM(me);
  const opps = snap.players.filter((p) => p.team !== me.team && p.team !== 2).map(toM);
  const opts = [];
  for (const p of snap.players) {
    if (p.id === me.id || p.team !== me.team) continue;
    const q = toM(p);
    if (tp.calibrated && (q[0] < 0 || q[0] > PITCH.length || q[1] < 0 || q[1] > PITCH.width)) continue;
    const d = Math.hypot(q[0] - m[0], q[1] - m[1]);
    if (d < 3 || d > 50) continue;
    const clear = opps.length ? Math.min(...opps.map((o) => segDist(o, m, q))) : 10;
    const score = Math.exp(-((d - 14) ** 2) / (2 * 11 ** 2)) / (1 + Math.exp(-(clear - 2) / 0.8));
    opts.push({ p, d, clear, score });
  }
  opts.sort((a, b) => b.score - a.score);
  const top = opts.slice(0, 3);
  const sum = top.reduce((a, o) => a + o.score, 0) || 1;
  top.forEach((o) => (o.prob = o.score / sum));
  return top.map((o) => ({ ...o, approx: !tp.calibrated }));
}

function segDist(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const L = dx * dx + dy * dy || 1;
  const k = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L));
  return Math.hypot(p[0] - (a[0] + k * dx), p[1] - (a[1] + k * dy));
}

function drawPredictPass(ctx, S, snap, selId, lw, font) {
  const me = snap.players.find((p) => p.id === selId);
  if (!me) return;
  predictPasses(S, snap, selId).forEach((o, i) => {
    ctx.strokeStyle = i === 0 ? '#2dd4bf' : 'rgba(45,212,191,.6)';
    ctx.lineWidth = lw * (i === 0 ? 2 : 1.3);
    ctx.setLineDash([10, 7]);
    ctx.beginPath(); ctx.moveTo(me.fx, me.fy); ctx.lineTo(o.p.fx, o.p.fy); ctx.stroke();
    ctx.setLineDash([]);
    arrowHead(ctx, me.fx, me.fy, o.p.fx, o.p.fy, lw * 5);
    label(ctx, `${Math.round(o.prob * 100)}% · ${o.approx ? '≈' : ''}${o.d.toFixed(0)} m`, (me.fx + o.p.fx) / 2, (me.fy + o.p.fy) / 2 - 4, font * 0.8, '#04211d', '#2dd4bf', true);
  });
}

// ---------- telestration ----------
function drawAnnotation(ctx, S, snap, a, lw, font, alpha) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = a.color;
  ctx.fillStyle = a.color;
  ctx.lineWidth = lw * 2;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  const showDist = (p1, p2) => {
    const g = groundDistance(S, snap, p1, p2);
    if (g && g.m >= 1) label(ctx, `${g.approx ? '≈' : ''}${g.m.toFixed(1)} m`, (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 - lw * 4, font, '#000', a.color, true);
  };
  if (a.type === 'arrow' || a.type === 'line') {
    ctx.beginPath(); ctx.moveTo(...a.p1); ctx.lineTo(...a.p2); ctx.stroke();
    if (a.type === 'arrow') arrowHead(ctx, ...a.p1, ...a.p2, lw * 7);
    showDist(a.p1, a.p2);
  } else if (a.type === 'cross') {
    drawCross(ctx, S, snap, a, lw, font);
  } else if (a.type === 'free') {
    ctx.beginPath();
    a.pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.stroke();
  } else if (a.type === 'label') {
    label(ctx, a.text, a.p1[0], a.p1[1], font * 1.3, '#000', a.color, true);
  } else if (a.type === 'ring') {
    const p = snap.players.find((q) => q.id === a.trackId);
    if (p) {
      drawFootRing(ctx, p.fx, p.fy, p.w, a.color, lw * 1.5, 0);
      const name = S.project.players[p.id]?.name;
      if (name) label(ctx, name, p.fx, p.fy + p.w * 0.6 + font, font, '#000', a.color, true);
    }
  } else if (a.type === 'zone') {
    const quad = zoneQuad(snap.cal, a.p1, a.p2);
    ctx.globalAlpha = alpha * 0.28;
    ctx.beginPath(); quad.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath(); ctx.fill();
    ctx.globalAlpha = alpha;
    ctx.lineWidth = lw * 1.2;
    ctx.stroke();
  }
  ctx.restore();
}

/** Zone drawn as a rectangle on the grass (perspective-correct when calibrated). */
export function zoneQuad(c, p1, p2) {
  if (c?.H) {
    const a = applyH(c.H, p1), b = applyH(c.H, p2);
    return [[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]].map((p) => applyH(c.Hinv, p));
  }
  return [p1, [p2[0], p1[1]], p2, [p1[0], p2[1]]];
}

function drawCross(ctx, S, snap, a, lw, font) {
  const g = groundDistance(S, snap, a.p1, a.p2);
  const metres = g ? g.m : Math.hypot(a.p2[0] - a.p1[0], a.p2[1] - a.p1[1]) / (S.project.H / 40);
  const peak = Math.max(1, Math.min(9, metres * 0.17)); // apex height in metres
  const fallback = S.project.H / 40;
  const pts = [];
  for (let i = 0; i <= 40; i++) {
    const s = i / 40;
    const gx = a.p1[0] + (a.p2[0] - a.p1[0]) * s, gy = a.p1[1] + (a.p2[1] - a.p1[1]) * s;
    const hpx = peak * 4 * s * (1 - s) * pxPerMetre(snap, gx, gy, fallback);
    pts.push([gx, gy, gy - hpx]);
  }
  // Ground shadow
  ctx.save();
  ctx.globalAlpha *= 0.45;
  ctx.setLineDash([6, 6]);
  ctx.lineWidth = lw;
  ctx.beginPath(); ctx.moveTo(...a.p1); ctx.lineTo(...a.p2); ctx.stroke();
  ctx.restore();
  ctx.beginPath();
  pts.forEach(([x, , y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.stroke();
  const n = pts.length;
  arrowHead(ctx, pts[n - 3][0], pts[n - 3][2], pts[n - 1][0], pts[n - 1][2], lw * 7);
  const apex = pts[20];
  if (g) label(ctx, `${g.approx ? '≈' : ''}${g.m.toFixed(1)} m`, apex[0], apex[2] - lw * 5, font, '#000', a.color, true);
}

function arrowHead(ctx, x1, y1, x2, y2, size) {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - size * Math.cos(ang - 0.45), y2 - size * Math.sin(ang - 0.45));
  ctx.lineTo(x2 - size * Math.cos(ang + 0.45), y2 - size * Math.sin(ang + 0.45));
  ctx.closePath();
  ctx.fill();
}

export function label(ctx, text, x, y, size, fg, bg, center = false) {
  ctx.save();
  ctx.globalAlpha = Math.min(1, ctx.globalAlpha);
  ctx.font = `700 ${Math.round(size)}px Inter, system-ui, sans-serif`;
  const w = ctx.measureText(text).width;
  const pad = size * 0.35;
  const x0 = center ? x - w / 2 - pad : x;
  ctx.fillStyle = bg;
  roundRect(ctx, x0, y - size - pad * 0.6, w + pad * 2, size + pad * 1.4, size * 0.3);
  ctx.fill();
  ctx.fillStyle = fg;
  ctx.fillText(text, x0 + pad, y - pad * 0.1);
  ctx.restore();
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

// ---------- pitch drawing ----------
const PITCH_LINES = (() => {
  const L = PITCH.length, Wd = PITCH.width, segs = [];
  const rect = (x0, y0, x1, y1) => segs.push([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]);
  rect(0, 0, L, Wd);
  segs.push([[L / 2, 0], [L / 2, Wd]]);
  rect(0, 13.84, 16.5, 54.16); rect(L - 16.5, 13.84, L, 54.16);
  rect(0, 24.84, 5.5, 43.16); rect(L - 5.5, 24.84, L, 43.16);
  const circle = [];
  for (let i = 0; i <= 48; i++) circle.push([L / 2 + 9.15 * Math.cos((i / 48) * 2 * Math.PI), Wd / 2 + 9.15 * Math.sin((i / 48) * 2 * Math.PI)]);
  segs.push(circle);
  return segs;
})();

function drawPitchLines(ctx, cal, lw) {
  ctx.strokeStyle = 'rgba(255,210,63,.85)';
  ctx.lineWidth = lw;
  for (const seg of PITCH_LINES) {
    ctx.beginPath();
    seg.forEach((p, i) => { const q = toImg(cal, p); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); });
    ctx.stroke();
  }
}

export function drawPitch(ctx, x, y, w, h) {
  const sx = w / PITCH.length, sy = h / PITCH.width;
  ctx.fillStyle = '#14402a';
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = 'rgba(255,255,255,.55)';
  ctx.lineWidth = Math.max(1, w / 300);
  for (const seg of PITCH_LINES) {
    ctx.beginPath();
    seg.forEach(([px, py], i) => (i ? ctx.lineTo(x + px * sx, y + py * sy) : ctx.moveTo(x + px * sx, y + py * sy)));
    ctx.stroke();
  }
}

export function drawMiniPitch(ctx, S, snap, x, y, w, h, t) {
  ctx.save();
  ctx.globalAlpha = 0.92;
  drawPitch(ctx, x, y, w, h);
  ctx.globalAlpha = 1;
  const sx = w / PITCH.length, sy = h / PITCH.width;
  const toBoard = (mx, my) => [x + Math.max(-2, Math.min(PITCH.length + 2, mx)) * sx, y + Math.max(-2, Math.min(PITCH.width + 2, my)) * sy];
  const cal = snap.cal;
  const map = (px, py) => (cal ? toBoard(...applyH(cal.H, [px, py])) : null);
  const at = (p) => (p.mx != null ? toBoard(p.mx, p.my) : null);
  ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip();
  // Team hulls
  for (const k of [0, 1]) {
    const pts = snap.players.filter((p) => p.team === k).map(at).filter(Boolean);
    if (pts.length < 3) continue;
    const hl = hull(pts);
    ctx.fillStyle = rgba(teamColor(S, k), 0.18);
    ctx.beginPath(); hl.forEach(([a, b], i) => (i ? ctx.lineTo(a, b) : ctx.moveTo(a, b))); ctx.closePath(); ctx.fill();
  }
  // Pitch-mirrored drawings (need a calibration to place image points on the pitch)
  if (cal) {
    for (const a of S.project.annotations) {
      if (annAlpha(a, t) <= 0 || !['arrow', 'line', 'cross'].includes(a.type)) continue;
      const p1 = map(...a.p1), p2 = map(...a.p2);
      ctx.strokeStyle = a.color; ctx.fillStyle = a.color; ctx.lineWidth = Math.max(1.5, w / 160);
      ctx.beginPath(); ctx.moveTo(...p1); ctx.lineTo(...p2); ctx.stroke();
      if (a.type !== 'line') arrowHead(ctx, ...p1, ...p2, w / 40);
    }
  }
  if (S.selected != null) {
    const me = snap.players.find((p) => p.id === S.selected);
    if (me && at(me)) {
      for (const o of predictPasses(S, snap, S.selected)) {
        if (!at(o.p)) continue;
        ctx.strokeStyle = 'rgba(45,212,191,.8)'; ctx.setLineDash([4, 3]); ctx.lineWidth = Math.max(1, w / 220);
        ctx.beginPath(); ctx.moveTo(...at(me)); ctx.lineTo(...at(o.p)); ctx.stroke(); ctx.setLineDash([]);
      }
    }
  }
  const r = Math.max(3, w / 75);
  for (const p of snap.players) {
    const q = at(p);
    if (!q) continue;
    ctx.fillStyle = teamColor(S, p.team);
    ctx.beginPath(); ctx.arc(q[0], q[1], p.id === S.selected ? r * 1.5 : r, 0, Math.PI * 2); ctx.fill();
    if (p.id === S.selected) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke(); }
  }
  if (snap.ball?.mx != null) {
    const [bx, by] = toBoard(snap.ball.mx, snap.ball.my);
    ctx.fillStyle = '#ffd23f';
    ctx.beginPath(); ctx.arc(bx, by, r * 0.75, 0, Math.PI * 2); ctx.fill();
  }
  ctx.restore();
  ctx.strokeStyle = 'rgba(255,255,255,.4)';
  ctx.strokeRect(x, y, w, h);
  if (!cal) {
    ctx.fillStyle = 'rgba(255,255,255,.75)';
    ctx.font = `600 ${Math.max(9, Math.round(w / 28))}px Inter, sans-serif`;
    ctx.fillText('approx. – calibrate for true positions', x + 4, y + h - 5);
  }
}
