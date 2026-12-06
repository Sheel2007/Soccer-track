// Tactical board: top-down pitch with player chips and the ball, synced to the video.
import { PITCH } from './homography.js?v=15';
import { sampleAt } from './stats.js?v=15';
import { teamColor } from './render.js?v=15';
import { hexToRgb } from './util.js?v=15';

const MARGIN = 4; // metres of grass drawn around the pitch

/** Pitch metres → board pixels for a w×h canvas (letterboxed, pitch keeps its aspect). */
export function boardTransform(w, h) {
  const tw = PITCH.length + MARGIN * 2, th = PITCH.width + MARGIN * 2;
  const s = Math.min(w / tw, h / th);
  const ox = (w - tw * s) / 2 + MARGIN * s, oy = (h - th * s) / 2 + MARGIN * s;
  return { s, ox, oy, to: (mx, my) => [ox + mx * s, oy + my * s], from: (x, y) => [(x - ox) / s, (y - oy) / s] };
}

let grassCache = null;
function grass(w, h, T) {
  if (grassCache && grassCache.w === w && grassCache.h === h) return grassCache.c;
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const g = c.getContext('2d');
  g.fillStyle = '#2e8a35';
  g.fillRect(0, 0, w, h);
  // Mowing stripes across the length, like a broadcast pitch.
  // Aligned to the pitch, continued out to the canvas edges when the board is letterboxed.
  const swPx = ((PITCH.length + MARGIN * 2) / 14) * T.s;
  const x0 = T.to(-MARGIN, 0)[0];
  g.fillStyle = 'rgba(255,255,255,0.055)';
  for (let i = Math.floor(-x0 / swPx) - 1; x0 + i * swPx < w; i++) {
    if (((i % 2) + 2) % 2) continue;
    g.fillRect(x0 + i * swPx, 0, swPx, h);
  }
  // Fine grain so it reads as grass.
  const img = g.getImageData(0, 0, w, h);
  for (let i = 0; i < img.data.length; i += 4) {
    const v = (Math.random() - 0.5) * 14;
    img.data[i] += v; img.data[i + 1] += v; img.data[i + 2] += v * 0.5;
  }
  g.putImageData(img, 0, 0);
  grassCache = { w, h, c };
  return c;
}

function drawLines(g, T) {
  const L = PITCH.length, Wd = PITCH.width, s = T.s;
  g.strokeStyle = 'rgba(255,255,255,.85)';
  g.fillStyle = 'rgba(255,255,255,.85)';
  g.lineWidth = Math.max(1.5, s * 0.2);
  const rect = (x0, y0, x1, y1) => { const [a, b] = T.to(x0, y0); g.strokeRect(a, b, (x1 - x0) * s, (y1 - y0) * s); };
  const arc = (cx, cy, r, a0, a1) => { const [x, y] = T.to(cx, cy); g.beginPath(); g.arc(x, y, r * s, a0, a1); g.stroke(); };
  const dot = (cx, cy) => { const [x, y] = T.to(cx, cy); g.beginPath(); g.arc(x, y, Math.max(1.5, s * 0.3), 0, Math.PI * 2); g.fill(); };
  rect(0, 0, L, Wd);
  g.beginPath(); g.moveTo(...T.to(L / 2, 0)); g.lineTo(...T.to(L / 2, Wd)); g.stroke();
  arc(L / 2, Wd / 2, 9.15, 0, Math.PI * 2);
  dot(L / 2, Wd / 2);
  for (const right of [false, true]) {
    const x = (v) => (right ? L - v : v);
    const box = (d, half) => { const xa = Math.min(x(0), x(d)), xb = Math.max(x(0), x(d)); rect(xa, Wd / 2 - half, xb, Wd / 2 + half); };
    box(16.5, 20.16);
    box(5.5, 9.16);
    dot(x(11), Wd / 2);
    // Penalty arc: the part of the 9.15 m circle around the spot that lies outside the box.
    const a = Math.acos((16.5 - 11) / 9.15);
    arc(x(11), Wd / 2, 9.15, right ? Math.PI - a : -a, right ? Math.PI + a : a);
    // Goal
    g.save();
    g.lineWidth = Math.max(1.5, s * 0.25);
    const [gx, gy] = T.to(right ? L : -2, Wd / 2 - 3.66);
    g.strokeRect(gx, gy, 2 * s, 7.32 * s);
    g.restore();
  }
  for (const [cx, cy, a0] of [[0, 0, 0], [L, 0, Math.PI / 2], [L, Wd, Math.PI], [0, Wd, -Math.PI / 2]]) arc(cx, cy, 1, a0, a0 + Math.PI / 2);
}

function chip(g, x, y, r, hex, text, selected) {
  const [R, G, B] = hexToRgb(hex);
  // Drop shadow
  g.fillStyle = 'rgba(0,0,0,.35)';
  g.beginPath(); g.arc(x + r * 0.12, y + r * 0.18, r, 0, Math.PI * 2); g.fill();
  // Glossy disc like a magnetic tactics chip
  const grd = g.createRadialGradient(x - r * 0.35, y - r * 0.4, r * 0.1, x, y, r);
  const lift = (v, k) => Math.round(Math.min(255, v + (255 - v) * k));
  grd.addColorStop(0, `rgb(${lift(R, 0.45)},${lift(G, 0.45)},${lift(B, 0.45)})`);
  grd.addColorStop(0.7, `rgb(${R},${G},${B})`);
  grd.addColorStop(1, `rgb(${Math.round(R * 0.7)},${Math.round(G * 0.7)},${Math.round(B * 0.7)})`);
  g.fillStyle = grd;
  g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
  g.lineWidth = Math.max(1, r * 0.12);
  g.strokeStyle = selected ? '#fff' : 'rgba(0,0,0,.35)';
  if (selected) g.lineWidth = Math.max(2, r * 0.22);
  g.stroke();
  if (text) {
    const lum = 0.299 * R + 0.587 * G + 0.114 * B;
    g.fillStyle = lum > 150 ? '#111' : '#fff';
    g.font = `800 ${Math.round(r * (text.length > 2 ? 0.75 : 0.95))}px Inter, system-ui, sans-serif`;
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.fillText(text, x, y + r * 0.05);
  }
}

/**
 * Draw the board at time t.
 * @param state persistent object for smoothing between frames ({pos: Map, t})
 * @param info {score:[a,b], clock, approx, banner}
 */
export function drawBoard(g, S, snap, t, w, h, state, info = {}) {
  const T = boardTransform(w, h);
  g.drawImage(grass(w, h, T), 0, 0);
  drawLines(g, T);
  if (!S.stats) return T;

  // Smooth chip motion; jump straight to new positions after a seek.
  const jump = state.t == null || Math.abs(t - state.t) > 0.5;
  state.t = t;
  state.pos ||= new Map();
  const seen = new Set();
  const r = Math.max(6, T.s * 1.25);
  const clampM = (mx, my) => [Math.max(-MARGIN + 1, Math.min(PITCH.length + MARGIN - 1, mx)), Math.max(-MARGIN + 1, Math.min(PITCH.width + MARGIN - 1, my))];

  const chips = [];
  for (const p of snap.players) {
    if (p.mx == null) continue;
    const target = clampM(p.mx, p.my);
    const prev = state.pos.get(p.id);
    const cur = jump || !prev ? target : [prev[0] + (target[0] - prev[0]) * 0.35, prev[1] + (target[1] - prev[1]) * 0.35];
    state.pos.set(p.id, cur);
    seen.add(p.id);
    chips.push({ p, cur });
  }
  for (const id of state.pos.keys()) if (!seen.has(id)) state.pos.delete(id);
  // Draw far-side first so overlapping chips stack naturally; selected on top.
  chips.sort((a, b) => (a.p.id === S.selected) - (b.p.id === S.selected) || a.cur[1] - b.cur[1]);
  for (const { p, cur } of chips) {
    const [x, y] = T.to(...cur);
    const name = S.project.players[p.id]?.name;
    const text = name && /^\d{1,2}$/.test(name) ? name : name ? name.slice(0, 2).toUpperCase() : String(p.id);
    chip(g, x, y, p.id === S.selected ? r * 1.2 : r, teamColor(S, p.team), text, p.id === S.selected);
  }

  const ball = snap.ball?.mx != null ? sampleAt(S.stats.series.ball, t, 0.8, 0.6 / (S.project.sampleFps || 10)) : null;
  if (ball?.mx != null) {
    const [bx, by] = T.to(...clampM(ball.mx, ball.my));
    const br = Math.max(4, T.s * 0.7);
    g.fillStyle = 'rgba(0,0,0,.35)';
    g.beginPath(); g.arc(bx + br * 0.2, by + br * 0.3, br, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#fff';
    g.strokeStyle = '#111';
    g.lineWidth = Math.max(1, br * 0.25);
    g.beginPath(); g.arc(bx, by, br, 0, Math.PI * 2); g.fill(); g.stroke();
  }

  drawBoardHud(g, S, T, w, h, info);
  return T;
}

function drawBoardHud(g, S, T, w, h, info) {
  const fs = Math.max(11, Math.round(T.s * 2.2));
  g.font = `800 ${fs}px Inter, system-ui, sans-serif`;
  g.textBaseline = 'middle';
  g.textAlign = 'left';
  if (info.score) {
    const [n0, n1] = S.project.teams.map((t) => t.name);
    const txt = `${n0}  ${info.score[0]} – ${info.score[1]}  ${n1}`;
    const pad = fs * 0.5;
    const tw = g.measureText(txt).width;
    const clock = info.clock ? `  ${info.clock}` : '';
    const cw = clock ? g.measureText(clock).width : 0;
    g.fillStyle = 'rgba(6,10,16,.78)';
    g.fillRect(pad, pad, tw + cw + pad * 2, fs * 1.7);
    g.fillStyle = '#fff';
    g.fillText(txt, pad * 2, pad + fs * 0.85);
    if (clock) { g.fillStyle = '#2dd4bf'; g.fillText(clock, pad * 2 + tw, pad + fs * 0.85); }
  }
  if (info.banner) {
    const bs = fs * 2.2;
    g.font = `900 ${bs}px Inter, system-ui, sans-serif`;
    g.textAlign = 'center';
    g.fillStyle = 'rgba(6,10,16,.7)';
    const by = h * 0.16;
    g.fillRect(0, by - bs * 0.8, w, bs * 1.6);
    g.fillStyle = info.banner.color || '#ffd23f';
    g.fillText(info.banner.text, w / 2, by);
  }
  if (info.approx) {
    g.font = `600 ${Math.max(10, Math.round(fs * 0.75))}px Inter, system-ui, sans-serif`;
    g.textAlign = 'right';
    g.fillStyle = 'rgba(255,255,255,.8)';
    g.fillText('Approximate positions – calibrate the pitch for exact placement', w - fs * 0.6, h - fs * 0.7);
  }
}

/** Nearest player chip to a board click, or null. */
export function hitBoard(S, snap, T, x, y) {
  const [mx, my] = T.from(x, y);
  let best = null, bd = 3; // metres
  for (const p of snap.players) {
    if (p.mx == null) continue;
    const d = Math.hypot(p.mx - mx, p.my - my);
    if (d < bd) { bd = d; best = p; }
  }
  return best;
}
