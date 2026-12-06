import { DRILLS } from './drills.js?v=15';
import { storeGet, storeSet, fmtTime, hiDPI } from './util.js?v=15';

const KEY = 'pitchside.drillHistory';
const $ = (id) => document.getElementById(id);

export function saveSession(s) {
  const all = storeGet(KEY, []);
  all.push(s);
  if (!storeSet(KEY, all)) alert('Could not save (browser storage unavailable).');
}

export function initHistory() {
  $('histPlayer').onchange = render;
  $('histDrill').onchange = render;
  $('histClear').onclick = () => {
    if (confirm('Delete all saved drill sessions on this device? This cannot be undone.')) {
      storeSet(KEY, []);
      render();
    }
  };
  window.addEventListener('resize', () => document.getElementById('view-history').classList.contains('active') && render());
}

export function renderHistory() {
  const all = storeGet(KEY, []);
  const players = [...new Set(all.map((s) => s.player))];
  const ps = $('histPlayer'), ds = $('histDrill');
  const pv = ps.value, dv = ds.value;
  ps.innerHTML = '';
  ps.add(new Option('All players', ''));
  players.forEach((p) => ps.add(new Option(p, p)));
  ps.value = players.includes(pv) ? pv : '';
  ds.innerHTML = '';
  ds.add(new Option('All drills', ''));
  Object.entries(DRILLS).forEach(([k, d]) => ds.add(new Option(d.name, k)));
  ds.value = dv || '';
  render();
}

function render() {
  const all = storeGet(KEY, []);
  const p = $('histPlayer').value, d = $('histDrill').value;
  const rows = all.filter((s) => (!p || s.player === p) && (!d || s.drill === d));
  $('histBody').innerHTML = rows.slice().reverse().map((s) => `
    <tr><td>${new Date(s.date).toLocaleString()}</td><td>${esc(s.player)}</td><td>${DRILLS[s.drill]?.name || s.drill}</td>
    <td>${s.touches}</td><td>${fmtTime(s.durationMs / 1000)}</td><td>${s.pace.toFixed(0)}</td><td>${s.bestStreak}</td></tr>`).join('') ||
    '<tr><td colspan="7" class="hint">No sessions yet. Count a drill and press “Save session”.</td></tr>';

  // Daily totals chart.
  const byDay = new Map();
  for (const s of rows) {
    const day = s.date.slice(0, 10);
    byDay.set(day, (byDay.get(day) || 0) + s.touches);
  }
  const days = [...byDay.keys()].sort().slice(-30);
  const { w, h, ctx } = hiDPI($('histChart'));
  ctx.clearRect(0, 0, w, h);
  const pad = 36 * devicePixelRatio;
  ctx.font = `${11 * devicePixelRatio}px Inter, sans-serif`;
  ctx.fillStyle = '#8b98a9';
  if (!days.length) {
    ctx.fillText('Daily touch totals appear here.', pad, h / 2);
    return;
  }
  const max = Math.max(...days.map((k) => byDay.get(k)));
  const bw = (w - pad * 2) / days.length;
  ctx.strokeStyle = '#2a3442';
  for (let i = 0; i <= 4; i++) {
    const y = h - pad - ((h - pad * 2) * i) / 4;
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(w - pad, y); ctx.stroke();
    ctx.fillText(Math.round((max * i) / 4), 4, y + 4);
  }
  days.forEach((k, i) => {
    const v = byDay.get(k);
    const bh = (v / max) * (h - pad * 2);
    ctx.fillStyle = '#2dd4bf';
    ctx.fillRect(pad + i * bw + bw * 0.15, h - pad - bh, bw * 0.7, bh);
    ctx.fillStyle = '#8b98a9';
    if (days.length <= 15 || i % 3 === 0) ctx.fillText(k.slice(5), pad + i * bw + bw * 0.1, h - pad + 16 * devicePixelRatio);
  });
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
