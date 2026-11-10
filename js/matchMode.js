import { analyzeVideo, clusterTeams } from './analysis.js';
import { computeStats, playerRead } from './stats.js';
import { solveHomography, invertH, CAL_PRESETS, PITCH } from './homography.js';
import { renderFrame, snapshot, drawPitch, drawMiniPitch, label } from './render.js';
import { setStatus, fmtTime, fmtTimePrecise, download, hiDPI, rgba, ensureDuration } from './util.js';

const $ = (id) => document.getElementById(id);

export function initMatchMode() {
  const canvas = $('matchCanvas');
  const ctx = canvas.getContext('2d');
  const video = document.createElement('video');
  video.playsInline = true;
  video.preload = 'auto';

  const S = {
    video,
    project: null,
    stats: null,
    selected: null,
    spotlight: null,
    draft: null,
    liveFrame: null,
    calibClicks: null,
    tool: 'select',
    exporting: false,
  };
  window.__pitchside = S; // handy for debugging in the console
  const cam = {};
  let pendingProject = null;
  let analyzing = false, cancelAnalyze = false;
  let calibPreviewUntil = 0;
  let selectedMarker = null;

  const newProject = (name) => ({
    version: 1,
    videoName: name,
    W: video.videoWidth,
    H: video.videoHeight,
    duration: video.duration,
    sampleFps: 10,
    frames: [],
    players: {},
    calib: null,
    annotations: [],
    markers: [],
    teams: [{ name: $('teamName0').value, color: $('teamColor0').value }, { name: $('teamName1').value, color: $('teamColor1').value }],
    homeAttacksRight: $('homeAttacksRight').checked,
  });

  // ---------- loading ----------
  $('matchFile').onchange = async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    video.src = URL.createObjectURL(f);
    await new Promise((r, j) => { video.onloadeddata = r; video.onerror = () => j(new Error('Could not decode this video in your browser.')); }).catch((err) => alert(err.message));
    if (!video.videoWidth) return;
    await ensureDuration(video);
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    $('matchEmpty').classList.add('hidden');
    S.project = newProject(f.name);
    S.stats = null;
    S.selected = S.spotlight = null;
    if (pendingProject) {
      applyProject(pendingProject);
      pendingProject = null;
    }
    $('analyzeBtn').disabled = false;
    $('exportBtn').disabled = false;
    $('saveProject').disabled = false;
    $('analyzeInfo').textContent = `${video.videoWidth}×${video.videoHeight}, ${fmtTime(video.duration)}. ${S.stats ? 'Tracking loaded from project.' : 'Ready to analyse.'}`;
    refreshAll();
  };

  $('projectFile').onchange = async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    let p;
    try { p = JSON.parse(await f.text()); } catch { return alert('Not a valid project file.'); }
    if (S.project) applyProject(p);
    else {
      pendingProject = p;
      alert(`Project loaded. Now choose the video "${p.videoName}".`);
      $('matchFile').click();
    }
  };

  function applyProject(p) {
    const keepDims = { W: video.videoWidth, H: video.videoHeight, duration: video.duration };
    S.project = { ...p, ...keepDims };
    if (p.W && (p.W !== keepDims.W || p.H !== keepDims.H)) alert('Video size differs from the project. Overlays may not line up.');
    $('teamName0').value = p.teams[0].name; $('teamColor0').value = p.teams[0].color;
    $('teamName1').value = p.teams[1].name; $('teamColor1').value = p.teams[1].color;
    $('homeAttacksRight').checked = p.homeAttacksRight;
    recompute();
    $('analyzeInfo').textContent = `Loaded project: ${Object.keys(S.project.players).length} tracked IDs, ${S.project.annotations.length} drawings, ${S.project.markers.length} markers.`;
  }

  // ---------- analysis ----------
  $('analyzeBtn').onclick = async () => {
    if (analyzing) return;
    analyzing = true;
    cancelAnalyze = false;
    video.pause();
    const fps = +$('sampleFps').value;
    const model = $('matchModel').value;
    const prog = $('analyzeProgress');
    prog.classList.remove('hidden');
    $('analyzeBtn').disabled = true;
    setStatus('Loading detector…');
    try {
      const res = await analyzeVideo(video, {
        fps, model, tiled: true,
        isCancelled: () => cancelAnalyze,
        onProgress: (frac, eta, frame) => {
          prog.querySelector('i').style.width = `${(frac * 100).toFixed(1)}%`;
          prog.querySelector('span').textContent = `Tracking ${Math.round(frac * 100)}% · ~${fmtTime(eta)} left · ${frame.p.length} players`;
          S.liveFrame = frame;
          setStatus('Tracking players + ball locally…');
        },
      });
      S.liveFrame = null;
      S.project.frames = res.frames;
      S.project.players = res.players;
      S.project.sampleFps = fps;
      autoTeams();
      setStatus(`Tracked ${Object.keys(res.players).length} IDs over ${res.frames.length} frames`);
      $('analyzeInfo').textContent = `Tracked ${Object.keys(res.players).length} player IDs across ${res.frames.length} sampled frames. Use Select to fix teams or merge IDs.`;
    } catch (err) {
      console.error(err);
      alert('Analysis failed: ' + err.message);
      setStatus('Analysis failed');
    } finally {
      S.liveFrame = null;
      analyzing = false;
      prog.classList.add('hidden');
      $('analyzeBtn').disabled = false;
      video.currentTime = 0;
    }
  };
  $('analyzeCancel').onclick = () => (cancelAnalyze = true);

  function autoTeams() {
    const cols = clusterTeams(S.project.players);
    if (cols) {
      $('teamColor0').value = cols[0];
      $('teamColor1').value = cols[1];
      readTeams();
    }
    recompute();
  }
  $('reclusterBtn').onclick = () => S.project?.frames.length && autoTeams();

  function readTeams() {
    if (!S.project) return;
    S.project.teams = [0, 1].map((k) => ({ name: $('teamName' + k).value, color: $('teamColor' + k).value }));
    S.project.homeAttacksRight = $('homeAttacksRight').checked;
    $('pcTeam').options[0].text = S.project.teams[0].name;
    $('pcTeam').options[1].text = S.project.teams[1].name;
  }
  ['teamName0', 'teamName1', 'teamColor0', 'teamColor1', 'homeAttacksRight'].forEach((id) => ($(id).oninput = () => { readTeams(); renderTeamSummary(); }));

  function recompute() {
    if (!S.project?.frames.length) { S.stats = null; refreshAll(); return; }
    S.stats = computeStats(S.project);
    $('exportCsv').disabled = false;
    refreshAll();
  }

  function refreshAll() {
    readTeams();
    renderTeamSummary();
    renderPlayerCard();
    renderClips();
  }

  // ---------- calibration ----------
  const presetSel = $('calibPreset');
  for (const [k, p] of Object.entries(CAL_PRESETS)) presetSel.add(new Option(p.name, k));
  presetSel.onchange = () => $('calibCustom').classList.toggle('hidden', presetSel.value !== 'custom');
  $('calibBtn').onclick = () => S.project && $('calibDialog').showModal();
  $('calibDialog').querySelectorAll('[data-act]').forEach((btn) => (btn.onclick = () => {
    $('calibDialog').close();
    onCalibChoice(btn.dataset.act);
  }));
  function onCalibChoice(v) {
    if (v === 'clear') { S.project.calib = null; recompute(); return; }
    if (v !== 'ok') return;
    video.pause();
    S.calibClicks = [];
    S.calibPreset = presetSel.value;
    showCalibHelp();
  }
  function showCalibHelp() {
    const names = ['top-left', 'top-right', 'bottom-right', 'bottom-left'];
    const el = $('calibHelp');
    if (!S.calibClicks) return el.classList.add('hidden');
    el.classList.remove('hidden');
    el.textContent = `Click point ${S.calibClicks.length + 1} of 4: ${names[S.calibClicks.length]} of “${CAL_PRESETS[S.calibPreset].name}” · Esc to cancel`;
  }
  function finishCalib() {
    const pitchPts = CAL_PRESETS[S.calibPreset].pts(+$('calibW').value, +$('calibH').value);
    const imgPts = S.calibClicks;
    const H = solveHomography(imgPts, pitchPts);
    const Hinv = H && invertH(H);
    S.calibClicks = null;
    showCalibHelp();
    if (!H || !Hinv) return alert('Those points are degenerate (three in a line?). Try again.');
    S.project.calib = { H, Hinv, imgPts, pitchPts, preset: S.calibPreset };
    calibPreviewUntil = performance.now() + 5000;
    recompute();
  }

  // ---------- pointer / tools ----------
  document.querySelectorAll('#toolbar .tool').forEach((b) => (b.onclick = () => setTool(b.dataset.tool)));
  function setTool(t) {
    S.tool = t;
    document.querySelectorAll('#toolbar .tool').forEach((b) => b.classList.toggle('active', b.dataset.tool === t));
    canvas.style.cursor = t === 'select' ? 'pointer' : 'crosshair';
  }
  setTool('select');

  function toImage(e) {
    const r = canvas.getBoundingClientRect();
    const cx = ((e.clientX - r.left) / r.width) * canvas.width;
    const cy = ((e.clientY - r.top) / r.height) * canvas.height;
    const W = canvas.width, H = canvas.height, z = cam.z || 1;
    return [(cx - W / 2) / z + (cam.cx ?? W / 2), (cy - H / 2) / z + (cam.cy ?? H / 2)];
  }

  function hitPlayer(pt) {
    if (!S.stats) return null;
    const snap = snapshot(S, video.currentTime);
    let best = null, bd = Infinity;
    for (const p of snap.players) {
      const inside = Math.abs(pt[0] - p.x) < p.w * 0.7 && Math.abs(pt[1] - p.y) < p.h * 0.6;
      const d = Math.hypot(pt[0] - p.x, pt[1] - p.y);
      if (inside && d < bd) { bd = d; best = p; }
    }
    return best;
  }

  const newAnn = (type, extra) => {
    const dur = +$('toolDur').value;
    const t = video.currentTime;
    return { type, color: $('toolColor').value, t0: t, t1: dur === -1 ? -1 : t + dur, ...extra };
  };

  canvas.addEventListener('pointerdown', (e) => {
    if (!S.project || S.exporting) return;
    const pt = toImage(e);
    if (S.calibClicks) {
      S.calibClicks.push(pt);
      showCalibHelp();
      if (S.calibClicks.length === 4) finishCalib();
      return;
    }
    const tool = S.tool;
    if (tool === 'select') {
      const p = hitPlayer(pt);
      S.selected = p ? p.id : null;
      if (S.spotlight != null && S.selected !== S.spotlight) S.spotlight = null;
      if (p) showPanelTab('player');
      else renderPlayerCard();
      return;
    }
    if (tool === 'label') {
      const text = prompt('Label text');
      if (text) addAnn(newAnn('label', { p1: pt, text }));
      return;
    }
    if (tool === 'ring') {
      const p = hitPlayer(pt);
      if (p) addAnn(newAnn('ring', { trackId: p.id }));
      return;
    }
    canvas.setPointerCapture(e.pointerId);
    video.pause();
    S.draft = tool === 'free' ? newAnn('free', { pts: [pt] }) : newAnn(tool, { p1: pt, p2: pt });
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!S.draft) return;
    const pt = toImage(e);
    if (S.draft.type === 'free') S.draft.pts.push(pt);
    else S.draft.p2 = pt;
  });
  canvas.addEventListener('pointerup', () => {
    if (!S.draft) return;
    const d = S.draft;
    S.draft = null;
    const long = d.type === 'free' ? d.pts.length > 2 : Math.hypot(d.p2[0] - d.p1[0], d.p2[1] - d.p1[1]) > 8;
    if (long) addAnn(d);
  });

  function addAnn(a) {
    S.project.annotations.push(a);
    renderClips();
  }
  $('undoBtn').onclick = () => { S.project?.annotations.pop(); renderClips(); };

  // ---------- transport ----------
  $('matchPlay').onclick = () => {
    if (!S.project) return;
    video.paused ? video.play() : video.pause();
  };
  video.onplay = () => ($('matchPlay').textContent = 'Pause');
  video.onpause = () => ($('matchPlay').textContent = 'Play');
  const step = (d) => { video.pause(); video.currentTime = Math.max(0, Math.min(video.duration, video.currentTime + d)); };
  $('stepBack').onclick = () => step(-1 / 30);
  $('stepFwd').onclick = () => step(1 / 30);
  $('matchRate').onchange = (e) => (video.playbackRate = +e.target.value);
  $('matchScrub').oninput = (e) => { if (video.duration) video.currentTime = (e.target.value / 1000) * video.duration; };
  $('bookmarkBtn').onclick = addMarker;
  function addMarker() {
    if (!S.project) return;
    S.project.markers.push({ t: video.currentTime, note: '' });
    S.project.markers.sort((a, b) => a.t - b.t);
    renderClips();
    showPanelTab('clips');
  }

  document.addEventListener('keydown', (e) => {
    if (!$('view-match').classList.contains('active') || !S.project) return;
    if (e.target.matches('input, select, textarea')) return;
    if (e.key === 'Escape' && S.calibClicks) { S.calibClicks = null; showCalibHelp(); return; }
    if ((e.ctrlKey || e.metaKey) && e.key === 'z') { e.preventDefault(); $('undoBtn').click(); return; }
    const map = { s: 'select', a: 'arrow', l: 'line', c: 'cross', f: 'free', t: 'label', r: 'ring', z: 'zone' };
    if (map[e.key]) return setTool(map[e.key]);
    if (e.key === ' ') { e.preventDefault(); $('matchPlay').click(); }
    if (e.key === ',') step(-1 / 30);
    if (e.key === '.') step(1 / 30);
    if (e.key === 'm') addMarker();
  });

  // ---------- panel tabs ----------
  document.querySelectorAll('#matchTabs button').forEach((b) => (b.onclick = () => showPanelTab(b.dataset.ptab)));
  function showPanelTab(name) {
    document.querySelectorAll('#matchTabs button').forEach((b) => b.classList.toggle('active', b.dataset.ptab === name));
    document.querySelectorAll('#matchPanel .ptab').forEach((p) => p.classList.toggle('active', p.id === 'ptab-' + name));
    if (name === 'player') renderPlayerCard();
  }

  // ---------- team summary ----------
  function renderTeamSummary() {
    const el = $('teamSummary');
    if (!S.stats) { el.innerHTML = 'Run analysis to see possession, passes and distance.'; el.classList.add('hint'); return; }
    el.classList.remove('hint');
    const [a, b] = S.stats.team;
    const pct = (v) => (v == null ? '–' : `${Math.round(v * 100)}%`);
    const approx = S.stats.calibrated ? '' : '≈';
    const n0 = esc(S.project.teams[0].name), n1 = esc(S.project.teams[1].name);
    el.innerHTML = `<table>
      <tr><th></th><th style="color:${S.project.teams[0].color}">${n0}</th><th style="color:${S.project.teams[1].color}">${n1}</th></tr>
      <tr><td>Players tracked</td><td>${a.players}</td><td>${b.players}</td></tr>
      <tr><td>Possession</td><td>${pct(a.possession)}</td><td>${pct(b.possession)}</td></tr>
      <tr><td>Passes (completed)</td><td>${a.passes} (${a.completed})</td><td>${b.passes} (${b.completed})</td></tr>
      <tr><td>Distance</td><td>${approx}${(a.distance / 1000).toFixed(2)} km</td><td>${approx}${(b.distance / 1000).toFixed(2)} km</td></tr>
      <tr><td>Sprints</td><td>${a.sprints}</td><td>${b.sprints}</td></tr>
      <tr><td>Top speed</td><td>${(a.topSpeed * 3.6).toFixed(1)} km/h</td><td>${(b.topSpeed * 3.6).toFixed(1)} km/h</td></tr>
    </table>`;
  }

  // ---------- player card ----------
  function renderPlayerCard() {
    const id = S.selected;
    const r = id != null && S.stats?.players[id];
    $('playerCard').classList.toggle('hidden', !r);
    $('playerHint').classList.toggle('hidden', !!r);
    if (!r) return;
    const pl = S.project.players[id];
    const name = pl.name || `Player ${id}`;
    if (document.activeElement !== $('pcName')) $('pcName').value = pl.name || '';
    $('pcName').placeholder = `Player ${id}`;
    $('pcId').textContent = `Track #${id} · seen ${Math.round(r.present)} s`;
    $('pcTeam').value = pl.team;
    $('pcSpotlight').checked = S.spotlight === id;
    $('pcRating').textContent = r.rating.toFixed(1);
    const approx = S.stats.calibrated ? '' : '≈';
    $('pcStats').innerHTML = [
      [`${approx}${Math.round(r.distance)} m`, 'distance'],
      [`${approx}${(r.topSpeed * 3.6).toFixed(1)}`, 'top km/h'],
      [r.sprints, 'sprints'],
      [r.touches, 'touches'],
      [r.passAcc == null ? '–' : `${Math.round(r.passAcc * 100)}%`, `pass acc. (${r.passesCompleted}/${r.passes})`],
      [`${r.pressureSec.toFixed(1)} s`, 'pressing'],
      [r.received, 'received'],
      [r.interceptions, 'won ball'],
      [`${approx}${Math.round(r.highIntensity)} m`, 'high-int. dist'],
    ].map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join('');
    drawRadar($('pcRadar'), r.radar, S.project.teams[pl.team]?.color || '#c9d1d9');
    drawHeat($('pcHeat'), r.heat);
    $('pcRead').textContent = playerRead(r, name, S.stats);
  }
  $('pcName').oninput = (e) => { if (S.selected != null) S.project.players[S.selected].name = e.target.value.trim(); };
  $('pcName').onchange = renderPlayerCard;
  $('pcTeam').onchange = (e) => { S.project.players[S.selected].team = +e.target.value; recompute(); };
  $('pcSpotlight').onchange = (e) => { S.spotlight = e.target.checked ? S.selected : null; };
  $('pcMerge').onclick = () => {
    const other = prompt(`Merge which track ID into #${S.selected}? (Fixes a player whose ID changed mid-clip.)`);
    const o = parseInt(other, 10);
    if (!o || o === S.selected || !S.project.players[o]) return other && alert('Unknown ID.');
    mergeIds(S.selected, o);
  };
  function mergeIds(keep, drop) {
    for (const f of S.project.frames) {
      const hasKeep = f.p.some((p) => p[0] === keep);
      f.p = f.p.filter((p) => !(p[0] === drop && hasKeep));
      f.p.forEach((p) => { if (p[0] === drop) p[0] = keep; });
    }
    S.project.players[keep].n += S.project.players[drop].n;
    delete S.project.players[drop];
    S.project.annotations.forEach((a) => { if (a.trackId === drop) a.trackId = keep; });
    recompute();
  }

  function drawRadar(c, radar, color) {
    const { w, h, ctx: g } = hiDPI(c);
    if (!w || !h) return;
    g.clearRect(0, 0, w, h);
    const keys = Object.keys(radar);
    const cx = w / 2, cy = h / 2, R = Math.min(w, h) * 0.33;
    const ang = (i) => -Math.PI / 2 + (i / keys.length) * Math.PI * 2;
    g.strokeStyle = '#2a3442';
    for (let ring = 1; ring <= 4; ring++) {
      g.beginPath();
      keys.forEach((_, i) => { const x = cx + Math.cos(ang(i)) * R * ring / 4, y = cy + Math.sin(ang(i)) * R * ring / 4; i ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.closePath(); g.stroke();
    }
    g.fillStyle = rgba(color, 0.35); g.strokeStyle = color; g.lineWidth = 2 * devicePixelRatio;
    g.beginPath();
    keys.forEach((k, i) => { const v = radar[k] / 100; const x = cx + Math.cos(ang(i)) * R * v, y = cy + Math.sin(ang(i)) * R * v; i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.closePath(); g.fill(); g.stroke();
    g.fillStyle = '#e6edf3';
    g.font = `600 ${11 * devicePixelRatio}px Inter, sans-serif`;
    g.textAlign = 'center';
    keys.forEach((k, i) => {
      const x = cx + Math.cos(ang(i)) * (R + 26 * devicePixelRatio), y = cy + Math.sin(ang(i)) * (R + 20 * devicePixelRatio);
      g.fillText(k, x, y);
      g.fillStyle = '#8b98a9';
      g.fillText(radar[k], x, y + 13 * devicePixelRatio);
      g.fillStyle = '#e6edf3';
    });
  }

  function drawHeat(c, pts) {
    const { w, h, ctx: g } = hiDPI(c);
    if (!w || !h) return;
    drawPitch(g, 0, 0, w, h);
    const sx = w / PITCH.length, sy = h / PITCH.width;
    const off = document.createElement('canvas');
    off.width = w; off.height = h;
    const o = off.getContext('2d');
    const rad = w / 14;
    for (const [mx, my] of pts) {
      const x = mx * sx, y = my * sy;
      const grd = o.createRadialGradient(x, y, 0, x, y, rad);
      grd.addColorStop(0, 'rgba(0,0,0,.08)');
      grd.addColorStop(1, 'rgba(0,0,0,0)');
      o.fillStyle = grd;
      o.fillRect(x - rad, y - rad, rad * 2, rad * 2);
    }
    const img = o.getImageData(0, 0, w, h);
    let max = 1;
    for (let i = 3; i < img.data.length; i += 4) max = Math.max(max, img.data[i]);
    for (let i = 0; i < img.data.length; i += 4) {
      const v = img.data[i + 3] / max;
      if (v < 0.05) { img.data[i + 3] = 0; continue; }
      img.data[i] = 255; img.data[i + 1] = Math.round(255 * (1 - v)); img.data[i + 2] = Math.round(60 * (1 - v));
      img.data[i + 3] = Math.round(70 + 170 * v);
    }
    o.putImageData(img, 0, 0);
    g.drawImage(off, 0, 0);
  }

  // ---------- clips / annotations list ----------
  function renderClips() {
    if (!S.project) return;
    const list = $('clipList');
    list.innerHTML = '';
    S.project.markers.forEach((m, i) => {
      const li = document.createElement('li');
      li.innerHTML = `<span class="t">${fmtTimePrecise(m.t)}</span><input placeholder="Note…" /><button title="Delete">✕</button>`;
      const inp = li.querySelector('input');
      inp.value = m.note;
      inp.oninput = () => (m.note = inp.value);
      inp.onclick = (e) => e.stopPropagation();
      li.querySelector('button').onclick = (e) => { e.stopPropagation(); S.project.markers.splice(i, 1); renderClips(); };
      li.onclick = () => { video.currentTime = m.t; selectedMarker = m; renderClips(); };
      if (m === selectedMarker) li.style.outline = '1px solid var(--accent2)';
      list.appendChild(li);
    });
    if (!S.project.markers.length) list.innerHTML = '<li class="hint">No markers yet.</li>';
    const marks = $('clipMarks');
    marks.innerHTML = '';
    if (video.duration) S.project.markers.forEach((m) => { const i = document.createElement('i'); i.style.left = `${(m.t / video.duration) * 100}%`; marks.appendChild(i); });

    const al = $('annList');
    al.innerHTML = '';
    S.project.annotations.forEach((a, i) => {
      const li = document.createElement('li');
      li.innerHTML = `<span class="t" style="color:${a.color}">●</span><span style="flex:1">${a.type}${a.text ? ` “${esc(a.text)}”` : ''} · ${fmtTimePrecise(a.t0)}${a.t1 === -1 ? ' (whole clip)' : ''}</span><button title="Delete">✕</button>`;
      li.querySelector('button').onclick = (e) => { e.stopPropagation(); S.project.annotations.splice(i, 1); renderClips(); };
      li.onclick = () => (video.currentTime = a.t0 + 0.05);
      al.appendChild(li);
    });
    if (!S.project.annotations.length) al.innerHTML = '<li class="hint">Nothing drawn yet.</li>';
  }

  // ---------- render loop ----------
  function overlayOpts() {
    return {
      boxes: $('ovBoxes').checked, ball: $('ovBall').checked, shape: $('ovShape').checked,
      offside: $('ovOffside').checked, pass: $('ovPass').checked, mini: $('ovMini').checked,
      calibPreview: performance.now() < calibPreviewUntil || !!S.calibClicks,
    };
  }

  let lastSideMini = 0;
  function loop() {
    requestAnimationFrame(loop);
    if (!S.project || S.exporting || !$('view-match').classList.contains('active')) return;
    if (video.readyState < 2) return;
    const snap = renderFrame(ctx, S, video.currentTime, overlayOpts(), cam);
    if (!analyzing) {
      $('matchTime').textContent = `${fmtTimePrecise(video.currentTime)} / ${fmtTime(video.duration)}`;
      if (document.activeElement !== $('matchScrub')) $('matchScrub').value = Math.round((video.currentTime / video.duration) * 1000) || 0;
    }
    const now = performance.now();
    if (now - lastSideMini > 100) {
      lastSideMini = now;
      const c = $('miniPitch');
      if (c.offsetParent) {
        const { w, h, ctx: g } = hiDPI(c);
        if (S.stats) {
          drawMiniPitch(g, S, snap, 0, 0, w, h, video.currentTime);
        } else drawPitch(g, 0, 0, w, h);
      }
    }
  }
  requestAnimationFrame(loop);

  // ---------- export ----------
  $('exportBtn').onclick = exportVideo;
  async function exportVideo() {
    if (!S.project || S.exporting) return;
    const { W, H } = S.project;
    const aspect = $('exportAspect').value;
    let ew = W, eh = H;
    if (aspect === '9:16') { eh = H; ew = Math.round((H * 9) / 16 / 2) * 2; }
    if (aspect === '1:1') { ew = eh = Math.min(W, H); }
    let t0 = 0, t1 = video.duration;
    if ($('exportRange').value === 'marker') {
      if (!selectedMarker) return alert('Click a marker in the Clips tab first.');
      t0 = Math.max(0, selectedMarker.t - 5);
      t1 = Math.min(video.duration, selectedMarker.t + 5);
    }
    const mime = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find((m) => window.MediaRecorder?.isTypeSupported(m));
    if (!mime) return alert('Video recording is not supported in this browser.');

    const rc = document.createElement('canvas');
    rc.width = W; rc.height = H;
    const rctx = rc.getContext('2d');
    const ec = document.createElement('canvas');
    ec.width = ew; ec.height = eh;
    const ectx = ec.getContext('2d');
    const stream = ec.captureStream(30);
    try {
      const vs = video.captureStream ? video.captureStream() : video.mozCaptureStream?.();
      vs?.getAudioTracks().forEach((t) => stream.addTrack(t));
    } catch { /* audio is optional */ }
    const rec = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: 8e6 });
    const chunks = [];
    rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    const done = new Promise((r) => (rec.onstop = r));

    S.exporting = true;
    $('exportBtn').disabled = true;
    video.pause();
    video.playbackRate = 1;
    video.currentTime = t0;
    await new Promise((r) => (video.onseeked = () => { video.onseeked = null; r(); }));
    const ecam = {};
    let fx = W / 2, fy = H / 2;
    const opts = overlayOpts();
    opts.calibPreview = false;
    rec.start(250);
    await video.play();
    await new Promise((resolve) => {
      const frame = () => {
        const t = video.currentTime;
        const snap = renderFrame(rctx, S, t, opts, ecam);
        // Crop window follows spotlight → selected player → ball.
        const focusId = S.spotlight ?? S.selected;
        const fp = snap.players.find((p) => p.id === focusId) || (snap.ball && { x: snap.ball.x, y: snap.ball.y });
        if (fp) { fx += (fp.x - fx) * 0.08; fy += (fp.y - fy) * 0.08; }
        const sx = Math.max(0, Math.min(W - ew, fx - ew / 2));
        const sy = Math.max(0, Math.min(H - eh, fy - eh / 2));
        ectx.drawImage(rc, sx, sy, ew, eh, 0, 0, ew, eh);
        label(ectx, 'Pitchside Lab', ew - 10 - ew * 0.12, eh * 0.05, Math.max(12, ew / 60), '#04211d', 'rgba(45,212,191,.85)');
        $('exportInfo').textContent = `Rendering ${fmtTime(t - t0)} / ${fmtTime(t1 - t0)}…`;
        if (t >= t1 - 0.03 || video.ended) return resolve();
        requestAnimationFrame(frame);
      };
      frame();
    });
    video.pause();
    rec.stop();
    await done;
    S.exporting = false;
    $('exportBtn').disabled = false;
    const ext = mime.startsWith('video/mp4') ? 'mp4' : 'webm';
    download(`${S.project.videoName.replace(/\.[^.]+$/, '')}-analysis.${ext}`, new Blob(chunks, { type: mime.split(';')[0] }));
    $('exportInfo').textContent = `Exported ${ext.toUpperCase()} (${ew}×${eh}).`;
  }

  $('saveProject').onclick = () => {
    if (!S.project) return;
    download(`${S.project.videoName.replace(/\.[^.]+$/, '')}.pitchside.json`, JSON.stringify(S.project));
  };
  $('exportCsv').onclick = () => {
    if (!S.stats) return;
    const rows = [['id', 'name', 'team', 'seconds_tracked', 'distance_m', 'top_speed_kmh', 'sprints', 'touches', 'passes', 'passes_completed', 'pass_accuracy', 'received', 'won_ball', 'pressing_s', 'rating', 'calibrated']];
    for (const r of Object.values(S.stats.players)) {
      const pl = S.project.players[r.id];
      rows.push([r.id, pl.name || '', r.team === 2 ? 'other' : S.project.teams[r.team].name, r.present.toFixed(1), r.distance.toFixed(1), (r.topSpeed * 3.6).toFixed(1),
        r.sprints, r.touches, r.passes, r.passesCompleted, r.passAcc == null ? '' : r.passAcc.toFixed(2), r.received, r.interceptions, r.pressureSec.toFixed(1), r.rating, S.stats.calibrated]);
    }
    download(`${S.project.videoName.replace(/\.[^.]+$/, '')}-players.csv`, rows.map((r) => r.map(csvCell).join(',')).join('\n'), 'text/csv');
  };
}

const csvCell = (v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
