import { getDetector, getPose, detectBall, POSE_EDGES } from './vision.js?v=15';
import { DRILLS, TouchCounter } from './drills.js?v=15';
import { saveSession } from './history.js?v=15';
import { setStatus, fmtTime, ensureDuration, fitCanvas } from './util.js?v=15';

const $ = (id) => document.getElementById(id);

export function initDrillMode() {
  const canvas = $('drillCanvas');
  const refit = fitCanvas(canvas, $('drillStage'));
  const ctx = canvas.getContext('2d');
  const video = document.createElement('video');
  video.playsInline = true;
  video.muted = true;

  const sel = $('drillSelect');
  for (const [k, d] of Object.entries(DRILLS)) sel.add(new Option(d.name, k));
  sel.value = 'juggle';
  $('drillDesc').textContent = DRILLS.juggle.desc;

  const counter = new TouchCounter('juggle', 1);
  let models = null, modelKind = null;
  let running = false, source = null; // 'cam' | 'file'
  let startT = 0, elapsedBefore = 0, lastBall = null, lastSeenBall = 0;
  let stream = null;

  async function loadModels() {
    const kind = $('drillModel').value;
    if (models && modelKind === kind) return models;
    setStatus('Loading pose + ball models…');
    const [pose, det] = await Promise.all([
      getPose({ model: kind === 'fast' ? 'poseLite' : 'poseFull' }),
      getDetector({ model: kind === 'fast' ? 'detLite0' : 'detLite2', categories: ['sports ball'], maxResults: 3, threshold: 0.2 }),
    ]);
    models = { pose, det };
    modelKind = kind;
    setStatus('Models ready · running locally');
    return models;
  }

  sel.onchange = () => {
    counter.setDrill(sel.value);
    $('drillDesc').textContent = DRILLS[sel.value].desc;
  };
  $('drillSens').oninput = (e) => {
    counter.sensitivity = +e.target.value;
    $('sensVal').textContent = (+e.target.value).toFixed(1);
  };
  $('drillModel').onchange = () => { models = null; };

  $('drillCamBtn').onclick = async () => {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'environment' }, audio: false });
    } catch (e) {
      alert('Camera unavailable: ' + e.message);
      return;
    }
    video.srcObject = stream;
    await video.play();
    source = 'cam';
    $('drillMirror').checked = true;
    ready();
  };

  $('drillFile').onchange = async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    stopStream();
    video.srcObject = null;
    video.src = URL.createObjectURL(f);
    video.loop = false;
    await new Promise((r) => (video.onloadeddata = r));
    await ensureDuration(video);
    source = 'file';
    $('drillMirror').checked = false;
    ready();
  };

  function stopStream() {
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
  }

  async function ready() {
    $('drillEmpty').classList.add('hidden');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    refit();
    resetAll();
    await loadModels();
    requestAnimationFrame(loop);
  }

  function resetAll() {
    counter.reset();
    elapsedBefore = 0;
    startT = performance.now();
    lastBall = null;
    updateUI(0);
  }

  $('drillPlay').onclick = async () => {
    if (!source) return;
    running = !running;
    $('drillPlay').textContent = running ? 'Pause' : 'Start';
    if (running) {
      startT = performance.now();
      if (source === 'file') await video.play();
    } else {
      elapsedBefore += performance.now() - startT;
      if (source === 'file') video.pause();
    }
  };
  video.onended = () => {
    if (running) $('drillPlay').click();
  };
  $('drillReset').onclick = () => {
    resetAll();
    if (source === 'file') video.currentTime = 0;
  };
  $('drillPlus').onclick = () => { counter.manual(1, performance.now()); updateUI(elapsed()); };
  $('drillMinus').onclick = () => { counter.manual(-1, performance.now()); updateUI(elapsed()); };
  $('drillSave').onclick = () => {
    if (!counter.count) return alert('Nothing to save yet.');
    const dur = elapsed();
    saveSession({
      date: new Date().toISOString(),
      player: $('drillPlayer').value.trim() || 'Unnamed',
      drill: counter.drillKey,
      touches: counter.count,
      durationMs: dur,
      pace: dur > 0 ? (counter.count * 60000) / dur : 0,
      bestStreak: counter.bestStreak,
      byPart: { ...counter.byPart },
    });
    alert(`Saved ${counter.count} touches. See the Progress tab.`);
  };

  const elapsed = () => elapsedBefore + (running ? performance.now() - startT : 0);

  let lastFrameTime = -1;
  let lastResult = null;
  function loop() {
    if (!source) return;
    requestAnimationFrame(loop);
    if (video.readyState < 2) return;
    const fresh = source === 'cam' || video.currentTime !== lastFrameTime;
    lastFrameTime = video.currentTime;
    const W = video.videoWidth, H = video.videoHeight;
    if (canvas.width !== W) { canvas.width = W; canvas.height = H; }

    const mirror = $('drillMirror').checked;
    ctx.save();
    if (mirror) { ctx.translate(W, 0); ctx.scale(-1, 1); }
    ctx.drawImage(video, 0, 0, W, H);

    if (!models) { ctx.restore(); return; }
    let lm, ball, info;
    if (fresh) {
      const now = performance.now();
      lm = models.pose.detect(video).landmarks?.[0] || null;
      ball = detectBall(models.det, video, W, H, now - lastSeenBall < 1000 ? lastBall : null);
      if (ball) { lastBall = ball; lastSeenBall = now; }
      // Use video time for uploaded clips so counting is frame-accurate even if rendering stutters.
      const t = source === 'file' ? video.currentTime * 1000 : now;
      info = running ? counter.step(t, lm, ball, W, H) : { parts: null };
      lastResult = { lm, ball, info: { ...info, touched: false } };
    } else if (lastResult) {
      ({ lm, ball, info } = lastResult);
    } else { ctx.restore(); return; }

    if (lm && $('drillSkeleton').checked) drawSkeleton(ctx, lm, W, H, info);
    if (ball) {
      ctx.strokeStyle = info.nearPart ? '#ffd23f' : '#2dd4bf';
      ctx.lineWidth = Math.max(2, W / 400);
      ctx.beginPath();
      ctx.arc(ball.x, ball.y, Math.max(ball.w, ball.h) / 2 + 4, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();

    $('drillWarn').classList.toggle('hidden', !running || !info.ballLost);
    if (info.touched) {
      const f = $('drillFlash');
      f.classList.add('on');
      setTimeout(() => f.classList.remove('on'), 60);
    }
    updateUI(elapsed());
  }

  function updateUI(el) {
    $('drillCount').textContent = counter.count;
    $('drillPace').textContent = Math.round(counter.pace(source === 'file' ? video.currentTime * 1000 : performance.now()));
    $('drillTime').textContent = fmtTime(el / 1000);
    $('drillLeft').textContent = counter.byPart.lFoot;
    $('drillRight').textContent = counter.byPart.rFoot;
    $('drillThigh').textContent = counter.byPart.lKnee + counter.byPart.rKnee;
    $('drillStreak').textContent = counter.bestStreak;
    drawSpark();
  }

  function drawSpark() {
    const c = $('drillSpark');
    const w = (c.width = c.clientWidth * devicePixelRatio), h = (c.height = c.clientHeight * devicePixelRatio);
    const g = c.getContext('2d');
    g.clearRect(0, 0, w, h);
    const ev = counter.events;
    if (!ev.length) return;
    const t0 = ev[0].t, tN = Math.max(ev.at(-1).t, t0 + 5000);
    const nb = Math.min(60, Math.ceil((tN - t0) / 5000));
    const bins = new Array(nb).fill(0);
    for (const e of ev) bins[Math.min(nb - 1, Math.floor((e.t - t0) / 5000))]++;
    const max = Math.max(...bins, 1);
    const bw = w / nb;
    g.fillStyle = '#2dd4bf';
    bins.forEach((v, i) => {
      const bh = (v / max) * (h - 6);
      g.fillRect(i * bw + 1, h - bh, Math.max(1, bw - 2), bh);
    });
  }
}

function drawSkeleton(ctx, lm, W, H, info) {
  ctx.lineWidth = Math.max(2, W / 450);
  ctx.strokeStyle = 'rgba(255,255,255,.75)';
  for (const [a, b] of POSE_EDGES) {
    if ((lm[a].visibility ?? 1) < 0.3 || (lm[b].visibility ?? 1) < 0.3) continue;
    ctx.beginPath();
    ctx.moveTo(lm[a].x * W, lm[a].y * H);
    ctx.lineTo(lm[b].x * W, lm[b].y * H);
    ctx.stroke();
  }
  if (info.parts) {
    for (const [k, p] of Object.entries(info.parts)) {
      ctx.fillStyle = info.nearPart === k ? '#ffd23f' : 'rgba(45,212,191,.9)';
      ctx.beginPath();
      ctx.arc(p.x, p.y, Math.max(5, W / 160), 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
