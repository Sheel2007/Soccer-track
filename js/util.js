export function setStatus(msg) {
  const el = document.getElementById('modelStatus');
  if (el) el.textContent = msg;
}

export function fmtTime(s) {
  if (!isFinite(s) || s < 0) s = 0;
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${String(sec).padStart(2, '0')}`;
}

export function fmtTimePrecise(s) {
  return `${fmtTime(s)}.${String(Math.floor((s % 1) * 10 + 1e-6) % 10)}`;
}

export function download(name, data, type = 'application/json') {
  const blob = data instanceof Blob ? data : new Blob([data], { type });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

export function storeGet(key, fallback) {
  try {
    const v = localStorage.getItem(key);
    return v ? JSON.parse(v) : fallback;
  } catch {
    return fallback;
  }
}

export function storeSet(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}

export function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function rgba(hex, a) {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r},${g},${b},${a})`;
}

export function hiDPI(canvas) {
  const w = Math.round(canvas.clientWidth * devicePixelRatio);
  const h = Math.round(canvas.clientHeight * devicePixelRatio);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return { w, h, ctx: canvas.getContext('2d') };
}

/** WebM files from MediaRecorder often report duration = Infinity until the end has been seeked. */
export async function ensureDuration(video) {
  if (isFinite(video.duration)) return;
  await new Promise((resolve) => {
    const done = () => {
      if (!isFinite(video.duration)) return;
      video.removeEventListener('durationchange', done);
      resolve();
    };
    video.addEventListener('durationchange', done);
    video.currentTime = 1e7;
    setTimeout(resolve, 3000);
  });
  video.currentTime = 0;
  await new Promise((r) => (video.onseeked = () => { video.onseeked = null; r(); }));
}

/**
 * Keep a canvas as large as its container allows while preserving its aspect ratio.
 * The canvas keeps its pixel size (video resolution); only its displayed size changes,
 * so pointer maths based on getBoundingClientRect stays correct.
 */
export function fitCanvas(canvas, box) {
  const fit = () => {
    const W = canvas.width, H = canvas.height;
    const bw = box.clientWidth, bh = box.clientHeight;
    if (!W || !H || !bw || !bh) return;
    const s = Math.min(bw / W, bh / H);
    canvas.style.width = `${Math.floor(W * s)}px`;
    canvas.style.height = `${Math.floor(H * s)}px`;
  };
  new ResizeObserver(fit).observe(box);
  return fit;
}
