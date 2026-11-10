// Drill definitions and the touch-detection state machine.
// Combines pose landmarks (feet/knees) with ball position + velocity.

export const DRILLS = {
  juggle: {
    name: 'Juggle', desc: 'Ball rebounds upward off foot, knee or thigh.',
    parts: ['lFoot', 'rFoot', 'lKnee', 'rKnee'], trigger: ['vyBounce'], refractory: 220,
  },
  toeTaps: {
    name: 'Toe taps', desc: 'Alternating sole touches on top of the ball.',
    parts: ['lFoot', 'rFoot'], trigger: ['enter'], refractory: 140, alternate: true,
  },
  backVee: {
    name: 'Back vee', desc: 'Sole pulls ball back, inside foot pushes it out.',
    parts: ['lFoot', 'rFoot'], trigger: ['enter', 'vxReverse'], refractory: 260,
  },
  ticToc: {
    name: 'Tic toc', desc: 'Inside-foot passes between both feet.',
    parts: ['lFoot', 'rFoot'], trigger: ['vxReverse'], refractory: 150,
  },
  soleRolls: {
    name: 'Sole rolls', desc: 'Sustained sole contact rolling across the body.',
    parts: ['lFoot', 'rFoot'], trigger: ['vxReverse', 'enter'], refractory: 220,
  },
  insideOutside: {
    name: 'Inside-outside', desc: 'Same foot alternates inside and outside surfaces.',
    parts: ['lFoot', 'rFoot'], trigger: ['vxReverse'], refractory: 160,
  },
  free: {
    name: 'Free touches', desc: 'Any contact or direction change near the body.',
    parts: ['lFoot', 'rFoot', 'lKnee', 'rKnee'], trigger: ['enter', 'vxReverse', 'vyBounce'], refractory: 200,
  },
};

const LM = { lHip: 23, rHip: 24, lKnee: 25, rKnee: 26, lAnkle: 27, rAnkle: 28, lHeel: 29, rHeel: 30, lToe: 31, rToe: 32 };

function bodyParts(lm, W, H) {
  const p = (i) => ({ x: lm[i].x * W, y: lm[i].y * H, v: lm[i].visibility ?? 1 });
  const avg = (...pts) => ({ x: pts.reduce((s, q) => s + q.x, 0) / pts.length, y: pts.reduce((s, q) => s + q.y, 0) / pts.length, v: Math.min(...pts.map((q) => q.v)) });
  const lFoot = avg(p(LM.lAnkle), p(LM.lHeel), p(LM.lToe), p(LM.lToe));
  const rFoot = avg(p(LM.rAnkle), p(LM.rHeel), p(LM.rToe), p(LM.rToe));
  // Thigh contact point sits slightly above the knee.
  const lKnee = avg(p(LM.lKnee), p(LM.lKnee), p(LM.lHip));
  const rKnee = avg(p(LM.rKnee), p(LM.rKnee), p(LM.rHip));
  const leg = (Math.hypot(lm[LM.lHip].x * W - lm[LM.lAnkle].x * W, lm[LM.lHip].y * H - lm[LM.lAnkle].y * H) +
    Math.hypot(lm[LM.rHip].x * W - lm[LM.rAnkle].x * W, lm[LM.rHip].y * H - lm[LM.rAnkle].y * H)) / 2;
  return { parts: { lFoot, rFoot, lKnee, rKnee }, scale: Math.max(leg, 20) };
}

export class TouchCounter {
  constructor(drillKey, sensitivity = 1) {
    this.setDrill(drillKey);
    this.sensitivity = sensitivity;
    this.reset();
  }

  setDrill(key) {
    this.drillKey = key;
    this.drill = DRILLS[key];
  }

  reset() {
    this.count = 0;
    this.events = []; // {t, part}
    this.byPart = { lFoot: 0, rFoot: 0, lKnee: 0, rKnee: 0 };
    this.ballHist = [];
    this.near = {};
    this.lastTouch = -1e9;
    this.lastPart = null;
    this.streak = 0;
    this.bestStreak = 0;
    this.lastBallSeen = -1e9;
    this.lastScale = 150;
  }

  /**
   * @param t ms timestamp (monotonic within a session)
   * @param landmarks pose landmarks (normalized) or null
   * @param ball {x,y,w,h} in px or null
   * Returns debug info for overlay.
   */
  step(t, landmarks, ball, W, H) {
    const info = { touched: false, nearPart: null, parts: null, ballLost: false };
    let parts = null, scale = this.lastScale;
    if (landmarks) {
      const bp = bodyParts(landmarks, W, H);
      parts = bp.parts;
      scale = this.lastScale = bp.scale;
      info.parts = parts;
    }

    if (ball) {
      this.lastBallSeen = t;
      this.ballHist.push({ t, x: ball.x, y: ball.y, r: Math.max(ball.w, ball.h) / 2 });
      if (this.ballHist.length > 8) this.ballHist.shift();
    } else if (t - this.lastBallSeen > 1200) {
      info.ballLost = true;
      if (this.drillKey === 'juggle' && this.streak > 0) this.endStreak();
    }
    if (!parts || !ball || this.ballHist.length < 3) return info;

    // Juggle drop: ball below both feet.
    if (this.drillKey === 'juggle' && ball.y > Math.max(parts.lFoot.y, parts.rFoot.y) + scale * 0.15 && this.streak > 0) this.endStreak();

    const thr = 0.22 * this.sensitivity;
    const r = this.ballHist.at(-1).r;
    let nearest = null, nearestD = Infinity;
    for (const k of this.drill.parts) {
      const p = parts[k];
      if (p.v < 0.3) continue;
      const d = (Math.hypot(p.x - ball.x, p.y - ball.y) - r) / scale;
      if (d < nearestD) { nearestD = d; nearest = k; }
    }
    info.nearPart = nearestD < thr ? nearest : null;

    // Velocities (px/ms) from smoothed history.
    const h = this.ballHist;
    const v = (a, b) => ({ vx: (b.x - a.x) / (b.t - a.t || 1), vy: (b.y - a.y) / (b.t - a.t || 1) });
    const vPrev = v(h.at(-3), h.at(-2));
    const vNow = v(h.at(-2), h.at(-1));
    const minV = 0.00025 * scale; // scale-relative noise floor (px/ms)

    let fired = false;
    for (const trig of this.drill.trigger) {
      if (trig === 'enter' && nearest && nearestD < thr && !this.near[nearest]) fired = true;
      if (trig === 'vyBounce' && nearestD < thr * 1.8 && vPrev.vy > minV && vNow.vy < -minV) fired = true;
      if (trig === 'vxReverse' && nearestD < thr * 1.4 && Math.sign(vPrev.vx) !== Math.sign(vNow.vx) &&
        Math.abs(vPrev.vx) > minV && Math.abs(vNow.vx) > minV) fired = true;
    }
    for (const k of this.drill.parts) {
      const p = parts[k];
      const d = (Math.hypot(p.x - ball.x, p.y - ball.y) - r) / scale;
      // Hysteresis so contact must break before a new "enter".
      this.near[k] = this.near[k] ? d < thr * 1.4 : d < thr;
    }
    if (fired && this.drill.alternate && nearest === this.lastPart && t - this.lastTouch < 600) fired = false;
    if (fired && t - this.lastTouch > this.drill.refractory) {
      this.registerTouch(t, nearest);
      info.touched = true;
    }
    return info;
  }

  registerTouch(t, part) {
    this.count++;
    this.lastTouch = t;
    this.lastPart = part;
    this.events.push({ t, part });
    if (part) this.byPart[part]++;
    this.streak++;
    this.bestStreak = Math.max(this.bestStreak, this.streak);
  }

  endStreak() {
    this.streak = 0;
  }

  manual(delta, t) {
    if (delta > 0) this.registerTouch(t, null);
    else if (this.count > 0) {
      this.count--;
      const e = this.events.pop();
      if (e?.part) this.byPart[e.part]--;
      this.streak = Math.max(0, this.streak - 1);
    }
  }

  pace(t, windowMs = 30000) {
    const n = this.events.filter((e) => t - e.t <= windowMs).length;
    return (n * 60000) / windowMs;
  }
}
