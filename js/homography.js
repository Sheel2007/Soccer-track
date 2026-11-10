// Planar homography (image pixels <-> pitch metres) from 4 point pairs.

export function solveHomography(src, dst) {
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i];
    const [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }
  const h = gauss(A, b);
  return h ? [...h, 1] : null;
}

function gauss(A, b) {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}

export function applyH(H, [x, y]) {
  const w = H[6] * x + H[7] * y + H[8];
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
}

export function invertH(H) {
  const [a, b, c, d, e, f, g, h, i] = H;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return null;
  const inv = [
    A, -(b * i - c * h), b * f - c * e,
    B, a * i - c * g, -(a * f - c * d),
    C, -(a * h - b * g), a * e - b * d,
  ].map((v) => v / det);
  return inv.map((v) => v / inv[8]);
}

export const PITCH = { length: 105, width: 68 };

/** Calibration presets: four pitch points (metres) in click order TL, TR, BR, BL as seen on screen. */
export const CAL_PRESETS = {
  full: { name: 'Full pitch corners', pts: () => [[0, 0], [105, 0], [105, 68], [0, 68]] },
  leftBox: { name: 'Left penalty box', pts: () => [[0, 13.84], [16.5, 13.84], [16.5, 54.16], [0, 54.16]] },
  rightBox: { name: 'Right penalty box', pts: () => [[88.5, 13.84], [105, 13.84], [105, 54.16], [88.5, 54.16]] },
  leftHalf: { name: 'Left half (corners + halfway)', pts: () => [[0, 0], [52.5, 0], [52.5, 68], [0, 68]] },
  rightHalf: { name: 'Right half (halfway + corners)', pts: () => [[52.5, 0], [105, 0], [105, 68], [52.5, 68]] },
  custom: { name: 'Custom rectangle (W × H m)', pts: (w, h) => [[0, 0], [w, 0], [w, h], [0, h]] },
};
