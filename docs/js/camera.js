// A simulated event camera for drawn digits. The same code as snn/camera.py.
import { SIZE } from "./snn.js";

const SUBSTEPS = 100, STEP = 3000, THRESHOLD = 0.37, CORNERS = [0, 0.31, 0.68, 1.06], FLOOR = 0.12;
const PATH = [[-3.2, -2.75], [-1.4, 3.45], [2.7, -2.5], [-3.2, -2.75]];

function offset(progress) {
  const side = progress < CORNERS[1] ? 0 : progress < CORNERS[2] ? 1 : 2;
  const f = (1 - Math.cos((Math.PI * (progress - CORNERS[side])) / (CORNERS[side + 1] - CORNERS[side]))) / 2;
  const [a, b] = [PATH[side], PATH[side + 1]];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
}

function shifted(image, [dx, dy]) {
  const x = 3 + dx, y = 3 + dy, ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy;
  const out = new Float32Array(SIZE * SIZE);
  for (let r = 0; r < 28; r++) for (let c = 0; c < 28; c++) {
    const v = image[r * 28 + c];
    if (!v) continue;
    for (const [oy, wy] of [[0, 1 - fy], [1, fy]]) for (const [ox, wx] of [[0, 1 - fx], [1, fx]]) {
      const Y = iy + oy + r, X = ix + ox + c;
      if (X >= 0 && Y >= 0 && X < SIZE && Y < SIZE) out[Y * SIZE + X] += wy * wx * v;
    }
  }
  return out;
}

export function record(image) {
  const events = [], ref = shifted(image, offset(0)).map((v) => Math.log(FLOOR + v));
  for (let k = 1; k <= SUBSTEPS; k++) {
    const now = shifted(image, offset(k / SUBSTEPS));
    for (let i = 0; i < now.length; i++) {
      const jumps = Math.trunc((Math.log(FLOOR + now[i]) - ref[i]) / THRESHOLD * 1.001);
      if (!jumps) continue;
      events.push({ x: i % SIZE, y: Math.floor(i / SIZE), p: jumps > 0 ? 0 : 1, t: (k - 1) * STEP });
      ref[i] += jumps * THRESHOLD;
    }
  }
  return events;
}

// Fit a drawing into 28 x 28 the way MNIST was made: 20 pixels tall or wide,
// centred on its centre of mass. Returns null for an empty drawing.
export function toMnist(canvas) {
  const n = canvas.width, px = canvas.getContext("2d").getImageData(0, 0, n, n).data;
  let x0 = n, x1 = -1, y0 = n, y1 = -1;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (px[(y * n + x) * 4 + 3] > 40) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  if (x1 - x0 < n / 30 && y1 - y0 < n / 30) return null;
  const scale = 20 / Math.max(x1 - x0 + 1, y1 - y0 + 1), out = new Float32Array(784);
  const place = (cx, cy) => {
    // Average the ink under each small pixel.
    out.fill(0);
    const S = 5;
    for (let r = 0; r < 28; r++) for (let c = 0; c < 28; c++) {
      let sum = 0;
      for (let a = 0; a < S; a++) for (let b = 0; b < S; b++) {
        const X = Math.round(cx + (c + (b + 0.5) / S - 14) / scale), Y = Math.round(cy + (r + (a + 0.5) / S - 14) / scale);
        if (X >= 0 && Y >= 0 && X < n && Y < n) sum += px[(Y * n + X) * 4 + 3];
      }
      out[r * 28 + c] = sum / (255 * S * S);
    }
  };
  const cx = (x0 + x1 + 1) / 2, cy = (y0 + y1 + 1) / 2;
  place(cx, cy);
  let m = 0, mx = 0, my = 0;
  out.forEach((v, i) => { m += v; mx += v * ((i % 28) + 0.5); my += v * (Math.floor(i / 28) + 0.5); });
  place(cx + (mx / m - 14) / scale, cy + (my / m - 14) / scale);
  return out;
}
