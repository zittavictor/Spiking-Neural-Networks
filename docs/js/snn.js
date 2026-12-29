// The trained spiking network, in plain JavaScript.
//
// It works the way the neurons do: nothing is multiplied for a silent neuron.
// Each spike simply adds its connection weights to the neurons it reaches.

export const SIZE = 34, STEPS = 30, STEP_US = 10000;

export async function loadNetwork(base = "model/") {
  const [info, raw] = await Promise.all([
    fetch(base + "model.json").then((r) => ok(r).json()),
    fetch(base + "weights.bin").then((r) => ok(r).arrayBuffer()),
  ]);
  return makeNetwork(info, raw);
}

export function ok(response) {
  if (!response.ok) throw new Error(`Could not load ${response.url}`);
  return response;
}

export function makeNetwork(info, raw) {
  const all = new Float32Array(raw), w = {};
  let at = 0;
  for (const { name, shape } of info.tensors) {
    const n = shape.reduce((a, b) => a * b, 1);
    w[name] = all.subarray(at, (at += n));
  }
  const { maps1, maps2, hidden } = info.config;
  return {
    info,
    layers: [
      { kind: "conv", w: w["conv1.weight"], leak: info.leaks[0], maps: maps1, side: 15, fromMaps: 2, fromSide: SIZE },
      { kind: "conv", w: w["conv2.weight"], leak: info.leaks[1], maps: maps2, side: 6, fromMaps: maps1, fromSide: 15 },
      { kind: "full", w: w["fc1.weight"], leak: info.leaks[2], n: hidden, from: maps2 * 36 },
      { kind: "full", w: w["fc2.weight"], leak: info.leaks[3], n: 10, from: hidden },
    ].map((l) => ({ ...l, n: l.n ?? l.maps * l.side * l.side })),
  };
}

// Events of an N-MNIST .bin file: 5 bytes each (x, y, 1 bit polarity, 23 bits time).
export function parseEvents(buffer) {
  const b = new Uint8Array(buffer), events = [];
  for (let i = 0; i + 4 < b.length; i += 5) {
    events.push({ x: b[i], y: b[i + 1], p: b[i + 2] >> 7, t: ((b[i + 2] & 127) << 16) | (b[i + 3] << 8) | b[i + 4] });
  }
  return events;
}

// Which input pixels spike in each step. Index = polarity * 34 * 34 + y * 34 + x.
export function toSpikes(events) {
  const steps = Array.from({ length: STEPS }, () => new Set());
  for (const { x, y, p, t } of events) {
    const k = Math.floor(t / STEP_US);
    if (k < STEPS && x < SIZE && y < SIZE) steps[k].add((p * SIZE + y) * SIZE + x);
  }
  return steps.map((s) => Uint16Array.from(s).sort());
}

function push(layer, spikes, current) {
  const { w } = layer;
  if (layer.kind === "full") {
    for (const j of spikes) for (let i = 0; i < layer.n; i++) current[i] += w[i * layer.from + j];
    return;
  }
  const { maps, side, fromMaps, fromSide } = layer, area = fromSide * fromSide;
  for (const j of spikes) {
    const c = Math.floor(j / area), y = Math.floor((j % area) / fromSide), x = j % fromSide;
    // A 5 x 5 window that moves 2 pixels at a time covers this spike up to 9 times.
    for (let oy = Math.max(0, Math.ceil((y - 4) / 2)); oy <= Math.min(side - 1, y >> 1); oy++) {
      for (let ox = Math.max(0, Math.ceil((x - 4) / 2)); ox <= Math.min(side - 1, x >> 1); ox++) {
        const k = c * 25 + (y - 2 * oy) * 5 + (x - 2 * ox);
        for (let m = 0; m < maps; m++) current[(m * side + oy) * side + ox] += w[m * fromMaps * 25 + k];
      }
    }
  }
}

// Runs a whole recording. spikes[layer][step] lists the neurons that fired.
export function run(network, input) {
  const spikes = [input, ...network.layers.map(() => [])];
  const volts = network.layers.map((l) => new Float32Array(l.n));
  for (let k = 0; k < STEPS; k++) {
    network.layers.forEach((layer, l) => {
      const v = volts[l], current = new Float32Array(layer.n), fired = [];
      push(layer, spikes[l][k], current);
      for (let i = 0; i < v.length; i++) {
        v[i] = layer.leak * v[i] + current[i];
        if (v[i] >= 1) { v[i] -= 1; fired.push(i); }
      }
      spikes[l + 1].push(Uint16Array.from(fired));
    });
  }
  const counts = new Array(10).fill(0);
  for (const step of spikes[4]) for (const d of step) counts[d]++;
  const score = counts.map((c, d) => c + 0.01 * Math.tanh(volts[3][d]));
  const digit = score.indexOf(Math.max(...score));
  return { spikes, counts, digit, silent: !counts[digit] };
}
