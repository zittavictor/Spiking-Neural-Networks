// The 3D view. Everything in it is a function of one number, `now` (the step the
// network has reached), so it can be played, paused and scrubbed freely.
import * as T from "../vendor/three.min.js";
import { SIZE, STEPS, STEP_US } from "./snn.js";

export const TRAVEL = 1.3;                     // steps a spike takes to cross to the next layer
export const END = STEPS + 4 * TRAVEL + 1.5;   // the last spike has arrived
const X = [-9, 0, 8, 15, 21.5];             // where each layer stands
const DEPTH = 0.62;                            // length of one step of events
const COLOR = { on: "#ff6f52", off: "#8fe8d2", rest: "#1c6467", hot: "#fff3ee", win: "#ff6f52" };

const layout = {
  input: () => grid(1, 1, SIZE, 0.29, X[0], 0),
  conv1: (maps) => grid(maps, 3, 15, 0.205, X[1], 0.5),
  conv2: (maps) => grid(maps, 4, 6, 0.235, X[2], 0.42),
  hidden(n) {                                   // a sunflower spiral
    return Array.from({ length: n }, (_, i) => {
      const r = 0.36 * Math.sqrt(i + 0.5), a = i * 2.39996;
      return [X[3], 1.2 * r * Math.sin(a), 1.2 * r * Math.cos(a)];
    });
  },
  output: () => Array.from({ length: 10 }, (_, d) => [X[4], (4.5 - d) * 1.3, 0]),
};

// Seen from the left, the sensor's x axis points right, so it is +z here.
function grid(maps, cols, side, gap, x, space) {
  const rows = Math.ceil(maps / cols), w = side * gap + space, out = [];
  for (let m = 0; m < maps; m++) {
    const cy = ((rows - 1) / 2 - Math.floor(m / cols)) * w, cz = ((m % cols) - (cols - 1) / 2) * w;
    for (let r = 0; r < side; r++) for (let c = 0; c < side; c++) {
      out.push([x, cy + ((side - 1) / 2 - r) * gap, cz + (c - (side - 1) / 2) * gap]);
    }
  }
  return out;
}

// Points drawn as small lit balls: far cheaper than meshes, and always round.
const ballFragment = `
  varying vec3 vColor; varying float vGlow; varying float vFade;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float d = dot(p, p);
    if (d > 1.0 || vFade < 0.02) discard;
    float light = 0.62 + 0.5 * dot(vec3(p.x, -p.y, sqrt(1.0 - d)), normalize(vec3(-0.5, 0.75, 0.6)));
    gl_FragColor = vec4(vColor * mix(light, 1.0, vGlow), vFade);
    #include <colorspace_fragment>
  }`;

export function createScene(canvas, network) {
  const renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(30, 1, 0.1, 200);
  const px = { value: 1 }, now = { value: -1 }, unfold = { value: 0 }, appear = { value: 0 };
  const color = (hex) => ({ value: new T.Color(hex) });

  // Neurons
  const [c1, c2, h] = network.layers;
  const at = [layout.input(), layout.conv1(c1.maps), layout.conv2(c2.maps), layout.hidden(h.n), layout.output()];
  const size = [0.15, 0.13, 0.17, 0.36, 0.72];
  const first = [], flat = [], sizes = [];
  at.forEach((list, l) => { first.push(sizes.length); list.forEach((p) => { flat.push(...p); sizes.push(size[l]); }); });
  const glow = new Float32Array(sizes.length), tint = new Float32Array(sizes.length);
  const total = new Float32Array(sizes.length), totalTint = new Float32Array(sizes.length);
  const cells = new T.BufferGeometry();
  cells.setAttribute("position", new T.BufferAttribute(new Float32Array(flat), 3));
  cells.setAttribute("size", new T.BufferAttribute(new Float32Array(sizes), 1));
  cells.setAttribute("glow", new T.BufferAttribute(glow, 1).setUsage(T.DynamicDrawUsage));
  cells.setAttribute("tint", new T.BufferAttribute(tint, 1).setUsage(T.DynamicDrawUsage));
  scene.add(points(cells, {
    uniforms: { px, unfold, rest: color(COLOR.rest), on: color(COLOR.on), off: color(COLOR.off), hot: color(COLOR.hot) },
    vertexShader: `
      attribute float size, glow, tint; uniform float px, unfold; uniform vec3 rest, on, off, hot;
      varying vec3 vColor; varying float vGlow, vFade;
      void main() {
        vec3 lit = mix(on, off, tint);
        vColor = mix(rest, mix(lit, hot, smoothstep(0.75, 1.0, glow) * 0.55), smoothstep(0.0, 0.35, glow));
        vGlow = glow;
        // While the digit is still flat, only the camera's own layer is there.
        float shown = position.x < -8.0 ? 1.0 : smoothstep(0.0, 1.0, unfold * 2.2 - (position.x + 9.0) * 0.045);
        vFade = 1.0;
        vec4 p = modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = shown * size * (1.0 + 0.75 * glow) * px / -p.z;
        gl_Position = shown > 0.0 ? projectionMatrix * p : vec4(2.0, 2.0, 2.0, 1.0);
      }`,
    fragmentShader: ballFragment,
  }));

  // The recording: a cloud of events that slides into the input layer
  let cloud = null, pulses = null, result = null;
  const cloudMaterial = {
    uniforms: { px, now, unfold, appear, on: color(COLOR.on), off: color(COLOR.off) },
    vertexShader: `
      attribute vec4 event; uniform float px, now, unfold, appear; uniform vec3 on, off;
      varying vec3 vColor; varying float vGlow, vFade;
      void main() {
        float ahead = event.w - now;
        float start = clamp(appear * 1.6 - fract(sin(dot(event.xyw, vec3(12.99, 78.23, 37.7))) * 43758.5) * 0.6, 0.0, 1.0);
        start = 1.0 - pow(1.0 - start, 3.0);
        vec3 at = vec3(${X[0].toFixed(1)} - 0.25 - max(ahead, 0.0) * ${DEPTH} * unfold, event.xy);
        at += (1.0 - start) * vec3(-6.0, sin(event.w * 9.0 + event.y) * 7.0, cos(event.w * 7.0 + event.x * 3.0) * 7.0);
        vColor = event.z > 0.5 ? on : off;
        vGlow = 0.35; vFade = ahead > 0.0 ? start : 0.0;
        vec4 p = modelViewMatrix * vec4(at, 1.0);
        gl_PointSize = vFade * 0.15 * px / -p.z;
        gl_Position = vFade > 0.0 ? projectionMatrix * p : vec4(2.0, 2.0, 2.0, 1.0);
      }`,
    fragmentShader: ballFragment,
  };

  // Spikes in flight between layers, each with a short tail
  const pulseMaterial = {
    transparent: true, depthWrite: false, blending: T.AdditiveBlending,
    uniforms: { px, now, on: color(COLOR.on), hot: color("#ffc2b0") },
    vertexShader: `
      attribute vec3 to; attribute vec3 when; uniform float px, now; uniform vec3 on, hot;
      varying vec3 vColor; varying float vGlow, vFade;
      void main() {
        float f = (now - when.x) / ${TRAVEL.toFixed(2)} - when.y * 0.04;
        bool alive = f > 0.0 && f < 1.0;
        vec3 at = mix(position, to, f);
        vec2 away = normalize(at.yz + 0.001);
        at.yz += away * sin(f * 3.14159) * when.z;
        vColor = mix(hot, on, when.y / 4.0); vGlow = 1.0; vFade = alive ? 0.85 - when.y * 0.17 : 0.0;
        vec4 p = modelViewMatrix * vec4(at, 1.0);
        gl_PointSize = (0.19 - when.y * 0.026) * px / -p.z;
        gl_Position = alive ? projectionMatrix * p : vec4(2.0, 2.0, 2.0, 1.0);
      }`,
    fragmentShader: ballFragment,
  };

  function points(geometry, material) {
    const p = new T.Points(geometry, new T.ShaderMaterial(material));
    p.frustumCulled = false;
    return p;
  }

  // Digit names beside the output neurons
  const names = at[4].map(([x, y, z], d) => {
    const c = document.createElement("canvas");
    c.width = c.height = 128;
    const g = c.getContext("2d");
    g.font = "700 96px 'Schibsted Grotesk', sans-serif";
    g.textAlign = "center"; g.textBaseline = "middle"; g.fillStyle = "#fff";
    g.fillText(d, 64, 70);
    const map = new T.CanvasTexture(c);
    map.colorSpace = T.SRGBColorSpace;
    const s = new T.Sprite(new T.SpriteMaterial({ map, transparent: true, depthTest: false }));
    s.position.set(x + 1.15, y, z);
    scene.add(s);
    return s;
  });

  function swap(old, fresh) {
    if (old) { scene.remove(old); old.geometry.dispose(); old.material.dispose(); }
    scene.add(fresh);
    return fresh;
  }

  // The strongest pushing connections out of neuron j, as neurons of the next layer
  const cache = new Map();
  function targets(l, j) {
    const key = l * 10000 + j;
    if (cache.has(key)) return cache.get(key);
    const layer = network.layers[l], found = [];
    if (layer.kind === "full") {
      for (let i = 0; i < layer.n; i++) found.push([layer.w[i * layer.from + j], i]);
    } else {
      const { side, fromSide, fromMaps, maps } = layer, area = fromSide * fromSide;
      const c = Math.floor(j / area), y = Math.floor((j % area) / fromSide), x = j % fromSide;
      const oy = Math.min(side - 1, y >> 1), ox = Math.min(side - 1, x >> 1);
      const k = c * 25 + (y - 2 * oy) * 5 + (x - 2 * ox);
      for (let m = 0; m < maps; m++) if (y - 2 * oy < 5 && x - 2 * ox < 5) found.push([layer.w[m * fromMaps * 25 + k], (m * side + oy) * side + ox]);
    }
    const best = found.filter(([w]) => w > 0).sort((a, b) => b[0] - a[0]).slice(0, 4).map(([, i]) => i);
    cache.set(key, best);
    return best;
  }

  function show(events, outcome) {
    result = outcome;
    total.fill(0);
    const off = new Float32Array(SIZE * SIZE);
    for (let l = 0; l < 5; l++) {
      let most = 1;
      for (const step of outcome.spikes[l]) for (const j of step) {
        const i = first[l] + (l ? j : j % (SIZE * SIZE));
        most = Math.max(most, ++total[i]);
        if (l === 0 && j < SIZE * SIZE) off[i]++;
      }
      const end = first[l + 1] ?? total.length;
      for (let i = first[l]; i < end; i++) if (total[i]) {
        totalTint[i] = l === 0 && off[i] > total[i] / 2 ? 1 : 0;
        total[i] = 0.12 + 0.62 * (total[i] / most);
      }
    }
    const ev = new Float32Array(events.length * 4);
    events.forEach((e, i) => {
      const [, y, z] = at[0][e.y * SIZE + e.x] ?? [0, 99, 99];
      ev.set([y, z, e.p, e.t / STEP_US], i * 4);
    });
    const g = new T.BufferGeometry();
    g.setAttribute("position", new T.BufferAttribute(new Float32Array(events.length * 3), 3));
    g.setAttribute("event", new T.BufferAttribute(ev, 4));
    cloud = swap(cloud, points(g, cloudMaterial));

    // Real spikes along real connections, but only some of them: all would be a fog.
    const from = [], to = [], when = [], limit = [90, 80, 70, 60];
    for (let l = 0; l < 4; l++) for (let k = 0; k < STEPS; k++) {
      const fired = outcome.spikes[l][k], skip = Math.max(1, fired.length / limit[l]);
      for (let n = 0; n < fired.length; n += skip) {
        const j = fired[Math.floor(n)], ends = targets(l, j);
        if (!ends.length) continue;
        const a = at[l][l ? j : j % (SIZE * SIZE)], b = at[l + 1][ends[(k + Math.floor(n)) % ends.length]];
        const start = k + l * TRAVEL + ((n * 0.37) % 1) * 0.6, bend = ((n * 0.61) % 1) * 0.5;
        for (let tail = 0; tail < 5; tail++) { from.push(...a); to.push(...b); when.push(start, tail, bend); }
      }
    }
    const q = new T.BufferGeometry();
    q.setAttribute("position", new T.BufferAttribute(new Float32Array(from), 3));
    q.setAttribute("to", new T.BufferAttribute(new Float32Array(to), 3));
    q.setAttribute("when", new T.BufferAttribute(new Float32Array(when), 3));
    pulses = swap(pulses, points(q, pulseMaterial));
  }

  function light() {
    glow.fill(0);
    if (!result) return;
    for (let l = 0; l < 5; l++) {
      const here = now.value - l * TRAVEL;
      for (let k = Math.max(0, Math.floor(here) - 3); k <= Math.min(STEPS - 1, Math.floor(here)); k++) {
        const g = Math.exp(-(here - k) * (l === 4 ? 0.8 : 1.5));
        for (const j of result.spikes[l][k]) {
          const i = first[l] + (l ? j : j % (SIZE * SIZE));
          if (g > glow[i]) { glow[i] = g; tint[i] = l === 0 && j < SIZE * SIZE ? 1 : 0; }
        }
      }
    }
    // At the end, every neuron that took part stays lit: the more spikes, the brighter.
    if (view.win > 0) for (let i = 0; i < glow.length; i++) {
      const g = Math.min(1, view.win) * total[i];
      if (g > glow[i]) { glow[i] = g; tint[i] = totalTint[i]; }
    }
    if (view.win > 0) glow[first[4] + result.digit] = Math.max(glow[first[4] + result.digit], view.win);
    names.forEach((s, d) => {
      const on = d === result.digit ? view.win : 0;
      s.scale.setScalar(1.15 + on * 1.1);
      s.position.x = X[4] + 1.6 + on * 0.7;
      s.material.opacity = Math.max(0, unfold.value * 2 - 1) * (0.75 + 0.25 * on - (d === result.digit ? 0 : 0.35 * view.win));
    });
    cells.attributes.glow.needsUpdate = cells.attributes.tint.needsUpdate = true;
  }

  // The camera circles the point (x, y, 0). GSAP moves these numbers.
  const view = { turn: -90, lift: 0, far: 26, x: X[0], y: 0, dragTurn: 0, dragLift: 0, win: 0 };
  let w = 0, hgt = 0;
  function render() {
    const cw = canvas.clientWidth, ch = canvas.clientHeight;
    if (cw !== w || ch !== hgt) {
      w = cw; hgt = ch;
      renderer.setSize(w, hgt, false);
      camera.aspect = w / hgt;
      camera.updateProjectionMatrix();
    }
    px.value = renderer.domElement.height / (2 * Math.tan((camera.fov * Math.PI) / 360));
    // On a narrow screen look more from the front, so the layers fill the height.
    const narrow = camera.aspect < 1.2, turn = narrow ? Math.max(-90, view.turn * 1.5) : view.turn;
    const a = ((turn + view.dragTurn) * Math.PI) / 180, b = ((view.lift + view.dragLift) * Math.PI) / 180;
    const far = view.far * (narrow ? 1.12 / camera.aspect : Math.max(1, 1.6 / camera.aspect));
    camera.position.set(view.x + far * Math.sin(a) * Math.cos(b), view.y + far * Math.sin(b), far * Math.cos(a) * Math.cos(b));
    camera.lookAt(view.x, view.y, 0);
    // Leave room for the title, which lies over the top of a wide canvas.
    if (camera.aspect > 1.4) camera.setViewOffset(w, hgt, 0, -hgt * 0.075, w, hgt); else camera.clearViewOffset();
    light();
    renderer.render(scene, camera);
  }

  return { show, render, view, now, unfold, appear };
}
