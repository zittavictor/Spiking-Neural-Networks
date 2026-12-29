import { loadNetwork, ok, parseEvents, run, toSpikes, STEPS } from "./snn.js";
import { record, toMnist } from "./camera.js";
import { createScene, END, TRAVEL } from "./scene.js";
import { startNeuron } from "./neuron.js";
import { drawResults } from "./results.js";

const { gsap, ScrollTrigger } = window;
gsap.registerPlugin(ScrollTrigger);
const $ = (id) => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const SECONDS_PER_STEP = 0.23;

let network, samples, stage, movie, current, queue = [], request = 0;

// ---------- What the page says ----------

const outputStep = () => stage.now.value - 4 * TRAVEL;   // how far the last layer has got
const seenSteps = () => Math.max(0, Math.min(STEPS, Math.floor(outputStep()) + 1));

function say(text) { if ($("message").textContent !== text) $("message").textContent = text; }

function verdict() {
  const { outcome, label } = current, { digit, silent } = outcome;
  if (silent) return "No output neuron fired, so there is no answer.";
  if (label === undefined) return `It reads your digit as ${digit}.`;
  return label === digit ? `It reads ${digit}. That is right.` : `It reads ${digit}, but the digit is ${label}.`;
}

const raster = $("raster"), pen = raster.getContext("2d");
function drawRaster() {
  const w = raster.clientWidth, h = raster.clientHeight, dpr = Math.min(devicePixelRatio, 2);
  if (raster.width !== Math.round(w * dpr)) { raster.width = Math.round(w * dpr); raster.height = Math.round(h * dpr); }
  pen.setTransform(dpr, 0, 0, dpr, 0, 0);
  pen.clearRect(0, 0, w, h);
  const left = 24, right = 34, row = h / 10, step = (w - left - right) / STEPS;
  const seen = seenSteps(), done = stage.view.win > 0.5, { spikes, digit } = current.outcome;
  pen.textBaseline = "middle";
  for (let d = 0; d < 10; d++) {
    const y = (d + 0.5) * row, winner = done && d === digit;
    pen.fillStyle = "#2c7074";
    pen.fillRect(left, y - 0.5, w - left - right, 1);
    let count = 0;
    pen.fillStyle = winner || !done ? "#ff6f52" : "#a8584b";
    for (let k = 0; k < seen; k++) if (spikes[4][k].includes(d)) {
      count++;
      pen.beginPath();
      pen.roundRect(left + (k + 0.5) * step - 2, y - row * 0.36, 4, row * 0.72, 2);
      pen.fill();
    }
    pen.fillStyle = winner ? "#fff" : "#c3e4e0";
    pen.font = `${winner ? 800 : 500} 13px "Schibsted Grotesk", sans-serif`;
    pen.textAlign = "left"; pen.fillText(d, 4, y + 1);
    pen.textAlign = "right"; pen.fillText(count, w - 4, y + 1);
  }
  const x = left + Math.max(0, Math.min(STEPS, outputStep())) * step;
  pen.fillStyle = "#fff";
  pen.fillRect(x - 0.75, 0, 1.5, h);
  $("clock").textContent = `${seen * 10} ms`;
}

// ---------- The film ----------

const shots = { text: "" };
function caption(text) {
  if (shots.text === text) return;
  shots.text = text;
  $("shot").textContent = text;
  if (!calm) gsap.fromTo("#shot", { opacity: 0, y: 8 }, { opacity: 1, y: 0, duration: 0.4, overwrite: true });
}

function captionFor() {
  if (stage.view.win > 0.5) return "Every neuron that fired, brighter the more it did. Drag to look around.";
  const n = stage.now.value;
  if (stage.unfold.value < 0.05) return "Each dot is one pixel reporting a change: coral got brighter, mint got darker.";
  if (n < 0) return "Spread out in time, the digit is a stream of events.";
  if (n < 9) return "Events reach the first layer and set off spikes.";
  if (n < 20) return "Spikes travel along the network's own connections.";
  return "The output neuron that fires most often wins.";
}

function film() {
  movie?.kill();
  const { view, now, unfold, appear } = stage;
  // Same start every time, so the film can be scrubbed in both directions.
  Object.assign(view, { turn: -90, lift: 0, far: 30, x: -9, y: 0, win: 0, dragTurn: 0, dragLift: 0 });
  now.value = -1; unfold.value = 0; appear.value = 0;
  const play = (END + 1) * SECONDS_PER_STEP;
  movie = gsap.timeline({ paused: true, onUpdate: syncControls, onComplete: syncControls })
    .to(appear, { value: 1, duration: 1.3, ease: "none" })
    .add("open", 2.3)
    .to(unfold, { value: 1, duration: 2, ease: "power2.inOut" }, "open")
    .to(view, { turn: -36, lift: 14, far: 56, x: -6, y: 0, duration: 2.2, ease: "power2.inOut" }, "open")
    .add("run", "open+=1.8")
    .to(now, { value: END, duration: play, ease: "none" }, "run")
    .to(view, { turn: -32, lift: 13, far: 56, x: 3.5, duration: play * 0.5, ease: "sine.inOut" }, "run+=0.6")
    .to(view, { turn: -38, lift: 9, far: 52, x: 7, duration: play * 0.44, ease: "sine.inOut" }, "run+=" + (play * 0.5 + 0.6))
    .to(view, { win: 1, duration: 0.7, ease: "back.out(2.5)" }, ">-0.1");
  syncControls();
}

const icons = { pause: "M7 5h4v14H7zM13 5h4v14h-4z", play: "M7 4.5v15l12-7.5z", again: "M12 5V1L7 6l5 5V7a5 5 0 1 1-5 5H5a7 7 0 1 0 7-7z" };
function syncControls() {
  const p = movie.progress(), name = p >= 1 ? "again" : movie.paused() ? "play" : "pause";
  $("time").value = Math.round(p * 1000);
  $("time").setAttribute("aria-valuetext", `${seenSteps() * 10} milliseconds seen`);
  if ($("play").dataset.icon !== name) {
    $("play").dataset.icon = name;
    $("play").setAttribute("aria-label", { pause: "Pause", play: "Play", again: "Play again" }[name]);
    $("play").querySelector("path").setAttribute("d", icons[name]);
  }
  say(p >= 1 ? verdict() : current.label === undefined ? "Reading your digit…" : "Reading a test recording…");
}

function present(events, label) {
  current = { outcome: run(network, toSpikes(events)), label };
  stage.show(events, current.outcome);
  film();
  if (calm) movie.progress(1).pause(); else movie.play();
  syncControls();
}

async function nextRecording() {
  const mine = ++request;
  if (!queue.length) queue = gsap.utils.shuffle(samples.map((_, i) => i));
  const { file, label } = samples[queue.pop()];
  try {
    const raw = await fetch("samples/" + file).then((r) => ok(r).arrayBuffer());
    if (mine === request) present(parseEvents(raw), label);
  } catch {
    say("That recording did not load. Check your connection and try again.");
  }
}

// ---------- Controls ----------

$("next").onclick = nextRecording;
$("play").onclick = () => {
  if (movie.progress() >= 1) movie.restart();
  else movie.paused(!movie.paused());
  syncControls();
};
$("time").oninput = (e) => { movie.pause().progress(e.target.value / 1000); syncControls(); };

function wireDrag(canvas) {
  let from = null;
  canvas.onpointerdown = (e) => { from = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); gsap.killTweensOf(stage.view, "dragTurn,dragLift"); };
  canvas.onpointermove = (e) => {
    if (!from) return;
    const v = stage.view;
    v.dragTurn -= (e.clientX - from[0]) * 0.3;
    v.dragLift = gsap.utils.clamp(-60 - v.lift, 80 - v.lift, v.dragLift + (e.clientY - from[1]) * 0.3);
    from = [e.clientX, e.clientY];
  };
  canvas.onpointerup = canvas.onpointercancel = () => { from = null; };
}

function wirePad() {
  const pad = $("pad"), ink = $("ink"), g = ink.getContext("2d", { willReadFrequently: true });
  const hint = $("pad-hint"), help = hint.textContent;
  let last = null;
  g.lineWidth = 24; g.lineCap = g.lineJoin = "round"; g.strokeStyle = "#fff";
  const spot = (e) => { const r = ink.getBoundingClientRect(); return [((e.clientX - r.left) / r.width) * 280, ((e.clientY - r.top) / r.height) * 280]; };
  const line = (e) => { const p = spot(e); g.beginPath(); g.moveTo(...last); g.lineTo(...p); g.stroke(); last = p; };
  const wipe = () => { g.clearRect(0, 0, 280, 280); hint.textContent = help; };
  ink.onpointerdown = (e) => { ink.setPointerCapture(e.pointerId); last = spot(e); line(e); };
  ink.onpointermove = (e) => { if (last) for (const m of e.getCoalescedEvents?.() ?? [e]) line(m); };
  ink.onpointerup = ink.onpointercancel = () => { last = null; };
  $("draw").onclick = () => { wipe(); movie?.pause(); pad.showModal(); };
  $("wipe").onclick = wipe;
  $("close").onclick = () => pad.close();
  $("record").onclick = () => {
    const image = toMnist(ink);
    if (!image) { hint.textContent = "The box is empty. Draw a digit first."; return; }
    pad.close();
    request++;
    present(record(image));
    $("scene").scrollIntoView({ block: "center", behavior: calm ? "auto" : "smooth" });
  };
}

// ---------- Start ----------

startNeuron(calm);
fetch("model/results.json").then((r) => ok(r).json()).then((r) => drawResults(r, calm)).catch(() => {});

try {
  await document.fonts.load("700 96px 'Schibsted Grotesk'").catch(() => {});
  [network, samples] = await Promise.all([loadNetwork(), fetch("samples/samples.json").then((r) => ok(r).json())]);
  try {
    stage = createScene($("scene"), network);
  } catch {
    // No WebGL: the network still runs and the spike chart still shows its work.
    stage = { show() {}, render() {}, view: {}, now: { value: -1 }, unfold: { value: 0 }, appear: { value: 0 } };
    $("shot").textContent = "This browser cannot draw the 3D view, but the network still works.";
    shots.fixed = true;
  }
  wireDrag($("scene"));
  wirePad();
  await nextRecording();
  for (const id of ["next", "draw", "play", "time"]) $(id).disabled = false;

  let visible = true;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(document.querySelector(".stage"));
  gsap.ticker.add(() => {
    if (!visible || !current) return;
    stage.render();
    drawRaster();
    if (!shots.fixed) caption(captionFor());
  });
} catch (error) {
  console.error(error);
  say("The network did not load. Check your connection and reload the page.");
}
