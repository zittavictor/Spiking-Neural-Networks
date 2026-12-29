// One leaky integrate-and-fire neuron to play with.
export function startNeuron(calm) {
  const { gsap } = window, $ = (id) => document.getElementById(id);
  const canvas = $("trace"), g = canvas.getContext("2d");
  const POINTS = 260, STEP = 1 / 30, PUSH = 0.42;
  const volts = new Array(POINTS).fill(0), inputs = new Array(POINTS).fill(false), outputs = new Array(POINTS).fill(false);
  const flash = { value: 0 };
  let v = 0, pending = 0, fired = 0, leak = 0.9, clock = 0, visible = false, touched = false, beat = 0;

  const step = () => {
    v = Math.pow(leak, 0.35) * v + pending * PUSH;
    volts.push(v); volts.shift();
    inputs.push(pending > 0); inputs.shift();
    pending = 0;
    const spike = v >= 1;
    if (spike) {
      v -= 1; fired++;
      $("fired").textContent = fired;
      if (!calm) gsap.fromTo(flash, { value: 1 }, { value: 0, duration: 0.7, ease: "power2.out" });
    }
    outputs.push(spike); outputs.shift();
  };

  // Until the visitor joins in, the neuron gets a slow pair, then a quick burst.
  const demo = () => { beat = (beat + 1) % 170; if ([5, 45, 100, 107, 114].includes(beat)) pending++; };

  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(devicePixelRatio, 2);
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const pad = 20, end = w - 70, base = h - 52, top = 78, y = (u) => base - Math.min(u, 1.45) * (base - top), x = (i) => pad + (i / (POINTS - 1)) * (end - pad);
    g.font = '600 14px "Schibsted Grotesk", sans-serif';
    g.strokeStyle = "#8fe8d2"; g.setLineDash([6, 6]); g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(pad, y(1)); g.lineTo(w - pad, y(1)); g.stroke(); g.setLineDash([]);
    g.fillStyle = "#8fe8d2"; g.fillText("Threshold", pad, y(1) - 10);
    g.fillStyle = "#c3e4e0"; g.fillText("Spikes in", pad, h - 12);
    g.fillText("Spikes out", pad, 24);
    // Voltage
    g.beginPath(); g.moveTo(x(0), base);
    volts.forEach((u, i) => g.lineTo(x(i), y(u)));
    g.lineTo(x(POINTS - 1), base); g.closePath(); g.fillStyle = "#14575b"; g.fill();
    g.beginPath(); volts.forEach((u, i) => (i ? g.lineTo(x(i), y(u)) : g.moveTo(x(i), y(u))));
    g.strokeStyle = "#fff"; g.lineWidth = 2.5; g.lineJoin = "round"; g.stroke();
    inputs.forEach((on, i) => { if (on) { g.fillStyle = "#8fe8d2"; g.beginPath(); g.roundRect(x(i) - 2, base + 6, 4, 16, 2); g.fill(); } });
    outputs.forEach((on, i) => { if (on) { g.fillStyle = "#ff6f52"; g.beginPath(); g.roundRect(x(i) - 2.5, 34, 5, 26, 2.5); g.fill(); } });
    // The neuron itself fills up at the right-hand edge
    const r = 20 + flash.value * 9, cx = w - 40, cy = y(Math.min(v, 1));
    g.beginPath(); g.arc(cx, cy, r, 0, 7); g.fillStyle = flash.value > 0.05 ? "#ff6f52" : "#2c7074"; g.fill();
    if (flash.value > 0.02) { g.beginPath(); g.arc(cx, cy, r + (1 - flash.value) * 26, 0, 7); g.strokeStyle = `rgba(255,111,82,${flash.value})`; g.lineWidth = 3; g.stroke(); }
  }

  $("poke").onclick = () => { touched = true; pending++; };
  $("leak").oninput = (e) => { leak = e.target.value / 100; $("leak-value").textContent = `${e.target.value}%`; };
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(canvas);
  gsap.ticker.add((_, delta) => {
    if (!visible) return;
    clock = Math.min(clock + delta / 1000, 0.2);
    while (clock >= STEP) { clock -= STEP; if (!touched && !calm) demo(); step(); }
    draw();
  });
}
