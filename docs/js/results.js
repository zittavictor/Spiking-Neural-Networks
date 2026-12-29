// Measured results, written by evaluate.py.
const percent = (v, digits = 1) => `${(v * 100).toFixed(digits)}%`;

export function drawResults(results, calm) {
  const { gsap } = window, curve = results.accuracy_by_ms, last = curve.at(-1);
  const early = curve.find((p) => p.accuracy >= last.accuracy - 0.01);
  document.getElementById("early-text").textContent =
    `The camera films each digit for ${last.ms} milliseconds. After ${early.ms} of them the network is already right ${percent(early.accuracy)} of the time, within one point of its final score.`;

  const facts = [
    [results.accuracy, (v) => percent(v, 2), "of test recordings named correctly"],
    [results.recordings, (v) => Math.round(v).toLocaleString("en"), "test recordings it never saw in training"],
    [results.silent, (v) => percent(v), "of its neurons are silent at any moment"],
  ];
  const list = document.getElementById("facts");
  for (const [value, format, text] of facts) {
    const box = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = text; dd.textContent = format(value);
    box.append(dt, dd); list.append(box);
    if (calm) continue;
    const n = { v: 0 };
    gsap.to(n, { v: value, duration: 1.4, ease: "power3.out", scrollTrigger: { trigger: list, start: "top 90%" }, onUpdate: () => { dd.textContent = format(n.v); } });
  }

  const body = document.querySelector("#curve-table tbody");
  for (const p of curve.filter((p) => p.ms % 30 === 0)) {
    const row = body.insertRow();
    row.insertCell().textContent = `${p.ms} ms`;
    row.insertCell().textContent = percent(p.accuracy);
  }

  const W = Math.min(640, document.getElementById("curve").clientWidth || 640), H = Math.max(240, W * 0.52), L = 44, R = 16, T = 26, B = 34;
  const x = (ms) => L + (ms / last.ms) * (W - L - R), y = (a) => H - B - a * (H - T - B);
  const path = curve.map((p, i) => `${i ? "L" : "M"}${x(p.ms).toFixed(1)} ${y(p.accuracy).toFixed(1)}`).join("");
  const box = document.getElementById("curve");
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Accuracy rises from ${percent(curve[0].accuracy)} after ${curve[0].ms} ms to ${percent(last.accuracy)} after ${last.ms} ms.">
    ${[0, 0.5, 1].map((a) => `<path d="M${L} ${y(a)}H${W - R}" stroke="#06282b" stroke-opacity=".28"/><text x="${L - 8}" y="${y(a) + 5}" text-anchor="end">${a * 100}%</text>`).join("")}
    ${[0, 100, 200, 300].map((m) => `<text x="${x(m)}" y="${H - 8}" text-anchor="${m === 300 ? "end" : "middle"}">${m} ms</text>`).join("")}
    <path class="line" d="${path}" fill="none" stroke="#06282b" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" pathLength="1"/>
    <g class="mark"><path class="stem" stroke="#06282b" stroke-width="1.5"/><circle r="6.5" fill="#06282b" stroke="#ff6f52" stroke-width="2.5"/><text class="big"></text></g>
  </svg>`;
  const svg = box.firstChild, mark = svg.querySelector(".mark");
  const point = (p) => {
    const px = x(p.ms), py = y(p.accuracy), text = mark.querySelector("text"), leftSide = px > W - 158;
    mark.querySelector(".stem").setAttribute("d", `M${px} ${py}V${H - B}`);
    mark.querySelector("circle").setAttribute("cx", px); mark.querySelector("circle").setAttribute("cy", py);
    text.textContent = `${percent(p.accuracy)} after ${p.ms} ms`;
    text.setAttribute("x", px + (leftSide ? -12 : 12)); text.setAttribute("y", Math.min(py + 30, H - B - 10));
    text.setAttribute("text-anchor", leftSide ? "end" : "start");
  };
  point(early);
  svg.onpointermove = (e) => {
    const r = svg.getBoundingClientRect(), ms = (((e.clientX - r.left) / r.width) * W - L) / (W - L - R) * last.ms;
    point(curve.reduce((a, b) => (Math.abs(b.ms - ms) < Math.abs(a.ms - ms) ? b : a)));
  };
  svg.onpointerleave = () => point(early);
  if (!calm) {
    const line = svg.querySelector(".line");
    gsap.timeline({ scrollTrigger: { trigger: box, start: "top 75%" } })
      .fromTo(line, { strokeDasharray: 1, strokeDashoffset: 1 }, { strokeDashoffset: 0, duration: 1.6, ease: "power2.inOut" })
      .set(line, { strokeDasharray: "none" })
      .from(mark, { opacity: 0, duration: 0.3 }, "-=0.4");
  }
}
