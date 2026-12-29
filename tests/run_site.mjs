// Runs the browser's network under Node: node run_site.mjs <docs folder>
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
const docs = process.argv[2], url = (p) => pathToFileURL(`${docs}/${p}`).href;
const { makeNetwork, parseEvents, run, toSpikes } = await import(url("js/snn.js"));
const { record } = await import(url("js/camera.js"));
const buffer = (p) => { const b = readFileSync(`${docs}/${p}`); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const network = makeNetwork(JSON.parse(readFileSync(`${docs}/model/model.json`)), buffer("model/weights.bin"));
const samples = JSON.parse(readFileSync(`${docs}/samples/samples.json`));
const picture = Float32Array.from({ length: 784 }, (_, i) => Math.exp(-(((i % 28) - 12.3) ** 2) / 9 - ((Math.floor(i / 28) - 14.1) ** 2) / 50));
console.log(JSON.stringify({
  samples: samples.map(({ file }) => { const { digit, counts } = run(network, toSpikes(parseEvents(buffer(`samples/${file}`)))); return { digit, counts }; }),
  camera: record(picture).map((e) => [e.x, e.y, e.p, e.t]),
}));
