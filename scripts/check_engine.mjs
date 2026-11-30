// Check that the explorer's JavaScript engine (src/vmfstream/viz/templates/engine.js) summarises a read stream as the
// Python library does: per item, the concentration and drift of its node; per node, label, size, dates, why it left,
// exemplars and nearest nodes. Reference from scripts/engine_reference.py, on the test stream in tests/data.
//
//   python scripts/engine_reference.py && node scripts/check_engine.mjs
import { readFileSync } from 'node:fs';
import { summarise } from '../src/vmfstream/viz/templates/engine.js';

const root = new URL('..', import.meta.url).pathname;
const record = JSON.parse(readFileSync(`${root}tests/data/stream.json`, 'utf8'));
const buffer = readFileSync(`${root}tests/data/stream.bin`);
const q = new Int8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
// unit rows from the same int8, rounded to float32 as History stores them
const points = new Float64Array(q.length);
for (let i = 0; i < q.length; i += record.dim) {
  let s = 0;
  for (let j = 0; j < record.dim; j++) { points[i + j] = q[i + j] / 127; s += points[i + j] ** 2; }
  for (let j = 0; j < record.dim; j++) points[i + j] = Math.fround(points[i + j] / Math.sqrt(s));
}
const reference = JSON.parse(readFileSync(`${root}.cache/engine-reference.json`, 'utf8'));
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
let ok = true;
for (const [name, r] of Object.entries(reference)) {
  const start = performance.now();
  const s = summarise(points, record.hours, Int32Array.from(r.node), Float64Array.from(r.share), new Map(r.ended), r.config, 12);
  const K = r.nodes.size.length;
  const kappa = r.kappa.every((v, i) => Math.abs(Math.round(s.kappa[i]) - v) <= 1);
  const drift = r.drift.every((v, i) => Math.abs(s.drift[i] - v) <= 0.006);
  const born = r.nodes.born.every((v, k) => Math.abs(s.nodes.born[k] - v) <= 0.006);
  const ended = r.nodes.ended.every((v, k) => (v === null ? s.nodes.ended[k] === null : Math.abs(s.nodes.ended[k] - v) <= 0.006));
  let examples = 0, near = 0;
  for (let k = 0; k < K; k++) {
    const det = s.details(k);
    examples += same(det.examples, r.nodes.examples[k]);
    near += same(det.near, r.nodes.near[k]);
  }
  const fields = ['reason', 'size', 'label', 'top'].filter((f) => !same(s.nodes[f], r.nodes[f]));
  // Exemplar ties between identical items (the same text twice) may break either way: allow one node in a hundred.
  const pass = kappa && drift && born && ended && !fields.length && near === K && examples >= 0.99 * K;
  ok &&= pass;
  console.log(`${name}: ${K} nodes, kappa ${kappa}, drift ${drift}, born ${born}, ended ${ended}, differing ${fields.join(' ') || 'none'}, ` +
    `exemplars ${examples}/${K}, nearest ${near}/${K}; ${(performance.now() - start).toFixed(0)} ms${pass ? '' : '  MISMATCH'}`);
}
process.exit(ok ? 0 : 1);
