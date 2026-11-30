// Check that the playground's TypeScript memory (docs/src/components/memory.ts) gives the same node as the Python
// Memory for every item of the playground data, in the analytic and main configurations.
// Needs .cache/playground-reference.json from scripts/build_playground.py.
//
//   node --experimental-strip-types scripts/check_playground.mjs
import { copyFileSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const root = new URL('..', import.meta.url).pathname;
const components = join(root, 'docs/src/components');
// Node resolves only explicit extensions; the docs import './vmf' as Vite does.
const work = mkdtempSync(join(process.env.TMPDIR || tmpdir(), 'playground-'));
copyFileSync(join(components, 'vmf.ts'), join(work, 'vmf.ts'));
writeFileSync(join(work, 'memory.ts'), readFileSync(join(components, 'memory.ts'), 'utf8').replace("from './vmf'", "from './vmf.ts'"));
const { read, dequantise, ANALYTIC, MAIN } = await import(join(work, 'memory.ts'));
rmSync(work, { recursive: true });

const meta = JSON.parse(readFileSync(join(root, 'docs/public/demo/playground.json'), 'utf8'));
const buffer = readFileSync(join(root, 'docs/public/demo/playground.bin'));
const points = dequantise(new Int8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength), meta.dim);
const reference = JSON.parse(readFileSync(join(root, '.cache/playground-reference.json'), 'utf8'));

let ok = true;
for (const [name, cfg] of [['analytic', ANALYTIC], ['main', MAIN]]) {
  const start = performance.now();
  const result = read(points, meta.hours, { ...cfg, dim: meta.dim });
  const ms = performance.now() - start;
  const expected = reference[name].nodes;
  let same = 0, first = -1;
  for (let i = 0; i < expected.length; i++) {
    if (result.node[i] === expected[i]) same++;
    else if (first < 0) first = i;
  }
  const agreement = same / expected.length;
  ok &&= agreement === 1;
  console.log(`${name}: agreement ${agreement.toFixed(4)} (${same}/${expected.length})` +
    `${first >= 0 ? `, first difference at item ${first}` : ''}; births ${result.births} vs ${reference[name].born}, ` +
    `alive ${result.alive} vs ${reference[name].alive}; ${ms.toFixed(0)} ms`);
}
// The other measured settings keep only counts: compare births and nodes alive.
const camel = { alpha: 'alpha', half_life: 'halfLife', max_concentration: 'maxConcentration', expiry: 'expiry', hard_write: 'hardWrite' };
for (const [name, entry] of Object.entries(reference)) {
  if (entry.nodes) continue;
  const cfg = { ...ANALYTIC, dim: meta.dim };
  for (const [key, value] of Object.entries(entry.options)) cfg[camel[key]] = value;
  const result = read(points, meta.hours, cfg);
  const same = result.births === entry.born && result.alive === entry.alive;
  ok &&= same;
  console.log(`${name}: births ${result.births} vs ${entry.born}, alive ${result.alive} vs ${entry.alive}${same ? '' : '  MISMATCH'}`);
}
process.exit(ok ? 0 : 1);
