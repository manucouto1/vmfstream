// A port of vmfstream.Memory.step for the playground: the same operations in the same order, in float64.
// scripts/check_playground.mjs checks that it gives the same node as the Python memory for every item.
import { concentration, logNormalizer, logUniform } from './vmf';

export interface MemoryConfig {
  alpha: number;
  priorMass: number;
  halfLife: number;
  maxConcentration: number;
  maxNodes: number;
  dim: number;
  expiry: number;
  hardWrite: boolean;
}

export interface Reading {
  node: Int32Array; // node of each item (birth order)
  share: Float64Array; // share of each item written to its node
  born: Uint8Array; // 1 where a node was born for the item
  ended: Map<number, number>; // node -> time it left the memory (expiry or eviction)
  alive: number; // active nodes after the last item
  births: number;
}

export const ANALYTIC: MemoryConfig = { alpha: 0.01, priorMass: 1, halfLife: 48, maxConcentration: 500, maxNodes: 256, dim: 256, expiry: 0, hardWrite: false };
export const MAIN: MemoryConfig = { ...ANALYTIC, maxConcentration: 350, expiry: 0.1, hardWrite: true };

function logSumExp(values: Float64Array): number {
  let top = -Infinity;
  for (const v of values) if (v > top) top = v;
  let sum = 0;
  for (const v of values) sum += Math.exp(v - top);
  return top + Math.log(sum);
}

/** Read points [n, d] (unit rows, row-major) at times [n]; returns where every item went. */
export function read(points: Float64Array, times: ArrayLike<number>, cfg: MemoryConfig): Reading {
  const d = cfg.dim, K = cfg.maxNodes, n = times.length;
  const S = new Float64Array(K * d), N = new Float64Array(K), pm = new Float64Array(K);
  const active = new Uint8Array(K), ident = new Int32Array(K).fill(-1);
  const logDecay = Math.log(0.5) / cfg.halfLife, logU = logUniform(d), logAlpha = Math.log(cfg.alpha);
  const out: Reading = { node: new Int32Array(n), share: new Float64Array(n), born: new Uint8Array(n), ended: new Map(), alive: 0, births: 0 };
  const logits = new Float64Array(K + 1), prior = new Float64Array(K + 1), posterior = new Float64Array(K + 1);
  const written = new Float64Array(K + 1), centre = new Float64Array(d);
  let clock: number | null = null, births = 0;

  for (let i = 0; i < n; i++) {
    const z = points.subarray(i * d, (i + 1) * d), time = times[i];
    const dt = clock === null ? 0 : time - clock;
    if (dt < 0) throw new Error('items must arrive in time order');
    const decay = Math.exp(dt * logDecay);

    if (cfg.expiry > 0)
      for (let k = 0; k < K; k++)
        if (active[k] && N[k] * decay < cfg.expiry) { active[k] = 0; out.ended.set(ident[k], time); }

    // Read: posterior over the new-story slot and the active nodes.
    prior[0] = logAlpha;
    logits[0] = logU;
    for (let k = 0; k < K; k++) {
      if (!active[k]) { prior[k + 1] = -Infinity; logits[k + 1] = -Infinity; continue; }
      const row = S.subarray(k * d, (k + 1) * d);
      let len = 0;
      for (let j = 0; j < d; j++) len += row[j] * row[j];
      len = Math.sqrt(len);
      const norm = Math.max(len, 1e-12);
      let cos = 0;
      for (let j = 0; j < d; j++) { centre[j] = row[j] / norm; cos += centre[j] * z[j]; }
      const kappa = concentration(len / Math.max(N[k] + pm[k], 1e-12), d, cfg.maxConcentration);
      logits[k + 1] = kappa * cos + logNormalizer(kappa, d);
      prior[k + 1] = Math.log(N[k]) + dt * logDecay;
    }
    const logZ = logSumExp(prior);
    for (let k = 0; k <= K; k++) logits[k] += prior[k] - logZ;
    const total = logSumExp(logits);
    let best = 0;
    for (let k = 0; k <= K; k++) { posterior[k] = Math.exp(logits[k] - total); if (posterior[k] > posterior[best]) best = k; }
    if (cfg.hardWrite) { written.fill(0); written[best] = 1; } else written.set(posterior);

    // Write: forget everything by the time elapsed, then add the item.
    let heaviest = -Infinity;
    for (let k = 0; k < K; k++) {
      const w = written[k + 1];
      if (w > heaviest) heaviest = w;
      if (!active[k]) continue; // an inactive row is overwritten at its next birth
      N[k] = N[k] * decay + w;
      pm[k] *= decay;
      const row = S.subarray(k * d, (k + 1) * d);
      for (let j = 0; j < d; j++) row[j] = row[j] * decay + w * z[j];
    }

    // Birth: the new-story slot took the largest share.
    let row: number;
    if (written[0] > heaviest) {
      row = active.indexOf(0);
      if (row < 0) {
        row = 0;
        for (let k = 1; k < K; k++) if (N[k] < N[row]) row = k;
        out.ended.set(ident[row], time);
      }
      const share = written[0];
      for (let j = 0; j < d; j++) S[row * d + j] = share * z[j];
      N[row] = share;
      pm[row] = cfg.priorMass;
      active[row] = 1;
      ident[row] = births++;
      out.born[i] = 1;
      out.share[i] = share;
    } else {
      row = 0;
      for (let k = 1; k < K; k++) if (posterior[k + 1] > posterior[row + 1]) row = k;
      out.share[i] = written[row + 1];
    }
    clock = time;
    out.node[i] = ident[row];
  }
  out.alive = active.reduce((a, b) => a + b, 0);
  out.births = births;
  return out;
}

/** int8 points (scaled to their row's largest coordinate) back to unit rows, as build_playground.py does. */
export function dequantise(q: Int8Array, dim: number): Float64Array {
  const z = new Float64Array(q.length);
  for (let i = 0; i < q.length; i += dim) {
    let s = 0;
    for (let j = 0; j < dim; j++) { const v = q[i + j] / 127; z[i + j] = v; s += v * v; }
    const r = Math.sqrt(s);
    for (let j = 0; j < dim; j++) z[i + j] /= r;
  }
  return z;
}
