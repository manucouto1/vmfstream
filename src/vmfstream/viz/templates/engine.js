// vmfstream in the browser: the vMF formulas and the summaries the explorer shows of a read stream (ports of
// History.statistics, History.centre and History.exemplars). The reads themselves come from the Python library. One
// ES module, used by the explorer page (inside a Web Worker), by the documentation's labs and by
// scripts/check_engine.mjs, which compares it with the Python library.
//
// Configurations use the Python names (prior_mass, half_life, max_concentration, dim, expiry, ...). Points are unit
// rows of a Float32Array or Float64Array [n * dim]; times are hours, in arrival order.

// ------------------------------------------------------------------------------------------------ vMF formulas

/** log Gamma(x) for x > 0 (Lanczos, g = 7). */
function logGamma(x) {
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
  x -= 1;
  let a = c[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += c[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

/** Log density of the uniform distribution on S^{d-1} (vmf.log_uniform). */
export function logUniform(d) {
  return logGamma(d / 2) - Math.log(2) - (d / 2) * Math.log(Math.PI);
}

/** log C_d(kappa) by the uniform asymptotic expansion (vmf.log_normalizer). */
export function logNormalizer(kappa, d) {
  const nu = d / 2 - 1;
  const root = Math.sqrt(1 + (kappa / nu) ** 2);
  const correction = (3 / root - 5 / root ** 3) / 24;
  return nu * Math.log(nu) - nu * (root - Math.log1p(root)) + 0.5 * Math.log(2 * Math.PI * nu)
    + 0.5 * Math.log(root) - Math.log1p(correction / nu) - (nu + 1) * Math.log(2 * Math.PI);
}

/** Concentration from the mean resultant length (Banerjee et al.), capped (vmf.concentration). */
export function concentration(resultant, d, maximum = Infinity) {
  const r = Math.min(resultant, 1 - 1e-6);
  return Math.min((r * (d - r * r)) / (1 - r * r), maximum);
}

/** int8 rows (scaled to their largest coordinate) back to unit rows, as float32. */
export function dequantise(q, d) {
  const z = new Float32Array(q.length);
  for (let i = 0; i < q.length; i += d) {
    let s = 0;
    for (let j = 0; j < d; j++) { const v = q[i + j] / 127; z[i + j] = v; s += v * v; }
    const r = Math.sqrt(s);
    for (let j = 0; j < d; j++) z[i + j] /= r;
  }
  return z;
}

// --------------------------------------------------------------------------------------------- the summaries

/** Items of a node up to time `until` (inclusive), from the node's items in stream order. */
function upTo(items, times, until) {
  let hi = items.length;
  while (hi > 0 && times[items[hi - 1]] > until) hi--;
  return items.subarray(0, hi);
}

/** History.centre: unit centre of the items, weighted by recency relative to the last one. */
function centreOf(points, times, idx, d, rate) {
  const c = new Float64Array(d), last = times[idx[idx.length - 1]];
  for (const i of idx) {
    const w = Math.exp((times[i] - last) * rate), off = i * d;
    for (let j = 0; j < d; j++) c[j] += w * points[off + j];
  }
  let s = 0;
  for (let j = 0; j < d; j++) s += c[j] * c[j];
  const len = Math.max(Math.sqrt(s), 1e-12);
  for (let j = 0; j < d; j++) c[j] /= len;
  return c;
}

function dotRows(points, a, b, d) {
  let s = 0;
  const oa = a * d, ob = b * d;
  for (let j = 0; j < d; j++) s += points[oa + j] * points[ob + j];
  return s;
}

/** History.exemplars: the most central items, then the most diverse by maximal marginal relevance. */
export function exemplars(points, times, idx, d, rate, central, diverse, duplicate = 0.95) {
  const c = centreOf(points, times, idx, d, rate), m = idx.length;
  const relevance = new Float64Array(m);
  for (let a = 0; a < m; a++) {
    let s = 0;
    const off = idx[a] * d;
    for (let j = 0; j < d; j++) s += points[off + j] * c[j];
    relevance[a] = s;
  }
  const ranked = Array.from({ length: m }, (_, a) => a).sort((a, b) => relevance[b] - relevance[a] || a - b);
  const chosen = [];
  for (const a of ranked) {
    if (chosen.length === central) break;
    if (!chosen.length || Math.max(...chosen.map((b) => dotRows(points, idx[a], idx[b], d))) < duplicate) chosen.push(a);
  }
  const redundancy = new Float64Array(m).fill(-Infinity);
  for (const b of chosen) for (let a = 0; a < m; a++) redundancy[a] = Math.max(redundancy[a], dotRows(points, idx[a], idx[b], d));
  while (chosen.length < Math.min(central + diverse, m)) {
    let bestA = -1, bestScore = -Infinity;
    for (let a = 0; a < m; a++) {
      if (chosen.includes(a) || redundancy[a] >= duplicate) continue;
      const score = 0.5 * relevance[a] - 0.5 * redundancy[a];
      if (score > bestScore) { bestScore = score; bestA = a; }
    }
    if (bestA < 0) break;
    chosen.push(bestA);
    for (let a = 0; a < m; a++) redundancy[a] = Math.max(redundancy[a], dotRows(points, idx[a], idx[bestA], d));
  }
  return chosen.map((a) => idx[a]);
}

/**
 * What the explorer shows about a read stream, from its record alone (node and share of every item, the times nodes
 * left the memory). Per item: the concentration and drift of its node right after it (History.statistics: exact with
 * hard write; with soft write the slivers other items left in the node are missing). Per node: its dates, why it left,
 * size, colour rank and label item. `details(k)` adds, for one node, its exemplars every two weeks and the nearest
 * nodes when it received its last item; they are computed on demand, as they cost more than everything else.
 */
export function summarise(points, times, node, share, ended, cfg, top = 12) {
  const d = cfg.dim, n = times.length, rate = Math.LN2 / cfg.half_life;
  let K = 0;
  for (let i = 0; i < n; i++) if (node[i] + 1 > K) K = node[i] + 1;
  const counts = new Int32Array(K + 1);
  for (let i = 0; i < n; i++) counts[node[i] + 1]++;
  for (let k = 0; k < K; k++) counts[k + 1] += counts[k];
  const flat = new Int32Array(n), fill = counts.slice(0, K);
  for (let i = 0; i < n; i++) flat[fill[node[i]]++] = i;
  const itemsOf = (k) => flat.subarray(counts[k], counts[k + 1]);
  const endedAt = new Float64Array(K).fill(Infinity);
  for (const [k, t] of ended) if (k >= 0 && k < K) endedAt[k] = t;
  const first = new Float64Array(K), last = new Float64Array(K);
  for (let k = 0; k < K; k++) { const its = itemsOf(k); first[k] = times[its[0]]; last[k] = times[its[its.length - 1]]; }

  // One sweep in time order: each node's forgotten sum and mass, read after every group of items with equal time.
  const sum = new Float64Array(K * d), mass = new Float64Array(K), clock = new Float64Array(K).fill(NaN);
  const firstCentre = new Float64Array(K * d), centre = new Float64Array(d);
  const kappa = new Float64Array(n), drift = new Float64Array(n);
  for (let g = 0; g < n;) {
    let h = g;
    while (h < n && times[h] === times[g]) h++;
    const now = times[g], touched = new Set();
    for (let i = g; i < h; i++) {
      const k = node[i], off = i * d;
      const f = Number.isNaN(clock[k]) ? 0 : Math.exp(-(now - clock[k]) * rate);
      for (let j = 0; j < d; j++) sum[k * d + j] = sum[k * d + j] * f + share[i] * points[off + j];
      mass[k] = mass[k] * f + share[i];
      clock[k] = now;
      touched.add(k);
    }
    for (const k of touched) {
      let s = 0;
      for (let j = 0; j < d; j++) s += sum[k * d + j] * sum[k * d + j];
      const len = Math.sqrt(s), pseudo = cfg.prior_mass * Math.exp(-Math.max(now - first[k], 0) * rate);
      for (let j = 0; j < d; j++) centre[j] = sum[k * d + j] / Math.max(len, 1e-12);
      const kap = concentration(len / Math.max(mass[k] + pseudo, 1e-12), d, cfg.max_concentration);
      if (first[k] === now) firstCentre.set(centre, k * d);
      let cos = 0;
      for (let j = 0; j < d; j++) cos += centre[j] * firstCentre[k * d + j];
      for (let i = g; i < h; i++) if (node[i] === k) { kappa[i] = kap; drift[i] = cos; }
    }
    g = h;
  }

  const sizes = Array.from({ length: K }, (_, k) => counts[k + 1] - counts[k]);
  const byLength = Array.from({ length: K }, (_, k) => k).sort((a, b) => sizes[b] - sizes[a] || a - b);
  const palette = new Int32Array(K).fill(-1);
  byLength.slice(0, top).forEach((k, r) => { palette[k] = r; });
  const reason = [], label = [];
  for (let k = 0; k < K; k++) {
    const its = itemsOf(k);
    if (endedAt[k] === Infinity) reason.push('');
    else {
      let m = 0;
      for (const i of its) m += share[i] * Math.exp((times[i] - endedAt[k]) * rate);
      reason.push(cfg.expiry > 0 && m < cfg.expiry ? 'e' : 'x'); // expired, or evicted to make room
    }
    label.push(exemplars(points, times, its, d, rate, 1, 0)[0]);
  }

  /** Centre of node j at time t, from its items up to t (History.statistics), into `into`. */
  const centreAt = (j, t, into) => {
    into.fill(0);
    for (const i of itemsOf(j)) {
      if (times[i] > t) break;
      const w = share[i] * Math.exp(-(t - times[i]) * rate), off = i * d;
      for (let q = 0; q < d; q++) into[q] += w * points[off + q];
    }
    let s = 0;
    for (let q = 0; q < d; q++) s += into[q] * into[q];
    const len = Math.max(Math.sqrt(s), 1e-12);
    for (let q = 0; q < d; q++) into[q] /= len;
  };

  function details(k) {
    const its = itemsOf(k), t = Array.from(its, (i) => times[i]);
    let examples = [];
    if (its.length > 3) {
      let marks = [];
      for (let s = t[0]; s < t[t.length - 1]; s += 14 * 24) { let p = 0; while (p + 1 < t.length && t[p + 1] <= s) p++; marks.push(t[p]); }
      marks.push(t[t.length - 1]);
      marks = [...new Set(marks)].sort((a, b) => a - b);
      if (marks.length > 16) marks = [...new Set(Array.from({ length: 16 }, (_, q) => Math.round((q * (marks.length - 1)) / 15)))].map((q) => marks[q]);
      examples = marks.map((m) => {
        const idx = upTo(its, times, m);
        const central = exemplars(points, times, idx, d, rate, 3, 0);
        const both = exemplars(points, times, idx, d, rate, 3, 2);
        return [Math.round(m * 100) / 100, central, both.filter((i) => !central.includes(i))];
      });
    }
    const at = last[k], mine = new Float64Array(d), other = new Float64Array(d), scored = [];
    centreAt(k, at, mine);
    for (let j = 0; j < K; j++) {
      if (j === k || first[j] > at || endedAt[j] <= at) continue;
      centreAt(j, at, other);
      let cos = 0;
      for (let q = 0; q < d; q++) cos += other[q] * mine[q];
      scored.push([j, cos]);
    }
    scored.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
    return { examples, near: scored.slice(0, 5).map(([j, c]) => [j, Math.round(c * 100) / 100]) };
  }

  return {
    kappa, drift, details,
    nodes: { born: Array.from(first), ended: Array.from(endedAt, (e) => (e === Infinity ? null : e)), reason, size: sizes, label, top: Array.from(palette) },
  };
}
