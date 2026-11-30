// The same formulas as src/vmfstream/vmf.py, for the interactive pages.
export const D = 256;

function logFactorial(n: number): number {
  let s = 0;
  for (let k = 2; k <= n; k++) s += Math.log(k);
  return s;
}

export function logUniform(d = D): number {
  // log Gamma(d/2) for even d is log((d/2 - 1)!)
  return logFactorial(d / 2 - 1) - Math.log(2) - (d / 2) * Math.log(Math.PI);
}

export function logNormalizer(kappa: number, d = D): number {
  const nu = d / 2 - 1;
  const root = Math.sqrt(1 + (kappa / nu) ** 2);
  const correction = (3 / root - 5 / root ** 3) / 24;
  return (
    nu * Math.log(nu) - nu * (root - Math.log1p(root)) + 0.5 * Math.log(2 * Math.PI * nu) +
    0.5 * Math.log(root) - Math.log1p(correction / nu) - (nu + 1) * Math.log(2 * Math.PI)
  );
}

export function concentration(resultant: number, d = D, maximum = Infinity): number {
  const r = Math.min(resultant, 1 - 1e-6);
  return Math.min((r * (d - r * r)) / (1 - r * r), maximum);
}

export const fmt = (x: number, n = 2) => x.toLocaleString('en-GB', { minimumFractionDigits: n, maximumFractionDigits: n });
