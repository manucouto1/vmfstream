// The vMF formulas of src/vmfstream/vmf.py, for the interactive pages.
export const D = 256;

// One implementation of the formulas, shared with the explorer: src/vmfstream/viz/templates/engine.js.
// @ts-expect-error: a plain JavaScript module
import * as engine from '../../../src/vmfstream/viz/templates/engine.js';

export const logUniform = (d = D): number => engine.logUniform(d);
export const logNormalizer = (kappa: number, d = D): number => engine.logNormalizer(kappa, d);
export const concentration = (resultant: number, d = D, maximum = Infinity): number => engine.concentration(resultant, d, maximum);

export const fmt = (x: number, n = 2) => x.toLocaleString('en-GB', { minimumFractionDigits: n, maximumFractionDigits: n });
