"""The Python reference for the explorer's summaries, for scripts/check_engine.mjs.

Reads the test stream (tests/data: 1,277 Portal items, February and March 2022) with two configurations and writes,
for each, the record and what History.statistics, History.centre and History.exemplars give: per item the
concentration and drift of its node after it, per node its label item, exemplars every two weeks and nearest nodes.
The explorer's JavaScript engine (src/vmfstream/viz/templates/engine.js) must give the same.

  python scripts/engine_reference.py   # writes .cache/engine-reference.json
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

from vmfstream import History, Memory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_regression import points  # noqa: E402


def _num(values, digits: int) -> list:
    """Rounded numbers for JSON: integers without a decimal point, ``None`` for nan and infinities."""
    out = []
    for v in np.round(np.asarray(values, dtype=np.float64), digits).tolist():
        out.append(None if not math.isfinite(v) else int(v) if v.is_integer() else v)
    return out


def summaries(history: History, top: int):
    """Per-item statistics after each write and per-node summaries, recomputed from the record."""
    n, rate = len(history), math.log(2) / history.half_life
    idents = np.arange(int(history.node.max()) + 1)
    kappa, drift = np.zeros(n), np.zeros(n)
    centre = np.zeros((n, history.points.shape[1]), dtype=np.float32)
    items = [history.items(int(k)) for k in idents]
    for k, idx in zip(idents, items):
        when = np.unique(history.times[idx])
        _, kap, cen = history.statistics(int(k), when)
        at = np.searchsorted(when, history.times[idx])
        kappa[idx], centre[idx], drift[idx] = kap[at], cen[at], cen[at] @ cen[0]

    born = np.array([history.times[idx[0]] for idx in items])
    ended = np.array([history.ended.get(int(k), np.inf) for k in idents])
    last = np.array([history.times[idx[-1]] for idx in items])
    expiry = history.config.get("expiry", 0.0)
    reason = []
    for k, idx in zip(idents, items):
        if not np.isfinite(ended[k]):
            reason.append("")
            continue
        mass = (history.share[idx] * np.exp((history.times[idx] - ended[k]) * rate)).sum()
        reason.append("e" if expiry > 0 and mass < expiry else "x")  # expired, or evicted to make room

    near = []
    for k in idents:
        others = np.flatnonzero((born <= last[k]) & (ended > last[k]) & (idents != k))
        rows = []
        for j in others:
            p = np.searchsorted(history.times[items[j]], last[k], side="right") - 1
            rows.append(centre[items[j][p]])
        if not rows:
            near.append([])
            continue
        cos = np.stack(rows) @ centre[items[k][-1]]
        order = np.argsort(-cos)[:5]
        near.append([[int(others[i]), round(float(cos[i]), 2)] for i in order])

    examples, label = [], []
    for k, idx in zip(idents, items):
        label.append(int(history.exemplars(int(k), central=1, diverse=0)[0]))
        if len(idx) <= 3:
            examples.append([])
            continue
        t = history.times[idx]
        marks = np.unique(np.append(t[np.searchsorted(t, np.arange(t[0], t[-1], 14 * 24.0), side="right") - 1], t[-1]))
        if len(marks) > 16:
            marks = marks[np.unique(np.linspace(0, len(marks) - 1, 16).round().astype(int))]
        rows = []
        for m in marks:
            central = history.exemplars(int(k), central=3, diverse=0, until=m)
            both = history.exemplars(int(k), central=3, diverse=2, until=m)
            rows.append([_num([m], 2)[0], central.tolist(), [int(i) for i in both if i not in set(central.tolist())]])
        examples.append(rows)

    sizes = np.array([len(idx) for idx in items])
    palette = {int(k): r for r, k in enumerate(np.argsort(-sizes, kind="stable")[:top])}
    nodes = {"born": _num(born, 2), "ended": _num(ended, 2), "reason": reason, "size": sizes.tolist(), "label": label,
             "top": [palette.get(int(k), -1) for k in idents], "examples": examples, "near": near}
    return kappa, drift, nodes


def main() -> None:
    z, t = points()
    out = {}
    for name, options in [("soft", {}), ("main", dict(max_concentration=350.0, expiry=0.1, hard_write=True))]:
        history = Memory(**options).read(z, t, projected=True)
        kappa, drift, nodes = summaries(history, 12)
        out[name] = {"config": history.config, "node": history.node.tolist(), "share": history.share.tolist(),
                     "ended": [[int(k), float(v)] for k, v in history.ended.items()],
                     "kappa": kappa.tolist(), "drift": drift.tolist(), "nodes": nodes}
    (ROOT / ".cache").mkdir(exist_ok=True)
    (ROOT / ".cache/engine-reference.json").write_text(json.dumps(out), encoding="utf-8")
    print({name: len(entry["nodes"]["size"]) for name, entry in out.items()}, "nodes")


if __name__ == "__main__":
    main()
