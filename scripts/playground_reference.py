"""What Python's Memory gives on the playground's points, for scripts/check_playground.mjs: the node of every item in
the analytic and main configurations, and births and nodes alive in a few other settings. Reads only the committed
docs/public/demo/playground.bin and playground.json, so it runs anywhere (CI included).

  python scripts/playground_reference.py   # writes .cache/playground-reference.json
"""

import json
from pathlib import Path

import numpy as np

from vmfstream import Memory

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {
    "analytic": dict(),
    "main": dict(max_concentration=350.0, expiry=0.1, hard_write=True),
    "cap 150": dict(max_concentration=150.0), "cap 250": dict(max_concentration=250.0),
    "cap 1000": dict(max_concentration=1000.0),
    "half-life 6": dict(half_life=6.0), "half-life 720": dict(half_life=720.0),
    "alpha 1e-4": dict(alpha=1e-4), "alpha 1": dict(alpha=1.0),
    "expiry 0.1": dict(expiry=0.1), "hard write": dict(hard_write=True),
}


def dequantise(q: np.ndarray) -> np.ndarray:
    """The points the browser reads: int8 / 127, scaled back to unit length (the same operations as memory.ts)."""
    z = q.astype(np.float64) / 127
    return z / np.sqrt((z * z).sum(1, keepdims=True))


def load() -> tuple[np.ndarray, np.ndarray]:
    """The playground's points and hours."""
    meta = json.loads((ROOT / "docs/public/demo/playground.json").read_text(encoding="utf-8"))
    q = np.frombuffer((ROOT / "docs/public/demo/playground.bin").read_bytes(), dtype=np.int8).reshape(-1, meta["dim"])
    return dequantise(q), np.asarray(meta["hours"], dtype=np.float64)


def measure(z: np.ndarray, t: np.ndarray) -> dict:
    measured = {}
    for name, options in SETTINGS.items():
        memory = Memory(**options)
        history = memory.read(z, t, projected=True)
        sizes = np.bincount(history.node)
        measured[name] = {"options": options, "nodes": history.node.tolist() if name in ("analytic", "main") else None,
                          "born": len(sizes), "alive": int(memory.active.sum()),
                          "largest": np.sort(sizes)[::-1][:5].tolist(), "singletons": int((sizes == 1).sum())}
    return measured


def main() -> None:
    measured = measure(*load())
    (ROOT / ".cache").mkdir(exist_ok=True)
    (ROOT / ".cache/playground-reference.json").write_text(json.dumps(measured), encoding="utf-8")
    for name, entry in measured.items():
        print(f"{name:14s} born {entry['born']:4d} alive {entry['alive']:3d} largest {entry['largest']}")


if __name__ == "__main__":
    main()
