"""The documentation's explorer: the Wikipedia Current Events Portal, 2016-2024 (CC BY-SA), read with the library's two
presets and with one setting changed at a time from each, every reading precomputed so the page switches instantly.

Reads .cache/examples/portal.npz (texts, hours, embeddings) and reference.npy (the development stream, for the
projection), written for the docs' examples, and the sphere layout cached by build_demo.py. Readings are cached in
.cache/explorer/. Run on the cluster (scripts/build_explorer.sh), or locally with patience.

The points are projected where the docs' examples run, before the readings: the principal directions change in their
last bits (about 1e-14) with the number of BLAS threads, and over 49,090 items that is enough to change assignments
under the soft write (projected in a 12-CPU Slurm job, Memory() opened 6,944 nodes instead of the docs' 7,075). With
the same points, the readings are the same whatever the threads.

  .venv/bin/python scripts/build_explorer.py --points    # outside Slurm: project into .cache/explorer/points.npz

  .venv/bin/python scripts/build_explorer.py [workers]   # writes docs/public/explorer/index.html
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from vmfstream import History, Memory
from vmfstream.viz import explorer_html, sphere_layout

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/explorer"
PRESETS = [Memory().config(), Memory.main().config()]
AXES = {"half_life": [12.0, 24.0, 48.0, 96.0, 168.0], "max_concentration": [150.0, 250.0, 350.0, 500.0, 1000.0],
        "alpha": [1e-4, 1e-2, 1.0], "expiry": [0.0, 0.1, 0.5], "hard_write": [False, True]}


def configurations() -> list[dict]:
    """The presets first, then every configuration one setting away from a preset, without repeats."""
    seen, out = set(), []
    for preset in PRESETS:
        for config in [preset] + [preset | {key: value} for key, values in AXES.items() for value in values]:
            key = json.dumps(config, sort_keys=True)
            if key not in seen:
                seen.add(key)
                out.append(config)
    return out


def name(config: dict) -> str:
    return "-".join(f"{k}={config[k]}" for k in sorted(AXES))


def read(config: dict) -> str:
    path = CACHE / f"{name(config)}.npz"
    if not path.exists():
        data = np.load(CACHE / "points.npz")
        traced = 3 if config in PRESETS else 0  # the options of every read, for the item inspector
        Memory(**config).read(data["points"], data["hours"], projected=True, candidates=traced).save(path)
    return str(path)


def main(workers: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    portal = np.load(ROOT / ".cache/examples/portal.npz", allow_pickle=True)
    start = datetime.fromisoformat(str(portal["start"])).replace(tzinfo=timezone.utc)
    if not (CACHE / "points.npz").exists():
        raise SystemExit("project the stream first, outside Slurm: build_explorer.py --points")
    configs = configurations()
    print(len(configs), "readings")
    with ProcessPoolExecutor(workers) as pool:
        paths = list(pool.map(read, configs))
    histories = [History.load(p) for p in paths]
    for config, history in zip(configs, histories):
        print(f"{name(config):70s} {history.node.max() + 1:6d} nodes born, {history.node.max() + 1 - len(history.ended):4d} in memory at the end")

    layout_path = ROOT / ".cache/demo/portal-layout.npy"
    layout = np.load(layout_path) if layout_path.exists() else sphere_layout(histories[0])
    day = (datetime(2022, 3, 3, tzinfo=timezone.utc) - start).days
    out = ROOT / "docs/public/explorer/index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    explorer_html(histories[0], out, layout=layout, titles=list(portal["texts"]), start=start, initial_day=day,
                  title="Wikipedia Current Events Portal, 2016–2024", variants=histories[1:], home="../index.html")
    print("written", out, f"{out.stat().st_size / 1e6:.1f} MB")


def project() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    portal = np.load(ROOT / ".cache/examples/portal.npz", allow_pickle=True)
    memory = Memory().fit_projection(np.load(ROOT / ".cache/examples/reference.npy"))
    np.savez(CACHE / "points.npz", points=memory.project(portal["embeddings"]), hours=portal["hours"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--points"]:
        project()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
