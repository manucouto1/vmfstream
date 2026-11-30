"""Data for the docs' playground: two months of the Wikipedia Current Events Portal (CC BY-SA), February and March
2022, projected as in build_demo.py (PCA fitted on the development stream), quantised to int8.

Writes docs/public/demo/playground.bin (int8 points, [n, d], row-major) and playground.json (times, texts, Portal story
headings, which describe nodes but are not scored against), and .cache/playground-reference.json: the nodes Python's Memory gives on the same dequantised points, for
scripts/check_playground.mjs, plus a few settings measured for the playground page. Run from the research environment:

  PYTHONPATH=/path/to/vmfstream/src:. .venv/bin/python /path/to/vmfstream/scripts/build_playground.py
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from engrama.cli import EncodedStreams, read_stories
from vmfstream import Memory
from vmfstream.metrics import bcubed

ROOT = Path(__file__).resolve().parents[1]
FIRST, LAST = "2022-02-01", "2022-04-01"  # LAST excluded


def dequantise(q: np.ndarray) -> np.ndarray:
    """The points the browser reads: int8 / 127, scaled back to unit length (the same operations as memory.ts)."""
    z = q.astype(np.float64) / 127
    return z / np.sqrt((z * z).sum(1, keepdims=True))


def main() -> None:
    portal = EncodedStreams(Path("runs/cache/portal-sbert.pt"))
    embeddings, times, stories = portal[0]
    stream, names, start = read_stories(portal.source)
    start = datetime.fromtimestamp(float(start), timezone.utc)
    hours = lambda day: (datetime.fromisoformat(day).replace(tzinfo=timezone.utc) - start).total_seconds() / 3600
    times = times.numpy()
    keep = np.flatnonzero((times >= hours(FIRST)) & (times < hours(LAST)))

    reference = EncodedStreams(Path("runs/cache/newsfeed-eng2015-sbert.pt"))[0][0].numpy()
    memory = Memory().fit_projection(reference)
    points = memory.project(embeddings.numpy()[keep])
    q = np.clip(np.round(points * 127 / np.abs(points).max(1, keepdims=True)), -127, 127).astype(np.int8)
    z = dequantise(q)
    t = times[keep] - times[keep[0]]

    # The Portal's own hierarchy (war > campaign > battle): the outermost heading above each item, or, for an item
    # with no heading, its category and first words, alone. Shown to describe nodes; not scored against.
    raw = json.loads(Path(portal.source.partition(":")[2]).read_text())
    ids = list(raw["path"])
    heading = [(raw["path"][ids[i]] or raw["story"][ids[i]]).split(" > ")[0] for i in keep]
    story = np.array([names[s] for s in stories.numpy()[keep]])
    local = {h: i for i, h in enumerate(dict.fromkeys(heading))}
    texts = [" ".join((stream["titles"][i] + " " + stream["texts"][i]).split()) for i in keep]

    out = ROOT / "docs/public/demo"
    (out / "playground.bin").write_bytes(q.tobytes())
    (out / "playground.json").write_text(json.dumps({
        "source": "Wikipedia Current Events Portal (CC BY-SA)", "first": FIRST, "last": "2022-03-31",
        "n": len(keep), "dim": q.shape[1], "hours": t.tolist(), "texts": texts,
        "heading": [local[h] for h in heading], "headings": list(local)}, ensure_ascii=False, separators=(",", ":")))

    settings = {
        "analytic": dict(),
        "main": dict(max_concentration=350.0, expiry=0.1, hard_write=True),
        "cap 150": dict(max_concentration=150.0), "cap 250": dict(max_concentration=250.0),
        "cap 1000": dict(max_concentration=1000.0),
        "half-life 6": dict(half_life=6.0), "half-life 720": dict(half_life=720.0),
        "alpha 1e-4": dict(alpha=1e-4), "alpha 1": dict(alpha=1.0),
        "expiry 0.1": dict(expiry=0.1), "hard write": dict(hard_write=True),
    }
    measured = {}
    for name, options in settings.items():
        m = Memory(**options)
        history = m.read(z, t, projected=True)
        sizes = np.bincount(history.node)
        p, r, f1 = bcubed(story, history.node)  # against the deepest heading, for the record only
        measured[name] = {"options": options, "nodes": history.node.tolist() if name in ("analytic", "main") else None,
                          "born": int(len(sizes)), "alive": int(m.active.sum()), "largest": np.sort(sizes)[::-1][:5].tolist(),
                          "singletons": int((sizes == 1).sum()), "b3": [round(p, 4), round(r, 4), round(f1, 4)]}
        print(f"{name:14s} born {len(sizes):4d} alive {m.active.sum():3d} largest {np.sort(sizes)[::-1][:5].tolist()} "
              f"singletons {(sizes == 1).sum():4d} B3 {p:.3f} {r:.3f} {f1:.3f}")
    (ROOT / ".cache").mkdir(exist_ok=True)
    (ROOT / ".cache/playground-reference.json").write_text(json.dumps(measured))
    print(len(keep), "items;", len(local), "outer headings;", len(set(story)), "deepest headings")
    print("bytes:", (out / "playground.bin").stat().st_size, (out / "playground.json").stat().st_size)


if __name__ == "__main__":
    main()
