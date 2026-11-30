"""The memory explorer: a standalone page to follow a read stream day by day and inspect what the memory held."""

import json
import math
from datetime import datetime
from importlib.resources import files
from pathlib import Path

import numpy as np

from vmfstream.history import History
from vmfstream.viz.sphere import sphere_layout


def _num(values, digits: int) -> list:
    """Rounded numbers for JSON: integers without a decimal point, ``None`` for nan and infinities."""
    out = []
    for v in np.round(np.asarray(values, dtype=np.float64), digits).tolist():
        out.append(None if not math.isfinite(v) else int(v) if v.is_integer() else v)
    return out


def _nodes(history: History, top: int):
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


def explorer_html(history: History, path: str | Path, layout: np.ndarray | None = None, titles: list[str] | None = None,
                  start: datetime | None = None, initial_day: int = 0, top: int = 12,
                  title: str = "vmfstream memory explorer") -> Path:
    """Write a standalone page to follow a read stream day by day and inspect the memory.

    The page shows, for the chosen day, the items on a 3-D sphere fading with the memory's
    half-life and the von Mises-Fisher density of each node; the mass of the largest nodes over
    the whole stream, with a day cursor; the rows of the memory on that day, with the nodes born,
    fed and gone; and an inspector for any node (its dates, mass, concentration and drift over its
    life, exemplars up to the chosen day, latest items, nearest nodes) or item (its text, node,
    surprise and, if the history was read with ``candidates``, the options of its read).

    Concentration and drift are recomputed from the history with :meth:`History.statistics`, in
    the memory's ``d`` dimensions. Positions on the sphere come from :func:`sphere_layout`; the
    caps drawn there are refitted to those 3-D positions. The page needs internet access for
    three.js.

    Args:
        history: The history of a stream, read with times in hours.
        path: Where to write the HTML file.
        layout: Positions ``[n, 3]`` from :func:`sphere_layout`; computed if ``None``.
        titles: The text of each item, shown in the inspector and searchable.
        start: Date of time 0, to show dates instead of day numbers.
        initial_day: Day shown first, counted from the day of the first item.
        top: How many of the largest nodes get their own colour.
        title: Title of the page.

    Returns:
        The path written.
    """
    xyz = sphere_layout(history) if layout is None else np.asarray(layout)
    kappa, drift, nodes = _nodes(history, top)
    items = {
        "t": _num(history.times, 2), "x": _num(xyz[:, 0], 3), "y": _num(xyz[:, 1], 3), "z": _num(xyz[:, 2], 3),
        "node": history.node.tolist(), "share": _num(history.share, 2), "surprise": _num(history.surprise, 1),
        "kappa": _num(kappa, 0), "drift": _num(drift, 2),
    }
    if history.traced:
        items["candidates"] = history.candidates.reshape(-1).tolist()
        items["advantage"] = _num(history.advantage.reshape(-1), 1)
        items["posterior"] = _num(history.posterior.reshape(-1), 3)
    data = {"title": title, "config": history.config, "traced": history.traced,
            "start": None if start is None else start.timestamp(), "initial_day": int(initial_day),
            "items": items, "nodes": nodes,
            "text": None if titles is None else [" ".join(str(t).split()) for t in titles]}
    template = files("vmfstream.viz").joinpath("templates/explorer.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = template.replace("/*DATA*/null", payload).replace("__TITLE__", title)
    path = Path(path)
    path.write_text(page, encoding="utf-8")
    return path
