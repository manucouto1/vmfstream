"""The memory explorer: a standalone page to follow a read stream day by day, inspect what the memory held and switch
between readings of the same stream with other hyperparameters."""

import base64
import gzip
import json
from collections.abc import Sequence
from datetime import datetime
from importlib.resources import files
from pathlib import Path

import numpy as np

from vmfstream.history import History
from vmfstream.memory import Memory
from vmfstream.viz.sphere import sphere_layout


def _pack(array: np.ndarray, dtype: str) -> dict:
    """An array as gzip-compressed, base64-encoded little-endian bytes, for the page to decode."""
    data = np.ascontiguousarray(array, dtype=np.dtype(dtype).newbyteorder("<")).tobytes()
    return {"dtype": dtype, "data": base64.b64encode(gzip.compress(data, mtime=0)).decode("ascii")}


def _pack_text(texts: list[str]) -> dict:
    data = json.dumps([" ".join(str(t).split()) for t in texts], ensure_ascii=False).encode("utf-8")
    return {"dtype": "json", "data": base64.b64encode(gzip.compress(data, mtime=0)).decode("ascii")}


def _preset(config: dict) -> str | None:
    """The name of the library's configuration this one is, if any."""
    for name, memory in (("Memory()", Memory(dim=config["dim"])), ("Memory.main()", Memory.main(dim=config["dim"]))):
        if config == memory.config():
            return name
    return None


def _reading(history: History) -> dict:
    reading = {
        "config": history.config, "preset": _preset(history.config), "births": int(history.node.max()) + 1,
        "node": _pack(history.node, "uint16" if history.node.max() < 65535 else "int32"),
        "share": None if history.config["hard_write"] else _pack(np.round(history.share * 65535), "uint16"),
        "surprise": _pack(np.clip(np.round(history.surprise * 10), -32767, 32767), "int16"),  # tenths of a nat
        "ended": {"node": _pack(sorted(history.ended), "int32"),
                  "time": _pack([history.ended[k] for k in sorted(history.ended)], "float64")},
    }
    if history.traced:
        reading["candidates"] = {"k": history.traced, "node": _pack(history.candidates.reshape(-1), "int32"),
                                 "advantage": _pack(history.advantage.reshape(-1), "float32"),
                                 "posterior": _pack(history.posterior.reshape(-1), "float32")}
    return reading


def explorer_html(history: History, path: str | Path, layout: np.ndarray | None = None, titles: list[str] | None = None,
                  start: datetime | None = None, initial_day: int = 0, top: int = 12,
                  title: str = "vmfstream memory explorer", variants: Sequence[History] = (),
                  home: str | None = None) -> Path:
    """Write a standalone page to follow a read stream day by day and inspect the memory.

    The page fills the window: the items on a 3-D sphere, fading with the memory's half-life,
    with the von Mises-Fisher density of each node; the mass of the largest nodes over the whole
    stream, with a day cursor; the rows of the memory on the chosen day, with the nodes born, fed
    and gone; and an inspector for any node (dates, mass, concentration and drift over its life,
    exemplars up to the chosen day, latest items, nearest nodes) or item (text, node, surprise
    and, if the history was read with ``candidates``, the options of its read).

    ``variants`` are other readings of the same stream with other hyperparameters (for example,
    one setting changed at a time). The page offers each hyperparameter that differs among the
    readings as a control with the values found, and switches to the reading that has the chosen
    value and differs least from the current one. Nothing is read in the browser: the readings
    are the library's. The page derives what it shows from each reading's record (node and share
    of every item) as :meth:`History.statistics`, :meth:`History.centre` and
    :meth:`History.exemplars` do, on the items' points stored at 8 bits per coordinate.

    Positions on the sphere come from :func:`sphere_layout`; the caps drawn there are refitted to
    those 3-D positions. Everything is in the file, compressed: the points take about ``n * d``
    bytes, each reading some 0.3 MB per 50,000 items. The page needs internet access for three.js.

    Args:
        history: The reading shown first, with times in hours.
        path: Where to write the HTML file.
        layout: Positions ``[n, 3]`` from :func:`sphere_layout`; computed if ``None``.
        titles: The text of each item, shown in the inspector and searchable.
        start: Date of time 0, to show dates instead of day numbers.
        initial_day: Day shown first, counted from the day of the first item.
        top: How many of the largest nodes get their own colour.
        title: Title of the page.
        variants: Readings of the same items at the same times with other hyperparameters.
        home: Address of a link shown in the page's bar (for example, back to the documentation).

    Returns:
        The path written.
    """
    for other in variants:
        if len(other) != len(history) or not np.array_equal(other.times, history.times):
            raise ValueError("every variant must read the same items at the same times")
    configs = [history.config] + [other.config for other in variants]
    if len({json.dumps(c, sort_keys=True) for c in configs}) < len(configs):
        raise ValueError("two readings have the same configuration")
    xyz = sphere_layout(history) if layout is None else np.asarray(layout)
    points = history.points.astype(np.float64)
    scale = np.maximum(np.abs(points).max(1, keepdims=True), 1e-12)
    data = {
        "title": title, "home": home, "start": None if start is None else start.timestamp(),
        "initial_day": int(initial_day), "top": int(top), "n": len(history), "dim": int(points.shape[1]),
        "times": _pack(history.times, "float64"), "layout": _pack(xyz, "float32"),
        "points": _pack(np.clip(np.round(points * 127 / scale), -127, 127), "int8"),
        "text": None if titles is None else _pack_text(titles),
        "readings": [_reading(h) for h in (history, *variants)],
    }
    root = files("vmfstream.viz").joinpath("templates")
    engine = root.joinpath("engine.js").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = (root.joinpath("explorer.html").read_text(encoding="utf-8")
            .replace("/*ENGINE*/", engine.replace("</", "<\\/"))
            .replace("/*DATA*/null", payload)
            .replace("__TITLE__", title.replace("&", "&amp;").replace("<", "&lt;")))
    path = Path(path)
    path.write_text(page, encoding="utf-8")
    return path
