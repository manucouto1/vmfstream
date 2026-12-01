"""The memory explorer: a standalone page to follow a read stream day by day, inspect what the memory held and switch
between readings of the same stream with other hyperparameters."""

import base64
import gzip
import json
from collections.abc import Callable, Sequence
from datetime import datetime
from importlib.resources import files
from pathlib import Path

import numpy as np

from vmfstream.history import History
from vmfstream.memory import Memory
from vmfstream.viz.sphere import sphere_layout
from vmfstream.words import tokenize

# The values the page offers for each setting when it can read on demand (serve); the docs' explorer reads them all.
GRID = {"half_life": [12.0, 24.0, 48.0, 96.0, 168.0], "max_concentration": [150.0, 250.0, 350.0, 500.0, 1000.0],
        "alpha": [1e-4, 1e-2, 1.0], "expiry": [0.0, 0.1, 0.5], "hard_write": [False, True]}

Pack = Callable[[object, str], dict]


def _bytes(value: object, dtype: str) -> bytes:
    """An array as little-endian bytes, or texts as UTF-8 JSON."""
    if dtype == "json":
        return json.dumps([" ".join(str(t).split()) for t in value], ensure_ascii=False).encode("utf-8")
    return np.ascontiguousarray(value, dtype=np.dtype(dtype).newbyteorder("<")).tobytes()


def _inline(value: object, dtype: str) -> dict:
    """Gzip-compressed and base64-encoded, for a page that carries its data."""
    return {"dtype": dtype, "data": base64.b64encode(gzip.compress(_bytes(value, dtype), mtime=0)).decode("ascii")}


def _presets(dim: int, parts: int = 0) -> dict:
    """The library's two configurations, by name, keeping the parts of the stream's readings (they change no
    assignment)."""
    return {"Memory()": Memory(dim=dim, parts=parts).config(), "Memory.main()": Memory.main(dim=dim, parts=parts).config()}


def _preset(config: dict) -> str | None:
    """The name of the library's configuration this one is, if any."""
    presets = _presets(config["dim"], config.get("parts", 0))
    return next((name for name, preset in presets.items() if preset == config), None)


def _reading(history: History, pack: Pack) -> dict:
    ended = sorted(history.ended)
    reading = {
        "config": history.config, "preset": _preset(history.config), "births": int(history.node.max()) + 1,
        "node": pack(history.node, "uint16" if history.node.max() < 65535 else "int32"),
        "share": None if history.config["hard_write"] else pack(np.round(history.share * 65535), "uint16"),
        "surprise": pack(np.clip(np.round(history.surprise * 10), -32767, 32767), "int16"),  # tenths of a nat
        "ended": {"node": pack(ended, "int32"), "time": pack([history.ended[k] for k in ended], "float64")},
    }
    if history.config.get("parts"):
        part, merges = history.part, history.merges
        reading["parts"] = {"part": pack(part, "int16" if part.max() < 32767 else "int32"),
                            "item": pack(merges[:, 0], "int32"), "node": pack(merges[:, 1], "int32"),
                            "absorbed": pack(merges[:, 2], "int32"), "keeper": pack(merges[:, 3], "int32")}
    if history.traced:
        reading["candidates"] = {"k": history.traced, "node": pack(history.candidates.reshape(-1), "int32"),
                                 "advantage": pack(history.advantage.reshape(-1), "float32"),
                                 "posterior": pack(history.posterior.reshape(-1), "float32")}
    return reading


def _check(history: History, variants: Sequence[History]) -> None:
    for other in variants:
        if len(other) != len(history) or not np.array_equal(other.times, history.times):
            raise ValueError("every variant must read the same items at the same times")
    configs = [history.config] + [other.config for other in variants]
    if len({json.dumps(c, sort_keys=True) for c in configs}) < len(configs):
        raise ValueError("two readings have the same configuration")


def _payload(history: History, variants: Sequence[History], layout: np.ndarray | None, titles: list[str] | None,
             start: datetime | None, initial_day: int, top: int, title: str, home: str | None, pack: Pack,
             server: dict | None = None) -> dict:
    """What the page needs: the items (times, sphere positions, points at 8 bits, texts) and every reading."""
    xyz = sphere_layout(history) if layout is None else np.asarray(layout)
    points = history.points.astype(np.float64)
    scale = np.maximum(np.abs(points).max(1, keepdims=True), 1e-12)
    words = None
    if titles is not None:  # the words of every text, for the c-TF-IDF labels of nodes and parts
        vocabulary, ids = tokenize(titles)
        offset = np.concatenate([[0], np.cumsum([len(i) for i in ids])])
        flat = np.concatenate(ids) if ids else np.zeros(0, np.int64)
        words = {"vocabulary": pack(vocabulary, "json"), "offset": pack(offset, "int32"),
                 "id": pack(flat, "uint16" if len(vocabulary) < 65535 else "int32")}
    return {
        "title": title, "home": home, "start": None if start is None else start.timestamp(),
        "initial_day": int(initial_day), "top": int(top), "n": len(history), "dim": int(points.shape[1]),
        "times": pack(history.times, "float64"), "layout": pack(xyz, "float32"),
        "points": pack(np.clip(np.round(points * 127 / scale), -127, 127), "int8"),
        "text": None if titles is None else pack(titles, "json"), "words": words,
        "readings": [_reading(h, pack) for h in (history, *variants)],
        "server": server,
    }


def _page(data: dict) -> str:
    """The page with its engine and data in place."""
    root = files("vmfstream.viz").joinpath("templates")
    engine = root.joinpath("engine.js").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    title = data["title"].replace("&", "&amp;").replace("<", "&lt;")
    return (root.joinpath("explorer.html").read_text(encoding="utf-8")
            .replace("/*ENGINE*/", engine.replace("</", "<\\/")).replace("/*DATA*/null", payload)
            .replace("__TITLE__", title))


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

    To explore without writing a file, and to read other settings on demand, see :func:`serve`.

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
    _check(history, variants)
    data = _payload(history, variants, layout, titles, start, initial_day, top, title, home, _inline)
    path = Path(path)
    path.write_text(_page(data), encoding="utf-8")
    return path
