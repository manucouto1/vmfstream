"""The explorer page: what it carries for each reading, and the readings it refuses."""

import base64
import gzip
import json

import numpy as np
import pytest
from test_regression import points

from vmfstream import Memory
from vmfstream.viz import explorer_html


def unpack(p: dict) -> np.ndarray:
    return np.frombuffer(gzip.decompress(base64.b64decode(p["data"])), dtype=np.dtype(p["dtype"]).newbyteorder("<"))


def payload(path) -> dict:
    page = path.read_text(encoding="utf-8")
    start = page.index("const DATA = ") + len("const DATA = ")
    return json.loads(page[start : page.index(";\n", start)].replace("<\\/", "</"))


@pytest.fixture(scope="module")
def stream():
    z, t = points()
    z, t = z[:300], t[:300]
    layout = np.random.default_rng(0).normal(size=(len(t), 3))
    return z, t, layout / np.linalg.norm(layout, axis=1, keepdims=True)


def test_readings_round_trip(stream, tmp_path):
    z, t, layout = stream
    soft = Memory().read(z, t, projected=True, candidates=3)
    hard = Memory.main().read(z, t, projected=True)
    short = Memory(half_life=12.0).read(z, t, projected=True)
    path = explorer_html(soft, tmp_path / "e.html", layout=layout, titles=[f"item {i} </script>" for i in range(len(t))],
                         variants=[hard, short], title="A <test>")
    page = path.read_text(encoding="utf-8")
    assert "<title>A &lt;test></title>" in page and "/*ENGINE*/" not in page and "export function summarise" in page
    data = payload(path)
    assert data["n"] == len(t) and data["dim"] == soft.points.shape[1]
    assert np.array_equal(unpack(data["times"]), soft.times)
    assert [r["preset"] for r in data["readings"]] == ["Memory()", "Memory.main()", None]
    for reading, history in zip(data["readings"], [soft, hard, short]):
        assert reading["config"] == history.config
        assert np.array_equal(unpack(reading["node"]), history.node)
        assert reading["births"] == history.node.max() + 1
        ended = dict(zip(unpack(reading["ended"]["node"]).tolist(), unpack(reading["ended"]["time"]).tolist()))
        assert ended == history.ended
        if history.config["hard_write"]:
            assert reading["share"] is None
        else:
            assert np.allclose(unpack(reading["share"]) / 65535, history.share, atol=1e-4)
        assert np.allclose(unpack(reading["surprise"]) / 10, history.surprise, atol=0.051)
    assert data["readings"][0]["candidates"]["k"] == 3 and "candidates" not in data["readings"][1]
    assert np.array_equal(unpack(data["readings"][0]["candidates"]["node"]), soft.candidates.reshape(-1))
    # every row of points keeps its direction at 8 bits
    q = unpack(data["points"]).reshape(len(t), -1).astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    assert np.min(np.sum(q * soft.points, axis=1)) > 0.999


def test_refuses_mismatched_readings(stream, tmp_path):
    z, t, layout = stream
    base = Memory().read(z, t, projected=True)
    with pytest.raises(ValueError, match="same items"):
        explorer_html(base, tmp_path / "e.html", layout=layout, variants=[Memory().read(z[:-1], t[:-1], projected=True)])
    with pytest.raises(ValueError, match="same configuration"):
        explorer_html(base, tmp_path / "e.html", layout=layout, variants=[Memory().read(z, t, projected=True)])
