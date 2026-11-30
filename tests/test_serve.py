"""The explorer service: the data it serves, and the readings it makes on demand with the library."""

import json
import urllib.error
import urllib.request

import numpy as np
import pytest
from test_explorer import payload
from test_regression import points

from vmfstream import Memory
from vmfstream.viz import serve


@pytest.fixture(scope="module")
def running(tmp_path_factory):
    z, t = points()
    z, t = z[:300], t[:300]
    layout = np.random.default_rng(0).normal(size=(len(t), 3))
    history = Memory().read(z, t, projected=True)
    cache = tmp_path_factory.mktemp("readings")
    explorer = serve(history, points=z, titles=[f"item {i}" for i in range(len(t))], layout=layout, port=0,
                     open_browser=False, block=False, cache=cache)
    yield explorer, z, t, cache
    explorer.stop()


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read()


def post(url: str, body: object) -> dict:
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def blob(explorer, ref: dict) -> np.ndarray:
    return np.frombuffer(get(explorer.url + ref["url"]), dtype=np.dtype(ref["dtype"]).newbyteorder("<"))


def test_serves_the_page_and_its_data(running, tmp_path):
    explorer, _, t, _ = running
    page = tmp_path / "page.html"
    page.write_bytes(get(explorer.url))
    data = payload(page)
    assert data["server"]["grid"]["half_life"] == [12.0, 24.0, 48.0, 96.0, 168.0]
    assert set(data["server"]["presets"]) == {"Memory()", "Memory.main()"}
    assert np.array_equal(blob(explorer, data["times"]), t)
    assert np.array_equal(blob(explorer, data["readings"][0]["node"]), explorer.readings[0].node)
    assert json.loads(get(explorer.url + data["text"]["url"]))[:2] == ["item 0", "item 1"]


def test_reads_on_demand_as_the_library_does(running):
    explorer, z, t, cache = running
    reading = post(explorer.url + "read", {"half_life": 12.0, "hard_write": True})
    expected = Memory(half_life=12.0, hard_write=True).read(z, t, projected=True)
    assert reading["config"] == expected.config and reading["share"] is None
    assert np.array_equal(blob(explorer, reading["node"]), expected.node)
    assert len(explorer.readings) == 2 and len(list(cache.glob("*.npz"))) == 1
    again = post(explorer.url + "read", {"hard_write": True, "half_life": 12})  # the same configuration
    assert again["config"] == reading["config"] and len(explorer.readings) == 2
    preset = post(explorer.url + "read", Memory.main(dim=z.shape[1]).config())  # as the page sends a preset
    assert preset["preset"] == "Memory.main()"


@pytest.mark.parametrize("body", [{"dim": 3}, {"colour": 1}, {"half_life": -1}, {"hard_write": 1}, {"alpha": "x"}, [1]])
def test_refuses_bad_settings(running, body):
    explorer = running[0]
    with pytest.raises(urllib.error.HTTPError) as err:
        post(explorer.url + "read", body)
    assert err.value.code == 400


def test_refuses_points_of_another_stream():
    z, t = points()
    history = Memory().read(z[:50], t[:50], projected=True)
    with pytest.raises(ValueError, match="points"):
        serve(history, points=z[1:51], layout=np.ones((50, 3)), port=0, open_browser=False, block=False)
