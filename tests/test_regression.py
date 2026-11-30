"""Regression on real data: the playground's 1,277 Portal items (docs/public/demo), read with the analytic and main
configurations, against the assignment recorded in tests/data/playground-nodes.json.

Node ids under soft write are sensitive to floating-point rounding, which differs across platforms and numpy builds,
so the test asks for near-identical clusterings rather than equal arrays: a behavioural change moves far more items.
Regenerate the record (after a deliberate change) with scripts/playground_reference.py.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from vmfstream import Memory
from vmfstream.metrics import bcubed

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "docs/public/demo"
RECORD = json.loads((Path(__file__).parent / "data/playground-nodes.json").read_text(encoding="utf-8"))

pytestmark = pytest.mark.skipif(not (DEMO / "playground.bin").exists(), reason="needs the repository's docs data")


def points() -> tuple[np.ndarray, np.ndarray]:
    meta = json.loads((DEMO / "playground.json").read_text(encoding="utf-8"))
    q = np.frombuffer((DEMO / "playground.bin").read_bytes(), dtype=np.int8).reshape(-1, meta["dim"])
    z = q.astype(np.float64) / 127
    return z / np.linalg.norm(z, axis=1, keepdims=True), np.asarray(meta["hours"], dtype=np.float64)


@pytest.mark.parametrize("name", ["analytic", "main"])
def test_playground_assignment_is_unchanged(name):
    z, t = points()
    record = RECORD[name]
    memory = Memory(**record["options"])
    node = memory.read(z, t, projected=True).node
    _, _, f1 = bcubed(np.asarray(record["nodes"]), node)
    assert f1 > 0.99, f"B3 F1 against the recorded assignment {f1:.4f}"
    assert abs(len(np.unique(node)) - record["born"]) <= 0.02 * record["born"]
    assert abs(int(memory.active.sum()) - record["alive"]) <= max(2, 0.02 * record["alive"])
