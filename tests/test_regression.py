"""Regression on real data: 1,277 Portal items (tests/data, February and March 2022), read with the analytic and main
configurations, against the assignment recorded in tests/data/stream.json.

Node ids under soft write are sensitive to floating-point rounding, which differs across platforms and numpy builds,
so the test asks for near-identical clusterings rather than equal arrays: a behavioural change moves far more items.
Regenerate the record (after a deliberate change) with scripts/regression_record.py.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from vmfstream import Memory
from vmfstream.metrics import bcubed

DATA = Path(__file__).parent / "data"
RECORD = json.loads((DATA / "stream.json").read_text(encoding="utf-8"))


def points() -> tuple[np.ndarray, np.ndarray]:
    """The stream's unit points (int8 rows scaled back to unit length) and hours."""
    q = np.frombuffer((DATA / "stream.bin").read_bytes(), dtype=np.int8).reshape(-1, RECORD["dim"])
    z = q.astype(np.float64) / 127
    return z / np.linalg.norm(z, axis=1, keepdims=True), np.asarray(RECORD["hours"], dtype=np.float64)


@pytest.mark.parametrize("name", ["analytic", "main"])
def test_assignment_is_unchanged(name):
    z, t = points()
    record = RECORD[name]
    memory = Memory(**record["options"])
    node = memory.read(z, t, projected=True).node
    _, _, f1 = bcubed(np.asarray(record["nodes"]), node)
    assert f1 > 0.99, f"B3 F1 against the recorded assignment {f1:.4f}"
    assert abs(len(np.unique(node)) - record["born"]) <= 0.02 * record["born"]
    assert abs(int(memory.active.sum()) - record["alive"]) <= max(2, 0.02 * record["alive"])
