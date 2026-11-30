"""Record, for tests/test_regression.py, the nodes Memory() and Memory.main() give on the test stream (tests/data):
1,277 Portal items, February and March 2022. Run after a deliberate change to the memory's behaviour.

  python scripts/regression_record.py   # rewrites the readings in tests/data/stream.json
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_regression import DATA, RECORD, points  # noqa: E402

from vmfstream import Memory  # noqa: E402


def main() -> None:
    z, t = points()
    for name, options in [("analytic", {}), ("main", dict(max_concentration=350.0, expiry=0.1, hard_write=True))]:
        memory = Memory(**options)
        node = memory.read(z, t, projected=True).node
        RECORD[name] = {"options": options, "born": int(node.max()) + 1, "alive": int(memory.active.sum()), "nodes": node.tolist()}
        print(name, RECORD[name]["born"], "born,", RECORD[name]["alive"], "alive")
    (DATA / "stream.json").write_text(json.dumps(RECORD, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
