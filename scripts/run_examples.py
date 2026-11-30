"""Run the documentation's code cells and record their real output.

Each file in docs/examples/ is a page's worth of cells, separated by ``# %% name`` lines (``# %% name hidden``
runs without being shown). A file runs top to bottom in one namespace, in a working directory where the example
data are linked, like a notebook: printed text is captured, and if a cell ends with an expression its value is
shown as Jupyter would. Figures a cell writes (.svg, .png) are copied to docs/public/examples/<page>/.
The result goes to docs/src/data/examples/<page>.json, which the Cell component renders.

  .venv/bin/python scripts/run_examples.py [page ...]

The data (portal.npz, reference.npy, benchmark.npz) live in .cache/examples; the docs' "Example data" section says how they were made.
"""

import ast
import contextlib
import io
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCES, DATA = ROOT / "docs/examples", ROOT / ".cache/examples"
OUT_JSON, OUT_FILES = ROOT / "docs/src/data/examples", ROOT / "docs/public/examples"
HEADER = re.compile(r"^# %% (\S+)( hidden)?\s*$")


def cells(text: str) -> list[dict]:
    found = []
    for line in text.splitlines():
        match = HEADER.match(line)
        if match:
            found.append({"name": match.group(1), "hidden": bool(match.group(2)), "lines": []})
        elif found:
            found[-1]["lines"].append(line)
    for cell in found:
        cell["code"] = "\n".join(cell.pop("lines")).strip("\n")
    return found


def run(code: str, namespace: dict) -> str:
    tree = ast.parse(code)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        exec(compile(tree, "<cell>", "exec"), namespace)
        if last is not None:
            value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), namespace)
            if value is not None:
                print(repr(value))
    return buffer.getvalue().rstrip()


def page(name: str) -> None:
    work = DATA / "run" / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    for data in DATA.iterdir():
        if data.is_file():
            (work / data.name).symlink_to(data)
    files_out = OUT_FILES / name
    shutil.rmtree(files_out, ignore_errors=True)
    namespace = {"__name__": "__main__"}
    result = {}
    previous = os.getcwd()
    os.chdir(work)
    try:
        for cell in cells((SOURCES / f"{name}.py").read_text()):
            before = {p: p.stat().st_mtime for p in work.iterdir()}
            start = time.perf_counter()
            try:
                output = run(cell["code"], namespace)
            except Exception:
                print(f"{name}/{cell['name']} failed:\n{cell['code']}\n", file=sys.stderr)
                traceback.print_exc()
                raise SystemExit(1) from None
            seconds = time.perf_counter() - start
            written = []
            for p in sorted(work.iterdir()):
                if p.suffix in (".svg", ".png") and before.get(p) != p.stat().st_mtime:
                    files_out.mkdir(parents=True, exist_ok=True)
                    if p.suffix == ".svg":  # hosts may refuse XML with a DTD
                        (files_out / p.name).write_text(re.sub(r"<!DOCTYPE[^>]*>\s*", "", p.read_text(), count=1))
                    else:
                        shutil.copy2(p, files_out / p.name)
                    written.append(p.name)
            if not cell["hidden"]:
                result[cell["name"]] = {"code": cell["code"], "output": output, "files": written, "seconds": round(seconds, 2)}
            print(f"{name}/{cell['name']}: {seconds:.1f} s", flush=True)
    finally:
        os.chdir(previous)
    OUT_JSON.mkdir(parents=True, exist_ok=True)
    (OUT_JSON / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=88, threshold=20, edgeitems=3)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import matplotlib

    matplotlib.use("Agg")
    for name in sys.argv[1:] or sorted(p.stem for p in SOURCES.glob("*.py")):
        page(name)
