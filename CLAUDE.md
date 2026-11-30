# vmfstream

The library extracted from the research repository `engrama` (`/mnt/cluster/projects/engrama`): the vMF memory, its
projection, history, metrics, encoder and viewers. Private repository `manucouto1/vmfstream`; author Manuel Couto
Pintos only; Apache-2.0 (`LICENSE`, `NOTICE`, `CITATION.cff`).

## Branches and releases

- `main`: sources. Every push and pull request runs `.github/workflows/ci.yml`: ruff, pytest on Python 3.10–3.14
  (Linux) plus macOS and Windows, the lowest dependency versions allowed, the built package tested outside the source
  tree, and the docs build with the playground check.
- `doc`: orphan branch with the built site only. `scripts/publish_docs.sh --push` regenerates it; the branch carries
  `.github/workflows/pages.yml` (copied from `.github/doc-branch/`), so each push deploys GitHub Pages.
- Releases: bump `__version__` in `src/vmfstream/__init__.py`, merge to `main`, tag `vX.Y.Z` (or `vX.Y.ZrcN`) on that
  commit and push the tag. `.github/workflows/release.yml` runs CI, checks the tag (`scripts/check_version.py`),
  publishes the CI artifact to TestPyPI, installs and tests it from there, then PyPI (final versions only) and a GitHub
  release. conda-forge follows PyPI through its feedstock (`conda/README.md`).
- Never push tags or publish without the user's word. Commits end with the session attribution line.

## Rules

- Every code cell in the docs shows its real output: code in `docs/examples/*.py`, run with
  `.venv/bin/python scripts/run_examples.py [page]` (needs `.cache/examples/`, not in git). Text citing numbers must
  match the recorded outputs. Node ids under soft write depend on rounding: derive them in code, never hard-code them.
- Behaviour changes in `Memory` break `tests/test_regression.py` on purpose. After a deliberate change, regenerate
  `tests/data/playground-nodes.json` with `scripts/playground_reference.py`, rerun the examples and the docs.
- The playground's TypeScript port (`docs/src/components/memory.ts`) must give the same node as Python for every item
  (`scripts/check_playground.mjs`, run in CI).
- Data are read by path and never copied from the research sources; nothing derived from eRisk, RSDD or PANDORA goes
  into this repository or through external services. The Portal (CC BY-SA) is the public example stream.
- Docs: Starlight, Astro pinned to 7.4.1 (later 7.4.x need Node ≥ 22.23.4). Docs text in English.
