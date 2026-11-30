"""Check a release tag against the package version and tell the release workflow what to publish.

The tag must be "v" + vmfstream.__version__, the version must be valid and normalised under PEP 440, and it cannot be
a development or local version. A final version (no a/b/rc) goes to PyPI; a pre-release only to TestPyPI.

  python scripts/check_version.py v0.1.0     # needs `packaging`
"""

import os
import re
import sys
from pathlib import Path

from packaging.version import InvalidVersion, Version

INIT = Path(__file__).resolve().parents[1] / "src/vmfstream/__init__.py"


def main(tag: str) -> None:
    found = re.search(r'^__version__ = "([^"]+)"$', INIT.read_text(encoding="utf-8"), re.MULTILINE)
    if not found:
        sys.exit(f"no __version__ in {INIT}")
    text = found.group(1)
    try:
        version = Version(text)
    except InvalidVersion:
        sys.exit(f"__version__ {text!r} is not a PEP 440 version")
    problems = []
    if tag != f"v{text}":
        problems.append(f"tag {tag!r} does not match __version__ {text!r} (expected 'v{text}')")
    if str(version) != text:
        problems.append(f"__version__ {text!r} is not normalised (PEP 440 writes it {str(version)!r})")
    if version.is_devrelease or version.local:
        problems.append(f"__version__ {text!r} is a development or local version; it cannot be released")
    if problems:
        sys.exit("\n".join(problems))
    final = not version.is_prerelease
    print(f"version {text}: {'final, to TestPyPI and PyPI' if final else 'pre-release, to TestPyPI only'}")
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            out.write(f"version={text}\nfinal={str(final).lower()}\n")


if __name__ == "__main__":
    main(sys.argv[1])
