"""Copy a built static site with every root-absolute URL made relative, for hosts that do not serve it at a domain root
(a preview, a subdirectory). Directory links get an explicit index.html. SVG DOCTYPEs are dropped. Search (Pagefind) is left out: it needs the root.

  python scripts/relative_site.py docs/dist /tmp/site
"""

import os
import re
import shutil
import sys
from pathlib import Path

ATTR = re.compile(r'(\s(?:href|src|action|poster)=")([^"#?]*)([^"]*)"')


def target(url: str, here: Path, root: Path) -> str:
    if url.startswith(("http:", "https:", "mailto:", "data:", "//", "javascript:")) or url == "":
        return url
    if url.startswith("/"):
        path = root / url.lstrip("/")
        rel = os.path.relpath(path, here)
        url = rel + ("/" if url.endswith("/") and not rel.endswith("/") else "")
    if url.endswith("/") or url in (".", ".."):
        url = url.rstrip("/") + "/index.html" if url not in (".", "..") else url + "/index.html"
    return url


def rewrite_html(text: str, here: Path, root: Path) -> str:
    text = ATTR.sub(lambda m: f'{m.group(1)}{target(m.group(2), here, root)}{m.group(3)}"', text)
    return re.sub(r'(srcset=")([^"]*)"', lambda m: m.group(1) + ", ".join(
        " ".join([target(p.split()[0], here, root)] + p.split()[1:]) for p in m.group(2).split(",")) + '"', text)


def main(dist: Path, out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    for path in dist.rglob("*"):
        rel = path.relative_to(dist)
        if path.is_dir() or rel.parts[0] == "pagefind" or path.suffix in (".md", ".txt", ".inv") or path.name == "symbols.json":
            continue
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".html":
            dest.write_text(rewrite_html(path.read_text(encoding="utf-8"), out / rel.parent, out), encoding="utf-8")
        elif path.suffix == ".svg":
            dest.write_text(re.sub(r"<!DOCTYPE[^>]*>\s*", "", path.read_text(encoding="utf-8"), count=1), encoding="utf-8")
        elif path.suffix == ".css":
            dest.write_text(re.sub(r"url\(/_astro/", "url(./", path.read_text(encoding="utf-8")), encoding="utf-8")
        else:
            shutil.copy2(path, dest)
    print(sum(1 for p in out.rglob("*") if p.is_file()), "files ->", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
