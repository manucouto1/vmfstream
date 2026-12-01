#!/bin/bash
# The paper's TikZ figures as SVG for the docs, compiled from the paper repository (read by path, not copied).
#   scripts/paper_figures.sh /path/to/papers/engrama-tkde
set -euo pipefail
paper=$(realpath "$1")
out=$(realpath "$(dirname "$0")/../docs/public/figures")
work=$(mktemp -d "${TMPDIR:-/tmp}/vmfstream-figures.XXXX")
# Cross-references in the figures (\ref) take their numbers from the compiled paper.
# hyperref writes five fields per label; plain LaTeX reads two (number, page).
sed -n 's/^\(\\newlabel{[^}]*}{{[^}]*}{[^}]*}\).*$/\1}/p' "$paper/main.aux" > "$work/labels.tex"
for spec in "arquitectura:7.3in" "tiempo:6in"; do
  name=${spec%%:*}; width=${spec##*:}
  cat > "$work/$name.tex" <<TEX
\\documentclass{article}
\\usepackage[T1]{fontenc}
\\usepackage{mathptmx,amsmath,amssymb,bm,xcolor,varwidth}
\\input{style}
\\makeatletter\\input{$work/labels}\\makeatother
\\newsavebox\\fig
\\begin{document}
\\sbox\\fig{\\begin{varwidth}{$width}\\input{figures/$name}\\end{varwidth}}
\\hoffset=-1in \\voffset=-1in
\\pdfpagewidth=\\dimexpr\\wd\\fig+12pt\\relax \\pdfpageheight=\\dimexpr\\ht\\fig+\\dp\\fig+12pt\\relax
\\shipout\\vbox{\\kern6pt\\hbox{\\kern6pt\\usebox\\fig}}
\\end{document}
TEX
  (cd "$paper" && pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$work" "$work/$name.tex" >/dev/null) \
    || { tail -30 "$work/$name.log"; exit 1; }
  pdftocairo -svg "$work/$name.pdf" "$out/$name.svg"
  echo "$out/$name.svg"
done
rm -rf "$work"
