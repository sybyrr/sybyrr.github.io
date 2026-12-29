#!/bin/bash
# Rebuild content/cv/ from the LaTeX source of the CV (default: ~/CV), without the phone number
# and with a placeholder instead of the photo. The source is not changed.
# usage: bash tools/update_cv.sh [folder with resume.tex]
set -euo pipefail
src=${1:-$HOME/CV}
root=$(cd "$(dirname "$0")/.." && pwd)
out=$root/content/cv
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cp -R "$src"/{resume.tex,awesome-cv.cls,fonts,resume} "$work"
cp "$root/tools/profile-placeholder.png" "$work/profile.png"
cd "$work"
# the footer shows the day the source was last edited, not the day of this build
edited=$(ls -t "$src"/resume.tex "$src"/resume/*.tex | head -1)
day=$(LC_ALL=C date -r "$edited" '+%B %-d, %Y')
sed -i.bak -e '/^[[:space:]]*\\mobile{/d' -e "s/{\\\\today}/{$day}/" resume.tex
latexmk -xelatex -interaction=nonstopmode resume.tex > build.log 2>&1 || { tail -30 build.log; exit 1; }

phone=$(sed -n 's/^[[:space:]]*\\mobile{\(.*\)}.*/\1/p' "$src/resume.tex" | tr -cd '0-9' | tail -c 8)
if [ -n "$phone" ] && pdftotext resume.pdf - | tr -cd '0-9\n' | grep -q "$phone"; then
  echo "The phone number is still in the PDF" >&2
  exit 1
fi

pdftoppm -r 150 -png resume.pdf page
rm -f "$out"/page-*.png
cp page-*.png "$out/"
cp resume.pdf "$out/Minjae_Jin_CV.pdf"
echo "$out: $(ls page-*.png | wc -l | tr -d ' ') pages, dated $day"
