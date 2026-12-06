#!/bin/bash
# Vector PDF of the final state of each slide (Chrome print), plus a raster
# PDF with one page per build step from export/png. Needs the deck served.
# Usage (from the deck root): NAME=talk BASE=http://127.0.0.1:8710/ build_pdf.sh
set -euo pipefail
ROOT="$(pwd)"
NAME="${NAME:-deck}"
BASE="${BASE:-http://127.0.0.1:8710/}"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DRAFT="${DRAFT:-}"
PROF="$(mktemp -d)"
trap 'rm -rf "$PROF"' EXIT
"$CHROME" --headless=new --disable-gpu --no-first-run --user-data-dir="$PROF" \
  --no-pdf-header-footer --virtual-time-budget=6000 \
  --print-to-pdf="$ROOT/export/$NAME.pdf" "${BASE}index.html?print=1${DRAFT:+&draft=1}" 2>/dev/null
python3 - "$ROOT" "$NAME" <<'EOF'
import sys, pathlib, re, fitz
root, name = pathlib.Path(sys.argv[1]), sys.argv[2]
pdf = fitz.open(root / f"export/{name}.pdf")
print("vector pdf:", pdf.page_count, "pages,", [round(v) for v in pdf[0].rect[2:]], "pt,",
      sorted({f[3] for p in pdf for f in p.get_fonts()}))
pngs = sorted((root / "export/png").glob("s*_*.png"), key=lambda p: tuple(map(int, re.findall(r"\d+", p.stem))))
if pngs:
    out = fitz.open()
    for p in pngs:
        page = out.new_page(width=1440, height=810)
        page.insert_image(page.rect, filename=str(p))
    out.save(root / f"export/{name}-steps.pdf", deflate=True)
    print("steps pdf:", len(pngs), "pages")
EOF
