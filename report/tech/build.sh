#!/usr/bin/env bash
# Build main.pdf (technical report) with tectonic. Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")"
TECTONIC="${TECTONIC:-$HOME/.local/bin/tectonic}"
# The style files are in the parent folder.
"$TECTONIC" -Z search-path=.. --keep-logs --keep-intermediates main.tex
if grep -E "Citation .* undefined|Reference .* undefined|There were undefined" main.log; then
  echo "build: undefined references found" >&2
  exit 1
fi
n_over=$(grep -c "^Overfull" main.log || true)
echo "build: ok ($n_over overfull boxes)"
