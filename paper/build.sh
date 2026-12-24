#!/usr/bin/env bash
# Build main.pdf with tectonic. Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")"
TECTONIC="${TECTONIC:-$HOME/.local/bin/tectonic}"
"$TECTONIC" --keep-logs --keep-intermediates main.tex
if grep -E "Citation .* undefined|Reference .* undefined|There were undefined" main.log; then
  echo "build: undefined references found" >&2
  exit 1
fi
if grep -q "Overfull" main.log; then
  grep "Overfull" main.log >&2
  echo "build: overfull boxes found" >&2
  exit 1
fi
echo "build: ok"
