# CS221 video deck

Author: Deepak Buddha. Seven slides for the 5-minute final-project video, built with the academic-slides template.

- `site/`: the deck (`index.html`, `render.js` draws the charts, `data.js` holds every plotted value). Lato fonts (OFL) in `site/assets/fonts/`.
- `tools/build_data.py`: regenerates `site/data.js` from `experiments/marin_seed_noise/` results.
- `records/`: claims ledger, review verdicts and dispositions. Not part of the site.
- `export/`: PDF and PPTX. Step PNGs are not committed.

Run: `cd site && python3 -m http.server 8710 --bind 127.0.0.1`, then open http://127.0.0.1:8710/. Arrows step through builds; N shows notes; F is fullscreen.
Checks: `python3 tools/check_layout.py --base http://127.0.0.1:8710/`, `python3 tools/notes_budget.py site/index.html --slot 300`.
Renders: `tools/shots.sh <abs out dir> 1.1 1.2 ...` renders steps one at a time (parallel renders from the Python server time out).
