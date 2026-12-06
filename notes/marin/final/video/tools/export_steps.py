#!/usr/bin/env python3
"""Render every build step of the deck to PNG with headless Chrome.

Usage: export_steps.py [--base URL] [--out DIR] [--scale 2] [--draft] [--only 3.2,4.5]
The deck must be served (python3 -m http.server in site/). Output: s<slide>_<step>.png
"""
import argparse
import concurrent.futures as cf
import pathlib
import re
import shutil
import subprocess
import tempfile
import urllib.request

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def deck_steps(base):
    html = urllib.request.urlopen(base + "index.html").read().decode()
    return [int(n) for n in re.findall(r'<section class="slide[^"]*" data-steps="(\d+)"', html)]


def shot(base, i, s, out, scale, draft):
    url = f"{base}index.html?export=1{'&draft=1' if draft else ''}#{i}.{s}"
    png = out / f"s{i}_{s}.png"
    prof = tempfile.mkdtemp(prefix="deckshot_")
    try:
        subprocess.run([
            CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
            "--window-size=1920,1080", f"--force-device-scale-factor={scale}",
            "--virtual-time-budget=5000", f"--user-data-dir={prof}", f"--screenshot={png}", url,
        ], check=True, capture_output=True, timeout=90)
    finally:
        shutil.rmtree(prof, ignore_errors=True)
    return png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8710/")
    ap.add_argument("--out", default="export/png", help="relative to the current directory")
    ap.add_argument("--scale", type=float, default=2)
    ap.add_argument("--draft", action="store_true", help="show the draft tags")
    ap.add_argument("--only", default="", help="comma list like 3.2,4.5")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i + 1, s) for i, n in enumerate(deck_steps(a.base)) for s in range(1, n + 1)]
    if a.only:
        want = {tuple(int(x) for x in t.split(".")) for t in a.only.split(",")}
        jobs = [j for j in jobs if j in want]
    with cf.ThreadPoolExecutor(4) as ex:
        for f in ex.map(lambda j: shot(a.base, *j, out, a.scale, a.draft), jobs):
            print(f)


if __name__ == "__main__":
    main()
