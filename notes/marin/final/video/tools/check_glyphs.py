#!/usr/bin/env python3
"""List characters used in a deck's text that one or more of its fonts lack.

Usage: check_glyphs.py SITE_DIR [--fonts GLOB]
Reads *.html and *.js under SITE_DIR and every .ttf/.otf under it. A character
missing from a font falls back to a system font in the browser and in the PDF.
Exit code 1 if a character is missing from every font, 2 if only from some.
"""
import argparse
import html
import pathlib
import re
import sys

from fontTools.ttLib import TTFont


def deck_text(site):
    out = []
    for f in sorted(site.rglob("*.html")):
        s = re.sub(r"<style[^>]*>.*?</style>", " ", f.read_text(), flags=re.S)
        out.append(html.unescape(re.sub(r"<[^>]+>", " ", s)))
    for f in sorted(site.rglob("*.js")):
        out += [a or b for a, b in re.findall(r"'((?:[^'\\]|\\.)*)'|`([^`]*)`", f.read_text())]
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site")
    ap.add_argument("--fonts", default="**/*.[ot]tf")
    a = ap.parse_args()
    site = pathlib.Path(a.site)
    fonts = {f.name: set(TTFont(f).getBestCmap()) for f in sorted(site.glob(a.fonts))}
    if not fonts:
        sys.exit("no .ttf/.otf fonts found (woff2 needs brotli; keep TTF copies for checks)")
    chars = sorted({c for c in deck_text(site) if ord(c) > 126})
    worst = 0
    for c in chars:
        lack = [n for n, cm in fonts.items() if ord(c) not in cm]
        if not lack:
            continue
        every = len(lack) == len(fonts)
        worst = max(worst, 1 if every else 2)
        where = "ALL fonts" if every else ", ".join(lack)
        print(f"U+{ord(c):04X} {c!r}: missing in {where}")
    if not worst:
        print(f"ok: {len(chars)} non-ASCII characters covered by {len(fonts)} fonts")
    sys.exit({0: 0, 1: 1, 2: 2}[worst])


if __name__ == "__main__":
    main()
