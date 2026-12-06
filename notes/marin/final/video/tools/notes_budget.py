#!/usr/bin/env python3
"""Count the spoken words in each slide's <aside class="notes"> and the time they take.

Usage: notes_budget.py site/index.html [--wpm 150] [--slot 300]
Skips "<b>Click.</b>" markers, "~60 s." cues and anything after "<i>If asked:</i>".
Exit code 1 if the total runs past the slot (seconds), with clicks counted at 2 s each.
"""
import argparse
import html
import re
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("html")
    ap.add_argument("--wpm", type=float, default=150)
    ap.add_argument("--slot", type=float, default=300)
    a = ap.parse_args()
    doc = open(a.html).read()
    total_w = clicks = 0
    for i, n in enumerate(re.findall(r'<aside class="notes">(.*?)</aside>', doc, re.S), 1):
        n = re.sub(r"<i>If asked:</i>.*", "", n, flags=re.S)
        c = n.count("<b>Click.</b>")
        t = html.unescape(re.sub(r"<[^>]+>|~\d+ s\.|Click\.", " ", n))
        w = len(t.split())
        total_w += w
        clicks += c + 1
        print(f"slide {i}: {w} words, {w / a.wpm * 60:.0f} s, {c} clicks")
    spoken = total_w / a.wpm * 60
    run = spoken + 2 * clicks
    print(f"total: {total_w} words, {spoken:.0f} s spoken, about {run:.0f} s with clicks (slot {a.slot:.0f} s)")
    sys.exit(1 if run > a.slot else 0)


if __name__ == "__main__":
    main()
