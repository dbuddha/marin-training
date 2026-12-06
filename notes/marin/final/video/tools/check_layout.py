#!/usr/bin/env python3
"""Measure layout faults in a served deck: any element that leaves its frame,
any frame or band that runs into the slide footer, and wrapped slide titles.

Usage: check_layout.py [--base http://127.0.0.1:8710/] [--session NAME]
Needs agent-browser. Loads index.html?print=1, so every slide shows its final step.
Exit code 1 if it finds a fault.
"""
import argparse
import json
import os
import subprocess
import sys
import time

JS = r"""(() => {
  const out = [];
  document.querySelectorAll('.slide').forEach((sl, i) => {
    const n = 'slide ' + (i + 1), foot = sl.querySelector('footer');
    const ft = foot ? foot.getBoundingClientRect().top : Infinity;
    const h = sl.querySelector('h2.title');
    if (h && h.getBoundingClientRect().height > 1.6 * parseFloat(getComputedStyle(h).fontSize)) out.push([n, 'title wraps']);
    const rf = foot && foot.querySelector('.refs'), pg = foot && foot.querySelector('.pg');
    if (rf && pg && rf.getBoundingClientRect().right > pg.getBoundingClientRect().left - 20) out.push([n, 'footer text runs into the page number']);
    sl.querySelectorAll('.frame, .chips, .band').forEach(fr => {
      const fb = fr.getBoundingClientRect();
      if (fb.bottom > ft + 1) out.push([n, fr.className, 'runs into the footer by ' + Math.round(fb.bottom - ft) + ' px']);
      fr.querySelectorAll('*').forEach(e => {
        if (e.closest('defs') || getComputedStyle(e).display === 'none') return;
        const b = e.getBoundingClientRect();
        if (!b.width || !b.height) return;
        const d = Math.max(b.bottom - fb.bottom, b.right - fb.right, fb.left - b.left, fb.top - b.top);
        if (d > 1) out.push([n, e.tagName, (e.textContent || '').trim().slice(0, 60), 'leaves its frame by ' + Math.round(d) + ' px']);
      });
    });
  });
  return JSON.stringify(out);
})()"""


def ab(session, *args):
    env = dict(os.environ, AGENT_BROWSER_SESSION=session)
    r = subprocess.run(["agent-browser", *args], capture_output=True, text=True, env=env, timeout=60)
    if r.returncode:
        raise SystemExit(r.stderr or r.stdout)
    return r.stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8710/")
    ap.add_argument("--session", default="deck-layout")
    a = ap.parse_args()
    ab(a.session, "set", "viewport", "1920", "1080")
    ab(a.session, "open", f"{a.base}index.html?print=1&v={int(time.time())}")
    ab(a.session, "wait", "2500")
    found = json.loads(json.loads(ab(a.session, "eval", JS).splitlines()[-1]))
    ab(a.session, "close")
    for f in found:
        print(" · ".join(str(x) for x in f))
    print("clean: no overflow, no footer collision, no wrapped title" if not found else f"{len(found)} faults")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
