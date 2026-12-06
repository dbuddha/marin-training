#!/usr/bin/env python3
"""Record each build step's motion as an MP4 clip, frame by frame.

The deck must be served. Uses agent-browser (its own session) and the deck's
record mode: deck.record(i, s, fromI, fromS) sets the previous state, starts the
step paused at t = 0, and deck.scrub(t) moves every animation to t ms.
Usage: record_clips.py [--base URL] [--out export/clips] [--fps 25] [--only 3.2,4.5]
Env: FFMPEG (path to an ffmpeg with libx264), AGENT_BROWSER_SESSION.
"""
import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import urllib.request

SESSION = os.environ.get("AGENT_BROWSER_SESSION", "deck-record")


def ab(*args):
    env = dict(os.environ, AGENT_BROWSER_SESSION=SESSION)
    out = subprocess.run(["agent-browser", *args], capture_output=True, text=True, env=env, timeout=60)
    if out.returncode:
        raise RuntimeError(out.stderr or out.stdout)
    return out.stdout.strip()


def ev(js):
    return json.loads(ab("eval", js).splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8710/")
    ap.add_argument("--out", default="export/clips")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--max-ms", type=int, default=3200)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    ffmpeg = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("set FFMPEG to an ffmpeg binary with libx264")
    html = urllib.request.urlopen(a.base + "index.html").read().decode()
    steps = [int(n) for n in re.findall(r'<section class="slide[^"]*" data-steps="(\d+)"', html)]
    jobs = []
    for i, n in enumerate(steps):
        for s in range(1, n + 1):
            frm = (i, s - 1) if s > 1 else ((i - 1, steps[i - 1]) if i else (-1, 0))
            jobs.append((i, s, *frm))
    if a.only:
        want = {tuple(int(x) for x in t.split(".")) for t in a.only.split(",")}
        jobs = [j for j in jobs if (j[0] + 1, j[1]) in want]
    out = pathlib.Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ab("set", "viewport", "1920", "1080")
    ab("open", a.base + "index.html?record=1")
    ab("wait", "1500")
    dt = 1000 / a.fps
    for i, s, fi, fs in jobs:
        tag = f"s{i + 1}_{s}"
        end = ev(f"deck.record({i}, {s}, {fi}, {fs})")
        total = min(max(end, 600) + 200, a.max_ms)
        frames = out / f"{tag}_frames"
        shutil.rmtree(frames, ignore_errors=True)
        frames.mkdir()
        n = int(total / dt) + 1
        for k in range(n):
            ev(f"deck.scrub({k * dt:.1f})")
            ab("screenshot", str(frames / f"{k:04d}.png"))
        shutil.copy(frames / "0000.png", out / f"{tag}_poster.png")
        shutil.copy(frames / f"{n - 1:04d}.png", out / f"{tag}_last.png")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(frames / "%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
                        "-movflags", "+faststart", str(out / f"{tag}.mp4")], check=True)
        shutil.rmtree(frames)
        print(f"{tag}: {n} frames, {total} ms", flush=True)


if __name__ == "__main__":
    main()
