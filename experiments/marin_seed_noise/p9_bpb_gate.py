import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

MD = Path(__file__).resolve().parents[1] / "marin_mixture_research/data/mariner-data/data"
TASKS = ["arc_easy", "hellaswag", "sciq"]


def gold_bpb(path):
    x = json.load(gzip.open(path, "rt"))
    out = {}
    for t in TASKS:
        rows = x["instances"][f"{t}:bpb:olmo3base"]
        v = []
        for r in rows:
            mo = r["model_output"]
            g = mo[int(r["label"])] if len(mo) > 1 else mo[0]
            v.append(g["bits_per_byte"])
        out[t] = (float(np.mean(v)), len(v))
    return out


def mariner(swarm, label):
    with open(MD / f"swarm_{swarm}" / f"swarm_{swarm}.csv") as f:
        row = next(r for r in csv.DictReader(f) if r["run_label"] == label)
    return {t: float(row[f"bpb__{t}"]) for t in TASKS}


def part7(ref_path):
    m = json.load(gzip.open(ref_path, "rt"))["metrics"]
    return {t: m[f"{t}:bpb:olmo3base"]["bpb"] for t in TASKS}


if __name__ == "__main__":
    kind, fast = sys.argv[1], sys.argv[2]
    ref = mariner(sys.argv[3], sys.argv[4]) if kind == "mariner" else part7(sys.argv[3])
    got = gold_bpb(fast)
    res = {t: {"fast": got[t][0], "n": got[t][1], "ref": ref[t], "diff": got[t][0] - ref[t]} for t in TASKS}
    print(json.dumps({"tasks": res, "pass": all(abs(v["diff"]) <= 0.002 for v in res.values())}, indent=1))
