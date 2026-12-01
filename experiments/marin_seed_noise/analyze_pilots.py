import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
MD = HERE.parent / "marin_mixture_research" / "data" / "mariner-data"


def check_calvin_pilot(p1_gz, p2_gz):
    d1 = json.load(gzip.open(p1_gz, "rt"))
    d2 = json.load(gzip.open(p2_gz, "rt"))
    with open(MD / "data" / "swarm_llama_160m_1p2b" / "swarm_llama_160m_1p2b.csv") as f:
        ref = next(r for r in csv.DictReader(f) if r["run_label"] == "proportional_repeat_00")

    print("Calvin pilot tasks in p1:", len(d1["metrics"]), "instance tasks:", len(d1["instances"]))
    # Print sample keys so mapping is transparent
    print("Sample metric keys:", sorted(d1["metrics"])[:10])
    print("Sample metric entry:", next(iter(d1["metrics"].items())))

    # Check A/A repeat difference across all instance BPBs
    max_aa = 0.0
    n_items = 0
    for task, rows1 in d1["instances"].items():
        rows2 = d2["instances"].get(task, [])
        if len(rows1) != len(rows2):
            print(f"  WARN len mismatch on {task}: {len(rows1)} vs {len(rows2)}")
            continue
        for r1, r2 in zip(rows1, rows2):
            if r1["bpb"] is not None and r2["bpb"] is not None:
                max_aa = max(max_aa, abs(r1["bpb"] - r2["bpb"]))
                n_items += 1
    print(f"A/A check over {n_items} items: max_abs_diff = {max_aa:.6g}")
    return d1, ref


if __name__ == "__main__":
    check_calvin_pilot(sys.argv[1], sys.argv[2])
