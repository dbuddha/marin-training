import json
from collections import defaultdict

import numpy as np

from noise import DATA

PATH = DATA / "gdsuite-delphi-result" / "summary.jsonl"
REVISION = "23a255644ac58b6dad75bced0c56f3032c84778b"
SEEDS = {"1e21": "delphi-1e21-3.4Bparams-46.3Btokens", "1e22": "delphi-1e22-9.7Bparams-160Btokens"}

by = defaultdict(dict)
for line in open(PATH):
    r = json.loads(line)
    by[(r["family"], r["task"], r["metric"])][r["model"]] = (r["score"], r["n"])
for scale, base in SEEDS.items():
    ms = [base, f"{base}-seed42", f"{base}-seed62746"]
    r = []
    for (fam, task, met), d in by.items():
        if met == "hard_acc":
            p, n = d[base]
            if 0 < p < 1:
                r.append(np.std([d[m][0] for m in ms], ddof=1) / np.sqrt(p * (1 - p) / n))
    r = np.array(r)
    print(f"{scale}: {len(r)} hard_acc tasks, seed SD / item SE median {np.median(r):.1f}, range {r.min():.1f} to {r.max():.1f}, share above 2 {np.mean(r > 2):.2f}")
