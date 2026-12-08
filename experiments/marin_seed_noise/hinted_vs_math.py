import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
hits = {}
for p in Path(sys.argv[1]).glob("*__h0.7.json"):
    r = json.loads(p.read_text())
    if not r["run"].startswith("sanity"):
        hits[r["run"]] = sum(r["hits"]) / (r["k"] * len(r["hits"]))
with open(HERE.parent / "marin_mixture_research/data/mariner-data/data/swarm_qwen3_360m_1p6b/swarm_qwen3_360m_1p6b.csv") as f:
    rows = {r["run_label"]: r for r in csv.DictReader(f)}
mix = sorted(k for k in hits if k.startswith("run_"))
rep = sorted(k for k in hits if k.startswith("proportional"))
tasks = [k for k in rows[mix[0]] if k.startswith("bpb__minerva_math")]
share = [k for k in rows[mix[0]] if k.startswith("w__") and "math" in k]
x = {k: hits[k] for k in hits}
m = {k: -np.mean([float(rows[k][t]) for t in tasks]) for k in hits}
a, b = np.array([x[k] for k in mix]), np.array([m[k] for k in mix])
d = np.array([sum(float(rows[k][c] or 0) for c in share) for k in mix])
rel = [1 - np.var([v[k] for k in rep], ddof=1) / np.var([v[k] for k in mix], ddof=1) for v in (x, m)]
rng = np.random.default_rng(221)
boot = []
for _ in range(10000):
    i = rng.integers(0, len(mix), len(mix))
    boot.append(np.corrcoef(a[i], b[i])[0, 1] / np.sqrt(rel[0] * rel[1]))
lo, hi = np.quantile(boot, [0.025, 0.975])
out = {"mixtures": len(mix), "repeats": len(rep), "math_tasks": len(tasks), "share_columns": share,
       "pearson": float(np.corrcoef(a, b)[0, 1]), "spearman": float(stats.spearmanr(a, b)[0]),
       "reliability_hinted": float(rel[0]), "reliability_math_bpb": float(rel[1]),
       "corrected": float(np.corrcoef(a, b)[0, 1] / np.sqrt(rel[0] * rel[1])), "corrected_ci95": [float(lo), float(hi)],
       "r_hinted_math_share": float(np.corrcoef(a, d)[0, 1]), "r_bpb_math_share": float(np.corrcoef(b, d)[0, 1]),
       "reading": "redundant" if lo > 0.75 else "distinct" if hi < 0.8 else "unresolved"}
unc = np.array([-float(rows[k]["bpb__uncheatable"]) for k in mix])
ur = 1 - np.var([-float(rows[k]["bpb__uncheatable"]) for k in rep], ddof=1) / np.var(unc, ddof=1)
ub = []
for _ in range(10000):
    i = rng.integers(0, len(mix), len(mix))
    ub.append(np.corrcoef(a[i], unc[i])[0, 1] / np.sqrt(rel[0] * ur))
out["uncheatable_corrected"] = [float(np.corrcoef(a, unc)[0, 1] / np.sqrt(rel[0] * ur))] + [float(v) for v in np.quantile(ub, [0.025, 0.975])]
(HERE / "results" / "p10_hinted_vs_math.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
