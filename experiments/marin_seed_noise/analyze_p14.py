import gzip
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1])
rng = np.random.default_rng(221)
mix_order = np.random.default_rng(221).permutation(np.arange(2, 240))[:20]
STAGE1 = {f"run_{i:05d}" for i in mix_order}


def ratio(m, r):
    return float(np.std(m, ddof=1) / np.std(r, ddof=1))


def logit(x):
    x = np.clip(x, 1e-3, 1 - 1e-3)
    return np.log(x / (1 - x))


out = {}
for size in ["160m", "200m"]:
    d = root / size
    cells = {c["run"]: c for c in (json.loads(p.read_text()) for p in d.glob("*__h0.7.json"))}
    for p in d.glob("*.txt.gz"):
        json.load(gzip.open(p, "rt"))
    log = (d / "run.log").read_text(errors="ignore") if (d / "run.log").exists() else ""
    s = {k: np.array(c["hits"]) / c["k"] for k, c in cells.items()}
    reps = sorted(k for k in s if k.startswith("proportional"))
    mixes = sorted(k for k in s if k.startswith("run_"))
    r, m = np.array([s[k].mean() for k in reps]), np.array([s[k].mean() for k in mixes])
    rt = ratio(m, r)
    boot = [ratio(rng.choice(m, len(m)), rng.choice(r, len(r))) for _ in range(10000)]
    drop1 = min(ratio(np.delete(m, i), r) for i in range(len(m)))
    drop2 = min(ratio(np.delete(m, list(ij)), r) for ij in itertools.combinations(range(len(m)), 2))
    half = np.arange(256) % 2 == 0
    mix_rows = np.array([s[k] for k in mixes])
    out[size] = {
        "n_cells": len(cells), "all_256": all(len(c["hits"]) == 256 for c in cells.values()),
        "mixtures_are_stage1": set(mixes) == STAGE1, "bos_lines": sorted(set(l for l in log.splitlines() if l.startswith("BOS"))),
        "padding_ok": log.count("PADDING_OK"), "mean_mixtures": float(m.mean()), "mean_repeats": float(r.mean()),
        "sd_mixtures": float(m.std(ddof=1)), "sd_repeats": float(r.std(ddof=1)), "ratio": rt,
        "ratio_ci95_boot": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
        "ratio_ci95_f": [rt / float(stats.f.ppf(q, len(m) - 1, len(r) - 1)) ** 0.5 for q in (0.975, 0.025)],
        "ratio_without_any_one": drop1, "ratio_without_any_two": drop2, "ratio_logit": ratio(logit(m), logit(r)),
        "repeat_mean_rank_among_mixtures": int((m < r.mean()).sum()),
        "capped_repeats": float(np.mean([cells[k]["capped"] for k in reps])), "capped_mixtures": float(np.mean([cells[k]["capped"] for k in mixes])),
        "len_repeats": float(np.mean([cells[k]["mean_len"] for k in reps])), "len_mixtures": float(np.mean([cells[k]["mean_len"] for k in mixes])),
        "item_half_r": float(np.corrcoef(mix_rows[:, half].mean(1), mix_rows[:, ~half].mean(1))[0, 1]),
        "scores": {k: float(s[k].mean()) for k in reps + mixes},
        "gate_pass": bool(len(reps) == 10 and len(mixes) == 20 and 0.1 <= m.mean() <= 0.9 and 0.1 <= r.mean() <= 0.9 and rt >= 2),
    }
a, b = out["160m"]["scores"], out["200m"]["scores"]
common = sorted(k for k in a if k in b and k.startswith("run_"))
if len(common) >= 5:
    t = stats.kendalltau([a[k] for k in common], [b[k] for k in common]).statistic
    out["exploratory_cross_size_decision_accuracy_20"] = float((1 + t) / 2)
out["stage1_pass"] = out["160m"]["gate_pass"] and out["200m"]["gate_pass"]
(HERE / "results" / "p14_stage1.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: ({x: y for x, y in v.items() if x != "scores"} if isinstance(v, dict) else v) for k, v in out.items()}, indent=1))
