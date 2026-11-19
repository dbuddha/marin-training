import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from noise import DD_HELD, DD_PRIMARY, G_HELD, dd_table, draws, g_table, loglik, summarize

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS = ["F1", "F2", "B1", "B2", "B3", "oracle"]
BASELINES = ["B1", "B2", "B3"]


def committed(path):
    rel = str(path.relative_to(ROOT))
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode == 0
    return tracked and clean


def score_group(fc, held):
    a, b = fc["f1"]["p"]
    c2 = math.exp(fc["f2"]["p"][0])
    d = draws(np.array(fc["f1"]["p"]), np.array(fc["f1"]["cov"]))
    rng = np.random.default_rng(221)
    by_target = defaultdict(list)
    for r in held:
        by_target[r["target"]].append(r)
    out = {}
    for t, rows in by_target.items():
        pooled = float(np.mean([r["s2"] for r in rows]))
        ll = {m: 0.0 for m in METHODS}
        err = {m: [] for m in METHODS}
        cover = 0
        for r in rows:
            seed = {"F1": math.exp(a + b * r["logc"]), "F2": c2 * r["se2"], "B1": r["se2"],
                    "B2": fc["b2"], "B3": fc["b3"], "oracle": max(pooled - r["v"], 1e-12)}
            obs = max(r["s2"] - r["v"], 1e-12)
            for m, sv in seed.items():
                ll[m] += float(loglik(r["s2"], sv + r["v"]))
                err[m].append(abs(0.5 * math.log(obs / sv)))
            sim = (np.exp(d[:, 0] + d[:, 1] * r["logc"]) + r["v"]) * rng.chisquare(2, len(d)) / 2
            lo, hi = np.quantile(sim, [0.05, 0.95])
            cover += int(lo <= r["s2"] <= hi)
        out[t] = {"n": len(rows), "loglik": ll, "log_ratio": {m: float(np.mean(e)) for m, e in err.items()},
                  "f1_cover90": cover / len(rows), "f1_seed_sd": fc["targets"][t]["f1_seed_sd"],
                  "obs_seed_sd": [math.sqrt(max(r["s2"] - r["v"], 0.0)) for r in rows],
                  "item_se": [math.sqrt(r["se2"]) for r in rows], "mean": [r["mean"] for r in rows]}
    return out


def held_rows(name):
    groups = defaultdict(list)
    if name == "datadecide":
        for (recipe, size, task, metric), r in summarize(dd_table(DD_HELD)).items():
            groups[f"{task}/{metric}"].append({"target": size, "recipe": recipe, **r})
    else:
        for (_, rung, metric, _), r in summarize(g_table(G_HELD)).items():
            groups[metric].append({"target": rung, **r})
    return groups


def main(name):
    path = HERE / "forecasts" / f"{name}.json"
    if not committed(path):
        sys.exit(f"{path} must be committed and unchanged before scoring")
    fc = json.loads(path.read_text())
    res = {g: score_group(fc[g], rows) for g, rows in sorted(held_rows(name).items())}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{name}.json").write_text(json.dumps(res, indent=1))
    primary = [g for g in res if name != "datadecide" or g.split("/")[0] in DD_PRIMARY]
    for g in primary:
        for t, s in res[g].items():
            ll = s["loglik"]
            best = max(BASELINES, key=lambda m: ll[m])
            sd = np.mean(s["obs_seed_sd"])
            print(f"{g:22s} {t:5s} n={s['n']} obs seed SD {sd:.4g} F1 {s['f1_seed_sd']:.4g} "
                  + " ".join(f"{m}={ll[m]:7.2f}" for m in METHODS)
                  + f" | F1-best={ll['F1'] - ll[best]:+.2f} F2-best={ll['F2'] - ll[best]:+.2f}"
                  f" oracle-best={ll['oracle'] - ll[best]:+.2f} ({best}) cover90={s['f1_cover90']:.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
