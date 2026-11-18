import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from noise import (DD, DD_FIT, DD_HELD, DD_N, G_FIT, draws, dd_table, fit_f1, fit_f2, g_table, summarize)

OUT = Path(__file__).resolve().parent / "forecasts"


def fit_group(rows, targets):
    logc = np.array([r["logc"] for r in rows])
    s2 = np.array([r["s2"] for r in rows])
    v = np.array([r["v"] for r in rows])
    se2 = np.array([r["se2"] for r in rows])
    p1, c1 = fit_f1(logc, s2, v)
    p2, c2 = fit_f2(se2, s2, v)
    est = np.maximum(s2 - v, 1e-12)
    d = draws(p1, c1)
    out = {
        "f1": {"p": p1.tolist(), "cov": c1.tolist()},
        "f2": {"p": p2.tolist(), "cov": c2.tolist()},
        "b2": float(est[logc == logc.max()].mean()),
        "b3": float(est.mean()),
        "fit_rows": rows,
        "targets": {},
    }
    for name, t in targets.items():
        sd = np.exp((d[:, 0] + d[:, 1] * t) / 2)
        out["targets"][name] = {"logc": t, "f1_seed_sd": math.exp((p1[0] + p1[1] * t) / 2),
                                "f1_seed_sd_90": [float(np.quantile(sd, 0.05)), float(np.quantile(sd, 0.95))]}
    return out


def datadecide():
    rows = summarize(dd_table(DD_FIT))
    groups = defaultdict(list)
    for (recipe, size, task, metric), r in rows.items():
        groups[f"{task}/{metric}"].append({"recipe": recipe, "size": size, **r})
    steps = json.loads((DD / "c4.steps.json").read_text())
    targets = {s: math.log10(6 * DD_N[s] * steps["shared"][s] * 100 * DD_N[s] / steps["final"][s]) for s in DD_HELD}
    return {g: fit_group(r, targets) for g, r in sorted(groups.items())}


def delphi():
    rows = summarize(g_table(G_FIT))
    groups = defaultdict(list)
    for (_, rung, metric, _), r in rows.items():
        groups[metric].append({"rung": rung, **r})
    return {g: fit_group(r, {"1e21": 21.0, "1e22": 22.0}) for g, r in sorted(groups.items())}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, f in [("datadecide", datadecide), ("delphi_gsm8k", delphi)]:
        res = f()
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
        for g, r in res.items():
            t = {k: f"{v['f1_seed_sd']:.4g} [{v['f1_seed_sd_90'][0]:.3g}, {v['f1_seed_sd_90'][1]:.3g}]" for k, v in r["targets"].items()}
            print(f"{name:12s} {g:24s} b={r['f1']['p'][1]:+.3f} c2={math.exp(r['f2']['p'][0]):.3g} F1 seed SD {t}")
