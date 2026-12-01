import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent

FIT_RUNGS = [
    ("3e18", 3e18),
    ("9e18", 9e18),
    ("2e19", 1.8e19),
    ("3e19", 3e19),
    ("5e19", 5.3e19),
    ("9e19", 9e19),
    ("2e20", 1.8e20),
    ("3e20", 3e20),
    ("6e20", 5.5e20),
]
TARGETS = {"1e21": 9.39e20, "1e22": 9.35e21}


def extract_blind_metrics(gz_path):
    s = json.load(gzip.open(gz_path, "rt"))["samples"]
    out = {}
    for task in ("hellaswag", "arc_easy"):
        rows = sorted(s[task], key=lambda r: r["id"])
        acc_n = np.array([float(r["acc_norm"]) for r in rows])
        lpc = np.array([
            float(r["ll"][r["gold"]]) / max(1, (r.get("arg_cont_chars") or r["choice_chars"])[r["gold"]])
            for r in rows
        ])
        out[f"{task}/acc_norm"] = (float(acc_n.mean()), float(acc_n.var(ddof=1) / len(acc_n)), acc_n)
        out[f"{task}/gold_lpc"] = (float(lpc.mean()), float(lpc.var(ddof=1) / len(lpc)), lpc)
    return out


def chi2_nll(s2, df, var_pred):
    # (df * s2 / var_pred) ~ chi2_df; log p(s2) = const - 0.5*df*log(var_pred) - 0.5*df*s2/var_pred
    var_pred = np.maximum(var_pred, 1e-18)
    return float(0.5 * np.sum(df * (np.log(var_pred) + s2 / var_pred)))


def fit_group(rows):
    logc = np.array([r["logc"] for r in rows])
    s2 = np.array([r["s2"] for r in rows])
    se2 = np.array([r["se2"] for r in rows])
    df = np.array([r["df"] for r in rows], dtype=float)

    # F1: log(sigma^2) = a + b * log10(C)
    x0 = [float(np.log(max(np.mean(s2), 1e-12))), 0.0]
    res1 = minimize(lambda p: chi2_nll(s2, df, np.exp(p[0] + p[1] * logc)), x0, method="BFGS")
    p1 = [float(res1.x[0]), float(res1.x[1])]

    # F2: sigma^2 = c^2 * SE^2
    res2 = minimize(lambda p: chi2_nll(s2, df, np.exp(p[0]) * se2), [0.0], method="BFGS")
    c2 = float(math.exp(res2.x[0]))

    b2 = float(s2[-1])
    b3 = float(np.sum(df * s2) / np.sum(df))

    targets = {}
    for name, flops in TARGETS.items():
        lc = math.log10(flops)
        f1_sd = math.sqrt(math.exp(p1[0] + p1[1] * lc))
        targets[name] = {
            "logc": lc,
            "f1_seed_sd": f1_sd,
            "b2_seed_sd": math.sqrt(b2),
            "b3_seed_sd": math.sqrt(b3),
        }
    return {
        "f1": {"a": p1[0], "b": p1[1]},
        "f2": {"c2": c2, "c": math.sqrt(c2)},
        "b2_var": b2,
        "b3_var": b3,
        "fit_rows": rows,
        "targets": targets,
    }


def main(data_dir):
    root = Path(data_dir)
    # Build BOTH same-codebase (42 vs 62746, df=1 per rung) and 3-seed (0, 42, 62746, df=2 per rung)
    out = {"same_codebase_42_62746": {}, "all_3seed": {}}
    metrics = ("hellaswag/acc_norm", "hellaswag/gold_lpc", "arc_easy/acc_norm", "arc_easy/gold_lpc")
    per_rung = {}
    for slug, flops in FIT_RUNGS:
        per_rung[slug] = {}
        for s in ("default", "seed42", "seed62746"):
            p = root / f"p1-{slug}-{s}.json.gz"
            if not p.exists():
                raise SystemExit(f"Missing {p}")
            per_rung[slug][s] = extract_blind_metrics(p)

    for track, seed_list in [("same_codebase_42_62746", ("seed42", "seed62746")), ("all_3seed", ("default", "seed42", "seed62746"))]:
        for m in metrics:
            rows = []
            for slug, flops in FIT_RUNGS:
                ys = [per_rung[slug][s][m][0] for s in seed_list]
                se2_ref = per_rung[slug][seed_list[0]][m][1]
                rows.append({
                    "rung": slug,
                    "logc": math.log10(flops),
                    "df": len(seed_list) - 1,
                    "s2": float(np.var(ys, ddof=1)),
                    "se2": float(se2_ref),
                    "mean": float(np.mean(ys)),
                })
            out[track][m] = fit_group(rows)

    dest = HERE / "forecasts" / "delphi_blind.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"Wrote committed blind forecasts to {dest}")
    for track in out:
        print(f"=== {track} ===")
        for m, g in out[track].items():
            print(f"  {m:20s} F2 c={g['f2']['c']:.2f} | 1e21 F1={g['targets']['1e21']['f1_seed_sd']:.5f} B3={g['targets']['1e21']['b3_seed_sd']:.5f}")


if __name__ == "__main__":
    main(sys.argv[1])
