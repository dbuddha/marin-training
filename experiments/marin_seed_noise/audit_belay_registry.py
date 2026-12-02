import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REG = Path("/tmp/belay_reg/experiments/belay/registry")
OUT = HERE / "results" / "belay_registry_audit.json"


def main():
    files = sorted(REG.glob("*.yaml"))
    statuses = Counter()
    multi_vars = []
    d512_vs_d768 = []
    comp_ladders = []
    for f in files:
        d = yaml.safe_load(f.read_text())
        statuses[d.get("status")] += 1
        by_stage = {}
        for t in d.get("trials") or []:
            st = t.get("stage") or t.get("rung") or t.get("scale") or t.get("kind")
            dl = t.get("loss_delta") if "loss_delta" in t else t.get("delta")
            if isinstance(dl, list):
                vals = [float(x) for x in dl if isinstance(x, (int, float)) and abs(float(x)) < 0.2]
            elif isinstance(dl, (int, float)) and abs(float(dl)) < 0.2:
                vals = [float(dl)]
            else:
                continue
            if not vals:
                continue
            if st == "d512" and len(vals) >= 2:
                v = float(np.var(vals, ddof=1))
                if v < 0.01**2:
                    multi_vars.append((len(vals) - 1, v))
            by_stage.setdefault(st, []).append(float(np.mean(vals)))
        if "d512" in by_stage and "d768" in by_stage:
            d512_vs_d768.append({
                "id": d["id"], "status": d.get("status"),
                "best_d512": float(min(by_stage["d512"])), "best_d768": float(min(by_stage["d768"])),
            })
        if "competitive-d512" in by_stage and "competitive-d1280" in by_stage:
            comp_ladders.append({
                "id": d["id"], "status": d.get("status"),
                "d512": float(by_stage["competitive-d512"][0]),
                "d768": float(by_stage["competitive-d768"][0]) if "competitive-d768" in by_stage else None,
                "d1024": float(by_stage["competitive-d1024"][0]) if "competitive-d1024" in by_stage else None,
                "d1280": float(by_stage["competitive-d1280"][0]),
            })

    tot_df = sum(df for df, _ in multi_vars)
    pooled_sd = math.sqrt(sum(df * v for df, v in multi_vars) / tot_df) if tot_df else None
    wins_512 = [x for x in d512_vs_d768 if x["best_d512"] <= -0.005]
    c_wins = [x for x in comp_ladders if x["d512"] <= -0.005]
    out = {
        "n_yaml_files": len(files),
        "statuses": dict(statuses),
        "multi_seed_d512": {
            "n_trials": len(multi_vars),
            "df": tot_df,
            "pooled_delta_sd": pooled_sd,
            "implied_single_run_sd": pooled_sd / math.sqrt(2.0) if pooled_sd else None,
        },
        "d512_to_d768": {
            "n_ideas": len(d512_vs_d768),
            "n_wins_at_d512_bar005": len(wins_512),
            "retain_bar005_at_d768": sum(1 for x in wins_512 if x["best_d768"] <= -0.005),
            "retain_neg_sign_at_d768": sum(1 for x in wins_512 if x["best_d768"] < 0),
            "mean_best_d512": float(np.mean([x["best_d512"] for x in wins_512])),
            "mean_best_d768": float(np.mean([x["best_d768"] for x in wins_512])),
            "attenuation_ratio": float(np.mean([x["best_d768"] for x in wins_512]) / np.mean([x["best_d512"] for x in wins_512])),
            "rows": d512_vs_d768,
        },
        "competitive_4rung_d512_to_d1280": {
            "n_ladders": len(comp_ladders),
            "n_wins_at_d512_bar005": len(c_wins),
            "retain_bar005_at_d1280": sum(1 for x in c_wins if x["d1280"] <= -0.005),
            "retain_neg_sign_at_d1280": sum(1 for x in c_wins if x["d1280"] < 0),
            "mean_d512_wins": float(np.mean([x["d512"] for x in c_wins])),
            "mean_d1280_wins": float(np.mean([x["d1280"] for x in c_wins])),
            "attenuation_ratio": float(np.mean([x["d1280"] for x in c_wins]) / np.mean([x["d512"] for x in c_wins])),
            "rows": comp_ladders,
        },
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(f"Wrote {OUT}: pooled_delta_sd={pooled_sd:.5f} (df={tot_df}), d512->d768 {out['d512_to_d768']['retain_bar005_at_d768']}/{len(wins_512)}, d512->d1280 {out['competitive_4rung_d512_to_d1280']['retain_bar005_at_d1280']}/{len(c_wins)}")


if __name__ == "__main__":
    main()
