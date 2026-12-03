import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REG = Path("/tmp/belay_reg/experiments/belay/registry")
PINNED_SHA = "cbdb40d7eb935a5bff791254d09adf61504ba15a"
OUT = HERE / "results" / "belay_registry_audit.json"


def main():
    files = sorted(REG.glob("*.yaml"))
    statuses = Counter()
    all_multi_vars = []
    trim_multi_vars = []
    trial_sds = []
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
                all_multi_vars.append((len(vals) - 1, v, d["id"]))
                trial_sds.append(math.sqrt(v))
                if v < 0.01 ** 2:
                    trim_multi_vars.append((len(vals) - 1, v))
            by_stage.setdefault(st, []).append(float(np.mean(vals)))
        if "d512" in by_stage and "d768" in by_stage:
            d512_vs_d768.append({
                "id": d["id"], "status": d.get("status"),
                "n_d512": len(by_stage["d512"]), "n_d768": len(by_stage["d768"]),
                "best_d512": float(min(by_stage["d512"])), "best_d768": float(min(by_stage["d768"])),
                "median_d512": float(np.median(by_stage["d512"])), "median_d768": float(np.median(by_stage["d768"])),
            })
        if "competitive-d512" in by_stage and "competitive-d1280" in by_stage:
            comp_ladders.append({
                "id": d["id"], "status": d.get("status"),
                "d512": float(np.mean(by_stage["competitive-d512"])),
                "d768": float(np.mean(by_stage["competitive-d768"])) if "competitive-d768" in by_stage else None,
                "d1024": float(np.mean(by_stage["competitive-d1024"])) if "competitive-d1024" in by_stage else None,
                "d1280": float(np.mean(by_stage["competitive-d1280"])),
            })

    df_all = sum(df for df, _, _ in all_multi_vars)
    sd_all = math.sqrt(sum(df * v for df, v, _ in all_multi_vars) / df_all)
    df_trim = sum(df for df, _ in trim_multi_vars)
    sd_trim = math.sqrt(sum(df * v for df, v in trim_multi_vars) / df_trim)
    excluded = [{"id": rid, "sd": round(math.sqrt(v), 5), "df": df} for df, v, rid in all_multi_vars if v >= 0.01 ** 2]

    wins_best = [x for x in d512_vs_d768 if x["best_d512"] <= -0.005]
    wins_med = [x for x in d512_vs_d768 if x["median_d512"] <= -0.005]
    c_wins = [x for x in comp_ladders if x["d512"] <= -0.005]

    out = {
        "source_branch": "marin-community/marin@marin_belay_v1_registry",
        "pinned_sha": PINNED_SHA,
        "n_yaml_files": len(files),
        "statuses": dict(statuses),
        "multi_seed_d512_crn_paired_delta": {
            "note": "Belay delta lists are same-seed paired (variant[s] - baseline[s]), so pooled SD measures CRN-paired delta SD sqrt(2*(1-rho))*sigma, NOT unpaired sqrt(2)*sigma.",
            "unfiltered_all": {"n_trials": len(all_multi_vars), "df": df_all, "pooled_crn_delta_sd": sd_all},
            "trimmed_sd_lt_001": {"n_trials": len(trim_multi_vars), "df": df_trim, "pooled_crn_delta_sd": sd_trim, "excluded_trials": excluded},
            "trial_sd_quantiles": {
                "median": float(np.median(trial_sds)),
                "p75": float(np.quantile(trial_sds, 0.75)),
                "p90": float(np.quantile(trial_sds, 0.90)),
            },
        },
        "d512_to_d768": {
            "note_min_bias": "Ideas often have multiple unmatched trials per stage; both best-of-trials (min, subject to winner's curse) and per-idea median across trials are reported.",
            "n_ideas": len(d512_vs_d768),
            "best_of_trials": {
                "n_wins_at_d512_bar005": len(wins_best),
                "retain_bar005_at_d768": sum(1 for x in wins_best if x["best_d768"] <= -0.005),
                "retain_neg_sign_at_d768": sum(1 for x in wins_best if x["best_d768"] < 0),
                "attenuation_ratio": float(np.mean([x["best_d768"] for x in wins_best]) / np.mean([x["best_d512"] for x in wins_best])),
            },
            "median_of_trials": {
                "n_wins_at_d512_bar005": len(wins_med),
                "retain_bar005_at_d768": sum(1 for x in wins_med if x["median_d768"] <= -0.005),
                "retain_neg_sign_at_d768": sum(1 for x in wins_med if x["median_d768"] < 0),
                "attenuation_ratio": float(np.mean([x["median_d768"] for x in wins_med]) / np.mean([x["median_d512"] for x in wins_med])) if wins_med else None,
            },
            "rows": d512_vs_d768,
        },
        "competitive_4rung_d512_to_d1280": {
            "n_ladders": len(comp_ladders),
            "n_wins_at_d512_bar005": len(c_wins),
            "retain_bar005_at_d1280": sum(1 for x in c_wins if x["d1280"] <= -0.005),
            "retain_neg_sign_at_d1280": sum(1 for x in c_wins if x["d1280"] < 0),
            "attenuation_ratio": float(np.mean([x["d1280"] for x in c_wins]) / np.mean([x["d512"] for x in c_wins])),
            "rows": comp_ladders,
        },
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(f"Wrote {OUT}: unfiltered_SD={sd_all:.5f} (df={df_all}), trimmed_SD={sd_trim:.5f} (df={df_trim}), median={np.median(trial_sds):.5f}, p90={np.quantile(trial_sds,0.90):.5f}")
    print(f"  d512->d768 best: {out['d512_to_d768']['best_of_trials']} | median: {out['d512_to_d768']['median_of_trials']}")
    print(f"  competitive d512->d1280: {out['competitive_4rung_d512_to_d1280']['retain_bar005_at_d1280']}/{len(c_wins)} retain <=-0.005")


if __name__ == "__main__":
    main()
