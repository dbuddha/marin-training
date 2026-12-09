import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA = HERE.parent / "marin_mixture_research/data/mariner-data/data/ladder/ladder.csv"
OBJ = ["bpb__uncheatable", "bpb__obe_easy"]
RUNGS = ["3e+18", "2e+19", "3e+20", "1e+21"]
Z = 1.96 + 0.84

rows = list(csv.DictReader(open(DATA)))
name = lambda r: r["method"] + ("_" + r["proposal_objective"] if r["proposal_objective"] != "none" else "")
MIX = sorted({name(r) for r in rows})


def seeds_needed(sd, g):
    return math.ceil(2 * Z ** 2 * sd ** 2 / g ** 2) if g > 0 else None


def acc(a, b):
    v = [np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]) for i, j in itertools.combinations(range(len(a)), 2)]
    return float(np.mean([1.0 if x > 0 else 0.0 if x < 0 else 0.5 for x in v]))


out = {"mixtures": MIX, "objectives": {}}
for o in OBJ:
    trainer = {m: [float(r[o]) for r in rows if name(r) == m and r["compute_flops"] == "3e+18" and not r["observation_id"].startswith("proportional_noise")] for m in MIX}
    data_prop = [float(r[o]) for r in rows if name(r) == "proportional" and r["compute_flops"] == "3e+18" and r["trainer_seed"] == "0"]
    sd_t = {m: float(np.std(v, ddof=1)) for m, v in trainer.items() if len(v) > 1}
    pooled = math.sqrt(sum((len(v) - 1) * np.var(v, ddof=1) for v in trainer.values() if len(v) > 1) / sum(len(v) - 1 for v in trainer.values()))
    sd_data = float(np.std(data_prop, ddof=1))
    at = {g: {m: float(np.mean([float(r[o]) for r in rows if name(r) == m and r["compute_flops"] == g and not r["observation_id"].startswith("proportional_noise") and (g != "3e+18" or True)])) for m in MIX} for g in RUNGS}
    at["3e+18"] = {m: float(np.mean(trainer[m])) for m in MIX}
    gaps = {}
    for g in RUNGS:
        d = [abs(at[g][a] - at[g][b]) for a, b in itertools.combinations(MIX, 2)]
        gaps[g] = {"min": min(d), "median": float(np.median(d)), "max": max(d), "min_in_sd": min(d) / pooled, "pairs_below_2sd": sum(x < 2 * pooled for x in d), "pairs_below_3sd": sum(x < 3 * pooled for x in d)}
    sd_n = max(pooled, sd_data)
    need = {f"gap_{x}": seeds_needed(sd_n, x) for x in (0.001, 0.002, 0.005)}
    for g in ("2e+19", "1e+21"):
        d = sorted(abs(at[g][a] - at[g][b]) for a, b in itertools.combinations(MIX, 2))
        need[f"smallest_gap_{g}"] = {"gap": d[0], "seeds": seeds_needed(sd_n, d[0])}
        need[f"median_gap_{g}"] = {"gap": float(np.median(d)), "seeds": seeds_needed(sd_n, float(np.median(d)))}
    small = np.array([at["3e+18"][m] for m in MIX])
    transfer = {}
    for g in RUNGS[1:]:
        big = np.array([at[g][m] for m in MIX])
        transfer[g] = {"mean_of_seeds": acc(small, big), "single_seed": [acc(np.array([trainer[m][min(k, len(trainer[m]) - 1)] for m in MIX]), big) for k in range(3)]}
    out["objectives"][o] = {
        "sd_trainer_3e18": sd_t, "sd_trainer_pooled_3e18": pooled, "df_pooled": sum(len(v) - 1 for v in trainer.values()), "n_trainer_seeds": {m: len(v) for m, v in trainer.items()},
        "sd_data_seed_proportional_3e18": sd_data, "n_data_seed": len(data_prop),
        "means": at, "gaps": gaps, "seeds_per_arm_80pct": need, "rank_transfer_from_3e18": transfer,
        "order": {g: sorted(MIX, key=lambda m: at[g][m]) for g in RUNGS},
    }

d = json.load(open(HERE / "results/delphi_ppl_coupling.json"))
out["delphi_uncheatable_seed_sd"] = {r: abs(x) / math.sqrt(2) for r, x in zip(d["rungs"], d["loss"]["uncheatable"])}
json.dump(out, open(HERE / "results/ladder_seed_signal.json", "w"), indent=1)
for o, v in out["objectives"].items():
    print(o, "pooled trainer SD", round(v["sd_trainer_pooled_3e18"], 4), "data SD", round(v["sd_data_seed_proportional_3e18"], 4))
    print("  gaps", {g: (round(x["min"], 4), round(x["median"], 4), round(x["min_in_sd"], 1)) for g, x in v["gaps"].items()})
    print("  seeds", v["seeds_per_arm_80pct"])
    print("  transfer", v["rank_transfer_from_3e18"])
    print("  order", v["order"])
print("delphi", {k: round(x, 4) for k, x in out["delphi_uncheatable_seed_sd"].items()})
