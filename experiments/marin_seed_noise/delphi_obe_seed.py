import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
units = json.loads((HERE / "results/p9_units.json").read_text())
groups = json.loads((HERE / "mmlu_groups.json").read_text())
counts = json.loads((HERE / "mmlu_test_counts.json").read_text())
from swarm_select import TASKS

obe = [t["task_id"] for t in TASKS if t["objective"] == "obe_easy"]
Z = 1.96 + 0.84


def obe51(bpb, weighted=True):
    v = []
    for t in obe:
        if t.startswith("mmlu_"):
            subs = groups[t[5:]]
            w = np.array([counts[s] if weighted else 1 for s in subs])
            v.append(float(np.dot(w, [bpb[f"mmlu_{s}:rc:bpb"] for s in subs]) / w.sum()))
        else:
            v.append(next(x for k, x in bpb.items() if k.split(":")[0] == t))
    return float(np.mean(v))


check = {"scorer_gate": "Part 9 gate, Delphi 3e18-default vs official harness, max BPB diff 0.0032"}

rungs = ["3e18", "9e18", "2e19", "3e19", "5e19", "9e19", "2e20", "3e20", "6e20", "1e21", "1e22"]
val = {r: {s: obe51(units[f"delphi/{r}-{s}"]["bpb"]) for s in ("default", "seed42", "seed62746")} for r in rungs}
per = {r: {"values": val[r], "sd_same_code": abs(val[r]["seed42"] - val[r]["seed62746"]) / math.sqrt(2),
           "sd_3seed": float(np.std(list(val[r].values()), ddof=1))} for r in rungs}
mid = ["9e18", "2e19", "3e19", "5e19", "9e19"]
ss = sum(per[r]["sd_same_code"] ** 2 for r in mid)
pooled = math.sqrt(ss / len(mid))
ci = [math.sqrt(ss / stats.chi2.ppf(0.975, len(mid))), math.sqrt(ss / stats.chi2.ppf(0.025, len(mid)))]
unc = json.loads((HERE / "results/delphi_ppl_coupling.json").read_text())["loss"]["uncheatable"]
need = lambda g, s: math.ceil(2 * Z ** 2 * s ** 2 / g ** 2)
ud = json.loads((HERE / "results/delphi_wandb.json").read_text())
val_u = {r: {s: obe51(units[f"delphi/{r}-{s}"]["bpb"], False) for s in ("seed42", "seed62746")} for r in mid}
pooled_u = math.sqrt(sum((val_u[r]["seed42"] - val_u[r]["seed62746"]) ** 2 / 2 for r in mid) / len(mid))
uss = sum(ud["rungs"][r]["uncheatable"]["sd_42_62746"] ** 2 for r in mid)
unc_pooled = math.sqrt(uss / len(mid))
F = ss / uss
ratio = {"unc_pooled_same_pairs": unc_pooled, "sd_ratio": pooled / unc_pooled,
         "sd_ratio_ci95": [math.sqrt(F / stats.f.ppf(0.975, len(mid), len(mid))), math.sqrt(F / stats.f.ppf(0.025, len(mid), len(mid)))],
         "seed_ratio": F}
late = ["2e20", "3e20", "6e20", "1e21", "1e22"]
late_sd = {"obe": math.sqrt(sum(per[r]["sd_same_code"] ** 2 for r in late) / len(late)),
           "unc": math.sqrt(sum(ud["rungs"][r]["uncheatable"]["sd_42_62746"] ** 2 for r in late) / len(late))}
no3e19 = math.sqrt(sum(per[r]["sd_same_code"] ** 2 for r in mid if r != "3e19") / 4)
out = {"check": check, "same_pair_ratio": ratio, "pooled_2e20_1e22": late_sd, "pooled_without_3e19": no3e19, "pooled_unweighted_mmlu": pooled_u, "per_rung": per, "pooled_same_code_9e18_9e19": {"sd": pooled, "ci95": ci, "df": len(mid)},
       "seeds_per_arm": {str(g): {"sd": need(g, pooled), "ci_low": need(g, ci[0]), "ci_high": need(g, ci[1])} for g in (0.002, 0.005, 0.01)},
       "uncheatable_loss_record": unc if not isinstance(unc, dict) or len(json.dumps(unc)) < 4000 else list(unc)}
(HERE / "results/delphi_obe_seed.json").write_text(json.dumps(out, indent=1))
for r in rungs:
    print(r, {k: round(v, 4) for k, v in val[r].items()}, round(per[r]["sd_same_code"], 4), round(per[r]["sd_3seed"], 4))
print(ratio, late_sd, no3e19)
print("pooled", round(pooled, 4), [round(x, 4) for x in ci], out["seeds_per_arm"])
