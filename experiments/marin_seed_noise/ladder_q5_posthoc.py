"""Post hoc, exploratory: can Calvin's ladder test BPB against accuracy above 7.2e18?

The ladder has accuracy only at 1e21, for 4 mixtures with one run each, so any
rule is scored on 6 pairs, and 6 of 6 has exact one-sided p = 1/24. This asks,
after the Part 9 and 9C-L results were seen, whether BPB at 3e18 to 1e21 ranks
those 4 mixtures like 1e21 accuracy on several task sets, and how large the
accuracy gaps are next to seed noise. No label or forecast reads it.
Usage: python ladder_q5_posthoc.py -> results/ladder_q5_posthoc.json
"""
import csv, itertools, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

M = Path(__file__).resolve().parent
D = M.parent / "marin_mixture_research/data/mariner-data/data"
OUT = M / "results/ladder_q5_posthoc.json"

L = list(csv.DictReader(open(D / "ladder/ladder.csv")))
A = list(csv.DictReader(open(D / "ladder_accuracy/ladder_accuracy.csv")))
mix = lambda r: r["method"] + ("_" + r["proposal_objective"] if r["proposal_objective"] != "none" else "")
acc, grp, nex = defaultdict(dict), {}, defaultdict(dict)
for a in A:
    acc[a["observation_id"]][a["task_id"]] = float(a["accuracy"]) / 100
    nex[a["observation_id"]][a["task_id"]] = int(a["n_examples"])
    grp[a["task_id"]] = a["group"]
byid = {r["observation_id"]: r for r in L}
acc_obs = list(acc)
MIX = sorted(mix(byid[o]) for o in acc_obs)  # 4 mixtures with 1e21 accuracy
TASKS = list(acc[acc_obs[0]])
rungs = defaultdict(lambda: defaultdict(list))
for r in L:
    rungs[r["compute_flops"]][mix(r)].append(r)
assert {mix(byid[o]) for o in acc_obs} == set(MIX) and all(byid[o]["compute_flops"] == "1e+21" for o in acc_obs)
P9_KEEP = json.load(open(M / "results/p9_swarm.json"))["kept_units"]  # 20 units, all ladder tasks
GROUP = lambda u: u.split("_")[0] if u.startswith(("arc_", "mmlu_", "basic_skills_")) else u  # Part 28 groups
G14 = sorted({GROUP(u) for u in P9_KEEP})
UNC = [c for c in L[0] if c.startswith("bpb__uncheatable/")]

T_SETS = {"p9_20units": P9_KEEP, "all51": TASKS,
          "qa_mmlu_19": [t for t in TASKS if grp[t] in ("Question answering (lm-eval overlap)", "QA answer selection", "MMLU")],
          "math_code_26": [t for t in TASKS if grp[t] in ("Minerva MATH", "Code", "Code: machine-translated MBPP")]}
target_run = {mix(byid[o]): o for o in acc_obs}
target = lambda tasks: np.array([np.mean([acc[target_run[m]][t] for t in tasks]) for m in MIX])  # higher better


def da(p, t):  # p, t: higher is better
    i, j = np.triu_indices(len(p), 1)
    s = np.sign(p[i] - p[j]) * np.sign(t[i] - t[j])
    return float(np.mean(np.where(s > 0, 1.0, np.where(s < 0, 0.0, 0.5))))


# Exact null: rule order uniform over the 24 permutations; target has no ties.
NULL = np.array([da(np.array(p, float), np.arange(4.0)) for p in itertools.permutations(range(4))])
p_ge = lambda x: float(np.mean(NULL >= x - 1e-12))

PRED_RUNGS = ["3e+18", "2e+19", "3e+20", "1e+21"]


def bpb(rung, col, how="mean"):  # returns higher-is-better (negated BPB) per mixture
    out = []
    for m in MIX:
        rs = rungs[rung][m]
        if how == "seed0":
            rs = [r for r in rs if r["trainer_seed"] == "0"][:1] if rung != "3e+18" or m != "proportional" else \
                [r for r in rs if r["observation_id"].startswith("proportional_3e18-")]
        cols = col if isinstance(col, list) else [col]
        rs = [r for r in rs if all(r[c] != "" for c in cols)]
        out.append(-np.mean([np.mean([float(r[c]) for c in cols]) for r in rs]) if rs else np.nan)
    return np.array(out)


res = {"label": "post hoc / exploratory", "mixtures": MIX, "n_pairs": 6,
       "exact_null_da_dist": {f"{k}/6": float(np.mean(np.isclose(NULL, k / 6))) for k in range(7)},
       "predictor_rung_accuracy_available": sorted({byid[o]["compute_flops"] for o in acc_obs}),
       "runs_per_mixture": {r: {m: len(rungs[r][m]) for m in MIX} for r in PRED_RUNGS},
       "targets": {}, "same_tasks": {}, "disjoint_halves": {}, "noise": {}}
for tn, ts in T_SETS.items():
    t = target(ts)
    res["targets"][tn] = {"n_tasks": len(ts), "values": dict(zip(MIX, map(float, t))),
                          "order_best_first": [MIX[i] for i in np.argsort(-t)]}
    rows = {}
    for rung in PRED_RUNGS:
        for how in (["mean", "seed0"] if rung == "3e+18" else ["mean"]):
            preds = {"uncheatable": bpb(rung, "bpb__uncheatable", how), "obe_easy51": bpb(rung, "bpb__obe_easy", how),
                     "bpb_same_tasks": bpb(rung, [f"bpb__{x}" for x in ts], how)}
            for c in UNC:
                preds[c.split("/")[1]] = bpb(rung, c, how)
            key = rung + ("" if how == "mean" else "_seed0")
            rows[key] = {k: {"da": da(v, t), "p_exact_one_sided": p_ge(da(v, t))} for k, v in preds.items()
                         if not np.isnan(v).any()}
    res["same_tasks"][tn] = rows

# Disjoint halves; Part 28 design: 14 groups of the 20 units, all 3432 splits.
rng = np.random.default_rng(20261224)


def halves_eval(splits):
    out = defaultdict(lambda: defaultdict(list))
    for ha, hb in splits:
        t = target(hb)
        out["acc_1e21_halfA"]["1e+21"].append(da(target(ha), t))
        for rung in ["3e+18", "1e+21"]:
            out["bpb_halfA"][rung].append(da(bpb(rung, [f"bpb__{x}" for x in ha]), t))
            out["uncheatable"][rung].append(da(bpb(rung, "bpb__uncheatable"), t))
    return {k: {r: {"mean_da": float(np.mean(v)), "share_6of6": float(np.mean(np.isclose(v, 1))),
                    "q05_q95": [float(np.quantile(v, .05)), float(np.quantile(v, .95))]} for r, v in d.items()}
            for k, d in out.items()}


sp = []
for c in itertools.combinations(range(14), 7):
    a = [u for u in P9_KEEP if GROUP(u) in {G14[i] for i in c}]
    sp.append((a, [u for u in P9_KEEP if u not in a]))
res["disjoint_halves"]["p9_20units_14groups_3432"] = halves_eval(sp)
sp = []
for _ in range(2000):
    perm = rng.permutation(TASKS)
    sp.append((list(perm[:25]), list(perm[25:])))
res["disjoint_halves"]["all51_random_task_halves_2000"] = halves_eval(sp)
qa = T_SETS["qa_mmlu_19"]
sp = []
for c in itertools.combinations(range(len(qa)), len(qa) // 2):
    if 0 in c:
        a = [qa[i] for i in c]
        b = [x for x in qa if x not in a]
        sp += [(a, b), (b, a)]
res["disjoint_halves"]["qa_mmlu_19_task_halves_9v10_all"] = halves_eval(sp)

# BPB noise: pooled 3e18 trainer-seed SD (data seed fixed); gaps per rung.
def pooled_sd(cols):
    ss, df = 0.0, 0
    for m in rungs["3e+18"]:
        rs = [r for r in rungs["3e+18"][m] if not r["observation_id"].startswith("proportional_")
              and all(r[c] != "" for c in cols)]
        if len(rs) < 2:
            continue
        v = [np.mean([float(r[c]) for c in cols]) for r in rs]
        ss += np.var(v, ddof=1) * (len(v) - 1); df += len(v) - 1
    return math.sqrt(ss / df), df


def gaps(v, sd):
    i, j = np.triu_indices(len(v), 1)
    g = np.abs(v[i] - v[j])
    return {"min": float(g.min()), "median": float(np.median(g)), "min_z_two_run": float(g.min() / (math.sqrt(2) * sd)),
            "pairs_below_2sd_two_run": int((g < 2 * math.sqrt(2) * sd).sum())}


for name, cols in [("uncheatable", ["bpb__uncheatable"]), ("obe_easy51", ["bpb__obe_easy"]),
                   ("bpb_p9_20units", [f"bpb__{x}" for x in P9_KEEP])]:
    sd, df = pooled_sd(cols)
    res["noise"][name] = {"sd_trainer_3e18_4mix_basis": sd, "df": df,
                          "gaps_4mix": {r: gaps(bpb(r, cols), sd) for r in PRED_RUNGS if not np.isnan(bpb(r, cols)).any()}}
# 1e21 accuracy has no repeats: item SE per macro, seed SDs from Part 9.
p9 = json.load(open(M / "results/p9_swarm.json"))["E_noise"]
for tn, ts in T_SETS.items():
    se = [math.sqrt(sum(acc[target_run[m]][x] * (1 - acc[target_run[m]][x]) / nex[target_run[m]][x] for x in ts)) / len(ts)
          for m in MIX]
    t = target(ts)
    i, j = np.triu_indices(4, 1)
    g = np.abs(t[i] - t[j])
    res["noise"][f"acc_{tn}"] = {"item_se_macro_mean": float(np.mean(se)), "gaps": sorted(map(float, g)),
                                 "min_gap_over_sqrt2_ref_sd_0.0025": float(g.min() / (math.sqrt(2) * 0.0025)),
                                 "min_gap_over_sqrt2_ref_sd_0.005": float(g.min() / (math.sqrt(2) * 0.005))}
res["noise"]["ref_acc_macro_seed_sd_3e18_qwen3_20units"] = p9["qwen3_360m_1p6b"]["acc_macro"]["seed_sd"]
res["noise"]["ref_acc_macro_seed_sd_llama200m"] = p9["llama_200m_6b"]["acc_macro"]["seed_sd"]
OUT.write_text(json.dumps(res, indent=1))

print("null", res["exact_null_da_dist"])
for tn in T_SETS:
    print("\nTARGET", tn, res["targets"][tn]["order_best_first"], {k: round(v, 4) for k, v in res["targets"][tn]["values"].items()})
    for rung, d in res["same_tasks"][tn].items():
        print(f"  {rung:12s}", " ".join(f"{k}={v['da']:.2f}" for k, v in d.items()))
for k, d in res["disjoint_halves"].items():
    print("\nHALVES", k)
    for pk, rr in d.items():
        print("  ", pk, {r: (round(v["mean_da"], 3), round(v["share_6of6"], 2)) for r, v in rr.items()})
print(json.dumps(res["noise"], indent=1))
