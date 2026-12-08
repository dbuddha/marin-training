import csv
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "marin_mixture_research" / "data"
TASKS = ["arc_challenge", "arc_easy", "boolq", "csqa", "hellaswag", "mmlu", "openbookqa", "piqa", "socialiqa", "winogrande"]


def datadecide():
    d = {}
    for p in sorted((DATA / "datadecide-extract-common").glob("*.parquet")):
        if p.stem == "dolma1.7-no-math-no-code":
            continue
        t = pq.read_table(p, columns=["size", "seed", "task", "correct", "gold_lpc"])
        key = np.array([f"{a}|{b}|{c}" for a, b, c in zip(t["size"].to_pylist(), t["seed"].to_pylist(), t["task"].to_pylist())])
        x, lpc = t["correct"].to_numpy().astype(float), t["gold_lpc"].to_numpy().astype(float)
        for k in np.unique(key):
            m = key == k
            d[(p.stem, *k.split("|"))] = {"acc": x[m].mean(), "acc_v": x[m].var(ddof=1) / m.sum(), "lpc": lpc[m].mean()}
    return d


def pair_da(score, truth, idx):
    i, j = np.triu_indices(len(idx), 1)
    a, b = idx[i], idx[j]
    a, b = a[a != b], b[a != b]
    return np.mean(np.sign(score[a] - score[b]) == np.sign(truth[a] - truth[b]))


d = datadecide()
R = sorted({k[0] for k in d})
S = {(r, z): sorted({k[2] for k in d if k[:2] == (r, z)}) for r in R for z in ["150M", "300M", "1B"]}
full = np.arange(len(R))


def macro(r, z, s, tasks=TASKS):
    return np.mean([d[(r, z, s, t)]["acc"] for t in tasks]), sum(d[(r, z, s, t)]["acc_v"] for t in tasks) / len(tasks) ** 2


def c2(tasks):
    y = [[macro(r, "150M", s, tasks) for s in S[r, "150M"]] for r in R]
    return float(np.mean([np.var([a for a, _ in x], ddof=1) for x in y]) / np.mean([np.mean([v for _, v in x]) for x in y]))


def same_recipe(tasks, threshold):
    k = n = 0
    for r in R:
        for a, b in combinations(S[r, "300M"], 2):
            (ya, va), (yb, vb) = macro(r, "300M", a, tasks), macro(r, "300M", b, tasks)
            k += abs(ya - yb) > threshold(math.sqrt(va + vb))
            n += 1
    return [int(k), n]


truth = np.array([np.mean([macro(r, "1B", s)[0] for s in S[r, "1B"]]) for r in R])
gap, se, ok = [], [], []
for i in range(3):
    for a, b in combinations(range(len(R)), 2):
        (ya, va), (yb, vb) = macro(R[a], "300M", S[R[a], "300M"][i]), macro(R[b], "300M", S[R[b], "300M"][i])
        gap.append(abs(ya - yb))
        se.append(math.sqrt(va + vb))
        ok.append(np.sign(ya - yb) == np.sign(truth[a] - truth[b]))
gap, se, ok = np.array(gap), np.array(se), np.array(ok)
c = c2(TASKS)
variance = np.mean([np.var([macro(r, "150M", s)[0] for s in S[r, "150M"]], ddof=1) for r in R])
band = 1.96 * math.sqrt(2 * variance)


out = {"q3_boolq": {
    "c2_150M": c, "c2_150M_without_boolq": c2([t for t in TASKS if t != "boolq"]),
    "unpaired_false_calls": same_recipe(TASKS, lambda e: 1.96 * e),
    "unpaired_false_calls_without_boolq": same_recipe([t for t in TASKS if t != "boolq"], lambda e: 1.96 * e),
    "fixed_band_from_150M": {"band": float(band), "false_calls": same_recipe(TASKS, lambda e: band),
                             "accuracy_when_called": float(ok[gap > band].mean())},
    "band_1pct_false_calls": [int(sum(abs(a - b) > 0.005 * (a + b) for r in R for a, b in combinations([macro(r, "300M", s)[0] for s in S[r, "300M"]], 2))), 3 * len(R)],
}}

cands = [(t, m) for t in TASKS for m in ("acc", "lpc")]
v = {(z, c): np.array([[d[(r, z, s, c[0])][c[1]] for s in S[r, z]] for r in R]) for z in ["150M", "300M"] for c in cands}
mac = np.array([[macro(r, "300M", s)[0] for s in S[r, "300M"]] for r in R])
rng = np.random.default_rng(221)
diff = []
for _ in range(2000):
    b = rng.integers(0, len(R), len(R))
    pick = max(cands, key=lambda c: v["150M", c][b].mean(1).std(ddof=1) / math.sqrt(v["150M", c][b].var(axis=1, ddof=1).mean()))
    diff.append(np.mean([pair_da(v["300M", pick][:, s], truth, b) - pair_da(mac[:, s], truth, b) for s in range(3)]))
out["q1_datadecide_repicked_ci95"] = [float(x) for x in np.quantile(diff, [0.025, 0.975])]


def read(name):
    with open(DATA / "mariner-data" / "data" / name / f"{name}.csv") as f:
        return list(csv.DictReader(f))


meta = read("tasks")
obe = sorted(t["task_id"] for t in meta if t["objective"] == "obe_easy")
family = {t["task_id"]: t["family"] for t in meta}
code = np.array([family[t] in ("Code", "Math") for t in obe])
runs = {n: {r["run_label"]: r for r in read(n) if r["design_kind"] == "sampled"} for n in ["swarm_llama_160m_1p2b", "swarm_llama_200m_6b"]}
labels = sorted(runs["swarm_llama_160m_1p2b"])
small, large = (np.array([[float(x[r][f"bpb__{t}"]) for t in obe] for r in labels]) for x in runs.values())
cov = np.cov(large / len(obe), rowvar=False)
target = large[:, ~code].mean(1)
every = np.arange(len(labels))
out["q1_swarm"] = {
    "code_math_share_of_target_variance": float(cov[code].sum() / cov.sum()),
    "mbpp_problem_tasks": int(sum(t.startswith("mt_mbpp") or t == "mbpp" for t in obe)),
    "qa_target_sciq": float(pair_da(small[:, obe.index("sciq")], target, every)),
    "qa_target_qa_average": float(pair_da(small[:, ~code].mean(1), target, every)),
}

names = json.loads((HERE / "datadecide_ppl_names.json").read_text())
rows = pq.read_table(DATA / "DataDecide-ppl-results" / "train-00000-of-00001.parquet").to_pylist()
corpora = [k for k in rows[0] if k.startswith("eval/")]
ppl = {}
for x in rows:
    if x["params"] == "300M" and x["step"] == 45000 and names.get(x["data"]) in R:
        ppl.setdefault(names[x["data"]], {})[x["seed"]] = -float(np.mean([math.log(x[k]) for k in corpora]))
seeds = sorted({s for x in ppl.values() for s in x})
P = np.array([[ppl[r][s] for s in seeds] for r in R])
rng = np.random.default_rng(221)
boot = []
for _ in range(4000):
    b = rng.integers(0, len(R), len(R))
    boot.append(np.mean([pair_da(P[:, s], truth, b) for s in range(3)]))
pr = pq.read_table(DATA / "DataDecide-ppl-results" / "train-00000-of-00001.parquet",
                   filters=[("params", "=", "90M"), ("step", "=", 29901)]).to_pylist()
er = pq.read_table(DATA / "DataDecide-eval-results" / "macro_avg-00000-of-00001.parquet",
                   filters=[("params", "=", "1B"), ("step", "=", 69369), ("task", "=", "olmes_10_macro_avg")]).to_pylist()
keys = sorted(k for k in pr[0] if k.endswith("/Perplexity"))
recipes = sorted({x["data"] for x in pr})
loss = np.array([np.mean([np.log([x[k] for k in keys]) for x in pr if x["data"] == r]) for r in recipes])
seen = np.array([np.mean([json.loads(x["metrics"])["primary_metric"] for x in er if x["data"] == r]) for r in recipes])
i, j = np.triu_indices(len(recipes), 1)
out["q5_datadecide"] = {
    "perplexity_da": float(np.mean([pair_da(P[:, s], truth, full) for s in range(3)])),
    "perplexity_da_ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
    "october_90M_pilot_da": float(np.mean(np.sign(loss[j] - loss[i]) == np.sign(seen[i] - seen[j]))),
}

with open(HERE / "ledger" / "runs_part7.csv") as f:
    runs7 = list(csv.DictReader(f))
grid = np.full((6, 6), np.nan)
for r in runs7:
    if r["arm"] == "grid_6x6":
        grid[int(r["init_seed"]), int(r["data_seed"])] = float(r["paloma16_final"])


def components(g):
    gm, rm, cm = g.mean(), g.mean(1, keepdims=True), g.mean(0, keepdims=True)
    mse = ((g - rm - cm + gm) ** 2).sum() / 25
    vi = max(0, (6 * ((rm - gm) ** 2).sum() / 5 - mse) / 6)
    vd = max(0, (6 * ((cm - gm) ** 2).sum() / 5 - mse) / 6)
    return vi, vd, mse


vi, vd, mse = components(grid)
rng = np.random.default_rng(0)
shares = []
for _ in range(20000):
    x = rng.normal(0, math.sqrt(vi), (6, 1)) + rng.normal(0, math.sqrt(vd), (1, 6)) + rng.normal(0, math.sqrt(mse), (6, 6))
    a, b, e = components(x)
    shares.append(e / (a + b + e))
reruns = {}
for r in runs7:
    if "nondet" in r["arm"]:
        reruns.setdefault((r["init_seed"], r["data_seed"]), []).append(float(r["paloma16_final"]))
out["q6"] = {
    "interaction_share": float(mse / (vi + vd + mse)),
    "interaction_share_ci95": [float(x) for x in np.quantile(shares, [0.025, 0.975])],
    "fixed_seed_rerun_variance_over_seed_variance": float(np.mean([np.var(x, ddof=1) for x in reruns.values()]) / (vi + vd + mse)),
}

sft = json.loads((HERE / "results" / "part6_paloma_and_sft.json").read_text())["part6b_12seed_sft_gen"]
out["sft_gsm8k_rollout_share_one_rollout"] = sft["benchmarks"]["gsm8k"]["k_curve"]["1"]["rollout_share_of_recipe_var"]

rel = {r["task_id"]: r["snr"] for r in pq.read_table(DATA / "mariner-data" / "data" / "fits" / "fits_reliability.parquet").to_pylist() if r["source_table"] == "snr_fit_components" and r["task_id"]}
base = pair_da(small.mean(1), large.mean(1), every)
out["snr_filters"] = {"R1_51_tasks": float(base)}
for th in [2, 5, 8]:
    keep = np.array([rel[t] >= th for t in obe])
    da = pair_da(small[:, keep].mean(1), large.mean(1), every)
    out["snr_filters"][f"snr_ge_{th}"] = {"tasks": int(keep.sum()), "accuracy": float(da), "diff_from_R1": float(da - base)}

(HERE / "results" / "claim_checks.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
