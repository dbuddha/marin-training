import csv
import json

import numpy as np
from scipy import stats

from noise import DATA

MD = DATA / "mariner-data" / "data"


def load(t):
    with open(MD / t / f"{t}.csv") as f:
        return {r["run_label"]: r for r in csv.DictReader(f)}


tasks = list(csv.DictReader(open(MD / "tasks" / "tasks.csv")))
obe = [t["task_id"] for t in tasks if t["objective"] == "obe_easy"]
unc = {t["task_id"]: float(t["aggregate_weight"]) for t in tasks if t["objective"] == "uncheatable"}
a, b, q = load("swarm_llama_160m_1p2b"), load("swarm_llama_200m_6b"), load("swarm_qwen3_360m_1p6b")
sampled = sorted(k for k in a if a[k]["design_kind"] == "sampled")
f = lambda s, c: np.array([float(s[k][c]) for k in sampled])

for name, s in [("160m", a), ("200m", b), ("qwen", q)]:
    m = np.array([np.mean([float(r[f"bpb__{t}"]) for t in obe]) for r in s.values()])
    u = np.array([sum(w * float(r[f"bpb__{t}"]) for t, w in unc.items()) / sum(unc.values()) for r in s.values()])
    print(f"{name}: runs {len(s)}, sampled {sum(r['design_kind'] == 'sampled' for r in s.values())}, repeats {sum(r['design_kind'] == 'repeat' for r in s.values())}, "
          f"max |obe_easy - mean of 51| {np.max(np.abs(m - [float(r['bpb__obe_easy']) for r in s.values()])):.2e}, "
          f"max |uncheatable - weighted 7| {np.max(np.abs(u - [float(r['bpb__uncheatable']) for r in s.values()])):.2e}")

for c in ["bpb__uncheatable", "bpb__obe_easy"]:
    print(f"Spearman with qwen {c}: 160m {stats.spearmanr(f(a, c), f(q, c)).statistic:.2f}, 200m {stats.spearmanr(f(b, c), f(q, c)).statistic:.2f}")


def kendall_acc(t, p):
    return (1 + stats.kendalltau(t, p).statistic) / 2


reps = lambda s: [r for r in s.values() if r["design_kind"] == "repeat"]
snr = {t: np.std(f(a, f"bpb__{t}"), ddof=1) / np.std([float(r[f"bpb__{t}"]) for r in reps(a)], ddof=1) for t in obe}
top = sorted(snr, key=lambda t: -snr[t])
print("top SNR at 160m:", [(t, round(snr[t], 2)) for t in top[:5]])
truth = f(b, "bpb__obe_easy")
r1, r2 = f(a, "bpb__obe_easy"), f(a, f"bpb__{top[0]}")
print(f"Kendall check: R1 {kendall_acc(truth, r1):.3f}, R2 {kendall_acc(truth, r2):.3f}")

saved = json.load(open(DATA.parents[1] / "marin_seed_noise" / "results" / "swarm_selection.json"))["3A"]["T1"]["contrasts"]["R2-R1"]["ci95"]
for seed in [1, 2]:
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(2000):
        i = rng.choice(len(sampled), len(sampled))
        d.append(kendall_acc(truth[i], r2[i]) - kendall_acc(truth[i], r1[i]))
    print(f"bootstrap seed {seed}: R2 - R1 CI [{np.quantile(d, 0.025):+.3f}, {np.quantile(d, 0.975):+.3f}] (saved, seed 221: {saved})")

for name, small, large in [("160m -> qwen 360m", a, q), ("qwen 360m -> 200m", q, b)]:
    s_snr = {t: np.std(f(small, f"bpb__{t}"), ddof=1) / np.std([float(r[f"bpb__{t}"]) for r in reps(small)], ddof=1) for t in obe}
    pick = max(s_snr, key=s_snr.get)
    tt = f(large, "bpb__obe_easy")
    print(f"exploratory {name}: aggregate {kendall_acc(tt, f(small, 'bpb__obe_easy')):.3f}, "
          f"highest-SNR task {pick} {kendall_acc(tt, f(small, f'bpb__{pick}')):.3f}")
