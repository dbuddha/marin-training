import csv
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

from noise import DATA

HERE = Path(__file__).resolve().parent
MD = DATA / "mariner-data"
REVISION = "836a8947703accba292c7e6e7e64add3d247a358"
SMALL, LARGE, QWEN = "swarm_llama_160m_1p2b", "swarm_llama_200m_6b", "swarm_qwen3_360m_1p6b"


def load(t):
    with open(MD / "data" / t / f"{t}.csv") as f:
        return list(csv.DictReader(f))


TASKS = load("tasks")
OBE = sorted(t["task_id"] for t in TASKS if t["objective"] == "obe_easy")
UNC = sorted(t["task_id"] for t in TASKS if t["objective"] == "uncheatable")
PERM = [str(x) for x in np.random.default_rng(221).permutation(OBE)]
HALF_A, HALF_B = sorted(PERM[:26]), sorted(PERM[26:])
COLS = [f"bpb__{t}" for t in OBE + UNC] + ["bpb__obe_easy", "bpb__uncheatable"]
TARGETS = {
    "T1": (("bpb__obe_easy",), ("bpb__obe_easy",), [f"bpb__{t}" for t in OBE]),
    "T2": (("bpb__uncheatable",), ("bpb__uncheatable",), [f"bpb__{t}" for t in UNC]),
    "T3": (tuple(f"bpb__{t}" for t in HALF_B), tuple(f"bpb__{t}" for t in HALF_A), [f"bpb__{t}" for t in HALF_A]),
}


def score(r, cols):
    return float(np.mean([float(r[c]) if r[c] else math.nan for c in cols]))


def swarm(t):
    rows = load(t)
    designs = {r["run_label"]: r for r in rows if r["design_kind"] == "sampled"}
    shared = {r["run_label"]: r for r in rows if r["design_kind"] in ("sampled", "baseline", "deletion")}
    reps = [r for r in rows if r["design_kind"] == "repeat"]
    return designs, shared, reps


def snr(designs, reps, col):
    return float(np.std([score(r, (col,)) for r in designs.values()], ddof=1) / np.std([score(r, (col,)) for r in reps], ddof=1))


def accuracy(t, p, idx):
    i, j = np.triu_indices(len(idx), 1)
    a, b = idx[i], idx[j]
    keep = a != b
    return float(np.mean(np.sign(t[a[keep]] - t[b[keep]]) == np.sign(p[a[keep]] - p[b[keep]])))


def reading(ci):
    r = [name for name, ok in [("replicates Part 2", ci[1] < 0), ("supports one eval", ci[0] > -0.02)] if ok]
    return r or ["inconclusive"]


def picks(designs, reps, name):
    _, agg, cands = TARGETS[name]
    snrs = {c: snr(designs, reps, c) for c in cands}
    ranked = sorted(cands, key=lambda c: -snrs[c])
    rules = {"R1": agg, "R2": (ranked[0],)}
    if name != "T2":
        rules["R3"] = tuple(ranked[:5])
    return snrs, ranked, rules


def run_3a(labels, s, l, sd, sr, lr):
    full = np.arange(len(labels))
    rng = np.random.default_rng(221)
    boots = [rng.choice(len(labels), len(labels)) for _ in range(2000)]
    out = {}
    for name, (truth_cols, _, cands) in TARGETS.items():
        snrs, ranked, rules = picks(sd, sr, name)
        t = np.array([score(l[x], truth_cols) for x in labels])
        p = {k: np.array([score(s[x], v) for x in labels]) for k, v in rules.items()}
        per_task = {c: accuracy(t, np.array([score(s[x], (c,)) for x in labels]), full) for c in cands}
        best = max(per_task, key=per_task.get)
        p["R4"] = np.array([score(s[x], (best,)) for x in labels])
        acc = {k: accuracy(t, v, full) for k, v in p.items()}
        base = [accuracy(t, p["R1"], b) for b in boots]
        contrasts = {}
        for k in [k for k in ("R2", "R3") if k in rules]:
            d = [accuracy(t, p[k], b) - r1 for b, r1 in zip(boots, base)]
            ci = [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
            contrasts[f"{k}-R1"] = {"diff": acc[k] - acc["R1"], "ci95": ci, "reading": reading(ci)}
        out[name] = {"n_mixtures": len(labels), "n_pairs": len(labels) * (len(labels) - 1) // 2,
                     "R2_pick": ranked[0], "R2_snr": snrs[ranked[0]], "R3_picks": ranked[:5] if "R3" in rules else None,
                     "R4_pick": best, "accuracy": acc, "contrasts": contrasts, "snr": snrs, "per_task_accuracy": per_task}
        if name == "T1":
            sigma = float(np.std([score(r, truth_cols) for r in lr], ddof=1))
            i, j = np.triu_indices(len(labels), 1)
            gap = np.abs(t[i] - t[j])
            clear = gap > 3 * math.sqrt(2) * sigma
            out[name].update({"target_sigma": sigma, "clear_pairs": int(clear.sum()),
                              "clear_accuracy": {k: float(np.mean(np.sign(t[i][clear] - t[j][clear]) == np.sign(v[i][clear] - v[j][clear])))
                                                 for k, v in p.items()},
                              "noise_ceiling": float(np.mean(stats.norm.cdf(gap / (math.sqrt(2) * sigma))))})
    return out


def correct(t, p):
    keys = sorted(t)
    return int(sum(np.sign(t[a] - t[b]) == np.sign(p[a] - p[b]) for a, b in combinations(keys, 2))), len(keys) * (len(keys) - 1) // 2


def run_3b(qd, qr):
    L = load("ladder")
    qrep = {r["observation_id"] for r in qr}
    mix = lambda r: f"{r['method']}/{r['proposal_objective']}"
    at = lambda c: [r for r in L if float(r["compute_flops"]) == c]
    one = {mix(r): r for r in at(3e18) if r["trainer_seed"] == "0" and r["observation_id"] not in qrep}
    full = defaultdict(list)
    for r in at(3e18):
        if r["components_available"] == "True":
            full[mix(r)].append(r)
    big = {mix(r): r for r in at(1e21)}
    assert len(one) == 6 and len(big) == 6 and set(one) == set(big) == set(full)
    acc_by_run = defaultdict(list)
    for a in load("ladder_accuracy"):
        acc_by_run[a["observation_id"]].append(float(a["accuracy"]))
    truth_acc = {m: -float(np.mean(acc_by_run[r["observation_id"]])) for m, r in big.items() if r["observation_id"] in acc_by_run}
    out = {"mixtures": sorted(one), "runs_in_mean": {m: len(v) for m, v in full.items()},
           "accuracy_tasks": {m: len(acc_by_run[big[m]["observation_id"]]) for m in truth_acc}}
    for name in ["T1", "T2"]:
        truth_cols, _, cands = TARGETS[name]
        snrs, ranked, rules = picks(qd, qr, name)
        t = {m: score(r, truth_cols) for m, r in big.items()}
        targets = {"bpb": t}
        if name == "T1":
            targets["accuracy"] = truth_acc
        for decide, src in [("seed0", {m: [r] for m, r in one.items()}), ("mean", full)]:
            p = {k: {m: float(np.mean([score(r, v) for r in rs])) for m, rs in src.items()} for k, v in rules.items()}
            for tn, tt in targets.items():
                per_task = {c: correct(tt, {m: float(np.mean([score(r, (c,)) for r in src[m]])) for m in tt})[0] for c in cands}
                best = max(per_task, key=per_task.get)
                res = {k: correct(tt, {m: v[m] for m in tt}) for k, v in p.items()}
                res["R4"] = [per_task[best], res["R1"][1], best]
                out[f"{name}/{decide}/{tn}"] = {"R2_pick": ranked[0], "R3_picks": ranked[:5] if "R3" in rules else None, "correct": res}
    return out


def main():
    sd, s, sr = swarm(SMALL)
    ld, l, lr = swarm(LARGE)
    common = sorted(set(s) & set(l))
    assert all(s[x]["mixture_id"] == l[x]["mixture_id"] for x in common)
    ok = lambda x: all(s[x][c] and l[x][c] for c in COLS)
    res = {"inputs": {"dataset": "Calvin-Xu/mariner-data", "revision": REVISION,
                      "manifest_commit": json.load(open(MD / "MANIFEST.json"))["commit"]},
           "half_a": HALF_A, "half_b": HALF_B}
    for key, labels in [("3A", sorted(sd)), ("3A_all_shared", common)]:
        kept = [x for x in labels if ok(x)]
        res[key] = {"dropped": len(labels) - len(kept), **run_3a(kept, s, l, sd, sr, lr)}
    res["noise"] = {}
    for t in [SMALL, LARGE, QWEN]:
        d, _, r = swarm(t)
        res["noise"][t] = {c: {"repeat_sd": float(np.std([score(x, (c,)) for x in r], ddof=1)),
                               "design_sd": float(np.std([score(x, (c,)) for x in d.values()], ddof=1)),
                               "snr": snr(d, r, c)} for c in COLS}
    qd, _, qr = swarm(QWEN)
    res["3B"] = run_3b(qd, qr)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "swarm_selection.json").write_text(json.dumps(res, indent=1))
    for key in ["3A", "3A_all_shared"]:
        for name in TARGETS:
            o = res[key][name]
            print(f"{key:14s} {name} n={o['n_mixtures']} dropped={res[key]['dropped']} " + " ".join(f"{k}={v:.3f}" for k, v in o["accuracy"].items())
                  + f" | R2={o['R2_pick']} (SNR {o['R2_snr']:.2f}) R4={o['R4_pick']}")
            for c, v in o["contrasts"].items():
                print(f"    {c}: {v['diff']:+.3f} CI [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] {v['reading']}")
        o = res[key]["T1"]
        print(f"    T1 sigma={o['target_sigma']:.5f} clear pairs={o['clear_pairs']} ceiling={o['noise_ceiling']:.3f} "
              + " ".join(f"{k}={v:.3f}" for k, v in o["clear_accuracy"].items()))
    for k, v in res["3B"].items():
        print(f"3B {k}: {v}")


if __name__ == "__main__":
    main()
