import csv
import hashlib
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MD = HERE.parents[0] / "marin_mixture_research/data/mariner-data/data"
NEW = HERE / "results/p24_units.json"
OUT = HERE / "results/p24_analysis.json"
S, M = "llama_160m_1p2b", "qwen3_360m_1p6b"
REPS = [f"proportional_repeat_{i:02d}" for i in range(10)]
N_INST, B, WIDTH, MIN_N = 68830, 2000, 0.1, 100
EXCLUDED = (HERE / "pod/p24/excluded.txt").read_text().split()


def rows(sw):
    with open(MD / f"swarm_{sw}" / f"swarm_{sw}.csv") as f:
        return {r["run_label"]: r for r in csv.DictReader(f)}


R = {sw: rows(sw) for sw in (S, M)}
U = json.loads((HERE / "results/p9_units.json").read_text())
U = {k: v for k, v in U.items() if sum(x[3] for x in v["units"].values()) == N_INST}
KEEP = json.loads((HERE / "results/p9_swarm.json").read_text())["kept_units"]
GROUP = lambda u: u.split("_")[0] if u.startswith(("arc_", "mmlu_", "basic_skills_")) else u
G = sorted({GROUP(u) for u in KEEP})
assert len(KEEP) == 20 and len(G) == 14
SPLITS = []
for c in combinations(range(14), 7):
    a = [u for u in KEEP if GROUP(u) in {G[i] for i in c}]
    SPLITS.append((a, [u for u in KEEP if u not in a]))
assert len(SPLITS) == 3432
QA = [f"bpb__{t['task_id']}" for t in csv.DictReader(open(MD / "tasks/tasks.csv"))
      if t["objective"] == "obe_easy" and t["family"] == "Question answering"]
assert len(QA) == 25

sampled = sorted(k for k, r in R[S].items() if r["design_kind"] == "sampled" and R[M].get(k, {}).get("design_kind") == "sampled")
SEEN = [k for k in sampled if f"{S}/{k}" in U]
ORDER9 = [f"run_{i:05d}" for i in np.random.default_rng(221).permutation(np.arange(2, 240))]
FRESH = [k for k in ORDER9 if k in set(sampled) and k not in set(SEEN)]
assert len(sampled) == 238 and len(SEEN) == 49 and len(FRESH) == 189
assert all(f"{M}/{k}" in U for k in sampled) and all(f"{S}/{r}" in U and f"{M}/{r}" in U for r in REPS)
FRESH_SHA = hashlib.sha256(",".join(FRESH).encode()).hexdigest()


def acc(src, key, units):
    return float(np.mean([src[key]["units"][u][0] for u in units]))


def bpb(sw, k, cols):
    return -float(np.mean([float(R[sw][k][c]) for c in cols]))


def vmat(p, t):
    s = np.sign(p[:, None] - p[None, :]) * np.sign(t[:, None] - t[None, :])
    v = np.where(s > 0, 1.0, np.where(s < 0, 0.0, 0.5))
    np.fill_diagonal(v, 0.0)
    return v


def rel(mix, reps):
    return max(0.0, 1 - np.var(reps, ddof=1) / np.var(mix, ddof=1))


def ceiling(r1, r2):
    return 0.5 + math.asin(math.sqrt(r1 * r2)) / math.pi


def scores(labels, src, with_acc):
    n = len(labels)
    fixed = {"uncheatable_bpb": np.array([bpb(S, k, ["bpb__uncheatable"]) for k in labels]),
             "obe_easy_bpb": np.array([bpb(S, k, ["bpb__obe_easy"]) for k in labels]),
             "qa25_bpb_shares_problems": np.array([bpb(S, k, QA) for k in labels])}
    rep_fixed = {"uncheatable_bpb": [bpb(S, r, ["bpb__uncheatable"]) for r in REPS],
                 "obe_easy_bpb": [bpb(S, r, ["bpb__obe_easy"]) for r in REPS],
                 "qa25_bpb_shares_problems": [bpb(S, r, QA) for r in REPS]}
    V = {k: np.zeros((n, n)) for k in list(fixed) + ["skill_bpb_half_a", "task_bpb_half_b_shares_problems", "qwen3_own_half_a"]
         + (["accuracy_half_a", "accuracy_half_b_shares_problems", "accuracy_all20_shares_problems"] if with_acc else [])}
    per_split = {k: [] for k in V}
    ceil = {k: [] for k in V}
    for a, b in SPLITS:
        t = np.array([acc(U, f"{M}/{k}", b) for k in labels])
        r_t = rel(np.array([acc(U, f"{M}/{k}", b) for k in sampled]), [acc(U, f"{M}/{r}", b) for r in REPS])
        p = dict(fixed)
        p["skill_bpb_half_a"] = np.array([bpb(S, k, [f"bpb__{u}" for u in a]) for k in labels])
        p["task_bpb_half_b_shares_problems"] = np.array([bpb(S, k, [f"bpb__{u}" for u in b]) for k in labels])
        p["qwen3_own_half_a"] = np.array([acc(U, f"{M}/{k}", a) for k in labels])
        reps = dict(rep_fixed)
        reps["qwen3_own_half_a"] = [acc(U, f"{M}/{r}", a) for r in REPS]
        reps["skill_bpb_half_a"] = [bpb(S, r, [f"bpb__{u}" for u in a]) for r in REPS]
        reps["task_bpb_half_b_shares_problems"] = [bpb(S, r, [f"bpb__{u}" for u in b]) for r in REPS]
        if with_acc:
            p["accuracy_half_a"] = np.array([acc(src, f"{S}/{k}", a) for k in labels])
            p["accuracy_half_b_shares_problems"] = np.array([acc(src, f"{S}/{k}", b) for k in labels])
            reps["accuracy_half_b_shares_problems"] = [acc(U, f"{S}/{r}", b) for r in REPS]
            p["accuracy_all20_shares_problems"] = np.array([acc(src, f"{S}/{k}", KEEP) for k in labels])
            reps["accuracy_half_a"] = [acc(U, f"{S}/{r}", a) for r in REPS]
            reps["accuracy_all20_shares_problems"] = [acc(U, f"{S}/{r}", KEEP) for r in REPS]
        for k in V:
            v = vmat(p[k], t)
            V[k] += v / len(SPLITS)
            per_split[k].append(v.sum() / (n * n - n))
            ceil[k].append(ceiling(rel(p[k], reps[k]), r_t))
    return V, {k: np.array(x) for k, x in per_split.items()}, {k: float(np.mean(x)) for k, x in ceil.items()}


def boot(V, n, seed=221, b=B):
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(b)]).astype(float)
    den = n * n - (W ** 2).sum(1)
    return {k: np.einsum("bi,bi->b", W @ v, W) / den for k, v in V.items()}


def ci(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def verdict(lo, hi, n):
    if n < MIN_N or not np.isfinite(hi - lo) or hi - lo > WIDTH:
        return "not answered at the preregistered width"
    if lo > 0:
        return "accuracy ranks better"
    if hi < 0:
        return "BPB ranks better"
    return "no difference outside the interval"


def report(labels, src, with_acc):
    n = len(labels)
    V, per, ceil = scores(labels, src, with_acc)
    bs = boot(V, n)
    point = {k: float(v.sum() / (n * n - n)) for k, v in V.items()}
    out = {"mixtures": n, "pairs": n * (n - 1) // 2,
           "A_vs_qwen3_accuracy_half_b": {k: {"A": point[k], "ci95": ci(bs[k]), "ceiling": ceil[k],
                                              "split_range95": ci(per[k])} for k in V}}
    if with_acc:
        for name, pred, comp, role in [
                ("D_primary", "accuracy_half_a", "uncheatable_bpb", "primary"),
                ("D_obe_easy", "accuracy_half_a", "obe_easy_bpb", "secondary; OBE Easy partly shares problems with the target"),
                ("D_same_skill", "accuracy_half_a", "skill_bpb_half_a", "secondary"),
                ("D_same_task_vs_uncheatable", "accuracy_half_b_shares_problems", "uncheatable_bpb",
                 "secondary; predictor shares problems with the target"),
                ("D_same_task_vs_same_task_bpb", "accuracy_half_b_shares_problems", "task_bpb_half_b_shares_problems",
                 "secondary; both share problems with the target")]:
            lo, hi = ci(bs[pred] - bs[comp])
            out[name] = {"role": role, "predictor": pred, "comparator": comp, "D": point[pred] - point[comp],
                         "ci95": [lo, hi], "full_width": hi - lo, "label": verdict(lo, hi, n),
                         "split_range95": ci(per[pred] - per[comp])}
        lab = {k: out[k]["label"] for k in ("D_primary", "D_obe_easy", "D_same_skill")}
        out["wording"] = ("accuracy beats BPB" if set(lab.values()) == {"accuracy ranks better"} else
                          "accuracy beats corpus perplexity (Uncheatable), not every BPB" if lab["D_primary"] == "accuracy ranks better"
                          else "no unqualified claim")
    return out, V


def plan(dry_width, goal):
    labels = FRESH
    rng = np.random.default_rng(24)
    idx = rng.choice(len(SPLITS), 100, replace=False)
    z = lambda x: (x - x.mean()) / x.std()
    unc = np.array([bpb(S, k, ["bpb__uncheatable"]) for k in labels])
    halves = [(np.array([acc(U, f"{M}/{k}", SPLITS[i][0]) for k in labels]),
               np.array([acc(U, f"{M}/{k}", SPLITS[i][1]) for k in labels])) for i in idx]
    eps = rng.standard_normal(len(labels))
    best = None
    for sd in np.linspace(0.0, 3.0, 31):
        a = np.mean([vmat(z(x) + sd * eps, t).sum() / (len(labels) ** 2 - len(labels)) for x, t in halves])
        if best is None or abs(a - goal) < abs(best[1] - goal):
            best = (sd, a)
    out = {"note": "simulated predictor is Qwen3's own half A accuracy with zero noise (search stopped at its bound)",
           "scaling_from_dry_run": {str(n): dry_width * math.sqrt(49 / n) for n in (100, 125, 150, 189)},
           "simulation": {"noise_sd": best[0], "A_synthetic": best[1], "A_goal": goal}}
    for n in (100, 125, 150, 189):
        sub = np.arange(n)
        Va = sum(vmat((z(x) + best[0] * eps)[sub], t[sub]) for x, t in halves) / len(halves)
        Vu = sum(vmat(unc[sub], t[sub]) for _, t in halves) / len(halves)
        bs = boot({"a": Va, "u": Vu}, n, seed=7, b=500)
        lo, hi = ci(bs["a"] - bs["u"])
        out["simulation"][str(n)] = {"D": float((Va - Vu).sum() / (n * n - n)), "full_width": hi - lo}
    return out


def main():
    assert set(EXCLUDED) <= set(FRESH), "excluded.txt names a mixture outside the fresh set"
    res = {"design": {"fresh": len(FRESH), "fresh_sha256": FRESH_SHA, "seen_160m_accuracy": len(SEEN), "groups": G,
                      "splits_ordered": len(SPLITS), "bootstrap": B, "width_rule": WIDTH}}
    res["known_before_data"], _ = report(FRESH, U, False)
    res["dry_run_seen"], _ = report(SEEN, U, True)
    res["planning"] = plan(res["dry_run_seen"]["D_primary"]["full_width"],
                           res["dry_run_seen"]["A_vs_qwen3_accuracy_half_b"]["accuracy_half_a"]["A"])
    res["final"] = None
    status = 0
    if not NEW.exists():
        print(f"{NEW.name} missing: no new Llama 160M accuracy yet, final section not computed", file=sys.stderr)
        status = 2
    else:
        new = {k: v for k, v in json.loads(NEW.read_text()).items() if sum(x[3] for x in v["units"].values()) == N_INST
               and v.get("scorer") == "official"}
        assert all(k.split("/")[1] in set(FRESH) for k in new), "new outputs outside the fresh set"
        done = []
        for k in FRESH:
            if k in EXCLUDED:
                continue
            if f"{S}/{k}" not in new:
                break
            done.append(k)
        missing = [k for k in FRESH if f"{S}/{k}" not in new and k not in EXCLUDED]
        if len(done) < 3:
            print(f"only {len(done)} complete mixtures in the fixed order; final section not computed", file=sys.stderr)
            status = 2
        else:
            res["final"], _ = report(done, {**U, **new}, True)
            res["final"].update(prefix=len(done), complete_outside_prefix=len(new) - len(done), missing=missing,
                                excluded=EXCLUDED)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("design", "final")} | {"dry_D": res["dry_run_seen"]["D_primary"],
                                                                "planning": res["planning"]}, indent=1))
    sys.exit(status)


if __name__ == "__main__":
    main()
