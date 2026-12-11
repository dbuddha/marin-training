import csv
import hashlib
import json
import math
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MD = HERE.parents[0] / "marin_mixture_research/data/mariner-data/data"
SYNTH = os.environ.get("P28_SYNTH")
NEW = HERE / "results/p28_units.json"
OUT = Path(os.environ["P28_OUT"]) if SYNTH else HERE / "results/p28_analysis.json"
P, L, T = "qwen3_360m_1p6b", "llama_160m_1p2b", "llama_200m_6b"
REPS = [f"proportional_repeat_{i:02d}" for i in range(10)]
N_INST, B, WIDTH, MIN_N = 68830, 2000, 0.1, 100
EXCLUDED = (HERE / "pod/p28/excluded.txt").read_text().split()


def rows(sw):
    with open(MD / f"swarm_{sw}" / f"swarm_{sw}.csv") as f:
        return {r["run_label"]: r for r in csv.DictReader(f)}


def complete(v):
    return sum(x[3] for x in v["units"].values()) == N_INST


R = {sw: rows(sw) for sw in (P, L, T)}
U = {k: v for k, v in json.loads((HERE / "results/p9_units.json").read_text()).items() if complete(v)}
U |= {k: v for k, v in json.loads((HERE / "results/p24_units.json").read_text()).items()
      if complete(v) and v.get("scorer") == "official"}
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

sampled = sorted(k for k in R[P] if all(R[sw].get(k, {}).get("design_kind") == "sampled" for sw in (P, L, T)))
SEEN = [k for k in sampled if f"{T}/{k}" in U]
ORDER9 = [f"run_{i:05d}" for i in np.random.default_rng(221).permutation(np.arange(2, 240))]
FRESH = [k for k in ORDER9 if k in set(sampled) and k not in set(SEEN)]
assert len(sampled) == 238 and len(SEEN) == 50 and len(FRESH) == 188
assert all(f"{P}/{k}" in U for k in sampled) and all(f"{sw}/{r}" in U for sw in (P, L, T) for r in REPS)
FRESH_SHA = hashlib.sha256(",".join(FRESH).encode()).hexdigest()

if SYNTH:
    rng = np.random.default_rng(int(SYNTH))
    fake = lambda k: {"units": {u: [x[0] + rng.normal(0, 0.02)] + x[1:] for u, x in U[f"{P}/{k}"]["units"].items()},
                      "scorer": "official", "source": "synthetic"}
    U = {k: v for k, v in U.items() if not k.startswith(f"{T}/")} | {f"{T}/{k}": fake(k) for k in SEEN + REPS}

Q_NAMES = ["qwen3_accuracy_half_a", "qwen3_uncheatable_bpb", "qwen3_obe_easy_bpb", "qwen3_skill_bpb_half_a",
           "qwen3_accuracy_half_b_shares_problems", "qwen3_task_bpb_half_b_shares_problems",
           "qwen3_qa25_bpb_shares_problems", "qwen3_accuracy_all20_shares_problems", "llama200_own_half_a"]
L_NAMES = ["llama160_accuracy_half_a", "llama160_uncheatable_bpb", "llama160_skill_bpb_half_a"]


def spec(name, a, b):
    sw = {"qwen3": P, "llama160": L, "llama200": T}[name.split("_")[0]]
    if "accuracy_half_a" in name or name == "llama200_own_half_a":
        return sw, "acc", a
    if "accuracy_half_b" in name:
        return sw, "acc", b
    if "accuracy_all20" in name:
        return sw, "acc", KEEP
    if "uncheatable" in name:
        return sw, "bpb", ["bpb__uncheatable"]
    if "obe_easy" in name:
        return sw, "bpb", ["bpb__obe_easy"]
    if "skill_bpb_half_a" in name:
        return sw, "bpb", [f"bpb__{u}" for u in a]
    if "task_bpb_half_b" in name:
        return sw, "bpb", [f"bpb__{u}" for u in b]
    return sw, "bpb", QA


def val(src, sw, kind, cols, k):
    if kind == "acc":
        return float(np.mean([src[f"{sw}/{k}"]["units"][u][0] for u in cols]))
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


def scores(labels, src, names):
    n = len(labels)
    V = {k: np.zeros((n, n)) for k in names}
    per = {k: [] for k in names}
    ceil = {k: [] for k in names}
    for a, b in SPLITS:
        t = np.array([val(src, T, "acc", b, k) for k in labels])
        r_t = rel(t, [val(src, T, "acc", b, r) for r in REPS])
        for k in names:
            sw, kind, cols = spec(k, a, b)
            p = np.array([val(src, sw, kind, cols, x) for x in labels])
            v = vmat(p, t)
            V[k] += v / len(SPLITS)
            per[k].append(v.sum() / (n * n - n))
            ceil[k].append(ceiling(rel(p, [val(src, sw, kind, cols, r) for r in REPS]), r_t))
    return V, {k: np.array(x) for k, x in per.items()}, {k: float(np.mean(x)) for k, x in ceil.items()}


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


def block(labels, src, names, ds):
    n = len(labels)
    V, per, ceil = scores(labels, src, names)
    bs = boot(V, n)
    point = {k: float(v.sum() / (n * n - n)) for k, v in V.items()}
    out = {"mixtures": n, "pairs": n * (n - 1) // 2,
           "A_vs_llama200_accuracy_half_b": {k: {"A": point[k], "ci95": ci(bs[k]), "ceiling": ceil[k],
                                                 "split_range95": ci(per[k])} for k in names}}
    for name, pred, comp, role in ds:
        lo, hi = ci(bs[pred] - bs[comp])
        out[name] = {"role": role, "predictor": pred, "comparator": comp, "D": point[pred] - point[comp],
                     "ci95": [lo, hi], "full_width": hi - lo, "label": verdict(lo, hi, n),
                     "split_range95": ci(per[pred] - per[comp])}
    return out


def report(labels, src):
    out = block(labels, src, Q_NAMES, [
        ("D_primary", "qwen3_accuracy_half_a", "qwen3_uncheatable_bpb", "primary"),
        ("D_obe_easy", "qwen3_accuracy_half_a", "qwen3_obe_easy_bpb", "secondary; OBE Easy partly shares problems with the target"),
        ("D_same_skill", "qwen3_accuracy_half_a", "qwen3_skill_bpb_half_a", "secondary"),
        ("D_same_task_vs_uncheatable", "qwen3_accuracy_half_b_shares_problems", "qwen3_uncheatable_bpb",
         "secondary; predictor shares problems with the target"),
        ("D_same_task_vs_same_task_bpb", "qwen3_accuracy_half_b_shares_problems", "qwen3_task_bpb_half_b_shares_problems",
         "secondary; both share problems with the target")])
    lab = {k: out[k]["label"] for k in ("D_primary", "D_obe_easy", "D_same_skill")}
    out["wording"] = ("accuracy beats BPB" if set(lab.values()) == {"accuracy ranks better"} else
                      "accuracy beats corpus perplexity (Uncheatable), not every BPB" if lab["D_primary"] == "accuracy ranks better"
                      else "no unqualified claim")
    lab_l = [k for k in labels if f"{L}/{k}" in src]
    out["llama160_block"] = block(lab_l, src, L_NAMES, [
        ("D_llama160", "llama160_accuracy_half_a", "llama160_uncheatable_bpb",
         "secondary; Llama 160M shares the per-mixture data seed and family with the target"),
        ("D_llama160_same_skill", "llama160_accuracy_half_a", "llama160_skill_bpb_half_a",
         "secondary; Llama 160M shares the per-mixture data seed and family with the target")])
    out["llama160_block"]["missing_llama160_accuracy"] = [k for k in labels if k not in lab_l]
    return out


def main():
    assert set(EXCLUDED) <= set(FRESH), "excluded.txt names a mixture outside the fresh set"
    res = {"design": {"fresh": len(FRESH), "fresh_sha256": FRESH_SHA, "seen_200m_accuracy": len(SEEN), "groups": G,
                      "splits_ordered": len(SPLITS), "bootstrap": B, "width_rule": WIDTH, "min_mixtures": MIN_N,
                      "synthetic": bool(SYNTH)}}
    res["dry_run_seen"] = report(SEEN, U)
    w = res["dry_run_seen"]["D_primary"]["full_width"]
    w24 = json.loads((HERE / "results/p24_analysis.json").read_text())["final"]["D_primary"]["full_width"]
    res["planning"] = {"from_seen_dry_run": {str(n): w * math.sqrt(len(SEEN) / n) for n in (100, 125, 150, 188)},
                       "from_part24_final_179": {str(n): w24 * math.sqrt(179 / n) for n in (100, 125, 150, 188)}}
    res["final"] = None
    status = 0
    if SYNTH:
        new = {f"{T}/{k}": fake(k) for k in FRESH if k != FRESH[150]}
    elif NEW.exists():
        new = {k: v for k, v in json.loads(NEW.read_text()).items() if complete(v) and v.get("scorer") == "official"}
    else:
        new = None
        print(f"{NEW.name} missing: no new Llama 200M/6B accuracy yet, final section not computed", file=sys.stderr)
        status = 2
    if new is not None:
        assert all(k.split("/")[0] == T and k.split("/")[1] in set(FRESH) for k in new), "new outputs outside the fresh set"
        done = []
        for k in FRESH:
            if k in EXCLUDED:
                continue
            if f"{T}/{k}" not in new:
                break
            done.append(k)
        missing = [k for k in FRESH if f"{T}/{k}" not in new and k not in EXCLUDED]
        if len(done) < 3:
            print(f"only {len(done)} complete mixtures in the fixed order; final section not computed", file=sys.stderr)
            status = 2
        else:
            res["final"] = report(done, {**U, **new})
            res["final"].update(prefix=len(done), complete_outside_prefix=len(new) - len(done), missing=missing,
                                excluded=EXCLUDED)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"design": res["design"], "planning": res["planning"],
                      "final_D": None if res["final"] is None else res["final"]["D_primary"]}, indent=1))
    sys.exit(status)


if __name__ == "__main__":
    main()
