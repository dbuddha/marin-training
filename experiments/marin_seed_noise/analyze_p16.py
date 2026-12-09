import csv
import gzip
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

LOOK, REPO, ROOT, PROBLEMS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
SN = REPO / "experiments/marin_seed_noise"
MD = REPO / "experiments/marin_mixture_research/data/mariner-data/data"
CALDIR = REPO / "local/p14/160m"
S, M, L = "llama_160m_1p2b", "qwen3_360m_1p6b", "llama_200m_6b"
K, B, H = 16, 2000, 0.7
SENTINEL, SENTINEL_STRICT, SENTINEL_TOL = "proportional_repeat_00", 3449 / 4096, 0.02
MARGIN = 0.05
REPS = [f"proportional_repeat_{i:02d}" for i in range(10)]
STRICT = re.compile(r"####\s*(-?[$0-9.,]+)")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(sw):
    with open(MD / f"swarm_{sw}" / f"swarm_{sw}.csv") as f:
        return {r["run_label"]: r for r in csv.DictReader(f)}


R = {sw: rows(sw) for sw in (S, M, L)}
U = json.loads((SN / "results/p9_units.json").read_text())
KEEP = json.loads((SN / "results/p9_swarm.json").read_text())["kept_units"]
sampled = sorted(k for k, r in R[S].items() if r["design_kind"] == "sampled" and k in R[M] and k in R[L])
CAL = [f"run_{i:05d}" for i in np.random.default_rng(221).permutation(np.arange(2, 240))[:20]]
rest = sorted(k for k in sampled if k not in set(CAL))
perm = [str(x) for x in np.random.default_rng(14).permutation(rest)]
PRI = [k for k in perm if f"{S}/{k}" in U or f"{L}/{k}" in U]
ORDER = PRI + [k for k in perm if k not in set(PRI)]
STAGE1, STAGE2 = ORDER[:100], ORDER[100:]
assert len(sampled) == 238 and len(ORDER) == 218 and len(PRI) == 31
assert hashlib.sha256(",".join(ORDER).encode()).hexdigest() == "ecf4de645389ea3497783b7b53096ebdb54915791c107b7a9948ec1855357463"
TASKS = list(csv.DictReader(open(MD / "tasks" / "tasks.csv")))
QA = [f"bpb__{t['task_id']}" for t in TASKS if t["objective"] == "obe_easy" and t["family"] == "Question answering"]
MATH = [c for c in R[S][sampled[0]] if c.startswith("bpb__minerva_math")]
SHARE = [c for c in R[S][sampled[0]] if c.startswith("w__") and "math" in c]
assert len(QA) == 25 and len(MATH) == 7 and len(KEEP) == 20
GOLD = [float(str(json.loads(x)["answer"]).replace(",", "").replace("$", "")) for x in PROBLEMS.read_text().splitlines() if x.strip()]
assert len(GOLD) == 256


def final_number(text):
    m = STRICT.search(text.split("Question:")[0])
    if m is None:
        return None
    try:
        return float(m.group(1).replace("$", "").replace(",", "").strip().rstrip("."))
    except ValueError:
        return None


def read_cell(p):
    c = json.loads(p.read_text())
    t = json.load(gzip.open(str(p)[:-5] + ".txt.gz", "rt"))
    assert c["run"] == p.name.split("__")[0] and c["h"] == H and c["k"] == K and len(c["hits"]) == 256 and len(t) == 256 * K
    x = [final_number(s) for s in t]
    ans = np.array([v is not None for v in x]).reshape(256, K).sum(1)
    hits = np.array([v is not None and v == GOLD[i // K] for i, v in enumerate(x)]).reshape(256, K).sum(1)
    assert (hits == np.array(c["hits"])).all() and abs(c["acc"] - hits.sum() / (256 * K)) < 1e-12
    even = np.arange(256) % 2 == 0
    return {"strict": float(hits.sum() / (256 * K)), "cond": float(hits.sum() / ans.sum()) if ans.sum() else 0.0, "answered": float(ans.sum() / (256 * K)),
            "capped": c["capped"], "sec": c["sec"], "strict_even": float(hits[even].mean() / K), "strict_odd": float(hits[~even].mean() / K), "hits": hits}


def vmat(p, t):
    s = np.sign(p[:, None] - p[None, :]) * np.sign(t[:, None] - t[None, :])
    v = np.where(s > 0, 1.0, np.where(s < 0, 0.0, 0.5))
    np.fill_diagonal(v, 0.0)
    return v


def kacc(p, t, W=None):
    v = vmat(np.asarray(p, float), np.asarray(t, float))
    n = len(v)
    if W is None:
        return float(v.sum() / (n * n - n))
    return np.einsum("bi,bi->b", W @ v, W) / (n * n - (W ** 2).sum(1))


def weights(n, seed=221):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(float)


def ci(x):
    return [float(v) for v in np.quantile(x, [0.025, 0.975])]


def one(p, t, W):
    return {"acc": kacc(p, t), "ci95": ci(kacc(p, t, W))}


def diff(p, c, t, W):
    d = kacc(p, t, W) - kacc(c, t, W)
    lo, hi = ci(d)
    label = "supported" if lo > 0 else "comparator better" if hi < 0 else "not shown"
    return {"n": len(t), "pairs": len(t) * (len(t) - 1) // 2, "acc_hinted": kacc(p, t), "acc_hinted_ci95": ci(kacc(p, t, W)), "acc_comparator": kacc(c, t),
            "acc_comparator_ci95": ci(kacc(c, t, W)), "diff": kacc(p, t) - kacc(c, t), "ci95": [lo, hi], "label": label, "advantage_below_margin": bool(hi < MARGIN)}


def partial(h, b, t, W):
    f = lambda w: (lambda a, c, e: (a - c * e) / np.sqrt((1 - c ** 2) * (1 - e ** 2)))(2 * np.asarray(kacc(h, t, w)) - 1, 2 * np.asarray(kacc(h, b, w)) - 1, 2 * np.asarray(kacc(b, t, w)) - 1)
    return {"tau": float(f(None)), "ci95": ci(f(W))}


def rel(mix, rep):
    return max(0.0, 1 - float(np.var(rep, ddof=1) / np.var(mix, ddof=1)))


def ceiling(a, b):
    return 0.5 + math.asin(math.sqrt(a * b)) / math.pi


def rank_label(lo, hi):
    return "ranks" if lo > 0.5 else "reversed" if hi < 0.5 else "no ranking shown"


bpb = lambda sw, k, cols: -float(np.mean([float(R[sw][k][c]) for c in cols]))
macro = lambda sw, k: float(np.mean([U[f"{sw}/{k}"]["units"][u][0] for u in KEEP]))
arith = lambda sw, k: float(U[f"{sw}/{k}"]["units"]["basic_skills_arithmetic"][0])

calib = {p.name.split("__")[0]: read_cell(p) for p in sorted(CALDIR.glob("*__h0.7.json"))}
assert set(calib) == set(REPS) | set(CAL)
if LOOK == "dry":
    E, cells, sentinels, bad = CAL, {k: calib[k] for k in CAL}, {}, {}
else:
    E = STAGE1 if LOOK == "1" else ORDER
    cells, sentinels, bad, found = {}, {}, {}, []
    for p in sorted(ROOT.glob("*/*__h0.7.json")):
        run, pod = p.name.split("__")[0], p.parent.name
        assert run == SENTINEL or run in ORDER, run
        try:
            c = read_cell(p)
        except Exception as e:
            bad[f"{pod}/{run}"] = type(e).__name__
            continue
        if run == SENTINEL:
            d = c["strict"] - SENTINEL_STRICT
            sentinels[pod] = {"strict": c["strict"], "diff_from_part14": d, "identical_hits": bool((c["hits"] == calib[SENTINEL]["hits"]).all()), "ok": bool(abs(d) <= SENTINEL_TOL)}
        else:
            found.append((run, pod, c))
    held = {pod for pod, s in sentinels.items() if not s["ok"]} | ({pod for _, pod, _ in found} - set(sentinels))
    for run, pod, c in found:
        if pod not in held:
            assert run not in cells, run
            cells[run] = dict(c, pod=pod)
A = [k for k in E if k in cells]
need = len(E) if LOOK == "dry" else math.ceil(0.9 * len(E))
out = {"look": LOOK, "inputs": {"runner_sha256": sha(SN / "pod/p14/hinted_p14.py"), "p9_units_sha256": sha(SN / "results/p9_units.json"), "p9_swarm_sha256": sha(SN / "results/p9_swarm.json"),
                                "problems_sha256": sha(PROBLEMS), "order_sha256": hashlib.sha256(",".join(ORDER).encode()).hexdigest(), "mariner_data_revision": "836a894"},
       "lists": {"calibration": CAL, "priority": PRI, "stage1": STAGE1, "stage2": STAGE2},
       "cells": {"expected": len(E), "complete": len(A), "missing": [k for k in E if k not in cells], "invalid": bad, "enough": len(A) >= need},
       "sentinels": sentinels, "held_pods": sorted(held) if LOOK != "dry" else [], "scores": {k: {x: cells[k][x] for x in ("strict", "cond", "answered", "capped", "sec")} for k in A}}
if len(A) < 10:
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    sys.exit("incomplete")

P = {"hinted_strict": lambda k: cells[k]["strict"], "hinted_cond": lambda k: cells[k]["cond"], "answered": lambda k: cells[k]["answered"],
     "obe": lambda k: bpb(S, k, ["bpb__obe_easy"]), "qa": lambda k: bpb(S, k, QA), "unc": lambda k: bpb(S, k, ["bpb__uncheatable"]), "math": lambda k: bpb(S, k, MATH),
     "math_share": lambda k: sum(float(R[S][k][c] or 0) for c in SHARE)}
T = {"M_acc": lambda k: macro(M, k), "M_arith": lambda k: arith(M, k), "M_obe": lambda k: bpb(M, k, ["bpb__obe_easy"]), "M_math": lambda k: bpb(M, k, MATH),
     "L_obe": lambda k: bpb(L, k, ["bpb__obe_easy"]), "L_math": lambda k: bpb(L, k, MATH)}
vec = lambda f, ks: np.array([f(k) for k in ks])
W = weights(len(A))
X, Y = {p: vec(f, A) for p, f in P.items()}, {t: vec(f, A) for t, f in T.items()}
table = {f"{p}->{t}": dict(one(X[p], Y[t], W), n=len(A)) for t in Y for p in X}
AS, AL = [k for k in A if f"{S}/{k}" in U], [k for k in A if f"{L}/{k}" in U]
if len(AL) >= 10:
    Wl = weights(len(AL))
    for t, f in [("L_acc", lambda k: macro(L, k)), ("L_arith", lambda k: arith(L, k))]:
        for p in P:
            table[f"{p}->{t}"] = dict(one(vec(P[p], AL), vec(f, AL), Wl), n=len(AL))
if len(AS) >= 10:
    Ws = weights(len(AS))
    for t in ("M_acc", "M_arith"):
        for p, f in list(P.items()) + [("acc_macro_S", lambda k: macro(S, k))]:
            table[f"{p}->{t}|S_acc_subset"] = dict(one(vec(f, AS), vec(T[t], AS), Ws), n=len(AS))
    both = [k for k in AS if k in AL]
    if len(both) >= 10:
        Wb = weights(len(both))
        table["acc_macro_S->L_acc"] = dict(one(vec(lambda k: macro(S, k), both), vec(lambda k: macro(L, k), both), Wb), n=len(both))

prim = diff(X["hinted_strict"], X["obe"], Y["M_acc"], W)
if LOOK == "1":
    prim["continue"] = bool(prim["diff"] > 0 and out["cells"]["enough"])
    prim["label"] = "continue to stage 2" if prim["continue"] else "stopped for futility"
if not out["cells"]["enough"]:
    prim["label"] = "incomplete"
out["primary"] = prim
ar = one(X["hinted_strict"], Y["M_arith"], W)
out["secondary"] = {
    "strong_comparator_qa": diff(X["hinted_strict"], X["qa"], Y["M_acc"], W),
    "score_conditional": diff(X["hinted_cond"], X["obe"], Y["M_acc"], W),
    "arithmetic_target": dict(diff(X["hinted_strict"], X["math"], Y["M_arith"], W), rank_label=rank_label(*ar["ci95"])),
    "arithmetic_target_conditional": dict(diff(X["hinted_cond"], X["math"], Y["M_arith"], W), rank_label=rank_label(*one(X["hinted_cond"], Y["M_arith"], W)["ci95"])),
    "partial_tau": {"given_obe": partial(X["hinted_strict"], X["obe"], Y["M_acc"], W), "given_qa": partial(X["hinted_strict"], X["qa"], Y["M_acc"], W)},
}
if LOOK == "2":
    A2 = [k for k in A if k in set(STAGE2)]
    out["secondary"]["stage2_only"] = diff(vec(P["hinted_strict"], A2), vec(P["obe"], A2), vec(T["M_acc"], A2), weights(len(A2)))
relh = {s: rel([cells[k][s] for k in A], [calib[k][s] for k in REPS]) for s in ("strict", "cond", "answered")}
relt = {"M_acc": rel(Y["M_acc"], [macro(M, k) for k in REPS]), "M_arith": rel(Y["M_arith"], [arith(M, k) for k in REPS])}
out["descriptive"] = {
    "table": table, "reliability": {"hinted": relh, "targets": relt, "obe": rel(X["obe"], [bpb(S, k, ["bpb__obe_easy"]) for k in REPS]), "qa": rel(X["qa"], [bpb(S, k, QA) for k in REPS])},
    "ceiling": {"hinted_strict->M_acc": ceiling(relh["strict"], relt["M_acc"]), "hinted_cond->M_acc": ceiling(relh["cond"], relt["M_acc"]), "hinted_strict->M_arith": ceiling(relh["strict"], relt["M_arith"])},
    "split_half_r": float(np.corrcoef([cells[k]["strict_even"] for k in A], [cells[k]["strict_odd"] for k in A])[0, 1]),
    "answered": {"min": float(X["answered"].min()), "median": float(np.median(X["answered"])), "max": float(X["answered"].max()), "r_with_cond": float(np.corrcoef(X["answered"], X["hinted_cond"])[0, 1])},
    "capped_max": float(max(cells[k]["capped"] for k in A)), "mean_strict": float(X["hinted_strict"].mean()), "sd_strict": float(X["hinted_strict"].std(ddof=1)),
    "repeat_mean_strict": float(np.mean([calib[k]["strict"] for k in REPS])), "repeat_sd_strict": float(np.std([calib[k]["strict"] for k in REPS], ddof=1)),
}
OUT.write_text(json.dumps(out, indent=1) + "\n")
show = lambda d: {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in d.items()}
print("cells", out["cells"]["complete"], "of", out["cells"]["expected"])
print("primary", show(prim))
for k, v in out["secondary"].items():
    print(k, {a: show(b) for a, b in v.items()} if k == "partial_tau" else show(v))
print({k: round(v["acc"], 3) for k, v in table.items() if k.endswith("->M_acc")})
print({k: round(v["acc"], 3) for k, v in table.items() if k.endswith("->M_arith")})
print("reliability", out["descriptive"]["reliability"], "ceiling", out["descriptive"]["ceiling"])
