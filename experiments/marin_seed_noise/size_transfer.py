import json
import math

import numpy as np

from swarm_select import HERE, TASKS, load

SW = {"S": "swarm_llama_160m_1p2b", "M": "swarm_qwen3_360m_1p6b", "L": "swarm_llama_200m_6b"}
P9 = {"S": "llama_160m_1p2b", "M": "qwen3_360m_1p6b", "L": "llama_200m_6b"}
fam = lambda o, f: [f"bpb__{t['task_id']}" for t in TASKS if t["objective"] == o and t["family"] == f]
code = fam("obe_easy", "Code")
SCORES = {
    "qa": fam("obe_easy", "Question answering"),
    "math": fam("obe_easy", "Math"),
    "code": [c for c in code if "mt_mbpp" not in c],
    "code_translations": [c for c in code if "mt_mbpp" in c],
    "broad_language": fam("uncheatable", "Broad language"),
    "scientific": fam("uncheatable", "Scientific"),
    "unc_code": fam("uncheatable", "Code"),
    "obe_easy": ["bpb__obe_easy"],
    "uncheatable": ["bpb__uncheatable"],
}
SAME = {k: k for k in SCORES}
STEPS = [("S", "M"), ("M", "L"), ("S", "L")]
B = 2000


def table(t):
    rows = load(t)
    get = lambda r: {k: -np.mean([float(r[c]) for c in v]) for k, v in SCORES.items()}
    mix = {r["run_label"]: get(r) for r in rows if r["design_kind"] == "sampled"}
    reps = [get(r) for r in rows if r["design_kind"] == "repeat"]
    return mix, reps


def vmat(p, t):
    s = np.sign(p[:, None] - p[None, :]) * np.sign(t[:, None] - t[None, :])
    v = np.where(s > 0, 1.0, np.where(s < 0, 0.0, 0.5))
    np.fill_diagonal(v, 0.0)
    return v


def kendall_acc(p, t, W=None):
    v = vmat(p, t)
    n = len(p)
    if W is None:
        return float(v.sum() / (n * n - n))
    return np.einsum("bi,bi->b", W @ v, W) / (n * n - (W ** 2).sum(1))


def rel(mix, reps):
    return max(0.0, 1 - np.var(reps, ddof=1) / np.var(mix, ddof=1))


def ceiling(rs, rt):
    return 0.5 + math.asin(math.sqrt(rs * rt)) / math.pi


def label(pt, lo, hi, ceil):
    if lo > 0.5:
        return "transfers" if pt >= 0.5 + (ceil - 0.5) / 2 else "weak"
    return "reversed" if hi < 0.5 else "no transfer"


def run_step(a, b, data, keys, extra=None):
    names = sorted(set(data[a][0]) & set(data[b][0]))
    X = {k: np.array([data[a][0][n][k] for n in names]) for k in keys}
    Y = {k: np.array([data[b][0][n][k] for n in names]) for k in keys}
    if extra:
        for side, d in (("a", X), ("b", Y)):
            src = extra[a if side == "a" else b]
            if src is not None:
                d["acc_macro"] = np.array([src[n] for n in names])
    R = {s: {k: rel(np.array([data[s][0][n][k] for n in data[s][0]]), np.array([r[k] for r in data[s][1]])) for k in keys}
         for s in (a, b)}
    rng = np.random.default_rng(221)
    W = np.stack([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(B)]).astype(float)
    out = {"n": len(names), "cells": {}}
    for tk in Y:
        for pk in X:
            pt = kendall_acc(X[pk], Y[tk])
            bs = kendall_acc(X[pk], Y[tk], W)
            lo, hi = np.quantile(bs, [0.025, 0.975])
            ce = ceiling(R[a][pk], R[b][tk]) if pk in R[a] and tk in R[b] else None
            out["cells"][f"{pk}->{tk}"] = {"acc": pt, "ci95": [float(lo), float(hi)], "ceiling": ce,
                                           "label": label(pt, lo, hi, ce) if ce else None, "_boot": bs}
    return out


def diff(step, p1, p2, t):
    x, y = step["cells"][f"{p1}->{t}"], step["cells"][f"{p2}->{t}"]
    d = x["_boot"] - y["_boot"]
    return {"diff": x["acc"] - y["acc"], "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}


def acc_macro():
    U = json.loads((HERE / "results" / "p9_units.json").read_text())
    keep = json.loads((HERE / "results" / "p9_swarm.json").read_text())["kept_units"]
    out = {}
    for s, sw in P9.items():
        out[s] = {k.split("/", 1)[1]: float(np.mean([v["units"][u][0] for u in keep])) for k, v in U.items()
                  if k.startswith(sw + "/")}
    return out


def main():
    data = {s: table(t) for s, t in SW.items()}
    keys = list(SCORES)
    res = {"revision_note": "mariner-data 836a894 local copy", "scores": {k: len(v) for k, v in SCORES.items()},
           "steps": {}}
    for a, b in STEPS:
        res["steps"][f"{a}->{b}"] = run_step(a, b, data, keys)
    ML = res["steps"]["M->L"]
    res["R1_same_minus_obe_at_M_to_L"] = {t: diff(ML, t, "obe_easy", t) for t in keys if t != "obe_easy"}
    res["R2_from_M_minus_from_S_to_L"] = {}
    SL = res["steps"]["S->L"]
    for t in keys:
        d = ML["cells"][f"{t}->{t}"]["_boot"] - SL["cells"][f"{t}->{t}"]["_boot"]
        res["R2_from_M_minus_from_S_to_L"][t] = {"diff": ML["cells"][f"{t}->{t}"]["acc"] - SL["cells"][f"{t}->{t}"]["acc"],
                                                 "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}
    acc = acc_macro()
    r4 = {}
    for a, b in STEPS:
        names = sorted(set(acc[a]) & set(acc[b]) & set(data[a][0]) & set(data[b][0]))
        sub = {s: ({n: data[s][0][n] for n in names}, data[s][1]) for s in (a, b)}
        r4[f"{a}->{b}"] = run_step(a, b, sub, ["obe_easy", "uncheatable", "qa", "math", "code"],
                                   extra={a: acc[a], b: acc[b]})
    res["R4_accuracy_descriptive"] = r4
    strip = lambda d: {k: strip(v) for k, v in d.items() if k != "_boot"} if isinstance(d, dict) else d
    (HERE / "results" / "size_transfer.json").write_text(json.dumps(strip(res), indent=1))
    for st, v in res["steps"].items():
        print(st, v["n"])
        for t in keys:
            same = v["cells"][f"{t}->{t}"]
            best = max(keys, key=lambda p: v["cells"][f"{p}->{t}"]["acc"])
            print(f"  {t:18s} same {same['acc']:.3f} [{same['ci95'][0]:.3f},{same['ci95'][1]:.3f}] ceil {same['ceiling']:.3f} {same['label']:11s} best {best} {v['cells'][f'{best}->{t}']['acc']:.3f}")
    print("R1", {k: [round(v['diff'], 3)] + [round(x, 3) for x in v['ci95']] for k, v in res["R1_same_minus_obe_at_M_to_L"].items()})
    print("R2", {k: [round(v['diff'], 3)] + [round(x, 3) for x in v['ci95']] for k, v in res["R2_from_M_minus_from_S_to_L"].items()})
    for st, v in r4.items():
        print("R4", st, v["n"], {p: round(v["cells"][f"{p}->acc_macro"]["acc"], 3) for p in ["obe_easy", "uncheatable", "qa", "math", "code", "acc_macro"] if f"{p}->acc_macro" in v["cells"]})


if __name__ == "__main__":
    main()
