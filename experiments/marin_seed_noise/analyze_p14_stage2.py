import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MD = HERE.parent / "marin_mixture_research/data/mariner-data/data"
SW = {"160m": "swarm_llama_160m_1p2b", "200m": "swarm_llama_200m_6b"}


def rows(size):
    with open(MD / SW[size] / f"{SW[size]}.csv") as f:
        return {r["run_label"]: r for r in csv.DictReader(f)}


R = {s: rows(s) for s in SW}
stage1 = {f"run_{i:05d}" for i in np.random.default_rng(221).permutation(np.arange(2, 240))[:20]}
sampled = sorted(k for k, r in R["160m"].items() if r["design_kind"] == "sampled" and k in R["200m"])
rest = sorted(k for k in sampled if k not in stage1)
STAGE2 = sorted(str(x) for x in np.random.default_rng(14).permutation(rest)[:100])
REPS = [f"proportional_repeat_{i:02d}" for i in range(10)]
MATH = [k for k in R["160m"][STAGE2[0]] if k.startswith("bpb__minerva_math")]


def bpb(size, run, kind):
    r = R[size][run]
    if kind == "math":
        return -np.mean([float(r[c]) for c in MATH])
    return -float(r[f"bpb__{kind}"])


def hinted(size, run, half, root):
    c = json.loads((root / size / f"{run}__h0.7.json").read_text())
    h = np.array(c["hits"]) / c["k"]
    if half is None:
        return float(h.mean())
    return float(h[np.arange(256) % 2 == half].mean())


def acc(t, p):
    i, j = np.triu_indices(len(t), 1)
    return float(np.mean(np.sign(t[i] - t[j]) == np.sign(p[i] - p[j])))


def rel(mix, rep):
    return max(0.0, 1 - np.var(rep, ddof=1) / np.var(mix, ddof=1))


def value(size, kind, half, root, runs):
    return np.array([hinted(size, k, half, root) if kind == "hinted" else bpb(size, k, kind) for k in runs])


def table(root):
    kinds = ["hinted", "math", "obe_easy", "uncheatable"] if root else ["math", "obe_easy", "uncheatable"]
    halves = [(0, 1), (1, 0)]
    rng = np.random.default_rng(221)
    out = {}
    for p in kinds:
        for t in kinds:
            pts, cis, ceil = [], [], []
            for hp, ht in (halves if p == t == "hinted" else [(None, None)]):
                hp = hp if p == "hinted" else None
                ht = ht if t == "hinted" else None
                x, y = value("160m", p, hp, root, STAGE2), value("200m", t, ht, root, STAGE2)
                pts.append(acc(y, x))
                b = []
                for _ in range(2000):
                    i = rng.integers(0, len(x), len(x))
                    b.append(acc(y[i], x[i]))
                cis.append(np.quantile(b, [0.025, 0.975]))
                r1 = rel(x, value("160m", p, hp, root, REPS))
                r2 = rel(y, value("200m", t, ht, root, REPS))
                ceil.append(0.5 + np.arcsin(np.sqrt(r1 * r2)) / np.pi)
            pt, ci, ce = float(np.mean(pts)), np.mean(cis, 0), float(np.mean(ceil))
            label = ("transfers" if pt >= 0.5 + (ce - 0.5) / 2 else "weak") if ci[0] > 0.5 else "reversed" if ci[1] < 0.5 else "no transfer"
            out[f"{p} -> {t}"] = {"accuracy": pt, "ci95": [float(v) for v in ci], "ceiling": ce, "label": label}
    return out


root = Path(sys.argv[1]) if len(sys.argv) > 1 else None
res = {"stage2_runs": STAGE2, "math_tasks": len(MATH), "table": table(root)}
if root:
    rng = np.random.default_rng(221)
    for t in ["hinted", "obe_easy", "uncheatable", "math"]:
        th = 1 if t == "hinted" else None
        y = value("200m", t, th, root, STAGE2)
        x = value("160m", "hinted", 0, root, STAGE2)
        for p in ["math", "obe_easy", "uncheatable"]:
            z = value("160m", p, None, root, STAGE2)
            d = []
            for _ in range(2000):
                i = rng.integers(0, len(x), len(x))
                d.append(acc(y[i], x[i]) - acc(y[i], z[i]))
            res.setdefault("hinted_minus_bpb", {})[f"{p} for {t}"] = {"diff": acc(y, x) - acc(y, z), "ci95": [float(v) for v in np.quantile(d, [0.025, 0.975])]}
name = "p14_stage2.json" if root else "p14_bpb_mirrors.json"
(HERE / "results" / name).write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: v for k, v in res.items() if k != "stage2_runs"}, indent=1))
