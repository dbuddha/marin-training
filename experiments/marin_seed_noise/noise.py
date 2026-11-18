import csv
import json
import math
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import optimize, stats

DATA = Path(__file__).resolve().parents[1] / "marin_mixture_research/data"
DD = DATA / "datadecide-extract"
HSL = DATA / "hinted-scaling-laws"
HSL_URL = "https://raw.githubusercontent.com/tatsu-lab/hinted-scaling-laws/c0490e53ba8eae58bf5375f6b56956f0d57dad30/data/results/"
RECIPES = ["c4", "dclm-baseline", "dolma1.7", "falcon-with-cc", "fineweb-edu"]
DD_FIT = ["150M", "300M", "530M"]
DD_HELD = ["1B", "750M"]
DD_N = {"150M": 150e6, "300M": 300e6, "530M": 530e6, "750M": 750e6, "1B": 1e9}
DD_PRIMARY = ["arc_easy", "hellaswag", "mmlu"]
DD_TASKS = DD_PRIMARY + ["arc_challenge", "boolq", "csqa", "openbookqa", "piqa", "socialiqa", "winogrande"]
G_FIT = ["3e18", "9e18", "2e19", "3e19", "5e19", "9e19", "2e20", "3e20", "6e20"]
G_HELD = ["1e21", "1e22"]
G_METRICS = [("logit_mix", "0.7"), ("mask", "0.5"), ("logit_mix", "0.5"), ("logit_mix", "1"), ("no_hint", None)]
DF = 2


def loglik(s2, var):
    return stats.chi2.logpdf(DF * s2 / var, DF) + np.log(DF / var)


def hessian(f, x, h=1e-4):
    k = len(x)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            e = np.zeros(k), np.zeros(k)
            e[0][i], e[1][j] = h, h
            H[i, j] = (f(x + e[0] + e[1]) - f(x + e[0] - e[1]) - f(x - e[0] + e[1]) + f(x - e[0] - e[1])) / (4 * h * h)
    return H


def fit_f1(logc, s2, v):
    nll = lambda p: -loglik(s2, np.exp(p[0] + p[1] * logc) + v).sum()
    x0 = np.array([math.log(max(np.mean(s2 - v), np.mean(s2) * 1e-3)), 0.0])
    p = optimize.minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000}).x
    return p, np.linalg.inv(hessian(nll, p))


def fit_f2(se2, s2, v):
    nll = lambda p: -loglik(s2, np.exp(p[0]) * se2 + v).sum()
    p = optimize.minimize(nll, np.array([0.0]), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10}).x
    return p, np.linalg.inv(hessian(nll, p))


def draws(p, cov, n=4000, seed=221):
    return np.random.default_rng(seed).multivariate_normal(p, cov, n)


def dd_table(sizes):
    out = defaultdict(dict)
    for recipe in RECIPES:
        steps = json.loads((DD / f"{recipe}.steps.json").read_text())
        t = pq.read_table(DD / f"{recipe}.parquet", filters=[("size", "in", sizes)])
        g = t.group_by(["size", "seed", "task"]).aggregate([
            ("correct", "mean"), ("correct", "variance", pc.VarianceOptions(ddof=1)), ("correct", "count"),
            ("gold_lpc", "mean"), ("gold_lpc", "variance", pc.VarianceOptions(ddof=1)),
        ]).to_pylist()
        for r in g:
            n = r["correct_count"]
            for metric, y, var in [("acc", r["correct_mean"], r["correct_variance"]),
                                   ("lpc", r["gold_lpc_mean"], r["gold_lpc_variance"])]:
                key = (recipe, r["size"], r["task"], metric)
                out[key][r["seed"]] = {"y": y, "se2": var / n, "v": 0.0}
        for size in sizes:
            N = DD_N[size]
            logc = math.log10(6 * N * steps["shared"][size] * 100 * N / steps["final"][size])
            for key in out:
                if key[0] == recipe and key[1] == size:
                    for d in out[key].values():
                        d["logc"] = logc
    return out


def hsl_file(name):
    path = HSL / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urllib.request.urlretrieve(HSL_URL + name, path)
    return path


def g_table(rungs):
    caps = {r["model"]: float(r["capability"]) for r in csv.DictReader(open(hsl_file("models.csv"))) if r["benchmark"] == "gsm8k"}
    keep = {f"delphi_{b}" for b in rungs}
    out = defaultdict(dict)
    for method, hint in G_METRICS:
        x = defaultdict(list)
        for r in csv.DictReader(open(hsl_file(f"rollouts/gsm8k__{method}.csv"))):
            if r["model"] in keep and (hint is None or r["hint"] == hint):
                p = r["passed"]
                x[(r["model"], r["seed"])].append((p.count("1") / len(p), len(p)))
        for (model, seed), q in x.items():
            a = np.array([u for u, _ in q])
            R = q[0][1]
            n = len(a)
            key = ("delphi", model[7:], method if hint is None else f"{method}@{hint}", "acc")
            out[key][seed] = {"y": a.mean(), "se2": a.var(ddof=1) / n, "v": (a * (1 - a)).sum() / ((R - 1) * n * n), "logc": caps[model]}
    return out


def ref_seed(seeds):
    for s in ["seed-2", "original", "0"]:
        if s in seeds:
            return s


def summarize(table):
    rows = {}
    for key, seeds in table.items():
        d = list(seeds.values())
        ys = np.array([u["y"] for u in d])
        rows[key] = {"s2": float(ys.var(ddof=1)), "v": float(np.mean([u["v"] for u in d])),
                     "se2": float(seeds[ref_seed(seeds)]["se2"]), "logc": d[0]["logc"],
                     "mean": float(ys.mean()), "k": len(d)}
    return rows
