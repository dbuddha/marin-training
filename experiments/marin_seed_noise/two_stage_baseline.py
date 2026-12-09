import csv
import importlib.util
import json
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / "local" / "p20"
PAPER = "https://raw.githubusercontent.com/tatsu-lab/hinted-scaling-laws/c0490e53ba8eae58bf5375f6b56956f0d57dad30/data/results/"
MARIN = "https://raw.githubusercontent.com/marin-community/marin/608b3012842c99afb233a70bcad04636dbef2746/lib/marin/src/marin/scaling_laws/hinted_fit.py"
FILES = {"no_hint": "rollouts/gsm8k__no_hint.csv", "mask": "rollouts/gsm8k__mask.csv",
         "truncate": "rollouts/gsm8k__truncate.csv", "models": "models.csv", "bpb": "bpb_delphi.csv"}
L10 = ["3e18", "9e18", "2e19", "3e19", "9e19", "2e20", "3e20", "1e21", "1e22", "1e23"]
L12 = ["3e18", "9e18", "2e19", "3e19", "5e19", "9e19", "2e20", "3e20", "6e20", "1e21", "1e22", "1e23"]
PAPER_TWO_STAGE = {9: 0.1628, 8: 0.2300, 7: 0.2304, 6: 0.2347, 5: 0.2364}
PAPER_DELPHI_FORECAST = {7: (0.1931, 0.0735), 8: (0.2081, 0.0355), 9: (0.2184, 0.0171), 10: (0.2210, 0.0606), 11: (0.1165, 0.0189)}


def get(url, name):
    p = CACHE / name
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(urllib.request.urlopen(url, timeout=120).read())
    return p


spec = importlib.util.spec_from_file_location("hinted_fit", get(MARIN, "hinted_fit.py"))
hf = importlib.util.module_from_spec(spec)
sys.modules["hinted_fit"] = hf
spec.loader.exec_module(hf)
K = hf.ForecastKind
METHODS = {hf.HintMethod.MASKING: "mask", hf.HintMethod.TRUNCATION: "truncate"}

ROWS = {k: list(csv.DictReader(open(get(PAPER + f, f.split("/")[-1])))) for k, f in FILES.items()}
CAP = {r["model"]: float(r["capability"]) for r in ROWS["models"]
       if r["benchmark"] == "gsm8k" and r["family"] == "delphi" and r["in_forecasts"] == "True"}
BPB_DELPHI = {r["model"]: float(r["bits_per_byte"]) for r in ROWS["bpb"]}


def table(method, models, seed):
    acc = defaultdict(lambda: defaultdict(list))
    for r in ROWS[method]:
        if r["model"] in models and (seed is None or r["seed"] == seed):
            h = 0.0 if method == "no_hint" else round(float(r["hint"]), 4)
            acc[(r["model"], h)][r["problem_id"]].append(r["passed"].count("1") / len(r["passed"]))
    keys = sorted(acc)
    pids = sorted(acc[keys[0]])
    return keys, pids, np.array([[np.mean(acc[k][p]) for p in pids] for k in keys])


def cells(keys, X):
    return hf.ScoreCells(np.array([CAP[m] for m, _ in keys]), np.array([h for _, h in keys]), X)


def ladder(rungs, seed, bpb=None):
    models = [f"delphi_{r}" for r in rungs]
    keys, pids, X = table("no_hint", models, seed)
    order = np.argsort([CAP[m] for m, _ in keys])
    keys, X = [keys[i] for i in order], X[order]
    assert [m for m, _ in keys] == models
    hinted = {}
    for m, f in METHODS.items():
        k, p, Y = table(f, models, seed)
        assert p == pids
        hinted[m] = cells(k, Y)
    return hf.LadderScores(cells(keys, X), hinted, None if bpb is None else np.array([bpb[r] for r in rungs]))


def gate():
    out = {"l10_two_stage": {}, "l12_sigmoid": {}, "l12_ensemble": {}}
    lad = ladder(L10, "original", {r: BPB_DELPHI[f"delphi_{r}"] for r in L10})
    c, y = lad.unhinted.capability, lad.unhinted.accuracy[-1]
    for t, ref in PAPER_TWO_STAGE.items():
        fc = hf.fit_ladder(lad.up_to(c[t - 1])).forecasts(c[-1])
        out["l10_two_stage"][t] = {"ours": float(abs(fc[K.TWO_STAGE_BASELINE] - y)), "marin": ref}
    lad = ladder(L12, None)
    c, y = lad.unhinted.capability, lad.unhinted.accuracy[-1]
    for t, (rs, re) in PAPER_DELPHI_FORECAST.items():
        fc = hf.fit_ladder(lad.up_to(c[t - 1])).forecasts(c[-1])
        out["l12_sigmoid"][t] = {"ours": float(abs(fc[K.SIGMOID_BASELINE] - y)), "marin": rs}
        out["l12_ensemble"][t] = {"ours": float(abs(fc[K.HINTED_ENSEMBLE] - y)), "marin": re}
    for v in out.values():
        for d in v.values():
            d["match_4dp"] = bool(abs(round(d["ours"], 4) - d["marin"]) < 1e-9)
    out["target_1e23_accuracy"] = float(y)
    out["pass"] = all(d["match_4dp"] for v in out.values() if isinstance(v, dict) for d in v.values())
    return out


WANDB = "https://api.wandb.ai/graphql"
KEYS = ["eval/paloma/macro_bpb", "eval/paloma/c4_en/bpb", "eval/uncheatable_eval/macro_bpb"]
ORIGINAL = {
    "3e18": "isoflop-3e+18-d1024-L11-B8-adamh_scaling_v6",
    "9e18": "isoflop-9e+18-d1152-L12-B16-adamh_scaling_v6",
    "2e19": "isoflop-2e+19-d1408-L15-B16-adamh_scaling_v6",
    "3e19": "isoflop-3e+19-d1536-L16-B32-adamh_scaling_v6",
    "9e19": "isoflop-9e+19-d1792-L18-B64-adamh_scaling_v6",
    "2e20": "isoflop-2e+20-d2048-L21-B64-adamh_scaling_v6",
    "3e20": "isoflop-3e+20-d2304-L23-B128-adamh_scaling_v6",
    "1e21": "adamh-scaling-ladder-nemotron-optimal-1e+21-v5-019021",
    "1e22": "adamh-scaling-ladder-nemotron-optimal-1e+22-v5-025b0e",
    "1e23": "adamh-scaling-ladder-nemotron-optimal-1e+23-v5-27f2fb",
}
BIG_SEEDS = {"1e21": {"42": "adamh-scaling-ladder-nemotron-optimal-1e+21-v5-seed42-e251d0",
                      "62746": "adamh-scaling-ladder-nemotron-optimal-1e+21-v5-seed62746-659a1b"},
             "1e22": {"42": "adamh-scaling-ladder-nemotron-optimal-1e+22-v5-seed42-deeff4",
                      "62746": "adamh-scaling-ladder-nemotron-optimal-1e+22-v5-seed62746-10f597"}}


def runs(r):
    if r in ORIGINAL:
        out = {"original": ORIGINAL[r]}
    else:
        out = {"0": f"delphi-seed-repeats-{r}-seed0-2026.09.22"}
    if r in BIG_SEEDS:
        out.update(BIG_SEEDS[r])
    elif r != "1e23":
        out.update({s: f"delphi-seed-repeats-{r}-seed{s}-2026.09.22" for s in ("42", "62746")})
    return out


def wandb_summary(name):
    q = "query($e:String!,$p:String!,$r:String!){project(name:$p,entityName:$e){run(name:$r){name displayName state summaryMetrics}}}"
    body = json.dumps({"query": q, "variables": {"e": "marin-community", "p": "marin", "r": name}}).encode()
    req = urllib.request.Request(WANDB, data=body, headers={"Content-Type": "application/json"})
    n = json.loads(urllib.request.urlopen(req, timeout=60).read())["data"]["project"]["run"]
    sm = json.loads(n["summaryMetrics"])
    return {"run": n["name"], "display_name": n["displayName"], "state": n["state"], **{k: float(sm[k]) for k in KEYS}}


def label(lo, hi):
    return "two-stage worse" if lo > 0 else "two-stage better" if hi < 0 else "not separated"


def full():
    seeds_acc = defaultdict(set)
    for r in ROWS["no_hint"]:
        seeds_acc[r["model"][7:]].add(r["seed"])
    bpb = {r: {s: wandb_summary(n) for s, n in runs(r).items()} for r in L12}
    for r in L12:
        assert set(bpb[r]) == seeds_acc[r], (r, set(bpb[r]), seeds_acc[r])
        assert all(v["state"] == "finished" for v in bpb[r].values())
    inputs = {"L10": {k: {r: bpb[r]["original"][k] for r in L10} for k in KEYS},
              "L12": {k: {r: float(np.mean([v[k] for v in bpb[r].values()])) for r in L12} for k in KEYS}}
    inputs["L10"]["bpb_delphi.csv"] = {r: BPB_DELPHI[f"delphi_{r}"] for r in L10}
    P = KEYS[0]
    lads = {"L10": (ladder(L10, "original", inputs["L10"][P]), range(5, 10)),
            "L12": (ladder(L12, None, inputs["L12"][P]), range(7, 12))}
    target_scores = lads["L10"][0].unhinted.problem_scores[-1]
    assert np.array_equal(target_scores, lads["L12"][0].unhinted.problem_scores[-1])
    y = float(target_scores.mean())

    table, fits = {}, {}
    for name, (lad, ts) in lads.items():
        c = lad.unhinted.capability
        for t in ts:
            sub = lad.up_to(c[t - 1])
            f = hf.fit_ladder(sub)
            fits[(name, t)] = (sub, f)
            fc = f.forecasts(c[-1])
            row = {k.value: abs(fc[k] - y) for k in (K.MASKING, K.TRUNCATION, K.HINTED_ENSEMBLE, K.SIGMOID_BASELINE)}
            for key, vals in inputs[name].items():
                b = np.array([vals[r] for r in (L10 if name == "L10" else L12)[:t]])
                ts2 = hf.fit_two_stage_baseline(sub.unhinted.capability, b, sub.unhinted.accuracy)
                row[f"two_stage[{key}]"] = float(abs(ts2.predict(c[-1]) - y))
            assert abs(row[f"two_stage[{P}]"] - abs(fc[K.TWO_STAGE_BASELINE] - y)) < 1e-12
            table[f"{name} t={t}"] = row

    split = {}
    for name in ("L12", "L10"):
        sub, f = fits[(name, 9)]
        p, obs = f.two_stage_baseline, bpb["1e23"]["original"][P]
        split[name] = {"observed_1e23_bpb": obs, "forecast_1e23_bpb": float(p.predict_bits_per_byte(23.0)),
                       "power_law_error_bpb": float(p.predict_bits_per_byte(23.0) - obs),
                       "link_at_observed_bpb": float(p.accuracy_link.predict(obs)),
                       "link_error_at_observed_bpb": float(p.accuracy_link.predict(obs) - y),
                       "two_stage_error": float(p.predict(23.0) - y), "target_accuracy": y,
                       "power_law": [p.bpb_scale, p.bpb_exponent, p.bpb_irreducible],
                       "link": [p.accuracy_link.slope, p.accuracy_link.intercept]}

    cells = [("L12", 9), ("L10", 9), ("L12", 11)]
    rng = np.random.default_rng(0)
    n = len(target_scores)
    n_res = 100
    samples = {cell: [] for cell in cells}
    t0 = time.time()
    first = None
    i = 0
    while i < n_res:
        idx = rng.integers(0, n, size=n)
        yb = float(target_scores[idx].mean())
        for cell in cells:
            fc = hf.fit_ladder(fits[cell][0].take_problems(idx)).forecasts(23.0)
            samples[cell].append({**{k.value: v for k, v in fc.items()}, "target": yb})
        if first is None:
            first = (time.time() - t0) / len(cells)
            if first > 60:
                n_res = 50
        i += 1
    comps = {"L12 t=9": ["hinted_ensemble", "masking", "truncation", "sigmoid_baseline"],
             "L10 t=9": ["hinted_ensemble"], "L12 t=11": ["hinted_ensemble"]}
    D = {}
    for (name, t) in cells:
        key = f"{name} t={t}"
        fc = fits[(name, t)][1].forecasts(23.0)
        for comp in comps[key]:
            point = abs(fc[K.TWO_STAGE_BASELINE] - y) - abs(fc[K(comp)] - y)
            d = np.array([abs(s["two_stage_baseline"] - s["target"]) - abs(s[comp] - s["target"]) for s in samples[(name, t)]])
            lo, hi = np.quantile(d, [0.025, 0.975])
            lo9, hi9 = np.quantile(d, [0.05, 0.95])
            D[f"{key} vs {comp}"] = {"role": "primary" if key == "L12 t=9" and comp == "hinted_ensemble" else "secondary",
                                     "D": float(point), "ci95": [float(lo), float(hi)], "ci90": [float(lo9), float(hi9)],
                                     "label": label(lo, hi)}
    return {
        "protocol": "protocol.md Part 20A (20.3 to 20.5)",
        "sources": {"paper": "tatsu-lab/hinted-scaling-laws@c0490e53", "fit_code": "marin hinted_fit.py@608b301284"},
        "target_1e23_accuracy": y,
        "wandb_runs": bpb,
        "bpb_inputs": inputs,
        "abs_error_at_1e23": table,
        "stage_split_t9": split,
        "bootstrap": {"n_resamples": n_res, "seed": 0, "first_refit_seconds": first,
                      "seconds": time.time() - t0, "draw": "same problem indices for every cell, method and the target"},
        "D": D,
    }


if __name__ == "__main__":
    t0 = time.time()
    g = gate()
    g["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(g, indent=1))
    if sys.argv[1:] == ["gate"] or not g["pass"]:
        (HERE / "results" / "two_stage_baseline_gate.json").write_text(json.dumps(g, indent=1) + "\n")
        sys.exit(0 if g["pass"] else 1)
    out = full()
    out["gate_pass"] = g["pass"]
    out["seconds_total"] = round(time.time() - t0, 1)
    (HERE / "results" / "two_stage_baseline.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("abs_error_at_1e23", "stage_split_t9", "D", "bootstrap")}, indent=1))
