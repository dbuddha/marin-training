import json
import sys
import time
import urllib.request

import numpy as np
from scipy.optimize import least_squares

from two_stage_baseline import HERE, WANDB, hf

FLOPS = {"mix25": [1.00161e19, 5.48053e19, 2.73590e20, 1.83131e21], "snowflake": [1.5639e20, 8.7136e20, 1.2120e21]}
ACC = {"mix25": [0.006, 0.012, 0.017, 0.035], "snowflake": [0.008, 0.015, 0.026]}
CASES = {
    "mix25_held_out_d1536": ("mix25", 3, np.log10(1.83131e21), 0.035, 0.0005, 0.003,
                             {"masking": 0.028, "truncation": 0.010, "ensemble": 0.019, "sigmoid": 0.028}),
    "mochi_base": ("mix25", 4, np.log10(2.79981e24), 0.3766, 0.00005, 0.02,
                   {"masking": 0.333, "truncation": 0.499, "ensemble": 0.416, "sigmoid": 0.321}),
    "snowflake_held_out_d1024": ("snowflake", 2, np.log10(1.2120e21), 0.026, 0.0005, 0.003,
                                 {"masking": 0.024, "truncation": 0.010, "ensemble": 0.017, "sigmoid": 0.017}),
    "snowball_base": ("snowflake", 3, np.log10(1.650e23), 0.3615, 0.00005, 0.02,
                      {"masking": 0.117, "truncation": 0.114, "ensemble": 0.116, "sigmoid": 0.359}),
}
RUNS = [f"h100-mix25-20260912-d{d}" for d in (512, 768, 1024, 1536)]
PRIMARY = "eval/paloma/macro_bpb"
KEYS = [PRIMARY, "eval_dropless/paloma/macro_bpb", "eval/paloma/c4_en-llama3/bpb",
        "eval/uncheatable_eval/macro_bpb", "eval/macro_bpb"]


def gql(q, v):
    req = urllib.request.Request(WANDB, data=json.dumps({"query": q, "variables": v}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())["data"]["project"]["run"]


def wandb_run(name):
    q = "query($r:String!){project(name:\"marin_moe\",entityName:\"marin-community\"){run(name:$r){name state summaryMetrics}}}"
    n = gql(q, {"r": name})
    sm = json.loads(n["summaryMetrics"])
    q = "query($r:String!,$s:[JSONString!]!){project(name:\"marin_moe\",entityName:\"marin-community\"){run(name:$r){sampledHistory(specs:$s)}}}"
    h = gql(q, {"r": name, "s": [json.dumps({"keys": ["_step", PRIMARY], "samples": 100000})]})["sampledHistory"][0]
    last = max((x["_step"], x[PRIMARY]) for x in h if PRIMARY in x)
    return {"run": n["name"], "state": n["state"], "step": sm["_step"], "total_flops": sm["throughput/total_gflops"] * 1e9,
            "last_eval_step": last[0], "last_eval_value": last[1], **{k: sm[k] for k in KEYS}}


def gate():
    out = {}
    for case, (lad, n, target, obs, _, tol, posted) in CASES.items():
        c = np.log10(FLOPS[lad][:n])
        f = float(hf.fit_sigmoid_baseline(c, np.array(ACC[lad][:n])).predict(target))
        out[case] = {"ours": f, "marin": posted["sigmoid"], "tolerance": tol, "pass": abs(f - posted["sigmoid"]) <= tol}
    out["mix25_pass"] = out["mix25_held_out_d1536"]["pass"] and out["mochi_base"]["pass"]
    out["snowflake_pass"] = out["snowflake_held_out_d1024"]["pass"] and out["snowball_base"]["pass"]
    return out


def two_stage(c, b, y, target):
    return float(hf.fit_two_stage_baseline(c, b, y).predict(target))


def starts(c, b, y, target):
    flops = 10.0 ** c
    rows = []
    for p0 in hf._POWER_LAW_STARTS:
        p = least_squares(lambda p: p[2] + p[0] * flops ** (-p[1]) - b, x0=p0, bounds=([0.0, 0.0, 0.0], [np.inf, 2.0, 1.0]))
        for l0 in hf._BPB_SIGMOID_STARTS:
            l = least_squares(lambda v: hf.SigmoidParams(*v).predict(b) - y, x0=l0)
            bpb = p.x[2] + p.x[0] * (10.0 ** target) ** (-p.x[1])
            rows.append({"power_start": list(p0), "link_start": list(l0), "power_cost": float(p.cost),
                         "link_cost": float(l.cost), "power": p.x.tolist(), "link": l.x.tolist(),
                         "target_bpb": float(bpb), "forecast": float(hf.SigmoidParams(*l.x).predict(bpb))})
    bp, bl = min(r["power_cost"] for r in rows), min(r["link_cost"] for r in rows)
    near = [r["forecast"] for r in rows if r["power_cost"] <= bp + 1e-10 and r["link_cost"] <= bl + 1e-10]
    return rows, max(near) - min(near)


def reading(lo, hi, ref):
    return "closer" if hi < ref else "farther" if lo > ref else "not separated"


def run_case(case, bpb, verified):
    lad, n, target, obs, half, _, posted = CASES[case]
    c, b, y = np.log10(FLOPS[lad][:n]), np.array(bpb[:n]), np.array(ACC[lad][:n])
    f = two_stage(c, b, y, target)
    rows, spread = starts(c, b, y, target)
    identified = spread <= 0.01
    rng = np.random.default_rng(0)
    rf, re = [], []
    for _ in range(1000):
        v = two_stage(c, b, y + rng.uniform(-0.0005, 0.0005, n), target)
        rf.append(v)
        re.append(abs(v - (obs + rng.uniform(-half, half))))
    sf = [two_stage(c, b, rng.binomial(655, y) / 655, target) for _ in range(1000)]
    se = np.abs(np.array(sf) - obs)
    out = {"fitted_rungs": n, "bpb": bpb[:n], "accuracy": ACC[lad][:n], "target_capability": target, "observed": obs,
           "forecast": f, "abs_error": abs(f - obs), "start_pairs": rows, "near_best_spread": spread,
           "identification": "identified" if identified else "not identified",
           "rounding_band": {"forecast": [min(rf), max(rf)], "abs_error": [min(re), max(re)],
                             "note": "not Marin's interval; accuracies uniform +-0.0005, observed +-half its last digit"},
           "sampling_band": {"forecast": np.quantile(sf, [0.025, 0.975]).tolist(),
                             "abs_error": np.quantile(se, [0.025, 0.975]).tolist(),
                             "note": "not Marin's interval; Binomial(655, p)/655 per rung, upper bound on a problem bootstrap"},
           "posted": posted, "posted_abs_error": {k: abs(v - obs) for k, v in posted.items()}}
    lo, hi = out["rounding_band"]["abs_error"]
    out["reading"] = {k: (reading(lo, hi, out["posted_abs_error"][k]) if identified and verified else
                          "no label: " + ("inputs unverified" if not verified else "not identified"))
                      for k in ("ensemble", "masking", "sigmoid")}
    return out


if __name__ == "__main__":
    t0 = time.time()
    g = gate()
    print(json.dumps(g, indent=1))
    if sys.argv[1:] == ["gate"]:
        (HERE / "results" / "two_stage_baseline_20b_gate.json").write_text(json.dumps(g, indent=1) + "\n")
        sys.exit(0)
    wb = {r: wandb_run(r) for r in RUNS}
    for r, (v, fl) in zip(RUNS, zip(wb.values(), FLOPS["mix25"])):
        assert v["state"] == "finished" and v["last_eval_step"] == v["step"] and v["last_eval_value"] == v[PRIMARY], r
        assert abs(v["total_flops"] / fl - 1) < 1e-5, (r, v["total_flops"], fl)
    res = {}
    for key in KEYS:
        bpb = [wb[r][key] for r in RUNS]
        res[key] = {case: run_case(case, bpb, g["mix25_pass"]) for case in ("mix25_held_out_d1536", "mochi_base")}
    out = {"protocol": "protocol.md Part 20B (20.6 to 20.11)", "fit_code": "marin hinted_fit.py@608b301284",
           "sources": {"accuracies_and_forecasts": "marin#11870 comment 2026-12-03 and marin-logbooks@939b2ed8 logbooks/67-hinted-scaling-laws/notebook.md",
                       "flops": "marin-logbooks@939b2ed8 olympiadbench/fit_olymp.py, fit_snowflake.py",
                       "bpb": "W&B marin-community/marin_moe run summaries at the final step"},
           "gate_20_7": g, "wandb_runs": wb, "primary_key": PRIMARY,
           "snowflake": "not run: no public W&B run with eval/paloma/macro_bpb for the Snowflake d512, d768, d1024 rungs",
           "results": res, "seconds": round(time.time() - t0, 1)}
    (HERE / "results" / "two_stage_baseline_20b.json").write_text(json.dumps(out, indent=1) + "\n")
    for key in KEYS:
        for case, r in res[key].items():
            print(key, case, round(r["forecast"], 4), r["identification"], "err", round(r["abs_error"], 4),
                  "round", np.round(r["rounding_band"]["forecast"], 4), np.round(r["rounding_band"]["abs_error"], 4),
                  "samp", np.round(r["sampling_band"]["forecast"], 4), r["reading"])
