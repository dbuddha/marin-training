import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent


def fisher(x, y, df=None):
    r = float(np.corrcoef(x, y)[0, 1])
    se = 1 / math.sqrt((df + 1 if df else len(x)) - 3)
    z = math.atanh(r)
    return {"r": r, "n": len(x), "ci95": [math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)]}


def pooled(groups, a, b):
    x, y = [], []
    for g in groups:
        if len(g) < 2:
            continue
        ma, mb = np.mean([r[a] for r in g]), np.mean([r[b] for r in g])
        x += [r[a] - ma for r in g]
        y += [r[b] - mb for r in g]
    df = len(x) - sum(1 for g in groups if len(g) >= 2)
    out = fisher(x, y, df)
    out["df"] = df
    return out


def perm_spearman(x, y, n=20000):
    rho = stats.spearmanr(x, y)[0]
    rng = np.random.default_rng(221)
    null = np.array([stats.spearmanr(x, rng.permutation(y))[0] for _ in range(n)])
    return float(rho), float((np.sum(np.abs(null) >= abs(rho) - 1e-12) + 1) / (n + 1))


def main():
    U = json.loads(Path(sys.argv[1]).read_text())
    n0 = len(U)
    U = {k: v for k, v in U.items() if sum(u[3] for u in v["units"].values()) == 68830 and not k.endswith("_dual")}
    print("dropped incomplete or excluded outputs:", n0 - len(U))
    keep = json.loads((HERE / "results" / "p9_swarm.json").read_text())["kept_units"]
    acc = lambda k: float(np.mean([U[k]["units"][u][0] for u in keep]))
    bpb = lambda k: float(np.mean(list(U[k]["bpb"].values())))
    res = {"kept_units": keep, "sign": "loss and BPB are negated so higher is better for every metric"}

    W = json.loads((HERE / "results" / "delphi_wandb.json").read_text())["rungs"]
    seeds = ["default", "seed42", "seed62746"]
    rows = defaultdict(list)
    for rung, w in W.items():
        for i, s in enumerate(seeds):
            k = f"delphi/{rung}-{s}"
            if k in U:
                rows[rung].append({"seed": s, "acc": acc(k), "task_bpb": -bpb(k), "n_bpb_tasks": len(U[k]["bpb"]),
                                   **{m: -w[m]["values"][i] for m in ["paloma_16", "paloma_14", "uncheatable"]}})
    d = {"n": sum(len(v) for v in rows.values()), "rungs": len(rows), "scorer": sorted({U[k]["scorer"] for k in U if k.startswith("delphi/")})}
    d["E_seed_sd"] = {m: {r: float(np.std([x[m] for x in v], ddof=1)) for r, v in rows.items()}
                      for m in ["acc", "task_bpb", "paloma_16", "uncheatable"]}
    d["D_pooled_3seed"] = {m: pooled(rows.values(), m, "acc") for m in ["paloma_16", "paloma_14", "uncheatable", "task_bpb"]}
    same = [[x for x in v if x["seed"] != "default"] for v in rows.values()]
    d["D_same_code_pair"] = {}
    for m in ["paloma_16", "paloma_14", "uncheatable", "task_bpb"]:
        dx = [g[0][m] - g[1][m] for g in same if len(g) == 2]
        dy = [g[0]["acc"] - g[1]["acc"] for g in same if len(g) == 2]
        rho, p = perm_spearman(dx, dy)
        d["D_same_code_pair"][m] = {"spearman": rho, "p_perm": p, "n": len(dx), "pearson": fisher(dx, dy),
                                    "sign_agree": int(sum(np.sign(a) == np.sign(b) for a, b in zip(dx, dy)))}
    d["scale_spearman_acc_vs_paloma16"] = float(stats.spearmanr([np.mean([x["paloma_16"] for x in v]) for v in rows.values()],
                                                                [np.mean([x["acc"] for x in v]) for v in rows.values()])[0])
    res["delphi"] = d

    runs = {r["run_name"]: r for r in csv.DictReader(open(HERE / "ledger" / "runs_part7.csv"))}
    P = {}
    for name, r in runs.items():
        k = f"part7/{name}"
        if k in U:
            P[name] = {"arm": f"{r['phase']}/{r['arm']}", "init": r["init_seed"], "data": r["data_seed"], "acc": acc(k),
                       "task_bpb3": -bpb(k), "paloma_16": -float(r["paloma16_final"]),
                       "obe51": -float(r["obe_easy_51_bpb"]) if r["obe_easy_51_bpb"] else None}
    arms = defaultdict(list)
    for v in P.values():
        arms[v["arm"]].append(v)
    p7 = {"n": len(P), "scorer": sorted({U[f"part7/{k}"]["scorer"] for k in P}),
          "arms": {a: len(v) for a, v in arms.items()}}
    if len(P) < 10:
        res["part7"] = p7
        (HERE / "results" / "p9_family.json").write_text(json.dumps(res, indent=1))
        return
    p7["E_seed_sd"] = {a: {m: float(np.std([x[m] for x in v], ddof=1)) for m in ["acc", "paloma_16", "task_bpb3"]}
                       for a, v in arms.items() if len(v) >= 3}
    p7["D_pooled"] = {m: pooled(arms.values(), m, "acc") for m in ["paloma_16", "task_bpb3"]}
    ob = [[x for x in v if x["obe51"] is not None] for v in arms.values()]
    p7["D_pooled"]["obe51"] = pooled(ob, "obe51", "acc")
    crn = {}
    for base, other in [("7B50/base", "7B50/slot4555"), ("7B50/base", "7B50/naive4555"), ("7B50/base", "7B50/beta2"),
                        ("7B50/base", "7B50/qknorm"), ("7C/base", "7C/slot9010"), ("7C/base", "7C/noop"),
                        ("7C/base", "7C/qknorm"), ("7A/null_base", "7A/null_noop"), ("7A/null_base", "7A/hw_nondet")]:
        a = {(x["init"], x["data"]): x for x in arms.get(base, [])}
        b = {(x["init"], x["data"]): x for x in arms.get(other, [])}
        ks = sorted(set(a) & set(b))
        if len(ks) < 4:
            continue
        out = {"n_pairs": len(ks)}
        for m in ["acc", "paloma_16"]:
            x, y = np.array([a[k][m] for k in ks]), np.array([b[k][m] for k in ks])
            vd = float(np.var(x - y, ddof=1))
            out[m] = {"r": float(np.corrcoef(x, y)[0, 1]), "mean_diff": float(np.mean(y - x)), "diff_sd": math.sqrt(vd),
                      "vrf": float((np.var(x, ddof=1) + np.var(y, ddof=1)) / vd) if vd else None}
        crn[f"{other} vs {base}"] = out
    p7["CRN_pairs"] = crn
    res["part7"] = p7
    (HERE / "results" / "p9_family.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:7000])


if __name__ == "__main__":
    main()
