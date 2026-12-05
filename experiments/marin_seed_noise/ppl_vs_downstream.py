import json
import math
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from select_evals import DATA, HERE, TASKS, accuracy, decide, runs, snr, table

PPL = DATA / "DataDecide-ppl-results" / "train-00000-of-00001.parquet"
EVAL = DATA / "DataDecide-eval-results" / "macro_avg-00000-of-00001.parquet"
NAMES = {
    "C4": "c4", "DCLM-Baseline": "dclm-baseline", "DCLM-Baseline (QC 10%)": "dclm-baseline-top-10p",
    "DCLM-Baseline (QC 20%)": "dclm-baseline-top-20p", "DCLM-Baseline (QC 7%, FW2)": "dclm-baseline-top-fw2-7p",
    "DCLM-Baseline (QC 7%, FW3)": "dclm-baseline-top-fw3-7p", "DCLM-Baseline (QC FW 10%)": "dclm-baseline-top-fw-10p",
    "DCLM-Baseline (QC FW 3%)": "dclm-baseline-top-fw-3p", "DCLM-Baseline 25% / Dolma 75%": "dclm-baseline-25p-dolma1.7-75p",
    "DCLM-Baseline 50% / Dolma 50%": "dclm-baseline-50p-dolma1.7-50p", "DCLM-Baseline 75% / Dolma 25%": "dclm-baseline-75p-dolma1.7-25p",
    "Dolma1.6++": "dolma1.6++", "Dolma1.7": "dolma1.7", "Dolma1.7 (no Flan)": "dolma1.7-no-flan",
    "Dolma1.7 (no Reddit)": "dolma1.7-no-reddit", "Dolma1.7 (no code)": "dolma1.7-no-code",
    "Dolma1.7 (no math, code)": "dolma1.7-no-math-no-code", "Falcon": "falcon", "Falcon+CC": "falcon-with-cc",
    "Falcon+CC (QC 10%)": "falcon-with-cc-top-10p", "Falcon+CC (QC 20%)": "falcon-with-cc-top-20p",
    "Falcon+CC (QC Orig 10%)": "falcon-with-cc-top-orig-10p", "Falcon+CC (QC Tulu 10%)": "falcon-with-cc-top-tulu-10p",
    "FineWeb-Edu": "fineweb-edu", "FineWeb-Pro": "fineweb-pro",
}
STEP = {"150M": 37500, "300M": 45000, "1B": 69369}


def seed_map(r):
    e = pq.read_table(EVAL, filters=[("task", "=", "hellaswag")]).to_pylist()
    ev = defaultdict(dict)
    for x in e:
        if x["params"] in STEP and x["step"] == STEP[x["params"]] and x["data"] in NAMES:
            ev[(x["params"], x["seed"])][NAMES[x["data"]]] = json.loads(x["metrics"]) if isinstance(x["metrics"], str) else x["metrics"]
    out = {}
    for size in STEP:
        ext = {s for (_, z, s) in r if z == size}
        for es in ext:
            mine = {rec: r[(rec, size, es)]["hellaswag/acc"][0] for (rec, z, s) in r if z == size and s == es}
            best = []
            for (z, ps), m in ev.items():
                if z != size:
                    continue
                for k in ["acc_per_char", "acc_raw", "acc_per_token"]:
                    d = [abs(mine[rec] - m[rec][k]) for rec in mine if rec in m and k in m[rec]]
                    if len(d) == len(mine):
                        best.append((float(np.mean(d)), ps, k))
            best.sort()
            out[(size, es)] = best[0][1]
            print(f"seed map {size} {es} -> {best[0][1]} (mean abs diff {best[0][0]:.2e} via {best[0][2]}; next {best[1][0]:.2e} {best[1][1]})")
    assert len(set(out.values())) == len(set(v for v in out.values())) and all(
        len({v for (z, _), v in out.items() if z == size}) == 3 for size in STEP)
    return out


def add_ppl(r, smap):
    t = pq.read_table(PPL).to_pylist()
    cols = [c for c in t[0] if c.startswith("eval/")]
    inv = {(size, ps): es for (size, es), ps in smap.items()}
    n = 0
    for x in t:
        size = x["params"]
        if size not in STEP or x["step"] != STEP[size] or x["data"] not in NAMES or (size, x["seed"]) not in inv:
            continue
        key = (NAMES[x["data"]], size, inv[(size, x["seed"])])
        if key not in r:
            continue
        lp = {c.split("/")[1].removesuffix("-validation"): math.log(x[c]) for c in cols}
        for c, v in lp.items():
            r[key][f"ppl/{c}"] = (-v, 0.0)
        r[key]["ppl/mean"] = (-float(np.mean(list(lp.values()))), 0.0)
        n += 1
    missing = [k for k in r if "ppl/mean" not in r[k]]
    print(f"perplexity rows matched {n}; runs without perplexity {len(missing)}: {missing[:5]}")
    assert not missing
    return sorted(c.split("/")[1].removesuffix("-validation") for c in cols)


def coupling(r, size, a, b):
    t1, t2 = table(r, size, a), table(r, size, b)
    da, db = [], []
    for rec in t1:
        x = np.array([y for _, y, _ in t1[rec]])
        y = np.array([v for _, v, _ in t2[rec]])
        da += list(x - x.mean())
        db += list(y - y.mean())
    rho = float(np.corrcoef(da, db)[0, 1])
    df = len(t1) * (len(next(iter(t1.values()))) - 1)
    z, se = math.atanh(rho), 1 / math.sqrt(df - 1)
    return {"r": rho, "df": df, "ci95": [math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)]}


def main():
    r = runs()
    for scores in r.values():
        scores["macro/lpc"] = (float(np.mean([scores[f"{t}/lpc"][0] for t in TASKS])), 0.0)
    smap = seed_map(r)
    corpora = add_ppl(r, smap)
    recipes = sorted({k[0] for k in r})
    tr = table(r, "1B", "macro/acc")
    truth = {rec: np.mean([y for _, y, _ in v]) for rec, v in tr.items()}
    rules = ["macro/acc", "macro/lpc", "ppl/mean"] + [f"ppl/{c}" for c in corpora]
    rng = np.random.default_rng(221)
    boots = [list(rng.choice(recipes, len(recipes))) for _ in range(2000)]
    res = {"recipes": len(recipes), "pairs": len(recipes) * (len(recipes) - 1) // 2, "seed_map": {f"{a}/{b}": v for (a, b), v in smap.items()},
           "corpora": corpora, "decision": {}, "snr_150M": {ev: snr(r, ev) for ev in rules}}
    for size in ["300M", "150M"]:
        for k in [1, 3]:
            key = f"{size}/k{k}"
            acc = {ev: float(np.mean([accuracy(recipes, truth, p) for p in decide(r, ev, k, size)])) for ev in rules}
            diff = {}
            for other in ["macro/acc", "macro/lpc"]:
                d = [np.mean([accuracy(b, truth, p) for p in decide(r, "ppl/mean", k, size)])
                     - np.mean([accuracy(b, truth, p) for p in decide(r, other, k, size)]) for b in boots]
                diff[f"ppl/mean minus {other}"] = [acc["ppl/mean"] - acc[other], float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
            res["decision"][key] = {"accuracy": acc, "contrasts": diff}
            print(f"{key}: macro acc {acc['macro/acc']:.3f}  macro lpc {acc['macro/lpc']:.3f}  ppl mean {acc['ppl/mean']:.3f}  "
                  + "  ".join(f"{n}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for n, v in diff.items()))
    res["same_scale_1B"] = {}
    for ev in rules:
        t = table(r, "1B", ev)
        pick = {rec: np.mean([y for _, y, _ in v]) for rec, v in t.items()}
        res["same_scale_1B"][ev] = float(accuracy(recipes, truth, pick))
    singles = [accuracy(recipes, truth, {rec: v[i][1] for rec, v in tr.items()}) for i in range(3)]
    res["same_scale_1B"]["single_seed_acc_vs_3seed_acc"] = [float(x) for x in singles]
    res["coupling_300M"] = {"ppl/mean vs macro/acc": coupling(r, "300M", "ppl/mean", "macro/acc"),
                           "ppl/mean vs macro/lpc": coupling(r, "300M", "ppl/mean", "macro/lpc")}
    print("1B same scale:", {k: round(v, 3) if isinstance(v, float) else v for k, v in res["same_scale_1B"].items()})
    print("coupling 300M:", res["coupling_300M"])
    print("SNR 150M:", {k: round(v, 2) for k, v in res["snr_150M"].items()})
    (HERE / "results" / "ppl_vs_downstream.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
