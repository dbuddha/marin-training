import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from noise import DATA

HERE = Path(__file__).resolve().parent
DD = DATA / "datadecide-extract-common"
SIZES = ["150M", "300M", "1B"]
TASKS = ["arc_challenge", "arc_easy", "boolq", "csqa", "hellaswag", "mmlu", "openbookqa", "piqa", "socialiqa", "winogrande"]
SNR_SIZES = ["150M"]
TRUTH = "1B"


EXCLUDED = {"dolma1.7-no-math-no-code"}


def runs():
    out = defaultdict(dict)
    for path in sorted(DD.glob("*.parquet")):
        recipe = path.stem
        if recipe in EXCLUDED:
            continue
        t = pq.read_table(path, filters=[("size", "in", SIZES)])
        g = t.group_by(["size", "seed", "task"]).aggregate([
            ("correct", "mean"), ("correct", "variance", pc.VarianceOptions(ddof=1)), ("correct", "count"),
            ("gold_lpc", "mean"), ("gold_lpc", "variance", pc.VarianceOptions(ddof=1))]).to_pylist()
        for r in g:
            n = r["correct_count"]
            out[(recipe, r["size"], r["seed"])][f"{r['task']}/acc"] = (r["correct_mean"], r["correct_variance"] / n)
            out[(recipe, r["size"], r["seed"])][f"{r['task']}/lpc"] = (r["gold_lpc_mean"], r["gold_lpc_variance"] / n)
    for scores in out.values():
        accs = [scores[f"{t}/acc"] for t in TASKS]
        scores["macro/acc"] = (np.mean([a for a, _ in accs]), sum(v for _, v in accs) / len(TASKS) ** 2)
    return out


def table(r, size, ev):
    by = defaultdict(list)
    for (recipe, z, seed), s in r.items():
        if z == size:
            by[recipe].append((seed, *s[ev]))
    return {k: sorted(v) for k, v in by.items()}


def snr(r, ev):
    vals = []
    for size in SNR_SIZES:
        t = table(r, size, ev)
        means = [np.mean([y for _, y, _ in v]) for v in t.values()]
        noise = math.sqrt(np.mean([np.var([y for _, y, _ in v], ddof=1) for v in t.values()]))
        vals.append(np.std(means, ddof=1) / noise)
    return float(np.mean(vals))


def accuracy(recipes, truth, pick):
    pairs = [(a, b) for a, b in combinations(list(recipes), 2) if a != b]
    return np.mean([np.sign(truth[a] - truth[b]) == np.sign(pick[a] - pick[b]) for a, b in pairs]) if pairs else np.nan


def decide(r, ev, k, size):
    t = table(r, size, ev)
    if k == 3:
        return [{rec: np.mean([y for _, y, _ in v]) for rec, v in t.items()}]
    return [{rec: v[i][1] for rec, v in t.items()} for i in range(3)]


def main():
    r = runs()
    evs = sorted(next(iter(r.values())).keys())
    recipes = sorted({k[0] for k in r})
    tr = table(r, TRUTH, "macro/acc")
    truth = {rec: np.mean([y for _, y, _ in v]) for rec, v in tr.items()}
    snrs = {ev: snr(r, ev) for ev in evs if ev != "macro/acc"}
    chosen = max(snrs, key=snrs.get)
    rng = np.random.default_rng(221)
    boots = [list(rng.choice(recipes, len(recipes))) for _ in range(2000)]
    res = {"recipes": recipes, "snr": snrs, "chosen": chosen, "by_eval": {}}
    for size in ["300M", "150M"]:
        for k in [1, 3]:
            key = f"{size}/k{k}"
            acc = {ev: float(np.mean([accuracy(recipes, truth, p) for p in decide(r, ev, k, size)])) for ev in evs}
            best = max((e for e in acc if e != "macro/acc"), key=acc.get)
            diff = [np.mean([accuracy(b, truth, p) for p in decide(r, chosen, k, size)])
                    - np.mean([accuracy(b, truth, p) for p in decide(r, "macro/acc", k, size)]) for b in boots]
            res["by_eval"][key] = acc
            res[key] = {"aggregate": acc["macro/acc"], "snr_selected": acc[chosen], "hindsight_best": [best, acc[best]],
                        "selected_minus_aggregate": acc[chosen] - acc["macro/acc"],
                        "ci95": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]}
            print(f"{key:8s} recipes={len(recipes)} aggregate={acc['macro/acc']:.3f} selected {chosen}={acc[chosen]:.3f} "
                  f"hindsight {best}={acc[best]:.3f} diff 95% CI [{res[key]['ci95'][0]:+.3f}, {res[key]['ci95'][1]:+.3f}]")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "eval_selection.json").write_text(json.dumps(res, indent=1))
    for ev, s in sorted(snrs.items(), key=lambda x: -x[1])[:8]:
        print(f"  SNR {ev:20s} {s:6.2f}  300M k=1 acc {res['by_eval']['300M/k1'][ev]:.3f}  k=3 acc {res['by_eval']['300M/k3'][ev]:.3f}")


if __name__ == "__main__":
    main()
