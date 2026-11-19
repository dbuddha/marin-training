import glob
import gzip
import json
import math
import sys
from itertools import combinations

import numpy as np

PUBLISHED = {
    "1e21": {"mmlu0/acc": 0.2710104340988965, "mmlu0/choice_logprob": -1.5143969764642529,
             "mmlu5/acc": 0.27509719560991425, "mmlu5/choice_logprob": -1.479645266972279,
             "gsm8k/bpb": 0.5631195604257577, "humaneval/bpb": 0.5194981966363867},
    "1e22": {"mmlu0/acc": 0.4191786861215667, "mmlu0/choice_logprob": -1.2925910631522115,
             "mmlu5/acc": 0.4698778901246103, "mmlu5/choice_logprob": -1.2147355293415665,
             "gsm8k/bpb": 0.4383922429470797, "humaneval/bpb": 0.4135982441737943},
}


def per_question(path, phase):
    s = json.load(gzip.open(path, "rt"))["samples"]
    mm = "mmlu0" if phase == "p1" else "mmlu5"
    q = {}
    rows = [(t, r) for t, v in s.items() if t.startswith("mmlu_sl_verb") for r in v]
    if rows:
        ll = np.array([r["ll"] for _, r in rows])
        gold = np.array([r["gold"] for _, r in rows])
        keys = [f"{t}:{r['id']}" for t, r in rows]
        order = np.argsort(keys)
        ll, gold = ll[order], gold[order]
        lse = np.logaddexp.reduce(ll, axis=1)
        q[f"{mm}/acc"] = (ll.argmax(1) == gold).astype(float)
        q[f"{mm}/choice_logprob"] = ll[np.arange(len(gold)), gold] - lse
        q[f"{mm}/argmax"] = ll.argmax(1).astype(float)
    for task, name in [("logprob_gsm8k_5shot", "gsm8k"), ("logprob_humaneval_10shot", "humaneval")]:
        if task in s:
            v = sorted(s[task], key=lambda r: r["id"])
            q[f"{name}/bpb"] = np.array([-r["ll"][0] / (r["target_bytes"] * math.log(2)) for r in v])
    return q


def main(out):
    runs = {}
    for f in sorted(glob.glob(f"{out}/p*-*.json.gz")):
        name = f.split("/")[-1][: -len(".json.gz")]
        runs[name] = per_question(f, name[:2])
    res = {"checkpoints": {}, "fidelity": {}, "aa": {}, "seeds": {}}
    for name, q in runs.items():
        res["checkpoints"][name] = {m: float(v.mean()) for m, v in q.items() if not m.endswith("argmax")}
        res["checkpoints"][name]["n"] = {m: int(len(v)) for m, v in q.items()}
    for scale in ["1e21", "1e22"]:
        for p in ["p1", "p2"]:
            d = res["checkpoints"].get(f"{p}-{scale}-default")
            if d:
                res["fidelity"][f"{p}-{scale}"] = {m: [d[m], PUBLISHED[scale][m]] for m in d if m in PUBLISHED[scale]}
    a, b = runs.get("p1-1e21-default"), runs.get("p1-1e21-default-repeat")
    if a and b:
        res["aa"] = {m: {"max_abs_diff": float(np.abs(a[m] - b[m]).max()), "mean_diff": float((a[m] - b[m]).mean())}
                     for m in a if m in b}
    for p in ["p1", "p2"]:
        for scale in ["1e21", "1e22"]:
            names = [f"{p}-{scale}-{s}" for s in ["default", "seed42", "seed62746"]]
            if not all(n in runs for n in names):
                continue
            qs = [runs[n] for n in names]
            out_s = {}
            for m in qs[0]:
                if m.endswith("argmax"):
                    continue
                ys = np.array([q[m].mean() for q in qs])
                se = float(qs[0][m].std(ddof=1) / math.sqrt(len(qs[0][m])))
                sd = float(ys.std(ddof=1))
                out_s[m] = {"seed_means": ys.tolist(), "seed_sd": sd, "item_se": se, "ratio": sd / se}
                if m.endswith("/acc"):
                    flips = [float((qs[i][m] != qs[j][m]).mean()) for i, j in combinations(range(3), 2)]
                    arg = m.replace("/acc", "/argmax")
                    changes = [float((qs[i][arg] != qs[j][arg]).mean()) for i, j in combinations(range(3), 2)]
                    out_s[m].update({"correctness_flip_rate": flips, "answer_change_rate": changes})
            res["seeds"][f"{p}-{scale}"] = out_s
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
