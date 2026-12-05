import gzip
import json
import sys
from collections import defaultdict

import numpy as np


def load(path):
    x = json.load(gzip.open(path, "rt"))
    specs = [t["task"] for t in x["metrics"]["tasks"]]
    out = {}
    for k, rows in x["instances"].items():
        spec = k if k in specs else next(s for s in specs if k.startswith(s.replace(":", "_")))
        out[spec] = rows
    return out


def primary(r):
    im = r.get("instance_metrics", {})
    for m in ("accuracy", "greedy_accuracy", "bits_per_byte"):
        if m in im:
            return m, list(im[m].values())[0]
    return None, None


def compare(ref_path, new_path):
    ref, new = load(ref_path), load(new_path)
    n = {"matched": 0, "unmatched": 0, "conts": 0, "token_mismatch": 0, "agree": 0, "scored": 0}
    dl, task_diff = [], {}
    for spec, rows in ref.items():
        idx = defaultdict(list)
        for r in new.get(spec, []):
            idx[(r["native_id"], str(r.get("label")))].append(r)
        a, b = [], []
        for r in rows:
            c = idx.get((r["native_id"], str(r.get("label"))), [])
            if len(c) != 1:
                n["unmatched"] += 1
                continue
            c = c[0]
            n["matched"] += 1
            for o, p in zip(r["model_output"], c["model_output"]):
                n["conts"] += 1
                n["token_mismatch"] += (o["num_tokens"], o["num_tokens_all"]) != (p["num_tokens"], p["num_tokens_all"])
                dl.append(abs(o["sum_logits"] - p["sum_logits"]))
            m, x = primary(r)
            _, y = primary(c)
            if x is None or y is None:
                continue
            a.append(x)
            b.append(y)
            if m != "bits_per_byte":
                n["scored"] += 1
                n["agree"] += x == y
        if a:
            task_diff[spec] = {"n": len(a), "metric": m, "ref": float(np.mean(a)), "fast": float(np.mean(b)),
                               "diff": float(np.mean(b) - np.mean(a))}
    acc = {k: v for k, v in task_diff.items() if v["metric"] != "bits_per_byte"}
    macro = float(np.mean([v["diff"] for v in acc.values()]))
    worst = max((abs(v["diff"]), k) for k, v in acc.items() if v["n"] >= 100) if any(v["n"] >= 100 for v in acc.values()) else (0.0, None)
    g = {"G1_token_counts_identical": n["token_mismatch"] == 0,
         "G2_instance_agreement": n["agree"] / max(1, n["scored"]),
         "G3_macro_diff_points": 100 * macro,
         "G3_worst_task_diff_points": [100 * worst[0], worst[1]]}
    g["pass"] = g["G1_token_counts_identical"] and g["G2_instance_agreement"] >= 0.985 and abs(g["G3_macro_diff_points"]) <= 0.5 and g["G3_worst_task_diff_points"][0] <= 2
    d = np.array(dl)
    return {"counts": n, "gate": g, "sum_logits_absdiff": {"median": float(np.median(d)), "p99": float(np.quantile(d, 0.99)), "max": float(d.max())},
            "bpb_tasks": {k: v for k, v in task_diff.items() if v["metric"] == "bits_per_byte"}, "tasks": task_diff}


if __name__ == "__main__":
    res = compare(sys.argv[1], sys.argv[2])
    print(json.dumps({k: v for k, v in res.items() if k != "tasks"}, indent=1))
