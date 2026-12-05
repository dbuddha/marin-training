import gzip
import json
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest


def load(path):
    x = json.load(gzip.open(path, "rt"))
    specs = [t["task"] for t in x["metrics"]["tasks"]]
    out = {}
    for k, rows in x["instances"].items():
        spec = k if k in specs else next(s for s in specs if re.sub(r"_[0-9a-f]{6}$", "", k) == s.replace(":", "_"))
        out[spec] = rows
    return out


def primary(r):
    im = r.get("instance_metrics", {})
    for m in ("accuracy", "greedy_accuracy", "bits_per_byte"):
        if m in im:
            return m, list(im[m].values())[0]
    return None, None


def group(spec):
    if spec.startswith("mmlu_"):
        return "mmlu"
    if spec.startswith("basic_skills_"):
        return "basic_skills"
    return spec.split(":")[0]


def compare(ref_path, new_path, by="doc_id"):
    ref, new = load(ref_path), load(new_path)
    n = defaultdict(int)
    dl, sl, task = [], [], {}
    for spec, rows in ref.items():
        key = (lambda r: r["doc_id"]) if by == "doc_id" else (lambda r: (r["native_id"], str(r.get("label"))))
        idx = defaultdict(list)
        for r in new.get(spec, []):
            idx[key(r)].append(r)
        a, b = [], []
        for r in rows:
            c = idx.get(key(r), [])
            if len(c) != 1:
                n["unmatched"] += 1
                continue
            c = c[0]
            n["matched"] += 1
            if len(r["model_output"]) != len(c["model_output"]):
                n["output_count_mismatch"] += 1
                continue
            for o, p in zip(r["model_output"], c["model_output"]):
                n["conts"] += 1
                n["token_mismatch"] += (o["num_tokens"], o["num_tokens_all"]) != (p["num_tokens"], p["num_tokens_all"])
                dl.append(abs(o["sum_logits"] - p["sum_logits"]))
                sl.append(p["sum_logits"] - o["sum_logits"])
            m, x = primary(r)
            _, y = primary(c)
            if x is None or y is None:
                continue
            a.append(x)
            b.append(y)
        if a:
            a, b = np.array(a, float), np.array(b, float)
            d = {"n": len(a), "metric": m, "ref": float(a.mean()), "fast": float(b.mean()), "diff": float(b.mean() - a.mean())}
            if m != "bits_per_byte":
                up, down = int(((b > a)).sum()), int(((b < a)).sum())
                d.update(agree=int((a == b).sum()), up=up, down=down,
                         sign_p=float(binomtest(up, up + down).pvalue) if up + down else 1.0)
            task[spec] = d
    acc = {k: v for k, v in task.items() if v["metric"] != "bits_per_byte"}
    bpb = {k: v for k, v in task.items() if v["metric"] == "bits_per_byte"}
    gref, gnew = defaultdict(list), defaultdict(list)
    for k, v in acc.items():
        gref[group(k)].append(v["ref"])
        gnew[group(k)].append(v["fast"])
    macro = float(np.mean([np.mean(gnew[g]) - np.mean(gref[g]) for g in gref]))
    agree = sum(v["agree"] for v in acc.values()) / max(1, sum(v["n"] for v in acc.values()))
    worst_p = min((v["sign_p"], k) for k, v in acc.items())
    worst_bpb = max(((abs(v["diff"]), k) for k, v in bpb.items()), default=(0.0, None))
    g = {"G0_all_matched": n["unmatched"] == 0 and n["output_count_mismatch"] == 0,
         "G1_token_counts_identical": n["token_mismatch"] == 0,
         "G2_instance_agreement": agree,
         "G3_macro_diff_points": 100 * macro,
         "G3_min_task_sign_p": list(worst_p),
         "G4_max_bpb_absdiff": list(worst_bpb)}
    g["pass"] = (g["G0_all_matched"] and g["G1_token_counts_identical"] and agree >= 0.985
                 and abs(g["G3_macro_diff_points"]) <= 0.5 and worst_p[0] >= 0.001 and worst_bpb[0] <= 0.005)
    d = np.array(dl)
    return {"counts": dict(n), "gate": g,
            "sum_logits": {"abs_median": float(np.median(d)), "abs_p99": float(np.quantile(d, 0.99)), "abs_max": float(d.max()),
                           "signed_mean_fast_minus_ref": float(np.mean(sl))},
            "tasks": task}


if __name__ == "__main__":
    res = compare(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "doc_id")
    print(json.dumps({k: v for k, v in res.items() if k != "tasks"}, indent=1))
