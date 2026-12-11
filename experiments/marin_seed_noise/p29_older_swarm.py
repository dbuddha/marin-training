import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.request
from itertools import combinations
from pathlib import Path

import numpy as np

from p24_analysis import B, boot, ceiling, ci, verdict, vmat

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("P29_CACHE", HERE.parents[1] / "local/p29"))
OUT = Path(os.environ.get("P29_OUT", HERE / "results/p29_older_swarm.json"))
MD = HERE.parents[0] / "marin_mixture_research/data/mariner-data/data"
S_TAG = "pinlin_calvin_xu/data_mixture/ngd3dm2_qsplit240"
T_TAG = S_TAG + "_300m_6b"
P_TAG = "pinlin_calvin_xu/data_mixture/ngd3dm2_first10_fixed_subset_panel"
S_BUNDLE = "mmlu-arc_easy-arc_challenge-commonsense_qa-hellaswag-winogrande-social_iqa-piqa-sciq-lambada_openai-medmcqa"
T_BUNDLE = ("arc_easy-arc_challenge-commonsense_qa-hellaswag-winogrande-social_iqa-piqa-sciq-lambada_openai-medmcqa"
            "-boolq-openbookqa-copa-wsc273-swag-truthfulqa_mc1-truthfulqa_mc2")
TASKS10 = ["arc_easy_5shot", "arc_challenge_5shot", "csqa_5shot", "hellaswag_5shot", "lambada_0shot", "medmcqa_5shot",
           "piqa_5shot", "sciq_5shot", "socialiqa_5shot", "winogrande_5shot"]
TASKS = [t for t in TASKS10 if t != "medmcqa_5shot"]
T17 = TASKS10 + ["boolq_10shot", "copa_0shot", "openbookqa_0shot", "swag_0shot", "truthfulqa_mc1_0shot",
                 "truthfulqa_mc2_0shot", "wsc273_0shot"]
CRASHED = ["run_00043", "run_00044"]
TCSV = list(csv.DictReader(open(MD / "tasks/tasks.csv")))
UNC = {t["task_id"].split("/")[1]: float(t["aggregate_weight"]) for t in TCSV if t["objective"] == "uncheatable"}
OBE = [t["task_id"] for t in TCSV if t["objective"] == "obe_easy"]
QA = [t["task_id"] for t in TCSV if t["objective"] == "obe_easy" and t["family"] == "Question answering"]
GROUPS = json.loads((HERE / "mmlu_groups.json").read_text())
COUNTS = json.loads((HERE / "mmlu_test_counts.json").read_text())
assert len(UNC) == 7 and abs(sum(UNC.values()) - 1) < 1e-6 and len(OBE) == 51 and len(QA) == 25


def obe_key(t):
    mid = f"{t}_olmo3base_bpb" if t in ("arc_easy", "arc_challenge", "csqa", "piqa") else f"{t}_bpb_olmo3base"
    return f"olmo_base_eval/easy_bpb/{mid}/bits_per_byte/bits_per_byte"


MMLU_KEY = lambda s: f"olmo_base_eval/easy_bpb/mmlu_{s}_rc_bpb/bits_per_byte/bits_per_byte"
OBE_KEYS = [obe_key(t) for t in OBE if not t.startswith("mmlu_")] + [MMLU_KEY(s) for g in GROUPS.values() for s in g]
UNC_KEYS = [f"eval/uncheatable_eval/{c}/bpb" for c in UNC]
SKILL = {t: obe_key(t.rsplit("_", 1)[0]) for t in TASKS10}


def gql(q, v):
    for i in range(6):
        try:
            r = urllib.request.Request("https://api.wandb.ai/graphql", data=json.dumps({"query": q, "variables": v}).encode(),
                                       headers={"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(r, timeout=300))["data"]
        except Exception as e:
            print("retry", e, file=sys.stderr)
            time.sleep(10)
    raise RuntimeError("W&B query failed")


def pull(name, filters, keys):
    p = CACHE / f"{name}.json"
    if not p.exists():
        f = "name displayName state createdAt tags summaryMetrics(keys:" + json.dumps(keys) + ")"
        q = f'query($f:JSONString,$c:String){{project(name:"marin",entityName:"marin-community"){{runs(first:100,after:$c,filters:$f){{pageInfo{{hasNextPage endCursor}} edges{{node{{{f}}}}}}}}}}}'
        out, c = [], None
        while True:
            R = gql(q, {"f": json.dumps(filters), "c": c})["project"]["runs"]
            out += [e["node"] for e in R["edges"]]
            if not R["pageInfo"]["hasNextPage"]:
                break
            c = R["pageInfo"]["endCursor"]
        CACHE.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"pulled": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "filters": filters, "keys": keys, "runs": out}))
    raw = p.read_bytes()
    runs = json.loads(raw)["runs"]
    for r in runs:
        r["s"] = json.loads(r["summaryMetrics"] or "{}")
    return runs, hashlib.sha256(raw).hexdigest()


def label(r):
    return re.search(r"run_\d{5}", r["displayName"]).group(0)


def num(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def obe51(s, weighted=True):
    v = []
    for t in OBE:
        if t.startswith("mmlu_"):
            subs = GROUPS[t[5:]]
            w = np.array([COUNTS[x] if weighted else 1 for x in subs], float)
            v.append(float(np.dot(w, [s[MMLU_KEY(x)] for x in subs]) / w.sum()))
        else:
            v.append(s[obe_key(t)])
    return v


def splits(tasks):
    grp = lambda t: "arc" if t.startswith("arc_") else t
    G = sorted({grp(t) for t in tasks})
    out = []
    for m in sorted({len(G) // 2, len(G) - len(G) // 2}):
        for c in combinations(range(len(G)), m):
            a = [t for t in tasks if grp(t) in {G[i] for i in c}]
            out.append((a, [t for t in tasks if t not in a]))
    return out


def scores(labels, X, sp, keys):
    n = len(labels)
    m = lambda d, ts: np.array([np.mean([d[k][t] for t in ts]) for k in labels])
    fixed = {"uncheatable_bpb": -np.array([X["unc"][k] for k in labels]),
             "obe_easy_bpb": -np.array([np.mean(X["obe51"][k]) for k in labels]),
             "qa25_bpb_shares_problems": -np.array([np.mean([X["obe51"][k][OBE.index(t)] for t in QA]) for k in labels]),
             "uncheatable_macro_logged": -np.array([X["unc_macro"][k] for k in labels]),
             "accuracy_all_shares_problems": m(X["s_acc"], [t for a, b in sp[:1] for t in a + b])}
    V = {k: np.zeros((n, n)) for k in keys}
    per = {k: [] for k in keys}
    for a, b in sp:
        t = m(X["t_acc"], b)
        p = dict(fixed)
        p["accuracy_half_a"] = m(X["s_acc"], a)
        p["skill_bpb_half_a"] = -m(X["s_skill"], a)
        p["accuracy_half_b_shares_problems"] = m(X["s_acc"], b)
        p["task_bpb_half_b_shares_problems"] = -m(X["s_skill"], b)
        p["target_own_half_a"] = m(X["t_acc"], a)
        for k in keys:
            v = vmat(p[k], t)
            V[k] += v / len(sp)
            per[k].append(v.sum() / (n * n - n))
    return V, {k: np.array(x) for k, x in per.items()}


ROWS = [("D_primary", "accuracy_half_a", "uncheatable_bpb", "primary"),
        ("D_obe_easy", "accuracy_half_a", "obe_easy_bpb", "secondary; OBE Easy partly shares problems with the target"),
        ("D_same_skill", "accuracy_half_a", "skill_bpb_half_a", "secondary"),
        ("D_same_task_vs_uncheatable", "accuracy_half_b_shares_problems", "uncheatable_bpb",
         "secondary; predictor shares problems with the target"),
        ("D_same_task_vs_same_task_bpb", "accuracy_half_b_shares_problems", "task_bpb_half_b_shares_problems",
         "secondary; both share problems with the target")]
ALL = ["accuracy_half_a", "uncheatable_bpb", "obe_easy_bpb", "skill_bpb_half_a", "accuracy_half_b_shares_problems",
       "task_bpb_half_b_shares_problems", "qa25_bpb_shares_problems", "accuracy_all_shares_problems", "target_own_half_a",
       "uncheatable_macro_logged"]


def report(labels, X, sp, rows=ROWS, keys=ALL):
    n = len(labels)
    V, per = scores(labels, X, sp, keys)
    bs = boot(V, n)
    point = {k: float(v.sum() / (n * n - n)) for k, v in V.items()}
    out = {"mixtures": n, "pairs": n * (n - 1) // 2, "splits": len(sp),
           "A_vs_target_accuracy_half_b": {k: {"A": point[k], "ci95": ci(bs[k]), "split_range95": ci(per[k])} for k in keys}}
    for name, pred, comp, role in rows:
        lo, hi = ci(bs[pred] - bs[comp])
        out[name] = {"role": role, "predictor": pred, "comparator": comp, "D": point[pred] - point[comp], "ci95": [lo, hi],
                     "full_width": hi - lo, "label": verdict(lo, hi, n), "split_range95": ci(per[pred] - per[comp]),
                     "share_of_splits_below_0": float(np.mean(per[pred] - per[comp] < 0))}
    if len(rows) == len(ROWS):
        lab = {k: out[k]["label"] for k in ("D_primary", "D_obe_easy", "D_same_skill")}
        out["wording"] = ("accuracy beats BPB" if set(lab.values()) == {"accuracy ranks better"} else
                          "accuracy beats corpus perplexity (Uncheatable), not every BPB" if lab["D_primary"] == "accuracy ranks better"
                          else "no unqualified claim")
    return out


def main():
    acc = lambda ts: [f"lm_eval/{t}/acc" for t in ts]
    s_tr, h1 = pull("s_train", {"display_name": {"$regex": f"^{S_TAG}/run_"}},
                    UNC_KEYS + ["eval/uncheatable_eval/macro_bpb", "lm_eval/mmlu_5shot/acc", "_step"] + OBE_KEYS)
    t_tr, h2 = pull("t_train", {"display_name": {"$regex": "^pinlin_calvin_xu/data_mixture/ngd3dm2_qsplit2~"}}, OBE_KEYS + ["_step"])
    t_tr = [r for r in t_tr if T_TAG in r["tags"]]
    s_lm, h3 = pull("s_lmeval", {"display_name": {"$regex": f"^run_[0-9]{{5}}-[0-9a-f]{{6}}-4576_lmeval_{S_BUNDLE}$"}}, acc(TASKS10))
    t_lm, h4 = pull("t_lmeval", {"display_name": {"$regex": f"^run_[0-9]{{5}}-[0-9a-f]{{6}}-22887_lmeval_{T_BUNDLE}$"}},
                    acc(T17) + ["lm_eval/averages/macro_avg_acc"])
    pan, h5 = pull("panel", {"display_name": {"$regex": "ngd3dm2_f.*/panel_run_"}}, UNC_KEYS + ["lm_eval/mmlu_5shot/acc"])
    pan = [r for r in pan if P_TAG in r["tags"]]
    assert len(s_tr) == 238 and len(t_tr) == 238 and len(pan) == 10

    S = {label(r): r for r in s_tr}
    T = {label(r): r for r in t_tr}
    by_id = {r["name"]: label(r) for r in s_tr + t_tr}
    has = lambda r, ks: all(k in r["s"] for k in ks)
    qual = lambda lm: {k: sorted([r for r in lm if r["state"] == "finished" and has(r, acc(TASKS10))
                                  and by_id.get(r["displayName"].split("-")[0] + "-" + r["displayName"].split("-")[1]) == k],
                                 key=lambda r: r["createdAt"]) for k in S}
    QS, QT = qual(s_lm), qual(t_lm)
    for lm, tr in ((s_lm, set(r["name"] for r in s_tr)), (t_lm, set(r["name"] for r in t_tr))):
        assert all("-".join(r["displayName"].split("-")[:2]) in tr for r in lm)
    labels = sorted(k for k in S if S[k]["state"] == "finished" and has(S[k], UNC_KEYS) and QS[k] and QT[k])

    def build(pick):
        X = {"s_acc": {}, "t_acc": {}, "s_skill": {}, "unc": {}, "unc_macro": {}, "obe51": {}}
        bad = []
        for k in labels:
            s, a, b = S[k]["s"], pick(QS[k])["s"], pick(QT[k])["s"]
            if not all(num(v) for v in [a[x] for x in acc(TASKS10)] + [b[x] for x in acc(TASKS10)] + [s[x] for x in UNC_KEYS]):
                bad.append(k)
                continue
            if not all(num(s.get(x)) for x in OBE_KEYS + ["eval/uncheatable_eval/macro_bpb"]):
                raise SystemExit(f"secondary value missing or not finite for {k}; the 29.2 subset rule is not implemented")
            X["s_acc"][k] = {t: a[f"lm_eval/{t}/acc"] for t in TASKS10}
            X["t_acc"][k] = {t: b[f"lm_eval/{t}/acc"] for t in TASKS10}
            X["s_skill"][k] = {t: s[SKILL[t]] for t in TASKS10}
            X["unc"][k] = sum(w * s[f"eval/uncheatable_eval/{c}/bpb"] for c, w in UNC.items())
            X["unc_macro"][k] = s["eval/uncheatable_eval/macro_bpb"]
            X["obe51"][k] = obe51(s)
        return X, bad

    first, last = (lambda q: q[0]), (lambda q: q[-1])
    X, bad = build(first)
    use = [k for k in labels if k not in bad]
    SP, SP10 = splits(TASKS), splits(TASKS10)
    assert len(SP) == 70 and len(SP10) == 252
    res = {"design": {"prereg": "prereg/p29.md", "S": S_TAG, "T": T_TAG, "tasks": TASKS, "tasks_r1": TASKS10, "splits": len(SP),
                      "bootstrap": B, "width_rule": 0.1, "min_mixtures": 100, "uncheatable_weights": UNC,
                      "cache_sha256": {"s_train": h1, "t_train": h2, "s_lmeval": h3, "t_lmeval": h4, "panel": h5}},
           "coverage": {"labels": len(S), "meet_inclusion": len(labels), "non_finite_excluded": bad, "analysed": len(use),
                        "s_labels_with_duplicate_runs": sum(len(QS[k]) > 1 for k in labels),
                        "t_labels_with_duplicate_runs": sum(len(QT[k]) > 1 for k in labels),
                        "t_training_run_state": {k: T[k]["state"] for k in use if T[k]["state"] != "finished"}}}
    res["final"] = report(use, X, SP)

    Xl, badl = build(last)
    r1 = report(use, X, SP10, ROWS[:1], ["accuracy_half_a", "uncheatable_bpb"])
    r2u = [k for k in labels if k not in badl]
    r2 = report(r2u, Xl, SP, ROWS[:1], ["accuracy_half_a", "uncheatable_bpb"])
    r3u = [k for k in use if k not in CRASHED]
    r3 = report(r3u, X, SP, ROWS[:1], ["accuracy_half_a", "uncheatable_bpb"])
    res["robustness"] = {"R1_all_10_tasks_252_splits": r1, "R2_last_created_run": r2, "R3_without_crashed_T_training": r3}

    pl = {label(r): r["s"] for r in pan}
    uc = lambda s: sum(w * s[f"eval/uncheatable_eval/{c}/bpb"] for c, w in UNC.items())
    d_unc = [uc(pl[k]) - uc(S[k]["s"]) for k in sorted(pl)]
    d_mm = [pl[k]["lm_eval/mmlu_5shot/acc"] - S[k]["s"]["lm_eval/mmlu_5shot/acc"] for k in sorted(pl)]
    v_unc = np.var([X["unc"][k] for k in use], ddof=1)
    v_mm = np.var([S[k]["s"]["lm_eval/mmlu_5shot/acc"] for k in use if num(S[k]["s"].get("lm_eval/mmlu_5shot/acc"))], ddof=1)
    r_unc = max(0.0, 1 - np.var(d_unc, ddof=1) / 2 / v_unc)
    r_mm = max(0.0, 1 - np.var(d_mm, ddof=1) / 2 / v_mm)
    res["ceilings"] = {"accuracy_noise_ceiling": "not computable: no repeat at T, and no S repeat has the 9 tasks",
                       "practical_ceiling_target_own_half_a": res["final"]["A_vs_target_accuracy_half_b"]["target_own_half_a"],
                       "panel_pairs": sorted(pl), "panel_note": "same weights and trainer seed; data subset seed 97 instead of data seed = index",
                       "s_uncheatable_reliability": r_unc, "s_uncheatable_mean_shift_panel_minus_swarm": float(np.mean(d_unc)),
                       "s_uncheatable_ceiling_target_r1_upper_bound": ceiling(r_unc, 1.0),
                       "s_mmlu5shot_training_time_reliability": r_mm, "s_mmlu5shot_mean_shift": float(np.mean(d_mm))}

    used_t = [first(QT[k]) for k in use]
    k1 = [abs(np.mean([r["s"][f"lm_eval/{t}/acc"] for t in T17]) - r["s"]["lm_eval/averages/macro_avg_acc"])
          for r in used_t if has(r, acc(T17) + ["lm_eval/averages/macro_avg_acc"])]
    t_obe = {k: T[k]["s"] for k in T if has(T[k], OBE_KEYS)}
    rank = lambda w: 1 + sorted(t_obe, key=lambda k: np.mean(obe51(t_obe[k], w))).index("run_00056")
    dup = {}
    for side, Q in (("S", QS), ("T", QT)):
        d = {t: 0.0 for t in TASKS10}
        for k in labels:
            for r in Q[k][1:]:
                for t in TASKS10:
                    d[t] = max(d[t], abs(r["s"][f"lm_eval/{t}/acc"] - Q[k][0]["s"][f"lm_eval/{t}/acc"]))
        dup[side] = d
    res["checks"] = {"K1_t_macro_avg_acc": {"runs": len(used_t), "checked": len(k1), "match_1e-6": int(sum(x <= 1e-6 for x in k1)),
                                            "max_abs_diff": float(max(k1)) if k1 else None},
                     "K2_run_00056_rank_t_obe51": {"runs_ranked": len(t_obe), "mmlu_groups_unweighted": rank(False),
                                                   "mmlu_groups_test_count_weighted": rank(True), "calvin_6665": 2},
                     "K3_duplicate_max_abs_acc_diff": dup}
    res["task_means"] = {side: {t: {"mean": float(np.mean([X[key][k][t] for k in use])), "sd": float(np.std([X[key][k][t] for k in use], ddof=1))}
                                for t in TASKS10} for side, key in (("S", "s_acc"), ("T", "t_acc"))}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    f = res["final"]
    print(json.dumps({"coverage": res["coverage"], **{k: f[k] for k in [r[0] for r in ROWS] + ["wording"]},
                      "A": {k: v["A"] for k, v in f["A_vs_target_accuracy_half_b"].items()},
                      "robustness": {k: {x: v["D_primary"][x] for x in ("D", "ci95", "label")} for k, v in res["robustness"].items()},
                      "ceilings": res["ceilings"], "checks": res["checks"]}, indent=1))


if __name__ == "__main__":
    main()
