# Post hoc, not registered: Part 29 leave-one-group-out and SciQ placement.
import json
import os
import sys
from pathlib import Path

import numpy as np

import p29_older_swarm as q
from p24_analysis import boot, ci, vmat

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/p29_posthoc.json"
REF = json.loads((HERE / "results/p29_older_swarm.json").read_text())
KEYS = ["accuracy_half_a", "uncheatable_bpb", "target_own_half_a"]
CHANCE = ["arc_challenge_5shot", "csqa_5shot", "winogrande_5shot"]
grp = lambda t: "arc" if t.startswith("arc_") else t


def load():
    # Same pulls, filters and inclusion as p29_older_swarm.main (first copy).
    acc = lambda ts: [f"lm_eval/{t}/acc" for t in ts]
    s_tr, h1 = q.pull("s_train", {"display_name": {"$regex": f"^{q.S_TAG}/run_"}},
                      q.UNC_KEYS + ["eval/uncheatable_eval/macro_bpb", "lm_eval/mmlu_5shot/acc", "_step"] + q.OBE_KEYS)
    t_tr, h2 = q.pull("t_train", {"display_name": {"$regex": "^pinlin_calvin_xu/data_mixture/ngd3dm2_qsplit2~"}},
                      q.OBE_KEYS + ["_step"])
    t_tr = [r for r in t_tr if q.T_TAG in r["tags"]]
    s_lm, h3 = q.pull("s_lmeval", {"display_name": {"$regex": f"^run_[0-9]{{5}}-[0-9a-f]{{6}}-4576_lmeval_{q.S_BUNDLE}$"}},
                      acc(q.TASKS10))
    t_lm, h4 = q.pull("t_lmeval", {"display_name": {"$regex": f"^run_[0-9]{{5}}-[0-9a-f]{{6}}-22887_lmeval_{q.T_BUNDLE}$"}},
                      acc(q.T17) + ["lm_eval/averages/macro_avg_acc"])
    assert len(s_tr) == 238 and len(t_tr) == 238
    S = {q.label(r): r for r in s_tr}
    by_id = {r["name"]: q.label(r) for r in s_tr + t_tr}
    has = lambda r, ks: all(k in r["s"] for k in ks)
    qual = lambda lm: {k: sorted([r for r in lm if r["state"] == "finished" and has(r, acc(q.TASKS10))
                                  and by_id.get("-".join(r["displayName"].split("-")[:2])) == k],
                                 key=lambda r: r["createdAt"]) for k in S}
    QS, QT = qual(s_lm), qual(t_lm)
    labels = sorted(k for k in S if S[k]["state"] == "finished" and has(S[k], q.UNC_KEYS) and QS[k] and QT[k])
    X = {"s_acc": {}, "t_acc": {}, "s_skill": {}, "unc": {}, "unc_macro": {}, "obe51": {}}
    for k in labels:
        s, a, b = S[k]["s"], QS[k][0]["s"], QT[k][0]["s"]
        assert all(q.num(v) for v in [a[x] for x in acc(q.TASKS10)] + [b[x] for x in acc(q.TASKS10)]
                   + [s[x] for x in q.UNC_KEYS + q.OBE_KEYS])
        X["s_acc"][k] = {t: a[f"lm_eval/{t}/acc"] for t in q.TASKS10}
        X["t_acc"][k] = {t: b[f"lm_eval/{t}/acc"] for t in q.TASKS10}
        X["s_skill"][k] = {t: s[q.SKILL[t]] for t in q.TASKS10}
        X["unc"][k] = sum(w * s[f"eval/uncheatable_eval/{c}/bpb"] for c, w in q.UNC.items())
        X["unc_macro"][k] = s["eval/uncheatable_eval/macro_bpb"]
        X["obe51"][k] = q.obe51(s)
    return labels, X, {"s_train": h1, "t_train": h2, "s_lmeval": h3, "t_lmeval": h4}


def short(r):
    a = r["A_vs_target_accuracy_half_b"]
    return {"splits": r["splits"], "accuracy_half_a": a["accuracy_half_a"]["A"], "uncheatable_bpb": a["uncheatable_bpb"]["A"],
            "target_own_half_a": a["target_own_half_a"]["A"], "target_own_half_a_ci95": a["target_own_half_a"]["ci95"],
            "D": r["D_primary"]["D"], "D_ci95": r["D_primary"]["ci95"], "label": r["D_primary"]["label"]}


def main():
    labels, X, sha = load()
    run = lambda sp: short(q.report(labels, X, sp, q.ROWS[:1], KEYS))
    full = q.report(labels, X, q.splits(q.TASKS))
    ref = REF["final"]
    check = {"mixtures": len(labels), "D_primary": full["D_primary"]["D"], "D_ci95": full["D_primary"]["ci95"],
             "ref_D": ref["D_primary"]["D"], "ref_ci95": ref["D_primary"]["ci95"],
             "max_abs_diff_D_and_ci": max(abs(full["D_primary"]["D"] - ref["D_primary"]["D"]),
                                          *[abs(x - y) for x, y in zip(full["D_primary"]["ci95"], ref["D_primary"]["ci95"])]),
             "pull_sha256": sha, "ref_pull_sha256": REF["design"]["cache_sha256"]}
    groups = sorted({grp(t) for t in q.TASKS})
    logo = {g: run(q.splits([t for t in q.TASKS if grp(t) != g])) for g in groups}
    sp = q.splits(q.TASKS)
    sciq_a = [s for s in sp if "sciq_5shot" in s[0]]
    sciq_b = [s for s in sp if "sciq_5shot" in s[1]]
    no_chance = run(q.splits([t for t in q.TASKS if t not in CHANCE]))
    n = len(labels)
    per_task = {}
    for t in q.TASKS:
        V = {"A": vmat(np.array([X["s_acc"][k][t] for k in labels]), np.array([X["t_acc"][k][t] for k in labels]))}
        per_task[t] = {"A": float(V["A"].sum() / (n * n - n)), "ci95": ci(boot(V, n)["A"])}
    macro_sd = {side: float(np.std([np.mean([X[key][k][t] for t in q.TASKS]) for k in labels], ddof=1))
                for side, key in (("llama160", "s_acc"), ("llama200_6b", "t_acc"))}
    res = {"note": "Post hoc, not registered. Same bootstrap as p29_older_swarm (p24_analysis.boot, seed 221, 2000).",
           "reproduction_check": check,
           "without_sciq": logo["sciq_5shot"], "leave_one_group_out": logo,
           "sciq_in_predictor_half": run(sciq_a), "sciq_in_target_half": run(sciq_b),
           "without_3_chance_tasks": no_chance, "per_task_160m_to_200m_same_task": per_task, "macro9_sd": macro_sd}
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "per_task_160m_to_200m_same_task"}, indent=1))
    if check["max_abs_diff_D_and_ci"] > 1e-12:
        print("WARNING: fresh pull does not reproduce results/p29_older_swarm.json", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
