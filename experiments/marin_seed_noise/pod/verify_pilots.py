import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

PUBLISHED_3E18 = {
    "mmlu0/acc": 0.24210198957630827,
    "mmlu0/choice_logprob": -2.387243035406351,
    "mmlu5/acc": 0.25675019090031537,
    "mmlu5/choice_logprob": -2.432658160530623,
    "gsm8k/bpb": 1.2496534828521182,
    "humaneval/bpb": 1.031563385520766,
}


def delphi_metrics(path, phase):
    s = json.load(gzip.open(path, "rt"))["samples"]
    mm = "mmlu0" if phase == "p1" else "mmlu5"
    out = {}
    by_subj_acc, by_subj_lp = {}, {}
    q = {}
    for t, v in sorted(s.items()):
        if t.startswith("mmlu_sl_verb"):
            ll = np.array([r["ll"] for r in v])
            gold = np.array([r["gold"] for r in v])
            lse = np.logaddexp.reduce(ll, axis=1)
            acc = (ll.argmax(1) == gold).astype(float)
            lp = ll[np.arange(len(gold)), gold] - lse
            by_subj_acc[t] = float(acc.mean())
            by_subj_lp[t] = float(lp.mean())
            for r, a, l in zip(v, acc, lp):
                q[(f"{mm}/acc", t, r["id"])] = float(a)
                q[(f"{mm}/choice_logprob", t, r["id"])] = float(l)
    if by_subj_acc:
        out[f"{mm}/acc"] = float(np.mean(list(by_subj_acc.values())))
        out[f"{mm}/choice_logprob"] = float(np.mean(list(by_subj_lp.values())))
    for task, name in [("logprob_gsm8k_5shot", "gsm8k"), ("logprob_humaneval_10shot", "humaneval")]:
        if task in s:
            vals = []
            for r in s[task]:
                bpb = -r["ll"][0] / (r["target_bytes"] * math.log(2))
                vals.append(bpb)
                q[(f"{name}/bpb", task, r["id"])] = float(bpb)
            out[f"{name}/bpb"] = float(np.mean(vals))
    for task in ("hellaswag", "arc_easy"):
        if task in s:
            accs, acc_norms, lps = [], [], []
            for r in s[task]:
                ll = np.array(r["ll"])
                g = r["gold"]
                accs.append(float(r.get("acc", float(ll.argmax() == g))))
                acc_norms.append(float(r.get("acc_norm", float(ll.argmax() == g))))
                ch = r.get("arg_cont_chars") or r.get("choice_chars")
                lpc = ll[g] / max(1, ch[g]) if ch else ll[g]
                lps.append(float(lpc))
                q[(f"{task}/lpc", task, r["id"])] = float(lpc)
            out[f"{task}/acc"] = float(np.mean(accs))
            out[f"{task}/acc_norm"] = float(np.mean(acc_norms))
            out[f"{task}/gold_lpc"] = float(np.mean(lps))
    return out, q


def check_delphi():
    p1 = Path("/workspace/out_delphi/p1-3e18-default.json.gz")
    p1r = Path("/workspace/out_delphi/p1-3e18-default-repeat.json.gz")
    p2 = Path("/workspace/out_delphi/p2-3e18-default.json.gz")
    m1, q1 = delphi_metrics(p1, "p1")
    m1r, q1r = delphi_metrics(p1r, "p1")
    m2, _ = delphi_metrics(p2, "p2")
    m = {**m1, **m2}
    print("=== DELPHI 3e18-default FIDELITY ===")
    for k, pub in PUBLISHED_3E18.items():
        got = m.get(k, float("nan"))
        print(f"  {k:22s} got={got:+.6f}  published={pub:+.6f}  diff={got - pub:+.6f}")
    for k in ("hellaswag/acc", "hellaswag/acc_norm", "hellaswag/gold_lpc", "arc_easy/acc", "arc_easy/acc_norm", "arc_easy/gold_lpc"):
        print(f"  {k:22s} got={m.get(k, float('nan')):+.6f}")
    diffs = [abs(q1[k] - q1r[k]) for k in q1 if k in q1r]
    print(f"A/A check over {len(diffs)} per-question values: max_abs_diff={max(diffs):.6g}")


def check_calvin():
    from olmo_eval.evals.tasks.mmlu import _HUMANITIES, _OTHER, _SOCIAL_SCIENCES, _STEM

    ref = json.loads(Path("/workspace/calvin_ref_160m_rep00.json").read_text())
    p1 = json.load(gzip.open("/workspace/out_calvin/llama_160m_1p2b/proportional_repeat_00_p1.json.gz", "rt"))
    p2 = json.load(gzip.open("/workspace/out_calvin/llama_160m_1p2b/proportional_repeat_00_p2.json.gz", "rt"))
    print("=== CALVIN 160M repeat_00 FIDELITY ===")
    print("metrics keys:", len(p1["metrics"]), "instance keys:", len(p1["instances"]))

    got_by_spec = {}
    vals_by_spec = {}
    for spec, rows in p1["instances"].items():
        vs = [r["bpb"] for r in rows if r["bpb"] is not None]
        if vs:
            got_by_spec[spec] = float(np.mean(vs))
            vals_by_spec[spec] = vs

    # Map canonical specs to Calvin's 51 task_ids; check BOTH macro and micro MMLU group aggregation
    mapped = {}
    for group_name, subs in [
        ("mmlu_stem", _STEM),
        ("mmlu_humanities", _HUMANITIES),
        ("mmlu_social_sciences", _SOCIAL_SCIENCES),
        ("mmlu_other", _OTHER),
    ]:
        sub_means = []
        sub_all = []
        for s in subs:
            for spec, v in got_by_spec.items():
                if spec.startswith(f"mmlu_{s}:") or spec == f"mmlu_{s}":
                    sub_means.append(v)
                    sub_all.extend(vals_by_spec[spec])
                    break
        if sub_means:
            macro_v = float(np.mean(sub_means))
            micro_v = float(np.mean(sub_all))
            print(f"  MMLU group {group_name:22s} n_sub={len(sub_means)} macro={macro_v:.6f} micro={micro_v:.6f} ref={ref[group_name]:.6f}")
            mapped[group_name] = micro_v

    for spec, v in got_by_spec.items():
        base = spec.split(":")[0]
        if base in ref:
            mapped[base] = v

    errs = []
    xs, ys = [], []
    for tid in sorted(ref):
        if tid == "obe_easy":
            continue
        if tid in mapped:
            d = mapped[tid] - ref[tid]
            errs.append((abs(d), tid, mapped[tid], ref[tid], d))
            xs.append(mapped[tid])
            ys.append(ref[tid])
        else:
            print(f"  MISSING in got: {tid}")
    print(f"Matched {len(xs)}/51 tasks")
    if xs:
        rho, _ = stats.spearmanr(xs, ys)
        obe_got = float(np.mean(xs))
        print(f"OBE Easy mean: got={obe_got:.6f} vs ref={ref['obe_easy']:.6f} (diff={obe_got - ref['obe_easy']:+.6f})")
        print(f"Spearman={rho:.6f}, median_abs_err={np.median([e[0] for e in errs]):.6f}, max_abs_err={max(e[0] for e in errs):.6f}")
        print("Worst 8 tasks:")
        for _, tid, g, r, d in sorted(errs, reverse=True)[:8]:
            print(f"  {tid:38s} got={g:.6f} ref={r:.6f} diff={d:+.6f}")

    # A/A check matched strictly by instance id
    aa = []
    for spec, r1 in p1["instances"].items():
        r2_map = {(r["id"], r.get("native_id")): r["bpb"] for r in p2["instances"].get(spec, [])}
        for a in r1:
            k = (a["id"], a.get("native_id"))
            b = r2_map.get(k)
            if a["bpb"] is not None and b is not None:
                aa.append(abs(a["bpb"] - b))
    print(f"A/A check over {len(aa)} id-matched items: max_abs_diff={max(aa) if aa else float('nan'):.6g}")


if __name__ == "__main__":
    if sys.argv[1] == "delphi":
        check_delphi()
    elif sys.argv[1] == "calvin":
        check_calvin()
