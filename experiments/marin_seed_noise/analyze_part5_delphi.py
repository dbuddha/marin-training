import gzip
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import stats

from fit_delphi_blind import FIT_RUNGS, TARGETS, chi2_nll, extract_blind_metrics
from random_effects import crossed_anova_two_way

HERE = Path(__file__).resolve().parent
PUB_PARQUET = HERE.parent / "marin_mixture_research" / "sources" / "delphi-2026-11-13" / "mmlu-emergence.parquet"


def load_published():
    rows = pq.read_table(PUB_PARQUET).to_pylist()
    out = {}
    for r in rows:
        if r["kind"] not in ("mmlu-delphi", "gsm8k-delphi", "humaneval-delphi"):
            continue
        b = str(r["budget"]).replace("+", "")
        out.setdefault(b, {})
        if r["kind"] == "mmlu-delphi" and r["shot"] == 0:
            out[b]["mmlu0/acc"] = float(r["accuracy"])
            out[b]["mmlu0/choice_logprob"] = float(r["choice_logprob"])
        elif r["kind"] == "gsm8k-delphi":
            out[b]["gsm8k/bpb"] = float(r["macro_bpb"])
        elif r["kind"] == "humaneval-delphi":
            out[b]["humaneval/bpb"] = float(r["macro_bpb"])
    return out


def extract_all_p1(gz_path):
    s = json.load(gzip.open(gz_path, "rt"))["samples"]
    out = {}
    # MMLU 0-shot micro + macro
    mmlu_rows = [(t, r) for t, v in sorted(s.items()) if t.startswith("mmlu_sl_verb") for r in v]
    if mmlu_rows:
        by_sub_acc, by_sub_lp = {}, {}
        all_acc, all_lp = [], []
        for t, v in sorted(s.items()):
            if not t.startswith("mmlu_sl_verb"):
                continue
            v = sorted(v, key=lambda r: r["id"])
            ll = np.array([r["ll"] for r in v])
            gold = np.array([r["gold"] for r in v])
            lse = np.logaddexp.reduce(ll, axis=1)
            acc = (ll.argmax(1) == gold).astype(float)
            lp = ll[np.arange(len(gold)), gold] - lse
            by_sub_acc[t] = float(acc.mean())
            by_sub_lp[t] = float(lp.mean())
            all_acc.append(acc)
            all_lp.append(lp)
        out["mmlu0/acc_macro"] = float(np.mean(list(by_sub_acc.values())))
        out["mmlu0/choice_logprob_macro"] = float(np.mean(list(by_sub_lp.values())))
        out["mmlu0/acc_vec"] = np.concatenate(all_acc)
        out["mmlu0/choice_logprob_vec"] = np.concatenate(all_lp)

    for task, name in [("logprob_gsm8k_5shot", "gsm8k"), ("logprob_humaneval_10shot", "humaneval")]:
        if task in s:
            v = sorted(s[task], key=lambda r: r["id"])
            vec = np.array([-r["ll"][0] / (r["target_bytes"] * math.log(2)) for r in v], dtype=float)
            out[f"{name}/bpb_vec"] = vec

    for task in ("hellaswag", "arc_easy"):
        if task in s:
            rows = sorted(s[task], key=lambda r: r["id"])
            out[f"{task}/acc_norm_vec"] = np.array([float(r["acc_norm"]) for r in rows], dtype=float)
            out[f"{task}/gold_lpc_vec"] = np.array([
                float(r["ll"][r["gold"]]) / max(1, (r.get("arg_cont_chars") or r["choice_chars"])[r["gold"]])
                for r in rows
            ], dtype=float)
    return out


def score_blind_forecasts(data_dir):
    fcast = json.loads((HERE / "forecasts" / "delphi_blind.json").read_text())
    root = Path(data_dir)
    held = {}
    for b in ("1e21", "1e22"):
        held[b] = {}
        for s in ("default", "seed42", "seed62746"):
            p = root / f"blind-{b}-{s}.json.gz"
            if not p.exists():
                return None
            held[b][s] = extract_blind_metrics(p)

    scored = {}
    for track, seed_list in [("same_codebase_42_62746", ("seed42", "seed62746")), ("all_3seed", ("default", "seed42", "seed62746"))]:
        df = len(seed_list) - 1
        scored[track] = {}
        for m, g in fcast[track].items():
            scored[track][m] = {}
            for b in ("1e21", "1e22"):
                ys = [held[b][s][m][0] for s in seed_list]
                s2 = float(np.var(ys, ddof=1))
                se2 = float(held[b][seed_list[0]][m][1])
                preds = {
                    "F1": g["targets"][b]["f1_seed_sd"] ** 2,
                    "F2": g["f2"]["c2"] * se2,
                    "B1": se2,
                    "B2": g["b2_var"],
                    "B3": g["b3_var"],
                    "oracle": max(s2, 1e-18),
                }
                ll = {}
                for name, vp in preds.items():
                    vp = max(vp, 1e-18)
                    # Exact chi2 log density of s2 where (df * s2 / vp) ~ chi2_df
                    ll[name] = float(stats.chi2.logpdf(df * s2 / vp, df) + math.log(df / vp))
                best_base = max(ll["B1"], ll["B2"], ll["B3"])
                # Plug-in 90% predictive interval coverage for s2 under (df * s2 / vp) ~ chi2_df
                lo_q, hi_q = stats.chi2.ppf(0.05, df), stats.chi2.ppf(0.95, df)
                cov90 = {
                    name: bool((lo_q * vp / df) <= s2 <= (hi_q * vp / df))
                    for name, vp in preds.items()
                    if name != "oracle"
                }
                scored[track][m][b] = {
                    "obs_seed_sd": math.sqrt(s2),
                    "item_se": math.sqrt(se2),
                    "ratio_sd_over_se": math.sqrt(s2 / se2) if se2 > 0 else float("nan"),
                    "f1_pred_sd": math.sqrt(preds["F1"]),
                    "f2_pred_sd": math.sqrt(preds["F2"]),
                    "loglik": ll,
                    "cover90_plugin": cov90,
                    "f1_minus_best_base": ll["F1"] - best_base,
                    "f2_minus_best_base": ll["F2"] - best_base,
                }
    return scored


def main(data_dir):
    root = Path(data_dir)
    pub = load_published()

    fidelity = {}
    rungs_summary = {}
    metrics_vecs = ["mmlu0/acc_vec", "mmlu0/choice_logprob_vec", "gsm8k/bpb_vec", "hellaswag/acc_norm_vec", "hellaswag/gold_lpc_vec", "arc_easy/acc_norm_vec", "arc_easy/gold_lpc_vec"]

    for slug, flops in FIT_RUNGS:
        ds = {}
        for s in ("default", "seed42", "seed62746"):
            p = root / f"p1-{slug}-{s}.json.gz"
            if p.exists():
                ds[s] = extract_all_p1(p)
        if "default" in ds and slug in pub:
            fidelity[slug] = {
                "mmlu0/acc": [ds["default"]["mmlu0/acc_macro"], pub[slug]["mmlu0/acc"]],
                "mmlu0/choice_logprob": [ds["default"]["mmlu0/choice_logprob_macro"], pub[slug]["mmlu0/choice_logprob"]],
                "gsm8k/bpb": [float(ds["default"]["gsm8k/bpb_vec"].mean()), pub[slug]["gsm8k/bpb"]],
                "humaneval/bpb": [float(ds["default"]["humaneval/bpb_vec"].mean()), pub[slug]["humaneval/bpb"]],
            }
        if len(ds) == 3:
            rungs_summary[slug] = {"flops": flops, "same_code_42_62746": {}, "all_3seed": {}}
            for mv in metrics_vecs:
                label = mv.replace("_vec", "")
                Y3 = np.stack([ds[s][mv] for s in ("default", "seed42", "seed62746")])
                Y2 = np.stack([ds[s][mv] for s in ("seed42", "seed62746")])
                rungs_summary[slug]["all_3seed"][label] = crossed_anova_two_way(Y3)
                rungs_summary[slug]["same_code_42_62746"][label] = crossed_anova_two_way(Y2)

    blind_scores = score_blind_forecasts(data_dir)

    # 11-rung paired vs unpaired FPR + 1e21/1e22 --seed 0,0,0,0 GSM8K fidelity
    gsm_1e21_22_fid = {}
    for b in ("1e21", "1e22"):
        p = root / f"blind-{b}-default.json.gz"
        if p.exists() and b in pub:
            d = extract_all_p1(p)
            gsm_1e21_22_fid[b] = [float(d["gsm8k/bpb_vec"].mean()), pub[b]["gsm8k/bpb"]]

    all_rungs = [s for s, _ in FIT_RUNGS] + ["1e21", "1e22"]
    fpr_11rung = {}
    for mv in ("gsm8k/bpb_vec", "hellaswag/acc_norm_vec", "hellaswag/gold_lpc_vec", "arc_easy/acc_norm_vec", "arc_easy/gold_lpc_vec"):
        u2 = p2 = u3 = p3 = 0
        gshares = []
        ms_s_list, ms_i_list = [], []
        n_rungs_ok = 0
        for slug in all_rungs:
            prefix = "blind" if slug in ("1e21", "1e22") else "p1"
            ps = [root / f"{prefix}-{slug}-{s}.json.gz" for s in ("default", "seed42", "seed62746")]
            if not all(x.exists() for x in ps):
                continue
            n_rungs_ok += 1
            vecs = [extract_all_p1(x)[mv] for x in ps]
            N = len(vecs[0])
            an = crossed_anova_two_way(np.stack(vecs[1:]))
            gshares.append(an["global_share_of_seed_var"])
            ms_s_list.append(an["ms_seed"])
            ms_i_list.append(an["ms_inter"])
            d = abs(float(vecs[1].mean() - vecs[2].mean()))
            seu = math.hypot(float(vecs[1].std(ddof=1) / math.sqrt(N)), float(vecs[2].std(ddof=1) / math.sqrt(N)))
            sep = float((vecs[1] - vecs[2]).std(ddof=1) / math.sqrt(N))
            u2 += int(d > 1.96 * seu)
            p2 += int(d > 1.96 * sep)
            for i, j in combinations(range(3), 2):
                d3 = abs(float(vecs[i].mean() - vecs[j].mean()))
                seu3 = math.hypot(float(vecs[i].std(ddof=1) / math.sqrt(N)), float(vecs[j].std(ddof=1) / math.sqrt(N)))
                sep3 = float((vecs[i] - vecs[j]).std(ddof=1) / math.sqrt(N))
                u3 += int(d3 > 1.96 * seu3)
                p3 += int(d3 > 1.96 * sep3)
        label = mv.replace("_vec", "")
        ms_s_p = float(np.mean(ms_s_list)) if ms_s_list else 0.0
        ms_i_p = float(np.mean(ms_i_list)) if ms_i_list else 0.0
        pooled_share = max(0.0, (ms_s_p - ms_i_p) / ms_s_p) if ms_s_p > 0 else 0.0
        fpr_11rung[label] = {
            "n_rungs": n_rungs_ok,
            "median_global_seed_share_same_code": float(np.median(gshares)) if gshares else None,
            "pooled_ms_seed_share_same_code": pooled_share,
            "same_code_unpaired_fpr": u2 / n_rungs_ok if n_rungs_ok else None,
            "same_code_paired_fpr": p2 / n_rungs_ok if n_rungs_ok else None,
            "same_code_counts": [u2, p2, n_rungs_ok],
            "all_3seed_unpaired_fpr": u3 / (3 * n_rungs_ok) if n_rungs_ok else None,
            "all_3seed_paired_fpr": p3 / (3 * n_rungs_ok) if n_rungs_ok else None,
            "all_3seed_counts": [u3, p3, 3 * n_rungs_ok],
        }

    out = {
        "fidelity_default_3e18_to_3e20": fidelity,
        "fidelity_gsm8k_1e21_1e22_seed0": gsm_1e21_22_fid,
        "rungs_3e18_to_6e20": rungs_summary,
        "blind_forecast_scores": blind_scores,
        "fpr_11rung_3e18_to_1e22": fpr_11rung,
    }
    dest = HERE / "results" / "part5_delphi_11rung.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"Wrote {dest}: fidelity rungs={len(fidelity)}, full 3-seed rungs={len(rungs_summary)}, blind_scored={blind_scores is not None}")
    for b, pair in gsm_1e21_22_fid.items():
        print(f"  GSM8K {b} (--seed 0,0,0,0): got={pair[0]:.6f} pub={pair[1]:.6f} diff={pair[0]-pair[1]:+.6f}")
    print("=== 11-RUNG DELPHI PAIRED vs UNPAIRED FPR ===")
    for k, v in fpr_11rung.items():
        u2, p2, n2 = v["same_code_counts"]
        u3, p3, n3 = v["all_3seed_counts"]
        print(f"  {k:20s} med_global={v['median_global_seed_share_same_code']:.3f} | same-code unp={u2:2d}/{n2} ({u2/n2:.2f}) pair={p2:2d}/{n2} ({p2/n2:.2f}) | 3-seed unp={u3:2d}/{n3} ({u3/n3:.2f}) pair={p3:2d}/{n3} ({p3/n3:.2f})")


if __name__ == "__main__":
    main(sys.argv[1])
