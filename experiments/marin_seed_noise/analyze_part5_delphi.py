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
                scored[track][m][b] = {
                    "obs_seed_sd": math.sqrt(s2),
                    "item_se": math.sqrt(se2),
                    "ratio_sd_over_se": math.sqrt(s2 / se2) if se2 > 0 else float("nan"),
                    "f1_pred_sd": math.sqrt(preds["F1"]),
                    "f2_pred_sd": math.sqrt(preds["F2"]),
                    "loglik": ll,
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
    out = {"fidelity_default_3e18_to_3e20": fidelity, "rungs_3e18_to_6e20": rungs_summary, "blind_forecast_scores": blind_scores}
    dest = HERE / "results" / "part5_delphi_11rung.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"Wrote {dest}: fidelity rungs={len(fidelity)}, full 3-seed rungs={len(rungs_summary)}, blind_scored={blind_scores is not None}")


if __name__ == "__main__":
    main(sys.argv[1])
