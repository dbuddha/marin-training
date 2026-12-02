import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from noise import DATA
from select_evals import EXCLUDED, TASKS as DD_TASKS

HERE = Path(__file__).resolve().parent
DD = DATA / "datadecide-extract-common"


def crossed_anova_two_way(Y):
    """Exact balanced two-way crossed random-effects ANOVA on Y of shape (S, N).

    Model: y_{s,i} = mu + u_s + v_i + e_{s,i}
    Returns raw mean squares (for unbiased pooling across recipes BEFORE truncating at 0)
    as well as single-table truncated variance components.
    """
    S, N = Y.shape
    grand = Y.mean()
    s_means = Y.mean(axis=1, keepdims=True)
    i_means = Y.mean(axis=0, keepdims=True)

    ss_seed = N * float(np.sum((s_means - grand) ** 2))
    ss_item = S * float(np.sum((i_means - grand) ** 2))
    resid = Y - s_means - i_means + grand
    ss_inter = float(np.sum(resid ** 2))

    ms_seed = ss_seed / (S - 1)
    ms_item = ss_item / (N - 1)
    ms_inter = ss_inter / ((S - 1) * (N - 1))

    var_inter = max(ms_inter, 0.0)
    var_seed_raw = (ms_seed - ms_inter) / N
    var_seed = max(var_seed_raw, 0.0)
    var_item = max((ms_item - ms_inter) / S, 0.0)

    mean_var_total = ms_seed / N
    global_share = (var_seed / mean_var_total) if mean_var_total > 0 else 0.0
    return {
        "S": int(S),
        "N": int(N),
        "ms_seed": ms_seed,
        "ms_item": ms_item,
        "ms_inter": ms_inter,
        "var_seed_raw": var_seed_raw,
        "var_seed_global": var_seed,
        "var_item": var_item,
        "var_seed_x_item": var_inter,
        "sd_seed_global": math.sqrt(var_seed),
        "sd_seed_total_mean": math.sqrt(mean_var_total),
        "sd_inter_over_sqrtN": math.sqrt(var_inter / N),
        "global_share_of_seed_var": global_share,
        "item_se_single": math.sqrt((var_item + var_inter) / N),
        "paired_diff_se": math.sqrt(2.0 * var_inter / N),
        "true_diff_sd": math.sqrt(2.0 * mean_var_total),
    }


def analyze_datadecide():
    out = {}
    for size in ("150M", "300M", "1B"):
        per_task = {t: {"acc": [], "lpc": []} for t in DD_TASKS}
        fpr_task = {t: {"acc": [0, 0, 0], "lpc": [0, 0, 0]} for t in DD_TASKS}
        macro_fpr = {"acc": [0, 0, 0], "lpc": [0, 0, 0]}
        # Centered per-recipe task means (S=3 per recipe) for cross-task seed-shift correlation
        task_centered = {"acc": {t: [] for t in DD_TASKS}, "lpc": {t: [] for t in DD_TASKS}}

        for path in sorted(DD.glob("*.parquet")):
            rec = path.stem
            if rec in EXCLUDED:
                continue
            tab = pq.read_table(path, filters=[("size", "=", size)])
            rows = tab.to_pylist()
            by_ts = {}
            for r in rows:
                by_ts.setdefault((r["task"], r["seed"]), []).append((r["item"], float(r["correct"]), float(r["gold_lpc"])))

            seeds = sorted({r["seed"] for r in rows})
            if len(seeds) != 3:
                continue

            task_mats_acc = {}
            task_mats_lpc = {}
            for task in DD_TASKS:
                vecs_acc, vecs_lpc = [], []
                for s in seeds:
                    items = sorted(by_ts[(task, s)], key=lambda x: x[0])
                    vecs_acc.append([x[1] for x in items])
                    vecs_lpc.append([x[2] for x in items])
                Ya = np.array(vecs_acc, dtype=float)
                Yl = np.array(vecs_lpc, dtype=float)
                task_mats_acc[task] = Ya
                task_mats_lpc[task] = Yl
                per_task[task]["acc"].append(crossed_anova_two_way(Ya))
                per_task[task]["lpc"].append(crossed_anova_two_way(Yl))

                ma = Ya.mean(axis=1)
                ml = Yl.mean(axis=1)
                task_centered["acc"][task].extend((ma - ma.mean()).tolist())
                task_centered["lpc"][task].extend((ml - ml.mean()).tolist())

                for metric, Y in (("acc", Ya), ("lpc", Yl)):
                    N = Y.shape[1]
                    for i, j in combinations(range(3), 2):
                        d = abs(float(Y[i].mean() - Y[j].mean()))
                        se_unp = math.hypot(float(Y[i].std(ddof=1) / math.sqrt(N)), float(Y[j].std(ddof=1) / math.sqrt(N)))
                        se_pair = float((Y[i] - Y[j]).std(ddof=1) / math.sqrt(N))
                        fpr_task[task][metric][0] += int(d > 1.96 * se_unp)
                        fpr_task[task][metric][1] += int(d > 1.96 * se_pair)
                        fpr_task[task][metric][2] += 1

            # Macro 10-task unpaired vs paired FPR (disjoint item sets across all 10 DataDecide tasks)
            for metric, mats in (("acc", task_mats_acc), ("lpc", task_mats_lpc)):
                for i, j in combinations(range(3), 2):
                    diff_m = abs(float(np.mean([mats[t][i].mean() - mats[t][j].mean() for t in DD_TASKS])))
                    var_unp = sum(
                        (float(mats[t][i].var(ddof=1)) + float(mats[t][j].var(ddof=1))) / mats[t].shape[1]
                        for t in DD_TASKS
                    ) / (len(DD_TASKS) ** 2)
                    var_pair = sum(
                        float((mats[t][i] - mats[t][j]).var(ddof=1)) / mats[t].shape[1]
                        for t in DD_TASKS
                    ) / (len(DD_TASKS) ** 2)
                    macro_fpr[metric][0] += int(diff_m > 1.96 * math.sqrt(var_unp))
                    macro_fpr[metric][1] += int(diff_m > 1.96 * math.sqrt(var_pair))
                    macro_fpr[metric][2] += 1

        # Cross-task seed-shift correlation (tests whether seed shift is per-task vs benchmark-wide)
        cross_task = {}
        for metric in ("acc", "lpc"):
            M = np.array([task_centered[metric][t] for t in DD_TASKS])  # (10, 3*24)
            cov = (M @ M.T) / (2 * 24)
            sds = np.sqrt(np.diag(cov))
            corr = cov / np.outer(sds, sds)
            off = corr[~np.eye(len(DD_TASKS), dtype=bool)]
            cross_task[metric] = {
                "mean_offdiag_task_seed_corr": float(np.mean(off)),
                "macro_var_over_indep_sum_ratio": float(cov.sum() / np.trace(cov)),
            }

        # Pool mean squares across the 24 recipes FIRST, then truncate ONCE (no upward per-recipe truncation bias!)
        pooled = {}
        for task in DD_TASKS:
            pooled[task] = {}
            for metric in ("acc", "lpc"):
                ms = per_task[task][metric]
                N = ms[0]["N"]
                ms_seed_p = float(np.mean([m["ms_seed"] for m in ms]))
                ms_item_p = float(np.mean([m["ms_item"] for m in ms]))
                ms_inter_p = float(np.mean([m["ms_inter"] for m in ms]))
                v_inter = max(ms_inter_p, 0.0)
                v_seed_raw = (ms_seed_p - ms_inter_p) / N
                v_seed = max(v_seed_raw, 0.0)
                v_item = max((ms_item_p - ms_inter_p) / 3.0, 0.0)
                tot_v = ms_seed_p / N
                uf, pf, npairs = fpr_task[task][metric]
                pooled[task][metric] = {
                    "N": N,
                    "sd_seed_task_shift": math.sqrt(v_seed),
                    "sd_inter_over_sqrtN": math.sqrt(v_inter / N),
                    "sd_seed_total": math.sqrt(tot_v),
                    "task_seed_share_untruncated": v_seed_raw / tot_v if tot_v > 0 else 0.0,
                    "task_seed_share_pooled": v_seed / tot_v if tot_v > 0 else 0.0,
                    "unpaired_se_single": math.sqrt((v_item + v_inter) / N),
                    "paired_diff_se": math.sqrt(2.0 * v_inter / N),
                    "true_diff_sd": math.sqrt(2.0 * tot_v),
                    "unpaired_item_se_fpr": uf / npairs,
                    "paired_item_se_fpr": pf / npairs,
                    "n_same_recipe_pairs": npairs,
                }
        out[size] = {
            "cross_task_seed_correlation": cross_task,
            "macro_same_recipe_fpr": {
                m: {
                    "unpaired_item_se_fpr": macro_fpr[m][0] / macro_fpr[m][2],
                    "paired_item_se_fpr": macro_fpr[m][1] / macro_fpr[m][2],
                    "n_pairs": macro_fpr[m][2],
                }
                for m in ("acc", "lpc")
            },
            "tasks": pooled,
        }
    return out


def main():
    res = {"datadecide": analyze_datadecide()}
    out = HERE / "results" / "random_effects.json"
    out.write_text(json.dumps(res, indent=1))
    for size in ("150M", "300M", "1B"):
        mf = res["datadecide"][size]["macro_same_recipe_fpr"]
        ct = res["datadecide"][size]["cross_task_seed_correlation"]
        print(f"=== DataDecide {size} MACRO FPR (72p) & cross-task corr ===")
        for m in ("acc", "lpc"):
            print(
                f"  {m:4s} unp_FPR={mf[m]['unpaired_item_se_fpr']:.3f} pair_FPR={mf[m]['paired_item_se_fpr']:.3f} "
                f"| cross_task_corr={ct[m]['mean_offdiag_task_seed_corr']:.3f} var/indep={ct[m]['macro_var_over_indep_sum_ratio']:.2f}x"
            )
    print("=== DataDecide 300M pooled-MS task seed shares (no truncation bias) ===")
    for task, d in res["datadecide"]["300M"]["tasks"].items():
        a, l = d["acc"], d["lpc"]
        print(
            f"  {task:14s} N={a['N']:5d} | acc: share={a['task_seed_share_pooled']:.3f} (raw {a['task_seed_share_untruncated']:+.3f}) unp={a['unpaired_item_se_fpr']:.2f} pair={a['paired_item_se_fpr']:.2f} "
            f"| lpc: share={l['task_seed_share_pooled']:.3f} unp={l['unpaired_item_se_fpr']:.2f} pair={l['paired_item_se_fpr']:.2f}"
        )


if __name__ == "__main__":
    main()
