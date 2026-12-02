import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from select_evals import TASKS as DD_TASKS, accuracy as dd_acc, runs as dd_runs, table as dd_table
from swarm_select import OBE, SMALL, LARGE, QWEN, UNC, accuracy as sw_acc, swarm

HERE = Path(__file__).resolve().parent


def datadecide_error_analysis():
    r = dd_runs()
    recipes = sorted({k[0] for k in r})
    tr = dd_table(r, "1B", "macro/acc")
    truth = {rec: float(np.mean([y for _, y, _ in v])) for rec, v in tr.items()}

    # Per-task variance decomposition of 10-task macro accuracy at 150M, 300M, 1B
    var_decomp = {}
    for size in ("150M", "300M", "1B"):
        centered = []
        for task in DD_TASKS:
            t = dd_table(r, size, f"{task}/acc")
            vals = []
            for rec in recipes:
                ys = np.array([y for _, y, _ in t[rec]])
                vals.extend((ys - ys.mean()).tolist())
            centered.append(vals)
        mat = np.array(centered)
        cov = (mat @ mat.T) / (2 * len(recipes))
        macro_var = float(cov.sum() / (len(DD_TASKS) ** 2))
        diag_share = float(np.trace(cov) / cov.sum())
        by_task = {
            task: {
                "seed_sd": float(math.sqrt(cov[i, i])),
                "cov_share_of_macro_var": float(cov[i].sum() / cov.sum()),
                "diag_share_of_diag_sum": float(cov[i, i] / np.trace(cov)),
            }
            for i, task in enumerate(DD_TASKS)
        }
        var_decomp[size] = {
            "macro_seed_sd": float(math.sqrt(macro_var)),
            "diag_share_of_macro_var": diag_share,
            "by_task": dict(sorted(by_task.items(), key=lambda kv: -kv[1]["cov_share_of_macro_var"])),
        }

    # Out-of-sample task weighting fit on 150M, evaluated at 300M (k=1) against 1B macro accuracy, with bootstrap 95% CIs
    s2_150 = {"acc": {}, "lpc": {}}
    des_sd_150 = {"acc": {}, "lpc": {}}
    snr_150 = {"acc": {}, "lpc": {}}
    for kind in ("acc", "lpc"):
        for task in DD_TASKS:
            tb = dd_table(r, "150M", f"{task}/{kind}")
            v = float(np.mean([np.var([y for _, y, _ in tb[rec]], ddof=1) for rec in recipes]))
            d = float(np.std([np.mean([y for _, y, _ in tb[rec]]) for rec in recipes], ddof=1))
            s2_150[kind][task] = v
            des_sd_150[kind][task] = d
            snr_150[kind][task] = d / math.sqrt(v)

    rng = np.random.default_rng(221)
    boots = [list(rng.choice(recipes, len(recipes))) for _ in range(2000)]

    def eval_rule(kind, weights, zscore=False):
        w = np.array([weights[t] for t in DD_TASKS], dtype=float)
        w = w / w.sum()
        picks = []
        for seed_idx in range(3):
            pick = {}
            for rec in recipes:
                vals = []
                for t in DD_TASKS:
                    x = dd_table(r, "300M", f"{t}/{kind}")[rec][seed_idx][1]
                    if zscore:
                        x = x / des_sd_150[kind][t]
                    vals.append(x)
                pick[rec] = float(np.dot(w, vals))
            picks.append(pick)
        full_da = float(np.mean([dd_acc(recipes, truth, p) for p in picks]))
        boot_das = [float(np.mean([dd_acc(b, truth, p) for p in picks])) for b in boots]
        return full_da, boot_das, {t: float(wi) for t, wi in zip(DD_TASKS, w)}

    rules_spec = [
        ("equal_acc", "acc", {t: 1.0 for t in DD_TASKS}, False),
        ("equal_lpc", "lpc", {t: 1.0 for t in DD_TASKS}, False),
        ("inv_var_lpc_raw", "lpc", {t: 1.0 / s2_150["lpc"][t] for t in DD_TASKS}, False),
        ("zscore_equal_lpc", "lpc", {t: 1.0 for t in DD_TASKS}, True),
        ("inv_var_acc_raw", "acc", {t: 1.0 / s2_150["acc"][t] for t in DD_TASKS}, False),
        ("inv_sd_acc_raw", "acc", {t: 1.0 / math.sqrt(s2_150["acc"][t]) for t in DD_TASKS}, False),
        ("zscore_snr_acc", "acc", snr_150["acc"], True),
        ("zscore_snr2_acc", "acc", {t: snr_150["acc"][t] ** 2 for t in DD_TASKS}, True),
        ("zscore_snr_lpc", "lpc", snr_150["lpc"], True),
    ]
    raw_out = {}
    for name, kind, wdict, zs in rules_spec:
        da, bdas, wnorm = eval_rule(kind, wdict, zscore=zs)
        raw_out[name] = (da, bdas, wnorm)

    base_acc_b = raw_out["equal_acc"][1]
    base_lpc_b = raw_out["equal_lpc"][1]
    weighting = {}
    for name, kind, _, _ in rules_spec:
        da, bdas, wnorm = raw_out[name]
        ref_b = base_acc_b if kind == "acc" else base_lpc_b
        ref_da = raw_out["equal_acc"][0] if kind == "acc" else raw_out["equal_lpc"][0]
        diffs = [x - y for x, y in zip(bdas, ref_b)]
        weighting[name] = {
            "da": da,
            "diff_vs_equal_same_kind": da - ref_da,
            "ci95_diff": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
            "max_task_weight": max(wnorm.values()),
        }

    # Concrete failure pairs at k=1 (averaged over the 3 single-seed matchups, matching primary k=1 setting)
    t_hs = dd_table(r, "300M", "hellaswag/lpc")
    t_mac = dd_table(r, "300M", "macro/acc")
    t_hs1b = dd_table(r, "1B", "hellaswag/lpc")
    failures = []
    for a, b in combinations(recipes, 2):
        gap_1b = truth[a] - truth[b]
        hs_1b = float(np.mean([y for _, y, _ in t_hs1b[a]]) - np.mean([y for _, y, _ in t_hs1b[b]]))
        mac_ok = sum(np.sign(t_mac[a][k][1] - t_mac[b][k][1]) == np.sign(gap_1b) for k in range(3))
        hs_ok = sum(np.sign(t_hs[a][k][1] - t_hs[b][k][1]) == np.sign(gap_1b) for k in range(3))
        if hs_ok == 0 and mac_ok == 3:
            failures.append({
                "pair": [a, b],
                "1b_macro_gap": gap_1b,
                "300m_macro_mean_gap": float(np.mean([y for _, y, _ in t_mac[a]]) - np.mean([y for _, y, _ in t_mac[b]])),
                "300m_hellaswag_lpc_mean_gap": float(np.mean([y for _, y, _ in t_hs[a]]) - np.mean([y for _, y, _ in t_hs[b]])),
                "1b_hellaswag_lpc_gap": hs_1b,
                "hellaswag_consistent_across_scale": bool(
                    np.sign(np.mean([y for _, y, _ in t_hs[a]]) - np.mean([y for _, y, _ in t_hs[b]])) == np.sign(hs_1b)
                ),
            })
    failures.sort(key=lambda x: -abs(x["1b_macro_gap"]))

    return {
        "variance_decomposition": var_decomp,
        "weighting_300m_k1": weighting,
        "k1_all3seeds_snr_wrong_agg_right_count": len(failures),
        "k1_failures_hellaswag_self_consistent": sum(f["hellaswag_consistent_across_scale"] for f in failures),
        "top_10_failure_pairs": failures[:10],
    }


def swarm_error_analysis():
    sd, _, sr = swarm(SMALL)
    ld, _, lr = swarm(LARGE)
    qd, _, qr = swarm(QWEN)
    labels = sorted(sd)
    full = np.arange(len(labels))
    i_idx, j_idx = np.triu_indices(len(labels), 1)
    obe_cols = [f"bpb__{t}" for t in OBE]

    # Verify seed semantics on each swarm's 10 repeats
    seed_semantics = {}
    for name, reps in [("llama_160m_1p2b", sr), ("llama_200m_6b", lr), ("qwen3_360m_1p6b", qr)]:
        seed_semantics[name] = {
            "n_repeats": len(reps),
            "unique_trainer_seeds": sorted({r["trainer_seed"] for r in reps}),
            "unique_data_seeds": sorted({r["data_seed"] for r in reps}),
            "varies": "data_seed_only" if len({r["trainer_seed"] for r in reps}) == 1 else "trainer_seed_with_data_seed_unset",
        }

    # 1. Per-task diagonal repeat SDs and aggregate diagonal vs off-diagonal variance share (rank<=9 safe)
    rep_decomp = {}
    for name, reps in [("llama_160m_1p2b", sr), ("llama_200m_6b", lr), ("qwen3_360m_1p6b", qr)]:
        mat = np.array([[float(r[c]) for r in reps] for c in obe_cols])
        cov = np.cov(mat, ddof=1)
        macro_var = float(cov.sum() / (len(obe_cols) ** 2))
        diag_var = float(np.trace(cov) / (len(obe_cols) ** 2))
        per_task_sd = {c.replace("bpb__", ""): float(math.sqrt(cov[k, k])) for k, c in enumerate(obe_cols)}
        rep_decomp[name] = {
            "seed_semantics": seed_semantics[name]["varies"],
            "macro_repeat_sd": float(math.sqrt(macro_var)),
            "diag_component_sd": float(math.sqrt(diag_var)),
            "diag_share_of_macro_var": float(diag_var / macro_var),
            "off_diag_share_of_macro_var": float(1.0 - diag_var / macro_var),
            "top_10_task_repeat_sds": dict(sorted(per_task_sd.items(), key=lambda kv: -kv[1])[:10]),
            "bottom_5_task_repeat_sds": dict(sorted(per_task_sd.items(), key=lambda kv: kv[1])[:5]),
        }

    # 2. Exact U-statistic attenuation + empirical Monte Carlo noise-vs-transfer split (no Sheppard arccos bug!)
    rng_mc = np.random.default_rng(221)

    def decompose_pair(s_d, s_r, l_d, l_r, col, single_col):
        xs = np.array([float(s_d[x][col]) for x in labels])
        xl = np.array([float(l_d[x][col]) for x in labels])
        sig_s = float(np.std([float(r[col]) for r in s_r], ddof=1))
        sig_l = float(np.std([float(r[col]) for r in l_r], ddof=1))

        ds = xs[i_idx] - xs[j_idx]
        dl = xl[i_idx] - xl[j_idx]
        obs_err = float(np.mean(np.sign(ds) != np.sign(dl)))

        # Exact Pearson r and Spearman attenuation correction directly on xs, xl (ddof=1)
        var_s = float(np.var(xs, ddof=1))
        var_l = float(np.var(xl, ddof=1))
        cov_sl = float(np.cov(xs, xl, ddof=1)[0, 1])
        r_obs = float(cov_sl / math.sqrt(var_s * var_l))
        var_ts = max(var_s - sig_s ** 2, 1e-12)
        var_tl = max(var_l - sig_l ** 2, 1e-12)
        r_true = float(min(1.0, max(-1.0, cov_sl / math.sqrt(var_ts * var_tl))))

        # Empirical Monte Carlo noise floor on the ACTUAL non-Gaussian (xs, xl) vectors (200 draws)
        n_mc = 200
        # 1) If small rung had same true ranking as xl (perfect transfer), what error would small+large noise alone cause?
        mc_both_from_xl = []
        mc_small_only = []
        mc_large_only = []
        for _ in range(n_mc):
            ns = rng_mc.normal(0.0, sig_s, size=len(labels))
            nl = rng_mc.normal(0.0, sig_l, size=len(labels))
            # Scale small-rung noise to xl's signal scale so SNR_small is preserved on xl's empirical distribution
            scale = math.sqrt(var_tl / var_ts)
            y1 = xl + ns * scale
            y2 = xl + nl
            mc_both_from_xl.append(float(np.mean(np.sign(y1[i_idx] - y1[j_idx]) != np.sign(y2[i_idx] - y2[j_idx]))))
            mc_small_only.append(float(np.mean(np.sign((xs + ns)[i_idx] - (xs + ns)[j_idx]) != np.sign(ds))))
            mc_large_only.append(float(np.mean(np.sign((xl + nl)[i_idx] - (xl + nl)[j_idx]) != np.sign(dl))))

        # Unbiased single-rung clear-pair conditioning (NEVER condition on both rungs simultaneously)
        clear_large = np.abs(dl) > 3 * math.sqrt(2) * sig_l
        clear_small = np.abs(ds) > 3 * math.sqrt(2) * sig_s
        err_clear_large = float(np.mean(np.sign(ds[clear_large]) != np.sign(dl[clear_large])))
        err_clear_small = float(np.mean(np.sign(ds[clear_small]) != np.sign(dl[clear_small])))

        # Single-task breadth vs transfer check
        x_single_s = np.array([float(s_d[x][single_col]) for x in labels])
        x_single_l = np.array([float(l_d[x][single_col]) for x in labels])
        return {
            "observed_error": obs_err,
            "observed_da": 1.0 - obs_err,
            "sig_small": sig_s,
            "sig_large": sig_l,
            "design_sd_small": math.sqrt(var_s),
            "design_sd_large": math.sqrt(var_l),
            "pearson_r_obs": r_obs,
            "pearson_r_deattenuated_true": r_true,
            "empirical_mc_noise_floor": {
                "combined_noise_only_err_on_empirical_xl": float(np.mean(mc_both_from_xl)),
                "small_rung_self_flip_err": float(np.mean(mc_small_only)),
                "large_rung_self_flip_err": float(np.mean(mc_large_only)),
                "implied_excess_transfer_err": float(obs_err - np.mean(mc_both_from_xl)),
            },
            "clear_target_only": {"n_pairs": int(clear_large.sum()), "error": err_clear_large},
            "clear_small_only": {"n_pairs": int(clear_small.sum()), "error": err_clear_small},
            "single_task_check": {
                "task": single_col,
                "da_vs_large_agg": float(np.mean(np.sign(x_single_s[i_idx] - x_single_s[j_idx]) == np.sign(dl))),
                "same_rung_agree_small": float(np.mean(np.sign(x_single_s[i_idx] - x_single_s[j_idx]) == np.sign(ds))),
                "same_rung_agree_large": float(np.mean(np.sign(x_single_l[i_idx] - x_single_l[j_idx]) == np.sign(dl))),
                "self_transfer_small_to_large": float(
                    np.mean(np.sign(x_single_s[i_idx] - x_single_s[j_idx]) == np.sign(x_single_l[i_idx] - x_single_l[j_idx]))
                ),
            },
        }

    decomp = {
        "obe_160m_to_200m6b": decompose_pair(sd, sr, ld, lr, "bpb__obe_easy", "bpb__sciq"),
        "unc_160m_to_200m6b": decompose_pair(sd, sr, ld, lr, "bpb__uncheatable", "bpb__uncheatable/bbc_news"),
        "obe_160m_to_qwen360m": decompose_pair(sd, sr, qd, qr, "bpb__obe_easy", "bpb__sciq"),
        "obe_qwen360m_to_200m6b": decompose_pair(qd, qr, ld, lr, "bpb__obe_easy", "bpb__sciq"),
    }

    # 3. Task weighting with 2,000-draw mixture bootstrap 95% CIs on BOTH 160M->200M/6B AND 160M->Qwen3 360M
    rep_sd_160 = {c: float(np.std([float(r[c]) for r in sr], ddof=1)) for c in obe_cols}
    des_sd_160 = {c: float(np.std([float(r[c]) for r in sd.values()], ddof=1)) for c in obe_cols}
    snr_160 = {c: des_sd_160[c] / rep_sd_160[c] for c in obe_cols}

    rng_b = np.random.default_rng(221)
    boots = [rng_b.choice(len(labels), len(labels)) for _ in range(2000)]

    def eval_weighting_target(target_dict):
        t_vec = np.array([float(target_dict[x]["bpb__obe_easy"]) for x in labels])
        rules = [
            ("equal_51", {c: 1.0 for c in obe_cols}, False),
            ("inv_var_raw_160m", {c: 1.0 / (rep_sd_160[c] ** 2) for c in obe_cols}, False),
            ("inv_sd_raw_160m", {c: 1.0 / rep_sd_160[c] for c in obe_cols}, False),
            ("zscore_equal_160m", {c: 1.0 for c in obe_cols}, True),
            ("zscore_snr_160m", snr_160, True),
            ("zscore_snr2_160m", {c: snr_160[c] ** 2 for c in obe_cols}, True),
            ("snr_weighted_raw_160m", snr_160, False),
        ]
        preds = {}
        wnorms = {}
        for name, wd, zs in rules:
            w = np.array([wd[c] for c in obe_cols], dtype=float)
            w = w / w.sum()
            wnorms[name] = w
            p = []
            for x in labels:
                vals = [float(sd[x][c]) / (des_sd_160[c] if zs else 1.0) for c in obe_cols]
                p.append(float(np.dot(w, vals)))
            preds[name] = np.array(p)

        base_da = float(sw_acc(t_vec, preds["equal_51"], full))
        base_b = [float(sw_acc(t_vec, preds["equal_51"], b)) for b in boots]
        out = {}
        for name, _, _ in rules:
            da = float(sw_acc(t_vec, preds[name], full))
            diffs = [float(sw_acc(t_vec, preds[name], b)) - b0 for b, b0 in zip(boots, base_b)]
            out[name] = {
                "da": da,
                "diff_vs_equal_51": da - base_da,
                "ci95_diff": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
                "max_task_weight": float(np.max(wnorms[name])),
                "top5_weight_sum": float(np.sum(np.sort(wnorms[name])[-5:])),
            }
        return out

    sw_weighting = {
        "160m_to_200m6b": eval_weighting_target(ld),
        "160m_to_qwen360m": eval_weighting_target(qd),
    }

    # Concrete worst failures of SciQ vs OBE Easy aggregate (160M -> 200M/6B)
    t_large = np.array([float(ld[x]["bpb__obe_easy"]) for x in labels])
    xs_agg = np.array([float(sd[x]["bpb__obe_easy"]) for x in labels])
    xs_sciq = np.array([float(sd[x]["bpb__sciq"]) for x in labels])
    xl_sciq = np.array([float(ld[x]["bpb__sciq"]) for x in labels])
    bad = []
    for k in range(len(i_idx)):
        a, b = i_idx[k], j_idx[k]
        g_t = t_large[a] - t_large[b]
        g_agg = xs_agg[a] - xs_agg[b]
        g_sciq = xs_sciq[a] - xs_sciq[b]
        if np.sign(g_sciq) != np.sign(g_t) and np.sign(g_agg) == np.sign(g_t):
            bad.append((abs(g_t), labels[a], labels[b], float(g_t), float(g_agg), float(g_sciq), float(xl_sciq[a] - xl_sciq[b])))
    bad.sort(reverse=True)
    top_bad = [
        {"pair": [a, b], "200m_obe_gap": gt, "160m_obe_gap": ga, "160m_sciq_gap": gs, "200m_sciq_gap": gls}
        for _, a, b, gt, ga, gs, gls in bad[:10]
    ]

    return {
        "seed_semantics": seed_semantics,
        "repeat_variance_decomposition": rep_decomp,
        "noise_vs_transfer": decomp,
        "weighting_with_ci": sw_weighting,
        "top_10_sciq_failure_pairs": top_bad,
    }


def main():
    res = {
        "datadecide": datadecide_error_analysis(),
        "marin_swarms": swarm_error_analysis(),
    }
    (HERE / "results" / "error_analysis.json").write_text(json.dumps(res, indent=1))
    print("=== DataDecide weighting (300M k=1 -> 1B, with 95% CI vs equal) ===")
    for k, v in res["datadecide"]["weighting_300m_k1"].items():
        print(f"  {k:20s} da={v['da']:.3f} diff={v['diff_vs_equal_same_kind']:+.3f} CI=[{v['ci95_diff'][0]:+.3f},{v['ci95_diff'][1]:+.3f}] max_w={v['max_task_weight']:.2f}")
    print("=== Marin Swarm noise vs transfer (exact U-stat + empirical MC) ===")
    for k, v in res["marin_swarms"]["noise_vs_transfer"].items():
        mc = v["empirical_mc_noise_floor"]
        print(
            f"  {k:24s} obs_err={v['observed_error']:.3f} mc_noise={mc['combined_noise_only_err_on_empirical_xl']:.3f} "
            f"excess_transfer={mc['implied_excess_transfer_err']:+.3f} r_obs={v['pearson_r_obs']:.3f} r_true={v['pearson_r_deattenuated_true']:.3f} "
            f"clear_tgt_err={v['clear_target_only']['error']:.3f}"
        )
    print("=== Marin Swarm weighting (with 95% CI vs equal_51) ===")
    for tgt, tab in res["marin_swarms"]["weighting_with_ci"].items():
        print(f" Target: {tgt}")
        for k, v in tab.items():
            print(f"  {k:24s} da={v['da']:.3f} diff={v['diff_vs_equal_51']:+.3f} CI=[{v['ci95_diff'][0]:+.3f},{v['ci95_diff'][1]:+.3f}] top5_w={v['top5_weight_sum']:.2f}")


if __name__ == "__main__":
    main()
