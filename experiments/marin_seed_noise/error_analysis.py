import csv
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

from select_evals import EXCLUDED, TASKS as DD_TASKS, accuracy as dd_acc, decide as dd_decide, runs as dd_runs, table as dd_table
from swarm_select import MD, OBE, SMALL, LARGE, QWEN, UNC, accuracy as sw_acc, load as sw_load, score as sw_score, swarm

HERE = Path(__file__).resolve().parent


def datadecide_error_analysis():
    r = dd_runs()
    recipes = sorted({k[0] for k in r})
    tr = dd_table(r, "1B", "macro/acc")
    truth = {rec: float(np.mean([y for _, y, _ in v])) for rec, v in tr.items()}
    truth_vec = np.array([truth[rec] for rec in recipes])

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
        mat = np.array(centered)  # (10, 3*24)
        dof = 2 * len(recipes)
        cov = (mat @ mat.T) / dof
        macro_var = cov.sum() / (len(DD_TASKS) ** 2)
        by_task = {}
        for i, task in enumerate(DD_TASKS):
            by_task[task] = {
                "seed_sd": float(math.sqrt(cov[i, i])),
                "cov_share_of_macro_var": float(cov[i].sum() / cov.sum()),
                "diag_share_of_diag_sum": float(cov[i, i] / np.trace(cov)),
            }
        var_decomp[size] = {
            "macro_seed_sd": float(math.sqrt(macro_var)),
            "by_task": dict(sorted(by_task.items(), key=lambda kv: -kv[1]["cov_share_of_macro_var"])),
        }

    # Out-of-sample task weighting fit on 150M, evaluated at 300M (1 seed) against 1B macro accuracy
    # Compare: equal-weight acc, equal-weight lpc, inv-var acc, inv-var lpc, drop-top-2-noisiest acc, SNR-weighted acc
    s2_150_acc = {}
    s2_150_lpc = {}
    snr_150_acc = {}
    for task in DD_TASKS:
        ta = dd_table(r, "150M", f"{task}/acc")
        tl = dd_table(r, "150M", f"{task}/lpc")
        va = float(np.mean([np.var([y for _, y, _ in ta[rec]], ddof=1) for rec in recipes]))
        vl = float(np.mean([np.var([y for _, y, _ in tl[rec]], ddof=1) for rec in recipes]))
        ma = float(np.std([np.mean([y for _, y, _ in ta[rec]]) for rec in recipes], ddof=1))
        s2_150_acc[task] = va
        s2_150_lpc[task] = vl
        snr_150_acc[task] = ma / math.sqrt(va)

    def eval_weighted_300m(kind, weights):
        w = np.array([weights[t] for t in DD_TASKS], dtype=float)
        w = w / w.sum()
        accs = []
        for seed_idx in range(3):
            pick = {}
            for rec in recipes:
                vals = [dd_table(r, "300M", f"{t}/{kind}")[rec][seed_idx][1] for t in DD_TASKS]
                pick[rec] = float(np.dot(w, vals))
            accs.append(float(dd_acc(recipes, truth, pick)))
        return float(np.mean(accs))

    noisiest_2 = [t for t, _ in sorted(s2_150_acc.items(), key=lambda kv: -kv[1])[:2]]
    weighting = {
        "equal_acc": eval_weighted_300m("acc", {t: 1.0 for t in DD_TASKS}),
        "equal_lpc": eval_weighted_300m("lpc", {t: 1.0 for t in DD_TASKS}),
        "inv_var_acc": eval_weighted_300m("acc", {t: 1.0 / s2_150_acc[t] for t in DD_TASKS}),
        "inv_sd_acc": eval_weighted_300m("acc", {t: 1.0 / math.sqrt(s2_150_acc[t]) for t in DD_TASKS}),
        "inv_var_lpc": eval_weighted_300m("lpc", {t: 1.0 / s2_150_lpc[t] for t in DD_TASKS}),
        "drop_top2_noisy_acc": eval_weighted_300m("acc", {t: (0.0 if t in noisiest_2 else 1.0) for t in DD_TASKS}),
        "snr_weighted_acc": eval_weighted_300m("acc", snr_150_acc),
        "noisiest_2_tasks_150m": noisiest_2,
    }

    # Concrete failure pairs where HellaSwag log-prob (SNR pick) fails strongly while 10-task avg succeeds
    t_hs = dd_table(r, "300M", "hellaswag/lpc")
    t_mac = dd_table(r, "300M", "macro/acc")
    t_hs1b = dd_table(r, "1B", "hellaswag/lpc")
    failures = []
    for a, b in combinations(recipes, 2):
        gap_1b = truth[a] - truth[b]
        mac_300 = float(np.mean([y for _, y, _ in t_mac[a]]) - np.mean([y for _, y, _ in t_mac[b]]))
        hs_300 = float(np.mean([y for _, y, _ in t_hs[a]]) - np.mean([y for _, y, _ in t_hs[b]]))
        hs_1b = float(np.mean([y for _, y, _ in t_hs1b[a]]) - np.mean([y for _, y, _ in t_hs1b[b]]))
        if np.sign(hs_300) != np.sign(gap_1b) and np.sign(mac_300) == np.sign(gap_1b):
            failures.append({
                "pair": [a, b],
                "1b_macro_gap": gap_1b,
                "300m_macro_gap": mac_300,
                "300m_hellaswag_lpc_gap": hs_300,
                "1b_hellaswag_lpc_gap": hs_1b,
                "hellaswag_consistent_across_scale": bool(np.sign(hs_300) == np.sign(hs_1b)),
            })
    failures.sort(key=lambda x: -abs(x["1b_macro_gap"]))

    return {
        "variance_decomposition": var_decomp,
        "weighting_300m_k1": weighting,
        "snr_pick_failures_count": len(failures),
        "snr_pick_failures_hellaswag_self_consistent": sum(f["hellaswag_consistent_across_scale"] for f in failures),
        "top_10_failure_pairs": failures[:10],
    }


def swarm_error_analysis():
    sd, s, sr = swarm(SMALL)
    ld, l, lr = swarm(LARGE)
    qd, q, qr = swarm(QWEN)
    labels = sorted(sd)
    full = np.arange(len(labels))
    i_idx, j_idx = np.triu_indices(len(labels), 1)

    obe_cols = [f"bpb__{t}" for t in OBE]
    unc_cols = [f"bpb__{t}" for t in UNC]

    # 1. Per-task variance decomposition of OBE Easy mean BPB on 10 repeats at each swarm
    rep_decomp = {}
    for name, (_, _, reps) in [("160m", (sd, s, sr)), ("200m_6b", (ld, l, lr)), ("qwen3_360m", (qd, q, qr))]:
        mat = np.array([[float(r[c]) for r in reps] for c in obe_cols])  # (51, 10)
        cov = np.cov(mat, ddof=1)
        macro_var = cov.sum() / (len(obe_cols) ** 2)
        by_task = {}
        for k, col in enumerate(obe_cols):
            by_task[col.replace("bpb__", "")] = {
                "repeat_sd": float(math.sqrt(cov[k, k])),
                "cov_share_of_macro_var": float(cov[k].sum() / cov.sum()),
                "diag_share_of_diag_sum": float(cov[k, k] / np.trace(cov)),
            }
        rep_decomp[name] = {
            "macro_repeat_sd": float(math.sqrt(macro_var)),
            "top_10_variance_contributors": dict(sorted(by_task.items(), key=lambda kv: -kv[1]["cov_share_of_macro_var"])[:10]),
            "bottom_5_variance_contributors": dict(sorted(by_task.items(), key=lambda kv: kv[1]["cov_share_of_macro_var"])[:5]),
        }

    # 2. Noise vs transfer decomposition (Package 4): 160M/1.2B -> 200M/6B on OBE Easy BPB
    # Observed error rate = 1 - DA(small, large).
    # For each pair (a,b), let ds = x_small[a]-x_small[b], dl = x_large[a]-x_large[b].
    # Noise at small rung (1 run each) has diff SD = sqrt(2) * sig_s.
    # Noise at large rung (1 run each) has diff SD = sqrt(2) * sig_l.
    # Under an additive Gaussian model for pure noise with NO rank shift between rungs:
    #   expected agreement between two independent noisy measurements of true signal delta
    #   is E[ Phi(|delta|/(sqrt(2)*sig_s)) * Phi(|delta|/(sqrt(2)*sig_l)) + (1-Phi_s)*(1-Phi_l) ].
    # We approximate |delta| using the observed large-rung gap (and separately small-rung gap),
    # and also report exact clear-pair error (pairs > 3*sqrt(2)*sig at BOTH rungs, where noise flips < 0.3%).
    def decompose_pair(name, s_d, s_r, l_d, l_r, col, single_col):
        xs = np.array([float(s_d[x][col]) for x in labels])
        xl = np.array([float(l_d[x][col]) for x in labels])
        sig_s = float(np.std([float(r[col]) for r in s_r], ddof=1))
        sig_l = float(np.std([float(r[col]) for r in l_r], ddof=1))

        ds = xs[i_idx] - xs[j_idx]
        dl = xl[i_idx] - xl[j_idx]
        obs_err = float(np.mean(np.sign(ds) != np.sign(dl)))

        # Approximate noise-only error floor using plug-in observed gaps + debiased variance estimate:
        # Var(ds) = Var(true_s) + 2*sig_s^2, Var(dl) = Var(true_l) + 2*sig_l^2, Cov(ds, dl) = Cov(true_s, true_l)
        var_ds = float(np.var(ds))
        var_dl = float(np.var(dl))
        cov_dsl = float(np.mean(ds * dl))
        var_ts = max(var_ds - 2 * sig_s ** 2, 1e-12)
        var_tl = max(var_dl - 2 * sig_l ** 2, 1e-12)
        # De-attenuated correlation between true small and true large rankings (Spearman attenuation correction)
        r_obs = float(cov_dsl / math.sqrt(var_ds * var_dl))
        r_true = float(min(1.0, max(-1.0, cov_dsl / math.sqrt(var_ts * var_tl))))
        # Under bivariate normal, error rate = arccos(r) / pi
        err_obs_norm = math.acos(max(-1.0, min(1.0, r_obs))) / math.pi
        err_pure_transfer = math.acos(max(-1.0, min(1.0, r_true))) / math.pi
        # Noise-only error if r_true = 1:
        r_only_small_noise = math.sqrt(var_ts / var_ds)
        r_only_large_noise = math.sqrt(var_tl / var_dl)
        r_both_noise = r_only_small_noise * r_only_large_noise
        err_small_noise_only = math.acos(r_only_small_noise) / math.pi
        err_large_noise_only = math.acos(r_only_large_noise) / math.pi
        err_both_noise_only = math.acos(r_both_noise) / math.pi

        # Direct non-parametric check on mutually clear pairs (>3 sqrt(2) sigma at BOTH rungs)
        clear_both = (np.abs(ds) > 3 * math.sqrt(2) * sig_s) & (np.abs(dl) > 3 * math.sqrt(2) * sig_l)
        err_clear_both = float(np.mean(np.sign(ds[clear_both]) != np.sign(dl[clear_both]))) if clear_both.any() else None

        # Same-rung breadth error for single_col against aggregate col
        x_single_s = np.array([float(s_d[x][single_col]) for x in labels])
        x_single_l = np.array([float(l_d[x][single_col]) for x in labels])
        same_rung_agree_s = float(np.mean(np.sign(x_single_s[i_idx] - x_single_s[j_idx]) == np.sign(ds)))
        same_rung_agree_l = float(np.mean(np.sign(x_single_l[i_idx] - x_single_l[j_idx]) == np.sign(dl)))
        single_self_transfer = float(np.mean(np.sign(x_single_s[i_idx] - x_single_s[j_idx]) == np.sign(x_single_l[i_idx] - x_single_l[j_idx])))
        single_vs_target = float(np.mean(np.sign(x_single_s[i_idx] - x_single_s[j_idx]) == np.sign(dl)))

        return {
            "observed_error": obs_err,
            "observed_da": 1.0 - obs_err,
            "sig_small": sig_s,
            "sig_large": sig_l,
            "design_sd_small": float(np.std(xs, ddof=1)),
            "design_sd_large": float(np.std(xl, ddof=1)),
            "pearson_r_obs": r_obs,
            "pearson_r_deattenuated_true": r_true,
            "gaussian_model": {
                "obs_err_approx": err_obs_norm,
                "small_noise_only_err": err_small_noise_only,
                "large_noise_only_err": err_large_noise_only,
                "combined_noise_only_err": err_both_noise_only,
                "pure_rung_transfer_err": err_pure_transfer,
            },
            "mutually_clear_pairs": int(clear_both.sum()),
            "mutually_clear_error": err_clear_both,
            "single_task_check": {
                "task": single_col,
                "da_vs_large_agg": single_vs_target,
                "same_rung_agree_small": same_rung_agree_s,
                "same_rung_agree_large": same_rung_agree_l,
                "self_transfer_small_to_large": single_self_transfer,
            },
        }

    decomp = {
        "obe_160m_to_200m6b": decompose_pair("obe_160_200", sd, sr, ld, lr, "bpb__obe_easy", "bpb__sciq"),
        "unc_160m_to_200m6b": decompose_pair("unc_160_200", sd, sr, ld, lr, "bpb__uncheatable", "bpb__uncheatable/bbc_news"),
        "obe_160m_to_qwen360m": decompose_pair("obe_160_qwen", sd, sr, qd, qr, "bpb__obe_easy", "bpb__sciq"),
        "obe_qwen360m_to_200m6b": decompose_pair("obe_qwen_200", qd, qr, ld, lr, "bpb__obe_easy", "bpb__sciq"),
    }

    # 3. Out-of-sample task weighting on OBE Easy (fit weights from 160M repeats/designs, score on 200M/6B OBE Easy)
    t_large = np.array([float(ld[x]["bpb__obe_easy"]) for x in labels])
    rep_sd_160 = {c: float(np.std([float(r[c]) for r in sr], ddof=1)) for c in obe_cols}
    des_sd_160 = {c: float(np.std([float(r[c]) for r in sd.values()], ddof=1)) for c in obe_cols}
    snr_160 = {c: des_sd_160[c] / rep_sd_160[c] for c in obe_cols}

    def eval_sw_weights(w_dict):
        w = np.array([w_dict[c] for c in obe_cols], dtype=float)
        w = w / w.sum()
        p = np.array([float(np.dot(w, [float(sd[x][c]) for c in obe_cols])) for x in labels])
        return float(sw_acc(t_large, p, full))

    noisiest_5 = [c for c, _ in sorted(rep_sd_160.items(), key=lambda kv: -kv[1])[:5]]
    noisiest_10 = [c for c, _ in sorted(rep_sd_160.items(), key=lambda kv: -kv[1])[:10]]
    sw_weighting = {
        "equal_51": eval_sw_weights({c: 1.0 for c in obe_cols}),
        "inv_var_160m": eval_sw_weights({c: 1.0 / (rep_sd_160[c] ** 2) for c in obe_cols}),
        "inv_sd_160m": eval_sw_weights({c: 1.0 / rep_sd_160[c] for c in obe_cols}),
        "snr_weighted_160m": eval_sw_weights(snr_160),
        "drop_top5_noisiest_sd": eval_sw_weights({c: (0.0 if c in noisiest_5 else 1.0) for c in obe_cols}),
        "drop_top10_noisiest_sd": eval_sw_weights({c: (0.0 if c in noisiest_10 else 1.0) for c in obe_cols}),
        "snr_ge_2_160m": eval_sw_weights({c: (1.0 if snr_160[c] >= 2 else 0.0) for c in obe_cols}),
        "snr_ge_5_160m": eval_sw_weights({c: (1.0 if snr_160[c] >= 5 else 0.0) for c in obe_cols}),
        "snr_ge_8_160m": eval_sw_weights({c: (1.0 if snr_160[c] >= 8 else 0.0) for c in obe_cols}),
        "noisiest_5_tasks": [c.replace("bpb__", "") for c in noisiest_5],
    }

    # 4. Concrete worst failures of SciQ vs OBE Easy aggregate (160M -> 200M/6B)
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
        "repeat_variance_decomposition": rep_decomp,
        "noise_vs_transfer": decomp,
        "weighting_160m_to_200m6b": sw_weighting,
        "top_10_sciq_failure_pairs": top_bad,
    }


def main():
    res = {
        "datadecide": datadecide_error_analysis(),
        "marin_swarms": swarm_error_analysis(),
    }
    out = HERE / "results" / "error_analysis.json"
    out.write_text(json.dumps(res, indent=1))
    print("=== DataDecide weighting (300M k=1 -> 1B) ===")
    print(json.dumps(res["datadecide"]["weighting_300m_k1"], indent=1))
    print("=== DataDecide 300M macro variance top 5 ===")
    print(json.dumps(list(res["datadecide"]["variance_decomposition"]["300M"]["by_task"].items())[:5], indent=1))
    print("=== Marin Swarm noise vs transfer ===")
    print(json.dumps(res["marin_swarms"]["noise_vs_transfer"], indent=1))
    print("=== Marin Swarm weighting (160M -> 200M/6B) ===")
    print(json.dumps(res["marin_swarms"]["weighting_160m_to_200m6b"], indent=1))


if __name__ == "__main__":
    main()
