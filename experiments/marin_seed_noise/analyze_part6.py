import gzip
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "marin_mixture_research" / "data" / "marin-seed-noise-evals"
OUT = HERE / "results" / "part6_paloma_and_sft.json"
WB_REF = json.loads((HERE / "pod" / "paloma_wandb_ref.json").read_text())


def doc_ratio_se(docs_a, docs_b=None):
    # docs_a: list of [doc_id, n_tok, n_bytes, sum_nll]
    toks = np.array([r[1] for r in docs_a], dtype=np.float64)
    nlls = np.array([r[3] for r in docs_a], dtype=np.float64)
    w = toks / toks.sum()
    n_eff = float((toks.sum() ** 2) / (toks ** 2).sum())
    if docs_b is None:
        mu = float(nlls.sum() / toks.sum())
        y = nlls / toks
        n = len(toks)
        var = float((n / max(1, n - 1)) * np.sum((w ** 2) * ((y - mu) ** 2))) if n > 1 else 0.0
        return mu, math.sqrt(max(0.0, var)), n_eff
    nlls_b = np.array([r[3] for r in docs_b], dtype=np.float64)
    d_mu = float((nlls.sum() - nlls_b.sum()) / toks.sum())
    dy = (nlls - nlls_b) / toks
    n = len(toks)
    var = float((n / max(1, n - 1)) * np.sum((w ** 2) * ((dy - d_mu) ** 2))) if n > 1 else 0.0
    return d_mu, math.sqrt(max(0.0, var)), n_eff


def window_anova_with_autocorr(mat):
    # mat: (S, W) per-window loss (nats/tok)
    S, W = mat.shape
    grand = mat.mean()
    sm = mat.mean(axis=1, keepdims=True)
    wm = mat.mean(axis=0, keepdims=True)
    ms_s = W * float(((sm - grand) ** 2).sum()) / (S - 1)
    ms_w = S * float(((wm - grand) ** 2).sum()) / (W - 1)
    ms_int = float(((mat - sm - wm + grand) ** 2).sum()) / ((S - 1) * (W - 1))
    # Lag-1 autocorrelation of residuals along window order for effective W correction
    res = mat - sm - wm + grand
    r1_list = []
    for s in range(S):
        if W > 3 and res[s, :-1].std() > 0 and res[s, 1:].std() > 0:
            r1_list.append(float(np.corrcoef(res[s, :-1], res[s, 1:])[0, 1]))
    rho1 = float(np.mean(r1_list)) if r1_list else 0.0
    rho1_clip = max(-0.5, min(0.9, rho1))
    w_eff = W * (1.0 - rho1_clip) / (1.0 + rho1_clip)
    v_seed_raw = (ms_s - ms_int) / W
    v_seed = max(0.0, v_seed_raw)
    tot_mean_var = ms_s / W
    share = v_seed / tot_mean_var if tot_mean_var > 0 else 0.0
    return {
        "S": S, "W": W, "rho1": rho1, "W_eff": w_eff,
        "sd_seed_total": math.sqrt(max(0.0, tot_mean_var)),
        "sd_seed_global": math.sqrt(v_seed),
        "seed_share": share,
        "ms_seed": ms_s, "ms_inter": ms_int,
    }


def analyze_part6a():
    root = DATA / "part6a_paloma16"
    # 1) Fidelity check vs W&B on delphi-3e18, 1e21, 1e22
    fidelity = {}
    for slug in ("3e18", "1e21", "1e22"):
        fidelity[slug] = {}
        for sk, lbl in (("0", "default"), ("42", "seed42"), ("62746", "seed62746")):
            fp = root / f"delphi-{slug}-{lbl}.json.gz"
            if not fp.exists() or sk not in WB_REF.get(slug, {}):
                continue
            d = json.load(gzip.open(fp))
            ref = WB_REF[slug][sk]
            diffs = {}
            for sub, obj in d["subsets"].items():
                rk = "4chan" if sub == "4chan_meta_sep" else sub
                if rk in ref:
                    diffs[sub] = round(obj["loss"] - ref[rk], 5)
            fidelity[slug][lbl] = {
                "p16_got": round(d["paloma_16_macro_loss"], 5),
                "p16_wb": round(float(np.mean(list(ref.values()))), 5),
                "max_abs_diff": round(max(abs(v) for v in diffs.values()), 5),
                "ptb_diff": diffs.get("ptb"),
                "wikitext_103_diff": diffs.get("wikitext_103"),
            }
        # Compare seed42 - seed62746 subset diff correlation vs W&B
        if "42" in WB_REF.get(slug, {}) and "62746" in WB_REF.get(slug, {}):
            d42 = json.load(gzip.open(root / f"delphi-{slug}-seed42.json.gz"))
            d62 = json.load(gzip.open(root / f"delphi-{slug}-seed62746.json.gz"))
            g_diffs, w_diffs = [], []
            for sub in sorted(d42["subsets"]):
                rk = "4chan" if sub == "4chan_meta_sep" else sub
                g_diffs.append(d42["subsets"][sub]["loss"] - d62["subsets"][sub]["loss"])
                w_diffs.append(WB_REF[slug]["42"][rk] - WB_REF[slug]["62746"][rk])
            fidelity[slug]["seed42_minus_62746_corr_vs_wb"] = float(np.corrcoef(g_diffs, w_diffs)[0, 1])

    # 2) Calvin 30 repeats (3 swarms x 10 seeds = 9 df each)
    swarms = {}
    for sw in ("llama_160m_1p2b", "llama_200m_6b", "qwen3_360m_1p6b"):
        reps = [json.load(gzip.open(root / f"calvin-{sw}-rep{i:02d}.json.gz")) for i in range(10)]
        subs = sorted(reps[0]["subsets"].keys())
        p16_vals = [r["paloma_16_macro_loss"] for r in reps]
        p14_vals = [r["paloma_14_macro_loss"] for r in reps]

        # Subset covariance decomposition (Euler share of Paloma-16 macro variance)
        mat16 = np.array([[r["subsets"][s]["loss"] for r in reps] for s in subs])  # (16, 10)
        cov16 = np.cov(mat16, ddof=1)
        tot_var = float(cov16.sum())
        euler = {s: float(cov16[i].sum() / tot_var) for i, s in enumerate(subs)}

        # Per-subset window ANOVA + token-class artifact vs natural split + doc ratio SE
        per_sub = {}
        for s in subs:
            w_mat = np.array([[w[1] / w[0] for w in r["subsets"][s]["windows_1024"]] for r in reps])
            an = window_anova_with_autocorr(w_mat)
            art_l = [r["subsets"][s]["artifact_loss"] for r in reps]
            nat_l = [r["subsets"][s]["natural_loss"] for r in reps]
            art_tok = reps[0]["subsets"][s]["artifact_tokens"]
            nat_tok = reps[0]["subsets"][s]["natural_tokens"]
            art_share_tok = art_tok / (art_tok + nat_tok)
            # Variance decomposition of total subset loss L = f_art * L_art + f_nat * L_nat
            var_art = (art_share_tok ** 2) * float(np.var(art_l, ddof=1))
            var_nat = ((1 - art_share_tok) ** 2) * float(np.var(nat_l, ddof=1))
            cov_an = 2 * art_share_tok * (1 - art_share_tok) * float(np.cov(art_l, nat_l, ddof=1)[0, 1])
            tot_v_s = float(np.var([r["subsets"][s]["loss"] for r in reps], ddof=1))
            # Document ratio SE and paired vs unpaired FPR across 45 pairs
            _, se_doc0, n_eff = doc_ratio_se(reps[0]["subsets"][s]["docs"])
            unp_w = pair_w = band_005 = 0
            for a, b in combinations(range(10), 2):
                d_val = abs(reps[a]["subsets"][s]["loss"] - reps[b]["subsets"][s]["loss"])
                band_005 += int(d_val >= 0.005)
                # Window-level unpaired & paired SE (with W_eff lag-1 correction)
                wa, wb = w_mat[a], w_mat[b]
                se_u = math.hypot(float(wa.std(ddof=1)), float(wb.std(ddof=1))) / math.sqrt(an["W_eff"])
                se_p = float((wa - wb).std(ddof=1)) / math.sqrt(an["W_eff"])
                unp_w += int(se_u > 0 and d_val > 1.96 * se_u)
                pair_w += int(se_p > 0 and d_val > 1.96 * se_p)
            per_sub[s] = {
                "mean_loss": float(np.mean([r["subsets"][s]["loss"] for r in reps])),
                "sd_loss": math.sqrt(tot_v_s),
                "euler_share_p16_var": euler[s],
                "n_docs": reps[0]["subsets"][s]["n_docs"],
                "n_eff_docs": n_eff,
                "doc_ratio_se": se_doc0,
                "window_seed_share": an["seed_share"],
                "window_rho1": an["rho1"],
                "art_token_frac": art_share_tok,
                "art_sd": float(np.std(art_l, ddof=1)),
                "nat_sd": float(np.std(nat_l, ddof=1)),
                "art_var_contrib": var_art / tot_v_s if tot_v_s > 0 else 0.0,
                "nat_var_contrib": var_nat / tot_v_s if tot_v_s > 0 else 0.0,
                "cov_an_contrib": cov_an / tot_v_s if tot_v_s > 0 else 0.0,
                "win_unpaired_fpr": unp_w / 45.0,
                "win_paired_fpr": pair_w / 45.0,
                "band_005_rate": band_005 / 45.0,
            }

        # Aggregate Paloma-16 macro unpaired vs paired SE FPR across 45 pairs (using 1024-window macro SE with W_eff)
        mac_unp = mac_pair = mac_band005 = 0
        for a, b in combinations(range(10), 2):
            d_mac = abs(p16_vals[a] - p16_vals[b])
            mac_band005 += int(d_mac >= 0.005)
            v_u = v_p = 0.0
            for s in subs:
                wa = np.array([w[1] / w[0] for w in reps[a]["subsets"][s]["windows_1024"]])
                wb = np.array([w[1] / w[0] for w in reps[b]["subsets"][s]["windows_1024"]])
                w_eff_s = per_sub[s]["window_rho1"]
                we = len(wa) * (1.0 - max(-0.5, min(0.9, w_eff_s))) / (1.0 + max(-0.5, min(0.9, w_eff_s)))
                v_u += (float(wa.var(ddof=1)) + float(wb.var(ddof=1))) / we
                v_p += float((wa - wb).var(ddof=1)) / we
            se_u = math.sqrt(v_u) / len(subs)
            se_p = math.sqrt(v_p) / len(subs)
            mac_unp += int(d_mac > 1.96 * se_u)
            mac_pair += int(d_mac > 1.96 * se_p)

        # Aggregate Paloma-14-clean (excluding twitterAAE_HELM_fixed & gab where --no-reset-doc-attn causes cross-tweet bleed)
        clean_subs = [s for s in subs if s not in ("twitterAAE_HELM_fixed", "gab")]
        clean_vals = [float(np.mean([r["subsets"][s]["loss"] for s in clean_subs])) for r in reps]
        clean_no_ptb_wt = [s for s in clean_subs if s not in ("ptb", "wikitext_103")]
        clean12_vals = [float(np.mean([r["subsets"][s]["loss"] for s in clean_no_ptb_wt])) for r in reps]
        mat_c = np.array([[r["subsets"][s]["loss"] for r in reps] for s in clean_subs])
        cov_c = np.cov(mat_c, ddof=1)
        euler_c = {s: float(cov_c[i].sum() / cov_c.sum()) for i, s in enumerate(clean_subs)}
        c_unp = c_pair = c_bar = 0
        for a, b in combinations(range(10), 2):
            dm = abs(clean_vals[a] - clean_vals[b])
            c_bar += int(dm >= 0.005)
            vu = vp = 0.0
            for s in clean_subs:
                wa = np.array([w[1] / w[0] for w in reps[a]["subsets"][s]["windows_1024"]])
                wb = np.array([w[1] / w[0] for w in reps[b]["subsets"][s]["windows_1024"]])
                r1 = per_sub[s]["window_rho1"]
                we = len(wa) * (1.0 - max(-0.5, min(0.9, r1))) / (1.0 + max(-0.5, min(0.9, r1)))
                vu += (float(wa.var(ddof=1)) + float(wb.var(ddof=1))) / we
                vp += float((wa - wb).var(ddof=1)) / we
            c_unp += int(dm > 1.96 * math.sqrt(vu) / len(clean_subs))
            c_pair += int(dm > 1.96 * math.sqrt(vp) / len(clean_subs))

        swarms[sw] = {
            "note_cross_doc_bleed": "Scored with --no-reset-doc-attn; twitterAAE_HELM_fixed (+1.23 vs W&B) and gab (+0.33) exhibit short-post cross-document attention bleed, whereas long-document subsets (ptb +0.0007, m2d2_s2orc +0.0002, m2d2_wikipedia +0.0003, wikitext_103 -0.0098) match W&B tightly. Clean 14-subset stats exclude twitterAAE and gab.",
            "clean14_excl_twitter_gab": {
                "mean": float(np.mean(clean_vals)),
                "sd": float(np.std(clean_vals, ddof=1)),
                "clean12_no_ptb_wt103_sd": float(np.std(clean12_vals, ddof=1)),
                "sd_cut_drop_ptb_wt103_pct": 100.0 * (1.0 - float(np.std(clean12_vals, ddof=1)) / float(np.std(clean_vals, ddof=1))),
                "ptb_plus_wt103_euler_share": euler_c["ptb"] + euler_c["wikitext_103"],
                "win_unpaired_fpr": c_unp / 45.0,
                "win_paired_fpr": c_pair / 45.0,
                "belay_bar005_rate": c_bar / 45.0,
            },
            "p16_mean": float(np.mean(p16_vals)),
            "p16_sd": float(np.std(p16_vals, ddof=1)),
            "p14_mean": float(np.mean(p14_vals)),
            "p14_sd": float(np.std(p14_vals, ddof=1)),
            "sd_cut_drop_ptb_wt103_pct": 100.0 * (1.0 - float(np.std(p14_vals, ddof=1)) / float(np.std(p16_vals, ddof=1))),
            "ptb_plus_wt103_euler_share": euler["ptb"] + euler["wikitext_103"],
            "median_window_seed_share": float(np.median([v["window_seed_share"] for v in per_sub.values()])),
            "macro_win_unpaired_fpr": mac_unp / 45.0,
            "macro_win_paired_fpr": mac_pair / 45.0,
            "macro_belay_bar005_rate": mac_band005 / 45.0,
            "top5_euler": dict(sorted(euler.items(), key=lambda kv: -kv[1])[:5]),
            "ptb": per_sub["ptb"],
            "wikitext_103": per_sub["wikitext_103"],
            "per_subset": per_sub,
        }

    # 3) Delphi 5 rungs (3e18, 5e19, 6e20, 1e21, 1e22) artifact vs natural split on ptb & wikitext_103
    delphi_rungs = {}
    for slug in ("3e18", "5e19", "6e20", "1e21", "1e22"):
        r42 = json.load(gzip.open(root / f"delphi-{slug}-seed42.json.gz"))
        r62 = json.load(gzip.open(root / f"delphi-{slug}-seed62746.json.gz"))
        r0 = json.load(gzip.open(root / f"delphi-{slug}-default.json.gz"))
        ptb_art_d = abs(r42["subsets"]["ptb"]["artifact_loss"] - r62["subsets"]["ptb"]["artifact_loss"])
        ptb_nat_d = abs(r42["subsets"]["ptb"]["natural_loss"] - r62["subsets"]["ptb"]["natural_loss"])
        wt_art_d = abs(r42["subsets"]["wikitext_103"]["artifact_loss"] - r62["subsets"]["wikitext_103"]["artifact_loss"])
        wt_nat_d = abs(r42["subsets"]["wikitext_103"]["natural_loss"] - r62["subsets"]["wikitext_103"]["natural_loss"])
        delphi_rungs[slug] = {
            "p16_42_62_diff": r42["paloma_16_macro_loss"] - r62["paloma_16_macro_loss"],
            "p14_42_62_diff": r42["paloma_14_macro_loss"] - r62["paloma_14_macro_loss"],
            "ptb_42_62_abs_diff": abs(r42["subsets"]["ptb"]["loss"] - r62["subsets"]["ptb"]["loss"]),
            "ptb_art_abs_diff": ptb_art_d, "ptb_nat_abs_diff": ptb_nat_d,
            "wt103_42_62_abs_diff": abs(r42["subsets"]["wikitext_103"]["loss"] - r62["subsets"]["wikitext_103"]["loss"]),
            "wt103_art_abs_diff": wt_art_d, "wt103_nat_abs_diff": wt_nat_d,
        }

    return {"fidelity_vs_wandb": fidelity, "calvin_10seed_paloma16": swarms, "delphi_5rung_same_code": delphi_rungs}


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - float(math.comb(n - c, k) / math.comb(n, k))


def analyze_part6b():
    root = DATA / "part6b_sft_gen"
    files = sorted(root.glob("qwen25_1p5b_sft_seed*.json.gz"))
    seeds_data = [json.load(gzip.open(f)) for f in files]
    S = len(seeds_data)
    out = {"n_seeds": S, "benchmarks": {}}

    for bname in ("gsm8k", "math500"):
        ga = np.array([[it["ga"] for it in sd["items"] if it["bench"] == bname] for sd in seeds_data], dtype=np.float64)
        gb = np.array([[it["gb"] for it in sd["items"] if it["bench"] == bname] for sd in seeds_data], dtype=np.float64)
        roll = np.array([[[int(c) for c in it["roll"]] for it in sd["items"] if it["bench"] == bname] for sd in seeds_data], dtype=np.float64)
        # Shapes: ga/gb (S, N), roll (S, N, K)
        S_, N, K = roll.shape

        # 3-way crossed ANOVA on roll (seed x item x rollout)
        grand = roll.mean()
        sm = roll.mean(axis=(1, 2), keepdims=True)
        im = roll.mean(axis=(0, 2), keepdims=True)
        sim = roll.mean(axis=2, keepdims=True)
        ms_s = N * K * float(((sm - grand) ** 2).sum()) / (S_ - 1)
        ms_i = S_ * K * float(((im - grand) ** 2).sum()) / (N - 1)
        ms_si = K * float(((sim - sm - im + grand) ** 2).sum()) / ((S_ - 1) * (N - 1))
        ms_k = float(((roll - sim) ** 2).sum()) / (S_ * N * (K - 1))

        var_k = ms_k
        var_si = max(0.0, (ms_si - ms_k) / K)
        var_s = max(0.0, (ms_s - ms_si) / (N * K))

        # Serving nondeterminism (vLLM shuffled-batch greedy A/A)
        flips_per_seed = [int(np.sum(ga[s] != gb[s])) for s in range(S_)]
        aa_diff_means = [float(ga[s].mean() - gb[s].mean()) for s in range(S_)]
        serving_sd = math.sqrt(float(np.mean([d ** 2 for d in aa_diff_means])) / 2.0)

        # Greedy vs avg@K across-seed SD
        greedy_means = ga.mean(axis=1)
        avgk_means = roll.mean(axis=(1, 2))
        greedy_sd = float(greedy_means.std(ddof=1))
        avgk_sd = float(avgk_means.std(ddof=1))

        # Hypergeometric pass@k across-seed SD
        passk = {}
        for kv in (1, 4, 8, 16):
            pk_s = [float(np.mean([pass_at_k(K, int(roll[s, i].sum()), kv) for i in range(N)])) for s in range(S_)]
            passk[f"pass@{kv}"] = {"mean": float(np.mean(pk_s)), "seed_sd": float(np.std(pk_s, ddof=1))}

        # K-curve MDE80 (fixed checkpoint paired vs 1v1 recipe)
        k_curve = {}
        for kv in (1, 2, 4, 8, 16, 1000000):
            lbl = "inf" if kv > 16 else str(kv)
            v_fix = 2.0 * (var_si / N + var_k / (N * kv))
            v_rec = 2.0 * (var_s + var_si / N + var_k / (N * kv))
            k_curve[lbl] = {
                "fixed_ckpt_mde80": 2.8016 * math.sqrt(max(0.0, v_fix)),
                "recipe_1v1_mde80": 2.8016 * math.sqrt(max(0.0, v_rec)),
                "rollout_share_of_recipe_var": (var_k / (N * kv)) / (var_s + var_si / N + var_k / (N * kv))
                if (var_s + var_si / N + var_k / (N * kv)) > 0 else 0.0,
            }

        # Paired vs unpaired item-SE FPR across all C(12,2) = 66 same-recipe pairs (greedy AND avg@16!)
        def pair_fpr(mat_sn):
            u = p_ = tot = 0
            for a, b in combinations(range(S_), 2):
                d = abs(float(mat_sn[a].mean() - mat_sn[b].mean()))
                seu = math.hypot(float(mat_sn[a].std(ddof=1)), float(mat_sn[b].std(ddof=1))) / math.sqrt(N)
                sep = float((mat_sn[a] - mat_sn[b]).std(ddof=1)) / math.sqrt(N)
                u += int(seu > 0 and d > 1.96 * seu)
                p_ += int(sep > 0 and d > 1.96 * sep)
                tot += 1
            return {"unpaired_fpr": u / tot, "paired_fpr": p_ / tot, "unpaired_cnt": u, "paired_cnt": p_, "n_pairs": tot}

        out["benchmarks"][bname] = {
            "N": N, "K": K,
            "greedy_mean": float(greedy_means.mean()),
            "greedy_seed_sd": greedy_sd,
            "avg16_mean": float(avgk_means.mean()),
            "avg16_seed_sd": avgk_sd,
            "greedy_to_avg16_sd_ratio": greedy_sd / avgk_sd if avgk_sd > 0 else None,
            "greedy_to_avg16_var_ratio": (greedy_sd / avgk_sd) ** 2 if avgk_sd > 0 else None,
            "vllm_greedy_aa_flips_per_seed": flips_per_seed,
            "vllm_greedy_aa_flip_rate": float(np.mean(flips_per_seed) / N),
            "vllm_serving_sd": serving_sd,
            "anova_avg16": {
                "sd_seed_global": math.sqrt(var_s),
                "sd_si_over_sqrtN": math.sqrt(var_si / N),
                "sd_k_over_sqrtNK1": math.sqrt(var_k / N),
                "sd_k_over_sqrtNK16": math.sqrt(var_k / (N * K)),
                "seed_share_of_avg16_var": var_s / (var_s + var_si / N + var_k / (N * K)) if (var_s + var_si / N + var_k / (N * K)) > 0 else 0.0,
            },
            "pass_at_k": passk,
            "k_curve": k_curve,
            "fpr_greedy_66pairs": pair_fpr(ga),
            "fpr_avg16_66pairs": pair_fpr(roll.mean(axis=2)),
        }
    return out


def main():
    p6a = analyze_part6a()
    p6b = analyze_part6b()
    res = {"part6a_raw_paloma16": p6a, "part6b_12seed_sft_gen": p6b}
    OUT.write_text(json.dumps(res, indent=1))
    print(f"Wrote {OUT}")
    print("\n=== PART 6A: RAW ALLENAI/PALOMA FIDELITY ===")
    for sl, d in p6a["fidelity_vs_wandb"].items():
        print(f"  {sl}: {d}")
    print("\n=== PART 6A: CALVIN 10-SEED PALOMA-16 ===")
    for sw, d in p6a["calvin_10seed_paloma16"].items():
        print(
            f"  {sw:18s}: P16_SD={d['p16_sd']:.5f} P14_SD={d['p14_sd']:.5f} (cut={d['sd_cut_drop_ptb_wt103_pct']:+.1f}%) "
            f"ptb+wt_euler={d['ptb_plus_wt103_euler_share']:.3f} med_seed_share={d['median_window_seed_share']:.3f} "
            f"| FPR unp={d['macro_win_unpaired_fpr']:.3f} pair={d['macro_win_paired_fpr']:.3f} bar005={d['macro_belay_bar005_rate']:.3f}"
        )
        ptb, wt = d["ptb"], d["wikitext_103"]
        print(f"    ptb:   sd={ptb['sd_loss']:.5f} art_sd={ptb['art_sd']:.5f}(tok={ptb['art_token_frac']:.2f},var={ptb['art_var_contrib']:.2f}) nat_sd={ptb['nat_sd']:.5f}(var={ptb['nat_var_contrib']:.2f}) cov={ptb['cov_an_contrib']:.2f}")
        print(f"    wt103: sd={wt['sd_loss']:.5f} art_sd={wt['art_sd']:.5f}(tok={wt['art_token_frac']:.2f},var={wt['art_var_contrib']:.2f}) nat_sd={wt['nat_sd']:.5f}(var={wt['nat_var_contrib']:.2f}) cov={wt['cov_an_contrib']:.2f}")
    print("\n=== PART 6B: 12-SEED QWEN2.5-1.5B SFT 4-WAY GENERATIVE VARIANCE ===")
    for bn, d in p6b["benchmarks"].items():
        fg, fa = d["fpr_greedy_66pairs"], d["fpr_avg16_66pairs"]
        print(
            f"  {bn:8s}: greedy={d['greedy_mean']:.4f}+-{d['greedy_seed_sd']:.4f} vs avg16={d['avg16_mean']:.4f}+-{d['avg16_seed_sd']:.4f} "
            f"(SD ratio={d['greedy_to_avg16_sd_ratio']:.2f}x, var={d['greedy_to_avg16_var_ratio']:.1f}x) "
            f"| serving_sd={d['vllm_serving_sd']:.5f} flips={d['vllm_greedy_aa_flip_rate']*100:.2f}% "
            f"| FPR greedy {fg['unpaired_fpr']:.2f}->{fg['paired_fpr']:.2f} avg16 {fa['unpaired_fpr']:.2f}->{fa['paired_fpr']:.2f}"
        )


if __name__ == "__main__":
    main()
