import gzip
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "marin_mixture_research" / "data" / "marin-seed-noise-evals"
OUT = HERE / "results" / "part6_paloma_and_sft.json"
WB_REF = json.loads((HERE / "pod" / "paloma_wandb_ref.json").read_text())
VERIFIED_LONG_DOC_SUBS = ("ptb", "wikitext_103", "m2d2_s2orc_unsplit", "m2d2_wikipedia_unsplit")


def window_anova_with_autocorr(mat):
    # mat: (S, W) per-window loss (nats/tok); apply (1+rho1)/(1-rho1) AR(1) correction in both v_seed and SEs
    S, W = mat.shape
    grand = mat.mean()
    sm = mat.mean(axis=1, keepdims=True)
    wm = mat.mean(axis=0, keepdims=True)
    ms_s = W * float(((sm - grand) ** 2).sum()) / (S - 1)
    ms_int = float(((mat - sm - wm + grand) ** 2).sum()) / ((S - 1) * (W - 1))

    res = mat - sm - wm + grand
    r1_res = [float(np.corrcoef(res[s, :-1], res[s, 1:])[0, 1]) for s in range(S) if W > 3 and res[s, :-1].std() > 0 and res[s, 1:].std() > 0]
    r1_raw = [float(np.corrcoef(mat[s, :-1], mat[s, 1:])[0, 1]) for s in range(S) if W > 3 and mat[s, :-1].std() > 0 and mat[s, 1:].std() > 0]
    rho1_res = float(np.mean(r1_res)) if r1_res else 0.0
    rho1_raw = float(np.mean(r1_raw)) if r1_raw else 0.0
    c_res = (1.0 + max(-0.5, min(0.9, rho1_res))) / (1.0 - max(-0.5, min(0.9, rho1_res)))
    c_raw = (1.0 + max(-0.5, min(0.9, rho1_raw))) / (1.0 - max(-0.5, min(0.9, rho1_raw)))
    w_eff_res = W / c_res
    w_eff_raw = W / c_raw

    # AR(1)-corrected variance of interaction mean over W windows is ms_int / w_eff_res
    tot_mean_var = ms_s / W
    v_seed_ar1 = max(0.0, tot_mean_var - ms_int / w_eff_res)
    share_ar1 = v_seed_ar1 / tot_mean_var if tot_mean_var > 0 else 0.0
    return {
        "S": S, "W": W, "rho1_res": rho1_res, "rho1_raw": rho1_raw,
        "W_eff_res": w_eff_res, "W_eff_raw": w_eff_raw,
        "sd_seed_total": math.sqrt(max(0.0, tot_mean_var)),
        "sd_seed_global_ar1": math.sqrt(v_seed_ar1),
        "seed_share_ar1": share_ar1,
    }


def analyze_part6a():
    root = DATA / "part6a_paloma16"
    # 1) Fidelity check vs W&B across all 16 subsets vs the 4 verified long-document subsets
    fidelity = {}
    for slug in ("3e18", "1e21", "1e22"):
        fidelity[slug] = {}
        for sk, lbl in (("0", "default"), ("42", "seed42"), ("62746", "seed62746")):
            fp = root / f"delphi-{slug}-{lbl}.json.gz"
            if not fp.exists() or sk not in WB_REF.get(slug, {}):
                continue
            d = json.load(gzip.open(fp))
            ref = WB_REF[slug][sk]
            diffs = {sub: round(obj["loss"] - ref["4chan" if sub == "4chan_meta_sep" else sub], 5) for sub, obj in d["subsets"].items() if ("4chan" if sub == "4chan_meta_sep" else sub) in ref}
            long4_diffs = {s: diffs[s] for s in VERIFIED_LONG_DOC_SUBS}
            fidelity[slug][lbl] = {
                "long4_diffs": long4_diffs,
                "long4_max_abs_diff": round(max(abs(v) for v in long4_diffs.values()), 5),
                "all16_n_fail_001": sum(abs(v) > 0.01 for v in diffs.values()),
                "twitterAAE_diff": diffs.get("twitterAAE_HELM_fixed"),
                "gab_diff": diffs.get("gab"),
            }
        if "42" in WB_REF.get(slug, {}) and "62746" in WB_REF.get(slug, {}):
            d42 = json.load(gzip.open(root / f"delphi-{slug}-seed42.json.gz"))
            d62 = json.load(gzip.open(root / f"delphi-{slug}-seed62746.json.gz"))
            long4_diff_err = {
                s: round((d42["subsets"][s]["loss"] - d62["subsets"][s]["loss"]) - (WB_REF[slug]["42"][s] - WB_REF[slug]["62746"][s]), 5)
                for s in VERIFIED_LONG_DOC_SUBS
            }
            fidelity[slug]["long4_seed42_minus_62746_err_vs_wb"] = long4_diff_err

    # 2) Calvin 30 repeats restricted strictly to the 4 W&B-verified long-document subsets
    swarms = {}
    for sw in ("llama_160m_1p2b", "llama_200m_6b", "qwen3_360m_1p6b"):
        reps = [json.load(gzip.open(root / f"calvin-{sw}-rep{i:02d}.json.gz")) for i in range(10)]
        per_sub = {}
        for s in VERIFIED_LONG_DOC_SUBS:
            w_mat = np.array([[w[1] / w[0] for w in r["subsets"][s]["windows_1024"]] for r in reps])
            an = window_anova_with_autocorr(w_mat)
            # Token split: ARTIFACT_RE matches all punctuation/markup/whitespace tokens vs alphanumeric words
            pmw_l = np.array([r["subsets"][s]["artifact_loss"] for r in reps], dtype=np.float64)
            alp_l = np.array([r["subsets"][s]["natural_loss"] for r in reps], dtype=np.float64)
            f_pmw = reps[0]["subsets"][s]["artifact_tokens"] / (reps[0]["subsets"][s]["artifact_tokens"] + reps[0]["subsets"][s]["natural_tokens"])
            r_pmw_alp = float(np.corrcoef(pmw_l, alp_l)[0, 1]) if pmw_l.std() > 0 and alp_l.std() > 0 else 0.0
            tot_v = float(np.var([r["subsets"][s]["loss"] for r in reps], ddof=1))
            var_pmw = (f_pmw ** 2) * float(np.var(pmw_l, ddof=1))
            var_alp = ((1 - f_pmw) ** 2) * float(np.var(alp_l, ddof=1))
            cov_term = 2 * f_pmw * (1 - f_pmw) * float(np.cov(pmw_l, alp_l, ddof=1)[0, 1])

            unp = pair = 0
            for a, b in combinations(range(10), 2):
                dv = abs(reps[a]["subsets"][s]["loss"] - reps[b]["subsets"][s]["loss"])
                se_u = math.hypot(float(w_mat[a].std(ddof=1)), float(w_mat[b].std(ddof=1))) / math.sqrt(an["W_eff_raw"])
                se_p = float((w_mat[a] - w_mat[b]).std(ddof=1)) / math.sqrt(an["W_eff_res"])
                unp += int(se_u > 0 and dv > 1.96 * se_u)
                pair += int(se_p > 0 and dv > 1.96 * se_p)

            pmw_sd, alp_sd = float(pmw_l.std(ddof=1)), float(alp_l.std(ddof=1))
            per_sub[s] = {
                "mean_loss": float(np.mean([r["subsets"][s]["loss"] for r in reps])),
                "sd_loss": math.sqrt(tot_v),
                "mean_bpb": float(np.mean([r["subsets"][s]["bpb"] for r in reps])),
                "sd_bpb": float(np.std([r["subsets"][s]["bpb"] for r in reps], ddof=1)),
                "n_docs": reps[0]["subsets"][s]["n_docs"],
                "window_seed_share_ar1": an["seed_share_ar1"],
                "rho1_raw": an["rho1_raw"], "rho1_res": an["rho1_res"],
                "punct_markup_ws_token_frac": f_pmw,
                "punct_markup_ws_sd": pmw_sd,
                "alphanum_sd": alp_sd,
                "sd_ratio_pmw_over_alphanum": pmw_sd / alp_sd if alp_sd > 0 else None,
                "corr_pmw_vs_alphanum": r_pmw_alp,
                "var_contrib_pmw": var_pmw / tot_v if tot_v > 0 else 0.0,
                "var_contrib_alphanum": var_alp / tot_v if tot_v > 0 else 0.0,
                "var_contrib_cov": cov_term / tot_v if tot_v > 0 else 0.0,
                "win_unpaired_fpr": unp / 45.0,
                "win_paired_fpr": pair / 45.0,
            }

        # Aggregate over the 4 verified long-document subsets
        l4_vals = [float(np.mean([r["subsets"][s]["loss"] for s in VERIFIED_LONG_DOC_SUBS])) for r in reps]
        l4_unp = l4_pair = 0
        for a, b in combinations(range(10), 2):
            dm = abs(l4_vals[a] - l4_vals[b])
            vu = vp = 0.0
            for s in VERIFIED_LONG_DOC_SUBS:
                wa = np.array([w[1] / w[0] for w in reps[a]["subsets"][s]["windows_1024"]])
                wb = np.array([w[1] / w[0] for w in reps[b]["subsets"][s]["windows_1024"]])
                c_raw = (1.0 + max(-0.5, min(0.9, per_sub[s]["rho1_raw"]))) / (1.0 - max(-0.5, min(0.9, per_sub[s]["rho1_raw"])))
                c_res = (1.0 + max(-0.5, min(0.9, per_sub[s]["rho1_res"]))) / (1.0 - max(-0.5, min(0.9, per_sub[s]["rho1_res"])))
                vu += (float(wa.var(ddof=1)) + float(wb.var(ddof=1))) * c_raw / len(wa)
                vp += float((wa - wb).var(ddof=1)) * c_res / len(wa)
            l4_unp += int(dm > 1.96 * math.sqrt(vu) / 4.0)
            l4_pair += int(dm > 1.96 * math.sqrt(vp) / 4.0)

        swarms[sw] = {
            "long4_mean": float(np.mean(l4_vals)),
            "long4_sd": float(np.std(l4_vals, ddof=1)),
            "long4_unpaired_fpr": l4_unp / 45.0,
            "long4_paired_fpr": l4_pair / 45.0,
            "subsets_verified_long4": per_sub,
        }

    return {
        "note_gate_scope": "Because Part 6A ran with --no-reset-doc-attn, 9 of 14 multi-document Paloma subsets fail Pilot Gate 6A (>0.01 vs W&B; twitterAAE +1.23, gab +0.33, 1e22 clean14 diff 4.8x inflated). Only the 4 long-document subsets (ptb, wikitext_103, m2d2_s2orc_unsplit, m2d2_wikipedia_unsplit) pass both level and seed42-seed62746 diff fidelity against Marin W&B and are reported here.",
        "note_token_regex": r"Token split classifies all pure punctuation, markup, and whitespace tokens (^[\s\W_]+$ plus <unk>/N/@-@) vs alphanumeric text tokens; not isolated exclusively to <unk>.",
        "fidelity_vs_wandb": fidelity,
        "calvin_10seed_long4": swarms,
    }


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
        S_, N, K = roll.shape

        # 3-way crossed ANOVA on roll (seed x item x rollout)
        grand = roll.mean()
        sm = roll.mean(axis=(1, 2), keepdims=True)
        im = roll.mean(axis=(0, 2), keepdims=True)
        sim = roll.mean(axis=2, keepdims=True)
        ms_s = N * K * float(((sm - grand) ** 2).sum()) / (S_ - 1)
        ms_si = K * float(((sim - sm - im + grand) ** 2).sum()) / ((S_ - 1) * (N - 1))
        ms_k = float(((roll - sim) ** 2).sum()) / (S_ * N * (K - 1))
        var_k = ms_k
        var_si = max(0.0, (ms_si - ms_k) / K)
        var_s = max(0.0, (ms_s - ms_si) / (N * K))

        # 2-way ANOVA on greedy ga to show why greedy has 2.2x-2.8x larger seed SD (large sd_si/sqrtN!)
        gg = ga.mean()
        gsm = ga.mean(axis=1, keepdims=True)
        gim = ga.mean(axis=0, keepdims=True)
        gms_s = N * float(((gsm - gg) ** 2).sum()) / (S_ - 1)
        gms_si = float(((ga - gsm - gim + gg) ** 2).sum()) / ((S_ - 1) * (N - 1))
        g_var_s = max(0.0, (gms_s - gms_si) / N)

        flips_per_seed = [int(np.sum(ga[s] != gb[s])) for s in range(S_)]
        aa_diff_means = [float(ga[s].mean() - gb[s].mean()) for s in range(S_)]
        serving_sd = math.sqrt(float(np.mean([d ** 2 for d in aa_diff_means])) / 2.0)

        greedy_means = ga.mean(axis=1)
        avgk_means = roll.mean(axis=(1, 2))
        greedy_sd = float(greedy_means.std(ddof=1))
        avgk_sd = float(avgk_means.std(ddof=1))

        passk = {}
        for kv in (1, 4, 8, 16):
            pk_s = [float(np.mean([pass_at_k(K, int(roll[s, i].sum()), kv) for i in range(N)])) for s in range(S_)]
            passk[f"pass@{kv}"] = {"mean": float(np.mean(pk_s)), "seed_sd": float(np.std(pk_s, ddof=1))}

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
            "greedy_anova": {"sd_seed_global": math.sqrt(g_var_s), "sd_si_over_sqrtN": math.sqrt(gms_si / N)},
            "avg16_mean": float(avgk_means.mean()),
            "avg16_seed_sd": avgk_sd,
            "greedy_to_avg16_sd_ratio": greedy_sd / avgk_sd if avgk_sd > 0 else None,
            "greedy_to_avg16_var_ratio": (greedy_sd / avgk_sd) ** 2 if avgk_sd > 0 else None,
            "greedy_to_avg16_sd_ratio_ci95": [
                float(q) for q in np.quantile(
                    [
                        float(greedy_means[idx].std(ddof=1) / avgk_means[idx].std(ddof=1))
                        for idx in np.random.default_rng(42).integers(0, S_, size=(2000, S_))
                        if avgk_means[idx].std(ddof=1) > 0
                    ],
                    [0.025, 0.975],
                )
            ],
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
    print("\n=== PART 6A: VERIFIED 4 LONG-DOC PALOMA SUBSETS (ALL 3 SWARMS) ===")
    for sw, d in p6a["calvin_10seed_long4"].items():
        print(f"  {sw:18s}: long4_SD={d['long4_sd']:.5f} FPR unp={d['long4_unpaired_fpr']:.3f} pair={d['long4_paired_fpr']:.3f}")
        for s in ("ptb", "wikitext_103"):
            x = d["subsets_verified_long4"][s]
            print(f"    {s:12s}: sd={x['sd_loss']:.5f} share_ar1={x['window_seed_share_ar1']:.3f} pmw/alp={x['sd_ratio_pmw_over_alphanum']:.2f}x r(pmw,alp)={x['corr_pmw_vs_alphanum']:+.2f}")
    print("\n=== PART 6B: 12-SEED QWEN2.5-1.5B SFT ===")
    for bn, d in p6b["benchmarks"].items():
        print(f"  {bn:8s}: greedy_sd={d['greedy_seed_sd']:.4f} (si/sqrtN={d['greedy_anova']['sd_si_over_sqrtN']:.4f}) vs avg16_sd={d['avg16_seed_sd']:.4f} (s={d['anova_avg16']['sd_seed_global']:.4f}, si/sqrtN={d['anova_avg16']['sd_si_over_sqrtN']:.4f})")


if __name__ == "__main__":
    main()
