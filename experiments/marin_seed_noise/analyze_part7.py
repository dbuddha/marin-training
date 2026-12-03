import gzip
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from analyze_part4_calvin import load_mmlu_groups

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "marin_mixture_research" / "data" / "marin-seed-noise-evals"
OUT = HERE / "results" / "part7_controlled_pretrain.json"
INDOMAIN_SUBS = ("c4_en", "falcon-refinedweb", "m2d2_wikipedia_unsplit")
MMLU_GROUPS = load_mmlu_groups()


def true_51task_obe_bpb(d):
    # Exact Calvin 51-task OBE Easy macro BPB: 4 micro-averaged MMLU groups + 47 non-MMLU tasks
    metrics = d["metrics"]
    vals = []
    used_mmlu = set()
    for gname, subs in MMLU_GROUPS.items():
        num = den = 0.0
        for sp, m in metrics.items():
            if any(sp.startswith(f"mmlu_{s}:") or sp == f"mmlu_{s}" for s in subs):
                num += m["bpb"] * m["n"]
                den += m["n"]
                used_mmlu.add(sp)
        if den > 0:
            vals.append(num / den)
    for sp, m in sorted(metrics.items()):
        if sp not in used_mmlu and not sp.startswith("mmlu_"):
            vals.append(m["bpb"])
    assert len(vals) == 51, f"Expected 51 OBE Easy tasks, got {len(vals)}"
    return float(np.mean(vals))


def fisher_z_ci(r, n):
    if n <= 3 or r is None or abs(r) >= 0.999999:
        return None
    z = 0.5 * math.log((1.0 + r) / (1.0 - r))
    se = 1.0 / math.sqrt(n - 3)
    lo, hi = z - 1.96 * se, z + 1.96 * se
    return [math.tanh(lo), math.tanh(hi)]


def pitman_morgan_var_ratio_test(x, y):
    # Paired test of H0: Var(x) == Var(y) via correlation of (x+y) and (x-y)
    n = len(x)
    if n < 4:
        return {"ratio": float(np.var(x, ddof=1) / np.var(y, ddof=1)), "p": None}
    s, d = x + y, x - y
    r = float(np.corrcoef(s, d)[0, 1])
    t = r * math.sqrt((n - 2) / max(1e-12, 1.0 - r * r))
    p = float(2.0 * (1.0 - stats.t.cdf(abs(t), df=n - 2)))
    return {"var_ratio": float(np.var(x, ddof=1) / np.var(y, ddof=1)), "t": t, "p": p, "n": n}


def boot_crn(b, v, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(b)
    diff = v - b
    r_obs = float(np.corrcoef(b, v)[0, 1]) if n >= 3 else None
    unp_var = float(np.var(b, ddof=1) + np.var(v, ddof=1))
    pair_var = float(np.var(diff, ddof=1))
    vrf_obs = unp_var / pair_var if pair_var > 0 else None
    rs, vrfs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        bb, vv = b[idx], v[idx]
        if bb.std(ddof=1) > 0 and vv.std(ddof=1) > 0:
            rs.append(float(np.corrcoef(bb, vv)[0, 1]))
            pv = float(np.var(vv - bb, ddof=1))
            if pv > 0:
                vrfs.append(float(np.var(bb, ddof=1) + np.var(vv, ddof=1)) / pv)
    return {
        "n": n,
        "base_mean": float(b.mean()), "base_sd": float(b.std(ddof=1)),
        "var_mean": float(v.mean()), "var_sd": float(v.std(ddof=1)),
        "mean_diff": float(diff.mean()),
        "diff_sd": float(diff.std(ddof=1)),
        "unpaired_diff_sd": math.sqrt(unp_var),
        "r": r_obs,
        "r_fisher_ci95": fisher_z_ci(r_obs, n),
        "r_boot_ci95": [float(np.quantile(rs, 0.025)), float(np.quantile(rs, 0.975))] if rs else None,
        "var_reduction_factor": vrf_obs,
        "vrf_boot_ci95": [float(np.quantile(vrfs, 0.025)), float(np.quantile(vrfs, 0.975))] if vrfs else None,
        "bar005_rate": float(np.mean(np.abs(diff) >= 0.005)),
        "sign_consistency_vs_mean": float(np.mean(np.sign(diff) == np.sign(diff.mean()))) if diff.mean() != 0 else None,
    }


def load_p7_runs(prefix):
    root = DATA / "part7_pretrain"
    return {json.load(gzip.open(p))["run_name"]: json.load(gzip.open(p)) for p in sorted(root.glob(f"{prefix}*.json.gz"))}


def indomain_mean(d):
    subs = d["paloma16_subsets_final"]
    return float(np.mean([subs[s]["loss"] for s in INDOMAIN_SUBS]))


def load_obe_runs(prefix):
    root = DATA / "part7c_obe_easy"
    out = {}
    for p in sorted(root.glob(f"{prefix}*.json.gz")):
        d = json.load(gzip.open(p))
        d["obe51_bpb"] = true_51task_obe_bpb(d)
        out[d["run_name"]] = d
    return out


def prospective_stopping_demo(diffs_paired, sigma_single_7a, r_crn_est=0.0, n_perm=2000, seed=42):
    # Sequential stopping demonstration calibrated strictly from Part 7A sigma_single_7a (k_max=3)
    # Stop at k=1 if |bar_d_1| >= z*sigma_pair, at k=2 if |bar_d_2| >= z*sigma_pair/sqrt(2), else k=3
    rng = np.random.default_rng(seed)
    sigma_pair = math.sqrt(2.0 * max(0.05, 1.0 - r_crn_est)) * sigma_single_7a
    true_sign = 1 if np.mean(diffs_paired) > 0 else -1
    ks, errs = [], []
    z_thr = 1.96
    for _ in range(n_perm):
        draw = rng.choice(diffs_paired, size=3, replace=False)
        if abs(draw[0]) >= z_thr * sigma_pair:
            k_used, est = 1, draw[0]
        elif abs(draw[:2].mean()) >= z_thr * sigma_pair / math.sqrt(2.0):
            k_used, est = 2, draw[:2].mean()
        else:
            k_used, est = 3, draw.mean()
        ks.append(k_used)
        errs.append(int((1 if est > 0 else -1) != true_sign))
    k1_err = float(np.mean([(1 if x > 0 else -1) != true_sign for x in diffs_paired]))
    return {
        "sigma_pair_used": sigma_pair,
        "avg_k": float(np.mean(ks)),
        "sign_error_seq": float(np.mean(errs)),
        "sign_error_k1": k1_err,
    }


def analyze_part7a():
    runs = load_p7_runs("p7a_")

    def anova_6x6(extract_fn):
        g = np.array([[extract_fn(runs[f"p7a_grid_i{i}_d{j}"]) for j in range(6)] for i in range(6)], dtype=np.float64)
        gm = g.mean()
        rm = g.mean(axis=1, keepdims=True)
        cm = g.mean(axis=0, keepdims=True)
        ms_i = 6.0 * float(((rm - gm) ** 2).sum()) / 5.0
        ms_d = 6.0 * float(((cm - gm) ** 2).sum()) / 5.0
        ms_id = float(((g - rm - cm + gm) ** 2).sum()) / 25.0
        vi = max(0.0, (ms_i - ms_id) / 6.0)
        vd = max(0.0, (ms_d - ms_id) / 6.0)
        vid = ms_id
        tot = vi + vd + vid
        return {
            "mean": float(gm), "total_sd": math.sqrt(tot),
            "sd_init": math.sqrt(vi), "sd_data": math.sqrt(vd), "sd_inter": math.sqrt(vid),
            "share_init": vi / tot, "share_data": vd / tot, "share_inter": vid / tot,
            "F_init": ms_i / ms_id, "p_init": float(1.0 - stats.f.cdf(ms_i / ms_id, 5, 25)),
            "F_data": ms_d / ms_id, "p_data": float(1.0 - stats.f.cdf(ms_d / ms_id, 5, 25)),
        }

    p16_6x6 = anova_6x6(lambda d: d["paloma16_final"])
    p14_6x6 = anova_6x6(lambda d: d["paloma14_final"])
    ind_6x6 = anova_6x6(indomain_mean)

    subs = sorted(next(iter(runs.values()))["paloma16_subsets_final"].keys())
    sub_shares = {s: anova_6x6(lambda d, s_=s: d["paloma16_subsets_final"][s_]["loss"]) for s in subs}
    pooled_16 = {
        "median_share_init": float(np.median([v["share_init"] for v in sub_shares.values()])),
        "median_share_data": float(np.median([v["share_data"] for v in sub_shares.values()])),
        "median_share_inter": float(np.median([v["share_inter"] for v in sub_shares.values()])),
    }

    b_p16 = np.array([runs[f"p7a_null_base_s{s}"]["paloma16_final"] for s in range(50, 62)])
    n_p16 = np.array([runs[f"p7a_null_noop_s{s}"]["paloma16_final"] for s in range(50, 62)])
    b_ind = np.array([indomain_mean(runs[f"p7a_null_base_s{s}"]) for s in range(50, 62)])
    n_ind = np.array([indomain_mean(runs[f"p7a_null_noop_s{s}"]) for s in range(50, 62)])
    noop_p16 = boot_crn(b_p16, n_p16)
    noop_ind = boot_crn(b_ind, n_ind)

    # Trajectory correlation rho(t) across 5 checkpoints + final (note: CountSketch JL weight distance omitted due to period-8192 hash cancellation bug in train_part7.py)
    traj_curve = []
    sample_tr = runs["p7a_null_base_s50"]["trajectories"]
    for idx, tinfo in enumerate(sample_tr):
        bs = np.array([runs[f"p7a_null_base_s{s}"]["trajectories"][idx]["paloma16_slice"] for s in range(50, 62)])
        ns = np.array([runs[f"p7a_null_noop_s{s}"]["trajectories"][idx]["paloma16_slice"] for s in range(50, 62)])
        traj_curve.append({
            "step": tinfo["step"], "frac": tinfo["frac"], "lr": tinfo["lr"],
            "r_slice": float(np.corrcoef(bs, ns)[0, 1]),
            "diff_sd_slice": float((ns - bs).std(ddof=1)),
        })
    traj_curve.append({"step": 1526, "frac": 1.0, "r_slice": noop_p16["r"], "diff_sd_slice": noop_p16["diff_sd"]})

    hw_vars_p16, hw_vars_ind = [], []
    for i in range(6):
        v0 = runs[f"p7a_hw_i{i}_d{i}_r0"]["paloma16_final"]
        v1 = runs[f"p7a_hw_i{i}_d{i}_r1"]["paloma16_final"]
        hw_vars_p16.append(((v0 - v1) ** 2) / 2.0)
        i0 = indomain_mean(runs[f"p7a_hw_i{i}_d{i}_r0"])
        i1 = indomain_mean(runs[f"p7a_hw_i{i}_d{i}_r1"])
        hw_vars_ind.append(((i0 - i1) ** 2) / 2.0)
    hw_sd_p16 = math.sqrt(float(np.mean(hw_vars_p16)))
    hw_sd_ind = math.sqrt(float(np.mean(hw_vars_ind)))
    # Exact 6-df chi-square 95% CI on pooled_sd_paloma16
    ci_hw_p16 = [
        float(hw_sd_p16 * math.sqrt(6.0 / stats.chi2.ppf(0.975, 6))),
        float(hw_sd_p16 * math.sqrt(6.0 / stats.chi2.ppf(0.025, 6))),
    ]

    obe = load_obe_runs("p7a_")
    obe_noop_s = [s for s in range(50, 62) if f"p7a_null_base_s{s}" in obe and f"p7a_null_noop_s{s}" in obe]
    obe_noop = boot_crn(
        np.array([obe[f"p7a_null_base_s{s}"]["obe51_bpb"] for s in obe_noop_s]),
        np.array([obe[f"p7a_null_noop_s{s}"]["obe51_bpb"] for s in obe_noop_s]),
    ) if len(obe_noop_s) >= 3 else None

    return {
        "n_runs": len(runs),
        "note_jl_sketch": "CountSketch JL weight distances omitted because train_part7.py bucket/sign hash has exact period-8192 cancellation across embedding rows; exact weight distances can be computed directly from published HF safetensors.",
        "crossed_6x6_paloma16": p16_6x6,
        "crossed_6x6_paloma14": p14_6x6,
        "crossed_6x6_indomain": ind_6x6,
        "crossed_6x6_pooled16_medians": pooled_16,
        "noop_null_ab_paloma16": noop_p16,
        "noop_null_ab_indomain": noop_ind,
        "noop_null_ab_obe51": obe_noop,
        "noop_trajectory_divergence": traj_curve,
        "hw_nondet_bf16": {
            "n_cells": 6, "df": 6,
            "note_fused_adam": "Non-deterministic arm uses fused=True AdamW whereas deterministic arm uses fused=False; mean shift vs det anchor is +0.00155 (p > 0.5).",
            "pooled_sd_paloma16": hw_sd_p16,
            "sd_ci95_chi2_6df": ci_hw_p16,
            "ratio_to_total_seed_sd_p16": hw_sd_p16 / p16_6x6["total_sd"],
            "var_share_of_total_p16": (hw_sd_p16 / p16_6x6["total_sd"]) ** 2,
            "pooled_sd_indomain": hw_sd_ind,
            "ratio_to_total_seed_sd_indomain": hw_sd_ind / ind_6x6["total_sd"],
        },
    }


def analyze_part7b50(sigma_7a):
    runs = load_p7_runs("p7b50_")
    obe = load_obe_runs("p7b50_")
    arms = ["p7b50_qknorm", "p7b50_beta2_99", "p7b50_slot4555", "p7b50_naive4555"]
    res_p16, res_ind, res_obe, traj, stopping = {}, {}, {}, {}, {}

    for arm in arms:
        seeds = sorted(int(k.rsplit("_s", 1)[1]) for k in runs if k.startswith(arm + "_s"))
        b_p16 = np.array([runs[f"p7b50_base_s{s}"]["paloma16_final"] for s in seeds])
        v_p16 = np.array([runs[f"{arm}_s{s}"]["paloma16_final"] for s in seeds])
        res_p16[arm] = boot_crn(b_p16, v_p16)

        b_ind = np.array([indomain_mean(runs[f"p7b50_base_s{s}"]) for s in seeds])
        v_ind = np.array([indomain_mean(runs[f"{arm}_s{s}"]) for s in seeds])
        res_ind[arm] = boot_crn(b_ind, v_ind)

        # Prospective stopping demo calibrated from Part 7A sigma_7a (unpaired assumption vs r=0.5 CRN assumption)
        if arm in ("p7b50_qknorm", "p7b50_beta2_99", "p7b50_slot4555"):
            stopping[arm] = {
                "unpaired_sigma_gate": prospective_stopping_demo(v_p16 - b_p16, sigma_7a, r_crn_est=0.0),
                "crn_r05_gate": prospective_stopping_demo(v_p16 - b_p16, sigma_7a, r_crn_est=0.5),
            }

        # Split-half diagnostics for slot4555 (s100..109 vs s110..119)
        if arm == "p7b50_slot4555":
            for lbl, rng_s in (("matched_s100_109", range(100, 110)), ("second_half_s110_119", range(110, 120))):
                res_p16[f"p7b50_slot4555_{lbl}"] = boot_crn(
                    np.array([runs[f"p7b50_base_s{s}"]["paloma16_final"] for s in rng_s]),
                    np.array([runs[f"{arm}_s{s}"]["paloma16_final"] for s in rng_s]),
                )
                res_obe[f"p7b50_slot4555_{lbl}"] = boot_crn(
                    np.array([obe[f"p7b50_base_s{s}"]["obe51_bpb"] for s in rng_s]),
                    np.array([obe[f"{arm}_s{s}"]["obe51_bpb"] for s in rng_s]),
                )

        o_seeds = [s for s in seeds if f"p7b50_base_s{s}" in obe and f"{arm}_s{s}" in obe]
        if len(o_seeds) >= 3:
            res_obe[arm] = boot_crn(
                np.array([obe[f"p7b50_base_s{s}"]["obe51_bpb"] for s in o_seeds]),
                np.array([obe[f"{arm}_s{s}"]["obe51_bpb"] for s in o_seeds]),
            )

        tlist = []
        sample_tr = runs[f"p7b50_base_s{seeds[0]}"]["trajectories"]
        for idx, tinfo in enumerate(sample_tr):
            bs = np.array([runs[f"p7b50_base_s{s}"]["trajectories"][idx]["paloma16_slice"] for s in seeds])
            vs = np.array([runs[f"{arm}_s{s}"]["trajectories"][idx]["paloma16_slice"] for s in seeds])
            tlist.append({"step": tinfo["step"], "frac": tinfo["frac"], "lr": tinfo["lr"], "r_slice": float(np.corrcoef(bs, vs)[0, 1]), "diff_sd_slice": float((vs - bs).std(ddof=1))})
        tlist.append({"step": 1526, "frac": 1.0, "r_slice": res_p16[arm]["r"], "diff_sd_slice": res_p16[arm]["diff_sd"]})
        traj[arm] = tlist

    # Formal Pitman-Morgan paired-variance test: naive4555 vs slot4555 on matched s100..109 (n=10)
    s10 = list(range(100, 110))
    d_naive_p16 = np.array([runs[f"p7b50_naive4555_s{s}"]["paloma16_final"] - runs[f"p7b50_base_s{s}"]["paloma16_final"] for s in s10])
    d_slot_p16 = np.array([runs[f"p7b50_slot4555_s{s}"]["paloma16_final"] - runs[f"p7b50_base_s{s}"]["paloma16_final"] for s in s10])
    d_naive_ind = np.array([indomain_mean(runs[f"p7b50_naive4555_s{s}"]) - indomain_mean(runs[f"p7b50_base_s{s}"]) for s in s10])
    d_slot_ind = np.array([indomain_mean(runs[f"p7b50_slot4555_s{s}"]) - indomain_mean(runs[f"p7b50_base_s{s}"]) for s in s10])
    d_naive_obe = np.array([obe[f"p7b50_naive4555_s{s}"]["obe51_bpb"] - obe[f"p7b50_base_s{s}"]["obe51_bpb"] for s in s10])
    d_slot_obe = np.array([obe[f"p7b50_slot4555_s{s}"]["obe51_bpb"] - obe[f"p7b50_base_s{s}"]["obe51_bpb"] for s in s10])

    head_to_head = {
        "paloma16_naive_vs_slot_s100_109": pitman_morgan_var_ratio_test(d_naive_p16, d_slot_p16),
        "indomain_naive_vs_slot_s100_109": pitman_morgan_var_ratio_test(d_naive_ind, d_slot_ind),
        "obe51_naive_vs_slot_s100_109": pitman_morgan_var_ratio_test(d_naive_obe, d_slot_obe),
    }

    return {
        "n_runs": len(runs),
        "n_obe51_scored": len(obe),
        "paloma16_crn": res_p16,
        "indomain_paloma_crn": res_ind,
        "obe51_crn": res_obe,
        "head_to_head_slot_vs_naive_pitman_morgan": head_to_head,
        "prospective_stopping_demo": stopping,
        "trajectories": traj,
    }


def analyze_part7c():
    runs = load_p7_runs("p7c_160m_")
    obe = load_obe_runs("p7c_160m_")
    arms = ["p7c_160m_noop", "p7c_160m_qknorm", "p7c_160m_slot9010"]
    res_p16, res_ind, res_obe, traj = {}, {}, {}, {}

    for arm in arms:
        seeds = sorted(int(k.rsplit("_s", 1)[1]) for k in runs if k.startswith(arm + "_s"))
        b_p16 = np.array([runs[f"p7c_160m_base_s{s}"]["paloma16_final"] for s in seeds])
        v_p16 = np.array([runs[f"{arm}_s{s}"]["paloma16_final"] for s in seeds])
        res_p16[arm] = boot_crn(b_p16, v_p16)

        b_ind = np.array([indomain_mean(runs[f"p7c_160m_base_s{s}"]) for s in seeds])
        v_ind = np.array([indomain_mean(runs[f"{arm}_s{s}"]) for s in seeds])
        res_ind[arm] = boot_crn(b_ind, v_ind)

        o_seeds = [s for s in seeds if f"p7c_160m_base_s{s}" in obe and f"{arm}_s{s}" in obe]
        if len(o_seeds) >= 3:
            res_obe[arm] = boot_crn(
                np.array([obe[f"p7c_160m_base_s{s}"]["obe51_bpb"] for s in o_seeds]),
                np.array([obe[f"{arm}_s{s}"]["obe51_bpb"] for s in o_seeds]),
            )

        tlist = []
        sample_tr = runs[f"p7c_160m_base_s{seeds[0]}"]["trajectories"]
        for idx, tinfo in enumerate(sample_tr):
            bs = np.array([runs[f"p7c_160m_base_s{s}"]["trajectories"][idx]["paloma16_slice"] for s in seeds])
            vs = np.array([runs[f"{arm}_s{s}"]["trajectories"][idx]["paloma16_slice"] for s in seeds])
            tlist.append({"step": tinfo["step"], "frac": tinfo["frac"], "lr": tinfo["lr"], "r_slice": float(np.corrcoef(bs, vs)[0, 1]), "diff_sd_slice": float((vs - bs).std(ddof=1))})
        tlist.append({"step": 4578, "frac": 1.0, "r_slice": res_p16[arm]["r"], "diff_sd_slice": res_p16[arm]["diff_sd"]})
        traj[arm] = tlist

    return {
        "n_runs": len(runs),
        "n_obe51_scored": len(obe),
        "note_scale_and_lr": "Part 7C increases model scale (160M vs d512), tokens (1.2B vs 400M), and lowers peak LR (6e-4 vs 1e-3); CRN gains reflect scale + LR regime jointly.",
        "note_obe51_missing": "27/40 checkpoints scored on OBE Easy (s200, s201 predated checkpoint hot-deploy; s209 and qknorm_s208 finished after Pod 0 terminated).",
        "paloma16_crn": res_p16,
        "indomain_paloma_crn": res_ind,
        "obe51_crn": res_obe,
        "trajectories": traj,
    }


def main():
    p7a = analyze_part7a()
    p7b = analyze_part7b50(p7a["crossed_6x6_paloma16"]["total_sd"])
    p7c = analyze_part7c()
    res = {"part7a_d512_5component": p7a, "part7b50_d512_crn": p7b, "part7c_160m_scale_bridge": p7c}
    OUT.write_text(json.dumps(res, indent=1))
    print(f"Wrote {OUT}")

    print("\n=== PART 7B50 TRUE 51-TASK OBE EASY (n=20) ===")
    for arm, d in p7b["obe51_crn"].items():
        print(f"  OBE51 {arm:32s} n={d['n']:2d}: diff={d['mean_diff']:+.5f} sd={d['diff_sd']:.5f} r={d['r']:+.3f} (Fz={[round(x,2) for x in (d['r_fisher_ci95'] or [])]}) VRF={d['var_reduction_factor']:.2f}x CI={[round(x,2) for x in d['vrf_boot_ci95']]}")
    print("  Pitman-Morgan (naive vs slot s100..109):", p7b["head_to_head_slot_vs_naive_pitman_morgan"])
    print("  Prospective stopping demo:", p7b["prospective_stopping_demo"])

    print("\n=== PART 7C TRUE 51-TASK OBE EASY ===")
    for arm, d in p7c["obe51_crn"].items():
        print(f"  OBE51 {arm:22s} n={d['n']:2d}: diff={d['mean_diff']:+.5f} sd={d['diff_sd']:.5f} r={d['r']:+.3f} VRF={d['var_reduction_factor']:.2f}x CI={[round(x,2) for x in d['vrf_boot_ci95']]}")


if __name__ == "__main__":
    main()
