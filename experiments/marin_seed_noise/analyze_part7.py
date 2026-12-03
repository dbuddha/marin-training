import gzip
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "marin_mixture_research" / "data" / "marin-seed-noise-evals"
OUT = HERE / "results" / "part7_controlled_pretrain.json"
INDOMAIN_SUBS = ("c4_en", "falcon-refinedweb", "m2d2_wikipedia_unsplit")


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
        "r_ci95": [float(np.quantile(rs, 0.025)), float(np.quantile(rs, 0.975))] if rs else None,
        "var_reduction_factor": vrf_obs,
        "vrf_ci95": [float(np.quantile(vrfs, 0.025)), float(np.quantile(vrfs, 0.975))] if vrfs else None,
        "bar005_rate": float(np.mean(np.abs(diff) >= 0.005)),
        "sign_consistency_vs_mean": float(np.mean(np.sign(diff) == np.sign(diff.mean()))) if diff.mean() != 0 else None,
    }


def load_p7_runs(prefix):
    root = DATA / "part7_pretrain"
    runs = {}
    for p in sorted(root.glob(f"{prefix}*.json.gz")):
        d = json.load(gzip.open(p))
        runs[d["run_name"]] = d
    return runs


def indomain_mean(d):
    subs = d["paloma16_subsets_final"]
    return float(np.mean([subs[s]["loss"] for s in INDOMAIN_SUBS]))


def load_obe_runs(prefix):
    root = DATA / "part7c_obe_easy"
    runs = {}
    for p in sorted(root.glob(f"{prefix}*.json.gz")):
        d = json.load(gzip.open(p))
        runs[d["run_name"]] = d
    return runs


def jl_rel_dist(name_a, name_b, key="final"):
    root = DATA / "part7_pretrain"
    pa, pb = root / f"{name_a}_sketches.npz", root / f"{name_b}_sketches.npz"
    if not pa.exists() or not pb.exists():
        return None
    sa, sb = np.load(pa), np.load(pb)
    if key not in sa or key not in sb:
        return None
    va, vb = sa[key].astype(np.float64), sb[key].astype(np.float64)
    na = float(np.linalg.norm(va))
    return float(np.linalg.norm(va - vb) / na) if na > 0 else None


def analyze_part7a():
    runs = load_p7_runs("p7a_")
    # 1) Crossed 6x6 (init, data) ANOVA on Paloma-16, Paloma-14, in-domain, and pooled across 16 subsets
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

    # Pooled across all 16 Paloma subsets (normalized by each subset's total var)
    subs = sorted(next(iter(runs.values()))["paloma16_subsets_final"].keys())
    sub_shares = {s: anova_6x6(lambda d, s_=s: d["paloma16_subsets_final"][s_]["loss"]) for s in subs}
    pooled_16 = {
        "median_share_init": float(np.median([v["share_init"] for v in sub_shares.values()])),
        "median_share_data": float(np.median([v["share_data"] for v in sub_shares.values()])),
        "median_share_inter": float(np.median([v["share_inter"] for v in sub_shares.values()])),
    }

    # 2) Deterministic No-Op Null A/B (12 fresh pairs s50..s61)
    b_p16 = np.array([runs[f"p7a_null_base_s{s}"]["paloma16_final"] for s in range(50, 62)])
    n_p16 = np.array([runs[f"p7a_null_noop_s{s}"]["paloma16_final"] for s in range(50, 62)])
    b_ind = np.array([indomain_mean(runs[f"p7a_null_base_s{s}"]) for s in range(50, 62)])
    n_ind = np.array([indomain_mean(runs[f"p7a_null_noop_s{s}"]) for s in range(50, 62)])
    noop_p16 = boot_crn(b_p16, n_p16)
    noop_ind = boot_crn(b_ind, n_ind)

    # Trajectory divergence curve across 5 checkpoints + final for No-Op pairs
    traj_curve = []
    sample_tr = runs["p7a_null_base_s50"]["trajectories"]
    for idx, tinfo in enumerate(sample_tr):
        step = tinfo["step"]
        bs = np.array([runs[f"p7a_null_base_s{s}"]["trajectories"][idx]["paloma16_slice"] for s in range(50, 62)])
        ns = np.array([runs[f"p7a_null_noop_s{s}"]["trajectories"][idx]["paloma16_slice"] for s in range(50, 62)])
        jd = [jl_rel_dist(f"p7a_null_base_s{s}", f"p7a_null_noop_s{s}", f"step_{step}") for s in range(50, 62)]
        jd = [x for x in jd if x is not None]
        traj_curve.append({
            "step": step, "frac": tinfo["frac"], "lr": tinfo["lr"],
            "r_slice": float(np.corrcoef(bs, ns)[0, 1]),
            "diff_sd_slice": float((ns - bs).std(ddof=1)),
            "jl_rel_weight_dist": float(np.mean(jd)) if jd else None,
        })
    jd_f = [jl_rel_dist(f"p7a_null_base_s{s}", f"p7a_null_noop_s{s}", "final") for s in range(50, 62)]
    traj_curve.append({"step": 1526, "frac": 1.0, "r_slice": noop_p16["r"], "diff_sd_slice": noop_p16["diff_sd"], "jl_rel_weight_dist": float(np.mean([x for x in jd_f if x is not None]))})

    # 3) Non-deterministic BF16 single-GPU hardware noise (6 diagonal cells x 2 repeats + deterministic anchor)
    hw_vars_p16, hw_vars_ind = [], []
    hw_jl = []
    for i in range(6):
        v0 = runs[f"p7a_hw_i{i}_d{i}_r0"]["paloma16_final"]
        v1 = runs[f"p7a_hw_i{i}_d{i}_r1"]["paloma16_final"]
        hw_vars_p16.append(((v0 - v1) ** 2) / 2.0)
        i0 = indomain_mean(runs[f"p7a_hw_i{i}_d{i}_r0"])
        i1 = indomain_mean(runs[f"p7a_hw_i{i}_d{i}_r1"])
        hw_vars_ind.append(((i0 - i1) ** 2) / 2.0)
        d_jl = jl_rel_dist(f"p7a_hw_i{i}_d{i}_r0", f"p7a_hw_i{i}_d{i}_r1", "final")
        if d_jl is not None:
            hw_jl.append(d_jl)
    hw_sd_p16 = math.sqrt(float(np.mean(hw_vars_p16)))
    hw_sd_ind = math.sqrt(float(np.mean(hw_vars_ind)))

    # 4) OBE Easy BPB on uploaded Part 7A No-Op & HW checkpoints
    obe = load_obe_runs("p7a_")
    obe_noop_s = [s for s in range(50, 62) if f"p7a_null_base_s{s}" in obe and f"p7a_null_noop_s{s}" in obe]
    obe_noop = boot_crn(
        np.array([obe[f"p7a_null_base_s{s}"]["macro_leaf_bpb"] for s in obe_noop_s]),
        np.array([obe[f"p7a_null_noop_s{s}"]["macro_leaf_bpb"] for s in obe_noop_s]),
    ) if len(obe_noop_s) >= 3 else None

    return {
        "n_runs": len(runs),
        "crossed_6x6_paloma16": p16_6x6,
        "crossed_6x6_paloma14": p14_6x6,
        "crossed_6x6_indomain": ind_6x6,
        "crossed_6x6_pooled16_medians": pooled_16,
        "noop_null_ab_paloma16": noop_p16,
        "noop_null_ab_indomain": noop_ind,
        "noop_null_ab_obe_easy": obe_noop,
        "noop_trajectory_divergence": traj_curve,
        "hw_nondet_bf16": {
            "n_cells": 6, "df": 6,
            "pooled_sd_paloma16": hw_sd_p16,
            "ratio_to_total_seed_sd_p16": hw_sd_p16 / p16_6x6["total_sd"],
            "var_share_of_total_p16": (hw_sd_p16 / p16_6x6["total_sd"]) ** 2,
            "pooled_sd_indomain": hw_sd_ind,
            "ratio_to_total_seed_sd_indomain": hw_sd_ind / ind_6x6["total_sd"],
            "mean_jl_rel_weight_dist": float(np.mean(hw_jl)) if hw_jl else None,
        },
    }


def analyze_part7b50():
    runs = load_p7_runs("p7b50_")
    obe = load_obe_runs("p7b50_")
    arms = ["p7b50_qknorm", "p7b50_beta2_99", "p7b50_slot4555", "p7b50_naive4555"]
    res_p16, res_ind, res_obe, traj = {}, {}, {}, {}

    for arm in arms:
        seeds = sorted(int(k.rsplit("_s", 1)[1]) for k in runs if k.startswith(arm + "_s"))
        b_p16 = np.array([runs[f"p7b50_base_s{s}"]["paloma16_final"] for s in seeds])
        v_p16 = np.array([runs[f"{arm}_s{s}"]["paloma16_final"] for s in seeds])
        res_p16[arm] = boot_crn(b_p16, v_p16)

        b_ind = np.array([indomain_mean(runs[f"p7b50_base_s{s}"]) for s in seeds])
        v_ind = np.array([indomain_mean(runs[f"{arm}_s{s}"]) for s in seeds])
        res_ind[arm] = boot_crn(b_ind, v_ind)

        # Matched s100..s109 head-to-head subset for slot4555 vs naive4555
        if arm == "p7b50_slot4555":
            b10 = np.array([runs[f"p7b50_base_s{s}"]["paloma16_final"] for s in range(100, 110)])
            v10 = np.array([runs[f"{arm}_s{s}"]["paloma16_final"] for s in range(100, 110)])
            res_p16["p7b50_slot4555_matched_s100_109"] = boot_crn(b10, v10)

        # OBE Easy BPB
        o_seeds = [s for s in seeds if f"p7b50_base_s{s}" in obe and f"{arm}_s{s}" in obe]
        if len(o_seeds) >= 3:
            res_obe[arm] = boot_crn(
                np.array([obe[f"p7b50_base_s{s}"]["macro_leaf_bpb"] for s in o_seeds]),
                np.array([obe[f"{arm}_s{s}"]["macro_leaf_bpb"] for s in o_seeds]),
            )

        # Trajectory correlation rho_CRN(t) + JL weight distance
        tlist = []
        sample_tr = runs[f"p7b50_base_s{seeds[0]}"]["trajectories"]
        for idx, tinfo in enumerate(sample_tr):
            step = tinfo["step"]
            bs = np.array([runs[f"p7b50_base_s{s}"]["trajectories"][idx]["paloma16_slice"] for s in seeds])
            vs = np.array([runs[f"{arm}_s{s}"]["trajectories"][idx]["paloma16_slice"] for s in seeds])
            jds = [jl_rel_dist(f"p7b50_base_s{s}", f"{arm}_s{s}", f"step_{step}") for s in seeds]
            jds = [x for x in jds if x is not None]
            tlist.append({
                "step": step, "frac": tinfo["frac"], "lr": tinfo["lr"],
                "r_slice": float(np.corrcoef(bs, vs)[0, 1]),
                "diff_sd_slice": float((vs - bs).std(ddof=1)),
                "jl_rel_weight_dist": float(np.mean(jds)) if jds else None,
            })
        jdf = [jl_rel_dist(f"p7b50_base_s{s}", f"{arm}_s{s}", "final") for s in seeds]
        tlist.append({"step": 1526, "frac": 1.0, "r_slice": res_p16[arm]["r"], "diff_sd_slice": res_p16[arm]["diff_sd"], "jl_rel_weight_dist": float(np.mean([x for x in jdf if x is not None]))})
        traj[arm] = tlist

    return {
        "n_runs": len(runs),
        "n_obe_scored": len(obe),
        "paloma16_crn": res_p16,
        "indomain_paloma_crn": res_ind,
        "obe_easy_crn": res_obe,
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
                np.array([obe[f"p7c_160m_base_s{s}"]["macro_leaf_bpb"] for s in o_seeds]),
                np.array([obe[f"{arm}_s{s}"]["macro_leaf_bpb"] for s in o_seeds]),
            )

        tlist = []
        sample_tr = runs[f"p7c_160m_base_s{seeds[0]}"]["trajectories"]
        for idx, tinfo in enumerate(sample_tr):
            step = tinfo["step"]
            bs = np.array([runs[f"p7c_160m_base_s{s}"]["trajectories"][idx]["paloma16_slice"] for s in seeds])
            vs = np.array([runs[f"{arm}_s{s}"]["trajectories"][idx]["paloma16_slice"] for s in seeds])
            jds = [jl_rel_dist(f"p7c_160m_base_s{s}", f"{arm}_s{s}", f"step_{step}") for s in seeds]
            jds = [x for x in jds if x is not None]
            tlist.append({
                "step": step, "frac": tinfo["frac"], "lr": tinfo["lr"],
                "r_slice": float(np.corrcoef(bs, vs)[0, 1]),
                "diff_sd_slice": float((vs - bs).std(ddof=1)),
                "jl_rel_weight_dist": float(np.mean(jds)) if jds else None,
            })
        jdf = [jl_rel_dist(f"p7c_160m_base_s{s}", f"{arm}_s{s}", "final") for s in seeds]
        tlist.append({"step": 4578, "frac": 1.0, "r_slice": res_p16[arm]["r"], "diff_sd_slice": res_p16[arm]["diff_sd"], "jl_rel_weight_dist": float(np.mean([x for x in jdf if x is not None]))})
        traj[arm] = tlist

    return {
        "n_runs": len(runs),
        "n_obe_scored": len(obe),
        "paloma16_crn": res_p16,
        "indomain_paloma_crn": res_ind,
        "obe_easy_crn": res_obe,
        "trajectories": traj,
    }


def main():
    p7a = analyze_part7a()
    p7b = analyze_part7b50()
    p7c = analyze_part7c()
    res = {"part7a_d512_5component": p7a, "part7b50_d512_crn": p7b, "part7c_160m_scale_bridge": p7c}
    OUT.write_text(json.dumps(res, indent=1))
    print(f"Wrote {OUT}")

    g = p7a["crossed_6x6_paloma16"]
    print(f"\n=== PART 7A (72 d512 runs) ===")
    print(f"  6x6 Paloma-16: mean={g['mean']:.5f} tot_SD={g['total_sd']:.5f} | init={g['share_init']*100:.1f}%(p={g['p_init']:.3f}) data={g['share_data']*100:.1f}%(p={g['p_data']:.4f}) inter={g['share_inter']*100:.1f}%")
    gi = p7a["crossed_6x6_indomain"]
    print(f"  6x6 In-domain: mean={gi['mean']:.5f} tot_SD={gi['total_sd']:.5f} | init={gi['share_init']*100:.1f}% data={gi['share_data']*100:.1f}%(p={gi['p_data']:.4f}) inter={gi['share_inter']*100:.1f}%")
    nn = p7a["noop_null_ab_paloma16"]
    print(f"  No-Op (n=12):  mean_diff={nn['mean_diff']:+.5f} diff_SD={nn['diff_sd']:.5f} r={nn['r']:+.3f} CI={nn['r_ci95']} VRF={nn['var_reduction_factor']:.2f}x |>=0.005|={nn['bar005_rate']*100:.1f}%")
    hw = p7a["hw_nondet_bf16"]
    print(f"  HW nondet(6c): pooled_SD={hw['pooled_sd_paloma16']:.5f} ({hw['ratio_to_total_seed_sd_p16']*100:.1f}% of full seed SD, var_share={hw['var_share_of_total_p16']*100:.1f}%) JL_dist={hw['mean_jl_rel_weight_dist']:.3f}")

    print(f"\n=== PART 7B50 (90 d512 runs: 50/50 vs 45/55, 90 OBE Easy scored) ===")
    for arm, d in p7b["paloma16_crn"].items():
        print(f"  P16 {arm:30s} n={d['n']:2d}: diff={d['mean_diff']:+.5f} sd={d['diff_sd']:.5f} r={d['r']:+.3f} VRF={d['var_reduction_factor']:.2f}x CI={[round(x,2) for x in d['vrf_ci95']]}")
    for arm, d in p7b["obe_easy_crn"].items():
        print(f"  OBE {arm:30s} n={d['n']:2d}: diff={d['mean_diff']:+.5f} sd={d['diff_sd']:.5f} r={d['r']:+.3f} VRF={d['var_reduction_factor']:.2f}x CI={[round(x,2) for x in d['vrf_ci95']]}")

    print(f"\n=== PART 7C (40 Llama-160M/1.2B runs, {p7c['n_obe_scored']} OBE Easy scored) ===")
    for arm, d in p7c["paloma16_crn"].items():
        print(f"  P16 {arm:22s} n={d['n']:2d}: diff={d['mean_diff']:+.5f} sd={d['diff_sd']:.5f} r={d['r']:+.3f} VRF={d['var_reduction_factor']:.2f}x CI={[round(x,2) for x in d['vrf_ci95']]}")
    for arm, d in p7c["indomain_paloma_crn"].items():
        print(f"  IND {arm:22s} n={d['n']:2d}: diff={d['mean_diff']:+.5f} sd={d['diff_sd']:.5f} r={d['r']:+.3f} VRF={d['var_reduction_factor']:.2f}x")
    for arm, d in p7c["obe_easy_crn"].items():
        print(f"  OBE {arm:22s} n={d['n']:2d}: diff={d['mean_diff']:+.5f} sd={d['diff_sd']:.5f} r={d['r']:+.3f} VRF={d['var_reduction_factor']:.2f}x")


if __name__ == "__main__":
    main()
