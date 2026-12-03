import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "marin_mixture_research" / "data" / "hinted-scaling-laws" / "rollouts"
OUT = HERE / "results" / "part6b_cpu_hinted_3way.json"


def three_way_decomp(arr):
    # arr shape: (S, N, K) binary {0, 1}
    S, N, K = arr.shape
    grand = arr.mean()
    s_mean = arr.mean(axis=(1, 2), keepdims=True)
    i_mean = arr.mean(axis=(0, 2), keepdims=True)
    si_mean = arr.mean(axis=2, keepdims=True)

    ss_s = N * K * float(((s_mean - grand) ** 2).sum())
    ss_i = S * K * float(((i_mean - grand) ** 2).sum())
    ss_si = K * float(((si_mean - s_mean - i_mean + grand) ** 2).sum())
    ss_k = float(((arr - si_mean) ** 2).sum())

    ms_s = ss_s / (S - 1)
    ms_i = ss_i / (N - 1)
    ms_si = ss_si / ((S - 1) * (N - 1))
    ms_k = ss_k / (S * N * (K - 1))

    var_k = ms_k
    var_si_raw = (ms_si - ms_k) / K
    var_s_raw = (ms_s - ms_si) / (N * K)
    var_i_raw = (ms_i - ms_si) / (S * K)

    var_si = max(0.0, var_si_raw)
    var_s = max(0.0, var_s_raw)
    var_i = max(0.0, var_i_raw)

    # Variance of one seed's mean over N items and K rollouts:
    # Var(y_bar_s | items fixed) = var_s + var_si/N + var_k/(N*K)
    # Fixed-checkpoint paired diff variance (marin#12657, same N items, 2 fixed checkpoints):
    # Var(Delta_paired) = 2 * (var_si_ckpt / N + var_k / (N * K)) -- here var_si + var_k/K per checkpoint
    # Recipe A/B variance (different seeds): 2 * (var_s + var_si/N + var_k/(N*K))
    k_curve = {}
    for k_val in (1, 2, 4, 8, 16, 32, 64, 1000000):
        lbl = "inf" if k_val > 64 else str(k_val)
        v_recipe_1v1 = 2.0 * (var_s + var_si / N + var_k / (N * k_val))
        v_fixed_paired_1v1 = 2.0 * (var_si / N + var_k / (N * k_val))
        k_curve[lbl] = {
            "recipe_1v1_sd": math.sqrt(max(0.0, v_recipe_1v1)),
            "recipe_mde80": 2.8016 * math.sqrt(max(0.0, v_recipe_1v1)),
            "fixed_ckpt_paired_sd": math.sqrt(max(0.0, v_fixed_paired_1v1)),
            "fixed_ckpt_mde80": 2.8016 * math.sqrt(max(0.0, v_fixed_paired_1v1)),
            "rollout_share_of_recipe_var": (var_k / (N * k_val)) / (var_s + var_si / N + var_k / (N * k_val))
            if (var_s + var_si / N + var_k / (N * k_val)) > 0
            else 0.0,
        }

    # Empirical paired vs unpaired FPR across all C(S,2) seed pairs at K=1, K=8, K=full
    fpr = {}
    for k_sub in (1, 8, K):
        if k_sub > K:
            continue
        sub = arr[:, :, :k_sub].mean(axis=2)  # (S, N)
        unp = pair = tot = 0
        for a in range(S):
            for b in range(a + 1, S):
                d = abs(float(sub[a].mean() - sub[b].mean()))
                seu = math.hypot(float(sub[a].std(ddof=1) / math.sqrt(N)), float(sub[b].std(ddof=1) / math.sqrt(N)))
                sep = float((sub[a] - sub[b]).std(ddof=1) / math.sqrt(N))
                unp += int(seu > 0 and d > 1.96 * seu)
                pair += int(sep > 0 and d > 1.96 * sep)
                tot += 1
        fpr[f"K={k_sub}"] = {"unpaired_fpr": unp / tot, "paired_fpr": pair / tot, "n_pairs": tot}

    return {
        "S": S, "N": N, "K": K,
        "grand_mean": float(grand),
        "seed_means": [float(x) for x in arr.mean(axis=(1, 2))],
        "ms_s": ms_s, "ms_i": ms_i, "ms_si": ms_si, "ms_k": ms_k,
        "var_s_raw": var_s_raw, "var_si_raw": var_si_raw, "var_i_raw": var_i_raw,
        "var_s": var_s, "var_si": var_si, "var_i": var_i, "var_k": var_k,
        "sd_s": math.sqrt(var_s), "sd_si_over_sqrtN": math.sqrt(var_si / N), "sd_k_over_sqrtNK": math.sqrt(var_k / (N * K)),
        "k_curve": k_curve,
        "fpr": fpr,
    }


def load_series(csv_path, hint_filter=None):
    by_model = defaultdict(lambda: defaultdict(dict))
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if hint_filter is not None and r["hint"] != hint_filter:
                continue
            by_model[r["model"]][r["seed"].strip()][int(r["problem_id"])] = [int(c) for c in r["passed"].strip()]
    out = {}
    for m, seeds in sorted(by_model.items()):
        s_keys = sorted(seeds.keys())
        if len(s_keys) < 2:
            continue
        p_keys = sorted(set.intersection(*(set(seeds[s].keys()) for s in s_keys)))
        K = min(len(seeds[s][p]) for s in s_keys for p in p_keys)
        arr = np.array([[seeds[s][p][:K] for p in p_keys] for s in s_keys], dtype=np.float64)
        out[m] = {"seeds": s_keys, "arr": arr}
    return out


def main():
    specs = [
        ("no_hint", DATA / "gsm8k__no_hint.csv", None),
        ("logit_mix@0.7", DATA / "gsm8k__logit_mix.csv", "0.7"),
        ("logit_mix@0.5", DATA / "gsm8k__logit_mix.csv", "0.5"),
        ("mask@0.5", DATA / "gsm8k__mask.csv", "0.5"),
    ]
    res = {}
    for name, path, hf in specs:
        series = load_series(path, hf)
        res[name] = {}
        ms_s_all, ms_si_all, ms_k_all = [], [], []
        ms_s_clean, ms_si_clean, ms_k_clean = [], [], []
        for m, obj in series.items():
            if not m.startswith("delphi_"):
                continue
            d = three_way_decomp(obj["arr"])
            idx_clean = [i for i, s in enumerate(obj["seeds"]) if s in ("42", "62746")]
            if len(idx_clean) == 2:
                d_clean = three_way_decomp(obj["arr"][idx_clean])
                d["same_codebase_42_62746"] = d_clean
                if d_clean["grand_mean"] >= 0.10:
                    ms_s_clean.append(d_clean["ms_s"])
                    ms_si_clean.append(d_clean["ms_si"])
                    ms_k_clean.append(d_clean["ms_k"])
            res[name][m] = d
            if d["grand_mean"] >= 0.10:
                ms_s_all.append(d["ms_s"])
                ms_si_all.append(d["ms_si"])
                ms_k_all.append(d["ms_k"])

        def _pool_block(ms_s_l, ms_si_l, ms_k_l):
            ms_s_p, ms_si_p, ms_k_p = float(np.mean(ms_s_l)), float(np.mean(ms_si_l)), float(np.mean(ms_k_l))
            sample_m = next(iter(res[name].values()))
            N, K = sample_m["N"], sample_m["K"]
            vs = max(0.0, (ms_s_p - ms_si_p) / (N * K))
            vsi = max(0.0, (ms_si_p - ms_k_p) / K)
            vk = ms_k_p
            nk_table = {}
            for N_grid in (128, 256, 512, 1000):
                for K_grid in (1, 4, 8, 16, 64):
                    mde_fixed = 2.8016 * math.sqrt(2.0 * (vsi / N_grid + vk / (N_grid * K_grid)))
                    mde_recipe = 2.8016 * math.sqrt(2.0 * (vs + vsi / N_grid + vk / (N_grid * K_grid)))
                    nk_table[f"N={N_grid},K={K_grid}"] = {"fixed_ckpt_paired_mde80": mde_fixed, "recipe_1v1_mde80": mde_recipe}
            return {
                "n_rungs_ge_10pct": len(ms_s_l),
                "var_s": vs, "var_si": vsi, "var_k": vk,
                "sd_s": math.sqrt(vs), "sd_si_over_sqrtN": math.sqrt(vsi / N), "sd_k_over_sqrtN_K1": math.sqrt(vk / N),
                "k8_rollout_share_of_recipe_var": (vk / (N * 8)) / (vs + vsi / N + vk / (N * 8)) if (vs + vsi / N + vk / (N * 8)) > 0 else 0.0,
                "nk_mde80_table": nk_table,
            }

        if ms_s_all:
            res[name]["pooled_nonfloor_summary"] = _pool_block(ms_s_all, ms_si_all, ms_k_all)
        if ms_s_clean:
            res[name]["pooled_nonfloor_same_codebase_42_62746"] = _pool_block(ms_s_clean, ms_si_clean, ms_k_clean)
    OUT.write_text(json.dumps(res, indent=1))
    print(f"Wrote {OUT}")
    for name in ("no_hint", "logit_mix@0.7", "mask@0.5"):
        print(f"\n=== {name} ===")
        for m in ("delphi_6e20", "delphi_1e21", "delphi_1e22"):
            if m in res[name]:
                d = res[name][m]
                kf = f"K={d['K']}"
                print(
                    f"  {m:12s} mean={d['grand_mean']:.3f} sd_s={d['sd_s']:.4f} "
                    f"sd_si/sqrtN={d['sd_si_over_sqrtN']:.4f} sd_k/sqrt(NK)={d['sd_k_over_sqrtNK']:.4f} "
                    f"| K=1 roll_share={d['k_curve']['1']['rollout_share_of_recipe_var']:.2f} "
                    f"K=8 roll_share={d['k_curve']['8']['rollout_share_of_recipe_var']:.2f} "
                    f"| K=full FPR unp={d['fpr'][kf]['unpaired_fpr']:.2f} pair={d['fpr'][kf]['paired_fpr']:.2f}"
                )
        if "pooled_nonfloor_summary" in res[name]:
            p = res[name]["pooled_nonfloor_summary"]
            print(
                f"  POOLED (n={p['n_rungs_ge_10pct']} rungs >=10%): sd_s={p['sd_s']:.4f}, "
                f"sd_si/sqrt256={p['sd_si_over_sqrtN']:.4f}, sd_k/sqrt256(K=1)={p['sd_k_over_sqrtN_K1']:.4f}"
            )
            for k in ("N=256,K=1", "N=256,K=8", "N=256,K=64", "N=1000,K=1", "N=1000,K=8"):
                t = p["nk_mde80_table"][k]
                print(f"    {k:12s}: fixed_ckpt_MDE80={t['fixed_ckpt_paired_mde80']:.3f}  recipe_1v1_MDE80={t['recipe_1v1_mde80']:.3f}")


if __name__ == "__main__":
    main()
