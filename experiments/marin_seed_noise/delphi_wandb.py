import json
import math
import urllib.request
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
WANDB = "https://api.wandb.ai/graphql"
QUERY_RUN = """query($e:String!,$p:String!,$r:String!){
  project(name:$p,entityName:$e){run(name:$r){id name displayName state config summaryMetrics}}
}"""
QUERY_SEARCH = """query($e:String!,$p:String!,$f:JSONString){
  project(name:$p,entityName:$e){runs(filters:$f,first:30){edges{node{id name displayName state config summaryMetrics}}}}
}"""

SLUGS = [
    ("3e18", 3e18, "isoflop-3e+18-d1024-L11-B8-adamh_scaling_v6"),
    ("9e18", 9e18, "isoflop-9e+18-d1152-L12-B16-adamh_scaling_v6"),
    ("2e19", 1.8e19, "isoflop-2e+19-d1408-L15-B16-adamh_scaling_v6"),
    ("3e19", 3e19, "isoflop-3e+19-d1536-L16-B32-adamh_scaling_v6"),
    ("5e19", 5.3e19, None),
    ("9e19", 9e19, "isoflop-9e+19-d1792-L18-B64-adamh_scaling_v6"),
    ("2e20", 1.8e20, "isoflop-2e+20-d2048-L21-B64-adamh_scaling_v6"),
    ("3e20", 3e20, "isoflop-3e+20-d2304-L23-B128-adamh_scaling_v6"),
    ("6e20", 5.5e20, None),
]
MIXED_SLUGS = [s for s, _, orig in SLUGS if orig is not None]


def gql(query, variables):
    body = json.dumps({"query": query, "variables": variables}).encode()
    req = urllib.request.Request(WANDB, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def parse_run(node):
    cfg = json.loads(node["config"]) if node.get("config") else {}
    sm = json.loads(node["summaryMetrics"]) if node.get("summaryMetrics") else {}
    tr = (cfg.get("trainer") or {}).get("value") or {}
    ds = (cfg.get("data_seed") or {}).get("value")
    evals = {k: float(v) for k, v in sm.items() if k.startswith("eval/") and isinstance(v, (int, float)) and math.isfinite(v)}
    return {
        "id": node["id"],
        "name": node["name"],
        "display_name": node.get("displayName"),
        "state": node["state"],
        "seed": tr.get("seed"),
        "data_seed": ds,
        "eval": evals,
    }


def fetch_run(run_id):
    d = gql(QUERY_RUN, {"e": "marin-community", "p": "marin", "r": run_id})
    node = (d.get("data") or {}).get("project", {}).get("run")
    if not node:
        raise RuntimeError(f"missing W&B run {run_id}")
    return parse_run(node)


def fetch_optimal_1e21_1e22():
    flt = json.dumps({"displayName": {"$regex": "adamh-scaling-ladder-nemotron-optimal-1e\\+2[12]-v5"}})
    d = gql(QUERY_SEARCH, {"e": "marin-community", "p": "marin", "f": flt})
    out = {"1e21": {}, "1e22": {}}
    for edge in d["data"]["project"]["runs"]["edges"]:
        n = edge["node"]
        if n["state"] != "finished":
            continue
        r = parse_run(n)
        dn = r["display_name"] or r["name"]
        budget = "1e21" if "1e+21" in dn else ("1e22" if "1e+22" in dn else None)
        if budget and r["seed"] in (0, 42, 62746):
            out[budget]["0" if r["seed"] == 0 else str(r["seed"])] = r
    return out


def subset_cov_decomp(rungs, slugs, seed_keys, paloma_subs, normalize_per_rung=False):
    cov_sum = np.zeros((len(paloma_subs), len(paloma_subs)))
    used = []
    per_rung_macro_var = {}
    for slug in slugs:
        seeds = rungs[slug]["seeds"]
        if not all(sk in seeds for sk in seed_keys):
            continue
        if not all(all(k in seeds[sk]["eval"] for k in paloma_subs) for sk in seed_keys):
            continue
        mat = np.array([[seeds[sk]["eval"][k] for sk in seed_keys] for k in paloma_subs])  # (16, k)
        c = np.cov(mat, ddof=1)
        mv = float(c.sum() / (len(paloma_subs) ** 2))
        per_rung_macro_var[slug] = mv
        if normalize_per_rung and mv > 0:
            c = c / mv
        cov_sum += c
        used.append(slug)
    cov = cov_sum / len(used)
    macro_var = float(cov.sum() / (len(paloma_subs) ** 2))
    keep_idx = [i for i, k in enumerate(paloma_subs) if "/ptb/" not in k and "/wikitext_103/" not in k]
    var_14 = float(cov[np.ix_(keep_idx, keep_idx)].sum() / (len(keep_idx) ** 2))
    by_sub = {
        k.replace("eval/paloma/", "").replace("/loss", ""): {
            "sd": float(math.sqrt(max(cov[i, i], 0.0))),
            "cov_share_of_macro_var": float(cov[i].sum() / cov.sum()),
        }
        for i, k in enumerate(paloma_subs)
    }
    return {
        "n_rungs": len(used),
        "rungs": used,
        "seed_keys": list(seed_keys),
        "normalized_per_rung": normalize_per_rung,
        "pooled_macro_16_sd": float(math.sqrt(max(macro_var, 0.0))),
        "pooled_macro_14_sd": float(math.sqrt(max(var_14, 0.0))),
        "sd_reduction_pct": float(100.0 * (1.0 - math.sqrt(var_14 / macro_var))),
        "ptb_share": by_sub["ptb"]["cov_share_of_macro_var"],
        "ptb_plus_wikitext103_share": by_sub["ptb"]["cov_share_of_macro_var"] + by_sub["wikitext_103"]["cov_share_of_macro_var"],
        "per_rung_var_share": {s: float(v / sum(per_rung_macro_var.values())) for s, v in per_rung_macro_var.items()},
        "top_5_subsets": dict(sorted(by_sub.items(), key=lambda kv: -kv[1]["cov_share_of_macro_var"])[:5]),
    }


def corr_with_ci(x, y):
    rho, pv = stats.spearmanr(x, y)
    r, pvr = stats.pearsonr(x, y)
    n = len(x)
    # Fisher-z 95% CI on Pearson r (and approximate on Spearman rho)
    def fz_ci(val):
        val = max(-0.999, min(0.999, float(val)))
        z = math.atanh(val)
        se = 1.0 / math.sqrt(max(1, n - 3))
        return [float(math.tanh(z - 1.96 * se)), float(math.tanh(z + 1.96 * se))]
    return {
        "n": n,
        "spearman": float(rho),
        "spearman_p": float(pv),
        "spearman_ci95_approx": fz_ci(rho),
        "pearson": float(r),
        "pearson_p": float(pvr),
        "pearson_ci95": fz_ci(r),
    }


def main():
    rungs = {}
    controls = {}
    for slug, flops, orig_id in SLUGS:
        rungs[slug] = {"flops": flops, "mixed_codebase": orig_id is not None, "seeds": {}}
        if orig_id:
            rungs[slug]["seeds"]["0"] = fetch_run(orig_id)
        else:
            rungs[slug]["seeds"]["0"] = fetch_run(f"delphi-seed-repeats-{slug}-seed0-2026.09.22")
        for s in (42, 62746):
            rungs[slug]["seeds"][str(s)] = fetch_run(f"delphi-seed-repeats-{slug}-seed{s}-2026.09.22")
    for slug in ("3e18", "9e18"):
        controls[slug] = fetch_run(f"delphi-seed-repeats-{slug}-seed0-2026.09.22")

    opt = fetch_optimal_1e21_1e22()
    rungs["1e21"] = {"flops": 9.39e20, "mixed_codebase": True, "seeds": opt["1e21"]}
    rungs["1e22"] = {"flops": 9.35e21, "mixed_codebase": False, "seeds": opt["1e22"]}

    paloma_subs = sorted(k for k in rungs["6e20"]["seeds"]["0"]["eval"] if k.startswith("eval/paloma/") and k.endswith("/loss"))
    paloma_14 = [k for k in paloma_subs if "/ptb/" not in k and "/wikitext_103/" not in k]

    # Hinted GSM8K seed SDs (committed files)
    f_gsm = json.loads((HERE / "forecasts" / "delphi_gsm8k.json").read_text())
    r_gsm = json.loads((HERE / "results" / "delphi_gsm8k.json").read_text())
    gsm_sd = {}
    for metric in ("logit_mix@0.7", "mask@0.5", "logit_mix@0.5", "logit_mix@1", "no_hint"):
        gsm_sd[metric] = {row["rung"]: math.sqrt(max(row["s2"] - row["v"], 0.0)) for row in f_gsm[metric]["fit_rows"]}
        for b in ("1e21", "1e22"):
            gsm_sd[metric][b] = r_gsm[metric][b]["obs_seed_sd"][0]

    # Per-rung stats: BOTH same-codebase (42 vs 62746) AND mixed 3-seed (0, 42, 62746)
    all_slugs = [s for s, _, _ in SLUGS] + ["1e21", "1e22"]
    summary = {}
    mixed_bias = {"paloma_16": [], "paloma_14": [], "uncheatable": []}
    for slug in all_slugs:
        info = rungs[slug]
        seeds = info["seeds"]
        def mval(sk, keys):
            return float(np.mean([seeds[sk]["eval"][k] for k in keys]))
        p16 = [seeds[s]["eval"]["eval/paloma/macro_loss"] for s in ("0", "42", "62746")]
        p14 = [mval(s, paloma_14) for s in ("0", "42", "62746")]
        unch = [seeds[s]["eval"]["eval/uncheatable_eval/macro_bpb"] for s in ("0", "42", "62746")]
        if slug in MIXED_SLUGS:
            mixed_bias["paloma_16"].append(p16[0] - 0.5 * (p16[1] + p16[2]))
            mixed_bias["paloma_14"].append(p14[0] - 0.5 * (p14[1] + p14[2]))
            mixed_bias["uncheatable"].append(unch[0] - 0.5 * (unch[1] + unch[2]))
        summary[slug] = {
            "flops": info["flops"],
            "mixed_codebase": info["mixed_codebase"],
            "paloma_16": {"values": p16, "sd_3seed": float(np.std(p16, ddof=1)), "sd_42_62746": float(np.std(p16[1:], ddof=1))},
            "paloma_14": {"values": p14, "sd_3seed": float(np.std(p14, ddof=1)), "sd_42_62746": float(np.std(p14[1:], ddof=1))},
            "uncheatable": {"values": unch, "sd_3seed": float(np.std(unch, ddof=1)), "sd_42_62746": float(np.std(unch[1:], ddof=1))},
            "hinted_gsm8k_sd": {m: gsm_sd[m][slug] for m in gsm_sd},
        }

    # Same-seed control drift at 3e18 and 9e18
    drift = {}
    for slug in ("3e18", "9e18"):
        orig = rungs[slug]["seeds"]["0"]["eval"]
        ctrl = controls[slug]["eval"]
        s42 = rungs[slug]["seeds"]["42"]["eval"]
        s62 = rungs[slug]["seeds"]["62746"]["eval"]
        drift[slug] = {}
        for k, label in [
            ("eval/paloma/macro_loss", "paloma_16"),
            ("eval/uncheatable_eval/macro_bpb", "uncheatable"),
            ("eval/paloma/ptb/loss", "paloma_ptb"),
        ]:
            o, c, a, b = orig[k], ctrl[k], s42[k], s62[k]
            drift[slug][label] = {
                "orig_seed0": o,
                "rerun_seed0": c,
                "drift_rerun_minus_orig": c - o,
                "sd_with_orig_seed0": float(np.std([o, a, b], ddof=1)),
                "sd_with_rerun_seed0": float(np.std([c, a, b], ddof=1)),
                "sd_42_62746": float(np.std([a, b], ddof=1)),
            }

    # Codebase drift summary on the 7 mixed rungs
    v_mixed_3 = float(np.mean([summary[s]["paloma_16"]["sd_3seed"] ** 2 for s in MIXED_SLUGS]))
    v_mixed_2 = float(np.mean([summary[s]["paloma_16"]["sd_42_62746"] ** 2 for s in MIXED_SLUGS]))
    codebase_drift_audit = {
        "mixed_rungs": MIXED_SLUGS,
        "mixed_7rung_pooled_sd_3seed": math.sqrt(v_mixed_3),
        "mixed_7rung_pooled_sd_same_codebase_42_62746": math.sqrt(v_mixed_2),
        "drift_share_of_mixed_variance": float(1.0 - v_mixed_2 / v_mixed_3),
        "orig_seed0_minus_mean_42_62746": {
            k: {
                "values": vals,
                "n_negative": int(sum(v < 0 for v in vals)),
                "sign_test_p_two_sided": float(stats.binomtest(sum(v < 0 for v in vals), len(vals), 0.5).pvalue),
            }
            for k, vals in mixed_bias.items()
        },
    }

    # Build clean same-codebase 3-seed subset (3e18/9e18 using rerun seed0, plus 5e19, 6e20, 1e22)
    clean_rungs_copy = {s: {"seeds": dict(rungs[s]["seeds"])} for s in all_slugs}
    for s in ("3e18", "9e18"):
        clean_rungs_copy[s]["seeds"]["0"] = controls[s]

    decomp = {
        "primary_same_codebase_42_62746_raw": subset_cov_decomp(rungs, all_slugs, ("42", "62746"), paloma_subs, normalize_per_rung=False),
        "primary_same_codebase_42_62746_per_rung_norm": subset_cov_decomp(rungs, all_slugs, ("42", "62746"), paloma_subs, normalize_per_rung=True),
        "clean_5rung_3seed_same_codebase_raw": subset_cov_decomp(clean_rungs_copy, ["3e18", "9e18", "5e19", "6e20", "1e22"], ("0", "42", "62746"), paloma_subs, normalize_per_rung=False),
        "mixed_11rung_3seed_contaminated_raw": subset_cov_decomp(rungs, all_slugs, ("0", "42", "62746"), paloma_subs, normalize_per_rung=False),
        "mixed_11rung_3seed_per_rung_norm": subset_cov_decomp(rungs, all_slugs, ("0", "42", "62746"), paloma_subs, normalize_per_rung=True),
    }

    # Scale trends: primary same-codebase (42 vs 62746) vs contaminated 3-seed
    logc = [math.log10(summary[s]["flops"]) for s in all_slugs]
    scale_trends = {
        "primary_same_codebase_42_62746": {
            "paloma_16_vs_logC": corr_with_ci(logc, [summary[s]["paloma_16"]["sd_42_62746"] for s in all_slugs]),
            "paloma_14_vs_logC": corr_with_ci(logc, [summary[s]["paloma_14"]["sd_42_62746"] for s in all_slugs]),
            "uncheatable_vs_logC": corr_with_ci(logc, [summary[s]["uncheatable"]["sd_42_62746"] for s in all_slugs]),
        },
        "mixed_3seed_contaminated": {
            "paloma_16_vs_logC": corr_with_ci(logc, [summary[s]["paloma_16"]["sd_3seed"] for s in all_slugs]),
            "paloma_14_vs_logC": corr_with_ci(logc, [summary[s]["paloma_14"]["sd_3seed"] for s in all_slugs]),
            "uncheatable_vs_logC": corr_with_ci(logc, [summary[s]["uncheatable"]["sd_3seed"] for s in all_slugs]),
        },
    }

    # Loss SD vs Hinted GSM8K SD (report BOTH same-codebase 42-vs-62746 and mixed 3-seed, with CIs)
    p16_2 = [summary[s]["paloma_16"]["sd_42_62746"] for s in all_slugs]
    p14_2 = [summary[s]["paloma_14"]["sd_42_62746"] for s in all_slugs]
    u_2 = [summary[s]["uncheatable"]["sd_42_62746"] for s in all_slugs]
    p16_3 = [summary[s]["paloma_16"]["sd_3seed"] for s in all_slugs]
    loss_vs_gsm = {}
    for m in ("logit_mix@0.7", "mask@0.5", "logit_mix@0.5", "logit_mix@1", "no_hint"):
        gs = [summary[s]["hinted_gsm8k_sd"][m] for s in all_slugs]
        loss_vs_gsm[m] = {
            "same_codebase_paloma16_vs_gsm": corr_with_ci(p16_2, gs),
            "same_codebase_paloma14_vs_gsm": corr_with_ci(p14_2, gs),
            "same_codebase_unch_vs_gsm": corr_with_ci(u_2, gs),
            "mixed_3seed_paloma16_vs_gsm": corr_with_ci(p16_3, gs),
            "logC_vs_gsm": corr_with_ci(logc, gs),
        }

    res = {
        "rungs": summary,
        "same_seed_control_drift": drift,
        "codebase_drift_audit": codebase_drift_audit,
        "paloma_subset_decomposition": decomp,
        "scale_trends": scale_trends,
        "loss_sd_vs_hinted_gsm8k_sd": loss_vs_gsm,
        "raw_configs": {
            slug: {
                s: {
                    "id": info["seeds"][s]["id"],
                    "name": info["seeds"][s]["name"],
                    "seed": info["seeds"][s]["seed"],
                    "data_seed": info["seeds"][s]["data_seed"],
                    "state": info["seeds"][s]["state"],
                }
                for s in sorted(info["seeds"])
            }
            for slug, info in rungs.items()
        },
    }
    (HERE / "results" / "delphi_wandb.json").write_text(json.dumps(res, indent=1))

    print("=== CODEBASE DRIFT AUDIT (7 mixed rungs) ===")
    print(json.dumps(codebase_drift_audit, indent=1))
    print("=== PALOMA SUBSET DECOMPOSITION (same-codebase 42 vs 62746) ===")
    for k in ("primary_same_codebase_42_62746_raw", "primary_same_codebase_42_62746_per_rung_norm", "clean_5rung_3seed_same_codebase_raw"):
        d = decomp[k]
        print(f"  {k:46s} pal16={d['pooled_macro_16_sd']:.5f} pal14={d['pooled_macro_14_sd']:.5f} (-{d['sd_reduction_pct']:.1f}%) ptb={d['ptb_share']:.3f} ptb+wt={d['ptb_plus_wikitext103_share']:.3f}")
    print("=== SCALE TRENDS (same-codebase 42 vs 62746) ===")
    for k, v in scale_trends["primary_same_codebase_42_62746"].items():
        print(f"  {k:22s} rho={v['spearman']:+.3f} (p={v['spearman_p']:.3f}, CI95={v['spearman_ci95_approx']})")
    print("=== LOSS SD vs HINTED GSM8K (same-codebase 42 vs 62746, note n=11 wide CIs) ===")
    for m in ("logit_mix@0.7", "mask@0.5", "logit_mix@0.5"):
        v = loss_vs_gsm[m]["same_codebase_paloma16_vs_gsm"]
        print(f"  {m:15s} rho={v['spearman']:+.3f} (p={v['spearman_p']:.3f}, CI95={v['spearman_ci95_approx']})")


if __name__ == "__main__":
    main()
