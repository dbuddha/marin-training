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
        "git_commit": (cfg.get("_wandb") or {}).get("value", {}).get("e"),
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
        if "1e+21" in dn:
            budget = "1e21"
        elif "1e+22" in dn:
            budget = "1e22"
        else:
            continue
        seed = r["seed"]
        if seed in (0, 42, 62746):
            key = "0" if seed == 0 else str(seed)
            out[budget][key] = r
    return out


def main():
    rungs = {}
    controls = {}
    for slug, flops, orig_id in SLUGS:
        rungs[slug] = {"flops": flops, "seeds": {}}
        if orig_id:
            rungs[slug]["seeds"]["0"] = fetch_run(orig_id)
        else:
            rungs[slug]["seeds"]["0"] = fetch_run(f"delphi-seed-repeats-{slug}-seed0-2026.09.22")
        for s in (42, 62746):
            rungs[slug]["seeds"][str(s)] = fetch_run(f"delphi-seed-repeats-{slug}-seed{s}-2026.09.22")
    for slug in ("3e18", "9e18"):
        controls[slug] = fetch_run(f"delphi-seed-repeats-{slug}-seed0-2026.09.22")

    opt = fetch_optimal_1e21_1e22()
    rungs["1e21"] = {"flops": 9.39e20, "seeds": opt["1e21"]}
    rungs["1e22"] = {"flops": 9.35e21, "seeds": opt["1e22"]}

    # Verify all 11 rungs have 3 seeds
    for slug, info in rungs.items():
        got = sorted(info["seeds"])
        print(f"{slug:5s} seeds={got} data_seeds={[info['seeds'][s]['data_seed'] for s in got]} paloma={[round(info['seeds'][s]['eval'].get('eval/paloma/macro_loss', float('nan')), 5) for s in got]}")

    # Compute seed SD across all 11 rungs for Paloma macro, Paloma-14 (no ptb/wikitext_103), Uncheatable macro
    paloma_subs = sorted(
        k for k in rungs["6e20"]["seeds"]["0"]["eval"]
        if k.startswith("eval/paloma/") and k.endswith("/loss")
    )
    paloma_14 = [k for k in paloma_subs if "/ptb/" not in k and "/wikitext_103/" not in k]
    unch_subs = sorted(
        k for k in rungs["6e20"]["seeds"]["0"]["eval"]
        if k.startswith("eval/uncheatable_eval/") and k.endswith("/bpb")
    )

    # Load hinted GSM8K seed SDs (9 fit rungs from forecasts/delphi_gsm8k.json + 1e21/1e22 from results/delphi_gsm8k.json)
    f_gsm = json.loads((HERE / "forecasts" / "delphi_gsm8k.json").read_text())
    r_gsm = json.loads((HERE / "results" / "delphi_gsm8k.json").read_text())

    gsm_sd = {}
    gsm_mean = {}
    for metric in ("logit_mix@0.7", "mask@0.5", "logit_mix@0.5", "logit_mix@1", "no_hint"):
        gsm_sd[metric] = {}
        gsm_mean[metric] = {}
        for row in f_gsm[metric]["fit_rows"]:
            sd = math.sqrt(max(row["s2"] - row["v"], 0.0))
            gsm_sd[metric][row["rung"]] = sd
            gsm_mean[metric][row["rung"]] = row["mean"]
        for b in ("1e21", "1e22"):
            gsm_sd[metric][b] = r_gsm[metric][b]["obs_seed_sd"][0]
            gsm_mean[metric][b] = r_gsm[metric][b]["mean"][0]

    # Per-rung summary
    summary = {}
    for slug, info in rungs.items():
        seeds = info["seeds"]
        if len(seeds) != 3:
            continue
        def vals(key):
            return [seeds[s]["eval"].get(key) for s in ("0", "42", "62746")]
        def mean_of(keys):
            out = []
            for s in ("0", "42", "62746"):
                vs = [seeds[s]["eval"][k] for k in keys if k in seeds[s]["eval"]]
                out.append(float(np.mean(vs)) if len(vs) == len(keys) else math.nan)
            return out

        p_macro = vals("eval/paloma/macro_loss")
        p_14 = mean_of(paloma_14)
        p_ptb = vals("eval/paloma/ptb/loss")
        p_wt = vals("eval/paloma/wikitext_103/loss")
        u_macro = vals("eval/uncheatable_eval/macro_bpb")

        def sd_of(xs):
            return float(np.std(xs, ddof=1)) if all(x is not None and math.isfinite(x) for x in xs) else None

        summary[slug] = {
            "flops": info["flops"],
            "paloma_macro_loss": {"values": p_macro, "mean": float(np.mean(p_macro)), "sd": sd_of(p_macro)},
            "paloma_14_loss": {"values": p_14, "mean": float(np.mean(p_14)), "sd": sd_of(p_14)},
            "paloma_ptb_loss": {"values": p_ptb, "sd": sd_of(p_ptb)},
            "paloma_wikitext103_loss": {"values": p_wt, "sd": sd_of(p_wt)},
            "uncheatable_macro_bpb": {"values": u_macro, "sd": sd_of(u_macro)},
            "hinted_gsm8k_sd": {m: gsm_sd[m].get(slug) for m in gsm_sd},
            "hinted_gsm8k_mean": {m: gsm_mean[m].get(slug) for m in gsm_mean},
        }

    # Same-seed control drift at 3e18 and 9e18 (and 3-seed SD using the control rerun as seed 0)
    drift = {}
    for slug in ("3e18", "9e18"):
        orig = rungs[slug]["seeds"]["0"]["eval"]
        ctrl = controls[slug]["eval"]
        s42 = rungs[slug]["seeds"]["42"]["eval"]
        s62 = rungs[slug]["seeds"]["62746"]["eval"]
        drift[slug] = {}
        for k, label in [
            ("eval/paloma/macro_loss", "paloma_macro_loss"),
            ("eval/uncheatable_eval/macro_bpb", "uncheatable_macro_bpb"),
            ("eval/paloma/ptb/loss", "paloma_ptb_loss"),
        ]:
            o, c, a, b = orig.get(k), ctrl.get(k), s42.get(k), s62.get(k)
            if all(v is not None for v in (o, c, a, b)):
                drift[slug][label] = {
                    "orig_seed0": o,
                    "rerun_seed0": c,
                    "drift_rerun_minus_orig": c - o,
                    "sd_with_orig_seed0": float(np.std([o, a, b], ddof=1)),
                    "sd_with_rerun_seed0": float(np.std([c, a, b], ddof=1)),
                    "sd_seeds_42_62746": float(np.std([a, b], ddof=1)),
                }

    # Paloma subset covariance share across all 11 rungs (pooled within-rung centered variances & covariances)
    sub_centered = {k: [] for k in paloma_subs}
    valid_rungs_all_subs = []
    for slug, info in rungs.items():
        if len(info["seeds"]) != 3:
            continue
        if all(all(k in info["seeds"][s]["eval"] for k in paloma_subs) for s in ("0", "42", "62746")):
            valid_rungs_all_subs.append(slug)
            for k in paloma_subs:
                xs = np.array([info["seeds"][s]["eval"][k] for s in ("0", "42", "62746")])
                sub_centered[k].extend((xs - xs.mean()).tolist())

    mat = np.array([sub_centered[k] for k in paloma_subs])  # (16, 3*R)
    # Using ddof adjustment: each rung has 2 df, so divide sum of products by 2*R
    dof = 2 * len(valid_rungs_all_subs)
    cov = (mat @ mat.T) / dof
    macro_var = cov.sum() / (len(paloma_subs) ** 2)
    # Contribution of each subset i to Var(mean) = sum_j cov[i, j] / M^2
    contrib = {
        k.replace("eval/paloma/", "").replace("/loss", ""): {
            "sd": float(math.sqrt(cov[i, i])),
            "cov_share_of_macro_var": float(cov[i].sum() / cov.sum()),
        }
        for i, k in enumerate(paloma_subs)
    }
    keep_idx = [i for i, k in enumerate(paloma_subs) if "/ptb/" not in k and "/wikitext_103/" not in k]
    var_14 = cov[np.ix_(keep_idx, keep_idx)].sum() / (len(keep_idx) ** 2)

    # Also compute pooled SD using ONLY same-codebase pairs (42 vs 62746 on all 9 #10555 rungs + 1e21/1e22)
    # to check if seed-0 code drift inflated the 11-rung Paloma SD
    pair_42_62 = {}
    for slug, info in rungs.items():
        if "42" in info["seeds"] and "62746" in info["seeds"]:
            a = info["seeds"]["42"]["eval"].get("eval/paloma/macro_loss")
            b = info["seeds"]["62746"]["eval"].get("eval/paloma/macro_loss")
            if a is not None and b is not None:
                pair_42_62[slug] = abs(a - b) / math.sqrt(2)

    # Fit Paloma macro loss SD across 3e18..6e20 (9 rungs) and check 1e21, 1e22 + correlate with hinted GSM8K SD
    fit_slugs = [s for s, _, _ in SLUGS]
    all_slugs = [s for s in (*fit_slugs, "1e21", "1e22") if s in summary]
    p_sds_all = [summary[s]["paloma_macro_loss"]["sd"] for s in all_slugs]
    p14_sds_all = [summary[s]["paloma_14_loss"]["sd"] for s in all_slugs]
    u_sds_all = [summary[s]["uncheatable_macro_bpb"]["sd"] for s in all_slugs]
    logc_all = [math.log10(summary[s]["flops"]) for s in all_slugs]

    corr_loss_vs_gsm = {}
    for m in ("logit_mix@0.7", "mask@0.5", "logit_mix@0.5", "logit_mix@1", "no_hint"):
        gs = [summary[s]["hinted_gsm8k_sd"][m] for s in all_slugs]
        rho_p, pv_p = stats.spearmanr(p_sds_all, gs)
        r_p, pvr_p = stats.pearsonr(p_sds_all, gs)
        rho_u, pv_u = stats.spearmanr(u_sds_all, gs)
        rho_c, pv_c = stats.spearmanr(logc_all, gs)
        corr_loss_vs_gsm[m] = {
            "spearman_paloma_sd_vs_gsm_sd": [float(rho_p), float(pv_p)],
            "pearson_paloma_sd_vs_gsm_sd": [float(r_p), float(pvr_p)],
            "spearman_unch_sd_vs_gsm_sd": [float(rho_u), float(pv_u)],
            "spearman_logC_vs_gsm_sd": [float(rho_c), float(pv_c)],
        }

    # Check Paloma SD trend across compute (3e18..1e22)
    rho_pc, pv_pc = stats.spearmanr(logc_all, p_sds_all)
    rho_p14c, pv_p14c = stats.spearmanr(logc_all, p14_sds_all)
    rho_uc, pv_uc = stats.spearmanr(logc_all, u_sds_all)

    # Pooled SDs (fit 9 rungs vs held-out 1e21, 1e22)
    fit_p_vars = [summary[s]["paloma_macro_loss"]["sd"] ** 2 for s in fit_slugs]
    fit_p14_vars = [summary[s]["paloma_14_loss"]["sd"] ** 2 for s in fit_slugs]
    fit_u_vars = [summary[s]["uncheatable_macro_bpb"]["sd"] ** 2 for s in fit_slugs]

    res = {
        "rungs": summary,
        "same_seed_control_drift": drift,
        "pair_42_62746_paloma_sd": pair_42_62,
        "paloma_subset_decomposition": {
            "n_rungs": len(valid_rungs_all_subs),
            "rungs_used": valid_rungs_all_subs,
            "pooled_macro_16_sd": float(math.sqrt(macro_var)),
            "pooled_macro_14_sd": float(math.sqrt(var_14)),
            "sd_reduction_pct": float(100 * (1 - math.sqrt(var_14 / macro_var))),
            "ptb_plus_wikitext103_cov_share": float(
                contrib["ptb"]["cov_share_of_macro_var"] + contrib["wikitext_103"]["cov_share_of_macro_var"]
            ),
            "by_subset": dict(sorted(contrib.items(), key=lambda kv: -kv[1]["cov_share_of_macro_var"])),
        },
        "scale_trends": {
            "paloma_16_sd_vs_logC": [float(rho_pc), float(pv_pc)],
            "paloma_14_sd_vs_logC": [float(rho_p14c), float(pv_p14c)],
            "uncheatable_sd_vs_logC": [float(rho_uc), float(pv_uc)],
            "fit_9rung_pooled_paloma_16_sd": float(math.sqrt(np.mean(fit_p_vars))),
            "fit_9rung_pooled_paloma_14_sd": float(math.sqrt(np.mean(fit_p14_vars))),
            "fit_9rung_pooled_uncheatable_sd": float(math.sqrt(np.mean(fit_u_vars))),
            "pooled_42_vs_62746_paloma_16_sd": float(math.sqrt(np.mean([v ** 2 for v in pair_42_62.values()]))),
        },
        "loss_sd_vs_hinted_gsm8k_sd": corr_loss_vs_gsm,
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

    out_path = HERE / "results" / "delphi_wandb.json"
    out_path.write_text(json.dumps(res, indent=1))
    print("\n=== SUMMARY ===")
    print("Pooled 11-rung Paloma-16 SD:", round(res["paloma_subset_decomposition"]["pooled_macro_16_sd"], 5),
          "Paloma-14 SD:", round(res["paloma_subset_decomposition"]["pooled_macro_14_sd"], 5),
          f"(-{res['paloma_subset_decomposition']['sd_reduction_pct']:.1f}%)")
    print("ptb + wikitext_103 share of Paloma-16 variance:", round(res["paloma_subset_decomposition"]["ptb_plus_wikitext103_cov_share"], 3))
    print("Top 5 Paloma variance contributors:", list(res["paloma_subset_decomposition"]["by_subset"].items())[:5])
    print("Pooled 42-vs-62746 (same codebase) Paloma-16 SD:", round(res["scale_trends"]["pooled_42_vs_62746_paloma_16_sd"], 5))
    print("Scale trends (Spearman vs logC):", res["scale_trends"]["paloma_16_sd_vs_logC"],
          "14-sub:", res["scale_trends"]["paloma_14_sd_vs_logC"],
          "unch:", res["scale_trends"]["uncheatable_sd_vs_logC"])
    print("Control drift:", json.dumps(drift, indent=2))
    print("Loss SD vs Hinted GSM8K SD:", json.dumps(corr_loss_vs_gsm, indent=2))


if __name__ == "__main__":
    main()
