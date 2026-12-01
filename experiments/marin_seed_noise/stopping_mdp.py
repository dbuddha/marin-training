import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

from select_evals import runs as dd_runs, table as dd_table

HERE = Path(__file__).resolve().parent


def solve_stopping_mdp(prior_tau, obs_sigma_pair, max_k=3, seed_cost=0.02, grid_n=401):
    """Exact backward DP for Bayesian Normal-Normal sequential seed stopping.

    Latent small-rung true gap delta ~ N(0, prior_tau^2).
    Each extra seed pair observes d_t ~ N(delta, obs_sigma_pair^2), where obs_sigma_pair = sqrt(2) * sigma_seed.
    State after k pairs: (k, mu_k) since posterior variance v_k = 1 / (1/tau^2 + k/sigma_pair^2) is deterministic in k.
    Action at state (k, mu_k):
      - stop & pick sign(mu_k): expected 0-1 error risk = Phi(-|mu_k| / sqrt(v_k))
      - buy 1 more seed pair (if k < max_k): cost = seed_cost + E[V_{k+1}(mu_{k+1})]
    where mu_{k+1} | (k, mu_k) ~ N(mu_k, v_k - v_{k+1}).
    Returns optimal |mu_k| stopping thresholds tau_stop[k] for k=1..max_k-1.
    """
    tau2 = prior_tau ** 2
    s2 = obs_sigma_pair ** 2
    vs = [1.0 / (1.0 / tau2 + k / s2) for k in range(max_k + 1)]
    bound = 6.0 * prior_tau
    grid = np.linspace(-bound, bound, grid_n)

    # Terminal value at k = max_k: Bayes 0-1 risk
    V = stats.norm.cdf(-np.abs(grid) / math.sqrt(vs[max_k]))
    thresholds = {}

    # Gauss-Hermite quadrature for exact expectation over next posterior mean
    gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
    gh_z = math.sqrt(2.0) * gh_x
    gh_p = gh_w / math.sqrt(math.pi)

    for k in range(max_k - 1, 0, -1):
        step_sd = math.sqrt(max(vs[k] - vs[k + 1], 1e-18))
        # Next posterior mean matrix: (grid_n, 31)
        next_mu = grid[:, None] + step_sd * gh_z[None, :]
        next_V = np.interp(next_mu, grid, V)
        cont_val = seed_cost + (next_V @ gh_p)
        stop_val = stats.norm.cdf(-np.abs(grid) / math.sqrt(vs[k]))
        V = np.minimum(stop_val, cont_val)
        # Find positive threshold where stop_val <= cont_val
        pos = grid >= 0
        g_pos = grid[pos]
        s_pos = stop_val[pos]
        c_pos = cont_val[pos]
        buy_mask = c_pos < s_pos
        thresholds[k] = float(g_pos[buy_mask].max()) if buy_mask.any() else 0.0
    return thresholds, vs


def evaluate_on_datadecide():
    r = dd_runs()
    recipes = sorted({k[0] for k in r})
    # Fit prior_tau and sigma_seed ONLY on 150M (no leakage from 300M or 1B!)
    t150 = dd_table(r, "150M", "macro/acc")
    means_150 = [float(np.mean([y for _, y, _ in t150[rec]])) for rec in recipes]
    sig2_150 = float(np.mean([np.var([y for _, y, _ in t150[rec]], ddof=1) for rec in recipes]))
    # Pairwise true gap variance = 2 * (Var(means) - sig2 / 3)
    var_true_rec = max(float(np.var(means_150, ddof=1)) - sig2_150 / 3.0, 1e-8)
    prior_tau = math.sqrt(2.0 * var_true_rec)
    obs_sigma_pair = math.sqrt(2.0 * sig2_150)

    t300 = dd_table(r, "300M", "macro/acc")
    t1b = dd_table(r, "1B", "macro/acc")
    truth_1b = {rec: float(np.mean([y for _, y, _ in t1b[rec]])) for rec in recipes}
    # Also evaluate against 300M 3-seed mean to separate noise reduction from scale transfer
    truth_300 = {rec: float(np.mean([y for _, y, _ in t300[rec]])) for rec in recipes}

    pairs = list(combinations(recipes, 2))
    # All 6 permutations of the 3 seeds so order of buying seeds is averaged cleanly
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]

    # Fixed baselines: k=1, k=2, k=3
    fixed = {}
    for k in (1, 2, 3):
        err_1b, err_300 = [], []
        for perm in perms:
            e1 = e3 = 0
            for a, b in pairs:
                d = float(np.mean([t300[a][s][1] - t300[b][s][1] for s in perm[:k]]))
                e1 += int(np.sign(d) != np.sign(truth_1b[a] - truth_1b[b]))
                e3 += int(np.sign(d) != np.sign(truth_300[a] - truth_300[b]))
            err_1b.append(e1 / len(pairs))
            err_300.append(e3 / len(pairs))
        fixed[f"k={k}"] = {
            "avg_seed_pairs": float(k),
            "error_vs_1b": float(np.mean(err_1b)),
            "da_vs_1b": float(1.0 - np.mean(err_1b)),
            "error_vs_300m_mean": float(np.mean(err_300)),
        }

    # Sweep seed_cost (ratio of 1 seed-pair compute cost to 1 wrong-decision penalty)
    mdp_curve = []
    tau2 = prior_tau ** 2
    s2 = obs_sigma_pair ** 2
    for c in (0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12):
        th, vs = solve_stopping_mdp(prior_tau, obs_sigma_pair, max_k=3, seed_cost=c)
        ks, e1s, e3s = [], [], []
        for perm in perms:
            for a, b in pairs:
                dsum = 0.0
                chosen_k = 3
                for k in (1, 2, 3):
                    dsum += t300[a][perm[k - 1]][1] - t300[b][perm[k - 1]][1]
                    mu_k = vs[k] * (dsum / s2)
                    if k < 3 and abs(mu_k) >= th[k]:
                        chosen_k = k
                        break
                ks.append(chosen_k)
                e1s.append(int(np.sign(mu_k) != np.sign(truth_1b[a] - truth_1b[b])))
                e3s.append(int(np.sign(mu_k) != np.sign(truth_300[a] - truth_300[b])))
        avg_k = float(np.mean(ks))
        err1 = float(np.mean(e1s))
        err3 = float(np.mean(e3s))
        mdp_curve.append({
            "seed_cost": c,
            "thresholds_abs_mu": th,
            "avg_seed_pairs": avg_k,
            "error_vs_1b": err1,
            "da_vs_1b": 1.0 - err1,
            "error_vs_300m_mean": err3,
            "expected_total_cost_1b": err1 + c * (avg_k - 1.0),
            "fixed_k1_total_cost_1b": fixed["k=1"]["error_vs_1b"],
            "fixed_k3_total_cost_1b": fixed["k=3"]["error_vs_1b"] + c * 2.0,
        })

    # Same-recipe false-promotion rate of the calibrated gate (3 seeds x 24 recipes = 72 same-recipe pairs at 300M)
    c2_150 = sig2_150 / float(np.mean([v2 for rec in recipes for _, _, v2 in t150[rec]]))
    fp_item = fp_cal = n_same = 0
    for rec in recipes:
        for i, j in combinations(range(3), 2):
            a, b = t300[rec][i], t300[rec][j]
            n_same += 1
            diff = abs(a[1] - b[1])
            if diff > 1.96 * math.hypot(math.sqrt(a[2]), math.sqrt(b[2])):
                fp_item += 1
            if diff > 1.96 * math.sqrt(c2_150 * (a[2] + b[2])):
                fp_cal += 1

    res = {
        "calibrated_on_150m": {
            "prior_tau_pair": prior_tau,
            "obs_sigma_pair": obs_sigma_pair,
            "seed_sd_150m": math.sqrt(sig2_150),
            "c2_150m": c2_150,
        },
        "same_recipe_false_promotion_300m": {
            "n_same_recipe_pairs": n_same,
            "unpaired_item_se_fpr": fp_item / n_same,
            "seed_calibrated_f2_fpr": fp_cal / n_same,
            "nominal_alpha": 0.05,
        },
        "fixed_seed_baselines": fixed,
        "mdp_pareto_curve": mdp_curve,
    }
    out = HERE / "results" / "stopping_mdp.json"
    out.write_text(json.dumps(res, indent=1))
    print("=== SAME-RECIPE FALSE-PROMOTION RATE AT 300M (72 pairs, nominal 0.05) ===")
    print(f"  Unpaired item-SE rule: {fp_item}/{n_same} = {fp_item/n_same:.3f}")
    print(f"  Calibrated F2 rule:    {fp_cal}/{n_same} = {fp_cal/n_same:.3f}")
    print("=== FIXED BASELINES (300M -> 1B) ===")
    for k, v in fixed.items():
        print(f"  {k:4s} avg_k={v['avg_seed_pairs']:.2f} da_1b={v['da_vs_1b']:.4f} err_1b={v['error_vs_1b']:.4f} err_300={v['error_vs_300m_mean']:.4f}")
    print("=== OPTIMAL STOPPING MDP PARETO CURVE (300M -> 1B, prior/noise fit on 150M only) ===")
    for row in mdp_curve:
        print(
            f"  cost={row['seed_cost']:5.3f} avg_k={row['avg_seed_pairs']:.2f} da_1b={row['da_vs_1b']:.4f} "
            f"err_300={row['error_vs_300m_mean']:.4f} tot_mdp={row['expected_total_cost_1b']:.4f} "
            f"tot_k1={row['fixed_k1_total_cost_1b']:.4f} tot_k3={row['fixed_k3_total_cost_1b']:.4f}"
        )


if __name__ == "__main__":
    evaluate_on_datadecide()
