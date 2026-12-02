import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

from select_evals import runs as dd_runs, table as dd_table

HERE = Path(__file__).resolve().parent


def solve_stopping_mdp(prior_tau, obs_sigma_pair, max_k=3, seed_cost=0.02, grid_n=401):
    """Grid backward DP for Bayesian Normal-Normal sequential seed stopping.

    Latent small-rung true gap delta ~ N(0, prior_tau^2).
    Each extra seed pair observes d_t ~ N(delta, obs_sigma_pair^2), obs_sigma_pair = sqrt(2) * sigma_seed.
    """
    tau2 = prior_tau ** 2
    s2 = obs_sigma_pair ** 2
    vs = [1.0 / (1.0 / tau2 + k / s2) for k in range(max_k + 1)]
    bound = 6.0 * prior_tau
    grid = np.linspace(-bound, bound, grid_n)

    V = stats.norm.cdf(-np.abs(grid) / math.sqrt(vs[max_k]))
    thresholds = {}
    gh_x, gh_w = np.polynomial.hermite.hermgauss(31)
    gh_z = math.sqrt(2.0) * gh_x
    gh_p = gh_w / math.sqrt(math.pi)

    for k in range(max_k - 1, 0, -1):
        step_sd = math.sqrt(max(vs[k] - vs[k + 1], 1e-18))
        next_mu = grid[:, None] + step_sd * gh_z[None, :]
        next_V = np.interp(next_mu, grid, V)
        cont_val = seed_cost + (next_V @ gh_p)
        stop_val = stats.norm.cdf(-np.abs(grid) / math.sqrt(vs[k]))
        V = np.minimum(stop_val, cont_val)
        pos = grid >= 0
        buy_mask = cont_val[pos] < stop_val[pos]
        thresholds[k] = float(grid[pos][buy_mask].max()) if buy_mask.any() else 0.0
    return thresholds, vs


def evaluate_on_datadecide():
    r = dd_runs()
    recipes = sorted({k[0] for k in r})
    n_rec = len(recipes)
    rec_to_idx = {rec: i for i, rec in enumerate(recipes)}

    # Fit prior_tau and sigma_seed ONLY on 150M
    t150 = dd_table(r, "150M", "macro/acc")
    means_150 = [float(np.mean([y for _, y, _ in t150[rec]])) for rec in recipes]
    sig2_150 = float(np.mean([np.var([y for _, y, _ in t150[rec]], ddof=1) for rec in recipes]))
    var_true_rec = max(float(np.var(means_150, ddof=1)) - sig2_150 / 3.0, 1e-8)
    prior_tau = math.sqrt(2.0 * var_true_rec)
    obs_sigma_pair = math.sqrt(2.0 * sig2_150)

    t300 = dd_table(r, "300M", "macro/acc")
    t1b = dd_table(r, "1B", "macro/acc")
    truth_1b = np.array([float(np.mean([y for _, y, _ in t1b[rec]])) for rec in recipes])
    truth_300 = np.array([float(np.mean([y for _, y, _ in t300[rec]])) for rec in recipes])
    # Matrix Y300: (24, 3)
    Y300 = np.array([[t300[rec][s][1] for s in range(3)] for rec in recipes])

    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    i_idx, j_idx = np.triu_indices(n_rec, 1)
    sign_1b = np.sign(truth_1b[i_idx] - truth_1b[j_idx])
    sign_300 = np.sign(truth_300[i_idx] - truth_300[j_idx])

    # Precompute pair-level right/wrong indicator matrices (n_rec, n_rec) averaged over 6 perms for fast recipe bootstrap
    rng = np.random.default_rng(221)
    boots = [rng.choice(n_rec, n_rec) for _ in range(2000)]

    def boot_da_from_mat(M):
        # M[a, b] = mean correctness over 6 perms for pair (a, b)
        vals = []
        for b in boots:
            bi, bj = np.triu_indices(len(b), 1)
            a, c = b[bi], b[bj]
            keep = a != c
            vals.append(float(np.mean(M[a[keep], c[keep]])))
        return vals

    fixed_mats = {}
    fixed = {}
    for k in (1, 2, 3):
        M1 = np.zeros((n_rec, n_rec))
        M3 = np.zeros((n_rec, n_rec))
        for perm in perms:
            sc = Y300[:, list(perm[:k])].mean(axis=1)
            ok1 = (np.sign(sc[i_idx] - sc[j_idx]) == sign_1b).astype(float)
            ok3 = (np.sign(sc[i_idx] - sc[j_idx]) == sign_300).astype(float)
            M1[i_idx, j_idx] += ok1 / 6.0; M1[j_idx, i_idx] += ok1 / 6.0
            M3[i_idx, j_idx] += ok3 / 6.0; M3[j_idx, i_idx] += ok3 / 6.0
        fixed_mats[k] = M1
        da1 = float(np.mean(M1[i_idx, j_idx]))
        err3 = 1.0 - float(np.mean(M3[i_idx, j_idx]))
        fixed[f"k={k}"] = {
            "avg_seed_pairs": float(k),
            "error_vs_1b": 1.0 - da1,
            "da_vs_1b": da1,
            "error_vs_300m_mean": err3,
            "_boot": boot_da_from_mat(M1),
        }

    s2 = obs_sigma_pair ** 2
    mdp_curve = []
    for lam in (0.001, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12):
        th, vs = solve_stopping_mdp(prior_tau, obs_sigma_pair, max_k=3, seed_cost=lam)
        M1 = np.zeros((n_rec, n_rec))
        M3 = np.zeros((n_rec, n_rec))
        ks_all = []
        max_k_per_rec_all = []
        for perm in perms:
            max_k_rec = np.ones(n_rec, dtype=int)
            for p_idx in range(len(i_idx)):
                a, b = int(i_idx[p_idx]), int(j_idx[p_idx])
                dsum = 0.0
                chosen_k = 3
                for k in (1, 2, 3):
                    dsum += Y300[a, perm[k - 1]] - Y300[b, perm[k - 1]]
                    mu_k = vs[k] * (dsum / s2)
                    if k < 3 and abs(mu_k) >= th[k]:
                        chosen_k = k
                        break
                ks_all.append(chosen_k)
                if chosen_k > max_k_rec[a]:
                    max_k_rec[a] = chosen_k
                if chosen_k > max_k_rec[b]:
                    max_k_rec[b] = chosen_k
                ok1 = float(np.sign(mu_k) == sign_1b[p_idx])
                ok3 = float(np.sign(mu_k) == sign_300[p_idx])
                M1[a, b] += ok1 / 6.0; M1[b, a] += ok1 / 6.0
                M3[a, b] += ok3 / 6.0; M3[b, a] += ok3 / 6.0
            max_k_per_rec_all.extend(max_k_rec.tolist())

        b_mdp = boot_da_from_mat(M1)
        da1 = float(np.mean(M1[i_idx, j_idx]))
        err1 = 1.0 - da1
        err3 = 1.0 - float(np.mean(M3[i_idx, j_idx]))
        avg_k = float(np.mean(ks_all))
        avg_k_ranking = float(np.mean(max_k_per_rec_all))

        def ci_vs(k_ref):
            diffs = [x - y for x, y in zip(b_mdp, fixed[f"k={k_ref}"]["_boot"])]
            return [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]

        mdp_curve.append({
            "lambda_cost": lam,
            "thresholds_abs_mu": th,
            "avg_seed_pairs_isolated_ab": avg_k,
            "avg_seeds_per_recipe_full_24_ranking": avg_k_ranking,
            "error_vs_1b": err1,
            "da_vs_1b": da1,
            "error_vs_300m_mean": err3,
            "ci95_da1b_minus_k1": ci_vs(1),
            "ci95_da1b_minus_k2": ci_vs(2),
            "ci95_da1b_minus_k3": ci_vs(3),
            "expected_total_cost_1b": err1 + lam * (avg_k - 1.0),
            "fixed_k1_total_cost_1b": fixed["k=1"]["error_vs_1b"],
            "fixed_k3_total_cost_1b": fixed["k=3"]["error_vs_1b"] + lam * 2.0,
        })

    # Bootstrap CI for k=3 minus k=1
    d31 = [x - y for x, y in zip(fixed["k=3"]["_boot"], fixed["k=1"]["_boot"])]
    ci_k3_minus_k1 = [float(np.quantile(d31, 0.025)), float(np.quantile(d31, 0.975))]
    for k in (1, 2, 3):
        del fixed[f"k={k}"]["_boot"]

    # Separate calibrated-threshold gate check (c^2 = 2.69, NOT the MDP!)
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
        "calibrated_threshold_gate_300m_fpr": {
            "n_same_recipe_pairs": n_same,
            "unpaired_item_se_fpr": fp_item / n_same,
            "seed_calibrated_f2_fpr": fp_cal / n_same,
            "nominal_alpha": 0.05,
        },
        "fixed_seed_baselines": fixed,
        "ci95_k3_minus_k1_da1b": ci_k3_minus_k1,
        "mdp_pareto_curve": mdp_curve,
    }
    (HERE / "results" / "stopping_mdp.json").write_text(json.dumps(res, indent=1))
    print(f"k=3 minus k=1 1B DA 95% CI: [{ci_k3_minus_k1[0]:+.4f}, {ci_k3_minus_k1[1]:+.4f}]")
    for row in mdp_curve:
        print(
            f"  lam={row['lambda_cost']:5.3f} ab_k={row['avg_seed_pairs_isolated_ab']:.2f} rank24_k={row['avg_seeds_per_recipe_full_24_ranking']:.2f} "
            f"da1b={row['da_vs_1b']:.4f} err300={row['error_vs_300m_mean']:.4f} "
            f"CI_vs_k2=[{row['ci95_da1b_minus_k2'][0]:+.4f},{row['ci95_da1b_minus_k2'][1]:+.4f}]"
        )


if __name__ == "__main__":
    evaluate_on_datadecide()
