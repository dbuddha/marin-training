import math
import unittest

import numpy as np

from analyze_part7 import fisher_z_ci, pitman_morgan_var_ratio_test
from p26_surrogate_noise import floor, project
from p9_swarm import agree, agree_b
from random_effects import crossed_anova_two_way
from stopping_mdp import solve_stopping_mdp


class AnalysisTest(unittest.TestCase):
    def test_crossed_anova_pure_seed_shift(self):
        u = np.array([-0.02, 0.0, 0.02])[:, None]
        v = np.linspace(0.0, 1.0, 50)[None, :]
        res = crossed_anova_two_way(u + v)
        self.assertAlmostEqual(res["global_share_of_seed_var"], 1.0, places=12)
        self.assertAlmostEqual(res["paired_diff_se"], 0.0, places=12)
        self.assertGreater(res["item_se_single"], 0.0)
        self.assertAlmostEqual(res["var_seed_global"], np.var(u[:, 0], ddof=1), places=12)

    def test_crossed_anova_identity(self):
        rng = np.random.default_rng(7)
        Y = rng.normal(0.0, 1.0, size=(5, 40))
        res = crossed_anova_two_way(Y)
        self.assertAlmostEqual(res["ms_seed"] / 40.0, res["var_seed_raw"] + res["var_seed_x_item"] / 40.0, places=12)

    def test_stopping_mdp_monotone_in_cost(self):
        th_low, vs = solve_stopping_mdp(0.04, 0.015, max_k=3, seed_cost=0.005)
        th_hi, _ = solve_stopping_mdp(0.04, 0.015, max_k=3, seed_cost=0.05)
        th_huge, _ = solve_stopping_mdp(0.04, 0.015, max_k=3, seed_cost=1.0)
        self.assertGreater(th_low[1], th_hi[1])
        self.assertEqual(th_huge[1], 0.0)
        self.assertEqual(th_huge[2], 0.0)
        self.assertTrue(all(vs[k] > vs[k + 1] for k in range(3)))

    def test_agree_and_bootstrap_drop_self_pairs(self):
        r = [1.0, 2.0, 3.0, 4.0]
        t = [1.0, 2.0, 4.0, 3.0]
        self.assertAlmostEqual(agree(r, t), 5.0 / 6.0, places=12)
        self.assertAlmostEqual(agree([1.0, 1.0, 2.0], [1.0, 2.0, 3.0]), 5.0 / 6.0, places=12)
        idx = [0, 0, 1, 2]
        self.assertAlmostEqual(agree_b([r[i] for i in idx], [t[i] for i in idx], idx), 1.0, places=12)

    def test_pitman_morgan_and_fisher_z(self):
        rng = np.random.default_rng(11)
        x = rng.normal(0.0, 2.0, 80)
        y = 0.5 * x + rng.normal(0.0, 0.3, 80)
        pm = pitman_morgan_var_ratio_test(x, y)
        self.assertGreater(pm["var_ratio"], 2.0)
        self.assertLess(pm["p"], 1e-4)
        lo, hi = fisher_z_ci(0.5, 25)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_mariner_helpers(self):
        nat = np.array([0.25, 0.25, 0.25, 0.25])
        w = project(np.array([-0.2, 0.6, 0.4, 0.5]), nat)
        self.assertAlmostEqual(float(w.sum()), 1.0, places=10)
        self.assertGreaterEqual(float(w.min()), -1e-10)
        self.assertAlmostEqual(floor(np.array([0.8, 0.9, 1.0]), 1.0, 0.01, 2.0), 0.6, places=12)
        self.assertAlmostEqual(floor(np.array([1.0, 1.0]), 1.0, 0.05, 2.0), 0.85, places=12)


if __name__ == "__main__":
    unittest.main()
