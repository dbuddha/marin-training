import math
import unittest

import numpy as np

from noise import fit_f1, fit_f2, loglik


class NoiseTest(unittest.TestCase):
    def test_loglik_matches_exponential_density(self):
        s2, var = 0.7, 1.3
        self.assertAlmostEqual(loglik(s2, var), math.log(1 / var) - s2 / var, places=12)

    def test_fit_f1_recovers_slope(self):
        rng = np.random.default_rng(0)
        logc = np.repeat(np.linspace(18, 21, 30), 100)
        s2 = np.exp(-9.0 + 0.4 * logc) * rng.chisquare(2, logc.size) / 2
        p, cov = fit_f1(logc, s2, np.zeros_like(s2))
        self.assertLess(abs(p[1] - 0.4), 3 * math.sqrt(cov[1, 1]))
        self.assertLess(abs(p[1] - 0.4), 0.1)

    def test_fit_f2_recovers_ratio(self):
        rng = np.random.default_rng(1)
        se2 = rng.uniform(1e-5, 1e-4, 3000)
        s2 = 0.25 * se2 * rng.chisquare(2, se2.size) / 2
        p, _ = fit_f2(se2, s2, np.zeros_like(s2))
        self.assertLess(abs(math.exp(p[0]) - 0.25), 0.02)

    def test_rollout_variance_is_unbiased(self):
        rng = np.random.default_rng(2)
        p = rng.uniform(0, 0.6, 256)
        R = 32
        ys, vs = [], []
        for _ in range(4000):
            a = rng.binomial(R, p) / R
            ys.append(a.mean())
            vs.append((a * (1 - a)).sum() / ((R - 1) * a.size ** 2))
        self.assertLess(abs(np.var(ys, ddof=1) / np.mean(vs) - 1), 0.08)


if __name__ == "__main__":
    unittest.main()
