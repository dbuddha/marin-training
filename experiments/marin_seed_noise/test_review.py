"""Offline regression checks for the seed plans and post hoc checks."""

import json
import math
import unittest
from pathlib import Path

from scipy import stats

from p31_belay_checks import J
from p31_decision_sensitivity import boundaries
from seed_power import need, power

RESULTS = Path(__file__).parent / "results"


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def t_power(n, gap, sd):
    df = 2 * n - 2
    t = stats.t.ppf(0.975, df)
    nc = gap / sd * math.sqrt(n / 2)
    return stats.nct.sf(t, df, nc) + stats.nct.sf(t, df, -nc)


class TestPower(unittest.TestCase):
    def assert_minimum(self, n, gap, sd):
        self.assertGreaterEqual(n, 2)
        self.assertGreaterEqual(t_power(n, gap, sd), 0.8)
        if n > 2:
            self.assertLess(t_power(n - 1, gap, sd), 0.8)

    def test_planning_scenarios(self):
        report = read("seed_power")
        for key in ("uncheatable_low", "uncheatable_high", "obe_easy"):
            sd = report[key]["sd"]
            for gap, calc in report[key]["by_gap"].items():
                n = need(float(gap), sd)
                self.assertEqual(calc["seeds_per_arm"], n)
                self.assert_minimum(n, float(gap), sd)
                self.assertAlmostEqual(calc["power"], t_power(n, float(gap), sd))
                self.assertEqual(calc["total_flops_at_1e19_per_run"], 2 * n * 10**19)

    def test_saved_part25_counts(self):
        for row in read("p25_pooled_seed_sd")["seeds_per_arm"]["rows"]:
            df = row["df"]
            for gap, counts in row["seeds_per_arm"].items():
                self.assert_minimum(counts["at_sd"], float(gap), row["sd"])
                for p, n in zip((0.975, 0.025), counts["at_ci95"], strict=True):
                    sd = row["sd"] * math.sqrt(df / stats.chi2.ppf(p, df))
                    self.assert_minimum(n, float(gap), sd)

    def test_validation_power(self):
        for design in read("p27_validation_audit")["yardstick"].values():
            for row in design.values():
                for gap, counts in row["seeds_per_arm"].items():
                    self.assert_minimum(counts["at_sd"], float(gap), row["sd"])
                    for sd, n in zip(row["sd_ci95"], counts["at_ci95"], strict=True):
                        self.assert_minimum(n, float(gap), sd)
                for runs, values in row["resolvable_gap"].items():
                    a, b = map(int, runs.split("v"))
                    se = row["sd"] * math.sqrt(1 / a + 1 / b)
                    df = row["df"]
                    t = stats.t.ppf(0.975, df)
                    self.assertAlmostEqual(values["critical"], t * se)
                    # The original search increments the gap by 1e-5 BPB.
                    nc = values["power80"] / se
                    self.assertGreaterEqual(stats.ncf.sf(t*t, 1, df, nc**2), 0.8)
                    self.assertLess(stats.ncf.sf(t*t, 1, df, (nc - 1e-5 / se)**2), 0.8)

    def test_validation_duplicate_sensitivity(self):
        x = read("p27_validation_audit")
        decisions = []
        for scenario in (x["comparisons"], x["sensitivity"]["S1_other_yardstick"]):
            separated = set()
            for family, group in scenario.items():
                if not group["primary"]:
                    continue
                adj = 0
                rows = sorted(group["rows"], key=lambda r: r["p"])
                for i, row in enumerate(rows):
                    se = group["sd"] * math.sqrt(1 / row["n"] + 1 / group["released_n"])
                    t = (row["mean"] - group["released_mean"]) / se
                    p = 2 * stats.t.sf(abs(t), group["df"])
                    adj = min(1, max(adj, (len(rows) - i) * p))
                    self.assertAlmostEqual(row["p_holm"], adj)
                    if adj < 0.05:
                        separated.add((family, row["mixture_id"]))
            decisions.append(separated)
        self.assertEqual(decisions[0] - decisions[1], {("V_o_on_obe_easy", "mix_d971e0ee8c3388bb")})
        self.assertFalse(decisions[1] - decisions[0])

    def test_large_and_invalid_inputs(self):
        n = need(0.001, 0.1)
        self.assertGreater(n, 100000)
        self.assert_minimum(n, 0.001, 0.1)
        for args in [(1, 0.1, 0.2), (2, 0, 0.2), (2, 0.2, math.inf), (2, 0.1, -1)]:
            with self.assertRaises(ValueError):
                power(*args)

    def test_rerun_df(self):
        rows = read("p25_pooled_seed_sd")["same_seed_rerun"]
        vanilla = [r for r in rows if r["source"].startswith("Data Belay vanilla d512")]
        self.assertEqual(len(vanilla), 3)
        for row in vanilla:
            self.assertEqual(row["df"], row["n"] // 2 - 1)
            for p, bound in zip((0.975, 0.025), row["sd_ci95"], strict=True):
                self.assertAlmostEqual(bound, row["sd"] * math.sqrt(5 / stats.chi2.ppf(p, 5)))


class TestReplays(unittest.TestCase):
    def test_matched_center_intervals(self):
        centers = read("p27_posthoc")["center_controls"]
        for key in ("u", "o"):
            group = centers[key]
            first = group["sd"]["mix_db1d7fb7016cd2c7"]
            second = group["sd"]["mix_a1dd74a99c5a447b"]
            cov = group["corr_same_data_seed"] * first * second
            n = centers["shared_data_seeds"]
            saved = group["paired_centers_first_over_second"]
            self.assertAlmostEqual(first / second, saved["sd_ratio"])
            for k, expected_p in [(1, saved["equal_sd_p"]), *[(k, 0.05) for k in saved["ci95"]]]:
                total = first**2 + (k * second)**2
                diff = first**2 - (k * second)**2
                r = diff / math.sqrt((total + 2 * k * cov) * (total - 2 * k * cov))
                p = 2 * stats.beta.cdf((1 - abs(r)) / 2, n / 2 - 1, n / 2 - 1)
                self.assertAlmostEqual(p, expected_p)

    def test_datadecide(self):
        check = read("datadecide_accuracy_check")
        self.assertEqual(check["stopping_policies_reproduced"], len(read("stopping_mdp")["mdp_pareto_curve"]))
        saved = read("eval_selection")
        self.assertEqual(sum(check["task_sizes"].values()), check["items_per_run"])
        for key, da in check["decision_accuracy"].items():
            self.assertAlmostEqual(da, saved[key]["aggregate"])
        for key, value in saved["gate_300M_k1"]["macro/acc"].items():
            if key == "c2":
                self.assertAlmostEqual(check["gates"][key], value, places=12)
            else:
                self.assertEqual(check["gates"][key], value)
        ex = check["worked_example"]
        self.assertAlmostEqual(ex["c4"] - ex["dolma1.6++"], ex["gap"])
        self.assertLess(ex["unpaired_threshold"], ex["gap"])
        self.assertLess(ex["gap"], ex["scaled_threshold"])

    def test_perplexity_orientation(self):
        x = read("datadecide_accuracy_check")["perplexity"]
        y = read("ppl_vs_downstream")
        large = x["one_billion"]
        self.assertAlmostEqual(large["agreement"], y["same_scale_1B"]["ppl/mean"])
        self.assertAlmostEqual(large["kendall_negative_log_ppl"][0], 2 * large["agreement"] - 1)
        self.assertEqual(large["highest_ppl_recipe"], "c4")
        self.assertTrue(all("dolma" in r for r in large["lowest_ppl_recipes"]))
        small = x["one_seed_300m"]
        self.assertAlmostEqual(small["pile_only"], y["decision"]["300M/k1"]["accuracy"]["ppl/pile"])
        corr = small["within_recipe_r_identity_then_five_permutations"]
        self.assertEqual(len(corr), 6)
        self.assertAlmostEqual(corr[0], y["coupling_300M"]["ppl/mean vs macro/acc"]["r"])
        self.assertAlmostEqual(sum(corr), 0)

    def test_belay_boundaries(self):
        original = read("p31_belay_checks")["check_1b_subset_stability"]
        saved = read("p31_decision_sensitivity")
        self.assertEqual(original["subsets"], math.comb(15, 6))
        got = boundaries(original["per_arm"])
        self.assertEqual(got, saved["d512_decision_boundaries"])
        self.assertEqual(got["all"]["four_way"]["over_10pct"], original["arms_agreement_below_0_9"])
        self.assertEqual(got["all"]["yes_no"]["over_10pct"], original["yes_no"]["arms_agreement_below_0_9"])
        self.assertEqual(got["all"]["yes_no"]["ever"], saved["ladder"]["d512_any_binary_change"])
        self.assertGreater(got["all"]["helps_only"]["over_10pct"], got["all"]["yes_no"]["over_10pct"])

    def test_belay_one_control_swap(self):
        examples = read("p31_decision_sensitivity")["d512_examples"]
        for baseline, swap in examples.values():
            self.assertEqual(len(set(baseline["control_seeds"]) ^ set(swap["control_seeds"])), 2)
            self.assertEqual(baseline["treatment_seeds"], swap["treatment_seeds"])
            self.assertNotEqual(baseline["verdict"], swap["verdict"])
            self.assertEqual(baseline["groups"]["code"]["harm"], swap["groups"]["code"]["harm"])
            for case in (baseline, swap):
                deltas = []
                for g, d in case["groups"].items():
                    delta = J.GroupDelta(g, J.Change(**d["gain"]), J.Change(**d["harm"]), d["harm_limit"])
                    self.assertEqual(delta.call, d["call"])
                    deltas.append(delta)
                self.assertEqual(J.verdict(deltas), case["verdict"])

    def test_mbpp_clustering_keeps_score(self):
        primary = read("part4_calvin_10seed")
        sensitivity = read("p4_mbpp_sensitivity")
        for swarm in ("llama_160m_1p2b", "llama_200m_6b", "qwen3_360m_1p6b"):
            first = primary[swarm]["obe_easy_aggregate"]
            second = sensitivity[swarm]
            self.assertAlmostEqual(first["seed_sd_10"], second["seed_sd_10"])
            for row in (first, second):
                a, b, pairs = row["clustered_counts_45pairs"]
                self.assertEqual(pairs, math.comb(10, 2))
                self.assertAlmostEqual(a / pairs, row["unpaired_item_se_fpr_clustered"])
                self.assertAlmostEqual(b / pairs, row["paired_item_se_fpr_clustered"])
            for part in sensitivity["aggregate"][swarm].values():
                total = first["seed_sd_10"]**2
                self.assertAlmostEqual(total, part["seed_variance_fixed_items"], places=14)
                self.assertAlmostEqual(total * part["shift_share"], part["seed_shift_variance_of_mean"], places=14)
                self.assertAlmostEqual(1 - part["shift_share"], part["interaction_variance_of_mean"] / total)
                self.assertGreater(part["item_variance_of_mean"], 0)


if __name__ == "__main__":
    unittest.main()
