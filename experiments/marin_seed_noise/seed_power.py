"""Planning examples for Parts 19 and 25, conditional on the stated true SD."""

import json
import math
from pathlib import Path

from scipy import stats

RESULTS = Path(__file__).resolve().parent / "results"


def power(n, gap, sd):
    """Two equal independent samples, normal outcomes, pooled t test, alpha .05."""
    if not isinstance(n, int) or n < 2 or not all(math.isfinite(x) and x > 0 for x in (gap, sd)):
        raise ValueError("need at least two seeds per arm and positive gap and SD")
    df = 2 * n - 2
    # Squaring the noncentral t includes both tails of the test.
    return float(stats.ncf.sf(stats.f.isf(0.05, 1, df), 1, df, n * (gap / sd) ** 2 / 2))


def need(gap, sd):
    """Smallest n per arm for at least 80% power."""
    lo, hi = 1, 2
    while power(hi, gap, sd) < 0.8:
        if hi >= 2**40:
            raise ArithmeticError("sample size exceeds numerical search range")
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if power(mid, gap, sd) < 0.8:
            lo = mid
        else:
            hi = mid
    return hi


def scenario(sd):
    out = {}
    for gap in (0.002, 0.005, 0.01, 0.014):
        n = need(gap, sd)
        out[str(gap)] = {
            "seeds_per_arm": n,
            "power": power(n, gap, sd),
            "power_one_fewer": power(n - 1, gap, sd) if n > 2 else None,
            "total_flops_at_1e19_per_run": 2 * n * 10**19,
        }
    return {"sd": sd, "by_gap": out}


def main():
    obe = json.loads((RESULTS / "delphi_obe_seed.json").read_text())
    swarms = json.loads((RESULTS / "swarm_selection.json").read_text())["noise"]
    ratios = {}
    for swarm, row in swarms.items():
        a, b = row["bpb__obe_easy"], row["bpb__uncheatable"]
        ratios[swarm] = {
            "sd_ratio": a["repeat_sd"] / b["repeat_sd"],
            "mixture_spread_ratio": a["design_sd"] / b["design_sd"],
            "asymptotic_seed_ratio_at_equal_standardized_gap": (b["snr"] / a["snr"]) ** 2,
        }
    out = {
        "method": "two-sided pooled two-sample t, alpha 0.05, power >= 0.80, equal independent normal arms",
        "scope": "Planning examples only. Uncheatable SDs are assumptions. OBE Easy uses the pooled Delphi point estimate.",
        "obe_over_uncheatable_by_swarm": ratios,
        "uncheatable_low": scenario(0.001),
        "uncheatable_high": scenario(0.002),
        "obe_easy": scenario(obe["pooled_same_code_9e18_9e19"]["sd"]),
    }
    (RESULTS / "seed_power.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
