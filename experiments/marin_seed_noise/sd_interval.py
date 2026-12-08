import json
from pathlib import Path

from scipy import stats

out = {}
for k in [2, 3, 4, 6, 10]:
    df = k - 1
    out[k] = [float((df / stats.chi2.ppf(0.975, df)) ** 0.5), float((df / stats.chi2.ppf(0.025, df)) ** 0.5)]
(Path(__file__).resolve().parent / "results" / "sd_interval.json").write_text(json.dumps({"true_sd_over_estimate_95": out}, indent=1) + "\n")
print(out)
