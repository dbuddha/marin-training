import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
d = Path(sys.argv[1])
cells = [json.loads(p.read_text()) for p in d.glob("*__h*.json")]
rng = np.random.default_rng(221)
out = {"sanity": {c["run"]: c["acc"] for c in cells if c["run"].startswith("sanity")}, "levels": {}}
for h in sorted({c["h"] for c in cells if not c["run"].startswith("sanity")}):
    s = {c["run"]: np.array(c["hits"]) / c["k"] for c in cells if c["h"] == h and not c["run"].startswith("sanity")}
    capped = max(c["capped"] for c in cells if c["h"] == h)
    rep = np.array([s[k] for k in sorted(s) if k.startswith("proportional")])
    mix = np.array([s[k] for k in sorted(s) if k.startswith("run_")])
    r, m = rep.mean(1), mix.mean(1)
    boot = [rng.choice(m, len(m)).std(ddof=1) / rng.choice(r, len(r)).std(ddof=1) for _ in range(10000)]
    half = rng.permutation(256)
    ratio = float(m.std(ddof=1) / r.std(ddof=1))
    mean = float(m.mean())
    out["levels"][str(h)] = {
        "n_repeats": len(r), "n_mixtures": len(m), "mean_mixtures": mean, "mean_repeats": float(r.mean()),
        "sd_mixtures": float(m.std(ddof=1)), "sd_repeats": float(r.std(ddof=1)), "ratio": ratio,
        "ratio_ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
        "ratio_ci95_f": [ratio / float(stats.f.ppf(q, len(m) - 1, len(r) - 1)) ** 0.5 for q in (0.975, 0.025)],
        "mad_ratio": float(stats.median_abs_deviation(m) / stats.median_abs_deviation(r)),
        "repeat_mean_in_mixture_range": bool(m.min() <= r.mean() <= m.max()),
        "max_capped": capped,
        "item_half_r": float(np.corrcoef(mix[:, half[:128]].mean(1), mix[:, half[128:]].mean(1))[0, 1]),
        "pass": bool(len(r) == 10 and len(m) == 20 and 0.1 <= mean <= 0.9 and ratio >= 2),
    }
out["pilot_pass"] = any(v["pass"] for v in out["levels"].values())
(HERE / "results" / "p10_hinted_pilot.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
