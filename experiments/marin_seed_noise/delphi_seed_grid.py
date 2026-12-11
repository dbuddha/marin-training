import json
import math
import urllib.request
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "local/p13/runs.json"
GROUP = "delphi_3e18_seed_replicates_20261023"
METRICS = ["eval/paloma/macro_loss", "eval/macro_bpb", "eval/paloma/macro_bpb", "eval/uncheatable_eval/macro_bpb"]
Q = 'query($f:JSONString){project(name:"marin",entityName:"marin-community"){runs(filters:$f,first:50){edges{node{name displayName state createdAt config summaryMetrics}}}}}'

cells = {}
if CACHE.exists():
    raw = json.loads(CACHE.read_text())["runs"]
    for k, v in raw.items():
        arm, d_str, t_str = k.split("/")
        cells[arm, int(d_str[1:]), int(t_str[1:])] = v
else:
    body = json.dumps({"query": Q, "variables": {"f": json.dumps({"group": GROUP})}}).encode()
    req = urllib.request.Request("https://api.wandb.ai/graphql", data=body, headers={"Content-Type": "application/json", "User-Agent": "curl/8"})
    runs = [e["node"] for e in json.load(urllib.request.urlopen(req, timeout=120))["data"]["project"]["runs"]["edges"]]
    runs = [r for r in runs if r["state"] == "finished"]
    assert len(runs) == 16
    for r in runs:
        c, s = json.loads(r["config"]), json.loads(r["summaryMetrics"])
        arm = r["displayName"].split("_")[1]
        data = int(c["data_seed"]["value"])
        trainer = int(c["trainer"]["value"]["seed"])
        cells[arm, data, trainer] = {"run": r["name"], "name": r["displayName"], **{m: s.get(m) for m in METRICS}}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({"group": GROUP, "runs": {f"{a}/d{d}/t{t}": v for (a, d, t), v in sorted(cells.items())}}, indent=1) + "\n")
assert len(cells) == 16
arms = sorted({k[0] for k in cells})
datas = sorted({k[1] for k in cells})
trainers = sorted({k[2] for k in cells})


def split(y):
    a, b = y.shape
    g = y.mean()
    ms_d = b * ((y.mean(1) - g) ** 2).sum() / (a - 1)
    ms_t = a * ((y.mean(0) - g) ** 2).sum() / (b - 1)
    ms_e = ((y - y.mean(1, keepdims=True) - y.mean(0, keepdims=True) + g) ** 2).sum() / ((a - 1) * (b - 1))
    v = {"data_seed": max((ms_d - ms_e) / b, 0.0), "trainer_seed": max((ms_t - ms_e) / a, 0.0), "residual": ms_e}
    tot = sum(v.values())
    return {"sd_single_run": float(y.std(ddof=1)), "components": {k: float(x) for k, x in v.items()},
            "shares": {k: float(x / tot) if tot else None for k, x in v.items()}}


def need(gap, sd, paired):
    for n in range(2, 1000):
        df = n - 1 if paired else 2 * n - 2
        t = stats.t.ppf(0.975, df)
        ncp = abs(gap) / (sd / math.sqrt(n))
        if stats.nct.sf(t, df, ncp) + stats.nct.cdf(-t, df, ncp) >= 0.8:
            return n


out = {"group": GROUP, "runs": {f"{a}/d{d}/t{t}": v for (a, d, t), v in sorted(cells.items())}, "metrics": {}}
for m in METRICS:
    if any(cells[k][m] is None for k in cells):
        out["metrics"][m] = "missing"
        continue
    Y = {a: np.array([[cells[a, d, t][m] for t in trainers] for d in datas]) for a in arms}
    per_arm = {a: split(Y[a]) for a in arms}
    diff = Y[arms[1]] - Y[arms[0]]
    unpaired = math.sqrt(Y[arms[0]].var(ddof=1) + Y[arms[1]].var(ddof=1))
    paired = float(diff.std(ddof=1))
    gap = float(diff.mean())
    trainer_effect = {a: float((Y[a][:, 1] - Y[a][:, 0]).mean()) for a in arms}
    reading = []
    for a in arms:
        s = per_arm[a]["components"]
        reading.append("residual" if s["residual"] >= max(s["data_seed"], s["trainer_seed"]) else "main")
    out["metrics"][m] = {
        "per_arm": per_arm,
        "trainer_seed_1_minus_0": trainer_effect,
        "trainer_effect_same_sign_all_pairs": bool(np.all(np.sign(np.concatenate([Y[a][:, 1] - Y[a][:, 0] for a in arms])) == np.sign(sum(trainer_effect.values())))),
        "arm_gap": {"diff": f"{arms[1]} minus {arms[0]}", "mean": gap, "paired_sd": paired, "unpaired_sd": unpaired,
                    "pairs_same_sign": int((np.sign(diff) == np.sign(gap)).sum()), "pairs": int(diff.size),
                    "runs_per_arm_needed_unpaired": need(gap, unpaired, False), "pairs_needed_paired": need(gap, paired, True),
                    "variance_ratio_unpaired_over_paired": unpaired ** 2 / paired ** 2},
        "reading": "consistent with Q6" if reading == ["residual"] * 2 else "differs" if reading == ["main"] * 2 else "mixed",
    }
(HERE / "results" / "delphi_seed_grid.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out["metrics"], indent=1))
