import csv
import json
import os
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
MD = HERE.parents[0] / "marin_mixture_research/data/mariner-data/data"
SWARMS = ["llama_160m_1p2b", "llama_200m_6b", "qwen3_360m_1p6b"]
REPS = [f"proportional_repeat_{i:02d}" for i in range(10)]
ORDER = [f"run_{i:05d}" for i in np.random.default_rng(221).permutation(np.arange(2, 240))]
UNC = [f"uncheatable/{c}" for c in ["ao3_english", "arxiv_computer_science", "arxiv_physics", "bbc_news", "github_cpp",
                                     "github_python", "wikipedia_english"]]


def mariner(sw):
    with open(MD / f"swarm_{sw}" / f"swarm_{sw}.csv") as f:
        return {r["run_label"]: r for r in csv.DictReader(f)}


def agree(r, t):
    r, t = np.asarray(r), np.asarray(t)
    i, j = np.triu_indices(len(r), 1)
    s = np.sign(r[i] - r[j]) * np.sign(t[i] - t[j])
    return float(np.mean(np.where(s > 0, 1.0, np.where(s < 0, 0.0, 0.5))))


def agree_b(r, t, idx):
    r, t, idx = np.asarray(r), np.asarray(t), np.asarray(idx)
    i, j = np.triu_indices(len(r), 1)
    k = idx[i] != idx[j]
    s = np.sign(r[i[k]] - r[j[k]]) * np.sign(t[i[k]] - t[j[k]])
    return float(np.mean(np.where(s > 0, 1.0, np.where(s < 0, 0.0, 0.5))))


def fisher(x, y):
    r = float(np.corrcoef(x, y)[0, 1])
    se = 1 / math.sqrt(len(x) - 3)
    z = math.atanh(r)
    return {"r": r, "n": len(x), "ci95": [math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)]}


def main():
    U = json.loads(Path(sys.argv[1]).read_text())
    n0 = len(U)
    U = {k: v for k, v in U.items() if sum(u[3] for u in v["units"].values()) == 68830 and not k.endswith("_dual")}
    print("dropped incomplete or excluded outputs:", n0 - len(U))
    md = {sw: mariner(sw) for sw in SWARMS}
    scorers = {sw: sorted({v["scorer"] for k, v in U.items() if k.startswith(sw + "/")}) for sw in SWARMS}
    assert all(len(v) == 1 for v in scorers.values()), scorers
    units = sorted(next(iter(U.values()))["units"])
    ref = [U[f"llama_200m_6b/{r}"]["units"] for r in REPS]
    keep = []
    filt = {}
    for u in units:
        m = np.mean([x[u][0] for x in ref])
        se = math.sqrt(np.mean([x[u][1] for x in ref]) / (1 if os.environ.get("P9_FILTER_SINGLE") else len(ref)))
        c = ref[0][u][2]
        filt[u] = {"mean": float(m), "chance": c, "se": se, "z": (m - c) / se, "kept": bool(m - c >= 3 * se)}
        if filt[u]["kept"]:
            keep.append(u)

    def metrics(sw, label):
        k = f"{sw}/{label}"
        row = md[sw].get(label)
        if k not in U or row is None:
            return None
        a = U[k]["units"]
        out = {"acc_macro": float(np.mean([a[u][0] for u in keep])), "acc_macro_all": float(np.mean([a[u][0] for u in units]))}
        out.update({f"acc/{u}": a[u][0] for u in units})
        out["uncheatable"] = -float(row["bpb__uncheatable"])
        out["obe_easy_bpb"] = -float(row["bpb__obe_easy"])
        out.update({c: -float(row[f"bpb__{c}"]) for c in UNC})
        return out

    M = {sw: {lab: metrics(sw, lab) for lab in md[sw]} for sw in SWARMS}
    M = {sw: {k: v for k, v in d.items() if v} for sw, d in M.items()}
    names = list(next(iter(M["llama_160m_1p2b"].values())))
    res = {"filter": filt, "kept_units": keep, "counts": {sw: len(M[sw]) for sw in SWARMS}, "scorers": scorers}

    def noise(sw):
        reps = [M[sw][r] for r in REPS if r in M[sw]]
        mix = [M[sw][r] for r in ORDER if r in M[sw]]
        out = {}
        for n in names:
            sd = float(np.std([x[n] for x in reps], ddof=1))
            sm = float(np.std([x[n] for x in mix], ddof=1))
            out[n] = {"seed_sd": sd, "mix_sd": sm, "snr": sm / sd if sd else None, "n_reps": len(reps), "n_mix": len(mix)}
        return out

    res["E_noise"] = {sw: noise(sw) for sw in SWARMS}
    res["D_coupling"] = {}
    for sw in SWARMS:
        reps = [M[sw][r] for r in REPS if r in M[sw]]
        res["D_coupling"][sw] = {m: fisher([x[m] for x in reps], [x["acc_macro"] for x in reps])
                                 for m in ["uncheatable", "obe_easy_bpb"]}

    pre = []
    for r in ORDER:
        if r in M["llama_160m_1p2b"] and r in M["llama_200m_6b"]:
            pre.append(r)
        else:
            break
    res["A_decision"] = {"n_mixtures": len(pre)}
    if len(pre) < 5:
        pre = []
    small = [M["llama_160m_1p2b"][r] for r in pre]
    large = [M["llama_200m_6b"][r] for r in pre]
    truth = np.array([x["acc_macro"] for x in large])
    snr160 = res["E_noise"]["llama_160m_1p2b"]
    best = max((u for u in keep), key=lambda u: snr160[f"acc/{u}"]["snr"] or 0)
    rules = ["uncheatable", "obe_easy_bpb", "acc_macro", f"acc/{best}"] + UNC
    da = {n: agree([x[n] for x in small], truth) for n in rules}
    rng = np.random.default_rng(221)
    con = {"uncheatable": [], "obe_easy_bpb": []}
    for _ in range(2000 if pre else 0):
        b = rng.choice(len(pre), len(pre))
        t = truth[b]
        a = agree_b([small[i]["acc_macro"] for i in b], t, b)
        for n in con:
            con[n].append(agree_b([small[i][n] for i in b], t, b) - a)
    if pre:
        res["A_decision"] = {"n_mixtures": len(pre), "pairs": len(pre) * (len(pre) - 1) // 2, "best_snr_unit": best,
                         "accuracy": da,
                         "contrasts": {f"{n} minus acc_macro": [da[n] - da["acc_macro"], float(np.quantile(v, 0.025)),
                                                                 float(np.quantile(v, 0.975))] for n, v in con.items()}}

    res["B_same_scale"] = {}
    for sw in ["llama_200m_6b", "qwen3_360m_1p6b", "llama_160m_1p2b"]:
        mix = [M[sw][r] for r in ORDER if r in M[sw]]
        t = [x["acc_macro"] for x in mix]
        out = {"n": len(mix)}
        if len(mix) < 5:
            res["B_same_scale"][sw] = out
            continue
        for n in ["uncheatable", "obe_easy_bpb", "acc_macro"]:
            v = np.array([x[n] for x in mix])
            sd = res["E_noise"][sw][n]["seed_sd"]
            i, j = np.triu_indices(len(v), 1)
            out[n] = {"agree_with_acc": agree(v, t),
                      "noise_ceiling": float(np.mean(stats.norm.cdf(np.abs(v[i] - v[j]) / (math.sqrt(2) * sd))))}
        out["spearman_unc_acc"] = float(stats.spearmanr([x["uncheatable"] for x in mix], t)[0])
        res["B_same_scale"][sw] = out

    res["B_matched_prefix"] = {"n": len(pre)}
    for sw in ["llama_200m_6b", "qwen3_360m_1p6b", "llama_160m_1p2b"] if pre else []:
        mix = [M[sw][r] for r in pre if r in M[sw]]
        t = [x["acc_macro"] for x in mix]
        res["B_matched_prefix"][sw] = {"n": len(mix), **{n: agree([x[n] for x in mix], t) for n in ["uncheatable", "obe_easy_bpb"]},
                                       "spearman_unc_acc": float(stats.spearmanr([x["uncheatable"] for x in mix], t)[0])}

    res["C_deletions"] = {}
    for sw in SWARMS:
        base_runs = [M[sw][r] for r in REPS + ["baseline_proportional"] if r in M[sw]]
        dels = sorted(k for k in M[sw] if k.startswith("deletion_"))
        out = {"n": len(dels), "n_base": len(base_runs)}
        for n in [] if len(dels) < 5 else ["uncheatable", "obe_easy_bpb"]:
            base = {m: np.mean([x[m] for x in base_runs]) for m in (n, "acc_macro")}
            sd = {m: res["E_noise"][sw][m]["seed_sd"] * math.sqrt(1 + 1 / len(base_runs)) for m in (n, "acc_macro")}
            dx = np.array([M[sw][d][n] - base[n] for d in dels])
            dy = np.array([M[sw][d]["acc_macro"] - base["acc_macro"] for d in dels])
            big = (np.abs(dx) > 2 * sd[n]) & (np.abs(dy) > 2 * sd["acc_macro"])
            rho, p = stats.spearmanr(dx, dy)
            out[n] = {"spearman": float(rho), "p": float(p), "n_both_big": int(big.sum()),
                      "sign_agree_big": int((np.sign(dx[big]) == np.sign(dy[big])).sum()),
                      "n_metric_big": int((np.abs(dx) > 2 * sd[n]).sum()), "n_acc_big": int((np.abs(dy) > 2 * sd["acc_macro"]).sum())}
        res["C_deletions"][sw] = out
    (HERE / "results" / ("p9_swarm_single_se.json" if os.environ.get("P9_FILTER_SINGLE") else "p9_swarm.json")).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("filter", "E_noise")}, indent=1)[:6000])
    print("kept", len(keep), "of", len(units), [u for u in units if u not in keep])


if __name__ == "__main__":
    main()
