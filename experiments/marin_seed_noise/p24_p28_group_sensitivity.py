import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

import p24_analysis as p24
import p28_analysis as p28

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/p24_p28_group_sensitivity.json"
G = p24.G
KEEP = p24.KEEP
GROUP = p24.GROUP
G_IDX = [[KEEP.index(u) for u in KEEP if GROUP(u) == g] for g in G]
SPLITS_G = [(list(c), [i for i in range(14) if i not in c]) for c in combinations(range(14), 7)]


def load_prefix(fresh, excluded, new_path, sw):
    new = {k: v for k, v in json.loads(new_path.read_text()).items()
           if sum(x[3] for x in v["units"].values()) == p24.N_INST and v.get("scorer") == "official"}
    done = []
    for k in fresh:
        if k in excluded:
            continue
        if f"{sw}/{k}" not in new:
            break
        done.append(k)
    return done, new


def summarize(V, n, pred, comps):
    bs = p24.boot(V, n)
    pt = {k: float(v.sum() / (n * n - n)) for k, v in V.items()}
    out = {"A": {k: {"A": pt[k], "ci95": p24.ci(bs[k])} for k in V}}
    for name, comp in comps:
        lo, hi = p24.ci(bs[pred] - bs[comp])
        out[name] = {"D": pt[pred] - pt[comp], "ci95": [lo, hi], "full_width": hi - lo}
    return out


def analyze(labels, src, pred_sw, tgt_sw):
    n = len(labels)
    P_acc = np.array([[src[f"{pred_sw}/{k}"]["units"][u][0] for u in KEEP] for k in labels])
    T_acc = np.array([[src[f"{tgt_sw}/{k}"]["units"][u][0] for u in KEEP] for k in labels])
    P_bpb = np.array([[-float(p24.R[pred_sw][k][f"bpb__{u}"]) for u in KEEP] for k in labels])
    unc = np.array([p24.bpb(pred_sw, k, ["bpb__uncheatable"]) for k in labels])
    obe = np.array([p24.bpb(pred_sw, k, ["bpb__obe_easy"]) for k in labels])

    bi = G.index("basic")
    in_a = {"acc": [], "unc": [], "D": []}
    in_b = {"acc": [], "unc": [], "D": []}
    for a, b in p24.SPLITS:
        ia = [KEEP.index(u) for u in a]
        ib = [KEEP.index(u) for u in b]
        va = float(p24.vmat(P_acc[:, ia].mean(1), T_acc[:, ib].mean(1)).sum() / (n * n - n))
        vu = float(p24.vmat(unc, T_acc[:, ib].mean(1)).sum() / (n * n - n))
        dst = in_a if "basic_skills_coding" in a else in_b
        dst["acc"].append(va)
        dst["unc"].append(vu)
        dst["D"].append(va - vu)

    G_P = np.column_stack([P_acc[:, idx].mean(1) for idx in G_IDX])
    G_T = np.column_stack([T_acc[:, idx].mean(1) for idx in G_IDX])
    G_PB = np.column_stack([P_bpb[:, idx].mean(1) for idx in G_IDX])
    V_gw = {k: np.zeros((n, n)) for k in ("acc", "unc", "obe", "skill")}
    for a, b in SPLITS_G:
        tb = G_T[:, b].mean(1)
        V_gw["acc"] += p24.vmat(G_P[:, a].mean(1), tb) / len(SPLITS_G)
        V_gw["unc"] += p24.vmat(unc, tb) / len(SPLITS_G)
        V_gw["obe"] += p24.vmat(obe, tb) / len(SPLITS_G)
        V_gw["skill"] += p24.vmat(G_PB[:, a].mean(1), tb) / len(SPLITS_G)
    gw = summarize(V_gw, n, "acc", [("D_primary", "unc"), ("D_obe_easy", "obe"), ("D_same_skill", "skill")])

    keep_nb = [u for u in KEEP if GROUP(u) != "basic"]
    G_nb = [g for g in G if g != "basic"]
    sp_nb = []
    for m in (6, 7):
        for c in combinations(range(13), m):
            a = [u for u in keep_nb if GROUP(u) in {G_nb[i] for i in c}]
            sp_nb.append((a, [u for u in keep_nb if u not in a]))
    V_nb = {k: np.zeros((n, n)) for k in ("acc", "unc", "obe", "skill")}
    for a, b in sp_nb:
        ia = [KEEP.index(u) for u in a]
        ib = [KEEP.index(u) for u in b]
        tb = T_acc[:, ib].mean(1)
        V_nb["acc"] += p24.vmat(P_acc[:, ia].mean(1), tb) / len(sp_nb)
        V_nb["unc"] += p24.vmat(unc, tb) / len(sp_nb)
        V_nb["obe"] += p24.vmat(obe, tb) / len(sp_nb)
        V_nb["skill"] += p24.vmat(P_bpb[:, ia].mean(1), tb) / len(sp_nb)
    nb = summarize(V_nb, n, "acc", [("D_primary", "unc"), ("D_obe_easy", "obe"), ("D_same_skill", "skill")])

    per_group = {}
    for i, g in enumerate(G):
        tg = G_T[:, i]
        per_group[g] = {
            "units": len(G_IDX[i]),
            "tgt_sd": float(tg.std(ddof=1)),
            "unc_to_tgt": float(p24.vmat(unc, tg).sum() / (n * n - n)),
            "self_acc_to_tgt": float(p24.vmat(G_P[:, i], tg).sum() / (n * n - n)),
        }
    basic_units = {}
    for ui in G_IDX[bi]:
        tu = T_acc[:, ui]
        basic_units[KEEP[ui]] = {
            "tgt_sd": float(tu.std(ddof=1)),
            "unc_to_tgt": float(p24.vmat(unc, tu).sum() / (n * n - n)),
            "self_acc_to_tgt": float(p24.vmat(P_acc[:, ui], tu).sum() / (n * n - n)),
        }

    rng = np.random.default_rng(221)
    d_unc_2w, d_sk_2w = [], []
    for _ in range(2000):
        mb = rng.integers(0, n, n)
        gb = rng.integers(0, 14, 14)
        counts = np.bincount(gb, minlength=14)
        present = np.flatnonzero(counts > 0)
        rng.shuffle(present)
        mid = len(present) // 2
        ga, gb_set = present[:mid], present[mid:]
        wa = np.zeros(len(KEEP))
        wb = np.zeros(len(KEEP))
        for g in ga:
            wa[G_IDX[g]] = counts[g]
        for g in gb_set:
            wb[G_IDX[g]] = counts[g]
        pa = (P_acc[mb] @ wa) / wa.sum()
        ps = (P_bpb[mb] @ wa) / wa.sum()
        tb = (T_acc[mb] @ wb) / wb.sum()
        ub = unc[mb]
        mask = mb[:, None] != mb[None, :]
        va = float(p24.vmat(pa, tb)[mask].mean())
        vu = float(p24.vmat(ub, tb)[mask].mean())
        vs = float(p24.vmat(ps, tb)[mask].mean())
        d_unc_2w.append(va - vu)
        d_sk_2w.append(va - vs)
    lo_u, hi_u = p24.ci(d_unc_2w)
    lo_s, hi_s = p24.ci(d_sk_2w)

    return {
        "mixtures": n,
        "basic_in_predictor_a": {k: float(np.mean(v)) for k, v in in_a.items()},
        "basic_in_target_b": {k: float(np.mean(v)) for k, v in in_b.items()},
        "equal_group_weighted": gw,
        "without_basic_skills": nb,
        "per_group": per_group,
        "basic_units": basic_units,
        "twoway_bootstrap_2000": {
            "D_primary_ci95": [lo_u, hi_u],
            "D_primary_width": hi_u - lo_u,
            "D_same_skill_ci95": [lo_s, hi_s],
            "D_same_skill_width": hi_s - lo_s,
        },
    }


def main():
    counts = Counter((len(a), len(b)) for a, b in p24.SPLITS)
    done24, new24 = load_prefix(p24.FRESH, p24.EXCLUDED, p24.NEW, p24.S)
    done28, new28 = load_prefix(p28.FRESH, p28.EXCLUDED, p28.NEW, p28.T)
    res = {
        "note": "Post hoc sensitivity to task-group weighting, basic_skills inclusion, and two-way mixture+group resampling",
        "splits_total": len(p24.SPLITS),
        "split_unit_counts": {f"{a}_{b}": c for (a, b), c in sorted(counts.items())},
        "splits_10_10": counts.get((10, 10), 0),
        "group_unit_counts": {g: len(idx) for g, idx in zip(G, G_IDX)},
        "part24": analyze(done24, {**p24.U, **new24}, p24.S, p24.M),
        "part28": analyze(done28, {**p28.U, **new28}, p28.P, p28.T),
    }
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    for name in ("part24", "part28"):
        r = res[name]
        print(name, "n=", r["mixtures"],
              "basic_A_D=", round(r["basic_in_predictor_a"]["D"], 4),
              "basic_B_D=", round(r["basic_in_target_b"]["D"], 4),
              "eq_grp_D=", round(r["equal_group_weighted"]["D_primary"]["D"], 4),
              r["equal_group_weighted"]["D_primary"]["ci95"],
              "no_basic_D=", round(r["without_basic_skills"]["D_primary"]["D"], 4),
              r["without_basic_skills"]["D_primary"]["ci95"],
              "2way=", [round(x, 4) for x in r["twoway_bootstrap_2000"]["D_primary_ci95"]])


if __name__ == "__main__":
    main()
