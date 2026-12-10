# Post hoc, not blind (prereg/p26b.md): known-truth row for Part 26, fit parameters of its 1,200 draws,
# Calvin's original lib/mariner against the port on noisy draws, and release checks the review cites.
import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ACCELERATE_NUM_THREADS"):
    os.environ[k] = "1"

import collections
import importlib
import json
import math
import sys
import time
import types
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from scipy import stats
from scipy.optimize import minimize_scalar

import p26_surrogate_noise as p

LOCAL = p.HERE / "local"
OUT = p.HERE / "results" / "p26_posthoc.json"
CALVIN = p.HERE / "third_party" / "mariner_e79d5aa"
SEED = 2026120927
SWARMS = 200
PROCS = 8
CUT = 0.9 * math.log(6.0)
OBJ = ("uncheatable", "obe_easy")
RAW = []
ST = {}


def search(*args, **kw):
    r = minimize_scalar(*args, **kw)
    RAW.append(math.exp(r.x))
    return r


p.minimize_scalar = search


def refit(d, Y, m, sd):
    RAW.clear()
    f = p.fit_objective(d, Y, m, sd)
    for t, raw in zip(f["tasks"], RAW, strict=True):
        t["raw_nu"] = raw
    return f


def params(f):
    out = []
    for t in f["tasks"]:
        flat = math.log(t["raw_nu"]) >= CUT
        assert t["nu"] == (1.5 if flat else t["raw_nu"])
        out.append([*t["shape"], t["gamma"], t["nu"], t["raw_nu"], flat, float(t["head"][2])])
    return out


def F(f, d, w):
    return float((p.predict(f, d["epw"], w / p.BLOCKS) @ d["a"])[0])


def tv(a, b):
    return 0.5 * float(np.abs(np.asarray(a) / p.BLOCKS - np.asarray(b) / p.BLOCKS).sum())


def setup(o):
    RAW.clear()
    st = p.setup(o)
    for t, raw in zip(st["f0"]["tasks"], RAW, strict=True):
        t["raw_nu"] = raw
    assert (st["w0"] == p.trained_counts(p.TRAINED[o])).all()
    d = st["d"]
    n = len(d["R"])
    st["cal"] = [r["run_label"] for r in p.rows(p.DATA / "swarm_qwen3_360m_1p6b" / "swarm_qwen3_360m_1p6b.csv") if r["fit_inclusion"] == "True"].index("baseline_proportional")
    st["mu"] = p.predict(st["f0"], d["epw"], d["W"], d["pf"])
    rng = np.random.default_rng([SEED, OBJ.index(o)])
    st["Z1"], st["A1"] = rng.standard_normal((SWARMS, len(d["Y"]), n)), rng.standard_normal((SWARMS, n))
    st["Z3"], st["A3"] = rng.standard_normal((SWARMS, len(d["Y"]), n)), rng.standard_normal((SWARMS, n))
    st["stored"] = {(r["level"], r["draw"]): r for r in map(json.loads, open(LOCAL / "p26_draws.jsonl")) if r["objective"] == o}
    return st


def init(states):
    ST.update(states)


def swarm(st, k):
    d, n = st["d"], len(st["d"]["R"])
    Rc = d["R"] - st["m"][None, :]
    Y1 = st["mu"] + (st["Z1"][k] @ Rc) / math.sqrt(n - 1)
    m1 = st["mu"][st["cal"]] + (st["A1"][k] @ Rc) / math.sqrt(n - 1) / math.sqrt(n)
    Y3 = Y1 + math.sqrt(2.0) * (st["Z3"][k] @ Rc) / math.sqrt(n - 1)
    m3 = m1 + math.sqrt(2.0) * (st["A3"][k] @ Rc) / math.sqrt(n - 1) / math.sqrt(n)
    f1 = refit(d, Y1, m1, st["sd"])
    f3 = refit(d, Y3, m3, st["sd"])
    return f1, p.propose(f1, d), f3, p.propose(f3, d)


def truth(o, i):
    st = ST[o]
    d, f0, w0 = st["d"], st["f0"], st["w0"]
    if i < 0:
        f = refit(d, st["mu"], st["mu"][st["cal"]], st["sd"])
        w = p.propose(f, d)
        return dict(w=w.tolist(), f0_w=F(f0, d, w), f_w0=F(f, d, w0), f_w=F(f, d, w), p=params(f))
    out = [swarm(st, k) for k in (2 * i, 2 * i + 1)]
    rows = [dict(k=k, w1=w1.tolist(), w3=w3.tolist(), f0_w1=F(f0, d, w1), f0_w3=F(f0, d, w3), f1_w0=F(f1, d, w0), f1_w1=F(f1, d, w1), f1_w3=F(f1, d, w3),
                 f3_w1=F(f3, d, w1), f3_w3=F(f3, d, w3), p1=params(f1), p3=params(f3)) for k, (f1, w1, f3, w3) in zip((2 * i, 2 * i + 1), out)]
    (fa, wa, _, _), (fb, wb, _, _) = out
    return dict(swarms=rows, fa_wb=F(fa, d, wb), fb_wa=F(fb, d, wa))


def draw_params(o, level, k):
    st = ST[o]
    d = st["d"]
    Rc = d["R"] - st["m"][None, :]
    n = len(Rc)
    c = p.LEVELS[level] * st["scale"][level]
    Y = d["Y"] + c * (st["Z"][k] @ Rc) / math.sqrt(n - 1)
    m = st["m"] + c * (st["Z2"][k] @ Rc) / math.sqrt(n - 1) / math.sqrt(n)
    f = refit(d, Y, m, st["scale"][level] * st["sd"])
    return dict(p=params(f), task_w0=p.predict(f, d["epw"], st["w0"] / p.BLOCKS)[0].tolist(), fk_w0=F(f, d, st["w0"]), fk_wk=F(f, d, np.array(st["stored"][(level, k)]["counts"])))


class Col:
    def __init__(self, x):
        self.x = x

    def to_numpy(self, dtype=float):
        return np.asarray(self.x, dtype)


def calvin():
    if "mariner" not in sys.modules:
        for name in ("pandas", "sklearn", "sklearn.cluster"):
            sys.modules[name] = types.ModuleType(name)
        sys.modules["pandas"].DataFrame = object
        sys.modules["sklearn.cluster"].KMeans = None
        pkg = types.ModuleType("mariner")
        pkg.__path__ = [str(CALVIN)]
        sys.modules["mariner"] = pkg
    return [importlib.import_module("mariner." + m) for m in ("model", "fit", "optimize")]


def orig(o, k):
    model, fit, optimize = calvin()
    st = ST[o]
    d, f0, w0, sd = st["d"], st["f0"], st["w0"], st["sd"]
    Rc = d["R"] - st["m"][None, :]
    n = len(Rc)
    Y, m = d["Y"], st["m"]
    if k >= 0:
        c = p.LEVELS["B"] * st["scale"]["B"]
        Y = d["Y"] + c * (st["Z"][k] @ Rc) / math.sqrt(n - 1)
        m = st["m"] + c * (st["Z2"][k] @ Rc) / math.sqrt(n - 1) / math.sqrt(n)
    sw = model.Swarm(tuple(d["ids"]), tuple(d["buckets"]), d["W"], d["epw"], d["pf"], {t: Col(Y[:, i]) for i, t in enumerate(d["names"])}, np.arange(len(Y)) == st["cal"])
    anchors = {t: model.Anchor(float(m[i]), float(st["scale"]["B"] * sd[i])) for i, t in enumerate(d["names"])}
    fo = fit.fit_objective(sw, model.Objective(o, tuple(d["names"]), d["a"]), anchors, d["folds"])
    wo = optimize.propose(fo, sw.weights).counts
    fp = refit(d, Y, m, st["scale"]["B"] * sd)
    wp = p.propose(fp, d)
    pp = params(fp)
    row = dict(discrete_equal=all((t.shape.rho, t.shape.kappa, t.shape.tau, t.gamma) == tuple(q[:4]) for t, q in zip(fo.tasks, pp)),
               flat_equal=all(t.flat_profile == q[6] for t, q in zip(fo.tasks, pp)), flat_tasks=sum(q[6] for q in pp),
               max_nu_gap=max(abs(t.nu - q[4]) for t, q in zip(fo.tasks, pp)), max_phi_gap=max(abs(t.head.phi - q[7]) for t, q in zip(fo.tasks, pp)),
               max_coef_gap=max(float(np.abs(t.head.coefficients - q["head"][1]).max()) for t, q in zip(fo.tasks, fp["tasks"])),
               max_intercept_gap=max(abs(t.head.intercept - q["head"][0]) for t, q in zip(fo.tasks, fp["tasks"])),
               pred_gap_at_original_proposal=abs(float(fo.predict((wo / p.BLOCKS)[None])[0]) - F(fp, d, wo)), proposal_buckets_off=int((wo != wp).sum()))
    if k < 0:
        row["port_buckets_off_trained"] = int((wp != w0).sum())
    else:
        s = st["stored"][("B", k)]
        cr = 0.5 * ((F(f0, d, wp) - F(f0, d, w0)) + (F(fp, d, w0) - F(fp, d, wp)))
        row.update(port_buckets_off_stored=int((wp != np.array(s["counts"])).sum()), port_tv_gap=abs(tv(wp, w0) - s["tv"]), port_cross_regret_gap=abs(cr - s["cross_regret"]))
    return row


def job(j):
    t = time.time()
    r = truth(*j[1:]) if j[0] == "truth" else draw_params(*j[1:]) if j[0] == "params" else orig(*j[1:])
    return dict(job=list(j), seconds=time.time() - t, **r)


def run(jobs, objs, path):
    t = time.time()
    done = {tuple(json.loads(l)["job"]) for l in open(path)} if path.exists() else set()
    jobs = [j for j in jobs if j not in done]
    states = {o: setup(o) for o in objs}
    print("setup", round(time.time() - t), "jobs", len(jobs), flush=True)
    with Pool(PROCS, initializer=init, initargs=(states,)) as pool, open(path, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(i + 1, len(jobs), r["job"], round(r["seconds"]), round(time.time() - t), flush=True)


def dist(x, sig, rng):
    x = np.asarray(x, float)
    q = float(np.quantile(x, 0.95))
    b = [np.quantile(rng.choice(x, len(x)), 0.95) for _ in range(2000)]
    ci = [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]
    return dict(n=len(x), median=float(np.median(x)), mean=float(x.mean()), q95=q, q95_ci95=ci, above_1sd=int((x > sig).sum()),
                sd_units=dict(median=float(np.median(x)) / sig, mean=float(x.mean()) / sig, q95=q / sig, q95_ci95=[ci[0] / sig, ci[1] / sig]))


def mean_t(x, sig):
    x = np.asarray(x, float)
    return dict(mean=float(x.mean()), mean_units=float(x.mean()) / sig, sd=float(x.std(ddof=1)), share_above_0=float((x > 0).mean()), t=float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))))


def label(q, sig):
    return "single runs enough" if q < 0.5 * sig else "repeats or noise-aware fit" if q > sig else "borderline"


def truth_summary(o, st, g, rng):
    path = LOCAL / f"p26_truth_{o}.jsonl"
    if not path.exists():
        return None
    R = {tuple(r["job"]): r for r in map(json.loads, open(path))}
    d, f0, w0, sig = st["d"], st["f0"], st["w0"], st["sig"]
    f00 = F(f0, d, w0)
    P = [R[("truth", o, i)] for i in range(SWARMS // 2) if ("truth", o, i) in R]
    S = [s for r in P for s in r["swarms"]]
    nf = R.get(("truth", o, -1))
    out = dict(swarms=len(S), pairs=len(P),
               regret=dist([s["f0_w1"] - f00 for s in S], sig, rng),
               pair_cross_regret=dist([0.5 * ((r["fa_wb"] - r["swarms"][0]["f1_w1"]) + (r["fb_wa"] - r["swarms"][1]["f1_w1"])) for r in P], sig, rng),
               level_b_recipe_cross_regret=dist([0.5 * ((s["f1_w3"] - s["f1_w1"]) + (s["f3_w1"] - s["f3_w3"])) for s in S], sig, rng),
               level_b_recipe_regret=dist([s["f0_w3"] - f00 for s in S], sig, rng))
    for name, x in (("tv_to_truth", [tv(s["w1"], w0) for s in S]), ("pair_tv", [tv(r["swarms"][0]["w1"], r["swarms"][1]["w1"]) for r in P]), ("level_b_recipe_tv", [tv(s["w1"], s["w3"]) for s in S])):
        out[name] = dict(median=float(np.median(x)), share_le_0p10=float(np.mean(np.array(x) <= 0.10)))
    own = np.array([s["f1_w1"] for s in S])
    out.update(own_prediction_sd=float(own.std(ddof=1)), own_prediction_sd_units=float(own.std(ddof=1)) / sig,
               truth_minus_own_prediction=mean_t([s["f0_w1"] - s["f1_w1"] for s in S], sig), shift_at_true_optimum=mean_t([s["f1_w0"] - f00 for s in S], sig),
               rule_would_say=dict(regret=label(out["regret"]["q95"], sig), pair_cross_regret=label(out["pair_cross_regret"]["q95"], sig)))
    lo = min(out["regret"]["sd_units"]["q95"], out["pair_cross_regret"]["sd_units"]["q95"])
    out["range_q95_units"] = sorted([lo, g["levels"]["B"]["cross_regret"]["q95_over_sigma_1"]])
    flat0 = [q[6] for q in params(f0)]
    out["tasks_at_default"] = dict(truth=sum(flat0), f1_mean=float(np.mean([sum(q[6] for q in s["p1"]) for s in S])))
    out["reset_rate_f1"] = {n: float(np.mean([s["p1"][i][6] for s in S])) for i, n in enumerate(d["names"])}
    if nf:
        out["noise_free"] = dict(tv_to_truth=tv(nf["w"], w0), regret=nf["f0_w"] - f00, regret_units=(nf["f0_w"] - f00) / sig, shift_at_true_optimum=nf["f_w0"] - f00,
                                 truth_minus_own_prediction=nf["f0_w"] - nf["f_w"], tasks_at_default=sum(q[6] for q in nf["p"]),
                                 nu={n: q[4] for n, q in zip(d["names"], nf["p"])} if o == "uncheatable" else None)
    return out


def params_summary(o, st, g, near):
    path = LOCAL / f"p26_draw_params_{o}.jsonl"
    if not path.exists():
        return None
    R = {(r["job"][2], r["job"][3]): r for r in map(json.loads, open(path))}
    d, f0, w0, sig = st["d"], st["f0"], st["w0"], st["sig"]
    names, a = d["names"], d["a"]
    f00 = F(f0, d, w0)
    P0 = params(f0)
    flat0 = np.array([q[6] for q in P0])
    t0 = p.predict(f0, d["epw"], w0 / p.BLOCKS)[0]
    out = dict(calvin={n: dict(shape=q[:3], gamma=q[3], nu=q[4], raw_nu=q[5], flat=q[6], phi=q[7]) for n, q in zip(names, P0)}, cut=math.exp(CUT), levels={})
    for L in "ABC":
        rows = [R[(L, k)] for k in range(p.DRAWS) if (L, k) in R]
        if not rows:
            continue
        s1 = g["levels"][L]["sigma_1"]
        S = [st["stored"][(L, r["job"][3])] for r in rows]
        flat = np.array([[q[6] for q in r["p"]] for r in rows])
        nu = np.array([[q[4] for q in r["p"]] for r in rows])
        phi = np.array([[q[7] for q in r["p"]] for r in rows])
        shapes = np.array([[tuple(q[:4]) != tuple(q0[:4]) for q, q0 in zip(r["p"], P0)] for r in rows])
        con = (np.array([r["task_w0"] for r in rows]) - t0[None, :]) * a[None, :]
        sh = np.array([s["fk_w0"] - s["f0_w0"] for s in S])
        own = np.array([s["fk_wk"] for s in S])
        cr = np.array([s["cross_regret"] for s in S])
        top = np.argsort(-np.abs(con.mean(0)))[:5]
        lv = dict(draws=len(rows), max_fk_w0_gap=max(abs(r["fk_w0"] - s["fk_w0"]) for r, s in zip(rows, S)), max_fk_wk_gap=max(abs(r["fk_wk"] - s["fk_wk"]) for r, s in zip(rows, S)),
                  reset_rate={n: float(flat[:, i].mean()) for i, n in enumerate(names)}, shape_or_gamma_changed={n: float(shapes[:, i].mean()) for i, n in enumerate(names)},
                  shift=mean_t(sh, sig), largest_mean_contributions={names[i]: float(con[:, i].mean()) for i in top},
                  newly_at_default=np.quantile((flat & ~flat0).sum(1), [0, 0.5, 1]).tolist(), newly_off_default=np.quantile((~flat & flat0).sum(1), [0, 0.5, 1]).tolist())
        if o == "uncheatable":
            i = names.index("uncheatable/arxiv_computer_science")
            for name, m in (("reset", flat[:, i]), ("kept", ~flat[:, i])):
                lv["arxiv_cs_" + name] = dict(n=int(m.sum()), shift=mean_t(sh[m], sig), own_prediction_sd=float(own[m].std(ddof=1)), own_prediction_sd_units=float(own[m].std(ddof=1)) / sig,
                                              shift_sd_units=float(sh[m].std(ddof=1)) / sig, cross_regret_q95_units=float(np.quantile(cr[m], 0.95)) / s1, cross_regret_above_1sd=int((cr[m] > s1).sum()),
                                              task_contribution_mean=float(con[m, i].mean()), task_phi_change_mean=float((phi[m, i] - P0[i][7]).mean()))
            j = names.index("uncheatable/github_cpp")
            lv["github_cpp"] = dict(calvin_nu=P0[j][4], nu_median=float(np.median(nu[:, j])), nu_q10_q90=np.quantile(nu[:, j], [0.1, 0.9]).tolist(), share_nu_below_calvin=float((nu[:, j] < P0[j][4]).mean()),
                                    contribution=mean_t(con[:, j], sig), corr_contribution_shift=float(np.corrcoef(con[:, j], sh)[0, 1]), corr_phi_shift=float(np.corrcoef(phi[:, j], sh)[0, 1]))
            lv["own_prediction_sd_units_all"] = float(own.std(ddof=1)) / sig
        else:
            j = names.index("basic_skills_string_operations")
            lv["basic_skills_string_operations"] = dict(calvin_nu=P0[j][4], reset_rate=float(flat[:, j].mean()), contribution=mean_t(con[:, j], sig),
                                                        contribution_when_reset=float(con[flat[:, j], j].mean()) if flat[:, j].any() else None)
        out["levels"][L] = lv
    out["nearest_cut"] = [dict(task=names[i], calvin_nu=P0[i][4], calvin_raw_nu=P0[i][5], calvin_flat=P0[i][6], reset_rate={L: v["reset_rate"][names[i]] for L, v in out["levels"].items()}) for i in near]
    return out


def profile(st, idx):
    d = st["d"]
    E = d["W"] * d["epw"][None, :] / d["pf"]
    out = {}
    for i in idx:
        t = st["f0"]["tasks"][i]
        X = p.design(E, t["shape"])
        out[d["names"][i]] = {f"{nu:.3f}": p.cv(X, d["Y"][:, i], t["gamma"], st["m"][i], st["sd"][i], nu, d["folds"]) for nu in sorted({1.5, 2.5, 4.0, math.exp(CUT), 6.0, t["raw_nu"]})}
    return out


def stored_summary(o, st, g, rng):
    out = {}
    D = [r for r in map(json.loads, open(LOCAL / "p26_draws.jsonl")) if r["objective"] == o]
    for L in "ABC":
        rs = g["levels"][L]["per_draw"]
        s1 = g["levels"][L]["sigma_1"]
        cr = np.array([r["cross_regret"] for r in rs])
        n = len(cr)
        srt = np.sort(cr)
        boot = np.array([np.quantile(rng.choice(cr, n), 0.95) for _ in range(2000)])
        sh = np.array([r["fk_w0"] - r["f0_w0"] for r in rs])
        jl = sorted([r for r in D if r["level"] == L], key=lambda r: r["draw"])
        out[L] = dict(sigma_1=s1, q95=float(np.quantile(cr, 0.95)), q95_units=float(np.quantile(cr, 0.95)) / s1, median_units=float(np.median(cr)) / s1, above_1sd=int((cr > s1).sum()),
                      q95_order_ci_units=[srt[int(stats.binom.ppf(0.025, n, 0.95)) - 1] / s1, srt[min(n - 1, int(stats.binom.ppf(0.975, n, 0.95)))] / s1],
                      boot_share_q95_above_1sd=float((boot > s1).mean()), shift_at_w0=mean_t(sh, st["sig"]), own_prediction_sd=g["levels"][L]["predicted"]["fk_wk_sd"],
                      corr_tv_cross_regret=float(np.corrcoef([r["tv"] for r in rs], cr)[0, 1]), tv_median=g["levels"][L]["tv"]["median"], tv_share_le_0p10=g["levels"][L]["tv"]["share_le_0p10"],
                      jsonl_equals_json=len(jl) == n and all(a["tv"] == b["tv"] and a["cross_regret"] == b["cross_regret"] and a["fk_w0"] == b["fk_w0"] for a, b in zip(jl, rs)))
    W = np.array([r["counts"] for r in D if r["level"] == "A"]) / p.BLOCKS
    out["level_A_pair_tv_median"] = float(np.median(0.5 * np.abs(W[:, None, :] - W[None, :, :]).sum(2)[np.triu_indices(len(W), 1)]))
    b = g["levels"]["B"]["buckets"]
    moves = {k: dict(w0=v["w0"], mean=v["mean"], sd=v["sd"], move_in_sd=(v["w0"] - v["mean"]) / v["sd"]) for k, v in b.items()}
    out["level_B_largest_mean_moves"] = dict(sorted(moves.items(), key=lambda kv: -abs(kv[1]["w0"] - kv[1]["mean"]))[:3])
    out["level_B_largest_sd"] = {k: v["sd"] for k, v in sorted(b.items(), key=lambda kv: -kv[1]["sd"])[:3]}
    df = len(st["d"]["R"]) - 1
    out["sigma_1_ci95"] = dict(df=df, ci=[st["sig"] * math.sqrt(df / stats.chi2.ppf(0.975, df)), st["sig"] * math.sqrt(df / stats.chi2.ppf(0.025, df))])
    ref = g["reference"]
    out["olmix_gap"] = ref["f0_olmix"] - ref["f0_w0"]
    out["olmix_gap_over_level_B_q95"] = out["olmix_gap"] / out["B"]["q95"]
    return out


def release():
    D = p.DATA
    sw = p.rows(D / "swarm_qwen3_360m_1p6b" / "swarm_qwen3_360m_1p6b.csv")
    out = dict(swarm_runs=len(sw), swarm_trainer_seeds=sorted({r["trainer_seed"] for r in sw}), swarm_distinct_data_seeds=len({r["data_seed"] for r in sw}))
    lc = [r for r in pq.read_table(D / "fits" / "fits_learning_curves.parquet").to_pylist() if (r["study"], r["model"], r["evaluation"], r["stratum"], r["k"]) == ("mariner_regmix_oof", "mariner", "oof", "pooled", 279)]
    out["oof_rmse_over_repeat_sd_k279"] = {o: float(np.mean([r["rmse_over_repeat_sd"] for r in lc if r["target"] == o])) for o in OBJ}
    H = [r for r in p.rows(D / "heldout" / "heldout.csv") if r["swarm"] == "qwen3_360m_1p6b" and r["proposal_method"] == "center_control"]
    mixes = sorted({r["mixture_id"] for r in H})
    reps = [r for r in sw if r["design_kind"] == "repeat"]
    out["center_controls"] = dict(mixtures=mixes, trainer_seeds=sorted({r["trainer_seed"] for r in H}), data_seeds_per_mixture=[len({r["data_seed"] for r in H if r["mixture_id"] == m}) for m in mixes])
    for o in OBJ:
        x = [[float(r["bpb__" + o]) for r in H if r["mixture_id"] == m] for m in mixes] + [[float(r["bpb__" + o]) for r in reps]]
        out["center_controls"][o] = dict(sd=[float(np.std(v, ddof=1)) for v in x], runs=[len(v) for v in x], bartlett_p=float(stats.bartlett(*x).pvalue))
    V = p.rows(D / "validation_3e18" / "validation_3e18.csv")
    G = collections.defaultdict(list)
    for r in V:
        G[r["mixture_id"]].append(r)
    obs = {r["observation_id"]: r for r in V}
    gaps = {}
    for r in pq.read_table(D / "fits" / "fits_proposal_predictions.parquet").to_pylist():
        v = obs.get(r["observation_id"])
        if r["own_prediction"] and v and v["method"] in ("mariner", "mariner_variant") and r["objective"] in OBJ:
            gaps.setdefault((r["objective"], v["mixture_id"], r["predictor"] == "mariner"), []).append(np.mean([float(x["bpb__" + r["objective"]]) for x in G[v["mixture_id"]]]) - r["predicted_bpb"])
    out["trained_minus_own_prediction"] = {}
    for o in OBJ:
        for name, keep in (("released_predictor", (True,)), ("all_mariner_family", (True, False))):
            x = np.array([np.mean(v) for k, v in gaps.items() if k[0] == o and k[2] in keep])
            out["trained_minus_own_prediction"].setdefault(o, {})[name] = dict(mixtures=len(x), above_0=int((x > 0).sum()), median=float(np.median(x)),
                                                                                same_within_mixture=all(np.ptp(v) < 1e-9 for k, v in gaps.items() if k[0] == o and k[2] in keep))
        out["trained_minus_own_prediction"][o]["released"] = float(np.mean(gaps[(o, p.TRAINED[o], True)]))
    buckets = [r["bucket_id"] for r in p.rows(D / "partition" / "partition.csv")]
    w = lambda m: np.array([float(G[m][0]["w__" + b]) for b in buckets]) * p.BLOCKS
    P27 = json.load(open(p.HERE / "results" / "p27_validation_audit.json"))
    out["variants_near_released"] = {}
    for o, key in (("uncheatable", "V_u_on_uncheatable"), ("obe_easy", "V_o_on_obe_easy")):
        rows = [(tv(w(r["mixture_id"]), w(p.TRAINED[o])), r["d"], r["label"], r["n"]) for r in P27["comparisons"][key]["rows"]]
        near = [x for x in rows if x[0] <= 0.10]
        out["variants_near_released"][o] = dict(variants=len(rows), within_tv_0p10=len(near), d_min=min(x[1] for x in near), d_max=max(x[1] for x in near),
                                                separated_within=sum(x[2] != "not separated" for x in near), spearman_tv_d=float(stats.spearmanr([x[0] for x in rows], [x[1] for x in rows])[0]))
        tr = [float(r["bpb__" + o]) for r in G[p.TRAINED[o]]]
        out.setdefault("trained_proposal", {})[o] = dict(runs=len(tr), mean=float(np.mean(tr)), sd=float(np.std(tr, ddof=1)))
        out.setdefault("p27_3v3_critical_gap", {})[o] = P27["yardstick"]["all_rows"][o]["resolvable_gap"]["3v3"]["critical"]
    for o in OBJ:
        d = p.load(o)
        sp = {(r["observation_id"], r["task_id"]): r["predicted_bpb"] for r in pq.read_table(D / "fits" / "fits_swarm_predictions.parquet").to_pylist() if r["objective"] == o}
        pred = np.array([[sp[(i, n)] for n in d["names"]] for i in d["ids"]]) @ d["a"]
        out.setdefault("in_sample_objective_rmse", {})[o] = float(np.sqrt(np.mean((pred - d["Y"] @ d["a"]) ** 2)))
    return out


def summarize():
    rng = np.random.default_rng(SEED)
    J = json.load(open(p.OUT))
    res = dict(part="26b", post_hoc=True, prereg="experiments/marin_seed_noise/prereg/p26b.md", seed=SEED, swarms=SWARMS, objectives={})
    for o in OBJ:
        st, g = setup(o), J["objectives"][o]
        P0 = params(st["f0"])
        near = sorted([i for i, q in enumerate(P0) if not q[6]], key=lambda i: -P0[i][4])[:5] + sorted([i for i, q in enumerate(P0) if q[6]], key=lambda i: P0[i][5])[:5]
        res["objectives"][o] = dict(sigma_1=st["sig"], f0_w0=F(st["f0"], st["d"], st["w0"]), stored_draws=stored_summary(o, st, g, rng), truth=truth_summary(o, st, g, rng),
                                    draw_params=params_summary(o, st, g, near), cv_profile=profile(st, range(len(P0)) if o == "uncheatable" else near))
    path = LOCAL / "p26_orig_check.jsonl"
    res["orig_check"] = sorted([{k: v for k, v in r.items()} for r in map(json.loads, open(path))], key=lambda r: (r["job"][1], r["job"][2])) if path.exists() else None
    res["release"] = release()
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print("wrote", OUT)


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "orig":
        run([("orig", "uncheatable", k) for k in range(-1, 8)] + [("orig", "obe_easy", k) for k in range(-1, 4)], OBJ, LOCAL / "p26_orig_check.jsonl")
    if kind == "truth":
        run([("truth", sys.argv[2], i) for i in range(-1, SWARMS // 2)], [sys.argv[2]], LOCAL / f"p26_truth_{sys.argv[2]}.jsonl")
    if kind == "params":
        run([("params", sys.argv[2], L, k) for L in sys.argv[3].split(",") for k in range(p.DRAWS)], [sys.argv[2]], LOCAL / f"p26_draw_params_{sys.argv[2]}.jsonl")
    if kind == "summarize":
        summarize()
