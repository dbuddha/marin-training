# Fit and optimizer: a numpy/scipy copy of lib/mariner (fit.py, model.py,
# optimize.py) from marin-community/marin at e79d5aa7e458406c59afdbe2e19b8bff51881599
# (branch calvin/mariner-release). Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0.
# Changes: pandas and scikit-learn removed; the inner folds come from Calvin's
# committed final_inner labels (p26_fold_labels.csv). The gate checks exactness.
import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "ACCELERATE_NUM_THREADS"):
    os.environ[k] = "1"

import csv
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize, minimize_scalar, nnls
from scipy.special import xlogy

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "marin_mixture_research" / "data" / "mariner-data" / "data"
OUT = HERE / "results" / "p26_surrogate_noise.json"
TRAINED = {"uncheatable": "mix_4c2c8b25f9e6d5ca", "obe_easy": "mix_dcbcb8cd4cfc72df"}
OLMIX = {"uncheatable": "mix_645a3bf43226a443", "obe_easy": "mix_40fb2116404045a4"}
P25 = {"uncheatable": ("Calvin ladder 3e18, trainer seeds (Part 17)", "uncheatable_bpb"), "obe_easy": ("Calvin ladder 3e18, trainer seeds (Part 17)", "obe_easy_bpb")}
DRAWS = 200
SEED = 2026120926

RHO = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
KAPPA = (0.3, 0.5, 0.7, 1.0)
TAU = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
GAMMA = (0.0, 1e-3, 1e-2, 0.1, 1.0)
SHAPES = tuple((r, k, t) for r in RHO for k in KAPPA for t in TAU)
BLOCKS = 2048


def rows(path):
    return list(csv.DictReader(open(path)))


def load(objective):
    part = rows(DATA / "partition" / "partition.csv")
    buckets = [p["bucket_id"] for p in part]
    epw = np.array([float(p["epochs_per_unit_weight"]) for p in part])
    tasks = [t for t in rows(DATA / "tasks" / "tasks.csv") if t["objective"] == objective]
    names = [t["task_id"] for t in tasks]
    a = np.array([float(t["aggregate_weight"]) for t in tasks])
    table = rows(DATA / "swarm_qwen3_360m_1p6b" / "swarm_qwen3_360m_1p6b.csv")
    fit = [r for r in table if r["fit_inclusion"] == "True"]
    W = np.array([[float(r["w__" + b]) for b in buckets] for r in fit])
    pf = np.array([[float(r["pf__" + b]) for b in buckets] for r in fit])
    Y = np.array([[float(r["bpb__" + t]) for t in names] for r in fit])
    calib = np.array([r["run_label"] == "baseline_proportional" for r in fit])
    reps = [r for r in table if r["design_kind"] == "repeat"]
    if objective == "uncheatable":
        ids = {r["observation_id"] for r in table}
        reps += [r for r in rows(DATA / "ladder" / "ladder.csv") if r["method"] == "proportional" and float(r["compute_flops"]) == 3e18 and r["observation_id"] not in ids]
        assert len(reps) == 11
    R = np.array([[float(r["bpb__" + t]) for t in names] for r in reps])
    labels = {r["observation_id"]: int(r["final_inner"]) for r in csv.DictReader(l for l in open(HERE / "p26_fold_labels.csv") if not l.startswith("#"))}
    lab = np.array([labels[r["observation_id"]] for r in fit])
    assert ((lab == -1) == calib).all()
    folds = tuple((np.flatnonzero(lab != i), np.flatnonzero(lab == i)) for i in range(3))
    return dict(ids=[r["observation_id"] for r in fit], buckets=buckets, epw=epw, names=names, a=a, W=W, pf=pf, Y=Y, R=R, folds=folds)


def benefit(E, rho, kappa):
    return -np.expm1(-(np.maximum(rho * E, 0.0) ** kappa))


def harm(E, tau):
    return np.logaddexp(np.log1p(np.maximum(E, 0.0)) - tau, 0.0) ** 2


def design(E, s):
    return np.hstack([-benefit(E, s[0], s[1]), harm(E, s[2])])


def floor(y, anchor, sd, nu):
    gap = anchor - float(np.min(y))
    if gap <= 0.0:
        gap = max(float(np.std(y)), 1e-3 * abs(anchor), 1e-6)
    return anchor - max(nu * gap, 3.0 * sd)


def solve(X, t, gamma):
    w = X.shape[1]
    m = X.mean(axis=0)
    tm = float(t.mean())
    A = X - m[None, :]
    b = t - tm
    if gamma > 0.0:
        A = np.vstack([A, np.diag(np.full(w, math.sqrt(gamma)))])
        b = np.concatenate([b, np.zeros(w)])
    if A.shape[0] > 2 * w:
        Q, Rr = np.linalg.qr(A, mode="reduced")
        A, b = Rr, Q.T @ b
    c, _ = nnls(A, b, maxiter=200 * w)
    return tm - float(m @ c), c


def head(X, y, gamma, anchor, sd, nu):
    phi = floor(y, anchor, sd, nu)
    c0, c = solve(X, np.log(np.maximum(y - phi, 1e-9)), gamma)
    return c0, c, phi


def predict_head(h, X):
    return h[2] + np.exp(np.clip(h[0] + X @ h[1], -30.0, 30.0))


def cv(X, y, gamma, anchor, sd, nu, folds):
    err = 0.0
    n = 0
    for tr, va in folds:
        p = predict_head(head(X[tr], y[tr], gamma, anchor, sd, nu), X[va])
        if not np.isfinite(p).all():
            return float("inf")
        err += float(np.sum((p - y[va]) ** 2))
        n += len(va)
    return math.sqrt(err / n)


def fit_task(E, y, anchor, sd, folds, mats):
    best = None
    for i, s in enumerate(SHAPES):
        for j, g in enumerate(GAMMA):
            c = (cv(mats[i], y, g, anchor, sd, 2.5, folds), i, j)
            if best is None or c < best:
                best = c
    X, g = mats[best[1]], GAMMA[best[2]]

    def obj(lnu):
        v = cv(X, y, g, anchor, sd, math.exp(lnu), folds)
        return v if math.isfinite(v) else 1e3

    r = minimize_scalar(obj, bounds=(0.0, math.log(6.0)), method="bounded", options={"maxiter": 24, "xatol": 0.02})
    nu = float(math.exp(r.x))
    flat = math.log(nu) >= 0.9 * math.log(6.0)
    if flat:
        nu = 1.5
    return dict(shape=SHAPES[best[1]], gamma=g, nu=nu, head=head(X, y, g, anchor, sd, nu))


def predict(fit, epw, w, pf=None):
    E = np.atleast_2d(w) * epw[None, :]
    if pf is not None:
        E = E / pf
    E = E[:, None, :]
    rho, kappa, tau = (np.array([t["shape"][i] for t in fit["tasks"]]) for i in range(3))
    c0 = np.array([t["head"][0] for t in fit["tasks"]])
    C = np.stack([t["head"][1] for t in fit["tasks"]])
    phi = np.array([t["head"][2] for t in fit["tasks"]])
    cols = np.concatenate([-benefit(E, rho[None, :, None], kappa[None, :, None]), harm(E, tau[None, :, None])], axis=2)
    return phi[None, :] + np.exp(np.clip(c0[None, :] + np.einsum("nck,ck->nc", cols, C), -30.0, 30.0))


def fit_objective(d, Y, anchors, sds):
    E = d["W"] * d["epw"][None, :] / d["pf"]
    mats = [design(E, s) for s in SHAPES]
    return dict(tasks=[fit_task(E, Y[:, k], anchors[k], sds[k], d["folds"], mats) for k in range(Y.shape[1])])


def project(w, nat):
    if w.min() >= 0 and max(abs(w.sum() - 1), -w.min(), np.max(w - 1)) <= 1e-12:
        return w.copy()
    r = minimize(lambda c: 0.5 * float(np.square(c - w).sum()), nat, jac=lambda c: c - w, bounds=[(0.0, 1.0)] * len(w),
                 constraints={"type": "eq", "fun": lambda c: c.sum() - 1, "jac": lambda c: np.ones_like(c)}, method="SLSQP", options={"maxiter": 200, "ftol": 1e-13})
    assert r.success and max(abs(r.x.sum() - 1), -r.x.min(), np.max(r.x - 1)) <= 1e-10
    return r.x


def propose(fit, d):
    epw, a = d["epw"], d["a"]
    f = lambda w: predict(fit, epw, w) @ a
    nat = (1.0 / epw) / (1.0 / epw).sum()
    idx = np.random.default_rng(20_260_906).choice(len(d["W"]), 4, replace=False)
    starts = [project(r, nat) for r in (nat, *d["W"][idx])]

    def run(start, opts):
        r = minimize(lambda w: float(f(w[None])[0]) + 0.0 * float(xlogy(w, w / nat).sum()), start, method="SLSQP", bounds=[(0.0, 1.0)] * len(start),
                     constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}, options=opts)
        viol = float(max(abs(r.x.sum() - 1), -r.x.min(), np.max(r.x - 1)))
        w = project(r.x, nat)
        return w, (viol > 1e-6, float(f(w[None])[0]) + 0.0 * float(xlogy(w, w / nat).sum()))

    sols, recs = [], []
    for s in starts:
        w, k = run(s, {"maxiter": 500, "ftol": 1e-11, "eps": 1e-8})
        sols.append(w)
        recs.append(k)
    for i, s in enumerate(list(sols)):
        w, k = run(s, {"maxiter": 2000, "ftol": 1e-10, "eps": 1e-6})
        if k <= recs[i]:
            sols[i], recs[i] = w, k
    ok = [i for i in range(len(recs)) if not recs[i][0]]
    w = sols[min(ok, key=lambda i: recs[i][1])]
    target = w * BLOCKS
    n = np.floor(target).astype(np.int64)
    while n.sum() < BLOCKS:
        n[int(np.argmax(target - n))] += 1
    cur = float(f((n / BLOCKS)[None])[0])
    for _ in range(4 * BLOCKS):
        moves = [(i, j) for i in np.flatnonzero(n > 0) for j in np.flatnonzero(n < BLOCKS) if i != j]
        P = np.repeat(n[None], len(moves), axis=0)
        for m, (i, j) in enumerate(moves):
            P[m, i] -= 1
            P[m, j] += 1
        v = f(P / BLOCKS)
        c = int(np.argmin(v))
        if float(v[c]) >= cur - 1e-13:
            break
        n, cur = P[c].copy(), float(v[c])
    return n


def anchors_of(R):
    cols = [np.ascontiguousarray(R[:, k]) for k in range(R.shape[1])]
    m = np.array([c.sum() / len(c) for c in cols])
    return m, np.array([math.sqrt(((c - c.sum() / len(c)) ** 2).sum() / (len(c) - 1)) for c in cols])


def trained_counts(mix):
    buckets = [p["bucket_id"] for p in rows(DATA / "partition" / "partition.csv")]
    r = next(r for r in rows(DATA / "validation_3e18" / "validation_3e18.csv") if r["mixture_id"] == mix)
    b = np.array([float(r["w__" + k]) for k in buckets]) * BLOCKS
    assert (b == np.rint(b)).all()
    return np.rint(b).astype(np.int64)


def gate(objective):
    d = load(objective)
    m, s = anchors_of(d["R"])
    t = time.time()
    fit = fit_objective(d, d["Y"], m, s)
    secs_fit = time.time() - t
    par = {(r["task_id"]): r for r in pq.read_table(DATA / "fits" / "fits_task_parameters.parquet").to_pylist() if r["swarm"] == "qwen3_360m_1p6b" and r["objective"] == objective}
    discrete = all((t["shape"][0], t["shape"][1], t["shape"][2], t["gamma"]) == (par[n]["rho"], par[n]["kappa"], par[n]["tau"], par[n]["gamma"]) for n, t in zip(d["names"], fit["tasks"]))
    dnu = max(abs(t["nu"] - par[n]["nu"]) for n, t in zip(d["names"], fit["tasks"]))
    dphi = max(abs(t["head"][2] - par[n]["phi"]) for n, t in zip(d["names"], fit["tasks"]))
    sp = {}
    for r in pq.read_table(DATA / "fits" / "fits_swarm_predictions.parquet").to_pylist():
        if r["objective"] == objective:
            sp[(r["observation_id"], r["task_id"])] = r["predicted_bpb"]
    rel = np.array([[sp[(i, n)] for n in d["names"]] for i in d["ids"]])
    gap = float(np.abs(predict(fit, d["epw"], d["W"], d["pf"]) - rel).max())
    t = time.time()
    n = propose(fit, d)
    secs_prop = time.time() - t
    off = int((n != trained_counts(TRAINED[objective])).sum())
    return dict(objective=objective, discrete_params_equal=discrete, max_abs_nu_gap=dnu, max_abs_phi_gap=dphi, max_in_sample_prediction_gap=gap,
                proposal_buckets_off_trained=off, passed=bool(discrete and dnu <= 1e-5 and dphi <= 2.5e-6 and gap <= 1e-6 and off == 0),
                seconds_fit=secs_fit, seconds_propose=secs_prop)


LEVELS = {"A": math.sqrt(1.0), "B": math.sqrt(2.0), "C": math.sqrt(2.0)}
STATE = {}


def setup(objective):
    d = load(objective)
    m, sd = anchors_of(d["R"])
    f0 = fit_objective(d, d["Y"], m, sd)
    w0 = propose(f0, d)
    n = len(d["R"])
    rng = np.random.default_rng([SEED, ["uncheatable", "obe_easy"].index(objective)])
    Z, Z2 = rng.standard_normal((DRAWS, len(d["Y"]), n)), rng.standard_normal((DRAWS, n))
    sig = float(np.std(d["R"] @ d["a"], ddof=1))
    p25 = next(r for r in json.load(open(HERE / "results" / "p25_pooled_seed_sd.json"))["partial_seed"] if (r["source"], r["metric"]) == P25[objective])
    scale = {"A": 1.0, "B": 1.0, "C": p25["sd"] / sig}
    return dict(d=d, m=m, sd=sd, f0=f0, w0=w0, Z=Z, Z2=Z2, sig=sig, sig_p25=p25["sd"], scale=scale)


def init(states):
    STATE.update(states)


def draw(job):
    objective, level, k = job
    st = STATE[objective]
    d = st["d"]
    Rc = d["R"] - st["m"][None, :]
    n = len(Rc)
    c = LEVELS[level] * st["scale"][level]
    Y = d["Y"] + c * (st["Z"][k] @ Rc) / math.sqrt(n - 1)
    m = st["m"] + c * (st["Z2"][k] @ Rc) / math.sqrt(n - 1) / math.sqrt(n)
    t = time.time()
    try:
        fk = fit_objective(d, Y, m, st["scale"][level] * st["sd"])
        wk = propose(fk, d)
    except Exception as e:
        return dict(objective=objective, level=level, draw=k, failed=repr(e))
    a, epw = d["a"], d["epw"]
    x0, xk = st["w0"] / BLOCKS, wk / BLOCKS
    f00, f0k = (predict(st["f0"], epw, x) @ a for x in (x0, xk))
    fk0, fkk = (predict(fk, epw, x) @ a for x in (x0, xk))
    return dict(objective=objective, level=level, draw=k, counts=wk.tolist(), tv=0.5 * float(np.abs(xk - x0).sum()),
                f0_w0=float(f00[0]), f0_wk=float(f0k[0]), fk_w0=float(fk0[0]), fk_wk=float(fkk[0]),
                cross_regret=0.5 * float((f0k - f00)[0] + (fk0 - fkk)[0]), seconds=time.time() - t)


def summary(rs, sig1, rng):
    ok = [r for r in rs if "failed" not in r]
    cr = np.array([r["cross_regret"] for r in ok])
    tv = np.array([r["tv"] for r in ok])
    fkk = np.array([r["fk_wk"] for r in ok])
    fk0 = np.array([r["fk_w0"] for r in ok])
    q = float(np.quantile(cr, 0.95))
    boot = [np.quantile(rng.choice(cr, len(cr)), 0.95) for _ in range(2000)]
    share = float(np.mean(tv <= 0.10))
    sd_kk, sd_k0 = float(np.std(fkk, ddof=1)), float(np.std(fk0, ddof=1))
    fail = 1 - len(ok) / len(rs)
    label = None if fail > 0.05 else ("single runs enough" if q < 0.5 * sig1 else "repeats or noise-aware fit" if q > sig1 else "borderline")
    score = None if fail > 0.05 else ("stable" if max(sd_kk, sd_k0) < 0.5 * sig1 else "unstable" if max(sd_kk, sd_k0) > sig1 else "between")
    return dict(draws=len(rs), failed=len(rs) - len(ok), sigma_1=sig1,
                cross_regret=dict(q95=q, q95_ci95=[float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))], median=float(np.median(cr)), mean=float(cr.mean()), max=float(cr.max()), q95_over_sigma_1=q / sig1),
                regret_under_calvin_fit=dict(median=float(np.median([r["f0_wk"] - r["f0_w0"] for r in ok])), q95=float(np.quantile([r["f0_wk"] - r["f0_w0"] for r in ok], 0.95))),
                tv=dict(median=float(np.median(tv)), q05=float(np.quantile(tv, 0.05)), q95=float(np.quantile(tv, 0.95)), share_le_0p05=float(np.mean(tv <= 0.05)), share_le_0p10=share, share_exact=float(np.mean(tv == 0))),
                predicted=dict(f0_w0=ok[0]["f0_w0"], fk_wk_mean=float(fkk.mean()), fk_wk_sd=sd_kk, fk_w0_mean=float(fk0.mean()), fk_w0_sd=sd_k0, fk_wk_sd_over_sigma_1=sd_kk / sig1, fk_w0_sd_over_sigma_1=sd_k0 / sig1),
                labels=dict(proposal=label, composition="stable" if share >= 0.8 else "moves", predicted_score=score))


def run():
    t = time.time()
    states = {o: setup(o) for o in ("obe_easy", "uncheatable")}
    print("setup", time.time() - t, flush=True)
    for o, st in states.items():
        assert (st["w0"] == trained_counts(TRAINED[o])).all()
    jobs = [(o, l, k) for o in ("obe_easy", "uncheatable") for k in range(DRAWS) for l in LEVELS]
    log = HERE / "local" / "p26_draws.jsonl"
    log.parent.mkdir(exist_ok=True)
    out = []
    with Pool(9, initializer=init, initargs=(states,)) as pool, open(log, "w") as fh:
        for i, r in enumerate(pool.imap_unordered(draw, jobs)):
            out.append(r)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(i, time.time() - t, flush=True)
    summarize(states, out, t)


def summarize(states, out, t):
    rng = np.random.default_rng(SEED)
    res = dict(part=26, prereg="experiments/marin_seed_noise/prereg/p26.md", code="marin-community/marin lib/mariner at e79d5aa7e458406c59afdbe2e19b8bff51881599", draws=DRAWS, seed=SEED, objectives={})
    for o, st in states.items():
        d = st["d"]
        x0 = st["w0"] / BLOCKS
        nat = (1.0 / d["epw"]) / (1.0 / d["epw"]).sum()
        olm = trained_counts(OLMIX[o]) / BLOCKS
        g = {"objective": o, "gate": gate(o), "sigma_swarm": st["sig"], "sigma_p25": st["sig_p25"], "p25_row": P25[o][0], "scale_C": st["scale"]["C"],
             "reference": dict(f0_w0=float((predict(st["f0"], d["epw"], x0) @ d["a"])[0]), tv_to_olmix=0.5 * float(np.abs(olm - x0).sum()), f0_olmix=float((predict(st["f0"], d["epw"], olm) @ d["a"])[0]),
                               tv_to_proportional=0.5 * float(np.abs(nat - x0).sum()), f0_proportional=float((predict(st["f0"], d["epw"], nat) @ d["a"])[0])),
             "levels": {}}
        for l in LEVELS:
            rs = sorted([r for r in out if r["objective"] == o and r["level"] == l], key=lambda r: r["draw"])
            g["levels"][l] = summary(rs, st["sig_p25"] if l == "C" else st["sig"], rng)
            ok = [r for r in rs if "failed" not in r]
            W = np.array([r["counts"] for r in ok]) / BLOCKS
            g["levels"][l]["buckets"] = {b: dict(w0=float(x0[j]), mean=float(W[:, j].mean()), sd=float(W[:, j].std(ddof=1)), share_zero=float(np.mean(W[:, j] == 0))) for j, b in enumerate(d["buckets"]) if x0[j] > 0 or W[:, j].max() > 0}
            g["levels"][l]["per_draw"] = [{k: r[k] for k in r if k != "counts"} for r in rs]
        res["objectives"][o] = g
    OUT.write_text(json.dumps(res, indent=1))
    print("done", time.time() - t, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "gate":
        print(json.dumps(gate(sys.argv[2]), indent=1))
    if sys.argv[1] == "run":
        run()
    if sys.argv[1] == "summarize":
        summarize({o: setup(o) for o in ("obe_easy", "uncheatable")}, [json.loads(l) for l in open(HERE / "local" / "p26_draws.jsonl")], time.time())
