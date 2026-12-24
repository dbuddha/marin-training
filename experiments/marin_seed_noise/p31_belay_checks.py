"""Part 31 (prereg/p31.md): seed choice and seed pairing in Data Belay verdicts, from public W&B."""

import argparse
import ast
import dataclasses
import gzip
import hashlib
import importlib.util
import itertools
import json
import statistics
import sys
import time
import types
import urllib.request
from enum import StrEnum
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
TP = HERE / "third_party" / "marin_data_belay_317abff"
CACHE = HERE / "local" / "p31" / "wandb_runs.json.gz"
OUT = HERE / "results" / "p31_belay_checks.json"
ENTITY, PROJECT = "marin-community", "marin_moe"
# results.py at trunk 317abff, copied as data (it imports wandb and S3 code).
CONTROL_SEEDS = {"d512": (0, 1, 2, 3, 4, 5), "d768": (0, 1, 2)}
DILUTION_REFERENCES = (
    "dk-climblab-ja-p20-cb41c3",
    "dk-finepdfs-cmn_hani-p20-860b9c",
    "dk-finepdfs-tha_thai-p20-cd56ab",
    "dk-finepdfs-arb_arab-p20-567b60",
)
REFERENCE_SEEDS = (0, 1, 2)
SHARE = 0.2
SIM_NULL_FAST, SIM_NULL_VANILLA, SIM_NULL_NO_FLOOR = 0.012, 0.057, 0.138
EXTRA_KEYS = ["eval/eval_policy/commonsense/boolq/bpb", "choice/mmlu_pro", "choice/truthful_qa", "_step"]


def load_judge():
    """judge.py unchanged, with a stand-in for its task-list import (names and groups parsed from the copy)."""
    tree = ast.parse((TP / "eval_policy_answer_bpb.py").read_text())
    groups, tasks, tcn = {}, [], None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "TaskGroup":
            groups = {a.targets[0].id: a.value.value for a in node.body if isinstance(a, ast.Assign)}
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == ["TASKS"]:
            tasks = [(c.args[0].value, c.args[1].attr) for c in node.value.elts]
        if isinstance(node, ast.FunctionDef) and node.name == "task_component_name":
            tcn = ast.unparse(node)
    TaskGroup = StrEnum("TaskGroup", groups)

    @dataclasses.dataclass(frozen=True)
    class AnswerTask:
        name: str
        group: TaskGroup

    mod = types.ModuleType("experiments.datasets.eval_policy_answer_bpb")
    mod.TaskGroup, mod.AnswerTask = TaskGroup, AnswerTask
    mod.TASKS = tuple(AnswerTask(n, TaskGroup[g]) for n, g in tasks)
    exec(tcn, mod.__dict__)
    for name in ("experiments", "experiments.datasets"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules[mod.__name__] = mod
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("belay_judge_317abff", TP / "judge.py")
    J = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(J)
    return J, tasks


J, TASK_LIST = load_judge()
GROUPS = list(J.GROUP_METRICS)
VERDICTS = list(J.Verdict)
CALLS = list(J.GroupCall)
YES = np.array([v.is_yes for v in VERDICTS])
KI = GROUPS.index("knowledge")
# Choice loss is on S3 only; K1 puts the task's answer BPB under its choice/ key.
KEYMAP = {k: k for keys in J.GROUP_METRICS.values() for k in keys}
for t in J.CHOICE_TASKS:
    KEYMAP[f"{J.CHOICE_METRIC_PREFIX}{t}"] = f"eval/eval_policy/knowledge/{t}/bpb"
SOURCE_KEYS = sorted(set(KEYMAP.values()))
TRIVIA = "eval/eval_policy/knowledge/trivia_qa/bpb"


# ---------------------------------------------------------------- W&B pull


def gql(q, v=None):
    body = json.dumps({"query": q, "variables": v or {}}).encode()
    r = urllib.request.Request("https://api.wandb.ai/graphql", data=body, headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=300))
    if "errors" in d:
        raise RuntimeError(d["errors"])
    return d["data"]


def pull():
    keys = json.dumps(SOURCE_KEYS + EXTRA_KEYS)
    q = (
        f'query($c:String,$f:JSONString){{project(name:"{PROJECT}",entityName:"{ENTITY}"){{runs(first:100,after:$c,'
        f"filters:$f){{pageInfo{{hasNextPage endCursor}} edges{{node{{name displayName state createdAt config "
        f"summaryMetrics(keys:{keys})}}}}}}}}}}"
    )
    f = json.dumps({"display_name": {"$regex": "^dbelay-main-(d512|d768)-"}})
    out, c = [], None
    while True:
        R = gql(q, {"c": c, "f": f})["project"]["runs"]
        out += [e["node"] for e in R["edges"]]
        if not R["pageInfo"]["hasNextPage"]:
            break
        c = R["pageInfo"]["endCursor"]
    text = json.dumps(sorted(out, key=lambda r: r["displayName"]), sort_keys=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(CACHE, "wb", mtime=0) as fh:
        fh.write(text.encode())
    return text


def load_runs(text):
    runs = {}
    for r in json.loads(text):
        cfg = json.loads(r["config"]) if isinstance(r["config"], str) else r["config"]
        val = lambda *p: _get(cfg, p)  # noqa: E731
        summ = json.loads(r["summaryMetrics"] or "{}")
        name = r["displayName"]
        rung, rest = name.removeprefix("dbelay-main-").split("-", 1)
        label, seed = rest.rsplit("-s", 1)
        weights = val("data", "value", "train_weights")
        runs[name] = {
            "rung": rung,
            "label": label,
            "seed": int(seed),
            "state": r["state"],
            "commit": (val("git_commit", "value") or "")[:7],
            "tree": (val("git_tree_hash", "value") or "")[:11],
            "dirty": val("git_dirty", "value"),
            "trainer_seed": val("trainer", "value", "trainer", "seed"),
            "data_seed": val("trainer", "value", "data_seed"),
            "share": float(weights.get("mix", 0.0)),
            "dense": val("model", "value", "dense_mlp"),
            "steps": val("trainer", "value", "trainer", "num_train_steps"),
            "summary": {k: summ[k] for k in SOURCE_KEYS + EXTRA_KEYS if k in summ},
        }
    return runs


def _get(d, path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def metrics_of(run):
    """Every GROUP_METRICS key of one run (K1: answer BPB under the choice/ keys), or None if a key is missing."""
    s = run["summary"]
    if run["state"] != "finished" or any(k not in s or s[k] is None for k in SOURCE_KEYS):
        return None
    return {k: float(s[src]) for k, src in KEYMAP.items()}


def synthetic(runs, rng):
    """Test data only: replaces every metric with a draw (never used for the committed output)."""
    base = {k: 1.0 + 0.1 * i for i, k in enumerate(SOURCE_KEYS)}
    seed_eff = {s: rng.normal(0, 0.002, len(SOURCE_KEYS)) for s in range(15)}
    lab_eff = {}
    for r in runs.values():
        le = lab_eff.setdefault((r["rung"], r["label"]), rng.normal(0, 0.01, len(SOURCE_KEYS)) * (r["label"] != "control"))
        v = np.array(list(base.values())) * (1 + le + seed_eff[r["seed"]] + rng.normal(0, 0.002, len(SOURCE_KEYS)))
        r["summary"] = dict(zip(SOURCE_KEYS, v.tolist()))


# ---------------------------------------------------------------- Belay arms


def control_means(ctl_metrics, seeds):
    ms = [ctl_metrics[s] for s in seeds]
    return {k: statistics.fmean(m[k] for m in ms) for k in ms[0]}


def arm_values(metric_list, means):
    """results.arm_metrics: per-group value of each run, knowledge scaled by the control means."""
    per = [J.group_values(m, means) for m in metric_list]
    return {g: [v[g] for v in per] for g in GROUPS}


def dilution_values(ref_metrics, means, candidate):
    """results.dilution_arm: one value per reference (mean of its seeds), the candidate left out."""
    arms = [arm_values(ms, means) for lab, ms in ref_metrics.items() if lab != candidate]
    return {g: [statistics.fmean(a[g]) for a in arms] for g in GROUPS}


def code(result):
    return VERDICTS.index(result.verdict), [CALLS.index(d.call) for d in result.groups]


# ---------------------------------------------------------------- numpy copy of change, call and verdict


def change_np(b, t):
    nb, nt = b.shape[-1], t.shape[-1]
    mb, mt = b.sum(-1) / nb, t.sum(-1) / nt
    vb, vt = b.var(-1, ddof=1) / nb, t.var(-1, ddof=1) / nt
    se = np.sqrt(vb + vt)
    with np.errstate(divide="ignore", invalid="ignore"):
        dof = np.where(se > 0, (vb + vt) ** 2 / (vb**2 / (nb - 1) + vt**2 / (nt - 1)), 1.0)
    half = stats.t.ppf(0.5 + J.CONFIDENCE / 2, dof) * se
    diff = mt - mb
    return diff / mb, (diff - half) / mb, (diff + half) / mb


def calls_np(gain, harm, limit, min_gain):
    better = (gain[2] < 0) & (gain[0] <= -min_gain)
    worse = ~better & (harm[1] > limit)
    neutral = ~better & ~worse & (harm[2] < limit)
    c = np.full(better.shape, CALLS.index(J.GroupCall.UNRESOLVED), dtype=np.int8)
    c[neutral] = CALLS.index(J.GroupCall.NEUTRAL)
    c[worse] = CALLS.index(J.GroupCall.WORSE)
    c[better] = CALLS.index(J.GroupCall.BETTER)
    return c


def verdict_np(calls):
    """calls: (..., groups) codes -> verdict codes."""
    worse = (calls == CALLS.index(J.GroupCall.WORSE)).any(-1)
    better = (calls == CALLS.index(J.GroupCall.BETTER)).any(-1)
    unres = (calls == CALLS.index(J.GroupCall.UNRESOLVED)).any(-1)
    v = np.full(calls.shape[:-1], VERDICTS.index(J.Verdict.HELPS), dtype=np.int8)
    v[better & unres] = VERDICTS.index(J.Verdict.TRADE_OFF)
    v[~better] = VERDICTS.index(J.Verdict.NO_GAIN)
    v[worse] = VERDICTS.index(J.Verdict.HURTS)
    return v


def judge_np(ctrl, treat, limits, dil, min_gain=J.MIN_GAIN):
    """ctrl (K, G, nc), treat (K, G, nt), limits (K, G), dil (K, G, nd) or None -> verdicts (K,), calls (K, G)."""
    gain = change_np(ctrl, treat)
    harm = gain if dil is None else change_np(dil, treat)
    calls = calls_np(gain, harm, limits, min_gain)
    return verdict_np(calls), calls, gain, harm


# ---------------------------------------------------------------- workers (state inherited by fork)

S = {}


def work_1a(n_idx):
    N = S["triples"][n_idx]
    rest = [s for s in range(15) if s not in N]
    out = []
    for C in itertools.combinations(rest, 6):
        gv, lim = S["gv"][C], S["lim"][C]
        ctrl = {g: [gv[s][g] for s in C] for g in GROUPS}
        null = {g: [gv[s][g] for s in N] for g in GROUPS}
        v, c = code(J.judge(ctrl, null, lim, None))
        out.append((N, C, v, c))
    return out


def work_1b(C):
    means = S["means"][C]
    gv, lim = S["gv"][C], S["lim"][C]
    ctrl = {g: [gv[s][g] for s in C] for g in GROUPS}
    out = []
    for lab in S["arms"]:
        treat = arm_values(S["arm_metrics"][lab], means)
        dil = dilution_values(S["ref_metrics"], means, lab)
        out.append(code(J.judge(ctrl, treat, lim, dil))[0])
    return C, out


# ---------------------------------------------------------------- helpers


def cp_interval(k, n):
    lo = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return [float(lo), float(hi)]


def label_null(rate, lo, hi):
    a = "near the simulated 1.2%" if rate < (SIM_NULL_FAST + SIM_NULL_VANILLA) / 2 else "nearer the vanilla Track's 5.7%"
    if lo > SIM_NULL_FAST:
        b = "above the simulated rate"
    elif hi < SIM_NULL_FAST:
        b = "below the simulated rate"
    else:
        b = "consistent with the simulated rate"
    return f"{a}; {b}"


def label_pair(r, lo, hi):
    if hi < 1 and r < 0.7:
        return "pairing helps"
    if hi < 1:
        return "pairing helps a little"
    if lo > 1:
        return "pairing hurts"
    return "no evidence of a gain"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def k_variant(values_by_group, variant, trivia=None):
    """Group-value array (..., G) -> the K0 or K2 variant (K2 needs the scaled TriviaQA values)."""
    if variant == "K0":
        return np.delete(values_by_group, KI, axis=-1)
    if variant == "K2":
        v = values_by_group.copy()
        v[..., KI] = trivia
        return v
    return values_by_group


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="test on synthetic values; writes nothing")
    ap.add_argument("--quick", action="store_true", help="test on a few splits and subsets; writes nothing")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    text = gzip.open(CACHE).read().decode() if CACHE.exists() else pull()
    runs = load_runs(text)
    if a.synthetic:
        synthetic(runs, np.random.default_rng(0))
    out = {
        "prereg": "prereg/p31.md",
        "source": f"W&B {ENTITY}/{PROJECT}, dbelay-main-d512-* and dbelay-main-d768-*, anonymous GraphQL",
        "pull_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "pull_cache": str(CACHE.relative_to(HERE)),
        "belay_files": {p.name: sha(p) for p in sorted(TP.iterdir()) if p.is_file()},
        "belay_trunk": "317abff4e805f5105bffc302760d982fb511d198",
        "groups": GROUPS,
        "verdict_codes": [str(v) for v in VERDICTS],
        "call_codes": [str(c) for c in CALLS],
        "knowledge_primary": "K1: answer BPB of MMLU-Pro and TruthfulQA in place of choice loss, TriviaQA BPB, scaled",
    }

    # ---------------- inventory
    by = {}
    for n, r in runs.items():
        by.setdefault((r["rung"], r["label"]), {})[r["seed"]] = r
    inv = {"runs": len(runs), "states": {}, "checks": {}}
    for r in runs.values():
        inv["states"][r["state"]] = inv["states"].get(r["state"], 0) + 1
    inv["checks"]["trainer_seed_equals_name_seed"] = all(r["trainer_seed"] == r["seed"] for r in runs.values())
    inv["checks"]["data_seed_unset"] = all(r["data_seed"] is None for r in runs.values())
    inv["checks"]["dense_mlp"] = all(r["dense"] is True for r in runs.values())
    inv["checks"]["choice_keys_in_summary"] = sum(any(k.startswith("choice/") for k in r["summary"]) for r in runs.values())
    for rung in CONTROL_SEEDS:
        ctl = by[(rung, "control")]
        inv[rung] = {
            "control_seeds": sorted(ctl),
            "control_commits": {s: [ctl[s]["commit"], ctl[s]["tree"], ctl[s]["dirty"]] for s in sorted(ctl)},
            "control_steps": sorted({r["steps"] for r in ctl.values()}),
        }
        labs = [k[1] for k in by if k[0] == rung and k[1] != "control"]
        pat = {}
        for lab in labs:
            fs = tuple(sorted(s for s, r in by[(rung, lab)].items() if r["state"] == "finished"))
            pat[str(fs)] = pat.get(str(fs), 0) + 1
        inv[rung]["arms"] = len(labs)
        inv[rung]["finished_seed_patterns"] = pat
        inv[rung]["arm_commits"] = {}
        for lab in labs:
            key = "+".join(sorted({f"{r['commit']}/{r['tree']}" for s, r in by[(rung, lab)].items() if s < 3}))
            inv[rung]["arm_commits"][key] = inv[rung]["arm_commits"].get(key, 0) + 1
        inv[rung]["arm_shares"] = {}
        for lab in labs:
            sh = str(by[(rung, lab)][0]["share"])
            inv[rung]["arm_shares"][sh] = inv[rung]["arm_shares"].get(sh, 0) + 1
    out["inventory"] = inv

    # ---------------- metrics
    met = {n: metrics_of(r) for n, r in runs.items()}
    ctl512 = {s: met[f"dbelay-main-d512-control-s{s}"] for s in range(15)}
    ctl768 = {s: met[f"dbelay-main-d768-control-s{s}"] for s in range(6)}
    missing_ctl = [s for s, m in {**ctl512, **{100 + k: v for k, v in ctl768.items()}}.items() if m is None]
    if missing_ctl:
        raise SystemExit(f"control runs lack a key: {missing_ctl}")

    def arm_runs(rung, lab, seeds):
        ms = [met.get(f"dbelay-main-{rung}-{lab}-s{s}") for s in seeds]
        return None if any(m is None for m in ms) else ms

    labs512 = sorted(k[1] for k in by if k[0] == "d512" and k[1] != "control")
    labs768 = sorted(k[1] for k in by if k[0] == "d768" and k[1] != "control")
    dropped = {
        rung: [lab for lab in labs if arm_runs(rung, lab, (0, 1, 2)) is None]
        for rung, labs in (("d512", labs512), ("d768", labs768))
    }
    out["dropped_arms_missing_key_or_unfinished"] = dropped
    ref_metrics = {lab: arm_runs("d512", lab, REFERENCE_SEEDS) for lab in DILUTION_REFERENCES}
    if any(v is None for v in ref_metrics.values()):
        raise SystemExit("a dilution reference lacks a key at d512")
    arms_1b = [
        lab for lab in labs512 if lab not in dropped["d512"] and by[("d512", lab)][0]["share"] == SHARE
    ]
    arm_metrics_512 = {lab: arm_runs("d512", lab, (0, 1, 2)) for lab in arms_1b}

    # ---------------- per 6-subset scaling, group values and harm limits (shared by 1a and 1b)
    subsets = list(itertools.combinations(range(15), 6))
    if a.quick:
        subsets = [tuple(range(6))] + subsets[1::250]
    means = {C: control_means(ctl512, C) for C in itertools.combinations(range(15), 6)}
    gv = {C: {s: J.group_values(ctl512[s], means[C]) for s in range(15)} for C in means}
    lim = {C: J.harm_limits({g: [gv[C][s][g] for s in C] for g in GROUPS}) for C in means}
    S.update(triples=list(itertools.combinations(range(15), 3)), gv=gv, lim=lim, means=means, arms=arms_1b,
             arm_metrics=arm_metrics_512, ref_metrics=ref_metrics)
    off = tuple(range(6))

    # ---------------- control spread (fidelity: validation.md gives seeds 0-5 SDs) and commit difference
    gv_all = {s: J.group_values(ctl512[s], control_means(ctl512, range(15))) for s in range(15)}
    spread = {}
    for g in GROUPS:
        v15 = np.array([gv_all[s][g] for s in range(15)])
        v6 = np.array([gv[off][s][g] for s in off])
        t = stats.ttest_ind(v15[:9], v15[9:], equal_var=False)
        spread[g] = {
            "sd_pct_seeds_0_5": float(100 * v6.std(ddof=1) / v6.mean()),
            "sd_pct_seeds_0_14": float(100 * v15.std(ddof=1) / v15.mean()),
            "harm_limit_official": lim[off][g],
            "mean_9_14_minus_0_8_pct": float(100 * (v15[9:].mean() - v15[:9].mean()) / v15.mean()),
            "welch_p_0_8_vs_9_14": float(t.pvalue),
        }
    out["control_spread_d512"] = spread
    print(f"setup {time.time() - t0:.0f}s; arms 1b {len(arms_1b)}; subsets {len(subsets)}", flush=True)

    # ---------------- check 1(a), judge.py over every split
    tri_idx = range(len(S["triples"])) if not a.quick else range(0, 455, 45)
    ck1a = CACHE.parent / "judged_1a.json.gz"
    if ck1a.exists() and not (a.synthetic or a.quick):
        res1a = [(tuple(n), tuple(c), v, k) for n, c, v, k in json.loads(gzip.open(ck1a).read())]
    else:
        with Pool(a.workers) as pool:
            res1a = [x for chunk in pool.imap(work_1a, tri_idx, chunksize=4) for x in chunk]
        if not (a.synthetic or a.quick):
            with gzip.GzipFile(ck1a, "wb", mtime=0) as fh:
                fh.write(json.dumps(res1a).encode())
    print(f"1a done {time.time() - t0:.0f}s, {len(res1a)} splits", flush=True)
    mask = lambda seeds: sum(1 << s for s in seeds)  # noqa: E731
    used = np.array([mask(N) | mask(C) for N, C, _, _ in res1a], dtype=np.int32)
    v1a = np.array([v for *_, v, _ in res1a], dtype=np.int8)
    c1a = np.array([c for *_, c in res1a], dtype=np.int8)
    yes = YES[v1a]
    rate = float(yes.mean())
    jk = np.array([yes[(used & (1 << i)) == 0].mean() for i in range(15)])
    se = float(np.sqrt(14 / 15 * ((jk - jk.mean()) ** 2).sum()))
    lo, hi = max(0.0, rate - 1.96 * se), min(1.0, rate + 1.96 * se)
    c1 = {
        "splits": len(res1a),
        "yes_rate": rate,
        "yes_count": int(yes.sum()),
        "jackknife_rates_without_seed": jk.tolist(),
        "jackknife_se": se,
        "interval": [lo, hi],
        "label": label_null(rate, lo, hi),
        "verdict_shares": {str(VERDICTS[i]): float((v1a == i).mean()) for i in range(len(VERDICTS))},
        "group_better_share": {g: float((c1a[:, j] == 0).mean()) for j, g in enumerate(GROUPS)},
        "group_worse_share": {g: float((c1a[:, j] == 1).mean()) for j, g in enumerate(GROUPS)},
        "simulated": {"fast_track": SIM_NULL_FAST, "vanilla": SIM_NULL_VANILLA, "interval_alone": SIM_NULL_NO_FLOOR},
    }
    one_tree = used < (1 << 9)
    c1["seeds_0_8_only"] = {"splits": int(one_tree.sum()), "yes_rate": float(yes[one_tree].mean()) if one_tree.any() else None}

    # numpy arrays for 1a: (K, G, n) under K1, plus scaled TriviaQA for K2
    Cidx = np.array([C for _, C, _, _ in res1a])
    Nidx = np.array([N for N, _, _, _ in res1a])
    sub_index = {C: i for i, C in enumerate(means)}
    Sidx = np.array([sub_index[C] for C in map(tuple, Cidx)])
    GV = np.array([[[gv[C][s][g] for g in GROUPS] for s in range(15)] for C in means])  # (5005, 15, G)
    TV = np.array([[ctl512[s][TRIVIA] / means[C][TRIVIA] for s in range(15)] for C in means])  # (5005, 15)
    LIM = np.array([[lim[C][g] for g in GROUPS] for C in means])
    ctrlA = GV[Sidx[:, None], Cidx]  # (K, 6, G)
    nullA = GV[Sidx[:, None], Nidx]

    def lim_variant(variant):
        if variant == "K1":
            return LIM
        if variant == "K0":
            return np.delete(LIM, KI, axis=1)
        L = LIM.copy()
        for i, C in enumerate(means):
            v = [ctl512[s][TRIVIA] / means[C][TRIVIA] for s in C]
            L[i, KI] = max(J.MIN_GAIN, J.HARM_LIMIT_SDS * statistics.stdev(v) / statistics.fmean(v))
        return L

    def arrays_1a(variant):
        c = k_variant(ctrlA, variant, TV[Sidx[:, None], Cidx]).transpose(0, 2, 1)
        n = k_variant(nullA, variant, TV[Sidx[:, None], Nidx]).transpose(0, 2, 1)
        return c, n, lim_variant(variant)[Sidx]

    # check the numpy copy against judge.py on 2,000 real cases before any numpy row is used
    rng = np.random.default_rng(311)
    cA, nA, lA = arrays_1a("K1")
    pick = rng.choice(len(res1a), size=min(1000, len(res1a)), replace=False)
    vn, cn, gn, _ = judge_np(cA[pick], nA[pick], lA[pick], None)
    bad = 0
    for i, k in enumerate(pick):
        N, C, v, c = res1a[k]
        r = J.judge({g: [gv[C][s][g] for s in C] for g in GROUPS}, {g: [gv[C][s][g] for s in N] for g in GROUPS}, lim[C], None)
        ok = code(r) == (int(vn[i]), cn[i].tolist()) and all(
            abs(d.gain.delta - gn[0][i, j]) < 1e-12 and abs(d.gain.low - gn[1][i, j]) < 1e-12 and abs(d.gain.high - gn[2][i, j]) < 1e-12
            for j, d in enumerate(r.groups)
        )
        bad += not ok
    vfull, _, _, _ = judge_np(cA, nA, lA, None)
    out["numpy_copy_check"] = {"cases_1a": len(pick), "mismatches_1a": bad, "full_1a_verdict_mismatches": int((vfull != v1a).sum())}

    rows = {}
    for variant in ("K0", "K2"):
        c, n, l = arrays_1a(variant)
        v, *_ = judge_np(c, n, l, None)
        y = YES[v]
        jkv = np.array([y[(used & (1 << i)) == 0].mean() for i in range(15)])
        sev = float(np.sqrt(14 / 15 * ((jkv - jkv.mean()) ** 2).sum()))
        rows[variant] = {"yes_rate": float(y.mean()), "jackknife_se": sev}
    v, *_ = judge_np(cA, nA, lA, None, min_gain=0.0)
    rows["K1_no_gain_floor"] = {"yes_rate": float(YES[v].mean())}
    c1["sensitivity"] = rows
    out["check_1a_null_rate"] = c1

    # ---------------- check 1(b), judge.py over every subset
    ck1b = CACHE.parent / "judged_1b.json.gz"
    if ck1b.exists() and not (a.synthetic or a.quick):
        res1b = {tuple(C): v for C, v in json.loads(gzip.open(ck1b).read())}
    else:
        with Pool(a.workers) as pool:
            res1b = dict(pool.imap_unordered(work_1b, subsets, chunksize=8))
        if not (a.synthetic or a.quick):
            with gzip.GzipFile(ck1b, "wb", mtime=0) as fh:
                fh.write(json.dumps(sorted(res1b.items())).encode())
    print(f"1b done {time.time() - t0:.0f}s", flush=True)
    V = np.array([res1b[C] for C in subsets], dtype=np.int8)  # (subsets, arms)
    official = V[subsets.index(off)]
    agree = (V == official[None, :]).mean(0)
    agree_yn = (YES[V] == YES[official][None, :]).mean(0)
    # official group deltas and margins
    om = means[off]
    octrl = {g: [gv[off][s][g] for s in off] for g in GROUPS}
    per_arm = {}
    for i, lab in enumerate(arms_1b):
        r = J.judge(octrl, arm_values(arm_metrics_512[lab], om), lim[off], dilution_values(ref_metrics, om, lab))
        assert VERDICTS.index(r.verdict) == official[i]
        per_arm[lab] = {
            "official": str(r.verdict),
            "agreement": float(agree[i]),
            "agreement_yes_no": float(agree_yn[i]),
            "margin": float(min(abs(d.gain.delta + J.MIN_GAIN) for d in r.groups)),
            "commit": by[("d512", lab)][0]["commit"],
            "groups": {d.group: {"gain": [d.gain.delta, d.gain.low, d.gain.high], "harm": [d.harm.delta, d.harm.low, d.harm.high], "call": str(d.call)} for d in r.groups},
            "subset_verdict_shares": {str(VERDICTS[k]): float((V[:, i] == k).mean()) for k in range(len(VERDICTS))},
        }
    share_low = float((agree < 0.9).mean())
    marg = np.array([per_arm[lab]["margin"] for lab in arms_1b])
    c1b = {
        "arms": len(arms_1b),
        "subsets": len(subsets),
        "official_verdicts": {str(VERDICTS[k]): int((official == k).sum()) for k in range(len(VERDICTS))},
        "arms_agreement_below_0_9": int((agree < 0.9).sum()),
        "share_agreement_below_0_9": share_low,
        "label": "verdicts depend on which control seeds ran" if share_low > 0.10 else "verdicts are stable to the choice of control seeds",
        "yes_no": {"arms_agreement_below_0_9": int((agree_yn < 0.9).sum()), "share": float((agree_yn < 0.9).mean())},
        "arms_official_in_minority": [lab for i, lab in enumerate(arms_1b) if agree[i] < 0.5],
        "agreement_by_official": {
            str(VERDICTS[k]): {"arms": int((official == k).sum()), "median_agreement": float(np.median(agree[official == k])), "below_0_9": int(((official == k) & (agree < 0.9)).sum())}
            for k in range(len(VERDICTS)) if (official == k).any()
        },
        "spearman_agreement_margin": dict(zip(("rho", "p"), map(float, stats.spearmanr(agree, marg)))),
        "per_arm": per_arm,
    }

    # numpy rows K0, K2 for 1b; group values in numpy (only knowledge depends on the subset's means)
    KEYS = [k for g in GROUPS for k in J.GROUP_METRICS[g]]
    gslices = np.cumsum([0] + [len(J.GROUP_METRICS[g]) for g in GROUPS])
    MS = np.array([[means[C][k] for k in KEYS] for C in subsets])  # (subsets, keys)
    MSt = np.array([means[C][TRIVIA] for C in subsets])
    Ma = np.array([[[m[k] for k in KEYS] for m in arm_metrics_512[lab]] for lab in arms_1b])  # (arms, 3, keys)
    Mr = np.array([[[m[k] for k in KEYS] for m in ref_metrics[lab]] for lab in DILUTION_REFERENCES])
    Mc = np.array([[ctl512[s][k] for k in KEYS] for s in range(15)])
    ti = KEYS.index("eval/eval_policy/knowledge/trivia_qa/bpb")

    def gv_np(M, ms, mst, variant):
        """M (..., keys), ms (..., keys) broadcastable -> group values (..., G') for the variant."""
        cols = []
        for j, g in enumerate(GROUPS):
            x = M[..., gslices[j]:gslices[j + 1]]
            if g in J.SCALED_GROUPS:
                if variant == "K0":
                    continue
                if variant == "K2":
                    cols.append(M[..., ti] / mst)
                    continue
                x = x / ms[..., gslices[j]:gslices[j + 1]]
            cols.append(x.mean(-1))
        return np.stack(np.broadcast_arrays(*cols), -1)

    def verdicts_1b_np(variant):
        Lv = lim_variant(variant)
        Lsub = Lv[[sub_index[C] for C in subsets]]  # (nS, G)
        cidx = np.array(subsets)
        ms_, mst_ = MS[:, None, None, :], MSt[:, None, None]
        Ga = gv_np(Ma[None], ms_, mst_, variant)  # (nS, arms, 3, G)
        Gr = gv_np(Mr[None], ms_, mst_, variant).mean(2)  # (nS, refs, G)
        Gc = gv_np(Mc[None], MS[:, None, :], MSt[:, None], variant)  # (nS, 15, G)
        Gc = np.take_along_axis(Gc, cidx[:, :, None], 1)  # (nS, 6, G)
        Vv = np.zeros((len(subsets), len(arms_1b)), dtype=np.int8)
        for i, lab in enumerate(arms_1b):
            keep = [r for r, rl in enumerate(DILUTION_REFERENCES) if rl != lab]
            v, *_ = judge_np(Gc.transpose(0, 2, 1), Ga[:, i].transpose(0, 2, 1), Lsub, Gr[:, keep].transpose(0, 2, 1))
            Vv[:, i] = v
        return Vv

    sens = {}
    for variant in ("K0", "K2"):
        Vv = verdicts_1b_np(variant)
        offv = Vv[subsets.index(off)]
        ag = (Vv == offv[None, :]).mean(0)
        sens[variant] = {
            "official_verdicts": {str(VERDICTS[k]): int((offv == k).sum()) for k in range(len(VERDICTS))},
            "official_changed_from_K1": int((offv != official).sum()),
            "arms_agreement_below_0_9": int((ag < 0.9).sum()),
            "share_agreement_below_0_9": float((ag < 0.9).mean()),
        }
    out["numpy_copy_check"]["full_1b_verdict_mismatches"] = int((verdicts_1b_np("K1") != V).sum())
    c1b["sensitivity"] = sens
    out["check_1b_subset_stability"] = c1b

    # ---------------- check 1(c)
    six = [lab for lab in labs512 if arm_runs("d512", lab, range(6)) is not None and by[("d512", lab)][0]["share"] == SHARE]
    rows1c, ch4, chyn = {}, 0, 0
    for lab in six:
        vs = []
        for seeds in ((0, 1, 2), (3, 4, 5)):
            r = J.judge(octrl, arm_values(arm_runs("d512", lab, seeds), om), lim[off], dilution_values(ref_metrics, om, lab))
            vs.append(r)
        rows1c[lab] = {
            "seeds_0_2": str(vs[0].verdict),
            "seeds_3_5": str(vs[1].verdict),
            "commits": sorted({by[("d512", lab)][s]["commit"] for s in range(6)}),
            "gain_delta_0_2": {d.group: d.gain.delta for d in vs[0].groups},
            "gain_delta_3_5": {d.group: d.gain.delta for d in vs[1].groups},
        }
        ch4 += vs[0].verdict != vs[1].verdict
        chyn += vs[0].verdict.is_yes != vs[1].verdict.is_yes
    n6 = len(six)

    def lab1c(k):
        lo_, hi_ = cp_interval(k, n6)
        if lo_ > 0.10:
            return "an arm's own seeds often change its verdict"
        if hi_ < 0.10:
            return "rarely"
        return "not determined with 13 arms" if n6 == 13 else f"not determined with {n6} arms"

    out["check_1c_own_seeds"] = {
        "arms": n6,
        "changed_4_verdicts": int(ch4),
        "interval_4": cp_interval(ch4, n6),
        "label_4": lab1c(ch4),
        "changed_yes_no": int(chyn),
        "interval_yes_no": cp_interval(chyn, n6),
        "label_yes_no": lab1c(chyn),
        "per_arm": rows1c,
    }

    # ---------------- check 2, pairing
    c2 = {}
    for rung, labs, ctl, rs in (("d512", labs512, ctl512, 31), ("d768", labs768, ctl768, 32)):
        cm = control_means(ctl, CONTROL_SEEDS[rung])
        A = [lab for lab in labs if lab not in dropped[rung]]
        Cv = np.array([[J.group_values(ctl[s], cm)[g] for g in GROUPS] for s in range(3)])  # (3, G)
        Tv = np.array([[[J.group_values(m, cm)[g] for g in GROUPS] for m in arm_runs(rung, lab, (0, 1, 2))] for lab in A])
        Ctv = np.array([ctl[s][TRIVIA] / cm[TRIVIA] for s in range(3)])
        Ttv = np.array([[m[TRIVIA] / cm[TRIVIA] for m in arm_runs(rung, lab, (0, 1, 2))] for lab in A])
        same_tree = np.array([all(by[(rung, lab)][s]["tree"] == by[(rung, "control")][s]["tree"] for s in range(3)) for lab in A])

        def ratio_parts(T, C):
            d = T - C[None]
            return d.var(1, ddof=1), T.var(1, ddof=1) + C.var(0, ddof=1)[None], ((T - T.mean(1, keepdims=True)) * (C - C.mean(0))[None]).sum(1) / (T.shape[1] - 1), T.var(1, ddof=1)

        def summarize(T, C, boot_rng=None):
            num, den, cov, vt = ratio_parts(T, C)
            R = num.sum(0) / den.sum(0)
            res = {"R": R.tolist(), "pooled_r": (cov.sum(0) / np.sqrt(vt.sum(0) * C.var(0, ddof=1) * T.shape[0])).tolist()}
            if boot_rng is not None:
                idx = boot_rng.integers(0, T.shape[0], size=(10_000, T.shape[0]))
                Rb = num[idx].sum(1) / den[idx].sum(1)  # (B, G)
                lo_, hi_ = np.percentile(Rb, [2.5, 97.5], axis=0)
                res["interval"] = np.stack([lo_, hi_], 1).tolist()
            return res

        main_ = summarize(Tv, Cv, np.random.default_rng(rs))
        labels = {g: label_pair(main_["R"][j], *main_["interval"][j]) for j, g in enumerate(GROUPS)}
        pairs = {f"{i}{j}": summarize(Tv[:, [i, j]], Cv[[i, j]])["R"] for i, j in ((0, 1), (0, 2), (1, 2))}
        k2T, k2C = Tv.copy(), Cv.copy()
        k2T[:, :, KI], k2C[:, KI] = Ttv, Ctv
        k2 = summarize(k2T, k2C, np.random.default_rng(rs + 100))
        row = {
            "arms": len(A),
            "control_seeds": [0, 1, 2],
            "R": dict(zip(GROUPS, main_["R"])),
            "interval": dict(zip(GROUPS, main_["interval"])),
            "label": labels,
            "pooled_r": dict(zip(GROUPS, main_["pooled_r"])),
            "seed_pairs_R": {k: dict(zip(GROUPS, v)) for k, v in pairs.items()},
            "same_tree_arms": int(same_tree.sum()),
            "same_tree_R": dict(zip(GROUPS, summarize(Tv[same_tree], Cv)["R"])) if same_tree.any() else None,
            "other_tree_R": dict(zip(GROUPS, summarize(Tv[~same_tree], Cv)["R"])),
            "K2_knowledge": {"R": k2["R"][KI], "interval": k2["interval"][KI], "label": label_pair(k2["R"][KI], *k2["interval"][KI])},
        }
        if rung == "d512":
            six_all = [lab for lab in labs if arm_runs(rung, lab, range(6)) is not None]
            T6 = np.array([[[J.group_values(m, cm)[g] for g in GROUPS] for m in arm_runs(rung, lab, range(6))] for lab in six_all])
            C6 = np.array([[J.group_values(ctl[s], cm)[g] for g in GROUPS] for s in range(6)])
            s6 = summarize(T6, C6, np.random.default_rng(33))
            row["six_seed_arms"] = {"arms": len(six_all), "R": dict(zip(GROUPS, s6["R"])), "interval": dict(zip(GROUPS, s6["interval"]))}
        c2[rung] = row
    helps = {r: sum(v == "pairing helps" for v in c2[r]["label"].values()) for r in c2}
    nogain = {r: sum(v in ("no evidence of a gain", "pairing hurts") for v in c2[r]["label"].values()) for r in c2}
    if all(helps[r] >= 4 for r in c2):
        overall = "Belay could use a paired interval"
    elif all(nogain[r] >= 4 for r in c2):
        overall = "keep Welch"
    else:
        overall = "depends on the group"
    c2["overall"] = overall
    c2["for_13751"] = {r: {g: c2[r]["label"][g] for g in ("paloma", "uncheatable")} for r in ("d512", "d768")}
    out["check_2_pairing"] = c2
    out["runtime_s"] = round(time.time() - t0)

    if a.synthetic or a.quick:
        print(json.dumps({k: out[k] for k in ("check_2_pairing", "numpy_copy_check")}, default=str)[:9000])
        return
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({"1a": {k: c1[k] for k in ("yes_rate", "interval", "label")}, "1b": {k: c1b[k] for k in ("arms_agreement_below_0_9", "share_agreement_below_0_9", "label")},
                      "1c": {k: out["check_1c_own_seeds"][k] for k in ("changed_4_verdicts", "changed_yes_no", "label_4")},
                      "2": {r: c2[r]["label"] for r in ("d512", "d768")}, "overall": overall, "numpy": out["numpy_copy_check"]}, indent=1))


if __name__ == "__main__":
    main()
