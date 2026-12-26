"""Post hoc check of accuracy using the public DataDecide subject summaries."""

import argparse
import ast
import hashlib
import json
import math
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import stats

from ppl_vs_downstream import NAMES, PPL, STEP
from select_evals import EXCLUDED, HERE, TASKS, gate, snr
from stopping_mdp import replay

RESULTS = HERE / "results"
REVISION = "9919b5a0e61e57a85021263918fa82d6ceaee038"
SHARDS = {
    "c745c956fdbeeb6c77d0bfe83c7e05392ec7bd4c1ad2fe1687c45d3a299304b4",
    "8b877cbc1fcdecc2f15c49080421352565788cceb3b22b564321b016c56455d0",
    "3b2db4aca29e1dbeecaaf185e05cd72b2e741e9e31bbdb6e9abd3d514885d636",
    "0abd307c85707ad6f79bcc6a5b7e7ad9208ce0f71879ee37f77900b585e313b7",
}


def check_stopping(runs):
    """Compare every policy and resampling interval without writing the primary file."""
    saved = json.loads((RESULTS / "stopping_mdp.json").read_text())
    observed = json.loads(json.dumps(replay(runs)))

    def compare(a, b, path):
        if isinstance(a, dict):
            if a.keys() != b.keys():
                raise ValueError(f"{path}: different keys")
            for k, v in a.items():
                compare(v, b[k], f"{path}.{k}")
        elif isinstance(a, list):
            for i, (v, w) in enumerate(zip(a, b, strict=True)):
                compare(v, w, f"{path}[{i}]")
        elif not math.isclose(a, b, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"{path}: saved {a}, reconstructed {b}")

    compare(saved, observed, "stopping_mdp")
    return len(observed["mdp_pareto_curve"])


def read_scores(files):
    hashes = set()
    for path in files:
        with path.open("rb") as stream:
            hashes.add(hashlib.file_digest(stream, "sha256").hexdigest())
    if hashes != SHARDS or len(files) != len(SHARDS):
        raise ValueError(f"Expected four train shards at {REVISION}")
    filters = [[("params", "=", size), ("step", "=", step)] for size, step in STEP.items()]
    rows, counts = {}, {}
    for path in files:
        cols = ["params", "data", "seed", "task", "metrics"]
        for row in pq.read_table(path, columns=cols, filters=filters).to_pylist():
            recipe = NAMES[row["data"]]
            if recipe in EXCLUDED:
                continue
            key = recipe, row["params"], row["seed"]
            scores = rows.setdefault(key, {})
            t = row["task"]
            if t in scores:
                raise ValueError(f"duplicate {t} for {key}")
            m = ast.literal_eval(row["metrics"])
            # The instance config and the summary disagree on MMLU's metric.
            scores[t] = m["acc_per_char" if t.startswith("mmlu_") else "primary_metric"]
            # Exact accuracy fractions identify a lower bound on each test size.
            den = Fraction(m["primary_metric"]).limit_denominator(15000).denominator
            counts[t] = math.lcm(counts.get(t, 1), den)

    subjects = [k for k in counts if k.startswith("mmlu_")]
    assert len(subjects) == 57 and len(rows) == 216
    assert sum(counts[t] for t in subjects) == 14042 and sum(counts.values()) == 37682
    mmlu_sizes = json.loads((HERE / "mmlu_test_counts.json").read_text())
    assert {t.removeprefix("mmlu_"): counts[t] for t in subjects} == mmlu_sizes
    by_task = {t: subjects if t == "mmlu" else [t] for t in TASKS}
    runs = {}
    for key, scores in rows.items():
        rec = runs[key] = {}
        for task, group in by_task.items():
            n = sum(counts[t] for t in group)
            correct = sum(counts[t] * scores[t] for t in group)
            assert abs(correct - round(correct)) < 1e-8
            p = round(correct) / n
            rec[f"{task}/acc"] = (p, p * (1 - p) / (n - 1))
        values, variances = zip(*rec.values())
        rec["macro/acc"] = (float(np.mean(values)), sum(variances) / len(values)**2)
    return runs, {t: sum(counts[c] for c in group) for t, group in by_task.items()}


def decision_accuracy(values, target, indices):
    i, j = np.triu_indices(len(indices), k=1)
    a, b = indices[i], indices[j]
    return float((np.sign(values[a] - values[b]) == np.sign(target[a] - target[b])[:, None]).mean())


def check_perplexity(runs, recipes, seeds, macro, truth):
    saved = json.loads((RESULTS / "ppl_vs_downstream.json").read_text())
    filters = [[("params", "=", size), ("step", "=", step)] for size, step in STEP.items()]
    rows = pq.read_table(PPL, filters=filters).to_pylist()
    columns = [c for c in rows[0] if c.startswith("eval/")]
    corpora = [c.split("/")[1].removesuffix("-validation") for c in columns]
    assert sorted(corpora) == saved["corpora"]
    logs = {}
    for row in rows:
        key = NAMES[row["data"]], row["params"], row["seed"]
        if key in runs:
            assert key not in logs
            logs[key] = [-math.log(row[c]) for c in columns]
    assert logs.keys() == runs.keys()

    def matrix(size):
        return np.array([[logs[r, size, s] for s in seeds[size]] for r in recipes])

    n = len(recipes)
    i, j = np.triu_indices(n, k=1)
    target = np.sign(truth[i] - truth[j])

    def agreement(scores):
        return (np.sign(scores[i] - scores[j]) == target[:, None]).mean(axis=1)

    # Count distinct recipe pairs with their bootstrap multiplicities.
    draws = np.random.default_rng(221).integers(n, size=(2000, n))
    counts = np.array([np.bincount(d, minlength=n) for d in draws])
    weights = counts[:, i] * counts[:, j]

    def interval(values):
        averages = weights @ values / weights.sum(axis=1)
        return np.quantile(averages, [0.025, 0.975]).tolist()

    for size in ("300M", "150M"):
        x = macro(size)
        y = matrix(size).mean(axis=2)
        for k in (1, 3):
            if k == 3:
                x, y = (v.mean(axis=1, keepdims=True) for v in (x, y))
            base = saved["decision"][f"{size}/k{k}"]
            da = agreement(y)
            assert math.isclose(da.mean(), base["accuracy"]["ppl/mean"])
            gap = da - agreement(x)
            np.testing.assert_allclose([gap.mean(), *interval(gap)],
                                       base["contrasts"]["ppl/mean minus macro/acc"], rtol=0, atol=1e-12)

    scores = matrix("1B").mean(axis=1)
    ranking = scores.mean(axis=1)
    same_scale = agreement(ranking[:, None])
    assert math.isclose(same_scale.mean(), saved["same_scale_1B"]["ppl/mean"])
    tau = stats.kendalltau(ranking, truth)
    rho = stats.spearmanr(-ranking, truth)
    c4 = np.exp(-scores[:, corpora.index("c4_en")])
    assert recipes[c4.argmin()] == "c4" and recipes[ranking.argmin()] == "c4"

    scores = matrix("300M")
    p = scores.mean(axis=2)
    a = macro("300M")
    centered_p = p - p.mean(axis=1, keepdims=True)
    centered_a = a - a.mean(axis=1, keepdims=True)
    paired = [float(np.corrcoef(centered_p[:, order].ravel(), centered_a.ravel())[0, 1])
              for order in permutations(range(3))]
    assert math.isclose(paired[0], saved["coupling_300M"]["ppl/mean vs macro/acc"]["r"])
    non_dolma = [i for i, c in enumerate(corpora) if not c.startswith("dolma_")]
    drop_one = [agreement(np.delete(scores, i, axis=2).mean(axis=2)).mean() for i in range(len(corpora))]
    dolma = [i for i, r in enumerate(recipes) if "dolma" in r]
    assert set(ranking.argsort()[-len(dolma):]) == set(dolma)
    checks = {
        "one_billion": {
            "agreement": float(same_scale.mean()), "ci95": interval(same_scale),
            "kendall_negative_log_ppl": [float(tau.statistic), float(tau.pvalue)],
            "spearman_log_ppl": [float(rho.statistic), float(rho.pvalue)],
            "c4_ppl_by_recipe": {r: float(c4[recipes.index(r)]) for r in ("c4", "dclm-baseline-top-fw-3p")},
            "geometric_ppl_11_corpora_c4_recipe": float(np.exp(-ranking.min())),
            "lowest_ppl_recipes": [recipes[i] for i in ranking.argsort()[::-1][:len(dolma)]],
            "highest_ppl_recipe": recipes[ranking.argmin()],
        },
        "one_seed_300m": {
            "within_recipe_r_identity_then_five_permutations": paired,
            "non_dolma_corpora": float(agreement(scores[:, :, non_dolma].mean(axis=2)).mean()),
            "pile_only": float(agreement(scores[:, :, corpora.index("pile")]).mean()),
            "leave_one_corpus_out": [float(min(drop_one)), float(max(drop_one))],
        },
    }
    return p, checks


def summarize(runs):
    ref = json.loads((RESULTS / "eval_selection.json").read_text())
    recipes = ref["recipes"]
    seeds = {z: sorted({s for _, size, s in runs if size == z}) for z in STEP}
    assert all(len(s) == 3 for s in seeds.values())

    def macro(size):
        return np.array([[runs[r, size, s]["macro/acc"][0] for s in seeds[size]] for r in recipes])

    for task in TASKS:
        metric = f"{task}/acc"
        assert math.isclose(snr(runs, metric), ref["snr"][metric], abs_tol=1e-10)
    truth = macro("1B").mean(axis=1)
    rules = gate(runs, "macro/acc", dict(zip(recipes, truth)), "300M")
    comparison = {}
    for size in ("150M", "300M"):
        x = macro(size)
        for k, scores in [(1, x), (3, x.mean(axis=1, keepdims=True))]:
            key = f"{size}/k{k}"
            da = decision_accuracy(scores, truth, np.arange(len(recipes)))
            assert math.isclose(da, ref[key]["aggregate"])
            comparison[key] = da

    a, b = (runs[r, "300M", "small aux 2"]["macro/acc"] for r in ("c4", "dolma1.6++"))
    threshold = 1.96 * math.sqrt(a[1] + b[1])
    example = {
        "seed": "small aux 2",
        "c4": a[0], "dolma1.6++": b[0], "gap": a[0] - b[0],
        "unpaired_threshold": threshold, "scaled_threshold": threshold * math.sqrt(rules["c2"]),
        "three_seed_gap_at_1b": float(truth[recipes.index("c4")] - truth[recipes.index("dolma1.6++")]),
    }

    p, extra = check_perplexity(runs, recipes, seeds, macro, truth)
    groups = {
        "all": recipes,
        "with_dolma": [r for r in recipes if "dolma" in r],
        "without_dolma_or_c4": [r for r in recipes if "dolma" not in r and r != "c4"],
    }
    subsets = {}
    for name, members in groups.items():
        ix = np.array([recipes.index(r) for r in members])
        subsets[name] = {
            "recipes": len(ix), "perplexity": decision_accuracy(p, truth, ix),
            "accuracy": decision_accuracy(macro("300M"), truth, ix),
        }
    return {
        "scope": "Post hoc. Accuracy and corpus perplexity only. No item-level pairing or answer log-probabilities.",
        "perplexity": extra,
        "source": f"allenai/DataDecide-eval-results@{REVISION}, train split, and DataDecide-ppl-results",
        "mmlu": "acc_per_char weighted by subject item counts, 14042 total",
        "items_per_run": 37682, "decision_accuracy": comparison, "gates": rules,
        "worked_example": example, "one_seed_300m_vs_1b": subsets,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs=4, type=Path, help="Four train parquet shards in data/")
    runs, sizes = read_scores(parser.parse_args().files)
    result = summarize(runs)
    result["task_sizes"] = sizes
    result["stopping_policies_reproduced"] = check_stopping(runs)
    (RESULTS / "datadecide_accuracy_check.json").write_text(json.dumps(result, indent=1) + "\n")
