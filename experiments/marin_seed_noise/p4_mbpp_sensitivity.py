"""Post hoc Part 4 checks of aggregate variance and original MBPP clustering."""

import gzip
import json
from itertools import combinations

import numpy as np

from analyze_part4_calvin import HERE, SWARM_META, analyze_swarm, load_calvin_ref_sd, load_task_matrices
from random_effects import crossed_anova_two_way

EVALS = HERE.parent / "marin_mixture_research/data/marin-seed-noise-evals/part4_calvin_10seed"


def check_problem_ids(directory):
    reference = None
    expected = None
    for i in range(10):
        with gzip.open(directory / f"proportional_repeat_{i:02d}.json.gz") as f:
            tasks = json.load(f)["instances"]
        keys = {k: sorted((r["id"], r.get("native_id")) for r in rows) for k, rows in tasks.items()}
        if expected is None:
            expected = keys
        if keys != expected:
            raise ValueError(f"{directory}: item IDs changed at repeat {i}")
        members = [t for t in tasks if t.startswith(("mt_mbpp_", "mbpp:"))]
        if len(members) != 18:
            raise ValueError(f"{directory}: expected 18 MBPP tasks")
        for task in members:
            ids = [r["native_id"] for r in sorted(tasks[task], key=lambda r: r["id"])]
            if reference is None:
                reference = ids
            if len(ids) != 500 or len(set(ids)) != 500 or ids != reference:
                raise ValueError(f"{directory}: inconsistent problem IDs for {task}")


def aggregate_components(matrices, cluster):
    """Fixed task mix, independent problem samples across blocks, shared seeds."""
    weight = 1 / len(matrices)
    blocks = [(weight, a) for k, a in matrices.items() if k not in cluster]
    blocks.append((len(cluster) * weight, np.mean([matrices[t] for t in cluster], axis=0)))
    scores = sum(w * a.mean(axis=1) for w, a in blocks)
    total = scores.var(ddof=1)
    interaction = item = 0.0
    for w, a in blocks:
        parts = crossed_anova_two_way(a)
        interaction += w**2 * parts["ms_inter"] / parts["N"]
        item += w**2 * (parts["ms_item"] - parts["ms_inter"]) / (parts["N"] * parts["S"])
    # Half the mean squared paired SE is the interaction contribution.
    paired = [sum(w**2 * (a[i] - a[j]).var(ddof=1) / a.shape[1] for w, a in blocks)
              for i, j in combinations(range(len(scores)), 2)]
    unpaired = sum(w**2 * a.var(axis=1, ddof=1).mean() / a.shape[1] for w, a in blocks)
    np.testing.assert_allclose([interaction, item + interaction], [np.mean(paired) / 2, unpaired], rtol=1e-10)
    return {
        "seed_variance_fixed_items": float(total),
        "item_variance_of_mean": float(item),
        "interaction_variance_of_mean": float(interaction),
        "seed_shift_variance_of_mean": float(total - interaction),
        "shift_share": float((total - interaction) / total),
    }


def main():
    out = {"label": "post hoc", "clusters": "MBPP and 17 translations, 500 shared problem IDs"}
    out["aggregate"] = {}
    for tag, csv_name, seeds in SWARM_META:
        check_problem_ids(EVALS / tag)
        res = analyze_swarm(EVALS, tag, csv_name, seeds, include_original=True)
        out[tag] = res["obe_easy_aggregate"]
        matrices = load_task_matrices(EVALS, tag, load_calvin_ref_sd(csv_name))
        translated = sorted(k for k in matrices if k.startswith("mt_mbpp_"))
        assert len(matrices) == 51 and len(translated) == 17
        out["aggregate"][tag] = {
            "translations_only": aggregate_components(matrices, translated),
            "with_original": aggregate_components(matrices, translated + ["mbpp"]),
        }
        print(tag, out[tag]["clustered_counts_45pairs"])
    (HERE / "results/p4_mbpp_sensitivity.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
