"""Post hoc diagnostics on the cached Part 31 runs. No new training or scoring."""

import gzip
import hashlib
import json
import math
import statistics
from dataclasses import asdict

from scipy import stats

from p31_addendum import CACHE_1024, by_label
from p31_belay_checks import (
    CACHE, DILUTION_REFERENCES, HERE, J, SHARE,
    arm_values, control_means, dilution_values, load_runs, sha,
)

RESULTS = HERE / "results"


def metrics(runs, rung, n_controls, n_treatments):
    labels = by_label(runs, rung)
    control = {s: pair[1] for s, pair in labels.pop("control").items()}
    means = control_means(control, range(n_controls))
    baseline = arm_values([control[s] for s in range(n_controls)], means)
    arms = {
        label: [rows[s][1] for s in range(n_treatments)]
        for label, rows in labels.items()
        if all(s in rows for s in range(n_treatments))
    }
    return baseline, arms, means


def widths(runs, rung, n_controls, n_treatments, expected):
    control, arms, means = metrics(runs, rung, n_controls, n_treatments)
    assert len(arms) == expected
    critical = stats.t.ppf(0.5 + J.CONFIDENCE / 2, n_treatments - 1)
    out = {}
    for g in ("paloma", "uncheatable"):
        match = control[g][:n_treatments]
        paired, welch = [], []
        for label in sorted(arms):
            treatment = arm_values(arms[label], means)[g]
            gain = J.change(g, control[g], treatment)
            welch.append((gain.high - gain.low) / 2)
            differences = [t - c for t, c in zip(treatment, match, strict=True)]
            half = critical * statistics.stdev(differences) / math.sqrt(n_treatments)
            paired.append(half / statistics.mean(match))
        out[g] = {
            "arms": len(arms),
            "mean_paired_half_width": statistics.fmean(paired),
            "mean_welch_half_width": statistics.fmean(welch),
            "ratio_of_mean_widths": statistics.fmean(paired) / statistics.fmean(welch),
            "paired_narrower": int(sum(p < w for p, w in zip(paired, welch, strict=True))),
        }
    return out


def boundaries(per_arm):
    """Count changes from the reference, with and without trade-offs in the yes set."""
    yes = {str(v) for v in J.Verdict if v.is_yes}
    groups = {
        "all": per_arm,
        "datakit_nonreferences": {
            k: v for k, v in per_arm.items() if k.startswith("dk-") and k not in DILUTION_REFERENCES
        },
    }
    out = {}
    for key, group in groups.items():
        changes = {"four_way": [], "yes_no": [], "helps_only": []}
        for row in group.values():
            ref = row["official"]
            shares = row["subset_verdict_shares"]
            changes["four_way"].append(1 - shares[ref])
            for name, allowed in [("yes_no", yes), ("helps_only", {"helps"})]:
                moved = sum(p for v, p in shares.items() if (v in allowed) != (ref in allowed))
                changes[name].append(moved)
            if not math.isclose(1 - changes["yes_no"][-1], row["agreement_yes_no"], abs_tol=1e-12):
                raise ValueError("Inconsistent yes/no rates")
        out[key] = {"arms": len(group)}
        for name, rates in changes.items():
            out[key][name] = {
                "ever": sum(p > 0 for p in rates),
                "over_10pct": sum(p > 0.1 for p in rates),
            }
    return out


def examples(runs, per_arm):
    """Two d512 cases chosen after inspecting the calls. Swap one control seed."""
    data = by_label(runs, "d512")
    control = {i: row[1] for i, row in data["control"].items()}
    arms = {k: [seeds[s][1] for s in range(3)] for k, seeds in data.items()}
    refs = {label: arms[label] for label in DILUTION_REFERENCES}
    out = {}
    for label, drop, add in [
        ("fineweb-edu-sample-10bt-p20-006b29", 3, 6),
        ("dk-swe-rebench-contree-p20-6ee37d", 5, 7),
    ]:
        rows = []
        for ids in (list(range(6)), sorted(set(range(6)) - {drop} | {add})):
            means = control_means(control, ids)
            base = arm_values([control[s] for s in ids], means)
            ref = dilution_values(refs, means, label)
            result = J.judge(base, arm_values(arms[label], means), J.harm_limits(base), ref)
            rows.append({
                "treatment_seeds": [0, 1, 2],
                "control_seeds": ids,
                "verdict": str(result.verdict),
                "groups": {g.group: {**asdict(g), "call": str(g.call)} for g in result.groups},
            })
        if rows[0]["verdict"] != per_arm[label]["official"]:
            raise ValueError(f"{label}: reference verdict differs from the original run")
        out[label] = rows
    return out


def ladder(runs, per_arm):
    """Vary d512 verdicts only. Assume every arm is eligible for all three rungs."""
    base, _, _ = metrics(runs, "d512", 6, 3)
    limits = J.harm_limits(base)
    control, arms, means = metrics(runs, "d768", 3, 3)
    refs = {label: arms[label] for label in DILUTION_REFERENCES}
    labels = by_label(runs, "d768")
    assert set(per_arm) == {a for a in arms if labels[a][0][0]["share"] == SHARE}
    changes = {}
    n_advance = 0
    for label, row in per_arm.items():
        dilution = dilution_values(refs, means, label)
        d768 = J.judge(control, arm_values(arms[label], means), limits, dilution)
        advance = {}
        for verdict in J.Verdict:
            step = J.ladder_step([J.RungResult(verdict, ()), d768], 3)
            advance[str(verdict)] = step == J.LadderStep.NEXT_RUNG
        original = advance[row["official"]]
        n_advance += original
        changed = sum(frac for v, frac in row["subset_verdict_shares"].items() if advance[v] != original)
        if changed:
            changes[label] = {
                "fraction_changed": changed,
                "d768_gain_by_group": {d.group: d.gain.delta for d in d768.groups},
            }
    return {
        "assumption": "Three eligible rungs, d768 fixed, K1 at both widths. No cache eligibility or actual launch data.",
        "d512_any_four_way_change": sum(r["agreement"] < 1 for r in per_arm.values()),
        "d512_any_binary_change": sum(r["agreement_yes_no"] < 1 for r in per_arm.values()),
        "d512_over_10pct_binary_change": sum(r["agreement_yes_no"] < 0.9 for r in per_arm.values()),
        "arms": len(per_arm),
        "advance_under_reference": n_advance,
        "arms_changing_advance_decision": changes,
    }


def main():
    original = json.loads((RESULTS / "p31_belay_checks.json").read_text())
    addendum = json.loads((RESULTS / "p31_addendum.json").read_text())
    raw = gzip.decompress(CACHE.read_bytes())
    if hashlib.sha256(raw).hexdigest() != original["pull_sha256"] or sha(CACHE_1024) != addendum["pull_d1024_sha256"]:
        raise ValueError("Part 31 cache differs from the original data")
    runs = load_runs(raw) | load_runs(gzip.decompress(CACHE_1024.read_bytes()))
    designs = [
        ("d512", 3, 3, 185),
        ("d512", 6, 3, 185),
        ("d512", 6, 6, 13),
        ("d768", 3, 3, 185),
        ("d1024", 3, 3, 91),
    ]
    result = {
        "label": "Post hoc. Scenarios for the original public runs, not observed promotions or coverage.",
        "method": "95% t intervals on gains divided by each comparison's own control mean. Match the first treatment seeds.",
        "relative_widths": {
            f"{rung}_{nt}v{nc}": widths(runs, rung, nc, nt, n)
            for rung, nc, nt, n in designs
        },
        "d512_decision_boundaries": boundaries(original["check_1b_subset_stability"]["per_arm"]),
        "d512_examples": examples(runs, original["check_1b_subset_stability"]["per_arm"]),
        "ladder": ladder(runs, original["check_1b_subset_stability"]["per_arm"]),
    }
    (RESULTS / "p31_decision_sensitivity.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
