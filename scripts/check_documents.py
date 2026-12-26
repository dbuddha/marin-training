"""Check the shared manuscript tables against saved results, including CI signs."""

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/marin_seed_noise/results"
SWARMS = ("llama_160m_1p2b", "llama_200m_6b", "qwen3_360m_1p6b")
RULES = ("unpaired", "paired")
DOCS = ("paper", "report", "report/tech")
NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?")
FIGURES = {
    "fpr": "fig2_paired_fpr_random_effects.pdf",
    "q1": "fig1_eval_selection.pdf",
    "q5": "fig5_q5_forest.pdf",
    "mdp": "fig3_stopping_mdp.pdf",
    "delphi": "fig4_delphi_11rung_drift_and_noise.pdf",
}


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def check_numbers(context, cells, expected):
    values = NUMBER.findall(" ".join(cells))
    if len(values) != len(expected):
        raise ValueError(f"{context}: {values} vs {expected}")
    for printed, actual in zip(values, expected):
        places = len(printed.partition(".")[2])
        value = float(printed)
        if (not math.isfinite(actual) or (value == 0) != (actual == 0)
                or value * actual < 0 or abs(value - actual) > 0.5 * 10**-places + 1e-12):
            raise ValueError(f"{context}: printed {printed}, source {actual}")
    return len(values)


def rows(tex, name):
    marker = r"\label{tab:" + name + "}"
    if tex.count(marker) != 1:
        raise ValueError(f"Expected one {marker}")
    body = tex.split(marker)[1].split(r"\bottomrule")[0].split(r"\midrule", 1)[1]
    return [[cell.strip() for cell in line.split("&")]
            for line in body.splitlines() if "&" in line]


def selection(tex, paper):
    dd = load("eval_selection")
    sw = load("swarm_selection")["3A"]
    data = {}
    for key in ("300M/k1", "300M/k3", "150M/k1"):
        d = dd[key]
        data[key] = (d["aggregate"], d["snr_selected"], d["ci95"], None, d["hindsight_best"][1])
    for key in ("T1", "T2", "T3"):
        d = sw[key]
        a = d["accuracy"]
        data[key] = (a["R1"], a["R2"], d["contrasts"]["R2-R1"]["ci95"], a.get("R3"), a["R4"])
    count = 0
    for row in rows(tex, "select" if paper else "q1"):
        setting = row[0].removeprefix("DataDecide ")
        match = re.fullmatch(r"(?:DD )?(150M|300M)(?: to 1B)?, (1 seed|3 seeds)", setting)
        if match:
            key = f"{match[1]}/k{match[2][0]}"
            if paper and row[1] != "Accuracy":
                raise ValueError(f"{key}: wrong target {row[1]}")
        elif paper:
            key = setting
            if row[1] != {"T1": "OBE Easy", "T2": "Uncheatable", "T3": "OBE half B"}[key]:
                raise ValueError(f"{key}: wrong target {row[1]}")
        else:
            key = {"Swarms, OBE Easy": "T1", "Swarms, Uncheatable": "T2", "Swarms, half A to B": "T3"}[setting]
        avg, pick, ci, top5, best = data.pop(key)
        expected = [avg, pick] + (ci if paper else []) + ([] if top5 is None else [top5]) + [best]
        count += check_numbers(key, row[2 if paper else 1:], expected)
    if data:
        raise ValueError(f"Missing selection rows: {list(data)}")
    return count


def false_calls(tex, paper):
    dd = load("random_effects")["datadecide"]
    swarm = load("part4_calvin_10seed")
    delphi = load("part5_delphi_11rung")["fpr_11rung_3e18_to_1e22"]
    p6 = load("part6_paloma_and_sft")
    sft = p6["part6b_12seed_sft_gen"]["benchmarks"]
    acc = load("transfer_checks")["q2_swarm_accuracy"]
    original = load("p4_mbpp_sensitivity")
    bpbs = [swarm[s]["obe_easy_aggregate"] for s in SWARMS]
    counts = [[acc[s][rule + "_false_calls"] for s in SWARMS] for rule in RULES]
    delphi_keys = ("gsm8k/bpb", "hellaswag/gold_lpc", "arc_easy/gold_lpc",
                   "arc_easy/acc_norm", "hellaswag/acc_norm")

    def pct(d, pattern):
        return [100 * d[pattern.format(rule)] for rule in RULES]

    def rates(size, metric):
        return pct(dd[size]["macro_same_recipe_fpr"][metric], "{}_item_se_fpr")

    swarm_rows = [pct(d, "{}_item_se_fpr_clustered") for d in bpbs]
    dd_rows = [rates("300M", m) for m in ("acc", "lpc")]
    delta = [pct(delphi[key], "same_code_{}_fpr") for key in delphi_keys]
    expected = dd_rows + swarm_rows + delta
    if paper:
        expected = swarm_rows + dd_rows[::-1] + delta + [
            [100 * f(c) / 45 for c in counts for f in (min, max)],
            pct(sft["gsm8k"]["fpr_avg16_66pairs"], "{}_fpr"),
        ]
    n = 0
    for row, values in zip(rows(tex, "fpr"), expected, strict=True):
        n += check_numbers(row[:2], row[-2:], values)
    if not paper:
        return n

    extra = [rates(z, m) for m in ("lpc", "acc") for z in ("150M", "300M", "1B")]
    extra.append([100 * d[rule + "_item_se_fpr_naive"] for rule in RULES for d in bpbs])
    for group in (bpbs, [original[s] for s in SWARMS]):
        cols = [d["clustered_counts_45pairs"] for d in group]
        extra.append([v for i in (0, 1) for v in [*(c[i] for c in cols), 45]])
    extra.append([*counts[0], 45, *counts[1], 45])
    pal = p6["part6a_raw_paloma16"]["calvin_10seed_long4"]
    extra.append([100 * pal[s][f"long4_{rule}_fpr"] for rule in RULES for s in SWARMS])
    for label, keys in (("same_code", delphi_keys), ("all_3seed", ("gsm8k/bpb", "arc_easy/acc_norm"))):
        for key in keys:
            a, b, pairs = delphi[key][label + "_counts"]
            extra.append([a, pairs, b, pairs])
    for name in ("greedy", "avg16"):
        pair = [sft[k][f"fpr_{name}_66pairs"] for k in ("gsm8k", "math500")]
        extra.append([v for rule in RULES for v in [*(d[rule + "_cnt"] for d in pair), 66]])
    for row, numbers in zip(rows(tex, "fpr-all"), extra, strict=True):
        n += check_numbers(row[:3], row[-2:], numbers)
    return n


def q5(tex, paper):
    a = load("p9_swarm")["A_decision"]
    b = load("transfer_checks")["q5_disjoint_tasks"]
    # Part 9 stores the opposite contrast, including the opposite interval.
    d, lo, hi = a["contrasts"]["uncheatable minus acc_macro"]
    primary = [
        [9, a["n_mixtures"], a["accuracy"]["acc_macro"], a["accuracy"]["uncheatable"], -d, -hi, -lo],
        [9, b["mixtures"], b["accuracy_other_half"], b["perplexity"]["uncheatable"], b["accuracy_minus_perplexity"], *b["ci95"]],
    ]
    secondary = []
    for part, file in [(24, "p24_analysis"), (28, "p28_analysis"), (29, "p29_older_swarm")]:
        result = load(file)["final"]
        scores, = [v for k, v in result.items() if k.startswith("A_vs_")]
        prefix = "qwen3_" if part == 28 else ""
        for group, key, contrast in [(primary, "uncheatable_bpb", "D_primary"),
                                     (secondary, "skill_bpb_half_a", "D_same_skill")]:
            diff = result[contrast]
            group.append([part, result["mixtures"], scores[prefix + "accuracy_half_a"]["A"],
                          scores[prefix + key]["A"], diff["D"], *diff["ci95"]])
    n = 0
    expected = primary if paper else primary + secondary
    for row, data in zip(rows(tex, "ppl" if paper else "q5"), expected, strict=True):
        n += check_numbers(row[:2], row[:1] + row[2:], data)
    return n


def pairing(tex, paper):
    saved = load("p31_belay_checks")["check_2_pairing"]
    rungs = [saved["d512"], saved["d768"]]
    if paper:
        rungs.append(load("p31_addendum")["d1024_pairing"])
    n = 0
    groups = set(rungs[0]["R"])
    for row in rows(tex, "belay" if paper else "p31-pairing"):
        key = row[0].lower().split()[0]
        groups.remove(key)
        values = [v for rung in rungs for v in [rung["R"][key], *rung["interval"][key]]]
        for rung in rungs[:2]:
            pairs = [p[key] for p in rung["seed_pairs_R"].values()]
            values += [min(pairs), max(pairs)]
        n += check_numbers(key, row[1:], values)
    if groups:
        raise ValueError(f"Missing Belay groups: {groups}")
    return n


def noise(tex):
    saved = load("noise_table")["rows"]
    n = 0
    for row, i in zip(rows(tex, "noise"), (0, 1, 7, 8, 9, 10), strict=True):
        d = saved[i]
        seeds = d["seeds_per_arm_power80"]
        expected = [d["seed_sd"], *d["sd_ci95"], d["chance_win_under_bar"],
                    seeds["delta_0.005"], seeds["delta_0.002"]]
        n += check_numbers(row[:2], row[2:], expected)
    return n


def seed_table(tex, paper):
    records = load("p25_pooled_seed_sd")["full_seed"]
    sources = ("scan: pinlinxu, 3 groups,", "asartran 1.0e19,", "scan: michaeljryan, 5 groups,", "Delphi dense pairs pooled 9e18")
    n = 0
    for row, name in zip(rows(tex, "seeds" if paper else "p25-full"), sources, strict=True):
        d, = [r for r in records if r["source"].startswith(name) and r["metric"] == "uncheatable_bpb"]
        groups = d["n"] - d["df"]
        n += check_numbers(name, row[-2:], [d["sd"], d["df"], *d["sd_ci95"]])
        design = row[0] if paper else row[3]
        n += check_numbers(name, [design[design.index("$"):]], [groups, d["n"] / groups])
        if paper:
            flops = d["flops"] if isinstance(d["flops"], list) else [d["flops"]]
            n += check_numbers(name, row[1:2], [f / 1e18 for f in sorted(set(flops))])
    return n


def recommendation_table(tex):
    data = rows(tex, "which")
    p4 = load("part4_calvin_10seed")
    bpbs = [p4[s]["obe_easy_aggregate"] for s in SWARMS]
    acc = load("transfer_checks")["q2_swarm_accuracy"]
    n = 0
    for row, values, pattern in [(data[1], bpbs, "{}_item_se_fpr_clustered"),
                                 (data[2], list(acc.values()), "{}_false_calls")]:
        factor = 100 if values is bpbs else 100 / 45
        rates = [f(v[pattern.format(rule)] for v in values) * factor
                 for rule in ("paired", "unpaired") for f in (min, max)]
        n += check_numbers(row[0], row[-1:], rates)
    pairing = load("p31_belay_checks")["check_2_pairing"]
    ratios = [pairing[d]["R"][g] for d in ("d512", "d768") for g in ("paloma", "uncheatable")]
    grid = load("delphi_seed_grid")["metrics"]
    keys = ("eval/paloma/macro_loss", "eval/uncheatable_eval/macro_bpb")
    tpu = [1 / grid[k]["arm_gap"]["variance_ratio_unpaired_over_paired"] for k in keys]
    n += check_numbers("variance ratios", data[3][-1:], [min(ratios), max(ratios), 512, 768, *tpu])
    n += check_numbers("SD interval", data[4][-1:], [*load("sd_interval")["true_sd_over_estimate_95"]["3"], 3])
    return n


def study_record(tex):
    n = 0
    dd = load("eval_selection")
    for row in rows(tex, "p02"):
        d = dd[row[0] + "/k" + row[1]]
        n += check_numbers("Part 2", row[2:], [d["aggregate"], d["snr_selected"], d["hindsight_best"][1], *d["ci95"]])
    for row, k in zip(rows(tex, "p02-gate"), ("item_se", "band_1pct", "f2_ratio"), strict=True):
        d = dd["gate_300M_k1"]["macro/acc"][k]
        n += check_numbers(k, row[1:], [d["called"], d["accuracy_when_called"]])
    sw = load("swarm_selection")["3A"]
    for row in rows(tex, "p03a"):
        key = row[0].split(":")[0]
        d = sw[key]
        a = d["accuracy"]
        snr = [d["R2_snr"]] if key != "T3" else []
        five = [a["R3"]] if "R3" in a else []
        values = [a["R1"], a["R2"], *snr, *five, a["R4"], *d["contrasts"]["R2-R1"]["ci95"]]
        n += check_numbers(key, row[1:], values)
    p4 = load("part4_calvin_10seed")
    for row, swarm in zip(rows(tex, "p04"), SWARMS, strict=True):
        d = p4[swarm]
        a = d["obe_easy_aggregate"]
        u, p, pairs = a["clustered_counts_45pairs"]
        n += check_numbers(swarm, row[2:], [
            a["seed_sd_10"], d["gate3_fidelity"]["obe_easy_ref_sd"],
            a["item_se_rep00_clustered"], a["seed_sd_over_item_se_clustered"],
            a["median_task_seed_share"], d["cross_task_seed_correlation"]["mean_offdiag_task_seed_corr"],
            u / pairs, u, pairs, p / pairs, p, pairs,
        ])
    p5 = load("part5_delphi_11rung")["fpr_11rung_3e18_to_1e22"]
    for row in rows(tex, "p05"):
        key = row[0].removeprefix(r"\path{").removesuffix("}")
        d = p5[key]
        values = [d["pooled_ms_seed_share_same_code"], d["median_global_seed_share_same_code"]]
        for group in ("same_code_counts", "all_3seed_counts"):
            u, p, pairs = d[group]
            values.extend([u / pairs, u, pairs, p / pairs, p, pairs])
        n += check_numbers(key, row[1:], values)
    dd = load("ppl_vs_downstream")["decision"]
    keys = ("300M/k1", "300M/k3", "150M/k1", "150M/k3")
    if "Accuracy minus perplexity" not in tex.split(r"\label{tab:p09-dd}")[1].split(r"\midrule")[0]:
        raise ValueError("Check sign convention in the DataDecide transfer table")
    for row, key in zip(rows(tex, "p09-dd"), keys, strict=True):
        size, count = key.split("/k")
        if not row[0].startswith(f"{size}, {count} seed"):
            raise ValueError(f"{key}: wrong recipe size or seed count")
        a = dd[key]["accuracy"]
        diff, lo, hi = dd[key]["contrasts"]["ppl/mean minus macro/acc"]
        n += check_numbers(key, row[1:], [a["macro/acc"], a["macro/lpc"], a["ppl/mean"], -diff, -hi, -lo])
    p9 = load("p9_swarm")["A_decision"]
    for row, key in zip(rows(tex, "p09-a")[:2], ("uncheatable", "obe_easy_bpb"), strict=True):
        diff, lo, hi = p9["contrasts"][key + " minus acc_macro"]
        n += check_numbers(key, row[1:], [p9["accuracy"][key], -diff, -hi, -lo])
    centers = load("p27_posthoc")["center_controls"]
    for i, key in enumerate(("u", "o"), start=1):
        d = centers[key]
        expected = [[d["sd"][name]] for name in ("mix_db1d7fb7016cd2c7", "mix_a1dd74a99c5a447b", "proportional")]
        expected += [[d["pooled_sd"], *d["ci95"]], [d["bartlett_p"]],
                     [d["corr_same_data_seed"]] + ([d["corr_p"]] if key == "u" else []),
                     [d["sd_difference"], d["sd_difference_if_independent"]]]
        for row, values in zip(rows(tex, "p27-center"), expected, strict=True):
            n += check_numbers(row[0], [row[i]], values)
    return n


def transfer_record(tex):
    primary = [("accuracy_half_a", None), ("uncheatable_bpb", "D_primary"),
               ("obe_easy_bpb", "D_obe_easy"), ("skill_bpb_half_a", "D_same_skill")]
    secondary = [("accuracy_half_b_shares_problems", None), ("uncheatable_bpb", "D_same_task_vs_uncheatable"),
                 ("task_bpb_half_b_shares_problems", "D_same_task_vs_same_task_bpb"),
                 ("qa25_bpb_shares_problems", None)]
    n = 0
    for part, file in [(24, "p24_analysis"), (28, "p28_analysis"), (29, "p29_older_swarm")]:
        result = load(file)["final"]
        scores, = [v for k, v in result.items() if k.startswith("A_vs_")]
        if part == 24:
            data = rows(tex, "p24-disjoint") + rows(tex, "p24-shared")
            keys = primary + [("qwen3_own_half_a", None)] + secondary + [("accuracy_all20_shares_problems", None)]
        elif part == 28:
            data = rows(tex, "p28-main")
            own = [(secondary[0][0], "D_same_task_vs_uncheatable"), secondary[2]]
            keys = [("qwen3_" + k, c) for k, c in primary + own] + [("llama200_own_half_a", None)]
        else:
            data = [r for r in rows(tex, "p29-main") if not r[0].startswith("Shares problems")]
            keys = primary + [("target_own_half_a", None)] + secondary + [("accuracy_all_shares_problems", None)]
        for row, (k, contrast) in zip(data, keys, strict=True):
            s = scores[k]
            expected = [s["A"], *s["ci95"]]
            if part == 28:
                expected.append(s["ceiling"])
            if contrast:
                d = result[contrast]
                expected.extend([d["D"], *d["ci95"]])
                if not row[-1].startswith(d["label"]):
                    raise ValueError(f"{part} {k}: unexpected label {row[-1]}")
            n += check_numbers(f"{part} {k}", row[1:-1], expected)
    return n


def figures(tex, doc):
    expected = {"fpr": FIGURES["fpr"], "select": FIGURES["q1"]} if doc == "paper" else FIGURES
    directory = ROOT / doc
    if doc == "report/tech":
        if r"\graphicspath{{../figures/}}" not in tex:
            raise ValueError("Check technical report figure path")
        directory = directory.parent / "figures"
    found = {}
    for block in re.findall(r"\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}", tex, re.S):
        image, = re.findall(r"\\includegraphics(?:\[.*?\])?\{([^}]+)\}", block)
        label, = re.findall(r"\\label\{fig:([^}]+)\}", block)
        if label in found:
            raise ValueError(f"{doc}: repeated figure {label}")
        name = found[label] = Path(image).name
        if (directory / image).read_bytes() != (ROOT / "report/figures" / name).read_bytes():
            raise ValueError(f"{doc}: shared figure differs: {name}")
    if found != expected or len(found) != tex.count(r"\includegraphics"):
        raise ValueError(f"{doc}: check figures and labels {found}")
    return len(found)


def main():
    for doc in DOCS:
        tex = (ROOT / doc / "main.tex").read_text()
        paper = doc == "paper"
        style = "[preprint]{icml2026}" if paper else "{iclr2026_conference,times}"
        if style not in tex or r"\onecolumn" in tex or (r"\twocolumn" in tex) != paper:
            raise ValueError(f"{doc}: unexpected document class or column switch")
        n = selection(tex, paper) + false_calls(tex, paper) + q5(tex, paper)
        if not paper:
            n += noise(tex)
        if doc != "report":
            n += pairing(tex, paper) + seed_table(tex, paper)
            n += recommendation_table(tex) if paper else study_record(tex) + transfer_record(tex)
        print(f"{doc}: {n} table values, {figures(tex, doc)} figures, layout OK")


if __name__ == "__main__":
    main()
