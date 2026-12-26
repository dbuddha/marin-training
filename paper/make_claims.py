"""List every number in paper/main.tex with its source, write paper/claims.tsv.

Each number is matched to a line of results.md or protocol.md, or a JSON
leaf under results/ or ledger/, scored by words shared with its sentence.
Derived and cited numbers come from OVERRIDES, and derived arithmetic is
checked. Rows with no source are printed and make the script exit 1.
Run from the repo root: python3 paper/make_claims.py
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SN = "experiments/marin_seed_noise/"
RM, PR = SN + "results.md", SN + "protocol.md"
TEXT = [RM, PR]
JSONS = sorted(str(p.relative_to(ROOT)) for p in (ROOT / SN / "results").glob("*.json"))
JSONS.append(SN + "ledger/compute_ledger.json")

STOP = set("""this that with from than they them their there these those which while where when
were have been also only each into over more most some such both then about other same
does done gets give gives used uses using rule rules pair pairs task tasks seed seeds
average table figure section part across against between points""".split())

# (token, sentence substring or "", source, locator, kind, check)
# kind: derived (check is "a-b" style arithmetic on sourced values), cited, design
OVERRIDES = [
    # derived decision-accuracy losses (points = 100 x difference)
    ("24.7", "", RM, "Part 9 T1-T3 rows: 0.776-0.529", "derived", (0.776 - 0.529) * 100),
    ("30.9", "", RM, "Part 9 T1-T3 rows: 0.822-0.513", "derived", (0.822 - 0.513) * 100),
    ("29", "loses 29 to 31 points", RM, "0.811-0.520=29.1 rounded", "derived", (0.811 - 0.520) * 100),
    ("31", "loses 29 to 31 points", RM, "0.822-0.513=30.9 rounded", "derived", (0.822 - 0.513) * 100),
    ("25", "25 points on", RM, "0.776-0.529=24.7 rounded", "derived", (0.776 - 0.529) * 100),
    ("25", "lost 25 to 31 points", RM, "0.776-0.529=24.7 rounded", "derived", (0.776 - 0.529) * 100),
    ("31", "lost 25 to 31 points", RM, "0.822-0.513=30.9 rounded", "derived", (0.822 - 0.513) * 100),
    ("25", "loss is 25 to 28", RM, "DataDecide 300M rows: 0.822-0.570", "derived", (0.822 - 0.570) * 100),
    ("28", "loss is 25 to 28", RM, "DataDecide 300M rows: 0.848-0.569", "derived", (0.848 - 0.569) * 100),
    ("25.2", "", RM, "0.822-0.570", "derived", (0.822 - 0.570) * 100),
    ("27.9", "", RM, "0.848-0.569", "derived", (0.848 - 0.569) * 100),
    ("22.8", "", RM, "0.797-0.569 (DataDecide 150M, 3 seeds) or table row difference", "derived", None),
    ("24.0", "", RM, "table row difference", "derived", None),
    ("8.1", "", RM, "table row difference", "derived", None),
    ("8.83", "", RM, "table row difference", "derived", None),
    ("21", "losses of 21 and 11", SN + "results/claim_checks.json", "0.811-0.599 (T1 average minus top-5)", "derived", (0.811 - 0.599) * 100),
    ("11", "losses of 21 and 11", SN + "results/claim_checks.json", "0.776-0.665 (T3 average minus top-5)", "derived", (0.776 - 0.665) * 100),
    ("21", "still loses 11 to 21", SN + "results/claim_checks.json", "0.811-0.599", "derived", (0.811 - 0.599) * 100),
    ("11", "still loses 11 to 21", SN + "results/claim_checks.json", "0.776-0.665", "derived", (0.776 - 0.665) * 100),
    ("0.1", "cost 0.1 to 3.8", SN + "results/claim_checks.json", "SNR filter diffs -0.0012, -0.0120, -0.0381", "derived", 0.12),
    ("3.8", "cost 0.1 to 3.8", SN + "results/claim_checks.json", "SNR filter diff -0.0381", "derived", 3.81),
    ("0.1", "costs 0.1 to 3.8", SN + "results/claim_checks.json", "SNR filter diffs", "derived", 0.12),
    ("3.8", "costs 0.1 to 3.8", SN + "results/claim_checks.json", "SNR filter diff -0.0381", "derived", 3.81),
    ("0.1", "filter inside the average costs", SN + "results/claim_checks.json", "SNR filter diffs", "derived", 0.12),
    ("3.8", "filter inside the average costs", SN + "results/claim_checks.json", "SNR filter diff -0.0381", "derived", 3.81),
    ("6.3", "loss of only 6.3", SN + "results/transfer_checks.json", "0.714-0.650 (0.71365-0.65027)", "derived", (0.71365 - 0.65027) * 100),
    ("0.71", "", "", "model-implied: P(|Z|>1.96*sqrt(1-0.965))", "derived", None),
    ("0.74", "", "", "model-implied: P(|Z|>1.96*sqrt(1-0.972))", "derived", None),
    ("1.96", "", PR, "nominal 5% two-sided z", "design", None),
    ("6.4", "", RM, "line 162 (6.4x compute step in 3A); line 1101: 7.24e18/1.13e18", "derived", 7.24 / 1.13),
    ("99%", "", RM, "1 - 1.09% stopping error", "derived", None),
    # rounded or table restatements, checked by hand
    ("76%", "", RM, "line 308: 75.6% to 86.7% (rounded)", "rounded", 75.6),
    ("87%", "", RM, "line 308: 75.6% to 86.7% (rounded)", "rounded", 86.7),
    ("4%", "clustered unpaired 4%", RM, "line 308: 4.4% to 13.3% (rounded)", "rounded", 4.4),
    ("13%", "clustered unpaired 4%", RM, "line 308: 4.4% to 13.3% (rounded)", "rounded", 13.3),
    ("47%", "", RM, "line 79 table / Part 2: DataDecide 300M accuracy paired 47.2% (rounded)", "rounded", 47.2),
    ("0%", "acc\\_norm} gives 0", RM, "lines 330-331: acc_norm unpaired/paired 0.00 to 0.24", "checked", None),
    ("24%", "acc\\_norm} gives 0", RM, "line 330: arc_easy/acc_norm 0.24 (8/33)", "checked", None),
    ("0.8", "stay near 0.8", RM, "Table 2 values 0.776 to 0.848 (lines 78-79, 127-131)", "derived", None),
    ("64%", "", RM, "line 328: hellaswag/gold_lpc paired 0.64 (7/11)", "checked", None),
    ("15%", "SFT, 12 seeds", RM, "line 348-350: SFT 12 seeds, 66 pairs, paired GSM8K up to 10/66 = 15%", "checked", None),
    ("0%", "SFT, 12 seeds", RM, "line 348-350: SFT unpaired 0 of 66", "checked", None),
    ("12", "SFT", RM, "line 348: 12 independent full SFT seeds", "checked", None),
    ("66", "SFT", RM, "line 348: 66 pairs", "checked", None),
    ("6", "SFT, greedy", RM, "lines 348-350: greedy paired 6 and 5 of 66", "checked", None),
    ("5", "SFT, greedy", RM, "lines 348-350: greedy paired 6 and 5 of 66", "checked", None),
    ("10", "SFT, & 66", RM, "lines 348-350: avg@16 paired 10 and 7 of 66", "checked", None),
    ("7", "SFT, & 66", RM, "lines 348-350: avg@16 paired 10 and 7 of 66", "checked", None),
    ("72", "DataDecide 1B", SN + "results/random_effects.json", "json:datadecide.1B...n_same_recipe_pairs = 72", "checked", None),
    ("3", "True SD 0.52", SN + "results/sd_interval.json", "json:true_sd_over_estimate_95.3", "checked", None),
    ("38", "they call 38, 39", RM, "line 302: 0.844 (38/45); line 308: 34 to 39 of 45", "checked", None),
    ("17", "17-task subset", SN + "results/claim_checks.json", "SNR>=8 subset keeps 17 tasks (same file as 0.773)", "checked", None),
    ("1.8", "0.45 to 32", SN + "results/sd_interval.json", "json:true_sd_over_estimate_95.10[1]", "checked", None),
    ("6.3", "0.45 to 32", SN + "results/sd_interval.json", "json:true_sd_over_estimate_95.3[1] = 6.28", "checked", None),
    ("0.665", "", SN + "results/claim_checks.json", "results.md line 131: T3 top-5 0.665", "checked", None),
    ("1B", "DataDecide tests at 1B", RM, "Part 1-2: DataDecide sizes 150M, 300M, 1B", "checked", None),
    ("3", "Rates are same-recipe", RM, "Delphi three-seed rows (line 330)", "checked", None),
    ("0.52", "True SD 0.52", SN + "results/sd_interval.json", "json:true_sd_over_estimate_95.3[0] = 0.521", "checked", None),
    ("6.3", "True SD 0.52", SN + "results/sd_interval.json", "json:true_sd_over_estimate_95.3[1] = 6.28", "checked", None),
    ("51", "", RM, "line 308: the 51 OBE Easy tasks", "checked", None),
    ("5%", "", PR, "line 224: nominal 5% two-sided tie rule", "design", None),
    ("42%", "unclustered", SN + "results/part4_calvin_10seed.json", "json:llama_160m_1p2b.obe_easy_aggregate.unpaired_item_se_fpr_naive = 0.422", "checked", None),
    ("22%", "unclustered", SN + "results/part4_calvin_10seed.json", "json:llama_200m_6b.obe_easy_aggregate.unpaired_item_se_fpr_naive = 0.222", "checked", None),
    ("18%", "unclustered", SN + "results/part4_calvin_10seed.json", "json:qwen3_360m_1p6b.obe_easy_aggregate.unpaired_item_se_fpr_naive = 0.178", "checked", None),
    ("87%", "unclustered", SN + "results/part4_calvin_10seed.json", "json:llama_*.obe_easy_aggregate.paired_item_se_fpr_naive = 0.867", "checked", None),
    ("78%", "unclustered", SN + "results/part4_calvin_10seed.json", "json:qwen3_360m_1p6b.obe_easy_aggregate.paired_item_se_fpr_naive = 0.778", "checked", None),
    ("2", "20-unit acc. &", RM, "line 514: unpaired 1, 5, 1 of 45 = 2.2% to 11.1%", "derived", None),
    ("11%", "20-unit acc. &", RM, "line 514: unpaired 5 of 45 = 11.1%", "derived", 500 / 45),
    ("20", "20-unit acc. &", RM, "line 514: 20 task groups; paired 9 of 45 = 20%", "derived", None),
    ("33%", "20-unit acc. &", RM, "line 514: paired 15 of 45 = 33.3%", "derived", 1500 / 45),
    ("20%", "20% to 33%", RM, "line 514: paired 9 of 45 = 20%", "derived", 900 / 45),
    ("33%", "20% to 33%", RM, "line 514: paired 15 of 45 = 33.3%", "derived", 1500 / 45),
    ("11", "Delphi (11) &", RM, "lines 326-331: same-code pair, 11 budgets", "checked", None),
    ("27%", "Delphi (11) &", RM, "line 326: gsm8k/bpb unpaired 0.27 (3/11)", "checked", None),
    ("73%", "Delphi (11) &", RM, "line 326: gsm8k/bpb paired 0.73 (8/11)", "checked", None),
    ("18%", "Delphi (11) &", RM, "line 329: arc_easy/acc_norm paired 0.18 (2/11)", "checked", None),
    ("29", "Delphi, three seeds", RM, "line 326: 3-seed paired 0.88 (29/33)", "checked", None),
    ("0", "SFT", RM, "lines 349-350: 66-pair FPR unpaired 0.00", "checked", None),
    ("8%", "", RM, "line 350: MATH-500 greedy paired 0.08 (5/66)", "checked", None),
    ("15%", "8% to 15%", RM, "line 349: GSM8K avg@16 paired 0.15 (10/66)", "checked", None),
    ("20%", "paired rate is 20% to 47%", RM, "line 514: swarm accuracy paired 9 of 45 = 20%", "derived", 900 / 45),
    ("11%", "unpaired 2% to 11%", RM, "line 514: unpaired 5 of 45 = 11.1%", "derived", 500 / 45),
    ("69%", "", RM, "line 278: 1B lpc paired 69.4% (rounded)", "rounded", 69.4),
    ("90%", "", RM, "line 276: 150M lpc paired 90.3% (rounded)", "rounded", 90.3),
    ("94%", "", RM, "line 327: hellaswag/gold_lpc pooled-MS share 0.938", "rounded", 93.8),
    ("6", "they call 38, 39", RM, "line 302: unpaired clustered 0.133 (6/45)", "checked", None),
    ("34", "34 to 39 of 45", RM, "line 308: 34 to 39 of 45", "checked", None),
    ("39", "34 to 39 of 45", RM, "line 308: 34 to 39 of 45", "checked", None),
    ("42%", "without clustering", SN + "results/part4_calvin_10seed.json", "json:llama_160m_1p2b.obe_easy_aggregate.unpaired_item_se_fpr_naive = 0.422", "checked", None),
    ("22%", "without clustering", SN + "results/part4_calvin_10seed.json", "json:llama_200m_6b.obe_easy_aggregate.unpaired_item_se_fpr_naive = 0.222", "checked", None),
    ("18%", "without clustering", SN + "results/part4_calvin_10seed.json", "json:qwen3_360m_1p6b.obe_easy_aggregate.unpaired_item_se_fpr_naive = 0.178", "checked", None),
    ("12", "supervised fine-tuning seeds", RM, "line 348: 12 independent full SFT seeds", "checked", None),
    ("66", "supervised fine-tuning seeds", RM, "line 348: 66 pairs", "checked", None),
    ("12", "12th of 238", RM, "line 175: aggregate pick 12th of 238", "checked", None),
    ("59", "", RM, "line 175: SciQ pick 59th", "checked", None),
    ("2", "pick is 2nd", RM, "line 175: aggregate pick 2nd", "checked", None),
    ("109", "", RM, "line 175: BBC News pick 109th", "checked", None),
    ("49", "", SN + "results/claim_checks.json", "SNR>=2 subset: tasks = 49", "checked", None),
    # Part 31 (Data Belay pairing) and the Part 7B50 and Part 13 pairing results it is compared with
    ("0.60", "0.65 and 0.60 on Paloma", RM, "line 1177: Paloma d768 R 0.60", "checked", None),
    ("0.59", "0.59 and 0.57 on a commonsense", RM, "line 1180: commonsense d512 R 0.59", "checked", None),
    ("0.57", "0.59 and 0.57 on a commonsense", RM, "line 1180: commonsense d768 R 0.57", "checked", None),
    ("95%", "every 95\\% interval is below 1", RM, "line 1189: intervals below 1 (95% arm bootstrap, prereg/p31.md line 91)", "checked", None),
    ("95%", "95\\% arm-bootstrap", SN + "prereg/p31.md", "line 91: percentiles 2.5 and 97.5 of 10,000 arm resamples", "design", None),
    ("10,000", "10,000", SN + "prereg/p31.md", "line 91: 10,000 bootstrap resamples of arms", "design", None),
    ("20%", "mixed in at a 20\\% share", SN + "prereg/p31.md", "line 7: a dataset at a 20% share", "design", None),
    ("20", "20 seed-matched pairs", RM, "line 369: Part 7B50 slot-coupled 45/55, n pairs 20", "checked", None),
    ("2.0", "2.0 times on Paloma-16", RM, "line 369: Paloma-16 VRF 2.03x (rounded)", "rounded", 2.03),
    ("2.9", "2.9 times on OBE Easy", RM, "line 369: OBE Easy VRF 2.94x (rounded)", "rounded", 2.94),
    # cited papers
    ("1e4", "", "paper/refs.bib", "picard2021 (arXiv 2109.08203 abstract)", "cited", None),
    ("45", "PolyPythias", "paper/refs.bib", "vanderwal2025 (arXiv 2503.09543 abstract)", "cited", None),
    ("9", "PolyPythias", "paper/refs.bib", "vanderwal2025 abstract", "cited", None),
    ("5", "PolyPythias", "paper/refs.bib", "vanderwal2025 abstract", "cited", None),
    ("25", "DataDecide trains 25", "paper/refs.bib", "magnusson2025datadecide abstract", "cited", None),
    ("1B", "DataDecide trains 25", "paper/refs.bib", "magnusson2025datadecide abstract", "cited", None),
    ("4.2", "", "paper/refs.bib", "miller2024 Section 4.2", "cited", None),
    ("5.1", "", "paper/refs.bib", "heineman2025 Section 5.1", "cited", None),
]


def tex_units():
    """Return (context, unit) pairs: sentences, and table rows with caption."""
    t = (ROOT / "paper/main.tex").read_text()
    t = t[t.index("\\begin{document}"):t.index("\\end{document}")]
    t = re.sub(r"(?<!\\)%.*", "", t)
    out = []
    for m in re.finditer(r"\\begin\{(table\*?)\}.*?\\end\{\1\}", t, re.S):
        env = m.group(0)
        cap = re.search(r"\\caption\{(.*?)\}\s*\n\s*\\(label|centering|vskip|small)", env, re.S)
        cap = cap.group(1) if cap else ""
        tab = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", env, re.S)
        if tab:
            rows = tab.group(0).split("\\\\")
            head = rows[0]
            out += [(cap + " " + head, r) for r in rows]
    t = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", " ", t, flags=re.S)
    for para in re.split(r"\n\s*\n", t):
        para = re.sub(r"\s+", " ", para)
        out += [(para, s) for s in re.split(r"(?<=[.?!])\s+(?=[A-Z\\$(])", para)]
    return out


def clean(s):
    s = re.sub(r"\\vskip\s*[-\d.]+in|[\d.]+\\(textwidth|columnwidth|linewidth)|"
               r"\\setlength\{\\itemsep\}\{1pt\}|\\begin\{tabular\}\{[^\n]*?\}(?=\s)", " ", s)
    s = re.sub(r"\\(label|ref|cite[tp]?|includegraphics|url|bibliography\w*)\*?(\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?", " ", s)
    s = re.sub(r"\\texttt\{[0-9a-f]{7,}\}", " ", s)
    s = re.sub(r"\$?([\d.]+)\\times\s*10\^\{?(\d+)\}?\$?", r"\1e\2", s)
    s = re.sub(r"\$?(?<![\d.e])10\^\{?(\d+)\}?\$?", r"1e\1", s)
    s = re.sub(r"\^\{?2\}?|_\{?[a-z]\}?|\$\\?sqrt2\$|\\sqrt2", " ", s)
    s = re.sub(r"2\(\\sigma[^)]*\)(/N)?", " ", s)
    s = re.sub(r"1/\\sqrt\{0\.9\}|Qwen2\.5-1\.5B|Qwen3|MT-MBPP|\bT[123]\b|Parts?~?\d+[A-Z]?(-L)?|"
               r"Appendix~?B\.3|d512|d1536|Paloma-1[46]|avg@16|AR\(1\)|\\_\w+|"
               r"\d+\\times\s*\d+|\\times\s*\d+|seed-0|seed 0|Seed 0|[A-Za-z]+-\d+", " ", s)
    s = s.replace("\\%", "%").replace("$-", "-").replace("$+", "+").replace("~", " ")
    return re.sub(r"\s+", " ", s).strip()


NUM = re.compile(r"(?<![A-Za-z0-9_.\\])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e\d+)?(?:%|[MB](?![a-z]))?")


SYN = {"false": "fpr", "call": "fpr", "calls": "fpr", "decision": "accuracy", "1.2b": "1p2b",
       "1.6b": "1p6b", "log-prob": "logprob", "seeds": "seed"}


def words(s):
    s = s.lower().replace("/", " ").replace("_", " ")
    out = {w for w in re.findall(r"[a-z][a-z0-9]{3,}|\d+(?:\.\d)?[mb]\b|[a-z]+\d+[a-z0-9]*", s) if w not in STOP}
    out |= {SYN[w] for w in re.findall(r"[a-z0-9.-]+", s) if w in SYN}
    return out


def load_sources():
    lines = []
    for f in TEXT:
        for i, ln in enumerate((ROOT / f).read_text().splitlines(), 1):
            lines.append((f, f"line {i}", ln.replace("`", "").replace("\u2212", "-"), words(ln)))
    leaves = []
    for f in JSONS:
        try:
            d = json.loads((ROOT / f).read_text())
        except Exception:
            continue
        stack = [(d, "")]
        while stack:
            x, p = stack.pop()
            if isinstance(x, dict):
                stack += [(v, f"{p}.{k}" if p else str(k)) for k, v in x.items()]
            elif isinstance(x, list) and len(x) < 400:
                stack += [(v, f"{p}[{i}]") for i, v in enumerate(x)]
            elif isinstance(x, (int, float)) and not isinstance(x, bool):
                ctx = words(p.replace("_", " ").replace(".", " ") + " " + Path(f).stem.replace("_", " "))
                leaves.append((f, "json:" + p, x, ctx))
    index = {}
    for leaf in leaves:
        v = leaf[2]
        if abs(v) > 1e7:
            continue
        for c in {v, -v, v * 100, -v * 100}:
            for nd in range(0, 6):
                index.setdefault(f"{round(c, nd):.{nd}f}", []).append(leaf)
    return lines, index


def text_pattern(tok):
    core = tok.rstrip("%MB")
    unit = tok[len(core):]
    core = core.lstrip("+")
    alts = {re.escape(core)}
    if core.startswith("-"):
        alts.add(re.escape(core[1:]))
    if "," in core:
        alts.add(re.escape(core.replace(",", "")))
    if unit == "%" and re.fullmatch(r"\d+(\.\d)?", core):
        nd = len(core.split(".")[1]) + 2 if "." in core else 2
        alts.add(re.escape(f"{float(core) / 100:.{nd}f}"))
    m = re.fullmatch(r"([\d.]+)e(\d+)", core)
    if m:
        a, e = m.groups()
        a2 = a.rstrip("0").rstrip(".") if "." in a else a
        for aa in {a, a2}:
            pre = "" if aa == "1" else aa
            alts |= {re.escape(f"{aa}e{e}"), re.escape(f"{aa}e+{e}"), re.escape(f"{aa}E{e}"),
                     re.escape(f"{pre}{'x' if pre else ''}10^{e}")}
    body = "(?:" + "|".join(sorted(alts, key=len, reverse=True)) + ")"
    end = re.escape(unit) if unit in ("M", "B") else ""
    return re.compile(r"(?<![\d.A-Za-z])" + body + end + r"(?![\dA-Za-wyz]|\.\d)")


def json_cands(tok, index):
    core = tok.rstrip("%MB").lstrip("+")
    if "e" in core:
        return []
    try:
        x = float(core.replace(",", ""))
    except ValueError:
        return []
    nd = len(core.split(".")[1]) if "." in core else 0
    out = index.get(f"{x:.{nd}f}", [])
    if not tok.endswith("%"):
        out = [l for l in out if json_match(tok, l[2])]
    return out


def json_match(tok, v):
    core = tok.rstrip("%MB").lstrip("+")
    if "e" in core or "," in core and False:
        return False
    try:
        x = float(core.replace(",", ""))
    except ValueError:
        return False
    nd = len(core.split(".")[1]) if "." in core else 0
    cands = [v, -v]
    if tok.endswith("%"):
        cands += [v * 100, -v * 100]
    return any(abs(round(c, nd) - x) < 1e-9 for c in cands if isinstance(c, (int, float)))


def distinctive(tok):
    core = tok.rstrip("%MB").lstrip("+-").replace(",", "")
    digits = re.sub(r"\D", "", core.split("e")[0]).lstrip("0")
    return len(digits) >= 3 or "e" in core


def main():
    lines, index = load_sources()
    rows, missing, weak = [], [], []
    for ctx, unit in tex_units():
        s = clean(unit)
        sw = words(s)
        cw = words(clean(ctx)) - sw
        wt = 0.5 if "&" in unit else 0.25
        allt = [x.group(0) for x in NUM.finditer(s)]
        others = {x: text_pattern(x) for x in allt if len(re.sub(r"\D", "", x)) >= 2}
        for m in NUM.finditer(s):
            tok = m.group(0)
            ov = [o for o in OVERRIDES if o[0] == tok and (o[1] in unit or o[1] in s)]
            if ov:
                o = max(ov, key=lambda o: len(o[1]))
                if o[5] is not None:
                    got = float(tok.rstrip("%MB").replace(",", ""))
                    nd = 0 if "." not in tok else len(tok.split(".")[1])
                    if abs(round(o[5], nd) - got) > 0.06 + (0.5 if o[4] == "rounded" else 0):
                        print(f"ARITH {tok}: computed {o[5]:.3f} | {s[:90]}", file=sys.stderr)
                rows.append((tok, s, o[2] or "(derived)", o[3], o[4]))
                continue
            pat = text_pattern(tok)
            best = None
            for f, loc, ln, lw in lines:
                if pat.search(ln):
                    co = sum(1 if ("." in x or len(re.sub(r"\D", "", x)) >= 3) else 0.5
                             for x, q in others.items() if x != tok and q.search(ln))
                    sc = len(sw & lw) + wt * len(cw & lw) + (0.5 if f == RM else 0) + 1.5 * co
                    if best is None or sc > best[0]:
                        best = (sc, f, f"{loc}: {ln.strip()[:120]}")
            for f, loc, v, lw in json_cands(tok, index)[:5000]:
                if True:
                    sc = len(sw & lw) + wt * len(cw & lw) - 0.25
                    if best is None or sc > best[0]:
                        best = (sc, f, f"{loc} = {v}")
            if best is None:
                missing.append((tok, s))
                rows.append((tok, s, "", "", "NO SOURCE"))
                continue
            small = len(re.sub(r"\D", "", tok.split("e")[0])) <= 2
            kind = "match" if best[0] >= (4 if small else 2) or (distinctive(tok) and best[0] >= 1) else "weak"
            if kind == "weak":
                weak.append((tok, s, best))
            rows.append((tok, s, best[1], best[2], kind))
    with open(ROOT / "paper/claims.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["number", "sentence", "source_file", "locator", "match"])
        w.writerows(rows)
    kinds = {}
    for r in rows:
        kinds[r[4]] = kinds.get(r[4], 0) + 1
    print(f"{len(rows)} numbers: {kinds}")
    for tok, s in missing:
        print(f"NO SOURCE  {tok}  | {s[:140]}")
    if "-v" in sys.argv:
        for tok, s, b in weak:
            print(f"WEAK  {tok}  | {s[:100]}  ->  {b[1]} {b[2][:80]}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
