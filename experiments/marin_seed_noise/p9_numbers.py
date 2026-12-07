import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results"
r = json.loads((R / "p9_swarm.json").read_text())
s1 = json.loads((R / "p9_swarm_single_se.json").read_text())
f = json.loads((R / "p9_family.json").read_text())
a = r["A_decision"]
da = a["accuracy"]
n = a["n_mixtures"]
d, lo, hi = a["contrasts"]["uncheatable minus acc_macro"]
db, lob, hib = a["contrasts"]["obe_easy_bpb minus acc_macro"]
ds, los, his = s1["A_decision"]["contrasts"]["uncheatable minus acc_macro"]
if hi < 0:
    verdict = f"With {n} mixtures the interval excludes zero: on this swarm's 160M to 200M/6B decision, deciding by perplexity has lower decision accuracy than deciding by accuracy."
elif lo > 0:
    verdict = f"With {n} mixtures the interval excludes zero: on this swarm's 160M to 200M/6B decision, deciding by perplexity has higher decision accuracy than deciding by accuracy."
else:
    verdict = f"With {n} mixtures the interval includes zero, so this test cannot tell the two rules apart."
llama = (f"On Marin's Llama swarm, deciding at 160M by Uncheatable perplexity orders {da['uncheatable']:.2f} of pairs like the "
         f"200M/6B accuracy average, against {da['acc_macro']:.2f} for the 160M accuracy average "
         f"(difference ${d:+.2f}$, 95\\% interval ${lo:+.2f}$ to ${hi:+.2f}$); task BPB orders {da['obe_easy_bpb']:.2f} "
         f"(${db:+.2f}$, ${lob:+.2f}$ to ${hib:+.2f}$). {verdict} "
         f"With the stricter task filter (single-run SE, {len(s1['kept_units'])} groups) the perplexity difference is ${ds:+.2f}$ "
         f"(${los:+.2f}$ to ${his:+.2f}$).")
bm = r["B_matched_prefix"]
same = (f"On the same {n} mixtures the Uncheatable ranking agrees with the accuracy ranking on "
        f"{bm['llama_200m_6b']['uncheatable']:.2f} of pairs for Llama 200M/6B (official harness) and "
        f"{bm['qwen3_360m_1p6b']['uncheatable']:.2f} for Qwen3 (batched scorer).")
p7 = f["part7"]
c = p7["D_pooled"]["paloma_16"]
crn = p7["CRN_pairs"]["7B50/slot4555 vs 7B50/base"]
part7 = (f"In {p7['n']} of the small models I trained for Q6, which are weak (accuracy average 0.33 against 0.26 at chance), "
         f"lower Paloma-16 loss between seeds went with higher accuracy (pooled within-arm $r={c['r']:.2f}$, interval "
         f"{c['ci95'][0]:.2f} to {c['ci95'][1]:.2f}, {c['df']} degrees of freedom; exploratory). Sharing both seeds reduced the variance "
         f"of the accuracy difference by a factor of {crn['acc']['vrf']:.1f} on {crn['n_pairs']} pairs, against "
         f"{crn['paloma_16']['vrf']:.1f} for Paloma-16 loss.")
out = {"LlamaN": str(n), "LlamaPairs": f"{a['pairs']:,}", "LlamaUnc": f"{da['uncheatable']:.3f}",
       "LlamaObe": f"{da['obe_easy_bpb']:.3f}", "LlamaAcc": f"{da['acc_macro']:.3f}",
       "LlamaSentence": llama, "SameScaleSentence": same, "PartSevenSentence": part7,
       "PnineHours": sys.argv[1], "PnineCost": sys.argv[2]}
tex = HERE.parents[1] / "notes" / "marin" / "final" / "p9_numbers.tex"
tex.write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in out.items()) + "\n")
print(tex.read_text())
