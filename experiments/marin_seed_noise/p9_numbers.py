import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
r = json.loads((HERE / "results" / "p9_swarm.json").read_text())
a = r["A_decision"]
da = a["accuracy"]
d, lo, hi = a["contrasts"]["uncheatable minus acc_macro"]
bm = r["B_matched_prefix"]
n = a["n_mixtures"]
verdict = (f"With {n} mixtures the interval excludes zero, so perplexity also loses on Marin's own scale-up decision."
           if hi < 0 else f"With {n} mixtures the interval includes zero, so this test cannot tell the two rules apart.")
llama = (f"On Marin's swarm, deciding at 160M by Uncheatable perplexity orders {da['uncheatable']:.2f} of pairs like the "
         f"200M/6B accuracy average, against {da['acc_macro']:.2f} for the 160M accuracy average "
         f"(difference ${d:+.2f}$, 95\\% interval ${lo:+.2f}$ to ${hi:+.2f}$). {verdict}")
same = (f"On the same {n} mixtures the Uncheatable ranking agrees with the accuracy ranking on "
        f"{bm['llama_200m_6b']['uncheatable']:.2f} of pairs for Llama 200M/6B and {bm['qwen3_360m_1p6b']['uncheatable']:.2f} for Qwen3.")
out = {"LlamaN": str(n), "LlamaPairs": f"{a['pairs']:,}", "LlamaUnc": f"{da['uncheatable']:.3f}",
       "LlamaObe": f"{da['obe_easy_bpb']:.3f}", "LlamaAcc": f"{da['acc_macro']:.3f}",
       "LlamaSentence": llama, "SameScaleSentence": same, "PnineHours": sys.argv[1], "PnineCost": sys.argv[2]}
tex = HERE.parents[1] / "notes" / "marin" / "final" / "p9_numbers.tex"
keep = [l for l in tex.read_text().splitlines() if l.startswith("\\newcommand{\\PartSevenSentence}")]
tex.write_text("\n".join([f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in out.items()] + keep) + "\n")
print(tex.read_text())
