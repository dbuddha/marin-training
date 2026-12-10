# Post hoc (Part 24 review): unit scores of the duplicate copies. Args: folder with the pod outputs from dbuddha/marin-p9-work, output json.
import json, sys
from pathlib import Path
import numpy as np
SN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SN))
from p9_extract import extract
from p9_fidelity import compare
DL = Path(sys.argv[1]) / "outputs"
NEW = json.loads((SN / "results/p24_units.json").read_text())
KEEP = json.loads((SN / "results/p9_swarm.json").read_text())["kept_units"]
alt = {}
for run, pods in (("run_00187", [2, 8]), ("run_00231", [2, 4, 9])):
    used = NEW[f"llama_160m_1p2b/{run}"]["source"]
    print(run, "used in p24_units.json:", used)
    ex = {j: extract(DL / f"p24_l160_{j}/llama_160m_1p2b/{run}.json.gz") for j in pods}
    for j in pods:
        e = ex[j]
        same_as_used = e["units"] == NEW[f"llama_160m_1p2b/{run}"]["units"]
        print(f"  pod {j}: instances {sum(u[3] for u in e['units'].values())}, scorer {e['scorer']}, units equal to p24_units entry: {same_as_used}, "
              f"macro20 {np.mean([e['units'][u][0] for u in KEEP]):.6f}")
    for j in pods[1:]:
        r = compare(DL / f"p24_l160_{pods[0]}/llama_160m_1p2b/{run}.json.gz", DL / f"p24_l160_{j}/llama_160m_1p2b/{run}.json.gz")
        g = r["gate"]
        nacc = sum(v["n"] for v in r["tasks"].values() if v["metric"] != "bits_per_byte")
        d = max(abs(ex[pods[0]]["units"][u][0] - ex[j]["units"][u][0]) for u in ex[j]["units"])
        print(f"  pod {pods[0]} vs pod {j}: matched {g['G0_all_matched']}, tokens identical {g['G1_token_counts_identical']}, "
              f"agreement {g['G2_instance_agreement']:.7f} ({round((1 - g['G2_instance_agreement']) * nacc)} of {nacc} differ), "
              f"macro diff {g['G3_macro_diff_points']:+.5f} points, max unit accuracy diff {d:.6f}, sum_logits abs max {r['sum_logits']['abs_max']:.3f}")
        alt[(run, j)] = ex[j]
json.dump({f"{k[0]}|{k[1]}": v for k, v in alt.items()}, open(sys.argv[2], "w"))
