# Post hoc (Part 24 review): recheck of 24.10 for all 11 pods. Args: folder with the pod outputs from dbuddha/marin-p9-work.
# Re-check 24.10 for all 11 pods and compare the duplicate outputs.
import gzip, hashlib, json, sys
from pathlib import Path
SN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SN))
from p9_extract import extract
from p9_fidelity import compare
DL = Path(sys.argv[1]) / "outputs"
LOC = SN.parents[1] / "local/p24/sentinel/outputs"
sizes = dict(json.load(open(Path(sys.argv[1]).parent / "p24_hf_files.json")))
ref = LOC / "main_llama_off4/llama_160m_1p2b/proportional_repeat_00.json.gz"
print("reference", ref.stat().st_size, "bytes; Part 9 units entry equal to extract(ref):",
      json.loads((SN / "results/p9_units.json").read_text())["llama_160m_1p2b/proportional_repeat_00"]["units"] == extract(ref)["units"])
out = []
for j in range(11):
    rel = f"p24_l160_{j}/llama_160m_1p2b/proportional_repeat_00_sent{j}.json.gz"
    f = DL / rel if (DL / rel).exists() else LOC / rel
    assert f.stat().st_size == sizes[f"outputs/{rel}"], (j, f.stat().st_size)
    hb = json.loads((DL / f"p24_l160_{j}/heartbeat_0.json").read_text())
    r = compare(ref, f)
    g = r["gate"]
    e = extract(f)
    n = sum(u[3] for u in e["units"].values())
    sec = hb["durations"][0]
    ok = n == 68830 and g["G0_all_matched"] and g["G1_token_counts_identical"] and g["G2_instance_agreement"] >= 0.995 and sec <= 1750
    row = {"pod": j, "src": "download" if (DL / rel).exists() else "local cache (size matches HF)", "instances": n, "scorer": e["scorer"],
           "G0": g["G0_all_matched"], "G1": g["G1_token_counts_identical"], "G2": g["G2_instance_agreement"],
           "disagree_instances": round((1 - g["G2_instance_agreement"]) * sum(v["n"] for v in r["tasks"].values() if v["metric"] != "bits_per_byte")),
           "macro_diff_points": g["G3_macro_diff_points"], "sum_logits_abs_max": r["sum_logits"]["abs_max"], "sec": sec, "pass": bool(ok)}
    out.append(row)
    print(json.dumps(row), flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("all pass:", all(r["pass"] for r in out))
