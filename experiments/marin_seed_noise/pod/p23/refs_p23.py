import json
import statistics as st
import urllib.request
from pathlib import Path

D = Path(__file__).resolve().parent
SETS = ["ao3_english", "arxiv_computer_science", "arxiv_physics", "bbc_news", "github_cpp", "github_python", "wikipedia_english"]
KEYS = ["eval/uncheatable_eval/bpb", "eval/uncheatable_eval/macro_bpb"] + [f"eval/uncheatable_eval/{s}/bpb" for s in SETS]
RUNS = {
    "C": ["sdrep_c_d10230000_t0-4650eb", "sdrep_c_d10230000_t1-6b0cf1", "sdrep_c_d10230001_t0-a3110b", "sdrep_c_d10230001_t1-3bee5c",
          "sdrep_c_d10230002_t0-2dc1b5", "sdrep_c_d10230002_t1-0df304", "sdrep_c_d10230003_t0-446566", "sdrep_c_d10230003_t1-2205f1"],
    "P": ["proportional_3e18-ebc4aa", "proportional_noise_3e18_a_3e18-2ed485", "proportional_noise_3e18_b_3e18-b35330",
          "proportional_noise_3e18_c_3e18-56344c", "proportional_noise_3e18_d_3e18-ba8387", "proportional_noise_3e18_e_3e18-9846d1",
          "proportional_noise_3e18_f_3e18-9f807f", "proportional_noise_3e18_g_3e18-820142", "proportional_noise_3e18_h_3e18-15433d",
          "proportional_noise_3e18_i_3e18-9c998d", "proportional_noise_3e18_j_3e18-c56fc1"],
    "E": ["fit_000_baseline_proportional-90c474"],
}
CONFIGS = {"C": "sdrep_c_d10230000_t0-4650eb", "P": "proportional_3e18-ebc4aa", "E": "fit_000_baseline_proportional-90c474"}
Q = ('query($n:String!,$s:JSONString!){project(name:"marin",entityName:"marin-community"){run(name:$n)'
     '{name createdAt config summaryMetrics sampledHistory(specs:[$s])}}}')


def gql(v):
    r = urllib.request.Request("https://api.wandb.ai/graphql", data=json.dumps({"query": Q, "variables": v}).encode(),
                               headers={"Content-Type": "application/json", "User-Agent": "curl/8"})
    return json.load(urllib.request.urlopen(r, timeout=180))["data"]["project"]["run"]


out = {"source": "W&B marin-community/marin, anonymous GraphQL", "sets": SETS}
for g, names in RUNS.items():
    runs = {}
    for n in names:
        d = gql({"n": n, "s": json.dumps({"keys": ["_step"] + KEYS, "samples": 5000})})
        c = {k: v["value"] for k, v in json.loads(d["config"]).items() if k != "_wandb"}
        s = json.loads(d["summaryMetrics"])
        runs[n] = {"created": d["createdAt"], "data_seed": c["data_seed"], "trainer_seed": c["trainer"]["seed"],
                   "bpb_schema_version": s.get("eval/bpb_schema_version", 1), "final_step": s["_step"],
                   "final": {k: s[k] for k in KEYS},
                   "hist": {str(int(r["_step"])): {k: r[k] for k in KEYS} for r in d["sampledHistory"][0] if r.get(KEYS[0]) is not None}}
        if n == CONFIGS.get(g):
            (D / f"cfg_{g}.json").write_text(json.dumps(c, indent=1, sort_keys=True))
    key = "eval/uncheatable_eval/macro_bpb" if g == "C" else "eval/uncheatable_eval/bpb"
    v = [r["final"][key] for r in runs.values()]
    out[g] = {"key": key, "n": len(v), "mean": st.mean(v), "sd": st.stdev(v) if len(v) > 1 else None, "runs": runs,
              "set_mean": {s: st.mean(r["final"][f"eval/uncheatable_eval/{s}/bpb"] for r in runs.values()) for s in SETS}}
(D / "ref_p23.json").write_text(json.dumps(out, indent=1, sort_keys=True))
for g in RUNS:
    print(g, out[g]["key"], out[g]["n"], round(out[g]["mean"], 7), out[g]["sd"])
