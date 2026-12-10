import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
R = json.loads((D / "ref_p23.json").read_text())
U = "eval/uncheatable_eval/"
E_RUN = {"E1": ("E", "fit_000_baseline_proportional-90c474"), "E2": ("P", "proportional_noise_3e18_a_3e18-2ed485")}
MATCH, PASS, SET_E, SET_R, WIDEN = 0.0010, 0.0021, 0.003, 0.010, 0.010


def flat(m, p=""):
    o = {}
    for k, v in m.items():
        o.update(flat(v, f"{p}{k}/") if isinstance(v, dict) else {f"{p}{k}": v})
    return o


def gate_e(name, got):
    g, run = E_RUN[name]
    ref = R[g]["runs"][run]["final"]
    d = {k: got[k] - ref[k] for k in ref}
    ok = abs(d[U + "bpb"]) <= MATCH and abs(d[U + "macro_bpb"]) <= MATCH and all(abs(v) <= SET_E for v in d.values())
    return {"gate": name, "reference_run": run, "diff": d, "verdict": "PASS" if ok else "FAIL"}


def gate_r(arm, got, hist):
    g = R[arm]
    d = got[g["key"]] - g["mean"]
    sets = {s: got[f"{U}{s}/bpb"] - g["set_mean"][s] for s in R["sets"]}
    steps = sorted({k for r in g["runs"].values() for k in r["hist"]} - {str(r["final_step"]) for r in g["runs"].values()}, key=int)
    mid = {}
    for k in steps:
        v = [r["hist"][k][g["key"]] for r in g["runs"].values() if k in r["hist"]]
        mid[k] = {"ours": hist.get(k), "lo": min(v) - WIDEN, "hi": max(v) + WIDEN}
    bad = [s for s, x in sets.items() if abs(x) > SET_R] + [k for k, m in mid.items() if m["ours"] is not None and not m["lo"] <= m["ours"] <= m["hi"]]
    band = "MATCH" if abs(d) <= MATCH else "PASS_BIAS_CARRIED" if abs(d) <= PASS else "FAIL"
    return {"gate": f"R-{arm}", "key": g["key"], "ours": got[g["key"]], "ref_mean": g["mean"], "ref_sd": g["sd"], "d": d, "band": band,
            "set_diff": sets, "intermediate": mid, "history_found": bool(hist), "secondary_fail": bad, "verdict": "FAIL" if band == "FAIL" or bad else band}


if __name__ == "__main__":
    name = sys.argv[1]
    res = {k: float(v) for k, v in json.loads(Path(sys.argv[2]).read_text()).items() if k.startswith(U)}
    if name in E_RUN:
        out = gate_e(name, res)
    else:
        hist = {}
        for line in Path(sys.argv[3]).read_text().splitlines():
            i = line.find('{"tracker"')
            x = json.loads(line[i:]) if i >= 0 else {}
            if x.get("event") == "log" and flat(x["metrics"]).get(R[name]["key"]) is not None:
                hist[str(x["step"])] = float(flat(x["metrics"])[R[name]["key"]])
        out = gate_r(name, res, hist)
    print(json.dumps(out, indent=1, sort_keys=True))
