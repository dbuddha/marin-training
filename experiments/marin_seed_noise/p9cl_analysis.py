# Part 9C-L (prereg/p9cl.md): Part 9 analysis C on the Llama deletions.
# Usage: python p9cl_analysis.py [dir with the pods' *.json.gz outputs]
import contextlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p9_extract  # noqa: E402
import p9_swarm  # noqa: E402

LLAMA = ["llama_160m_1p2b", "llama_200m_6b"]
NEW = HERE / "results/p9cl_units.json"
OUT = HERE / "results/p9cl_analysis.json"
SKIP = ("_l100.json.gz", "_refB.json.gz", "_fix.json.gz")


def extract_new(src):
    # Two pods can score one item: keep a complete copy, then the lowest pod.
    cands = {}
    for f in sorted(src.rglob("*.json.gz"), key=lambda p: (int(p.parts[-3].rsplit("_", 1)[-1]), str(p))):
        if "/logs/" in str(f) or f.name.endswith(SKIP) or "_sent" in f.name:
            continue
        key = f"{f.parent.name}/{f.name.removesuffix('.json.gz').removesuffix('_ref')}"
        if key.split("/")[0] in LLAMA:
            cands.setdefault(key, []).append((f, p9_extract.extract(f)))
    res, dups = {}, []
    for key, cs in cands.items():
        full = [c for c in cs if sum(u[3] for u in c[1]["units"].values()) == 68830]
        keep = (full or cs)[0]
        res[key] = keep[1]
        dups += [str(c[0].relative_to(src)) for c in cs if c is not keep]
    return dict(sorted(res.items())), sorted(dups)


def run_part9(units):
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "results").mkdir()
        (t / "units.json").write_text(json.dumps(units))
        here, argv = p9_swarm.HERE, sys.argv
        p9_swarm.HERE, sys.argv = t, ["p9_swarm.py", str(t / "units.json")]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                p9_swarm.main()
        finally:
            p9_swarm.HERE, sys.argv = here, argv
        return json.loads((t / "results/p9_swarm.json").read_text())


def label(c, n_dels):
    if n_dels < 30:
        return "descriptive (fewer than 30 completed deletions)"
    if c["n_acc_big"] < 8:
        return "underpowered (fewer than 8 deletions big on accuracy)"
    if c["p"] < 0.05:
        return "accuracy and BPB changes agree" if c["spearman"] > 0 else "accuracy and BPB changes disagree"
    return "no relation detected"


def by_sign(units, res, sw, metric):
    keep = res["kept_units"]
    md = p9_swarm.mariner(sw)
    acc = lambda lab: float(np.mean([units[f"{sw}/{lab}"]["units"][u][0] for u in keep]))
    bpb = lambda lab: -float(md[lab][{"uncheatable": "bpb__uncheatable", "obe_easy_bpb": "bpb__obe_easy"}[metric]])
    base = [r for r in p9_swarm.REPS + ["baseline_proportional"] if f"{sw}/{r}" in units]
    dels = sorted(k.split("/")[1] for k in units if k.startswith(sw + "/deletion_"))
    n = len(base)
    sd = {m: res["E_noise"][sw][m]["seed_sd"] * math.sqrt(1 + 1 / n) for m in (metric, "acc_macro")}
    dx = np.array([bpb(d) - np.mean([bpb(b) for b in base]) for d in dels])
    dy = np.array([acc(d) - np.mean([acc(b) for b in base]) for d in dels])
    bx, by = np.abs(dx) > 2 * sd[metric], np.abs(dy) > 2 * sd["acc_macro"]
    c = res["C_deletions"][sw][metric]
    assert (int(bx.sum()), int(by.sum()), int((bx & by).sum())) == (c["n_metric_big"], c["n_acc_big"], c["n_both_big"])
    return {"acc_big_up": int((by & (dy > 0)).sum()), "acc_big_down": int((by & (dy < 0)).sum()),
            "metric_big_up": int((bx & (dx > 0)).sum()), "metric_big_down": int((bx & (dx < 0)).sum()),
            "per_deletion": {d: {"d_metric": float(a), "d_acc": float(b)} for d, a, b in zip(dels, dx, dy)}}


def baselines(units, res, sw):
    keep = res["kept_units"]
    md = p9_swarm.mariner(sw)
    acc = lambda lab: float(np.mean([units[f"{sw}/{lab}"]["units"][u][0] for u in keep]))
    ref = [r for r in p9_swarm.REPS + ["baseline_proportional"] if f"{sw}/{r}" in units]
    a0 = np.mean([acc(r) for r in ref])
    u0 = np.mean([float(md[r]["bpb__uncheatable"]) for r in ref])
    out = {}
    for lab in ["baseline_stratified", "baseline_unimax", "baseline_olmix_loglinear"]:
        if f"{sw}/{lab}" in units:
            out[lab] = {"d_acc": acc(lab) - a0, "d_uncheatable_bpb": float(md[lab]["bpb__uncheatable"]) - u0}
    return out


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "local/p9cl/outputs"
    dups = None
    if src.exists():
        new, dups = extract_new(src)
        NEW.write_text(json.dumps(new))
    new = json.loads(NEW.read_text())
    old = json.loads((HERE / "results/p9_units.json").read_text())
    assert not set(new) & set(old), "a new key collides with a Part 9 unit"
    full = {k: v for k, v in new.items() if sum(u[3] for u in v["units"].values()) == 68830}
    merged = {**old, **full}
    primary = run_part9(merged)
    alt = run_part9({k: v for k, v in merged.items() if not k.endswith("/baseline_proportional")})
    out = {"prereg": "prereg/p9cl.md", "new_outputs": len(new), "complete_outputs": len(full), "duplicates_dropped": dups,
           "incomplete": sorted(set(new) - set(full)), "kept_units": primary["kept_units"], "sizes": {}}
    for sw in LLAMA:
        c = primary["C_deletions"][sw]
        row = {"n_deletions": c["n"], "n_base": c["n_base"], "n_base_10_sensitivity": alt["C_deletions"][sw]}
        for m in ["uncheatable", "obe_easy_bpb"]:
            if m in c:
                row[m] = {**c[m], "label": label(c[m], c["n"]), **by_sign(merged, primary, sw, m)}
        row["exploratory_baselines"] = baselines(merged, primary, sw)
        row["seed_sd"] = {m: primary["E_noise"][sw][m]["seed_sd"] for m in ["acc_macro", "uncheatable", "obe_easy_bpb"]}
        out["sizes"][sw] = row
    OUT.write_text(json.dumps(out, indent=1))
    for sw, r in out["sizes"].items():
        print(sw, "deletions", r["n_deletions"], "n_base", r["n_base"])
        for m in ["uncheatable", "obe_easy_bpb"]:
            if m in r:
                x = r[m]
                print(f"  {m}: rho {x['spearman']:+.3f} (p {x['p']:.3f}), big acc {x['n_acc_big']} "
                      f"(up {x['acc_big_up']}, down {x['acc_big_down']}), big {m} {x['n_metric_big']}, both {x['n_both_big']}, "
                      f"same sign {x['sign_agree_big']}: {x['label']}")


if __name__ == "__main__":
    main()
