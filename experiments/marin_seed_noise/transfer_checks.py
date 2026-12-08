import gzip
import json
import math
from itertools import combinations

import numpy as np

from noise import DATA
from p9_extract import unit
from p9_swarm import HERE, ORDER, REPS, SWARMS, UNC as CORPORA, agree, agree_b, mariner
from swarm_select import LARGE, OBE, SMALL, TASKS, accuracy, snr, swarm

sd, _, sr = swarm(SMALL)
ld = swarm(LARGE)[0]
labels = sorted(sd)
FAMILY = {t["task_id"]: t["family"] for t in TASKS}
S = np.array([[float(sd[r][f"bpb__{t}"]) for t in OBE] for r in labels])
L = np.array([[float(ld[r][f"bpb__{t}"]) for t in OBE] for r in labels])
SNR = np.array([snr(sd, sr, f"bpb__{t}") for t in OBE])
plain = [i for i, t in enumerate(OBE) if not t.startswith("mt_mbpp_")]
clean = [i for i in plain if not OBE[i].startswith("basic_skills_")]
every = np.arange(len(labels))


def halves(cols, rng):
    p = rng.permutation(cols)
    return p[:len(p) // 2], p[len(p) // 2:]


def q1_task_halves(cols):
    rng = np.random.default_rng(221)
    rows = []
    for _ in range(400):
        a, b = halves(cols, rng)
        t = L[:, b].mean(1)
        rows.append((accuracy(t, S[:, a].mean(1), every), accuracy(t, S[:, a[np.argmax(SNR[a])]], every)))
    rows = np.array(rows)
    gap = rows[:, 0] - rows[:, 1]
    return {"tasks": len(cols), "average": float(rows[:, 0].mean()), "highest_snr_task": float(rows[:, 1].mean()),
            "gap": float(gap.mean()), "gap_split_range95": [float(x) for x in np.quantile(gap, [0.025, 0.975])]}


def q5_disjoint_tasks():
    U = json.loads((HERE / "results" / "p9_units.json").read_text())
    keep = json.loads((HERE / "results" / "p9_swarm.json").read_text())["kept_units"]
    U = {k: v for k, v in U.items() if sum(u[3] for u in v["units"].values()) == 68830 and not k.endswith("_dual")}
    pre = []
    for r in ORDER:
        if f"llama_160m_1p2b/{r}" not in U or f"llama_200m_6b/{r}" not in U:
            break
        pre.append(r)
    small, large = (np.array([[U[f"{sw}/{r}"]["units"][u][0] for u in keep] for r in pre])
                    for sw in ["llama_160m_1p2b", "llama_200m_6b"])
    md = mariner("llama_160m_1p2b")
    ppl = {c: -np.array([float(md[r][f"bpb__{c}"]) for r in pre]) for c in ["uncheatable"] + CORPORA}
    rng = np.random.default_rng(221)
    splits = [halves(np.arange(len(keep)), rng) for _ in range(400)]
    acc = np.array([agree(small[:, a].mean(1), large[:, b].mean(1)) for a, b in splits])
    per = {c: float(np.mean([agree(v, large[:, b].mean(1)) for a, b in splits])) for c, v in ppl.items()}
    boot = []
    for _ in range(500):
        i = rng.choice(len(pre), len(pre))
        boot.append(np.mean([agree_b(small[i][:, a].mean(1), large[i][:, b].mean(1), i)
                             - agree_b(ppl["uncheatable"][i], large[i][:, b].mean(1), i) for a, b in splits]))
    return {"mixtures": len(pre), "task_groups": len(keep), "accuracy_other_half": float(acc.mean()), "perplexity": per,
            "accuracy_minus_perplexity": float(acc.mean() - per["uncheatable"]),
            "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])]}


def q2_swarm_accuracy():
    out = {}
    root = DATA / "marin-seed-noise-evals" / "part9_ppl_vs_acc"
    keep = set(json.loads((HERE / "results" / "p9_swarm.json").read_text())["kept_units"])
    for sw in SWARMS:
        runs = []
        for r in REPS:
            with gzip.open(root / sw / f"{r}.json.gz", "rt") as f:
                runs.append({t["task"]: {x[0]: x[3][t["primary_metric"].split(":")[0]]["logprob"] for x in t["instances"]}
                             for t in json.load(f)["tasks"] if ":bpb" not in t["task"] and unit(t["task"]) in keep})
        specs = {}
        for s in runs[0]:
            specs.setdefault(unit(s), []).append(s)
        y = {s: np.array([[x[s][d] for d in sorted(runs[0][s])] for x in runs]) for s in runs[0]}
        mean = np.mean([np.mean([y[s].mean(1) for s in g], axis=0) for g in specs.values()], axis=0)
        counts = {"unpaired": 0, "paired": 0}
        for i, j in combinations(range(10), 2):
            v = {"unpaired": 0.0, "paired": 0.0}
            for g in specs.values():
                for s in g:
                    n = y[s].shape[1]
                    w = (len(g) * len(specs)) ** 2
                    v["unpaired"] += (y[s][i].var(ddof=1) + y[s][j].var(ddof=1)) / n / w
                    v["paired"] += (y[s][i] - y[s][j]).var(ddof=1) / n / w
            for k in counts:
                counts[k] += int(abs(mean[i] - mean[j]) > 1.96 * math.sqrt(v[k]))
        out[sw] = {"pairs": 45, "unpaired_false_calls": counts["unpaired"], "paired_false_calls": counts["paired"],
                   "seed_sd": float(mean.std(ddof=1))}
    return out


def transfer_selected(target):
    inside = [i for i in clean if FAMILY[OBE[i]] == target]
    cand = [i for i in clean if FAMILY[OBE[i]] != target]
    t = L[:, inside].mean(1)
    z = (S - S.mean(0)) / S.std(0)
    rng = np.random.default_rng(221)
    out = {"candidates": len(cand), "target_tasks": len(inside)}
    for n in [6, 10, 20, 48, 119]:
        rows = {}
        for _ in range(200):
            p = rng.permutation(len(labels))
            train, test = p[:n], p[n:]
            chosen = []
            for _ in range(3):
                chosen.append(max((c for c in cand if c not in chosen),
                                  key=lambda c: accuracy(t[train], S[train][:, chosen + [c]].mean(1), np.arange(n))))
            rules = {"picked_3": S[:, chosen].mean(1), "highest_snr_3": S[:, sorted(cand, key=lambda c: -SNR[c])[:3]].mean(1),
                     "candidate_average": S[:, cand].mean(1), "candidate_z_average": z[:, cand].mean(1),
                     "target_family_at_small_size": S[:, inside].mean(1)}
            for k, v in rules.items():
                rows.setdefault(k, []).append(accuracy(t[test], v[test], np.arange(len(test))))
        base = np.array(rows["candidate_z_average"])
        out[f"large_runs_{n}"] = {k: float(np.mean(v)) for k, v in rows.items()}
        out[f"large_runs_{n}"]["picked_minus_z_average_split_range95"] = [
            float(x) for x in np.quantile(np.array(rows["picked_3"]) - base, [0.025, 0.975])]
    return out


out = {
    "q1_task_halves": {"all": q1_task_halves(np.arange(len(OBE))), "without_mbpp_translations": q1_task_halves(np.array(plain))},
    "q5_disjoint_tasks": q5_disjoint_tasks(),
    "q2_swarm_accuracy": q2_swarm_accuracy(),
    "q1_family_disjoint_picks": {f: transfer_selected(f) for f in ["Question answering", "Math", "Code"]},
}
(HERE / "results" / "transfer_checks.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
