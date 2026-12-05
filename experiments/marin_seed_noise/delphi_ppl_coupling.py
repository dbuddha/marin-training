import gzip
import json

import numpy as np
from scipy.stats import spearmanr

from select_evals import DATA, HERE

EV = DATA / "marin-seed-noise-evals" / "part5_delphi_11rung"
W = json.loads((HERE / "results" / "delphi_wandb.json").read_text())["rungs"]
METRICS = [("arc_easy", "acc,none"), ("arc_easy", "choice_logprob,none"), ("hellaswag", "acc,none"), ("hellaswag", "acc_norm,none"),
           ("hellaswag", "choice_logprob,none"), ("mmlu_sl_verb", "acc,none"), ("mmlu_sl_verb", "choice_logprob,none")]


def load(rung, seed):
    pre = "blind" if rung in ("1e21", "1e22") else "p1"
    return json.load(gzip.open(EV / f"{pre}-{rung}-{seed}.json.gz", "rt"))["results"]


def main():
    rng = np.random.default_rng(221)
    rungs = list(W)
    out = {"rungs": rungs, "pair": "seed42 minus seed62746", "loss": {}, "metrics": {}}
    for loss in ["paloma_16", "paloma_14", "uncheatable"]:
        out["loss"][loss] = [W[r][loss]["values"][1] - W[r][loss]["values"][2] for r in rungs]
        for task, m in METRICS:
            ok = [r for r in rungs if task in load(r, "seed42") and task in load(r, "seed62746")]
            dl = np.array([W[r][loss]["values"][1] - W[r][loss]["values"][2] for r in ok])
            da = np.array([load(r, "seed42")[task][m] - load(r, "seed62746")[task][m] for r in ok])
            rho = spearmanr(-dl, da).statistic
            perm = np.array([spearmanr(-dl, rng.permutation(da)).statistic for _ in range(20000)])
            agree = int(np.sum(np.sign(-dl) == np.sign(da)))
            out["metrics"][f"{loss} vs {task}/{m}"] = {"spearman_lower_loss_vs_higher_metric": float(rho),
                                                      "perm_p_two_sided": float(np.mean(np.abs(perm) >= abs(rho))),
                                                      "sign_agree": agree, "n": len(ok), "rungs": ok, "d_metric": da.tolist()}
            print(f"{loss:12s} {task}/{m:22s} rho {rho:+.3f} p {np.mean(np.abs(perm) >= abs(rho)):.3f} sign agree {agree}/{len(ok)}")
    (HERE / "results" / "delphi_ppl_coupling.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
