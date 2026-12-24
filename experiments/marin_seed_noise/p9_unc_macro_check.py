"""Post hoc: Part 9.2 with Uncheatable as the unweighted mean of its 7 corpora.

Runs p9_swarm.main unchanged; only bpb__uncheatable is replaced in each row.
Usage: uv run python p9_unc_macro_check.py results/p9_units.json
"""
import json
import tempfile
from pathlib import Path

import numpy as np

import p9_swarm as P

HERE = Path(__file__).resolve().parent
_mariner = P.mariner


def mariner(sw):
    rows = _mariner(sw)
    for r in rows.values():
        try:
            r["bpb__uncheatable"] = repr(float(np.mean([float(r[f"bpb__{c}"]) for c in P.UNC])))
        except ValueError:
            pass
    return rows


def main():
    P.mariner = mariner
    tmp = Path(tempfile.mkdtemp())
    (tmp / "results").mkdir()
    P.HERE = tmp
    P.main()
    res = json.loads((tmp / "results" / "p9_swarm.json").read_text())
    out = {"note": "post hoc; Uncheatable = unweighted mean of the 7 corpora, all else as p9_swarm.py",
           **{k: res[k] for k in ("A_decision", "B_matched_prefix", "C_deletions")}}
    (HERE / "results" / "p9_unc_macro_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
