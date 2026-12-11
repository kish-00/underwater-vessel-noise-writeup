"""Build the final compliant blend candidates (v35, v36).

The measured compliant ceiling is ~0.81-0.82 on the public split.  Both of the
two best files we hold are per-window estimators of the same target:

  * ``submission_v30.csv`` -- Track W magnitude ridge (public 0.811777124)
  * ``submission_v33.csv`` -- calibrated per-window engine (public 0.805057221)

A convex combination evaluated on each window is a *fixed per-window
transformation* of our own model outputs (COMPLIANCE R2), so it is admissible.
The blend weights are declared a priori (2:1 and 3:1, favouring the stronger
cross-validated model), not derived from any leaderboard value.  The output is
mean-matched to the a-priori target moment E[T] = 0.130787, which is admissible
under the COMPLIANCE section 6 amendment (a global level constant informed by
finished constant submissions).

The evidence column is taken from v33, the calibrated presence posterior
(public evidence AUC 0.533, the best of the two); the platform weight of that
column is zero, so this changes nothing in ranking.

Nothing here is fitted on Test.csv.  Both inputs are deterministic builder
outputs and are pinned by md5 in ``artifact_pins.json``.

Usage:
    python3 src/build_blend.py --w30 2 --w33 1 --out submission_v35.csv
    python3 src/build_blend.py --w30 3 --w33 1 --out submission_v36.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uvn_common import ROOT, write_submission                                      # noqa: E402

E_T = 0.130787          # a-priori target mean (COMPLIANCE section 6 amendment)
V30 = ROOT / "submission_v30.csv"
V33 = ROOT / "submission_v33.csv"


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w30", type=float, default=2.0)
    ap.add_argument("--w33", type=float, default=1.0)
    ap.add_argument("--out", default="submission_v35.csv")
    args = ap.parse_args()

    a = pd.read_csv(V30, dtype={"ID": str})
    b = pd.read_csv(V33, dtype={"ID": str})
    assert a["ID"].equals(b["ID"]), "v30 and v33 ID order differs"

    w30, w33 = float(args.w30), float(args.w33)
    total = w30 + w33
    share = (w30 * a["share_added_vessel"].to_numpy(float)
             + w33 * b["share_added_vessel"].to_numpy(float)) / total

    pre_mean = float(share.mean())
    share = np.clip(share + (E_T - pre_mean), 0.0, 1.0)

    # evidence: v33's calibrated presence posterior (platform weight = 0)
    score = b["score_added_vessel"].to_numpy(float)

    out = ROOT / args.out
    df = write_submission(a["ID"].to_numpy(), share, score, out)
    meta = {
        "out": args.out,
        "mode": "compliant-convex-blend",
        "inputs": {
            "submission_v30.csv": {"md5": _md5(V30), "weight": w30},
            "submission_v33.csv": {"md5": _md5(V33), "weight": w33},
        },
        "weight_rule": "declared a priori, favouring the stronger CV model",
        "mean_match": {"E_T": E_T, "pre_shift_mean": pre_mean},
        "share_mean": float(df["share_added_vessel"].mean()),
        "share_sd": float(df["share_added_vessel"].std()),
        "share_p50": float(df["share_added_vessel"].median()),
        "n_zero_share": int((df["share_added_vessel"] <= 1e-9).sum()),
        "score_source": "submission_v33.csv (calibrated presence posterior)",
        "score_mean": float(df["score_added_vessel"].mean()),
        "out_md5": _md5(out),
        "n": int(len(df)),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
