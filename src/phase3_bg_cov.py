"""Track B: learn the released-SA background's minute-to-minute covariance.

The natural variation of a background minute is *not* white across bands: the
first principal component of the 25-band deviation matrix carries about half the
variance (wind/wave common-mode), and three components carry about four fifths.
Whitening by this matrix turns a per-minute deviation into a Mahalanobis
distance, which is a materially better support statistic than raw excess
(measured per-minute AUC 0.827 -> 0.880 on the labelled simulator).

Calibration set: **fit stations only** (every site except the hold-out stations
used for null calibration), so the hold-out stations stay unseen.

Outputs `Data/phase1/phase3/bg_cov.npz` with `Sigma`, its eigen-decomposition,
the number of minutes used, and the sampling seed.

Usage:
  python3 src/phase3_bg_cov.py [--n 4000] [--out Data/phase1/phase3/bg_cov.npz]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_baseline import local_linear_baseline                    # noqa: E402
from sim_faithful_v3 import (HOLDOUT_SITES, draw_mask,               # noqa: E402
                             sample_background_windows)
from uvn_common import load_sa_archive                               # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--out", default="Data/phase1/phase3/bg_cov.npz")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    t0 = time.time()
    sites = sorted(set(s for s in load_sa_archive()["site"]))
    sa = load_sa_archive()
    fit_sites = [s for s in sites if s not in set(HOLDOUT_SITES)]
    W, meta = sample_background_windows(sa, args.n,
                                        np.random.default_rng(args.seed),
                                        stations=fit_sites)
    S = np.zeros((25, 25))
    n_min = 0
    for i in range(len(W)):
        m = draw_mask(np.random.default_rng(args.seed + 1000 + i), "prior")
        if not m.any():
            m = np.ones(15, dtype=bool)
        L = 10.0 ** (W[i] / 10.0)
        B = local_linear_baseline(L, m, np.zeros(15, dtype=bool))
        D = np.where(m[:, None], 10.0 * np.log10(np.maximum(L, 1e-300) /
                                                np.maximum(B, 1e-300)), np.nan)
        Dc = np.nan_to_num(D)
        S += Dc.T @ Dc
        n_min += int(m.sum())
    Sigma = S / max(n_min, 1)
    ev, V = np.linalg.eigh(Sigma)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, Sigma=Sigma, ev=ev[::-1], V=V[:, ::-1],
                        n_minutes=int(n_min), seed=args.seed,
                        fit_sites=np.array(fit_sites))
    report = {
        "n_windows": int(len(W)), "n_minutes": int(n_min), "seed": args.seed,
        "trace": float(np.trace(Sigma)),
        "top_eigenvalues": ev[::-1][:10].round(4).tolist(),
        "variance_fraction_pc1_3": float(ev[::-1][:3].sum() / ev.sum()),
        "variance_fraction_pc1_5": float(ev[::-1][:5].sum() / ev.sum()),
        "diag_db2_median": float(np.median(np.diag(Sigma))),
        "holdout_sites_excluded": sorted(HOLDOUT_SITES),
    }
    (out.parent / "bg_cov_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
