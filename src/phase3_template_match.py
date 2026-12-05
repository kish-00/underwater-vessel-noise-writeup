"""Track B step B3a: template-premise diagnostic.

Question: is the excess left in a test window by the controlled addition
*shaped* like a declared VTUAD passage reference, in a way that excess left by
natural vessel activity in the released-SA archive is not?

Method (per window, no cross-window quantity enters a prediction):

  1. Local smooth baseline `B` and burst run as in `phase3_baseline` (support
     detection uses only the window plus SA-calibrated thresholds).
  2. Excess profile `P = sum_{m in run} max(L-B, 0)` over the 25 bands
     (linear units), normalised to unit norm.
  3. Bank: every minute-resolution row of `Data/vtuad_bank_minute.parquet`
     converted to linear units and normalised to unit norm; also the whole
     bank shuffled by band as a *shape-null* control.
  4. Record, per window, the best cosine similarity against the bank and
     against the shape-null, plus the identity of the best row.

Outputs the distributions for the 1,500 test windows and for released-SA
windows. If the test distribution is not clearly separated from the SA
distribution, the template route cannot identify the addition and the plan's
checkpoint applies.

This script is a *diagnostic*: it writes no prediction and changes no gate.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_baseline import (local_linear_baseline, median_baseline,  # noqa: E402
                             minute_excess_ratio, support_run)
from sim_faithful_v3 import (HOLDOUT_SITES, draw_mask,             # noqa: E402
                             sample_background_windows)
from uvn_common import (band_columns_for, load_sa_archive,        # noqa: E402
                        load_test)

BAND_COLS = None    # resolved from the bank's own column order


def bank_profiles(path: str = "Data/vtuad_bank_minute.parquet"):
    b = pd.read_parquet(path)
    cols = band_columns_for(b.columns)          # canonical band order
    db = b[cols].to_numpy(dtype=np.float64)
    lin = 10.0 ** (db / 10.0)
    # L2-normalised rows; the bank is uncalibrated digital units while the SA
    # export is its own convention, so only the band *shape* can be compared.
    nrm = np.linalg.norm(lin, axis=1, keepdims=True)
    profile = lin / np.maximum(nrm, 1e-300)
    meta = b[["class", "clip", "minute_idx"]].copy()
    return profile, meta


def shape_null_control(profile: np.ndarray, seed: int = 20261201) -> np.ndarray:
    """Same rows, bands permuted: destroys band shape, keeps energy norms."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(25)
    return profile[:, perm]


def window_excess_profile(W: np.ndarray, obs: np.ndarray, tau: float,
                          tau_lo_frac: float = 1.0 / 3.0) -> dict:
    """Excess profile of one window (25-dim, unit norm) plus match info."""
    out = {"profile": np.zeros(25), "run_len": 0, "r_max": 0.0}
    if obs.sum() < 4:
        return out
    L = np.where(obs[:, None], 10.0 ** (W / 10.0), 0.0)
    B0 = np.where(np.isfinite(median_baseline(L, obs)), median_baseline(L, obs), 1e-300)
    r0 = minute_excess_ratio(L, B0)
    run, _ = support_run(r0, obs, tau, tau_lo_frac * tau)
    if not run.any():
        return out
    B = local_linear_baseline(L, obs, run)      # (15,25) per-minute baseline
    exc = np.where(run[:, None], np.maximum(L - B, 0.0), 0.0)
    P = exc.sum(axis=0)                          # (25,) band profile of the excess
    n = np.linalg.norm(P)
    out.update({"profile": P / max(n, 1e-300), "run_len": int(run.sum()),
                "r_max": float(r0[run].max())})
    return out


def match_all(W: np.ndarray, obs: np.ndarray, tau: float,
              bank: np.ndarray, null: np.ndarray) -> dict:
    n = len(W)
    best = np.zeros(n)
    best_null = np.zeros(n)
    idx = np.zeros(n, dtype=int)
    run_len = np.zeros(n, dtype=int)
    for i in range(n):
        d = window_excess_profile(W[i], obs[i], tau)
        run_len[i] = d["run_len"]
        if d["run_len"] == 0:
            idx[i] = -1
            continue
        s = bank @ d["profile"]
        j = int(np.argmax(s))
        idx[i] = j
        best[i] = float(s[j])
        best_null[i] = float((null @ d["profile"]).max())
    return {"best": best, "best_null": best_null, "idx": idx, "run_len": run_len}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, required=True,
                    help="detection threshold from phase3_build.py calibration.json")
    ap.add_argument("--sa-n", type=int, default=2000)
    ap.add_argument("--out", default="Data/phase1/phase3_template")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tau = float(args.tau)
    bank, meta = bank_profiles()
    null = shape_null_control(bank)
    print(f"bank rows {len(bank)} ({meta['clip'].nunique()} clips); "
          f"classes {meta['class'].value_counts().to_dict()}", flush=True)

    df, A, cell_mask = load_test()
    Ot = np.isfinite(A).all(axis=2)
    res_t = match_all(A.astype(np.float64), Ot, tau, bank, null)

    sa = load_sa_archive()
    W, _ = sample_background_windows(sa, args.sa_n, np.random.default_rng(args.seed),
                                     stations=sorted(HOLDOUT_SITES))
    Oh = np.ones((len(W), 15), dtype=bool)
    for i in range(len(W)):
        m = draw_mask(np.random.default_rng(args.seed + 1000 + i), "prior")
        Oh[i] = m if m.any() else np.ones(15, dtype=bool)
    res_s = match_all(W, Oh, tau, bank, null)

    def stats(v, m):
        v = v[m]
        return {"n": int(len(v)), "mean": float(v.mean()) if len(v) else None,
                "p10": float(np.quantile(v, .1)) if len(v) else None,
                "p50": float(np.median(v)) if len(v) else None,
                "p90": float(np.quantile(v, .9)) if len(v) else None}
    flagged_t = res_t["run_len"] > 0
    flagged_s = res_s["run_len"] > 0
    report = {
        "tau": tau,
        "test": {"flagged": int(flagged_t.sum()),
                 "best": stats(res_t["best"], flagged_t),
                 "null_best": stats(res_t["best_null"], flagged_t)},
        "sa_holdout": {"flagged": int(flagged_s.sum()),
                       "best": stats(res_s["best"], flagged_s),
                       "null_best": stats(res_s["best_null"], flagged_s)},
    }
    (out / "match_report.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(out / "match_test.npz", best=res_t["best"],
                        best_null=res_t["best_null"], idx=res_t["idx"],
                        run_len=res_t["run_len"])
    np.savez_compressed(out / "match_sa.npz", best=res_s["best"],
                        best_null=res_s["best_null"], idx=res_s["idx"],
                        run_len=res_s["run_len"])
    print(json.dumps(report, indent=2), flush=True)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
