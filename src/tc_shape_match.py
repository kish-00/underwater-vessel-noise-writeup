"""Diagnostic: are the test windows' backgrounds (a transformed copy of) the
released South-African archive rows?

The archive cannot be matched to the test *exactly* (E2 measured 0/25 band
matches on all 21,766 observed test minutes).  Two explanations are possible:

  (a) the backgrounds come from audio that was not released, or
  (b) the backgrounds are released archive rows with a per-band *channel*
      applied - the archive's `TOL_*` values are band levels in the
      source-export convention, so a relative per-band gain would leave the
      spectral *shape* recognisable while destroying the exact values.

This searches the archive for the best *shape* match (per-band mean removed),
using a PCA projection plus a KD-tree.  A control (the labelled simulator's
pure-background rows, which are literal archive windows) must recover the
source row at ~0 dB.  Because this removes only the per-row mean, it is not
invariant to a 25-band per-band channel; the search therefore excludes literal
full-band archive matches, not channelled archive provenance.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from uvn_common import band_columns_for  # noqa: E402

SA_DIR = Path("Data/sa_cache/acoustics")
N_BANDS = 25
N_MINUTES = 15


def load_archive_bands() -> np.ndarray:
    """(n, 25) float32 archive band levels for the challenge's 25 bands."""
    out = []
    for f in sorted(SA_DIR.glob("*.parquet")):
        df = pd.read_parquet(f)
        cols = band_columns_for(df.columns)
        a = df[cols].to_numpy(dtype=np.float32)
        out.append(a)
        print(f"  {f.name}: {a.shape}", flush=True)
    return np.concatenate(out)


def shape(v: np.ndarray) -> np.ndarray:
    """Remove the per-row mean so only the spectral shape remains."""
    v = np.asarray(v, dtype=np.float64)
    return v - v.mean(axis=-1, keepdims=True)


def main() -> None:
    import argparse

    from sklearn.neighbors import KDTree

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Data/phase1/trackC/e2c_shape_match.json")
    args = ap.parse_args()
    t0 = time.time()
    print("loading archive bands...", flush=True)
    A = load_archive_bands()
    finite_a = np.isfinite(A).all(axis=1)
    print(f"archive: {A.shape} in {time.time()-t0:.0f}s; "
          f"finite rows {int(finite_a.sum())}", flush=True)
    A = A[finite_a]

    # PCA basis on a random sample
    rng = np.random.default_rng(0)
    samp = A[rng.choice(len(A), size=min(200_000, len(A)), replace=False)].astype(np.float64)
    S = shape(samp)
    mu = S.mean(axis=0)
    _U, sv, Vt = np.linalg.svd(S - mu, full_matrices=False)
    K = 8
    basis = Vt[:K].T
    print(f"PCA: explained {float((sv[:K]**2).sum()/(sv**2).sum()):.4f} with {K} comps",
          flush=True)

    proj = (shape(A.astype(np.float64)) - mu) @ basis
    print(f"projected {proj.shape} in {time.time()-t0:.0f}s", flush=True)
    tree = KDTree(proj.astype(np.float32))
    print(f"tree built in {time.time()-t0:.0f}s", flush=True)

    def search(V: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
        """Best shape residual (dB RMS over 25 bands) and archive row index."""
        P = (shape(V) - mu) @ basis
        _d, idx = tree.query(P.astype(np.float32), k=k)
        idx = np.atleast_2d(idx)
        best_res = np.full(len(V), np.inf)
        best_idx = np.zeros(len(V), dtype=np.int64)
        for j in range(k):
            cand = A[idx[:, j]].astype(np.float64)
            res = np.sqrt(np.mean((shape(cand) - shape(V)) ** 2, axis=1))
            upd = res < best_res
            best_res[upd] = res[upd]
            best_idx[upd] = idx[upd, j]
        return best_res, best_idx

    # --- the test windows ---------------------------------------------------
    from uvn_common import load_test

    _df, tmat, obs = load_test()
    Ot = obs.all(axis=2)
    A_test = tmat.astype(float)
    V, rows = [], []
    for i in range(len(A_test)):
        for m in range(N_MINUTES):
            if Ot[i, m] and np.isfinite(A_test[i, m]).all():
                V.append(A_test[i, m])
                rows.append((i, m))
    V = np.asarray(V)
    print(f"test minutes: {len(V)}", flush=True)
    res, idx = search(V)
    q = np.quantile(res, [0, .01, .05, .1, .25, .5, .75, .9, .99, 1])
    print("TEST shape-match residual (dB RMS over 25 bands):")
    print("  quantiles 0/1/5/10/25/50/75/90/99/100:",
          np.round(q, 3).tolist())
    print(f"  best {res.min():.3f}  n<0.5 dB: {(res < 0.5).sum()}  "
          f"n<1 dB: {(res < 1).sum()}  n<2 dB: {(res < 2).sum()}  "
          f"n<3 dB: {(res < 3).sum()}", flush=True)

    # per-window: the best residual over the window's minutes
    best_per_window = np.full(len(A_test), np.inf)
    for (i, _m), r in zip(rows, res, strict=True):
        best_per_window[i] = min(best_per_window[i], r)
    print(f"  windows whose best minute matches <1 dB: {(best_per_window < 1).sum()} "
          f"/ {len(A_test)}")

    # --- control: the simulator's pure-background rows -----------------------
    from tc_eval import load_sim

    sim = load_sim("Data/phase1/sim_v3")
    is_null = np.array([m.get("stratum") == "null" for m in sim["meta"]])
    Vs = sim["X"][is_null].reshape(-1, N_BANDS).astype(np.float64)
    Vs = Vs[np.isfinite(Vs).all(axis=1)]
    res_s, idx_s = search(Vs)
    print("CONTROL (simulator null minutes, literal archive windows):")
    print("  quantiles 0/1/5/10/25/50:", np.round(np.quantile(res_s, [0, .01, .05, .1, .25, .5]), 3).tolist())
    print(f"  best {res_s.min():.3f}  n<0.5 dB: {(res_s < 0.5).sum()} / {len(Vs)}")

    # --- control 2: archive row + random 3 dB channel ------------------------
    pick = rng.choice(len(A), size=5000, replace=False)
    base = A[pick].astype(np.float64)
    ch = rng.normal(0, 3.0, size=(len(base), N_BANDS))
    ch -= ch.mean(axis=1, keepdims=True)
    res_c, _ = search(base + ch)
    print("CONTROL 2 (archive row + random 3 dB channel):")
    print("  quantiles 0/1/5/10/25/50:", np.round(np.quantile(res_c, [0, .01, .05, .1, .25, .5]), 3).tolist())

    # --- control 3: how far apart are *unrelated* archive rows in shape space?
    # The nearest OTHER archive row for a random sample of rows: this is the
    # distance the test minutes would have to beat if their backgrounds were
    # archive rows under an unknown channel-free transform.
    P_self = (shape(A[pick].astype(np.float64)) - mu) @ basis
    _d2, idx2 = tree.query(P_self.astype(np.float32), k=2)
    other = idx2[:, 1]
    res_n = np.sqrt(np.mean((shape(A[other].astype(np.float64))
                             - shape(A[pick].astype(np.float64))) ** 2, axis=1))
    print("CONTROL 3 (random archive row -> nearest OTHER archive row):")
    print("  quantiles 0/1/5/10/25/50/75/90:",
          np.round(np.quantile(res_n, [0, .01, .05, .1, .25, .5, .75, .9]), 3).tolist())
    print(f"  median {np.median(res_n):.3f} dB")

    # --- index adjacency: if a window's background were 15 consecutive minutes
    # of one recording, its minutes' best-matching archive rows would be
    # consecutive too.  Measured over all adjacent observed-minute pairs.
    pos_by_window = {}
    for (i, m), j in zip(rows, idx, strict=True):
        pos_by_window.setdefault(i, {})[m] = int(j)
    gaps, consec = [], 0
    for md in pos_by_window.values():
        for m in range(N_MINUTES - 1):
            if m in md and (m + 1) in md:
                g = abs(md[m + 1] - md[m])
                gaps.append(g)
                consec += int(g == 1)
    gaps = np.asarray(gaps)

    report = {
        "method": "PCA(8) shape space (per-band mean removed) + KD-tree over "
                  "all archive rows; best residual = dB RMS over the 25 bands",
        "n_test_minutes": int(len(V)),
        "pca_explained_fraction": float((sv[:K] ** 2).sum() / (sv ** 2).sum()),
        "test_residual_db": {
            "quantiles_0_01_05_10_25_50_75_90_99_100":
                np.round(q, 3).tolist(),
            "best": float(res.min()),
            "n_below_0p5dB": int((res < 0.5).sum()),
            "n_below_1dB": int((res < 1).sum()),
            "n_below_2dB": int((res < 2).sum()),
            "n_below_3dB": int((res < 3).sum()),
            "windows_with_a_minute_below_1dB":
                int((best_per_window < 1).sum()),
            "n_windows": int(len(A_test)),
        },
        "control_simulator_null_minutes": {
            "note": "literal archive windows - the method must score ~0",
            "quantiles_0_01_05_10_25_50":
                np.round(np.quantile(res_s, [0, .01, .05, .1, .25, .5]), 3).tolist(),
            "best": float(res_s.min()),
            "n_below_0p5dB": int((res_s < 0.5).sum()),
            "n": int(len(Vs)),
        },
        "control_archive_plus_3dB_channel": {
            "note": "a 3 dB per-band channel destroys the shape match",
            "quantiles_0_01_05_10_25_50":
                np.round(np.quantile(res_c, [0, .01, .05, .1, .25, .5]), 3).tolist(),
        },
        "control_unrelated_archive_rows_db": {
            "note": "random archive row -> nearest OTHER archive row: the "
                    "distance between unrelated archive minutes",
            "median": float(np.median(res_n)),
            "quantiles_0_01_05_10_25_50_75_90":
                np.round(np.quantile(res_n, [0, .01, .05, .1, .25, .5, .75, .9]), 3).tolist(),
            "n": int(len(res_n)),
        },
        "index_adjacency": {
            "note": "if backgrounds were consecutive archive segments, adjacent "
                    "test minutes would map to consecutive archive rows",
            "n_adjacent_pairs": int(len(gaps)),
            "consecutive_fraction": float(consec / max(len(gaps), 1)),
            "median_gap": (float(np.median(gaps)) if len(gaps) else None),
        },
        "verdict": ("no observed test minute is a literal full-band archive match; "
                    "the shape search is not channel-invariant, so channelled "
                    "archive provenance is not excluded"),
        "seconds": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}")
    print(f"({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
