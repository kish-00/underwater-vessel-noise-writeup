"""Compare and blend the cached raw estimates on the labelled simulator.

Reads `Data/phase1/trackC/tc_raw_cache.npz` (built by `src/tc_raw_cache.py`)
and reports, for every single estimator and every blend of the Track C
template fit with the SBD v3 excess inversion:

  * the raw share RMSE and the correlation with the truth,
  * the RMSE of the *submitted* number, i.e. after the same shrinkage map the
    shipped files use (`k`, target).

The blended estimator is a per-window affine combination of two per-window
estimates, so it is a fixed per-window transform (R2) and needs no fitting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PRIOR_MEAN = 0.1482


def rmse(pred, truth):
    ok = np.isfinite(pred) & np.isfinite(truth)
    return float(np.sqrt(np.mean((pred[ok] - truth[ok]) ** 2)))


def corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="Data/phase1/trackC/tc_raw_cache.npz")
    ap.add_argument("--out", default="Data/phase1/trackC/tc_combine_eval.json")
    ap.add_argument("--k", type=float, default=0.35)
    ap.add_argument("--target", type=float, default=PRIOR_MEAN)
    args = ap.parse_args()

    d = np.load(args.cache)
    truth = d["truth"]
    is_null = d["is_null"]
    names = [k for k in d.files if k not in ("truth", "is_null")]
    print(f"rows {len(truth)}  nulls {int(is_null.sum())}  k={args.k} "
          f"target={args.target}", flush=True)

    rows = []

    def report(name: str, pred: np.ndarray) -> None:
        shrunk = np.clip(args.target + args.k * (pred - args.target), 0.0, 1.0)
        pos = ~is_null
        r = {
            "name": name,
            "raw_rmse": rmse(pred, truth),
            "raw_positive_rmse": rmse(pred[pos], truth[pos]) if pos.any() else None,
            "raw_null_rmse": rmse(pred[is_null], truth[is_null]) if is_null.any() else None,
            "raw_corr": corr(pred, truth),
            "raw_bias": float(np.mean(pred - truth)),
            "shrunk_rmse": rmse(shrunk, truth),
            "shrunk_corr": corr(shrunk, truth),
            "shrunk_mean": float(shrunk.mean()),
            "shrunk_sd": float(shrunk.std()),
        }
        rows.append(r)
        print(f"{name:26s} raw {r['raw_rmse']:.4f} corr {r['raw_corr']:+.3f} "
              f"bias {r['raw_bias']:+.4f} | shrunk {r['shrunk_rmse']:.4f} "
              f"corr {r['shrunk_corr']:+.3f} mean {r['shrunk_mean']:.4f} "
              f"sd {r['shrunk_sd']:.4f}", flush=True)

    for n in names:
        report(n, d[n])

    # blends of each Track C variant with the SBD v3 excess inversion
    for n in names:
        if n == "v3_excess":
            continue
        for w in (0.25, 0.5, 0.75):
            report(f"{w:g}*{n} + {1-w:g}*v3",
                   w * d[n] + (1.0 - w) * d["v3_excess"])

    best = min(rows, key=lambda r: r["shrunk_rmse"])
    print(f"\nbest by submitted RMSE: {best['name']} ({best['shrunk_rmse']:.4f})")
    best_raw = min(rows, key=lambda r: r["raw_rmse"])
    print(f"best by raw RMSE:       {best_raw['name']} ({best_raw['raw_rmse']:.4f})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "k": args.k, "target": args.target},
                               indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
