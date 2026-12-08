"""Evaluate the Track C raw estimator against the SBD v3 family.

Both are measured on the labelled simulator with the *same* shrinkage map that
the shipped files use (`k`, target), because the submitted number is the
shrunk one:

    share = clip(target + k * (raw - target), 0, 1)

The reported correlation is the quantity that drives the public score under
`1 - RMSE`: with a weak per-window correlation the score depends on the
prediction's mean and spread, and on how much per-window signal survives.

Everything is measured on `Data/phase1/sim_v3`; no test data is touched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_baseline import predict_v3  # noqa: E402
from phase3_eval import load_sim  # noqa: E402
from tc_estimator import TCConfig, clip_spectra, predict_batch  # noqa: E402
from tc_matcher import load_bank  # noqa: E402

PRIOR_MEAN = 0.1482      # the same a-priori target the shipped files use


def rmse(pred, truth):
    ok = np.isfinite(pred) & np.isfinite(truth)
    return float(np.sqrt(np.mean((pred[ok] - truth[ok]) ** 2)))


def corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def stats(name: str, pred: np.ndarray, truth: np.ndarray, is_null: np.ndarray,
          k: float, target: float) -> dict:
    shrunk = np.clip(target + k * (pred - target), 0.0, 1.0)
    pos = ~is_null
    r = {
        "name": name,
        "raw_rmse": rmse(pred, truth),
        "raw_positive_rmse": rmse(pred[pos], truth[pos]) if pos.any() else None,
        "raw_null_rmse": rmse(pred[is_null], truth[is_null]) if is_null.any() else None,
        "raw_bias": float(np.mean(pred - truth)),
        "raw_corr": corr(pred, truth),
        "raw_mean": float(pred.mean()),
        "raw_sd": float(pred.std()),
        "shrunk_rmse": rmse(shrunk, truth),
        "shrunk_corr": corr(shrunk, truth),
        "shrunk_mean": float(shrunk.mean()),
        "shrunk_sd": float(shrunk.std()),
    }
    print(f"{name:26s} raw RMSE {r['raw_rmse']:.4f} corr {r['raw_corr']:+.3f} "
          f"bias {r['raw_bias']:+.4f} | shrunk(k={k:g}) RMSE {r['shrunk_rmse']:.4f} "
          f"corr {r['shrunk_corr']:+.3f}", flush=True)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="Data/phase1/sim_v3")
    ap.add_argument("--out", default="Data/phase1/trackC")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cov", default="Data/phase1/phase3/bg_cov.npz")
    ap.add_argument("--k", type=float, default=0.35)
    ap.add_argument("--target", type=float, default=PRIOR_MEAN)
    args = ap.parse_args()
    t0 = time.time()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cov = np.load(args.cov)
    Sigma = cov["Sigma"]
    Sinv = np.linalg.inv(Sigma + 1e-6 * np.trace(Sigma) / 25 * np.eye(25))

    bank = load_bank()
    spectra = clip_spectra(bank)

    X, mask, y, strata, _support, _V = load_sim(args.sim)
    n = len(y) if args.limit <= 0 else min(args.limit, len(y))
    X, mask, y = X[:n], mask[:n], y[:n]
    strata = strata[:n]
    is_null = strata == "null"
    print(f"rows {n}  nulls {int(is_null.sum())}  positives {int((~is_null).sum())} "
          f"clips {len(spectra)}", flush=True)

    rows = []
    res_v3 = predict_v3(X.astype(float), mask, Sinv)
    rows.append(stats("SBD v3 (v17 family)", res_v3["share"], y, is_null,
                      args.k, args.target))

    for cfg_name, cfg in (
        ("Track C free channel", TCConfig()),
        ("Track C ridge 0.3", TCConfig(channel="ridge", ridge=0.3)),
        ("Track C smooth d3", TCConfig(channel="smooth", smooth_degree=3)),
        ("Track C generic template", TCConfig(template="generic")),
    ):
        res = predict_batch(X.astype(float), mask, cfg, spectra, Sinv)
        rows.append(stats(cfg_name, res["share"], y, is_null, args.k, args.target))

    report = {"rows": rows, "n_rows": n, "sim": args.sim, "k": args.k,
              "target": args.target, "seconds": round(time.time() - t0, 1)}
    (out_dir / "tc_candidate_eval.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {out_dir / 'tc_candidate_eval.json'} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
