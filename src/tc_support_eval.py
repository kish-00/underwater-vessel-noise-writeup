"""Evaluate the Track C support detectors on the labelled simulator.

Measures, for each detector:
  * the exact-support rate (the selected minutes equal the true minutes),
  * the Jaccard overlap,
  * the resulting share RMSE when the magnitude is estimated by the plain
    excess inversion (background = local linear).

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
from phase3_baseline import local_linear_baseline  # noqa: E402
from tc_support import SupportConfig, detect_support  # noqa: E402


def load_sim(sim_dir: str | Path):
    sim_dir = Path(sim_dir)
    X, mask, support, share_obs = [], [], [], []
    meta = []
    for part in sorted(sim_dir.glob("part_*.npz")):
        d = np.load(part)
        X.append(d["X_obs"])
        mask.append(d["mask"])
        support.append(d["support"])
        share_obs.append(d["share_observed"])
        side = part.with_suffix(".jsonl")
        for line in side.read_text().splitlines():
            if line.strip():
                meta.append(json.loads(line))
    return {
        "X": np.concatenate(X), "mask": np.concatenate(mask),
        "support": np.concatenate(support), "share_obs": np.concatenate(share_obs),
        "meta": meta,
    }


def rmse(pred, truth):
    ok = np.isfinite(pred) & np.isfinite(truth)
    return float(np.sqrt(np.mean((pred[ok] - truth[ok]) ** 2)))


def excess_share(L: np.ndarray, obs: np.ndarray, run: np.ndarray) -> float:
    """The plain excess inversion: (sum of the excess on the run) / total."""
    total = float(L[obs].sum())
    if total <= 0 or not run.any():
        return 0.0
    B = local_linear_baseline(L, obs, run)
    exc = np.where(run[:, None], np.maximum(L - B, 0.0), 0.0)
    return float(exc.sum() / total)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="Data/phase1/sim_v3")
    ap.add_argument("--out", default="Data/phase1/trackC")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cov", default="Data/phase1/phase3/bg_cov.npz")
    args = ap.parse_args()
    t0 = time.time()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    Sinv = None
    cov_path = Path(args.cov)
    if cov_path.exists():
        cov = np.load(cov_path)
        Sigma = cov["Sigma"]
        Sinv = np.linalg.inv(Sigma + 1e-6 * np.trace(Sigma) / 25 * np.eye(25))

    sim = load_sim(args.sim)
    n = len(sim["X"]) if args.limit <= 0 else min(args.limit, len(sim["X"]))
    X = sim["X"][:n].astype(float)
    mask = sim["mask"][:n]
    truth = sim["share_obs"][:n]
    is_null = np.array([m.get("stratum") == "null" for m in sim["meta"][:n]])
    print(f"rows {n}  nulls {int(is_null.sum())}  positives {int((~is_null).sum())}",
          flush=True)

    configs = [
        ("v3 (reference)", SupportConfig(criterion="v3", lengths=(2, 3))),
        ("llr lengths 1-4", SupportConfig(criterion="llr", lengths=(1, 2, 3, 4))),
        ("llr lengths 1-6", SupportConfig(criterion="llr", lengths=(1, 2, 3, 4, 5, 6))),
        ("llr lengths 1-8", SupportConfig(criterion="llr", lengths=(1, 2, 3, 4, 5, 6, 7, 8))),
        ("llr lengths 2-4", SupportConfig(criterion="llr", lengths=(2, 3, 4))),
        ("llr lengths 2-6", SupportConfig(criterion="llr", lengths=(2, 3, 4, 5, 6))),
    ]

    rows = []
    for name, cfg in configs:
        exact, jac, pred, lens = [], [], [], []
        for i in range(n):
            obs = mask[i]
            L = np.where(obs[:, None], 10.0 ** (X[i] / 10.0), 0.0)
            run, _score = detect_support(L, obs, cfg, Sinv)
            true_run = sim["support"][i]
            lens.append(int(run.sum()))
            if not true_run.any():
                exact.append(float(run.sum() == 0))
                jac.append(1.0 if run.sum() == 0 else 0.0)
                pred.append(0.0)
                continue
            exact.append(float(np.array_equal(run, true_run)))
            inter = float((run & true_run).sum())
            union = float((run | true_run).sum())
            jac.append(inter / union if union else 0.0)
            pred.append(excess_share(L, obs, run))
        pred = np.array(pred)
        pos = ~is_null
        r = {
            "detector": name,
            "n": n,
            "exact_support_rate": float(np.mean(exact)),
            "mean_jaccard": float(np.mean(jac)),
            "pooled_rmse": rmse(pred, truth),
            "positive_rmse": rmse(pred[pos], truth[pos]),
            "null_rmse": rmse(pred[is_null], truth[is_null]) if is_null.any() else None,
            "bias": float(np.mean(pred - truth)),
            "length_hist": np.bincount(lens, minlength=10)[:10].tolist(),
        }
        rows.append(r)
        print(f"{name:20s} exact {r['exact_support_rate']:.3f} "
              f"jac {r['mean_jaccard']:.3f} pooled {r['pooled_rmse']:.4f} "
              f"pos {r['positive_rmse']:.4f} "
              f"null {r['null_rmse'] if r['null_rmse'] is not None else float('nan'):.4f} "
              f"bias {r['bias']:+.4f}", flush=True)

    report = {"rows": rows, "n_rows": n, "sim": args.sim,
              "seconds": round(time.time() - t0, 1)}
    (out_dir / "tc_support_eval.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {out_dir / 'tc_support_eval.json'} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
