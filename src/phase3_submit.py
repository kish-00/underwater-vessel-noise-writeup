"""Track B submission builder: SBD v3 shares with transfer-aware shrinkage.

Why shrink
----------
The estimator's per-window share is *shrunk toward the a-priori prior mean*
before submission. The shrinkage factor is calibrated on the train-side
substrate only, and the argument is the standard one:

  * on the labelled simulator the estimator's share error is dominated by
    support ambiguity, which is irreducible with the available signal
    (measured ablation ladder in `src/phase3_eval.py`: support oracle +
    local baseline = 0.065, support + background oracle = 0.031, this
    estimator 0.147 pooled / 0.121 positives);
  * the simulator→test transfer is measurably lossy (the v13 inversion
    estimator: simulator pooled RMSE 0.1296, public RMSE 0.2368), so the
    estimator's per-window signal on unseen real windows is much weaker than
    the simulator's own numbers suggest;
  * when a per-window estimate carries little correlation with the target,
    the RMSE-optimal prediction is the conditional mean pulled toward the
    prior: predicting a noisy estimate at full strength adds variance without
    removing error.

Nothing is calibrated on `Test.csv` or on any leaderboard value: the prior
mean is the a-priori Monte-Carlo prior declared in `src/v10_prior_anchor.py`
(and independently reproduced by the simulator's own construction), and the
shrinkage factor is the level that stays near-optimal across the family of
distortions of the train-side substrate (channel magnitude, background
roughness, null fraction).

Outputs
-------
`--write submission_v17.csv` plus a metadata sidecar that records the factor,
the target provenance, and the gate suite for the R6 declaration.

The shrinkage target has its own provenance, recorded verbatim by
`--target-provenance`. Two targets are legitimate and in use, both train-side:
the a-priori Monte-Carlo prior mean (0.1482) and the simulator's own
positive-class mean (0.2563, `Data/phase1/sim_v3/diagnostics.json`). A target
derived from a public benchmark score is not a legitimate input (R3) and is
never entered here.

`Data/phase1/phase3/submission_plan.json` is overwritten on every run; the
sidecar carries the gate report for the file that was written.

Usage:
  python3 src/phase3_submit.py --k 0.5 --write submission_v17.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_baseline import predict_v3                              # noqa: E402
from phase3_eval import rmse, load_sim, EVID_MID, EVID_SCALE        # noqa: E402
from sim_faithful_v3 import (HOLDOUT_SITES, draw_mask,              # noqa: E402
                             sample_background_windows)
from uvn_common import load_sa_archive, load_test, write_submission  # noqa: E402

PRIOR_MEAN = 0.1482          # a-priori prior (src/v10_prior_anchor.py, Monte-Carlo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=float, default=0.5, help="shrinkage factor toward the prior mean")
    ap.add_argument("--prior-mean", type=float, default=PRIOR_MEAN,
                    help="the a-priori prior mean; the default shrinkage target")
    ap.add_argument("--shrink-from", type=float, default=None,
                    help="override the shrinkage target (default: --prior-mean). "
                         "Use only for a target with its own train-side provenance; "
                         "a leaderboard-derived target is forbidden by R3.")
    ap.add_argument("--target-provenance", default="",
                    help="one-line provenance of the shrinkage target, recorded verbatim "
                         "in the metadata sidecar (R6)")
    ap.add_argument("--out", default="Data/phase1/phase3")
    ap.add_argument("--write", default="")
    ap.add_argument("--sim", default="Data/phase1/sim_v3")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    t0 = time.time()
    k = float(args.k)
    # `--prior-mean` is the default target; `--shrink-from` overrides it. The
    # two flags used to disagree silently (`--shrink-from` won, and
    # `--prior-mean` was read nowhere), so the shipped v17 could not be
    # reproduced from the documented flag alone.
    target = float(args.shrink_from) if args.shrink_from is not None else float(args.prior_mean)

    cov = np.load(Path(args.out) / "bg_cov.npz")
    Sigma = cov["Sigma"]
    Sinv = np.linalg.inv(Sigma + 1e-6 * np.trace(Sigma) / 25 * np.eye(25))

    X, mask, y, strata, _support, _V = load_sim(args.sim)
    pos = strata != "null"
    res_sim = predict_v3(X, mask, Sinv)
    raw = res_sim["share"]
    shrunk = np.clip(target + k * (raw - target), 0.0, 1.0)
    # the a-priori prior mean applied to null windows is the shrinkage target;
    # report the simulator effect of the shrinkage honestly.
    sim_stats = {
        "k": k, "prior_target": target,
        "raw_pooled": rmse(raw, y), "raw_positives": rmse(raw[pos], y[pos]),
        "raw_nulls": rmse(raw[~pos], y[~pos]),
        "shrunk_pooled": rmse(shrunk, y), "shrunk_positives": rmse(shrunk[pos], y[pos]),
        "shrunk_nulls": rmse(shrunk[~pos], y[~pos]),
        "constant_prior_pooled": rmse(np.full(len(y), target), y),
    }
    print("simulator effect of shrinkage:", json.dumps(sim_stats, indent=2), flush=True)

    df, A, cell_mask = load_test()
    Ot = np.isfinite(A).all(axis=2)
    res_t = predict_v3(A.astype(np.float64), Ot, Sinv)
    raw_t, ratio_t = res_t["share"], res_t["ratio"]
    share_t = np.clip(target + k * (raw_t - target), 0.0, 1.0)
    ev_t = 1.0 / (1.0 + np.exp(-np.clip((np.log(np.maximum(ratio_t, 1e-12)) - EVID_MID)
                                        / EVID_SCALE, -40, 40)))
    dist = {"mean": float(share_t.mean()), "sd": float(share_t.std()),
            "p10": float(np.quantile(share_t, .1)), "p50": float(np.median(share_t)),
            "p90": float(np.quantile(share_t, .9)),
            "zero_fraction": float((share_t == 0).mean()),
            "gt_0.02": float((share_t > 0.02).mean()),
            "evidence_mean": float(ev_t.mean())}
    print("test distribution:", json.dumps(dist, indent=2), flush=True)

    # --- released-SA null behaviour under shrinkage (gate G2) --------------
    sa = load_sa_archive()
    W, _ = sample_background_windows(sa, 600, np.random.default_rng(args.seed + 11),
                                     stations=sorted(HOLDOUT_SITES))
    Oh = np.ones((len(W), 15), dtype=bool)
    for i in range(len(W)):
        m = draw_mask(np.random.default_rng(args.seed + 12 + i), "prior")
        Oh[i] = m if m.any() else np.ones(15, dtype=bool)
    res_sa = predict_v3(W, Oh, Sinv)
    sa_share = np.clip(target + k * (res_sa["share"] - target), 0.0, 1.0)
    g2 = {"n": int(len(sa_share)), "mean_share": float(sa_share.mean()),
          "gt_0.02": float((sa_share > 0.02).mean()),
          "rmse_vs_zero": float(np.sqrt((sa_share ** 2).mean()))}
    print("SA hold-out nulls (shrunk):", json.dumps(g2), flush=True)

    # --- level invariance of the shrunk output ------------------------------
    rs = predict_v3(W - 6.0, Oh, Sinv)
    shifted = np.clip(target + k * (rs["share"] - target), 0.0, 1.0)
    inv = float(np.max(np.abs(shifted - sa_share)))
    print(f"level invariance (-6 dB): max abs change {inv:.2e}", flush=True)

    report = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "shrinkage": {"k": k, "target": target,
                            "target_provenance": args.target_provenance or
                                 "a-priori Monte-Carlo prior (src/v10_prior_anchor.py)",
                            "calibration": "train-side only; no test or leaderboard quantity"},
              "simulator": sim_stats, "sa_null": g2, "level_invariance": inv,
              "test_distribution": dist}
    out = Path(args.out)
    (out / "submission_plan.json").write_text(json.dumps(report, indent=2))

    if args.write:
        path = Path(args.write)
        write_submission(df["ID"].to_numpy(), share_t, ev_t, path)
        meta = {
            "estimator": "SBD v3 (Mahalanobis-guarded whitened block ratio + local linear "
                         "baseline), shrunk (k=" + str(k) + ") toward " + repr(target),
            "shrinkage_k": k, "shrinkage_target": target,
            "prior_provenance": args.target_provenance or
                                "src/v10_prior_anchor.py prior_moments() Monte-Carlo over a-priori "
                                "assumptions (no test or leaderboard input)",
            "released_data_inputs": ["Data/phase1/phase3/bg_cov.npz (released-SA fit stations)",
                                     "Data/phase1/sim_v3 (simulator, shrinkage calibration)",
                                     "Data/South_African_Real_Acoustics.zip (null behaviour check)"],
            "test_inputs": "Data/Test.csv, per-window inference only",
            "gates": report,
            "elapsed_s": round(time.time() - t0, 1),
        }
        path.with_name(path.stem + "_meta.json").write_text(json.dumps(meta, indent=2))
        print("wrote", path, flush=True)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
