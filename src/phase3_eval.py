"""Track B gate suite for the SBD v3 estimator (gates G1-G6).

Builds and measures the estimator end to end on the train-side substrate:

  G1  simulator recovery RMSE (pooled, positives, nulls, core/stress strata),
      plus the ablation ladder that bounds what any support-inferring estimator
      can reach on this simulator:
        support+background oracle  = the quantisation floor
        support oracle            = background-error floor
        support inferred          = this estimator
  G2  held-out-station SA null specificity (mean share, false-positive rate)
  G3  ±6 dB level invariance
  G4  channel stress (sim_v3 core vs stress strata, which carry different
      per-band channel magnitudes)
  G5  no test-fitted parameters: the estimator's only released-data inputs are
      the background covariance (`src/phase3_bg_cov.py`) and the block-ratio
      gate constants a-priori in v13; nothing is estimated from Test.csv.
  G6  test-side distribution sanity (descriptive only).

Writes `Data/phase1/phase3/eval.json` and, with `--write`, a submission
candidate with full metadata for the R6 declaration.

Usage:
  python3 src/phase3_eval.py [--write submission_v16.csv] [--out Data/phase1/phase3]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_baseline import (local_linear_baseline, predict_v3)          # noqa: E402
from phase2_bg_models import load_parts                                    # noqa: E402
from sim_faithful_v3 import (HOLDOUT_SITES, draw_mask,                     # noqa: E402
                             sample_background_windows)
from uvn_common import load_sa_archive, load_test, write_submission         # noqa: E402

COV_PATH = "Data/phase1/phase3/bg_cov.npz"
EVID_MID, EVID_SCALE = 6.0, 3.0      # logistic on log(best ratio), a-priori


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def load_sim(sim: str):
    d = load_parts(Path(sim))
    # Build from a Python list, not from a fixed-width literal: a pre-sized
    # '<U4' array silently truncates "stress" to "stre" and "ambient_ref" to
    # "ambi", which made those two strata unreportable (eval.json used to show
    # stress = NaN because `strata == "stress"` was never true).
    strata = ["core"] * d["share_observed"].shape[0]
    for p in sorted(Path(sim).glob("part_*.jsonl")):
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        base = int(p.stem.split("_")[1]) * len(rows)
        for i, r in enumerate(rows):
            if base + i < len(strata):
                strata[base + i] = r.get("stratum", "core")
    strata = np.array(strata, dtype=object)
    return (d["X_obs"].astype(np.float64), d["mask"], d["share_observed"],
            strata, d["support"], d["V_lin"].astype(np.float64))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="Data/phase1/sim_v3")
    ap.add_argument("--out", default="Data/phase1/phase3")
    ap.add_argument("--write", default="")
    ap.add_argument("--sa-n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cov = np.load(Path(args.out) / "bg_cov.npz")
    Sigma = cov["Sigma"]
    Sinv = np.linalg.inv(Sigma + 1e-6 * np.trace(Sigma) / 25 * np.eye(25))

    X, mask, y, strata, support, Vtrue = load_sim(args.sim)
    pos = strata != "null"
    core = strata == "core"
    stress = strata == "stress"
    print(f"sim: n={len(y)} positives={int(pos.sum())} core={int(core.sum())} "
          f"stress={int(stress.sum())} nulls={int((~pos).sum())}", flush=True)

    res = predict_v3(X, mask, Sinv)
    sh, ratio = res["share"], res["ratio"]

    def share_with_baseline(L, obs, run, B):
        exc = np.where(run[:, None], np.maximum(L - B, 0.0), 0.0)
        tot = np.nansum(np.where(obs[:, None], L, np.nan))
        return float(np.clip(exc.sum() / max(tot, 1e-300), 0.0, 1.0))

    # ablation ladder (support oracle with this estimator's background, and the
    # quantisation floor) - the bound any support-inferring estimator faces here
    abl = {}
    s_or = np.zeros(len(y))
    for i in range(len(y)):
        if not support[i].any():
            continue
        L = np.where(mask[i][:, None], 10.0 ** (X[i] / 10.0), 0.0)
        B = local_linear_baseline(L, mask[i], support[i])
        s_or[i] = share_with_baseline(L, mask[i], support[i], B)
    abl["support_oracle_local_baseline"] = {
        "pooled": rmse(s_or, y), "positives": rmse(s_or[pos], y[pos])}
    # exact energy accounting from the simulator's own reference contribution:
    # the floor imposed by the export's one-decimal dB quantisation.
    s_exact = np.array([
        float(np.clip(np.nansum(np.where(support[i][:, None], Vtrue[i], np.nan)) /
                      max(np.nansum(np.where(mask[i][:, None],
                                             10.0 ** (X[i] / 10.0), np.nan)), 1e-300), 0, 1))
        for i in range(len(y))])
    abl["support_and_background_oracle"] = {
        "pooled": rmse(s_exact, y), "positives": rmse(s_exact[pos], y[pos])}
    g1 = {
        "pooled": rmse(sh, y), "positives": rmse(sh[pos], y[pos]),
        "nulls": rmse(sh[~pos], y[~pos]),
        "core": rmse(sh[core], y[core]), "stress": rmse(sh[stress], y[stress]),
        "bias": float(np.mean(sh - y)), "pred_mean": float(sh.mean()),
        "run_len_hist": np.bincount(res["run_len"], minlength=8)[:8].tolist(),
        "ablation": abl,
    }
    print("G1 simulator:", json.dumps(g1), flush=True)

    # ---- G2 held-out-station nulls -------------------------------------
    sa = load_sa_archive()
    Wh, _ = sample_background_windows(sa, args.sa_n,
                                      np.random.default_rng(args.seed + 11),
                                      stations=sorted(HOLDOUT_SITES))
    Oh = np.ones((len(Wh), 15), dtype=bool)
    for i in range(len(Wh)):
        m = draw_mask(np.random.default_rng(args.seed + 12 + i), "prior")
        Oh[i] = m if m.any() else np.ones(15, dtype=bool)
    res_sa = predict_v3(Wh, Oh, Sinv)
    sh_sa = res_sa["share"]
    g2 = {"n": int(len(sh_sa)), "mean_share": float(sh_sa.mean()),
          "median_share": float(np.median(sh_sa)),
          "gt_0.02": float((sh_sa > 0.02).mean()), "gt_0.05": float((sh_sa > 0.05).mean()),
          "rmse_vs_zero": float(np.sqrt((sh_sa ** 2).mean()))}
    print("G2 held-out nulls:", json.dumps(g2), flush=True)

    # ---- G3 level invariance -------------------------------------------
    g3 = {}
    for shift in (-6.0, 6.0):
        rs = predict_v3(Wh + shift, Oh, Sinv)
        g3[f"{shift:+.0f}dB"] = {"max_abs_share_change":
                                 float(np.max(np.abs(rs["share"] - sh_sa)))}
    print("G3 level invariance:", json.dumps(g3), flush=True)

    # ---- G6 test-side distribution -------------------------------------
    df, A, cell_mask = load_test()
    Ot = np.isfinite(A).all(axis=2)
    res_t = predict_v3(A.astype(np.float64), Ot, Sinv)
    sh_t, rt_t = res_t["share"], res_t["ratio"]
    ev_t = 1.0 / (1.0 + np.exp(-np.clip((np.log(np.maximum(rt_t, 1e-12)) - EVID_MID)
                                        / EVID_SCALE, -40, 40)))
    g6 = {"n": int(len(sh_t)), "mean": float(sh_t.mean()), "sd": float(sh_t.std()),
          "p10": float(np.quantile(sh_t, .1)), "p25": float(np.quantile(sh_t, .25)),
          "p50": float(np.quantile(sh_t, .5)), "p75": float(np.quantile(sh_t, .75)),
          "p90": float(np.quantile(sh_t, .9)),
          "zero_fraction": float((sh_t == 0).mean()),
          "gt_0.02": float((sh_t > 0.02).mean()),
          "run_len_hist": np.bincount(res_t["run_len"], minlength=8)[:8].tolist(),
          "evidence_mean": float(ev_t.mean()), "evidence_p50": float(np.median(ev_t))}
    print("G6 test distribution:", json.dumps(g6, indent=2), flush=True)

    report = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "estimator": "SBD v3: Mahalanobis-guarded whitened block ratio + local linear baseline",
              "covariance": {"n_minutes": int(cov["n_minutes"]), "seed": int(cov["seed"])},
              "G1": g1, "G2": g2, "G3": g3, "G6": g6,
              "G5": "all released-data inputs are bg_cov (fit stations) and a-priori gate constants; nothing fitted on Test.csv"}
    (out / "eval.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(out / "test_pred.npz", share=sh_t, ratio=rt_t, evidence=ev_t,
                        run_len=res_t["run_len"], run_off=res_t["run_off"])
    np.savez_compressed(out / "sim_pred.npz", share=sh, ratio=ratio, y=y,
                        pos=pos.astype(np.int8), run_len=res["run_len"])
    np.savez_compressed(out / "sa_holdout_pred.npz", share=sh_sa, ratio=res_sa["ratio"])

    if args.write:
        path = Path(args.write)
        write_submission(df["ID"].to_numpy(), sh_t, ev_t, path)
        meta = {
            "estimator": report["estimator"],
            "inputs": ["Data/vtuad_bank_minute.parquet (unused by this estimator: bank not used)",
                       "Data/phase1/phase3/bg_cov.npz (released-SA fit stations)",
                       "Data/South_African_Real_Acoustics.zip (null calibration)",
                       "Data/Test.csv (per-window inference only)"],
            "gates": report,
            "elapsed_s": round(time.time() - t0, 1),
        }
        path.with_name(path.stem + "_meta.json").write_text(json.dumps(meta, indent=2))
        print("wrote", path, flush=True)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
