"""Track B step B3b: decisive template-fit experiment.

Is the added passage reference recoverable from the declared VTUAD bank at all?
We fit, per window and per bank clip, the excess left by the local smooth
baseline with two channel models and compare residuals:

  identity   E[m,b] = g * R[m,b]
  per-band   E[m,b] = g_b * R[m,b]          (25 free gains)
  smooth     E[m,b] = g_b * R[m,b], g_b a low-order polynomial in log-frequency

For a window whose reference is a bank clip *and* the organisers applied no
per-band channel, the identity fit must reduce the residual to the export's
quantisation level (~0.05 dB). If instead only the per-band fit reaches that
level, the channel is a nuisance we must estimate; if neither does, the bank is
not the reference corpus and the template route is closed.

Reported for test windows and for released-SA null windows. Nothing here is a
prediction: the script is a decision experiment for the plan's B3 checkpoint.

Usage:
  python3 src/phase3_template_fit.py [--n 300] [--tau 6.0]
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
from uvn_common import band_columns_for, load_sa_archive, load_test  # noqa: E402

BANK = "Data/vtuad_bank_minute.parquet"


def load_bank(path: str = BANK):
    b = pd.read_parquet(path)
    cols = band_columns_for(b.columns)
    clips = {}
    for (clip, cls), g in b.groupby(["clip", "class"], sort=False):
        g = g.sort_values("minute_idx")
        clips[clip] = (cls, g[cols].to_numpy(dtype=np.float64))
    return clips


def run_of_window(W: np.ndarray, obs: np.ndarray, tau: float, tau_lo_frac: float):
    L = np.where(obs[:, None], 10.0 ** (W / 10.0), 0.0)
    B0 = median_baseline(L, obs)
    r0 = minute_excess_ratio(L, B0)
    run, _ = support_run(r0, obs, tau, tau_lo_frac * tau)
    if not run.any():
        return None
    B = local_linear_baseline(L, obs, run)
    E = np.where(run[:, None], np.maximum(L - B, 0.0), 0.0)
    return E


def best_fit(E: np.ndarray, clips: dict, top_k: int = 40) -> dict:
    """Fit E against every clip/offset, with identity and per-band channels."""
    k = E.shape[0]
    if k == 0 or E.sum() <= 0:
        return {"identity": None, "per_band": None}
    e_flat = E.ravel()
    e_norm = np.linalg.norm(e_flat)
    best_id = {"rel": np.inf}
    best_pb = {"rel": np.inf}
    for clip, (cls, Rm) in clips.items():
        for j0 in range(0, Rm.shape[0] - k + 1):
            R = Rm[j0:j0 + k]
            if not np.isfinite(R).all():
                continue
            Rl = 10.0 ** (R / 10.0)
            g = float((e_flat * Rl.ravel()).sum() / max((Rl.ravel() ** 2).sum(), 1e-300))
            res_id = np.linalg.norm(e_flat - g * Rl.ravel()) / e_norm
            if res_id < best_id["rel"]:
                best_id = {"rel": float(res_id), "clip": clip, "class": cls,
                           "j0": int(j0), "gain": g}
            # per-band channel: solve 25 independent scalars
            num = (E * Rl).sum(axis=0)
            den = (Rl ** 2).sum(axis=0)
            gain = num / np.maximum(den, 1e-300)
            res_pb = np.linalg.norm((E - gain[None, :] * Rl).ravel()) / e_norm
            if res_pb < best_pb["rel"]:
                best_pb = {"rel": float(res_pb), "clip": clip, "class": cls,
                           "j0": int(j0)}
    if best_id.get("rel", np.inf) > best_pb.get("rel", np.inf):
        order = "per_band_only"
    else:
        order = "identity_competitive"
    return {"identity": best_id, "per_band": best_pb, "order": order,
            "top_k_requested": top_k}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--tau", type=float, default=6.0)
    ap.add_argument("--sa-n", type=int, default=200)
    ap.add_argument("--sim-n", type=int, default=120,
                    help="simulator control: fit this many labelled positives, where the "
                         "reference clip is known to be in the bank")
    ap.add_argument("--sim", default="Data/phase1/sim_v3")
    ap.add_argument("--out", default="Data/phase1/phase3_templatefit")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = load_bank()
    print(f"bank clips {len(clips)}; total minute rows "
          f"{sum(v[1].shape[0] for v in clips.values())}", flush=True)

    def collect(W: np.ndarray, obs: np.ndarray, limit: int):
        rows = []
        for i in range(len(W)):
            E = run_of_window(W[i], obs[i], args.tau, 1.0 / 3.0)
            if E is None:
                continue
            fit = best_fit(E, clips)
            rows.append({"i": i, "run_len": int(E.shape[0]),
                         "id_rel": fit["identity"]["rel"],
                         "pb_rel": fit["per_band"]["rel"],
                         "order": fit["order"],
                         "clip": fit["per_band"]["clip"],
                         "class": fit["per_band"]["class"]})
            if len(rows) >= limit:
                break
        return rows

    df, A, cell_mask = load_test()
    Ot = np.isfinite(A).all(axis=2)
    t_rows = collect(A.astype(np.float64), Ot, args.n)
    print(f"test windows fitted: {len(t_rows)}", flush=True)

    sa = load_sa_archive()
    W, _ = sample_background_windows(sa, max(args.sa_n * 6, 400),
                                     np.random.default_rng(args.seed),
                                     stations=sorted(HOLDOUT_SITES))
    Oh = np.ones((len(W), 15), dtype=bool)
    for i in range(len(W)):
        m = draw_mask(np.random.default_rng(args.seed + 500 + i), "prior")
        Oh[i] = m if m.any() else np.ones(15, dtype=bool)
    s_rows = collect(W, Oh, args.sa_n)
    print(f"SA null windows fitted: {len(s_rows)}", flush=True)

    def summarise(rows):
        if not rows:
            return {}
        idv = np.array([r["id_rel"] for r in rows])
        pbv = np.array([r["pb_rel"] for r in rows])
        return {
            "n": len(rows),
            "identity_rel_resid": {"p10": float(np.quantile(idv, .1)),
                                   "p50": float(np.median(idv)),
                                   "p90": float(np.quantile(idv, .9))},
            "per_band_rel_resid": {"p10": float(np.quantile(pbv, .1)),
                                   "p50": float(np.median(pbv)),
                                   "p90": float(np.quantile(pbv, .9))},
            "identity_better_frac": float(np.mean(idv <= pbv)),
            "best_clip_classes": pd.Series([r["class"] for r in rows]
                                           ).value_counts().to_dict(),
        }
    # ---- simulator control: the reference clip is known here ----
    sim_control: dict = {}
    if args.sim_n > 0:
        from phase2_bg_models import load_parts
        d = load_parts(Path(args.sim))
        X = d["X_obs"].astype(np.float64)
        MK = d["mask"]
        strata = np.array(["core"] * len(MK))
        for p in sorted(Path(args.sim).glob("part_*.jsonl")):
            rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            base = int(p.stem.split("_")[1]) * len(rows)
            for i, r in enumerate(rows):
                if base + i < len(strata):
                    strata[base + i] = r.get("stratum", "core")
        # the reference clip of every simulator row, in the bank's own naming
        truth = []
        for p in sorted(Path(args.sim).glob("part_*.jsonl")):
            for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip()):
                truth.append(r.get("clip", ""))
        idv, pbv, hit = [], [], 0
        tried = 0
        for i in range(len(X)):
            if strata[i] == "null":
                continue
            E = run_of_window(X[i], MK[i], args.tau, 1.0 / 3.0)
            if E is None:
                continue
            fit = best_fit(E, clips)
            idv.append(fit["identity"]["rel"])
            pbv.append(fit["per_band"]["rel"])
            hit += int(fit["per_band"]["clip"] == truth[i])
            tried += 1
            if tried >= args.sim_n:
                break
        idv = np.array(idv)
        pbv = np.array(pbv)
        sim_control = {
            "n": int(tried),
            "correct_clip": int(hit),
            "correct_clip_fraction": float(hit / max(tried, 1)),
            "identity_rel_resid_p50": float(np.median(idv)),
            "per_band_rel_resid_p50": float(np.median(pbv)),
            "note": "reference clip known to be in the declared bank; same fitter as test",
        }
        print(f"simulator control: correct clip {hit}/{tried}", flush=True)

    report = {"test": summarise(t_rows), "sa_holdout": summarise(s_rows),
              "tau": args.tau, "sim_control": sim_control}
    (out / "fit_report.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(t_rows).to_csv(out / "test_fits.csv", index=False)
    pd.DataFrame(s_rows).to_csv(out / "sa_fits.csv", index=False)
    print(json.dumps(report, indent=2), flush=True)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
