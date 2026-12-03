"""v13: background-inversion estimator with whitened, threshold-gated support.

Chain of evidence this builds on (all train-side, see RESEARCH_2026-11-29.md):

* Phase 2a (`phase2_bg_models.py`): the clean-minute **mean** is the best
  background model of the family tested; temporal polynomial, robust and
  log-domain variants are all worse. RMSE 0.0833 with an oracle support,
  0.1205 with the Phase 1b inferred support.
* Phase 2b (`phase2_support.py`): replacing the raw excess-over-median support
  score with a **whitened** score (excess divided by the per-band MAD) cuts
  RMSE to **0.0971** and bias from +0.040 to +0.008 under an identical support
  convention. Length cannot be inferred from the raw energy excess (a fixed
  penalty family fails: 0.18-0.33 with 90-100 % null false positives), so this
  estimator instead uses a **null-calibrated threshold** for length.

Estimator, per window (fixed per-window transformations only):

  L[m,b] = 10**(dB/10), observed cells Ω.
  centre  med[b] = median over observed minutes
  scale   scl[b] = 1.4826 * MAD over observed minutes   (0 -> 1)
  block score  S(o,ℓ) = Σ_{(m,b) ∈ block(o,ℓ)} max(L - med, 0) / scl
  background   B(o,ℓ)[b] = mean of L over observed minutes outside the block
  share        Σ_Ω (L - B) / Σ_Ω L        [raw inversion, unclipped]

Length rule: scan ℓ = 1..15 ascending and take the first ℓ whose best offset
clears `tau`; if none clears, share = 0. `tau` is the q-quantile of the best
score over released-SA **fit-station** null windows (masked with the same a
priori whole-minute mask distribution as the simulator), so it is calibrated
on permitted data only - never on Test.csv and never on the labels.

Evidence score: a logistic map from log(best score); its two parameters are
fixed a priori (midpoint/scale chosen so that the simulator's positive and
null score distributions map to ~0.8/~0.2), not fitted on test.

Outputs: Data/phase1/v13/{calib.json, eval_sim.json, eval_sa.json, test_pred.npz}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_faithful_v3 import EPS, draw_mask, sample_background_windows   # noqa: E402
from uvn_common import load_sa_archive, load_test                        # noqa: E402
from phase2_support import prefix                                        # noqa: E402

HOLDOUT = {"5 St Croix Island", "9 Fish Hoek", "13 Saldhana Bay"}
CALIB_N = 1500            # released-SA fit-station null windows for tau
EVID_LO, EVID_MID = 2.0, 6.0   # logistic on log(best score): null -> ~0.2, pos -> ~0.8


# ---------------------------------------------------------------------------
def window_stats(L: np.ndarray, mask: np.ndarray):
    """Per-band median and whitening scale over observed minutes.

    ``mask`` is a per-minute boolean mask; NaN cells (if any) are scrubbed
    first because ``NaN * 0`` would still poison the statistics.

    The whitening scale is floored at 5 % of the per-band median level. Without
    that floor a locally flat band (MAD -> 0) makes the whitened score explode
    and the null distribution becomes meaningless (observed best scores up to
    1e10 on released-SA nulls).
    """
    L = np.where(np.isfinite(L), L, 0.0)
    med = np.median(L[mask], axis=0)
    mad = np.median(np.abs(L[mask] - med[None, :]), axis=0)
    scl = np.maximum(1.4826 * mad, 0.05 * med)
    scl = np.where(scl > 0, scl, 1.0)
    return med, scl


def block_scores(L: np.ndarray, mask: np.ndarray, med, scl):
    """Whitened positive excess S[ℓ-1, o] and its offset-normalised ratio.

    ``S`` is the statistic that validated in Phase 2b (excess over the per-band
    median, divided by the per-band robust scale). ``R = S / median_o'(S[., ℓ])``
    is normalised by the typical block of the *same length*, which (a) removes
    the window's absolute level and (b) makes lengths comparable, so the argmax
    over (offset, length) is meaningful.
    """
    n, B = L.shape
    L = np.where(np.isfinite(L), L, 0.0)
    pos = np.where(mask[:, None], np.maximum(L - med[None, :], 0.0) / scl[None, :], 0.0)
    Wp = prefix(pos)
    Mp = prefix(mask.astype(np.float64))
    scores = np.full((n, n), -np.inf)
    for ell in range(1, n + 1):
        cnt = Mp[ell:] - Mp[:-ell]
        ok = cnt == ell
        if not ok.any():
            continue
        sc = (Wp[ell:] - Wp[:-ell]).sum(axis=1)
        idx = np.flatnonzero(ok)
        scores[ell - 1, idx] = sc[idx]
    ratios = np.full_like(scores, -np.inf)
    for ell in range(1, n + 1):
        row = scores[ell - 1]
        valid = np.isfinite(row)
        if not valid.any():
            continue
        denom = float(np.median(row[valid]))
        if denom <= 0:
            continue
        ratios[ell - 1, valid] = row[valid] / denom
    return scores, ratios


def fit_window(L: np.ndarray, mask: np.ndarray, tau: float,
               length_mode: str = "threshold", fixed_len: int = 0):
    """Return (share, evidence, info) for one window."""
    n = L.shape[0]
    L = np.where(np.isfinite(L), L, 0.0)
    med, scl = window_stats(L, mask)
    scores, ratios = block_scores(L, mask, med, scl)

    best_ratio = float(np.max(ratios))
    if not np.isfinite(best_ratio) or best_ratio <= 0:
        return 0.0, 0.0, {"len": 0, "off": -1, "score": 0.0}

    if length_mode == "fixed":
        row = ratios[fixed_len - 1]
        if not np.isfinite(row).any() or row.max() < tau:
            return 0.0, _evidence(best_ratio), {"len": 0, "off": -1,
                                                "score": best_ratio}
        ell = fixed_len
    else:
        ell = 0
        for cand in range(1, n + 1):
            if np.isfinite(ratios[cand - 1]).any() and ratios[cand - 1].max() >= tau:
                ell = cand
                break
        if ell == 0:
            return 0.0, _evidence(best_ratio), {"len": 0, "off": -1,
                                                "score": best_ratio}

    off = int(np.argmax(ratios[ell - 1]))
    support = np.zeros(n, dtype=bool)
    support[off:off + ell] = True
    support &= mask
    clean = mask & ~support
    if clean.sum() >= 2:
        B = L[clean].mean(axis=0)
    elif mask.any():
        B = L[mask].mean(axis=0)
    else:
        return 0.0, _evidence(best_ratio), {"len": ell, "off": off, "score": best_ratio}
    den = float(L[mask].sum())
    share = float((L[mask] - B[None, :]).sum() / den) if den > EPS else 0.0
    return share, _evidence(best_ratio), {"len": ell, "off": off, "score": best_ratio}


def _evidence(score: float) -> float:
    if not np.isfinite(score) or score <= 0:
        return 0.0
    z = (np.log(score) - EVID_MID) / (EVID_LO / 2.0)
    return float(1.0 / (1.0 + np.exp(-z)))


# ---------------------------------------------------------------------------
def calibrate(sa, tau_q: float, seed: int, out: Path):
    """tau = quantile of the best block ratio over released-SA null windows."""
    best, fit_sites = null_ratio_sample(sa, seed, CALIB_N)
    cal = {"n_windows": int(len(best)), "tau_q": float(tau_q),
           "tau": float(np.quantile(best, tau_q)),
           "null_best_ratio": {f"p{q}": float(np.quantile(best, q))
                               for q in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0)},
           "seed": int(seed), "stations": fit_sites}
    (out / "calib.json").write_text(json.dumps(cal, indent=2))
    return cal


def _summarise(err):
    e = err[np.isfinite(err)]
    if len(e) == 0:
        return {"n": 0}
    return {"n": int(len(e)), "bias": float(e.mean()), "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt((e ** 2).mean())),
            "p90_abs": float(np.percentile(np.abs(e), 90))}


def null_ratio_sample(sa, seed: int, n: int):
    """Best block *ratio* over released-SA fit-station null windows."""
    fit_sites = sorted(set(sa["site"].unique()) - HOLDOUT)
    W, _meta = sample_background_windows(sa, n, np.random.default_rng(seed),
                                         stations=fit_sites)
    rng = np.random.default_rng(seed + 1)
    best = np.empty(len(W))
    for i, w in enumerate(W):
        L = np.power(10.0, w / 10.0)
        mk = draw_mask(rng, "prior")
        if (~mk).all():
            mk = np.ones(len(mk), dtype=bool)
        med, scl = window_stats(L, mk)
        best[i] = float(np.max(block_scores(L, mk, med, scl)[1]))
    return best, fit_sites


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau-q", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--sim", default="Data/phase1/sim_v3")
    ap.add_argument("--out", default="Data/phase1/v13")
    ap.add_argument("--sa-null-n", type=int, default=1000)
    ap.add_argument("--test", action="store_true",
                    help="also write test predictions for descriptive inspection")
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    calib_path = out / "calib.json"
    if calib_path.exists():
        cal = json.loads(calib_path.read_text())
        print("reusing calibration", cal["tau"], flush=True)
    else:
        sa = load_sa_archive()
        cal = calibrate(sa, args.tau_q, args.seed, out)
        print(f"calibrated tau={cal['tau']:.2f} from {cal['n_windows']} SA nulls",
              flush=True)
    tau = cal["tau"]

    # ---------------- simulator evaluation ----------------
    from phase2_bg_models import load_parts
    data = load_parts(Path(args.sim))
    X = data["X_obs"].astype(np.float64)
    mask = data["mask"]
    y = data["share_observed"]
    n = len(y)
    stratum = np.empty(n, dtype=object)
    stratum[:] = "core"
    for p in sorted(Path(args.sim).glob("part_*.jsonl")):
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        if not rows:
            continue
        base = int(p.stem.split("_")[1]) * len(rows)
        for i, r in enumerate(rows):
            if base + i < n:
                stratum[base + i] = r.get("stratum", "core")

    pred = np.zeros(n)
    ev = np.zeros(n)
    lens = np.zeros(n)
    for i in range(n):
        L = np.power(10.0, X[i] / 10.0)
        p, e, info = fit_window(L, mask[i], tau)
        pred[i], ev[i], lens[i] = p, e, info["len"]

    res = {"tau": tau, "n": int(n), "overall": _summarise(pred - y)}
    for st in sorted(set(stratum.tolist())):
        sel = stratum == st
        if st == "null":
            res["null_specificity"] = {
                "mean_share": float(pred[sel].mean()),
                "gt_0.02": float((pred[sel] > 0.02).mean()),
                "gt_0.05": float((pred[sel] > 0.05).mean()),
                "rmse_vs_zero": float(np.sqrt((pred[sel] ** 2).mean()))}
        else:
            res[f"rmse_{st}"] = _summarise((pred - y)[sel])
    res["share_distribution"] = {
        "mean": float(pred.mean()), "sd": float(pred.std()),
        "p10": float(np.quantile(pred, 0.1)), "p50": float(np.quantile(pred, 0.5)),
        "p90": float(np.quantile(pred, 0.9)),
        "zero_fraction": float((pred == 0).mean())}
    res["picked_len"] = {"mean": float(lens.mean()),
                         "hist": {str(int(k)): int(v) for k, v in
                                  zip(*np.unique(lens, return_counts=True))}}
    res["true_len"] = {"mean": float(data["support"].sum(axis=1).mean())}
    (out / "eval_sim.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)

    # ---------------- released-SA null specificity ----------------
    sa = load_sa_archive()
    hold_sites = sorted(HOLDOUT)
    W, _meta = sample_background_windows(sa, args.sa_null_n,
                                         np.random.default_rng(args.seed + 7),
                                         stations=hold_sites)
    rng = np.random.default_rng(args.seed + 8)
    sp = np.empty(len(W))
    se = np.empty(len(W))
    for i, w in enumerate(W):
        L = np.power(10.0, w / 10.0)
        mk = draw_mask(rng, "prior")
        if (~mk).all():
            mk = np.ones(len(mk), dtype=bool)
        sp[i], se[i], _ = fit_window(L, mk, tau)
    sa_res = {"n": int(len(W)), "stations": hold_sites,
              "mean_share": float(sp.mean()),
              "gt_0.02": float((sp > 0.02).mean()), "gt_0.05": float((sp > 0.05).mean()),
              "rmse_vs_zero": float(np.sqrt((sp ** 2).mean())),
              "evidence_mean": float(se.mean()),
              "share_p50": float(np.quantile(sp, 0.5)),
              "share_p90": float(np.quantile(sp, 0.9))}
    (out / "eval_sa.json").write_text(json.dumps(sa_res, indent=2))
    print("SA nulls:", json.dumps(sa_res, indent=2), flush=True)

    # ---------------- optional descriptive test prediction ----------------
    if args.test:
        df, A, cell_mask = load_test()
        # load_test returns per-cell validity; the export's missing pattern is
        # whole-minute, so a minute counts as observed only if all 25 cells are
        mk = cell_mask.all(axis=2)
        ids = df["ID"].to_numpy()
        tp = np.empty(len(ids))
        te = np.empty(len(ids))
        for i in range(len(ids)):
            L = np.power(10.0, A[i] / 10.0)
            tp[i], te[i], _ = fit_window(L, mk[i], tau)
        np.savez_compressed(out / "test_pred.npz", share=tp, evidence=te,
                            ids=ids.astype(str))
        tr = {"mean": float(tp.mean()), "sd": float(tp.std()),
              "p50": float(np.quantile(tp, 0.5)),
              "zero_fraction": float((tp == 0).mean()),
              "gt_0.02": float((tp > 0.02).mean())}
        (out / "test_summary.json").write_text(json.dumps(tr, indent=2))
        print("test (descriptive only):", json.dumps(tr), flush=True)

    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
