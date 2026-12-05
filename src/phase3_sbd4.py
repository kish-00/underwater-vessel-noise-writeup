"""Track S: SBD v4 - a noise-aware magnitude step for the shipped support detector.

Three measured facts motivate this estimator class (Track S, 2026-12-04):

* the shipped magnitude step ``max(L - B, 0)`` is biased upward by the
  background's own scatter: every cell whose true excess is small contributes
  its absolute noise instead of cancelling. With an oracle support on sim_v3
  the bias is +0.0245 share units and a hard threshold at 1.5 sigma removes it
  (+0.0012) while *improving* RMSE 0.0762 -> 0.0714;
* the per-band noise scale is computable from the window's own clean minutes
  (the residuals of the observed non-support minutes around the local-linear
  baseline), so the correction needs no fitted constant and no test input;
* the bias grows with background difficulty (+0.028 -> +0.094 -> +0.145 across
  the declared difficulty grid of `sim_faithful_v6.py`), so the fix matters
  most exactly where the real test is harder than the published simulator.

Estimator, per window (fixed per-window transformations only):

  1-4. identical to the shipped SBD v3: linear energies, per-band median
       baseline, whitened block ratio, Mahalanobis guard band, candidate runs;
  5.   per-band noise scale sigma_b (dB) from the residuals of the observed
       minutes OUTSIDE the candidate run around that run's local-linear
       baseline (fallback: a declared 1.0 dB when fewer than 3 clean minutes
       are observed);
  6.   magnitude on the run's observed cells:
           V = max(L - B - kappa * sigma_lin, 0),
       with sigma_lin = (ln 10 / 10) * sigma_b * B, the linear equivalent of a
       dB scatter, and kappa from the declared grid (kappa = 0 reproduces the
       shipped magnitude when the candidate support is unique; tied supports
        can break differently);
  7.   share = sum(run V) / sum(observed L), clipped to [0, 1]. With top_m > 1
       the per-candidate shares of the top-m runs by whitened ratio are
       averaged (hedging the offset), which the phase-2 research flagged as the
       under-explored alternative to argmax ("averaging over near-ties");

Nothing here reads Test.csv or any leaderboard value; every constant is either
a priori or selected on the declared train-side difficulty grid (R1-R3).

Usage:
  UVN_CACHE=Data/sa_cache python3 -c "
      from phase3_sbd4 import estimate_v4; ..."
"""
from __future__ import annotations

import numpy as np

from phase3_baseline import local_linear_baseline, _run_mask
from v13_inversion import block_scores, window_stats

N_MINUTES = 15
LN10_OVER_10 = np.log(10.0) / 10.0
SIGMA_DB_FALLBACK = 1.0          # declared a-priori default for degenerate windows
MIN_CLEAN_MINUTES = 3


def noise_scale_db(L: np.ndarray, obs: np.ndarray, run: np.ndarray) -> np.ndarray:
    """Per-band RMS dB residual of the observed non-support minutes around the
    run's local-linear baseline - the window's own estimate of how wrong the
    background model is on the minutes that matter."""
    use = obs & (~run)
    if use.sum() < MIN_CLEAN_MINUTES:
        return np.full(L.shape[1], SIGMA_DB_FALLBACK)
    Yb = 10.0 * np.log10(np.maximum(local_linear_baseline(L, obs, run), 1e-300))
    Y = 10.0 * np.log10(np.maximum(L, 1e-300))
    resid = Y[use] - Yb[use]
    sd = np.sqrt(np.mean(resid ** 2, axis=0))
    good = np.isfinite(sd) & (sd > 1e-6)
    if not good.any():
        return np.full(L.shape[1], SIGMA_DB_FALLBACK)
    fill = float(np.median(sd[good]))
    return np.where(good, sd, fill)


def _share_for_run(L: np.ndarray, obs: np.ndarray, run: np.ndarray,
                   kappa: float) -> tuple[float, float]:
    """Thresholded-excess share for one candidate run, plus its noise scale."""
    B = local_linear_baseline(L, obs, run)
    sd_db = noise_scale_db(L, obs, run)
    sigma = (LN10_OVER_10 * sd_db)[None, :] * np.maximum(B, 1e-300)
    x = np.where(run[:, None], L - B, 0.0)
    exc = np.where(run[:, None], np.maximum(x - kappa * sigma, 0.0), 0.0)
    total = float(np.where(obs[:, None], L, 0.0).sum())
    return float(np.clip(exc.sum() / max(total, 1e-300), 0.0, 1.0)), float(np.median(sd_db))


def estimate_v4(W_db: np.ndarray, obs: np.ndarray, Sinv: np.ndarray,
                kappa: float = 1.5, lengths: tuple[int, ...] = (2, 3),
                guard: int = 1, top_m: int = 1) -> tuple[float, float, dict]:
    """SBD v4 share for one window. kappa = 0 and top_m = 1 reproduce the
    shipped SBD v3 magnitude when the best candidate support is unique (same
    support decision and plain excess); tied candidate supports may resolve
    differently."""
    obs = np.asarray(obs, dtype=bool)
    if obs.sum() < 4:
        return 0.0, 0.0, {"run_len": 0}
    L = np.where(obs[:, None],
                 np.power(10.0, np.where(np.isfinite(W_db), W_db, 0.0) / 10.0), 0.0)
    med, scl = window_stats(L, obs)
    _scores, ratios = block_scores(L, obs, med, scl)
    if not np.isfinite(ratios).any() or ratios.max() <= 0:
        return 0.0, 0.0, {"run_len": 0}

    from phase3_baseline import mahalanobis_minutes
    mah = mahalanobis_minutes(L, obs, Sinv)
    if np.isfinite(mah).any():
        pk = int(np.argmax(mah))
        band = range(max(0, pk - guard), min(N_MINUTES, pk + guard + 1))
    else:
        band = range(N_MINUTES)

    cands: list[tuple[float, int, int]] = []
    for ell in lengths:
        row = ratios[ell - 1]
        for off in band:
            if off + ell <= N_MINUTES and np.isfinite(row[off]) and row[off] > 0:
                cands.append((float(row[off]), int(off), int(ell)))
    if not cands:                       # fall back to the global argmax, as v3 does
        idx = np.unravel_index(
            int(np.argmax(np.where(np.isfinite(ratios), ratios, -np.inf))), ratios.shape)
        cands = [(float(ratios[idx]), int(idx[1]), int(idx[0]) + 1)]
    cands.sort(reverse=True)

    picks = cands[:max(1, int(top_m))]
    shares, infos = [], []
    for ratio, off, ell in picks:
        run = _run_mask(off, ell)
        sh, sd_med = _share_for_run(L, obs, run, kappa)
        shares.append(sh)
        infos.append({"run_len": ell, "run_offset": off, "ratio": ratio,
                      "sigma_db_median": sd_med})
    info = dict(infos[0])
    info["candidates"] = infos
    return float(np.mean(shares)), float(picks[0][0]), info


def predict_v4(W: np.ndarray, obs: np.ndarray, Sinv: np.ndarray, kappa: float = 1.5,
               lengths: tuple[int, ...] = (2, 3), guard: int = 1,
               top_m: int = 1) -> dict:
    n = len(W)
    share = np.zeros(n)
    ratio = np.zeros(n)
    run_len = np.zeros(n, dtype=int)
    run_off = np.zeros(n, dtype=int)
    for i in range(n):
        sh, rt, info = estimate_v4(W[i], obs[i], Sinv, kappa=kappa,
                                   lengths=lengths, guard=guard, top_m=top_m)
        share[i], ratio[i] = sh, rt
        run_len[i] = int(info.get("run_len", 0))
        run_off[i] = int(info.get("run_offset", -1))
    return {"share": share, "ratio": ratio, "run_len": run_len, "run_off": run_off}
