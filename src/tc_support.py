"""Track C: passage-support detection.

The share can only be right if the passage's *minutes* are right.  Measured on
the labelled simulator:

    v3 support + excess inversion      RMSE 0.119
    oracle support + excess inversion  RMSE 0.066
    oracle support + template fit      RMSE 0.056
    oracle support + oracle background RMSE 0.000

so the support is the dominant error term, and the background model is the
next.  This module implements support detectors that use the structure of the
*excess* rather than only its energy.

Model
-----
On the passage's minutes the mixture is `B + V` with `V[m,b] = a[m] * g[b]`:
the vessel's per-band channel `g` is constant across the passage's minutes and
`a[m]` is its time trajectory.  Off the passage's minutes the mixture is the
background alone.  A candidate support `(offset, length)` is therefore scored
by a generalised likelihood ratio test:

    LLR = (RSS0 - RSS1) / (2 * s^2) - p / 2

with `RSS0` the squared excess over the background on the candidate's cells,
`RSS1` the residual after the rank-one fit, `s^2` the background model's
residual variance on the clean minutes, and `p = length + 25 - 1` the number
of fitted parameters.  The penalty is what stops a long support from winning
by making the background fit noisier.

All of this is a fixed per-window transformation (R2): nothing is estimated
across windows and no test label is used.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_baseline import median_baseline  # noqa: E402

N_MINUTES = 15
N_BANDS = 25
MINUTE = np.arange(N_MINUTES, dtype=np.float64)


@dataclass
class SupportConfig:
    criterion: str = "llr"       # "llr" | "v3" | "energy"
    lengths: tuple[int, ...] = (1, 2, 3, 4, 5, 6)
    guard: int = 1               # the Mahalanobis guard band, for criterion="v3"
    min_len: int = 1


def rank1_fit(E: np.ndarray, iters: int = 15) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit `E[m,b] ~= a[m] * g[b]` with a >= 0; returns (a, g, residual_norm)."""
    L, B = E.shape
    if L == 0:
        return np.zeros(0), np.ones(B), 0.0
    a = np.ones(L)
    g = np.maximum(E.mean(axis=0), 1e-12)
    best = (np.inf, a.copy(), g.copy())
    for _ in range(iters):
        den = max(float((g ** 2).sum()), 1e-300)
        a_new = np.maximum((E @ g) / den, 0.0)
        den = max(float((a_new ** 2).sum()), 1e-300)
        g_new = np.maximum((a_new @ E) / den, 0.0)
        if g_new.sum() <= 0:
            break
        g_new = g_new / g_new.mean()
        resid = float(np.linalg.norm(E - a_new[:, None] * g_new[None, :]))
        if resid < best[0]:
            best = (resid, a_new.copy(), g_new.copy())
        a, g = a_new, g_new
    return best[1], best[2], best[0]


def _clean_scale(L: np.ndarray, obs: np.ndarray, run: np.ndarray) -> np.ndarray:
    """Per-band residual scale of the background fit on the clean minutes."""
    from v13_inversion import window_stats

    med, scl = window_stats(L, obs)
    use = obs & (~run)
    if use.sum() < 4:
        return np.maximum(scl, 1e-12)
    Y = 10.0 * np.log10(np.maximum(np.where(use[:, None], L, np.nan), 1e-300))
    with np.errstate(invalid="ignore"):
        resid = np.nanmedian(np.abs(Y - np.nanmedian(Y, axis=0)[None, :]), axis=0)
    scale_db = np.maximum(1.4826 * resid, 0.2)
    return np.maximum(scale_db / 10.0, 1e-6) * np.maximum(med, 1e-12)


def detect_support_llr(L: np.ndarray, obs: np.ndarray,
                       cfg: SupportConfig) -> tuple[np.ndarray, float]:
    """The GLRT support detector."""
    B0 = median_baseline(L, obs)[None, :]
    best = (-np.inf, None, None)
    for ell in cfg.lengths:
        if ell < cfg.min_len:
            continue
        for off in range(0, N_MINUTES - ell + 1):
            if not obs[off:off + ell].all():
                continue
            run = np.zeros(N_MINUTES, dtype=bool)
            run[off:off + ell] = True
            E = L[run] - B0
            if E.size == 0:
                continue
            scale = _clean_scale(L, obs, run)
            s2 = float(np.mean(scale ** 2))
            rss0 = float((E ** 2).sum())
            _a, _g, resid = rank1_fit(E)
            rss1 = resid ** 2
            p = ell + N_BANDS - 1
            llr = (rss0 - rss1) / (2.0 * max(s2, 1e-300)) - 0.5 * p
            if llr > best[0]:
                best = (llr, int(off), int(ell))
    if best[1] is None:
        return np.zeros(N_MINUTES, dtype=bool), 0.0
    llr, off, ell = best
    run = np.zeros(N_MINUTES, dtype=bool)
    run[off:off + ell] = True
    return run, float(llr)


def detect_support_v3(L: np.ndarray, obs: np.ndarray, cfg: SupportConfig,
                      Sinv: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """The SBD v3 support rule (whitened block ratio near the Mahalanobis peak)."""
    from v13_inversion import block_scores, window_stats

    med, scl = window_stats(L, obs)
    _s, ratios = block_scores(L, obs, med, scl)
    if not np.isfinite(ratios).any() or ratios.max() <= 0:
        return np.zeros(N_MINUTES, dtype=bool), 0.0
    if Sinv is None:
        band = range(0, N_MINUTES)
    else:
        from phase3_baseline import mahalanobis_minutes

        mah = mahalanobis_minutes(L, obs, Sinv)
        if not np.isfinite(mah).any():
            band = range(0, N_MINUTES)
        else:
            pk = int(np.argmax(mah))
            band = range(max(0, pk - cfg.guard), min(N_MINUTES, pk + cfg.guard + 1))
    best = (-np.inf, None, None)
    for ell in cfg.lengths:
        row = ratios[ell - 1]
        for off in band:
            if off + ell > N_MINUTES or not np.isfinite(row[off]):
                continue
            if row[off] > best[0]:
                best = (float(row[off]), int(off), int(ell))
    if best[1] is None:
        j = np.unravel_index(int(np.argmax(np.where(np.isfinite(ratios), ratios, -np.inf))),
                             ratios.shape)
        best = (float(ratios[j]), int(j[1]), int(j[0]) + 1)
    ratio, off, ell = best
    run = np.zeros(N_MINUTES, dtype=bool)
    run[off:off + ell] = True
    return run, float(ratio)


def detect_support(L: np.ndarray, obs: np.ndarray, cfg: SupportConfig,
                   Sinv: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    if cfg.criterion == "v3":
        return detect_support_v3(L, obs, cfg, Sinv)
    if cfg.criterion == "llr":
        return detect_support_llr(L, obs, cfg)
    raise ValueError(cfg.criterion)
