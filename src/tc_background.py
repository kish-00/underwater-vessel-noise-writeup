"""Track C: robust background models and two ways of forming the share.

The organisers' target is an energy fraction:

    share = sum_obs(V) / sum_obs(M),      M = B + V

which can be formed in two algebraically equivalent ways:

  * "excess":  share = sum_obs(max(M - B, 0)) / sum_obs(M)
  * "balance": share = 1 - sum_obs(B) / sum_obs(M)

The excess form needs a *hard* support: the vessel's minutes must be known so
that the background model is not fitted through them.  The balance form does
not - the background model can be fitted robustly over the whole window, with
the vessel's minutes downweighted instead of excluded.

That difference matters because the support is the dominant error term on the
labelled simulator (support oracle: 0.119 -> 0.066 RMSE).  A robust fit that
never has to name the vessel's minutes trades a small bias for a much smaller
variance.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

N_MINUTES = 15
N_BANDS = 25
MINUTE = np.arange(N_MINUTES, dtype=np.float64)


def _weighted_local_linear(Y: np.ndarray, use: np.ndarray, w: np.ndarray,
                           span: int = 6, h: float = 2.5) -> np.ndarray:
    """Local linear fit of `Y` (15,25) in dB, per target minute.

    `use` marks the minutes that may be used; `w` is their weight.  The fit
    is evaluated at every target minute, with the slope shrunk when the target
    is far from the fitted centroid (extrapolation is biased).
    """
    d = MINUTE[:, None] - MINUTE[None, :]
    Wg = np.exp(-0.5 * (d / h) ** 2)
    W = np.where((np.abs(d) <= span) & use[None, :], Wg * w[None, :], 0.0)
    Sw = W.sum(axis=1)
    mean_m = (W * MINUTE[None, :]).sum(axis=1) / np.maximum(Sw, 1e-300)
    mc = MINUTE[None, :] - mean_m[:, None]
    Sxx = np.einsum("tm,tm->t", W, mc ** 2)
    Syw = np.einsum("tm,mb->tb", W, Y)
    Smy = np.einsum("tm,tm,mb->tb", W, mc, Y)
    ok = (Sw >= 3) & (Sxx > 1e-9)
    fit_db = np.zeros((N_MINUTES, N_BANDS))
    fit_db[ok] = Syw[ok] / Sw[ok][:, None]
    slope = np.zeros((N_MINUTES, N_BANDS))
    slope[ok] = Smy[ok] / Sxx[ok][:, None]
    delta = np.where(ok, MINUTE - mean_m, 0.0)
    slack = np.clip(np.abs(delta) - 1.0, 0.0, None)
    shrink = np.where(np.abs(delta) <= 1.0, 1.0, np.exp(-0.5 * (slack / 1.5) ** 2))
    pred_db = fit_db + slope * (shrink * delta)[:, None]
    return pred_db, ok


def robust_local_linear(L: np.ndarray, obs: np.ndarray, span: int = 6,
                        h: float = 2.5, n_iter: int = 3,
                        c: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """A local linear background model that downweights the vessel's minutes.

    The minutes whose level sits far *above* the local fit get a smaller
    weight (an asymmetric robust loss), so the vessel is not fitted through.
    Returns (B in linear energy (15,25), the minute weights (15,)).

    `c` is the cut-off in robust sigmas: a minute more than `c` robust
    deviations above the local fit is downweighted.
    """
    Y = 10.0 * np.log10(np.maximum(np.where(obs[:, None], L, np.nan), 1e-300))
    use = obs.copy()
    w = np.ones(N_MINUTES)
    pred_db = np.zeros((N_MINUTES, N_BANDS))
    for _ in range(max(n_iter, 1)):
        pred_db, ok = _weighted_local_linear(np.where(np.isfinite(Y), Y, 0.0),
                                             use & np.isfinite(Y).all(axis=1),
                                             w)
        resid = Y - pred_db
        # robust scale from the lower half of the residuals (the vessel only
        # pushes a minute up, so the lower half is the clean one)
        scale = np.zeros(N_BANDS)
        for b in range(N_BANDS):
            r = resid[:, b][np.isfinite(resid[:, b])]
            if r.size < 4:
                scale[b] = 1.0
                continue
            med = np.median(r)
            mad = np.median(np.abs(r - med))
            scale[b] = max(1.4826 * mad, 0.1)
        z = (resid - np.median(resid, axis=0)[None, :]) / scale[None, :]
        up = np.nanmax(np.where(np.isfinite(z), z, 0.0), axis=1)
        w_new = np.ones(N_MINUTES)
        over = up > c
        w_new[over] = 1.0 / (1.0 + (up[over] / c) ** 2)
        w = w_new
    B = 10.0 ** (pred_db / 10.0)
    return B, w


def share_excess(L: np.ndarray, obs: np.ndarray, B: np.ndarray) -> float:
    """share = sum_obs(max(M - B, 0)) / sum_obs(M)."""
    total = float(L[obs].sum())
    if total <= 0:
        return 0.0
    exc = np.where(obs[:, None], np.maximum(L - B, 0.0), 0.0)
    return float(exc.sum() / total)


def share_balance(L: np.ndarray, obs: np.ndarray, B: np.ndarray) -> float:
    """share = 1 - sum_obs(B) / sum_obs(M)."""
    total = float(L[obs].sum())
    if total <= 0:
        return 0.0
    return float(np.clip(1.0 - B[obs].sum() / total, 0.0, 1.0))
