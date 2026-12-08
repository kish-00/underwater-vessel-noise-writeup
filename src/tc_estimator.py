"""Track C: the end-to-end per-window estimator (inference-only, per-window).

The target (`share_added_vessel`) is the fraction of the mixture's energy over
the observed cells that came from the controlled vessel-passage reference, so

    share = (sum of the mixture on the passage's minutes)
            - (sum of the background on those minutes)
            over (sum of the mixture over all observed cells).

The passage's minutes and its reference are not observed, so the estimator has
to recover three things from one 15-minute window:

  1. **where** the passage is (the support),
  2. **what** it looks like (the reference's spectrum), and
  3. **how much** of it there is (the level).

Everything here is a fixed per-window transformation of that window, which is
what `COMPLIANCE.md` R2 allows.  No parameter is estimated across windows, and
nothing is fitted on `Test.csv`.

Design decisions and the measurements behind them are in `R6_RUNLOG.md`
(E1-E6).  The short version:

* The background on the passage's minutes is the dominant error source
  (E3): an exact background would give a share RMSE of 0.0003, a modelled one
  0.019-0.077 depending on the estimator.
* A **free** per-band channel in the passage fit absorbs the background
  model's spectral-shape error and costs about a factor of two in RMSE
  (E4), so the channel has to be constrained - but a channel that is too
  rigid loses the reference's identity, which is what lets the fit reject the
  background error in the first place.
* The support selection is inherited unchanged from the SBD v3 estimator
  (`src/phase3_baseline.py:estimate_v3`), which was the best support rule
  measured on the labelled simulator (E6: exact-support rate 0.30, Jaccard
  0.63; every alternative tried - a rank-one / GLRT scan, a template search,
  a local-contrast threshold - was worse).
* What Track C changes is the *magnitude*: instead of inverting the raw
  excess, the passage is fitted with the template bank, which makes the fit
  reject the background model's spectral-shape error.  On the labelled
  simulator this raises the raw estimate's correlation with the truth from
  0.79 to 0.87 at the same RMSE.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_baseline import local_linear_baseline  # noqa: E402
from tc_matcher import fit_separable_batch  # noqa: E402

N_MINUTES = 15
N_BANDS = 25


@dataclass
class TCConfig:
    """Every knob is a train-side constant; see `R6_RUNLOG.md` for the sweeps."""

    # --- support selection (inherited from SBD v3) ---------------------------
    guard: int = 1                # the Mahalanobis guard band, in minutes
    lengths: tuple[int, ...] = (2, 3)
    min_obs_minutes: int = 4

    # --- background model ----------------------------------------------------
    background: str = "local_linear"

    # --- passage fit ---------------------------------------------------------
    channel: str = "free"         # "free" | "smooth" | "ridge" | "identity"
    ridge: float = 0.0
    smooth_degree: int = 3
    floor_db: float = -20.0

    # --- template selection --------------------------------------------------
    template: str = "best"         # "best" | "mean" | "generic"
    top_k: int = 5                 # for template="mean"

    def label(self) -> str:
        return (f"v3_{self.background}_{self.channel}"
                f"{self.ridge:g}{self.smooth_degree if self.channel == 'smooth' else ''}"
                f"_{self.template}{self.top_k if self.template == 'mean' else ''}")


def clip_spectra(bank: dict) -> np.ndarray:
    """(n_clips, 25) mean linear spectrum of every clip in the template bank.

    A clip's *mean* spectrum is what the passage's spectrum is built from: the
    organisers varied the time trajectory, the per-band channel and the energy,
    but the reference's overall spectral shape is the clip's.
    """
    out = []
    for clip in sorted(bank):
        lin = bank[clip]["lin"]
        s = lin.mean(axis=0)
        tot = float(s.sum())
        out.append(s / tot if tot > 0 else s)
    return np.array(out) if out else np.zeros((0, N_BANDS))


def generic_spectrum(spectra: np.ndarray) -> np.ndarray:
    """The bank's average spectrum, used when no clip is selected."""
    if len(spectra) == 0:
        return np.ones(N_BANDS) / N_BANDS
    s = spectra.mean(axis=0)
    tot = float(s.sum())
    return s / tot if tot > 0 else s


def select_support_v3(L: np.ndarray, obs: np.ndarray, Sinv: np.ndarray | None,
                      cfg: TCConfig) -> tuple[np.ndarray, float]:
    """The SBD v3 support rule: whitened block ratio near the Mahalanobis peak.

    Returns (run mask, the block ratio).  This is the rule that measured best
    on the labelled simulator, so Track C inherits it unchanged.
    """
    from v13_inversion import block_scores, window_stats

    med, scl = window_stats(L, obs)
    _scores, ratios = block_scores(L, obs, med, scl)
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
        idx = np.unravel_index(int(np.argmax(np.where(np.isfinite(ratios), ratios, -np.inf))),
                               ratios.shape)
        best = (float(ratios[idx]), int(idx[1]), int(idx[0]) + 1)
    ratio, off, ell = best
    run = np.zeros(N_MINUTES, dtype=bool)
    run[off:off + ell] = True
    return run, float(ratio)


def estimate_window(W_db: np.ndarray, obs: np.ndarray, cfg: TCConfig,
                    spectra: np.ndarray | None = None,
                    generic: np.ndarray | None = None,
                    Sinv: np.ndarray | None = None) -> tuple[float, float, dict]:
    """Return (share, block ratio, info) for one window.

    `W_db` is (15, 25) in dB with NaN for missing cells; `obs` is the (15,)
    boolean minute mask.
    """
    obs = np.asarray(obs, dtype=bool)
    info: dict = {"n_obs": int(obs.sum())}
    if obs.sum() < cfg.min_obs_minutes:
        info["status"] = "too_few_minutes"
        return 0.0, 0.0, info

    L = np.where(obs[:, None], np.power(10.0, W_db / 10.0), 0.0)
    total = float(L[obs].sum())

    # --- 1. where is the passage? -------------------------------------------
    run, ratio = select_support_v3(L, obs, Sinv, cfg)
    info.update({"run_len": int(run.sum()), "ratio": float(ratio)})
    if not run.any():
        info["status"] = "no_support"
        return 0.0, float(ratio), info

    # --- 2. the background on the passage's minutes --------------------------
    if cfg.background == "local_linear":
        B = local_linear_baseline(L, obs, run)
    else:
        raise ValueError(f"unknown background model {cfg.background!r}")
    E = L[run] - B[run]

    # --- 3. what does the reference look like, and how much is there? -------
    if cfg.template == "generic" or spectra is None or len(spectra) == 0:
        cand_spectra = generic.reshape(1, -1) if generic is not None \
            else np.ones((1, N_BANDS)) / N_BANDS
    else:
        cand_spectra = spectra

    Tc = np.repeat(cand_spectra[:, None, :], int(run.sum()), axis=1)
    batch = fit_separable_batch(E, Tc, channel=cfg.channel, ridge=cfg.ridge,
                                smooth_degree=cfg.smooth_degree, floor_db=cfg.floor_db)
    order = np.argsort(batch["resid"])

    if cfg.template == "mean":
        k = min(cfg.top_k, len(batch["resid"]))
        sel = order[:k]
        added = batch["added"][sel].mean(axis=0)
        resid = float(batch["resid"][sel].mean())
    else:
        j = int(order[0])
        added = batch["added"][j]
        resid = float(batch["resid"][j])

    # --- 4. the share, in the organisers' definition ------------------------
    added_full = np.zeros((N_MINUTES, N_BANDS))
    added_full[run] = np.maximum(added, 0.0)
    share = float(np.clip(added_full.sum() / max(total, 1e-300), 0.0, 1.0))

    info.update({"status": "ok", "resid": resid,
                 "clip_rank": int(order[0]), "n_candidates": len(batch["resid"])})
    return share, float(ratio), info


def predict_batch(W: np.ndarray, obs: np.ndarray, cfg: TCConfig,
                  spectra: np.ndarray | None = None,
                  Sinv: np.ndarray | None = None) -> dict:
    """Driver over many windows. `W` (n,15,25) dB, `obs` (n,15) bool."""
    generic = generic_spectrum(spectra) if spectra is not None else None
    n = len(W)
    share = np.zeros(n)
    ratio = np.zeros(n)
    run_len = np.zeros(n, dtype=int)
    for i in range(n):
        sh, rt, info = estimate_window(W[i], obs[i], cfg, spectra, generic, Sinv)
        share[i], ratio[i] = sh, rt
        run_len[i] = int(info.get("run_len", 0))
    return {"share": share, "ratio": ratio, "run_len": run_len}
