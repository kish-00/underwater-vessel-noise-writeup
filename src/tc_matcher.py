"""Track C: passage-reference template matching - the intended route, rebuilt.

Why this module exists
----------------------
The organisers state that every scored window is

    mixture = real South African background + controlled vessel-passage reference

and that the reference target is the added reference energy over the total
mixture energy, in linear units, over the observed minute-band cells. The
starter notebook documents how the reference was built: VTUAD passage audio ->
minute-level third-octave band summaries -> "time trajectories, relative acoustic
channel and energy were varied" -> added to a measured SA background.

So the target is recoverable if the passage reference can be identified. That is
the route this module implements. The previous attempt
(`src/phase3_template_fit.py`, 2026-12-01) reported "correct clip recovered
0/120" and the template route was closed - but that experiment never enumerated
the candidate space:

  * it fitted the whole 15-minute window (`k = 15`) against a clip slice, then
    enumerated `j0 in range(0, len(clip) - k + 1)`. The bank is 509 clips with a
    median of 3 minutes per clip and only 7 clips with >= 15 minutes, so ~98.6 %
    of the bank was never a candidate and those 7 were tested at one alignment;
  * no window offset was enumerated - the template was always aligned to window
    minute 0 with the excess zeroed outside a pre-imposed support run;
  * the 2-second frame bank needed for sub-minute placement was never built.

Model
-----
Per window, on the support minutes (the minutes the reference occupies):

    M[m,b] = B[m,b] + g[b] * a[m] * T[m,b]

  M   observed mixture, linear energy
  B   background, estimated per band (the real recording)
  T   passage-reference template in window coordinates, from the VTUAD bank
  g   relative acoustic channel, one gain per band
  a   time trajectory, one gain per minute

`g` and `a` enter multiplicatively, so with both free the fit is a separable
rank-1 fit of the excess onto the template: the *spectral* shape of the
reference is what identifies the clip, the *temporal* shape is what identifies
the placement, and the product `g * a * T` is the added energy the target asks
for. Each factor has a closed-form update, so the fit alternates:

    a[m] = <E[m,:], g*T[m,:]> / ||g*T[m,:]||^2
    g[b] = <E[:,b], a*T[:,b]> / ||a*T[:,b]||^2

with non-negativity projected on each update (a physical gain cannot be
negative).

Nothing here reads `Test.csv` except through the per-window interface in
`tc_submit.py`; no quantity is fitted across windows (R1, R2) and no
leaderboard value enters any constant (R3).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uvn_common import BAND_CENTRES, N_BANDS, N_MINUTES  # noqa: E402

BANK_MINUTE = Path("Data/vtuad_bank_minute.parquet")

# log10 of the band centres, centred and scaled: the basis for a smooth channel
_LOGF = np.log10(BAND_CENTRES)
LOGF_X = (_LOGF - _LOGF.mean()) / (_LOGF.max() - _LOGF.min())


# ---------------------------------------------------------------------------
# bank
# ---------------------------------------------------------------------------
def load_bank(path: str | Path = BANK_MINUTE) -> dict:
    """Minute-resolution template bank.

    Returns {clip: {"class": str, "lin": (n_minutes, 25) float64}}. `lin` is
    linear energy, the representation the target is defined in.
    """
    b = pd.read_parquet(path)
    cols = [f"TOL_{c}" for c in BAND_CENTRES]
    clips: dict = {}
    for (clip, cls), g in b.groupby(["clip", "class"], sort=False):
        g = g.sort_values("minute_idx")
        db = g[cols].to_numpy(dtype=np.float64)
        clips[str(clip)] = {"class": str(cls), "lin": np.power(10.0, db / 10.0)}
    return clips


# ---------------------------------------------------------------------------
# templates
# ---------------------------------------------------------------------------
def warp_template(seg: np.ndarray, new_duration: int) -> np.ndarray:
    """Resample a source segment onto `new_duration` minutes.

    This is the minute-axis resampling the simulator uses
    (`src/sim_faithful_v3.py:warp_passage`): each band is linearly interpolated
    between the source minutes onto a uniform grid spanning the same range.
    """
    duration = seg.shape[0]
    if new_duration == duration:
        return seg.copy()
    src_x = np.arange(duration, dtype=np.float64)
    dst_x = np.linspace(0.0, duration - 1.0, new_duration)
    out = np.empty((new_duration, seg.shape[1]), dtype=np.float64)
    for b in range(seg.shape[1]):
        out[:, b] = np.interp(dst_x, src_x, seg[:, b])
    return out


def resample_nearest(seg: np.ndarray, new_duration: int) -> np.ndarray:
    """Resample a source segment without interpolation (nearest source minute).

    Used as the "no time-axis resampling" control for the template.
    """
    duration = seg.shape[0]
    if new_duration == duration:
        return seg.copy()
    idx = np.rint(np.linspace(0.0, duration - 1.0, new_duration)).astype(int)
    return seg[idx]



def channel_basis(degree: int) -> np.ndarray:
    """(degree+1, 25) polynomial basis in the normalised log-frequency."""
    return np.vander(LOGF_X, degree + 1, increasing=True).T


def project_smooth(g: np.ndarray, degree: int) -> np.ndarray:
    """Project a free per-band gain onto a smooth polynomial in log-frequency.

    The organisers applied a "relative acoustic channel"; a free 25-band gain
    can fit any spectrum, so it destroys the clip identity that makes the
    template route work. Shrinking the fitted channel towards a smooth
    polynomial keeps the physical structure of a transmission path while still
    absorbing its level.
    """
    basis = channel_basis(degree).T                 # (25, degree+1)
    coef, *_ = np.linalg.lstsq(basis, np.log10(np.maximum(g, 1e-300)), rcond=None)
    smooth = basis @ coef
    return np.power(10.0, smooth)


# ---------------------------------------------------------------------------
# the separable fit
# ---------------------------------------------------------------------------
def fit_separable(E: np.ndarray, T: np.ndarray, iters: int = 12,
                  channel: str = "free", smooth_degree: int = 3,
                  nonnegative: bool = True, ridge: float = 0.0,
                  weights: np.ndarray | None = None,
                  floor_db: float = -20.0) -> dict:
    """Fit `E[m,b] ~= a[m] * g[b] * T[m,b]` by alternating closed-form updates.

    E (L,25) excess (mixture minus baseline) on the support cells, linear.
    T (L,25) template, linear.

    What the diagnostics forced (see `R6_RUNLOG.md`, E3/E4):

    * **Scale fixing.** `a` (per minute) and `g` (per band) are only
      identified up to a common factor, so the template is normalised
      (`mean(T) -> 1`) and the channel is normalised by its *energy-weighted*
      mean. A plain geometric-mean normalisation is unstable: when one band is
      floored, the geometric mean collapses and every other band's gain is
      inflated by tens of dB.
    * **Best-iterate tracking.** Alternating least squares is not monotone, so
      the iterate with the smallest residual is kept rather than the last one.
    * **A floor in dB, not in machine epsilon.** The excess is *negative* in
      bands where the background estimate overshoots. Clipping the gain at
      1e-12 turned those bands into -120 dB spikes that wrecked the fit;
      `floor_db` keeps them finite and lets the ridge shrink them instead.
    * **Band weights.** The excess's error is dominated by the background
      model's error, which differs per band. `weights` (inverse variance) lets
      the fit ignore the bands where the passage is not identifiable instead of
      letting the channel chase noise there.
    * **Projected / ridged channel.** A free 25-band channel can reproduce
      *any* spectrum, so it silently absorbs the background-estimation error and
      the template stops contributing anything to the magnitude. `channel`
      selects how much freedom the channel gets:
        "free"    - one gain per band (25 dof)
        "smooth"  - free gains projected onto a polynomial in log-frequency
        "ridge"   - free gains shrunk towards 1 in log space by `ridge`
        "identity" - no channel at all; only the per-minute trajectory is fitted
    """
    E = np.asarray(E, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    L = E.shape[0]
    if L == 0:
        return {"a": np.zeros(0), "g": np.ones(N_BANDS), "added": np.zeros_like(E),
                "resid": np.inf, "rel_resid": np.inf}

    tscale = float(np.mean(T))
    if not np.isfinite(tscale) or tscale <= 0:
        return {"a": np.zeros(L), "g": np.ones(N_BANDS), "added": np.zeros_like(E),
                "resid": np.inf, "rel_resid": np.inf}
    Tn = T / tscale

    if weights is None:
        w = np.ones(N_BANDS)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        if w.sum() <= 0:
            w = np.ones(N_BANDS)
    wb = w[None, :]                                   # (1,25)

    # the energy-weighted normalisation of the channel
    tbar = Tn.sum(axis=0)                            # (25,)
    tbar_sum = float(tbar.sum())

    a = np.ones(L)
    g = np.ones(N_BANDS)
    best = (np.inf, a.copy(), g.copy())
    for _ in range(max(iters, 1)):
        # --- update the per-minute trajectory, given g -------------------------
        GT = g[None, :] * Tn                                  # (L,25)
        num = np.einsum("mb,mb->m", E * wb, GT)
        den = np.einsum("mb,mb->m", GT * wb, GT)
        a_new = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
        if nonnegative:
            a_new = np.maximum(a_new, 0.0)
        # --- update the channel, given a --------------------------------------
        AT = a_new[:, None] * Tn                             # (L,25)
        num = np.einsum("mb,mb->b", E * AT * wb, AT)
        den = np.einsum("mb,mb->b", AT * AT * wb, AT)
        g_new = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
        if nonnegative:
            g_new = np.maximum(g_new, 10.0 ** (floor_db / 10.0))
        if channel == "identity":
            g_new = np.ones(N_BANDS)
        elif channel == "smooth":
            g_new = project_smooth(g_new, smooth_degree)
        elif channel == "ridge" and ridge > 0:
            g_new = np.power(10.0, (1.0 - ridge) * np.log10(g_new))
        # scale fixing: the energy-weighted mean of the channel is 1.
        # This has to come *after* the shrinkage, otherwise the shrunk channel
        # keeps the unshrunk normalisation and the level is biased.
        if tbar_sum > 0:
            norm = float((g_new * tbar).sum() / tbar_sum)
            if norm > 0:
                g_new = g_new / norm
        a, g = a_new, g_new

        resid = float(np.linalg.norm(np.sqrt(wb) * (E - a[:, None] * g[None, :] * Tn)))
        if resid < best[0]:
            best = (resid, a.copy(), g.copy())

    _, a, g = best
    # The gains are calibrated to the *normalised* template, so the added
    # energy is read back in the same units: a*g*Tn == (a/tscale)*g*T.
    added = a[:, None] * g[None, :] * Tn
    resid = float(np.linalg.norm(E - added))
    denom = float(np.linalg.norm(E))
    return {"a": a, "g": g, "added": added, "resid": resid,
            "rel_resid": resid / max(denom, 1e-300)}


def fit_separable_batch(E: np.ndarray, T: np.ndarray, iters: int = 8,
                        channel: str = "free", smooth_degree: int = 3,
                        ridge: float = 0.0, floor_db: float = -20.0,
                        weights: np.ndarray | None = None) -> dict:
    """Fit `E[m,b] ~= a[c,m] * g[c,b] * T[c,m,b]` for many templates at once.

    `T` is (C, L, 25): one candidate template per row of the batch. This is
    the same alternating fit as `fit_separable`, vectorised over the candidate
    axis, so matching against all 509 clips of the bank costs one pass instead
    of 509.

    Returns {"a": (C,L), "g": (C,25), "added": (C,L,25), "resid": (C,)}.
    """
    E = np.asarray(E, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    C, L, B = T.shape
    if L == 0:
        return {"a": np.zeros((C, 0)), "g": np.ones((C, B)),
                "added": np.zeros((C, L, B)), "resid": np.full(C, np.inf)}

    tscale = T.mean(axis=(1, 2), keepdims=True)             # (C,1,1)
    bad = ~np.isfinite(tscale) | (tscale <= 0)
    tscale = np.where(bad, 1.0, tscale)
    Tn = T / tscale

    if weights is None:
        w = np.ones(B)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        if w.sum() <= 0:
            w = np.ones(B)
    wb = w[None, None, :]
    Ew = E * w                                               # (L,B)

    tbar = Tn.sum(axis=1)                                   # (C,B)
    tbar_sum = tbar.sum(axis=1)                             # (C,)

    a = np.ones((C, L))
    g = np.ones((C, B))
    best_resid = np.full(C, np.inf)
    best_a = a.copy()
    best_g = g.copy()
    for _ in range(max(iters, 1)):
        GT = g[:, None, :] * Tn                              # (C,L,B)
        num = np.einsum("mb,cmb->cm", Ew, GT)
        den = np.einsum("cmb,cmb->cm", GT * wb, GT)
        a_new = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
        a_new = np.maximum(a_new, 0.0)

        AT = a_new[:, :, None] * Tn                          # (C,L,B)
        num = np.einsum("mb,cmb->cb", Ew, AT)
        den = np.einsum("cmb,cmb->cb", AT * wb, AT)
        g_new = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
        g_new = np.maximum(g_new, 10.0 ** (floor_db / 10.0))

        if channel == "identity":
            g_new = np.ones((C, B))
        elif channel == "smooth":
            g_new = np.stack([project_smooth(g_new[c], smooth_degree)
                               for c in range(C)])
        elif channel == "ridge" and ridge > 0:
            g_new = np.power(10.0, (1.0 - ridge) * np.log10(g_new))
        norm = (g_new * tbar).sum(axis=1) / np.maximum(tbar_sum, 1e-300)
        g_new = g_new / np.where(norm > 0, norm, 1.0)[:, None]
        a, g = a_new, g_new

        resid = np.linalg.norm(np.sqrt(wb) * (E[None, :, :] - a[:, :, None] * g[:, None, :] * Tn),
                               axis=(1, 2))
        better = resid < best_resid
        best_resid = np.where(better, resid, best_resid)
        best_a = np.where(better[:, None], a, best_a)
        best_g = np.where(better[:, None], g, best_g)

    added = best_a[:, :, None] * best_g[:, None, :] * Tn
    return {"a": best_a, "g": best_g, "added": added, "resid": best_resid}


def share_from_fit(added: np.ndarray, M: np.ndarray, obs: np.ndarray) -> float:
    """The organisers' target definition, with no fitted constant.

    `added` is the fitted added energy on the support minutes (L,25);
    `M` the observed mixture (15,25) in linear energy; `obs` the (15,) minute
    mask. Both sums use the same observed minute-band cells.
    """
    total = float(np.nansum(np.where(obs[:, None], M, np.nan)))
    return float(np.clip(added.sum() / max(total, 1e-300), 0.0, 1.0))


# ---------------------------------------------------------------------------
# candidate space
# ---------------------------------------------------------------------------
def candidate_templates(bank: dict, lengths=(1, 2, 3, 4, 5, 6),
                        stretches=(1.0,)) -> list:
    """Enumerate (clip, source_start, source_duration, new_duration, template).

    `stretches` is the set of minute-axis time stretches to enumerate. A
    stretch s maps a source segment of `duration` minutes onto
    `round(duration / s)` minutes, exactly as the simulator does.
    """
    out = []
    for clip, entry in sorted(bank.items()):
        n_src = entry["lin"].shape[0]
        for duration in lengths:
            if duration > n_src:
                continue
            for start in range(0, n_src - duration + 1):
                seg = entry["lin"][start:start + duration]
                for stretch in stretches:
                    new_d = int(np.clip(round(duration / stretch), 1, N_MINUTES))
                    T = warp_template(seg, new_d)
                    out.append({"clip": clip, "class": entry["class"], "start": start,
                                "duration": duration, "new_duration": new_d,
                                "stretch": float(stretch), "T": T})
    return out


def fit_candidate(E: np.ndarray, T: np.ndarray, channel: str = "free",
                  iters: int = 8, smooth_degree: int = 3) -> dict:
    """Fit one candidate and score it by the relative residual on the support."""
    fit = fit_separable(E, T, iters=iters, channel=channel,
                        smooth_degree=smooth_degree)
    return fit


def screen_candidates(E: np.ndarray, cands: list, channel: str = "free",
                      iters: int = 4, smooth_degree: int = 3) -> np.ndarray:
    """Relative residual of every candidate on the same excess block.

    Returns an array aligned with `cands`. Used to rank the candidate space
    before the expensive refinement.
    """
    out = np.empty(len(cands), dtype=np.float64)
    for i, c in enumerate(cands):
        out[i] = fit_candidate(E, c["T"], channel=channel, iters=iters,
                               smooth_degree=smooth_degree)["rel_resid"]
    return out
