"""Track C, experiment E1: the oracle-template ceiling.

Question
--------
If the passage reference were identified *perfectly* - the right clip, the right
source minutes, the right placement - how accurately could the share be
recovered from the window? This is the ceiling of the template route, and it is
the experiment that was never run: the 2026-12-01 attempt reported "correct clip
recovered 0/120" because it never enumerated the candidate space (see
`src/tc_matcher.py`).

Method
------
On the labelled simulator (`Data/phase1/sim_v3`) the reference of every positive
row is known exactly (`clip`, `source_start`, `source_duration_min`,
`new_duration_min`, `offset_min` in the JSONL sidecars). For each positive row:

  1. build the template the simulator actually used (source segment resampled
     onto `new_duration_min` minutes, in linear energy);
  2. estimate the background from the observed minutes *outside* the true
     support (per-band local linear fit) - and, separately, use the simulator's
     true background as an oracle;
  3. fit `excess ~= a[m] * g[b] * T[m,b]` on the support cells;
  4. report the share under the organisers' definition.

Variants isolate each modelling choice:

  background : inferred (local linear fit) | oracle (true background)
  template   : warped (the simulator's resampling) | unwarped (source minutes)
  channel    : free (25 gains) | smooth3 | smooth5 | identity

Reference points in the same table:

  inversion-oracle : support oracle + local linear baseline + excess inversion
                     (the SBD magnitude step with a perfect support)
  quantisation     : share computed from the exported (0.1 dB) values, i.e.
                     the label a perfect solver of the *exported* data sees

Usage:
  python3 src/tc_eval.py e1 [--n 120] [--sim Data/phase1/sim_v3]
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
from tc_matcher import (  # noqa: E402
    fit_separable,
    load_bank,
    resample_nearest,
    share_from_fit,
    warp_template,
)

N_MINUTES = 15
N_BANDS = 25


def load_sim(sim_dir: str | Path):
    """Load the simulator parts and their JSONL sidecars, in order."""
    sim_dir = Path(sim_dir)
    X, mask, support, share_obs, share_q, B_true, V_true = [], [], [], [], [], [], []
    meta = []
    for part in sorted(sim_dir.glob("part_*.npz")):
        d = np.load(part)
        X.append(d["X_obs"])
        mask.append(d["mask"])
        support.append(d["support"])
        share_obs.append(d["share_observed"])
        share_q.append(d["share_quantized"])
        B_true.append(d["B_lin"])
        V_true.append(d["V_lin"])
        side = part.with_suffix(".jsonl")
        for line in side.read_text().splitlines():
            if line.strip():
                meta.append(json.loads(line))
    return {
        "X": np.concatenate(X), "mask": np.concatenate(mask),
        "support": np.concatenate(support), "share_obs": np.concatenate(share_obs),
        "share_q": np.concatenate(share_q), "B": np.concatenate(B_true),
        "V": np.concatenate(V_true), "meta": meta,
    }


def rows_for(sim: dict, strata=("core", "stress", "ambient_ref")):
    out = []
    for i, m in enumerate(sim["meta"]):
        if m.get("stratum") in strata and m.get("clip"):
            out.append(i)
    return out


def true_template(meta: dict, bank: dict, warped: bool = True) -> np.ndarray:
    """The template the simulator used, in window coordinates.

    The simulator places the warped passage at `offset_min` inside the
    15-minute window, so the template is returned as a full (15, 25) array with
    zeros outside the passage's support.
    """
    entry = bank[meta["clip"]]
    start = int(meta["source_start"])
    dur = int(meta["source_duration_min"])
    seg = entry["lin"][start:start + dur]
    new_d = int(meta["new_duration_min"])
    offset = int(meta["offset_min"])
    body = warp_template(seg, new_d) if warped else resample_nearest(seg, new_d)
    out = np.zeros((N_MINUTES, N_BANDS), dtype=np.float64)
    out[offset:offset + body.shape[0]] = body
    return out


def parse_channel(spec: str):
    """Map a variant label to (channel mode, ridge strength)."""
    if spec.startswith("ridge"):
        return "ridge", float(spec[5:]) if len(spec) > 5 else 0.5
    if spec.startswith("smooth"):
        return "smooth", int(spec[6:]) if len(spec) > 6 else 3
    return spec, 0.0


def fit_one(sim: dict, i: int, bank: dict, background: str, template: str,
            channel_spec: str) -> float:
    """Return the fitted share for one positive simulator row."""
    X = sim["X"][i].astype(np.float64)
    obs = sim["mask"][i]
    sup = sim["support"][i]
    M = np.power(10.0, X / 10.0)

    if background == "oracle":
        B = sim["B"][i].astype(np.float64)
    else:
        B = local_linear_baseline(np.where(np.isfinite(M), M, 0.0), obs, sup)

    T = true_template(sim["meta"][i], bank, warped=(template == "warped"))
    # keep only the support minutes that are observed
    sup_idx = np.where(sup)[0]
    keep = obs[sup_idx]
    if keep.sum() == 0:
        return float("nan")
    use = np.where(keep)[0]
    # Restrict the excess, the template and the written-back placement to the
    # same observed support minutes. Carrying every support minute left `E` one
    # row longer than `Tsel` whenever the export's whole-minute mask fell inside
    # the passage, and the fitter then failed with an einsum shape mismatch
    # (9,25) vs (8,25); on a fully observed support `use` is arange(L), so this
    # indexing is exactly the original one and the sim_v3 replay is unchanged.
    rows = sup_idx[use]
    E = M[rows] - B[rows]
    Tsel = T[use] if T.shape[0] == N_MINUTES else T[use]
    mode, ridge = parse_channel(channel_spec)
    fit = fit_separable(E, Tsel, channel=mode, ridge=ridge)
    added = np.zeros((N_MINUTES, N_BANDS))
    added[rows] = fit["added"]
    return share_from_fit(added, M, obs)


def inversion_oracle(sim: dict, i: int, background: str = "inferred") -> float:
    """Support oracle + baseline + plain excess inversion (no template).

    With `background="oracle"` this is the ceiling of the whole task: the
    background is exact, so the excess is the added reference up to the
    export's 0.1 dB quantisation, and the share follows from the organisers'
    definition.
    """
    X = sim["X"][i].astype(np.float64)
    obs = sim["mask"][i]
    sup = sim["support"][i]
    M = np.power(10.0, X / 10.0)
    if background == "oracle":
        B = sim["B"][i].astype(np.float64)
    else:
        B = local_linear_baseline(np.where(np.isfinite(M), M, 0.0), obs, sup)
    exc = np.where(sup[:, None], np.maximum(M - B, 0.0), 0.0)
    total = float(np.nansum(np.where(obs[:, None], M, np.nan)))
    return float(np.clip(exc.sum() / max(total, 1e-300), 0.0, 1.0))


def rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    ok = np.isfinite(pred) & np.isfinite(truth)
    if not ok.any():
        return float("nan")
    return float(np.sqrt(np.mean((pred[ok] - truth[ok]) ** 2)))


# ---------------------------------------------------------------------------
# E3: how far can the background on the passage's minutes be predicted?
# ---------------------------------------------------------------------------

def profile_level_background(M: np.ndarray, obs: np.ndarray, sup: np.ndarray,
                            time_model: str = "linear") -> np.ndarray:
    """Background as (smooth time level) x (fixed spectral profile).

    A real recording's *spectrum* is far more stable across a 15-minute window
    than its *level* is. Splitting the background into a per-band profile
    (estimated from the minutes outside the passage) and a per-minute level
    (interpolated in time) therefore predicts the background's band shape much
    better than a per-band linear fit does.

    That matters because a free per-band channel in the passage fit can only
    absorb *shape* errors: a level error is shared by all bands and cancels in
    the shape ratio, so it does not distort the passage's spectral shape.

    `time_model`:
      linear - one straight line through the per-minute levels of the
               non-support observed minutes (extrapolated to the support)
      const  - the median level of those minutes
      nearest- the level of the nearest non-support minute
    """
    Y = 10.0 * np.log10(np.maximum(M, 1e-300))
    use = obs & (~sup)
    if use.sum() == 0:
        return np.full_like(M, np.nan)

    prof = np.nanmedian(np.where(use[:, None], Y, np.nan), axis=0)   # (25,)
    lev = np.full(N_MINUTES, np.nan)
    for m in np.where(use)[0]:
        lev[m] = float(np.median(Y[m] - prof))
    good = np.where(np.isfinite(lev))[0]
    t = np.arange(N_MINUTES, dtype=np.float64)

    if time_model == "const":
        lev_hat = np.full(N_MINUTES, float(np.median(lev[good])))
    elif time_model == "nearest":
        lev_hat = np.array([lev[good[np.argmin(np.abs(good - m))]] for m in range(N_MINUTES)])
    else:
        if good.size == 1:
            lev_hat = np.full(N_MINUTES, lev[good[0]])
        else:
            slope, intercept = np.polyfit(t[good], lev[good], 1)
            lev_hat = slope * t + intercept
    return np.power(10.0, (lev_hat[:, None] + prof[None, :]) / 10.0)


def background_model(M: np.ndarray, obs: np.ndarray, sup: np.ndarray,
                     model: str) -> np.ndarray:
    """Predict the background on *every* minute from the non-support minutes.

    `M` is the linear mixture (15,25); `obs` is the observed-cell mask;
    `sup` marks the minutes occupied by the passage. The non-support observed
    minutes are pure background, so they are the only legitimate evidence about
    the background's time course.

    Models:
      oracle       - the true background (E1's ceiling; not achievable)
      local_linear - the existing per-band weighted local linear fit
      global_linear- one straight line per band over all non-support minutes
      const        - the per-band median of the non-support minutes
      nearest      - the nearest non-support minute's value per band
      profile_*    - (smooth time level) x (fixed per-band profile)
    """
    if model == "oracle":
        raise ValueError("oracle background is supplied by the caller")

    if model.startswith("profile_"):
        return profile_level_background(M, obs, sup, time_model=model.split("_", 1)[1])

    use = obs & (~sup)
    out = np.full((N_MINUTES, N_BANDS), np.nan)
    t = np.arange(N_MINUTES, dtype=np.float64)

    if model == "local_linear":
        return local_linear_baseline(np.where(np.isfinite(M), M, 0.0), obs, sup)

    for b in range(N_BANDS):
        good = np.where(use)[0]
        if good.size == 0:
            continue
        y_db = 10.0 * np.log10(np.maximum(M[good, b], 1e-300))
        if model == "const":
            pred_db = np.full(N_MINUTES, float(np.median(y_db)))
        elif model == "nearest":
            pred_db = np.array([y_db[np.argmin(np.abs(good - m))] for m in range(N_MINUTES)])
        elif model == "global_linear":
            if good.size == 1:
                pred_db = np.full(N_MINUTES, y_db[0])
            else:
                slope, intercept = np.polyfit(t[good], y_db, 1)
                pred_db = slope * t + intercept
        else:
            raise ValueError(f"unknown background model {model!r}")
        out[:, b] = np.power(10.0, pred_db / 10.0)
    return out


def true_v_shape(sim: dict, i: int) -> np.ndarray:
    """The simulator's passage shape (linear), normalised to unit total.

    This includes the warp, the time envelope and the per-band channel, so it
    is the best possible template. Its overall scale is absorbed by the fit.
    """
    V = sim["V"][i].astype(np.float64)
    total = V.sum()
    if total <= 0:
        return np.zeros_like(V)
    return V / total


def e3_one(sim: dict, i: int, bank: dict, bg_model: str, estimator: str,
           template: str = "true") -> float:
    """Share estimate for one row under the E3 protocol.

    `estimator`:
      "excess"  - plain inversion of max(mixture - background, 0) on the support
      "template"- fit a single scale on the true passage shape and use it
      "fit"     - the usable estimator: alternating fit of a free per-minute
                  trajectory and a free per-band channel on the bank template
    """
    X = sim["X"][i].astype(np.float64)
    obs = sim["mask"][i]
    sup = sim["support"][i]
    M = np.power(10.0, X / 10.0)

    if bg_model == "oracle":
        B = sim["B"][i].astype(np.float64)
    else:
        B = background_model(M, obs, sup, bg_model)

    sup_idx = np.where(sup)[0]
    if sup_idx.size == 0:
        return float("nan")
    keep = obs[sup_idx]
    if not keep.any():
        return float("nan")
    sup_idx = sup_idx[keep]

    added = np.zeros((N_MINUTES, N_BANDS))
    if estimator == "excess":
        added[sup_idx] = np.maximum(M[sup_idx] - B[sup_idx], 0.0)
    elif estimator == "template":
        if template == "true":
            w = true_v_shape(sim, i)[sup_idx]
        else:
            w = true_template(sim["meta"][i], bank, warped=True)[sup_idx]
            w = w / max(w.sum(), 1e-300)
        E = M[sup_idx] - B[sup_idx]
        denom = float((w * w).sum())
        alpha = float((E * w).sum() / denom) if denom > 0 else 0.0
        added[sup_idx] = max(alpha, 0.0) * w
    elif estimator == "fit":
        T = true_template(sim["meta"][i], bank, warped=True)[sup_idx]
        E = M[sup_idx] - B[sup_idx]
        fit = fit_separable(E, T, channel="free")
        added[sup_idx] = fit["added"]
    else:
        raise ValueError(f"unknown estimator {estimator!r}")
    return share_from_fit(added, M, obs)


def e3_background_error(sim: dict, i: int, bg_model: str) -> float:
    """RMS dB error of the predicted background on the support minutes."""
    X = sim["X"][i].astype(np.float64)
    obs = sim["mask"][i]
    sup = sim["support"][i]
    M = np.power(10.0, X / 10.0)
    B_true = sim["B"][i].astype(np.float64)
    B_hat = (B_true if bg_model == "oracle"
             else background_model(M, obs, sup, bg_model))
    sel = sup[:, None] & obs[:, None]
    if not sel.any():
        return float("nan")
    sel = np.broadcast_to(sel, B_true.shape)
    a = 10.0 * np.log10(np.maximum(B_true[sel], 1e-300))
    b = 10.0 * np.log10(np.maximum(B_hat[sel], 1e-300))
    return float(np.sqrt(np.mean((a - b) ** 2)))


def run_e3(sim: dict, bank: dict, idx: list[int], out_dir: Path,
           sim_name: str) -> dict:
    """The background-model bound: perfect support, perfect template."""
    truth = sim["share_obs"][idx]
    rows = []
    bg_models = ["oracle", "local_linear", "global_linear", "const", "nearest",
                 "profile_linear", "profile_const", "profile_nearest"]
    for bg_model in bg_models:
        for estimator, template in [("excess", "true"), ("template", "true"),
                                    ("template", "bank"), ("fit", "bank")]:
            pred = np.array([e3_one(sim, i, bank, bg_model, estimator, template)
                             for i in idx])
            berr = np.array([e3_background_error(sim, i, bg_model) for i in idx])
            r = {
                "background": bg_model,
                "estimator": f"{estimator}:{template}" if estimator in ("template", "fit")
                            else estimator,
                "n": len(idx),
                "rmse": rmse(pred, truth),
                "bias": float(np.nanmean(pred - truth)),
                "mean_pred": float(np.nanmean(pred)),
                "mean_true": float(np.nanmean(truth)),
                "bg_rms_db_on_support": float(np.nanmean(berr)),
            }
            rows.append(r)
            print(f"bg={bg_model:14s} est={r['estimator']:14s} "
                  f"RMSE={r['rmse']:.4f} bias={r['bias']:+.4f} "
                  f"bg_err={r['bg_rms_db_on_support']:.2f} dB", flush=True)

    ref = {
        "quantisation_floor_rmse": rmse(sim["share_q"][idx], truth),
        "mean_true_share": float(np.nanmean(truth)),
    }
    print("\nreference:", {k: round(v, 4) for k, v in ref.items()})
    report = {"rows": rows, "reference": ref, "n_rows": len(idx), "sim": sim_name}
    (out_dir / "e3_background_bound.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out_dir / 'e3_background_bound.json'}")
    return report


def background_scatter(M: np.ndarray, obs: np.ndarray, sup: np.ndarray,
                       B: np.ndarray) -> np.ndarray:
    """Per-band RMS error of the background model, in dB.

    The model's own residual on the minutes it was fitted to (the minutes
    outside the passage) is the only honest, per-window estimate of how wrong
    the model is on the passage's minutes - and the excess's error is what the
    passage fit must not mistake for signal.
    """
    Y = 10.0 * np.log10(np.maximum(M, 1e-300))
    Yb = 10.0 * np.log10(np.maximum(B, 1e-300))
    use = obs & (~sup)
    if use.sum() < 2:
        return np.full(N_BANDS, 3.0)
    r = Y[use] - Yb[use]                      # (n_used, 25)
    return np.sqrt(np.mean(r ** 2, axis=0))


def e4_one(sim: dict, i: int, bank: dict, bg_model: str, channel: str,
           ridge: float, weighted: bool, w_scale: float = 1.0) -> float:
    """E4: the usable estimator - modelled background + bank template fit."""
    X = sim["X"][i].astype(np.float64)
    obs = sim["mask"][i]
    sup = sim["support"][i]
    M = np.power(10.0, X / 10.0)
    B = background_model(M, obs, sup, bg_model)
    sup_idx = np.where(sup)[0]
    keep = obs[sup_idx]
    if not keep.any():
        return float("nan")
    sup_idx = sup_idx[keep]
    T = true_template(sim["meta"][i], bank, warped=True)[sup_idx]
    E = M[sup_idx] - B[sup_idx]
    w = None
    if weighted:
        sig = background_scatter(M, obs, sup, B)
        sig = np.maximum(sig * w_scale, 1e-3)
        w = 1.0 / sig ** 2
    fit = fit_separable(E, T, channel=channel, ridge=ridge, weights=w)
    added = np.zeros((N_MINUTES, N_BANDS))
    added[sup_idx] = fit["added"]
    return share_from_fit(added, M, obs)


def run_e4(sim: dict, bank: dict, idx: list[int], out_dir: Path,
           sim_name: str) -> dict:
    """E4: can a usable estimator reach the E3 bound?"""
    truth = sim["share_obs"][idx]
    rows = []
    grid = []
    for bg_model in ["local_linear", "profile_linear"]:
        for channel, ridge in [("free", 0.0), ("ridge", 0.3), ("ridge", 0.5),
                               ("ridge", 0.7), ("smooth", 0.0), ("identity", 0.0)]:
            for weighted in (False, True):
                grid.append((bg_model, channel, ridge, weighted))
    for bg_model, channel, ridge, weighted in grid:
        pred = np.array([e4_one(sim, i, bank, bg_model, channel, ridge, weighted)
                         for i in idx])
        r = {
            "background": bg_model, "channel": channel, "ridge": ridge,
            "weighted": weighted, "n": len(idx),
            "rmse": rmse(pred, truth),
            "bias": float(np.nanmean(pred - truth)),
        }
        rows.append(r)
        print(f"bg={bg_model:14s} ch={channel:8s} ridge={ridge:.1f} "
              f"w={'yes' if weighted else 'no ':3s} "
              f"RMSE={r['rmse']:.4f} bias={r['bias']:+.4f}", flush=True)
    best = min(rows, key=lambda r: r["rmse"])
    print(f"\nbest: {best}")
    report = {"rows": rows, "best": best, "n_rows": len(idx), "sim": sim_name}
    (out_dir / "e4_estimator.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {out_dir / 'e4_estimator.json'}")
    return report


def clip_spectra(bank: dict) -> np.ndarray:
    """(n_clips, 25) mean linear spectrum of every clip in the bank."""
    out = []
    for clip in sorted(bank):
        lin = bank[clip]["lin"]
        s = lin.mean(axis=0)
        tot = s.sum()
        out.append(s / tot if tot > 0 else s)
    return np.array(out)


def e5_one(sim: dict, i: int, bank: dict, spectra: np.ndarray,
           bg_model: str, channel: str, ridge: float,
           smooth_degree: int = 3) -> tuple[float, int, int]:
    """E5: identify the clip by matching, then estimate the share.

    Returns (share, best_clip_index, true_clip_index).
    """
    X = sim["X"][i].astype(np.float64)
    obs = sim["mask"][i]
    sup = sim["support"][i]
    M = np.power(10.0, X / 10.0)
    B = background_model(M, obs, sup, bg_model)
    sup_idx = np.where(sup)[0]
    keep = obs[sup_idx]
    if not keep.any():
        return float("nan"), -1, -1
    sup_idx = sup_idx[keep]
    E = M[sup_idx] - B[sup_idx]

    clip_names = sorted(bank)
    true_clip = clip_names.index(sim["meta"][i]["clip"]) if sim["meta"][i]["clip"] in clip_names else -1

    best = (np.inf, -1, None)
    for c, spec in enumerate(spectra):
        T = np.repeat(spec[None, :], sup_idx.size, axis=0)
        fit = fit_separable(E, T, channel=channel, ridge=ridge,
                            smooth_degree=smooth_degree)
        if fit["resid"] < best[0]:
            best = (fit["resid"], c, fit)
    resid, c, fit = best
    if fit is None:
        return float("nan"), -1, true_clip
    added = np.zeros((N_MINUTES, N_BANDS))
    added[sup_idx] = fit["added"]
    return share_from_fit(added, M, obs), c, true_clip


def run_e5(sim: dict, bank: dict, idx: list[int], out_dir: Path,
           sim_name: str) -> dict:
    """E5: can the clip be identified, and does that improve the share?"""
    truth = sim["share_obs"][idx]
    spectra = clip_spectra(bank)
    rows = []
    grid = [("local_linear", "smooth", 0.0, 3), ("local_linear", "smooth", 0.0, 5),
            ("local_linear", "ridge", 0.5, 0), ("local_linear", "free", 0.0, 0),
            ("profile_linear", "smooth", 0.0, 3)]
    for bg_model, channel, ridge, deg in grid:
        pred, hits = [], []
        for i in idx:
            sh, c, tc = e5_one(sim, i, bank, spectra, bg_model, channel, ridge, deg)
            pred.append(sh)
            hits.append(1 if c == tc else 0)
        pred = np.array(pred)
        r = {"background": bg_model, "channel": channel, "ridge": ridge,
             "smooth_degree": deg, "n": len(idx),
             "rmse": rmse(pred, truth),
             "bias": float(np.nanmean(pred - truth)),
             "clip_top1_accuracy": float(np.mean(hits))}
        rows.append(r)
        print(f"bg={bg_model:14s} ch={channel:8s} ridge={ridge:.1f} deg={deg} "
              f"RMSE={r['rmse']:.4f} bias={r['bias']:+.4f} "
              f"clip top-1 {r['clip_top1_accuracy']:.3f}", flush=True)
    report = {"rows": rows, "n_rows": len(idx), "sim": sim_name}
    (out_dir / "e5_clip_identification.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {out_dir / 'e5_clip_identification.json'}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["e1", "e3", "e4", "e5"])
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--sim", default="Data/phase1/sim_v3")
    ap.add_argument("--out", default="Data/phase1/trackC")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = load_bank()
    sim = load_sim(args.sim)
    idx = rows_for(sim)[: args.n]
    print(f"bank clips {len(bank)}; simulator rows {len(sim['X'])}; positives used {len(idx)}",
          flush=True)

    if args.command == "e3":
        run_e3(sim, bank, idx, out_dir, args.sim)
        print(f"({time.time()-t0:.0f}s)")
        return

    if args.command == "e4":
        run_e4(sim, bank, idx, out_dir, args.sim)
        print(f"({time.time()-t0:.0f}s)")
        return

    if args.command == "e5":
        run_e5(sim, bank, idx, out_dir, args.sim)
        print(f"({time.time()-t0:.0f}s)")
        return

    truth = sim["share_obs"][idx]
    truth_q = sim["share_q"][idx]

    variants = []
    for background in ("inferred", "oracle"):
        for template in ("warped", "unwarped"):
            for channel in ("free", "smooth3", "smooth5", "ridge0.5", "ridge0.8",
                            "identity"):
                variants.append((background, template, channel))

    results = []
    for background, template, channel in variants:
        pred = np.array([fit_one(sim, i, bank, background, template, channel)
                         for i in idx])
        r = {
            "background": background, "template": template, "channel": channel,
            "n": len(idx),
            "rmse_vs_share_observed": rmse(pred, truth),
            "rmse_vs_share_quantized": rmse(pred, truth_q),
            "bias": float(np.nanmean(pred - truth)),
            "mean_pred": float(np.nanmean(pred)),
            "mean_true": float(np.nanmean(truth)),
        }
        results.append(r)
        print(f"bg={background:9s} tmpl={template:8s} ch={channel:8s} "
              f"RMSE={r['rmse_vs_share_observed']:.4f} "
              f"(vs quantised {r['rmse_vs_share_quantized']:.4f}) "
              f"bias={r['bias']:+.4f}", flush=True)

    inv_inf = np.array([inversion_oracle(sim, i, "inferred") for i in idx])
    inv_orc = np.array([inversion_oracle(sim, i, "oracle") for i in idx])
    ref = {
        "inversion_oracle_support_inferred_bg_rmse": rmse(inv_inf, truth),
        "inversion_oracle_support_oracle_bg_rmse": rmse(inv_orc, truth),
        "inversion_oracle_support_oracle_bg_bias": float(np.nanmean(inv_orc - truth)),
        "quantisation_floor_rmse": rmse(truth_q, truth),
        "mean_true_share": float(np.nanmean(truth)),
    }
    print("\nreference points:")
    for k, v in ref.items():
        print(f"  {k}: {v:.4f}")

    report = {"variants": results, "reference": ref,
              "n_rows": len(idx), "sim": args.sim,
              "seconds": round(time.time() - t0, 1)}
    (out_dir / "e1_oracle_template.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out_dir / 'e1_oracle_template.json'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
