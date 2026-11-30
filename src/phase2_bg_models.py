"""Phase 2a: background-model comparison on the construction-faithful simulator.

Motivation (RESEARCH_2026-11-29.md, agenda item A1). The Phase 1b decomposition
study showed that with an *oracle* episode support the crude clean-minute mean
background gives share-inversion RMSE 0.0834, and that the dominant remaining
error is the background estimate rather than localisation (oracle -> inferred
support costs 0.037, mean -> median costs 0.194). This script asks the
follow-up question: **is the clean-minute mean itself the best background
model?** It compares, under an identical support convention, per-band models
that exploit within-window temporal structure:

  clean_mean        constant per-band mean over minutes outside the episode
  clean_mean_log    mean in the dB domain, converted back to energy
  clean_lin         per-band linear trend over clean minutes
  clean_quad        per-band quadratic trend over clean minutes (guarded)
  all_huber_lin     robust (IRLS/Huber) linear trend over *all* observed minutes,
                    i.e. no support needed - the passage is down-weighted by the
                    robust loss instead of being excluded
  all_huber_quad    same, quadratic
  huber_log_lin     robust linear trend fitted in the dB domain (multiplicative
                    ambient variability), converted back to energy
  huber_log_quad    same, quadratic
  iter_mean         huber_log_lin -> detect support -> clean-minute mean refit

All estimators are **fixed per-window transformations**: no cross-window
statistics, no test data, no leaderboard information. Predictions are the raw
(unclipped) background-inversion share, matching the Phase 1b convention, so
the numbers are directly comparable with Data/phase1/decomp.json.

Train-side diagnostics only. Outputs go to Data/phase1/bg_models/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_faithful_v3 import EPS   # noqa: E402

METHODS = (
    "clean_mean",
    "clean_mean_log",
    "clean_lin",
    "clean_quad",
    "all_huber_lin",
    "all_huber_quad",
    "huber_log_lin",
    "huber_log_quad",
    "iter_mean",
)
SUPPORTS = ("oracle", "inferred")
N_IRLS = 8
HUBER_K = 1.345
RIDGE = 1e-9
_ST_CODE = {"null": 0, "core": 1, "stress": 2, "ambient_ref": 3}
_SP_CODE = {"holdout": 0, "fit": 1}
_ST_NAME = {v: k for k, v in _ST_CODE.items()}
_SP_NAME = {v: k for k, v in _SP_CODE.items()}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_parts(data_dir: Path) -> dict:
    keys = ("X_obs", "mask", "support", "share_observed", "B_lin", "V_lin")
    loaded = {k: [] for k in keys}
    for p in sorted(data_dir.glob("part_*.npz")):
        with np.load(p, allow_pickle=False) as d:
            for k in keys:
                loaded[k].append(d[k])
    out = {k: np.concatenate(v, axis=0) for k, v in loaded.items()}
    return out


def infer_support(L: np.ndarray, med: np.ndarray, mask: np.ndarray,
                  length: int) -> np.ndarray:
    """Best contiguous block of `length` minutes by positive per-band excess."""
    out = np.zeros(L.shape[0], dtype=bool)
    n = L.shape[0]
    if length <= 0 or n < length:
        return out
    excess = np.maximum(L - med[None, :], 0.0)
    excess[~mask] = 0.0
    scores = [float(excess[off:off + length].sum())
              for off in range(0, n - length + 1)]
    off = int(np.argmax(scores))
    out[off:off + length] = True
    return out


# ---------------------------------------------------------------------------
# estimators
# ---------------------------------------------------------------------------
def _design(t: np.ndarray, degree: int) -> np.ndarray:
    """Vandermonde-ish design on standardised minute index."""
    z = 2.0 * (t - t.mean()) / max(float(t.max() - t.min()), 1.0)
    return np.stack([z ** k for k in range(degree + 1)], axis=1)


def _wls(A: np.ndarray, Y: np.ndarray, w: np.ndarray, ridge: float):
    """Weighted ridge least squares; returns beta (d, n_bands)."""
    sw = w[:, None]
    G = A.T @ (sw * A) + ridge * np.eye(A.shape[1])
    H = A.T @ (sw * Y)
    return np.linalg.solve(G, H)


def _fit_curve(t: np.ndarray, Y: np.ndarray, w: np.ndarray, degree: int,
               robust: bool, log_domain: bool, huber_k: float = HUBER_K,
               n_iter: int = N_IRLS):
    """Per-band polynomial fit, optionally robust and/or in the log domain.

    ``Y`` is linear energy, ``w`` non-negative per-minute weights. The robust
    variant uses **per-minute** Huber weights: a passage contaminates whole
    minutes, so the unit of down-weighting is the minute, not the band (which
    would also erase the very bands the signal lives in). Weights are derived
    from a per-band robust residual scale, averaged over bands.
    """
    A = _design(t, degree)
    # Missing cells are NaN in the dB export; weights are zero there, but
    # NaN * 0 = NaN would still poison the normal equations, so scrub first.
    Y = np.where(np.isfinite(Y), Y, 0.0)
    Yf = np.log10(np.maximum(Y, EPS)) if log_domain else Y
    wi = np.asarray(w, dtype=np.float64).copy()
    beta = _wls(A, Yf, wi, RIDGE)
    if robust:
        for _ in range(n_iter):
            r = Yf - A @ beta
            scale = np.maximum(1.4826 * np.median(np.abs(r), axis=0), EPS)
            z = np.abs(r) / scale[None, :]
            u = z.mean(axis=1)                       # per-minute misfit
            huber_w = np.where(u <= huber_k, 1.0, huber_k / np.maximum(u, EPS))
            # floor the weights: if IRLS rejects *every* minute the normal
            # equations collapse onto the ridge term and explode.
            huber_w = np.clip(huber_w, 0.05, 1.0)
            wi = wi * huber_w
            beta = _wls(A, Yf, wi, RIDGE)
    fit = A @ beta
    if log_domain:
        fit = np.power(10.0, fit)
    return fit


def _share_from_bg(L: np.ndarray, mask: np.ndarray, B: np.ndarray) -> float:
    """Energy share of the fitted excess over observed cells (raw, unclipped)."""
    excess = L - B
    den = float(L[mask].sum())
    return float(excess[mask].sum() / den) if den > EPS else 0.0


def background_models(L: np.ndarray, mask: np.ndarray,
                      support: np.ndarray) -> dict:
    """All background estimators for one window under one support convention."""
    n = L.shape[0]
    t = np.arange(n, dtype=np.float64)
    all_w = mask.astype(np.float64)
    clean = mask & ~support
    clean_w = clean.astype(np.float64)
    n_clean = int(clean.sum())
    fallback = n_clean < 3          # not enough clean minutes for any trend

    out = {}

    # Phase 1b convention: clean-minute mean, falling back to all observed
    # minutes when fewer than two clean minutes remain (support may cover the
    # whole window). Kept identical so the numbers stay comparable.
    if n_clean >= 2:
        fallback_mean = L[clean].mean(axis=0)
    elif mask.any():
        fallback_mean = L[mask].mean(axis=0)
    else:
        fallback_mean = np.zeros(L.shape[1])
    out["clean_mean"] = fallback_mean
    out["clean_mean_log"] = (np.power(10.0, np.log10(np.maximum(L[clean], EPS)).mean(axis=0))
                             if n_clean else out["clean_mean"])

    for name, degree in (("clean_lin", 1), ("clean_quad", 2)):
        if n_clean >= 2 * degree + 2:
            out[name] = _fit_curve(t, L, clean_w, degree, robust=False, log_domain=False)
        else:
            out[name] = out["clean_mean"]

    for name, degree in (("all_huber_lin", 1), ("all_huber_quad", 2)):
        out[name] = _fit_curve(t, L, all_w, degree, robust=True, log_domain=False)

    for name, degree in (("huber_log_lin", 1), ("huber_log_quad", 2)):
        out[name] = _fit_curve(t, L, all_w, degree, robust=True, log_domain=True)

    # iterated: robust trend -> support -> clean refit
    trend = out["huber_log_lin"]
    resid = np.maximum(L - trend, 0.0)
    resid[~mask] = 0.0
    per_min = resid.sum(axis=1)
    if n and per_min.max() > EPS:
        k = max(1, int(round(0.35 * float((per_min > 0.25 * per_min.max()).sum()))))
        order = np.argsort(-per_min)
        flagged = np.zeros(n, dtype=bool)
        flagged[order[:k]] = True
        clean2 = mask & ~flagged
        if clean2.sum() >= 3:
            out["iter_mean"] = _fit_curve(t, L, clean2.astype(np.float64), 1,
                                         robust=False, log_domain=False)
        else:
            out["iter_mean"] = out["clean_mean"]
    else:
        out["iter_mean"] = out["clean_mean"]

    # final guard: clip every background to a physically sane per-band range and
    # fall back to the per-band observed median wherever a fit is non-finite.
    # Clipping bounds are a fixed per-window function of the observed cells.
    med = np.median(L[mask], axis=0)
    mx = L[mask].max(axis=0)
    lo, hi = 0.05 * med, 3.0 * mx
    fallback = np.where(np.isfinite(med), med, 0.0)
    for name in list(out):
        v = out[name]
        if not np.isfinite(v).all():
            v = np.where(np.isfinite(v), v, fallback)
        out[name] = np.clip(v, lo, hi)
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Data/phase1/sim_v3")
    ap.add_argument("--out", default="Data/phase1/bg_models")
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke-test on the first N examples only")
    args = ap.parse_args()

    t0 = time.time()
    data = load_parts(Path(args.data))
    X = data["X_obs"].astype(np.float64)
    mask = data["mask"]
    sup_true = data["support"]
    y = data["share_observed"]
    stratum = data["stratum"] if "stratum" in data else None
    split = data["split"] if "split" in data else None
    if stratum is None or split is None:
        # recover stratum/split from the jsonl sidecars (parts are index-ordered).
        # dtype=object matters: a fixed-width '<U4' array would truncate
        # "holdout" and "ambient_ref" without warning.
        n_all = len(y)
        if stratum is None:
            stratum = np.empty(n_all, dtype=object)
            stratum[:] = "core"
        if split is None:
            split = np.empty(n_all, dtype=object)
            split[:] = "fit"
        for p in sorted(Path(args.data).glob("part_*.jsonl")):
            rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
            if not rows:
                continue
            # part files are named by chunk number, each holding --chunk rows
            base = int(p.stem.split("_")[1]) * len(rows)
            for i, r in enumerate(rows):
                if base + i < n_all:
                    stratum[base + i] = r.get("stratum", "core")
                    split[base + i] = r.get("split", "fit")
    n_total = len(y) if not args.limit else min(args.limit, len(y))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # resumable chunks
    todo = []
    for ci in range(0, n_total, args.chunk):
        p = out_dir / f"chunk_{ci:05d}.npz"
        if not p.exists():
            todo.append(ci)
    print(f"{n_total} examples, {len(todo)} chunks to run", flush=True)

    for ci in todo:
        hi = min(ci + args.chunk, n_total)
        pred = {m: {s: np.zeros(hi - ci) for s in SUPPORTS} for m in METHODS}
        iou = np.zeros(hi - ci)
        for i in range(ci, hi):
            L = np.power(10.0, X[i] / 10.0)
            med = np.median(L[mask[i]], axis=0)
            s_true = sup_true[i]
            length = int(s_true.sum())
            s_inf = infer_support(L, med, mask[i], length)
            union = int(np.logical_or(s_true, s_inf).sum())
            inter = int(np.logical_and(s_true, s_inf).sum())
            iou[i - ci] = inter / union if union else 1.0
            for support, tag in ((s_true, "oracle"), (s_inf, "inferred")):
                bgs = background_models(L, mask[i], support)
                for name in METHODS:
                    pred[name][tag][i - ci] = _share_from_bg(L, mask[i], bgs[name])
        np.savez_compressed(
            out_dir / f"chunk_{ci:05d}.npz",
            iou=iou,
            y=y[ci:hi],
            stratum=np.array([_ST_CODE[s] for s in stratum[ci:hi]], dtype=np.int8),
            split=np.array([_SP_CODE[s] for s in split[ci:hi]], dtype=np.int8),
            **{f"{m}__{s}": pred[m][s] for m in METHODS for s in SUPPORTS},
        )
        print(f"chunk {ci:05d}-{hi:05d} done ({time.time() - t0:.0f}s)", flush=True)

    # assemble
    keys = ["iou", "y", "stratum", "split"] + [f"{m}__{s}" for m in METHODS for s in SUPPORTS]
    arrays = {k: [] for k in keys}
    for p in sorted(out_dir.glob("chunk_*.npz")):
        with np.load(p, allow_pickle=False) as d:
            for k in keys:
                arrays[k].append(d[k])
    for k in keys:
        arrays[k] = np.concatenate(arrays[k], axis=0)

    def summarise(err: np.ndarray) -> dict:
        e = err[np.isfinite(err)]
        if len(e) == 0:
            return {"n": 0}
        return {"n": int(len(e)), "bias": float(e.mean()),
                "mae": float(np.abs(e).mean()),
                "rmse": float(np.sqrt((e ** 2).mean())),
                "p90_abs": float(np.percentile(np.abs(e), 90))}

    result = {
        "n": int(n_total),
        "elapsed_s": round(time.time() - t0, 1),
        "localisation": {
            "exact_match_fraction": float((arrays["iou"] == 1.0).mean()),
            "mean_iou": float(arrays["iou"].mean()),
            "median_iou": float(np.median(arrays["iou"])),
        },
        "methods": {},
    }
    yv = arrays["y"]
    strata = arrays["stratum"]
    splits = arrays["split"]
    for name in METHODS:
        result["methods"][name] = {}
        for tag in SUPPORTS:
            p = arrays[f"{name}__{tag}"]
            err = p - yv
            block = {
                "overall": summarise(err),
                "by_stratum": {},
                "null_specificity": {
                    "mean_share_on_null": None,
                    "gt_0.02_fraction": None,
                    "gt_0.05_fraction": None,
                    "rmse_vs_zero": None,
                },
            }
            for code in sorted(set(strata.tolist())):
                st = _ST_NAME.get(code, str(code))
                sel = strata == code
                if st == "null":
                    block["null_specificity"] = {
                        "mean_share_on_null": float(p[sel].mean()),
                        "gt_0.02_fraction": float((p[sel] > 0.02).mean()),
                        "gt_0.05_fraction": float((p[sel] > 0.05).mean()),
                        "rmse_vs_zero": float(np.sqrt((p[sel] ** 2).mean())),
                    }
                else:
                    block["by_stratum"][st] = summarise(err[sel])
            block["by_split"] = {}
            for code, nm in ((0, "holdout"), (1, "fit")):
                sel = (splits == code) & (strata != 0)
                if sel.sum():
                    block["by_split"][nm] = summarise(err[sel])
            result["methods"][name][tag] = block

    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    table = []
    for name in METHODS:
        row = [name]
        for tag in SUPPORTS:
            m = result["methods"][name][tag]["overall"]
            row.append(f"{m.get('rmse', float('nan')):.4f}")
        table.append(row)
    print(f"{'method':<18}{'oracle':>10}{'inferred':>10}")
    for row in table:
        print(f"{row[0]:<18}{row[1]:>10}{row[2]:>10}")
    print(f"null specificity (mean share on released-simulator nulls):")
    for name in METHODS:
        ns = result["methods"][name]["inferred"]["null_specificity"]
        print(f"  {name:<18} mean {ns['mean_share_on_null']:.4f}  "
              f">0.02 {ns['gt_0.02_fraction']:.3f}  "
              f">0.05 {ns['gt_0.05_fraction']:.3f}")
    print(f"wrote {out_dir / 'summary.json'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()