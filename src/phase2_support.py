"""Phase 2b: support localisation and support-restricted share estimation.

Phase 2a (`src/phase2_bg_models.py`) established that the clean-minute **mean**
is the best background model in the family tested (RMSE 0.0833 oracle support /
0.1205 inferred, reproducing Phase 1b), and that temporal polynomial or robust
variants are worse. The residual under the realistic condition is a **+0.04 bias**
caused by support mis-localisation. This script attacks that directly.

Two things are measured, on the same 2,200-row construction-faithful simulator:

1. **Length inference.** Phase 1b (and Phase 2a's "inferred" condition) used the
   *oracle* support length - an information leak. Here the length is inferred
   too, by maximising a per-minute-normalised excess score over all contiguous
   blocks, with a BIC-style length penalty.
2. **Estimator form.** The Phase 1b estimator subtracts the background from
   *every* observed cell. A support-restricted form that only counts the
   detected minutes has much lower variance (and a different null bias). Both
   are compared.

Scoring rules (all computable from prefix sums, so all candidates are cheap):
  s_med    sum of positive excess over the per-band observed median   [current]
  s_t      s_med divided by the complement's per-band standard deviation
           (a matched-filter-style whitening; de-emphasises windy bands)

Train-side diagnostics only: no Test.csv, no leaderboard information, no
cross-window statistics. Outputs to Data/phase1/support/.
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
from phase2_bg_models import _fit_curve, _share_from_bg   # noqa: E402

RULES = ("s_med", "s_t")
ALPHAS = (0.0, 0.5, 1.0)
ESTIMATORS = ("inv_all", "inv_sup_clip", "inv_sup_raw")
FIXED_LENGTHS = (1, 2, 3, 4, 5)


# ---------------------------------------------------------------------------
def prefix(x: np.ndarray) -> np.ndarray:
    """Prefix sums over the minute axis with a leading zero row."""
    return np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)], axis=0)


def block_scores(L: np.ndarray, mask: np.ndarray, rule: str):
    """Score every contiguous observed block under `rule`.

    Returns (scores[15,15] with score[length-1, offset], counts[15,15]).
    Missing minutes are excluded from both the block and the complement.
    """
    n, B = L.shape
    med = np.median(L[mask], axis=0)
    pos = np.maximum(L - med[None, :], 0.0)
    # NB: NaN * 0 = NaN, so missing cells must be *assigned* zero, not masked
    # by multiplication, or they poison every prefix sum.
    pos = np.where(mask[:, None], pos, 0.0)

    if rule == "s_med":
        w = np.ones(B)
    elif rule == "s_t":
        # per-band scale from the whole window: robust, cheap, no candidate loop
        mad = np.median(np.abs(L[mask] - med[None, :]), axis=0)
        w = 1.0 / np.maximum(1.4826 * mad, 1e-12)
        w = w / np.median(w)          # keep the score on an O(1) scale
        w = np.clip(w, 1e-6, 1e6)
    else:
        raise ValueError(rule)

    weighted = pos * w[None, :]
    Wp = prefix(weighted)
    M = prefix(mask.astype(np.float64))

    scores = np.zeros((n, n))
    counts = np.zeros((n, n))
    for length in range(1, n + 1):
        # offsets where every minute in the block is observed
        cnt = M[length:] - M[:-length]
        ok = cnt == length
        if not ok.any():
            continue
        sc = (Wp[length:] - Wp[:-length]).sum(axis=1)
        idx = np.flatnonzero(ok)
        scores[length - 1, idx] = sc[idx]
        counts[length - 1, idx] = cnt[idx]
    return scores, counts


def pick_support(L: np.ndarray, mask: np.ndarray, rule: str, alpha: float,
                 length_mode: str, oracle_len: int):
    """Choose a support block: (length, offset) and its boolean mask."""
    n = L.shape[0]
    scores, counts = block_scores(L, mask, rule)
    empty = np.zeros(n, dtype=bool)
    if length_mode == "oracle":
        if oracle_len <= 0:
            return empty
        if scores[oracle_len - 1].max() <= 0:
            return empty
        off = int(np.argmax(scores[oracle_len - 1]))
        m = np.zeros(n, dtype=bool)
        m[off:off + oracle_len] = True
        return m & mask
    # inferred length: per-minute normalisation ^ alpha, then best block
    norm = np.zeros_like(scores)
    for ell in range(1, n + 1):
        c = counts[ell - 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            norm[ell - 1] = np.where(c > 0, scores[ell - 1] / np.maximum(c, 1.0) ** alpha, -np.inf)
    if not np.isfinite(norm).any() or norm.max() <= 0:
        return empty
    ell, off = np.unravel_index(int(np.argmax(norm)), norm.shape)
    m = np.zeros(n, dtype=bool)
    m[off:off + ell + 1] = True
    return m & mask


def estimate(L: np.ndarray, mask: np.ndarray, support: np.ndarray,
             which: str) -> float:
    """Share estimates given a support block."""
    clean = mask & ~support
    if clean.sum() >= 2:
        B = L[clean].mean(axis=0)
    elif mask.any():
        B = L[mask].mean(axis=0)
    else:
        return 0.0
    if which == "inv_all":
        return _share_from_bg(L, mask, B)
    if not support.any():
        return 0.0
    den = float(L[support].sum())
    # a one-minute block can have a tiny energy total; fall back rather than
    # dividing by a near-zero denominator
    floor = 1e-3 * float(L[mask].sum() / max(mask.sum(), 1))
    if den <= floor:
        return _share_from_bg(L, mask, B)
    if which == "inv_sup_clip":
        num = float(np.maximum(L[support] - B[None, :], 0.0).sum())
    else:
        num = float((L[support] - B[None, :]).sum())
    return float(np.clip(num / den, 0.0, 1.0))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Data/phase1/sim_v3")
    ap.add_argument("--out", default="Data/phase1/support")
    ap.add_argument("--chunk", type=int, default=200)
    args = ap.parse_args()

    t0 = time.time()
    from phase2_bg_models import load_parts

    data = load_parts(Path(args.data))
    X = data["X_obs"].astype(np.float64)
    mask = data["mask"]
    sup_true = data["support"]
    y = data["share_observed"]
    n_total = len(y)

    # strata / split sidecars (explicit dtype: NumPy would silently truncate
    # "holdout"/"ambient_ref" into a fixed-width '<U4' string array)
    stratum = np.empty(n_total, dtype=object)
    stratum[:] = "core"
    split = np.empty(n_total, dtype=object)
    split[:] = "fit"
    for p in sorted(Path(args.data).glob("part_*.jsonl")):
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        if not rows:
            continue
        base = int(p.stem.split("_")[1]) * len(rows)
        for i, r in enumerate(rows):
            if base + i < n_total:
                stratum[base + i] = r.get("stratum", "core")
                split[base + i] = r.get("split", "fit")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [ci for ci in range(0, n_total, args.chunk)
            if not (out_dir / f"chunk_{ci:05d}.npz").exists()]
    print(f"{n_total} examples, {len(todo)} chunks to run", flush=True)

    keys = ["iou", "len_err", "y", "stratum", "split", "support_true", "support_pick"]
    flag_keys = []
    for rule in RULES:
        flag_keys.append(f"sup__{rule}__orlen")
        for est in ESTIMATORS:
            keys.append(f"pred__{est}__{rule}__orlen")
        for ell in FIXED_LENGTHS:
            keys.append(f"pred__inv_all__{rule}__fixed{ell}")
    for a in ALPHAS:
        flag_keys.append(f"sup__s_med__inf_a{a}")
        for est in ESTIMATORS:
            keys.append(f"pred__{est}__inf_a{a}")

    strata_codes = {"core": 1, "stress": 2, "ambient_ref": 3, "null": 0}
    split_codes = {"fit": 1, "holdout": 0}

    for ci in todo:
        hi = min(ci + args.chunk, n_total)
        store = {k: np.zeros(hi - ci) for k in keys}
        sflag = {k: np.zeros((hi - ci, 15), dtype=bool) for k in flag_keys}
        for i in range(ci, hi):
            L = np.power(10.0, X[i] / 10.0)
            mk = mask[i]
            s_true = sup_true[i]
            olen = int(s_true.sum())
            store["y"][i - ci] = y[i]
            store["stratum"][i - ci] = strata_codes.get(stratum[i], 1)
            store["split"][i - ci] = split_codes.get(split[i], 1)
            store["support_true"][i - ci] = olen
            for rule in RULES:
                s_or = pick_support(L, mk, rule, 0.0, "oracle", olen)
                sflag[f"sup__{rule}__orlen"][i - ci] = s_or
                for est in ESTIMATORS:
                    store[f"pred__{est}__{rule}__orlen"][i - ci] = estimate(L, mk, s_or, est)
                # fixed-length sweep: no oracle length, no tuning - each length
                # is a separate reported model
                for ell in FIXED_LENGTHS:
                    s_f = pick_support(L, mk, rule, 0.0, "oracle", ell)
                    store[f"pred__inv_all__{rule}__fixed{ell}"][i - ci] = estimate(
                        L, mk, s_f, "inv_all")
                if rule != "s_med":
                    continue
                union = int(np.logical_or(s_true, s_or).sum())
                inter = int(np.logical_and(s_true, s_or).sum())
                store["iou"][i - ci] = inter / union if union else 1.0
                store["len_err"][i - ci] = abs(int(s_or.sum()) - olen)
                store["support_pick"][i - ci] = int(s_or.sum())
                for alpha in ALPHAS:
                    s_in = pick_support(L, mk, rule, alpha, "inferred", olen)
                    sflag[f"sup__s_med__inf_a{alpha}"][i - ci] = s_in
                    for est in ESTIMATORS:
                        store[f"pred__{est}__inf_a{alpha}"][i - ci] = estimate(L, mk, s_in, est)
        np.savez_compressed(out_dir / f"chunk_{ci:05d}.npz",
                            **store, **sflag)
        print(f"chunk {ci:05d}-{hi:05d} done ({time.time() - t0:.0f}s)", flush=True)

    arrays = {k: [] for k in keys}
    for p in sorted(out_dir.glob("chunk_*.npz")):
        with np.load(p, allow_pickle=False) as d:
            for k in keys:
                arrays[k].append(d[k])
    for k in keys:
        arrays[k] = np.concatenate(arrays[k], axis=0)

    def summarise(err):
        e = err[np.isfinite(err)]
        if len(e) == 0:
            return {"n": 0}
        return {"n": int(len(e)), "bias": float(e.mean()),
                "mae": float(np.abs(e).mean()),
                "rmse": float(np.sqrt((e ** 2).mean())),
                "p90_abs": float(np.percentile(np.abs(e), 90))}

    strata = arrays["stratum"]
    yv = arrays["y"]
    strata_names = {v: k for k, v in strata_codes.items()}
    result = {"n": int(n_total), "elapsed_s": round(time.time() - t0, 1),
              "localisation": {}, "models": {},
              "legend": {"stratum": strata_codes, "split": split_codes}}
    result["localisation"] = {
        "exact_fraction": float((arrays["iou"] == 1.0).mean()),
        "mean_iou": float(arrays["iou"].mean()),
        "median_iou": float(np.median(arrays["iou"])),
        "mean_len_err_vs_oracle": float(arrays["len_err"].mean()),
        "mean_picked_len": float(arrays["support_pick"].mean()),
        "mean_true_len": float(arrays["support_true"].mean()),
    }
    combos = [f"pred__{est}__{rule}__orlen" for rule in RULES for est in ESTIMATORS]
    combos += [f"pred__inv_all__{rule}__fixed{ell}" for rule in RULES for ell in FIXED_LENGTHS]
    combos += [f"pred__{est}__inf_a{a}" for a in ALPHAS for est in ESTIMATORS]
    for key in combos:
        p = arrays[key]
        entry = {"overall": summarise(p - yv), "by_stratum": {}}
        for code in sorted(set(strata.tolist())):
            st = strata_names.get(code, str(code))
            sel = strata == code
            if st == "null":
                entry["null_specificity"] = {
                    "mean_share": float(p[sel].mean()),
                    "gt_0.02": float((p[sel] > 0.02).mean()),
                    "gt_0.05": float((p[sel] > 0.05).mean()),
                    "rmse_vs_zero": float(np.sqrt((p[sel] ** 2).mean()))}
            else:
                entry["by_stratum"][st] = summarise((p - yv)[sel])
        for code, nm in ((1, "fit"), (0, "holdout")):
            sel = (arrays["split"] == code) & (strata != 0)
            if sel.sum():
                entry[f"rmse_{nm}_stations"] = summarise((p - yv)[sel])["rmse"]
        result["models"][key] = entry

    (out_dir / "summary.json").write_text(json.dumps(result, indent=2))
    hdr = f"{'model':<40}{'rmse':>8}{'bias':>9}{'nullmn':>9}{'>0.02':>7}{'holdRMSE':>9}"
    print(hdr)
    for name, e in result["models"].items():
        ns = e.get("null_specificity", {})
        print(f"{name:<40}{e['overall']['rmse']:>8.4f}{e['overall']['bias']:>+9.4f}"
              f"{ns.get('mean_share', float('nan')):>9.4f}{ns.get('gt_0.02', float('nan')):>7.3f}"
              f"{e.get('rmse_holdout_stations', float('nan')):>9.4f}")
    print("localisation", result["localisation"])
    print(f"wrote {out_dir / 'summary.json'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()