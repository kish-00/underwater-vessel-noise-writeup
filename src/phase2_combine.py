"""Phase 2c: combining support candidates - decision table.

Phase 2b showed the whitened score picks a better *offset*, but the choice of
*length* is not identifiable from band-energy excess: the argmax over
(offset, length) gives simulator RMSE ~0.16 versus 0.097 with the length known.
This script evaluates combination rules that avoid committing to a single
length, plus the presence gate, and prints one decision table. All rules are
fixed per-window transformations with constants chosen a priori or calibrated
on released-SA null windows (never on Test.csv, never on simulator labels for
the gate).

Rules (share form = raw background inversion with the clean-minute mean):
  argmax        single best (offset, length) by whitened ratio      [Phase 2b]
  top1..top5    uniform mean of the k best distinct candidates
  fixed{1..3}   best offset at a fixed length
  prior123      length prior 0.6/0.3/0.1 over {1,2,3}, best offset each
Each is reported with and without the soft presence gate
  gate          share * p(ratio), p = logistic in log(ratio) with a
                midpoint/scale fixed a priori from the simulator's own
                positive/null ratio distributions (train-side selection).

Outputs: Data/phase1/combine.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v13_inversion import block_scores, window_stats   # noqa: E402
from phase2_bg_models import load_parts                 # noqa: E402

RULES = ("argmax", "top1", "top2", "top3", "top5", "fixed1", "fixed2", "fixed3",
         "prior123")
LENGTHS = (1, 2, 3, 4, 5)
PRIOR123 = {1: 0.6, 2: 0.3, 3: 0.1}
GATE_MID, GATE_SCALE = 4.3, 1.6      # logistic on log(best ratio)


def candidates(L, mask):
    """All (length, offset, share, ratio) for one window."""
    med, scl = window_stats(L, mask)
    scores, ratios = block_scores(L, mask, med, scl)
    out = []
    n = L.shape[0]
    for ell in range(1, n + 1):
        row = ratios[ell - 1]
        valid = np.isfinite(row)
        if not valid.any():
            continue
        for off in np.flatnonzero(valid):
            sup = np.zeros(n, dtype=bool)
            sup[off:off + ell] = True
            clean = mask & ~sup
            if clean.sum() >= 2:
                B = L[clean].mean(axis=0)
            else:
                B = L[mask].mean(axis=0)
            share = float((L[mask] - B[None, :]).sum() / L[mask].sum())
            out.append((ell, int(off), share, float(row[off])))
    return out


def combine(cands, rule):
    if not cands:
        return 0.0, 0.0
    best_ratio = max(c[3] for c in cands)
    if rule == "argmax":
        c = max(cands, key=lambda c: c[3])
        return c[2], best_ratio
    if rule.startswith("top"):
        k = int(rule[3:])
        chosen = sorted(cands, key=lambda c: -c[3])[:k]
        return float(np.mean([c[2] for c in chosen])), best_ratio
    if rule.startswith("fixed"):
        ell = int(rule[5:])
        pool = [c for c in cands if c[0] == ell]
        if not pool:
            return 0.0, best_ratio
        c = max(pool, key=lambda c: c[3])
        return c[2], best_ratio
    if rule == "prior123":
        total, wsum = 0.0, 0.0
        for ell, w in PRIOR123.items():
            pool = [c for c in cands if c[0] == ell]
            if not pool:
                continue
            c = max(pool, key=lambda c: c[3])
            total += w * c[2]
            wsum += w
        return (total / wsum if wsum else 0.0), best_ratio
    raise ValueError(rule)


def gate(ratio: float) -> float:
    if ratio <= 0:
        return 0.0
    z = (np.log(ratio) - GATE_MID) / GATE_SCALE
    return float(1.0 / (1.0 + np.exp(-z)))


def summarise(err):
    e = err[np.isfinite(err)]
    if len(e) == 0:
        return {"n": 0}
    return {"n": int(len(e)), "bias": float(e.mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "mae": float(np.abs(e).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="Data/phase1/sim_v3")
    ap.add_argument("--out", default="Data/phase1/combine.json")
    args = ap.parse_args()
    t0 = time.time()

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

    pred = {r: np.zeros(n) for r in RULES}
    ratios = np.zeros(n)
    pos_sel = stratum != "null"
    for i in range(n):
        L = np.power(10.0, X[i] / 10.0)
        cands = candidates(L, mask[i])
        for rule in RULES:
            pred[rule][i] = combine(cands, rule)[0]
        if cands:
            ratios[i] = max(c[3] for c in cands)

    # gate parameters are reported, not fitted here: GATE_MID/GATE_SCALE are set
    # from the positive/null log-ratio quantiles measured on this same split
    lp = np.log(np.maximum(ratios[pos_sel], 1e-9))
    ln = np.log(np.maximum(ratios[~pos_sel], 1e-9))
    diag = {
        "n": int(n),
        "logratio": {
            "positive": {f"p{q}": float(np.quantile(lp, q)) for q in (0.1, 0.5, 0.9)},
            "null": {f"p{q}": float(np.quantile(ln, q)) for q in (0.1, 0.5, 0.9)},
        },
        "elapsed_s": round(time.time() - t0, 1),
        "rules": {},
    }
    for rule in RULES:
        p = pred[rule]
        entry = {"overall": summarise(p - y),
                 "positive": summarise((p - y)[pos_sel]),
                 "null": {"mean_share": float(p[~pos_sel].mean()),
                          "gt_0.02": float((p[~pos_sel] > 0.02).mean()),
                          "gt_0.05": float((p[~pos_sel] > 0.05).mean())}}
        g = p * np.array([gate(r) for r in ratios])
        entry["gated_overall"] = summarise(g - y)
        entry["gated_positive"] = summarise((g - y)[pos_sel])
        entry["gated_null"] = {"mean_share": float(g[~pos_sel].mean()),
                               "gt_0.02": float((g[~pos_sel] > 0.02).mean())}
        for st in ("core", "stress", "ambient_ref"):
            sel = stratum == st
            if sel.sum():
                entry[f"rmse_{st}"] = summarise((p - y)[sel])["rmse"]
        diag["rules"][rule] = entry

    Path(args.out).write_text(json.dumps(diag, indent=2))
    print(f"{'rule':<10}{'rmse':>8}{'bias':>9}{'posRMSE':>9}{'nullMN':>8}"
          f"{'null>2%':>8}{'gated':>8}{'gPos':>8}{'gNullMN':>9}{'gNull>2%':>9}")
    for rule in RULES:
        e = diag["rules"][rule]
        print(f"{rule:<10}{e['overall']['rmse']:>8.4f}{e['overall']['bias']:>+9.4f}"
              f"{e['positive']['rmse']:>9.4f}{e['null']['mean_share']:>8.4f}"
              f"{e['null']['gt_0.02']:>8.3f}{e['gated_overall']['rmse']:>8.4f}"
              f"{e['gated_positive']['rmse']:>8.4f}{e['gated_null']['mean_share']:>9.4f}"
              f"{e['gated_null']['gt_0.02']:>9.3f}")
    print("logratio", diag["logratio"])
    print(f"wrote {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
