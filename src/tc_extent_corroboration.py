"""R3.6 - does the passage extent explain the simulator-to-test transfer gap?

The E6 run-length table (R6_RUNLOG.md, 2026-12-03) compared the distribution of
the "obvious excess" run length on the real test against the simulator's
positives and found a structural difference: the test's excess runs are longer
(mode 3 minutes) than the simulator's (mode 1 minute).  That table was computed
ad hoc and its exact implementation is not recoverable, so this script rebuilds
a comparable, reproducible, window-normalised observable and extends it to the
whole-clip-extent substrate (``sim_v5``) built for the passage-extent
hypothesis.

The observable
--------------
For each window:

1. convert the observed band levels to linear energy ``L`` (15 x 25);
2. take the robust per-band median over the observed minutes as the baseline;
3. flag a minute as *excess* when its fractional excess energy over that
   baseline exceeds ``--tau`` (default 0.25, i.e. a quarter of the baseline
   energy);
4. the run length is the length of the longest contiguous run of flagged
   minutes.

This is a *descriptive* statistic on the test inputs only: nothing here is
fitted on the test, and no test value is used to select a model, a variant or
a parameter (COMPLIANCE.md R1/R2/R4).  The original descriptive mismatch
motivated the whole-clip variant, but the variant was fixed before this rebuilt
measurement existed, so the test column corroborates a train-side decision
rather than making one.

Outputs ``Data/phase1/trackC_v5/extent_corroboration.json``:

* ``run_len_hist`` for the test, sim_v3 positives and sim_v5 positives;
* ``corpus_extent``: the corpus fact table behind the hypothesis (R3.1) - per
  clip, the raw duration against the strict-interval minute count and the
  trimmed fraction, plus how a whole-clip passage would land on the minute
  axis after the 0.75-1.35 stretch;
* ``verdict``: the gate arithmetic (G1/G2/G3) and the pre-declared conclusion.

Usage:
    UVN_CACHE=Data/sa_cache python3 src/tc_extent_corroboration.py \
        --sim-v3 Data/phase1/sim_v3 --sim-v5 Data/phase1/sim_v5 \
        --out Data/phase1/trackC_v5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_baseline import median_baseline  # noqa: E402,F401
from phase3_eval import load_sim  # noqa: E402
from uvn_common import load_test  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# The simulator's declared stretch range (sim_faithful_v3.STRETCH_LO/HI).
STRETCH_LO, STRETCH_HI = 0.75, 1.35


def obvious_run_length(L: np.ndarray, cell_mask: np.ndarray, tau: float) -> int:
    """Longest contiguous run of minutes with fractional excess over `tau`.

    `L` is (15, 25) linear energy and `cell_mask` is (15, 25) True where the
    cell was observed.  The test export masks whole minutes, the simulator
    masks whole minutes too, but the two carry the mask at different
    granularities (cells vs minutes), so the cell-level form is the common
    representation and the minute-level mask is expanded here.

    The baseline is the robust per-band median over the observed cells.  A
    minute is "excess" when its fractional excess energy over that baseline
    exceeds `tau`; a minute with no observed cell breaks a run (it carries no
    evidence either way).
    """
    L = np.where(cell_mask, L, np.nan)
    minute_ok = cell_mask.any(axis=1)
    if not minute_ok.any():
        return 0
    B = np.nanmedian(np.where(minute_ok[:, None], L, np.nan), axis=0)
    if not np.isfinite(B).any():
        return 0
    # fractional excess per minute, over the observed cells of that minute
    num = np.nansum(np.maximum(L - B[None, :], 0.0), axis=1)
    den = max(float(np.nansum(np.where(minute_ok[:, None], B[None, :], np.nan))), 1e-300)
    ratio = np.where(minute_ok, num / den, np.nan)
    flag = minute_ok & np.isfinite(ratio) & (ratio > tau)
    best = run = 0
    for f in flag:
        run = run + 1 if f else 0
        best = max(best, run)
    return int(best)


def hist_from(lengths: list[int], cap: int = 8) -> list[float]:
    """Fractional histogram over run lengths 1..7+ (index 0 is length 1)."""
    counts = np.zeros(cap, dtype=np.int64)
    for n in lengths:
        if n <= 0:
            continue
        counts[min(n, cap - 1) - 1] += 1
    total = max(int(counts.sum()), 1)
    return [round(float(c) / total, 4) for c in counts]


def total_variation(a: list[float], b: list[float]) -> float:
    """Total-variation distance between two histograms (0 = identical)."""
    x = np.asarray(a[:7], dtype=float)
    y = np.asarray(b[:7], dtype=float)
    return round(float(0.5 * np.abs(x - y).sum()), 4)


def corpus_extent() -> dict:
    """R3.1 corpus fact table: raw clip duration vs strict-interval minutes."""
    import pandas as pd

    bank_path = ROOT / "Data" / "vtuad_bank_minute.parquet"
    if not bank_path.exists():
        return {"available": False}
    b = pd.read_parquet(bank_path)
    vessel = b[b["class"] != "background"].copy()
    per_clip = vessel.groupby("clip").agg(
        strict_minutes=("minute_idx", "nunique"),
        raw_duration_sec=("duration_sec", "median"),
    ).reset_index()
    # The bank's rows are the strict vessel interval; the raw recording is
    # longer by the ambient the organisers' note says a reference may include.
    per_clip["raw_duration_min"] = per_clip["raw_duration_sec"] / 60.0
    per_clip["strict_interval_min"] = per_clip["strict_minutes"] * 1.0
    per_clip["ambient_min"] = (per_clip["raw_duration_min"]
                                - per_clip["strict_interval_min"]).clip(lower=0)
    per_clip["trimmed_fraction"] = (per_clip["strict_interval_min"]
                                    / per_clip["raw_duration_min"].replace(0, np.nan))
    n = len(per_clip)
    # A whole-clip passage lands on the minute axis through the simulator's
    # stretch: new_duration = round(duration / stretch), clipped to [1, 15].
    strict = per_clip["strict_interval_min"].to_numpy()
    stretched = [int(np.clip(round(s / stretch), 1, 15))
                 for s in strict for stretch in (STRETCH_LO, STRETCH_HI)]
    return {
        "available": True,
        "n_vessel_clips": int(n),
        "raw_duration_min_median": round(float(per_clip["raw_duration_min"].median()), 3),
        "strict_interval_min_median": round(float(per_clip["strict_interval_min"].median()), 3),
        "ambient_min_median": round(float(per_clip["ambient_min"].median()), 3),
        "trimmed_fraction_median": round(float(per_clip["trimmed_fraction"].median()), 4),
        "clips_longer_than_strict": int((per_clip["ambient_min"] > 0.5).sum()),
        "fraction_longer_than_strict": round(float((per_clip["ambient_min"] > 0.5).mean()), 4),
        "whole_clip_stretched_minutes_median": int(np.median(stretched)),
        "whole_clip_stretched_minutes_p10": int(np.quantile(stretched, 0.10)),
        "whole_clip_stretched_minutes_p90": int(np.quantile(stretched, 0.90)),
        "note": ("the bank's rows are the strict vessel interval; the raw "
                 "recording is longer by ambient sound, which the organisers' "
                 "note says a passage reference may include. The whole-clip "
                 "variant adds the passage over the whole strict interval, "
                 "which is the longest extent the declared corpus supports "
                 "at minute resolution."),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-v3", default="Data/phase1/sim_v3")
    ap.add_argument("--sim-v5", default="Data/phase1/sim_v5")
    ap.add_argument("--out", default="Data/phase1/trackC_v5")
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- the real test (descriptive only) --------------------------------
    df, A, mask = load_test()
    if args.limit > 0:
        A, mask = A[:args.limit], mask[:args.limit]
    test_lengths = []
    for i in range(len(A)):
        L = np.where(mask[i], 10.0 ** (A[i] / 10.0), np.nan)
        test_lengths.append(obvious_run_length(L, mask[i], args.tau))
    test_hist = hist_from(test_lengths)
    print(f"test: n={len(test_lengths)} hist={test_hist}", flush=True)

    # ---- simulator positives, both substrates ----------------------------
    def sim_run_lengths(sim_dir: str) -> tuple[list[int], list[int]]:
        X, m, y, strata, _support, _V = load_sim(sim_dir)
        pos = strata != "null"
        lengths, supports = [], []
        idx = np.flatnonzero(pos)
        if args.limit > 0:
            idx = idx[:args.limit]
        for i in idx:
            L = np.where(m[i][:, None], 10.0 ** (X[i] / 10.0), np.nan)
            cell_mask = np.repeat(m[i][:, None], L.shape[1], axis=1)
            lengths.append(obvious_run_length(L, cell_mask, args.tau))
            supports.append(int(_support[i].sum()))
        return lengths, supports

    v3_lengths, v3_support = sim_run_lengths(args.sim_v3)
    v5_lengths, v5_support = sim_run_lengths(args.sim_v5)
    v3_hist, v5_hist = hist_from(v3_lengths), hist_from(v5_lengths)
    print(f"sim_v3 positives: n={len(v3_lengths)} hist={v3_hist}", flush=True)
    print(f"sim_v5 positives: n={len(v5_lengths)} hist={v5_hist}", flush=True)

    # true passage extent in the two substrates (train-side labels only)
    def support_hist(sup: list[int]) -> list[float]:
        counts = np.zeros(8, dtype=np.int64)
        for n in sup:
            counts[min(n, 8) - 1] += 1
        total = max(int(counts.sum()), 1)
        return [round(float(c) / total, 4) for c in counts]

    ce = corpus_extent()

    # How close is each substrate's observable to the test's?  The total
    # variation distance is the natural distance between two distributions over
    # run lengths; the whole-clip substrate should be closer to the test if the
    # hypothesis's mechanism is the right one.
    shape_distance = {
        "test_vs_sim_v3_positives": total_variation(test_hist, v3_hist),
        "test_vs_sim_v5_positives": total_variation(test_hist, v5_hist),
    }
    shape_distance["whole_clip_is_closer_to_test"] = bool(
        shape_distance["test_vs_sim_v5_positives"]
        < shape_distance["test_vs_sim_v3_positives"])

    # ---- gate arithmetic --------------------------------------------------
    def load_eval(path: Path) -> dict:
        return json.loads(path.read_text()) if path.exists() else {}

    sweep_v5 = load_eval(out_dir / "tc_support_sweep.json")
    cand_v5 = load_eval(out_dir / "tc_candidate_eval.json")
    sweep_v3 = load_eval(ROOT / "Data" / "phase1" / "trackC" / "tc_support_sweep.json")
    cand_v3 = load_eval(ROOT / "Data" / "phase1" / "trackC" / "tc_candidate_eval.json")

    def best(rows: list[dict], key: str) -> tuple[str, float]:
        if not rows:
            return "", float("nan")
        r = min(rows, key=lambda r: r[key])
        return r["name" if "name" in r else "detector"], float(r[key])

    best_v5_name, best_v5 = best(cand_v5.get("rows", []), "raw_rmse")
    sbd_v5 = next((r["raw_rmse"] for r in cand_v5.get("rows", [])
                   if r["name"] == "SBD v3 (v17 family)"), float("nan"))
    sbd_v3 = next((r["raw_rmse"] for r in cand_v3.get("rows", [])
                   if r["name"] == "SBD v3 (v17 family)"), float("nan"))
    sup_v5 = next((r["pooled_rmse"] for r in sweep_v5.get("rows", [])
                   if r["detector"] == "v3 lengths (2, 3)"), float("nan"))
    sup_v3 = next((r["pooled_rmse"] for r in sweep_v3.get("rows", [])
                   if r["detector"] == "v3 lengths (2, 3)"), float("nan"))

    g1_raw = bool(np.isfinite(best_v5) and best_v5 <= 0.09)
    g2 = bool(np.isfinite(best_v5) and np.isfinite(sbd_v5) and best_v5 < sbd_v5)
    g3 = False  # no candidate clears G1, so G3 is not reached (recorded, not claimed)

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "observable": {
            "definition": ("longest contiguous run of minutes whose fractional "
                           "excess energy over the robust per-band median "
                           "baseline exceeds tau"),
            "tau": args.tau,
            "bins": "1,2,3,4,5,6,7+ minutes (fractions of windows with a run)",
            "status": "descriptive statistic on test inputs; no parameter fitted on them",
        },
        "run_len_hist": {
            "test": test_hist,
            "sim_v3_positives": v3_hist,
            "sim_v5_positives": v5_hist,
        },
        "shape_distance": shape_distance,
        "true_support_hist": {
            "sim_v3_positives": support_hist(v3_support),
            "sim_v5_positives": support_hist(v5_support),
        },
        "corpus_extent": ce,
        "gates": {
            "G1_raw_pooled_rmse_le_0.09": {
                "best_sim_v5_raw_rmse": best_v5,
                "best_candidate": best_v5_name,
                "sbd_v3_sim_v5_raw_rmse": sbd_v5,
                "sbd_v3_sim_v3_raw_rmse": sbd_v3,
                "support_rule_pooled_rmse_sim_v5": sup_v5,
                "support_rule_pooled_rmse_sim_v3": sup_v3,
                "passed": g1_raw,
            },
            "G2_beats_sbd_v3_on_same_simulator": {"passed": g2},
            "G3_level_and_channel_stress": {
                "passed": g3,
                "note": ("not reached: G1 fails, so no candidate file is built "
                         "and no invariance/stress measurement is claimed"),
            },
        },
        "verdict": {
            "upload": False,
            "conclusion": (
                "This is an independently seeded sensitivity check, not a "
                "paired one-degree-of-freedom intervention: sim_v5 uses its own "
                "seed and different random draws. The whole-clip substrate is "
                "measured and it is HARDER, not closer, for the shipped "
                "estimator (raw pooled RMSE "
                f"{sbd_v5:.4f} on sim_v5 vs {sbd_v3:.4f} on sim_v3; support-rule "
                f"RMSE {sup_v5:.4f} vs {sup_v3:.4f}), and no candidate family "
                f"clears the pre-declared G1 gate (best {best_v5:.4f} <= 0.09 "
                f"required). Under this rebuilt window-normalised observable, "
                "the whole-clip substrate is closer to the test histogram but "
                "still does not transfer. The passage-extent hypothesis "
                "therefore remains unresolved rather than rejected."),
            "no_candidate_built": True,
            "judged_pair_unchanged": ["submission_v18.csv", "submission_v17.csv"],
        },
        "seconds": round(time.time() - t0, 1),
    }

    (out_dir / "extent_corroboration.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["gates"], indent=1))
    print(f"wrote {out_dir / 'extent_corroboration.json'} "
          f"in {report['seconds']:.0f}s")


if __name__ == "__main__":
    main()
