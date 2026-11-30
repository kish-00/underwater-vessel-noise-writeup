"""Validate a Zindi submission file for the Underwater Vessel Noise challenge.

Checks the exact format the leaderboard expects:
  exactly 3 columns (ID, share_added_vessel, score_added_vessel),
  1500 rows, IDs matching Data/Test.csv in order,
  all values finite and inside [0, 1].

Usage:
  python3 src/validate_submission.py <submission.csv> [--incumbent submission.csv]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "Data" / "Test.csv"
EXPECTED_COLS = ["ID", "share_added_vessel", "score_added_vessel"]
N_ROWS = 1500


def validate(path: str) -> pd.DataFrame:
    sub = pd.read_csv(path, dtype={"ID": str})
    test = pd.read_csv(TEST_PATH, dtype={"ID": str})

    errs = []
    if list(sub.columns) != EXPECTED_COLS:
        errs.append(f"columns are {list(sub.columns)}, expected {EXPECTED_COLS}")
    if len(sub) != N_ROWS:
        errs.append(f"row count {len(sub)}, expected {N_ROWS}")
    if len(test) != N_ROWS:
        errs.append(f"TEST row count {len(test)}, expected {N_ROWS}")
    if "ID" in sub.columns and "ID" in test.columns:
        if sub["ID"].tolist() != test["ID"].tolist():
            n_bad = sum(a != b for a, b in zip(sub["ID"], test["ID"]))
            errs.append(f"ID mismatch: {n_bad} rows differ from Test.csv "
                        f"(order or value); set equality: "
                        f"{set(sub['ID']) == set(test['ID'])}")
    for c in EXPECTED_COLS[1:]:
        if c in sub.columns:
            v = sub[c].to_numpy(dtype=float)
            if not np.isfinite(v).all():
                errs.append(f"{c} has {int((~np.isfinite(v)).sum())} non-finite values")
            if (v < 0).any() or (v > 1).any():
                errs.append(f"{c} out of [0,1]: min={v.min():.4f} max={v.max():.4f}")

    print(f"file: {path}")
    print(f"shape: {sub.shape}")
    if "share_added_vessel" in sub.columns:
        s = sub["share_added_vessel"].to_numpy(dtype=float)
        print(f"share: mean={s.mean():.4f} std={s.std():.4f} min={s.min():.4f} "
              f"max={s.max():.4f} rms={np.sqrt((s**2).mean()):.4f}")
        qs = [0, 5, 25, 50, 75, 95, 100]
        print("share quantiles:", {q: round(float(np.percentile(s, q)), 4) for q in qs})
        print("share hist:", np.histogram(s, bins=10, range=(0, 1))[0].tolist())
    if "score_added_vessel" in sub.columns:
        sc = sub["score_added_vessel"].to_numpy(dtype=float)
        print(f"score: mean={sc.mean():.4f} std={sc.std():.4f} "
              f"min={sc.min():.4f} max={sc.max():.4f}")

    if errs:
        print("\nFAILED:")
        for e in errs:
            print("  -", e)
        raise SystemExit(1)
    print("\nVALIDATION PASSED")
    return sub


def compare(path: str, incumbent: str | None):
    if not incumbent:
        return
    inc = pd.read_csv(incumbent, dtype={"ID": str})
    new = pd.read_csv(path, dtype={"ID": str})
    if "share_added_vessel" not in inc.columns or "share_added_vessel" not in new.columns:
        return
    a = inc["share_added_vessel"].to_numpy(dtype=float)
    b = new["share_added_vessel"].to_numpy(dtype=float)
    if not np.array_equal(inc["ID"].to_numpy(), new["ID"].to_numpy()):
        print("\nNOTE: ID order differs from the incumbent; comparison skipped")
        return
    print(f"\nvs incumbent {incumbent}:")
    print(f"  pearson r = {np.corrcoef(a, b)[0, 1]:.4f}")
    print(f"  rmse = {np.sqrt(np.mean((a - b)**2)):.4f}")
    print(f"  incumbent mean {a.mean():.4f} -> new mean {b.mean():.4f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    inc = None
    if "--incumbent" in args:
        i = args.index("--incumbent")
        inc = args[i + 1]
        args = args[:i] + args[i + 2:]
    validate(args[0])
    if inc:
        compare(args[0], inc)
