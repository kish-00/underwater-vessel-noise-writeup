"""COMPLIANCE AUDIT - NOT PART OF ANY SUBMISSION.

Track C, experiment E2: can a test window's background be recovered from the
released SA archive?

**This script produced no submission and must never produce one.** It is kept in
the repository because its result is a disclosed finding (see `COMPLIANCE.md`
R3 and the "Background leakage" section of the write-up), and a disclosed
finding has to be reproducible.

Why the search is tolerant
---------------------------
The export stores the *mixture* rounded to one decimal, so even a background
minute that came from the archive verbatim differs from the archive row by up
to 0.1 dB in every band. An exact-match census therefore cannot find the
source; the audit instead asks, for every test minute, how many of its 25 bands
can be matched to a single archive row within 0.1 dB, and whether the minutes
of a window are explained by one contiguous 15-minute run of one recording.

What it found
-------------
Run it; the numbers are written to `Data/phase1/trackC/e2_archive_match.json`.
The summary is recorded in `R6_RUNLOG.md`.

Why the route is not used either way
------------------------------------
`COMPLIANCE.md` R3 states: "Do not use hidden answers, source identities or
unreleased backgrounds". Recovering which released recording each test window
came from is recovering a *source identity*, so this route is out of scope for
every submission this project makes, whatever the audit finds. The organisers
were asked to rule on the wording (challenge discussion threads 36407 / 36506 /
36712); the decision does not depend on the answer.

Usage:
  python3 src/tc_leak_audit.py [--out Data/phase1/trackC]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uvn_common import N_BANDS, N_MINUTES, band_columns_for  # noqa: E402

# The export rounds to one decimal; the mixture rounding can move a value by
# up to 0.05 dB, so an archive row may differ from the export by 0.1 dB.
TOL_DB = 0.1


def codes(arr: np.ndarray) -> np.ndarray:
    """(n, 25) int16 code = round(value * 10), i.e. the 0.1 dB grid."""
    return np.round(np.asarray(arr, dtype=np.float64) * 10.0).astype(np.int16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Data/phase1/trackC")
    args = ap.parse_args()
    t0 = time.time()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from uvn_common import load_sa_archive, load_test
    test_df, tmat, obs = load_test()

    sa = load_sa_archive()
    bcols = band_columns_for(sa.columns)
    sa = sa.sort_values(["site", "recorder", "t"]).reset_index(drop=True)
    sa_arr = sa[bcols].to_numpy(dtype=np.float64)
    site = sa["site"].to_numpy()
    recorder = sa["recorder"].to_numpy()
    print(f"archive rows {len(sa):,}  test rows {len(test_df):,}  ({time.time()-t0:.0f}s)",
          flush=True)

    A = codes(sa_arr)                                   # (1.7M, 25) int16
    obs_min = obs.all(axis=2)                           # (n, 15)

    # per band: code -> archive row indices
    index: list[dict[int, np.ndarray]] = []
    for b in range(N_BANDS):
        col = A[:, b]
        order = np.argsort(col, kind="stable")
        vals = col[order]
        uniq, starts = np.unique(vals, return_index=True)
        groups = np.split(order, starts[1:])
        index.append({int(v): g for v, g in zip(uniq, groups, strict=True)})
    print(f"built per-band index ({time.time()-t0:.0f}s)", flush=True)

    def candidates_for(t_row: np.ndarray, n_anchor: int = 6) -> np.ndarray:
        """Archive rows matching as many bands as possible within TOL_DB.

        The candidate set is built by intersecting the `n_anchor` rarest bands
        (a source row has to agree on those to survive), and the survivors are
        then scored on all 25 bands. Requiring agreement on *all* 25 bands to
        generate a candidate would make the search blind to near-matches, which
        is exactly what the audit has to measure.
        """
        c = codes(t_row)
        per_band = []
        for b in range(N_BANDS):
            wanted = [c[b] + d for d in (-1, 0, 1)]
            parts = [index[b][w] for w in wanted if w in index[b]]
            if not parts:
                continue
            per_band.append(np.concatenate(parts) if len(parts) > 1 else parts[0])
        if not per_band:
            return np.empty(0, dtype=np.int64)
        per_band.sort(key=len)
        cand = per_band[0]
        for other in per_band[1:n_anchor]:
            if cand.size == 0:
                break
            cand = np.intersect1d(cand, other, assume_unique=False)
        return cand

    # ---- per test minute: how many bands can be matched? -------------------
    best_bands = np.zeros((len(test_df), N_MINUTES), dtype=np.int16)
    best_row = np.full((len(test_df), N_MINUTES), -1, dtype=np.int64)
    for r in range(len(test_df)):
        for m in range(N_MINUTES):
            if not obs_min[r, m]:
                continue
            cand = candidates_for(tmat[r, m])
            if cand.size == 0:
                continue
            d = np.abs(sa_arr[cand] - tmat[r, m][None, :])
            nmatch = (d <= TOL_DB + 1e-9).sum(axis=1)
            k = int(np.argmax(nmatch))
            best_bands[r, m] = nmatch[k]
            best_row[r, m] = cand[k]
        if r % 200 == 0:
            print(f"  minute match {r}/{len(test_df)} ({time.time()-t0:.0f}s)", flush=True)

    hist = {int(k): int(v) for k, v in zip(*np.unique(best_bands[obs_min], return_counts=True),
                                           strict=True)}
    print("\nbest per-minute band-match count histogram:", hist, flush=True)

    # ---- can one contiguous archive run explain a whole window? ------------
    aligned = 0
    run_lengths: dict[int, int] = {}
    for r in range(len(test_df)):
        cand_starts = set()
        for m in range(N_MINUTES):
            p = best_row[r, m]
            if p >= 0 and best_bands[r, m] >= 20:
                s = int(p) - m
                if 0 <= s and s + N_MINUTES <= len(sa_arr):
                    cand_starts.add(s)
        best = None
        for s in cand_starts:
            win = sa_arr[s:s + N_MINUTES]
            if not np.isfinite(win).all():
                continue
            if not (site[s] == site[s + N_MINUTES - 1]
                    and recorder[s] == recorder[s + N_MINUTES - 1]):
                continue
            d = np.abs(win - tmat[r])
            nmatch = (d <= TOL_DB + 1e-9).sum(axis=1)
            covered = int(nmatch[obs_min[r]].sum())
            total = int(obs_min[r].sum()) * N_BANDS
            if best is None or covered > best[0]:
                best = (covered, total, nmatch)
        if best is None:
            continue
        covered, total, nmatch = best
        if covered == total:
            aligned += 1
            gaps = np.where((nmatch < N_BANDS) & obs_min[r])[0]
            if len(gaps):
                run_lengths[int(len(gaps))] = run_lengths.get(int(len(gaps)), 0) + 1
            else:
                run_lengths[0] = run_lengths.get(0, 0) + 1

    print(f"windows fully explained by one contiguous archive run "
          f"(every band within {TOL_DB} dB): {aligned}/{len(test_df)}")
    print("length of the unexplained minute-run, per explained window:", run_lengths)

    report = {
        "test_rows": int(len(test_df)),
        "archive_rows": int(len(sa)),
        "tolerance_db": TOL_DB,
        "per_minute_best_band_match_histogram": hist,
        "windows_fully_explained_by_one_archive_run": int(aligned),
        "unexplained_run_length_histogram": run_lengths,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "e2_archive_match.json").write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out_dir / 'e2_archive_match.json'} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
