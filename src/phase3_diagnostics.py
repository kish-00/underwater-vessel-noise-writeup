"""Consolidate every Track B measurement into one reproducible numbers file.

Write-up numbers must come from a script, not from a session. This script
re-reads the stored Track B artefacts plus `Data/phase1/sim_v3` (the labelled
simulator) and writes `Data/phase1/phase3/writeup_numbers.json`, which
`src/writeup_pdf.py` merges into the document's number source.

Nothing here reads `Test.csv` for anything but *descriptive* counts, and no
leaderboard value enters any model: the only leaderboard-derived numbers are the
published public scores of our own submissions, which are labelled as such.

Usage:
  python3 src/phase3_diagnostics.py [--out Data/phase1/phase3/writeup_numbers.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase3_baseline import (local_linear_baseline, minute_excess_ratio)

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "Data" / "phase1" / "phase3"
SIM = ROOT / "Data" / "phase1" / "sim_v3"


def load_sim():
    X, MK, Y, SUP, STR = [], [], [], [], []
    for p in sorted(glob.glob(str(SIM / "part_*.npz"))):
        d = np.load(p)
        X.append(d["X_obs"])
        MK.append(d["mask"])
        Y.append(d["share_observed"])
        SUP.append(d["support"])
        STR.append([r["stratum"] for r in
                    (json.loads(l) for l in open(p.replace(".npz", ".jsonl")))])
    return (np.concatenate(X).astype(np.float64), np.concatenate(MK),
            np.concatenate(Y), np.concatenate(SUP),
            np.array([s for lst in STR for s in lst]))


def auc(score, label):
    s = np.argsort(score)
    r = np.empty(len(score))
    r[s] = np.arange(1, len(score) + 1)
    n1 = int(label.sum())
    n0 = len(label) - n1
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(P3 / "writeup_numbers.json"))
    args = ap.parse_args()
    t0 = time.time()

    X, MK, Y, SUP, STR = load_sim()
    pos = STR != "null"
    cov = np.load(P3 / "bg_cov.npz")
    Sigma = cov["Sigma"]
    Sinv = np.linalg.inv(Sigma + 1e-6 * np.trace(Sigma) / 25 * np.eye(25))
    ev = cov["ev"]

    out: dict = {
        "seed": int(cov["seed"]),
        "cov": {
            "n_minutes": int(cov["n_minutes"]),
            "pc1_fraction": float(ev[0] / ev.sum()),
            "pc1_3_fraction": float(ev[:3].sum() / ev.sum()),
            "pc1_5_fraction": float(ev[:5].sum() / ev.sum()),
            "median_band_variance_db2": float(np.median(np.diag(Sigma))),
        },
    }

    # ---------------- per-minute support-detection AUC --------------------
    raw, mah, res = [], [], []
    for i in range(len(X)):
        m = MK[i]
        if m.sum() < 4:
            continue
        L = np.where(m[:, None], 10.0 ** (X[i] / 10.0), 0.0)
        B = local_linear_baseline(L, m, np.zeros(15, dtype=bool))
        r = minute_excess_ratio(L, B)
        D = np.where(m[:, None], 10.0 * np.log10(np.maximum(L, 1e-300) /
                                                np.maximum(B, 1e-300)), np.nan)
        for t in range(15):
            if not m[t]:
                continue
            d = np.nan_to_num(D[t])
            raw.append(float(r[t]))
            mah.append(float(np.sqrt(max(d @ Sinv @ d, 0.0))) / 5.0)
            Vk = np.linalg.eigh(Sigma)[1][:, :3]
            P = Vk @ Vk.T
            res.append(float(np.linalg.norm(d - P @ d) ** 2))
    labels = np.array([s for i, sup in enumerate(SUP)
                       for t, s in enumerate(sup) if MK[i][t]])
    out["support_detection_auc"] = {
        "raw_fractional_excess": auc(np.array(raw), labels),
        "mahalanobis_whitened": auc(np.array(mah), labels),
        "energy_outside_top3_pcs": auc(np.array(res), labels),
        "n_minutes": int(len(labels)),
    }

    # ---------------- baseline polynomial order (oracle support) ----------
    t = np.arange(15.0)
    orders = {}
    for deg in (1, 2, 3):
        s = np.zeros(len(Y))
        for i in range(len(Y)):
            if not SUP[i].any():
                continue
            L = np.where(MK[i][:, None], 10.0 ** (X[i] / 10.0), 0.0)
            use = MK[i] & ~SUP[i]
            Ydb = np.where(use[:, None], 10 * np.log10(np.maximum(L, 1e-300)), 0.0)
            Xd = np.vander(t, deg + 1, increasing=True)[use]
            sc = float(np.trace(Xd.T @ Xd)) / (deg + 1)
            A = Xd.T @ Xd + 1e-6 * max(sc, 1.0) * np.eye(deg + 1)
            try:
                coef = np.linalg.solve(A, Xd.T @ Ydb[use])
            except np.linalg.LinAlgError:
                continue
            Bt = 10.0 ** ((np.vander(t, deg + 1, increasing=True) @ coef) / 10.0)
            E = np.where(SUP[i][:, None], np.maximum(L - Bt, 0.0), 0.0)
            tot = np.nansum(np.where(MK[i][:, None], L, np.nan))
            s[i] = float(np.clip(E.sum() / max(tot, 1e-300), 0, 1))
        orders[f"deg{deg}"] = {
            "pooled": float(np.sqrt(np.mean((s - Y) ** 2))),
            "positives": float(np.sqrt(np.mean((s[pos] - Y[pos]) ** 2)))}
    out["baseline_polynomial_order"] = orders

    # ---------------- rank-1 shape consistency ---------------------------
    rng = np.random.default_rng(0)
    f_true, f_shift, f_rand = [], [], []
    for i in range(400):
        sup = SUP[i]
        k = int(sup.sum())
        if k == 0 or k > 6:
            continue
        L = np.where(MK[i][:, None], 10.0 ** (X[i] / 10.0), 0.0)
        B = local_linear_baseline(L, MK[i], sup)
        E = np.where(sup[:, None], np.maximum(L - B, 0.0), 0.0)
        if E.sum() <= 0:
            continue
        sv = np.linalg.svd(E, compute_uv=False)
        f_true.append(float(sv[0] ** 2 / (sv ** 2).sum()))
        off = int(np.argmax(sup))
        for dlt in (-1, 1):
            o = off + dlt
            r = np.zeros(15, dtype=bool)
            if 0 <= o and o + k <= 15:
                r[o:o + k] = True
                Bs = local_linear_baseline(L, MK[i], r)
                Es = np.where(r[:, None], np.maximum(L - Bs, 0.0), 0.0)
                if Es.sum() > 0:
                    sv = np.linalg.svd(Es, compute_uv=False)
                    f_shift.append(float(sv[0] ** 2 / (sv ** 2).sum()))
        for _ in range(2):
            o = int(rng.integers(0, 15 - k + 1))
            r = np.zeros(15, dtype=bool)
            r[o:o + k] = True
            Bs = local_linear_baseline(L, MK[i], r)
            Es = np.where(r[:, None], np.maximum(L - Bs, 0.0), 0.0)
            if Es.sum() > 0:
                sv = np.linalg.svd(Es, compute_uv=False)
                f_rand.append(float(sv[0] ** 2 / (sv ** 2).sum()))
    def med(v):
        return float(np.median(v)) if v else None

    out["rank1_shape_fraction"] = {
        "true_support": med(f_true), "shifted_support": med(f_shift),
        "random_run": med(f_rand)}

    # ---------------- stored artefact numbers ----------------------------
    for name, path in [("template_fit", ROOT / "Data" / "phase1" / "phase3_templatefit" / "fit_report.json"),
                       ("profile_match", P3 / ".." / "phase3_template" / "match_report.json"),
                       ("eval", P3 / "eval.json"),
                       ("bg_cov_report", P3 / "bg_cov_report.json")]:
        if Path(path).exists():
            out[name] = json.loads(Path(path).read_text())

    # published public scores of our own submissions (labelled, never model inputs)
    out["published"] = {
        "submission_v13_public_score": 0.763199315,
        "submission_v13_sim_pooled_rmse": 0.12961334989815243,
        "submission_v13_public_rmse": 0.2368,
        "all_zeros_public_score": 0.753867825,
        "incumbent_public_score": 0.767826604,
        "submission_v17_public_score": 0.786469966,
        "submission_v17_shrinkage_k": 0.50,
        "submission_v18_public_score": 0.795307093,
        "submission_v18_shrinkage_k": 0.35,
        "submission_v19_public_score": 0.771864441,
        "submission_v19_shrinkage_k": 0.65,
        "submission_v30_public_score": 0.811777124,
        "submission_v30_share_rmse": 0.18822875,
        "submission_v30_evidence_auc": 0.502577777,
        "submission_v33_public_score": 0.805057221,
        "submission_v33_share_rmse": 0.194942778,
        "submission_v33_evidence_auc": 0.532711111,
        "judged_pair": ["submission_v30.csv",
                        "highest public score of submission_v33/v35/v36"],
        "judged_pair_rule": "slot 1 fixed (submission_v30.csv); slot 2 = the "
                             "higher-scoring of the engine and the two pre-built "
                             "convex-blend tickets by public score (COMPLIANCE 5 "
                             "selection; no weight fitted to those scores)",
        "target_mean": 0.130787,
        "target_mean_sq": 0.060730,
        "target_sd": 0.208865,
        "best_constant_score": 0.791135,
        "twin_coverage_masked": 0.175,
        "provenance_best_nb_dist": 0.312,
        "provenance_best_next_dist": 0.878,
        "note": "public scores of our own finished submissions; recorded for the "
                "transfer-loss statement and the pre-declared shrinkage-grid "
                "report only, never used as an estimator input",
    }

    # ---------------- Track C (E1-E8): the measured closure ---------------
    tc_dir = ROOT / "Data" / "phase1" / "trackC"

    def _load(name: str) -> dict:
        p = tc_dir / name
        return json.loads(p.read_text()) if p.exists() else {}

    def _load_v5(name: str) -> dict:
        """The passage-extent track's own directory; sim_v3 is never touched."""
        p = ROOT / "Data" / "phase1" / "trackC_v5" / name
        return json.loads(p.read_text()) if p.exists() else {}

    out["track_c"] = {}
    TC = out["track_c"]

    # E6: the error ladder (from the support sweep + the E1/E3 oracle runs)
    e3 = _load("e3_background_bound.json")
    sup_sweep = _load("tc_support_sweep.json")
    cand = _load("tc_candidate_eval.json")
    traj = _load("tc_traj_support.json")
    e2c = _load("e2c_shape_match.json")

    if e3:
        TC["e3_background_bound"] = {
            "note": "oracle support; what each background model leaves",
            "raw": e3,
        }
    if sup_sweep:
        rows = {r["detector"]: r for r in sup_sweep["rows"]}
        v3 = rows.get("v3 lengths (2, 3)")
        l123 = rows.get("v3 lengths (1, 2, 3)")
        TC["e6_support_sweep"] = {
            "n": sup_sweep["n_rows"],
            "v3": {k: v3[k] for k in
                   ("exact_support_rate", "mean_jaccard", "pooled_rmse")},
            "v3_with_length1": ({k: l123[k] for k in
                                 ("exact_support_rate", "mean_jaccard",
                                  "pooled_rmse", "bias")} if l123 else None),
        }
    if cand:
        e7rows = [{"name": r["name"], "raw_rmse": r["raw_rmse"],
                   "raw_corr": r["raw_corr"], "shrunk_rmse": r["shrunk_rmse"]}
                  for r in cand["rows"]]
        blend = _load("tc_combine_eval.json")
        if blend:
            e7rows += [{"name": r["name"], "raw_rmse": r["raw_rmse"],
                        "raw_corr": r["raw_corr"], "shrunk_rmse": r["shrunk_rmse"]}
                       for r in blend["rows"] if "*" not in r["name"]]
        TC["e7_family_sweep"] = {
            "k": cand["k"], "target": cand["target"], "n_rows": cand["n_rows"],
            "rows": e7rows,
        }
    if traj:
        TC["e8_trajectory_closure"] = {
            "rows": [{"detector": r["detector"],
                      "exact_support_rate": r["exact_support_rate"],
                      "mean_jaccard": r["mean_jaccard"],
                      "pooled_rmse": r["pooled_rmse"],
                      "null_rmse": r["null_rmse"]} for r in traj["rows"]],
            "oracle_shape_pearson_note": traj["design_notes"][0]
            if traj.get("design_notes") else "",
        }
    if e2c:
        TC["e2c_shape_match"] = {
            "test_residual_db_median": e2c["test_residual_db"][
                "quantiles_0_01_05_10_25_50_75_90_99_100"][5],
            "test_residual_db_best": e2c["test_residual_db"]["best"],
            "unrelated_archive_rows_db_median":
                e2c["control_unrelated_archive_rows_db"]["median"],
            "control_literal_db_best": e2c["control_simulator_null_minutes"]["best"],
            "control_channel3db_median": e2c["control_archive_plus_3dB_channel"][
                "quantiles_0_01_05_10_25_50"][5],
            "windows_with_minute_below_1dB":
                f"{e2c['test_residual_db']['windows_with_a_minute_below_1dB']}"
                f" / {e2c['test_residual_db']['n_windows']}",
            "adjacent_consecutive_fraction":
                e2c["index_adjacency"]["consecutive_fraction"],
            "adjacent_median_gap": e2c["index_adjacency"]["median_gap"],
            "n_test_minutes": e2c["n_test_minutes"],
            "verdict": ("No observed test minute is a literal full-band archive "
                        "match. The shape search does not exclude per-band "
                        "channelled archive provenance, because removing the "
                        "per-row mean does not remove a 25-band channel."),
        }
    # E9: the passage-extent research track (whole-clip substrate, sim_v5).
    # The original descriptive E6 mismatch motivated the variant; it was built
    # before the rebuilt E9 measurement. The two substrates are independently
    # seeded, so this is a sensitivity check rather than a causal, paired test.
    # No test-side quantity was fitted to select the variant.
    ext = _load_v5("extent_corroboration.json")
    if ext:
        TC["e9_passage_extent"] = {
            "observable": ext["observable"],
            "run_len_hist": ext["run_len_hist"],
            "shape_distance": ext.get("shape_distance", {}),
            "true_support_hist": ext["true_support_hist"],
            "corpus_extent": ext["corpus_extent"],
            "gates": ext["gates"],
            "verdict": ext["verdict"],
        }
    TC["verdict"] = ("Track C is closed with a no-upload verdict: the support "
                     "lever (E6 detectors, E8 trajectory matching) and the "
                     "background lever (E7 template fit) were measured end to "
                     "end and none beats the shipped SBD v3 family materially; "
                     "the archive lookup excludes literal full-band matches "
                     "(E2 levels; E2 shape is not channel-invariant, so "
                     "channelled archive provenance is not excluded).")

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: (v if not isinstance(v, dict) else "...")
                      for k, v in out.items()}, indent=1)[:1500])
    print(f"\nwrote {args.out} in {time.time()-t0:.0f}s")
    print("simulator-effect keys:", list(out.keys()))


if __name__ == "__main__":
    main()
