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
from phase3_baseline import (local_linear_baseline, mahalanobis_minutes,   # noqa: E402
                             minute_excess_ratio, median_baseline)

ROOT = Path(__file__).resolve().parents[1]
P3 = ROOT / "Data" / "phase1" / "phase3"
SIM = ROOT / "Data" / "phase1" / "sim_v3"


def load_sim():
    X, MK, Y, SUP, STR = [], [], [], [], []
    for p in sorted(glob.glob(str(SIM / "part_*.npz"))):
        d = np.load(p)
        X.append(d["X_obs"]); MK.append(d["mask"]); Y.append(d["share_observed"])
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
    med = lambda v: float(np.median(v)) if v else None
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
        "note": "public scores of our own finished submissions; recorded for the "
                "transfer-loss statement only, never used as an estimator input",
    }

    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: (v if not isinstance(v, dict) else "...")
                      for k, v in out.items()}, indent=1)[:1500])
    print(f"\nwrote {args.out} in {time.time()-t0:.0f}s")
    print("simulator-effect keys:", list(out.keys()))


if __name__ == "__main__":
    main()