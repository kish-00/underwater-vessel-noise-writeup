"""Track W feature matrix + detector selection (train-side, cross-validated).

Builds the per-window feature matrix from the lab stats artifacts, fits
candidate detectors on the labelled simulator with K-fold cross-validation, and
scores each by the same quantity the leaderboard will reveal: E[Bq] (the
agreement between the calibrated posterior q and the hidden presence
indicator B), which under the two-valued truth is the detector's only lever.

    python -m src.trackW_features            # CV comparison table
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trackW_core import W_DIR                                   # noqa: E402
from trackW_calib import K_MOMENT, P_PRIOR, e_q2                # noqa: E402


def load(src: str):
    f = W_DIR / f"stats_{src}.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines()]


FEATURES = [
    ("cheap", "burst"), ("cheap", "low3"), ("cheap", "excess_frac"),
    ("d1", "score"), ("d1", "margin"), ("d1", "share_fit"), ("d1", "resid"),
    ("d1", "E_c_frac"), ("d1", "seg_len"),
    ("d2", "score"), ("d2", "margin"), ("d2", "share_fit"), ("d2", "resid"),
    ("d3", "score"), ("d3", "margin"), ("d3", "share_fit"),
]


def matrix(recs):
    X = []
    for r in recs:
        row = []
        for g, k in FEATURES:
            if g == "cheap":
                v = r["cheap"][k]
            else:
                v = r[g].get(k, np.nan)
                if not isinstance(v, (int, float)):
                    v = np.nan          # 'class' is str; seg_len is numeric
            row.append(v)
        X.append(row)
    return np.asarray(X, float)


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    sim = [r for r in load("sim") if "score" in r.get("d1", {})]
    X = matrix(sim)
    for lab, thr in (("share>=0.30", 0.30), ("share>=0.15", 0.15), ("any", 0.0)):
        y = np.array([r["share"] > thr for r in sim])
        print(f"\n=== label: {lab}  (p_sim = {y.mean():.3f}) ===")
        cands = {
            "logistic(full)": make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.5, max_iter=2000)),
            "logistic(burst+low3+d1score)": (X[:, :4],
                                             LogisticRegression(C=1.0,
                                                                max_iter=2000)),
            "histGB(full)": HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.06, max_depth=3,
                random_state=0),
        }
        kf = KFold(5, shuffle=True, random_state=0)
        for name, m in cands.items():
            if isinstance(m, tuple):
                Xi, mm = m[0], m[1]
            else:
                Xi, mm = X, m
            q = np.zeros(len(y))
            for tr, te in kf.split(Xi):
                mm.fit(Xi[tr], y[tr])
                q[te] = mm.predict_proba(Xi[te])[:, 1]
            ebq_sim = float(np.mean(q * y))
            eq2 = e_q2(q)
            # prior swap to the probe p and score under the two-valued truth
            shift = (np.log(P_PRIOR / (1 - P_PRIOR))
                     - np.log(y.mean() / (1 - y.mean())))
            qt = 1 / (1 + np.exp(-(np.log(np.clip(q, 1e-6, 1 - 1e-6) /
                                             (1 - np.clip(q, 1e-6, 1 - 1e-6)))
                                    + shift)))
            ebq = float(np.mean(qt * y))
            mstar = K_MOMENT * ebq / e_q2(qt)
            ceil = (K_MOMENT ** 2 * P_PRIOR
                    - (K_MOMENT * ebq) ** 2 / e_q2(qt)) ** 0.5
            print(f"  {name:30s} AUC-ish E[q*y]/min={ebq_sim / min(y.mean(), q.mean()):.3f} "
                  f"| swapped: E[Bq]/p={ebq / P_PRIOR:.3f} m*={mstar:.3f} "
                  f"ceiling={1 - ceil:.4f}")


if __name__ == "__main__":
    main()
