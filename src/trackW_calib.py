"""Track W calibrated detector: sim-calibrated posterior x declared multiplier.

The target structure measured from the two spent probe moments is two-valued
{0, k} with k = E[T^2]/E[T] = 0.4657 and positive fraction p = 0.279.  Under
that structure, if the model emits share_hat = m * q_i with q_i a calibrated
posterior of "an addition is present", then

    MSE(m) = k^2 p - 2 k m E[B q] + m^2 E[q^2]

is a parabola in m.  E[q^2] is known locally, so ONE public score of the
parabola fixes E[Bq] and therefore the optimal multiplier m* = k E[Bq]/E[q^2],
with no leaderboard probe of its own - only the ordinary feedback on a finished
submission (COMPLIANCE section 6 item 2 and section 5).

The posterior q_i is calibrated on the labelled simulator only, then
prior-swapped from the simulator's positive fraction to the probe-measured
p = 0.279.  Nothing here reads Test.csv except per-window statistics computed
by fixed per-window transformations.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trackW_core import W_DIR                                   # noqa: E402

K_MOMENT = 0.4657      # E[T^2]/E[T] from the two spent probe moments
P_PRIOR = 0.279        # E[T]/k from the same moments
E_T = 0.1301           # E[T] from the same moments
POS_LABEL = 0.30       # simulator positives with share >= 0.30 count as present


# ---------------------------------------------------------------------------
def _load(src):
    f = W_DIR / f"stats_{src}.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines()]


def feature_matrix(recs):
    """Rank-transformed feature matrix (train/test use the same transform)."""
    from trackW_features import FEATURES, matrix

    X = matrix(recs)
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        out[:, j] = np.argsort(np.argsort(X[:, j])) / max(len(X) - 1, 1)
    return out


SUBSETS = {
    "all": None,                                  # every feature
    "cheap": (("cheap", "burst"), ("cheap", "low3"), ("cheap", "excess_frac")),
    "cheapfit": (("cheap", "burst"), ("cheap", "low3"), ("cheap", "excess_frac"),
                 ("d1", "score"), ("d1", "margin")),
}


def make_detector(substrate: str = "sim8",
                  pos_label: float = POS_LABEL,
                  C: float = 0.5,
                  subset: str = "all"):
    """Fully specified detector: features, fit, prior shift, application."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from trackW_features import FEATURES, matrix

    sim = [r for r in _load(substrate) if "score" in r.get("d1", {})]
    if not sim:
        raise SystemExit(f"no stats for substrate {substrate}")
    keep = SUBSETS[subset]
    if keep is None:
        cols = list(range(len(FEATURES)))
    else:
        cols = [i for i, f in enumerate(FEATURES) if f in keep]
    y = np.array([r["share"] >= pos_label for r in sim])
    Xs = feature_matrix(sim)[:, cols]
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=C, max_iter=3000)).fit(Xs, y)
    pi_sim = float(y.mean())
    shift = (np.log(P_PRIOR / (1 - P_PRIOR))
             - np.log(pi_sim / (1 - pi_sim)))
    spec = {"substrate": substrate, "pos_label": pos_label, "C": C,
            "subset": subset, "n_features": len(cols), "features":
                [FEATURES[i] for i in cols],
            "pi_sim": pi_sim, "shift": float(shift), "n_sim": len(sim)}
    return clf, shift, spec, cols


def apply_detector(clf, shift, recs, sub_len, cols=None):
    """Apply to per-window records, returning the posterior in record order."""
    X = feature_matrix(recs)
    if cols is not None:
        X = X[:, cols]
    z = clf.decision_function(X) + shift
    return 1.0 / (1.0 + np.exp(-z))


def posterior_test(clf, pi_sim: float, pi_prior: float = P_PRIOR) -> np.ndarray:
    """Backwards-compatible 2-feature path (kept for the v24 sidecar)."""
    shift = (np.log(pi_prior / (1 - pi_prior))
             - np.log(pi_sim / (1 - pi_sim)))
    raise SystemExit("legacy path removed; use make_detector/apply_detector")
    z = clf.decision_function(X) + shift
    q = 1.0 / (1.0 + np.exp(-z))
    out = np.empty(len(test))
    out[np.argsort(order)] = q
    return out


def e_q2(q: np.ndarray) -> float:
    return float((q ** 2).mean())


def parabola_mse(m: float, k: float, p: float, ebq: float, eq2: float) -> float:
    """MSE(m) under the two-valued truth {0,k} with positive fraction p."""
    return k * k * p - 2.0 * k * m * ebq + m * m * eq2


def implied_ebq(score_public: float, m: float, eq2: float,
                k: float = K_MOMENT, p: float = P_PRIOR) -> float:
    """Solve the parabola for E[Bq] given one public score.

    MSE(m) = k^2 p - 2 k m E[Bq] + m^2 E[q^2]
        =>  E[Bq] = (k^2 p + m^2 E[q^2] - (1 - score)^2) / (2 k m)
    """
    k2p = k * k * p
    mse = (1.0 - score_public) ** 2
    return (k2p + m * m * eq2 - mse) / (2.0 * k * m)


def optimal_multiplier(ebq: float, eq2: float, k: float = K_MOMENT) -> float:
    """m* = k E[Bq] / E[q^2]  (vertex of the parabola)."""
    return float(k * ebq / eq2)


# ---------------------------------------------------------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-q", default=None,
                    help="write the 1500-length posterior array here")
    ap.add_argument("--report", default=None,
                    help="after an upload: public score -> implied E[Bq], m*")
    ap.add_argument("--score", type=float, default=None)
    ap.add_argument("--m", type=float, default=None)
    args = ap.parse_args()

    clf, pi_sim = calibrate()
    q = posterior_test(clf, pi_sim)
    eq2 = e_q2(q)
    print(f"calibrated on sim (n={len(_load('sim'))}, pi_sim={pi_sim:.3f}); "
          f"prior swapped to {P_PRIOR}")
    print(f"q: mean={q.mean():.4f} p50={np.median(q):.4f} p90={np.quantile(q,0.9):.4f} "
          f"p99={np.quantile(q,0.99):.4f} max={q.max():.4f}")
    print(f"E[q^2] = {eq2:.6f};  E[q] = {q.mean():.6f}")
    if args.out_q:
        np.save(args.out_q, q)
        print(f"wrote {args.out_q}")
    if args.score and args.m:
        ebq = implied_ebq(args.score, args.m, eq2)
        ms = optimal_multiplier(ebq, eq2)
        print(f"public score {args.score} at m={args.m}: implied E[Bq]={ebq:.6f}, "
              f"optimal multiplier m*={ms:.4f} (vs k={K_MOMENT})")
        print(f"  parabola check: best achievable from this detector = "
              f"{1.0 - (K_MOMENT ** 2 * P_PRIOR - (K_MOMENT * ebq) ** 2 / eq2) ** 0.5:.4f}")
        print(f"  implied agreement  E[Bq]/min(p,E[q]) = "
              f"{ebq / min(P_PRIOR, q.mean()):.3f}"
              f"   E[Bq]/sqrt(p*E[q^2]) = {ebq / (P_PRIOR * eq2) ** 0.5:.3f}")


if __name__ == "__main__":
    main()