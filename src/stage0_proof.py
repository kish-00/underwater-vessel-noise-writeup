"""Stage 0: single-window matched-filter proof (go/no-go for the whole route).

Model (per window, per candidate template), from HANDOFF §7:

    L[m,b] = a[b] + sum_j beta_j * phi_j[b] * T_c[m,b] + eps

* `L`      = linear band energy 10**(dB/10) of the observed cells.
* `T_c`    = candidate reference (bank clip x contiguous sub-segment x window
             offset), zero outside its time support, in the same linear units.
* `a[b]`   = free per-band background level (nuisance).
* `phi_j`  = smooth per-band channel basis (monomials in centred log-frequency).
* `beta_j` = channel coefficients, overall gain folded in.

Identification: subtract the per-band time mean so `a[b]` cancels exactly,

    L~[m,b] = sum_j beta_j phi_j[b] T~[m,b] + eps,      T~ = T - mean_m(T)

then the OLS explained sum of squares of a candidate is the quadratic form
`SS = h^T G^{-1} h` with

    G[j,l] = sum_b phi_j[b] phi_l[b] s[b],   s[b] = sum_m T~[m,b]**2
    h[j]   = sum_b phi_j[b] q[b],            q[b] = sum_m T~[m,b] L~[m,b]

Both collapse to prefix-sum quantities that do not need a loop over cells:

    q[b] = C[b] - Lbar[b] * S1[b]      (C = sum over support of L*T)
    s[b] = S2[b] - S1[b]**2 / n_obs    (S2 = sum over support of T**2)

with missing minutes dropped from every sum (weights w[m] in {0,1}) and
`Lbar[b] = sum_obs L / n_obs`.  Mean-centring is over *observed* minutes only.

Headline number: residual energy fraction
    res_tot    = (E_c - SS_best) / E_tot     <- comparable to the 25-30% that a
                                                per-band-constant background
                                                leaves unexplained
    res_centre = (E_c - SS_best) / E_c
where E_c = centered energy (what the constant background cannot explain) and
E_tot = total observed energy.

Nothing in this script fits anything on Test.csv: the bank, the basis and the
candidate set are fixed a priori; the only per-window quantities are the
within-window centring and the least-squares solve.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uvn_common import BAND_CENTRES, load_test                      # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Data" / "stage0"


# ---------------------------------------------------------------------------
def channel_basis(n_bands: int = 25, dof: int = 3) -> np.ndarray:
    """(n_bands, dof) smooth per-band gain basis, monomials in x in [-1,1]."""
    x = np.linspace(-1.0, 1.0, n_bands)
    return np.column_stack([x ** j for j in range(dof)])


def load_window(df_bank: pd.DataFrame) -> dict:
    """clip -> (class, linear (n,25) array)."""
    bcols = [f"TOL_{c}" for c in BAND_CENTRES]
    clips = {}
    for clip, g in df_bank.sort_values(["clip", "minute_idx"]).groupby("clip", sort=False):
        arr = g[bcols].to_numpy(dtype=np.float64)
        if np.isfinite(arr).all() and arr.shape[0] >= 1:
            clips[clip] = (str(g["class"].iloc[0]), np.power(10.0, arr / 10.0))
    return clips


# ---------------------------------------------------------------------------
def fit_window(L_db: np.ndarray, clips: dict, phi: np.ndarray,
               min_len: int = 1, max_len: int = 15, topk: int = 25,
               bank_cols: int = 25) -> dict:
    """Brute-force fit every bank clip x sub-segment x window offset.

    L_db : (15, n_bands) dB, NaN = not observed.
    Returns diagnostics of the best match plus the top-k list.
    """
    nb = L_db.shape[1]
    om = np.isfinite(L_db).all(axis=1)          # observed minutes (whole-minute gaps)
    n_obs = int(om.sum())
    if n_obs < 3:
        raise ValueError("window has fewer than 3 observed minutes")
    vb = np.isfinite(L_db[om]).all(axis=0)      # observed bands
    if vb.sum() < 3:
        raise ValueError("window has fewer than 3 fully observed bands")
    if vb.sum() != nb:
        L_db = L_db[:, vb]
        phi = phi[:, vb]
        nb = int(vb.sum())

    Llin = np.where(np.isfinite(L_db), np.power(10.0, L_db / 10.0), 0.0)
    Lw = Llin * om[:, None]                     # missing minutes contribute 0
    omv = om.astype(np.float64)
    Lsum = Llin[om].sum(axis=0)                 # (nb,)
    Lbar = Lsum / n_obs
    E_tot = float((Llin[om] ** 2).sum())
    E_c = float(E_tot - (Lbar * Lsum).sum())    # centered energy
    if E_c <= 0:
        raise ValueError("window has no temporal variation")

    dof = phi.shape[1]                       # channel degrees of freedom
    eye = np.eye(dof)

    best = None            # (score, clip, cls, seg_len, seg_start, offset)
    top = []               # running top-k over all candidates
    scores_all = []
    t0 = time.time()
    n_cand = 0

    for clip, (cls, Tc) in clips.items():
        n, n_band_c = Tc.shape
        if n_band_c != nb:        # band counts must agree (both are 25)
            continue
        for l in range(min_len, min(n, max_len) + 1):
            n_off = 16 - l
            for i in range(0, n - l + 1):
                T = Tc[i:i + l]                                  # (l, nb)
                C = np.zeros((n_off, nb))
                m1 = np.zeros((n_off, nb))
                m2 = np.zeros((n_off, nb))
                for k in range(l):
                    sl = slice(k, k + n_off)
                    Tk = T[k]
                    C += Lw[sl] * Tk
                    m1 += omv[sl, None] * Tk
                    m2 += omv[sl, None] * (Tk ** 2)
                # quadratic form, vectorised over offsets
                s = m2 - (m1 ** 2) / n_obs                        # (n_off, nb)
                G = np.einsum("bj,ob,bk->ojk", phi, s, phi)       # (n_off,dof,dof)
                h = np.einsum("bj,ob->oj", phi, C - Lbar[None, :] * m1)
                jitter = 1e-12 * np.trace(G, axis1=1, axis2=2) / dof
                G = G + jitter[:, None, None] * eye
                try:
                    beta = np.linalg.solve(G, h[..., None])[..., 0]
                except np.linalg.LinAlgError:
                    continue
                ss = np.maximum((h * beta).sum(axis=1), 0.0)      # (n_off,)
                score = ss / E_c
                n_cand += n_off
                scores_all.append(score)
                o = int(np.argmax(score))
                sc = float(score[o])
                cand = (sc, clip, cls, l, i, o, float(ss[o]))
                if best is None or sc > best[0]:
                    best = cand
                top.append((cand, ss))
    scores_all = np.concatenate(scores_all) if scores_all else np.zeros(1)
    top.sort(key=lambda t: -t[0][0])
    top = top[:topk]

    # ---------------- reconstruct the best candidate ------------------------
    sc, clip, cls, l, i, o, ss = best
    Tc = clips[clip][1]
    assert Tc.shape[1] == nb
    T = np.zeros((15, nb))
    T[o:o + l] = Tc[i:i + l]
    support = np.zeros(15, bool)
    support[o:o + l] = True
    sup_obs = support & om
    S1 = T[sup_obs].sum(axis=0)
    Tbar = S1 / n_obs
    s_b = (T[sup_obs] ** 2).sum(axis=0) - S1 ** 2 / n_obs
    G = np.einsum("bj,b,bk->jk", phi, s_b, phi)
    C = (T[sup_obs] * Llin[sup_obs]).sum(axis=0)
    q = C - Lbar * S1
    h = phi.T @ q
    beta = np.linalg.solve(G + 1e-12 * np.trace(G) / dof * eye, h)
    a = Lbar - Tbar * (phi @ beta)
    V = T * (phi @ beta)[None, :]                                  # (16,nb)
    Vsum = float(V[sup_obs].sum())
    sum_L = float(Llin[om].sum())
    sum_V = max(Vsum, 0.0)
    share_raw = Vsum / max(sum_L, 1e-300)
    share_clip = float(np.clip(sum_V / max(sum_L, 1e-300), 0.0, 1.0))
    # NNLS-style physicality: clamp the fitted excess per cell
    Vnn = np.maximum(V, 0.0)
    share_nn = float(np.clip(Vnn[sup_obs].sum() / max(sum_L, 1e-300), 0.0, 1.0))

    resid_tot = (E_c - ss) / E_tot
    resid_centre = (E_c - ss) / E_c
    return {
        "n_candidates": int(n_cand),
        "n_obs_minutes": n_obs,
        "E_tot": E_tot,
        "E_c": E_c,
        "residual_background_tot": E_c / E_tot,
        "best": {
            "clip": clip, "class": cls, "seg_len": int(l), "seg_start": int(i),
            "offset": int(o), "score": sc, "SS": ss,
            "residual_tot": float(resid_tot),
            "residual_centre": float(resid_centre),
            "share_raw": float(share_raw),
            "share_clipped": share_clip,
            "share_nnls": share_nn,
            "beta": beta.tolist(),
            "a_db": (10 * np.log10(np.maximum(a, 1e-300))).tolist(),
            "support_minutes": np.where(sup_obs)[0].tolist(),
        },
        "top": [{"score": c[0], "clip": c[1], "class": c[2], "seg_len": c[3],
                 "seg_start": c[4], "offset": c[5],
                 "residual_tot": float((E_c - c[6]) / E_tot)} for c, _ in top],
        "score_quantiles": {q: float(np.quantile(scores_all, q))
                            for q in (0.5, 0.9, 0.99, 0.999, 1.0)},
        "wall_s": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=83,
                    help="index of the test window (row order of Test.csv)")
    ap.add_argument("--dof", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=15)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    df, A, mask = load_test()
    dfb = pd.read_parquet(ROOT / "Data" / "vtuad_bank_minute.parquet")
    clips = load_window(dfb)
    phi = channel_basis(25, args.dof)

    w = args.window
    res = fit_window(A[w].copy(), clips, phi, max_len=args.max_len)
    res["window_index"] = w
    res["window_id"] = df.ID[w]
    res["dof"] = args.dof
    res["bank_clips"] = len(clips)

    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"w{w}_d{args.dof}"
    (OUT / f"stage0_{tag}.json").write_text(json.dumps(res, indent=1))

    b = res["best"]
    print(f"window {w} ({res['window_id']})  dof={args.dof}  "
          f"candidates={res['n_candidates']}  ({res['wall_s']}s)")
    print(f"  per-band-constant background leaves {100*res['residual_background_tot']:.1f}% "
          f"of total energy unexplained (E_c/E_tot)")
    print(f"  best: {b['class']}/{b['clip']} len={b['seg_len']} start={b['seg_start']} "
          f"offset={b['offset']} support={b['support_minutes']}")
    print(f"  score={b['score']:.4f}   residual_tot={100*b['residual_tot']:.2f}%   "
          f"residual_centre={100*b['residual_centre']:.2f}%")
    print(f"  share raw={b['share_raw']:.4f} clipped={b['share_clipped']:.4f} "
          f"nnls={b['share_nnls']:.4f}   beta={np.round(b['beta'],3)}")
    print("  score quantiles over all candidates: "
          + " ".join(f"{k}={v:.3f}" for k, v in res["score_quantiles"].items()))
    print("  top-5 candidates:")
    for t in res["top"][:5]:
        print(f"    {t['class']}/{t['clip']} len={t['seg_len']} start={t['seg_start']} "
              f"off={t['offset']} score={t['score']:.4f} "
              f"resid_tot={100*t['residual_tot']:.2f}%")


if __name__ == "__main__":
    main()
