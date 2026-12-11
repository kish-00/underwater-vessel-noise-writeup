"""Vectorised per-window matched filter over the VTUAD bank (Stage 1 core).

Model (HANDOFF §7), per window and per candidate (clip x segment x offset):

    L[m,b] = a[b] + sum_j beta_j phi_j[b] T_c[m,b] + eps

Per-band time centring removes `a[b]` exactly; the explained sum of squares of a
candidate is the quadratic form SS = h^T G^{-1} h with

    G[j,l] = sum_b phi_j[b] phi_l[b] s[b],   s[b] = sum_m T~[m,b]**2
    h[j]   = sum_b phi_j[b] q[b],            q[b] = sum_m T~[m,b] L~[m,b]

which reduces to prefix sums (S1,S2,C) so the whole bank x offsets sweep for one
window is a handful of matrix products per segment length.

This module is the fast twin of `stage0_proof.fit_window` (brute-force loops);
`validate_against_stage0.py` checks they agree to 1e-9.

No fitting on Test.csv: the bank, basis and candidate set are fixed a priori and
every quantity is a within-window transformation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uvn_common import BAND_CENTRES                                  # noqa: E402


def load_bank_linear(path="Data/vtuad_bank_minute.parquet"):
    """clip -> (class, linear (n,25) array)."""
    import pandas as pd
    df = pd.read_parquet(Path(__file__).resolve().parents[1] / path)
    bcols = [f"TOL_{c}" for c in BAND_CENTRES]
    clips = {}
    for clip, g in df.sort_values(["clip", "minute_idx"]).groupby("clip", sort=False):
        arr = g[bcols].to_numpy(dtype=np.float64)
        if np.isfinite(arr).all() and arr.shape[0] >= 1:
            clips[clip] = (str(g["class"].iloc[0]), np.power(10.0, arr / 10.0))
    return clips


class BankIndex:
    """All bank sub-segments grouped by length, as flat linear arrays."""

    def __init__(self, clips: dict, max_len: int = 15, min_len: int = 1):
        self.max_len, self.min_len = max_len, min_len
        self.clips = clips
        self.lengths, self.T, self.T2, self.meta = [], {}, {}, {}
        for clip, (cls, Tc) in clips.items():
            n = Tc.shape[0]
            for l in range(min_len, min(n, max_len) + 1):
                for i in range(0, n - l + 1):
                    seg = Tc[i:i + l]
                    self.T.setdefault(l, []).append(seg.ravel())
                    self.T2.setdefault(l, []).append((seg ** 2).ravel())
                    self.meta.setdefault(l, []).append((clip, cls, i))
        for l in list(self.T):
            self.T[l] = np.asarray(self.T[l])          # (n_seg, l*nb)
            self.T2[l] = np.asarray(self.T2[l])
            self.lengths.append(l)
        self.lengths.sort()
        self.n_seg = {l: len(self.meta[l]) for l in self.lengths}
        self.n_candidates = sum(n * (16 - l) for l, n in self.n_seg.items())

    # ------------------------------------------------------------------
    def sweep(self, L_db: np.ndarray, phi: np.ndarray, topk: int = 0,
              bg: str = "const"):
        """Full brute-force sweep for one window.  `phi` is (n_bands, dof).

        bg='const' : nuisance a[b] (per-band constant), removed by time centring
        bg='lin'   : nuisance a[b] + c[b]*t (per-band linear trend in time),
                     removed by projecting both L and T out of span{1, t}

        L_db : (15, n_bands) dB, NaN = not observed.
        Returns dict with best candidate diagnostics (and top-k if topk > 0).
        """
        nb = L_db.shape[1]
        om = np.isfinite(L_db).all(axis=1)
        n_obs = int(om.sum())
        if n_obs < 3:
            raise ValueError("fewer than 3 observed minutes")
        vb = np.isfinite(L_db[om]).all(axis=0)
        if vb.sum() < 3:
            raise ValueError("fewer than 3 fully observed bands")
        if vb.sum() != nb:
            L_db = L_db[:, vb]
            phi = phi[:, vb]
            nb = int(vb.sum())
        Llin = np.where(np.isfinite(L_db), np.power(10.0, L_db / 10.0), 0.0)
        Lw = Llin * om[:, None]
        omv = om.astype(np.float64)
        Lsum = Llin[om].sum(axis=0)
        Lbar = Lsum / n_obs
        E_tot = float((Llin[om] ** 2).sum())
        E_c = float(E_tot - (Lbar * Lsum).sum())
        if E_c <= 0:
            raise ValueError("no temporal variation")
        dof = phi.shape[1]
        eye = np.eye(dof)
        self._Wc = (phi[:, :, None] * phi[:, None, :]).reshape(nb, dof * dof)

        # ---- nuisance model over time -------------------------------------
        # 'const': a[b] only;  'lin': a[b] + c[b]*t (per band).
        tt = np.arange(15, dtype=np.float64)
        if bg == "lin":
            to = tt[om]
            tc = to - to.mean()                      # centred over obs minutes
            tcf = np.zeros(15)
            tcf[om] = tc                             # 0 on missing minutes
            Zb = np.column_stack([np.ones_like(tc), tc])
            Minv = np.linalg.inv(Zb.T @ Zb)                   # diag(1/N, 1/Sttc)
            u = (Minv @ (Zb.T @ Llin[om])).T                  # (nb,2)
            u0, u1 = u[:, 0], u[:, 1]
            PL = Llin[om] - (u0[None, :] + u1[None, :] * tc[:, None])
            SL = Llin[om].sum(axis=0)
            StL = (Llin[om] * tc[:, None]).sum(axis=0)
            E_c = float((PL ** 2).sum())
            N_ = float(n_obs)
            Sttc = float((tc ** 2).sum())
        else:
            PL = Llin[om] - Lbar[None, :]
            E_c = float((PL ** 2).sum())
        if E_c <= 0:
            raise ValueError("no temporal variation")

        best = None
        top = []
        for l in self.lengths:
            n_off = 16 - l
            if n_off < 1 or n_off > n_obs:
                continue
            T = self.T[l]                                   # (n_seg, l*nb)
            T2 = self.T2[l]
            n_seg = T.shape[0]
            C = np.zeros((n_off, n_seg, nb))
            m1 = np.zeros((n_off, n_seg, nb))
            m2 = np.zeros((n_off, n_seg, nb))
            m1t = np.zeros((n_off, n_seg, nb))
            for k in range(l):
                Tk = T[:, k * nb:(k + 1) * nb]              # (n_seg, nb)
                C += np.einsum("ob,sb->osb", Lw[k:k + n_off], Tk)
                wk = omv[k:k + n_off][:, None, None]
                m1 += wk * Tk[None, :, :]
                m2 += wk * (T2[:, k * nb:(k + 1) * nb][None, :, :])
                if bg == "lin":
                    m1t += (omv[k:k + n_off] * tcf[k:k + n_off])[:, None, None] \
                        * Tk[None, :, :]
            if bg == "lin":
                # project T out of span{1, tc}:  v = Minv [S1; Stc1]
                v0 = Minv[0, 0] * m1 + Minv[0, 1] * m1t       # (n_off,n_seg,nb)
                v1 = Minv[1, 0] * m1 + Minv[1, 1] * m1t
                s = (m2 - 2.0 * (v0 * m1 + v1 * m1t)
                     + v0 ** 2 * N_ + v1 ** 2 * Sttc)
                q = (C - u0[None, None, :] * m1 - u1[None, None, :] * m1t
                     - v0 * SL[None, None, :] - v1 * StL[None, None, :]
                     + u0[None, None, :] * v0 * N_
                     + u1[None, None, :] * v1 * Sttc)
            else:
                s = m2 - (m1 ** 2) / n_obs                  # (n_off,n_seg,nb)
                q = C - Lbar[None, None, :] * m1
            # G[o,seg,(j,k)] = sum_b s[o,seg,b] phi[j,b]phi[k,b]   (one matmul)
            Z = s.reshape(-1, nb)
            Gf = Z @ self._Wc                                # (-1, dof*dof)
            hf = q.reshape(-1, nb) @ phi                     # (-1, dof)
            Gf = Gf.reshape(-1, dof, dof)
            # stable solve: truncated eigen-decomposition (relative tol 1e-10)
            w, U = np.linalg.eigh(Gf)                        # w ascending
            wmax = np.maximum(w.max(axis=1, keepdims=True), 1e-300)
            ok = w > 1e-10 * wmax
            coef = np.einsum("njk,nj->nk", U, hf)
            beta = np.einsum("njk,nk->nj", U,
                             np.where(ok, coef / np.where(ok, w, 1.0), 0.0))
            ss = np.maximum((hf * beta).sum(axis=1), 0.0)
            score = (ss / E_c).reshape(n_off, n_seg)
            o, sg = np.unravel_index(np.argmax(score), score.shape)
            sc = float(score[o, sg])
            clip_w, cls_w, i_w = self.meta[l][sg]
            cand = (sc, clip_w, cls_w, l, i_w, o,
                    float(ss.reshape(n_off, n_seg)[o, sg]))
            if best is None or sc > best[0]:
                best = cand
            if topk:
                flat = score.ravel()
                idx = np.argpartition(-flat, min(topk, flat.size - 1))[:topk]
                for t in idx:
                    oo, ss2 = divmod(int(t), n_seg)
                    clip, cls, i = self.meta[l][ss2]
                    top.append((float(flat[t]), clip, cls, l, i, oo))
        top.sort(key=lambda r: -r[0])
        top = top[:topk]
        return self._reconstruct(best, L_db, Llin, om, n_obs, nb, phi, E_c, E_tot,
                                 top, dof, eye)

    # ------------------------------------------------------------------
    def _reconstruct(self, best, L_db, Llin, om, n_obs, nb, phi, E_c, E_tot,
                     top, dof, eye):
        sc, clip, cls, l, i, o, ss = best
        Tc = self.clips[clip][1]
        assert Tc.shape[1] == nb
        T = np.zeros((15, nb))
        T[o:o + l] = Tc[i:i + l]
        sup_obs = np.zeros(15, bool)
        sup_obs[o:o + l] = True
        sup_obs &= om
        S1 = T[sup_obs].sum(axis=0)
        s_b = (T[sup_obs] ** 2).sum(axis=0) - S1 ** 2 / n_obs
        G = np.einsum("bj,b,bk->jk", phi, s_b, phi)
        C = (T[sup_obs] * Llin[sup_obs]).sum(axis=0)
        q = C - (Llin[om].sum(axis=0) / n_obs) * S1
        h = phi.T @ q
        try:
            beta = np.linalg.solve(G + 1e-12 * np.trace(G) / dof * eye, h)
        except np.linalg.LinAlgError:
            beta = np.linalg.pinv(G, rcond=1e-10) @ h
        V = T * (phi @ beta)[None, :]
        Vsum = float(V[sup_obs].sum())
        sum_L = float(Llin[om].sum())
        Vnn = np.maximum(V, 0.0)
        return {
            "score": sc, "SS": ss, "clip": clip, "class": cls, "seg_len": int(l),
            "seg_start": int(i), "offset": int(o),
            "support_minutes": np.where(sup_obs)[0].tolist(),
            "residual_tot": (E_c - ss) / E_tot,
            "residual_centre": (E_c - ss) / E_c,
            "share_raw": Vsum / max(sum_L, 1e-300),
            "share_clipped": float(np.clip(max(Vsum, 0.0) / max(sum_L, 1e-300), 0, 1)),
            "share_nnls": float(np.clip(Vnn[sup_obs].sum() / max(sum_L, 1e-300), 0, 1)),
            "beta": beta.tolist(),
            "E_c": E_c, "E_tot": E_tot,
            "top": [{"score": t[0], "clip": t[1], "class": t[2], "seg_len": t[3],
                     "seg_start": t[4], "offset": t[5]} for t in top],
        }
