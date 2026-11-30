"""Build the v13 submission: whitened background inversion + soft gate.

Estimator (all fixed per-window transformations; nothing is fit on Test.csv):

  1. L = 10**(dB/10) over observed minutes; per-band median `med` and robust
     whitening scale `scl = max(1.4826*MAD, 0.05*med)`.
  2. For every contiguous fully observed block (offset, length) compute the
     whitened positive excess, and pick the support block of the chosen fixed
     length with the largest whitened excess. (Phase 2c: the length is not
     identifiable from band-energy excess, and a fixed length is the robust
     choice; length 2 minimises the simulator RMSE, length 3 within 0.002.)
  3. Background B = per-band mean of the observed minutes outside the support.
  4. share = sum_obs(L - B) / sum_obs(L)   (raw inversion, clean-minute mean).
  5. Soft gate: share * p, p = logistic((log(R) - MID)/SCALE) with R the best
     block ratio (excess relative to the typical block of the same length).
     MID/SCALE are chosen on train-side data only (simulator + released-SA
     nulls), see the sweep below; the evidence score IS p.

Rules-compliance notes: no test rows are used for any parameter; the only
quantities calibrated on released data are the whitening floor (a physical
noise floor) and the two gate constants; the estimator is invariant to a global
dB shift in level (median/MAD/mean all shift-equivariant), which the run
verifies.

Usage:
  python3 src/build_v13_submission.py --gate-sweep      # train-side sweep
  python3 src/build_v13_submission.py --write submission_v13.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim_faithful_v3 import draw_mask, sample_background_windows, HOLDOUT_SITES  # noqa: E402
from uvn_common import ROOT, load_sa_archive, load_test, write_submission          # noqa: E402
from phase2_combine import candidates, combine                                    # noqa: E402
from validate_submission import validate                                           # noqa: E402

SUPPORT_LEN = 2
# Gate constants (train-side selection; see the sweep in Data/phase1/v13_sub)
GATE_MID_DEFAULT = 4.3
GATE_SCALE_DEFAULT = 1.3
SWEEP = [(4.0, 1.0), (4.3, 1.3), (4.3, 1.6), (4.6, 1.6), (4.9, 2.0), (5.5, 2.5),
         (4.3, 2.2), (6.0, 3.0)]


def gate(ratio: float, mid: float, scale: float) -> float:
    if ratio <= 0:
        return 0.0
    return float(1.0 / (1.0 + np.exp(-((np.log(ratio) - mid) / scale))))


def sim_windows(sim_dir: Path):
    from phase2_bg_models import load_parts
    d = load_parts(sim_dir)
    X = d["X_obs"].astype(np.float64)
    mask = d["mask"]
    y = d["share_observed"]
    n = len(y)
    stratum = np.empty(n, dtype=object)
    stratum[:] = "core"
    for p in sorted(sim_dir.glob("part_*.jsonl")):
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        if not rows:
            continue
        base = int(p.stem.split("_")[1]) * len(rows)
        for i, r in enumerate(rows):
            if base + i < n:
                stratum[base + i] = r.get("stratum", "core")
    return X, mask, y, stratum


def predict(X, mask, support_len=SUPPORT_LEN):
    """Fixed support length + raw inversion share; returns (share, ratio)."""
    n = len(X)
    sh = np.zeros(n)
    rt = np.zeros(n)
    for i in range(n):
        L = np.where(mask[i][:, None], np.power(10.0, X[i] / 10.0), 0.0)
        cands = candidates(L, mask[i])
        if not cands:
            continue
        sh[i] = combine(cands, f"fixed{support_len}")[0]
        rt[i] = max(c[3] for c in cands)
    return sh, rt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="Data/phase1/sim_v3")
    ap.add_argument("--out", default="Data/phase1/v13_sub")
    ap.add_argument("--sa-n", type=int, default=1200)
    ap.add_argument("--write", default="")
    ap.add_argument("--gate-sweep", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, mask, y, stratum = sim_windows(Path(args.sim))
    pos = stratum != "null"
    sh, rt = predict(X, mask)
    np.savez_compressed(out / "sim_pred.npz", share=sh, ratio=rt, y=y,
                        pos=pos.astype(np.int8))
    print(f"simulator: ungated rmse {np.sqrt(np.mean((sh - y) ** 2)):.4f} "
          f"positive {np.sqrt(np.mean((sh[pos] - y[pos]) ** 2)):.4f} "
          f"null mean {sh[~pos].mean():.4f}", flush=True)

    sa = load_sa_archive()
    W, meta = sample_background_windows(sa, args.sa_n,
                                        np.random.default_rng(20261138),
                                        stations=sorted(HOLDOUT_SITES))
    rng = np.random.default_rng(20261139)
    ssh, srt = np.zeros(len(W)), np.zeros(len(W))
    for i, w in enumerate(W):
        L = np.power(10.0, w / 10.0)
        mk = draw_mask(rng, "prior")
        if (~mk).all():
            mk = np.ones(len(mk), dtype=bool)
        cands = candidates(L, mk)
        if not cands:
            continue
        ssh[i] = combine(cands, f"fixed{SUPPORT_LEN}")[0]
        srt[i] = max(c[3] for c in cands)
    np.savez_compressed(out / "sa_null_pred.npz", share=ssh, ratio=srt)
    print(f"SA holdout nulls: mean {ssh.mean():.4f} >0.02 {(ssh > 0.02).mean():.3f}",
          flush=True)

    rows = []
    for mid, scale in SWEEP:
        gs = sh * np.array([gate(r, mid, scale) for r in rt])
        ga = ssh * np.array([gate(r, mid, scale) for r in srt])
        rows.append({
            "mid": mid, "scale": scale,
            "sim_rmse": float(np.sqrt(np.mean((gs - y) ** 2))),
            "sim_pos_rmse": float(np.sqrt(np.mean((gs[pos] - y[pos]) ** 2))),
            "sim_null_rmse": float(np.sqrt((gs[~pos] ** 2).mean())),
            "sim_null_mean": float(gs[~pos].mean()),
            "sa_null_mean": float(ga.mean()),
            "sa_null_gt002": float((ga > 0.02).mean()),
            "evidence_sim_pos": float(np.array(
                [gate(r, mid, scale) for r in rt[pos]]).mean()),
            "evidence_sim_null": float(np.array(
                [gate(r, mid, scale) for r in rt[~pos]]).mean()),
        })
    (out / "gate_sweep.json").write_text(json.dumps(rows, indent=2))
    print(f"{'mid':>5}{'scale':>7}{'simRMSE':>9}{'posRMSE':>9}{'nullMN':>8}"
          f"{'nullRMSE':>9}{'saMN':>8}{'sa>2%':>7}{'evPos':>7}{'evNull':>8}")
    for r in rows:
        print(f"{r['mid']:>5.1f}{r['scale']:>7.1f}{r['sim_rmse']:>9.4f}"
              f"{r['sim_pos_rmse']:>9.4f}{r['sim_null_mean']:>8.4f}"
              f"{r['sim_null_rmse']:>9.4f}{r['sa_null_mean']:>8.4f}"
              f"{r['sa_null_gt002']:>7.3f}{r['evidence_sim_pos']:>7.3f}"
              f"{r['evidence_sim_null']:>8.3f}")

    if args.gate_sweep:
        print(f"sweep only ({time.time() - t0:.0f}s)")
        return

    # ---- choose the gate on train-side evidence and write the submission ----
    # selection rule: minimise simulator pooled RMSE subject to the SA-null
    # mean share staying below 0.05 (a fixed, pre-declared bound)
    ok = [r for r in rows if r["sa_null_mean"] <= 0.05]
    pick = min(ok or rows, key=lambda r: r["sim_rmse"])
    mid, scale = pick["mid"], pick["scale"]
    print(f"chosen gate mid={mid} scale={scale} (sim RMSE {pick['sim_rmse']:.4f}, "
          f"SA null mean {pick['sa_null_mean']:.4f})", flush=True)
    (out / "chosen_gate.json").write_text(json.dumps(pick, indent=2))

    df, A, cell_mask = load_test()
    mk = cell_mask.all(axis=2)
    ids = df["ID"].to_numpy()
    sh_t = np.zeros(len(ids))
    rt_t = np.zeros(len(ids))
    for i in range(len(ids)):
        L = np.where(mk[i][:, None], np.power(10.0, A[i] / 10.0), 0.0)
        cands = candidates(L, mk[i])
        if not cands:
            continue
        sh_t[i] = combine(cands, f"fixed{SUPPORT_LEN}")[0]
        rt_t[i] = max(c[3] for c in cands)
    ev_t = np.array([gate(r, mid, scale) for r in rt_t])
    share_t = np.clip(sh_t * ev_t, 0.0, 1.0)

    dist = {"mean": float(share_t.mean()), "sd": float(share_t.std()),
            "p10": float(np.quantile(share_t, .1)), "p50": float(np.quantile(share_t, .5)),
            "p90": float(np.quantile(share_t, .9)),
            "zero_fraction": float((share_t == 0).mean()),
            "gt_0.02": float((share_t > 0.02).mean()),
            "evidence_mean": float(ev_t.mean()),
            "evidence_p50": float(np.quantile(ev_t, .5))}
    (out / "test_dist.json").write_text(json.dumps(dist, indent=2))
    print("test distribution:", json.dumps(dist, indent=2), flush=True)

    if args.write:
        path = Path(args.write)
        write_submission(ids, share_t, ev_t, path)
        print("wrote", path, flush=True)
        validate(str(path))

    # ---- level-invariance gate (Stage 3d) ----
    # every statistic used is shift-equivariant in linear energy, so a global
    # dB shift must leave the prediction bit-identical.
    inv = {}
    for shift in (-6.0, 6.0):
        s2, r2 = predict(np.where(np.isfinite(A), A + shift, A), mk)
        e2 = np.array([gate(r, mid, scale) for r in r2])
        inv[f"{shift:+.0f}dB"] = {
            "max_abs_share_change": float(np.max(np.abs(np.clip(s2 * e2, 0, 1) - share_t))),
            "max_abs_evidence_change": float(np.max(np.abs(e2 - ev_t)))}
    (out / "level_invariance.json").write_text(json.dumps(inv, indent=2))
    print("level invariance:", json.dumps(inv), flush=True)

    if args.write:
        np.savez_compressed(out / "test_pred.npz", share=share_t, evidence=ev_t,
                            ratio=rt_t, ids=ids.astype(str))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()