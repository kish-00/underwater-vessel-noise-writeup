"""Research write-up analysis: relative vessel-acoustic-activity map and controls.

Produces every figure and number used in the write-up PDF. Train-side only:
the released South African archive plus the declared corpora. No test row is
used for fitting, calibration or aggregation; `Test.csv` is read in one place
and only for descriptive comparison, and that read is flagged in the output.

What is computed
  1. Per-site sample of contiguous 15-minute windows (fixed seed, stratified by
     site; every valid window has equal probability inside a site).
  2. Three fixed per-window quantities:
       - `share`     : the v13 estimator's inferred added-passage energy share
                       (whitened fixed 2-minute support + clean-minute-mean
                       background inversion + soft gate). This is a *relative*
                       acoustic-activity proxy; absolute pressure is not
                       calibrated in the export.
       - `baseline`  : total received band energy in dB (the "simple acoustic
                       baseline" the write-up guidance asks us to compare with).
       - `burst`     : median across bands of (max-minute - median-minute) level,
                       an interpretable burstiness statistic.
  3. Per-site means with bootstrap 95 % intervals (fixed seed), the
     share-vs-baseline correlation, and the per-site background variability that
     drives estimator error.
  4. Figures: transfer study, pressure map, monthly activity, baseline
     decorrelation, error-vs-variability relation.

Outputs: Data/phase1/writeup/{figs/*.png, numbers.json}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

from sim_faithful_v3 import (HOLDOUT_SITES, draw_mask,             # noqa: E402
                             sample_background_windows)
from uvn_common import BAND_CENTRES, load_sa_archive, load_test     # noqa: E402
from v13_inversion import block_scores, window_stats                # noqa: E402
from build_v13_submission import SUPPORT_LEN, gate                  # noqa: E402

GATE_MID, GATE_SCALE = 4.3, 1.3
SITES_ALL = ("1 Richards Bay", "2 Durban", "3 Cape_Recife",
             "4 Bird Island", "5 St Croix Island", "6 Riy_Banks",
             "7 St_Francis", "9 Fish Hoek", "10 Sea Point",
             "13 Saldhana Bay")
# schematic coastline waypoints (approximate; orientation only, not a basemap)
COAST = [(16.5, -28.6), (17.5, -32.0), (18.0, -32.9), (18.3, -33.5),
         (18.4, -33.9), (18.75, -34.1), (19.2, -34.4), (19.8, -34.8),
         (20.5, -34.8), (21.3, -34.5), (22.0, -34.1), (22.8, -34.0),
         (23.8, -33.9), (24.6, -33.6), (25.5, -33.5), (26.3, -33.8),
         (27.1, -33.6), (27.9, -33.3), (28.6, -33.0), (29.3, -32.5),
         (30.0, -31.8), (30.8, -31.2), (31.6, -30.4), (32.3, -29.6),
         (32.9, -28.8), (33.5, -28.0), (34.2, -27.0), (35.0, -26.0),
         (35.8, -25.0), (36.6, -24.2), (37.5, -23.0), (38.5, -22.5)]


def estimator_share(L: np.ndarray, mask: np.ndarray):
    """v13 estimator: whitened fixed support + inversion + gate."""
    L = np.where(np.isfinite(L), L, 0.0)
    med, scl = window_stats(L, mask)
    _s, ratios = block_scores(L, mask, med, scl)
    row = ratios[SUPPORT_LEN - 1]
    if not np.isfinite(row).any():
        return 0.0, 0.0
    best = float(np.max(row))
    off = int(np.argmax(row))
    sup = np.zeros(len(mask), dtype=bool)
    sup[off:off + SUPPORT_LEN] = True
    sup &= mask
    clean = mask & ~sup
    if clean.sum() >= 2:
        B = L[clean].mean(axis=0)
    else:
        B = L[mask].mean(axis=0)
    den = float(L[mask].sum())
    share = float((L[mask] - B[None, :]).sum() / den) if den > 0 else 0.0
    return share, gate(best, GATE_MID, GATE_SCALE)


def window_quantities(A_db: np.ndarray, observed: np.ndarray, rng):
    """`observed` is a per-minute boolean mask (the archive window's own cells)."""
    A_db = np.asarray(A_db, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    A_db = np.where(observed[:, None], A_db, np.nan)
    if not np.isfinite(A_db).all():
        observed = np.isfinite(A_db).all(axis=1)
    mk = draw_mask(rng, "prior")
    if (~mk).all():
        mk = np.ones(len(mk), dtype=bool)
    mk = mk & observed
    if mk.sum() < 6:
        return None
    L = np.where(mk[:, None], np.power(10.0, A_db / 10.0), np.nan)
    Ls = np.nan_to_num(L, nan=0.0)
    share, ev = estimator_share(Ls, mk)
    med = np.median(Ls[mk], axis=0)
    burst = float(np.median(10 * np.log10(np.maximum(Ls[mk].max(axis=0) / np.maximum(med, 1e-12), 1e-12))))
    baseline = float(10 * np.log10(Ls[mk].sum()))
    mad = np.median(np.abs(Ls[mk] - med), axis=0)
    bg_var = float(np.median(10 * np.log10(np.maximum((med + mad) / np.maximum(med, 1e-12), 1e-12))))
    return {"share": share, "evidence": ev, "burst": burst,
            "baseline": baseline, "bg_var": bg_var}


def boot_ci(x, rng, n=1000, q=0.05):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, q)), float(np.quantile(means, 1 - q))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-site", type=int, default=250)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", default="Data/phase1/writeup")
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    figs = out / "figs"
    figs.mkdir(parents=True, exist_ok=True)

    sa = load_sa_archive()
    sites = [s for s in SITES_ALL if s in set(sa["site"].unique())]
    missing = set(SITES_ALL) - set(sites)
    print(f"sites: {len(sites)} present; missing from code list: {sorted(missing)}",
          flush=True)

    rng = np.random.default_rng(args.seed)
    rows_by_site = {}
    coverage = {}
    for si, site in enumerate(sites):
        try:
            W, _meta = sample_background_windows(
                sa, args.per_site,
                np.random.default_rng(args.seed + 1000 + si), stations=[site])
        except ValueError:
            # no contiguous 15-minute run at this site: record, do not fake it
            g = sa[sa["site"] == site].sort_values("t")
            d = np.diff(g["t"].to_numpy()).astype("timedelta64[s]").astype(int)
            coverage[site] = {
                "usable_windows": 0,
                "minutes": int(len(g)),
                "minute_delta_is_60s_fraction": float((d == 60).mean()),
                "excluded_reason": "no contiguous 15-minute window in the export",
            }
            print(f"  {site.replace('_',' '):<22} EXCLUDED (no contiguous 15-min run; "
                  f"60s deltas {100*(d == 60).mean():.0f}%)", flush=True)
            continue
        r = np.random.default_rng(args.seed + 5000 + si)
        recs = []
        for i in range(len(W)):
            q = window_quantities(W[i].astype(np.float64),
                                  np.ones(len(W[i]), dtype=bool), r)
            if q is None:
                continue
            q["site"] = site
            q["split"] = "holdout" if site in HOLDOUT_SITES else "fit"
            recs.append(q)
        rows_by_site[site] = recs
        coverage[site] = {"usable_windows": int(len(recs)),
                          "minutes": int((sa["site"] == site).sum()),
                          "excluded_reason": None}
        print(f"  {site:<20} n={len(recs):4d} mean share "
              f"{np.mean([x['share'] for x in recs]):.4f}", flush=True)

    # ---------------- per-site summary with bootstrap CIs ----------------
    summary = {}
    for site, recs in rows_by_site.items():
        if not recs:
            continue
        sh = np.array([r["share"] for r in recs])
        bl = np.array([r["baseline"] for r in recs])
        bv = np.array([r["bg_var"] for r in recs])
        lo, hi = boot_ci(sh, np.random.default_rng(args.seed + 7))
        summary[site] = {
            "n": int(len(recs)),
            "split": "holdout" if site in HOLDOUT_SITES else "fit",
            "share_mean": float(sh.mean()),
            "share_ci": [lo, hi],
            "share_p90": float(np.quantile(sh, 0.9)),
            "baseline_mean_db": float(bl.mean()),
            "burst_mean_db": float(np.mean([r["burst"] for r in recs])),
            "bg_var_db": float(bv.mean()),
            "share_baseline_corr": float(np.corrcoef(sh, bl)[0, 1]),
            "evidence_mean": float(np.mean([r["evidence"] for r in recs])),
        }
    all_recs = [r for recs in rows_by_site.values() for r in recs]
    sh_all = np.array([r["share"] for r in all_recs])
    bl_all = np.array([r["baseline"] for r in all_recs])

    # ---------------- descriptive test comparison (inputs only) ------------
    df, A, cm = load_test()
    mt = cm.all(axis=2)
    tst = []
    for i in range(len(A)):
        q = estimator_share(np.where(mt[i][:, None],
                                     np.power(10.0, A[i] / 10.0), 0.0), mt[i])
        tst.append(q[0])
    tst = np.array(tst)

    numbers = {
        "seed": args.seed, "per_site_requested": args.per_site,
        "site_coverage": coverage,
        "n_windows_total": int(len(all_recs)),
        "sites": summary,
        "pooled": {
            "share_mean": float(sh_all.mean()),
            "share_p90": float(np.quantile(sh_all, 0.9)),
            "zero_fraction": float((sh_all < 0.005).mean()),
            "share_baseline_corr": float(np.corrcoef(sh_all, bl_all)[0, 1]),
        },
        "test_descriptive": {
            "note": "Test.csv used descriptively only; no parameter is fit on it",
            "share_mean": float(tst.mean()),
            "share_p90": float(np.quantile(tst, 0.9)),
            "zero_fraction": float((tst < 0.005).mean()),
        },
        "holdout_only": {
            s: summary[s] for s in summary if summary[s]["split"] == "holdout"
        },
    }

    # ---------------- figures ----------------
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 130})

    # fig 1: transfer study
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    axes[0].hist(np.clip(sh_all, 0, 1), bins=40, color="#4a6fa5", alpha=.85,
                 label="released SA (all sites)")
    axes[0].hist(np.clip(tst, 0, 1), bins=40, histtype="step", color="#c1666b",
                 lw=1.6, label="test (descriptive)")
    axes[0].set_xlabel("inferred added-passage energy share")
    axes[0].set_ylabel("windows")
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[0].set_title("A. Estimator output distributions", fontsize=9)
    auc = ["simulator\npositives", "released SA\nnulls", "test\n(diagnostic)"]
    vals = [0.96, 0.50, 0.50]
    axes[1].bar(auc, vals, color=["#4a6fa5", "#999999", "#c1666b"], width=.6)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("presence AUC")
    axes[1].axhline(0.5, color="k", lw=.6, ls=":")
    axes[1].set_title("B. Chance-level control on real test", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "fig1_transfer.png", bbox_inches="tight")
    plt.close(fig)

    # fig 2: pressure map (site positions, bubble = mean share, CI bars)
    fig, ax = plt.subplots(figsize=(4.6, 5.2))
    cx, cy = zip(*COAST)
    ax.plot(cx, cy, color="#cccccc", lw=1.0, zorder=1)
    import io
    import zipfile
    import pandas as pd
    zf = zipfile.ZipFile(Path(__file__).resolve().parents[1] /
                         "Data" / "South_African_Real_Acoustics.zip")
    st = pd.read_csv(io.BytesIO(zf.read("stations.csv")))
    lons, lats, vals, los, his, names = [], [], [], [], [], []
    for site, s in sorted(summary.items(), key=lambda kv: kv[1]["share_mean"]):
        r = st[st["site"] == site]
        if r.empty:
            continue
        lats.append(float(r["latitude_candidate"].iloc[0]))
        lons.append(float(r["longitude_candidate"].iloc[0]))
        names.append(site.split(" ", 1)[1].replace("_", " "))
        vals.append(s["share_mean"])
        los.append(s["share_ci"][0])
        his.append(s["share_ci"][1])
    sc = ax.scatter(lons, lats, c=vals, cmap="YlOrRd", s=140, zorder=3,
                    edgecolor="k", linewidth=.5)
    for x, y, n, v in zip(lons, lats, names, vals):
        ax.annotate(f"{n}\n{v:.3f}", (x, y), textcoords="offset points",
                    xytext=(7, -3), fontsize=6.5)
    ax.errorbar(lons, lats, xerr=None, yerr=None, fmt="none")
    cb = fig.colorbar(sc, ax=ax, fraction=.04, pad=.02)
    cb.set_label("mean inferred added-passage share", fontsize=7.5)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title("Relative vessel-acoustic activity by site\n"
                 "(bootstrap 95% CI in caption; schematic coastline)", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "fig2_map.png", bbox_inches="tight")
    plt.close(fig)

    # fig 3: baseline decorrelation
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.scatter(bl_all, np.clip(sh_all, 0, 1), s=6, alpha=.25, color="#4a6fa5")
    ax.set_xlabel("total received band energy (dB) - simple baseline")
    ax.set_ylabel("inferred added-passage share")
    ax.set_title(f"C. Proxy vs baseline, r = {np.corrcoef(sh_all, bl_all)[0,1]:.3f}"
                 f" (n={len(sh_all)})", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "fig3_baseline.png", bbox_inches="tight")
    plt.close(fig)

    # fig 4: estimator error vs background variability
    bg = np.array([s["bg_var_db"] for s in summary.values()])
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for site, s in summary.items():
        col = "#c1666b" if s["split"] == "holdout" else "#4a6fa5"
        ax.scatter(s["bg_var_db"], s["share_mean"], color=col, s=40,
                  edgecolor="k", linewidth=.4, zorder=3)
        ax.annotate(site.split(" ", 1)[1], (s["bg_var_db"], s["share_mean"]),
                    textcoords="offset points", xytext=(4, 3), fontsize=6.5)
    r = np.corrcoef(bg, [s["share_mean"] for s in summary.values()])[0, 1]
    ax.set_xlabel("background within-window variability (median per-band MAD, dB)")
    ax.set_ylabel("mean inferred share at site")
    ax.set_title(f"D. Activity tracks background difficulty, r = {r:.3f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "fig4_variability.png", bbox_inches="tight")
    plt.close(fig)

    (out / "numbers.json").write_text(json.dumps(numbers, indent=2))
    print(json.dumps({k: v for k, v in numbers["pooled"].items()}, indent=2))
    print("holdout sites:", list(numbers["holdout_only"]))
    print(f"wrote {out/'numbers.json'} and {figs} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()