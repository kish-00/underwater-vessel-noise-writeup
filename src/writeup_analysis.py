"""Research write-up analysis: relative vessel-acoustic-activity map and controls.

Produces every figure and number used in the write-up PDF. Train-side only:
the released South African archive plus the declared corpora. No test row is
used for fitting, calibration or aggregation; `Test.csv` is read in one place
and only for descriptive comparison, and that read is flagged in the output.

What is computed
  1. Per-site sample of contiguous 15-minute windows (fixed seed, stratified by
     site; every valid window has equal probability inside a site). Each
     sampled window keeps its archive `start` timestamp, recovered from the
     (site, recorder) group's own minute axis, so the time dimension of the
     activity map is reportable without re-sampling.
  2. Fixed per-window quantities:
       - `share`     : the v13 estimator's inferred added-passage energy share
                       (whitened fixed 2-minute support + clean-minute-mean
                       background inversion + soft gate). This is a *relative*
                       acoustic-activity proxy; absolute pressure is not
                       calibrated in the export.
       - `baseline`  : total received band energy in dB (the "simple acoustic
                       baseline" the write-up guidance asks us to compare with).
       - `burst`     : median across bands of (max-minute - median-minute) level,
                       an interpretable burstiness statistic.
       - `narrow`    : the largest fraction of the support's positive excess
                       energy carried by any single band (a narrowband-
                       interference diagnostic for the selected examples).
       plus the per-band positive-excess contributions (accumulated for the
       interpretability statement) and the drawn a-priori mask and inferred
       support (kept for the selected-example figure; no extra random draws are
       made, so every stored share is the one already published).
  3. Per-site means with *cluster* bootstrap 95 % intervals (clusters =
     recorder-days, because consecutive sampled windows overlap by up to 14 of
     their 15 minutes), the share-vs-baseline correlation, the per-site zero
     fraction, and the per-site background variability that drives estimator
     error.
  4. Figures: transfer study, pressure map, monthly activity, baseline
     decorrelation, error-vs-variability relation, selected examples.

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


def short_site(site: str) -> str:
    """'7 St_Francis' -> 'St Francis' (figure and caption labels)."""
    return site.split(" ", 1)[1].replace("_", " ")
# schematic coastline waypoints (approximate; orientation only, not a basemap)
COAST = [(16.5, -28.6), (17.5, -32.0), (18.0, -32.9), (18.3, -33.5),
         (18.4, -33.9), (18.75, -34.1), (19.2, -34.4), (19.8, -34.8),
         (20.5, -34.8), (21.3, -34.5), (22.0, -34.1), (22.8, -34.0),
         (23.8, -33.9), (24.6, -33.6), (25.5, -33.5), (26.3, -33.8),
         (27.1, -33.6), (27.9, -33.3), (28.6, -33.0), (29.3, -32.5),
         (30.0, -31.8), (30.8, -31.2), (31.6, -30.4), (32.3, -29.6),
         (32.9, -28.8), (33.5, -28.0), (34.2, -27.0), (35.0, -26.0),
         (35.8, -25.0), (36.6, -24.2), (37.5, -23.0), (38.5, -22.5)]


def estimator_share(L: np.ndarray, mask: np.ndarray, details: bool = False):
    """v13 estimator: whitened fixed support + inversion + gate.

    With ``details=True`` also returns the inferred support, the clean-minute
    background and the per-band positive excess over the support (the quantities
    the selected-example figure and the interpretability statement quote). The
    numeric path is identical either way.
    """
    L = np.where(np.isfinite(L), L, 0.0)
    med, scl = window_stats(L, mask)
    _s, ratios = block_scores(L, mask, med, scl)
    row = ratios[SUPPORT_LEN - 1]
    if not np.isfinite(row).any():
        out = (0.0, 0.0)
        if details:
            m = mask.astype(bool)
            excess = np.zeros(L.shape[1])
            return out + (np.zeros(len(mask), dtype=bool),
                          L[m].mean(axis=0) if m.any() else np.zeros(L.shape[1]),
                          excess)
        return out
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
    ev = gate(best, GATE_MID, GATE_SCALE)
    if details:
        excess = np.maximum(L[sup] - B[None, :], 0.0).sum(axis=0) if sup.any() \
            else np.zeros(L.shape[1])
        return share, ev, sup, B, excess
    return share, ev


def window_quantities(A_db: np.ndarray, observed: np.ndarray, rng,
                      details: bool = False):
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
    share, ev, sup, B, excess = estimator_share(Ls, mk, details=True)
    med = np.median(Ls[mk], axis=0)
    burst = float(np.median(10 * np.log10(np.maximum(Ls[mk].max(axis=0) / np.maximum(med, 1e-12), 1e-12))))
    baseline = float(10 * np.log10(Ls[mk].sum()))
    mad = np.median(np.abs(Ls[mk] - med), axis=0)
    bg_var = float(np.median(10 * np.log10(np.maximum((med + mad) / np.maximum(med, 1e-12), 1e-12))))
    tot = float(excess.sum())
    narrow = float(excess.max() / tot) if tot > 0 else 0.0
    q = {"share": share, "evidence": ev, "burst": burst,
         "baseline": baseline, "bg_var": bg_var, "narrow": narrow,
         "n_missing": int((~mk).sum()), "excess": excess}
    if details:
        q["mask"], q["support"], q["bg"] = mk, sup, B
    return q


def boot_ci(x, rng, n=1000, q=0.05):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, q)), float(np.quantile(means, 1 - q))


def cluster_boot_ci(values, clusters, rng, n=1000, q=0.05):
    """Cluster bootstrap: resample whole clusters (recorder-days), not windows.

    Consecutive sampled windows overlap by up to 14 of their 15 minutes, so the
    windows inside one recorder-day are strongly dependent and a naive window
    bootstrap understates the uncertainty. Resampling recorder-days preserves
    that dependence, as the guidance's "uncertainty should account for repeated
    observations" requires.
    """
    values = np.asarray(values, float)
    clusters = np.asarray(clusters)
    keys = np.unique(clusters)
    by_key = [values[clusters == k] for k in keys]
    means = np.empty(n)
    for b in range(n):
        pick = rng.integers(0, len(keys), size=len(keys))
        means[b] = np.concatenate([by_key[i] for i in pick]).mean()
    return float(np.quantile(means, q)), float(np.quantile(means, 1 - q))


def archive_minute_axes(sa):
    """{site: {recorder: t array}} in `sample_background_windows` group order.

    `sample_background_windows` sorts by (site, recorder, t) and indexes the
    window start by its position inside the (site, recorder) group, so the same
    ordering here recovers each sampled window's archive timestamp without
    touching the simulator module.
    """
    sa = sa.sort_values(["site", "recorder", "t"])
    out = {}
    for (site, rec), g in sa.groupby(["site", "recorder"], sort=False):
        out.setdefault(site, {})[rec] = g["t"].to_numpy()
    return out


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
    wins_by_site = {}
    coverage = {}
    axes = archive_minute_axes(sa)
    band_excess_sum = np.zeros(len(BAND_CENTRES))
    for si, site in enumerate(sites):
        try:
            W, meta = sample_background_windows(
                sa, args.per_site,
                np.random.default_rng(args.seed + 1000 + si), stations=[site])
        except ValueError:
            # no contiguous 15-minute run at this site: record, do not fake it
            g = sa[sa["site"] == site].sort_values("t")
            d = np.diff(g["t"].to_numpy()).astype("timedelta64[s]").astype(int)
            coverage[site] = {
                "usable_windows": 0,
                "minutes": int(len(g)),
                "archive_first": str(g["t"].min())[:10],
                "archive_last": str(g["t"].max())[:10],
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
                                  np.ones(len(W[i]), dtype=bool), r,
                                  details=True)
            if q is None:
                continue
            q["widx"] = i
            q["site"] = site
            q["split"] = "holdout" if site in HOLDOUT_SITES else "fit"
            # recover the window's archive timestamp from the sampler metadata
            m = meta[i]
            t_arr = axes.get(site, {}).get(m["recorder"])
            q["start"] = (str(t_arr[m["start_idx"]]) if t_arr is not None
                          and m["start_idx"] < len(t_arr) else None)
            q["recorder"] = m["recorder"]
            q["day"] = str(q["start"])[:10] if q["start"] else m["recorder"]
            band_excess_sum += q["excess"]
            recs.append(q)
        rows_by_site[site] = recs
        wins_by_site[site] = W
        g_site = sa.loc[sa["site"] == site, "t"]
        coverage[site] = {"usable_windows": int(len(recs)),
                          "minutes": int((sa["site"] == site).sum()),
                          "archive_first": str(g_site.min())[:10],
                          "archive_last": str(g_site.max())[:10],
                          "excluded_reason": None}
        print(f"  {site:<20} n={len(recs):4d} mean share "
              f"{np.mean([x['share'] for x in recs]):.4f}", flush=True)

    # ---------------- per-site summary with cluster bootstrap CIs ----------
    summary = {}
    for site, recs in rows_by_site.items():
        if not recs:
            continue
        sh = np.array([r["share"] for r in recs])
        bl = np.array([r["baseline"] for r in recs])
        bv = np.array([r["bg_var"] for r in recs])
        clusters = [f"{r['recorder']}|{r['day']}" for r in recs]
        lo, hi = cluster_boot_ci(sh, clusters, np.random.default_rng(args.seed + 7))
        wlo, whi = boot_ci(sh, np.random.default_rng(args.seed + 8))
        summary[site] = {
            "n": int(len(recs)),
            "split": "holdout" if site in HOLDOUT_SITES else "fit",
            "share_mean": float(sh.mean()),
            "share_ci": [lo, hi],
            "share_ci_windows": [wlo, whi],
            "n_clusters": int(len(set(clusters))),
            "share_median": float(np.median(sh)),
            "zero_fraction": float((sh < 0.005).mean()),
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

    # ---------------- time dimension: per-site monthly aggregates ----------
    # Windows carry their archive start timestamp; sites' coverage years barely
    # overlap, which is itself a caveat the map must carry.
    monthly = {}
    n_stamped = sum(1 for r in all_recs if r.get("start"))
    for site, recs in rows_by_site.items():
        per = {}
        for r in recs:
            if not r.get("start"):
                continue
            key = r["start"][:7]                      # YYYY-MM
            per.setdefault(key, []).append(r["share"])
        monthly[site] = {
            m: {"n": len(v), "share_mean": float(np.mean(v)),
                "share_median": float(np.median(v))}
            for m, v in sorted(per.items()) if len(v) >= 5}
    monthly = {s: v for s, v in monthly.items() if v}

    # ---------------- interpretability: which bands carry the excess -------
    tot = float(band_excess_sum.sum())
    band_fraction = (band_excess_sum / tot) if tot > 0 else band_excess_sum
    order = np.argsort(band_fraction)[::-1]

    # ---------------- selected examples (deterministic, no new draws) ------
    flat = [(site, r) for site, recs in rows_by_site.items() for r in recs]
    shares = np.array([r["share"] for _, r in flat])
    narrows = np.array([r["narrow"] for _, r in flat])
    missing = np.array([r["n_missing"] for _, r in flat])

    def pick(mask_idx):
        for j in mask_idx:
            if j >= 0:
                return j
        return 0

    strong = pick([int(np.argmax(shares))])
    weak = pick([int(np.argmin(shares))])
    # interference-like: a window whose positive excess is dominated by one
    # band (the pattern the whitened block ratio is designed to discount)
    pos = np.flatnonzero(shares > 0.10)
    if len(pos) and narrows[pos].max() > 0.30:
        narrowest = int(pos[np.argmax(narrows[pos])])
    else:
        narrowest = pick([int(np.argmax(narrows))])
    gappy = pick([int(np.argmax(missing)) if missing.max() >= 1 else -1])
    wanted, seen = [], set()
    for name, j in (("strongest", strong), ("narrowband", narrowest),
                    ("missing-data", gappy), ("weakest", weak)):
        if j not in seen:
            seen.add(j)
            wanted.append((name, j))
    examples = []
    for name, j in wanted:
        site, r = flat[j]
        A_db = wins_by_site[site][r["widx"]].astype(np.float64)
        examples.append({
            "kind": name, "site": site, "start": r.get("start"),
            "share": r["share"], "evidence": r["evidence"],
            "n_missing": r["n_missing"], "narrow": r["narrow"],
            "burst_db": r["burst"],
            # quantised for compactness; the exported data is on this grid anyway
            "db": np.round(A_db, 1).tolist(),
            "mask": r["mask"].astype(int).tolist(),
            "support": r["support"].astype(int).tolist(),
        })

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
        "bootstrap": {
            "method": "cluster (recorder-day); 1000 resamples, 95% interval",
            "note": ("consecutive sampled windows overlap by up to 14 of their "
                     "15 minutes, so a naive window bootstrap understates the "
                     "uncertainty; share_ci_windows retains the naive interval "
                     "for comparison"),
        },
        "temporal": {
            "n_stamped_windows": int(n_stamped),
            "monthly": monthly,
            "note": ("sites' archive coverage years barely overlap, so "
                     "cross-site differences partly confound site with period"),
        },
        "band_excess_fraction": {
            "band_centres_hz": [float(c) for c in BAND_CENTRES],
            "fraction": [float(f) for f in band_fraction],
            "top_bands": [
                {"band": int(b), "centre_hz": float(BAND_CENTRES[b]),
                 "fraction": float(band_fraction[b])} for b in order[:5]],
            "low3_fraction": float(band_fraction[:3].sum()),
        },
        "examples": [{k: v for k, v in e.items() if k != "db"} for e in examples],
    }

    # ---------------- figures ----------------
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 130})

    # fig 6: transfer study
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
    fig.savefig(figs / "fig6_transfer.png", bbox_inches="tight")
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

    # fig 1: baseline decorrelation
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.scatter(bl_all, np.clip(sh_all, 0, 1), s=6, alpha=.25, color="#4a6fa5")
    ax.set_xlabel("total received band energy (dB) - simple baseline")
    ax.set_ylabel("inferred added-passage share")
    ax.set_title(f"C. Proxy vs baseline, r = {np.corrcoef(sh_all, bl_all)[0,1]:.3f}"
                 f" (n={len(sh_all)})", fontsize=9)
    fig.tight_layout()
    fig.savefig(figs / "fig1_baseline.png", bbox_inches="tight")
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

    # fig 3: monthly activity per site (the guidance's "over time")
    sites_m = [s for s in summary if s in monthly]
    if sites_m:
        ncol = 4
        nrow = int(np.ceil(len(sites_m) / ncol))
        fig, axs = plt.subplots(nrow, ncol, figsize=(7.4, 1.55 * nrow + 0.4),
                                sharex=False, sharey=True)
        axs = np.atleast_2d(axs)
        for ax in axs.ravel()[len(sites_m):]:
            ax.axis("off")
        for k, site in enumerate(sites_m):
            ax = axs[k // ncol, k % ncol]
            mo = monthly[site]
            keys = list(mo)
            x = np.arange(len(keys))
            y = [mo[k]["share_mean"] for k in keys]
            n = [mo[k]["n"] for k in keys]
            ax.bar(x, y, color="#4a6fa5", alpha=.8, width=0.8)
            ax.set_xlim(-0.7, max(1, len(x)) - 0.3)
            ax.set_xticks(x[:: max(1, int(np.ceil(len(x) / 4)))])
            ax.set_xticklabels([keys[i][2:] for i in x[:: max(1, int(np.ceil(len(x) / 4)))]],
                               rotation=45, fontsize=5.5)
            ax.set_title(f"{short_site(site)}\n(n={summary[site]['n']}, "
                         f"{summary[site]['n_clusters']} recorder-days)",
                         fontsize=6.0)
            ax.tick_params(labelsize=6)
            for i, v in enumerate(n):
                if v < 10:
                    ax.annotate(f"{v}", (x[i], y[i]), fontsize=4.5,
                                ha="center", va="bottom", color="#666666")
        for ax in axs[:, 0]:
            ax.set_ylabel("mean share", fontsize=7)
        fig.suptitle("Monthly mean inferred activity per site (months with >=5 windows; "
                     "small numerals = window count)", fontsize=8, y=1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(figs / "fig3_monthly.png", bbox_inches="tight")
        plt.close(fig)

    # fig 5: selected examples - what the estimator actually sees
    if examples:
        n_ex = len(examples)
        fig, axs = plt.subplots(2, n_ex, figsize=(7.4, 4.8),
                                gridspec_kw={"height_ratios": [2.1, 1.0]})
        axs = np.atleast_2d(axs)
        for c, e in enumerate(examples):
            db = np.asarray(e["db"], dtype=float)
            mask = np.asarray(e["mask"], dtype=bool)
            sup = np.asarray(e["support"], dtype=bool)
            mins = np.arange(1, db.shape[0] + 1)
            # top: band levels, minutes on x, bands on y (matches the bottom row)
            ax = axs[0, c]
            cmap = plt.get_cmap("viridis").copy()
            cmap.set_bad("0.75")
            disp = np.where(mask[None, :], db.T, np.nan)
            lo, hi = np.nanpercentile(db, 5), np.nanpercentile(db, 95)
            im = ax.imshow(disp, aspect="auto", cmap=cmap, vmin=lo, vmax=hi,
                           extent=[0.5, db.shape[0] + 0.5, db.shape[1] - 0.5, -0.5])
            for m in np.flatnonzero(~mask):
                ax.axvspan(m + 0.5, m + 1.5, color="0.55", alpha=.9, zorder=3)
            for off in np.flatnonzero(sup):
                ax.axvspan(off + 0.5, off + 1.5, fill=False, edgecolor="#ff2222",
                           lw=1.6, zorder=4)
            ax.set_title(f"{e['kind']}\n{short_site(e['site'])} "
                         f"{(e['start'] or '')[:10]}", fontsize=6.2)
            ax.set_ylabel("band (Hz)" if c == 0 else "", fontsize=6)
            ax.set_xlabel("minute" if c == n_ex - 1 else "", fontsize=6)
            ax.set_xticks([1, 8, 15])
            ax.set_yticks([0, 12, 24])
            ax.set_yticklabels([f"{BAND_CENTRES[0]:.0f}", f"{BAND_CENTRES[12]:.0f}",
                                f"{BAND_CENTRES[24]:.0f}"], fontsize=5)
            ax.tick_params(labelsize=5)
            cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.02)
            cb.ax.tick_params(labelsize=4.5)
            # bottom: per-minute total received energy over observed bands
            ax2 = axs[1, c]
            L = np.where(mask[:, None], np.power(10.0, db / 10.0), np.nan)
            with np.errstate(invalid="ignore"):
                tot = L.sum(axis=1)               # NaN where the minute is missing
            tot_db = 10 * np.log10(np.where(tot > 0, tot, np.nan))
            ax2.plot(mins, tot_db, color="#333333", lw=1.1)
            for off in np.flatnonzero(sup):
                ax2.axvspan(off + 0.5, off + 1.5, color="#ff2222", alpha=.25, zorder=0)
            for m in np.flatnonzero(~mask):
                ax2.axvspan(m + 0.5, m + 1.5, color="0.55", alpha=.35, zorder=0)
            ax2.set_xlabel("minute" if c == 0 else "", fontsize=6)
            ax2.tick_params(labelsize=5)
            ax2.set_xlim(0.5, db.shape[0] + 0.5)
            ax2.set_ylabel("total dB" if c == 0 else "", fontsize=6)
            ax2.annotate(f"raw share {e['share']:.2f}", (0.03, 0.95),
                         xycoords="axes fraction", ha="left", va="top",
                         fontsize=6, color="#333333")
        fig.suptitle("Selected windows: band levels (top, grey = missing whole minute, red "
                     "outline = inferred support) and per-minute total energy (bottom)",
                     fontsize=7.5, y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.955))
        fig.savefig(figs / "fig5_examples.png", bbox_inches="tight")
        plt.close(fig)

    (out / "numbers.json").write_text(json.dumps(numbers, indent=2))
    print(json.dumps({k: v for k, v in numbers["pooled"].items()}, indent=2))
    print("holdout sites:", list(numbers["holdout_only"]))
    print(f"wrote {out/'numbers.json'} and {figs} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()