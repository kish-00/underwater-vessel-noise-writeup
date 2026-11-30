"""Construction-faithful simulator v3 (minute-band domain).

This simulator follows the construction notes in
``Data/maritime_starter_notebook.ipynb`` at the resolution actually supplied to
models: minute x third-octave-band energy.

For each synthetic window:

1. sample a contiguous 15-minute released-SA background;
2. sample a VTUAD minute-band passage and vary its time trajectory by
   minute-axis resampling, placement, and a smooth envelope;
3. apply an ARBITRARY per-band channel (independent 25-band log gains, not a
   3-dof polynomial basis);
4. scale the passage in linear energy so the exact share over observed cells
   equals a pre-drawn physical energy ratio;
5. apply a fixed a-priori whole-minute mask and round the mixed dB values to
   one decimal to mirror the export.

Nothing in this script reads Test.csv or the leaderboard. All draws are
seeded and all labels are assigned by the simulator itself.

Outputs under ``--out``:

* ``part_NNNN.npz``   numeric arrays for a chunk
* ``part_NNNN.jsonl`` oracle manifest for a chunk
* ``diagnostics.json`` aggregate train-side diagnostics

Usage:
  UVN_CACHE=Data/sa_cache python3 src/sim_faithful_v3.py \
      --out Data/phase1/sim_v3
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
from uvn_common import (BAND_CENTRES, N_BANDS, N_MINUTES, band_columns_for,
                        load_sa_archive)             # noqa: E402

EPS = 1e-300
ROOT = Path(__file__).resolve().parents[1]

# Fixed a-priori station split used in earlier train-side gates. It is not
# derived from Test.csv or from leaderboard information.
HOLDOUT_SITES = {"5 St Croix Island", "9 Fish Hoek", "13 Saldhana Bay"}

# Time-stretch range retained from the earlier a-priori simulator so that
# results remain comparable. Values are in "playback speed" units; the new
# duration is round(original_duration / stretch).
STRETCH_LO, STRETCH_HI = 0.75, 1.35

# Relative-energy range retained from the earlier a-priori simulator. The
# resulting share is rho / (1 + rho); no target value is assumed.
RHO_DB_LO, RHO_DB_HI = -20.0, 5.0

ENVELOPES = ("constant", "approach", "fade", "bell")


# ---------------------------------------------------------------------------
# data loaders
# ---------------------------------------------------------------------------
def load_minute_bank(path: Path) -> dict:
    """Return {clip: {class, linear (n_minutes, 25), duration_sec}}."""
    bcols = [f"TOL_{c}" for c in BAND_CENTRES]
    df = pd.read_parquet(path)
    missing = [c for c in bcols if c not in df.columns]
    if missing:
        raise KeyError(f"minute bank missing band columns: {missing[:3]}")
    clips = {}
    for clip, g in df.sort_values(["clip", "minute_idx"]).groupby("clip", sort=False):
        arr_db = g[bcols].to_numpy(dtype=np.float64)
        if not np.isfinite(arr_db).all() or arr_db.shape[0] < 1:
            continue
        clips[clip] = {
            "class": str(g["class"].iloc[0]),
            "linear": np.power(10.0, arr_db / 10.0),
            "duration_sec": float(g["duration_sec"].iloc[0]),
        }
    return clips


def sample_background_windows(sa: pd.DataFrame, n: int, rng: np.random.Generator,
                              stations=None):
    """Sample contiguous 15-minute SA windows exactly without replacement.

    Returns (windows[n,15,25] dB, metadata[n] dicts). Sampling is exact: every
    valid contiguous start has equal probability, and no allocation deficit is
    silently dropped.
    """
    bcols = band_columns_for(sa.columns)
    if stations:
        sa = sa[sa["site"].isin(stations)]
    if sa.empty:
        raise ValueError("no SA rows for requested station filter")
    sa = sa.sort_values(["site", "recorder", "t"]).reset_index(drop=True)

    groups, global_starts = [], []
    for (site, rec), g in sa.groupby(["site", "recorder"], sort=False):
        if len(g) < N_MINUTES:
            continue
        ts = g["t"].to_numpy()
        deltas = np.diff(ts).astype("timedelta64[s]").astype(np.int64)
        ok = np.concatenate([[True], deltas == 60])
        run_ok = (np.convolve(ok.astype(np.int32),
                              np.ones(N_MINUTES, dtype=np.int32),
                              mode="valid") == N_MINUTES)
        idx = np.flatnonzero(run_ok)
        if len(idx) == 0:
            continue
        groups.append((site, rec, g[bcols].to_numpy(dtype=np.float64), idx))
        global_starts.append(len(groups) - 1)

    counts = np.array([len(g[3]) for g in groups], dtype=np.int64)
    total = int(counts.sum())
    if total == 0:
        raise ValueError("no contiguous 15-minute SA windows")
    offsets = np.concatenate([[0], np.cumsum(counts)])
    replace = n > total
    picks = rng.choice(total, size=n, replace=replace)
    group_ids = np.searchsorted(offsets[1:], picks, side="right")

    W = np.empty((n, N_MINUTES, N_BANDS), dtype=np.float64)
    meta = []
    for k, (gid, pick) in enumerate(zip(group_ids, picks)):
        site, rec, arr, idx = groups[gid]
        local = int(idx[pick - offsets[gid]])
        W[k] = arr[local:local + N_MINUTES]
        meta.append({
            "site": str(site),
            "recorder": str(rec),
            "start_idx": int(local),
            "split": "holdout" if site in HOLDOUT_SITES else "fit",
        })
    return W, meta


# ---------------------------------------------------------------------------
# simulator primitives
# ---------------------------------------------------------------------------
def draw_channel(rng, sigma_db: float) -> np.ndarray:
    """Arbitrary relative per-band gain in dB, centred to remove global gain."""
    z = rng.normal(0.0, 1.0, N_BANDS)
    g = sigma_db * (z - z.mean())
    return np.clip(g, -3.0 * sigma_db, 3.0 * sigma_db)


def draw_envelope(rng, n_minutes: int):
    """Fixed a-priori time-trajectory family; returns (name, linear gain)."""
    u = np.linspace(0.0, 1.0, n_minutes)
    name = ENVELOPES[int(rng.integers(len(ENVELOPES)))]
    if name == "constant":
        gain = np.ones(n_minutes)
    elif name == "approach":
        gain = 0.25 + 0.75 * np.sin(np.pi * u) ** 0.5
    elif name == "fade":
        gain = np.where(u < 0.5, 0.5 + u, 1.5 - u)
    else:  # bell
        gain = np.exp(-0.5 * ((u - 0.5) / 0.25) ** 2)
    return name, gain


def warp_passage(template: np.ndarray, rng, sigma_db: float):
    """Return (V0[15,25], info) before energy scaling."""
    n_src = template.shape[0]
    duration = int(rng.integers(1, min(N_MINUTES, n_src) + 1))
    start = int(rng.integers(0, n_src - duration + 1))
    seg = template[start:start + duration]              # linear energy

    stretch = float(rng.uniform(STRETCH_LO, STRETCH_HI))
    new_duration = int(np.clip(round(duration / stretch), 1, N_MINUTES))
    stretch_eff = duration / new_duration

    src_x = np.arange(duration, dtype=np.float64)
    dst_x = np.linspace(0.0, duration - 1.0, new_duration)
    warped = np.empty((new_duration, N_BANDS), dtype=np.float64)
    for b in range(N_BANDS):
        warped[:, b] = np.interp(dst_x, src_x, seg[:, b])

    env_name, env = draw_envelope(rng, new_duration)
    channel_db = draw_channel(rng, sigma_db)
    channel_lin = np.power(10.0, channel_db / 10.0)
    warped *= env[:, None] * channel_lin[None, :]

    offset = int(rng.integers(0, N_MINUTES - new_duration + 1))
    V0 = np.zeros((N_MINUTES, N_BANDS), dtype=np.float64)
    V0[offset:offset + new_duration] = warped
    support = np.zeros(N_MINUTES, dtype=bool)
    support[offset:offset + new_duration] = True

    info = {
        "source_start": int(start),
        "source_duration_min": int(duration),
        "stretch_requested": stretch,
        "stretch_effective": float(stretch_eff),
        "new_duration_min": int(new_duration),
        "offset_min": int(offset),
        "envelope": env_name,
        "channel_db": channel_db.tolist(),
    }
    return V0, support, info


def draw_mask(rng, kind: str):
    """Whole-minute mask. `prior` is independent of Test.csv."""
    mask = np.ones(N_MINUTES, dtype=bool)
    if kind == "prior":
        p_missing = 0.50
        p_edge = 0.80
    elif kind == "export":
        # Fixed descriptive export rates, already disclosed in COMPLIANCE.md.
        p_missing = 0.0
        p_edge = 0.0
    else:
        raise ValueError(f"unknown mask kind {kind}")

    if kind == "prior":
        if rng.random() < p_missing:
            minute = (int(rng.choice([0, N_MINUTES - 1]))
                      if rng.random() < p_edge
                      else int(rng.integers(1, N_MINUTES - 1)))
            mask[minute] = False
    else:
        if rng.random() < 624 / 1500:
            mask[0] = False
        if rng.random() < 100 / 1500:
            mask[-1] = False
        if rng.random() < 8 / 1500:
            mask[int(rng.integers(1, N_MINUTES - 1))] = False
    return mask


def low3_ratio_fraction(db: np.ndarray) -> float:
    """Fixed per-window shape statistic: low-3 share of loudest/quietest ratio.

    ``db`` is a (15,25) dB matrix with NaN for missing minutes. The loudest and
    quietest observed minutes are chosen by total linear energy over all
    observed bands; the statistic is the fraction of the per-band ratio energy
    falling in the first three bands. It is invariant to a global dB shift.
    """
    L = np.power(10.0, np.asarray(db, dtype=np.float64) / 10.0)
    ok = np.isfinite(L).all(axis=1)
    if ok.sum() < 2:
        return float("nan")
    E = L[ok]
    totals = E.sum(axis=1)
    loud = E[int(np.argmax(totals))]
    quiet = E[int(np.argmin(totals))]
    ratio = loud / np.maximum(quiet, EPS)
    den = ratio.sum()
    return float(ratio[:3].sum() / den) if den > 0 else float("nan")


def make_example(bg_db, B_lin, V0, support, mask, share_target, quantize=True):
    """Scale V to an exact observed-cell share and build the mixed window."""
    obs = mask[:, None]
    sum_B = float((B_lin * obs).sum())
    sum_V0 = float((V0 * obs).sum())
    is_null = not np.any(V0 > 0.0)
    if sum_B <= 0 or (not is_null and sum_V0 <= EPS):
        return None

    rho = share_target / (1.0 - share_target)
    scale = 0.0 if is_null else rho * sum_B / sum_V0
    V = V0 * scale
    M = B_lin + V

    recon = float((V * obs).sum() / (M * obs).sum())
    share_full = float(V.sum() / M.sum())
    share_quantized = float("nan")
    if quantize:
        M_db = np.round(10.0 * np.log10(np.maximum(M, EPS)), 1)
        Lq = np.power(10.0, M_db / 10.0)
        share_quantized = float((V * obs).sum() / np.maximum((Lq * obs).sum(), EPS))
        X_obs = np.where(mask[:, None], M_db, np.nan)
    else:
        X_obs = np.where(mask[:, None],
                         10.0 * np.log10(np.maximum(M, EPS)), np.nan)

    return {
        "B_lin": B_lin,
        "V_lin": V,
        "M_lin": M,
        "X_obs": X_obs,
        "mask": mask,
        "support": support,
        "share_full": share_full,
        "share_observed": recon,
        "share_quantized": share_quantized,
        "shape_stat": low3_ratio_fraction(X_obs),
    }


# ---------------------------------------------------------------------------
# dataset generation
# ---------------------------------------------------------------------------
def build_spec(args) -> list[dict]:
    spec = []
    for i in range(args.n_core):
        spec.append({"stratum": "core", "sigma": args.sigma_core})
    for i in range(args.n_stress):
        spec.append({"stratum": "stress", "sigma": args.sigma_stress})
    for i in range(args.n_ambient):
        spec.append({"stratum": "ambient_ref", "sigma": args.sigma_core})
    for i in range(args.n_null):
        spec.append({"stratum": "null", "sigma": 0.0})
    return spec


def generate(args) -> None:
    bg_rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bank = load_minute_bank(Path(args.bank))
    vessel = [(clip, d) for clip, d in bank.items() if d["class"] != "background"]
    ambient = [(clip, d) for clip, d in bank.items() if d["class"] == "background"]
    if not vessel or not ambient:
        raise ValueError("minute bank lacks vessel or background-labelled clips")

    sa = load_sa_archive()
    spec = build_spec(args)
    n_total = len(spec)
    if n_total == 0:
        raise ValueError("no examples requested")
    station_filter = None
    if args.split == "fit":
        station_filter = sorted(set(sa["site"].unique()) - HOLDOUT_SITES)
    elif args.split == "holdout":
        station_filter = sorted(HOLDOUT_SITES)
    bg_windows, bg_meta = sample_background_windows(sa, n_total, bg_rng, station_filter)
    print(f"background windows: {bg_windows.shape}, clips: {len(vessel)} vessel / "
          f"{len(ambient)} ambient-reference", flush=True)

    written = 0
    label_errors = []
    for ci in range(0, n_total, args.chunk):
        part_path = out / f"part_{ci // args.chunk:04d}.npz"
        meta_path = out / f"part_{ci // args.chunk:04d}.jsonl"
        if part_path.exists() and meta_path.exists():
            print(f"skip existing {part_path.name}", flush=True)
            continue
        # Independent chunk stream: resumability does not depend on how many
        # earlier chunks happened to be skipped.
        rng = np.random.default_rng(args.seed + ci)

        hi = min(ci + args.chunk, n_total)
        n = hi - ci
        X = np.full((n, N_MINUTES, N_BANDS), np.nan, dtype=np.float64)
        Bs = np.zeros((n, N_MINUTES, N_BANDS), dtype=np.float64)
        Vs = np.zeros((n, N_MINUTES, N_BANDS), dtype=np.float64)
        Ms = np.zeros((n, N_MINUTES, N_BANDS), dtype=np.float64)
        mask_arr = np.zeros((n, N_MINUTES), dtype=bool)
        sup_arr = np.zeros((n, N_MINUTES), dtype=bool)
        share_full = np.zeros(n)
        share_obs = np.zeros(n)
        share_q = np.zeros(n)
        shape = np.zeros(n)
        rows = []

        for j in range(n):
            k = ci + j
            item = spec[k]
            stratum = item["stratum"]
            bg_db = bg_windows[k]
            B_lin = np.power(10.0, bg_db / 10.0)
            mask = draw_mask(rng, args.mask)
            obs = mask[:, None]

            if stratum == "null":
                V0 = np.zeros_like(B_lin)
                support = np.zeros(N_MINUTES, dtype=bool)
                info = {"stratum": stratum}
                share_target = 0.0
            else:
                pool = ambient if stratum == "ambient_ref" else vessel
                clip, d = pool[int(rng.integers(len(pool)))]
                V0, support, info = warp_passage(d["linear"], rng, item["sigma"])
                info.update({"stratum": stratum, "clip": clip, "class": d["class"]})
                rho_db = float(rng.uniform(RHO_DB_LO, RHO_DB_HI))
                share_target = float(1.0 / (1.0 + np.power(10.0, -rho_db / 10.0)))

            rec = make_example(bg_db, B_lin, V0, support, mask, share_target,
                               quantize=not args.no_quantize)
            if rec is None:
                # Passage entirely inside missing minutes: unobservable. Redraw
                # with the same deterministic RNG stream until valid.
                while rec is None:
                    if stratum == "null":
                        raise RuntimeError("null example unexpectedly invalid")
                    clip, d = pool[int(rng.integers(len(pool)))]
                    V0, support, info = warp_passage(d["linear"], rng, item["sigma"])
                    info.update({"stratum": stratum, "clip": clip, "class": d["class"]})
                    rho_db = float(rng.uniform(RHO_DB_LO, RHO_DB_HI))
                    share_target = float(1.0 / (1.0 + np.power(10.0, -rho_db / 10.0)))
                    rec = make_example(bg_db, B_lin, V0, support, mask, share_target,
                                       quantize=not args.no_quantize)

            X[j] = rec["X_obs"]
            Bs[j] = rec["B_lin"]
            Vs[j] = rec["V_lin"]
            Ms[j] = rec["M_lin"]
            mask_arr[j] = mask
            sup_arr[j] = support
            share_full[j] = rec["share_full"]
            share_obs[j] = rec["share_observed"]
            share_q[j] = rec["share_quantized"]
            shape[j] = rec["shape_stat"]
            label_errors.append(abs(rec["share_observed"] - share_target))

            row = {
                "index": k,
                "stratum": stratum,
                "site": bg_meta[k]["site"],
                "recorder": bg_meta[k]["recorder"],
                "start_idx": bg_meta[k]["start_idx"],
                "split": bg_meta[k]["split"],
                "mask_minutes": np.flatnonzero(~mask).tolist(),
                "support_minutes": np.flatnonzero(support).tolist(),
                "share_full": float(share_full[j]),
                "share_observed": float(share_obs[j]),
                "share_quantized": float(share_q[j]),
                "shape_stat": float(shape[j]),
                "target_share": float(share_target),
            }
            row.update(info)
            rows.append(row)

        np.savez_compressed(
            part_path,
            X_obs=X.astype(np.float32),
            B_lin=Bs.astype(np.float32),
            V_lin=Vs.astype(np.float32),
            M_lin=Ms.astype(np.float32),
            mask=mask_arr,
            support=sup_arr,
            share_full=share_full,
            share_observed=share_obs,
            share_quantized=share_q,
            shape_stat=shape,
        )
        with meta_path.open("w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        written += n
        print(f"wrote {part_path.name}: {n} examples ({written}/{n_total})", flush=True)

    write_diagnostics(out, args)


def write_diagnostics(out: Path, args) -> None:
    parts = sorted(out.glob("part_*.npz"))
    metas = sorted(out.glob("part_*.jsonl"))
    if not parts:
        return
    obs = np.concatenate([np.load(p, allow_pickle=False)["share_observed"] for p in parts])
    full = np.concatenate([np.load(p, allow_pickle=False)["share_full"] for p in parts])
    q = np.concatenate([np.load(p, allow_pickle=False)["share_quantized"] for p in parts])
    shape = np.concatenate([np.load(p, allow_pickle=False)["shape_stat"] for p in parts])
    sup = np.concatenate([np.load(p, allow_pickle=False)["support"] for p in parts])
    mask = np.concatenate([np.load(p, allow_pickle=False)["mask"] for p in parts])

    rows = []
    for p in metas:
        for line in p.read_text().splitlines():
            rows.append(json.loads(line))
    strata = sorted({r["stratum"] for r in rows})

    errs = []
    for p in parts:
        d = np.load(p, allow_pickle=False)
        B, V, M = d["B_lin"], d["V_lin"], d["M_lin"]
        obs_mask = d["mask"][:, :, None]
        recon = (V * obs_mask).sum(axis=(1, 2)) / np.maximum(
            (M * obs_mask).sum(axis=(1, 2)), EPS)
        errs.append(np.abs(recon - d["share_observed"]))
    max_label_err = float(max(float(np.max(e)) for e in errs))

    null_shape = shape[np.array([r["stratum"] == "null" for r in rows])]
    diag = {
        "seed": args.seed,
        "n_examples": int(len(obs)),
        "n_parts": int(len(parts)),
        "config": {
            "n_core": args.n_core, "n_stress": args.n_stress,
            "n_ambient": args.n_ambient, "n_null": args.n_null,
            "chunk": args.chunk, "mask": args.mask, "split": args.split,
            "sigma_core_db": args.sigma_core,
            "sigma_stress_db": args.sigma_stress,
            "quantized": not args.no_quantize,
            "stretch_range": [STRETCH_LO, STRETCH_HI],
            "rho_db_range": [RHO_DB_LO, RHO_DB_HI],
        },
        "label_audit": {
            "max_abs_share_error": max_label_err,
            "full_share_min": float(full.min()),
            "full_share_max": float(full.max()),
            "observed_share_min": float(obs.min()),
            "observed_share_max": float(obs.max()),
        },
        "share_quantization": {
            "max_abs_share_delta": float(np.nanmax(np.abs(q - obs))),
            "mean_abs_share_delta": float(np.nanmean(np.abs(q - obs))),
        },
        "support_minutes": {
            "min": int(sup.sum(axis=1).min()),
            "median": float(np.median(sup.sum(axis=1))),
            "max": int(sup.sum(axis=1).max()),
            "windows_with_no_support": int(np.sum(sup.sum(axis=1) == 0)),
        },
        "missing_minutes": {
            "min": int((~mask).sum(axis=1).min()),
            "median": float(np.median((~mask).sum(axis=1))),
            "max": int((~mask).sum(axis=1).max()),
        },
        "strata": {},
    }

    for stratum in strata:
        idx = np.array([r["stratum"] == stratum for r in rows])
        s = shape[idx]
        y = obs[idx]
        diag["strata"][stratum] = {
            "n": int(idx.sum()),
            "share_mean": float(np.nanmean(y)),
            "share_p10_p50_p90": [float(np.percentile(y, q0)) for q0 in (10, 50, 90)],
            "shape_p10_p50_p90": [float(np.nanpercentile(s, q0)) for q0 in (10, 50, 90)],
        }

    if len(null_shape) > 10:
        thr = float(np.quantile(null_shape, 0.05))
        diag["shape_separation"] = {
            "null_5pct_threshold": thr,
            "null_median": float(np.median(null_shape)),
            "flagged_fraction_by_stratum": {
                st: float(np.mean(shape[np.array(
                    [r["stratum"] == st for r in rows])] < thr))
                for st in strata
            },
        }

    channels = np.array([np.array(r["channel_db"]) for r in rows
                         if "channel_db" in r], dtype=np.float64)
    if len(channels) > 5:
        sv = np.linalg.svd(channels - channels.mean(axis=0), compute_uv=False)
        ev = sv ** 2
        cum = np.cumsum(ev / ev.sum())
        diag["channel_nondegeneracy"] = {
            "n_channels": int(len(channels)),
            "effective_rank_99pct": int(np.searchsorted(cum, 0.99) + 1),
            "singular_value_ratio_1_25": float(sv[0] / max(sv[-1], EPS)),
        }

    (out / "diagnostics.json").write_text(json.dumps(diag, indent=2))
    print(json.dumps({
        "n": diag["n_examples"],
        "max_label_error": max_label_err,
        "shape_separation": diag.get("shape_separation"),
        "channel": diag.get("channel_nondegeneracy"),
    }, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Data/phase1/sim_v3")
    ap.add_argument("--bank", default="Data/vtuad_bank_minute.parquet")
    ap.add_argument("--n-core", type=int, default=1200)
    ap.add_argument("--n-stress", type=int, default=300)
    ap.add_argument("--n-ambient", type=int, default=100)
    ap.add_argument("--n-null", type=int, default=600)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--sigma-core", type=float, default=4.0)
    ap.add_argument("--sigma-stress", type=float, default=8.0)
    ap.add_argument("--mask", choices=("prior", "export"), default="prior")
    ap.add_argument("--split", choices=("all", "fit", "holdout"), default="all")
    ap.add_argument("--no-quantize", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    generate(args)
    print(f"done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
