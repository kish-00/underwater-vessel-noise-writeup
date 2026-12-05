"""Recompute the eight measured bounds A-H used in section 7 of the write-up.

Every number in section 7 is written to `Data/phase1/writeup/bounds.json` by
this script and read back by `src/writeup_pdf.py`; the PDF builder contains no
inline bound.  The bounds are measured on the labelled construction-faithful
simulator (`sim_v3`, seed 20261129) and on stored Track S / Track C artifacts.
The only test-side quantity is the prominence distribution in E, which is
descriptive and is labelled as such in the JSON and the PDF.

No test row, no leaderboard value and no test-fitted threshold enters any
bound.  The recorded-and-unused LB-implied k* ~ 0.22 is not read or written.

Usage:
  python3 src/bounds_analysis.py --out Data/phase1/writeup
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase3_baseline import local_linear_baseline  # noqa: E402
from phase3_sbd4 import _share_for_run, noise_scale_db  # noqa: E402
from uvn_common import BAND_CENTRES, load_test  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261201


def _path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def load_sim(sim_dir: Path) -> dict:
    """Load the simulator parts and JSONL sidecars, in order.

    This mirrors `tc_eval.load_sim`; the local copy keeps the bounds script
    independent of the matcher stack (`tc_matcher`/`tc_eval`), which is not
    part of the write-up code package.
    """
    X, mask, support, share_obs, share_q, B_true, V_true = [], [], [], [], [], [], []
    meta = []
    for part in sorted(sim_dir.glob("part_*.npz")):
        d = np.load(part)
        X.append(d["X_obs"])
        mask.append(d["mask"])
        support.append(d["support"])
        share_obs.append(d["share_observed"])
        share_q.append(d["share_quantized"])
        B_true.append(d["B_lin"])
        V_true.append(d["V_lin"])
        side = part.with_suffix(".jsonl")
        for line in side.read_text().splitlines():
            if line.strip():
                meta.append(json.loads(line))
    return {
        "X": np.concatenate(X), "mask": np.concatenate(mask),
        "support": np.concatenate(support), "share_obs": np.concatenate(share_obs),
        "share_q": np.concatenate(share_q), "B": np.concatenate(B_true),
        "V": np.concatenate(V_true), "meta": meta,
    }


def db(x: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(x, 1e-300))


def stats(pred: np.ndarray, truth: np.ndarray) -> dict:
    pred = np.asarray(pred, dtype=np.float64)
    return {
        "rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
        "bias": float(np.mean(pred - truth)),
    }


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator,
                 n: int = 1000) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    draws = np.array([rng.choice(values, values.size, replace=True).mean()
                      for _ in range(n)])
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", default="Data/phase1/sim_v3")
    ap.add_argument("--track-s", default="Data/phase1/trackS")
    ap.add_argument("--track-c", default="Data/phase1/trackC")
    ap.add_argument("--out", default="Data/phase1/writeup")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)

    sim = load_sim(_path(args.sim))
    B = sim["B"].astype(np.float64)
    V = sim["V"].astype(np.float64)
    X = sim["X"].astype(np.float64)
    mask, sup = sim["mask"], sim["support"]
    pos = np.array([m.get("stratum", "core") != "null" for m in sim["meta"]])
    y = sim["share_obs"].astype(np.float64)
    M = B + V

    # ------------------------------------------------------------------ B, C, D
    # C and D run over every positive with a non-empty observed support;
    # B needs at least three clean (non-support) minutes to define the
    # clean-minute band mean, so it covers the subset that has them.
    b_err, b_scatter, dom, support_only = [], [], [], []
    raw, soft, rows = [], [], []
    for i in np.flatnonzero(pos):
        obs, s = mask[i], sup[i]
        cells = s & obs
        use = obs & (~s)
        if not cells.any():
            continue

        # B: irreducible temporal background floor, measured against true B.
        if use.sum() >= 3:
            pred = B[i][use].mean(axis=0)
            b_err.append(float(np.median(np.abs(db(B[i][cells]) - db(pred)[None, :]))))
            b_scatter.append(float(np.median(
                np.std(db(B[i][use]) - db(pred)[None, :], axis=0))))

        # C: how much of the support energy is actually the added vessel, and
        # what a support-only estimator (call the support energy the vessel)
        # would score.
        dom.append(float(V[i][cells].sum() / M[i][cells].sum()))
        support_only.append(float(M[i][cells].sum() / M[i][obs].sum()))

        # D: plain excess (the shipped magnitude), the 1.5-sigma soft
        # threshold, and the per-band Wiener posterior mean (MMSE).
        L = np.where(obs[:, None], M[i], 0.0)
        sh0, _ = _share_for_run(L, obs, s, 0.0)
        sh15, _ = _share_for_run(L, obs, s, 1.5)
        raw.append(sh0)
        soft.append(sh15)

        Bll = local_linear_baseline(L, obs, s)
        sdb = noise_scale_db(L, obs, s)
        sigma = (np.log(10.0) / 10.0) * sdb[None, :] * np.maximum(Bll, 1e-300)
        rows.append((i, obs, cells, Bll, sigma, L - Bll))

    n = len(raw)
    assert n == int(pos.sum()), (n, int(pos.sum()))

    # Per-band prior on the added-vessel linear energy, fitted on the labelled
    # simulator's support cells (a train-side bound, not a test-fitted prior).
    v_cells = np.concatenate([V[i][c] for i, _o, c, *_ in rows])
    m_b = v_cells.mean(axis=0)
    s_b = v_cells.std(axis=0)
    mmse = []
    for i, obs, cells, _Bll, sigma, x in rows:
        post = m_b[None, :] + (s_b[None, :] ** 2) / (
            s_b[None, :] ** 2 + sigma ** 2) * (x - m_b[None, :])
        total = float(np.where(obs[:, None], M[i], 0.0).sum())
        mmse.append(float(np.clip(
            np.where(cells[:, None], post, 0.0).sum() / max(total, 1e-300), 0.0, 1.0)))

    dom = np.asarray(dom)
    support_only = np.asarray(support_only)
    truth = y[pos]

    B_bound = {
        "prediction_error_db_mean": float(np.mean(b_err)),
        "prediction_error_db_median": float(np.median(b_err)),
        "prediction_error_db_ci95": bootstrap_ci(np.asarray(b_err), rng),
        "clean_minute_scatter_db_mean": float(np.mean(b_scatter)),
        "clean_minute_scatter_db_median": float(np.median(b_scatter)),
        "n": int(len(b_err)),
        "definition": (
            "prediction error = median |B_true(dB) - clean-minute band mean(dB)| "
            "over support cells, per window; scatter = per-band std of clean-minute "
            "B_true deviations around their band mean, median over bands, per window"
        ),
    }
    C_bound = {
        "vessel_fraction_support_mean": float(dom.mean()),
        "vessel_fraction_support_median": float(np.median(dom)),
        "vessel_fraction_above_half": float((dom > 0.5).mean()),
        "vessel_fraction_ci95": bootstrap_ci(dom, rng),
        "support_only_rmse": float(np.sqrt(np.mean((support_only - truth) ** 2))),
        "support_only_bias": float(np.mean(support_only - truth)),
        "support_only_mean_pred": float(support_only.mean()),
        "mean_true": float(truth.mean()),
        "n": int(n),
    }
    D_bound = {
        "raw_excess": stats(raw, truth),
        "soft_threshold_kappa": 1.5,
        "soft_threshold": stats(soft, truth),
        "per_band_mmse": stats(mmse, truth),
        "raw_ci95": bootstrap_ci(np.asarray(raw) - truth, rng),
        "soft_ci95": bootstrap_ci(np.asarray(soft) - truth, rng),
        "n": int(n),
        "definition": (
            "oracle support; plain excess = max(L - local-linear B, 0); soft = "
            "max(L - B - 1.5*sigma_lin, 0); MMSE = per-band Wiener posterior mean "
            "with a labelled-simulator prior on V and the window's own noise scale"
        ),
    }

    # ------------------------------------------------------------------------ E
    _, A_test, cm = load_test()
    mt = cm.all(axis=2)
    band_sel = np.flatnonzero((BAND_CENTRES >= 250.0) & (BAND_CENTRES <= 8000.0))

    def prominence(W_db: np.ndarray, obs: np.ndarray) -> np.ndarray:
        out = []
        for i in range(len(W_db)):
            o = obs[i]
            if o.sum() < 3:
                continue
            Y = np.where(o[:, None], W_db[i], np.nan)[:, band_sel]
            out.append(float(np.nanmedian(
                np.nanmax(Y, axis=0) - np.nanmedian(Y, axis=0))))
        return np.asarray(out)

    pcts = [25, 50, 75, 90]
    E_bound = {
        "percentiles": pcts,
        "sim_positive_db": [float(v) for v in np.percentile(
            prominence(X[pos], mask[pos]), pcts)],
        "sim_null_db": [float(v) for v in np.percentile(
            prominence(X[~pos], mask[~pos]), pcts)],
        "test_db": [float(v) for v in np.percentile(prominence(A_test, mt), pcts)],
        "sum_v_over_sum_b_p50": float(np.median(
            [V[i][mask[i]].sum() / B[i][mask[i]].sum() for i in np.flatnonzero(pos)])),
        "test_side_descriptive_only": True,
        "definition": (
            "per-window median across 250-8000 Hz bands of (max - median) over "
            "observed minutes, in dB; test column is descriptive only"
        ),
    }

    # --------------------------------------------------------------------- A, F
    grid = json.loads((_path(args.track_s) / "s0_grid.json").read_text())
    oracle = grid["substrates"]["sim_v3"]["oracle"]
    shipped = grid["rows"]["sim_v3::v3_l23"]
    A_bound = {
        "support_inferred_pooled": float(shipped["pooled_rmse"]),
        "support_inferred_positive": float(shipped["positive_rmse"]),
        "support_oracle_local_linear_positive": float(oracle["local_linear"]["rmse"]),
        "true_background_positive": float(oracle["true_bg"]["rmse"]),
        "quantisation_floor": float(oracle["quantisation_floor"]["rmse"]),
        "support_cost_factor": float(
            shipped["pooled_rmse"] / oracle["local_linear"]["rmse"]),
        "n_positives": int(oracle["n_positives"]),
    }

    F_bound = {"substrates": [], "findings": []}
    for name in ("sim_v3", "v6_scale2", "v6_scale3"):
        sub = grid["substrates"][name]
        sh = grid["rows"][f"{name}::v3_l23"]
        l123 = grid["rows"][f"{name}::v3_l123"]
        F_bound["substrates"].append({
            "name": name,
            "bg_scatter_db": float(sub["bg_scatter_db"]),
            "support_oracle_rmse": float(sub["oracle"]["local_linear"]["rmse"]),
            "true_bg_rmse": float(sub["oracle"]["true_bg"]["rmse"]),
            "shipped_pooled_rmse": float(sh["pooled_rmse"]),
            "support_cost_factor": float(
                sh["pooled_rmse"] / sub["oracle"]["local_linear"]["rmse"]),
            "all_k_star": float(sh["all_k_star"]),
            "v3_l123_pooled_rmse": float(l123["pooled_rmse"]),
        })
    s3 = F_bound["substrates"]
    F_bound["findings"] = [
        "family ranking is stable across the grid; v3_l23 stays the shipped reference",
        (f"v3_l123 overtakes the shipped lengths only on the harder substrates "
         f"({s3[1]['v3_l123_pooled_rmse']:.3f} vs {s3[1]['shipped_pooled_rmse']:.3f} "
         f"at scale2, {s3[2]['v3_l123_pooled_rmse']:.3f} vs "
         f"{s3[2]['shipped_pooled_rmse']:.3f} at scale3) but is "
         f"{100 * (s3[0]['v3_l123_pooled_rmse'] / s3[0]['shipped_pooled_rmse'] - 1):.1f}% "
         f"worse on sim_v3"),
        (f"the all-rows OLS optimum falls {s3[0]['all_k_star']:.3f} -> "
         f"{s3[1]['all_k_star']:.3f} -> {s3[2]['all_k_star']:.3f}, so k=0.35 is "
         f"calibrated for a substrate easier than the grid's top"),
        (f"the support lever persists: "
         f"{s3[0]['support_cost_factor']:.2f} / {s3[1]['support_cost_factor']:.2f} / "
         f"{s3[2]['support_cost_factor']:.2f}"),
    ]

    # ------------------------------------------------------------------------ G
    ev = json.loads((_path(args.track_s) / "s1_eval.json").read_text())
    dep = json.loads((_path(args.track_s) / "s1_deployed.json").read_text())
    subs = ("sim_v3", "v6_scale2", "v6_scale3")
    shipped_raw_worst = max(
        ev["rows"][f"{s}::k0_l23_m1"]["pooled_rmse"] for s in subs)
    raw_worst = {cfg: max(ev["rows"][f"{s}::{cfg}"]["pooled_rmse"] for s in subs)
                 for cfg in ev["configs"]}
    best_raw_cfg = min(raw_worst, key=raw_worst.get)
    best_raw_worst = raw_worst[best_raw_cfg]
    deployed_improvement = {}
    oracle_improvement = {}
    for s in subs:
        ref_dep = dep["shipped_reference"][s]["deployed"]["pooled_rmse"]
        best_dep = min(dep["rows"][cfg][s]["deployed"]["pooled_rmse"]
                       for cfg in dep["rows"])
        deployed_improvement[s] = float(1.0 - best_dep / ref_dep)
        ref_or = dep["shipped_reference"][s]["oracle"]["pooled_rmse"]
        best_or = min(dep["rows"][cfg][s]["oracle"]["pooled_rmse"]
                      for cfg in dep["rows"])
        oracle_improvement[s] = float(1.0 - best_or / ref_or)
    G_bound = {
        "deployed_sim_v3_pooled": float(
            dep["shipped_reference"]["sim_v3"]["deployed"]["pooled_rmse"]),
        "shipped_raw_worst_pooled": float(shipped_raw_worst),
        "best_raw_config": best_raw_cfg,
        "best_raw_worst_pooled": float(best_raw_worst),
        "raw_worst_improvement_pct": float(
            100.0 * (1.0 - best_raw_worst / shipped_raw_worst)),
        "deployed_improvement_pct": {
            k: float(100.0 * v) for k, v in deployed_improvement.items()},
        "deployed_hardest_improvement_pct": float(
            100.0 * deployed_improvement["v6_scale3"]),
        "oracle_ceiling_max_improvement_pct": float(
            100.0 * max(oracle_improvement.values())),
        "pos_corr_before": float(ev["rows"]["v6_scale3::k0_l23_m1"]["pos_corr"]),
        "pos_corr_after": float(
            ev["rows"][f"v6_scale3::{best_raw_cfg}"]["pos_corr"]),
        "definition": (
            "v4 (noise-aware magnitude + top-m marginalisation) versus the shipped "
            "SBD v3; raw = no deployed map, deployed = shipped k=0.35 map, oracle = "
            "per-substrate affine ceiling"
        ),
    }

    # ------------------------------------------------------------------------ H
    e3 = json.loads((_path(args.track_c) / "e3_background_bound.json").read_text())
    e5 = json.loads((_path(args.track_c) / "e5_clip_identification.json").read_text())
    true_rows = [r for r in e3["rows"] if r["estimator"] == "template:true"]
    bank_t = [r for r in e3["rows"] if r["estimator"] == "template:bank"]
    bank_f = [r for r in e3["rows"] if r["estimator"] == "fit:bank"]
    # The bound spans the seven *fitted* background models; the oracle-background
    # rows are kept separately as the reference that isolates the background.
    def fitted(rs: list[dict]) -> list[dict]:
        return [r for r in rs if r["background"] != "oracle"]

    true_f, bank_t_f, bank_f_f = fitted(true_rows), fitted(bank_t), fitted(bank_f)
    H_bound = {
        "true_shape_rmse_min": float(min(r["rmse"] for r in true_f)),
        "true_shape_rmse_max": float(max(r["rmse"] for r in true_f)),
        "bank_shape_rmse_min": float(min(r["rmse"] for r in bank_t_f + bank_f_f)),
        "bank_shape_rmse_max": float(max(r["rmse"] for r in bank_t_f + bank_f_f)),
        "bank_template_rmse_min": float(min(r["rmse"] for r in bank_t_f)),
        "bank_template_rmse_max": float(max(r["rmse"] for r in bank_t_f)),
        "bank_fit_rmse_min": float(min(r["rmse"] for r in bank_f_f)),
        "bank_fit_rmse_max": float(max(r["rmse"] for r in bank_f_f)),
        "oracle_bg_true_shape_rmse": float(
            next(r["rmse"] for r in true_rows if r["background"] == "oracle")),
        "oracle_bg_bank_fit_rmse": float(
            next(r["rmse"] for r in bank_f if r["background"] == "oracle")),
        "clip_top1_min": float(min(r["clip_top1_accuracy"] for r in e5["rows"])),
        "clip_top1_max": float(max(r["clip_top1_accuracy"] for r in e5["rows"])),
        "n_windows": int(e3["n_rows"]),
        "n_clips": int(e5["n_rows"]),
        "chance_top1": float(1.0 / e5["n_rows"]),
        "definition": (
            "oracle support, fitted background models only: true passage spectrum "
            "(template:true) versus the declared bank (template:bank / fit:bank); "
            "the oracle-background rows isolate the background; clip top-1 is the "
            "declared-bank identification rate"
        ),
    }

    out = {
        "schema": "uvn-bounds-v1",
        "descriptive_only": True,
        "provenance": {
            "script": "src/bounds_analysis.py",
            "seed": args.seed,
            "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "wall_time_sec": round(time.perf_counter() - t0, 2),
            "source_artifacts": [
                "Data/phase1/sim_v3/part_*.npz (+ .jsonl sidecars)",
                "Data/Test.csv",
                "Data/phase1/trackS/s0_grid.json",
                "Data/phase1/trackS/s1_eval.json",
                "Data/phase1/trackS/s1_deployed.json",
                "Data/phase1/trackC/e3_background_bound.json",
                "Data/phase1/trackC/e5_clip_identification.json",
            ],
            "n_sim_windows": int(len(y)),
            "n_sim_positives": int(pos.sum()),
            "n_test_rows": int(len(A_test)),
            "test_side_descriptive": ["E_prominence_match.test_db"],
            "not_used": (
                "the recorded-and-unused LB-implied k* ~ 0.22 is not read or "
                "written; no leaderboard value enters any bound"
            ),
        },
        "A_error_ladder": A_bound,
        "B_background_floor": B_bound,
        "C_dominance_refutation": C_bound,
        "D_denoising": D_bound,
        "E_prominence_match": E_bound,
        "F_difficulty_grid": F_bound,
        "G_map_absorption": G_bound,
        "H_known_shape": H_bound,
    }

    out_dir = _path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "bounds.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")

    print(f"wrote {dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest}")
    print(f"  wall time: {out['provenance']['wall_time_sec']:.1f} s")
    print(f"  A: {A_bound['support_inferred_pooled']:.4f} -> "
          f"{A_bound['support_oracle_local_linear_positive']:.4f} -> "
          f"{A_bound['true_background_positive']:.4f}")
    print(f"  B: {B_bound['prediction_error_db_mean']:.4f} dB / "
          f"{B_bound['clean_minute_scatter_db_mean']:.4f} dB")
    print(f"  C: dominance {C_bound['vessel_fraction_support_mean']:.4f}, "
          f"support-only RMSE {C_bound['support_only_rmse']:.4f}")
    print(f"  D: raw {D_bound['raw_excess']['rmse']:.4f}, soft "
          f"{D_bound['soft_threshold']['rmse']:.4f}, MMSE "
          f"{D_bound['per_band_mmse']['rmse']:.4f}")
    print(f"  G: raw {G_bound['raw_worst_improvement_pct']:.1f}%, deployed "
          f"{G_bound['deployed_hardest_improvement_pct']:.1f}%, corr "
          f"{G_bound['pos_corr_before']:.4f} -> {G_bound['pos_corr_after']:.4f}")


if __name__ == "__main__":
    main()
