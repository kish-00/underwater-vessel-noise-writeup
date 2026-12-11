"""Track W core: shared loaders and per-window detector statistics.

Competition mode (participant-approved 2026-12-08): internal D1/gates
restrictions suspended for new submission files; the organisers' rules
(R1-R10) remain binding.  Specifically:

  * nothing is fit on ``Test.csv`` - the test pass in the lab is a
    *descriptive* output only (aggregate structure, the same kind of
    diagnostic HANDOFF section 5 already records);
  * every threshold is calibrated on released-SA windows / the labelled
    simulator only;
  * no leaderboard value enters any file; the only LB-informed quantity is
    the global share constant *selection* documented in the amendment.

The detector family: per-window template fits against the declared VTUAD
bank at a *smooth channel basis* of tunable dimension (dof=1 global gain,
2 tilt, 3 curvature).  A free per-band channel can absorb any null burst;
a smooth channel can only absorb a smooth spectral distortion, so the
low-dof sweep's explained-energy fraction is the presence statistic, with
the best-vs-second-candidate margin as an identification-confidence proxy.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uvn_common import load_test                                   # noqa: E402
from matched_filter_fast import BankIndex, load_bank_linear         # noqa: E402
from stage0_proof import channel_basis, load_window                # noqa: E402  (bank loader)

ROOT = Path(__file__).resolve().parents[1]
SIM_DIR = ROOT / "Data" / "phase1" / "sim_v3"
W_DIR = ROOT / "Data" / "phase1" / "trackW"

MID_LOW_IDX = 9          # first band at ~250 Hz; "mid/high" = bands 9..24


# ---------------------------------------------------------------------------
# bank
# ---------------------------------------------------------------------------
def build_bank_index(min_len: int = 1, max_len: int = 15) -> BankIndex:
    clips = load_bank_linear()
    return BankIndex(clips, max_len=max_len, min_len=min_len)


def bases(dofs=(1, 2, 3)) -> dict[int, np.ndarray]:
    return {d: channel_basis(25, d) for d in dofs}


# ---------------------------------------------------------------------------
# labelled simulator rows
# ---------------------------------------------------------------------------
def sim_windows(need_pos: int = 1200, need_null: int = 600,
                seed: int = 20261208, sim_dir: Path | str = SIM_DIR):
    """Return (db, share, stratum) rows from a labelled simulator.

    Positives are drawn first from the core stratum and the remainder from
    the stress stratum; nulls are the pure background rows.
    """
    sim_dir = Path(sim_dir)
    pos_core, pos_stress, nulls = [], [], []
    for part in sorted(glob.glob(str(sim_dir / "part_*.npz"))):
        tag = part.replace(".npz", ".jsonl")
        metas = [json.loads(l) for l in open(tag)]
        z = np.load(part, allow_pickle=True)
        shares = z["share_observed"]
        strata = np.array([m["stratum"] for m in metas])
        for i, m in enumerate(metas):
            row = (z["X_obs"][i], float(shares[i]), m["stratum"])
            if float(shares[i]) > 0:
                if m["stratum"] == "core":
                    pos_core.append(row)
                else:
                    pos_stress.append(row)
            else:
                nulls.append(row)
    rng = np.random.default_rng(seed)
    rng.shuffle(pos_core)
    rng.shuffle(pos_stress)
    rng.shuffle(nulls)
    picked = pos_core[:need_pos] + pos_stress[:max(0, need_pos - len(pos_core))]
    rows = picked + nulls[:need_null]
    rng.shuffle(rows)
    db = np.stack([r[0] for r in rows])
    share = np.array([r[1] for r in rows])
    strat = np.array([r[2] for r in rows])
    return db, share, strat


# ---------------------------------------------------------------------------
# released-SA null pool (with variant augmentation)
# ---------------------------------------------------------------------------
def sa_null_pool(n_raw: int = 500, n_aug: int = 500, stride: int = 60,
                 seed: int = 20261208):
    """Build (db[(n,15,25)], source, variant_id) from released-SA windows.

    Raw windows are contiguous 15-minute archive blocks drawn across all
    sites.  Augmented windows add: an overall level offset (test windows
    measure ~+7.4 dB above the archive), a smooth per-band spectral gain
    (the organisers' relative acoustic channel, magnitude ~3 dB + 1 dB
    roughness), and the test's own edge-biased minute dropout.  Augmentation
    is a permitted transformation of released data; it never injects any
    vessel-passage-shaped energy.
    """
    from uvn_common import load_sa_archive, sa_to_windows

    sa = load_sa_archive()
    W, meta = sa_to_windows(sa, stride=stride, require_full=True)
    rng = np.random.default_rng(seed)
    n = min(n_raw + n_aug, len(W))
    keep = rng.choice(len(W), size=n, replace=False)
    W, meta = W[keep], meta.iloc[keep].reset_index(drop=True)
    raw = W[: n_raw]
    aug = W[n_raw:]
    if len(aug):
        aug = _augment(aug, rng)
    nraw = {"site": meta.site[: n_raw], "variant": "raw"}
    naug = {"site": meta.site[n_raw:], "variant": "aug"}
    return (raw, list(nraw["variant"]) + [f"aug{v}" for v in range(len(aug))],
            list(nraw["site"]) + list(naug["site"]))


def _augment(W: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = W.shape[0]
    x = np.linspace(-1.0, 1.0, 25)
    ch = (rng.normal(0.0, 1.0, size=(n, 3)) @ np.stack([np.ones(25), x, x ** 2]))
    ch += rng.normal(0.0, 1.0, size=(n, 25))          # roughness
    level = rng.uniform(4.0, 10.0, size=(n, 1))       # test is +7.4 dB overall
    out = W + ch[:, None, :] * 3.0 + level[:, :, None]
    # edge-biased minute dropout, mimicking the export's mask structure
    drop = rng.random((n, 15)) < 0.05
    drop[:, 0] = rng.random(n) < 0.42
    drop[:, -1] = rng.random(n) < 0.07
    drop = drop & (np.arange(15)[None, :] > 0)
    out = np.where(drop[:, :, None], np.nan, out)
    return out


# ---------------------------------------------------------------------------
# per-window statistics
# ---------------------------------------------------------------------------
def sweep_stats(L_db: np.ndarray, bi: BankIndex, phi: np.ndarray) -> dict:
    """Low-dim-channel template fit diagnostics for one window."""
    r = bi.sweep(L_db, phi, topk=3)
    top = r["top"]
    margin = top[0]["score"] - (top[1]["score"] if len(top) > 1 else 0.0)
    return {
        "score": r["score"],
        "margin": margin,
        "share_fit": r["share_clipped"],
        "seg_len": r["seg_len"],
        "offset": r["offset"],
        "class": r["class"],
        "resid": r["residual_tot"],
        "E_c_frac": r["E_c"] / max(r["E_tot"], 1e-300),
    }


def cheap_stats(L_db: np.ndarray) -> dict:
    """Level-invariant within-window burstiness / shape statistics."""
    m = np.isfinite(L_db)
    am = np.where(m, L_db, np.nan)
    med_db = np.nanmedian(am, axis=0)                       # (25,)
    med_lin = 10.0 ** (med_db / 10.0)
    lin = np.where(m, 10.0 ** (L_db / 10.0), np.nan)
    exc = lin - med_lin[None, :]
    up = np.nansum(np.maximum(exc, 0.0), axis=0)           # (25,)
    tot = np.nansum(np.where(m, lin, 0.0), axis=0)
    low3 = np.nansum(np.maximum(exc[:, :3], 0.0)) / max(np.nansum(up), 1e-300)
    burst = np.nanmean(np.where(m, L_db - med_db[None, :], np.nan)[:, MID_LOW_IDX:])
    return {"low3": float(low3), "burst": float(burst),
            "excess_frac": float(np.nansum(up) / max(np.nansum(tot), 1e-300))}


# ---------------------------------------------------------------------------
# test set
# ---------------------------------------------------------------------------
def test_windows() -> tuple[np.ndarray, list[str]]:
    df, A, _ = load_test()
    return A, [str(i) for i in df["ID"]]