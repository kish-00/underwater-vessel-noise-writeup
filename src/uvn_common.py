"""Shared utilities for the Underwater Vessel Noise solution."""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"
CACHE = Path(os.environ.get("UVN_CACHE", "/tmp/opencode/sa_cache"))
CACHE.mkdir(parents=True, exist_ok=True)

# The 25 common third-octave band centres shared by the challenge export.
BAND_CENTRES = np.array([
    31.6, 39.8, 50.1, 63.1, 79.4, 100.0, 125.9, 158.5, 199.5, 251.2,
    316.2, 398.1, 501.2, 631.0, 794.3, 1000.0, 1258.9, 1584.9, 1995.3,
    2511.9, 3162.3, 3981.1, 5011.9, 6309.6, 7943.3,
])
N_BANDS = 25
N_MINUTES = 15
N_FEATURES = N_MINUTES * N_BANDS


def band_columns_for(columns) -> list[str]:
    """Map the canonical 25 band centres onto the actual `TOL_<freq>` column names.

    The SA export spells some centres as `TOL_100` while others use `TOL_31.6`.
    """
    lookup = {}
    for c in columns:
        if not c.startswith("TOL_"):
            continue
        token = c[4:]
        try:
            lookup[float(token)] = c
        except ValueError:
            continue
    out = []
    for centre in BAND_CENTRES:
        if centre in lookup:
            out.append(lookup[centre])
        else:
            raise KeyError(f"band {centre} not found in columns")
    return out

ZIP_PATH = DATA / "South_African_Real_Acoustics.zip"
TEST_PATH = DATA / "Test.csv"
SAMPLE_PATH = DATA / "sample_submission.csv"


def dB_to_lin(x: np.ndarray) -> np.ndarray:
    """Band level (dB) -> linear energy, preserving NaN."""
    return np.power(10.0, x / 10.0)


def lin_to_dB(x: np.ndarray) -> np.ndarray:
    """Linear energy -> band level (dB), preserving NaN."""
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(x)


def load_test() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (df, acoustics[n,15,25] in dB, valid_mask)."""
    df = pd.read_csv(TEST_PATH, dtype={"ID": str})
    cols = [c for c in df.columns if c != "ID"]
    assert len(cols) == N_FEATURES, f"expected {N_FEATURES} feature cols, got {len(cols)}"
    A = df[cols].to_numpy(dtype=np.float64).reshape(-1, N_MINUTES, N_BANDS)
    return df, A, np.isfinite(A)


def extract_sa_parquet() -> list[Path]:
    """Unzip the SA acoustics parquet files into the cache dir (idempotent)."""
    out = CACHE / "acoustics"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as zf:
        members = [n for n in zf.namelist() if n.endswith(".parquet")]
        for m in members:
            dst = out / Path(m).name
            if not dst.exists():
                dst.write_bytes(zf.read(m))
    return sorted(out.glob("*.parquet"))


def load_sa_archive() -> pd.DataFrame:
    """Load every SA station parquet, keep the 25 common bands + provenance."""
    frames = []
    for p in extract_sa_parquet():
        d = pd.read_parquet(p)
        bcols = band_columns_for(d.columns)
        keep = ["site", "recorder", "station_token", "t", "dur"]
        keep += bcols
        keep += ["qc_duration_ge55", "qc_25band_finite", "qc_25band_spread_ge6"]
        keep = [k for k in keep if k in d.columns]
        frames.append(d[keep])
    return pd.concat(frames, ignore_index=True)


def sa_to_windows(sa: pd.DataFrame, stride: int = 1, require_full: bool = True):
    """Build contiguous 15-minute windows from the minute-level SA archive.

    Returns (windows[n,15,25] in dB, window_meta DataFrame).
    Windows are formed inside a single (site, recorder) series, ordered by `t`.
    """
    band_cols = band_columns_for(sa.columns)
    sa = sa.sort_values(["site", "recorder", "t"]).reset_index(drop=True)
    wins, meta = [], []
    for (site, rec), g in sa.groupby(["site", "recorder"], sort=False):
        g = g.reset_index(drop=True)
        arr = g[band_cols].to_numpy(dtype=np.float64)
        ts = g["t"].to_numpy()
        durs = g["dur"].to_numpy()
        n = len(g)
        for start in range(0, n - N_MINUTES + 1, stride):
            sl = slice(start, start + N_MINUTES)
            block = arr[sl]
            if require_full and not np.isfinite(block).all():
                continue
            # require contiguous minute timestamps
            tt = ts[sl]
            deltas = np.diff(tt).astype("timedelta64[s]").astype(np.int64)
            if not np.all(deltas == 60):
                continue
            wins.append(block)
            meta.append({
                "site": site, "recorder": rec, "start": ts[start],
                "mean_dur": float(np.mean(durs[sl])),
            })
    W = np.asarray(wins, dtype=np.float64) if wins else np.empty((0, N_MINUTES, N_BANDS))
    return W, pd.DataFrame(meta)


def write_submission(ids, share, score, path):
    """Write and validate a Zindi submission file."""
    share = np.asarray(share, dtype=float)
    score = np.asarray(score, dtype=float)
    assert len(ids) == len(share) == len(score)
    assert np.isfinite(share).all() and np.isfinite(score).all()
    assert ((share >= 0) & (share <= 1)).all(), "share out of [0,1]"
    assert ((score >= 0) & (score <= 1)).all(), "score out of [0,1]"
    out = pd.DataFrame({
        "ID": np.asarray(ids),
        "share_added_vessel": share,
        "score_added_vessel": score,
    })
    out.to_csv(path, index=False)
    return out
