"""Simulator v5: the whole-clip passage-extent variant of simulator v3.

This variant exists to test one pre-declared hypothesis about the largest
remaining transfer gap (R6_RUNLOG E6): the simulator's added passage may be
*shorter* than the organisers' because simulator v3 draws a random sub-segment
of each VTUAD strict-interval clip, while the organisers' construction notes
describe adding an adapted *vessel-passage component* - a clip - with its
"time trajectory, relative acoustic channel and energy" varied. The clip
extent itself is not listed among the varied quantities, so the a-priori
faithful reading is that the whole clip is added.

The single degree of freedom (declared before any measurement, per the
final-week plan's guardrail G-R1/G-R2):

    v3:  duration = U(1, min(15, n_src));  start = U(0, n_src - duration)
    v5:  duration = min(n_src, 15);        start = 0

Everything else - the time stretch 0.75-1.35, the four-envelope family, the
arbitrary per-band channel, the energy-ratio grid, the a-priori whole-minute
mask, the one-decimal dB quantisation and the exact observed-cell share
definition - is inherited unchanged from ``sim_faithful_v3``. The corpus fact
motivating the variant (measured, train-side): VTUAD clips run median 5.0 min
(``duration_sec``), while the minute bank kept the strict vessel interval,
median 3.0 minute-rows per clip; 35 % of clips are more than half a minute
longer than their strict interval.

No test row and no leaderboard value enters this script. The test-side
run-length histogram is quoted only *after* the variant is fixed, as
corroboration, and never as a selection criterion.

Usage (same CLI as v3; defaults changed to the v5 seed and directory):
    UVN_CACHE=Data/sa_cache python3 src/sim_faithful_v5.py \
        --out Data/phase1/sim_v5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_faithful_v3 as v3                              # noqa: E402
from uvn_common import N_BANDS, N_MINUTES                 # noqa: E402

# Declared seed for the v5 substrate (v3 used 20261129). Declared a priori;
# nothing about it is tuned to any measurement.
SEED_V5 = 20261204


def warp_passage_wholeclip(template: np.ndarray, rng, sigma_db: float):
    """v3's warp_passage with the passage extent fixed to the whole clip.

    The only difference from ``sim_faithful_v3.warp_passage`` is the first two
    lines: the passage spans the entire clip segment instead of a uniformly
    drawn sub-segment. The info dict keeps the same keys (``source_start`` is
    always 0 and ``source_duration_min`` is the clip's full strict-interval
    minute count), so every manifest row records which variant produced it.
    """
    n_src = template.shape[0]
    duration = int(min(n_src, N_MINUTES))
    start = 0
    seg = template[start:start + duration]              # linear energy

    stretch = float(rng.uniform(v3.STRETCH_LO, v3.STRETCH_HI))
    new_duration = int(np.clip(round(duration / stretch), 1, N_MINUTES))
    stretch_eff = duration / new_duration

    src_x = np.arange(duration, dtype=np.float64)
    dst_x = np.linspace(0.0, duration - 1.0, new_duration)
    warped = np.empty((new_duration, N_BANDS), dtype=np.float64)
    for b in range(N_BANDS):
        warped[:, b] = np.interp(dst_x, src_x, seg[:, b])

    env_name, env = v3.draw_envelope(rng, new_duration)
    channel_db = v3.draw_channel(rng, sigma_db)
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
        "extent_variant": "whole_clip",
    }
    return V0, support, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Data/phase1/sim_v5")
    ap.add_argument("--bank", default="Data/vtuad_bank_minute.parquet")
    ap.add_argument("--n-core", type=int, default=1200)
    ap.add_argument("--n-stress", type=int, default=300)
    ap.add_argument("--n-ambient", type=int, default=100)
    ap.add_argument("--n-null", type=int, default=600)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--seed", type=int, default=SEED_V5)
    ap.add_argument("--sigma-core", type=float, default=4.0)
    ap.add_argument("--sigma-stress", type=float, default=8.0)
    ap.add_argument("--mask", default="prior", choices=["prior", "export"])
    ap.add_argument("--split", default="all", choices=["fit", "holdout", "all"])
    ap.add_argument("--no-quantize", action="store_true")
    args = ap.parse_args()

    # The one deliberate difference from v3, applied before anything runs so
    # the manifest cannot silently mix variants inside one directory.
    v3.warp_passage = warp_passage_wholeclip
    print(f"sim_v5: passage extent = whole clip (seed {args.seed}); "
          f"every other parameter inherited from sim_faithful_v3", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "VARIANT.txt").write_text(
        "sim_faithful_v5: whole-clip passage extent (duration=min(n_src,15), "
        "start=0); all other parameters identical to sim_faithful_v3 "
        f"(seed {args.seed}). Declared a priori; see the module docstring.\n")
    v3.generate(args)
    v3.write_diagnostics(out, args)


if __name__ == "__main__":
    main()
