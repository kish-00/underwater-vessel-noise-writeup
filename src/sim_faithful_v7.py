"""Simulator v7: the smooth-channel variant of simulator v3.

Sprint T (2026-12-08, declared before this substrate existed) exists to resolve
the write-up's own statement that the organisers' per-band "relative acoustic
channel" is the largest remaining uncertainty in the estimate. `sim_faithful_v3`
applies an *arbitrary* per-band channel - 25 independent log gains, clipped at
3 sigma - which is a physically implausible model of a channel that is very
plausibly smooth in frequency. Two consequences of that assumption were never
measured:

* every estimator hyper-parameter (the support length set, the guard band, the
  excess threshold, the `s_med` / `s_t` rule comparison) was selected on the
  random-channel substrate alone;
* the channel-freedom ranking was measured on one side only (on `sim_v3` a free
  per-band channel beats a smooth one 0.0602 vs 0.0698 with an oracle support).

The single degree of freedom (declared before any measurement, following the
variant discipline of `sim_faithful_v5.py` and `sim_faithful_v6.py`):

    v3:  g[b] = sigma * (z[b] - mean(z))        for 25 iid z ~ N(0, 1)
    v7:  g[b] = sigma * (p[f(b)] - mean(p)) / sd(p)

where ``p`` is a random smooth-in-log-frequency profile: a second-order
polynomial in normalised log-frequency with coefficients drawn once per window
from N(0, 1), centred so that the global gain is removed and rescaled so that its
per-window sd equals the random channel's expected per-window sd
(``sigma * sqrt(1 - 1/25)``). The clipping bound is inherited (3 sigma), so
**spectral shape is the only change** - not magnitude, not the clipping rate, not
the energy-ratio grid, not the passage, the stretch, the envelope family, the
mask, the quantisation or the share definition, all of which are inherited
unchanged from ``sim_faithful_v3``.

The channel effective rank at 99 % of energy is expected to fall from 24/25
(v3, verified) to about 3; that is the knob-verification number, measured in
this substrate's own diagnostics rather than assumed.

Usage (same CLI as v3):
    UVN_CACHE=Data/sa_cache python3 src/sim_faithful_v7.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_faithful_v3 as v3                              # noqa: E402

# Declared seed for the v7 substrate (v3 used 20261129, v5 20261204, v6 20261206).
# Declared a priori in SPRINT_T_2026-12-08.md; nothing about it is tuned to any
# measurement, and no test row and no leaderboard value enters this script.
SEED_V7 = 20261208

# Declared degree of the smooth profile. 2 (a line in log-frequency) is the
# smallest non-constant choice; it is fixed a priori, not swept here.
SMOOTH_DEGREE = 2

_orig_draw_channel = v3.draw_channel
_orig_write_diagnostics = v3.write_diagnostics


def draw_channel_smooth(rng, sigma_db: float) -> np.ndarray:
    """Smooth-in-log-frequency relative per-band gain, same per-row sd as v3.

    ``v3.draw_channel`` draws 25 independent standard normals, so its expected
    per-row deviation about its own mean is ``sigma * sqrt(1 - 1/25)``. This
    variant draws one random direction in a ``SMOOTH_DEGREE``-dimensional
    polynomial basis in normalised log-frequency, centres it to remove the
    global gain, and rescales it to that same sd, so only the band-to-band
    correlation structure changes.
    """
    z = rng.normal(0.0, 1.0, SMOOTH_DEGREE + 1)
    x = np.linspace(0.0, 1.0, v3.N_BANDS)
    basis = np.vander(x, SMOOTH_DEGREE + 1, increasing=True)
    p = basis @ z
    p = p - p.mean()
    sd = p.std(ddof=0)
    if sd <= 0.0:
        # A sampled polynomial with (almost) no variation is a flat channel,
        # i.e. no relative channel at all; that is the v3 limit, not v7.
        return np.clip(np.zeros(v3.N_BANDS), -3.0 * sigma_db, 3.0 * sigma_db)
    target_sd = sigma_db * (1.0 - 1.0 / v3.N_BANDS) ** 0.5
    g = sigma_db * (p / sd) * (target_sd / sigma_db)
    return np.clip(g, -3.0 * sigma_db, 3.0 * sigma_db)


def write_diagnostics_with_variant(out, args) -> None:
    """v3's diagnostics plus the variant record, so a directory can never
    silently mix substrates."""
    _orig_write_diagnostics(out, args)
    path = Path(out) / "diagnostics.json"
    diag = json.loads(path.read_text())
    diag["config"]["channel_correlation_structure"] = "smooth_in_log_frequency"
    diag["variant"] = {
        "name": "channel_correlation_structure",
        "parent": "sim_faithful_v3",
        "smooth_degree": int(SMOOTH_DEGREE),
        "declaration": (
            "polynomial in normalised log-frequency, centred, rescaled to the "
            "random channel's expected per-row sd"
        ),
    }
    path.write_text(json.dumps(diag, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Data/phase1/sim_v7")
    ap.add_argument("--bank", default="Data/vtuad_bank_minute.parquet")
    ap.add_argument("--n-core", type=int, default=1200)
    ap.add_argument("--n-stress", type=int, default=300)
    ap.add_argument("--n-ambient", type=int, default=100)
    ap.add_argument("--n-null", type=int, default=600)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--seed", type=int, default=SEED_V7)
    ap.add_argument("--sigma-core", type=float, default=4.0)
    ap.add_argument("--sigma-stress", type=float, default=8.0)
    ap.add_argument("--mask", default="prior", choices=["prior", "export"])
    ap.add_argument("--split", default="all", choices=["fit", "holdout", "all"])
    ap.add_argument("--no-quantize", action="store_true")
    args = ap.parse_args()

    # The one deliberate difference from v3, applied before anything runs so
    # the manifest cannot silently mix variants inside one directory.
    v3.draw_channel = draw_channel_smooth
    v3.write_diagnostics = write_diagnostics_with_variant

    out = Path(args.out)
    prov = out / "provenance.json"
    if prov.exists():
        recorded = json.loads(prov.read_text())
        if recorded.get("variant") != "channel_correlation_structure":
            raise SystemExit(
                f"{out} holds variant={recorded.get('variant')!r}, "
                "refusing to mix substrates")

    t0 = time.time()
    v3.generate(args)
    prov.write_text(json.dumps({
        "variant": "channel_correlation_structure",
        "parent": "sim_faithful_v3",
        "v3_seed": 20261129,
        "seed": int(args.seed),
        "smooth_degree": int(SMOOTH_DEGREE),
        "declared_before_measurement": True,
        "declaration_file": "SPRINT_T_2026-12-08.md",
        "note": ("the test set is not read by this substrate; any candidate "
                 "built afterwards is per-window inference only"),
    }, indent=2))
    print(f"provenance written to {prov} ({time.time() - t0:.0f}s total)",
          flush=True)


if __name__ == "__main__":
    main()
