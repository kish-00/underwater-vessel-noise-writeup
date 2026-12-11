"""Build `writeup_code.zip`, the runnable code deliverable for the research write-up.

Why this script exists
----------------------
The zip used to be produced by an ad-hoc `zip -r` invocation that was only
described in prose (`R6_RUNLOG.md`: "packaging step recorded here"), which made
the delivered artifact neither reproducible nor verifiable. Two concrete defects
followed from that:

1. The 2026-11-30 Tally upload shipped **9 entries and no `src/` helper
   modules**, so `writeup_analysis.py` could not be imported by a reviewer.
2. The current 24-entry package *also* omits `src/build_v13_submission.py`,
   which `src/writeup_analysis.py` imports (`from build_v13_submission import
   SUPPORT_LEN, gate`), so it is still not runnable.

This script enumerates the payload from a single ordered list, so the required
module set lives in one place and `src/artifact_audit.py` verifies the same
list. It is byte-deterministic in the declared Linux/Python/zlib environment:
every entry gets a fixed timestamp and the members are added in a fixed order.
ZIP member metadata and deflate output are platform-sensitive, so this
guarantee is not extended to an unspecified operating system or zlib version.

Usage:
    python3 src/package_writeup.py [--out writeup_code.zip] [--verify]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1]

# Fixed archive timestamp so the build is byte-reproducible.
EPOCH = (2026, 12, 1, 0, 0, 0)

# The `src/` modules `src/writeup_analysis.py` and `src/writeup_pdf.py` need in
# order to run. `build_v13_submission.py` is kept first of the two imported by
# `writeup_analysis` because it was the missing one historically.
# The `src/` modules the delivered package ships. `ARTIFACTS.md` verifies the
# same list through `src/artifact_audit.py`, and the audit additionally requires
# that every local import made by any shipped module is itself shipped, so the
# closure is complete. The first five plus the write-up entry points are the
# transitive import closure of `writeup_analysis.py` / `writeup_pdf.py`; the
# `phase3_*` family is the SBD v3 research estimator described in sections 2
# and 7-8 of the write-up; `phase3_submit.py` is retained as its builder. The
# final judged pair (v30 magnitude ridge, v33 calibrated engine) and the
# compliant blend tickets are built by `trackW_magnitude.py`, `build_v33.py` and
# `build_blend.py`, whose transitive local imports are all shipped below.
# `phase3_sbd4.py` and `bounds_analysis.py` regenerate section 7's bounds A-H
# (`bounds.json`).
SRC_MODULES = [
    "uvn_common.py",
    "sim_faithful_v3.py",
    "sim_faithful_v5.py",
    "phase2_support.py",
    "phase2_bg_models.py",
    "phase2_combine.py",
    "phase3_eval.py",
    "phase3_bg_cov.py",
    "phase3_baseline.py",
    "phase3_diagnostics.py",
    "phase3_submit.py",
    "phase3_sbd4.py",
    "bounds_analysis.py",
    "v13_inversion.py",
    "validate_submission.py",
    "build_v13_submission.py",
    "writeup_analysis.py",
    "writeup_pdf.py",
    "artifact_audit.py",
    "tc_extent_corroboration.py",
    # The Track C engine behind sections 7 and 8's measurements (E1/E3/E4/E5,
    # E6's detector comparisons, E7's candidate and blend tables, E8's
    # trajectory detectors, E2/E2c's archive audits). Their transitive local
    # imports are all shipped, so the package's import closure stays complete.
    "tc_background.py",
    "tc_estimator.py",
    "tc_matcher.py",
    "tc_support.py",
    "tc_support_sweep.py",
    "tc_support_eval.py",
    "tc_candidate_eval.py",
    "tc_combine_eval.py",
    "tc_traj_support.py",
    "tc_eval.py",
    "tc_leak_audit.py",
    "tc_shape_match.py",
    # The final judged-pair builders (v30 magnitude ridge, v33 calibrated engine)
    # and the compliant blend tickets. Their transitive local imports are all
    # shipped, so a reviewer can regenerate the judged pair from inside the ZIP.
    "trackW_core.py",
    "trackW_features.py",
    "trackW_calib.py",
    "trackW_magnitude.py",
    "matched_filter_fast.py",
    "stage0_proof.py",
    "build_v33.py",
    "build_blend.py",
]

FIGS = [
    "fig6_transfer.png",
    "fig2_map.png",
    "fig1_baseline.png",
    "fig4_variability.png",
    "fig3_monthly.png",
    "fig5_examples.png",
]

TOP_LEVEL = [
    "writeup_analysis.py",
    "writeup_pdf.py",
]


def payload() -> list[tuple[str, Path]]:
    """Ordered (archive_name, source_path) pairs making up the deliverable."""
    out: list[tuple[str, Path]] = [
        ("README.md", ROOT / "writeup_code_README.md"),
        ("numbers.json", ROOT / "Data/phase1/writeup/numbers.json"),
        ("figs/", None),
    ]
    out += [(f"figs/{name}", ROOT / "Data/phase1/writeup/figs" / name) for name in FIGS]
    out += [(name, ROOT / "src" / name) for name in TOP_LEVEL]
    out += [("phase3_numbers.json", ROOT / "Data/phase1/phase3/writeup_numbers.json")]
    out += [("bounds.json", ROOT / "Data/phase1/writeup/bounds.json")]
    out += [("src/", None)]
    out += [("src/" + name, ROOT / "src" / name) for name in SRC_MODULES]
    requirements = ROOT / "requirements.txt"
    if requirements.exists():
        out.append(("requirements.txt", requirements))
    return out


def build(out_path: Path) -> tuple[int, list[str]]:
    entries = payload()
    missing = [str(src) for name, src in entries if src is not None and not src.exists()]
    if missing:
        raise SystemExit(
            "missing payload files:\n  " + "\n  ".join(missing)
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, src in entries:
            if src is None:
                # Directory entries carry mode 0755: a directory stored without
                # the search bit is extracted as drw------- by `unzip`, and the
                # reviewer then cannot traverse into src/ to run the package
                # audit (`python3 -m zipfile -e` ignores POSIX modes, so the
                # CI smoke test cannot see this).
                info = zipfile.ZipInfo(name, date_time=EPOCH)
                info.external_attr = (0o755 << 16) | 0x10
                info.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(info, b"")
                continue
            info = zipfile.ZipInfo(name, date_time=EPOCH)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, src.read_bytes())
    with zipfile.ZipFile(out_path) as zf:
        names = sorted(i.filename for i in zf.infolist())
    return len(names), names


def digest(path: Path) -> str:
    h = hashlib.md5()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="writeup_code.zip")
    ap.add_argument("--verify", action="store_true",
                    help="print the payload and hashes without writing")
    args = ap.parse_args()

    out = (Path.cwd() / args.out) if not Path(args.out).is_absolute() else Path(args.out)

    if args.verify:
        entries = payload()
        print("payload:")
        for name, src in entries:
            state = "dir" if src is None else ("OK" if src.exists() else "MISSING")
            print(f"  {state:>7}  {name}" + ("" if src is None else f"  <- {src.name}"))
        return

    n, names = build(out)
    print(f"wrote {out.resolve().relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")
    print(f"  entries: {n}")
    print(f"  bytes:   {out.stat().st_size:,}")
    print(f"  md5:     {digest(out)}")
    for name in names:
        print(f"    {name}")


if __name__ == "__main__":
    main()
