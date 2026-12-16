# Runnable code for the research write-up

Reproduces every number and figure in `writeup_underwater_vessel_noise.pdf`.

## Verifying the delivered files without running the analysis

The two deliverables are byte-reproducible in the declared environment, so a
reviewer can check them from this repository alone:

```
python3 src/artifact_audit.py --scope public --out-md /tmp/ARTIFACTS.md
```

The pins live in `artifact_pins.json`, which is outside the ZIP. The audit verifies
that the public PDF and ZIP match those pins, that the public ZIP payload is
complete, that the PDF rebuilds byte-identically from the shipped inputs, and that
the ZIP rebuilds byte-identically from this checkout.

In this repository, the PDF inputs live under `Data/phase1/`:

```
python3 src/writeup_pdf.py \
    --numbers Data/phase1/writeup/numbers.json \
    --phase3-num Data/phase1/phase3/writeup_numbers.json \
    --bounds Data/phase1/writeup/bounds.json \
    --figs Data/phase1/writeup/figs \
    --out rebuilt.pdf                            # identical bytes to the delivered PDF
```

After extracting `writeup_code.zip`, the equivalent command uses the package's
top-level inputs:

```
python3 src/writeup_pdf.py --numbers numbers.json --phase3-num phase3_numbers.json \
    --bounds bounds.json --figs figs --out rebuilt.pdf
```

`writeup_pdf.py` reads the three number JSON files and the six PNGs. In the
delivered ZIP the bounds input is stored as top-level `bounds.json`. It runs
ReportLab in its invariant mode, so two runs over the same inputs are
byte-identical rather than merely text-identical.

The ZIP can be rebuilt too, if `src/package_writeup.py` is present in the
checkout:

```
python3 src/package_writeup.py --out rebuilt.zip   # identical bytes to the delivered ZIP
```

## Regenerating the judged submissions

Section 9 of the write-up states that the two judged files are rebuilt bit-for-bit
by `src/phase3_submit.py`, which is shipped here:

```
python3 src/phase3_submit.py --k 0.35 --write submission_v18.csv
python3 src/phase3_submit.py --k 0.50 --write submission_v17.csv
```

(~50 s each, 4 cores; the estimator is a fixed per-window transform, so inference
is one pass over the 1,500 test windows and consumes no RNG. `--k` selects the
declared shrinkage weight, nothing else.)

That command is **not** self-contained. It additionally requires three inputs
that this package cannot redistribute, all declared in the write-up:

- `Data/phase1/phase3/bg_cov.npz` - the background covariance, regenerable with
  `python3 src/phase3_bg_cov.py` from the released-SA archive below;
- `Test.csv` from the challenge data tab (read once, descriptively; no test value
  is fitted, calibrated or aggregated anywhere);
- `Data/South_African_Real_Acoustics.zip`, the released SA archive, which
  `src/uvn_common.py` extracts into the cache directory named by `UVN_CACHE`.

Everything else the command needs - `src/phase3_baseline.py`, `src/phase3_eval.py`,
`src/sim_faithful_v3.py`, `src/uvn_common.py` and their own imports - is in this
ZIP. The expected sha256 hashes are pinned in `artifact_pins.json`, which is
outside the ZIP. The exact bytes delivered to the judges are also preserved as
the `writeup-final` release.

## Commands (from the repository root)

```
export UVN_CACHE=Data/sa_cache          # released-SA parquet cache
python3 src/writeup_analysis.py --out Data/phase1/writeup
python3 src/phase3_diagnostics.py --out Data/phase1/phase3/writeup_numbers.json
python3 src/bounds_analysis.py --out Data/phase1/writeup
python3 src/writeup_pdf.py --out writeup_underwater_vessel_noise.pdf
```

`src/phase3_diagnostics.py` is **not** self-contained either: besides the released-SA
cache it reads the labelled simulator cache (`Data/phase1/sim_v3`) and the stored Track C
measurement artefacts (`Data/phase1/trackC/*.json`, `Data/phase1/phase3/eval.json`), none
of which this package can redistribute. The consolidated
`phase3_numbers.json` it produces **is** shipped, so the numbers Section 8 reports are in
the ZIP even though their regeneration needs those inputs. The same applies to the Track C
scripts themselves - `src/tc_eval.py` (E1/E3/E4/E5), `src/tc_support.py`,
`src/tc_support_sweep.py`, `src/tc_support_eval.py` (E6), `src/tc_candidate_eval.py`,
`src/tc_combine_eval.py`, `src/tc_estimator.py`, `src/tc_matcher.py` (E7),
`src/tc_traj_support.py` (E8) and `src/tc_leak_audit.py`, `src/tc_shape_match.py`
(E2/E2c) are shipped, and need the simulator, the minute template bank, the released
archive or the stored artefacts as inputs.

Byte identity is guaranteed only for the declared environment. ZIP member
metadata and compressed bytes are platform-sensitive even though the payload is
fixed.

## Inputs

- `Data/South_African_Real_Acoustics.zip` (released SA archive; extracted automatically into the cache directory).
- `src/` helpers from the same repository. The estimator, its constants and the gates are defined in
  `src/phase3_baseline.py`, `src/phase3_eval.py`, `src/phase3_bg_cov.py` and `src/v13_inversion.py`,
  and were selected on train-side data only.
- `Test.csv` is read in one place for a descriptive comparison (Figure 6A) and is never used for
  fitting, calibration or aggregation.
- Section 7's ablation ladder comes from `Data/phase1/sim_v3`, the construction-faithful simulator
  (2,200 labelled windows, seed 20261129) built by `src/sim_faithful_v3.py`.
- Section 8.1's passage-extent comparison uses a second substrate, `Data/phase1/sim_v5`
  (seed 20261204), built by `src/sim_faithful_v5.py`, in which the passage spans the
  whole clip rather than a random sub-segment. It is an independently seeded simulator,
  not a paired common-random comparison, and lives in its own directory, so every
  published v3 number is untouched.

## Declared external data

VTUAD v1.3.2, CC BY 4.0, Zenodo DOI 10.5281/zenodo.23037895 (declared on the discussion board).
No other external data.

## Dependencies (measured)

Python 3.14.4; numpy 2.3.5; pandas 3.1.1; scipy 1.18.1; scikit-learn 1.9.1; xgboost 3.4.1;
matplotlib 3.11.2; reportlab 5.1.2.

## Runtime and resources

`src/writeup_analysis.py`: ~30 s, 4 cores, 136 MB peak resident set, seed 20261201.
`src/phase3_diagnostics.py`: ~12 s (reads the simulator cache in `Data/phase1/sim_v3`).
`src/tc_extent_corroboration.py`: ~20 s (reads the test inputs descriptively and both
simulator caches; no parameter is fitted on the test).
`src/writeup_pdf.py`: ~2 s.
