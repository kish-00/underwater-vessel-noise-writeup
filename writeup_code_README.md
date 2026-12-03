# Runnable code for the research write-up

Reproduces every number and figure in `writeup_underwater_vessel_noise.pdf`.

## Verifying the delivered files without running the analysis

The two deliverables are byte-reproducible, so a reviewer can check them
immediately, from this repository alone:

```
python3 src/artifact_audit.py --out-md /tmp/ARTIFACTS.md   # 54 checks
```

It verifies that the PDF and the ZIP match the hashes in `artifact_pins.json`,
that the PDF has 10 pages and 6 figures, that the ZIP carries all 17 helper
modules and all six figures with no unresolved imports, and that the PDF
**rebuilds byte-identically** from the shipped numbers and figures:

```
python3 src/writeup_pdf.py --numbers numbers.json --phase3-num phase3_numbers.json \
    --figs figs --out rebuilt.pdf     # identical bytes to the delivered PDF
```

The pins live in `artifact_pins.json` rather than inside `src/artifact_audit.py`
because that script is itself shipped inside the ZIP: a pin written into a file
that is inside the package it pins is circular and would always be one rebuild
stale.

The ZIP can be rebuilt too, if `src/package_writeup.py` is present in the
checkout:

```
python3 src/package_writeup.py --out rebuilt.zip   # identical bytes to the delivered ZIP
```

## Commands (from the repository root)

```
export UVN_CACHE=Data/sa_cache          # released-SA parquet cache
python3 src/writeup_analysis.py --out Data/phase1/writeup
python3 src/phase3_diagnostics.py --out Data/phase1/phase3/writeup_numbers.json
python3 src/tc_extent_corroboration.py --sim-v3 Data/phase1/sim_v3 \
    --sim-v5 Data/phase1/sim_v5 --out Data/phase1/trackC_v5
python3 src/writeup_pdf.py --out writeup_underwater_vessel_noise.pdf
```

`writeup_pdf.py` reads only `numbers.json`, `phase3_numbers.json` and the six
PNGs, so the PDF can be regenerated without re-running the analysis:
`python3 src/writeup_pdf.py --numbers numbers.json --phase3-num phase3_numbers.json --figs figs --out out.pdf`.

It runs ReportLab in its invariant mode, so two builds of the same inputs are
byte-identical rather than merely text-identical.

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
  (seed 20261204), built by `src/sim_faithful_v5.py`. It changes exactly one declared
  degree of freedom from v3 — the passage spans the whole clip rather than a random
  sub-segment — and lives in its own directory, so every published v3 number is untouched.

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
