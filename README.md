# Public write-up repository — Underwater Vessel Noise Challenge

This repository contains the reproducible code and saved outputs for the research
write-up:

**Estimating controlled vessel-passage contributions in South African hydrophone
band-energy data**

Zindi username: `Kish-00`

Deliverable PDF: [`writeup_underwater_vessel_noise.pdf`](writeup_underwater_vessel_noise.pdf)

## What is included

- `src/writeup_analysis.py` — regenerates every reported number and figure in the
  write-up.
- `src/writeup_pdf.py` — regenerates the PDF from `numbers.json` and the four
  figures.
- Selected `src/` helper modules required by the two scripts above.
- Saved write-up outputs: `Data/phase1/writeup/numbers.json` and
  `Data/phase1/writeup/figs/*.png`.
- Run log and reproducibility notes: `R6_RUNLOG.md`.

## What is intentionally not included

To avoid redistributing competition assets or large external audio, this public
repository does **not** include:

- `Data/South_African_Real_Acoustics.zip`
- `Data/Test.csv`
- `Data/sample_submission.csv`
- VTUAD audio, extracted features, or any parquet cache

Download the official competition files from the Zindi data page:

https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge/data

Place the released archive and test file in this repository's local `Data/`
directory before running the full analysis. Do not commit them.

## Reproduce the write-up analysis

From the repository root:

```bash
export UVN_CACHE=Data/sa_cache

python3 src/writeup_analysis.py \
  --seed 20261201 \
  --out Data/phase1/writeup

python3 src/writeup_pdf.py \
  --numbers Data/phase1/writeup/numbers.json \
  --figs Data/phase1/writeup/figs \
  --out writeup_underwater_vessel_noise.pdf
```

The first command requires:

- `Data/South_African_Real_Acoustics.zip`
- `Data/Test.csv`

The second command needs only the saved `numbers.json` and the four figures, so
the PDF can be regenerated without rerunning the station-level analysis.

The saved outputs in this repository are sufficient to rebuild the delivered PDF.
A smoke test from this repository regenerated `numbers.json` byte-identically.
The regenerated PDF matched the delivered PDF in extracted text, but not in MD5,
because ReportLab writes PDF creation/modification timestamps.

## Data and compliance notes

- `Test.csv` is read in one place for a descriptive comparison in Figure 4A and is
  never used for fitting, calibration, selection, or cross-window aggregation.
- The released South African archive is used for background sampling, estimator
  application, evaluation, and null calibration.
- The write-up externally declares VTUAD (rebuilt) v1.3.2, CC BY 4.0:
  https://zenodo.org/records/23037895
- The analysis seed used for the reported outputs is `20261201`.

## Dependencies

Measured environment from `R6_RUNLOG.md`:

- Python 3.14.4
- numpy 2.3.5
- pandas 3.1.1
- scipy 1.18.1
- scikit-learn 1.9.1
- xgboost 3.4.1
- matplotlib 3.11.2
- reportlab 5.1.2

Reported runtime for `src/writeup_analysis.py` is approximately 12 seconds on a
4-core machine with about 136 MB peak RSS.

## Provenance

This public repository was created after the official write-up form submission on
2026-11-30 because the form's GitHub field originally pointed to a private
repository. It contains only write-up reproducibility assets and excludes
competition data, generated predictions, external audio, and model caches.