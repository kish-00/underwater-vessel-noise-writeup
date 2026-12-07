# Underwater Vessel Noise — Zindi challenge entry

Research repository for the **Underwater Vessel Noise Challenge by the French
Embassy in South Africa** (`french-embassy-underwater-vessel-noise-challenge`,
$5,000 USD, closes **13 December 2026**, reveals 29 January 2027).

**Best public score held: 0.795307093** (`submission_v18.csv`, SBD v3 estimator
with k = 0.35 shrinkage; `submission_v17.csv` is second at 0.786469966).
Public leaders are at ≈ 0.994, so the gap to the frontier is the irreducible
part of the problem, not a tuning gap — see `RESEARCH_2026-11-29.md` §4 and
`HANDOFF.md` §11a for the measured bounds.

---

## The task

Each row of `Data/Test.csv` is one one-minute window described by
**15 minutes × 25 third-octave bands** (31.6 Hz … 7943.3 Hz) = 375 band-energy
values in dB. Predict two columns for all 1,500 rows:

| Column | Meaning | Range |
|---|---|---|
| `share_added_vessel` | fraction of the window's *total* acoustic energy contributed by a controlled vessel-passage addition | `[0, 1]` |
| `score_added_vessel` | continuous evidence score | `[0, 1]` |

The reference target is `sum(added reference energy) / sum(total mixture energy)`
over the observed band-minute cells, in linear units — both sums share the same
cell set. The metric is `1 − RMSE`. Approximately 30 % of the test rows determine
the public leaderboard during the challenge.

Inputs are inference-only: no fitting, calibration, pseudo-labelling or training
examples may be derived from `Test.csv`, and no leaderboard arithmetic may be
used to derive a parameter. The full list is `COMPLIANCE.md` (rules R1–R10).

## Data layout

| Path | Contents | Tracked? |
|---|---|---|
| `Data/Test.csv` | the 1,500 scored test windows | private only; tracked here but excluded from public sync |
| `Data/South_African_Real_Acoustics.zip` | the released unlabelled South African minute-band archive | ignored |
| `Data/sample_submission.csv` | organiser template | ignored |
| `Data/VTUAD/` | declared corpus (v1.3.2), vessel WAV + metadata | ignored |
| `Data/sa_cache/` | extracted SA parquet cache | ignored |
| `Data/phase1/` | simulator mixtures, gates, diagnostics, write-up numbers | ignored |
| `submission*.csv` | generated submissions | ignored |

Set `export UVN_CACHE=Data/sa_cache` before running anything, or the cache
falls back to a path outside the repository.

## Repository map

```
src/
  uvn_common.py            shared foundations: band table, dB<->linear,
                           SA archive loading, 15-minute windowing, cache paths
  uvn_decompose.py         robust additive-median decomposition of one window
  uvn_features.py          shared window feature matrix (simulator + test path)
  extract_vtuad*.py        VTUAD WAV -> minute band-power frames
  build_bank_*.py          the VTUAD minute template bank (Data/vtuad_bank_minute.parquet)
  stage0_*                 matched-filter go/no-go proofs and null controls
  matched_filter*          vectorised window-vs-bank matching
  sim_faithful_v3.py       physics-faithful vessel-passage simulator
  train_sim*.py            simulator + XGBoost training (retired families)
  phase2_*                 background models, support localisation, specificity
  phase3_*                 SBD v3 estimator family (current line)
  build_v13/v14/v15_*.py   inversion-family submission builders
  phase3_submit.py         builds submission_v17..v20 from the SBD v3 estimator
  validate_submission.py   submission format validator
  artifact_audit.py        generates ARTIFACTS.md and verifies every artifact
  package_writeup.py       builds writeup_code.zip (byte-deterministic)
  writeup_analysis.py      statistics behind the research write-up
  writeup_pdf.py           renders the write-up PDF with reportlab
  diag_*                   one-off research diagnostics (see PIPELINE.md)
```

`src/` is deliberately flat: every script inserts its own directory on
`sys.path` and imports siblings by module name. It is not an installable
package and there is no packaging manifest by design.

Of the 73 files in `src/`, only 21 are on the import path of a current
submission — the rest are provenance, research diagnostics, and retired
estimator families that back documented negative results. `src/LEGACY.md`
classifies every file and explains the dataflow that makes several of them look
unreachable while being load-bearing.

## Pipeline

`PIPELINE.md` records the stage order, the artifact each stage produces and the
script that produces it. The short form:

```
extract -> bank -> simulate -> estimate -> submit -> validate -> audit -> writeup
```

`make pipeline` prints the same table; `make verify` re-checks the audited
artifacts.

## Reproducing the audited submissions

```bash
export UVN_CACHE=Data/sa_cache
python3 src/build_v13_submission.py --write submission_v13.csv   # md5 1d69e6cd…
python3 src/build_v14_submission.py --write submission_v14.csv   # md5 8cd492d1…
python3 src/phase3_submit.py --k 0.50 --write submission_v17.csv # md5 f4dc462d…
python3 src/artifact_audit.py                                     # manifest + measured checks
```

All three regenerate **bit-for-bit**; `ARTIFACTS.md` is generated by
`src/artifact_audit.py` and must not be edited by hand.

## Status and decisions

`HANDOFF.md` §0 is authoritative for which submission is current and which two
are selected for the private leaderboard. Decisions are numbered D1–D15 and
`R6_RUNLOG.md` is the run log. `RESEARCH_2026-11-29.md` is the current research
write-up; `RESEARCH.md` is explicitly superseded.

## Write-up deliverables

`writeup_underwater_vessel_noise.pdf` (10 pages, 6 figures) and
`writeup_code.zip` (35 entries, 33 files, 20 `src/` modules) are the submitted
research write-up and its runnable code. The public repository referenced by the
write-up is <https://github.com/kish-00/underwater-vessel-noise-writeup>. The public repository referenced by the write-up
is <https://github.com/kish-00/underwater-vessel-noise-writeup>.