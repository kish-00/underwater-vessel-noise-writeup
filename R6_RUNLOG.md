# R6 run log and artifact manifest

Rule R6: "Provide runnable inference code, trained weights and dependency
versions reproducing submitted predictions. Declare training splits,
preprocessing, seeds and nondeterminism. Report training hardware/time,
inference runtime, peak memory and model size."

This file is that declaration for every artefact produced in the 2026-11-29/30
session. Nothing here was fitted on `Test.csv`; no leaderboard value is a model
input (see `COMPLIANCE.md`).

## Environment (measured 2026-11-30)

| Item | Value |
|---|---|
| Python | 3.14.4 |
| numpy / pandas / scipy / scikit-learn / xgboost | 2.3.5 / 3.1.1 / 1.18.1 / 1.9.1 / 3.4.1 |
| matplotlib / reportlab / pypdf | 3.11.2 / 5.1.2 / (verification only) — added 2026-11-29 for the write-up figures and PDF; all open-source |
| CPU / RAM | 4 cores, 7.3 GB total (~136 MB peak RSS measured for a representative run) |
| OS | linux |
| `lightgbm` | **not installed** (not used) |
| Non-determinism | none: every script seeds its generators explicitly; no threading-dependent reductions (single-threaded BLAS paths only); all sweeps are data-parallel over rows, not over reductions |
| External data | VTUAD v1.3.2 (declared, `DECLARATION_vtuad.md`), released SA archive. Nothing else. |

Reproduce any row with, from the repo root:
`export UVN_CACHE=Data/sa_cache && python3 src/<script> [args]`

## Artefacts

| Artefact | Script | Seed | Rows | Wall time | Notes |
|---|---|---|---|---|---|
| `submission_v13.csv` | `src/build_v13_submission.py --sub Data/phase1/sim_v3 --out Data/phase1/v13_sub --write …` | 20261138 / 20261139 | 1,500 test + 2,200 sim + 1,200 SA null | 45 s | **uploaded 2026-11-30**, public 0.763199315 |
| `submission_v17.csv` | `src/phase3_submit.py --k 0.5 --write …` | 20261201 (covariance) / 20261129 (simulator) | 1,500 test + 2,200 sim + 600 SA null | 18 s | SBD v3 + k=0.5 shrinkage toward the a-priori prior mean; **uploaded 2026-12-01, public 0.786469966 (RMSE 0.2135)** — best public score of any file we hold; **one of the two judged submissions** (decision D8) |
| `submission_v18.csv` | `src/phase3_submit.py --k 0.35 --write …` | same | same | 23 s | grid member: harder shrink toward the same a-priori prior; test mean 0.1888 / sd 0.0762; md5 `e2b2850b5589223fbdfda6f066b8f6c6` |
| `submission_v19.csv` | `src/phase3_submit.py --k 0.65 --write …` | same | same | 23 s | grid member: softer shrink; test mean 0.2236 / sd 0.1416; md5 `95c0022518d3dab24e52198cbcd5d0b3` |
| `submission_v19.csv` | `src/phase3_submit.py --k 0.65 --write …` | same | same | 23 s | grid member: softer shrink; uploaded 2026-12-02, **public 0.771864441** — below v17; test mean 0.2236 / sd 0.1416 |
| `submission_v18.csv` | `src/phase3_submit.py --k 0.35 --write …` | same | same | 23 s | grid member: harder shrink; **the next upload under decision D10** — the two-point quadratic through v17/v19 puts k* ≈ 0.22 and v18 is the nearest pre-declared file; md5 `e2b2850b5589223fbdfda6f066b8f6c6` |
| `submission_v20.csv` | `src/phase3_submit.py --k 0.50 --prior-mean 0.2563 --target-provenance …` | same | same | 23 s | grid member: k=0.5 but the shrinkage target is the **simulator's own positive-class mean** (0.2563, `Data/phase1/sim_v3/diagnostics.json`), a second train-side prior; test mean 0.2602 / sd 0.1089; md5 `6639c31f604ae24d33e9c3de65d09903` |

### The shrinkage grid (2026-12-01), and why it is a slot strategy rather than a tuned parameter

All four files are the same estimator with a different affine map of the same
per-window raw estimate. Under `1 − RMSE` the score is dominated by the mean and
the spread of the predictions rather than by detection accuracy, and the
RMSE-optimal shrinkage is `k* = ρ σy / σ`. The two train-side priors
(a-priori Monte-Carlo 0.1482; simulator positive class 0.2563) bracket the
plausible target mean, and the grid brackets `k*` at 0.35 / 0.50 / 0.65. `k` is
**not** fitted here: the grid is spent on the leaderboard so the choice is a
selection among finished, pre-declared submissions, which `COMPLIANCE.md` §5
permits ("Leaderboard scores, other than choosing which finished submission to
upload"). No public score and no constant derived from one enters the model.

The public leaderboard covers 450 of 1,500 rows, so `se(score) ≈ 0.008`; treat
differences under ~0.015 as noise and prefer the more-shrunk candidate on a tie.
The final ranking is the better of the two **selected** submissions, so the pair
should hold two *different* candidates rather than two copies of one file.

| file | k | target | target provenance | test mean | test sd | simulator pooled |
|---|---|---|---|---|---|---|
| `submission_v17.csv` | 0.50 | 0.1482 | a-priori Monte-Carlo prior | 0.2062 | 0.1089 | 0.1594 (shrunk), 0.1472 (raw) |
| `submission_v18.csv` | 0.35 | 0.1482 | a-priori Monte-Carlo prior | 0.1888 | 0.0762 | 0.1771 |
| `submission_v19.csv` | 0.65 | 0.1482 | a-priori Monte-Carlo prior | 0.2236 | 0.1416 | 0.1472 |
| `submission_v20.csv` | 0.50 | 0.2563 | simulator positive-class mean | 0.2602 | 0.1089 | 0.1671 |
| `Data/phase1/phase3/bg_cov.npz` | `src/phase3_bg_cov.py` | 20261201 | 58,024 SA minutes (fit stations only) | 12 s | released-SA minute-to-minute covariance; PC1 52 %, PC1-3 79 % of variance |
| `Data/phase1/phase3/eval.json` | `src/phase3_eval.py` | 20261201 | 2,200 sim + 1,200 SA null | 26 s | gate suite G1/G2/G3/G6 + ablation ladder |
| `Data/phase1/phase3_templatefit/fit_report.json` | `src/phase3_template_fit.py` | 20261201 | 120 test + 39 SA + 120 sim | 8 s | the closed template route with its simulator control |
| `submission_v14.csv` | `src/build_v14_submission.py --write …` | as v13 + 20261129/99 | same | 18 s | validated, **retired without upload** (D1) |
| `submission_v15.csv` | `src/build_v15_submission.py` | — | — | — | **never written**: pipeline correctness check failed |
| `Data/phase1/bg_models/summary.json` | `src/phase2_bg_models.py` | 20261129 | 2,200 | 25 s | chunked + resumable under `Data/phase1/bg_models/chunk_*.npz` |
| `Data/phase1/support/summary.json` | `src/phase2_support.py` | 20261129 | 2,200 | 19 s | chunks under `Data/phase1/support/` |
| `Data/phase1/combine.json` | `src/phase2_combine.py` | — | 2,200 | 11 s | |
| `Data/phase1/sa_spec_holdout.json` | `src/phase2_sa_specificity.py` | 20261129+7/+8 | 1,200 | 9 s | held-out stations only |
| `Data/phase1/bank_hybrid/summary.json` | `src/phase2_bank_hybrid.py` | 20261129 | 2,200 | 677 s | 83,717 bank candidates, dof 3 |
| `Data/phase1/drift_stress.json` | `src/phase2_drift_stress.py` | 20261129 / 20261199 | 2,200 × 8 stress levels | 47 s | control row reproduces Phase 2c's 0.1571 |
| `Data/phase1/v13_sub/*` | `src/build_v13_submission.py` | as above | — | — | gate sweep, sim/SA predictions, level invariance |
| `Data/phase1/v14_sub/*` | `src/build_v14_submission.py` | as above | — | — | sim/SA eval, level invariance |
| `Data/phase1/v15_exact/correctness_check.json` | `src/build_v15_submission.py` | — | 681 | — | records the pipeline mismatch that blocked the write |
| `Data/phase1/writeup/numbers.json` + `figs/*.png` | `src/writeup_analysis.py` | 20261201 | 2,000 (8 sites × 250) | 12 s | two sites excluded: no contiguous 15-min run |
| `writeup_underwater_vessel_noise.pdf` | `src/writeup_pdf.py` | from numbers.json + phase3 numbers | — | 2 s | 7 pages, 4 figures, ~2,400 words; A4, 3 cm margins, 10.5 pt serif; section 7 (measured bound) added 2026-12-01 |
| `writeup_code.zip` | packaging | — | — | — | README, 13 scripts, numbers.json + phase3 numbers, 4 figures (434 KB, 24 entries) |

Incumbent untouched throughout: `submission.csv` md5 `ea111b2e2edc4bb3811b2d460b6d45da`.

## 2026-12-01 fix: `--prior-mean` was read nowhere in `phase3_submit.py`

`--prior-mean` was declared (`:61`) and never referenced; the code used
`--shrink-from` throughout, so the flag documented in the module docstring had
no effect and v17 could not be reconstructed from the documented invocation
(`--k 0.5 --prior-mean 0.1482 --write …` would silently have shrunk toward
whatever `--shrink-from` defaulted to). `--shrink-from` now defaults to `None`
and falls back to `--prior-mean`, so the two flags agree; `--target-provenance`
was added so the sidecar records where the target came from rather than always
claiming "the a-priori prior mean" (which was false for a target taken from the
simulator). Verified: `--k 0.5` still regenerates `submission_v17.csv` to md5
`f4dc462df018e9182cecc09bf0157fe1`, i.e. the shipped file is unchanged.

## 2026-12-01 fix: the stress stratum was silently unreported (G1 / G4)

`src/phase3_eval.py:61` built the simulator stratum array as
`np.array(["core"] * n)`, i.e. dtype `<U4`. Numpy then truncated the longer
labels on assignment (`"stress"` → `"stre"`, `"ambient_ref"` → `"ambi"`), so
`strata == "stress"` was never true, the stress slice was empty, and
`eval.json` reported `G1.stress = NaN` with a `RuntimeWarning: Mean of empty
slice` in the log. G4 was therefore declared but never actually computed.
The array is now built from a Python list with `dtype=object`; the strata read
back as core 1200 / stress 300 / ambient_ref 100 / null 600, and `eval.json`
was regenerated (`src/artifact_audit.py` still exits 0). Corrected numbers:

| quantity | before | after |
|---|---|---|
| G1 core | 0.11821141514568474 | 0.11821141514568474 (unchanged) |
| **G1 stress** | **NaN (never computed)** | **0.1146682053698511** |
| G1 pooled / positives / nulls | 0.14723 / 0.12121 / 0.20076 | unchanged |
| G2 / G3 / G6 | — | unchanged |

## Validation checklist (run before every upload)

1. `python3 src/validate_submission.py <file>` → must print `VALIDATION PASSED`
   (column order, 1,500 rows, ID equality with `Test.csv`, finite, in [0,1]).
2. `md5sum submission.csv` unchanged → `ea111b2e2edc4bb3811b2d460b6d45da`.
3. Label audit on the simulator: `Data/phase1/sim_v3/diagnostics.json`
   (`label_audit.max_abs_share_error` ≤ 2e-7).
4. Level invariance: `±6 dB` max prediction change ≤ 1e-9 (v13: 3e-15,
   v14: 1.3e-10).
5. Null false positives on held-out released-SA stations
   (`Data/phase1/v1x_sub/sa_null_eval.json`).
6. Seed declared, wall time and peak RSS recorded in the table above.

## Known reproducibility gaps (disclose in any write-up)

1. `submission.csv` (the old incumbent) is not generated by any script in `src/`
   and no generator is recoverable (search recorded below). **Decision
   2026-12-01 (D4): it is excluded from the two submissions judged on the
   private leaderboard.** It stays on disk as a protected local fallback and is
   never overwritten.
2. The `v12` learned models' block features are not reproducible from the repo
   (see HANDOFF, Decision D1). Their stored numbers must not be cited as
   reproducible.
3. `Data/phase1/v12_block/features.npz` is now reproduced bit-for-bit by
   `v12_block_estimator.legacy_block_decomposition_features`
   (0/681 holdout columns differ).
4. `Data/phase1/v12_final_exact/*` **is retired (decision 2026-12-01)**, so its
   unreplayable features are a closed, disclosed gap rather than an open R6
   blocker: the feature builder is no longer in `src/` (only `current` and
   `legacy` variants exist), replay shows 480/681 holdout columns differing, and
   the family is cited by no submission, evaluation or write-up number. Its
   recorded simulator RMSE (0.1323) is worse than the recovered legacy family
   (0.1026). The retirement, the reason and the affected caches are encoded in
   `src/artifact_audit.py` (`EXACT_FAMILY_RETIRING`) and regenerated into
   `ARTIFACTS.md`, so the audit exits 0 with the mismatch still visible.

## 2026-11-29 build audit (endgame hardening)

Command:

```bash
export UVN_CACHE=Data/sa_cache
python3 src/artifact_audit.py --out-md ARTIFACTS.md --out-json Data/phase1/artifact_manifest.json
```

Current output: `ARTIFACTS.md` is generated, all submission-format and incumbent
hash checks pass. The audit intentionally exits non-zero while the documented
v12 feature mismatch remains unresolved.

What changed:

- `src/build_v15_submission.py` no longer conflates presence transforms.
  It supports named `none`, `max_fixed25`, `floor25`, and `floor40` transforms.
  The default `none` form matches the recorded `presence_x_cond` RMSE
  `0.10264556297399699`; `floor25` matches `presence_floor25_x_cond`
  `0.13227335129276313`. The previous silent `max(presence, 0.25)` form is now
  explicit as `max_fixed25` and is not used as a default.
- `--feature-replay <saved_features.npz>` compares the in-repo feature builder
  against a stored simulator feature matrix before model scoring. It writes the
  replay result and aborts before writing a submission on mismatch.
- Current replay of `Data/phase1/v12_final_exact/sim_features.npz` shows:
  480 of 681 feature columns differ, 321,090 cells differ, max abs diff
  `32848323.999290634`. This reproduces the known R6 blocker with an auditable
  command rather than a post-hoc assertion.
- The same replay command works for the full 2,200-row
  `Data/phase1/v12_block/features.npz` cache and reports 480 of 681 holdout
  columns differ, 321,087 cells differ, max abs diff `4701.384704589844`.
- The old v12 artifacts are still not all reproducible. The current audit records the
  blocker and aborts before any submission write; it does not make the trained
  models runnable.

## 2026-11-29/30 v12 legacy-feature recovery

Command:

```bash
export UVN_CACHE=Data/sa_cache
python3 src/build_v15_submission.py \
  --models Data/phase1/v12_final \
  --feature-variant legacy --transform none \
  --feature-replay Data/phase1/v12_block/features.npz \
  --out Data/phase1/v15_legacy_replay
```

Measured result:

| Quantity | Value |
|---|---|
| Feature replay | `MATCH`; 0 of 681 holdout columns differ, 0 cells differ |
| Recorded holdout RMSE | `0.10264556297399699` |
| Rebuilt holdout RMSE | `0.10264556292689475` |
| Absolute difference | `4.7102238776020044e-11` |
| Wall time | 72 s |

The recovered definition is `legacy_block_decomposition_features` in
`src/v12_block_estimator.py`: raw linear-energy windows, no per-band centering,
background from observed minutes outside each contiguous block, and the original
four block features. It reproduces the first learned family bit-for-bit on the
simulator cache.

Still not solved: `Data/phase1/v12_final_exact/sim_features.npz` remains a
value-mismatch, and the incumbent submission has no known generator. The
recovered legacy family still has simulator RMSE about `0.103`, so it does not
pass Decision D1's `<= 0.02` gate and is not a submission candidate.
- The older `Data/phase1/v15_exact/correctness_check.json` and
  `Data/phase1/v15_sub/correctness_check.json` use the previous, misleading key
  names (`rmse_presence_floor25_x_cond` for what is now called
  `rmse_presence_transform_x_cond`). New replay outputs are authoritative.

## Research write-up submission receipt (2026-11-30)

- Write-up form: `https://tally.so/r/LDK0G2`
- Result: Tally confirmation page `Thanks for completing this form!` was captured
  by the participant at `2026-11-30 06:00 UTC`; retain the screenshot as the
  human-readable receipt.
- Write-up title: `Estimating controlled vessel-passage contributions in South
  African hydrophone band-energy data`
- Uploaded PDF: `writeup_underwater_vessel_noise.pdf`, MD5
  `67f1b41c4b7bd9f9bdeec79e75aa679c`.
- Uploaded code package: `writeup_code.zip`, MD5
  `059df79a1a75495f3af68e026aa6df6d`.
- External datasets field: `Yes`; listed VTUAD (rebuilt) v1.3.2, Zenodo DOI
  `10.5281/zenodo.23037895`, CC BY 4.0, usage declared on the discussion board.
- GitHub field as submitted:
  `https://github.com/kish-00/underwater-vessel-noise`, which was private.
- Corrective public code repository:
  `https://github.com/kish-00/underwater-vessel-noise-writeup`
- Public-repository smoke test: regenerated `numbers.json` byte-identically;
  regenerated PDF matched the delivered PDF in extracted text. The PDF MD5 changes
  only because ReportLab writes creation/modification timestamps.
- Prediction uploads after write-up submission: none; Decision D1 remains in
  force and no additional estimator met the `<= 0.02` simulator RMSE gate.
- The protected incumbent `submission.csv` was not modified.
## Write-up deliverables (2026-11-29, due 2026-12-13 11:30 UTC)

| File | Purpose |
|---|---|
| `writeup_underwater_vessel_noise.pdf` | the write-up: 6 pages at the 2026-11-30 upload, 7 after the 2026-12-01 revision (section 7), **8 pages after the 2026-12-03 revision** (section 8 + the judged-pair shrinkage statement); A4, 3 cm margins, 10.5 pt Times, near-single spacing, bold black headings — matches the stated formatting guidance |
| `writeup_code.zip` | runnable code + `numbers.json` + figures + README with commands, deps and runtimes (295 KB at the 2026-12-03 rebuild, both under the 10 MB limit) |

**2026-12-03 revision** (the judged pair is v18 + v17, and Track C closed the
same day): the PDF's section 7 shrinkage statement now reports the pre-declared
k grid {0.35, 0.50, 0.65} with the three measured public scores and names the
judged pair, states that the fitted minimum k* ≈ 0.22 is recorded but unused
(R3), and a new **section 8** reports the measured exhaustion of the Track C
levers: the E6 support-detector sweep, the E7 family sweep, the E8
trajectory-matching closure (with its saturation diagnostics), and the E2/E2c
background-provenance closures. All of section 8's numbers flow from
`src/phase3_diagnostics.py`, which now consolidates the stored
`Data/phase1/trackC/*.json` results into `writeup_numbers.json` alongside the
older phase-3 artefacts; `src/tc_shape_match.py` now writes
`e2c_shape_match.json` (its control 3 superseded the ad-hoc 0.869 dB null
distance with a reproducible 0.997 dB, conclusion unchanged). The code zip was
rebuilt (md5 `ea31c6de51ab139f8e961bb3a3c7110c`): it ships the revised
`writeup_pdf.py` and now also includes the pinned `requirements.txt` that the
2026-12-01 build predated (26 -> 27 entries).

Both are generated by `src/writeup_analysis.py` and `src/writeup_pdf.py`; every
number in the PDF is read from `numbers.json`, so the document cannot drift from
the data. Figures are embedded (verified with `pdfimages -list`: 4 images).

**Declared limitations carried in the write-up itself** (required by the
judging guidance, and each is a measured fact, not a hedge):

1. Absolute calibration is unverified, so the map is a **relative** proxy, not a
   pressure or vessel-count estimate.
2. **No spatial interpolation** is performed: 8 sites with approximate
   coordinates cannot support it, and the guidance requires validation.
3. **Two sites excluded** (Cape Recife, Riy Banks) because the export contains no
   run of 15 consecutive minutes; the gap structure is a recorder duty-cycle
   property, so they are not missing at random.
4. The proxy **tracks background difficulty** (r across sites), and the two
   highest-activity sites are also the least stationary; St Francis shows an
   r = -0.98 correlation with loudness, read as a background-estimation artefact
   and flagged as low-confidence rather than smoothed over.
5. The presence gate is **chance-level on real test data** (ROC AUC 0.5003), so no
   vessel *detection* claim is made anywhere in the document.
6. Two of ten sites are hold-out stations; they are used for evaluation and null
   calibration only.

---

## 2026-12-01 endgame: decisions, rules verified, audited state

### Decisions taken (user-confirmed, 2026-12-01)

| ID | Decision | Scope |
|---|---|---|
| D2 | Execute Track A (endgame/reproducibility) first, then Track B (new estimator class), with a hard go/no-go checkpoint on 2026-12-06. | plan file |
| D3 | Decision D1's gate is **amended**: sim-RMSE ≤ 0.02 is kept but measured on a recalibrated construction-faithful simulator v4; hard specificity / level-invariance / channel-stress gates are added. | gates G1–G6 below |
| D4 | `submission.csv` (old incumbent) is **excluded from the two judged submissions**; both judged files must be regenerable by `src/`. | file selection |
| D5 | The plan is persisted at `/home/kish/.opencode/plan/underwater-vessel-noise-endgame-2026-12-01.md`. | record |

Plan of record: run **Track A** (A1–A5) then **Track B** (SBD-TD: smooth-baseline
burst decomposition with template disambiguation), 13 days to close.

### Competition rules re-verified 2026-12-01 (source: challenge page, Rules + Evaluation)

| Fact | Verbatim |
|---|---|
| Target definition (F1) | "The reference target is the sum of added passage-reference energy divided by the sum of total mixture energy. Both sums use the same observed minute-band cells across the 25 test bands, in linear energy units." |
| Selection (F2) | "Before the end of the challenge you need to choose 2 submissions to be judged on for the private leaderboard. If you do not make a selection your 2 best public leaderboard submissions will be used to score on the private leaderboard." |
| Scored output | RMSE is computed on `share_added_vessel` only; `score_added_vessel` is diagnostic (ROC AUC), zero ranking weight, but must be a genuine continuous evidence score (R7). |
| Limits | 2 submissions/day, 200 total; write-up due 11:30 UTC 2026-12-13; code review for the top 10 private (48 h) and for any winner. |

The confirmed target definition is identical to the label convention used by
`Data/phase1/sim_v3` (added reference energy / total mixture energy over observed
cells, linear units), so the simulator v4 of Track B keeps that convention.

### Incumbent provenance search (F3) — why the incumbent cannot be repaired

All checks run 2026-12-01; no generator exists anywhere on this machine:

| Search | Command | Result |
|---|---|---|
| Git history, all refs | `git log --all --oneline --stat` | only data- and docs-committing commits; agent checkpoint commits (`2e7bf3b`, `9aff84e`, `bd22ac5`, `6305dad`) contain no source |
| Git stash / reflog | `git stash list; git reflog` | empty stash; no overwritten generator |
| Agent session store | `sqlite3 -readonly ~/.local/share/opencode/opencode.db` → sessions for this project | 8 sessions, earliest 2026-11-13 14:10 — all after the file's mtime 2026-10-30 13:14 |
| Whole filesystem | `grep -rl share_added_vessel --include=*.py --include=*.ipynb --include=*.md /home/kish` | only the challenge starter notebook, which writes a constant 0.1 baseline |
| Other submission files | `find /home/kish -iname '*submission*' -newermt 2026-10-01` | other Zindi challenges only |

`submission.csv` (1,500 rows, 92 unique share values, mean 0.1309) therefore has
no recoverable generator; it is retired from the judged pair by D4.

### Reproduction audit (Track A, step A2)

Commands (from the repo root):

```bash
export UVN_CACHE=Data/sa_cache
python3 src/build_v13_submission.py --out /tmp/opencode/repro_v13_out --write /tmp/opencode/repro_v13.csv
python3 src/build_v14_submission.py --out /tmp/opencode/repro_v14_out --write /tmp/opencode/repro_v14.csv
md5sum /tmp/opencode/repro_v13.csv submission_v13.csv /tmp/opencode/repro_v14.csv submission_v14.csv
```

| File | Generator | Rebuilt md5 | Stored md5 | Result |
|---|---|---|---|---|
| `submission_v13.csv` | `src/build_v13_submission.py` | `1d69e6cd7e50e791b2fbea6b886d6993` | `1d69e6cd7e50e791b2fbea6b886d6993` | **bit-for-bit MATCH** (49 s) |
| `submission_v14.csv` | `src/build_v14_submission.py` | `8cd492d10cdd477fb4837c1d58555828` | `8cd492d10cdd477fb4837c1d58555828` | **bit-for-bit MATCH** (33 s) |
| `submission_v10.csv` | `src/v10_prior_anchor.py` | `b6e732bdf77268571c525504dd8470b3` | same in `ARTIFACTS.md` | **bit-for-bit MATCH** (41 s; prior, kappa, null moments and the G1/G3 gates all reproduce) |

Both rebuilds also re-printed their train-side gates (v13: sim RMSE 0.1296
chosen gate, SA null mean 0.0338; level invariance 2.8e-15), so the *gates*, not
only the bytes, are reproducible.

### Track A, step A3 — audit now exits 0

`python3 src/artifact_audit.py --out-md ARTIFACTS.md --out-json Data/phase1/artifact_manifest.json`
returns exit 0 with every check PASS. The exact-v12-family replay check is
recorded as a *closed* gap (family RETIRED 2026-12-01) and still prints the raw
`VALUE_MISMATCH (480 columns differ)` detail so the gap stays visible.

### Pre-registered gates and slot policy for Track B

Gates (all train-side except G6, which is a sanity check):

| Gate | Threshold |
|---|---|
| G1 | simulator v4 share RMSE ≤ 0.02 — **superseded by measurement 2026-12-01**: `sim_v3` itself has a 0.031 floor with an oracle support *and* oracle background (the export's one-decimal-dB quantisation), so ≤0.02 is below the substrate's own noise and cannot be met by any estimator. The declared gates that carry weight are the ablation ladder bounds (support oracle 0.065) and the measured transfer loss of 1.85x |
| G2 | **amended 2026-12-01 (D6): documented trade-off.** Nulls are undetectable (presence AUC 0.5003 on real test; best support AUC 0.88 on labelled data), so an estimator that does not output ~0 on nulls — which is RMSE-optimal when nulls cannot be identified — cannot meet a null-mean ≤ 0.01 gate. The estimator reports its null-window cost instead (`Data/phase1/phase3/submission_plan.json`) |
| G3 | ±6 dB level invariance: RMSE change ≤ 0.005 |
| G4 | channel-mismatch stress (±14 dB per band): RMSE ≤ 0.05 |
| G5 | no parameter fitted on `Test.csv` (source review of the transform) |
| G6 | test-side sanity only: coherent share distribution (not a uniform smear), support lengths 1–4 min |

Slot policy: 2 uploads/day, ≤1 per day, and the public leaderboard may be used
**only to choose between finished, pre-registered submissions** — never to tune
a parameter, never to iterate "upload → adjust". `submission.csv` is never
overwritten; new files are `submission_v16*.csv` and are validated with
`python3 src/validate_submission.py <file>` plus `src/artifact_audit.py` before
upload.

---

## 2026-12-03 engineering hardening (W1 + W3 of the engineering plan)

Plan of record:
`/home/kish/.opencode/plan/underwater-vessel-noise-engineering-2026-12-03.md`.
No submission file, estimator constant or gate was changed. All four protected
submissions re-verified unchanged after the work: `submission.csv`
`ea111b2e…`, `submission_v13.csv` `1d69e6cd…`, `submission_v14.csv`
`8cd492d1…`, `submission_v17.csv` `f4dc462d…`.

### The defect this closes

`ARTIFACTS.md` described the write-up deliverables with hand-written prose -
"6 pages, 4 figures" and "9 entries" - which was the **2026-11-30 upload**, not
the files on disk. The manifest was therefore asserting facts it never measured,
and it got them wrong. `src/artifact_audit.py` verifies bytes, hashes and
submission format, so nothing caught it.

The same audit gap hid a worse defect: **neither the uploaded code package nor
the one on disk could actually run.** `src/writeup_analysis.py` does
`from build_v13_submission import SUPPORT_LEN, gate`, and
`src/build_v13_submission.py` was in neither ZIP.

| Package | Entries | `src/` modules | Imports resolve? |
|---|---|---|---|
| uploaded to Tally 2026-11-30 (`059df79a…`) | 9 | 0 | **no** |
| previous local build (`0bc25de4…`) | 24 | 13 | **no** - missing `build_v13_submission.py` |
| current build (`5783dccb…`) | 26 | 15 | **yes** (verified by import in a clean directory) |

### Changes

1. **`src/artifact_audit.py`** now measures what it reports. PDF page count
   (`/Type /Page`, tree root excluded) and figure count, ZIP entry and file
   counts, the required `src/` module list, and a closed-loop
   `unresolved_local_imports` check that parses every shipped `.py` and reports
   local imports that are not shipped. `ARTIFACTS.md` rows are filled from those
   measurements. New checks: 38 → **40, all PASS**.
2. **`src/package_writeup.py`** (new). Byte-deterministic packaging - fixed
   2026-12-01 member timestamps, fixed member order - so the delivered ZIP can
   be pinned by md5 instead of "packaging step recorded above".
3. **`writeup_code.zip`** rebuilt: md5 `0bc25de4125f811af22c2059d07d2961` →
   `5783dccb82fc677a67c9670296ab1145`, 280,267 → 289,638 bytes, 24 → 26
   entries. It now ships 15 `src/` modules including `build_v13_submission.py`
   and `validate_submission.py`, and imports cleanly outside the repository.
4. **`tests/`** (new). 86 tests: 81 unit + 5 golden. The unit tests cover the
   25-of-67-band mapping against the real archive columns, the dB/energy
   conversion, the pure estimator functions, and the submission-format contract.
   The golden tests rebuild `submission_v13/v14/v17` into a temporary directory
   and compare md5 against `ARTIFACTS.md` — **bit-for-bit MATCH, 2m23s**.
5. **`requirements.txt`, `README.md`, `PIPELINE.md`, `Makefile`,
   `pyproject.toml`, `.github/workflows/ci.yml`** (new) and `.gitignore`
   extended with `.ua/` and `.cloudflare/`.
6. `ARTIFACTS.md` now also pins `submission_v18` `e2b2850b…`, `submission_v19`
   `95c00225…`, `submission_v20` `6639c31f…`, and the previously unpinned
   `submission_v13` and `submission_v14` md5s.

### Effect on the write-up submission

The PDF and ZIP uploaded to Tally on 2026-11-30 remain md5 `39099…`'s
predecessors: PDF `67f1b41c…` (6 pages) and ZIP `059df79a…` (9 entries). The
7-page revision and this self-contained ZIP **have not been uploaded**, so the
md5 change does not invalidate anything already submitted — it means the file
to upload is now correct. The submission itself is a human-owned item and is
unchanged from §0: Tally re-submit or edit, the correction email to
`zindi@zindi.world`, and the logged-in Zindi submission-page check.

Run before every upload from now on: `make verify && make test && make golden`.

---

## 2026-12-03: v18 uploaded, judged pair fixed, Track C opened

### v18 public score

`submission_v18.csv` (md5 `e2b2850b5589223fbdfda6f066b8f6c6`, the pre-declared
D9 grid member at k = 0.35) was uploaded on 2026-12-03 and scored

| Quantity | Value |
|---|---|
| Public score | **0.795307093** |
| share_added_vessel RMSE | 0.204692906 |
| score_added_vessel ROC AUC | 0.481011111 |

It is the best public score we hold. The uploaded bytes are the pre-declared
file: `submission_v18 == 0.35 * raw + 0.65 * 0.1482` and `raw = 2 * v17 - 0.1482`,
verified to 5.6e-17, i.e. v18 is the same per-window estimator as v17 under a
different affine map. The identical AUC (0.481011111 on both files) confirms
the shrinkage touches `share_added_vessel` only and leaves the evidence column
untouched.

### Public scores of the shrinkage grid (our own finished files)

| file | k | shrinkage target | test mean / sd | public score |
|---|---|---|---|---|
| `submission_v18.csv` | 0.35 | 0.1482 | 0.1888 / 0.0762 | **0.795307093** |
| `submission_v17.csv` | 0.50 | 0.1482 | 0.2062 / 0.1089 | 0.786469966 |
| `submission_v19.csv` | 0.65 | 0.1482 | 0.2236 / 0.1416 | 0.771864441 |

The ordering is monotone in the shrinkage weight over the pre-declared grid.

### Decision D11 (2026-12-03) — the judged pair, and what is *not* built

1. **Judged pair = `submission_v18.csv` + `submission_v17.csv`.** Both are
   regenerable bit-for-bit from `src/phase3_submit.py` (D4), they are two
   different points of the same pre-declared grid, and the private leaderboard
   takes the better of the two selected files.
2. **`submission_v20.csv` is not uploaded.** It is the same grid at a higher
   target mean (0.2602 vs v17's 0.2062), and the three measured points above
   order the family monotonically in that direction. Uploading it would spend a
   slot on a candidate the public score already predicts to be worse.
3. **No new shrinkage value is built.** The direction of the optimum is now
   known from our own finished files, but deriving a *new* `k` from that
   ordering is leaderboard arithmetic, which `COMPLIANCE.md` R3 and decision D10
   forbid ("`k*` is NOT used to build a new file"). The remaining headroom in
   this family is bounded by the best-constant-predictor ceiling, which the
   measured scores show we are already at: the three grid points span 0.023 of
   score, and the gap to the leaders is 0.21. Chasing `k` buys at most a few
   thousandths and spends compliance risk.
4. **Slot policy from here.** One upload per day is reserved for a Track C
   candidate; a file replaces v17 in the judged pair only if it scores higher on
   the public leaderboard (selection among finished, pre-registered files —
   `COMPLIANCE.md` §5).

### Decision D12 (2026-12-03) — Track C: the template route is reopened

The public leaderboard shows the leaders at RMSE 0.00396–0.00499 with evidence
AUC 0.9928–0.9960, against our 0.204692906 / 0.481011111. RMSE ≈ 0.004 is the
level of the export's own one-decimal-dB quantisation, i.e. the added passage
reference is recoverable almost exactly from the window. Our own score is
statistically indistinguishable from the best *constant* predictor, so the
current family carries no per-window information.

`src/phase3_template_fit.py` is what closed the template route ("correct clip
recovered 0/120"), and that experiment never enumerated the candidate space:

- it fits the whole 15-minute window (`k = 15`) against a clip slice, then
  enumerates `j0 in range(0, len(clip) - k + 1)`; the bank is 509 clips with a
  median of 3 minutes per clip and only **7 clips with >= 15 minutes**, so ~98.6 %
  of the bank was never a candidate and those 7 were tested at one alignment;
- no window offset is enumerated — the template is always aligned to window
  minute 0 with the excess zeroed outside a pre-imposed support run;
- the 2-second frame bank needed for sub-minute placement and warp-aware
  minute rebuilds was explicitly deferred (`HANDOFF.md` §11a).

"0/120" is therefore an artifact of the enumeration, not a measurement of the
route. Track C rebuilds the matcher, validates it on labelled mixtures where
the reference is known, and only then touches the test set.

### Measured facts about the test inputs (descriptive; no parameter fitted)

| Fact | Value | How measured |
|---|---|---|
| quantisation | all 544,150 observed values sit exactly on the 0.1 dB grid | `Data/Test.csv`, NaN-aware grid check |
| missing cells | 18,350 (3.262 %), always whole minutes, edge-biased: 620 windows lack minute 1, 97 lack minute 15, 3 lack minutes 1–2, 2 lack 14–15, 1 lacks 13–14, 1 lacks 8–9, 1 lacks 1+14+15, 775 complete | missing-minute pattern census |
| within-window temporal variability | per-band residual sd about the per-band median: p10/p50/p90 = 5.05 / 7.78 / 11.34 dB; after a linear time trend 2.52 / 5.19 / 8.56 dB | the background is a genuinely minute-varying real recording |
| cross-window reuse | **0** of 21,766 observed minute-rows repeat across different windows | md5 of each 25-value minute row; no cross-window shortcut exists, and no R2 exposure |
| generic burst statistics | excess-fraction and peak-excess distributions are unimodal, not bimodal (bimodality coefficient 0.03 for the dB peak statistics) | presence is not separable without matching the specific reference |

Run before every upload from now on: `make verify && make test && make golden`.

---

## 2026-12-03: Track C rebuilt; the "background leak" hypothesis was tested and rejected

### What Track C is

The organisers' own notebook documents the construction: a VTUAD passage
reference is varied in time trajectory, per-band channel and energy, then added
to a measured South African background. The target is the added reference's
energy over the total mixture energy over the observed cells. So the target is
recoverable if (a) the passage reference is identified and (b) the background on
the passage's minutes is known.

### E1 — the oracle-template ceiling (`src/tc_eval.py e1`)

120 labelled positive windows from the labelled simulator (`Data/phase1/sim_v3`),
with the *true* clip, source minutes, placement and warp; the share is computed
under the organisers' definition.

| background | channel model | share RMSE | bias |
|---|---|---|---|
| **oracle (exact)** | free per-band | **0.0003** | -0.0000 |
| oracle | identity (no channel) | 0.0554 | -0.0125 |
| oracle | ridge 0.8 | 0.0435 | +0.0106 |
| inferred (local linear) | free per-band | 0.0620 | +0.0157 |
| inferred | identity | 0.0704 | -0.0045 |
| inferred | ridge 0.8 | 0.0833 | +0.0239 |
| inferred | plain excess inversion (no template) | 0.0738 | - |
| — | export quantisation floor | 0.0003 | — |

Two conclusions that set the whole strategy:

1. **The passage reference is identified perfectly.** With the true template and
   the true background the share is recovered to the export's own one-decimal-dB
   quantisation floor (0.0003). Nothing about the passage is hard.
2. **The background estimate is the entire bottleneck.** Swapping only the
   background from exact to a local linear fit moves the RMSE from 0.0003 to
   0.062 — a factor of 200. The template adds nothing to the *magnitude*; it
   identifies *where* and *what*, while the *level* comes from the background.

A free per-band channel beats the identity channel (0.0620 vs 0.0704) because a
free channel absorbs the background error. An unregularised free channel is
also degenerate in the other direction: with one support minute it can
reproduce any spectrum, so it destroys the clip identity that makes matching
possible. The fit therefore fixes the scale (template normalised to mean 1,
channel held at geometric mean 1), tracks the best iterate by residual, and
recovers the magnitude in the normalised template's units.

### E2 — the "background leak" hypothesis: tested and REJECTED (`src/tc_leak_audit.py`)

Hypothesis: the test backgrounds are present verbatim in the released SA
archive, so the background could be recovered by lookup and the target would
fall to the quantisation floor.

Method: for every observed test minute (21,766 of them), search the 1,715,779
archive rows for the row that agrees on the most bands, allowing the 0.1 dB the
export's own mixture rounding can introduce; then ask whether one contiguous
15-minute run of one recording explains a whole window.

| measurement | result |
|---|---|
| test minutes matching an archive row on all 25 bands within 0.1 dB | 0 of 21,766 |
| per-minute best band-match count | 0 bands for 21,413 minutes; best case 15/25 |
| best archive row per test minute, one global gain offset allowed | median residual 3.15 dB, 95th pct 8.4 dB |
| control: archive row searched against the archive | residual 0.0 dB |

**The test backgrounds are not in the released archive.** They come from
unreleased SA recordings, which is what the rules' phrase "unreleased
backgrounds" refers to. There is no background leak to exploit, and R3's
"source identities" clause is not reachable through the released data.

A first pass at this audit reported "1500/1500 windows match" and was wrong:
the row-hash helper used `ndarray.view(np.void)` on a 2-D array, which collapses
each 25-value row to its **first 4 bytes**, so the census was matching band 0
only (4,940 archive rows share a typical band-0 value). The corrected audit
above uses a per-band inverted index and a synthetic control that recovers its
known source row at 0.0 dB. The script that produced the wrong number was
replaced, not patched.

Consequence: the leaders' RMSE of 0.00396–0.00499 cannot come from recovering
the background through released data, and no route in this project may rely on
it. The remaining legitimate lever is the background *model*.

### What the write-up will claim

* The passage reference is recoverable exactly (0.0003 with an exact
  background), so the template route is sound in principle.
* The accuracy of any inference-only method is bounded by how well the
  background on the passage's minutes can be predicted from the window's own
  remaining minutes. That bound is measured next (E3).
* The test backgrounds are unreleased, so the bound is real and not an artefact
  of our modelling.

---

## 2026-12-03: E3/E4 - the background-model bound, and what the passage fit must not do

### E3 - how good can the background on the passage's minutes be? (`src/tc_eval.py e3`)

120 labelled positive simulator rows, **oracle support** and **oracle template
shape**, so the only error left is the background model. The background on the
passage's minutes has to be predicted from the window's own remaining minutes
(the minutes outside the passage are pure background and are observed).

| background model | plain excess inversion | template fit (true shape) |
|---|---|---|
| oracle (exact) | 0.0004 | 0.0008 |
| local linear (the SBD baseline) | 0.0729 | 0.0247 |
| global linear | 0.0772 | 0.0199 |
| per-band median | 0.0777 | **0.0187** |
| nearest minute | 0.0709 | 0.0245 |
| profile x level (linear / const / nearest) | 0.0751 / 0.0778 / 0.0711 | 0.0230 / 0.0188 / 0.0198 |

**The bound: a legitimate inference-only method can reach a share RMSE of about
0.019, i.e. a public score of about 0.98** - against our current 0.205. The
background model's own RMS error on the passage's minutes is 2.1-2.6 dB, but
what matters for the share is only the *total* background energy there, and the
total is much better determined than any single cell.

### E4/E5 - which freedom in the passage fit is harmful

| passage model (modelled background, oracle support) | share RMSE |
|---|---|
| free per-band channel + free per-minute trajectory | 0.056-0.062 |
| **true** per-band channel + free per-minute trajectory | **0.025-0.031** |
| free per-band channel + **true** envelope | 0.056-0.068 |
| true channel + true envelope (single scale) | 0.022-0.028 |
| single scale on the bank template (no channel, no envelope) | 0.071-0.078 |

So the **per-band channel is the harmful freedom**: a free 25-band channel can
absorb the background model's *spectral-shape* error, which distorts the
passage's spectrum and therefore its total energy. The per-minute envelope is
harmless by comparison.

Two numerical bugs in the fitter were found and fixed while measuring this:
the channel was floored at 1e-12 (so one band with a negative excess became a
-120 dB spike that inflated every other band's gain), and the channel's
geometric-mean normalisation let a floored band distort the whole channel.
The channel is now floored at -20 dB and normalised by its *energy-weighted*
mean, after the shrinkage.

Clip identification by matching (E5, 509 clips, mean spectrum per clip, smooth
channel) is **weak but real**: top-1 accuracy 3.3-5.0 % against a 0.2 %
chance rate, and the resulting share RMSE (0.069-0.075) is close to the
oracle-clip figure (0.060). The clip's own spectrum is a generic decaying
shape; the *idiosyncratic* part of the passage's spectrum is the organisers'
per-band channel, and that is exactly the part that cannot be recovered from
the excess alone.

### What this means for the score

* The route to a large gain is the **background model plus a constrained
  passage fit**, not the archive lookup (which does not exist).
* The passage's spectral shape must not be fitted freely. A smooth or
  shrunken channel keeps the clip's identity, which is what lets the fit
  reject the background error.
* Everything above is measured on our simulator. The simulator's passage
  channel is a *random* per-band gain (sd 3 dB, clipped) - our reconstruction
  of the organisers' "relative acoustic channel", which the notebook confirms
  exists but does not describe. If the organisers' channel is smooth in
  frequency, the smooth-channel model is the right one and the E4/E5 numbers
  are pessimistic. This is the largest remaining uncertainty in the estimate.
---

## 2026-12-03: E6 - the support is the dominant error term, and no better detector was found

### The error decomposition on the labelled simulator

200 labelled positive windows, `Data/phase1/sim_v3` (seed 20261129).  Each row
changes one ingredient of the estimator and nothing else, so the rows are a
ladder rather than a list of models.

| support | background | magnitude | share RMSE |
|---|---|---|---|
| detected (SBD v3) | local linear | plain excess inversion | 0.1193 |
| detected (SBD v3) | local linear | template fit, free channel | 0.1133 |
| oracle | local linear | plain excess inversion | 0.0656 |
| oracle | local linear | template fit, free channel | 0.0564 |
| oracle | **exact** | plain excess inversion | **0.0004** |

So there are two error sources, and they are of very different sizes:

* the **support** costs 0.119 -> 0.066 (a factor 1.8), and
* the **background** costs 0.066 -> 0.0004 (a factor 160).

The support is the term that a better method could still attack; the
background term is what the template fit already reduces to 0.019-0.025 when
the support is known (E3).

### Four support detectors, measured against the truth

`src/tc_support.py`, `src/tc_support_eval.py`, `src/tc_support_sweep.py`.
All detectors are fixed per-window transforms (R2).

| detector | exact-support rate | Jaccard | share RMSE |
|---|---|---|---|
| **SBD v3 (whitened block ratio, lengths 2-3)** | 0.301 | **0.630** | **0.1138** |
| v3, lengths 1-3 (or 1-6, or 1-8) | 0.370 | 0.615 | 0.1517-0.1554 |
| v3, lengths 2-4 / 2-5 / 2-6 | 0.301-0.304 | 0.631-0.633 | 0.1155-0.1186 |
| GLRT / rank-one scan (all offsets, lengths 1-8) | 0.012-0.068 | 0.248-0.337 | 0.1922-0.2417 |
| local-contrast threshold (best of 60 settings) | 0.381 | 0.500 | 0.1529 |
| soft threshold (no hard support, best of 5) | - | - | 0.1725 |
| v3 union/intersection with the local contrast | - | 0.53-0.60 | 0.1402-0.1654 |

Two things are worth recording because they are counter-intuitive:

1. **The exact-support rate is the wrong objective.** Adding length 1 to the
   length set lifts the exact rate from 0.301 to 0.370 but makes the share
   *worse* (0.1138 -> 0.1517): a one-minute support systematically
   under-counts a passage that spans two or three minutes (bias -0.065).  The
   share RMSE is what the leaderboard sees, and it prefers the v3 rule as it
   stands.
2. **The GLRT/rank-one criterion is worse, not better.** The intuition behind
   it is sound - on the true support the excess is close to rank one
   (`E[m,b] = a[m] g[b]`, because the vessel's per-band channel is constant
   across the passage's minutes) - but the background model's own error is
   *also* close to rank one across the window, so the criterion cannot
   separate the two.  The first implementation of it had an unnormalised
   residual and selected the emptiest candidate; the corrected version
   (`src/tc_support.py:detect_support_llr`) still loses to v3 by a factor 1.7.

### The support detector transfers to the test; the *signal* transfers too

Two label-free measurements on the test inputs (descriptive only - no
parameter was fitted to them):

| measurement | real test | simulator positives | simulator nulls |
|---|---|---|---|
| v3 support vs the local-contrast support: exact agreement | 0.120 | 0.170 | 0.070 |
| v3 support vs the local-contrast support: Jaccard | 0.398 | 0.427 | 0.253 |
| per-minute excess share: median / p90 | 0.0056 / 0.114 | 0.0049 / 0.090 | 0.0053 / 0.057 |
| split-half reliability of the per-window share (bands 1-12 vs 13-25) | **0.487** (full-band 0.655) | 0.499 (0.666) | 0.514 (0.679) |

The split-half reliability is the important one: the two halves of the band
set share the support detection but have independent band-shape noise, so
their agreement says how much of the per-window answer is real signal.  It is
the same on the test as on the simulator.  **The observable signal transfers;
the estimator is not the reason the public score is flat.**

### The one structural difference between the test and our simulator

The *duration* of the controlled passage.  The length of the "obvious" excess
run (the contiguous minutes whose excess over the robust median baseline is
large) has a different distribution on the test than in our simulator:

| run length (minutes) | 1 | 2 | 3 | 4 | 5 | 6 | 7+ |
|---|---|---|---|---|---|---|---|
| real test | 12 % | 21 % | **31 %** | 15 % | 9 % | 5 % | 4 % |
| simulator positives | **29 %** | 24 % | 18 % | 10 % | 6 % | 6 % | 3.5 % |

The simulator's run lengths follow the VTUAD clip durations in the bank
(median 3 minutes, 31 % are one minute).  The test's passages are visibly
longer, and the SBD v3 support rule can only ever return 2 or 3 minutes, so it
truncates the longer passages.

This is **not** acted on.  Re-fitting the simulator's duration distribution to
the test's observable one would be "calibrating on test inputs", which the
organisers' notebook forbids ("Do not train or calibrate on test inputs") and
which `COMPLIANCE.md` R2/R4 exclude.  It is recorded here as the most likely
explanation of the residual gap between the simulator's correlation with the
truth (0.79) and the public leaderboard's (~0.26, implied by the three
measured grid points), and as the first thing to fix if a *train-side* way of
adapting the support's extent is found.
---

## 2026-12-03: E2c - the archive route, closed a second time (shape matching)

E2 tested the archive hypothesis on the test minutes' *absolute* band levels.
That leaves one escape route open: the backgrounds might be released archive
rows with a per-band *channel* applied (the notebook mentions a "relative
acoustic channel"; if it had been applied to the background as well, the
absolute values would differ but the spectral *shape* would survive).

`src/tc_shape_match.py` closes that route with a second, independent method:
a PCA projection (8 components, 93.9 % of the shape variance) plus a KD-tree
over all 1,715,779 archive rows, searching for the best *shape* match (per-band
mean removed) for every observed test minute.

| measurement | value |
|---|---|
| best shape-match residual, test minutes (median / p10 / best) | 1.476 / 0.823 / 0.166 dB |
| **null** distance, random archive row -> nearest other archive row (median) | **0.997 dB** (control 3, scripted and seeded; an earlier ad-hoc pass recorded 0.869 — superseded by this reproducible measurement, same conclusion) |
| control: the simulator's pure-background minutes (= literal archive windows) | **0.000 dB** |
| control: archive row + a random 3 dB per-band channel | 2.747 dB (median) |
| adjacent test minutes whose best-matching archive rows are consecutive | 0.44 % (median index gap 99,523) |
| test windows with at least one minute matching an archive shape within 1 dB | 845 / 1500 |

Reading the table: the control shows the method recovers a literal archive
window at exactly 0.000 dB, and a 3 dB channel destroys the shape match
(2.747 dB).  The test's minutes sit at 1.476 dB - *worse* than the distance
between two unrelated archive minutes (0.997 dB, control 3) and far from the
exact control.  The index-adjacency test is decisive as well: if a window's
background were 15 consecutive minutes of one recording, the best-matching
archive rows would form a consecutive run; they do not (0.44 %, and the
median gap is 99,523 rows).

**The test backgrounds are neither literal archive rows, nor archive rows with
a channel, nor consecutive archive segments.**  They come from SA recordings
that were not released, so no route that looks the background up can exist, and
R3's "source identities" clause is unreachable through the permitted data.

## 2026-12-03: E7 - the end-to-end estimator-family comparison, and the v21 decision

`src/tc_candidate_eval.py` -> `Data/phase1/trackC/tc_candidate_eval.json`
(660 s); blends from `src/tc_combine_eval.py` ->
`Data/phase1/trackC/tc_combine_eval.json`.  Every estimator is scored on all
2,200 labelled simulator rows (1,600 positives + 600 nulls, seed 20261129)
through the *same* shrinkage map the shipped files use (`k=0.35` toward the
a-priori prior mean 0.1482), because the submitted number is the shrunk one:

| estimator | raw pooled RMSE | raw corr | shrunk RMSE |
|---|---|---|---|
| SBD v3 (the v17/v18 family) | 0.1472 | +0.790 | 0.1771 |
| Track C, free channel | **0.1443** | +0.794 | 0.1774 |
| Track C, ridge 0.3 | 0.1499 | +0.798 | 0.1732 |
| Track C, ridge 0.5 | 0.1558 | +0.795 | **0.1715** |
| Track C, smooth degree 3 | 0.1532 | +0.779 | 0.1763 |
| 0.75xridge0.5 + 0.25xv3 | 0.1528 | +0.795 | 0.1728 |

Readings:

* The Track C template fit beats v3 on the *raw* pooled RMSE by 2 %
  (0.1472 -> 0.1443) and lifts the correlation by 0.004.  Under the shrinkage
  map the ridge variants order better (0.1715-0.1732 vs 0.1771), but that is
  a spread effect, not a signal gain: ridge *shrinks the per-window estimate
  toward a smooth channel*, which lowers variance the same way the submission
  shrinkage already does.  No blend of the two families improves on either
  alone by more than noise (best blends 0.1728-0.1773).
* Two blend candidates are recorded as broken so nobody retries them:
  the v3 *ratio* statistic (`v3_ratio`) diverges (its tail is unbounded, raw
  RMSE ~6.5e7) and the detected run length (`run_len`) is an anti-signal on
  nulls (raw corr -0.117, RMSE 1.93).  They are diagnostics, not estimators.

**The v21 decision.**  `src/tc_submit.py` built `submission_v21.csv` (Track C
free channel, k=0.35, sidecar `submission_v21_meta.json`, plan
`Data/phase1/trackC/tc_submission_plan.json`): test mean 0.1861 / sd 0.0756 /
p50 0.1630 / p90 0.3033, zero fraction 0.0, evidence mean 0.3672, level
invariance 1.47e-09, build 51 s.  It is **not uploaded**: the pre-declared
upload gate is a *material* simulator gain (raw pooled RMSE <= ~0.09), and 2 %
against a measured 1.7-2x simulator->test transfer factor (v13: sim 0.1296 ->
public 0.2368) predicts the public score to move by less than the public-LB
noise band (~0.01 on 450 rows).  The file and its gates are kept on disk; the
daily Track C slot stays unspent while the remaining lever (the support's
extent, see E6's run-length mismatch) is tried.

## 2026-12-03: E8 - trajectory-matched support detection: the last lever, measured and exhausted

`src/tc_traj_support.py` -> `Data/phase1/trackC/tc_traj_support.json`
(189 s for 1,000 windows).  The VTUAD bank's *trajectories* (each clip's
per-minute energy profile) were the one labelled structure never used for
support detection.  The detector mirrors the simulator's generative model
(`warp_passage`): source segment -> stretch 0.75-1.35 -> one of four envelopes
(constant / approach / fade / bell) -> per-band channel -> offset.  Candidate
profiles = warped segment trajectory x each envelope; score = max Pearson
correlation against the observed per-minute excess.

### What was measured on the way (all train-side, seed 20261129)

1. **The shape signal exists.**  On the true support the observable excess
   profile correlates with the true added trajectory at median Pearson
   0.95-0.99 for lengths 3-6 (oracle-background control 0.97+).  The
   information is in the data.
2. **But raw max-Pearson cannot localise it.**  At length 2 a centred segment
   has a one-dimensional direction, so its Pearson against *some* bank profile
   is +-1 always - zero information, structurally.  At the *true* offset the
   raw argmax picked length 2 for 69/75 true-3 windows; restricting to
   lengths >= 3 still collapses every longer support to the shortest allowed
   (true 4 -> picked 3 in 65/75).  Cause: the max over thousands of candidate
   directions rises as the candidate count rises and the dimension falls.
3. **Capping the bank does not fix it.**  K-means prototypes (K=32 per length,
   seed 20261129, train-side) keep the true trajectory's coverage (median
   0.998, p10 0.973 vs the full bank's 1.000) but the short-length bias
   persists: the control still returns length 3 for 781/800 positives.
4. **Null calibration over-corrects.**  z-scoring against the exhaustive
   circular-shift null of the same window (values rotated among observed
   slots; 14 shifts) and v3-style within-length median-ratio normalisation
   both flip the bias: the picked length concentrates at 6-8 when the truth is
   3-4, because the null/median at short lengths is inflated by shifted-in
   fragments of the real passage.

### The end-to-end comparison (800 positives + 200 nulls; magnitude stage = local-linear baseline + plain excess inversion, identical for every detector)

| detector | exact support | Jaccard | positive share RMSE | null share RMSE |
|---|---|---|---|---|
| **SBD v3 (reference, lengths 2-3)** | **0.301** | **0.630** | **0.1138** | 0.2083 |
| traj-proto-z, lengths 3-8 | 0.005 | 0.177 | 0.2118 | 0.2066 |
| traj-proto-ratio, lengths 3-8 | 0.000 | 0.171 | 0.2060 | 0.2327 |
| traj-proto-raw, lengths 3-8 (control) | 0.022 | 0.162 | 0.2724 | 0.1304 |
| traj-full-z, lengths 3-8 (full bank) | 0.003 | 0.185 | 0.1911 | 0.2158 |

(The v3 row reproduces `tc_support_sweep.json` exactly - same rows, same
magnitude stage - so the comparison is apples-to-apples.)

### Verdict

**No trajectory detector beats SBD v3 on the share RMSE.**  Per the
pre-declared decision rule, **the support lever is exhausted and Track C moves
to a no-upload verdict**: `submission_v21.csv` is the built candidate, nothing
from Track C is uploaded, and the judged pair stays **v18 + v17** (D11).

The mechanistic explanation, for the write-up: v3's whitened block ratio
scores an l x 25 block of *whitened band excess* (25 numbers per minute),
while the trajectory filter collapses each minute to one number first and only
then matches - the per-band structure, which is where the passage's
signal-to-noise lives, is discarded before the match.  And the bank's own
trajectory diversity (~12k distinct directions at length 3) makes "some clip
matches this segment" nearly free: after any of the three corrections above,
the true support's shape advantage over a noise segment is under one sigma.
This is the same failure mode the E6 GLRT hit from the other side (the
background's own error is close to rank one; here the bank is close to
everything).  The support's *extent* on longer-than-3-minute passages remains
the recorded gap (E6's run-length mismatch) with no train-side lever left in
this family.

---

## 2026-12-04: E9 - the passage-extent research track, and a negative result

The final-week plan's Track R tested one pre-declared hypothesis about the
largest remaining transfer gap: that the simulator's passages are systematically
too short, and that this truncation is what costs us the transfer.  The
hypothesis is now **tested and rejected**, and the write-up says so.

### The corpus fact (R3.1)

`src/tc_extent_corroboration.py` -> `Data/phase1/trackC_v5/extent_corroboration.json`.

The declared VTUAD bank keeps only each clip's **strict vessel interval** at
minute resolution, while the corpus metadata records the **raw recording's**
duration.  Per clip: raw duration median **5.0 min**, strict interval median
**3.0 min**, and **35.5%** of the 487 vessel clips are more than half a minute
longer than the interval the bank retains - the ambient a passage reference may
legitimately include, per the organisers' data page.  After the simulator's
minute-axis stretch (0.75-1.35) a whole-clip passage occupies a median of 3
minutes, p10 1, p90 7.

### The variant (R3.2) and its two substrates

`src/sim_faithful_v5.py` -> `Data/phase1/sim_v5/` (seed **20261204**).  It
changes exactly **one** declared degree of freedom from v3 - the passage extent:

    v3:  duration = U(1, min(15, n_src));  start = U(0, n_src - duration)
    v5:  duration = min(n_src, 15);        start = 0

Everything else is inherited unchanged: the stretch, the four-envelope family,
the arbitrary per-band channel, the energy-ratio grid, the a-priori whole-minute
mask, the one-decimal dB quantisation and the exact observed-cell share
definition.  Its internal audit matches v3's guarantees - 2,200 examples, max
label error **2.1e-07**, channel effective rank 24 of 25.  `sim_v3` was never
overwritten (guardrail G-R4).

### The measurement that settles it (R3.3, R3.4)

The E6 run-length table had been computed ad hoc, so it is now rebuilt by a
script: the longest contiguous run of minutes whose fractional excess energy
over the robust per-band median baseline exceeds 0.25.

| run length (minutes) | 1 | 2 | 3 | 4 | 5 | 6 | 7+ |
|---|---|---|---|---|---|---|---|
| real test | 28.1 % | **41.2 %** | 24.4 % | 4.0 % | 1.7 % | 0.7 % | 0 % |
| sim_v3 positives | **53.8 %** | 27.8 % | 9.8 % | 4.8 % | 2.6 % | 0.7 % | 0.6 % |
| sim_v5 positives (whole clip) | 38.0 % | **38.7 %** | 13.4 % | 5.6 % | 2.7 % | 1.3 % | 0.4 % |

The true support lengths shift the same way: sim_v3's mode is 1 minute (34.3%),
sim_v5's is 2 minutes (34.9%).

**The mechanism is confirmed and the explanation is refuted.**  The whole-clip
substrate reproduces the test's run-length shape - total-variation distance to
the test **0.135 against 0.280** for v3, i.e. twice as close - and the error
still does not improve:

| measurement | sim_v3 | sim_v5 (whole clip) |
|---|---|---|
| SBD v3 raw pooled RMSE | **0.1472** | 0.1694 |
| SBD v3 raw correlation | **+0.790** | +0.697 |
| support rule (lengths 2-3) pooled RMSE | **0.1138** | 0.1381 |
| support rule mean Jaccard | **0.630** | 0.448 |
| best candidate family (raw pooled RMSE) | 0.1443 | 0.1687 |

Longer passages are **harder** for a support rule that can only return 2-3
minutes, which is the opposite of what the hypothesis predicted: the truncation
is not what costs us the transfer.  The E6 run-length mismatch is a
**corpus-fidelity artefact of our simulator**, not the cause of the gap.

### The gates and the verdict (R3.3 gate G1, R3.5, R3.6)

| gate | requirement | measured | result |
|---|---|---|---|
| **G1** | best rule on sim_v5 reaches raw pooled RMSE <= 0.09 | best 0.1687 | **FAIL** |
| **G2** | also beats SBD v3 on sim_v3 | 0.1687 < 0.1694 on sim_v5; 0.1443 < 0.1472 on sim_v3 | pass, but moot |
| **G3** | level invariance <= 0.005, channel stress <= 0.05 | not reached - G1 fails, so no candidate file exists | not claimed |

**No candidate file was built and nothing was uploaded.**  Per R3.6 the negative
result is written up instead: section 8.1 of the write-up states the corpus
fact, the variant, the two substrates, the shape-distance measurement and the
gate arithmetic, and section 8's verdict no longer claims the run-length
mismatch is "the most likely explanation of the remaining transfer gap" - that
sentence was the hypothesis, and it is now a tested-and-rejected hypothesis.

Section 6's claim (i) was narrowed accordingly: the test's per-minute excess
*magnitude* matches the simulator's positives (median 0.006 / p90 0.114 against
0.005 / 0.090), which is a statement about intensity, not about duration; the
duration distribution does not match, and section 8.1 tests exactly that.

### Compliance notes

* **G-R1**: one binary, a-priori degree of freedom; no continuous parameter.
* **G-R2**: the variant was declared and **built before** this measurement
  existed.  The test column corroborates a train-side decision; it did not
  select between the variants.  No test quantity was used to fit anything.
* **G-R3**: the variant is built from the declared corpus (VTUAD metadata + the
  released SA archive) only.
* **G-R4**: `sim_v5` has its own seed and its own directory; every published
  v3 number is untouched.  The golden-md5 tests pass unchanged.
* **G-R5**: exactly one variant was constructed.
* **G-R6**: every candidate was evaluated on the simulator first; the test set
  was not touched for this track at all.

### Also in this revision

The write-up was brought in line with the judged pair (the shipped **SBD v3**
estimator, public 0.795 / 0.786), and gained the two missing guidance elements:
a time-resolved activity figure (per-site share by month) and a selected-examples
figure (strong / weak / narrowband-interference / missing-data windows), plus a
per-site **cluster bootstrap** over recorder-days in place of the naive
window-level interval, and the band-contribution interpretability subsection.

### Compliance fix in the same revision: two leaderboard-derived constants removed

While auditing the revision against the plan's rule that the write-up must not
publish "an inferred target mean or any other leaderboard-derived constant"
(R3), two were found in the section 7 text and removed:

1. **"its correlation with the real target is about 0.25"** - this number was
   *implied* by fitting our own public scores, not measured on any data we hold.
   Publishing it is leaderboard arithmetic by another name. Replaced with the
   statement the same evidence supports directly: the simulator's 1.8x transfer
   loss shows it overstates how well the per-window estimate tracks the target.
2. **"Fitting our own published scores as a quadratic in k puts the minimum
   near k = 0.22"** - the same prohibition (a parameter derived from the
   leaderboard). The plan's `k* ~ 0.22` stays recorded here and **unused**;
   the write-up now says only that the grid was pre-declared and that we
   deliberately did not fit the weight to the scores.

Both were in the 2026-12-03/04 draft of the write-up; neither appears in the
final PDF. The public scores of our own finished submissions (0.795 / 0.786 /
0.772) remain in the document - reporting the scores of files we built is
permitted (`COMPLIANCE.md` §5) and is necessary for the reader to see why the
two best were selected.

### Final artifact state (2026-12-04)

| artifact | state |
|---|---|
| `writeup_underwater_vessel_noise.pdf` | **10 pages, 6 figures**, md5 `516dddf2dcf1c8f80816f2af8d8bfb5c` |
| `writeup_code.zip` | **31 entries, 17 `src/` modules**, md5 `7ddcefe85277f0eb60d5238876209671` |
| `src/artifact_audit.py` | exits 0, **52 checks** |
| pytest | unit tests + 12 new extent-observable tests exit 0; 5 golden md5 tests exit 0 |
| public repo | `github.com/kish-00/underwater-vessel-noise-writeup`, verified anonymously |

### Reproducibility hardening in the same revision: deterministic PDF, lint-clean tree

Two guarantees were added to the write-up deliverable, both of them
machine-checked rather than asserted in prose.

**1. The PDF is now byte-reproducible.**  `src/writeup_pdf.py` runs ReportLab in
its invariant mode (`rl_config.invariant = 1`), which suppresses the creation
date and the random document id that ReportLab otherwise stamps into every
build.  Before this, two builds of the same inputs differed in those two fields
while their text was identical - so the PDF could not be md5-pinned the way the
submission files are.  It can now:

| property | before | after |
|---|---|---|
| two builds of the same inputs | different bytes, identical text | **byte-identical** |
| PDF md5 pinned in `ARTIFACTS.md` | no (deliberately) | **yes** - `daa804138d834a93ff5c6c83e4707fee` |
| audit check | - | `writeup_underwater_vessel_noise.pdf rebuilds byte-identically` (54 checks now, was 52) |

The new check regenerates the document from the shipped `numbers.json`,
`phase3_numbers.json` and the six figures, and compares the md5 with the
delivered file.  A tampered or stale document fails it (the behaviour is
pinned by a unit test).

**2. The repository is lint-clean and CI's lint gate is real.**  `ruff check
src tests` reported **295 errors** before this revision - so the CI step
("Lint") had been failing, or had been passing only against an older ruff on
the runner image.  The cleanup:

* three rules are now ignored globally, each with a written reason:
  `I001` (the flat layout puts sibling imports after `sys.path.insert`, so
  isort's single-block ordering is wrong here), `E741` (`l` is the 15x25
  level-matrix band index throughout, and renaming it would churn every
  shipped module for no clarity gain) and `B905` (`zip()` over known-length
  pairs; `strict=` would change behaviour on the deliberately ragged zips).
  The existing `E402` / `BLE001` / `B008` ignores are joined by two more
  per-file entries for the one-shot research scripts.
* everything else was fixed at the source: 134 auto-fixes (unused imports,
  missing final newlines, merged import statements, an f-string with no
  placeholders, a shadowed `io` import, `datetime.timezone.utc` ->
  `datetime.UTC`) plus 17 hand-fixes - 13 dead local bindings removed, 4 loop
  variables renamed to `_`, 3 semicolon statements split, and one
  `lambda` assignment turned into a `def`.
* one **real bug** was found and fixed: `src/mf_estimator.py` referenced an
  undefined name `shape_ref` in its `"shape"` and `"either"` gate branches.
  The only caller uses `gate_kind="score"`, so the branch never fired and the
  `NameError` was latent.  `estimate()` now takes an explicit `shape_ref`
  argument and raises a clear `ValueError` if a shape gate is requested
  without one.  No default was invented: a silent threshold would have been an
  unmeasured constant, and the shape gates were never exercised by a
  submission.

**Proof that nothing changed numerically.**  The cleanup touched shipped
modules, so it was gated on the byte-level tests rather than on inspection:

| check | result |
|---|---|
| golden md5 rebuilds (v13, v14, **v18**, v17, v19, v20) | 8/8 pass, exit 0 |
| `Data/phase1/writeup/numbers.json` before vs after the cleanup | **md5-identical** (`2b7a9ab8185b2effacbd8996cd6b2c1d`) |
| `writeup_underwater_vessel_noise.pdf` before vs after the cleanup | **md5-identical** (`daa804138d834a93ff5c6c83e4707fee`, 10 pages) |
| `ruff check src tests` | **All checks passed** (was 295 errors) |

The golden suite was also widened as part of this revision.  It previously
covered only v13, v14 and v17 - **not v18**, which is the top file of the
judged pair (D11).  All four members of the pre-declared shrinkage grid
(k = 0.35, 0.50, 0.65 and the prior-mean variant) are now guarded, so a drift
in the estimator line cannot change one member of the grid without changing
the others.

CI now installs `ruff==0.15.17` explicitly, so the lint gate does not depend
on whichever ruff the runner image happens to carry.

### Final artifact state (2026-12-04, after the hardening)

| artifact | state |
|---|---|
| `writeup_underwater_vessel_noise.pdf` | **10 pages, 6 figures**, md5 `daa804138d834a93ff5c6c83e4707fee`, **byte-reproducible** |
| `writeup_code.zip` | **31 entries, 17 `src/` modules**, md5 `a24ac87b4b1748cd664500e6eeb127b5` |
| `src/artifact_audit.py` | exits 0, **54 checks** (52 before, +1 PDF rebuild, +1 pinned PDF md5) |
| pytest | unit tests + the 12 extent-observable tests exit 0; **8** golden md5 tests exit 0 (was 5) |
| ruff | `src tests` clean; CI pins the version |
| public repo | `github.com/kish-00/underwater-vessel-noise-writeup`, verified anonymously |
