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
| `submission_v17.csv` | `src/phase3_submit.py --k 0.5 --write …` | 20261201 (covariance) / 20261129 (simulator) | 1,500 test + 2,200 sim + 600 SA null | 18 s | SBD v3 + k=0.5 shrinkage toward the a-priori prior mean; **judged-pair candidate** |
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
| `writeup_underwater_vessel_noise.pdf` | the write-up: 6 pages, A4, 3 cm margins, 10.5 pt Times, near-single spacing, bold black headings — matches the stated formatting guidance |
| `writeup_code.zip` | runnable code + `numbers.json` + figures + README with commands, deps and runtimes (258 KB, both under the 10 MB limit) |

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
