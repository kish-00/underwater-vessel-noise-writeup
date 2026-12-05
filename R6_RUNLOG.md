# Public write-up run log — Underwater Vessel Noise

**Public repository:** <https://github.com/kish-00/underwater-vessel-noise-writeup>

This is the public, sanitized run log for the research write-up. It omits
submission-selection operational details, historical infrastructure paths, and
any leaderboard-derived modelling claim. Scientific claims here are limited to
what the shipped code and measured artifacts support.

## Project summary

- Challenge: Underwater Vessel Noise by the French Embassy in South Africa.
- Participant: Kish-00.
- Metric: `1 - RMSE` on `share_added_vessel`; `score_added_vessel` is reported as
  a continuous evidence score.
- Data used: the released South African band-energy archive, the declared VTUAD
  v1.3.2 corpus, and the challenge test inputs descriptively.
- No test row is used for fitting, calibration, pseudo-labelling, or training
  examples.

## Current scientific state

- Shipped estimator family: smooth-baseline burst decomposition (SBD v3) with
  local-linear baseline and support selection by whitened block ratio.
- Submitted judged candidates: shrinkage-grid members of the same estimator.
- Best public score reached by the k = 0.35 file: `0.795307093`.
- Second judged default: the k = 0.50 file: `0.786469966`.
- A separately pre-declared optional k = 0.235 file may replace the second slot
  only under the finished-file selection rule. The public manifest records the
  final selected pair.

## Measured limitations recorded in the write-up

- The simulator's inversion-family metric is reported as `0.1296` pooled and
  `0.1282` on simulator positives, not a single ambiguous pooled/positive number.
- Section 7 bounds use the full labelled simulator (2,200 windows; 1,600
  positives). Section 8's E6 detector comparison uses a separate 200-row subset.
- No observed test minute is a literal full-band match to the released archive.
  The shape search after per-row mean removal is not channel-invariant, so
  channelled archive provenance is not excluded.
- Passage extent is an independently seeded sensitivity check under a rebuilt
  window-normalized observable, not a rejected causal explanation. The related
  upload gate failed and no candidate was uploaded.

## Reproducibility

- `src/writeup_pdf.py` reads `numbers.json`, `phase3_numbers.json`,
  `bounds.json`, and the six figure PNGs.
- `src/package_writeup.py` produces the ZIP with fixed member metadata.
- `src/artifact_audit.py --scope public` verifies the public deliverable pins,
  package payload, and byte-identical PDF/ZIP rebuilds.
- Byte identity is guaranteed for the declared Linux, Python, and zlib
  environment.

## Artifact pins

The current published hashes are recorded in `artifact_pins.json` and in
`ARTIFACTS.md`. Do not copy hashes from historical run-log entries.