# SRB-s42 + D-1/D-2 preparation package (2026-11-25, text-path agent → supervision)

Status: implementation and synthetic / fake verification only. Nothing below has been run on a real checkpoint,
a real feature array or a real code file.
- No real extraction or scoring was done.
- No CURRENT real-code regression was run.
- No D-1/D-2 data computation was done.
- Each runner stage needs its own clearance.

Scope: the supervision decision of 22:1x ("SRB adapter and OH anchor / CURRENT regression narrowly first; D1/D2 and
D3/B0 each as an independent package"). D3/B0 follow in a separate package.

## 1. SRB-s42 (baseline SR comparison, MS-COCO, seed 42)

Folder: `stageSR/baseline/` (new). The pinned SR modules (`stageSR/sr_*.py`) are imported read-only and not modified.

| file | role |
|---|---|
| `srb_common.py` | constants, method name map, forbidden-path guard, P0s1 checkpoint guard, bit rules (native `z>=0` = sign then 0→+1; `z>0`), path→cache-row map, exact split membership |
| `srb_manifest.py` | builds the manifest from records only (no checkpoint opened, no feature array read) |
| `srb_extract.py` | one manifest-listed checkpoint → pre-sign z + both bit rules + sidecar (needs clearance) |
| `srb_anchor.py` | OH e199 same-feature anchor, three comparisons in the fixed order |
| `srb_regress.py` | CURRENT s42 re-score regression vs the existing SR score (metric values / NA / support / ids / per-query arrays) |
| `srb_score.py` | A layer for CURRENT (15-nt Hamming) and baselines (native 30-bit Hamming); Δ = CURRENT − baseline, paired bootstrap 1000 × seed 0 |
| `run_srb.sh` | staged runner: `anchor`, `regress`, `extract14`, `score` |
| `run_srb_mutants.py` | mutation battery |
| `tests/test_srb.py`, `tests/test_srb_runner.py` | synthetic / fake tests |

### Manifest

`manifest/SRB_MANIFEST_s42.json` is built from records only.
- **15 listed checkpoints.**
  - E* plus the last saved epoch for each method.
  - MLS3RDUH 149 and GreedyHash 59: the last saved epoch equals E*, so the "final" row is marked "same as E*".
  - CroVCA: the final row is NA because only epoch_004 is saved.
- **E* check.** Three /home records agree for all 9 methods:
  - the constant in the code;
  - `provenance.json` `estar` (docs/paper_draft, read only);
  - the `P0refit…_e<E*>` folder suffix.
- **Missing records.** The D6 selection logs and `p0_selection_only.json` are on /data and give I/O errors. Consequences:
  - Checkpoint sha256 values are "pending": they are hashed at extraction, with no earlier record to compare against.
  - The one exception is OH e199, whose sha256 is recorded in the 11-09 OH audit (6dbdc9ae…).
  - The validation mAP values are cited from the 11-25 inventory and marked unverifiable now.
- **Substitute features.** The record covers:
  - SR cache path and meta sha;
  - image_ids sha;
  - opt_train and train_all row hashes;
  - CLIP revision and preprocessing.
  - The feature file's own sha256 is computed at extraction.
- **Original features.** /data, unreadable. The only closeness record is the input-feature cos and max |Δ| from the OH audit; it is cited as input closeness only, not as a bound on bits.
- **Other entries.** CURRENT's selection history (e044, chosen on the same validation rows; the selection bias is not assumed equal or cancelling) and the label "substitute-feature exploratory comparison; post hoc on the selection validation set".

### Reading rules built into srb_score

- **Metrics.**
  - Primary: A-layer AP@R (R 5000) per axis.
  - Secondary: P@10 and nDCG@100.
  - All other contract metrics, coverage and support are reported as well.
  - O-p, A1 and L1 are sensitivity readings, not independent axes.
- **Distances.**
  - CURRENT: 15-nt Hamming.
  - Baselines: native 30-bit Hamming.
  - Both are named in the output, with a nominal budget of 30 bits each.
- **Δ = CURRENT − baseline.**
  - Common valid queries, paired bootstrap 1000 × seed 0.
  - These are per-row 95 % intervals without multiplicity correction.
  - Direction counts are descriptive only ("uncorrected descriptive count, not a confirmatory test").
- **Not tested:** non-inferiority.
- **Not accepted:** BIO-projected baseline rows (refused).
- **Scope note in the output:** the A layer is not evidence of slot-level interpretability.

### OH anchor order

1. new `>0` vs old `>0`: the effect of the feature change alone.
2. new `>0` vs new `>=0`: the effect of the rule alone (= new exact zeros).
3. new `>=0` vs old `>0`: mixed, and labelled as mixed.

Further conditions:
- Both extractions must come from the same checkpoint bytes (sha check).
- The stored bits must match their pre-sign values.
- Old exact zeros are not claimed, because the old pre-sign values were not saved.
- The result bounds no other head.

### Verification

- **Tests:** 71 passed. 62 tool tests plus 9 runner tests. The runner tests run a copy of the real runner in which only two lines differ (`B=`, `PY=`). The run used `ulimit -v 32 GiB`, the runner's own limit.
- **Real defect found by the tests (run 1, 7 failed):** in the regression, JSON turns int dictionary keys into strings. The fix compares in the stored JSON form.
- **Runner defect found while writing its test:** a score-stage refusal left an empty stage folder behind, which blocked the next attempt. Fixed: inputs are now checked before the folder is created.
- **Mutation battery (a mutant counts as detected only with rc 1 and at least one FAILED test; the unmutated copy must pass first):**
  - run 1: 24/24 tool mutants;
  - run 2: run 2 **31/31** (24 tool + 7 runner mutants; `mutants_srb_run2.json` 56a87f53; unmutated copy passed first) (24 tool + 7 runner mutants).

### Runner stages (each requested separately; stop at the first failure; no retry, no overwrite)

All stages share the same limits:
- CPU: 8 threads.
- Memory: `ulimit -v` 32 GiB.
- Timeouts: extract step 600 s, anchor compare 300 s, regress 900 s, score 3600 s, each with a 60 s kill.
- Output caps: extract 200 MiB, anchor / regress 20 MiB, score 500 MiB.
- Preflight: `PINS_SRB_s42.txt` plus the SR scoring pins.

| stage | what | inputs |
|---|---|---|
| `anchor` | OH e199 extraction on the substitute features + 3-way anchor | manifest, OH old npz/audit |
| `regress` | CURRENT s42 re-score vs `score_attempt2_20261125/coco_all_vs_CURRENT_s42{.json,_perquery.npz}`; no model | existing code / score files |
| `extract14` | the other 14 listed checkpoints, sequential | manifest |
| `score` | CURRENT s42 + 15 baseline rows | anchor and extract14 outputs, checked before the stage folder exists |

Budget is not measured, because nothing has been run. The basis for the timeouts:
- The head is an MLP over 10,000 × 512 features, so each extraction should take seconds to about a minute.
- The SR random-code timing for 7 models with A+B layers was 398 s. An A-layer-only run of 16 models stays well inside 3600 s.

## 2. D-1 / D-2

Folder: `stageSR/diag/` (new). Files: `diag_d1d2.py`, `run_d1d2.sh`, `run_diag_mutants.py`, `tests/`.

**Annotations**
- Each image is routed to its own COCO 2014 file. The project train split holds 6,766 train2014 and 3,234 val2014 images.
- A missing image id or a non-COCO path is an input error that stops the run. An image with no non-crowd instance is excluded and counted by reason.

**D-1**
- Main object = the largest `area` among iscrowd = 0 instances. Ties go to the smaller category id.
- Category id ↔ name ↔ O column must match exactly.
- R80 is the 80-category version. R64 keeps the 63 most frequent eligible opt_train main objects (ties by id) and puts the rest in cell 63.
- R80, R64 and CURRENT slot-1 final-codon equality are all scored on the same eligible pairs, using O relevance. Reported: E1, U1, precision, base rate, lift and supports.
- O-main (same main object) is auxiliary only.
- The output reports eligibility and pair coverage.

**D-2**
- Top-10 eligible opt_train main-object categories; slot-1 final codon only. Codeword and raw codon are NA, because the attempt-2 files do not store them.
- k80: codes in count-descending order, ties by code id, `>=` 80 %.
- Entropy: log2, also normalised by log2 64.
- Purity denominator: all eligible gallery images in the code, counted before any top-10 filtering.
- Weighted purity per category; macro and micro aggregates.

**Verification**
- Tests: 13 passed.
- Mutation battery: run 1 detected 12/13. The miss (D07, `>=` vs `>` at exactly 80 %) was a test gap; a test was added. Run 2 detected 13/13.

**Runner** `run_d1d2.sh`
- One step, timeout 1800 s, ulimit 32 GiB, output cap 20 MiB.
- Preflight: `PINS_D1D2.txt` (tool, runner, tests, both instance files) plus the SR scoring pins.

## 3. Requests (separate clearances)

1. SRB `anchor` + `regress`. These narrow steps come first; their results are submitted before anything else runs.
2. SRB `extract14`, then `score`.
3. D-1/D-2 `run_d1d2.sh`.

Pins: `stageSR/baseline/PINS_SRB_s42.txt` bea10833 (55 lines: SRB tools + tests + runner + manifest 0862ec15 + provenance + OH old npz/audit + 40 `baseline/*.py` + SR scoring pin file), `stageSR/diag/PINS_D1D2.txt` 79eb469f (7 lines). Both verify. D1/D2 battery: `mutants_diag_run2.json` 1cf70aec.
