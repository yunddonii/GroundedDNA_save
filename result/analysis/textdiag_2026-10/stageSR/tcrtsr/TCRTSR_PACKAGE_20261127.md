# TCRTSR package v1 — SR scoring of the TCRT runs (TC26 vs B26, same current source), COCO, seeds 42/43/44 (2026-11-27)

**Scope.**
- User order (2026-11-26 22:58): "TC 설정을 다시 학습하고 채점해보자." User choice: "TC + base 둘 다".
- Supervision audit_TCRT_six_cells_clearance_20261127 (7be57596) accepted the scoring plan. The real SR extraction and scoring start only after this package is reviewed.
- No training. CPU only. No test split. SR labels are never used for training or for choosing a model.

**Status.** Prepared and checked on synthetic and stub inputs. The manifest, pins and real static check are added once the six cells have finished. In this draft the manifest sha in the runner is still the placeholder `@MAN_SHA@`.

## 1. Entries and order (fixed before any score)

**CTRL_s42_e044.**
- CURRENT coco s42 `epoch_ckpt/e044` (27c73d2c), run first as the positive control.
- Gate: every array equals the attempt-2 SR code f44f7eb0 bitwise, and the legacy value equals .6260096562.

**Pass e044 (PRIMARY endpoint).**
- BASE = B26 and TC = TC26, × s42 / 43 / 44, each from `epoch_ckpt/e044`.
- Then 3 paired scores (TC_s vs BASE_s per seed; 1,000 bootstrap resamples, seed 0) and `TCRTSR_TABLE_e044.md`.

**Pass e019, then pass e004 (fixed sensitivity epochs).**
- The same 6 entries, 3 paired scores and one table each.
- No best-epoch selection. No other epoch, arm or tuning is added, whatever the result.

**Totals.**
- 19 extractions, 19 compat checks, 9 paired scores, 3 tables.
- Budget (CPU, sequential, 8 threads):
  - extractions about 19 × 2.2 min ≈ 42 min (TCSR CTRL and BASE took 2:10 and 1:55);
  - scores about 9 × 2–5 min;
  - total ≈ 60–90 min (estimate).
- Output cap: 600 MiB, checked after completion (not a real-time quota).

**Unchanged from TCSR.**
- Same SR population: 1,000 validation queries × 9,000 opt_train gallery.
- Same `sr_codes` / `sr_score`.
- Same BIOG projection: the attempt-2 command, `GDNA_NUM_SEMANTIC_PARTS=5`, `HF_HUB_OFFLINE=1`.

## 2. Identity before the first extraction (the TCSR lesson)

**Manifest.** `tcrtsr_manifest.py` computes every checkpoint sha from the file's BYTES. The run's runtime sidecar must name the same sha, the same epoch and the same run and checkpoint, or the builder refuses.

**Static check.** `run_tcrtsr.sh` preflight runs `tcrtsr_check.py static` over ALL 19 entries before extraction 1. For each entry:
- checkpoint file sha = runtime sidecar sha = manifest sha = PIN sha;
- runtime, args, config, and the CTRL code and sidecar equal their manifest and PIN records;
- runtime epoch = entry epoch (an integer);
- no path is expected with two different hashes;
- no duplicate name or output path;
- the output is absent.

It reports every failing entry and exits 1 if any fails, so the run stops with **zero extractions** even when only the last entry is stale. The per-entry `entry` check is repeated right before each extraction.

## 3. Tools (diffs against the tested TCSR files are kept)

**`tcrtsr_check.py`** is a copy of `tcsr_check.py` (0a769601) with three changes (`tcrtsr_check_vs_tcsr.diff`):
- the epoch comes from the entry;
- schema `tcrtsr_manifest/1` and reference kind `new_run`;
- the new `static` command.

**`tcrtsr_manifest.py`** is adapted from `tcsr_manifest.py`: the sha comes from the bytes, and there are three epochs (`tcrtsr_manifest_vs_tcsr.diff`).

**`tcrtsr_table.py`** imports `tcsr_table.py` v2 (36860ff6) unchanged: `build()`, the NA and invalid-interval rules, and exact integer U1. Only the Markdown header differs:
- same current source, one recorded flag;
- the epoch's role;
- no claim of a source difference.

**`run_tcrtsr.sh`** is adapted from `run_tcsr.sh` (b8148ee9) (`run_tcrtsr_vs_run_tcsr.diff`):
- the static preflight;
- three epoch passes, each finishing its scores and table before the next pass starts.

**Exit codes.**

| rc | meaning |
|---|---|
| 0 | ok |
| 2 | preflight |
| 3 | pins |
| 4 | output exists |
| 5 | identity (static or entry) |
| 10 | extraction |
| 11 | compat |
| 12 | verify gate or post-run pins |
| 13 | scoring |
| 14 | table |
| 15 | cap |

**`make_tcrtsr_pins.py`** writes the JSON first, then a TXT that also pins the JSON.
- **Sources:** the 63 TCSR-pinned sources (the import set the 11-26 CTRL and BASE extractions passed with; unchanged as of 03:3x) plus `tcsr_table.py`.
- **Data:**
  - the 33 attempt-2 data files (unchanged);
  - every entry's checkpoint, runtime, args and config, with each byte hash required to equal the manifest's;
  - the CTRL code and sidecar;
  - the manifest.

## 4. Reading (pre-registered; descriptive, not an adoption gate)

**AP.** Per epoch and per seed, TC − BASE with the paired bootstrap interval. These are 21 uncorrected, exploratory intervals per epoch; ▲ / ○ / ▼ come from the exact ends.

**Pair metrics.** Own-slot E1, U1, precision and lift are point values from integer counts.
- Shared-meaning gains (E1, precision, lift) and unshared-collision changes (U1) are read separately.
- A higher U1 is not an improvement.

**3/3.** A descriptive summary, not seed-level joint significance.

**Scope.**
- The arms share the current source and differ in one recorded flag.
- The scope stays 3 seeds, the current recipe and COCO only.
- The October TC failure gate stands.
- No CURRENT arm, B1, decay0, C1/LoRA or sweep is added.

## 5. Verification so far (synthetic / stub)

**Tests.** 27 passed (`tests/test_tcrtsr.py`), covering:
- the static check, including a stale LAST entry that refuses the whole run, bytes changed alone, and 12 single-fault cases;
- the per-entry epoch in entry and verify;
- the manifest builder refusing stale sidecars and wrong epochs and hashing bytes;
- the table header and write-once.

**Mutation.** Run 2 detected 23/25 (`mutants_tcrtsr_run2.json`).
- R04 (same path, two hashes) is implied by the one-hash-per-path PIN plus the PIN check.
- R22 (hash from bytes) is implied by the builder refusing when the sidecar and the bytes differ.
- Both are documented as redundant guards.
- Run 1 missed R08 (bytes alone) and R14 (float epoch). Tests were added and run 2 detected both.

**Fake runner.** 30/30 checks (`tests/fake_runner_check.sh`). They cover every rc path with its extraction count, for example:
- static refusal → 0 extractions;
- a scoring stop after the e044 pass → 7.

The REAL `tcrtsr_check.py` static check on a real-format manifest with a stale checkpoint record in the last entry, and separately in the first entry, gives rc 5 and **0 extractions**.

## 6. Final (added 2026-11-27 04:2x, after the six cells)

**Cells.** tmux `tcrt_cells_20261127` rc 0 (2,726 s); cells_ok 180/180; post-run pins rc 0. Details are in the TCRT completion report.

**Manifest.** `tcrtsr_manifest.json` 43b08bb5…, 19 entries:
- CTRL_s42_e044 first;
- then epochs 44 / 19 / 4 × seeds 42 / 43 / 44 × (BASE = B26, TC = TC26);
- outputs only under `stageSR/tcrtsr/out/`;
- every checkpoint sha computed from the bytes.

**Runner.** `run_tcrtsr.sh` e4c16f8a…. The only change from the draft is `MAN_SHA` (`run_tcrtsr_draft_to_final.diff`; the draft is kept as `run_tcrtsr_draft_placeholder.sh.txt`).

**Pins.** `PINS_TCRTSR.txt` 34b6317c… (173 entries: 64 sources, 100 data, 9 own, plus `PINS_TCRTSR.json` 823295ba…).

**Real static check.** All 19 entries ok, no extraction (`static/static_real_20261127.log` 522e0a05). `out/` is absent.

**Source differences.**
- The training pins (PINS_TCRT e36766e1, 125 entries) still verify (rc 0).
- The 55 paths pinned by both the training and the scoring pins have identical hashes.
- The scoring sources equal the 63 TCSR-pinned sources (0 changed) plus `tcsr_table.py`.

**Final hashes.**

| file | sha256 (first 8) |
|---|---|
| `tcrtsr_check.py` | 91668fb7 |
| `tcrtsr_manifest.py` | 7747b54a |
| `tcrtsr_table.py` | aaa652e7 |
| `make_tcrtsr_pins.py` | 8cf8851c |
| `run_tcrtsr_mutants.py` | ff5df3bd |
| `tests/test_tcrtsr.py` | db3b0f81 |
| `tests/fake_runner_check.sh` | 66333442 |
| `mutants_tcrtsr_run2.json` | ce5860cc |

**Tests rerun on the final code.** 27 passed. Fake runner 30/30 PASS lines (`tests/fake_runner_final.log`):
- normal: 3 (rc, 19 extractions, 3 tables);
- 11 single-fault cases × 2 (rc, extraction count);
- real static check, stale last entry: 3 (rc 5, 0 extractions, REFUSED line);
- real static check, stale first entry: 2.

**Observation (not a gate, and not about SR).** Every retrained run reproduces its October counterpart:
- log.csv is string-identical for all 45 epochs (21 train columns; e44 eval mAP@R, unique and dead);
- the e044 tensors are bit-identical (61 / 61 keys);
- the B26 e044 files are even byte-identical to the 10-22 base e044 files (same sha).

So TC26 − B26 equals the October TC − base at the weight level. "Same current source" also turns out to mean "same computation as October" for these two recipes.
