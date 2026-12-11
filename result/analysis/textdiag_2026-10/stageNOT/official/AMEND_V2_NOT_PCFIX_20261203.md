# NOT official stage — v2 amendment (PC finite fix + reporting addendum), 2026-12-03

Scope: supervision groundeddna-e3 items 2 and 3, before any official access. Release key (conditional on this record):
`NOT_official_once_after_PC_finite_fix_20261203`. Nothing official was opened or hashed while preparing v2. The training EXEC manifest
(db74170c) and the 18 completed runs are unchanged; `not_features.py` is not a member of that manifest. The runner stays 0aa9d374
(MAN_SHA `__FILL__`). No import or dependency changed, so the import closure is not rebuilt.

## 1. The defect (confirmed)
`pc_check` in `not_features.py` e629df5c required `isfinite(got)` but not `isfinite(reference)`. A NaN in a reference (cache) row makes
that row's max |diff| and cosine NaN. NaN compares False, so both bad-row counts stay 0 and `pass` was true. Reproduced here on the
preserved v1 through the whole PC path: one NaN in a sampled cache row -> `mode_pc` returned 0 (PASS) (`assert 0 == 1` in the red log).
Synthetic fixtures only; this says nothing about the real cache values.

## 2. Fix (pc_check only; thresholds and every scientific setting unchanged)
- `finite = {got, reference, row_max_abs, row_cosine}`, each `isfinite(...).all()`, is recorded in the check.
- `pass` = all four finite AND `n_rows_over_abs == 0` AND `n_rows_under_cos == 0`.
- `fail_reason` = `None` on pass, else the list of causes, e.g. `nonfinite reference`, `3 rows max|diff| > 0.002`.
- Unchanged: PC sample 256, seed 20261203, max |diff| 2e-3, cosine 0.9999, the feature definition, the `official` mode, the CLI.
- Docstring: the PASS rule now names the finite requirement.

## 3. Identities
| file | v1 -> v2 | record |
|---|---|---|
| `not_features.py` | e629df5c… -> **48e19922133b0ea305c87ff3ca5d451af54eee0b194a93a2127bcb8bada252d6** | `pcfix_20261203/not_features_v2_vs_v1.diff` a57b1d02 |
| `tests/test_not_features.py` (not in PINS_NOT) | 9422915d… -> **54f0f3e9a13edf69c21f6f6c5ef2ede00113a175dc4973e7dbbce1ca56d9f8c6** | `pcfix_20261203/test_not_features_v2_vs_v1.diff` 040741f1 |
| `PINS_NOT.txt` (72 entries) | 151149f8… -> **917141d924a7362134f79bac337ca50bd538a66af416632f4e6577e593ee3fac** | `pcfix_20261203/PINS_NOT_v2_vs_v1.diff` 6b6d3854 (exactly the `not_features.py` line) |

`(cd / && sha256sum --check --strict --quiet PINS_NOT.txt)` rc 0 after the update (all 72 members).

Preserved (unchanged bytes) in `v1_preserved/`: `not_features_v1_e629df5c.py`, `test_not_features_v1_9422915d.py`,
`PINS_NOT_v1_151149f8.txt`, `NOT_OFFICIAL_PACKAGE_20261203_v1_1819f56b.md`, `run_not_official_0aa9d374.sh`. The package doc
`NOT_OFFICIAL_PACKAGE_20261203.md` (1819f56b) is left as submitted; this amendment corrects it (section 5).

## 4. Tests (the features test file only)
- New tests in `tests/test_not_features.py`: finite equal rows pass (`fail_reason` None); a reference NaN / +Inf / -Inf is refused with
  `nonfinite reference`; an extracted-row NaN / Inf is refused with `nonfinite got`; finite float32 inputs (±3e38) whose difference
  overflows are refused with `nonfinite row_max_abs` (the statistics, not the inputs, are nonfinite); the whole path: one NaN in a
  sampled cache row -> `mode_pc` exit 1, `pass` false with the reason, and `official` refuses and writes nothing.
- v2: **20 passed, rc 0** (`pcfix_20261203/TESTS_FEATURES_V2_20261203.log` cde11bc4).
- Red check (scratch copy, preserved v1 source e629df5c + the new tests, only the 8 new tests): **8 failed, rc 1**
  (`pcfix_20261203/RED_NEW_TESTS_ON_V1_e629df5c_20261203.log` e1483103). Verdict-level failures on v1: the reference-NaN case passed,
  and the whole-path NaN cache row returned PASS. The others fail on the new `finite` / `fail_reason` fields.
- Not run (as ordered): no broad suite, no new mutation battery, no real-data smoke, no training.

## 5. Reporting addendum (corrections to the package doc; no code change)
1. **Table completeness.** Package section 5, table row, says "every row has seeds 42/43/44 with status ok | exit 3". That is wrong for
   `not_table.summarize`: it keys rows by seed in a dict and renders a row without exactly 42/43/44 all `ok` as **incomplete**; it does not
   refuse, and it is not a general duplicate / missing-seed check. `not_table` exits 3 on other conditions (a changed 11-09 record, a
   database N that differs from 11-09, an existing output, a manifest sha mismatch). The native exact-18 completeness comes from the
   upstream gates: the manifest binds exactly the 18 endpoints of `cells.jsonl`, and encode / score run per bound endpoint behind the
   entry gates. Table and scorer code are not changed for this.
2. **Who reads the official lists.** Package section 7 says the six setting1 `test.txt` / `database.txt` are read by "features (official
   mode) only". Wrong: **features and encode** both read them inside the released sequence. Encode builds
   `_make_dataset(args, "test" / "database")` = the frozen trainer's `CachedFeatureDataset`, which parses those lists for paths and labels.
   The official images are read by features only.
3. **What PC shows.** The PC supports agreement of the feature definition on the 256 sampled training rows per dataset. It is not an
   exhaustive proof for every official image. The same-process post-access traces are corroborative, not an OS sandbox. The 4 GiB cap is
   checked after phases, not enforced as a continuous quota.
4. **References and labels.** The COCO direct replay uses the CPDT 11-30 record (CPD s42 e044); the stored 11-09 COCO record is checked
   through db_N in the table, not replayed. PRIMO-15 stays the frozen 80-nt predictor length-transfer adaptation. The official test
   was previously exposed; the comparison is descriptive. No model selection and no baseline exclusion follow from these values.

## 6. Released sequence (unchanged except the step-0 PIN literal)
- step 0: `sha256sum < PINS_NOT.txt` = **917141d924a7362134f79bac337ca50bd538a66af416632f4e6577e593ee3fac**; `(cd / && sha256sum --check
  --strict --quiet PINS_NOT.txt)` rc 0; runner sha 0aa9d374 with MAN_SHA `__FILL__`; `out/`, `tmux/` and tmux session
  `not_official_20261203` absent; /home >= 22 GiB.
- steps 1-5 as in the 23:13 submission (manifest with the declared python -> MAN_SHA substitution -> plan -> exclusive PRELAUNCH record ->
  `mkdir -- T/tmux` + one `all` on three distinct freshly idle GPUs, outer timeout `-k 300 50400`). Each step needs the previous rc 0.
  No retry, no overwrite. A refusal stops dependent work and is reported.
