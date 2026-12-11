# Amendment 1 (f6) to the CPD + RO seed-expansion package: three supervision corrections

Written 2026-12-03 13:27 KST (time from `date`). Build and check only. Nothing was launched or trained, no scoring was run, no GPU was used,
and no model metric value was read.

The submitted package doc is unchanged: `seeds/RO_SEED_EXPANSION_PACKAGE_20261203.md` (sha c86b0cb2…). Its sums file is also unchanged:
`seeds/SEED_PACKAGES_SHA256SUMS_20261203.txt` (c7f2e5ef…). The new sums file is `seeds/SEED_PACKAGES_SHA256SUMS_20261203_AMEND1.txt`.
Paths below are relative to `stageRO/`.

**Unchanged:** the command roster, the model flags, primary, guards, mechanism, NA behaviour, timeouts, the one-attempt / no-retry
policy and the 6 cmd files. `gen_ro_seed_cmds.py`, `ro_seed_manifest.py` and `ro_seed_check.py` were compared with their submitted copies
(`cmp`) and are byte-identical.

**Edits:** only inside `seeds/` and `score_seeds/`. No shared source, nothing under `stageROT/` or `stageRO/score/`, and no `.pyc` file
was written: every python run used `-B` / `PYTHONDONTWRITEBYTECODE=1`, and a check found no `__pycache__` under `stageRO`.

## 0. Submitted copies preserved before any edit
- `seeds/verification/submitted_c86b0cb2/` and `score_seeds/verification/submitted_c86b0cb2/` hold read-only copies, with the same
  relative layout. Each directory also holds a `PRESERVED_SHA256.txt`.
- Every copy matched the submitted sums: `sha256sum --check` OK.
- The package doc and the sums file are in both directories.

## 1. Correction 1: complete the active training source set
`build_seed_exec_manifest.py` (0fdf10b5 → f9d52d60) now adds two sets of files.

**(i) Six unchanged active source files.** The builder refuses unless each file's current sha AND its line in the approved refit PIN
`stageROT/refit/PINS_ROTRF.txt` (read only; sha 07138114 at build time) equal the fixed value below. Checked by hand as well: all six
match both.

| file (worktree-relative) | sha256 |
|---|---|
| result/analysis/textdiag_2026-10/stageCK/compact_save.py | d40a2b85446960a215351d4af3a9e8f598955582ef61fda9e168fd6db8dd81f7 |
| dna_utils/cache_provenance.py | 144f6c0e51517010898ab4d43cea1d0a06d6ca375d55e5e721550dd06453c73b |
| dna_utils/run_identity.py | 1ffc4e6b29f372e0b249325ad92bc67065069d7ca04af47748e925d9698f186d |
| p0_protocol.py | da9aee20f221e896ca2cec3371bb1568568ec831b2c7eaf4f2b0f5f68fade399 |
| val_split.py | 95e415c6f43b714fc349c44c5d449e667429bc0f15fb4af9c4389e82ca9eecc2 |
| evaluation_siglip2.py | 72b4d24de0175b3c3c9b72f44c1040681c59134c9443c3762e770400adf505a0 |

**(ii) Frozen files.** The launcher `launch_seed_lanes.sh` and the new completion checker `seed_completion.py`. The launcher's
prelaunch check and both lane EXEC checks now cover them.

**Result:** `SEED_EXEC_MANIFEST.json` 246f1758… → **bb4466ea3ac9920c1748ab0cd00d8303663472d1a8a51aae6b785cd75b9ee2b0**.
- 48 → 56 files; `verify_ro_manifest.py`: `OK files=56 bad=[]`.
- Regenerated with the package's own builder. The old file was removed first because the builder refuses to overwrite; its preserved
  copy remains.
- Built once; no rebuild was needed afterwards.
- The s42 set is still re-hashed unchanged. The command and model change is exactly as submitted.

## 2. Correction 2: connect terminal eligibility to scoring
**Lane runner** `run_ro_seed_lane.sh` (3019206b → c34baf8e):
- A failed end EXEC check now logs `lane_results=INELIGIBLE`, then `lane done rc=8`, and exits 8. Before this it could exit 0.
- The status file and the per-cell logs are kept. The cell execution line is still byte-identical to s42.

**Stored launch plan** (needed by the check). The submitted launcher wrote no plan. `launch_seed_lanes.sh` (2aa0e2bc → 941fbd8b) now
stores `seeds/SEED_LAUNCH_PLAN.json`:
- once, exclusively, after all checks and before the first lane starts (not in `--dry-run`);
- it is built from the same `LANE` lines the launch loop reads;
- contents: GPU, `seedlane<i>`, `ro_seed_l<i>`, outer timeout and cells per lane, plus the exec / cmd manifest shas and the exec file count;
- an existing plan → exit 4; the plan cannot be stored → exit 6, with nothing started.

`ROSEED_STATE_DIR` is a test-only override (default: the seeds directory). It moves the plan and the tmux records into a test directory.
The `lanes/` check is unchanged.

**The ONE shared check: `seeds/seed_completion.py` (new, 29e6eb1b).** It reads:
- the six tags of `cmdgen_seeds_20261203/RO_SEED_CMD_MANIFEST.json` (fixed sha 32394330);
- the stored plan;
- each planned lane's `lanes/seedlane<i>.status` (the runner's `<date> <body>` lines);
- its tmux `ro_seed_l<i>.cmd` and `.status` (lowercase `rc=`).

The formats were read from the real writers, and the s42 lane records were compared. k may be anything from 1 to 6.

COMPLETE only if none of these problem codes is raised:

| code | refused when |
|---|---|
| `plan` | the plan is missing or malformed, or does not match the cmd manifest or the current exec manifest |
| `missing_cell` | a tag is not planned, or has no start or no rc record |
| `duplicate_cell` | a tag is planned, started or ended more than once |
| `extra_cell` | a planned or recorded cell is not one of the six |
| `extra_record` | a lane status or tmux record belongs to a lane not in the plan |
| `nonzero_rc` | any cell rc is not 0 |
| `exec_start` | the start EXEC line is not exactly `OK files=<n> bad=[]` |
| `ineligible` | the end EXEC line is not exactly OK, or the lane logged `lane_results=INELIGIBLE` |
| `not_terminal` | a planned lane has no status, does not end `lane done rc=0` with `failed_cells=none`, or its tmux status is not `rc=0` |
| `launch_mismatch` | the lane start line (GPU, cells) or the tmux command file differs from the plan |
| `sequence` | a lane status is not exactly the expected line sequence |

File or checkpoint existence alone is never used as evidence.

Commands:
- `check` prints the result and writes nothing.
- `write` writes `seeds/completion/SEED_COMPLETION.json` once (exclusive), whatever the result. The record holds the status, the
  problems, the checker's path and sha, and the sha256 of every evidence file: the plan, the exec and cmd manifests, and each planned
  lane's status, tmux cmd and tmux status. The evidence list comes from the plan, not from whatever files exist.
- `verify` requires all of: the record is COMPLETE and was written by this checker file for this seeds directory; every bound sha is
  unchanged; the check recomputed now is COMPLETE with the same evidence set; and, with `--pins-json`, the PIN's `completion` section
  names this record (path, sha) and the same evidence.
- Verify problem codes: `record`, `record_pin`, `record_status`, `checker_changed`, `evidence_changed`, `recheck`.

**Where the check runs:**
- (a) `score_seeds/make_roscore_seed_pins.py` (497f225f → 861af416), before the scoring PIN is built.
  - It imports the checker and runs `verify`. A refusal means "training completion NOT ESTABLISHED", exit 1, nothing written.
  - It then pins the record, its evidence and the checker.
  - It writes a `completion` section into `PINS_ROSCORE_SEEDS.json`.
  - The old pinning of "every `lanes/*.status` that happens to exist" was removed.
- (b) `score_seeds/run_roscore_seeds.sh` (f7ea4169 → ced03358), at scoring entry.
  - After the out/ check and before the static identity check, it runs `timeout 600 "$PY" -I "$SC" verify --seeds-dir "$SEEDS" --record "$COMP" --pins-json "$PINSJ"`.
  - A refusal means exit 6, with zero extractions and no out/.
- `closure/roscore_seed_tool_closure.py` (cfcd40c3 → 78cce006) adds the checker to the tool list. A probe under `-I` shows it loads
  no project file except itself.

**A refusal is a technical failure: NOT ESTABLISHED, not a scientific result.**
- Nothing is deleted; a NOT_ESTABLISHED record is kept.
- No PIN can be built and the scoring refuses to start. So no 3-seed summary (complete or not) can be built.
- The completion check was put in the PIN builder, not in `ro_seed_manifest.py --out`. That builder is unchanged and still refuses
  until all 6 arm runs exist.

**New step 0 of the post-training procedure.** After every planned lane's tmux `.status` exists:
1. `python -I seeds/seed_completion.py check` (writes nothing);
2. `python -I seeds/seed_completion.py write`;
3. continue only if the record is COMPLETE.

The submitted step 2 ("supervision sets BINDING_SUMMARY") is now done (section 4).

## 3. Correction 3: a failed GPU lease query stops the launch
In `launch_seed_lanes.sh`, an `lslocks` failure is no longer read as "no lease". The submitted line was
`LQ=$(… lslocks …) || LQ=""`. It is now `|| { echo "[seed-launch] lslocks failed (rc $?) …; nothing started"; exit 5; }`.
- This happens before any plan or launch.
- The idle-GPU checks (compute process, memory) and the lease check are unchanged. A positive-control test shows a live lease is still
  refused when `lslocks` succeeds.
- There is no new lease mechanism.

## 4. BINDING_SUMMARY = "3of3"
`score_seeds/ro_seed_summary.py` (739a309b → 9a96c1bd) now has `BINDING_SUMMARY = "3of3"`. It was the placeholder `"UNDESIGNATED"`.
- Meaning: each of s42, s43 and s44 meets the existing binding R2 rule at the same endpoint.
- L = e059 is the reported endpoint; P is secondary.
- The 2of3 reading and R1 are descriptive only.

This is tested: the default `summarise()` uses 3of3, the PIN builder's parse reads 3of3, the 2of3 reading stays descriptive, and the R1
fields stay sensitivity-only.

The summary record still writes P and L side by side with a headline each. It has no "reported endpoint" field. I added no output field;
the endpoint designation is in the constant's comment and in this doc.

## 5. Files: sha before → after
| file | before | after |
|---|---|---|
| seeds/build_seed_exec_manifest.py | 0fdf10b5 | f9d52d60d8ae7926c063201cf3044336ef98bedb0013a6fe4de69da2c7785553 |
| seeds/SEED_EXEC_MANIFEST.json | 246f1758 | bb4466ea3ac9920c1748ab0cd00d8303663472d1a8a51aae6b785cd75b9ee2b0 |
| seeds/run_ro_seed_lane.sh | 3019206b | c34baf8ebba572fbed4bf00b23e9ab3f5d5c2dd23a647105d07ffe66a8773fb7 |
| seeds/launch_seed_lanes.sh | 2aa0e2bc | 941fbd8b477cf931fa0172fec39d1a91632b36956473820c776ecbfd34de2f99 |
| seeds/tests/test_seed_training.py | 32946f39 | 5c331cbd5cdc6fac7013ab3a7ec8a1f640f5c6ace91c1484e4748ff08573f6d1 |
| seeds/run_ro_seed_lane_vs_run_ro_lane.diff (regenerated vs s42) | 2bcd94ad | 98ef884db9e4fa92d4699a42b9dd9986c69b6dafada49c1be8d127ec2d08a2c0 |
| score_seeds/make_roscore_seed_pins.py | 497f225f | 861af416da364360180bb25f88cd51fd55474b2ed418dacc9e80ab0f0f1fa3e4 |
| score_seeds/run_roscore_seeds.sh | f7ea4169 | ced033587e06a32537583b194c88c4db8d0e5df67f52a68cd20c77dcfa5a3e74 |
| score_seeds/ro_seed_summary.py | 739a309b | 9a96c1bd13281819c728a750d6b80ccdb4968d60cb44152fc211215b5aff42fa |
| score_seeds/tests/test_roscore_seeds.py | e2163ab1 | 9535facdda190264e59fe6be5d12580ee4e2eb6afede03f4e554d2c27e85199d |
| score_seeds/closure/roscore_seed_tool_closure.py | cfcd40c3 | 78cce0067c627e3f8a7588efa077f876a9fa61842a86bd142fa9ebc101ad6f9a |
| score_seeds/make_roscore_seed_pins_vs_make_roscore_pins.diff (regenerated) | 3779d5bf | 1f9456ecbebd2c82ee2f1f2d6c3db6ac7864594e8a4564a5741fe1d3b3d7abea |
| score_seeds/run_roscore_seeds_vs_run_roscore.diff (regenerated) | 5c0d9049 | 17cd25345a3ff5f950c12d3afe00426977d34dcf4394da63c789fce6e5913ac6 |
| score_seeds/closure/roscore_seed_tool_closure_vs_roscore_tool_closure.diff (regenerated) | e59607a6 | e34139a792ce89548be144ee53a5da5d58e9701433f6d483f382eabade421d6d |
| NEW seeds/seed_completion.py | – | 29e6eb1b4530634ce56a8d0930c3d20c74bf43665cf42a8697122b6a4a2c57ba |
| NEW seeds/tests/completion_fixture.py | – | 1eda19cd945eaaa9ef080e4c2a738c13736ac3bfb059c227caec6853ca5c5b1f |
| NEW seeds/tests/test_seed_completion.py | – | 528868ae77c14a8a9198ccc32e3334e29b44555c656ee641bb01ce5c883df499 |
| NEW seeds/verification/corrections_f6_20261203/run_f6_mutants.py | – | 132a6b8b0b48442664cc0b3333ba7a4e9be70015b9d0e14a581ab480bb216b52 |
| NEW seeds/verification/corrections_f6_20261203/F6_MUTANTS_20261203.json | – | 8e37dad7e7d4fd79cfd53d1bf051814436a5ac0e734d7239916671545bd53980 |

The narrow diffs are in `seeds/verification/corrections_f6_20261203/<pkg>__<file>.diff`, one per changed file against its submitted
copy (14 files). The new files have no submitted copy.

## 6. Tests (focused; run one file at a time; basetemp under the scratchpad, deleted afterwards; `-p no:cacheprovider`)
**Fixtures are fake.**
- The real launcher runs NON-dry-run only behind three guards:
  - `tmux` on PATH is a stub that logs and starts nothing (asserted before every call);
  - the GPU ids are 70-75, which do not exist (nvidia-smi is stubbed);
  - the plan and tmux records go to the test directory.
- Lane status files come from a copy of the real lane runner whose only change is its WT / D line (asserted). Its cells are trivial
  python scripts, and the byte copy of the real exec manifest is used.

**Results** (log `seeds/verification/corrections_f6_20261203/F6_FOCUSED_TESTS_20261203.log`):

| command (cwd) | result |
|---|---|
| `python -B -m pytest -p no:cacheprovider -q tests/test_seed_training.py --basetemp <scratch>` (seeds/) | **25 passed, rc 0** (was 16) |
| `python -B -m pytest -p no:cacheprovider -q tests/test_seed_completion.py --basetemp <scratch>` (seeds/) | **41 passed, rc 0** (new) |
| `python -B -m pytest -p no:cacheprovider -q tests/test_roscore_seeds.py --basetemp <scratch>` (score_seeds/) | **26 passed, rc 0** (was 21) |

**Changed or added in the existing files:**
- training:
  - the lane-runner diff test now allows exactly the 3 path lines plus the f6 INELIGIBLE line;
  - the exec-manifest test checks 56 files, the six exact shas (and their refit-PIN lines) and the two frozen files;
  - launcher stubs use a test state dir;
  - + lslocks failure (nonzero rc, missing binary; real and dry mode) → exit 5, no plan, no tmux `has-session` / `new-session`;
  - + a lease positive control;
  - + the plan is stored before the first launch call and equals the launch lines;
  - + an existing plan → exit 4, and a dry run stores no plan;
  - + the lane runner INELIGIBLE path → rc 8 with the record kept (positive control rc 0).
- scoring:
  - `BINDING_SUMMARY == "3of3"`;
  - + the rule test;
  - the old "PIN refuses while undesignated" test now uses a tmp output dir and a tmp copy set to UNDESIGNATED;
  - + the real PIN builder on the real tree refuses with "training completion NOT ESTABLISHED" and writes nothing;
  - + the PIN completion gate on a COMPLETE fixture passes (the builder then stops at the missing s42 verdict, in a tmp dir), and its
    section format matches what the runner reads; edited evidence or a failed lane → refused.

**Covered by the new completion file:**
- valid completion with k = 1, 2, 3 and 6;
- refusal with its own code for: a missing cell (status / plan), a duplicate cell (status / plan), a nonzero rc, an extra cell
  (status / plan), an extra lane / tmux record, an INELIGIBLE or missing end check, a failed start check, not terminal (wrapper rc 124,
  wrapper status missing, lane status missing, no `lane done`), a launch mismatch (GPU, tmux cmd), a sequence problem alone (reordered,
  unstamped), and a plan problem;
- the record is written once, a NOT_ESTABLISHED record and all partial artifacts are kept, and verify refuses;
- evidence edited after the record (lane-status timestamp, plan whitespace, wrapper status, wrapper cmd) → `evidence_changed`;
- a forged COMPLETE record → `recheck`;
- a missing record or another checker → `record` / `checker_changed`;
- a record edited after the PIN → `record_pin`;
- **the runner's own verify line** (extracted from `run_roscore_seeds.sh`) passes on a valid fixture and exits 6, with no out/ created,
  when a lane status or the plan is edited or the record is NOT_ESTABLISHED. Its position (after the out/ check, before the static
  check and `mkdir out`) is tested.

## 7. Detection (must-fail), on scratch copies
Runner: `seeds/verification/corrections_f6_20261203/run_f6_mutants.py`. Record: `F6_MUTANTS_20261203.json` (8e37dad7). **24/24
detected, PASS, 139 s.**

Method:
- Each mutant is one substitution on a fresh scratch copy.
- Checker mutants filter ONE problem code out at the recording helper, so the whole condition is disabled at every site that raises it.
- For checker and runner-line mutants, the whole `test_seed_completion.py` is run, so every failing test is recorded. The others run
  their declared nodes.
- Detected = rc 1, every declared node FAILED, no collection error.

Positive controls (unmutated copies): the whole completion file 41/41; the declared training nodes 7/7; the declared scoring nodes 4/4.

| mutant (condition disabled) | caught by (failed tests) |
|---|---|
| C-plan | test_plan_problem_refused[exec_sha, k0, no_plan] |
| C-missing_cell | test_missing_cell_refused[plan, status] |
| C-duplicate_cell | test_duplicate_cell_refused[plan, status] |
| C-extra_cell | test_extra_cell_refused[plan, status] |
| C-extra_record | test_extra_record_refused[lane_status, tmux_record] |
| C-nonzero_rc | test_nonzero_rc_refused; test_not_established_record_kept_partial_artifacts_kept |
| C-exec_start | test_exec_start_failed_refused |
| C-ineligible | test_ineligible_end_manifest_refused[end_check_missing, mismatch_logged] |
| C-not_terminal | test_not_terminal_refused[lane_status_missing, no_lane_done, wrapper_rc124, wrapper_status_missing] |
| C-launch_mismatch | test_launch_mismatch_refused[gpu, tmux_cmd] |
| C-sequence | test_sequence_refused_alone[reordered, unstamped_line] |
| V-record | test_record_missing_or_other_checker_refused |
| V-record_pin | test_record_edited_after_pin_refused |
| V-record_status | test_not_established_record_kept_partial_artifacts_kept |
| V-checker_changed | test_record_missing_or_other_checker_refused |
| V-evidence_changed | test_evidence_edited_after_record_refused[4 cases]; test_runner_entry_refuses_changed_completion[lane_status_edited, plan_edited] |
| V-recheck | test_forged_complete_record_refused_by_recheck |
| L1 lane runner INELIGIBLE back to rc 0 | test_lane_runner_ineligible_exits_nonzero_and_keeps_record[False] |
| L2 lslocks failure back to `LQ=""` | test_launcher_lslocks_failure_exit5_nothing_started[all 4] |
| L3 plan never stored | test_launcher_stores_plan_before_any_launch |
| L4 existing-plan refusal removed | test_launcher_refuses_existing_plan_and_dry_run_stores_none |
| R1 runner verify command → `true` (line kept) | test_runner_entry_refuses_changed_completion[lane_status_edited, plan_edited, record_not_established] |
| P1 PIN builder completion gate bypassed | test_pins_completion_gate_and_section[evidence_edited, lane_failed] |
| S1 summary rule back to UNDESIGNATED | test_summary_binding_rule_is_3of3; test_summary_rules |

**Note on `sequence`.** The `sequence` check is a deliberate backstop. With one specific condition disabled, most malformed lane records
are still refused overall by `sequence`. Each specific mutant is therefore detected through its test's assertion of its own code.
`test_sequence_refused_alone` shows `sequence` as the only code raised in its cases.

## 8. Not done, deviations, open items
1. **No PIN and no template were regenerated.**
   - The PIN cannot be built before training. The builder now refuses first with "training completion NOT ESTABLISHED" (tested on the
     real tree; nothing written).
   - `ro_seed_manifest.py` and its template inputs are unchanged, so `RO_SEED_MANIFEST_TEMPLATE.json` was not regenerated.
   - The closure check needs the PIN, so it was not run; only the import probe of the checker was run.
2. **Addition beyond the literal text: the stored launch plan.** Correction 2 refers to "the stored launch plan written by
   launch_seed_lanes.sh", but the submitted launcher wrote none, so I added it. The `ROSEED_STATE_DIR` test override was also added.
   If it were set in production, the checker would find no plan in the seeds directory: NOT ESTABLISHED.
3. **Exit-code choices.**
   - Lane INELIGIBLE → 8. It overrides a cell's rc as the lane exit code; each cell's rc stays in the status.
   - Scoring-entry completion refusal → 6, a top-level code unused in `run_roscore.sh`.
4. **`write` is one-shot.** A NOT_ESTABLISHED record cannot be overwritten (exit 2), which fits one attempt with no retry. So run
   `check` first, and run `write` only after every planned lane's tmux `.status` exists. A `write` while lanes still run would record
   NOT_ESTABLISHED.
5. **The focused tests are pre-launch tests**, like the submitted launcher tests.
   - Once real `seeds/lanes/*.status` exist, the real launcher refuses (exit 4), so the launcher-based fixture cannot be built.
   - `test_pins_refuse_without_training_completion_real_tree` also requires that no `seeds/completion/` exists.
   - So at package step 6 (after training) those tests must be run on a pre-launch snapshot, or re-scoped.
6. **The submitted must-fail battery was not re-run.** That is `score_seeds/verification/run_seed_mutants.py` with
   `SEED_MUTANTS_20261203.json`. Its record belongs to the submitted files. Its T1 / T2 / S1-S6 target texts are unchanged.
7. **The summary record still has no "reported endpoint" field** (section 4).
8. **The original sums file is superseded.** `cd stageRO && sha256sum --check --strict seeds/SEED_PACKAGES_SHA256SUMS_20261203.txt`
   now reports FAILED for exactly the 14 changed files of section 5, and OK for every other entry. The current set is
   `seeds/SEED_PACKAGES_SHA256SUMS_20261203_AMEND1.txt`. It holds 93 entries: the original list with current shas, this doc, the
   original sums file, the new files, the corrections directory and both preserved-copy directories. Verified with
   `cd stageRO && sha256sum --check --strict`: all OK, rc 0.
