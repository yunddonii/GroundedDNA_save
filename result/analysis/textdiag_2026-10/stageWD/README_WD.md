# stageWD — W gradient-diagnosis tooling (plan_W_diagnosis_20261125.md v2 §2; audit_SR_W_BB_plans_20261125.txt B)

Written 2026-11-25 01:49 KST. CPU only. **The production 112-run table (14 checkpoints × 8 batches) was NOT run**; it waits for the
supervision's execution confirmation. Only the two fidelity checkpoints (CPD Flickr e004, CPD COCO e044) were run, for the checks below.
No existing file was edited (no core source, stage tool or scorer). `stageWG/wgrad.py` is unchanged (mtime 2026-10-29 13:12; sha256 2c5751ce…);
`wdiag.py` was written from its gradient-reading pattern, not as an in-place edit.

## Files (sha256, first 16 hex)
| file | sha | role |
|---|---|---|
| wdiag.py | e9a63d098486aae5 | manifest / batches / measure / fidelity |
| fidelity_harness.py | 65868f5d18c7d562 | runs the real train_siglip2.py, records the first step, stops before optimizer.step |
| run_harness.sh | 13158ed38f69c02d | harness + comparison for one CPD checkpoint (tmux) |
| make_mutants.py | fc1b9a3cdb25522b | writes mutant copies under mutants/ |
| run_checks.sh | a0020282d1fab76c | λ_W = 0 control + mutants (observe / final) |
| mutant_markers.json | 54fb7f14508cc886 | failure text declared from the observe run |
| manifest.json | a2c6abe6497a3db9 | 14 checkpoints with paths, epochs, model / args sha256 |
| batches/{nus,flickr25k,coco}.json | 9af8f02f / 7ffb07f8 / 437b54d5 | 8 × 64 opt_train rows each |
| records/cpd_{flickr_e004,coco_e044}.pt | bf771c8d / 00fd6453 | harness records (645 MB total) |
| out/fidelity_cpd_{flickr_e004,coco_e044}.json | 0fe1aa58 / 44c35c4e | direct comparisons |

## Manifest (§2.1)
14 / 14 present, none missing. CPD s42 (261124 runs) and CURRENT s42 (NUS / Flickr 261022, COCO 261031):
NUS e004 e009, Flickr e004 e009, COCO e004 e019 e044; each runtime sidecar's epoch equals the directory epoch.
CURRENT checkpoints are read with today's source and parser defaults for flags absent from their (older) args.txt.

## Batches (§2.2)
Trainset as the trainer loads it; `carve_val_indices(ratio .1, seed 42)`: NUS 9,450 / 1,050, Flickr 4,500 / 500, COCO 9,000 / 1,000.
`np.random.RandomState(0).permutation(opt_idx)`, batch i = rows 64i … 64i+63; no validation row (asserted); trainset index = cache row for these rows.

## State policy (§2.3)
Pristine model built under `set_random_seed(args.random_seed)` (as train_siglip2.main), slim checkpoint loaded strict=False (only `backbone.*`
missing, no unexpected keys); per batch a deep copy + a fresh `DNACodonHashLoss`; the trainer's per-epoch setters for epoch E; train mode;
view 1 = aug0, view 2 = aug1 with the trainer's kwargs; the EMA update between views is kept. `_revive_step` / `_ema_step` start at their
constructor values — **not the full historical training state**. g_W = grad(λ_W·W) and g_total = grad(loss) from one graph (allow_unused,
None → 0); g_rest = g_total − g_W. rel_norm NA when ‖g_total‖ = 0; cos NA when either vector is zero. The tool refuses recipes with any extra
forward (TD / no-text / clean / counterfactual / DW / relation) and, without `--production`, any checkpoint other than the two fidelity ones
(checked: NUS e004 → rc 1, `checks/guard_nonfidelity.log`).

## Direct comparison with the real training loop (§2.4-1)
`fidelity_harness.py` runs train_siglip2.py as `__main__` (storage_entry style; cwd = worktree, `__file__` under
`harness_runs/route_*`, unique `--tag …_WDH<epoch>_<stamp>`; the trainer wrote only args.txt, log.csv, run identity files there), CPU, the
run's own .cmd from stageV8/cmds. Patches: checkpoint after construction; set_current_epoch / set_gumbel_tau / set_anchor_ss /
set_anchor_mix_alpha and the criterion epoch forced to E; first two training forwards (kwargs, outputs, RNG, buffers); criterion kwargs and
loss dict; grads at the first optimizer.step, stopped before stepping. `wdiag.py fidelity` then rebuilds the batch itself (rows found by
matching the recorded aug0 global vectors to cache rows), checks its kwargs equal the recorded ones, restores the RNG and compares.

| checkpoint | inputs | loss terms (72) | W | g_total (54 tensors) | buffers before / after view 2 (20 / 20) | outputs view 1 / 2 (49 / 49) | args diffs | pass |
|---|---|---|---|---|---|---|---|---|
| CPD Flickr e004 | identical | max abs 0 | 0 | 0 | 0 / 0 | 0 / 0 | none | yes |
| CPD COCO e044 | identical | 0 | 0 | 0 | 0 / 0 | 0 / 0 | none | yes |

All differences are exactly 0 (criterion: abs ≤ 1e-6 and rel ≤ 1e-5). Harness W: Flickr 2.359144, COCO 0.537833.
**First comparison failed and was fixed (recorded here):** the first Flickr comparison (tmux wdF_flickr, rc 3) failed on 2 view-1 output keys,
worst `codebooks` (max abs .174). Cause: wdiag cloned view-1 outputs after the view-2 forward, and some outputs alias live buffers that view 2's
EMA update changes in place. Fix: clone each view's outputs right after its forward. The harness record was not changed; the re-run
comparison and the COCO comparison (after the fix) pass with zero difference.

## Controls and mutants (§2.4-2, 3) — run_checks.sh final: FINAL PASS
| check | expected | observed |
|---|---|---|
| C0 λ_W = 0 (`--lambda_w_override 0`, Flickr e004 batch 0) | rc 0, g_W ≡ 0 in every group, no unused-path error | rc 0; every group ‖g_W‖ = 0; text_adapter slot 0 rel_norm NA (‖g_total‖ = 0) |
| M1 weighted W detached | check_reach fails | rc 1, "AssertionError: W reaches no visual_adapter parameter (frac 0.0) although lambda_W=0.15" |
| M2 one validation row in the batch | assert | rc 1, "AssertionError: validation rows in a diagnosis batch: [8]" |
| M3 plain tokens as view 1 | direct comparison fails | rc 3, input_mismatch f1.cached_visual_global / f1.cached_visual_tokens_raw; 21 of 72 loss terms and W differ |

## Check measurements on the two fidelity checkpoints (not the production table)
`checks/measure/cpd_{flickr_e004,coco_e044}.json` (8 batches each, ~2 s per batch). Advisory only: 8-batch mean W vs log.csv epoch mean —
Flickr 2.3726 / 2.3870 (ratio .994), COCO 0.5465 / 0.5452 (1.002); no ±20 % warning. Batch 0 readings (descriptive):
Flickr e004 visual_adapter rel_norm .118 (cos −.035), text adapters slots 1–4 .209 / .226 / .135 / .250; COCO e044 visual_adapter .043
(cos .013), text adapters .053 / .031 / .028 / .064; codon_heads and other: g_W = 0 (rel 0, cos NA).

## Commands
```
cd stageWD; export CUDA_VISIBLE_DEVICES="" GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 PYTHONHASHSEED=0
python wdiag.py manifest --out manifest.json
python wdiag.py batches --out_dir batches
GDNA_TMUX_STATE_DIR=…/stageV8/r7_checks/tmux tmux_run.sh wdF_flickr bash run_harness.sh flickr      # and wdF_coco … coco
bash run_checks.sh observe; bash run_checks.sh final
# production (NOT run; needs the supervision): for each manifest item
python wdiag.py measure --production --ckpt_dir <item> --epoch <e> --batches batches/<ds>.json --out out/prod/<arm>_<ds>_e<e>.json
```
Times: harness 8.5 s to the first step (24 s per tmux run incl. comparison); controls + mutants ~1 min; measure ~2 s per batch.

---

## Follow-up 2026-11-25 02:42 KST (audit_prefix_SR_WD_BB_followup_20261125.txt section 4: W1, W2, W3)

The production 112-run table is still **not run**. The "production (NOT run)" single-measure example in the Commands section above is
superseded by the launcher below. `wdiag.py` before this follow-up is kept as `wdiag.py.pre_followup_e9a63d09`.

### Files (sha256, first 16 hex)
| file | sha | status |
|---|---|---|
| wdiag.py | 462e2c8c11154eae | changed (W1, W3, no-clobber measure output) |
| tests_wd.py | 61ce2caf2e890ae8 | new: 22 fixtures (finite gate, NA, JSON writer, fidelity pass) |
| run_production.py | 0349d56fa0944539 | new: sequential production launcher (W2) |
| make_pins_wd.py | 9647eeda4478eb2e | new: writes PINS_WD.json |
| PINS_WD.json | c3cbb258089fa046 | new: 47 sources (4 stageWD tools + shared-tree files the measurement imports), manifest a2c6abe6, 3 batch files, 2 follow-up fidelity outputs, 14 expected items |
| make_mutants_v2.py | 519f99782e29381f | new: mutants M1–M7 under mutants_v2/ |
| run_checks_v2.sh | c048613b55ba1e20 | new: controls + mutant battery |
| mutant_markers_v2.json | 4a401325c24e14f4 | new: markers declared from the observe run |
| tests_launcher.sh | 4eae5da9327e798d | new: launcher tests L1–L6 |
| records/fixture_argsdiff_flickr_e004.pt | ed72b518d0c2057c | new: copy of the Flickr record with trainer lambda_wasserstein 0.15 → 0.3 |
| out/fidelity_cpd_flickr_e004_followup.json | 74c8593915057d7c | new: W3 re-check |
| out/fidelity_cpd_coco_e044_followup.json | b9646b26194c4937 | new: W3 re-check |

### W1 — finite gate
- `run_batch` fails with `NonFiniteError` when W or the total loss is non-finite, and when any g_W or g_total tensor holds a NaN / Inf.
  These checks run before any reach decision.
- Derived statistics pass `require_finite_stats`. The only allowed string is `NA`, and every NA carries an explicit
  `na_reason` (`norm_gtotal == 0`, `norm_gW == 0`, `norm_grest == 0`).
- `check_reach` re-checks finiteness before it reads the reach fraction.
- Every JSON is written with `allow_nan=False` (`dump_json`). Fidelity mismatches are stored as counted structural entries, not as Inf.
- `measure` refuses an existing `--out` and writes through a unique temp file plus a hard link, so it never overwrites.

### W3 — fidelity pass
- `fidelity_pass` now requires all five conditions:
  - no input mismatch
  - every comparison has n_fail 0
  - no gradient appears only in the harness
  - `args_diffs` is empty
  - `rows_in_opt_train` is True
- Re-checks with wdiag 462e2c8c on the existing harness records:

| checkpoint | pass | inputs | args_diffs | rows_in_opt_train | loss terms / W / g_total / buffers / outputs |
|---|---|---|---|---|---|
| CPD Flickr e004 | true | identical | {} | true | all max abs 0 (72 / 1 / 54 / 20+20 / 49+49) |
| CPD COCO e044 | true | identical | {} | true | all max abs 0 |

### Fixtures (tests_wd.py on the real wdiag.py: 22/22 as expected)
- **T0, clean batch.** Passes (visual_adapter frac 1.0).
- **T1–T8, non-finite values injected on the real path** (Flickr e004, opt_train batch 0). Each ends in `NonFiniteError` and never in a reported reach:
  - T1–T2: W NaN, W Inf
  - T3–T4: total NaN, total −Inf
  - T5–T6: one g_W element NaN / Inf
  - T7–T8: one g_total element NaN / Inf
- **T9a–c.** A NaN, an Inf, or a string other than NA in the readings is rejected.
- **T9d.** NA is accepted.
- **T10, explicit NA.** NA readings carry their reason.
- **T11a–b.** The JSON writer refuses NaN and Inf.
- **T12.** `fidelity_pass` is true when all five conditions hold, and false when any single one fails.

### Controls and mutants (run_checks_v2.sh final: FINAL PASS; outputs in checks/v2_final/)
| entry | result |
|---|---|
| C0 λ_W = 0 control | rc 0 |
| C1 measure with an existing --out | refused (rc 1), file byte-identical |
| C2 fixtures on the real code | rc 0 (22/22) |
| C3 args-diff fixture record → fidelity | pass false, args_diffs {lambda_wasserstein} ("ARGSDIFF CAUGHT") |
| M1 W detached | DETECTED: "W reaches no visual_adapter parameter (frac 0.0) although lambda_W=0.15" |
| M2 validation row in a batch | DETECTED: "validation rows in a diagnosis batch: [8]" |
| M3 plain tokens as view 1 | DETECTED: fidelity pass false, input mismatch on both view-1 tensors |
| M4 finite checks removed | DETECTED: 11/22 fixtures fail; T1–T8 report "no error; visual_adapter frac 1.0" (a NaN / Inf counted as reached) |
| M5 allow_nan left True | DETECTED: T11a / T11b "no error" |
| M6 args_diffs ignored | DETECTED: "ARGSDIFF NOT CAUGHT (pass True, …)" and unit T12 args_diffs "pass True" |
| M7 rows_in_opt_train ignored | DETECTED: unit T12 rows_in_opt_train "pass True" |

### W2 — sequential production launcher (run_production.py)

**Pre-flight.** Any failure gives rc 2; nothing is started or written.
- The launcher's own sha256 and every pinned source match PINS_WD.json.
- The manifest and batch files match their pins.
- Each fidelity output named in the pins matches its sha, has pass true, names the pinned wdiag.py, has empty args_diffs and rows_in_opt_train true.
- The manifest (arm, dataset, epoch) set equals the pinned 14.
- Each item is present, its model / args sha256 equals the manifest, and its runtime epoch equals the item epoch.
- The output directory does not exist.

**Run.**
- One subprocess per checkpoint, in manifest order: `timeout --kill-after=60 <timeout_s> wdiag.py measure --production …` (8 fixed batches).
- Each item's hashes are re-checked right before it starts.
- Each output is checked: it parses with NaN / Inf rejected, has 8 batches, and names the item's model sha and the pinned wdiag.py.
- The launcher stops at the first failure (rc 1); later items stay `not_run`. There is no retry.
- summary.json says `running`, then `complete`, `stopped_at_failure` or `interrupted`, with per-checkpoint rc, seconds and output sha256.

Launcher tests (`tests_launcher.sh` → `launcher_tests/run_20261125_023849/RESULT.json`, all PASS). Every test that could execute used a FAKE manifest of corrupt checkpoints. The real pins were used only with --dry_run.

| test | result |
|---|---|
| L1 dry-run on the real pins | rc 0; 14 commands printed; nothing written |
| L2 manifest with a nonexistent checkpoint path | pre-flight refusal rc 2; no output dir |
| L3 corrupt checkpoint first, second fake item after it | item 1 ran and failed (rc 1, UnpicklingError); launcher stopped rc 1; item 2 `not_run`; no output json; no retry |
| L4 existing output dir | refusal rc 2; the existing file is byte-identical; nothing added |
| L5 pinned wdiag.py sha mismatch | refusal rc 2 |
| L6 dry-run on the fake manifest | rc 0; 2 commands; nothing written |

**Production launch command (to run only after the supervision's confirmation).** Timeout 900 s per checkpoint; the check runs took about 2 s per batch.
```
cd /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD && \
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux \
/data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh wdP_production \
env CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 OMP_NUM_THREADS=8 PYTHONHASHSEED=0 \
/home/yschoi/.conda/envs/dna_hashing/bin/python /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD/run_production.py \
--pins /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD/PINS_WD.json \
--out_dir /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageWD/out/prod_W_20261125 --timeout_s 900
```
The pins include the shared-tree sources the measurement imports. If any of those files changes before the launch (for example backbone
edits), pre-flight refuses with rc 2, and PINS_WD.json has to be regenerated and re-checked. The shared tree must stay frozen while the
production run imports it.
