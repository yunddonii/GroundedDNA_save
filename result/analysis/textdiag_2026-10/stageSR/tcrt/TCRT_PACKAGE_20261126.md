# TCRT package v1 — retrain v6 base (B26) and TC (TC26) on the current source, COCO seeds 42/43/44, then SR scoring (2026-11-26)

**User order** (logged 22:58 KST, verbatim): "TC 설정을 다시 학습하고 채점해보자."
**User choice** (AskUserQuestion, 23:0x): "TC + base 둘 다 (Recommended)".

**Supervision.** audit_TCSR_failure_TCRT_preparation_20261126 (41f9502c) accepted this direction and listed what this package must contain.

**Status.** This is the smoke submission. Nothing has trained, and no GPU has been used. Every check below ran on synthetic, stub or existing artifacts. TCSR stays closed as rc 5; its out/ and v2 frozen files are preserved, and the slim-TC repair R1/R2 is dropped.

## 1. What is compared, and how to name it

**Arms.**
- **B26** = the frozen 10-22 v6 base command (`stageV6/cmds_c1f/td1_coco_V6c1fK64apG0PS_N44_s<seed>.cmd`, sha-pinned in `gen_tcrt.py`) with only the tag changed.
- **TC26** = B26 + `--cibhash_dynamic_tau_space centered`, with its own tag.
- Both run on the current worktree source, with the same data, seed, schedule (`-e 60`, `--stop_after_epoch 44`, Sinkhorn horizon 45, lr horizon 60) and `--epoch_checkpoint_every 5`.
- The 10-28 TC command is exactly the 10-22 base command plus the same flag pair, apart from the tag. `gen_tcrt.py --check` verifies this.

**Parsed with the current parser.** `parse_pair.py` runs `config.Config.build_parser()` on all 7 commands without executing them; the full 449-key namespaces are in `static/parsed_args.json`.
- Per seed, B26 and TC26 differ in exactly `tag` and `cibhash_dynamic_tau_space` (raw → centered).
- Both arms parse: `cibhash_dynamic_tau` True, α 0.3, `skip_global` True, `cibhash_ntxent_source visual_token`, Gumbel off, `siglip_cos`, 5 slots, `stop_after_epoch` 44, `epoch_checkpoint_every` 5.
- The smoke differs from TC26 s42 in exactly `tag` and `stop_after_epoch`.

**Active path in both arms.**
- The per-slot CIBHash NT-Xent runs on the pre-VQ visual tokens, with a dynamic temperature on the local slots only (global skipped).
- B26 measures caption similarity in the raw space. TC26 measures it in the centered space: the raw caption feature minus that slot's whitening mean (`text_part_centered`).

**Wording.**
- B26 is **not** a CURRENT or CPD reproduction. Those flags are off in this command (no LT10W15, no Plan Detach).
- The retrain is **not** a reproduction of the October source. It is a matched comparison on the current code.
- Saving: `storage_entry_r7.py` installs `compact_save`, so the root (final) checkpoint and every epoch checkpoint omit the frozen CLIP backbone. Identity rests on each file's own bytes = its runtime sidecar = the manifest = the PIN.
- Content agreement of the root and the last epoch checkpoint is checked by `compact_save.check_equal` (same keys, bit-identical tensors). The two files are not required to share a serialization hash.
- Premise, recorded: the backbone is frozen and is the pretrained `openai/clip-vit-base-patch16` revision 57c21647 (pinned). Nothing slims or tidies a checkpoint in place after it is saved.

## 2. Smoke (this request): `run_tcrt.sh smoke <GPU>`

**What runs.** One real TC26 s42 cell, epochs 0–4 (`--stop_after_epoch 4`), through the round-7 entry and route (`/home/yschoi/GroundedDNA/result`), with `GDNA_NUM_SEMANTIC_PARTS=5` set in the environment before the interpreter starts. Timeout 3,600 s.

**Preflight.**
- `PINS_TCRT.txt` (all entries).
- `gen_tcrt.py --check`.
- `/home` has at least 20 GB free.
- The GPU is idle; a failed query refuses.
- No run dir for the tag exists in either result tree.
- `out/smoke` is absent.

**After the cell.**
1. `stageWD/fidelity_harness.py` (pinned, unchanged; the tool used in the W diagnosis) runs the REAL trainer on CPU from the smoke's `epoch_ckpt/e004`. It records the first training forward and the criterion call, then stops before any optimizer step. It writes only to a fresh route under `stageWD/harness_runs/`. Timeout 1,800 s.
2. `tau_evidence.py` reads that record. All of these must pass:
   - T1: the trainer's parsed args say `cibhash_dynamic_tau` True, α 0.3, space centered, skip_global True, source visual_token.
   - T2: the first training forward returned a finite `[B, 5, D]` `text_part_centered`. The loss reads exactly this key; when it is None, the loss silently falls back to the static temperature.
   - T3: the centered feature = the raw caption feature minus one vector per slot (row deviation ≤ 1e-5), and that offset is non-zero for the 4 local slots.
   - T4: `loss_cibhash_ntxent` is finite.
   - It also reports, without a gate, the per-slot multiplier 1 + α·cos at p1 / p50 / p99 in the centered and the raw space.
3. `check_tcrt.py smoke`:
   - runner rc 0; exactly one run dir in the main result layout and none in the worktree; the cell log names the route and has no Traceback;
   - args.txt compared as raw lines against the 10-22 base of the same seed: no reference key is missing, and every shared key is identical except the path, date, tag, stop and flag keys; keys added since 10-22 are listed;
   - explicit values;
   - log.csv epochs 0–4 in order, finite, with eval mAP@R at epoch 4;
   - root and e004: file bytes = their own runtime sha and epoch;
   - `check_equal(root, e004)`;
   - wall time between 10 and 3,600 s;
   - tau evidence pass, with the record inside `out/smoke`.
4. The pins are checked again; rc 12 if anything changed.

**Output.** `out/smoke/smoke_ok.json`, with the guard per 45-epoch cell = max(7,200, ⌈3 × 45 × wall / 5 / 600⌉ × 600) s.

**Exit codes.**

| rc | meaning |
|---|---|
| 2 | usage |
| 3 | pins |
| 4 | output or run dir exists |
| 5 | construction |
| 6 | disk |
| 7 | GPU busy or query failed |
| 10 | cell |
| 11 | checks |
| 12 | pins changed |
| 13 | harness |
| 14 | tau evidence |

**Command.** `GDNA_TMUX_STATE_DIR=…/stageV8/r7_checks/tmux tmux_run.sh tcrt_smoke_20261126 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrt/run_tcrt.sh smoke 0`

At 23:18 all six GPUs were idle; this is re-checked at launch.

**Expected time.** A 5-epoch COCO cell (the 10-28 TC cell took about 46 min for 45 epochs), plus the harness (8.6 s on the 11-25 CPD COCO record, plus start-up). Under 15 min in total (estimate).

**Space.** The smoke run dir is about 0.2 GB and the harness record about 0.34 GB.

## 3. Six cells (next request, after the smoke is reviewed): `run_tcrt.sh cells "G0 … G5"`

- **Launch rule.** Refused without `smoke_ok.json`, or when the guard falls outside 7,200–43,200 s. The 6 GPUs are checked idle (one cell each, no shared GPU) before any cell starts; if a GPU is busy or a run dir exists, zero cells start.
- **Cells.** B26 / TC26 × s42 / 43 / 44, run in parallel, with timeout = the smoke guard.
- **Checks.** `check_tcrt.py cells` applies the run checks above to every cell at stop 44, including all 9 epoch checkpoints e004–e044 against their own sidecars and `check_equal(root, e044)`. Per seed:
  - B26 and TC26 carry the same args keys, so every parser addition has the same value in both;
  - their args differ only in path, date and tag keys plus the flag.
- **Post-run.** The pins are checked again.
- **Space.** About 1.1 GB per run (root + 9 epoch checkpoints + `_cb` copies) ≈ 7 GB for the six (estimate; the smoke measures it). /home has 143 GB free.

## 4. Scoring plan (fixed now; a separate scoring package after the cells, built from the produced files)

**Primary endpoint: e044.**
- CTRL gate first: CURRENT s42 e044 must reproduce the attempt-2 SR code bitwise.
- Then 6 extractions (B26 and TC26 × 3 seeds) with the same SR population (1,000 validation queries × 9,000 opt_train gallery), the same `sr_codes` / `sr_score` and the same BIOG projection.
- 7 compat checks, then 3 paired scores (TC26 − B26 per seed, bootstrap 1,000, seed 0), then the table.
- Reported:
  - A-layer AP for O, O-p, A and L, plus B-layer own-slot AP;
  - own-slot E1, precision, lift and U1 from exact integer counts (the TCSR v2 table rules: NA vs invalid intervals; a higher U1 is not an improvement);
  - shared-meaning gains and unshared-collision changes read separately.
- SR labels are never used for training or for choosing a model.

**Epoch sensitivity (minimum, descriptive).**
- (a) The full 45-epoch training and validation curves already in each log.csv.
- (b) SR at the fixed epochs e004 and e019, in addition to e044: 12 extractions + 12 compat checks + 6 paired scores + 2 tables.
- No best-epoch selection, and no extra epoch, arm or tuning, whatever the result.

**Budget (CPU, sequential, 8 threads).**
- Primary: 7 extractions × about 2.2 min + scoring ≈ 25–35 min.
- Sensitivity: 12 × 2.2 min + scoring ≈ 35–45 min.
- These are estimates; the TCSR CTRL and BASE extractions took 2:10 and 1:55.

**Identity before the first extraction.**
- For every entry: file sha (hashed now) = runtime sidecar sha = manifest sha = PIN sha. Source and imports, args, epoch and output absence are also checked.
- All entries are checked before extraction 1. Any mismatch stops with 0 extractions.
- A synthetic fixture with a stale hash in a later entry must stop with zero extractions.
- The real-manifest static result is attached to that package.

**Limits.**
- This matched current-code comparison removes the historical source confound.
- It keeps the 3-seed, current-recipe, COCO-only scope and the exploratory-interval limits.
- The October TC failure gate stands.
- No CURRENT arm, B1, decay0, C1/LoRA or sweep is added.

## 5. Verification done (no training)

**Construction.** `gen_tcrt.py --check`: 20/20 PASS. `parse_pair.py`: all PASS (`static/parsed_args.json` c50d7a6d).

**Checker replay on real runs.** `check_tcrt.check_run`, offline:
- The 10-22 base s42 run, checked as B26: 28/28 PASS.
- The 10-28 TC s42 run, checked as TC26: it fails exactly the 10 checkpoint checks (its root was slimmed on 11-24 and its epoch dirs were deleted). Everything else passes.
- The base run checked as TC26: it fails only the flag value.

**Content equality on a real compact-saved run.** CPD COCO s42 (11-24): root and e044 each equal their own sidecar sha, and `check_equal` is True.

**tau evidence on a real record.** `tau_evidence.py` on the 11-24 CPD COCO harness record (raw space):
- It fails exactly the space check; T2–T4 pass.
- Multiplier p1–p99: raw about 1.12–1.30; centered about 0.87–1.30.

**Tests.** 55 passed (`tests/test_tcrt.py` c6eafefe, `tests/test_tau_evidence.py` 93e92932).

**Mutation.** Run 3 detected 32/34 (`mutants_tcrt_run3.json` 5e9380c6).
- Run 1 is kept as `mutants_tcrt_run1_baseline_failed_relative_TD.json`: the baseline failed because the stage path was relative. It is now absolute.
- Run 2 missed M20 and M22. Content-only and arm-pair-only tests were added, and run 3 detected both.
- Documented redundant guards:
  - M19: a missing arm already fails "exactly one run dir".
  - M29: a missing or bad centered tensor already fails through the T3 branch.

**Fake runner.** 26/26 exit paths (`tests/fake_runner_check.sh` f146037a). This includes zero cells started when a GPU is busy or a run dir exists, and one failing cell → rc 10.

## 6. Pins and hashes

`PINS_TCRT.txt` a76048e7 (122 entries).
- **Sources (77).** The 76 trainer, entry, `compact_save` and scorer sources pinned for VTB2 on this tree, re-hashed (all unchanged since VTB2), plus `stageWD/fidelity_harness.py`.
- **Data (27).** The 6 old commands, the 3 reference args.txt, the COCO cache files except the three 6 GB `visual_tokens` arrays (as in earlier training pins), and the CLIP snapshot.
- **Own (18).**

**File hashes.**

| file | sha256 (first 8) |
|---|---|
| `run_tcrt.sh` | c0e8305c |
| `gen_tcrt.py` | 663acd1d |
| `check_tcrt.py` | db7fefd0 |
| `tau_evidence.py` | 191de7b2 |
| `parse_pair.py` | 7d0d7f8c |
| `make_tcrt_pins.sh` | 725c86e7 |

## 7. Request

Please give technical clearance for ONE smoke: `run_tcrt.sh smoke 0` in tmux `tcrt_smoke_20261126`, pinned as above.
- The six cells and the scoring package follow only after the smoke is reviewed.
- No pinned shared source is changed until the chain ends. If one must change, the reason and its impact are reported first.
