# TCSR package v1 — SR scoring of TC vs its matched v6 base, no training (2026-11-26)

**User order (received by 21:53 KST — logged at 21:53, verbatim):** "학습 없이 TC checkpoint 3개와 같은 시기 v6 base checkpoint 3개를 SR로 채점을 진행하자."

**Status.** Prepared and verified on synthetic / stub inputs only. No checkpoint has been read by the tools, and nothing has been extracted or scored. No training is involved anywhere.

## 1. What is compared

**TC.** `261028+…V6c1fK64apG0PSTC_N44_s42/43/44`, final checkpoint, epoch 44 (runtime record).

**BASE.** `261022+…V6c1fK64apG0PS_N44_s42/43/44`, `epoch_ckpt/e044`. This is the matched v6 base of TC.

**What differs between them.**
- The only setting that differs is `--cibhash_dynamic_tau_space raw → centered`: the caption similarity inside the per-pair dynamic temperature is computed after subtracting the per-slot mean.
- TC's args.txt also lists `anchor_ss_source image`, `cibhash_slot_negatives none`, `lambda_ground_distill 0.0`, `plan_distill_keep 1.0`, `plan_distill_select all` and `routing_space adapted`. These flags were added to the parser between 10-22 and 10-28 and are at their default (off) values.

**Limitation.** The two arms were trained six days apart from source snapshots that were never recorded (the first commit is 10-31). The comparison therefore includes any unrecorded code change from that period. It is not a pure single-flag effect.

**Earlier record of TC** (10-28, old metrics): S4 +.044 and mAP +.007, but scene −.20 and Code-to-Word AP −.003; it failed the adoption rule of that time. TC has never been scored with SR.

## 2. Positive control and references (manifest `tcsr_manifest.json` aa525694, 7 entries, in run order)

| entry | checkpoint (sha = the run's own runtime record) | reference | role |
|---|---|---|---|
| CTRL_s42 | CURRENT coco s42 e044, 27c73d2c… | attempt-2 SR code file f44f7eb0 and its sidecar legacy mAP@R .6260096562 | **gate**: the current tree must reproduce every array bitwise, and the legacy value within 1e-9 |
| BASE_s42 | 3d6c506b… | 10-30 stored BIOG mid-eval .58957 | reported only |
| TC_s42 | 20fe35b8… | none | historical NA |
| BASE_s43 | 47e4cb8e… | .58868 | reported only |
| TC_s43 | 67d94266… | none | historical NA |
| BASE_s44 | c05ac00b… | .60212 | reported only |
| TC_s44 | 9cf3c12d… | none | historical NA |

**Why the BASE references are report-only.** The BASE records were written 10-30 21:37–21:41. After that, the BIOG projection (10-30 22:33) and the wrapper (10-31 01:44) were edited. So a mismatch would not show an identity error, and the comparison cannot be a gate.

**Why TC has no historical reference.** TC was scored on 10-28, before BIOG was adopted.

**Moved runs.** All runs were trained under `/home/yschoi/gdna_textdiag/result` and later moved to `/home/yschoi/GroundedDNA/result`. Paths are compared as "run folder + sub-path"; the identity is the sha.

## 3. Execution (`run_tcsr.sh` b8148ee9…; CPU only; stops at the first failure; no retry, no overwrite)

**Preflight.**
- PINS_TCSR.txt all match.
- The manifest sha equals the fixed value.
- `out/` is absent.

**Each of the 7 entries.**
1. `tcsr_check entry`. The checkpoint bytes must hash to both the manifest and the runtime record. The runtime, args, config and reference files must hash to the manifest. The runtime epoch must be 44, and the output must be absent.
2. The attempt-2 extraction command: BIOG wrapper → `sr_codes.py`, CPU, `GDNA_NUM_SEMANTIC_PARTS=5`. The only addition is `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, so no Hub metadata query is made; CTRL runs the same command, so this addition is covered by the gate.
3. `sr_score --compat`. CTRL also gets `--expect` set to the attempt-2 value.
4. `tcsr_check verify`, the gate:
   - wrapper mode BIOG;
   - device cpu;
   - same run / epoch dir;
   - same checkpoint sha;
   - epoch 44;
   - n 1000 / 9000;
   - legacy == compat within 1e-9;
   - every imported source pinned with an equal sha;
   - for CTRL, the attempt-2 reproduction as well.

**Scoring.** Three paired runs, `sr_score.py --dataset coco --codes TC_s=… --codes BASE_s=… --baseline BASE_s`, one per seed. The scorer is unchanged, and the bootstrap is 1000 resamples with seed 0.

**Table.** `tcsr_table.py` reads only the score and verify files and recomputes nothing.

**Post-run.** The pins are verified again (rc 12 if they changed), and the output cap of 200 MiB is checked.

**Limits.**
- Each extraction: 7,200 s timeout (as in attempt 2), 8 threads.
- Compat: 1,800 s. Each scoring run: 2,400 s.
- Expected total: about 25–35 min CPU. This is estimated from attempt 2 (21 extractions in 32 min) and the attempt-2 COCO scoring times.

**Command:** `GDNA_TMUX_STATE_DIR=…/stageV8/r7_checks/tmux tmux_run.sh sr_tcsr_coco_20261126 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcsr/run_tcsr.sh`

## 4. Pre-registered reading (fixed in `tcsr_table.py` before any score exists; descriptive, not an adoption gate)

**Per seed.** For each metric, TC − BASE with the scorer's paired bootstrap interval, uncorrected. The class comes from the exact interval ends: ▲ lower end > 0, ○ contains 0, ▼ upper end < 0. The metrics are:
- A-layer whole-code AP for O, O-p, A and L;
- B-layer own-slot AP for slot1/O, slot3/A and slot4/L.

**Own-slot pair metrics per arm.**
- E1 (= recall), precision and lift, plus U1 derived from the stored supports as (E − TP) / (J − S).
- There are point values only, because the scorer stores no interval for these. The sign of TC − BASE is reported per seed.

**Across seeds.**
- "Consistent increase" = ▲ in 3/3 seeds.
- "Consistent decrease" = ▼ in 3/3 seeds.
- Otherwise "mixed". For the pair metrics the same labels are applied to the signs.

**Scope of the reading.**
- COCO only, on the v6 base, not CURRENT.
- The validation queries × opt_train gallery are the same SR population as before. This is a reference evaluation, not a test split.
- A consistent result would only motivate proposing a pre-specified CURRENT arm, which would need its own approval. Neither "TC helps" nor "TC hurts" is claimed beyond these seeds and this population.

## 5. Verification (synthetic / stub)

- **Tests:** 36 passed (`tests/test_tcsr.py` 507400de…). Coverage:
  - entry checks: checkpoint, runtime record, epoch, file changes, references, unknown kind, output exists, manifest sha;
  - the moved-prefix path comparison;
  - every verify gate item failing on its own;
  - the CTRL arrays and legacy value;
  - BASE report-only (a difference does not gate);
  - TC two-way;
  - the table: classes, labels, the hand-checked U1, the population-check refusal, the existing-output refusal;
  - CLI rc.
- **Mutation:** 30/30 detected (`mutants_tcsr_run1.json` cf3bdfb6…, run on the current `tcsr_check.py` 0a769601 and `tcsr_table.py` dd2a90bc).
- **Fake runner:** 11/11 exit paths (rc 0 / 3 / 4 / 2 / 5 / 10 / 11 / 12 / 13 / 14 / post-run pin change 12). It uses a copy of the real runner with only `T=` and `MAN_SHA=` changed, with stub tools.

## 6. Pins

- `PINS_TCSR.txt` 80f5d728… (138 entries) and `PINS_TCSR.json` 00761370…. The earlier build before the offline-mode edit is kept as `_v0_*_superseded`.
- **Sources.** The attempt-2 traced extraction set (63), re-hashed now. Four of them changed since 11-25: config.py, dataloaders.py, model_siglip2.py and train_siglip2.py, all from the 11-25 D-b default-off application. The CTRL gate tests that extraction is unchanged by them. The set also includes the B0 v2 imported set, the SR tools and the wrapper / projection.
- **Data.** The attempt-2 data set (33, all unchanged since 11-25), plus each entry's checkpoint, args, runtime and config, plus the CTRL code file and sidecar, plus the BASE records.
- **Own files.** The stage's own nine files.

## 7. Execution request

Please clear one run of `run_tcsr.sh` as pinned:
- PINS_TCSR 80f5d728;
- manifest aa525694;
- runner b8148ee9;
- checker 0a769601;
- table dd2a90bc.
