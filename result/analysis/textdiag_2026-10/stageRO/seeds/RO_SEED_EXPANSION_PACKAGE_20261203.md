# CPD + RO seed-expansion package: training (seeds/) + scoring (score_seeds/)

Written 2026-12-03 12:25 KST (time from `date`). Prepared only. Nothing has been launched or trained, no arm value exists, and none was
read. The release comes later, after the user's item 1 (the official test of CPD + RO) is complete.

**Scope, fixed by supervision:**
- CPD + RO (CPDXBRO), validation only, seeds 43 and 44, on COCO, NUS and Flickr: 6 arm cells.
- Each cell is paired only with its matched own base, CPDXB (TCX BASE) of the same seed. Those base runs already exist.
- P (COCO e044, NUS / Flickr e009) and L (e059) are fixed. The roscore definitions are unchanged.
- No CURRENT + RO, no TSOT, no tuning from any test result. Seed 42 is not re-scored; its existing scoring (`stageRO/score`) is kept.

## 1. Training package (`stageRO/seeds/`)
| file | sha256 (8) | what |
|---|---|---|
| gen_ro_seed_cmds.py | 3bd8b906 | copy of gen_ro_tsot_cmds.py (bcaea606); diff `gen_ro_seed_cmds_vs_gen_ro_tsot_cmds.diff` 717f7377 (362 lines) |
| cmdgen_seeds_20261203/RO_SEED_CMD_MANIFEST.json | 32394330 | 6 cells, their checks and lineage |
| cmdgen_seeds_20261203/cmds/*.cmd | coco s43 13904726, s44 9809af7c; nus s43 e4251c5e, s44 2a51eba5; flickr s43 6dab8adb, s44 6e58b1e6 | the 6 commands |
| run_ro_seed_lane.sh | 3019206b | copy of run_ro_lane.sh (d1189734); diff 2bcd94ad (29 lines). Only the command directory, the lane directory and the exec manifest path changed; the cell execution line is byte-identical (tested) |
| build_seed_exec_manifest.py / SEED_EXEC_MANIFEST.json | 0fdf10b5 / 246f1758 | the s42 RO_EXEC_MANIFEST file set (32c2de0c), re-hashed now and all unchanged, with run_ro_lane.sh replaced by run_ro_seed_lane.sh, plus the 6 cmd files and the cmd manifest: 48 files, verify OK |
| launch_seed_lanes.sh | 2aa0e2bc | GPU-agnostic launcher; `--dry-run` prints the plan and starts nothing |
| tests/test_seed_training.py | 32946f39 | 16 focused tests |

**How the commands were made.** Each command is its own seed-matched base command with exactly two changes:
- the tag: `…CPDXB_N59_s<seed>` -> `…CPDXBRO_N59_s<seed>`;
- `--free_router_readout per_slot_lowrank --free_router_readout_rank 192` appended.

The base commands are `stageTCX/cmds/td1_<ds>_<recipe>CPDXB_N59_s{43,44}.cmd`. Their shas equal the G-reuse lineage record
(18f533c4): coco c7823ced / 07ebeb28, nus 913dd325 / 4f2ac4da, flickr 7eaf3f58 / b5967910 (s43 / s44). Token diff, for example nus s43:
```
 --tag
-td1_nus_V6fK64apG0PSCPDXB_N59_s43
+td1_nus_V6fK64apG0PSCPDXBRO_N59_s43
@@ -137 +137,5 @@
 --routing_plan_detach_pool
+--free_router_readout
+per_slot_lowrank
+--free_router_readout_rank
+192
```

**Checks in the generator (rc 0):**
- Token ops for every cell are exactly [replace tag, insert the 4 RO tokens].
- The parsed-args diff is exactly {free_router_readout shared -> per_slot_lowrank, tag}.
- The s42 RO command actually run differs from its s42 base in exactly the same way, once the seed in the tag is normalised. This is recomputed
  from the files; the s42 command manifest is 069eff52.
- Each seed's base command differs from the s42 base only in `--tag` and `--random_seed`.
- `random_seed` = the seed and `stop_after_epoch` 59.
- Every arm and base argv passes the trainer's 13 startup validators (main() order) of the SHARED applied tree. Its config / model / train
  shas were checked before and after the import: 9d1600ba / ff5c9613 / b7122519. No bytecode was written.
- No arm run directory exists yet.
- Negative controls, 4 of 4 refused: RO with `--free_router none` (by the validators); one extra changed token; the rank flag missing; the
  arm command checked against the other seed's base.
- The base run directories and their epoch checkpoints at P and L are pinned per cell.

**Smoke needed? No.** The launcher path is unchanged from the s42 lanes:
- the lane runner's cell execution line is byte-identical;
- the training entry (`stageV8/storage_entry_r7.py` f031d32b) and the 37 tree files have the same shas as in the s42 exec manifest;
- only directories differ (diff above).

**Lane scheme and GPU plan:**
- Command: `launch_seed_lanes.sh GPU_LIST`. It checks:
  - the applied tree shas and SEED_EXEC_MANIFEST;
  - that no seed lane, tmux record, tmux session or arm run directory exists yet;
  - that every listed GPU is idle: no compute process, memory.used ≤ 100 MiB, and no live kernel GPU lease (`lslocks`, read only; a
    lease is never taken).
- Plan: k = min(#GPUs, 6) lanes. Cells are ordered by their s42 measured times (nus 3421 s, coco 3269 s, flickr 1702 s, CPDXBRO in
  `lanes/*.status`) and each goes to the least-loaded lane.
- Each lane is one tmux session (local wrapper) running run_ro_seed_lane.sh. Cells run once each with no retry. The exec manifest is checked
  at lane start and end.
- Timeouts are the s42 RO cell timeouts: coco / nus 9000 s, flickr 4500 s, i.e. 2.6-2.8 x measured. The lane outer timeout is the sum
  + 500 s (s42 rule).
- Today's dry run on GPUs 2,3,4,5 (0 and 1 are busy with the refit / official run) gives 4 lanes:
  - nus s43 (9500 s);
  - nus s44 (9500 s);
  - coco s43 + flickr s43 (14000 s);
  - coco s44 + flickr s44 (14000 s).
  GPUs 0 and 2 are refused, because GPU 0 is busy.
- Estimated wall time: about 57 min with 6 GPUs, about 83 min with 4. This is from s42 measured times under a 6-lane load, not measured
  for these seeds.

## 2. Scoring package (`stageRO/score_seeds/`): roscore extended to seeds 43 / 44
| file | sha256 (8) | basis / diff |
|---|---|---|
| ro_seed_manifest.py | 17efd606 | copy of ro_manifest.py (251598ab); diff 256 lines: roster = CPDXB only, RO only, seeds 43 / 44; `--template` (now) and `--out` (after training) |
| RO_SEED_MANIFEST_TEMPLATE.json | 403f3c45 | 12 base-control entries filled + 12 pending arm entries |
| ro_seed_check.py | 218171f2 | copy of ro_check.py (a8e53d4c); diff 95 lines: own base looked up by (dataset, SEED, epoch, base); a `template` command |
| ro_seed_table.py | ce2323b9 | copy of ro_table.py (40c54ed4); diff 59 lines: RO only, `--seed` in every name, the table records its seed |
| ro_seed_verdict.py | 846d03e8 | copy of ro_verdict.py (9718bda3); diff 78 lines: RO only, one verdict per seed, tables must carry that seed; R2 binding, 2-of-3 rule and wording unchanged |
| ro_seed_summary.py | 739a309b | new: 3-seed summary from the s42 verdict + s43 + s44 (section 4) |
| run_roscore_seeds.sh | f7ea4169 (MAN_SHA placeholder until the manifest exists) | copy of run_roscore.sh (956b7f5e); diff 246 lines: six streams (dataset x seed), the same command lines and the same exact-list checks (2 BASE + 2 ARMS rows per stream), per-seed verdicts, then the summary |
| make_roscore_seed_pins.py | 497f225f | copy of make_roscore_pins.py (e4d80343); diff 103 lines: seed paths and own files; also pins the s42 verdict file, the seed cmd / exec manifests, the cmd files and the lane status files; REFUSES while the summary rule is undesignated |
| ro_primary.py / ro_mech.py / t2_near.py | e66a9af4 / 5ca58bcc / 3b356dc6 | unchanged copies (empty diffs) |
| closure/roscore_seed_tool_closure.py | cfcd40c3 | copy (diff 25 lines): the seed tool list |
| tests/test_roscore_seeds.py | e2163ab1 | 21 focused tests |

**Manifest (24 entries after training).** For each dataset x seed x endpoint there are two entries:
- The base reproduction control CPDXB_<ds>_s<seed>_e<ep>. It is re-extracted on the current tree and gated bit-identical to the T2CT stored
  code CPDB_<ds>_s<seed> (T2CT out/codes; sha recorded in the T2CT sidecar `npz_sha256`; T2CT verify record passed). Legacy mAP@R must
  match the stored compat value within 1e-9. A failure stops that (dataset, seed) stream, so that seed is NOT ESTABLISHED.
- The arm extraction CPDXBRO_<ds>_s<seed>_e<ep>, with flags and an args-diff rule identical to s42 CPDXBRO. The CPDXB codon_input_mix
  exception is included.

The template holds the 12 base entries now. Their base checkpoint shas equal the ones the training package pinned (tested).

Primary, guards, mechanism, NA rules and the R2-binding per-seed verdict are exactly as in roscore.

**Steps after training (in order; nothing before the 6 lanes end with rc 0):**
1. `ro_seed_manifest.py --out ro_seed_manifest.json` (it refuses until all 6 runs exist).
2. Supervision sets `BINDING_SUMMARY` in ro_seed_summary.py (section 4).
3. Fill `MAN_SHA` in run_roscore_seeds.sh.
4. Regenerate the diffs.
5. Run `make_roscore_seed_pins.py`.
6. Checks: PIN verify; `ro_seed_check.py static` (24/24); the closure check; the focused tests.
7. Launch the scoring.

## 3. Verification (real results)
| check | result |
|---|---|
| generator | rc 0: 6 cells, all the same as s42, negatives 4/4 refused; shared tree unchanged before and after; no bytecode written |
| exec manifest | built from the unchanged s42 set; verify `OK files=48` |
| launcher dry run (real nvidia-smi, read only) | GPUs 2,3,4,5: plan above, nothing started. GPU list 0,2: refused (GPU 0 has a compute process, 2671 MiB) |
| seed manifest | template written (12 + 12). `ro_seed_check.py template`: 24/24 ok. `--out` correctly refuses ("arm run does not exist yet") |
| tests | training 16 passed; scoring 21 passed. Run sequentially, basetemp under the scratchpad, deleted afterwards |
| ↳ covered | <ul><li>exact token diffs, s42 identity, base-vs-s42 base, recomputed from the files independently;</li><li>lane-runner diff limited to paths;</li><li>exec manifest = s42 set + 8 seed files;</li><li>launcher plan for 1-6 GPUs: every cell once, lane timeouts, refusals (busy, memory, lease, duplicate, unknown, existing arm dir, bad usage);</li><li>template lineage vs the training pins;</li><li>seed-matched own-base check;</li><li>seed stream lists: normal order; zero calls for another seed's rows, partial lists, an extra TSOT row, generator rc ≠ 0, wrong endpoints; failed base control means no arm call;</li><li>template rows pass the runner's exact list check;</li><li>a failed seed stream gives no verdict for that seed and no summary (exit 20);</li><li>every python call is under a timeout;</li><li>seed table + verdict whole path on record files; another seed's table is refused;</li><li>summary rules and refusals;</li><li>the PIN builder refuses while the rule is undesignated and writes nothing.</li></ul> |
| mutants (new seed wiring, scratch copies) | **8/8 detected**, both positive controls ok (6.6 s): seed-matched own base, seed list check, summary count, summary seed check, verdict seed check, summary gate, launcher idle check, launcher arm-dir check (`verification/SEED_MUTANTS_20261203.json` 66b049f0) |
| found during development | the launcher's arm-dir check used `ls` on two globs. That returns nonzero whenever one glob is empty, so an existing s43 dir was not refused. A test caught it; fixed with a per-pattern test |
| closure pre-check against the s42 PIN | all 10 tool processes import with rc 0. The only project files not in the s42 PIN are the seed copies themselves (the real check runs after the seed PIN) |
| not done | no training, no extraction, no GPU use, no scoring run |

## 4. Open points for supervision
1. **The 3-seed summary rule. Decide before any seed value is read.** The PIN builder refuses until it is set.
   - Options: "3of3" (candidate under the binding R2 reading in all three seeds), "2of3", or "PERSEED" (per-seed verdicts only, no summary rule).
   - Proposed: **3of3**. It is the existing pre-registered seed-consistency practice ("up3" in PREREGISTRATION_TCX / T2CT §5;
     "3/3 seeds" in PREREGISTRATION_CS §6). The "2of3" form is new for seeds.
   - Both readings are always written as descriptive. There is no pooled test or estimate, P and L stay separate, and no seed is selected.
2. **The s42 seed enters the summary through its existing verdict file.** That file is `stageRO/score/out/RO_VERDICT_CPDXB.json`; it was not
   opened here. The summary requires its binding-R2 structure, which the reviewed ro_verdict 9718bda3 writes. If the file lacks that
   structure, the summary refuses (exit 16). Its sha is pinned at PIN time.
3. **Release conditions for training:**
   - which GPUs: the launcher takes any idle subset;
   - whether all 6 must start together: the plan already spreads them over the GPUs given;
   - the user's item-1 gate.
4. **The same whole-unit NOT ESTABLISHED rule applies per seed.** A failed base control or mechanism stream removes that seed's verdict, and
   then the summary is not made. Partial artifacts are kept. A technical failure is not a scientific failure.

## 5. Launch commands (NOT run)
- Training, after release:
  1. `bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/seeds/launch_seed_lanes.sh <IDLE_GPU_LIST> --dry-run`, to check the plan;
  2. then the same command without `--dry-run`, for example `… launch_seed_lanes.sh 2,3,4,5`.
- Scoring, after the 6 lanes end with rc 0 and the steps in section 2:
```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/tmux bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh roscore_seeds_<YYYYMMDD> timeout --kill-after=120 10800 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/score_seeds/run_roscore_seeds.sh
```
  Estimate (not measured): about 15-20 min. Each stream does 4 extractions, 2 scorings and 4 mechanism readouts; the s42 run (6 / 4 / 6 per
  stream) took 1475 s.

## 6. Disclosure
Read:
- the s42 cmd files and cmd manifest, TCX base command files, the G-reuse manifest;
- base run args.txt; base checkpoint / runtime / log.csv / config bytes (hashed);
- the T2CT manifest and the stored base code sidecar / compat / verify records (identity fields);
- s42 lane `.status` files (timestamps, rc);
- the roscore tmux `.status` (rc only);
- nvidia-smi and lslocks output.

Not opened: any arm run file, the s42 scoring outputs (`stageRO/score/out`), any official or test data.

No shared source and no pinned file was edited. The dry run created only the empty directory `stageRO/seeds/tmux`.
