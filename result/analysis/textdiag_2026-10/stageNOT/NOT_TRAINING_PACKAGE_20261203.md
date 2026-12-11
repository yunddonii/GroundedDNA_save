# NOT training package (Part A), 2026-12-03

Status: BUILT AND TESTED. Only a labelled one-cell smoke ran (section 7). The 18-cell training run has NOT been launched.

## 1. Purpose

User order 2026-12-03: "DNA24·PRIMO 공식 test 3 seed 진행해줘".
DNA24-15 (method `bee2018`) and PRIMO-15 (method `bee2021`, a frozen-predictor length-transfer adaptation) get three seeds (42, 43, 44)
on MSCOCO, NUS-WIDE and Flickr25K at 15 nt, so that they can enter the paper's official test table next to the 11-09 rows.

This package does the TRAINING half only:
- stage 1 (train / validation split, pick E*) for seeds 43 and 44;
- a full-train refit (no validation split) at each cell's E* for all 18 cells;
- one bound endpoint record per refit.

No official test or database list is opened. The refit stops after its final checkpoint, before the trainer builds any test or
database dataset. The official encode / score stage is a separate package: `official/NOT_OFFICIAL_PACKAGE_20261203.md`.

## 2. What runs, per cell

`run_not_lanes.sh` runs one worker per GPU; each worker runs its cells in order.

| step | seed 43 / 44 | seed 42 |
|---|---|---|
| stage 1 | `gdna_native_dev` trainer (unmodified, the one that ran seed 42) with the sealed driver's stage-1 argv (`not_argv.py stage1` = `run_native_dna_p0._training_command`); then `selection.json` must exist (rc 3), then the frozen audit `native_select_audit.py --seed S` (= the driver's `_verify_selection`) | `not_reuse_check.py verify`: today's seed-42 stage 1 is re-checked against `S42_REUSE_20261203.json`; nothing is retrained (rc 12 on any difference) |
| E* | read from the audit / reuse record | same |
| refit | `gdna_native_off_dev` trainer, the driver's refit argv (`epochs = eval_period = E*+1`, `val_split_ratio 0`, extract flags) plus `--stop_before_test` (`not_argv.py refit`; the argv must end with the flag, else rc 14) | same |
| bind | `not_bind_endpoint.py` -> `endpoints/<tag>.json` (gates B1-B5, rc 13) | same |
| imports | `not_check_imports.py` over every step's `not_run_traced.py` record (rc 11 on an unlisted / changed / foreign module, any open of an official list or of /data, or a failed step) | same |

Every python call uses `-B`. Every child runs under `not_run_traced.py`, whose audit hook records `official_opens` (the six
setting1 `test.txt` / `database.txt`) and `data_opens` (anything under /data).

## 3. Seed-42 stage-1 reuse decision: REUSE all six

Record: `S42_REUSE_20261203.json` (tool `not_reuse_check.py`). For each of the six seed-42 cells, all of these hold:
- R1: the stored selection audit exists;
- R2: the driver's `_verify_selection`, run now, equals the stored audit;
- R3: the stage-1 config has no key difference from what a fresh run would use (resolved outputs listed);
- R4: the train / validation split equals a fresh split (`val_split_seed 42`);
- R5: the source identity (trainer, driver, caches) is unchanged, and the cache inputs are older than the stage-1 config;
- the recorded trainer argv equals the driver's `--dry-run` argv.

Note: seed-42 bee2018 MSCOCO stage 1 is the Amendment-2 recovery (from scratch, same argv, 70 min limit) of the lane-5 attempt that
ended rc 124. The timed-out attempt is never used.

E* (seed 42): bee2018 Flickr 44, NUS 64, COCO 64; bee2021 Flickr 99, NUS 99, COCO 89.

## 4. How the refit stops before test, and the bit-identity evidence

Smallest default-off change, made in a NEW frozen copy (`/home/yschoi/gdna_native_off_dev`, built by `make_off_dev.py`, recorded by
`record_off_dev_edit.py` in `EDIT_RECORD.json`, diff `TRAINER_STOP_FLAG.diff`, 9 lines added, 0 removed; the 20 other copied files
are verified unedited). `gdna_native_dev` is not edited.

- `--stop_before_test` uses `argparse.SUPPRESS`: when not given it is absent from `vars(args)`, `config.json` and the checkpoint config.
- When given, the trainer returns 0 after the training loop of a run without a validation split, just before `_make_dataset(args, "test")`.
  With `--weights` it raises.
- Trainer sha256: dev `ebd4dd98…`, off_dev `ad76118e6826bf95…`.

Evidence `BITID_STOP_FLAG_20261203.json` (`bitid_stop_flag.py`; synthetic fixture, CPU, seed 43; both methods): pass.
- A vs B (dev twice): byte-identical outputs (determinism).
- A (dev) vs C (off_dev, flag off), refit: all 11 files byte-identical (config, checkpoint, evaluation, every extract, log without seconds); same stdout.
- A1 vs C1, stage 1 with the flag off: all 8 files byte-identical (config, checkpoints, val evals, selection, val split).
- D (flag on): only `config.json`, `epoch_NNN.pth`, `log.csv`.
  - No test outputs. The lists were absent during the run.
  - The checkpoint's model and optimizer state and its epoch equal A's. The config equals A's except for the flag.
  - stdout is A's training part plus the stop line.
- A negative control (a deliberately different run) fails the comparison, as it should.
- `BITID_STOP_FLAG_20261203_v1_c1ec2073_superseded_harness_arg.json` is an earlier run superseded after a harness-argument fix; kept for the record.
- Caveat, found later on 2026-12-03 by `official/tests/test_not_encode.py`: a CPU refit on this kind of synthetic fixture (bee2018, E*=0) is
  NOT always deterministic.
  - In 3 of 23 runs, two runs with the same argv gave different weights (epoch-0 loss 0.26200 vs 0.26109; max abs weight diff 0.197).
  - The flag cannot cause this, because the training path is the same code. A re-run of `bitid_stop_flag.py` can therefore fail for that reason.
  - The byte-identical result above is an observed passing run. It is not a guarantee that every pair of runs is identical.
  - Real GPU runs were not tested for run-to-run determinism. Nothing in this package depends on it: each cell is trained once, and its own checkpoint is bound.

## 5. Argv equality with the sealed driver

`ARGV_DRYRUN_DIFF_20261203.json` (`not_argv.py`): 18/18 pass. Each stage-1 and refit argv equals the sealed driver
`run_native_dna_p0.py --dry-run` output; only the value after `--out` may differ. The dry run ran in bubblewrap, with the six setting1
lists masked by empty read-only files and /data and /tmp private. The refit argv adds exactly one token, `--stop_before_test`, at the end.

## 6. Endpoint binding (`not_bind_endpoint.py`)

- B1: method, dataset and seed match. The selection kind is the sealed E* (a smoke is accepted only as `smoke_short_grid_not_estar` with its horizon).
- B2: the driver's `_verify_common_config` passes on the refit config, and `stop_before_test` is true.
- B3: the refit directory holds exactly `epoch_{E*}.pth`, with no test/database outputs, and log rows 0..E*.
- B4: the checkpoint epoch is E*, its config equals `config.json`, and it strict-loads into the frozen trainer's model.
- B5: the refit trace shows the off_dev trainer, exit 0, no official or /data opens, and argv equal to `not_argv.py refit`.

Output: `endpoints/<tag>.json` with the checkpoint path and sha256, epoch, effective args, source identity and blockers.
`blockers` keeps `primo` for bee2021 (label: length-transfer adaptation) and `smoke` for a smoke.

## 7. Tests, mutants, smoke

Focused pytest, one file at a time, `-p no:cacheprovider`, basetemp in the scratchpad (deleted after):
- `tests/test_not_bind_endpoint.py`: 34 passed. This includes a real off_dev refit on a synthetic fixture (bee2018, E*=0, CPU, via `not_argv.refit_argv`), the positive case, and refusals for B1-B5 and main.
- `tests/test_run_not_lanes.py`: 27 passed. It uses a fake nvidia-smi / df on PATH.
  - Real-script refusals: 19 parametrized cases; ROOT exists gives 6; manifest mismatch gives 7.
  - A copy with only PY (a shim) and MANIFEST changed covers:
    - child rc 37 is propagated;
    - lane-order exit 12 / 41;
    - a 1-minute timeout gives 124;
    - SIGTERM gives 124 with an interrupted status;
    - a start manifest mismatch gives 7;
    - a missing `selection.json` gives 3.

Mutation battery `not_mutation_battery.py bind`. Each mutant is one weakened copy in the scratchpad; the copy must make pytest fail.
- `MUTATION_BIND_20261203.json`: 15/15 detected, baseline 34 passed.
- `MUTATION_BIND_FINAL_20261203.json`: re-run with the final battery file (battery sha af823e5e…; it gained the Part B suites after the first record): 15/15 detected, baseline 34 passed.

Final re-run of both test files on the final tree (17:23-17:28 KST): `tests/test_not_bind_endpoint.py` 34 passed; `tests/test_run_not_lanes.py` 27 passed.

Executed-code manifest `NOT_EXEC_MANIFEST.json` (`build_not_exec_manifest.py`), sha256
`db74170c0c5086a4ec1d88cba3402a3d11cd748f556091a50db12957491bc042`.
- 60 files from traced runs of every tool, plus explicit files: the lane script, tracer, checker, S42 record, PRIMO predictor, off_dev records, and the three caches' meta / image_ids / visual_global.
- Re-verified 60/60 after all later edits; no file it lists was changed.

Smoke, one cell, 2026-12-03 16:32:32-16:35:19 KST, GPU 3 (idle at the check):
```
mkdir -p /home/yschoi/gdna_native_runs/not_tmux_state && GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_native_runs/not_tmux_state /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh not_smoke_b21_fl_s43 env NOT_TIMEOUTS='bee2018=130m/140m bee2021=170m/180m' bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageNOT/run_not_lanes.sh /home/yschoi/gdna_native_runs/not_smoke_20261203/bee2021_flickr25k_s43_e10 10 db74170c0c5086a4ec1d88cba3402a3d11cd748f556091a50db12957491bc042 3=bee2021:Flickr25k:43
```
Result:
- rc 0 in 167 s; manifest start / end OK (60/60).
- imports OK (4 records, 40 modules checked; no official or /data opens; no failed step).
- Smoke grid E* = 9. The refit dir holds only `config.json`, `epoch_009.pth`, `log.csv`.
- Endpoint `bee2021_flickr25k_s43.json`: checkpoint sha `b4a4f34e…`, `is_smoke` true, blockers `primo` and `smoke`.
- Median epoch time: stage 1 9.02 s, refit 5.29 s.
- Outputs: `/home/yschoi/gdna_native_runs/not_smoke_20261203/bee2021_flickr25k_s43_e10`. Labelled smoke; never an official endpoint.

## 8. Launch command for the 18 cells (not run)

```
mkdir -p /home/yschoi/gdna_native_runs/not_tmux_state && GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_native_runs/not_tmux_state /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh not_train_3seed env NOT_TIMEOUTS='bee2018=130m/140m bee2021=170m/180m' bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageNOT/run_not_lanes.sh /home/yschoi/gdna_native_runs/not_official_train_20261203 - db74170c0c5086a4ec1d88cba3402a3d11cd748f556091a50db12957491bc042 3=bee2021:MSCOCO:43,bee2021:NUSWIDE:44,bee2018:NUSWIDE:43,bee2021:NUSWIDE:42,bee2018:NUSWIDE:42,bee2018:Flickr25k:42 4=bee2021:MSCOCO:44,bee2021:Flickr25k:43,bee2018:NUSWIDE:44,bee2021:Flickr25k:42,bee2018:Flickr25k:43,bee2018:MSCOCO:42 5=bee2021:NUSWIDE:43,bee2021:Flickr25k:44,bee2018:MSCOCO:43,bee2018:MSCOCO:44,bee2021:MSCOCO:42,bee2018:Flickr25k:44
```
Before launching:
- run `nvidia-smi` (the runner also refuses a busy GPU with rc 15);
- check that `/` has at least 22 GiB free (the runner refuses below that with rc 16);
- confirm that `/home/yschoi/gdna_native_runs/not_official_train_20261203` does not exist (rc 6).

Afterwards, check `logs/run.status` for `run done rc=0` and `exec_manifest_end=OK`, and `records/cells.jsonl` for 18 rows with rc 0.
The official stage's manifest builder refuses anything else.

## 9. Time and disk estimates (`plan_not_launch.py`)

Per-step timeouts come from the seed-42 logs (`log.csv` "seconds" is cumulative). Each limit is at least 3x the worst measured time.
- bee2018: worst stage 1 2544 s gives a 130 min limit; worst epoch 40.2 s x 65 epochs gives a 140 min refit limit.
- bee2021: worst stage 1 3210 s gives 170 min; worst epoch 34.9 s x 100 epochs gives 180 min.

Wall time:
- 3 lanes on GPUs 3-5 (LPT-balanced): about 3.0 h (lanes 2.94 / 2.97 / 2.98 h).
- 6 lanes on GPUs 0-5: estimated 4.3 h at the step times measured with 6 concurrent cells. Training here is bound by CPU contention, so adding GPUs 0-2 makes it slower, not faster.
- Recommendation: the 3-lane command above, keeping the seed-42 environment (no thread caps).
- GPUs 0-2 were observed idle at 16:48 KST (earlier than the 16:40 estimate given for the CURRENT refit); this does not change the recommendation.

Disk: about 0.3 GB for 12 stage-1 dirs, 18 refit dirs, logs and records (/ had 28 GB free at 16:48).

## 10. Limits

- Smoke coverage: bee2021 Flickr seed 43 only, with a 10-epoch grid. No bee2018 cell or MSCOCO / NUS cell ran through the lane runner at full length.
  - bee2018 refit binding is covered by the synthetic real-trainer test.
- The stop flag lives in a copy (`gdna_native_off_dev`), not in the sealed tree. Bit-identity with the flag off is shown on a synthetic fixture, not on real data.
- PRIMO-15 is a length-transfer adaptation (frozen yield predictor fitted at another length); the endpoint carries that blocker label.
- Seeds 43 / 44 E* are selected by the same sealed audit as seed 42; nothing is chosen by hand.

## 11. Files and sha256

Listed in the appendix written at package close (sha256sum of every file in stageNOT/ and stageNOT/tests/).

## Appendix: sha256 of every package file (2026-12-03 18:00:00 KST; this document excluded)

```
5e7e48f777fef9ba871b1593a48f87f49d3bc2ff7724623e29aea6c265b72ae0  ARGV_DRYRUN_DIFF_20261203.json
5a4b55af49c5987585233611d4a7cf3cbcec22c0b4d544b651fc29a0b9ca6873  BITID_STOP_FLAG_20261203.json
c1ec2073a929529569971ca36e6f6ce94844ded3ceb069c2b8cfb757974b5085  BITID_STOP_FLAG_20261203_v1_c1ec2073_superseded_harness_arg.json
e589d7e8bff28d7da55d52edce4485b6d965226f83336181a4cbe9bae1386791  bitid_stop_flag.py
06a9d1f3796a3be4819a988b45ed83e320de0d61c37ec6254699f7b984c8afc9  build_not_exec_manifest.py
ab2e89ce2f4bcfdddea0db9f74cfbb219585c15f7a097a80ec58fd30b0b439ee  make_off_dev.py
e60894bc6a58849c275852c264a5b7f1ee05511db2272c783dc20a57024278a0  MUTATION_BIND_20261203.json
53d83dcc0f856f0dafff5ad8b74821dee916aa0eb052fe7b90d71328d734d988  MUTATION_BIND_FINAL_20261203.json
e6066573c9ba9f279aeba86e00b56e61b5ab9ffedea0178e3299bf8ef4edade8  not_argv.py
e43a8bde7462d50ca90580c27107e00b30376c1041b76285205fa2482fc5e5b6  not_bind_endpoint.py
6184818ed96b3d68b93a1acd48efce99e305a4266863fd1c7617a04c9ecfca96  not_check_imports.py
db74170c0c5086a4ec1d88cba3402a3d11cd748f556091a50db12957491bc042  NOT_EXEC_MANIFEST.json
af823e5e444b247808a7bdc3fadfee5753a050788bdcf2ecb05ab9ff2ecab52f  not_mutation_battery.py
a376036db44186b69077596cdcea0227a520d3fb8f38b5b46b95de658b852555  not_reuse_check.py
a2d520e639246b931a287d56eda925cbdc522f20810d8de3d1ac94786674240c  not_run_traced.py
262d16d75dd7865bdbaa07eb4af28e636dd67e66c25d649afe9bae375ac58cbb  plan_not_launch.py
798e65f6e0754d7670b48104b8a8f87b2d93a08f918fce69c0376bdc8821f243  record_off_dev_edit.py
0ea8302c7cb52026d2c840d6e213e268f5393b826234148c6d9671004dddd3a2  run_not_lanes.sh
a275bf52fbda377c1c2ff4e40d76e5d0ba4a7b6de6aa67037e1a672f61d435a9  S42_REUSE_20261203.json
c2a24c2c8ff7540b27bed187ffae7204ae141005582084d4a7bcf14f58a6e012  tests/test_not_bind_endpoint.py
dcc96c91b888e9ce51f064511054ac12cca8187789cd787a30aa436a32a46117  tests/test_run_not_lanes.py
ad76118e6826bf95090b84c4be8a080f5638ef8e470cba56772940f582b7f3a4  /home/yschoi/gdna_native_off_dev/scripts/train_native_dna_baseline.py
3d7e880c3bcb6838d30cc0bfe7e0a2728b11217bc7b32d24a8fc5476a4201f0a  /home/yschoi/gdna_native_off_dev/EDIT_RECORD.json
21e8c3c9083cc7d6ba334e53eab99b63ff73f5a0d9bf174da3c863137d1c41bb  /home/yschoi/gdna_native_off_dev/COPY_MANIFEST.json
c9c7eab13614429f7da5e4c3458169eeda4f8b49a7ad226c16ccfa7bf9a7baf5  /home/yschoi/gdna_native_off_dev/TRAINER_STOP_FLAG.diff
```
