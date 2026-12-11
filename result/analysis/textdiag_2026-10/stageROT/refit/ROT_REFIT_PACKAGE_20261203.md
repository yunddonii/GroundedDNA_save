# CPD + RO refit package (2026-12-03, before launch)

Training-only first step before an official-test evaluation of **CPD + RO**, seed 42, on COCO, NUS and Flickr. Nothing has been launched:
no smoke, no cell, no training. No official test file was opened, read or hashed by any tool here. Built 10:57–11:14 KST (`date`).
Supervision scope review (coordinator relay, 2026-12-03) items 1–5 are folded in (sections 2, 3, 4, 6).

- TD = `/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10`; RF = `TD/stageROT/refit`; WT = `/home/yschoi/gdna_textdiag`
- Model: CPD base (CURRENT + `--routing_plan_detach_pool`) + RO arm (`--free_router_readout per_slot_lowrank --free_router_readout_rank 192`).
  Its validation runs are `result/261203+*CPDXBRO_N59_s42*`.
- RO source is applied in the shared tree: `config.py` 9d1600ba, `model_siglip2.py` ff5c9613, `train_siglip2.py` b7122519 (re-checked 11:13:50).

## 1. What runs (seed 42 × 3 datasets only; supervision item 2)

| cell | command file (RF/cmds) | sha256 | GPU slot | timeout |
|---|---|---|---|---|
| smoke (Flickr, epochs 0–1) | `td1_flickr_V6fK64apG0PSCPDRORF_smoke1_s42.cmd` | `30fcfe85…1f0d` | G0 | 1800 s |
| COCO | `td1_coco_V6c1fK64apG0PSLT10W15CPDRORF_N59_s42.cmd` | `418926b3…8076` | G0 | 7200 s |
| NUS | `td1_nus_V6fK64apG0PSCPDRORF_N59_s42.cmd` | `8a625c18…7e7a` | G1 | 7200 s |
| Flickr | `td1_flickr_V6fK64apG0PSCPDRORF_N59_s42.cmd` | `3660c0f8…d08f` | G2 | 3600 s |

Each command = the reviewed CPDT CPD refit command (`TD/stageCPDT/cmds/*CPDRF_{N44|N9}_s42.cmd`) with exactly these token changes.
`gen_rotrf.py` builds them. `--check` compares each token by token and also runs an independent difflib diff against the CPDT file.

| cmd | `--tag` value | `--stop_after_epoch` | appended at end |
|---|---|---|---|
| COCO | `…CPDRF_N44_s42` → `…CPDRORF_N59_s42` | 44 → 59 | `--free_router_readout per_slot_lowrank --free_router_readout_rank 192` |
| NUS | `…CPDRF_N9_s42` → `…CPDRORF_N59_s42` | 9 → 59 | same 4 tokens |
| Flickr | `…CPDRF_N9_s42` → `…CPDRORF_N59_s42` | 9 → 59 | same 4 tokens |
| smoke | `…CPDRF_N9_s42` → `…CPDRORF_smoke1_s42` | 9 → 1 | same 4 tokens |

- **Storage route.** `stageV8/storage_entry_r7.py --route /home/yschoi/GroundedDNA --` is already in every CPDT command. It is carried
  unchanged, so it adds 0 diff tokens. Run dirs go to `/home/yschoi/GroundedDNA/result`, not `/data`.
- **Length tokens.** The CPDT commands already set `--epoch 60`, `--lr_schedule_horizon 60` and `--epoch_checkpoint_every 5`, the same
  values as the RO validation args.txt. The only length change is the stop value. `--sinkhorn_schedule_horizon` is unchanged: COCO 45,
  NUS / Flickr 10, also equal to the RO validation run.
- **Full command.** Each file is the CPDT file's text with the substitutions above. Example (COCO; the others differ only as tabled):
  `python TD/stageV8/storage_entry_r7.py --route /home/yschoi/GroundedDNA -- train_siglip2.py --tag td1_coco_V6c1fK64apG0PSLT10W15CPDRORF_N59_s42 … --stop_after_epoch 59 … --disable_global_gate --final_epoch_eval --routing_plan_detach_pool --free_router_readout per_slot_lowrank --free_router_readout_rank 192`
  The exact bytes are in the pinned files.

## 2. Effective args (supervision item 1; parsed by the shared-tree parser, identical for the 3 cells except as noted)

| key (exact args.txt name) | value |
|---|---|
| `epoch` / `lr_schedule_horizon` | 60 / 60 |
| `sinkhorn_schedule_horizon` | COCO 45, NUS 10, Flickr 10 |
| `stop_after_epoch` / `epoch_checkpoint_every` | 59 / 5 → P = COCO e044, NUS / Flickr e009; L = e059, from one run |
| `free_router_readout` / `free_router_readout_rank` / `free_router` | per_slot_lowrank / 192 / anchors |
| `routing_plan_detach_pool` | True |
| `selection_mode` / `val_split_ratio` | refit / 0.0 |
| `final_epoch_eval` / `evaluation` | True / False. No `--eval`, so no end-of-training official extraction (train_siglip2 2945–2958). Refit prints `[p0-stage2] OFFICIAL TEST ISOLATED` (no test dataset or loader), as in CPDT |
| `use_gumbel_softmax` / `hash_target_mode` / `num_semantic_parts` / `random_seed` / `routing_sparse_ot_teacher_only` | False / siglip_cos / 5 / 42 / False |

**Args diff vs the RO validation run** (`args_diff_rotrf.py` → `verify/args_diff_rotrf.json` fc748eda; PASS on all 3 datasets).
It compares real args.txt files: A = CPDXBRO_N59_s42, B = CPDRF s42, X = CPDXB_N59_s42.

- R1: the keys CPDT changed, read from the real X vs B files, are exactly `evaluation`, `final_epoch_eval`, `selection_mode` and
  `val_split_ratio`. Run identity and stop are excluded.
- R2: the real A vs B diff, minus identity, is that set plus `stop_after_epoch` plus the 3 RO-source keys, which are absent from B.
- R3: parser fidelity. Parsing the RO validation command reproduces A except the derived key `setting`.
- R4 / R5: new refit vs A, and new refit vs the parsed RO validation command, differ in exactly `tag` + {evaluation True→False,
  final_epoch_eval False→True, selection_mode select→refit, val_split_ratio 0.1→0.0}. All RO and length keys are equal.
- R6: the parsed CPDT command reproduces B. Only the 3 RO keys at their defaults and the parser-only `log_dir` are extra.
- v1 of this tool FAILED R6 because of my rule: it did not list `log_dir`. The rule was fixed and the v1 output is kept as
  `verify/args_diff_rotrf_v1_FAIL_rule_bug_log_dir.json`.

## 3. Checker `check_rotrf.py` (copied from stageCPDT/check_cpdrf.py; diff `check_rotrf.vs_check_cpdrf.diff`)

Modes: `smoke OUT`, `cells OUT`, `gate SMOKE_OUT`. It writes `<mode>_ok.json` exclusively, and only when every rule passes.

**Per cell (smoke and cells):**
- Run dir: exactly one under `/home/yschoi/GroundedDNA/result` and none under `WT/result`. `cells.txt` has exactly one line, rc 0.
- Cell log:
  - `CMD=` equals this command file byte for byte;
  - `ENV GDNA_NUM_SEMANTIC_PARTS=5 PYTHONPATH=<unset> CUDA_VISIBLE_DEVICES=<n>` appears exactly once;
  - the `OFFICIAL TEST ISOLATED` line is present;
  - no `[final-eval] running extraction` line.
- args.txt: every value in section 2, plus `tag` and stop (1 for the smoke, 59 for cells).
- log.csv: epochs exactly 0..stop, and every `train_*` value is finite.
- Final `model_state_dict.pth`:
  - its sidecar matches (checkpoint sha, epoch = stop, `checkpoint_path` = this file, stop, lr horizon 60, budget 60);
  - it holds the RO tensors `free_router.w_c` [4,192,768] and `w_o` [4,768,192], and no `w_v`.

**Cells only (supervision item 4):**
- `epoch_ckpt` holds exactly e004, e009, …, e059, and each has weights, a sidecar and args.txt.
- For both P (COCO e044, NUS / Flickr e009) and L (e059):
  - the reused `stageCPDT/cpdt_verify.expect` passes: sidecar sha = checkpoint sha, epoch, Sinkhorn horizon / init / final equal the
    checkpoint's args.txt, effective ε = final;
  - the sidecar names this run's file, with stop 59, lr horizon 60 and budget 60;
  - the checkpoint's args.txt is byte-identical to the run's args.txt;
  - the RO tensors are present.
- The checkpoint, sidecar and args shas go into `cells_ok.json`.

**Identity binding (supervision item 3):**
- `identity()` rehashes all 41 `PINS_ROTRF.txt` entries, requires the 3 RO sources at their fixed shas, and requires all 4 command files
  to be pinned.
- `smoke_ok.json` records the PIN sha and every pinned file sha.
- `gate` refuses unless all of these hold:
  - the record is a passing smoke record for this smoke tag;
  - its command sha equals the pinned command;
  - the smoke run re-checks clean now, with the same cmd / args / log / weights shas;
  - the identity now equals the recorded identity.
- `cells` writes `cells_ok.json` only if its identity also equals the smoke record's.

## 4. Runner `run_rotrf.sh` (from stageCPDT/run_cpdrf.sh; diff `run_rotrf.vs_run_cpdrf.diff`)

- **`plan "G0 G1 G2"`** — read-only preflight. Launches nothing and creates nothing.
- **`all "G0 G1 G2"`** — runs these steps in order:
  1. preflight: `gen_rotrf.py --check`, `sha256sum --check --strict` of the PIN plus the 3 RO source shas, /home ≥ 22528 MiB, GPU indices
     valid and distinct, no run dir for the 4 tags, `nvidia-smi` shows the 3 GPUs idle;
  2. Flickr smoke on G0;
  3. PIN check;
  4. `check_rotrf.py smoke`;
  5. gate: `check_rotrf.py gate`, PIN, floor, no run dir, GPUs idle;
  6. 3 cells in parallel: COCO on G0, NUS on G1, Flickr on G2;
  7. PIN check;
  8. `check_rotrf.py cells`.
- **`cells "G0 G1 G2"`** — runs only after an `all` that stopped at the gate (needs `out/smoke/smoke_ok.json`): preflight, then steps 5–8.
- Cell environment: `env -u PYTHONPATH -u POSTBIO_DUMP CUDA_VISIBLE_DEVICES=g GDNA_NUM_SEMANTIC_PARTS=5`. This is the RO validation lane
  form. The same env array prints the ENV line in the log.
- Each mode runs once (`out/<mode>` must be absent). No retry.

| rc | meaning |
|---|---|
| 0 | all steps passed |
| 2 | usage / not 3 GPUs / bad or repeated GPU index |
| 4 | `out/<mode>` or a run dir exists |
| 5 | construction check (`gen_rotrf.py --check`) failed |
| 6 | /home < 22528 MiB |
| 7 | GPU busy or nvidia-smi query failed |
| 8 | gate refused the smoke record / no smoke record |
| 9 | PIN or RO source sha mismatch (preflight, after smoke, at the gate, after cells) |
| 10 | smoke or cell failed. The trainer rc is in `out/<mode>/cells.txt`; 124 = timeout |
| 11 | `check_rotrf.py` smoke / cells failed |

**Launch command** (once, after supervision release; re-run `plan` with the chosen GPUs first):
```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageROT/refit/tmux bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2CT/tmux_local_run.sh rotrf_20261203 timeout --kill-after=120 10800 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageROT/refit/run_rotrf.sh all "0 1 2"
```
- GPUs 0/1/2 were idle at 11:11 (all 6 GPUs at 11 MiB). Replace them with the 3 GPUs that are idle at release. The runner re-checks.
- Records go to `RF/tmux/rotrf_20261203.{cmd,log,status}`. Outputs go to `RF/out/{smoke,cells}/` (logs, `cells.txt`, `smoke_ok.json`,
  `cells_ok.json`).
- The outer 10800 s is a backstop. Each trainer is bounded by its own cell timeout plus a 60 s kill-after. The outer `timeout` does not
  reach the inner timeouts' process groups.

## 5. GPU / time / disk

- **GPU.** 3 GPUs; the smoke uses G0 first. No other GPU use.
- **Time per cell (60 epochs).** These are scaled estimates, not measurements:

  | cell | CPDT refit at stop P, scaled to 60 epochs | RO validation, 60 ep on 90 % train | expected | timeout |
  |---|---|---|---|---|
  | COCO | 38.4–40.4 min × 60/45 = 51–54 min | 54.5 min | ~55–60 min | 7200 s |
  | NUS | 9.9–10.3 min × 6 = 59–62 min | 57.0 min | ~60–65 min | 7200 s |
  | Flickr | 4.5–4.7 min × 6 = 27–28 min | 28.4 min | ~30 min | 3600 s |

- **Smoke.** About 2–3 min (RO Flickr smokes took 134 s); timeout 1800 s.
- **Wall time.** About 1 h 10 min (smoke, then the NUS cell is the longest). Worst case before the backstop is about 2.6 h.
- **Disk.** Reference: the RO validation COCO run dir is 848 MB (`du -sb`): 12 epoch checkpoints at 57.8 MB = 694 MB, final 58 MB, best
  58 MB. A refit has no best file, so about 0.79 GB per run.
  - 3 runs ≈ 2.4 GB; smoke ≈ 0.06 GB; total ≈ 2.5 GB.
  - Free on `/` = `/home` (same filesystem): 33,703 MiB at 11:11, about 31 GiB after the runs. The runner floor is 22,528 MiB, as in CPDT.

## 6. Verification (no smoke, no training; supervision item 5: existing checks reused, no mutant campaign)

| check | result | record |
|---|---|---|
| `gen_rotrf.py --check` on the real cmds | PASS 4/4: exact tokens; difflib ops = {tag, stop, RO insert}; route; length | `verify/gen_check.txt` |
| negative controls on scratch copies of cmds/ | 8/8 detected, each with exactly one BAD line naming the target: extra token, stop 58, rank flag missing, route `/data`, extra file, rank 128, smoke stop 2, lr horizon 59 | `verify/gen_negctl.{sh,txt}` |
| args diff (section 2) | PASS on 3 datasets | `verify/args_diff_rotrf.json` |
| checker tests `tests/test_check_rotrf.py` | 30 passed (see below) | `verify/pytest_check_rotrf.txt` |
| runner's real ENV line, executed with a hostile parent env (PYTHONPATH set, GDNA=6) | `ENV GDNA_NUM_SEMANTIC_PARTS=5 PYTHONPATH=<unset> CUDA_VISIBLE_DEVICES=0`, which matches the checker regex | this file |
| trainer startup validators on the 4 real cmds (`static_validate_rotrf.py`; the 13-validator block from stageRO/gen_ro_tsot_cmds.py, AST-checked against `main()`) | 4/4 pass; 2 negatives (`--free_router none`, rank 0) refused | `verify/static_validate.txt` |
| `run_rotrf.sh plan "0 1 2"` (read-only) | rc 0; created nothing | `verify/runner_plan_012.txt` |
| runner refusals (usage and plan mode only) | rc 2 for: no args, 2 GPUs, duplicate GPU, GPU 99, bad mode | `verify/runner_refusals.txt` |
| RO validation exec manifest now | `OK files=41 bad=[]`: the shared tree equals the RO validation run tree on its closure | `verify/ro_exec_manifest_now.txt` |
| `bash -n run_rotrf.sh` | OK (no shellcheck installed) | — |

**What the 30 checker tests cover.** Fixtures are under the scratch basetemp, which was deleted afterwards. The real `cpdt_verify.expect`
is used.
- Positive: smoke → gate → cells writes the records, with P epochs 44 / 9 / 9 and L 59.
- args negatives (11): RO flag missing, RO flag `shared`, rank 128, plan detach False, val 0.1, select, evaluation True, stop 58,
  Sinkhorn 45 on Flickr, Gumbel on, 6 slots.
- Other negatives:
  - wrong stop in log.csv; missing e059; P checkpoint changed after its sidecar; L sidecar with the wrong epoch; final weights
    without the RO tensors;
  - log negatives (5): CMD not bound, ENV missing, ENV = 6, isolation line missing, official extraction line present;
  - gate negatives: 4 name-only or partial records, the smoke command changed and re-pinned, a source changed and re-pinned, an
    un-re-pinned change;
  - cells refused when the identity changed after the smoke.
- During development, one fixture bug (NUS sidecar ε_init) made the positive test fail. The reused check caught it. The fixture was
  fixed; the checker was not changed.

## 7. Pins (`PINS_ROTRF.txt`, 41 entries, sha256 `b008775c43003302deb6c47242283b347a32a90c1801e3cdf6a129520e551a39`)

`sha256sum --check --strict` passed at 11:13:50 KST.

| group | files (sha256 prefix) |
|---|---|
| stage tools | `run_rotrf.sh` 68aa89c0d6502712ed7fc4c22c4d2de3f81a52f7b109333a7b68833c423ae24b; `gen_rotrf.py` acc4c6faa349107adb551ade358ccb7871946a26ab943a78641afb29475da92a; `check_rotrf.py` d0e8f2b86f496778c570093d930a5b54fe438078b64749acdc317c7e819ee670 |
| commands | coco 418926b3e228564cc0ac309653bc47820b0f4c83eacc13389f3f090ca84e8076; nus 8a625c18b33e88153518465abae6141f31d9428155b80ae516c3822880443e7a; flickr 3660c0f8c2af66d877bf6da4567b0f3b13416b8834fe3c934701f7df4bd0d08f; smoke 30fcfe85c9c653c3c9140494c795c053a7adff7960b3ce8fea483d35cc791f0d |
| 7 core sources | config 9d1600ba7b54; model ff5c96138c47; loss edb8498ff90a; train b712251934f3; dataloaders bcea1dd52efc; extraction cf7d92059775; evaluation 72b4d24de017 |
| reused / inputs | `stageCPDT/cpdt_verify.py` c1d81e8c9294; CPDT source cmds coco bcbe4ed029ff, nus 3836858b0659, flickr 314a90aac293 |
| launch chain | `stageV8/storage_entry_r7.py` f031d32b5c37; `stageCK/compact_save.py` d40a2b854469; `stageT2CT/tmux_local_run.sh` ada5d8749bb2 |
| trainer closure | dna_utils (10) and models (8) non-test files from `stageRO/RO_EXEC_MANIFEST.json` (26 overlaps with that manifest, 0 differ); `p0_protocol.py` da9aee20f221; `val_split.py` 95e415c6f43b |

- Against `stageCPDT/PINS_CPDT.txt`: 27 overlaps; only config, model and train differ, which is the RO application.
- Not pinned, because the runner does not execute them: `args_diff_rotrf.py` 6adf6a6596160422, `static_validate_rotrf.py` a9874f45933c9fba,
  `tests/test_check_rotrf.py` 8a86af065a5937d1. Diffs: check 791663d959fdd742, run ef2b9b9ee51f3bd5, gen f4f23197cec593ff.

## 8. Deviations and open points

1. The runner adds `-u POSTBIO_DUMP` to the cell env (RO validation lane form; CPDT had only `-u PYTHONPATH`). No source reads that
   variable. The runner also logs an ENV line for the checker.
2. The PIN set is wider than "7 core + tools": 41 files. Added: the trainer closure, the launch chain, `cpdt_verify.py` and the CPDT
   source commands. A change to any of them blocks the run with rc 9 until it is re-pinned and re-reviewed.
3. The runner has `plan` (read-only) and `cells` (manual resume) modes besides `all`. The smoke is Flickr; CPDT's smoke was COCO.
4. The checker adds rules to CPDT's: no worktree run dir, CMD and ENV binding, no official-extraction line, more args keys, the final
   sidecar, the RO tensors, P / L endpoint identity and identity binding.
5. Not exercised before release, as instructed: the real smoke and the cell launch path.
   - A GPU still listed busy at the gate right after the smoke would stop `all` with rc 7. In that case, resume with `cells`.
   - The times are scaled estimates.
6. Supervision item 3 also asks to bind to "source shas". The binding covers every PIN entry: the 7 core sources, the closure and the
   tools.
