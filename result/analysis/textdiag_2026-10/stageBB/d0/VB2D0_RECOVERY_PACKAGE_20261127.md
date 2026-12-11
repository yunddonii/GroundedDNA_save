# VB2D0 recovery package — re-check of the failed smoke without retraining (2026-11-27; supervision fa18c088 §2 F1 + F2)

Nothing has run for this package. Only these reads happened: the real args, logs, PIN and output files, plus a hash of the checkpoint bytes. No checkpoint was loaded and no recovery output was written.

## 0. The failed smoke stays failed

- tmux `v8bb_VB2D0_smoke`, 16:38:57–16:44:03, rc 1.
- Training cell rc 0. The five scorers all rc 0.
- **Correction:** the checker passed **28 of 29** checks, not "29/30" as written at 16:45 and 17:06. The tmux log has 28 [PASS] lines and 1 [FAIL] line. Dated corrections are in MODI and STATE.
- The one FAIL is the args line. It has exactly three details: `clip_text_suffix 'False'`, `clip_text_suffix_lr '1e-05'` and `train_clip_text_blocks ''`, each against "CPD None".
- No `smoke_ok.json` exists. Every v1 file stays unchanged and is only read: checker `84505e3a`, runner `25fbad99`, PIN `a62b73ac`, the smoke folder, and the status and log.

## 1. F1 — the args rule (`check_vb2d0_v2.args_ok_v2`)

**The three keys.** For each of `clip_text_suffix=False`, `clip_text_suffix_lr=1e-05` and `train_clip_text_blocks=''`:
- the arm must hold the key, at exactly that value;
- the CPD reference is filled with that value **only if it lacks the key**;
- a reference value that differs from the default is refused as a conflict.

**Everything else** goes through `compare_args`. This is a copy of `check_bb.args_ok`'s comparison that works on the parsed dicts. A test checks that its output is identical to `args_ok` on 5 fixtures. So:
- an unrelated new key is refused;
- a reference key that the arm lacks is refused;
- weight_decay must be 0.0;
- the path keys must be the `_pfx10` versions;
- FIXED and the location keys are checked as in v1.

There is no ignore list.

**Where F1 is used.** `run_checks_v2` calls the pinned `V1.run_checks` unchanged. It swaps in only the args result, with a `try/finally` restore that a test covers, and renames the args label. The recovery and `--check-cells-v2` both use this path. `--check-scoring` is V1's own function, which has no args check.

**Real replays on current-tree runs** (`replay_args_real_20261127.log` `d6d659b5`; only args.txt is read):

| arm run vs CPD smoke | result |
|---|---|
| VB2D0 smoke (post-D-b) | 0 problems; filled = the three keys |
| VTB2 smoke (post-D-b, text suffix on) | refused, 9 problems, all of them the arm's own settings: text suffix on (`clip_text_suffix 'True'`, `train_clip_text_blocks '10,11'`), the `_pfx10t` paths, and `weight_decay 0.06`. Nothing else. |
| VB2 smoke (pre-D-b) | refused: the three keys are missing in the arm (and `weight_decay 0.06`) |

Beyond the VB2 suffix keys, every current-tree run checked (the VB2D0 smoke, the VTB2 smoke and the 3 VTB2 cells) adds exactly these three keys to the CPD key set. No other parser key differs.

## 2. F2 — the recovery re-check (`--recover-smoke`, one attempt)

**Order.**
1. Refuse if `out_recovery_VB2D0_smoke_v2/` exists.
2. Create that folder and write `attempt.json`. Doing this first means a failed attempt cannot be repeated by rerunning.
3. Run the preflight (a–e below).
4. Run V1's smoke checks with the F1 rule on the **preserved** folder `out/VB2D0_smoke`.
5. Check that the recheck is the original check set. The v2 labels, with the args label mapped back, must equal the 28 recorded [PASS] labels plus the v1 args label.
6. Only if everything passes, write `recovery_manifest.json` and then `smoke_ok_v2.json`, each opened with mode `x`.

Nothing is written in the original smoke folder, the run dir or the tmux folder.

**Preflight checks.**

- **(a) Failure identity.** The status lines are exactly `rc=1 / seconds=306 / end=2026-11-27 16:44:03`. The tmux log is exactly, and only:
  - the head lines: START and SESSION, and the CMD line `run_vb2d0.sh smoke VB2D0 0`;
  - the one line `=== <tag> rc=0 16:40:30`;
  - the three detail lines;
  - 28 distinct [PASS] lines;
  - the one args [FAIL] line;
  - the four-line tail (`rc=1`, `TMUX_RUN_RC=1`, 306 s, end).

  Any other line is refused.
- **(b) Output link.**
  - `cells.txt` = `0|<tag>`.
  - The cell log has `GPU=0`, one `CMD=` line equal to the current command file, and exactly one rc line, `rc=0`.
  - `times.txt` holds start and end.
  - `jobs.txt` = the five jobs of this run.
  - `job_rc.txt` = 5 scorers, each rc 0.
  - `decoder_calls.txt` = `0|<run dir>`.
  - Each scorer's json and log are present and the json names this run: `result_dir`, or `run` for usage (with the final checkpoint), or `near/gstrat` for near.
  - No v1 `smoke_ok.json` exists.
  - The checkpoint **bytes** equal the trainer's runtime sidecar `f7e4154a…` (written 16:40, at smoke time), and the sidecar names this checkpoint, tag and epoch 1.
- **(c) PIN.**
  - `PINS_BB_VB2D0.txt` is `a62b73ac` with 209 entries, all unchanged now.
  - The pre and post smoke pin logs are both exactly its 209 `OK` lines.
- **(d) Recovery inputs.** `RECOVERY_INPUTS_VB2D0.txt` (`2eaf49e9`, 33 files) was frozen now by `make_recovery_inputs_vb2d0.sh`, using the checker's own `required_inputs`. It holds:
  - the status and tmux log;
  - the v1 PIN and its two logs;
  - every file of the smoke folder and of the smoke run dir;
  - the CPD reference args.txt.

  Every entry must be unchanged, and the list must equal the required set. A file added later is refused.
- **(e)** F1 args has no problem, and the filled keys are exactly the three.

**Digest scope** (written into the manifest). Every digest first computed at package or recovery time is a **recovery snapshot**. It binds the file from then on. It does not by itself prove identity at smoke time. The one smoke-time record is the runtime sidecar.

**Manifest contents.** The failed-smoke facts, with `stays_recorded_as_failed: true`. The status and log sha. The PIN sha and the pin logs. The input-list sha. Every bound file's sha. The checkpoint bytes and sidecar sha. The checker v1 and v2 sha. The F1 rule.

**`smoke_ok_v2.json`.** Schema `vb2d0_smoke_ok/2`, `recovery: true`, all checks, the guards (the same formula as v1, from the 79 s cell), the manifest path and sha, and the checker, PIN and inputs sha.

## 3. resolve v2 (`--resolve-smoke-ok-v2 STATUS`; the only way the cells get a smoke_ok)

It refuses each of the following. Each refusal has its own test, which asserts that refusal's own message:

- `smoke_ok_v2.json` missing, or `{}`, `[]`, `null`, `false`, `0`, `""`, empty, or unparseable;
- a wrong schema, arm or recovery flag (the flag must be the literal `true`);
- any check not `True`, or an empty check set;
- bad guards;
- a manifest that is missing, changed, has the wrong schema, or is not the one smoke_ok_v2 names by path and sha;
- a different checker sha, now or as recorded;
- a different PIN, or a pinned file changed;
- a different input list, or a changed or added input;
- a **STATUS that is not the failed smoke's status file**: an unrelated rc=1 is refused;
- the status rewritten to a different rc=1, or a log with a different failure cause (failure identity is re-checked, and the status and log sha are compared with the manifest);
- incomplete outputs (a scorer log removed);
- a v1 `smoke_ok.json` appearing;
- a changed command file;
- manifest file digests that differ from the files now.

There is no general rc=1 bypass. The rule accepts exactly one recorded failure.

## 4. Runner v2 (`run_vb2d0_v2.sh` `202ed553`; diff against v1: `run_vb2d0_to_run_vb2d0_v2.diff` `f75c0ace`)

Changes from v1:
- PIN v2.
- Checker v2.
- **The smoke mode is removed**, so the smoke is never rerun.
- **`recover VB2D0`:**
  1. PIN v2 and the input list are checked, and the recovery folder must be absent; otherwise the checker is not called.
  2. Then `--recover-smoke` runs: CPU only, `HF_HUB_OFFLINE=1`, 8 threads, timeout 1800 s.
  3. Then PIN and inputs are checked again.
- **Cells:** smoke_ok only through `--resolve-smoke-ok-v2 $ST/v8bb_VB2D0_smoke.status`, and `--check-cells-v2`. The rest is unchanged from v1: three distinct real GPU indices, disk floor, GPU free, one pass.

## 5. Checks

**Synthetic tests (`tests/test_vb2d0_v2.py`).**
- 145 passed in the d0 test folder: 118 new tests plus the 27 v1 tests.
- They cover: the F1 rules; the real `V1.run_checks` path with no checkpoint; failure identity (16 refusals); output link (18 refusals); PIN; inputs; the preflight; the whole recover → resolve path, including run-once, a failed attempt that leaves only the marker, and a different check set; and resolve (39 refusal cases).

**Fake runner (`tests/fake_runner_check_v2.sh`).** 42/42 (`tests/fake_runner_v2_20261127.log`):
- every recover refusal makes 0 checker calls;
- the smoke mode makes 0 trainer calls;
- every cells refusal starts 0 cells.

**Mutation.** 68/68 detected on the first run (`mutants_vb2d0_v2_run1.json` `2c3098ff`):
- 61 checker mutants, each disabling one whole condition, run against a copied folder;
- 7 runner mutants, run through the fake check via `FAKE_REAL`.

**Real static preflight** (`recover_preflight_real_20261127.log` `299c88d6`): 5/5 PASS. No checkpoint was loaded and nothing was written. The recovery folder does not exist.

**Who checks what.** The synthetic tests and mutants prove the rules can fail. The owner's real checks are the replays, the preflight, and — after clearance — the one recovery, which loads the checkpoint for V1's finiteness and pretrained-difference checks. The supervisor does not need to run anything that opens the checkpoint.

## 6. Fixed files

| file | sha256 (first 8) |
|---|---|
| `PINS_BB_VB2D0_v2.txt` (218 = the 209 v1 entries + v1 PIN + input list + 7 v2 files) | 6bac0a43 |
| `check_vb2d0_v2.py` | 6add58c9 |
| `run_vb2d0_v2.sh` | 202ed553 |
| `RECOVERY_INPUTS_VB2D0.txt` (33) | 2eaf49e9 |
| `make_recovery_inputs_vb2d0.sh` / `make_vb2d0_pins_v2.sh` | 24af3436 / acec3fe1 |
| `run_vb2d0_v2_mutants.py` / `tests/test_vb2d0_v2.py` / `tests/fake_runner_check_v2.sh` | b38a17c7 / ce5dc61e / a25c4355 |

## 7. Request

**Technical clearance for ONE recovery re-check:**

```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux \
  /data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh v8bb_VB2D0_recover \
  bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/d0/run_vb2d0_v2.sh recover VB2D0
```

- **Outputs:** `stageBB/d0/out_recovery_VB2D0_smoke_v2/{attempt.json, recovery_manifest.json, smoke_ok_v2.json}`, and `stageV8/r7_checks/tmux/v8bb_VB2D0_recover.{log,status}`.
- **Resources:** CPU, under 3 min (the 1.8 GB pinned set is hashed three times: runner before, checker, runner after), outputs under 1 MB.
- **If it fails:** it stops and keeps the folder (the attempt is spent), with no retry.
- **The three seed-42 cells** (`run_vb2d0_v2.sh cells VB2D0 "<3 GPUs>"`) remain a separate clearance, after the recovery result.
