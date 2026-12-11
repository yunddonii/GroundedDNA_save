# TCSR package v2 — SR scoring of TC vs its matched v6 base, no training (2026-11-26)

**User order** (received by 21:53 KST, the time it was logged; verbatim): "학습 없이 TC checkpoint 3개와 같은 시기 v6 base checkpoint 3개를 SR로 채점을 진행하자."

**Status.** Prepared and verified on synthetic / stub inputs only. No checkpoint has been read by the tools, and nothing has been extracted or scored. No training is involved anywhere. v1 (package 3e9c073f, pins 80f5d728 / 00761370, table dd2a90bc, tests 507400de, mutation cf3bdfb6) is preserved in `v1_preserved/` and under `*_superseded` names.

## v2 changes (supervision audit_TCSR_v1_corrections_20261126, 6685c3cb)

1. **The pin JSON is bound into the check chain.** `make_tcsr_pins.py` completes `PINS_TCSR.json` first (it is the checker's import allowlist) and then lists its sha in `PINS_TCSR.txt`. There is no self-hash loop, because the JSON does not name the TXT.
   - The runner's existing pre- and post-run `sha256sum -c` therefore covers the JSON.
   - Fake runner: a JSON changed before the run stops at preflight (rc 3); a JSON changed during the run is caught at postflight (rc 12).
2. **U1 comes from exact integer counts** (`tcsr_table.pair_counts`).
   - S, E and J must be non-negative integers with S, E ≤ J.
   - TP is recovered as an integer from recall × S and from precision × E, each within 1e-6 of an integer, and the two must agree. S = 0 or E = 0 gives TP = 0.
   - Then 0 ≤ TP ≤ min(S, E) and FP = E − TP ≤ J − S are checked.
   - E1 = TP/S, precision = TP/E, U1 = FP/(J − S), lift = precision / (S/J). Each is NA only when its own denominator is 0, so U1 is NA only when J − S = 0.
   - Missing, non-finite or inconsistent rates are refused.
   - Fixed cases: E = 0, S = 100, J = 1000 gives U1 = 0. recall = 1/49, S = 49, E = 1, J = 1000 gives FP = 0 and U1 = 0.0 exactly.
   - The inconsistent test fixture was corrected: recall .1 × S 100 = 10 = precision .25 × E 40.
3. **Normal NA is separated from an invalid interval** (`tcsr_table.ci_mark`).
   - n = 0 with a null interval → explicit "NA" with its reason.
   - n > 0 needs finite diff, lo and hi with lo ≤ hi; anything else refuses the table, so it is never shown as ○.
   - All formatting is NA-safe, and the table JSON is written with `allow_nan=False`.
   - A 3-seed summary that contains an NA is labelled "contains NA", distinct from "mixed".
4. **Wording**: §1, §3 and §4 below.

## 1. What is compared

- **TC:** `261028+…V6c1fK64apG0PSTC_N44_s42/43/44`, final checkpoint, epoch 44.
- **BASE:** `261022+…V6c1fK64apG0PS_N44_s42/43/44`, `epoch_ckpt/e044`.
- **Recorded args difference.** The main one is `--cibhash_dynamic_tau_space raw → centered`. TC's args.txt also lists six parser flags added between 10-22 and 10-28, all at their default (off) values.
- **Not a pure single-flag effect.** The arms were trained from different, unrecorded source snapshots (10-22 vs 10-28; the first commit is 10-31). No effect "excluding the unrecorded source difference" is claimed.
- **Earlier record of TC** (10-28, old metrics): it failed that day's adoption rule. TC has never been scored with SR.

## 2. Positive control and references (manifest `tcsr_manifest.json` aa525694, 7 entries, unchanged from v1)

| entry | checkpoint (sha = the run's own runtime record) | reference | role |
|---|---|---|---|
| CTRL_s42 | CURRENT coco s42 e044, 27c73d2c… | attempt-2 SR code f44f7eb0 and its sidecar legacy .6260096562 | **gate**: every array bitwise equal, and the legacy value within 1e-9 |
| BASE_s42 / s43 / s44 | 3d6c506b… / 47e4cb8e… / c05ac00b… | 10-30 stored BIOG mid-eval .58957 / .58868 / .60212 | reported only: the records predate the BIOG projection (10-30 22:33) and wrapper (10-31 01:44) edits |
| TC_s42 / s43 / s44 | 20fe35b8… / 67d94266… / 9cf3c12d… | none | historical NA: TC was scored before BIOG |

Paths are compared as "run folder + sub-path", because the runs were moved from the worktree's `result/` to `GroundedDNA/result/`. The identity is the sha.

## 3. Execution (`run_tcsr.sh` b8148ee9…, unchanged; CPU only; stops at the first failure; no retry, no overwrite)

**Preflight.**
- `PINS_TCSR.txt` all match; this now includes `PINS_TCSR.json`.
- The manifest sha equals the fixed value.
- `out/` is absent.

**Each of the 7 entries.**
1. Entry identity check (`tcsr_check entry`).
2. The attempt-2 extraction command: BIOG wrapper → `sr_codes.py`, CPU, `GDNA_NUM_SEMANTIC_PARTS=5`, plus `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. CTRL runs the same command, so the gate also covers the offline setting.
3. `sr_score --compat`; CTRL also gets `--expect`.
4. `tcsr_check verify`, the gate:
   - BIOG, CPU, same run / epoch dir, same checkpoint sha, epoch 44, n 1000 / 9000;
   - legacy == compat within 1e-9;
   - every imported source pinned with an equal sha;
   - for CTRL, the attempt-2 reproduction as well.

**Scoring.** Three paired runs (`sr_score.py`, unchanged; `--baseline BASE_s`). Then `tcsr_table.py` builds the table from the score and verify files only.

**Post-run.**
- The pins are checked again (rc 12 if they changed).
- The output cap of 200 MiB is a **size check after completion, not a real-time quota**.

**Limits.**
- Each extraction: 7,200 s timeout, 8 threads. Compat: 1,800 s. Each scoring run: 2,400 s.
- Expected total: about 25–35 min CPU (estimate).

**Command:** `GDNA_TMUX_STATE_DIR=…/stageV8/r7_checks/tmux tmux_run.sh sr_tcsr_coco_20261126 bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcsr/run_tcsr.sh`

## 4. Pre-registered reading (fixed in `tcsr_table.py` before any score exists; descriptive, not an adoption gate)

**AP intervals.**
- Per seed, TC − BASE with the scorer's paired bootstrap interval (1000 resamples, seed 0).
- These are **21 uncorrected, exploratory intervals**: 7 metrics × 3 seeds. The metrics are A-layer AP for O, O-p, A and L, and B-layer own-slot AP for slot1/O, slot3/A and slot4/L.
- Classes come from the exact ends: ▲ / ○ / ▼, or NA with its reason when n = 0. Each cell shows n.

**Own-slot pair metrics.**
- E1, precision, lift and U1 are **point values** from the validated integer counts. There is no interval; only the per-seed sign of TC − BASE is reported. The S/E/J supports are shown in the table.
- A **higher U1 is not an improvement**: it means more unrelated pairs share a code.

**Across seeds.**
- Labels: "consistent increase" (▲ 3/3), "consistent decrease" (▼ 3/3), "contains NA", otherwise "mixed". The pair-metric signs use the same scheme.
- This is a **descriptive summary, not seed-level joint significance**.

**Scope.**
- Earlier failed gates stand.
- COCO only, on the v6 base, not CURRENT. The SR population is the reference human-label evaluation, not a test split.
- A consistent result would only motivate proposing a pre-specified CURRENT arm, which would need its own approval.
- The table names the three input score JSON paths.

## 5. Verification (synthetic / stub)

- **Tests:** 59 passed (`tests/test_tcsr.py` 2d4c0a15…). The v2 additions:
  - the U1 exact cases (E = 0; 1/49; J − S = 0; consistent TP);
  - 10 refusal cases for the counts: inconsistent TP, NaN, non-integer support, negative support, S > J, tolerance violation, missing rate, FP > J − S, rate > 1, bool rate;
  - 7 invalid-interval cases: n = 0 with values, None with n > 0, NaN, inf, reversed, negative n, bool n;
  - NA-seed labelling;
  - the CLI refusals, including an existing output with valid scores, which must not be overwritten.
- **Mutation:** run 2 detected 41/43 (`mutants_tcsr_v2_run2.json` 79f50f75…).
  - Run 1 missed T26, T32, T39 and T41; these were test gaps. The tests above were added, and run 2 detected all four.
  - **Documented equivalent mutants:**
    - T31 (S, E ≤ J): S > J or E > J always also violates FP ≤ J − S.
    - T42 (0 ≤ TP ≤ min(S, E)): implied by the rate-range checks together with TP agreement.
    - Both checks are kept as redundant safeguards.
- **Fake runner:** 13/13 exit paths (`tests/fake_runner_check.sh` 26c45bd2…). These are the 11 v1 paths plus a JSON changed before the run (rc 3) and during the run (rc 12).

## 6. Pins

- `PINS_TCSR.txt` **a671963a…** (139 entries, including `PINS_TCSR.json` 19152a8e…).
- **Sources (63).** The attempt-2 traced set re-hashed. Four of them changed since 11-25 (D-b default-off: config.py, dataloaders.py, model_siglip2.py, train_siglip2.py); the CTRL gate tests that extraction is unchanged by them. The set also includes the B0 v2 imports, the SR tools and the wrapper / projection.
- **Data (66).** The attempt-2 data (33, unchanged since 11-25) plus the entries' checkpoint, args, runtime and config, plus the CTRL code and sidecar, plus the BASE records.
- **Own files (9).** The stage's own files.

## 7. Execution request

Please clear one run of `run_tcsr.sh` as pinned:
- PINS_TCSR a671963a (JSON 19152a8e);
- manifest aa525694;
- runner b8148ee9;
- checker 0a769601;
- table 36860ff6.
