# VB2D0 recovery package — AMEND1 (v3; supervision review of package 0f02e20a, cross-session 17:4x)

Nothing has run. Only the real static preflight ran: it reads files, hashes bytes, loads no checkpoint and writes nothing.

**What stays as reviewed.** The reviewed v2 files are unchanged and kept: checker v2 `6add58c9`, runner v2 `202ed553`, PIN v2 `6bac0a43`, package `0f02e20a`. `RECOVERY_INPUTS_VB2D0.txt` `2eaf49e9` and every v1 source are also unchanged. Runner v3 uses checker v3; the v2 runner is superseded and not to be run.

**Diffs.** `check_vb2d0_v2_to_v3.diff` (`b99b479c`) and `run_vb2d0_v2_to_v3.diff` (`2c8143bc`; checker and PIN names only).

## (1) Stop right after a failing preflight (`recover_smoke`)

- `attempt.json` is still written first.
- Then `preflight`.
- **Unless the preflight check set is non-empty and every value is literal `True`**, the result is printed, rc is 1, and nothing else happens. `smoke_checks_v2`, and with it every V1 checkpoint load, is never called.

**Tests.**
- Each of the 5 preflight items failing alone: failure identity, output link, PIN, inputs, F1. Each gives `smoke_checks_v2` called 0 times, only `attempt.json` left, and a rerun refused with rc 2.
- Preflight returning `{}`, `{"a": 1}`, `{"a": "True"}`, a `None` value, or a list: 0 calls.
- A passing preflight: exactly 1 call.

## (2) The exact completion check set

`expected_checks(passes)` is the union of:
- the 5 preflight labels (now module constants, `PRE_LABELS`);
- the 28 [PASS] labels **read from the failed smoke's tmux log**;
- the F1 args label;
- the recheck label.

That is 35 labels, computed from the log, never from `smoke_ok_v2`.

**Writer.** It refuses to write unless the check set equals this set. Test: an extra all-True preflight item gives rc 1 and only the marker.

**Resolve.** It refuses with "check set is not the exact completion set" for:
- an **all-True subset** (one label removed);
- an **unexpected** label added;
- a **renamed** label.

The success path is checked to return exactly the 35 labels.

## Checks

- **pytest:** 281 passed in the d0 test folder (27 v1 + 118 v2 + 136 v3).
- **Fake runner v3:** 42/42 (`tests/fake_runner_v3_20261127.log`).
- **Mutation:** 73/73 (`mutants_vb2d0_v3_run3.json` `5a08d626`): 66 checker mutants, including C62–C66 for (1) and (2), plus 7 runner mutants. Every detection is a named test failure; none is broken.
- **Earlier runs, kept:**
  - Run 1 (`…_run1_C45_missed.json`) missed C45. The new writer exact-set check also refuses that case, so rc 1 alone could not show the recheck item. A test now asserts that item's own `[FAIL]` line.
  - Run 2 (`…_run2_C49_broken_syntax.json`) and the **v2 battery** (`mutants_vb2d0_v2_run1.json`): C49's replacement left an unclosed parenthesis. That mutant was a syntax error (a collection error), counted as "detected".
  - **Correction:** the v2 package's "68/68" should read **67 detected + 1 broken mutant (C49)**.
  - Run 3 replaces C49 with a whole-line mutant (4 named tests fail). The harness now classifies a collection error as BROKEN.
  - I re-checked every other battery I have claimed (stageBB d0 v1, WX v1–v3, TCRT, TCRTSR) for collection-error-only detections: none.
- **Real static preflight with checker v3** (`recover_preflight_real_v3_20261127.log` `7fa9e1c3`): 5/5 PASS, rc 0. The recovery folder is absent.

## Fixed files (v3)

| file | sha256 (first 8) |
|---|---|
| `PINS_BB_VB2D0_v3.txt` (226 = the 218 v2 entries + PIN v2 + 6 v3 files + the scoring pre-note) | 49c99630 |
| `check_vb2d0_v3.py` | 42980a48 |
| `run_vb2d0_v3.sh` | 44f9ec0f |
| `make_vb2d0_pins_v3.sh` / `run_vb2d0_v3_mutants.py` | 62b797b6 / d64daeed |
| `tests/test_vb2d0_v3.py` / `tests/fake_runner_check_v3.sh` | eae88bf2 / 1dd8ff71 |
| `VB2D0_SCORING_PRENOTE_20261127.md` (the fixed SR / D3 contract for the cells) | 144c1653 |

## Request

**Technical clearance for ONE recovery re-check with runner v3:**

```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux \
  /data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh v8bb_VB2D0_recover \
  bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/d0/run_vb2d0_v3.sh recover VB2D0
```

- Outputs, CPU budget and failure handling are as in the v2 package §7.
- The three cells stay a separate clearance, after the recovery result, G1V16 and a review of the scoring pre-note.
