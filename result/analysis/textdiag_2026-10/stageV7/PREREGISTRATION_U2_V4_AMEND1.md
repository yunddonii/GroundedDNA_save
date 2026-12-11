# Stage V7 U2 v4 — amendment 1: fail-closed validation of the summary inputs

Written 2026-11-16 22:41 KST, while the three U2ST cells train and before any U2ST cell reading exists (out_v4/U2T does not exist; only the CURRENT
re-scoring outputs do). Reason: supervision audit audit_u2_v4_launch_20261116 (not a run order; training is not stopped, restarted or
re-gated). PREREGISTRATION_U2_V4.md, the pinned summarisers, the commands and the running chain are unchanged.

## 1. Defect (reproduced independently before this file; synthetic input only)
The unchanged summary code can turn malformed input into PASS / candidate U2T:
- summarize_u2.py harm(): a NaN ratio is neither > 1.10 nor None, so rule (d) reads 'ok';
- summarize_u2v3.py summary() and the reported split of summarize_u2v4.py: the final-usage floor is all(used >= 32 over the slots present),
  true for a usage file with no slot or with slot 1 only.
The supervision reproducer (u2v4_failclosed_repro_20261116.py) gives rc 0 / PASS / candidate U2T for nan_harm, empty_usage and
partial_usage; rerun here with the same result. This is a latent reporting defect; no real v4 reading existed, so no result changes.
Other NaN paths were reviewed: E1 / N1 / decoding / mAP comparisons with NaN read as not met (a scientific FAIL instead of INCOMPLETE),
and a NaN in a CURRENT seed silently leaves Delta_gain at .02. Both are closed by the same validation.

## 2. Correction (reporting only)
New file check_u2v4.py, run once after the chain ends. The chain's SUMMARY_U2.md / summary_u2.json may be read as a result ONLY if
check_u2v4.py exits 0 and writes out_v4/SUMMARY_U2_CHECKED.md with state VALIDATED.
- Required and validated through the same readers: for CURRENT seeds 42-44 and U2T seed 42 on COCO / NUS / Flickr — near (exactly 4 axes;
  E1, N1, U1 finite in [0, 1]; pair counts), decoding (4 AP + 4 coverage values, finite in [0, 1]), collisions (U/N, pair, no-label finite in
  [0, 1]; a pair count), mAP@R finite in [0, 1]; final usage of U2T: exactly local slots 1-4, integer used in 0..64, 1,000 rows, K 64,
  rigid + sphere on, the final epoch checkpoint of that cell's run; applied harm ratios finite.
- Missing / malformed / non-finite required input, a reader error, a missing chain summary, or a chain summary that disagrees with the
  guarded recomputation of the two repaired items (harm state; floor (e) with exactly four slots) -> INCOMPLETE: no reading interpreted, no
  verdict, no candidate. Not a scientific FAIL and not an invented zero.
- Valid input: nothing changes. Verdict, thresholds, floors, the three-state harm rule (reference count < 50 -> untestable -> NOT ESTABLISHED),
  the reported-only split and the candidate are those of the chain summary.
- The checked report is written once and never overwrites the chain's files. S4 (reported, not gating) is not required.

## 3. Checks (synthetic; plus read-only use of the real pre-launch smoke outputs)
- synth/u2v4_failclosed_regression.py: real summarize_u2v4.summary() then real check_u2v4.main(). Valid cases FA-FD keep the chain verdict and
  candidate (PASS / FAIL / NOT ESTABLISHED / FAIL with the reported split); the three supervision reproductions F1-F3 give INCOMPLETE with
  no candidate while the chain summary alone said PASS / candidate U2T; F4-F17 (other NaN / inf, used 65 / 40.0 / True, slots 1 2 3 5, 999
  rows, no sphere, another checkpoint, 3 AP values, a raising reader, 5 axes, a missing reading), F18 (no chain summary), F19 (tampered
  chain summary) give INCOMPLETE; F20 an existing checked report is refused. The validators accept the real scorer outputs of the smoke
  (CURRENT and U2ST) and refuse its usage file only as "not the final epoch checkpoint of this cell".
- Mutated copies of check_u2v4.py: 20 of 20 detected (16 by a failed expectation, 4 by an uncaught error in the regression);
  synth/u2v4_failclosed_mutation_result.txt.
- The earlier regression synth/u2v4_regression.py (VA-VH, KA-KD) still passes; PINS_U2_v4.txt intact; new pins PINS_U2_v4_amend1.txt.
