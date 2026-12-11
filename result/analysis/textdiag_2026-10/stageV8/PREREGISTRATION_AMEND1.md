# Stage V8 — amendment 1: code-count consistency check before any comparison is read

Written 2026-11-17 17:02 KST, while the three CCOT cells are training (launched 16:56 KST); no CCOT reading exists yet. Source: supervision
audit_v8_ccot_20261117 (reporting check; not a new approval and not a retraining request). PREREGISTRATION.md, compare_step.py, run_step.sh
and PINS_CCOT.txt are unchanged (pinned; the running chain calls them).

- Finding (verified in compare_step.py v_rawcoll): the collision-stage validator only requires counts, so RAW.U > K.U, K.U > N, 65 RAW codons
  in a slot, or more RAW codons than used codewords would be accepted.
- Added, new file check_step.py, run once AFTER the chain: for CURRENT seeds 42-44 and the arm's seed 42 on each dataset it requires the fixed
  cohort N (9000 / 9450 / 4500), 1 <= final.U <= RAW.U <= K.U <= N, U_over_N = U / N at each stage, the decomposition equal to the count
  differences, per slot 1 <= RAW codons <= codewords used <= 64 with the stored ratio, and a valid 15-base final DNA; plus a COMPLETE chain
  comparison. Any violation gives INCOMPLETE (no reading interpreted; not a FAIL). It records the sha256 of COMPARE.md / compare.json and
  rewrites neither. No forward, no training, no threshold or verdict change.
- Scope: the monotone conditions hold only where codeword tuple -> RAW DNA -> final DNA are deterministic maps (global gate off, codon head
  reads the quantised codeword only, no codon residual). check_step.MONOTONE lists such arms (CCOT now); an arm with a residual or another
  codon input must not be listed and gets its own contract.
- Reading order (as for U2 v4): COMPARE.md is read only after check_step.py exits 0 (VALIDATED = input check, not a scientific pass).
- Control (check_step.py --control, 2026-11-17 17:02 KST): the 12 stored CURRENT / U2ST files pass; 11 impossible copies and a missing file are named; the
  whole path gives VALIDATED / INCOMPLETE / INCOMPLETE (no comparison) and refuses a second write and an unregistered arm (17 of 17).
- Interpretation notes fixed now (from the same audit, checked against the code): the loss acts on all five codon heads (global included);
  its gradient reaches the heads (the codebooks are EMA buffers), not the router; a uniform soft plan does not guarantee a hard one-to-one
  map (uniform head logits give loss ln 64 with zero gradient and one hard codon). A smaller K -> RAW loss is read together with K itself
  (it also shrinks if K shrinks), and with final-DNA decoding AP / coverage and E1 / N1 / U1.

## Correction 2026-11-17 17:34 KST (supervision audit_v8_amend1_and_next_20261117; before any CCOT comparison was read; COCO cell still training)
- Defect in check_step.py (verified): the cohort test was `N != n_want`, so N = 9000.0 passed and the following N-based checks (U / N, K.U <= N,
  decomposition) were skipped because they require an integer count. Fixed: `not cnt(N) or N != n_want` refuses a non-integer N.
  check_step.py sha256 before 91ff2708fcd82feb..., after 2ba850b9315b5ea5046bb8b7215335cdd2f1eb5a79daf463134971658da0707d. The audit's counter-example (N 9000.0, K 12000 / RAW 11000 /
  final 10000, U_over_N .2, wrong decomposition) now returns a problem through the real check_file; one control case added (18 of 18).
  Nothing else changed: no training, pin, scorer, threshold or verdict rule.
- Next-arm plan corrected (verified in train_siglip2.py _validate_free_router_args and model_siglip2.py ~5411 / ~5747): --use_null_centroid is
  refused together with --free_router anchors, and without that guard the deployment path would overwrite the anchors with the four student
  anchors (null lost) and the null slicing would cut a real local column. So NUL is NOT a flag-only arm: it is a source-change item (teacher /
  student / deployment must all route 4 + null, with consistent slicing and distillation targets). Turning the student or the distillation
  off to make the flag run would change the compared factor and is not done.
- Reading notes kept for later arms: CWQ is a control for WHERE the loss reads its tokens; a caption-target effect is CWQS - CWQ (likewise
  NULG - NUL); CWQ alone does not address false negatives or augmentation. CMR-E changes anchor and key space together (a separate package).
  Shared gen / compare / pre-registration edits and all pins are finished before any two arms start in parallel.
