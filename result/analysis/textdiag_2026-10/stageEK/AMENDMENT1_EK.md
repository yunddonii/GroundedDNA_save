# EK amendment 1: corrected identities and scope of BU0TKE (supervision 46), written before any EK command is run
(2026-12-08. The initial pre-registration `PREREGISTRATION_EK.md` (d906560f) is kept unchanged; where this amendment and it differ,
this amendment holds. Source: `docs/research_supervision_20261113/audit_EK_source_preparation_20261208.txt` (6088c795).
Nothing in the arms, endpoints, rules or execution plan changes; only stated identities, their scope, and one support-safety guard.)

## A1. Corrected expansion (replaces property (b) in section 1)
With positive, unclamped norms, per local codebook m with active codewords c_k and s_m = sqrt(mean over active k of ||c_k||^2):

    logit_k = -||z - c_k||^2 / (2 tau ||z|| s_m)
            = (||c_k|| / s_m) * cos(z, c_k) / tau  -  ||c_k||^2 / (2 tau ||z|| s_m)  -  ||z|| / (2 tau s_m)

- The last term is constant in k (no effect on the softmax). The first two depend on the codeword norm: unequal norms change BOTH
  the angular coefficient (||c_k|| / s_m) and add a norm bias. The initial text ("the only difference from the cosine form is the
  codeword-norm term") omitted the coefficient and is withdrawn.
- Equal-norm case: if every active codeword has norm s_m, the forward softmax equals the cosine softmax cos(z, c_k)/tau, for the
  same bank, the same active support and the same tau, and a nonzero unclamped z. This is the only exact equality claimed.

## A2. Plain unscaled logit (corrects section 2.2)
With equal norms, -||z - c_k||^2 / (2 tau) = ||z|| s_m cos(z, c_k) / tau + (terms constant in k). Its angular scale is ||z|| * s_m
times the cosine scale, not ||z|| times. On the section-2.2 probe ranges (token norms ~22-58, active-codeword rms ~18-24) that factor
is of order 10^2-10^3 (a product of the recorded ranges, not a new measurement). The chosen division by ||z|| * s_m removes it.

## A3. Forward is not backward: the detached scaling is part of the intervention
- ||z|| and s_m enter as stop-gradient constants. Property (c) of section 1 stays true (the ||z||^2 term is constant in k, so the
  token gradient comes from the z . c_k term), but the gradient is NOT the cosine one: cosine logits carry the normalization
  derivative, whose gradient is orthogonal to z; the Euclidean gradient, sum over k of (p_k - q_k) c_k / (tau ||z|| s_m), can have a
  radial component along z. Even in the equal-norm case BU0TKE is therefore not a "metric-only" or backward-equivalent comparison.
- Both logit sets switch, so the caption target p_t (teacher) and its confidence conf = 1 - H(p_t)/log K change with the same
  functional formulas: on the section-2.2 probe batch, mean caption confidence .50-.86 (Euclidean rule) vs .55-.91 (cosine).
- Reading for the report: a BU0TKE - BU0 difference is the effect of the whole change (geometry of the forward, the detached scaling
  of the backward, and the changed teacher), not of the metric alone. No extra gradient campaign is planned.

## A4. Scope of the argmax identity (qualifies property (a) of section 1)
The row argmax over active codewords equals the quantizer's Euclidean argmin computed from the SAME token, the SAME bank snapshot and
the SAME active support. It does not promise equality with assignment ids stored earlier in the step: ED0 recorded that the criterion
reads the bank after both views' EMA writes while the stored indices come from the pre-write bank (stageED0/AMENDMENT1_ED0_POSTRUN.md
item 1). This option does not fix that bank-timing mismatch.

## A5. Active-support safety (supervision finding 3), source change made before freezing
- Issue: the caller masks inactive codewords with a finite -1e9 sentinel; unshifted Euclidean logits are unbounded below
  (example: z = 0, unit active codewords so s_m = 1, tau = .1 -> active logit -5e12 after the norm clamp), so an inactive entry could
  win. This is a conditional support issue, not evidence of failure in the all-active K64 BU0 runs.
- Fix (Euclidean branch only; the cosine branch is unchanged): `_tck_euclidean_logits` refuses an empty active set, refuses any
  non-finite logit on the active support, and subtracts each row's largest active logit (detached). Softmax and log-softmax are
  unchanged in exact arithmetic; every active row maximum becomes 0 > -1e9, and the inactive sentinel stays finite, so the existing
  zero-target KL arithmetic (0 * finite) is unchanged. -inf is not used.
- Focused tests added in `tests/test_stage_ek.py`: the z = 0 / unit-codeword / tau .1 case (the sentinel never wins; finite loss),
  and the non-finite-active refusal. Source mutants M7 (row shift removed) and M8 (finite check removed) must each make the focused
  tests fail.

## A6. Executed vs planned at the time of writing (18:1x KST)
- Executed: design probe (section 2.2); source change in config.py / loss_siglip2.py / train_siglip2.py; focused tests
  `tests/test_stage_ek.py` 23 passed; source mutant battery v2 8/8 detected (M1 sign, M2 no token scale, M3 entropy weight ignored,
  M4 Euclidean branch dead, M5 validator not called, M6 scale over all codewords, M7 no row shift, M8 no finite check); full suite on
  the tree BEFORE the A5 fix (suite_20261208/: 121 failed / 2115 passed / 55 skipped / 1 error; the 21 failures new since the 11-29
  baseline also fail on a pre-change copy of the three source files -> /data EIO, not EK; ATTRIBUTION.md); QR pins check fails only on
  the three changed source files; `gen_ek.py --check` OK (21 commands).
- Planned, in order: full suite on the final tree (suite_20261208_final/); mutant battery v3 with an unmutated control on the final
  tree; PINS_EK.txt; supervision reply with the package; `run_ek.sh smoke "Ga Gb Gc"`; checker mutants on the real smoke output;
  cells BU0DE0 then BU0TKE; table; MODI; report. Results of these steps are recorded where they are produced, not here.

## A7. Pre-freeze cleanup (written 2026-12-08 18:24:41 KST) after the supervision reviews of 17:56-18:21 KST (EK_source_corrections_review, EK_runner_preparation_review,
EK_package_readiness_review; result/research_supervision_20261113/). Still before any EK command is run.
- Comment-only source fix: the helper docstring said every active entry stays above -1e9; corrected to "every row's maximum over active
  entries is exactly 0 (above -1e9), so an inactive entry can neither win nor get representable mass; other active entries may lie
  below -1e9" (as A5 states). loss_siglip2.py 5cb0c16c -> 5b9b712a; the ASTs are identical apart from docstrings (checked), so the
  final-tree suite run on 5cb0c16c (suite_20261208_final/) applies unchanged; the source mutant battery v3 was rerun on 5b9b712a:
  control 23 passed, 8/8 detected (validation/ek_source_mutants_v3_final_tree.out; the 5cb0c16c run is ek_source_mutants_v3.out).
- table_ek.py (R1): the descriptive BU0DN0 inputs are collected before the output directory is created, so a missing comparator
  input can no longer leave an empty directory that blocks the one table run. (R3): the BU0DE0 - BU0DN0 descriptive section now
  reports the report-only readings of section 3 as well (mean over seeds), not only mAP@R / unique / dead. BU0DN0 does not log
  train_loss_entropy or train_loss_base_balance (its dna term is off), so those two show NA there. No metric, rule or verdict changed.
- Positive control of the changed table on real artifacts (scratch, not a stage file): with the arm runs replaced by the BU0 runs
  of the same seed, table_ek.main returned 0, every non-NA delta vs BU0 was exactly 0, both endpoint verdicts were "no harm on all
  three", and the 54 BU0 - BU0DN0 means equal minus the recorded stageQR/out/table_BU0DN0/TABLE_QR.json means exactly (max |diff| 0).
- (R2) Reading: run_ek.sh writes CELLS_OK.json before table_ek.py runs. CELLS_OK means "cells and cell checks complete"; the table
  result and the runner's terminal rc are read separately (rc 19 = table failed after CELLS_OK).
- Gate R2 inputs checked statically: the BU0 Flickr s42 e004 / e009 checkpoints exist and match their runtime sidecars
  (c37f1de1, 4d0c54d1); all 9 BU0 and 9 BU0DN0 run dirs are unique and hold e004..e059.
- PINS_EK.txt v1 (a658e0b2, built 18:2x before these edits, never used by a run) is kept as PINS_EK_v1_a658e0b2.txt; PINS_EK.txt is
  rebuilt with the same builder.
