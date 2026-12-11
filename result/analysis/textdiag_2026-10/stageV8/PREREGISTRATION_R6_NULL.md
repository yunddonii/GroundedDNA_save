# Stage V8 round 6 — NUL / NULG (written 2026-11-19 04:38 KST, before any R6 smoke or cell)

## Sources and scope
- **User order:** 2026-11-18 23:50 (plan v8, step 4, conditional).
- **Supervision decisions:**
  - after TXD / TXS, step 4 opened;
  - audit_R6_null_design_20261119.txt: the original free-column design was wrong; the revised design C2 / C3 / C4 is fixed.
- **Design:** `stageV8/DESIGN_R6_NULL_GLOBAL.md`. The original text, the correction and the revised design are all kept in that file.
- **Arms:** CURRENT + `--routing_dustbin_kappa 1.0` (NUL); NUL + `--null_to_global` (NULG).
  - seed 42 × COCO / NUS / Flickr = 6 cells, after the G1V12 identity smoke and the NUL / NULG Flickr smokes.
  - Not combined with CIR / TXS. No new loss, no new codon, no sweep; κ = 1.0 only.
- **Status:** validation rows only. Not a test, not an adoption.

## 6.1 What changes (source, default off)
- **`models/semantic_router.py`** (`dustbin=(c_null, eligible)`): one last column.
  - log-kernel −c_null / ε on eligible patches, a finite −1e4 elsewhere;
  - free marginal;
  - excluded from the column budget;
  - W cost includes P_null · c_null;
  - masks and the plan's own row mass work over 5 columns.
  - The extra column changes the UOT row normaliser, so row masses differ from CURRENT's 4-column plan. This is not rescaled.
- **`model_siglip2.py`:**
  - eligibility once per image from the image-only student anchors: b_n = best local cost, c_null = mean + κ·std (correction 0, valid patches), E_n = b_n > c_null, all detached;
  - the same (c_null, E) goes to the teacher call, the student call and the deployment call;
  - split into `local_routing_matrix` (4 columns, unchanged order) and the null column;
  - outputs `routing_matrix_with_null`, `routing_null_share`, `routing_null_share_student`, `routing_null_eligible_frac`, `routing_empty_local_frac`, `routing_local_mass_share`;
  - NULG: g′ = (1 − w) g + w z_null, with z_null pooled from the same value tensor as the locals and w = null share. Both `semantic_visual_tokens[:, 0]` and `out["global_visual_token"]` are updated.
- **`loss_siglip2.py`:** the postmask distillation target is the 5-column teacher post-mask plan, against the 5-column student pre-mask plan.
- **`train_siglip2.py`:** validator (needs `--free_router anchors`, the sinkhorn router, κ > 0; refuses the listed conflicting routing options) and log columns. **`config.py`:** two flags.
- **Meaning.** The null is a relative nonmatch *candidate* allowed by the image-only router. The caption teacher never decides eligibility. Student-anchor errors limit where the teacher may reject.

## 6.2 Checks before cells
- **`tests/test_routing_dustbin.py`**, 10 tests:
  - supervision's counterexample: .7691 without E; with E, nobody is eligible and null = 0;
  - an independent hand plan;
  - all-ineligible → the 4 local columns equal CURRENT's plan and W, null exactly 0;
  - finite forward and backward with none / some eligible, and this plan's row mass kept through top-p;
  - refusal inside the router;
  - one E for teacher / student / deployment, equal to the rule; 2 router calls in training (no extra forward), 1 in deployment;
  - local pooling excludes the null; the default model has no null keys;
  - 5-column distillation for both targets, and a 4-column teacher raises;
  - NULG exact at w = 0 (global and slot tokens identical), w > 0 reaches the visual adapter, NUL's global does not read the patches;
  - validator and parser.
- **Results** (GDNA_NUM_SEMANTIC_PARTS=5):
  - 10 / 10 pass; 165 pass together with the free-router / sparse-OT / distillation / text-hash / relation tests.
  - Existing router / null tests: 313 pass. The 2 failures also fail on the pre-change snapshot; one of them is in the known-failure lists.
  - Mutants on `/data/yschoi/r6_mut`: 6 / 6 detected (E not applied; null in the budget; student without null; w from a local column; std correction 1; postmask target with 4 columns). The unmutated copy passes.
- **Commands** (9): only the arm flags and the tag (and the smoke stop) differ from CURRENT, checked through the real parser, the two validators and the loss constructor.
- **Smokes** (`run_step.sh smoke`):
  - G1V12: ALL==cur identity, and the parser reference = G1V11 + `routing_dustbin_kappa None`, `null_to_global False`.
  - NUL and NULG Flickr smokes: smoke_ok, plus these read directly from the smoke log and from `null_stats.py` on the smoke checkpoint:
    - train_routing_null_eligible_frac > 0;
    - train_routing_null_share and train_routing_null_share_student finite;
    - deployment null share finite.
  - Per-image null may be 0; no strict (0, 1) per image is required.
- **No full suite.**

## 6.3 Readings and verdicts (C4; fixed now)
- **Reference screen.** The unchanged PREREGISTRATION_U2 screen vs CURRENT s42, for each arm.
- **Reported:**
  - the 12 dataset × axis table (E1, precision, U1, decoding AP, coverage);
  - K → RAW → BIOG and the codon-stage share;
  - the no-label proxy, mAP@R, S4 and usage;
  - per-axis local mass share.
  - NUL vs CURRENT, NULG vs CURRENT, NULG − NUL.
- **Mechanism** (training logs, plus `null_stats.py` on each final checkpoint's held-out deployment forward):
  - null share mean / median / q10 / q90, frac images > .01, frac images = 0;
  - eligible fraction, empty-local rate, per-axis local mass;
  - NULG w;
  - teacher vs student null share (training logs).
- **Bounds** (operating values, not optima):
  - deployment mean null < .01 → "mechanism inactive in this setting" (not a refutation of the null idea);
  - mean null > .5 or empty-local rate > .05 → "degenerate", no semantic reading attributed to the null.
- **NUL candidacy** (seeds 43 / 44, supervision review). On ≥ 2 / 3 datasets, against CURRENT:
  - precision up on ≥ 3 / 4 axes;
  - E1 not down on ≥ 3 / 4;
  - mean decoding AP ≥ CURRENT − .01;
  - no-label proxy ≤ CURRENT;
  - mechanism active and not degenerate.
- **NULG candidacy.** On ≥ 2 / 3 datasets, NULG itself meets every NUL condition against CURRENT and, on the same datasets, against NUL:
  - mAP@R ≥ NUL;
  - no-label proxy ≤ NUL;
  - mean local decoding AP ≥ NUL − .01.
  - NUL's pass is not inherited.
- **Axis guard.** An axis whose local mass falls together with its decoding or coverage blocks automatic expansion even when 3 / 4 axes improve. The action axis is not exempt.
- **Final say.** A candidate is not an adoption. NULG − NUL reaches the locals through shared gradients; it is not a global-only effect.

## Amendment 1 (2026-11-19 04:58 KST, before any R6 smoke; supervision audit_R6_code_launch_20261119.txt; the text above is kept)
- **Consistency gates vs activity.**
  - The compare LIVE gates for NUL / NULG are consistency only: train_routing_null_share, _student, _eligible_frac, _empty_local_frac (and NULG _global_weight) are present, finite and in [0, 1] on every epoch.
  - Activity is printed and never a failure: null share per epoch, a WARNING if it is zero on every epoch, and plan-distill vs CURRENT at epoch 0. A zero null or a distill equal to CURRENT is not rc 1 / INCOMPLETE.
- **null_stats.py.**
  - Fail-closed: non-finite, negative, out of [0, 1], wrong shape, wrong row count (≠ the carve) or a non-free_router mode → INVALID, exit 2, nothing written.
  - Zero activity is a valid "inactive" reading.
  - Cross-check: the model's routing_null_share equals the recomputed one.
  - Synthetic fixture tests/test_null_stats.py: 8 pass.
- **Mechanism runs.** null_stats is run explicitly through run_null_stats.sh, logged in out/<ARM>_nullstats/runs.txt with rc, path and sha:
  - smoke mode on each arm's Flickr smoke checkpoint, read before the full cells;
  - cells mode on the three final checkpoints after the cells;
  - baseline mode once per dataset on the CURRENT s42 final checkpoint (no training, no reselection, no test).
  - smoke_ok / COMPARE_CHECKED alone are not a null diagnosis.
- **Per-axis local mass guard.**
  - CURRENT shares are over the local-4 total; NUL / NULG shares are over the local-4 + null total. Both are reported.
  - The share renormalised over the four locals is the like-for-like comparison.
- **Wording.**
  - The near-empty axis = local share < 1e-3, not exactly 0.
  - Teacher (post-mask, training) vs student (pre-mask) null shares are different stages and are not a same-path deployment agreement.
  - The −1e4 kernel is valid for the approved cost / ε range; it is not an infinite barrier for arbitrarily small ε.
