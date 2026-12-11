# TR pre-registration: the confidence-adaptive top-p mask with its confidence signal mapped onto [0, 1] (arm BU0TPR)
(2026-12-09 19:0x KST; written before any TR command, cell or output exists. Files that exist before this one: the source change and
its focused tests (section 2.1), `validation/tr_source_mutants.py` with its output, the generated `cmds/`, the stage tools, and the
running full-suite record `suite_20261209/`.)

## 0. Order, intent and scope
- User order (2026-12-09, verbatim, item 3): "우선, 범위를 고쳐서 실험해보자. 현재 tau의 상한이 1이 아니니까. 어떻게 고칠 수 있는지
  억지스러운 설계가 아니라 "자연스러운 설계"를 구축해줘."
- **Intent of this stage (stated now, before any run):** make the confidence signal of block 4e span [0, 1], so that the declared
  window [tau_min, tau_max] is the range tau actually takes. Nothing else changes.
- **Intent of the mask itself (context, not this stage's criterion).** Original record, PROJECT_LOG v81a: "row-normalised
  confidence-adaptive top-p routing ... giving a soft sparsity curriculum (`val_eff-k` 4.79 -> 3.32)". User statement, 2026-12-09
  item 2: unbalanced OT places every patch on nearly all slots; the top-p mask was introduced to place patches, based on
  "confidence", on the slots with high plan probability. The two agree on the direction (fewer slots per patch). Neither document says
  whether tau was meant to reach tau_max.
- **Declared tension.** The fix raises tau at every row (section 1), so on the same plan it keeps the same or more slots. It moves
  against the sparsity direction of the original intent. This stage tests whether the declared range can be used as declared; it does
  not test whether the mask concentrates patches better. A "met" on M1-M3 below is not a success on concentration.
- Base = CURRENT-BU0 (final recipe, user decision 2026-12-05). One arm, judged on its own against BU0, paired by seed.
- Validation only: trainer in-run eval (validation query vs opt-train DB, RAW codes) and the training-EMA codeword usage buffer.
  No official / sealed test, no GF-projected DNA retrieval, no paper table (user decision 2026-12-07), no automatic adoption.

## 1. Arm and rule
- **BU0TPR** = the BU0 command of the same dataset / seed (`stageLRM/cmds/*BU0_N59_s*.cmd`) + `--routing_adaptive_topp_full_range`.
  Nothing else changes; the windows stay as declared and frozen (COCO / Flickr .6 / .95, NUS .4 / .8; the generator asserts them).
- Current rule (BU0), per patch row: q = P / r (r = row sum), s = 1 - q_max, tau = tau_min + s (tau_max - tau_min); keep sorted slots
  while the mass before them is < tau (the top slot always kept); rescale kept entries to the undetached row mass.
  Because q_max >= 1/M (M = 4 local slots), s <= 1 - 1/M = .75. So tau never exceeds tau_min + .75 (tau_max - tau_min):
  .8625 instead of .95 (COCO / Flickr) and .70 instead of .80 (NUS).
  The 4th slot is kept iff 1 - q4 < tau, i.e. q4 > 1 - tau. For NUS this needs q4 > .30, impossible because q4 <= .25. **BU0 can
  never keep all four slots on NUS** (by construction; BU0 logs have no column for it).
- **TR rule:** s~ = (1 - q_max) / (1 - 1/M), clamped to [0, 1]; tau = tau_min + s~ (tau_max - tau_min). s~ is the unique affine map
  of the same signal that sends a one-hot row to 0 and a uniform row to 1. Same signal, same windows, same keep and rescale steps.
- Consequences (checked in the tests, not assumed): one-hot -> tau_min, uniform -> tau_max; tau_TR >= tau_BU0 at every row
  (difference s / 3 x window width, at most .0875 COCO / Flickr and .10 NUS); on the same plan row the TR kept set contains the BU0
  kept set; row mass kept. Examples: NUS (.4, .3, .2, .1) keeps 2 slots under BU0 and 3 under TR; NUS uniform 3 -> 4; COCO uniform 4 -> 4.
- Why this form (design record, not a criterion): the same normalisation is used by p-less-norm (|V| / (|V| - 1)) and Top-b
  (H / log|V|) in LM decoding. Not chosen: the entropy signal (two changes at once; the old v83a entropy variant went dense), window
  re-tuning (a second change), a behaviour-preserving rescale of the window (would not fix the range).
- Where it acts: every router call that receives the top-p window: the caption-routed training plan (teacher), the student's free
  plan used at deployment / validation / extraction, and therefore the postmask plan-distillation target.

## 2. Design facts fixed before any TR run
### 2.1 Code change (one tree, frozen from the smoke to the last table)
- `models/semantic_router.py`: forward kwarg `adaptive_topp_full_range` (default False); refuses a missing or invalid window
  (0 < tau_min <= tau_max < 1) and the entropy signal; block 4e uses s~ when set.
- `config.py`: `--routing_adaptive_topp_full_range` (store_true). `model_siglip2.py`: stores the flag; refuses a non-sinkhorn router,
  an inactive top-p mask, and `--routing_adaptive_topp_entropy`; passes the kwarg only when the flag is set; logs
  `routing_fraction_all_slots` (share of patches whose masked plan keeps all 4 local slots; denominator = every patch row of the
  batch, including rows the mask leaves at zero mass, as for `routing_fraction_top1` without a consensus mask) only with the flag.
- `train_siglip2.py`: `_validate_topp_range_args` (called after `_validate_entropy_topk_args`, before the seed is set and the model is
  built) refuses the same combinations plus `routing_entropy_adaptive_topk`, `routing_perplexity_topk`,
  `routing_sparse_ot_teacher_only`, `routing_sparse_ot_gamma_per_eps`; the new log column is added only with the flag.
- Hashes at writing: config.py 0b4e952e, models/semantic_router.py 94cfcf23, model_siglip2.py 98c51040, train_siglip2.py 39b20830,
  tests/test_stage_tr.py 8356a621. Pre-fix copies: design/pre_fix_20261209/ (5c2e34ee / 7ce93b5c / d8621003 / ad6b13b1).
- Evidence so far: `tests/test_stage_tr.py` 35 passed (float64 reference mask, tau only rises, kept set superset, row mass, uniform-row
  endpoints, refusals, default bit-identity of router / model / log keys, kwarg on teacher / student / deployment calls, validator
  order). Source mutant battery `validation/tr_source_mutants.py`: unmutated control 35 passed; 20/20 mutants detected (T1-T20 in
  `tr_source_mutants_v1.out`). Planned: the full suite on this tree (`suite_20261209/`), compared with `stageTK/suite_20261209`
  (no new failure allowed).
- **Gate R2** (in the smoke): the BU0 Flickr s42 command replayed to e009 on the TR tree with the new flag off (tag BU0RPLTR);
  `stageTCX/nest_gate.gate(new = BU0 Flickr s42, ref = replay, 9)` must pass (header, rows 0..9 identical as strings, e004 / e009
  tensors bit-identical, sidecars). A limited check (one dataset / seed / prefix), the same as TK's.

## 3. Endpoints, measures and rules (fixed now)
- Endpoints: P = COCO e044, NUS e009, Flickr e009; L = e059 (own verdict). No best-epoch selection. Delta = BU0TPR - BU0, same epoch,
  by seed.
- **M1 implementation (expected: met; met before the run).** The unit and mutant evidence of 2.1, Gate R2, and the checker's mechanism
  items: epoch-0 `train_routing_mean_effective_k` finite, within [1, 4] and different from BU0's epoch-0 value;
  `val_routing_mean_effective_k` finite and within [1, 4] in every row; train / val `routing_fraction_all_slots` finite and within
  [0, 1] in every row.
- **M2 the intended change, visible in the model (NUS; expected: met).** NUS `val_routing_fraction_all_slots` > 0 in all three seeds,
  at P and at L. BU0's value is 0 by construction (section 1). Status: met / not met / NOT ESTABLISHED (missing or non-finite).
- **M3 the expected side effect (all datasets; expected direction: up).** Delta train and val `routing_mean_effective_k` > 0 in all
  three seeds, per dataset x endpoint; reported as met / not met (k/3). The pointwise guarantee of section 1 holds only on the same
  plan; trained runs diverge, so M3 is an empirical reading, not a consequence of M1.
- **Harm rule** = the LRM / QR / EK / TK D1-D4 rule unchanged, per dataset x endpoint: D1 mean dmAP@R >= -.008; D2 not all three dmAP@R
  < 0; D3 mean dunique >= -.05; D4 mean ddead <= +.05. "no harm" requires all four; a missing / non-finite main input = NOT ESTABLISHED.
  "harm" = a rule failed, not a statistical deterioration.
- **No gain measure.** No metric has an expected improvement direction; no gain is claimed from any reading.
- **Report only** (no direction, no verdict): COCO / Flickr train / val `routing_fraction_all_slots`; train / val fraction of top-1
  patches; train / val free_plan_agree; eval base normalized entropy; duplicate rate; val codon_joint; train entropy, quant,
  text_code_kl, plan distill; EMA effective codewords, EMA worst max ratio; an epoch curve of mAP@R / unique / dead / effective k at
  every 5th epoch (sensitivity reading, no verdict).
- **Report format** (12-09 standing order): intent -> measure and direction -> fulfillment per dataset, endpoint and seed -> guard
  verdicts and side effects, in three separate layers: implementation (M1), intended change (M2, M3), harm guard (D1-D4).

## 4. Reading limits
- The windows were declared (and wherever swept, swept) under the compressed map (the 2026-09-21 off-protocol window sweep on the
  arch-exp recipe of that time found an interior optimum .20 / .60; not adopted). Under TR the same numbers give a different realized tau. A harm verdict may reflect the frozen
  window, not the range fix itself. No window is re-tuned in this stage.
- "no harm on all three" at P and L means the change did not fail the guard on these validation readings. It does not show better
  routing, better concentration, better or unchanged codon interpretability, official retrieval, or other seeds.
- No all-pair ordering of slot counts across runs is claimed (only the per-row, same-plan superset of section 1). The fix is not
  a slot-reduction fix and has no entropy / count total-order property (unlike TK's contract).
- Scope: M = 4 local slots, normalized finite plans, as in every run here. The formula divides by 1 - 1/M, so it is undefined at
  M = 1; tiny-mass rows keep BU0's normalization limits. No claim is made for a general M (supervision TR preview, 2026-12-09).

## 5. Execution
- Stage `stageTR/` (`gen_tr.py`, `check_tr.py`, `table_tr.py`, `run_tr.sh`, `make_pins_tr.sh`, `cmds/`,
  `validation/tr_checker_mutants.py` (21 mutants, each with a declared failing item), `report/epoch_curve_tr.py`), derived from stageTK.
  `PINS_TR.txt` = every path of stageTK/PINS_TK.txt (hashes recomputed) + tests/test_stage_tr.py + the stage TR inputs (this file
  included); verified before and after every mode. No source edit from the smoke to the last table.
- `run_tr.sh smoke "Ga Gb"`: Gate R2 replay (1800 s) and the BU0TPR Flickr s42 stop-1 smoke (1200 s), then `check_tr.py smoke` ->
  `SMOKE_OK.json`. Smoke checks: args = BU0 args except paths / date / tag / stop, plus the keys absent from the BU0 runs
  (`dna_entropy_weight` 1.0, `text_code_kl_geometry` cosine, `routing_entropy_adaptive_topk` False, `routing_adaptive_topp_full_range`
  True for the arm and False for the replay); log header = BU0 header, plus train_ / val_routing_fraction_all_slots right after the
  matching routing_fraction_top1 column for the arm; rows in order; train values finite; the M1 mechanism items. The checker is
  validated on the real smoke output before the cells: a real pass, and mutants on copies that must each fail.
- `run_tr.sh cells "G0..G5"`: COCO s42 / s43 / s44 on G0-G2 (7200 s each), NUS then Flickr for s42 / s43 / s44 on G3-G5 (7200 /
  3600 s); a queue stops at its first failure; no retry. Then check, size caps (2 GiB per run), PIN verify, `CELLS_OK.json`,
  `table_tr.py` once.
- Disk: /home free floor 21,500 MiB for the smoke and 27,600 MiB for the cells. Nothing is deleted by the runner. At writing /home
  has about 22.7 GB free: the cells wait for a user disk decision.
- Recording: run dirs in main `result/`; at stage close one plan row + `mirror_main_bundles_20261209.sh stageTR` before the report;
  MODI entry after the table; supervision notified by reply-file entry before the smoke (direct user order, validation only).
