# Stage V8 — step-wise before / after comparison of the user's five-step proposal (pre-registration)

Written 2026-11-17 16:53 KST, before any cell of this stage exists. Authority: the user's message of 2026-11-17, after being told that only step 1
(text-anchored codebook = U2) had been trained and steps 2, 4-1, 4-2 and 5 had not: "그러면 각 단계별로 수정해서 적용 전후를 비교해보자."
My reading of that order (mine, not the user's words): each remaining step becomes ONE arm = CURRENT + that step's change, run on the same three
seed-42 cells as U2 v4, and reported as before (CURRENT) / after with the same readings. Steps are not stacked on each other or on U2ST
(U2ST failed its screen), so each difference belongs to one step. No entry gate blocks a cell (user decision 2026-11-16: measure the effect
directly); a smoke only checks that the cell and the scorers run. The caption-cluster target stays on hold and is used by no arm.

## 1. Arms (one section is added, with its date, BEFORE that arm's first cell; an arm without a section here is not run)
| arm | user step | change | source change | status |
|---|---|---|---|---|
| CCOT (Codeword-Codon OT) | 4-1 | codeword -> codon Sinkhorn OT loss | none (existing flag) | section 5, this file |
| (step 2: routing from the codebook, no caption routing and no student) | 2 | to be specified | yes | not specified yet |
| (step 4-2: contrastive on codewords, positives / negatives from caption similarity) | 4-2 | to be specified | yes | not specified yet |
| (step 5: content no slot explains -> global) | 5 | to be specified; the literal definition selects 0 patches (step-0 reading G-d) | yes | not specified yet |

## 2. Cells and comparator (every arm)
- Three cells, seed 42: COCO T10W15 N44 (e044), NUS base N9 (e009), Flickr base N9 (e009); command = the frozen CURRENT seed-42 command + the
  arm's flags, all other tokens byte-identical (gen_step.py asserts it). Route /data/yschoi/gdna_fixedh_route/steps. One pass per arm: no retry,
  no extra seed, no tuning of the arm's value after a reading.
- Before side: CURRENT seed 42, with CURRENT seeds 42-44 as the seed spread. Its near / decoding / collision / mAP readings are the files of
  stageV7/out_v4/CURRENT (same checkpoints and scorers; validated 2026-11-17; digest-pinned here), not re-scored. Its usage on the first 1,000
  opt_train rows was never read and is read once in this stage (out/CURRENT/usage).
- After side: the arm's final-epoch checkpoints through the same five scorers (mideval, decoding with PYTHONHASHSEED 0, near, collision, usage).

## 3. Readings (fixed now; all on validation rows / the opt_train retrieval DB, final global-first DNA unless a stage is named)
- mAP@R; U/N, pair collision, P(collision | no shared label); S4 (reported).
- Per local axis: E1 (same final codon | shared element), N1 (distance <= 1 | shared element), U1 (same codon | no observed shared element,
  empty-inclusive), decoding AP and coverage.
- Code counts on the full retrieval DB: unique codes at K (5-codeword tuple) -> RAW (15 bases before the bio projection) -> final; per slot
  codewords used of 64 and distinct RAW codons. Codewords used on the first 1,000 opt_train rows (deployment forward).
- Every reading is shown as before / after / change / CURRENT 42-44 range. A change inside the CURRENT range is reported as not established.

## 4. Reference screen and what a result means
- The PREREGISTRATION_U2.md sections 3-4 screen is applied unchanged to every arm against CURRENT seed 42 (items (a) E1 up >= Delta_gain on
  >= 3 / 4 axes in >= 2 / 3 datasets, (b) N1, (c) decoding AP -.02 / coverage -.05, (d) harm ratios <= 1.10 with the three-state rule,
  (e) mAP@R >= CURRENT - .02 and >= 32 of 64 codewords on every local slot of the final checkpoint, first 1,000 opt_train rows), plus the v4
  reported line without the usage part of (e). No threshold is changed and no new pass rule is added here.
- The screen asks "did same-element codon sharing rise without harm". An arm aimed at another reading is read from the table; a screen FAIL
  through item (a) alone means "E1 did not rise", not "the arm harmed". Each arm's section names its own mechanism reading in advance.
- One seed, validation rows, a before / after measurement: not an adoption, not an official / sealed / test reading. Seeds 43 / 44 or adoption
  of any arm need a new user decision. A missing or malformed input gives INCOMPLETE, never a FAIL or a zero change.

## 5. Arm CCOT — Codeword-Codon OT (user step 4-1), written 2026-11-17 16:53 KST
- Change: --lambda_codeword_codon_sinkhorn 0.1 (the existing v106a loss, loss_siglip2._loss_codeword_codon_sinkhorn; defaults epsilon .1, 30
  iterations, no warm-up). For every codebook it solves an entropic OT between the 64 codewords and the 64 codons with uniform marginals on
  the codon head's own outputs for the codewords and adds the expected NLL under that plan. No source change; default off = CURRENT.
- Value: .1 is the value of the v106b recipe (help text range .05 - .2). Fixed; not tuned after any reading.
- Why it is a clean test now: CURRENT runs with --disable_global_gate, so each codon head reads its own codeword only and codeword -> RAW codon
  is one fixed 64 -> 64 map per slot. CURRENT seed 42 uses 60-64 codewords but only 31-52 distinct RAW codons per slot, and loses unique codes
  from K to RAW (COCO 4594 -> 4233, NUS 5871 -> 5347, Flickr 2850 -> 2509). The loss acts on exactly that map.
- Mechanism reading (named in advance): distinct RAW codons per slot and the K -> RAW unique loss on the full DB. If they do not move, the
  loss did not do what it is for at this weight, whatever the other readings show.
- Outcome readings: section 3. Expectation, not a rule: fewer codeword merges should raise U/N and lower collisions; it is not designed to raise
  E1 (two codewords sharing a codon is one way same-element images share a codon), so screen item (a) is not expected to be met; decoding and
  mAP@R can move either way (the codon geometry changes).
- Prior evidence, different setting: v106b (older recipe, codon head also read the global codeword): not one-to-one, retrieval -.02 ... -.03;
  G7 (post-hoc Hungarian reassignment): decoding +.01 ... +.02, retrieval -.013 ... -.057. Neither was read with E1 / N1 / U1.
- Smoke (run_step.sh smoke CCOT <gpu>): one Flickr cell, epochs 0-1, through this launcher; then the five scorers on its final checkpoint.
  compare_step.py --check-smoke requires rc 0, args = CURRENT + parser additions + the arm flag, two finite epochs,
  train_loss_codeword_codon_sinkhorn > 0 on both, every reading parsing through the validators, and writes the cell guards
  (max(1 h, 3 x epochs x measured seconds per Flickr epoch x opt_train rows / 4,500), rounded up to 10 min). Smoke values are a parse check,
  not a reading.
- Cells (run_step.sh cells CCOT "<3 gpus>"): refuses without smoke_ok.json or if out/CCOT exists.

## 6. Execution rules (every arm)
- tmux via tmux_run.sh; every cell and scorer under a timeout; GPUs checked idle; /data >= 20,000 MiB and /home >= 3,500 MiB (run directories,
  checkpoints and tmux logs on /data; this stage writes scorer JSON and logs to /home); nothing deleted or moved.
- Pins PINS_<ARM>.txt (sources, entry, scorers, readers, commands, the before-side files) checked before the smoke and before the cells. No
  source edit while a chain runs. No official, sealed or test split is read.
- Checks done before this file (no model run on data): gen_step.py's byte-identity assertion on the four CCOT commands; compare_step.py
  --control: the stored U2ST v4 readings reproduce the v4 chain summary item by item (screen FAIL, also without the usage floor), six damaged
  copies give problems and no screen, and the whole path (validation -> screen -> table -> files) gives COMPLETE / FAIL on U2ST, refuses a
  second write, and gives INCOMPLETE with no table on a NaN E1.

## 7. Status of section 1 after CCOT, and the source change (written 2026-11-17 17:52 KST; CCOT finished: reference screen FAIL, MODI 2026-11-17 "V8 CCOT")
- Section 1's table is superseded by this list. Arms now specified: G1V8 (identity), CMR (step 2), CWQ (step 4-2, input position). Not yet
  specified: CWQS (CWQ + a caption-defined target; the caption effect is CWQS - CWQ), the null-slot arms of step 5 (NUL, NULG; they need a
  source change because --use_null_centroid is refused together with the student router, and the deployment path would lose the null), and
  CMR-E (text-centroid anchors on frozen dense keys: anchor and key space change together, a separate package).
- Source change made after CCOT, with nothing running: --cibhash_visual_token_stage {prevq, quantized} (default prevq = unchanged) in
  config.py / loss_siglip2.py / train_siglip2.py (model_siglip2.py unchanged), tests/test_cibhash_visual_token_stage.py (15 tests). Built and
  tested first in a sandbox copy (15 new + 19 neighbouring tests pass; mutation battery 11 of 11 detected, each mutant disabling one whole
  condition); the real tree was then patched by the same script and is byte-identical to the tested copy.
- Required before any cell of CMR or CWQ (results are written to CHECKS_20261117.md, not into this pinned file): the full pytest suite
  (suite25) with no failure outside stagePD/known_sorted.txt + the one already attributed in suite24; and G1V8 below.
- amendment 1 (check_step.py) applies to every arm listed in check_step.MONOTONE (CCOT, CMR, CWQ: global gate off, the codon head reads the
  quantised codeword only, no codon residual): its comparison is read only after check_step.py exits 0.
- Two arms may run at the same time (GPUs 0-2 and 3-5) only after every shared file edit and both pin files are finished.

## 8. G1V8 — default-off identity and parser reference (written 2026-11-17 17:52 KST, before its cell)
- One Flickr cell, epochs 0-1, the CURRENT command unchanged except tag and stop epoch, under the present source (run_step.sh smoke G1V8 <gpu>).
- Requirement (compare_step.py --check-smoke G1V8): rc 0; args = stored CURRENT + the v3 parser additions + the one declared new key
  (cibhash_visual_token_stage = prevq); every train_ column of both epochs equal, as logged strings, to the stored CURRENT Flickr seed-42
  log; the five scorers parse. If the identity fails, no arm runs on this source and the failure is reported.
- Its args.txt is the parser reference for CMR and CWQ. Its scorer values (epoch 1) are a parse check, not a reading.

## 9. Arm CMR — Codebook-Mean Routing (user step 2), written 2026-11-17 17:52 KST, before its first cell
- Change (one package, as the user's step lists it): --train_routing_mode codebook_mean --routing_plan_detach_pool --free_router none
  --lambda_plan_distill 0.0 --lambda_anchor_distill 0.0 --plan_distill_target premask (the last one only resets an unused setting to its
  default: the trainer refuses CURRENT's "postmask" when there is no student; found by the supervision before any CMR cell, corrected here
  before the pins were used). The router's anchors are the per-slot codebook means (one vector per slot, the same
  for every image) in training AND deployment; captions never route; there is no student router and no plan / anchor distillation; the slot
  pooling reads the plan without gradient, so the plan (through the routing keys) is trained by the Wasserstein term alone. UOT with the
  confidence-adaptive top-p mask, the keys (packed_residual, adapted), the values, the codebooks, the codon heads and every loss weight
  are those of CURRENT. The text path stays on as supervision (text adapter, text-side quantisation, xmodal_commit, text_code_kl,
  text_hash_ntxent). No source change.
- Not in this arm: frozen dense CLIP keys. The codebook lives in the adapted space and --routing_space clip_dense needs anchors in the CLIP
  space, so "codeword-mean anchors on frozen dense keys" needs text-space anchors (CMR-E, a separate package whose plan would be fixed and
  equal to the step-0 G-a MEAN / NEAR plans). Sparse OT instead of the top-p mask is also not in this arm.
- Training routing = deployment routing by construction, so Train-Deploy Agreement is not a reading of this arm.
- Prior evidence, other settings: arm S (2026-10-07, pre-v6 captions and recipe, no Plan Detach): slots became alike, unique -.11; step-0
  G-a MEAN (text-centroid means on frozen keys, training-free): top-1 primary .37 vs student .59, slot cosine .92. Expectation, not a rule:
  slot specificity (S4) and E1 fall, collisions rise; the arm is run because the proposal asks for the measured before / after.
- Liveness in the smoke and the cells: train_loss_wasserstein and train_loss_cibhash_ntxent at epoch 0 differ from CURRENT; the plan- and
  anchor-distillation columns are absent or 0.
- Readings, reference screen, cells, one pass: sections 2-4. Value choices: none (no tunable in this arm).

## 10. Arm CWQ — Codeword Contrast, input position only (user step 4-2, first half), written 2026-11-17 17:52 KST, before its first cell
- Change: --cibhash_visual_token_stage quantized. The per-slot visual-token NT-Xent (all five slots, both view forwards) reads the
  STE-quantised slot tokens: the forward value is the codeword chosen for the slot, the gradient goes to the pre-VQ token. Positives (the two
  views of an image), the dynamic temperature, the weight 1.0 / 1.5 and every other term are those of CURRENT.
- What it is: a control for WHERE the contrastive term reads its tokens. It does not define positives / negatives from caption similarity
  (that is CWQS, not specified yet; its effect will be CWQS - CWQ) and does not address false negatives or the augmentation question.
- Known limit, stated in advance: within one forward and a fixed bank, two rows with the same codeword in a slot have cosine 1 whatever
  their pre-VQ tokens are, so the term cannot separate them. Whether non-partner rows share a codeword is an empirical matter, not a
  guarantee (64 images whose two views each share one distinct codeword have no such collision). The test fixture "all rows on one
  codeword give log(2B - 1)" holds at one fixed temperature; it is not a general floor under the dynamic temperature. During training the
  EMA bank can move between the two view forwards, so the two views' vectors for the same index need not be identical.
  (Wording corrected on the supervision's review before any CWQ cell; no change to the arm.)
- Prior evidence, another tensor: v119a (NT-Xent on post-VQ codon bit probabilities): mAP -.010, dead codewords .004 -> .168.
- Mechanism reading named in advance: codewords used per slot (full DB and first 1,000 rows) and unique codeword tuples K. Outcome readings:
  section 3. Expectation, not a rule: unclear sign; a usage drop is the main risk.
- Liveness: train_loss_cibhash_ntxent at epoch 0 differs from CURRENT.
- Readings, reference screen, cells, one pass: sections 2-4. Value choices: none.

## 11. Round 2 — user items 2 and 3 (written 2026-11-17 20:36 KST, before any cell of this round; supervision decision_v8_semantic_round_20261117)
Authority: the user's message of 2026-11-17 (six items; item 2 "EMA를 OFF하고 [codeword contrastive loss + caption 유사도로 pos/neg 정의]",
item 3 "[caption 유사도로 pos/neg 정의]하는 실험을 진행해줘 (양자화 이전 token 위에서)"), and the agreed design with the supervision
(audit_v8_semantic_redesign_20261117, my replies of 20:2x, decision_v8_semantic_round_20261117). Four arms, seed 42 x 3 datasets, 12 cells:
  A = RLA: caption-relation term on the clean pre-VQ local tokens, EMA bank.
  B = RLB: the same term on the clean STE tokens z + sg(q - z) (forward = codeword, gradient to z only), EMA bank.
  C = RLC: --codebook_update gradient + the same term on q_raw + (z - sg(z)) (forward = codeword; unit gradient to the selected codeword
      and to z), only inside this term; every shared output unchanged.
  G0E: CURRENT + --codebook_update gradient only.
Readings, comparator, reference screen, one pass, no retry: sections 2-4 and amendment 1 (check_step.py) unchanged.
Contrasts read: A - CURRENT (term on pre-VQ), B - A (input location), B - CWQ (term added at the quantised level), C - B (bank update
package: EMA off, VQ codebook term, no revival, bank-facing regularisers, the bridge), C - G0E (the term inside a gradient bank),
G0E - CURRENT (EMA off alone). Not separable here: the bridge from EMA-off inside C.
Prior arms that must stay in the comparison history (not repeated): SV / SVPD / SPT (soft caption target on pre-VQ tokens, axis_soft,
static temperature), NDT, FNE-LEO (exclusion only), PCM0 / PCM1 (hard relation, BCE, no local view term), SIB, PCT, CWQ.

## 12. Common contract of A / B / C (fixed before any cell)
- View: one EXTRA forward per training step on the canonical clean view (cache 'visual_tokens' = whole-image resize 224, no crop; meta.json
  canonical_transform, checked on all three caches), caption-routed exactly like the two augmented forwards, with
  quantizer._ema_skip_once (no EMA write, no revival-counter step). On the first training batch the trainer snapshots every model buffer,
  the quantizer state and the CPU / CUDA RNG states before this forward and raises if any changed. Only its slot tokens are used.
- Unchanged: the two augmented forwards and their EMA writes, the instance NT-Xent on all five slots (dynamic temperature), the global slot,
  the sampler, the text-DNA objective and every other term.
- Relation: the existing PCM tables (stagePCM/relation/pcm_rel_{coco,nus,flickr25k}.npz; opt_train captions only; caption cosine of the
  per-axis caption features minus the opt-row mean AND lexical overlap of filtered element words; thresholds t_pos / t_neg fixed in the
  npz), ported to dna_utils/caption_relation.py and checked equal to pcm_core.relation_masks on 30 real batches of 64 per dataset.
  Positive = word overlap AND c >= t_pos; negative = no overlap AND c <= t_neg; every other pair (the middle band, and every pair with an
  ineligible / absent caption) is unknown and leaves numerator and denominator. A high cosine is a weak pseudo-label, not a probability.
- Term (local slots 1-4 only): SupCon L_out per anchor i with |P(i)| > 0: -(1/|P|) sum_p [s_ip - logsumexp_{a in P U N} s_ia],
  s = cos / .3 (static T = cibhash_temperature; no dynamic temperature in this term); anchors without a positive are skipped (no fallback
  to the instance label); slot loss = mean over its covered anchors (0 if none); term = FIXED mean over the four local slots.
  Weight lambda_rel = 0.8 x lambda_cibhash_ntxent: COCO 1.2, NUS 1.2, Flickr 0.8 (each local slot gets its instance share).
  Training batches only (rows = batch['idx']); validation criterion calls have no clean forward and no term.
- Logged: train_loss_caption_relation, train_caption_relation_coverage (mean over the 4 axes of covered anchors); first batch: per-axis
  pos / neg / unknown pair fractions and coverage; weighted gradient norms of the instance term and of this term on the SHARED visual
  adapter, and (C) of this term and of the VQ term on the bank. Reported, not used to retune.
- Interpretation limits stated in advance: the term is additive, so the augmented local instance NT-Xent still pushes images that share an
  element apart and still pulls augmented views whose caption content was cropped or recoloured (the caches use crop .5-1, flip .5,
  colour jitter .4/.4/.4/.1 at p .8, grayscale p .2; about half of the primary / secondary captions name a colour). This round adds a
  semantic signal on a valid view; it does not remove either problem and augmentation is not called solved. A - CURRENT includes the extra
  forward (shown inert on the first batch) and the term together.
- Mechanism readings named in advance: E1 / N1 per axis (same-element sharing) with U1 (unrelated sharing; more E1 with proportionally more
  U1 is not success), decoding AP / coverage, K -> RAW -> final unique codes, codewords used (C and G0E: usage collapse is the main risk of the
  gradient bank; no revival).

## 13. G1V9 (identity under the new source) and smokes
- G1V9: CURRENT unchanged, Flickr epochs 0-1, under the source with the caption-relation term; every train_ column of both epochs equal to the
  stored CURRENT Flickr seed-42 log; args = G1V8 args + lambda_caption_relation 0.0, caption_relation_npz None, caption_relation_stage prevq.
  It is the parser reference of G0E / RLA / RLB / RLC.
- Smokes (one Flickr cell each, epochs 0-1, through run_step.sh): rc 0; args = reference + the arm flags; finite epochs; RLA / RLB / RLC:
  train_loss_caption_relation > 0 and coverage > 0 on both epochs, and the four log lines (bound, first clean forward unchanged, first-batch
  pair fractions, gradient norms); RLC: train_loss_vq differs from CURRENT at epoch 0; G0E: train_loss_vq differs from CURRENT at epoch 0;
  the five scorers parse. Cell guards from each arm's own smoke (formula of section 5).
- Source change tested before this file: 24 tests (tests/test_caption_relation.py), mutation battery 16 / 16 detected in a sandbox copy,
  relation port equal to pcm_core on real rows; the tree was patched with nothing running and equals the tested copy; full suite suite27
  (results in CHECKS_20261117.md). An earlier suite launch (suite26) ran 15 s on the UNPATCHED tree by my launch error and was killed; it
  is marked ABORTED and is not a result.
- Order: RLA (GPUs 0-2) + RLB (GPUs 3-5), then RLC (0-2) + G0E (3-5). Each comparison is read only after check_step.py ARM exits 0.

## 14. Fix after the first relation smokes (written 2026-11-17 20:52 KST, before any cell of round 2)
- The first RLA / RLB / RLC smokes (attempt 1, 20:48 KST) stopped at the first-batch state check: the clean forward's text path advanced
  the text-prototype tracker (text_prototype_ema) once more. That tracker averages the caption tokens and is read only by
  --eval_routing_mode text_prototype (not used here); no training value was affected, but the check is strict by design.
- Fix (trainer only, inside the lambda > 0 block; train_siglip2.py c6c87f70 -> 3ceba0e6): the two text-prototype trackers (and the
  CLS-mask tracker, if present) are saved before and restored after every clean forward; the unchanged full check then verifies every
  buffer, the quantizer state and the RNG states on the first batch. The default path is untouched (no parser change; G1V9 identity stands:
  the edited lines run only when lambda_caption_relation > 0). Tested in a sandbox copy first; the tree equals it.
- The failed attempts keep their tags / folders (out/RL?_smoke, run dirs ...RL?SMK_s42); the repaired smokes use attempt 2
  (...RL?SMK2_s42, out/RL?_smoke2). G0E's smoke (attempt 1, rc 0) ran on c6c87f70; its code path is unchanged by the fix.

## 15. Corrections and smoke-2 evidence (written 2026-11-17 20:56 KST, before any cell of round 2; supervision audit_v8_semantic_implementation_20261117)
- Fix 2 (reporting only): the first-batch gradient-norm report now uses train_siglip2._weighted_grad_norm, which returns 0.0 for a loss
  without a graph (a batch with no relation positive on any axis gives a detached zero; autograd.grad would raise). train_siglip2.py
  3ceba0e6 -> b5fff3ac; one regression test added (tests/test_caption_relation.py, 25 tests; a mutant without the guard fails it). The
  loss and the default path are unchanged. The smoke-2 runs (3ceba0e6) passed before this fix; their code path differs only in this report.
- Section 11 wording corrected: B - CWQ is NOT single-factor (RLB keeps the instance NT-Xent on pre-VQ tokens and adds the clean quantised
  relation term; CWQ moved the instance NT-Xent to quantised tokens and has no relation term). The input-location contrast of the new term
  is B - A. G0E - CURRENT is the gradient-bank update package (VQ codebook term, no revival, bank-facing terms), not a pure EMA switch.
- Section 12 wording corrected: "about half of the primary / secondary captions name a colour" comes from the Flickr v4 six-axis caption
  sample (6,500 rows) read by my literature agent, not from the CURRENT v6 four-axis captions of the three datasets; the augmentation
  settings themselves (crop .5-1, flip .5, colour jitter .4/.4/.4/.1 at p .8, grayscale p .2) are read from the three caches' meta.json.
- Coverage (anchors with a positive) is not the amount of usable signal: one positive and no negative gives loss 0 and gradient 0.
- Smoke-2 first-batch evidence (Flickr, reported, not used to retune): pair fractions pos / neg / unknown per axis .026/.722/.252,
  .080/.589/.331, .018/.409/.573, .029/.288/.683; anchor coverage .58 / .77 / .44 / .55. Weighted gradient norms on the shared visual
  adapter, instance vs relation: RLA .665 vs .136; RLB .665 vs 7.7e-08 (at initialisation the clean quantised tokens of a slot sit on few
  codewords, so the term is nearly flat in its first batch); RLC .665 vs 6.72, and on the bank: relation .364 vs VQ .0016 (the bridge
  passes dL/dq unscaled to z, and the codewords have norm about 1 while the tokens are about 12, so the cosine gradient per unit is
  larger). These scale facts are part of what B and C test as specified; they are reported with the results, not corrected here.
