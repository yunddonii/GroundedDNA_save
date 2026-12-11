# Stage V8 round 3, section 4 — RLO = RLA minus the local instance NT-Xent (written 2026-11-18 20:23 KST, before any RLO cell)

User decision of 2026-11-18, relayed verbatim by supervision (directive_rla_localoff_execution_20261118.txt): "1. 1순위안은 바로 진행하자.
구체적인 코드 작성 내용을 감사 에이전트에게 계속해서 감독 받으면서 수정 한 뒤 실험을 진행해줘." Design: supervision
proposal_local_objective_20261118.txt; my review and its correction in experiment_reply.txt (20:13 and later). This is a diagnostic
comparison, not an adoption candidate.

## 4.1 Arm
- RLO = the RLA command of each dataset (seed 42) + `--cibhash_local_target none --cibhash_ntxent_slot_norm all`;
  `--caption_relation_exclude none` (default; not RLX).
- Kept unchanged: lambda_cibhash_ntxent 1.5 / 1.5 / 1.0 (COCO / NUS / Flickr), so the global visual-token NT-Xent keeps its weight
  lambda / 5 = .3 / .3 / .2; lambda_caption_relation 1.2 / 1.2 / .8 and the PCM relation tables, prevq stage, temperature; the two
  augmented forwards and their EMA writes / revival; the clean extra forward without state updates; text-DNA NT-Xent, text-code KL,
  xmodal_commit and every other term; router, VQ, codon head, sampler, epochs, optimiser and schedule. CIBHash KL stays 0.
- Removed: the four local-slot instance NT-Xent terms (loss_siglip2.py:1728-1729 skip; :1786-1791 sum / M).
  `--cibhash_ntxent_slot_norm computed` is NOT used (it would give the global term weight lambda, five times its share).
- No source change. Existing flags (code 92bed6e, Stage 4-A). New focused test only: tests/test_rla_local_off.py.

## 4.2 Checks before cells
- tests/test_rla_local_off.py (real parser / model forward on synthetic CLIP / DNACodonHashLoss; relation table stubbed), one shared
  initial state, before any optimizer step:
  (a) model: every common output and every buffer (EMA codebooks, counters) after the same three forwards identical; the only extra
      output key allowed is text_part_raw_cached (model_siglip2.py:3106-3109 turns cached-text emission on for local_target != instance);
  (b) loss: the relation term and every other component identical; loss_cibhash_ntxent = global slot term / 5 (RLA: mean of five);
      total(RLA) - total(RLO) = lambda_cibhash_ntxent x (sum of the four local slot terms) / 5;
  (c) the computed normalisation would give the global term weight 1 (documents why "all" is required).
  Result: 3 passed; with the related tests 40 passed (GDNA_NUM_SEMANTIC_PARTS=5). Mutants on a sandbox copy, 3 / 3 detected:
  slot_norm all -> mean; local skip disabled; relation weight changed only under local_target none.
- Flickr smoke through run_step.sh (epochs 0-1), compare_step.py --check-smoke: args.txt equals the G1V10 parser reference + the RLA
  keys + the two RLO keys; the relation log lines; train_loss_caption_relation > 0 and coverage > 0 on every epoch;
  train_loss_cibhash_ntxent differs from CURRENT at epoch 0; the five scorers parse. Cell guards from the smoke.
- No full suite: no source line changed (supervision directive item 3).

## 4.3 Readings and verdict
- Verdict: the unchanged PREREGISTRATION_U2 reference screen against CURRENT seed 42, through compare_step.py / check_step.py, as for
  every V8 arm. No gate is relaxed; a FAIL stays a FAIL.
- Reported against RLA seed 42 (and the RLA 42-44 range) by compare_combo.py RLO: mAP@R, U/N, pair collision, P(collision | no shared
  label), E1 / N1 / U1, decoding AP / coverage per axis.
- Health, reported plainly (no repair, no tuning): final per-slot usage (u2_usage), eval_dead_code_ratio_mean / eval_unique_code_ratio
  at the logged eval epochs, per-epoch train_loss_cibhash_ntxent, train_loss_caption_relation, train_caption_relation_coverage and the
  other loss columns from log.csv. A usage collapse is recorded as a collapse.
- K -> RAW -> final unique codes and the codon-stage share, as in round 3.

## 4.4 Expectations stated now (from the records; not a test)
- Stage 4-A (2026-10-08), same flag pair on the older B1 base, Flickr 3 cells (arm A0): local codebooks collapsed (dead .51-.61 vs
  .12-.20, unique ~.21 vs ~.56), all three cells failed health; 9 / 9 cells of the stage (A0, A0p, A1) failed health. The only new
  element here is the RLA relation term, which might keep the local codebooks spread.
- SIB (2026-11-03) replaced the local instance term with a relation multi-positive on clean local tokens at the same weight but also
  changed text-DNA, sampler and EMA schedule: no collapse, U/N up, S4 and decoding AP down on most axes, COCO mAP -.06.
- Expected pattern if RLO behaves like SIB: U/N up, slot semantics and decoding down; if like 4-A: usage collapse. Either is a FAIL of
  the screen. A result where E1 and precision rise together without more no-label collisions would be the informative outcome.
- Limits: relation coverage ~.53 / .65 / .53 (RLA Flickr log .53); uncovered anchors get no local contrastive gradient of their own;
  the relation is caption pseudo-supervision (noisy, non-transitive); the aug forwards that write the EMA codebooks receive no local
  contrastive gradient directly; the text-DNA NT-Xent keeps its diagonal own-caption target (Priority 2, not changed here; PCT / PCR
  precedent 0 / 9).
- One seed, validation rows, not a test, not an adoption. Reproduction at seeds 43 / 44 would need a separate decision.
