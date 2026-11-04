# FIXED-K16 x existing W .05 (COCO) — pre-registration (written 2026-11-04 17:51:30 KST, before any command of this check)

Authority: decision_fixed_k16_existing_w_20261104 (conditional, CPU only). The user's corrected tuning question: keep the improvement fixed
(R4K16), vary a different existing hyperparameter (lambda_wasserstein), using ALREADY TRAINED COCO parents. No training, no new W / K, no other
dataset, no test / terminal / cleanup.

## Preflight (passed before this file; evidence)
- Parents (W .05): result/261022+mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s{42,43,44}+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e044 (args.txt +
  model_state_dict.pth; final = e044, N44). Commands stageV6/cmds_c1f/td1_coco_V6c1fK64apG0PS_N44_s*.cmd vs CURRENT
  stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s*.cmd: only lambda_wasserstein .05 vs .15 and the tag differ.
- args.txt (s42 W05 vs W15): differ only in date / paths / tag, lambda_wasserstein, and 8 flags added after 10-22 that W15 records at their
  defaults (anchor_ss_source image, routing_space adapted, lambda_ground_distill 0, routing_plan_detach_pool False,
  routing_sparse_ot_gamma_per_eps None, cibhash_slot_negatives none, plan_distill_select all, plan_distill_keep 1.0). Each was added default-off
  with a G1 gate in which the unchanged COCO base command (this W .05 command) reproduced byte-identically on 21 train columns x 2 epochs
  (MODI: SN / TC 10-28, PDT 10-29, SOT 10-29). amend20 (10-31) changed only the evaluator projection; amend21 (11-01, DW --ema_writer) is default-off
  bit-identical and training-only. Limit: G1 covers 2 epochs, not 44 (strong evidence of equivalence, not a 44-epoch proof). The LAM
  pre-registration already paired these exact parents seed-wise with the W .15 cells.
- run_identity.json W05 vs W15: identical for each seed (eval cache mscoco_clip_tokens_s1_v6c1f#meta:70b57598e1fc324e, split .1, seed).
- Existing R0 readouts of the W05 parents (stageRA/postbio/mideval/coco_base_s*_BIOG.json, postbio/decoding_BIOG/coco, postbio/near (+gstrat),
  stageRA/collision/coco_base_s*.json): result_dir = the three parents above; contract fields equal to CURRENT and K16 outputs (n_val 1000,
  n_db 9000, n_train 9000, n_heldout 1000, caption sha fab25297..., rows 1000, projection global_first_v1). BIOG mAP .5896 / .5887 / .6021.
- Pins unchanged since the K16 run: rk_score_k16.py b29e0200 (the reviewed R4K16; used as is), postbio_score 8ab862b1, offline_mideval b0c4af1b,
  codon_word_decoding 3e84849e, codon_distance_sharing 58a5cf40, collision_decomp bb1dc68e, summarize_rcd 9db8dffb.

## Calls (24 = 3 parents x 2 readouts x 4 endpoints; CPU)
1. R0 (rk_score_k16.py --mode R0 = no patch) on the 4 endpoints (mideval BIOG, decoding BIOG, near, collision) of each W05 parent = 12 calls.
   PARITY: every extracted field (mAP, unique, pair, U/N K / RAW / BIOG, S4, own lift x4, decoding AP x4, P(share|d) d0 / d1, lift_1, p_share)
   of the fresh R0 must equal the stored W05 readout within 1e-6 absolute. Any larger difference = material mismatch -> STOP (no K16 calls, no
   interpretation). Parity passes -> the stored and fresh R0 are the same numbers; the stored ones are used as R0(W05).
2. R4K16 (the same rk_score_k16.py --mode R4, K 16) on the same 12 parent-endpoint pairs = 12 calls. Controls on every log exactly as run_k16.sh
   (mode R4, K 16, patched > 0, finite checks > 0, UOT control <= 1e-5, mask / lift controls <= 1e-6, image mass > 0).
Outputs only under stageRK/fixed_w05/out/ (small JSON / logs); nothing else written; no checkpoint copied.

## Readings (fixed now; final BIOG endpoints only, RAW never mixed into guards)
Per seed and descriptive means (SD, n = 3, selection-informed, no significance claim):
- D05 = K16(W05) - R0(W05); D15 = K16(W15) - R0(W15) (the recorded K16 result); interaction = D05 - D15.
- R0(W05) - original CURRENT (= R0(W15)); K16(W05) - original CURRENT.
Endpoints: final BIOG mAP; tuple / RAW / BIOG U/N; BIOG pair collision; S4; own lift rel, decoding AP delta and near P(share|d=1) rel per axis;
validity / length of the K16 output.
Protocol verdicts (unchanged thresholds), reported separately from the interaction:
- (a) own parent: K16(W05) vs R0(W05) — guards (mAP >= -.008; U/N >= -.05; S4 >= 0; own rel >= -.05, decoding AP >= -.005, near rel >= -.05 on
  every axis; valid 1.0 / 15) and the per-dataset gain (mean U/N >= +.010 AND mean pair < 0). Pair-down count k / 3 reported.
- (b) final candidate: K16(W05) vs ORIGINAL CURRENT — the same guards AND the same gain. Only (b) can count toward a COCO rescue; a relative gain
  over the worse W05 parent alone is an interaction observation.
- Common-model reading (stated now): this check can change only the COCO cell. Flickr's K16 gain miss (+.0090 at its current W) and every other
  dataset cell are untouched, so no outcome here makes R4K16 a three-dataset candidate. Even a favorable interaction does not establish general
  tunability; a failure does not show that other existing h values are futile.
Expected (supervision counter-evidence, recorded before scoring): R0(W05) BIOG mAP .5935 vs CURRENT .6145, so (b) needs about +.013 mAP from K16
over its own parent, while the recorded D15 mAP is -.0016.
