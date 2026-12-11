# PDV — Dense Slot Values added to CURRENT (CDV) and to Pair BCE + Uncertainty (PDV), seed-42 screen

Written 2026-11-06 23:09 KST, before any command of this stage. No result of these arms exists at this time.

## Instruction
User's question, verbatim: "아니면 dense CLIP embedding을 key로 사용하면서 그것을 visual adpater 통과시킨 다음에 key와 value로 사용하는 것을 Pair BCE + Uncertainty에 사용하는 것은 어때?" I answered with seed 42, 6 cells, existing screen, and asked whether to proceed. User's reply, verbatim: "진행". Supervision's decision_pfk_completed_selection_20261106 closed further training; this is a new user instruction, forwarded verbatim in experiment_reply.txt.

## Application hypothesis (not measured)
Slot values without the residual half's image summary may let the pair losses pull slot content rather than the whole image, while the caption -> whitening -> text adapter -> router path stays. PDV against PFK asks whether PFK's collision and S4 gain needs the frozen teacher and raw anchors, or whether dense tokens alone carry it.
My expectation, not a result: gains on collisions and S4 smaller than PFK; COCO mAP and the action axis not fixed; the student follows worse than under frozen keys. The recorded evidence is weak: separate-arm sizes underpredicted PFK.

## Arms (seed 42; CURRENT recipes; same length N44 / N9 / N9)
- CDV = CURRENT + `--routing_key_source packed_dense --patch_value_source dense`. Entry stageV6/fixed_sgp_lr05/storage_entry.py with the worktree trainer.
- PDV = PCM1 (stagePCM/pcm_entry.py --mode p1, same relation npz, overlay, heads, beta) + the same two flags.
With these two flags keys and values are the same tensor: visual_adapter(dense half) (model_siglip2.py split at 4381-4391, adapter at 4446, routing fallback at 5075). "Dense" = the ClearCLIP-style last layer per cache meta, not the DenseCLIP paper method.
Comparators: CURRENT seed 42 (existing outputs, hash-0 decoding); stored PCM1 (stagePCM/summary_pcm.json); stored PFK (stagePFK/summary_pfk.json).

## Not changed
`--routing_space` stays adapted. Both Sinkhorn epsilons, `--sinkhorn_lambda_a` 1.0, every lambda, K, top-p, horizon, N and seed as CURRENT. PCM relation, unknown mask, heads and VIB as PCM1. Student router as CURRENT: anchors from detached keys, distillation only, used at deployment.

## Known consequences, stated before any run
- The teacher plan stays trainable, so the pair losses (first-batch force 3-7 x in PCM1) can move it through pooling. PFK blocked that; PDV does not.
- Slot values lose the residual half's image summary. A recorded fixed-plan reading (AA2-DV) lost mAP on 3 / 3 seeds; COCO is already -.049 under PFK and -.059 under PCM1.
- Dense Slot Values was run only on COCO with the v6 base (S4 .553 -> .434, plan agreement .45 -> .41). CDV on T10W15, NUS and Flickr are first readings.
- PDV changes input, relation, local second-view term, loss form, key source and value source at once, so a pass or miss names no single cause.

## Decision rule (existing, vs CURRENT, final BIOG, validation queries -> full opt_train DB)
Screen: mAP >= -.008; U/N >= -.05; S4 >= 0; own lift rel >= -5 % every axis; codon AP at hash 0 >= -.005 every axis; near rel >= -5 % every axis; validity 1.0, length 15.
Advance additionally: U/N >= +.010 and pair down. Missing or non-finite input = INCOMPLETE, never a performance FAIL.
Reported, not gates: PDV - PCM1, PDV - PFK, CDV - CURRENT per metric. Their difference is one seed and no interaction test.

## Procedure, one pass
preflight -> PDV then CDV two-epoch Flickr smokes on one GPU under the input probes -> check (args, finite, eval on both rows, compact, PDV stats, heads moved, gradient ratio in [.1, 10]) -> 6 cells on 6 GPUs, run dirs on /data/yschoi/gdna_fixedh_route/pdv/result -> check cells -> 24 CPU scorer calls -> summary. No repeat, no rescue, no tuning. Latest start 2026-11-06 23:40 KST.
This run may end after 2026-11-07 00:00 KST. The midnight conclusion stands on evidence existing at midnight; this result is reported separately and extends nothing.
Nothing starts automatically afterwards. Seed 42 is a screen, not adoption; seeds 43 / 44 need a new user decision. A miss does not reject the user's hypothesis or other dense or relation designs.

## Boundaries
No official test, terminal, stageT/out, refit or approval-file access. No source edit while this stage imports the worktree. No deletion. CURRENT stays the comparator and the frozen recipe unless the user decides otherwise.
