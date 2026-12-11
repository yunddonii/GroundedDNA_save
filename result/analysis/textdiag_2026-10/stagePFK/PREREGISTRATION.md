# PFK — Frozen CLIP Keys added to CURRENT (FK) and to Pair BCE + Uncertainty (PFK), seed-42 screen

Written 2026-11-06 20:47 KST, before any command of this stage. No result of these arms exists at this time.

## Instruction
User, verbatim: "바로 2를 수행해보자." Step 2 of my review: seed 42, 6 cells, "PCM1 + Frozen CLIP Keys" and "CURRENT + Frozen CLIP Keys" on the three datasets, values residual, no marginal relaxation, existing screen. The user skipped step 1 (router probe), so no router reading gates this stage. Supervision's 11-06 18:55 scope closed new combinations; a new user instruction takes precedence, and the order is forwarded verbatim in experiment_reply.txt.

## Application hypothesis (not measured)
Reading keys from frozen dense CLIP may make slots read the named region, so a caption pair pulls the same element rather than other patches; and the new pair losses cannot move a teacher plan that has no trainable input. My review expected a low chance of passing: the recorded dense gains are smaller than the guard gaps of PCM1. That expectation is not a result.

## Arms (seed 42; CURRENT recipes; same length N44 / N9 / N9)
- FK = CURRENT + `--routing_space clip_dense` + both Sinkhorn epsilons x .15. Entry stageV6/fixed_sgp_lr05/storage_entry.py with the worktree trainer.
- PFK = PCM1 (stagePCM/pcm_entry.py --mode p1, same relation npz, overlay, heads, beta) + the same flags.
- Epsilon, the AA2 transform of make_cmds_cb_nf.py: COCO 1.0 / .1 -> .15 / .015; NUS .5 / .1 -> .075 / .015; Flickr 1.0 / .1 -> .15 / .015.
Comparators: CURRENT seed 42 (existing outputs, hash-0 decoding); stored PCM1 seed 42 (stagePCM/summary_pcm.json).

## Not changed
Slot values stay the residual half (`--patch_value_source residual`). `--sinkhorn_lambda_a` 1.0, no `--text_code_kl_path notext`. Every lambda, K, top-p, horizon, N and seed as CURRENT. PCM relation, unknown mask, heads and VIB as PCM1.

## Known consequences, stated before any run
- Caption routing anchors become raw CLIP caption embeddings: no whitening and no text adapter on the routing path. The adapter still serves the text losses. This changes the "caption -> text adapter -> router" description and is a user decision if ever adopted.
- The teacher plan has no trainable input, so `lambda_wasserstein` .15 no longer trains it. The COCO W15 value was chosen under adapted routing.
- PFK changes input, relation, local second-view term, loss form, routing space and epsilon at once, so a pass or miss names no single cause.
- Frozen CLIP Keys alone has never run on NUS or Flickr; FK is that first reading.

## Decision rule (existing, vs CURRENT, final BIOG, validation queries -> full opt_train DB)
Screen: mAP >= -.008; U/N >= -.05; S4 >= 0; own lift rel >= -5 % every axis; codon AP at hash 0 >= -.005 every axis; near rel >= -5 % every axis; validity 1.0, length 15.
Advance additionally: U/N >= +.010 and pair down. Missing or non-finite input = INCOMPLETE, never a performance FAIL.
Reported, not gates: PFK - PCM1 and FK - CURRENT per metric. Their difference is one seed and no interaction test.

## Procedure, one pass
preflight -> PFK then FK two-epoch Flickr smokes on one GPU under the input probes -> check (args, finite, eval on both rows, compact, PFK stats, heads moved, gradient ratio in [.1, 10]) -> 6 cells on 6 GPUs, run dirs on /data/yschoi/gdna_fixedh_route/pfk/result -> check cells -> 24 CPU scorer calls -> summary. No repeat, no rescue, no tuning. Latest start 2026-11-06 23:00 KST.
Nothing starts automatically afterwards. Seed 42 is a screen, not adoption; seeds 43 / 44 need a new user decision. A miss does not reject the user's hypothesis or other dense or relation designs.

## Boundaries
No official test, terminal, stageT/out, refit or approval-file access. No source edit while this stage imports the worktree. No deletion. CURRENT stays the comparator and the frozen recipe unless the user decides otherwise.
