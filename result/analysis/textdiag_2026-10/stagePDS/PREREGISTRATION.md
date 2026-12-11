# PDS — Plan Detach added to Pair BCE + Uncertainty (PPD) and to soft NT-Xent on CURRENT (SVPD, STPD, SBPD), seed-42 screen

Written 2026-11-07, before any training command of this stage. No result of these arms exists at this time. Scratch caption tables on opt_train rows informed the target temperature and are stated below.

## Instruction
User's message, verbatim: "1. 우선 PairBCE+Uncertainty 실험에 plan detach를 실험해줘.
2. `Soft NT-Xent 9 cell` 을 plan detach와 함께 실험해줘.
3. `Soft label`과 `PairBCE + Uncertainty`를 결합할 수는 없을까?"
"Soft NT-Xent 9 cell" refers to my previous chat answer: CURRENT + soft target, 3 arms (visual path only, text-DNA path only, both) x COCO / NUS / Flickr, seed 42, target temperature .1. Item 3 is a question, answered in chat; no run comes from it. final_report_20261107 and decision_pdv_postdeadline_20261107 closed further training; this is a new user instruction, forwarded verbatim in experiment_reply.txt. It is after the deadline and is not counted back.

## Application hypotheses (not measured)
PPD: PCM1's pair losses act on plan-pooled tokens with a first-batch force 3-7 x today's. PFK blocked their way into the plan and was the first arm with collisions down and S4 up on all three; PDV did not block it and kept no S4 gain. PPD cuts only the pooling gradient and keeps the trainable teacher, caption adapter, epsilons and Wasserstein gradient.
Soft arms: a caption-based target gives image pairs that share an element a pull between 0 and 1, where today they are plain negatives. Plan Detach keeps that pull out of the plan.
My expectations, not results: PPD keeps part of PCM1's collision drop; COCO mAP and the action axis stay at risk. Soft arms act on slot 2 or condition, scene and action, and barely on primary. Identical generic phrases ("standing", "plain backdrop") can pull many images together and raise collisions on those slots. Recorded Plan Detach alone: COCO base mAP +.023, scene −.23; NUS S4 −.047; Flickr S4 −.058. The recorded evidence is weak: separate-arm sizes underpredicted PFK.

## Arms (seed 42; CURRENT recipes; same length N44 / N9 / N9)
- PPD = PCM1 (stagePCM/pcm_entry.py --mode p1, same relation npz, overlay, heads, beta) + `--routing_plan_detach_pool`.
- SVPD = CURRENT + `--routing_plan_detach_pool --cibhash_local_target axis_soft --cibhash_local_target_tau 0.1`. Entry stageV6/fixed_sgp_lr05/storage_entry.py with the worktree trainer.
- STPD = CURRENT + `--routing_plan_detach_pool --text_hash_ntxent_target axis_soft --text_hash_ntxent_target_tau 0.1`.
- SBPD = CURRENT + all of the above flags.
Comparators: CURRENT seed 42 (existing outputs, hash-0 decoding); stored PCM1 (stagePCM/summary_pcm.json); stored PFK (stagePFK/summary_pfk.json); PD = the existing CURRENT + Plan Detach seed-42 runs on NUS and Flickr (td1_nus / td1_flickr V6fK64apG0PSPDT_N9_s42; args differ from CURRENT only by the flag and parser additions), scored here with the same scorers, no training, not a gate. COCO has no T10W15 + Plan Detach run and none is added, so on COCO the soft target and Plan Detach cannot be separated.

## Not changed
Key and value source, routing space, both epsilons, marginals, every lambda, K, top-p, horizon, N and seed as CURRENT. PCM relation, unknown mask, heads and VIB as PCM1. Student router as CURRENT: anchors from detached keys, distillation only, used at deployment.

## Known consequences, stated before any run
- With Plan Detach the plan is trained by the Wasserstein term alone; the pooled values keep their gradient and every forward value is unchanged (tests/test_routing_plan_detach_pool.py). The pair losses still reach the keys, because keys and values are one tensor.
- `--cibhash_local_target axis_soft` skips the dynamic-temperature branch on local slots: dynamic temperature is replaced there, a bundled change. The global slot keeps its instance target and its setting.
- Target = softmax(cos of EMA-centred axis captions / .1), detached. Visual path: 2B − 1 rows with the self entry masked and the second view keeping cosine 1. Text-DNA path: B rows, own caption included. No has_text mask inside the target. The EMA mean differs from the opt mean used in the scratch tables; the two paths share one EMA, updated once per call, so SBPD updates it twice per step.
- These target paths ran only on old recipes with Gumbel on and never on v6. Old records: `bc` local soft inert; `codsoft` text soft at .2 mAP −.038 / −.007 / −.022, Flickr code→axis −.040 / −.028 / −.041. The caption file, recipe and temperature differ here.
- Scratch caption table at B 64, τ .1 (self / other images sharing a word / other images sharing none; text-path form): COCO primary .90 / .08 / .02, action .49 / .25 / .26; NUS condition .35 / .64 / .01; Flickr scene .69 / .05 / .26. Most no-word mass on action and Flickr scene is identical generic phrases. This describes captions, not a model.
- Each arm changes several things at once. A pass or miss names no single cause.

## Decision rule (existing, vs CURRENT, final BIOG, validation queries -> full opt_train DB)
Screen: mAP >= -.008; U/N >= -.05; S4 >= 0; own lift rel >= -5 % every axis; codon AP at hash 0 >= -.005 every axis; near rel >= -5 % every axis; validity 1.0, length 15.
Advance additionally: U/N >= +.010 and pair down. Missing or non-finite input = INCOMPLETE, never a performance FAIL.
Reported, not gates: P(collision given no shared label), PPD - PCM1, PPD - PFK, soft arm - PD (NUS, Flickr). Differences are one seed and no interaction test. The relation and the soft target share vocabulary with S4, own and AP; mAP and P(collision given no shared label) do not depend on it.

## Procedure, one pass
preflight -> PPD, SVPD, STPD, SBPD two-epoch Flickr smokes on one GPU under the input probes and stagePDS/path_probe.py -> check (args, finite, eval on both rows, compact, PPD stats, heads moved, gradient ratio in [.1, 10], pooled tokens read no plan gradient, soft branch ran on every batch with the registered target and temperature, first target soft) -> 12 cells on 6 GPUs (4 COCO on 4 GPUs; 8 NUS and Flickr in 2 sequential lanes), run dirs on /data/yschoi/gdna_fixedh_route/pds/result -> check cells -> 48 CPU scorer calls -> 8 comparator scorer calls -> summary. No repeat, no rescue, no tuning. Latest start 2026-11-08 00:00 KST.
A failed smoke caused by a defect of this stage's own checks may be repaired and re-smoked before any full cell starts, and that is reported. Once full cells start there is no repeat.
Nothing starts automatically afterwards. Seed 42 is a screen, not adoption; seeds 43 / 44 need a new user decision. A miss does not reject the user's hypotheses, soft labels in general, or other target temperatures.

## Boundaries
No official test, terminal, stageT/out, refit, R2 or approval-file access. No source edit while this stage imports the worktree. No deletion. CURRENT stays the comparator and the frozen recipe unless the user decides otherwise.
