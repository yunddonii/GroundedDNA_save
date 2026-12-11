# SVT — soft visual target without Plan Detach (SV) and CURRENT with the local dynamic temperature off (NDT), seed-42 screen

Written 2026-11-07, before any training command of this stage. No result of these two arms exists at this time. The stagePDS results (SVPD, PD) are known and motivate this stage.

## Instruction
User's message, verbatim: "1과 2를 동시에 실험하자."
It refers to the two items of my previous chat report, verbatim: "1. **Soft visual만, Plan Detach 없이 (3 cell):** Flickr의 Slot Specificity 하락은 Plan Detach에서 온 것으로 보여(단독 −.10), 빼면 나아질 수 있습니다." and "2. **CURRENT에서 dynamic τ만 끄기 (3 cell):** 충돌 감소가 soft target 때문인지 고정 τ 때문인지 가릅니다."
final_report_20261107 and decision_pdv_postdeadline_20261107 closed further training; this is a new user instruction, forwarded verbatim in experiment_reply.txt. It is after the deadline and is not counted back.

## Questions
SVPD lowered collisions on all three datasets, and changed three things at once: the local target, the local temperature and the plan's gradient.
Q1. Does the drop come from the soft target or from the static local temperature?
Q2. What does Plan Detach add or cost on top of the soft visual target? Includes COCO, which had no control.

## Arms (seed 42; CURRENT recipes; same length N44 / N9 / N9)
- SV = CURRENT + `--cibhash_local_target axis_soft --cibhash_local_target_tau 0.1`. No Plan Detach.
- NDT = CURRENT with the single token `--cibhash_dynamic_tau` removed. `--cibhash_dynamic_tau_skip_global` stays in the command and is inert.
Entry stageV6/fixed_sgp_lr05/storage_entry.py with the worktree trainer, as SVPD.
Comparators, no new scoring: CURRENT seed 42 (existing outputs, hash-0 decoding); SVPD and PD as stored in stagePDS/summary_pds.json and stagePDS/out/PDT/collision (PD exists on NUS and Flickr only).

## What differs, from source (loss_siglip2.py)
- CURRENT: slot 0 static (skip_global on all three parents); local slots τ_ij = .3 (1 + .3 cos), instance target.
- NDT: `_ttp_raw` None and `_dyn_alpha` 0 (lines 3496-3506), so every slot is static at .3. Instance target. No other reader of this flag in model, trainer, loss or config except the validator for a non-raw temperature space, which these recipes do not use.
- SV: slot 0 static as in CURRENT; every local slot takes the axis_soft branch (lines 1667-1679), which divides by static .3 and never reaches the dynamic branch. The values `_ttp_raw` and alpha are passed and unused.
So SV and NDT have the same temperature on every slot and differ only in the local target. SV − CURRENT = (SV − NDT) + (NDT − CURRENT), target step and temperature step, in that path order; no interaction is measured.
`--ntxent_dynamic_tau` is a different flag, is unchanged and stays in every arm. It is not what this stage turns off.
Every V6 run dir and route dir I scanned has `cibhash_dynamic_tau` True (420 of 420; the same scan finds True, so it can detect the flag). NDT is the first run with it off on these recipes.

## Not changed
Key and value source, routing space, both epsilons, marginals, every lambda, K, top-p, horizon, N and seed as CURRENT. Text-DNA target stays instance. Student router as CURRENT. No Plan Detach in either arm.

## Known consequences, stated before any run
- The soft target is softmax(cos of EMA-centred axis captions / .1), detached, over 2B − 1 rows, second view at cosine 1. SV writes the EMA once per training step. In the SVPD smoke the visual path ran only on training batches (140 of 140), so no validation caption reaches SV's target; the smoke checks this again by grad mode.
- A soft target at a tiny temperature with distinct captions equals the instance term at static temperature (check_svt.py), which is NDT's local term.
- COCO reads against SVPD only; NUS and Flickr also against PD. PD and SVPD ran with the same source and recipes; their digests are pinned.

## My expectations, not results
Recorded evidence on this temperature is thin: on v6 τ spans about .31-.39 and an earlier reading called it close to a rescaling (MODI 2026-10-28), so I expect NDT to move collisions less than SV. I also expect SV to keep most of SVPD's collision drop, because PD alone did not lower collisions on NUS and Flickr. For Flickr S4 I expect SV above SVPD, because PD alone was −.0996 and SVPD − PD was +.0368. I expect the action axis to stay down in SV, since that loss came with the target in SVPD. Any of these can be wrong; my "barely on primary" expectation last round was.

## Decision rule (existing, vs CURRENT, final BIOG, validation queries -> full opt_train DB)
Screen: mAP >= -.008; U/N >= -.05; S4 >= 0; own lift rel >= -5 % every axis; codon AP at hash 0 >= -.005 every axis; near rel >= -5 % every axis; validity 1.0, length 15.
Advance additionally: U/N >= +.010 and pair down. Missing or non-finite input = INCOMPLETE, never a performance FAIL.

## Separating reading (fixed now; descriptive, one seed, no test; not a gate)
Per dataset, for total pair collision and for P(collision given no shared label), on the same rows and scorers:
share = (CURRENT − NDT) / (CURRENT − SV), defined only when SV < CURRENT.
- share >= .5: the static temperature alone gives at least half of SV's drop.
- 0 < share < .5: the target step gives the larger part.
- share <= 0: the static temperature alone does not lower it.
- SV >= CURRENT: no drop to separate on this dataset.
Run-to-run noise at one seed is not measured here, and earlier single-seed gains have shrunk on repeat (PCT), so a small share or a small difference is not evidence of no effect.
Also reported, not gates: SV − NDT, SVPD − SV, PD vs CURRENT, trainer final mAP@R before bio projection.
S4, own, AP and near are caption-defined, and the soft target uses the same captions; mAP and P(collision given no shared label) do not depend on them.

## Procedure, one pass
preflight -> SV and NDT two-epoch Flickr smokes on one GPU under stageV1/smoke_probe.py and stageSVT/path_probe.py -> check (args, finite, eval on both rows, compact, first-batch input, Plan Detach off with a plan gradient, every train batch reaches the visual term and none without grad, registered target, temperature and alpha, slot 0 static, centring calls, first target soft on SV) -> 6 cells on 6 GPUs, run dirs on /data/yschoi/gdna_fixedh_route/svt/result -> check cells -> 24 CPU scorer calls (6 decoder calls at hash 0) -> summary. No repeat, no rescue, no tuning. Latest start 2026-11-08 00:00 KST.
A failed smoke caused by a defect of this stage's own checks may be repaired and re-smoked before any full cell starts, and that is reported. Once full cells start there is no repeat.
Nothing starts automatically afterwards. Seed 42 is a screen, not adoption; seeds 43 / 44 need a new user decision. A miss does not reject the user's hypotheses, soft labels in general, or other target temperatures.
Train-Deploy Agreement, Slot Similarity and Slot CLIPScore are not scored in this pass, as in the last rounds; they can be measured later from the checkpoints without training, and the report says so.

## Boundaries
No official test, terminal, stageT/out, refit, R2 or approval-file access. No source edit while this stage imports the worktree. No deletion. CURRENT stays the comparator and the frozen recipe unless the user decides otherwise.
