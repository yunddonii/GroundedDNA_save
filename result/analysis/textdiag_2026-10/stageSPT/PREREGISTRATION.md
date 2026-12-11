# SPT — soft visual target + Plan Detach with the dynamic temperature kept on the local slots, seed-42 screen

Written 2026-11-08, before any training command of this stage. No result of this arm exists at this time. The stagePDS (SVPD, PD) and stageSVT (SV, NDT) results are known and motivate this stage.

## Instruction
User's message, verbatim: "진행"
It answers my chat report's question, verbatim: "위 3 cell 실험을 진행할지". The recommendation it refers to, verbatim: "**Soft visual + Plan Detach에 dynamic τ를 유지한 설정**을 권합니다. 현재 코드는 soft target일 때 dynamic τ를 건너뛰므로 코드 수정이 필요합니다. PCM 때처럼 overlay로 하면 소스 트리는 그대로 둘 수 있습니다."
Forwarded verbatim in experiment_reply.txt. It is after the deadline and is not counted back. The other question in that report (official scope a / b / c) was not answered and is untouched.

## Question
SVPD is the closest soft setting on mAP and S4, and it uses the static local temperature only because the axis_soft branch skips the dynamic one. In stageSVT the static temperature alone cost mAP on all three datasets.
Q. If the dynamic temperature is kept on the local slots, does SVPD get mAP or S4 back, and does it keep its collision drop?

## Arm (seed 42; CURRENT recipes; same length N44 / N9 / N9)
SPT = the SVPD command, token for token, with another entry, route and tag. So the args are CURRENT + `--routing_plan_detach_pool --cibhash_local_target axis_soft --cibhash_local_target_tau 0.1`, the same args as SVPD.
The only difference from SVPD is one branch of the loss, delivered as an overlay:
- `stageSPT/overlay/loss_siglip2.py` is built by `build_overlay.py` from the pinned worktree file with two exact hunks. The worktree file is not edited.
- In the axis_soft branch, when the dynamic inputs are present, the visual logits divide by τ_ij = .3 (1 + .3 cos(raw captions of this slot)), the same formula and the same caption input as the instance branch of CURRENT, instead of static .3. Slot 0 stays static (it never takes this branch and skip_global is on). The soft target, its .1 temperature, the masks and everything else are unchanged.
- The second hunk adds a counter of which form ran.
Entry `stageSPT/storage_entry.py` = stageV6/fixed_sgp_lr05/storage_entry.py + the pinned overlay as the loss module + `spt_entry.json` in the run dir. It keeps that name because the unchanged input probe accepts only that entry name.
Model, trainer, config, data and scorers are the worktree files, unchanged. The state dict has the same keys as SVPD, so scorers load runs through the default path.

## What the args cannot show
SPT's args.txt equals SVPD's except tag and paths, so args cannot tell the two apart. The evidence is therefore: `spt_entry.json` per run (overlay digest, loss module path, counters; dynamic local-slot terms must equal 4 × steps × epochs and static ones 0), and in the smoke, the returned loss of real training batches compared with hand computations of both forms.

## Known consequences, stated before any run
- τ_ij rises with caption similarity, so a similar-caption pair's logit shrinks for the same cosine, while the soft target asks that pair to score high. The two act on the same pairs in opposite directions. I cannot predict the net effect from separate arms; the last round already showed separate-arm sizes do not add.
- The second view has cosine 1 with its own caption, so its τ_ij is .39. The instance form of CURRENT has the same value there.
- At a tiny target temperature this form equals CURRENT's local term (check_spt.py).
- The queue line of that branch stays static; the recipes have no queue and the args check refuses one.

## My expectations, not results
mAP above SVPD on COCO and NUS, because NDT alone lost mAP there; Flickr unclear, SVPD is already at CURRENT there. Most of SVPD's collision drop kept, because the target step was the larger part in stageSVT (share .24 / .01 / .17), though weaker repulsion of similar-caption pairs could raise collisions. S4 above SVPD on COCO and NUS, not on Flickr. The action axis stays down. I expect the screen to still fail on most datasets. Two of my expectations were wrong last round, so any of these can be wrong.

## Decision rule (existing, vs CURRENT, final BIOG, validation queries -> full opt_train DB)
Screen: mAP >= -.008; U/N >= -.05; S4 >= 0; own lift rel >= -5 % every axis; codon AP at hash 0 >= -.005 every axis; near rel >= -5 % every axis; validity 1.0, length 15.
Advance additionally: U/N >= +.010 and pair down. Missing or non-finite input = INCOMPLETE, never a performance FAIL.

## Readings (fixed now; descriptive, one seed, no test; not gates)
Per dataset, same rows and scorers:
- recovered = (SPT − SVPD) / (CURRENT − SVPD) on mAP and on S4, defined only when SVPD < CURRENT: the share of SVPD's shortfall that keeping the dynamic temperature gets back.
- kept = (CURRENT − SPT) / (CURRENT − SVPD) on pair and on P(collision given no shared label), defined only when SVPD < CURRENT: the share of SVPD's drop still there.
- SPT − SVPD: the temperature step (same target, same Plan Detach).
- SPT − PD on NUS and Flickr: the target step at the same dynamic temperature, both with Plan Detach. PD does not exist on COCO.
Also reported: CURRENT, PD, SVPD, SV, NDT as stored, not rescored; trainer final mAP@R before bio projection.
Run-to-run noise at one seed is not measured here, and earlier single-seed gains have shrunk on repeat (PCT). S4, own, AP and near are caption-defined, and the soft target uses the same captions; mAP and P(collision given no shared label) do not depend on them.

## Procedure, one pass
preflight -> one two-epoch Flickr smoke under stageV1/smoke_probe.py and stageSPT/path_probe.py -> check (args against CURRENT and against the SVPD smoke, finite, eval on both rows, compact, first-batch input equal to the SVPD smoke, Plan Detach on with no plan gradient, every train batch reaches the visual term and none without grad, registered target, temperature and alpha, slot 0 static, centring calls, first target soft, overlay loaded, counters exact, returned loss equals the dynamic hand form and not the static one, first-row train loss differs from the SVPD smoke) -> 3 cells on 3 GPUs, run dirs on /data/yschoi/gdna_fixedh_route/spt/result -> check cells -> 12 CPU scorer calls (3 decoder calls at hash 0) -> summary. No repeat, no rescue, no tuning. Latest start 2026-11-08 12:00 KST.
A failed smoke caused by a defect of this stage's own checks may be repaired and re-smoked before any full cell starts, and that is reported. Once full cells start there is no repeat.
Nothing starts automatically afterwards. Seed 42 is a screen, not adoption; seeds 43 / 44 need a new user decision. A miss does not reject the user's hypotheses, soft labels in general, or other temperatures.
Train-Deploy Agreement, Slot Similarity and Slot CLIPScore are not scored in this pass; they can be measured later from the checkpoints without training, and the report says so.

## Boundaries
No official test, terminal, stageT/out, refit, R2 or approval-file access. No edit of worktree source while this stage imports it. No deletion. CURRENT stays the comparator and the frozen recipe unless the user decides otherwise.
