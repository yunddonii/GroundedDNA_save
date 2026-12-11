# Stage V8 round 9 — CPD = CURRENT + Plan Detach, the new default control (written 2026-11-24 17:30 KST, before any R9 smoke or cell)

**Status: submitted for the supervision's review. No smoke, no cell has run.** Validation rows only; no official / sealed / test access.

## 0. Source and scope
- **User order, 2026-11-24 (verbatim, item 1 of the message):** "1. `plan detach`를 default로 하자." It follows my report of the same day
  (HPSD result; Plan Detach named as the arm that eased the action axis and the train / deploy gap in the stored results).
- **What "default" is taken to mean here (my reading, stated so it can be corrected):** from now on the base recipe that later arms are
  built on and compared with is `CPD` = the frozen CURRENT seed-42 command of a dataset + `--routing_plan_detach_pool`, nothing else
  changed. The parser default of the flag is NOT flipped: flipping it would silently change every stored command, identity check and pin.
  CURRENT (without the flag) stays as the stored historical control; its results and verdicts are untouched.
- **This round only measures the new control.** seed 42 × COCO N44 (T10W15) / NUS N9 / Flickr N9 = 3 cells, after one Flickr smoke.
  One pass, no retry, no sweep. Seeds 43 / 44 of CPD are not part of this round (the user's decision; they are needed before CPD can
  serve as a three-seed control the way CURRENT does).
- **No source change.** Model, loss, trainer and parser are the round-7 bytes (model 8a641e92, loss edb8498f, config 30ca78e1, train
  72379617). The flag and its validator exist since 2026-10-28 (addendum PDT); its tests pass on the present source
  (`tests/test_routing_plan_detach_pool.py`, `tests/test_plan_detach_with_selective_distill.py`: 14 passed, log
  `r7_checks/related_tests_r9_cpd.log`). New: this file and the arm's registration in the stage tools (gen_step: one ARMS entry + route
  set; compare_step: ROUND7 set, ARMFLAGS, LIVE; check_step: two sets). Parser reference: the G1V13 identity run.
- **Storage:** as in rounds 7 / 8: /data is read-only; run directories under /home/yschoi/GroundedDNA/result; tmux state under
  `stageV8/r7_checks/tmux`. /home has 17G free; three cells ≈ 1.3 GB (HPSD's three cells: .28 + .28 + .77 GB).
- Kept: 5 slots / 15 nt / G0 / global-first; `siglip_cos`; Gumbel off; no per-axis rule.

## 1. What the flag does
The local slot pooling reads the OT plan without gradient. Every forward value is unchanged; the plan (caption anchors and routing keys,
through the router) is trained by the Wasserstein term alone; pooled values keep their gradient; distillation targets are untouched.

## 2. What the stored results say (2026-10-29, v6 base, seeds 42–44, validation; not the present recipe on COCO)
| | COCO (v6 base N44, without T10W15) | NUS N9 | Flickr N9 |
|---|---|---|---|
| val mAP@R | +.023 (3 / 3) | +.008 | +.001 |
| Train-Deploy Agreement | +.14 | +.12 | +.095 (3 / 3) |
| Mean Slot Specificity | scene axis −.23 (rule failed on that axis); action axis specificity +.149 | −.047; condition and action axes failed the 2-of-3 rule | −.058; condition and scene below −.05 on 2 of 3 seeds |
| Slot Similarity | — | +.051 | — |
- So the stored evidence is mixed: retrieval and train / deploy agreement improve, slot specificity falls on NUS and Flickr and on the COCO
  scene axis. The user's order adopts the flag as the default knowing these were reported; this round shows what the default costs and
  gains on the present recipe with the present scorers (E1, precision, U1, decoding AP, collision stages, usage, slot dependence).
- COCO has no stored run of the present recipe (T10W15) with the flag. NUS / Flickr have 10-29 runs of the same recipe + flag under an
  older source; they are not reused, so that all three cells share one source, one entry and one scorer set.

## 3. Readings and how they are used
- The existing chain: `run_step.sh smoke CPD` → `run_step.sh cells CPD "g0 g1 g2"` → the five validation scorers → `compare_step.py`
  → `check_step.py CPD` → `run_slot_redundancy.sh cells CPD` (reported only).
- `compare_step.py` prints the unchanged PREREGISTRATION_U2 reference screen against CURRENT seed 42. **It is reported, but it is not an
  adoption gate in this round:** adopting Plan Detach as the default is the user's decision, already made. The screen and the per-axis
  table say what changed. If the screen FAILs it is reported as FAIL, with the axes that lost.
- Reported per dataset, CPD − CURRENT seed 42: mAP@R; U/N and the K / RAW / BIOG stages; no-shared-label collision ratio; per axis E1,
  precision, U1 ratio, decoding AP (own-slot, other-slot mean, own-slot advantage), Slot Specificity; slots per patch and teacher / student
  agreement from the log; slot AMI. Axis losses are not hidden in means; the NUS action comparison notes that CURRENT seed 42 is the top
  of its seed range (.387 / .319 / .249).
- One seed: differences inside CURRENT's seed range are reported as such, not as effects.
- Smoke gates: the chain's existing ones; arm-specific live checks = the epoch-0 Wasserstein and instance terms differ from CURRENT
  (forward values are equal at step 0, the weights move differently afterwards); args.txt records `routing_plan_detach_pool True`.
- Time guards: the measured-step rule of run_step.sh from the smoke; no inherited value.

## 4. Not in scope
Seeds 43 / 44, any other flag, Selective Plan Distillation or Deploy-time Sparse OT on top, a sweep, caption-based mAP, official / sealed
test, changing CURRENT's stored results, flipping the parser default.
