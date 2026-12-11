# Stage V8 round 8 — HPSD = hard pooling + slot decoder together (written 2026-11-24 01:34 KST, before any R8 smoke or cell)

**Status: submitted for the supervision's review. No smoke, no cell has run.** Validation rows only; no official / sealed / test access.

## 0. Source and scope
- **User order, 2026-11-24 (verbatim, item 1 of the message):** "1. 1번을 진행해보자." It answers my proposal of the same day, direction 1:
  "HPL + SDC 결합을 한 번 시험" (3 cells, existing code and tests).
- **Arm:** `HPSD` = the frozen CURRENT seed-42 command of a dataset + the flags of BOTH round-7 arms, values unchanged:
  `--routing_pool_mode hard_top1 --cibhash_local_target none --cibhash_ntxent_slot_norm all --lambda_slot_recon 1.2 / 1.2 / .8`.
- seed 42 × COCO N44 / NUS N9 / Flickr N9 = 3 cells, after one Flickr smoke. One pass, no retry, no sweep, no other seed.
- **No source change.** Model, loss, trainer and parser are the bytes the supervision cleared for round 7 (model 8a641e92, loss edb8498f,
  config 30ca78e1, train 72379617). New: one focused test file for the combination, this file, and the arm's registration in the
  stage tools. Parser reference: the G1V13 identity run (round 7); the trainer's later logging-only change was cleared without re-smoke.
- **Storage:** as in round 7 (design Amendment 3): /data is still read-only; run directories under /home/yschoi/GroundedDNA/result.
  /home has 18 GB free; three cells ≈ 1.2 GB.
- Kept: CURRENT is the control; R7's verdicts (HPL, SDC: FAIL, not adopted) stand; 5 slots / 15 nt / G0 / global-first; `siglip_cos`; Gumbel off.

## 1. Why this one combination (from the stored round-7 logs; a hypothesis, not a result)
| reading, final epoch, validation pass | COCO | NUS | Flickr |
|---|---|---|---|
| slots per patch of the deployment plan, CURRENT | 2.89 | 1.93 | 3.19 |
| slots per patch, HPL | 3.07 | 1.99 | 3.32 |
| slots per patch, SDC (4 = every patch in every slot) | 3.97 | 2.53 | 3.84 |
| mean AMI between local slots' codewords (opt_train DB), CURRENT → SDC | .501 → .639 | .480 → .289 | .528 → .534 |
- With the local instance term removed (SDC), the plan spread to almost every slot on COCO and Flickr; the four slots then pool, and
  reconstruct, nearly the same patches. NUS, whose mask is sharper in the frozen recipe (top-p .4 – .8 against .6 – .95), stayed at 2.5 and
  is the only dataset where SDC met the aggregate items.
- HPL made the pooled patch sets exclusive but kept the instance objective; its slot dependence barely moved (.501 → .475, .480 → .469,
  .528 → .462).
- **Hypothesis H-R8:** a per-slot content objective needs slot-specific patch sets to make slot codes differ; each round-7 arm supplied
  one of the two. HPSD supplies both: under hard pooling the decoder's weights q are the hard weights (each patch is the target of
  exactly one slot, fallback slots excepted), whatever the soft plan does.
- **Stated risk:** without the local instance term the soft plan may again become nearly uniform; its argmax is then decided by small
  differences and may be unstable across views, epochs and teacher / student. The hard assignment would be exclusive but arbitrary.
  Readings for this are fixed in §3.
- This is one seed and three logs. The table shows an association, not a cause.

## 2. Checks before the cell
- `tests/test_pool_hard_slot_recon.py`, 3 tests (real parser / model / loss, synthetic CLIP), GDNA_NUM_SEMANTIC_PARTS=5: the decoder's
  weights are the weights the slots were pooled with (hard for a slot that won a patch, the soft column for a fallback slot; every
  non-zero row is the target of exactly one hard slot; the active count); the model's terms equal `slot_recon_terms` on those weights
  and differ from the soft-plan call; hard tokens, codes and pooling statistics equal the HPL-only model on the same state; plan, OT
  cost and distillation inputs equal the SDC-only model; the term's gradient reaches the plan (finite), the visual adapter and the
  decoder, not the quantiser; validator (Plan Detach still refused), log keys (4 + 10), loss total (global NT-Xent / 5 + λ × mean of
  the two views). 3 passed.
- Mutants on the scratch copy (`r7_checks/battery_r8.py`, `battery_r8.json`): 5 of 5 detected (decoder reads the soft plan; hard /
  fallback weights swapped; fallback slots get no weight; validator lets Plan Detach in; decoder reads shifted slots). Unmutated copy
  passes before and after.
- Commands: the three cells and the smoke differ from CURRENT only by the tag (and the smoke stop) and the seven arm tokens
  (gen_step.py re-read check).
- **Smoke** (`run_step.sh smoke HPSD`, Flickr, epochs 0–1), gates = the union of the HPL and SDC gates of round 7: the ten pooling
  statistics present, finite and in [0, 1] on training and validation columns; L_rec, L0, L_shuf present, finite and > 0 on training
  and validation columns; active share in [0, 1]; `train_loss_cibhash_ntxent` at epoch 0 differs from CURRENT; the decoder line
  "10 of 10 tensors in the optimizer"; the five scorers parse. Cell guards from the smoke's measured time.
- No full suite. Related files re-run with the new test (count reported at submission).

## 3. Readings and verdicts (fixed now)
- **Verdict:** the unchanged PREREGISTRATION_U2 reference screen against CURRENT seed 42 (compare_step.py / check_step.py).
- **Reported:** the 12 dataset × axis table (E1, precision, U1, decoding AP, coverage) for CURRENT / HPL / SDC / HPSD; mAP@R, U/N, pair
  and no-shared-label collision, S4, K → RAW → final and the codon-stage share, codewords used; HPSD − CURRENT (the verdict side),
  HPSD − HPL and HPSD − SDC (which part moved what; each is a whole-arm difference at one seed).
- **Mechanism, from the cell's own log (final epoch; validation columns, training beside):**
  - fallback rate per axis: > .05 on the final validation pass = that axis degenerate;
  - slots per patch of the plan (`routing_mean_effective_k`) and moved mass: do they approach 4 and .75 (a uniform plan)?
  - reconstruction: with a valid L0 and active share 1, L_rec < L0 and L_shuf > L_rec; otherwise "not shown" (pre-VQ reading only);
  - teacher / student pre-mask agreement (`free_plan_agree`), reported as pre-mask.
- **Slot dependence** (`run_slot_redundancy.sh cells HPSD`, existing scorer, written once): mean AMI on db and val, per-slot entropy and
  usage. Reported only; a lower AMI alone is not a separation of meanings.
- **H-R8 is supported in this setting only if**, on ≥ 2 of 3 datasets: mean AMI on the opt_train DB is below both CURRENT's and
  SDC's, AND the aggregate items below hold. A lower AMI with failing aggregate items = "slots differ more, meanings not better".
- **Candidacy for a later seed decision** (≥ 2 of 3 datasets; not an adoption), against CURRENT:
  - aggregate items: precision up on ≥ 3 of 4 axes; E1 not down on ≥ 3 of 4; mean decoding AP ≥ CURRENT − .01; no-shared-label collision
    ≤ CURRENT; mAP@R ≥ CURRENT − .008; mechanism not degenerate and reconstruction condition met;
  - **axis guard, defined now (round 7 left it open):** an axis is blocked when the stage's usage scorer (first 1,000 opt_train rows,
    `u2_usage.py`) gives fewer codewords used than CURRENT on that slot AND that axis's decoding AP or coverage is below CURRENT. The
    full-DB count is printed beside it and decides nothing. The patch-share form is not used (CURRENT has no such reading).
- **Reading limits:** one seed, validation rows, descriptive. More unique codes, fewer collisions, a lower AMI or a low reconstruction
  loss are not success criteria. The no-shared-label proxy rests on coarse labels. The result concerns this fixed setting.
- **What happens next is the user's decision.** My proposal of 2026-11-24, recorded here and not yet a decision: if HPSD does not meet
  the candidacy, stop structural changes of the local slots and return to the deferred caption-based evaluation.

## 4. Execution
- `GDNA_TMUX_STATE_DIR=<abs>/stageV8/r7_checks/tmux tmux_run.sh v8_HPSD_smoke bash stageV8/run_step.sh smoke HPSD <gpu>`, then, after
  the supervision's clearance, `tmux_run.sh v8_HPSD_cells bash stageV8/run_step.sh cells HPSD "<3 gpus>"`; GPUs checked idle at launch.
- After the chain: `run_slot_redundancy.sh cells HPSD`, `check_step.py HPSD`, one table (`table_r8.py`, written once), MODI entry, report.
