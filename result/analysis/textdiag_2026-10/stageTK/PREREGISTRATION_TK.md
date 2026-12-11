# TK pre-registration: entropy-adaptive top-k mask instead of the confidence-adaptive top-p mask on CURRENT-BU0 (arm BU0ETK)
(2026-12-09 02:4x KST; written before any TK command, cell or output exists. Files that exist before this one: the source change and
its focused tests (section 2.1), `validation/tk_source_mutants.py` with its output, and the running full-suite record `suite_20261209/`.)

## 0. Order and scope
- User order (2026-12-09, verbatim): "1. entropy-adaptive top-k를 실험해보자. 2. BU0에서 해석성을 확인해보고, `text_code_kl` 손실함수에
  대해서 다시 논의해보자." Item 1 = this stage. It accepts option A (T2) of the top-p contract v1
  (`review_20261207/topp_fix_design.md` 0fb68082). Item 2 is a separate stage (BI) with its own pre-registration.
- Base = CURRENT-BU0 (final recipe, user decision 2026-12-05). One arm, judged on its own against BU0, paired by seed.
- Validation only: trainer in-run eval (validation query vs opt-train DB, RAW codes) and the training-EMA codeword usage buffer of the
  saved checkpoints. No official / sealed test, no GF-projected DNA retrieval, no paper table (user decision 2026-12-07), no automatic
  adoption. Interpretability (SR) of this arm is a later descriptive family in stage BI, not part of this verdict.

## 1. Arm
- **BU0ETK** = the BU0 command of the same dataset / seed (`stageLRM/cmds/*BU0_N59_s*.cmd`, pinned in `stageLRM/PINS_LRM.txt`)
  + `--no_routing_adaptive_topp --routing_entropy_adaptive_topk`. Nothing else changes (the `--routing_adaptive_topp_min/max` values stay
  in the command and in args.txt but are inert: the model passes them to the router only when the top-p mask is active).
- `--no_routing_adaptive_topp` already exists (it turns BU0's block-4e confidence-adaptive top-p mask off). `--routing_entropy_adaptive_topk`
  is new (store_true, default off). The two together replace the mask; they are never stacked (the model and the trainer refuse the new
  flag while the top-p mask is active).
- Rule, per patch row P_n of the routing plan (after Sinkhorn, before any mask), router block 4f':
  q = P_n / r_n with r_n = sum of P_n; H = -sum q log q (0 log 0 = 0); k = clamp(floor(exp(H) + .5), 1, M) (M = 4 local slots);
  keep the k largest entries (ties to the lower slot index), zero the rest, rescale the kept entries to the row's pre-mask mass
  `target_row_sum` (not detached, as the top-p mask does). Rows with r_n <= 1e-12 are left unchanged. A non-finite or negative plan
  entry raises. No window, no dataset-specific value (BU0's top-p window is .6/.95 for COCO and Flickr and .4/.8 for NUS; this arm
  has no such setting).
- Properties checked in the tests (not assumed): k is non-decreasing in H; one-hot -> 1, uniform -> M; the boundary rows of the design
  note (.9,.05,.05,0 -> 1; .8,.2,0,0 -> 2; .7,.1,.1,.1 -> 3; .45,.45,.05,.05 -> 3; .5,1/6,1/6,1/6 -> 3; .4,.3,.2,.1 -> 4); row mass kept
  (also under UOT row sums .8x); the gradient of a dropped entry reaches it through the row mass.
- Where it acts: every router call that receives the model's router kwargs -- the caption-routed training plan (teacher), the
  student's free-router plan used at deployment / validation / extraction, and therefore the `postmask` plan-distillation target. The
  student's premask read (`routing_matrix_premask`) is before the mask and unchanged in definition.

## 2. Design facts fixed before any TK run
### 2.1 Code change (one tree, frozen from the smoke to the last table)
- `models/semantic_router.py`: `entropy_adaptive_topk_mask(P, target_row_sum)`; forward kwarg `entropy_adaptive_topk` (default False),
  block 4f' after 4f; refuses to combine with topk / topp / ambiguity top-k / adaptive top-p window / codebook choice / sparse OT /
  dustbin / perplexity top-k.
- `config.py`: `--routing_entropy_adaptive_topk`. `model_siglip2.py`: stores the flag, refuses a non-sinkhorn router, refuses an active
  top-p mask ("add --no_routing_adaptive_topp"), passes `entropy_adaptive_topk=True` in router_kwargs. `train_siglip2.py`:
  `_validate_entropy_topk_args` (called after `_validate_ek_args`, before the seed is set and the model is built) refuses the same
  combinations; the postmask validator accepts the new mask as a routing mask.
- Hashes at writing: config.py 5c2e34ee, models/semantic_router.py ad4eb5a0, model_siglip2.py d8621003, train_siglip2.py ad6b13b1,
  tests/test_stage_tk.py 5cdcd96f.
- Evidence so far: `tests/test_stage_tk.py` 45 passed; related existing tests (routing sparse OT, free router, train routing mode,
  stage EK) 129 passed; source mutant battery `validation/tk_source_mutants.py` (unmutated control 45 passed; 15/15 mutants detected:
  ceil rule, ties to the higher index, no mass restore, zero-mass rows masked, no finite check, no negative check, q_max instead of
  entropy, router refusal dead, router block dead, model kwarg not passed, model top-p refusal dead, model router-type check dead,
  validator not called, validator top-p check dead, postmask validator not accepting the mask). Planned: the full suite on this tree
  (`suite_20261209/`), compared with `stageEK/suite_20261208_final` (no new failure allowed).
- **Gate R2** (in the smoke): the BU0 Flickr s42 command replayed to e009 on the TK tree with the new flag off (tag BU0RPLTK);
  `stageTCX/nest_gate.gate(new = BU0 Flickr s42, ref = replay, 9)` must pass (header, rows 0..9 identical as strings, e004 / e009
  tensors bit-identical, sidecars). A limited check (one dataset / seed / prefix), the same as EK's.

### 2.2 Prior record (descriptive)
- Synthetic comparison of the two masks (`review_20261209/topk_combo_sim.py`, `topk_combo_check.py`; not model outputs). The existing
  `--routing_adaptive_topp_entropy` (v83a, entropy-scaled top-p threshold; old recipe, discarded) and `--routing_perplexity_topk` (v84a,
  k = ceil(exp(H)); no recorded result) are different rules (design note table rows T1-H and T2).

## 3. Endpoints, metrics and rules (fixed now)
- Endpoints: P = COCO e044, NUS e009, Flickr e009; L = e059 (own verdict). No best-epoch selection.
- Delta = BU0ETK - BU0 at the same epoch, by seed.
- **Harm rule** = the LRM / QR / EK D1-D4 rule unchanged, per dataset x endpoint: D1 mean dmAP@R >= -.008; D2 not all three dmAP@R < 0;
  D3 mean dunique >= -.05; D4 mean ddead <= +.05. "no harm" requires all four; a missing / non-finite main input = NOT ESTABLISHED.
  Endpoint verdict "no harm on all three" or "harm on <datasets>". "harm" = a rule failed, not a statistical deterioration.
- **Mechanism items** (checker, smoke and cells): epoch-0 `train_routing_mean_effective_k` finite, within [1, 4] and different from BU0's
  epoch-0 value; `val_routing_mean_effective_k` finite and within [1, 4] in every row.
- **Report only** (no expected direction, no verdict): train / val routing mean effective k, train / val fraction of top-1 patches,
  train / val free_plan_agree (teacher vs student premask argmax), eval base normalized entropy, duplicate rate, val codon_joint, train
  entropy, train quant, train text_code_kl, train plan distill, EMA effective codewords, EMA worst max ratio; an epoch curve of mAP@R /
  unique / dead / effective k at every 5th epoch (sensitivity reading, no verdict).
- **Reading.** "no harm on all three" at P and L means the change did not fail the guard on these validation readings. It does not show
  better routing, better or unchanged codon interpretability, official retrieval or other seeds.

## 4. Execution
- Stage `stageTK/` (`gen_tk.py`, `check_tk.py`, `table_tk.py`, `run_tk.sh`, `make_pins_tk.sh`, `cmds/`), derived from stageEK.
  `PINS_TK.txt` = the source and cache paths of PINS_EK (hashes recomputed) + tests/test_stage_tk.py + stageLRM/PINS_LRM.txt + the stage
  TK inputs; verified before and after every mode. No source edit from the smoke to the last table.
- `run_tk.sh smoke "Ga Gb"`: Gate R2 replay (1800 s) and the BU0ETK Flickr s42 stop-1 smoke (1200 s), then `check_tk.py smoke` ->
  `SMOKE_OK.json`. Smoke checks: args = BU0 args except paths / date / tag / stop / no_routing_adaptive_topp (False -> True), plus the new
  keys (`routing_entropy_adaptive_topk` = True for the arm, False for the replay; the two EK keys at their defaults); log header = BU0
  header; rows in order; train values finite; mechanism items. The checker is validated on the real smoke output before the cells:
  a real pass, and mutants on copies that must each fail.
- `run_tk.sh cells "G0..G5"`: COCO s42 / s43 / s44 on G0-G2 (7200 s each), NUS then Flickr for s42 / s43 / s44 on G3-G5 (7200 / 3600 s);
  a queue stops at its first failure; no retry. Then check, size caps (2 GiB per run), PIN verify, `CELLS_OK.json`, `table_tk.py` once.
- Disk: /home free floor 21,500 MiB for the smoke and 27,600 MiB for the cells (about 7 GB per arm; keeps >= 20 GB after). Nothing is
  deleted by the runner. If the floor is not met, the cells wait for a user disk decision.
- Recording: run dirs in main `result/`; at stage close one plan row + `mirror_main_bundles_20261209.sh stageTK` before the report;
  MODI entry after the table; supervision notified by reply-file entry before the smoke (direct user order, validation only).
