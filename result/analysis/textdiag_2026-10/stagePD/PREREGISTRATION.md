# Stage PD pre-registration — two-stage caption-free student router with transport-plan distillation (2026-10-13)

Written 2026-10-13 KST before any Stage PD cell (gate and smoke included). Branch `text-diag-2026-09`, worktree
`/home/yschoi/gdna_textdiag`. User decision 2026-10-13: "두 단계 고정 라우터 + 수송 계획 증류 (StableMoE·LbC) 을 시도해보자"
(survey shortlist B.1, `SURVEY_routing_gap_2026-10-13.md`). Off-protocol exploration, not a paper result. Unsupervised: COCO
categories are used for evaluation only.

## Why
The deployed router routes every image with one fixed anchor set (the codebook means), while training routes with each
image's own caption anchors. Losses on the caption-routed forward do not carry over to deployment (D4; Stage 3 / 3-C), and
the one lever that moved deployed object codes was applying a caption loss on the caption-free forward (K1d0, COCO only).
StableMoE (Dai et al., ACL 2022) learns a lightweight router by distillation, then freezes it and trains the rest under it.
Learning by Cheating (Chen et al., CoRL 2019) trains a privileged teacher, then a sensor-only student on its own states.
Mapping: teacher = the caption-routed transport plan (privileged: captions); student = a caption-free router.

## Mechanism (code: `--free_router anchors`, `--lambda_plan_distill`, `--free_router_freeze_epoch`)
- **Student** (`FreeAnchorRouter`): 4 learned queries read the image's own routing keys (detached) with one cross-attention
  and give the 4 local anchors, axis-centred like caption anchors; the unchanged Sinkhorn router (same epsilon, same
  unbalanced marginals, same confidence-adaptive top-p mask) turns them into the plan. Built from its own generator: the
  global RNG and every shared parameter are identical to the base run (test 2).
- **Distillation** (stage 1, while captions route): per patch, KL(teacher row || student row) of the pre-mask Sinkhorn plans
  (rows renormalised over the 4 local slots), teacher detached, keys detached; rows without a caption and patches without
  teacher mass excluded. The gradient reaches only the student (tests 7, 8). λ = 1.0.
- **Deployment**: wherever captions do not route (evaluation, extraction, scorers) the student's anchors replace the codebook
  means (detached). This holds in both arms.
- **Stage 2** (PD2 only, from epoch E): the student is frozen (requires_grad off, grads cleared, so Adam skips it; test 10) and
  every training forward routes with it; captions remain loss targets (text_code_kl, text_hash_ntxent, xmodal_commit) on
  the now caption-free training forward; no distillation. The codebook EMA is fed by student-routed tokens.
- E = 20 of 39 epochs (half; Sinkhorn epsilon at epoch 20 = .53 on the cosine 1.0 → 0.1 schedule over 40).

## Arms (COCO N39, seeds 42–44; 6 cells + gate + smoke)
| arm | base + delta | cells |
|---|---|---|
| PD1 | S2c + `--free_router anchors --lambda_plan_distill 1.0` (one stage; the student only routes deployment) | 3 |
| PD2 | PD1 + `--free_router_freeze_epoch 20` (two stages) | 3 |

Base = the Stage S2 S2c N39 cells (same commands, tag and flags only; `stagePD/make_cmds.py`). Reference row, no verdict:
S2cK1d0 N39 (addendum 2 of Stage K1′). Verdict per arm vs the S2c base; PD2 additionally reported vs PD1 (effect of stage 2).

## Endpoints (deployed codes, validation rows, v3 reference; same scorers as Stage K1′ addenda 1–3)
- **Primary P-DELTA_obj:** ΔS_obj (mean codon R over primary + secondary object axes) ≥ T = .18 on 3/3 seeds vs base.
- **Secondary, pooled:** mean ΔS_obj ≥ .18 and ≥ 2/3 seeds > 0.
- **Secondary, object axis (declared now, before the cells; motivated by the 2026-10-13 dataset analysis and the K1d0
  person-split check):** primary-object axis R alone, mean Δ ≥ .18 and 3/3 seeds > 0. Reported with the person-split
  readings (person words removed / person words only) as description.
- **P-ROBUST:** the global-differs stratum keeps the sign of ΔS_obj on 3/3 seeds.
- **P-RET:** Δ validation mAP@R (3-seed mean) ≥ −.008 pass; −.008 to −.03 user zone; < −.03 stop.
- **P-HEALTH:** per seed, dead ≤ max(.30, base + .05) and unique ≥ base − .08.
- **Mechanism (descriptive):** training-log `free_plan_agree` (argmax agreement of student and teacher plan rows), d4d6
  caption-routed vs deployed codeword agreement and deployed codeword S, slot-token cosine, D7c slot-1 object grounding
  on COCO masks, COCO-category label lift (evaluation only).
- n = 3 seeds; descriptive; no significance test.

## Readings fixed in advance
- PD1 passes, PD2 not → the distilled student alone carries the caption plan to deployment; stage 2 hurts.
- PD2 passes, PD1 not → the transfer needs the rest of the network to train under the deployed router (StableMoE claim).
- Student agreement high (free_plan_agree ≥ .6) but S unchanged → F-PD1: the caption-free plan can imitate the teacher's
  patch assignment, but the codes do not gain object specificity from that alone.
- PD2 health fails (dead up / unique down) → F-PD2: stage-2 instability, report and stop that arm.
- Claim level: a COCO screen only. Any pass goes to the stability protocol (COCO N44, NUS N4/N9, Flickr N4) under a new
  addendum before anything is called a result.

## Procedure
1. Full suite (`tmux pd_suite`): no FAILED test outside `stagePD/known_failures.txt` (the 38 known failures of Stage K1′/T12).
   New tests `tests/test_free_router.py` (31); sandboxed mutant battery `stagePD/mutants_pd.json` (14/14 killed, worktree untouched).
2. Source digests pinned in `stagePD/SOURCE_DIGESTS.txt` before the gate; re-checked after the last cell; no source edit meanwhile.
3. Gate: the S1v Flickr seed-42 command unchanged → `log.csv` byte-identical to `td1_flickr_S1v_N4_s42`.
4. Smoke (real one-cell, COCO, 2 epochs, freeze at 1): args.txt carries the three flags plus `hash_target_mode siglip_cos`,
   `use_gumbel_softmax False`; log.csv has `train_loss_plan_distill` > 0 at epoch 0 and = 0 at epoch 1; `train_free_plan_agree`
   in [0, 1]; the stage-2 line in the log; the checkpoint holds `free_router.*` and loads with strict=True.
5. Cells: 6 queues, at most two experiments per GPU, 10,800 s timeout per cell.
6. Post (declared before the cells finish): A3 v2 S2 axes with stratified readings (`precheck/global_stratified.py`),
   d4d6, labels, D7c, slot structure, person split; a guard that every arm checkpoint holds `free_router.*` (the scorers load
   with strict=False); reducer `stagePD/summarize_pd.py`; best copies pruned; bundle
   `/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/`.

## Amendment 1 (2026-10-13 21:3x KST, before any arm cell; the chain stopped at the smoke check)
- The first chain run passed the suite (38 failed = the known set, 1,631 passed) and the gate (log.csv byte-identical), ran the
  smoke cell, and stopped in the smoke CHECK: its Python imported `slot_role_probe` (which prepends the main tree to
  sys.path) before `model_siglip2`, so it rebuilt the model from the MAIN tree, which has no student, and reported the
  student tensors as unexpected. Every scorer used by the post job imports the worktree model first (recorded provenance
  for A3 v2; explicit comments in d7c/slot_structure); the defect was in the check only. Fixed: worktree model imported
  first and asserted; the rebuilt model must hold the student.
- The check also expected 2 log rows; `--stop_after_epoch 2` trains epochs 0, 1, 2 (3 rows). Fixed: 3 rows, distillation
  > 0 at epoch 0 and = 0 at epochs 1 and 2. The smoke log itself showed distill .0026 at epoch 0 (Sinkhorn epsilon 1.0:
  near-uniform plans), 0 at epoch 1, student-teacher argmax agreement .35 at epoch 0 (chance .25).
- Epoch count: an N39 cell trains epochs 0–39 (40 rows). PD2 therefore has stage 1 = epochs 0–19 and stage 2 = epochs
  20–39 (20 each). The validator's "freeze_epoch >= stop_after_epoch" refusal is one epoch conservative (it refuses a
  freeze at the last epoch, which would leave one stage-2 epoch); it does not touch these arms. No source change.
- The chain is re-run unchanged otherwise (the gate and smoke cells are skipped as existing; their checks run again).

## Amendment 2 (2026-10-13 22:4x KST, AFTER the cells; changes where three numbers come from, not any rule)
- All 6 cells ran to epoch 39 (rc 0; checkpoint guard 6/6). Their in-training mid-evals were all skipped: the extraction
  guard (`extraction_siglip2.py`) accepted only codebook_mean | memory | predictor and raised on 'free_router' (the trainer
  catches mid-eval errors and logs a warning), so log.csv has no eval_* values (mAP@R, unique, dead) for these runs. The
  smoke check did not look for eval columns; that gap is recorded here. Training is unaffected except that the skipped
  mid-eval no longer iterates its two DataLoaders, so the global RNG (and with it the data order) departs from the base run
  after epoch 4 — a different random stream, not a systematic difference.
- Fix (source, after the cells, nothing running): the guard also accepts 'free_router' (text-free: anchors from the image's
  own routing keys). Test 16 added (encode_split on a student model equals the deployment forward); mutant M15 killed
  (15/15); full suite: 38 known failures, 1,632 passed, no new failure. New pin `SOURCE_DIGESTS_amend2.txt` (differs from
  the first pin only in extraction_siglip2.py and tests/test_free_router.py).
- The three P-RET / P-HEALTH inputs of the arms come from an offline replay of the trainer's own mid-eval function on each
  final (epoch-39) checkpoint (`stagePD/offline_mideval.py`: same dataset call, same split carve, same metric functions, epoch
  from the checkpoint). Positive control: on the base run S2c N39 s42 it reproduces the logged final row exactly (mAP@R
  .6116235453736354, mAP .5700232615610141, unique .4464444, dead .040625). The reducer reads these values only when a
  log.csv final row has none, and labels the source per run.

## Addendum A (2026-10-14 KST, before its cells): PD1 stability
User decision 2026-10-14 ("PD1 안정성을 확인하자"). Cells: PD1 (S2c + `--free_router anchors --lambda_plan_distill 1.0`) at
COCO N44, NUS N4, NUS N9, Flickr N4, seeds 42–44 (12). Base = the Stage S2 S2c cells at the same length. All runs (arms and
bases) re-scored on this tree (pin `SOURCE_DIGESTS_amend2.txt`). Object axes as Stage K1′ addendum 3: COCO/Flickr primary +
secondary, NUS primary only. T: COCO .18, NUS .15, Flickr .10 (reported only).
- Endpoints per setting: primary P-DELTA_obj 3/3; pooled (mean ≥ T, ≥ 2/3 > 0); object-axis (primary-object R, mean Δ ≥ T,
  3/3 > 0); P-ROBUST (global-differs stratum > 0 on 3/3); P-RET; P-HEALTH; as in the PD pre-registration.
- Stability reading declared now: PD1 already missed the primary 3/3 at COCO N39 by .007, so it cannot reach the claim level
  of addendum 3 (primary pass at both COCO and both NUS lengths) from this protocol. This protocol instead asks whether the
  readings PD1 DID pass at N39 hold: **secondary stability = pooled AND object-axis readings pass, with P-RET and P-HEALTH,
  at COCO N44 and at both NUS lengths** (Flickr reported). A primary claim would need a new pre-registration with more
  seeds. NUS scene-axis R is reported as description (the 2026-10-13 dataset analysis puts NUS labels in the scene field).

## Addendum B (2026-10-14 KST, before its cells): PD1 + K1d0 (PDK)
User decision 2026-10-14 ("PD1 + K1d0 를 결합하자"). PDK = PD1 + `--text_code_kl_share 0.0 --text_code_kl_path notext`
(K1d0's flags). With the student present, the extra caption-free forward that K1d0 uses is routed by the student, so the
own-caption text_code_kl lands on the student-routed (= deployed) slot tokens. That forward's anchors are detached, so this
loss does not reach the student; the plan distillation still trains it alone. COCO N39, seeds 42–44 (3 cells).
- Verdict vs the S2c base with the PD endpoints. Descriptive comparisons: PDK − PD1 (what K1d0 adds to the student router)
  and PDK − K1d0 (what the router adds to K1d0), each per seed with means.
- Readings fixed now: PDK − PD1 pooled ≥ .18 → additive. PDK ≈ PD1 and ≈ K1d0 → the two act on the same deficit (deployed
  slot-1 anchors not pointing at the object). PDK health or retrieval below PD1 → interference.

## Procedure for A and B
Tree unchanged since amendment 2 (suite2: no new failure; mutants 15/15). Gate again on this tree (S1v Flickr seed 42 →
log.csv byte-identical). Real smoke = Flickr N4 seed 42 with the PDK flags (5 epochs, so the epoch-4 mid-eval runs). It
checks the flags in args.txt; eval_* columns non-empty in the last row; no "skipped due to error"; plan distillation > 0
and text_code_kl > 0 in every epoch; and that the checkpoint holds the student and loads into a worktree-built model.
Then 15 cells over the free GPU slots, spread first, at most two per GPU, 10,800 s per cell. Post: the same scorers as PD,
plus a check that every run's last log row has eval values. Reducer `stagePD/summarize_pd_b.py`.

## Amendment 3 (2026-10-14 13:5x KST, before any addendum A/B arm cell)
- The first addendum chain passed the gate and then the smoke CELL failed after 11 s. The trainer's check on the extra
  caption-free forward (used by K1d0's `--text_code_kl_path notext`) accepted only codebook_mean | memory | predictor and
  refused 'free_router'. This is the second closed list of routing modes; the first was the extraction guard of amendment 2.
- A whole-tree search for routing-mode lists found no further one in the source or in the scorers. `scripts/eval_heldout_caption_foils.py`
  expects codebook_mean, but this stage does not use it; it is noted here.
- Fix: one module-level constant `train_siglip2._DEPLOYMENT_ROUTING_MODES` (codebook_mean, memory, predictor, free_router)
  used by that check; test 17; mutants M16/M17 killed (17/17); new pin `SOURCE_DIGESTS_amend3.txt` (differs from amend2 in
  train_siglip2.py and the test file only); full suite `pdb_suite3` is gated in the chain; gate and smoke rerun under new
  tags (td1_flickr_PDgate3_s42, td1_flickr_PDKsmoke2_s42). The failed smoke run directory is kept in the bundle under
  failed_smoke_b/. No arm cell had started; the rules of addenda A and B are unchanged.

## Addendum C (2026-10-14 KST, before its cells): post-mask teacher target (PD1m)
User decision 2026-10-14 ("teacher router의 top-p mask 이후의 plan을 student router가 배우지만, student router는 top-p mask가
없는 것으로 … 실험을 진행해줘"). Motivation: the mask diagnostic (bundle `mask_diag/`) showed that matching pre-mask rows does
not make the post-mask rows match (teacher keeps 1.9 slots per patch, the student 2.9; the student's rows are much flatter).
- PD1m = PD1 + `--plan_distill_target postmask`. The loss target is the teacher's plan AFTER the confidence-adaptive top-p
  mask (`local_routing_matrix`, rows renormalised over the 4 local slots, detached). The student side of the loss is its
  PRE-mask plan, which is dense and differentiable; a post-mask student would give log 0 and no gradient on slots its own
  mask dropped. "The student has no mask" refers to the loss only. At deployment the student's anchors still go through the
  same router, mask included, as in PD1.
- Cells: COCO N39 and N44, seeds 42–44 (6). Verdict vs the S2c base at the same length with the PD endpoints; PD1m − PD1
  is descriptive. At N44 the S2c, PD1 and PD1m networks are bit-identical (all shared checkpoint tensors equal for S2c vs
  PD1, verified 2026-10-14), so PD1m − PD1 isolates the student's target. At N39 PD1's network differs by the random stream
  (amendment 2).
- Mechanism readouts declared now: student slots kept per patch after the mask, teacher–student kept-set Jaccard, student
  post-mask mass on the teacher's kept slots (mask diagnostic, 500 validation rows); slot overlap, slot cosine, NMI.
- Readings fixed now:
  - The student's kept slots fall toward the teacher's (≤ 2.3) and slot overlap and cosine fall below PD1, with S_obj and
    retrieval within the PD1 range → the post-mask target fixes the softness side effect.
  - Kept slots fall but S_obj drops ≥ .10 below PD1 → sharper but wrong routing (top-1 agreement was only .46).
  - No change in kept slots → the student cannot sharpen from image keys alone.
- Procedure: tree pin `SOURCE_DIGESTS_amend4.txt` (new tests 18–20, mutants M18–M20, 20/20 killed); full suite `pdc_suite4`
  gated; gate on the S1v Flickr seed-42 cell; real smoke on Flickr N4 seed 42 with the PD1m flags (eval columns, no
  swallowed mid-eval error, distillation > 0 every epoch, student loads); 6 cells; post into `stagePD/c/`; reducer
  `summarize_pd_c.py`.

## Addendum D (2026-10-14 KST, before its runs): student router without teaching (offline, frozen base networks)
User decision 2026-10-14 ("'student router w/o teaching' 실험 착수", plan accepted). Question: does PD1's deployed gain need the
caption TEACHER, or does any per-image anchor module give it?
- Basis: PD1's network is bit-identical to the S2c base, so students are trained on the S2c checkpoints with the network
  frozen (`stagePD/offline_student.py`). Checks: every saved network tensor equals the base; the P-off loss equals the
  trainer's loss_plan_distill on the first batch; a slim base checkpoint replays the logged eval row exactly.
- Variants (same student module and init as PD1): U0 untrained; U1 text-free per-slot two-view contrastive (the recipe's
  cibhash term with the caption-based dynamic temperature off); U2 the recipe's own-caption text_code_kl through student
  routing (K1d0's loss, no plan teaching); Poff = PD1's plan distillation trained offline (positive control).
- Steps = the online student's update count (COCO N44 6,300; NUS N9 1,470); Adam at proj_lr with the online per-epoch cosine
  values; Sinkhorn epsilon fixed at the checkpoint's final value (online students saw the anneal — a known difference that
  Poff vs PD1 measures).
- Bases: S2c COCO N44 and NUS N9, seeds 42–44 → 24 students. Reference rows: S2c (codebook-mean routing), PD1 online.
- Scoring: the PD scorers (A3 v2 S2 axes + stratified readings, person split, d4d6, labels, D7c on COCO, slot structure, mask
  diagnostic) and retrieval by `offline_mideval.py`. Endpoints as addendum A per dataset (T COCO .18, NUS .15).
- Readings fixed now (per dataset, means of 3 seeds, n = 3, no test):
  - Poff within .10 of PD1 on S_obj (else offline training is not a valid stand-in; stop reading U0–U2).
  - Poff − U0 ≥ T and Poff − U1 ≥ T on S_obj (pooled rule) → the caption teacher is needed; text attribution supported.
  - U0 or U1 within .10 of Poff → the gain comes from a per-image anchor module, not from captions.
  - U2 vs Poff → whether captions must teach the PLAN, or a caption loss through student routing suffices.

## Addendum E (2026-10-14 KST, before its cells): runs with 5-epoch checkpoints (user order; epoch sensitivity)
User order 2026-10-14: every future experiment saves checkpoints every 5 epochs and reports epoch sensitivity of retrieval,
interpretability and slot similarity, because the best epoch can differ from the pre-decided N. New flag
`--epoch_checkpoint_every 5`: slim checkpoints (no frozen-CLIP storage, about 56 MB) + sidecar + args.txt in
`<run>/epoch_ckpt/e<eee>/` at e = 4, 9, 14, … (tests in `tests/test_epoch_checkpoint.py`, mutants M21–M25, 25/25 killed;
pin `SOURCE_DIGESTS_amend5.txt`).
- Cells: PD1m (`--plan_distill_target postmask`) + `--epoch_checkpoint_every 5` at COCO N44, NUS N19 and Flickr N19, seeds
  42–44 (9). N19 is new for NUS and Flickr: their earlier N (4/9) gave the student few updates, and the effect grew with
  updates. The N19 commands are the N9 commands with `--stop_after_epoch 19 --sinkhorn_schedule_horizon 20` (tag changed).
- The network equals the S2c base of the same length and seed, so each checkpoint is scored twice: with the student (args.txt
  as saved) and with codebook-mean routing (a sibling directory whose args.txt has no student). Both curves come from one run.
- Per checkpoint: retrieval (mAP@R, unique, dead; student from the run's own mid-eval, base by offline_mideval),
  interpretability (S_obj, primary-object R, scene R; D7c and label lift on COCO), slot similarity (slot cosine, overlap, NMI,
  student kept slots).
- Reading: per dataset, the epoch of best retrieval and of best S_obj under each routing, and how far they are from the
  pre-decided N. Within-run epochs carry this run's epsilon schedule (horizon N+1), so a best epoch e < N is a candidate, to be
  confirmed by a run at N = e before adoption. Descriptive, no test.

## Addendum F (2026-10-15 KST, before its cells): short stage 2 with the PD1m student (PD2s)
User decision 2026-10-15 ("1. 시작"). PD2 (freeze at 20 of 39) collapsed the slots (unique −.09, cos .91). Addendum E showed the
student keeps 3.0 slots per patch even at epoch 34 under the pre-mask target, so a short stage 2 is tested with the post-mask
student (PD1m) and two lengths: PD2s35 = PD1m + `--free_router_freeze_epoch 35` (stage 2 = epochs 35–44, 10 epochs) and PD2s40
(freeze 40, 5 epochs). Both with `--epoch_checkpoint_every 5` (standing order). COCO N44, seeds 42–44 (6 cells). No source change
(pin `SOURCE_DIGESTS_amend5.txt`).
- Verdict vs the S2c N44 base with the PD endpoints; descriptive vs PD1m N44 (same network up to the freeze, bit-identical through
  epoch 34 / 39 checkpoints — that identity is checked in post).
- Readings fixed now: (a) P-HEALTH passes (unique ≥ base − .08) AND retrieval ≥ PD1m AND S_obj within .05 of PD1m → a short stage 2
  keeps the PD2 gains without the collapse; (b) unique falls ≥ .08 already at PD2s40 → the collapse is immediate, not cumulative, and
  stage 2 is dropped; (c) retrieval ≤ PD1m → stage 2 has no benefit worth its cost. Epoch curves (checkpoints 4..44) are reported as
  in addendum E; the stage-2 checkpoints (39, 44 for s35; 44 for s40) show the slot cosine / kept-slot trajectory after the freeze.
- Procedure: gate (S1v Flickr seed 42 byte-identical), smoke = Flickr N4 seed 42 + PD1m + freeze 2 + epoch ckpts (stage-2 line at
  epoch 2, distillation 0 after it, eval columns, student loads), 6 cells one per GPU, post into `stagePD/f/` with the E scorers
  (student + codebook-mean per checkpoint) and the D-style verdict at the final checkpoint; reducer `summarize_pd_f.py`.

## Addendum G (2026-10-15 KST, before its cells): codebook size 64 (the codon bottleneck)
User decision 2026-10-15 ("각 codebook의 codeword를 64개로 변경해보는 실험"). Motivation: with K = 128 and 4^3 = 64 codons, at least two
codewords per codebook share a codon; measured on COCO N44 the 4-slot codeword tuples are unique at .70–.81 while the codon codes
are unique at .44–.45. K = 64 removes the forced collision without changing the 30-bit budget.
- Arms: K64 = S2c + `--codebook_size 64`; K64m = K64 + PD1m (`--free_router anchors --lambda_plan_distill 1.0 --plan_distill_target
  postmask`). Both + `--epoch_checkpoint_every 5`. COCO N44, seeds 42–44 (6 cells). No source change (pin amend5).
- Endpoints vs the S2c N44 base (K = 128): the PD endpoints plus the codon-collision readout (unique codeword tuples vs unique codon
  codes, per-slot codewords used, and a direct count of distinct codons per codebook).
- Readings fixed now: (a) K64 unique codon codes rise toward the tuple uniqueness and retrieval stays within −.008 → the codon
  stage was the bottleneck and K = 64 is a candidate default; (b) retrieval falls > .008 → the 128 codewords carry retrieval
  information that 64 cannot, and the bottleneck must be solved at the codon stage instead (the user's 6-base proposal); (c) K64m
  vs K64 shows whether the student's gains survive the smaller codebook.
- Procedure: same chain pattern (gate, smoke = Flickr N4 seed 42 K64m, 6 cells one per free slot, post with the E scorers into
  `stagePD/g/`, reducer `summarize_pd_g.py` = the E reducer over the K64 arms plus the final-checkpoint verdict).

## Addendum H (2026-10-15 KST, before its runs): student imitates the caption ANCHORS instead of (or with) the plan
User proposal 2026-10-15: since every image has its own caption embedding, let the student imitate the per-image caption anchors; plan
imitation alone may leave the slots undistinguished. Evidence for the concern (addendum D slot structure, COCO N44 / NUS N9): the
teacher's caption routing has slot cosine .59 / .59, overlap .22 / .15, 1.85 / 1.55 slots per patch, while every student (Poff, PD1,
U2) deploys at cosine .72–.78, overlap .34–.48, 2.1–2.7 slots: the plan loss constrains per-patch rows, not the anchors' distinctness.
- Variants, offline on the frozen S2c networks as addendum D (same steps, optimiser, schedule): A = minimise 1 − cos between the
  student's anchors and the teacher's adapted, axis-centred caption anchors (`text_part_tokens[:, 1:]` after `_axis_center_local`),
  caption-bearing rows only; AP = plan KL (pre-mask, as Poff) + the anchor term. COCO N44 and NUS N9, seeds 42–44 (12 students).
  Reference rows: S2c, Poff (addendum D), PD1. Smoke: 3-step CPU runs of A/AP/Poff; the Poff plan term equals the trainer's loss.
- Readouts: the D scorers plus the mask diagnostic; and the anchor fidelity (1 − cos at the start ≈ .996 for the untrained student).
- Readings fixed now: (a) A or AP deploys at slot cosine / overlap closer to the teacher's (cos ≤ .70, overlap ≤ .35) with S_obj
  within .05 of Poff and retrieval within −.008 → anchor imitation restores the slot distinctness the plan loss leaves out; (b) A
  alone loses S_obj by ≥ .10 vs Poff → the anchors' predictable part does not carry the routing, the plan does; (c) AP ≈ Poff on
  everything → the anchor term is redundant. Precedent: Stage 3-C P-head (anchor regression from the GLOBAL image feature) raised
  codeword S but not codon S and cost .10 unique; A differs by predicting from patch keys with attention and by regressing in the
  adapter space the router uses.
- Procedure: `run_offline_h.sh <q>` waits for the F cell on slot q, then runs `offline_jobs_h.txt` (stride 3) on that GPU; post =
  the D post over the H runs into `stagePD/h/` with reducer `summarize_pd_h.py` (the D reducer over arms S2cOSA / S2cOSAP with Poff
  and PD1 as references).

## Amendment G-1 (2026-10-15 12:0x KST, during the G cells; disk full)
The root filesystem filled up (0 MB free) around 11:50–11:55 KST: running cells' checkpoints, an earlier batch's best copies and
other sessions' temp files. Effects found so far: (1) G cell K64 s42 finished all 45 epochs (log complete, eval rows at every
5th epoch) but its final torch.save was truncated (18.9 MB). Its slim epoch checkpoint e044 was written before the final save
and verified intact (loads, sha256 matches its sidecar); a slim checkpoint of epoch e reproduces the full one (smoke and replay
checks of addendum E), so the final checkpoint was restored from e044 with a new sidecar (role recorded), the truncated file
deleted, and the run moved and registered as the queue would have done. (2) The F post job failed on the full disk (no output
directory); it is re-run unchanged. (3) Running cells (K64 s44, K64m s42–44) and three H offline students logged ENOSPC errors in
caught paths (DataLoader temp files, a mid-eval). Each is validated after it ends: every epoch checkpoint loads with a matching
sidecar, eval columns present at every mid-eval epoch, final checkpoint loads. Any run failing that check is re-run, not repaired.
Space was freed by deleting my own scratch copies (3.2 GB) and the best-checkpoint copies of finished PD runs (7.2 GB; manifest
`prune_manifest_pd_fg_emergency.tsv`). No rule of addendum G changes.

## Addendum I (2026-10-15 KST, before its cells): K64 + online AP student (K64ap)
User order 2026-10-15 ("[K64 + AP student] 진행"). Addendum H showed offline that adding anchor imitation to plan imitation (AP)
keeps the object-axis gain and lowers the student's slot cosine (COCO .72 vs Poff .75; NUS S_obj +.47, the best). Addendum G showed
K64m (K = 64 + PD1m) has the best retrieval so far (+.034). This addendum trains the AP student online on the K64 recipe.
- New source (one term, tests in `tests/test_free_router.py` (21)–(26), mutants M26–M32; pin `SOURCE_DIGESTS_amend6.txt`):
  the model exposes `free_teacher_anchors` = the axis-centred caption anchors the router used in this forward (detached; None
  without captions and in stage 2); `--lambda_anchor_distill` adds λ · mean(1 − cos(student anchor, caption anchor)) over caption
  rows and local axes; gradient reaches only the student; it requires `--free_router anchors` and `--lambda_plan_distill > 0`.
  Differences from the offline AP (stated, not tested): the online teacher anchors are centred with the caption part mask (the
  offline target used no mask; identical when all four local parts are present), and the plan target is post-mask (PD1m) where the
  offline AP used pre-mask.
- Arm: K64ap = K64m + `--lambda_anchor_distill 1.0` (λ 1.0 = the offline AP weight, plan and anchor terms equal). COCO N44, seeds
  42–44, `--epoch_checkpoint_every 5` (3 cells). The network is the K64 base of the same seed (the student only routes at deployment
  and receives no other gradient), so each checkpoint is scored with the student and with codebook-mean routing as in addendum E.
- Comparators: K64m (single delta: the anchor term) and K64 (base). Endpoints as addendum G (PD endpoints, P-RET, P-HEALTH vs K64)
  plus slot structure (slot cosine, overlap, NMI), kept slots per patch, the anchor fidelity column `free_anchor_cos`, and the
  codon map readout of addendum J.
- Readings fixed now (final checkpoint, means of 3 seeds; descriptive, no test): (a) student slot cosine ≤ K64m − .03 AND S_obj
  within .05 of K64m AND retrieval ≥ K64m − .008 → the anchor term adds slot distinctness online at no cost; K64ap becomes the
  candidate student; (b) S_obj falls ≥ .10 vs K64m → the anchor term trades object specificity (as A alone did on NUS); (c) within
  .03 / .05 / .008 of K64m on cosine / S_obj / retrieval → redundant online. Epoch curves reported as in addendum E.

## Addendum J (2026-10-15 KST, before its cells): the codeword → codon one-to-one loss back on, at K = 64
User order 2026-10-15 ("[codeword → 코돈 1대1 손실 다시 켜기] 진행"). Addendum G: at K = 64 the learned codeword → codon map still
merges codewords (48–60 distinct codons of 64 per codebook in the codeword-only decode). The existing Sinkhorn bijection
(`--lambda_codeword_codon_sinkhorn`, v106; uniform marginals over the K active codewords and the 64 codons, entropic OT, loss =
expected codon NLL under the plan; eps .1, 30 iterations, no warm-up) has been 0 in every recipe since; at K = 128 it could only
force 2:1 merges, at K = 64 a one-to-one map is feasible. No source change; `tests/test_codeword_codon_bijection_k64.py` pins its
behaviour in this recipe (reaches only the codon heads; the EMA codebooks are buffers), mutants M33–M34.
- Caveat fixed now: the term decodes the bare codeword, while each local slot's codon is decoded from codeword + gate · global
  codeword (gate ≈ .999 in K64m). Measured on K64m s42 (1,000 validation rows): the per-sample local codon equals the codeword-only
  decode for 81–87 % of samples; codons per used codeword 1.38–1.47; codewords per used codon 1.59–1.64. The readout below
  measures both maps.
- Arms (λ .1, the value of the v106b candidate): K64b = K64 + `--lambda_codeword_codon_sinkhorn 0.1`; K64mb = K64m + the same.
  COCO N44, seeds 42–44, `--epoch_checkpoint_every 5` (6 cells). Comparators: K64 and K64m (single delta each).
- Readout (`codon_map_readout.py`, final checkpoint, mid-eval validation rows; also on K64, K64m, K64ap and the S2c N44 K = 128
  base): distinct codons in the codeword-only decode, per codebook per sample codewords / codons used, H(codon | codeword),
  H(codeword | codon), codons per codeword, codewords per codon, share equal to the codeword-only decode, unique ratios of codeword
  tuples and codon codes. Plus the PD endpoints, retrieval, health and slot structure.
- Readings fixed now (means of 3 seeds; descriptive, no test): (a) codeword-only distinct codons ≥ 62 of 64 per codebook AND the
  trainer's unique codon codes (eval_unique_code_ratio, final row) rise ≥ .03 over the comparator AND retrieval ≥ comparator − .008
  → the one-to-one loss removes the collision at no cost; candidate default; (b) codeword-only distinct codons reach ≥ 62 but unique
  codon codes rise < .03 → the gated global codeword decides the emitted codons; the next lever is the global gate (plan R4 / 4c),
  not the bijection; (c) retrieval falls > .008 → the merge carried retrieval information; (d) codeword-only distinct codons stay
  < 62 → λ .1 is too weak at this length (reported; no tuning within this addendum).

## Procedure for I and J
Chain `run_pd_ij_chain.sh`: suite6 record (no new failure vs the known list), mutants 34/34, pin amend6 unchanged; gate = S1v Flickr
seed 42 byte-identical; smoke = Flickr N4 seed 42 + K64 + PD1m + anchor term + bijection + freeze 2 + epoch checkpoints (flags in
args.txt, eval columns, `train_loss_anchor_distill` > 0 before the freeze and 0 after, `train_loss_codeword_codon_sinkhorn` > 0,
epoch_ckpt/e004 present, student loads, the anchor term equals 1 − `free_anchor_cos`); then 9 cells (K64ap, K64b, K64mb × seeds
42–44) on free GPU slots (at most 2 per GPU), 10,800 s per cell. Post `post_pd_ij.sh` into `stagePD/ij/` with the E scorers (student
+ codebook-mean per checkpoint for K64ap and K64mb; one routing for K64b) and the codon map readout; reducer `summarize_pd_ij.py`.

## Amendment IJ-1 (2026-10-15 15:3x KST, after the smoke, before any I/J arm cell)
The smoke check "the anchor term equals 1 − `free_anchor_cos`" failed on log.csv (.7282 vs 1 − .2674). Cause: the trainer logs every
column as (Σ batch value × batch size) / dataset size while one batch per epoch is not counted, so every logged column carries the same
factor s; here loss + cos = .995556 on both pre-freeze epochs (equal to 1e-8). The per-batch identity holds; the check is replaced by
"loss + cos equal on both pre-freeze epochs and in (0.98, 1]". All other smoke checks passed (gate byte-identical; plan and anchor
terms > 0 before the freeze and 0 after; bijection > 0 and falling 4.00 → 1.31; eval columns; epoch checkpoint e004; student loads;
K = 64). No rule of addenda I/J changes; no source change.

## Addendum K (2026-10-15 KST, before its cells): codon collision on K64ap — global codeword removed and codon-head structure
User decisions 2026-10-15: treat the collision through (1) the codon-stage global codeword (remove it, not weaken it) and (2) the codon-head
structure (separate classifier per base, or a recurrence in which earlier bases decide how later bases are generated). Gw (learnable weak
gate) is not run.
- Evidence fixed before the cells (no training; `gate_grad_probe.py`, `codon_stability.py`, K64 / K64ap final and epoch checkpoints):
  (i) the learnable gate rises monotonically in all three K64ap seeds, logit 4.60 → 5.19 (e4) → 6.27 (e24) → 6.76 (e44), i.e. .990 → .9988;
  per-term gradients on the gate (20 training batches at e4/e24/e44): `text_hash_ntxent` and `dna` push it up, `quant` weakly up,
  `codon_joint` down, `cibhash_ntxent` and every other term exactly 0 (the per-slot contrastive acts before the codon stage). The rise is
  Adam's fixed-size step on a consistently signed tiny gradient (1e-6), so a weakly initialised learnable gate is not guaranteed to stay
  weak over 6,000 steps (the earlier "stays at .045–.064" came from 5-epoch Flickr runs). (ii) Codeword-only codon map of K64: per-position
  base entropy 1.98–2.00 bits of 2, mutual information between positions .02–.05 bits, 50–56 distinct codons of 64 (random assignment
  ≈ 41): positions are balanced and independent; nothing coordinates them jointly. (iii) Per sample, the global codeword changes 17–25 %
  of local codons (codewords per used codon 1.62 vs ≈ 1.22 for the codeword-only map). (iv) K64ap codeword-only codons change for 20–30 %
  of local codewords between consecutive checkpoints even late in training.
- New source (pin `SOURCE_DIGESTS_amend7.txt`; tests `tests/test_codon_head_structure.py` (24), mutants M35–M45):
  `--codon_head_structure {shared, per_position, tree}` (default shared = bit-identical). per_position: positions 1 and 2 get their own
  Linear(chunk, 4); tree: position 1 has 4 classifiers selected by base 0 and position 2 has 16 selected by (base 0, base 1); forward
  uses the hard prefix, training adds the straight-through term Σ_a (soft_a − sg(soft_a)) · logits_a (value 0) so gradient reaches the
  earlier position; every new classifier starts as a copy of the shared one (no RNG drawn; step 0 equals the legacy head); the exact
  64-codon joint p0(a)·p1(k|a)·p2(m|a,k) is exposed and `codon_joint` uses it when present (legacy product otherwise). Refused with:
  Gumbel, text-anchor / residual / full-linear / hidden / adapter / interleave / chunk-norm heads, the fixed concept layout, and the
  codeword-level codon losses (their joint is a product of per-position softmaxes). The text codon path uses the same head; its
  continuous code is the conditional at its own prefix.
- Arms (each K64ap + delta; COCO N44, seeds 42–44, `--epoch_checkpoint_every 5`; 12 cells): G0 = `--disable_global_gate`;
  PS = `--codon_head_structure per_position`; TR = `--codon_head_structure tree`; TRG0 = TR + G0. Comparator K64ap (addendum I scoring);
  interaction read from TRG0 vs G0 and TRG0 vs TR.
- Endpoints: collision = per-sample local codewords per used codon (codon map, 1,000 mid-eval validation rows), unique codon codes
  (trainer `eval_unique_code_ratio`, final row), codeword-only distinct codons, H(codon | codeword); retrieval mAP@R and dead (student
  routing, own mid-eval); S_obj, R_primary, slot cosine / overlap; P-HEALTH vs K64; per-epoch curves (addendum E scorers); codon
  stability (distinct codons and codon-change share per checkpoint; gate value).
- Readings fixed now (final checkpoint, means of 3 seeds; descriptive, no test): collision falls := codewords per codon ≤ 1.35 OR
  Δunique ≥ +.03. (a) collision falls AND ΔmAP@R ≥ −.008 AND |ΔS_obj| ≤ .05 → candidate; (b) collision falls AND ΔmAP@R < −.008 →
  trade-off, user decision; (c) codewords per codon > 1.50 AND Δunique < .015 → the lever does not reach the collision. Expected (stated
  so it can be wrong): G0 lowers codewords per codon toward the codeword-only value (≈ 1.2) at a retrieval / S_obj risk (COCO S2c K128
  G0: −.0065 mAP@R; Flickr 4-G: codon S down); PS → (c); TR alone is limited by the per-sample global shift; TRG0 lowest collision.
- Procedure: `run_pd_k_chain.sh` (suite7 no new failure; mutants 45/45; pin amend7; gate PDgate9 = S1v Flickr s42 byte-identical; smoke
  PDKHsmoke = Flickr N4 s42 K64 + PD1m + anchor term + tree + G0 + epoch checkpoints: flags, eval columns, plan / anchor / codon_joint
  terms > 0, e004, student and prefix classifiers load, prefix classifiers diverged from the shared copy; 12 cells on free slots, at most
  2 per GPU, 10,800 s each); `post_pd_k.sh` into `stagePD/k/` (E scorers for student + codebook-mean per checkpoint; codon map on the 12
  final runs; codon stability on the 12 runs + K64ap); reducer `summarize_pd_k.py`.

## Addendum L (2026-10-16 KST, before its cells): matched text-OFF for K64apG0, NUS, and the N39 length
User decisions 2026-10-16: G0 adopted (candidate K64apG0, interpretability-centred); run items 1–3 of the claim-ladder check ("1-3을 바로
진행해보자"). No source change (pin `SOURCE_DIGESTS_amend7.txt`).
- Cells (S2c recipe + `--codebook_size 64` + `--epoch_checkpoint_every 5`; seeds 42–44; 12 cells):
  1. COCO N44 K64G0OFF = + `--disable_global_gate --disable_text_supervision` (the plan's OFF: all text blocked, codebook-mean routing in
     training and deployment; no student is possible without text) — the matched P-TXT reference of K64apG0 N44 (addendum K run).
  2. NUS N9 K64apG0 = + PD1m student + `--lambda_anchor_distill 1.0` + `--disable_global_gate`; NUS N9 K64G0OFF (its matched OFF). N9 because
     the NUS student effect peaked at epoch 9 (addendum E).
  3. COCO N39 K64apG0 (the second length of the stability rule; horizon 40).
- Smoke before the batch (the OFF path is new on this recipe): Flickr N4 s42 K64G0OFF — flags in args.txt, 5 log rows, eval columns at the
  last row, no "skipped due to error", epoch_ckpt/e004, the model loads.
- Endpoints (deployed codes; scorers of addenda E/K): S_obj (codon and codeword; COCO = mean R of primary + secondary object, NUS = primary
  object), S4, per-axis R, P-A3 (S4 > 0 with CI excluding 0, R > 0 on ≥ 3 of 4 axes, per seed), retrieval (mAP@R, unique, dead), codon map,
  slot structure, epoch curves; within-network student − codebook-mean.
- Readings fixed now (descriptive, n = 3, no test):
  P-TXT(COCO N44) := S_obj(K64apG0) − S_obj(K64G0OFF) ≥ .18 per seed, 3/3, at the codon level (codeword level reported);
  P-TXT(NUS N9) := the same with T = .15;
  stability (COCO N39): P-A3 on 3/3 AND student − codebook-mean ≥ .18 on 3/3; P-TXT at N39 is read against the OFF N44 run's e039 checkpoint
  and labelled "OFF with the N44 epsilon schedule" (no OFF N39 cell);
  P-RET is reported against the OFF and against K64ap (COCO); the user has accepted the G0 retrieval cost.
  If P-TXT fails on COCO or NUS, the claim "text supervision creates the slot-specific codes" is not supported at that dataset (plan F1).
- Procedure: `run_pd_l_chain.sh` (pin amend7; smoke; 12 cells on free slots, at most 2 per GPU, 10,800 s each); `post_pd_l.sh` into
  `stagePD/l/` (student + codebook-mean per checkpoint for K64apG0 runs; one routing for OFF runs, without the caption-routing diagnostics
  d4d6 / mask_diag; codon map and codon stability on the 12 final runs; count check); reducer `summarize_pd_l.py`.

## Addendum M (2026-10-16 KST, before its cells): NUS second length (N14) for K64apG0 and its matched text-OFF
User decision 2026-10-16 ("B를 수행"). The stability rule needs two lengths; NUS had only N9 (addendum L: P-TXT 3/3). N14 = the addendum-L N9
command with `--stop_after_epoch 14 --sinkhorn_schedule_horizon 15` (horizon N+1), seeds 42–44: NUS N14 K64apG0 and NUS N14 K64G0OFF (6 cells,
5-epoch checkpoints e4/e9/e14). No source change (pin amend7); no smoke (both paths ran in addendum L at N9; only the length changes).
- Readings fixed now (descriptive, n = 3, no test): P-TXT(NUS N14) := codon-level S_obj (primary-object R) of K64apG0 − matched OFF ≥ .15 on 3/3
  seeds (codeword reported); P-A3 on 3/3; NUS stability holds iff P-TXT holds at both N9 (addendum L, met) and N14. Retrieval, per-axis R,
  student − codebook-mean, epoch curves and the codon map are reported as in addendum L.
- Procedure: `run_pd_m_chain.sh` (pin; 6 cells on free slots, 10,800 s each); `post_pd_m.sh` into `stagePD/m/` (same scorers and count check as
  addendum L); reducer `summarize_pd_m.py`.

## Addendum N (2026-10-16 KST, before any endpoint run): plan step 2 (codon → word decoding) and the axis-permutation control
User decision 2026-10-16 ("A와 C를 수행"). Written before any decoding of the endpoint checkpoints and before the permutation cells.
### A. Codon → caption-word decoding of the deployed codes (`codon_word_decoding.py`, no training)
- Per checkpoint: deployment forward (no captions) on the cache's training rows (opt_train_rows) and held-out rows (train_all − opt, the
  A3 validation rows); per S2 axis a distinctive vocabulary from the TRAINING captions (≥ 3 letters, no stop words, df ≥ 20 and ≥ 2× every
  other axis, top 100); for each local slot m and axis j a smoothed frequency dictionary P(word | slot-m code) (alpha 1, min support 10;
  `heldout_codon_decoding.decode_slot`) read on the held-out rows: per-image AP of the word ranking, averaged (concept mAP). Outputs the 4 × 4
  matrix D[slot, axis] (codon and codeword level), the shuffled-code floor and the own-slot advantage D[j, j] − mean_{m≠j} D[m, j].
  Tool check (done before this addendum on a non-endpoint checkpoint, K64ap COCO N44 s42): runs; floors .14–.20.
- Endpoint checkpoints (final): COCO N44 K64apG0 vs K64G0OFF, NUS N9 K64apG0 vs K64G0OFF (seeds 42–44); NUS N14 and COCO N39 reported.
- Readings fixed now (codon level; object axes = COCO primary + secondary mean, NUS primary; descriptive, n = 3, no test):
  A1 own-slot decodability: D_text[j, j] − D_OFF[j, j] ≥ +.010 on 3/3 seeds (≈ 3× the seed spread .003 of the 2026-09-21 measurement);
  A2 axis role: own-slot advantage of the text model > 0 on 3/3 AND text − OFF advantage ≥ +.010 on 3/3.
  (a) A1 and A2 pass → plan step 2 passes on that dataset; (b) A2 passes, A1 does not → the code puts each axis in its own slot but the
  readable content equals a text-free hash of the same features (as on 2026-09-21); (c) neither → step 2 fails. Scene axis, codeword level
  and the full matrices are reported.
### C. Axis-permutation control (`--text_slot_permutation 1,2,3,0`)
- New source (pin `SOURCE_DIGESTS_amend8.txt`; `tests/test_text_slot_permutation.py` (13), mutants M46–M51): local slot 1+k receives the
  caption of axis 1+perm[k], applied once at the forward entry to every cached caption input (global caption unchanged; routing anchors,
  text losses and the student's teacher follow); deployment is unchanged in form. With 1,2,3,0: slot 1 ← secondary object, slot 2 ←
  activity, slot 3 ← scene, slot 4 ← primary object.
- Cells: K64apG0P = K64apG0 + `--text_slot_permutation 1,2,3,0`, COCO N44 and NUS N9, seeds 42–44 (6 cells, 5-epoch checkpoints). Smoke:
  Flickr N4 s42 K64apG0P (flag in args.txt, eval columns, e004, model loads). References: the unpermuted K64apG0 final checkpoints.
- Endpoint: the codon-level slot × axis matrix R[slot, axis] of the deployed codes (`slot_axis_matrix.py`: the A3 lifts of every slot for
  every axis; diagonal = A3 R, checked).
- Readings fixed now (final checkpoint; T = .18 COCO / .15 NUS): FOLLOWS iff R[slot 4, primary] ≥ T on 3/3 AND R[slot 4, primary] >
  R[slot 1, primary] on 3/3 → the slot's role is set by the text; STAYS iff R[slot 1, primary] ≥ T on ≥ 2/3 AND R[slot 4, primary] < T on
  ≥ 2/3 → the role comes from the slot position, not the text; otherwise PARTIAL. Secondary reading: scene R[slot 3, scene] > R[slot 4,
  scene] on 3/3. Retrieval and the full matrices are reported.
- Procedure: `run_pd_n_chain.sh` (suite8 no new failure, mutants 51/51, pin amend8, smoke, 6 cells); `post_pd_n.sh` (matrix + slot structure
  per checkpoint of the permuted runs, reference matrices, decoding of the endpoint checkpoints; count checks); reducer `summarize_pd_n.py`.

## Addendum O (2026-10-20 KST, before any generation): slot-2 axis pilots — condition axis for Flickr25K / NUS-WIDE, candidate axes for COCO

User decision 2026-10-20: on Flickr25K and NUS-WIDE the secondary-object axis (slot 2) is replaced by a sky / weather / time-of-day / light
**condition** axis; text axes may differ by dataset; an effective axis for COCO is to be found. Rationale: RESULT_LABELS_20261019 (concept
frequent in the labels, image-predictable, not in the captions, carried by no slot) and the 2026-10-19 background-history check (risks: few
states, not-applicable images, overlap with the scene slot). No training in this addendum; labels are evaluation-only.

**Generation** (`tools/qwen3_s2_axes.py`, Qwen3-VL-8B, the same 500 pilot images as the earlier S2 pilots: `--split pilot --pilot_n 500
--seed 20261009`). Prompts (sha256): `prompt_s2_v5c.txt` 516fa485… (C_condition in place of C_secondary_object; scene without sky / weather
/ time / light; other fields as v3 except the colour rule and the light-word rule), `prompt_s2_v5o.txt` 6902afd3… (COCO candidates
C_other_things = list of the other kinds of countable things, C_people = number and age group; scene as v3). Runs per dataset: v5c greedy,
v5c sampled (`--sample_seed 1`, T .7, top-p .9), v3 sampled (`--sample_seed 1`; the greedy v3 reference is the existing `captions_s2v3.jsonl`).
COCO also v5o greedy and v5o sampled. v5c on COCO is reported only (prediction: no use for COCO).

**Element rules** (fixed now; the A3 scorer will use the same rule for the new axis): condition = `content()` words of `a3_v2` minus colour
words and words ending in "ly" (keeps fog, sun, day, dim, morning, evening, overcast); other_things = head noun (`validate_pilot.head_noun`,
then `a3_v2.norm`) of each comma-separated item; people = the whole normalised phrase as one category; secondary / scene = the scorer's noun
rule (`a3_v2_s2.elements_s2`).

**Measures** (script `stagePD/diag6/pilot_slot2_eval.py`, CPU): M1 parse / field failures after the retry, median words; M2 top-phrase share,
number of distinct elements, effective rank of the field's CLIP text features (frozen ViT-B/16 text tower, centred); M3 same-image raw CLIP
text cosine field ↔ scene, share of images whose field and scene share an element; M4 self-consistency = mean Jaccard of element sets, greedy
vs sampled, and exact-phrase agreement; M5 image predictability = 5-fold CV logistic one-vs-rest AUC from the cached frozen-CLIP
`visual_global` for each of the 15 most frequent elements with ≥ 10 positives, mean; M6 label coverage (evaluation-only): share of images
carrying sky / clouds / sunset / night (Flickr) or sky / clouds / sunset (NUS) whose field names the label (diag5 word lists), against any v3
field, and the precision of those mentions. Baselines on the same images: v3 secondary, v3 scene.

**Scene option** (decided by rule, per dataset): option B (use the v5c scene with the v5c condition) if the v5c scene keeps the v3 scene's
head noun on ≥ .50 of images, its M4 Jaccard is ≥ the v3 scene's − .05, and condition words (the 2026-10-20 condition-word regex) appear in
≤ .05 of v5c scene phrases; otherwise option A (keep the v3 scene).

**Gates for the condition axis** (Flickr25K and NUS-WIDE each; against the scene of the chosen option): G1 failures ≤ .01 and median length
2–6 words; G2 top-phrase share ≤ .30 and ≥ 20 distinct elements; G3 mean cosine(condition, scene) ≤ mean cosine(v3 secondary, v3 scene) + .05
and shared-element share ≤ .10; G4 M4 Jaccard ≥ v3 secondary's + .10; G5 M5 mean AUC ≥ v3 secondary's. All five pass → full generation of the
condition field (and the option-B scene) for the dataset's caption rows, then a training addendum (P) before any cell. Any gate fails → report;
one prompt revision allowed per dataset, then the user decides. COCO: all measures reported for v5o C_other_things / C_people and v5c
C_condition, no gate; the COCO axis is a user decision with these numbers. n = 500, no test.

## Amendment O-1 (2026-10-20 KST, after the O pilot, before the revision's generation): the one allowed prompt revision

**O result (pre-registered rule applied as written).** Flickr25K: G1 pass, G2 FAIL (top phrase "indoor artificial light" .306 > .30;
38 elements), G3 FAIL (scene option A because the v5c scene had condition-regex hits on .062 > .05 of phrases — 19 of them the word "dark",
others "skyline"; under option A the condition shares an element with the v3 scene on .134 > .10), G4 pass (Jaccard .917 vs secondary .710),
G5 pass (AUC .866 vs .767). NUS-WIDE: G1 pass, G2 FAIL ("bright daylight" .356; 68 elements), G3 FAIL (option A by .052 > .05 — "dark" 12,
"mist" 6, "skyline", "nightstand"; shared .140), G4 pass (.854 vs .688), G5 pass (.866 vs .769). Label coverage (evaluation-only) of the
condition field vs any v3 local field: sky .46 / .28 (Flickr), .47 / .27 (NUS); clouds .75 / .23, .52 / .17; sunset .59 / .18, .89 / .25.
COCO (no gate): v5c condition top .362, 31 elements; C_people "no people" .518; C_other_things recalls .391 of the non-primary GT categories
(v3 secondary .168), precision .938 (.956), Jaccard .796 (.746), AUC .859 (.795), but shares an element with the scene on .466.

**Revision (one per dataset, as allowed by O).** Causes read from the outputs: the condition field says "bright daylight" while the sky is
visible (sky-labelled images named the sky in only 47 %); brightness words ("dark") and mist stay in the scene field; the COCO list includes
surfaces. Prompts: `prompt_s2_v5d.txt` 29dd535f… (Flickr25K, NUS-WIDE: describe the sky whenever any is visible; light source only when no sky
is visible; scene without mist / fog / brightness words) and `prompt_s2_v5p.txt` 33a79b8e… (COCO: C_other_things without surfaces, at most the
4 largest; C_people dropped; five fields = the actual slot-2 replacement). Same 500 images, greedy + `--sample_seed 1`; the v3 references and
the v3 sampled runs of O are reused. Measures, element rules, the scene-option rule (including the condition regex as written) and gates
G1–G5 are unchanged. This is the last revision: any gate failing after it goes to the user with both rounds reported.

## Addendum P (2026-10-20 KST, before any cell): condition axis (NUS-WIDE) and other-things list axis (MS-COCO) in slot 2

User decisions 2026-10-20: (1) Flickr25K uses the new (v5d) scene captions — option B, a recorded deviation from the O scene rule, which chose
A by .052 > .05 because the VLM kept the banned word "dark" in 16 scene phrases; (2) COCO slot 2 = the list of the other things (v5p
C_other_things), run the experiment; (3) NUS K64apG0 experiment now. No trainer source change (pin `SOURCE_DIGESTS_amend8.txt`).

**Caches.** NUS `nuswide_clip_tokens_s1_s2cond` (built; slot 2 = v5d C_condition, slot 4 = v5d scene; slots 0 / 1 / 3 = v3). COCO
`mscoco_clip_tokens_s1_s2list` (to build after the full v5p generation, `merge_slot2_captions.py`-style: slot 2 = v5p C_other_things, slots
0 / 1 / 3 / 4 = v3 — one change only), same positive controls PC1–PC5. Flickr `flickr25k_clip_tokens_s1_s2cond` (option B) is built; no Flickr
cell in this addendum.

**Cells** (the addenda L / M / N K64apG0 commands with only the three cache paths and the tag changed, `make_cmds_p.py`; seeds 42–44;
5-epoch checkpoints): NUS K64apG0 N9, N14, K64apG0P N9 (`--text_slot_permutation 1,2,3,0`) = 9 cells; COCO K64apG0 N44, N39, K64apG0P N44 =
9 cells. Matched text-OFF = the existing addendum L / M OFF cells (NUS N9, N14; COCO N44, its e039 for N39 labelled as in L), valid because
text-OFF does not read captions: the NUS OFF smoke on s2cond is bit-identical to `td1_nus_S2cK64G0OFF_N9_s42` (epochs 0–1); a COCO OFF smoke on
s2list must show the same before COCO OFF reuse, else the 6 COCO OFF cells are run. COCO cells start after a 5-epoch text-ON smoke on s2list.

**Scoring** (deployed codes, A3 validation rows, the cell's own cache as `--reference_text_cache` and its caption file; slot-2 element rule =
the O rule: condition rule for NUS, list rule for COCO; scorers of addenda L / N with the slot-2 table swapped — `a3_v2_s2c.py` /
`a3_v2_s2l.py`; the swap is checked by reproducing an old run's numbers with the unswapped table).

**Readings fixed now** (final checkpoint unless stated; n = 3, no test; T = .15 NUS, .18 COCO):
- P1 P-A3: codon S4 > 0 with CI excluding 0 and R > 0 on ≥ 3 of 4 axes, per seed, 3/3.
- P2 P-TXT: S_obj(arm) − S_obj(OFF) ≥ T per seed, 3/3, codon level, at each length (NUS S_obj = primary-object R; COCO S_obj = mean R of
  primary object and other-things list); stability = both lengths.
- P3 slot-2 axis: R(slot-2 axis) > 0 on 3/3 AND > the matched OFF's R for that axis on 3/3 (codon level).
- P4 label carriage (evaluation-only labels, `diag5/label_concepts.py --codes` measure: nMI minus its shuffled-label value): NUS — sky,
  clouds, sunset with the slot-2 codon above the matched OFF's slot-2 value on 3/3 (before: at the OFF level in every slot); COCO — mean over
  the 80 categories with the slot-2 codon above OFF on 3/3.
- P5 permutation (1,2,3,0: slot 1 ← slot-2 axis, slot 2 ← activity, slot 3 ← scene, slot 4 ← primary): addendum N's primary reading
  (FOLLOWS iff R[slot 4, primary] ≥ T and > R[slot 1, primary] on 3/3; STAYS / PARTIAL as in N) and the new-axis reading R[slot 1, slot-2
  axis] > R[slot 2, slot-2 axis] on 3/3.
- Reported: retrieval (val mAP@R, unique, dead) against OFF and against the old S2c K64apG0 cells of the same length (paired by seed; the
  plan's −.008 / −.03 zones), the 4 × 4 slot × axis matrix, codon → word decoding for the four axes vs OFF, epoch sensitivity at every 5-epoch
  checkpoint (retrieval, S / per-axis R, slot similarity). Comparisons with the S2c (secondary-object) cells are descriptive (the axis changed).

## Addendum Q (2026-10-20 KST, before any cell): Flickr25K with the condition axis (reported dataset)

User decision 2026-10-20 ("Flicker 실험 착수"). Cache `flickr25k_clip_tokens_s1_s2cond` (slot 2 = v5d condition, slot 4 = v5d scene — option B by user
decision, a recorded deviation from the O scene rule; slots 0 / 1 / 3 = v3; PC1–PC5 pass, has_text 6,497 / 6,500). Commands `make_cmds_p_flickr.py`:
the Flickr K64apG0 recipe of the addenda L / N smokes (`td1_flickr_PDNsmoke_s42`, `td1_flickr_PDLoffsmoke_s42`) with the cache paths, tag, seed and
length changed; K64apG0 N4 and N9 (horizon 5 / 10), K64apG0P N4, K64G0OFF N4 and N9 (no earlier Flickr OFF cells exist; OFF reads no captions),
seeds 42–44 = 15 cells, 5-epoch checkpoints; the first cell (K64apG0 N4 s42) runs alone and must fill the eval columns and write e004 before the
other 14 start. No trainer source change (pin amend8). Scoring `post_pd_p.sh flickr25k` (A3 on the 500 held-out + 1,500 captioned eval-DB rows,
`--extra_rows_from_caption_file`, as in addendum L; decoding and label nMI on the 500 held-out rows). Readings P1–P5 exactly as addendum P with
T(Flickr) = .10 (fixed 2026-10-07) and P4 labels sky / clouds / sunset / night. Flickr stays a reported dataset (plan §0.5); no old K64apG0
Flickr cell exists, so the secondary-axis retrieval comparison is not available. n = 3, no test.

## Addendum R (2026-10-21 KST, before any cell): CLIP-Adapter-style text adapters (architecture review item R2)

User decision 2026-10-21: before the unified caption / cache rebuild, test item 1 of the architecture review — the per-slot text adapters.
Today each slot's caption vector (512-d, CLIP text space, partially whitened) goes through its own 2-layer MLP 512 → 1536 → 768 with no residual
path (`models/adapters.py`: residual is disabled when in ≠ out), ≈ 2.0 M parameters per slot. Arm `--text_adapter_form clip_adapter` (Gao et al.,
CLIP-Adapter, arXiv 2110.04544): per slot y = P((1 − α) x + α A(x)), A = Linear(512, 128) → GELU → Linear(128, 512) with the second layer
zero-initialised, P = one Linear(512, 768) shared by all slots, α = .2 fixed — so the per-slot freedom is a small residual in CLIP text space and
every slot starts from the same linear image of its caption. The legacy adapters are still built first (global RNG consumed as in the base; the new
modules come from a dedicated seed), so arm and base are paired by seed. Prior on record (different regime): v59 (2026-05-20, SigLIP2 era, 768-d
text, one seed) bottlenecked the text MLP to 128 hidden units and lost .015 mAP — discarded; it had no shared projection and no fixed mixing ratio.

**Code.** `models/adapters.py` (`ClipStyleTextAdapter`, `build_clip_style_text_adapters`), `model_siglip2.py` (construction + refusals),
`config.py` (`--text_adapter_form {mlp, clip_adapter}`, `--text_adapter_bottleneck` 128, `--text_adapter_alpha` .2); tests
`tests/test_text_adapter_form.py` (14: default bit-identity, RNG pairing, hand computation, shared projection and gradient routing, refusals,
state-dict round trip, caption-free forward = default); sandboxed mutants `mutants_r.py` 8 / 8 killed; full suite `run_suite9.sh` (no new
failure required); source pin `SOURCE_DIGESTS_amend9.txt` after the suite. Gates before the cells: G1 the unchanged default command on NUS s2cond
stopped after epoch 1 reproduces `td1_nus_S2condK64apG0_smoke_s42` (every train column of both rows); G2 a 5-epoch arm smoke (flags in args.txt,
eval columns, e004, the model reloads with only backbone keys missing).

**Cells** (seeds 42–44; 5-epoch checkpoints; the addendum P / Q K64apG0 commands + `--text_adapter_form clip_adapter --text_adapter_bottleneck 128
--text_adapter_alpha 0.2`, tag `…K64apG0CA…`): NUS N9 (s2cond), Flickr N9 (s2cond), COCO N44 (s2list) = 9 cells. Base = the same-seed K64apG0
cell of addendum P / Q at the same length and cache; matched text-OFF unchanged (OFF does not use the text adapters).

**Readings fixed now** (codon level, deployed codes, scorers of addendum P / Q; paired Δ = arm − base, same seed; T = .15 / .10 / .18; n = 3, no
test): (a) P1 and P2 (vs the matched OFF) still 3/3; (b) retrieval: mean Δ val mAP@R ≥ −.008 = not worse (−.008..−.03 user zone, < −.03 worse);
(c) interpretability: mean Δ S_obj ≥ −T/2 and mean Δ R(slot-2 axis) ≥ −T/2 = not worse. Verdict: ADOPT the CLIP-style adapter for the rebuild if (a)
holds on all three datasets and (b) and (c) hold on ≥ 2 of 3 (it is the smaller, CLIP-anchored design, so "not worse" suffices); otherwise KEEP the
MLP adapters. Reported: per-axis R, slot cosine, unique / dead codes, decoding, label nMI (P4 labels), final training values of the text terms.

## Addendum R2 (2026-10-21 KST, before any cell): per-slot projections for the CLIP-style text adapters; Step 0 gradient diagnosis for R3

User decisions 2026-10-21 after addendum R: "(b) slot별 projection이 중요하지" and "진단부터 시작하고 다시 논의하자".

**R2 arm.** Addendum R's adapter with one projection per slot: per slot y = P_m((1 − α) x + α A_m(x)) (`--text_adapter_proj per_slot`; default
`shared` = addendum R bit for bit). Code: `models/adapters.py` (`build_clip_style_text_adapters(shared=…)`), `model_siglip2.py`, `config.py`;
`tests/test_text_adapter_form.py` 18 (4 new: parser default, explicit shared = addendum R, separate projections + RNG pairing + gradient routing,
refusals); mutants `mutants_r.py` R1–R11; full suite suite10 (no new failure); pin `SOURCE_DIGESTS_amend10.txt`. Gates: G1 the unchanged default
(MLP) command reproduces `td1_nus_S2condK64apG0_smoke_s42` (epochs 0–1); G1b the addendum-R arm command (shared projection) stopped after epoch 1
reproduces the first two rows of `td1_nus_S2condK64apG0CA_N9_s42`; G2 a 5-epoch R2 smoke (flags in args.txt, eval columns, e004, reload).
Cells: NUS N9, Flickr N9 (s2cond), COCO N44 (s2list), seeds 42–44, tag `…K64apG0CAS…` = 9 cells.

**Readings fixed now** (codon level, deployed codes, the addendum-R scorers; n = 3, no test): the addendum-R readings (a) P1 / P2 vs matched OFF
3/3, (b) mean Δ val mAP@R ≥ −.008 vs the MLP base, (c) mean Δ S_obj ≥ −T/2 and mean Δ R(slot-2 axis) ≥ −T/2 vs the MLP base; plus (d) the scene
axis that addendum R lost: mean Δ R(scene) ≥ −T/2 vs the MLP base. Choice for the rebuild: per-slot projection if (a) holds on all three datasets and
(b), (c), (d) hold on ≥ 2 of 3; else, if addendum R's shared projection meets the same four readings on ≥ 2 of 3 (it fails (d) on NUS and COCO by its
recorded means −.19 / −.15), the shared projection; else the MLP adapters. Shared vs per-slot is also reported paired by seed.

**Step 0 (diagnostic, no verdict).** `diag8/grad_share_probe.py`: for the MLP base and the addendum-R arm (NUS N9, Flickr N9, COCO N44; seeds 42–44;
epoch 4 and the final checkpoint; 10 training batches, view 1 + view 2 with captions, codebook EMA frozen), the gradient of each λ-weighted loss
term w.r.t. the pre-VQ slot tokens of both views: per-slot norm, share of the summed norms, and the cosine between the visual instance term and the
summed text terms (PCGrad's conflict criterion); also per-term norms on the visual adapter, text adapter, codon heads and student router; sum of
per-term gradients checked against the total (one 2-batch smoke on NUS s42 e009 was looked at before this paragraph: sum-check exact, cibhash
.51–.59 of the local-slot norm, text terms .34–.40, cosine ≈ 0). R2 runs are added to Step 0 after their cells. R3 is designed only after the user
reads Step 0.
