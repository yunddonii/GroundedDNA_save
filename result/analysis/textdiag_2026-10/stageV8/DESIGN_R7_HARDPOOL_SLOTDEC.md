# Stage V8 round 7 — design for review: HPL (hard pooling in training) and SDC (per-slot patch-feature decoder instead of the local instance NT-Xent)

Written 2026-11-23 20:45 KST. **Status: design submitted for the supervision's review. Nothing is implemented, nothing has run.**
Implementation, smokes and cells start only after the review. Validation rows only; no official / sealed / test access.

## 0. Source and scope
- **User order, 2026-11-23 (verbatim):**
  "1. 학습 중 hard pooling: patch를 slot 하나에만 배정을 시도하자.
  2. slot별 patch 특징 복원 decoder를 instance NT-Xent대신에 사용해보자.
  3. 1과 2번 항목에 대해서 구체적인 구현 계획을 정리하고 이를 '감사 에이전트'에게 검토받고 나서 실행해."
- **Same day, earlier:** "우선, CURRENT에서 구조 수정을 완료한 뒤에 3번을 다시 고려하자." (the caption-based mAP stays deferred).
- **Arms:** two, each = the frozen CURRENT seed-42 command of a dataset + that arm's flags (gen_step.py construction, unchanged).
  - `HPL` = CURRENT + hard pooling (training and deployment).
  - `SDC` = CURRENT − the four local instance NT-Xent terms + the per-slot decoder term.
  - seed 42 × COCO / NUS / Flickr = 6 cells, after one identity smoke (G1V13) and one Flickr smoke per arm.
  - Not combined with each other or with any earlier arm. No sweep. Seeds 43 / 44 need a new user decision.
- **Kept:** CURRENT stays the control; earlier FAILs stay FAIL; 5 slots / 15 nt / G0 / global-first projection; `siglip_cos`; Gumbel off.

## 1. What the records already hold (checked by grep before writing)
| record | what ran | result | why it does not settle these two arms |
|---|---|---|---|
| v79c, 2026-05-26 (PROJECT_LOG) | `--routing_hard`: after Sinkhorn, `gumbel_softmax(hard=True, τ 1)` on the plan in training, argmax at eval; older v62b base, 6 slots, Flickr | mAP .6703 (v62b .6778), slot-pair NMI .64 → .29, unique DB codes 8,249 → 16,564, one codebook (cb3) collapsed | sampled (Gumbel) assignment, pre-v6 base, no student, replaces the plan itself; the softened follow-up (v81a adaptive top-p) is what CURRENT uses |
| AM what-if, 2026-10-28 (MODI) | deployment only: argmax of a codebook-memory score, simple mean; training unchanged | most distinct slots, highest unique (COCO .56, Flickr .72), S4 down (COCO action −.23) | codewords were trained on soft-pooled tokens; plan 00.7: "학습에서도 hard pooling을 써야 할 가능성", never planned as an arm |
| Stage 4-A, 2026-10-08 | `--cibhash_local_target none --cibhash_ntxent_slot_norm all` on the old B1 base, nothing in its place | local codebooks collapsed (dead .51–.61, unique ~.21) | no replacement term |
| RLO, 2026-11-18 | the same flag pair on RLA (relation term present) | usage kept; E1, decoding AP and mAP fell | the replacement was a caption-relation term, not a reconstruction |
| v28b / v70a / MEC | decoders of the global feature / image-level targets | no role effect (v28b mAP .5648) | not per slot, not patch features |
| plan 10-05, Stage 5 (5a) / K5 | per-slot patch-feature decoder in place of the local instance term | designed, never run | — |

Correction of my own statement of 2026-11-23 to the user ("hard pooling was never put into training"): v79c did train with a
sampled hard assignment on an older base. The deterministic form on CURRENT has not been run. I correct this in the report to the user.

## 2. HPL — hard pooling in training and deployment
### 2.1 Definition (one change, at the pooling step only)
For one forward, let P [B, N, 4] be `local_routing_matrix`: the post-mask plan of that forward (caption-routed teacher in training,
image-only student in deployment). CURRENT pools z_m = Σ_n P[n,m] v_n / Σ_n P[n,m].
- r_n = Σ_m P[n,m] (the patch's row mass); a_n = argmax_m P[n,m] (first index on ties).
- W_hard[n,m] = r_n if m = a_n and r_n > 0, else 0. Each patch gives its whole row mass to its top slot.
- z_m = Σ_n W[n,m] v_n / Σ_n W[n,m], with W = W_hard in the forward value.
- **Gradient:** straight-through, W = W_hard.detach() + (P − P.detach()). The set of gradient paths is CURRENT's (the plan still receives
  the pooling gradient); only the forward value changes.
- **Empty slot** (Σ_n W_hard[n,m] = 0 for an image): that slot of that image keeps CURRENT's soft z_m. The rate is logged.
- **Same rule in every forward:** the two augmented training forwards, the validation pass and deployment extraction (train = deploy).
- This is the limit of the existing top-p mask (one slot per patch, row mass kept), applied to the pooling weights only.

### 2.2 What does not change
- The plan P itself, the Wasserstein term, top-p, the plan / anchor distillation targets, `routing_matrix` in the outputs, the global slot
  (it does not pool patches), VQ, EMA, codon head, every loss and weight, sampler, epochs.
- No per-axis rule: the same argmax for every slot.

### 2.3 Source (default off; `--routing_pool_mode soft` = today's bytes)
- `config.py`: `--routing_pool_mode {soft, hard_top1}`.
- `model_siglip2.py` (the block at `_P_pool`, ~L5912): the weights above; outputs `routing_pool_empty_frac` (share of (image, local slot)
  pairs that fell back), `routing_pool_slot_share` [4] (share of patches whose top slot is m), `routing_pool_moved_mass`
  (1 − Σ_n max_m P / Σ_n r_n: plan mass that changed slot by hardening).
- `train_siglip2.py`: validator (needs the sinkhorn router; refused with `--routing_hard`, `--routing_plan_detach_pool`,
  `--slot_sequential_residual`, `--use_per_cb_attn_pool`, `--route_global_text`, `--routing_dustbin_kappa`, cluster_attn) and log columns.

### 2.4 Stated before any run
- **Expectation from the records:** slot tokens become more distinct and unique codes rise (v79c, AM); the risks are a starved slot
  (v79c cb3; the COCO action slot has no region of its own: background .53 + primary object .20 of its mass) and a retrieval loss.
- **Not separated by this arm:** the forward change and the changed gradient values act together; HPL vs CURRENT is "hard pooling as a whole".
- **Train-deploy:** the student is distilled to the teacher's soft plan as before; its argmax may differ from the teacher's. Reported
  (existing agreement columns), not repaired.

## 3. SDC — per-slot patch-feature decoder in place of the local instance NT-Xent
### 3.1 Definition
- **Removed** (existing flags, RLO precedent): `--cibhash_local_target none --cibhash_ntxent_slot_norm all`. The four local instance
  NT-Xent terms are dropped; the global slot keeps its usual λ / 5 share.
- **Added** (new term, weight `--lambda_slot_recon`), on the same two augmented forwards the NT-Xent read:
  - **Input.** s_m = the pre-VQ local slot token (`semantic_visual_tokens[:, m]`, m = 1..4): the tensor the removed term read.
  - **Decoder** (training-only module `slot_decoder`, shared by the four slots; absent from the state dict when the weight is 0).
    Token for slot m at position n: x = s_m + e_m + p_n (learned slot embedding e_m, learned positional encoding p_n, both added);
    four-layer MLP, ReLU, hidden 1024, output 768.
  - **Target.** y_n = the frozen cached patch token of the same forward (the residual half that feeds the visual adapter, 768-d).
    u_n = y_n / ‖y_n‖; μ, σ = mean and RMS deviation of u over the patches of the batch; t_n = (u_n − μ) / σ, no gradient.
  - **Weights.** q[n,m] = this forward's pooling weight of patch n in slot m, normalised over n, no gradient (the patches the slot pooled).
  - **Loss.** L = mean over images and non-empty local slots of Σ_n q[n,m] ‖dec(x) − t_n‖² / 768. A constant predictor scores ≈ 1.
  - **Control reading, no gradient:** the same loss with each image's slots replaced by the next image's (L_shuf). L_shuf − L = what the
    decoder reads from the slot beyond position and dataset statistics.
- **Weight (fixed now, no sweep):** λ_slot_recon = 0.8 × λ_cibhash_ntxent of the dataset = 1.2 / 1.2 / .8 (COCO / NUS / Flickr): the
  share of the four removed terms (the rule RLA used for its relation term). It is a weight rule, not a gradient match.
- **Gradient paths:** decoder parameters; slot token → visual adapter and, through pooling, the plan (as in CURRENT). None to the EMA
  codebooks, the targets or q.
- **Deployment:** codes are produced exactly as in CURRENT; the decoder is not used to make codes.

### 3.2 Relation to DINOSAUR (Seitzer et al., ICLR 2023; ar5iv text read 2026-11-23: Sec. 3.1–3.2, App. E.1)
- Taken: frozen-encoder patch features as the target; each slot broadcast to the N positions with an added learned positional encoding;
  a four-layer ReLU MLP (hidden 1024 on MOVi); squared-error loss.
- Different here: the paper's MLP also outputs an alpha map and mixes slots by a softmax over slots; here the mixture weights are the
  router's plan (given, no gradient), so each slot reconstructs the patches it pooled. The paper's target is the last block of a DINO ViT
  without the final layer norm; here it is the cached CLIP token, direction-normalised and standardised per batch.
- Not claimed: the paper studies object grouping by Slot Attention, not codebook health; it has no ablation that removes a contrastive term.

### 3.3 Why the target is normalised this way (measured on 256 Flickr opt_train rows, aug0 cache, training rows only)
- Token norm 17.6 ± 11.8, max 97: a squared error on raw tokens would be driven by a few high-norm tokens.
- Mean unit token has norm .68; random patch pairs have cosine .57 within an image and .46 across images: a cosine loss would be
  satisfied mostly by the common direction.
- Variance of the raw tokens: image mean 8.5 %, position mean 5.2 %, the rest patch-specific.

### 3.4 Stated before any run
- **Risk 1, codebook usage:** Stage 4-A collapsed without the local term. A reconstruction asks the slot to keep content, not to
  spread over the sphere; usage may still fall. Recorded as a collapse if it does; no repair.
- **Risk 2, no slot separation:** under CURRENT's soft pooling the four slots pool largely the same patches, so their targets overlap.
  SDC alone is not expected to make slots distinct; its question is whether the term can replace the local instance term (usage,
  retrieval) and what happens to E1 / precision / decoding without the instance pressure.
- **Risk 3, weak signal:** the decoder may reach a low loss from position and image-level content; L_shuf − L shows it.

## 4. Implementation and checks (order)
1. **Source, default off:** the two flags, the decoder module, the term, validators, log columns
   (`loss_slot_recon`, `slot_recon_shuffled`, the three HPL statistics). Helper names grepped first.
2. **Tests** in `tests/` through the real parser / model / loss on synthetic CLIP inputs:
   - `test_routing_pool_hard.py`: hand example (weights, row mass kept, tie → first index); empty slot → the soft token and the logged
     rate; forward value independent of the STE term; plan gradient non-zero; the plan, Wasserstein and distillation inputs identical to
     soft mode on the same state; eval and train use the same rule; default mode bit-identical outputs; validator refusals.
   - `test_slot_recon.py`: hand example of the loss on a 2-image fixture; constant predictor ≈ 1; target and q carry no gradient;
     gradient reaches the visual adapter and the decoder, not the codebooks; L_shuf has no graph and uses the next image's slots;
     weight 0 → no module, state dict and loss equal to today's; with the SDC flags the NT-Xent equals the global term / 5 (RLO test
     reused); validator (needs `--use_paired_aug_ntxent`, the visual-token NT-Xent source and cached patch tokens; a negative weight is refused).
3. **Mutants** on a /data copy (whole-condition mutants; markers from observed output): argmax → argmin; row mass dropped; fallback
   removed; STE term dropped; hard rule skipped in eval; target not detached; q not normalised; shuffle = identity; global slot included;
   term not added to the total.
4. **G1V13 identity smoke:** CURRENT unchanged under the new source: ALL==cur on the Flickr smoke; parser reference = G1V12 + the new keys.
5. **Flickr smokes** (epochs 0–1, `run_step.sh smoke`), read before cells:
   - HPL: the three statistics present, finite, in [0, 1]; `train_loss_cibhash_ntxent` differs from CURRENT at epoch 0; eval_* non-empty.
   - SDC: `train_loss_slot_recon` > 0 and finite; `train_loss_cibhash_ntxent` differs from CURRENT at epoch 0; eval_* non-empty.
   - Cell guards from the measured smoke time.
6. **Code review by the supervision** (diff, tests, mutant list, smoke evidence), then the 6 cells: `run_step.sh cells HPL` and `cells SDC`
   in tmux, one pass, no retry; scorers as in every V8 arm (mideval, decoding, near, collision, usage).
7. **One added read-only scorer** `slot_redundancy.py` (sibling of `collision_decomp.py`, same rows and loader): pairwise NMI and adjusted
   MI between the four local slots' codeword indices; run on CURRENT s42 and both arms. Reported only.
- No full suite unless the supervision asks (focused tests + the related router / distillation / NT-Xent tests; pytest basetemp on /data).
- Pins: `make_pins.sh` extended with the two tests and this file; nothing edited while a cell or scorer imports the tree.

## 5. Readings and verdicts (fixed now)
- **Verdict:** the unchanged PREREGISTRATION_U2 reference screen against CURRENT seed 42, through compare_step.py / check_step.py, for
  each arm. No gate is relaxed.
- **Reported for each arm vs CURRENT:** the 12 dataset × axis table (E1, precision, U1, decoding AP, coverage); K → RAW → BIOG and
  the codon-stage share; the no-label collision proxy; mAP@R; S4; per-slot usage; slot redundancy (NMI / AMI).
- **Mechanism.**
  - HPL: empty-slot rate, per-axis patch share, moved mass (training logs per epoch and the validation pass). Empty-slot rate > .05
    on the validation pass at the final epoch → "degenerate"; no semantic reading is attributed to the starved axis.
  - SDC: validation `loss_slot_recon` and L_shuf − L per epoch. Final validation loss ≥ 1 or L_shuf − L ≤ 0 → "decoder does not read
    the slots in this setting" (not a refutation of the idea). Local usage and dead-code ratio per epoch, reported plainly.
- **Candidacy for a later seed decision** (same form as R6): on ≥ 2 of 3 datasets against CURRENT, precision up on ≥ 3 of 4 axes; E1 not
  down on ≥ 3 of 4; mean decoding AP ≥ CURRENT − .01; no-label proxy ≤ CURRENT; mAP@R ≥ CURRENT − .008; mechanism not degenerate /
  inactive. An axis whose patch share (HPL) or usage (SDC) falls together with its decoding or coverage blocks the candidacy.
- **Limits:** one seed, validation rows, descriptive; not a test and not an adoption. HPL − CURRENT and SDC − CURRENT are each a
  whole-arm difference.

## 6. Choices I ask the supervision to check (my choice first)
| # | choice | alternative not run | reason for my choice |
|---|---|---|---|
| 1 | HPL gradient: straight-through | exact gradient of the hard function (assignment gets no pooling gradient, row mass does) | keeps CURRENT's gradient paths; the alternative folds in a partial Plan Detach, whose own effects are known (COCO mAP +.023, scene −.23; NUS / Flickr S4 down) |
| 2 | HPL weight: row mass kept | simple mean of the assigned patches (AM) | changes sparsity only, not patch importance |
| 3 | HPL scope: pooling only | hardening the plan itself (Wasserstein and distillation targets would change) | single change; the user's wording is about pooling |
| 4 | SDC decoder input: pre-VQ slot token | STE-quantised token | same position as the removed term; moving a contrast to the quantised token failed as CWQ |
| 5 | SDC mixture: router plan as given weights | DINOSAUR's learned alpha map | the slots here are fixed roles from the router; a learned alpha would add a second, competing assignment |
| 6 | SDC target: unit direction, batch-standardised | raw squared error; cosine | §3.3 measurements |
| 7 | λ_slot_recon = 0.8 × λ_cibhash_ntxent | a gradient-norm match on an opt_train batch | no calibration forward, no value chosen after seeing anything |
| 8 | `slot_redundancy.py` as a reported reading | none | both arms are motivated by slot redundancy, which no current scorer measures |

## 7. Budget
- 3 smokes (G1V13, HPL, SDC; Flickr, epochs 0–1) + 6 cells; GPUs 0–5 idle at 20:38 KST (checked again at launch); COCO cell ~40 min in CURRENT.
- Disk: /home 20 GB, /data 927 GB free at 20:38; run directories on the /data route as in stage V8.

## Amendment 1 (2026-11-23 20:56 KST, before any source line; supervision audit_R7_design_20261123.txt on a0b3ace0; the text above is kept and is superseded where this amendment differs)
Scope from the audit: default-off implementation, focused synthetic checks, G1V13 once and one Flickr smoke per arm may proceed.
The 6 cells wait for the supervision's code audit. No HPL + SDC combination, sweep, extra seed, caption mAP or official / sealed test.

### A1.1 HPL — wording and the empty-slot reading
- **Name:** "hard pooling + empty-slot soft fallback". Exclusivity (one patch → one slot) and row-mass preservation hold for the hard
  weights H only. A fallback slot reads patches that H gave to other slots, so the whole model has no strict one-slot guarantee.
- **Gradient:** W = H.detach() + (P − P.detach()) is a straight-through surrogate: forward H, dW/dP = I. The pooling denominator and
  the forward value change, so gradient values differ from CURRENT. It is neither the exact gradient of the argmax nor CURRENT's gradient.
  (§2.1 "the set of gradient paths is CURRENT's" means only that the plan still receives a pooling gradient.)
- **"train = deploy"** means the same pooling operation. The caption teacher's plan and the image-only student's plan, and their
  argmax, still differ.
- **Not "the limit of top-p":** it is a separate hard projection of the post-mask plan, applied to the pooling weights.
- **Statistics:** the fallback rate is logged overall and for each of the four axes. A zero-mass row is not counted as slot 1; an
  all-zero plan gives finite statistics, denominators and backward.
- **Mechanism reading:** on the validation pass of the final epoch, an axis with fallback rate > .05 is read as degenerate for that axis.
  The reference screen is unchanged.
- **Agreement:** the existing `free_plan_agree` compares the PRE-mask teacher and student plans (model_siglip2.py ~L5808–5812). It is
  reported as such and is not the agreement of the post-mask hard winners. The training forward holds no post-mask student plan, so no
  post-mask winner agreement is logged (no extra forward is added).
- **Expectation:** less pooling overlap. Patches of one object may be split across slots; action / scene may be starved. A rise in
  unique codes is not a success by itself.

### A1.2 SDC — the zero-output baseline (my "constant predictor ≈ 1" was wrong)
- The loss is weighted by each slot's q, so the zero output does not score 1 in general. The baseline is, with the loss's own active
  mask and reduction: L0 = mean over active (b, m) of Σ_n q[b,n,m] ‖t[b,n]‖² / D. It is not the error of the best constant either.
- Counterexample kept as a test: unit targets [(1,0), (1,0), (0,1)] standardised per feature give per-patch squared error / D =
  [.5, .5, 2]; q = (0,0,1) → L0 = 2; q = (1,0,0) → L0 = .5. The "constant ≈ 1" check is removed.
- **Reported together:** L_rec, L0, L_rec / L0, L_shuf − L_rec, from sums over the epoch with the same sample / active weights.
  L0 ≈ 0 or no active term → NA, never a success.
- **Mechanism condition (replaces "final validation loss ≥ 1"):** with a valid L0, L_rec < L0 and L_shuf > L_rec on the final
  validation pass. If not met: "no improvement over the baseline / no dependence on image content shown in this setting", not "the
  decoder reads nothing from the slots".
- L_shuf − L_rec is dependence on the image's content. It can be positive when all four slots hold the same global content; it is
  not evidence of axis separation. It is read beside the 12-axis table and the redundancy table.

### A1.3 SDC — fixed formulas and paths
- **Target, per forward (never pooled over the two views), fp32:** u = y / max(‖y‖, 1e-6); μ_d, σ_d = population mean and RMS
  deviation of feature d over the B × N patches of the batch; t = (u − μ) / max(σ, 1e-6). Finite for constant targets (t = 0).
- **Batch dependence, stated:** the target of an image depends on the batch it is in. Validation uses the trainer's fixed order,
  batch size 64 and the short last batch as it comes. Loss values from different batch compositions are not compared directly.
- **Training loss:** .5 × (L of view 1 + L of view 2). **Validation:** the canonical single forward; the term is computed there too
  (diagnostic only). The single-view path is tested.
- **Shuffle:** only the slot tokens come from another image (the next one in the batch); the receiving image's q, target, slot and
  positional embeddings stay. B < 2 → NA. No gradient, no state update.
- **Position and weight:** the pre-VQ `semantic_visual_tokens` and λ_slot_recon = .8 × λ_cibhash_ntxent are a coefficient
  correspondence, not a gradient-strength match. The global term is not renormalised; the codebook / EMA path is untouched.
- **DINOSAUR:** the paper mixes slot outputs by alpha and then takes the error; here each slot's error is weighted by a fixed q — a
  different objective, not the paper's mixture. Hidden 1024 is the paper's MOVi setting (its COCO MLP uses 2048); this is not a
  reproduction of the paper's COCO recipe.
- **What the arm replaces:** the local instance repulsion and that term's cross-view identity pressure. Other augmentation / text terms
  stay. A good pre-VQ reconstruction does not guarantee information in the discrete codeword / codon; the verdict rests on same element
  → same codon, decoding precision / coverage, unrelated collisions and K → RAW → BIOG.

### A1.4 Evidence to submit before the cells
- HPL tests: hand fixture (row mass, tie, zero row, empty slot); fallback token and gradient; P and the OT / distillation inputs
  unchanged; the same pooling in train and eval for the same P; default-off identity.
- SDC tests: the unequal-q L0 counterexample; target and q detached; gradient to decoder and visual adapter, none to the EMA codebooks;
  paired-view mean and single-view validation; weight 0 → no module, state and loss identical; global / 5 kept; shuffle and invalid
  batch; the optimiser really holds the decoder parameters.
- Mutants: the §4.3 list, plus "single-view validation term missing" and "wrong L0 reduction".
- Only the related router / distillation / NT-Xent tests; no full suite.
- `slot_redundancy.py`: the six local slot pairs on the same pre-specified validation rows, with per-slot entropy and usage; a
  constant slot gives NMI / AMI = NA for its pairs; low redundancy is not a success criterion.
- Then: this amended design, the diff, tests / mutants, G1V13 and the two smokes, pins, time bounds → the supervision's code audit → 6 cells.

## Amendment 2 (2026-11-23 21:12 KST, implementation record; written before any smoke or cell; the text above is kept)
### A2.1 Source as implemented (default off)
- `config.py`: `--routing_pool_mode {soft, hard_top1}` (default soft), `--lambda_slot_recon` (default 0.0).
- `model_siglip2.py`: class `SlotPatchDecoder`, function `slot_recon_terms`; the HPL block right after the soft pooling; the SDC terms
  just before the output update. `train_siglip2.py`: `_validate_r7_args`, log keys, a start-up line and a hard error if any decoder
  tensor is not in the optimiser. `loss_siglip2.py`: the term (.5 × two views in training, the single forward in validation).
- **Decoder size:** n_pos 196 (the CLIP ViT-B/16 grid; a non-parser attribute `slot_recon_positions` exists for the 3-patch test
  fixture only), hidden 1024, output 768. Built after every other module; the global RNG state is saved before and restored after its
  construction, so the other modules' initial values and the RNG stream after the build are those of a run without the decoder.
- **Per-feature σ** (audit item 3): μ_d and σ_d are per feature over the B × N patches. On the audit's counterexample this gives
  [.5, .5, 2]; a single scalar σ is a detected mutant (S9).
- **Zero-mass plan column (HPL fallback), found by the gradient test:** a fallback slot whose plan column has zero mass keeps soft
  mode's clamped denominator: token 0 and d token / dP = v / 1e-6. This is the unchanged soft-mode formula (the same value CURRENT would
  produce for such a column), finite but large. It is not altered here; the per-axis fallback rate shows how often a fallback happens.
- **Agreement:** no post-mask winner agreement is logged (A1.1).

### A2.2 Checks run (synthetic only; nothing read from a dataset except the §3.3 measurement)
- `tests/test_routing_pool_hard.py` 17 tests, `tests/test_slot_recon.py` 15 tests: 32 passed (GDNA_NUM_SEMANTIC_PARTS=5).
- With the related router / distillation / NT-Xent / relation files (19 files): 290 passed, 0 failed (`r7_checks/related_tests.log`).
- Mutants on a scratch copy (`r7_checks/battery.py`, `battery_final.json`): 23 of 23 detected (8 HPL, 15 SDC), the unmutated copy passes
  before and after. First pass 22 of 23 (`battery_observe.json`): "global RNG not restored" survived; the test now also compares the
  RNG state after the build, and the mutant is detected.
- No full suite (audit item 5).

### A2.3 Smoke and cell gates (compare_step.py, fixed now)
- **G1V13:** every train column of both epochs equals the stored CURRENT Flickr run; args = G1V12 + `routing_pool_mode soft`,
  `lambda_slot_recon 0.0`.
- **HPL:** the ten pooling statistics (overall and per-axis fallback rate, per-axis patch share, moved mass) present, finite and in
  [0, 1] on every epoch, training and validation columns; `train_loss_cibhash_ntxent` at epoch 0 differs from CURRENT. Sizes are
  printed as activity, never a failure.
- **SDC:** `loss_slot_recon` and `slot_recon_l0` > 0 on every epoch (training and validation); the active share in [0, 1];
  `train_loss_cibhash_ntxent` at epoch 0 differs from CURRENT; the log line "[slot_recon] decoder: 10 of 10 tensors in the optimizer".
  The shuffle reading is printed.
- **Epoch ratios:** L_rec / L0 and L_shuf − L_rec are taken from the epoch means of the log, valid when the active share is 1 on that
  epoch (every batch then has the same B × 4 terms per image); otherwise NA.

### A2.4 `slot_redundancy.py` (reported only)
- Rows, fixed now: `db` = the opt_train rows (the collision scorer's rows and loader; N 9,000 / 9,450 / 4,500) and `val` = the held-out
  validation rows of the same carve. Image-only deployment forward. No label, caption or test file.
- Per local slot: codewords used, entropy (bits) and entropy / log2 64. Per pair (6): MI, NMI = MI / mean entropy, AMI (sklearn,
  arithmetic). A constant slot gives NA for its pairs.
- Synthetic controls: identical slots NMI 1 / AMI 1; independent slots AMI .0003; constant slot NA; independent 64-way slots at
  N = 500 give NMI .50 but AMI .001, so on the validation rows AMI is the reading and NMI is shown only for completeness.
- Run by `run_slot_redundancy.sh` (cells ARM; baseline CURRENT) after the cells, written once.

## Amendment 3 (2026-11-23 21:15 KST, storage route only; before any smoke or cell; the text above is kept)
- **Finding (21:12 KST, at the first launch attempt):** /data refuses every write ("Read-only file system"), also from a tmux job
  outside the tool sandbox. /proc/mounts still lists it rw; /sys/fs/ext4/sdb1 shows errors_count 3,909,421, first error 2026-05-11,
  last error at the attempt itself. The newest entry under /data/yschoi is dated 2026-11-21 02:16. Reads still work.
  The launcher stopped at its own command file; no trainer started, no smoke directory was created, no attempt was spent.
- **Change (storage only):** the round-7 arms (G1V13, HPL, SDC) write their run directories to the main result layout
  /home/yschoi/GroundedDNA/result, which run_step.sh and the readers already search. `storage_entry_r7.py` is the pinned entry with one
  line changed (the accepted route); `gen_step.py` picks entry and route per arm; `compare_step.py` checks the run directory against
  that arm's route. run_step.sh is unchanged. The first command files (never run) are kept in `cmds/superseded_r7_data_route/`, the
  first pins as `PINS_*.txt.pre_route_*`. The tmux state files go to `stageV8/r7_checks/tmux/`.
- **Disk:** /home has 20 GB free. Measured sizes of the R6 runs: smoke 56 MB, COCO cell 611 MB, NUS / Flickr cell 223 MB each; the SDC
  checkpoints add the decoder (~4.9 M parameters). Three smokes ≈ .2 GB; six cells ≈ 2.5–3 GB. run_step.sh's floor (/home ≥ 3.5 GB) holds.
- **Not changed:** model, loss, flags, seeds, epochs, scorers, readings, verdict rules. Earlier arms keep their route and files.
- The disk fault itself is reported to the user; it needs an administrator (fsck / remount) and is outside this stage.

## Amendment 4 (2026-11-23 21:30 KST, after the three smokes, before any cell; supervision interim audit of the implementation; the text above is kept)
The audit passed the HPL / SDC core and named three record / checker errors. All three were confirmed at the source and fixed. No
training formula, model structure, weight or flag changed; no smoke was re-trained.
### A4.1 Smokes (run once each, 2026-11-23 21:15–21:24, tmux v8r7_smokes rc 0, 488 s)
- G1V13: 7 of 7 checks, identity with the stored CURRENT Flickr log on every train column of both epochs; wall 63 s.
- HPL: 27 of 27, wall 60 s. SDC: 14 of 14, wall 81 s; "[slot_recon] decoder: 10 of 10 tensors in the optimizer, 3,827,456 params".
- Cell guards from the smokes: HPL 8,400 / 3,600 / 3,600 s, SDC 11,400 / 3,600 / 3,600 s (COCO / NUS / Flickr).
- Two-epoch observations (a smoke, not a result): HPL validation fallback per axis .002 / .026 / .016 / .014 at epoch 1 (.010 / .048 /
  .054 / .010 at epoch 0); moved mass .73; validation patch share .43 / .15 / .19 / .23. SDC validation L_rec .967, L0 1.000,
  L_shuf 1.034 at epoch 1.
### A4.2 Fix 1 — status file of a round-7 chain
- `check_step.py` asked for /data/.../runs/v8_<ARM>_cells.status. For HPL / SDC it now reads `stageV8/r7_checks/tmux/` (`status_path`);
  earlier arms keep the old directory; the status check stays. The cells are launched as tmux sessions `v8_HPL_cells` / `v8_SDC_cells`
  with GDNA_TMUX_STATE_DIR set to that directory. `run_step.sh`'s completion note prints the same directory.
### A4.3 Fix 2 — epoch means of the new diagnostic columns
- The trainer divides every epoch sum by len(dataset) although the training loader drops the last short batch (Flickr: 4,480 of 4,500
  rows), so the stored smoke shows train active .99556 and HPL train shares summing to .99556. That convention is kept for every
  existing column (stored logs and the identity checks depend on it).
- The R7 diagnostic columns (`loss_slot_recon`, `slot_recon_l0`, `slot_recon_shuffled`, `slot_recon_active`, `routing_pool_*`) are now
  divided by the rows on which they were observed; a column never observed in an epoch is NaN, not 0 (`_epoch_accumulate`,
  `_epoch_means`). The gradient and every existing column are untouched.
- Stored smoke logs are kept as they are; `out/R7_smoke_recheck_20261123.json` records stored × 4500 / 4480 (active = 1.0, shares sum
  to 1.0). Validation has no dropped batch.
- Amendment 2's rule stands: the epoch ratios are read when the active share is 1; otherwise NA.
### A4.4 Fix 3 — validity of the SDC diagnostics
- New gate `fin>0` (present, finite, > 0 on every epoch) for training and validation L_rec, L0 and L_shuf; the active share stays `in01`.
  A missing / NaN / ±inf value fails the gate = INCOMPLETE input, not a scientific FAIL. B < 2, no active slot or L0 ≈ 0 are NA and never
  a success. Whether L_rec < L0 and L_shuf > L_rec is the separate mechanism reading.
### A4.5 Checks of the fixes
- `tests/test_slot_recon.py` + 1 test (N = 5, batch 2, drop_last: active 1, HPL shares sum 1, old columns keep / N, unobserved → NaN).
- `r7_checks/fixture_checkers.py`: 65 of 65 (the stored SDC / HPL smoke logs pass; a missing column, "", None, NaN, ±inf, 0 or an
  out-of-range value at one epoch fails exactly its check; the status gate refuses without the file, ignores another arm's file, opens
  with it). `r7_checks/fixture_mutants.py`: 5 of 5 mutants of the fixes detected.
- Related tests 291 passed (`r7_checks/related_tests_after_fix.log`); mutation battery 23 of 23 again (`battery_final_after_fix.json`).
- `slot_redundancy.py` wording: labels are not used in MI / NMI / AMI; the existing label-stratified carve is kept (the loader reads the
  training labels to fix the same split). No caption and no test file.
- Pins before these fixes are kept as `PINS_*.txt.pre_fix_*`; new pins PINS_G1V13 / HPL / SDC.
