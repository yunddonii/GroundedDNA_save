# Stage V8 round 6 — NUL / NULG design (written 2026-11-19 03:59 KST; design only, no code, no run)

**Order and decision.**
- User order 2026-11-18 23:50 (plan v8, step 4, conditional).
- Supervision decision 2026-11-19: CIR and TXD / TXS failed their own follow-up rules, so the "earlier approaches insufficient" condition is met.
- This file is submitted for a critical-error audit before any implementation, smoke or cell.

**Scope.** CURRENT-based pair: NUL and NULG, seed 42 × COCO / NUS / Flickr (6 cells), after one identity smoke and two arm smokes. Not combined with CIR or TXS. No G / GR residual heads. 5 codons / 15 nt / G0 / BIOG unchanged.

## 0. Where the plan is today (source facts)
- **Router:** `models/semantic_router.py` `SemanticSinkhornRouter.forward` (l.124).
  - cost = 1 − cos(key_n, anchor_m) over M = 4 local anchors.
  - Unbalanced Sinkhorn (`_log_sinkhorn`, l.45), λ_a = λ_b = 1, ε annealed.
  - The row sum is kept as `target_row_sum` (l.330). The top-p masks renormalise each row to it.
  - Pooling (model l.5875–5884): z_m = Σ_n P_nm v_n / Σ_n P_nm.
- **There is no unassigned patch** (G-d: 0 zero-mass patches), because every row keeps its top-1 after the masks. "1 − max share" is ambiguity, not a nonmatch probability; it is not used here.
- **Existing null path** `--use_null_centroid` (model l.3145 and l.5226): a learnable centroid column, sliced off before pooling and before `routing_matrix_premask`. It is refused with `--free_router anchors` (train l.1391):
  - the student call (model l.5768–5774) gets the four student anchors only;
  - deployment routes with the student anchors, so the null would vanish there;
  - the distillation would compare 5 against 4 columns.
  - It is not reused.
- **Global token:** `global_adapter(visual_global)` (model l.4928), a linear map of the frozen CLIP image embedding. It already sees the whole image.
- **Teacher / student.**
  - Teacher plan = caption anchors.
  - Student plan = `FreeAnchorRouter` anchors (l.2053) through the same router; it routes in deployment.
  - `--lambda_plan_distill` (loss l.3551) = KL(teacher row ‖ student row) over the plan's columns. CURRENT uses target `postmask` = `local_routing_matrix` [B, N, 4].

## (a) What is a nonmatch — a dustbin column with a fixed, image-relative cost
- **One extra column ∅ in every router call.** The same code serves the teacher, the student and deployment. Its cost is fixed by a rule, not learned:
  - b_n = min_m cost_nm (the patch's best local cost, over the 4 local columns of that call);
  - c_∅(image) = mean_n b_n + κ · std_n b_n, with κ = 1;
  - the cost is detached and identical for every patch of the image.
  - In the kernel, log K_n∅ = −c_∅ / ε. The Wasserstein cost includes P_n∅ · c_∅, so dumping mass is not free for the W term.
- **Marginal.**
  - The ∅ column is free: τ_b = 0, through the existing `free_col_mask` of `_log_sinkhorn`. It is excluded from the column budget (b_∅ = 0, the 4 local columns keep b = 1/4).
  - Rows stay as in CURRENT (UOT λ_a). So ∅ takes exactly the mass the rows send it. This is SuperGlue's dustbin marginal idea (§3.2) without its supervised score.
- **Masks.** ∅ is a column like the others in top-p. A patch whose top-1 is ∅ keeps only ∅, or ∅ plus the locals within p.
- **Why fixed and not learnable.**
  - SuperGlue learns the dustbin score z from ground-truth match / non-match labels (§3.3). We have none.
  - The only losses that would move a learnable z are the Wasserstein term and the downstream losses. The Wasserstein term is lowered by any cheaper column, so a learnable z would drift down until everything is ∅ (all-null). Nothing identifies it.
  - The rule ties c_∅ to the image's own cost distribution, so neither extreme is forced.
    - **All-null** would need every patch's best local cost above mean + 1 SD, which is impossible: some patch is at or below the mean.
    - **No null at all** remains possible when the costs are tight. Entropic Sinkhorn still gives a soft share. This is monitored, not prevented.
- **Why κ = 1** (fixed now, one value, no sweep): a conventional "one SD above the image's own mean" tail. It lets the ∅ share vary with the image (more where some patches clearly match no anchor), unlike a fixed quantile.
- **Stated plainly:** this is an image-relative nonmatch. It is "a patch that fits none of the four anchors much worse than the image's typical patch", not an absolute "this is background". An image whose patches all fit still sends its tail toward ∅ softly.

## (b) Teacher, student and deployment carry the same null
- **Router API:** `forward(..., dustbin_kappa: Optional[float] = None)`. None = CURRENT, bit-identical. With a value, the router appends ∅ to cost / kernel / marginals and returns P [B, N, M + 1]: the 4 locals first, ∅ last.
  - `routing_matrix_premask` [B, N, 5] keeps ∅.
  - `semantic_visual_tokens` pools the 4 locals only. This is the same formula as today, so null mass simply leaves the local column sums; nothing is renormalised away. Each row's total (locals + ∅) equals its CURRENT row mass.
- **All three calls pass the same `dustbin_kappa` through `router_kwargs`:** the teacher call (l.5764), the student call (`_kw = dict(router_kwargs)` at l.5768 copies it), and deployment (the student anchors in the main call). Each computes c_∅ from its own anchors' costs, so the meaning is "nonmatch relative to the anchors that route this forward".
- **Model split** (after l.5797):
  - full plan P5 [B, N, 5] → `local_routing_matrix` = P5[..., :4] (the four axis identities unchanged, column order unchanged);
  - `null_mass` = P5[..., 4] [B, N];
  - a new output `routing_matrix_with_null` = P5 (post-mask).
  - Everything downstream that reads 4 local columns is unchanged.
- **Distillation:** the KL runs over 5 columns.
  - premask target: teacher `routing_matrix_premask` [B, N, 5] vs student premask [B, N, 5];
  - CURRENT's `postmask`: the loss reads `routing_matrix_with_null` instead of `local_routing_matrix` when the dustbin is on.
  - So the student is taught where ∅ goes, and ∅ cannot drop out of the distillation.
  - The free anchors stay 4 vectors; ∅ needs no new parameter.
- **Refused with the dustbin** (validator): `--use_null_centroid`, `--null_free_marginal`, `--routing_mass_alpha`, `--route_global_text`, `sparse_ot_gamma`, `--bidirectional_prune_only`, `--lambda_ground_distill`, `--lambda_slot_diversity`, `--lambda_routing_text` (these assume 4 or M columns), `--router_type` ≠ sinkhorn.

## (c) NULG: one global mixing rule, fixed now
- **Null value pool** (same value tokens as the local pooling):
  - z_∅ = Σ_n P_n∅ v_n / Σ_n P_n∅;
  - null share w = Σ_n P_n∅ / Σ_n Σ_{m ∪ ∅} P_nm ∈ [0, 1].
- **Global input:**
  - g′ = (1 − w) · g + w · z_∅, with g = `global_adapter(visual_global)`;
  - w and z_∅ are not detached;
  - g′ replaces g in every place g is read (`semantic_visual_tokens[:, 0]`, quantiser, global codon head, global NT-Xent term).
- **Limits:**
  - w = 0 → g′ = g exactly (CURRENT's global). This is tested bit-exactly with an all-zero ∅ column.
  - All-null → w = 1 and g′ = mean of the patch values. The 4 local columns are empty, so their pooled tokens fall to 0 / 1e-6 (the existing clamp). Coverage loss would show in decoding coverage; it is flagged as degenerate (section e).
  - A single empty local column behaves as in CURRENT (clamp). It is counted.
- **What is claimed.** The global token already encodes the whole image (CLIP embedding), so NULG is not "new information". The hypothesis is *redistribution*: patches that fit no local anchor can still shape the global codon, while leaving the locals purer.
- **What NULG − NUL changes.** Only the global input. It reaches the locals indirectly, because w and z_∅ are differentiable functions of the shared plan and value tokens, so NULG − NUL is not a global-only effect.
- **Risk named now: rare or action evidence sent to ∅.** COCO's action slot has little region of its own (Foreground Mass Ratio ~.12 earlier), so its patches have high best costs and are the likeliest to be dumped. Per-axis E1 / decoding / coverage and per-axis column mass before / after are reported for this reason.

## (d) Minimal change and cell plan
- **Code** (one default-off flag pair):
  - `--routing_dustbin_kappa` (None = off), for NUL and NULG;
  - `--null_to_global` (store_true; needs the dustbin), for NULG.
- **Edits:**
  - `models/semantic_router.py`: append ∅ (cost, kernel, b, free mask, W term), so masks and pooling operate on M + 1. About 30 lines.
  - `model_siglip2.py`: the split, the outputs, and the NULG mix at the global-token stitch (l.5937 region, before the quantiser). About 30 lines.
  - `loss_siglip2.py`: the postmask distillation target picks the 5-column plan. About 3 lines.
  - `train_siglip2.py`: validator, plus log columns `routing_null_mass`, `routing_null_mass_deploy`, `routing_empty_local_frac`, `null_global_weight`.
  - `config.py`: the two flags.
- **Focused tests** (`tests/test_routing_dustbin.py`, real router and model on synthetic CLIP):
  1. Off = CURRENT bit-identical (router outputs, model outputs, loss).
  2. Hand computation of c_∅ and of the free-column Sinkhorn on a tiny case.
  3. Row mass with ∅ = the CURRENT row mass, before and after top-p.
  4. ∅ never enters the local pooling; the local column order is unchanged.
  5. Teacher, student and deployment all return 5 columns; the student call carries the kappa.
  6. Distillation reads 5 columns (premask and postmask); an injected 4-column target raises.
  7. NULG with ∅ ≡ 0 gives g′ == g exactly.
  8. All-null rows: no NaN, empty-local count reported.
  9. Gradient: ∅ cost has none; z_∅ and w reach the value tokens and the router keys.
  - Plus sandbox mutants: ∅ in the budget; ∅ pooled into a local; the student without ∅; the mix not exact at w = 0.
- **Runs:**
  - G1V12 identity smoke (CURRENT under the new source, ALL==cur).
  - NUL and NULG Flickr smokes. Gate: first-batch null mass finite, in (0, 1), and reported for the teacher, student and deployment forwards.
  - Then NUL on GPUs 0–2 and NULG on GPUs 3–5, seed 42, fixed final epoch. One pass.
  - No full suite, no sweep, no second κ.

## (e) Readings fixed before any result
- **Screens.** The unchanged PREREGISTRATION_U2 screen vs CURRENT s42 for each arm. Old verdicts are unchanged.
- **Semantics** (as in rounds 4–5), each arm vs CURRENT and NULG vs NUL:
  - the 12 dataset × axis table of deployed-local E1, precision, U1, decoding AP and coverage;
  - K → RAW → BIOG and the codon-stage share;
  - P(collision | no shared label) (proxy);
  - mAP@R;
  - S4 and usage.
- **Mechanism**, read before the semantic verdict:
  - mean / median null mass per image at the end of training, for the teacher (train log) and in deployment (an extraction hook on the validation forward);
  - the share of images with null mass > .01;
  - the empty-local-column rate;
  - teacher–student agreement on the ∅ column (argmax agreement and the KL share carried by ∅);
  - per-axis local column mass vs CURRENT;
  - for NULG, the mean w.
- **Degenerate bounds** (fixed now). The null hypothesis is "not tested" if the deployment mean null mass is < .01, and "degenerate" if > .5 or the empty-local rate > .05. In either case no semantic reading is attributed to the null.
- **Reproduction candidacy** (seeds 43 / 44 only on supervision review). NUL qualifies if, on ≥ 2 of 3 datasets, against CURRENT:
  1. precision up on ≥ 3 / 4 axes;
  2. E1 not down on ≥ 3 / 4 axes;
  3. mean decoding AP ≥ CURRENT − .01;
  4. no-label proxy ≤ CURRENT;
  5. the mechanism bounds are respected.
- **NULG** qualifies additionally if, against NUL, on ≥ 2 of 3 datasets:
  - mAP@R ≥ NUL;
  - no-label proxy ≤ NUL;
  - mean local decoding AP ≥ NUL − .01.
- **Final say.** Adoption is a separate decision; a candidate is not an adoption.

## Critical points (my own objections, not resolved by design)
1. **No positive evidence yet.**
   - G-d shows the current definition has no unassigned patch. That is evidence that a nonmatch must be *introduced*, not that one exists.
   - The CUB null discard (2026-06-19) and G / GR are not direct refutations, but nothing supports an effect either.
2. **The image-relative rule forces a tail toward ∅ in every image.** If the anchors fit everything well, this removes useful local evidence. An absolute threshold would need a fixed cost scale, which the trained routing keys (packed_residual) do not have.
3. **Rare or action evidence** is the most exposed (point c). NUL could raise precision on object and scene axes by starving the action axis. The per-axis report is required for this reason.
4. **The ∅ share enters the W term at a detached cost.** The anchors and keys can still move the costs so that the tail moves. If the training pushes all best costs together (std → 0), c_∅ → mean, and about half the mass could go to ∅. The > .5 degenerate bound catches this; it is not prevented.
5. **NULG mixes with w** (the null share), not a learned gate. A learned gate would add a parameter that downstream losses could use to switch the change off. The fixed rule is the smaller change, but it means NULG's global changes with every image's null share.
6. **SuperGlue is a structural precedent only** (dustbin column, free marginal). Its score and its training are supervised; ours are not. The literature is no guarantee of any effect.

## Correction and revised design (2026-11-19 04:30 KST; after supervision audit_R6_null_design_20261119.txt; the text above is kept as written)

**C1. The original free-column design is wrong. I reproduced the counterexample with the real `_log_sinkhorn`**
(`out/R6_counterexample_sim.py`, CPU, synthetic costs only):
- **Setup:** N 196, every patch perfect on local 1 (cost [0, 2, 2, 2]), c_null 0, λ_a = λ_b = 1, 20 iterations.
- **Null share:** .7691 at ε 1 and .7412 at ε .1.
- **Row mass:** CURRENT .03065 → .08145 (ε 1); CURRENT .00410 → .00847 (ε .1).
- **Why.** log P = −C/ε + log u_n + log v_m. The free null column keeps log v = 0 while the local columns are scaled down to their budget, so the raw-cost order is not the plan order.
- **Retracted:**
  - the "all-null is impossible" argument (mean + SD inequality);
  - "each row keeps its CURRENT row mass": the extra kernel column changes the UOT row normaliser. What is preserved is only the 5-column plan's own row mass before and after the masks.
  - "free column = SuperGlue's way": SuperGlue Eq. 8–9 is an augmented *balanced* OT with explicit dustbin marginals. Only the existence of a dustbin is a structural reference; our free-UOT column is a separate design.
  - "a learnable score must go to all-null": this is an identification / degeneracy risk, not a proved result.

**C2. Revised nonmatch definition** (supervision's proposal, adopted after checking it on the same synthetic setting).
- **Eligibility, computed once per image** from the image-only student (free-router) anchors, the ones available in deployment:
  - b_n = min_m (1 − cos(k_n, a^free_m)) over the 4 local anchors, with k_n the routing keys;
  - valid patches only; std with correction 0;
  - c_null = mean_valid(b) + 1.0 · std_valid(b);
  - E_n = valid_n ∧ (b_n > c_null);
  - all detached.
- **Kernel.** For every router call of that image (teacher caption anchors, student call, deployment), the null kernel is log K_n∅ = −c_null/ε if E_n, else a finite −1e4. exp(−1e4) = 0 in fp32, so the plan is exactly 0 there and every logsumexp and gradient stays finite, also when no patch is eligible. The free column stays free (v_∅ = 1).
- **Synthetic check** (80 % of patches well matched at cost .2 on one slot, 20 % poorly matched at best cost 1.5; c_null .989; 40 patches eligible, all of them the poorly matched ones):
  - with E, null share on the well-matched patches is .0000 at ε 1 and ε .1;
  - on the eligible patches it is .746 (ε 1) / .995 (ε .1);
  - without E the well-matched patches took .575 at ε 1;
  - the eligible patches' null share still varies with c_null (ε 1: .83 / .74 / .64 / .52 / .29 for c_null .5 / 1 / 1.5 / 2 / 3), so the cost is not irrelevant once E holds;
  - row masses of the eligible rows still differ from CURRENT (reported, not rescaled).
- **What the null now means.** A relative nonmatch *candidate* that the image-only router allows. It is not a background label judged by the caption teacher.
  - The teacher never decides eligibility; it only distributes mass over its 4 columns + null among the eligible patches.
  - Student-anchor errors therefore limit where the teacher may reject (trade-off kept).
- **Distillation support.** Teacher and student plans share the same E, so the teacher's null support is always inside the student's: no KL support mismatch.
- **No-null images.** All E false → null 0. This is normal and tested: forward and backward finite.

**C3. Code-path rules taken from the audit.**
- Postmask distillation stays "teacher postmask vs student premask", both with 5 columns.
- The NULG mix updates `out["global_visual_token"]` as well as `semantic_visual_tokens[:, 0]`.
- Null statistics come from outputs that are already computed (the teacher plan and the existing student call). No extra training forward.
- Training statistics on augmented images and the caption-free deployment statistics are kept apart. The deployment statistics come from `stageV8/null_stats.py`: a scoring-time deploy forward of the final checkpoint on the held-out rows, like the other scorers.
- The null pool uses the same value tensor as the local pooling.
- g and z_null pass through different maps, so w is not an information share. NULG stays a redistribution hypothesis.
- **Empty locals:** an empty local pool still quantises to a valid codon, so decoding coverage cannot detect an empty axis. The direct empty-local rate and per-axis column mass are reported. The all-null pool is a mass-weighted mean, not a plain mean.

**C4. Verdict rules, made explicit (replaces (e)'s candidacy lines).**
- **NUL** is a seed 43 / 44 candidate if, on ≥ 2 of 3 datasets, against CURRENT:
  - precision up on ≥ 3 / 4 axes;
  - E1 not down on ≥ 3 / 4 axes;
  - mean decoding AP ≥ CURRENT − .01;
  - no-label proxy ≤ CURRENT;
  - the mechanism bounds hold.
- **NULG** is a candidate only if, on ≥ 2 of 3 datasets, it meets the same CURRENT conditions *itself* and, on those same datasets, against NUL:
  - mAP@R ≥ NUL;
  - no-label proxy ≤ NUL;
  - mean local decoding AP ≥ NUL − .01.
  - NUL's pass is not inherited.
- **Axis guard.** If an axis shows a loss of local mass together with a decoding or coverage fall, no automatic expansion follows from a 3 / 4 improvement. The action axis is no exception.
- **Bounds.** .01 / .5 / .05 are operating bounds, not optimal values, read with the per-image null distribution and the empty-axis rate. Deployment null < .01 means "mechanism inactive in this setting", not a refutation of the null idea.
- **Smoke gate.** Per-image null may be 0, so there is no strict (0, 1) per image. Instead:
  - synthetic active and null-zero paths;
  - finite gradients;
  - real-batch activity reported for the teacher and the student;
  - the deployment share from the smoke's scoring.
