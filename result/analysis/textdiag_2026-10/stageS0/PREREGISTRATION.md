# Stage S0 pre-registration — input-side diagnostics (plan v2.1 §0.4; written 2026-10-09 before any S0 computation)

Branch `text-diag-2026-09`. No training. Approved by the user 2026-10-09 (plan v2.1, S0). Records:
`result/analysis/textdiag_2026-10/stageS0/` (worktree) and the main-tree bundle
`/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS0_input_diagnostics_20261009/`.
Everything below is descriptive (n = images or rows, bootstrap 95 % CI over images, 1,000 resamples, seed 1234);
no significance test is claimed.

## Shared definitions
- **Images and transform.** Exactly the cache transform (`extract_clip_features._default_transform`: Resize((224, 224))
  without crop, CLIP mean/std). Row → image via the cache's `image_ids.json` under the dataset root
  (`/home/yschoi/GroundedDNA/dataset/{Flickr25k,NUSWIDE,MSCOCO}/`).
- **Patch features in CLIP's joint space (512-d), one forward of frozen `openai/clip-vit-base-patch16`:**
  - `current` = visual_projection(post_layernorm(last_hidden_state[:, 1:])) — the residual-stream tokens the cache stores.
  - `clear` (primary dense, ClearCLIP ECCV 2024 style) = last encoder layer replaced by
    out_proj(softmax(q qᵀ · d^-½) v) on ln_1(h_{L-1}) with **no residual and no FFN**, then post_layernorm and visual_projection.
  - `value` (secondary dense, MaskCLIP-style value path) = out_proj(v(ln_1(h_{L-1}))), no residual, no FFN, then the same heads.
- **Positive controls (must pass before any D7/D8 number is read):** PC1 recomputed last_hidden_state patches equal the
  cached `visual_tokens.f16.npy` rows (mean cosine > .999); PC2 visual_projection(post_layernorm(CLS)) equals the cached
  `visual_global` (mean cosine > .999); PC3 an oracle patch score (score = mask coverage) gives pointing hit > .95 and mass
  ratio ≫ 1; PC4 masks shuffled across images (category kept) give hit ≈ chance and mass ratio ≈ 1 for every feature;
  PC5 the modified `d3_ceilings.py` reproduces the existing `d3/mscoco_v5b.json` probe R values exactly when given the
  original `visual_global`.

## D7 — MS-COCO pointing game (does a slot's query land on the named object?)
- Rows: the 1,000 held-out validation rows of the COCO cache (`train_all_rows − opt_train_rows`; all have captions).
  (The plan's "2,000" is not available on COCO; 1,000 is fixed here.)
- Masks: `dataset/MSCOCO/annotations/instances_{train,val}2014.json`, union of all instances of a category, resized with
  the same squash to 224×224; patch coverage cov_p = mean of the mask over each 16×16 patch (row-major 14×14 = CLIP order).
  A (image, target) pair is eligible when the union covers ≥ 1 % and ≤ 80 % of the image.
- Metrics per pair, score s_p = cos(f_p, t): (i) pointing hit = 1 if argmax_p s_p has cov ≥ .5 (chance = share of such
  patches); (ii) mass ratio = Σ_p softmax(s/τ)_p · cov_p ÷ mean_p cov_p with τ = .01 (chance = 1); (iii) AUC of s over
  patches with cov ≥ .5 vs cov = 0 (chance .5).
- **D7a (feature grounding, model-free):** every annotated category of the image; t = CLIP text feature of
  "a photo of a {category name}.".
- **D7b (caption-query grounding, model-free):** t = the image's cached C_primary_object caption embedding
  (`text_part[:, 1]`, the router's training query before whitening/adapter); target = union of the categories whose name
  occurs in that caption (lower-case word match; single-word names also with +s/+es; multi-word names as phrases;
  **no synonym table**, so "man/woman/player" do not match "person"). Match rate reported; unmatched images excluded.
- **D7c (the trained B1 router):** B1 MS-COCO checkpoints `td3_coco_H2_s42/43/44`; `local_routing_matrix` [B, 196, 4]
  (local slots in order primary object, secondary object, activity/relation, colour/texture); slot weights
  w_m(p) = P[p, m] / Σ_p P[p, m]; mass ratio of slot 1 on the D7b target and the mean of slots 2–4 on the same target;
  caption-routed forward (train mode, frozen quantizer, captions in) and deployed forward (eval, codebook-mean anchors).
- **Pass rule for S1 (fixed now; operational form of plan v2.1's rule — the plan's "3/3 seeds" cannot apply to a seedless,
  model-free comparison, and seeds enter only D7c, which does not use dense features):** `clear − current` has a 95 % CI
  above 0 for the D7a mass ratio, the D7a pointing excess (hit − chance) and the D7b mass ratio, AND the `clear` D7a mass
  ratio CI lies above 1. Otherwise **F-A**: S1 is skipped.

## D8 — axis-caption distinctness (datasets Flickr25K V4, NUS-WIDE V4, MS-COCO V5b; cache `text_part[:, 1:5]`)
- (a) within-image cross-axis cosine (mean over the 6 local pairs), raw and after partial whitening with each dataset's
  `text_whiten_optTrain_localOnly.npz` (γ .25, ε 1e-5, the model's formula); (b) cross-image same-axis cosine
  (20,000 random row pairs, seed 1234) and cross-image cross-axis cosine; (c) 4-way axis identification by nearest axis
  centroid (fit on opt-train rows, scored on held-out rows; chance .25); (d) D2 shared-element rates from the existing
  `d2/*.json` (no re-run); (e) per-axis S_probe re-measured with `d3_ceilings.py` using (i) the cache `visual_global`
  (existing `d3/*.json`), (ii) the mean of `clear` patch features and (iii) the mean of `current` patch features
  (pooling control), all on the same rows and K = 128.
- Rule (plan v2.1): an axis whose best probe R(m) over the features is below the dataset's T (Flickr .10, NUS .15,
  COCO .18) is excluded from the claim.

## D9 — headroom
Per dataset × axis: best probe R(m) − mean-over-seeds B1 deployed codon R(m) (Flickr: `stage1/a3v2_2000` H2;
NUS/COCO: `stage3/a3v2_nuscoco` H2), and the oracle R(m) for reference.
