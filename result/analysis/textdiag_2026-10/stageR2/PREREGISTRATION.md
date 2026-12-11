# Stage R2 — does the per-slot two-view term (cibhash) make the slots alike by letting every slot identify the image through a shared component?

Written 2026-10-28 before any probe ran. No training, no codebook write, no official test rows. User decision (2026-10-28):
diagnose R2 first, then B1 → B2 → A.

## Question

R2 (plan §0.2) says the dominant term — per-slot instance NT-Xent on the pre-VQ slot tokens of two augmented views
(`loss_siglip2.py::_loss_cibhash_visual_per_codebook`, λ 1.5 COCO/NUS, 1.0 Flickr, τ .3, dynamic τ α .3 on raw axis captions,
global slot skipped) — pushes every slot to carry the whole-image summary, because each slot alone must pick its own image out of
127 other rows and the whole-image information is the most discriminative. The proposed mechanism makes one measurable
prediction on the trained tokens: **the instance-identifying information lives in the component the four local slots share**, not in
what distinguishes them.

## Material

Checkpoints: the v6 base `V6c1fK64apG0PS_N44` (COCO) and `V6fK64apG0PS_N9` (NUS, Flickr), seeds 42–44, final `model_state_dict.pth`;
matched text-OFF runs `S2cK64G0OFF_N44` / `S2cK64G0OFF_N9` / `S2condK64G0OFF_N9` (cibhash on, text terms off). Source = the frozen
snapshot `/home/yschoi/gdna_textdiag_snap/ra_20261028`. Rows = held-out training rows (train_all − opt_train: COCO 1000, NUS 1050,
Flickr 500), both cached augmented views (`visual_tokens_aug0/1`), exactly the two inputs the loss sees.

Routing modes: **T** (training mode, caption anchors, quantizer frozen) = the tokens cibhash was computed on; **D** (deployment,
student router, no captions) reported alongside.

## Quantities (per slot m; z_m = pre-VQ slot token `semantic_visual_tokens[:, m]`, slot 0 = global, 1–4 local)

Decomposition per image and view: c = mean of the four local tokens (the shared component), r_m = z_m − c (what is specific to slot m).

1. **Instance top-1** = fraction of images whose view-1 token's nearest view-2 token (cosine) is the same image. Two difficulties:
   among all n held-out images, and inside blocks of 64 images (= the 2B = 128-row batch the loss uses; "batch-64").
   Computed for z_m (full), c (common only), r_m (residual only).
2. **Cross-slot top-1**: view-1 slot m against view-2 slot m′ (m ≠ m′). High values mean the slots are interchangeable identifiers.
3. **Cosine geometry**: positive cos(z1_m^i, z2_m^i); other-image same-slot cos; same-image other-slot cos (this is what B1 would add
   as negatives); **B1 violation rate** = fraction of images where some same-image other slot (view 2) scores above the positive.
4. **Energy share** ‖c‖² / mean_m ‖z_m‖² and the mean pairwise slot cosine (= Slot Similarity on these rows).
5. **NT-Xent value** per slot on batch-64 blocks (τ .3): static τ vs the dynamic τ the base uses (raw caption cos, α .3), on z, r, c.
6. **Dynamic-τ spread** on the same rows: percentiles of the multiplier 1 + .3·cos_tt per slot (positive pair = 1.30).

Image bootstrap 95 % CIs on the top-1 rates; 3 seeds reported separately. Descriptive — no hypothesis test.

## Pre-declared reading (thresholds chosen before running; batch-64 difficulty, T mode, base runs)

- **R2 supported**: for ≥ 3 of the 4 local slots, residual top-1 ≤ 0.5 × full top-1, AND common-only top-1 ≥ 0.8 × the mean full top-1.
  Reading: cibhash's instance signal is carried by the shared component; the term can be satisfied by making the slots alike.
- **R2 not supported**: for ≥ 3 of 4 local slots, residual top-1 ≥ 0.8 × full top-1. Reading: each slot identifies the image on its own;
  the slot similarity has another cause, and replacing cibhash (B1/B2/A) is not expected to lower it.
- Anything in between: partial; report both numbers and do not claim a mechanism.
- **B1 outlook** (reported, not a gate): violation rate ≥ .20 on some slot → the B1 negatives are hard and would carry gradient;
  ≈ 0 → B1 negatives are already easy and B1 would change little.
- **OFF comparison**: a larger common share / smaller residual top-1 in OFF than in the base is consistent with the text terms being
  what pulls the slots apart (the e4 .955 → e44 .739 trajectory); the reverse would contradict it.
- **Dynamic τ**: the multiplier spread is expected to be ≈ 1.12–1.30 (project log 2026-08: 1.12–1.22 on the old captions); if the
  static-vs-dynamic NT-Xent difference is < 5 % of the value, the per-pair temperature is close to inert as a similarity-aware mechanism.

## Consequence

- Supported → proceed to B1 (same-image other-slot negatives inside the cibhash term) as the user ordered; B2 (joint code NT-Xent)
  and A (t↔v replacement) after.
- Not supported → report; B1 may still be tried for its direct effect on the slot similarity, but R2 is no longer the stated cause.

## Files

`r2_instance_probe.py` (this directory), per-run JSON + logs in the main tree bundle
`/home/yschoi/GroundedDNA/result/analysis/textdiag_stageR2_instance_20261028/`, summary `SUMMARY_R2.md` here.
