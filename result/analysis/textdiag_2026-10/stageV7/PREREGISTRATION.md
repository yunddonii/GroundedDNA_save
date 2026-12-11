# Stage V7 — step 0 gates for the user's five-step redesign (pre-registration)

Written 2026-11-12 18:29 KST, before any step-0 number exists. Plan: `/home/yschoi/.claude/plans/hidden-tinkering-pine.md` §000000 (v7),
approved by the user 2026-11-12. No training, no source change, no official split, no test file. Validation-protocol rows only.

## What is asked
Can a text-derived codebook route patches without per-image captions and without a student router, so that training and deployment
use the same routing? The user proposed routing with the MEAN of each slot's text-initialised codewords; the review predicted that
an image-independent mean cannot separate the axes and proposed routing by the NEAREST codeword instead. This step measures both on
existing checkpoints before any training arm is designed.

## Inputs (fixed)
- Checkpoints (CURRENT, final `model_state_dict.pth`): COCO `261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s{42,43,44}+...`;
  NUS `261022+nuswide_..._td1_nus_V6fK64apG0PS_N9_s42+...`; Flickr `261022+flickr25k_..._td1_flickr_V6fK64apG0PS_N9_s42+...`
  (all under /home/yschoi/GroundedDNA/result/).
- Rows: held-out training rows (train_all − opt_train) of each run's own cache, the first 1,000 with COCO GT targets on COCO
  (same selection rule as `stageRA/eps_sweep.py`), the first 1,000 on NUS / Flickr. COCO GT maps `stageRA/coco_targets_v6c1f.npz`.
- Source: frozen snapshot `/home/yschoi/gdna_textdiag_snap/ra_20261029a` (contains `models/sparse_ot.py`); the router module is
  called through its existing keyword arguments only (`epsilon_override`, `cost_bias`, `sparse_ot_gamma`).

## Routing variants (keys = frozen dense CLIP patch embeddings: visual_projection(post_layernorm(dense half)), 512-d)
Text centroids: per local axis m, spherical k-means with K = 64 (deterministic k-means++ seed 0, 30 iterations) on the axis-m raw
CLIP caption features of the run's opt_train rows only. Centred version: captions minus their opt_train mean before k-means;
keys minus the mean dense key of 1,000 opt_train rows (first 1,000 in cache order).
- STU: the run's own deployment forward (student anchors, adapted keys, its own epsilon and top-p). Comparator.
- CAP / CAP-c: per-image raw (centred) axis captions as anchors. Upper reference, needs captions.
- MEAN / MEAN-c: anchor m = normalised mean of the 64 centroids of axis m, the same for every image (the user's literal proposal).
- NEAR / NEAR-c: kernel cost 1 − max_k cos(key_n, centroid_{m,k}) via `cost_bias` (MX form of 2026-10-28), same for every image.
Each of CAP, MEAN, NEAR (raw and centred) under two OT operators:
- E: entropic UOT with the run's marginals and confidence-adaptive top-p, epsilon .015 (the AA2 rule for this space);
- S<γ>: quadratic sparse UOT, same marginals, no top-p, γ ∈ {10, 2, .5}. The γ used in the gate is fixed by matched sparsity:
  the γ whose CAP slots-per-patch is closest to CAP under E (computed per run, before reading any NEAR / MEAN number).

## Readings (per run; image means; COCO GT readings on COCO only)
top-1 of the routing plan for primary → slot 1, other object → slot 2, background → slot 4 (GT coverage ≥ .5); mass ratio of
primary in slot 1 and other in slot 2 (chance 1); slots per patch; share of patches with zero row mass (G-d) and with row mass below
.01 × the image mean (near-zero); empty-slot rate; mean pairwise slot-token cosine of the pooled adapted values (what the codes see);
G-b: slot tokens pooled from the frozen keys by each plan, assigned to the nearest centroid of the same space: centroids used of 64,
perplexity, and agreement with the nearest centroid of the image's own axis caption (with its chance level Σ p_k q_k).

## Pre-registered decisions
- Positive control (must hold before reading anything else): CAP under E on COCO s42 reproduces the stored
  `stageRA/out/epssweep_base_s42` row frozen@0.015 top-1 .69 / .81 / .38 within ±.02 (keys and anchors do not depend on the
  checkpoint; only marginal / top-p settings do). If it fails, stop and find out why.
- G-a (routing): a NEAR variant (NEAR or NEAR-c, under E or the matched S) passes if, on the COCO 3-seed mean AND on ≥ 2 of 3 seeds,
  its top-1 primary → 1 AND other → 2 both exceed STU's. If several pass, the one with the highest mean of the two is carried
  (selection disclosed). MEAN variants are judged by the same rule and reported; written prediction: MEAN fails.
- G-b (codebook health of the carried variant): on every local slot, ≥ 32 of 64 centroids used and perplexity ≥ 16 (COCO 3-seed mean
  and NUS / Flickr s42). Failing G-b marks a collapse risk for the training arm, not a stop.
- G-c (relation for the contrastive step): read only, from `stagePCM/relation/stats_all.json` (positive / negative / unknown shares,
  rows without a positive at B = 64). No new computation.
- G-d (step ⑤): if the zero-row share is < .01 under both operators, step ⑤'s "patches no slot received" does not exist and the global
  pooling is defined instead by a dustbin slot or by weight 1 − (max slot share); decided with the user.
- Training arms are designed only for a variant that passes G-a. If none passes, report and stop.

Descriptive; n = 3 seeds on COCO, 1 on NUS / Flickr; no test.

## Amendment 1 (2026-11-12, before any number; written before the second smoke, whose log ends 18:31:50 KST. First written as "18:40", an estimate ahead of the clock; corrected 18:35 from file times)
The COCO run directories no longer hold a top-level `model_state_dict.pth`; the final epoch is `epoch_ckpt/e044/model_state_dict.pth`
(the same file the VG bundle used as CURRENT). COCO uses that file; NUS / Flickr use their top-level final files. A first smoke stopped
at checkpoint loading (no reading produced).

## Amendment 2 (2026-11-12 18:34 KST, after the runs ended 18:33:32, before any reading was looked at; first written as "18:36", corrected from file times)
Flickr has only 500 held-out training rows (train_all − opt_train = 500; NUS 1,050, COCO 1,000), so its run used all 500. The summary
checks rows = min(1,000, available) per dataset instead of 1,000. No rule changes; Flickr enters only G-b and G-d.

## Correction note 2026-11-13 17:03 KST (after the results; supervision audit_v7_g0_20261113; no rule changes)
- "deterministic k-means++ init" above: the implemented seeding draws with p ∝ (1 - max cos)^2, not the standard p ∝ 1 - cos (squared Euclidean distance on unit vectors). The registered procedure is kept as run; the name was inaccurate.
- "Upper reference" for CAP means a privileged-caption reference, not a guaranteed upper bound.
- "the γ ... closest to CAP under E" was applied per space (raw: CAP; centred: CAP-c), as implemented in summarize_g0.py before the full-run numbers were read.
- The amendment times were first written as estimates ahead of the clock and later corrected from file times; the file contents and mtimes alone do not independently prove the order "before the readings were seen".
