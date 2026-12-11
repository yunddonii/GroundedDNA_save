# Stage V7 step 0 — summary (PREREGISTRATION.md)

Positive control (COCO s42 CAP|E vs stored eps_sweep frozen@0.015 .69 / .81 / .38): 0.685 / 0.808 / 0.380 -> PASS

Matched gamma (raw / centred): coco_s42 10 / 2, coco_s43 10 / 2, coco_s44 10 / 2, nus_s42 2 / 2, flickr_s42 10 / 2

## G-a, COCO (STU = the run's own deployed student)

| variant | top-1 primary (s42 / s43 / s44; mean) | top-1 other | top-1 background | mass primary / other | slots/patch | slot cos | zero-row |
|---|---|---|---|---|---|---|---|
| STU | 0.573 / 0.605 / 0.602; 0.593 | 0.292 / 0.323 / 0.314; 0.310 | 0.338 / 0.361 / 0.355; 0.351 | 1.94 / 1.23 | 2.92 | 0.770 | 0.000 |
| CAP|E | 0.685 / 0.685 / 0.685; 0.685 | 0.808 / 0.808 / 0.808; 0.808 | 0.380 / 0.380 / 0.380; 0.380 | 2.71 / 3.18 | 1.95 | 0.668 | 0.000 |
| CAP-c|E | 0.660 / 0.660 / 0.660; 0.660 | 0.809 / 0.809 / 0.809; 0.809 | 0.370 / 0.370 / 0.370; 0.370 | 2.86 / 3.55 | 1.40 | 0.607 | 0.000 |
| MEAN|E | 0.367 / 0.367 / 0.367; 0.367 | 0.316 / 0.316 / 0.316; 0.316 | 0.459 / 0.459 / 0.459; 0.459 | 1.24 / 1.20 | 3.48 | 0.917 | 0.000 |
| MEAN|S* | 0.362 / 0.362 / 0.362; 0.362 | 0.285 / 0.285 / 0.285; 0.285 | 0.476 / 0.476 / 0.476; 0.476 | 1.25 / 1.24 | 3.78 | 0.914 | 0.000 |
| MEAN-c|E | 0.236 / 0.236 / 0.236; 0.237 | 0.116 / 0.116 / 0.116; 0.116 | 0.250 / 0.250 / 0.250; 0.250 | 0.98 / 0.54 | 1.83 | 0.726 | 0.000 |
| MEAN-c|S* | 0.237 / 0.237 / 0.237; 0.237 | 0.127 / 0.127 / 0.127; 0.127 | 0.248 / 0.248 / 0.248; 0.248 | 0.97 / 0.53 | 1.33 | 0.678 | 0.000 |
| NEAR|E | 0.558 / 0.558 / 0.558; 0.558 | 0.323 / 0.323 / 0.323; 0.323 | 0.380 / 0.380 / 0.380; 0.380 | 2.08 / 1.33 | 2.30 | 0.755 | 0.000 |
| NEAR|S* | 0.568 / 0.568 / 0.568; 0.568 | 0.318 / 0.318 / 0.318; 0.318 | 0.374 / 0.374 / 0.374; 0.374 | 1.99 / 1.28 | 2.74 | 0.772 | 0.000 |
| NEAR-c|E | 0.572 / 0.572 / 0.572; 0.572 | 0.400 / 0.400 / 0.400; 0.400 | 0.362 / 0.362 / 0.362; 0.362 | 2.35 / 1.66 | 1.47 | 0.662 | 0.000 |
| NEAR-c|S* | 0.568 / 0.568 / 0.568; 0.568 | 0.403 / 0.403 / 0.403; 0.403 | 0.347 / 0.347 / 0.347; 0.347 | 2.32 / 1.65 | 1.23 | 0.645 | 0.000 |

| candidate | mean both above STU | seeds both above (of 3) | verdict |
|---|---|---|---|
| MEAN|E | False | 0 | fail |
| MEAN|S* | False | 0 | fail |
| MEAN-c|E | False | 0 | fail |
| MEAN-c|S* | False | 0 | fail |
| NEAR|E | False | 0 | fail |
| NEAR|S* | False | 0 | fail |
| NEAR-c|E | False | 0 | fail |
| NEAR-c|S* | False | 0 | fail |

G-a: no NEAR variant passes. MEAN variants passing: none (prediction: none).

## G-b, codebook use of the text centroids (slot tokens pooled from frozen keys by each plan; nearest centroid of the same space)

| run | variant | used of 64, slots 1-4 | perplexity, slots 1-4 | agreement with own caption's centroid (chance) |
|---|---|---|---|---|
| coco_s42 | STU (raw) | 54 / 55 / 55 / 59 | 33.1 / 31.3 / 31.7 / 35.0 | 0.25 (0.02) / 0.21 (0.02) / 0.14 (0.02) / 0.37 (0.02) |
| coco_s42 | CAP|E (raw) | 58 / 61 / 56 / 58 | 40.4 / 37.7 / 33.0 / 42.6 | 0.40 (0.02) / 0.38 (0.02) / 0.20 (0.02) / 0.46 (0.02) |
| coco_s42 | MEAN|E (raw) | 57 / 59 / 55 / 59 | 29.8 / 35.2 / 30.8 / 37.6 | 0.20 (0.02) / 0.21 (0.02) / 0.14 (0.02) / 0.36 (0.02) |
| coco_s42 | NEAR|E (raw) | 56 / 60 / 57 / 59 | 35.7 / 36.9 / 33.6 / 39.0 | 0.25 (0.02) / 0.21 (0.02) / 0.14 (0.02) / 0.40 (0.02) |
| coco_s42 | NEAR-c|E (c) | 62 / 61 / 62 / 62 | 50.8 / 36.9 / 38.1 / 47.0 | 0.36 (0.02) / 0.23 (0.02) / 0.16 (0.02) / 0.39 (0.02) |
| coco_s43 | STU (raw) | 56 / 58 / 53 / 60 | 33.0 / 32.3 / 29.8 / 36.8 | 0.26 (0.02) / 0.21 (0.02) / 0.14 (0.02) / 0.38 (0.02) |
| coco_s43 | CAP|E (raw) | 58 / 61 / 56 / 58 | 40.4 / 37.7 / 33.0 / 42.6 | 0.40 (0.02) / 0.38 (0.02) / 0.20 (0.02) / 0.46 (0.02) |
| coco_s43 | MEAN|E (raw) | 57 / 59 / 55 / 59 | 29.8 / 35.2 / 30.8 / 37.6 | 0.20 (0.02) / 0.21 (0.02) / 0.14 (0.02) / 0.36 (0.02) |
| coco_s43 | NEAR|E (raw) | 56 / 60 / 57 / 59 | 35.7 / 36.9 / 33.6 / 39.0 | 0.25 (0.02) / 0.21 (0.02) / 0.14 (0.02) / 0.40 (0.02) |
| coco_s43 | NEAR-c|E (c) | 62 / 61 / 62 / 62 | 50.8 / 36.9 / 38.1 / 47.0 | 0.36 (0.02) / 0.23 (0.02) / 0.16 (0.02) / 0.39 (0.02) |
| coco_s44 | STU (raw) | 56 / 58 / 55 / 59 | 31.4 / 32.1 / 31.2 / 35.8 | 0.24 (0.02) / 0.22 (0.02) / 0.15 (0.02) / 0.37 (0.02) |
| coco_s44 | CAP|E (raw) | 58 / 61 / 56 / 58 | 40.4 / 37.7 / 33.0 / 42.6 | 0.40 (0.02) / 0.38 (0.02) / 0.20 (0.02) / 0.46 (0.02) |
| coco_s44 | MEAN|E (raw) | 57 / 59 / 55 / 59 | 29.8 / 35.2 / 30.8 / 37.6 | 0.20 (0.02) / 0.21 (0.02) / 0.14 (0.02) / 0.36 (0.02) |
| coco_s44 | NEAR|E (raw) | 56 / 60 / 57 / 59 | 35.7 / 36.9 / 33.6 / 39.0 | 0.25 (0.02) / 0.21 (0.02) / 0.14 (0.02) / 0.40 (0.02) |
| coco_s44 | NEAR-c|E (c) | 62 / 61 / 62 / 62 | 50.8 / 36.9 / 38.1 / 47.0 | 0.36 (0.02) / 0.23 (0.02) / 0.16 (0.02) / 0.39 (0.02) |
| nus_s42 | STU (raw) | 59 / 51 / 46 / 60 | 29.3 / 28.2 / 17.0 / 35.1 | 0.27 (0.02) / 0.18 (0.03) / 0.14 (0.01) / 0.33 (0.03) |
| nus_s42 | CAP|E (raw) | 61 / 51 / 48 / 61 | 39.0 / 27.0 / 20.0 / 41.6 | 0.42 (0.02) / 0.25 (0.04) / 0.16 (0.01) / 0.45 (0.03) |
| nus_s42 | MEAN|E (raw) | 56 / 53 / 51 / 58 | 29.3 / 28.2 / 22.0 / 40.4 | 0.24 (0.02) / 0.22 (0.04) / 0.14 (0.01) / 0.38 (0.03) |
| nus_s42 | NEAR|E (raw) | 54 / 52 / 52 / 61 | 29.3 / 27.9 / 21.8 / 41.7 | 0.26 (0.02) / 0.21 (0.03) / 0.14 (0.01) / 0.37 (0.03) |
| nus_s42 | NEAR-c|E (c) | 56 / 58 / 62 / 60 | 30.4 / 30.4 / 35.4 / 42.4 | 0.21 (0.01) / 0.18 (0.03) / 0.20 (0.02) / 0.29 (0.02) |
| flickr_s42 | STU (raw) | 56 / 45 / 52 / 56 | 35.2 / 21.4 / 31.0 / 33.7 | 0.31 (0.02) / 0.13 (0.03) / 0.10 (0.02) / 0.34 (0.04) |
| flickr_s42 | CAP|E (raw) | 55 / 46 / 53 / 56 | 39.6 / 25.6 / 32.3 / 38.3 | 0.49 (0.02) / 0.15 (0.02) / 0.14 (0.01) / 0.40 (0.04) |
| flickr_s42 | MEAN|E (raw) | 56 / 51 / 52 / 57 | 33.8 / 25.2 / 31.1 / 35.7 | 0.29 (0.02) / 0.12 (0.02) / 0.11 (0.02) / 0.33 (0.04) |
| flickr_s42 | NEAR|E (raw) | 56 / 52 / 52 / 57 | 36.1 / 26.4 / 32.8 / 37.4 | 0.33 (0.02) / 0.11 (0.02) / 0.12 (0.01) / 0.32 (0.03) |
| flickr_s42 | NEAR-c|E (c) | 62 / 59 / 59 / 63 | 44.7 / 41.0 / 44.4 / 49.2 | 0.26 (0.02) / 0.11 (0.01) / 0.13 (0.01) / 0.25 (0.02) |

## G-c, caption relation (read from stagePCM/relation/stats_all.json, no new computation)

| dataset | axis | eligible rows | positive | negative | unknown | rows with no positive at B = 64 |
|---|---|---|---|---|---|---|
| coco | C_primary_object | 0.966 | 0.0295 | 0.651 | 0.320 | 0.42 |
| coco | C_other_object | 0.999 | 0.0196 | 0.699 | 0.281 | 0.63 |
| coco | C_action | 0.697 | 0.0157 | 0.278 | 0.706 | 0.63 |
| coco | C_scene_type | 1.000 | 0.0582 | 0.698 | 0.244 | 0.18 |
| nus | C_primary_object | 1.000 | 0.0165 | 0.700 | 0.284 | 0.54 |
| nus | C_condition | 0.998 | 0.1055 | 0.697 | 0.197 | 0.13 |
| nus | C_action | 0.731 | 0.0221 | 0.354 | 0.624 | 0.58 |
| nus | C_scene_type | 0.998 | 0.0715 | 0.691 | 0.237 | 0.15 |
| flickr25k | C_primary_object | 1.000 | 0.0223 | 0.698 | 0.280 | 0.54 |
| flickr25k | C_condition | 0.903 | 0.0651 | 0.578 | 0.357 | 0.28 |
| flickr25k | C_action | 0.762 | 0.0142 | 0.369 | 0.616 | 0.60 |
| flickr25k | C_scene_type | 0.735 | 0.0298 | 0.314 | 0.656 | 0.45 |

## G-d: largest zero-row share over every variant and run = 0.0000; near-zero (row mass < .01 x image mean), max over runs: STU 0.0000, NEAR|E 0.0000, NEAR-c|E 0.0000, CAP|E 0.0000
Rule: < .01 under both operators -> step 5 needs a dustbin slot or a 1 - max-share weight (user decision).

---

## Correction 2026-11-13 17:03 KST (supervision audit_v7_g0_20261113, sha256 491d75f7...; re-aggregation only, no run; the text above is kept as generated, sha256 before this note 01518dcd0ab74e07)
- G-a FAIL stands for all 8 candidates (independently recomputed by the supervision). Scope: the fixed MEAN / NEAR settings of this step (caption k-means K 64, frozen dense keys, epsilon .015 or the listed sparse gamma). Not a statement about learned or student-free routing in general, nor about the user's hypothesis.
- Comparator: CAP / MEAN / NEAR are one deterministic routing on fixed keys and centroids, compared with three trained STU checkpoints; they are not three independent candidate replicates. Their routing readings are identical across checkpoints; the slot-token cosine is not (it pools each checkpoint's adapted values). A deployment-substitute gate, not a single-factor ablation of the router.
- CAP is a privileged-caption reference, not a guaranteed upper bound.
- G-b table above compared STU (raw readout) with NEAR-c (centred readout), which mixes the readout space with the routing change. Same-space table: SUMMARY_G0_SAMESPACE_20261113.md. In the centred space NEAR-c minus STU = COCO +.0087 / -.0193 / -.0150 / -.0063, NUS -.0320 / -.0110 / -.0030 / +.0180, Flickr -.0080 / -.0280 / +.0100 / -.0080. No routing gain in caption agreement is claimed. On NUS and Flickr the centred readout itself lowers the primary and scene agreement for STU.
- Matched gamma = the closest available grid value by CAP (raw) / CAP-c (centred) sparsity, not an exact match (COCO raw CAP|E 1.9483 vs S10 2.3764 vs S2 1.4687).
- Top-1 = argmax of each operator's final plan, zero-mass rows counted as misses; for E this equals the pre-mask argmax; this equivalence is not claimed for S.
- Codebook use "every variant >= 45 on NUS / Flickr" held only for the tabled variants; over all stored variants the minimum is 43 (NUS MEAN-c|S10|raw, slot 2). NEAR-c|E on COCO uses 62 / 61 / 62 / 62; "59-63" included the sparse operators.
- G-c "rows with no positive at B = 64" is the expectation mean_i(1 - p_i)^63 under random batches, not a measured training batch.
- Implementation wording: (a) the centroid seeding in g0_route.py (lines 33-35) draws with p ∝ (1 - max cos)^2; standard k-means++ on unit vectors uses squared Euclidean distance, p ∝ 1 - cos. The seeding is a D^4-type variant; the Lloyd step is spherical k-means. The source and results are kept; no evidence it caused the failure. (b) "no buffer write" (g0_route.py docstring) is inaccurate: the training-mode teacher forward updates the in-memory text_prototype_ema tracker (snapshot model_siglip2.py 4874-4888). That tracker is read only when eval_routing_mode == text_prototype (4841-4847); this run has codebook_mean. The codebook EMA and dead-code revival are blocked (quantizer update_mode set to frozen_for_diag; the update needs update_mode == "ema", model_siglip2.py 1192). Correct wording: no parameter, codebook or checkpoint update; an inactive tracker is updated in memory.
- Stored readings are rounded to 4 decimals; the smallest gate margin (.0006) does not flip at that precision. Future outputs keep full precision.
