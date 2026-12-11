# Stage DA — reference ladder for the decoding AP (validation rows; descriptive, no test)

New rows (seed-free or one k-means seed, `stageDA/ref_ladder.py`, pre-note `PRENOTE_REF_LADDER.md`): prior, random, CLIP k-means, CLIP semantic, CLIP probe, label oracle.
Stored rows: shuffled floor / other-slot / own-slot codon / own-slot codeword of CURRENT (seeds 42-44 mean, `stageV7/out_v4/CURRENT/decoding`);
text-OFF own-slot codon (3 seeds; COCO = S2cK64G0OFFW15 N44, NUS = S2cK64G0OFF N9, Flickr = S2condK64G0OFF N9); G5 P2 and G1 OWN (v6 base, seeds 42-44; on COCO the v6 base, not T10W15).

**Revision 2 (2026-11-24, after the supervision's audit of the first summary; the first version is kept as `SUMMARY_REF_LADDER.v1_20261124_1743.md`).** Changes: (1) the NUS / Flickr text-OFF rows now read the BIOG-endpoint files (`stageRA/postbio/decoding_BIOG`), the same endpoint as CURRENT; version 1 read the RAW-endpoint files of `stageV6/v6f_*`, a mixed-endpoint comparison (NUS .522 -> .519, Flickr .504 -> .501 on the mean); (2) row labels state what was fitted; (3) the source manifest and the endpoint of every row are listed below; (4) the reading notes are narrowed. No ref JSON was changed.

**Endpoints.** CURRENT and text-OFF 'codon' rows = the local slot's codon AFTER the global-first projection (wrapper `stageRA/postbio_score.py --mode BIOG`; evidence = the `[postbio] mode BIOG` line in each file's .log, not a field of the JSON). 'codeword' = codebook index. G1 / G5 rows = pre-projection tokens / codewords of the v6 base. The new CLIP rows have no codon: they are partitions of the frozen global feature.

## coco (n_train 9000, n_heldout 1000; axes primary_object / other_object / action / scene_type)

| reading | primary_object | other_object | action | scene_type | mean |
|---|---|---|---|---|---|
| prior (no image information) | 0.280 | 0.442 | 0.321 | 0.225 | 0.317 |
| random 64-state code (control) | 0.266 | 0.429 | 0.309 | 0.213 | 0.304 |
| CURRENT, codes shuffled across images (stored floor) | 0.202 | 0.300 | 0.214 | 0.139 | 0.214 |
| frozen CLIP global, k-means 64 (cells made without captions; k-means and lookup fitted on opt_train) | 0.566 | 0.613 | 0.540 | 0.528 | 0.562 |
| text-OFF model, own-slot codon (n=3) | 0.453 | 0.578 | 0.477 | 0.466 | 0.493 |
| CURRENT, other slots' codon (mean of 3) | 0.420 | 0.599 | 0.497 | 0.477 | 0.498 |
| **CURRENT, own-slot codon** | 0.562 | 0.664 | 0.575 | 0.601 | 0.601 |
| CURRENT, own-slot codeword | 0.571 | 0.681 | 0.594 | 0.619 | 0.616 |
| slot token, k-means 64 on caption-word scores (G5 P2, n=3) | 0.627 | 0.711 | 0.634 | 0.676 | 0.662 |
| frozen CLIP global, k-means 64 on caption-word scores | 0.651 | 0.721 | 0.646 | 0.642 | 0.665 |
| slot token, linear probe (G1 OWN, n=3) | 0.669 | 0.760 | 0.666 | 0.745 | 0.710 |
| frozen CLIP global, linear probe | 0.713 | 0.762 | 0.674 | 0.691 | 0.710 |
| label oracle, 64 cells (uses held-out labels) | 0.844 | 0.998 | 0.996 | 0.868 | 0.927 |

| position in the prior → oracle span | primary_object | other_object | action | scene_type | mean |
|---|---|---|---|---|---|
| CLIP k-means | 0.51 | 0.31 | 0.32 | 0.47 | 0.40 |
| text-OFF | 0.31 | 0.25 | 0.23 | 0.37 | 0.29 |
| CURRENT own-slot codon | 0.50 | 0.40 | 0.38 | 0.59 | 0.47 |
| CLIP semantic 64 | 0.66 | 0.50 | 0.48 | 0.65 | 0.57 |

| difference | primary_object | other_object | action | scene_type | mean |
|---|---|---|---|---|---|
| CURRENT − text-OFF | +0.109 | +0.086 | +0.098 | +0.135 | +0.107 |
| CURRENT − CLIP k-means | -0.004 | +0.051 | +0.035 | +0.074 | +0.039 |
| CLIP semantic 64 − CURRENT | +0.089 | +0.057 | +0.071 | +0.041 | +0.065 |
| oracle − CURRENT | +0.283 | +0.334 | +0.421 | +0.267 | +0.326 |

valid-query share (held-out images with ≥ 1 vocabulary word on the axis): 0.85 / 0.39 / 0.92 / 0.94; words per valid image: 2.14 / 1.00 / 1.02 / 2.25; vocabulary: 89 / 38 / 54 / 100

| own-slot advantage (own − mean of the other three slots' codon) | primary_object | other_object | action | scene_type | mean |
|---|---|---|---|---|---|
| CURRENT, 3-seed mean | +0.142 | +0.065 | +0.078 | +0.124 | +0.102 |
| CURRENT, min over the 12 seed-axis values | +0.130 | +0.050 | +0.074 | +0.107 | +0.050 |
| text-OFF, 3-seed mean | +0.003 | +0.000 | -0.001 | -0.015 | -0.003 |
| text-OFF, other slots' codon (level) | 0.449 | 0.578 | 0.478 | 0.481 | 0.497 |

- source files: CURRENT 1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s42, 1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s43, 1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s44
- text-OFF setting1_td1_coco_S2cK64G0OFFW15_N44_s42, setting1_td1_coco_S2cK64G0OFFW15_N44_s43, setting1_td1_coco_S2cK64G0OFFW15_N44_s44 (files `stageRA/ctlw/out/decoding/coco_OFFW15_s4?.json`)
- G1 `stageRA/g1/coco_base_s4?.json`, G5 `stageRA/g5/coco_base_s4?.json` (ing1_td1_coco_V6c1fK64apG0PS_N44_s42, ing1_td1_coco_V6c1fK64apG0PS_N44_s43, ing1_td1_coco_V6c1fK64apG0PS_N44_s44)

## nus (n_train 9450, n_heldout 1050; axes primary_object / condition / action / scene_type)

| reading | primary_object | condition | action | scene_type | mean |
|---|---|---|---|---|---|
| prior (no image information) | 0.197 | 0.525 | 0.433 | 0.245 | 0.350 |
| random 64-state code (control) | 0.189 | 0.523 | 0.428 | 0.235 | 0.344 |
| CURRENT, codes shuffled across images (stored floor) | 0.131 | 0.443 | 0.300 | 0.159 | 0.258 |
| frozen CLIP global, k-means 64 (cells made without captions; k-means and lookup fitted on opt_train) | 0.418 | 0.666 | 0.603 | 0.442 | 0.533 |
| text-OFF model, own-slot codon (n=3) | 0.391 | 0.638 | 0.585 | 0.461 | 0.519 |
| CURRENT, other slots' codon (mean of 3) | 0.335 | 0.633 | 0.569 | 0.429 | 0.491 |
| **CURRENT, own-slot codon** | 0.427 | 0.746 | 0.633 | 0.518 | 0.581 |
| CURRENT, own-slot codeword | 0.450 | 0.757 | 0.651 | 0.552 | 0.603 |
| slot token, k-means 64 on caption-word scores (G5 P2, n=3) | 0.537 | 0.824 | 0.691 | 0.609 | 0.665 |
| frozen CLIP global, k-means 64 on caption-word scores | 0.578 | 0.812 | 0.715 | 0.587 | 0.673 |
| slot token, linear probe (G1 OWN, n=3) | 0.649 | 0.830 | 0.730 | 0.671 | 0.720 |
| frozen CLIP global, linear probe | 0.701 | 0.814 | 0.743 | 0.627 | 0.721 |
| label oracle, 64 cells (uses held-out labels) | 0.843 | 0.989 | 0.991 | 0.834 | 0.914 |

| position in the prior → oracle span | primary_object | condition | action | scene_type | mean |
|---|---|---|---|---|---|
| CLIP k-means | 0.34 | 0.30 | 0.31 | 0.33 | 0.32 |
| text-OFF | 0.30 | 0.24 | 0.27 | 0.37 | 0.30 |
| CURRENT own-slot codon | 0.36 | 0.48 | 0.36 | 0.46 | 0.41 |
| CLIP semantic 64 | 0.59 | 0.62 | 0.50 | 0.58 | 0.57 |

| difference | primary_object | condition | action | scene_type | mean |
|---|---|---|---|---|---|
| CURRENT − text-OFF | +0.036 | +0.107 | +0.048 | +0.058 | +0.062 |
| CURRENT − CLIP k-means | +0.009 | +0.080 | +0.029 | +0.076 | +0.048 |
| CLIP semantic 64 − CURRENT | +0.151 | +0.066 | +0.082 | +0.068 | +0.092 |
| oracle − CURRENT | +0.416 | +0.243 | +0.359 | +0.316 | +0.333 |

valid-query share (held-out images with ≥ 1 vocabulary word on the axis): 0.87 / 1.00 / 0.88 / 0.96; words per valid image: 1.70 / 2.42 / 1.03 / 2.24; vocabulary: 100 / 45 / 47 / 100

| own-slot advantage (own − mean of the other three slots' codon) | primary_object | condition | action | scene_type | mean |
|---|---|---|---|---|---|
| CURRENT, 3-seed mean | +0.092 | +0.112 | +0.064 | +0.089 | +0.089 |
| CURRENT, min over the 12 seed-axis values | +0.077 | +0.102 | +0.053 | +0.082 | +0.053 |
| text-OFF, 3-seed mean | +0.013 | -0.000 | +0.002 | +0.005 | +0.005 |
| text-OFF, other slots' codon (level) | 0.377 | 0.639 | 0.583 | 0.456 | 0.514 |

- source files: CURRENT ide_setting1_td1_nus_V6fK64apG0PS_N9_s42, ide_setting1_td1_nus_V6fK64apG0PS_N9_s43, ide_setting1_td1_nus_V6fK64apG0PS_N9_s44
- text-OFF wide_setting1_td1_nus_S2cK64G0OFF_N9_s42, wide_setting1_td1_nus_S2cK64G0OFF_N9_s43, wide_setting1_td1_nus_S2cK64G0OFF_N9_s44 (files `stageRA/postbio/decoding_BIOG/nus/*S2cK64G0OFF_N9_s4?__e009.json`)
- G1 `stageRA/g1/nus_base_s4?.json`, G5 `stageRA/g5/nus_base_s4?.json` (setting1_td1_nus_V6fK64apG0PS_N9_s42, setting1_td1_nus_V6fK64apG0PS_N9_s43, setting1_td1_nus_V6fK64apG0PS_N9_s44)

## flickr25k (n_train 4500, n_heldout 500; axes primary_object / condition / action / scene_type)

| reading | primary_object | condition | action | scene_type | mean |
|---|---|---|---|---|---|
| prior (no image information) | 0.252 | 0.457 | 0.370 | 0.360 | 0.360 |
| random 64-state code (control) | 0.209 | 0.450 | 0.351 | 0.352 | 0.341 |
| CURRENT, codes shuffled across images (stored floor) | 0.190 | 0.387 | 0.258 | 0.212 | 0.262 |
| frozen CLIP global, k-means 64 (cells made without captions; k-means and lookup fitted on opt_train) | 0.415 | 0.623 | 0.520 | 0.440 | 0.500 |
| text-OFF model, own-slot codon (n=3) | 0.375 | 0.624 | 0.512 | 0.494 | 0.501 |
| CURRENT, other slots' codon (mean of 3) | 0.331 | 0.622 | 0.494 | 0.451 | 0.474 |
| **CURRENT, own-slot codon** | 0.413 | 0.686 | 0.526 | 0.524 | 0.537 |
| CURRENT, own-slot codeword | 0.421 | 0.704 | 0.547 | 0.558 | 0.558 |
| slot token, k-means 64 on caption-word scores (G5 P2, n=3) | 0.488 | 0.782 | 0.565 | 0.626 | 0.615 |
| frozen CLIP global, k-means 64 on caption-word scores | 0.568 | 0.769 | 0.603 | 0.605 | 0.636 |
| slot token, linear probe (G1 OWN, n=3) | 0.554 | 0.788 | 0.606 | 0.686 | 0.658 |
| frozen CLIP global, linear probe | 0.637 | 0.769 | 0.663 | 0.643 | 0.678 |
| label oracle, 64 cells (uses held-out labels) | 0.885 | 0.972 | 0.985 | 0.873 | 0.929 |

| position in the prior → oracle span | primary_object | condition | action | scene_type | mean |
|---|---|---|---|---|---|
| CLIP k-means | 0.26 | 0.32 | 0.24 | 0.16 | 0.25 |
| text-OFF | 0.19 | 0.32 | 0.23 | 0.26 | 0.25 |
| CURRENT own-slot codon | 0.26 | 0.44 | 0.25 | 0.32 | 0.32 |
| CLIP semantic 64 | 0.50 | 0.61 | 0.38 | 0.48 | 0.49 |

| difference | primary_object | condition | action | scene_type | mean |
|---|---|---|---|---|---|
| CURRENT − text-OFF | +0.039 | +0.062 | +0.014 | +0.030 | +0.036 |
| CURRENT − CLIP k-means | -0.001 | +0.062 | +0.007 | +0.084 | +0.038 |
| CLIP semantic 64 − CURRENT | +0.154 | +0.083 | +0.076 | +0.080 | +0.099 |
| oracle − CURRENT | +0.472 | +0.286 | +0.458 | +0.349 | +0.391 |

valid-query share (held-out images with ≥ 1 vocabulary word on the axis): 0.74 / 0.99 / 0.76 / 0.92; words per valid image: 1.73 / 2.38 / 1.02 / 2.00; vocabulary: 61 / 26 / 38 / 78

| own-slot advantage (own − mean of the other three slots' codon) | primary_object | condition | action | scene_type | mean |
|---|---|---|---|---|---|
| CURRENT, 3-seed mean | +0.082 | +0.064 | +0.032 | +0.073 | +0.063 |
| CURRENT, min over the 12 seed-axis values | +0.065 | +0.054 | +0.027 | +0.056 | +0.027 |
| text-OFF, 3-seed mean | +0.005 | -0.006 | -0.006 | +0.009 | +0.000 |
| text-OFF, other slots' codon (level) | 0.370 | 0.630 | 0.518 | 0.486 | 0.501 |

- source files: CURRENT _setting1_td1_flickr_V6fK64apG0PS_N9_s42, _setting1_td1_flickr_V6fK64apG0PS_N9_s43, _setting1_td1_flickr_V6fK64apG0PS_N9_s44
- text-OFF etting1_td1_flickr_S2condK64G0OFF_N9_s42, etting1_td1_flickr_S2condK64G0OFF_N9_s43, etting1_td1_flickr_S2condK64G0OFF_N9_s44 (files `stageRA/postbio/decoding_BIOG/flickr25k/*S2condK64G0OFF_N9_s4?__e009.json`)
- G1 `stageRA/g1/flickr25k_base_s4?.json`, G5 `stageRA/g5/flickr25k_base_s4?.json` (ting1_td1_flickr_V6fK64apG0PS_N9_s42, ting1_td1_flickr_V6fK64apG0PS_N9_s43, ting1_td1_flickr_V6fK64apG0PS_N9_s44)

## Scope and limits (2026-11-24; includes the supervision's five notes on this diagnostic)

- CPU diagnostic with no GroundedDNA retraining and no model forward. It is not training-free in the plain sense: the scaler, k-means, ridge and the lookup table are fitted on opt_train rows, and the CLIP-semantic and CLIP-probe rows use the caption words as labels. They are references, not unsupervised baselines of the model's own training regime.
- The label oracle picks its cells from the held-out images' true words. k-means does not maximise the decoding AP, so the oracle is a reference construction, not a proven upper bound of a 64-state code; the prior → oracle span is a reference span, not the metric's full range, and a position in it is not a statement of how much room is left.
- A low CLIP-probe value means this ridge probe on the global feature extracts little; probe capacity, regularisation, sample size, pseudo-labels and the global / patch difference remain. It is not evidence that the backbone lacks the information.
- CLIP semantic ≥ CURRENT means this 64-state construction from the frozen global feature and caption supervision reaches that AP. It weakens a claim that the backbone makes the level impossible; it does not identify CURRENT's bottleneck.
- Parity with the stored CURRENT decoding files was checked on n_train, n_heldout, the axis list, vocabulary sizes and the first 15 vocabulary words per axis (same loader, same scorer functions, PYTHONHASHSEED 0). Row-by-row identity and the full vocabulary / label matrices were not compared.
- The CLIP k-means row is one image-level code read on every axis. It cannot be a four-slot retrieval code and says nothing about mAP@R, collisions, E1 / precision or Slot Specificity.
- One k-means seed; validation rows; caption words are VLM pseudo-labels; descriptive, no test, no verdict.
- (revision 2) The CLIP k-means cells are made without captions, but its lookup table is fitted on caption words like every row here. A ratio of two AP values (for example CLIP k-means / CURRENT) is a ratio of AP numbers; it is not a share of information or of the text effect. Read absolute values and differences.
- (revision 2) The shuffled row keeps the training dictionary and breaks the held-out code-image pairing; it is a valid control and can be below the prior row (a wrong code's table is confidently wrong). The prior row is an additional no-image reference. Neither is a universal minimum of the AP, and the earlier gates that use the shuffled control stand.
- (revision 2) Text-OFF controls: the recorded arguments of the OFF runs differ from CURRENT's only on the text path (disable_text_supervision, axis_center, caption / whitening files, text adapter, free_router and the two distillation weights, plan_distill_target; COCO also ema_writer) and on the feature-cache directory (s2cap / s2cond vs v6f / v6c1f; equality of the visual arrays was not checked here). They are not single-flag changes; the differences are descriptive.
- (revision 2) Own-slot advantage rises when the other slots' AP falls as well as when the own slot's AP rises. Read it with the own and other levels, the OFF rows, E1 / precision / U1 and usage; it is not by itself evidence of same-element sharing, grounding, or absence of off-axis information.
- (revision 2) G1 OTHERS is the concatenation of the other four tokens (three local + global), not a single other slot's token; the G1 / G5 rows are v6-base runs with their own probes. Similar mean AP across rows read by different decoders is not equality of information.

