# Diagnostic B — G6c centre re-estimation on the opposite opt_train half (2026-11-01; global-first DNA, validation)

opt_train split once 50:50 (rng 20261101; one row per image, folds disjoint). HQ (alpha 1) / HQ0 (alpha 0) centres fitted on one half (10 fixed
steps, G6c metric, existing G6c vocabulary / anchors, trained codebook as start); queries = held-out val; DB = the other half. Configured R 5000;
effective R = DB size (COCO 4,500 / NUS 4,725 / Flickr 2,250), so fold values are full AP and are not compared with full-DB mAP@R. The base model has
seen both halves in training: not a non-transductive test of the whole model. Decoding AP / own lift / S4 not measured on the split.

| dataset | fold | CURRENT mAP@R (unique, pair coll.) | HQ0 Δ (per seed) | HQ0 unique / pair | HQ Δ (per seed) | HQ unique / pair |
|---|---|---|---|---|---|---|
| coco | A_fit_B_db | 0.5552 (0.573, 1.25e-03) | +0.0217 (+0.0286 / +0.0312 / +0.0053) | 0.464 / 2.64e-03 | +0.0329 (+0.0376 / +0.0366 / +0.0246) | 0.513 / 2.57e-03 |
| coco | B_fit_A_db | 0.5570 (0.578, 1.30e-03) | +0.0239 (+0.0230 / +0.0344 / +0.0144) | 0.463 / 3.13e-03 | +0.0300 (+0.0367 / +0.0345 / +0.0187) | 0.518 / 2.62e-03 |
| nus | A_fit_B_db | 0.6468 (0.624, 1.19e-03) | +0.0070 (+0.0074 / +0.0071 / +0.0063) | 0.578 / 1.43e-03 | +0.0132 (+0.0105 / +0.0181 / +0.0109) | 0.610 / 1.21e-03 |
| nus | B_fit_A_db | 0.6462 (0.627, 1.07e-03) | +0.0107 (+0.0116 / +0.0124 / +0.0079) | 0.581 / 1.31e-03 | +0.0125 (+0.0088 / +0.0118 / +0.0170) | 0.626 / 1.07e-03 |
| flickr25k | A_fit_B_db | 0.7401 (0.640, 1.72e-03) | +0.0092 (+0.0123 / +0.0051 / +0.0102) | 0.619 / 1.90e-03 | +0.0117 (+0.0150 / +0.0097 / +0.0103) | 0.656 / 1.65e-03 |
| flickr25k | B_fit_A_db | 0.7369 (0.635, 2.02e-03) | +0.0101 (+0.0166 / +0.0046 / +0.0091) | 0.617 / 2.20e-03 | +0.0098 (+0.0136 / +0.0040 / +0.0116) | 0.639 / 2.00e-03 |

Reading: on a database the centres were not fitted on, the retrieval gain of the G6c refit persists on every dataset, fold and seed (18 / 18
positive for each of HQ and HQ0); COCO pays with lower unique / higher pair collision (HQ0 more than HQ). Not an HQ gate rescue, not a new
independent validation, no HQT restart.
