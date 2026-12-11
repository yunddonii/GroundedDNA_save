# NDB results — baselines retrained as 15-base codes vs binary rerun (seed 42, validation population)

NDB matched comparison (seed 42; validation queries vs opt_train gallery; exploratory, today's code on the substitute caches, main-ineligible; not a D6 reproduction).

Scorer sha 7d3f38bff209; scoring manifest sha 3b3210ea9013 (start OK, end OK); scoring spec sha 501a49685d36; embeddings 4a0f1353; bootstrap B 2000, rng 20261202, unadjusted; controls: OK.

Cells: 54 accepted / 54 expected; refused 0; missing 0.

RAW E* = the selection value (baseline evaluator, stable-sort AP@R on raw 15-base codes, no projection). GF mAP@R = tie-aware AP@R (R 5000) on the final global-first codes; a different statistic, not the RAW value after projection.

## MSCOCO

| method | arm | E* | RAW E* (stable-sort) | GF mAP@R (tie) | P(d10=0) | distinct codes | P(shared lbl \| d=0) | edits/code (q, g) | s@10 | A-layer AP O / O-p / A / L |
|---|---|---|---|---|---|---|---|---|---|---|
| bihalf | B2 | 119 | 0.5830 | 0.4414 | 0.548 | 0.311 | 0.5549 | 0.41, 0.39 | 0.3498 | 0.4414 / 0.3459 / 0.2156 / 0.2895 |
| bihalf | Q4 | 49 | 0.5998 | 0.4472 | 0.624 | 0.264 | 0.6453 | 0.39, 0.36 | 0.3498 | 0.4472 / 0.3783 / 0.2023 / 0.3222 |
| cibhash | B2 | 4 | 0.6053 | 0.4228 | 0.095 | 0.684 | 0.9684 | 0.62, 0.60 | 0.4025 | 0.4228 / 0.3651 / 0.1926 / 0.3718 |
| cibhash | Q4 | 24 | 0.6268 | 0.4385 | 0.115 | 0.652 | 0.9718 | 0.62, 0.64 | 0.4196 | 0.4385 / 0.3910 / 0.2038 / 0.3698 |
| cimon | B2 | 139 | 0.5695 | 0.4040 | 0.321 | 0.532 | 0.6692 | 0.65, 0.63 | 0.3458 | 0.4040 / 0.3248 / 0.2028 / 0.2842 |
| cimon | Q4 | 144 | 0.5863 | 0.4283 | 0.334 | 0.524 | 0.7139 | 0.50, 0.50 | 0.3617 | 0.4283 / 0.3426 / 0.2018 / 0.3260 |
| crovca | B2 | 4 | 0.6364 | 0.4468 | 0.411 | 0.524 | 0.9344 | 0.66, 0.64 | 0.4076 | 0.4468 / 0.4185 / 0.1903 / 0.3660 |
| crovca | Q4 | 4 | 0.6419 | 0.4827 | 0.504 | 0.379 | 0.8013 | 0.53, 0.57 | 0.4042 | 0.4827 / 0.4460 / 0.2178 / 0.3847 |
| greedyhash | B2 | 59 | 0.4676 | 0.3113 | 0.513 | 0.316 | 0.3456 | 0.23, 0.23 | 0.2599 | 0.3113 / 0.1626 / 0.1605 / 0.1689 |
| greedyhash | Q4 | 59 | 0.4475 | 0.2876 | 0.504 | 0.317 | 0.4259 | 0.27, 0.30 | 0.2546 | 0.2876 / 0.1686 / 0.1625 / 0.1696 |
| hhch | B2 | 14 | 0.3769 | 0.2199 | 0.993 | 0.007 | 0.3433 | 0.03, 0.04 | 0.1499 | 0.2199 / 0.0862 / 0.1216 / 0.0964 |
| hhch | Q4 | 4 | 0.5034 | 0.3270 | 0.961 | 0.022 | 0.5895 | 0.90, 0.88 | 0.2733 | 0.3270 / 0.2336 / 0.1726 / 0.2612 |
| mls3rduh | B2 | 149 | 0.5229 | 0.3565 | 0.269 | 0.606 | 0.5854 | 0.41, 0.44 | 0.3106 | 0.3565 / 0.2635 / 0.1830 / 0.2498 |
| mls3rduh | Q4 | 144 | 0.5120 | 0.3521 | 0.727 | 0.143 | 0.5445 | 0.51, 0.52 | 0.2637 | 0.3521 / 0.2346 / 0.1764 / 0.2222 |
| oh | B2 | 199 | 0.6142 | 0.4478 | 0.340 | 0.474 | 0.9113 | 0.55, 0.52 | 0.3801 | 0.4478 / 0.3773 / 0.2021 / 0.3670 |
| oh | Q4 | 164 | 0.6014 | 0.4597 | 0.691 | 0.138 | 0.8485 | 1.05, 0.99 | 0.3420 | 0.4597 / 0.3434 / 0.1938 / 0.3100 |
| sdc_paper | B2 | 99 | 0.6159 | 0.4243 | 0.145 | 0.684 | 0.9874 | 0.55, 0.55 | 0.4243 | 0.4243 / 0.3742 / 0.1991 / 0.3504 |
| sdc_paper | Q4 | 89 | 0.6500 | 0.4642 | 0.316 | 0.517 | 0.9797 | 0.52, 0.49 | 0.4334 | 0.4642 / 0.4434 / 0.2015 / 0.4058 |
| CURRENT s42 (stored final) | — | — | — | 0.4692 | 0.297 | 0.464 | 0.9541 | — | 0.3952 | 0.4692 / 0.3771 / 0.2137 / 0.4096 |
| CPD s42 (stored final) | — | — | — | 0.4621 | 0.349 | 0.422 | 0.9579 | — | 0.3971 | 0.4621 / 0.3797 / 0.2123 / 0.4392 |

## NUSWIDE

| method | arm | E* | RAW E* (stable-sort) | GF mAP@R (tie) | P(d10=0) | distinct codes | P(shared lbl \| d=0) | edits/code (q, g) |
|---|---|---|---|---|---|---|---|---|
| bihalf | B2 | 99 | 0.6876 | 0.5223 | 0.261 | 0.527 | 0.8590 | 0.55, 0.57 |
| bihalf | Q4 | 99 | 0.7145 | 0.5559 | 0.268 | 0.533 | 0.9377 | 0.28, 0.31 |
| cibhash | B2 | 4 | 0.6909 | 0.4876 | 0.024 | 0.809 | 0.9584 | 0.61, 0.58 |
| cibhash | Q4 | 4 | 0.7206 | 0.5315 | 0.090 | 0.695 | 0.9483 | 0.46, 0.44 |
| cimon | B2 | 144 | 0.7254 | 0.5564 | 0.114 | 0.700 | 0.9505 | 0.64, 0.65 |
| cimon | Q4 | 119 | 0.7286 | 0.5683 | 0.077 | 0.704 | 0.9496 | 0.27, 0.27 |
| crovca | B2 | 4 | 0.6975 | 0.5115 | 0.091 | 0.790 | 0.9692 | 0.46, 0.45 |
| crovca | Q4 | 4 | 0.7501 | 0.5839 | 0.343 | 0.520 | 0.9641 | 0.57, 0.62 |
| greedyhash | B2 | 59 | 0.6423 | 0.5028 | 0.765 | 0.171 | 0.7487 | 0.15, 0.16 |
| greedyhash | Q4 | 59 | 0.6273 | 0.4709 | 0.639 | 0.241 | 0.7788 | 0.08, 0.09 |
| hhch | B2 | 49 | 0.5367 | 0.3645 | 0.987 | 0.016 | 0.5479 | 0.12, 0.20 |
| hhch | Q4 | 14 | 0.6533 | 0.4947 | 0.956 | 0.029 | 0.8078 | 0.28, 0.27 |
| mls3rduh | B2 | 144 | 0.7102 | 0.5505 | 0.324 | 0.568 | 0.9417 | 0.41, 0.48 |
| mls3rduh | Q4 | 149 | 0.6838 | 0.5297 | 0.890 | 0.069 | 0.8420 | 0.19, 0.18 |
| oh | B2 | 44 | 0.7264 | 0.5604 | 0.164 | 0.558 | 0.9550 | 0.53, 0.61 |
| oh | Q4 | 159 | 0.7144 | 0.5561 | 0.504 | 0.239 | 0.8898 | 0.39, 0.41 |
| sdc_paper | B2 | 54 | 0.6522 | 0.4525 | 0.010 | 0.910 | 0.9209 | 0.51, 0.50 |
| sdc_paper | Q4 | 34 | 0.7078 | 0.5088 | 0.050 | 0.823 | 0.9283 | 0.56, 0.56 |
| CURRENT s42 (stored final) | — | — | — | 0.5230 | 0.232 | 0.548 | 0.9158 | — |
| CPD s42 (stored final) | — | — | — | 0.5278 | 0.272 | 0.509 | 0.9008 | — |

## Flickr25k

| method | arm | E* | RAW E* (stable-sort) | GF mAP@R (tie) | P(d10=0) | distinct codes | P(shared lbl \| d=0) | edits/code (q, g) |
|---|---|---|---|---|---|---|---|---|
| bihalf | B2 | 99 | 0.7420 | 0.7441 | 0.126 | 0.676 | 0.9616 | 0.71, 0.63 |
| bihalf | Q4 | 99 | 0.7297 | 0.7322 | 0.086 | 0.784 | 0.9770 | 0.48, 0.51 |
| cibhash | B2 | 4 | 0.6804 | 0.6810 | 0.000 | 0.933 | 0.9706 | 0.59, 0.56 |
| cibhash | Q4 | 4 | 0.7212 | 0.7144 | 0.010 | 0.837 | 0.9838 | 0.58, 0.57 |
| cimon | B2 | 69 | 0.7264 | 0.7253 | 0.014 | 0.850 | 0.9805 | 0.56, 0.63 |
| cimon | Q4 | 114 | 0.7512 | 0.7500 | 0.028 | 0.796 | 0.9879 | 0.49, 0.50 |
| crovca | B2 | 4 | 0.6712 | 0.6714 | 0.020 | 0.924 | 0.9933 | 0.45, 0.47 |
| crovca | Q4 | 4 | 0.7404 | 0.7429 | 0.104 | 0.790 | 0.9899 | 0.31, 0.31 |
| greedyhash | B2 | 59 | 0.5947 | 0.5994 | 0.526 | 0.337 | 0.5861 | 0.18, 0.16 |
| greedyhash | Q4 | 59 | 0.6164 | 0.6200 | 0.374 | 0.427 | 0.7160 | 0.19, 0.19 |
| hhch | B2 | 14 | 0.5792 | 0.5864 | 0.994 | 0.018 | 0.5975 | 0.00, 0.02 |
| hhch | Q4 | 4 | 0.6899 | 0.6894 | 0.946 | 0.029 | 0.8203 | 0.22, 0.25 |
| mls3rduh | B2 | 149 | 0.6589 | 0.6615 | 0.156 | 0.714 | 0.8535 | 0.32, 0.34 |
| mls3rduh | Q4 | 149 | 0.6775 | 0.6813 | 0.838 | 0.107 | 0.7563 | 0.26, 0.24 |
| oh | B2 | 154 | 0.7422 | 0.7454 | 0.068 | 0.709 | 0.9749 | 0.50, 0.48 |
| oh | Q4 | 119 | 0.7371 | 0.7360 | 0.310 | 0.376 | 0.9663 | 0.39, 0.38 |
| sdc_paper | B2 | 39 | 0.6449 | 0.6456 | 0.000 | 0.980 | 1.0000 | 0.45, 0.52 |
| sdc_paper | Q4 | 24 | 0.6852 | 0.6847 | 0.014 | 0.943 | 0.9889 | 0.38, 0.44 |
| CURRENT s42 (stored final) | — | — | — | 0.7501 | 0.314 | 0.536 | 0.9700 | — |
| CPD s42 (stored final) | — | — | — | 0.7558 | 0.270 | 0.562 | 0.9558 | — |

## Quaternary − binary rerun (paired query bootstrap, 95 % interval, unadjusted)

| method | dataset | GF AP@R diff | interval | reading | COCO s@10 diff | interval | reading |
|---|---|---|---|---|---|---|---|
| bihalf | MSCOCO | +0.0058 | [-0.0008, +0.0128] | includes 0 | -0.0001 | [-0.0046, +0.0045] | includes 0 |
| bihalf | NUSWIDE | +0.0336 | [+0.0275, +0.0397] | above 0 | — | | |
| bihalf | Flickr25k | -0.0119 | [-0.0191, -0.0051] | below 0 | — | | |
| cibhash | MSCOCO | +0.0157 | [+0.0094, +0.0218] | above 0 | +0.0171 | [+0.0129, +0.0213] | above 0 |
| cibhash | NUSWIDE | +0.0438 | [+0.0387, +0.0488] | above 0 | — | | |
| cibhash | Flickr25k | +0.0334 | [+0.0276, +0.0394] | above 0 | — | | |
| cimon | MSCOCO | +0.0242 | [+0.0184, +0.0300] | above 0 | +0.0160 | [+0.0109, +0.0208] | above 0 |
| cimon | NUSWIDE | +0.0119 | [+0.0072, +0.0166] | above 0 | — | | |
| cimon | Flickr25k | +0.0246 | [+0.0192, +0.0300] | above 0 | — | | |
| crovca | MSCOCO | +0.0359 | [+0.0271, +0.0443] | above 0 | -0.0034 | [-0.0075, +0.0006] | includes 0 |
| crovca | NUSWIDE | +0.0724 | [+0.0655, +0.0793] | above 0 | — | | |
| crovca | Flickr25k | +0.0715 | [+0.0647, +0.0790] | above 0 | — | | |
| greedyhash | MSCOCO | -0.0237 | [-0.0305, -0.0170] | below 0 | -0.0053 | [-0.0112, +0.0006] | includes 0 |
| greedyhash | NUSWIDE | -0.0319 | [-0.0381, -0.0262] | below 0 | — | | |
| greedyhash | Flickr25k | +0.0206 | [+0.0150, +0.0265] | above 0 | — | | |
| hhch | MSCOCO | +0.1071 | [+0.0984, +0.1154] | above 0 | +0.1235 | [+0.1152, +0.1319] | above 0 |
| hhch | NUSWIDE | +0.1302 | [+0.1221, +0.1385] | above 0 | — | | |
| hhch | Flickr25k | +0.1030 | [+0.0946, +0.1118] | above 0 | — | | |
| mls3rduh | MSCOCO | -0.0044 | [-0.0106, +0.0018] | includes 0 | -0.0468 | [-0.0517, -0.0419] | below 0 |
| mls3rduh | NUSWIDE | -0.0208 | [-0.0259, -0.0156] | below 0 | — | | |
| mls3rduh | Flickr25k | +0.0198 | [+0.0139, +0.0259] | above 0 | — | | |
| oh | MSCOCO | +0.0119 | [+0.0053, +0.0185] | above 0 | -0.0381 | [-0.0428, -0.0335] | below 0 |
| oh | NUSWIDE | -0.0043 | [-0.0099, +0.0016] | includes 0 | — | | |
| oh | Flickr25k | -0.0094 | [-0.0150, -0.0037] | below 0 | — | | |
| sdc_paper | MSCOCO | +0.0399 | [+0.0340, +0.0458] | above 0 | +0.0091 | [+0.0058, +0.0126] | above 0 |
| sdc_paper | NUSWIDE | +0.0563 | [+0.0508, +0.0614] | above 0 | — | | |
| sdc_paper | Flickr25k | +0.0391 | [+0.0333, +0.0447] | above 0 | — | | |

Per method (GF AP@R; 'higher' / 'lower' only when every available dataset's interval is above / below 0):

- bihalf: mixed (3 datasets); adaptation (balanced 4-way Hungarian, rotated quotas)
- cibhash: quaternary higher (3 datasets); analogue
- cimon: quaternary higher (3 datasets); adaptation (T(S) + kappa 3/2; neutral -1/2)
- crovca: quaternary higher (3 datasets); adaptation (MCR b = 45)
- greedyhash: mixed (3 datasets); analogue (per-position cubic)
- hhch: quaternary higher (3 datasets); analogue
- mls3rduh: mixed (3 datasets); adaptation (T(S) + kappa 3/2; neutral -1/2)
- oh: mixed (3 datasets); analogue
- sdc_paper: quaternary higher (3 datasets); adaptation (calibration in 45 dims)

## Binary rerun vs stored seed-42 E* codes (bits -> pack -> GF; descriptive drift: cache + code version)

| method | dataset | stored E* epoch | rerun E* | stored GF mAP@R | rerun GF mAP@R | mean paired diff |
|---|---|---|---|---|---|---|
| bihalf | coco | 119 | 119 | 0.4410 | 0.4414 | +0.0004 |
| bihalf | nus | 99 | 99 | 0.5225 | 0.5223 | -0.0001 |
| bihalf | flickr | 99 | 99 | 0.7440 | 0.7441 | +0.0001 |
| cibhash | coco | 4 | 4 | 0.4204 | 0.4228 | +0.0023 |
| cibhash | nus | 4 | 4 | 0.4949 | 0.4876 | -0.0073 |
| cibhash | flickr | 4 | 4 | 0.6813 | 0.6810 | -0.0002 |
| cimon | coco | 139 | 139 | 0.4024 | 0.4040 | +0.0016 |
| cimon | nus | 144 | 144 | 0.5497 | 0.5564 | +0.0067 |
| cimon | flickr | 69 | 69 | 0.7249 | 0.7253 | +0.0004 |
| crovca | coco | 4 | 4 | 0.4635 | 0.4468 | -0.0167 |
| crovca | nus | 4 | 4 | 0.5004 | 0.5115 | +0.0111 |
| crovca | flickr | 4 | 4 | 0.6747 | 0.6714 | -0.0033 |
| greedyhash | coco | 59 | 59 | 0.3114 | 0.3113 | -0.0001 |
| greedyhash | nus | 59 | 59 | 0.5028 | 0.5028 | -0.0000 |
| greedyhash | flickr | 59 | 59 | 0.5996 | 0.5994 | -0.0002 |
| hhch | coco | 64 | 14 | 0.2414 | 0.2199 | -0.0215 |
| hhch | nus | 74 | 49 | 0.3812 | 0.3645 | -0.0167 |
| hhch | flickr | 54 | 14 | 0.5917 | 0.5864 | -0.0053 |
| mls3rduh | coco | 149 | 149 | 0.3564 | 0.3565 | +0.0002 |
| mls3rduh | nus | 144 | 144 | 0.5505 | 0.5505 | -0.0000 |
| mls3rduh | flickr | 149 | 149 | 0.6614 | 0.6615 | +0.0001 |
| oh | coco | 169 | 199 | 0.4566 | 0.4478 | -0.0088 |
| oh | nus | 139 | 44 | 0.5609 | 0.5604 | -0.0005 |
| oh | flickr | 189 | 154 | 0.7492 | 0.7454 | -0.0038 |
| sdc_paper | coco | 94 | 99 | 0.4264 | 0.4243 | -0.0022 |
| sdc_paper | nus | 54 | 54 | 0.4622 | 0.4525 | -0.0098 |
| sdc_paper | flickr | 59 | 39 | 0.6459 | 0.6456 | -0.0003 |

## Each arm vs CURRENT s42 / CPD s42 (stored final codes; descriptive only, no ranking claim)

| cell | − CURRENT GF mAP@R | − CPD GF mAP@R | − CURRENT s@10 (COCO) | − CPD s@10 (COCO) |
|---|---|---|---|---|
| bihalf:MSCOCO:binary | -0.0278 | -0.0208 | -0.0454 | -0.0472 |
| bihalf:MSCOCO:quaternary | -0.0220 | -0.0149 | -0.0454 | -0.0473 |
| bihalf:NUSWIDE:binary | -0.0006 | -0.0054 | — | — |
| bihalf:NUSWIDE:quaternary | +0.0329 | +0.0281 | — | — |
| bihalf:Flickr25k:binary | -0.0060 | -0.0117 | — | — |
| bihalf:Flickr25k:quaternary | -0.0180 | -0.0236 | — | — |
| cibhash:MSCOCO:binary | -0.0464 | -0.0394 | +0.0073 | +0.0055 |
| cibhash:MSCOCO:quaternary | -0.0307 | -0.0236 | +0.0244 | +0.0226 |
| cibhash:NUSWIDE:binary | -0.0354 | -0.0401 | — | — |
| cibhash:NUSWIDE:quaternary | +0.0085 | +0.0037 | — | — |
| cibhash:Flickr25k:binary | -0.0691 | -0.0748 | — | — |
| cibhash:Flickr25k:quaternary | -0.0357 | -0.0414 | — | — |
| cimon:MSCOCO:binary | -0.0652 | -0.0581 | -0.0495 | -0.0513 |
| cimon:MSCOCO:quaternary | -0.0410 | -0.0339 | -0.0335 | -0.0353 |
| cimon:NUSWIDE:binary | +0.0334 | +0.0286 | — | — |
| cimon:NUSWIDE:quaternary | +0.0453 | +0.0405 | — | — |
| cimon:Flickr25k:binary | -0.0248 | -0.0305 | — | — |
| cimon:Flickr25k:quaternary | -0.0001 | -0.0058 | — | — |
| crovca:MSCOCO:binary | -0.0224 | -0.0153 | +0.0124 | +0.0105 |
| crovca:MSCOCO:quaternary | +0.0135 | +0.0206 | +0.0090 | +0.0071 |
| crovca:NUSWIDE:binary | -0.0114 | -0.0162 | — | — |
| crovca:NUSWIDE:quaternary | +0.0609 | +0.0561 | — | — |
| crovca:Flickr25k:binary | -0.0787 | -0.0844 | — | — |
| crovca:Flickr25k:quaternary | -0.0072 | -0.0129 | — | — |
| greedyhash:MSCOCO:binary | -0.1580 | -0.1509 | -0.1353 | -0.1371 |
| greedyhash:MSCOCO:quaternary | -0.1816 | -0.1745 | -0.1406 | -0.1425 |
| greedyhash:NUSWIDE:binary | -0.0202 | -0.0250 | — | — |
| greedyhash:NUSWIDE:quaternary | -0.0521 | -0.0569 | — | — |
| greedyhash:Flickr25k:binary | -0.1507 | -0.1564 | — | — |
| greedyhash:Flickr25k:quaternary | -0.1301 | -0.1358 | — | — |
| hhch:MSCOCO:binary | -0.2493 | -0.2422 | -0.2453 | -0.2472 |
| hhch:MSCOCO:quaternary | -0.1422 | -0.1351 | -0.1219 | -0.1237 |
| hhch:NUSWIDE:binary | -0.1584 | -0.1632 | — | — |
| hhch:NUSWIDE:quaternary | -0.0283 | -0.0331 | — | — |
| hhch:Flickr25k:binary | -0.1637 | -0.1694 | — | — |
| hhch:Flickr25k:quaternary | -0.0607 | -0.0664 | — | — |
| mls3rduh:MSCOCO:binary | -0.1127 | -0.1056 | -0.0847 | -0.0865 |
| mls3rduh:MSCOCO:quaternary | -0.1171 | -0.1100 | -0.1315 | -0.1333 |
| mls3rduh:NUSWIDE:binary | +0.0275 | +0.0227 | — | — |
| mls3rduh:NUSWIDE:quaternary | +0.0067 | +0.0019 | — | — |
| mls3rduh:Flickr25k:binary | -0.0886 | -0.0943 | — | — |
| mls3rduh:Flickr25k:quaternary | -0.0688 | -0.0745 | — | — |
| oh:MSCOCO:binary | -0.0214 | -0.0143 | -0.0151 | -0.0169 |
| oh:MSCOCO:quaternary | -0.0095 | -0.0024 | -0.0532 | -0.0550 |
| oh:NUSWIDE:binary | +0.0374 | +0.0327 | — | — |
| oh:NUSWIDE:quaternary | +0.0331 | +0.0283 | — | — |
| oh:Flickr25k:binary | -0.0047 | -0.0104 | — | — |
| oh:Flickr25k:quaternary | -0.0141 | -0.0198 | — | — |
| sdc-paper:MSCOCO:binary | -0.0449 | -0.0379 | +0.0291 | +0.0272 |
| sdc-paper:MSCOCO:quaternary | -0.0051 | +0.0020 | +0.0382 | +0.0364 |
| sdc-paper:NUSWIDE:binary | -0.0705 | -0.0753 | — | — |
| sdc-paper:NUSWIDE:quaternary | -0.0142 | -0.0190 | — | — |
| sdc-paper:Flickr25k:binary | -0.1045 | -0.1102 | — | — |
| sdc-paper:Flickr25k:quaternary | -0.0654 | -0.0711 | — | — |

## Refused, missing and incomplete pairs

- refused: none
- missing: none
- incomplete pairs: none

Scope: one seed (42); intervals conditional on the fixed checkpoints and unadjusted for 27 + 9 comparisons; substitute caches and today's code (not a D6 reproduction); no official-test evaluation; A layer and s@10 are COCO only and read the whole 15-nt code (no slot interpretation for baselines); the CS evaluator is a proxy.
